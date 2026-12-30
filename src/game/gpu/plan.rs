//! Turns the node arena into per-street node lists that the kernels walk level by level.
//!
//! Every board of a street has the same betting tree, so a node of that tree and a board name an
//! arena node. A *line* is a subtree that begins where a street begins: one per chance node of
//! the previous street.

use super::abi::*;
use super::tables::*;
use super::*;
use crate::action_tree::*;
use crate::interface::*;

pub(super) enum Kind {
    Action { player: usize, children: Vec<usize> },
    Chance,
    Fold { folded: usize },
    Showdown,
}

/// A node of a street's betting tree.
pub(super) struct TreeNode {
    pub kind: Kind,
    pub line: usize,
    pub depth: usize,
    /// Arena index per board.
    pub arena: Vec<u32>,
    /// First element of board 0 in the strategy and regret arrays, and its first scale.
    pub store: u64,
    pub scale: u64,
    pub locked: bool,
}

pub(super) struct Line {
    pub root: usize,
    /// Chance node of the parent street.
    pub parent: usize,
}

pub(super) struct Street {
    pub tables: StreetBoards,
    pub nodes: Vec<TreeNode>,
    pub lines: Vec<Line>,
}

pub(super) struct Tree {
    pub streets: Vec<Street>,
    /// Elements of the strategy (and of the regret) array, and scales of each.
    pub num_elements: u64,
    pub num_scales: u64,
}

pub(super) fn chunks(stride: usize) -> usize {
    stride.div_ceil(CHUNK)
}

impl Tree {
    pub fn build(game: &PostFlopGame) -> Result<Self, GpuError> {
        let mut tree = Tree {
            streets: Vec::new(),
            num_elements: 0,
            num_scales: 0,
        };
        let mut roots = vec![(usize::MAX, vec![0u32])];
        for tables in build_streets(game) {
            let mut street = Street {
                tables,
                nodes: Vec::new(),
                lines: Vec::new(),
            };
            let mut next = Vec::new();
            for (parent, arena) in roots {
                let line = street.lines.len();
                let root = street.nodes.len();
                street.lines.push(Line { root, parent });
                tree.add_node(game, &mut street, line, 0, arena, &mut next)?;
            }
            tree.streets.push(street);
            roots = next;
        }
        if tree.num_scales > u32::MAX as u64 {
            return Err(GpuError::Unsupported("the tree is too large".into()));
        }
        Ok(tree)
    }

    fn add_node(
        &mut self,
        game: &PostFlopGame,
        street: &mut Street,
        line: usize,
        depth: usize,
        arena: Vec<u32>,
        next: &mut Vec<(usize, Vec<u32>)>,
    ) -> Result<usize, GpuError> {
        let id = street.nodes.len();
        let node = game.node_arena[arena[0] as usize].lock();
        let same = arena.iter().all(|&i| {
            let other = game.node_arena[i as usize].lock();
            other.player == node.player
                && other.amount == node.amount
                && (node.is_chance() || other.num_children == node.num_children)
        });
        if !same || arena.len() != street.tables.boards.len() {
            // `PostFlopGame::remove_lines` can remove a line on some turn or river cards only.
            return Err(GpuError::Unsupported(
                "the betting tree is not the same on every board".into(),
            ));
        }
        street.nodes.push(TreeNode {
            kind: Kind::Showdown,
            line,
            depth,
            arena,
            store: 0,
            scale: 0,
            locked: false,
        });

        if node.is_terminal() {
            if node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG {
                let folded = (node.player & PLAYER_MASK) as usize;
                street.nodes[id].kind = Kind::Fold { folded };
            }
        } else if node.is_chance() {
            street.nodes[id].kind = Kind::Chance;
            let mut children = Vec::new();
            for &i in &street.nodes[id].arena {
                let chance = game.node_arena[i as usize].lock();
                let first = i + chance.children_offset;
                children.extend(first..first + chance.num_children as u32);
            }
            next.push((id, children));
        } else {
            let player = node.player as usize;
            let na = node.num_actions();
            if na > MAX_ACTIONS {
                return Err(GpuError::Unsupported(format!(
                    "a node has {na} actions; the limit is {MAX_ACTIONS}"
                )));
            }
            let stride = street.tables.stride[player];
            let boards = street.tables.boards.len();
            let locked = {
                let arena = &street.nodes[id].arena;
                arena
                    .iter()
                    .any(|&i| game.node_arena[i as usize].lock().is_locked)
            };
            street.nodes[id].store = self.num_elements;
            street.nodes[id].scale = self.num_scales;
            street.nodes[id].locked = locked;
            self.num_elements += (boards * na * stride) as u64;
            self.num_scales += (boards * chunks(stride)) as u64;

            let mut children = Vec::with_capacity(na);
            for action in 0..na as u32 {
                let arena = street.nodes[id].arena.iter();
                let arena = arena
                    .map(|&i| i + game.node_arena[i as usize].lock().children_offset + action)
                    .collect();
                children.push(self.add_node(game, street, line, depth + 1, arena, next)?);
            }
            street.nodes[id].kind = Kind::Action { player, children };
        }
        Ok(id)
    }
}

/// Nodes of one level, sorted by line: `first[l]` is the first one of line `l` or a later one.
pub(super) struct Level {
    pub first: Vec<u32>,
}

/// What the kernels need to walk a street for one traverser.
pub(super) struct StreetPass {
    pub nodes: Vec<NodeDesc>,
    pub acts: Vec<ActDesc>,
    pub slots: Vec<u32>,
    pub lines: Vec<LineDesc>,
    /// Opponent levels from the root down.
    pub forward: Vec<Level>,
    /// Traverser levels from the leaves up.
    pub backward: Vec<Level>,
    /// First reach and cfv slot of each line, plus the end.
    pub reach_slots: Vec<u32>,
    pub cfv_slots: Vec<u32>,
    /// Template nodes with a lock, in the order of `NodeDesc::lock`.
    pub locked: Vec<usize>,
}

/// Payoffs of the traverser at a terminal node, per combination.
struct Payoff {
    win: f64,
    lose: f64,
    tie: f64,
}

fn payoff(game: &PostFlopGame, arena: u32, player: usize) -> Payoff {
    let node = game.node_arena[arena as usize].lock();
    // `evaluate_internal` with the same expressions
    let (win, lose, tie) = if let Some(utility) = game.terminal_icm_utility_for_node(&node) {
        // Both players invest the same amount before a showdown, so a tie is worth zero and the
        // CPU does not add it either.
        (utility.win[player] as f64, utility.lose[player] as f64, 0.0)
    } else {
        let config = &game.tree_config;
        let pot = (config.starting_pot + 2 * node.amount) as f64;
        let half_pot = 0.5 * pot;
        let rake = (pot * config.rake_rate).min(config.rake_cap);
        (
            (half_pot - rake) / config.bubble_factor[player],
            -half_pot,
            -0.5 * rake,
        )
    };
    Payoff {
        win: win / game.num_combinations,
        lose: lose / game.num_combinations,
        tie: tie / game.num_combinations,
    }
}

struct PassBuilder<'a> {
    game: &'a PostFlopGame,
    street: &'a Street,
    own: usize,
    reach: Vec<u32>,
    /// Values of the node: its own slot, or the partial sum of an opponent node.
    cfv: Vec<u32>,
    next_reach: u32,
    next_cfv: u32,
}

impl PassBuilder<'_> {
    /// Gives slots to the subtree. `reach` is the slot that holds the opponent's reach.
    fn assign(&mut self, id: usize, reach: u32) {
        self.reach[id] = reach;
        let street = self.street;
        let new_cfv = match &street.nodes[id].kind {
            Kind::Action { player, children } if *player == self.own => {
                children.iter().for_each(|&c| self.assign(c, reach));
                true
            }
            Kind::Action { children, .. } => {
                let mut ends = false;
                for &c in children {
                    if matches!(street.nodes[c].kind, Kind::Fold { .. } | Kind::Showdown) {
                        ends = true;
                    } else {
                        let slot = self.next_reach;
                        self.next_reach += 1;
                        self.assign(c, slot);
                    }
                }
                ends
            }
            Kind::Chance => true,
            // The parent evaluates its terminal children; only a line's root needs a slot.
            Kind::Fold { .. } | Kind::Showdown => street.nodes[id].depth == 0,
        };
        if new_cfv {
            self.cfv[id] = self.next_cfv;
            self.next_cfv += 1;
        }
    }

    /// Slots that add up to the values of a node.
    fn sum_of(&self, id: usize, out: &mut Vec<u32>) {
        if self.cfv[id] != NONE {
            out.push(self.cfv[id]);
        }
        if let Kind::Action { player, children } = &self.street.nodes[id].kind {
            if *player != self.own {
                for &c in children {
                    let ends = matches!(
                        self.street.nodes[c].kind,
                        Kind::Fold { .. } | Kind::Showdown
                    );
                    if !ends {
                        self.sum_of(c, out);
                    }
                }
            }
        }
    }
}

impl StreetPass {
    /// `up` is the parent street with its reach and cfv slots.
    pub fn build(
        game: &PostFlopGame,
        street: &Street,
        own: usize,
        up: Option<(&[u32], &[u32])>,
    ) -> (Self, Vec<u32>, Vec<u32>) {
        let n = street.nodes.len();
        let mut b = PassBuilder {
            game,
            street,
            own,
            reach: vec![NONE; n],
            cfv: vec![NONE; n],
            next_reach: 0,
            next_cfv: 0,
        };
        let mut pass = StreetPass {
            nodes: Vec::new(),
            acts: Vec::new(),
            slots: Vec::new(),
            lines: Vec::new(),
            forward: Vec::new(),
            backward: Vec::new(),
            reach_slots: Vec::new(),
            cfv_slots: Vec::new(),
            locked: Vec::new(),
        };

        for line in &street.lines {
            pass.reach_slots.push(b.next_reach);
            pass.cfv_slots.push(b.next_cfv);
            let reach = b.next_reach;
            b.next_reach += 1;
            b.assign(line.root, reach);
        }
        pass.reach_slots.push(b.next_reach);
        pass.cfv_slots.push(b.next_cfv);

        for line in &street.lines {
            let slots = pass.slots.len() as u32;
            b.sum_of(line.root, &mut pass.slots);
            let (up_reach, up_cfv) = up.map_or((NONE, NONE), |(reach, cfv)| {
                (reach[line.parent], cfv[line.parent])
            });
            pass.lines.push(LineDesc {
                up_reach,
                up_cfv,
                reach: b.reach[line.root],
                slots,
                nslots: pass.slots.len() as u32 - slots,
                pad: 0,
            });
        }

        let depth = street.nodes.iter().map(|x| x.depth).max().unwrap_or(0);
        for d in 0..=depth {
            pass.push_level(&b, d, false);
        }
        for d in (0..=depth).rev() {
            pass.push_level(&b, d, true);
        }
        (pass, b.reach, b.cfv)
    }

    fn push_level(&mut self, b: &PassBuilder, depth: usize, backward: bool) {
        let street = b.street;
        let start = self.nodes.len();
        let mut first = Vec::with_capacity(street.lines.len() + 1);
        for (id, node) in street.nodes.iter().enumerate() {
            while first.len() <= node.line {
                first.push(self.nodes.len() as u32);
            }
            if node.depth != depth {
                continue;
            }
            match &node.kind {
                Kind::Action { player, children } if (*player == b.own) == backward => {
                    self.push_node(b, id, children, backward);
                }
                Kind::Showdown if depth == 0 && backward => self.push_runout(b, id),
                _ => {}
            }
        }
        while first.len() <= street.lines.len() {
            first.push(self.nodes.len() as u32);
        }
        if self.nodes.len() > start {
            let levels = if backward {
                &mut self.backward
            } else {
                &mut self.forward
            };
            levels.push(Level { first });
        }
    }

    fn push_node(&mut self, b: &PassBuilder, id: usize, children: &[usize], own: bool) {
        let node = &b.street.nodes[id];
        let mut desc = NodeDesc {
            store: node.store,
            scale: node.scale as u32,
            reach: b.reach[id],
            cfv: b.cfv[id],
            act: self.acts.len() as u32,
            na: children.len() as u32,
            lock: -1,
            ..Default::default()
        };
        if node.locked {
            desc.lock = self.locked.len() as i32;
            self.locked.push(id);
        }
        for &c in children {
            let child = &b.street.nodes[c];
            let act = match child.kind {
                Kind::Fold { folded } => {
                    let pay = payoff(b.game, child.arena[0], b.own);
                    desc.flags |= NODE_FOLD;
                    desc.af = if folded == b.own { pay.lose } else { pay.win } as f32;
                    ActDesc {
                        kind: ACT_FOLD,
                        ..Default::default()
                    }
                }
                Kind::Showdown => {
                    desc.set_showdown(payoff(b.game, child.arena[0], b.own));
                    ActDesc {
                        kind: ACT_SHOWDOWN,
                        ..Default::default()
                    }
                }
                _ if own => {
                    let a = self.slots.len() as u32;
                    b.sum_of(c, &mut self.slots);
                    ActDesc {
                        kind: ACT_CHILD,
                        a,
                        b: self.slots.len() as u32 - a,
                        pad: 0,
                    }
                }
                _ => ActDesc {
                    kind: ACT_CHILD,
                    a: b.reach[c],
                    ..Default::default()
                },
            };
            self.acts.push(act);
        }
        self.nodes.push(desc);
    }

    /// An all-in that runs out to the river: a showdown right at the line's root.
    fn push_runout(&mut self, b: &PassBuilder, id: usize) {
        let mut desc = NodeDesc {
            reach: b.reach[id],
            cfv: b.cfv[id],
            act: self.acts.len() as u32,
            na: 1,
            flags: NODE_NO_STORE,
            lock: -1,
            ..Default::default()
        };
        desc.set_showdown(payoff(b.game, b.street.nodes[id].arena[0], b.own));
        self.acts.push(ActDesc {
            kind: ACT_SHOWDOWN,
            ..Default::default()
        });
        self.nodes.push(desc);
    }

    pub fn bytes(&self, boards: usize) -> u64 {
        (std::mem::size_of_val(&self.nodes[..])
            + std::mem::size_of_val(&self.acts[..])
            + std::mem::size_of_val(&self.slots[..])
            + std::mem::size_of_val(&self.lines[..])
            + self.locked.len() * boards * 8) as u64
    }
}

impl NodeDesc {
    fn set_showdown(&mut self, pay: Payoff) {
        self.flags |= NODE_SHOWDOWN;
        self.aw = pay.win as f32;
        self.al = pay.lose as f32;
        self.at = pay.tie as f32;
    }
}

/// Lines and parent boards that are processed together.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tile {
    pub lines: (usize, usize),
    pub boards: (usize, usize),
    /// Boards of the parent street.
    pub parents: (usize, usize),
}

/// Splits a street so that the temporaries of a tile take about `target` bytes.
pub(super) fn tiles(
    pass: &StreetPass,
    boards: &StreetBoards,
    own: usize,
    target: u64,
) -> Vec<Tile> {
    let (so, sp) = (boards.stride[own ^ 1] as u64, boards.stride[own] as u64);
    let lines = pass.lines.len();
    let num_boards = boards.boards.len();
    let parents = boards.first_child.len().max(2) - 1;
    let per_board = |l0: usize, l1: usize| {
        4 * ((pass.reach_slots[l1] - pass.reach_slots[l0]) as u64 * so
            + (pass.cfv_slots[l1] - pass.cfv_slots[l0]) as u64 * sp)
    };
    let mut out = Vec::new();
    let mut l0 = 0;
    while l0 < lines {
        let mut l1 = l0 + 1;
        while l1 < lines && per_board(l0, l1 + 1) * num_boards as u64 <= target {
            l1 += 1;
        }
        let bytes = per_board(l0, l1) * num_boards as u64;
        if boards.first_child.is_empty() || bytes <= target {
            out.push(Tile {
                lines: (l0, l1),
                boards: (0, num_boards),
                parents: (0, parents),
            });
        } else {
            let split = (bytes.div_ceil(target.max(1)) as usize).clamp(1, parents);
            for i in 0..split {
                let (p0, p1) = (i * parents / split, (i + 1) * parents / split);
                out.push(Tile {
                    lines: (l0, l1),
                    boards: (
                        boards.first_child[p0] as usize,
                        boards.first_child[p1] as usize,
                    ),
                    parents: (p0, p1),
                });
            }
        }
        l0 = l1;
    }
    out
}

pub(super) fn tile_bytes(pass: &StreetPass, tile: &Tile, so: usize, sp: usize) -> (u64, u64) {
    let boards = (tile.boards.1 - tile.boards.0) as u64;
    let (l0, l1) = tile.lines;
    let slots = |s: &[u32]| (s[l1] - s[l0]) as u64;
    (
        slots(&pass.reach_slots) * boards * so as u64 * 4,
        slots(&pass.cfv_slots) * boards * sp as u64 * 4,
    )
}
