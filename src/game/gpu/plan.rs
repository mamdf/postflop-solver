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

impl Line {
    /// Reach and value slots of the chance node, given those of the parent street. A game that
    /// begins on the river has a chance node of its own, with one slot of each.
    fn up(&self, up: Option<(&[u32], &[u32])>) -> (u32, u32) {
        up.map_or((0, 0), |(reach, cfv)| {
            (reach[self.parent], cfv[self.parent])
        })
    }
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

/// Nodes of one level.
pub(super) struct Level {
    pub node0: u32,
    pub num_nodes: u32,
}

/// What the kernels need to walk a street for one traverser.
#[derive(Default)]
pub(super) struct StreetPass {
    pub nodes: Vec<NodeDesc>,
    pub acts: Vec<ActDesc>,
    pub slots: Vec<u32>,
    pub lines: Vec<LineDesc>,
    /// Opponent levels from the root down. Empty on the river.
    pub forward: Vec<Level>,
    /// Traverser levels from the leaves up. Empty on the river.
    pub backward: Vec<Level>,
    /// Vectors per board in the reach and value buffers of the street.
    pub reach_slots: u32,
    pub cfv_slots: u32,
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
            // The parent evaluates its terminal children.
            Kind::Fold { .. } | Kind::Showdown => false,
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
        let mut pass = StreetPass::default();

        for line in &street.lines {
            let reach = b.next_reach;
            b.next_reach += 1;
            b.assign(line.root, reach);
        }
        pass.reach_slots = b.next_reach;
        pass.cfv_slots = b.next_cfv;

        for line in &street.lines {
            let slots = pass.slots.len() as u32;
            b.sum_of(line.root, &mut pass.slots);
            let (up_reach, up_cfv) = line.up(up);
            pass.lines.push(LineDesc {
                up_reach,
                up_cfv,
                reach: b.reach[line.root],
                slots,
                nslots: pass.slots.len() as u32 - slots,
                ..Default::default()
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
        for (id, node) in street.nodes.iter().enumerate() {
            if node.depth != depth {
                continue;
            }
            match &node.kind {
                Kind::Action { player, children } if (*player == b.own) == backward => {
                    self.push_node(b, id, children, backward);
                }
                _ => {}
            }
        }
        if self.nodes.len() > start {
            let levels = if backward {
                &mut self.backward
            } else {
                &mut self.forward
            };
            levels.push(Level {
                node0: start as u32,
                num_nodes: (self.nodes.len() - start) as u32,
            });
        }
    }

    fn push_node(&mut self, b: &PassBuilder, id: usize, children: &[usize], own: bool) {
        let mut desc = self.describe(b.street, id, children.len());
        desc.reach = b.reach[id];
        desc.cfv = b.cfv[id];
        for &c in children {
            let act = match self.terminal(b.game, &b.street.nodes[c], b.own, &mut desc) {
                Some(act) => act,
                None if own => {
                    let a = self.slots.len() as u32;
                    b.sum_of(c, &mut self.slots);
                    ActDesc {
                        kind: ACT_CHILD,
                        a,
                        b: self.slots.len() as u32 - a,
                        pad: 0,
                    }
                }
                None => ActDesc {
                    kind: ACT_CHILD,
                    a: b.reach[c],
                    ..Default::default()
                },
            };
            self.acts.push(act);
        }
        self.nodes.push(desc);
    }

    /// The fields of a node that do not depend on its slots.
    fn describe(&mut self, street: &Street, id: usize, num_actions: usize) -> NodeDesc {
        let node = &street.nodes[id];
        let mut desc = NodeDesc {
            store: node.store,
            scale: node.scale as u32,
            act: self.acts.len() as u32,
            na: num_actions as u32,
            lock: -1,
            ..Default::default()
        };
        if node.locked {
            desc.lock = self.locked.len() as i32;
            self.locked.push(id);
        }
        desc
    }

    /// Adds the payoffs of a terminal child to `desc`. `None` if the hand goes on.
    fn terminal(
        &self,
        game: &PostFlopGame,
        child: &TreeNode,
        own: usize,
        desc: &mut NodeDesc,
    ) -> Option<ActDesc> {
        let kind = match child.kind {
            Kind::Fold { folded } => {
                let pay = payoff(game, child.arena[0], own);
                desc.flags |= NODE_FOLD;
                desc.af = if folded == own { pay.lose } else { pay.win } as f32;
                ACT_FOLD
            }
            Kind::Showdown => {
                let pay = payoff(game, child.arena[0], own);
                desc.flags |= NODE_SHOWDOWN;
                desc.aw = pay.win as f32;
                desc.al = pay.lose as f32;
                desc.at = pay.tie as f32;
                ACT_SHOWDOWN
            }
            _ => return None,
        };
        Some(ActDesc {
            kind,
            ..Default::default()
        })
    }

    /// The river: a program per line, which one block runs from beginning to end.
    pub fn build_river(
        game: &PostFlopGame,
        street: &Street,
        own: usize,
        up: Option<(&[u32], &[u32])>,
    ) -> Result<Self, GpuError> {
        let mut b = RiverBuilder {
            game,
            street,
            own,
            pass: StreetPass::default(),
            reach: Slots::default(),
            values: Slots::default(),
        };
        let mut lines = Vec::new();
        for line in &street.lines {
            let (up_reach, up_cfv) = line.up(up);
            let op0 = b.pass.nodes.len() as u32;
            let (reach, value) = (b.reach.take(), b.values.take());
            b.emit(line.root, reach, value, false);
            b.reach.free(reach);
            b.values.free(value);
            lines.push(LineDesc {
                up_reach,
                up_cfv,
                op0,
                nops: b.pass.nodes.len() as u32 - op0,
                ..Default::default()
            });
        }
        if b.reach.used.len() > REACH_SLOTS || b.values.used.len() > VALUE_SLOTS {
            return Err(GpuError::Unsupported(
                "the river tree has too many bet sizes".into(),
            ));
        }
        // Blocks start in this order: the long ones must not be the last.
        lines.sort_by_key(|line| std::cmp::Reverse(line.nops));
        b.pass.lines = lines;
        Ok(b.pass)
    }

    pub fn bytes(&self, boards: usize) -> u64 {
        (std::mem::size_of_val(&self.nodes[..])
            + std::mem::size_of_val(&self.acts[..])
            + std::mem::size_of_val(&self.slots[..])
            + std::mem::size_of_val(&self.lines[..])
            + self.locked.len() * boards * 8) as u64
    }
}

/// Slots of a river block, taken and freed while the program is written.
#[derive(Default)]
struct Slots {
    used: Vec<bool>,
}

impl Slots {
    fn take(&mut self) -> u32 {
        let free = self.used.iter().position(|used| !used);
        let slot = free.unwrap_or_else(|| {
            self.used.push(false);
            self.used.len() - 1
        });
        self.used[slot] = true;
        slot as u32
    }

    fn free(&mut self, slot: u32) {
        self.used[slot as usize] = false;
    }
}

struct RiverBuilder<'a> {
    game: &'a PostFlopGame,
    street: &'a Street,
    own: usize,
    pass: StreetPass,
    reach: Slots,
    values: Slots,
}

impl RiverBuilder<'_> {
    /// Value slots that the subtree takes besides its result.
    fn need(&self, id: usize) -> usize {
        let Kind::Action { player, children } = &self.street.nodes[id].kind else {
            return 0;
        };
        let mut needs: Vec<usize> = self.going_on(children).map(|c| self.need(c)).collect();
        if *player != self.own {
            return needs.into_iter().max().unwrap_or(0);
        }
        needs.sort_unstable_by_key(|&n| std::cmp::Reverse(n));
        needs
            .iter()
            .enumerate()
            .map(|(i, n)| i + 1 + n)
            .max()
            .unwrap_or(0)
    }

    fn going_on<'c>(&'c self, children: &'c [usize]) -> impl Iterator<Item = usize> + 'c {
        let action = |c: &usize| matches!(self.street.nodes[*c].kind, Kind::Action { .. });
        children.iter().copied().filter(move |c| action(c))
    }

    /// Writes the program of a subtree that the opponent reaches with slot `reach`. Its values go
    /// to slot `out`, on top of what is there when `add`.
    fn emit(&mut self, id: usize, reach: u32, out: u32, add: bool) {
        let street = self.street;
        let node = &street.nodes[id];
        let add_flag = |add| if add { NODE_ADD } else { 0 };
        match &node.kind {
            Kind::Action { player, children } if *player == self.own => {
                // The child that needs most slots first: the results of the others would wait.
                let mut order: Vec<usize> = self.going_on(children).collect();
                order.sort_by_key(|&c| std::cmp::Reverse(self.need(c)));
                let mut slots = std::collections::HashMap::new();
                for c in order {
                    let slot = self.values.take();
                    self.emit(c, reach, slot, false);
                    slots.insert(c, slot);
                }
                let mut desc = self.pass.describe(street, id, children.len());
                desc.reach = reach;
                desc.cfv = out;
                desc.flags = NODE_OWN | add_flag(add);
                for c in children {
                    let child = &street.nodes[*c];
                    let act = self.pass.terminal(self.game, child, self.own, &mut desc);
                    self.pass.acts.push(act.unwrap_or_else(|| ActDesc {
                        kind: ACT_CHILD,
                        a: slots[c],
                        ..Default::default()
                    }));
                }
                self.pass.nodes.push(desc);
                slots.into_values().for_each(|slot| self.values.free(slot));
            }
            Kind::Action { children, .. } => {
                let mut desc = self.pass.describe(street, id, children.len());
                desc.reach = reach;
                let mut next = Vec::new();
                for &c in children {
                    let child = &street.nodes[c];
                    let act = self.pass.terminal(self.game, child, self.own, &mut desc);
                    self.pass.acts.push(act.unwrap_or_else(|| {
                        let slot = self.reach.take();
                        next.push((c, slot));
                        ActDesc {
                            kind: ACT_CHILD,
                            a: slot,
                            ..Default::default()
                        }
                    }));
                }
                let ends = desc.flags & (NODE_FOLD | NODE_SHOWDOWN) != 0;
                desc.cfv = if ends { out } else { NONE };
                desc.flags |= add_flag(add);
                self.pass.nodes.push(desc);
                let mut add = add || ends;
                for (c, slot) in next {
                    self.emit(c, slot, out, add);
                    self.reach.free(slot);
                    add = true;
                }
            }
            // An all-in that runs out to the river: a showdown right at the line's root.
            _ => {
                let mut desc = NodeDesc {
                    reach,
                    cfv: out,
                    act: self.pass.acts.len() as u32,
                    na: 1,
                    lock: -1,
                    ..Default::default()
                };
                let act = self.pass.terminal(self.game, node, self.own, &mut desc);
                desc.flags |= NODE_OWN | NODE_NO_STORE | add_flag(add);
                self.pass.acts.extend(act);
                self.pass.nodes.push(desc);
            }
        }
    }
}
