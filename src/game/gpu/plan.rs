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
use crate::utility::into_par_iter;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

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
    /// First element of board 0 in the regret and strategy arrays, and its first scale.
    pub store: u64,
    pub sums: u64,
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
    /// Elements of the regret and of the strategy arrays, and scales of the regrets.
    pub num_elements: u64,
    pub num_sums: u64,
    pub num_scales: u64,
}

pub(super) fn chunks(stride: usize) -> usize {
    stride.div_ceil(CHUNK)
}

/// Actions whose strategy sums are stored, as `sum_rows` in `kernels.cu`.
pub(super) fn sum_rows(actions: usize, compressed: bool) -> usize {
    if compressed && actions > 1 {
        actions - 1
    } else {
        actions
    }
}

impl Line {
    /// Reach and value slots of the chance node, given the pass of the parent street. A game that
    /// begins on the river has a chance node of its own, with one slot of each.
    fn up(&self, up: Option<&StreetPass>) -> (u32, u32) {
        up.map_or((0, 0), |up| (up.reach[self.parent], up.cfv[self.parent]))
    }
}

impl Tree {
    pub fn build(game: &PostFlopGame, compressed: bool) -> Result<Self, GpuError> {
        let mut tree = Tree {
            streets: Vec::new(),
            num_elements: 0,
            num_sums: 0,
            num_scales: 0,
        };
        let mut roots = vec![(usize::MAX, vec![0u32])];
        for tables in build_streets(game) {
            // The arena takes hundreds of MiB: reading it is what takes time.
            let line = |i: usize| LineTree::read(game, &tables, roots[i].1.clone(), compressed);
            let lines: Vec<_> = into_par_iter(0..roots.len()).map(line).collect();
            let mut street = Street {
                tables,
                nodes: Vec::new(),
                lines: Vec::new(),
            };
            let mut next = Vec::new();
            for ((parent, _), line) in roots.into_iter().zip(lines) {
                tree.add_line(&mut street, parent, line?, &mut next);
            }
            tree.streets.push(street);
            roots = next;
        }
        if tree.num_scales > u32::MAX as u64 {
            return Err(GpuError::Unsupported("the tree is too large".into()));
        }
        Ok(tree)
    }

    fn add_line(
        &mut self,
        street: &mut Street,
        parent: usize,
        line: LineTree,
        next: &mut Vec<(usize, Vec<u32>)>,
    ) {
        let root = street.nodes.len();
        street.lines.push(Line { root, parent });
        street.nodes.extend(line.nodes.into_iter().map(|mut node| {
            node.store += self.num_elements;
            node.sums += self.num_sums;
            node.scale += self.num_scales;
            if let Kind::Action { children, .. } = &mut node.kind {
                children.iter_mut().for_each(|child| *child += root);
            }
            node
        }));
        next.extend(line.next.into_iter().map(|(id, arena)| (root + id, arena)));
        self.num_elements += line.num_elements;
        self.num_sums += line.num_sums;
        self.num_scales += line.num_scales;
    }
}

/// The betting tree of one line of a street, with positions from its own beginning.
#[derive(Default)]
struct LineTree {
    nodes: Vec<TreeNode>,
    /// Chance nodes, with the arena index of what follows on each board of the next street.
    next: Vec<(usize, Vec<u32>)>,
    num_elements: u64,
    num_sums: u64,
    num_scales: u64,
    compressed: bool,
}

impl LineTree {
    /// `arena`: its first node on each board.
    fn read(
        game: &PostFlopGame,
        tables: &StreetBoards,
        arena: Vec<u32>,
        compressed: bool,
    ) -> Result<Self, GpuError> {
        let mut line = Self {
            compressed,
            ..Default::default()
        };
        line.add_node(game, tables, 0, arena)?;
        Ok(line)
    }

    fn add_node(
        &mut self,
        game: &PostFlopGame,
        tables: &StreetBoards,
        depth: usize,
        arena: Vec<u32>,
    ) -> Result<usize, GpuError> {
        let id = self.nodes.len();
        let node = game.node_arena[arena[0] as usize].lock();
        let mut same = arena.len() == tables.boards.len();
        let mut locked = false;
        // First child on each board, and how many there are.
        let mut children = Vec::with_capacity(arena.len());
        for &i in &arena {
            let other = game.node_arena[i as usize].lock();
            same &= other.player == node.player
                && other.amount == node.amount
                && (node.is_chance() || other.num_children == node.num_children);
            locked |= other.is_locked;
            children.push((i + other.children_offset, other.num_children as u32));
        }
        if !same {
            // `PostFlopGame::remove_lines` can remove a line on some turn or river cards only.
            return Err(GpuError::Unsupported(
                "the betting tree is not the same on every board".into(),
            ));
        }
        self.nodes.push(TreeNode {
            kind: Kind::Showdown,
            depth,
            arena,
            store: 0,
            sums: 0,
            scale: 0,
            locked: false,
        });

        if node.is_terminal() {
            if node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG {
                let folded = (node.player & PLAYER_MASK) as usize;
                self.nodes[id].kind = Kind::Fold { folded };
            }
        } else if node.is_chance() {
            self.nodes[id].kind = Kind::Chance;
            let children = children.iter().flat_map(|&(first, n)| first..first + n);
            self.next.push((id, children.collect()));
        } else {
            let player = node.player as usize;
            let na = node.num_actions();
            if na > MAX_ACTIONS {
                return Err(GpuError::Unsupported(format!(
                    "a node has {na} actions; the limit is {MAX_ACTIONS}"
                )));
            }
            let (boards, stride) = (tables.boards.len(), tables.stride[player]);
            self.nodes[id].store = self.num_elements;
            self.nodes[id].sums = self.num_sums;
            self.nodes[id].scale = self.num_scales;
            self.nodes[id].locked = locked;
            // Kernels load 16 bytes at once.
            let size = |rows: usize| ((boards * rows * stride) as u64).next_multiple_of(8);
            self.num_elements += size(na);
            self.num_sums += size(sum_rows(na, self.compressed));
            self.num_scales += (boards * chunks(stride)) as u64;

            let ids = (0..na as u32).map(|action| {
                let arena = children.iter().map(|&(first, _)| first + action).collect();
                self.add_node(game, tables, depth + 1, arena)
            });
            let children = ids.collect::<Result<_, _>>()?;
            self.nodes[id].kind = Kind::Action { player, children };
        }
        Ok(id)
    }
}

/// Nodes of one level.
pub(super) struct Level {
    pub node0: u32,
    pub num_nodes: u32,
}

/// The river after one line of the previous streets: its nodes in the order in which a block runs
/// them. Slots are vectors in the shared memory of the block.
pub(super) struct LineProgram {
    /// Template node that it begins with.
    pub root: usize,
    /// As in [`LineDesc`].
    pub up_reach: u32,
    pub up_cfv: u32,
    /// Slots of the root.
    pub reach: u32,
    pub out: u32,
    pub steps: Vec<RiverStep>,
}

impl LineProgram {
    /// How many `RiverOp` the program takes.
    pub fn entries(&self) -> usize {
        let entries = |step: &RiverStep| 1 + (step.acts.len() > OP_ACTIONS) as usize;
        self.steps.iter().map(entries).sum()
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<RiverLine>() + self.entries() * std::mem::size_of::<RiverOp>()
    }
}

/// A node of a river program.
pub(super) struct RiverStep {
    /// As in [`TreeNode`].
    pub store: u64,
    pub sums: u64,
    pub scale: u64,
    /// As in [`NodeDesc`].
    pub lock: i32,
    pub flags: u32,
    /// Fold, win, lose, tie.
    pub pay: [f32; 4],
    /// `ACT_*` and slot of each action: where its reach goes (opponent) or its values are
    /// (traverser).
    pub acts: Vec<(u32, u32)>,
    /// Slot of the opponent's reach.
    pub reach: u32,
    /// Slot of the values, if the node has any.
    pub cfv: Option<u32>,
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
    /// River only: the programs of the lines, instead of `nodes` and `acts`, and the vectors that
    /// they need at once.
    pub programs: Vec<LineProgram>,
    pub river_slots: RiverSlots,
    /// River only: the lines without decisions, in groups of `RUN_LINES`.
    pub runs: Vec<RunDesc>,
    /// Vectors per board in the reach and value buffers of the street.
    pub reach_slots: u32,
    pub cfv_slots: u32,
    /// The vectors of each template node, or `NONE`. Empty on the river.
    pub reach: Vec<u32>,
    pub cfv: Vec<u32>,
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
    /// `up` is the pass of the parent street.
    pub fn build(
        game: &PostFlopGame,
        street: &Street,
        own: usize,
        up: Option<&StreetPass>,
    ) -> Self {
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
        (pass.reach, pass.cfv) = (b.reach, b.cfv);
        pass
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
            sums: node.sums,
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
    ///
    /// The less shared memory a block takes, the more of them run at once. A slot that serves for
    /// reaches and for values is seldom empty, but has the length of the longest range.
    pub fn build_river(
        game: &PostFlopGame,
        street: &Street,
        own: usize,
        up: Option<&StreetPass>,
    ) -> Self {
        let apart = Self::river_with(game, street, own, up, [0, 1]);
        let together = Self::river_with(game, street, own, up, [0, 0]);
        if apart.river_slots.words < together.river_slots.words {
            apart
        } else {
            together
        }
    }

    fn river_with(
        game: &PostFlopGame,
        street: &Street,
        own: usize,
        up: Option<&StreetPass>,
        pools: [usize; 2],
    ) -> Self {
        let mut b = RiverBuilder {
            game,
            street,
            own,
            pass: StreetPass::default(),
            steps: Vec::new(),
            pools,
            used: Default::default(),
        };
        for line in &street.lines {
            let (up_reach, up_cfv) = line.up(up);
            if let Kind::Showdown = street.nodes[line.root].kind {
                let pay = payoff(game, street.nodes[line.root].arena[0], own);
                b.pass.runs.push(RunDesc {
                    up_reach,
                    up_cfv,
                    win: pay.win as f32,
                    lose: pay.lose as f32,
                    tie: pay.tie as f32,
                    pad: 0,
                });
                continue;
            }
            let reach = b.take(REACH);
            let out = b.emit(line.root, reach, true, None);
            b.free(VALUES, out);
            b.pass.programs.push(LineProgram {
                root: line.root,
                up_reach,
                up_cfv,
                reach,
                out,
                steps: std::mem::take(&mut b.steps),
            });
        }
        let stride = street.tables.stride;
        let [mut so, mut sp] = [stride[own ^ 1], stride[own]];
        if pools[REACH] == pools[VALUES] {
            (so, sp) = (so.max(sp), so.max(sp));
        }
        let reaches = b.used[0].len() * so;
        b.pass.river_slots = RiverSlots {
            pools: [(0, so), (pools[VALUES] * reaches, sp)],
            words: reaches + b.used[1].len() * sp,
        };
        let runs = b.pass.runs.len().next_multiple_of(RUN_LINES);
        b.pass.runs.resize(runs, RunDesc::NONE);
        b.pass
    }

    /// Splits the lines of the river into `n` groups with about the same work. Gives the first
    /// line of each group, and the end.
    pub fn group_lines(&mut self, n: usize) -> Vec<u32> {
        // Loading the reach of a line and adding up its values costs about as much as a node.
        let cost = |line: &LineProgram| line.steps.len() as u64 + 1;
        let mut lines = std::mem::take(&mut self.programs);
        lines.sort_by_key(|line| std::cmp::Reverse(cost(line)));
        let mut groups = Vec::new();
        groups.resize_with(n.clamp(1, lines.len().max(1)), || (0u64, Vec::new()));
        for line in lines {
            let least = groups.iter_mut().min_by_key(|group| group.0);
            let least = least.expect("there is a group");
            least.0 += cost(&line);
            least.1.push(line);
        }
        // Blocks start in this order: the long ones must not be the last.
        groups.sort_by_key(|group| std::cmp::Reverse(group.0));
        let mut first = vec![0];
        for (_, lines) in &groups {
            first.push(first[first.len() - 1] + lines.len() as u32);
        }
        self.programs = groups.into_iter().flat_map(|group| group.1).collect();
        let lines = self.programs.iter().map(|line| LineDesc {
            up_reach: line.up_reach,
            up_cfv: line.up_cfv,
            ..Default::default()
        });
        self.lines = lines.collect();
        first
    }

    pub fn bytes(&self, boards: usize) -> u64 {
        (std::mem::size_of_val(&self.nodes[..])
            + std::mem::size_of_val(&self.acts[..])
            + std::mem::size_of_val(&self.slots[..])
            + std::mem::size_of_val(&self.lines[..])
            + self.programs.iter().map(LineProgram::bytes).sum::<usize>()
            + std::mem::size_of_val(&self.runs[..])
            + self.locked.len() * boards * 8) as u64
    }
}

struct RiverBuilder<'a> {
    game: &'a PostFlopGame,
    street: &'a Street,
    own: usize,
    pass: StreetPass,
    /// Program of the current line.
    steps: Vec<RiverStep>,
    /// Which slots the reaches and the values take: the same, or each their own.
    pools: [usize; 2],
    /// Slots of the block that are taken at this point of the program.
    used: [Vec<bool>; 2],
}

impl RiverBuilder<'_> {
    fn take(&mut self, kind: usize) -> u32 {
        let pool = &mut self.used[self.pools[kind]];
        let free = pool.iter().position(|used| !used);
        let slot = free.unwrap_or_else(|| {
            pool.push(false);
            pool.len() - 1
        });
        pool[slot] = true;
        slot as u32
    }

    fn free(&mut self, kind: usize, slot: u32) {
        self.used[self.pools[kind]][slot as usize] = false;
    }

    /// About how many slots the subtree takes besides its reach and its result.
    fn need(&self, id: usize) -> usize {
        let Kind::Action { player, children } = &self.street.nodes[id].kind else {
            return 0;
        };
        let mut needs: Vec<usize> = self.going_on(children).map(|c| self.need(c)).collect();
        needs.sort_unstable_by_key(|&n| std::cmp::Reverse(n));
        let waiting = |i: usize, count: usize| {
            if *player == self.own {
                i + 1 // results of the previous children
            } else {
                count - i // reach of the next ones
            }
        };
        let count = needs.len();
        let needs = needs.iter().enumerate();
        needs.map(|(i, n)| waiting(i, count) + n).max().unwrap_or(0)
    }

    fn going_on<'c>(&'c self, children: &'c [usize]) -> impl Iterator<Item = usize> + 'c {
        let action = |c: &usize| matches!(self.street.nodes[*c].kind, Kind::Action { .. });
        children.iter().copied().filter(move |c| action(c))
    }

    fn op(&mut self, id: usize, children: &[usize], slots: &[(usize, u32)]) -> RiverStep {
        let node = &self.street.nodes[id];
        let mut desc = NodeDesc::default();
        let mut step = RiverStep {
            store: node.store,
            sums: node.sums,
            scale: node.scale,
            lock: -1,
            acts: Vec::with_capacity(children.len()),
            pay: [0.0; 4],
            reach: 0,
            cfv: None,
            flags: 0,
        };
        if node.locked {
            step.lock = self.pass.locked.len() as i32;
            self.pass.locked.push(id);
        }
        for &c in children {
            let child = &self.street.nodes[c];
            let end = self.pass.terminal(self.game, child, self.own, &mut desc);
            step.acts.push(match end {
                Some(end) => (end.kind, 0),
                None => {
                    let slot = slots.iter().find(|x| x.0 == c);
                    (ACT_CHILD, slot.expect("a slot").1)
                }
            });
        }
        step.pay = [desc.af, desc.aw, desc.al, desc.at];
        step.flags = desc.flags;
        step
    }

    /// Writes the program of a subtree that the opponent reaches with slot `reach`, which nobody
    /// else needs when `last`. Its values go to `out`, on top of what is there, or to a new slot.
    /// Gives that slot. The reach slot is free afterwards when `last`.
    fn emit(&mut self, id: usize, reach: u32, last: bool, out: Option<u32>) -> u32 {
        let street = self.street;
        let ends = |op: &RiverStep| op.flags & (NODE_FOLD | NODE_SHOWDOWN) != 0;
        match &street.nodes[id].kind {
            Kind::Action { player, children } if *player == self.own => {
                // The child that needs most slots first: the results of the others would wait.
                let mut order: Vec<usize> = self.going_on(children).collect();
                order.sort_by_key(|&c| std::cmp::Reverse(self.need(c)));
                let mut slots = Vec::new();
                let last_child = last && order.len() == children.len();
                for (i, &c) in order.iter().enumerate() {
                    let last = last_child && i + 1 == order.len();
                    slots.push((c, self.emit(c, reach, last, None)));
                }
                let mut op = self.op(id, children, &slots);
                slots.iter().for_each(|x| self.free(VALUES, x.1));
                // The values are written after everything is read. The last child freed the reach
                // if this node does not read it.
                if last && ends(&op) {
                    self.free(REACH, reach);
                }
                let to = out.unwrap_or_else(|| self.take(VALUES));
                op.reach = if ends(&op) { reach } else { 0 };
                op.cfv = Some(to);
                op.flags |= NODE_OWN | if out.is_some() { NODE_ADD } else { 0 };
                self.steps.push(op);
                to
            }
            Kind::Action { children, .. } => {
                // Its reach is read before that of its children is written.
                if last {
                    self.free(REACH, reach);
                }
                let mut order: Vec<usize> = self.going_on(children).collect();
                order.sort_by_key(|&c| std::cmp::Reverse(self.need(c)));
                let slots: Vec<_> = order.into_iter().map(|c| (c, self.take(REACH))).collect();
                let mut op = self.op(id, children, &slots);
                op.reach = reach;
                let mut to = out;
                if ends(&op) {
                    let slot = out.unwrap_or_else(|| self.take(VALUES));
                    op.cfv = Some(slot);
                    if out.is_some() {
                        op.flags |= NODE_ADD;
                    }
                    to = Some(slot);
                }
                self.steps.push(op);
                for (c, slot) in slots {
                    to = Some(self.emit(c, slot, true, to));
                }
                to.expect("a node has actions")
            }
            _ => unreachable!("the parent handles its terminal children"),
        }
    }
}
