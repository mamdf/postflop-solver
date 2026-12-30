//! Runs Discounted CFR on the device: same updates, in the same order, as `solve_step`.

use super::abi::*;
use super::commit::Commit;
use super::device::*;
use super::plan::*;
use super::river::{groups_fit, programs, Place, Program};
use super::tables::StreetBoards;
use super::*;
use crate::interface::*;
use crate::range::Range;
use crate::solver::DiscountParams;

/// Hand and chance tables of a street on the device.
struct TableBuffers {
    boards: Buffer,
    cards: [Buffer; 2],
    same: [Buffer; 2],
    lohi: [Buffer; 2],
    pos: [Buffer; 2],
    list: [Buffer; 2],
    start: [Buffer; 2],
    gather: [Buffer; 2],
    back: [Buffer; 2],
    back_board: Buffer,
}

/// Node lists of a street for one traverser, on the device.
pub(super) struct PassBuffers {
    pub(super) plan: StreetPass,
    nodes: Buffer,
    /// River only.
    programs: Vec<Program>,
    acts: Buffer,
    slots: Buffer,
    lines: Buffer,
    runs: Buffer,
    lock_index: Buffer,
}

/// Reach and value vectors of a street.
pub(super) struct Vectors {
    reach: Buffer,
    pub(super) cfv: Buffer,
}

/// What a traversal does at the traverser's nodes.
#[derive(Clone, Copy)]
pub(super) enum Mode {
    /// Regret matching and update.
    Solve {
        alpha: f32,
        beta: f32,
        keep: f32,
        gain: f32,
    },
    /// Values of the average strategy.
    Average,
    /// Values of the best response to the average strategy.
    Best,
    /// As `Average`, leaving the values of each action where the regrets were, and those of the
    /// river roots at `roots`, by line and board. All of them are multiplied by
    /// [`GpuSolver::save_unit`].
    Save { roots: u64 },
}

/// A game being solved on a GPU.
///
/// The solver keeps its own copy of the regrets and strategies; the game only changes in
/// [`finalize`](Self::finalize) and [`write_back`](Self::write_back).
pub struct GpuSolver {
    pub(super) device: Device,
    pub(super) compressed: bool,
    raked: bool,
    pub(super) streets: Vec<Street>,
    pub(super) passes: [Vec<PassBuffers>; 2],
    tables: Vec<TableBuffers>,
    pub(super) strat: Buffer,
    pub(super) regret: Buffer,
    pub(super) rscale: Buffer,
    /// Largest sum that a strategy of each player can have by now: that of the hands that always
    /// took the same action. 16-bit strategies are fractions of it.
    pub(super) strat_total: [f64; 2],
    pub(super) pending: [Vec<f64>; 2],
    /// Vectors of the flop and turn. A game that begins on the river has a single entry, for the
    /// chance node that comes before it.
    pub(super) vectors: Vec<Vectors>,
    /// Cards that win and lose for each pair of hands, for each traverser.
    equity: [Buffer; 2],
    /// Values of the river blocks, when several share a line and a turn board.
    river_parts: Buffer,
    /// Blocks per turn board, for each traverser.
    split: [Split; 2],
    /// Lock rows of each street.
    locks: Vec<Buffer>,
    root_reach: [Buffer; 2],
    root_weights: [Vec<f32>; 2],
    vram_bytes: u64,
    config: GpuConfig,
    pub(super) shape: Shape,
    pub(super) locks_fingerprint: u64,
    pub(super) merged: Option<MergedSuits>,
    /// [`locks::first_hands`] of each street and player, empty if no suits are merged.
    pub(super) first_hands: Vec<[Buffer; 2]>,
    profile: std::sync::Mutex<Option<Profile>>,
    _commit: Commit,
}

/// What two games must have in common for the storage of one to be read as that of the other.
#[derive(PartialEq)]
pub(super) struct Shape {
    board: [Card; 5],
    /// With the board, they also decide the suits that the game merges.
    ranges: [Range; 2],
    num_nodes: [u64; 3],
    num_storage: [u64; 3],
    tree: String,
}

impl Shape {
    pub(super) fn of(game: &PostFlopGame) -> Self {
        let (cards, [a, b, c]) = (&game.card_config, game.card_config.flop);
        let lines = (&game.added_lines, &game.removed_lines);
        Self {
            board: [a, b, c, cards.turn, cards.river],
            ranges: cards.range,
            num_nodes: game.num_nodes,
            num_storage: [
                game.num_storage,
                game.num_storage_ip,
                game.num_storage_chance,
            ],
            tree: format!("{:?} {lines:?}", game.tree_config),
        }
    }
}

/// Probability of each card that begins a street, `chance_factor` in the CPU solver: the cards that
/// neither player nor the board can hold.
const CHANCE: [f32; 3] = [1.0, 1.0 / 45.0, 1.0 / 44.0];

/// Iterations after which `step` evens out the hands that differ in merged suits. The rounding
/// separates them and the iterations make the difference grow, although a game that merges suits is
/// only right if they play the same. A solve measures the exploitability as often, right after it, so
/// that it is that of the strategy which the game gets.
pub(super) const MERGE_EVERY: u32 = 10;

const FORWARD: usize = 0;
const BACKWARD: usize = 1;
const RIVER: usize = 2;

/// How the river of a turn board is shared by several blocks.
#[derive(Default)]
struct Split {
    /// First line of each group, and the end.
    groups: Vec<u32>,
    /// Parts of the river cards.
    parts: usize,
}

impl Split {
    fn new(pass: &mut StreetPass, blocks: usize, cards: usize) -> Self {
        let lines = pass.programs.len().max(1);
        // The lines of a group share the tables of a board, and the cards of a part share the sum
        // of their values.
        let groups = (blocks as f64 * lines as f64 / cards as f64).sqrt() * 0.5;
        let mut wanted = (groups.ceil() as usize).clamp(1, lines);
        let mut groups = pass.group_lines(wanted);
        // The programs of a group must fit in a launch.
        while wanted < lines && !groups_fit(pass, &groups) {
            wanted += wanted.div_ceil(4);
            groups = pass.group_lines(wanted.min(lines));
        }
        let parts = blocks.div_ceil(groups.len() - 1).clamp(1, cards);
        Self { groups, parts }
    }
}

/// The node lists and sizes of a game, before anything is allocated.
struct Layout {
    tree: Tree,
    passes: [Vec<StreetPass>; 2],
    /// Elements of the reach and value buffers of each street.
    vectors: Vec<[usize; 2]>,
    split: [Split; 2],
    river_parts: usize,
    /// Bytes of the equity table of each traverser.
    equity: [usize; 2],
    /// Shared memory of a river block, for each traverser.
    shared: [SharedLayout; 2],
    /// The suits that every strategy treats the same.
    merged: Option<MergedSuits>,
    compressed: bool,
    bytes: u64,
}

impl Layout {
    fn new(game: &PostFlopGame, config: &GpuConfig) -> Result<Self, GpuError> {
        let compressed = match game.is_memory_allocated() {
            Some(compressed) => compressed,
            None => config.compression,
        };
        let tree = Tree::build(game)?;
        let mut passes = [Vec::new(), Vec::new()];
        for (own, passes) in passes.iter_mut().enumerate() {
            for street in &tree.streets {
                let up = passes.last();
                passes.push(if street.tables.street == 2 {
                    StreetPass::build_river(game, street, own, up)
                } else {
                    StreetPass::build(game, street, own, up)
                });
            }
        }

        let river = tree.streets.len() - 1;
        let mut vectors = vec![[0; 2]; river.max(1)];
        let mut split = [Split::default(), Split::default()];
        let mut river_parts = 0;
        let mut shared = [SharedLayout::default(); 2];
        for own in 0..2 {
            let streets = &tree.streets;
            let [so, sp] = [own ^ 1, own].map(|p| move |i: usize| streets[i].tables.stride[p]);
            for (i, size) in vectors.iter_mut().enumerate() {
                let boards = tree.streets[i].tables.boards.len();
                let slots = match &passes[own][i] {
                    _ if river == 0 => [1, 1],
                    pass => [pass.reach_slots as usize, pass.cfv_slots as usize],
                };
                size[0] = size[0].max(slots[0] * boards * so(i));
                size[1] = size[1].max(slots[1] * boards * sp(i));
            }
            let tables = &tree.streets[river].tables;
            let parents = tables.first_child.len() - 1;
            let children = tables.first_child.windows(2).map(|w| w[1] - w[0]).max();
            let pass = &mut passes[own][river];
            split[own] = Split::new(
                pass,
                config.river_blocks.div_ceil(parents),
                children.unwrap_or(1) as usize,
            );
            let up = river.saturating_sub(1);
            shared[own] = river_shared(pass, so(river), sp(river), so(up));
            if split[own].parts > 1 {
                let up = sp(up);
                river_parts = river_parts.max(pass.lines.len() * parents * split[own].parts * up);
            }
        }

        let merged = game.merged_suits.as_ref();
        let uneven = merged.is_some_and(|merged| locks::split_merged_suits(merged, game));
        let merged = merged.filter(|_| !uneven).cloned();

        // Equity tables, if somebody can be all-in before the river.
        let mut equity = [0; 2];
        if river > 0 && !passes[0][river].runs.is_empty() {
            if uneven {
                return Err(GpuError::Unsupported(
                    "locks that are not the same for the suits that the game merges".into(),
                ));
            }
            let up = &tree.streets[river - 1].tables;
            for (own, bytes) in equity.iter_mut().enumerate() {
                // `struct Equity` in `kernels.cu`.
                let row = up.stride[own ^ 1].next_multiple_of(16);
                let symmetric =
                    RunDesc::kernel(&passes[own][river].runs) == Kernel::RunoutSymmetric;
                let pair = if symmetric { 1 } else { 2 };
                *bytes = pair * up.boards.len() * up.stride[own].next_multiple_of(32) * row;
            }
        }

        let element = if compressed { 2 } else { 4 };
        let mut bytes = 2 * element * tree.num_elements;
        if compressed {
            bytes += 4 * tree.num_scales;
        }
        bytes += (equity[0] + equity[1]) as u64;
        bytes += 4 * (vectors.iter().flatten().sum::<usize>() + river_parts) as u64;
        for (i, street) in tree.streets.iter().enumerate() {
            bytes += street.tables.bytes() + 4 * locks::num_values(game, street) as u64;
            let boards = street.tables.boards.len();
            bytes += passes.iter().map(|p| p[i].bytes(boards)).sum::<u64>();
            if merged.is_some() {
                bytes += 2 * (boards * street.tables.stride.iter().sum::<usize>()) as u64;
            }
        }
        if std::env::var("LAYOUT").is_ok() {
            for own in 0..2 {
                let s = |p: usize| tree.streets.iter().map(|x| x.tables.stride[p]).collect::<Vec<_>>();
                eprintln!("traverser {own}: opp {:?} own {:?} slots {:?} shared {} lines {} parts {}", s(own ^ 1), s(own),
                    passes[own][river].river_slots, shared[own].bytes, passes[own][river].programs.len(), split[own].parts);
            }
        }
        Ok(Self {
            tree,
            passes,
            vectors,
            split,
            river_parts,
            equity,
            shared,
            merged,
            compressed,
            bytes,
        })
    }
}

impl GpuSolver {
    /// Copies the tree and the locks of `game` to the GPU, with every regret and strategy at zero.
    ///
    /// Fails with [`GpuError::OutOfMemory`] before allocating when the game does not fit in the
    /// limits of `config`.
    pub fn new(game: &PostFlopGame, config: &GpuConfig) -> Result<Self, GpuError> {
        if !game.is_ready() {
            return Err(GpuError::Unsupported(
                "the game is not ready to be solved".into(),
            ));
        }
        check_supported(game)?;
        let device = open(config)?;
        let budget = config.budget(&device)?;
        let layout = Layout::new(game, config)?;
        if layout.shared.iter().any(|s| s.bytes > device.max_shared()) {
            return Err(GpuError::Unsupported(
                "the river tree has too many bet sizes for these ranges".into(),
            ));
        }
        if layout.bytes > budget {
            return Err(GpuError::OutOfMemory {
                needed: layout.bytes,
                available: budget,
            });
        }
        Self::with_layout(game, device, layout, config)
    }

    fn with_layout(
        game: &PostFlopGame,
        device: Device,
        layout: Layout,
        config: &GpuConfig,
    ) -> Result<Self, GpuError> {
        let Layout {
            tree,
            passes,
            vectors: sizes,
            split,
            river_parts,
            equity,
            shared,
            merged,
            compressed,
            bytes,
        } = layout;
        let Tree {
            mut streets,
            num_elements,
            num_scales,
        } = tree;
        let d = &device;
        let commit = Commit::new(game);

        let storage = num_elements as usize * if compressed { 2 } else { 4 };
        let scales = if compressed {
            num_scales as usize * 4
        } else {
            0
        };
        let strat = d.alloc_zeroed(storage)?;
        let regret = d.alloc_zeroed(storage)?;
        let rscale = d.alloc_zeroed(scales)?;

        let mut vectors = Vec::new();
        for [reach, cfv] in sizes {
            vectors.push(Vectors {
                reach: d.alloc(4 * reach)?,
                cfv: d.alloc(4 * cfv)?,
            });
        }
        let river_parts = d.alloc(4 * river_parts)?;
        let equity = [d.alloc_zeroed(equity[0])?, d.alloc_zeroed(equity[1])?];

        let mut tables = Vec::new();
        let mut lock_values = Vec::new();
        let mut lock_rows = Vec::new();
        let mut first_hands = Vec::new();
        for street in &mut streets {
            tables.push(TableBuffers::new(d, &mut street.tables)?);
            let (values, rows) = locks::upload(game, d, street)?;
            lock_values.push(values);
            lock_rows.push(rows);
            let first = |player| match &merged {
                Some(merged) => d.upload_new(&locks::first_hands(merged, game, street, player)),
                None => Ok(Buffer::empty()),
            };
            first_hands.push([first(0)?, first(1)?]);
        }

        let mut uploaded = [Vec::new(), Vec::new()];
        for (own, passes) in passes.into_iter().enumerate() {
            for (i, mut plan) in passes.into_iter().enumerate() {
                let boards = streets[i].tables.boards.len();
                let element = if compressed { 2 } else { 4 };
                // The kernels do not apply the probability of the river cards to the reach.
                let chance = if i > 0 { CHANCE[2] } else { CHANCE[0] };
                for run in &mut plan.runs {
                    for pay in [&mut run.win, &mut run.lose, &mut run.tie] {
                        *pay *= chance;
                    }
                }
                for step in plan.programs.iter_mut().flat_map(|line| &mut line.steps) {
                    step.pay = step.pay.map(|pay| pay * chance);
                }
                let place = |step: &RiverStep| {
                    let own_node = step.flags & NODE_OWN != 0;
                    let player = if own_node { own } else { own ^ 1 };
                    Place {
                        regret: regret.ptr() + element * step.store,
                        strat: strat.ptr() + element * step.store,
                        scale: rscale.ptr() + 4 * step.scale,
                        step: (step.acts.len() * streets[i].tables.stride[player]) as u32,
                    }
                };
                let programs = if plan.programs.is_empty() {
                    Vec::new()
                } else {
                    let first_child = &streets[i].tables.first_child;
                    let groups = &split[own].groups;
                    programs(d, own, &plan, groups, first_child, &shared[own], place)?
                };
                let mut index = Vec::with_capacity(plan.locked.len() * boards);
                for id in &plan.locked {
                    index.extend_from_slice(&lock_rows[i][id]);
                }
                uploaded[own].push(PassBuffers {
                    nodes: d.upload_new(&plan.nodes)?,
                    programs,
                    acts: d.upload_new(&plan.acts)?,
                    slots: d.upload_new(&plan.slots)?,
                    lines: d.upload_new(&plan.lines)?,
                    runs: d.upload_new(&plan.runs)?,
                    lock_index: d.upload_new(&index)?,
                    plan,
                });
            }
        }

        // initial reach, in the hand order of the root street
        let root = &streets[0].tables;
        let root_weights = [0, 1].map(|p| {
            let mut weights = vec![0.0; root.stride[p]];
            for (cell, &h) in weights.iter_mut().zip(&root.order[0][p]) {
                *cell = game.initial_weights[p][h as usize];
            }
            weights
        });
        let root_reach = [
            d.upload_new(&root_weights[0])?,
            d.upload_new(&root_weights[1])?,
        ];

        let solver = Self {
            compressed,
            raked: game.is_raked() || game.uses_custom_terminal_utility(),
            streets,
            passes: uploaded,
            tables,
            strat,
            regret,
            rscale,
            strat_total: [0.0; 2],
            pending: Default::default(),
            vectors,
            river_parts,
            equity,
            split,
            locks: lock_values,
            root_reach,
            root_weights,
            vram_bytes: bytes,
            config: config.clone(),
            shape: Shape::of(game),
            locks_fingerprint: locks::fingerprint(game),
            merged,
            first_hands,
            profile: Default::default(),
            _commit: commit,
            device,
        };
        solver.fill_equity()?;
        Ok(solver)
    }

    fn fill_equity(&self) -> Result<(), GpuError> {
        let river = self.streets.len() - 1;
        for own in 0..2 {
            if self.equity[own].bytes() == 0 {
                continue;
            }
            let params = self.params(own, river, Mode::Average);
            let threads = 128;
            let row = (params.up_so as usize).next_multiple_of(16);
            let kernel = match RunDesc::kernel(&self.passes[own][river].plan.runs) {
                Kernel::RunoutSymmetric => Kernel::EquityDiff,
                _ => Kernel::Equity,
            };
            self.launch(&Launch {
                kernel,
                params: &params,
                blocks: params.up_boards as usize * (params.up_sp as usize).div_ceil(threads),
                threads,
                shared: 2 * row,
                constants: None,
            })?;
        }
        self.device.sync()
    }

    /// Name of the GPU.
    pub fn device_name(&self) -> String {
        self.device.name()
    }

    /// Device memory that the solver holds, in bytes.
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// What it may still take now: others can have taken some since it was built.
    pub(super) fn spare_vram(&self) -> Result<u64, GpuError> {
        let max = self.config.max_vram.unwrap_or(u64::MAX);
        let free = self.config.budget(&self.device)?;
        Ok(free.min(max.saturating_sub(self.vram_bytes)))
    }

    /// One iteration, as [`solve_step`](crate::solve_step).
    pub fn step(&mut self, current_iteration: u32) -> Result<(), GpuError> {
        for player in 0..2 {
            self.step_player(player, current_iteration)?;
        }
        if (current_iteration + 1) % MERGE_EVERY == 0 {
            self.merge_hands(true)?;
        }
        self.device.sync()
    }

    /// Lab: after half an iteration of `own`, the nodes of each line of the river on each turn board
    /// and the part of the opponent's range that gets there.
    pub fn lab_lines(&mut self, own: usize, current_iteration: u32) -> Vec<(usize, f64)> {
        self.step_player(own, current_iteration).unwrap();
        self.device.sync().unwrap();
        let river = self.streets.len() - 1;
        let up = river - 1;
        let boards = self.streets[up].tables.boards.len();
        let so = self.streets[up].tables.stride[own ^ 1];
        let total: f64 = self.root_weights[own ^ 1].iter().map(|&x| x as f64).sum();
        let mut out = Vec::new();
        for line in &self.passes[own][river].plan.programs {
            let mut reach = vec![0f32; boards * so];
            self.device.download(&self.vectors[up].reach, line.up_reach as usize * boards * so, &mut reach).unwrap();
            for b in reach.chunks(so) {
                out.push((line.steps.len(), b.iter().map(|&x| x as f64).sum::<f64>() / total));
            }
        }
        out
    }

    /// The half of an iteration that updates one player.
    pub(super) fn step_player(
        &mut self,
        player: usize,
        current_iteration: u32,
    ) -> Result<(), GpuError> {
        let params = DiscountParams::new(current_iteration);
        // Lab: the average takes one strategy of each `stride`, with the weight of all of them.
        let stride = crate::solver::STRIDE.load(std::sync::atomic::Ordering::Relaxed);
        self.pending[player].push(params.gamma_t as f64);
        let take = self.pending[player].len() >= stride as usize;
        let (mut decay, mut weight) = (1.0, 0.0);
        for g in &self.pending[player] { decay *= g; weight = weight * g + 1.0; }
        let before = decay * self.strat_total[player];
        let after = before + weight;
        let (keep, gain) = if !take {
            (1.0, 0.0)
        } else if self.compressed {
            ((before / after) as f32, (weight * u16::MAX as f64 / after) as f32)
        } else {
            (decay as f32, weight as f32)
        };
        let after = if take { self.pending[player].clear(); after } else { self.strat_total[player] };
        self.strat_total[player] = after;
        let mode = Mode::Solve {
            alpha: params.alpha_t,
            beta: params.beta_t,
            keep,
            gain,
        };
        self.traverse(player, mode)
    }

    /// Exploitability of the average strategy, as
    /// [`compute_exploitability`](crate::compute_exploitability).
    pub fn exploitability(&mut self) -> Result<f32, GpuError> {
        let best = self.root_ev(Mode::Best)?;
        if !self.raked {
            return Ok((best[0] + best[1]) * 0.5);
        }
        let current = self.root_ev(Mode::Average)?;
        Ok(((best[0] - current[0]) + (best[1] - current[1])) * 0.5)
    }

    /// Expected values of the average strategy, as
    /// [`compute_current_ev`](crate::compute_current_ev).
    pub fn current_ev(&mut self) -> Result<[f32; 2], GpuError> {
        self.root_ev(Mode::Average)
    }

    /// Expected values of the best responses, as [`compute_mes_ev`](crate::compute_mes_ev).
    pub fn mes_ev(&mut self) -> Result<[f32; 2], GpuError> {
        self.root_ev(Mode::Best)
    }

    fn root_ev(&mut self, mode: Mode) -> Result<[f32; 2], GpuError> {
        let mut ev = [0.0; 2];
        for (player, ev) in ev.iter_mut().enumerate() {
            self.traverse(player, mode)?;
            let plan = &self.passes[player][0].plan;
            let slots = if self.streets.len() == 1 {
                &[0][..]
            } else {
                let line = plan.lines[0];
                &plan.slots[line.slots as usize..][..line.nslots as usize]
            };
            let weights = &self.root_weights[player];
            let mut values = vec![0f32; weights.len()];
            let mut sum = 0.0;
            for &slot in slots {
                // the root street has a single board
                let at = slot as usize * values.len();
                self.device
                    .download(&self.vectors[0].cfv, at, &mut values)?;
                sum += values
                    .iter()
                    .zip(weights)
                    .fold(0.0, |a, (&v, &w)| a + v as f64 * w as f64);
            }
            *ev = sum as f32;
        }
        Ok(ev)
    }

    /// The kernels lose precision where the opponent's reach is below `NO_REACH`, which no iteration
    /// notices. But the values that a solve leaves are divided by that reach when somebody looks at
    /// a line that is almost never played, so they are computed with a larger one. 16-bit
    /// strategies do not go that low, and their kernels need reaches of up to 1.
    pub(super) fn save_unit(&self) -> f32 {
        if self.compressed {
            1.0
        } else {
            (1u64 << 60) as f32
        }
    }

    pub(super) fn traverse(&mut self, own: usize, mode: Mode) -> Result<(), GpuError> {
        let root = &self.root_reach[own ^ 1];
        let reach = &self.vectors[0].reach;
        if let Mode::Save { .. } = mode {
            let weights = self.root_weights[own ^ 1].iter();
            let weights: Vec<_> = weights.map(|x| x * self.save_unit()).collect();
            self.device.upload(reach, 0, &weights)?;
        } else {
            self.device.copy(reach, root, root.bytes())?;
        }
        let river = self.streets.len() - 1;
        for i in 0..river {
            if i > 0 {
                self.chance(own, i, mode, Kernel::ChanceFwd)?;
            }
            self.levels(own, i, mode, true)?;
        }
        self.river(own, river, mode)?;
        for i in (0..river).rev() {
            self.levels(own, i, mode, false)?;
            if i > 0 {
                self.chance(own, i, mode, Kernel::ChanceBwd)?;
            }
        }
        Ok(())
    }

    /// The opponent's nodes of the flop or turn, or the traverser's.
    fn levels(&self, own: usize, i: usize, mode: Mode, forward: bool) -> Result<(), GpuError> {
        let plan = &self.passes[own][i].plan;
        let tables = &self.streets[i].tables;
        let [so, sp] = [tables.stride[own ^ 1], tables.stride[own]];
        let mut params = self.params(own, i, mode);
        let (levels, kernel) = if forward {
            (&plan.forward, self.kernel_of(mode, FORWARD))
        } else {
            (&plan.backward, self.kernel_of(mode, BACKWARD))
        };
        let shared = SharedLayout::new(so, 0, so, [0; 2]);
        params.sh_s = shared.s as u32;
        for level in levels {
            (params.node0, params.n_nodes) = (level.node0, level.num_nodes);
            self.launch(&Launch {
                kernel,
                params: &params,
                blocks: level.num_nodes as usize * tables.boards.len(),
                threads: threads_for(so.max(sp)),
                shared: shared.bytes,
                constants: None,
            })?;
        }
        Ok(())
    }

    /// From the flop to the turn, or back.
    fn chance(&self, own: usize, i: usize, mode: Mode, kernel: Kernel) -> Result<(), GpuError> {
        let mut params = self.params(own, i, mode);
        params.n_nodes = self.passes[own][i].plan.lines.len() as u32;
        let (boards, p) = match kernel {
            Kernel::ChanceFwd => (params.n_boards, own ^ 1),
            _ => (params.up_boards, own),
        };
        let stride = |i: usize| self.streets[i].tables.stride[p];
        let longest = stride(i).max(stride(i - 1));
        self.launch(&Launch {
            kernel,
            params: &params,
            blocks: (params.n_nodes * boards) as usize,
            threads: threads_for(longest),
            shared: 4 * (longest + 4),
            constants: None,
        })
    }

    fn river(&self, own: usize, i: usize, mode: Mode) -> Result<(), GpuError> {
        let mut params = self.params(own, i, mode);
        let plan = &self.passes[own][i].plan;
        self.runouts(params, &plan.runs)?;
        let lines = plan.lines.len();
        let general = params.alpha == 0.0 || !plan.locked.is_empty();
        params.n_nodes = lines as u32;
        let split = &self.split[own];
        params.n_parts = split.parts as u32;
        let [so, sp, uso, usp] =
            [params.so, params.sp, params.up_so, params.up_sp].map(|x| x as usize);
        let shared = river_shared(plan, so, sp, uso);
        params.sh_s = shared.s as u32;
        for program in &self.passes[own][i].programs {
            params.constants = program.constants.buffer.ptr();
            params.n_groups = program.num_groups;
            (params.c_boards, params.c_lines, params.c_ops) =
                (program.boards, program.lines, program.ops);
            self.launch(&Launch {
                kernel: match self.kernel_of(mode, RIVER) {
                    // Their `keep` of 1 changes nothing.
                    Kernel::RiverSolveI16 | Kernel::RiverRegretsI16 if general => {
                        Kernel::RiverGeneralI16
                    }
                    Kernel::RiverSolveF32 | Kernel::RiverRegretsF32 if general => {
                        Kernel::RiverGeneralF32
                    }
                    kernel => kernel,
                },
                params: &params,
                blocks: program.num_groups as usize * split.parts * params.up_boards as usize,
                threads: threads_for(so.max(sp).max(uso).max(usp)),
                shared: shared.bytes,
                constants: Some(&program.constants),
            })?;
        }
        if split.parts > 1 {
            self.launch(&Launch {
                kernel: Kernel::RiverSum,
                params: &params,
                blocks: lines * params.up_boards as usize,
                threads: threads_for(usp),
                shared: 0,
                constants: None,
            })?;
        }
        Ok(())
    }

    /// All-ins that wait for the river.
    fn runouts(&self, mut params: Params, runs: &[RunDesc]) -> Result<(), GpuError> {
        params.n_groups = (runs.len() / RUN_LINES) as u32;
        let hands = params.up_sp as usize;
        let threads = hands.next_multiple_of(32).min(512);
        let row = (params.up_so as usize).next_multiple_of(16);
        self.launch(&Launch {
            kernel: RunDesc::kernel(runs),
            params: &params,
            blocks: params.up_boards as usize * params.n_groups as usize * hands.div_ceil(threads),
            threads,
            shared: 4 * RUN_LINES * row,
            constants: None,
        })
    }

    pub(super) fn launch(&self, launch: &Launch) -> Result<(), GpuError> {
        let mut profile = self.profile.lock().unwrap_or_else(|e| e.into_inner());
        let Some(profile) = profile.as_mut() else {
            return self.device.launch(launch);
        };
        self.device.sync()?;
        let start = std::time::Instant::now();
        self.device.launch(launch)?;
        self.device.sync()?;
        let entry = profile.entry(KERNELS[launch.kernel as usize]).or_default();
        entry.0 += 1;
        entry.1 += launch.blocks;
        entry.2 += start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Runs one iteration waiting for each launch. Gives the launches, blocks and seconds of
    /// each kernel. Only for tuning: the waits make the iteration slower.
    pub fn profile_step(
        &mut self,
        current_iteration: u32,
    ) -> Result<Vec<(&'static str, usize, usize, f64)>, GpuError> {
        self.profile = Some(Profile::new()).into();
        let result = self.step(current_iteration);
        let profile = std::mem::take(&mut self.profile).into_inner();
        let profile = profile.ok().flatten().unwrap_or_default();
        result?;
        Ok(profile
            .into_iter()
            .map(|(k, (n, b, s))| (k, n, b, s))
            .collect())
    }

    /// The kernel of a phase: [`FORWARD`], [`BACKWARD`] or [`RIVER`].
    fn kernel_of(&self, mode: Mode, phase: usize) -> Kernel {
        use Kernel::*;
        let [i16, f32] = match mode {
            // `keep` and `gain` would leave the average as it is.
            Mode::Solve { gain, .. } if gain == 0.0 => [
                [FwdI16, OwnRegretsI16, RiverRegretsI16],
                [FwdF32, OwnRegretsF32, RiverRegretsF32],
            ],
            Mode::Solve { .. } => [
                [FwdI16, OwnSolveI16, RiverSolveI16],
                [FwdF32, OwnSolveF32, RiverSolveF32],
            ],
            Mode::Average => [
                [FwdAvgI16, OwnEvI16, RiverEvI16],
                [FwdAvgF32, OwnEvF32, RiverEvF32],
            ],
            Mode::Best => [
                [FwdAvgI16, OwnBest, RiverBestI16],
                [FwdAvgF32, OwnBest, RiverBestF32],
            ],
            Mode::Save { .. } => [
                [FwdAvgI16, OwnSaveI16, RiverSaveI16],
                [FwdAvgF32, OwnSaveF32, RiverSaveF32],
            ],
        };
        (if self.compressed { i16 } else { f32 })[phase]
    }

    fn params(&self, own: usize, i: usize, mode: Mode) -> Params {
        let opp = own ^ 1;
        let (pass, t) = (&self.passes[own][i], &self.tables[i]);
        let tables = &self.streets[i].tables;
        let mut p = Params {
            strat: self.strat.ptr(),
            regret: self.regret.ptr(),
            rscale: self.rscale.ptr(),
            nodes: pass.nodes.ptr(),
            acts: pass.acts.ptr(),
            slots: pass.slots.ptr(),
            lines: pass.lines.ptr(),
            boards: t.boards.ptr(),
            cards_own: t.cards[own].ptr(),
            cards_opp: t.cards[opp].ptr(),
            same_own: t.same[own].ptr(),
            lohi_own: t.lohi[own].ptr(),
            pos_own: t.pos[own].ptr(),
            list_opp: t.list[opp].ptr(),
            start_opp: t.start[opp].ptr(),
            gather: t.gather[opp].ptr(),
            back: t.back[own].ptr(),
            back_board: t.back_board.ptr(),
            equity: self.equity[own].ptr(),
            runs: pass.runs.ptr(),
            back_opp: t.back[opp].ptr(),
            lock_index: pass.lock_index.ptr(),
            lock_data: self.locks[i].ptr(),
            n_boards: tables.boards.len() as u32,
            so: tables.stride[opp] as u32,
            sp: tables.stride[own] as u32,
            n_cards: tables.num_cards as u32,
            player: own as u32,
            chance: CHANCE[if i > 0 { tables.street } else { 0 }],
            ..Default::default()
        };
        if tables.street == 2 {
            p.cfv = self.river_parts.ptr();
            if let (Mode::Save { roots }, PLAYER_IP) = (mode, own as u8) {
                p.reach = roots;
            }
        } else {
            p.reach = self.vectors[i].reach.ptr();
            p.cfv = self.vectors[i].cfv.ptr();
        }
        if i > 0 || tables.street == 2 {
            let up = i.saturating_sub(1);
            let boards = &self.streets[up].tables;
            p.up_reach = self.vectors[up].reach.ptr();
            p.up_cfv = self.vectors[up].cfv.ptr();
            p.up_boards = boards.boards.len() as u32;
            p.up_so = boards.stride[opp] as u32;
            p.up_sp = boards.stride[own] as u32;
            p.up_cards_own = self.tables[up].cards[own].ptr();
            p.up_cards_opp = self.tables[up].cards[opp].ptr();
        }
        if let Mode::Solve {
            alpha,
            beta,
            keep,
            gain,
        } = mode
        {
            (p.alpha, p.beta, p.keep, p.gain) = (alpha, beta, keep, gain);
        }
        p
    }
}

impl TableBuffers {
    /// Uploads the tables and frees the host copies that are no longer needed.
    fn new(d: &Device, t: &mut StreetBoards) -> Result<Self, GpuError> {
        fn take<T: Pod>(d: &Device, v: &mut [Vec<T>; 2]) -> Result<[Buffer; 2], GpuError> {
            let [a, b] = std::mem::take(v);
            Ok([d.upload_new(&a)?, d.upload_new(&b)?])
        }
        Ok(Self {
            boards: d.upload_new(&t.boards)?,
            cards: take(d, &mut t.cards)?,
            same: take(d, &mut t.same)?,
            lohi: take(d, &mut t.lohi)?,
            pos: take(d, &mut t.pos)?,
            list: take(d, &mut t.list)?,
            start: take(d, &mut t.start)?,
            gather: take(d, &mut t.gather)?,
            back: take(d, &mut t.back)?,
            back_board: d.upload_new(&std::mem::take(&mut t.back_board))?,
        })
    }
}

fn river_shared(plan: &StreetPass, so: usize, sp: usize, up_so: usize) -> SharedLayout {
    SharedLayout::new(so, sp, so.max(sp).max(up_so), plan.river_slots)
}

/// Threads of a block: each one handles four hands.
pub(super) fn threads_for(stride: usize) -> usize {
    stride.div_ceil(4).max(1).div_ceil(32) * 32
}

/// Device memory that solving `game` needs, in bytes.
pub fn vram_required(game: &PostFlopGame, config: &GpuConfig) -> Result<u64, GpuError> {
    check_supported(game)?;
    Ok(Layout::new(game, config)?.bytes)
}
