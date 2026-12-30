//! Runs Discounted CFR on the device: same updates, in the same order, as `solve_step`.

use super::abi::*;
use super::device::*;
use super::locks::{MergedSuits, MERGED_SUITS_TOLERANCE};
use super::plan::*;
use super::river::{groups_fit, programs, Place, Program};
use super::tables::StreetBoards;
use super::*;
use crate::interface::*;
use crate::range::Range;
use crate::solver::DiscountParams;
use crate::utility::into_par_iter;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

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
struct PassBuffers {
    plan: StreetPass,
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
struct Vectors {
    reach: Buffer,
    cfv: Buffer,
}

/// What a traversal does at the traverser's nodes.
#[derive(Clone, Copy)]
enum Mode {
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
}

/// A game being solved on a GPU.
///
/// The solver keeps its own copy of the regrets and strategies; the game only changes in
/// [`write_back`](Self::write_back).
pub struct GpuSolver {
    device: Device,
    compressed: bool,
    raked: bool,
    streets: Vec<Street>,
    passes: [Vec<PassBuffers>; 2],
    tables: Vec<TableBuffers>,
    strat: Buffer,
    regret: Buffer,
    rscale: Buffer,
    /// Largest sum that a strategy of each player can have by now: that of the hands that always
    /// took the same action. 16-bit strategies are fractions of it.
    strat_total: [f64; 2],
    /// Vectors of the flop and turn. A game that begins on the river has a single entry, for the
    /// chance node that comes before it.
    vectors: Vec<Vectors>,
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
    shape: Shape,
    locks_fingerprint: u64,
    merged: Option<MergedSuits>,
    profile: std::sync::Mutex<Option<Profile>>,
}

/// What two games must have in common for the storage of one to be read as that of the other.
#[derive(PartialEq)]
struct Shape {
    board: [Card; 5],
    /// With the board, they also decide the suits that the game merges.
    ranges: [Range; 2],
    num_nodes: [u64; 3],
    num_storage: [u64; 3],
    tree: String,
}

impl Shape {
    fn of(game: &PostFlopGame) -> Self {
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
            let mut up: Option<(Vec<u32>, Vec<u32>)> = None;
            for street in &tree.streets {
                let slots = up.as_ref().map(|(r, c)| (&r[..], &c[..]));
                if street.tables.street == 2 {
                    passes.push(StreetPass::build_river(game, street, own, slots));
                } else {
                    let (pass, reach, cfv) = StreetPass::build(game, street, own, slots);
                    up = Some((reach, cfv));
                    passes.push(pass);
                }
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

        let merged = MergedSuits::of(game);
        let asymmetry = merged.as_ref().map_or(0.0, |merged| merged.asymmetry(game));

        // Equity tables, if somebody can be all-in before the river.
        let mut equity = [0; 2];
        if river > 0 && !passes[0][river].runs.is_empty() {
            if asymmetry > MERGED_SUITS_TOLERANCE {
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
        }
        Ok(Self {
            tree,
            passes,
            vectors,
            split,
            river_parts,
            equity,
            shared,
            merged: merged.filter(|_| asymmetry == 0.0),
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
        Self::with_layout(game, device, layout)
    }

    fn with_layout(game: &PostFlopGame, device: Device, layout: Layout) -> Result<Self, GpuError> {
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
        for street in &mut streets {
            tables.push(TableBuffers::new(d, &mut street.tables)?);
            let (values, rows) = locks::upload(game, d, street)?;
            lock_values.push(values);
            lock_rows.push(rows);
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
            vectors,
            river_parts,
            equity,
            split,
            locks: lock_values,
            root_reach,
            root_weights,
            vram_bytes: bytes,
            shape: Shape::of(game),
            locks_fingerprint: locks::fingerprint(game),
            merged,
            profile: Default::default(),
            device,
        };
        solver.fill_equity()?;
        game.touch_storage();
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

    /// One iteration, as [`solve_step`](crate::solve_step).
    pub fn step(&mut self, current_iteration: u32) -> Result<(), GpuError> {
        for player in 0..2 {
            self.step_player(player, current_iteration)?;
        }
        self.device.sync()
    }

    /// The half of an iteration that updates one player.
    pub(super) fn step_player(
        &mut self,
        player: usize,
        current_iteration: u32,
    ) -> Result<(), GpuError> {
        let params = DiscountParams::new(current_iteration);
        let before = params.gamma_t as f64 * self.strat_total[player];
        let after = before + 1.0;
        let (keep, gain) = if self.compressed {
            ((before / after) as f32, (u16::MAX as f64 / after) as f32)
        } else {
            (params.gamma_t, 1.0)
        };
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

    fn traverse(&mut self, own: usize, mode: Mode) -> Result<(), GpuError> {
        let root = &self.root_reach[own ^ 1];
        self.device
            .copy(&self.vectors[0].reach, root, root.bytes())?;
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
        let shared = SharedLayout::new(so, so, 0);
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
        (params.sh_s, params.sh_folds) = (shared.s as u32, shared.folds as u32);
        for program in &self.passes[own][i].programs {
            params.constants = program.constants.buffer.ptr();
            params.n_groups = program.num_groups;
            (params.c_boards, params.c_lines, params.c_ops) =
                (program.boards, program.lines, program.ops);
            self.launch(&Launch {
                kernel: match self.kernel_of(mode, RIVER) {
                    Kernel::RiverSolveI16 if general => Kernel::RiverGeneralI16,
                    Kernel::RiverSolveF32 if general => Kernel::RiverGeneralF32,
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

    fn launch(&self, launch: &Launch) -> Result<(), GpuError> {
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

    /// Continues from the regrets and strategies of `game`, such as those of a solve that
    /// [`write_back`](Self::write_back) stored with its regrets.
    pub fn load_state(&mut self, game: &PostFlopGame) -> Result<(), GpuError> {
        self.check_storage(game)?;
        if self.compressed {
            self.strat_total = [0.0; 2];
            for node in self.streets.iter().flat_map(|street| &street.nodes) {
                if let Kind::Action { player, .. } = node.kind {
                    let total = &mut self.strat_total[player];
                    for &i in &node.arena {
                        let scale = game.node_arena[i as usize].lock().strategy_scale();
                        *total = total.max(scale as f64);
                    }
                }
            }
        }
        for street in &self.streets {
            for node in &street.nodes {
                let Kind::Action { player, children } = &node.kind else {
                    continue;
                };
                let row = self.rows(street, node, *player, children.len());
                let arena = |board: usize| game.node_arena[node.arena[board] as usize].lock();
                if self.compressed {
                    let total = self.strat_total[*player] as f32;
                    row.load(&self.strat, |b| {
                        let node = arena(b);
                        let ratio = if total > 0.0 {
                            node.strategy_scale() / total
                        } else {
                            0.0
                        };
                        let values = node.strategy_compressed().iter();
                        values.map(|&x| (x as f32 * ratio + 0.5) as u16).collect()
                    })?;
                    row.load(&self.regret, |b| arena(b).regrets_compressed().to_vec())?;
                    row.load_scale(&self.rscale, |b| arena(b).regret_scale())?;
                } else {
                    row.load(&self.strat, |b| arena(b).strategy().to_vec())?;
                    row.load(&self.regret, |b| arena(b).regrets().to_vec())?;
                }
            }
        }
        Ok(())
    }

    fn check_storage(&self, game: &PostFlopGame) -> Result<(), GpuError> {
        if game.is_memory_allocated() != Some(self.compressed) || !game.is_ready() {
            return Err(GpuError::Unsupported(
                "the storage of the game changed since the solver was built".into(),
            ));
        }
        if Shape::of(game) != self.shape {
            return Err(GpuError::Unsupported(
                "the solver was built for another game".into(),
            ));
        }
        Ok(())
    }

    fn rows<'a>(
        &'a self,
        street: &'a Street,
        node: &'a TreeNode,
        player: usize,
        na: usize,
    ) -> Rows<'a> {
        Rows {
            solver: self,
            street,
            node,
            player,
            na,
        }
    }

    /// Copies the strategies to `game`, which must be the game that the solver was built from.
    /// [`finalize`](crate::finalize) then computes the expected values as after a CPU solve.
    ///
    /// Fails if the locks changed since then: they need a new solver. If the GPU fails, the game is
    /// left without iterations.
    ///
    /// The regrets are only needed to go on solving on the CPU.
    pub fn write_back(
        &self,
        game: &mut PostFlopGame,
        include_regrets: bool,
    ) -> Result<(), GpuError> {
        self.check_storage(game)?;
        if locks::fingerprint(game) != self.locks_fingerprint {
            return Err(GpuError::Unsupported(
                "the locks of the game changed since the solver was built".into(),
            ));
        }
        let copied = self.copy_to(game, include_regrets);
        if copied.is_err() {
            game.forget_iterations();
        }
        copied
    }

    fn copy_to(&self, game: &PostFlopGame, include_regrets: bool) -> Result<(), GpuError> {
        for street in &self.streets {
            for node in &street.nodes {
                let Kind::Action { player, children } = &node.kind else {
                    continue;
                };
                let row = self.rows(street, node, *player, children.len());
                let same = |node: &PostFlopNode| {
                    let merged = self.merged.as_ref();
                    merged.map_or(&[][..], |merged| merged.representatives(node))
                };
                if self.compressed {
                    let scale = self.strat_total[*player] as f32;
                    row.copy(&self.strat, |board, values| {
                        let mut node = game.node_arena[node.arena[board] as usize].lock();
                        let same = same(&node);
                        put(node.strategy_compressed_mut(), values, same);
                        node.set_strategy_scale(scale);
                    })?;
                    if include_regrets {
                        row.copy_regrets(|board, values, scale| {
                            let mut node = game.node_arena[node.arena[board] as usize].lock();
                            let same = same(&node);
                            put(node.regrets_compressed_mut(), values, same);
                            node.set_regret_scale(scale);
                        })?;
                    }
                } else {
                    row.copy(&self.strat, |board, values| {
                        let mut node = game.node_arena[node.arena[board] as usize].lock();
                        let same = same(&node);
                        put(node.strategy_mut(), values, same);
                    })?;
                    if include_regrets {
                        row.copy(&self.regret, |board, values| {
                            let mut node = game.node_arena[node.arena[board] as usize].lock();
                            let same = same(&node);
                            put(node.regrets_mut(), values, same);
                        })?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(feature = "rayon")]
fn into_par_chunks<T: Send>(
    data: &mut [T],
    size: usize,
) -> impl IndexedParallelIterator<Item = (usize, &mut [T])> {
    data.par_chunks_mut(size).enumerate()
}

#[cfg(not(feature = "rayon"))]
fn into_par_chunks<T>(data: &mut [T], size: usize) -> impl Iterator<Item = (usize, &mut [T])> {
    data.chunks_mut(size).enumerate()
}

/// Writes `(hand index, value)` pairs over a zeroed row. Each hand then gets the values of the one
/// that `same` gives for it: hands that differ in merged suits play the same, and the CPU stores
/// exactly the same for them, but the rounding of the GPU does not.
fn put<T: Copy + Default>(dst: &mut [T], src: &[(u32, T)], same: &[u32]) {
    dst.fill(T::default());
    for &(i, x) in src {
        dst[i as usize] = x;
    }
    if !same.is_empty() {
        for row in dst.chunks_exact_mut(same.len()) {
            for (hand, &other) in same.iter().enumerate() {
                row[hand] = row[other as usize];
            }
        }
    }
}

/// One node of the betting tree on every board of its street.
struct Rows<'a> {
    solver: &'a GpuSolver,
    street: &'a Street,
    node: &'a TreeNode,
    player: usize,
    na: usize,
}

impl Rows<'_> {
    fn stride(&self) -> usize {
        self.street.tables.stride[self.player]
    }

    fn order(&self, board: usize) -> &[u16] {
        let tables = &self.street.tables;
        &tables.order[tables.boards[board].tab as usize][self.player]
    }

    /// Uploads the row that `f` gives for each board.
    fn load<T: Pod + Default>(
        &self,
        values: &Buffer,
        f: impl Fn(usize) -> Vec<T> + Sync + Send,
    ) -> Result<(), GpuError> {
        let (na, stride) = (self.na, self.stride());
        let hands = self.solver.hands(self.player);
        let mut data = vec![T::default(); self.node.arena.len() * na * stride];
        into_par_chunks(&mut data, na * stride).for_each(|(b, out)| {
            let row = f(b);
            for a in 0..na {
                for (i, &h) in self.order(b).iter().enumerate() {
                    out[place(i, a, na)] = row[a * hands + h as usize];
                }
            }
        });
        self.solver
            .device
            .upload(values, self.node.store as usize, &data)
    }

    fn load_scale(&self, scales: &Buffer, f: impl Fn(usize) -> f32) -> Result<(), GpuError> {
        let nc = chunks(self.stride());
        let data: Vec<f32> = (0..self.node.arena.len() * nc).map(|i| f(i / nc)).collect();
        self.solver
            .device
            .upload(scales, self.node.scale as usize, &data)
    }

    /// Hands `f` the 16-bit regrets of each board, which have a scale per chunk, with a single one.
    fn copy_regrets(
        &self,
        f: impl Fn(usize, &[(u32, i16)], f32) + Sync + Send,
    ) -> Result<(), GpuError> {
        let (stride, solver) = (self.stride(), self.solver);
        let nc = chunks(stride);
        let mut scale = vec![0f32; self.node.arena.len() * nc];
        solver
            .device
            .download(&solver.rscale, self.node.scale as usize, &mut scale)?;
        let limit = i16::MAX as f32;
        self.each_board(&solver.regret, |b, row: &[i16]| {
            let scale = &scale[b * nc..(b + 1) * nc];
            let whole = scale.iter().fold(0.0, |a, &x| f32::max(a, x));
            let ratio: Vec<f32> = scale
                .iter()
                .map(|x| if whole > 0.0 { x / whole } else { 0.0 })
                .collect();
            let values = self.in_arena(b, |at, hand| {
                let x = row[at] as f32 * ratio[hand / CHUNK];
                x.clamp(-limit, limit).round() as i16
            });
            f(b, &values, whole);
        })
    }

    /// Hands `f` the values of each board, with their positions in the arrays of the CPU.
    fn copy<T: Pod + Default>(
        &self,
        values: &Buffer,
        f: impl Fn(usize, &[(u32, T)]) + Sync + Send,
    ) -> Result<(), GpuError> {
        self.each_board(values, |b, row: &[T]| {
            f(b, &self.in_arena(b, |at, _| row[at]))
        })
    }

    fn each_board<T: Pod + Default>(
        &self,
        values: &Buffer,
        f: impl Fn(usize, &[T]) + Sync + Send,
    ) -> Result<(), GpuError> {
        let row = self.na * self.stride();
        let boards = self.node.arena.len();
        let mut data = vec![T::default(); boards * row];
        self.solver
            .device
            .download(values, self.node.store as usize, &mut data)?;
        into_par_iter(0..boards).for_each(|b| f(b, &data[b * row..(b + 1) * row]));
        Ok(())
    }

    /// Pairs the position of each valid hand and action in the arrays of the CPU with `value`, which
    /// gets its position in a row of the GPU and that of the hand.
    fn in_arena<T>(&self, board: usize, value: impl Fn(usize, usize) -> T) -> Vec<(u32, T)> {
        let order = self.order(board);
        let hands = self.solver.hands(self.player);
        let mut out = Vec::with_capacity(self.na * order.len());
        for a in 0..self.na {
            for (i, &h) in order.iter().enumerate() {
                out.push((
                    (a * hands) as u32 + h as u32,
                    value(place(i, a, self.na), i),
                ));
            }
        }
        out
    }
}

impl GpuSolver {
    /// Private hands of a player: every one is valid on the root street.
    fn hands(&self, player: usize) -> usize {
        self.streets[0].tables.order[0][player].len()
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

/// Position of a hand's action in the row of a node with `na` actions: the actions of each pair of
/// hands are next to each other.
pub(super) fn place(hand: usize, action: usize, na: usize) -> usize {
    (hand / 2 * na + action) * 2 + hand % 2
}

fn river_shared(plan: &StreetPass, so: usize, sp: usize, up_so: usize) -> SharedLayout {
    let longest = so.max(sp);
    SharedLayout::new(longest, longest.max(up_so), plan.river_slots)
}

/// Threads of a block: each one handles four hands.
fn threads_for(stride: usize) -> usize {
    stride.div_ceil(4).max(1).div_ceil(32) * 32
}

/// Device memory that solving `game` needs, in bytes.
pub fn vram_required(game: &PostFlopGame, config: &GpuConfig) -> Result<u64, GpuError> {
    check_supported(game)?;
    Ok(Layout::new(game, config)?.bytes)
}
