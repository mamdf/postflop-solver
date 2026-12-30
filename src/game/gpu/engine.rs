//! Runs Discounted CFR on the device: same updates, in the same order, as `solve_step`.

use super::abi::*;
use super::device::*;
use super::plan::*;
use super::tables::StreetBoards;
use super::*;
use crate::interface::*;
use crate::solver::DiscountParams;
use crate::utility::into_par_iter;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Hand and chance tables of a street on the device.
struct TableBuffers {
    boards: Buffer,
    cards: [Buffer; 2],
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
    tiles: Vec<Tile>,
    nodes: Buffer,
    acts: Buffer,
    slots: Buffer,
    lines: Buffer,
    lock_index: Buffer,
}

/// What a traversal does at the traverser's nodes.
#[derive(Clone, Copy)]
enum Mode {
    /// Regret matching and update.
    Solve { alpha: f32, beta: f32, gamma: f32 },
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
    sscale: Buffer,
    rscale: Buffer,
    /// Reach and values of each street.
    temps: Vec<(Buffer, Buffer)>,
    /// Lock rows of each street.
    locks: Vec<Buffer>,
    root_reach: [Buffer; 2],
    root_weights: [Vec<f32>; 2],
    chance: [f32; 3],
    vram_bytes: u64,
    profile: std::sync::Mutex<Option<Profile>>,
}

/// The node lists and sizes of a game, before anything is allocated.
struct Layout {
    tree: Tree,
    passes: [Vec<(StreetPass, Vec<Tile>)>; 2],
    temps: Vec<(u64, u64)>,
    compressed: bool,
    bytes: u64,
}

impl Layout {
    fn new(game: &PostFlopGame, config: &GpuConfig, budget: u64) -> Result<Self, GpuError> {
        let compressed = match game.is_memory_allocated() {
            Some(compressed) => compressed,
            None => config.compression,
        };
        let tree = Tree::build(game)?;
        let passes = [0, 1].map(|own| {
            let mut out: Vec<(StreetPass, Vec<Tile>)> = Vec::new();
            let mut up: Option<(Vec<u32>, Vec<u32>)> = None;
            for street in &tree.streets {
                let slots = up.as_ref().map(|(r, c)| (&r[..], &c[..]));
                let (pass, reach, cfv) = StreetPass::build(game, street, own, slots);
                up = Some((reach, cfv));
                out.push((pass, Vec::new()));
            }
            out
        });
        let mut layout = Self {
            tree,
            passes,
            temps: Vec::new(),
            compressed,
            bytes: 0,
        };
        // Smaller tiles need less memory and more launches.
        let mut target = config.tile_bytes;
        layout.split(target);
        while layout.bytes > budget && target > MIN_TILE_BYTES {
            target /= 2;
            layout.split(target);
        }
        Ok(layout)
    }

    fn split(&mut self, target: u64) {
        let last = self.tree.streets.len() - 1;
        self.temps = vec![(0, 0); last + 1];
        for own in 0..2 {
            for (i, (pass, tiled)) in self.passes[own].iter_mut().enumerate() {
                let tables = &self.tree.streets[i].tables;
                let target = if i == last && i > 0 { target } else { u64::MAX };
                *tiled = tiles(pass, tables, own, target);
                for tile in tiled.iter() {
                    let (so, sp) = (tables.stride[own ^ 1], tables.stride[own]);
                    let (reach, cfv) = tile_bytes(pass, tile, so, sp);
                    self.temps[i].0 = self.temps[i].0.max(reach);
                    self.temps[i].1 = self.temps[i].1.max(cfv);
                }
            }
        }

        let element = if self.compressed { 2 } else { 4 };
        self.bytes = 2 * element * self.tree.num_elements;
        if self.compressed {
            self.bytes += 2 * 4 * self.tree.num_scales;
        }
        self.bytes += self.temps.iter().map(|(r, c)| r + c).sum::<u64>();
        for (i, street) in self.tree.streets.iter().enumerate() {
            self.bytes += street.tables.bytes();
            let boards = street.tables.boards.len();
            for own in 0..2 {
                self.bytes += self.passes[own][i].0.bytes(boards);
            }
        }
    }
}

const MIN_TILE_BYTES: u64 = 1 << 20;

impl GpuSolver {
    /// Copies the tree of `game` to the GPU, with every regret and strategy at zero.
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
        let layout = Layout::new(game, config, budget)?;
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
            temps,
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
        let sscale = d.alloc_zeroed(scales)?;
        let rscale = d.alloc_zeroed(scales)?;

        let mut temp_buffers = Vec::new();
        for (reach, cfv) in temps {
            temp_buffers.push((d.alloc(reach as usize)?, d.alloc(cfv as usize)?));
        }

        let mut tables = Vec::new();
        let mut locks = Vec::new();
        let mut lock_rows = Vec::new();
        for street in &mut streets {
            tables.push(TableBuffers::new(d, &mut street.tables)?);
            let (data, rows) = lock_table(game, street);
            locks.push(d.upload_new(&data)?);
            lock_rows.push(rows);
        }

        let mut uploaded = [Vec::new(), Vec::new()];
        for (own, passes) in passes.into_iter().enumerate() {
            for (i, (plan, tiles)) in passes.into_iter().enumerate() {
                let boards = streets[i].tables.boards.len();
                let mut index = Vec::with_capacity(plan.locked.len() * boards);
                for id in &plan.locked {
                    index.extend_from_slice(&lock_rows[i][id]);
                }
                uploaded[own].push(PassBuffers {
                    nodes: d.upload_new(&plan.nodes)?,
                    acts: d.upload_new(&plan.acts)?,
                    slots: d.upload_new(&plan.slots)?,
                    lines: d.upload_new(&plan.lines)?,
                    lock_index: d.upload_new(&index)?,
                    plan,
                    tiles,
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

        Ok(Self {
            compressed,
            raked: game.is_raked() || game.uses_custom_terminal_utility(),
            streets,
            passes: uploaded,
            tables,
            strat,
            regret,
            sscale,
            rscale,
            temps: temp_buffers,
            locks,
            root_reach,
            root_weights,
            // `chance_factor`: cards that neither player nor the board can hold
            chance: [0.0, 1.0 / 45.0, 1.0 / 44.0],
            vram_bytes: bytes,
            profile: Default::default(),
            device,
        })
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
        let mode = Mode::Solve {
            alpha: params.alpha_t,
            beta: params.beta_t,
            gamma: params.gamma_t,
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
            let line = self.passes[player][0].plan.lines[0];
            let first = line.slots as usize;
            let mut values = vec![0f32; self.streets[0].tables.stride[player]];
            let mut sum = 0.0;
            for i in first..first + line.nslots as usize {
                let slot = self.passes[player][0].plan.slots[i] as usize;
                self.device
                    .download(&self.temps[0].1, slot * values.len(), &mut values)?;
                let weights = &self.root_weights[player];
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
        self.device.copy(&self.temps[0].0, root, root.bytes())?;
        self.walk(own, 0, mode)
    }

    /// Processes street `i` and the later ones, tile by tile.
    fn walk(&self, own: usize, i: usize, mode: Mode) -> Result<(), GpuError> {
        let pass = &self.passes[own][i];
        for tile in &pass.tiles {
            let mut p = self.params(own, i, tile, mode);
            let boards = tile.boards.1 - tile.boards.0;
            let threads = threads(self.streets[i].tables.stride);
            let up = (i > 0).then(|| self.streets[i - 1].tables.stride);

            if let Some(up) = up {
                (p.node0, p.n_nodes) = (tile.lines.0 as u32, (tile.lines.1 - tile.lines.0) as u32);
                self.launch(&Launch {
                    kernel: Kernel::ChanceFwd,
                    params: &p,
                    blocks: p.n_nodes as usize * boards,
                    threads: threads_for(up[own ^ 1].max(self.streets[i].tables.stride[own ^ 1])),
                    shared: 4 * (up[own ^ 1] + 4),
                })?;
            }

            let shared = shared_eval(self.streets[i].tables.stride[own ^ 1]);
            let mut level = |level: &Level, kernel: Kernel| {
                p.node0 = level.first[tile.lines.0];
                p.n_nodes = level.first[tile.lines.1] - p.node0;
                self.launch(&Launch {
                    kernel,
                    params: &p,
                    blocks: p.n_nodes as usize * boards,
                    threads,
                    shared,
                })
            };
            let (forward, backward) = self.kernels(i, mode);
            for l in &pass.plan.forward {
                level(l, forward)?;
            }
            if i + 1 < self.streets.len() {
                self.walk(own, i + 1, mode)?;
            }
            for l in &pass.plan.backward {
                level(l, backward)?;
            }

            if let Some(up) = up {
                (p.node0, p.n_nodes) = (tile.lines.0 as u32, (tile.lines.1 - tile.lines.0) as u32);
                self.launch(&Launch {
                    kernel: Kernel::ChanceBwd,
                    params: &p,
                    blocks: p.n_nodes as usize * p.n_pboards as usize,
                    threads: threads_for(up[own]),
                    shared: 4 * CHANCE_GROUP * (self.streets[i].tables.stride[own] + 4),
                })?;
            }
        }
        Ok(())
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

    fn kernels(&self, i: usize, mode: Mode) -> (Kernel, Kernel) {
        use Kernel::*;
        let river = self.streets[i].tables.street == 2;
        let pick = |i16: [Kernel; 2], f32: [Kernel; 2]| {
            (if self.compressed { i16 } else { f32 })[river as usize]
        };
        let average = pick([FwdAvgI16, FwdAvgI16River], [FwdAvgF32, FwdAvgF32River]);
        match mode {
            Mode::Solve { .. } => (
                pick([FwdI16, FwdI16River], [FwdF32, FwdF32River]),
                pick(
                    [OwnSolveI16, OwnSolveI16River],
                    [OwnSolveF32, OwnSolveF32River],
                ),
            ),
            Mode::Average => (
                average,
                pick([OwnEvI16, OwnEvI16River], [OwnEvF32, OwnEvF32River]),
            ),
            Mode::Best => (average, [OwnBest, OwnBestRiver][river as usize]),
        }
    }

    fn params(&self, own: usize, i: usize, tile: &Tile, mode: Mode) -> Params {
        let opp = own ^ 1;
        let (pass, t) = (&self.passes[own][i], &self.tables[i]);
        let tables = &self.streets[i].tables;
        let mut p = Params {
            strat: self.strat.ptr(),
            regret: self.regret.ptr(),
            sscale: self.sscale.ptr(),
            rscale: self.rscale.ptr(),
            reach: self.temps[i].0.ptr(),
            cfv: self.temps[i].1.ptr(),
            nodes: pass.nodes.ptr(),
            acts: pass.acts.ptr(),
            slots: pass.slots.ptr(),
            lines: pass.lines.ptr(),
            boards: t.boards.ptr(),
            cards_own: t.cards[own].ptr(),
            cards_opp: t.cards[opp].ptr(),
            lohi_own: t.lohi[own].ptr(),
            pos_own: t.pos[own].ptr(),
            list_opp: t.list[opp].ptr(),
            start_opp: t.start[opp].ptr(),
            gather: t.gather[opp].ptr(),
            back: t.back[own].ptr(),
            back_board: t.back_board.ptr(),
            lock_index: pass.lock_index.ptr(),
            lock_data: self.locks[i].ptr(),
            board0: tile.boards.0 as u32,
            n_boards: (tile.boards.1 - tile.boards.0) as u32,
            pboard0: tile.parents.0 as u32,
            n_pboards: (tile.parents.1 - tile.parents.0) as u32,
            total_boards: tables.boards.len() as u32,
            so: tables.stride[opp] as u32,
            sp: tables.stride[own] as u32,
            slot0r: pass.plan.reach_slots[tile.lines.0],
            slot0c: pass.plan.cfv_slots[tile.lines.0],
            n_cards: tables.num_cards as u32,
            flags: own as u32,
            chance: self.chance[tables.street],
            ..Default::default()
        };
        if i > 0 {
            let up = &self.streets[i - 1].tables;
            p.up_reach = self.temps[i - 1].0.ptr();
            p.up_cfv = self.temps[i - 1].1.ptr();
            p.up_boards = up.boards.len() as u32;
            p.up_so = up.stride[opp] as u32;
            p.up_sp = up.stride[own] as u32;
        }
        if let Mode::Solve { alpha, beta, gamma } = mode {
            (p.alpha, p.beta, p.gamma) = (alpha, beta, gamma);
        }
        p
    }

    /// Continues from the regrets and strategies of `game`, such as those of a solve that
    /// [`write_back`](Self::write_back) stored with its regrets.
    pub fn load_state(&mut self, game: &PostFlopGame) -> Result<(), GpuError> {
        self.check_storage(game)?;
        for street in &self.streets {
            for node in &street.nodes {
                let Kind::Action { player, children } = &node.kind else {
                    continue;
                };
                let row = self.rows(street, node, *player, children.len());
                let arena = |board: usize| game.node_arena[node.arena[board] as usize].lock();
                if self.compressed {
                    row.load(&self.strat, |b| arena(b).strategy_compressed().to_vec())?;
                    row.load(&self.regret, |b| arena(b).regrets_compressed().to_vec())?;
                    row.load_scale(&self.sscale, |b| arena(b).strategy_scale())?;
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
    /// The regrets are only needed to go on solving on the CPU.
    pub fn write_back(
        &self,
        game: &mut PostFlopGame,
        include_regrets: bool,
    ) -> Result<(), GpuError> {
        self.check_storage(game)?;
        for street in &self.streets {
            for node in &street.nodes {
                let Kind::Action { player, children } = &node.kind else {
                    continue;
                };
                let row = self.rows(street, node, *player, children.len());
                if self.compressed {
                    row.copy(
                        &self.strat,
                        &self.sscale,
                        u16::MAX as f32,
                        |board, q, scale| {
                            let mut node = game.node_arena[node.arena[board] as usize].lock();
                            put(node.strategy_compressed_mut(), q, |x: u16| x);
                            node.set_strategy_scale(scale);
                        },
                    )?;
                    if include_regrets {
                        row.copy(
                            &self.regret,
                            &self.rscale,
                            i16::MAX as f32,
                            |board, q, scale| {
                                let mut node = game.node_arena[node.arena[board] as usize].lock();
                                put(node.regrets_compressed_mut(), q, |x: i16| x);
                                node.set_regret_scale(scale);
                            },
                        )?;
                    }
                } else {
                    row.copy_f32(&self.strat, |board, values| {
                        let mut node = game.node_arena[node.arena[board] as usize].lock();
                        put(node.strategy_mut(), values, |x| x);
                    })?;
                    if include_regrets {
                        row.copy_f32(&self.regret, |board, values| {
                            let mut node = game.node_arena[node.arena[board] as usize].lock();
                            put(node.regrets_mut(), values, |x| x);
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

/// Writes `(hand index, value)` pairs over a zeroed row.
fn put<T: Copy + Default, U: Copy>(dst: &mut [T], src: &[(u32, U)], f: impl Fn(U) -> T) {
    dst.fill(T::default());
    for &(i, x) in src {
        dst[i as usize] = f(x);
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

trait Quantized: Pod + Default {
    fn to_f32(self) -> f32;
    fn from_f32(x: f32) -> Self;
}

impl Quantized for u16 {
    fn to_f32(self) -> f32 {
        self as f32
    }
    fn from_f32(x: f32) -> Self {
        x.round() as u16
    }
}

impl Quantized for i16 {
    fn to_f32(self) -> f32 {
        self as f32
    }
    fn from_f32(x: f32) -> Self {
        x.round() as i16
    }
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
                for (cell, &h) in out[a * stride..].iter_mut().zip(self.order(b)) {
                    *cell = row[a * hands + h as usize];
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

    /// Hands `f` the 16-bit values of each board with a single scale per node.
    fn copy<T: Quantized>(
        &self,
        values: &Buffer,
        scales: &Buffer,
        limit: f32,
        f: impl Fn(usize, &[(u32, T)], f32) + Sync + Send,
    ) -> Result<(), GpuError> {
        let (na, stride) = (self.na, self.stride());
        let boards = self.node.arena.len();
        let nc = chunks(stride);
        let mut data = vec![T::default(); boards * na * stride];
        let mut scale = vec![0f32; boards * nc];
        let device = &self.solver.device;
        device.download(values, self.node.store as usize, &mut data)?;
        device.download(scales, self.node.scale as usize, &mut scale)?;
        let hands = self.solver.hands(self.player);
        into_par_iter(0..boards).for_each(|b| {
            let order = self.order(b);
            let scale = &scale[b * nc..(b + 1) * nc];
            let whole = scale.iter().fold(0.0, |a, &x| f32::max(a, x));
            let ratio: Vec<f32> = scale
                .iter()
                .map(|x| if whole > 0.0 { x / whole } else { 0.0 })
                .collect();
            let mut out = Vec::with_capacity(na * order.len());
            for a in 0..na {
                let row = &data[(b * na + a) * stride..];
                for (i, &h) in order.iter().enumerate() {
                    let x = (row[i].to_f32() * ratio[i / CHUNK]).clamp(-limit, limit);
                    out.push(((a * hands) as u32 + h as u32, T::from_f32(x)));
                }
            }
            f(b, &out, whole);
        });
        Ok(())
    }

    fn copy_f32(
        &self,
        values: &Buffer,
        f: impl Fn(usize, &[(u32, f32)]) + Sync + Send,
    ) -> Result<(), GpuError> {
        let (na, stride) = (self.na, self.stride());
        let boards = self.node.arena.len();
        let mut data = vec![0f32; boards * na * stride];
        self.solver
            .device
            .download(values, self.node.store as usize, &mut data)?;
        let hands = self.solver.hands(self.player);
        into_par_iter(0..boards).for_each(|b| {
            let order = self.order(b);
            let mut out = Vec::with_capacity(na * order.len());
            for a in 0..na {
                let row = &data[(b * na + a) * stride..];
                out.extend(
                    order
                        .iter()
                        .zip(row)
                        .map(|(&h, &x)| ((a * hands) as u32 + h as u32, x)),
                );
            }
            f(b, &out);
        });
        Ok(())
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

/// Locked strategies of a street in device order, and where the row of each board begins.
fn lock_table(
    game: &PostFlopGame,
    street: &Street,
) -> (Vec<f32>, std::collections::HashMap<usize, Vec<u64>>) {
    let mut data = Vec::new();
    let mut rows = std::collections::HashMap::new();
    let tables = &street.tables;
    for (id, node) in street.nodes.iter().enumerate().filter(|(_, n)| n.locked) {
        let Kind::Action { player, children } = &node.kind else {
            continue;
        };
        let (stride, hands) = (tables.stride[*player], game.private_cards[*player].len());
        let mut row = Vec::with_capacity(node.arena.len());
        for (b, &arena) in node.arena.iter().enumerate() {
            let arena = game.node_arena[arena as usize].lock();
            let lock = game.locking_strategy(&arena);
            if lock.is_empty() {
                row.push(u64::MAX);
                continue;
            }
            row.push(data.len() as u64);
            let order = &tables.order[tables.boards[b].tab as usize][*player];
            for a in 0..children.len() {
                let at = data.len();
                data.resize(at + stride, -1.0);
                for (cell, &h) in data[at..].iter_mut().zip(order) {
                    let x = lock[a * hands + h as usize];
                    *cell = if x.is_sign_positive() { x } else { -1.0 };
                }
            }
        }
        rows.insert(id, row);
    }
    (data, rows)
}

/// Threads of a block: each one handles four hands.
fn threads_for(stride: usize) -> usize {
    stride.div_ceil(4).max(1).div_ceil(32) * 32
}

fn threads(stride: [usize; 2]) -> usize {
    threads_for(stride[0].max(stride[1]))
}

/// Device memory that solving `game` needs, in bytes, with the tile size of `config`.
pub fn vram_required(game: &PostFlopGame, config: &GpuConfig) -> Result<u64, GpuError> {
    check_supported(game)?;
    Ok(Layout::new(game, config, u64::MAX)?.bytes)
}
