//! Structures shared with `gpu/abi.h`. Keep both files in step.

/// No slot, no board.
pub(super) const NONE: u32 = u32::MAX;
/// Hands covered by one quantisation scale.
pub(super) const CHUNK: usize = 128;
/// Rows of the per-card arrays after the 52 cards: the dummy card, and all the cards together.
pub(super) const DUMMY_CARD: usize = 52;
pub(super) const ALL_CARDS: usize = 53;
/// Largest number of actions of a node.
pub(super) const MAX_ACTIONS: usize = 16;
/// Words of constant memory of a river program.
pub(super) const CONSTANTS: usize = 16384;
/// Actions of a `RiverOp`; the others go in the next one.
pub(super) const OP_ACTIONS: usize = 4;
pub(super) const NO_VECTOR: u16 = u16::MAX;

/// Lines that a block of the run-out kernels handles.
pub(super) const RUN_LINES: usize = 8;

pub(super) const ACT_CHILD: u32 = 0;
pub(super) const ACT_FOLD: u32 = 1;
pub(super) const ACT_SHOWDOWN: u32 = 2;

pub(super) const NODE_FOLD: u32 = 1;
pub(super) const NODE_SHOWDOWN: u32 = 2;
pub(super) const NODE_OWN: u32 = 8;
pub(super) const NODE_ADD: u32 = 16;

/// Marks plain structures that are copied to the device byte by byte.
///
/// # Safety
/// The type must have no padding with meaning and no pointers.
pub(super) unsafe trait Pod: Copy + Send + Sync + 'static {}
unsafe impl Pod for u16 {}
unsafe impl Pod for i16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for NodeDesc {}
unsafe impl Pod for ActDesc {}
unsafe impl Pod for LineDesc {}
unsafe impl Pod for RiverOp {}
unsafe impl Pod for RiverLine {}
unsafe impl Pod for RunDesc {}
unsafe impl Pod for BoardDesc {}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct NodeDesc {
    pub store: u64,
    pub sums: u64,
    pub scale: u32,
    pub reach: u32,
    pub cfv: u32,
    pub act: u32,
    pub na: u32,
    pub flags: u32,
    pub af: f32,
    pub aw: f32,
    pub al: f32,
    pub at: f32,
    pub lock: i32,
    pub pad: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct ActDesc {
    pub kind: u32,
    pub a: u32,
    pub b: u32,
    pub pad: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct RiverOp {
    pub na: u8,
    pub flags: u8,
    pub fold: u8,
    pub show: u8,
    pub reach: u16,
    pub cfv: u16,
    pub acts: [u16; OP_ACTIONS],
    pub regret: u64,
    pub strat: u64,
    pub scale: u64,
    pub step: u32,
    pub lock: i32,
    pub af: f32,
    pub aw: f32,
    pub al: f32,
    pub at: f32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct RiverLine {
    pub up_reach: u32,
    pub up_cfv: u32,
    pub index: u32,
    pub op0: u32,
    pub nops: u32,
    pub reach: u16,
    pub cfv: u16,
    pub pad: [u32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct LineDesc {
    pub up_reach: u32,
    pub up_cfv: u32,
    pub reach: u32,
    pub slots: u32,
    pub nslots: u32,
    pub pad: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct RunDesc {
    pub up_reach: u32,
    pub up_cfv: u32,
    pub win: f32,
    pub lose: f32,
    pub tie: f32,
    pub pad: u32,
}

impl RunDesc {
    /// Kernel for some lines, the simplest that covers them all.
    pub fn kernel(runs: &[RunDesc]) -> Kernel {
        if runs.iter().any(|run| run.tie != 0.0) {
            Kernel::RunoutTie
        } else if runs.iter().any(|run| run.win != -run.lose) {
            Kernel::RunoutNoTie
        } else {
            Kernel::RunoutSymmetric
        }
    }

    /// Fills a group.
    pub const NONE: Self = Self {
        up_reach: NONE,
        up_cfv: NONE,
        win: 0.0,
        lose: 0.0,
        tie: 0.0,
        pad: 0,
    };
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct BoardDesc {
    pub parent: u32,
    pub tab: u32,
    pub n: [u16; 2],
    pub cards: [u16; 2],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Params {
    pub strat: u64,
    pub regret: u64,
    pub rscale: u64,
    pub reach: u64,
    pub cfv: u64,
    pub up_reach: u64,
    pub up_cfv: u64,
    pub nodes: u64,
    pub acts: u64,
    pub slots: u64,
    pub lines: u64,
    pub boards: u64,
    pub constants: u64,
    pub c_boards: u32,
    pub c_lines: u32,
    pub c_ops: u32,
    pub total: u32,
    pub cards_own: u64,
    pub cards_opp: u64,
    pub same_own: u64,
    pub lohi_own: u64,
    pub pos_own: u64,
    pub list_opp: u64,
    pub start_opp: u64,
    pub gather: u64,
    pub back: u64,
    pub back_board: u64,
    pub equity: u64,
    pub runs: u64,
    pub back_opp: u64,
    pub up_cards_own: u64,
    pub up_cards_opp: u64,
    pub lock_index: u64,
    pub lock_data: u64,
    pub node0: u32,
    pub n_nodes: u32,
    pub n_boards: u32,
    pub up_boards: u32,
    pub n_groups: u32,
    pub n_parts: u32,
    pub so: u32,
    pub sp: u32,
    pub up_so: u32,
    pub up_sp: u32,
    pub n_cards: u32,
    pub player: u32,
    pub sh_s: u32,
    pub alpha: f32,
    pub beta: f32,
    pub keep: f32,
    pub gain: f32,
    pub chance: f32,
}

macro_rules! kernels {
    ($($variant:ident = $name:literal,)*) => {
        /// Kernels of `gpu/kernels.cu`, in the order of its host table.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        pub(super) enum Kernel { $($variant,)* }

        pub(super) const KERNELS: &[&str] = &[$($name,)*];
    };
}

kernels! {
    ChanceFwd = "chance_fwd",
    ChanceBwd = "chance_bwd",
    RiverSum = "river_sum",
    Equity = "equity",
    EquityDiff = "equity_diff",
    RunoutSymmetric = "runout_symmetric",
    RunoutNoTie = "runout_no_tie",
    RunoutTie = "runout_tie",
    FwdI16 = "fwd_i16",
    FwdF32 = "fwd_f32",
    FwdAvgI16 = "fwd_avg_i16",
    FwdAvgF32 = "fwd_avg_f32",
    OwnSolveI16 = "own_solve_i16",
    OwnSolveF32 = "own_solve_f32",
    OwnEvI16 = "own_ev_i16",
    OwnEvF32 = "own_ev_f32",
    OwnBest = "own_best",
    RiverSolveI16 = "river_solve_i16",
    RiverSolveF32 = "river_solve_f32",
    RiverGeneralI16 = "river_general_i16",
    RiverGeneralF32 = "river_general_f32",
    RiverEvI16 = "river_ev_i16",
    RiverEvF32 = "river_ev_f32",
    RiverBestI16 = "river_best_i16",
    RiverBestF32 = "river_best_f32",
    OwnSaveI16 = "own_save_i16",
    OwnSaveF32 = "own_save_f32",
    RiverSaveI16 = "river_save_i16",
    RiverSaveF32 = "river_save_f32",
    MergeI16 = "merge_i16",
    MergeF32 = "merge_f32",
}

/// Kinds of vectors of a river program: the opponent's reaches and the traverser's values.
pub(super) const REACH: usize = 0;
pub(super) const VALUES: usize = 1;

/// The vectors that a river program needs at once, in words of shared memory after the first one.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RiverSlots {
    /// By kind, where its slots begin and their length. Both kinds can be in the same slots.
    pub pools: [(usize, usize); 2],
    pub words: usize,
}

/// Shared memory of a block that evaluates terminal nodes (`struct Shared` in `kernels.cu`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SharedLayout {
    /// First word of `Shared::x`, where the river also leaves the values of the showdowns.
    x: usize,
    /// First word of `Shared::s`, where the river also leaves the values of the folds.
    pub s: usize,
    /// First word of the vectors of a river program.
    vectors: usize,
    slots: RiverSlots,
    pub bytes: usize,
}

impl SharedLayout {
    /// For `so` hands of the opponent and `sp` of the traverser. `largest`: the longest vector that
    /// goes through `Shared::x`.
    pub fn new(so: usize, sp: usize, largest: usize, slots: RiverSlots) -> Self {
        let x = 32 + 4 * (ALL_CARDS + 1);
        let s = x + largest + 4;
        let vectors = s + sp.max(2 * so) + 4;
        Self {
            x,
            s,
            vectors,
            slots,
            bytes: 4 * (vectors + slots.words),
        }
    }

    /// Slots as the kernels name them.
    pub fn reach(&self, slot: u32) -> u16 {
        self.slot(REACH, slot)
    }

    pub fn values(&self, slot: u32) -> u16 {
        self.slot(VALUES, slot)
    }

    fn slot(&self, kind: usize, slot: u32) -> u16 {
        let (first, length) = self.slots.pools[kind];
        vector_at(self.vectors + first + slot as usize * length)
    }

    pub fn show_values(&self) -> u16 {
        vector_at(self.x)
    }

    pub fn fold_values(&self) -> u16 {
        vector_at(self.s)
    }
}

fn vector_at(word: usize) -> u16 {
    debug_assert!(word % 4 == 0);
    u16::try_from(word / 4).expect("shared memory is below 1 MB")
}
