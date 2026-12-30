//! Structures shared with `gpu/abi.h`. Keep both files in step.

/// No slot, no board.
pub(super) const NONE: u32 = u32::MAX;
/// Hands covered by one quantisation scale.
pub(super) const CHUNK: usize = 128;
/// Dummy card of the padding hands.
pub(super) const DUMMY_CARD: usize = 52;
/// Entries of the per-card offset table: cards 0..=51, the dummy card and the end.
pub(super) const CARD_STARTS: usize = DUMMY_CARD + 2;
/// Largest number of actions of a node.
pub(super) const MAX_ACTIONS: usize = 16;
/// Children that `chance_bwd` holds in shared memory at the same time.
pub(super) const CHANCE_GROUP: usize = 6;

pub(super) const ACT_CHILD: u32 = 0;
pub(super) const ACT_FOLD: u32 = 1;
pub(super) const ACT_SHOWDOWN: u32 = 2;

pub(super) const NODE_FOLD: u32 = 1;
pub(super) const NODE_SHOWDOWN: u32 = 2;
pub(super) const NODE_NO_STORE: u32 = 4;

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
unsafe impl Pod for BoardDesc {}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct NodeDesc {
    pub store: u64,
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
pub(super) struct LineDesc {
    pub up_reach: u32,
    pub up_cfv: u32,
    pub reach: u32,
    pub slots: u32,
    pub nslots: u32,
    pub pad: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct BoardDesc {
    pub parent: u32,
    pub tab: u32,
    pub n: [u32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Params {
    pub strat: u64,
    pub regret: u64,
    pub sscale: u64,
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
    pub cards_own: u64,
    pub cards_opp: u64,
    pub lohi_own: u64,
    pub pos_own: u64,
    pub list_opp: u64,
    pub start_opp: u64,
    pub gather: u64,
    pub back: u64,
    pub back_board: u64,
    pub lock_index: u64,
    pub lock_data: u64,
    pub save: u64,
    pub node0: u32,
    pub n_nodes: u32,
    pub board0: u32,
    pub n_boards: u32,
    pub pboard0: u32,
    pub n_pboards: u32,
    pub up_boards: u32,
    pub total_boards: u32,
    pub so: u32,
    pub sp: u32,
    pub up_so: u32,
    pub up_sp: u32,
    pub slot0r: u32,
    pub slot0c: u32,
    pub n_cards: u32,
    pub flags: u32,
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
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
    FwdI16 = "fwd_i16",
    FwdI16River = "fwd_i16_river",
    FwdF32 = "fwd_f32",
    FwdF32River = "fwd_f32_river",
    FwdAvgI16 = "fwd_avg_i16",
    FwdAvgI16River = "fwd_avg_i16_river",
    FwdAvgF32 = "fwd_avg_f32",
    FwdAvgF32River = "fwd_avg_f32_river",
    OwnSolveI16 = "own_solve_i16",
    OwnSolveI16River = "own_solve_i16_river",
    OwnSolveF32 = "own_solve_f32",
    OwnSolveF32River = "own_solve_f32_river",
    OwnEvI16 = "own_ev_i16",
    OwnEvI16River = "own_ev_i16_river",
    OwnEvF32 = "own_ev_f32",
    OwnEvF32River = "own_ev_f32_river",
    OwnBest = "own_best",
    OwnBestRiver = "own_best_river",
}

/// Shared memory of a `fwd_*` or `own_*` block, in bytes (`struct Shared` in `kernels.cu`).
pub(super) fn shared_eval(opponent_stride: usize) -> usize {
    4 * (5 * opponent_stride + 4 * 4 + 2 * CARD_STARTS + 3 * 32)
}
