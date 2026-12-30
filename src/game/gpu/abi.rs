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
/// Largest number of vectors that a river program holds at once.
pub(super) const RIVER_SLOTS: usize = 64;
pub(super) const NO_SLOT: u8 = u8::MAX;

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
unsafe impl Pod for RunDesc {}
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
pub(super) struct RiverOp {
    pub regret: u64,
    pub strat: u64,
    pub scale: u64,
    pub lock: i32,
    pub step: u32,
    pub af: f32,
    pub aw: f32,
    pub al: f32,
    pub at: f32,
    pub acts: [u8; MAX_ACTIONS],
    pub reach: u8,
    pub cfv: u8,
    pub na: u8,
    pub flags: u8,
    pub pad: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct LineDesc {
    pub up_reach: u32,
    pub up_cfv: u32,
    pub reach: u32,
    pub slots: u32,
    pub nslots: u32,
    pub op0: u32,
    pub nops: u32,
    pub pad: u32,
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
    pub n: [u32; 2],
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
    pub groups: u64,
    pub boards: u64,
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
    pub first_child: u64,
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
    pub sh_slots: u32,
    pub sh_slot: u32,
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
}

/// Shared memory of a block that evaluates terminal nodes, in words (`struct Shared` in
/// `kernels.cu`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SharedLayout {
    pub s: usize,
    pub slots: usize,
    pub slot: usize,
    pub bytes: usize,
}

impl SharedLayout {
    /// `largest`: the longest vector that goes through `Shared::x`. `slots` river vectors of length
    /// `slot`.
    pub fn new(opponent_stride: usize, largest: usize, slots: usize, slot: usize) -> Self {
        let x = 32 + 4 * (ALL_CARDS + 1);
        let s = x + largest + 4;
        let first = s + 2 * opponent_stride + 4;
        Self {
            s,
            slots: first,
            slot,
            bytes: 4 * (first + slots * slot),
        }
    }
}

impl Params {
    /// Sets the layout of the shared memory. Gives its size in bytes.
    pub fn use_shared(&mut self, layout: SharedLayout) -> usize {
        self.sh_s = layout.s as u32;
        self.sh_slots = layout.slots as u32;
        self.sh_slot = layout.slot as u32;
        layout.bytes
    }
}
