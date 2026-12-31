// Structures shared by the kernels and `src/game/gpu/abi.rs`. Keep both files in step: the layout is
// checked at start-up through `pfs_abi_sizes`.
#pragma once
#include <stdint.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int16_t i16;
typedef int32_t i32;

#define PFS_NONE 0xffffffffu

// Hands covered by one quantisation scale: one warp, four hands per lane.
#define PFS_CHUNK 128

// Rows of the per-card arrays: cards 0..51, the dummy card of the padding hands (no reach) and all
// the cards together.
#define PFS_DUMMY 52
#define PFS_ALL 53
#define PFS_CARDS 54

// Largest number of actions of a node.
#define PFS_MAX_ACTIONS 16

enum { ACT_CHILD = 0, ACT_FOLD = 1, ACT_SHOWDOWN = 2 };

enum {
    NODE_FOLD = 1,      // an action is a fold
    NODE_SHOWDOWN = 2,  // an action goes to showdown
    NODE_OWN = 8,       // the traverser acts (river programs)
    NODE_ADD = 16,      // add to the output vector instead of writing it (river programs)
};

// A node of the flop or turn. Slots are vectors in `Params::reach` and `Params::cfv`, one per board.
struct NodeDesc {
    u64 store;   // first element of board 0 in the regret array
    u64 sums;    // and in the strategy array, which can have a row less per node
    u32 scale;   // first scale of board 0
    u32 reach;   // reach slot of the opponent at this node
    u32 cfv;     // output slot, PFS_NONE when the node writes none
    u32 act;     // first `ActDesc`
    u32 na;      // number of actions
    u32 flags;   // NODE_*
    float af;    // payoffs of the traverser, already divided by the number of combinations
    float aw;
    float al;
    float at;
    i32 lock;    // row of the lock table, -1 when no board of the node is locked
    u32 pad;
};

struct ActDesc {
    u32 kind;  // ACT_*
    u32 a;     // opponent node: reach slot to write. Own node: first entry of the slot list
    u32 b;     // own node: number of entries
    u32 pad;
};

// The river program of a launch, in constant memory:
//   u32 per group of lines, and the end: its first line
//   u32 per turn board, and the end: its first river board
//   RiverLine[], RiverOp[]
// The compiler knows that constants are the same for every thread, and keeps what comes from them
// out of the registers of the threads.
#define PFS_CONSTANTS 16384  // words

// A vector is a place in the shared memory of the block, in units of 16 bytes.
#define PFS_NO_VECTOR 0xffff

// A node of the river. With more than PFS_OP_ACTIONS actions, the next entry has the vectors of the
// others (u16).
#define PFS_OP_ACTIONS 4
struct RiverOp {
    u8 na, flags;
    u8 fold, show;             // actions that end the hand. 255: none
    u16 reach;                 // the opponent's reach
    u16 cfv;                   // where the values go, PFS_NO_VECTOR when the node has none
    u16 acts[PFS_OP_ACTIONS];  // reach of each action (opponent) or its values (traverser)
    u64 regret, strat, scale;  // addresses of board 0
    u32 step;                  // regrets per board
    i32 lock;
    float af, aw, al, at;
};

struct RiverLine {
    u32 up_reach, up_cfv, index;  // as in `LineDesc`, and the position in the list of lines
    u32 op0, nops;                // entries of `RiverOp`
    u16 reach, cfv;               // vectors of the root
    u32 pad[2];
};

// A subtree that begins at a street's first decision (or at an all-in run-out).
struct LineDesc {
    u32 up_reach;  // reach slot of the chance node, in the parent street
    u32 up_cfv;    // cfv slot of the chance node, in the parent street
    u32 reach;     // reach slot of the root
    u32 slots;     // cfv slots that add up to the root's values
    u32 nslots;
    u32 pad[3];
};

// An all-in on the turn or before: a line of the river without decisions. The river cards are
// already added up in the equity tables.
struct RunDesc {
    u32 up_reach, up_cfv;   // as in `LineDesc`. PFS_NONE: no line
    float win, lose, tie;   // payoffs, times the probability of a river card
    u32 pad;
};

// Lines that a block of `runout_*` handles, and river cards that two hands leave.
#define PFS_RUN_LINES 8
#define PFS_RIVER_CARDS 44

struct BoardDesc {
    u32 parent;  // board of the parent street
    u32 tab;     // row of the hand tables
    u16 n[2];    // valid hands of each player
    // Cards of the chance node that lead here, in `back_board`: isomorphic ones share the board.
    u16 card, card_end;
};

struct Params {
    // Storage: u16 and i16, or f32. 16-bit regrets have a scale per warp. 16-bit strategies are
    // fractions of what the actions of a hand add up to, which is the same for every hand and node:
    // the last action of a node is not stored, because it is what the others leave.
    u64 strat, regret, rscale;
    // Temporaries of the street being processed and of its parent. The river has no `reach`: when it
    // saves the values, that is where those of the roots go, by line and board (0: nowhere).
    u64 reach, cfv, up_reach, up_cfv;
    // Descriptors.
    u64 nodes, acts, slots, lines, boards;
    u64 constants;                // only for the host build
    u32 c_boards, c_lines, c_ops; // parts of the river program, in words
    u32 total;                    // of 16-bit strategies: traverser | opponent << 16. 0: none yet
    // Hand tables, indexed by `BoardDesc::tab` (see `tables.rs`). Positions are byte offsets in
    // arrays of 32-bit words.
    u64 cards_own, cards_opp;     // u32: 8 * c1 | 8 * c2 << 16
    u64 same_own;                 // u16: the same hand of the opponent
    u64 lohi_own;                 // u32: lo | hi << 16
    u64 pos_own;                  // u32 x 2: positions in the opponent's card lists
    u64 list_opp;                 // u16
    u64 start_opp;                // u32 per card: first entry of its list | end << 16
    // Chance tables.
    u64 gather;                   // u16: hand of the parent street, per board
    u64 back;                     // u16: hand of the child board, per parent board and card
    u64 back_board;               // u32: child board, per parent board and card, ascending
    // Equity tables: per turn board, hand of the traverser and hand of the opponent, the river cards
    // that win (u8) and that lose (u8, plus 128 when the hands share no card).
    u64 equity, runs;
    u64 back_opp;                 // as `back`
    u64 up_cards_own, up_cards_opp;
    // Locks: row of `lock_data` per node row and board.
    u64 lock_index, lock_data;
    u32 node0, n_nodes;           // nodes, or lines, of this launch
    u32 n_boards, up_boards;      // boards of the street and of its parent
    u32 n_groups, n_parts;        // blocks of a turn board: groups of lines x parts of the cards
    u32 so, sp;                   // hand strides: opponent, traverser
    u32 up_so, up_sp;
    u32 n_cards;                  // cards per parent board in the `back` tables
    u32 player;                   // traverser
    u32 sh_s;                     // shared memory: see `Shared`
    float alpha, beta;            // discounts of the positive and negative regrets
    float keep, gain;             // new strategy sum = stored * keep + strategy * gain
    float chance;                 // 1 / number of turn cards, for `chance_fwd`
};
