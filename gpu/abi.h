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

// Dummy card of the padding hands. Cards 0..51, dummy 52, then one end marker.
#define PFS_CARDS 53

// Largest number of actions of a node.
#define PFS_MAX_ACTIONS 16

enum { ACT_CHILD = 0, ACT_FOLD = 1, ACT_SHOWDOWN = 2 };

enum {
    NODE_FOLD = 1,      // an action is a fold
    NODE_SHOWDOWN = 2,  // an action goes to showdown
    NODE_NO_STORE = 4,  // all-in run-out: a showdown without a decision
    NODE_OWN = 8,       // the traverser acts (river programs)
    NODE_ADD = 16,      // add to the output slot instead of writing it (river programs)
};

// Largest numbers of reach and value slots of a river program.
#define PFS_REACH_SLOTS 24
#define PFS_VALUE_SLOTS 24

// Slots of the flop and turn are vectors in `Params::reach` and `Params::cfv`, one per board.
// Those of the river are private to the block that walks the river tree.
struct NodeDesc {
    u64 store;   // first element of board 0 in the strategy and regret arrays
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
    u32 a;     // opponent node: reach slot to write. Own node: first entry of the slot list, or
               // on the river the value slot
    u32 b;     // own node: number of entries
    u32 pad;
};

// A subtree that begins at a street's first decision (or at an all-in run-out).
struct LineDesc {
    u32 up_reach;  // reach slot of the chance node, in the parent street
    u32 up_cfv;    // cfv slot of the chance node, in the parent street
    u32 reach;     // reach slot of the root
    u32 slots;     // cfv slots that add up to the root's values
    u32 nslots;
    u32 op0;       // river program: its nodes, in the order in which they run
    u32 nops;
    u32 pad;
};

struct BoardDesc {
    u32 parent;  // board of the parent street
    u32 tab;     // row of the hand tables
    u32 n[2];    // valid hands of each player
};

struct Params {
    // Storage. `strat`/`regret` are u16/i16 or f32; the scales are only used by 16-bit storage.
    u64 strat, regret, sscale, rscale;
    // Temporaries of the street being processed and of its parent.
    u64 reach, cfv, up_reach, up_cfv;
    // Descriptors.
    u64 nodes, acts, slots, lines, boards;
    // Hand tables, indexed by `BoardDesc::tab` (see `tables.rs`).
    u64 cards_own, cards_opp;     // u32: same | c1 << 16 | c2 << 24
    u64 lohi_own;                 // u32: lo | hi << 16
    u64 pos_own;                  // u32 x 2: positions in the opponent's card lists
    u64 list_opp, start_opp;      // u16
    // Chance tables.
    u64 gather;                   // u16: hand of the parent street, per board
    u64 back;                     // u16: hand of the child board, per parent board and card
    u64 back_board;               // u32: child board, per parent board and card, ascending
    u64 first_child;              // u32: per parent board, and the end
    // Locks: row of `lock_data` per node row and board.
    u64 lock_index, lock_data;
    u32 node0, n_nodes;           // nodes, or lines, of this launch
    u32 n_boards, up_boards;      // boards of the street and of its parent
    u32 n_parts;                  // blocks that share the river cards of a line and turn card
    u32 so, sp;                   // hand strides: opponent, traverser
    u32 up_so, up_sp;
    u32 n_cards;                  // cards per parent board in the `back` tables
    u32 player;                   // traverser
    float alpha, beta, gamma;
    float chance;                 // 1 / number of cards the chance node can deal
};
