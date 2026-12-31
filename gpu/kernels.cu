// Discounted CFR. The host (`src/game/gpu/engine.rs`) launches, per traverser:
//   chance_fwd   flop to turn: reach at the roots of the turn
//   fwd_*        opponent nodes of the flop and turn, one level per launch: reach of the children,
//                and the values of the folds
//   river_*      the river: whole trees per block, for some river cards of a turn board
//   river_sum    adds up the blocks that share a turn board
//   runout_*     values of the all-ins that wait for the river
//   own_*        traverser nodes of the flop and turn, one level per launch, deepest first: values
//                and update
//   chance_bwd   turn to flop: values of the chance nodes
// At the end `own_save_*` and `river_save_*` leave the values of the traverser's actions where the
// regrets were, as `finalize` does on the CPU.
// Each thread handles four hands. The values of a node are stored by thread, then by action and
// then by hand, so a thread finds its own next to each other.
//
// Reach sums are 32-bit fixed point: additions are exact modulo 2^32, so the card-removal
// subtractions lose nothing and the result does not depend on the order of the sums.
#include "bsp.h"

enum { M_SOLVE = 0, M_EV = 1, M_BEST = 2, M_SAVE = 3 };

// Shared memory of a block, in words. `SharedLayout` in `src/game/gpu/abi.rs` must match.
#define SHARED_FIXED (32 + 4 * PFS_CARDS)
struct Shared {
    u32* tmp;   // for the scans
    u32* cf;    // folding reach per card (the first word of each pair)
    u32* ends;  // running sums at the beginning and at the end of each card's list
    u32* x;     // reach at a terminal node, then its prefix sums by strength
    u32* s;     // folding reach, then the prefix sums of the per-card lists
                // The river also leaves the values of the traverser's showdowns in `x`, and those of
                // the folds in `s`.
    METHOD Shared(const Params& p, u32* m)
        : tmp(m), cf(m + 32), ends(m + 32 + 2 * PFS_CARDS), x(m + SHARED_FIXED), s(m + p.sh_s) {}
    // Hands of thread `t` in a vector of a river program.
    METHOD float* vector(u32 v, u32 t) const { return reinterpret_cast<float*>(tmp) + 4 * (v + t); }
};

FN u32 lo16(u32 x) { return x & 0xffff; }
FN u32 hi16(u32 x) { return x >> 16; }

// Where the opponent never goes, every value must be exactly zero: the traverser's strategy is then
// uniform, as on the CPU, and not the best answer to a rounding error.
#define NO_REACH 1e-20f

// Units of the fixed-point reach: the sum of the vector becomes 2^31.
FN float fixed_scale(float sum) { return 2147483648.f * (1.f / fmaxf_(sum, NO_REACH)); }
FN u32 to_fixed(float v, float k) { return trunc_u(fma_(v, k, 0.5f)); }

// A node on one board.
struct Node {
    u64 regret, strat;  // addresses
    u64 scale;
    const float* lock;  // null when it is not locked
    float af, aw, al, tie;
    u32 na, flags;
};

template <class N>
FN void set_payoffs(Node& n, const N& d) {
    n.af = d.af;
    n.aw = d.aw;
    n.al = d.al;
    n.tie = d.at;
    n.na = d.na;
    n.flags = d.flags;
}

FN const float* lock_row(const Params& p, i32 lock, u32 board) {
    if (lock < 0) return nullptr;
    const u64 row = ptr<u64>(p.lock_index)[(u64)lock * p.n_boards + board];
    return row == ~0ull ? nullptr : ptr<float>(p.lock_data) + row;
}

// Actions whose strategy sums are stored (see `Params::strat`).
FN constexpr u32 sum_rows(bool f32, u32 na) { return f32 || na < 2 ? na : na - 1; }

FN Node node_at(const Params& p, const NodeDesc& d, u32 board, u32 stride, bool f32) {
    Node n;
    const u32 size = f32 ? 4 : 2;
    n.regret = p.regret + (d.store + (u64)board * (d.na * stride)) * size;
    n.strat = p.strat + (d.sums + (u64)board * (sum_rows(f32, d.na) * stride)) * size;
    n.scale = p.rscale + 4 * (d.scale + (u64)board * ((stride + PFS_CHUNK - 1) / PFS_CHUNK));
    n.lock = lock_row(p, d.lock, board);
    set_payoffs(n, d);
    return n;
}

// Locked strategy of an action for a thread's hands, negative where they are free.
FN f4 locked_action(const Node& nd, u32 t, u32 na, u32 a) {
    const float* row = nd.lock + 4 * t * na + 2 * a;
    f4 l;
    for (int k = 0; k < 4; k++) l.v[k] = row[k / 2 * (2 * na) + k % 2];
    return l;
}

struct Act {
    u32 kind, a, b;
};

// Stored values of an action for two hands, as they are in memory.
template <bool F32>
struct Pair;
template <>
struct Pair<true> {
    float q[2];
    METHOD float regret(int k) const { return q[k]; }
    METHOD float sum(int k) const { return q[k]; }
};
template <>
struct Pair<false> {
    u32 q;
    // As the low bits of a float they are 2^23 more than what they are. It takes a subtraction, which
    // the GPU does faster than the conversion of an integer.
    METHOD static float half(u32 x, int k, float bias) {
        return from_bits((k ? x >> 16 : x & 0xffff) | 0x4b000000u) - bias;
    }
    METHOD float sum(int k) const { return half(q, k, 8388608.f); }
    // The flipped bit adds 2^15 more, for the sign.
    METHOD float regret(int k) const { return half(q ^ 0x80008000u, k, 8421376.f); }
};
// From two floats. The 16-bit integers are in their low bits.
FN void pack(Pair<true>& to, float x, float y) { to.q[0] = x; to.q[1] = y; }
FN void pack(Pair<false>& to, float x, float y) { to.q = (bits(x) & 0xffff) | (bits(y) << 16); }

// Copies `N` words, in units of `u4`, or of `w2` when they are not whole.
template <u32 N>
FN void load_words(u32* to, const u32* from) {
    constexpr u32 STEP = N % 4 ? 2 : 4;
    UNROLL_ALL
    for (u32 i = 0; i < N; i += STEP) {
        u4 x;
        if (STEP == 4) x = load_u4(from + i);
        else reinterpret_cast<w2&>(x) = load_w2(from + i);
        UNROLL_ALL
        for (u32 k = 0; k < STEP; k++) to[i + k] = x.v[k];
    }
}
template <u32 N>
FN void store_words(u32* to, const u32* from) {
    constexpr u32 STEP = N % 4 ? 2 : 4;
    UNROLL_ALL
    for (u32 i = 0; i < N; i += STEP) {
        u4 x;
        UNROLL_ALL
        for (u32 k = 0; k < STEP; k++) x.v[k] = from[i + k];
        if (STEP == 4) store_u4(to + i, x);
        else store_w2(to + i, reinterpret_cast<const w2&>(x));
    }
}

// Regrets or strategy sums of a node for a thread's hands: those of the first two hands, by action,
// and then those of the other two. `M` of the `N` actions are stored. With an unknown number of
// actions they stay in memory.
template <bool F32, u32 N, u32 M = N>
struct Row {
    static constexpr u32 WORDS = 2 * M * sizeof(Pair<F32>) / 4;
    Pair<F32> held[2 * M];
    METHOD void load(u64 base, u32 t, u32) {
        load_words<WORDS>(reinterpret_cast<u32*>(held), ptr<u32>(base) + t * WORDS);
    }
    METHOD void clear() {
        UNROLL_ALL
        for (u32 i = 0; i < WORDS; i++) reinterpret_cast<u32*>(held)[i] = 0;
    }
    METHOD void store(u64 base, u32 t, u32) {
        store_words<WORDS>(mptr<u32>(base) + t * WORDS, reinterpret_cast<const u32*>(held));
    }
    METHOD Pair<F32> get(u32 h, u32 a) const { return held[h * M + a]; }
    METHOD void put(u32 h, u32 a, const Pair<F32>& x) { held[h * M + a] = x; }
};
template <bool F32>
struct Row<F32, 0, 0> {
    Pair<F32>* at;
    u32 na;
    METHOD void load(u64 base, u32 t, u32 n) {
        at = mptr<Pair<F32>>(base) + 2 * t * n;
        na = n;
    }
    METHOD void clear() {}
    METHOD void store(u64, u32, u32) {}
    METHOD Pair<F32> get(u32 h, u32 a) const { return at[h * na + a]; }
    METHOD void put(u32 h, u32 a, const Pair<F32>& x) { at[h * na + a] = x; }
};

// What the sums of two hands leave for the last action. Each one was rounded, so they can add up to a
// little more than the total.
struct Rest {
    u32 used[2];
    METHOD Rest() : used{0, 0} {}
    METHOD void add(const Pair<false>& x) {
        used[0] += x.q & 0xffff;
        used[1] += x.q >> 16;
    }
    METHOD Pair<false> left(u32 total) const {
        const u32 lo = total - (used[0] < total ? used[0] : total);
        const u32 hi = total - (used[1] < total ? used[1] : total);
        return {lo | hi << 16};
    }
};

// A row that can also be of the average strategy, with all its actions.
template <bool F32, u32 N>
struct FullRow : Row<F32, N> {
    METHOD void load_sums(u64 base, u32 t, u32 na, u32) { this->load(base, t, na); }
};
template <u32 N>
struct FullRow<false, N> : Row<false, N> {
    METHOD void load_sums(u64 base, u32 t, u32, u32 total) {
        Row<false, N, N - 1> row;
        row.load(base, t, N - 1);
        UNROLL_ALL
        for (u32 h = 0; h < 2; h++) {
            Rest rest;
            UNROLL_ALL
            for (u32 a = 0; a < N - 1; a++) {
                rest.add(row.get(h, a));
                this->put(h, a, row.get(h, a));
            }
            this->put(h, N - 1, rest.left(total));
        }
    }
};
template <>
struct FullRow<false, 0> : Row<false, 0> {
    u32 total;
    METHOD void load_sums(u64 base, u32 t, u32 n, u32 sum) {
        load(base, t, sum_rows(false, n));
        total = sum;
    }
    METHOD Pair<false> get(u32 h, u32 a) const {
        if (a < na) return at[h * na + a];
        Rest rest;
        for (u32 i = 0; i < na; i++) rest.add(at[h * na + i]);
        return rest.left(total);
    }
};

// Weight of an action from its regret or strategy sum. The floor, the least normal number, makes the
// strategy uniform when they are all zero. Next to any other weight it gives a reach below
// `NO_REACH`, which counts as zero.
FN float weight(float x) { return fmaxf_(x, 1.2e-38f); }

// The same for 32-bit regrets, which have no least step and need exact zeros: weight of an action
// given the sum of `fmaxf_(x, 0.f)` over all of them.
FN float weight32(float x, float sum) { return sum > 0.f ? fmaxf_(x, 0.f) : 1.f; }

// The row that says how a player plays: the regrets, or the average strategy if `AVG`.
template <bool F32, u32 N, bool AVG>
struct RowOf {
    typedef Row<F32, N> type;
};
template <bool F32, u32 N>
struct RowOf<F32, N, true> {
    typedef FullRow<F32, N> type;
};
template <bool F32, u32 N>
FN void load_row(Row<F32, N>& row, const Node& nd, u32 t, u32 na, u32) {
    row.load(nd.regret, t, na);
}
template <bool F32, u32 N>
FN void load_row(FullRow<F32, N>& row, const Node& nd, u32 t, u32 na, u32 total) {
    row.load_sums(nd.strat, t, na, total);
}

// Table rows of a thread's hands on one board. All but `cards` and `same` are for the river.
struct Hands {
    u4 cards;
    w2 same;  // u16
    u4 lohi, pa, pb;
    w2 la, lb;  // entries of the opponent's per-card lists
    u32 start;  // list of card `t`
    METHOD u32 same_hand(int k) const {
        const u32 x = opaque(same.v[k >> 1]);
        return k & 1 ? hi16(x) : lo16(x);
    }
};

// Threads that have hands of the opponent and of the traverser on a board.
struct Used {
    u32 so, sp;
};

FN Used used_threads(const BoardDesc& bd, u32 own) {
    const u32 so = ((own ? bd.n[0] : bd.n[1]) + 3) / 4, sp = ((own ? bd.n[1] : bd.n[0]) + 3) / 4;
    return {so ? so : 1, sp ? sp : 1};
}

FN Hands load_hands(const Params& p, u32 tab, bool river, Used n, u32 t) {
    const u32 sp = p.sp, so = p.so;
    Hands h = {};  // not what the thread had before, which would take registers
    if (t < n.sp) {
        h.cards = load_u4(ptr<u32>(p.cards_own) + (u64)tab * sp + 4 * t);
        h.same = load_w2(ptr<u16>(p.same_own) + (u64)tab * sp + 4 * t);
        if (river) {
            h.lohi = load_u4(ptr<u32>(p.lohi_own) + (u64)tab * sp + 4 * t);
            const u32* pos = ptr<u32>(p.pos_own) + (u64)tab * 2 * sp + 4 * t;
            h.pa = load_u4(pos);
            h.pb = load_u4(pos + sp);
        }
    }
    if (river && t < n.so) {
        const u4 list = load_u4(
            reinterpret_cast<const u32*>(ptr<u16>(p.list_opp) + (u64)tab * 2 * so + 8 * t));
        h.la.v[0] = list.v[0];
        h.la.v[1] = list.v[1];
        h.lb.v[0] = list.v[2];
        h.lb.v[1] = list.v[3];
    }
    if (river && t < PFS_DUMMY) h.start = ptr<u32>(p.start_opp)[tab * PFS_DUMMY + t];
    return h;
}

// Prefix sums of the reach in `sh.x` by strength (in its place) and by card. `sh.x` must be
// synchronised.
FN void showdown_scan(const Params& p, const Shared& sh, u32 tab, Used n, LV<Hands>& hands,
                      u32 threads) {
    LV<u4> s0, s1;
    LV<u32> x, s, xoff, soff;
    PAR(t) {
        x[t] = s[t] = 0;
        s0[t] = s1[t] = zero_u4();
        if (t < n.so) {
            const Hands& h = hands[t];
            u32 run = 0;
            for (int k = 0; k < 4; k++) {
                const u32 i = opaque(h.la.v[k >> 1]);
                s0[t].v[k] = run;
                run += word(sh.x, k & 1 ? hi16(i) : lo16(i));
            }
            for (int k = 0; k < 4; k++) {
                const u32 i = opaque(h.lb.v[k >> 1]);
                s1[t].v[k] = run;
                run += word(sh.x, k & 1 ? hi16(i) : lo16(i));
            }
            s[t] = run;
            const u4 f = load_u4(sh.x + 4 * t);
            x[t] = f.v[0] + f.v[1] + f.v[2] + f.v[3];
        }
    }
    block_scan2(x, xoff, s, soff, sh.tmp, threads);
    PAR(t) {
        if (t < n.so) {
            const u4 f = load_u4(sh.x + 4 * t);
            u4 a = s0[t], b = s1[t], c;
            for (int k = 0; k < 4; k++) {
                a.v[k] += soff[t];
                b.v[k] += soff[t];
            }
            u32 run = xoff[t];
            for (int k = 0; k < 4; k++) { c.v[k] = run; run += f.v[k]; }
            store_u4(sh.x + 4 * t, c);
            store_u4(sh.s + 8 * t, a);
            store_u4(sh.s + 8 * t + 4, b);
            if (t + 1 == n.so) {
                const u32 all = soff[t] + s[t];
                sh.x[4 * n.so] = sh.x[p.so] = sh.x[p.so + 1] = run;
                sh.s[8 * n.so] = all;
                // the padding hands add up to nothing
                sh.ends[2 * PFS_DUMMY] = sh.ends[2 * PFS_DUMMY + 1] = all;
                sh.ends[2 * PFS_ALL] = 0;
                sh.ends[2 * PFS_ALL + 1] = run;
            }
        }
    }
    SYNC;
    PAR(t) {
        for (u32 c = t; c < PFS_DUMMY; c += threads) {
            const u32 i = c == t ? opaque(hands[t].start) : ptr<u32>(p.start_opp)[tab * PFS_DUMMY + c];
            w2 e;
            e.v[0] = word(sh.s, lo16(i));
            e.v[1] = word(sh.s, hi16(i));
            store_w2(sh.ends + 2 * c, e);
        }
    }
    SYNC;
}

// Payoffs of a terminal node for one unit of fixed-point reach.
struct Payoff {
    float fold, win, lose, tie;
    METHOD Payoff(const Node& nd, float sum) {
        const float unit = sum * (1.f / 2147483648.f);
        fold = nd.af * unit;
        win = nd.aw * unit;
        lose = nd.al * unit;
        tie = nd.tie * unit;
    }
};

// Showdown value of hand `k`, and its fold value from the same reach when `fold`.
FN void showdown_value(const Shared& sh, const Hands& h, int k, u32 total, const Payoff& pay,
                       bool fold, float& sd, float& fd) {
    const u32 a = opaque(h.pa.v[k]), b = opaque(h.pb.v[k]), i = opaque(h.lohi.v[k]);
    const u32 c = opaque(h.cards.v[k]);
    const w2 e1 = load_w2(sh.ends + lo16(c) / 4);
    const w2 e2 = load_w2(sh.ends + hi16(c) / 4);
    const u32 before = e1.v[0] + e2.v[0], after = e1.v[1] + e2.v[1];
    const u32 win = word(sh.x, lo16(i)) + before - word(sh.s, lo16(a)) - word(sh.s, lo16(b));
    const u32 lose = total - after - word(sh.x, hi16(i)) + word(sh.s, hi16(a)) + word(sh.s, hi16(b));
    sd = fma_(pay.win, to_f(win), pay.lose * to_f(lose));
    fd = 0.f;
    if (fold || pay.tie != 0.f) {
        const u32 same = h.same_hand(k);
        const u32 all = total + before - after + word(sh.x + 1, same) - word(sh.x, same);
        if (pay.tie != 0.f) sd = fma_(pay.tie, to_f(all - win - lose), sd);
        if (fold) fd = pay.fold * to_f(all);
    }
}

FN float fold_value(const Shared& sh, const u32* reach, const Hands& h, int k, u32 total,
                    float payoff) {
    const u32 c = opaque(h.cards.v[k]);
    return payoff *
           to_f(total - word(sh.cf, lo16(c)) - word(sh.cf, hi16(c)) + word(reach, h.same_hand(k)));
}

FN void clear_cards(const Shared& sh, u32 t, u32 threads) {
    for (u32 c = t; c < PFS_CARDS; c += threads) sh.cf[2 * c] = 0;
}

FN void add_cards(const Params& p, const Shared& sh, u32 tab, u32 t, const u4& x) {
    const u4 c = load_u4(ptr<u32>(p.cards_opp) + (u64)tab * p.so + 4 * t);
    for (int k = 0; k < 4; k++) {
        shared_add(sh.cf + lo16(c.v[k]) / 4, x.v[k]);
        shared_add(sh.cf + hi16(c.v[k]) / 4, x.v[k]);
    }
}

// ---------------------------------------------------------------------------------------------

// Runs `f` with the number of actions as a constant, so that its loops unroll, when it is small.
template <u32 N>
struct Fixed {
    static constexpr u32 value = N;
};
template <class F>
FN void with_actions(u32 na, F f) {
    if (na == 2) f(Fixed<2>());
    else if (na == 3) f(Fixed<3>());
    else if (na == 4) f(Fixed<4>());
    else f(Fixed<0>());
}

FN float sum4(const f4& r) { return r.v[0] + r.v[1] + r.v[2] + r.v[3]; }

// A node where the opponent acts, reached with `reach(t)`. Hands the reach of each action that goes
// on to `child(t, act, reach)` and gives the values of the others in `v`.
template <bool F32, bool AVG, bool RIVER, bool GENERAL, class Acts, class Reach, class Child>
FN void opponent_node(const Params& p, const Node& nd, u32 tab, Used n, Acts acts,
                      const Shared& sh, LV<Hands>& hands, Reach reach, LV<f4>& v, Child child,
                      u32 threads) {
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    const bool ends = has_sd || has_fold;
    LV<float> sum;
    LV<u32> fsum;
    PAR(t) {
        if (has_fold) clear_cards(sh, t, threads);
    }
    with_actions(nd.na, [&](auto fixed) {
        constexpr u32 N = decltype(fixed)::value;
        const u32 na = N ? N : nd.na;
        if (ends) {
            PAR(t) sum[t] = t < n.so ? sum4(reach(t)) : 0.f;
            block_max(sum, reinterpret_cast<float*>(sh.tmp), threads);
        }
        PAR(t) {
            fsum[t] = 0;
            if (t < n.so) {
                const float unit = ends ? fixed_scale(sum[t] * n.so) : 0.f;
                const f4 r = reach(t);
                // Hands that never come here play anything: their row is not read.
                typename RowOf<F32, N, AVG>::type row;
                if (!RIVER || N == 0 || sum4(r) > NO_REACH) load_row(row, nd, t, na, p.total >> 16);
                else row.clear();
                f4 each, sums;  // `sums` only for 32 bits
                UNROLL_ALL
                for (int k = 0; k < 4; k++) {
                    float den = 0.f;
                    UNROLL(N)
                    for (u32 a = 0; a < na; a++) {
                        const Pair<F32> x = row.get(k / 2, a);
                        const float w = AVG ? x.sum(k % 2) : x.regret(k % 2);
                        den += F32 ? fmaxf_(w, 0.f) : weight(w);
                    }
                    if (F32) {
                        sums.v[k] = den;
                        if (den == 0.f) den = (float)na;
                    }
                    each.v[k] = r.v[k] * (1.f / den);
                }
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Pair<F32> x[2] = {row.get(0, a), row.get(1, a)};
                    f4 q;
                    UNROLL_ALL
                    for (int k = 0; k < 4; k++) {
                        const float w = AVG ? x[k / 2].sum(k % 2) : x[k / 2].regret(k % 2);
                        q.v[k] = (F32 ? weight32(w, sums.v[k]) : weight(w)) * each.v[k];
                    }
                    if (GENERAL && nd.lock) {
                        const f4 l = locked_action(nd, t, na, a);
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) q.v[k] = l.v[k] * r.v[k];
                    }
                    const Act act = acts.template get<N>(a);
                    if (act.kind == ACT_CHILD) {
                        child(t, act, q);
                        continue;
                    }
                    u4 i;
                    for (int k = 0; k < 4; k++) i.v[k] = to_fixed(q.v[k], unit);
                    if (RIVER && act.kind == ACT_SHOWDOWN) {
                        store_u4(sh.x + 4 * t, i);
                    } else {
                        store_u4(sh.s + 4 * t, i);
                        add_cards(p, sh, tab, t, i);
                        fsum[t] = i.v[0] + i.v[1] + i.v[2] + i.v[3];
                    }
                }
            }
            if (ends && t == 0) sh.x[p.so] = sh.s[p.so] = 0;
        }
    });
    if (!ends) return;
    if (has_fold) block_add(fsum, sh.cf + 2 * PFS_ALL, threads);
    SYNC;
    if (has_fold) {
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t] * n.so);
                const u32 total = sh.cf[2 * PFS_ALL];
                for (int k = 0; k < 4; k++)
                    v[t].v[k] = fold_value(sh, sh.s, hands[t], k, total, pay.fold);
            }
        }
    }
    if (has_sd) {
        // It synchronises before it writes to `sh.s`.
        showdown_scan(p, sh, tab, n, hands, threads);
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t] * n.so);
                const u32 total = sh.x[p.so];
                for (int k = 0; k < 4; k++) {
                    float sd, fd;
                    showdown_value(sh, hands[t], k, total, pay, false, sd, fd);
                    v[t].v[k] = has_fold ? v[t].v[k] + sd : sd;
                }
            }
        }
    }
    SYNC;
}

// Values of the traverser's fold and showdown at a node that the opponent reaches with `reach(t)`.
template <bool RIVER, class Reach>
FN void own_terminals(const Params& p, const Node& nd, u32 tab, Used n, const Shared& sh,
                      LV<Hands>& hands, Reach reach, LV<f4>& sdv, LV<f4>& fdv, u32 threads) {
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    LV<float> sum;
    LV<u32> fsum;
    PAR(t) {
        sum[t] = t < n.so ? sum4(reach(t)) : 0.f;
        if (!has_sd) clear_cards(sh, t, threads);
    }
    block_max(sum, reinterpret_cast<float*>(sh.tmp), threads);
    PAR(t) {
        fsum[t] = 0;
        if (t < n.so) {
            const float unit = fixed_scale(sum[t] * n.so);
            const f4 r = reach(t);
            u4 f;
            for (int k = 0; k < 4; k++) f.v[k] = to_fixed(r.v[k], unit);
            store_u4(sh.x + 4 * t, f);
            if (!has_sd) {
                add_cards(p, sh, tab, t, f);
                fsum[t] = f.v[0] + f.v[1] + f.v[2] + f.v[3];
            }
        }
        if (t == 0) sh.x[p.so] = 0;
    }
    if (!has_sd) block_add(fsum, sh.cf + 2 * PFS_ALL, threads);
    SYNC;
    if (has_sd) {
        showdown_scan(p, sh, tab, n, hands, threads);
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t] * n.so);
                const u32 total = sh.x[p.so];
                for (int k = 0; k < 4; k++)
                    showdown_value(sh, hands[t], k, total, pay, has_fold, sdv[t].v[k],
                                   fdv[t].v[k]);
            }
        }
    } else {
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t] * n.so);
                const u32 total = sh.cf[2 * PFS_ALL];
                for (int k = 0; k < 4; k++)
                    fdv[t].v[k] = fold_value(sh, sh.x, hands[t], k, total, pay.fold);
            }
        }
    }
    SYNC;
}

// Values of a node whose actions the traverser picks best, but for the locked hands.
template <class Acts, class Value>
FN void best_node(const Node& nd, Acts acts, Value value, u32 used, LV<f4>& v, u32 threads) {
    PAR(t) {
        if (t < used) {
            f4 best = value(t, acts.template get<0>(0));
            if (nd.lock) {
                const f4 l = locked_action(nd, t, nd.na, 0);
                for (int k = 0; k < 4; k++)
                    if (l.v[k] >= 0.f) best.v[k] *= l.v[k];
            }
            for (u32 a = 1; a < nd.na; a++) {
                f4 c = value(t, acts.template get<0>(a)), l;
                if (nd.lock) l = locked_action(nd, t, nd.na, a);
                for (int k = 0; k < 4; k++)
                    best.v[k] = nd.lock && l.v[k] >= 0.f ? best.v[k] + c.v[k] * l.v[k]
                                                         : fmaxf_(best.v[k], c.v[k]);
            }
            v[t] = best;
        }
    }
}

// A node where the traverser acts: its values from those of its actions, `value(t, act)`, and the
// update of its regrets and strategy. `M_SAVE` stores the values of the actions instead of regrets.
//
// `GENERAL` is for locked nodes and for the iterations that erase the positive regrets. A pure
// strategy must then leave a regret of exactly 0, or the sign of a rounding error would choose the
// next strategy.
template <bool F32, int MODE, bool GENERAL, u32 N, class Acts, class Value>
FN void own_node(const Params& p, const Node& nd, Acts acts, Value value, u32 used, LV<f4>& v,
                 u32 threads) {
    const u32 na = N ? N : nd.na;
    const bool locked = GENERAL && nd.lock;
    const u32 kept = sum_rows(F32, na);
    LV<typename RowOf<F32, N, MODE != M_SOLVE>::type> row;
    LV<float> rmax, da, db;

    auto lock = [&](u32 t, u32 a) {
        return locked ? locked_action(nd, t, na, a) : zero_f4();
    };
    // New regret of an action for a hand, from its stored regret and its value. It is computed
    // twice, because registers are scarcer than instructions.
    auto regret = [&](u32 t, u32 k, float x, float y, const f4& l) {
        if (MODE == M_SAVE) return y;
        if (!F32 && locked && l.v[k] >= 0.f) return 0.f;
        if (GENERAL) return fma_(x, x > 0.f ? da[t] : db[t], y) - v[t].v[k];
        // 16 bits lose the floor of `weight`, which is there already.
        const float positive = F32 ? fmaxf_(x, 0.f) : weight(x);
        return fma_(positive, da[t], fma_(x, db[t], y - v[t].v[k]));
    };

    PAR(t) {
        rmax[t] = 0.f;
        if (t < used) {
            Row<F32, N, sum_rows(F32, N)> sums;
            load_row(row[t], nd, t, na, p.total & 0xffff);
            if (MODE == M_SOLVE) {
                sums.load(nd.strat, t, kept);
                const float unit = F32 ? 1.f : ptr<float>(nd.scale)[t / 32] * (1.f / 32767.f);
                da[t] = (GENERAL ? p.alpha : p.alpha - p.beta) * unit;
                db[t] = p.beta * unit;
            }
            float m = 0.f;
            // Two hands at a time, for the same reason.
            UNROLL_ALL
            for (u32 h = 0; h < 2; h++) {
                float den[2] = {0.f, 0.f}, inv[2] = {0.f, 0.f}, sum[2] = {0.f, 0.f};
                auto stored = [&](const Pair<F32>& x, u32 k) {
                    return MODE == M_SOLVE ? x.regret(k) : x.sum(k);
                };
                // Probability of an action. A pure strategy is exactly 1 when `GENERAL`.
                auto prob = [&](const Pair<F32>& x, u32 k, const f4& l) {
                    if (locked && l.v[2 * h + k] >= 0.f) return l.v[2 * h + k];
                    if (F32 && den[k] == 0.f) return inv[k];
                    const float w = stored(x, k), q = F32 ? fmaxf_(w, 0.f) : weight(w);
                    return GENERAL && q == den[k] ? 1.f : q * inv[k];
                };
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Pair<F32> x = row[t].get(h, a);
                    UNROLL_ALL
                    for (u32 k = 0; k < 2; k++) {
                        const float w = stored(x, k);
                        den[k] += F32 ? fmaxf_(w, 0.f) : weight(w);
                    }
                }
                UNROLL_ALL
                for (u32 k = 0; k < 2; k++)
                    inv[k] = 1.f / (F32 && den[k] == 0.f ? (float)na : den[k]);
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Pair<F32> x = row[t].get(h, a);
                    const f4 y = value(t, acts.template get<N>(a)), l = lock(t, a);
                    float s[2];
                    UNROLL_ALL
                    for (u32 k = 0; k < 2; k++) {
                        const float q = prob(x, k, l);
                        sum[k] = fma_(q, y.v[2 * h + k], sum[k]);
                        if (MODE != M_SOLVE || a >= kept) continue;
                        s[k] = fma_(sums.get(h, a).sum(k), p.keep, q * p.gain);
                        if (!F32 && locked && l.v[2 * h + k] >= 0.f) s[k] = 0.f;
                        // Adding 2^23 rounds to an integer and leaves it in the low bits.
                        if (!F32) s[k] += 8388608.f;
                    }
                    if (MODE != M_SOLVE || a >= kept) continue;
                    Pair<F32> to;
                    pack(to, s[0], s[1]);
                    sums.put(h, a, to);
                }
                v[t].v[2 * h] = sum[0];
                v[t].v[2 * h + 1] = sum[1];
                if (F32 || (MODE != M_SOLVE && MODE != M_SAVE)) continue;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Pair<F32> x = row[t].get(h, a);
                    const f4 y = value(t, acts.template get<N>(a)), l = lock(t, a);
                    UNROLL_ALL
                    for (u32 k = 0; k < 2; k++)
                        m = fmaxf_(m, fabsf_(regret(t, 2 * h + k, x.regret(k), y.v[2 * h + k], l)));
                }
            }
            if (MODE == M_SOLVE) sums.store(nd.strat, t, kept);
            rmax[t] = m;
        }
    }
    if (MODE != M_SOLVE && MODE != M_SAVE) return;

    if (!F32) warp_max(rmax, threads);
    if (!F32 && MODE == M_SAVE) {
        // The CPU has a scale per node: the largest of those of the warps.
        PAR(t) {
            if (t < used && t % 32 == 0) mptr<float>(nd.scale)[t / 32] = rmax[t];
        }
        SYNC;
        PAR(t) {
            for (u32 w = 0; t < used && w < (used + 31) / 32; w++)
                rmax[t] = fmaxf_(rmax[t], ptr<float>(nd.scale)[w]);
        }
    }
    PAR(t) {
        if (t < used) {
            const float unit = 32767.f * (1.f / fmaxf_(rmax[t], 1e-30f));
            if (!F32 && MODE == M_SOLVE && t % 32 == 0) mptr<float>(nd.scale)[t / 32] = rmax[t];
            // The row held the strategy.
            if (MODE == M_SAVE) row[t].load(nd.regret, t, na);
            UNROLL_ALL
            for (u32 h = 0; h < 2; h++) {
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Pair<F32> x = row[t].get(h, a);
                    const f4 y = value(t, acts.template get<N>(a)), l = lock(t, a);
                    float r[2];
                    UNROLL_ALL
                    for (u32 k = 0; k < 2; k++) {
                        r[k] = regret(t, 2 * h + k, x.regret(k), y.v[2 * h + k], l);
                        // Adding 1.5 * 2^23 does the same for signed integers.
                        if (!F32) r[k] = fma_(r[k], unit, 12582912.f);
                    }
                    Pair<F32> to;
                    pack(to, r[0], r[1]);
                    row[t].put(h, a, to);
                }
            }
            row[t].store(nd.regret, t, na);
        }
    }
}

template <bool F32, int MODE, bool GENERAL, class Acts, class Value>
FN void traverser_node(const Params& p, const Node& nd, Acts acts, Value value, u32 used,
                       LV<f4>& v, u32 threads) {
    if (MODE == M_BEST || (MODE != M_SAVE && nd.na == 1)) {
        best_node(nd, acts, value, used, v, threads);
        return;
    }
    with_actions(nd.na, [&](auto fixed) {
        own_node<F32, MODE, GENERAL, decltype(fixed)::value>(p, nd, acts, value, used, v, threads);
    });
}

// ---------------------------------------------------------------------------------------------
// Flop and turn: one node and board per block.

struct StreetActs {
    const ActDesc* first;
    template <u32 N>
    METHOD Act get(u32 a) const { return {first[a].kind, first[a].a, first[a].b}; }
};

template <bool F32, bool AVG>
FN void forward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc d = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const u32 tab = ptr<BoardDesc>(p.boards)[b].tab;
    const float* rin = ptr<float>(p.reach) + ((u64)d.reach * p.n_boards + b) * so;
    const Used n = {so / 4, sp / 4};
    const Shared sh(p, mem);
    LV<Hands> hands;
    LV<f4> v;
    PAR(t) {
        if (d.flags & NODE_FOLD) hands[t] = load_hands(p, tab, false, n, t);
    }
    auto reach = [&](u32 t) { return load_f4(rin + 4 * t); };
    auto child = [&](u32 t, const Act& act, const f4& q) {
        store_f4(mptr<float>(p.reach) + ((u64)act.a * p.n_boards + b) * so + 4 * t, q);
    };
    opponent_node<F32, AVG, false, true>(p, node_at(p, d, b, so, F32), tab, n,
                                         StreetActs{ptr<ActDesc>(p.acts) + d.act}, sh, hands, reach,
                                         v, child, threads);
    if (!(d.flags & NODE_FOLD)) return;
    float* out = mptr<float>(p.cfv) + ((u64)d.cfv * p.n_boards + b) * sp;
    PAR(t) {
        if (t < n.sp) store_f4(out + 4 * t, v[t]);
    }
}

template <bool F32, int MODE>
FN void own(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc d = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const u32 tab = ptr<BoardDesc>(p.boards)[b].tab;
    const Node nd = node_at(p, d, b, sp, F32);
    const Used n = {so / 4, sp / 4};
    const Shared sh(p, mem);
    LV<f4> sdv, fdv, v;
    if (d.flags & NODE_FOLD) {
        const float* rin = ptr<float>(p.reach) + ((u64)d.reach * p.n_boards + b) * so;
        LV<Hands> hands;
        PAR(t) hands[t] = load_hands(p, tab, false, n, t);
        auto reach = [&](u32 t) { return load_f4(rin + 4 * t); };
        own_terminals<false>(p, nd, tab, n, sh, hands, reach, sdv, fdv, threads);
    }
    auto value = [&](u32 t, const Act& act) {
        if (act.kind != ACT_CHILD) return fdv[t];
        f4 x = zero_f4();
        for (u32 i = 0; i < act.b; i++) {
            const u32 slot = ptr<u32>(p.slots)[act.a + i];
            const f4 y = load_f4(ptr<float>(p.cfv) + ((u64)slot * p.n_boards + b) * sp + 4 * t);
            for (int k = 0; k < 4; k++) x.v[k] += y.v[k];
        }
        return x;
    };
    traverser_node<F32, MODE, true>(p, nd, StreetActs{ptr<ActDesc>(p.acts) + d.act}, value, n.sp, v,
                                    threads);
    float* out = mptr<float>(p.cfv) + ((u64)d.cfv * p.n_boards + b) * sp;
    PAR(t) {
        if (t < n.sp) store_f4(out + 4 * t, v[t]);
    }
}

// ---------------------------------------------------------------------------------------------
// River: one block walks the trees of a group of lines, for a part of the river cards of a turn
// board. Its reach and value vectors live in shared memory, so the only traffic with the video
// memory is the regrets, the strategies and the tables.

struct RiverActs {
    const RiverOp& op;
    template <u32 N>
    METHOD Act get(u32 a) const {
        const u16* more = reinterpret_cast<const u16*>(&op + 1);
        const u32 kind = a == op.fold ? ACT_FOLD : a == op.show ? ACT_SHOWDOWN : ACT_CHILD;
        return {kind, N || a < PFS_OP_ACTIONS ? op.acts[a] : more[a - PFS_OP_ACTIONS], 0};
    }
};

// Where the strategies of a node are on a board, in bytes from those of board 0.
template <bool F32>
FN u64 sums_at(const Params& p, const RiverOp& op, u32 board) {
    const u32 stride = op.flags & NODE_OWN ? p.sp : p.so;
    const u32 step = sum_rows(F32, op.na) < op.na ? op.step - stride : op.step;
    return (u64)(board * step) * (F32 ? 4 : 2);
}

template <bool F32, int MODE, bool GENERAL>
FN void river_op(const Params& p, const RiverOp& op, u32 board, u32 tab, Used n, const Shared& sh,
                 LV<Hands>& hands, u32 threads) {
    Node nd;
    nd.regret = op.regret + (u64)(board * op.step) * (F32 ? 4 : 2);
    nd.strat = op.strat + sums_at<F32>(p, op, board);
    nd.scale = op.scale + 4 * (board * ((p.sp + PFS_CHUNK - 1) / PFS_CHUNK));
    nd.lock = GENERAL ? lock_row(p, op.lock, board) : nullptr;
    nd.af = op.af;
    nd.aw = op.aw;
    nd.al = op.al;
    nd.tie = op.at;
    nd.na = op.na;
    nd.flags = op.flags;
    const RiverActs acts = {op};
    LV<f4> v;
    auto reach = [&](u32 t) { return load_f4(sh.vector(op.reach, t)); };
    if (op.flags & NODE_OWN) {
        const bool ends = op.flags & (NODE_FOLD | NODE_SHOWDOWN);
        if (ends) {
            LV<f4> sdv, fdv;
            own_terminals<true>(p, nd, tab, n, sh, hands, reach, sdv, fdv, threads);
            // The vectors of these actions.
            PAR(t) {
                if (t < n.sp) {
                    if (op.flags & NODE_SHOWDOWN)
                        store_f4(reinterpret_cast<float*>(sh.x) + 4 * t, sdv[t]);
                    if (op.flags & NODE_FOLD)
                        store_f4(reinterpret_cast<float*>(sh.s) + 4 * t, fdv[t]);
                }
            }
        }
        auto value = [&](u32 t, const Act& act) { return load_f4(sh.vector(act.a, t)); };
        traverser_node<F32, MODE, GENERAL>(p, nd, acts, value, n.sp, v, threads);
        // The next node may write at the end of the opponent's vectors, where another thread reads.
        if (ends && p.sp > p.so) SYNC;
    } else {
        auto child = [&](u32 t, const Act& act, const f4& q) { store_f4(sh.vector(act.a, t), q); };
        opponent_node<F32, MODE != M_SOLVE, true, GENERAL>(p, nd, tab, n, acts, sh, hands, reach, v,
                                                           child, threads);
    }
    if (op.cfv == PFS_NO_VECTOR) return;
    PAR(t) {
        if (t < n.sp) {
            float* out = sh.vector(op.cfv, t);
            if (op.flags & NODE_ADD) {
                const f4 y = load_f4(out);
                for (int k = 0; k < 4; k++) v[t].v[k] += y.v[k];
            }
            store_f4(out, v[t]);
        }
    }
}

// Asks for what a node stores, except for the hands of the opponent that are not `in` the line.
template <bool F32, int MODE>
FN void touch_op(const Params& p, const RiverOp& op, u32 board, LV<bool>& in, u32 threads) {
    const bool own = op.flags & NODE_OWN;
    const u64 at = (u64)(board * op.step) * (F32 ? 4 : 2), sums = sums_at<F32>(p, op, board);
    const u32 row = op.na * (F32 ? 16 : 8), sums_row = sum_rows(F32, op.na) * (F32 ? 16 : 8);
    PAR(t) {
        if (4 * t < (own ? p.sp : p.so) && (own || in[t])) {
            if (MODE == M_SOLVE) touch(op.regret + at + t * row);
            if (own ? MODE != M_BEST : MODE != M_SOLVE) touch(op.strat + sums + t * sums_row);
            if (!F32 && MODE == M_SOLVE && own && t % 32 == 0)
                touch(op.scale + 4 * (board * ((p.sp + PFS_CHUNK - 1) / PFS_CHUNK) + t / 32));
        }
    }
}

template <bool F32, int MODE, bool GENERAL>
FN void river(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32* const program = CONSTANTS(p);
    const u32 per_board = p.n_groups * p.n_parts, pb = block / per_board;
    const u32 group = block % per_board / p.n_parts, piece = block % p.n_parts;
    const u32 l0 = program[group], l1 = program[group + 1];
    const RiverLine* const lines = reinterpret_cast<const RiverLine*>(program + p.c_lines);
    const RiverOp* const ops = reinterpret_cast<const RiverOp*>(program + p.c_ops);
    const u32 first = program[p.c_boards + pb], n_boards = program[p.c_boards + pb + 1] - first;
    const u32 from = first + piece * n_boards / p.n_parts;
    const u32 to = first + (piece + 1) * n_boards / p.n_parts;
    const u32 so = p.so, sp = p.sp, uso = p.up_so, usp = p.up_sp;
    const Shared sh(p, mem);
    float* const xf = reinterpret_cast<float*>(sh.x);
    LV<Hands> hands;
    // Values of a line. With one part the sum is final; otherwise `river_sum` adds the parts.
    auto output = [&](const RiverLine& ln) {
        if (p.n_parts == 1) return mptr<float>(p.up_cfv) + ((u64)ln.up_cfv * p.up_boards + pb) * usp;
        return mptr<float>(p.cfv) + (((u64)pb * p.n_nodes + ln.index) * p.n_parts + piece) * usp;
    };
    if (from == to) {
        // Isomorphic cards can leave fewer boards than parts.
        PAR(t) {
            for (u32 l = l0; l < l1 && 4 * t < usp; l++)
                store_f4(output(lines[l]) + 4 * t, zero_f4());
        }
        return;
    }

    LV<bool> in;
    for (u32 board = from; board < to; board++) {
        PAR(t) in[t] = true;
        touch_op<F32, MODE>(p, ops[lines[l0].op0], board, in, threads);
        const BoardDesc bd = ptr<BoardDesc>(p.boards)[board];
        const Used n = used_threads(bd, p.player);
        PAR(t) hands[t] = load_hands(p, bd.tab, true, n, t);
        for (u32 l = l0; l < l1; l++) {
            const RiverLine& ln = lines[l];
            PAR(t) {
                const float* up =
                    ptr<float>(p.up_reach) + ((u64)ln.up_reach * p.up_boards + pb) * uso;
                if (4 * t < uso) store_f4(xf + 4 * t, load_f4(up + 4 * t));
                if (t == 0) xf[uso] = 0.f;
            }
            SYNC;
            PAR(t) {
                if (t < n.so) {
                    const s4 i = load_s4(ptr<u16>(p.gather) + (u64)board * so + 4 * t);
                    f4 r;
                    for (int k = 0; k < 4; k++) r.v[k] = word(xf, i.v[k]);
                    store_f4(sh.vector(ln.reach, t), r);
                    in[t] = sum4(r) > NO_REACH;
                }
            }
            SYNC;
            for (u32 i = 0; i < ln.nops;) {
                const RiverOp& op = ops[ln.op0 + i];
                i += op.na > PFS_OP_ACTIONS ? 2 : 1;
                const u32 next = i < ln.nops ? ln.op0 + i : l + 1 < l1 ? lines[l + 1].op0 : PFS_NONE;
                if (i >= ln.nops) {
                    PAR(t) in[t] = true;
                }
                if (next != PFS_NONE) touch_op<F32, MODE>(p, ops[next], board, in, threads);
                river_op<F32, MODE, GENERAL>(p, op, board, bd.tab, n, sh, hands, threads);
            }
            PAR(t) {
                if (t < n.sp) {
                    const f4 v = load_f4(sh.vector(ln.cfv, t));
                    store_f4(xf + 4 * t, v);
                    if (MODE == M_SAVE && p.reach)
                        store_f4(mptr<float>(p.reach) + ((u64)ln.index * p.n_boards + board) * sp +
                                     4 * t,
                                 v);
                }
                if (t == 0) xf[sp] = 0.f;
            }
            SYNC;
            // Isomorphic cards share the board, each with its own order of the hands.
            for (u32 j = bd.card; j < bd.card_end; j++) {
                PAR(t) {
                    if (4 * t < usp) {
                        const u16* back = ptr<u16>(p.back) + ((u64)pb * p.n_cards + j) * usp;
                        const s4 i = load_s4(back + 4 * t);
                        float* const out = output(ln) + 4 * t;
                        f4 sum = zero_f4();
                        if (board > from || j > bd.card) sum = load_f4(out);
                        for (int k = 0; k < 4; k++) sum.v[k] += word(xf, i.v[k]);
                        store_f4(out, sum);
                    }
                }
            }
            SYNC;
        }
    }
}

FN void river_parts(const Params& p, u32 block, u32 threads, u32*) {
    const u32 pb = block / p.n_nodes, usp = p.up_sp;
    const LineDesc ln = ptr<LineDesc>(p.lines)[block % p.n_nodes];
    const float* in = ptr<float>(p.cfv) + (u64)block * p.n_parts * usp;
    float* out = mptr<float>(p.up_cfv) + ((u64)ln.up_cfv * p.up_boards + pb) * usp;
    PAR(t) {
        if (4 * t < usp) {
            f4 s = zero_f4();
            for (u32 i = 0; i < p.n_parts; i++) {
                f4 x = load_f4(in + i * usp + 4 * t);
                for (int k = 0; k < 4; k++) s.v[k] += x.v[k];
            }
            store_f4(out + 4 * t, s);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// All-ins that wait for the river card: a product of the reach by a table with the number of cards
// that win and lose for each pair of hands.

// When what a hand wins is what it can lose, the difference of the cards is enough and takes a byte.
// Otherwise a pair of hands takes two: the cards that win and the cards that lose, with the high bit
// set if the hands can meet.
template <bool DIFF>
struct Equity {
    static constexpr u32 BITS = DIFF ? 8 : 16, LOAD = 128 / BITS;  // pairs of hands in 16 bytes
    u32 stride;                                                    // hands of the opponent
    METHOD Equity(const Params& p) : stride((p.up_so + 15) & ~15u) {}
    // Words of the traverser's hand `h` from the opponent's `o`, a multiple of `LOAD`. A warp reads
    // consecutive words: the rows of 32 hands are interleaved.
    METHOD u32* at(const Params& p, u32 pb, u32 h, u32 o) const {
        const u32 rows = (p.up_sp + 31) & ~31u;
        const u64 first = (u64)(pb * rows + h / 32 * 32) * (stride / LOAD);
        return mptr<u32>(p.equity) + 4 * (first + o / LOAD * 32 + h % 32);
    }
};

// Builds the table, once per solve.
template <bool DIFF>
FN void equity_table(const Params& p, u32 block, u32 threads, u32* mem) {
    typedef Equity<DIFF> Table;
    const Table table(p);
    const u32 usp = p.up_sp, uso = p.up_so, stride = table.stride, nc = p.n_cards;
    const u32 chunks = (usp + threads - 1) / threads;
    const u32 pb = block / chunks, h0 = block % chunks * threads;
    u16* const opp = reinterpret_cast<u16*>(mem);
    // Changes the words of the thread's hand, given the first hand of the opponent of each.
    auto update = [&](u32 h, auto f) {
        for (u32 o = 0; o < stride; o += Table::LOAD) {
            u32* const to = table.at(p, pb, h, o);
            u4 x = load_u4(to);
            for (u32 i = 0; i < 4; i++) x.v[i] = f(x.v[i], o + i * (Table::LOAD / 4));
            store_u4(to, x);
        }
    };
    PAR(t) {
        // Bytes that are never negative while they add up.
        if (DIFF && h0 + t < usp) update(h0 + t, [&](u32, u32) { return 0x40404040u; });
    }
    for (u32 j = 0; j < nc; j++) {
        const u32 child = ptr<u32>(p.back_board)[(u64)pb * nc + j];
        if (child == PFS_NONE) continue;
        const u32 tab = ptr<BoardDesc>(p.boards)[child].tab;
        PAR(t) {
            const u16* from = ptr<u16>(p.back_opp) + ((u64)pb * nc + j) * uso;
            for (u32 o = t; o < stride; o += threads) opp[o] = o < uso ? from[o] : 4 * p.so;
        }
        SYNC;
        PAR(t) {
            const u32 h = h0 + t;
            const u32 at = h < usp ? ptr<u16>(p.back)[((u64)pb * nc + j) * usp + h] : 4 * p.sp;
            if (at != 4 * p.sp) {
                const u32 lohi = ptr<u32>(p.lohi_own)[(u64)tab * p.sp + at / 4];
                update(h, [&](u32 x, u32 o) {
                    for (u32 i = 0; i < 32 / Table::BITS; i++) {
                        const u32 q = opp[o + i];
                        const u32 win = q < lo16(lohi), lose = q >= hi16(lohi) && q < 4 * p.so;
                        x += (DIFF ? win - lose : win | lose << 8) << (Table::BITS * i);
                    }
                    return x;
                });
            }
        }
        SYNC;
    }
    // Hands that share a card never meet.
    PAR(t) {
        const u32 h = h0 + t;
        if (h < usp) {
            const u32 mine = ptr<u32>(p.up_cards_own)[(u64)pb * usp + h];
            update(h, [&](u32 x, u32 o) {
                for (u32 i = 0; i < 32 / Table::BITS; i++) {
                    const u32 to = Table::BITS * i, mask = (DIFF ? 0xffu : 0xffffu) << to;
                    const u32 c = o + i < uso ? ptr<u32>(p.up_cards_opp)[(u64)pb * uso + o + i] : mine;
                    const bool meet = lo16(c) != lo16(mine) && lo16(c) != hi16(mine) &&
                                      hi16(c) != lo16(mine) && hi16(c) != hi16(mine);
                    if (!meet) x = (x & ~mask) | (DIFF ? 0x40u << to : 0);
                    else if (!DIFF) x |= 0x8000u << to;
                }
                return DIFF ? ((x | 0x80808080u) - 0x40404040u) ^ 0x80808080u : x;
            });
        }
    }
}

enum { RUN_SYMMETRIC = 0, RUN_NO_TIE = 1, RUN_TIE = 2 };

// Values of a group of lines for some hands of the traverser, one per thread.
template <int KIND>
FN void runout(const Params& p, u32 block, u32 threads, u32* mem) {
    constexpr u32 L = PFS_RUN_LINES;
    typedef Equity<KIND == RUN_SYMMETRIC> Table;
    const Table table(p);
    const u32 usp = p.up_sp, uso = p.up_so, stride = table.stride;
    const u32 chunks = (usp + threads - 1) / threads, per_board = p.n_groups * chunks;
    const u32 pb = block / per_board, group = block % per_board / chunks;
    const u32 h0 = block % chunks * threads;
    const RunDesc* runs = ptr<RunDesc>(p.runs) + group * L;
    float* const reach = reinterpret_cast<float*>(mem);  // per hand, then per line
    PAR(t) {
        for (u32 i = t; i < stride / 4 * L; i += threads) {
            const u32 l = i % L, o = i / L * 4, slot = runs[l].up_reach;
            f4 x = zero_f4();
            if (slot != PFS_NONE && o < uso)
                x = load_f4(ptr<float>(p.up_reach) + ((u64)slot * p.up_boards + pb) * uso + o);
            for (u32 k = 0; k < 4; k++)
                reach[(o + k) * L + l] = x.v[k] > NO_REACH ? x.v[k] : 0.f;
        }
    }
    SYNC;
    PAR(t) {
        const u32 h = h0 + t;
        if (h < usp) {
            float win[L], lose[L], meet[L];
            UNROLL_ALL
            for (u32 l = 0; l < L; l++) win[l] = lose[l] = meet[l] = 0.f;
            for (u32 o = 0; o < stride; o += Table::LOAD) {
                const u4 cards = load_u4(table.at(p, pb, h, o));
                UNROLL_ALL
                for (u32 i = 0; i < Table::LOAD; i++) {
                    const u32 c = cards.v[i * Table::BITS / 32] >> (i * Table::BITS % 32);
                    const f4 r0 = load_f4(reach + (o + i) * L), r1 = load_f4(reach + (o + i) * L + 4);
                    const float a = KIND == RUN_SYMMETRIC ? (float)(signed char)c : (float)(u8)c;
                    const float b = (float)((c >> 8) & 0x7f), m = (float)((c >> 15) & 1);
                    UNROLL_ALL
                    for (u32 l = 0; l < 4; l++) {
                        win[l] = fma_(a, r0.v[l], win[l]);
                        win[l + 4] = fma_(a, r1.v[l], win[l + 4]);
                        if (KIND == RUN_SYMMETRIC) continue;
                        lose[l] = fma_(b, r0.v[l], lose[l]);
                        lose[l + 4] = fma_(b, r1.v[l], lose[l + 4]);
                        if (KIND != RUN_TIE) continue;
                        meet[l] = fma_(m, r0.v[l], meet[l]);
                        meet[l + 4] = fma_(m, r1.v[l], meet[l + 4]);
                    }
                }
            }
            UNROLL_ALL
            for (u32 l = 0; l < L; l++) {
                const RunDesc run = runs[l];
                if (run.up_cfv == PFS_NONE) continue;
                float v = run.win * win[l];
                if (KIND != RUN_SYMMETRIC) v += run.lose * lose[l];
                if (KIND == RUN_TIE)
                    v += run.tie * ((float)PFS_RIVER_CARDS * meet[l] - win[l] - lose[l]);
                mptr<float>(p.up_cfv)[((u64)run.up_cfv * p.up_boards + pb) * usp + h] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Flop to turn and back.

FN void chance_forward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, uso = p.up_so;
    const LineDesc ln = ptr<LineDesc>(p.lines)[block % p.n_nodes];
    const u32 parent = ptr<BoardDesc>(p.boards)[b].parent;
    const float* up = ptr<float>(p.up_reach) + ((u64)ln.up_reach * p.up_boards + parent) * uso;
    float* out = mptr<float>(p.reach) + ((u64)ln.reach * p.n_boards + b) * so;
    const u16* idx = ptr<u16>(p.gather) + (u64)b * so;
    float* tmp = reinterpret_cast<float*>(mem);
    PAR(t) {
        if (4 * t < uso) store_f4(tmp + 4 * t, load_f4(up + 4 * t));
        if (t == 0) tmp[uso] = 0.f;
    }
    SYNC;
    PAR(t) {
        if (4 * t < so) {
            s4 i = load_s4(idx + 4 * t);
            f4 r;
            for (int k = 0; k < 4; k++) r.v[k] = word(tmp, i.v[k]) * p.chance;
            store_f4(out + 4 * t, r);
        }
    }
}

FN void chance_backward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 pb = block / p.n_nodes, sp = p.sp, usp = p.up_sp;
    const LineDesc ln = ptr<LineDesc>(p.lines)[block % p.n_nodes];
    const u32* slots = ptr<u32>(p.slots) + ln.slots;
    const u32* child = ptr<u32>(p.back_board) + (u64)pb * p.n_cards;
    const u16* back = ptr<u16>(p.back) + (u64)pb * p.n_cards * usp;
    float* out = mptr<float>(p.up_cfv) + ((u64)ln.up_cfv * p.up_boards + pb) * usp;
    float* tmp = reinterpret_cast<float*>(mem);
    LV<f4> s;
    PAR(t) {
        s[t] = zero_f4();
        if (t == 0) tmp[sp] = 0.f;
    }
    for (u32 j = 0; j < p.n_cards; j++) {
        if (child[j] == PFS_NONE) continue;
        PAR(t) {
            if (4 * t < sp) {
                f4 v = zero_f4();
                for (u32 i = 0; i < ln.nslots; i++) {
                    f4 x = load_f4(ptr<float>(p.cfv) +
                                   ((u64)slots[i] * p.n_boards + child[j]) * sp + 4 * t);
                    for (int k = 0; k < 4; k++) v.v[k] += x.v[k];
                }
                store_f4(tmp + 4 * t, v);
            }
        }
        SYNC;
        PAR(t) {
            if (4 * t < usp) {
                s4 i = load_s4(back + j * usp + 4 * t);
                for (int k = 0; k < 4; k++) s[t].v[k] += word(tmp, i.v[k]);
            }
        }
        SYNC;
    }
    PAR(t) {
        if (4 * t < usp) store_f4(out + 4 * t, s[t]);
    }
}

// ---------------------------------------------------------------------------------------------

// The strategies of hands that play the same (`MergedSuits` in `src/game/gpu/locks.rs`) differ by a
// rounding error: gives them all that of the first one. A row of a node per block: the rows begin at
// `strat`, `n_nodes` is the number of actions stored, and `same_own` has the first hand of each one. The rows
// are 16-bit regrets if there is a `rscale`, where their scales begin: those of the two hands can
// differ.
template <class T>
FN void merge_hands(const Params& p, u32 block, u32 threads, u32*) {
    const u32 na = p.n_nodes;
    T* const row = mptr<T>(p.strat) + (u64)block * (na * p.sp);
    const u16* const first = ptr<u16>(p.same_own) + (u64)block * p.sp;
    const float* const scale =
        p.rscale ? ptr<float>(p.rscale) + (u64)block * ((p.sp + PFS_CHUNK - 1) / PFS_CHUNK) : nullptr;
    PAR(t) {
        for (u32 h = t; h < p.sp; h += threads) {
            const u32 from = first[h];
            if (from == h) continue;
            const bool rescale = scale && h / PFS_CHUNK != from / PFS_CHUNK;
            const float ratio =
                rescale ? scale[from / PFS_CHUNK] * (1.f / fmaxf_(scale[h / PFS_CHUNK], 1e-30f)) : 1.f;
            for (u32 a = 0; a < na; a++) {
                T x = row[(from / 2 * na + a) * 2 + from % 2];
                if (rescale) {
                    const float r = -fmaxf_(-fmaxf_((float)(i16)x * ratio, -32767.f), -32767.f);
                    // As in `own_node`, the integer is left in the low bits.
                    x = (T)(bits(r + 12582912.f) & 0xffff);
                }
                row[(h / 2 * na + a) * 2 + h % 2] = x;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

// The names are listed in `KERNELS` of `src/game/gpu/abi.rs`, in this order.
KERNEL(chance_fwd, (chance_forward))
KERNEL(chance_bwd, (chance_backward))
KERNEL(river_sum, (river_parts))
KERNEL(equity, (equity_table<false>))
KERNEL(equity_diff, (equity_table<true>))
KERNEL(runout_symmetric, (runout<RUN_SYMMETRIC>))
KERNEL(runout_no_tie, (runout<RUN_NO_TIE>))
KERNEL(runout_tie, (runout<RUN_TIE>))
KERNEL(fwd_i16, (forward<false, false>))
KERNEL(fwd_f32, (forward<true, false>))
KERNEL(fwd_avg_i16, (forward<false, true>))
KERNEL(fwd_avg_f32, (forward<true, true>))
KERNEL(own_solve_i16, (own<false, M_SOLVE>))
KERNEL(own_solve_f32, (own<true, M_SOLVE>))
KERNEL(own_ev_i16, (own<false, M_EV>))
KERNEL(own_ev_f32, (own<true, M_EV>))
KERNEL(own_best, (own<true, M_BEST>))
KERNEL(river_solve_i16, (river<false, M_SOLVE, false>))
KERNEL(river_solve_f32, (river<true, M_SOLVE, false>))
KERNEL(river_general_i16, (river<false, M_SOLVE, true>))
KERNEL(river_general_f32, (river<true, M_SOLVE, true>))
KERNEL(river_ev_i16, (river<false, M_EV, true>))
KERNEL(river_ev_f32, (river<true, M_EV, true>))
KERNEL(river_best_i16, (river<false, M_BEST, true>))
KERNEL(river_best_f32, (river<true, M_BEST, true>))
KERNEL(own_save_i16, (own<false, M_SAVE>))
KERNEL(own_save_f32, (own<true, M_SAVE>))
KERNEL(river_save_i16, (river<false, M_SAVE, true>))
KERNEL(river_save_f32, (river<true, M_SAVE, true>))
KERNEL(merge_i16, (merge_hands<u16>))
KERNEL(merge_f32, (merge_hands<float>))

#ifndef __CUDACC__
typedef void (*HostKernel)(const Params&, u32, u32, u32*);
static const HostKernel HOST_KERNELS[] = {
    chance_fwd,        chance_bwd,        river_sum,         equity,          equity_diff,
    runout_symmetric,  runout_no_tie,     runout_tie,        fwd_i16,         fwd_f32,
    fwd_avg_i16,       fwd_avg_f32,       own_solve_i16,     own_solve_f32,   own_ev_i16,
    own_ev_f32,        own_best,          river_solve_i16,   river_solve_f32, river_general_i16,
    river_general_f32, river_ev_i16,      river_ev_f32,      river_best_i16,  river_best_f32,
    own_save_i16,      own_save_f32,      river_save_i16,    river_save_f32,  merge_i16,
    merge_f32,
};
extern "C" void pfs_host_block(u32 kernel, const Params* p, u32 block, u32 threads, u32* shared) {
    HOST_KERNELS[kernel](*p, block, threads, shared);
}
extern "C" void pfs_abi_sizes(u32* out) {
    out[0] = sizeof(NodeDesc);
    out[1] = sizeof(ActDesc);
    out[2] = sizeof(LineDesc);
    out[3] = sizeof(BoardDesc);
    out[4] = sizeof(RiverOp);
    out[5] = sizeof(RunDesc);
    out[6] = sizeof(RiverLine);
    out[7] = sizeof(Params);
}
#endif
