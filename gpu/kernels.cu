// Discounted CFR. The host (`src/game/gpu/engine.rs`) launches, per traverser:
//   chance_fwd   flop to turn: reach at the roots of the turn
//   fwd_*        opponent nodes of the flop and turn, one level per launch: reach of the children,
//                and the values of the folds
//   river_*      a whole river tree per block: every node, for some river cards of a turn board
//   river_sum    adds up the blocks that share a turn board
//   own_*        traverser nodes of the flop and turn, one level per launch, deepest first: values
//                and update
//   chance_bwd   turn to flop: values of the chance nodes
// Each thread handles four hands.
//
// Reach sums are 32-bit fixed point: additions are exact modulo 2^32, so the card-removal
// subtractions lose nothing and the result does not depend on the order of the sums.
#include "bsp.h"

enum { M_SOLVE = 0, M_EV = 1, M_BEST = 2 };

// Words that `block_sum` and `block_scan2` share between the warps of a block.
#define SCAN_TMP 32

// Shared memory of a block, in words. `shared_bytes` in `src/game/gpu/abi.rs` must match.
struct Shared {
    u32 *t0, *t1;  // for the scans
    u32* cf;       // folding reach per card, and its total
    u32* ends;     // running sum at the beginning and at the end of each card's list
    u32* x;        // reach at a terminal node, then its prefix sums by strength
    u32* s;        // folding reach, then the prefix sums of the per-card lists
    u32* slots;    // vectors of the river
    u32 stride;
    // `largest`: the longest vector that goes through `x`; `hands`: the length of a slot.
    METHOD Shared(u32* m, u32 so, u32 largest, u32 hands = 0) {
        t0 = m;
        t1 = m + SCAN_TMP;
        cf = m + 2 * SCAN_TMP;
        ends = cf + PFS_CARDS + 1;
        x = m + 2 * SCAN_TMP + 3 * (PFS_CARDS + 1) + 2;
        s = x + largest + 4;
        slots = s + 2 * so + 4;
        stride = hands;
    }
    METHOD float* slot(u32 i, u32 t) const {
        return reinterpret_cast<float*>(slots) + i * stride + 4 * t;
    }
};

FN float fixed_scale(float sum) { return sum > 0.f ? 2147483648.f / sum : 0.f; }
FN u32 to_fixed(float v, float k) { return trunc_u(v * k + 0.5f); }

// A node on one board.
struct Node {
    u64 at;             // first element in the strategy and regret arrays
    u64 scale;          // first scale
    const float* lock;  // null when it is not locked
    float af, aw, al, tie;
    u32 na, flags;
};

struct Act {
    u32 kind, a, b;
};

// `N` is a `NodeDesc` or a `RiverOp`.
template <class N>
FN Node node_at(const Params& p, const N& d, u32 board, u32 stride) {
    Node n;
    n.at = d.store + (u64)board * (d.na * stride);
    n.scale = d.scale + (u64)board * ((stride + PFS_CHUNK - 1) / PFS_CHUNK);
    n.lock = nullptr;
    if (d.lock >= 0) {
        const u64 row = ptr<u64>(p.lock_index)[(u64)d.lock * p.n_boards + board];
        if (row != ~0ull) n.lock = ptr<float>(p.lock_data) + row;
    }
    n.af = d.af;
    n.aw = d.aw;
    n.al = d.al;
    n.tie = d.at;
    n.na = d.na;
    n.flags = d.flags;
    return n;
}

// Four stored values as they are in memory: registers limit how many blocks run at once.
template <bool F32>
struct Packed;
template <>
struct Packed<true> {
    f4 q;
    METHOD static Packed load(u64 base, u64 at) { return {load_f4(ptr<float>(base) + at)}; }
    METHOD float regret(int k) const { return q.v[k]; }
    METHOD float sum(int k) const { return q.v[k]; }
};
template <>
struct Packed<false> {
    w2 q;
    METHOD static Packed load(u64 base, u64 at) { return {load_w2(ptr<u16>(base) + at)}; }
    METHOD float regret(int k) const { return (float)(i16)(q.v[k >> 1] >> (16 * (k & 1))); }
    METHOD float sum(int k) const { return (float)(u16)(q.v[k >> 1] >> (16 * (k & 1))); }
};

// Weight of an action from its regret or strategy sum. The floor is lost next to any other weight,
// and makes the strategy uniform when they are all zero.
FN float weight(float x) { return fmaxf_(x, 1e-20f); }

// Regrets or strategy sums of a node's actions for a thread's hands. They stay in registers when
// the number of actions is known, and are read again otherwise.
template <bool F32, u32 N>
struct Row {
    u64 base, at;
    u32 stride;
    Packed<F32> held[N ? N : 1];
    METHOD Row(u64 base, u64 at, u32 stride) : base(base), at(at), stride(stride) {
        UNROLL(N)
        for (u32 a = 0; a != N; a++) held[a] = Packed<F32>::load(base, at + a * stride);
    }
    METHOD Packed<F32> operator[](u32 a) const {
        return N ? held[N ? a : 0] : Packed<F32>::load(base, at + a * stride);
    }
};

// Table rows of a thread's hands on one board. All but `cards` are for the river.
struct Hands {
    u4 cards, lohi, pa, pb;
    s4 la, lb;  // entries of the opponent's per-card lists
    u32 start;  // where the lists of cards `t` and `t + 32` begin
};

// Threads that have hands of the opponent and of the traverser on a board.
struct Used {
    u32 so, sp;
};

FN void load_hands(const Params& p, u32 tab, bool river, Used n, LV<Hands>& hands, u32 threads) {
    const u32 sp = p.sp, so = p.so;
    PAR(t) {
        Hands& h = hands[t];
        if (t < n.sp) h.cards = load_u4(ptr<u32>(p.cards_own) + (u64)tab * sp + 4 * t);
        if (river) {
            if (t < n.sp) {
                h.lohi = load_u4(ptr<u32>(p.lohi_own) + (u64)tab * sp + 4 * t);
                const u32* pos = ptr<u32>(p.pos_own) + (u64)tab * 2 * sp + 4 * t;
                h.pa = load_u4(pos);
                h.pb = load_u4(pos + sp);
            }
            if (t < n.so) {
                const u16* list = ptr<u16>(p.list_opp) + (u64)tab * 2 * so + 8 * t;
                h.la = load_s4(list);
                h.lb = load_s4(list + 4);
            }
            const u16* start = ptr<u16>(p.start_opp) + (u64)tab * (PFS_CARDS + 1);
            h.start = 0;
            if (t < 32) h.start = start[t];
            if (t + 32 < PFS_CARDS + 1 && t < 32) h.start |= (u32)start[t + 32] << 16;
        }
    }
}

// Writes the fixed-point reach `x` of a thread's hands to `to`, and prepares its scan.
FN u32 running(u32* to, const u4& x, u4& pl) {
    u32 run = 0;
    for (int k = 0; k < 4; k++) { pl.v[k] = run; run += x.v[k]; }
    store_u4(to, x);
    return run;
}

// Prefix sums of `sh.x` by strength (in its place) and by card. `x` must be written and
// synchronised; `pl` and `psum` are the running sums and the total of each thread's four.
FN void showdown_scan(const Params& p, const Shared& sh, Used n, LV<Hands>& hands, LV<u4>& pl,
                      LV<u32>& psum, LV<u32>& ptot, u32 threads) {
    const u32 so = p.so;
    LV<u4> s0, s1;
    LV<u32> ssum, poff, soff, stot;
    PAR(t) {
        u32 run = 0;
        if (t < n.so) {
            const Hands& h = hands[t];
            for (int k = 0; k < 4; k++) { s0[t].v[k] = run; run += sh.x[h.la.v[k]]; }
            for (int k = 0; k < 4; k++) { s1[t].v[k] = run; run += sh.x[h.lb.v[k]]; }
        }
        ssum[t] = run;
    }
    block_scan2(psum, poff, ptot, sh.t0, ssum, soff, stot, sh.t1, threads);
    PAR(t) {
        if (t < n.so) {
            u4 a = pl[t], b = s0[t], c = s1[t];
            for (int k = 0; k < 4; k++) {
                a.v[k] += poff[t];
                b.v[k] += soff[t];
                c.v[k] += soff[t];
            }
            store_u4(sh.x + 4 * t, a);
            store_u4(sh.s + 8 * t, b);
            store_u4(sh.s + 8 * t + 4, c);
        }
        if (t == 0) {
            sh.x[so] = sh.x[so + 1] = sh.x[4 * n.so] = ptot[t];
            sh.s[8 * n.so] = stot[t];
        }
    }
    SYNC;
    PAR(t) {
        if (t < 32) {
            // The list of a card ends where the next one begins.
            const u32 a = sh.s[hands[t].start & 0xffff];
            sh.ends[2 * t] = a;
            if (t) sh.ends[2 * t - 1] = a;
            if (t + 32 < PFS_CARDS + 1) {
                const u32 b = sh.s[hands[t].start >> 16];
                if (t + 32 < PFS_CARDS) sh.ends[2 * t + 64] = b;
                sh.ends[2 * t + 63] = b;
            }
        }
    }
    SYNC;
}

// Showdown value of hand `k`, and its fold value from the same reach when `fold`.
FN void showdown_value(const Shared& sh, const Hands& h, int k, u32 total, float ik,
                       const Node& nd, bool fold, float& sd, float& fd) {
    const u32 c = h.cards.v[k], a = h.pa.v[k], b = h.pb.v[k];
    const w2 e1 = load_w2(sh.ends + 2 * ((c >> 16) & 0xff)), e2 = load_w2(sh.ends + 2 * (c >> 24));
    const u32 before = e1.v[0] + e2.v[0], after = e1.v[1] + e2.v[1];
    const u32 win = sh.x[h.lohi.v[k] & 0xffff] + before - sh.s[a & 0xffff] - sh.s[b & 0xffff];
    const u32 lose = total - sh.x[h.lohi.v[k] >> 16] - after + sh.s[a >> 16] + sh.s[b >> 16];
    sd = ik * fma_(nd.aw, to_f(win), nd.al * to_f(lose));
    fd = 0.f;
    if (fold || nd.tie != 0.f) {
        const u32 same = c & 0xffff;
        const u32 all = total + before - after + (sh.x[same + 1] - sh.x[same]);
        if (nd.tie != 0.f) sd = fma_(nd.tie * ik, to_f(all - win - lose), sd);
        if (fold) fd = nd.af * ik * to_f(all);
    }
}

FN float fold_value(const u32* reach, const u32* per_card, u32 total, u32 c, float payoff) {
    const u32 same = c & 0xffff, c1 = (c >> 16) & 0xff, c2 = c >> 24;
    return payoff * to_f(total - per_card[c1] - per_card[c2] + reach[same]);
}

FN void clear_cards(const Shared& sh, u32 threads) {
    PAR(t) {
        for (u32 c = t; c < PFS_CARDS + 1; c += threads) sh.cf[c] = 0;
    }
}

FN void add_cards(const Params& p, const Shared& sh, u32 tab, u32 t, const u4& x) {
    u4 c = load_u4(ptr<u32>(p.cards_opp) + (u64)tab * p.so + 4 * t);
    for (int k = 0; k < 4; k++) {
        shared_add(sh.cf + ((c.v[k] >> 16) & 0xff), x.v[k]);
        shared_add(sh.cf + (c.v[k] >> 24), x.v[k]);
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

// A node where the opponent acts, reached with `r`. Hands the reach of each action that goes on to
// `child(t, act, reach)` and gives the values of the others in `v`.
template <bool F32, bool AVG, bool RIVER, bool GENERAL, class Acts, class Child>
FN void opponent_node(const Params& p, const Node& nd, u32 tab, const u32 (&hands_of)[2], Used n,
                      Acts acts, const Shared& sh, LV<Hands>& hands, LV<f4>& r, LV<f4>& v,
                      Child child, u32 threads) {
    const u32 so = p.so;
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;

    LV<float> part, sum;
    LV<u4> pl;
    LV<u32> psum, ptot, fsum;
    if (has_fold) clear_cards(sh, threads);
    if (has_sd || has_fold) {
        PAR(t) part[t] = t < n.so ? sum4(r[t]) : 0.f;
        block_sum(part, sum, reinterpret_cast<float*>(sh.t0), threads);
    }

    PAR(t) {
        psum[t] = fsum[t] = 0;
        if (t < n.so) {
            with_actions(nd.na, [&](auto fixed) {
                constexpr u32 N = decltype(fixed)::value;
                const u32 na = N ? N : nd.na;
                const Row<F32, N> row(AVG ? p.strat : p.regret, nd.at + 4 * t, so);
                f4 den = zero_f4(), each;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Packed<F32> x = row[a];
                    for (int k = 0; k < 4; k++)
                        den.v[k] += weight(AVG ? x.sum(k) : x.regret(k));
                }
                for (int k = 0; k < 4; k++) each.v[k] = r[t].v[k] * (1.f / den.v[k]);
                const float kf = (has_sd || has_fold) ? fixed_scale(sum[t]) : 0.f;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Packed<F32> x = row[a];
                    f4 q;
                    for (int k = 0; k < 4; k++)
                        q.v[k] = weight(AVG ? x.sum(k) : x.regret(k)) * each.v[k];
                    if (GENERAL && nd.lock) {
                        f4 l = load_f4(nd.lock + a * so + 4 * t);
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) q.v[k] = l.v[k] * r[t].v[k];
                    }
                    const Act act = acts(a);
                    if (act.kind == ACT_CHILD) {
                        child(t, act, q);
                        continue;
                    }
                    u4 f;
                    for (int k = 0; k < 4; k++) f.v[k] = to_fixed(q.v[k], kf);
                    if (act.kind == ACT_FOLD) {
                        store_u4(sh.s + 4 * t, f);
                        add_cards(p, sh, tab, t, f);
                        fsum[t] = f.v[0] + f.v[1] + f.v[2] + f.v[3];
                    } else {
                        psum[t] = running(sh.x + 4 * t, f, pl[t]);
                    }
                }
            });
        }
    }
    if (!has_sd && !has_fold) return;
    PAR(t) {
        if (has_fold && t == 0) sh.s[so] = 0;
    }
    if (has_fold) block_add(fsum, sh.cf + PFS_CARDS, threads);
    SYNC;
    const u32 own = hands_of[p.player];
    PAR(t) {
        v[t] = zero_f4();
        if (has_fold && t < n.sp) {
            const float ik = sum[t] * (1.f / 2147483648.f);
            const u32 total = sh.cf[PFS_CARDS];
            for (int k = 0; k < 4; k++)
                if (4 * t + k < own)
                    v[t].v[k] = fold_value(sh.s, sh.cf, total, hands[t].cards.v[k], nd.af * ik);
        }
    }
    if (has_sd) {
        // It synchronises before it writes to `sh.s`.
        showdown_scan(p, sh, n, hands, pl, psum, ptot, threads);
        PAR(t) {
            if (t < n.sp) {
                const float ik = sum[t] * (1.f / 2147483648.f);
                for (int k = 0; k < 4; k++) {
                    float sd = 0.f, fd;
                    if (4 * t + k < own)
                        showdown_value(sh, hands[t], k, ptot[t], ik, nd, false, sd, fd);
                    v[t].v[k] += sd;
                }
            }
        }
    }
    SYNC;
}

// Values of the traverser's fold and showdown at a node that the opponent reaches with `r`.
template <bool RIVER>
FN void own_terminals(const Params& p, const Node& nd, u32 tab, const u32 (&hands_of)[2], Used n,
                      const Shared& sh, LV<Hands>& hands, LV<f4>& r, LV<f4>& sdv, LV<f4>& fdv,
                      u32 threads) {
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    LV<float> part, sum;
    LV<u4> pl;
    LV<u32> psum, ptot;
    if (!has_sd) clear_cards(sh, threads);
    PAR(t) part[t] = t < n.so ? sum4(r[t]) : 0.f;
    block_sum(part, sum, reinterpret_cast<float*>(sh.t0), threads);
    PAR(t) {
        psum[t] = 0;
        if (t < n.so) {
            const float kf = fixed_scale(sum[t]);
            u4 x;
            for (int k = 0; k < 4; k++) x.v[k] = to_fixed(r[t].v[k], kf);
            psum[t] = running(sh.x + 4 * t, x, pl[t]);
            if (!has_sd) add_cards(p, sh, tab, t, x);
        }
        if (t == 0) sh.x[p.so] = 0;
    }
    if (!has_sd) block_add(psum, sh.cf + PFS_CARDS, threads);
    SYNC;
    if (has_sd) showdown_scan(p, sh, n, hands, pl, psum, ptot, threads);
    const u32 own = hands_of[p.player];
    PAR(t) {
        if (t < n.sp) {
            const float ik = sum[t] * (1.f / 2147483648.f);
            const Hands& h = hands[t];
            const u32 ftot = has_sd ? 0 : sh.cf[PFS_CARDS];
            for (int k = 0; k < 4; k++) {
                float sd = 0.f, fd = 0.f;
                if (4 * t + k < own) {
                    if (has_sd)
                        showdown_value(sh, h, k, ptot[t], ik, nd, has_fold, sd, fd);
                    else
                        fd = fold_value(sh.x, sh.cf, ftot, h.cards.v[k], nd.af * ik);
                }
                sdv[t].v[k] = sd;
                fdv[t].v[k] = fd;
            }
        }
    }
    SYNC;
}

// Values of a node whose actions the traverser picks best, but for the locked hands.
template <class Acts, class Value>
FN void best_node(const Params& p, const Node& nd, Acts acts, Value value, u32 used, LV<f4>& v,
                  u32 threads) {
    PAR(t) {
        if (t < used) {
            f4 best = value(t, acts(0));
            if (nd.lock) {
                f4 l = load_f4(nd.lock + 4 * t);
                for (int k = 0; k < 4; k++)
                    if (l.v[k] >= 0.f) best.v[k] *= l.v[k];
            }
            for (u32 a = 1; a < nd.na; a++) {
                f4 c = value(t, acts(a)), l;
                if (nd.lock) l = load_f4(nd.lock + a * p.sp + 4 * t);
                for (int k = 0; k < 4; k++)
                    best.v[k] = nd.lock && l.v[k] >= 0.f ? best.v[k] + c.v[k] * l.v[k]
                                                         : fmaxf_(best.v[k], c.v[k]);
            }
            v[t] = best;
        }
    }
}

// Packs the 16-bit integers that four floats hold in their low bits.
FN w2 low_halves(const f4& a) {
    w2 r;
    r.v[0] = (bits(a.v[0]) & 0xffff) | (bits(a.v[1]) << 16);
    r.v[1] = (bits(a.v[2]) & 0xffff) | (bits(a.v[3]) << 16);
    return r;
}

// A node where the traverser acts: its values from those of its actions, `value(t, act)`, and the
// update of its regrets and strategy.
//
// `GENERAL` is for locked nodes and for the iterations that erase the positive regrets. A pure
// strategy must then leave a regret of exactly 0, or the sign of a rounding error would choose the
// next strategy.
template <bool F32, int MODE, bool GENERAL, u32 N, class Acts, class Value>
FN void own_node(const Params& p, const Node& nd, Acts acts, Value value, u32 used, LV<f4>& v,
                 u32 threads) {
    const u32 na = N ? N : nd.na, sp = p.sp;
    struct Next { f4 a[N ? N : 1]; };  // regrets before subtracting the value of the node
    LV<Next> next;
    LV<float> rmax, da, db;

    // Regret of an action for hand `k`, from its stored regret `x` and its value `y`.
    auto regret = [&](u32 t, float x, float y) { return fma_(x, x > 0.f ? da[t] : db[t], y); };

    PAR(t) {
        rmax[t] = 0.f;
        if (t < used) {
            const Row<F32, N> row(MODE == M_SOLVE ? p.regret : p.strat, nd.at + 4 * t, sp);
            if (MODE == M_SOLVE) {
                const float unit =
                    F32 ? 1.f : ptr<float>(p.rscale)[nd.scale + t / 32] * (1.f / 32767.f);
                da[t] = p.alpha * unit;
                db[t] = p.beta * unit;
            }
            f4 den = zero_f4(), inv, sum = zero_f4();
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                const Packed<F32> x = row[a];
                for (int k = 0; k < 4; k++)
                    den.v[k] += weight(MODE == M_SOLVE ? x.regret(k) : x.sum(k));
            }
            for (int k = 0; k < 4; k++) inv.v[k] = 1.f / den.v[k];
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                const Packed<F32> x = row[a];
                const f4 y = value(t, acts(a));
                f4 q, l;
                const bool locked = GENERAL && nd.lock;
                if (locked) l = load_f4(nd.lock + a * sp + 4 * t);
                for (int k = 0; k < 4; k++) {
                    const float w = weight(MODE == M_SOLVE ? x.regret(k) : x.sum(k));
                    q.v[k] = w * inv.v[k];
                    if (GENERAL && w == den.v[k]) q.v[k] = 1.f;
                    if (locked && l.v[k] >= 0.f) q.v[k] = l.v[k];
                    sum.v[k] = fma_(q.v[k], y.v[k], sum.v[k]);
                }
                if (MODE != M_SOLVE) continue;
                if (N)
                    for (int k = 0; k < 4; k++)
                        next[t].a[N ? a : 0].v[k] = regret(t, x.regret(k), y.v[k]);
                const u64 at = nd.at + a * sp + 4 * t;
                const Packed<F32> o = Packed<F32>::load(p.strat, at);
                f4 s;
                for (int k = 0; k < 4; k++) {
                    s.v[k] = fma_(o.sum(k), p.keep, q.v[k] * p.gain);
                    if (!F32 && locked && l.v[k] >= 0.f) s.v[k] = 0.f;
                    // Adding 2^23 rounds to an integer and leaves it in the low bits.
                    if (!F32) s.v[k] += 8388608.f;
                }
                if (F32) store_f4(mptr<float>(p.strat) + at, s);
                else store_w2(mptr<u16>(p.strat) + at, low_halves(s));
            }
            v[t] = sum;
            if (MODE == M_SOLVE && !F32) {
                float m = 0.f;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    f4 r, l;
                    if (N) {
                        r = next[t].a[N ? a : 0];
                    } else {
                        const Packed<F32> x = row[a];
                        const f4 y = value(t, acts(a));
                        for (int k = 0; k < 4; k++) r.v[k] = regret(t, x.regret(k), y.v[k]);
                    }
                    if (GENERAL && nd.lock) {
                        l = load_f4(nd.lock + a * sp + 4 * t);
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) r.v[k] = sum.v[k];
                    }
                    for (int k = 0; k < 4; k++) m = fmaxf_(m, fabsf_(r.v[k] - sum.v[k]));
                }
                rmax[t] = m;
            }
        }
    }
    if (MODE != M_SOLVE) return;

    if (!F32) warp_max(rmax, threads);
    PAR(t) {
        if (t < used) {
            const float unit = rmax[t] > 0.f ? 32767.f / rmax[t] : 0.f;
            if (!F32 && t % 32 == 0) mptr<float>(p.rscale)[nd.scale + t / 32] = rmax[t];
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                const u64 at = nd.at + a * sp + 4 * t;
                f4 r;
                if (N) {
                    r = next[t].a[N ? a : 0];
                } else {
                    const Packed<F32> x = Packed<F32>::load(p.regret, at);
                    const f4 y = value(t, acts(a));
                    for (int k = 0; k < 4; k++) r.v[k] = regret(t, x.regret(k), y.v[k]);
                }
                for (int k = 0; k < 4; k++) r.v[k] -= v[t].v[k];
                if (F32) {
                    store_f4(mptr<float>(p.regret) + at, r);
                    continue;
                }
                if (GENERAL && nd.lock) {
                    const f4 l = load_f4(nd.lock + a * sp + 4 * t);
                    for (int k = 0; k < 4; k++)
                        if (l.v[k] >= 0.f) r.v[k] = 0.f;
                }
                for (int k = 0; k < 4; k++) r.v[k] = fma_(r.v[k], unit, 12582912.f);
                store_w2(mptr<u16>(p.regret) + at, low_halves(r));
            }
        }
    }
}

template <bool F32, int MODE, bool GENERAL, class Acts, class Value>
FN void traverser_node(const Params& p, const Node& nd, Acts acts, Value value, u32 used,
                       LV<f4>& v, u32 threads) {
    if (MODE == M_BEST || nd.na == 1) {
        best_node(p, nd, acts, value, used, v, threads);
        return;
    }
    with_actions(nd.na, [&](auto fixed) {
        own_node<F32, MODE, GENERAL, decltype(fixed)::value>(p, nd, acts, value, used, v, threads);
    });
}

// ---------------------------------------------------------------------------------------------
// Flop and turn: one node and board per block.

template <bool F32, bool AVG>
FN void forward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc d = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const BoardDesc bd = ptr<BoardDesc>(p.boards)[b];
    const float* rin = ptr<float>(p.reach) + ((u64)d.reach * p.n_boards + b) * so;
    const Used n = {so / 4, sp / 4};
    Shared sh(mem, so, so);
    LV<Hands> hands;
    LV<f4> r, v;
    load_hands(p, bd.tab, false, n, hands, threads);
    PAR(t) {
        if (t < n.so) r[t] = load_f4(rin + 4 * t);
    }
    auto acts = [&](u32 a) {
        const ActDesc x = ptr<ActDesc>(p.acts)[d.act + a];
        return Act{x.kind, x.a, x.b};
    };
    auto child = [&](u32 t, const Act& act, const f4& q) {
        store_f4(mptr<float>(p.reach) + ((u64)act.a * p.n_boards + b) * so + 4 * t, q);
    };
    opponent_node<F32, AVG, false, true>(p, node_at(p, d, b, so), bd.tab, bd.n, n, acts, sh, hands,
                                         r, v, child, threads);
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
    const BoardDesc bd = ptr<BoardDesc>(p.boards)[b];
    const Node nd = node_at(p, d, b, sp);
    const Used n = {so / 4, sp / 4};
    Shared sh(mem, so, so);
    LV<Hands> hands;
    LV<f4> r, sdv, fdv, v;
    if (d.flags & NODE_FOLD) {
        const float* rin = ptr<float>(p.reach) + ((u64)d.reach * p.n_boards + b) * so;
        load_hands(p, bd.tab, false, n, hands, threads);
        PAR(t) {
            if (t < n.so) r[t] = load_f4(rin + 4 * t);
        }
        own_terminals<false>(p, nd, bd.tab, bd.n, n, sh, hands, r, sdv, fdv, threads);
    }
    auto acts = [&](u32 a) {
        const ActDesc x = ptr<ActDesc>(p.acts)[d.act + a];
        return Act{x.kind, x.a, x.b};
    };
    auto value = [&](u32 t, const Act& act) {
        if (act.kind != ACT_CHILD) return fdv[t];
        f4 x = zero_f4();
        for (u32 i = 0; i < act.b; i++) {
            const u32 slot = ptr<u32>(p.slots)[act.a + i];
            f4 y = load_f4(ptr<float>(p.cfv) + ((u64)slot * p.n_boards + b) * sp + 4 * t);
            for (int k = 0; k < 4; k++) x.v[k] += y.v[k];
        }
        return x;
    };
    traverser_node<F32, MODE, true>(p, nd, acts, value, n.sp, v, threads);
    float* out = mptr<float>(p.cfv) + ((u64)d.cfv * p.n_boards + b) * sp;
    PAR(t) {
        if (t < n.sp) store_f4(out + 4 * t, v[t]);
    }
}

// ---------------------------------------------------------------------------------------------
// River: one block walks the trees of a group of lines, for a part of the river cards of a turn
// board. Its reach and value vectors live in shared memory, so the only traffic with the video
// memory is the regrets, the strategies and the tables.

template <bool F32, int MODE, bool GENERAL>
FN void river_line(const Params& p, const LineDesc& ln, u32 board, const BoardDesc& bd, Used n,
                   const Shared& sh, LV<Hands>& hands, u32 threads) {
    LV<f4> r, v, sdv, fdv;
    for (u32 i = 0; i < ln.nops; i++) {
        const RiverOp op = ptr<RiverOp>(p.nodes)[ln.op0 + i];
        const bool own = op.flags & NODE_OWN;
        const Node nd = node_at(p, op, board, own ? p.sp : p.so);
        auto acts = [&](u32 a) {
            const u32 x = op.acts[a];
            return Act{x >> 6, x & 63, 0};
        };
        if (!own || (op.flags & (NODE_FOLD | NODE_SHOWDOWN))) {
            PAR(t) {
                if (t < n.so) r[t] = load_f4(sh.slot(op.reach, t));
            }
        }
        if (own) {
            if (op.flags & (NODE_FOLD | NODE_SHOWDOWN))
                own_terminals<true>(p, nd, bd.tab, bd.n, n, sh, hands, r, sdv, fdv, threads);
            auto value = [&](u32 t, const Act& act) {
                return act.kind == ACT_CHILD  ? load_f4(sh.slot(act.a, t))
                       : act.kind == ACT_FOLD ? fdv[t]
                                              : sdv[t];
            };
            traverser_node<F32, MODE, GENERAL>(p, nd, acts, value, n.sp, v, threads);
        } else {
            auto child = [&](u32 t, const Act& act, const f4& q) {
                store_f4(sh.slot(act.a, t), q);
            };
            opponent_node<F32, MODE != M_SOLVE, true, GENERAL>(p, nd, bd.tab, bd.n, n, acts, sh,
                                                               hands, r, v, child, threads);
        }
        if (op.cfv == PFS_NO_SLOT) continue;
        PAR(t) {
            if (t < n.sp) {
                float* out = sh.slot(op.cfv, t);
                f4 x = v[t];
                if (op.flags & NODE_ADD) {
                    const f4 y = load_f4(out);
                    for (int k = 0; k < 4; k++) x.v[k] += y.v[k];
                }
                store_f4(out, x);
            }
        }
    }
}

template <bool F32, int MODE, bool GENERAL>
FN void river(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 per_board = p.n_groups * p.n_parts, pb = block / per_board;
    const u32 group = block % per_board / p.n_parts, piece = block % p.n_parts;
    const u32 l0 = ptr<u32>(p.groups)[group], l1 = ptr<u32>(p.groups)[group + 1];
    const u32 so = p.so, sp = p.sp, uso = p.up_so, usp = p.up_sp;
    const u32 first = ptr<u32>(p.first_child)[pb], n_boards = ptr<u32>(p.first_child)[pb + 1] - first;
    const u32 from = first + piece * n_boards / p.n_parts;
    const u32 to = first + (piece + 1) * n_boards / p.n_parts;
    const u32* cards = ptr<u32>(p.back_board) + (u64)pb * p.n_cards;
    const u32 longest = so > sp ? so : sp;
    Shared sh(mem, so, longest > uso ? longest : uso, longest);
    float* const xf = reinterpret_cast<float*>(sh.x);
    LV<Hands> hands;
    // Values of a line. With one part the sum is final; otherwise `river_sum` adds the parts.
    auto output = [&](u32 l) {
        if (p.n_parts == 1) {
            const u32 slot = ptr<LineDesc>(p.lines)[l].up_cfv;
            return mptr<float>(p.up_cfv) + ((u64)slot * p.up_boards + pb) * usp;
        }
        return mptr<float>(p.cfv) + (((u64)pb * p.n_nodes + l) * p.n_parts + piece) * usp;
    };
    if (from == to) {
        // Isomorphic cards can leave fewer boards than parts.
        PAR(t) {
            for (u32 l = l0; l < l1 && 4 * t < usp; l++) store_f4(output(l) + 4 * t, zero_f4());
        }
        return;
    }

    u32 card = 0;
    for (u32 board = from; board < to; board++) {
        while (cards[card] != board) card++;
        const BoardDesc bd = ptr<BoardDesc>(p.boards)[board];
        const Used n = {(bd.n[p.player ^ 1] + 3) / 4, (bd.n[p.player] + 3) / 4};
        load_hands(p, bd.tab, true, n, hands, threads);
        for (u32 l = l0; l < l1; l++) {
            const LineDesc ln = ptr<LineDesc>(p.lines)[l];
            const float* up = ptr<float>(p.up_reach) + ((u64)ln.up_reach * p.up_boards + pb) * uso;
            PAR(t) {
                if (4 * t < uso) store_f4(xf + 4 * t, load_f4(up + 4 * t));
                if (t == 0) xf[uso] = 0.f;
            }
            SYNC;
            PAR(t) {
                if (t < n.so) {
                    const s4 i = load_s4(ptr<u16>(p.gather) + (u64)board * so + 4 * t);
                    f4 r;
                    for (int k = 0; k < 4; k++) r.v[k] = xf[i.v[k]] * p.chance;
                    store_f4(sh.slot(ln.reach, t), r);
                }
            }
            SYNC;
            river_line<F32, MODE, GENERAL>(p, ln, board, bd, n, sh, hands, threads);

            float* const out = output(l);
            PAR(t) {
                if (t < n.sp) store_f4(xf + 4 * t, load_f4(sh.slot(ln.slots, t)));
                if (t == 0) xf[sp] = 0.f;
            }
            SYNC;
            // Isomorphic cards share the board, each with its own order of the hands.
            for (u32 j = card; j < p.n_cards; j++) {
                if (cards[j] == PFS_NONE) continue;
                if (cards[j] != board) break;
                PAR(t) {
                    if (4 * t < usp) {
                        const u16* back = ptr<u16>(p.back) + ((u64)pb * p.n_cards + j) * usp;
                        const s4 i = load_s4(back + 4 * t);
                        f4 sum = zero_f4();
                        if (board > from || j > card) sum = load_f4(out + 4 * t);
                        for (int k = 0; k < 4; k++) sum.v[k] += xf[i.v[k]];
                        store_f4(out + 4 * t, sum);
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
            for (int k = 0; k < 4; k++) r.v[k] = tmp[i.v[k]] * p.chance;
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
                for (int k = 0; k < 4; k++) s[t].v[k] += tmp[i.v[k]];
            }
        }
        SYNC;
    }
    PAR(t) {
        if (4 * t < usp) store_f4(out + 4 * t, s[t]);
    }
}

// ---------------------------------------------------------------------------------------------

// The names are listed in `KERNELS` of `src/game/gpu/abi.rs`, in this order.
KERNEL(chance_fwd, (chance_forward))
KERNEL(chance_bwd, (chance_backward))
KERNEL(river_sum, (river_parts))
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

#ifndef __CUDACC__
typedef void (*HostKernel)(const Params&, u32, u32, u32*);
static const HostKernel HOST_KERNELS[] = {
    chance_fwd,        chance_bwd,        river_sum,     fwd_i16,       fwd_f32,
    fwd_avg_i16,       fwd_avg_f32,       own_solve_i16, own_solve_f32, own_ev_i16,
    own_ev_f32,        own_best,          river_solve_i16, river_solve_f32,
    river_general_i16, river_general_f32, river_ev_i16,  river_ev_f32,
    river_best_i16,    river_best_f32,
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
    out[5] = sizeof(Params);
}
#endif
