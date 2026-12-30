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
// Each thread handles four hands. The values of a node are stored by thread, then by action and
// then by hand, so a thread finds its own next to each other.
//
// Reach sums are 32-bit fixed point: additions are exact modulo 2^32, so the card-removal
// subtractions lose nothing and the result does not depend on the order of the sums.
#include "bsp.h"

enum { M_SOLVE = 0, M_EV = 1, M_BEST = 2 };

// Shared memory of a block, in words. `SharedLayout` in `src/game/gpu/abi.rs` must match.
#define SHARED_FIXED (32 + 4 * PFS_CARDS)
struct Shared {
    u32* tmp;   // for the scans
    u32* cf;    // folding reach per card (the first word of each pair)
    u32* ends;  // running sums at the beginning and at the end of each card's list
    u32* x;     // reach at a terminal node, then its prefix sums by strength
    u32* s;     // folding reach, then the prefix sums of the per-card lists
    float* slots;  // vectors of the river
    u32 slot_size;
    METHOD Shared(const Params& p, u32* m)
        : tmp(m), cf(m + 32), ends(m + 32 + 2 * PFS_CARDS), x(m + SHARED_FIXED), s(m + p.sh_s),
          slots(reinterpret_cast<float*>(m + p.sh_slots)), slot_size(p.sh_slot) {}
    METHOD float* slot(u32 i, u32 t) const { return slots + i * slot_size + 4 * t; }
};

FN u32 lo16(u32 x) { return x & 0xffff; }
FN u32 hi16(u32 x) { return x >> 16; }

// Units of the fixed-point reach: the sum of the vector becomes 2^31.
FN float fixed_scale(float sum) { return 2147483648.f * (1.f / fmaxf_(sum, 1e-28f)); }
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

FN Node node_at(const Params& p, const NodeDesc& d, u32 board, u32 stride, bool f32) {
    Node n;
    const u64 at = (d.store + (u64)board * (d.na * stride)) * (f32 ? 4 : 2);
    n.regret = p.regret + at;
    n.strat = p.strat + at;
    n.scale = p.rscale + 4 * (d.scale + (u64)board * ((stride + PFS_CHUNK - 1) / PFS_CHUNK));
    n.lock = lock_row(p, d.lock, board);
    set_payoffs(n, d);
    return n;
}

struct Act {
    u32 kind, a, b;
};

// Four stored values as they are in memory: registers limit how many blocks run at once.
template <bool F32>
struct Packed;
template <>
struct Packed<true> {
    f4 q;
    METHOD float regret(int k) const { return q.v[k]; }
    METHOD float sum(int k) const { return q.v[k]; }
};
template <>
struct Packed<false> {
    w2 q;
    METHOD float regret(int k) const { return (float)(i16)(q.v[k >> 1] >> (16 * (k & 1))); }
    METHOD float sum(int k) const { return (float)(u16)(q.v[k >> 1] >> (16 * (k & 1))); }
};
FN Packed<true> load_packed(const Packed<true>* p) {
    return {load_f4(reinterpret_cast<const float*>(p))};
}
FN Packed<false> load_packed(const Packed<false>* p) { return {load_w2(p)}; }
FN void store_packed(Packed<true>* p, const Packed<true>& x) {
    store_f4(reinterpret_cast<float*>(p), x.q);
}
FN void store_packed(Packed<false>* p, const Packed<false>& x) { store_w2(p, x.q); }

// Actions whose values a thread keeps in registers. Nodes with more read them again.
#define HELD 4

// Regrets or strategy sums of a node for a thread's hands.
template <bool F32>
struct Row {
    const Packed<F32>* at;
    Packed<F32> held[HELD];
    METHOD void load(u64 base, u32 t, u32 na) {
        at = ptr<Packed<F32>>(base) + t * na;
        if (na > HELD) return;
        if (!F32 && na != 3) {
            // two actions at once
            load_two(0);
            if (na > 2) load_two(2);
            return;
        }
        held[0] = load_packed(at);
        held[1] = load_packed(at + 1);
        if (na > 2) held[2] = load_packed(at + 2);
        if (na > 3) held[3] = load_packed(at + 3);
    }
    METHOD void load_two(u32 a) {
        const u4 x = load_u4(reinterpret_cast<const u32*>(at + a));
        u32* const to = reinterpret_cast<u32*>(held + a);
        for (int i = 0; i < 4; i++) to[i] = x.v[i];
    }
    template <u32 N>
    METHOD Packed<F32> get(u32 a) const {
        return N ? held[N ? a : 0] : load_packed(at + a);
    }
};

// Weight of an action from its regret or strategy sum. The floor is lost next to any other weight,
// and makes the strategy uniform when they are all zero.
FN float weight(float x) { return fmaxf_(x, 1e-20f); }

// Table rows of a thread's hands on one board. All but `cards` are for the river.
struct Hands {
    u4 cards, lohi, pa, pb;
    s4 same;
    w2 la, lb;  // entries of the opponent's per-card lists
    u32 start;  // list of card `t`
};

// Threads that have hands of the opponent and of the traverser on a board.
struct Used {
    u32 so, sp;
};

FN void load_hands(const Params& p, u32 tab, bool river, Used n, LV<Hands>& hands, u32 threads) {
    const u32 sp = p.sp, so = p.so;
    PAR(t) {
        Hands& h = hands[t];
        if (t < n.sp) {
            h.cards = load_u4(ptr<u32>(p.cards_own) + (u64)tab * sp + 4 * t);
            h.same = load_s4(ptr<u16>(p.same_own) + (u64)tab * sp + 4 * t);
            if (river) {
                h.lohi = load_u4(ptr<u32>(p.lohi_own) + (u64)tab * sp + 4 * t);
                const u32* pos = ptr<u32>(p.pos_own) + (u64)tab * 2 * sp + 4 * t;
                h.pa = load_u4(pos);
                h.pb = load_u4(pos + sp);
            }
        }
        if (river) {
            if (t < n.so) {
                const u4 list = load_u4(
                    reinterpret_cast<const u32*>(ptr<u16>(p.list_opp) + (u64)tab * 2 * so + 8 * t));
                h.la.v[0] = list.v[0];
                h.la.v[1] = list.v[1];
                h.lb.v[0] = list.v[2];
                h.lb.v[1] = list.v[3];
            }
            if (t < PFS_DUMMY) h.start = ptr<u32>(p.start_opp)[tab * PFS_DUMMY + t];
        }
    }
}

// Prefix sums of `sh.x` by strength (in its place) and by card. `x`, which holds the reach `f` of
// each thread, must be synchronised.
FN void showdown_scan(const Params& p, const Shared& sh, u32 tab, Used n, LV<Hands>& hands,
                      LV<u4>& f, u32 threads) {
    LV<u4> s0, s1;
    LV<u32> x, s, xoff, soff;
    PAR(t) {
        x[t] = s[t] = 0;
        if (t < n.so) {
            const Hands& h = hands[t];
            u32 run = 0;
            for (int k = 0; k < 4; k++) {
                const u32 i = h.la.v[k >> 1];
                s0[t].v[k] = run;
                run += word(sh.x, k & 1 ? hi16(i) : lo16(i));
            }
            for (int k = 0; k < 4; k++) {
                const u32 i = h.lb.v[k >> 1];
                s1[t].v[k] = run;
                run += word(sh.x, k & 1 ? hi16(i) : lo16(i));
            }
            s[t] = run;
            x[t] = f[t].v[0] + f[t].v[1] + f[t].v[2] + f[t].v[3];
        }
    }
    block_scan2(x, xoff, s, soff, sh.tmp, threads);
    PAR(t) {
        if (t < n.so) {
            u4 a = s0[t], b = s1[t], c;
            for (int k = 0; k < 4; k++) {
                a.v[k] += soff[t];
                b.v[k] += soff[t];
            }
            u32 run = xoff[t];
            for (int k = 0; k < 4; k++) { c.v[k] = run; run += f[t].v[k]; }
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
            const u32 i = c == t ? hands[t].start : ptr<u32>(p.start_opp)[tab * PFS_DUMMY + c];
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
    const u32 a = h.pa.v[k], b = h.pb.v[k], i = h.lohi.v[k];
    const w2 e1 = load_w2(sh.ends + lo16(h.cards.v[k]) / 4);
    const w2 e2 = load_w2(sh.ends + hi16(h.cards.v[k]) / 4);
    const u32 before = e1.v[0] + e2.v[0], after = e1.v[1] + e2.v[1];
    const u32 win = word(sh.x, lo16(i)) + before - word(sh.s, lo16(a)) - word(sh.s, lo16(b));
    const u32 lose = total - after - word(sh.x, hi16(i)) + word(sh.s, hi16(a)) + word(sh.s, hi16(b));
    sd = fma_(pay.win, to_f(win), pay.lose * to_f(lose));
    fd = 0.f;
    if (fold || pay.tie != 0.f) {
        const u32 same = h.same.v[k];
        const u32 all = total + before - after + word(sh.x + 1, same) - word(sh.x, same);
        if (pay.tie != 0.f) sd = fma_(pay.tie, to_f(all - win - lose), sd);
        if (fold) fd = pay.fold * to_f(all);
    }
}

FN float fold_value(const Shared& sh, const u32* reach, const Hands& h, int k, u32 total,
                    float payoff) {
    const u32 c = h.cards.v[k];
    return payoff *
           to_f(total - word(sh.cf, lo16(c)) - word(sh.cf, hi16(c)) + word(reach, h.same.v[k]));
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
    LV<Row<F32>> row;
    LV<f4> r;
    LV<float> part, sum;
    LV<u4> f;  // showdown reach
    LV<u32> fsum;
    PAR(t) {
        part[t] = 0.f;
        if (t < n.so) {
            row[t].load(AVG ? nd.strat : nd.regret, t, nd.na);
            r[t] = reach(t);
            part[t] = sum4(r[t]);
        }
        if (has_fold) clear_cards(sh, t, threads);
    }
    if (ends) block_sum(part, sum, reinterpret_cast<float*>(sh.tmp), threads);

    PAR(t) {
        fsum[t] = 0;
        if (t < n.so) {
            with_actions(nd.na, [&](auto fixed) {
                constexpr u32 N = decltype(fixed)::value;
                const u32 na = N ? N : nd.na;
                f4 den = zero_f4(), each;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Packed<F32> x = row[t].template get<N>(a);
                    for (int k = 0; k < 4; k++)
                        den.v[k] += weight(AVG ? x.sum(k) : x.regret(k));
                }
                for (int k = 0; k < 4; k++) each.v[k] = r[t].v[k] * (1.f / den.v[k]);
                const float unit = ends ? fixed_scale(sum[t]) : 0.f;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const Packed<F32> x = row[t].template get<N>(a);
                    f4 q;
                    for (int k = 0; k < 4; k++)
                        q.v[k] = weight(AVG ? x.sum(k) : x.regret(k)) * each.v[k];
                    if (GENERAL && nd.lock) {
                        const f4 l = load_f4(nd.lock + 4 * (t * na + a));
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) q.v[k] = l.v[k] * r[t].v[k];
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
                        f[t] = i;
                    } else {
                        store_u4(sh.s + 4 * t, i);
                        add_cards(p, sh, tab, t, i);
                        fsum[t] = i.v[0] + i.v[1] + i.v[2] + i.v[3];
                    }
                }
            });
        }
        if (ends && t == 0) sh.x[p.so] = sh.s[p.so] = 0;
    }
    if (!ends) return;
    if (has_fold) block_add(fsum, sh.cf + 2 * PFS_ALL, threads);
    SYNC;
    if (has_fold) {
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t]);
                const u32 total = sh.cf[2 * PFS_ALL];
                for (int k = 0; k < 4; k++)
                    v[t].v[k] = fold_value(sh, sh.s, hands[t], k, total, pay.fold);
            }
        }
    }
    if (has_sd) {
        // It synchronises before it writes to `sh.s`.
        showdown_scan(p, sh, tab, n, hands, f, threads);
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t]);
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
    LV<f4> r;
    LV<float> part, sum;
    LV<u4> f;
    LV<u32> fsum;
    PAR(t) {
        part[t] = 0.f;
        if (t < n.so) {
            r[t] = reach(t);
            part[t] = sum4(r[t]);
        }
        if (!has_sd) clear_cards(sh, t, threads);
    }
    block_sum(part, sum, reinterpret_cast<float*>(sh.tmp), threads);
    PAR(t) {
        fsum[t] = 0;
        if (t < n.so) {
            const float unit = fixed_scale(sum[t]);
            for (int k = 0; k < 4; k++) f[t].v[k] = to_fixed(r[t].v[k], unit);
            store_u4(sh.x + 4 * t, f[t]);
            if (!has_sd) {
                add_cards(p, sh, tab, t, f[t]);
                fsum[t] = f[t].v[0] + f[t].v[1] + f[t].v[2] + f[t].v[3];
            }
        }
        if (t == 0) sh.x[p.so] = 0;
    }
    if (!has_sd) block_add(fsum, sh.cf + 2 * PFS_ALL, threads);
    SYNC;
    if (has_sd) {
        showdown_scan(p, sh, tab, n, hands, f, threads);
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t]);
                const u32 total = sh.x[p.so];
                for (int k = 0; k < 4; k++)
                    showdown_value(sh, hands[t], k, total, pay, has_fold, sdv[t].v[k], fdv[t].v[k]);
            }
        }
    } else {
        PAR(t) {
            if (t < n.sp) {
                const Payoff pay(nd, sum[t]);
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
                const f4 l = load_f4(nd.lock + 4 * t * nd.na);
                for (int k = 0; k < 4; k++)
                    if (l.v[k] >= 0.f) best.v[k] *= l.v[k];
            }
            for (u32 a = 1; a < nd.na; a++) {
                f4 c = value(t, acts.template get<0>(a)), l;
                if (nd.lock) l = load_f4(nd.lock + 4 * (t * nd.na + a));
                for (int k = 0; k < 4; k++)
                    best.v[k] = nd.lock && l.v[k] >= 0.f ? best.v[k] + c.v[k] * l.v[k]
                                                         : fmaxf_(best.v[k], c.v[k]);
            }
            v[t] = best;
        }
    }
}

// Packs the 16-bit integers that four floats hold in their low bits.
FN Packed<false> low_halves(const f4& a) {
    Packed<false> r;
    r.q.v[0] = (bits(a.v[0]) & 0xffff) | (bits(a.v[1]) << 16);
    r.q.v[1] = (bits(a.v[2]) & 0xffff) | (bits(a.v[3]) << 16);
    return r;
}

FN void pack(Packed<true>& to, const f4& a) { to.q = a; }
FN void pack(Packed<false>& to, const f4& a) { to = low_halves(a); }

// Stores the actions of a thread: two at once when they are 16-bit and an even number.
template <bool F32, u32 N>
FN void store_row(Packed<F32>* to, const Packed<F32>* from) {
    if (!F32 && N % 2 == 0) {
        for (u32 a = 0; a != N; a += 2) {
            const u32* w = reinterpret_cast<const u32*>(from + a);
            u4 x;
            for (int i = 0; i < 4; i++) x.v[i] = w[i];
            store_u4(reinterpret_cast<u32*>(to + a), x);
        }
    } else {
        for (u32 a = 0; a != N; a++) store_packed(to + a, from[a]);
    }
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
    const u32 na = N ? N : nd.na;
    const bool locked = GENERAL && nd.lock;
    struct Next { f4 a[N ? N : 1]; };  // regrets
    LV<Next> next;
    LV<float> rmax, da, db;

    // Regret of an action for a hand from its stored regret and its value, but for the value of the
    // node.
    auto regret = [&](u32 t, float x, float y) {
        if (GENERAL) return fma_(x, x > 0.f ? da[t] : db[t], y);
        return fma_(weight(x), da[t], fma_(x, db[t], y));
    };

    PAR(t) {
        rmax[t] = 0.f;
        if (t < used) {
            Row<F32> row, old;
            row.load(MODE == M_SOLVE ? nd.regret : nd.strat, t, na);
            if (MODE == M_SOLVE) {
                old.load(nd.strat, t, na);
                const float unit = F32 ? 1.f : ptr<float>(nd.scale)[t / 32] * (1.f / 32767.f);
                da[t] = (GENERAL ? p.alpha : p.alpha - p.beta) * unit;
                db[t] = p.beta * unit;
            }
            f4 den = zero_f4(), inv, gain, sum = zero_f4();
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                const Packed<F32> x = row.template get<N>(a);
                for (int k = 0; k < 4; k++)
                    den.v[k] += weight(MODE == M_SOLVE ? x.regret(k) : x.sum(k));
            }
            for (int k = 0; k < 4; k++) {
                inv.v[k] = 1.f / den.v[k];
                gain.v[k] = inv.v[k] * p.gain;
            }
            Packed<F32> strat[N ? N : 1];
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                const Packed<F32> x = row.template get<N>(a);
                const f4 y = value(t, acts.template get<N>(a));
                f4 q, l;  // weights, or probabilities when `GENERAL`
                if (locked) l = load_f4(nd.lock + 4 * (t * na + a));
                for (int k = 0; k < 4; k++) {
                    q.v[k] = weight(MODE == M_SOLVE ? x.regret(k) : x.sum(k));
                    if (GENERAL) {
                        q.v[k] = q.v[k] == den.v[k] ? 1.f : q.v[k] * inv.v[k];
                        if (locked && l.v[k] >= 0.f) q.v[k] = l.v[k];
                    }
                    sum.v[k] = fma_(q.v[k], y.v[k], sum.v[k]);
                }
                if (MODE != M_SOLVE) continue;
                if (N)
                    for (int k = 0; k < 4; k++)
                        next[t].a[N ? a : 0].v[k] = regret(t, x.regret(k), y.v[k]);
                const Packed<F32> o = old.template get<N>(a);
                f4 s;
                for (int k = 0; k < 4; k++) {
                    s.v[k] = fma_(o.sum(k), p.keep, q.v[k] * (GENERAL ? p.gain : gain.v[k]));
                    if (!F32 && locked && l.v[k] >= 0.f) s.v[k] = 0.f;
                    // Adding 2^23 rounds to an integer and leaves it in the low bits.
                    if (!F32) s.v[k] += 8388608.f;
                }
                pack(strat[N ? a : 0], s);
                if (!N) store_packed(mptr<Packed<F32>>(nd.strat) + t * na + a, strat[0]);
            }
            if (N && MODE == M_SOLVE)
                store_row<F32, N>(mptr<Packed<F32>>(nd.strat) + t * na, strat);
            if (!GENERAL)
                for (int k = 0; k < 4; k++) sum.v[k] *= inv.v[k];
            v[t] = sum;
            if (MODE == M_SOLVE) {
                float m = 0.f;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    f4 r;
                    if (N) {
                        r = next[t].a[N ? a : 0];
                    } else {
                        const Packed<F32> x = row.template get<N>(a);
                        const f4 y = value(t, acts.template get<N>(a));
                        for (int k = 0; k < 4; k++) r.v[k] = regret(t, x.regret(k), y.v[k]);
                    }
                    for (int k = 0; k < 4; k++) r.v[k] -= sum.v[k];
                    if (locked && !F32) {
                        const f4 l = load_f4(nd.lock + 4 * (t * na + a));
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) r.v[k] = 0.f;
                    }
                    for (int k = 0; k < 4; k++) m = fmaxf_(m, fabsf_(r.v[k]));
                    if (N) next[t].a[N ? a : 0] = r;
                }
                rmax[t] = m;
            }
        }
    }
    if (MODE != M_SOLVE) return;

    if (!F32) warp_max(rmax, threads);
    PAR(t) {
        if (t < used) {
            Packed<F32>* const to = mptr<Packed<F32>>(nd.regret) + t * na;
            const float unit = 32767.f * (1.f / fmaxf_(rmax[t], 1e-30f));
            if (!F32 && t % 32 == 0) mptr<float>(nd.scale)[t / 32] = rmax[t];
            Packed<F32> out[N ? N : 1];
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                f4 r;
                if (N) {
                    r = next[t].a[N ? a : 0];
                } else {
                    const Packed<F32> x = load_packed(to + a);
                    const f4 y = value(t, acts.template get<N>(a));
                    for (int k = 0; k < 4; k++) r.v[k] = regret(t, x.regret(k), y.v[k]) - v[t].v[k];
                    if (locked && !F32) {
                        const f4 l = load_f4(nd.lock + 4 * (t * na + a));
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) r.v[k] = 0.f;
                    }
                }
                if (!F32)
                    for (int k = 0; k < 4; k++) r.v[k] = fma_(r.v[k], unit, 12582912.f);
                pack(out[N ? a : 0], r);
                if (!N) store_packed(to + a, out[0]);
            }
            if (N) store_row<F32, N>(to, out);
        }
    }
}

template <bool F32, int MODE, bool GENERAL, class Acts, class Value>
FN void traverser_node(const Params& p, const Node& nd, Acts acts, Value value, u32 used,
                       LV<f4>& v, u32 threads) {
    if (MODE == M_BEST || nd.na == 1) {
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
    if (d.flags & NODE_FOLD) load_hands(p, tab, false, n, hands, threads);
    auto reach = [&](u32 t) { return load_f4(rin + 4 * t); };
    auto child = [&](u32 t, const Act& act, const f4& q) {
        store_f4(mptr<float>(p.reach) + ((u64)act.a * p.n_boards + b) * so + 4 * t, q);
    };
    opponent_node<F32, AVG, false, true>(p, node_at(p, d, b, so, F32), tab, n,
                                         StreetActs{ptr<ActDesc>(p.acts) + d.act}, sh, hands,
                                         reach, v, child, threads);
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
    LV<Hands> hands;
    LV<f4> sdv, fdv, v;
    if (d.flags & NODE_FOLD) {
        const float* rin = ptr<float>(p.reach) + ((u64)d.reach * p.n_boards + b) * so;
        load_hands(p, tab, false, n, hands, threads);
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
    const RiverOp* op;
    u32 four;  // the first four
    template <u32 N>
    METHOD Act get(u32 a) const {
        const u32 x = N ? (four >> (8 * a)) & 0xff : op->acts[a];
        return {x >> 6, x & 63, 0};
    }
};

template <bool F32, int MODE, bool GENERAL>
FN void river_op(const Params& p, const RiverOp* op, u32 board, u32 tab, Used n, const Shared& sh,
                 LV<Hands>& hands, u32 threads) {
    // the last 16 bytes: slots, number of actions and flags
    const u32 head = *reinterpret_cast<const u32*>(&op->reach);
    const u32 reach_slot = head & 0xff, cfv = (head >> 8) & 0xff, flags = head >> 24;
    const u64 at = (u64)(board * op->step) * (F32 ? 4 : 2);
    Node nd;
    nd.regret = op->regret + at;
    nd.strat = op->strat + at;
    nd.scale = op->scale + 4 * (board * ((p.sp + PFS_CHUNK - 1) / PFS_CHUNK));
    nd.lock = GENERAL ? lock_row(p, op->lock, board) : nullptr;
    nd.af = op->af;
    nd.aw = op->aw;
    nd.al = op->al;
    nd.tie = op->at;
    nd.na = (head >> 16) & 0xff;
    nd.flags = flags;
    const RiverActs acts = {op, *reinterpret_cast<const u32*>(op->acts)};
    LV<f4> v;
    auto reach = [&](u32 t) { return load_f4(sh.slot(reach_slot, t)); };
    if (flags & NODE_OWN) {
        LV<f4> sdv, fdv;
        if (flags & (NODE_FOLD | NODE_SHOWDOWN))
            own_terminals<true>(p, nd, tab, n, sh, hands, reach, sdv, fdv, threads);
        auto value = [&](u32 t, const Act& act) {
            return act.kind == ACT_CHILD  ? load_f4(sh.slot(act.a, t))
                   : act.kind == ACT_FOLD ? fdv[t]
                                          : sdv[t];
        };
        traverser_node<F32, MODE, GENERAL>(p, nd, acts, value, n.sp, v, threads);
    } else {
        auto child = [&](u32 t, const Act& act, const f4& q) { store_f4(sh.slot(act.a, t), q); };
        opponent_node<F32, MODE != M_SOLVE, true, GENERAL>(p, nd, tab, n, acts, sh, hands, reach, v,
                                                           child, threads);
    }
    if (cfv == PFS_NO_SLOT) return;
    PAR(t) {
        if (t < n.sp) {
            float* out = sh.slot(cfv, t);
            if (flags & NODE_ADD) {
                const f4 y = load_f4(out);
                for (int k = 0; k < 4; k++) v[t].v[k] += y.v[k];
            }
            store_f4(out, v[t]);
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
    const Shared sh(p, mem);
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
        const u32 no = (bd.n[p.player ^ 1] + 3) / 4, np = (bd.n[p.player] + 3) / 4;
        const Used n = {no ? no : 1, np ? np : 1};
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
                    for (int k = 0; k < 4; k++) r.v[k] = word(xf, i.v[k]);
                    store_f4(sh.slot(ln.reach, t), r);
                }
            }
            SYNC;
            const RiverOp* op = ptr<RiverOp>(p.nodes) + ln.op0;
            for (u32 i = 0; i < ln.nops; i++)
                river_op<F32, MODE, GENERAL>(p, op + i, board, bd.tab, n, sh, hands, threads);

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
                        for (int k = 0; k < 4; k++) sum.v[k] += word(xf, i.v[k]);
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
// All-ins that wait for the river card: a product of the reach by a table with the number of cards
// that win and lose for each pair of hands.

FN u32 equity_stride(const Params& p) { return (p.up_so + 7) & ~7u; }

// Builds the table, once per solve.
FN void equity_table(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 usp = p.up_sp, uso = p.up_so, stride = equity_stride(p), nc = p.n_cards;
    const u32 chunks = (usp + threads - 1) / threads;
    const u32 pb = block / chunks, h0 = block % chunks * threads;
    u16* const opp = reinterpret_cast<u16*>(mem);
    auto row = [&](u32 t) {
        return mptr<u32>(p.equity) + ((u64)pb * usp + h0 + t) * (stride / 2);
    };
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
                u32* const to = row(t);
                for (u32 o = 0; o < stride; o += 8) {
                    u4 x = load_u4(to + o / 2);
                    for (u32 i = 0; i < 8; i++) {
                        const u32 q = opp[o + i];
                        const u32 win = q < lo16(lohi), lose = q >= hi16(lohi) && q < 4 * p.so;
                        x.v[i / 2] += (win | lose << 8) << (16 * (i & 1));
                    }
                    store_u4(to + o / 2, x);
                }
            }
        }
        SYNC;
    }
    // Hands that share a card never meet.
    const u32 tab = pb;
    PAR(t) {
        const u32 h = h0 + t;
        if (h < usp) {
            const u32 mine = ptr<u32>(p.up_cards_own)[(u64)tab * usp + h];
            u32* const to = row(t);
            for (u32 o = 0; o < uso; o += 2) {
                u32 x = to[o / 2];
                for (u32 i = 0; i < 2; i++) {
                    const u32 c = ptr<u32>(p.up_cards_opp)[(u64)tab * uso + o + i];
                    const bool meet = lo16(c) != lo16(mine) && lo16(c) != hi16(mine) &&
                                      hi16(c) != lo16(mine) && hi16(c) != hi16(mine);
                    x = meet ? x | 0x8000u << (16 * i) : x & ~(0xffffu << (16 * i));
                }
                to[o / 2] = x;
            }
        }
    }
}

enum { RUN_SYMMETRIC = 0, RUN_NO_TIE = 1, RUN_TIE = 2 };

// Values of a group of lines for some hands of the traverser, one per thread. What a hand wins is
// what it can lose in the symmetric case, so the difference of the cards is enough.
template <int KIND>
FN void runout(const Params& p, u32 block, u32 threads, u32* mem) {
    constexpr u32 L = PFS_RUN_LINES;
    const u32 usp = p.up_sp, uso = p.up_so, stride = equity_stride(p);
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
            for (u32 k = 0; k < 4; k++) reach[(o + k) * L + l] = x.v[k];
        }
    }
    SYNC;
    PAR(t) {
        const u32 h = h0 + t;
        if (h < usp) {
            const u32* from = ptr<u32>(p.equity) + ((u64)pb * usp + h) * (stride / 2);
            float win[L], lose[L], meet[L];
            UNROLL_ALL
            for (u32 l = 0; l < L; l++) win[l] = lose[l] = meet[l] = 0.f;
            for (u32 o = 0; o < stride; o += 8) {
                const u4 cards = load_u4(from + o / 2);
                UNROLL_ALL
                for (u32 i = 0; i < 8; i++) {
                    const u32 c = cards.v[i / 2] >> (16 * (i & 1));
                    const u32 w = c & 0xff, x = (c >> 8) & 0x7f;
                    const f4 r0 = load_f4(reach + (o + i) * L), r1 = load_f4(reach + (o + i) * L + 4);
                    const float a = KIND == RUN_SYMMETRIC ? (float)((i32)w - (i32)x) : (float)w;
                    const float b = (float)x, m = (float)((c >> 15) & 1);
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

// The names are listed in `KERNELS` of `src/game/gpu/abi.rs`, in this order.
KERNEL(chance_fwd, (chance_forward))
KERNEL(chance_bwd, (chance_backward))
KERNEL(river_sum, (river_parts))
KERNEL(equity, (equity_table))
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

#ifndef __CUDACC__
typedef void (*HostKernel)(const Params&, u32, u32, u32*);
static const HostKernel HOST_KERNELS[] = {
    chance_fwd,        chance_bwd,        river_sum,     equity,        runout_symmetric,
    runout_no_tie,     runout_tie,        fwd_i16,       fwd_f32,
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
    out[5] = sizeof(RunDesc);
    out[6] = sizeof(Params);
}
#endif
