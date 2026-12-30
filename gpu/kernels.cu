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

// Words that `block_sum` and `block_scan` share between the warps of a block.
#define SCAN_TMP 32

// Shared memory of a block, in words. `shared_words` in `src/game/gpu/abi.rs` must match.
struct Shared {
    u32 *x, *f, *s, *cb, *cf, *t0, *t1;
    METHOD Shared(u32* m, u32 so, u32 largest) {
        x = m;                       // reach at a terminal node, then its prefix sums by strength
        f = x + largest + 4;         // reach that folds, when another reach goes to showdown
        s = f + so + 4;              // prefix sums of the per-card lists
        cb = s + 2 * so + 4;         // `s` at the beginning of each card
        cf = cb + PFS_CARDS + 1;     // folding reach per card, and its total
        t0 = cf + PFS_CARDS + 1;
        t1 = t0 + SCAN_TMP;
    }
};

FN float fixed_scale(float sum) { return sum > 0.f ? 2147483648.f / sum : 0.f; }
FN u32 to_fixed(float v, float k) { return trunc_u(v * k + 0.5f); }

FN const float* lock_row(const Params& p, const NodeDesc& nd, u32 board) {
    if (nd.lock < 0) return nullptr;
    u64 row = ptr<u64>(p.lock_index)[(u64)nd.lock * p.n_boards + board];
    return row == ~0ull ? nullptr : ptr<float>(p.lock_data) + row;
}

// Four regrets, without the scale.
template <bool F32>
FN f4 load_regrets(u64 base, u64 at) {
    if (F32) return load_f4(ptr<float>(base) + at);
    const s4 q = load_s4(ptr<u16>(base) + at);
    f4 r;
    for (int k = 0; k < 4; k++) r.v[k] = (float)(i16)q.v[k];
    return r;
}

// Four stored values as floats, without the scale. Regrets are clamped at zero.
template <bool F32, bool AVG>
FN f4 load_weights(u64 base, u64 at) {
    f4 r;
    if (F32) {
        r = load_f4(ptr<float>(base) + at);
        if (!AVG)
            for (int k = 0; k < 4; k++) r.v[k] = fmaxf_(r.v[k], 0.f);
    } else {
        s4 q = load_s4(ptr<u16>(base) + at);
        for (int k = 0; k < 4; k++) {
            if (AVG) {
                r.v[k] = (float)q.v[k];
            } else {
                i16 x = (i16)q.v[k];
                r.v[k] = (float)(x > 0 ? x : 0);
            }
        }
    }
    return r;
}

// Table rows of a thread's hands on one board. All but `cards` are for the river.
struct Hands {
    u4 cards, lohi, pa, pb;
    s4 la, lb;  // entries of the opponent's per-card lists
    u32 start;  // where the lists of cards `t` and `t + 32` begin
};

FN void load_hands(const Params& p, u32 tab, bool river, LV<Hands>& hands, u32 threads) {
    const u32 sp = p.sp, so = p.so;
    PAR(t) {
        Hands& h = hands[t];
        if (4 * t < sp) h.cards = load_u4(ptr<u32>(p.cards_own) + (u64)tab * sp + 4 * t);
        if (river) {
            if (4 * t < sp) {
                h.lohi = load_u4(ptr<u32>(p.lohi_own) + (u64)tab * sp + 4 * t);
                const u32* pos = ptr<u32>(p.pos_own) + (u64)tab * 2 * sp + 4 * t;
                h.pa = load_u4(pos);
                h.pb = load_u4(pos + sp);
            }
            if (4 * t < so) {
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

// Prefix sums of `sh.x` by strength (in its place) and by card. `x` must be written and
// synchronised; `pl` and `psum` are the running sums and the total of each thread's four.
FN void showdown_scan(const Params& p, const Shared& sh, LV<Hands>& hands, LV<u4>& pl,
                      LV<u32>& psum, LV<u32>& ptot, u32 threads) {
    const u32 so = p.so;
    LV<u4> s0, s1;
    LV<u32> ssum, poff, soff, stot;
    PAR(t) {
        u32 run = 0;
        if (4 * t < so) {
            const Hands& h = hands[t];
            for (int k = 0; k < 4; k++) { s0[t].v[k] = run; run += sh.x[h.la.v[k]]; }
            for (int k = 0; k < 4; k++) { s1[t].v[k] = run; run += sh.x[h.lb.v[k]]; }
        }
        ssum[t] = run;
    }
    block_scan2(psum, poff, ptot, sh.t0, ssum, soff, stot, sh.t1, threads);
    PAR(t) {
        if (4 * t < so) {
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
            sh.x[so] = sh.x[so + 1] = ptot[t];
            sh.s[2 * so] = stot[t];
        }
    }
    SYNC;
    PAR(t) {
        if (t < 32) {
            sh.cb[t] = sh.s[hands[t].start & 0xffff];
            if (t + 32 < PFS_CARDS + 1) sh.cb[t + 32] = sh.s[hands[t].start >> 16];
        }
    }
    SYNC;
}

// Showdown value of hand `k`, and its fold value from the same reach when `fold`.
FN void showdown_value(const Shared& sh, const Hands& h, int k, u32 total, float ik,
                       const NodeDesc& nd, bool fold, float& sd, float& fd) {
    const u32 c = h.cards.v[k], same = c & 0xffff, c1 = (c >> 16) & 0xff, c2 = c >> 24;
    const u32 lo = h.lohi.v[k] & 0xffff, hi = h.lohi.v[k] >> 16;
    const u32 a = h.pa.v[k], b = h.pb.v[k];
    const u32 b1 = sh.cb[c1], e1 = sh.cb[c1 + 1], b2 = sh.cb[c2], e2 = sh.cb[c2 + 1];
    const u32 win = sh.x[lo] - (sh.s[a & 0xffff] - b1) - (sh.s[b & 0xffff] - b2);
    const u32 lose = (total - sh.x[hi]) - (e1 - sh.s[a >> 16]) - (e2 - sh.s[b >> 16]);
    sd = nd.aw * ik * to_f(win) + nd.al * ik * to_f(lose);
    fd = 0.f;
    if (fold || nd.at != 0.f) {
        const u32 all = total - (e1 - b1) - (e2 - b2) + (sh.x[same + 1] - sh.x[same]);
        if (nd.at != 0.f) sd += nd.at * ik * to_f(all - win - lose);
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
// The generic version keeps its arrays in memory: registers limit how many blocks run at once.
template <u32 N>
struct Fixed {
    static constexpr u32 value = N;
};
template <class F>
FN void with_actions(u32 na, F f) {
    if (na == 1) f(Fixed<1>());
    else if (na == 2) f(Fixed<2>());
    else if (na == 3) f(Fixed<3>());
    else if (na == 4) f(Fixed<4>());
    else f(Fixed<0>());
}
#define ACTIONS(N) (N ? N : PFS_MAX_ACTIONS)

// A node where the opponent acts, reached with `r`. Hands the reach of each action that goes on to
// `child(t, act, reach)` and gives the values of the others in `v`.
template <bool F32, bool AVG, bool RIVER, class Child>
FN void opponent_node(const Params& p, const NodeDesc& nd, u32 board, const BoardDesc& bd,
                      const Shared& sh, LV<Hands>& hands, LV<f4>& r, LV<f4>& v, Child child,
                      u32 threads) {
    const u32 so = p.so;
    const u64 weights = AVG ? p.strat : p.regret, at = nd.store + (u64)board * nd.na * so;
    const float* lock = lock_row(p, nd, board);
    const ActDesc* acts = ptr<ActDesc>(p.acts) + nd.act;
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    // Without a showdown the folding reach can use the first array.
    u32* const fx = has_sd ? sh.f : sh.x;

    LV<float> part, sum;
    LV<u4> pl;
    LV<u32> psum, ptot, fsum;
    if (has_fold) clear_cards(sh, threads);
    if (has_sd || has_fold) {
        PAR(t) {
            part[t] = 4 * t < so ? r[t].v[0] + r[t].v[1] + r[t].v[2] + r[t].v[3] : 0.f;
            if (t == 0) sh.x[so] = fx[so] = 0;
        }
        block_sum(part, sum, reinterpret_cast<float*>(sh.t0), threads);
    }

    PAR(t) {
        psum[t] = fsum[t] = 0;
        if (4 * t < so) {
            with_actions(nd.na, [&](auto fixed) {
                constexpr u32 N = decltype(fixed)::value;
                const u32 na = N ? N : nd.na;
                f4 w[ACTIONS(N)], den = zero_f4(), each, rest;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    w[a] = load_weights<F32, AVG>(weights, at + a * so + 4 * t);
                    for (int k = 0; k < 4; k++) den.v[k] += w[a].v[k];
                }
                // reach of an action = weight * each + rest
                for (int k = 0; k < 4; k++) {
                    const bool any = den.v[k] > 0.f;
                    each.v[k] = any ? r[t].v[k] * (1.f / den.v[k]) : 0.f;
                    rest.v[k] = any ? 0.f : r[t].v[k] * (1.f / (float)na);
                }
                const float kf = (has_sd || has_fold) ? fixed_scale(sum[t]) : 0.f;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    f4 q;
                    for (int k = 0; k < 4; k++) q.v[k] = fma_(w[a].v[k], each.v[k], rest.v[k]);
                    if (lock) {
                        f4 l = load_f4(lock + a * so + 4 * t);
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) q.v[k] = l.v[k] * r[t].v[k];
                    }
                    const ActDesc ac = acts[a];
                    if (ac.kind == ACT_CHILD) {
                        child(t, ac, q);
                        continue;
                    }
                    u4 x;
                    for (int k = 0; k < 4; k++) x.v[k] = to_fixed(q.v[k], kf);
                    if (ac.kind == ACT_FOLD) {
                        store_u4(fx + 4 * t, x);
                        add_cards(p, sh, bd.tab, t, x);
                        fsum[t] = x.v[0] + x.v[1] + x.v[2] + x.v[3];
                    } else {
                        store_u4(sh.x + 4 * t, x);
                        u32 run = 0;
                        for (int k = 0; k < 4; k++) { pl[t].v[k] = run; run += x.v[k]; }
                        psum[t] = run;
                    }
                }
            });
        }
    }
    if (!has_sd && !has_fold) return;
    if (has_fold) block_add(fsum, sh.cf + PFS_CARDS, threads);
    SYNC;
    if (has_sd) showdown_scan(p, sh, hands, pl, psum, ptot, threads);

    const u32 n = bd.n[p.player];
    PAR(t) {
        if (4 * t < p.sp) {
            const float ik = sum[t] * (1.f / 2147483648.f);
            const Hands& h = hands[t];
            const u32 ftot = has_fold ? sh.cf[PFS_CARDS] : 0;
            for (int k = 0; k < 4; k++) {
                float sd = 0.f, fd = 0.f;
                if (4 * t + k < n) {
                    if (has_sd) showdown_value(sh, h, k, ptot[t], ik, nd, false, sd, fd);
                    if (has_fold) fd = fold_value(fx, sh.cf, ftot, h.cards.v[k], nd.af * ik);
                }
                v[t].v[k] = sd + fd;
            }
        }
    }
    SYNC;
}

// Values of the traverser's fold and showdown at a node that the opponent reaches with `r`.
template <bool RIVER>
FN void own_terminals(const Params& p, const NodeDesc& nd, const BoardDesc& bd, const Shared& sh,
                      LV<Hands>& hands, LV<f4>& r, LV<f4>& sdv, LV<f4>& fdv, u32 threads) {
    const u32 so = p.so;
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    LV<float> part, sum;
    LV<u4> pl;
    LV<u32> psum, ptot;
    if (!has_sd) clear_cards(sh, threads);
    PAR(t) {
        part[t] = 4 * t < so ? r[t].v[0] + r[t].v[1] + r[t].v[2] + r[t].v[3] : 0.f;
        if (t == 0) sh.x[so] = 0;
    }
    block_sum(part, sum, reinterpret_cast<float*>(sh.t0), threads);
    PAR(t) {
        psum[t] = 0;
        if (4 * t < so) {
            const float kf = fixed_scale(sum[t]);
            u4 x;
            u32 run = 0;
            for (int k = 0; k < 4; k++) {
                x.v[k] = to_fixed(r[t].v[k], kf);
                pl[t].v[k] = run;
                run += x.v[k];
            }
            psum[t] = run;
            store_u4(sh.x + 4 * t, x);
            if (!has_sd) add_cards(p, sh, bd.tab, t, x);
        }
    }
    if (!has_sd) block_add(psum, sh.cf + PFS_CARDS, threads);
    SYNC;
    if (has_sd) showdown_scan(p, sh, hands, pl, psum, ptot, threads);
    const u32 n = bd.n[p.player];
    PAR(t) {
        if (4 * t < p.sp) {
            const float ik = sum[t] * (1.f / 2147483648.f);
            const Hands& h = hands[t];
            const u32 ftot = has_sd ? 0 : sh.cf[PFS_CARDS];
            for (int k = 0; k < 4; k++) {
                float sd = 0.f, fd = 0.f;
                if (4 * t + k < n) {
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
template <class Value>
FN void best_node(const Params& p, const NodeDesc& nd, u32 board, Value value, LV<f4>& v,
                  u32 threads) {
    const float* lock = lock_row(p, nd, board);
    const ActDesc* acts = ptr<ActDesc>(p.acts) + nd.act;
    PAR(t) {
        if (4 * t < p.sp) {
            f4 best = value(t, acts[0]);
            if (lock) {
                f4 l = load_f4(lock + 4 * t);
                for (int k = 0; k < 4; k++)
                    if (l.v[k] >= 0.f) best.v[k] *= l.v[k];
            }
            for (u32 a = 1; a < nd.na; a++) {
                f4 c = value(t, acts[a]), l;
                if (lock) l = load_f4(lock + a * p.sp + 4 * t);
                for (int k = 0; k < 4; k++)
                    best.v[k] = lock && l.v[k] >= 0.f ? best.v[k] + c.v[k] * l.v[k]
                                                      : fmaxf_(best.v[k], c.v[k]);
            }
            v[t] = best;
        }
    }
}

// Stores a pair of 16-bit integers: the low bits of floats that hold them in the mantissa.
FN s4 low_halves(const f4& a) {
    s4 r;
    for (int k = 0; k < 4; k++) r.v[k] = (u16)bits(a.v[k]);
    return r;
}

// A node where the traverser acts: its values from those of its actions, `value(t, act)`, and the
// update of its regrets and strategy.
template <bool F32, int MODE, u32 N, class Value>
FN void own_node(const Params& p, const NodeDesc& nd, u32 board, Value value, LV<f4>& v,
                 u32 threads) {
    const u32 na = N ? N : nd.na, sp = p.sp;
    const u64 at = nd.store + (u64)board * na * sp;
    const u64 scale_at = nd.scale + (u64)board * ((sp + PFS_CHUNK - 1) / PFS_CHUNK);
    const float* lock = lock_row(p, nd, board);
    const ActDesc* acts = ptr<ActDesc>(p.acts) + nd.act;
    const u64 weights = MODE == M_SOLVE ? p.regret : p.strat;
    // Strategies must be explicit when some are locked. Also while the discount erases the positive
    // regrets: a pure strategy must then leave a regret of exactly 0, or the sign of a rounding
    // error would choose the next strategy.
    const bool exact = lock || p.alpha == 0.f;

    struct Row { f4 a[ACTIONS(N)]; };
    LV<Row> next_r, next_s;  // regrets, and strategy sums (at first the weights)
    LV<float> rmax, smax;
    PAR(t) {
        rmax[t] = smax[t] = 0.f;
        if (4 * t < sp) {
            const u32 c = t / 32;
            float da = p.alpha, db = p.beta, ds = p.gamma;
            if (!F32 && MODE == M_SOLVE) {
                const float unit = ptr<float>(p.rscale)[scale_at + c] * (1.f / 32767.f);
                da *= unit;
                db *= unit;
                ds *= ptr<float>(p.sscale)[scale_at + c] * (1.f / 65535.f);
            }
            f4 den = zero_f4(), wc = zero_f4(), all = zero_f4(), inv, rest;
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                const f4 x = MODE == M_SOLVE ? load_regrets<F32>(weights, at + a * sp + 4 * t)
                                             : load_weights<F32, true>(weights, at + a * sp + 4 * t);
                const f4 y = value(t, acts[a]);
                for (int k = 0; k < 4; k++) {
                    const float w = fmaxf_(x.v[k], 0.f);
                    den.v[k] += w;
                    wc.v[k] = fma_(w, y.v[k], wc.v[k]);
                    all.v[k] += y.v[k];
                    next_s[t].a[a].v[k] = w;
                    next_r[t].a[a].v[k] = fma_(w, da - db, fma_(x.v[k], db, y.v[k]));
                }
            }
            // strategy = weight * inv + rest
            for (int k = 0; k < 4; k++) {
                const bool any = den.v[k] > 0.f;
                inv.v[k] = any ? 1.f / den.v[k] : 0.f;
                rest.v[k] = any ? 0.f : 1.f / (float)na;
                v[t].v[k] = fma_(wc.v[k], inv.v[k], all.v[k] * rest.v[k]);
            }
            if (exact) {
                v[t] = zero_f4();
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const f4 y = value(t, acts[a]);
                    f4 l;
                    if (lock) l = load_f4(lock + a * sp + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        const float w = next_s[t].a[a].v[k];
                        float q = w == den.v[k] && w > 0.f ? 1.f
                                                           : fma_(w, inv.v[k], rest.v[k]);
                        if (lock && l.v[k] >= 0.f) q = l.v[k];
                        next_s[t].a[a].v[k] = q;
                        v[t].v[k] = fma_(q, y.v[k], v[t].v[k]);
                    }
                }
                for (int k = 0; k < 4; k++) { inv.v[k] = 1.f; rest.v[k] = 0.f; }
            }
            if (MODE == M_SOLVE) {
                float rm = 0.f, sm = 0.f;
                UNROLL(N)
                for (u32 a = 0; a < na; a++) {
                    const f4 o = load_weights<F32, true>(p.strat, at + a * sp + 4 * t);
                    f4 s, r;
                    for (int k = 0; k < 4; k++) {
                        s.v[k] = fma_(o.v[k], ds,
                                      fma_(next_s[t].a[a].v[k], inv.v[k], rest.v[k]));
                        r.v[k] = next_r[t].a[a].v[k] - v[t].v[k];
                    }
                    if (lock && !F32) {
                        const f4 l = load_f4(lock + a * sp + 4 * t);
                        for (int k = 0; k < 4; k++)
                            if (l.v[k] >= 0.f) s.v[k] = r.v[k] = 0.f;
                    }
                    if (F32) {
                        store_f4(mptr<float>(p.regret) + at + a * sp + 4 * t, r);
                        store_f4(mptr<float>(p.strat) + at + a * sp + 4 * t, s);
                        continue;
                    }
                    next_s[t].a[a] = s;
                    next_r[t].a[a] = r;
                    for (int k = 0; k < 4; k++) {
                        sm = fmaxf_(sm, s.v[k]);
                        rm = fmaxf_(rm, fabsf_(r.v[k]));
                    }
                }
                rmax[t] = rm;
                smax[t] = sm;
            }
        }
    }
    if (F32 || MODE != M_SOLVE) return;

    warp_max(rmax, threads);
    warp_max(smax, threads);
    PAR(t) {
        if (4 * t < sp) {
            const float er = rmax[t] > 0.f ? 32767.f / rmax[t] : 0.f;
            const float es = smax[t] > 0.f ? 65535.f / smax[t] : 0.f;
            if (t % 32 == 0) {
                mptr<float>(p.rscale)[scale_at + t / 32] = rmax[t];
                mptr<float>(p.sscale)[scale_at + t / 32] = smax[t];
            }
            UNROLL(N)
            for (u32 a = 0; a < na; a++) {
                // Adding 1.5 * 2^23 (2^23) rounds to an integer and leaves it in the low bits.
                f4 r = next_r[t].a[a], s = next_s[t].a[a];
                for (int k = 0; k < 4; k++) {
                    r.v[k] = fma_(r.v[k], er, 12582912.f);
                    s.v[k] = fma_(s.v[k], es, 8388608.f);
                }
                store_s4(mptr<u16>(p.regret) + at + a * sp + 4 * t, low_halves(r));
                store_s4(mptr<u16>(p.strat) + at + a * sp + 4 * t, low_halves(s));
            }
        }
    }
}

template <bool F32, int MODE, class Value>
FN void traverser_node(const Params& p, const NodeDesc& nd, u32 board, Value value, LV<f4>& v,
                       u32 threads) {
    if (MODE == M_BEST || nd.na == 1) {
        best_node(p, nd, board, value, v, threads);
        return;
    }
    if (nd.na == 2) own_node<F32, MODE, 2>(p, nd, board, value, v, threads);
    else if (nd.na == 3) own_node<F32, MODE, 3>(p, nd, board, value, v, threads);
    else if (nd.na == 4) own_node<F32, MODE, 4>(p, nd, board, value, v, threads);
    else own_node<F32, MODE, 0>(p, nd, board, value, v, threads);
}

// ---------------------------------------------------------------------------------------------
// Flop and turn: one node and board per block.

template <bool F32, bool AVG>
FN void forward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc nd = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const BoardDesc bd = ptr<BoardDesc>(p.boards)[b];
    const float* rin = ptr<float>(p.reach) + ((u64)nd.reach * p.n_boards + b) * so;
    Shared sh(mem, so, so);
    LV<Hands> hands;
    LV<f4> r, v;
    load_hands(p, bd.tab, false, hands, threads);
    PAR(t) {
        if (4 * t < so) r[t] = load_f4(rin + 4 * t);
    }
    auto child = [&](u32 t, const ActDesc& ac, const f4& q) {
        store_f4(mptr<float>(p.reach) + ((u64)ac.a * p.n_boards + b) * so + 4 * t, q);
    };
    opponent_node<F32, AVG, false>(p, nd, b, bd, sh, hands, r, v, child, threads);
    if (!(nd.flags & NODE_FOLD)) return;
    float* out = mptr<float>(p.cfv) + ((u64)nd.cfv * p.n_boards + b) * sp;
    PAR(t) {
        if (4 * t < sp) store_f4(out + 4 * t, v[t]);
    }
}

template <bool F32, int MODE>
FN void own(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc nd = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const BoardDesc bd = ptr<BoardDesc>(p.boards)[b];
    Shared sh(mem, so, so);
    LV<Hands> hands;
    LV<f4> r, sdv, fdv, v;
    if (nd.flags & NODE_FOLD) {
        const float* rin = ptr<float>(p.reach) + ((u64)nd.reach * p.n_boards + b) * so;
        load_hands(p, bd.tab, false, hands, threads);
        PAR(t) {
            if (4 * t < so) r[t] = load_f4(rin + 4 * t);
        }
        own_terminals<false>(p, nd, bd, sh, hands, r, sdv, fdv, threads);
    }
    auto value = [&](u32 t, const ActDesc& ac) {
        if (ac.kind != ACT_CHILD) return fdv[t];
        f4 x = zero_f4();
        for (u32 i = 0; i < ac.b; i++) {
            const u32 slot = ptr<u32>(p.slots)[ac.a + i];
            f4 y = load_f4(ptr<float>(p.cfv) + ((u64)slot * p.n_boards + b) * sp + 4 * t);
            for (int k = 0; k < 4; k++) x.v[k] += y.v[k];
        }
        return x;
    };
    traverser_node<F32, MODE>(p, nd, b, value, v, threads);
    float* out = mptr<float>(p.cfv) + ((u64)nd.cfv * p.n_boards + b) * sp;
    PAR(t) {
        if (4 * t < sp) store_f4(out + 4 * t, v[t]);
    }
}

// ---------------------------------------------------------------------------------------------
// River: one block walks the whole tree of a line for a part of the river cards of a turn board.
// Its reach and value vectors live in thread-private memory, so the only traffic with the video
// memory is the regrets, the strategies and the tables.

struct ReachSlots { f4 a[PFS_REACH_SLOTS]; };
struct ValueSlots { f4 a[PFS_VALUE_SLOTS]; };

// Compensated sum.
FN void add_to(f4& s, f4& c, int k, float x) {
    const float y = x - c.v[k], z = s.v[k] + y;
    c.v[k] = (z - s.v[k]) - y;
    s.v[k] = z;
}

template <bool F32, int MODE>
FN void river(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 pb = block / (p.n_nodes * p.n_parts), rest = block % (p.n_nodes * p.n_parts);
    const u32 line = rest / p.n_parts, piece = rest % p.n_parts;
    const u32 so = p.so, sp = p.sp, uso = p.up_so, usp = p.up_sp;
    const LineDesc ln = ptr<LineDesc>(p.lines)[line];
    const NodeDesc* ops = ptr<NodeDesc>(p.nodes) + ln.op0;
    const u32 first = ptr<u32>(p.first_child)[pb], n = ptr<u32>(p.first_child)[pb + 1] - first;
    const u32 from = first + piece * n / p.n_parts, to = first + (piece + 1) * n / p.n_parts;
    const float* up = ptr<float>(p.up_reach) + ((u64)ln.up_reach * p.up_boards + pb) * uso;
    const u32 largest = so > sp ? (so > uso ? so : uso) : (sp > uso ? sp : uso);
    Shared sh(mem, so, largest);
    float* const xf = reinterpret_cast<float*>(sh.x);

    LV<f4> acc, comp, r, v, sdv, fdv;
    LV<ReachSlots> reach;
    LV<ValueSlots> values;
    LV<Hands> hands;
    PAR(t) acc[t] = comp[t] = zero_f4();

    u32 last = PFS_NONE;
    for (u32 j = 0; j < p.n_cards; j++) {
        const u32 board = ptr<u32>(p.back_board)[(u64)pb * p.n_cards + j];
        if (board < from || board >= to) continue;
        if (board != last) {
            last = board;
            const BoardDesc bd = ptr<BoardDesc>(p.boards)[board];
            load_hands(p, bd.tab, true, hands, threads);
            PAR(t) {
                if (4 * t < uso) store_f4(xf + 4 * t, load_f4(up + 4 * t));
                if (t == 0) xf[uso] = 0.f;
            }
            SYNC;
            PAR(t) {
                if (4 * t < so) {
                    s4 i = load_s4(ptr<u16>(p.gather) + (u64)board * so + 4 * t);
                    for (int k = 0; k < 4; k++) reach[t].a[0].v[k] = xf[i.v[k]] * p.chance;
                }
            }
            SYNC;
            for (u32 op = 0; op < ln.nops; op++) {
                const NodeDesc nd = ops[op];
                PAR(t) r[t] = reach[t].a[nd.reach];
                if (nd.flags & NODE_OWN) {
                    if (nd.flags & (NODE_FOLD | NODE_SHOWDOWN))
                        own_terminals<true>(p, nd, bd, sh, hands, r, sdv, fdv, threads);
                    auto value = [&](u32 t, const ActDesc& ac) {
                        return ac.kind == ACT_CHILD  ? values[t].a[ac.a]
                               : ac.kind == ACT_FOLD ? fdv[t]
                                                     : sdv[t];
                    };
                    traverser_node<F32, MODE>(p, nd, board, value, v, threads);
                } else {
                    auto child = [&](u32 t, const ActDesc& ac, const f4& q) {
                        reach[t].a[ac.a] = q;
                    };
                    opponent_node<F32, MODE != M_SOLVE, true>(p, nd, board, bd, sh, hands, r, v,
                                                              child, threads);
                }
                if (nd.cfv == PFS_NONE) continue;
                PAR(t) {
                    if (nd.flags & NODE_ADD) {
                        f4 x = values[t].a[nd.cfv];
                        for (int k = 0; k < 4; k++) x.v[k] += v[t].v[k];
                        values[t].a[nd.cfv] = x;
                    } else {
                        values[t].a[nd.cfv] = v[t];
                    }
                }
            }
            PAR(t) {
                if (4 * t < sp) store_f4(xf + 4 * t, values[t].a[0]);
                if (t == 0) xf[sp] = 0.f;
            }
            SYNC;
        }
        PAR(t) {
            if (4 * t < usp) {
                s4 i = load_s4(ptr<u16>(p.back) + ((u64)pb * p.n_cards + j) * usp + 4 * t);
                for (int k = 0; k < 4; k++) add_to(acc[t], comp[t], k, xf[i.v[k]]);
            }
        }
        SYNC;
    }

    // With one part the sum is final; otherwise `river_sum` adds the parts.
    float* out = p.n_parts == 1
                     ? mptr<float>(p.up_cfv) + ((u64)ln.up_cfv * p.up_boards + pb) * usp
                     : mptr<float>(p.cfv) + (u64)block * usp;
    PAR(t) {
        if (4 * t < usp) store_f4(out + 4 * t, acc[t]);
    }
}

FN void river_parts(const Params& p, u32 block, u32 threads, u32*) {
    const u32 pb = block / p.n_nodes, usp = p.up_sp;
    const LineDesc ln = ptr<LineDesc>(p.lines)[block % p.n_nodes];
    const float* in = ptr<float>(p.cfv) + (u64)block * p.n_parts * usp;
    float* out = mptr<float>(p.up_cfv) + ((u64)ln.up_cfv * p.up_boards + pb) * usp;
    PAR(t) {
        if (4 * t < usp) {
            f4 s = zero_f4(), c = zero_f4();
            for (u32 i = 0; i < p.n_parts; i++) {
                f4 x = load_f4(in + i * usp + 4 * t);
                for (int k = 0; k < 4; k++) add_to(s, c, k, x.v[k]);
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
    LV<f4> s, c;
    PAR(t) {
        s[t] = c[t] = zero_f4();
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
                for (int k = 0; k < 4; k++) add_to(s[t], c[t], k, tmp[i.v[k]]);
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
KERNEL(river_solve_i16, (river<false, M_SOLVE>))
KERNEL(river_solve_f32, (river<true, M_SOLVE>))
KERNEL(river_ev_i16, (river<false, M_EV>))
KERNEL(river_ev_f32, (river<true, M_EV>))
KERNEL(river_best_i16, (river<false, M_BEST>))
KERNEL(river_best_f32, (river<true, M_BEST>))

#ifndef __CUDACC__
typedef void (*HostKernel)(const Params&, u32, u32, u32*);
static const HostKernel HOST_KERNELS[] = {
    chance_fwd,      chance_bwd,    river_sum,     fwd_i16,        fwd_f32,       fwd_avg_i16,
    fwd_avg_f32,     own_solve_i16, own_solve_f32, own_ev_i16,     own_ev_f32,    own_best,
    river_solve_i16, river_solve_f32, river_ev_i16, river_ev_f32,  river_best_i16, river_best_f32,
};
extern "C" void pfs_host_block(u32 kernel, const Params* p, u32 block, u32 threads, u32* shared) {
    HOST_KERNELS[kernel](*p, block, threads, shared);
}
extern "C" void pfs_abi_sizes(u32* out) {
    out[0] = sizeof(NodeDesc);
    out[1] = sizeof(ActDesc);
    out[2] = sizeof(LineDesc);
    out[3] = sizeof(BoardDesc);
    out[4] = sizeof(Params);
}
#endif
