// Discounted CFR over one street at a time. The host (`src/game/gpu/engine.rs`) launches, per traverser:
//   chance_fwd   reach at the roots of a street, from the parent street
//   fwd_*        opponent nodes, one level per launch: reach of the children, and the values of
//                the actions that end the hand
//   own_*        traverser nodes, one level per launch, deepest first: values and update
//   chance_bwd   values of the chance nodes of the parent street
// Each block handles one (node, board) pair and each thread four hands of it.
//
// Reach sums are 32-bit fixed point: additions are exact modulo 2^32, so the card-removal
// subtractions lose nothing and the result does not depend on the order of the sums.
#include "bsp.h"

#define SCAN_TMP 32

// Shared memory of a block, in words. `shared_words` in `src/game/gpu/engine.rs` must match.
struct Shared {
    u32 *x, *f, *p, *s, *cb, *cf, *t0, *t1;
    METHOD Shared(u32* m, u32 so) {
        x = m;                       // reach that goes to showdown (own nodes: also to a fold)
        f = x + so + 4;              // reach that folds (opponent nodes)
        p = f + so + 4;              // prefix sums by strength
        s = p + so + 4;              // prefix sums of the per-card lists
        cb = s + 2 * so + 4;         // `s` at the beginning of each card
        cf = cb + PFS_CARDS + 1;     // folding reach per card, and its total
        t0 = cf + PFS_CARDS + 1;
        t1 = t0 + 2 * SCAN_TMP;
    }
};

FN float fixed_scale(float sum) { return sum > 0.f ? 2147483648.f / sum : 0.f; }
FN u32 to_fixed(float v, float k) { return trunc_u(v * k + 0.5f); }

FN const float* lock_row(const Params& p, const NodeDesc& nd, u32 board) {
    if (nd.lock < 0) return nullptr;
    u64 row = ptr<u64>(p.lock_index)[(u64)nd.lock * p.total_boards + board];
    return row == ~0ull ? nullptr : ptr<float>(p.lock_data) + row;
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

// Prefix sums of `sh.x` by strength and by card. `x` must be written and synchronised.
FN void showdown_scan(const Params& p, u32 tab, Shared& sh, LV<u4>& pl, LV<u32>& psum,
                      LV<u32>& ptot, u32 threads) {
    const u32 so = p.so;
    const u16* list = ptr<u16>(p.list_opp) + (u64)tab * 2 * so;
    const u16* start = ptr<u16>(p.start_opp) + (u64)tab * (PFS_CARDS + 1);
    LV<u4> s0, s1;
    LV<u32> ssum, poff, soff, stot;
    PAR(t) {
        u32 run = 0;
        if (8 * t < 2 * so) {
            s4 a = load_s4(list + 8 * t), b = load_s4(list + 8 * t + 4);
            for (int k = 0; k < 4; k++) { s0[t].v[k] = run; run += sh.x[a.v[k]]; }
            for (int k = 0; k < 4; k++) { s1[t].v[k] = run; run += sh.x[b.v[k]]; }
        }
        ssum[t] = run;
    }
    block_scan(psum, poff, ptot, sh.t0, threads);
    block_scan(ssum, soff, stot, sh.t1, threads);
    PAR(t) {
        if (4 * t < so) {
            u4 a = pl[t], b = s0[t], c = s1[t];
            for (int k = 0; k < 4; k++) {
                a.v[k] += poff[t];
                b.v[k] += soff[t];
                c.v[k] += soff[t];
            }
            store_u4(sh.p + 4 * t, a);
            store_u4(sh.s + 8 * t, b);
            store_u4(sh.s + 8 * t + 4, c);
        }
        if (t == 0) {
            sh.p[so] = ptot[t];
            sh.s[2 * so] = stot[t];
        }
    }
    SYNC;
    PAR(t) {
        for (u32 c = t; c < PFS_CARDS + 1; c += threads) sh.cb[c] = sh.s[start[c]];
    }
    SYNC;
}

struct Hands {
    u4 cards, lohi, pa, pb;
};

FN Hands load_hands(const Params& p, u32 tab, u32 t, bool river) {
    Hands h;
    const u32 sp = p.sp;
    h.cards = load_u4(ptr<u32>(p.cards_own) + (u64)tab * sp + 4 * t);
    if (river) {
        h.lohi = load_u4(ptr<u32>(p.lohi_own) + (u64)tab * sp + 4 * t);
        const u32* pos = ptr<u32>(p.pos_own) + (u64)tab * 2 * sp + 4 * t;
        h.pa = load_u4(pos);
        h.pb = load_u4(pos + sp);
    }
    return h;
}

// Showdown value of hand `k`, and its fold value from the same reach when `af` is not zero.
FN void showdown_value(const Shared& sh, const Hands& h, int k, u32 total, float ik,
                       const NodeDesc& nd, bool fold, float& sd, float& fd) {
    const u32 c = h.cards.v[k], same = c & 0xffff, c1 = (c >> 16) & 0xff, c2 = c >> 24;
    const u32 lo = h.lohi.v[k] & 0xffff, hi = h.lohi.v[k] >> 16;
    const u32 a = h.pa.v[k], b = h.pb.v[k];
    const u32 b1 = sh.cb[c1], e1 = sh.cb[c1 + 1], b2 = sh.cb[c2], e2 = sh.cb[c2 + 1];
    const u32 win = sh.p[lo] - (sh.s[a & 0xffff] - b1) - (sh.s[b & 0xffff] - b2);
    const u32 lose = (total - sh.p[hi]) - (e1 - sh.s[a >> 16]) - (e2 - sh.s[b >> 16]);
    sd = nd.aw * ik * to_f(win) + nd.al * ik * to_f(lose);
    fd = 0.f;
    if (fold || nd.at != 0.f) {
        const u32 all = total - (e1 - b1) - (e2 - b2) + sh.x[same];
        if (nd.at != 0.f) sd += nd.at * ik * to_f(all - win - lose);
        if (fold) fd = nd.af * ik * to_f(all);
    }
}

FN float fold_value(const u32* reach, const u32* per_card, u32 c, float payoff) {
    const u32 same = c & 0xffff, c1 = (c >> 16) & 0xff, c2 = c >> 24;
    return payoff * to_f(per_card[PFS_CARDS] - per_card[c1] - per_card[c2] + reach[same]);
}

// ---------------------------------------------------------------------------------------------

template <bool F32, bool AVG, bool RIVER>
FN void forward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc nd = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const BoardDesc bd = ptr<BoardDesc>(p.boards)[p.board0 + b];
    const u32 na = nd.na;
    const float* rin = ptr<float>(p.reach) + ((u64)(nd.reach - p.slot0r) * p.n_boards + b) * so;
    const u64 weights = AVG ? p.strat : p.regret;
    const u64 at = nd.store + (u64)(p.board0 + b) * na * so;
    const float* lock = lock_row(p, nd, p.board0 + b);
    const ActDesc* acts = ptr<ActDesc>(p.acts) + nd.act;
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    Shared sh(mem, so);

    LV<f4> r;
    LV<float> part, sum;
    LV<u4> pl;
    LV<u32> psum, ptot;
    PAR(t) {
        r[t] = 4 * t < so ? load_f4(rin + 4 * t) : zero_f4();
        part[t] = r[t].v[0] + r[t].v[1] + r[t].v[2] + r[t].v[3];
        if (has_fold)
            for (u32 c = t; c < PFS_CARDS + 1; c += threads) sh.cf[c] = 0;
        if (t == 0) sh.x[so] = sh.f[so] = 0;
    }
    if (has_sd || has_fold) block_sum(part, sum, reinterpret_cast<float*>(sh.t0), threads);

    PAR(t) {
        psum[t] = 0;
        if (4 * t < so) {
            f4 den = zero_f4();
            for (u32 a = 0; a < na; a++) {
                f4 w = load_weights<F32, AVG>(weights, at + a * so + 4 * t);
                for (int k = 0; k < 4; k++) den.v[k] += w.v[k];
            }
            f4 inv;
            for (int k = 0; k < 4; k++) inv.v[k] = den.v[k] > 0.f ? 1.f / den.v[k] : 0.f;
            const float dflt = 1.f / (float)na;
            const float kf = (has_sd || has_fold) ? fixed_scale(sum[t]) : 0.f;
            for (u32 a = 0; a < na; a++) {
                f4 w = load_weights<F32, AVG>(weights, at + a * so + 4 * t);
                f4 q;
                for (int k = 0; k < 4; k++) q.v[k] = den.v[k] > 0.f ? w.v[k] * inv.v[k] : dflt;
                if (lock) {
                    f4 l = load_f4(lock + a * so + 4 * t);
                    for (int k = 0; k < 4; k++)
                        if (l.v[k] >= 0.f) q.v[k] = l.v[k];
                }
                for (int k = 0; k < 4; k++) q.v[k] *= r[t].v[k];
                const ActDesc ac = acts[a];
                if (ac.kind == ACT_CHILD) {
                    store_f4(mptr<float>(p.reach) +
                                 ((u64)(ac.a - p.slot0r) * p.n_boards + b) * so + 4 * t,
                             q);
                } else {
                    u4 x;
                    for (int k = 0; k < 4; k++) x.v[k] = to_fixed(q.v[k], kf);
                    if (ac.kind == ACT_FOLD) {
                        store_u4(sh.f + 4 * t, x);
                        u4 c = load_u4(ptr<u32>(p.cards_opp) + (u64)bd.tab * so + 4 * t);
                        for (int k = 0; k < 4; k++) {
                            shared_add(sh.cf + ((c.v[k] >> 16) & 0xff), x.v[k]);
                            shared_add(sh.cf + (c.v[k] >> 24), x.v[k]);
                        }
                        shared_add(sh.cf + PFS_CARDS, x.v[0] + x.v[1] + x.v[2] + x.v[3]);
                    } else {
                        store_u4(sh.x + 4 * t, x);
                        u32 run = 0;
                        for (int k = 0; k < 4; k++) { pl[t].v[k] = run; run += x.v[k]; }
                        psum[t] = run;
                    }
                }
            }
        }
    }
    if (!has_sd && !has_fold) return;
    SYNC;
    if (has_sd) showdown_scan(p, bd.tab, sh, pl, psum, ptot, threads);

    float* out = mptr<float>(p.cfv) + ((u64)(nd.cfv - p.slot0c) * p.n_boards + b) * sp;
    const u32 n = bd.n[p.flags & 1];
    PAR(t) {
        if (4 * t < sp) {
            const float kf = fixed_scale(sum[t]), ik = kf > 0.f ? 1.f / kf : 0.f;
            Hands h = load_hands(p, bd.tab, t, has_sd);
            f4 v;
            for (int k = 0; k < 4; k++) {
                float sd = 0.f, fd = 0.f;
                if (4 * t + k < n) {
                    if (has_sd) showdown_value(sh, h, k, ptot[t], ik, nd, false, sd, fd);
                    if (has_fold) fd = fold_value(sh.f, sh.cf, h.cards.v[k], nd.af * ik);
                }
                v.v[k] = sd + fd;
            }
            store_f4(out + 4 * t, v);
        }
    }
}

// ---------------------------------------------------------------------------------------------

enum { M_SOLVE = 0, M_EV = 1, M_BEST = 2 };

// Actions of the traverser with at most `AM` of them, so that the loops unroll.
template <bool F32, int MODE, int AM>
FN void own_actions(const Params& p, const NodeDesc& nd, u32 b, LV<f4>& sdv, LV<f4>& fdv,
                    u32 threads) {
    const u32 na = nd.na, sp = p.sp, board = p.board0 + b;
    const u64 at = nd.store + (u64)board * na * sp;
    const u32 chunks = (sp + PFS_CHUNK - 1) / PFS_CHUNK;
    const u64 scale_at = nd.scale + (u64)board * chunks;
    const float* lock = lock_row(p, nd, board);
    const ActDesc* acts = ptr<ActDesc>(p.acts) + nd.act;
    const u32* slots = ptr<u32>(p.slots);
    float* out = mptr<float>(p.cfv) + ((u64)(nd.cfv - p.slot0c) * p.n_boards + b) * sp;
    const bool update = MODE == M_SOLVE && na > 1;

    struct Acts { f4 a[AM]; };
    LV<Acts> regret, strat;
    LV<float> rmax, smax;

    PAR(t) {
        rmax[t] = smax[t] = 0.f;
        if (4 * t < sp) {
            f4 cfv[AM], w[AM], den = zero_f4();
            s4 oldr[AM];
            for (u32 a = 0; a < AM; a++) {
                if (a >= na) continue;
                const ActDesc ac = acts[a];
                if (ac.kind == ACT_CHILD) {
                    f4 v = zero_f4();
                    for (u32 i = 0; i < ac.b; i++) {
                        const u32 slot = slots[ac.a + i];
                        f4 x = load_f4(ptr<float>(p.cfv) +
                                       ((u64)(slot - p.slot0c) * p.n_boards + b) * sp + 4 * t);
                        for (int k = 0; k < 4; k++) v.v[k] += x.v[k];
                    }
                    cfv[a] = v;
                } else {
                    cfv[a] = ac.kind == ACT_FOLD ? fdv[t] : sdv[t];
                }
                if (MODE == M_SOLVE && !F32) {
                    // The raw regrets are needed again for the update.
                    oldr[a] = load_s4(ptr<u16>(p.regret) + at + a * sp + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        i16 x = (i16)oldr[a].v[k];
                        w[a].v[k] = (float)(x > 0 ? x : 0);
                    }
                } else if (MODE != M_BEST && !(nd.flags & NODE_NO_STORE)) {
                    w[a] = MODE == M_SOLVE
                               ? load_weights<F32, false>(p.regret, at + a * sp + 4 * t)
                               : load_weights<F32, true>(p.strat, at + a * sp + 4 * t);
                } else {
                    w[a] = zero_f4();
                }
                for (int k = 0; k < 4; k++) den.v[k] += w[a].v[k];
            }

            f4 v = zero_f4(), l[AM];
            if (MODE == M_BEST) {
                for (u32 a = 0; a < AM; a++) {
                    if (a >= na) continue;
                    if (lock) l[a] = load_f4(lock + a * sp + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        const float c = cfv[a].v[k];
                        const bool fixed = lock && l[a].v[k] >= 0.f;
                        if (a == 0) v.v[k] = fixed ? c * l[a].v[k] : c;
                        else v.v[k] = fixed ? v.v[k] + c * l[a].v[k] : fmaxf_(v.v[k], c);
                    }
                }
            } else {
                f4 inv;
                const float dflt = 1.f / (float)na;
                for (int k = 0; k < 4; k++) inv.v[k] = den.v[k] > 0.f ? 1.f / den.v[k] : 0.f;
                for (u32 a = 0; a < AM; a++) {
                    if (a >= na) continue;
                    if (lock) l[a] = load_f4(lock + a * sp + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        const float x = w[a].v[k];
                        float q = den.v[k] > 0.f ? x * inv.v[k] : dflt;
                        // A pure strategy must be exactly 1: its regret is then exactly 0, and
                        // the discount of the first iterations makes the sign of a rounding
                        // error choose the next strategy.
                        if (x == den.v[k] && x > 0.f) q = 1.f;
                        if (lock && l[a].v[k] >= 0.f) q = l[a].v[k];
                        w[a].v[k] = q;
                        v.v[k] += q * cfv[a].v[k];
                    }
                }
            }
            store_f4(out + 4 * t, v);

            if (update && F32) {
                float* rp = mptr<float>(p.regret) + at + 4 * t;
                float* sp_ = mptr<float>(p.strat) + at + 4 * t;
                for (u32 a = 0; a < AM; a++) {
                    if (a >= na) continue;
                    f4 r = load_f4(rp + a * sp), s = load_f4(sp_ + a * sp);
                    for (int k = 0; k < 4; k++) {
                        s.v[k] = s.v[k] * p.gamma + w[a].v[k];
                        r.v[k] = r.v[k] * (r.v[k] >= 0.f ? p.alpha : p.beta) + cfv[a].v[k] - v.v[k];
                    }
                    store_f4(rp + a * sp, r);
                    store_f4(sp_ + a * sp, s);
                }
            }
            if (update && !F32) {
                const u32 c = t / 32;
                const float ds = p.gamma * ptr<float>(p.sscale)[scale_at + c] * (1.f / 65535.f);
                const float dr = ptr<float>(p.rscale)[scale_at + c] * (1.f / 32767.f);
                const float da = p.alpha * dr, db = p.beta * dr;
                float rm = 0.f, sm = 0.f;
                for (u32 a = 0; a < AM; a++) {
                    if (a >= na) continue;
                    s4 olds = load_s4(ptr<u16>(p.strat) + at + a * sp + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        const float x = (float)(i16)oldr[a].v[k];
                        float s = w[a].v[k] + (float)olds.v[k] * ds;
                        float r = cfv[a].v[k] + x * (x >= 0.f ? da : db) - v.v[k];
                        if (lock && l[a].v[k] >= 0.f) s = r = 0.f;
                        strat[t].a[a].v[k] = s;
                        regret[t].a[a].v[k] = r;
                        sm = fmaxf_(sm, s);
                        rm = fmaxf_(rm, fabsf_(r));
                    }
                }
                rmax[t] = rm;
                smax[t] = sm;
            }
            if (MODE == M_EV && p.save && !(nd.flags & NODE_NO_STORE)) {
                float rm = 0.f;
                for (u32 a = 0; a < AM; a++) {
                    if (a >= na) continue;
                    if (F32) {
                        store_f4(mptr<float>(p.regret) + at + a * sp + 4 * t, cfv[a]);
                    } else {
                        regret[t].a[a] = cfv[a];
                        for (int k = 0; k < 4; k++) rm = fmaxf_(rm, fabsf_(cfv[a].v[k]));
                    }
                }
                rmax[t] = rm;
            }
        }
    }
    const bool save = MODE == M_EV && p.save && !(nd.flags & NODE_NO_STORE);
    if (F32 || !(update || save)) return;

    warp_max(rmax, threads);
    if (update) warp_max(smax, threads);
    PAR(t) {
        if (4 * t < sp) {
            const u32 c = t / 32;
            const float er = rmax[t] > 0.f ? 32767.f / rmax[t] : 0.f;
            const float es = smax[t] > 0.f ? 65535.f / smax[t] : 0.f;
            if (t % 32 == 0) {
                mptr<float>(p.rscale)[scale_at + c] = rmax[t];
                if (update) mptr<float>(p.sscale)[scale_at + c] = smax[t];
            }
            for (u32 a = 0; a < AM; a++) {
                if (a >= na) continue;
                s4 r, s;
                for (int k = 0; k < 4; k++) {
                    int x = round_i(regret[t].a[a].v[k] * er);
                    r.v[k] = (u16)(i16)(x > 32767 ? 32767 : x < -32767 ? -32767 : x);
                    if (update) {
                        int y = trunc_i(strat[t].a[a].v[k] * es + 0.49999997f);
                        s.v[k] = (u16)(y > 65535 ? 65535 : y);
                    }
                }
                store_s4(mptr<u16>(p.regret) + at + a * sp + 4 * t, r);
                if (update) store_s4(mptr<u16>(p.strat) + at + a * sp + 4 * t, s);
            }
        }
    }
}

template <bool F32, int MODE, bool RIVER>
FN void own(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, sp = p.sp;
    const NodeDesc nd = ptr<NodeDesc>(p.nodes)[p.node0 + block % p.n_nodes];
    const BoardDesc bd = ptr<BoardDesc>(p.boards)[p.board0 + b];
    const bool has_sd = RIVER && (nd.flags & NODE_SHOWDOWN), has_fold = nd.flags & NODE_FOLD;
    LV<f4> sdv, fdv;

    if (has_sd || has_fold) {
        const float* rin =
            ptr<float>(p.reach) + ((u64)(nd.reach - p.slot0r) * p.n_boards + b) * so;
        Shared sh(mem, so);
        LV<f4> r;
        LV<float> part, sum;
        LV<u4> pl;
        LV<u32> psum, ptot;
        PAR(t) {
            r[t] = 4 * t < so ? load_f4(rin + 4 * t) : zero_f4();
            part[t] = r[t].v[0] + r[t].v[1] + r[t].v[2] + r[t].v[3];
            if (!has_sd)
                for (u32 c = t; c < PFS_CARDS + 1; c += threads) sh.cf[c] = 0;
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
                if (!has_sd) {
                    u4 c = load_u4(ptr<u32>(p.cards_opp) + (u64)bd.tab * so + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        shared_add(sh.cf + ((c.v[k] >> 16) & 0xff), x.v[k]);
                        shared_add(sh.cf + (c.v[k] >> 24), x.v[k]);
                    }
                    shared_add(sh.cf + PFS_CARDS, run);
                }
            }
        }
        SYNC;
        if (has_sd) showdown_scan(p, bd.tab, sh, pl, psum, ptot, threads);
        const u32 n = bd.n[p.flags & 1];
        PAR(t) {
            sdv[t] = fdv[t] = zero_f4();
            if (4 * t < sp) {
                const float kf = fixed_scale(sum[t]), ik = kf > 0.f ? 1.f / kf : 0.f;
                Hands h = load_hands(p, bd.tab, t, has_sd);
                for (int k = 0; k < 4; k++) {
                    if (4 * t + k >= n) continue;
                    if (has_sd)
                        showdown_value(sh, h, k, ptot[t], ik, nd, has_fold, sdv[t].v[k],
                                       fdv[t].v[k]);
                    else
                        fdv[t].v[k] = fold_value(sh.x, sh.cf, h.cards.v[k], nd.af * ik);
                }
            }
        }
    }

    if (nd.na <= 2) own_actions<F32, MODE, 2>(p, nd, b, sdv, fdv, threads);
    else if (nd.na <= 3) own_actions<F32, MODE, 3>(p, nd, b, sdv, fdv, threads);
    else if (nd.na <= 4) own_actions<F32, MODE, 4>(p, nd, b, sdv, fdv, threads);
    else if (nd.na <= 6) own_actions<F32, MODE, 6>(p, nd, b, sdv, fdv, threads);
    else own_actions<F32, MODE, PFS_MAX_ACTIONS>(p, nd, b, sdv, fdv, threads);
}

// ---------------------------------------------------------------------------------------------

FN void chance_forward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 b = block / p.n_nodes, so = p.so, uso = p.up_so;
    const LineDesc ln = ptr<LineDesc>(p.lines)[p.node0 + block % p.n_nodes];
    const u32 board = p.board0 + b, parent = ptr<BoardDesc>(p.boards)[board].parent;
    const float* up = ptr<float>(p.up_reach) + ((u64)ln.up_reach * p.up_boards + parent) * uso;
    float* out = mptr<float>(p.reach) + ((u64)(ln.reach - p.slot0r) * p.n_boards + b) * so;
    const u16* idx = ptr<u16>(p.gather) + (u64)board * so;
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

// Children whose values are held in shared memory at the same time.
#define PFS_GROUP 6

FN void chance_backward(const Params& p, u32 block, u32 threads, u32* mem) {
    const u32 pb = p.pboard0 + block / p.n_nodes, sp = p.sp, usp = p.up_sp;
    const LineDesc ln = ptr<LineDesc>(p.lines)[p.node0 + block % p.n_nodes];
    const u32* slots = ptr<u32>(p.slots) + ln.slots;
    const u32* child = ptr<u32>(p.back_board) + (u64)pb * p.n_cards;
    const u16* back = ptr<u16>(p.back) + (u64)pb * p.n_cards * usp;
    float* out = mptr<float>(p.up_cfv) + ((u64)ln.up_cfv * p.up_boards + pb) * usp;
    float* tmp = reinterpret_cast<float*>(mem);
    LV<f4> s, c;
    PAR(t) {
        s[t] = c[t] = zero_f4();
        if (t == 0)
            for (u32 g = 0; g < PFS_GROUP; g++) tmp[g * (sp + 4) + sp] = 0.f;
    }
    for (u32 first = 0; first < p.n_cards; first += PFS_GROUP) {
        SYNC;
        PAR(t) {
            if (4 * t < sp) {
                for (u32 g = 0; g < PFS_GROUP; g++) {
                    if (first + g >= p.n_cards || child[first + g] == PFS_NONE) continue;
                    f4 v = zero_f4();
                    for (u32 i = 0; i < ln.nslots; i++) {
                        f4 x = load_f4(ptr<float>(p.cfv) +
                                       ((u64)(slots[i] - p.slot0c) * p.n_boards +
                                        (child[first + g] - p.board0)) * sp + 4 * t);
                        for (int k = 0; k < 4; k++) v.v[k] += x.v[k];
                    }
                    store_f4(tmp + g * (sp + 4) + 4 * t, v);
                }
            }
        }
        SYNC;
        PAR(t) {
            if (4 * t < usp) {
                for (u32 g = 0; g < PFS_GROUP; g++) {
                    if (first + g >= p.n_cards || child[first + g] == PFS_NONE) continue;
                    s4 i = load_s4(back + (first + g) * usp + 4 * t);
                    for (int k = 0; k < 4; k++) {
                        // compensated sum
                        const float y = tmp[g * (sp + 4) + i.v[k]] - c[t].v[k];
                        const float z = s[t].v[k] + y;
                        c[t].v[k] = (z - s[t].v[k]) - y;
                        s[t].v[k] = z;
                    }
                }
            }
        }
    }
    PAR(t) {
        if (4 * t < usp) store_f4(out + 4 * t, s[t]);
    }
}

// ---------------------------------------------------------------------------------------------

// The names are listed in `KERNELS` of `src/game/gpu/abi.rs`, in this order.
KERNEL(chance_fwd, (chance_forward))
KERNEL(chance_bwd, (chance_backward))
KERNEL(fwd_i16, (forward<false, false, false>))
KERNEL(fwd_i16_river, (forward<false, false, true>))
KERNEL(fwd_f32, (forward<true, false, false>))
KERNEL(fwd_f32_river, (forward<true, false, true>))
KERNEL(fwd_avg_i16, (forward<false, true, false>))
KERNEL(fwd_avg_i16_river, (forward<false, true, true>))
KERNEL(fwd_avg_f32, (forward<true, true, false>))
KERNEL(fwd_avg_f32_river, (forward<true, true, true>))
KERNEL(own_solve_i16, (own<false, M_SOLVE, false>))
KERNEL(own_solve_i16_river, (own<false, M_SOLVE, true>))
KERNEL(own_solve_f32, (own<true, M_SOLVE, false>))
KERNEL(own_solve_f32_river, (own<true, M_SOLVE, true>))
KERNEL(own_ev_i16, (own<false, M_EV, false>))
KERNEL(own_ev_i16_river, (own<false, M_EV, true>))
KERNEL(own_ev_f32, (own<true, M_EV, false>))
KERNEL(own_ev_f32_river, (own<true, M_EV, true>))
KERNEL(own_best, (own<true, M_BEST, false>))
KERNEL(own_best_river, (own<true, M_BEST, true>))

#ifndef __CUDACC__
typedef void (*HostKernel)(const Params&, u32, u32, u32*);
static const HostKernel HOST_KERNELS[] = {
    chance_fwd, chance_bwd, fwd_i16, fwd_i16_river, fwd_f32, fwd_f32_river, fwd_avg_i16,
    fwd_avg_i16_river, fwd_avg_f32, fwd_avg_f32_river, own_solve_i16, own_solve_i16_river,
    own_solve_f32, own_solve_f32_river, own_ev_i16, own_ev_i16_river, own_ev_f32,
    own_ev_f32_river, own_best, own_best_river,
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
