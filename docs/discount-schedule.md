# The discount schedule

Discounted CFR multiplies the sums of the previous iterations by a factor before it adds a new one.
How those factors change with the iteration `t` (from 0) decides how many iterations a solve takes.
`DiscountParams::new` in `src/solver.rs` is what the CPU and the GPU use. The games with a tournament
ICM or a bubble factor keep the original schedule, of the last column ([why](#with-icm-or-a-bubble-factor)):

| Sum | Factor | Original, for every game until December 2026 |
|---|---|---|
| positive regrets | `x / (x + 1)`, `x = (t - 1)^α`, `α = 1.1 + 0.9 · min(t / 300, 1)` | α = 1.5 |
| negative regrets | 0.5 up to `t = 30`, then `x / (x + 1)`, `x = t^0.4` | 0.5 always |
| strategy | `(u / (u + 1))^4`, where `u` counts from iteration 16, and from 0 before it | exponent 3, and `u` counts from the last power of 4 |

A strategy sum whose factor is zero starts again, so the average forgets the first 16 iterations. The
old schedule forgot everything at 16, 64, 256, 1024...: a solve that ended at iteration 310 had
averaged 54.

`solve_with_result` also measures the exploitability fewer times (`ExploitabilityChecks`): it costs
about as much as an iteration, and far from the target it only tells that the target is far.

## What it gains

Iterations on the GPU with compression, measured every 5, on 2026-12-31: two spots of GTOSolve Bench
(SB001 and SB003), single raised pots with one bet size (srp) and with two (srp2), 3-bet pots with two
(3bp), and three small games. Old schedule, then new:

| Spot | to 0.5% of the pot | to 0.1% | to 0.05% |
|---|---|---|---|
| SB001 | 110, 95 | 305, 215 | 445, 375 |
| SB003 | 90, 85 | 215, 185 | 345, 275 |
| srp 8d6c3c | 125, 105 | 335, 230 | 505, 355 |
| srp AdJh4h | 110, 90 | 315, 205 | 455, 325 |
| srp KhQd4s | 130, 95 | 390, 245 | 580, 390 |
| srp 9s9h3d | 175, 130 | 420, 330 | over 600, over 700 |
| srp As7d2c | 125, 95 | 345, 220 | 540, 375 |
| srp JcTc5d | 115, 90 | 335, 210 | 580, 375 |
| srp 7h4h2h | 125, 95 | 325, 220 | 595, 365 |
| srp Qd6c5s | 130, 105 | 365, 250 | 560, 435 |
| 3bp KhTd3d | 95, 100 | 215, 185 | 340, 280 |
| 3bp Td9d6h | 155, 130 | 380, 295 | 535, 505 |
| 3bp AcKs8d | 120, 105 | 290, 220 | 395, 335 |
| 3bp 5d5c2h | 165, 170 | 425, 385 | over 600, 675 |
| 3bp QhJh9s | 135, 130 | 310, 270 | 425, 505 |
| 3bp 8s4d3s | 165, 130 | 375, 330 | 565, 590 |
| small JdTd9d | 80, 100 | 160, 195 | 355, 280 |
| small 6h5s5c | 100, 110 | 235, 230 | 325, 350 |
| small Qs7h2c | 105, 100 | 300, 230 | 415, 405 |
| srp2 Tc6d2h | 210, 155 | over 600, 365 | over 600, over 700 |

The geometric mean of the ratios is 0.87, 0.78 and 0.82. It is not better everywhere: on small games,
and on some 3-bet pots below 0.1%, it is the same or somewhat worse.

Without compression, on five turns and two flops, measured every 20 iterations, the means are 0.82 to
0.1%, 0.75 to 0.05%, 0.72 to 0.01% and 0.77 to 0.003%.

On a very small turn game (QhJd2h7c) it is behind between iterations 20 and 40 (1.0 to 1.5% against
0.6% at 40), and level from 80 on.

## With ICM or a bubble factor

There the two players can lose together, to the rest of the tournament, so the game is not zero-sum
and nothing guarantees that the average reaches an equilibrium. The new schedule stops improving too
soon on some of these games, above all with short ranges and a stack that is about to be eliminated:
on a flop with four players left it stayed between 0.14 and 0.17% of the pot from iteration 700 to
2000. The original one was below 0.1% at 700 and at 0.04% at 1000, although it had a setback to 0.6%
later. The cause is the slower forgetting of the negative regrets: with the factor 0.5 always, it goes on
improving.

Iterations on the CPU without compression, measured every 10 up to 600, on 2026-12-31. Original
schedule, then new. Two flops with short ranges and three turns; A, B and C are three tournaments:

| Spot | A, to 0.5% of the pot | to 0.1% | B, to 0.5% | to 0.1% | C, to 0.5% | to 0.1% |
|---|---|---|---|---|---|---|
| KsTc9s, short ranges | 110, 220 | 410, over 600 | 110, 130 | 400, 260 | 140, 250 | 450, over 600 |
| 8d6c3c, short ranges | 180, 390 | over 600 both | 160, 180 | 410, 410 | 160, 170 | 370, 600 |
| QhJh4c2d | 110, 120 | 230, 310 | 110, 110 | 250, 270 | 120, 140 | 360, over 600 |
| 9s7d2cKh | 110, 90 | 460, 290 | 100, 100 | 250, 230 | 110, 90 | 250, 230 |
| AhTh5d5c | 100, 90 | 220, 200 | 90, 90 | 240, 200 | 100, 90 | 240, 240 |

- A: stacks of 4000, 4000, 540 and 2500, for 50, 30 and 20.
- B: 5000, 4500 and 4000, for 50, 30 and 20.
- C: 4000, 8000, 300, 6000 and 2000, for 40, 30, 20 and 10.

With a bubble factor of 2.5 for both players, on the same five boards, the new schedule stops on one: on
KsTc9s it was at 0.22% after 400 iterations and at 0.31% after 600, and the original one at 0.12% after 400
and below 0.05% at 560. On 8d6c3c it is slower: 0.25% after 600, against 0.12%. With 1.6 and 1.2, and with
1.2 and 2.2, the ten games went on improving until they ended, after 400 to 600 iterations.

Rake also takes value from both players, but the new schedule goes on improving there, up to the 1600
iterations measured on six games: 5% with a cap of 0.15 pots, and 10% without a cap that matters. Neither
schedule is better on all of them, and the games with rake use the new one. With the root locked, on
three games without rake and one with it, both took about as many iterations, up to 400.

On those 15 ICM games, an α from 1.5 to 2.0 with the factor 0.5 for the negative regrets, γ = 4 and the
reset at 16 needed as many iterations as the original schedule (0.95 times to 0.1%). It is not worth
another schedule.

## What was tried and is not used

- **α = 1.3 always.** Good to 0.3%, but slower than an α that grows to reach 0.05% or less.
- **More resets of the average**, or one at 32. At 32, small turn games stood still at 2 or 3% between
  iterations 20 and 50.
- **Adding the strategy only every few iterations**, which saves memory traffic. The strategy of some
  nodes swings with a period of a few iterations, so the average of one in `k` is biased: srp KhQd4s
  went from about 390 to 600 iterations to 0.05%, and other patterns were worse. Doing it only in the
  first 64 iterations costs nothing and saves 1 to 3% of the time, which does not pay for the code.
- **Predictive variants (PCFR+, PDCFR+) and HS-DCFR.** Not measured here. Others did on real hold'em
  trees, where they need more iterations than a tuned DCFR to 0.1 or 0.3%, and the first ones need
  more memory.

## Where it comes from

The ideas are published by other solvers, and the constants above were chosen by measuring:

- a lower α, γ = 4 and one early reset: [OpenSolver](https://github.com/weston/OpenSolver), in
  `bench/dcfr_sweep.md` and `bench/where-the-time-goes.md`, which also forgets the negative regrets
  more slowly at the end;
- an α that grows: [GTOpen](https://github.com/MatthewPDingle/GTOpen), in `crates/solver/src/cfr.rs`.

No code was copied from them.

## If you change it

- The CPU and the GPU take the factors from the same function. The results of every solve change, and
  so do the times that somebody predicted from the number of iterations.
- The fixtures of `tests/support/web_case.rs` come from the web version of the original solver, stopped
  at 0.5% of the pot. Only the same iterations give the same numbers, so those tests run
  `solve_step_original`, with the old schedule.
- Measure to 0.1% and to 0.05% on many flops, and to 0.003% without compression: a schedule that is
  faster to 0.5% can be slower to the rest.
- Measure games with ICM, a bubble factor, rake and locked nodes too, and past the target: one that
  stops improving looks good until then.
