# postflop-solver — agent guide

CFR poker solver. Its tests **run the solver**: a raw `cargo test` can hang or pin
every core.

## Tests

- As an agent, run `just test-agent` or `just test-one <name>`, never raw `cargo test`.
  They cap cores and kill a hung run (`justfile`). The cap is deliberately not
  global: server, manual runs and benches stay at full power.
- Heavy `#[ignore]`d presets: `just test-heavy`, only on explicit request.
- New tests: kuhn/leduc-scale spots, few iterations. If it can't be cheap, `#[ignore]` it.
- Benches (`just bench`): long, full CPU, uncapped; run deliberately in the background.

## Node locking (strategy locking) — it EXISTS

Not the concurrency locks of `mutex_like.rs`. API: `src/game/interpreter.rs`,
`src/game/cursor.rs`; example `examples/node_locking.rs`; over HTTP: the
`postflop-solver-api` README.

- With locked nodes, `compute_exploitability` is relative to the restricted game.
- Isomorphic turn/river cards alias one node: lock via the representative cards of
  `available_actions()`, or the last write wins.
- Evaluating another solver's strategy: rustdoc of `src/profile.rs`. Dumps are GBs:
  run deliberately, full power, in the background.

## Discounts of the iterations

`DiscountParams::new` (CPU and GPU) decides how many iterations every solve takes. Before changing it
read `docs/discount-schedule.md`: how it was measured, and what was tried and discarded.

## GPU (`gpu` feature)

`gpu/*.cu` are the CUDA kernels and `src/game/gpu/` runs them. They must do the updates of
`src/solver.rs` in the same order: change both together.

- After changing `gpu/*.cu` or `gpu/*.h`, commit the `gpu/kernels.fatbin` of `gpu/build.sh` (needs `nvcc`).
  NVIDIA documents that 12.8 to 13.0 can miscompile for Blackwell; the committed ones are of 13.5.
- Parity tests, without a GPU: `cargo test --features gpu-host --lib gpu::` with the caps of
  `just test-agent`. On a real one: the same with `PFS_TEST_GPU=1`. Run them on a real Blackwell
  after building the kernels again.
- Do not compare long solves number by number: rounding moves the setbacks of discounted CFR to
  another iteration. Compare half iterations, or averages over many flops (`examples/gpu_parity.rs`).

## Cross-repo consumers

Before changing the exposed surface, run from the workspace root:
`uv run tooling/workspace-index/impact.py postflop-solver`
