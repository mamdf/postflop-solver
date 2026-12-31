# postflop-solver

> [!IMPORTANT]
> **As of October 2023, I have started developing a poker solver as a business and have decided to suspend development of this open-source project. See [this issue] for more information.**

[this issue]: https://github.com/b-inary/postflop-solver/issues/46

---

An open-source postflop solver library written in Rust

Documentation: https://b-inary.github.io/postflop_solver/postflop_solver/

**Related repositories**
- Web app (WASM Postflop): https://github.com/b-inary/wasm-postflop
- Desktop app (Desktop Postflop): https://github.com/b-inary/desktop-postflop

**Fork notes:**
This fork adds experimental tournament-oriented utilities on top of
`b-inary/postflop-solver`, including bubble-factor terminal payoff scaling and
runtime tournament ICM terminal utility precomputation. The bubble-factor work
is related to prior work in `null22277/postflop-solver`, and the ICM approach is
related to `null22277/icm-calculator`; the implementation here is integrated
directly into the postflop game tree rather than using the standalone calculator
as a crate dependency.

**Note:**
The primary purpose of this library is to serve as a backend engine for the GUI applications ([WASM Postflop] and [Desktop Postflop]).
The direct use of this library by the users/developers is not a critical purpose by design.
Therefore, breaking changes are often made without version changes.
See [CHANGES.md](CHANGES.md) for details about breaking changes.

[WASM Postflop]: https://github.com/b-inary/wasm-postflop
[Desktop Postflop]: https://github.com/b-inary/desktop-postflop

## Usage

- `Cargo.toml`

```toml
[dependencies]
postflop-solver = { git = "https://github.com/mamdf/postflop-solver" }
```

- Examples

You can find examples in the [examples](examples) directory.

If you have cloned this repository, you can run the example with the following command:

```sh
$ cargo run --release --example basic
```

- Compact solution save

`save_solution`/`load_solution` (with `SaveOptions`/`LoadOptions`) wrap the file
primitives to save a solved game as a small, fully navigable artifact and reload it
without re-solving. See [docs/compact-solution.md](docs/compact-solution.md) and the
[`compact_solution`](examples/compact_solution.rs) example. Benchmarks:
`cargo bench --bench compact_save --features zstd`.

## Implementation details

- **Algorithm**: The solver uses the state-of-the-art [Discounted CFR] algorithm.
  Its α and β change with the iterations, γ is 4.0 instead of the 2.0 recommended in the original paper,
  and the cumulative strategy starts again at iteration 16. The games with a tournament ICM or a bubble
  factor use the discounts of the original solver. [Why](docs/discount-schedule.md).
- **Performance**: The solver engine is highly optimized for performance with maintainable code.
  The engine supports multithreading by default, and it takes full advantage of unsafe Rust in hot spots.
  The developer reviews the assembly output from the compiler and ensures that SIMD instructions are used as much as possible.
  Combined with the algorithm described above, the performance surpasses paid solvers such as PioSOLVER and GTO+.
- **Isomorphism**: The solver does not perform any abstraction.
  However, isomorphic chances (turn and river deals) are combined into one
  (unless built with `PostFlopGame::with_config_isomorphism(.., false)`, which cannot be saved).
  For example, if the flop is monotone, the three non-dealt suits are isomorphic, allowing us to skip the calculation for two of the three suits.
- **Precision**: 32-bit floating-point numbers are used in most places.
  When calculating summations, temporary values use 64-bit floating-point numbers.
  There is also a compression option where each game node stores the values by 16-bit integers with a single 32-bit floating-point scaling factor.
- **Memory limit**: A game that needs more memory than the system has available is refused instead of
  leaving the machine without memory. `set_memory_limit` changes the limit.
- **Bunching effect**: At the time of writing, this is the only implementation that can handle the bunching effect.
  It supports up to four folded players (6-max game).
  The implementation correctly counts the number of card combinations and does not rely on heuristics such as manipulating the probability distribution of the deck.
  Note, however, that enabling the bunching effect increases the time complexity of the evaluation at the terminal nodes and slows down the computation significantly.

[Discounted CFR]: https://arxiv.org/abs/1809.04040

## Crate features

- `bincode`: Uses [bincode] crate (2.0.0-rc.3) to serialize and deserialize the `PostFlopGame` struct.
  This feature is required to save and load the game tree.
  Enabled by default.
- `custom-alloc`: Uses custom memory allocator in solving process (only available in nightly Rust).
  It significantly reduces the number of calls of the default allocator, so it is recommended to use this feature when the default allocator is not so efficient.
  Note that this feature assumes that, at most, only one instance of `PostFlopGame` is available when solving in a program.
  Disabled by default.
- `gpu`: Solves on an NVIDIA GPU: RTX 50 with driver 580 or newer, or RTX 30 and 40 with a driver of
  CUDA 13.5 or newer.
  The driver is opened at run time, so the program also runs without it.
  See [GPU](#gpu).
  Disabled by default.
- `rayon`: Uses [rayon] crate for parallelization.
  Enabled by default.
- `zstd`: Uses [zstd] crate to compress and decompress the game tree.
  This feature is required to save and load the game tree with compression.
  Disabled by default.

[bincode]: https://github.com/bincode-org/bincode
[rayon]: https://github.com/rayon-rs/rayon
[zstd]: https://github.com/gyscos/zstd-rs

## GPU

`gpu::solve_with_result_gpu` is `solve_with_result` on the GPU, and `gpu::GpuSolver` gives the
iterations one by one; its `finalize` ends the solve with the final values of the GPU. They do the
updates of the CPU solver in the same order, so they reach the same strategy up to rounding: with or
without compression, and with ICM, rake, bubble factors and locked nodes. Milliseconds per iteration
with compression, on two machines:

| Spot of `gpu_bench` | Game on the CPU | Ryzen 5 5600X | RTX 5060 Ti | Xeon 6975P-C, 8 threads | RTX PRO 4500 Blackwell |
|---|---|---|---|---|---|
| `full`: flop, whole ranges | 2.44 GiB | 749 | 18.9 | 715 | 12.6 |
| `srp`: flop, single raised pot | 4.10 GiB | 1229 | 35.2 | 1178 | 24.0 |
| `medium`: flop, short ranges | 32 MiB | 8.3 | 0.46 | 7.2 | 0.37 |
| `turn` | under 5 MiB | 0.13 | 0.08 | 0.16 | 0.11 |
| `river` | under 5 MiB | 0.005 | 0.043 | 0.005 | 0.067 |

- `full` and `srp` on the RTX 5060 Ti are of 2026-12-31. So is the column of the RTX PRO 4500, but from
  before the GPU stored one action less of the average, which made the iterations of the RTX 5060 Ti
  4 to 12% shorter. The rest is older.
- Besides the iterations, a solve on the RTX 5060 Ti takes about 0.45 s in `full`, 0.7 s in `srp` and
  0.02 s in `medium`, most of it to store the strategy and the values in the game.
- A small game is faster on the CPU, and starting the GPU takes some 0.15 s more. In a program that
  solves again and again, `gpu::set_gpu_idle_time` leaves it open for the next solve.
- The game must fit in the memory of the GPU, where it takes about the same as on the CPU, or some 20%
  less with compression: `gpu::vram_required` tells how much. `GpuConfig` limits it, and leaves 1 GiB
  free by default.
- Not on the GPU: the bunching effect, trees that are not the same on every turn or river
  (`remove_lines`), and, when somebody can be all-in before the river, locks that play the suits
  merged by isomorphism in different ways. They give an error and leave the game ready for the CPU.
- Neither the CPU nor the GPU solves such locks well, with all-ins or without, and they do not tell:
  the strategies and the exploitability are wrong. For them, build the game with
  `with_config_isomorphism(.., false)`, which merges no suits and works on both.
- Measure your GPU: `cargo run --release --features gpu --example gpu_bench`. Compare the results
  with the CPU on random flops: `cargo run --release --features gpu --example gpu_parity`. Time whole
  solves, on either, of the two flops of GTOSolve Bench and of `srp` and `full`: the
  [`solve_bench`](examples/solve_bench.rs) example.
- The kernels are compiled already (`gpu/kernels.fatbin`): machine code for Blackwell, and for older
  GPUs an intermediate code that the driver compiles the first time, in some seconds. After changing
  `gpu/*.cu` or `gpu/*.h`, run `gpu/build.sh`, which needs `nvcc`.
- Two long solves do not go step by step together: discounted CFR has sudden setbacks (the
  exploitability jumps and then falls again), and the rounding decides at which iteration. Over 60
  random flops, the exploitability after 200 iterations was on average 0.99 times that of the CPU, and
  the EV differed by 0.001% of the pot at most. After 1000 iterations of the discounts of before, the
  median was 0.98 with compression (86 flops) and 1.00 without (40 flops), and both had about as many
  setbacks, some of them of 10 times or more.
- `cargo test --features gpu-host --lib gpu::` compiles the kernels for the CPU and compares every half
  iteration with the CPU solver. With `PFS_TEST_GPU=1` it uses the GPU.

## License

Copyright (C) 2022 Wataru Inariba

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License along with this program.  If not, see <https://www.gnu.org/licenses/>.
