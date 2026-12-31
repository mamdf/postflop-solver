# List of breaking changes

## 2026-12-31

- The discounts of the iterations changed, on the CPU and on the GPU: a solve reaches 0.1% of the pot in about 22% fewer iterations, and gives slightly different strategies and values than before for the same target. The games with a tournament ICM or a bubble factor keep the discounts of before, because the new ones can stop improving too soon there. See `docs/discount-schedule.md`.
- `solve` and `solve_with_result` measure the exploitability fewer times while it is far from the target, still after a multiple of 10 iterations. A loop of `solve_step` that must stop at the same iteration uses the new `ExploitabilityChecks`.
- With compression, the GPU does not store the last action of the average strategy of each node: it is what the others leave. A game takes about 20% less GPU memory. `GpuSolver::load_state` then gives every hand the same weight, whatever its strategy sums add up to (the uniform strategy if it has none), and refuses a game whose locks are not those of the solver.

## 2026-12-30

- `PostFlopGame`: a game that does not fit in `memory_limit()` is refused. `with_config` and the methods that set a tournament ICM give an error, and `allocate_memory` panics; the new `try_allocate_memory` gives an error. By default the limit is the memory that the system has available; `set_memory_limit` changes it.
- `ActionTree::new`, `add_line`, `set_bunching_effect` and `evaluate_source` give an error too when they would go over it. The locks of a game count as its memory.
- Loading a saved game: the limit is `memory_limit()`, or `max_memory_usage` when it is lower, and the error text changed.

## 2026-06-02

- Saved game compatibility is broken because the serialized format now includes the runtime `TournamentIcmConfig` (so tournament-ICM solutions round-trip correctly through compact saves; the large terminal utilities are re-derived on load). The format version string was bumped, so files written by older versions must be re-solved.

## 2026-04-29

- `PostFlopGame`: runtime tournament ICM configuration is added through `TournamentIcmConfig` and precomputed terminal payout-delta utilities. This mode is not persisted by custom serialization yet and cannot currently be combined with rake or bubble-factor payoff scaling.
- `PostFlopGame`: solve result metadata and target exploitability scaling now account for payout-delta utility units when tournament ICM mode is enabled.

## 2026-04-28

- `TreeConfig`: new field `bubble_factor: [f64; 2]` is added. The default `[1.0, 1.0]` preserves chipEV behavior; values must be finite and positive.
- Saved game compatibility is broken because `TreeConfig` serialization changed.

## 2023-10-01

- `BetSizeCandidates` and `DonkSizeCandidates` are renamed to `BetSizeOptions` and `DonkSizeOptions`, respectively.

## 2023-02-23

- `available_actions()` method of `PostFlopGame` now returns `Vec<Action>` instead of `&[Action]`.

## 2022-12-13

- revert: `compute_exploitability` function is back, and `compute_mes_ev_average` function is removed.

## 2022-12-11

- `TreeConfig`: new fields `rake_rate` and `rake_cap` are added.
- real numbers in `BetSize` enum  and `TreeConfig` struct are now represented as `f64` instead of `f32`.
- `compute_exploitability` function is renamed to `compute_mes_ev_average`.

## 2022-12-07

- `PostFlopGame`:
  - `play`: now terminal actions can be played.
  - `is_terminal_action` method is removed and `is_terminal_node` method is added.
  - `expected_values` and `expected_values_detail` methods now take a `player` argument.

## 2022-12-02

- `ActionTree`: `new` constructor now takes a `TreeConfig` argument.
- `ActionTree`: `with_config` and `update_config` methods are removed.

## 2022-11-30

- `TreeConfig`: `merging_threshold` field is added.
- `PostFlopGame`: `private_hand_cards` method is renamed to `private_cards`.

## 2022-11-29

- struct `GameConfig` is split into `CardConfig` and `TreeConfig`.
- new struct `ActionTree` is added: takes `TreeConfig` for instantiation.
- now `PostFlopGame` takes `CardConfig` and `ActionTree` for instantiation.
- `add_all_in_threshold` and `force_all_in_threshold` are renamed to `add_allin_threshold` and `force_allin_threshold`, respectively (`all_in` -> `allin`).
- `adjust_bet_size_before_all_in` (renamed from `adjust_last_two_bet_sizes`) is removed.

## 2022-11-27

- enum `BetSize` has new variants: `Additive(i32)`, `Geometric(i32, f32)`, and `AllIn`.
- `BetSize::LastBetRelative` is renamed to `BetSize::PrevBetRelative`.
- `BetSizeCandidates::try_from()` method is refactored. See the documentation for details. Now a pot-relative size must be specified with the '%' character, and the `try_from()` method rejects a single floating number.
- `adjust_last_two_bet_sizes` field of `GameConfig` struct is renamed to `adjust_bet_size_before_all_in`.

## 2022-11-14

- struct `GameConfig` has new fields: `turn_donk_sizes` and `river_donk_sizes`. Their types are `Option<DonkSizeCandidates>`. Specify these as `None` to maintain the previous behavior.
