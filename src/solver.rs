use crate::interface::*;
use crate::mutex_like::*;
use crate::sliceop::*;
use crate::utility::*;
use std::io::{self, Write};
use std::mem::MaybeUninit;

#[cfg(feature = "custom-alloc")]
use crate::alloc::*;

/// What an iteration does with the sums of the previous ones.
pub(crate) struct DiscountParams {
    /// Factor of the positive cumulative regrets.
    pub(crate) alpha_t: f32,
    /// Factor of the negative cumulative regrets.
    pub(crate) beta_t: f32,
    /// Factor of the cumulative strategy.
    pub(crate) gamma_t: f32,
}

/// Result of a [`solve_with_result`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveResult {
    /// Exploitability of the obtained strategy, in the game's utility units.
    pub exploitability: f32,

    /// Number of Discounted CFR iterations actually executed.
    pub num_iterations: u32,
}

/// The cumulative strategy forgets what came before this iteration.
const AVERAGE_RESET: u32 = 16;

impl DiscountParams {
    /// The factors of an iteration of `game`.
    fn of<T: Game>(game: &T, current_iteration: u32) -> Self {
        Self::new(current_iteration, game.uses_custom_terminal_utility())
    }

    /// Discounted CFR with a schedule that changes with the iterations. It was chosen by measuring:
    /// see `docs/discount-schedule.md`. With a tournament ICM or a high bubble factor it can stop
    /// improving too soon, so the games with a `custom_utility` use the original one.
    pub fn new(current_iteration: u32, custom_utility: bool) -> Self {
        if custom_utility {
            return Self::original(current_iteration);
        }
        let t = current_iteration as f64;

        // The first iterations are far from the equilibrium: a low exponent forgets them sooner.
        let alpha = 1.1 + 0.9 * (t / 300.0).min(1.0);
        let pow_alpha = (t - 1.0).max(0.0).powf(alpha);

        // Forgetting the negative regrets lets an action come back soon, but keeps bad actions
        // coming back when the solve is almost done.
        let beta_t = if current_iteration <= 30 {
            0.5
        } else {
            let pow_beta = t.powf(0.4);
            pow_beta / (pow_beta + 1.0)
        };

        let last_reset = if current_iteration < AVERAGE_RESET {
            0
        } else {
            AVERAGE_RESET
        };
        let t_gamma = (current_iteration - last_reset) as f64;
        let pow_gamma = (t_gamma / (t_gamma + 1.0)).powi(4);

        Self {
            alpha_t: (pow_alpha / (pow_alpha + 1.0)) as f32,
            beta_t: beta_t as f32,
            gamma_t: pow_gamma as f32,
        }
    }

    /// The schedule of the original solver, for every game until December 2026.
    fn original(current_iteration: u32) -> Self {
        // 0, 1, 4, 16, 64, 256, ...
        let nearest_lower_power_of_4 = match current_iteration {
            0 => 0,
            x => 1 << ((x.leading_zeros() ^ 31) & !1),
        };

        let t_alpha = (current_iteration as i32 - 1).max(0) as f64;
        let t_gamma = (current_iteration - nearest_lower_power_of_4) as f64;

        let pow_alpha = t_alpha * t_alpha.sqrt();
        let pow_gamma = (t_gamma / (t_gamma + 1.0)).powi(3);

        Self {
            alpha_t: (pow_alpha / (pow_alpha + 1.0)) as f32,
            beta_t: 0.5,
            gamma_t: pow_gamma as f32,
        }
    }
}

/// Decides after which iterations a solve measures its exploitability, which costs about as much as
/// an iteration: few times while it is far from the target, and every 10 iterations when it is near.
///
/// [`solve_with_result`] uses it. For a loop of [`solve_step`] that must take the same iterations:
///
/// ```ignore
/// let mut checks = ExploitabilityChecks::new(target);
/// for t in 0..max_num_iterations {
///     if exploitability <= target {
///         break;
///     }
///     solve_step(&game, t);
///     if checks.is_due(t + 1) || t + 1 == max_num_iterations {
///         exploitability = compute_exploitability(&game);
///         checks.record(t + 1, exploitability);
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct ExploitabilityChecks {
    target: f32,
    /// The lowest exploitability so far and its iterations.
    lowest: (f32, u32),
    next: u32,
}

impl ExploitabilityChecks {
    const STEP: u32 = 10;

    /// For a solve that ends at `target_exploitability`.
    pub fn new(target_exploitability: f32) -> Self {
        Self {
            target: target_exploitability,
            lowest: (f32::INFINITY, 0),
            next: Self::STEP,
        }
    }

    /// Whether to measure it after `num_iterations` iterations.
    pub fn is_due(&self, num_iterations: u32) -> bool {
        num_iterations >= self.next
    }

    /// Takes the exploitability after `num_iterations` iterations, and chooses the next check.
    pub fn record(&mut self, num_iterations: u32, exploitability: f32) {
        // Discounted CFR has setbacks, so the last one can say little about how far the target is.
        if exploitability < self.lowest.0 {
            self.lowest = (exploitability, num_iterations);
        }
        // The exploitability falls with an exponent between 1.5 and 2.5 of the iterations. With 3 the
        // check is before the target. Without a target the ratio is infinite.
        let (lowest, at) = self.lowest;
        let ratio = (lowest / self.target.max(0.0)).max(1.0) as f64;
        let ahead = (at as f64 * ratio.cbrt()).min(2.0 * num_iterations as f64);
        let least = num_iterations / Self::STEP + 1;
        self.next = Self::STEP * least.max(ahead as u32 / Self::STEP);
    }
}

/// Performs Discounted CFR algorithm until the given number of iterations or exploitability is
/// satisfied.
///
/// This method returns the exploitability of the obtained strategy.
pub fn solve<T: Game>(
    game: &mut T,
    max_num_iterations: u32,
    target_exploitability: f32,
    print_progress: bool,
) -> f32 {
    solve_with_result(
        game,
        max_num_iterations,
        target_exploitability,
        print_progress,
    )
    .exploitability
}

/// Performs Discounted CFR algorithm until the given number of iterations or exploitability is
/// satisfied.
///
/// This method returns both the exploitability of the obtained strategy and the number of executed
/// iterations. For non-chipEV utility models such as tournament ICM, `target_exploitability` must
/// be expressed in the same utility units as [`compute_exploitability`]. The recommended way to
/// build such a value is
/// [`PostFlopGame::target_exploitability_from_fraction`](crate::PostFlopGame::target_exploitability_from_fraction),
/// which yields pot-comparable targets in both modes.
pub fn solve_with_result<T: Game>(
    game: &mut T,
    max_num_iterations: u32,
    target_exploitability: f32,
    print_progress: bool,
) -> SolveResult {
    if game.is_solved() {
        panic!("Game is already solved");
    }

    if !game.is_ready() {
        panic!("Game is not ready");
    }

    let mut root = game.root();
    let mut exploitability = compute_exploitability(game);
    let mut num_iterations = 0;
    let mut checks = ExploitabilityChecks::new(target_exploitability);

    if print_progress {
        print!("iteration: 0 / {max_num_iterations} ");
        print!("(exploitability = {exploitability:.4e})");
        io::stdout().flush().unwrap();
    }

    for t in 0..max_num_iterations {
        if exploitability <= target_exploitability {
            break;
        }

        let params = DiscountParams::of(game, t);

        // alternating updates
        for player in 0..2 {
            let mut result = Vec::with_capacity(game.num_private_hands(player));
            solve_recursive(
                result.spare_capacity_mut(),
                game,
                &mut root,
                player,
                game.initial_weights(player ^ 1),
                &params,
            );
        }
        num_iterations = t + 1;

        if checks.is_due(t + 1) || t + 1 == max_num_iterations {
            exploitability = compute_exploitability(game);
            checks.record(t + 1, exploitability);
        }

        if print_progress {
            print!("\riteration: {} / {} ", t + 1, max_num_iterations);
            print!("(exploitability = {exploitability:.4e})");
            io::stdout().flush().unwrap();
        }
    }

    if print_progress {
        println!();
        io::stdout().flush().unwrap();
    }

    finalize(game);

    SolveResult {
        exploitability,
        num_iterations,
    }
}

/// Proceeds Discounted CFR algorithm for one iteration.
#[inline]
pub fn solve_step<T: Game>(game: &T, current_iteration: u32) {
    if game.is_solved() {
        panic!("Game is already solved");
    }

    if !game.is_ready() {
        panic!("Game is not ready");
    }

    // alternating updates
    for player in 0..2 {
        solve_player(game, player, current_iteration);
    }
}

/// [`solve_step`] with the discounts of the original solver. The iterations of a solve must all be of
/// this kind. It is only for reproducing the solutions that the original one published: it is slower,
/// except with a tournament ICM or a bubble factor, where [`solve_step`] does the same.
#[doc(hidden)]
pub fn solve_step_original<T: Game>(game: &T, current_iteration: u32) {
    for player in 0..2 {
        solve_player_with(game, player, &DiscountParams::original(current_iteration));
    }
}

/// The half of an iteration that updates `player`.
pub(crate) fn solve_player<T: Game>(game: &T, player: usize, current_iteration: u32) {
    solve_player_with(game, player, &DiscountParams::of(game, current_iteration));
}

fn solve_player_with<T: Game>(game: &T, player: usize, params: &DiscountParams) {
    let mut result = Vec::with_capacity(game.num_private_hands(player));
    solve_recursive(
        result.spare_capacity_mut(),
        game,
        &mut game.root(),
        player,
        game.initial_weights(player ^ 1),
        params,
    );
}

/// Recursively solves the counterfactual values.
fn solve_recursive<T: Game>(
    result: &mut [MaybeUninit<f32>],
    game: &T,
    node: &mut T::Node,
    player: usize,
    cfreach: &[f32],
    params: &DiscountParams,
) {
    // return the counterfactual values when the `node` is terminal
    if node.is_terminal() {
        game.evaluate(result, node, player, cfreach);
        return;
    }

    let num_actions = node.num_actions();
    let num_hands = result.len();

    // simply recurse when the number of actions is one
    if num_actions == 1 && !node.is_chance() {
        let child = &mut node.play(0);
        solve_recursive(result, game, child, player, cfreach, params);
        return;
    }

    // allocate memory for storing the counterfactual values
    #[cfg(feature = "custom-alloc")]
    let cfv_actions = MutexLike::new(Vec::with_capacity_in(num_actions * num_hands, StackAlloc));
    #[cfg(not(feature = "custom-alloc"))]
    let cfv_actions = MutexLike::new(Vec::with_capacity(num_actions * num_hands));

    // if the `node` is chance
    if node.is_chance() {
        // update the reach probabilities
        #[cfg(feature = "custom-alloc")]
        let mut cfreach_updated = Vec::with_capacity_in(cfreach.len(), StackAlloc);
        #[cfg(not(feature = "custom-alloc"))]
        let mut cfreach_updated = Vec::with_capacity(cfreach.len());
        mul_slice_scalar_uninit(
            cfreach_updated.spare_capacity_mut(),
            cfreach,
            1.0 / game.chance_factor(node) as f32,
        );
        unsafe { cfreach_updated.set_len(cfreach.len()) };

        // compute the counterfactual values of each action
        for_each_child(node, |action| {
            solve_recursive(
                row_mut(cfv_actions.lock().spare_capacity_mut(), action, num_hands),
                game,
                &mut node.play(action),
                player,
                &cfreach_updated,
                params,
            );
        });

        // use 64-bit floating point values
        #[cfg(feature = "custom-alloc")]
        let mut result_f64 = Vec::with_capacity_in(num_hands, StackAlloc);
        #[cfg(not(feature = "custom-alloc"))]
        let mut result_f64 = Vec::with_capacity(num_hands);

        // sum up the counterfactual values
        let mut cfv_actions = cfv_actions.lock();
        unsafe { cfv_actions.set_len(num_actions * num_hands) };
        sum_slices_f64_uninit(result_f64.spare_capacity_mut(), &cfv_actions);
        unsafe { result_f64.set_len(num_hands) };

        // get information about isomorphic chances
        let isomorphic_chances = game.isomorphic_chances(node);

        // process isomorphic chances
        for (i, &isomorphic_index) in isomorphic_chances.iter().enumerate() {
            let swap_list = &game.isomorphic_swap(node, i)[player];
            let tmp = row_mut(&mut cfv_actions, isomorphic_index as usize, num_hands);

            apply_swap(tmp, swap_list);

            result_f64.iter_mut().zip(&*tmp).for_each(|(r, &v)| {
                *r += v as f64;
            });

            apply_swap(tmp, swap_list);
        }

        result.iter_mut().zip(&result_f64).for_each(|(r, &v)| {
            r.write(v as f32);
        });
    }
    // if the current player is `player`
    else if node.player() == player {
        // compute the counterfactual values of each action
        for_each_child(node, |action| {
            solve_recursive(
                row_mut(cfv_actions.lock().spare_capacity_mut(), action, num_hands),
                game,
                &mut node.play(action),
                player,
                cfreach,
                params,
            );
        });

        // compute the strategy by regret-maching algorithm
        let mut strategy = if game.is_compression_enabled() {
            regret_matching_compressed(node.regrets_compressed(), num_actions)
        } else {
            regret_matching(node.regrets(), num_actions)
        };

        // node-locking
        let locking = game.locking_strategy(node);
        apply_locking_strategy(&mut strategy, locking);

        // sum up the counterfactual values
        let mut cfv_actions = cfv_actions.lock();
        unsafe { cfv_actions.set_len(num_actions * num_hands) };
        let result = fma_slices_uninit(result, &strategy, &cfv_actions);

        if game.is_compression_enabled() {
            // update the cumulative strategy
            let scale = node.strategy_scale();
            let decoder = params.gamma_t * scale / u16::MAX as f32;
            let cum_strategy = node.strategy_compressed_mut();

            strategy.iter_mut().zip(&*cum_strategy).for_each(|(x, y)| {
                *x += (*y as f32) * decoder;
            });

            if !locking.is_empty() {
                strategy.iter_mut().zip(locking).for_each(|(d, s)| {
                    if s.is_sign_positive() {
                        *d = 0.0;
                    }
                })
            }

            let new_scale = encode_unsigned_slice(cum_strategy, &strategy);
            node.set_strategy_scale(new_scale);

            // update the cumulative regret
            let scale = node.regret_scale();
            let alpha_decoder = params.alpha_t * scale / i16::MAX as f32;
            let beta_decoder = params.beta_t * scale / i16::MAX as f32;
            let cum_regret = node.regrets_compressed_mut();

            cfv_actions.iter_mut().zip(&*cum_regret).for_each(|(x, y)| {
                *x += *y as f32 * if *y >= 0 { alpha_decoder } else { beta_decoder };
            });

            cfv_actions.chunks_exact_mut(num_hands).for_each(|row| {
                sub_slice(row, result);
            });

            if !locking.is_empty() {
                cfv_actions.iter_mut().zip(locking).for_each(|(d, s)| {
                    if s.is_sign_positive() {
                        *d = 0.0;
                    }
                })
            }

            let new_scale = encode_signed_slice(cum_regret, &cfv_actions);
            node.set_regret_scale(new_scale);
        } else {
            // update the cumulative strategy
            let gamma = params.gamma_t;
            let cum_strategy = node.strategy_mut();
            cum_strategy.iter_mut().zip(&strategy).for_each(|(x, y)| {
                *x = *x * gamma + *y;
            });

            // update the cumulative regret
            let (alpha, beta) = (params.alpha_t, params.beta_t);
            let cum_regret = node.regrets_mut();
            cum_regret.iter_mut().zip(&*cfv_actions).for_each(|(x, y)| {
                let coef = if x.is_sign_positive() { alpha } else { beta };
                *x = *x * coef + *y;
            });
            cum_regret.chunks_exact_mut(num_hands).for_each(|row| {
                sub_slice(row, result);
            });
        }
    }
    // if the current player is not `player`
    else {
        // compute the strategy by regret-matching algorithm
        let mut cfreach_actions = if game.is_compression_enabled() {
            regret_matching_compressed(node.regrets_compressed(), num_actions)
        } else {
            regret_matching(node.regrets(), num_actions)
        };

        // node-locking
        let locking = game.locking_strategy(node);
        apply_locking_strategy(&mut cfreach_actions, locking);

        // update the reach probabilities
        let row_size = cfreach.len();
        cfreach_actions.chunks_exact_mut(row_size).for_each(|row| {
            mul_slice(row, cfreach);
        });

        // compute the counterfactual values of each action
        for_each_child(node, |action| {
            solve_recursive(
                row_mut(cfv_actions.lock().spare_capacity_mut(), action, num_hands),
                game,
                &mut node.play(action),
                player,
                row(&cfreach_actions, action, row_size),
                params,
            );
        });

        // sum up the counterfactual values
        let mut cfv_actions = cfv_actions.lock();
        unsafe { cfv_actions.set_len(num_actions * num_hands) };
        sum_slices_uninit(result, &cfv_actions);
    }
}

/// Computes the strategy by regret-matching algorithm.
#[cfg(feature = "custom-alloc")]
#[inline]
fn regret_matching(regret: &[f32], num_actions: usize) -> Vec<f32, StackAlloc> {
    let mut strategy = Vec::with_capacity_in(regret.len(), StackAlloc);
    let uninit = strategy.spare_capacity_mut();
    uninit.iter_mut().zip(regret).for_each(|(s, r)| {
        s.write(max(*r, 0.0));
    });
    unsafe { strategy.set_len(regret.len()) };

    let row_size = regret.len() / num_actions;
    let mut denom = Vec::with_capacity_in(row_size, StackAlloc);
    sum_slices_uninit(denom.spare_capacity_mut(), &strategy);
    unsafe { denom.set_len(row_size) };

    let default = 1.0 / num_actions as f32;
    strategy.chunks_exact_mut(row_size).for_each(|row| {
        div_slice(row, &denom, default);
    });

    strategy
}

/// Computes the strategy by regret-matching algorithm.
#[cfg(not(feature = "custom-alloc"))]
#[inline]
fn regret_matching(regret: &[f32], num_actions: usize) -> Vec<f32> {
    let mut strategy = Vec::with_capacity(regret.len());
    let uninit = strategy.spare_capacity_mut();
    uninit.iter_mut().zip(regret).for_each(|(s, r)| {
        s.write(max(*r, 0.0));
    });
    unsafe { strategy.set_len(regret.len()) };

    let row_size = regret.len() / num_actions;
    let mut denom = Vec::with_capacity(row_size);
    sum_slices_uninit(denom.spare_capacity_mut(), &strategy);
    unsafe { denom.set_len(row_size) };

    let default = 1.0 / num_actions as f32;
    strategy.chunks_exact_mut(row_size).for_each(|row| {
        div_slice(row, &denom, default);
    });

    strategy
}

/// Computes the strategy by regret-matching algorithm.
#[cfg(feature = "custom-alloc")]
#[inline]
fn regret_matching_compressed(regret: &[i16], num_actions: usize) -> Vec<f32, StackAlloc> {
    let mut strategy = Vec::with_capacity_in(regret.len(), StackAlloc);
    strategy.extend(regret.iter().map(|&r| r.max(0) as f32));

    let row_size = strategy.len() / num_actions;
    let mut denom = Vec::with_capacity_in(row_size, StackAlloc);
    sum_slices_uninit(denom.spare_capacity_mut(), &strategy);
    unsafe { denom.set_len(row_size) };

    let default = 1.0 / num_actions as f32;
    strategy.chunks_exact_mut(row_size).for_each(|row| {
        div_slice(row, &denom, default);
    });

    strategy
}

/// Computes the strategy by regret-matching algorithm.
#[cfg(not(feature = "custom-alloc"))]
#[inline]
fn regret_matching_compressed(regret: &[i16], num_actions: usize) -> Vec<f32> {
    let mut strategy = Vec::with_capacity(regret.len());
    strategy.extend(regret.iter().map(|&r| r.max(0) as f32));

    let row_size = strategy.len() / num_actions;
    let mut denom = Vec::with_capacity(row_size);
    sum_slices_uninit(denom.spare_capacity_mut(), &strategy);
    unsafe { denom.set_len(row_size) };

    let default = 1.0 / num_actions as f32;
    strategy.chunks_exact_mut(row_size).for_each(|row| {
        div_slice(row, &denom, default);
    });

    strategy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_average_forgets_the_first_iterations() {
        let gamma = |t| DiscountParams::new(t, false).gamma_t;
        assert_eq!((gamma(0), gamma(1)), (0.0, 1.0 / 16.0));
        assert_eq!(gamma(AVERAGE_RESET), 0.0);
        assert_eq!(gamma(AVERAGE_RESET + 1), 1.0 / 16.0);
    }

    #[test]
    fn the_first_iterations_leave_no_positive_regrets() {
        let alpha = |t| DiscountParams::new(t, false).alpha_t;
        assert_eq!((alpha(0), alpha(1)), (0.0, 0.0));
        assert!((2..1000).all(|t| 0.0 < alpha(t) && alpha(t) <= alpha(t + 1) && alpha(t) <= 1.0));
    }

    /// Iterations after which a solve measures an exploitability of `curve`, until the target.
    fn checked(target: f32, max: u32, curve: impl Fn(u32) -> f32) -> Vec<u32> {
        let mut checks = ExploitabilityChecks::new(target);
        let mut found = Vec::new();
        for n in 1..=max {
            if checks.is_due(n) {
                found.push(n);
                checks.record(n, curve(n));
                if curve(n) <= target {
                    break;
                }
            }
        }
        found
    }

    #[test]
    fn checks_get_closer_near_the_target() {
        // 0.1 after 220 iterations
        let falls = |n: u32| 0.1 * (220.0 / n as f32).powi(2);
        assert_eq!(
            checked(0.1, 1000, falls),
            [10, 20, 40, 80, 150, 190, 200, 210, 220]
        );
        // A setback at a check does not delay the next ones.
        let jumps = |n: u32| falls(n) * if n == 190 { 50.0 } else { 1.0 };
        assert_eq!(checked(0.1, 1000, jumps), checked(0.1, 1000, falls));
        // Without a target they are for whoever looks at the progress.
        assert_eq!(checked(0.0, 100, falls), [10, 20, 40, 80]);
        assert_eq!(
            checked(-1.0, 100, |_| 0.0),
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        );
    }
}
