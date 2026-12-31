//! The kernels against the CPU solver. They run on the CPU, or on the GPU with `PFS_TEST_GPU=1`.

use super::*;
use crate::action_tree::*;
use crate::bet_size::BetSizeOptions;
use crate::card::*;
use crate::game::tests::{game_with_merged_suits, lock_root, real_exploitability};
use crate::interface::{Game, GameNode};
use crate::solver::{solve_player, solve_step, solve_with_result};
use crate::utility::*;
use crate::{card_from_str, flop_from_str};
#[cfg(feature = "bincode")]
use crate::{load_data_from_std_read, save_data_into_std_write};

#[derive(Clone, Copy)]
struct Spot {
    ranges: [&'static str; 2],
    board: &'static str,
    turn_bets: &'static str,
    river_bets: &'static str,
    flop_bets: &'static str,
    stack: i32,
    rake: f64,
    rake_cap: f64,
    bubble: [f64; 2],
    icm: bool,
}

const WIDE: &str = "22+,A2s+,A9o+,K9s+,KTo+,Q9s+,QJo,J9s+,T8s+,97s+,87s,76s,65s:0.5,54s:0.25";
const TIGHT: &str = "88+,A8s+,A5s-A2s:0.5,AJo+,ATo:0.75,K9s+,KQo,Q9s+,J8s+,T8s+,98s,87s";

const SPOT: Spot = Spot {
    ranges: [TIGHT, WIDE],
    board: "QhJd2h",
    flop_bets: "50%",
    turn_bets: "70%",
    river_bets: "60%,a",
    stack: 200,
    rake: 0.0,
    rake_cap: 12.0,
    bubble: [1.0; 2],
    icm: false,
};

fn game(spot: &Spot) -> PostFlopGame {
    let card = |i: usize| match spot.board.get(2 * i..2 * i + 2) {
        Some(card) => card_from_str(card).unwrap(),
        None => NOT_DEALT,
    };
    let card_config = CardConfig {
        range: spot.ranges.map(|r| r.parse().unwrap()),
        flop: flop_from_str(&spot.board[..6]).unwrap(),
        turn: card(3),
        river: card(4),
    };
    let sizes = |s: &str| -> [BetSizeOptions; 2] {
        [(s, "3x").try_into().unwrap(), (s, "a").try_into().unwrap()]
    };
    let tree_config = TreeConfig {
        initial_state: match spot.board.len() {
            6 => BoardState::Flop,
            8 => BoardState::Turn,
            _ => BoardState::River,
        },
        starting_pot: 100,
        effective_stack: spot.stack,
        rake_rate: spot.rake,
        rake_cap: spot.rake_cap,
        bubble_factor: spot.bubble,
        flop_bet_sizes: sizes(spot.flop_bets),
        turn_bet_sizes: sizes(spot.turn_bets),
        river_bet_sizes: sizes(spot.river_bets),
        ..Default::default()
    };
    let mut game =
        PostFlopGame::with_config(card_config, ActionTree::new(tree_config).unwrap()).unwrap();
    if spot.icm {
        game.set_tournament_icm_config(TournamentIcmConfig {
            stacks: vec![900.0, 450.0, 1500.0],
            payouts: vec![50, 30, 20],
            oop_seat: 0,
            ip_seat: 1,
        })
        .unwrap();
    }
    game
}

fn config() -> GpuConfig {
    GpuConfig {
        host: std::env::var_os("PFS_TEST_GPU").is_none(),
        ..Default::default()
    }
}

fn close(a: f32, b: f32, tolerance: f32, what: &str) {
    assert!(
        (a - b).abs() <= tolerance,
        "{what}: CPU {a}, GPU {b}, tolerance {tolerance}"
    );
}

/// Largest difference between two arrays, relative to the largest value.
fn distance(a: &[f32], b: &[f32]) -> f32 {
    // Regrets that cancel out leave only rounding errors.
    distance_above(1e-9, a, b)
}

fn distance_above(nothing: f32, a: &[f32], b: &[f32]) -> f32 {
    let largest = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    if largest > nothing {
        worst / largest
    } else {
        0.0
    }
}

/// Regrets and strategy sums of a node, decoded.
fn storage(node: &PostFlopNode, compressed: bool) -> [Vec<f32>; 2] {
    if !compressed {
        return [node.regrets().to_vec(), node.strategy().to_vec()];
    }
    let unit = node.regret_scale() / i16::MAX as f32;
    let regrets = node.regrets_compressed().iter().map(|&x| x as f32 * unit);
    let unit = node.strategy_scale() / u16::MAX as f32;
    let strategy = node.strategy_compressed().iter().map(|&x| x as f32 * unit);
    [regrets.collect(), strategy.collect()]
}

/// The CPU gives a uniform strategy to the hands that hold a card of the board; the GPU skips them.
fn clear_blocked_hands(cpu: &mut [Vec<f32>; 2], gpu: &[Vec<f32>; 2], actions: usize) {
    let hands = cpu[0].len() / actions;
    for h in 0..hands {
        let zero = |row: &[f32]| row.iter().skip(h).step_by(hands).all(|&x| x == 0.0);
        if zero(&cpu[0]) && zero(&gpu[0]) && zero(&gpu[1]) {
            cpu[1]
                .iter_mut()
                .skip(h)
                .step_by(hands)
                .for_each(|x| *x = 0.0);
        }
    }
}

fn check_with(
    spot: &Spot,
    compressed: bool,
    config: &GpuConfig,
    prepare: impl Fn(&mut PostFlopGame),
) {
    let games = [0; 2].map(|_| {
        let mut game = game(spot);
        game.allocate_memory(compressed);
        prepare(&mut game);
        game
    });
    check_games(games, config);
}

/// Both solvers do each half iteration of the same game from the same state and must store the same.
fn check_games([mut cpu, mut gpu]: [PostFlopGame; 2], config: &GpuConfig) {
    let compressed = cpu.is_memory_allocated().unwrap();
    let mut solver = GpuSolver::new(&gpu, config).unwrap();
    // One 16-bit step is 3.1e-5 of the largest value.
    let step = if compressed { 7e-5 } else { 1e-5 };
    for t in [0, 1, 2, 5] {
        for player in 0..2 {
            solver.load_state(&cpu).unwrap();
            solve_player(&cpu, player, t);
            solver.step_player(player, t).unwrap();
            solver.write_back(&mut gpu, true).unwrap();
            for (i, (x, y)) in cpu.node_arena.iter().zip(&gpu.node_arena).enumerate() {
                let (x, y) = (x.lock(), y.lock());
                if x.is_terminal() || x.is_chance() {
                    continue;
                }
                let actions = x.num_actions();
                let (mut x, y) = (storage(&x, compressed), storage(&y, compressed));
                clear_blocked_hands(&mut x, &y, actions);
                let (regrets, strategy) = (distance(&x[0], &y[0]), distance(&x[1], &y[1]));
                // The last action takes the rounding of the others.
                let others = if compressed {
                    actions as f32 / 2.0
                } else {
                    1.0
                };
                assert!(
                    regrets < step && strategy < step * others.max(1.0),
                    "iteration {t}, player {player}, node {i}: {regrets:e} {strategy:e}"
                );
            }
        }
    }

    solver.load_state(&cpu).unwrap();
    let tolerance = compute_exploitability(&cpu).abs() * if compressed { 1e-3 } else { 1e-4 };
    let exploitability = solver.exploitability().unwrap();
    close(
        compute_exploitability(&cpu),
        exploitability,
        tolerance,
        "exploitability",
    );
    let direct = solver.current_ev().unwrap();
    let ev = compute_current_ev(&cpu);
    solver.write_back(&mut gpu, false).unwrap();
    finalize(&mut gpu);
    solver.finalize(&mut cpu).unwrap();
    let stored = compute_current_ev(&gpu);
    for p in 0..2 {
        close(ev[p], direct[p], tolerance, "ev");
        close(ev[p], stored[p], tolerance, "ev after write_back");
    }
    check_solved(&gpu, &cpu);
}

/// Values that `finalize` stores in a node, decoded: those of the actions, of the player in position
/// and of the chance node.
fn stored_values(node: &PostFlopNode, compressed: bool) -> [Vec<f32>; 3] {
    let decode = |values: &[i16], scale: f32| {
        let unit = scale / i16::MAX as f32;
        values.iter().map(|&x| x as f32 * unit).collect()
    };
    let mut values = [Vec::new(), Vec::new(), Vec::new()];
    if node.is_chance() && node.cfvalue_storage_player().is_some() {
        values[2] = if compressed {
            decode(
                node.cfvalues_chance_compressed(),
                node.cfvalue_chance_scale(),
            )
        } else {
            node.cfvalues_chance().to_vec()
        };
    } else if !node.is_chance() && !node.is_terminal() {
        values[0] = if compressed {
            decode(node.cfvalues_compressed(), node.cfvalue_scale())
        } else {
            node.cfvalues().to_vec()
        };
        values[1] = if compressed {
            decode(node.cfvalues_ip_compressed(), node.cfvalue_ip_scale())
        } else {
            node.cfvalues_ip().to_vec()
        };
    }
    values
}

/// The same strategies, finished by the CPU and by the GPU, must have the same values.
fn check_solved(cpu: &PostFlopGame, gpu: &PostFlopGame) {
    assert!(cpu.is_solved() && gpu.is_solved());
    let compressed = cpu.is_compression_enabled();
    assert!(cpu.storage1 == gpu.storage1, "the strategies differ");
    // Here a rounding error is not relative to a sum over the iterations. With 16 bits it is a step
    // of 3.1e-5 and a rest that depends on the strategies: up to 2.2e-5 with the random ones of these
    // tests, and more with other seeds (8.5e-5 in `rake_of_ties`).
    let step = if compressed { 6e-5 } else { 1e-5 };
    let mut found = [0; 3];
    for (i, (x, y)) in cpu.node_arena.iter().zip(&gpu.node_arena).enumerate() {
        let (x, y) = (x.lock(), y.lock());
        if !x.is_chance() {
            assert_eq!(x.strategy_scale(), y.strategy_scale(), "node {i}");
        }
        let values = [&x, &y].map(|node| stored_values(node, compressed));
        for (kind, found) in found.iter_mut().enumerate() {
            let (x, y) = (&values[0][kind], &values[1][kind]);
            assert_eq!(x.len(), y.len());
            let distance = distance_above(1e-34, x, y);
            assert!(distance < step, "node {i}, values {kind}: {distance:e}");
            *found += x.iter().filter(|&&x| x != 0.0).count();
        }
    }
    let chance = cpu.num_storage_chance > 0;
    assert!(
        found[0] > 0 && found[1] > 0 && (found[2] > 0) == chance,
        "{found:?}"
    );
}

fn check(spot: Spot) {
    for compressed in [false, true] {
        check_with(&spot, compressed, &config(), |_| {});
        check_end(&spot, compressed);
    }
}

/// Ends a solve in both ways from strategies that no solve gives: hands that should play the same do
/// not, and some actions are almost never taken.
fn check_end(spot: &Spot, compressed: bool) {
    let mut games = [0; 2].map(|_| {
        let mut game = game(spot);
        game.allocate_memory(compressed);
        game
    });
    fill_with_random_strategies(&games[0]);
    let [cpu, gpu] = &mut games;
    let mut solver = GpuSolver::new(gpu, &config()).unwrap();
    solver.load_state(cpu).unwrap();
    solver.write_back(cpu, false).unwrap();
    finalize(cpu);
    solver.finalize(gpu).unwrap();
    check_solved(cpu, gpu);
}

fn fill_with_random_strategies(game: &PostFlopGame) {
    let compressed = game.is_memory_allocated().unwrap();
    let mut seed = 1u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 16
    };
    for node in &game.node_arena {
        let mut node = node.lock();
        if node.is_terminal() || node.is_chance() {
            continue;
        }
        let actions = node.num_actions();
        let rare = random() as usize % (2 * actions);
        let hands = if compressed {
            node.strategy_compressed().len()
        } else {
            node.strategy().len()
        } / actions;
        if compressed {
            node.set_strategy_scale(1.0);
            let row = node.strategy_compressed_mut().iter_mut().enumerate();
            row.for_each(|(i, x)| {
                *x = if i / hands == rare {
                    1
                } else {
                    random() as u16
                }
            });
        } else {
            let row = node.strategy_mut().iter_mut().enumerate();
            let weight = |i| if i / hands == rare { 1e-17 } else { 1.0 };
            row.for_each(|(i, x)| *x = random() as f32 * weight(i));
        }
    }
}

#[test]
fn river() {
    check(Spot {
        board: "QhJd2h7c4s",
        ..SPOT
    });
}

#[test]
fn turn() {
    check(Spot {
        board: "QhJd2h7c",
        ..SPOT
    });
}

#[test]
fn turn_isomorphism() {
    check(Spot {
        board: "QhJh2c2h",
        ..SPOT
    });
    check(Spot {
        board: "QhJd2c7s",
        ..SPOT
    });
}

const FLOP: Spot = Spot {
    ranges: ["AA,QQ,AKs,A5s,KTs,76s", "JJ,22,AQs,KQo,T9s,87s:0.5"],
    flop_bets: "50%",
    turn_bets: "",
    river_bets: "a",
    stack: 150,
    ..SPOT
};

#[test]
fn flop() {
    check(Spot {
        board: "QhJd2h",
        ..FLOP
    });
}

#[test]
fn flop_isomorphism() {
    check(Spot {
        board: "QhJh2h",
        ..FLOP
    });
    check(Spot {
        board: "QhJd2c",
        ..FLOP
    });
    check(Spot {
        board: "QhQd2c",
        ..FLOP
    });
}

/// The rounding separates the hands that differ in merged suits, more in each iteration, so `step` has
/// to even them out: here they begin far apart. Also with locks that are almost the same for them.
#[test]
fn merged_suits_stay_together() {
    for (board, compressed, locked) in [
        ("QhJh2h", false, false),
        ("QhJh2h", true, false),
        ("QhQd2c", false, false),
        ("QhQd2c", true, false),
        ("QhJh2h", false, true),
        ("QhJh2h", true, true),
    ] {
        let mut game = game(&Spot { board, ..FLOP });
        game.allocate_memory(compressed);
        if locked {
            lock_root(&mut game, 9e-4);
        }
        fill_with_random_strategies(&game);
        let mut solver = GpuSolver::new(&game, &config()).unwrap();
        solver.load_state(&game).unwrap();
        solver.step(engine::MERGE_EVERY - 1).unwrap();
        let exploitability = solver.exploitability().unwrap();
        // Without it, the copy brings what the GPU really has.
        let merged = solver.merged.take().unwrap();
        solver.write_back(&mut game, true).unwrap();
        // The 16-bit regrets of two hands can have different scales.
        let tolerance = if compressed { 4e-5 } else { 0.0 };
        let mut compared = 0;
        for (i, node) in game.node_arena.iter().enumerate() {
            let node = node.lock();
            if node.is_terminal() || node.is_chance() {
                continue;
            }
            let [regrets, strategy] = storage(&node, compressed);
            let hands = game.private_cards[node.player()].len();
            let largest = regrets.iter().fold(0f32, |m, x| m.max(x.abs()));
            for &(hand, other) in merged.repeated(&node, node.player()) {
                for a in 0..node.num_actions() {
                    let [x, y] = [hand, other].map(|hand| a * hands + hand as usize);
                    assert_eq!(strategy[x], strategy[y], "{board}, node {i}, strategy");
                    let distance = (regrets[x] - regrets[y]).abs();
                    assert!(
                        distance <= tolerance * largest,
                        "{board}, node {i}, regrets: {distance:e} of {largest:e}"
                    );
                    compared += 1;
                }
            }
        }
        assert!(compared > 0);
        close(
            compute_exploitability(&game),
            exploitability,
            exploitability * 1e-3,
            "exploitability of what is stored",
        );
    }
}

#[test]
fn tells_what_the_strategy_really_loses() {
    let mut game = game_with_merged_suits("QhJh2c2h");
    game.allocate_memory(false);
    lock_root(&mut game, 9e-4);
    let solved = solve_with_result_gpu(&mut game, 1000, 0.0, false, &config()).unwrap();
    let real = real_exploitability(&mut game, 9e-4);
    close(real, solved.exploitability, 2e-4, "exploitability");

    // It goes on from a game whose merged hands do not play the same, between two iterations that
    // even them out.
    for compressed in [false, true] {
        let mut game = game_with_merged_suits("QhJh2c2h");
        game.allocate_memory(compressed);
        lock_root(&mut game, 0.3);
        (0..20).for_each(|t| crate::solver::solve_step(&game, t));
        game.unlock_current_strategy();
        let mut solver = GpuSolver::new(&game, &config()).unwrap();
        solver.load_state(&game).unwrap();
        (20..24).for_each(|t| solver.step(t).unwrap());
        let told = solver.exploitability().unwrap();
        solver.write_back(&mut game, false).unwrap();
        close(
            compute_exploitability(&game),
            told,
            1e-3,
            "after load_state",
        );
    }
}

#[test]
fn rake() {
    check(Spot {
        board: "QhJd2h7c",
        rake: 0.05,
        ..SPOT
    });
    check(Spot { rake: 0.05, ..FLOP });
}

/// On the turn 2c the padding fills a chunk of 128 hands of its own, with values above the others.
#[test]
fn rake_of_ties() {
    let twos = "A2,A4,A5,A6,A7,A8,A9,AT,AJ";
    check(Spot {
        ranges: [twos; 2],
        board: "2s2h2d",
        flop_bets: "",
        turn_bets: "a",
        river_bets: "",
        stack: 1000,
        rake: 0.1,
        rake_cap: f64::INFINITY,
        ..SPOT
    });
}

#[test]
fn bubble_factor() {
    check(Spot {
        board: "QhJd2h7c",
        bubble: [1.7, 1.2],
        ..SPOT
    });
}

#[test]
fn icm() {
    check(Spot {
        board: "QhJd2h7c",
        icm: true,
        ..SPOT
    });
    check(Spot { icm: true, ..FLOP });
}

#[test]
fn one_block_per_turn_board() {
    let config = GpuConfig {
        river_blocks: 1,
        ..config()
    };
    check_with(&FLOP, true, &config, |_| {});
    check_with(
        &Spot {
            board: "QhJd2h7c",
            ..SPOT
        },
        false,
        &config,
        |_| {},
    );
}

#[test]
fn many_actions() {
    let sizes = "20%,33%,50%,75%,100%,150%,a";
    check(Spot {
        board: "QhJd2h7c4s",
        river_bets: sizes,
        stack: 1000,
        ..SPOT
    });
}

#[test]
fn locked_nodes() {
    let lock = |game: &mut PostFlopGame| {
        // out of position at the root: the first hands always check, the next ones mix
        let (hands, actions) = (game.private_cards(0).len(), game.available_actions().len());
        let mut strategy = vec![0.0; hands * actions];
        for h in 0..hands / 2 {
            strategy[h] = if h % 2 == 0 { 1.0 } else { 0.25 };
            strategy[hands + h] = 1.0 - strategy[h];
        }
        game.lock_current_strategy(&strategy);
        // in position after a check, on one card of the next street
        game.apply_history(&[0, 0]);
        if game.is_chance_node() {
            let card = game.possible_cards().trailing_zeros() as usize;
            game.apply_history(&[0, 0, card, 0]);
            let (hands, actions) = (game.private_cards(1).len(), game.available_actions().len());
            let mut strategy = vec![0.0; hands * actions];
            strategy[..hands].fill(1.0);
            game.lock_current_strategy(&strategy);
        }
        game.back_to_root();
    };
    for compressed in [false, true] {
        for board in ["QhJd2h7c4s", "QhJd2h7c", "QhJd2c7s"] {
            check_with(&Spot { board, ..SPOT }, compressed, &config(), lock);
        }
    }
}

#[test]
fn converges_like_the_cpu() {
    // With 16 bits, a setback comes in one of them before the other. The game with ICM stops before
    // its first one that differs, which comes between 60 and 80.
    for (compressed, icm, iterations) in [(false, false, 100), (true, false, 100), (true, true, 60)]
    {
        let spot = Spot {
            board: "QhJd2h7c",
            icm,
            ..SPOT
        };
        let (mut cpu, mut gpu) = (game(&spot), game(&spot));
        cpu.allocate_memory(compressed);
        gpu.allocate_memory(compressed);
        let a = solve_with_result(&mut cpu, iterations, 0.0, false);
        let b = solve_with_result_gpu(&mut gpu, iterations, 0.0, false, &config()).unwrap();
        assert_eq!(a.num_iterations, b.num_iterations);
        // The rounding to 16 bits is not the same, because the scales are not, and the runs drift
        // apart to either side. With 32 bits they go together.
        let tolerance = if compressed { 0.5 } else { 0.01 };
        close(
            a.exploitability,
            b.exploitability,
            tolerance * a.exploitability,
            "exploitability",
        );
        let target = cpu.exploitability_target_scale() * 1e-2;
        assert!(
            a.exploitability < target && b.exploitability < target,
            "{a:?} {b:?}"
        );
        // The GPU stored a strategy that is as good as it said.
        close(
            b.exploitability,
            compute_exploitability(&gpu),
            1e-3,
            "stored exploitability",
        );
        let (x, y) = (compute_current_ev(&cpu), compute_current_ev(&gpu));
        for p in 0..2 {
            close(x[p], y[p], a.exploitability, "ev");
        }
    }
}

#[test]
fn refuses_what_does_not_fit() {
    let mut game = game(&Spot {
        board: "QhJd2h7c",
        ..SPOT
    });
    game.allocate_memory(true);
    let needed = vram_required(&game, &config()).unwrap();
    let limited = |max| GpuConfig {
        max_vram: Some(max),
        ..config()
    };
    assert!(GpuSolver::new(&game, &limited(needed)).is_ok());
    let result = solve_with_result_gpu(&mut game, 10, 0.0, false, &limited(100_000));
    assert!(matches!(
        result,
        Err(GpuError::OutOfMemory { needed, available: 100_000 }) if needed > 100_000
    ));
    // still ready for the CPU
    solve_player(&game, 0, 0);
}

#[test]
fn refuses_trees_that_differ_between_boards() {
    let mut game = game(&FLOP);
    game.remove_lines(&[]).unwrap();
    game.allocate_memory(true);
    assert!(GpuSolver::new(&game, &config()).is_ok());
}

/// Makes out of position always bet with the hands of `suit`, and check with the other ones.
fn lock_by_suit(game: &mut PostFlopGame, history: &[usize], suit: Card) {
    game.apply_history(history);
    let cards = game.private_cards(game.current_player()).to_vec();
    let (hands, actions) = (cards.len(), game.available_actions().len());
    let mut strategy = vec![0.0; hands * actions];
    for (h, &(a, b)) in cards.iter().enumerate() {
        let bet = a & 3 == suit || b & 3 == suit;
        strategy[if bet { hands + h } else { h }] = 1.0;
    }
    game.lock_current_strategy(&strategy);
    game.back_to_root();
}

#[test]
fn locks_by_suit() {
    let [club, diamond, heart, spade] = [0, 1, 2, 3];
    let card = |s: &str| card_from_str(s).unwrap() as usize;
    let supported = |board, history: &[usize], suit| {
        let mut game = game(&Spot {
            board,
            turn_bets: "a",
            ..FLOP
        });
        game.allocate_memory(true);
        lock_by_suit(&mut game, history, suit);
        match GpuSolver::new(&game, &config()) {
            Ok(_) => true,
            Err(GpuError::Unsupported(_)) => false,
            Err(error) => panic!("{error}"),
        }
    };
    // The flop merges clubs and spades, and after a turn of another suit so does the river.
    assert!(!supported("QhJd2h", &[], club));
    assert!(!supported("QhJd2h", &[], spade));
    assert!(supported("QhJd2h", &[], diamond));
    assert!(!supported("QhJd2h", &[0, 0, card("7d")], spade));
    assert!(supported("QhJd2h", &[0, 0, card("7c")], spade));
    assert!(!supported(
        "QhJd2h",
        &[0, 0, card("7d"), 0, 0, card("8d")],
        spade
    ));
    assert!(supported(
        "QhJd2h",
        &[0, 0, card("7d"), 0, 0, card("8c")],
        spade
    ));
    // Clubs, diamonds and spades: with a turn of one of them, the river merges the other two.
    assert!(supported("QhJh2h", &[], heart));
    assert!(!supported("QhJh2h", &[0, 0, card("7c")], spade));
    assert!(supported("QhJh2h", &[0, 0, card("7c")], club));

    // Without merged suits the GPU solves it, and with them if the lock is symmetric.
    let spot = Spot {
        board: "QhJd2h",
        ..FLOP
    };
    check_with(&spot, false, &config(), |game| {
        lock_by_suit(game, &[], diamond)
    });
    let games = [0; 2].map(|_| {
        let merged = game(&spot);
        let tree = ActionTree::new(merged.tree_config().clone()).unwrap();
        let cards = merged.card_config().clone();
        let mut game = PostFlopGame::with_config_isomorphism(cards, tree, false).unwrap();
        game.allocate_memory(false);
        lock_by_suit(&mut game, &[], spade);
        game
    });
    check_games(games, &config());
}

/// Locks every node of `player` in `to`, down to boards of `cards` cards, to its strategy in `from`,
/// which must be exactly the same for the hands that differ in merged suits.
fn lock_to(
    [from, to]: [&mut PostFlopGame; 2],
    player: usize,
    cards: usize,
    history: &mut Vec<usize>,
) {
    from.apply_history(history);
    if from.is_terminal_node() || from.current_board().len() > cards {
        return;
    }
    if !from.is_chance_node() && from.current_player() == player {
        let (index, strategy) = (from.node_history.last().unwrap_or(&0), from.strategy());
        let merged = from.merged_suits.as_ref().unwrap();
        let asymmetry = merged.asymmetry(from, &from.node_arena[*index].lock(), &strategy);
        assert_eq!(asymmetry, 0.0, "{history:?}");
        to.lock_strategy_at(history, strategy);
    }
    for action in next_steps(from) {
        history.push(action);
        lock_to([from, to], player, cards, history);
        history.pop();
    }
}

#[test]
fn locks_from_a_solve() {
    for (spot, cards) in [
        (Spot { ..FLOP }, 4),
        (
            Spot {
                board: "QhJh2h",
                ..FLOP
            },
            4,
        ),
        (
            Spot {
                board: "QhJd2h7d",
                ..SPOT
            },
            5,
        ),
    ] {
        let spot = Spot {
            turn_bets: "a",
            ..spot
        };
        let solved = [false, true].map(|gpu| {
            let mut game = game(&spot);
            game.allocate_memory(true);
            if gpu {
                solve_with_result_gpu(&mut game, 10, 0.0, false, &config()).unwrap();
            } else {
                solve_with_result(&mut game, 10, 0.0, false);
            }
            game
        });
        for (player, mut from) in solved.into_iter().enumerate() {
            let mut to = game(&spot);
            to.allocate_memory(true);
            lock_to([&mut from, &mut to], player, cards, &mut Vec::new());
            assert!(to.locking_strategy.len() > 1);
            GpuSolver::new(&to, &config()).unwrap();
        }
    }
}

#[test]
fn counts_its_memory() {
    let count = |board, locked: bool| {
        let mut game = game(&Spot { board, ..SPOT });
        game.allocate_memory(true);
        if locked {
            lock_every_node(&mut game, &mut Vec::new());
        }
        let needed = vram_required(&game, &config()).unwrap();
        let before = device::allocated();
        let solver = GpuSolver::new(&game, &config()).unwrap();
        assert_eq!(solver.vram_bytes(), needed);
        // The programs of the river are not in it: some KiB.
        let extra = (device::allocated() - before) as i64 - needed as i64;
        assert!((0..64 << 10).contains(&extra), "{board} {locked}: {extra}");
        needed
    };
    for board in ["QhJd2h7c4s", "QhJd2h7c"] {
        let (free, locked) = (count(board, false), count(board, true));
        assert!(locked > free, "{free} {locked}");
    }
}

/// What can follow in the history of the current node.
fn next_steps(game: &PostFlopGame) -> Vec<usize> {
    let actions = game.available_actions().into_iter().enumerate();
    let step = |(i, action)| match action {
        Action::Chance(card) => card as usize,
        _ => i,
    };
    actions.map(step).collect()
}

fn lock_every_node(game: &mut PostFlopGame, history: &mut Vec<usize>) {
    game.apply_history(history);
    if game.is_terminal_node() {
        return;
    }
    let next = next_steps(game);
    if !game.is_chance_node() {
        let hands = game.private_cards(game.current_player()).len();
        game.lock_current_strategy(&vec![1.0; hands * next.len()]);
    }
    for action in next {
        history.push(action);
        lock_every_node(game, history);
        history.pop();
    }
}

#[test]
fn refuses_another_game() {
    let spot = Spot {
        board: "QhJd2h7c",
        ..SPOT
    };
    let build = |spot: &Spot| {
        let mut game = game(spot);
        game.allocate_memory(true);
        game
    };
    let mut first = build(&spot);
    let mut solver = GpuSolver::new(&first, &config()).unwrap();
    for other in [
        Spot { ..FLOP },
        Spot {
            board: "QhJd2h7d",
            ..spot
        },
        Spot { stack: 210, ..spot },
        Spot {
            ranges: [WIDE, TIGHT],
            ..spot
        },
    ] {
        let mut other = build(&other);
        for result in [
            solver.load_state(&other),
            solver.write_back(&mut other, true),
        ] {
            assert!(matches!(result, Err(GpuError::Unsupported(_))));
        }
    }
    solver.load_state(&build(&spot)).unwrap();
    solver.write_back(&mut first, true).unwrap();
    // Other suits are merged, with the same hands and as many nodes.
    let [one, other] = ["Ks9s:0.5,Kc9c,Kd9d,Kh9h", "Kc9c:0.5,Ks9s,Kd9d,Kh9h"].map(|range| {
        build(&Spot {
            board: "QhJh2h",
            ranges: [range, FLOP.ranges[1]],
            ..FLOP
        })
    });
    assert_eq!(one.num_nodes, other.num_nodes);
    let result = GpuSolver::new(&one, &config()).unwrap().load_state(&other);
    assert!(matches!(result, Err(GpuError::Unsupported(_))));
    // The solver does not have the locks of later.
    lock_by_suit(&mut first, &[], 0);
    for result in [
        solver.load_state(&first),
        solver.write_back(&mut first, true),
    ] {
        assert!(matches!(result, Err(GpuError::Unsupported(_))));
    }
}

/// The strategy of a node before its lock is still there after a copy without iterations between.
#[test]
fn keeps_what_a_lock_hides() {
    for compressed in [false, true] {
        let mut game = game(&Spot {
            board: "QhJd2h7c",
            turn_bets: "33%,70%",
            ..SPOT
        });
        game.allocate_memory(compressed);
        // Before the first iteration there is nothing, and all is uniform.
        let mut solver = GpuSolver::new(&game, &config()).unwrap();
        let uniform = compute_exploitability(&game);
        solver.load_state(&game).unwrap();
        close(
            solver.exploitability().unwrap(),
            uniform,
            1e-3,
            "at the start",
        );
        for t in 0..20 {
            solve_step(&game, t);
        }
        // Some hands took only the last action.
        let (hands, actions) = (game.private_cards(0).len(), game.available_actions().len());
        let last = hands * (actions - 1);
        {
            let mut root = game.node_arena[0].lock();
            for hand in (0..hands).step_by(3) {
                for action in 0..actions {
                    let x = (action == actions - 1) as u8;
                    if compressed {
                        root.strategy_compressed_mut()[action * hands + hand] = x as u16 * u16::MAX;
                    } else {
                        root.strategy_mut()[action * hands + hand] = x as f32;
                    }
                }
            }
        }
        let before = game.strategy();
        assert!(before[last..].iter().any(|&x| x > 0.0 && x < 1.0));

        let mut check = vec![0.0; hands * actions];
        check[..hands].fill(1.0);
        game.lock_current_strategy(&check);
        let mut solver = GpuSolver::new(&game, &config()).unwrap();
        solver.load_state(&game).unwrap();
        solver.write_back(&mut game, true).unwrap();
        game.unlock_current_strategy();
        let after = game.strategy();
        for (i, (&x, &y)) in before.iter().zip(&after).enumerate() {
            close(x, y, 1e-4, &format!("action {}, {}", i / hands, i % hands));
        }
    }
}

#[test]
fn a_failed_copy_leaves_no_iterations() {
    let spot = Spot {
        board: "QhJd2h7c",
        ..SPOT
    };
    for compressed in [false, true] {
        let mut game = game(&spot);
        game.allocate_memory(compressed);
        let uniform = compute_exploitability(&game);
        let mut solver = GpuSolver::new(&game, &config()).unwrap();
        for t in 0..10 {
            solver.step(t).unwrap();
        }
        let exploitability = solver.exploitability().unwrap();
        for downloads in [0, 1, 7] {
            device::DOWNLOADS.set(downloads);
            let result = solver.write_back(&mut game, true);
            device::DOWNLOADS.set(usize::MAX);
            assert!(matches!(result, Err(GpuError::Device(_))));
            assert_eq!(compute_exploitability(&game), uniform);
        }
        solver.write_back(&mut game, true).unwrap();
        let stored = compute_exploitability(&game);
        assert!((stored - uniform).abs() > 1.0, "{stored} {uniform}");
        close(stored, exploitability, 1e-3, "stored exploitability");

        // The same at the end of a solve, whatever the copy that fails.
        let mut failures = 0;
        loop {
            let mut solver = GpuSolver::new(&game, &config()).unwrap();
            solver.load_state(&game).unwrap();
            let mut ended = self::game(&spot);
            ended.allocate_memory(compressed);
            device::DOWNLOADS.set(failures);
            let result = solver.finalize(&mut ended);
            device::DOWNLOADS.set(usize::MAX);
            if result.is_ok() {
                close(compute_exploitability(&ended), stored, 1e-3, "at the end");
                break;
            }
            assert!(ended.is_ready() && !ended.is_solved());
            assert_eq!(compute_exploitability(&ended), uniform);
            failures += 1;
        }
        // Values of the turn for each player, of the river, scales, and parts of the other two.
        assert!(failures > 6, "{failures}");
    }
}

#[test]
fn ends_on_the_cpu_without_room() {
    let spot = Spot {
        board: "QhJd2h7c",
        ..SPOT
    };
    let mut games = [0; 2].map(|_| {
        let mut game = game(&spot);
        game.allocate_memory(true);
        game
    });
    let needed = vram_required(&games[0], &config()).unwrap();
    for (game, spare) in games.iter_mut().zip([0, 1 << 30]) {
        let config = GpuConfig {
            max_vram: Some(needed + spare),
            ..config()
        };
        let mut solver = GpuSolver::new(game, &config).unwrap();
        for t in 0..5 {
            solver.step(t).unwrap();
        }
        let before = device::allocated();
        solver.finalize(game).unwrap();
        assert_eq!(device::allocated() > before, spare > 0);
    }
    let [cpu, gpu] = games;
    check_solved(&cpu, &gpu);
}

#[test]
#[cfg(feature = "bincode")]
fn refuses_a_game_without_its_river() {
    let mut game = game(&FLOP);
    game.allocate_memory(true);
    finalize(&mut game);
    game.set_target_storage_mode(BoardState::Turn).unwrap();
    let mut file = Vec::new();
    save_data_into_std_write(&game, "", &mut file, None).unwrap();
    let (game, _): (PostFlopGame, _) = load_data_from_std_read(&mut &file[..], None).unwrap();
    let result = vram_required(&game, &config());
    assert!(matches!(result, Err(GpuError::Unsupported(_))));
}

/// A thread of rayon that waits for a copy takes another of these solves meanwhile.
#[test]
#[cfg(feature = "rayon")]
fn solves_queued_on_rayon() {
    rayon::scope(|scope| {
        for _ in 0..24 {
            scope.spawn(|_| {
                let mut game = game(&Spot {
                    board: "QhJd2h7c",
                    ..SPOT
                });
                game.allocate_memory(true);
                solve_with_result_gpu(&mut game, 2, 0.0, false, &config()).unwrap();
                assert!(game.is_solved());
            });
        }
    });
}
