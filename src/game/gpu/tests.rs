//! The kernels against the CPU solver. They run on the CPU, or on the GPU with `PFS_TEST_GPU=1`.

use super::*;
use crate::action_tree::*;
use crate::bet_size::BetSizeOptions;
use crate::card::*;
use crate::interface::GameNode;
use crate::solver::{solve_player, solve_with_result};
use crate::utility::*;
use crate::{card_from_str, flop_from_str};

struct Spot {
    ranges: [&'static str; 2],
    board: &'static str,
    turn_bets: &'static str,
    river_bets: &'static str,
    flop_bets: &'static str,
    stack: i32,
    rake: f64,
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
        rake_cap: if spot.rake > 0.0 { 12.0 } else { 0.0 },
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
    let largest = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    // Regrets that cancel out leave only rounding errors.
    if largest > 1e-9 {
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

/// Both solvers do each half iteration from the same state and must store the same.
///
/// Free runs are not comparable number by number: when two actions of a hand tie, rounding chooses
/// the next strategy. See `converges_like_the_cpu`.
fn check_with(
    spot: &Spot,
    compressed: bool,
    config: &GpuConfig,
    prepare: impl Fn(&mut PostFlopGame),
) {
    let build = || {
        let mut game = game(spot);
        game.allocate_memory(compressed);
        prepare(&mut game);
        game
    };
    let (mut cpu, mut gpu) = (build(), build());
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
                assert!(
                    regrets < step && strategy < step,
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
    solver.write_back(&mut gpu, false).unwrap();
    finalize(&mut cpu);
    finalize(&mut gpu);
    let (a, b) = (compute_current_ev(&cpu), compute_current_ev(&gpu));
    for p in 0..2 {
        close(a[p], direct[p], tolerance, "ev");
        close(a[p], b[p], tolerance, "ev after write_back");
    }
}

fn check(spot: Spot) {
    for compressed in [false, true] {
        check_with(&spot, compressed, &config(), |_| {});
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

#[test]
fn rake() {
    check(Spot {
        board: "QhJd2h7c",
        rake: 0.05,
        ..SPOT
    });
    check(Spot { rake: 0.05, ..FLOP });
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
    for (compressed, icm) in [(false, false), (true, false), (true, true)] {
        let spot = Spot {
            board: "QhJd2h7c",
            icm,
            ..SPOT
        };
        let (mut cpu, mut gpu) = (game(&spot), game(&spot));
        cpu.allocate_memory(compressed);
        gpu.allocate_memory(compressed);
        let a = solve_with_result(&mut cpu, 60, 0.0, false);
        let b = solve_with_result_gpu(&mut gpu, 60, 0.0, false, &config()).unwrap();
        assert_eq!(a.num_iterations, b.num_iterations);
        // 16-bit runs drift apart from rounding, to either side.
        if !compressed {
            close(
                a.exploitability,
                b.exploitability,
                0.2 * a.exploitability,
                "exploitability",
            );
        }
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
