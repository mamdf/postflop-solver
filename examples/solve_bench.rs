//! Times whole solves and iterations of four large flops, on the CPU and on the GPU.
//!
//! cargo run --release --example solve_bench -- <solve|step> <SB001|SB003|srp|full> [options]
//!
//! `solve` goes to 0.1% of the pot, or to `--iterations N`. On the GPU it also tells the time to
//! prepare the game and to store the result, which the time of the solve leaves out. `step` gives the
//! time per iteration on the CPU, after two that warm up; for the GPU there is `gpu_bench`.
//!
//! Options: --gpu (needs `--features gpu`), --f32, --iterations N.
//!
//! The default build of the CPU solver has no AVX2: compare with `RUSTFLAGS="-C target-cpu=native"`.

use postflop_solver::*;
use std::time::Instant;

struct Spot {
    name: &'static str,
    ranges: [&'static str; 2],
    flop: &'static str,
    sizes: (&'static str, &'static str),
    pot: i32,
    stack: i32,
    /// Bet of the player out of position into the aggressor of the street before.
    donk: Option<&'static str>,
    /// `add_allin_threshold`, `force_allin_threshold` and `merging_threshold`.
    thresholds: [f64; 3],
}

const WHOLE: &str = "22+,A2+,K2+,Q2+,J2+,T2+,92+,82+,72+,62+,52+,42+,32";

const SPOTS: &[Spot] = &[
    // SB001 and SB003 of https://github.com/GTOSolve/benchmark, whose chips are of 0.1 blinds.
    Spot {
        name: "SB001",
        ranges: [
            "ATs-A2s,KJs-K2s,QTs-Q2s,KJo,QJo,JJ,J9s-J2s,KTo,QTo,JTo,TT,T9s-T2s,A9o,K9o,Q9o,J9o,T9o,\
             99,98s-92s,A8o,K8o,Q8o,J8o,T8o,98o,88,87s-82s,A7o,K7o,Q7o,J7o,T7o,97o,87o,77,76s-72s,\
             A6o,K6o,Q6o,J6o,T6o,96o,86o,76o,66,65s-62s,A5o,K5o,95o,85o,75o,65o,55,54s-52s,A4o,74o,\
             64o,54o,44,43s,42s,A3o,33,32s,A2o,22",
            "AA,AKs-A2s,AKo,KK,KQs-K4s,AQo,KQo,QQ,QJs-Q6s,AJo,KJo,QJo,JJ,JTs-J7s,ATo,KTo,QTo,JTo,\
             TT,T9s-T6s,A9o,K9o,Q9o,J9o,T9o,99,98s-95s,A8o,88,87s-84s,A7o,77,76s-74s,A6o,66,\
             65s-63s,A5o,55,54s,44,33,22",
        ],
        flop: "Ks5d2c",
        sizes: ("50%", "50%"),
        pot: 50,
        stack: 975,
        donk: Some("50%"),
        thresholds: [0.0; 3],
    },
    Spot {
        name: "SB003",
        ranges: [
            "AA-99,AKs-ATs,A5s,A4s,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
            "QQ-66,AQs-A9s,A5s,A4s,KQs-KTs,QJs,QTs,JTs,T9s,98s,87s,AQo,AJo,KQo",
        ],
        flop: "AsKd7s",
        sizes: ("50%", "50%"),
        pot: 200,
        stack: 900,
        donk: Some("50%"),
        thresholds: [0.0; 3],
    },
    // The two large spots of `gpu_bench`.
    Spot {
        name: "srp",
        ranges: [
            "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s",
            "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+",
        ],
        flop: "Td9d6h",
        sizes: ("33%, 75%", "60%"),
        pot: 60,
        stack: 970,
        donk: None,
        thresholds: [1.5, 0.2, 0.1],
    },
    Spot {
        name: "full",
        ranges: [WHOLE; 2],
        flop: "Ac9d2s",
        sizes: ("40%, 70%, a", "2.5x, a"),
        pot: 12,
        stack: 24,
        donk: None,
        thresholds: [1.5, 0.2, 0.1],
    },
];

fn build(spot: &Spot) -> PostFlopGame {
    let cards = CardConfig {
        range: spot.ranges.map(|r| r.parse().unwrap()),
        flop: flop_from_str(spot.flop).unwrap(),
        turn: NOT_DEALT,
        river: NOT_DEALT,
    };
    let sizes: BetSizeOptions = spot.sizes.try_into().unwrap();
    let sizes = [sizes.clone(), sizes];
    let donk: Option<DonkSizeOptions> = spot.donk.map(|s| s.try_into().unwrap());
    let [add_allin_threshold, force_allin_threshold, merging_threshold] = spot.thresholds;
    let tree = TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: spot.pot,
        effective_stack: spot.stack,
        flop_bet_sizes: sizes.clone(),
        turn_bet_sizes: sizes.clone(),
        river_bet_sizes: sizes,
        turn_donk_sizes: donk.clone(),
        river_donk_sizes: donk,
        add_allin_threshold,
        force_allin_threshold,
        merging_threshold,
        ..Default::default()
    };
    PostFlopGame::with_config(cards, ActionTree::new(tree).unwrap()).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let number = args.iter().position(|a| a == "--iterations");
    let number = number.map(|i| args[i + 1].parse::<u32>().expect("a number of iterations"));
    let compressed = !flag("--f32");

    for spot in SPOTS.iter().filter(|s| flag(s.name)) {
        let mut game = build(spot);
        let (f32_bytes, i16_bytes) = game.memory_usage();
        let bytes = if compressed { i16_bytes } else { f32_bytes };
        println!(
            "{}, {} bits, {:.2} GiB on the CPU",
            spot.name,
            if compressed { 16 } else { 32 },
            bytes as f64 / (1u64 << 30) as f64
        );
        game.allocate_memory(compressed);

        if flag("step") {
            time_steps(&game, number.unwrap_or(12));
            continue;
        }
        // Without a target when the iterations are given.
        let target = number.map_or(0.001 * spot.pot as f32, |_| 0.0);
        let most = number.unwrap_or(5000);
        let iterations = if flag("--gpu") {
            solve_on_gpu(&mut game, most, target, compressed)
        } else {
            let start = Instant::now();
            let result = solve_with_result(&mut game, most, target, false);
            println!("  CPU: {:.3} s", start.elapsed().as_secs_f64());
            result.num_iterations
        };
        println!(
            "  {iterations} iterations, exploitability on the CPU {:.4}% of the pot, EV {:.4}",
            compute_exploitability(&game) / spot.pot as f32 * 100.0,
            compute_current_ev(&game)[0]
        );
    }
}

fn time_steps(game: &PostFlopGame, iterations: u32) {
    (0..2).for_each(|t| solve_step(game, t));
    let mut ms: Vec<f64> = (2..2 + iterations.max(1))
        .map(|t| {
            let start = Instant::now();
            solve_step(game, t);
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    println!(
        "  CPU: {:.1} ms per iteration, the median of {} (from {:.1} to {:.1})",
        ms[ms.len() / 2],
        ms.len(),
        ms[0],
        ms[ms.len() - 1]
    );
}

/// `gpu::solve_with_result_gpu` with a clock at each part. Returns the iterations.
#[cfg(feature = "gpu")]
fn solve_on_gpu(game: &mut PostFlopGame, most: u32, target: f32, compression: bool) -> u32 {
    use postflop_solver::gpu::*;
    #[allow(unused_mut)]
    let mut config = GpuConfig {
        compression,
        ..Default::default()
    };
    // The kernels on the CPU, to try this program without a GPU.
    #[cfg(feature = "gpu-host")]
    if std::env::args().any(|a| a == "--host") {
        config.host = true;
        config.max_vram = Some(8 << 30);
    }
    // The first one also starts the GPU, some 0.15 s that are told apart.
    let start = Instant::now();
    drop(GpuSolver::new(game, &config).unwrap());
    let first = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut solver = GpuSolver::new(game, &config).unwrap();
    let ready = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut checks = ExploitabilityChecks::new(target);
    let mut exploitability = solver.exploitability().unwrap();
    let mut done = 0;
    while done < most && exploitability > target {
        solver.step(done).unwrap();
        done += 1;
        if checks.is_due(done) || done == most {
            exploitability = solver.exploitability().unwrap();
            checks.record(done, exploitability);
        }
    }
    let solve = start.elapsed().as_secs_f64();
    let vram = solver.vram_bytes() as f64 / (1u64 << 30) as f64;
    let start = Instant::now();
    solver.finalize(game).unwrap();
    println!(
        "  GPU: {solve:.3} s, {ready:.3} s to prepare it ({first:.3} s the first time) and {:.3} s to \
         store it, {vram:.2} GiB of VRAM",
        start.elapsed().as_secs_f64()
    );
    done
}

#[cfg(not(feature = "gpu"))]
fn solve_on_gpu(_: &mut PostFlopGame, _: u32, _: f32, _: bool) -> u32 {
    panic!("build it with --features gpu");
}
