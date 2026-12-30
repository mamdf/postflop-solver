//! Time per iteration on the GPU and on the CPU, on the spots of the runtime predictor.
//!
//! cargo run --release --features gpu --example gpu_bench -- [spot] [options]
//!
//! Options: --iterations N, --cpu N (iterations on the CPU, 0 skips it), --f32, --vram-gb X,
//! --blocks N, --profile (time per kernel), --trace N (exploitability every N iterations).

use postflop_solver::gpu::*;
use postflop_solver::*;
use std::time::Instant;

const RANGE_100: &str = "22+,A2+,K2+,Q2+,J2+,T2+,92+,82+,72+,62+,52+,42+,32";
const MULTI: (&str, &str) = ("40%, 70%, a", "2.5x, a");
const SINGLE: (&str, &str) = ("65%", "65%");

struct Spot {
    name: &'static str,
    ranges: [&'static str; 2],
    board: [&'static str; 3],
    sizes: (&'static str, &'static str),
    pot: i32,
    stack: i32,
}

const MEDIUM: [&str; 2] = ["AA-TT,AKs-AQs,AKo", "JJ-66,AQs-AJs,KQs-KJs,QJs"];
const SRP: [&str; 2] = [
    "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s",
    "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+",
];

const SPOTS: &[Spot] = &[
    Spot {
        name: "medium",
        ranges: MEDIUM,
        board: ["Ac9d2s", "", ""],
        sizes: SINGLE,
        pot: 12,
        stack: 24,
    },
    Spot {
        name: "ak",
        ranges: ["AK", "AK"],
        board: ["Ac9d2s", "", ""],
        sizes: MULTI,
        pot: 12,
        stack: 24,
    },
    Spot {
        name: "turn",
        ranges: MEDIUM,
        board: ["Ac9d2s", "Kh", ""],
        sizes: SINGLE,
        pot: 12,
        stack: 24,
    },
    Spot {
        name: "river",
        ranges: MEDIUM,
        board: ["Ac9d2s", "Kh", "Qh"],
        sizes: SINGLE,
        pot: 12,
        stack: 24,
    },
    Spot {
        name: "srp",
        ranges: SRP,
        board: ["Td9d6h", "", ""],
        sizes: ("33%, 75%", "60%"),
        pot: 60,
        stack: 970,
    },
    Spot {
        name: "srp-turn",
        ranges: SRP,
        board: ["Td9d6h", "Qc", ""],
        sizes: ("33%, 75%, 125%, a", "60%, a"),
        pot: 60,
        stack: 970,
    },
    Spot {
        name: "full",
        ranges: [RANGE_100; 2],
        board: ["Ac9d2s", "", ""],
        sizes: MULTI,
        pot: 12,
        stack: 24,
    },
];

fn build(spot: &Spot) -> PostFlopGame {
    let card = |s: &str| {
        if s.is_empty() {
            NOT_DEALT
        } else {
            card_from_str(s).unwrap()
        }
    };
    let [flop, turn, river] = spot.board;
    let cards = CardConfig {
        range: spot.ranges.map(|r| r.parse().unwrap()),
        flop: flop_from_str(flop).unwrap(),
        turn: card(turn),
        river: card(river),
    };
    let sizes: BetSizeOptions = spot.sizes.try_into().unwrap();
    let sizes = [sizes.clone(), sizes];
    let tree = TreeConfig {
        initial_state: match (turn, river) {
            ("", _) => BoardState::Flop,
            (_, "") => BoardState::Turn,
            _ => BoardState::River,
        },
        starting_pot: spot.pot,
        effective_stack: spot.stack,
        flop_bet_sizes: sizes.clone(),
        turn_bet_sizes: sizes.clone(),
        river_bet_sizes: sizes,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.2,
        merging_threshold: 0.1,
        ..Default::default()
    };
    PostFlopGame::with_config(cards, ActionTree::new(tree).unwrap()).unwrap()
}

fn main() {
    let mut names = Vec::new();
    let mut config = GpuConfig::default();
    let (mut iterations, mut cpu_iterations, mut compressed) = (100u32, 5u32, true);
    let mut profile = false;
    let mut trace = 0;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .and_then(|x| x.parse::<f64>().ok())
                .expect("a number")
        };
        match arg.as_str() {
            "--iterations" => iterations = value() as u32,
            "--cpu" => cpu_iterations = value() as u32,
            "--vram-gb" => config.max_vram = Some((value() * (1u64 << 30) as f64) as u64),
            "--blocks" => config.river_blocks = value() as usize,
            "--f32" => compressed = false,
            "--trace" => trace = value() as u32,
            "--profile" => profile = true,
            #[cfg(feature = "gpu-host")]
            "--host" => config.host = true,
            _ => names.push(arg),
        }
    }
    config.compression = compressed;
    // So that only the first game opens the GPU.
    set_gpu_idle_time(std::time::Duration::from_secs(60));
    match gpu_info(&config) {
        Ok(gpu) => println!(
            "{}: {:.1} of {:.1} GiB free",
            gpu.name,
            gpu.free_bytes as f64 / (1u64 << 30) as f64,
            gpu.total_bytes as f64 / (1u64 << 30) as f64
        ),
        Err(e) => return println!("{e}"),
    }

    for spot in SPOTS {
        let chosen = names.iter().any(|n| n == spot.name || n == "all");
        if !chosen && !(names.is_empty() && spot.name != "full") {
            continue;
        }
        let mut game = build(spot);
        let (f32_bytes, i16_bytes) = game.memory_usage();
        let host = if compressed { i16_bytes } else { f32_bytes };
        println!(
            "\n{}: {:.2} GiB on the CPU",
            spot.name,
            host as f64 / (1u64 << 30) as f64
        );
        game.allocate_memory(compressed);

        let start = Instant::now();
        let mut solver = match GpuSolver::new(&game, &config) {
            Ok(solver) => solver,
            Err(e) => {
                println!("  {e}");
                continue;
            }
        };
        println!(
            "  GPU: {:.2} GiB of VRAM, ready in {:.3} s",
            solver.vram_bytes() as f64 / (1u64 << 30) as f64,
            start.elapsed().as_secs_f64()
        );
        let percent = |exploitability: f32| exploitability / spot.pot as f32 * 100.0;
        if trace > 0 {
            println!("  iterations: exploitability on the GPU and on the CPU");
            for t in 0..cpu_iterations {
                solver.step(t).unwrap();
                solve_step(&game, t);
                if (t + 1) % trace == 0 {
                    let (a, b) = (
                        solver.exploitability().unwrap(),
                        compute_exploitability(&game),
                    );
                    println!("  {:6}: {:.4}% {:.4}%", t + 1, percent(a), percent(b));
                }
            }
            continue;
        }
        let start = Instant::now();
        for t in 0..iterations {
            solver.step(t).unwrap();
        }
        let gpu_ms = start.elapsed().as_secs_f64() * 1e3 / iterations as f64;
        let start = Instant::now();
        let exploitability = solver.exploitability().unwrap();
        println!(
            "  GPU: {gpu_ms:.3} ms per iteration, exploitability after {iterations}: \
             {:.4}% of the pot ({:.1} ms)",
            exploitability / spot.pot as f32 * 100.0,
            start.elapsed().as_secs_f64() * 1e3
        );
        let ev = solver.current_ev().unwrap();
        println!("  GPU: EV of the first player: {:.4}", ev[0]);
        if profile {
            for (kernel, launches, blocks, seconds) in solver.profile_step(iterations).unwrap() {
                let ms = seconds * 1e3;
                println!("    {kernel:20} {launches:5} launches {blocks:9} blocks {ms:9.3} ms");
            }
        }
        let start = Instant::now();
        solver.write_back(&mut game, false).unwrap();
        println!(
            "  GPU: strategy copied back in {:.3} s",
            start.elapsed().as_secs_f64()
        );
        if cpu_iterations > 0 {
            let on_cpu = compute_exploitability(&game);
            println!(
                "  CPU: exploitability of the GPU strategy: {:.4}% of the pot",
                on_cpu / spot.pot as f32 * 100.0
            );
            let start = Instant::now();
            for t in 0..cpu_iterations {
                solve_step(&game, t);
            }
            let cpu_ms = start.elapsed().as_secs_f64() * 1e3 / cpu_iterations as f64;
            println!(
                "  CPU: {cpu_ms:.3} ms per iteration; the GPU is {:.1}x faster",
                cpu_ms / gpu_ms
            );
            println!(
                "  CPU: exploitability after {cpu_iterations}: {:.4}% of the pot",
                compute_exploitability(&game) / spot.pot as f32 * 100.0
            );
            let ev = compute_current_ev(&game);
            println!("  CPU: EV of the first player: {:.4}", ev[0]);
        }
        let start = Instant::now();
        solver.finalize(&mut game).unwrap();
        println!(
            "  GPU: strategy and values stored in {:.3} s",
            start.elapsed().as_secs_f64()
        );
    }
}
