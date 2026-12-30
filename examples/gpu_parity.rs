//! Solves random flops on the GPU and on the CPU and compares the exploitability and the EV.
//!
//! cargo run --release --features gpu --example gpu_parity -- [flops] [iterations] [--f32]
//!
//! Both runs drift apart from the rounding, to either side: on average the ratio of their
//! exploitabilities must be close to 1.

use postflop_solver::gpu::*;
use postflop_solver::*;

const RANGES: [&str; 2] = [
    "88+,A8s+,A5s-A2s:0.5,AJo+,ATo:0.75,K9s+,KQo,Q9s+,JTs,98s,87s",
    "TT-22,AJs-A5s,ATo+,KTs+,KQo,QTs+,J9s+,T8s+,97s+,76s,65s:0.5",
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let numbers: Vec<u32> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let flops = numbers.first().copied().unwrap_or(20);
    let iterations = numbers.get(1).copied().unwrap_or(200);
    let compressed = !args.iter().any(|a| a == "--f32");
    let config = GpuConfig::default();

    let mut seed = 1u32;
    let mut card = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 16) % 52) as Card
    };
    let (mut ratios, mut worst_ev) = (0f64, 0f32);
    println!("flop     exploitability GPU / CPU (% of the pot)    EV GPU / CPU");
    for _ in 0..flops {
        let mut flop = [card(), card(), card()];
        while flop[1] == flop[0] {
            flop[1] = card();
        }
        while flop[2] == flop[0] || flop[2] == flop[1] {
            flop[2] = card();
        }
        let [gpu, cpu] = [true, false].map(|on_gpu| {
            let mut game = build(flop);
            game.allocate_memory(compressed);
            let result = if on_gpu {
                solve_with_result_gpu(&mut game, iterations, 0.0, false, &config)
                    .expect("the GPU solves it")
            } else {
                solve_with_result(&mut game, iterations, 0.0, false)
            };
            // Of the strategy that the game got, whatever the GPU says.
            let exploitability = compute_exploitability(&game);
            let told = result.exploitability;
            assert!(
                (exploitability - told).abs() <= 1e-2 * exploitability,
                "the solve tells {told}, and what it stored has {exploitability}"
            );
            (exploitability, compute_current_ev(&game)[0])
        });
        ratios += (gpu.0 as f64 / cpu.0 as f64).ln();
        worst_ev = worst_ev.max((gpu.1 - cpu.1).abs());
        println!(
            "{}   {:.4} / {:.4} = {:.2}    {:.4} / {:.4}",
            flop.map(|c| card_to_string(c).unwrap()).concat(),
            gpu.0,
            cpu.0,
            gpu.0 / cpu.0,
            gpu.1,
            cpu.1
        );
    }
    println!(
        "mean ratio {:.3}, largest EV difference {worst_ev:.4}% of the pot",
        (ratios / flops as f64).exp()
    );
}

fn build(flop: [Card; 3]) -> PostFlopGame {
    let cards = CardConfig {
        range: RANGES.map(|r| r.parse().unwrap()),
        flop,
        turn: NOT_DEALT,
        river: NOT_DEALT,
    };
    let sizes = BetSizeOptions::try_from(("60%", "60%")).unwrap();
    let sizes = [sizes.clone(), sizes];
    // A pot of 100, so that chips are per cent.
    let tree = TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: 100,
        effective_stack: 250,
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
