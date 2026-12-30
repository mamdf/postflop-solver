use postflop_solver::gpu::*;
use postflop_solver::*;
use std::sync::atomic::Ordering::Relaxed;
pub fn spot(name: &str) -> (PostFlopGame, f32) {
    let (flop, turn, pot, stack, r0, r1, sizes, donk): (&str, &str, i32, i32, &str, &str, (&str, &str), bool) = match name {
        "SB003" => ("AsKd7s", "", 200, 900, "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,ATs,A5s,A4s,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
            "QQ,JJ,TT,99,88,77,66,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AQo,AJo,KQo", ("50%", "50%"), true),
        "SB001" => ("Ks5d2c", "", 50, 975, "ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,QTs,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,Q3s,Q2s,KJo,QJo,JJ,J9s,J8s,J7s,J6s,J5s,J4s,J3s,J2s,KTo,QTo,JTo,TT,T9s,T8s,T7s,T6s,T5s,T4s,T3s,T2s,A9o,K9o,Q9o,J9o,T9o,99,98s,97s,96s,95s,94s,93s,92s,A8o,K8o,Q8o,J8o,T8o,98o,88,87s,86s,85s,84s,83s,82s,A7o,K7o,Q7o,J7o,T7o,97o,87o,77,76s,75s,74s,73s,72s,A6o,K6o,Q6o,J6o,T6o,96o,86o,76o,66,65s,64s,63s,62s,A5o,K5o,95o,85o,75o,65o,55,54s,53s,52s,A4o,74o,64o,54o,44,43s,42s,A3o,33,32s,A2o,22",
            "AA,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,AKo,KK,KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,AQo,KQo,QQ,QJs,QTs,Q9s,Q8s,Q7s,Q6s,AJo,KJo,QJo,JJ,JTs,J9s,J8s,J7s,ATo,KTo,QTo,JTo,TT,T9s,T8s,T7s,T6s,A9o,K9o,Q9o,J9o,T9o,99,98s,97s,96s,95s,A8o,88,87s,86s,85s,84s,A7o,77,76s,75s,74s,A6o,66,65s,64s,63s,A5o,55,54s,44,33,22", ("50%", "50%"), true),
        // wide single raised pot from the turn
        "turn1" => ("Td9d6h", "Qc", 200, 900, "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s",
            "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+", ("60%, e, a", "2.5x"), false),
        "turn2" => ("Ks5d2c", "8h", 100, 975, "22+,A2s+,K2s+,Q2s+,J5s+,T6s+,96s+,85s+,75s+,64s+,53s+,A2o+,K9o+,Q9o+,J9o+,T9o",
            "22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,87s,76s,65s,A8o+,KTo+,QTo+,JTo", ("33%, 75%, 125%", "50%"), true),
        // small flops with other textures
        "mono" => ("JdTd9d", "", 60, 300, "TT-55,AQs-ATs,KTs+,QTs+,J9s+,T8s+,98s,87s,76s,AQo,KQo",
            "QQ-77,AKs-ATs,KTs+,QTs+,JTs,T9s,98s,AKo,AQo", ("50%", "60%"), false),
        "pair" => ("6h5s5c", "", 60, 400, "99-22,AJs-A8s,A5s,KTs+,QTs+,J9s+,T8s+,97s+,86s+,75s+,65s,54s,AJo",
            "TT+,88-55,AKs-ATs,A5s-A4s,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,65s,AKo,AQo", ("50%", "60%"), false),
        "dry" => ("Qs7h2c", "", 55, 500, "JJ-22,AJs-A2s,KTs+,Q9s+,J9s+,T8s+,98s,87s,76s,65s,KQo,QJo",
            "22+,ATs+,A5s-A2s,KTs+,Q9s+,J9s+,T9s,98s,87s,AJo+,KQo", ("50%", "70%"), true),
        "turn3" => ("AsKd7s", "4s", 200, 900, "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,ATs,A5s,A4s,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
            "QQ,JJ,TT,99,88,77,66,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AQo,AJo,KQo", ("50%", "50%"), true),
        "turn4" => ("8d6c3c", "8h", 60, 970, "22+,A2s+,K8s+,Q9s+,J8s+,T8s+,97s+,86s+,75s+,64s+,54s,ATo+,KJo+,QJo",
            "22+,A2s+,K6s+,Q8s+,J8s+,T7s+,97s+,86s+,76s,65s,54s,A9o+,KTo+,QTo+,JTo", ("50%, 100%", "60%"), false),
        "turn5" => ("6h5s5c", "Kd", 60, 200, "99-22,AJs-A2s,K8s+,Q9s+,J8s+,T8s+,97s+,86s+,75s+,65s,54s,A9o+,KTo+",
            "22+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,87s,76s,65s,ATo+,KJo+", ("33%, 75%", "60%"), true),
        _ => {
            // srp-<flop>, 3bp-<flop>, two-<flop> (two sizes)
            let (kind, flop) = name.split_once('-').expect(name);
            let bb = "22+,A2s+,K5s+,Q7s+,J7s+,T7s+,96s+,85s+,75s+,64s+,54s,A8o+,KTo+,QTo+,JTo";
            let bu = "22+,A2s+,K6s+,Q8s+,J8s+,T8s+,97s+,86s+,76s,65s,54s,A9o+,KTo+,QTo+,JTo";
            let (b3, c3) = ("TT+,AJs+,A5s-A3s,KTs+,QJs,JTs,T9s,AQo+,KQo", "QQ-55,AQs-A8s,A5s-A4s,KTs+,QTs+,JTs,T9s,98s,87s,76s,AQo-AJo,KQo");
            match kind {
                "srp" => (flop, "", 55, 975, bb, bu, ("50%", "60%"), false),
                "3bp" => (flop, "", 200, 900, b3, c3, ("33%, 75%", "60%"), false),
                "two" => (flop, "", 55, 400, bb, bu, ("33%, 100%", "60%"), false),
                _ => panic!("{name}"),
            }
        }
    };
    let cards = CardConfig { range: [r0.parse().unwrap(), r1.parse().unwrap()], flop: flop_from_str(flop).unwrap(),
        turn: if turn.is_empty() { NOT_DEALT } else { card_from_str(turn).unwrap() }, river: NOT_DEALT };
    let b: BetSizeOptions = sizes.try_into().unwrap();
    let b = [b.clone(), b];
    let d: Option<DonkSizeOptions> = donk.then(|| "50%".try_into().unwrap());
    let tree = TreeConfig { initial_state: if turn.is_empty() { BoardState::Flop } else { BoardState::Turn }, starting_pot: pot,
        effective_stack: stack, flop_bet_sizes: b.clone(), turn_bet_sizes: b.clone(), river_bet_sizes: b,
        turn_donk_sizes: d.clone(), river_donk_sizes: d,
        add_allin_threshold: if name.starts_with("SB") { 0.0 } else { 1.0 }, force_allin_threshold: if name.starts_with("SB") { 0.0 } else { 0.15 }, ..Default::default() };
    let g = PostFlopGame::with_config(cards, ActionTree::new(tree).unwrap()).unwrap();
    (g, pot as f32)
}

fn main() {
    // gpulab <spots> <16|32> <max iterations> <last target %> <check every> <variant> [variant...]
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bits16 = args[1] == "16";
    let most: u32 = args[2].parse().unwrap();
    let last: f32 = args[3].parse().unwrap();
    let check: u32 = args[4].parse().unwrap();
    let verify = std::env::var("VERIFY").is_ok();
    let curve = std::env::var("CURVE").is_ok();
    let targets = [1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.002, 0.001f32];
    let mut all = vec![vec![Vec::new(); targets.len()]; args.len() - 5];
    let mut time = vec![0.0f64; args.len() - 5];
    for name in args[0].split(',') {
        let (mut game, pot) = spot(name);
        let m = game.memory_usage();
        println!("== {name}: {:?} hands, {:.2} GiB", [game.private_cards(0).len(), game.private_cards(1).len()], if bits16 { m.1 } else { m.0 } as f64 / (1u64 << 30) as f64);
        let mut cfg = GpuConfig { compression: bits16, ..Default::default() };
        if let Ok(x) = std::env::var("BLOCKS") { cfg.river_blocks = x.parse().unwrap(); }
        game.allocate_memory(bits16);
        for (vi, v) in args[5..].iter().enumerate() {
            let l = Sched::parse(v);
            *SCHED.lock().unwrap() = Some(l.clone());
            if verify { game = spot(name).0; game.allocate_memory(bits16); }
            let mut s = GpuSolver::new(&game, &cfg).unwrap();
            let start = std::time::Instant::now();
            let (mut next, mut out, mut e, mut fine, mut checks) = (0, String::new(), 100.0f32, false, 0.0);
            let mut done = 0;
            if std::env::var("LINES").is_ok() {
                let mut t = 0;
                for stop in [10, 30, 60, 100, 200] {
                    while t < stop { s.step(t).unwrap(); t += 1; }
                    for own in 0..2 {
                        let l = s.lab_lines(own, t);
                        let all: usize = l.iter().map(|x| x.0).sum();
                        let part = |e: f64| 100.0 * l.iter().filter(|x| x.1 < e).map(|x| x.0).sum::<usize>() as f64 / all as f64;
                        println!("{name} t={t} traverser {own}: work below 1e-1 {:.0}% 1e-2 {:.0}% 1e-3 {:.0}% 1e-4 {:.0}% 1e-5 {:.0}% 0 {:.0}%", part(1e-1), part(1e-2), part(1e-3), part(1e-4), part(1e-5), part(1e-20));
                    }
                    t += 1;
                }
                continue;
            }
            if std::env::var("PROFILE").is_ok() {
                for t in 0..5 { s.step(t).unwrap(); }
                let p = s.profile_step(5).unwrap();
                let total: f64 = p.iter().map(|x| x.3).sum();
                println!("total {:.3} ms", total * 1e3);
                for (k, n, b, t) in p { println!("  {k:20} {n:4} launches {b:8} blocks {:.3} ms", t * 1e3); }
                continue;
            }
            for t in 0..most {
                let stride = if fine { 1 } else if t < l.n1 { l.s1 } else { l.s2 };
                STRIDE.store(stride, Relaxed);
                s.step(t).unwrap();
                done = t + 1;
                if (t + 1) % check == 0 || t + 1 == most {
                    let c = std::time::Instant::now();
                    e = s.exploitability().unwrap() / pot * 100.0;
                    checks += c.elapsed().as_secs_f64();
                    if curve { print!("{}:{e:.4} ", t + 1); }
                    if e as f64 <= l.x2 { fine = true; }
                    while next < targets.len() && e <= targets[next] { out += &format!(" {}:{}", targets[next], t + 1); all[vi][next].push((t + 1) as f64); next += 1; }
                    if e <= last { break; }
                }
            }
            for k in next..targets.len() { if targets[k] >= last { all[vi][k].push(most as f64 * 1.3); } }
            let sec = start.elapsed().as_secs_f64();
            print!("{name} [{v}]{out} | end {e:.5}% {sec:.3}s, {:.2} ms/it, checks {checks:.2}s", (sec - checks) / done as f64 * 1e3);
            time[vi] += sec;
            if verify { s.finalize(&mut game).unwrap(); print!(", stored {:.5}%", compute_exploitability(&game) / pot * 100.0); }
            println!();
        }
    }
    // geometric mean of the iterations to each target, over the spots
    for (vi, v) in args[5..].iter().enumerate() {
        print!("SUM {:7.2}s", time[vi]);
        for (k, x) in all[vi].iter().enumerate() {
            if !x.is_empty() { print!("  {}:{:.0}", targets[k], (x.iter().map(|x| x.ln()).sum::<f64>() / x.len() as f64).exp()); }
        }
        println!("  [{v}]");
    }
}
