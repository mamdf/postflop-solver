//! The limit is global, so these checks run in a process of their own and in one test.

use postflop_solver::profile::*;
use postflop_solver::*;

fn config(bets: &str) -> (CardConfig, ActionTree) {
    let cards = CardConfig {
        range: ["QQ".parse().unwrap(), "TT".parse().unwrap()],
        flop: flop_from_str("Ks7h2h").unwrap(),
        turn: card_from_str("4s").unwrap(),
        river: NOT_DEALT,
    };
    let sizes = BetSizeOptions::try_from((bets, "")).unwrap();
    let tree = TreeConfig {
        initial_state: BoardState::Turn,
        starting_pot: 20,
        effective_stack: 60,
        turn_bet_sizes: [sizes.clone(), sizes.clone()],
        river_bet_sizes: [sizes.clone(), sizes],
        ..Default::default()
    };
    (cards, ActionTree::new(tree).unwrap())
}

/// What everything alive counts.
fn held() -> u64 {
    set_memory_limit(Some(1 << 40));
    (1 << 40) - memory_limit()
}

/// Allows `bytes` on top of what is alive.
fn allow(bytes: u64) {
    set_memory_limit(Some(held() + bytes));
    assert_eq!(memory_limit(), bytes);
}

#[test]
fn what_does_not_fit_is_refused() {
    action_trees();
    games();
    locks();
    bunching();
    loads();
}

fn action_trees() {
    // One of some GiB stops at the limit.
    set_memory_limit(Some(50 << 20));
    let sizes: Vec<String> = (1..=12).map(|i| format!("{}%", 10 * i)).collect();
    let sizes = BetSizeOptions::try_from((sizes.join(",").as_str(), "30%,50%,70%,100%")).unwrap();
    let error = ActionTree::new(TreeConfig {
        initial_state: BoardState::Turn,
        starting_pot: 10,
        effective_stack: 1000,
        turn_bet_sizes: [sizes.clone(), sizes.clone()],
        river_bet_sizes: [sizes.clone(), sizes],
        ..Default::default()
    })
    .err()
    .unwrap();
    assert!(
        error.starts_with("Not enough memory: the action tree"),
        "{error}"
    );

    assert_eq!(held(), 0);

    // Its lines count too, until they are removed.
    let (_, mut tree) = config("50%");
    let start = held();
    allow(20_000);
    let line = |amount| [Action::Bet(amount)];
    let refused = (15..60).find(|&amount| tree.add_line(&line(amount)).is_err());
    let refused = refused.unwrap();
    assert!(refused > 15);
    assert_eq!(tree.added_lines().len(), refused as usize - 15);
    let full = held();
    assert!(full > start && full <= start + 20_000);
    allow(20_000);
    tree.add_line(&line(refused)).unwrap();
    for amount in 15..=refused {
        tree.remove_line(&line(amount)).unwrap();
    }
    assert_eq!(held(), start);
    drop(tree);
    assert_eq!(held(), 0);
}

fn build() -> Result<PostFlopGame, String> {
    let (cards, tree) = config("50%");
    PostFlopGame::with_config(cards, tree)
}

fn games() {
    let (cards, tree) = config("50%");
    set_memory_limit(Some(1000));
    let error = PostFlopGame::with_config(cards, tree).err().unwrap();
    assert!(
        error.starts_with("Not enough memory: the game tree"),
        "{error}"
    );

    // What it will store is known before the tree is built.
    set_memory_limit(None);
    let mut expected = None;
    let (cards, tree) = config("50%");
    let refused = PostFlopGame::with_config_checked(cards, tree, true, |counts| {
        expected = Some(counts);
        Err("too large".into())
    });
    assert_eq!(refused.err().unwrap(), "too large");

    let mut game = build().unwrap();
    let counts = game.storage_counts();
    assert_eq!(expected, Some(counts));
    let elements = 2 * counts.num_storage + counts.num_storage_ip + counts.num_storage_chance;

    allow(4 * elements - 1);
    let error = game.try_allocate_memory(false).err().unwrap();
    assert!(error.starts_with("Not enough memory: the game"), "{error}");
    assert_eq!(game.is_memory_allocated(), None);
    game.try_allocate_memory(true).unwrap();
    solve_step(&game, 0);

    // Another game has to fit next to the first one, until that one is dropped.
    set_memory_limit(None);
    let mut other = build().unwrap();
    allow(2 * elements - 1);
    assert!(other.try_allocate_memory(true).is_err());
    drop(game);
    other.try_allocate_memory(true).unwrap();
    // The other format replaces the storage.
    allow(2 * elements);
    other.try_allocate_memory(false).unwrap();
}

fn locks() {
    set_memory_limit(None);
    let mut game = build().unwrap();
    let (nothing, root) = (uniform(&game, 0), uniform(&game, 1));
    assert!(evaluate_source(&mut PostFlopGame::new(), &nothing, fill()).is_err());
    game.allocate_memory(true);
    let free = held();
    let values = game.available_actions().len() * game.private_cards(0).len();
    for _ in 0..2 {
        game.lock_current_strategy(&vec![1.0; values]);
        assert_eq!(held(), free + 4 * values as u64);
    }
    game.unlock_current_strategy();
    assert_eq!(held(), free);

    // Only the locks that the source has need memory.
    allow(4 * values as u64 - 1);
    let error = evaluate_source(&mut game, &root, fill()).err();
    let error = error.unwrap();
    assert!(error.starts_with("Not enough memory: the locks"), "{error}");
    assert_eq!(held(), free);
    allow(4 * values as u64);
    let result = evaluate_source(&mut game, &root, fill()).unwrap();
    assert_eq!(result.report.players[0].locked, 1);
}

fn fill() -> EvaluateOptions {
    EvaluateOptions {
        fill_iterations: 1,
        ..Default::default()
    }
}

/// A uniform strategy for the first `num_nodes` nodes of the root, which are one or none.
fn uniform(game: &PostFlopGame, num_nodes: usize) -> StrategyProfile {
    let hands = [0, 1].map(|player| game.private_cards(player).to_vec());
    let mut profile = StrategyProfile::new("test", 20.0, hands).unwrap();
    for _ in 0..num_nodes {
        let actions = game.available_actions().into_iter();
        let actions: Vec<_> = actions.filter_map(ActionKey::from_action).collect();
        let strategy = vec![1.0; actions.len() * game.private_cards(0).len()];
        profile.push_node(vec![], 0, actions, &strategy).unwrap();
    }
    profile
}

fn bunching() {
    set_memory_limit(None);
    let mut game = build().unwrap();
    let mut data = BunchingData::new(&["72o".parse().unwrap()], game.card_config().flop).unwrap();
    data.process(false);
    let (free, bytes) = (held(), game.memory_usage_bunching());
    allow(bytes);
    let error = game.set_bunching_effect(&data).err().unwrap();
    assert!(
        error.starts_with("Not enough memory: the bunching"),
        "{error}"
    );
    assert_eq!(held(), free);
    allow(bytes / 5 * 8);
    game.set_bunching_effect(&data).unwrap();
    assert!(held() > free && held() <= free + bytes);
    game.reset_bunching_effect();
    assert_eq!(held(), free);
}

fn loads() {
    // A saved game needs the memory that it says, from the start of the load.
    set_memory_limit(None);
    let mut other = build().unwrap();
    other.allocate_memory(false);
    finalize(&mut other);
    let save = |game: &PostFlopGame| {
        let mut file = Vec::new();
        save_data_into_std_write(game, "", &mut file, None).unwrap();
        file
    };
    let load = |file: &[u8], max| {
        load_data_from_std_read::<PostFlopGame, _>(&mut &file[..], max).map(|(game, _)| game)
    };
    let (file, bytes) = (save(&other), other.target_memory_usage());
    drop(other);
    allow(bytes - 1);
    // An explicit maximum does not raise the limit.
    for max in [None, Some(1 << 40)] {
        let error = load(&file, max).err().unwrap();
        assert!(
            error.starts_with("Not enough memory: the saved data"),
            "{error}"
        );
    }
    allow(2 * bytes);
    assert!(load(&file, Some(bytes - 1)).is_err());
    assert!(load(&file[..file.len() / 2], None).is_err());
    assert_eq!(held(), 0);

    // Two loads at once do not take the same memory.
    allow(bytes * 3 / 2);
    let start = std::sync::Barrier::new(2);
    let loaded = std::thread::scope(|scope| {
        let loads = [0; 2].map(|_| {
            scope.spawn(|| {
                start.wait();
                load(&file, None)
            })
        });
        loads.map(|thread| thread.join().unwrap())
    });
    assert_eq!(loaded.iter().filter(|game| game.is_ok()).count(), 1);
    let mut game = loaded.into_iter().find_map(|game| game.ok()).unwrap();
    assert!(held() <= bytes);

    // A file without the river only counts what it has.
    game.set_target_storage_mode(BoardState::Turn).unwrap();
    let (file, small) = (save(&game), game.target_memory_usage());
    drop(game);
    assert!(small < bytes * 2 / 3, "{small} of {bytes}");
    allow(small);
    let game = load(&file, None).unwrap();
    assert!(held() <= small);
    assert_eq!(game.target_memory_usage(), small);
    drop(game);
    assert_eq!(held(), 0);

    // The file does not count the ICM utilities.
    set_memory_limit(None);
    // With few nodes the tables that it does count take more.
    let (cards, tree) = config("20%,30%,40%,50%,60%,80%,100%");
    let mut game = PostFlopGame::with_config(cards, tree).unwrap();
    game.set_tournament_icm_config(TournamentIcmConfig {
        stacks: vec![900.0, 450.0, 1500.0],
        payouts: vec![50, 30, 20],
        oop_seat: 0,
        ip_seat: 1,
    })
    .unwrap();
    game.allocate_memory(true);
    finalize(&mut game);
    let (file, bytes) = (save(&game), game.target_memory_usage());
    drop(game);
    allow(bytes);
    let error = load(&file, None).err().unwrap();
    assert!(error.starts_with("Not enough memory: the ICM"), "{error}");
    assert_eq!(held(), 0);
    allow(2 * bytes);
    load(&file, None).unwrap();
}
