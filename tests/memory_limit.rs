//! The limit is global, so these checks run in a process of their own and in one test.

use postflop_solver::*;

fn config() -> (CardConfig, ActionTree) {
    let cards = CardConfig {
        range: ["QQ".parse().unwrap(), "TT".parse().unwrap()],
        flop: flop_from_str("Ks7h2h").unwrap(),
        turn: card_from_str("4s").unwrap(),
        river: NOT_DEALT,
    };
    let sizes = BetSizeOptions::try_from(("50%", "")).unwrap();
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

#[test]
fn games_over_the_limit_are_refused() {
    let build = || {
        let (cards, tree) = config();
        PostFlopGame::with_config(cards, tree)
    };

    // An action tree of some GiB stops at the limit.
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

    set_memory_limit(Some(1000));
    let error = build().err().unwrap();
    assert!(
        error.starts_with("Not enough memory: the game tree"),
        "{error}"
    );

    let held = || {
        set_memory_limit(Some(1 << 40));
        (1 << 40) - memory_limit()
    };
    assert_eq!(held(), 0);
    // Allows `bytes` on top of what the live games hold.
    let allow = |bytes: u64| {
        set_memory_limit(Some(held() + bytes));
        assert_eq!(memory_limit(), bytes);
    };
    set_memory_limit(None);
    let mut game = build().unwrap();
    let counts = game.storage_counts();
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

    // A saved game needs the memory that it says, from the start of the load.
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
}
