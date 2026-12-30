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

    set_memory_limit(Some(1000));
    let error = build().err().unwrap();
    assert!(
        error.starts_with("Not enough memory: the game tree"),
        "{error}"
    );

    // Allows `bytes` on top of what the live games hold.
    let allow = |bytes: u64| {
        set_memory_limit(Some(1 << 40));
        let held = (1 << 40) - memory_limit();
        set_memory_limit(Some(held + bytes));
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
}
