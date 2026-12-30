//! Locked strategies of a game.

use super::device::{Buffer, Device};
use super::engine::place;
use super::plan::*;
use super::*;
use crate::interface::{Game, GameNode};
use crate::utility::into_par_iter;
use std::collections::HashMap;
use std::num::Wrapping;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Two hands that a swap of merged suits turns into each other may differ by this much in the
/// frequency of a locked action. That is a rounding error for the values of the all-ins, and the
/// strategies that a solve gives to such hands are not exactly the same.
const MERGED_SUITS_TOLERANCE: f32 = 1e-3;

/// Whether the locks play the same way with the suits that the game merges.
///
/// The CPU solver copies the values of a merged card from the card that stands for it, with the
/// hands of one player swapped. The tables of the all-ins before the river swap the hands of both,
/// which is only the same when the strategies are symmetric.
pub(super) fn keep_merged_suits(game: &PostFlopGame) -> bool {
    if game.locking_strategy.is_empty() || !game.merges_isomorphic_cards() {
        return true;
    }
    let config = &game.card_config;
    let root = config.flop.iter().chain([&config.turn, &config.river]);
    let mut ranks = [0u32; 4];
    for &card in root.filter(|&&card| card != NOT_DEALT) {
        ranks[card as usize & 3] |= 1 << (card >> 2);
    }
    let pairs = (0..4u8).flat_map(|b| (0..b).map(move |a| (a, b)));
    let merged = pairs.filter(|&(a, b)| {
        ranks[a as usize] == ranks[b as usize]
            && config.range.iter().all(|r| r.is_suit_isomorphic(a, b))
    });
    // The position of each hand of each player after swapping the suits.
    let swaps: Vec<_> = merged
        .map(|(a, b)| {
            let swap = |card: Card| match card & 3 {
                suit if suit == a => card - a + b,
                suit if suit == b => card - b + a,
                _ => card,
            };
            let hands = [0, 1].map(|player| {
                let cards = &game.private_cards[player];
                let position: HashMap<_, _> = cards.iter().zip(0usize..).collect();
                let swapped = cards.iter().map(|&(x, y)| {
                    let (x, y) = (swap(x), swap(y));
                    position.get(&(x.min(y), x.max(y))).copied()
                });
                swapped.collect::<Vec<_>>()
            });
            (a, b, hands)
        })
        .collect();
    let locks: Vec<_> = game.locking_strategy.iter().collect();
    into_par_iter(0..locks.len()).all(|i| {
        let (&index, lock) = locks[i];
        let node = game.node_arena[index].lock();
        // Cards dealt after the root. The swap has to leave the board of the node as it is.
        let dealt = [(node.turn, config.turn), (node.river, config.river)]
            .map(|(card, root)| (card != root).then_some(card));
        let on_board = |suit| dealt.iter().flatten().any(|&card| card & 3 == suit);
        let cards = &game.private_cards[node.player()];
        let blocked = |h: usize| {
            let (x, y) = cards[h];
            dealt.iter().flatten().any(|&card| card == x || card == y)
        };
        !node.is_locked
            || swaps.iter().all(|(a, b, hands)| {
                let swapped = hands[node.player()].iter().enumerate();
                on_board(*a)
                    || on_board(*b)
                    || swapped
                        .filter(|&(h, _)| !blocked(h))
                        .all(|(h, &other)| match other {
                            Some(other) => lock.chunks_exact(cards.len()).all(|action| {
                                (action[h] - action[other]).abs() <= MERGED_SUITS_TOLERANCE
                            }),
                            None => false,
                        })
            })
    })
}

/// A number that changes with the locks.
pub(super) fn fingerprint(game: &PostFlopGame) -> u64 {
    let locks: Vec<_> = game.locking_strategy.iter().collect();
    into_par_iter(0..locks.len())
        .map(|i| {
            let (&index, lock) = locks[i];
            if !game.node_arena[index].lock().is_locked {
                return Wrapping(0);
            }
            let bits = lock.iter().map(|x| x.to_bits() as u64);
            Wrapping(bits.fold(index as u64 + 1, |hash, x| {
                (hash ^ x)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(29)
            }))
        })
        .sum::<Wrapping<u64>>()
        .0
}

/// Values that the locks of a street take on the device.
pub(super) fn num_values(game: &PostFlopGame, street: &Street) -> usize {
    let mut values = 0;
    for node in street.nodes.iter().filter(|node| node.locked) {
        let Kind::Action { player, children } = &node.kind else {
            continue;
        };
        let locked = |&&i: &&u32| {
            let node = game.node_arena[i as usize].lock();
            !game.locking_strategy(&node).is_empty()
        };
        let boards = node.arena.iter().filter(locked).count();
        values += boards * children.len() * street.tables.stride[*player];
    }
    values
}

/// Uploads the locked strategies of a street in device order, and gives where the row of each board
/// begins for each locked node.
pub(super) fn upload(
    game: &PostFlopGame,
    device: &Device,
    street: &Street,
) -> Result<(Buffer, HashMap<usize, Vec<u64>>), GpuError> {
    let buffer = device.alloc(4 * num_values(game, street))?;
    let mut rows = HashMap::new();
    let tables = &street.tables;
    let mut end = 0;
    for (id, node) in street.nodes.iter().enumerate().filter(|(_, n)| n.locked) {
        let Kind::Action { player, children } = &node.kind else {
            continue;
        };
        let (stride, hands) = (tables.stride[*player], game.private_cards[*player].len());
        let na = children.len();
        // Only a node at a time, because the locks can take as much memory as the strategies.
        let mut data = Vec::new();
        let mut row = Vec::with_capacity(node.arena.len());
        for (b, &arena) in node.arena.iter().enumerate() {
            let arena = game.node_arena[arena as usize].lock();
            let lock = game.locking_strategy(&arena);
            if lock.is_empty() {
                row.push(u64::MAX);
                continue;
            }
            let at = data.len();
            row.push((end + at) as u64);
            data.resize(at + na * stride, -1.0f32);
            let order = &tables.order[tables.boards[b].tab as usize][*player];
            for a in 0..na {
                for (i, &h) in order.iter().enumerate() {
                    let x = lock[a * hands + h as usize];
                    if x.is_sign_positive() {
                        data[at + place(i, a, na)] = x;
                    }
                }
            }
        }
        device.upload(&buffer, end, &data)?;
        end += data.len();
        rows.insert(id, row);
    }
    Ok((buffer, rows))
}
