//! Locked strategies of a game.

use super::device::{Buffer, Device};
use super::plan::*;
use super::transfer::{into_par_chunks, place};
use super::*;
use crate::interface::{Game, GameNode};
use crate::utility::into_par_iter;
use std::collections::HashMap;
use std::num::Wrapping;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Two hands that a swap of merged suits turns into each other may differ by this much in the
/// frequency of a locked action: with the tables of the all-ins that is still a rounding error.
pub(super) const MERGED_SUITS_TOLERANCE: f32 = 1e-3;

/// The suits that a game merges when it deals only one of several equivalent cards.
///
/// The CPU solver copies the values of a merged card from the card that stands for it, with the
/// hands of one player swapped. The tables of the all-ins before the river swap the hands of both,
/// which is only the same when the strategies are symmetric.
pub(super) struct MergedSuits {
    swaps: Vec<Swap>,
    /// Turn and river that the game begins with.
    root: [Card; 2],
    /// For each set of suits dealt after the root (a bit each) and each player, the hands that play
    /// the same as an earlier one, with the first of those.
    repeated: Vec<[Vec<(u16, u16)>; 2]>,
}

struct Swap {
    suits: [Card; 2],
    /// Position of each hand of each player after swapping the suits.
    hands: [Vec<Option<u32>>; 2],
}

impl Swap {
    /// The swap has to leave the cards dealt after the root as they are.
    fn applies(&self, dealt_suits: usize) -> bool {
        self.suits.iter().all(|suit| dealt_suits >> suit & 1 == 0)
    }
}

impl MergedSuits {
    pub fn of(game: &PostFlopGame) -> Option<Self> {
        if !game.merges_isomorphic_cards() {
            return None;
        }
        let config = &game.card_config;
        let root = [config.turn, config.river];
        let mut ranks = [0u32; 4];
        for &card in config.flop.iter().chain(&root) {
            if card != NOT_DEALT {
                ranks[card as usize & 3] |= 1 << (card >> 2);
            }
        }
        let pairs = (0..4u8).flat_map(|b| (0..b).map(move |a| (a, b)));
        let merged = pairs.filter(|&(a, b)| {
            ranks[a as usize] == ranks[b as usize]
                && config.range.iter().all(|r| r.is_suit_isomorphic(a, b))
        });
        let swaps: Vec<_> = merged
            .map(|(a, b)| {
                let swap = |card: Card| match card & 3 {
                    suit if suit == a => card - a + b,
                    suit if suit == b => card - b + a,
                    _ => card,
                };
                let hands = [0, 1].map(|player| {
                    let cards = &game.private_cards[player];
                    let position: HashMap<_, _> = cards.iter().zip(0u32..).collect();
                    let swapped = cards.iter().map(|&(x, y)| {
                        let (x, y) = (swap(x), swap(y));
                        position.get(&(x.min(y), x.max(y))).copied()
                    });
                    swapped.collect()
                });
                Swap {
                    suits: [a, b],
                    hands,
                }
            })
            .collect();
        let repeated = (0..1 << 4).map(|dealt_suits| {
            [0, 1].map(|player| {
                let mut first: Vec<u16> = (0..game.private_cards[player].len() as u16).collect();
                // Three suits need several rounds.
                loop {
                    let before = first.clone();
                    for swap in swaps.iter().filter(|swap| swap.applies(dealt_suits)) {
                        for (hand, &other) in swap.hands[player].iter().enumerate() {
                            if let Some(other) = other {
                                first[hand] = first[hand].min(first[other as usize]);
                            }
                        }
                    }
                    if first == before {
                        break;
                    }
                }
                let hands = (0..).zip(first);
                hands.filter(|(hand, first)| hand != first).collect()
            })
        });
        Some(Self {
            repeated: repeated.collect(),
            swaps,
            root,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.swaps.is_empty()
    }

    /// Cards dealt after the root on the way to a node.
    fn dealt(&self, node: &PostFlopNode) -> [Option<Card>; 2] {
        let [turn, river] = self.root;
        [(node.turn, turn), (node.river, river)].map(|(card, root)| (card != root).then_some(card))
    }

    fn dealt_suits(&self, node: &PostFlopNode) -> usize {
        let dealt = self.dealt(node);
        dealt
            .iter()
            .flatten()
            .fold(0, |suits, card| suits | 1 << (card & 3))
    }

    /// Hands of `player` that play the same as an earlier one at `node`, with the first of those.
    pub fn repeated(&self, node: &PostFlopNode, player: usize) -> &[(u16, u16)] {
        &self.repeated[self.dealt_suits(node)][player]
    }

    /// For each hand of `player` in the rows of a street, the first of those that play the same.
    pub fn first_hands(&self, game: &PostFlopGame, street: &Street, player: usize) -> Vec<u16> {
        let tables = &street.tables;
        let mut first = vec![0; tables.boards.len() * tables.stride[player]];
        let mut nodes = street.nodes.iter();
        let Some(any) = nodes.find(|node| matches!(node.kind, Kind::Action { .. })) else {
            return Vec::new();
        };
        into_par_chunks(&mut first, tables.stride[player]).for_each(|(board, first)| {
            first.iter_mut().zip(0..).for_each(|(x, i)| *x = i);
            let mut place = vec![None; game.private_cards[player].len()];
            for (&hand, i) in tables.order_of(board, player).iter().zip(0..) {
                place[hand as usize] = Some(i);
            }
            let node = game.node_arena[any.arena[board] as usize].lock();
            for &(hand, other) in self.repeated(&node, player) {
                let places = (place[hand as usize], place[other as usize]);
                if let (Some(hand), Some(other)) = places {
                    first[hand as usize] = other;
                }
            }
        });
        first
    }

    /// The largest difference that the locks make between hands that should play the same.
    pub fn asymmetry(&self, game: &PostFlopGame) -> f32 {
        let locks: Vec<_> = game.locking_strategy.iter().collect();
        let of_lock = |i: usize| {
            let (&index, lock) = locks[i];
            let node = game.node_arena[index].lock();
            if !node.is_locked {
                return 0.0;
            }
            let (dealt, suits) = (self.dealt(&node), self.dealt_suits(&node));
            let cards = &game.private_cards[node.player()];
            let blocked = |hand: usize| {
                let (x, y) = cards[hand];
                dealt.iter().flatten().any(|&card| card == x || card == y)
            };
            let mut worst = 0f32;
            for swap in self.swaps.iter().filter(|swap| swap.applies(suits)) {
                let swapped = swap.hands[node.player()].iter().enumerate();
                for (hand, &other) in swapped.filter(|&(hand, _)| !blocked(hand)) {
                    let Some(other) = other else {
                        return f32::INFINITY;
                    };
                    for action in lock.chunks_exact(cards.len()) {
                        worst = worst.max((action[hand] - action[other as usize]).abs());
                    }
                }
            }
            worst
        };
        let worst = into_par_iter(0..locks.len()).map(of_lock);
        #[cfg(feature = "rayon")]
        return worst.reduce(|| 0.0, f32::max);
        #[cfg(not(feature = "rayon"))]
        return worst.fold(0.0, f32::max);
    }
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
            let order = tables.order_of(b, *player);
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
