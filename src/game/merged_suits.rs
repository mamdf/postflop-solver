//! The hands that play the same in a game that merges suits.

use super::*;
use crate::interface::GameNode;
use std::collections::HashMap;

/// Two hands that differ only in merged suits may differ by this much in the frequency of a locked
/// action: it is taken for a rounding error of whoever computed the lock. That is 0.001, for locks
/// written with three decimals, and some room for the rounding of the frequencies themselves.
const TOLERANCE: f32 = 1.1e-3;

/// The suits that a game merges when it deals only one of several equivalent cards.
///
/// A solver copies the values of a merged card from the card that stands for it, with the hands of
/// one player swapped. That is only right if both players play the same with the hands that the swap
/// turns into each other. The iterations keep it so when it begins so, but they make the smallest
/// difference grow, and then neither the strategy nor the exploitability is that of the real game.
#[derive(Clone)]
pub(super) struct MergedSuits {
    /// Turn and river that the game begins with.
    root: [Card; 2],
    /// For each set of suits dealt after the root (a bit each) and each player, the hands that play
    /// the same as an earlier one, with the first of those.
    repeated: Vec<[Vec<(u16, u16)>; 2]>,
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
                    let position: HashMap<_, _> = cards.iter().zip(0u16..).collect();
                    let swapped = cards.iter().map(|&(x, y)| {
                        let (x, y) = (swap(x), swap(y));
                        position[&(x.min(y), x.max(y))]
                    });
                    swapped.collect::<Vec<_>>()
                });
                ([a, b], hands)
            })
            .collect();
        let repeated = (0..1 << 4).map(|dealt_suits| {
            // A swap has to leave the cards dealt after the root as they are.
            let swaps = swaps
                .iter()
                .filter(|(suits, _)| suits.iter().all(|suit| dealt_suits >> suit & 1 == 0));
            [0, 1].map(|player| {
                let mut first: Vec<u16> = (0..game.private_cards[player].len() as u16).collect();
                // Three suits need several rounds.
                loop {
                    let before = first.clone();
                    for (_, hands) in swaps.clone() {
                        for (hand, &other) in hands[player].iter().enumerate() {
                            first[hand] = first[hand].min(first[other as usize]);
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
            root,
        })
    }

    /// Hands of `player` that play the same as an earlier one at `node`, with the first of those.
    pub fn repeated(&self, node: &PostFlopNode, player: usize) -> &[(u16, u16)] {
        let dealt = self.dealt(node);
        let suits = dealt.fold(0, |suits, card| suits | 1 << (card & 3));
        &self.repeated[suits][player]
    }

    /// Cards dealt after the root on the way to a node.
    fn dealt(&self, node: &PostFlopNode) -> impl Iterator<Item = Card> {
        let cards = [node.turn, node.river].into_iter().zip(self.root);
        cards.filter_map(|(card, root)| (card != root).then_some(card))
    }

    /// The largest difference that `lock`, of the player of `node`, makes between hands that should
    /// play the same.
    pub fn asymmetry(&self, game: &PostFlopGame, node: &PostFlopNode, lock: &[f32]) -> f32 {
        let pairs: Vec<_> = self.locked_pairs(game, node).collect();
        let rows = lock.chunks_exact(game.private_cards[node.player()].len());
        let differences = rows.flat_map(|row| {
            // More than two hands can play the same, and any two of them count.
            let mut ends: Vec<_> = row.iter().map(|&x| (x, x)).collect();
            for &(hand, first) in &pairs {
                let (low, high) = &mut ends[first as usize];
                *low = low.min(row[hand as usize]);
                *high = high.max(row[hand as usize]);
            }
            ends.into_iter().map(|(low, high)| high - low)
        });
        differences.fold(0.0, f32::max)
    }

    /// Gives the hands that should play the same the mean of their locks, if these are almost equal.
    /// A lock that treats the suits in different ways is left as it is.
    pub fn even_out(&self, game: &PostFlopGame, node: &PostFlopNode, lock: &mut [f32]) {
        let asymmetry = self.asymmetry(game, node, lock);
        if asymmetry == 0.0 || asymmetry > TOLERANCE {
            return;
        }
        for row in lock.chunks_exact_mut(game.private_cards[node.player()].len()) {
            let mut sums: Vec<_> = row.iter().map(|&x| (x as f64, 1.0)).collect();
            for (hand, first) in self.locked_pairs(game, node) {
                let (sum, count) = &mut sums[first as usize];
                *sum += row[hand as usize] as f64;
                *count += 1.0;
            }
            for (hand, first) in self.locked_pairs(game, node) {
                let (sum, count) = sums[first as usize];
                row[hand as usize] = (sum / count) as f32;
                row[first as usize] = (sum / count) as f32;
            }
        }
    }

    /// [`repeated`](Self::repeated) for the player of `node`, without the hands that hold a dealt
    /// card, for which a lock can have anything.
    fn locked_pairs<'a>(
        &'a self,
        game: &'a PostFlopGame,
        node: &PostFlopNode,
    ) -> impl Iterator<Item = (u16, u16)> + 'a {
        let (player, dealt) = (node.player(), self.dealt(node).collect::<Vec<_>>());
        let pairs = self.repeated(node, player).iter().copied();
        pairs.filter(move |&(hand, _)| {
            let (x, y) = game.private_cards[player][hand as usize];
            !dealt.contains(&x) && !dealt.contains(&y)
        })
    }
}
