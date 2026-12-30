//! Hand orders and lookup tables of each street.
//!
//! On the device a hand vector only holds the hands that the board does not block. On the river
//! they are sorted by strength, so the weaker hands of a hand are a prefix; on the other streets
//! they keep the order of `private_cards`. Vectors are padded to a stride multiple of 4. The rows
//! of the padding hands lead to entries that cancel out, so that the kernels need no check.
//!
//! Positions are byte offsets in arrays of 32-bit words.

use super::abi::*;
use crate::card::*;
use crate::game::PostFlopGame;
use crate::utility::into_par_iter;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Boards of one street.
#[derive(Default)]
pub(super) struct StreetBoards {
    /// 0: flop, 1: turn, 2: river.
    pub street: usize,
    pub boards: Vec<BoardDesc>,
    /// Board of the hand table rows.
    pub num_tabs: usize,
    /// Per table row and player, the hands (indices of `private_cards`) in device order.
    pub order: Vec<[Vec<u16>; 2]>,
    pub stride: [usize; 2],
    /// First board of each board of the parent street, plus the end. Empty on the root street,
    /// but for the river, whose parent is then the same board.
    pub first_child: Vec<u32>,
    /// Cards per parent board in `back`, merged suits included.
    pub num_cards: usize,

    pub cards: [Vec<u32>; 2],
    pub same: [Vec<u16>; 2],
    pub lohi: [Vec<u32>; 2],
    pub pos: [Vec<u32>; 2],
    pub list: [Vec<u16>; 2],
    pub start: [Vec<u32>; 2],
    pub gather: [Vec<u16>; 2],
    pub back: [Vec<u16>; 2],
    pub back_board: Vec<u32>,
}

impl StreetBoards {
    /// The hands of a player on a board, in device order.
    pub fn order_of(&self, board: usize, player: usize) -> &[u16] {
        &self.order[self.boards[board].tab as usize][player]
    }

    pub fn bytes(&self) -> u64 {
        let mut n = self.boards.len() * 16;
        n += (self.back_board.len() + self.first_child.len()) * 4;
        for p in 0..2 {
            n += 4 * (self.cards[p].len() + self.lohi[p].len() + self.pos[p].len());
            n += 2 * (self.same[p].len() + self.list[p].len()) + 4 * self.start[p].len();
            n += 2 * (self.gather[p].len() + self.back[p].len());
        }
        n as u64
    }
}

fn round_up(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

/// Fills `rows` equal rows of a new vector in parallel.
fn fill_rows<T: Copy + Default + Send>(
    rows: usize,
    len: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) -> Vec<T> {
    let mut out = vec![T::default(); rows * len];
    if len == 0 {
        return out;
    }
    #[cfg(feature = "rayon")]
    out.par_chunks_exact_mut(len)
        .enumerate()
        .for_each(|(i, row)| f(i, row));
    #[cfg(not(feature = "rayon"))]
    out.chunks_exact_mut(len)
        .enumerate()
        .for_each(|(i, row)| f(i, row));
    out
}

/// Two byte offsets in one word.
fn pair(low: usize, high: usize) -> u32 {
    low as u32 | (high as u32) << 16
}

fn positions(order: &[u16], num_hands: usize) -> Vec<u16> {
    let mut pos = vec![u16::MAX; num_hands];
    for (i, &h) in order.iter().enumerate() {
        pos[h as usize] = i as u16;
    }
    pos
}

/// Boards and tables of every street from the root street to the river.
pub(super) fn build_streets(game: &PostFlopGame) -> Vec<StreetBoards> {
    let root_turn = game.card_config.turn;
    let root_river = game.card_config.river;
    let flop = game.card_config.flop;
    let mut streets = Vec::new();

    // cards dealt so far on each board, to build the next street
    let mut dealt: Vec<(Card, Card)> = vec![(root_turn, root_river)];
    let mut street = match (root_turn, root_river) {
        (NOT_DEALT, _) => 0,
        (_, NOT_DEALT) => 1,
        _ => 2,
    };
    let mut parent: Option<(Vec<(Card, Card)>, usize)> = None;

    loop {
        let mut s = StreetBoards {
            street,
            ..Default::default()
        };

        // table rows
        let mut tab_of_pair = vec![NONE; 52 * 51 / 2];
        for (b, &(turn, river)) in dealt.iter().enumerate() {
            let tab = if street == 2 {
                let slot = &mut tab_of_pair[card_pair_to_index(turn, river)];
                if *slot == NONE {
                    *slot = s.order.len() as u32;
                    let strength = &game.hand_strength[card_pair_to_index(turn, river)];
                    s.order.push([0, 1].map(|p| {
                        let items = &strength[p];
                        items[1..items.len() - 1].iter().map(|x| x.index).collect()
                    }));
                }
                *slot
            } else {
                s.order.push(if street == 1 {
                    game.valid_indices_turn[turn as usize].clone()
                } else {
                    game.valid_indices_flop.clone()
                });
                b as u32
            };
            s.boards.push(BoardDesc {
                parent: 0,
                tab,
                n: [0, 1].map(|p| s.order[tab as usize][p].len() as u16),
                cards: [0, 1],
            });
        }
        s.num_tabs = s.order.len();
        for p in 0..2 {
            let longest = s.order.iter().map(|o| o[p].len()).max().unwrap_or(0);
            s.stride[p] = round_up(longest.max(1), 4);
        }
        build_hand_tables(game, &mut s, &dealt);

        if let Some((parents, parent_index)) = &parent {
            link_parent(game, &mut s, &streets[*parent_index], parents, &dealt);
        } else if street == 2 {
            link_to_itself(&mut s);
        }

        if street == 2 {
            streets.push(s);
            return streets;
        }

        // deal the next street
        let mut next = Vec::new();
        for &(turn, _) in &dealt {
            let mut mask: u64 = flop.iter().map(|&c| 1u64 << c).sum();
            let skipped = if street == 0 {
                &game.isomorphism_card_turn
            } else {
                mask |= 1 << turn;
                &game.isomorphism_card_river[turn as usize & 3]
            };
            mask |= skipped.iter().map(|&c| 1u64 << c).sum::<u64>();
            for card in (0..52).filter(|c| mask & (1u64 << c) == 0) {
                next.push(if street == 0 {
                    (card, NOT_DEALT)
                } else {
                    (turn, card)
                });
            }
        }
        streets.push(s);
        parent = Some((std::mem::replace(&mut dealt, next), streets.len() - 1));
        street += 1;
    }
}

/// `cards` for every street; the strength tables for the river.
fn build_hand_tables(game: &PostFlopGame, s: &mut StreetBoards, dealt: &[(Card, Card)]) {
    let hands = &game.private_cards;
    for own in 0..2 {
        let opp = own ^ 1;
        let (sp, so) = (s.stride[own], s.stride[opp]);
        let order = &s.order;

        s.cards[own] = fill_rows(s.num_tabs, sp, |tab, row| {
            row.fill(pair(8 * ALL_CARDS, 8 * DUMMY_CARD));
            for (cell, &h) in row.iter_mut().zip(&order[tab][own]) {
                let (c1, c2) = hands[own][h as usize];
                *cell = pair(8 * c1 as usize, 8 * c2 as usize);
            }
        });
        s.same[own] = fill_rows(s.num_tabs, sp, |tab, row| {
            let pos = positions(&order[tab][opp], hands[opp].len());
            row.fill(4 * so as u16);
            for (cell, &h) in row.iter_mut().zip(&order[tab][own]) {
                let same = game.same_hand_index[own][h as usize];
                if same != u16::MAX {
                    *cell = 4 * pos[same as usize];
                }
            }
        });
        if s.street != 2 {
            continue;
        }

        let mut strengths = vec![None; s.num_tabs];
        for (b, &(turn, river)) in dealt.iter().enumerate() {
            strengths[s.boards[b].tab as usize] =
                Some(&game.hand_strength[card_pair_to_index(turn, river)]);
        }

        // per card, the hands of player `own` that hold it, in ascending strength
        let rows: Vec<(Vec<u16>, Vec<u32>)> = into_par_iter(0..s.num_tabs)
            .map(|tab| {
                let mut per_card = vec![Vec::new(); DUMMY_CARD];
                for (i, &h) in order[tab][own].iter().enumerate() {
                    let (c1, c2) = hands[own][h as usize];
                    per_card[c1 as usize].push(4 * i as u16);
                    per_card[c2 as usize].push(4 * i as u16);
                }
                let mut list = Vec::with_capacity(2 * sp);
                let mut start = Vec::with_capacity(DUMMY_CARD);
                for cards in &per_card {
                    start.push(pair(4 * list.len(), 4 * (list.len() + cards.len())));
                    list.extend_from_slice(cards);
                }
                list.resize(2 * sp, 4 * sp as u16);
                (list, start)
            })
            .collect();
        for (list, start) in &rows {
            s.list[own].extend_from_slice(list);
            s.start[own].extend_from_slice(start);
        }

        // for each hand of `own`, how many hands of the opponent are weaker (`lo`) and weaker or
        // equal (`hi`), over all hands and over those that hold each of its cards
        let tables: Vec<(Vec<u32>, Vec<u32>)> = into_par_iter(0..s.num_tabs)
            .map(|tab| {
                let strength = strengths[tab].unwrap();
                let mine = &strength[own][1..strength[own].len() - 1];
                let theirs = &strength[opp][1..strength[opp].len() - 1];
                let mut start = [0; DUMMY_CARD + 1];
                for item in theirs {
                    let (c1, c2) = hands[opp][item.index as usize];
                    start[c1 as usize + 1] += 1;
                    start[c2 as usize + 1] += 1;
                }
                for c in 0..DUMMY_CARD {
                    start[c + 1] += start[c];
                }

                let mut lohi = vec![0; sp];
                let mut pos = vec![0; 2 * sp];
                let end = 4 * start[DUMMY_CARD];
                pos[sp + mine.len()..].fill(pair(end, end));
                let mut sweep = |strict: bool, shift: u32| {
                    let mut at = start;
                    let mut i = 0;
                    for (j, item) in mine.iter().enumerate() {
                        while i < theirs.len()
                            && (theirs[i].strength < item.strength
                                || (!strict && theirs[i].strength == item.strength))
                        {
                            let (c1, c2) = hands[opp][theirs[i].index as usize];
                            at[c1 as usize] += 1;
                            at[c2 as usize] += 1;
                            i += 1;
                        }
                        let (c1, c2) = hands[own][item.index as usize];
                        let mask = !(0xffffu32 << shift);
                        let put = |cell: &mut u32, v: usize| {
                            *cell = *cell & mask | (4 * v as u32) << shift;
                        };
                        put(&mut lohi[j], i);
                        put(&mut pos[j], at[c1 as usize]);
                        put(&mut pos[sp + j], at[c2 as usize]);
                    }
                };
                sweep(true, 0);
                sweep(false, 16);
                (lohi, pos)
            })
            .collect();
        for (lohi, pos) in &tables {
            s.lohi[own].extend_from_slice(lohi);
            s.pos[own].extend_from_slice(pos);
        }
    }
}

/// The river kernel starts from a chance node. A game that begins on the river gets one that deals
/// a single card and keeps every hand in its place.
fn link_to_itself(s: &mut StreetBoards) {
    s.first_child = vec![0, 1];
    s.num_cards = 1;
    s.back_board = vec![0];
    for p in 0..2 {
        s.gather[p] = (0..s.stride[p] as u16).map(|i| 4 * i).collect();
        s.back[p] = s.gather[p].clone();
    }
}

/// Tables between a street and its parent.
fn link_parent(
    game: &PostFlopGame,
    s: &mut StreetBoards,
    up: &StreetBoards,
    parents: &[(Card, Card)],
    dealt: &[(Card, Card)],
) {
    let from_flop = up.street == 0;
    let mut b = 0;
    for (pb, &(turn, _)) in parents.iter().enumerate() {
        s.first_child.push(b as u32);
        while b < dealt.len() && (from_flop || dealt[b].0 == turn) {
            s.boards[b].parent = pb as u32;
            b += 1;
        }
    }
    s.first_child.push(b as u32);

    // child of the parent street's board and swap list of each card that the chance node deals
    let merged = |turn: Card| -> (&[u8], Vec<&[Vec<(u16, u16)>; 2]>) {
        if from_flop {
            let swaps = game.isomorphism_card_turn.iter();
            (
                &game.isomorphism_ref_turn,
                swaps
                    .map(|&c| &game.isomorphism_swap_turn[c as usize & 3])
                    .collect(),
            )
        } else {
            let suit = turn as usize & 3;
            let swaps = game.isomorphism_card_river[suit].iter();
            (
                &game.isomorphism_ref_river[turn as usize],
                swaps
                    .map(|&c| &game.isomorphism_swap_river[suit][c as usize & 3])
                    .collect(),
            )
        }
    };
    let cards_of = |pb: usize| {
        let real = (s.first_child[pb + 1] - s.first_child[pb]) as usize;
        real + merged(parents[pb].0).0.len()
    };
    s.num_cards = (0..parents.len()).map(cards_of).max().unwrap_or(0);
    let nc = s.num_cards;

    // child board and card number, so that the cards of the same board are together
    let mut cards = vec![(NONE, 0); parents.len() * nc];
    for (pb, &(turn, _)) in parents.iter().enumerate() {
        let first = s.first_child[pb];
        let real = first..s.first_child[pb + 1];
        let refs = merged(turn).0.iter().map(|&i| first + i as u32);
        let row = &mut cards[pb * nc..(pb + 1) * nc];
        for (cell, (c, child)) in row.iter_mut().zip(real.clone().chain(refs).enumerate()) {
            *cell = (child, c);
        }
        row.sort_unstable();
        for board in real {
            let first = row.partition_point(|x| x.0 < board);
            let end = row.partition_point(|x| x.0 <= board);
            s.boards[board as usize].cards = [first as u16, end as u16];
        }
    }
    s.back_board = cards.iter().map(|x| x.0).collect();

    for p in 0..2 {
        let num_hands = game.private_cards[p].len();
        let up_pos: Vec<Vec<u16>> = up
            .order
            .iter()
            .map(|o| positions(&o[p], num_hands))
            .collect();
        let pos: Vec<Vec<u16>> = s
            .order
            .iter()
            .map(|o| positions(&o[p], num_hands))
            .collect();
        let (stride, up_stride) = (s.stride[p], up.stride[p]);

        s.gather[p] = fill_rows(s.boards.len(), stride, |b, row| {
            let board = &s.boards[b];
            let up_tab = up.boards[board.parent as usize].tab as usize;
            row.fill(4 * up_stride as u16);
            for (cell, &h) in row.iter_mut().zip(&s.order[board.tab as usize][p]) {
                *cell = 4 * up_pos[up_tab][h as usize];
            }
        });

        s.back[p] = fill_rows(parents.len() * nc, up_stride, |i, row| {
            let pb = i / nc;
            row.fill(4 * stride as u16);
            let (child, c) = cards[i];
            if child == NONE {
                return;
            }
            let real = (s.first_child[pb + 1] - s.first_child[pb]) as usize;
            let mut source: Vec<u16> = (0..num_hands as u16).collect();
            if c >= real {
                for &(x, y) in &merged(parents[pb].0).1[c - real][p] {
                    source.swap(x as usize, y as usize);
                }
            }
            let child_pos = &pos[s.boards[child as usize].tab as usize];
            let up_tab = up.boards[pb].tab as usize;
            for (cell, &h) in row.iter_mut().zip(&up.order[up_tab][p]) {
                let at = child_pos[source[h as usize] as usize];
                if at != u16::MAX {
                    *cell = 4 * at;
                }
            }
        });
    }
}
