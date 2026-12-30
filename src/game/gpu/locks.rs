//! Locked strategies of a game.

use super::device::{Buffer, Device};
use super::plan::*;
use super::transfer::{into_par_chunks, place};
use super::*;
use crate::interface::Game;
use crate::utility::into_par_iter;
use std::collections::HashMap;
use std::num::Wrapping;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// For each hand of `player` in the rows of a street, the first of those that play the same.
pub(super) fn first_hands(
    merged: &MergedSuits,
    game: &PostFlopGame,
    street: &Street,
    player: usize,
) -> Vec<u16> {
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
        for &(hand, other) in merged.repeated(&node, player) {
            let places = (place[hand as usize], place[other as usize]);
            if let (Some(hand), Some(other)) = places {
                first[hand as usize] = other;
            }
        }
    });
    first
}

/// Whether the locks treat in different ways hands that should play the same.
pub(super) fn split_merged_suits(merged: &MergedSuits, game: &PostFlopGame) -> bool {
    let locks: Vec<_> = game.locking_strategy.iter().collect();
    into_par_iter(0..locks.len()).any(|i| {
        let (&index, lock) = locks[i];
        let node = game.node_arena[index].lock();
        node.is_locked && merged.asymmetry(game, &node, lock) > 0.0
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
