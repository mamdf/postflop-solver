//! Moves strategies, regrets and values between the device and the game.

use super::abi::*;
use super::device::*;
use super::engine::{threads_for, GpuSolver, Mode, Shape};
use super::locks;
use super::plan::*;
use super::*;
use crate::interface::*;
use crate::utility::{encode_signed_slice, finalize, into_par_iter};
use std::ops::Range;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// A node of the betting tree with a player to act, on one board.
struct Row<'a> {
    node: &'a TreeNode,
    player: usize,
    actions: usize,
    board: usize,
    stride: usize,
    /// Hands of the player in the order of the device.
    order: &'a [u16],
    /// Hands that the kernels go through: on the flop and turn, also the padding.
    seen: usize,
}

impl Row<'_> {
    fn arena(&self) -> u32 {
        self.node.arena[self.board]
    }

    /// Its elements in the regret array of the device.
    fn regrets(&self) -> Range<usize> {
        let len = self.actions * self.stride;
        let at = self.node.store as usize + self.board * len;
        at..at + len
    }

    /// The same for the strategy sums.
    fn sums(&self, compressed: bool) -> Range<usize> {
        let len = sum_rows(self.actions, compressed) * self.stride;
        let at = self.node.sums as usize + self.board * len;
        at..at + len
    }

    /// The scales of the chunks of its first `hands`. Those that the kernels never see are old.
    fn scales<'s>(&self, scales: &'s [f32], hands: usize) -> &'s [f32] {
        let first = self.node.scale as usize + self.board * chunks(self.stride);
        &scales[first..][..chunks(hands)]
    }

    /// Writes `values` in the order of the CPU. `same`: as for [`merge`].
    fn write<T: Copy + Default>(&self, values: &[T], to: &mut [T], same: &[(u16, u16)]) {
        let (na, hands) = (self.actions, to.len() / self.actions);
        if self.order.len() < hands {
            to.fill(T::default());
        }
        assert!(to.len() == na * hands && self.order.iter().all(|&hand| (hand as usize) < hands));
        // `place`, two hands at a time
        for (values, pair) in values.chunks_exact(2 * na).zip(self.order.chunks(2)) {
            for (k, &hand) in pair.iter().enumerate() {
                for a in 0..na {
                    // This loop is most of the time of a copy.
                    unsafe { *to.get_unchecked_mut(a * hands + hand as usize) = values[2 * a + k] };
                }
            }
        }
        to.chunks_exact_mut(hands).for_each(|row| merge(row, same));
    }

    /// [`write`](Self::write) for 16-bit strategy sums, where the last action is what is left up to
    /// `total`. The locked hands of `locks` have none after an iteration: only then their rows are
    /// all 0.
    fn write_sums(
        &self,
        values: &[u16],
        to: &mut [u16],
        same: &[(u16, u16)],
        total: u32,
        locks: &[f32],
    ) {
        let (na, hands) = (self.actions, to.len() / self.actions);
        if na < 2 {
            return self.write(values, to, same);
        }
        if self.order.len() < hands {
            to.fill(0);
        }
        assert!(to.len() == na * hands && self.order.iter().all(|&hand| (hand as usize) < hands));
        for (values, pair) in values.chunks_exact(2 * (na - 1)).zip(self.order.chunks(2)) {
            for (k, &hand) in pair.iter().enumerate() {
                let mut used = 0;
                for a in 0..na - 1 {
                    let x = values[2 * a + k];
                    used += x as u32;
                    // As in `write`.
                    unsafe { *to.get_unchecked_mut(a * hands + hand as usize) = x };
                }
                let last = if used == 0 && is_locked(locks, hand as usize) {
                    0
                } else {
                    total.saturating_sub(used)
                };
                to[(na - 1) * hands + hand as usize] = last as u16;
            }
        }
        to.chunks_exact_mut(hands).for_each(|row| merge(row, same));
    }
}

/// The most that the sums of a hand add up to at a node.
fn most_sums(sums: &[u16], actions: usize) -> f64 {
    let hands = sums.len() / actions;
    let total = |hand| -> u32 { (0..actions).map(|a| sums[a * hands + hand] as u32).sum() };
    (0..hands).map(total).max().unwrap_or(0) as f64
}

/// 16-bit strategy sums of a node as the device has them, where those of each hand add up to
/// `u16::MAX`. A hand without any has the uniform strategy, except for the locked ones of `locks`.
/// The rows of a locked hand with sums are never 0, which would mean that it has none.
fn normalize_sums(sums: &[u16], actions: usize, locks: &[f32]) -> Vec<u16> {
    let hands = sums.len() / actions;
    let mut total = vec![0u32; hands];
    for row in sums.chunks_exact(hands) {
        total.iter_mut().zip(row).for_each(|(t, &x)| *t += x as u32);
    }
    let rows = sums.chunks_exact(hands).flat_map(|row| {
        row.iter()
            .zip(&total)
            .enumerate()
            .map(|(hand, (&x, &total))| match total {
                0 if is_locked(locks, hand) => 0,
                0 => u16::MAX / actions as u16,
                _ => {
                    let x = (x as f64 * u16::MAX as f64 / total as f64).round() as u16;
                    x.max(is_locked(locks, hand) as u16)
                }
            })
    });
    rows.collect()
}

/// If a hand has its strategy in the locks of a node, which are empty when there are none.
fn is_locked(locks: &[f32], hand: usize) -> bool {
    locks.get(hand).is_some_and(|x| x.is_sign_positive())
}

/// Gives the first hand of each pair of `same` the value of the second. Hands that differ in merged
/// suits play the same, and the CPU stores exactly the same for them, but the rounding of the GPU
/// does not.
fn merge<T: Copy>(row: &mut [T], same: &[(u16, u16)]) {
    for &(hand, other) in same {
        row[hand as usize] = row[other as usize];
    }
}

/// Position of a hand's action in the row of a node with `na` actions: the actions of each pair of
/// hands are next to each other.
pub(super) fn place(hand: usize, action: usize, na: usize) -> usize {
    (hand / 2 * na + action) * 2 + hand % 2
}

/// Joins items that take `len` elements of a buffer from `at` on, in that order, in parts for
/// [`Device::stream`]. Each item gets its position in the part.
fn parts<T, I>(
    items: impl Iterator<Item = (usize, usize, I)>,
) -> impl Iterator<Item = (Range<usize>, Vec<(Range<usize>, I)>)> {
    let most = PART / std::mem::size_of::<T>();
    let mut items = items.peekable();
    std::iter::from_fn(move || {
        let &(start, ..) = items.peek()?;
        let mut end = start;
        let mut part = Vec::new();
        while let Some((at, len, item)) = items.next_if(|(at, len, _)| at + len - start <= most) {
            end = at + len;
            part.push((at - start..end - start, item));
        }
        assert!(end > start, "an item does not fit in a part");
        Some((start..end, part))
    })
}

/// An array of the device.
#[derive(Clone, Copy)]
enum Stored {
    Regrets,
    Sums,
}

/// Values of a node for all the hands of a player, which `finalize` keeps for some nodes.
#[derive(Clone, Copy)]
enum Whole {
    /// Those of a chance node, for the player who did not act last.
    Chance,
    /// Those of the first node of a street, for the player in position.
    InPosition,
}

impl GpuSolver {
    /// Private hands of a player: every one is valid on the root street.
    fn hands(&self, player: usize) -> usize {
        self.streets[0].tables.order[0][player].len()
    }

    /// The rows of each node, in the order of the device.
    fn nodes(&self) -> impl Iterator<Item = impl Iterator<Item = Row<'_>>> {
        let nodes = self.streets.iter().flat_map(|street| {
            let nodes = street.nodes.iter();
            nodes.map(|node| (&street.tables, node))
        });
        nodes.filter_map(|(tables, node)| {
            let Kind::Action { player, children } = &node.kind else {
                return None;
            };
            let (player, actions) = (*player, children.len());
            Some((0..node.arena.len()).map(move |board| {
                let stride = tables.stride[player];
                let order = tables.order_of(board, player);
                Row {
                    node,
                    player,
                    actions,
                    board,
                    stride,
                    order,
                    seen: if tables.street == 2 {
                        order.len()
                    } else {
                        stride
                    },
                }
            }))
        })
    }

    /// Continues from the regrets and strategies of `game`, such as those of a solve that
    /// [`write_back`](Self::write_back) stored with its regrets.
    ///
    /// Hands that differ only in suits that the game merges get the mean of theirs, if they differ.
    ///
    /// With compression, every hand gets the same weight in the average, and one without strategy
    /// sums gets the uniform strategy: a hand that was locked until now takes more iterations than on
    /// the CPU to forget it. It fails if the locks of `game` are not those of the solver.
    pub fn load_state(&mut self, game: &PostFlopGame) -> Result<(), GpuError> {
        if self.compressed {
            self.check_game(game)?;
            self.strat_total = self.sums_of(game);
        } else {
            self.check_storage(game)?;
        }
        for rows in self.nodes() {
            let rows: Vec<_> = rows.collect();
            let (regrets, sums) = (rows[0].regrets(), rows[0].sums(self.compressed));
            if self.compressed {
                let any = self.sums_total(rows[0].player) > 0;
                self.load(game, &rows, &self.strat, sums, |node, actions| {
                    let sums = node.strategy_compressed();
                    if any {
                        normalize_sums(sums, actions, game.locking_strategy(node))
                    } else {
                        vec![0; sums.len()]
                    }
                })?;
                self.load(game, &rows, &self.regret, regrets, |node, _| {
                    node.regrets_compressed().to_vec()
                })?;
                let scales = rows.iter().flat_map(|row| {
                    let scale = game.node_arena[row.arena() as usize].lock().regret_scale();
                    std::iter::repeat_n(scale, chunks(row.stride))
                });
                let scales: Vec<f32> = scales.collect();
                let at = rows[0].node.scale as usize;
                self.device.upload(&self.rscale, at, &scales)?;
            } else {
                self.load(game, &rows, &self.strat, sums, |node, _| {
                    node.strategy().to_vec()
                })?;
                self.load(game, &rows, &self.regret, regrets, |node, _| {
                    node.regrets().to_vec()
                })?;
            }
        }
        self.merge_hands(true)
    }

    /// What the 16-bit strategy sums of a hand of `game` add up to, for each player.
    fn sums_of(&self, game: &PostFlopGame) -> [f64; 2] {
        let rows: Vec<_> = self.nodes().flatten().collect();
        let most = into_par_iter(0..rows.len()).map(|i| {
            let node = game.node_arena[rows[i].arena() as usize].lock();
            let unit = node.strategy_scale() as f64 / u16::MAX as f64;
            let mut total = [0.0; 2];
            total[rows[i].player] = most_sums(node.strategy_compressed(), rows[i].actions) * unit;
            total
        });
        let most: Vec<[f64; 2]> = most.collect();
        most.iter()
            .fold([0.0; 2], |a, b| [a[0].max(b[0]), a[1].max(b[1])])
    }

    /// Uploads what `f` gives for the rows of a node, given their number of actions. The first one
    /// goes to `at`, which can have less actions.
    fn load<T: Pod + Default>(
        &self,
        game: &PostFlopGame,
        rows: &[Row],
        to: &Buffer,
        at: Range<usize>,
        f: impl Fn(&PostFlopNode, usize) -> Vec<T> + Sync + Send,
    ) -> Result<(), GpuError> {
        let stored = at.len() / rows[0].stride;
        let mut data = vec![T::default(); rows.len() * at.len()];
        into_par_chunks(&mut data, at.len()).for_each(|(b, out)| {
            let row = &rows[b];
            let values = f(&game.node_arena[row.arena() as usize].lock(), row.actions);
            let hands = values.len() / row.actions;
            for (i, &h) in row.order.iter().enumerate() {
                for a in 0..stored {
                    out[place(i, a, stored)] = values[a * hands + h as usize];
                }
            }
        });
        self.device.upload(to, at.start, &data)
    }

    fn check_storage(&self, game: &PostFlopGame) -> Result<(), GpuError> {
        if game.is_memory_allocated() != Some(self.compressed) || !game.is_ready() {
            return Err(GpuError::Unsupported(
                "the storage of the game changed since the solver was built".into(),
            ));
        }
        if Shape::of(game) != self.shape {
            return Err(GpuError::Unsupported(
                "the solver was built for another game".into(),
            ));
        }
        Ok(())
    }

    fn check_game(&self, game: &PostFlopGame) -> Result<(), GpuError> {
        self.check_storage(game)?;
        if locks::fingerprint(game) != self.locks_fingerprint {
            return Err(GpuError::Unsupported(
                "the locks of the game are not those that the solver was built with".into(),
            ));
        }
        Ok(())
    }

    /// Copies the strategies to `game`, which must be the game that the solver was built from.
    ///
    /// Fails if the locks changed since then: they need a new solver. If the GPU fails, the game is
    /// left without iterations.
    ///
    /// The regrets are only needed to go on solving on the CPU. To end the solve, use
    /// [`finalize`](Self::finalize) instead.
    pub fn write_back(
        &self,
        game: &mut PostFlopGame,
        include_regrets: bool,
    ) -> Result<(), GpuError> {
        self.check_game(game)?;
        let mut copied = self.copy_strategies(game);
        if include_regrets {
            copied = copied.and_then(|()| self.copy_regrets(game));
        }
        if copied.is_err() {
            game.forget_iterations();
        }
        copied
    }

    /// Ends the solve: stores the strategies and their expected values in `game`, which must be the
    /// game that the solver was built from, as [`finalize`](crate::finalize) after a solve on the
    /// CPU.
    ///
    /// It fails as [`write_back`](Self::write_back). `game` is then not solved.
    pub fn finalize(mut self, game: &mut PostFlopGame) -> Result<(), GpuError> {
        self.check_game(game)?;
        let copied = match self.prepare() {
            Ok(Some(roots)) => self.copy_solution(game, &roots),
            Ok(None) => {
                self.write_back(game, false)?;
                drop(self);
                finalize(game);
                return Ok(());
            }
            Err(error) => Err(error),
        };
        match copied {
            Ok(()) => game.set_solved(),
            Err(_) => game.forget_iterations(),
        }
        copied
    }

    /// Gives the strategies their final form and makes room for the values of the river of each
    /// line, which are too many to be held during the solve. `None` if there is no room.
    fn prepare(&self) -> Result<Option<Buffer>, GpuError> {
        let river = self.streets.len() - 1;
        let tables = &self.streets[river].tables;
        let lines = self.passes[PLAYER_IP as usize][river].plan.programs.len();
        let boards = tables.boards.len();
        let roots = 4 * lines * boards * tables.stride[PLAYER_IP as usize];
        let hands = 2 * boards * tables.stride[0].max(tables.stride[1]);
        if roots.max(hands) as u64 > self.spare_vram()? {
            return Ok(None);
        }
        let merged = self.merge_hands(false);
        match merged.and_then(|()| self.device.alloc(roots)) {
            Ok(roots) => Ok(Some(roots)),
            Err(GpuError::OutOfMemory { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Does on the device what [`merge`] does to the strategies that go to the game: the values must
    /// be those of the same strategies. With `regrets`, also to them.
    pub(super) fn merge_hands(&self, regrets: bool) -> Result<(), GpuError> {
        let (kernel, element) = if self.compressed {
            (Kernel::MergeI16, 2)
        } else {
            (Kernel::MergeF32, 4)
        };
        for (street, first) in self.streets.iter().zip(&self.first_hands) {
            let (tables, boards) = (&street.tables, street.tables.boards.len());
            for node in &street.nodes {
                let Kind::Action { player, children } = &node.kind else {
                    continue;
                };
                let (first, stride) = (&first[*player], tables.stride[*player]);
                if first.bytes() == 0 {
                    continue;
                }
                let merge = |rows: u64, actions: usize, rscale: u64| {
                    let params = Params {
                        strat: rows,
                        rscale,
                        same_own: first.ptr(),
                        n_nodes: actions as u32,
                        sp: stride as u32,
                        ..Default::default()
                    };
                    self.launch(&Launch {
                        kernel,
                        params: &params,
                        blocks: boards,
                        threads: threads_for(stride),
                        shared: 0,
                        constants: None,
                    })
                };
                let sums = self.strat.ptr() + element * node.sums;
                merge(sums, sum_rows(children.len(), self.compressed), 0)?;
                if regrets {
                    let scales = self.rscale.ptr() + 4 * node.scale;
                    let scales = if self.compressed { scales } else { 0 };
                    let regrets = self.regret.ptr() + element * node.store;
                    merge(regrets, children.len(), scales)?;
                }
            }
        }
        Ok(())
    }

    fn copy_solution(&mut self, game: &PostFlopGame, roots: &Buffer) -> Result<(), GpuError> {
        for own in 0..2 {
            // The values of the actions go where the regrets are.
            self.traverse(own, Mode::Save { roots: roots.ptr() })?;
            for i in 0..self.streets.len() {
                if self.streets[i].tables.street < 2 {
                    self.copy_street(game, own, i)?;
                }
            }
        }
        self.copy_river_roots(game, roots)?;
        self.copy_strategies(game)?;
        self.copy_values(game)
    }

    fn copy_strategies(&self, game: &PostFlopGame) -> Result<(), GpuError> {
        if self.compressed {
            let scale = self.strat_total.map(|total| total as f32);
            let total = [0, 1].map(|player| self.sums_total(player));
            self.copy(game, Stored::Sums, |row, node, values, same| {
                let locks = game.locking_strategy(node);
                let to = node.strategy_compressed_mut();
                row.write_sums(values, to, same, total[row.player], locks);
                node.set_strategy_scale(scale[row.player]);
            })
        } else {
            self.copy(game, Stored::Sums, |row, node, values, same| {
                row.write(values, node.strategy_mut(), same);
            })
        }
    }

    /// The values of the actions, after [`Mode::Save`].
    fn copy_values(&self, game: &PostFlopGame) -> Result<(), GpuError> {
        let unit = self.save_unit().recip();
        if self.compressed {
            let scales = self.scales()?;
            self.copy(game, Stored::Regrets, |row, node, values, same| {
                row.write(values, node.cfvalues_compressed_mut(), same);
                // The largest is that of the whole row, with the padding.
                let scale = row
                    .scales(&scales, row.seen)
                    .iter()
                    .copied()
                    .fold(0.0, f32::max);
                node.set_cfvalue_scale(scale * unit);
            })
        } else {
            self.copy(game, Stored::Regrets, |row, node, values, same| {
                row.write(values, node.cfvalues_mut(), same);
                node.cfvalues_mut().iter_mut().for_each(|x| *x *= unit);
            })
        }
    }

    fn copy_regrets(&self, game: &PostFlopGame) -> Result<(), GpuError> {
        if self.compressed {
            let scales = self.scales()?;
            self.copy(game, Stored::Regrets, |row, node, values: &[i16], same| {
                // The CPU has a single scale.
                let scales = row.scales(&scales, row.order.len());
                let whole = scales.iter().copied().fold(0.0, f32::max);
                let chunks = values.chunks(CHUNK * row.actions).zip(scales);
                let values = chunks.flat_map(|(chunk, &scale)| {
                    let ratio = if whole > 0.0 { scale / whole } else { 0.0 };
                    chunk
                        .iter()
                        .map(move |&x| (x as f32 * ratio).round() as i16)
                });
                let values: Vec<_> = values.collect();
                row.write(&values, node.regrets_compressed_mut(), same);
                node.set_regret_scale(whole);
            })
        } else {
            self.copy(game, Stored::Regrets, |row, node, values, same| {
                row.write(values, node.regrets_mut(), same);
            })
        }
    }

    fn scales(&self) -> Result<Vec<f32>, GpuError> {
        let mut scales = vec![0.0; self.rscale.bytes() / 4];
        self.device.download(&self.rscale, 0, &mut scales)?;
        Ok(scales)
    }

    /// Hands `f` each row of an array, with its node and the hands that play the same there, as for
    /// [`merge`].
    fn copy<T: Pod>(
        &self,
        game: &PostFlopGame,
        what: Stored,
        f: impl Fn(&Row, &mut PostFlopNode, &[T], &[(u16, u16)]) + Sync + Send,
    ) -> Result<(), GpuError> {
        let from = match what {
            Stored::Regrets => &self.regret,
            Stored::Sums => &self.strat,
        };
        let rows = self.nodes().flatten().map(|row| {
            let at = match what {
                Stored::Regrets => row.regrets(),
                Stored::Sums => row.sums(self.compressed),
            };
            (at.start, at.len(), row)
        });
        let rows = parts::<T, _>(rows);
        self.device.stream(from, rows, |rows, values: &[T]| {
            into_par_iter(0..rows.len()).for_each(|i| {
                let (at, row) = &rows[i];
                let mut node = game.node_arena[row.arena() as usize].lock();
                let same = self.same(&node, row.player);
                f(row, &mut node, &values[at.clone()], same);
            });
        })
    }

    /// Hands of `player` that play the same as an earlier one at `node`, with that one.
    fn same(&self, node: &PostFlopNode, player: usize) -> &[(u16, u16)] {
        let merged = self.merged.as_ref();
        merged.map_or(&[], |merged| merged.repeated(node, player))
    }

    /// The values of the chance nodes of the flop or turn, and of its first nodes, for `own`.
    fn copy_street(&self, game: &PostFlopGame, own: usize, i: usize) -> Result<(), GpuError> {
        let (street, plan) = (&self.streets[i], &self.passes[own][i].plan);
        let (boards, stride) = (street.tables.boards.len(), street.tables.stride[own]);
        let mut values = vec![0f32; plan.cfv_slots as usize * boards * stride];
        self.device.download(&self.vectors[i].cfv, 0, &mut values)?;

        let mut nodes = Vec::new();
        for (node, slot) in street.nodes.iter().zip(&plan.cfv) {
            if let Kind::Chance = node.kind {
                nodes.push((node, Whole::Chance, std::slice::from_ref(slot)));
            }
        }
        if own == PLAYER_IP as usize {
            for (line, desc) in street.lines.iter().zip(&plan.lines) {
                let slots = &plan.slots[desc.slots as usize..][..desc.nslots as usize];
                nodes.push((&street.nodes[line.root], Whole::InPosition, slots));
            }
        }
        into_par_iter(0..nodes.len() * boards).for_each(|i| {
            let ((node, whole, slots), board) = (nodes[i / boards], i % boards);
            let node = &mut game.node_arena[node.arena[board] as usize].lock();
            let order = street.tables.order_of(board, own);
            self.keep(node, own, whole, order, |hand| {
                let at = |&slot: &u32| (slot as usize * boards + board) * stride + hand;
                slots.iter().map(|slot| values[at(slot)]).sum()
            });
        });
        Ok(())
    }

    /// The values of the first nodes of the river for the player in position.
    fn copy_river_roots(&self, game: &PostFlopGame, roots: &Buffer) -> Result<(), GpuError> {
        let (own, river) = (PLAYER_IP as usize, self.streets.len() - 1);
        let street = &self.streets[river];
        let (boards, stride) = (street.tables.boards.len(), street.tables.stride[own]);
        let lines = &self.passes[own][river].plan.programs;
        let nodes = lines.iter().map(|line| &street.nodes[line.root]);
        let vectors = nodes.flat_map(|node| (0..boards).map(move |board| (node, board)));
        let vectors = vectors.enumerate().map(|(i, x)| (i * stride, stride, x));
        self.device.stream(
            roots,
            parts::<f32, _>(vectors),
            |vectors, values: &[f32]| {
                into_par_iter(0..vectors.len()).for_each(|i| {
                    let (at, (node, board)) = &vectors[i];
                    let node = &mut game.node_arena[node.arena[*board] as usize].lock();
                    let order = street.tables.order_of(*board, own);
                    self.keep(node, own, Whole::InPosition, order, |hand| {
                        values[at.start + hand]
                    });
                });
            },
        )
    }

    /// Stores a value per hand, if the CPU has it for this node and player. `value` takes the
    /// position in `order`, after [`Mode::Save`].
    fn keep(
        &self,
        node: &mut PostFlopNode,
        player: usize,
        whole: Whole,
        order: &[u16],
        value: impl Fn(usize) -> f32,
    ) {
        let wanted = match whole {
            Whole::Chance => node.cfvalue_storage_player() == Some(player),
            Whole::InPosition => node.has_cfvalues_ip(),
        };
        if !wanted {
            return;
        }
        let mut values = vec![0.0; self.hands(player)];
        for (i, &hand) in order.iter().enumerate() {
            values[hand as usize] = value(i) / self.save_unit();
        }
        merge(&mut values, self.same(node, player));
        match (whole, self.compressed) {
            (Whole::Chance, true) => {
                let scale = encode_signed_slice(node.cfvalues_chance_compressed_mut(), &values);
                node.set_cfvalue_chance_scale(scale);
            }
            (Whole::Chance, false) => node.cfvalues_chance_mut().copy_from_slice(&values),
            (Whole::InPosition, true) => {
                let scale = encode_signed_slice(node.cfvalues_ip_compressed_mut(), &values);
                node.set_cfvalue_ip_scale(scale);
            }
            (Whole::InPosition, false) => node.cfvalues_ip_mut().copy_from_slice(&values),
        }
    }
}

#[cfg(feature = "rayon")]
pub(super) fn into_par_chunks<T: Send>(
    data: &mut [T],
    size: usize,
) -> impl IndexedParallelIterator<Item = (usize, &mut [T])> {
    data.par_chunks_mut(size).enumerate()
}

#[cfg(not(feature = "rayon"))]
pub(super) fn into_par_chunks<T>(
    data: &mut [T],
    size: usize,
) -> impl Iterator<Item = (usize, &mut [T])> {
    data.chunks_mut(size).enumerate()
}
