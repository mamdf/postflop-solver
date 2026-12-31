//! River programs in the form that the kernels read from constant memory.

use super::abi::*;
use super::device::{Constants, Device};
use super::plan::{RiverStep, StreetPass};
use super::GpuError;

/// The programs of some groups of lines, for one launch.
pub(super) struct Program {
    pub constants: Constants,
    pub num_groups: u32,
    /// First word of each part.
    pub boards: u32,
    pub lines: u32,
    pub ops: u32,
}

/// Where the values of a node are on the device.
pub(super) struct Place {
    pub regret: u64,
    pub strat: u64,
    pub scale: u64,
    /// Regrets per board, as in [`RiverOp`].
    pub step: u32,
}

/// Writes the programs of a pass, in as few parts as the constant memory allows. `groups`: the first
/// line of each group, and the end. `first_child`: the same for the river boards of a turn board.
pub(super) fn programs(
    device: &Device,
    bank: usize,
    pass: &StreetPass,
    groups: &[u32],
    first_child: &[u32],
    shared: &SharedLayout,
    place: impl Fn(&RiverStep) -> Place,
) -> Result<Vec<Program>, GpuError> {
    let mut programs = Vec::new();
    let mut from = 0;
    while from + 1 < groups.len() {
        let mut to = from;
        while to + 1 < groups.len() && fits(pass, &groups[from..=to + 1]) {
            to += 1;
        }
        if to == from {
            return Err(GpuError::Unsupported(
                "the river tree has too many nodes".into(),
            ));
        }
        programs.push(program(
            device,
            bank,
            pass,
            &groups[from..=to],
            first_child,
            shared,
            &place,
        )?);
        from = to;
    }
    Ok(programs)
}

/// If each group fits in the constant memory.
pub(super) fn groups_fit(pass: &StreetPass, groups: &[u32]) -> bool {
    groups.windows(2).all(|group| fits(pass, group))
}

/// If some groups fit together.
fn fits(pass: &StreetPass, groups: &[u32]) -> bool {
    let lines = &pass.programs[groups[0] as usize..groups[groups.len() - 1] as usize];
    let entries: usize = lines.iter().map(|line| line.entries()).sum();
    // The most that the groups, the turn boards and the alignment of each part take.
    let head = groups.len() + 50 + 3 * ALIGN;
    head + lines.len() * words_of::<RiverLine>() + entries * words_of::<RiverOp>() <= CONSTANTS
}

const ALIGN: usize = 16;

fn words_of<T>() -> usize {
    std::mem::size_of::<T>() / 4
}

fn program(
    device: &Device,
    bank: usize,
    pass: &StreetPass,
    groups: &[u32],
    first_child: &[u32],
    shared: &SharedLayout,
    place: impl Fn(&RiverStep) -> Place,
) -> Result<Program, GpuError> {
    let first = groups[0];
    let mut words: Vec<u32> = groups.iter().map(|&line| line - first).collect();
    let boards = words.len() as u32;
    words.extend_from_slice(first_child);

    let mut lines = Vec::new();
    let mut ops: Vec<RiverOp> = Vec::new();
    for index in first..groups[groups.len() - 1] {
        let line = &pass.programs[index as usize];
        let op0 = ops.len() as u32;
        for step in &line.steps {
            encode(step, shared, place(step), &mut ops);
        }
        lines.push(RiverLine {
            up_reach: line.up_reach,
            up_cfv: line.up_cfv,
            index,
            op0,
            nops: ops.len() as u32 - op0,
            reach: shared.reach(line.reach),
            cfv: shared.values(line.out),
            pad: [0; 2],
        });
    }
    let lines_at = append(&mut words, &lines);
    let ops_at = append(&mut words, &ops);
    Ok(Program {
        constants: Constants::new(device, bank, &words)?,
        num_groups: groups.len() as u32 - 1,
        boards,
        lines: lines_at,
        ops: ops_at,
    })
}

/// Adds structures to the words. Gives the position of the first one.
fn append<T: Pod>(words: &mut Vec<u32>, data: &[T]) -> u32 {
    words.resize(words.len().next_multiple_of(ALIGN), 0);
    let at = words.len();
    words.resize(at + data.len() * words_of::<T>(), 0);
    // `Pod` structures of the river have no padding
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr() as *const u32,
            words[at..].as_mut_ptr(),
            data.len() * words_of::<T>(),
        );
    }
    at as u32
}

fn encode(step: &RiverStep, shared: &SharedLayout, place: Place, ops: &mut Vec<RiverOp>) {
    let ends = |kind: u32| -> u8 {
        let action = step.acts.iter().position(|act| act.0 == kind);
        action.map_or(u8::MAX, |a| a as u8)
    };
    let mut vectors = [0u16; MAX_ACTIONS];
    for (to, &(kind, slot)) in vectors.iter_mut().zip(&step.acts) {
        *to = match kind {
            ACT_FOLD => shared.fold_values(),
            ACT_SHOWDOWN => shared.show_values(),
            _ if step.flags & NODE_OWN != 0 => shared.values(slot),
            _ => shared.reach(slot),
        };
    }
    let mut op = RiverOp {
        na: step.acts.len() as u8,
        flags: step.flags as u8,
        fold: ends(ACT_FOLD),
        show: ends(ACT_SHOWDOWN),
        reach: shared.reach(step.reach),
        cfv: step.cfv.map_or(NO_VECTOR, |v| shared.values(v)),
        acts: [0; OP_ACTIONS],
        regret: place.regret,
        strat: place.strat,
        scale: place.scale,
        step: place.step,
        lock: step.lock,
        af: step.pay[0],
        aw: step.pay[1],
        al: step.pay[2],
        at: step.pay[3],
    };
    op.acts.copy_from_slice(&vectors[..OP_ACTIONS]);
    ops.push(op);
    if step.acts.len() > OP_ACTIONS {
        // The other vectors take the place of an operation.
        let mut more = RiverOp::default();
        let size = std::mem::size_of_val(&vectors[OP_ACTIONS..]);
        assert!(size <= std::mem::size_of::<RiverOp>());
        unsafe {
            std::ptr::copy_nonoverlapping(
                vectors[OP_ACTIONS..].as_ptr() as *const u8,
                &mut more as *mut RiverOp as *mut u8,
                size,
            );
        }
        ops.push(more);
    }
}
