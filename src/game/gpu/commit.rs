//! Takes the memory of a game from the system while the GPU solves it.

use super::*;
use crate::utility::into_par_iter;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::thread::JoinHandle;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// More of them take turns in the kernel.
const THREADS: usize = 2;
/// What a thread takes at once.
const PIECE: usize = 4 << 20;
/// A multiple of the page size of every system.
const PAGE: usize = 64 << 10;

/// Makes the system give the storage of a game now, without changing it. A solve on the GPU only
/// writes it at the end: until then other processes would count that memory as free, and the last
/// copy would have to wait for it.
///
/// It goes on in the background until everything is there or this is dropped.
pub(super) struct Commit {
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Commit {
    pub fn new(game: &PostFlopGame) -> Self {
        let mut commit = Self {
            stop: Default::default(),
            threads: Vec::new(),
        };
        // As addresses, because threads do not share pointers.
        let storage = game.storage();
        let storage = storage.map(|x| (x.as_ptr() as usize, x.as_ptr() as usize + x.len()));
        let whole = storage.map(|(start, end)| (start.next_multiple_of(PAGE), end / PAGE * PAGE));
        let pieces: Vec<_> = whole
            .into_iter()
            .flat_map(|(start, end)| {
                let starts = (start..end).step_by(PIECE);
                starts.map(move |at| (at, PIECE.min(end - at)))
            })
            .collect();
        let Some(&(first, _)) = pieces.first() else {
            return commit;
        };
        if !populate(first, PAGE) {
            storage.into_iter().for_each(touch);
            return commit;
        }
        let (pieces, next) = (Arc::new(pieces), Arc::new(AtomicUsize::new(0)));
        for _ in 0..THREADS {
            let (stop, pieces, next) = (commit.stop.clone(), pieces.clone(), next.clone());
            let work = move || {
                while !stop.load(Relaxed) {
                    let piece = pieces.get(next.fetch_add(1, Relaxed));
                    if !piece.is_some_and(|&(at, bytes)| populate(at, bytes)) {
                        break;
                    }
                }
            };
            // Without the thread the memory comes later.
            commit
                .threads
                .extend(std::thread::Builder::new().spawn(work));
        }
        commit
    }
}

impl Drop for Commit {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Asks for the pages of a range, whatever they hold. `false` if the system cannot do it, or if
/// there is nothing there: the game can go away before its solver.
#[cfg(target_os = "linux")]
fn populate(at: usize, bytes: usize) -> bool {
    use std::ffi::{c_int, c_void};
    extern "C" {
        fn madvise(at: *mut c_void, bytes: usize, advice: c_int) -> c_int;
    }
    /// Since Linux 5.14.
    const MADV_POPULATE_WRITE: c_int = 23;
    unsafe { madvise(at as *mut c_void, bytes, MADV_POPULATE_WRITE) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn populate(_: usize, _: usize) -> bool {
    false
}

/// The same by hand. The game must be there, and nobody can write to it meanwhile.
fn touch((start, end): (usize, usize)) {
    const PAGE: usize = 4096;
    into_par_iter(0..(end - start).div_ceil(PAGE)).for_each(|page| {
        let at = (start + page * PAGE) as *mut u8;
        unsafe { at.write_volatile(at.read_volatile()) };
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_contents() {
        let mut data: Vec<u8> = (0..3 * PIECE + 100).map(|i| i as u8).collect();
        let start = data.as_mut_ptr() as usize;
        touch((start, start + data.len()));
        let whole = start.next_multiple_of(PAGE);
        populate(whole, 2 * PIECE);
        assert!(data.iter().enumerate().all(|(i, &x)| x == i as u8));
        // Nothing is there.
        assert!(!populate(PAGE, PAGE));
    }
}
