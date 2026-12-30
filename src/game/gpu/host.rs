//! Runs the kernels on the CPU, compiled by `build.rs` from the same source.

use super::abi::*;
use super::device::Launch;
use crate::utility::into_par_iter;
use std::cell::RefCell;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

extern "C" {
    fn pfs_host_block(
        kernel: u32,
        params: *const Params,
        block: u32,
        threads: u32,
        shared: *mut u32,
    );
    fn pfs_abi_sizes(out: *mut u32);
}

pub(super) struct Host;

impl Host {
    pub fn new() -> Self {
        let mut sizes = [0u32; 8];
        unsafe { pfs_abi_sizes(sizes.as_mut_ptr()) };
        let expected = [
            std::mem::size_of::<NodeDesc>(),
            std::mem::size_of::<ActDesc>(),
            std::mem::size_of::<LineDesc>(),
            std::mem::size_of::<BoardDesc>(),
            std::mem::size_of::<RiverOp>(),
            std::mem::size_of::<RunDesc>(),
            std::mem::size_of::<RiverLine>(),
            std::mem::size_of::<Params>(),
        ];
        assert_eq!(
            sizes.map(|x| x as usize),
            expected,
            "gpu/abi.h and abi.rs differ"
        );
        Host
    }

    pub fn launch(&self, launch: &Launch) {
        thread_local!(static SHARED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) });
        into_par_iter(0..launch.blocks).for_each(|block| {
            SHARED.with(|shared| {
                let mut shared = shared.borrow_mut();
                shared.clear();
                // Shared memory starts undefined on a GPU.
                shared.resize(launch.shared / 4 + 1, 0xdead_beef);
                unsafe {
                    pfs_host_block(
                        launch.kernel as u32,
                        launch.params,
                        block as u32,
                        launch.threads as u32,
                        shared.as_mut_ptr(),
                    )
                };
                let guard = shared[launch.shared / 4];
                assert_eq!(
                    guard, 0xdead_beef,
                    "{:?} wrote past its shared memory",
                    launch.kernel
                );
            })
        });
    }
}
