//! Discounted CFR on an NVIDIA GPU.
//!
//! The kernels (`gpu/kernels.cu`) do the same updates in the same order as
//! [`solve_step`](crate::solve_step), so a solve reaches the same strategy as on the CPU up to
//! rounding. A game that the GPU cannot take gives an error, and the caller then solves it on the
//! CPU. What the CPU does not solve well, the GPU does not either: see the locks of merged suits in
//! [`lock_current_strategy`](PostFlopGame::lock_current_strategy).

mod abi;
mod commit;
mod cuda;
mod device;
mod engine;
#[cfg(feature = "gpu-host")]
mod host;
mod locks;
mod plan;
mod river;
mod tables;
mod transfer;

#[cfg(all(test, feature = "gpu-host"))]
mod tests;

pub use engine::{vram_required, GpuSolver};

use super::*;
use crate::solver::{ExploitabilityChecks, SolveResult};
use device::Device;
use std::fmt;
use std::time::Duration;

/// Limits and tuning of a GPU solve.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuConfig {
    /// CUDA device number.
    pub device: usize,
    /// Most device memory that a solve may take. `None`: what is free, minus `vram_reserve`.
    pub max_vram: Option<u64>,
    /// Device memory always left free for the desktop and for other programs.
    pub vram_reserve: u64,
    /// Blocks that the river of an iteration is split into at least, when the tree is small. Too few
    /// leave a part of the GPU idle, and more of them repeat some work.
    pub river_blocks: usize,
    /// 16-bit storage, for [`vram_required`] on a game whose memory is not allocated yet.
    pub compression: bool,
    /// Run the kernels on the CPU. Only for tests: it is slower than the CPU solver.
    #[cfg(feature = "gpu-host")]
    pub host: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            device: 0,
            max_vram: None,
            vram_reserve: 1 << 30,
            river_blocks: 8192,
            compression: true,
            #[cfg(feature = "gpu-host")]
            host: false,
        }
    }
}

impl GpuConfig {
    fn budget(&self, device: &Device) -> Result<u64, GpuError> {
        let free = device.memory()?.0.saturating_sub(self.vram_reserve);
        Ok(self.max_vram.map_or(free, |max| max.min(free)))
    }
}

/// Why a game was not solved on the GPU.
#[derive(Debug, Clone, PartialEq)]
pub enum GpuError {
    /// There is no usable NVIDIA GPU.
    Unavailable(String),
    /// The game uses something that only the CPU solver has.
    Unsupported(String),
    /// The game does not fit in the memory limit.
    OutOfMemory { needed: u64, available: u64 },
    /// A CUDA call failed.
    Device(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Unavailable(why) => write!(f, "no usable GPU: {why}"),
            GpuError::Unsupported(why) => write!(f, "not supported on the GPU: {why}"),
            GpuError::OutOfMemory { needed, available } => write!(
                f,
                "the solve needs {needed} bytes of GPU memory and {available} are available"
            ),
            GpuError::Device(why) => write!(f, "GPU error: {why}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// A GPU that [`GpuSolver`] can use.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// Opens the GPU of `config` and describes it.
pub fn gpu_info(config: &GpuConfig) -> Result<GpuInfo, GpuError> {
    let device = open(config)?;
    let (free_bytes, total_bytes) = device.memory()?;
    Ok(GpuInfo {
        name: device.name(),
        free_bytes,
        total_bytes,
    })
}

/// Keeps each GPU open for `idle` after the last solver on it goes away, for the whole process. The
/// next solve then starts about 0.1 s sooner, and meanwhile the process holds some 130 MiB of its
/// memory. By default it is closed at once.
///
/// For a program that solves again and again, such as a server.
pub fn set_gpu_idle_time(idle: Duration) {
    cuda::Cuda::set_idle_time(idle);
}

fn open(config: &GpuConfig) -> Result<Device, GpuError> {
    #[cfg(feature = "gpu-host")]
    if config.host {
        return Ok(Device::Host(host::Host::new()));
    }
    Ok(Device::Cuda(cuda::Cuda::get(config.device)?))
}

fn check_supported(game: &PostFlopGame) -> Result<(), GpuError> {
    if game.state <= State::Uninitialized {
        return Err(GpuError::Unsupported("the game is not initialized".into()));
    }
    if game.state >= State::MemoryAllocated && !game.has_full_storage() {
        return Err(GpuError::Unsupported(
            "a game loaded without its last streets".into(),
        ));
    }
    if game.bunching_num_dead_cards != 0 {
        return Err(GpuError::Unsupported("the bunching effect".into()));
    }
    Ok(())
}

/// [`solve_with_result`](crate::solve_with_result) on the GPU.
///
/// On an error the game is left as it was, or without iterations if the last copy is what fails:
/// ready for the CPU solver.
pub fn solve_with_result_gpu(
    game: &mut PostFlopGame,
    max_num_iterations: u32,
    target_exploitability: f32,
    print_progress: bool,
    config: &GpuConfig,
) -> Result<SolveResult, GpuError> {
    let mut solver = GpuSolver::new(game, config)?;
    let mut exploitability = solver.exploitability()?;
    let mut num_iterations = 0;
    let mut checks = ExploitabilityChecks::new(target_exploitability);
    for t in 0..max_num_iterations {
        if exploitability <= target_exploitability {
            break;
        }
        solver.step(t)?;
        num_iterations = t + 1;
        if checks.is_due(num_iterations) || num_iterations == max_num_iterations {
            exploitability = solver.exploitability()?;
            checks.record(num_iterations, exploitability);
            if print_progress {
                println!(
                    "iteration: {num_iterations} / {max_num_iterations} \
                     (exploitability = {exploitability:.4e})"
                );
            }
        }
    }
    solver.finalize(game)?;
    Ok(SolveResult {
        exploitability,
        num_iterations,
    })
}
