//! Where the kernels run: a CUDA device, or the host build of the same kernels (tests).

use super::abi::*;
use super::cuda::{Cuda, STAGING};
use super::GpuError;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Most bytes of a part of [`Device::stream`]. The tests have games of a few of them.
pub(super) const PART: usize = if cfg!(test) { 128 << 10 } else { STAGING / 2 };

pub(super) enum Device {
    Cuda(Arc<Cuda>),
    #[cfg(feature = "gpu-host")]
    Host(super::host::Host),
}

/// Device memory, freed on drop.
pub(super) struct Buffer {
    ptr: u64,
    bytes: usize,
    cuda: Option<Arc<Cuda>>,
    #[cfg(feature = "gpu-host")]
    _host: Vec<u128>,
}

impl Buffer {
    pub fn empty() -> Self {
        Self {
            ptr: 0,
            bytes: 0,
            cuda: None,
            #[cfg(feature = "gpu-host")]
            _host: Vec::new(),
        }
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(cuda) = &self.cuda {
            cuda.free(self.ptr);
        }
    }
}

/// Contents of the constant memory of a launch. Each bank keeps the last one that it was given.
pub(super) struct Constants {
    pub id: u64,
    pub bank: usize,
    pub buffer: Buffer,
}

impl Constants {
    pub fn new(device: &Device, bank: usize, words: &[u32]) -> Result<Self, GpuError> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        assert!(words.len() <= CONSTANTS);
        Ok(Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            bank,
            buffer: device.upload_new(words)?,
        })
    }
}

/// Launches, blocks and seconds per kernel.
pub(super) type Profile = std::collections::BTreeMap<&'static str, (usize, usize, f64)>;

pub(super) struct Launch<'a> {
    pub kernel: Kernel,
    pub params: &'a Params,
    pub blocks: usize,
    pub threads: usize,
    pub shared: usize,
    pub constants: Option<&'a Constants>,
}

#[cfg(test)]
thread_local! {
    static ALLOCATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Downloads of this thread that work before the device fails.
    pub static DOWNLOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

#[cfg(test)]
fn count_download() -> Result<(), GpuError> {
    match DOWNLOADS.get() {
        0 => return Err(GpuError::Device("a failure of the test".into())),
        left => DOWNLOADS.set(left - 1),
    }
    Ok(())
}

/// Device memory that this thread has allocated since it began.
#[cfg(all(test, feature = "gpu-host"))]
pub fn allocated() -> u64 {
    ALLOCATED.with(|total| total.get())
}

impl Device {
    pub fn name(&self) -> String {
        match self {
            Device::Cuda(cuda) => cuda.name().to_string(),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => "host".to_string(),
        }
    }

    /// Free and total device memory, in bytes.
    pub fn memory(&self) -> Result<(u64, u64), GpuError> {
        match self {
            Device::Cuda(cuda) => cuda.memory(),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => Ok((u64::MAX, u64::MAX)),
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buffer, GpuError> {
        if bytes == 0 {
            return Ok(Buffer::empty());
        }
        #[cfg(test)]
        ALLOCATED.with(|total| total.set(total.get() + bytes as u64));
        match self {
            Device::Cuda(cuda) => Ok(Buffer {
                ptr: cuda.alloc(bytes)?,
                bytes,
                cuda: Some(cuda.clone()),
                #[cfg(feature = "gpu-host")]
                _host: Vec::new(),
            }),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => {
                let mut host = vec![0u128; bytes.div_ceil(16)];
                Ok(Buffer {
                    ptr: host.as_mut_ptr() as u64,
                    bytes,
                    cuda: None,
                    _host: host,
                })
            }
        }
    }

    /// Largest shared memory of a block, in bytes.
    pub fn max_shared(&self) -> usize {
        match self {
            Device::Cuda(cuda) => cuda.max_shared(),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => usize::MAX,
        }
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<Buffer, GpuError> {
        let buffer = self.alloc(bytes)?;
        if let (Device::Cuda(cuda), true) = (self, bytes > 0) {
            cuda.zero(buffer.ptr, bytes)?;
        }
        Ok(buffer)
    }

    pub fn upload_new<T: Pod>(&self, data: &[T]) -> Result<Buffer, GpuError> {
        let buffer = self.alloc(std::mem::size_of_val(data))?;
        self.upload(&buffer, 0, data)?;
        Ok(buffer)
    }

    /// Copies `data` to `buffer`, `offset` elements after its start.
    pub fn upload<T: Pod>(
        &self,
        buffer: &Buffer,
        offset: usize,
        data: &[T],
    ) -> Result<(), GpuError> {
        let (at, bytes) = range::<T>(buffer, offset, data.len());
        if bytes == 0 {
            return Ok(());
        }
        match self {
            Device::Cuda(cuda) => cuda.upload(at, data.as_ptr() as *const c_void, bytes),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => {
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, at as *mut u8, bytes)
                };
                Ok(())
            }
        }
    }

    pub fn download<T: Pod>(
        &self,
        buffer: &Buffer,
        offset: usize,
        data: &mut [T],
    ) -> Result<(), GpuError> {
        let (at, bytes) = range::<T>(buffer, offset, data.len());
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(test)]
        count_download()?;
        match self {
            Device::Cuda(cuda) => cuda.download(data.as_mut_ptr() as *mut c_void, at, bytes),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        at as *const u8,
                        data.as_mut_ptr() as *mut u8,
                        bytes,
                    )
                };
                Ok(())
            }
        }
    }

    /// Hands `f` each range of `parts`, in elements of `buffer` and up to [`PART`] bytes long, while
    /// the next one is on its way.
    pub fn stream<T: Pod, P>(
        &self,
        buffer: &Buffer,
        parts: impl Iterator<Item = (Range<usize>, P)>,
        mut f: impl FnMut(P, &[T]),
    ) -> Result<(), GpuError> {
        let parts = parts.map(|(part, with)| (range::<T>(buffer, part.start, part.len()), with));
        match self {
            Device::Cuda(cuda) => cuda.stream(parts, |with, data, bytes| {
                #[cfg(test)]
                count_download()?;
                let len = bytes / std::mem::size_of::<T>();
                f(with, unsafe {
                    std::slice::from_raw_parts(data as *const T, len)
                });
                Ok(())
            }),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => {
                for ((at, bytes), with) in parts {
                    #[cfg(test)]
                    count_download()?;
                    let len = bytes / std::mem::size_of::<T>();
                    f(with, unsafe {
                        std::slice::from_raw_parts(at as *const T, len)
                    });
                }
                Ok(())
            }
        }
    }

    /// Copies the first `bytes` of `src` to the beginning of `dst`, in launch order.
    pub fn copy(&self, dst: &Buffer, src: &Buffer, bytes: usize) -> Result<(), GpuError> {
        assert!(bytes <= dst.bytes && bytes <= src.bytes);
        match self {
            Device::Cuda(cuda) => cuda.copy(dst.ptr, src.ptr, bytes),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => {
                unsafe {
                    std::ptr::copy_nonoverlapping(src.ptr as *const u8, dst.ptr as *mut u8, bytes)
                };
                Ok(())
            }
        }
    }

    /// Queues a kernel. Launches run one after the other.
    pub fn launch(&self, launch: &Launch) -> Result<(), GpuError> {
        if launch.blocks == 0 {
            return Ok(());
        }
        match self {
            Device::Cuda(cuda) => cuda.launch(launch),
            #[cfg(feature = "gpu-host")]
            Device::Host(host) => {
                host.launch(launch);
                Ok(())
            }
        }
    }

    /// Waits for every queued launch.
    pub fn sync(&self) -> Result<(), GpuError> {
        match self {
            Device::Cuda(cuda) => cuda.sync(),
            #[cfg(feature = "gpu-host")]
            Device::Host(_) => Ok(()),
        }
    }
}

fn range<T>(buffer: &Buffer, offset: usize, len: usize) -> (u64, usize) {
    let size = std::mem::size_of::<T>();
    let (at, bytes) = (offset * size, len * size);
    assert!(
        at + bytes <= buffer.bytes,
        "copy outside of a device buffer"
    );
    (buffer.ptr + at as u64, bytes)
}
