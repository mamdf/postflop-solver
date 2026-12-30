//! The part of the CUDA driver API that the solver uses. `libcuda` is opened at run time, so the
//! same binary works on machines without an NVIDIA GPU.

use super::abi::*;
use super::device::Launch;
use super::GpuError;
use libloading::Library;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

type CuResult = c_int;
type Handle = *mut c_void;

/// `gpu/kernels.cu` compiled by `gpu/build.sh`.
static KERNELS_IMAGE: &[u8] = include_bytes!("../../../gpu/kernels.fatbin");

macro_rules! api {
    ($($field:ident = $symbol:literal ($($arg:ty),*);)*) => {
        struct Api {
            $($field: unsafe extern "C" fn($($arg),*) -> CuResult,)*
            _library: Library,
        }

        impl Api {
            fn load() -> Result<Self, GpuError> {
                #[cfg(windows)]
                let names = ["nvcuda.dll"];
                #[cfg(not(windows))]
                let names = ["libcuda.so.1", "libcuda.so"];
                let library = names
                    .iter()
                    .find_map(|name| unsafe { Library::new(name) }.ok())
                    .ok_or_else(|| GpuError::Unavailable("the NVIDIA driver is not installed".into()))?;
                unsafe {
                    Ok(Self {
                        $($field: *library.get(concat!($symbol, "\0").as_bytes()).map_err(|e| {
                            GpuError::Unavailable(format!("the NVIDIA driver is too old: {e}"))
                        })?,)*
                        _library: library,
                    })
                }
            }
        }
    };
}

api! {
    init = "cuInit"(c_uint);
    device_count = "cuDeviceGetCount"(*mut c_int);
    device_get = "cuDeviceGet"(*mut c_int, c_int);
    device_name = "cuDeviceGetName"(*mut c_char, c_int, c_int);
    device_attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    ctx_create = "cuCtxCreate_v2"(*mut Handle, c_uint, c_int);
    ctx_destroy = "cuCtxDestroy_v2"(Handle);
    ctx_set = "cuCtxSetCurrent"(Handle);
    ctx_sync = "cuCtxSynchronize"();
    module_load = "cuModuleLoadDataEx"(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_global = "cuModuleGetGlobal_v2"(*mut u64, *mut usize, Handle, *const c_char);
    module_function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    mem_info = "cuMemGetInfo_v2"(*mut usize, *mut usize);
    mem_alloc = "cuMemAlloc_v2"(*mut u64, usize);
    mem_free = "cuMemFree_v2"(u64);
    mem_host_alloc = "cuMemAllocHost_v2"(*mut *mut c_void, usize);
    mem_host_free = "cuMemFreeHost"(*mut c_void);
    memset = "cuMemsetD8_v2"(u64, u8, usize);
    copy_htod = "cuMemcpyHtoD_v2"(u64, *const c_void, usize);
    copy_dtoh = "cuMemcpyDtoH_v2"(*mut c_void, u64, usize);
    copy_dtoh_async = "cuMemcpyDtoHAsync_v2"(*mut c_void, u64, usize, Handle);
    copy_dtod = "cuMemcpyDtoD_v2"(u64, u64, usize);
    launch = "cuLaunchKernel"(
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle,
        *mut *mut c_void, *mut *mut c_void
    );
    function_attribute = "cuFuncSetAttribute"(Handle, c_int, c_int);
    error_name = "cuGetErrorName"(CuResult, *mut *const c_char);
}

const OUT_OF_MEMORY: CuResult = 2;
const SCHED_BLOCKING_SYNC: c_uint = 4;
const COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
const MAX_DYNAMIC_SHARED_SIZE: c_int = 8;
const JIT_MAX_REGISTERS: c_int = 0;
const JIT_ERROR_LOG_BUFFER: c_int = 5;
const JIT_ERROR_LOG_BUFFER_SIZE: c_int = 6;
/// Registers per thread when the driver compiles the kernels, as in `gpu/build.sh`.
const MAX_REGISTERS: usize = 96;

/// Bytes moved per copy: the size of the page-locked bounce buffer.
pub(super) const STAGING: usize = 32 << 20;

/// One CUDA context with the kernels loaded.
pub(super) struct Cuda {
    api: Api,
    context: Handle,
    banks: Mutex<Vec<Bank>>,
    name: String,
    max_shared: usize,
    /// The bounce buffers that nobody uses now.
    staging: Mutex<Vec<*mut c_void>>,
    /// If a call failed.
    failed: AtomicBool,
}

/// The kernels, with a constant memory of their own. There is a bank per traverser, so that the
/// river programs of a game stay in place.
struct Bank {
    kernels: Vec<Handle>,
    constants: u64,
    /// `Constants::id` of what is there.
    loaded: u64,
}

pub(super) const BANKS: usize = 2;

static IDLE: Mutex<Idle<Cuda>> = Mutex::new(Idle::new());
/// The time of `IDLE` is another one.
static NEW_TIME: Condvar = Condvar::new();

/// What stays open for a while without a user.
struct Idle<T> {
    time: Duration,
    /// Each one with the last time that somebody else had it.
    held: Vec<(Arc<T>, Instant)>,
    /// If a thread is looking at them.
    watched: bool,
}

impl<T> Idle<T> {
    const fn new() -> Self {
        Self {
            time: Duration::ZERO,
            held: Vec::new(),
            watched: false,
        }
    }

    fn hold(&mut self, item: &Arc<T>, now: Instant) {
        if self.time.is_zero() {
            return;
        }
        match self.held.iter_mut().find(|(x, _)| Arc::ptr_eq(x, item)) {
            Some((_, last)) => *last = now,
            None => self.held.push((item.clone(), now)),
        }
    }

    /// Gives back those that `f` chooses, by the last time that somebody had them.
    fn take(&mut self, f: impl Fn(&T, Instant) -> bool) -> Vec<Arc<T>> {
        let held = std::mem::take(&mut self.held).into_iter();
        let (taken, held) = held.partition(|(item, last)| f(item, *last));
        self.held = held;
        let taken: Vec<_> = taken;
        taken.into_iter().map(|(item, _)| item).collect()
    }

    /// Gives back those that nobody used for the whole time.
    fn take_old(&mut self, now: Instant) -> Vec<Arc<T>> {
        for (item, last) in &mut self.held {
            if Arc::strong_count(item) > 1 {
                *last = now;
            }
        }
        let time = self.time;
        self.take(|_, last| now.duration_since(last) >= time)
    }
}

/// A bounce buffer for as long as somebody needs it. It is not a lock: whoever waits for the threads
/// of rayon may take another solve of the same GPU meanwhile.
struct Staging<'a> {
    cuda: &'a Cuda,
    at: *mut c_void,
    /// If the GPU may still write to it.
    busy: Cell<bool>,
}

impl Drop for Staging<'_> {
    fn drop(&mut self) {
        if self.busy.get() {
            let _ = self.cuda.sync();
        }
        lock(&self.cuda.staging).push(self.at);
    }
}

fn keep_open(cuda: &Arc<Cuda>) {
    let mut idle = lock(&IDLE);
    idle.hold(cuda, Instant::now());
    if idle.watched || idle.held.is_empty() {
        return;
    }
    // Without the thread it stays open.
    let watch = std::thread::Builder::new().spawn(|| loop {
        let idle = lock(&IDLE);
        let wait = (idle.time / 8).max(Duration::from_millis(10));
        let woken = NEW_TIME.wait_timeout(idle, wait);
        let (mut idle, _) = woken.unwrap_or_else(|e| e.into_inner());
        let mut old = idle.take_old(Instant::now());
        old.extend(idle.take(|cuda, _| cuda.failed.load(Relaxed)));
        idle.watched = !idle.held.is_empty();
        let watched = idle.watched;
        // Closing takes a while.
        drop(idle);
        drop(old);
        if !watched {
            break;
        }
    });
    idle.watched = watch.is_ok();
}

/// Nothing is left half done by a panic.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

impl Cuda {
    /// The context of device `ordinal`, shared by the solvers that are alive.
    pub fn get(ordinal: usize) -> Result<Arc<Self>, GpuError> {
        static OPEN: Mutex<Vec<(usize, Weak<Cuda>)>> = Mutex::new(Vec::new());
        let mut open = lock(&OPEN);
        // After an error of the device, a context only gives errors and keeps its memory.
        let failed = lock(&IDLE).take(|cuda, _| cuda.failed.load(Relaxed));
        drop(failed);
        open.retain(|(_, cuda)| cuda.upgrade().is_some_and(|x| !x.failed.load(Relaxed)));
        let found = open.iter().find(|(o, _)| *o == ordinal);
        let cuda = match found.and_then(|x| x.1.upgrade()) {
            Some(cuda) => cuda,
            None => {
                let cuda = Arc::new(Self::new(ordinal)?);
                open.push((ordinal, Arc::downgrade(&cuda)));
                cuda
            }
        };
        keep_open(&cuda);
        Ok(cuda)
    }

    pub fn set_idle_time(time: Duration) {
        lock(&IDLE).time = time;
        NEW_TIME.notify_all();
    }

    fn new(ordinal: usize) -> Result<Self, GpuError> {
        let api = Api::load()?;
        let unavailable =
            |what: &str, code| GpuError::Unavailable(format!("{what}: {}", error_name(&api, code)));
        unsafe {
            let code = (api.init)(0);
            if code != 0 {
                return Err(unavailable("cuInit", code));
            }
            let mut count = 0;
            (api.device_count)(&mut count);
            if ordinal >= count as usize {
                return Err(GpuError::Unavailable(format!(
                    "device {ordinal} does not exist; there are {count}"
                )));
            }
            let mut device = 0;
            let code = (api.device_get)(&mut device, ordinal as c_int);
            if code != 0 {
                return Err(unavailable("cuDeviceGet", code));
            }
            let mut name = [0 as c_char; 128];
            (api.device_name)(name.as_mut_ptr(), name.len() as c_int, device);
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut major = 0;
            (api.device_attribute)(&mut major, COMPUTE_CAPABILITY_MAJOR, device);
            if major < 8 {
                return Err(GpuError::Unavailable(format!(
                    "{name} is too old: an RTX 30 or a later GPU is needed"
                )));
            }

            let mut max_shared = 0;
            (api.device_attribute)(&mut max_shared, MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device);

            let mut context = std::ptr::null_mut();
            let code = (api.ctx_create)(&mut context, SCHED_BLOCKING_SYNC, device);
            if code != 0 {
                return Err(unavailable("cuCtxCreate", code));
            }
            let mut cuda = Self {
                api,
                context,
                banks: Mutex::new(Vec::new()),
                name,
                max_shared: max_shared as usize,
                staging: Mutex::new(Vec::new()),
                failed: AtomicBool::new(false),
            };
            for _ in 0..BANKS {
                let bank = cuda.load_kernels()?;
                cuda.banks.get_mut().unwrap().push(bank);
            }
            // It is needed soon.
            cuda.staging()?;
            Ok(cuda)
        }
    }

    unsafe fn load_kernels(&self) -> Result<Bank, GpuError> {
        // a copy, because the image must be aligned
        let other = std::env::var("PFS_KERNELS").ok().map(|p| std::fs::read(p).unwrap());
        let bytes = other.as_deref().unwrap_or(KERNELS_IMAGE);
        let mut image = vec![0u64; bytes.len().div_ceil(8)];
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), image.as_mut_ptr() as *mut u8, bytes.len());
        let mut log = vec![0u8; 8192];
        let mut options = [
            JIT_ERROR_LOG_BUFFER,
            JIT_ERROR_LOG_BUFFER_SIZE,
            JIT_MAX_REGISTERS,
        ];
        let mut values = [
            log.as_mut_ptr() as *mut c_void,
            log.len() as *mut c_void,
            MAX_REGISTERS as *mut c_void,
        ];
        let mut module = std::ptr::null_mut();
        let code = (self.api.module_load)(
            &mut module,
            image.as_ptr() as *const c_void,
            options.len() as c_uint,
            options.as_mut_ptr(),
            values.as_mut_ptr(),
        );
        if code != 0 {
            let log = String::from_utf8_lossy(&log);
            return Err(GpuError::Unavailable(format!(
                "the driver cannot load the kernels ({}): {}",
                error_name(&self.api, code),
                log.trim_end_matches('\0').trim()
            )));
        }
        let mut bank = Bank {
            kernels: Vec::new(),
            constants: 0,
            loaded: 0,
        };
        let mut size = 0;
        let symbol = c"pfs_constants";
        let code =
            (self.api.module_global)(&mut bank.constants, &mut size, module, symbol.as_ptr());
        self.check("cuModuleGetGlobal", code)?;
        assert_eq!(size, 4 * CONSTANTS);
        for name in KERNELS {
            let symbol = CString::new(*name).unwrap();
            let mut function = std::ptr::null_mut();
            let code = (self.api.module_function)(&mut function, module, symbol.as_ptr());
            self.check(name, code)?;
            // The default limit is 48 KB.
            let max = self.max_shared as c_int;
            let code = (self.api.function_attribute)(function, MAX_DYNAMIC_SHARED_SIZE, max);
            self.check("cuFuncSetAttribute", code)?;
            bank.kernels.push(function);
        }
        Ok(bank)
    }

    fn check(&self, what: &str, code: CuResult) -> Result<(), GpuError> {
        if code == 0 {
            return Ok(());
        }
        self.failed.store(true, Relaxed);
        Err(GpuError::Device(format!(
            "{what}: {}",
            error_name(&self.api, code)
        )))
    }

    /// Makes the context current: the caller may be on another thread than the last call.
    fn bind(&self) -> Result<(), GpuError> {
        self.check("cuCtxSetCurrent", unsafe {
            (self.api.ctx_set)(self.context)
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Largest shared memory of a block, in bytes.
    pub fn max_shared(&self) -> usize {
        self.max_shared
    }

    pub fn memory(&self) -> Result<(u64, u64), GpuError> {
        self.bind()?;
        let (mut free, mut total) = (0, 0);
        self.check("cuMemGetInfo", unsafe {
            (self.api.mem_info)(&mut free, &mut total)
        })?;
        Ok((free as u64, total as u64))
    }

    pub fn alloc(&self, bytes: usize) -> Result<u64, GpuError> {
        self.bind()?;
        let mut ptr = 0;
        match unsafe { (self.api.mem_alloc)(&mut ptr, bytes) } {
            OUT_OF_MEMORY => Err(GpuError::OutOfMemory {
                needed: bytes as u64,
                available: self.memory()?.0,
            }),
            code => self.check("cuMemAlloc", code).map(|()| ptr),
        }
    }

    pub fn free(&self, ptr: u64) {
        if self.bind().is_ok() {
            unsafe { (self.api.mem_free)(ptr) };
        }
    }

    pub fn zero(&self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        self.check("cuMemsetD8", unsafe { (self.api.memset)(ptr, 0, bytes) })
    }

    fn staging(&self) -> Result<Staging<'_>, GpuError> {
        let free = lock(&self.staging).pop();
        let mut at = free.unwrap_or(std::ptr::null_mut());
        if at.is_null() {
            self.bind()?;
            self.check("cuMemAllocHost", unsafe {
                (self.api.mem_host_alloc)(&mut at, STAGING)
            })?;
        }
        Ok(Staging {
            cuda: self,
            at,
            busy: Cell::new(false),
        })
    }

    pub fn upload(&self, dst: u64, src: *const c_void, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        let staging = self.staging()?;
        for at in (0..bytes).step_by(STAGING) {
            let n = STAGING.min(bytes - at);
            unsafe {
                std::ptr::copy_nonoverlapping((src as *const u8).add(at), staging.at as *mut u8, n);
                let code = (self.api.copy_htod)(dst + at as u64, staging.at, n);
                self.check("cuMemcpyHtoD", code)?;
            }
        }
        Ok(())
    }

    pub fn download(&self, dst: *mut c_void, src: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        let staging = self.staging()?;
        for at in (0..bytes).step_by(STAGING) {
            let n = STAGING.min(bytes - at);
            unsafe {
                let code = (self.api.copy_dtoh)(staging.at, src + at as u64, n);
                self.check("cuMemcpyDtoH", code)?;
                std::ptr::copy_nonoverlapping(staging.at as *const u8, (dst as *mut u8).add(at), n);
            }
        }
        Ok(())
    }

    /// Hands `f` each `(address, bytes)` of `parts`, up to half of `STAGING` long, while the next one
    /// is on its way.
    pub fn stream<P>(
        &self,
        mut parts: impl Iterator<Item = ((u64, usize), P)>,
        mut f: impl FnMut(P, *const c_void, usize) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        self.bind()?;
        let staging = self.staging()?;
        let mut half = 0;
        let mut start = || {
            let Some(((src, bytes), with)) = parts.next() else {
                return Ok(None);
            };
            assert!(bytes <= STAGING / 2);
            let to = unsafe { (staging.at as *mut u8).add(half * STAGING / 2) } as *mut c_void;
            half ^= 1;
            let null = std::ptr::null_mut();
            staging.busy.set(true);
            let code = unsafe { (self.api.copy_dtoh_async)(to, src, bytes, null) };
            self.check("cuMemcpyDtoHAsync", code)?;
            Ok(Some((with, to, bytes)))
        };
        let mut next = start()?;
        while let Some((with, data, bytes)) = next {
            self.sync()?;
            staging.busy.set(false);
            next = start()?;
            f(with, data, bytes)?;
        }
        Ok(())
    }

    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        self.check("cuMemcpyDtoD", unsafe {
            (self.api.copy_dtod)(dst, src, bytes)
        })
    }

    pub fn launch(&self, launch: &Launch) -> Result<(), GpuError> {
        self.bind()?;
        // Held until the launch is in the queue: another solver may want other constants.
        let mut banks = lock(&self.banks);
        let bank = &mut banks[launch.constants.map_or(0, |c| c.bank)];
        if let Some(constants) = launch.constants {
            if bank.loaded != constants.id {
                bank.loaded = 0;
                let buffer = &constants.buffer;
                self.copy(bank.constants, buffer.ptr(), buffer.bytes())?;
                bank.loaded = constants.id;
            }
        }
        let mut args = [launch.params as *const Params as *mut c_void];
        let code = unsafe {
            (self.api.launch)(
                bank.kernels[launch.kernel as usize],
                launch.blocks as c_uint,
                1,
                1,
                launch.threads as c_uint,
                1,
                1,
                launch.shared as c_uint,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.check(KERNELS[launch.kernel as usize], code)
    }

    pub fn sync(&self) -> Result<(), GpuError> {
        self.bind()?;
        self.check("cuCtxSynchronize", unsafe { (self.api.ctx_sync)() })
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        if self.bind().is_ok() {
            let staging = self.staging.get_mut().unwrap_or_else(|e| e.into_inner());
            unsafe {
                for buffer in staging.drain(..) {
                    (self.api.mem_host_free)(buffer);
                }
                (self.api.ctx_destroy)(self.context);
            }
        }
    }
}

fn error_name(api: &Api, code: CuResult) -> String {
    let mut name = std::ptr::null();
    unsafe {
        if (api.error_name)(code, &mut name) == 0 && !name.is_null() {
            return CStr::from_ptr(name).to_string_lossy().into_owned();
        }
    }
    format!("CUDA error {code}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_what_nobody_uses() {
        let (start, minute) = (Instant::now(), Duration::from_secs(60));
        let after = |seconds| start + Duration::from_secs(seconds);
        let mut idle = Idle::new();
        let used = Arc::new("used");
        idle.hold(&used, start);
        assert!(idle.held.is_empty(), "it is off by default");
        idle.time = minute;
        idle.hold(&used, start);
        idle.hold(&used, start);
        idle.hold(&Arc::new("unused"), start);
        idle.hold(&Arc::new("broken"), start);
        assert_eq!(idle.held.len(), 3);

        let broken = idle.take(|&x, _| x == "broken");
        assert_eq!(broken, [Arc::new("broken")]);
        let mut take = |seconds| {
            let old = idle.take_old(after(seconds));
            old.iter().map(|x| **x).collect::<Vec<_>>()
        };
        assert!(take(50).is_empty());
        assert_eq!(take(70), ["unused"]);
        assert!(take(75).is_empty());
        idle.hold(&used, after(100));
        drop(used);
        let mut take = |seconds| idle.take_old(after(seconds)).len();
        assert_eq!([take(159), take(160)], [0, 1]);
    }
}
