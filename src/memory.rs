//! Limit of the main memory that the games of this process may take.
//!
//! A machine without free memory swaps until it stops responding, so a game that does not fit is
//! refused before its memory is allocated.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const AUTOMATIC: u64 = u64::MAX;
const GIB: u64 = 1 << 30;

static LIMIT: AtomicU64 = AtomicU64::new(AUTOMATIC);
/// Memory of the live games.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Sets the memory, in bytes, that the games of this process may hold together. The default
/// (`None`) is what the system has available, but for a reserve: see [`available_memory`].
///
/// Games that are already allocated stay.
pub fn set_memory_limit(limit: Option<u64>) {
    LIMIT.store(limit.map_or(AUTOMATIC, |x| x.min(AUTOMATIC - 1)), Relaxed);
}

/// Memory, in bytes, that a new game may take now. [`PostFlopGame`](crate::PostFlopGame) refuses to
/// build a tree or to allocate a game above it.
pub fn memory_limit() -> u64 {
    match LIMIT.load(Relaxed) {
        AUTOMATIC => available_memory().unwrap_or(u64::MAX),
        limit => limit.saturating_sub(HELD.load(Relaxed)),
    }
}

/// Memory, in bytes, that this process can still take without harming the rest of the system: what
/// the system has available, or the rest of the limit of a control group (systemd's `MemoryMax`, a
/// container) when it is lower.
///
/// It leaves out a tenth of the total memory, up to 2 GiB, and what the live games have allocated
/// and not touched yet. `None` where the system does not tell (other than Linux).
pub fn available_memory() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = meminfo_bytes(&meminfo, "MemTotal:")?;
    let mut free = meminfo_bytes(&meminfo, "MemAvailable:")?;
    for (max, used) in control_groups() {
        total = total.min(max);
        free = free.min(max.saturating_sub(used));
    }
    let resident = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| meminfo_bytes(&status, "VmRSS:"))
        .unwrap_or(0);
    let pending = HELD.load(Relaxed).saturating_sub(resident);
    Some(free.saturating_sub((total / 10).min(2 * GIB) + pending))
}

/// `Err` when `bytes` do not fit in the limit. `what` needs them.
pub(crate) fn check(what: &str, bytes: u64) -> Result<(), String> {
    let limit = memory_limit();
    if bytes <= limit {
        return Ok(());
    }
    let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    Err(format!(
        "Not enough memory: {what} needs {:.1} MiB and the limit is {:.1} MiB",
        mib(bytes),
        mib(limit)
    ))
}

/// The memory of a game, counted until it is dropped.
#[derive(Default)]
pub(crate) struct Held(u64);

impl Held {
    pub fn set(&mut self, bytes: u64) {
        HELD.fetch_add(bytes, Relaxed);
        HELD.fetch_sub(self.0, Relaxed);
        self.0 = bytes;
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.set(0);
    }
}

fn meminfo_bytes(text: &str, key: &str) -> Option<u64> {
    let value = text.lines().find_map(|line| line.strip_prefix(key))?;
    let kib: u64 = value.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib * 1024)
}

/// Limit and use of the memory of each control group of this process that has a limit.
fn control_groups() -> Vec<(u64, u64)> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let mut found = Vec::new();
    for line in groups.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (root, files) = if id == "0" && controllers.is_empty() {
            ("/sys/fs/cgroup", ["memory.max", "memory.current"])
        } else if controllers.split(',').any(|c| c == "memory") {
            (
                "/sys/fs/cgroup/memory",
                ["memory.limit_in_bytes", "memory.usage_in_bytes"],
            )
        } else {
            continue;
        };
        // In a container the path can be the one that the host sees: then only the root exists.
        let inside: PathBuf = Path::new(root).join(path.trim_start_matches('/'));
        for folder in inside.ancestors().take_while(|f| f.starts_with(root)) {
            found.extend(control_group(folder, files));
        }
    }
    found
}

fn control_group(folder: &Path, [max, used]: [&str; 2]) -> Option<(u64, u64)> {
    let read = |name: &str| std::fs::read_to_string(folder.join(name)).ok();
    let max = read(max)?.trim().parse().ok()?;
    let used: u64 = read(used)?.trim().parse().ok()?;
    // The page cache counts as used, but the kernel gives it back.
    let cache = read("memory.stat")
        .and_then(|stat| {
            let of = |key: &str| {
                stat.lines()
                    .find_map(|line| line.strip_prefix(key)?.trim().parse::<u64>().ok())
            };
            Some(of("inactive_file ")? + of("active_file ").unwrap_or(0))
        })
        .unwrap_or(0);
    Some((max, used.saturating_sub(cache)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_group_limit_without_the_page_cache() {
        let folder = std::env::temp_dir().join(format!("pfs-memory-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let names = ["memory.max", "memory.current"];
        std::fs::write(folder.join("memory.max"), "max\n").unwrap();
        std::fs::write(folder.join("memory.current"), "700\n").unwrap();
        assert_eq!(control_group(&folder, names), None);
        std::fs::write(folder.join("memory.max"), "1000\n").unwrap();
        assert_eq!(control_group(&folder, names), Some((1000, 700)));
        let stat = "anon 500\ninactive_file 150\nactive_file 50\n";
        std::fs::write(folder.join("memory.stat"), stat).unwrap();
        assert_eq!(control_group(&folder, names), Some((1000, 500)));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_system_tells_what_is_available() {
        let available = available_memory().unwrap();
        assert!(available > 0 && available < 1 << 50);
    }

    #[test]
    fn meminfo() {
        let text = "MemTotal:       16384 kB\nMemAvailable:    1024 kB\n";
        assert_eq!(meminfo_bytes(text, "MemAvailable:"), Some(1 << 20));
        assert_eq!(meminfo_bytes(text, "SwapFree:"), None);
    }
}
