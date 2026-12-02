//! Process and system memory: what is free, what this process holds, and giving freed memory
//! back to the system. Used for memory admission before each heavy stage (so a job fails with a
//! clear error instead of pushing a 16 GB machine into swap) and for reporting.

use candle_core::Device;

/// A snapshot of memory, in bytes. Fields are `None` where the platform cannot tell.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStatus {
    /// Memory the system can hand out without swapping: on macOS the larger of free +
    /// inactive + purgeable + speculative pages and the kernel's `kern.memorystatus_level`
    /// share of physical memory; `MemAvailable` on Linux.
    pub available: Option<u64>,
    /// Physical memory.
    pub total: Option<u64>,
    /// This process's footprint (`phys_footprint` on macOS, resident set on Linux).
    pub footprint: Option<u64>,
    /// macOS memory pressure level: 1 normal, 2 warning, 4 critical.
    pub pressure: Option<u32>,
    /// Metal: bytes allocated by this process's device, and its recommended working set.
    pub metal_allocated: Option<u64>,
    pub metal_working_set: Option<u64>,
}

impl MemoryStatus {
    pub fn now(device: &Device) -> Self {
        let (metal_allocated, metal_working_set) = metal_sizes(device);
        Self {
            available: available_bytes(),
            total: total_bytes(),
            footprint: footprint_bytes(),
            pressure: pressure_level(),
            metal_allocated,
            metal_working_set,
        }
    }

    /// The pressure level's name.
    pub fn pressure_name(&self) -> Option<&'static str> {
        self.pressure.map(|p| match p {
            1 => "normal",
            2 => "warning",
            4 => "critical",
            _ => "unknown",
        })
    }
}

/// Gigabytes, for messages.
pub fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

#[cfg(feature = "metal")]
fn metal_sizes(device: &Device) -> (Option<u64>, Option<u64>) {
    match device {
        Device::Metal(m) => {
            let raw = m.metal_device();
            (
                Some(raw.current_allocated_size() as u64),
                Some(raw.recommended_max_working_set_size() as u64),
            )
        }
        _ => (None, None),
    }
}

#[cfg(not(feature = "metal"))]
fn metal_sizes(_: &Device) -> (Option<u64>, Option<u64>) {
    (None, None)
}

/// Waits for the device's queued work and drops its unused pooled buffers, then returns freed
/// host pages to the system. Never fails (it only logs).
pub fn release(device: &Device) {
    if let Err(e) = device.synchronize() {
        tracing::warn!("releasing device memory failed: {e}");
    }
    release_host_memory();
}

/// Returns freed heap pages to the system: the macOS allocator keeps freed large buffers
/// resident (GBs after loading a model tensor by tensor), glibc keeps its arenas.
pub fn release_host_memory() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: libmalloc API; a null zone means all zones, goal 0 as much as possible.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: glibc; trims all arenas.
        unsafe { libc::malloc_trim(0) };
    }
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `value` has `len` bytes; the kernel writes at most that many (4 or 8).
    let r = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    match (r, len) {
        (0, 8) => Some(value),
        (0, 4) => Some(value & 0xffff_ffff),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc's mach bindings (the mach2 crate is not a dependency)
pub fn available_bytes() -> Option<u64> {
    let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `stats` is a vm_statistics64 and `count` its size in integers.
    let r = unsafe {
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            (&mut stats as *mut libc::vm_statistics64).cast(),
            &mut count,
        )
    };
    if r != 0 {
        return None;
    }
    let page = sysctl_u64("hw.pagesize").unwrap_or(16384);
    let pages = stats.free_count as u64
        + stats.inactive_count as u64
        + stats.purgeable_count as u64
        + stats.speculative_count as u64;
    // The kernel's own figure (what `memory_pressure` reports as "free percentage"): also
    // counts file-backed pages it can drop, such as the page cache of model files.
    let level = sysctl_u64("kern.memorystatus_level")
        .zip(total_bytes())
        .map(|(pct, total)| total / 100 * pct.min(100));
    Some((pages * page).max(level.unwrap_or(0)))
}

#[cfg(target_os = "linux")]
pub fn available_bytes() -> Option<u64> {
    meminfo("MemAvailable:")
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn available_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "linux")]
fn meminfo(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with(key))?;
    let kb: u64 = line[key.len()..]
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb * 1024)
}

pub fn total_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    return sysctl_u64("hw.memsize");
    #[cfg(target_os = "linux")]
    return meminfo("MemTotal:");
    #[allow(unreachable_code)]
    None
}

/// This process's footprint.
pub fn footprint_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        // SAFETY: `proc_pid_rusage` fills the struct for this process's pid.
        let r = unsafe {
            libc::proc_pid_rusage(
                std::process::id() as i32,
                libc::RUSAGE_INFO_V4,
                &mut info as *mut _ as *mut libc::rusage_info_t,
            )
        };
        return (r == 0).then_some(info.ri_phys_footprint);
    }
    #[cfg(target_os = "linux")]
    {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        return Some(pages * 4096);
    }
    #[allow(unreachable_code)]
    None
}

/// The macOS memory pressure level (1 normal, 2 warning, 4 critical).
pub fn pressure_level() -> Option<u32> {
    #[cfg(target_os = "macos")]
    return sysctl_u64("kern.memorystatus_vm_pressure_level").map(|v| v as u32);
    #[allow(unreachable_code)]
    None
}

/// A global allocator that maps allocations of [`ReturningAllocator::THRESHOLD`] bytes and
/// more straight from the kernel (`mmap`) and unmaps them on free, and leaves smaller ones to
/// the system allocator.
///
/// macOS's allocator keeps freed large blocks in the process footprint indefinitely (measured
/// on macOS 27: 1 GB freed in 1–256 MB blocks stays at 1 GB footprint, and
/// `malloc_zone_pressure_relief` returns 0), so after a job the server would sit on the
/// gigabytes of host buffers model loading used. Unmapped memory leaves the footprint at once.
/// Use it in binaries:
///
/// ```ignore
/// #[cfg(target_os = "macos")]
/// #[global_allocator]
/// static ALLOC: semantic_image_local::memory::ReturningAllocator =
///     semantic_image_local::memory::ReturningAllocator;
/// ```
#[cfg(unix)]
pub struct ReturningAllocator;

#[cfg(unix)]
impl ReturningAllocator {
    /// Allocations from this size on are mapped (1 MiB).
    pub const THRESHOLD: usize = 1 << 20;
    /// Mapped memory is page aligned; larger alignments go to the system allocator.
    const MAX_ALIGN: usize = 4096;

    fn mapped(layout: std::alloc::Layout) -> bool {
        layout.size() >= Self::THRESHOLD && layout.align() <= Self::MAX_ALIGN
    }

    unsafe fn map(size: usize) -> *mut u8 {
        // SAFETY: an anonymous private mapping; no file, no fixed address.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            std::ptr::null_mut()
        } else {
            p.cast()
        }
    }
}

#[cfg(unix)]
unsafe impl std::alloc::GlobalAlloc for ReturningAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        match Self::mapped(layout) {
            true => unsafe { Self::map(layout.size()) },
            false => unsafe { std::alloc::System.alloc(layout) },
        }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        match Self::mapped(layout) {
            // Fresh anonymous pages are zero.
            true => unsafe { Self::map(layout.size()) },
            false => unsafe { std::alloc::System.alloc_zeroed(layout) },
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        match Self::mapped(layout) {
            // SAFETY: `ptr` came from `map(layout.size())`.
            true => unsafe {
                libc::munmap(ptr.cast(), layout.size());
            },
            false => unsafe { std::alloc::System.dealloc(ptr, layout) },
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller guarantees a valid layout for `new_size`.
        let new =
            unsafe { std::alloc::Layout::from_size_align_unchecked(new_size, layout.align()) };
        if !Self::mapped(layout) && !Self::mapped(new) {
            return unsafe { std::alloc::System.realloc(ptr, layout, new_size) };
        }
        let out = unsafe { self.alloc(new) };
        if !out.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, out, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_on_this_machine() {
        let s = MemoryStatus::now(&Device::Cpu);
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            let (a, t, f) = (s.available.unwrap(), s.total.unwrap(), s.footprint.unwrap());
            assert!(a > 0 && a <= t && f > 0 && f < t, "{s:?}");
        }
        release_host_memory();
    }

    #[cfg(unix)]
    #[test]
    fn returning_allocator_round_trips() {
        use std::alloc::{GlobalAlloc, Layout};
        let a = ReturningAllocator;
        for size in [
            16,
            4096,
            ReturningAllocator::THRESHOLD - 1,
            ReturningAllocator::THRESHOLD,
            3 << 20,
        ] {
            let l = Layout::from_size_align(size, 8).unwrap();
            unsafe {
                let p = a.alloc_zeroed(l);
                assert!(!p.is_null());
                assert!(std::slice::from_raw_parts(p, size).iter().all(|&b| b == 0));
                p.write_bytes(7, size);
                // Grow across the threshold and shrink back; contents kept.
                let q = a.realloc(p, l, size * 2 + 1);
                assert_eq!(*q.add(size - 1), 7);
                let l2 = Layout::from_size_align(size * 2 + 1, 8).unwrap();
                let r = a.realloc(q, l2, size);
                assert_eq!(*r, 7);
                a.dealloc(r, l);
            }
        }
    }
}
