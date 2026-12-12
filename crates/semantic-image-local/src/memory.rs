//! Process and system memory: what is free, what this process holds, and giving freed memory
//! back to the system. Used for memory admission before each heavy stage (so a job fails with a
//! clear error instead of pushing a 16 GB machine into swap) and for reporting.

use candle_core::{Device, Tensor};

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

/// Device bytes that keep `t` alive: on Metal the length of its whole buffer (candle's pool
/// rounds sizes up to a power of two and hands out the smallest *free* pooled buffer that
/// fits, so a 2 MB tensor can hold a 64 MiB scratch buffer), on the CPU its whole storage (a
/// view holds its parent).
pub fn held_bytes(t: &Tensor) -> usize {
    let (storage, _) = t.storage_and_layout();
    match &*storage {
        #[cfg(feature = "metal")]
        candle_core::Storage::Metal(m) => m.buffer().length(),
        candle_core::Storage::Cpu(c) => {
            cpu_len(c).unwrap_or(t.elem_count()) * t.dtype().size_in_bytes()
        }
        #[allow(unreachable_patterns)]
        _ => t.elem_count() * t.dtype().size_in_bytes(),
    }
}

/// A copy of `t` in storage of exactly its size, for long-lived tensors (cache entries).
///
/// Metal: candle's pool cannot give that. It rounds every request up to a power of two and
/// reuses the smallest free pooled buffer that fits, so a small tensor created after big
/// scratch tensors were freed lands in (and pins) one of their buffers; `Tensor::copy` shares
/// the buffer (`MetalStorage::try_clone` clones the `Arc`). So the copy goes to a buffer of
/// exactly `t`'s bytes from `MetalDevice::new_private_buffer`, outside the pool. It is taken
/// out of the device's residency set right away: the set retains what it holds and only
/// pooled buffers are ever removed again. Buffers bound to an encoder are made resident by
/// Metal regardless, and in-flight command buffers retain them, so the buffer is freed with
/// its last tensor. A tensor that already fills its buffer exactly is returned as is.
///
/// Elsewhere (CPU): the allocations are exact already; a view into a larger tensor is copied
/// into a fresh contiguous tensor so it no longer holds its parent.
///
/// The copy is only enqueued; the source buffer stays valid until the copy has run (Metal
/// executes in order, and the pool never frees a buffer before a synchronize).
pub fn compact(t: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(feature = "metal")]
    if t.device().is_metal() {
        return compact_metal(t);
    }
    let (storage, layout) = t.storage_and_layout();
    let exact = layout.is_contiguous()
        && layout.start_offset() == 0
        && match &*storage {
            // Contiguous from offset 0: exact unless the storage holds more elements.
            candle_core::Storage::Cpu(c) => cpu_len(c) == Some(t.elem_count()),
            _ => true,
        };
    drop(storage);
    if exact {
        Ok(t.clone())
    } else {
        t.force_contiguous()
    }
}

/// The element count of a CPU storage, for the common dtypes.
fn cpu_len(c: &candle_core::CpuStorage) -> Option<usize> {
    use candle_core::CpuStorage as S;
    Some(match c {
        S::U8(v) => v.len(),
        S::U32(v) => v.len(),
        S::I16(v) => v.len(),
        S::I32(v) => v.len(),
        S::I64(v) => v.len(),
        S::BF16(v) => v.len(),
        S::F16(v) => v.len(),
        S::F32(v) => v.len(),
        S::F64(v) => v.len(),
        _ => return None,
    })
}

#[cfg(feature = "metal")]
fn compact_metal(t: &Tensor) -> candle_core::Result<Tensor> {
    use candle_core::backend::BackendStorage as _;
    use candle_core::{MetalStorage, Storage};
    let (storage, layout) = t.storage_and_layout();
    let Storage::Metal(src) = &*storage else {
        unreachable!("checked by the caller")
    };
    let (n, dtype) = (t.elem_count(), t.dtype());
    let bytes = n * dtype.size_in_bytes();
    if n == 0
        || (layout.is_contiguous() && layout.start_offset() == 0 && src.buffer().length() == bytes)
    {
        drop(storage);
        return Ok(t.clone());
    }
    let device = src.device().clone();
    let buffer = device.new_private_buffer(n, dtype, "compact")?;
    device.unregister_buffers([&*buffer]);
    let mut dst = MetalStorage::new(buffer, device, n, dtype);
    src.copy_strided_src(&mut dst, 0, layout)?;
    drop(storage);
    Ok(Tensor::from_storage(
        Storage::Metal(dst),
        t.shape().clone(),
        candle_core::op::BackpropOp::none(),
        false,
    ))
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

    /// A small tensor created after a big scratch tensor was freed lands in the scratch
    /// buffer (candle's pool); compacting moves it to an exact-size buffer, and the scratch
    /// buffer is released at the next synchronize. Metal only; run on the Mac with
    /// `--features metal -- --ignored` (`scripts/mac/ref_mem_validate.sh`).
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "Metal memory measurement (scripts/mac/ref_mem_validate.sh)"]
    fn compact_releases_pooled_scratch_on_metal() {
        let dev = Device::new_metal(0).unwrap();
        let Device::Metal(m) = &dev else {
            unreachable!()
        };
        let allocated = || m.metal_device().current_allocated_size();
        dev.synchronize().unwrap();
        let base = allocated();
        // A K/V-sized source, [1, 576, 12, 128] f32, then 64 MiB of scratch, freed but still
        // pooled (the private pool, like every op's output).
        let src = Tensor::randn(0f32, 1., (1, 576, 12, 128), &dev).unwrap();
        let scratch = Tensor::randn(0f32, 1., (16usize << 20,), &dev).unwrap();
        drop(scratch);
        // The f16 K/V (1.77 MB) takes the smallest free pooled buffer: the scratch one.
        let small = src.to_dtype(candle_core::DType::F16).unwrap();
        drop(src);
        let bytes = small.elem_count() * 2;
        let pinned = held_bytes(&small);
        println!("small {bytes} B, held {pinned} B before compaction");
        assert_eq!(
            pinned,
            64 << 20,
            "the pool's choice (find_available_buffer)"
        );
        let compacted = compact(&small).unwrap();
        assert_eq!(held_bytes(&compacted), bytes);
        let same = (&compacted - &small)
            .unwrap()
            .abs()
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(same, 0.0);
        drop(small);
        dev.synchronize().unwrap();
        let after = allocated();
        println!(
            "metal allocated: base {base}, after compaction + sync {after} (+{} B)",
            after.saturating_sub(base)
        );
        // Only the exact-size copy is left (page rounding aside), not the 64 MiB scratch.
        assert!(after < base + 4 * bytes, "{base} -> {after}");
        assert_eq!(
            compact(&compacted)
                .unwrap()
                .storage_and_layout()
                .1
                .start_offset(),
            0
        );
        drop(compacted);
        dev.synchronize().unwrap();
        println!("after dropping the copy: {}", allocated());
    }

    /// CPU: a view holding a larger parent is copied out; an exact tensor is kept as is.
    #[test]
    fn compact_on_cpu() {
        let parent = Tensor::arange(0f32, 64., &Device::Cpu).unwrap();
        let exact = compact(&parent).unwrap();
        // Kept as is: the same storage (one lock).
        assert!(std::ptr::eq(
            &*exact.storage_and_layout().0,
            &*parent.storage_and_layout().0
        ));
        assert_eq!(held_bytes(&parent), 256);
        let view = parent.reshape((8, 8)).unwrap().narrow(1, 2, 3).unwrap();
        assert_eq!(held_bytes(&view), 256);
        let c = compact(&view).unwrap();
        assert!(c.is_contiguous() && c.storage_and_layout().1.start_offset() == 0);
        assert_eq!(held_bytes(&c), 24 * 4);
        assert_eq!(c.to_vec2::<f32>().unwrap(), view.to_vec2::<f32>().unwrap());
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
