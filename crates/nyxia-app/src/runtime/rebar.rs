//! Opt-in `MemoryClass::DeviceHostCoherent` (ReBAR) guest graphics slab allocator.
//!
//! Gated behind `NYXIA_REBAR_ALLOC=1` (default off). When enabled and supported by the live
//! [`HostGpu`], eligible `MEM_GRAPHICS` virtual allocations are satisfied from persistently
//! mapped `DeviceHostCoherent` buffers fitting strictly below the 40-bit guest VA ceiling,
//! while falling back cleanly to standard OS virtual memory otherwise.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, HostGpu};
use nyxia_hle::{
    GUEST_VA_LIMIT_40BIT, GpuHeapAllocation, GuestGpuHeapAllocator, KernelContext,
    RebarEligibilityMode,
};
use nyxia_os::ALLOCATION_GRANULARITY;

/// Environment variable enabling ReBAR-backed `MEM_GRAPHICS` allocations (`1` / `true`).
pub const REBAR_ALLOC_ENV: &str = "NYXIA_REBAR_ALLOC";
/// Environment variable overriding the maximum ReBAR budget in MiB (default `4096`).
pub const REBAR_BUDGET_MB_ENV: &str = "NYXIA_REBAR_BUDGET_MB";
/// Environment variable overriding the minimum ReBAR slab size in bytes (default `1 MiB`).
pub const REBAR_MIN_BYTES_ENV: &str = "NYXIA_REBAR_MIN_BYTES";
/// Environment variable selecting ReBAR eligibility mode (`graphics`, `wide`, or `all`).
pub const REBAR_MODE_ENV: &str = "NYXIA_REBAR_MODE";

/// Default maximum ReBAR budget (`4096` MiB), further capped to half the reported heap.
pub const DEFAULT_REBAR_BUDGET_MB: u64 = 4096;
/// Default minimum slab size (`1 MiB`) so small allocations remain in system RAM.
pub const DEFAULT_REBAR_MIN_BYTES: usize = 1 << 20;
/// Default minimum live `DEVICE_LOCAL` headroom required before allocating (`2 GiB`).
pub const DEFAULT_REBAR_MIN_HEADROOM_BYTES: u64 = 2u64 << 30;

const ALL_GPU_BUFFER_USAGE: BufferUsage = BufferUsage {
    copy_source: true,
    copy_dest: true,
    vertex: true,
    index: true,
    constant: true,
    shader_read: true,
    unordered_access: true,
    indirect: true,
};

const MAX_VA_CEILING_WARNINGS: u64 = 8;

/// Runtime configuration parsed for [`RebarGpuHeapAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarConfig {
    /// Whether `NYXIA_REBAR_ALLOC` enabled the allocator.
    pub enabled: bool,
    /// Configured budget ceiling in bytes before capping to `heap_bytes / 2`.
    pub budget_bytes: u64,
    /// Minimum slab size threshold in bytes.
    pub min_slab_bytes: usize,
    /// Minimum required live `DEVICE_LOCAL` headroom in bytes when budget reporting is supported.
    pub min_headroom_bytes: u64,
    /// Opt-in eligibility mode controlling which committed `XMemVirtualAlloc` calls route to ReBAR.
    pub mode: RebarEligibilityMode,
}

impl Default for RebarConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            budget_bytes: DEFAULT_REBAR_BUDGET_MB << 20,
            min_slab_bytes: DEFAULT_REBAR_MIN_BYTES,
            min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
            mode: RebarEligibilityMode::Graphics,
        }
    }
}

impl RebarConfig {
    /// Read ReBAR configuration from process environment variables.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_raw_with_mode(
            std::env::var_os(REBAR_ALLOC_ENV).as_deref(),
            std::env::var_os(REBAR_BUDGET_MB_ENV).as_deref(),
            std::env::var_os(REBAR_MIN_BYTES_ENV).as_deref(),
            std::env::var_os(REBAR_MODE_ENV).as_deref(),
        )
    }

    /// Parse configuration from optional raw OS strings (invalid numeric values use defaults).
    #[cfg(test)]
    #[must_use]
    pub fn from_raw(
        alloc_flag: Option<&OsStr>,
        budget_mb: Option<&OsStr>,
        min_bytes: Option<&OsStr>,
    ) -> Self {
        Self::from_raw_with_mode(alloc_flag, budget_mb, min_bytes, None)
    }

    /// Parse configuration including optional `NYXIA_REBAR_MODE` (`graphics`, `wide`, `all`).
    #[must_use]
    pub fn from_raw_with_mode(
        alloc_flag: Option<&OsStr>,
        budget_mb: Option<&OsStr>,
        min_bytes: Option<&OsStr>,
        mode_raw: Option<&OsStr>,
    ) -> Self {
        let enabled = alloc_flag
            .and_then(OsStr::to_str)
            .map(str::trim)
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let budget_mb = budget_mb
            .and_then(OsStr::to_str)
            .map(str::trim)
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_REBAR_BUDGET_MB);
        let min_slab_bytes = min_bytes
            .and_then(OsStr::to_str)
            .map(str::trim)
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_REBAR_MIN_BYTES);
        let mode = mode_raw
            .and_then(OsStr::to_str)
            .and_then(RebarEligibilityMode::parse)
            .unwrap_or(RebarEligibilityMode::Graphics);
        Self {
            enabled,
            budget_bytes: budget_mb.saturating_mul(1 << 20),
            min_slab_bytes,
            min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
            mode,
        }
    }
}

/// Metadata stored per live ReBAR slab in [`RebarSlabTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarSlabInfo {
    /// Underlying Gantry host buffer identifier.
    pub buffer_id: BufferId,
    /// Guest/host-visible base virtual address.
    pub base_va: usize,
    /// Allocated slab size in bytes.
    pub size: usize,
    /// GPU buffer device address (BDA) corresponding to `base_va`.
    pub gpu_bda: u64,
    /// Opaque token matching [`GpuHeapAllocation::token`].
    pub token: u64,
}

/// Thread-safe interval map of live ReBAR slabs keyed by guest `base_va`.
#[derive(Debug, Default)]
pub struct RebarSlabTable {
    slabs: RwLock<BTreeMap<usize, RebarSlabInfo>>,
}

impl RebarSlabTable {
    /// Create an empty slab table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert `info` if it does not overlap any existing live slab.
    pub fn insert(&self, info: RebarSlabInfo) -> bool {
        let Some(end) = info.base_va.checked_add(info.size) else {
            return false;
        };
        if info.size == 0 {
            return false;
        }
        let mut guard = self.slabs.write().unwrap_or_else(|e| e.into_inner());
        let overlaps = guard
            .range(..end)
            .next_back()
            .is_some_and(|(&base, s)| base.saturating_add(s.size) > info.base_va);
        if overlaps {
            return false;
        }
        guard.insert(info.base_va, info);
        true
    }

    /// Remove and return the live slab starting at `base_va`, if present.
    pub fn remove_by_base(&self, base_va: usize) -> Option<RebarSlabInfo> {
        let mut guard = self.slabs.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(&base_va)
    }

    /// Locate the live slab completely covering `[addr, addr + size)` in O(log N) time.
    #[must_use]
    pub fn lookup_by_guest_va(&self, addr: usize, size: usize) -> Option<RebarSlabInfo> {
        let end = addr.checked_add(size)?;
        let guard = self.slabs.read().unwrap_or_else(|e| e.into_inner());
        let (&base, &info) = guard.range(..=addr).next_back()?;
        let slab_end = base.checked_add(info.size)?;
        (addr >= base && end <= slab_end).then_some(info)
    }

    /// Number of currently live slabs in the table.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slabs.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Whether the slab table contains no live slabs.
    #[cfg(test)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Optional timeline hook allowing retired ReBAR buffers to be reclaimed only after
/// the GPU completes the epoch at which they were retired.
pub trait DeferredRetirementHook: Send + Sync {
    /// Epoch tag to assign to a buffer retired right now.
    fn current_retire_epoch(&self) -> u64;
    /// Highest epoch known to have completed on the GPU.
    fn completed_epoch(&self) -> u64;
    /// Attempt to transfer ownership of a retired buffer onto a live device's timeline reaper.
    ///
    /// Returns `true` when the hook accepted ownership (the caller must NOT push the buffer into
    /// `pending_retires` or call `destroy_buffer` a second time).
    fn try_retire_buffer(&self, _buffer_id: BufferId, _size: u64) -> bool {
        false
    }
    /// When `true`, a `false` return from [`Self::try_retire_buffer`] falls back to
    /// `flush_retired()` (`wait_idle()` + destroy) instead of epoch-polling `drain_completed()`.
    fn flush_on_unaccepted_retire(&self) -> bool {
        false
    }
}

/// Snapshot of [`RebarGpuHeapAllocator`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RebarAllocatorStatsSnapshot {
    /// Total `try_alloc` calls attempted.
    pub attempts: u64,
    /// Total successful slab allocations.
    pub allocs: u64,
    /// Cumulative bytes allocated across all successful slabs.
    pub bytes_allocated: u64,
    /// Currently reserved/live bytes (including pending-retire slabs).
    pub live_bytes: u64,
    /// High-water mark of `live_bytes`.
    pub peak_bytes: u64,
    /// Fallbacks caused by hitting the effective ReBAR budget cap.
    pub fallbacks_budget: u64,
    /// Fallbacks caused by insufficient live `DEVICE_LOCAL` headroom.
    pub fallbacks_headroom: u64,
    /// Fallbacks caused by a host pointer exceeding the 40-bit guest VA ceiling or alignment.
    pub fallbacks_va_ceiling: u64,
    /// Fallbacks caused by requests smaller than `min_slab_bytes`.
    pub fallbacks_small: u64,
    /// Fallbacks caused by driver/host errors or unsupported limits.
    pub fallbacks_driver: u64,
    /// Total slabs retired via `MEM_RELEASE` or teardown.
    pub retires: u64,
    /// Total retired slabs actually destroyed on the host after GPU completion.
    pub destroyed: u64,
}

#[derive(Default)]
struct RebarAllocatorStats {
    attempts: AtomicU64,
    allocs: AtomicU64,
    bytes_allocated: AtomicU64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    fallbacks_budget: AtomicU64,
    fallbacks_headroom: AtomicU64,
    fallbacks_va_ceiling: AtomicU64,
    fallbacks_small: AtomicU64,
    fallbacks_driver: AtomicU64,
    retires: AtomicU64,
    destroyed: AtomicU64,
}

impl RebarAllocatorStats {
    fn snapshot(&self) -> RebarAllocatorStatsSnapshot {
        RebarAllocatorStatsSnapshot {
            attempts: self.attempts.load(Ordering::Relaxed),
            allocs: self.allocs.load(Ordering::Relaxed),
            bytes_allocated: self.bytes_allocated.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_bytes: self.peak_bytes.load(Ordering::Relaxed),
            fallbacks_budget: self.fallbacks_budget.load(Ordering::Relaxed),
            fallbacks_headroom: self.fallbacks_headroom.load(Ordering::Relaxed),
            fallbacks_va_ceiling: self.fallbacks_va_ceiling.load(Ordering::Relaxed),
            fallbacks_small: self.fallbacks_small.load(Ordering::Relaxed),
            fallbacks_driver: self.fallbacks_driver.load(Ordering::Relaxed),
            retires: self.retires.load(Ordering::Relaxed),
            destroyed: self.destroyed.load(Ordering::Relaxed),
        }
    }

    fn update_peak(&self, live: u64) {
        self.peak_bytes.fetch_max(live, Ordering::Relaxed);
    }
}

struct PendingRetire {
    buffer_id: BufferId,
    size: u64,
    retire_epoch: u64,
}

#[inline]
fn pack_buffer_id(id: BufferId) -> u64 {
    (u64::from(id.generation()) << 32) | u64::from(id.index())
}

#[inline]
fn unpack_buffer_id(token: u64) -> BufferId {
    BufferId::new(token as u32, (token >> 32) as u32)
}

#[inline]
fn align_up_usize(value: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// [`GuestGpuHeapAllocator`] backed by Gantry `MemoryClass::DeviceHostCoherent` buffers.
pub struct RebarGpuHeapAllocator {
    host: Arc<dyn HostGpu>,
    config: RebarConfig,
    effective_budget_bytes: u64,
    slabs: Arc<RebarSlabTable>,
    stats: RebarAllocatorStats,
    retirement_hook: OnceLock<Arc<dyn DeferredRetirementHook>>,
    pending_retires: Mutex<Vec<PendingRetire>>,
}

impl RebarGpuHeapAllocator {
    /// Construct a new allocator if `config.enabled` is true and `host` advertises
    /// `device_host_coherent_buffers` with a non-zero heap.
    #[must_use]
    pub fn new(host: Arc<dyn HostGpu>, config: RebarConfig) -> Option<Arc<Self>> {
        if !config.enabled {
            return None;
        }
        let features = host.features();
        if !features.device_host_coherent_buffers || features.device_host_coherent_heap_bytes == 0 {
            return None;
        }
        let effective_budget_bytes = config
            .budget_bytes
            .min(features.device_host_coherent_heap_bytes / 2);
        if effective_budget_bytes == 0 {
            return None;
        }
        Some(Arc::new(Self {
            host,
            config,
            effective_budget_bytes,
            slabs: Arc::new(RebarSlabTable::new()),
            stats: RebarAllocatorStats::default(),
            retirement_hook: OnceLock::new(),
            pending_retires: Mutex::new(Vec::new()),
        }))
    }

    /// Construct a new allocator using [`RebarConfig::from_env`].
    #[must_use]
    pub fn try_new_from_env(host: Arc<dyn HostGpu>) -> Option<Arc<Self>> {
        Self::new(host, RebarConfig::from_env())
    }

    /// Attach an optional deferred timeline retirement hook (may be set once).
    pub fn set_retirement_hook(&self, hook: Arc<dyn DeferredRetirementHook>) -> bool {
        self.retirement_hook.set(hook).is_ok()
    }

    /// Effective budget ceiling after capping to `device_host_coherent_heap_bytes / 2`.
    #[must_use]
    pub const fn effective_budget_bytes(&self) -> u64 {
        self.effective_budget_bytes
    }

    /// Configured [`RebarEligibilityMode`].
    #[must_use]
    pub const fn mode(&self) -> RebarEligibilityMode {
        self.config.mode
    }

    /// Shared live slab lookup table for downstream resource routing.
    #[cfg(test)]
    #[must_use]
    pub fn slab_table(&self) -> &Arc<RebarSlabTable> {
        &self.slabs
    }

    /// Build a [`nyxia_d3d12::RebarBackingResolver`] backed by this allocator's live slab table.
    #[must_use]
    pub fn backing_resolver(&self) -> nyxia_d3d12::RebarBackingResolver {
        let slabs = Arc::clone(&self.slabs);
        Arc::new(move |addr: usize, size: usize| {
            slabs
                .lookup_by_guest_va(addr, size)
                .map(|info| nyxia_d3d12::RebarSlabBacking {
                    buffer_id: info.buffer_id,
                    base_va: info.base_va,
                    size: info.size,
                    gpu_bda: info.gpu_bda,
                })
        })
    }

    /// Convenience lookup forwarding to [`RebarSlabTable::lookup_by_guest_va`].
    #[cfg(test)]
    #[must_use]
    pub fn lookup_by_guest_va(&self, addr: usize, size: usize) -> Option<RebarSlabInfo> {
        self.slabs.lookup_by_guest_va(addr, size)
    }

    /// Snapshot current atomic counters.
    #[must_use]
    pub fn stats(&self) -> RebarAllocatorStatsSnapshot {
        self.stats.snapshot()
    }

    /// Format a single-line diagnostic summary of allocator counters.
    #[must_use]
    pub fn format_stats(&self) -> String {
        let s = self.stats();
        format!(
            "[nyxia-rebar] mode={} budget_mib={} attempts={} allocs={} bytes_mib={} live_mib={} peak_mib={} retires={} destroyed={} fallbacks(budget={},headroom={},va_ceiling={},small={},driver={})",
            self.config.mode.as_str(),
            self.effective_budget_bytes >> 20,
            s.attempts,
            s.allocs,
            s.bytes_allocated >> 20,
            s.live_bytes >> 20,
            s.peak_bytes >> 20,
            s.retires,
            s.destroyed,
            s.fallbacks_budget,
            s.fallbacks_headroom,
            s.fallbacks_va_ceiling,
            s.fallbacks_small,
            s.fallbacks_driver,
        )
    }

    /// Destroy all pending-retire buffers whose `retire_epoch <= completed_epoch`.
    ///
    /// No-op returning `0` when no [`DeferredRetirementHook`] is attached.
    pub fn drain_completed(&self) -> usize {
        let Some(hook) = self.retirement_hook.get() else {
            return 0;
        };
        let completed = hook.completed_epoch();
        let ready: Vec<PendingRetire> = {
            let mut guard = self
                .pending_retires
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut ready = Vec::new();
            let mut keep = Vec::with_capacity(guard.len());
            for entry in guard.drain(..) {
                if entry.retire_epoch <= completed {
                    ready.push(entry);
                } else {
                    keep.push(entry);
                }
            }
            *guard = keep;
            ready
        };
        let count = ready.len();
        for entry in ready {
            self.destroy_retired_entry(entry);
        }
        count
    }

    /// Drain all pending-retire buffers snapshotted before calling `host.wait_idle()`.
    ///
    /// Entries retired concurrently while `wait_idle()` is in flight remain queued for a
    /// subsequent flush so they are never destroyed without a covering wait. If
    /// `wait_idle()` fails (for example on device loss), the snapshotted batch is restored
    /// un-destroyed to guarantee zero use-after-free while returning `false`.
    pub fn flush_retired(&self) -> bool {
        let entries: Vec<PendingRetire> = {
            let mut guard = self
                .pending_retires
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                return true;
            }
            std::mem::take(&mut *guard)
        };
        if self.host.wait_idle().is_err() {
            let mut guard = self
                .pending_retires
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.splice(0..0, entries);
            return false;
        }
        for entry in entries {
            self.destroy_retired_entry(entry);
        }
        true
    }

    fn destroy_retired_entry(&self, entry: PendingRetire) {
        self.host.destroy_buffer(entry.buffer_id);
        self.stats
            .live_bytes
            .fetch_sub(entry.size, Ordering::AcqRel);
        self.stats.destroyed.fetch_add(1, Ordering::Relaxed);
    }

    fn reserve_budget(&self, bytes: u64) -> Option<u64> {
        let mut current = self.stats.live_bytes.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes)?;
            if next > self.effective_budget_bytes {
                return None;
            }
            match self.stats.live_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(next),
                Err(observed) => current = observed,
            }
        }
    }

    fn release_budget(&self, bytes: u64) {
        self.stats.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
    }
}

impl GuestGpuHeapAllocator for RebarGpuHeapAllocator {
    fn try_alloc(&self, size: usize, alignment: usize) -> Option<GpuHeapAllocation> {
        self.stats.attempts.fetch_add(1, Ordering::Relaxed);
        if self.retirement_hook.get().is_some() {
            let _ = self.drain_completed();
        }
        let required_align = alignment.max(ALLOCATION_GRANULARITY);
        let Some(aligned_size) = align_up_usize(size, required_align) else {
            self.stats.fallbacks_driver.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if aligned_size < self.config.min_slab_bytes {
            self.stats.fallbacks_small.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let aligned_u64 = aligned_size as u64;
        let max_buffer = self.host.features().max_buffer_bytes;
        if max_buffer > 0 && aligned_u64 > max_buffer {
            self.stats.fallbacks_driver.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if let Some(usage) = self.host.memory_budget_usage() {
            let headroom = usage
                .device_local_budget
                .saturating_sub(usage.device_local_usage);
            let required = aligned_u64.saturating_add(self.config.min_headroom_bytes);
            if headroom < required {
                self.stats
                    .fallbacks_headroom
                    .fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
        let Some(new_live) = self.reserve_budget(aligned_u64) else {
            self.stats.fallbacks_budget.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        let desc = BufferDesc::new(aligned_u64, ALL_GPU_BUFFER_USAGE)
            .in_memory(MemoryClass::DeviceHostCoherent);
        let Ok(buffer_id) = self.host.create_buffer(&desc) else {
            self.release_budget(aligned_u64);
            self.stats.fallbacks_driver.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let Ok(ptr) = self.host.buffer_host_ptr(buffer_id) else {
            self.host.destroy_buffer(buffer_id);
            self.release_budget(aligned_u64);
            self.stats.fallbacks_driver.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let Ok(gpu_addr) = self.host.buffer_address(buffer_id) else {
            self.host.destroy_buffer(buffer_id);
            self.release_budget(aligned_u64);
            self.stats.fallbacks_driver.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        let base_va = ptr as usize;
        let fits_40bit = base_va
            .checked_add(aligned_size)
            .is_some_and(|end| (end as u64) <= GUEST_VA_LIMIT_40BIT);
        if base_va == 0 || !base_va.is_multiple_of(required_align) || !fits_40bit {
            let count = self
                .stats
                .fallbacks_va_ceiling
                .fetch_add(1, Ordering::Relaxed);
            if count < MAX_VA_CEILING_WARNINGS {
                eprintln!(
                    "[nyxia-rebar] fallback: host ptr 0x{base_va:x} (size=0x{aligned_size:x}, align=0x{required_align:x}) violates 40-bit guest VA or alignment"
                );
            }
            self.host.destroy_buffer(buffer_id);
            self.release_budget(aligned_u64);
            return None;
        }

        let token = pack_buffer_id(buffer_id);
        let info = RebarSlabInfo {
            buffer_id,
            base_va,
            size: aligned_size,
            gpu_bda: gpu_addr,
            token,
        };
        if !self.slabs.insert(info) {
            self.host.destroy_buffer(buffer_id);
            self.release_budget(aligned_u64);
            self.stats.fallbacks_driver.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        self.stats.allocs.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_allocated
            .fetch_add(aligned_u64, Ordering::Relaxed);
        self.stats.update_peak(new_live);

        Some(GpuHeapAllocation {
            base: base_va,
            size: aligned_size,
            token,
            gpu_bda: gpu_addr,
        })
    }

    fn retire(&self, allocation: GpuHeapAllocation) {
        self.slabs.remove_by_base(allocation.base);
        self.stats.retires.fetch_add(1, Ordering::Relaxed);
        let buffer_id = unpack_buffer_id(allocation.token);
        let size_u64 = allocation.size as u64;
        if let Some(hook) = self.retirement_hook.get() {
            if hook.try_retire_buffer(buffer_id, size_u64) {
                // Ownership transferred to the device's `DeferredBufferReaper`; do NOT push into
                // `pending_retires` (avoids double-destroy). Release budget on handoff so live
                // churn does not permanently exhaust `effective_budget_bytes`; `destroyed` stays
                // strictly equal to direct `host.destroy_buffer` calls made by this allocator.
                self.release_budget(size_u64);
                return;
            }
            let entry = PendingRetire {
                buffer_id,
                size: size_u64,
                retire_epoch: hook.current_retire_epoch(),
            };
            {
                let mut guard = self
                    .pending_retires
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.push(entry);
            }
            if hook.flush_on_unaccepted_retire() {
                let _ = self.flush_retired();
            } else {
                let _ = self.drain_completed();
            }
            return;
        }
        let entry = PendingRetire {
            buffer_id,
            size: size_u64,
            retire_epoch: 0,
        };
        {
            let mut guard = self
                .pending_retires
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.push(entry);
        }
        let _ = self.flush_retired();
    }
}

impl Drop for RebarGpuHeapAllocator {
    fn drop(&mut self) {
        let _ = self.flush_retired();
    }
}

/// Attempt to construct and install [`RebarGpuHeapAllocator`] on `kernel` from environment
/// variables when `host` advertises `device_host_coherent_buffers`.
pub(crate) fn maybe_install_rebar_allocator(
    host: &Arc<dyn HostGpu>,
    kernel: &Arc<KernelContext>,
) -> Option<Arc<RebarGpuHeapAllocator>> {
    let allocator = RebarGpuHeapAllocator::try_new_from_env(Arc::clone(host))?;
    if !kernel.set_gpu_heap_allocator(Arc::clone(&allocator) as Arc<dyn GuestGpuHeapAllocator>) {
        return None;
    }
    kernel.set_rebar_eligibility_mode(allocator.config.mode);
    eprintln!(
        "[nyxia-rebar] enabled (effective_budget_mib={}, min_slab_bytes={}, min_headroom_mib={}, mode={})",
        allocator.effective_budget_bytes() >> 20,
        allocator.config.min_slab_bytes,
        allocator.config.min_headroom_bytes >> 20,
        allocator.config.mode.as_str(),
    );
    Some(allocator)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features, MemoryBudgetUsage};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, GpuAddress, MappedRange};
    use gantry_host_api::{GpuError, GpuResult};

    use super::*;

    type WaitIdleHook = Box<dyn FnOnce() + Send + Sync>;

    struct TestHost {
        inner: MockHost,
        base_va: AtomicU64,
        stride: u64,
        budget: Mutex<Option<MemoryBudgetUsage>>,
        fail_create_buffer: AtomicBool,
        fail_wait_idle: AtomicBool,
        on_wait_idle: Mutex<Option<WaitIdleHook>>,
        destroyed: Mutex<Vec<BufferId>>,
        import_calls: AtomicU64,
        wait_idle_calls: AtomicU64,
    }

    impl TestHost {
        fn new(heap_bytes: u64, base_va: u64) -> Arc<Self> {
            Arc::new(Self {
                inner: MockHost::new().with_device_host_coherent(heap_bytes),
                base_va: AtomicU64::new(base_va),
                stride: 16 << 20,
                budget: Mutex::new(None),
                fail_create_buffer: AtomicBool::new(false),
                fail_wait_idle: AtomicBool::new(false),
                on_wait_idle: Mutex::new(None),
                destroyed: Mutex::new(Vec::new()),
                import_calls: AtomicU64::new(0),
                wait_idle_calls: AtomicU64::new(0),
            })
        }

        fn import_calls(&self) -> u64 {
            self.import_calls.load(Ordering::Acquire)
        }

        fn wait_idle_calls(&self) -> u64 {
            self.wait_idle_calls.load(Ordering::Acquire)
        }

        fn set_budget(&self, usage: Option<MemoryBudgetUsage>) {
            *self.budget.lock().unwrap_or_else(|e| e.into_inner()) = usage;
        }

        fn set_on_wait_idle(&self, hook: impl FnOnce() + Send + Sync + 'static) {
            *self.on_wait_idle.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(hook));
        }

        fn destroyed_ids(&self) -> Vec<BufferId> {
            self.destroyed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }

        fn destroyed_count(&self) -> usize {
            self.destroyed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len()
        }
    }

    impl HostGpu for TestHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
            *self.budget.lock().unwrap_or_else(|e| e.into_inner())
        }
        fn host_memory_import_alignment(&self) -> Option<u64> {
            Some(ALLOCATION_GRANULARITY as u64)
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            _host_ptr: usize,
        ) -> GpuResult<BufferId> {
            self.import_calls.fetch_add(1, Ordering::AcqRel);
            self.inner.create_buffer(desc)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            if self.fail_create_buffer.load(Ordering::Acquire) {
                return Err(GpuError::OutOfMemory);
            }
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.destroyed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(buffer);
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
            let _ = self.inner.buffer_host_ptr(buffer)?;
            let addr = self.base_va.fetch_add(self.stride, Ordering::Relaxed);
            Ok(addr as *mut u8)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> GpuResult<gantry_host_api::TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: gantry_host_api::TextureId,
        ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> GpuResult<gantry_host_api::CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: gantry_host_api::CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: gantry_host_api::CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: gantry_host_api::CommandListId,
            viewports: &[gantry_host_api::command::Viewport],
        ) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(
            &self,
            list: gantry_host_api::CommandListId,
            scissors: &[gantry_host_api::command::ScissorRect],
        ) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: gantry_host_api::CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: gantry_host_api::CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: gantry_host_api::CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: gantry_host_api::CommandListId,
            first_slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: gantry_host_api::FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(
            &self,
            fence: gantry_host_api::FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn signal_fence(&self, fence: gantry_host_api::FenceId, value: u64) -> GpuResult<()> {
            self.inner.signal_fence(fence, value)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::AcqRel);
            let hook = self
                .on_wait_idle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(hook) = hook {
                hook();
            }
            if self.fail_wait_idle.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn create_query_heap(
            &self,
            desc: &gantry_host_api::query::QueryHeapDesc,
        ) -> GpuResult<gantry_host_api::QueryHeapId> {
            self.inner.create_query_heap(desc)
        }
        fn destroy_query_heap(&self, heap: gantry_host_api::QueryHeapId) {
            self.inner.destroy_query_heap(heap);
        }
        fn reset_queries(
            &self,
            list: gantry_host_api::CommandListId,
            range: gantry_host_api::query::QueryRange,
        ) -> GpuResult<()> {
            self.inner.reset_queries(list, range)
        }
        fn begin_query(
            &self,
            list: gantry_host_api::CommandListId,
            heap: gantry_host_api::QueryHeapId,
            index: u32,
        ) -> GpuResult<()> {
            self.inner.begin_query(list, heap, index)
        }
        fn end_query(
            &self,
            list: gantry_host_api::CommandListId,
            heap: gantry_host_api::QueryHeapId,
            index: u32,
        ) -> GpuResult<()> {
            self.inner.end_query(list, heap, index)
        }
        fn resolve_queries(
            &self,
            list: gantry_host_api::CommandListId,
            range: gantry_host_api::query::QueryRange,
            destination: GpuAddress,
        ) -> GpuResult<()> {
            self.inner.resolve_queries(list, range, destination)
        }
        fn write_timestamp(
            &self,
            list: gantry_host_api::CommandListId,
            heap: gantry_host_api::QueryHeapId,
            index: u32,
        ) -> GpuResult<()> {
            self.inner.write_timestamp(list, heap, index)
        }
    }

    struct ManualRetirementHook {
        current: AtomicU64,
        completed: AtomicU64,
    }

    impl DeferredRetirementHook for ManualRetirementHook {
        fn current_retire_epoch(&self) -> u64 {
            self.current.load(Ordering::Acquire)
        }
        fn completed_epoch(&self) -> u64 {
            self.completed.load(Ordering::Acquire)
        }
    }

    #[test]
    fn disabled_and_unsupported_hosts_return_none() {
        let host = Arc::new(MockHost::new().with_device_host_coherent(16 << 30));
        assert!(RebarGpuHeapAllocator::new(host, RebarConfig::default()).is_none());

        let unsupported = Arc::new(MockHost::new());
        let enabled = RebarConfig {
            enabled: true,
            ..RebarConfig::default()
        };
        assert!(RebarGpuHeapAllocator::new(unsupported, enabled).is_none());

        let cfg = RebarConfig::from_raw(Some(OsStr::new("1")), Some(OsStr::new("2048")), None);
        assert!(cfg.enabled);
        assert_eq!(cfg.budget_bytes, 2048 << 20);
        assert_eq!(cfg.min_slab_bytes, DEFAULT_REBAR_MIN_BYTES);
        assert!(!RebarConfig::from_raw(Some(OsStr::new("0")), None, None).enabled);
        assert_eq!(cfg.mode, RebarEligibilityMode::Graphics);
        assert_eq!(
            RebarConfig::from_raw_with_mode(
                Some(OsStr::new("1")),
                None,
                None,
                Some(OsStr::new("wide"))
            )
            .mode,
            RebarEligibilityMode::Wide
        );
        assert_eq!(
            RebarConfig::from_raw_with_mode(
                Some(OsStr::new("1")),
                None,
                None,
                Some(OsStr::new("ALL"))
            )
            .mode,
            RebarEligibilityMode::All
        );
        assert_eq!(
            RebarConfig::from_raw_with_mode(
                Some(OsStr::new("1")),
                None,
                None,
                Some(OsStr::new("bogus"))
            )
            .mode,
            RebarEligibilityMode::Graphics
        );
    }

    #[test]
    fn alloc_lookup_budget_cap_small_and_retire() {
        // Heap = 16 MiB -> half-heap cap = 8 MiB even though config asks for 4096 MiB.
        let host = TestHost::new(16 << 20, 0x2000_0000);
        let alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            RebarConfig {
                enabled: true,
                budget_bytes: 4096 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .expect("rebar allocator should initialize");
        assert_eq!(alloc.effective_budget_bytes(), 8 << 20);

        // Below min_slab_bytes -> fallback.
        assert!(alloc.try_alloc(512 << 10, ALLOCATION_GRANULARITY).is_none());
        assert_eq!(alloc.stats().fallbacks_small, 1);

        // Allocate 4 MiB + 4 MiB -> fills 8 MiB cap.
        let a = alloc
            .try_alloc(4 << 20, ALLOCATION_GRANULARITY)
            .expect("first 4 MiB slab");
        let b = alloc
            .try_alloc(4 << 20, ALLOCATION_GRANULARITY)
            .expect("second 4 MiB slab");
        assert_eq!(alloc.slab_table().len(), 2);

        // Subrange lookup works and rejects out-of-bounds.
        let hit = alloc
            .lookup_by_guest_va(a.base + 0x1000, 0x2000)
            .expect("subrange lookup");
        assert_eq!(hit.base_va, a.base);
        assert_eq!(hit.gpu_bda, a.gpu_bda);
        assert!(alloc.lookup_by_guest_va(a.base + a.size, 1).is_none());

        // Third allocation hits budget cap.
        assert!(alloc.try_alloc(1 << 20, ALLOCATION_GRANULARITY).is_none());
        assert_eq!(alloc.stats().fallbacks_budget, 1);

        // Retiring frees slab table entry, destroys buffer, and restores budget.
        alloc.retire(a);
        assert!(alloc.lookup_by_guest_va(a.base, 64).is_none());
        assert_eq!(alloc.stats().retires, 1);
        assert_eq!(alloc.stats().destroyed, 1);
        assert_eq!(alloc.stats().live_bytes, 4 << 20);
        assert_eq!(alloc.stats().peak_bytes, 8 << 20);

        alloc.retire(b);
        assert!(alloc.slab_table().is_empty());
        assert_eq!(alloc.stats().live_bytes, 0);
        assert_eq!(alloc.stats().destroyed, 2);
        assert_eq!(host.destroyed_count(), 2);
    }

    #[test]
    fn headroom_and_40bit_va_ceiling_fall_back_safely() {
        let host = TestHost::new(32 << 30, 0x2000_0000);
        host.set_budget(Some(MemoryBudgetUsage {
            device_local_usage: 15 << 30,
            device_local_budget: 16 << 30,
        }));
        let alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            RebarConfig {
                enabled: true,
                budget_bytes: 4096 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .unwrap();
        assert!(alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).is_none());
        assert_eq!(alloc.stats().fallbacks_headroom, 1);

        // Now give ample headroom, but return a pointer at the 40-bit VA ceiling.
        host.set_budget(Some(MemoryBudgetUsage {
            device_local_usage: 1 << 30,
            device_local_budget: 16 << 30,
        }));
        host.base_va
            .store(GUEST_VA_LIMIT_40BIT - (1 << 20), Ordering::Relaxed);
        assert!(alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).is_none());
        assert_eq!(alloc.stats().fallbacks_va_ceiling, 1);
        assert_eq!(alloc.stats().live_bytes, 0);
        assert_eq!(host.destroyed_count(), 1);
    }

    #[test]
    fn deferred_retirement_hook_and_failed_wait_idle_prevent_uaf() {
        let host = TestHost::new(64 << 20, 0x3000_0000);
        let hook = Arc::new(ManualRetirementHook {
            current: AtomicU64::new(5),
            completed: AtomicU64::new(4),
        });
        let alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            RebarConfig {
                enabled: true,
                budget_bytes: 32 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .unwrap();
        assert!(alloc.set_retirement_hook(Arc::clone(&hook) as Arc<dyn DeferredRetirementHook>));

        let s = alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).unwrap();
        alloc.retire(s);
        assert_eq!(alloc.stats().retires, 1);
        assert_eq!(alloc.stats().destroyed, 0);
        assert_eq!(host.destroyed_count(), 0);
        assert_eq!(alloc.stats().live_bytes, 2 << 20);

        // Once GPU finishes epoch 5, drain_completed destroys the buffer.
        hook.completed.store(5, Ordering::Release);
        assert_eq!(alloc.drain_completed(), 1);
        assert_eq!(alloc.stats().destroyed, 1);
        assert_eq!(alloc.stats().live_bytes, 0);
        assert_eq!(host.destroyed_count(), 1);

        // Without a hook, if wait_idle() fails, buffer is NOT destroyed (no UAF).
        let host2 = TestHost::new(64 << 20, 0x4000_0000);
        host2.fail_wait_idle.store(true, Ordering::Release);
        let alloc2 = RebarGpuHeapAllocator::new(
            Arc::clone(&host2) as Arc<dyn HostGpu>,
            RebarConfig {
                enabled: true,
                budget_bytes: 32 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .unwrap();
        let s2 = alloc2.try_alloc(2 << 20, ALLOCATION_GRANULARITY).unwrap();
        alloc2.retire(s2);
        assert_eq!(alloc2.stats().retires, 1);
        assert_eq!(alloc2.stats().destroyed, 0);
        assert_eq!(host2.destroyed_count(), 0);
        drop(alloc2);
        assert_eq!(host2.destroyed_count(), 0);
    }

    #[test]
    fn flush_retired_snapshots_before_wait_idle_and_restores_on_failure() {
        let host = TestHost::new(64 << 20, 0x5000_0000);
        let hook = Arc::new(ManualRetirementHook {
            current: AtomicU64::new(10),
            completed: AtomicU64::new(0),
        });
        let alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            RebarConfig {
                enabled: true,
                budget_bytes: 32 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .unwrap();
        // Keep `retire()` strictly queued so `flush_retired()` controls wait/destroy boundaries.
        assert!(alloc.set_retirement_hook(Arc::clone(&hook) as Arc<dyn DeferredRetirementHook>));

        let s1 = alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).unwrap();
        let s2 = alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).unwrap();
        let id1 = unpack_buffer_id(s1.token);
        let id2 = unpack_buffer_id(s2.token);

        alloc.retire(s1);
        let alloc_during_wait = Arc::clone(&alloc);
        host.set_on_wait_idle(move || {
            alloc_during_wait.retire(s2);
        });

        // In-progress flush must destroy only `s1`, leaving `s2` queued for a covering wait.
        assert!(alloc.flush_retired());
        assert_eq!(alloc.stats().destroyed, 1);
        assert_eq!(host.destroyed_ids(), vec![id1]);
        assert_eq!(alloc.stats().live_bytes, 2 << 20);

        // Subsequent flush covers and destroys `s2`.
        assert!(alloc.flush_retired());
        assert_eq!(alloc.stats().destroyed, 2);
        assert_eq!(host.destroyed_ids(), vec![id1, id2]);
        assert_eq!(alloc.stats().live_bytes, 0);

        // Failed wait_idle restores the snapshotted batch without destroying it.
        let s3 = alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).unwrap();
        let id3 = unpack_buffer_id(s3.token);
        alloc.retire(s3);
        host.fail_wait_idle.store(true, Ordering::Release);
        assert!(!alloc.flush_retired());
        assert_eq!(alloc.stats().destroyed, 2);
        assert_eq!(alloc.stats().live_bytes, 2 << 20);

        // Retrying after recovery destroys the restored batch.
        host.fail_wait_idle.store(false, Ordering::Release);
        assert!(alloc.flush_retired());
        assert_eq!(alloc.stats().destroyed, 3);
        assert_eq!(host.destroyed_ids(), vec![id1, id2, id3]);
        assert_eq!(alloc.stats().live_bytes, 0);
    }

    fn reserve_committed_below_40bit(
        mem: &dyn nyxia_os::HostMemory,
        size: usize,
    ) -> nyxia_os::VirtualRegion {
        for step in 1u64..=32 {
            let hint = (0x40_0000_0000u64 + step * 0x01_0000_0000u64) as usize;
            if let Ok(region) = mem.reserve_at(Some(hint), size, ALLOCATION_GRANULARITY) {
                let end = region.base().saturating_add(region.size()) as u64;
                if end <= GUEST_VA_LIMIT_40BIT
                    && mem
                        .commit(&region, 0, size, nyxia_os::MemoryProtection::ReadWrite)
                        .is_ok()
                {
                    return region;
                }
                let _ = mem.free(region);
            }
        }
        panic!("could not reserve a real committed region below 40-bit guest VA ceiling");
    }

    fn make_empty_test_vfs(
        prefix: &str,
    ) -> (
        crate::runtime::context::TempDir,
        Arc<dyn nyxia_vfs::TitleVfs>,
    ) {
        let tmp = crate::runtime::context::TempDir::new(prefix).unwrap();
        let vfs: Arc<dyn nyxia_vfs::TitleVfs> =
            Arc::new(nyxia_vfs::LooseDirVfs::open(tmp.path()).unwrap());
        (tmp, vfs)
    }

    fn create_test_xbox_device_and_cmdlist(
        d3d_ctx: &Arc<nyxia_d3d12::D3D12RuntimeContext>,
    ) -> (
        nyxia_d3d12::com::ComPtr<nyxia_d3d12::ID3D12Device>,
        nyxia_d3d12::com::ComPtr<nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList>,
    ) {
        let _dg = d3d_ctx.enter();
        let mut dev_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let device_iid = nyxia_d3d12::trace::guid_to_bytes(&nyxia_d3d12::com::IID_ID3D12DEVICE);
        let hr = unsafe {
            nyxia_d3d12::win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &device_iid,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, nyxia_d3d12::com::S_OK);
        assert!(!dev_ptr.is_null());
        let dev = unsafe {
            nyxia_d3d12::com::ComPtr::<nyxia_d3d12::ID3D12Device>::from_raw_owned(dev_ptr.cast())
        };

        let mut alloc_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_command_allocator)(
                dev.as_void_ptr(),
                nyxia_d3d12::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
                &nyxia_d3d12::com::IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        };
        assert_eq!(hr, nyxia_d3d12::com::S_OK);
        let cmd_alloc = unsafe {
            nyxia_d3d12::com::ComPtr::<nyxia_d3d12::allocator::ID3D12CommandAllocator>::from_raw_owned(
                alloc_ptr.cast(),
            )
        };

        let mut list_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_command_list)(
                dev.as_void_ptr(),
                0,
                nyxia_d3d12::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
                cmd_alloc.as_void_ptr(),
                std::ptr::null_mut(),
                &nyxia_d3d12::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list_ptr,
            )
        };
        assert_eq!(hr, nyxia_d3d12::com::S_OK);
        let cmd_list = unsafe {
            nyxia_d3d12::com::ComPtr::<nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList>::from_raw_owned(
                list_ptr.cast(),
            )
        };
        (dev, cmd_list)
    }

    #[test]
    fn e2e_rebar_wiring_direct_uma_shadow_bypass_and_timeline_retire() {
        let slab_size = 2usize << 20;
        let memory: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
        let backing = reserve_committed_below_40bit(&*memory, slab_size);
        let host = TestHost::new(64 << 20, backing.base() as u64);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;

        let (_vfs_tmp, vfs) = make_empty_test_vfs("rebar-e2e-direct");
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
        let kernel = KernelContext::new(vfs, Arc::clone(&memory), clock);

        let rebar_alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host_dyn),
            RebarConfig {
                enabled: true,
                budget_bytes: 16 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .expect("rebar allocator created");
        assert!(
            kernel
                .set_gpu_heap_allocator(Arc::clone(&rebar_alloc) as Arc<dyn GuestGpuHeapAllocator>)
        );

        let d3d_ctx = crate::runtime::build_d3d12_runtime_context(
            Arc::clone(&host_dyn),
            Arc::new(nyxia_d3d12::FrameSink::new()),
            None,
            &kernel,
        );
        crate::runtime::install_rebar_context_wiring(&d3d_ctx, &rebar_alloc);
        assert!(d3d_ctx.rebar_resolver().is_some());
        assert!(d3d_ctx.allocation_origin_query().is_some());

        let (dev, cmd_list) = create_test_xbox_device_and_cmdlist(&d3d_ctx);

        // Allocate through KernelContext::virtual_alloc_graphics -> RebarGpuHeapAllocator.
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_READWRITE: u32 = 0x04;
        let va = kernel
            .virtual_alloc_graphics(0, slab_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            .expect("MEM_GRAPHICS slab allocated via ReBAR");
        assert_eq!(va, backing.base());
        assert_eq!(rebar_alloc.stats().allocs, 1);

        let slab_info = rebar_alloc
            .lookup_by_guest_va(va, 4096)
            .expect("live slab present in table");

        // Resolve via UmaAutoImporter -> direct ReBAR hit, zero host import!
        let importer = cmd_list
            .state
            .uma_importer
            .as_ref()
            .expect("xbox cmdlist has UmaAutoImporter");
        let (buf_id, _bda, _rem, is_uma, is_rebar) = importer
            .resolve_or_auto_import_host_address_with_rebar_provenance((va + 0x1000) as u64, 256)
            .expect("rebar direct UMA hit");
        assert_eq!(buf_id, slab_info.buffer_id);
        assert!(!is_uma);
        assert!(is_rebar);
        assert_eq!(host.import_calls(), 0);
        assert!(dev.state.buffer_addrs.is_rebar_buffer(buf_id));
        assert!(dev.state.rebar_telemetry_snapshot().rebar_uma_direct_hits >= 1);

        // ShadowArena bypasses ReBAR-coherent slabs without creating shadow buffers.
        let shadow_res = dev.state.shadow_arena.ensure_shadow(buf_id);
        assert!(shadow_res.is_err());
        assert_eq!(dev.state.shadow_slabs_by_origin_snapshot().total_count(), 0);
        assert!(dev.state.rebar_telemetry_snapshot().rebar_shadow_bypasses >= 1);

        // Release via MEM_RELEASE -> retires onto live DeviceState's DeferredBufferReaper without
        // stalling on wait_idle() and without double-destroying the BufferId!
        let wait_idle_before = host.wait_idle_calls();
        const MEM_RELEASE: u32 = 0x8000;
        assert!(kernel.virtual_free(va, 0, MEM_RELEASE));
        assert_eq!(host.wait_idle_calls(), wait_idle_before);
        assert!(!dev.state.buffer_addrs.is_rebar_buffer(buf_id));
        assert!(rebar_alloc.lookup_by_guest_va(va, 64).is_none());
        assert_eq!(rebar_alloc.stats().retires, 1);
        assert_eq!(rebar_alloc.stats().live_bytes, 0);
        assert_eq!(rebar_alloc.stats().destroyed, 0);

        // Exactly one destroy across reaper + allocator drop + device drop.
        let _ = dev.state.deferred_buffer_reaper.reap_completed(&*host_dyn);
        let destroys_for_slab = host
            .destroyed_ids()
            .into_iter()
            .filter(|&id| id == buf_id)
            .count();
        assert_eq!(destroys_for_slab, 1);

        drop(cmd_list);
        drop(dev);
        drop(d3d_ctx);
        drop(kernel);
        drop(rebar_alloc);
        let _ = memory.free(backing);
    }

    #[test]
    fn e2e_rebar_disabled_still_populates_shadow_slabs_by_origin() {
        let host = TestHost::new(64 << 20, 0x2000_0000);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let (_vfs_tmp, vfs) = make_empty_test_vfs("rebar-e2e-disabled");
        let memory: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
        let kernel = KernelContext::new(vfs, Arc::clone(&memory), clock);

        // NYXIA_REBAR_ALLOC=0: no RebarGpuHeapAllocator, no rebar_resolver, but
        // allocation_origin_query IS wired unconditionally!
        let d3d_ctx = crate::runtime::build_d3d12_runtime_context(
            Arc::clone(&host_dyn),
            Arc::new(nyxia_d3d12::FrameSink::new()),
            None,
            &kernel,
        );
        assert!(d3d_ctx.rebar_resolver().is_none());
        assert!(d3d_ctx.allocation_origin_query().is_some());

        let (dev, cmd_list) = create_test_xbox_device_and_cmdlist(&d3d_ctx);

        const MEM_RESERVE: u32 = 0x2000;
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_READWRITE: u32 = 0x04;
        let va = kernel.virtual_alloc_with_origin(
            0,
            64 << 10,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            nyxia_hle::VirtualAllocationOrigin::XMemVirtualAlloc,
        );
        assert_ne!(va, 0);

        let importer = cmd_list
            .state
            .uma_importer
            .as_ref()
            .expect("xbox cmdlist has UmaAutoImporter");
        let (buf_id, _bda, _rem, is_uma, is_rebar) = importer
            .resolve_or_auto_import_host_address_with_rebar_provenance(va as u64, 256)
            .expect("fallback UMA import succeeds");
        assert!(is_uma);
        assert!(!is_rebar);
        assert_eq!(host.import_calls(), 1);

        let entry = dev
            .state
            .shadow_arena
            .ensure_shadow(buf_id)
            .expect("shadow slab created")
            .entry;
        let origins = dev.state.shadow_slabs_by_origin_snapshot();
        assert_eq!(origins.xmem_virtual_alloc.count, 1);
        assert_eq!(origins.xmem_virtual_alloc.bytes, entry.total_bytes);
        assert_eq!(origins.unknown.count, 0);

        drop(cmd_list);
        drop(dev);
        drop(d3d_ctx);
        drop(kernel);
    }

    #[test]
    fn e2e_rebar_multiple_live_devices_evicts_all_and_destroys_once() {
        let host = TestHost::new(64 << 20, 0x3000_0000);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let (_vfs_tmp, vfs) = make_empty_test_vfs("rebar-e2e-multidev");
        let memory: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
        let kernel = KernelContext::new(vfs, memory, clock);

        let rebar_alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host_dyn),
            RebarConfig {
                enabled: true,
                budget_bytes: 16 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .unwrap();
        let d3d_ctx = crate::runtime::build_d3d12_runtime_context(
            Arc::clone(&host_dyn),
            Arc::new(nyxia_d3d12::FrameSink::new()),
            None,
            &kernel,
        );
        crate::runtime::install_rebar_context_wiring(&d3d_ctx, &rebar_alloc);

        let (dev1, _) = create_test_xbox_device_and_cmdlist(&d3d_ctx);
        let (dev2, _) = create_test_xbox_device_and_cmdlist(&d3d_ctx);

        let slab = rebar_alloc
            .try_alloc(2 << 20, ALLOCATION_GRANULARITY)
            .unwrap();
        let buf_id = unpack_buffer_id(slab.token);
        assert!(dev1.state.buffer_addrs.insert_rebar_slab(
            slab.base as u64,
            slab.size as u64,
            buf_id,
            slab.gpu_bda
        ));
        assert!(dev2.state.buffer_addrs.insert_rebar_slab(
            slab.base as u64,
            slab.size as u64,
            buf_id,
            slab.gpu_bda
        ));

        let wait_idle_before = host.wait_idle_calls();
        rebar_alloc.retire(slab);
        // Both devices evicted; falls back to wait_idle() and destroys exactly once.
        assert!(!dev1.state.buffer_addrs.is_rebar_buffer(buf_id));
        assert!(!dev2.state.buffer_addrs.is_rebar_buffer(buf_id));
        assert_eq!(host.wait_idle_calls(), wait_idle_before + 1);
        assert_eq!(
            host.destroyed_ids()
                .into_iter()
                .filter(|&id| id == buf_id)
                .count(),
            1
        );
        assert_eq!(rebar_alloc.stats().destroyed, 1);
        assert_eq!(rebar_alloc.stats().live_bytes, 0);

        drop(dev1);
        drop(dev2);
        drop(d3d_ctx);
        drop(rebar_alloc);
    }

    #[test]
    fn stats_snapshot_accounts_for_every_attempt_across_all_fallback_reasons() {
        // Heap = 16 MiB -> effective budget = 8 MiB.
        let host = TestHost::new(16 << 20, 0x2000_0000);
        let alloc = RebarGpuHeapAllocator::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            RebarConfig {
                enabled: true,
                budget_bytes: 4096 << 20,
                min_slab_bytes: 1 << 20,
                min_headroom_bytes: DEFAULT_REBAR_MIN_HEADROOM_BYTES,
                mode: RebarEligibilityMode::Graphics,
            },
        )
        .expect("rebar allocator should initialize");

        // 1. Success (4 MiB).
        let s1 = alloc
            .try_alloc(4 << 20, ALLOCATION_GRANULARITY)
            .expect("4 MiB slab");
        // 2. Small fallback (< 1 MiB).
        assert!(alloc.try_alloc(256 << 10, ALLOCATION_GRANULARITY).is_none());
        // 3. Headroom fallback.
        host.set_budget(Some(MemoryBudgetUsage {
            device_local_usage: 15 << 30,
            device_local_budget: 16 << 30,
        }));
        assert!(alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).is_none());
        host.set_budget(None);
        // 4. Budget fallback (request 5 MiB while 4 MiB / 8 MiB is live).
        assert!(alloc.try_alloc(5 << 20, ALLOCATION_GRANULARITY).is_none());
        // 5. VA ceiling fallback.
        host.base_va
            .store(GUEST_VA_LIMIT_40BIT - (1 << 20), Ordering::Relaxed);
        assert!(alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).is_none());
        host.base_va.store(0x3000_0000, Ordering::Relaxed);
        // 6. Driver failure (create_buffer error).
        host.fail_create_buffer.store(true, Ordering::Release);
        assert!(alloc.try_alloc(2 << 20, ALLOCATION_GRANULARITY).is_none());
        host.fail_create_buffer.store(false, Ordering::Release);
        // 7. Driver failure (align_up_usize overflow).
        assert!(
            alloc
                .try_alloc(usize::MAX, ALLOCATION_GRANULARITY)
                .is_none()
        );

        let s = alloc.stats();
        assert_eq!(s.attempts, 7);
        assert_eq!(s.allocs, 1);
        assert_eq!(s.bytes_allocated, 4 << 20);
        assert_eq!(s.live_bytes, 4 << 20);
        assert_eq!(s.peak_bytes, 4 << 20);
        assert_eq!(s.fallbacks_small, 1);
        assert_eq!(s.fallbacks_headroom, 1);
        assert_eq!(s.fallbacks_budget, 1);
        assert_eq!(s.fallbacks_va_ceiling, 1);
        assert_eq!(s.fallbacks_driver, 2);
        assert_eq!(
            s.attempts,
            s.allocs
                + s.fallbacks_small
                + s.fallbacks_headroom
                + s.fallbacks_budget
                + s.fallbacks_va_ceiling
                + s.fallbacks_driver
        );

        let line = alloc.format_stats();
        assert!(line.contains("attempts=7"), "missing attempts: {line}");
        assert!(line.contains("live_mib=4"), "missing live_mib: {line}");

        alloc.retire(s1);
        let after = alloc.stats();
        assert_eq!(after.retires, 1);
        assert_eq!(after.destroyed, 1);
        assert_eq!(after.live_bytes, 0);
        assert_eq!(after.peak_bytes, 4 << 20);
    }
}
