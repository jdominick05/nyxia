//! 3-tier `F3` performance HUD (`Minimal`, `Detailed`, `Developer`) for the pop-out game window.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use egui::{
    Align2, Area, Color32, CornerRadius, FontId, Margin, Mesh, Order, Pos2, Rect, Stroke, Vec2,
    epaint::{Vertex, WHITE_UV},
};
use gantry_host_api::device::MemoryBudgetUsage;
use nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot;
use nyxia_d3d12::{FssmEmitCounters, SessionHostResourceStats, ShaderCacheStats};
use serde::{Deserialize, Serialize};

use crate::theme::{self, ThemePalette};

/// Capacity of the rolling frametime ring buffer used for sparklines and 1% lows.
pub const FRAME_HISTORY_CAPACITY: usize = 180;

/// Fixed trailing time window used to derive HUD FPS from presented frame intervals.
pub const FPS_WINDOW_DURATION: Duration = Duration::from_secs(1);

/// Hard upper bound on samples kept inside the trailing 1-second FPS window at extreme rates.
const MAX_FPS_WINDOW_SAMPLES: usize = 4096;

/// Minimum interval between live `VK_EXT_memory_budget` queries from the HUD refresh path.
pub const VRAM_POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Label for the CPU + native presentation GPU timing row.
///
/// Scoped explicitly to the native presenter's GPU pass rather than total guest GPU time across
/// all compute/3D queues.
pub const CPU_PRESENT_GPU_LABEL: &str = "CPU / Present GPU";

/// Throttled cache for live VRAM budget/usage queries so the HUD avoids per-frame Vulkan calls.
#[derive(Debug, Clone, Default)]
pub struct VramSampleCache {
    last_polled_at: Option<Instant>,
    live_budget_usage: Option<MemoryBudgetUsage>,
    device_memory_budget: Option<u64>,
}

impl VramSampleCache {
    /// Refresh cached VRAM telemetry when uninitialized or after [`VRAM_POLL_INTERVAL`] has elapsed.
    pub fn refresh_if_due(
        &mut self,
        now: Instant,
        query_live: impl FnOnce() -> Option<MemoryBudgetUsage>,
        query_fallback_budget: impl FnOnce() -> Option<u64>,
    ) {
        let due = self
            .last_polled_at
            .is_none_or(|prev| now.saturating_duration_since(prev) >= VRAM_POLL_INTERVAL);
        if !due {
            return;
        }
        self.live_budget_usage = query_live();
        self.device_memory_budget = if self
            .live_budget_usage
            .is_some_and(|u| u.device_local_budget > 0)
        {
            None
        } else {
            query_fallback_budget()
        };
        self.last_polled_at = Some(now);
    }

    /// Most recently polled live `VK_EXT_memory_budget` sample, if available.
    #[must_use]
    pub const fn live_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        self.live_budget_usage
    }

    /// Most recently polled static `DeviceInfo::memory_budget` fallback in bytes, if non-zero.
    #[must_use]
    pub const fn device_memory_budget(&self) -> Option<u64> {
        self.device_memory_budget
    }
}

/// Selectable verbosity tier for the in-game `F3` performance overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PerfOverlayLevel {
    #[default]
    Off,
    Minimal,
    Detailed,
    Developer,
}

impl PerfOverlayLevel {
    /// All overlay tiers in `F3` cycle order.
    pub const ALL: [Self; 4] = [Self::Off, Self::Minimal, Self::Detailed, Self::Developer];

    /// Advance to the next overlay tier (`Off -> Minimal -> Detailed -> Developer -> Off`).
    #[must_use]
    pub const fn cycle(self) -> Self {
        match self {
            Self::Off => Self::Minimal,
            Self::Minimal => Self::Detailed,
            Self::Detailed => Self::Developer,
            Self::Developer => Self::Off,
        }
    }

    /// Short human-readable label for UI selectors.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Minimal => "Minimal",
            Self::Detailed => "Detailed",
            Self::Developer => "Developer",
        }
    }
}

/// Rolling ring buffer of frame times in milliseconds for FPS, 1% lows, and sparklines.
#[derive(Debug, Clone)]
pub struct FrameTimeHistory {
    samples_ms: VecDeque<f32>,
    capacity: usize,
    window_ns: VecDeque<u64>,
    window_sum_ns: u64,
    dropped_intervals: u64,
}

impl Default for FrameTimeHistory {
    fn default() -> Self {
        Self::new(FRAME_HISTORY_CAPACITY)
    }
}

impl FrameTimeHistory {
    /// Create a new bounded frametime ring buffer.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            samples_ms: VecDeque::with_capacity(cap),
            capacity: cap,
            window_ns: VecDeque::with_capacity(cap.min(MAX_FPS_WINDOW_SAMPLES)),
            window_sum_ns: 0,
            dropped_intervals: 0,
        }
    }

    /// Clear all recorded samples, FPS window state, and the drop counter.
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.samples_ms.clear();
        self.window_ns.clear();
        self.window_sum_ns = 0;
        self.dropped_intervals = 0;
    }

    fn push_validated(&mut self, clamped_ms: f32, interval_ns: u64) {
        if self.samples_ms.len() >= self.capacity {
            let _ = self.samples_ms.pop_front();
        }
        self.samples_ms.push_back(clamped_ms);

        // Keep the trailing fixed-time FPS window in integer nanoseconds to avoid drift.
        if self.window_ns.len() >= MAX_FPS_WINDOW_SAMPLES
            && let Some(evicted) = self.window_ns.pop_front()
        {
            self.window_sum_ns = self.window_sum_ns.saturating_sub(evicted);
        }
        self.window_ns.push_back(interval_ns);
        self.window_sum_ns = self.window_sum_ns.saturating_add(interval_ns);

        let window_cap_ns = FPS_WINDOW_DURATION.as_nanos() as u64;
        while self.window_ns.len() > 1 {
            let Some(&oldest) = self.window_ns.front() else {
                break;
            };
            if self.window_sum_ns.saturating_sub(oldest) < window_cap_ns {
                break;
            }
            self.window_ns.pop_front();
            self.window_sum_ns = self.window_sum_ns.saturating_sub(oldest);
        }
    }

    /// Record one frame delta in milliseconds, ignoring non-finite or non-positive values.
    #[allow(dead_code)]
    pub fn push_frame_ms(&mut self, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let clamped = ms.clamp(0.01, 5000.0);
        let interval_ns = (f64::from(clamped) * 1_000_000.0).round().max(1.0) as u64;
        self.push_validated(clamped, interval_ns);
    }

    /// Record one inter-present duration from [`nyxia_d3d12::FrameSink`].
    ///
    /// Zero intervals are ignored. A long gap is a real standstill and is recorded, up to five
    /// seconds: a pause made by the user never gets here, because the sink starts timing anew after
    /// it, and the sparkline cuts its scale off far below. Returns `true` when the interval was
    /// recorded.
    pub fn push_present_interval(&mut self, interval: Duration) -> bool {
        if interval.is_zero() {
            return false;
        }
        let ns = u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX);
        let ms = (ns as f64 / 1_000_000.0) as f32;
        if !ms.is_finite() || ms <= 0.0 {
            return false;
        }
        let clamped_ms = ms.clamp(0.01, 5000.0);
        let clamped_ns = ns.clamp(10_000, 5_000_000_000);
        self.push_validated(clamped_ms, clamped_ns);
        true
    }

    /// Drain all newly recorded present intervals from `frame_sink` starting at `cursor`.
    ///
    /// Every drained interval is pushed as its own point (never averaged across multiple presents
    /// in a single repaint), and ring overflows are accumulated in [`Self::dropped_intervals`].
    pub fn drain_from_frame_sink(
        &mut self,
        frame_sink: &nyxia_d3d12::FrameSink,
        cursor: &mut nyxia_d3d12::PresentIntervalCursor,
    ) -> nyxia_d3d12::PresentIntervalDrain {
        let drain = frame_sink.drain_present_intervals(cursor, |interval| {
            let _ = self.push_present_interval(interval);
        });
        self.dropped_intervals = self.dropped_intervals.saturating_add(drain.dropped);
        drain
    }

    /// Number of recorded samples currently in the ring buffer.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples_ms.len()
    }

    /// Return whether no samples have been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples_ms.is_empty()
    }

    /// Most recent frame time in milliseconds, or `0.0` when empty.
    #[must_use]
    pub fn latest_ms(&self) -> f32 {
        self.samples_ms.back().copied().unwrap_or(0.0)
    }

    /// Mean frame time in milliseconds over the rolling window, or `0.0` when empty.
    #[must_use]
    pub fn mean_ms(&self) -> f32 {
        if self.samples_ms.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples_ms.iter().copied().sum();
        sum / (self.samples_ms.len() as f32)
    }

    /// Average FPS derived from the rolling mean frame time across the sparkline buffer.
    #[allow(dead_code)]
    #[must_use]
    pub fn fps(&self) -> f32 {
        let mean = self.mean_ms();
        if mean > 0.0 { 1000.0 / mean } else { 0.0 }
    }

    /// FPS derived from presented frame intervals over the fixed trailing [`FPS_WINDOW_DURATION`]
    /// (1 second) window, or `0.0` when empty.
    #[must_use]
    pub fn windowed_fps(&self) -> f32 {
        if self.window_ns.is_empty() || self.window_sum_ns == 0 {
            return 0.0;
        }
        let secs = self.window_sum_ns as f64 / 1_000_000_000.0;
        if secs > 0.0 {
            (self.window_ns.len() as f64 / secs) as f32
        } else {
            0.0
        }
    }

    /// Cumulative number of present intervals dropped by ring overflow before the UI drained them.
    #[must_use]
    pub const fn dropped_intervals(&self) -> u64 {
        self.dropped_intervals
    }

    /// 1% low FPS computed from the slowest 1% (at least 1 sample) of recorded frame times.
    #[must_use]
    pub fn one_percent_low_fps(&self) -> f32 {
        if self.samples_ms.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f32> = self.samples_ms.iter().copied().collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let slow_count = (sorted.len() / 100).max(1);
        let slow_mean = sorted[..slow_count].iter().copied().sum::<f32>() / (slow_count as f32);
        if slow_mean > 0.0 {
            1000.0 / slow_mean
        } else {
            0.0
        }
    }

    /// Borrow samples in chronological order (oldest to newest) as a contiguous slice or copy.
    #[must_use]
    pub fn samples_vec(&self) -> Vec<f32> {
        self.samples_ms.iter().copied().collect()
    }
}

/// Best-effort cross-platform system and process RAM snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemMemorySnapshot {
    /// Process resident set size in bytes when queryable without extra dependencies.
    pub process_ram_bytes: Option<u64>,
    /// System physical RAM currently in use in bytes.
    pub system_ram_used_bytes: Option<u64>,
    /// Total system physical RAM in bytes.
    pub system_ram_total_bytes: Option<u64>,
}

/// `PROCESS_MEMORY_COUNTERS`.
#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[cfg(windows)]
fn windows_process_memory_counters() -> Option<ProcessMemoryCounters> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut pmc = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        ..ProcessMemoryCounters::default()
    };
    // SAFETY: `pmc.cb` is initialized to the exact size of `PROCESS_MEMORY_COUNTERS`.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) } != 0;
    ok.then_some(pmc)
}

#[cfg(windows)]
fn windows_memory_status() -> Option<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX>
{
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: `status.dwLength` is initialized to the exact struct size as required by Win32.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(status)
}

/// Process and system memory figures; unavailable values are `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemoryDetail {
    /// Private commit charge (Windows `PagefileUsage`; Linux anonymous RSS plus swap).
    pub private_bytes: Option<u64>,
    pub working_set_bytes: Option<u64>,
    /// Peak private commit charge (Windows only).
    pub peak_private_bytes: Option<u64>,
    pub peak_working_set_bytes: Option<u64>,
    pub system_available_bytes: Option<u64>,
    /// Commit the process can still charge before allocations fail.
    pub commit_available_bytes: Option<u64>,
}

/// Process figures that are too slow to read every frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessExtras {
    pub thread_count: Option<u64>,
    /// Bytes allocated from the Windows process heaps, which the Rust allocator uses.
    pub heap_allocated_bytes: Option<u64>,
    /// Bytes those heaps have committed, so free space the heaps hold is included.
    pub heap_committed_bytes: Option<u64>,
}

/// Query [`ProcessExtras`]. Walks a snapshot of every thread on the system.
///
/// `walk_heaps` also sums the process heaps, which walks each under its lock: with gigabytes in
/// them that takes hundreds of milliseconds and stalls every allocating thread, so ask for it
/// only when nothing is left to disturb.
#[must_use]
pub fn query_process_extras(walk_heaps: bool) -> ProcessExtras {
    #[cfg(windows)]
    {
        let heaps = walk_heaps.then(windows_heap_summary).flatten();
        ProcessExtras {
            thread_count: windows_thread_count(),
            heap_allocated_bytes: heaps.map(|(allocated, _)| allocated),
            heap_committed_bytes: heaps.map(|(_, committed)| committed),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = walk_heaps;
        ProcessExtras::default()
    }
}

#[cfg(windows)]
fn windows_thread_count() -> Option<u64> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;

    // SAFETY: takes a snapshot; the handle is checked and closed below.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: no preconditions.
    let process = unsafe { GetCurrentProcessId() };
    let mut entry = THREADENTRY32 {
        dwSize: std::mem::size_of::<THREADENTRY32>() as u32,
        ..THREADENTRY32::default()
    };
    let mut count = 0u64;
    // SAFETY: `snapshot` is live and `entry.dwSize` holds the structure size.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        count += u64::from(entry.th32OwnerProcessID == process);
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: `snapshot` is a live handle owned here.
    unsafe { CloseHandle(snapshot) };
    Some(count)
}

/// `(allocated, committed)` bytes over the process heaps.
#[cfg(windows)]
fn windows_heap_summary() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HEAP_SUMMARY, HeapSummary};

    let mut heaps = [std::ptr::null_mut(); 256];
    // SAFETY: the buffer holds `heaps.len()` handles.
    let found = unsafe { GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) } as usize;
    if found == 0 || found > heaps.len() {
        return None;
    }
    let (mut allocated, mut committed) = (0u64, 0u64);
    for &heap in &heaps[..found] {
        let mut summary = HEAP_SUMMARY {
            cb: std::mem::size_of::<HEAP_SUMMARY>() as u32,
            ..HEAP_SUMMARY::default()
        };
        // SAFETY: `heap` came from `GetProcessHeaps` and `summary.cb` holds the structure size.
        if unsafe { HeapSummary(heap, 0, &mut summary) } != 0 {
            allocated = allocated.saturating_add(summary.cbAllocated as u64);
            committed = committed.saturating_add(summary.cbCommitted as u64);
        }
    }
    Some((allocated, committed))
}

/// Query [`ProcessMemoryDetail`].
#[must_use]
pub fn query_process_memory_detail() -> ProcessMemoryDetail {
    #[cfg(windows)]
    {
        let pmc = windows_process_memory_counters();
        let status = windows_memory_status();
        ProcessMemoryDetail {
            private_bytes: pmc.as_ref().map(|p| p.pagefile_usage as u64),
            working_set_bytes: pmc.as_ref().map(|p| p.working_set_size as u64),
            peak_private_bytes: pmc.as_ref().map(|p| p.peak_pagefile_usage as u64),
            peak_working_set_bytes: pmc.as_ref().map(|p| p.peak_working_set_size as u64),
            system_available_bytes: status.as_ref().map(|s| s.ullAvailPhys),
            commit_available_bytes: status.as_ref().map(|s| s.ullAvailPageFile),
        }
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok();
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
        let field = |text: &Option<String>, key: &str| {
            text.as_deref()?
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .and_then(parse_proc_kib_to_bytes)
        };
        ProcessMemoryDetail {
            private_bytes: status.as_deref().and_then(parse_proc_status_commit_bytes),
            working_set_bytes: field(&status, "VmRSS:"),
            peak_private_bytes: None,
            peak_working_set_bytes: field(&status, "VmHWM:"),
            system_available_bytes: field(&meminfo, "MemAvailable:"),
            commit_available_bytes: field(&meminfo, "CommitLimit:")
                .zip(field(&meminfo, "Committed_AS:"))
                .map(|(limit, used)| limit.saturating_sub(used)),
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        ProcessMemoryDetail::default()
    }
}

/// Query host system and process RAM usage without adding new crates.
#[must_use]
pub fn query_memory_snapshot() -> SystemMemorySnapshot {
    #[cfg(windows)]
    {
        let (used, total) = match windows_memory_status() {
            Some(status) if status.ullTotalPhys > 0 => (
                Some(status.ullTotalPhys.saturating_sub(status.ullAvailPhys)),
                Some(status.ullTotalPhys),
            ),
            _ => (None, None),
        };
        SystemMemorySnapshot {
            process_ram_bytes: windows_process_memory_counters()
                .map(|pmc| pmc.working_set_size as u64),
            system_ram_used_bytes: used,
            system_ram_total_bytes: total,
        }
    }
    #[cfg(target_os = "linux")]
    {
        let mut total = None;
        let mut avail = None;
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total = parse_proc_kib_to_bytes(rest);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail = parse_proc_kib_to_bytes(rest);
                }
            }
        }
        let used = match (total, avail) {
            (Some(t), Some(a)) => Some(t.saturating_sub(a)),
            _ => None,
        };
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the kernel page size.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_bytes = if page_size > 0 {
            page_size as u64
        } else {
            4096
        };
        let rss = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| parse_proc_statm_rss_bytes(&s, page_bytes));
        SystemMemorySnapshot {
            process_ram_bytes: rss,
            system_ram_used_bytes: used,
            system_ram_total_bytes: total,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        SystemMemorySnapshot::default()
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_kib_to_bytes(rest: &str) -> Option<u64> {
    rest.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()
        .and_then(|kib| kib.checked_mul(1024))
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_statm_rss_bytes(statm: &str, page_size: u64) -> Option<u64> {
    statm
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .and_then(|pages| pages.checked_mul(page_size))
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_status_commit_bytes(status: &str) -> Option<u64> {
    let mut rss_anon = None;
    let mut vm_swap = None;
    let mut vm_rss = None;
    let mut vm_data = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("RssAnon:") {
            rss_anon = parse_proc_kib_to_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("VmSwap:") {
            vm_swap = parse_proc_kib_to_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            vm_rss = parse_proc_kib_to_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("VmData:") {
            vm_data = parse_proc_kib_to_bytes(rest);
        }
    }
    let swap = vm_swap.unwrap_or(0);
    if let Some(anon) = rss_anon {
        Some(anon.saturating_add(swap))
    } else if let Some(rss) = vm_rss {
        Some(rss.saturating_add(swap))
    } else {
        vm_data
    }
}

/// Best-effort query of the current process's host commit charge in bytes.
///
/// - Windows: `PROCESS_MEMORY_COUNTERS::PagefileUsage` via `K32GetProcessMemoryInfo`.
/// - Linux: `RssAnon + VmSwap` (falling back to `VmRSS + VmSwap` or `VmData`) from `/proc/self/status`.
/// - Other platforms: returns `None`.
#[must_use]
pub fn query_host_commit_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        windows_process_memory_counters().map(|pmc| pmc.pagefile_usage as u64)
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| parse_proc_status_commit_bytes(&s))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Complete telemetry snapshot consumed by [`render_perf_hud`].
#[derive(Debug, Clone)]
pub struct PerfHudSnapshot {
    pub fps: f32,
    pub frame_time_ms: f32,
    pub one_percent_low_fps: f32,
    pub cpu_frame_ms: Option<f32>,
    /// Cumulative present intervals overwritten in the sink ring before the HUD drained them.
    pub dropped_frame_intervals: u64,
    /// Native presentation pass GPU duration in milliseconds (not total guest compute/3D time).
    pub gpu_frame_ms: Option<f32>,
    /// Optional host GPU utilization percentage (retained for telemetry snapshot compatibility).
    #[allow(dead_code)]
    pub gpu_util_pct: Option<f32>,
    /// Live device-local VRAM usage and budget from `VK_EXT_memory_budget`, when supported.
    pub dedicated_vram: Option<MemoryBudgetUsage>,
    /// Static device-local memory budget fallback from `DeviceInfo::memory_budget`, in bytes.
    pub device_memory_budget: Option<u64>,
    pub system_mem: SystemMemorySnapshot,
    pub milestones: GpuExecutionMilestonesSnapshot,
    pub resources: Option<SessionHostResourceStats>,
    pub shader_cache: Option<ShaderCacheStats>,
    pub fssm_fallbacks: FssmEmitCounters,
    pub validation_errors: usize,
    /// Live unhandled guest worker-thread fault count from `KernelContext::worker_fault_count`.
    pub guest_faults: Option<u64>,
    pub present_mode_label: &'static str,
    pub nyxia_sha: &'static str,
    pub gantry_sha: &'static str,
}

/// Compute total host-tracked resource bytes across live buffers, textures, and heaps.
#[must_use]
pub fn host_tracked_memory_bytes(stats: &SessionHostResourceStats) -> u64 {
    stats
        .live_buffer_bytes
        .saturating_add(stats.live_texture_estimated_bytes)
        .saturating_add(stats.live_heap_bytes)
}

/// Format an optional frame duration in milliseconds, returning `"N/A"` when missing or non-finite.
#[must_use]
pub fn format_frame_ms_opt(ms: Option<f32>) -> String {
    match ms {
        Some(v) if v.is_finite() && v >= 0.0 => format!("{v:.2} ms"),
        _ => "N/A".to_string(),
    }
}

/// Format the `Dedicated VRAM` HUD line and report `(text, has_value, over_budget)`.
///
/// Prefers live `VK_EXT_memory_budget` (`used / budget`) when `device_local_budget > 0`, falling
/// back to host-tracked resource bytes against `DeviceInfo::memory_budget` (`~used / budget`),
/// and finally `"N/A"` when neither budget source is available.
#[must_use]
pub fn format_dedicated_vram(
    live: Option<MemoryBudgetUsage>,
    device_memory_budget: Option<u64>,
    resources: Option<SessionHostResourceStats>,
) -> (String, bool, bool) {
    if let Some(vram) = live
        && vram.device_local_budget > 0
    {
        let over_budget = vram.device_local_usage > vram.device_local_budget;
        return (
            format!(
                "{} / {}",
                format_bytes_short(vram.device_local_usage),
                format_bytes_short(vram.device_local_budget)
            ),
            true,
            over_budget,
        );
    }
    if let (Some(budget), Some(res)) = (device_memory_budget.filter(|&b| b > 0), resources) {
        let tracked = host_tracked_memory_bytes(&res);
        let over_budget = tracked > budget;
        return (
            format!(
                "~{} / {}",
                format_bytes_short(tracked),
                format_bytes_short(budget)
            ),
            true,
            over_budget,
        );
    }
    ("N/A".to_string(), false, false)
}

/// Format the `ValErr / Faults` Developer HUD value and report whether any error or fault occurred.
#[must_use]
pub fn format_val_err_and_faults(
    validation_errors: usize,
    guest_faults: Option<u64>,
) -> (String, bool) {
    let faults_txt = guest_faults.map_or_else(|| "N/A".to_string(), |n| n.to_string());
    let has_issue = validation_errors > 0 || guest_faults.is_some_and(|n| n > 0);
    (format!("{validation_errors} / {faults_txt}"), has_issue)
}

/// Format bytes cleanly as GiB/MiB/KiB with one decimal place.
#[must_use]
pub fn format_bytes_short(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Compute delta between two [`FssmEmitCounters`] snapshots.
#[must_use]
pub fn fssm_counters_delta(
    current: FssmEmitCounters,
    baseline: FssmEmitCounters,
) -> FssmEmitCounters {
    FssmEmitCounters {
        strict_ok: current.strict_ok.saturating_sub(baseline.strict_ok),
        approx_fallback_ok: current
            .approx_fallback_ok
            .saturating_sub(baseline.approx_fallback_ok),
        bvh_software_ok: current
            .bvh_software_ok
            .saturating_sub(baseline.bvh_software_ok),
        approx_and_bvh_software_ok: current
            .approx_and_bvh_software_ok
            .saturating_sub(baseline.approx_and_bvh_software_ok),
        bvh_stub_fallback_ok: current
            .bvh_stub_fallback_ok
            .saturating_sub(baseline.bvh_stub_fallback_ok),
        approx_and_bvh_stub_ok: current
            .approx_and_bvh_stub_ok
            .saturating_sub(baseline.approx_and_bvh_stub_ok),
    }
}

/// Semantic value tone for one formatted F3 HUD key/value row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PerfHudValueTone {
    Normal,
    Muted,
    Warn,
}

/// One formatted key/value row shared by both the egui F3 HUD and the GPU-composited rasterizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PerfHudRow {
    pub key: &'static str,
    pub value: String,
    pub tone: PerfHudValueTone,
}

/// Pure formatted text content for one F3 HUD frame, shared by egui and software rasterization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PerfHudFormattedContent {
    pub level: PerfOverlayLevel,
    pub header_fps: String,
    pub header_ms: String,
    pub one_percent_low: Option<PerfHudRow>,
    pub detailed_rows: Vec<PerfHudRow>,
    pub developer_rows: Vec<PerfHudRow>,
}

/// Build the exact text rows displayed for `level` and `snap`, reusing every pure `format_*`
/// helper so the egui fallback and native GPU overlay never diverge.
#[must_use]
pub(crate) fn format_perf_hud_content(
    level: PerfOverlayLevel,
    snap: &PerfHudSnapshot,
) -> PerfHudFormattedContent {
    let header_fps = format!("{:5.1} FPS", snap.fps);
    let header_ms = format!("{:5.2} ms", snap.frame_time_ms);

    if matches!(level, PerfOverlayLevel::Off | PerfOverlayLevel::Minimal) {
        return PerfHudFormattedContent {
            level,
            header_fps,
            header_ms,
            one_percent_low: None,
            detailed_rows: Vec::new(),
            developer_rows: Vec::new(),
        };
    }

    let one_percent_low = Some(PerfHudRow {
        key: "1% low",
        value: format!("{:.1} FPS", snap.one_percent_low_fps),
        tone: PerfHudValueTone::Normal,
    });

    let cpu_txt = format_frame_ms_opt(snap.cpu_frame_ms);
    let gpu_txt = format_frame_ms_opt(snap.gpu_frame_ms);
    let cpu_gpu_tone = if cpu_txt == "N/A" && gpu_txt == "N/A" {
        PerfHudValueTone::Muted
    } else {
        PerfHudValueTone::Normal
    };
    let (host_mem_txt, host_mem_tone) = match snap.resources {
        Some(r) => (
            format_bytes_short(host_tracked_memory_bytes(&r)),
            PerfHudValueTone::Normal,
        ),
        None => ("N/A".to_string(), PerfHudValueTone::Muted),
    };
    let (vram_txt, vram_available, vram_over_budget) = format_dedicated_vram(
        snap.dedicated_vram,
        snap.device_memory_budget,
        snap.resources,
    );
    let vram_tone = if vram_over_budget {
        PerfHudValueTone::Warn
    } else if vram_available {
        PerfHudValueTone::Normal
    } else {
        PerfHudValueTone::Muted
    };
    let (proc_ram_txt, proc_ram_tone) = match snap.system_mem.process_ram_bytes {
        Some(bytes) => (format_bytes_short(bytes), PerfHudValueTone::Normal),
        None => ("N/A".to_string(), PerfHudValueTone::Muted),
    };
    let (sys_ram_txt, sys_ram_tone) = match (
        snap.system_mem.system_ram_used_bytes,
        snap.system_mem.system_ram_total_bytes,
    ) {
        (Some(used), Some(total)) => (
            format!(
                "{} / {}",
                format_bytes_short(used),
                format_bytes_short(total)
            ),
            PerfHudValueTone::Normal,
        ),
        _ => ("N/A".to_string(), PerfHudValueTone::Muted),
    };

    let detailed_rows = vec![
        PerfHudRow {
            key: CPU_PRESENT_GPU_LABEL,
            value: format!("{cpu_txt} / {gpu_txt}"),
            tone: cpu_gpu_tone,
        },
        PerfHudRow {
            key: "Host Memory",
            value: host_mem_txt,
            tone: host_mem_tone,
        },
        PerfHudRow {
            key: "Dedicated VRAM",
            value: vram_txt,
            tone: vram_tone,
        },
        PerfHudRow {
            key: "RAM (proc)",
            value: proc_ram_txt,
            tone: proc_ram_tone,
        },
        PerfHudRow {
            key: "RAM (sys)",
            value: sys_ram_txt,
            tone: sys_ram_tone,
        },
    ];

    let mut developer_rows = Vec::new();
    if level == PerfOverlayLevel::Developer {
        let m = &snap.milestones;
        developer_rows.push(PerfHudRow {
            key: "Draws / Dispatches",
            value: format!("{} / {}", m.draw_calls, m.compute_dispatches),
            tone: PerfHudValueTone::Normal,
        });

        let (live_gfx, live_comp) = snap.resources.map_or((0, 0), |r| {
            (r.graphics_pipelines.live, r.compute_pipelines.live)
        });
        developer_rows.push(PerfHudRow {
            key: "Pipelines (live)",
            value: format!("{live_gfx} gfx · {live_comp} comp"),
            tone: PerfHudValueTone::Normal,
        });

        let (cache_txt, cache_tone) = match snap.shader_cache {
            Some(c) => {
                let mut s = format!("{} hit / {} miss", c.hits, c.misses);
                if c.negative_hits > 0 || c.budget_hits > 0 {
                    s.push_str(&format!(
                        " ({} neg, {} bgt)",
                        c.negative_hits, c.budget_hits
                    ));
                }
                (s, PerfHudValueTone::Normal)
            }
            None => ("N/A".to_string(), PerfHudValueTone::Muted),
        };
        developer_rows.push(PerfHudRow {
            key: "Shader cache",
            value: cache_txt,
            tone: cache_tone,
        });

        if let Some(r) = snap.resources {
            developer_rows.push(PerfHudRow {
                key: "Buf / Tex / Views",
                value: format!(
                    "{} / {} / {}",
                    r.buffers.live, r.textures.live, r.texture_views.live
                ),
                tone: PerfHudValueTone::Normal,
            });
            developer_rows.push(PerfHudRow {
                key: "DescHeaps / Heaps",
                value: format!("{} / {}", r.descriptor_heaps.live, r.heaps.live),
                tone: PerfHudValueTone::Normal,
            });
        }

        let rejected = m
            .draw_calls_rejected
            .saturating_add(m.compute_dispatches_rejected);
        let cmd_errs = m
            .cmdlist_close_errors
            .saturating_add(m.cmdlist_reset_errors);
        developer_rows.push(PerfHudRow {
            key: "Rejected / CmdErr",
            value: format!("{rejected} / {cmd_errs}"),
            tone: if rejected > 0 || cmd_errs > 0 {
                PerfHudValueTone::Warn
            } else {
                PerfHudValueTone::Normal
            },
        });

        let (val_fault_txt, val_fault_warn) =
            format_val_err_and_faults(snap.validation_errors, snap.guest_faults);
        developer_rows.push(PerfHudRow {
            key: "ValErr / Faults",
            value: val_fault_txt,
            tone: if val_fault_warn {
                PerfHudValueTone::Warn
            } else {
                PerfHudValueTone::Normal
            },
        });

        let f = snap.fssm_fallbacks;
        let approx_total = f
            .approx_fallback_ok
            .saturating_add(f.approx_and_bvh_software_ok)
            .saturating_add(f.approx_and_bvh_stub_ok);
        let bvh_stub_total = f
            .bvh_stub_fallback_ok
            .saturating_add(f.approx_and_bvh_stub_ok);
        let bvh_sw_total = f
            .bvh_software_ok
            .saturating_add(f.approx_and_bvh_software_ok);
        developer_rows.push(PerfHudRow {
            key: "Fallbacks",
            value: format!("approx: {approx_total} · bvh_stub: {bvh_stub_total}"),
            tone: if approx_total > 0 || bvh_stub_total > 0 {
                PerfHudValueTone::Warn
            } else {
                PerfHudValueTone::Normal
            },
        });
        if bvh_sw_total > 0 {
            developer_rows.push(PerfHudRow {
                key: "Software BVH",
                value: format!("{bvh_sw_total} ({} strict)", f.bvh_software_ok),
                tone: PerfHudValueTone::Normal,
            });
        }

        if snap.dropped_frame_intervals > 0 {
            developer_rows.push(PerfHudRow {
                key: "Dropped samples",
                value: snap.dropped_frame_intervals.to_string(),
                tone: PerfHudValueTone::Warn,
            });
        }

        developer_rows.push(PerfHudRow {
            key: "Presentation",
            value: snap.present_mode_label.to_string(),
            tone: PerfHudValueTone::Normal,
        });

        developer_rows.push(PerfHudRow {
            key: "Build",
            value: format!("nyxia {} · gantry {}", snap.nyxia_sha, snap.gantry_sha),
            tone: PerfHudValueTone::Muted,
        });
    }

    PerfHudFormattedContent {
        level,
        header_fps,
        header_ms,
        one_percent_low,
        detailed_rows,
        developer_rows,
    }
}

/// Render the non-interactive corner performance overlay for the active viewport.
pub fn render_perf_hud(
    ctx: &egui::Context,
    session_id: u64,
    level: PerfOverlayLevel,
    palette: &ThemePalette,
    history: &FrameTimeHistory,
    snap: &PerfHudSnapshot,
) {
    if level == PerfOverlayLevel::Off {
        return;
    }

    Area::new(egui::Id::unique(("nyxia_perf_hud", session_id)))
        .order(Order::Foreground)
        .interactable(false)
        .anchor(Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .show(ctx, |ui| {
            render_perf_hud_card(ui, level, palette, history, snap);
        });
}

/// Render the F3 performance HUD card body inside the current `ui` layout.
pub(crate) fn render_perf_hud_card(
    ui: &mut egui::Ui,
    level: PerfOverlayLevel,
    palette: &ThemePalette,
    history: &FrameTimeHistory,
    snap: &PerfHudSnapshot,
) {
    if level == PerfOverlayLevel::Off {
        return;
    }

    let dark = palette.for_dark_overlay();
    let content = format_perf_hud_content(level, snap);
    let bg = Color32::from_rgba_unmultiplied(12, 14, 18, 226);
    let border = Color32::from_rgba_unmultiplied(255, 255, 255, 24);
    let hairline = Color32::from_rgba_unmultiplied(255, 255, 255, 18);
    let label_color = Color32::from_rgb(142, 152, 168);
    let value_color = dark.text_primary;
    let muted_color = dark.text_muted;
    let accent = dark.accent_bright;
    let warn = dark.badge_warn_fg;
    let tone_color = |tone: PerfHudValueTone| match tone {
        PerfHudValueTone::Normal => value_color,
        PerfHudValueTone::Muted => muted_color,
        PerfHudValueTone::Warn => warn,
    };

    if level == PerfOverlayLevel::Minimal {
        egui::Frame::NONE
            .fill(bg)
            .stroke(Stroke::new(1.0, border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(10, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                    let center = dot_rect.center();
                    ui.painter()
                        .circle_filled(center, 5.0, accent.gamma_multiply(0.24));
                    ui.painter().circle_filled(center, 3.0, accent);
                    ui.label(
                        egui::RichText::new(format!("{:.1}", snap.fps))
                            .font(FontId::monospace(12.5))
                            .strong()
                            .color(value_color),
                    );
                    ui.label(
                        egui::RichText::new("FPS")
                            .font(FontId::monospace(10.0))
                            .strong()
                            .color(accent),
                    );
                    ui.label(theme::text_mono_caption("·").color(muted_color));
                    ui.label(theme::text_mono_value(content.header_ms.trim()).color(label_color));
                });
            });
        return;
    }

    let card_width = match level {
        PerfOverlayLevel::Detailed => 266.0,
        PerfOverlayLevel::Developer => 324.0,
        PerfOverlayLevel::Off | PerfOverlayLevel::Minimal => 0.0,
    };

    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(card_width);
            ui.spacing_mut().item_spacing.y = 4.0;

            // Crisp header: large FPS + accent "FPS" on left, frame time + 1% low on right.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.label(
                    egui::RichText::new(format!("{:.1}", snap.fps))
                        .font(FontId::monospace(17.5))
                        .strong()
                        .color(value_color),
                );
                ui.vertical(|ui| {
                    ui.add_space(5.0);
                    ui.label(
                        egui::RichText::new("FPS")
                            .font(FontId::monospace(10.5))
                            .strong()
                            .color(accent),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        theme::text_mono_caption(format!("1%L {:.1}", snap.one_percent_low_fps))
                            .color(label_color),
                    );
                    ui.label(theme::text_mono_caption("|").color(hairline.gamma_multiply(2.0)));
                    ui.label(
                        theme::text_mono_value(content.header_ms.trim())
                            .strong()
                            .color(value_color),
                    );
                });
            });

            ui.add_space(2.0);
            draw_frametime_sparkline(ui, history, accent, warn, label_color);
            ui.add_space(3.0);

            // Subtle hairline divider between sparkline and tabular rows.
            let (div_rect, _) =
                ui.allocate_exact_size(Vec2::new(card_width, 1.0), egui::Sense::hover());
            ui.painter().line_segment(
                [
                    Pos2::new(div_rect.left(), div_rect.center().y),
                    Pos2::new(div_rect.right(), div_rect.center().y),
                ],
                Stroke::new(1.0, hairline),
            );
            ui.add_space(2.0);

            for row in &content.detailed_rows {
                hud_kv(ui, row.key, &row.value, label_color, tone_color(row.tone));
            }

            if level == PerfOverlayLevel::Detailed {
                return;
            }

            // Developer tier
            ui.add_space(3.0);
            let (dev_div, _) =
                ui.allocate_exact_size(Vec2::new(card_width, 1.0), egui::Sense::hover());
            ui.painter().line_segment(
                [
                    Pos2::new(dev_div.left(), dev_div.center().y),
                    Pos2::new(dev_div.right(), dev_div.center().y),
                ],
                Stroke::new(1.0, hairline),
            );
            ui.add_space(2.0);
            ui.label(theme::text_badge("DEVELOPER").strong().color(muted_color));
            for row in &content.developer_rows {
                hud_kv(ui, row.key, &row.value, label_color, tone_color(row.tone));
            }
        });
}

fn hud_kv(ui: &mut egui::Ui, key: &str, value: &str, key_color: Color32, val_color: Color32) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(key)
                .font(FontId::proportional(10.5))
                .color(key_color),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .font(FontId::monospace(10.5))
                    .color(val_color),
            );
        });
    });
}

fn draw_frametime_sparkline(
    ui: &mut egui::Ui,
    history: &FrameTimeHistory,
    accent: Color32,
    warn: Color32,
    muted: Color32,
) {
    let size = Vec2::new(ui.available_width().max(180.0), 46.0);
    let (rect, _resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(
        rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(8, 10, 14, 195),
    );

    let label_gutter = 28.0;
    let plot_rect = Rect::from_min_max(
        Pos2::new(rect.left() + 2.0, rect.top() + 4.0),
        Pos2::new(
            (rect.right() - label_gutter).max(rect.left() + 40.0),
            rect.bottom() - 3.0,
        ),
    );

    let samples = history.samples_vec();
    let max_ms = samples
        .iter()
        .copied()
        .fold(38.0_f32, f32::max)
        .clamp(38.0, 120.0);

    // 16.67 ms (60 FPS) and 33.33 ms (30 FPS) guide lines with right-aligned micro-labels.
    for (target_ms, tag, tag_color) in [
        (33.33_f32, "33.3", muted),
        (16.67_f32, "16.7", accent.gamma_multiply(0.85)),
    ] {
        let t = (target_ms / max_ms).clamp(0.0, 1.0);
        let y = plot_rect.bottom() - t * plot_rect.height();
        painter.line_segment(
            [
                Pos2::new(plot_rect.left(), y),
                Pos2::new(plot_rect.right(), y),
            ],
            Stroke::new(0.75, Color32::from_rgba_unmultiplied(128, 140, 158, 56)),
        );
        painter.text(
            Pos2::new(rect.right() - 4.0, y),
            Align2::RIGHT_CENTER,
            tag,
            FontId::monospace(8.5),
            tag_color,
        );
    }

    if samples.len() >= 2 {
        let step_x = plot_rect.width() / ((samples.len() - 1) as f32);
        let points: Vec<Pos2> = samples
            .iter()
            .enumerate()
            .map(|(i, &ms)| {
                let norm = (ms / max_ms).clamp(0.0, 1.0);
                Pos2::new(
                    plot_rect.left() + (i as f32) * step_x,
                    plot_rect.bottom() - norm * plot_rect.height(),
                )
            })
            .collect();
        let stroke_color = if history.latest_ms() > 33.33 {
            warn
        } else {
            accent
        };

        // Translucent vertical gradient area fill underneath the sparkline polyline.
        let top_fill = stroke_color.gamma_multiply(0.20);
        let bot_fill = Color32::TRANSPARENT;
        let mut mesh = Mesh::default();
        let bottom_y = rect.bottom() - 1.0;
        for &p in &points {
            mesh.vertices.push(Vertex {
                pos: p,
                uv: WHITE_UV,
                color: top_fill,
            });
            mesh.vertices.push(Vertex {
                pos: Pos2::new(p.x, bottom_y),
                uv: WHITE_UV,
                color: bot_fill,
            });
        }
        for i in 0..(points.len() - 1) {
            let v0 = (i * 2) as u32;
            let v1 = v0 + 1;
            let v2 = v0 + 2;
            let v3 = v0 + 3;
            mesh.indices.extend_from_slice(&[v0, v2, v1, v2, v3, v1]);
        }
        painter.add(egui::Shape::mesh(mesh));
        painter.add(egui::Shape::line(points, Stroke::new(1.5, stroke_color)));
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
        egui::StrokeKind::Inside,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_overlay_level_cycles_through_all_tiers() {
        assert_eq!(PerfOverlayLevel::Off.cycle(), PerfOverlayLevel::Minimal);
        assert_eq!(
            PerfOverlayLevel::Minimal.cycle(),
            PerfOverlayLevel::Detailed
        );
        assert_eq!(
            PerfOverlayLevel::Detailed.cycle(),
            PerfOverlayLevel::Developer
        );
        assert_eq!(PerfOverlayLevel::Developer.cycle(), PerfOverlayLevel::Off);
    }

    #[test]
    fn frame_time_history_tracks_fps_and_one_percent_lows() {
        let mut hist = FrameTimeHistory::new(120);
        assert!(hist.is_empty());
        assert_eq!(hist.fps(), 0.0);
        assert_eq!(hist.one_percent_low_fps(), 0.0);

        // Ignore invalid samples
        hist.push_frame_ms(f32::NAN);
        hist.push_frame_ms(-5.0);
        hist.push_frame_ms(0.0);
        assert!(hist.is_empty());

        // 99 frames at 10ms (100 FPS), 1 frame spike at 50ms (20 FPS)
        for _ in 0..99 {
            hist.push_frame_ms(10.0);
        }
        hist.push_frame_ms(50.0);
        assert_eq!(hist.len(), 100);
        assert!((hist.one_percent_low_fps() - 20.0).abs() < 0.01);
        assert!((hist.mean_ms() - 10.4).abs() < 0.01);
        assert!((hist.fps() - (1000.0 / 10.4)).abs() < 0.1);
    }

    #[test]
    fn frame_time_history_evicts_oldest_samples_when_full() {
        let mut hist = FrameTimeHistory::new(3);
        hist.push_frame_ms(10.0);
        hist.push_frame_ms(20.0);
        hist.push_frame_ms(30.0);
        hist.push_frame_ms(40.0);
        assert_eq!(hist.len(), 3);
        assert_eq!(hist.samples_vec(), vec![20.0, 30.0, 40.0]);
        assert_eq!(hist.latest_ms(), 40.0);
    }

    #[test]
    fn format_bytes_short_and_proc_parsers_work() {
        assert_eq!(format_bytes_short(512), "512 B");
        assert_eq!(format_bytes_short(2048), "2 KiB");
        assert_eq!(format_bytes_short(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes_short(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(parse_proc_kib_to_bytes("16384 kB"), Some(16_777_216));
        assert_eq!(parse_proc_statm_rss_bytes("100 25 10", 4096), Some(102_400));
        assert_eq!(
            parse_proc_statm_rss_bytes("100 25 10", 16_384),
            Some(409_600)
        );
    }

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn query_memory_snapshot_reports_live_process_and_system_ram() {
        let snap = query_memory_snapshot();
        assert!(snap.process_ram_bytes.unwrap_or(0) > 0);
        assert!(snap.system_ram_total_bytes.unwrap_or(0) > 0);
    }

    #[test]
    fn fssm_counters_delta_saturates() {
        let base = FssmEmitCounters {
            strict_ok: 10,
            approx_fallback_ok: 5,
            bvh_software_ok: 4,
            approx_and_bvh_software_ok: 2,
            bvh_stub_fallback_ok: 3,
            approx_and_bvh_stub_ok: 1,
        };
        let cur = FssmEmitCounters {
            strict_ok: 14,
            approx_fallback_ok: 4, // lower than base -> saturate to 0
            bvh_software_ok: 9,
            approx_and_bvh_software_ok: 1, // lower than base -> saturate to 0
            bvh_stub_fallback_ok: 5,
            approx_and_bvh_stub_ok: 3,
        };
        let d = fssm_counters_delta(cur, base);
        assert_eq!(d.strict_ok, 4);
        assert_eq!(d.approx_fallback_ok, 0);
        assert_eq!(d.bvh_software_ok, 5);
        assert_eq!(d.approx_and_bvh_software_ok, 0);
        assert_eq!(d.bvh_stub_fallback_ok, 2);
        assert_eq!(d.approx_and_bvh_stub_ok, 2);
    }

    fn is_hud_glyph_safe(s: &str) -> bool {
        s.chars().all(|c| c.is_ascii() || matches!(c, '·' | '—'))
    }

    #[test]
    fn format_dedicated_vram_prefers_live_budget_and_falls_back_cleanly() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let res = SessionHostResourceStats {
            live_buffer_bytes: 128 * MIB,
            live_texture_estimated_bytes: 256 * MIB,
            live_heap_bytes: 128 * MIB,
            ..SessionHostResourceStats::default()
        };

        // Live VK_EXT_memory_budget within budget
        let (txt, avail, over) = format_dedicated_vram(
            Some(MemoryBudgetUsage {
                device_local_usage: 2 * GIB,
                device_local_budget: 8 * GIB,
            }),
            Some(4 * GIB),
            Some(res),
        );
        assert_eq!(txt, "2.00 GiB / 8.00 GiB");
        assert!(avail);
        assert!(!over);
        assert!(is_hud_glyph_safe(&txt));

        // Live VRAM over budget sets warning flag
        let (txt, avail, over) = format_dedicated_vram(
            Some(MemoryBudgetUsage {
                device_local_usage: 9 * GIB,
                device_local_budget: 8 * GIB,
            }),
            None,
            None,
        );
        assert_eq!(txt, "9.00 GiB / 8.00 GiB");
        assert!(avail);
        assert!(over);

        // Live budget == 0 falls back cleanly to host-tracked / DeviceInfo.memory_budget
        let (txt, avail, over) = format_dedicated_vram(
            Some(MemoryBudgetUsage {
                device_local_usage: 64 * MIB,
                device_local_budget: 0,
            }),
            Some(4 * GIB),
            Some(res),
        );
        assert_eq!(txt, "~512.0 MiB / 4.00 GiB");
        assert!(avail);
        assert!(!over);
        assert!(is_hud_glyph_safe(&txt));

        // Live unavailable falls back to host-tracked / DeviceInfo.memory_budget
        let (txt, avail, over) = format_dedicated_vram(None, Some(4 * GIB), Some(res));
        assert_eq!(txt, "~512.0 MiB / 4.00 GiB");
        assert!(avail);
        assert!(!over);

        // Fallback budget == 0, missing resources, or all-None stay N/A
        assert_eq!(
            format_dedicated_vram(None, Some(0), Some(res)),
            ("N/A".to_string(), false, false)
        );
        assert_eq!(
            format_dedicated_vram(
                Some(MemoryBudgetUsage {
                    device_local_usage: 128 * MIB,
                    device_local_budget: 0,
                }),
                Some(0),
                Some(res),
            ),
            ("N/A".to_string(), false, false)
        );
        assert_eq!(
            format_dedicated_vram(None, Some(4 * GIB), None),
            ("N/A".to_string(), false, false)
        );
        assert_eq!(
            format_dedicated_vram(None, None, None),
            ("N/A".to_string(), false, false)
        );
    }

    #[test]
    fn format_frame_ms_opt_formats_valid_values_and_falls_back_to_na() {
        assert_eq!(format_frame_ms_opt(Some(0.42)), "0.42 ms");
        assert_eq!(format_frame_ms_opt(Some(0.0)), "0.00 ms");
        assert_eq!(format_frame_ms_opt(Some(16.666)), "16.67 ms");
        assert_eq!(format_frame_ms_opt(None), "N/A");
        assert_eq!(format_frame_ms_opt(Some(f32::NAN)), "N/A");
        assert_eq!(format_frame_ms_opt(Some(f32::INFINITY)), "N/A");
        assert_eq!(format_frame_ms_opt(Some(-0.5)), "N/A");
        assert!(CPU_PRESENT_GPU_LABEL.contains("Present GPU"));
        assert!(is_hud_glyph_safe(CPU_PRESENT_GPU_LABEL));
    }

    #[test]
    fn format_val_err_and_faults_displays_counts_and_na_fallback() {
        assert_eq!(
            format_val_err_and_faults(0, Some(0)),
            ("0 / 0".to_string(), false)
        );
        assert_eq!(
            format_val_err_and_faults(0, Some(3)),
            ("0 / 3".to_string(), true)
        );
        assert_eq!(
            format_val_err_and_faults(2, Some(0)),
            ("2 / 0".to_string(), true)
        );
        assert_eq!(
            format_val_err_and_faults(0, None),
            ("0 / N/A".to_string(), false)
        );
        assert_eq!(
            format_val_err_and_faults(1, None),
            ("1 / N/A".to_string(), true)
        );
        assert!(is_hud_glyph_safe(&format_val_err_and_faults(1, Some(2)).0));
    }

    #[test]
    fn vram_sample_cache_throttles_polls_and_only_queries_fallback_when_needed() {
        let mut cache = VramSampleCache::default();
        let t0 = Instant::now();
        let mut live_calls = 0usize;
        let mut fallback_calls = 0usize;

        let live_sample = MemoryBudgetUsage {
            device_local_usage: 512 * 1024 * 1024,
            device_local_budget: 8 * 1024 * 1024 * 1024,
        };
        cache.refresh_if_due(
            t0,
            || {
                live_calls += 1;
                Some(live_sample)
            },
            || {
                fallback_calls += 1;
                Some(4 * 1024 * 1024 * 1024)
            },
        );
        assert_eq!(live_calls, 1);
        assert_eq!(fallback_calls, 0);
        assert_eq!(cache.live_budget_usage(), Some(live_sample));
        assert_eq!(cache.device_memory_budget(), None);

        // Within VRAM_POLL_INTERVAL -> no re-query.
        cache.refresh_if_due(
            t0 + Duration::from_millis(250),
            || {
                live_calls += 1;
                None
            },
            || {
                fallback_calls += 1;
                Some(4 * 1024 * 1024 * 1024)
            },
        );
        assert_eq!(live_calls, 1);
        assert_eq!(fallback_calls, 0);
        assert_eq!(cache.live_budget_usage(), Some(live_sample));

        // At VRAM_POLL_INTERVAL with live returning None -> queries fallback budget.
        cache.refresh_if_due(
            t0 + VRAM_POLL_INTERVAL,
            || {
                live_calls += 1;
                None
            },
            || {
                fallback_calls += 1;
                Some(4 * 1024 * 1024 * 1024)
            },
        );
        assert_eq!(live_calls, 2);
        assert_eq!(fallback_calls, 1);
        assert_eq!(cache.live_budget_usage(), None);
        assert_eq!(cache.device_memory_budget(), Some(4 * 1024 * 1024 * 1024));
    }

    #[test]
    fn render_perf_hud_renders_all_tiers_with_live_and_na_snapshots() {
        let ctx = egui::Context::default();
        let palette = crate::theme::ThemeId::EmeraldDark.palette();
        let mut hist = FrameTimeHistory::new(16);
        hist.push_frame_ms(16.6);
        hist.push_frame_ms(16.7);

        let live_snap = PerfHudSnapshot {
            fps: 60.0,
            frame_time_ms: 16.67,
            one_percent_low_fps: 55.0,
            cpu_frame_ms: Some(16.65),
            dropped_frame_intervals: 0,
            gpu_frame_ms: Some(0.45),
            gpu_util_pct: None,
            dedicated_vram: Some(MemoryBudgetUsage {
                device_local_usage: 1024 * 1024 * 1024,
                device_local_budget: 8 * 1024 * 1024 * 1024,
            }),
            device_memory_budget: None,
            system_mem: SystemMemorySnapshot::default(),
            milestones: GpuExecutionMilestonesSnapshot::default(),
            resources: Some(SessionHostResourceStats::default()),
            shader_cache: Some(ShaderCacheStats::default()),
            fssm_fallbacks: FssmEmitCounters::default(),
            validation_errors: 0,
            guest_faults: Some(2),
            present_mode_label: "Native Vulkan",
            nyxia_sha: "abc1234",
            gantry_sha: "def5678",
        };
        let na_snap = PerfHudSnapshot {
            gpu_frame_ms: None,
            dedicated_vram: None,
            device_memory_budget: None,
            resources: None,
            shader_cache: None,
            guest_faults: None,
            ..live_snap.clone()
        };

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };

        for snap in [&live_snap, &na_snap] {
            for level in PerfOverlayLevel::ALL {
                let mut output = ctx.run_pass(raw_input.clone(), |c| {
                    render_perf_hud(c, 1, level, &palette, &hist, snap);
                });
                output.textures_delta.clear();
                if level == PerfOverlayLevel::Off {
                    assert!(output.shapes.is_empty());
                } else {
                    assert!(!output.shapes.is_empty());
                }
            }
        }
    }

    #[test]
    fn parse_proc_status_commit_bytes_prefers_anon_plus_swap_and_falls_back() {
        let with_anon = "\
Name:\tnyxia
VmRSS:\t2048 kB
RssAnon:\t1024 kB
VmSwap:\t256 kB
VmData:\t4096 kB
";
        assert_eq!(
            parse_proc_status_commit_bytes(with_anon),
            Some((1024 + 256) * 1024)
        );

        let rss_only = "VmRSS:\t512 kB\nVmSwap:\t128 kB\n";
        assert_eq!(
            parse_proc_status_commit_bytes(rss_only),
            Some((512 + 128) * 1024)
        );

        let data_only = "VmData:\t300 kB\n";
        assert_eq!(parse_proc_status_commit_bytes(data_only), Some(300 * 1024));

        assert_eq!(parse_proc_status_commit_bytes("Name:\tnyxia\n"), None);

        // Live OS query returns Some(> 0) on supported platforms (Windows/Linux).
        #[cfg(any(windows, target_os = "linux"))]
        assert!(query_host_commit_bytes().is_some_and(|b| b > 0));
    }

    #[test]
    fn format_perf_hud_content_emits_host_memory_and_mutes_na_values() {
        let base_snap = PerfHudSnapshot {
            fps: 60.0,
            frame_time_ms: 16.67,
            one_percent_low_fps: 56.4,
            cpu_frame_ms: Some(16.60),
            dropped_frame_intervals: 0,
            gpu_frame_ms: Some(0.42),
            gpu_util_pct: None,
            dedicated_vram: Some(MemoryBudgetUsage {
                device_local_usage: 2 * 1024 * 1024 * 1024,
                device_local_budget: 8 * 1024 * 1024 * 1024,
            }),
            device_memory_budget: None,
            system_mem: SystemMemorySnapshot {
                process_ram_bytes: Some(512 * 1024 * 1024),
                system_ram_used_bytes: Some(12 * 1024 * 1024 * 1024),
                system_ram_total_bytes: Some(32 * 1024 * 1024 * 1024),
            },
            milestones: GpuExecutionMilestonesSnapshot::default(),
            resources: Some(SessionHostResourceStats {
                live_buffer_bytes: 512 * 1024 * 1024,
                ..SessionHostResourceStats::default()
            }),
            shader_cache: Some(ShaderCacheStats::default()),
            fssm_fallbacks: FssmEmitCounters::default(),
            validation_errors: 0,
            guest_faults: Some(0),
            present_mode_label: "Native Vulkan",
            nyxia_sha: "abc1234",
            gantry_sha: "def5678",
        };

        let live = format_perf_hud_content(PerfOverlayLevel::Developer, &base_snap);
        assert!(
            live.detailed_rows
                .iter()
                .all(|r| r.key != "GPU Util / Host Mem")
        );
        let host_mem_row = live
            .detailed_rows
            .iter()
            .find(|r| r.key == "Host Memory")
            .expect("Host Memory row");
        assert_eq!(host_mem_row.value, "512.0 MiB");
        assert_eq!(host_mem_row.tone, PerfHudValueTone::Normal);
        for row in live.detailed_rows.iter().chain(&live.developer_rows) {
            assert!(is_hud_glyph_safe(row.key), "unsafe key: {}", row.key);
            assert!(is_hud_glyph_safe(&row.value), "unsafe val: {}", row.value);
        }

        let na_snap = PerfHudSnapshot {
            cpu_frame_ms: None,
            gpu_frame_ms: None,
            dedicated_vram: None,
            device_memory_budget: None,
            system_mem: SystemMemorySnapshot::default(),
            resources: None,
            shader_cache: None,
            ..base_snap
        };
        let na = format_perf_hud_content(PerfOverlayLevel::Developer, &na_snap);
        for key in ["Host Memory", "RAM (proc)", "RAM (sys)"] {
            let row = na
                .detailed_rows
                .iter()
                .find(|r| r.key == key)
                .unwrap_or_else(|| panic!("missing {key}"));
            assert_eq!(row.value, "N/A");
            assert_eq!(row.tone, PerfHudValueTone::Muted, "{key} must be muted");
        }
        let cache_row = na
            .developer_rows
            .iter()
            .find(|r| r.key == "Shader cache")
            .expect("Shader cache row");
        assert_eq!(cache_row.value, "N/A");
        assert_eq!(cache_row.tone, PerfHudValueTone::Muted);
        assert!(
            live.developer_rows
                .iter()
                .all(|r| r.key != "Dropped samples")
        );

        let dropped_snap = PerfHudSnapshot {
            dropped_frame_intervals: 42,
            ..na_snap
        };
        let dropped = format_perf_hud_content(PerfOverlayLevel::Developer, &dropped_snap);
        let dropped_row = dropped
            .developer_rows
            .iter()
            .find(|r| r.key == "Dropped samples")
            .expect("Dropped samples row");
        assert_eq!(dropped_row.value, "42");
        assert_eq!(dropped_row.tone, PerfHudValueTone::Warn);
        assert!(is_hud_glyph_safe(dropped_row.key));
        assert!(is_hud_glyph_safe(&dropped_row.value));
    }

    #[test]
    fn frame_time_history_windowed_fps_uses_fixed_one_second_window() {
        let mut hist = FrameTimeHistory::default();
        assert_eq!(hist.windowed_fps(), 0.0);

        // Two seconds at 30 FPS (33.333 ms).
        for _ in 0..60 {
            assert!(hist.push_present_interval(Duration::from_micros(33_333)));
        }
        assert!((hist.windowed_fps() - 30.0).abs() < 0.05);

        // Step up to 120 FPS (8.333 ms) for slightly over 1 second: the 1-second window converges
        // completely to 120 FPS even while the 180-sample sparkline still retains older 30 FPS
        // frames.
        for _ in 0..121 {
            assert!(hist.push_present_interval(Duration::from_nanos(8_333_333)));
        }
        assert!((hist.windowed_fps() - 120.0).abs() < 0.1);
        assert!(hist.fps() < 90.0);

        // Step back down to 30 FPS for slightly over 1 second: converges back to 30 FPS.
        for _ in 0..31 {
            assert!(hist.push_present_interval(Duration::from_micros(33_333)));
        }
        assert!((hist.windowed_fps() - 30.0).abs() < 0.05);
    }
}
