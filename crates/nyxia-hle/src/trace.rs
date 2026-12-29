//! Clean-room bounded HLE call-trace ring buffer with optional stderr echo.

use std::collections::VecDeque;
#[cfg(windows)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Maximum number of HLE call entries retained in the trace ring buffer.
pub const HLE_TRACE_CAPACITY: usize = 256;
/// Maximum number of high-frequency HLE calls traced when `stderr` tracing is enabled.
pub const HLE_CAPPED_TRACE_LIMIT: usize = 32;
/// Maximum number of slow-wait diagnostics traced per [`clear_hle_trace`] epoch.
pub const HLE_SLOW_WAIT_TRACE_LIMIT: usize = 32;
/// Maximum number of `ResumeThread` diagnostics traced per [`clear_hle_trace`] epoch.
pub const HLE_THREAD_RESUME_TRACE_LIMIT: usize = 32;
/// Maximum number of process-exit diagnostics traced per [`clear_hle_trace`] epoch.
pub const HLE_PROCESS_EXIT_TRACE_LIMIT: usize = 16;
/// Maximum number of exception diagnostics traced per [`clear_hle_trace`] epoch.
pub const HLE_EXCEPTION_TRACE_LIMIT: usize = 16;
/// Maximum number of GameCore `XMem` call traces recorded per [`clear_hle_trace`] epoch.
pub const HLE_XMEM_TRACE_LIMIT: usize = 32;
/// Maximum number of non-BCPack `IDStorageQueueX` request failures traced per [`clear_hle_trace`] epoch.
pub const HLE_DSTORAGE_FAILURE_TRACE_LIMIT: usize = 64;
/// Maximum number of `IDStorageQueueX` BCPack `E_NOTIMPL` failures traced per [`clear_hle_trace`] epoch.
pub const HLE_DSTORAGE_BCPACK_TRACE_LIMIT: usize = 16;
/// Maximum number of `XApuGetResultCount` / `XApuDequeueResult` polls traced per [`clear_hle_trace`] epoch.
pub const HLE_XAPU_POLL_TRACE_LIMIT: usize = 16;
/// Maximum number of failing `IDStorageStatusArray::GetHResult` calls traced per [`clear_hle_trace`] epoch.
pub const HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT: usize = 32;
/// Maximum number of GDK provider `E_NOTIMPL` stub calls traced per [`clear_hle_trace`] epoch.
pub const HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT: usize = 32;
/// Maximum number of `xg_xs` texture-computer calls traced per [`clear_hle_trace`] epoch.
pub const HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT: usize = 16;
/// Maximum number of `apply_xbox_page_mappings` rejection diagnostics traced per [`clear_hle_trace`] epoch.
pub const HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT: usize = 16;

/// Independent capped-trace category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HleTraceCategory {
    /// Existing high-frequency capped trace (`TlsSetValue`, etc.).
    HighFrequency,
    /// Slow, timed-out, or failed synchronization waits.
    SlowWait,
    /// `ResumeThread` diagnostics.
    ThreadResume,
    /// `ExitProcess` / `TerminateProcess` diagnostics.
    ProcessExit,
    /// `RaiseException` / `RaiseFailFastException` diagnostics.
    Exception,
    /// GameCore `XMem` physical/virtual memory calls.
    Xmem,
    /// Non-BCPack `IDStorageQueueX` per-request failure diagnostics.
    DStorageFailure,
    /// `IDStorageQueueX` BCPack `E_NOTIMPL` per-request failure diagnostics.
    DStorageBcpackFailure,
    /// `XApuGetResultCount` / `XApuDequeueResult` silent-sink polling diagnostics.
    XApuPoll,
    /// Failing (`hr < 0`) `IDStorageStatusArray::GetHResult` diagnostics.
    DStorageStatusError,
    /// GDK `QueryApiImpl` provider `E_NOTIMPL` stub diagnostics.
    GdkProviderUnimpl,
    /// `xg_xs` `XGCreateTextureComputer` and subresource copy diagnostics.
    XgTextureComputer,
    /// `apply_xbox_page_mappings` rejection diagnostics.
    XboxPageMappings,
}

const HLE_TRACE_CATEGORY_COUNT: usize = 13;

static HLE_TRACE_STDERR: AtomicBool = AtomicBool::new(false);
static HLE_CAPPED_TRACE_COUNTS: [AtomicUsize; HLE_TRACE_CATEGORY_COUNT] =
    [const { AtomicUsize::new(0) }; HLE_TRACE_CATEGORY_COUNT];
static HLE_TRACE_START: OnceLock<Instant> = OnceLock::new();
static HLE_TRACE_RING: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

#[cfg(windows)]
static DIAG_CLOCK_START_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(not(windows))]
static DIAG_CLOCK_START: OnceLock<Instant> = OnceLock::new();

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetTickCount64() -> u64;
}

/// Eagerly initialize the shared process-wide monotonic diagnostic clock baseline used to emit
/// correlated `t_ms=<u64>` timestamps across `[nyxia-veh]`, `[nyxia-xmem]`, and
/// `[nyxia-kernel] worker_fault_recovery`.
///
/// Lock-free and allocation-free on Windows (`GetTickCount64` + `AtomicU64`), so it is safe to
/// invoke from any context including VEH setup and `KernelContext` creation. Calling it multiple
/// times preserves the earliest baseline so timestamps remain strictly monotonic across emitters.
pub fn init_diag_clock() {
    #[cfg(windows)]
    {
        // SAFETY: `GetTickCount64` is lock-free, allocation-free, and always safe on Windows.
        let now = unsafe { GetTickCount64() }.max(1);
        let _ = DIAG_CLOCK_START_MS.compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire);
    }
    #[cfg(not(windows))]
    {
        let _ = DIAG_CLOCK_START.get_or_init(Instant::now);
    }
}

/// Return monotonic elapsed milliseconds since [`init_diag_clock`] (lazily initializing the shared
/// baseline if not yet initialized).
///
/// Lock-free and allocation-free on Windows (`GetTickCount64` + `AtomicU64`), making it 100% safe
/// to call directly inside Windows vectored exception handlers (`[nyxia-veh]`).
#[inline]
#[must_use]
pub fn diag_elapsed_ms() -> u64 {
    #[cfg(windows)]
    {
        // SAFETY: `GetTickCount64` is lock-free, allocation-free, and always safe on Windows.
        let now = unsafe { GetTickCount64() }.max(1);
        let start =
            match DIAG_CLOCK_START_MS.compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => now,
                Err(existing) => existing,
            };
        now.saturating_sub(start)
    }
    #[cfg(not(windows))]
    {
        let start = DIAG_CLOCK_START.get_or_init(Instant::now);
        u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
pub(crate) fn lock_trace_for_test() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const fn trace_category_limit(category: HleTraceCategory) -> usize {
    match category {
        HleTraceCategory::HighFrequency => HLE_CAPPED_TRACE_LIMIT,
        HleTraceCategory::SlowWait => HLE_SLOW_WAIT_TRACE_LIMIT,
        HleTraceCategory::ThreadResume => HLE_THREAD_RESUME_TRACE_LIMIT,
        HleTraceCategory::ProcessExit => HLE_PROCESS_EXIT_TRACE_LIMIT,
        HleTraceCategory::Exception => HLE_EXCEPTION_TRACE_LIMIT,
        HleTraceCategory::Xmem => HLE_XMEM_TRACE_LIMIT,
        HleTraceCategory::DStorageFailure => HLE_DSTORAGE_FAILURE_TRACE_LIMIT,
        HleTraceCategory::DStorageBcpackFailure => HLE_DSTORAGE_BCPACK_TRACE_LIMIT,
        HleTraceCategory::XApuPoll => HLE_XAPU_POLL_TRACE_LIMIT,
        HleTraceCategory::DStorageStatusError => HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT,
        HleTraceCategory::GdkProviderUnimpl => HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT,
        HleTraceCategory::XgTextureComputer => HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT,
        HleTraceCategory::XboxPageMappings => HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT,
    }
}

fn trace_elapsed_us() -> u128 {
    HLE_TRACE_START
        .get_or_init(Instant::now)
        .elapsed()
        .as_micros()
}

/// Enable or disable echoing recorded HLE calls to `stderr` (`[nyxia-hle] <entry>`).
pub fn set_hle_trace_stderr(enabled: bool) {
    HLE_TRACE_STDERR.store(enabled, Ordering::Relaxed);
}

/// Return whether HLE call-trace `stderr` echoing is currently enabled.
#[must_use]
pub fn hle_trace_stderr_enabled() -> bool {
    HLE_TRACE_STDERR.load(Ordering::Relaxed)
}

/// Return `true` if `stderr` tracing is enabled and the capped trace budget for `category`
/// has not yet been exhausted.
///
/// When `stderr` tracing is disabled this returns `false` immediately without consuming
/// any category budget.
#[must_use]
pub fn should_trace_capped(category: HleTraceCategory) -> bool {
    if !hle_trace_stderr_enabled() {
        return false;
    }
    let limit = trace_category_limit(category);
    let counter = &HLE_CAPPED_TRACE_COUNTS[category as usize];
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur >= limit {
            return false;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

/// Return `true` if `stderr` tracing is enabled and the capped high-frequency
/// trace budget ([`HLE_CAPPED_TRACE_LIMIT`]) has not yet been exhausted.
#[must_use]
pub fn should_trace_capped_hle_call() -> bool {
    should_trace_capped(HleTraceCategory::HighFrequency)
}

/// Record a formatted HLE call entry into the bounded ring buffer.
///
/// If `stderr` echoing is enabled via [`set_hle_trace_stderr`], also prints
/// `[nyxia-hle] <entry>` to `stderr`.
pub fn record_hle_call(entry: impl Into<String>) {
    crate::tls_bridge::debug_check_host_tls("record_hle_call");
    let entry = entry.into();
    if HLE_TRACE_STDERR.load(Ordering::Relaxed) {
        eprintln!("[nyxia-hle] {entry}");
    }
    let formatted = format!(
        "[+{}us {:?}] {entry}",
        trace_elapsed_us(),
        std::thread::current().id()
    );
    let mut ring = HLE_TRACE_RING.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= HLE_TRACE_CAPACITY {
        ring.pop_front();
    }
    ring.push_back(formatted);
}

/// Return up to `limit` most recent HLE call entries in oldest-to-newest order.
#[must_use]
pub fn recent_hle_calls(limit: usize) -> Vec<String> {
    if limit == 0 {
        return Vec::new();
    }
    let ring = HLE_TRACE_RING.lock().unwrap_or_else(|e| e.into_inner());
    let skip = ring.len().saturating_sub(limit);
    ring.iter().skip(skip).cloned().collect()
}

/// Clear all entries from the HLE call-trace ring buffer and reset every capped trace counter.
pub fn clear_hle_trace() {
    for counter in &HLE_CAPPED_TRACE_COUNTS {
        counter.store(0, Ordering::Relaxed);
    }
    let mut ring = HLE_TRACE_RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_hle_trace_stops_at_limit_and_resets_on_clear() {
        let _lock = lock_trace_for_test();
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();

        set_hle_trace_stderr(false);
        assert!(!should_trace_capped_hle_call());

        set_hle_trace_stderr(true);
        for i in 0..HLE_CAPPED_TRACE_LIMIT {
            assert!(
                should_trace_capped_hle_call(),
                "expected capped trace budget available at call {i}"
            );
        }
        assert!(
            !should_trace_capped_hle_call(),
            "expected capped trace budget exhausted after {HLE_CAPPED_TRACE_LIMIT} calls"
        );

        clear_hle_trace();
        assert!(
            should_trace_capped_hle_call(),
            "expected clear_hle_trace() to reset capped trace counter"
        );

        clear_hle_trace();
        set_hle_trace_stderr(prev);
    }

    #[test]
    fn per_category_caps_are_gated_independent_and_reset() {
        let _lock = lock_trace_for_test();
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();

        let cases = [
            (HleTraceCategory::HighFrequency, HLE_CAPPED_TRACE_LIMIT),
            (HleTraceCategory::SlowWait, HLE_SLOW_WAIT_TRACE_LIMIT),
            (
                HleTraceCategory::ThreadResume,
                HLE_THREAD_RESUME_TRACE_LIMIT,
            ),
            (HleTraceCategory::ProcessExit, HLE_PROCESS_EXIT_TRACE_LIMIT),
            (HleTraceCategory::Exception, HLE_EXCEPTION_TRACE_LIMIT),
            (HleTraceCategory::Xmem, HLE_XMEM_TRACE_LIMIT),
            (
                HleTraceCategory::DStorageFailure,
                HLE_DSTORAGE_FAILURE_TRACE_LIMIT,
            ),
            (
                HleTraceCategory::DStorageBcpackFailure,
                HLE_DSTORAGE_BCPACK_TRACE_LIMIT,
            ),
            (HleTraceCategory::XApuPoll, HLE_XAPU_POLL_TRACE_LIMIT),
            (
                HleTraceCategory::DStorageStatusError,
                HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT,
            ),
            (
                HleTraceCategory::GdkProviderUnimpl,
                HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT,
            ),
            (
                HleTraceCategory::XgTextureComputer,
                HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT,
            ),
            (
                HleTraceCategory::XboxPageMappings,
                HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT,
            ),
        ];
        assert_eq!(cases.len(), HLE_TRACE_CATEGORY_COUNT);

        // Disabled tracing never grants a slot and never consumes budget.
        set_hle_trace_stderr(false);
        for &(category, _) in &cases {
            assert!(!should_trace_capped(category));
        }

        // Enabling must still expose the full per-category budget.
        set_hle_trace_stderr(true);
        for &(category, limit) in &cases {
            for i in 0..limit {
                assert!(
                    should_trace_capped(category),
                    "expected {category:?} budget available at call {i}"
                );
            }
            assert!(
                !should_trace_capped(category),
                "expected {category:?} budget exhausted after {limit} calls"
            );
        }

        // Exhausting one category is independent of every other category.
        clear_hle_trace();
        for _ in 0..HLE_SLOW_WAIT_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::SlowWait));
        }
        assert!(!should_trace_capped(HleTraceCategory::SlowWait));
        assert!(should_trace_capped(HleTraceCategory::ThreadResume));
        assert!(should_trace_capped(HleTraceCategory::HighFrequency));
        assert!(should_trace_capped(HleTraceCategory::ProcessExit));
        assert!(should_trace_capped(HleTraceCategory::Exception));
        assert!(should_trace_capped(HleTraceCategory::Xmem));
        assert!(should_trace_capped(HleTraceCategory::DStorageFailure));
        assert!(should_trace_capped(HleTraceCategory::DStorageBcpackFailure));
        assert!(should_trace_capped(HleTraceCategory::XApuPoll));
        assert!(should_trace_capped(HleTraceCategory::DStorageStatusError));
        assert!(should_trace_capped(HleTraceCategory::GdkProviderUnimpl));
        assert!(should_trace_capped(HleTraceCategory::XgTextureComputer));
        assert!(should_trace_capped(HleTraceCategory::XboxPageMappings));

        // Exhausting XboxPageMappings must not starve other categories.
        clear_hle_trace();
        for _ in 0..HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::XboxPageMappings));
        }
        assert!(!should_trace_capped(HleTraceCategory::XboxPageMappings));
        assert!(should_trace_capped(HleTraceCategory::HighFrequency));
        assert!(should_trace_capped(HleTraceCategory::Xmem));
        assert!(should_trace_capped(HleTraceCategory::XgTextureComputer));
        assert!(should_trace_capped(HleTraceCategory::GdkProviderUnimpl));

        // Exhausting XgTextureComputer must not starve other categories.
        clear_hle_trace();
        for _ in 0..HLE_XG_TEXTURE_COMPUTER_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::XgTextureComputer));
        }
        assert!(!should_trace_capped(HleTraceCategory::XgTextureComputer));
        assert!(should_trace_capped(HleTraceCategory::HighFrequency));
        assert!(should_trace_capped(HleTraceCategory::Xmem));
        assert!(should_trace_capped(HleTraceCategory::GdkProviderUnimpl));

        // Exhausting XApuPoll must not starve DStorageStatusError or GdkProviderUnimpl.
        clear_hle_trace();
        for _ in 0..HLE_XAPU_POLL_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::XApuPoll));
        }
        assert!(!should_trace_capped(HleTraceCategory::XApuPoll));
        assert!(should_trace_capped(HleTraceCategory::DStorageStatusError));
        assert!(should_trace_capped(HleTraceCategory::GdkProviderUnimpl));
        assert!(should_trace_capped(HleTraceCategory::XgTextureComputer));
        assert!(should_trace_capped(HleTraceCategory::HighFrequency));

        // Exhausting DStorageStatusError must not starve GdkProviderUnimpl or DStorageFailure.
        clear_hle_trace();
        for _ in 0..HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::DStorageStatusError));
        }
        assert!(!should_trace_capped(HleTraceCategory::DStorageStatusError));
        assert!(should_trace_capped(HleTraceCategory::GdkProviderUnimpl));
        assert!(should_trace_capped(HleTraceCategory::DStorageFailure));

        // Exhausting GdkProviderUnimpl must not starve XApuPoll or DStorageStatusError.
        clear_hle_trace();
        for _ in 0..HLE_GDK_PROVIDER_UNIMPL_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::GdkProviderUnimpl));
        }
        assert!(!should_trace_capped(HleTraceCategory::GdkProviderUnimpl));
        assert!(should_trace_capped(HleTraceCategory::XApuPoll));
        assert!(should_trace_capped(HleTraceCategory::DStorageStatusError));

        // Exhausting BCPack failures must not starve general DirectStorage failure traces.
        clear_hle_trace();
        for _ in 0..HLE_DSTORAGE_BCPACK_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::DStorageBcpackFailure));
        }
        assert!(!should_trace_capped(
            HleTraceCategory::DStorageBcpackFailure
        ));
        assert!(should_trace_capped(HleTraceCategory::DStorageFailure));

        // Exhausting high-frequency does not affect the others.
        clear_hle_trace();
        for _ in 0..HLE_CAPPED_TRACE_LIMIT {
            assert!(should_trace_capped(HleTraceCategory::HighFrequency));
        }
        assert!(!should_trace_capped(HleTraceCategory::HighFrequency));
        assert!(should_trace_capped(HleTraceCategory::Xmem));
        assert!(should_trace_capped(HleTraceCategory::SlowWait));

        // clear_hle_trace resets every category's counter.
        clear_hle_trace();
        for &(category, _) in &cases {
            assert!(
                should_trace_capped(category),
                "expected clear_hle_trace() to reset {category:?}"
            );
        }

        clear_hle_trace();
        set_hle_trace_stderr(prev);
    }

    #[test]
    fn shared_diag_clock_is_monotonic_and_idempotent() {
        init_diag_clock();
        let t0 = diag_elapsed_ms();
        init_diag_clock();
        let t1 = diag_elapsed_ms();
        assert!(t1 >= t0, "diag_elapsed_ms must be monotonic ({t1} < {t0})");
    }
}
