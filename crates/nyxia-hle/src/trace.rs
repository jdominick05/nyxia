//! Clean-room bounded HLE call-trace ring buffer with optional stderr echo.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Maximum number of HLE call entries retained in the trace ring buffer.
pub const HLE_TRACE_CAPACITY: usize = 256;
/// Maximum number of high-frequency HLE calls traced when `stderr` tracing is enabled.
pub const HLE_CAPPED_TRACE_LIMIT: usize = 32;

static HLE_TRACE_STDERR: AtomicBool = AtomicBool::new(false);
static HLE_CAPPED_TRACE_COUNT: AtomicUsize = AtomicUsize::new(0);
static HLE_TRACE_START: OnceLock<Instant> = OnceLock::new();
static HLE_TRACE_RING: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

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

/// Return `true` if `stderr` tracing is enabled and the capped high-frequency
/// trace budget ([`HLE_CAPPED_TRACE_LIMIT`]) has not yet been exhausted.
#[must_use]
pub fn should_trace_capped_hle_call() -> bool {
    if !hle_trace_stderr_enabled() {
        return false;
    }
    let mut cur = HLE_CAPPED_TRACE_COUNT.load(Ordering::Relaxed);
    loop {
        if cur >= HLE_CAPPED_TRACE_LIMIT {
            return false;
        }
        match HLE_CAPPED_TRACE_COUNT.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

/// Record a formatted HLE call entry into the bounded ring buffer.
///
/// If `stderr` echoing is enabled via [`set_hle_trace_stderr`], also prints
/// `[nyxia-hle] <entry>` to `stderr`.
pub fn record_hle_call(entry: impl Into<String>) {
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

/// Clear all entries from the HLE call-trace ring buffer and reset the capped trace counter.
pub fn clear_hle_trace() {
    HLE_CAPPED_TRACE_COUNT.store(0, Ordering::Relaxed);
    let mut ring = HLE_TRACE_RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_hle_trace_stops_at_limit_and_resets_on_clear() {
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
}
