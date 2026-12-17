//! Clean-room bounded HLE call-trace ring buffer with optional stderr echo.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Maximum number of HLE call entries retained in the trace ring buffer.
pub const HLE_TRACE_CAPACITY: usize = 256;

static HLE_TRACE_STDERR: AtomicBool = AtomicBool::new(false);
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

/// Clear all entries from the HLE call-trace ring buffer.
pub fn clear_hle_trace() {
    let mut ring = HLE_TRACE_RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.clear();
}
