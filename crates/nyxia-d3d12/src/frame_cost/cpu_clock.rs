//! Per-thread CPU cycle counter, so a scope's time on the CPU can be told apart from time it was
//! blocked. Zero on hosts without one; all of a frame's off-scope time then reads as unexplained.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[cfg(test)]
thread_local! {
    static CYCLE_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn cycle_calls() -> u64 {
    CYCLE_CALLS.get()
}

pub(super) fn thread_cycles() -> u64 {
    #[cfg(test)]
    CYCLE_CALLS.set(CYCLE_CALLS.get() + 1);
    raw_thread_cycles()
}

#[cfg(windows)]
fn raw_thread_cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0u64;
    // SAFETY: the current-thread pseudo handle is always valid and `cycles` is a live `u64`.
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    if ok == 0 { 0 } else { cycles }
}

#[cfg(not(windows))]
fn raw_thread_cycles() -> u64 {
    0
}

/// Cycles per millisecond, measured once by spinning for a few milliseconds.
pub(super) fn cycles_per_ms() -> f64 {
    static RATE: OnceLock<f64> = OnceLock::new();
    *RATE.get_or_init(|| {
        let mut best = 0.0f64;
        for _ in 0..3 {
            let start = Instant::now();
            let c0 = raw_thread_cycles();
            while start.elapsed() < Duration::from_millis(2) {
                std::hint::spin_loop();
            }
            let cycles = raw_thread_cycles().saturating_sub(c0) as f64;
            // Preemption only lowers the measured rate, so the highest sample is the best one.
            best = best.max(cycles / (start.elapsed().as_secs_f64() * 1000.0));
        }
        best
    })
}
