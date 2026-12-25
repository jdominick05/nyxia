use std::sync::Mutex;
use std::time::Duration;

use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

use crate::clock::HostClock;

/// Windows `QueryPerformanceCounter` / `QueryPerformanceFrequency` [`HostClock`] backend.
#[derive(Debug, Clone, Copy)]
pub struct WindowsClock {
    frequency_hz: u64,
}

impl WindowsClock {
    /// Construct a [`WindowsClock`] caching `QueryPerformanceFrequency`.
    #[must_use]
    pub fn new() -> Self {
        let mut freq = 0i64;
        // SAFETY: `QueryPerformanceFrequency` always succeeds on Windows Vista+.
        unsafe { QueryPerformanceFrequency(&mut freq) };
        Self {
            frequency_hz: (freq.max(1)) as u64,
        }
    }
}

impl Default for WindowsClock {
    fn default() -> Self {
        Self::new()
    }
}

impl HostClock for WindowsClock {
    fn now_ticks(&self) -> u64 {
        let mut count = 0i64;
        // SAFETY: `QueryPerformanceCounter` always succeeds on Windows Vista+.
        unsafe { QueryPerformanceCounter(&mut count) };
        count.max(0) as u64
    }

    fn frequency_hz(&self) -> u64 {
        self.frequency_hz
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(u_period: u32) -> u32;
    fn timeEndPeriod(u_period: u32) -> u32;
}

static HIGH_RES_TIMER_REFCOUNT: Mutex<usize> = Mutex::new(0);

pub(super) fn acquire_high_res_timer_with(
    count: &Mutex<usize>,
    on_enter: impl FnOnce() -> bool,
) -> bool {
    let mut guard = count.lock().unwrap_or_else(|e| e.into_inner());
    if *guard == 0 {
        if !on_enter() {
            return false;
        }
        *guard = 1;
        true
    } else {
        *guard = guard.saturating_add(1);
        true
    }
}

pub(super) fn release_high_res_timer_with(count: &Mutex<usize>, on_exit: impl FnOnce()) {
    let mut guard = count.lock().unwrap_or_else(|e| e.into_inner());
    if *guard == 0 {
        return;
    }
    *guard -= 1;
    if *guard == 0 {
        on_exit();
    }
}

/// Refcounted RAII guard requesting a 1 ms Windows multimedia timer resolution
/// (`timeBeginPeriod(1)` / `timeEndPeriod(1)`) while active.
///
/// The first active guard raises timer resolution; the last guard restores it.
/// Calls serialize through an internal mutex so concurrent acquire/drop pairs
/// cannot race on the OS timer period.
#[derive(Debug)]
pub struct HighResTimerGuard {
    active: bool,
}

impl HighResTimerGuard {
    /// Acquire a high-resolution timer period guard.
    #[must_use]
    pub fn acquire() -> Self {
        let active = acquire_high_res_timer_with(&HIGH_RES_TIMER_REFCOUNT, || {
            // SAFETY: `timeBeginPeriod(1)` is a documented `winmm.dll` call with no pointer args.
            unsafe { timeBeginPeriod(1) == 0 }
        });
        Self { active }
    }

    /// Return whether this guard actively holds a timer-resolution reference.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for HighResTimerGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            release_high_res_timer_with(&HIGH_RES_TIMER_REFCOUNT, || {
                // SAFETY: Paired 1:1 with the `0 -> 1` `timeBeginPeriod(1)` transition above.
                unsafe {
                    let _ = timeEndPeriod(1);
                }
            });
        }
    }
}
