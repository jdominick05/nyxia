//! Hard page faults of this process: pages the OS had to read from disk.
//!
//! Only the system process list carries the count. Reading it takes from one to ten milliseconds,
//! by the number of threads in the system, so a sampler thread does that and the presenting thread
//! takes its latest value. A frame's count is therefore exact to within [`SAMPLE_INTERVAL`].

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// How often the sampler reads the count.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(200);

/// Whether this platform exposes the process hard-fault count via [`read`].
const SUPPORTED: bool = cfg!(all(windows, target_pointer_width = "64"));

static LATEST: AtomicU64 = AtomicU64::new(0);

/// The count at the last sample (`0` before the first, and where it cannot be read).
pub(super) fn latest() -> u64 {
    LATEST.load(Ordering::Relaxed)
}

/// Start the sampler thread, once per process.
pub(super) fn start() {
    if !SUPPORTED {
        return;
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        // Seed the count now, but still start the thread if a transient OS query fails.
        let _ = sample();
        // Without the thread the value stays as it is.
        let _ = std::thread::Builder::new()
            .name("nyxia-fault-sampler".to_string())
            .spawn(|| {
                loop {
                    std::thread::sleep(SAMPLE_INTERVAL);
                    let _ = sample();
                }
            });
    });
}

/// Read the count now and remember it. `None` where the OS does not give it.
pub(super) fn sample() -> Option<u64> {
    let count = read()?;
    LATEST.fetch_max(count, Ordering::Relaxed);
    Some(count)
}

#[cfg(all(windows, target_pointer_width = "64"))]
fn read() -> Option<u64> {
    const SYSTEM_PROCESS_INFORMATION: u32 = 5;
    const INFO_LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            information: *mut std::ffi::c_void,
            length: u32,
            return_length: *mut u32,
        ) -> i32;
    }

    // `u64` elements keep the records aligned.
    let mut buffer = vec![0u64; 64 * 1024];
    for _ in 0..4 {
        let length = u32::try_from(buffer.len() * 8).ok()?;
        let mut needed = 0u32;
        // SAFETY: `buffer` is `length` writable bytes and `needed` outlives the call.
        let status = unsafe {
            NtQuerySystemInformation(
                SYSTEM_PROCESS_INFORMATION,
                buffer.as_mut_ptr().cast(),
                length,
                &mut needed,
            )
        };
        if status == INFO_LENGTH_MISMATCH {
            // Room for processes that start before the next try.
            buffer.resize((needed as usize + 64 * 1024).div_ceil(8), 0);
            continue;
        }
        if status < 0 {
            return None;
        }
        // SAFETY: any initialized `u64` slice is a valid byte slice of eight times the length.
        let bytes =
            unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), buffer.len() * 8) };
        return hard_faults_of(bytes, u64::from(std::process::id()));
    }
    None
}

#[cfg(not(all(windows, target_pointer_width = "64")))]
fn read() -> Option<u64> {
    None
}

/// `HardFaultCount` of process `pid` in a 64-bit `SYSTEM_PROCESS_INFORMATION` list.
#[cfg(any(test, all(windows, target_pointer_width = "64")))]
fn hard_faults_of(list: &[u8], pid: u64) -> Option<u64> {
    const NEXT_ENTRY_OFFSET: usize = 0;
    const HARD_FAULT_COUNT: usize = 16;
    const UNIQUE_PROCESS_ID: usize = 80;
    let u32_at = |at: usize| Some(u32::from_le_bytes(list.get(at..at + 4)?.try_into().ok()?));
    let u64_at = |at: usize| Some(u64::from_le_bytes(list.get(at..at + 8)?.try_into().ok()?));
    let mut entry = 0usize;
    loop {
        if u64_at(entry + UNIQUE_PROCESS_ID)? == pid {
            return u32_at(entry + HARD_FAULT_COUNT).map(u64::from);
        }
        let next = u32_at(entry + NEXT_ENTRY_OFFSET)? as usize;
        if next == 0 {
            return None;
        }
        entry += next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_is_taken_from_this_processs_record() {
        let mut list = vec![0u8; 400];
        let mut record = |at: usize, next: u32, faults: u32, pid: u64| {
            list[at..at + 4].copy_from_slice(&next.to_le_bytes());
            list[at + 16..at + 20].copy_from_slice(&faults.to_le_bytes());
            list[at + 80..at + 88].copy_from_slice(&pid.to_le_bytes());
        };
        record(0, 200, 7, 4);
        record(200, 0, 1234, 99);
        assert_eq!(hard_faults_of(&list, 99), Some(1234));
        assert_eq!(hard_faults_of(&list, 4), Some(7));
        assert_eq!(hard_faults_of(&list, 5), None);
        assert_eq!(hard_faults_of(&list[..250], 99), None, "cut off record");
    }

    #[cfg(all(windows, target_pointer_width = "64"))]
    #[test]
    fn this_process_is_found_in_the_live_list() {
        let first = sample().expect("own record");
        assert!(sample().expect("own record") >= first);
        assert!(latest() >= first);
    }
}
