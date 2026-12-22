use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::kernel::set_last_error as kernel_set_last_error;
use crate::ucrt::time::timestamp_to_tm;

pub(super) const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;
pub(super) const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
pub(super) const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
pub(super) const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
pub(super) const ERROR_NO_MORE_FILES: u32 = 18;
pub(super) const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub(super) const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

/// Windows FILETIME epoch offset from Unix epoch (1601-01-01 to 1970-01-01 in 100ns ticks).
pub(super) const FILETIME_UNIX_DIFF_100NS: u64 = 116_444_736_000_000_000;

/// Win32 `FILETIME` (`#[repr(C)]`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FILETIME {
    /// Low 32 bits of 100-nanosecond intervals since 1601-01-01.
    pub dw_low_date_time: u32,
    /// High 32 bits.
    pub dw_high_date_time: u32,
}

/// Win32 `SYSTEMTIME` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SYSTEMTIME {
    /// Year (1601..30827).
    pub w_year: u16,
    /// Month (1..=12).
    pub w_month: u16,
    /// Day of week (0 = Sunday .. 6 = Saturday).
    pub w_day_of_week: u16,
    /// Day of month (1..=31).
    pub w_day: u16,
    /// Hour (0..=23).
    pub w_hour: u16,
    /// Minute (0..=59).
    pub w_minute: u16,
    /// Second (0..=59).
    pub w_second: u16,
    /// Millisecond (0..=999).
    pub w_milliseconds: u16,
}

/// Win32 `WIN32_FIND_DATAW` (`#[repr(C)]`, 592 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WIN32_FIND_DATAW {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FILETIME,
    pub ft_last_access_time: FILETIME,
    pub ft_last_write_time: FILETIME,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
    pub dw_reserved0: u32,
    pub dw_reserved1: u32,
    pub c_file_name: [u16; 260],
    pub c_alternate_file_name: [u16; 14],
}

impl Default for WIN32_FIND_DATAW {
    fn default() -> Self {
        Self {
            dw_file_attributes: 0,
            ft_creation_time: FILETIME::default(),
            ft_last_access_time: FILETIME::default(),
            ft_last_write_time: FILETIME::default(),
            n_file_size_high: 0,
            n_file_size_low: 0,
            dw_reserved0: 0,
            dw_reserved1: 0,
            c_file_name: [0; 260],
            c_alternate_file_name: [0; 14],
        }
    }
}

/// Win32 `WIN32_FILE_ATTRIBUTE_DATA` (`#[repr(C)]`, 36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WIN32_FILE_ATTRIBUTE_DATA {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FILETIME,
    pub ft_last_access_time: FILETIME,
    pub ft_last_write_time: FILETIME,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
}

/// Win32 `MEMORYSTATUSEX` (`#[repr(C)]`, 64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MEMORYSTATUSEX {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub ull_total_phys: u64,
    pub ull_avail_phys: u64,
    pub ull_total_page_file: u64,
    pub ull_avail_page_file: u64,
    pub ull_total_virtual: u64,
    pub ull_avail_virtual: u64,
    pub ull_avail_extended_virtual: u64,
}

/// Win32 `GROUP_AFFINITY` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GROUP_AFFINITY {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

/// Win32 `GUID` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub(super) struct FindEntryData {
    pub(super) name: String,
    pub(super) attributes: u32,
    pub(super) size: u64,
    pub(super) creation_time: u64,
    pub(super) last_access_time: u64,
    pub(super) last_write_time: u64,
}

pub(super) struct FindSearchState {
    pub(super) entries: Vec<FindEntryData>,
    pub(super) index: usize,
}

pub(super) static FIND_HANDLES: LazyLock<Mutex<HashMap<isize, FindSearchState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
pub(super) static NEXT_FIND_HANDLE: AtomicIsize = AtomicIsize::new(0x4000_0000);
pub(super) static NEXT_PSM_REG: AtomicIsize = AtomicIsize::new(0x5000_0000);
pub(super) static NEXT_BCRYPT_ALG: AtomicIsize = AtomicIsize::new(0x6000_0000);
static RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(super) fn set_last_error(code: u32) {
    kernel_set_last_error(code);
}

pub(super) unsafe fn read_cstr(ptr: *const u8) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut bytes = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated string.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            break;
        }
        bytes.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) unsafe fn read_wstr(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated wide string.
        let u = unsafe { *ptr.add(i) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    String::from_utf16_lossy(&units)
}

pub(super) fn systemtime_to_filetime_u64(t: SystemTime) -> u64 {
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let ticks = dur.as_secs().saturating_mul(10_000_000) + u64::from(dur.subsec_nanos() / 100);
    FILETIME_UNIX_DIFF_100NS.saturating_add(ticks)
}

pub(super) fn current_filetime_u64() -> u64 {
    systemtime_to_filetime_u64(SystemTime::now())
}

pub(super) fn u64_to_filetime(ticks: u64) -> FILETIME {
    FILETIME {
        dw_low_date_time: ticks as u32,
        dw_high_date_time: (ticks >> 32) as u32,
    }
}

fn filetime_to_u64(ft: FILETIME) -> u64 {
    (u64::from(ft.dw_high_date_time) << 32) | u64::from(ft.dw_low_date_time)
}

pub(super) fn filetime_to_systemtime(ft: FILETIME) -> SYSTEMTIME {
    let ticks = filetime_to_u64(ft);
    let unix_ticks = ticks.saturating_sub(FILETIME_UNIX_DIFF_100NS);
    let secs = (unix_ticks / 10_000_000) as i64;
    let ms = ((unix_ticks % 10_000_000) / 10_000) as u16;
    let tm = timestamp_to_tm(secs).unwrap_or_default();
    SYSTEMTIME {
        w_year: (tm.tm_year + 1900) as u16,
        w_month: (tm.tm_mon + 1) as u16,
        w_day_of_week: tm.tm_wday as u16,
        w_day: tm.tm_mday as u16,
        w_hour: tm.tm_hour as u16,
        w_minute: tm.tm_min as u16,
        w_second: tm.tm_sec as u16,
        w_milliseconds: ms,
    }
}

pub(super) fn fill_random_bytes(dst: &mut [u8]) {
    let state = RandomState::new();
    for chunk in dst.chunks_mut(8) {
        let mut h = state.build_hasher();
        h.write_u64(RNG_COUNTER.fetch_add(1, Ordering::Relaxed));
        h.write_u64(current_filetime_u64());
        let mut x = h.finish();
        // SplitMix64 finalizer for uniform bit distribution
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let bytes = x.to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&bytes[..n]);
    }
}
