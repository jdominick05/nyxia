//! Clean-room UCRT `api-ms-win-crt-time-*` HLE exports.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::exports::ExportRegistry;
use crate::kernel::abi::{win64_crt_calloc, win64_crt_malloc};

use super::{EINVAL, set_errno_val};

/// MSVC UCRT `struct tm` (`#[repr(C)]`, 36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtTm {
    /// Seconds after the minute `[0, 60]`.
    pub tm_sec: i32,
    /// Minutes after the hour `[0, 59]`.
    pub tm_min: i32,
    /// Hours since midnight `[0, 23]`.
    pub tm_hour: i32,
    /// Day of the month `[1, 31]`.
    pub tm_mday: i32,
    /// Months since January `[0, 11]`.
    pub tm_mon: i32,
    /// Years since 1900.
    pub tm_year: i32,
    /// Days since Sunday `[0, 6]`.
    pub tm_wday: i32,
    /// Days since January 1 `[0, 365]`.
    pub tm_yday: i32,
    /// Daylight Saving Time flag.
    pub tm_isdst: i32,
}

/// MSVC UCRT `struct __timeb64` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtTimeb64 {
    /// Seconds since Unix epoch.
    pub time: i64,
    /// Milliseconds `[0, 999]`.
    pub millitm: u16,
    /// Minutes west of UTC.
    pub timezone: i16,
    /// Daylight saving time flag.
    pub dstflag: i16,
}

thread_local! {
    static TLS_TM: UnsafeCell<CrtTm> = const { UnsafeCell::new(CrtTm {
        tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 1, tm_mon: 0,
        tm_year: 70, tm_wday: 4, tm_yday: 0, tm_isdst: 0,
    }) };
}

fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01 -> `(year, month 1..=12, day 1..=31)`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Howard Hinnant's days-from-civil algorithm (`(year, month 1..=12, day 1..=31)` -> days since 1970-01-01).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

const CUMULATIVE_DAYS: [i32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

pub(crate) fn timestamp_to_tm(secs: i64) -> Option<CrtTm> {
    if secs < 0 {
        return None;
    }
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = (rem / 3600) as i32;
    let min = ((rem % 3600) / 60) as i32;
    let sec = (rem % 60) as i32;
    let (year, month, day) = civil_from_days(days);
    let wday = ((days + 4).rem_euclid(7)) as i32; // 1970-01-01 was Thursday (4)
    let mut yday = CUMULATIVE_DAYS[(month - 1) as usize] + (day as i32 - 1);
    if month > 2 && is_leap_year(year) {
        yday += 1;
    }
    Some(CrtTm {
        tm_sec: sec,
        tm_min: min,
        tm_hour: hour,
        tm_mday: day as i32,
        tm_mon: (month - 1) as i32,
        tm_year: (year - 1900) as i32,
        tm_wday: wday,
        tm_yday: yday,
        tm_isdst: 0,
    })
}

fn tm_to_timestamp(tm: &mut CrtTm) -> i64 {
    // Normalize month overflow/underflow into year
    let total_months = tm.tm_year as i64 * 12 + tm.tm_mon as i64;
    let norm_year = total_months.div_euclid(12) + 1900;
    let norm_mon = (total_months.rem_euclid(12) + 1) as u32;
    let days = days_from_civil(norm_year, norm_mon, 1) + (tm.tm_mday as i64 - 1);
    let secs =
        days * 86_400 + (tm.tm_hour as i64) * 3600 + (tm.tm_min as i64) * 60 + (tm.tm_sec as i64);
    if let Some(norm_tm) = timestamp_to_tm(secs) {
        *tm = norm_tm;
    }
    secs
}

fn current_unix_millis() -> (i64, u16) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    (dur.as_secs() as i64, dur.subsec_millis() as u16)
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_time64(timer: *mut i64) -> i64 {
    let (secs, _) = current_unix_millis();
    if !timer.is_null() {
        // SAFETY: caller guarantees valid `timer` when non-null.
        unsafe { *timer = secs };
    }
    secs
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ftime64(tp: *mut CrtTimeb64) {
    if tp.is_null() {
        return;
    }
    let (secs, millitm) = current_unix_millis();
    // SAFETY: caller guarantees valid `tp`.
    unsafe {
        *tp = CrtTimeb64 {
            time: secs,
            millitm,
            timezone: 0,
            dstflag: 0,
        };
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_gmtime64_s(tm_out: *mut CrtTm, source_time: *const i64) -> i32 {
    if tm_out.is_null() || source_time.is_null() {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: `source_time` is non-null.
    let secs = unsafe { *source_time };
    let Some(tm) = timestamp_to_tm(secs) else {
        set_errno_val(EINVAL);
        return EINVAL;
    };
    // SAFETY: `tm_out` is non-null.
    unsafe { *tm_out = tm };
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_gmtime64(source_time: *const i64) -> *mut CrtTm {
    if source_time.is_null() {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: `source_time` is non-null.
    let secs = unsafe { *source_time };
    let Some(tm) = timestamp_to_tm(secs) else {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    };
    TLS_TM.with(|cell| {
        // SAFETY: thread-local cell accessed only on this thread.
        unsafe {
            *cell.get() = tm;
            cell.get()
        }
    })
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_mkgmtime64(tm_ptr: *mut CrtTm) -> i64 {
    if tm_ptr.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `tm_ptr` is non-null.
    let tm = unsafe { &mut *tm_ptr };
    tm_to_timestamp(tm)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_difftime64(time1: i64, time0: i64) -> f64 {
    (time1 - time0) as f64
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_strftime(
    str_dest: *mut u8,
    maxsize: usize,
    format: *const u8,
    timeptr: *const CrtTm,
) -> usize {
    if str_dest.is_null() || maxsize == 0 || format.is_null() || timeptr.is_null() {
        set_errno_val(EINVAL);
        return 0;
    }
    // SAFETY: caller guarantees valid `timeptr`.
    let tm = unsafe { &*timeptr };
    let mut fmt_len = 0usize;
    // SAFETY: caller guarantees NUL-terminated `format`.
    while unsafe { *format.add(fmt_len) } != 0 {
        fmt_len += 1;
    }
    // SAFETY: `format` is valid for `fmt_len` bytes.
    let fmt_bytes = unsafe { std::slice::from_raw_parts(format, fmt_len) };

    const WDAY_ABBR: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const WDAY_FULL: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    const MON_ABBR: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MON_FULL: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];

    let mut out = String::new();
    let mut i = 0usize;
    while i < fmt_bytes.len() {
        if fmt_bytes[i] == b'%' && i + 1 < fmt_bytes.len() {
            i += 1;
            let spec = fmt_bytes[i];
            let year = tm.tm_year + 1900;
            let mon = (tm.tm_mon + 1).clamp(1, 12);
            let mday = tm.tm_mday.clamp(1, 31);
            let wday_idx = (tm.tm_wday as usize).min(6);
            let mon_idx = (tm.tm_mon as usize).min(11);
            use std::fmt::Write;
            match spec {
                b'%' => out.push('%'),
                b'Y' => {
                    let _ = write!(out, "{year:04}");
                }
                b'y' => {
                    let _ = write!(out, "{:02}", year.rem_euclid(100));
                }
                b'm' => {
                    let _ = write!(out, "{mon:02}");
                }
                b'd' => {
                    let _ = write!(out, "{mday:02}");
                }
                b'e' => {
                    let _ = write!(out, "{mday:2}");
                }
                b'H' => {
                    let _ = write!(out, "{:02}", tm.tm_hour);
                }
                b'I' => {
                    let h12 = match tm.tm_hour % 12 {
                        0 => 12,
                        h => h,
                    };
                    let _ = write!(out, "{h12:02}");
                }
                b'M' => {
                    let _ = write!(out, "{:02}", tm.tm_min);
                }
                b'S' => {
                    let _ = write!(out, "{:02}", tm.tm_sec);
                }
                b'p' => out.push_str(if tm.tm_hour < 12 { "AM" } else { "PM" }),
                b'a' => out.push_str(WDAY_ABBR[wday_idx]),
                b'A' => out.push_str(WDAY_FULL[wday_idx]),
                b'b' | b'h' => out.push_str(MON_ABBR[mon_idx]),
                b'B' => out.push_str(MON_FULL[mon_idx]),
                b'w' => {
                    let _ = write!(out, "{}", tm.tm_wday);
                }
                b'j' => {
                    let _ = write!(out, "{:03}", tm.tm_yday + 1);
                }
                b'F' => {
                    let _ = write!(out, "{year:04}-{mon:02}-{mday:02}");
                }
                b'T' | b'X' => {
                    let _ = write!(out, "{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec);
                }
                b'x' => {
                    let _ = write!(out, "{mon:02}/{mday:02}/{:02}", year.rem_euclid(100));
                }
                b'c' => {
                    let _ = write!(
                        out,
                        "{} {} {:2} {:02}:{:02}:{:02} {year:04}",
                        WDAY_ABBR[wday_idx],
                        MON_ABBR[mon_idx],
                        mday,
                        tm.tm_hour,
                        tm.tm_min,
                        tm.tm_sec
                    );
                }
                b'Z' => out.push_str("UTC"),
                b'z' => out.push_str("+0000"),
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                other => {
                    out.push('%');
                    out.push(other as char);
                }
            }
        } else {
            out.push(fmt_bytes[i] as char);
        }
        i += 1;
    }

    let bytes = out.as_bytes();
    if bytes.len() + 1 > maxsize {
        // SAFETY: `maxsize >= 1`.
        unsafe { *str_dest = 0 };
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), str_dest, bytes.len());
        *str_dest.add(bytes.len()) = 0;
    }
    bytes.len()
}
}

const MSVC_DAYS_STR: &[u8] =
    b":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday\0";
const MSVC_MONTHS_STR: &[u8] = b":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December\0";

fn alloc_narrow_copy(bytes: &[u8]) -> *mut u8 {
    let ptr = win64_crt_malloc(bytes.len()) as *mut u8;
    if !ptr.is_null() {
        // SAFETY: `ptr` has `bytes.len()` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
    }
    ptr
}

fn alloc_wide_copy(ascii_with_nul: &[u8]) -> *mut u16 {
    let byte_len = ascii_with_nul
        .len()
        .saturating_mul(std::mem::size_of::<u16>());
    let ptr = win64_crt_malloc(byte_len) as *mut u16;
    if !ptr.is_null() {
        for (i, &b) in ascii_with_nul.iter().enumerate() {
            // SAFETY: `i < ascii_with_nul.len()`.
            unsafe { *ptr.add(i) = b as u16 };
        }
    }
    ptr
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_getdays() -> *mut u8 {
    alloc_narrow_copy(MSVC_DAYS_STR)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_getmonths() -> *mut u8 {
    alloc_narrow_copy(MSVC_MONTHS_STR)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_gettnames() -> *mut c_void {
    win64_crt_calloc(1, 64) as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_w_getdays() -> *mut u16 {
    alloc_wide_copy(MSVC_DAYS_STR)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_w_getmonths() -> *mut u16 {
    alloc_wide_copy(MSVC_MONTHS_STR)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_w_gettnames() -> *mut c_void {
    win64_crt_calloc(1, 64) as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_c_strftime(
    str_dest: *mut u8,
    maxsize: usize,
    format: *const u8,
    timeptr: *const CrtTm,
    _lc_time_arg: *mut c_void,
) -> usize {
    // SAFETY: delegates to `strftime`.
    unsafe { win64_strftime(str_dest, maxsize, format, timeptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_c_wcsftime(
    str_dest: *mut u16,
    maxsize: usize,
    format: *const u16,
    timeptr: *const CrtTm,
    _lc_time_arg: *mut c_void,
) -> usize {
    if str_dest.is_null() || maxsize == 0 || format.is_null() || timeptr.is_null() {
        set_errno_val(EINVAL);
        return 0;
    }
    let mut fmt_units = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `format`.
        let u = unsafe { *format.add(i) };
        if u == 0 {
            break;
        }
        fmt_units.push(u);
        i += 1;
    }
    let fmt_str = String::from_utf16_lossy(&fmt_units);
    let mut fmt_cstr = fmt_str.into_bytes();
    fmt_cstr.push(0);

    let mut narrow_buf = vec![0u8; maxsize.saturating_mul(4).max(256)];
    // SAFETY: `narrow_buf` and `fmt_cstr` are valid NUL-terminated buffers.
    let narrow_len = unsafe {
        win64_strftime(
            narrow_buf.as_mut_ptr(),
            narrow_buf.len(),
            fmt_cstr.as_ptr(),
            timeptr,
        )
    };
    if narrow_len == 0 && !fmt_units.is_empty() {
        // SAFETY: `maxsize >= 1`.
        unsafe { *str_dest = 0 };
        return 0;
    }
    let rendered = String::from_utf8_lossy(&narrow_buf[..narrow_len]);
    let utf16: Vec<u16> = rendered.encode_utf16().collect();
    if utf16.len() + 1 > maxsize {
        // SAFETY: `maxsize >= 1`.
        unsafe { *str_dest = 0 };
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(utf16.as_ptr(), str_dest, utf16.len());
        *str_dest.add(utf16.len()) = 0;
    }
    utf16.len()
}
}

/// Register all 17 `api-ms-win-crt-time-*` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 17] = [
        ("_time64", win64_time64 as *const () as usize),
        ("_ftime64", win64_ftime64 as *const () as usize),
        ("_gmtime64", win64_gmtime64 as *const () as usize),
        ("_gmtime64_s", win64_gmtime64_s as *const () as usize),
        ("_localtime64_s", win64_gmtime64_s as *const () as usize),
        ("_mktime64", win64_mkgmtime64 as *const () as usize),
        ("_mkgmtime64", win64_mkgmtime64 as *const () as usize),
        ("_difftime64", win64_difftime64 as *const () as usize),
        ("strftime", win64_strftime as *const () as usize),
        ("_Getdays", win64_getdays as *const () as usize),
        ("_Getmonths", win64_getmonths as *const () as usize),
        ("_Gettnames", win64_gettnames as *const () as usize),
        ("_Strftime", win64_c_strftime as *const () as usize),
        ("_W_Getdays", win64_w_getdays as *const () as usize),
        ("_W_Getmonths", win64_w_getmonths as *const () as usize),
        ("_W_Gettnames", win64_w_gettnames as *const () as usize),
        ("_Wcsftime", win64_c_wcsftime as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
