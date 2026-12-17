//! Clean-room UCRT `crt-utility`, `crt-locale`, `crt-heap`, and `crt-runtime` HLE exports.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

use crate::exports::ExportRegistry;

use super::{EINVAL, errno_ptr, set_errno_val};

type ComparFn = unsafe extern "win64" fn(*const u8, *const u8) -> i32;

static RAND_SEED: AtomicU32 = AtomicU32::new(1);
static THREAD_LOCALE_MODE: AtomicI32 = AtomicI32::new(2); // _DISABLE_PER_THREAD_LOCALE
static NEW_MODE: AtomicI32 = AtomicI32::new(0);
static INVALID_PARAM_HANDLER: AtomicUsize = AtomicUsize::new(0);
static THREAD_ATEXIT_CALLBACK: AtomicUsize = AtomicUsize::new(0);
static EMPTY_NARROW_CMDLINE: [u8; 1] = [0];

thread_local! {
    static LOCAL_RAND_SEED: Cell<u32> = const { Cell::new(1) };
}

unsafe fn swap_bytes(a: *mut u8, b: *mut u8, size: usize) {
    if a == b {
        return;
    }
    for i in 0..size {
        // SAFETY: `a` and `b` are valid, non-overlapping elements of `size` bytes.
        unsafe {
            let tmp = *a.add(i);
            *a.add(i) = *b.add(i);
            *b.add(i) = tmp;
        }
    }
}

/// Clean-room in-place heapsort (`qsort`).
unsafe extern "win64" fn win64_qsort(
    base: *mut u8,
    num: usize,
    size: usize,
    compar: Option<ComparFn>,
) {
    let Some(cmp) = compar else {
        return;
    };
    if base.is_null() || num <= 1 || size == 0 {
        return;
    }

    // Build max-heap
    let mut start = num / 2;
    while start > 0 {
        start -= 1;
        // SAFETY: `start < num` and `base` has `num * size` bytes.
        unsafe { sift_down(base, start, num, size, cmp) };
    }

    // Extract elements from heap
    let mut end = num;
    while end > 1 {
        end -= 1;
        // SAFETY: `0` and `end` are distinct indices `< num`.
        unsafe { swap_bytes(base, base.add(end * size), size) };
        // SAFETY: `0 < end`.
        unsafe { sift_down(base, 0, end, size, cmp) };
    }
}

unsafe fn sift_down(base: *mut u8, mut root: usize, end: usize, size: usize, cmp: ComparFn) {
    loop {
        let left = root * 2 + 1;
        if left >= end {
            break;
        }
        let mut swap_idx = root;
        // SAFETY: indices are `< end <= num`.
        if unsafe { cmp(base.add(swap_idx * size), base.add(left * size)) } < 0 {
            swap_idx = left;
        }
        let right = left + 1;
        // SAFETY: indices are `< end <= num`.
        if right < end && unsafe { cmp(base.add(swap_idx * size), base.add(right * size)) } < 0 {
            swap_idx = right;
        }
        if swap_idx == root {
            break;
        }
        // SAFETY: `root != swap_idx` and both are `< end`.
        unsafe { swap_bytes(base.add(root * size), base.add(swap_idx * size), size) };
        root = swap_idx;
    }
}

unsafe extern "win64" fn win64_bsearch(
    key: *const u8,
    base: *const u8,
    num: usize,
    size: usize,
    compar: Option<ComparFn>,
) -> *const u8 {
    let Some(cmp) = compar else {
        return std::ptr::null();
    };
    if key.is_null() || base.is_null() || num == 0 || size == 0 {
        return std::ptr::null();
    }
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: `mid < num`.
        let elem = unsafe { base.add(mid * size) };
        // SAFETY: `key` and `elem` are valid pointers.
        let ord = unsafe { cmp(key, elem) };
        if ord < 0 {
            hi = mid;
        } else if ord > 0 {
            lo = mid + 1;
        } else {
            return elem;
        }
    }
    std::ptr::null()
}

unsafe extern "win64" fn win64_srand(seed: u32) {
    RAND_SEED.store(seed, Ordering::Relaxed);
    LOCAL_RAND_SEED.with(|c| c.set(seed));
}

unsafe extern "win64" fn win64_rand() -> i32 {
    LOCAL_RAND_SEED.with(|c| {
        let next = c.get().wrapping_mul(214_013).wrapping_add(2_531_011);
        c.set(next);
        ((next >> 16) & 0x7FFF) as i32
    })
}

unsafe extern "win64" fn win64_configthreadlocale(per_thread_locale_type: i32) -> i32 {
    if per_thread_locale_type == 0 {
        return THREAD_LOCALE_MODE.load(Ordering::Relaxed);
    }
    if per_thread_locale_type == 1 || per_thread_locale_type == 2 {
        return THREAD_LOCALE_MODE.swap(per_thread_locale_type, Ordering::Relaxed);
    }
    set_errno_val(EINVAL);
    -1
}

/// MSVC `struct lconv` (`#[repr(C)]`) for C locale.
#[repr(C)]
struct CrtLconv {
    decimal_point: *const u8,
    thousands_sep: *const u8,
    grouping: *const u8,
    int_curr_symbol: *const u8,
    currency_symbol: *const u8,
    mon_decimal_point: *const u8,
    mon_thousands_sep: *const u8,
    mon_grouping: *const u8,
    positive_sign: *const u8,
    negative_sign: *const u8,
    int_frac_digits: i8,
    frac_digits: i8,
    p_cs_precedes: i8,
    p_sep_by_space: i8,
    n_cs_precedes: i8,
    n_sep_by_space: i8,
    p_sign_posn: i8,
    n_sign_posn: i8,
    _w_decimal_point: *const u16,
    _w_thousands_sep: *const u16,
    _w_int_curr_symbol: *const u16,
    _w_currency_symbol: *const u16,
    _w_mon_decimal_point: *const u16,
    _w_mon_thousands_sep: *const u16,
    _w_positive_sign: *const u16,
    _w_negative_sign: *const u16,
}

// SAFETY: `CrtLconv` points only to static immutable literals.
unsafe impl Sync for CrtLconv {}

static DOT_STR: &[u8] = b".\0";
static EMPTY_STR: &[u8] = b"\0";
static W_DOT_STR: &[u16] = &[b'.' as u16, 0];
static W_EMPTY_STR: &[u16] = &[0];

static C_LCONV: CrtLconv = CrtLconv {
    decimal_point: DOT_STR.as_ptr(),
    thousands_sep: EMPTY_STR.as_ptr(),
    grouping: EMPTY_STR.as_ptr(),
    int_curr_symbol: EMPTY_STR.as_ptr(),
    currency_symbol: EMPTY_STR.as_ptr(),
    mon_decimal_point: EMPTY_STR.as_ptr(),
    mon_thousands_sep: EMPTY_STR.as_ptr(),
    mon_grouping: EMPTY_STR.as_ptr(),
    positive_sign: EMPTY_STR.as_ptr(),
    negative_sign: EMPTY_STR.as_ptr(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    _w_decimal_point: W_DOT_STR.as_ptr(),
    _w_thousands_sep: W_EMPTY_STR.as_ptr(),
    _w_int_curr_symbol: W_EMPTY_STR.as_ptr(),
    _w_currency_symbol: W_EMPTY_STR.as_ptr(),
    _w_mon_decimal_point: W_EMPTY_STR.as_ptr(),
    _w_mon_thousands_sep: W_EMPTY_STR.as_ptr(),
    _w_positive_sign: W_EMPTY_STR.as_ptr(),
    _w_negative_sign: W_EMPTY_STR.as_ptr(),
};

unsafe extern "win64" fn win64_localeconv() -> *mut c_void {
    (&raw const C_LCONV) as *mut c_void
}

unsafe extern "win64" fn win64_set_new_mode(new_mode: i32) -> i32 {
    if new_mode != 0 && new_mode != 1 {
        set_errno_val(EINVAL);
        return -1;
    }
    NEW_MODE.swap(new_mode, Ordering::Relaxed)
}

unsafe extern "win64" fn win64_errno() -> *mut i32 {
    errno_ptr()
}

unsafe extern "win64" fn win64_get_errno(p_value: *mut i32) -> i32 {
    if p_value.is_null() {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: `errno_ptr()` is valid for this thread; `p_value` is non-null.
    unsafe { *p_value = *errno_ptr() };
    0
}

unsafe extern "win64" fn win64_set_errno(value: i32) -> i32 {
    set_errno_val(value);
    0
}

unsafe extern "win64" fn win64_c_exit() {
    // Clean-room quick/cleanup exit stub (no-op on host).
}

unsafe extern "win64" fn win64_get_narrow_winmain_command_line() -> *mut u8 {
    EMPTY_NARROW_CMDLINE.as_ptr().cast_mut()
}

unsafe extern "win64" fn win64_invalid_parameter_noinfo() {}

unsafe extern "win64" fn win64_invalid_parameter_noinfo_noreturn() {
    // Avoid aborting host test runners; return cleanly if reached.
}

unsafe extern "win64" fn win64_register_thread_local_exe_atexit_callback(callback: usize) {
    THREAD_ATEXIT_CALLBACK.store(callback, Ordering::Relaxed);
}

unsafe extern "win64" fn win64_set_invalid_parameter_handler(handler: usize) -> usize {
    INVALID_PARAM_HANDLER.swap(handler, Ordering::Relaxed)
}

/// Register `crt-utility` (4), `crt-locale` (2), `crt-heap` (1), and `crt-runtime` (9) exports.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 16] = [
        ("qsort", win64_qsort as *const () as usize),
        ("bsearch", win64_bsearch as *const () as usize),
        ("rand", win64_rand as *const () as usize),
        ("srand", win64_srand as *const () as usize),
        (
            "_configthreadlocale",
            win64_configthreadlocale as *const () as usize,
        ),
        ("localeconv", win64_localeconv as *const () as usize),
        ("_set_new_mode", win64_set_new_mode as *const () as usize),
        ("_errno", win64_errno as *const () as usize),
        ("_get_errno", win64_get_errno as *const () as usize),
        ("_set_errno", win64_set_errno as *const () as usize),
        ("_c_exit", win64_c_exit as *const () as usize),
        (
            "_get_narrow_winmain_command_line",
            win64_get_narrow_winmain_command_line as *const () as usize,
        ),
        (
            "_invalid_parameter_noinfo",
            win64_invalid_parameter_noinfo as *const () as usize,
        ),
        (
            "_invalid_parameter_noinfo_noreturn",
            win64_invalid_parameter_noinfo_noreturn as *const () as usize,
        ),
        (
            "_register_thread_local_exe_atexit_callback",
            win64_register_thread_local_exe_atexit_callback as *const () as usize,
        ),
        (
            "_set_invalid_parameter_handler",
            win64_set_invalid_parameter_handler as *const () as usize,
        ),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
