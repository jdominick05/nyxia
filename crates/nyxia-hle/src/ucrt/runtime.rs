//! Clean-room UCRT `crt-utility`, `crt-locale`, `crt-heap`, and `crt-runtime` HLE exports.

use crate::tls_bridge::call_guest;
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::exports::ExportRegistry;
use crate::kernel::KernelContext;

use super::{
    EACCES, EAGAIN, EBADF, EILSEQ, EINVAL, ENOENT, ENOMEM, ENOTDIR, ERANGE, EROFS, STRUNCATE,
    errno_ptr, set_errno_val,
};

type ComparFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *const u8) -> i32);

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

nyxia_guest_fn! {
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
    if !crate::error::may_invoke_guest_callback(cmp as usize) {
        return;
    }
    if base.is_null() || num <= 1 || size == 0 {
        return;
    }

    // One switch around the whole sort: a switch per comparison would add its cost to
    // every step, and the loop only moves the caller's bytes. No thread local of ours.
    call_guest(|| {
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
    })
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

nyxia_guest_fn! {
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
    if !crate::error::may_invoke_guest_callback(cmp as usize) {
        return std::ptr::null();
    }
    if key.is_null() || base.is_null() || num == 0 || size == 0 {
        return std::ptr::null();
    }
    // One switch around the whole search, as in `qsort`.
    call_guest(|| {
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
    })
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_srand(seed: u32) {
    RAND_SEED.store(seed, Ordering::Relaxed);
    LOCAL_RAND_SEED.with(|c| c.set(seed));
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rand() -> i32 {
    LOCAL_RAND_SEED.with(|c| {
        let next = c.get().wrapping_mul(214_013).wrapping_add(2_531_011);
        c.set(next);
        ((next >> 16) & 0x7FFF) as i32
    })
}
}

nyxia_guest_fn! {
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

nyxia_guest_fn! {
unsafe extern "win64" fn win64_localeconv() -> *mut c_void {
    (&raw const C_LCONV) as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_new_mode(new_mode: i32) -> i32 {
    if new_mode != 0 && new_mode != 1 {
        set_errno_val(EINVAL);
        return -1;
    }
    NEW_MODE.swap(new_mode, Ordering::Relaxed)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_errno() -> *mut i32 {
    errno_ptr()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_errno(p_value: *mut i32) -> i32 {
    if p_value.is_null() {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: `errno_ptr()` is valid for this thread; `p_value` is non-null.
    unsafe { *p_value = *errno_ptr() };
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_errno(value: i32) -> i32 {
    set_errno_val(value);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_c_exit() {
    // Clean-room quick/cleanup exit stub (no-op on host).
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_narrow_winmain_command_line() -> *mut u8 {
    EMPTY_NARROW_CMDLINE.as_ptr().cast_mut()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_invalid_parameter_noinfo() {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_invalid_parameter_noinfo_noreturn() {
    // Avoid aborting host test runners; return cleanly if reached.
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_register_thread_local_exe_atexit_callback(callback: usize) {
    THREAD_ATEXIT_CALLBACK.store(callback, Ordering::Relaxed);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_invalid_parameter_handler(handler: usize) -> usize {
    INVALID_PARAM_HANDLER.swap(handler, Ordering::Relaxed)
}
}

static NEW_HANDLER: AtomicUsize = AtomicUsize::new(0);
static QUICK_EXIT_HANDLERS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static RAND_S_COUNTER: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

pub(crate) fn get_new_handler() -> usize {
    NEW_HANDLER.load(Ordering::SeqCst)
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_new_handler(handler: usize) -> usize {
    NEW_HANDLER.swap(handler, Ordering::SeqCst)
}
}

/// MSVC `_onexit_table_t` (`#[repr(C)]`).
#[repr(C)]
pub struct CrtOnexitTable {
    /// Pointer to first entry.
    pub first: *mut usize,
    /// Pointer one past last populated entry.
    pub last: *mut usize,
    /// Pointer one past allocated capacity.
    pub end: *mut usize,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_execute_onexit_table(table: *mut CrtOnexitTable) -> i32 {
    if table.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `table` is non-null.
    let first = unsafe { (*table).first };
    // SAFETY: `table` is non-null.
    let last = unsafe { (*table).last };
    if !first.is_null() && !last.is_null() && (last as usize) > (first as usize) {
        let byte_len = (last as usize) - (first as usize);
        let count = byte_len / std::mem::size_of::<usize>();
        for i in (0..count).rev() {
            // SAFETY: `i < count` lies within `[first, last)`.
            let fn_ptr = unsafe { *first.add(i) };
            if fn_ptr != 0
                && fn_ptr != usize::MAX
                && crate::error::may_invoke_guest_callback(fn_ptr)
            {
                // SAFETY: caller populated `_onexit_table_t` with valid Win64 `_PVFV` pointers.
                let func: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> i32)=
                    unsafe { std::mem::transmute(fn_ptr) };
                // SAFETY: invoking registered onexit function in LIFO order.
                let _ = call_guest(|| unsafe { func() });
            }
        }
    }
    // SAFETY: `table` is non-null.
    unsafe {
        (*table).first = std::ptr::null_mut();
        (*table).last = std::ptr::null_mut();
        (*table).end = std::ptr::null_mut();
    }
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_crt_at_quick_exit(func: usize) -> i32 {
    if func == 0 {
        set_errno_val(EINVAL);
        return -1;
    }
    let mut guard = QUICK_EXIT_HANDLERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.push(func);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rand_s(random_value: *mut u32) -> i32 {
    if random_value.is_null() {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u64, |d| d.as_nanos() as u64);
    let seq = RAND_S_COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    let mut x = nanos ^ seq ^ (random_value as usize as u64);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // SAFETY: `random_value` is non-null.
    unsafe { *random_value = (x >> 16) as u32 };
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_strerror(errnum: i32) -> *mut u8 {
    let msg: &'static [u8] = match errnum {
        0 => b"No error\0",
        ENOENT => b"No such file or directory\0",
        EBADF => b"Bad file descriptor\0",
        EAGAIN => b"Resource temporarily unavailable\0",
        ENOMEM => b"Not enough space\0",
        EACCES => b"Permission denied\0",
        ENOTDIR => b"Not a directory\0",
        EINVAL => b"Invalid argument\0",
        EROFS => b"Read-only file system\0",
        ERANGE => b"Result too large\0",
        EILSEQ => b"Illegal byte sequence\0",
        STRUNCATE => b"String was truncated\0",
        _ => b"Unknown error\0",
    };
    msg.as_ptr().cast_mut()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_invoke_watson(
    _expression: *const u16,
    _function_name: *const u16,
    _file_name: *const u16,
    _line_number: u32,
    _reserved: usize,
) {
    // Clean-room no-op to avoid terminating host test runners.
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wassert(_message: *const u16, _file: *const u16, _line: u32) {
    // Clean-room no-op to avoid terminating host test runners.
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_beginthreadex(
    _security: usize,
    stack_size: u32,
    start_address: usize,
    arglist: usize,
    initflag: u32,
    thrdaddr: *mut u32,
) -> usize {
    if start_address == 0 {
        set_errno_val(EINVAL);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_errno_val(EAGAIN);
        return 0;
    };
    // SAFETY: caller guarantees `start_address` is valid Win64 thread entry code.
    match unsafe { ctx.create_thread(stack_size as usize, start_address, arglist, initflag) } {
        Ok((handle, tid)) => {
            if !thrdaddr.is_null() {
                // SAFETY: `thrdaddr` is non-null and writable per Win64 contract.
                unsafe { *thrdaddr = tid };
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "_beginthreadex(start={start_address:#x}, arg={arglist:#x}, initflag={initflag:#x}) -> handle={handle:#x}, tid={tid}"
                ));
            }
            handle as usize
        }
        Err(_) => {
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "_beginthreadex(start={start_address:#x}, arg={arglist:#x}, initflag={initflag:#x}) -> 0"
                ));
            }
            set_errno_val(EAGAIN);
            0
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_endthreadex(_retval: u32) {
    // Clean-room return without aborting host test process.
}
}

/// Register `crt-utility`, `crt-locale`, `crt-heap`, and `crt-runtime` exports.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 25] = [
        ("qsort", win64_qsort as *const () as usize),
        ("bsearch", win64_bsearch as *const () as usize),
        ("rand", win64_rand as *const () as usize),
        ("srand", win64_srand as *const () as usize),
        ("rand_s", win64_rand_s as *const () as usize),
        ("strerror", win64_strerror as *const () as usize),
        (
            "_configthreadlocale",
            win64_configthreadlocale as *const () as usize,
        ),
        ("localeconv", win64_localeconv as *const () as usize),
        ("_set_new_mode", win64_set_new_mode as *const () as usize),
        (
            "_set_new_handler",
            win64_set_new_handler as *const () as usize,
        ),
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
        (
            "_execute_onexit_table",
            win64_execute_onexit_table as *const () as usize,
        ),
        (
            "_crt_at_quick_exit",
            win64_crt_at_quick_exit as *const () as usize,
        ),
        ("_invoke_watson", win64_invoke_watson as *const () as usize),
        ("_wassert", win64_wassert as *const () as usize),
        ("_beginthreadex", win64_beginthreadex as *const () as usize),
        ("_endthreadex", win64_endthreadex as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
