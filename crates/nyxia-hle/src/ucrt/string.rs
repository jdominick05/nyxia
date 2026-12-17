//! Clean-room UCRT `api-ms-win-crt-string-*` HLE exports.

use std::cell::Cell;

use crate::exports::ExportRegistry;

use super::{EINVAL, ERANGE, set_errno_val};

thread_local! {
    static STRTOK_STATE: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
}

unsafe fn cstr_len(s: *const u8) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut i = 0usize;
    // SAFETY: caller guarantees NUL-terminated string.
    while unsafe { *s.add(i) } != 0 {
        i += 1;
    }
    i
}

unsafe fn wcstr_len(s: *const u16) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut i = 0usize;
    // SAFETY: caller guarantees NUL-terminated wide string.
    while unsafe { *s.add(i) } != 0 {
        i += 1;
    }
    i
}

unsafe extern "win64" fn win64_strcmp(s1: *const u8, s2: *const u8) -> i32 {
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated strings.
        let a = unsafe { *s1.add(i) };
        let b = unsafe { *s2.add(i) };
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win64_strncmp(s1: *const u8, s2: *const u8, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    for i in 0..n {
        // SAFETY: caller guarantees readable buffers up to NUL or `n`.
        let a = unsafe { *s1.add(i) };
        let b = unsafe { *s2.add(i) };
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
    }
    0
}

unsafe extern "win64" fn win64_stricmp(s1: *const u8, s2: *const u8) -> i32 {
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated strings.
        let a = unsafe { *s1.add(i) }.to_ascii_lowercase();
        let b = unsafe { *s2.add(i) }.to_ascii_lowercase();
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win64_strnicmp(s1: *const u8, s2: *const u8, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    for i in 0..n {
        // SAFETY: caller guarantees readable buffers up to NUL or `n`.
        let a = unsafe { *s1.add(i) }.to_ascii_lowercase();
        let b = unsafe { *s2.add(i) }.to_ascii_lowercase();
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
    }
    0
}

unsafe extern "win64" fn win64_strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    if dst.is_null() || src.is_null() {
        return dst;
    }
    // SAFETY: caller guarantees valid non-overlapping buffers.
    let len = unsafe { cstr_len(src) };
    // SAFETY: `src` has `len + 1` bytes including NUL.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len + 1) };
    dst
}

unsafe extern "win64" fn win64_strcpy_s(dst: *mut u8, dst_size: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `src`.
    let len = unsafe { cstr_len(src) };
    if len + 1 > dst_size {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}

unsafe extern "win64" fn win64_strcat(dst: *mut u8, src: *const u8) -> *mut u8 {
    if dst.is_null() || src.is_null() {
        return dst;
    }
    // SAFETY: caller guarantees valid NUL-terminated buffers.
    let dlen = unsafe { cstr_len(dst) };
    // SAFETY: caller guarantees valid NUL-terminated buffers.
    let slen = unsafe { cstr_len(src) };
    // SAFETY: `dst` has enough room per C contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}

unsafe extern "win64" fn win64_strcat_s(dst: *mut u8, dst_size: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: `dst` is NUL-terminated within `dst_size`.
    let mut dlen = 0usize;
    while dlen < dst_size && unsafe { *dst.add(dlen) } != 0 {
        dlen += 1;
    }
    if dlen >= dst_size {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `src`.
    let slen = unsafe { cstr_len(src) };
    if dlen + slen + 1 > dst_size {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

unsafe extern "win64" fn win64_strncpy(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    if dst.is_null() || src.is_null() || count == 0 {
        return dst;
    }
    let mut i = 0usize;
    while i < count {
        // SAFETY: caller guarantees valid buffers.
        let ch = unsafe { *src.add(i) };
        // SAFETY: `i < count`.
        unsafe { *dst.add(i) = ch };
        i += 1;
        if ch == 0 {
            break;
        }
    }
    while i < count {
        // SAFETY: `i < count`.
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
    dst
}

unsafe extern "win64" fn win64_strncpy_s(
    dst: *mut u8,
    dst_size: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    let truncate = count == usize::MAX;
    // SAFETY: caller guarantees NUL-terminated `src`.
    let slen = unsafe { cstr_len(src) };
    let copy_len = if truncate {
        slen.min(dst_size - 1)
    } else {
        slen.min(count)
    };
    if copy_len + 1 > dst_size {
        // SAFETY: `dst_size >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    // SAFETY: bounds checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, copy_len);
        *dst.add(copy_len) = 0;
    }
    0
}

unsafe extern "win64" fn win64_strncat(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    if dst.is_null() || src.is_null() {
        return dst;
    }
    // SAFETY: caller guarantees NUL-terminated `dst`.
    let dlen = unsafe { cstr_len(dst) };
    let mut i = 0usize;
    while i < count {
        // SAFETY: caller guarantees readable `src`.
        let ch = unsafe { *src.add(i) };
        if ch == 0 {
            break;
        }
        // SAFETY: caller guarantees sufficient `dst` capacity.
        unsafe { *dst.add(dlen + i) = ch };
        i += 1;
    }
    // SAFETY: write trailing NUL.
    unsafe { *dst.add(dlen + i) = 0 };
    dst
}

unsafe extern "win64" fn win64_strcspn(s: *const u8, reject: *const u8) -> usize {
    if s.is_null() {
        return 0;
    }
    if reject.is_null() {
        // SAFETY: caller guarantees NUL-terminated `s`.
        return unsafe { cstr_len(s) };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `s`.
        let ch = unsafe { *s.add(i) };
        if ch == 0 {
            return i;
        }
        let mut j = 0usize;
        loop {
            // SAFETY: caller guarantees NUL-terminated `reject`.
            let r = unsafe { *reject.add(j) };
            if r == 0 {
                break;
            }
            if ch == r {
                return i;
            }
            j += 1;
        }
        i += 1;
    }
}

unsafe extern "win64" fn win64_strpbrk(s: *const u8, accept: *const u8) -> *mut u8 {
    if s.is_null() || accept.is_null() {
        return std::ptr::null_mut();
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `s`.
        let ch = unsafe { *s.add(i) };
        if ch == 0 {
            return std::ptr::null_mut();
        }
        let mut j = 0usize;
        loop {
            // SAFETY: caller guarantees NUL-terminated `accept`.
            let a = unsafe { *accept.add(j) };
            if a == 0 {
                break;
            }
            if ch == a {
                // SAFETY: `s.add(i)` is within `s`.
                return unsafe { s.add(i) }.cast_mut();
            }
            j += 1;
        }
        i += 1;
    }
}

unsafe fn is_delim(ch: u8, delim: *const u8) -> bool {
    let mut j = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `delim`.
        let d = unsafe { *delim.add(j) };
        if d == 0 {
            return false;
        }
        if ch == d {
            return true;
        }
        j += 1;
    }
}

unsafe extern "win64" fn win64_strtok_s(
    str_ptr: *mut u8,
    delim: *const u8,
    context: *mut *mut u8,
) -> *mut u8 {
    if delim.is_null() || context.is_null() {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: `context` is non-null.
    let mut cur = if !str_ptr.is_null() {
        str_ptr
    } else {
        unsafe { *context }
    };
    if cur.is_null() {
        return std::ptr::null_mut();
    }
    // Skip leading delimiters
    // SAFETY: `cur` and `delim` are NUL-terminated.
    while unsafe { *cur } != 0 && unsafe { is_delim(*cur, delim) } {
        // SAFETY: advancing within string.
        cur = unsafe { cur.add(1) };
    }
    // SAFETY: `cur` is within string.
    if unsafe { *cur } == 0 {
        // SAFETY: `context` is valid.
        unsafe { *context = std::ptr::null_mut() };
        return std::ptr::null_mut();
    }
    let token = cur;
    // SAFETY: scan until delimiter or NUL.
    while unsafe { *cur } != 0 && !unsafe { is_delim(*cur, delim) } {
        // SAFETY: advancing within string.
        cur = unsafe { cur.add(1) };
    }
    // SAFETY: `cur` points to NUL or delimiter.
    if unsafe { *cur } != 0 {
        // SAFETY: replace delimiter with NUL and advance context.
        unsafe {
            *cur = 0;
            *context = cur.add(1);
        }
    } else {
        // SAFETY: end of string reached.
        unsafe { *context = std::ptr::null_mut() };
    }
    token
}

unsafe extern "win64" fn win64_strtok(str_ptr: *mut u8, delim: *const u8) -> *mut u8 {
    STRTOK_STATE.with(|cell| {
        let mut ctx = cell.get();
        // SAFETY: `ctx` is a valid local pointer.
        let tok = unsafe { win64_strtok_s(str_ptr, delim, &mut ctx) };
        cell.set(ctx);
        tok
    })
}

unsafe extern "win64" fn win64_wcslen(s: *const u16) -> usize {
    // SAFETY: caller guarantees NUL-terminated wide string.
    unsafe { wcstr_len(s) }
}

unsafe extern "win64" fn win64_wcscmp(s1: *const u16, s2: *const u16) -> i32 {
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated wide strings.
        let a = unsafe { *s1.add(i) };
        let b = unsafe { *s2.add(i) };
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
        i += 1;
    }
}

fn ascii_lower_u16(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) {
        c + 32
    } else {
        c
    }
}

unsafe extern "win64" fn win64_wcsicoll(s1: *const u16, s2: *const u16) -> i32 {
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated wide strings.
        let a = ascii_lower_u16(unsafe { *s1.add(i) });
        let b = ascii_lower_u16(unsafe { *s2.add(i) });
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
        i += 1;
    }
}

unsafe extern "win64" fn win64_wcsnicmp(s1: *const u16, s2: *const u16, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    for i in 0..n {
        // SAFETY: caller guarantees readable buffers up to NUL or `n`.
        let a = ascii_lower_u16(unsafe { *s1.add(i) });
        let b = ascii_lower_u16(unsafe { *s2.add(i) });
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
    }
    0
}

unsafe extern "win64" fn win64_wcscat_s(dst: *mut u16, dst_elems: usize, src: *const u16) -> i32 {
    if dst.is_null() || dst_elems == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        // SAFETY: `dst_elems >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    let mut dlen = 0usize;
    while dlen < dst_elems && unsafe { *dst.add(dlen) } != 0 {
        dlen += 1;
    }
    if dlen >= dst_elems {
        // SAFETY: `dst_elems >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `src`.
    let slen = unsafe { wcstr_len(src) };
    if dlen + slen + 1 > dst_elems {
        // SAFETY: `dst_elems >= 1`.
        unsafe { *dst = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

unsafe extern "win64" fn win64_wcsncpy(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    if dst.is_null() || src.is_null() || count == 0 {
        return dst;
    }
    let mut i = 0usize;
    while i < count {
        // SAFETY: caller guarantees valid buffers.
        let ch = unsafe { *src.add(i) };
        // SAFETY: `i < count`.
        unsafe { *dst.add(i) = ch };
        i += 1;
        if ch == 0 {
            break;
        }
    }
    while i < count {
        // SAFETY: `i < count`.
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
    dst
}

unsafe extern "win64" fn win64_isalnum(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_alphanumeric()))
}

unsafe extern "win64" fn win64_isalpha(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_alphabetic()))
}

unsafe extern "win64" fn win64_isdigit(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_digit()))
}

unsafe extern "win64" fn win64_islower(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_lowercase()))
}

unsafe extern "win64" fn win64_isspace(c: i32) -> i32 {
    i32::from(
        u8::try_from(c).is_ok_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)),
    )
}

unsafe extern "win64" fn win64_isxdigit(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_hexdigit()))
}

unsafe extern "win64" fn win64_tolower(c: i32) -> i32 {
    if let Ok(b) = u8::try_from(c) {
        b.to_ascii_lowercase() as i32
    } else {
        c
    }
}

unsafe extern "win64" fn win64_toupper(c: i32) -> i32 {
    if let Ok(b) = u8::try_from(c) {
        b.to_ascii_uppercase() as i32
    } else {
        c
    }
}

/// Register all 30 `api-ms-win-crt-string-*` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 30] = [
        ("strcmp", win64_strcmp as *const () as usize),
        ("strcpy", win64_strcpy as *const () as usize),
        ("strcpy_s", win64_strcpy_s as *const () as usize),
        ("strcat", win64_strcat as *const () as usize),
        ("strcat_s", win64_strcat_s as *const () as usize),
        ("strncpy", win64_strncpy as *const () as usize),
        ("strncpy_s", win64_strncpy_s as *const () as usize),
        ("strncmp", win64_strncmp as *const () as usize),
        ("strncat", win64_strncat as *const () as usize),
        ("_stricmp", win64_stricmp as *const () as usize),
        ("_strnicmp", win64_strnicmp as *const () as usize),
        ("strcspn", win64_strcspn as *const () as usize),
        ("strpbrk", win64_strpbrk as *const () as usize),
        ("strtok", win64_strtok as *const () as usize),
        ("strtok_s", win64_strtok_s as *const () as usize),
        ("wcslen", win64_wcslen as *const () as usize),
        ("wcscmp", win64_wcscmp as *const () as usize),
        ("wcscoll", win64_wcscmp as *const () as usize),
        ("_wcsicoll", win64_wcsicoll as *const () as usize),
        ("_wcsnicmp", win64_wcsnicmp as *const () as usize),
        ("wcscat_s", win64_wcscat_s as *const () as usize),
        ("wcsncpy", win64_wcsncpy as *const () as usize),
        ("isalnum", win64_isalnum as *const () as usize),
        ("isalpha", win64_isalpha as *const () as usize),
        ("isdigit", win64_isdigit as *const () as usize),
        ("islower", win64_islower as *const () as usize),
        ("isspace", win64_isspace as *const () as usize),
        ("isxdigit", win64_isxdigit as *const () as usize),
        ("tolower", win64_tolower as *const () as usize),
        ("toupper", win64_toupper as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
