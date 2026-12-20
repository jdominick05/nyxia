//! Clean-room UCRT `api-ms-win-crt-string-*` HLE exports.

use std::cell::Cell;

use crate::exports::ExportRegistry;
use crate::kernel::abi::win64_crt_malloc;

use super::{EINVAL, ENOMEM, ERANGE, STRUNCATE, set_errno_val};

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

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_strtok(str_ptr: *mut u8, delim: *const u8) -> *mut u8 {
    STRTOK_STATE.with(|cell| {
        let mut ctx = cell.get();
        // SAFETY: `ctx` is a valid local pointer.
        let tok = unsafe { win64_strtok_s(str_ptr, delim, &mut ctx) };
        cell.set(ctx);
        tok
    })
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcslen(s: *const u16) -> usize {
    // SAFETY: caller guarantees NUL-terminated wide string.
    unsafe { wcstr_len(s) }
}
}

nyxia_guest_fn! {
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
}

fn ascii_lower_u16(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) {
        c + 32
    } else {
        c
    }
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isalnum(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_alphanumeric()))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isalpha(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_alphabetic()))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isdigit(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_digit()))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_islower(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_lowercase()))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isspace(c: i32) -> i32 {
    i32::from(
        u8::try_from(c).is_ok_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)),
    )
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isxdigit(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_hexdigit()))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_tolower(c: i32) -> i32 {
    if let Ok(b) = u8::try_from(c) {
        b.to_ascii_lowercase() as i32
    } else {
        c
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_toupper(c: i32) -> i32 {
    if let Ok(b) = u8::try_from(c) {
        b.to_ascii_uppercase() as i32
    } else {
        c
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_isupper(c: i32) -> i32 {
    i32::from(u8::try_from(c).is_ok_and(|b| b.is_ascii_uppercase()))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_iswalnum(c: u16) -> i32 {
    i32::from(c <= 0x7F && (c as u8).is_ascii_alphanumeric())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_iswdigit(c: u16) -> i32 {
    i32::from(c <= 0x7F && (c as u8).is_ascii_digit())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_iswspace(c: u16) -> i32 {
    i32::from(matches!(c, 0x20 | 0x09..=0x0D))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_iswxdigit(c: u16) -> i32 {
    i32::from(c <= 0x7F && (c as u8).is_ascii_hexdigit())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_strncnt(str_ptr: *const u8, count: usize) -> usize {
    if str_ptr.is_null() {
        return 0;
    }
    let mut len = 0usize;
    while len < count && unsafe { *str_ptr.add(len) } != 0 {
        len += 1;
    }
    len
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_strspn(str_ptr: *const u8, control: *const u8) -> usize {
    if str_ptr.is_null() || control.is_null() {
        return 0;
    }
    let mut set = [false; 256];
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `control`.
        let c = unsafe { *control.add(i) };
        if c == 0 {
            break;
        }
        set[c as usize] = true;
        i += 1;
    }
    let mut len = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `str_ptr`.
        let b = unsafe { *str_ptr.add(len) };
        if b == 0 || !set[b as usize] {
            return len;
        }
        len += 1;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcsnlen(s: *const u16, maxlen: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut len = 0usize;
    while len < maxlen && unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    len
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcsdup(str_source: *const u16) -> *mut u16 {
    if str_source.is_null() {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: caller guarantees NUL-terminated `str_source`.
    let len = unsafe { wcstr_len(str_source) };
    let byte_len = (len + 1).saturating_mul(std::mem::size_of::<u16>());
    let dst = win64_crt_malloc(byte_len) as *mut u16;
    if dst.is_null() {
        set_errno_val(ENOMEM);
        return std::ptr::null_mut();
    }
    // SAFETY: `dst` has `len + 1` writable `u16` elements.
    unsafe { std::ptr::copy_nonoverlapping(str_source, dst, len + 1) };
    dst
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcsncmp(s1: *const u16, s2: *const u16, count: usize) -> i32 {
    if count == 0 {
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
    for i in 0..count {
        // SAFETY: caller guarantees readable wide buffers up to NUL or `count`.
        let a = unsafe { *s1.add(i) };
        // SAFETY: caller guarantees readable wide buffers up to NUL or `count`.
        let b = unsafe { *s2.add(i) };
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
    }
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcscpy_s(dest: *mut u16, dest_sz: usize, src: *const u16) -> i32 {
    if dest.is_null() || dest_sz == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        // SAFETY: `dest_sz > 0`.
        unsafe { *dest = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `src`.
    let src_len = unsafe { wcstr_len(src) };
    if src_len >= dest_sz {
        // SAFETY: `dest_sz > 0`.
        unsafe { *dest = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    // SAFETY: `src_len + 1 <= dest_sz`.
    unsafe { std::ptr::copy_nonoverlapping(src, dest, src_len + 1) };
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcsncpy_s(
    dest: *mut u16,
    dest_sz: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dest.is_null() || dest_sz == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        // SAFETY: `dest_sz > 0`.
        unsafe { *dest = 0 };
        return 0;
    }
    if src.is_null() {
        // SAFETY: `dest_sz > 0`.
        unsafe { *dest = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    const TRUNCATE: usize = usize::MAX;
    if count == TRUNCATE {
        let mut i = 0usize;
        while i < dest_sz - 1 {
            // SAFETY: caller guarantees readable `src`.
            let u = unsafe { *src.add(i) };
            // SAFETY: `i < dest_sz - 1`.
            unsafe { *dest.add(i) = u };
            if u == 0 {
                return 0;
            }
            i += 1;
        }
        // SAFETY: `dest_sz - 1 < dest_sz`.
        unsafe { *dest.add(dest_sz - 1) = 0 };
        // SAFETY: check if `src` also ended right at `dest_sz - 1`.
        if unsafe { *src.add(dest_sz - 1) } == 0 {
            0
        } else {
            STRUNCATE
        }
    } else {
        // SAFETY: `src` is non-null.
        let copy_len = unsafe { win64_wcsnlen(src, count) };
        if copy_len >= dest_sz {
            // SAFETY: `dest_sz > 0`.
            unsafe { *dest = 0 };
            set_errno_val(ERANGE);
            return ERANGE;
        }
        if copy_len > 0 {
            // SAFETY: `copy_len < dest_sz`.
            unsafe { std::ptr::copy_nonoverlapping(src, dest, copy_len) };
        }
        // SAFETY: `copy_len < dest_sz`.
        unsafe { *dest.add(copy_len) = 0 };
        0
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcsncat_s(
    dest: *mut u16,
    dest_sz: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dest.is_null() || dest_sz == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if count != 0 && src.is_null() {
        // SAFETY: `dest_sz > 0`.
        unsafe { *dest = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: `dest` has `dest_sz` elements.
    let dest_len = unsafe { win64_wcsnlen(dest, dest_sz) };
    if dest_len == dest_sz {
        // SAFETY: `dest_sz > 0`.
        unsafe { *dest = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if count == 0 {
        return 0;
    }
    let avail = dest_sz - dest_len - 1;
    const TRUNCATE: usize = usize::MAX;
    if count == TRUNCATE {
        // SAFETY: `src` is non-null.
        let src_len = unsafe { wcstr_len(src) };
        let copy_len = src_len.min(avail);
        if copy_len > 0 {
            // SAFETY: `dest_len + copy_len < dest_sz`.
            unsafe { std::ptr::copy_nonoverlapping(src, dest.add(dest_len), copy_len) };
        }
        // SAFETY: `dest_len + copy_len < dest_sz`.
        unsafe { *dest.add(dest_len + copy_len) = 0 };
        if src_len > avail { STRUNCATE } else { 0 }
    } else {
        // SAFETY: `src` is non-null.
        let copy_len = unsafe { win64_wcsnlen(src, count) };
        if copy_len > avail {
            // SAFETY: `dest_sz > 0`.
            unsafe { *dest = 0 };
            set_errno_val(ERANGE);
            return ERANGE;
        }
        if copy_len > 0 {
            // SAFETY: `dest_len + copy_len < dest_sz`.
            unsafe { std::ptr::copy_nonoverlapping(src, dest.add(dest_len), copy_len) };
        }
        // SAFETY: `dest_len + copy_len < dest_sz`.
        unsafe { *dest.add(dest_len + copy_len) = 0 };
        0
    }
}
}

unsafe fn is_w_delim(ch: u16, delimit: *const u16) -> bool {
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated `delimit`.
        let d = unsafe { *delimit.add(i) };
        if d == 0 {
            return false;
        }
        if ch == d {
            return true;
        }
        i += 1;
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcstok_s(
    str_ptr: *mut u16,
    delimit: *const u16,
    context: *mut *mut u16,
) -> *mut u16 {
    if delimit.is_null() || context.is_null() {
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
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: `cur` and `delimit` are NUL-terminated.
    while unsafe { *cur != 0 && is_w_delim(*cur, delimit) } {
        // SAFETY: advancing within NUL-terminated string.
        cur = unsafe { cur.add(1) };
    }
    // SAFETY: `cur` is valid.
    if unsafe { *cur } == 0 {
        // SAFETY: `context` is non-null.
        unsafe { *context = cur };
        return std::ptr::null_mut();
    }
    let token = cur;
    // SAFETY: `cur` and `delimit` are NUL-terminated.
    while unsafe { *cur != 0 && !is_w_delim(*cur, delimit) } {
        // SAFETY: advancing within NUL-terminated string.
        cur = unsafe { cur.add(1) };
    }
    // SAFETY: `cur` is valid.
    if unsafe { *cur } != 0 {
        // SAFETY: `cur` is writable and non-NUL.
        unsafe {
            *cur = 0;
            *context = cur.add(1);
        }
    } else {
        // SAFETY: `context` is non-null.
        unsafe { *context = cur };
    }
    token
}
}

/// Register all 44 `api-ms-win-crt-string-*` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 44] = [
        ("strcmp", win64_strcmp as *const () as usize),
        ("strcpy", win64_strcpy as *const () as usize),
        ("strcpy_s", win64_strcpy_s as *const () as usize),
        ("strcat", win64_strcat as *const () as usize),
        ("strcat_s", win64_strcat_s as *const () as usize),
        ("strncpy", win64_strncpy as *const () as usize),
        ("strncpy_s", win64_strncpy_s as *const () as usize),
        ("__strncnt", win64_strncnt as *const () as usize),
        ("strncmp", win64_strncmp as *const () as usize),
        ("strncat", win64_strncat as *const () as usize),
        ("_stricmp", win64_stricmp as *const () as usize),
        ("_strnicmp", win64_strnicmp as *const () as usize),
        ("strspn", win64_strspn as *const () as usize),
        ("strcspn", win64_strcspn as *const () as usize),
        ("strpbrk", win64_strpbrk as *const () as usize),
        ("strtok", win64_strtok as *const () as usize),
        ("strtok_s", win64_strtok_s as *const () as usize),
        ("_wcsdup", win64_wcsdup as *const () as usize),
        ("wcslen", win64_wcslen as *const () as usize),
        ("wcsnlen", win64_wcsnlen as *const () as usize),
        ("wcscmp", win64_wcscmp as *const () as usize),
        ("wcsncmp", win64_wcsncmp as *const () as usize),
        ("wcscoll", win64_wcscmp as *const () as usize),
        ("_wcsicoll", win64_wcsicoll as *const () as usize),
        ("_wcsnicmp", win64_wcsnicmp as *const () as usize),
        ("wcscpy_s", win64_wcscpy_s as *const () as usize),
        ("wcsncpy_s", win64_wcsncpy_s as *const () as usize),
        ("wcscat_s", win64_wcscat_s as *const () as usize),
        ("wcsncat_s", win64_wcsncat_s as *const () as usize),
        ("wcsncpy", win64_wcsncpy as *const () as usize),
        ("wcstok_s", win64_wcstok_s as *const () as usize),
        ("isalnum", win64_isalnum as *const () as usize),
        ("isalpha", win64_isalpha as *const () as usize),
        ("isdigit", win64_isdigit as *const () as usize),
        ("islower", win64_islower as *const () as usize),
        ("isupper", win64_isupper as *const () as usize),
        ("isspace", win64_isspace as *const () as usize),
        ("isxdigit", win64_isxdigit as *const () as usize),
        ("iswalnum", win64_iswalnum as *const () as usize),
        ("iswdigit", win64_iswdigit as *const () as usize),
        ("iswspace", win64_iswspace as *const () as usize),
        ("iswxdigit", win64_iswxdigit as *const () as usize),
        ("tolower", win64_tolower as *const () as usize),
        ("toupper", win64_toupper as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
