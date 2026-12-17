//! Clean-room UCRT `api-ms-win-crt-convert-*` HLE exports.

use crate::exports::ExportRegistry;

use super::{EINVAL, ERANGE, set_errno_val};

fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

unsafe fn read_cstr_bytes<'a>(s: *const u8) -> &'a [u8] {
    if s.is_null() {
        return &[];
    }
    let mut len = 0usize;
    // SAFETY: caller guarantees NUL-terminated string.
    while unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `s` is valid for `len` bytes.
    unsafe { std::slice::from_raw_parts(s, len) }
}

fn parse_unsigned_int(bytes: &[u8], mut base: i32, allow_sign: bool) -> (u64, bool, bool, usize) {
    let mut i = 0usize;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    let mut negative = false;
    if allow_sign && i < bytes.len() {
        if bytes[i] == b'-' {
            negative = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }

    if base != 0 && !(2..=36).contains(&base) {
        return (0, negative, false, 0);
    }

    if base == 0 {
        if i + 1 < bytes.len()
            && bytes[i] == b'0'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit)
        {
            base = 16;
            i += 2;
        } else if i < bytes.len() && bytes[i] == b'0' {
            base = 8;
        } else {
            base = 10;
        }
    } else if base == 16
        && i + 1 < bytes.len()
        && bytes[i] == b'0'
        && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
        && bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit)
    {
        i += 2;
    }

    let radix = base as u64;
    let mut acc: u64 = 0;
    let mut overflow = false;
    let mut any_digit = false;

    while i < bytes.len() {
        let d = match bytes[i] {
            b'0'..=b'9' => (bytes[i] - b'0') as u64,
            b'a'..=b'z' => (bytes[i] - b'a' + 10) as u64,
            b'A'..=b'Z' => (bytes[i] - b'A' + 10) as u64,
            _ => break,
        };
        if d >= radix {
            break;
        }
        any_digit = true;
        if !overflow {
            if let Some(next) = acc.checked_mul(radix).and_then(|v| v.checked_add(d)) {
                acc = next;
            } else {
                overflow = true;
            }
        }
        i += 1;
    }

    let consumed = if any_digit { i } else { 0 };
    (acc, negative, overflow, consumed)
}

unsafe fn set_endptr(nptr: *const u8, endptr: *mut *mut u8, consumed: usize) {
    if !endptr.is_null() {
        let ptr = if nptr.is_null() {
            std::ptr::null_mut()
        } else {
            // SAFETY: `consumed <= strlen(nptr)`.
            unsafe { nptr.add(consumed) }.cast_mut()
        };
        // SAFETY: caller guarantees `endptr` is writable when non-null.
        unsafe { *endptr = ptr };
    }
}

unsafe extern "win64" fn win64_strtoll(nptr: *const u8, endptr: *mut *mut u8, base: i32) -> i64 {
    if nptr.is_null() {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0;
    }
    if base != 0 && !(2..=36).contains(&base) {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated `nptr`.
    let bytes = unsafe { read_cstr_bytes(nptr) };
    let (mag, negative, overflow, consumed) = parse_unsigned_int(bytes, base, true);
    // SAFETY: `consumed <= bytes.len()`.
    unsafe { set_endptr(nptr, endptr, consumed) };
    if overflow {
        set_errno_val(ERANGE);
        return if negative { i64::MIN } else { i64::MAX };
    }
    if negative {
        if mag > (i64::MAX as u64) + 1 {
            set_errno_val(ERANGE);
            i64::MIN
        } else if mag == (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            -(mag as i64)
        }
    } else if mag > i64::MAX as u64 {
        set_errno_val(ERANGE);
        i64::MAX
    } else {
        mag as i64
    }
}

unsafe extern "win64" fn win64_strtoull(nptr: *const u8, endptr: *mut *mut u8, base: i32) -> u64 {
    if nptr.is_null() {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0;
    }
    if base != 0 && !(2..=36).contains(&base) {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated `nptr`.
    let bytes = unsafe { read_cstr_bytes(nptr) };
    let (mag, negative, overflow, consumed) = parse_unsigned_int(bytes, base, true);
    // SAFETY: `consumed <= bytes.len()`.
    unsafe { set_endptr(nptr, endptr, consumed) };
    if overflow {
        set_errno_val(ERANGE);
        return u64::MAX;
    }
    if negative { mag.wrapping_neg() } else { mag }
}

unsafe extern "win64" fn win64_strtol(nptr: *const u8, endptr: *mut *mut u8, base: i32) -> i32 {
    // SAFETY: delegates to `strtoll`.
    let val = unsafe { win64_strtoll(nptr, endptr, base) };
    if val > i32::MAX as i64 {
        set_errno_val(ERANGE);
        i32::MAX
    } else if val < i32::MIN as i64 {
        set_errno_val(ERANGE);
        i32::MIN
    } else {
        val as i32
    }
}

unsafe extern "win64" fn win64_strtoul(nptr: *const u8, endptr: *mut *mut u8, base: i32) -> u32 {
    // SAFETY: delegates to `strtoull`.
    let val = unsafe { win64_strtoull(nptr, endptr, base) };
    if val > u32::MAX as u64 {
        set_errno_val(ERANGE);
        u32::MAX
    } else {
        val as u32
    }
}

unsafe extern "win64" fn win64_atoi(nptr: *const u8) -> i32 {
    // SAFETY: delegates to `strtoll`.
    unsafe { win64_strtoll(nptr, std::ptr::null_mut(), 10) as i32 }
}

unsafe extern "win64" fn win64_atoll(nptr: *const u8) -> i64 {
    // SAFETY: delegates to `strtoll`.
    unsafe { win64_strtoll(nptr, std::ptr::null_mut(), 10) }
}

unsafe extern "win64" fn win64_strtod(nptr: *const u8, endptr: *mut *mut u8) -> f64 {
    if nptr.is_null() {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0.0;
    }
    // SAFETY: caller guarantees NUL-terminated `nptr`.
    let bytes = unsafe { read_cstr_bytes(nptr) };
    let mut i = 0usize;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }

    // Check inf / nan
    let rem = &bytes[i..];
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"inf") {
        let neg = bytes[start] == b'-';
        let adv = if rem.len() >= 8 && rem[..8].eq_ignore_ascii_case(b"infinity") {
            8
        } else {
            3
        };
        // SAFETY: `i + adv <= bytes.len()`.
        unsafe { set_endptr(nptr, endptr, i + adv) };
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"nan") {
        // SAFETY: `i + 3 <= bytes.len()`.
        unsafe { set_endptr(nptr, endptr, i + 3) };
        return f64::NAN;
    }

    let mut has_digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        // SAFETY: no valid number consumed.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0.0;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let exp_start = i;
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut has_exp_digits = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_exp_digits = true;
            i += 1;
        }
        if !has_exp_digits {
            i = exp_start;
        }
    }

    let slice = std::str::from_utf8(&bytes[start..i]).unwrap_or("0");
    let val = slice.parse::<f64>().unwrap_or(0.0);
    if val.is_infinite() {
        set_errno_val(ERANGE);
    }
    // SAFETY: `i <= bytes.len()`.
    unsafe { set_endptr(nptr, endptr, i) };
    val
}

unsafe extern "win64" fn win64_strtof(nptr: *const u8, endptr: *mut *mut u8) -> f32 {
    // SAFETY: delegates to `strtod`.
    let val = unsafe { win64_strtod(nptr, endptr) } as f32;
    if val.is_infinite() {
        set_errno_val(ERANGE);
    }
    val
}

unsafe extern "win64" fn win64_atof(nptr: *const u8) -> f64 {
    // SAFETY: delegates to `strtod`.
    unsafe { win64_strtod(nptr, std::ptr::null_mut()) }
}

unsafe extern "win64" fn win64_itoa(value: i32, buffer: *mut u8, radix: i32) -> *mut u8 {
    if buffer.is_null() || !(2..=36).contains(&radix) {
        set_errno_val(EINVAL);
        return buffer;
    }
    let mut digits = [0u8; 34];
    let mut idx = 0usize;
    let is_neg = value < 0 && radix == 10;
    let mut uval: u32 = if is_neg {
        value.wrapping_neg() as u32
    } else {
        value as u32
    };
    let r = radix as u32;
    loop {
        let d = (uval % r) as u8;
        digits[idx] = if d < 10 { b'0' + d } else { b'a' + (d - 10) };
        idx += 1;
        uval /= r;
        if uval == 0 {
            break;
        }
    }
    let mut out_idx = 0usize;
    if is_neg {
        // SAFETY: caller guarantees buffer is large enough.
        unsafe { *buffer.add(out_idx) = b'-' };
        out_idx += 1;
    }
    while idx > 0 {
        idx -= 1;
        // SAFETY: caller guarantees buffer is large enough.
        unsafe { *buffer.add(out_idx) = digits[idx] };
        out_idx += 1;
    }
    // SAFETY: trailing NUL.
    unsafe { *buffer.add(out_idx) = 0 };
    buffer
}

/// Register all 12 `api-ms-win-crt-convert-*` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 12] = [
        ("atoi", win64_atoi as *const () as usize),
        ("atof", win64_atof as *const () as usize),
        ("atoll", win64_atoll as *const () as usize),
        ("_itoa", win64_itoa as *const () as usize),
        ("strtol", win64_strtol as *const () as usize),
        ("strtoll", win64_strtoll as *const () as usize),
        ("strtoul", win64_strtoul as *const () as usize),
        ("strtoull", win64_strtoull as *const () as usize),
        ("_strtoi64", win64_strtoll as *const () as usize),
        ("_strtoui64", win64_strtoull as *const () as usize),
        ("strtod", win64_strtod as *const () as usize),
        ("strtof", win64_strtof as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
