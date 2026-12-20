//! Clean-room UCRT `api-ms-win-crt-convert-*` HLE exports.

use crate::exports::ExportRegistry;

use super::{EILSEQ, EINVAL, ERANGE, STRUNCATE, set_errno_val};

pub(super) fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

/// Result of parsing a C99/UCRT floating-point prefix from a slice with leading whitespace stripped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ParsedFloat {
    pub(super) value: f64,
    pub(super) consumed: usize,
    pub(super) overflow: bool,
    pub(super) underflow: bool,
}

fn parse_signed_exp(bytes: &[u8]) -> Option<(i128, usize)> {
    let mut i = 0usize;
    let mut neg = false;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    let digit_start = i;
    let mut exp: i128 = 0;
    const EXP_CAP: i128 = 1_000_000_000;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        if exp < EXP_CAP {
            exp = exp * 10 + (bytes[i] - b'0') as i128;
        }
        i += 1;
    }
    if i == digit_start {
        return None;
    }
    Some((if neg { -exp } else { exp }, i))
}

/// Round `(sig + sticky) * 2^exp2` (with `sig != 0`, `sig < 2^60`) to IEEE-754 `f64`.
fn round_binary_to_f64(sig: u64, exp2: i128, sticky: bool, negative: bool) -> (f64, bool, bool) {
    let sign_bit: u64 = if negative { 1u64 << 63 } else { 0 };
    let msb_pos = 63 - sig.leading_zeros();
    let unbiased_exp = exp2 + msb_pos as i128;

    if unbiased_exp > 1023 {
        return (f64::from_bits(sign_bit | (0x7FFu64 << 52)), true, false);
    }

    if unbiased_exp >= -1022 {
        let mut biased_exp = (unbiased_exp + 1023) as u64;
        let shift_signed = msb_pos as i32 - 52;
        let mut mant = if shift_signed <= 0 {
            sig << (-shift_signed)
        } else {
            let shift = shift_signed as u32;
            let mut m = sig >> shift;
            let rem = sig & ((1u64 << shift) - 1);
            let half = 1u64 << (shift - 1);
            if rem > half || (rem == half && (sticky || (m & 1) != 0)) {
                m += 1;
            }
            m
        };
        if mant == (1u64 << 53) {
            mant >>= 1;
            biased_exp += 1;
        }
        if biased_exp >= 0x7FF {
            return (f64::from_bits(sign_bit | (0x7FFu64 << 52)), true, false);
        }
        let bits = sign_bit | (biased_exp << 52) | (mant & ((1u64 << 52) - 1));
        return (f64::from_bits(bits), false, false);
    }

    // Subnormal / underflow range: bit 0 represents 2^-1074.
    let shift: i128 = -1074 - exp2;
    let mant = if shift < 0 {
        sig << (-shift)
    } else if shift > 60 {
        return (f64::from_bits(sign_bit), false, true);
    } else if shift == 0 {
        sig
    } else {
        let s = shift as u32;
        let mut m = sig >> s;
        let rem = sig & ((1u64 << s) - 1);
        let half = 1u64 << (s - 1);
        if rem > half || (rem == half && (sticky || (m & 1) != 0)) {
            m += 1;
        }
        m
    };

    if mant == 0 {
        (f64::from_bits(sign_bit), false, true)
    } else {
        // When `mant == 1 << 52`, `sign_bit | mant` encodes the smallest normal `2^-1022`.
        (f64::from_bits(sign_bit | mant), false, false)
    }
}

fn parse_hex_float_body(bytes: &[u8], negative: bool) -> Option<ParsedFloat> {
    let mut i = 0usize;
    let mut seen_dot = false;
    let mut has_digit = false;
    let mut sig: u64 = 0;
    let mut sticky = false;
    let mut exp2_adj: i128 = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
            continue;
        }
        let Some(d) = (b as char).to_digit(16) else {
            break;
        };
        has_digit = true;
        if seen_dot {
            exp2_adj -= 4;
        }
        if sig < (1u64 << 56) {
            sig = (sig << 4) | (d as u64);
        } else {
            exp2_adj += 4;
            if d != 0 {
                sticky = true;
            }
        }
        i += 1;
    }

    if !has_digit {
        return None;
    }

    let mut parsed_exp: i128 = 0;
    if i < bytes.len()
        && (bytes[i] == b'p' || bytes[i] == b'P')
        && let Some((e, adv)) = parse_signed_exp(&bytes[i + 1..])
    {
        parsed_exp = e;
        i += 1 + adv;
    }

    if sig == 0 {
        return Some(ParsedFloat {
            value: if negative { -0.0 } else { 0.0 },
            consumed: i,
            overflow: false,
            underflow: false,
        });
    }

    let (value, overflow, underflow) =
        round_binary_to_f64(sig, exp2_adj + parsed_exp, sticky, negative);
    Some(ParsedFloat {
        value,
        consumed: i,
        overflow,
        underflow,
    })
}

/// Parse a C99/UCRT floating-point token starting at `bytes[0]` (no leading whitespace skipped).
pub(super) fn parse_c_float(bytes: &[u8]) -> Option<ParsedFloat> {
    let mut i = 0usize;
    let mut negative = false;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            negative = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    if i >= bytes.len() {
        return None;
    }

    let rem = &bytes[i..];
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"inf") {
        let adv = if rem.len() >= 8 && rem[..8].eq_ignore_ascii_case(b"infinity") {
            8
        } else {
            3
        };
        return Some(ParsedFloat {
            value: if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            consumed: i + adv,
            overflow: false,
            underflow: false,
        });
    }

    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"nan") {
        let mut adv = 3;
        if rem.len() > 3 && rem[3] == b'(' {
            let mut j = 4usize;
            while j < rem.len() && (rem[j].is_ascii_alphanumeric() || rem[j] == b'_') {
                j += 1;
            }
            if j < rem.len() && rem[j] == b')' {
                adv = j + 1;
            }
        }
        let val = if negative {
            f64::from_bits(f64::NAN.to_bits() | (1u64 << 63))
        } else {
            f64::NAN
        };
        return Some(ParsedFloat {
            value: val,
            consumed: i + adv,
            overflow: false,
            underflow: false,
        });
    }

    if i + 1 < bytes.len()
        && bytes[i] == b'0'
        && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
        && let Some(hex_parsed) = parse_hex_float_body(&bytes[i + 2..], negative)
    {
        return Some(ParsedFloat {
            value: hex_parsed.value,
            consumed: i + 2 + hex_parsed.consumed,
            overflow: hex_parsed.overflow,
            underflow: hex_parsed.underflow,
        });
    }

    let mut has_digits = false;
    let mut has_nonzero = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        if bytes[i] != b'0' {
            has_nonzero = true;
        }
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            if bytes[i] != b'0' {
                has_nonzero = true;
            }
            i += 1;
        }
    }
    if !has_digits {
        return None;
    }

    if i < bytes.len()
        && (bytes[i] == b'e' || bytes[i] == b'E')
        && let Some((_, adv)) = parse_signed_exp(&bytes[i + 1..])
    {
        i += 1 + adv;
    }

    let slice = std::str::from_utf8(&bytes[..i]).unwrap_or("0");
    let val = slice.parse::<f64>().unwrap_or(0.0);
    let overflow = val.is_infinite();
    let underflow = has_nonzero && val == 0.0;
    Some(ParsedFloat {
        value: val,
        consumed: i,
        overflow,
        underflow,
    })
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

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atoi(nptr: *const u8) -> i32 {
    // SAFETY: delegates to `strtoll`.
    unsafe { win64_strtoll(nptr, std::ptr::null_mut(), 10) as i32 }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atoll(nptr: *const u8) -> i64 {
    // SAFETY: delegates to `strtoll`.
    unsafe { win64_strtoll(nptr, std::ptr::null_mut(), 10) }
}
}

nyxia_guest_fn! {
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
    let Some(parsed) = parse_c_float(&bytes[i..]) else {
        // SAFETY: no valid number consumed.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0.0;
    };
    if parsed.overflow || parsed.underflow {
        set_errno_val(ERANGE);
    }
    // SAFETY: `i + parsed.consumed <= bytes.len()`.
    unsafe { set_endptr(nptr, endptr, i + parsed.consumed) };
    parsed.value
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_strtof(nptr: *const u8, endptr: *mut *mut u8) -> f32 {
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
    let Some(parsed) = parse_c_float(&bytes[i..]) else {
        // SAFETY: no valid number consumed.
        unsafe { set_endptr(nptr, endptr, 0) };
        return 0.0;
    };
    let val = parsed.value as f32;
    let overflow = parsed.overflow || (parsed.value.is_finite() && val.is_infinite());
    let underflow = parsed.underflow || (parsed.value != 0.0 && val == 0.0);
    if overflow || underflow {
        set_errno_val(ERANGE);
    }
    // SAFETY: `i + parsed.consumed <= bytes.len()`.
    unsafe { set_endptr(nptr, endptr, i + parsed.consumed) };
    val
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atof(nptr: *const u8) -> f64 {
    // SAFETY: delegates to `strtod`.
    unsafe { win64_strtod(nptr, std::ptr::null_mut()) }
}
}

nyxia_guest_fn! {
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
}

unsafe fn read_wstr_units<'a>(s: *const u16) -> &'a [u16] {
    if s.is_null() {
        return &[];
    }
    let mut len = 0usize;
    // SAFETY: caller guarantees NUL-terminated wide string.
    while unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `s` is valid for `len` `u16` elements.
    unsafe { std::slice::from_raw_parts(s, len) }
}

unsafe fn set_wendptr(nptr: *const u16, endptr: *mut *mut u16, consumed: usize) {
    if !endptr.is_null() {
        let ptr = if nptr.is_null() {
            std::ptr::null_mut()
        } else {
            // SAFETY: `consumed <= wcslen(nptr)`.
            unsafe { nptr.add(consumed) }.cast_mut()
        };
        // SAFETY: caller guarantees `endptr` is writable when non-null.
        unsafe { *endptr = ptr };
    }
}

fn parse_unsigned_wide(units: &[u16], mut base: i32, allow_sign: bool) -> (u64, bool, bool, usize) {
    let mut i = 0usize;
    while i < units.len() && units[i] <= 0x7F && is_c_space(units[i] as u8) {
        i += 1;
    }
    let mut negative = false;
    if allow_sign && i < units.len() {
        if units[i] == b'-' as u16 {
            negative = true;
            i += 1;
        } else if units[i] == b'+' as u16 {
            i += 1;
        }
    }

    if base != 0 && !(2..=36).contains(&base) {
        return (0, negative, false, 0);
    }

    let is_w_hex = |u: u16| u <= 0x7F && (u as u8).is_ascii_hexdigit();
    if base == 0 {
        if i + 1 < units.len()
            && units[i] == b'0' as u16
            && (units[i + 1] == b'x' as u16 || units[i + 1] == b'X' as u16)
            && units.get(i + 2).copied().is_some_and(is_w_hex)
        {
            base = 16;
            i += 2;
        } else if i < units.len() && units[i] == b'0' as u16 {
            base = 8;
        } else {
            base = 10;
        }
    } else if base == 16
        && i + 1 < units.len()
        && units[i] == b'0' as u16
        && (units[i + 1] == b'x' as u16 || units[i + 1] == b'X' as u16)
        && units.get(i + 2).copied().is_some_and(is_w_hex)
    {
        i += 2;
    }

    let radix = base as u64;
    let mut acc: u64 = 0;
    let mut overflow = false;
    let mut any_digit = false;

    while i < units.len() {
        let u = units[i];
        if u > 0x7F {
            break;
        }
        let b = u as u8;
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'z' => (b - b'a' + 10) as u64,
            b'A'..=b'Z' => (b - b'A' + 10) as u64,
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

nyxia_guest_fn! {
unsafe extern "win64" fn win64_atol(nptr: *const u8) -> i32 {
    // SAFETY: on Win64 `long` is 32-bit; delegates to `strtol`.
    unsafe { win64_strtol(nptr, std::ptr::null_mut(), 10) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcstoull(nptr: *const u16, endptr: *mut *mut u16, base: i32) -> u64 {
    if nptr.is_null() {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_wendptr(nptr, endptr, 0) };
        return 0;
    }
    if base != 0 && !(2..=36).contains(&base) {
        set_errno_val(EINVAL);
        // SAFETY: `endptr` checked inside.
        unsafe { set_wendptr(nptr, endptr, 0) };
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated `nptr`.
    let units = unsafe { read_wstr_units(nptr) };
    let (mag, negative, overflow, consumed) = parse_unsigned_wide(units, base, true);
    // SAFETY: `consumed <= units.len()`.
    unsafe { set_wendptr(nptr, endptr, consumed) };
    if overflow {
        set_errno_val(ERANGE);
        return u64::MAX;
    }
    if negative { mag.wrapping_neg() } else { mag }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcstoul(nptr: *const u16, endptr: *mut *mut u16, base: i32) -> u32 {
    // SAFETY: delegates to `wcstoull`.
    let val = unsafe { win64_wcstoull(nptr, endptr, base) };
    if val > u32::MAX as u64 {
        set_errno_val(ERANGE);
        u32::MAX
    } else {
        val as u32
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wtoi(str_ptr: *const u16) -> i32 {
    if str_ptr.is_null() {
        set_errno_val(EINVAL);
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated `str_ptr`.
    let units = unsafe { read_wstr_units(str_ptr) };
    let (mag, negative, overflow, _) = parse_unsigned_wide(units, 10, true);
    if overflow {
        return if negative { i32::MIN } else { i32::MAX };
    }
    if negative {
        if mag > (i32::MAX as u64) + 1 {
            i32::MIN
        } else {
            (mag as i64).wrapping_neg() as i32
        }
    } else if mag > i32::MAX as u64 {
        i32::MAX
    } else {
        mag as i32
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_itow_s(
    value: i32,
    buffer: *mut u16,
    size_in_words: usize,
    radix: i32,
) -> i32 {
    if buffer.is_null() || size_in_words == 0 {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        // SAFETY: `size_in_words > 0`.
        unsafe { *buffer = 0 };
        set_errno_val(EINVAL);
        return EINVAL;
    }
    let mut digits = [0u16; 34];
    let mut idx = 0usize;
    let is_neg = value < 0 && radix == 10;
    let mut uval: u32 = if is_neg {
        value.wrapping_neg() as u32
    } else {
        value as u32
    };
    let r = radix as u32;
    loop {
        let d = (uval % r) as u16;
        digits[idx] = if d < 10 {
            b'0' as u16 + d
        } else {
            b'a' as u16 + (d - 10)
        };
        idx += 1;
        uval /= r;
        if uval == 0 {
            break;
        }
    }
    let needed = idx + usize::from(is_neg) + 1;
    if needed > size_in_words {
        // SAFETY: `size_in_words > 0`.
        unsafe { *buffer = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    let mut out_idx = 0usize;
    if is_neg {
        // SAFETY: `out_idx < size_in_words`.
        unsafe { *buffer.add(out_idx) = b'-' as u16 };
        out_idx += 1;
    }
    while idx > 0 {
        idx -= 1;
        // SAFETY: `out_idx < size_in_words`.
        unsafe { *buffer.add(out_idx) = digits[idx] };
        out_idx += 1;
    }
    // SAFETY: `out_idx < size_in_words`.
    unsafe { *buffer.add(out_idx) = 0 };
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_btowc(c: i32) -> u16 {
    if !(0..=0xFF).contains(&c) {
        0xFFFF // WEOF
    } else {
        c as u16
    }
}
}

fn utf16_to_utf8_bytes(units: &[u16]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(units.len());
    for decoded in char::decode_utf16(units.iter().copied()) {
        let Ok(ch) = decoded else {
            return None;
        };
        let mut buf = [0u8; 4];
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    }
    Some(out)
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcstombs(mbstr: *mut u8, wcstr: *const u16, count: usize) -> usize {
    if wcstr.is_null() {
        set_errno_val(EINVAL);
        return usize::MAX;
    }
    // SAFETY: caller guarantees NUL-terminated `wcstr`.
    let units = unsafe { read_wstr_units(wcstr) };
    let Some(utf8) = utf16_to_utf8_bytes(units) else {
        set_errno_val(EILSEQ);
        return usize::MAX;
    };
    if mbstr.is_null() {
        return utf8.len();
    }
    let copy_len = utf8.len().min(count);
    if copy_len > 0 {
        // SAFETY: `mbstr` has at least `count` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(utf8.as_ptr(), mbstr, copy_len) };
    }
    if copy_len < count {
        // SAFETY: `copy_len < count`, so `mbstr.add(copy_len)` is within buffer.
        unsafe { *mbstr.add(copy_len) = 0 };
    }
    copy_len
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wcstombs_s(
    p_return_value: *mut usize,
    mbstr: *mut u8,
    size_in_bytes: usize,
    wcstr: *const u16,
    count: usize,
) -> i32 {
    if !p_return_value.is_null() {
        // SAFETY: `p_return_value` is non-null.
        unsafe { *p_return_value = 0 };
    }
    if wcstr.is_null()
        || (mbstr.is_null() && size_in_bytes > 0)
        || (!mbstr.is_null() && size_in_bytes == 0)
    {
        if !mbstr.is_null() && size_in_bytes > 0 {
            // SAFETY: `size_in_bytes > 0`.
            unsafe { *mbstr = 0 };
        }
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `wcstr`.
    let units = unsafe { read_wstr_units(wcstr) };
    let Some(utf8) = utf16_to_utf8_bytes(units) else {
        if !mbstr.is_null() && size_in_bytes > 0 {
            // SAFETY: `size_in_bytes > 0`.
            unsafe { *mbstr = 0 };
        }
        set_errno_val(EILSEQ);
        return EILSEQ;
    };

    if mbstr.is_null() {
        if !p_return_value.is_null() {
            // SAFETY: `p_return_value` is non-null.
            unsafe { *p_return_value = utf8.len() + 1 };
        }
        return 0;
    }

    const TRUNCATE: usize = usize::MAX;
    if count == TRUNCATE {
        let mut copy_len = utf8.len().min(size_in_bytes - 1);
        while copy_len > 0 && copy_len < utf8.len() && (utf8[copy_len] & 0xC0) == 0x80 {
            copy_len -= 1;
        }
        if copy_len > 0 {
            // SAFETY: `copy_len < size_in_bytes`.
            unsafe { std::ptr::copy_nonoverlapping(utf8.as_ptr(), mbstr, copy_len) };
        }
        // SAFETY: `copy_len < size_in_bytes`.
        unsafe { *mbstr.add(copy_len) = 0 };
        if !p_return_value.is_null() {
            // SAFETY: `p_return_value` is non-null.
            unsafe { *p_return_value = copy_len + 1 };
        }
        if utf8.len() >= size_in_bytes {
            return STRUNCATE;
        }
        return 0;
    }

    let copy_len = count.min(utf8.len());
    if copy_len >= size_in_bytes {
        // SAFETY: `size_in_bytes > 0`.
        unsafe { *mbstr = 0 };
        set_errno_val(ERANGE);
        return ERANGE;
    }
    if copy_len > 0 {
        // SAFETY: `copy_len < size_in_bytes`.
        unsafe { std::ptr::copy_nonoverlapping(utf8.as_ptr(), mbstr, copy_len) };
    }
    // SAFETY: `copy_len < size_in_bytes`.
    unsafe { *mbstr.add(copy_len) = 0 };
    if !p_return_value.is_null() {
        // SAFETY: `p_return_value` is non-null.
        unsafe { *p_return_value = copy_len + 1 };
    }
    0
}
}

/// Register all 20 `api-ms-win-crt-convert-*` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 20] = [
        ("atoi", win64_atoi as *const () as usize),
        ("atol", win64_atol as *const () as usize),
        ("atof", win64_atof as *const () as usize),
        ("atoll", win64_atoll as *const () as usize),
        ("_itoa", win64_itoa as *const () as usize),
        ("_itow_s", win64_itow_s as *const () as usize),
        ("_wtoi", win64_wtoi as *const () as usize),
        ("btowc", win64_btowc as *const () as usize),
        ("strtol", win64_strtol as *const () as usize),
        ("strtoll", win64_strtoll as *const () as usize),
        ("strtoul", win64_strtoul as *const () as usize),
        ("strtoull", win64_strtoull as *const () as usize),
        ("_strtoi64", win64_strtoll as *const () as usize),
        ("_strtoui64", win64_strtoull as *const () as usize),
        ("strtod", win64_strtod as *const () as usize),
        ("strtof", win64_strtof as *const () as usize),
        ("wcstombs", win64_wcstombs as *const () as usize),
        ("wcstombs_s", win64_wcstombs_s as *const () as usize),
        ("wcstoul", win64_wcstoul as *const () as usize),
        ("wcstoull", win64_wcstoull as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
