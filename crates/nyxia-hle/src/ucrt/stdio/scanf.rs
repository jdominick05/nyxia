//! Clean-room Win64 `va_list` narrow and wide `sscanf` / `swscanf` parsing.

use super::super::{EINVAL, set_errno_val};
use super::{read_cstr, read_wstr};

unsafe fn scan_inputs(input: &str, fmt: &str, mut args: *const usize, default_wide: bool) -> i32 {
    let in_bytes = input.as_bytes();
    let fmt_bytes = fmt.as_bytes();
    let mut ii = 0usize;
    let mut fi = 0usize;
    let mut assigned = 0i32;

    let mut next_arg = || -> usize {
        if args.is_null() {
            return 0;
        }
        // SAFETY: caller provides Win64 `va_list`.
        let v = unsafe { *args };
        // SAFETY: advance to next slot.
        args = unsafe { args.add(1) };
        v
    };

    while fi < fmt_bytes.len() {
        if super::super::convert::is_c_space(fmt_bytes[fi]) {
            while fi < fmt_bytes.len() && super::super::convert::is_c_space(fmt_bytes[fi]) {
                fi += 1;
            }
            while ii < in_bytes.len() && super::super::convert::is_c_space(in_bytes[ii]) {
                ii += 1;
            }
            continue;
        }
        if fmt_bytes[fi] != b'%' {
            if ii >= in_bytes.len() {
                return if assigned == 0 { -1 } else { assigned };
            }
            if in_bytes[ii] == fmt_bytes[fi] {
                ii += 1;
                fi += 1;
                continue;
            }
            break;
        }
        fi += 1;
        if fi < fmt_bytes.len() && fmt_bytes[fi] == b'%' {
            if ii >= in_bytes.len() {
                return if assigned == 0 { -1 } else { assigned };
            }
            if in_bytes[ii] == b'%' {
                ii += 1;
                fi += 1;
                continue;
            }
            break;
        }

        let mut suppress = false;
        if fi < fmt_bytes.len() && fmt_bytes[fi] == b'*' {
            suppress = true;
            fi += 1;
        }
        let mut max_width: Option<usize> = None;
        if fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
            let mut w = 0usize;
            while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
                w = w
                    .saturating_mul(10)
                    .saturating_add((fmt_bytes[fi] - b'0') as usize);
                fi += 1;
            }
            max_width = Some(w);
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ScanIntSize {
            Char,
            Short,
            Int,
            LongLong,
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ScanCharSize {
            Default,
            Narrow,
            Wide,
        }
        let mut int_size = ScanIntSize::Int;
        let mut char_size = ScanCharSize::Default;
        let mut is_long_float = false;
        if fi < fmt_bytes.len() {
            match fmt_bytes[fi] {
                b'l' => {
                    fi += 1;
                    if fi < fmt_bytes.len() && fmt_bytes[fi] == b'l' {
                        int_size = ScanIntSize::LongLong;
                        fi += 1;
                    } else {
                        // On Win64, `long` is 32-bit; for `%lc`/`%ls`/`%l[`, `l` selects wide `u16`;
                        // for floating-point specifiers, `l` selects `f64`.
                        int_size = ScanIntSize::Int;
                        char_size = ScanCharSize::Wide;
                        is_long_float = true;
                    }
                }
                b'L' => {
                    // On Win64 MSVC, `long double` is 64-bit IEEE-754 `f64`.
                    is_long_float = true;
                    fi += 1;
                }
                b'h' => {
                    fi += 1;
                    char_size = ScanCharSize::Narrow;
                    if fi < fmt_bytes.len() && fmt_bytes[fi] == b'h' {
                        int_size = ScanIntSize::Char;
                        fi += 1;
                    } else {
                        int_size = ScanIntSize::Short;
                    }
                }
                b'I' => {
                    if fmt_bytes[fi..].starts_with(b"I64") {
                        int_size = ScanIntSize::LongLong;
                        fi += 3;
                    } else if fmt_bytes[fi..].starts_with(b"I32") {
                        int_size = ScanIntSize::Int;
                        fi += 3;
                    } else {
                        // Bare `%I` is pointer-sized (`size_t` / `ptrdiff_t`).
                        int_size = ScanIntSize::LongLong;
                        fi += 1;
                    }
                }
                b'z' | b't' | b'j' => {
                    int_size = ScanIntSize::LongLong;
                    fi += 1;
                }
                _ => {}
            }
        }
        if fi >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[fi];
        fi += 1;

        match spec {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' => {
                while ii < in_bytes.len() && super::super::convert::is_c_space(in_bytes[ii]) {
                    ii += 1;
                }
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let end = ii
                    .saturating_add(max_width.unwrap_or(usize::MAX))
                    .min(in_bytes.len());
                let mut neg = false;
                if ii < end && (in_bytes[ii] == b'-' || in_bytes[ii] == b'+') {
                    neg = in_bytes[ii] == b'-';
                    ii += 1;
                }
                let has_hex_prefix = ii + 2 < end
                    && in_bytes[ii] == b'0'
                    && (in_bytes[ii + 1] == b'x' || in_bytes[ii + 1] == b'X')
                    && in_bytes[ii + 2].is_ascii_hexdigit();
                let radix = if spec == b'x' || spec == b'X' {
                    if has_hex_prefix {
                        ii += 2;
                    }
                    16
                } else if spec == b'i' {
                    if has_hex_prefix {
                        ii += 2;
                        16
                    } else if ii < end && in_bytes[ii] == b'0' {
                        8
                    } else {
                        10
                    }
                } else if spec == b'o' {
                    8
                } else {
                    10
                };
                let digit_start = ii;
                let mut val: u64 = 0;
                let mut overflow = false;
                while ii < end {
                    let Some(d) = (in_bytes[ii] as char).to_digit(radix) else {
                        break;
                    };
                    match val
                        .checked_mul(radix as u64)
                        .and_then(|v| v.checked_add(d as u64))
                    {
                        Some(next) => val = next,
                        None => overflow = true,
                    }
                    ii += 1;
                }
                if ii == digit_start {
                    break;
                }
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        if matches!(spec, b'u' | b'o' | b'x' | b'X') {
                            let val_u64 = if overflow {
                                u64::MAX
                            } else if neg {
                                val.wrapping_neg()
                            } else {
                                val
                            };
                            match int_size {
                                // SAFETY: caller guarantees writable integer destination.
                                ScanIntSize::Char => unsafe { *(ptr as *mut u8) = val_u64 as u8 },
                                ScanIntSize::Short => unsafe {
                                    *(ptr as *mut u16) = val_u64 as u16;
                                },
                                ScanIntSize::Int => unsafe { *(ptr as *mut u32) = val_u64 as u32 },
                                ScanIntSize::LongLong => unsafe { *(ptr as *mut u64) = val_u64 },
                            }
                        } else {
                            let val_i64 = if overflow {
                                if neg { i64::MIN } else { i64::MAX }
                            } else if neg {
                                val.wrapping_neg() as i64
                            } else {
                                val as i64
                            };
                            match int_size {
                                // SAFETY: caller guarantees writable integer destination.
                                ScanIntSize::Char => unsafe { *(ptr as *mut i8) = val_i64 as i8 },
                                ScanIntSize::Short => unsafe {
                                    *(ptr as *mut i16) = val_i64 as i16;
                                },
                                ScanIntSize::Int => unsafe { *(ptr as *mut i32) = val_i64 as i32 },
                                ScanIntSize::LongLong => unsafe { *(ptr as *mut i64) = val_i64 },
                            }
                        }
                        assigned += 1;
                    }
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                while ii < in_bytes.len() && super::super::convert::is_c_space(in_bytes[ii]) {
                    ii += 1;
                }
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let end = ii
                    .saturating_add(max_width.unwrap_or(usize::MAX))
                    .min(in_bytes.len());
                let Some(parsed) = super::super::convert::parse_c_float(&in_bytes[ii..end]) else {
                    break;
                };
                ii += parsed.consumed;
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        if is_long_float {
                            // SAFETY: caller guarantees writable `f64*`.
                            unsafe { *(ptr as *mut f64) = parsed.value };
                        } else {
                            // SAFETY: caller guarantees writable `f32*`.
                            unsafe { *(ptr as *mut f32) = parsed.value as f32 };
                        }
                        assigned += 1;
                    }
                }
            }
            b'n' => {
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        let count: i64 = if default_wide {
                            input[..ii].encode_utf16().count() as i64
                        } else {
                            ii as i64
                        };
                        match int_size {
                            // SAFETY: caller guarantees writable integer destination.
                            ScanIntSize::Char => unsafe { *(ptr as *mut i8) = count as i8 },
                            ScanIntSize::Short => unsafe { *(ptr as *mut i16) = count as i16 },
                            ScanIntSize::Int => unsafe { *(ptr as *mut i32) = count as i32 },
                            ScanIntSize::LongLong => unsafe { *(ptr as *mut i64) = count },
                        }
                    }
                }
            }
            b'p' => {
                while ii < in_bytes.len() && super::super::convert::is_c_space(in_bytes[ii]) {
                    ii += 1;
                }
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let end = ii
                    .saturating_add(max_width.unwrap_or(usize::MAX))
                    .min(in_bytes.len());
                if ii + 2 < end
                    && in_bytes[ii] == b'0'
                    && (in_bytes[ii + 1] == b'x' || in_bytes[ii + 1] == b'X')
                    && in_bytes[ii + 2].is_ascii_hexdigit()
                {
                    ii += 2;
                }
                let digit_start = ii;
                let mut val: u64 = 0;
                let mut overflow = false;
                while ii < end {
                    let Some(d) = (in_bytes[ii] as char).to_digit(16) else {
                        break;
                    };
                    match val.checked_mul(16).and_then(|v| v.checked_add(d as u64)) {
                        Some(next) => val = next,
                        None => overflow = true,
                    }
                    ii += 1;
                }
                if ii == digit_start {
                    break;
                }
                if overflow {
                    val = u64::MAX;
                }
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        // SAFETY: caller guarantees writable `usize*`.
                        unsafe { *(ptr as *mut usize) = val as usize };
                        assigned += 1;
                    }
                }
            }
            b'[' => {
                let scan_start = fi;
                let (invert, set_start) =
                    if scan_start < fmt_bytes.len() && fmt_bytes[scan_start] == b'^' {
                        (true, scan_start + 1)
                    } else {
                        (false, scan_start)
                    };
                let mut set_chars = Vec::new();
                let mut closed = false;
                let mut first = true;
                for (rel_idx, ch) in fmt[set_start..].char_indices() {
                    if ch == ']' && !first {
                        fi = set_start + rel_idx + 1;
                        closed = true;
                        break;
                    }
                    first = false;
                    set_chars.push(ch);
                }
                if !closed {
                    break;
                }
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                #[derive(Clone, Copy)]
                enum ScanSetItem {
                    Char(char),
                    Range(char, char),
                }
                let mut items = Vec::with_capacity(set_chars.len());
                let mut k = 0usize;
                while k < set_chars.len() {
                    if k + 2 < set_chars.len() && set_chars[k + 1] == '-' {
                        let lo = set_chars[k];
                        let hi = set_chars[k + 2];
                        items.push(ScanSetItem::Range(lo.min(hi), lo.max(hi)));
                        k += 3;
                    } else {
                        items.push(ScanSetItem::Char(set_chars[k]));
                        k += 1;
                    }
                }
                let dest_wide = match char_size {
                    ScanCharSize::Narrow => false,
                    ScanCharSize::Wide => true,
                    ScanCharSize::Default => default_wide,
                };
                let start = ii;
                let limit = max_width.unwrap_or(usize::MAX);
                let mut units_used = 0usize;
                let mut utf16_out = Vec::new();
                for ch in input[start..].chars() {
                    let in_set = items.iter().any(|item| match *item {
                        ScanSetItem::Char(c) => ch == c,
                        ScanSetItem::Range(lo, hi) => ch >= lo && ch <= hi,
                    });
                    let matched = if invert { !in_set } else { in_set };
                    if !matched {
                        break;
                    }
                    if dest_wide {
                        let mut enc = [0u16; 2];
                        let units = ch.encode_utf16(&mut enc);
                        if units_used.saturating_add(units.len()) > limit {
                            break;
                        }
                        units_used += units.len();
                        if !suppress {
                            utf16_out.extend_from_slice(units);
                        }
                    } else {
                        let ch_bytes = ch.len_utf8();
                        if units_used.saturating_add(ch_bytes) > limit {
                            break;
                        }
                        units_used += ch_bytes;
                    }
                    ii += ch.len_utf8();
                }
                if ii == start {
                    break;
                }
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        if dest_wide {
                            let dst = ptr as *mut u16;
                            // SAFETY: caller guarantees writable wide buffer.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    utf16_out.as_ptr(),
                                    dst,
                                    utf16_out.len(),
                                );
                                *dst.add(utf16_out.len()) = 0;
                            }
                        } else {
                            let dst = ptr as *mut u8;
                            let len = ii - start;
                            // SAFETY: caller guarantees writable narrow buffer.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    in_bytes[start..ii].as_ptr(),
                                    dst,
                                    len,
                                );
                                *dst.add(len) = 0;
                            }
                        }
                        assigned += 1;
                    }
                }
            }
            b's' | b'S' => {
                while ii < in_bytes.len() && super::super::convert::is_c_space(in_bytes[ii]) {
                    ii += 1;
                }
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let dest_wide = match char_size {
                    ScanCharSize::Narrow => false,
                    ScanCharSize::Wide => true,
                    ScanCharSize::Default => {
                        if spec == b's' {
                            default_wide
                        } else {
                            !default_wide
                        }
                    }
                };
                let start = ii;
                let limit = max_width.unwrap_or(usize::MAX);
                let mut units_used = 0usize;
                let mut utf16_out = Vec::new();
                for ch in input[start..].chars() {
                    if ch.is_ascii() && super::super::convert::is_c_space(ch as u8) {
                        break;
                    }
                    if dest_wide {
                        let mut enc = [0u16; 2];
                        let units = ch.encode_utf16(&mut enc);
                        if units_used.saturating_add(units.len()) > limit {
                            break;
                        }
                        units_used += units.len();
                        if !suppress {
                            utf16_out.extend_from_slice(units);
                        }
                    } else {
                        let ch_bytes = ch.len_utf8();
                        if units_used.saturating_add(ch_bytes) > limit {
                            break;
                        }
                        units_used += ch_bytes;
                    }
                    ii += ch.len_utf8();
                }
                if ii == start {
                    break;
                }
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        if dest_wide {
                            let dst = ptr as *mut u16;
                            // SAFETY: caller guarantees writable wide buffer.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    utf16_out.as_ptr(),
                                    dst,
                                    utf16_out.len(),
                                );
                                *dst.add(utf16_out.len()) = 0;
                            }
                        } else {
                            let dst = ptr as *mut u8;
                            let len = ii - start;
                            // SAFETY: caller guarantees writable narrow buffer.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    in_bytes[start..ii].as_ptr(),
                                    dst,
                                    len,
                                );
                                *dst.add(len) = 0;
                            }
                        }
                        assigned += 1;
                    }
                }
            }
            b'c' | b'C' => {
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let dest_wide = match char_size {
                    ScanCharSize::Narrow => false,
                    ScanCharSize::Wide => true,
                    ScanCharSize::Default => {
                        if spec == b'c' {
                            default_wide
                        } else {
                            !default_wide
                        }
                    }
                };
                let count = max_width.unwrap_or(1);
                if count == 0 {
                    break;
                }
                let start = ii;
                let mut units_used = 0usize;
                let mut utf16_out = Vec::new();
                for ch in input[start..].chars() {
                    if dest_wide {
                        let mut enc = [0u16; 2];
                        let units = ch.encode_utf16(&mut enc);
                        if units_used.saturating_add(units.len()) > count {
                            break;
                        }
                        units_used += units.len();
                        if !suppress {
                            utf16_out.extend_from_slice(units);
                        }
                    } else {
                        let ch_bytes = ch.len_utf8();
                        if units_used.saturating_add(ch_bytes) > count {
                            break;
                        }
                        units_used += ch_bytes;
                    }
                    ii += ch.len_utf8();
                    if units_used == count {
                        break;
                    }
                }
                if units_used != count {
                    break;
                }
                if !suppress {
                    let ptr = next_arg();
                    if ptr != 0 {
                        if dest_wide {
                            let dst = ptr as *mut u16;
                            // SAFETY: caller guarantees writable wide buffer of at least `count` `u16`s.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    utf16_out.as_ptr(),
                                    dst,
                                    utf16_out.len(),
                                );
                            }
                        } else {
                            let dst = ptr as *mut u8;
                            let len = ii - start;
                            // SAFETY: caller guarantees writable narrow buffer of at least `count` bytes.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    in_bytes[start..ii].as_ptr(),
                                    dst,
                                    len,
                                );
                            }
                        }
                        assigned += 1;
                    }
                }
            }
            _ => break,
        }
    }
    assigned
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vsscanf(
    _options: u64,
    buffer: *const u8,
    buffer_count: usize,
    format: *const u8,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if buffer.is_null() || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `buffer` or `buffer_count`.
    let input = if buffer_count == usize::MAX {
        unsafe { read_cstr(buffer) }
    } else {
        let mut len = 0usize;
        while len < buffer_count && unsafe { *buffer.add(len) } != 0 {
            len += 1;
        }
        let slice = unsafe { std::slice::from_raw_parts(buffer, len) };
        String::from_utf8_lossy(slice).into_owned()
    };
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_cstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    unsafe { scan_inputs(&input, &fmt, arglist, false) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vswscanf(
    _options: u64,
    buffer: *const u16,
    buffer_count: usize,
    format: *const u16,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if buffer.is_null() || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `buffer` or `buffer_count`.
    let input = if buffer_count == usize::MAX {
        unsafe { read_wstr(buffer) }
    } else {
        let mut len = 0usize;
        while len < buffer_count && unsafe { *buffer.add(len) } != 0 {
            len += 1;
        }
        let slice = unsafe { std::slice::from_raw_parts(buffer, len) };
        String::from_utf16_lossy(slice)
    };
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_wstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    unsafe { scan_inputs(&input, &fmt, arglist, true) }
}
}
