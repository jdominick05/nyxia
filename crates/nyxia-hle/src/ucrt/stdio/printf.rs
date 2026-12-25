//! Clean-room Win64 `va_list` narrow and wide `printf` / `sprintf` / `snprintf` formatting.

use super::super::{EINVAL, ERANGE, set_errno_val};
use super::streams::win64_fwrite;
use super::{CrtFile, read_cstr, read_wstr};

fn truncate_utf8_safe(s: &str, max_bytes: usize) -> String {
    if max_bytes >= s.len() {
        return s.to_string();
    }
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    s[..end].to_string()
}

fn format_exp_2digit(val: f64, prec: usize, upper: bool, alt_form: bool) -> String {
    let raw = if upper {
        format!("{val:.prec$E}")
    } else {
        format!("{val:.prec$e}")
    };
    let e_ch = if upper { 'E' } else { 'e' };
    if let Some((mant, exp_str)) = raw.split_once(e_ch) {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let mut mant_s = mant.to_string();
        if alt_form && !mant_s.contains('.') {
            mant_s.push('.');
        }
        if exp < 0 {
            format!("{mant_s}{e_ch}-{:02}", exp.unsigned_abs())
        } else {
            format!("{mant_s}{e_ch}+{exp:02}")
        }
    } else {
        raw
    }
}

fn strip_trailing_zeros_decimal(s: &mut String, keep_dot: bool) {
    if let Some(dot_idx) = s.find('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if !keep_dot && s.len() == dot_idx + 1 {
            s.pop();
        }
    }
}

fn format_float_c(abs_val: f64, spec: u8, prec: usize, alt_form: bool) -> String {
    match spec {
        b'f' | b'F' => {
            let mut s = format!("{abs_val:.prec$}");
            if alt_form && !s.contains('.') {
                s.push('.');
            }
            s
        }
        b'e' | b'E' => format_exp_2digit(abs_val, prec, spec == b'E', alt_form),
        b'g' | b'G' => {
            let p = prec.max(1);
            let exp = if abs_val == 0.0 {
                0
            } else {
                abs_val.log10().floor() as i32
            };
            if exp < -4 || exp >= p as i32 {
                let mut s = format_exp_2digit(abs_val, p - 1, spec == b'G', alt_form);
                if !alt_form {
                    let e_ch = if spec == b'G' { 'E' } else { 'e' };
                    if let Some((mant, exp_part)) = s.split_once(e_ch) {
                        let mut m = mant.to_string();
                        strip_trailing_zeros_decimal(&mut m, false);
                        s = format!("{m}{e_ch}{exp_part}");
                    }
                }
                s
            } else {
                let frac_prec = ((p as i32) - 1 - exp).max(0) as usize;
                let mut s = format!("{abs_val:.frac_prec$}");
                if alt_form && !s.contains('.') {
                    s.push('.');
                }
                if !alt_form {
                    strip_trailing_zeros_decimal(&mut s, false);
                }
                s
            }
        }
        b'a' | b'A' => {
            let bits = abs_val.to_bits();
            let mant = bits & ((1u64 << 52) - 1);
            let exp_bits = ((bits >> 52) & 0x7FF) as i32;
            let (lead, exp) = if exp_bits == 0 {
                if mant == 0 { (0, 0) } else { (0, -1022) }
            } else {
                (1, exp_bits - 1023)
            };
            let upper = spec == b'A';
            let mut hex_frac = format!("{mant:013x}");
            while hex_frac.ends_with('0') && hex_frac.len() > 1 {
                hex_frac.pop();
            }
            if upper {
                hex_frac = hex_frac.to_ascii_uppercase();
            }
            let p_ch = if upper { 'P' } else { 'p' };
            let x_prefix = if upper { "0X" } else { "0x" };
            let sign_c = if exp < 0 { '-' } else { '+' };
            format!(
                "{x_prefix}{lead}.{hex_frac}{p_ch}{sign_c}{}",
                exp.unsigned_abs()
            )
        }
        _ => format!("{abs_val:.prec$}"),
    }
}

unsafe fn format_printf_args(fmt: &str, mut args: *const usize) -> String {
    let bytes = fmt.as_bytes();
    let mut out = String::new();
    let mut i = 0usize;

    let mut next_arg = || -> usize {
        if args.is_null() {
            return 0;
        }
        // SAFETY: caller provides Win64 `va_list` slot array.
        let v = unsafe { *args };
        // SAFETY: advance to next 8-byte slot.
        args = unsafe { args.add(1) };
        v
    };

    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        // Flags
        let mut left_align = false;
        let mut zero_pad = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left_align = true,
                b'0' => zero_pad = true,
                b'+' => plus_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                _ => break,
            }
            i += 1;
        }

        // Width
        let mut width = 0usize;
        if i < bytes.len() && bytes[i] == b'*' {
            let w = next_arg() as i32;
            if w < 0 {
                left_align = true;
                width = (-w) as usize;
            } else {
                width = w as usize;
            }
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                width = width * 10 + (bytes[i] - b'0') as usize;
                i += 1;
            }
        }

        // Precision
        let mut precision: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                let p = next_arg() as i32;
                precision = Some(if p < 0 { 0 } else { p as usize });
                i += 1;
            } else {
                let mut p = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p * 10 + (bytes[i] - b'0') as usize;
                    i += 1;
                }
                precision = Some(p);
            }
        }

        // Length modifier
        let mut is_long_long = false;
        let mut is_wide_mod = false;
        if i < bytes.len() {
            match bytes[i] {
                b'l' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'l' {
                        is_long_long = true;
                        i += 1;
                    } else {
                        is_wide_mod = true;
                    }
                }
                b'z' | b't' => {
                    is_long_long = true;
                    i += 1;
                }
                b'I' => {
                    if bytes[i..].starts_with(b"I64") {
                        is_long_long = true;
                        i += 3;
                    } else {
                        i += 1;
                    }
                }
                b'h' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'h' {
                        i += 1;
                    }
                }
                _ => {}
            }
        }

        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;

        let mut prefix = String::new();
        let body = match spec {
            b'd' | b'i' => {
                let raw = next_arg();
                let val: i64 = if is_long_long {
                    raw as i64
                } else {
                    (raw as i32) as i64
                };
                if val < 0 {
                    prefix.push('-');
                } else if plus_sign {
                    prefix.push('+');
                } else if space_sign {
                    prefix.push(' ');
                }
                if val == 0 && precision == Some(0) {
                    String::new()
                } else {
                    let mut s = format!("{}", val.unsigned_abs());
                    if let Some(p) = precision
                        && p > s.len()
                    {
                        s = format!("{}{s}", "0".repeat(p - s.len()));
                    }
                    s
                }
            }
            b'u' => {
                let raw = next_arg();
                let val: u64 = if is_long_long {
                    raw as u64
                } else {
                    (raw as u32) as u64
                };
                if val == 0 && precision == Some(0) {
                    String::new()
                } else {
                    let mut s = format!("{val}");
                    if let Some(p) = precision
                        && p > s.len()
                    {
                        s = format!("{}{s}", "0".repeat(p - s.len()));
                    }
                    s
                }
            }
            b'x' | b'X' => {
                let raw = next_arg();
                let val: u64 = if is_long_long {
                    raw as u64
                } else {
                    (raw as u32) as u64
                };
                if alt_form && val != 0 {
                    prefix.push_str(if spec == b'X' { "0X" } else { "0x" });
                }
                if val == 0 && precision == Some(0) {
                    String::new()
                } else {
                    let mut s = if spec == b'X' {
                        format!("{val:X}")
                    } else {
                        format!("{val:x}")
                    };
                    if let Some(p) = precision
                        && p > s.len()
                    {
                        s = format!("{}{s}", "0".repeat(p - s.len()));
                    }
                    s
                }
            }
            b'o' => {
                let raw = next_arg();
                let val: u64 = if is_long_long {
                    raw as u64
                } else {
                    (raw as u32) as u64
                };
                if val == 0 && precision == Some(0) {
                    if alt_form {
                        "0".to_string()
                    } else {
                        String::new()
                    }
                } else {
                    let mut s = format!("{val:o}");
                    if alt_form && !s.starts_with('0') {
                        s.insert(0, '0');
                    }
                    if let Some(p) = precision
                        && p > s.len()
                    {
                        s = format!("{}{s}", "0".repeat(p - s.len()));
                    }
                    s
                }
            }
            b'p' => {
                let raw = next_arg();
                format!("{raw:016X}")
            }
            b'c' => {
                let raw = next_arg();
                let ch = char::from_u32((raw & 0xFFFF) as u32).unwrap_or('?');
                ch.to_string()
            }
            b's' | b'S' => {
                let ptr = next_arg();
                if ptr == 0 {
                    let mut s = "(null)".to_string();
                    if let Some(p) = precision {
                        s = truncate_utf8_safe(&s, p);
                    }
                    s
                } else if (spec == b's' && is_wide_mod) || (spec == b'S' && !is_wide_mod) {
                    // SAFETY: caller guarantees valid wide string pointer.
                    let s = unsafe { read_wstr(ptr as *const u16) };
                    if let Some(p) = precision {
                        truncate_utf8_safe(&s, p)
                    } else {
                        s
                    }
                } else {
                    // SAFETY: caller guarantees valid C string pointer.
                    let s = unsafe { read_cstr(ptr as *const u8) };
                    if let Some(p) = precision {
                        truncate_utf8_safe(&s, p)
                    } else {
                        s
                    }
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let raw = next_arg() as u64;
                let val = f64::from_bits(raw);
                if val.is_sign_negative() && !val.is_nan() {
                    prefix.push('-');
                } else if plus_sign && !val.is_nan() {
                    prefix.push('+');
                } else if space_sign && !val.is_nan() {
                    prefix.push(' ');
                }
                let abs_val = val.abs();
                let prec = precision.unwrap_or(6);
                if abs_val.is_nan() {
                    if spec.is_ascii_uppercase() {
                        "NAN".to_string()
                    } else {
                        "nan".to_string()
                    }
                } else if abs_val.is_infinite() {
                    if spec.is_ascii_uppercase() {
                        "INF".to_string()
                    } else {
                        "inf".to_string()
                    }
                } else {
                    format_float_c(abs_val, spec, prec, alt_form)
                }
            }
            b'n' => {
                let ptr = next_arg() as *mut i32;
                if !ptr.is_null() {
                    // SAFETY: caller guarantees writable `i32*`.
                    unsafe { *ptr = out.len() as i32 };
                }
                String::new()
            }
            other => format!("%{}", other as char),
        };

        let total_len = prefix.len() + body.len();
        if width > total_len {
            let pad = width - total_len;
            if left_align {
                out.push_str(&prefix);
                out.push_str(&body);
                for _ in 0..pad {
                    out.push(' ');
                }
            } else if zero_pad && precision.is_none() {
                out.push_str(&prefix);
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(&body);
            } else {
                for _ in 0..pad {
                    out.push(' ');
                }
                out.push_str(&prefix);
                out.push_str(&body);
            }
        } else {
            out.push_str(&prefix);
            out.push_str(&body);
        }
    }

    out
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vsprintf(
    _options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    format: *const u8,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_cstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    let rendered = unsafe { format_printf_args(&fmt, arglist) };
    let bytes = rendered.as_bytes();
    if !buffer.is_null() && buffer_count > 0 {
        let copy_len = bytes.len().min(buffer_count - 1);
        // SAFETY: `buffer` has `buffer_count` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_len);
            *buffer.add(copy_len) = 0;
        }
    }
    bytes.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vsprintf_s(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    format: *const u8,
    locale: usize,
    arglist: *const usize,
) -> i32 {
    if buffer.is_null() || buffer_count == 0 || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: delegates to `vsprintf` and checks truncation.
    let needed = unsafe {
        win64_stdio_common_vsprintf(options, buffer, buffer_count, format, locale, arglist)
    };
    if needed < 0 || (needed as usize) >= buffer_count {
        // SAFETY: `buffer_count >= 1`.
        unsafe { *buffer = 0 };
        set_errno_val(ERANGE);
        return -1;
    }
    needed
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vswprintf(
    _options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    format: *const u16,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_wstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    let rendered = unsafe { format_printf_args(&fmt, arglist) };
    let utf16: Vec<u16> = rendered.encode_utf16().collect();
    if !buffer.is_null() && buffer_count > 0 {
        let copy_len = utf16.len().min(buffer_count - 1);
        // SAFETY: `buffer` has `buffer_count` writable `u16` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(utf16.as_ptr(), buffer, copy_len);
            *buffer.add(copy_len) = 0;
        }
    }
    utf16.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vswprintf_s(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    format: *const u16,
    locale: usize,
    arglist: *const usize,
) -> i32 {
    if buffer.is_null() || buffer_count == 0 || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: delegates to `vswprintf`.
    let needed = unsafe {
        win64_stdio_common_vswprintf(options, buffer, buffer_count, format, locale, arglist)
    };
    if needed < 0 || (needed as usize) >= buffer_count {
        // SAFETY: `buffer_count >= 1`.
        unsafe { *buffer = 0 };
        set_errno_val(ERANGE);
        return -1;
    }
    needed
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vsnwprintf_s(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    max_count: usize,
    format: *const u16,
    locale: usize,
    arglist: *const usize,
) -> i32 {
    let limit = if max_count == usize::MAX {
        buffer_count
    } else {
        buffer_count.min(max_count.saturating_add(1))
    };
    // SAFETY: delegates to `vswprintf`.
    unsafe { win64_stdio_common_vswprintf(options, buffer, limit, format, locale, arglist) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vfprintf(
    _options: u64,
    stream: *mut CrtFile,
    format: *const u8,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if stream.is_null() || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_cstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    let rendered = unsafe { format_printf_args(&fmt, arglist) };
    let bytes = rendered.as_bytes();
    // SAFETY: `bytes` is valid.
    let _ = unsafe { win64_fwrite(bytes.as_ptr(), 1, bytes.len(), stream) };
    bytes.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vfwprintf(
    _options: u64,
    stream: *mut CrtFile,
    format: *const u16,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if stream.is_null() || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_wstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    let rendered = unsafe { format_printf_args(&fmt, arglist) };
    let utf16: Vec<u16> = rendered.encode_utf16().collect();
    utf16.len() as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_stdio_common_vsnprintf_s(
    _options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    max_count: usize,
    format: *const u8,
    _locale: usize,
    arglist: *const usize,
) -> i32 {
    if buffer.is_null() || buffer_count == 0 || format.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `format`.
    let fmt = unsafe { read_cstr(format) };
    // SAFETY: `arglist` is a Win64 `va_list`.
    let rendered = unsafe { format_printf_args(&fmt, arglist) };
    let bytes = rendered.as_bytes();
    const TRUNCATE: usize = usize::MAX;

    if max_count == TRUNCATE {
        let copy_len = bytes.len().min(buffer_count - 1);
        if copy_len > 0 {
            // SAFETY: `copy_len < buffer_count`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_len) };
        }
        // SAFETY: `copy_len < buffer_count`.
        unsafe { *buffer.add(copy_len) = 0 };
        if bytes.len() >= buffer_count {
            return -1;
        }
        return bytes.len() as i32;
    }

    let limit = buffer_count.min(max_count.saturating_add(1));
    if bytes.len() >= limit {
        if bytes.len() >= buffer_count {
            // SAFETY: `buffer_count >= 1`.
            unsafe { *buffer = 0 };
            set_errno_val(ERANGE);
            return -1;
        }
        // Truncated by `max_count < buffer_count - 1`.
        let copy_len = max_count.min(buffer_count - 1);
        if copy_len > 0 {
            // SAFETY: `copy_len < buffer_count`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_len) };
        }
        // SAFETY: `copy_len < buffer_count`.
        unsafe { *buffer.add(copy_len) = 0 };
        return -1;
    }

    if !bytes.is_empty() {
        // SAFETY: `bytes.len() < buffer_count`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len()) };
    }
    // SAFETY: `bytes.len() < buffer_count`.
    unsafe { *buffer.add(bytes.len()) = 0 };
    bytes.len() as i32
}
}
