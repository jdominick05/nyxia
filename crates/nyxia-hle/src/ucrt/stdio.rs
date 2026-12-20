//! Clean-room UCRT `api-ms-win-crt-stdio-*` and `api-ms-win-crt-filesystem-*` HLE exports.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use nyxia_vfs::{VfsFileHandle, VfsNodeKind};

use crate::exports::ExportRegistry;
use crate::kernel::{KernelContext, translate_guest_path};

use super::{EACCES, EBADF, EINVAL, ENOENT, ERANGE, set_errno_val};

const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

const S_IFDIR: u16 = 0o040000;
const S_IFREG: u16 = 0o100000;

static COMMODE: AtomicI32 = AtomicI32::new(0);
static NEXT_STREAM_ID: AtomicUsize = AtomicUsize::new(0x100);

/// Opaque host-backed `FILE` handle structure.
#[repr(C)]
pub struct CrtFile {
    id: usize,
}

static STDIN_FILE: CrtFile = CrtFile { id: 0 };
static STDOUT_FILE: CrtFile = CrtFile { id: 1 };
static STDERR_FILE: CrtFile = CrtFile { id: 2 };

struct OpenStream {
    handle: Option<VfsFileHandle>,
    pos: u64,
    size: u64,
    eof: bool,
    err: bool,
    ungot: Option<u8>,
    ungot_w: Option<u16>,
    is_std: bool,
    _boxed_ptr: usize,
}

static STREAMS: LazyLock<Mutex<HashMap<usize, OpenStream>>> = LazyLock::new(|| {
    let mut map = HashMap::new();
    for id in 0..=2usize {
        map.insert(
            id,
            OpenStream {
                handle: None,
                pos: 0,
                size: 0,
                eof: false,
                err: false,
                ungot: None,
                ungot_w: None,
                is_std: true,
                _boxed_ptr: 0,
            },
        );
    }
    Mutex::new(map)
});

struct OpenFd {
    handle: Option<VfsFileHandle>,
    pos: u64,
    size: u64,
}

static NEXT_FD: AtomicI32 = AtomicI32::new(3);
static FDS: LazyLock<Mutex<HashMap<i32, OpenFd>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// MSVC UCRT `struct __stat64` (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CrtStat64 {
    /// Drive number.
    pub st_dev: u32,
    /// Inode number (0 on Windows).
    pub st_ino: u16,
    /// File mode bits (`S_IFREG` / `S_IFDIR`).
    pub st_mode: u16,
    /// Number of hard links.
    pub st_nlink: i16,
    /// User ID.
    pub st_uid: i16,
    /// Group ID.
    pub st_gid: i16,
    /// Padding.
    pub _pad0: u32,
    /// Device ID.
    pub st_rdev: u32,
    /// File size in bytes.
    pub st_size: i64,
    /// Last access time.
    pub st_atime: i64,
    /// Last modification time.
    pub st_mtime: i64,
    /// Creation time.
    pub st_ctime: i64,
}

unsafe fn read_cstr(ptr: *const u8) -> String {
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

unsafe fn read_wstr(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated UTF-16 string.
        let u = unsafe { *ptr.add(i) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    String::from_utf16_lossy(&units)
}

fn open_vfs_stream(guest_path: &str, mode: &str) -> *mut CrtFile {
    let Some(ctx) = KernelContext::current() else {
        set_errno_val(ENOENT);
        return std::ptr::null_mut();
    };
    let resolved = super::filesystem::resolve_guest_path_with_cwd(guest_path);
    let Ok(vfs_path) = translate_guest_path(&resolved) else {
        set_errno_val(ENOENT);
        return std::ptr::null_mut();
    };
    let wants_write = mode.contains('w') || mode.contains('a') || mode.contains('+');
    let handle = match ctx.vfs().open(&vfs_path) {
        Ok(h) => Some(h),
        Err(_) if wants_write => None,
        Err(_) => {
            set_errno_val(ENOENT);
            return std::ptr::null_mut();
        }
    };
    let size = handle.as_ref().map_or(0, |h| h.size());
    let pos = if mode.contains('a') { size } else { 0 };
    let id = NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed);
    let boxed = Box::into_raw(Box::new(CrtFile { id }));
    let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(
        id,
        OpenStream {
            handle,
            pos,
            size,
            eof: false,
            err: false,
            ungot: None,
            ungot_w: None,
            is_std: false,
            _boxed_ptr: boxed as usize,
        },
    );
    boxed
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fopen(filename: *const u8, mode: *const u8) -> *mut CrtFile {
    if filename.is_null() || mode.is_null() {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: caller guarantees NUL-terminated strings.
    let path = unsafe { read_cstr(filename) };
    // SAFETY: caller guarantees NUL-terminated strings.
    let mode_str = unsafe { read_cstr(mode) };
    open_vfs_stream(&path, &mode_str)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wfopen(filename: *const u16, mode: *const u16) -> *mut CrtFile {
    if filename.is_null() || mode.is_null() {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: caller guarantees NUL-terminated wide strings.
    let path = unsafe { read_wstr(filename) };
    // SAFETY: caller guarantees NUL-terminated wide strings.
    let mode_str = unsafe { read_wstr(mode) };
    open_vfs_stream(&path, &mode_str)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fclose(stream: *mut CrtFile) -> i32 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = guard.get(&id) else {
        set_errno_val(EBADF);
        return -1;
    };
    if entry.is_std {
        return 0;
    }
    let removed = guard.remove(&id);
    drop(guard);
    if let Some(s) = removed
        && s._boxed_ptr != 0
    {
        // SAFETY: `s._boxed_ptr` was created with `Box::into_raw` in `open_vfs_stream`.
        unsafe { drop(Box::from_raw(s._boxed_ptr as *mut CrtFile)) };
    }
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fread(
    buffer: *mut u8,
    size: usize,
    count: usize,
    stream: *mut CrtFile,
) -> usize {
    if buffer.is_null() || stream.is_null() || size == 0 || count == 0 {
        return 0;
    }
    let Some(total_bytes) = size.checked_mul(count) else {
        set_errno_val(EINVAL);
        return 0;
    };
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let ctx = KernelContext::current();
    let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get_mut(&id) else {
        set_errno_val(EBADF);
        return 0;
    };
    if s.is_std {
        s.eof = true;
        return 0;
    }
    let mut read_total = 0usize;
    if let Some(ch) = s.ungot.take() {
        // SAFETY: `total_bytes >= 1`.
        unsafe { *buffer = ch };
        read_total = 1;
    }
    if read_total < total_bytes {
        if let (Some(ctx), Some(handle)) = (&ctx, &s.handle) {
            // SAFETY: caller guarantees `buffer` has `total_bytes` writable bytes.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(buffer.add(read_total), total_bytes - read_total)
            };
            match ctx.vfs().read_at(handle, s.pos, dst) {
                Ok(n) => {
                    s.pos = s.pos.saturating_add(n as u64);
                    read_total += n;
                    if n < dst.len() {
                        s.eof = true;
                    }
                }
                Err(_) => {
                    s.err = true;
                }
            }
        } else {
            s.eof = true;
        }
    }
    read_total / size
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fwrite(
    buffer: *const u8,
    size: usize,
    count: usize,
    stream: *mut CrtFile,
) -> usize {
    if buffer.is_null() || stream.is_null() || size == 0 || count == 0 {
        return 0;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&id) {
        set_errno_val(EBADF);
        return 0;
    }
    count
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fseeki64(stream: *mut CrtFile, offset: i64, origin: i32) -> i32 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get_mut(&id) else {
        set_errno_val(EBADF);
        return -1;
    };
    let base = match origin {
        SEEK_SET => 0i64,
        SEEK_CUR => s.pos as i64 - i64::from(s.ungot.is_some()),
        SEEK_END => s.size as i64,
        _ => {
            set_errno_val(EINVAL);
            return -1;
        }
    };
    let Some(target) = base.checked_add(offset) else {
        set_errno_val(EINVAL);
        return -1;
    };
    if target < 0 {
        set_errno_val(EINVAL);
        return -1;
    }
    s.pos = target as u64;
    s.eof = false;
    s.ungot = None;
    s.ungot_w = None;
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fseek(stream: *mut CrtFile, offset: i32, origin: i32) -> i32 {
    // SAFETY: delegates to `_fseeki64`.
    unsafe { win64_fseeki64(stream, offset as i64, origin) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ftell(stream: *mut CrtFile) -> i32 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&id) else {
        set_errno_val(EBADF);
        return -1;
    };
    let pos = s
        .pos
        .saturating_sub(u64::from(s.ungot.is_some()) + u64::from(s.ungot_w.is_some()));
    i32::try_from(pos).unwrap_or(-1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fgetpos(stream: *mut CrtFile, pos_out: *mut i64) -> i32 {
    if stream.is_null() || pos_out.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&id) else {
        set_errno_val(EBADF);
        return -1;
    };
    let pos = s.pos.saturating_sub(u64::from(s.ungot.is_some())) as i64;
    // SAFETY: `pos_out` is non-null.
    unsafe { *pos_out = pos };
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fsetpos(stream: *mut CrtFile, pos_in: *const i64) -> i32 {
    if stream.is_null() || pos_in.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `pos_in` is non-null.
    let pos = unsafe { *pos_in };
    // SAFETY: delegates to `_fseeki64`.
    unsafe { win64_fseeki64(stream, pos, SEEK_SET) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fflush(_stream: *mut CrtFile) -> i32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fgetc(stream: *mut CrtFile) -> i32 {
    let mut byte = 0u8;
    // SAFETY: `byte` is 1 writable byte.
    let n = unsafe { win64_fread(&mut byte, 1, 1, stream) };
    if n == 1 { byte as i32 } else { -1 }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fputc(c: i32, stream: *mut CrtFile) -> i32 {
    let byte = c as u8;
    // SAFETY: `byte` is 1 readable byte.
    let n = unsafe { win64_fwrite(&byte, 1, 1, stream) };
    if n == 1 { byte as i32 } else { -1 }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ungetc(c: i32, stream: *mut CrtFile) -> i32 {
    if c == -1 || stream.is_null() {
        return -1;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get_mut(&id) else {
        return -1;
    };
    let byte = c as u8;
    s.ungot = Some(byte);
    s.eof = false;
    byte as i32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rewind(stream: *mut CrtFile) {
    // SAFETY: delegates to `_fseeki64`.
    let _ = unsafe { win64_fseeki64(stream, 0, SEEK_SET) };
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_setvbuf(
    stream: *mut CrtFile,
    _buffer: *mut u8,
    _mode: i32,
    _size: usize,
) -> i32 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_acrt_iob_func(index: u32) -> *mut CrtFile {
    match index {
        0 => (&raw const STDIN_FILE).cast_mut(),
        1 => (&raw const STDOUT_FILE).cast_mut(),
        2 => (&raw const STDERR_FILE).cast_mut(),
        _ => std::ptr::null_mut(),
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_p_commode() -> *mut i32 {
    // SAFETY: atomic has identical layout to `i32` on x86_64.
    COMMODE.as_ptr()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_stream_buffer_pointers(
    _stream: *mut CrtFile,
    base: *mut *mut *mut u8,
    ptr: *mut *mut *mut u8,
    cnt: *mut *mut i32,
) -> i32 {
    if !base.is_null() {
        // SAFETY: `base` is non-null.
        unsafe { *base = std::ptr::null_mut() };
    }
    if !ptr.is_null() {
        // SAFETY: `ptr` is non-null.
        unsafe { *ptr = std::ptr::null_mut() };
    }
    if !cnt.is_null() {
        // SAFETY: `cnt` is non-null.
        unsafe { *cnt = std::ptr::null_mut() };
    }
    0
}
}

// --- Clean-room Win64 `va_list` printf / wprintf / sscanf / swscanf ---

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
unsafe extern "win64" fn win64_stdio_common_vsprintf(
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
unsafe extern "win64" fn win64_stdio_common_vsprintf_s(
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
unsafe extern "win64" fn win64_stdio_common_vswprintf(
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
unsafe extern "win64" fn win64_stdio_common_vswprintf_s(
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
unsafe extern "win64" fn win64_stdio_common_vsnwprintf_s(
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
unsafe extern "win64" fn win64_stdio_common_vfprintf(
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
unsafe extern "win64" fn win64_stdio_common_vfwprintf(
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
        if super::convert::is_c_space(fmt_bytes[fi]) {
            while fi < fmt_bytes.len() && super::convert::is_c_space(fmt_bytes[fi]) {
                fi += 1;
            }
            while ii < in_bytes.len() && super::convert::is_c_space(in_bytes[ii]) {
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
                while ii < in_bytes.len() && super::convert::is_c_space(in_bytes[ii]) {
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
                while ii < in_bytes.len() && super::convert::is_c_space(in_bytes[ii]) {
                    ii += 1;
                }
                if ii >= in_bytes.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let end = ii
                    .saturating_add(max_width.unwrap_or(usize::MAX))
                    .min(in_bytes.len());
                let Some(parsed) = super::convert::parse_c_float(&in_bytes[ii..end]) else {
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
                while ii < in_bytes.len() && super::convert::is_c_space(in_bytes[ii]) {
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
                while ii < in_bytes.len() && super::convert::is_c_space(in_bytes[ii]) {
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
                    if ch.is_ascii() && super::convert::is_c_space(ch as u8) {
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
unsafe extern "win64" fn win64_stdio_common_vsscanf(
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
unsafe extern "win64" fn win64_stdio_common_vswscanf(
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

// --- Filesystem (`crt-filesystem`) ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wstat64(path: *const u16, buffer: *mut CrtStat64) -> i32 {
    if path.is_null() || buffer.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    let Some(ctx) = KernelContext::current() else {
        set_errno_val(ENOENT);
        return -1;
    };
    // SAFETY: caller guarantees NUL-terminated wide `path`.
    let guest_path = unsafe { read_wstr(path) };
    let resolved = super::filesystem::resolve_guest_path_with_cwd(&guest_path);
    let Ok(vfs_path) = translate_guest_path(&resolved) else {
        set_errno_val(ENOENT);
        return -1;
    };
    let Ok(meta) = ctx.vfs().stat(&vfs_path) else {
        set_errno_val(ENOENT);
        return -1;
    };
    let mode = match meta.kind {
        VfsNodeKind::Directory => S_IFDIR | 0o555,
        VfsNodeKind::File => S_IFREG | 0o444,
    };
    // SAFETY: `buffer` is non-null.
    unsafe {
        *buffer = CrtStat64 {
            st_mode: mode,
            st_nlink: 1,
            st_size: meta.size as i64,
            ..CrtStat64::default()
        };
    }
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_remove(_path: *const u8) -> i32 {
    // VFS is read-only; report ENOENT cleanly.
    set_errno_val(ENOENT);
    -1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lock_file(_stream: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_unlock_file(_stream: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fsopen(
    filename: *const u8,
    mode: *const u8,
    _shflag: i32,
) -> *mut CrtFile {
    // SAFETY: delegates to `fopen`.
    unsafe { win64_fopen(filename, mode) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wfsopen(
    filename: *const u16,
    mode: *const u16,
    _shflag: i32,
) -> *mut CrtFile {
    // SAFETY: delegates to `_wfopen`.
    unsafe { win64_wfopen(filename, mode) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ftelli64(stream: *mut CrtFile) -> i64 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&id) else {
        set_errno_val(EBADF);
        return -1;
    };
    s.pos
        .saturating_sub(u64::from(s.ungot.is_some()) + u64::from(s.ungot_w.is_some())) as i64
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ferror(stream: *mut CrtFile) -> i32 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return 0;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    guard.get(&id).map_or(0, |s| i32::from(s.err))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fputs(s: *const u8, stream: *mut CrtFile) -> i32 {
    if s.is_null() || stream.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    let mut len = 0usize;
    // SAFETY: caller guarantees NUL-terminated `s`.
    while unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    if len == 0 {
        return 0;
    }
    // SAFETY: `s` is readable for `len` bytes.
    let written = unsafe { win64_fwrite(s, 1, len, stream) };
    if written == len { 0 } else { -1 }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fgetwc(stream: *mut CrtFile) -> u16 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return 0xFFFF;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    {
        let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.get_mut(&id)
            && let Some(w) = s.ungot_w.take()
        {
            return w;
        }
    }
    let mut byte = 0u8;
    // SAFETY: `byte` is 1 writable byte; in `"C"` locale (`MB_CUR_MAX == 1`), `fgetwc` reads 1 byte.
    let n = unsafe { win64_fread(&mut byte, 1, 1, stream) };
    if n == 1 { byte as u16 } else { 0xFFFF }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_fputwc(c: u16, stream: *mut CrtFile) -> u16 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return 0xFFFF;
    }
    if c > 0xFF {
        set_errno_val(super::EILSEQ);
        return 0xFFFF;
    }
    let byte = c as u8;
    // SAFETY: `byte` is 1 readable byte.
    let n = unsafe { win64_fwrite(&byte, 1, 1, stream) };
    if n == 1 { c } else { 0xFFFF }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_ungetwc(c: u16, stream: *mut CrtFile) -> u16 {
    if c == 0xFFFF || stream.is_null() {
        return 0xFFFF;
    }
    // SAFETY: `stream` is non-null.
    let id = unsafe { (*stream).id };
    let mut guard = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get_mut(&id) else {
        return 0xFFFF;
    };
    s.ungot_w = Some(c);
    s.eof = false;
    c
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_stdio_common_vsnprintf_s(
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

fn open_vfs_fd(guest_path: &str, oflag: i32) -> i32 {
    const O_WRONLY: i32 = 0x0001;
    const O_RDWR: i32 = 0x0002;
    const O_CREAT: i32 = 0x0100;
    const O_TRUNC: i32 = 0x0200;

    if (oflag & (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC)) != 0 {
        set_errno_val(EACCES);
        return -1;
    }
    let Some(ctx) = KernelContext::current() else {
        set_errno_val(ENOENT);
        return -1;
    };
    let resolved = super::filesystem::resolve_guest_path_with_cwd(guest_path);
    let Ok(vfs_path) = translate_guest_path(&resolved) else {
        set_errno_val(ENOENT);
        return -1;
    };
    let Ok(handle) = ctx.vfs().open(&vfs_path) else {
        set_errno_val(ENOENT);
        return -1;
    };
    let size = handle.size();
    let fd = NEXT_FD.fetch_add(1, Ordering::Relaxed);
    let mut guard = FDS.lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(
        fd,
        OpenFd {
            handle: Some(handle),
            pos: 0,
            size,
        },
    );
    fd
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_open(filename: *const u8, oflag: i32, _pmode: i32) -> i32 {
    if filename.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `filename`.
    let path = unsafe { read_cstr(filename) };
    if path.is_empty() {
        set_errno_val(EINVAL);
        return -1;
    }
    open_vfs_fd(&path, oflag)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wopen(filename: *const u16, oflag: i32, _pmode: i32) -> i32 {
    if filename.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated UTF-16 `filename`.
    let path = unsafe { read_wstr(filename) };
    if path.is_empty() {
        set_errno_val(EINVAL);
        return -1;
    }
    open_vfs_fd(&path, oflag)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_close(fd: i32) -> i32 {
    if fd < 0 {
        set_errno_val(EBADF);
        return -1;
    }
    if fd <= 2 {
        return 0;
    }
    let mut guard = FDS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.remove(&fd).is_some() {
        0
    } else {
        set_errno_val(EBADF);
        -1
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_read(fd: i32, buffer: *mut u8, buffer_size: u32) -> i32 {
    if buffer.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    if fd == 0 {
        return 0;
    }
    if fd < 0 || fd == 1 || fd == 2 {
        set_errno_val(EBADF);
        return -1;
    }
    if buffer_size == 0 {
        return 0;
    }
    let ctx = KernelContext::current();
    let mut guard = FDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = guard.get_mut(&fd) else {
        set_errno_val(EBADF);
        return -1;
    };
    let Some(handle) = entry.handle.as_ref() else {
        set_errno_val(EBADF);
        return -1;
    };
    let Some(ctx) = ctx else {
        set_errno_val(EBADF);
        return -1;
    };
    let avail = entry.size.saturating_sub(entry.pos);
    let to_read = (buffer_size as u64).min(avail).min(i32::MAX as u64) as usize;
    if to_read == 0 {
        return 0;
    }
    // SAFETY: `buffer` has at least `buffer_size >= to_read` writable bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(buffer, to_read) };
    match ctx.vfs().read_at(handle, entry.pos, dst) {
        Ok(n) => {
            entry.pos += n as u64;
            n as i32
        }
        Err(_) => {
            set_errno_val(EBADF);
            -1
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_write(fd: i32, buffer: *const u8, count: u32) -> i32 {
    if buffer.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    if fd == 1 || fd == 2 {
        return count as i32;
    }
    set_errno_val(EBADF);
    -1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    if fd <= 2 {
        set_errno_val(EBADF);
        return -1;
    }
    let mut guard = FDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = guard.get_mut(&fd) else {
        set_errno_val(EBADF);
        return -1;
    };
    let base: i64 = match origin {
        SEEK_SET => 0,
        SEEK_CUR => entry.pos as i64,
        SEEK_END => entry.size as i64,
        _ => {
            set_errno_val(EINVAL);
            return -1;
        }
    };
    let Some(new_pos) = base.checked_add(offset) else {
        set_errno_val(EINVAL);
        return -1;
    };
    if new_pos < 0 {
        set_errno_val(EINVAL);
        return -1;
    }
    entry.pos = new_pos as u64;
    new_pos
}
}

/// Register `crt-filesystem` and `crt-stdio` exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 47] = [
        // crt-filesystem (4)
        ("_wstat64", win64_wstat64 as *const () as usize),
        ("remove", win64_remove as *const () as usize),
        ("_lock_file", win64_lock_file as *const () as usize),
        ("_unlock_file", win64_unlock_file as *const () as usize),
        // crt-stdio & low-level fd I/O (43)
        ("fopen", win64_fopen as *const () as usize),
        ("_wfopen", win64_wfopen as *const () as usize),
        ("_fsopen", win64_fsopen as *const () as usize),
        ("_wfsopen", win64_wfsopen as *const () as usize),
        ("fclose", win64_fclose as *const () as usize),
        ("fread", win64_fread as *const () as usize),
        ("fwrite", win64_fwrite as *const () as usize),
        ("fseek", win64_fseek as *const () as usize),
        ("_fseeki64", win64_fseeki64 as *const () as usize),
        ("ftell", win64_ftell as *const () as usize),
        ("_ftelli64", win64_ftelli64 as *const () as usize),
        ("fgetpos", win64_fgetpos as *const () as usize),
        ("fsetpos", win64_fsetpos as *const () as usize),
        ("fflush", win64_fflush as *const () as usize),
        ("ferror", win64_ferror as *const () as usize),
        ("fgetc", win64_fgetc as *const () as usize),
        ("fputc", win64_fputc as *const () as usize),
        ("fputs", win64_fputs as *const () as usize),
        ("ungetc", win64_ungetc as *const () as usize),
        ("fgetwc", win64_fgetwc as *const () as usize),
        ("fputwc", win64_fputwc as *const () as usize),
        ("ungetwc", win64_ungetwc as *const () as usize),
        ("rewind", win64_rewind as *const () as usize),
        ("setvbuf", win64_setvbuf as *const () as usize),
        ("_open", win64_open as *const () as usize),
        ("_wopen", win64_wopen as *const () as usize),
        ("_close", win64_close as *const () as usize),
        ("_read", win64_read as *const () as usize),
        ("_write", win64_write as *const () as usize),
        ("_lseeki64", win64_lseeki64 as *const () as usize),
        ("__acrt_iob_func", win64_acrt_iob_func as *const () as usize),
        ("__p__commode", win64_p_commode as *const () as usize),
        (
            "_get_stream_buffer_pointers",
            win64_get_stream_buffer_pointers as *const () as usize,
        ),
        (
            "__stdio_common_vfprintf",
            win64_stdio_common_vfprintf as *const () as usize,
        ),
        (
            "__stdio_common_vfwprintf",
            win64_stdio_common_vfwprintf as *const () as usize,
        ),
        (
            "__stdio_common_vsprintf",
            win64_stdio_common_vsprintf as *const () as usize,
        ),
        (
            "__stdio_common_vsprintf_s",
            win64_stdio_common_vsprintf_s as *const () as usize,
        ),
        (
            "__stdio_common_vsnprintf_s",
            win64_stdio_common_vsnprintf_s as *const () as usize,
        ),
        (
            "__stdio_common_vsnwprintf_s",
            win64_stdio_common_vsnwprintf_s as *const () as usize,
        ),
        (
            "__stdio_common_vswprintf",
            win64_stdio_common_vswprintf as *const () as usize,
        ),
        (
            "__stdio_common_vswprintf_s",
            win64_stdio_common_vswprintf_s as *const () as usize,
        ),
        (
            "__stdio_common_vsscanf",
            win64_stdio_common_vsscanf as *const () as usize,
        ),
        (
            "__stdio_common_vswscanf",
            win64_stdio_common_vswscanf as *const () as usize,
        ),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
