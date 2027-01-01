//! `FILE*` stream lifecycle, buffering, wide-char stream ops, and `crt-filesystem` shims.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use nyxia_vfs::{VfsFileHandle, VfsNodeKind};

use crate::kernel::{KernelContext, translate_guest_path};

use super::super::{EBADF, EINVAL, ENOENT, set_errno_val};
use super::{
    COMMODE, CrtFile, CrtStat64, S_IFDIR, S_IFREG, SEEK_CUR, SEEK_END, SEEK_SET, read_cstr,
    read_wstr,
};

static NEXT_STREAM_ID: AtomicUsize = AtomicUsize::new(0x100);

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

fn open_vfs_stream(guest_path: &str, mode: &str) -> *mut CrtFile {
    let Some(ctx) = KernelContext::current() else {
        set_errno_val(ENOENT);
        return std::ptr::null_mut();
    };
    let resolved = super::super::filesystem::resolve_guest_path_with_cwd(guest_path);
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
pub(super) unsafe extern "win64" fn win64_fopen(filename: *const u8, mode: *const u8) -> *mut CrtFile {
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
pub(super) unsafe extern "win64" fn win64_wfopen(filename: *const u16, mode: *const u16) -> *mut CrtFile {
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
pub(super) unsafe extern "win64" fn win64_fclose(stream: *mut CrtFile) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fread(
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
            let _writing = nyxia_os::write_track::host_write(dst.as_mut_ptr() as usize, dst.len());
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
pub(super) unsafe extern "win64" fn win64_fwrite(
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
pub(super) unsafe extern "win64" fn win64_fseeki64(stream: *mut CrtFile, offset: i64, origin: i32) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fseek(stream: *mut CrtFile, offset: i32, origin: i32) -> i32 {
    // SAFETY: delegates to `_fseeki64`.
    unsafe { win64_fseeki64(stream, offset as i64, origin) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_ftell(stream: *mut CrtFile) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fgetpos(stream: *mut CrtFile, pos_out: *mut i64) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fsetpos(stream: *mut CrtFile, pos_in: *const i64) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fflush(_stream: *mut CrtFile) -> i32 {
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_fgetc(stream: *mut CrtFile) -> i32 {
    let mut byte = 0u8;
    // SAFETY: `byte` is 1 writable byte.
    let n = unsafe { win64_fread(&mut byte, 1, 1, stream) };
    if n == 1 { byte as i32 } else { -1 }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_fputc(c: i32, stream: *mut CrtFile) -> i32 {
    let byte = c as u8;
    // SAFETY: `byte` is 1 readable byte.
    let n = unsafe { win64_fwrite(&byte, 1, 1, stream) };
    if n == 1 { byte as i32 } else { -1 }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_ungetc(c: i32, stream: *mut CrtFile) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_rewind(stream: *mut CrtFile) {
    // SAFETY: delegates to `_fseeki64`.
    let _ = unsafe { win64_fseeki64(stream, 0, SEEK_SET) };
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_setvbuf(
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
pub(super) unsafe extern "win64" fn win64_acrt_iob_func(index: u32) -> *mut CrtFile {
    match index {
        0 => (&raw const STDIN_FILE).cast_mut(),
        1 => (&raw const STDOUT_FILE).cast_mut(),
        2 => (&raw const STDERR_FILE).cast_mut(),
        _ => std::ptr::null_mut(),
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_p_commode() -> *mut i32 {
    // SAFETY: atomic has identical layout to `i32` on x86_64.
    COMMODE.as_ptr()
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_stream_buffer_pointers(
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

// --- Filesystem (`crt-filesystem`) ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_wstat64(path: *const u16, buffer: *mut CrtStat64) -> i32 {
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
    let resolved = super::super::filesystem::resolve_guest_path_with_cwd(&guest_path);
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
pub(super) unsafe extern "win64" fn win64_remove(_path: *const u8) -> i32 {
    // VFS is read-only; report ENOENT cleanly.
    set_errno_val(ENOENT);
    -1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_lock_file(_stream: *mut c_void) {}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_unlock_file(_stream: *mut c_void) {}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_fsopen(
    filename: *const u8,
    mode: *const u8,
    _shflag: i32,
) -> *mut CrtFile {
    // SAFETY: delegates to `fopen`.
    unsafe { win64_fopen(filename, mode) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_wfsopen(
    filename: *const u16,
    mode: *const u16,
    _shflag: i32,
) -> *mut CrtFile {
    // SAFETY: delegates to `_wfopen`.
    unsafe { win64_wfopen(filename, mode) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_ftelli64(stream: *mut CrtFile) -> i64 {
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
pub(super) unsafe extern "win64" fn win64_ferror(stream: *mut CrtFile) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fputs(s: *const u8, stream: *mut CrtFile) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_fgetwc(stream: *mut CrtFile) -> u16 {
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
pub(super) unsafe extern "win64" fn win64_fputwc(c: u16, stream: *mut CrtFile) -> u16 {
    if stream.is_null() {
        set_errno_val(EINVAL);
        return 0xFFFF;
    }
    if c > 0xFF {
        set_errno_val(super::super::EILSEQ);
        return 0xFFFF;
    }
    let byte = c as u8;
    // SAFETY: `byte` is 1 readable byte.
    let n = unsafe { win64_fwrite(&byte, 1, 1, stream) };
    if n == 1 { c } else { 0xFFFF }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_ungetwc(c: u16, stream: *mut CrtFile) -> u16 {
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
