//! Clean-room UCRT `api-ms-win-crt-stdio-*` and `api-ms-win-crt-filesystem-*` HLE exports.

mod fd;
mod printf;
mod scanf;
mod streams;

use std::sync::atomic::AtomicI32;

use crate::exports::ExportRegistry;

use fd::{win64_close, win64_lseeki64, win64_open, win64_read, win64_wopen, win64_write};
use printf::{
    win64_stdio_common_vfprintf, win64_stdio_common_vfwprintf, win64_stdio_common_vsnprintf_s,
    win64_stdio_common_vsnwprintf_s, win64_stdio_common_vsprintf, win64_stdio_common_vsprintf_s,
    win64_stdio_common_vswprintf, win64_stdio_common_vswprintf_s,
};
use scanf::{win64_stdio_common_vsscanf, win64_stdio_common_vswscanf};
use streams::{
    win64_acrt_iob_func, win64_fclose, win64_ferror, win64_fflush, win64_fgetc, win64_fgetpos,
    win64_fgetwc, win64_fopen, win64_fputc, win64_fputs, win64_fputwc, win64_fread, win64_fseek,
    win64_fseeki64, win64_fsetpos, win64_fsopen, win64_ftell, win64_ftelli64, win64_fwrite,
    win64_get_stream_buffer_pointers, win64_lock_file, win64_p_commode, win64_remove, win64_rewind,
    win64_setvbuf, win64_ungetc, win64_ungetwc, win64_unlock_file, win64_wfopen, win64_wfsopen,
    win64_wstat64,
};

const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

const S_IFDIR: u16 = 0o040000;
const S_IFREG: u16 = 0o100000;

static COMMODE: AtomicI32 = AtomicI32::new(0);

/// Opaque host-backed `FILE` handle structure.
#[repr(C)]
pub struct CrtFile {
    id: usize,
}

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
