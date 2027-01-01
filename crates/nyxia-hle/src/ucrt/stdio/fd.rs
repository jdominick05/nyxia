//! Low-level file descriptor I/O (`_open`, `_wopen`, `_close`, `_read`, `_write`, `_lseeki64`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{LazyLock, Mutex};

use nyxia_vfs::VfsFileHandle;

use crate::kernel::{KernelContext, translate_guest_path};

use super::super::{EACCES, EBADF, EINVAL, ENOENT, set_errno_val};
use super::{SEEK_CUR, SEEK_END, SEEK_SET, read_cstr, read_wstr};

struct OpenFd {
    handle: Option<VfsFileHandle>,
    pos: u64,
    size: u64,
}

static NEXT_FD: AtomicI32 = AtomicI32::new(3);
static FDS: LazyLock<Mutex<HashMap<i32, OpenFd>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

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
    let resolved = super::super::filesystem::resolve_guest_path_with_cwd(guest_path);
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
pub(super) unsafe extern "win64" fn win64_open(filename: *const u8, oflag: i32, _pmode: i32) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_wopen(filename: *const u16, oflag: i32, _pmode: i32) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_close(fd: i32) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_read(fd: i32, buffer: *mut u8, buffer_size: u32) -> i32 {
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
    let _writing = nyxia_os::write_track::host_write(dst.as_mut_ptr() as usize, dst.len());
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
pub(super) unsafe extern "win64" fn win64_write(fd: i32, buffer: *const u8, count: u32) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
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
