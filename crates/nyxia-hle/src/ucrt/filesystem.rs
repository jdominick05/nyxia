//! Clean-room UCRT `api-ms-win-crt-environment-*` and `api-ms-win-crt-filesystem-*` tail HLE exports.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

use nyxia_vfs::VfsNodeKind;

use crate::exports::ExportRegistry;
use crate::kernel::KernelContext;
use crate::kernel::abi::win64_crt_malloc;

use super::{EACCES, EINVAL, ENOENT, ENOMEM, ENOTDIR, ERANGE, EROFS, set_errno_val};

/// Sandboxed per-process virtual environment: uppercase key -> (original key, value).
static VIRTUAL_ENV: LazyLock<Mutex<BTreeMap<String, (String, String)>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

/// Sandboxed per-process virtual current working directory (Windows-style).
static VIRTUAL_CWD: LazyLock<Mutex<String>> = LazyLock::new(|| Mutex::new(String::from("C:\\")));

unsafe fn read_cstr_lossy(ptr: *const u8) -> String {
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

unsafe fn read_wstr_lossy(ptr: *const u16) -> String {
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

/// Read a virtual environment variable (for testing/internal callers).
#[allow(dead_code)]
pub(crate) fn get_virtual_env(name: &str) -> Option<String> {
    let guard = VIRTUAL_ENV.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get(&name.to_ascii_uppercase())
        .map(|(_, val)| val.clone())
}

fn resolve_virtual_path(current_cwd: &str, raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stripped = trimmed
        .strip_prefix(r"\\?\")
        .or_else(|| trimmed.strip_prefix(r"\\.\"))
        .unwrap_or(trimmed);

    let mut stack: Vec<String> = Vec::new();
    let is_abs = if stripped.len() >= 2
        && stripped.as_bytes()[0].is_ascii_alphabetic()
        && stripped.as_bytes()[1] == b':'
    {
        true
    } else {
        stripped.starts_with('\\') || stripped.starts_with('/')
    };

    if !is_abs {
        let base = current_cwd
            .strip_prefix("C:")
            .or_else(|| current_cwd.strip_prefix("c:"))
            .unwrap_or(current_cwd);
        for seg in base.split(['\\', '/']) {
            if !seg.is_empty() && seg != "." {
                stack.push(seg.to_string());
            }
        }
    }

    let rel = if stripped.len() >= 2
        && stripped.as_bytes()[0].is_ascii_alphabetic()
        && stripped.as_bytes()[1] == b':'
    {
        &stripped[2..]
    } else {
        stripped
    };

    for seg in rel.split(['\\', '/']) {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other.to_string()),
        }
    }

    Some(stack.join("/"))
}

unsafe extern "win64" fn win64_putenv_s(varname: *const u8, value_string: *const u8) -> i32 {
    if varname.is_null() || value_string.is_null() {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `varname` and `value_string`.
    let name = unsafe { read_cstr_lossy(varname) };
    if name.is_empty() || name.contains('=') {
        set_errno_val(EINVAL);
        return EINVAL;
    }
    // SAFETY: caller guarantees NUL-terminated `value_string`.
    let value = unsafe { read_cstr_lossy(value_string) };
    let key = name.to_ascii_uppercase();
    let mut guard = VIRTUAL_ENV.lock().unwrap_or_else(|e| e.into_inner());
    if value.is_empty() {
        guard.remove(&key);
    } else {
        guard.insert(key, (name, value));
    }
    0
}

unsafe extern "win64" fn win64_wgetcwd(buffer: *mut u16, maxlen: i32) -> *mut u16 {
    if maxlen < 0 {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    let cwd = VIRTUAL_CWD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let mut wide: Vec<u16> = cwd.encode_utf16().collect();
    wide.push(0);

    if buffer.is_null() {
        let alloc_elems = wide.len().max(maxlen as usize);
        let byte_len = alloc_elems.saturating_mul(std::mem::size_of::<u16>());
        let ptr = win64_crt_malloc(byte_len) as *mut u16;
        if ptr.is_null() {
            set_errno_val(ENOMEM);
            return std::ptr::null_mut();
        }
        // SAFETY: `ptr` has at least `wide.len()` writable `u16` elements.
        unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len()) };
        return ptr;
    }

    if wide.len() > maxlen as usize {
        set_errno_val(ERANGE);
        return std::ptr::null_mut();
    }
    // SAFETY: `buffer` has at least `maxlen >= wide.len()` writable `u16` elements.
    unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), buffer, wide.len()) };
    buffer
}

unsafe extern "win64" fn win64_wchdir(dirname: *const u16) -> i32 {
    if dirname.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated UTF-16 `dirname`.
    let raw = unsafe { read_wstr_lossy(dirname) };
    let mut guard = VIRTUAL_CWD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(vfs_rel) = resolve_virtual_path(&guard, &raw) else {
        set_errno_val(ENOENT);
        return -1;
    };

    if !vfs_rel.is_empty()
        && let Some(ctx) = KernelContext::current()
    {
        match ctx.vfs().stat(&vfs_rel) {
            Ok(meta) if meta.kind == VfsNodeKind::Directory => {}
            Ok(_) => {
                set_errno_val(ENOTDIR);
                return -1;
            }
            Err(_) => {
                set_errno_val(ENOENT);
                return -1;
            }
        }
    }

    if vfs_rel.is_empty() {
        *guard = String::from("C:\\");
    } else {
        *guard = format!("C:\\{}", vfs_rel.replace('/', "\\"));
    }
    0
}

unsafe extern "win64" fn win64_wremove(path: *const u16) -> i32 {
    if path.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated UTF-16 `path`.
    let raw = unsafe { read_wstr_lossy(path) };
    if raw.is_empty() {
        set_errno_val(EINVAL);
        return -1;
    }
    set_errno_val(EROFS);
    -1
}

unsafe extern "win64" fn win64_wrename(oldname: *const u16, newname: *const u16) -> i32 {
    if oldname.is_null() || newname.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated UTF-16 strings.
    let old_s = unsafe { read_wstr_lossy(oldname) };
    // SAFETY: caller guarantees NUL-terminated UTF-16 strings.
    let new_s = unsafe { read_wstr_lossy(newname) };
    if old_s.is_empty() || new_s.is_empty() {
        set_errno_val(EINVAL);
        return -1;
    }
    set_errno_val(EACCES);
    -1
}

unsafe extern "win64" fn win64_wrmdir(dirname: *const u16) -> i32 {
    if dirname.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated UTF-16 `dirname`.
    let raw = unsafe { read_wstr_lossy(dirname) };
    if raw.is_empty() {
        set_errno_val(EINVAL);
        return -1;
    }
    set_errno_val(EROFS);
    -1
}

/// Register virtual environment & filesystem tail exports on `ucrtbase`.
pub(super) fn register(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 6] = [
        ("_putenv_s", win64_putenv_s as *const () as usize),
        ("_wgetcwd", win64_wgetcwd as *const () as usize),
        ("_wchdir", win64_wchdir as *const () as usize),
        ("_wremove", win64_wremove as *const () as usize),
        ("_wrename", win64_wrename as *const () as usize),
        ("_wrmdir", win64_wrmdir as *const () as usize),
    ];
    for (name, addr) in fns {
        registry.register_fn("ucrtbase", name, addr);
    }
}
