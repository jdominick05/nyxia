//! Clean-room UCRT `api-ms-win-crt-environment-*` and `api-ms-win-crt-filesystem-*` tail HLE exports.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use nyxia_vfs::VfsNodeKind;

use crate::exports::ExportRegistry;
use crate::kernel::KernelContext;
use crate::kernel::abi::win64_crt_malloc;

use super::{EACCES, EINVAL, ENOENT, ENOMEM, ENOTDIR, ERANGE, EROFS, set_errno_val};

struct VirtualProcessFs {
    env: BTreeMap<String, (String, String)>,
    cwd: String,
}

impl Default for VirtualProcessFs {
    fn default() -> Self {
        Self {
            env: BTreeMap::new(),
            cwd: String::from("C:\\"),
        }
    }
}

/// Sandboxed per-`KernelContext` virtual environment and CWD.
/// Entries for dropped `KernelContext`s (`strong_count() == 0`) are pruned on access so
/// reused allocator addresses never inherit stale state.
static PROCESS_FS_STATES: LazyLock<Mutex<Vec<(Option<Weak<KernelContext>>, VirtualProcessFs)>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

fn with_process_fs<R>(f: impl FnOnce(&mut VirtualProcessFs) -> R) -> R {
    let current = KernelContext::current();
    let mut guard = PROCESS_FS_STATES.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(weak, _)| weak.as_ref().is_none_or(|w| w.strong_count() > 0));

    let idx = match current {
        Some(ref ctx) => {
            let ctx_weak = Arc::downgrade(ctx);
            if let Some(pos) = guard.iter().position(|(w, _)| {
                w.as_ref()
                    .is_some_and(|existing| existing.ptr_eq(&ctx_weak))
            }) {
                pos
            } else {
                guard.push((Some(ctx_weak), VirtualProcessFs::default()));
                guard.len() - 1
            }
        }
        None => {
            if let Some(pos) = guard.iter().position(|(w, _)| w.is_none()) {
                pos
            } else {
                guard.push((None, VirtualProcessFs::default()));
                guard.len() - 1
            }
        }
    };
    f(&mut guard[idx].1)
}

/// Resolve a potentially relative guest path against the active context's virtual CWD.
pub(crate) fn resolve_guest_path_with_cwd(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let cwd = with_process_fs(|s| s.cwd.clone());
    match resolve_virtual_path(&cwd, trimmed) {
        Some(rel) if rel.is_empty() => String::from("C:\\"),
        Some(rel) => format!("C:\\{}", rel.replace('/', "\\")),
        None => trimmed.to_string(),
    }
}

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
    with_process_fs(|s| {
        s.env
            .get(&name.to_ascii_uppercase())
            .map(|(_, val)| val.clone())
    })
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

nyxia_guest_fn! {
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
    let env_key = name.to_ascii_uppercase();
    with_process_fs(|state| {
        if value.is_empty() {
            state.env.remove(&env_key);
        } else {
            state.env.insert(env_key, (name, value));
        }
    });
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wgetcwd(buffer: *mut u16, maxlen: i32) -> *mut u16 {
    if maxlen < 0 {
        set_errno_val(EINVAL);
        return std::ptr::null_mut();
    }
    let cwd = with_process_fs(|s| s.cwd.clone());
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
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wchdir(dirname: *const u16) -> i32 {
    if dirname.is_null() {
        set_errno_val(EINVAL);
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated UTF-16 `dirname`.
    let raw = unsafe { read_wstr_lossy(dirname) };
    let cwd = with_process_fs(|s| s.cwd.clone());
    let Some(vfs_rel) = resolve_virtual_path(&cwd, &raw) else {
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

    let next_cwd = if vfs_rel.is_empty() {
        String::from("C:\\")
    } else {
        format!("C:\\{}", vfs_rel.replace('/', "\\"))
    };
    with_process_fs(|s| s.cwd = next_cwd);
    0
}
}

fn read_only_fs_errno(raw: &str, ro_err: i32) -> i32 {
    if let Some(ctx) = KernelContext::current() {
        let resolved = resolve_guest_path_with_cwd(raw);
        if let Ok(vfs_path) = crate::kernel::translate_guest_path(&resolved)
            && ctx.vfs().stat(&vfs_path).is_err()
        {
            return ENOENT;
        }
    }
    ro_err
}

nyxia_guest_fn! {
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
    set_errno_val(read_only_fs_errno(&raw, EROFS));
    -1
}
}

nyxia_guest_fn! {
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
    set_errno_val(read_only_fs_errno(&old_s, EACCES));
    -1
}
}

nyxia_guest_fn! {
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
    set_errno_val(read_only_fs_errno(&raw, EROFS));
    -1
}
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
