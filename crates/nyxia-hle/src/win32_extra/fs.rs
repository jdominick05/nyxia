use std::ffi::c_void;
use std::fs;
use std::io::ErrorKind;
use std::sync::atomic::Ordering;

use nyxia_vfs::VfsNodeKind;

use crate::handles::HleHandle;
use crate::heap::HEAP_ZERO_MEMORY;
use crate::kernel::{
    ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_DIRECTORY, ERROR_FILE_NOT_FOUND,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_SAME_DEVICE, ERROR_PATH_NOT_FOUND,
    ERROR_SUCCESS, GuestPathRoute, KernelContext, abi, get_last_error, io_err_to_win32,
    is_symlink_or_reparse, missing_path_win32_error, parse_guest_path_route, translate_guest_path,
};

use super::common::{
    ERROR_NO_MORE_FILES, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_READONLY,
    FILETIME, FILETIME_UNIX_DIFF_100NS, FIND_HANDLES, FindEntryData, FindSearchState,
    INVALID_FILE_ATTRIBUTES, NEXT_FIND_HANDLE, WIN32_FILE_ATTRIBUTE_DATA, WIN32_FIND_DATAW,
    current_filetime_u64, read_cstr, read_wstr, set_last_error, systemtime_to_filetime_u64,
    u64_to_filetime,
};

const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;

fn meta_times_or_epoch(meta: &fs::Metadata) -> (u64, u64, u64) {
    let ct = meta
        .created()
        .map(systemtime_to_filetime_u64)
        .unwrap_or(FILETIME_UNIX_DIFF_100NS);
    let at = meta
        .accessed()
        .map(systemtime_to_filetime_u64)
        .unwrap_or(FILETIME_UNIX_DIFF_100NS);
    let wt = meta
        .modified()
        .map(systemtime_to_filetime_u64)
        .unwrap_or(FILETIME_UNIX_DIFF_100NS);
    (ct, at, wt)
}

// --- Filesystem & FindFirst/FindNext ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_create_directory_w(
    lp_path_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    if lp_path_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_path_name) };
    let (drive, rel) = match parse_guest_path_route(&path) {
        Ok(GuestPathRoute::Writable { drive, rel }) => (drive, rel),
        Ok(GuestPathRoute::TitleVfs) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    if rel.is_empty() {
        set_last_error(ERROR_ALREADY_EXISTS);
        return 0;
    }
    let Ok((_, host_path)) = ctx.resolve_sandboxed_path(drive, &rel).map_err(|code| {
        set_last_error(code);
    }) else {
        return 0;
    };
    match host_path.parent() {
        Some(parent) => match fs::symlink_metadata(parent) {
            Ok(meta) if is_symlink_or_reparse(&meta) => {
                set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
            Ok(meta) if meta.is_dir() => {}
            _ => {
                set_last_error(ERROR_PATH_NOT_FOUND);
                return 0;
            }
        },
        None => {
            set_last_error(ERROR_PATH_NOT_FOUND);
            return 0;
        }
    }
    match fs::create_dir(&host_path) {
        Ok(()) => {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!("CreateDirectoryW(\"{path}\") -> 1"));
            }
            1
        }
        Err(e) => {
            let code = io_err_to_win32(&e, Some(&host_path));
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "CreateDirectoryW(\"{path}\") -> 0 (err={code})"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_delete_file_w(lp_file_name: *const u16) -> i32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    let (drive, rel) = match parse_guest_path_route(&path) {
        Ok(GuestPathRoute::Writable { drive, rel }) => (drive, rel),
        Ok(GuestPathRoute::TitleVfs) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    if rel.is_empty() {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let Ok((_, host_path)) = ctx.resolve_sandboxed_path(drive, &rel).map_err(|code| {
        set_last_error(code);
    }) else {
        return 0;
    };
    match fs::symlink_metadata(&host_path) {
        Ok(meta) if is_symlink_or_reparse(&meta) || meta.is_dir() => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            set_last_error(missing_path_win32_error(&host_path));
            return 0;
        }
        Err(e) => {
            set_last_error(io_err_to_win32(&e, Some(&host_path)));
            return 0;
        }
    }
    match fs::remove_file(&host_path) {
        Ok(()) => {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!("DeleteFileW(\"{path}\") -> 1"));
            }
            1
        }
        Err(e) => {
            let code = io_err_to_win32(&e, Some(&host_path));
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "DeleteFileW(\"{path}\") -> 0 (err={code})"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_remove_directory_w(lp_path_name: *const u16) -> i32 {
    if lp_path_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_path_name) };
    let (drive, rel) = match parse_guest_path_route(&path) {
        Ok(GuestPathRoute::Writable { drive, rel }) => (drive, rel),
        Ok(GuestPathRoute::TitleVfs) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    if rel.is_empty() {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let Ok((_, host_path)) = ctx.resolve_sandboxed_path(drive, &rel).map_err(|code| {
        set_last_error(code);
    }) else {
        return 0;
    };
    match fs::symlink_metadata(&host_path) {
        Ok(meta) if is_symlink_or_reparse(&meta) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Ok(meta) if !meta.is_dir() => {
            set_last_error(ERROR_DIRECTORY);
            return 0;
        }
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            set_last_error(missing_path_win32_error(&host_path));
            return 0;
        }
        Err(e) => {
            set_last_error(io_err_to_win32(&e, Some(&host_path)));
            return 0;
        }
    }
    match fs::remove_dir(&host_path) {
        Ok(()) => {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!("RemoveDirectoryW(\"{path}\") -> 1"));
            }
            1
        }
        Err(e) => {
            let code = io_err_to_win32(&e, Some(&host_path));
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "RemoveDirectoryW(\"{path}\") -> 0 (err={code})"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_move_file_ex_w(
    lp_existing_file_name: *const u16,
    lp_new_file_name: *const u16,
    dw_flags: u32,
) -> i32 {
    if lp_existing_file_name.is_null() || lp_new_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: caller guarantees NUL-terminated wide strings.
    let src_raw = unsafe { read_wstr(lp_existing_file_name) };
    let dst_raw = unsafe { read_wstr(lp_new_file_name) };
    let (src_drive, src_rel) = match parse_guest_path_route(&src_raw) {
        Ok(GuestPathRoute::Writable { drive, rel }) => (drive, rel),
        Ok(GuestPathRoute::TitleVfs) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let (dst_drive, dst_rel) = match parse_guest_path_route(&dst_raw) {
        Ok(GuestPathRoute::Writable { drive, rel }) => (drive, rel),
        Ok(GuestPathRoute::TitleVfs) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    if src_drive != dst_drive {
        set_last_error(ERROR_NOT_SAME_DEVICE);
        return 0;
    }
    if src_rel.is_empty() || dst_rel.is_empty() {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let Ok((_, src_path)) = ctx.resolve_sandboxed_path(src_drive, &src_rel).map_err(|code| {
        set_last_error(code);
    }) else {
        return 0;
    };
    let Ok((_, dst_path)) = ctx.resolve_sandboxed_path(dst_drive, &dst_rel).map_err(|code| {
        set_last_error(code);
    }) else {
        return 0;
    };
    let src_meta = match fs::symlink_metadata(&src_path) {
        Ok(m) if is_symlink_or_reparse(&m) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            set_last_error(missing_path_win32_error(&src_path));
            return 0;
        }
        Err(e) => {
            set_last_error(io_err_to_win32(&e, Some(&src_path)));
            return 0;
        }
    };
    match dst_path.parent() {
        Some(parent) => match fs::symlink_metadata(parent) {
            Ok(meta) if is_symlink_or_reparse(&meta) => {
                set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
            Ok(meta) if meta.is_dir() => {}
            _ => {
                set_last_error(ERROR_PATH_NOT_FOUND);
                return 0;
            }
        },
        None => {
            set_last_error(ERROR_PATH_NOT_FOUND);
            return 0;
        }
    }
    let replace_existing = (dw_flags & MOVEFILE_REPLACE_EXISTING) != 0;
    if src_path != dst_path {
        if let Ok(dst_meta) = fs::symlink_metadata(&dst_path) {
            if is_symlink_or_reparse(&dst_meta) {
                set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
            if !replace_existing {
                set_last_error(ERROR_ALREADY_EXISTS);
                return 0;
            }
            if dst_meta.is_dir() || src_meta.is_dir() {
                set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
        }
    }
    match fs::rename(&src_path, &dst_path) {
        Ok(()) => {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "MoveFileExW(\"{src_raw}\", \"{dst_raw}\", flags={dw_flags:#x}) -> 1"
                ));
            }
            1
        }
        Err(e) => {
            let code = io_err_to_win32(&e, Some(&dst_path));
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "MoveFileExW(\"{src_raw}\", \"{dst_raw}\", flags={dw_flags:#x}) -> 0 (err={code})"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_file_attributes_w(
    lp_file_name: *const u16,
    _dw_file_attributes: u32,
) -> i32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    if let Err(code) = parse_guest_path_route(&path) {
        set_last_error(code);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_flush_file_buffers(h_file: usize) -> i32 {
    let std_out = abi::win64_get_std_handle((-11i32) as u32) as usize;
    let std_err = abi::win64_get_std_handle((-12i32) as u32) as usize;
    if h_file == std_out || h_file == std_err {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let ok = i32::from(ctx.flush_file_buffers(h_file as u64).is_ok());
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "FlushFileBuffers(h={h_file:#x}) -> {ok} (err={})",
            get_last_error()
        ));
    }
    ok
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_end_of_file(h_file: usize) -> i32 {
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let ok = i32::from(ctx.set_end_of_file(h_file as u64).is_ok());
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "SetEndOfFile(h={h_file:#x}) -> {ok} (err={})",
            get_last_error()
        ));
    }
    ok
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_file_time(
    _h_file: usize,
    _lp_creation_time: *const FILETIME,
    _lp_last_access_time: *const FILETIME,
    _lp_last_write_time: *const FILETIME,
) -> i32 {
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_file_time(
    _h_file: usize,
    lp_creation_time: *mut FILETIME,
    lp_last_access_time: *mut FILETIME,
    lp_last_write_time: *mut FILETIME,
) -> i32 {
    let ft = u64_to_filetime(current_filetime_u64());
    if !lp_creation_time.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_creation_time = ft };
    }
    if !lp_last_access_time.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_last_access_time = ft };
    }
    if !lp_last_write_time.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_last_write_time = ft };
    }
    1
}
}

struct FileAttrInfo {
    attributes: u32,
    size: u64,
    creation_time: u64,
    last_access_time: u64,
    last_write_time: u64,
}

fn query_file_attributes(path: &str) -> Result<FileAttrInfo, u32> {
    let ctx = KernelContext::current().ok_or(ERROR_FILE_NOT_FOUND)?;
    match parse_guest_path_route(path)? {
        GuestPathRoute::Writable { drive, rel } => {
            let (_, host_path) = ctx.resolve_sandboxed_path(drive, &rel)?;
            let meta = fs::symlink_metadata(&host_path).map_err(|e| {
                if e.kind() == ErrorKind::NotFound {
                    missing_path_win32_error(&host_path)
                } else {
                    io_err_to_win32(&e, Some(&host_path))
                }
            })?;
            if is_symlink_or_reparse(&meta) {
                return Err(ERROR_ACCESS_DENIED);
            }
            let (creation_time, last_access_time, last_write_time) = meta_times_or_epoch(&meta);
            let (attributes, size) = if meta.is_dir() {
                (FILE_ATTRIBUTE_DIRECTORY, 0)
            } else {
                (FILE_ATTRIBUTE_NORMAL, meta.len())
            };
            Ok(FileAttrInfo {
                attributes,
                size,
                creation_time,
                last_access_time,
                last_write_time,
            })
        }
        GuestPathRoute::TitleVfs => {
            let vfs_path = translate_guest_path(path).map_err(|_| ERROR_FILE_NOT_FOUND)?;
            let meta = ctx
                .vfs()
                .stat(&vfs_path)
                .map_err(|_| ERROR_FILE_NOT_FOUND)?;
            let attributes = match meta.kind {
                VfsNodeKind::Directory => FILE_ATTRIBUTE_DIRECTORY,
                VfsNodeKind::File => FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
            };
            Ok(FileAttrInfo {
                attributes,
                size: meta.size,
                creation_time: FILETIME_UNIX_DIFF_100NS,
                last_access_time: FILETIME_UNIX_DIFF_100NS,
                last_write_time: FILETIME_UNIX_DIFF_100NS,
            })
        }
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_file_attributes_a(lp_file_name: *const u8) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated string.
    let path = unsafe { read_cstr(lp_file_name) };
    match query_file_attributes(&path) {
        Ok(info) => {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileAttributesA(\"{path}\") -> {:#x}",
                    info.attributes
                ));
            }
            info.attributes
        }
        Err(code) => {
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileAttributesA(\"{path}\") -> INVALID_FILE_ATTRIBUTES (err={code})"
                ));
            }
            INVALID_FILE_ATTRIBUTES
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_file_attributes_w(lp_file_name: *const u16) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    match query_file_attributes(&path) {
        Ok(info) => {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileAttributesW(\"{path}\") -> {:#x}",
                    info.attributes
                ));
            }
            info.attributes
        }
        Err(code) => {
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileAttributesW(\"{path}\") -> INVALID_FILE_ATTRIBUTES (err={code})"
                ));
            }
            INVALID_FILE_ATTRIBUTES
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_file_attributes_ex_w(
    lp_file_name: *const u16,
    _f_info_level_id: i32,
    lp_file_information: *mut WIN32_FILE_ATTRIBUTE_DATA,
) -> i32 {
    if lp_file_name.is_null() || lp_file_information.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    let info = match query_file_attributes(&path) {
        Ok(info) => info,
        Err(code) => {
            set_last_error(code);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileAttributesExW(\"{path}\") -> 0 (err={code})"
                ));
            }
            return 0;
        }
    };
    // SAFETY: `lp_file_information` is non-null.
    unsafe {
        *lp_file_information = WIN32_FILE_ATTRIBUTE_DATA {
            dw_file_attributes: info.attributes,
            ft_creation_time: u64_to_filetime(info.creation_time),
            ft_last_access_time: u64_to_filetime(info.last_access_time),
            ft_last_write_time: u64_to_filetime(info.last_write_time),
            n_file_size_high: (info.size >> 32) as u32,
            n_file_size_low: info.size as u32,
        };
    }
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "GetFileAttributesExW(\"{path}\") -> 1 (attrs={:#x}, size={})",
            info.attributes, info.size
        ));
    }
    1
}
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p: Vec<u8> = pattern.to_ascii_lowercase().into_bytes();
    let n: Vec<u8> = name.to_ascii_lowercase().into_bytes();
    if p == b"*" || p == b"*.*" {
        return true;
    }
    let (mut pi, mut ni) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ni = 0usize;
    while ni < n.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            star_ni = ni;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ni += 1;
            ni = star_ni;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn write_find_data(out: &mut WIN32_FIND_DATAW, entry: &FindEntryData) {
    *out = WIN32_FIND_DATAW::default();
    out.dw_file_attributes = entry.attributes;
    out.ft_creation_time = u64_to_filetime(entry.creation_time);
    out.ft_last_access_time = u64_to_filetime(entry.last_access_time);
    out.ft_last_write_time = u64_to_filetime(entry.last_write_time);
    out.n_file_size_high = (entry.size >> 32) as u32;
    out.n_file_size_low = entry.size as u32;
    for (i, unit) in entry.name.encode_utf16().take(259).enumerate() {
        out.c_file_name[i] = unit;
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_find_first_file_w(
    lp_file_name: *const u16,
    lp_find_file_data: *mut WIN32_FIND_DATAW,
) -> isize {
    if lp_file_name.is_null() || lp_find_file_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return -1;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return -1;
    };
    // SAFETY: caller guarantees NUL-terminated wide string.
    let raw = unsafe { read_wstr(lp_file_name) };
    let mut matched: Vec<FindEntryData> = Vec::new();
    match parse_guest_path_route(&raw) {
        Err(code) => {
            set_last_error(code);
            return -1;
        }
        Ok(GuestPathRoute::Writable { drive, rel }) => {
            if rel.is_empty() {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return -1;
            }
            let (dir, pattern) = match rel.rsplit_once('/') {
                Some((d, p)) => (d, p),
                None => ("", rel.as_str()),
            };
            let Ok((_, host_dir)) = ctx.resolve_sandboxed_path(drive, dir).map_err(|code| {
                set_last_error(code);
            }) else {
                return -1;
            };
            let read_dir = match fs::read_dir(&host_dir) {
                Ok(rd) => rd,
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    set_last_error(ERROR_PATH_NOT_FOUND);
                    return -1;
                }
                Err(e) => {
                    set_last_error(io_err_to_win32(&e, Some(&host_dir)));
                    return -1;
                }
            };
            for item in read_dir.flatten() {
                let name = item.file_name().to_string_lossy().into_owned();
                if !wildcard_match(pattern, &name) {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(item.path()) else {
                    continue;
                };
                if is_symlink_or_reparse(&meta) {
                    continue;
                }
                let (creation_time, last_access_time, last_write_time) = meta_times_or_epoch(&meta);
                let (attributes, size) = if meta.is_dir() {
                    (FILE_ATTRIBUTE_DIRECTORY, 0)
                } else {
                    (FILE_ATTRIBUTE_NORMAL, meta.len())
                };
                matched.push(FindEntryData {
                    name,
                    attributes,
                    size,
                    creation_time,
                    last_access_time,
                    last_write_time,
                });
            }
            matched.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
        }
        Ok(GuestPathRoute::TitleVfs) => {
            let Ok(vfs_path) = translate_guest_path(&raw) else {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return -1;
            };
            let (dir, pattern) = match vfs_path.rsplit_once('/') {
                Some((d, p)) => (d, p),
                None => ("", vfs_path.as_str()),
            };
            let Ok(dir_entries) = ctx.vfs().read_dir(dir) else {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return -1;
            };
            for entry in dir_entries {
                if wildcard_match(pattern, &entry.name) {
                    let full = if dir.is_empty() {
                        entry.name.clone()
                    } else {
                        format!("{dir}/{}", entry.name)
                    };
                    if let Ok(meta) = ctx.vfs().stat(&full) {
                        let attributes = match meta.kind {
                            VfsNodeKind::Directory => FILE_ATTRIBUTE_DIRECTORY,
                            VfsNodeKind::File => FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
                        };
                        matched.push(FindEntryData {
                            name: entry.name,
                            attributes,
                            size: meta.size,
                            creation_time: FILETIME_UNIX_DIFF_100NS,
                            last_access_time: FILETIME_UNIX_DIFF_100NS,
                            last_write_time: FILETIME_UNIX_DIFF_100NS,
                        });
                    }
                }
            }
        }
    }
    if matched.is_empty() {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("FindFirstFileW(\"{raw}\") -> -1 (no match)"));
        }
        return -1;
    }
    // SAFETY: `lp_find_file_data` is non-null.
    unsafe { write_find_data(&mut *lp_find_file_data, &matched[0]) };
    let handle = NEXT_FIND_HANDLE.fetch_add(1, Ordering::Relaxed);
    let count = matched.len();
    FIND_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            handle,
            FindSearchState {
                entries: matched,
                index: 1,
            },
        );
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "FindFirstFileW(\"{raw}\") -> {handle:#x} (matches={count})"
        ));
    }
    handle
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_find_next_file_w(
    h_find_file: isize,
    lp_find_file_data: *mut WIN32_FIND_DATAW,
) -> i32 {
    if lp_find_file_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut guard = FIND_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.get_mut(&h_find_file) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if state.index >= state.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let entry = &state.entries[state.index];
    // SAFETY: `lp_find_file_data` is non-null.
    unsafe { write_find_data(&mut *lp_find_file_data, entry) };
    state.index += 1;
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_find_close(h_find_file: isize) -> i32 {
    let removed = FIND_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&h_find_file);
    i32::from(removed.is_some())
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_disk_free_space_ex_w(
    _lp_directory_name: *const u16,
    lp_free_bytes_available_to_caller: *mut u64,
    lp_total_number_of_bytes: *mut u64,
    lp_total_number_of_free_bytes: *mut u64,
) -> i32 {
    const TOTAL: u64 = 512 * 1024 * 1024 * 1024;
    const FREE: u64 = 256 * 1024 * 1024 * 1024;
    if !lp_free_bytes_available_to_caller.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_free_bytes_available_to_caller = FREE };
    }
    if !lp_total_number_of_bytes.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_total_number_of_bytes = TOTAL };
    }
    if !lp_total_number_of_free_bytes.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_total_number_of_free_bytes = FREE };
    }
    1
}
}

// ============================================================================
// Milestone 6J: Files / Handles / Heap (11)
// ============================================================================

/// Win32 `BY_HANDLE_FILE_INFORMATION` (`#[repr(C)]`, 52 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BY_HANDLE_FILE_INFORMATION {
    /// File attributes bitmask.
    pub dw_file_attributes: u32,
    /// Creation time.
    pub ft_creation_time: FILETIME,
    /// Last access time.
    pub ft_last_access_time: FILETIME,
    /// Last write time.
    pub ft_last_write_time: FILETIME,
    /// Volume serial number.
    pub dw_volume_serial_number: u32,
    /// High 32 bits of file size.
    pub n_file_size_high: u32,
    /// Low 32 bits of file size.
    pub n_file_size_low: u32,
    /// Number of links.
    pub n_number_of_links: u32,
    /// High 32 bits of file index.
    pub n_file_index_high: u32,
    /// Low 32 bits of file index.
    pub n_file_index_low: u32,
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_find_first_file_ex_w(
    lp_file_name: *const u16,
    _f_info_level_id: u32,
    lp_find_file_data: *mut WIN32_FIND_DATAW,
    _f_search_op: u32,
    _lp_search_filter: *mut c_void,
    _dw_additional_flags: u32,
) -> isize {
    unsafe { win64_find_first_file_w(lp_file_name, lp_find_file_data) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_file_information_by_handle(
    h_file: u64,
    lp_file_information: *mut BY_HANDLE_FILE_INFORMATION,
) -> i32 {
    if lp_file_information.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match ctx
        .handles()
        .get_file(HleHandle::from_raw(h_file))
        .and_then(|state| {
            state
                .query_metadata()
                .map_err(|_| crate::error::HleError::InvalidHandle(h_file))
        }) {
        Ok(meta) => {
            let now = current_filetime_u64();
            let (attrs, ct, at, wt) = if meta.is_host {
                (
                    FILE_ATTRIBUTE_NORMAL,
                    meta.creation_time
                        .map(systemtime_to_filetime_u64)
                        .unwrap_or(FILETIME_UNIX_DIFF_100NS),
                    meta.last_access_time
                        .map(systemtime_to_filetime_u64)
                        .unwrap_or(FILETIME_UNIX_DIFF_100NS),
                    meta.last_write_time
                        .map(systemtime_to_filetime_u64)
                        .unwrap_or(FILETIME_UNIX_DIFF_100NS),
                )
            } else {
                (FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY, now, now, now)
            };
            // SAFETY: Caller guarantees `lp_file_information` is writable.
            unsafe {
                *lp_file_information = BY_HANDLE_FILE_INFORMATION {
                    dw_file_attributes: attrs,
                    ft_creation_time: u64_to_filetime(ct),
                    ft_last_access_time: u64_to_filetime(at),
                    ft_last_write_time: u64_to_filetime(wt),
                    dw_volume_serial_number: 0x4E59_5831,
                    n_file_size_high: (meta.size >> 32) as u32,
                    n_file_size_low: meta.size as u32,
                    n_number_of_links: 1,
                    n_file_index_high: (h_file >> 32) as u32,
                    n_file_index_low: h_file as u32,
                };
            }
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileInformationByHandle(h={h_file:#x}) -> 1 (size={})",
                    meta.size
                ));
            }
            1
        }
        Err(_) => {
            set_last_error(ERROR_INVALID_HANDLE);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileInformationByHandle(h={h_file:#x}) -> 0"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_create_file2(
    lp_file_name: *const u16,
    dw_desired_access: u32,
    dw_share_mode: u32,
    dw_creation_disposition: u32,
    _p_create_ex_params: *const c_void,
) -> u64 {
    let handle = unsafe {
        abi::win64_create_file_w(
            lp_file_name,
            dw_desired_access,
            dw_share_mode,
            0,
            dw_creation_disposition,
            0,
            0,
        )
    };
    crate::trace::record_hle_call(format!(
        "CreateFile2(access={dw_desired_access:#x}, share={dw_share_mode:#x}, disp={dw_creation_disposition}) -> {handle:#x}"
    ));
    handle
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_temp_path_w(n_buffer_length: u32, lp_buffer: *mut u16) -> u32 {
    const TEMP_PATH: &str = "T:\\Temp\\";
    let units: Vec<u16> = TEMP_PATH.encode_utf16().collect();
    let needed = (units.len() + 1) as u32;
    if lp_buffer.is_null() || n_buffer_length < needed {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    // SAFETY: Caller guarantees `lp_buffer` has `n_buffer_length >= needed` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len());
        *lp_buffer.add(units.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    units.len() as u32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_copy_file2(
    _pwsz_existing_file_name: *const u16,
    _pwsz_new_file_name: *const u16,
    _p_extended_parameters: *const c_void,
) -> i32 {
    // Read-only VFS sandbox: never touch host disk.
    0x8007_0005u32 as i32 // HRESULT_FROM_WIN32(ERROR_ACCESS_DENIED)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_create_hard_link_w(
    _lp_file_name: *const u16,
    _lp_existing_file_name: *const u16,
    _lp_security_attributes: *mut c_void,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_create_symbolic_link_w(
    _lp_symlink_file_name: *const u16,
    _lp_target_file_name: *const u16,
    _dw_flags: u32,
) -> u8 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_file_pointer(
    h_file: u64,
    l_distance_to_move: i32,
    lp_distance_to_move_high: *mut i32,
    dw_move_method: u32,
) -> u32 {
    const INVALID_SET_FILE_POINTER: u32 = 0xFFFF_FFFF;
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return INVALID_SET_FILE_POINTER;
    };
    let distance = if lp_distance_to_move_high.is_null() {
        i64::from(l_distance_to_move)
    } else {
        // SAFETY: Caller guarantees `lp_distance_to_move_high` is readable and writable.
        let high = unsafe { *lp_distance_to_move_high };
        (i64::from(high) << 32) | i64::from(l_distance_to_move as u32)
    };
    match ctx.set_file_pointer_ex(h_file, distance, dw_move_method) {
        Ok(pos) => {
            if !lp_distance_to_move_high.is_null() {
                // SAFETY: Checked non-null above.
                unsafe { *lp_distance_to_move_high = (pos >> 32) as i32 };
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "SetFilePointer(h={h_file:#x}, dist={distance}, method={dw_move_method}) -> {pos}"
                ));
            }
            pos as u32
        }
        Err(_) => {
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "SetFilePointer(h={h_file:#x}, dist={distance}, method={dw_move_method}) -> INVALID"
                ));
            }
            INVALID_SET_FILE_POINTER
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_duplicate_handle(
    _h_source_process_handle: u64,
    h_source_handle: u64,
    _h_target_process_handle: u64,
    lp_target_handle: *mut u64,
    _dw_desired_access: u32,
    _b_inherit_handle: i32,
    dw_options: u32,
) -> i32 {
    const DUPLICATE_CLOSE_SOURCE: u32 = 0x0000_0001;
    const CURRENT_PROCESS_PSEUDO: u64 = u64::MAX;
    const CURRENT_THREAD_PSEUDO: u64 = u64::MAX - 1;

    if lp_target_handle.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };

    if h_source_handle == CURRENT_PROCESS_PSEUDO || h_source_handle == CURRENT_THREAD_PSEUDO {
        // SAFETY: Checked non-null above.
        unsafe { *lp_target_handle = h_source_handle };
        set_last_error(ERROR_SUCCESS);
        return 1;
    }

    let h = HleHandle::from_raw(h_source_handle);
    let handles = ctx.handles();
    let dup = if let Ok(ev) = handles.get_event(h) {
        Some(handles.insert_event(ev).raw())
    } else if let Ok(sem) = handles.get_semaphore(h) {
        Some(handles.insert_semaphore(sem).raw())
    } else if let Ok(mtx) = handles.get_mutex(h) {
        Some(handles.insert_mutex(mtx).raw())
    } else if let Ok(th) = handles.get_thread(h) {
        Some(handles.insert_thread(th).raw())
    } else if let Ok(file) = handles.get_file(h) {
        Some(handles.insert_file(file).raw())
    } else {
        None
    };

    let Some(new_raw) = dup else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if (dw_options & DUPLICATE_CLOSE_SOURCE) != 0 {
        let _ = handles.close(h);
    }
    // SAFETY: Checked non-null above.
    unsafe { *lp_target_handle = new_raw };
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_local_alloc(u_flags: u32, u_bytes: usize) -> usize {
    const LMEM_ZEROINIT: u32 = 0x0040;
    let heap_flags = if (u_flags & LMEM_ZEROINIT) != 0 {
        HEAP_ZERO_MEMORY
    } else {
        0
    };
    abi::win64_heap_alloc(abi::win64_get_process_heap(), heap_flags, u_bytes.max(1))
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_global_free(h_mem: usize) -> usize {
    if h_mem == 0 {
        return 0;
    }
    let ok = abi::win64_heap_free(abi::win64_get_process_heap(), 0, h_mem);
    if ok != 0 { 0 } else { h_mem }
}
}
