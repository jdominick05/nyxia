use std::ffi::c_void;
use std::sync::atomic::Ordering;

use nyxia_vfs::{VfsMetadata, VfsNodeKind};

use crate::handles::HleHandle;
use crate::heap::HEAP_ZERO_MEMORY;
use crate::kernel::{
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, KernelContext, abi, translate_guest_path,
};

use super::common::{
    ERROR_NO_MORE_FILES, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_READONLY,
    FILETIME, FILETIME_UNIX_DIFF_100NS, FIND_HANDLES, FindSearchState, INVALID_FILE_ATTRIBUTES,
    NEXT_FIND_HANDLE, WIN32_FILE_ATTRIBUTE_DATA, WIN32_FIND_DATAW, current_filetime_u64, read_cstr,
    read_wstr, set_last_error, u64_to_filetime,
};

// --- Filesystem & FindFirst/FindNext ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_create_directory_w(
    _lp_path_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_delete_file_w(_lp_file_name: *const u16) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_remove_directory_w(_lp_path_name: *const u16) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_move_file_ex_w(
    _lp_existing_file_name: *const u16,
    _lp_new_file_name: *const u16,
    _dw_flags: u32,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_file_attributes_w(
    _lp_file_name: *const u16,
    _dw_file_attributes: u32,
) -> i32 {
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_flush_file_buffers(_h_file: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_end_of_file(_h_file: usize) -> i32 {
    1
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

fn vfs_attributes(path: &str) -> Option<(u32, u64)> {
    let ctx = KernelContext::current()?;
    let vfs_path = translate_guest_path(path).ok()?;
    let meta = ctx.vfs().stat(&vfs_path).ok()?;
    let attrs = match meta.kind {
        VfsNodeKind::Directory => FILE_ATTRIBUTE_DIRECTORY,
        VfsNodeKind::File => FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
    };
    Some((attrs, meta.size))
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_file_attributes_a(lp_file_name: *const u8) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated string.
    let path = unsafe { read_cstr(lp_file_name) };
    if let Some((attrs, _)) = vfs_attributes(&path) {
        set_last_error(ERROR_SUCCESS);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("GetFileAttributesA(\"{path}\") -> {attrs:#x}"));
        }
        attrs
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetFileAttributesA(\"{path}\") -> INVALID_FILE_ATTRIBUTES"
            ));
        }
        INVALID_FILE_ATTRIBUTES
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
    if let Some((attrs, _)) = vfs_attributes(&path) {
        set_last_error(ERROR_SUCCESS);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("GetFileAttributesW(\"{path}\") -> {attrs:#x}"));
        }
        attrs
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetFileAttributesW(\"{path}\") -> INVALID_FILE_ATTRIBUTES"
            ));
        }
        INVALID_FILE_ATTRIBUTES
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
    let Some((attrs, size)) = vfs_attributes(&path) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetFileAttributesExW(\"{path}\") -> 0 (not found)"
            ));
        }
        return 0;
    };
    let ft = u64_to_filetime(FILETIME_UNIX_DIFF_100NS);
    // SAFETY: `lp_file_information` is non-null.
    unsafe {
        *lp_file_information = WIN32_FILE_ATTRIBUTE_DATA {
            dw_file_attributes: attrs,
            ft_creation_time: ft,
            ft_last_access_time: ft,
            ft_last_write_time: ft,
            n_file_size_high: (size >> 32) as u32,
            n_file_size_low: size as u32,
        };
    }
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "GetFileAttributesExW(\"{path}\") -> 1 (attrs={attrs:#x}, size={size})"
        ));
    }
    1
}
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p = pattern.to_ascii_lowercase();
    let n = name.to_ascii_lowercase();
    if p == "*" || p == "*.*" {
        return true;
    }
    if let Some(suffix) = p.strip_prefix('*') {
        return n.ends_with(suffix);
    }
    if let Some(prefix) = p.strip_suffix('*') {
        return n.starts_with(prefix);
    }
    p == n
}

fn write_find_data(out: &mut WIN32_FIND_DATAW, name: &str, meta: &VfsMetadata) {
    *out = WIN32_FIND_DATAW::default();
    out.dw_file_attributes = match meta.kind {
        VfsNodeKind::Directory => FILE_ATTRIBUTE_DIRECTORY,
        VfsNodeKind::File => FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
    };
    let ft = u64_to_filetime(FILETIME_UNIX_DIFF_100NS);
    out.ft_creation_time = ft;
    out.ft_last_access_time = ft;
    out.ft_last_write_time = ft;
    out.n_file_size_high = (meta.size >> 32) as u32;
    out.n_file_size_low = meta.size as u32;
    for (i, unit) in name.encode_utf16().take(259).enumerate() {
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
    let mut matched = Vec::new();
    for entry in dir_entries {
        if wildcard_match(pattern, &entry.name) {
            let full = if dir.is_empty() {
                entry.name.clone()
            } else {
                format!("{dir}/{}", entry.name)
            };
            if let Ok(meta) = ctx.vfs().stat(&full) {
                matched.push((entry.name, meta));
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
    unsafe { write_find_data(&mut *lp_find_file_data, &matched[0].0, &matched[0].1) };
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
    let (name, meta) = &state.entries[state.index];
    // SAFETY: `lp_find_file_data` is non-null.
    unsafe { write_find_data(&mut *lp_find_file_data, name, meta) };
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
        .map(|state| state.size)
    {
        Ok(size) => {
            let ft = u64_to_filetime(current_filetime_u64());
            // SAFETY: Caller guarantees `lp_file_information` is writable.
            unsafe {
                *lp_file_information = BY_HANDLE_FILE_INFORMATION {
                    dw_file_attributes: FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
                    ft_creation_time: ft,
                    ft_last_access_time: ft,
                    ft_last_write_time: ft,
                    dw_volume_serial_number: 0x4E59_5831,
                    n_file_size_high: (size >> 32) as u32,
                    n_file_size_low: size as u32,
                    n_number_of_links: 1,
                    n_file_index_high: (h_file >> 32) as u32,
                    n_file_index_low: h_file as u32,
                };
            }
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileInformationByHandle(h={h_file:#x}) -> 1 (size={size})"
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
