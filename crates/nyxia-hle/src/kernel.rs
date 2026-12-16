//! Core clean-room Win64 kernel HLE context (`KernelContext`) and `extern "win64"` ABI thunks.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nyxia_os::{
    ALLOCATION_GRANULARITY, EventResetMode, HostClock, HostEvent, HostMemory, MemoryProtection,
    VirtualRegion, WaitResult,
};
use nyxia_vfs::{TitleVfs, VfsError, normalize_path};

use crate::error::{HleError, HleResult};
use crate::exports::ExportRegistry;
use crate::handles::{FileHandleState, HandleTable, HleHandle, INVALID_HANDLE_VALUE};

/// Win32 `ERROR_SUCCESS`.
pub const ERROR_SUCCESS: u32 = 0;
/// Win32 `ERROR_FILE_NOT_FOUND`.
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
/// Win32 `ERROR_ACCESS_DENIED`.
pub const ERROR_ACCESS_DENIED: u32 = 5;
/// Win32 `ERROR_INVALID_HANDLE`.
pub const ERROR_INVALID_HANDLE: u32 = 6;
/// Win32 `ERROR_NOT_ENOUGH_MEMORY`.
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// Win32 `ERROR_INVALID_PARAMETER`.
pub const ERROR_INVALID_PARAMETER: u32 = 87;
/// Win32 `ERROR_NEGATIVE_SEEK`.
pub const ERROR_NEGATIVE_SEEK: u32 = 131;
/// Win32 `ERROR_ALREADY_EXISTS`.
pub const ERROR_ALREADY_EXISTS: u32 = 183;
/// Win32 `ERROR_INVALID_ADDRESS`.
pub const ERROR_INVALID_ADDRESS: u32 = 487;

/// Win32 `GENERIC_READ` access flag.
pub const GENERIC_READ: u32 = 0x8000_0000;
/// Win32 `GENERIC_WRITE` access flag.
pub const GENERIC_WRITE: u32 = 0x4000_0000;

/// Win32 `CREATE_NEW`.
pub const CREATE_NEW: u32 = 1;
/// Win32 `CREATE_ALWAYS`.
pub const CREATE_ALWAYS: u32 = 2;
/// Win32 `OPEN_EXISTING`.
pub const OPEN_EXISTING: u32 = 3;
/// Win32 `OPEN_ALWAYS`.
pub const OPEN_ALWAYS: u32 = 4;
/// Win32 `TRUNCATE_EXISTING`.
pub const TRUNCATE_EXISTING: u32 = 5;

/// Win32 `FILE_BEGIN`.
pub const FILE_BEGIN: u32 = 0;
/// Win32 `FILE_CURRENT`.
pub const FILE_CURRENT: u32 = 1;
/// Win32 `FILE_END`.
pub const FILE_END: u32 = 2;

/// Win32 `MEM_COMMIT`.
pub const MEM_COMMIT: u32 = 0x1000;
/// Win32 `MEM_RESERVE`.
pub const MEM_RESERVE: u32 = 0x2000;
/// Win32 `MEM_DECOMMIT`.
pub const MEM_DECOMMIT: u32 = 0x4000;
/// Win32 `MEM_RELEASE`.
pub const MEM_RELEASE: u32 = 0x8000;

/// Win32 `PAGE_NOACCESS`.
pub const PAGE_NOACCESS: u32 = 0x01;
/// Win32 `PAGE_READONLY`.
pub const PAGE_READONLY: u32 = 0x02;
/// Win32 `PAGE_READWRITE`.
pub const PAGE_READWRITE: u32 = 0x04;
/// Win32 `PAGE_EXECUTE`.
pub const PAGE_EXECUTE: u32 = 0x10;
/// Win32 `PAGE_EXECUTE_READ`.
pub const PAGE_EXECUTE_READ: u32 = 0x20;
/// Win32 `PAGE_EXECUTE_READWRITE`.
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;

/// Win32 `WAIT_OBJECT_0`.
pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
/// Win32 `WAIT_TIMEOUT`.
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
/// Win32 `WAIT_FAILED`.
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
/// Win32 `INFINITE` wait timeout.
pub const INFINITE: u32 = 0xFFFF_FFFF;

thread_local! {
    static LAST_ERROR: Cell<u32> = const { Cell::new(ERROR_SUCCESS) };
    static ACTIVE_KERNEL: RefCell<Vec<Arc<KernelContext>>> = const { RefCell::new(Vec::new()) };
}

/// Set the calling thread's Win32 last-error code.
pub fn set_last_error(code: u32) {
    LAST_ERROR.with(|c| c.set(code));
}

/// Get the calling thread's Win32 last-error code.
#[must_use]
pub fn get_last_error() -> u32 {
    LAST_ERROR.with(Cell::get)
}

/// Translate a guest Win32 path (e.g. `D:\data\hello.bin`, `G:/data/hello.bin`,
/// `\\?\D:\data\hello.bin`, or `data\hello.bin`) into a normalized [`TitleVfs`] path.
///
/// Rejects `..` traversal, NUL bytes, empty paths, and UNC network paths.
pub fn translate_guest_path(raw: &str) -> HleResult<String> {
    if raw.contains('\0') {
        return Err(HleError::InvalidArgument(
            "guest path contains NUL byte".into(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HleError::InvalidArgument("guest path is empty".into()));
    }

    let without_device_prefix = if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(r"\\.\") {
        rest
    } else if trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
        return Err(HleError::InvalidArgument(format!(
            "unsupported UNC path: {raw}"
        )));
    } else {
        trimmed
    };

    let rel = if let Some(after_drive) = strip_drive_prefix(without_device_prefix) {
        after_drive
    } else {
        without_device_prefix
    };

    let norm = normalize_path(rel)?;
    if norm.is_empty() {
        return Err(HleError::InvalidArgument(format!(
            "guest path refers to VFS root rather than a file: {raw}"
        )));
    }
    Ok(norm)
}

fn strip_drive_prefix(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let rest = &path[2..];
        Some(rest.trim_start_matches(['\\', '/']))
    } else {
        None
    }
}

#[derive(Debug)]
struct GuestAllocation {
    region: VirtualRegion,
    page_protections: Vec<u32>,
    page_size: usize,
}

impl GuestAllocation {
    fn contains(&self, addr: usize, size: usize) -> bool {
        let base = self.region.base();
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        addr >= base && end <= base + self.region.size()
    }
}

/// Scoped RAII guard binding a [`KernelContext`] to the calling thread while guest
/// machine code executes Win64 HLE thunks.
#[derive(Debug)]
pub struct KernelGuard {
    _private: (),
}

impl Drop for KernelGuard {
    fn drop(&mut self) {
        ACTIVE_KERNEL.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// Clean-room kernel HLE runtime context bridging [`TitleVfs`], [`HostMemory`],
/// [`HostClock`], and `nyxia-os` sync primitives.
pub struct KernelContext {
    vfs: Arc<dyn TitleVfs>,
    memory: Arc<dyn HostMemory>,
    clock: Arc<dyn HostClock>,
    handles: HandleTable,
    allocations: Mutex<HashMap<usize, GuestAllocation>>,
}

impl std::fmt::Debug for KernelContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelContext")
            .field("open_handles", &self.handles.len())
            .field(
                "guest_allocations",
                &self
                    .allocations
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len(),
            )
            .finish()
    }
}

impl KernelContext {
    /// Create a new [`KernelContext`] over `vfs`, `memory`, and `clock`.
    #[must_use]
    pub fn new(
        vfs: Arc<dyn TitleVfs>,
        memory: Arc<dyn HostMemory>,
        clock: Arc<dyn HostClock>,
    ) -> Arc<Self> {
        Arc::new(Self {
            vfs,
            memory,
            clock,
            handles: HandleTable::new(),
            allocations: Mutex::new(HashMap::new()),
        })
    }

    /// Bind `ctx` as the active thread-local context for `extern "win64"` HLE thunks
    /// until the returned [`KernelGuard`] is dropped.
    #[must_use]
    pub fn enter(ctx: &Arc<Self>) -> KernelGuard {
        ACTIVE_KERNEL.with(|stack| {
            stack.borrow_mut().push(Arc::clone(ctx));
        });
        KernelGuard { _private: () }
    }

    /// Access the thread-local active [`KernelContext`], if any.
    #[must_use]
    pub fn current() -> Option<Arc<Self>> {
        ACTIVE_KERNEL.with(|stack| stack.borrow().last().cloned())
    }

    /// Build an [`ExportRegistry`] populated with all clean-room Win64 kernel HLE thunks.
    #[must_use]
    pub fn default_exports() -> ExportRegistry {
        let mut reg = ExportRegistry::new();
        register_kernel_exports(&mut reg);
        reg
    }

    /// Access the underlying handle table.
    #[must_use]
    pub const fn handles(&self) -> &HandleTable {
        &self.handles
    }

    /// Number of active `VirtualAlloc` reservations tracked by this context.
    #[must_use]
    pub fn allocation_count(&self) -> usize {
        self.allocations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Open a read-only file from [`TitleVfs`] using guest path translation.
    ///
    /// Returns [`INVALID_HANDLE_VALUE`] on failure and updates `GetLastError`.
    pub fn create_file(
        &self,
        guest_path: &str,
        desired_access: u32,
        creation_disposition: u32,
    ) -> u64 {
        if (desired_access & GENERIC_WRITE) != 0
            || matches!(
                creation_disposition,
                CREATE_NEW | CREATE_ALWAYS | TRUNCATE_EXISTING
            )
        {
            set_last_error(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }
        if creation_disposition != 0
            && creation_disposition != OPEN_EXISTING
            && creation_disposition != OPEN_ALWAYS
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        }

        let norm = match translate_guest_path(guest_path) {
            Ok(p) => p,
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            }
        };

        match self.vfs.open(&norm) {
            Ok(vfs_handle) => {
                let size = vfs_handle.size();
                let handle = self.handles.insert_file(FileHandleState {
                    vfs_handle,
                    path: norm,
                    cursor: 0,
                    size,
                });
                let err = if creation_disposition == OPEN_ALWAYS {
                    ERROR_ALREADY_EXISTS
                } else {
                    ERROR_SUCCESS
                };
                set_last_error(err);
                handle.raw()
            }
            Err(VfsError::NotFound(_)) => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                INVALID_HANDLE_VALUE
            }
            Err(_) => {
                set_last_error(ERROR_ACCESS_DENIED);
                INVALID_HANDLE_VALUE
            }
        }
    }

    /// Read up to `buf.len()` bytes sequentially from file `handle`, advancing its cursor.
    pub fn read_file(&self, handle: u64, buf: &mut [u8]) -> HleResult<u32> {
        let h = HleHandle::from_raw(handle);
        let read = self.handles.with_file_mut(h, |state| {
            if buf.is_empty() || state.cursor >= state.size {
                return Ok(0u32);
            }
            let n = self.vfs.read_at(&state.vfs_handle, state.cursor, buf)?;
            state.cursor = state.cursor.saturating_add(n as u64);
            u32::try_from(n).map_err(|_| HleError::InvalidArgument("read size exceeds u32".into()))
        });
        match &read {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        read
    }

    /// Reposition the sequential read cursor of file `handle`.
    pub fn set_file_pointer_ex(
        &self,
        handle: u64,
        distance: i64,
        move_method: u32,
    ) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let res = self.handles.with_file_mut(h, |state| {
            let anchor = match move_method {
                FILE_BEGIN => 0i128,
                FILE_CURRENT => i128::from(state.cursor),
                FILE_END => i128::from(state.size),
                _ => {
                    return Err(HleError::InvalidArgument(format!(
                        "unsupported move_method {move_method}"
                    )));
                }
            };
            let target = anchor + i128::from(distance);
            if target < 0 {
                return Err(HleError::InvalidArgument("negative file seek".into()));
            }
            let next = u64::try_from(target)
                .map_err(|_| HleError::InvalidArgument("file seek offset overflow".into()))?;
            state.cursor = next;
            Ok(next)
        });
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(HleError::InvalidArgument(msg)) if msg.contains("negative") => {
                set_last_error(ERROR_NEGATIVE_SEEK);
            }
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        res
    }

    /// Query the byte length of opened file `handle`.
    pub fn get_file_size_ex(&self, handle: u64) -> HleResult<u64> {
        let h = HleHandle::from_raw(handle);
        let res = self.handles.with_file_mut(h, |state| Ok(state.size));
        match &res {
            Ok(_) => set_last_error(ERROR_SUCCESS),
            Err(HleError::InvalidHandle(_)) => set_last_error(ERROR_INVALID_HANDLE),
            Err(_) => set_last_error(ERROR_INVALID_PARAMETER),
        }
        res
    }

    /// Close an open file or event handle.
    pub fn close_handle(&self, handle: u64) -> HleResult<()> {
        let res = self.handles.close(HleHandle::from_raw(handle));
        match &res {
            Ok(()) => set_last_error(ERROR_SUCCESS),
            Err(_) => set_last_error(ERROR_INVALID_HANDLE),
        }
        res
    }

    /// Guest `VirtualAlloc` implementation backed by [`HostMemory`].
    ///
    /// Returns the base virtual address on success, or `0` on failure.
    pub fn virtual_alloc(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
    ) -> usize {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(prot) = win32_to_memory_protection(win32_protect) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let wants_reserve = (alloc_type & MEM_RESERVE) != 0;
        let wants_commit = (alloc_type & MEM_COMMIT) != 0;
        if !wants_reserve && !wants_commit {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let page_size = self.memory.page_size();

        if wants_reserve || addr == 0 {
            let reserve_size = match align_up_usize(size, ALLOCATION_GRANULARITY) {
                Some(s) => s,
                None => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
            let hint = if addr != 0 { Some(addr) } else { None };
            let region = match self
                .memory
                .reserve_at(hint, reserve_size, ALLOCATION_GRANULARITY)
            {
                Ok(r) => r,
                Err(_) => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
            let page_count = region.size() / page_size;
            let mut page_protections = vec![PAGE_NOACCESS; page_count];

            if wants_commit {
                let commit_size = match align_up_usize(size, page_size) {
                    Some(s) => s.min(region.size()),
                    None => {
                        let _ = self.memory.free(region);
                        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                        return 0;
                    }
                };
                if self.memory.commit(&region, 0, commit_size, prot).is_err() {
                    let _ = self.memory.free(region);
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
                let committed_pages = commit_size / page_size;
                for slot in &mut page_protections[..committed_pages] {
                    *slot = win32_protect;
                }
            }

            let base = region.base();
            let mut guard = self.allocations.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(
                base,
                GuestAllocation {
                    region,
                    page_protections,
                    page_size,
                },
            );
            set_last_error(ERROR_SUCCESS);
            return base;
        }

        // Commit inside an existing guest reservation.
        let mut guard = self.allocations.lock().unwrap_or_else(|e| e.into_inner());
        let Some(alloc) = guard.values_mut().find(|a| a.contains(addr, size)) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        let base = alloc.region.base();
        let page_start = align_down_usize(addr - base, alloc.page_size);
        let page_end = match align_up_usize((addr - base) + size, alloc.page_size) {
            Some(e) if e <= alloc.region.size() => e,
            _ => {
                set_last_error(ERROR_INVALID_ADDRESS);
                return 0;
            }
        };
        let commit_len = page_end - page_start;
        if self
            .memory
            .commit(&alloc.region, page_start, commit_len, prot)
            .is_err()
        {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        let first_idx = page_start / alloc.page_size;
        let last_idx = page_end / alloc.page_size;
        for slot in &mut alloc.page_protections[first_idx..last_idx] {
            *slot = win32_protect;
        }
        set_last_error(ERROR_SUCCESS);
        base + page_start
    }

    /// Guest `VirtualProtect` implementation returning the previous Win32 protection bits.
    pub fn virtual_protect(&self, addr: usize, size: usize, new_protect: u32) -> HleResult<u32> {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "VirtualProtect size must be non-zero".into(),
            ));
        }
        let Some(prot) = win32_to_memory_protection(new_protect) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(format!(
                "unsupported Win32 protection {new_protect:#x}"
            )));
        };

        let mut guard = self.allocations.lock().unwrap_or_else(|e| e.into_inner());
        let Some(alloc) = guard.values_mut().find(|a| a.contains(addr, size)) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "address range does not belong to any guest allocation".into(),
            ));
        };

        let base = alloc.region.base();
        let page_start = align_down_usize(addr - base, alloc.page_size);
        let page_end = align_up_usize((addr - base) + size, alloc.page_size)
            .filter(|&e| e <= alloc.region.size())
            .ok_or_else(|| {
                set_last_error(ERROR_INVALID_ADDRESS);
                HleError::InvalidArgument("VirtualProtect range overflow".into())
            })?;

        self.memory
            .protect(&alloc.region, page_start, page_end - page_start, prot)?;
        let first_idx = page_start / alloc.page_size;
        let last_idx = page_end / alloc.page_size;
        let old = alloc.page_protections[first_idx];
        for slot in &mut alloc.page_protections[first_idx..last_idx] {
            *slot = new_protect;
        }
        set_last_error(ERROR_SUCCESS);
        Ok(old)
    }

    /// Guest `VirtualFree` implementation (`MEM_RELEASE` or `MEM_DECOMMIT`).
    pub fn virtual_free(&self, addr: usize, size: usize, free_type: u32) -> bool {
        let mut guard = self.allocations.lock().unwrap_or_else(|e| e.into_inner());
        if free_type == MEM_RELEASE {
            if size != 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some(alloc) = guard.remove(&addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if self.memory.free(alloc.region).is_err() {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        if free_type == MEM_DECOMMIT {
            if size == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some(alloc) = guard.values_mut().find(|a| a.contains(addr, size)) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            let base = alloc.region.base();
            let page_start = align_down_usize(addr - base, alloc.page_size);
            let Some(page_end) = align_up_usize((addr - base) + size, alloc.page_size)
                .filter(|&e| e <= alloc.region.size())
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if self
                .memory
                .decommit(&alloc.region, page_start, page_end - page_start)
                .is_err()
            {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let first_idx = page_start / alloc.page_size;
            let last_idx = page_end / alloc.page_size;
            for slot in &mut alloc.page_protections[first_idx..last_idx] {
                *slot = PAGE_NOACCESS;
            }
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        set_last_error(ERROR_INVALID_PARAMETER);
        false
    }

    /// Guest `QueryPerformanceCounter`.
    #[must_use]
    pub fn query_performance_counter(&self) -> u64 {
        self.clock.now_ticks()
    }

    /// Guest `QueryPerformanceFrequency`.
    #[must_use]
    pub fn query_performance_frequency(&self) -> u64 {
        self.clock.frequency_hz()
    }

    /// Guest `Sleep`.
    pub fn sleep_ms(&self, millis: u32) {
        self.clock.sleep(Duration::from_millis(u64::from(millis)));
    }

    /// Guest `CreateEventA` (unnamed synchronization event).
    pub fn create_event(&self, manual_reset: bool, initial_state: bool) -> u64 {
        let mode = if manual_reset {
            EventResetMode::Manual
        } else {
            EventResetMode::Auto
        };
        let event = Arc::new(HostEvent::new(mode, initial_state));
        let h = self.handles.insert_event(event);
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `SetEvent`.
    pub fn set_event(&self, handle: u64) -> HleResult<()> {
        let ev = self.handles.get_event(HleHandle::from_raw(handle))?;
        ev.set();
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    /// Guest `ResetEvent`.
    pub fn reset_event(&self, handle: u64) -> HleResult<()> {
        let ev = self.handles.get_event(HleHandle::from_raw(handle))?;
        ev.reset();
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    /// Guest `WaitForSingleObject` returning `WAIT_OBJECT_0`, `WAIT_TIMEOUT`, or `WAIT_FAILED`.
    pub fn wait_for_single_object(&self, handle: u64, timeout_ms: u32) -> u32 {
        let Ok(ev) = self.handles.get_event(HleHandle::from_raw(handle)) else {
            set_last_error(ERROR_INVALID_HANDLE);
            return WAIT_FAILED;
        };
        let res = if timeout_ms == INFINITE {
            ev.wait()
        } else {
            ev.wait_timeout(Duration::from_millis(u64::from(timeout_ms)))
        };
        set_last_error(ERROR_SUCCESS);
        match res {
            WaitResult::Signaled => WAIT_OBJECT_0,
            WaitResult::TimedOut => WAIT_TIMEOUT,
        }
    }
}

impl Drop for KernelContext {
    fn drop(&mut self) {
        let allocs = {
            let mut guard = self.allocations.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for (_, alloc) in allocs {
            let _ = self.memory.free(alloc.region);
        }
    }
}

fn win32_to_memory_protection(prot: u32) -> Option<MemoryProtection> {
    match prot {
        PAGE_NOACCESS => Some(MemoryProtection::NoAccess),
        PAGE_READONLY => Some(MemoryProtection::ReadOnly),
        PAGE_READWRITE => Some(MemoryProtection::ReadWrite),
        PAGE_EXECUTE => Some(MemoryProtection::Execute),
        PAGE_EXECUTE_READ => Some(MemoryProtection::ExecuteRead),
        PAGE_EXECUTE_READWRITE => Some(MemoryProtection::ExecuteReadWrite),
        _ => None,
    }
}

fn align_down_usize(val: usize, align: usize) -> usize {
    val & !(align - 1)
}

fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

/// Register all built-in clean-room Win64 kernel HLE thunks under `"kernelbase"`.
pub fn register_kernel_exports(registry: &mut ExportRegistry) {
    let m = "kernelbase";
    registry.register_fn(
        m,
        "CreateFileA",
        abi::win64_create_file_a as *const () as usize,
    );
    registry.register_fn(
        m,
        "CreateFileW",
        abi::win64_create_file_w as *const () as usize,
    );
    registry.register_fn(m, "ReadFile", abi::win64_read_file as *const () as usize);
    registry.register_fn(
        m,
        "SetFilePointerEx",
        abi::win64_set_file_pointer_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetFileSizeEx",
        abi::win64_get_file_size_ex as *const () as usize,
    );
    registry.register_fn(
        m,
        "CloseHandle",
        abi::win64_close_handle as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualAlloc",
        abi::win64_virtual_alloc as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualProtect",
        abi::win64_virtual_protect as *const () as usize,
    );
    registry.register_fn(
        m,
        "VirtualFree",
        abi::win64_virtual_free as *const () as usize,
    );
    registry.register_fn(
        m,
        "QueryPerformanceCounter",
        abi::win64_query_performance_counter as *const () as usize,
    );
    registry.register_fn(
        m,
        "QueryPerformanceFrequency",
        abi::win64_query_performance_frequency as *const () as usize,
    );
    registry.register_fn(m, "Sleep", abi::win64_sleep as *const () as usize);
    registry.register_fn(
        m,
        "CreateEventA",
        abi::win64_create_event_a as *const () as usize,
    );
    registry.register_fn(m, "SetEvent", abi::win64_set_event as *const () as usize);
    registry.register_fn(
        m,
        "ResetEvent",
        abi::win64_reset_event as *const () as usize,
    );
    registry.register_fn(
        m,
        "WaitForSingleObject",
        abi::win64_wait_for_single_object as *const () as usize,
    );
    registry.register_fn(
        m,
        "GetLastError",
        abi::win64_get_last_error as *const () as usize,
    );
    registry.register_fn(
        m,
        "SetLastError",
        abi::win64_set_last_error as *const () as usize,
    );
}

/// Guest-callable `extern "win64"` HLE ABI thunks dispatching to the active [`KernelContext`].
pub mod abi {
    use super::*;

    fn active_ctx() -> Option<Arc<KernelContext>> {
        let ctx = KernelContext::current();
        if ctx.is_none() {
            set_last_error(ERROR_INVALID_HANDLE);
        }
        ctx
    }

    unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let mut units = Vec::new();
        for idx in 0..4096usize {
            // SAFETY: caller passes a NUL-terminated UTF-16 string pointer.
            let ch = unsafe { *ptr.add(idx) };
            if ch == 0 {
                return String::from_utf16(&units).ok();
            }
            units.push(ch);
        }
        None
    }

    /// Win64 ABI thunk for `CreateFileA`.
    ///
    /// # Safety
    /// `lp_file_name` must be null or point to a valid NUL-terminated C string.
    pub unsafe extern "win64" fn win64_create_file_a(
        lp_file_name: *const u8,
        dw_desired_access: u32,
        _dw_share_mode: u32,
        _lp_security_attributes: usize,
        dw_creation_disposition: u32,
        _dw_flags_and_attributes: u32,
        _h_template_file: u64,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return INVALID_HANDLE_VALUE;
        };
        if lp_file_name.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        }
        // SAFETY: `lp_file_name` is non-null and NUL-terminated per Win64 contract.
        let cstr = unsafe { CStr::from_ptr(lp_file_name.cast()) };
        let Ok(path) = cstr.to_str() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        };
        ctx.create_file(path, dw_desired_access, dw_creation_disposition)
    }

    /// Win64 ABI thunk for `CreateFileW`.
    ///
    /// # Safety
    /// `lp_file_name` must be null or point to a valid NUL-terminated UTF-16 string.
    pub unsafe extern "win64" fn win64_create_file_w(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        _dw_share_mode: u32,
        _lp_security_attributes: usize,
        dw_creation_disposition: u32,
        _dw_flags_and_attributes: u32,
        _h_template_file: u64,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return INVALID_HANDLE_VALUE;
        };
        // SAFETY: `lp_file_name` is null-checked inside `read_utf16_z`.
        let Some(path) = (unsafe { read_utf16_z(lp_file_name) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        };
        ctx.create_file(&path, dw_desired_access, dw_creation_disposition)
    }

    /// Win64 ABI thunk for `ReadFile`.
    ///
    /// # Safety
    /// `lp_buffer` (when `n_number_of_bytes_to_read > 0`) and `lp_number_of_bytes_read`
    /// (when non-null) must point to valid writable guest memory.
    pub unsafe extern "win64" fn win64_read_file(
        h_file: u64,
        lp_buffer: *mut u8,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        _lp_overlapped: usize,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let len = n_number_of_bytes_to_read as usize;
        if len > 0 && lp_buffer.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: caller provides writable buffer of `len` bytes.
        let slice = if len == 0 {
            &mut [][..]
        } else {
            unsafe { std::slice::from_raw_parts_mut(lp_buffer, len) }
        };
        match ctx.read_file(h_file, slice) {
            Ok(bytes_read) => {
                if !lp_number_of_bytes_read.is_null() {
                    // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                    unsafe { *lp_number_of_bytes_read = bytes_read };
                }
                1
            }
            Err(_) => 0,
        }
    }

    /// Win64 ABI thunk for `SetFilePointerEx`.
    ///
    /// # Safety
    /// `lp_new_file_pointer` must be null or point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_set_file_pointer_ex(
        h_file: u64,
        li_distance_to_move: i64,
        lp_new_file_pointer: *mut i64,
        dw_move_method: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        match ctx.set_file_pointer_ex(h_file, li_distance_to_move, dw_move_method) {
            Ok(pos) => {
                if !lp_new_file_pointer.is_null() {
                    // SAFETY: `lp_new_file_pointer` is non-null and writable per caller contract.
                    unsafe { *lp_new_file_pointer = pos as i64 };
                }
                1
            }
            Err(_) => 0,
        }
    }

    /// Win64 ABI thunk for `GetFileSizeEx`.
    ///
    /// # Safety
    /// `lp_file_size` must point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_get_file_size_ex(
        h_file: u64,
        lp_file_size: *mut i64,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_file_size.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match ctx.get_file_size_ex(h_file) {
            Ok(sz) => {
                // SAFETY: `lp_file_size` is non-null and writable per caller contract.
                unsafe { *lp_file_size = sz as i64 };
                1
            }
            Err(_) => 0,
        }
    }

    /// Win64 ABI thunk for `CloseHandle`.
    pub extern "win64" fn win64_close_handle(h_object: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.close_handle(h_object).is_ok())
    }

    /// Win64 ABI thunk for `VirtualAlloc`.
    pub extern "win64" fn win64_virtual_alloc(
        lp_address: usize,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.virtual_alloc(lp_address, dw_size, fl_allocation_type, fl_protect)
    }

    /// Win64 ABI thunk for `VirtualProtect`.
    ///
    /// # Safety
    /// `lpfl_old_protect` must be non-null and point to writable `u32` storage.
    pub unsafe extern "win64" fn win64_virtual_protect(
        lp_address: usize,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lpfl_old_protect.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match ctx.virtual_protect(lp_address, dw_size, fl_new_protect) {
            Ok(old) => {
                // SAFETY: `lpfl_old_protect` is non-null and writable per Win64 contract.
                unsafe { *lpfl_old_protect = old };
                1
            }
            Err(_) => 0,
        }
    }

    /// Win64 ABI thunk for `VirtualFree`.
    pub extern "win64" fn win64_virtual_free(
        lp_address: usize,
        dw_size: usize,
        dw_free_type: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.virtual_free(lp_address, dw_size, dw_free_type))
    }

    /// Win64 ABI thunk for `QueryPerformanceCounter`.
    ///
    /// # Safety
    /// `lp_performance_count` must point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_query_performance_counter(
        lp_performance_count: *mut i64,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_performance_count.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lp_performance_count` is non-null and writable per Win64 contract.
        unsafe { *lp_performance_count = ctx.query_performance_counter() as i64 };
        1
    }

    /// Win64 ABI thunk for `QueryPerformanceFrequency`.
    ///
    /// # Safety
    /// `lp_frequency` must point to writable `i64` storage.
    pub unsafe extern "win64" fn win64_query_performance_frequency(lp_frequency: *mut i64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_frequency.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lp_frequency` is non-null and writable per Win64 contract.
        unsafe { *lp_frequency = ctx.query_performance_frequency() as i64 };
        1
    }

    /// Win64 ABI thunk for `Sleep`.
    pub extern "win64" fn win64_sleep(dw_milliseconds: u32) {
        if let Some(ctx) = active_ctx() {
            ctx.sleep_ms(dw_milliseconds);
        }
    }

    /// Win64 ABI thunk for `CreateEventA`.
    pub extern "win64" fn win64_create_event_a(
        _lp_event_attributes: usize,
        b_manual_reset: i32,
        b_initial_state: i32,
        _lp_name: *const u8,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let handle = ctx.create_event(b_manual_reset != 0, b_initial_state != 0);
        if handle == INVALID_HANDLE_VALUE {
            0
        } else {
            handle
        }
    }

    /// Win64 ABI thunk for `SetEvent`.
    pub extern "win64" fn win64_set_event(h_event: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.set_event(h_event).is_ok())
    }

    /// Win64 ABI thunk for `ResetEvent`.
    pub extern "win64" fn win64_reset_event(h_event: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.reset_event(h_event).is_ok())
    }

    /// Win64 ABI thunk for `WaitForSingleObject`.
    pub extern "win64" fn win64_wait_for_single_object(h_handle: u64, dw_milliseconds: u32) -> u32 {
        let Some(ctx) = active_ctx() else {
            return WAIT_FAILED;
        };
        ctx.wait_for_single_object(h_handle, dw_milliseconds)
    }

    /// Win64 ABI thunk for `GetLastError`.
    pub extern "win64" fn win64_get_last_error() -> u32 {
        get_last_error()
    }

    /// Win64 ABI thunk for `SetLastError`.
    pub extern "win64" fn win64_set_last_error(dw_err_code: u32) {
        set_last_error(dw_err_code);
    }
}
