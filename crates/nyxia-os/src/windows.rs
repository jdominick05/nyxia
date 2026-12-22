//! Windows (`windows-sys`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
    PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, ResetWriteWatch, SEC_COMMIT,
    UnmapViewOfFile, VIRTUAL_ALLOCATION_TYPE, VirtualAlloc, VirtualFree, VirtualProtect,
};

const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = 0x0020_0000;
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
const WRITE_WATCH_FLAG_RESET: u32 = 0x0000_0001;
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

use crate::clock::HostClock;
use crate::error::{OsError, OsResult};
use crate::memory::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion,
    validate_physical_runs, validate_reserve_args, validate_subrange,
};
use crate::physical::PhysicalSection;
use crate::watch::{PageWatch, WatchCallback, WatchHandle};

type CreateFileMappingWFn = unsafe extern "system" fn(
    file: HANDLE,
    file_mapping_attributes: *const c_void,
    protect: u32,
    maximum_size_high: u32,
    maximum_size_low: u32,
    name: *const u16,
) -> HANDLE;

type VirtualAlloc2Fn = unsafe extern "system" fn(
    process: HANDLE,
    base_address: *const c_void,
    size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> *mut c_void;

type MapViewOfFile3Fn = unsafe extern "system" fn(
    file_mapping: HANDLE,
    process: HANDLE,
    base_address: *const c_void,
    offset: u64,
    view_size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> *mut c_void;

type UnmapViewOfFile2Fn = unsafe extern "system" fn(
    process: HANDLE,
    base_address: *const c_void,
    unmap_flags: u32,
) -> i32;

struct Win32PhysicalApi {
    create_file_mapping_w: CreateFileMappingWFn,
    virtual_alloc2: VirtualAlloc2Fn,
    map_view_of_file3: MapViewOfFile3Fn,
    unmap_view_of_file2: UnmapViewOfFile2Fn,
}

fn current_process_handle() -> HANDLE {
    (-1isize) as HANDLE
}

fn load_physical_api() -> OsResult<&'static Win32PhysicalApi> {
    static API: OnceLock<Option<Win32PhysicalApi>> = OnceLock::new();
    let opt = API.get_or_init(|| {
        let dll_name: Vec<u16> = "kernelbase.dll\0".encode_utf16().collect();
        // SAFETY: `dll_name` is a NUL-terminated UTF-16 string and `kernelbase.dll`
        // is loaded in every Win32 process.
        let module = unsafe { GetModuleHandleW(dll_name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: looking up documented Windows 10 1803+ exports by NUL-terminated ASCII name.
        unsafe {
            let cfm = GetProcAddress(module, c"CreateFileMappingW".as_ptr().cast())?;
            let va2 = GetProcAddress(module, c"VirtualAlloc2".as_ptr().cast())?;
            let mv3 = GetProcAddress(module, c"MapViewOfFile3".as_ptr().cast())?;
            let umv2 = GetProcAddress(module, c"UnmapViewOfFile2".as_ptr().cast())?;
            Some(Win32PhysicalApi {
                create_file_mapping_w: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    CreateFileMappingWFn,
                >(cfm),
                virtual_alloc2: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    VirtualAlloc2Fn,
                >(va2),
                map_view_of_file3: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    MapViewOfFile3Fn,
                >(mv3),
                unmap_view_of_file2: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    UnmapViewOfFile2Fn,
                >(umv2),
            })
        }
    });
    opt.as_ref().ok_or(OsError::Unsupported(
        "VirtualAlloc2/MapViewOfFile3/UnmapViewOfFile2 unavailable in kernelbase.dll",
    ))
}

/// Windows pagefile-backed section with a persistent linear host-accessible view.
#[derive(Debug)]
pub(crate) struct WindowsPhysicalSection {
    handle: HANDLE,
    view: *mut u8,
}

// SAFETY: Windows section handles and mapped views are process-wide and safe to share
// across threads; callers synchronize conflicting byte accesses.
unsafe impl Send for WindowsPhysicalSection {}
unsafe impl Sync for WindowsPhysicalSection {}

impl WindowsPhysicalSection {
    pub(crate) fn allocate(size: usize) -> OsResult<Self> {
        let api = load_physical_api()?;
        let size_u64 = size as u64;
        let high = (size_u64 >> 32) as u32;
        let low = size_u64 as u32;
        // SAFETY: creating an anonymous pagefile-backed read/write section.
        let handle = unsafe {
            (api.create_file_mapping_w)(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                high,
                low,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        // SAFETY: mapping the entire freshly created section into a linear RW host view.
        let mapped: MEMORY_MAPPED_VIEW_ADDRESS =
            unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size) };
        if mapped.Value.is_null() {
            let err = std::io::Error::last_os_error();
            // SAFETY: closing the handle we just created before returning the error.
            unsafe { CloseHandle(handle) };
            return Err(OsError::Io(err));
        }
        Ok(Self {
            handle,
            view: mapped.Value.cast::<u8>(),
        })
    }

    pub(crate) fn view_ptr(&self) -> *mut u8 {
        self.view
    }

    pub(crate) fn handle(&self) -> HANDLE {
        self.handle
    }
}

impl Drop for WindowsPhysicalSection {
    fn drop(&mut self) {
        if !self.view.is_null() {
            // SAFETY: `self.view` was returned by `MapViewOfFile` in `allocate`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.view.cast::<c_void>(),
                });
            }
        }
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `CreateFileMappingW` in `allocate`.
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

struct MappedPlaceholderView {
    len: usize,
    section: Arc<PhysicalSection>,
    section_offset: u64,
}

struct PlaceholderReservation {
    base: usize,
    size: usize,
    /// Disjoint free placeholder pieces covering every unmapped subrange (`start -> len`).
    free_placeholders: BTreeMap<usize, usize>,
    /// Disjoint active section views mapped into this reservation (`start -> view`).
    ///
    /// Invariant: every entry is aligned to [`ALLOCATION_GRANULARITY`] and has
    /// `view.len == ALLOCATION_GRANULARITY` (64 KiB) so unmapping or remapping any
    /// 64 KiB sub-range never tears down an untouched sibling view.
    mapped_views: BTreeMap<usize, MappedPlaceholderView>,
    /// Disjoint private committed blocks created when `VirtualAlloc(MEM_COMMIT)` is called
    /// on a `MEM_PHYSICAL` placeholder reservation (`start -> len`).
    ///
    /// Invariant: every entry is aligned to [`ALLOCATION_GRANULARITY`] and has
    /// `len == ALLOCATION_GRANULARITY` (64 KiB) so releasing or replacing any 64 KiB
    /// sub-range never leaves partially overlapping private blocks.
    private_blocks: BTreeMap<usize, usize>,
}

impl PlaceholderReservation {
    fn new(base: usize, size: usize) -> Self {
        let mut free_placeholders = BTreeMap::new();
        free_placeholders.insert(base, size);
        Self {
            base,
            size,
            free_placeholders,
            mapped_views: BTreeMap::new(),
            private_blocks: BTreeMap::new(),
        }
    }

    /// Insert a free placeholder `[base, base + len)` and coalesce it pairwise with any
    /// immediately adjacent left and/or right free placeholders in the Windows kernel.
    ///
    /// `[base, base + len)` is recorded in `free_placeholders` before calling `VirtualFree`,
    /// and neighbor entries are only merged after the kernel call succeeds, so a failed
    /// coalesce can never lose tracking of existing placeholders.
    fn insert_and_coalesce_free(&mut self, base: usize, len: usize) -> OsResult<()> {
        if len == 0 {
            return Ok(());
        }
        self.free_placeholders.insert(base, len);
        let mut merged_base = base;
        let mut merged_len = len;

        // Pairwise coalesce with immediate left neighbor if contiguous.
        if let Some((&prev_base, &prev_len)) = self.free_placeholders.range(..base).next_back()
            && prev_base.saturating_add(prev_len) == merged_base
        {
            let combined_len = prev_len.saturating_add(merged_len);
            // SAFETY: `[prev_base, prev_base + combined_len)` consists of exactly two
            // adjacent free placeholders belonging to this reservation.
            let ok = unsafe {
                VirtualFree(
                    prev_base as *mut c_void,
                    combined_len,
                    MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
                )
            };
            if ok == 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
            self.free_placeholders.remove(&merged_base);
            self.free_placeholders.insert(prev_base, combined_len);
            merged_base = prev_base;
            merged_len = combined_len;
        }

        // Pairwise coalesce with immediate right neighbor if contiguous.
        let merged_end = merged_base.saturating_add(merged_len);
        if let Some((&next_base, &next_len)) = self.free_placeholders.range(merged_end..).next()
            && next_base == merged_end
        {
            let combined_len = merged_len.saturating_add(next_len);
            // SAFETY: `[merged_base, merged_base + combined_len)` consists of exactly two
            // adjacent free placeholders belonging to this reservation.
            let ok = unsafe {
                VirtualFree(
                    merged_base as *mut c_void,
                    combined_len,
                    MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
                )
            };
            if ok == 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
            self.free_placeholders.remove(&next_base);
            self.free_placeholders.insert(merged_base, combined_len);
        }
        Ok(())
    }

    /// Replace any free placeholder subranges overlapping `[gran_start, gran_end)` with
    /// independent 64 KiB ([`ALLOCATION_GRANULARITY`]) private committed blocks so 4 KiB
    /// `MEM_COMMIT` / `VirtualProtect` calls work inside a `MEM_PHYSICAL` reservation
    /// (matching Xbox GDK `MEM_64K_PAGES | MEM_RESERVE` usage) and any 64 KiB slot can later
    /// be released or replaced independently without disturbing sibling blocks.
    fn ensure_private_commit(
        &mut self,
        api: &Win32PhysicalApi,
        gran_start: usize,
        gran_end: usize,
    ) -> OsResult<()> {
        let mut overlapping_free: Vec<(usize, usize)> = Vec::new();
        if let Some((&prev_base, &prev_len)) =
            self.free_placeholders.range(..gran_start).next_back()
        {
            let prev_end = prev_base.saturating_add(prev_len);
            if prev_end > gran_start {
                let s = gran_start;
                let e = gran_end.min(prev_end);
                overlapping_free.push((s, e - s));
            }
        }
        for (&f_base, &f_len) in self.free_placeholders.range(gran_start..gran_end) {
            let f_end = f_base.saturating_add(f_len);
            let e = gran_end.min(f_end);
            if e > f_base {
                overlapping_free.push((f_base, e - f_base));
            }
        }
        for (start, len) in overlapping_free {
            debug_assert!(
                start.is_multiple_of(ALLOCATION_GRANULARITY)
                    && len.is_multiple_of(ALLOCATION_GRANULARITY)
            );
            let gap_end = start
                .checked_add(len)
                .ok_or(OsError::InvalidArgument("private commit range overflow"))?;
            for chunk_start in (start..gap_end).step_by(ALLOCATION_GRANULARITY) {
                self.carve_placeholder(chunk_start, ALLOCATION_GRANULARITY)?;
                // SAFETY: `[chunk_start, chunk_start + ALLOCATION_GRANULARITY)` is an exact
                // standalone 64 KiB free placeholder.
                let ptr = unsafe {
                    (api.virtual_alloc2)(
                        current_process_handle(),
                        chunk_start as *const c_void,
                        ALLOCATION_GRANULARITY,
                        MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                        PAGE_NOACCESS,
                        std::ptr::null_mut(),
                        0,
                    )
                };
                if ptr.is_null() {
                    let err = std::io::Error::last_os_error();
                    let _ = self.insert_and_coalesce_free(chunk_start, ALLOCATION_GRANULARITY);
                    return Err(OsError::Io(err));
                }
                self.private_blocks
                    .insert(chunk_start, ALLOCATION_GRANULARITY);
            }
        }
        Ok(())
    }

    /// Split the containing free placeholder so `[start, start + len)` is an exact
    /// standalone placeholder, removing it from `free_placeholders`.
    fn carve_placeholder(&mut self, start: usize, len: usize) -> OsResult<()> {
        let end = start
            .checked_add(len)
            .ok_or(OsError::InvalidArgument("placeholder range overflow"))?;
        let (&p_base, &p_len) = self
            .free_placeholders
            .range(..=start)
            .next_back()
            .ok_or(OsError::InvalidAddress)?;
        let p_end = p_base.saturating_add(p_len);
        if end > p_end {
            return Err(OsError::InvalidAddress);
        }
        self.free_placeholders.remove(&p_base);

        // Split leading free prefix if `start > p_base`.
        if start > p_base {
            let prefix_len = start - p_base;
            // SAFETY: `p_base` is the base of a single free placeholder strictly larger than `prefix_len`.
            let ok = unsafe {
                VirtualFree(
                    p_base as *mut c_void,
                    prefix_len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                self.free_placeholders.insert(p_base, p_len);
                return Err(OsError::Io(err));
            }
            self.free_placeholders.insert(p_base, prefix_len);
        }

        // Split trailing free suffix if `end < p_end`.
        if end < p_end {
            // SAFETY: `start` is now the base of the free placeholder `[start, p_end)`,
            // strictly larger than `len`.
            let ok = unsafe {
                VirtualFree(
                    start as *mut c_void,
                    len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                let _ = self.insert_and_coalesce_free(start, p_end - start);
                return Err(OsError::Io(err));
            }
            self.free_placeholders.insert(end, p_end - end);
        }
        Ok(())
    }

    /// Split the containing free placeholder so `[start, start + len)` is an exact
    /// standalone placeholder, then map `section[section_offset..]` into it.
    fn carve_and_map_view(
        &mut self,
        api: &Win32PhysicalApi,
        start: usize,
        len: usize,
        section: Arc<PhysicalSection>,
        section_offset: u64,
    ) -> OsResult<()> {
        self.carve_placeholder(start, len)?;

        // SAFETY: `[start, start + len)` is an exact standalone free placeholder and
        // `section_offset + len <= section.size()`.
        let ptr = unsafe {
            (api.map_view_of_file3)(
                section.inner().handle(),
                current_process_handle(),
                start as *const c_void,
                section_offset,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        if ptr.is_null() {
            let err = std::io::Error::last_os_error();
            let _ = self.insert_and_coalesce_free(start, len);
            return Err(OsError::Io(err));
        }

        self.mapped_views.insert(
            start,
            MappedPlaceholderView {
                len,
                section,
                section_offset,
            },
        );
        Ok(())
    }

    /// Unmap every view overlapping `[target_start, target_end)`, re-map any surviving
    /// prefix/suffix slices of partially-overlapping views, and coalesce free gaps.
    fn unmap_range(
        &mut self,
        api: &Win32PhysicalApi,
        target_start: usize,
        target_len: usize,
    ) -> OsResult<Vec<Arc<PhysicalSection>>> {
        let target_end = target_start
            .checked_add(target_len)
            .ok_or(OsError::InvalidArgument("unmap range overflow"))?;
        if target_len == 0 {
            return Ok(Vec::new());
        }
        let mut overlapping_keys = Vec::new();
        if let Some((&prev_base, prev_view)) = self.mapped_views.range(..target_start).next_back()
            && prev_base.saturating_add(prev_view.len) > target_start
        {
            overlapping_keys.push(prev_base);
        }
        for (&base, _) in self.mapped_views.range(target_start..target_end) {
            overlapping_keys.push(base);
        }
        if overlapping_keys.is_empty() {
            self.release_contained_private_blocks(target_start, target_end)?;
            return Ok(Vec::new());
        }

        let mut dropped_sections = Vec::new();
        let mut to_remap: Vec<(usize, usize, Arc<PhysicalSection>, u64)> = Vec::new();

        for v_base in overlapping_keys {
            let Some(view) = self.mapped_views.remove(&v_base) else {
                continue;
            };
            let v_end = v_base.saturating_add(view.len);
            // SAFETY: `v_base` is the exact base address of a view mapped with
            // `MapViewOfFile3(..., MEM_REPLACE_PLACEHOLDER, ...)`.
            let ok = unsafe {
                (api.unmap_view_of_file2)(
                    current_process_handle(),
                    v_base as *const c_void,
                    MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                self.mapped_views.insert(v_base, view);
                return Err(OsError::Io(err));
            }
            self.insert_and_coalesce_free(v_base, view.len)?;

            let mut reused = false;
            if v_base < target_start {
                to_remap.push((
                    v_base,
                    target_start - v_base,
                    Arc::clone(&view.section),
                    view.section_offset,
                ));
                reused = true;
            }
            if v_end > target_end {
                let delta = target_end - v_base;
                to_remap.push((
                    target_end,
                    v_end - target_end,
                    Arc::clone(&view.section),
                    view.section_offset.saturating_add(delta as u64),
                ));
                reused = true;
            }
            if !reused {
                dropped_sections.push(view.section);
            }
        }

        for (r_base, r_len, r_sec, r_off) in to_remap {
            self.carve_and_map_view(api, r_base, r_len, r_sec, r_off)?;
        }
        self.release_contained_private_blocks(target_start, target_end)?;
        Ok(dropped_sections)
    }

    /// Return `true` if any active mapped section view overlaps `[start, start + len)`.
    fn overlaps_mapped_view(&self, start: usize, len: usize) -> bool {
        let end = start.saturating_add(len);
        if let Some((&prev_base, prev_view)) = self.mapped_views.range(..start).next_back()
            && prev_base.saturating_add(prev_view.len) > start
        {
            return true;
        }
        self.mapped_views.range(start..end).next().is_some()
    }

    /// Unmap all active views, release all private blocks, and coalesce back to a single
    /// reservation placeholder before freeing the reservation.
    fn release_all(&mut self, api: &Win32PhysicalApi) -> OsResult<Vec<Arc<PhysicalSection>>> {
        let keys: Vec<usize> = self.mapped_views.keys().copied().collect();
        let mut dropped = Vec::with_capacity(keys.len());
        for v_base in keys {
            let Some(view) = self.mapped_views.remove(&v_base) else {
                continue;
            };
            // SAFETY: `v_base` is the base address of an active placeholder view.
            let ok = unsafe {
                (api.unmap_view_of_file2)(
                    current_process_handle(),
                    v_base as *const c_void,
                    MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                self.mapped_views.insert(v_base, view);
                return Err(OsError::Io(err));
            }
            self.insert_and_coalesce_free(v_base, view.len)?;
            dropped.push(view.section);
        }
        let pb_keys: Vec<usize> = self.private_blocks.keys().copied().collect();
        for pb_base in pb_keys {
            let Some(pb_len) = self.private_blocks.remove(&pb_base) else {
                continue;
            };
            // SAFETY: `pb_base` is the exact base of a private block replacing a placeholder.
            // Passing `pb_len` reverts it back to a placeholder so it can coalesce before release.
            let ok = unsafe {
                VirtualFree(
                    pb_base as *mut c_void,
                    pb_len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                self.private_blocks.insert(pb_base, pb_len);
                return Err(OsError::Io(err));
            }
            self.insert_and_coalesce_free(pb_base, pb_len)?;
        }
        debug_assert_eq!(self.free_placeholders.len(), 1);
        // SAFETY: `self.base` is the single coalesced placeholder covering `[base, base + size)`.
        let ok = unsafe { VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(dropped)
    }

    /// Revert any private committed block fully contained within `[target_start, target_end)`
    /// back to a free placeholder so the range can be remapped with physical pages.
    fn release_contained_private_blocks(
        &mut self,
        target_start: usize,
        target_end: usize,
    ) -> OsResult<()> {
        let pb_keys: Vec<(usize, usize)> = self
            .private_blocks
            .range(target_start..target_end)
            .filter_map(|(&b, &l)| {
                (b >= target_start && b.saturating_add(l) <= target_end).then_some((b, l))
            })
            .collect();
        for (pb_base, pb_len) in pb_keys {
            self.private_blocks.remove(&pb_base);
            // SAFETY: `pb_base` is the exact base of a private block replacing a placeholder.
            let ok = unsafe {
                VirtualFree(
                    pb_base as *mut c_void,
                    pb_len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                self.private_blocks.insert(pb_base, pb_len);
                return Err(OsError::Io(err));
            }
            self.insert_and_coalesce_free(pb_base, pb_len)?;
        }
        Ok(())
    }

    /// Collect clipped `(start, len)` subranges where any private committed block overlaps
    /// `[target_start, target_end)`.
    fn overlapping_private_subranges(
        &self,
        target_start: usize,
        target_end: usize,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        if let Some((&prev_base, &prev_len)) = self.private_blocks.range(..target_start).next_back()
        {
            let prev_end = prev_base.saturating_add(prev_len);
            if prev_end > target_start {
                let s = target_start;
                let e = target_end.min(prev_end);
                out.push((s, e - s));
            }
        }
        for (&pb_base, &pb_len) in self.private_blocks.range(target_start..target_end) {
            let pb_end = pb_base.saturating_add(pb_len);
            let e = target_end.min(pb_end);
            if e > pb_base {
                out.push((pb_base, e - pb_base));
            }
        }
        out
    }
}

fn query_page_size() -> usize {
    let mut info = SYSTEM_INFO::default();
    // SAFETY: `SYSTEM_INFO` is POD and initialized cleanly via `GetSystemInfo`.
    unsafe { GetSystemInfo(&mut info) };
    (info.dwPageSize as usize).max(4096)
}

fn to_win32_prot(prot: MemoryProtection) -> PAGE_PROTECTION_FLAGS {
    match prot {
        MemoryProtection::NoAccess => PAGE_NOACCESS,
        MemoryProtection::ReadOnly => PAGE_READONLY,
        MemoryProtection::ReadWrite => PAGE_READWRITE,
        MemoryProtection::Execute => PAGE_EXECUTE,
        MemoryProtection::ExecuteRead => PAGE_EXECUTE_READ,
        MemoryProtection::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
    }
}

/// Apply `VirtualProtect` across `[addr, addr + size)` inside a `PlaceholderReservation`,
/// chunked at [`ALLOCATION_GRANULARITY`] (64 KiB) boundaries so no single Win32 call crosses
/// adjacent 64 KiB `MapViewOfFile3` views or private placeholder blocks (which would fail
/// with `ERROR_INVALID_ADDRESS`).
///
/// If a later chunk fails, all earlier chunks are restored to their recorded `old_prot` in
/// reverse order before returning the error. Callers must hold `WindowsMemory::placeholders`
/// across this call so concurrent view unmap/remap cannot race with it.
fn protect_placeholder_range(
    addr: usize,
    size: usize,
    prot: PAGE_PROTECTION_FLAGS,
) -> OsResult<()> {
    let end = addr
        .checked_add(size)
        .ok_or(OsError::InvalidArgument("protect range overflow"))?;
    let mut applied: Vec<(usize, usize, PAGE_PROTECTION_FLAGS)> = Vec::new();
    let mut cur = addr;
    while cur < end {
        let max_in_gran = ALLOCATION_GRANULARITY - (cur & (ALLOCATION_GRANULARITY - 1));
        let chunk_len = (end - cur).min(max_in_gran);
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: Caller holds `self.placeholders` and validated `[addr, end)` against the
        // live placeholder reservation; each chunk lies within one 64 KiB allocation slot.
        let ok = unsafe { VirtualProtect(cur as *const c_void, chunk_len, prot, &mut old) };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            for (prev_addr, prev_len, prev_prot) in applied.into_iter().rev() {
                let mut ignored: PAGE_PROTECTION_FLAGS = 0;
                // SAFETY: `[prev_addr, prev_addr + prev_len)` just succeeded in
                // `VirtualProtect` under the same `self.placeholders` lock.
                unsafe {
                    VirtualProtect(
                        prev_addr as *const c_void,
                        prev_len,
                        prev_prot,
                        &mut ignored,
                    );
                }
            }
            return Err(OsError::Io(err));
        }
        applied.push((cur, chunk_len, old));
        cur += chunk_len;
    }
    Ok(())
}

/// Windows `VirtualAlloc` / `VirtualProtect` / `VirtualFree` [`HostMemory`] backend.
pub struct WindowsMemory {
    page_size: usize,
    placeholders: Mutex<HashMap<usize, PlaceholderReservation>>,
}

impl std::fmt::Debug for WindowsMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowsMemory")
            .field("page_size", &self.page_size)
            .finish()
    }
}

impl WindowsMemory {
    /// Create a [`WindowsMemory`] instance querying the host page size.
    #[must_use]
    pub fn new() -> Self {
        Self {
            page_size: query_page_size(),
            placeholders: Mutex::new(HashMap::new()),
        }
    }

    fn reserve_internal(
        &self,
        size: usize,
        alignment: usize,
        write_watch: bool,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        let flags = MEM_RESERVE | if write_watch { MEM_WRITE_WATCH } else { 0 };

        if align <= ALLOCATION_GRANULARITY {
            // SAFETY: reserving unbacked virtual address space with PAGE_NOACCESS.
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, flags, PAGE_NOACCESS) };
            if ptr.is_null() {
                return Err(OsError::OutOfMemory);
            }
            return Ok(VirtualRegion::from_raw(ptr as usize, size, write_watch));
        }

        // For alignments larger than 64 KiB, probe a free VA hole of `size + align`
        // and reserve at the aligned sub-address.
        for _ in 0..16 {
            let probe_size = size
                .checked_add(align)
                .ok_or(OsError::InvalidArgument("size + alignment overflow"))?;
            // SAFETY: probing virtual address space; immediately released before aligned reserve.
            let probe =
                unsafe { VirtualAlloc(std::ptr::null(), probe_size, MEM_RESERVE, PAGE_NOACCESS) };
            if probe.is_null() {
                return Err(OsError::OutOfMemory);
            }
            let probe_addr = probe as usize;
            // SAFETY: `probe` was returned by `VirtualAlloc(..., MEM_RESERVE, ...)`.
            let freed = unsafe { VirtualFree(probe, 0, MEM_RELEASE) };
            if freed == 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
            let aligned = (probe_addr + align - 1) & !(align - 1);
            // SAFETY: attempting exact aligned reservation inside just-released hole.
            let ptr = unsafe { VirtualAlloc(aligned as *const c_void, size, flags, PAGE_NOACCESS) };
            if !ptr.is_null() {
                return Ok(VirtualRegion::from_raw(ptr as usize, size, write_watch));
            }
        }

        Err(OsError::OutOfMemory)
    }
}

impl Default for WindowsMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMemory for WindowsMemory {
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn reserve(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserve_internal(size, alignment, false)
    }

    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        if let Some(hint) = preferred_base
            && hint != 0
            && hint.is_multiple_of(align)
        {
            // SAFETY: probing exact preferred base address with PAGE_NOACCESS; falls back if unavailable.
            let ptr =
                unsafe { VirtualAlloc(hint as *const c_void, size, MEM_RESERVE, PAGE_NOACCESS) };
            if !ptr.is_null() {
                return Ok(VirtualRegion::from_raw(ptr as usize, size, false));
            }
        }
        self.reserve(size, alignment)
    }

    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserve_internal(size, alignment, true)
    }

    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        {
            let mut guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(res) = guard.get_mut(&region.base()) {
                if res.size != region.size() {
                    return Err(OsError::InvalidAddress);
                }
                let api = load_physical_api()?;
                let gran_start = addr & !(ALLOCATION_GRANULARITY - 1);
                let gran_end = addr
                    .checked_add(size)
                    .and_then(|e| e.checked_add(ALLOCATION_GRANULARITY - 1))
                    .map(|e| e & !(ALLOCATION_GRANULARITY - 1))
                    .ok_or(OsError::InvalidArgument("commit range overflow"))?;
                res.ensure_private_commit(api, gran_start, gran_end)?;
                return protect_placeholder_range(addr, size, to_win32_prot(prot));
            }
        }
        // SAFETY: `addr..addr+size` is strictly within the reserved `VirtualRegion`.
        let ptr =
            unsafe { VirtualAlloc(addr as *const c_void, size, MEM_COMMIT, to_win32_prot(prot)) };
        if ptr.is_null() {
            return Err(OsError::OutOfMemory);
        }
        Ok(())
    }

    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        let mut dropped: Vec<Arc<PhysicalSection>> = Vec::new();
        let placeholder_result = {
            let mut guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(res) = guard.get_mut(&region.base()) {
                if res.size != region.size() {
                    return Err(OsError::InvalidAddress);
                }
                let gran_aligned = addr.is_multiple_of(ALLOCATION_GRANULARITY)
                    && size.is_multiple_of(ALLOCATION_GRANULARITY);
                if gran_aligned && res.overlaps_mapped_view(addr, size) {
                    let api = load_physical_api()?;
                    match res.unmap_range(api, addr, size) {
                        Ok(mut unmapped) => {
                            dropped.append(&mut unmapped);
                            Some(Ok(()))
                        }
                        Err(err) => Some(Err(err)),
                    }
                } else if gran_aligned {
                    let target_end = addr.saturating_add(size);
                    let res_op = res
                        .release_contained_private_blocks(addr, target_end)
                        .and_then(|()| {
                            let remaining = res.overlapping_private_subranges(addr, target_end);
                            for (sub_addr, sub_len) in remaining {
                                protect_placeholder_range(sub_addr, sub_len, PAGE_NOACCESS)?;
                            }
                            Ok(())
                        });
                    Some(res_op)
                } else {
                    // Sub-64 KiB decommit downgrades protection to `PAGE_NOACCESS` chunked at
                    // 64 KiB view/block boundaries without unmapping neighboring pages.
                    Some(protect_placeholder_range(addr, size, PAGE_NOACCESS))
                }
            } else {
                None
            }
        };
        drop(dropped);
        if let Some(result) = placeholder_result {
            return result;
        }
        // SAFETY: `addr..addr+size` is strictly within `region`.
        let ok = unsafe { VirtualFree(addr as *mut c_void, size, MEM_DECOMMIT) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        {
            let guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(res) = guard.get(&region.base()) {
                if res.size != region.size() {
                    return Err(OsError::InvalidAddress);
                }
                return protect_placeholder_range(addr, size, to_win32_prot(prot));
            }
        }
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: `addr..addr+size` is strictly within `region`.
        let ok =
            unsafe { VirtualProtect(addr as *const c_void, size, to_win32_prot(prot), &mut old) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn reserve_physical_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        let api = load_physical_api()?;
        let flags = MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;

        let mut ptr: *mut c_void = std::ptr::null_mut();
        if let Some(hint) = preferred_base
            && hint != 0
            && hint.is_multiple_of(align)
        {
            // SAFETY: reserving an exact preferred placeholder range with `PAGE_NOACCESS`.
            ptr = unsafe {
                (api.virtual_alloc2)(
                    current_process_handle(),
                    hint as *const c_void,
                    size,
                    flags,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            };
        }
        if ptr.is_null() {
            if align <= ALLOCATION_GRANULARITY {
                // SAFETY: reserving an unbacked placeholder range with `PAGE_NOACCESS`.
                ptr = unsafe {
                    (api.virtual_alloc2)(
                        current_process_handle(),
                        std::ptr::null(),
                        size,
                        flags,
                        PAGE_NOACCESS,
                        std::ptr::null_mut(),
                        0,
                    )
                };
            } else {
                for _ in 0..16 {
                    let probe_size = size
                        .checked_add(align)
                        .ok_or(OsError::InvalidArgument("size + alignment overflow"))?;
                    // SAFETY: probing VA space for an `align`-aligned hole.
                    let probe = unsafe {
                        VirtualAlloc(std::ptr::null(), probe_size, MEM_RESERVE, PAGE_NOACCESS)
                    };
                    if probe.is_null() {
                        return Err(OsError::OutOfMemory);
                    }
                    let probe_addr = probe as usize;
                    // SAFETY: `probe` was returned by `VirtualAlloc(..., MEM_RESERVE, ...)`.
                    let freed = unsafe { VirtualFree(probe, 0, MEM_RELEASE) };
                    if freed == 0 {
                        return Err(OsError::Io(std::io::Error::last_os_error()));
                    }
                    let aligned = (probe_addr + align - 1) & !(align - 1);
                    // SAFETY: attempting aligned placeholder reservation inside the released hole.
                    let candidate = unsafe {
                        (api.virtual_alloc2)(
                            current_process_handle(),
                            aligned as *const c_void,
                            size,
                            flags,
                            PAGE_NOACCESS,
                            std::ptr::null_mut(),
                            0,
                        )
                    };
                    if !candidate.is_null() {
                        ptr = candidate;
                        break;
                    }
                }
            }
        }
        if ptr.is_null() {
            return Err(OsError::OutOfMemory);
        }
        let base = ptr as usize;
        let mut guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(base, PlaceholderReservation::new(base, size));
        Ok(VirtualRegion::from_raw(base, size, false))
    }

    fn map_physical_runs(
        &self,
        region: &VirtualRegion,
        offset: usize,
        len: usize,
        runs: &[PhysicalMapping],
    ) -> OsResult<()> {
        let range_base = validate_physical_runs(region, offset, len, runs)?;
        let range_end = range_base
            .checked_add(len)
            .ok_or(OsError::InvalidArgument("mapping range overflow"))?;

        // Expand each validated run into exact 64 KiB target slots so every mapped view
        // maintains `len == ALLOCATION_GRANULARITY`. Using a `BTreeMap` handles arbitrary
        // run ordering cleanly while providing O(log N) per-slot lookup.
        let mut desired: BTreeMap<usize, (&Arc<PhysicalSection>, u64)> = BTreeMap::new();
        for run in runs {
            let run_va = region
                .base()
                .checked_add(run.va_offset)
                .ok_or(OsError::InvalidAddress)?;
            for page_delta in (0..run.len).step_by(ALLOCATION_GRANULARITY) {
                let page_va = run_va
                    .checked_add(page_delta)
                    .ok_or(OsError::InvalidAddress)?;
                let sec_off = run
                    .section_offset
                    .checked_add(page_delta as u64)
                    .ok_or(OsError::InvalidArgument("section offset overflow"))?;
                desired.insert(page_va, (&run.section, sec_off));
            }
        }

        let api = load_physical_api()?;
        let mut dropped: Vec<Arc<PhysicalSection>> = Vec::new();
        let result = {
            let mut guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
            let Some(res) = guard.get_mut(&region.base()) else {
                return Err(OsError::InvalidAddress);
            };
            if res.size != region.size() {
                return Err(OsError::InvalidAddress);
            }
            let mut op_res: OsResult<()> = Ok(());
            for page_va in (range_base..range_end).step_by(ALLOCATION_GRANULARITY) {
                if let Some(&(desired_section, desired_sec_off)) = desired.get(&page_va) {
                    if let Some(existing) = res.mapped_views.get(&page_va)
                        && existing.len == ALLOCATION_GRANULARITY
                        && Arc::ptr_eq(&existing.section, desired_section)
                        && existing.section_offset == desired_sec_off
                    {
                        // Identical 64 KiB view already live: skip to avoid any transient unmap.
                        continue;
                    }
                    match res.unmap_range(api, page_va, ALLOCATION_GRANULARITY) {
                        Ok(mut slot_dropped) => dropped.append(&mut slot_dropped),
                        Err(err) => {
                            op_res = Err(err);
                            break;
                        }
                    }
                    if let Err(err) = res.carve_and_map_view(
                        api,
                        page_va,
                        ALLOCATION_GRANULARITY,
                        Arc::clone(desired_section),
                        desired_sec_off,
                    ) {
                        op_res = Err(err);
                        break;
                    }
                } else {
                    match res.unmap_range(api, page_va, ALLOCATION_GRANULARITY) {
                        Ok(mut slot_dropped) => dropped.append(&mut slot_dropped),
                        Err(err) => {
                            op_res = Err(err);
                            break;
                        }
                    }
                }
            }
            op_res
        };
        drop(dropped);
        result
    }

    fn unmap_physical(&self, region: &VirtualRegion, offset: usize, len: usize) -> OsResult<()> {
        let range_base = validate_subrange(region, offset, len, ALLOCATION_GRANULARITY)?;
        let api = load_physical_api()?;
        let dropped = {
            let mut guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
            let res = guard
                .get_mut(&region.base())
                .ok_or(OsError::InvalidAddress)?;
            if res.size != region.size() {
                return Err(OsError::InvalidAddress);
            }
            res.unmap_range(api, range_base, len)?
        };
        drop(dropped);
        Ok(())
    }

    fn free(&self, region: VirtualRegion) -> OsResult<()> {
        if region.base() == 0 {
            return Err(OsError::InvalidAddress);
        }
        let is_placeholder = self
            .placeholders
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&region.base());
        if is_placeholder {
            let api = load_physical_api()?;
            let dropped = {
                let mut guard = self.placeholders.lock().unwrap_or_else(|e| e.into_inner());
                let res = guard
                    .get_mut(&region.base())
                    .ok_or(OsError::InvalidAddress)?;
                let dropped = res.release_all(api)?;
                // Only remove tracking after the entire reservation has been released.
                guard.remove(&region.base());
                dropped
            };
            drop(dropped);
            return Ok(());
        }
        // SAFETY: `region.base()` is the base address of a `VirtualAlloc(MEM_RESERVE)` block.
        let ok = unsafe { VirtualFree(region.base() as *mut c_void, 0, MEM_RELEASE) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

struct WatchEntry {
    base: usize,
    size: usize,
    callback: Option<WatchCallback>,
}

/// Windows `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch` [`PageWatch`] backend.
pub struct WindowsPageWatch {
    page_size: usize,
    next_id: AtomicU64,
    entries: Mutex<HashMap<u64, WatchEntry>>,
}

impl std::fmt::Debug for WindowsPageWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowsPageWatch")
            .field("page_size", &self.page_size)
            .finish()
    }
}

impl WindowsPageWatch {
    /// Create a [`WindowsPageWatch`] tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            page_size: query_page_size(),
            next_id: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
        }
    }
}

impl Default for WindowsPageWatch {
    fn default() -> Self {
        Self::new()
    }
}

impl PageWatch for WindowsPageWatch {
    fn register_watch(
        &self,
        region: &VirtualRegion,
        callback: Option<WatchCallback>,
    ) -> OsResult<WatchHandle> {
        if !region.is_write_watched() {
            return Err(OsError::InvalidArgument(
                "VirtualRegion was not reserved with MEM_WRITE_WATCH",
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
        guard.insert(
            id,
            WatchEntry {
                base: region.base(),
                size: region.size(),
                callback,
            },
        );
        Ok(WatchHandle {
            id,
            base: region.base(),
            size: region.size(),
        })
    }

    fn poll_dirty_pages(&self, handle: &WatchHandle, reset: bool) -> OsResult<Vec<usize>> {
        let (base, size, callback) = {
            let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            let entry = guard.get(&handle.id).ok_or(OsError::InvalidAddress)?;
            (entry.base, entry.size, entry.callback.clone())
        };

        let max_pages = size.div_ceil(self.page_size).max(1);
        let mut addrs: Vec<*mut c_void> = vec![std::ptr::null_mut(); max_pages];
        let mut count = max_pages;
        let mut granularity = 0u32;
        let flags = if reset { WRITE_WATCH_FLAG_RESET } else { 0 };

        // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation and `addrs` holds `count` slots.
        let status = unsafe {
            GetWriteWatch(
                flags,
                base as *const c_void,
                size,
                addrs.as_mut_ptr(),
                &mut count,
                &mut granularity,
            )
        };
        if status != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }

        let dirty: Vec<usize> = addrs[..count].iter().map(|&p| p as usize).collect();
        if let Some(cb) = callback {
            for &addr in &dirty {
                cb(addr);
            }
        }
        Ok(dirty)
    }

    fn reset_dirty_pages(&self, handle: &WatchHandle) -> OsResult<()> {
        let (base, size) = {
            let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            let entry = guard.get(&handle.id).ok_or(OsError::InvalidAddress)?;
            (entry.base, entry.size)
        };
        // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation.
        let status = unsafe { ResetWriteWatch(base as *const c_void, size) };
        if status != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn unregister_watch(&self, handle: WatchHandle) -> OsResult<()> {
        let mut guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
        if guard.remove(&handle.id).is_none() {
            return Err(OsError::InvalidAddress);
        }
        Ok(())
    }
}

/// Windows `QueryPerformanceCounter` / `QueryPerformanceFrequency` [`HostClock`] backend.
#[derive(Debug, Clone, Copy)]
pub struct WindowsClock {
    frequency_hz: u64,
}

impl WindowsClock {
    /// Construct a [`WindowsClock`] caching `QueryPerformanceFrequency`.
    #[must_use]
    pub fn new() -> Self {
        let mut freq = 0i64;
        // SAFETY: `QueryPerformanceFrequency` always succeeds on Windows Vista+.
        unsafe { QueryPerformanceFrequency(&mut freq) };
        Self {
            frequency_hz: (freq.max(1)) as u64,
        }
    }
}

impl Default for WindowsClock {
    fn default() -> Self {
        Self::new()
    }
}

impl HostClock for WindowsClock {
    fn now_ticks(&self) -> u64 {
        let mut count = 0i64;
        // SAFETY: `QueryPerformanceCounter` always succeeds on Windows Vista+.
        unsafe { QueryPerformanceCounter(&mut count) };
        count.max(0) as u64
    }

    fn frequency_hz(&self) -> u64 {
        self.frequency_hz
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::error::OsError;
    use crate::memory::{ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, PhysicalMapping};
    use crate::physical::PhysicalSection;

    use super::WindowsMemory;

    #[test]
    fn placeholder_views_and_private_blocks_stay_64k_granular() {
        let g = ALLOCATION_GRANULARITY;
        let mem = WindowsMemory::new();
        let total = 7 * g;
        let sec = Arc::new(PhysicalSection::allocate(4 * g).unwrap());
        let region = mem.reserve_physical_at(None, total, g).unwrap();
        let base = region.base();

        // Map a 4 x 64 KiB contiguous physical run at pages 0..4.
        let run = PhysicalMapping {
            va_offset: 0,
            len: 4 * g,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 0, 4 * g, &[run]).unwrap();

        // Commit a 3 x 64 KiB private range at pages 4..7 in a single call.
        mem.commit(&region, 4 * g, 3 * g, MemoryProtection::ReadWrite)
            .unwrap();

        {
            let guard = mem.placeholders.lock().unwrap();
            let res = guard.get(&base).expect("tracked placeholder reservation");
            assert_eq!(res.mapped_views.len(), 4);
            for i in 0..4 {
                let va = base + i * g;
                let view = res.mapped_views.get(&va).expect("per-64K mapped view");
                assert!(va.is_multiple_of(g));
                assert_eq!(view.len, g);
                assert!(Arc::ptr_eq(&view.section, &sec));
                assert_eq!(view.section_offset, (i * g) as u64);
            }
            assert_eq!(res.private_blocks.len(), 3);
            for i in 0..3 {
                let va = base + (4 + i) * g;
                let &block_len = res.private_blocks.get(&va).expect("per-64K private block");
                assert!(va.is_multiple_of(g));
                assert_eq!(block_len, g);
            }
            assert!(res.free_placeholders.is_empty());
        }

        // Write sentinels to untouched physical pages (0, 2, 3) and private pages (4, 6).
        // SAFETY: all 7 pages are mapped/committed RW.
        unsafe {
            *region.as_mut_ptr() = 0x10;
            *region.as_mut_ptr().add(2 * g) = 0x12;
            *region.as_mut_ptr().add(3 * g) = 0x13;
            *region.as_mut_ptr().add(4 * g) = 0x24;
            *region.as_mut_ptr().add(6 * g) = 0x26;
        }

        // Unmap interior physical page 1; sibling views 0, 2, 3 must remain untouched 64 KiB entries.
        mem.unmap_physical(&region, g, g).unwrap();
        {
            let guard = mem.placeholders.lock().unwrap();
            let res = guard.get(&base).unwrap();
            let view_keys: Vec<usize> = res.mapped_views.keys().copied().collect();
            assert_eq!(view_keys, vec![base, base + 2 * g, base + 3 * g]);
            assert!(res.mapped_views.values().all(|v| v.len == g));
            let free: Vec<(usize, usize)> = res
                .free_placeholders
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            assert_eq!(free, vec![(base + g, g)]);
            assert_eq!(res.private_blocks.len(), 3);
            assert!(res.private_blocks.values().all(|&l| l == g));
        }

        // Replace interior private page 5 with a physical view; private pages 4 and 6 survive.
        let replace_p5 = PhysicalMapping {
            va_offset: 5 * g,
            len: g,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        mem.map_physical_runs(&region, 5 * g, g, &[replace_p5])
            .unwrap();
        {
            let guard = mem.placeholders.lock().unwrap();
            let res = guard.get(&base).unwrap();
            let pb_keys: Vec<usize> = res.private_blocks.keys().copied().collect();
            assert_eq!(pb_keys, vec![base + 4 * g, base + 6 * g]);
            assert!(res.private_blocks.values().all(|&l| l == g));
            let view_keys: Vec<usize> = res.mapped_views.keys().copied().collect();
            assert_eq!(
                view_keys,
                vec![base, base + 2 * g, base + 3 * g, base + 5 * g]
            );
            assert!(res.mapped_views.values().all(|v| v.len == g));
        }
        // SAFETY: pages 0, 2, 3, 4, 5, 6 are live RW; page 5 aliases `sec[0..64K)` (same as page 0).
        unsafe {
            assert_eq!(*region.as_ptr(), 0x10);
            assert_eq!(*region.as_ptr().add(2 * g), 0x12);
            assert_eq!(*region.as_ptr().add(3 * g), 0x13);
            assert_eq!(*region.as_ptr().add(4 * g), 0x24);
            assert_eq!(*region.as_ptr().add(5 * g), 0x10);
            assert_eq!(*region.as_ptr().add(6 * g), 0x26);
        }

        // Verify `protect_placeholder_range` rolls back earlier chunks when a later chunk fails
        // on a free placeholder: page 0 is RW mapped while page 1 is an unmapped free placeholder.
        let err = mem.protect(&region, 0, 2 * g, MemoryProtection::ReadOnly);
        assert!(matches!(err, Err(OsError::Io(_))));
        // If rollback restored page 0 to `PAGE_READWRITE`, writing to page 0 succeeds without fault.
        // SAFETY: page 0 is mapped RW after rollback.
        unsafe {
            *region.as_mut_ptr() = 0x5A;
            assert_eq!(*region.as_ptr(), 0x5A);
        }

        mem.free(region).unwrap();
        assert!(mem.placeholders.lock().unwrap().is_empty());
    }
}
