//! Windows (`windows-sys`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_INSUFFICIENT_BUFFER, HANDLE, HMODULE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT, MEM_EXTENDED_PARAMETER,
    MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    MemExtendedParameterAddressRequirements, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
    ResetWriteWatch, SEC_COMMIT, UnmapViewOfFile, VIRTUAL_ALLOCATION_TYPE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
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

const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = 0x0020_0000;
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
const WRITE_WATCH_FLAG_RESET: u32 = 0x0000_0001;

/// Exclusive 40-bit GPU virtual address ceiling (`1 TiB`) on 64-bit Windows.
///
/// Guest virtual reservations must satisfy `base + size <= GUEST_GPU_VA_CEILING` so every
/// guest byte address has bits `[63:40] == 0`.
#[cfg(target_pointer_width = "64")]
const GUEST_GPU_VA_CEILING: usize = 1usize << 40;

/// Inclusive upper address bound passed to `MEM_ADDRESS_REQUIREMENTS::HighestEndingAddress`
/// (`0x0000_00FF_FFFF_FFFF`, which is `64 KiB - 1` aligned as required by Win32).
#[cfg(target_pointer_width = "64")]
const GUEST_GPU_VA_HIGHEST_ENDING_ADDRESS: usize = GUEST_GPU_VA_CEILING - 1;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<MEM_ADDRESS_REQUIREMENTS>() == 24);
    assert!(std::mem::align_of::<MEM_ADDRESS_REQUIREMENTS>() == 8);
    assert!(std::mem::size_of::<MEM_EXTENDED_PARAMETER>() == 16);
    assert!(std::mem::align_of::<MEM_EXTENDED_PARAMETER>() == 8);
    assert!((GUEST_GPU_VA_CEILING & (ALLOCATION_GRANULARITY - 1)) == 0);
    assert!(
        (GUEST_GPU_VA_HIGHEST_ENDING_ADDRESS & (ALLOCATION_GRANULARITY - 1))
            == (ALLOCATION_GRANULARITY - 1)
    );
};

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
    extended_parameters: *mut MEM_EXTENDED_PARAMETER,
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

fn kernelbase_module() -> HMODULE {
    let dll_name: Vec<u16> = "kernelbase.dll\0".encode_utf16().collect();
    // SAFETY: `dll_name` is a NUL-terminated UTF-16 string and `kernelbase.dll`
    // is loaded in every Win32 process.
    unsafe { GetModuleHandleW(dll_name.as_ptr()) }
}

fn load_virtual_alloc2() -> Option<VirtualAlloc2Fn> {
    static VA2: OnceLock<Option<VirtualAlloc2Fn>> = OnceLock::new();
    *VA2.get_or_init(|| {
        let module = kernelbase_module();
        if module.is_null() {
            return None;
        }
        // SAFETY: looking up documented Windows 10 1803+ export by NUL-terminated ASCII name.
        unsafe {
            let va2 = GetProcAddress(module, c"VirtualAlloc2".as_ptr().cast())?;
            Some(std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                VirtualAlloc2Fn,
            >(va2))
        }
    })
}

fn load_physical_api() -> OsResult<&'static Win32PhysicalApi> {
    static API: OnceLock<Option<Win32PhysicalApi>> = OnceLock::new();
    let opt = API.get_or_init(|| {
        let module = kernelbase_module();
        if module.is_null() {
            return None;
        }
        let virtual_alloc2 = load_virtual_alloc2()?;
        // SAFETY: looking up documented Windows 10 1803+ exports by NUL-terminated ASCII name.
        unsafe {
            let cfm = GetProcAddress(module, c"CreateFileMappingW".as_ptr().cast())?;
            let mv3 = GetProcAddress(module, c"MapViewOfFile3".as_ptr().cast())?;
            let umv2 = GetProcAddress(module, c"UnmapViewOfFile2".as_ptr().cast())?;
            Some(Win32PhysicalApi {
                create_file_mapping_w: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    CreateFileMappingWFn,
                >(cfm),
                virtual_alloc2,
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

fn is_within_guest_va_limit(base: usize, size: usize) -> bool {
    #[cfg(target_pointer_width = "64")]
    {
        base.checked_add(size)
            .is_some_and(|end| end <= GUEST_GPU_VA_CEILING)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        base.checked_add(size).is_some()
    }
}

/// Reserve `[base, base + size)` via `VirtualAlloc2` constrained strictly below the
/// 40-bit GPU VA ceiling on 64-bit Windows (`base + size <= (1usize << 40)`), with
/// kernel-enforced power-of-two alignment whenever `align > ALLOCATION_GRANULARITY`.
///
/// Fails closed with [`OsError::OutOfMemory`] if `VirtualAlloc2` cannot satisfy the
/// bounded request.
fn reserve_bounded_virtual_alloc2(
    virtual_alloc2: VirtualAlloc2Fn,
    size: usize,
    align: usize,
    flags: VIRTUAL_ALLOCATION_TYPE,
) -> OsResult<usize> {
    let req_align = if align > ALLOCATION_GRANULARITY {
        align
    } else {
        0
    };

    #[cfg(target_pointer_width = "64")]
    let highest_ending = GUEST_GPU_VA_HIGHEST_ENDING_ADDRESS as *mut c_void;
    #[cfg(not(target_pointer_width = "64"))]
    let highest_ending = std::ptr::null_mut();

    let mut addr_req = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: std::ptr::null_mut(),
        HighestEndingAddress: highest_ending,
        Alignment: req_align,
    };

    let use_ext = !addr_req.HighestEndingAddress.is_null() || addr_req.Alignment != 0;
    let mut ext = MEM_EXTENDED_PARAMETER::default();
    let (ext_ptr, ext_count) = if use_ext {
        ext.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        ext.Anonymous2.Pointer = std::ptr::from_mut(&mut addr_req).cast::<c_void>();
        (std::ptr::from_mut(&mut ext), 1u32)
    } else {
        (std::ptr::null_mut(), 0u32)
    };

    // SAFETY: `BaseAddress` is null so `MEM_ADDRESS_REQUIREMENTS` is permitted;
    // `addr_req` and `ext` stay alive across the synchronous `VirtualAlloc2` call,
    // `HighestEndingAddress` is `(64 KiB - 1)`-aligned on 64-bit Windows, and
    // `Alignment` is either `0` or a power-of-two multiple of `ALLOCATION_GRANULARITY`.
    let ptr = unsafe {
        virtual_alloc2(
            current_process_handle(),
            std::ptr::null(),
            size,
            flags,
            PAGE_NOACCESS,
            ext_ptr,
            ext_count,
        )
    };
    if ptr.is_null() {
        return Err(OsError::OutOfMemory);
    }
    let base = ptr as usize;
    if !base.is_multiple_of(align) || !is_within_guest_va_limit(base, size) {
        // SAFETY: `ptr` was just returned by `VirtualAlloc2(..., MEM_RESERVE, ...)`.
        unsafe {
            VirtualFree(ptr, 0, MEM_RELEASE);
        }
        return Err(OsError::OutOfMemory);
    }
    Ok(base)
}

/// Legacy pre-Windows 10 1803 fallback used only when `VirtualAlloc2` is absent from
/// `kernelbase.dll`.
fn reserve_legacy_virtual_alloc(
    size: usize,
    align: usize,
    flags: VIRTUAL_ALLOCATION_TYPE,
) -> OsResult<usize> {
    if align <= ALLOCATION_GRANULARITY {
        // SAFETY: reserving unbacked virtual address space with PAGE_NOACCESS.
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, flags, PAGE_NOACCESS) };
        if ptr.is_null() {
            return Err(OsError::OutOfMemory);
        }
        return Ok(ptr as usize);
    }

    // For alignments larger than 64 KiB without `VirtualAlloc2`, probe a free VA hole of
    // `size + align` and reserve at the aligned sub-address.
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
            return Ok(ptr as usize);
        }
    }

    Err(OsError::OutOfMemory)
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
        let base = if let Some(virtual_alloc2) = load_virtual_alloc2() {
            reserve_bounded_virtual_alloc2(virtual_alloc2, size, align, flags)?
        } else {
            reserve_legacy_virtual_alloc(size, align, flags)?
        };
        Ok(VirtualRegion::from_raw(base, size, write_watch))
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
            && is_within_guest_va_limit(hint, size)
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

        let mut base = 0usize;
        if let Some(hint) = preferred_base
            && hint != 0
            && hint.is_multiple_of(align)
            && is_within_guest_va_limit(hint, size)
        {
            // SAFETY: reserving an exact preferred placeholder range with `PAGE_NOACCESS`;
            // `extended_parameters` must be null/0 whenever `BaseAddress` is non-null.
            let ptr = unsafe {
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
            if !ptr.is_null() {
                base = ptr as usize;
            }
        }
        if base == 0 {
            base = reserve_bounded_virtual_alloc2(api.virtual_alloc2, size, align, flags)?;
        }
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
    /// Lazily grown scratch buffer for watched regions larger than `STACK_PROBE_CAP` pages
    /// so repeated dirty polls reuse storage instead of reallocating per submit.
    scratch: Mutex<Vec<usize>>,
}

const _: () = {
    assert!(std::mem::size_of::<usize>() == std::mem::size_of::<*mut c_void>());
    assert!(std::mem::align_of::<usize>() == std::mem::align_of::<*mut c_void>());
};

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
            scratch: Mutex::new(Vec::new()),
        }
    }

    fn poll_dirty_pages_full(
        &self,
        base: usize,
        size: usize,
        max_pages: usize,
        flags: u32,
    ) -> OsResult<Vec<usize>> {
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if scratch.len() < max_pages {
            scratch.resize(max_pages, 0);
        }
        let mut full_count = max_pages;
        let mut granularity = 0u32;
        // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation,
        // `scratch.len() >= max_pages`, and `usize` matches `*mut c_void` size and alignment.
        let status = unsafe {
            GetWriteWatch(
                flags,
                base as *const c_void,
                size,
                scratch.as_mut_ptr().cast::<*mut c_void>(),
                &mut full_count,
                &mut granularity,
            )
        };
        if status != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        if full_count == 0 {
            Ok(Vec::new())
        } else {
            Ok(scratch[..full_count].to_vec())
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
        const STACK_PROBE_CAP: usize = 512;

        let (base, size, callback) = {
            let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            let entry = guard.get(&handle.id).ok_or(OsError::InvalidAddress)?;
            (entry.base, entry.size, entry.callback.clone())
        };

        let max_pages = size.div_ceil(self.page_size).max(1);
        let flags = if reset { WRITE_WATCH_FLAG_RESET } else { 0 };
        let mut stack_buf: [*mut c_void; STACK_PROBE_CAP] = [std::ptr::null_mut(); STACK_PROBE_CAP];
        let mut granularity = 0u32;

        let dirty: Vec<usize> = if max_pages <= STACK_PROBE_CAP {
            // The entire region fits in the stack buffer: issue one single atomic
            // `GetWriteWatch` call with the caller's exact `flags` and zero heap allocation.
            let mut count = max_pages;
            // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation and
            // `stack_buf` has `STACK_PROBE_CAP >= max_pages` slots.
            let status = unsafe {
                GetWriteWatch(
                    flags,
                    base as *const c_void,
                    size,
                    stack_buf.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if status != 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
            if count == 0 {
                Vec::new()
            } else {
                stack_buf[..count].iter().map(|&p| p as usize).collect()
            }
        } else {
            // Region exceeds 512 pages: probe FIRST with `flags = 0` (never passing
            // `WRITE_WATCH_FLAG_RESET` to a truncated probe buffer) so zero-dirty polls and
            // small `reset == false` polls avoid touching the full-sized scratch buffer.
            let mut count = STACK_PROBE_CAP;
            // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation and
            // `stack_buf` holds `STACK_PROBE_CAP` slots.
            let probe_status = unsafe {
                GetWriteWatch(
                    0,
                    base as *const c_void,
                    size,
                    stack_buf.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if probe_status == 0 {
                if count == 0 {
                    Vec::new()
                } else if !reset && count < STACK_PROBE_CAP {
                    stack_buf[..count].iter().map(|&p| p as usize).collect()
                } else {
                    // Either `reset == true` with >=1 dirty page, or the probe filled all
                    // 512 slots: issue one single atomic `GetWriteWatch` with the caller's
                    // exact `flags` into the lazily grown scratch buffer.
                    self.poll_dirty_pages_full(base, size, max_pages, flags)?
                }
            } else {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) {
                    return Err(OsError::Io(err));
                }
                self.poll_dirty_pages_full(base, size, max_pages, flags)?
            }
        };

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

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(u_period: u32) -> u32;
    fn timeEndPeriod(u_period: u32) -> u32;
}

static HIGH_RES_TIMER_REFCOUNT: Mutex<usize> = Mutex::new(0);

fn acquire_high_res_timer_with(count: &Mutex<usize>, on_enter: impl FnOnce() -> bool) -> bool {
    let mut guard = count.lock().unwrap_or_else(|e| e.into_inner());
    if *guard == 0 {
        if !on_enter() {
            return false;
        }
        *guard = 1;
        true
    } else {
        *guard = guard.saturating_add(1);
        true
    }
}

fn release_high_res_timer_with(count: &Mutex<usize>, on_exit: impl FnOnce()) {
    let mut guard = count.lock().unwrap_or_else(|e| e.into_inner());
    if *guard == 0 {
        return;
    }
    *guard -= 1;
    if *guard == 0 {
        on_exit();
    }
}

/// Refcounted RAII guard requesting a 1 ms Windows multimedia timer resolution
/// (`timeBeginPeriod(1)` / `timeEndPeriod(1)`) while active.
///
/// The first active guard raises timer resolution; the last guard restores it.
/// Calls serialize through an internal mutex so concurrent acquire/drop pairs
/// cannot race on the OS timer period.
#[derive(Debug)]
pub struct HighResTimerGuard {
    active: bool,
}

impl HighResTimerGuard {
    /// Acquire a high-resolution timer period guard.
    #[must_use]
    pub fn acquire() -> Self {
        let active = acquire_high_res_timer_with(&HIGH_RES_TIMER_REFCOUNT, || {
            // SAFETY: `timeBeginPeriod(1)` is a documented `winmm.dll` call with no pointer args.
            unsafe { timeBeginPeriod(1) == 0 }
        });
        Self { active }
    }

    /// Return whether this guard actively holds a timer-resolution reference.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for HighResTimerGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            release_high_res_timer_with(&HIGH_RES_TIMER_REFCOUNT, || {
                // SAFETY: Paired 1:1 with the `0 -> 1` `timeBeginPeriod(1)` transition above.
                unsafe {
                    let _ = timeEndPeriod(1);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::error::OsError;
    use crate::memory::{
        ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion,
    };
    use crate::physical::PhysicalSection;
    use crate::watch::PageWatch;

    use super::{WindowsMemory, WindowsPageWatch, is_within_guest_va_limit, load_virtual_alloc2};

    #[cfg(target_pointer_width = "64")]
    use super::GUEST_GPU_VA_CEILING;

    fn assert_region_within_40bit_va(region: &VirtualRegion, expected_size: usize, align: usize) {
        let eff_align = if align == 0 {
            ALLOCATION_GRANULARITY
        } else {
            align
        };
        assert_ne!(region.base(), 0, "reservation base must be non-zero");
        assert_eq!(region.size(), expected_size);
        assert_eq!(
            region.base() % eff_align,
            0,
            "base {:#x} is not aligned to {eff_align:#x}",
            region.base()
        );
        #[cfg(target_pointer_width = "64")]
        {
            let end = region
                .base()
                .checked_add(region.size())
                .expect("region base + size must not overflow");
            assert!(
                end <= GUEST_GPU_VA_CEILING,
                "reservation [{:#x}, {end:#x}) exceeds 40-bit GPU VA ceiling ({:#x})",
                region.base(),
                GUEST_GPU_VA_CEILING
            );
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn guest_va_limit_helper_checks_exact_40bit_boundaries() {
        let g = ALLOCATION_GRANULARITY;
        assert!(is_within_guest_va_limit(g, g));
        assert!(is_within_guest_va_limit(GUEST_GPU_VA_CEILING - g, g));
        assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING - g, 2 * g));
        assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING, g));
        assert!(!is_within_guest_va_limit(GUEST_GPU_VA_CEILING + g, g));
        assert!(!is_within_guest_va_limit(usize::MAX - (g - 1), 2 * g));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn default_and_large_alignment_reservations_stay_within_40bit_va() {
        assert!(
            load_virtual_alloc2().is_some(),
            "VirtualAlloc2 must resolve from kernelbase.dll on Windows 10 1803+"
        );

        let mem = WindowsMemory::new();
        let g = ALLOCATION_GRANULARITY;
        let align_2m = 2 * 1024 * 1024;
        let align_4m = 4 * 1024 * 1024;

        let cases: &[(usize, usize)] = &[
            (g, 0),
            (4 * g, g),
            (g, align_2m),
            (align_2m, align_2m),
            (g, align_4m),
            (align_4m, align_4m),
            (2 * align_4m, align_2m),
        ];

        for &(size, align) in cases {
            let r = mem.reserve(size, align).unwrap();
            assert_region_within_40bit_va(&r, size, align);
            mem.commit(&r, 0, mem.page_size(), MemoryProtection::ReadWrite)
                .unwrap();
            // SAFETY: first page of `r` was just committed ReadWrite.
            unsafe {
                *r.as_mut_ptr() = 0xA5;
                assert_eq!(*r.as_ptr(), 0xA5);
            }
            mem.free(r).unwrap();

            let r_at = mem.reserve_at(None, size, align).unwrap();
            assert_region_within_40bit_va(&r_at, size, align);
            mem.free(r_at).unwrap();

            let r_phys = mem.reserve_physical_at(None, size, align).unwrap();
            assert_region_within_40bit_va(&r_phys, size, align);
            mem.free(r_phys).unwrap();
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn reserve_at_and_physical_hints_enforce_40bit_va_ceiling() {
        let mem = WindowsMemory::new();
        let g = ALLOCATION_GRANULARITY;
        let above_hints = [
            GUEST_GPU_VA_CEILING,
            GUEST_GPU_VA_CEILING + 0x0000_00C7_0000_0000,
            GUEST_GPU_VA_CEILING - g, // straddles ceiling when size == 2 * g
        ];

        for &hint in &above_hints {
            let r = mem.reserve_at(Some(hint), 2 * g, g).unwrap();
            assert_region_within_40bit_va(&r, 2 * g, g);
            assert_ne!(r.base(), hint);
            mem.free(r).unwrap();

            let r_phys = mem.reserve_physical_at(Some(hint), 2 * g, g).unwrap();
            assert_region_within_40bit_va(&r_phys, 2 * g, g);
            assert_ne!(r_phys.base(), hint);
            mem.free(r_phys).unwrap();
        }

        // Busy in-ceiling hint falls back within 40-bit space.
        let busy = mem.reserve(2 * g, g).unwrap();
        assert_region_within_40bit_va(&busy, 2 * g, g);
        let fallback = mem.reserve_at(Some(busy.base()), 2 * g, g).unwrap();
        assert_region_within_40bit_va(&fallback, 2 * g, g);
        assert_ne!(fallback.base(), busy.base());
        let phys_fallback = mem
            .reserve_physical_at(Some(busy.base()), 2 * g, g)
            .unwrap();
        assert_region_within_40bit_va(&phys_fallback, 2 * g, g);
        assert_ne!(phys_fallback.base(), busy.base());

        let reusable_hint = fallback.base();
        mem.free(phys_fallback).unwrap();
        mem.free(fallback).unwrap();
        mem.free(busy).unwrap();

        // An uncontested in-ceiling hint stays within 40-bit space for both ordinary and
        // physical placeholder reservations.
        let in_range = mem.reserve_at(Some(reusable_hint), 2 * g, g).unwrap();
        assert_region_within_40bit_va(&in_range, 2 * g, g);
        mem.free(in_range).unwrap();

        let phys_in_range = mem
            .reserve_physical_at(Some(reusable_hint), 2 * g, g)
            .unwrap();
        assert_region_within_40bit_va(&phys_in_range, 2 * g, g);
        mem.free(phys_in_range).unwrap();
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn reserve_watched_stays_within_40bit_va_and_reports_dirty_pages() {
        let mem = WindowsMemory::new();
        let watch = WindowsPageWatch::new();
        let page = mem.page_size();
        let g = ALLOCATION_GRANULARITY;
        let align_2m = 2 * 1024 * 1024;
        let align_4m = 4 * 1024 * 1024;

        for &(size, align) in &[(g, 0), (g, align_2m), (align_4m, align_4m)] {
            let region = mem.reserve_watched(size, align).unwrap();
            assert!(region.is_write_watched());
            assert_region_within_40bit_va(&region, size, align);

            mem.commit(&region, 0, page * 4, MemoryProtection::ReadWrite)
                .unwrap();
            let handle = watch.register_watch(&region, None).unwrap();
            watch.reset_dirty_pages(&handle).unwrap();

            let page1 = region.base() + page;
            let page3 = region.base() + page * 3;
            // SAFETY: pages 0..4 are committed ReadWrite inside `region`.
            unsafe {
                *(page1 as *mut u8) = 0x33;
                *(page3 as *mut u8) = 0x77;
            }

            let dirty = watch.poll_dirty_pages(&handle, true).unwrap();
            assert!(
                dirty.contains(&page1) && dirty.contains(&page3),
                "expected dirty pages {page1:#x} and {page3:#x}, got {dirty:x?}"
            );
            let after_reset = watch.poll_dirty_pages(&handle, false).unwrap();
            assert!(
                after_reset.is_empty(),
                "expected empty dirty list after reset, got {after_reset:x?}"
            );

            watch.unregister_watch(handle).unwrap();
            mem.free(region).unwrap();
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn physical_40bit_large_alignment_maps_splits_and_coalesces_cleanly() {
        let mem = WindowsMemory::new();
        let g = ALLOCATION_GRANULARITY;
        let align_2m = 2 * 1024 * 1024;
        let align_4m = 4 * 1024 * 1024;

        for &align in &[align_2m, align_4m] {
            let total = 4 * g;
            let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
            let region = mem.reserve_physical_at(None, total, align).unwrap();
            assert_region_within_40bit_va(&region, total, align);

            let full_run = PhysicalMapping {
                va_offset: 0,
                len: total,
                section: Arc::clone(&sec),
                section_offset: 0,
            };
            mem.map_physical_runs(&region, 0, total, &[full_run])
                .unwrap();

            // SAFETY: all 4 x 64 KiB pages are mapped RW.
            unsafe {
                for i in 0..4 {
                    *region.as_mut_ptr().add(i * g) = 0x40 + i as u8;
                }
            }

            // Unmap interior pages 1..3 (split) and coalesce them back on unmap.
            mem.unmap_physical(&region, g, 2 * g).unwrap();
            {
                let guard = mem.placeholders.lock().unwrap();
                let res = guard.get(&region.base()).unwrap();
                let free: Vec<(usize, usize)> = res
                    .free_placeholders
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                assert_eq!(free, vec![(region.base() + g, 2 * g)]);
            }

            // Remap pages 1..3 reversed against section pages 3 and 0.
            let remap = [
                PhysicalMapping {
                    va_offset: g,
                    len: g,
                    section: Arc::clone(&sec),
                    section_offset: (3 * g) as u64,
                },
                PhysicalMapping {
                    va_offset: 2 * g,
                    len: g,
                    section: Arc::clone(&sec),
                    section_offset: 0,
                },
            ];
            mem.map_physical_runs(&region, g, 2 * g, &remap).unwrap();

            // SAFETY: all 4 pages are mapped RW with expected aliases.
            unsafe {
                assert_eq!(*region.as_ptr(), 0x40);
                assert_eq!(*region.as_ptr().add(g), 0x43);
                assert_eq!(*region.as_ptr().add(2 * g), 0x40);
                assert_eq!(*region.as_ptr().add(3 * g), 0x43);
            }

            // Unmap all and verify full coalescing back to a single placeholder before free.
            mem.unmap_physical(&region, 0, total).unwrap();
            {
                let guard = mem.placeholders.lock().unwrap();
                let res = guard.get(&region.base()).unwrap();
                let free: Vec<(usize, usize)> = res
                    .free_placeholders
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                assert_eq!(free, vec![(region.base(), total)]);
            }

            mem.free(region).unwrap();
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn bounded_reservation_fails_closed_when_impossible_below_40bit_va() {
        let mem = WindowsMemory::new();
        let g = ALLOCATION_GRANULARITY;

        // Alignment == 1 TiB cannot be satisfied strictly below 1 TiB; must fail closed
        // instead of falling back to an unbounded above-40-bit `VirtualAlloc`.
        match mem.reserve(g, GUEST_GPU_VA_CEILING) {
            Err(OsError::OutOfMemory) => {}
            Ok(region) => {
                let base = region.base();
                let _ = mem.free(region);
                panic!("expected fail-closed OutOfMemory, got reservation at {base:#x}");
            }
            Err(other) => panic!("expected OutOfMemory, got {other:?}"),
        }

        // Size == 1 TiB cannot fit below 1 TiB (low 64 KiB + process image occupy range).
        match mem.reserve(GUEST_GPU_VA_CEILING, g) {
            Err(OsError::OutOfMemory) => {}
            Ok(region) => {
                let base = region.base();
                let _ = mem.free(region);
                panic!("expected fail-closed OutOfMemory, got 1 TiB reservation at {base:#x}");
            }
            Err(other) => panic!("expected OutOfMemory, got {other:?}"),
        }

        // Physical placeholder reservations must also fail closed below 1 TiB.
        match mem.reserve_physical_at(None, g, GUEST_GPU_VA_CEILING) {
            Err(OsError::OutOfMemory) => {}
            Ok(region) => {
                let base = region.base();
                let _ = mem.free(region);
                panic!("expected fail-closed OutOfMemory for physical placeholder, got {base:#x}");
            }
            Err(other) => panic!("expected OutOfMemory, got {other:?}"),
        }
    }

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

    #[test]
    fn high_res_timer_guard_refcounts_begin_and_end() {
        let count = std::sync::Mutex::new(0usize);
        let mut begins = 0usize;
        let mut ends = 0usize;

        assert!(super::acquire_high_res_timer_with(&count, || {
            begins += 1;
            true
        }));
        assert_eq!(*count.lock().unwrap(), 1);
        assert_eq!(begins, 1);

        // Second acquire increments without re-entering OS call.
        assert!(super::acquire_high_res_timer_with(&count, || {
            begins += 1;
            true
        }));
        assert_eq!(*count.lock().unwrap(), 2);
        assert_eq!(begins, 1);

        // First release decrements without exiting OS call.
        super::release_high_res_timer_with(&count, || {
            ends += 1;
        });
        assert_eq!(*count.lock().unwrap(), 1);
        assert_eq!(ends, 0);

        // Last release exits OS call exactly once.
        super::release_high_res_timer_with(&count, || {
            ends += 1;
        });
        assert_eq!(*count.lock().unwrap(), 0);
        assert_eq!(ends, 1);

        // Extra release is a safe no-op.
        super::release_high_res_timer_with(&count, || {
            ends += 1;
        });
        assert_eq!(*count.lock().unwrap(), 0);
        assert_eq!(ends, 1);

        // Failed acquire leaves refcount unchanged at 0.
        assert!(!super::acquire_high_res_timer_with(&count, || false));
        assert_eq!(*count.lock().unwrap(), 0);

        // Real OS guard acquire/drop succeeds cleanly.
        let g1 = super::HighResTimerGuard::acquire();
        let g2 = super::HighResTimerGuard::acquire();
        assert!(g1.is_active());
        assert!(g2.is_active());
        drop(g1);
        drop(g2);
    }

    #[test]
    fn page_watch_poll_dirty_pages_handles_zero_small_exact_and_overflow_with_reset_modes() {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mem = WindowsMemory::new();
        let watch = WindowsPageWatch::new();
        let page = mem.page_size();
        // 1024 pages (4 MiB on 4 KiB pages) so we can exercise 0, <512, 512, and >512 dirty pages.
        let total_pages = 1024usize;
        let region_size = (total_pages * page)
            .div_ceil(ALLOCATION_GRANULARITY)
            .saturating_mul(ALLOCATION_GRANULARITY);
        let region = mem.reserve_watched(region_size, 0).unwrap();
        mem.commit(&region, 0, total_pages * page, MemoryProtection::ReadWrite)
            .unwrap();

        let cb_hits = Arc::new(AtomicUsize::new(0));
        let cb_hits_clone = Arc::clone(&cb_hits);
        let handle = watch
            .register_watch(
                &region,
                Some(Arc::new(move |_| {
                    cb_hits_clone.fetch_add(1, Ordering::Relaxed);
                })),
            )
            .unwrap();

        watch.reset_dirty_pages(&handle).unwrap();

        // 0 dirty pages with reset=false and reset=true must never grow the scratch buffer.
        assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());
        assert!(watch.poll_dirty_pages(&handle, true).unwrap().is_empty());
        assert_eq!(cb_hits.load(Ordering::Relaxed), 0);
        assert!(watch.scratch.lock().unwrap().is_empty());

        let touch_pages = |indices: &[usize]| -> BTreeSet<usize> {
            let mut expected = BTreeSet::new();
            for &idx in indices {
                let addr = region.base() + idx * page;
                // SAFETY: `idx < total_pages` and `0..total_pages` are committed ReadWrite.
                unsafe {
                    *(addr as *mut u8) = (idx & 0xFF) as u8;
                }
                expected.insert(addr);
            }
            expected
        };

        // < 512 dirty pages (19 pages), reset=false must preserve dirty bits without growing
        // the scratch buffer; reset=true atomically fetches and clears.
        let small_indices: Vec<usize> = (0..19).map(|i| i * 37).collect();
        let small_expected = touch_pages(&small_indices);

        cb_hits.store(0, Ordering::Relaxed);
        let poll_no_reset_1 = watch.poll_dirty_pages(&handle, false).unwrap();
        assert_eq!(poll_no_reset_1.len(), small_expected.len());
        assert_eq!(
            poll_no_reset_1.iter().copied().collect::<BTreeSet<_>>(),
            small_expected
        );
        assert_eq!(cb_hits.load(Ordering::Relaxed), small_expected.len());
        assert!(watch.scratch.lock().unwrap().is_empty());

        let poll_no_reset_2 = watch.poll_dirty_pages(&handle, false).unwrap();
        assert_eq!(poll_no_reset_2.len(), small_expected.len());
        assert_eq!(
            poll_no_reset_2.iter().copied().collect::<BTreeSet<_>>(),
            small_expected
        );

        let poll_reset = watch.poll_dirty_pages(&handle, true).unwrap();
        assert_eq!(poll_reset.len(), small_expected.len());
        assert_eq!(
            poll_reset.iter().copied().collect::<BTreeSet<_>>(),
            small_expected
        );
        assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

        // Exactly 512 dirty pages (stack probe boundary).
        let boundary_indices: Vec<usize> = (0..512).collect();
        let boundary_expected = touch_pages(&boundary_indices);

        let boundary_no_reset = watch.poll_dirty_pages(&handle, false).unwrap();
        assert_eq!(boundary_no_reset.len(), 512);
        assert_eq!(
            boundary_no_reset.iter().copied().collect::<BTreeSet<_>>(),
            boundary_expected
        );

        let boundary_reset = watch.poll_dirty_pages(&handle, true).unwrap();
        assert_eq!(boundary_reset.len(), 512);
        assert_eq!(
            boundary_reset.iter().copied().collect::<BTreeSet<_>>(),
            boundary_expected
        );
        assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

        // > 512 dirty pages (700 pages): exercises full-buffer fallback for both reset modes.
        let large_indices: Vec<usize> = (0..700).collect();
        let large_expected = touch_pages(&large_indices);

        cb_hits.store(0, Ordering::Relaxed);
        let large_no_reset_1 = watch.poll_dirty_pages(&handle, false).unwrap();
        assert_eq!(large_no_reset_1.len(), 700);
        assert_eq!(
            large_no_reset_1.iter().copied().collect::<BTreeSet<_>>(),
            large_expected
        );
        assert_eq!(cb_hits.load(Ordering::Relaxed), 700);

        // Second poll with reset=false must still see all 700 pages (no hidden reset).
        let large_no_reset_2 = watch.poll_dirty_pages(&handle, false).unwrap();
        assert_eq!(large_no_reset_2.len(), 700);
        assert_eq!(
            large_no_reset_2.iter().copied().collect::<BTreeSet<_>>(),
            large_expected
        );

        // Poll with reset=true must return all 700 pages (first 512 + remaining 188) and clear.
        let large_reset = watch.poll_dirty_pages(&handle, true).unwrap();
        assert_eq!(large_reset.len(), 700);
        assert_eq!(
            large_reset.iter().copied().collect::<BTreeSet<_>>(),
            large_expected
        );
        assert!(watch.poll_dirty_pages(&handle, false).unwrap().is_empty());

        watch.unregister_watch(handle).unwrap();
        mem.free(region).unwrap();
    }
}
