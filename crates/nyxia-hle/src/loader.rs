//! PE32+ image loader mapping directly from [`TitleVfs`] into [`HostMemory`].

use crate::tls_bridge::call_guest;
use std::sync::Arc;

use nyxia_os::{ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion};
use nyxia_vfs::TitleVfs;

use crate::error::{HleError, HleResult};
use crate::exports::ExportRegistry;
use crate::pe::{
    IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, PeImage, RelocKind,
    RuntimeFunction,
};
use crate::tls::{self, StaticTlsTemplate};

/// Options controlling [`PeLoader`] virtual address placement and import handling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadOptions {
    /// Force the image to be relocated away from its preferred `ImageBase`,
    /// deterministically exercising `.reloc` base relocation logic.
    pub force_rebase: bool,
    /// Allow unresolved IAT entries to be zero-stubbed instead of returning
    /// [`HleError::UnresolvedImport`]. Intended for diagnostics only.
    pub allow_stub_missing: bool,
    /// Resolve PE32+ delay-load imports (`DataDirectory[13]`) at load time.
    pub resolve_delay_imports: bool,
}

/// Owned mapped PE32+ image in [`HostMemory`].
///
/// Automatically releases its virtual memory reservation on [`Drop`].
pub struct LoadedImage {
    memory: Arc<dyn HostMemory>,
    region: Option<VirtualRegion>,
    pe: PeImage,
    reloc_delta: i64,
    relocations_applied: usize,
    resolved_imports: usize,
    stubbed_imports: usize,
    page_protections: Vec<MemoryProtection>,
    page_size: usize,
    static_tls_template: Option<StaticTlsTemplate>,
    has_assigned_static_tls_index: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for LoadedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedImage")
            .field("base", &format_args!("{:#x}", self.base()))
            .field("image_size", &self.image_size())
            .field(
                "entry_point_rva",
                &format_args!("{:#x}", self.entry_point_rva()),
            )
            .field("reloc_delta", &self.reloc_delta)
            .field("relocations_applied", &self.relocations_applied)
            .field("resolved_imports", &self.resolved_imports)
            .field("stubbed_imports", &self.stubbed_imports)
            .finish()
    }
}

impl LoadedImage {
    /// Virtual base address where the image is mapped.
    #[must_use]
    pub fn base(&self) -> usize {
        self.region.as_ref().map_or(0, VirtualRegion::base)
    }

    /// Declared `SizeOfImage` in bytes.
    #[must_use]
    pub const fn image_size(&self) -> usize {
        self.pe.optional.size_of_image as usize
    }

    /// Entry point RVA from the PE32+ optional header.
    #[must_use]
    pub const fn entry_point_rva(&self) -> u32 {
        self.pe.optional.address_of_entry_point
    }

    /// Runtime entry point address (`base + AddressOfEntryPoint`).
    #[must_use]
    pub fn entry_point_ptr(&self) -> usize {
        self.base().wrapping_add(self.entry_point_rva() as usize)
    }

    /// Signed relocation delta (`actual_base - preferred_image_base`).
    #[must_use]
    pub const fn reloc_delta(&self) -> i64 {
        self.reloc_delta
    }

    /// Number of non-padding base relocation fixups applied.
    #[must_use]
    pub const fn relocations_applied(&self) -> usize {
        self.relocations_applied
    }

    /// Number of IAT import slots resolved against [`ExportRegistry`].
    #[must_use]
    pub const fn resolved_imports(&self) -> usize {
        self.resolved_imports
    }

    /// Number of IAT import slots stubbed to `0` under `allow_stub_missing`.
    #[must_use]
    pub const fn stubbed_imports(&self) -> usize {
        self.stubbed_imports
    }

    /// Parsed PE32+ metadata for the mapped image.
    #[must_use]
    pub const fn pe(&self) -> &PeImage {
        &self.pe
    }

    /// Parsed `.pdata` `RUNTIME_FUNCTION` entries for this mapped image.
    #[must_use]
    pub fn runtime_functions(&self) -> &[RuntimeFunction] {
        &self.pe.runtime_functions
    }

    /// Number of `.pdata` `RUNTIME_FUNCTION` entries in this mapped image.
    #[must_use]
    pub fn runtime_function_count(&self) -> usize {
        self.pe.runtime_functions.len()
    }

    /// Extracted PE32+ static TLS template (`IMAGE_TLS_DIRECTORY64`), if present.
    #[must_use]
    pub const fn static_tls_template(&self) -> Option<&StaticTlsTemplate> {
        self.static_tls_template.as_ref()
    }

    /// Write the assigned static TLS index (`u32`, little-endian) into
    /// `IMAGE_TLS_DIRECTORY64::AddressOfIndex` in this mapped image.
    ///
    /// Temporarily transitions non-writable pages containing the 4-byte slot to
    /// [`MemoryProtection::ReadWrite`] and restores their original W^X protections
    /// afterward. Returns `Ok(())` as a no-op if the image has no static TLS template.
    pub fn write_static_tls_index(&self, index: u32) -> HleResult<()> {
        let Some(tpl) = &self.static_tls_template else {
            return Ok(());
        };
        let region_ref = self.region.as_ref().ok_or_else(|| {
            HleError::BoundsViolation("cannot write static TLS index on unmapped image".into())
        })?;
        let rva = tpl.address_of_index_rva;
        let image_size = self.image_size();
        if rva.checked_add(4).is_none_or(|end| end > image_size) {
            return Err(HleError::BoundsViolation(format!(
                "TLS AddressOfIndex RVA {rva:#x} exceeds SizeOfImage {image_size:#x}"
            )));
        }
        let start_page = rva / self.page_size;
        let end_page = (rva + 3) / self.page_size;
        let needs_protect = (start_page..=end_page).any(|p| {
            !matches!(
                self.page_protections.get(p).copied(),
                Some(MemoryProtection::ReadWrite | MemoryProtection::ExecuteReadWrite)
            )
        });
        if needs_protect {
            self.memory.protect(
                region_ref,
                start_page * self.page_size,
                (end_page - start_page + 1) * self.page_size,
                MemoryProtection::ReadWrite,
            )?;
        }

        // SAFETY: `rva + 4 <= image_size` and affected pages are writable.
        unsafe {
            std::ptr::write_unaligned((self.base() + rva) as *mut u32, index);
        }

        if needs_protect {
            for page_idx in start_page..=end_page {
                let orig_prot = self
                    .page_protections
                    .get(page_idx)
                    .copied()
                    .unwrap_or(MemoryProtection::ReadOnly);
                self.memory.protect(
                    region_ref,
                    page_idx * self.page_size,
                    self.page_size,
                    orig_prot,
                )?;
            }
        }
        self.has_assigned_static_tls_index
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Query the applied [`MemoryProtection`] on the first page of section `name`.
    #[must_use]
    pub fn section_protection(&self, name: &str) -> Option<MemoryProtection> {
        let sec = self.pe.sections.iter().find(|s| s.name == name)?;
        let page_idx = (sec.virtual_address as usize) / self.page_size;
        self.page_protections.get(page_idx).copied()
    }

    fn enter_entry_tls_guard(&self) -> HleResult<Option<crate::tls::GuestStaticTlsGuard>> {
        if let Some(ctx) = crate::kernel::KernelContext::current() {
            Ok(Some(ctx.modules().enter_guest_static_tls()?))
        } else if let Some(tpl) = &self.static_tls_template {
            let slot_idx = unsafe {
                std::ptr::read_unaligned((self.base() + tpl.address_of_index_rva) as *const u32)
            };
            let assigned = self
                .has_assigned_static_tls_index
                .load(std::sync::atomic::Ordering::Acquire);
            let min_idx = if assigned && crate::tls_bridge::slot0_bridge_available() {
                0
            } else {
                crate::tls::GUEST_STATIC_TLS_BASE_INDEX
            };
            if slot_idx < min_idx || (slot_idx as usize) >= crate::tls::MAX_STATIC_TLS_SLOTS {
                return Err(HleError::BoundsViolation(format!(
                    "unassigned or out-of-range static TLS index ({slot_idx}) without active KernelContext"
                )));
            }
            Ok(Some(crate::tls::GuestStaticTlsGuard::enter(&[(
                slot_idx,
                tpl.clone(),
            )])?))
        } else {
            Ok(None)
        }
    }

    /// Execute the mapped PE32+ entry point using the Win64 calling convention
    /// (`extern "win64" fn(u64) -> u64`).
    ///
    /// Automatically installs a [`GuestStaticTlsGuard`](crate::GuestStaticTlsGuard) for the
    /// active [`KernelContext`](crate::KernelContext)'s currently loaded static-TLS modules
    /// (snapshotted at entry; modules loaded later via `LoadLibrary` require a fresh nested
    /// `enter_guest_static_tls` guard). If called without an active `KernelContext` on an
    /// image with a static TLS template, `AddressOfIndex` must already hold a valid assigned
    /// guest slot index (`>= GUEST_STATIC_TLS_BASE_INDEX` and `< MAX_STATIC_TLS_SLOTS`).
    ///
    /// # Safety
    ///
    /// The caller must ensure:
    /// - `self.entry_point_rva() != 0` and points to valid AMD64 machine code
    ///   following the `extern "win64" fn(u64) -> u64` ABI.
    /// - Any HLE kernel context expected by imported functions is entered on
    ///   the calling thread (e.g. via `KernelContext::enter`).
    pub unsafe fn call_entry_u64(&self, arg: u64) -> HleResult<u64> {
        crate::error::require_x86_64_guest_execution()?;
        if self.entry_point_rva() == 0 {
            return Err(HleError::InvalidPe(
                "image has no entry point (RVA 0)".into(),
            ));
        }
        let ptr = self.entry_point_ptr();
        let _tls_guard = self.enter_entry_tls_guard()?;
        // SAFETY: caller guarantees `entry_point_ptr()` points to valid executable Win64 code.
        let entry: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64) -> u64) =
            unsafe { std::mem::transmute(ptr) };
        Ok(crate::kernel::run_guest_entry(|| {
            call_guest(|| unsafe { entry(arg) })
        }))
    }

    /// Execute the mapped PE32+ entry point with opt-in unhandled guest-fault recovery.
    ///
    /// Mirrors [`call_entry_u64`](Self::call_entry_u64), except it runs inside
    /// [`crate::kernel::run_guest_entry_catching_faults`] so unhandled continuable OS
    /// exceptions on guest RIPs recover cleanly back to the landing pad with host TLS
    /// restored.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`call_entry_u64`](Self::call_entry_u64).
    pub unsafe fn call_entry_u64_catching_faults(
        &self,
        arg: u64,
    ) -> HleResult<crate::kernel::GuestEntryOutcome> {
        crate::error::require_x86_64_guest_execution()?;
        if self.entry_point_rva() == 0 {
            return Err(HleError::InvalidPe(
                "image has no entry point (RVA 0)".into(),
            ));
        }
        let ptr = self.entry_point_ptr();
        let _tls_guard = self.enter_entry_tls_guard()?;
        // SAFETY: caller guarantees `entry_point_ptr()` points to valid executable Win64 code.
        let entry: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64) -> u64) =
            unsafe { std::mem::transmute(ptr) };
        Ok(crate::kernel::run_guest_entry_catching_faults(|| {
            call_guest(|| unsafe { entry(arg) })
        }))
    }

    /// Execute a mapped DLL's `DllMain(hinstDLL, fdwReason, lpvReserved)` entry point.
    ///
    /// Returns `Ok(true)` if `entry_point_rva() == 0` (no `DllMain`) or if `DllMain`
    /// returns non-zero (`TRUE`).
    ///
    /// # Safety
    ///
    /// If `self.entry_point_rva() != 0`, it must point to valid AMD64 machine code
    /// implementing `extern "win64" fn(usize, u32, usize) -> i32`.
    pub unsafe fn call_dll_main(&self, reason: u32, reserved: usize) -> HleResult<bool> {
        if self.entry_point_rva() == 0 {
            return Ok(true);
        }
        crate::error::require_x86_64_guest_execution()?;
        let ptr = self.entry_point_ptr();
        // SAFETY: caller guarantees `entry_point_ptr()` points to valid executable Win64 DllMain code.
        let dll_main: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, u32, usize) -> i32) =
            unsafe { std::mem::transmute(ptr) };
        let base = self.base();
        let rc = crate::kernel::run_guest_entry(|| {
            u64::from(call_guest(|| unsafe { dll_main(base, reason, reserved) }) != 0)
        });
        Ok(rc != 0)
    }

    /// Collect validated static PE TLS callback addresses from `IMAGE_TLS_DIRECTORY64`.
    pub fn tls_callbacks(&self) -> HleResult<Vec<usize>> {
        // SAFETY: `self.region` is committed for `self.image_size()` while `LoadedImage` is alive.
        unsafe { tls::collect_tls_callbacks(&self.pe, self.base()) }
    }

    /// Invoke all static PE TLS callbacks with `reason` (`DLL_PROCESS_ATTACH`, etc.).
    ///
    /// # Safety
    ///
    /// All TLS callback entries in the image must point to valid Win64 machine code
    /// implementing `extern "win64" fn(usize, u32, usize)`.
    pub unsafe fn run_tls_callbacks(&self, reason: u32) -> HleResult<usize> {
        // SAFETY: caller guarantees TLS callbacks are valid executable Win64 functions.
        unsafe { tls::run_tls_callbacks(&self.pe, self.base(), reason) }
    }

    /// Resolve and patch PE32+ delay-load IAT (`DataDirectory[13]`) slots in this mapped
    /// image against `exports`.
    ///
    /// Temporarily transitions non-writable pages containing delay IAT slots to
    /// [`MemoryProtection::ReadWrite`] and restores their original W^X protections afterward.
    pub fn patch_delay_imports(
        &self,
        exports: &ExportRegistry,
        allow_stub_missing: bool,
    ) -> HleResult<usize> {
        if self.pe.delay_imports.is_empty() {
            return Ok(0);
        }
        if !allow_stub_missing {
            let unresolved = exports.find_unresolved(&self.pe.delay_imports);
            if let Some((module, symbol)) = unresolved.into_iter().next() {
                return Err(HleError::UnresolvedImport { module, symbol });
            }
        }
        let region_ref = self.region.as_ref().ok_or_else(|| {
            HleError::BoundsViolation("cannot patch delay imports on unmapped image".into())
        })?;
        let base = self.base();
        let image_size = self.image_size();
        let mut resolved = 0usize;

        for module in &self.pe.delay_imports {
            for entry in &module.entries {
                let iat_rva = entry.iat_rva as usize;
                if iat_rva.checked_add(8).is_none_or(|end| end > image_size) {
                    return Err(HleError::BoundsViolation(format!(
                        "delay IAT RVA {iat_rva:#x} exceeds SizeOfImage {image_size:#x}"
                    )));
                }
                let value = match exports.resolve(&module.name, &entry.symbol) {
                    Some(addr) => {
                        resolved += 1;
                        addr as u64
                    }
                    None => 0u64,
                };

                let start_page = iat_rva / self.page_size;
                let end_page = (iat_rva + 7) / self.page_size;
                let needs_protect = (start_page..=end_page).any(|p| {
                    !matches!(
                        self.page_protections.get(p).copied(),
                        Some(MemoryProtection::ReadWrite | MemoryProtection::ExecuteReadWrite)
                    )
                });

                if needs_protect {
                    self.memory.protect(
                        region_ref,
                        start_page * self.page_size,
                        (end_page - start_page + 1) * self.page_size,
                        MemoryProtection::ReadWrite,
                    )?;
                }

                // SAFETY: `iat_rva + 8 <= image_size` and affected pages are writable.
                unsafe {
                    std::ptr::write_unaligned((base + iat_rva) as *mut u64, value);
                }

                if needs_protect {
                    for page_idx in start_page..=end_page {
                        let orig_prot = self
                            .page_protections
                            .get(page_idx)
                            .copied()
                            .unwrap_or(MemoryProtection::ReadOnly);
                        self.memory.protect(
                            region_ref,
                            page_idx * self.page_size,
                            self.page_size,
                            orig_prot,
                        )?;
                    }
                }
            }
        }

        Ok(resolved)
    }
}

impl Drop for LoadedImage {
    fn drop(&mut self) {
        if let Some(region) = self.region.take() {
            let _ = self.memory.free(region);
        }
    }
}

/// Loader mapping PE32+ executables from [`TitleVfs`] or raw bytes into [`HostMemory`].
#[derive(Debug, Default, Clone, Copy)]
pub struct PeLoader;

impl PeLoader {
    /// Read a PE32+ image straight through `vfs` (`open` + `read_at`) and map it
    /// into `memory` with relocations, IAT binding, and W^X page protections.
    pub fn load_from_vfs(
        vfs: &dyn TitleVfs,
        path: &str,
        memory: Arc<dyn HostMemory>,
        exports: &ExportRegistry,
        options: LoadOptions,
    ) -> HleResult<LoadedImage> {
        let handle = vfs.open(path)?;
        let file_len = usize::try_from(handle.size()).map_err(|_| {
            HleError::BoundsViolation("VFS PE image exceeds addressable size".into())
        })?;
        let mut bytes = vec![0u8; file_len];
        let mut offset = 0usize;
        while offset < file_len {
            let n = vfs.read_at(&handle, offset as u64, &mut bytes[offset..])?;
            if n == 0 {
                return Err(HleError::BoundsViolation(format!(
                    "unexpected EOF reading '{path}' at offset {offset}/{file_len}"
                )));
            }
            offset += n;
        }
        Self::load_bytes(&bytes, memory, exports, options)
    }

    /// Parse and map raw PE32+ bytes into `memory`.
    pub fn load_bytes(
        bytes: &[u8],
        memory: Arc<dyn HostMemory>,
        exports: &ExportRegistry,
        options: LoadOptions,
    ) -> HleResult<LoadedImage> {
        let pe = PeImage::parse(bytes)?;

        let unresolved = exports.find_unresolved(&pe.imports);
        if !unresolved.is_empty() && !options.allow_stub_missing {
            let (module, symbol) = unresolved.into_iter().next().unwrap();
            return Err(HleError::UnresolvedImport { module, symbol });
        }
        if options.resolve_delay_imports && !options.allow_stub_missing {
            let unresolved_delay = exports.find_unresolved(&pe.delay_imports);
            if !unresolved_delay.is_empty() {
                let (module, symbol) = unresolved_delay.into_iter().next().unwrap();
                return Err(HleError::UnresolvedImport { module, symbol });
            }
        }

        let page_size = memory.page_size();
        let image_size = pe.optional.size_of_image as usize;
        let commit_size = align_up(image_size, page_size)?;
        let reserve_size = align_up(commit_size, ALLOCATION_GRANULARITY)?;

        let region = reserve_image_region(&*memory, &pe, reserve_size, options.force_rebase)?;

        // Wrap in `LoadedImage` immediately so any subsequent error frees `region` on drop.
        let mut loaded = LoadedImage {
            memory: Arc::clone(&memory),
            region: Some(region),
            pe,
            reloc_delta: 0,
            relocations_applied: 0,
            resolved_imports: 0,
            stubbed_imports: 0,
            page_protections: Vec::new(),
            page_size,
            static_tls_template: None,
            has_assigned_static_tls_index: std::sync::atomic::AtomicBool::new(false),
        };

        let base = loaded.base();
        let region_ref = loaded.region.as_ref().expect("region present");

        // Commit entire image RW while populating headers, sections, relocs, and IAT.
        memory.commit(region_ref, 0, commit_size, MemoryProtection::ReadWrite)?;

        // 1. Copy headers.
        let hdr_len = loaded.pe.optional.size_of_headers as usize;
        // SAFETY: `region_ref` is committed RW for `commit_size >= image_size >= hdr_len`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, hdr_len);
        }

        // 2. Copy initialized section bytes and explicitly zero any BSS tail.
        for sec in &loaded.pe.sections {
            let dst_off = sec.virtual_address as usize;
            let vspan = sec.virtual_span() as usize;
            let copy_len = (sec.size_of_raw_data as usize).min(vspan);
            if copy_len > 0 {
                let src_off = sec.pointer_to_raw_data as usize;
                // SAFETY: `PeImage::parse` validated `src_off..src_off+copy_len` and `dst_off..dst_off+vspan`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr().add(src_off),
                        (base + dst_off) as *mut u8,
                        copy_len,
                    );
                }
            }
            if vspan > copy_len {
                // SAFETY: `dst_off + copy_len .. dst_off + vspan` lies inside committed `region_ref`.
                unsafe {
                    std::ptr::write_bytes(
                        (base + dst_off + copy_len) as *mut u8,
                        0,
                        vspan - copy_len,
                    );
                }
            }
        }

        // 3. Apply base relocations if actual base != preferred ImageBase.
        let delta_i128 = (base as u64 as i128) - (loaded.pe.optional.image_base as i128);
        let reloc_delta = i64::try_from(delta_i128).map_err(|_| {
            HleError::RelocationOutOfBounds("relocation delta exceeds signed 64-bit range".into())
        })?;
        loaded.reloc_delta = reloc_delta;

        if reloc_delta != 0 {
            if !loaded.pe.has_reloc_directory() {
                return Err(HleError::RelocationOutOfBounds(
                    "image mapped away from ImageBase but lacks a base relocation directory".into(),
                ));
            }
            let mut applied = 0usize;
            for reloc in &loaded.pe.relocations {
                let target_addr = base + reloc.rva as usize;
                match reloc.kind {
                    RelocKind::Absolute => {}
                    RelocKind::HighLow => {
                        let delta32 = i32::try_from(reloc_delta).map_err(|_| {
                            HleError::RelocationOutOfBounds(format!(
                                "32-bit HIGHLOW relocation at RVA {:#x} overflows delta {reloc_delta:#x}",
                                reloc.rva
                            ))
                        })?;
                        // SAFETY: `PeImage::parse` validated `reloc.rva + 4 <= SizeOfImage`.
                        unsafe {
                            let cur = std::ptr::read_unaligned(target_addr as *const u32);
                            let patched = cur.wrapping_add_signed(delta32);
                            std::ptr::write_unaligned(target_addr as *mut u32, patched);
                        }
                        applied += 1;
                    }
                    RelocKind::Dir64 => {
                        // SAFETY: `PeImage::parse` validated `reloc.rva + 8 <= SizeOfImage`.
                        unsafe {
                            let cur = std::ptr::read_unaligned(target_addr as *const u64);
                            let patched = cur.wrapping_add_signed(reloc_delta);
                            std::ptr::write_unaligned(target_addr as *mut u64, patched);
                        }
                        applied += 1;
                    }
                    RelocKind::Unsupported(kind) => {
                        return Err(HleError::RelocationOutOfBounds(format!(
                            "unsupported base relocation type {kind} at RVA {:#x}",
                            reloc.rva
                        )));
                    }
                }
            }
            loaded.relocations_applied = applied;
        }

        // 4. Patch IAT entries from ExportRegistry.
        let mut resolved = 0usize;
        let mut stubbed = 0usize;
        for module in &loaded.pe.imports {
            for entry in &module.entries {
                let slot_addr = base + entry.iat_rva as usize;
                let value = match exports.resolve(&module.name, &entry.symbol) {
                    Some(addr) => {
                        resolved += 1;
                        addr as u64
                    }
                    None => {
                        stubbed += 1;
                        0u64
                    }
                };
                // SAFETY: `PeImage::parse` validated `entry.iat_rva + 8 <= SizeOfImage`.
                unsafe {
                    std::ptr::write_unaligned(slot_addr as *mut u64, value);
                }
            }
        }
        loaded.resolved_imports = resolved;
        loaded.stubbed_imports = stubbed;

        if options.resolve_delay_imports {
            for module in &loaded.pe.delay_imports {
                for entry in &module.entries {
                    let slot_addr = base + entry.iat_rva as usize;
                    let value = exports
                        .resolve(&module.name, &entry.symbol)
                        .map_or(0u64, |addr| addr as u64);
                    // SAFETY: `PeImage::parse` validated `entry.iat_rva + 8 <= SizeOfImage`.
                    unsafe {
                        std::ptr::write_unaligned(slot_addr as *mut u64, value);
                    }
                }
            }
        }

        // 4.5. Extract and validate static TLS template while memory is still RW and relocated.
        // SAFETY: `region_ref` is committed for `commit_size >= image_size` at `base`.
        loaded.static_tls_template = unsafe { tls::extract_static_tls_template(&loaded.pe, base)? };

        // 5. Apply per-page W^X protections across headers and sections.
        let page_prots = compute_page_protections(&loaded.pe, commit_size, page_size);
        let mut run_start = 0usize;
        while run_start < page_prots.len() {
            let prot = page_prots[run_start];
            let mut run_end = run_start + 1;
            while run_end < page_prots.len() && page_prots[run_end] == prot {
                run_end += 1;
            }
            memory.protect(
                region_ref,
                run_start * page_size,
                (run_end - run_start) * page_size,
                prot,
            )?;
            run_start = run_end;
        }
        loaded.page_protections = page_prots;

        Ok(loaded)
    }
}

fn reserve_image_region(
    memory: &dyn HostMemory,
    pe: &PeImage,
    reserve_size: usize,
    force_rebase: bool,
) -> HleResult<VirtualRegion> {
    if !force_rebase {
        let hint = usize::try_from(pe.optional.image_base).ok();
        return Ok(memory.reserve_at(hint, reserve_size, ALLOCATION_GRANULARITY)?);
    }

    let first = memory.reserve(reserve_size, ALLOCATION_GRANULARITY)?;
    if first.base() as u64 != pe.optional.image_base {
        return Ok(first);
    }
    // In the rare event the OS picked `ImageBase`, hold `first` while reserving a distinct block.
    let second = memory.reserve(reserve_size, ALLOCATION_GRANULARITY);
    let _ = memory.free(first);
    Ok(second?)
}

fn compute_page_protections(
    pe: &PeImage,
    commit_size: usize,
    page_size: usize,
) -> Vec<MemoryProtection> {
    let page_count = commit_size / page_size;
    // Track `(read, write, exec)` per page; header pages default to ReadOnly.
    let mut flags = vec![(false, false, false); page_count];
    let header_pages = (pe.optional.size_of_headers as usize)
        .div_ceil(page_size)
        .min(page_count);
    for slot in &mut flags[..header_pages] {
        slot.0 = true;
    }

    for sec in &pe.sections {
        let span = sec.virtual_span() as usize;
        if span == 0 {
            continue;
        }
        let start_page = (sec.virtual_address as usize) / page_size;
        let end_page = (sec.virtual_address as usize)
            .saturating_add(span)
            .div_ceil(page_size)
            .min(page_count);
        let r = (sec.characteristics & IMAGE_SCN_MEM_READ) != 0;
        let w = (sec.characteristics & IMAGE_SCN_MEM_WRITE) != 0;
        let x = (sec.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
        for slot in &mut flags[start_page..end_page] {
            slot.0 |= r;
            slot.1 |= w;
            slot.2 |= x;
        }
    }

    flags
        .into_iter()
        .map(|(r, w, x)| match (r, w, x) {
            (_, true, true) => MemoryProtection::ExecuteReadWrite,
            (true, false, true) => MemoryProtection::ExecuteRead,
            (false, false, true) => MemoryProtection::Execute,
            (_, true, false) => MemoryProtection::ReadWrite,
            (true, false, false) => MemoryProtection::ReadOnly,
            (false, false, false) => MemoryProtection::NoAccess,
        })
        .collect()
}

fn align_up(value: usize, align: usize) -> HleResult<usize> {
    if align == 0 || !align.is_power_of_two() {
        return Err(HleError::InvalidArgument(format!(
            "alignment must be a power of two (got {align})"
        )));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| HleError::BoundsViolation("size alignment overflow".into()))
}
