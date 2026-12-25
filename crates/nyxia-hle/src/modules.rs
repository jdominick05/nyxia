//! Clean-room multi-module PE32+ loader, recursive DLL dependency resolver,
//! export forwarder resolver, and `DllMain` / static TLS lifecycle manager.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_os::HostMemory;
use nyxia_vfs::{TitleVfs, VfsError, normalize_path};

use crate::error::{HleError, HleResult};
use crate::exports::{ExportKey, ExportRegistry, normalize_module_name};
use crate::kernel::translate_guest_path;
use crate::loader::{LoadOptions, LoadedImage, PeLoader};
use crate::pe::{ExportSymbol, ImportModule, ImportSymbol, PeImage};
use crate::seh::{self, SehRegistrationGuard};
use crate::tls::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, DLL_THREAD_ATTACH, DLL_THREAD_DETACH,
    GUEST_STATIC_TLS_BASE_INDEX, GuestStaticTlsGuard, StaticTlsTemplate, count_tls_callbacks_in_pe,
    host_tls_slot_count,
};

const MAX_FORWARDER_DEPTH: usize = 16;
const HOST_MODULE_BASE: usize = 0x7FFE_0000_0000;
const HOST_MODULE_STRIDE: usize = 0x0001_0000;

#[derive(Debug)]
struct LoadedModuleRecord {
    canonical_name: String,
    // Drop `seh_guard` before `image` so `RtlDeleteFunctionTable` runs before `VirtualFree`.
    _seh_guard: Option<SehRegistrationGuard>,
    image: Arc<LoadedImage>,
    dependencies: Vec<String>,
    vfs_dir: Option<String>,
    ref_count: usize,
    is_dll: bool,
    runtime_function_count: usize,
    attached: bool,
    run_tls_on_detach: bool,
    run_dll_main_on_detach: bool,
    attaching: bool,
    detaching: bool,
    static_tls_index: Option<u32>,
}

/// Runtime metadata snapshot for a loaded guest module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleMetadata {
    /// Canonical normalized module name.
    pub canonical_name: String,
    /// Mapped base address (`HMODULE`).
    pub base: usize,
    /// Declared `SizeOfImage` in bytes.
    pub image_size: usize,
    /// Whether COFF flags mark this module as a DLL.
    pub is_dll: bool,
    /// Direct guest DLL dependencies (canonical names).
    pub dependencies: Vec<String>,
    /// Current reference count.
    pub ref_count: usize,
    /// Number of `.pdata` `RUNTIME_FUNCTION` entries registered for this module.
    pub runtime_function_count: usize,
    /// Whether `DLL_PROCESS_ATTACH` has completed.
    pub attached: bool,
}

#[derive(Debug)]
struct ModuleManagerState {
    base_exports: ExportRegistry,
    combined_exports: ExportRegistry,
    host_handles: HashMap<String, usize>,
    next_host_handle: usize,
    modules: HashMap<String, LoadedModuleRecord>,
    load_order: Vec<String>,
    primary_module: Option<String>,
    search_dirs: Vec<String>,
    default_options: LoadOptions,
    next_static_tls_index: u32,
}

/// Thread-safe multi-module PE32+ loader and runtime module registry.
///
/// Manages recursive guest DLL dependency loading out of [`TitleVfs`],
/// export/forwarder resolution, `DllMain` and static TLS callback dispatch,
/// and dynamic `LoadLibrary` / `GetModuleHandle` / `GetProcAddress` / `FreeLibrary`.
static NEXT_MODULE_MANAGER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct ModuleManager {
    id: u64,
    static_tls_epoch: AtomicU64,
    load_lock: Mutex<()>,
    state: Mutex<ModuleManagerState>,
}

impl ModuleManager {
    /// Create a new [`ModuleManager`] seeded with host HLE `base_exports`.
    #[must_use]
    pub fn new(mut base_exports: ExportRegistry, default_options: LoadOptions) -> Self {
        crate::tls_bridge::wrap_host_thunks(base_exports.addresses_mut());
        let base_static_tls_index = if crate::tls_bridge::slot0_bridge_available() {
            1
        } else {
            let host_slots = host_tls_slot_count();
            u32::try_from(host_slots.saturating_add(8))
                .unwrap_or(u32::MAX)
                .max(GUEST_STATIC_TLS_BASE_INDEX)
        };
        Self {
            id: NEXT_MODULE_MANAGER_ID.fetch_add(1, Ordering::Relaxed),
            static_tls_epoch: AtomicU64::new(0),
            load_lock: Mutex::new(()),
            state: Mutex::new(ModuleManagerState {
                combined_exports: base_exports.clone(),
                base_exports,
                host_handles: HashMap::new(),
                next_host_handle: HOST_MODULE_BASE,
                modules: HashMap::new(),
                load_order: Vec::new(),
                primary_module: None,
                search_dirs: Vec::new(),
                default_options,
                next_static_tls_index: base_static_tls_index,
            }),
        }
    }

    /// Register an additional host HLE export into both base and combined export tables.
    pub fn register_export(&self, module: &str, symbol: &str, addr: usize) {
        let wrapped = crate::tls_bridge::wrap_host_thunk(addr);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.base_exports.register_fn(module, symbol, wrapped);
        guard.combined_exports.register_fn(module, symbol, wrapped);
    }

    /// Add a normalized VFS directory to the DLL search order.
    pub fn add_search_dir(&self, dir: &str) -> HleResult<()> {
        let norm = normalize_path(dir)?;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !norm.is_empty() && !guard.search_dirs.contains(&norm) {
            guard.search_dirs.push(norm);
        }
        Ok(())
    }

    /// Return the base address (`HMODULE`) of the primary executable, if loaded.
    #[must_use]
    pub fn primary_module_base(&self) -> Option<usize> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .primary_module
            .as_ref()
            .and_then(|name| guard.modules.get(name))
            .map(|rec| rec.image.base())
    }

    /// Look up a loaded guest module's [`LoadedImage`] by module name (case-insensitive, `.dll` optional).
    #[must_use]
    pub fn get_image(&self, module_name: &str) -> Option<Arc<LoadedImage>> {
        let key = normalize_module_name(file_name_part(module_name));
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.modules.get(&key).map(|rec| Arc::clone(&rec.image))
    }

    fn get_or_alloc_host_handle(state: &mut ModuleManagerState, raw_name: &str) -> Option<usize> {
        let canonical = state
            .base_exports
            .resolve_host_module(file_name_part(raw_name))?;
        if let Some(&handle) = state.host_handles.get(&canonical) {
            return Some(handle);
        }
        let handle = state.next_host_handle;
        state.next_host_handle = state.next_host_handle.wrapping_add(HOST_MODULE_STRIDE);
        state.host_handles.insert(canonical, handle);
        Some(handle)
    }

    /// Look up a loaded guest or host HLE module's handle (`HMODULE`) by name.
    #[must_use]
    pub fn get_module_handle(&self, module_name: Option<&str>) -> Option<usize> {
        let Some(name) = module_name else {
            return self.primary_module_base();
        };
        let key = normalize_module_name(file_name_part(name));
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = guard.modules.get(&key) {
            return Some(rec.image.base());
        }
        Self::get_or_alloc_host_handle(&mut guard, name)
    }

    /// Number of currently loaded guest modules (EXEs + DLLs).
    #[must_use]
    pub fn loaded_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .modules
            .len()
    }

    /// Return guest module canonical names in topological load order.
    #[must_use]
    pub fn load_order(&self) -> Vec<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .load_order
            .clone()
    }

    /// Return runtime metadata (including `.pdata` function count) for a loaded module.
    #[must_use]
    pub fn module_metadata(&self, module_name: &str) -> Option<ModuleMetadata> {
        let key = normalize_module_name(file_name_part(module_name));
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.modules.get(&key).map(|rec| ModuleMetadata {
            canonical_name: rec.canonical_name.clone(),
            base: rec.image.base(),
            image_size: rec.image.image_size(),
            is_dll: rec.is_dll,
            dependencies: rec.dependencies.clone(),
            ref_count: rec.ref_count,
            runtime_function_count: rec.runtime_function_count,
            attached: rec.attached,
        })
    }

    /// Total number of `.pdata` `RUNTIME_FUNCTION` entries across all loaded guest modules.
    #[must_use]
    pub fn total_runtime_functions(&self) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .modules
            .values()
            .map(|rec| rec.runtime_function_count)
            .sum()
    }

    /// Snapshot the combined host + guest [`ExportRegistry`].
    #[must_use]
    pub fn combined_exports(&self) -> ExportRegistry {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .combined_exports
            .clone()
    }

    /// Return the assigned guest static TLS slot index for a loaded module, if it has
    /// an `IMAGE_TLS_DIRECTORY64` template.
    #[must_use]
    pub fn static_tls_index(&self, module_name: &str) -> Option<u32> {
        let key = normalize_module_name(file_name_part(module_name));
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.modules.get(&key).and_then(|rec| rec.static_tls_index)
    }

    /// Install per-thread guest static TLS blocks into `gs:[0x58]` for all currently
    /// loaded guest modules that declare an `IMAGE_TLS_DIRECTORY64` template.
    ///
    /// Preserves all host TLS slots and restores the previous `gs:[0x58]` pointer on [`Drop`].
    /// Runtime `LoadLibrary` calls on a thread with an active guard refresh the active
    /// table in place via [`GuestStaticTlsGuard::refresh_active`] while preserving existing
    /// guest TLS blocks.
    pub fn enter_guest_static_tls(&self) -> HleResult<GuestStaticTlsGuard> {
        let templates = self.collect_static_tls_templates();
        GuestStaticTlsGuard::enter_upgradeable(&templates)
    }

    /// Synchronize the calling thread's active [`GuestStaticTlsGuard`] (if any) with
    /// any static-TLS modules loaded on other threads since the guard was entered.
    pub fn sync_active_guest_static_tls(&self) {
        thread_local! {
            static THREAD_SYNCED: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
        }
        let current = self.static_tls_epoch.load(Ordering::Acquire);
        if current == 0 || THREAD_SYNCED.with(std::cell::Cell::get) == (self.id, current) {
            return;
        }
        let templates = self.collect_static_tls_templates();
        let _ = GuestStaticTlsGuard::refresh_active(&templates);
        THREAD_SYNCED.with(|c| c.set((self.id, current)));
    }

    fn collect_static_tls_templates(&self) -> Vec<(u32, StaticTlsTemplate)> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .modules
            .values()
            .filter_map(|rec| {
                let idx = rec.static_tls_index?;
                let tpl = rec.image.static_tls_template()?.clone();
                Some((idx, tpl))
            })
            .collect()
    }

    /// Resolve a pair of `u64` values from a non-forwarded exported data table
    /// (such as the public `__XMemAllocationHooks__` pair) in a loaded guest module.
    ///
    /// The primary executable is checked first, then loaded guest modules in deterministic
    /// `load_order` (skipping the primary duplicate). Returns `None` when no module exports
    /// the symbol, when the first matching export is forwarded or at RVA zero, when the
    /// 16-byte table does not fit inside `SizeOfImage`, or on address overflow. The table
    /// is read with unaligned loads while the module record pins its mapped image under
    /// the state lock; no guest code runs while the lock is held.
    #[must_use]
    pub fn guest_export_table_pair(&self, symbol: &str) -> Option<(u64, u64)> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut candidate_names: Vec<&str> = Vec::with_capacity(guard.load_order.len() + 1);
        if let Some(primary) = guard.primary_module.as_deref() {
            candidate_names.push(primary);
        }
        for name in &guard.load_order {
            if guard.primary_module.as_deref() != Some(name.as_str()) {
                candidate_names.push(name.as_str());
            }
        }
        for module_name in candidate_names {
            let Some(rec) = guard.modules.get(module_name) else {
                continue;
            };
            let Some(dir) = rec.image.pe().exports.as_ref() else {
                continue;
            };
            let Some(sym) = dir
                .symbols
                .iter()
                .find(|s| s.name.as_deref() == Some(symbol))
            else {
                continue;
            };
            if sym.forwarder.is_some() || sym.rva == 0 {
                return None;
            }
            let rva = sym.rva as usize;
            let end = rva.checked_add(16)?;
            if end > rec.image.image_size() {
                return None;
            }
            let table = rec.image.base().checked_add(rva)?;
            // SAFETY: `rva + 16 <= image_size` and the module record keeps the mapped image
            // alive for the duration of `guard`; the table is read with unaligned loads per
            // the PE data layout.
            let first = unsafe { std::ptr::read_unaligned((table as *const u8).cast::<u64>()) };
            let second =
                unsafe { std::ptr::read_unaligned((table as *const u8).add(8).cast::<u64>()) };
            return Some((first, second));
        }
        None
    }

    /// Return the canonical module name for a loaded guest `HMODULE` or synthetic host HLE handle.
    #[must_use]
    pub fn module_name_for_handle(&self, h_module: usize) -> Option<String> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = guard.modules.values().find(|r| r.image.base() == h_module) {
            return Some(rec.canonical_name.clone());
        }
        guard
            .host_handles
            .iter()
            .find(|&(_, &h)| h == h_module)
            .map(|(name, _)| name.clone())
    }

    /// Resolve an exported symbol from the loaded guest or host HLE module at `hmodule`.
    #[must_use]
    pub fn get_proc_address(&self, hmodule: usize, symbol: &ImportSymbol) -> Option<usize> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = guard.modules.values().find(|r| r.image.base() == hmodule) {
            return guard.combined_exports.resolve(&rec.canonical_name, symbol);
        }
        if let Some((host_name, _)) = guard.host_handles.iter().find(|&(_, &h)| h == hmodule) {
            return guard.combined_exports.resolve(host_name, symbol);
        }
        None
    }

    /// Load a library by name/path for `LoadLibraryA`/`W`, returning either a synthetic
    /// host HLE `HMODULE` or the mapped guest [`LoadedImage::base`].
    ///
    /// # Safety
    ///
    /// Loaded guest `DllMain` and TLS callback code must be valid `extern "win64"` machine code
    /// for the active [`KernelContext`](crate::KernelContext) on the calling thread.
    pub unsafe fn load_library_handle(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        guest_path_or_name: &str,
        options: Option<LoadOptions>,
    ) -> HleResult<usize> {
        if !guest_path_or_name.contains(['/', '\\', ':']) {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let key = normalize_module_name(file_name_part(guest_path_or_name));
            if !guard.modules.contains_key(&key)
                && let Some(host_hmodule) =
                    Self::get_or_alloc_host_handle(&mut guard, guest_path_or_name)
            {
                return Ok(host_hmodule);
            }
        }
        // SAFETY: caller guarantees mapped guest init code is valid Win64 code.
        match unsafe { self.load_module(vfs, memory, guest_path_or_name, options) } {
            Ok(img) => Ok(img.base()),
            Err(err @ HleError::Vfs(nyxia_vfs::VfsError::NotFound(_))) => {
                let file_name = file_name_part(guest_path_or_name);
                let key = normalize_module_name(file_name);
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(rec) = guard.modules.get_mut(&key)
                    && !rec.detaching
                {
                    rec.ref_count = rec.ref_count.saturating_add(1);
                    return Ok(rec.image.base());
                }
                if let Some(host_hmodule) = Self::get_or_alloc_host_handle(&mut guard, file_name) {
                    return Ok(host_hmodule);
                }
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Load a PE32+ executable or DLL from `vfs` (and recursively all dependent guest DLLs),
    /// register guest exports/forwarders, and run `DllMain` / static TLS `DLL_PROCESS_ATTACH`
    /// in topological dependency order.
    ///
    /// # Safety
    ///
    /// Loaded guest `DllMain` and TLS callback code must be valid `extern "win64"` machine code
    /// for the active [`KernelContext`](crate::KernelContext) on the calling thread.
    pub unsafe fn load_module(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        guest_path_or_name: &str,
        options: Option<LoadOptions>,
    ) -> HleResult<Arc<LoadedImage>> {
        // SAFETY: caller guarantees mapped guest init code is valid Win64 code.
        unsafe { self.load_module_with_flags(vfs, memory, guest_path_or_name, options, true, true) }
    }

    /// Boot an executable and its eager guest DLL dependencies from `vfs` into a
    /// managed [`LiveBootSession`] with RAII `.pdata` registration and clean teardown.
    ///
    /// # Safety
    ///
    /// If `options.invoke_tls_callbacks` or `options.invoke_dll_main` is `true`,
    /// loaded guest `DllMain` and TLS callback code must be valid `extern "win64"`
    /// machine code for the active [`KernelContext`](crate::KernelContext) on the calling thread.
    pub unsafe fn boot_from_vfs(
        self: &Arc<Self>,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        entry_path: &str,
        options: BootOptions,
    ) -> HleResult<LiveBootSession> {
        let mut load_opts = options.load_options;
        load_opts.resolve_delay_imports =
            options.resolve_delay_imports || options.load_options.resolve_delay_imports;

        // SAFETY: caller guarantees mapped guest init code is valid Win64 code when enabled.
        let entry_image = unsafe {
            self.load_module_with_flags(
                vfs,
                memory,
                entry_path,
                Some(load_opts),
                options.invoke_tls_callbacks,
                options.invoke_dll_main,
            )?
        };
        let loaded_module_names = self.load_order();
        Ok(LiveBootSession {
            module_manager: Arc::clone(self),
            entry_image,
            loaded_module_names,
            shutdown_done: false,
        })
    }

    /// Resolve PE32+ delay-load imports (`DataDirectory[13]`) for an already-loaded guest
    /// module, recursively loading any missing VFS sibling DLLs and patching the delay IAT.
    ///
    /// # Safety
    ///
    /// Any newly loaded delay-load sibling DLLs must have valid Win64 `DllMain` and
    /// static TLS callback code for the active [`KernelContext`](crate::KernelContext).
    pub unsafe fn resolve_delay_imports_for_module(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        module_name_or_path: &str,
        options: Option<LoadOptions>,
    ) -> HleResult<usize> {
        // SAFETY: caller guarantees mapped guest init code is valid Win64 code.
        unsafe {
            self.resolve_delay_imports_for_module_with_flags(
                vfs,
                memory,
                module_name_or_path,
                options,
                true,
                true,
            )
        }
    }

    unsafe fn resolve_delay_imports_for_module_with_flags(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        module_name_or_path: &str,
        options: Option<LoadOptions>,
        invoke_tls: bool,
        invoke_dll_main: bool,
    ) -> HleResult<usize> {
        let mut newly_loaded = Vec::new();
        let mut incremented_existing = Vec::new();
        let mut delay_visited = HashSet::new();
        // SAFETY: caller guarantees mapped guest init code is valid Win64 code when enabled.
        match unsafe {
            self.resolve_delay_imports_transactional(
                vfs,
                memory,
                module_name_or_path,
                options,
                invoke_tls,
                invoke_dll_main,
                &mut delay_visited,
                &mut newly_loaded,
                &mut incremented_existing,
            )
        } {
            Ok(count) => Ok(count),
            Err(err) => {
                // SAFETY: caller guarantees mapped teardown callbacks are valid Win64 code.
                unsafe { self.rollback_batch(&newly_loaded, &incremented_existing) };
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn resolve_delay_imports_transactional(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        module_name_or_path: &str,
        options: Option<LoadOptions>,
        invoke_tls: bool,
        invoke_dll_main: bool,
        delay_visited: &mut HashSet<String>,
        newly_loaded: &mut Vec<(String, Arc<LoadedImage>, bool)>,
        incremented_existing: &mut Vec<String>,
    ) -> HleResult<usize> {
        let canonical = normalize_module_name(file_name_part(module_name_or_path));
        if !delay_visited.insert(canonical.clone()) {
            return Ok(0);
        }
        let (image, vfs_dir, default_opts) = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let rec = guard.modules.get(&canonical).ok_or_else(|| {
                HleError::InvalidArgument(format!(
                    "module '{module_name_or_path}' is not currently loaded"
                ))
            })?;
            (
                Arc::clone(&rec.image),
                rec.vfs_dir.clone(),
                guard.default_options,
            )
        };
        let opts = options.unwrap_or(default_opts);
        if image.pe().delay_imports.is_empty() {
            return Ok(0);
        }

        for dimp in &image.pe().delay_imports {
            let needs_load = {
                let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                dimp.entries.iter().any(|e| {
                    guard
                        .combined_exports
                        .resolve(&dimp.name, &e.symbol)
                        .is_none()
                })
            };
            if needs_load {
                let nested_opts = LoadOptions {
                    resolve_delay_imports: true,
                    ..opts
                };
                let saved_newly_len = newly_loaded.len();
                let saved_inc_len = incremented_existing.len();
                // SAFETY: caller guarantees mapped guest init code is valid Win64 code when enabled.
                match unsafe {
                    self.load_module_transactional(
                        vfs,
                        memory,
                        &dimp.name,
                        vfs_dir.as_deref(),
                        Some(nested_opts),
                        invoke_tls,
                        invoke_dll_main,
                        delay_visited,
                        newly_loaded,
                        incremented_existing,
                    )
                } {
                    Ok(_) => {}
                    Err(HleError::Vfs(VfsError::NotFound(_))) if opts.allow_stub_missing => {
                        // SAFETY: caller guarantees mapped teardown callbacks are valid Win64 code.
                        unsafe {
                            self.rollback_batch(
                                &newly_loaded[saved_newly_len..],
                                &incremented_existing[saved_inc_len..],
                            );
                        }
                        newly_loaded.truncate(saved_newly_len);
                        incremented_existing.truncate(saved_inc_len);
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        let exports_snapshot = self.combined_exports();
        image.patch_delay_imports(&exports_snapshot, opts.allow_stub_missing)
    }

    unsafe fn load_module_with_flags(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        guest_path_or_name: &str,
        options: Option<LoadOptions>,
        invoke_tls: bool,
        invoke_dll_main: bool,
    ) -> HleResult<Arc<LoadedImage>> {
        // SAFETY: caller guarantees mapped guest init code is valid Win64 code when enabled.
        unsafe {
            self.load_module_with_caller_dir(
                vfs,
                memory,
                guest_path_or_name,
                None,
                options,
                invoke_tls,
                invoke_dll_main,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn load_module_with_caller_dir(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        guest_path_or_name: &str,
        caller_dir: Option<&str>,
        options: Option<LoadOptions>,
        invoke_tls: bool,
        invoke_dll_main: bool,
    ) -> HleResult<Arc<LoadedImage>> {
        let mut newly_loaded = Vec::new();
        let mut incremented_existing = Vec::new();
        let mut delay_visited = HashSet::new();
        // SAFETY: caller guarantees mapped guest init code is valid Win64 code when enabled.
        match unsafe {
            self.load_module_transactional(
                vfs,
                memory,
                guest_path_or_name,
                caller_dir,
                options,
                invoke_tls,
                invoke_dll_main,
                &mut delay_visited,
                &mut newly_loaded,
                &mut incremented_existing,
            )
        } {
            Ok(img) => Ok(img),
            Err(err) => {
                // SAFETY: caller guarantees mapped teardown callbacks are valid Win64 code.
                unsafe { self.rollback_batch(&newly_loaded, &incremented_existing) };
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn load_module_transactional(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        guest_path_or_name: &str,
        caller_dir: Option<&str>,
        options: Option<LoadOptions>,
        invoke_tls: bool,
        invoke_dll_main: bool,
        delay_visited: &mut HashSet<String>,
        newly_loaded: &mut Vec<(String, Arc<LoadedImage>, bool)>,
        incremented_existing: &mut Vec<String>,
    ) -> HleResult<Arc<LoadedImage>> {
        let batch_start = newly_loaded.len();
        let opts = options.unwrap_or_else(|| {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .default_options
        });
        let eager_opts = LoadOptions {
            resolve_delay_imports: false,
            ..opts
        };
        let root_image = {
            let _load_guard = self.load_lock.lock().unwrap_or_else(|e| e.into_inner());
            let search_dirs = {
                let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.search_dirs.clone()
            };
            let mut stack = Vec::new();
            self.load_recursive(
                vfs,
                memory,
                guest_path_or_name,
                caller_dir,
                &search_dirs,
                eager_opts,
                true,
                &mut stack,
                newly_loaded,
                incremented_existing,
            )?
        };

        // Run static TLS callbacks and DllMain(DLL_PROCESS_ATTACH) in topological order
        // outside the module locks so callbacks may call LoadLibrary/GetModuleHandle/TlsAlloc.
        // If an outer guard is already active on this thread (e.g. `call_entry_u64`), refresh
        // its table in place so attach-time writes persist after `LoadLibrary` returns.
        let templates = self.collect_static_tls_templates();
        let _tls_guard = if GuestStaticTlsGuard::refresh_active(&templates)? {
            GuestStaticTlsGuard::inert()
        } else {
            GuestStaticTlsGuard::enter(&templates)?
        };
        for idx in batch_start..newly_loaded.len() {
            let (ref canonical, ref image, is_dll) = newly_loaded[idx];
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(rec) = guard.modules.get_mut(canonical) else {
                    continue;
                };
                if rec.attached || rec.attaching {
                    continue;
                }
                rec.attaching = true;
            }

            // SAFETY: caller guarantees mapped TLS callbacks and DllMain are valid Win64 code when enabled.
            let attach_res = unsafe {
                let tls_res = if invoke_tls {
                    image.run_tls_callbacks(DLL_PROCESS_ATTACH).map(|_| ())
                } else {
                    Ok(())
                };
                match tls_res {
                    Ok(()) => {
                        if invoke_dll_main && is_dll {
                            image.call_dll_main(DLL_PROCESS_ATTACH, 0)
                        } else {
                            Ok(true)
                        }
                    }
                    Err(e) => Err(e),
                }
            };

            match attach_res {
                Ok(true) => {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(rec) = guard.modules.get_mut(canonical) {
                        rec.attaching = false;
                        rec.attached = true;
                        rec.run_tls_on_detach = invoke_tls;
                        rec.run_dll_main_on_detach = invoke_dll_main && is_dll;
                    }
                }
                Ok(false) => {
                    return Err(HleError::InvalidPe(format!(
                        "DllMain(DLL_PROCESS_ATTACH) returned FALSE for '{canonical}'"
                    )));
                }
                Err(e) => return Err(e),
            }
        }

        if opts.resolve_delay_imports {
            let batch_names: Vec<String> = newly_loaded[batch_start..]
                .iter()
                .map(|(canonical, _, _)| canonical.clone())
                .collect();
            for canonical in batch_names {
                // SAFETY: caller guarantees mapped guest init code is valid Win64 code when enabled.
                unsafe {
                    self.resolve_delay_imports_transactional(
                        vfs,
                        memory,
                        &canonical,
                        Some(opts),
                        invoke_tls,
                        invoke_dll_main,
                        delay_visited,
                        newly_loaded,
                        incremented_existing,
                    )?;
                }
            }
        }

        Ok(root_image)
    }

    /// # Safety
    /// Any attached modules in `newly_loaded` must have valid Win64 `DllMain`/`TLS` detach code.
    unsafe fn rollback_batch(
        &self,
        newly_loaded: &[(String, Arc<LoadedImage>, bool)],
        incremented_existing: &[String],
    ) {
        let to_detach: Vec<(Arc<LoadedImage>, bool, bool)> = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            newly_loaded
                .iter()
                .rev()
                .filter_map(|(name, img, _)| {
                    guard.modules.get(name).filter(|r| r.attached).map(|r| {
                        (
                            Arc::clone(img),
                            r.run_tls_on_detach,
                            r.run_dll_main_on_detach,
                        )
                    })
                })
                .collect()
        };

        let _tls_guard = self.enter_guest_static_tls().ok();
        for (image, run_tls, run_dll_main) in to_detach {
            // SAFETY: caller guarantees mapped teardown callbacks are valid Win64 code.
            unsafe {
                if run_tls {
                    let _ = image.run_tls_callbacks(DLL_PROCESS_DETACH);
                }
                if run_dll_main {
                    let _ = image.call_dll_main(DLL_PROCESS_DETACH, 0);
                }
            }
        }

        for (_, image, _) in newly_loaded.iter().rev() {
            crate::exception_dispatch::clear_veh_handlers_in_range(
                image.base(),
                image.image_size(),
            );
        }

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for (name, _, _) in newly_loaded.iter().rev() {
            guard.modules.remove(name);
            guard.load_order.retain(|n| n != name);
            if guard.primary_module.as_deref() == Some(name.as_str()) {
                guard.primary_module = None;
            }
        }
        for name in incremented_existing {
            if let Some(rec) = guard.modules.get_mut(name) {
                rec.ref_count = rec.ref_count.saturating_sub(1);
            }
        }
        let _ = rebuild_combined_exports(&mut guard);
    }

    #[allow(clippy::too_many_arguments)]
    fn load_recursive(
        &self,
        vfs: &dyn TitleVfs,
        memory: &Arc<dyn HostMemory>,
        raw_name_or_path: &str,
        caller_dir: Option<&str>,
        search_dirs: &[String],
        options: LoadOptions,
        is_root_request: bool,
        loading_stack: &mut Vec<String>,
        newly_loaded: &mut Vec<(String, Arc<LoadedImage>, bool)>,
        incremented_existing: &mut Vec<String>,
    ) -> HleResult<Arc<LoadedImage>> {
        let canonical = normalize_module_name(file_name_part(raw_name_or_path));
        if canonical.is_empty() {
            return Err(HleError::InvalidArgument(
                "module name cannot be empty".into(),
            ));
        }

        if loading_stack.iter().any(|c| c == &canonical) {
            return Err(HleError::InvalidPe(format!(
                "circular DLL dependency detected involving '{canonical}'"
            )));
        }

        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.modules.get_mut(&canonical)
                && !existing.detaching
            {
                existing.ref_count = existing.ref_count.saturating_add(1);
                incremented_existing.push(canonical.clone());
                let is_dll = existing.is_dll;
                let img = Arc::clone(&existing.image);
                if is_root_request && guard.primary_module.is_none() && !is_dll {
                    guard.primary_module = Some(canonical);
                }
                return Ok(img);
            }
        }

        let vfs_path = resolve_vfs_module_path(vfs, raw_name_or_path, caller_dir, search_dirs)?;
        let bytes = read_all_vfs_bytes(vfs, &vfs_path)?;
        let pe = PeImage::parse(&bytes)?;
        let this_dir = parent_dir(&vfs_path);

        loading_stack.push(canonical.clone());

        let mut loaded_deps = Vec::new();
        for imp in &pe.imports {
            let dep_canon = normalize_module_name(file_name_part(&imp.name));
            let already_guest = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(existing) = guard.modules.get_mut(&dep_canon)
                    && !existing.detaching
                {
                    existing.ref_count = existing.ref_count.saturating_add(1);
                    incremented_existing.push(dep_canon.clone());
                    true
                } else {
                    false
                }
            };
            if already_guest {
                if !loaded_deps.contains(&dep_canon) {
                    loaded_deps.push(dep_canon);
                }
                continue;
            }

            let needs_guest_dll = {
                let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                imp.entries.iter().any(|e| {
                    guard
                        .combined_exports
                        .resolve(&imp.name, &e.symbol)
                        .is_none()
                })
            };
            if needs_guest_dll {
                let res = self.load_recursive(
                    vfs,
                    memory,
                    &imp.name,
                    this_dir,
                    search_dirs,
                    options,
                    false,
                    loading_stack,
                    newly_loaded,
                    incremented_existing,
                );
                match res {
                    Ok(_) => {
                        if !loaded_deps.contains(&dep_canon) {
                            loaded_deps.push(dep_canon);
                        }
                    }
                    Err(err) => {
                        loading_stack.pop();
                        return Err(err);
                    }
                }
            }
        }

        loading_stack.pop();

        let exports_snapshot = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.combined_exports.clone()
        };
        let image = Arc::new(PeLoader::load_bytes(
            &bytes,
            Arc::clone(memory),
            &exports_snapshot,
            options,
        )?);
        let is_dll = image.pe().is_dll();
        let runtime_function_count = image.runtime_function_count();
        let seh_guard = seh::register_loaded_image(&image);
        let static_tls_index = if image.static_tls_template().is_some() {
            let tls_idx = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if crate::tls_bridge::slot0_bridge_available()
                    && is_root_request
                    && !is_dll
                    && guard.primary_module.is_none()
                {
                    0
                } else {
                    let idx = guard.next_static_tls_index;
                    guard.next_static_tls_index = idx.checked_add(1).ok_or_else(|| {
                        HleError::BoundsViolation("guest static TLS index space exhausted".into())
                    })?;
                    idx
                }
            };
            image.write_static_tls_index(tls_idx)?;
            Some(tls_idx)
        } else {
            None
        };

        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if is_root_request && guard.primary_module.is_none() && !is_dll {
                guard.primary_module = Some(canonical.clone());
            }
            guard.modules.insert(
                canonical.clone(),
                LoadedModuleRecord {
                    canonical_name: canonical.clone(),
                    _seh_guard: Some(seh_guard),
                    image: Arc::clone(&image),
                    dependencies: loaded_deps,
                    vfs_dir: this_dir.map(str::to_string),
                    ref_count: 1,
                    is_dll,
                    runtime_function_count,
                    attached: false,
                    run_tls_on_detach: false,
                    run_dll_main_on_detach: false,
                    attaching: false,
                    detaching: false,
                    static_tls_index,
                },
            );
            guard.load_order.push(canonical.clone());
            rebuild_combined_exports(&mut guard)?;
        }
        if static_tls_index.is_some() {
            self.static_tls_epoch.fetch_add(1, Ordering::Release);
        }

        newly_loaded.push((canonical, Arc::clone(&image), is_dll));
        Ok(image)
    }

    /// Decrement the reference count of `hmodule` (`FreeLibrary`), unloading and calling
    /// `DLL_PROCESS_DETACH` when it reaches zero (and cascading to dependencies).
    ///
    /// Returns `Ok(true)` if `hmodule` was found, or `Ok(false)` if unknown.
    ///
    /// # Safety
    ///
    /// If the module is unloaded, its TLS callbacks and `DllMain` must be valid Win64 code.
    pub unsafe fn free_library(&self, hmodule: usize) -> HleResult<bool> {
        let initial_key = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.host_handles.values().any(|&h| h == hmodule) {
                return Ok(true);
            }
            guard
                .modules
                .iter()
                .find(|(_, rec)| rec.image.base() == hmodule && !rec.detaching)
                .map(|(k, _)| k.clone())
        };
        let Some(key) = initial_key else {
            return Ok(false);
        };

        // Collect modules reaching ref_count == 0 (in parent-before-child detach order)
        // while keeping them registered (and marked `detaching`) during DLL_PROCESS_DETACH.
        let to_detach: Vec<(String, Arc<LoadedImage>, bool, bool, bool)> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut pending = vec![key];
            let mut detaching = Vec::new();
            while let Some(cur_key) = pending.pop() {
                let Some(rec) = guard.modules.get_mut(&cur_key) else {
                    continue;
                };
                if rec.detaching {
                    continue;
                }
                rec.ref_count = rec.ref_count.saturating_sub(1);
                if rec.ref_count == 0 {
                    rec.detaching = true;
                    let deps = rec.dependencies.clone();
                    detaching.push((
                        cur_key,
                        Arc::clone(&rec.image),
                        rec.attached,
                        rec.run_tls_on_detach,
                        rec.run_dll_main_on_detach,
                    ));
                    for dep in deps {
                        pending.push(dep);
                    }
                }
            }
            detaching
        };

        let _tls_guard = self.enter_guest_static_tls()?;
        for (_, image, attached, run_tls, run_dll_main) in &to_detach {
            if *attached {
                // SAFETY: caller guarantees mapped TLS callbacks and DllMain are valid Win64 code.
                unsafe {
                    if *run_tls {
                        let _ = image.run_tls_callbacks(DLL_PROCESS_DETACH);
                    }
                    if *run_dll_main {
                        let _ = image.call_dll_main(DLL_PROCESS_DETACH, 0);
                    }
                }
            }
        }

        if !to_detach.is_empty() {
            for (_, image, _, _, _) in &to_detach {
                crate::exception_dispatch::clear_veh_handlers_in_range(
                    image.base(),
                    image.image_size(),
                );
            }
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for (name, _, _, _, _) in &to_detach {
                guard.modules.remove(name);
                guard.load_order.retain(|n| n != name);
                if guard.primary_module.as_deref() == Some(name.as_str()) {
                    guard.primary_module = None;
                }
            }
            rebuild_combined_exports(&mut guard)?;
        }

        Ok(true)
    }

    /// Invoke static TLS callbacks for `DLL_THREAD_ATTACH` or `DLL_THREAD_DETACH`
    /// across all currently loaded modules.
    ///
    /// # Safety
    ///
    /// Loaded TLS callbacks must be valid Win64 machine code.
    pub unsafe fn notify_thread_tls(&self, attach: bool) {
        let reason = if attach {
            DLL_THREAD_ATTACH
        } else {
            DLL_THREAD_DETACH
        };
        let images: Vec<Arc<LoadedImage>> = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .load_order
                .iter()
                .filter_map(|name| guard.modules.get(name).map(|r| Arc::clone(&r.image)))
                .collect()
        };
        for img in images {
            // SAFETY: caller guarantees mapped TLS callbacks are valid Win64 code.
            let _ = unsafe { img.run_tls_callbacks(reason) };
        }
    }

    /// Detach and unload all modules in reverse topological order (`DLL_PROCESS_DETACH`).
    ///
    /// # Safety
    ///
    /// Mapped `DllMain` and static TLS callbacks must be valid Win64 machine code.
    pub unsafe fn detach_all(&self) {
        let records: Vec<(Arc<LoadedImage>, bool, bool, bool)> = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .load_order
                .iter()
                .rev()
                .filter_map(|name| {
                    guard.modules.get(name).map(|rec| {
                        (
                            Arc::clone(&rec.image),
                            rec.attached,
                            rec.run_tls_on_detach,
                            rec.run_dll_main_on_detach,
                        )
                    })
                })
                .collect()
        };

        let _tls_guard = self.enter_guest_static_tls().ok();
        for (image, attached, run_tls, run_dll_main) in records {
            if attached {
                // SAFETY: caller guarantees mapped TLS callbacks and DllMain are valid Win64 code.
                unsafe {
                    if run_tls {
                        let _ = image.run_tls_callbacks(DLL_PROCESS_DETACH);
                    }
                    if run_dll_main {
                        let _ = image.call_dll_main(DLL_PROCESS_DETACH, 0);
                    }
                }
            }
        }

        self.unload_without_detach();
    }

    /// Unregister `.pdata` spans and unmap all loaded modules without invoking
    /// `DllMain(DLL_PROCESS_DETACH)` or static TLS detach callbacks.
    ///
    /// Safe to call after an unhandled guest fault when no secondary guest threads remain
    /// live: releases `self.state` before dropping module records, whose field order drops
    /// `_seh_guard` (`RtlDeleteFunctionTable`) before `image` (`VirtualFree`).
    pub fn unload_without_detach(&self) {
        let drained: Vec<_> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.load_order.clear();
            guard.primary_module = None;
            guard.combined_exports = guard.base_exports.clone();
            guard.modules.drain().collect()
        };
        for (_, rec) in &drained {
            crate::exception_dispatch::clear_veh_handlers_in_range(
                rec.image.base(),
                rec.image.image_size(),
            );
        }
        drop(drained);
    }
}

/// Options controlling [`ModuleManager::boot_from_vfs`] and [`LiveBootSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootOptions {
    /// Resolve PE32+ delay-load imports (`DataDirectory[13]`) after eager loading.
    pub resolve_delay_imports: bool,
    /// Invoke static PE TLS callbacks (`DLL_PROCESS_ATTACH` / `DLL_PROCESS_DETACH`).
    pub invoke_tls_callbacks: bool,
    /// Invoke `DllMain(DLL_PROCESS_ATTACH)` / `DllMain(DLL_PROCESS_DETACH)` for loaded DLLs.
    pub invoke_dll_main: bool,
    /// Underlying [`LoadOptions`] passed to [`PeLoader`].
    pub load_options: LoadOptions,
}

impl Default for BootOptions {
    fn default() -> Self {
        Self {
            resolve_delay_imports: false,
            invoke_tls_callbacks: true,
            invoke_dll_main: true,
            load_options: LoadOptions::default(),
        }
    }
}

/// RAII live multi-module Win64 boot session produced by [`ModuleManager::boot_from_vfs`].
///
/// Keeps all mapped guest images, `.pdata` / span registrations, and `DllMain`
/// attachments alive until [`LiveBootSession::shutdown`] or [`Drop`], at which
/// point `DLL_PROCESS_DETACH` runs in reverse topological order and all `.pdata`
/// registrations are cleanly released without double-detach.
#[derive(Debug)]
pub struct LiveBootSession {
    module_manager: Arc<ModuleManager>,
    entry_image: Arc<LoadedImage>,
    loaded_module_names: Vec<String>,
    shutdown_done: bool,
}

impl LiveBootSession {
    /// Runtime entry point virtual address (`base + AddressOfEntryPoint`) if non-zero.
    #[must_use]
    pub fn entry_point_va(&self) -> Option<usize> {
        if self.entry_image.entry_point_rva() == 0 {
            None
        } else {
            Some(self.entry_image.entry_point_ptr())
        }
    }

    /// Mapped base address (`HMODULE`) of the entry executable.
    #[must_use]
    pub fn entry_module_base(&self) -> usize {
        self.entry_image.base()
    }

    /// Mapped [`LoadedImage`] of the entry executable.
    #[must_use]
    pub const fn entry_image(&self) -> &Arc<LoadedImage> {
        &self.entry_image
    }

    /// Canonical names of guest modules loaded at boot in topological order.
    #[must_use]
    pub fn loaded_module_names(&self) -> &[String] {
        &self.loaded_module_names
    }

    /// Total number of `.pdata` `RUNTIME_FUNCTION` entries registered by this session.
    #[must_use]
    pub fn registered_pdata_entries(&self) -> usize {
        if self.shutdown_done {
            0
        } else {
            self.module_manager.total_runtime_functions()
        }
    }

    /// Underlying [`ModuleManager`] managing this live boot session.
    #[must_use]
    pub const fn module_manager(&self) -> &Arc<ModuleManager> {
        &self.module_manager
    }

    /// Detach all modules in reverse topological order and release `.pdata` spans.
    ///
    /// Idempotent: calling `shutdown()` multiple times or dropping afterward will
    /// not double-detach.
    pub fn shutdown(&mut self) {
        if !self.shutdown_done {
            self.shutdown_done = true;
            // SAFETY: `boot_from_vfs` caller guaranteed guest init/detach code is valid Win64
            // whenever `invoke_tls_callbacks` or `invoke_dll_main` was enabled.
            unsafe { self.module_manager.detach_all() };
        }
    }
}

impl Drop for LiveBootSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn file_name_part(path_or_name: &str) -> &str {
    path_or_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(path_or_name)
}

fn parent_dir(vfs_path: &str) -> Option<&str> {
    vfs_path
        .rsplit_once('/')
        .map(|(dir, _)| dir)
        .filter(|d| !d.is_empty())
}

fn resolve_vfs_module_path(
    vfs: &dyn TitleVfs,
    raw_name_or_path: &str,
    caller_dir: Option<&str>,
    search_dirs: &[String],
) -> HleResult<String> {
    if raw_name_or_path.contains(['/', '\\', ':']) {
        let norm = translate_guest_path(raw_name_or_path)?;
        if vfs.open(&norm).is_ok() {
            return Ok(norm);
        }
        return Err(HleError::Vfs(VfsError::NotFound(norm)));
    }

    let trimmed = raw_name_or_path.trim();
    let mut name_variants = vec![trimmed.to_string()];
    if !trimmed.to_ascii_lowercase().ends_with(".dll") {
        name_variants.push(format!("{trimmed}.dll"));
    }

    let mut dirs: Vec<&str> = Vec::new();
    if let Some(dir) = caller_dir
        && !dir.is_empty()
    {
        dirs.push(dir);
    }
    for dir in search_dirs {
        if !dir.is_empty() && !dirs.contains(&dir.as_str()) {
            dirs.push(dir.as_str());
        }
    }
    dirs.push("");

    for dir in dirs {
        for variant in &name_variants {
            let candidate = if dir.is_empty() {
                variant.clone()
            } else {
                format!("{dir}/{variant}")
            };
            if let Ok(norm) = normalize_path(&candidate)
                && vfs.open(&norm).is_ok()
            {
                return Ok(norm);
            }
        }
    }

    Err(HleError::Vfs(VfsError::NotFound(trimmed.to_string())))
}

fn read_all_vfs_bytes(vfs: &dyn TitleVfs, path: &str) -> HleResult<Vec<u8>> {
    let handle = vfs.open(path)?;
    let len = usize::try_from(handle.size())
        .map_err(|_| HleError::BoundsViolation("VFS module exceeds addressable size".into()))?;
    let mut bytes = vec![0u8; len];
    let mut offset = 0usize;
    while offset < len {
        let n = vfs.read_at(&handle, offset as u64, &mut bytes[offset..])?;
        if n == 0 {
            return Err(HleError::BoundsViolation(format!(
                "unexpected EOF reading '{path}' at {offset}/{len}"
            )));
        }
        offset += n;
    }
    Ok(bytes)
}

#[derive(Debug, Clone)]
enum ExportResolution {
    Address(usize),
    Forwarder(String),
}

fn rebuild_combined_exports(state: &mut ModuleManagerState) -> HleResult<()> {
    let mut reg = state.base_exports.clone();
    let mut guest_table: HashMap<(String, ExportKey), ExportResolution> = HashMap::new();

    for mod_name in &state.load_order {
        let Some(rec) = state.modules.get(mod_name) else {
            continue;
        };
        let Some(dir) = &rec.image.pe().exports else {
            continue;
        };
        let base = rec.image.base();
        for sym in &dir.symbols {
            let resolution = if let Some(fwd) = &sym.forwarder {
                ExportResolution::Forwarder(fwd.clone())
            } else if sym.rva != 0 {
                ExportResolution::Address(base.wrapping_add(sym.rva as usize))
            } else {
                continue;
            };
            if let Ok(ord) = u16::try_from(sym.ordinal) {
                guest_table.insert(
                    (rec.canonical_name.clone(), ExportKey::Ordinal(ord)),
                    resolution.clone(),
                );
            }
            if let Some(name) = &sym.name {
                guest_table.insert(
                    (rec.canonical_name.clone(), ExportKey::Name(name.clone())),
                    resolution,
                );
            }
        }
    }

    let keys: Vec<(String, ExportKey)> = guest_table.keys().cloned().collect();
    for (mod_name, key) in keys {
        let mut visited = HashSet::new();
        if let Some(addr) = resolve_export_key(
            &mod_name,
            &key,
            &state.base_exports,
            &guest_table,
            &mut visited,
        )? {
            match key {
                ExportKey::Name(name) => reg.register_fn(&mod_name, &name, addr),
                ExportKey::Ordinal(ord) => reg.register_ordinal(&mod_name, ord, addr),
            }
        }
    }

    state.combined_exports = reg;
    Ok(())
}

fn resolve_export_key(
    module: &str,
    key: &ExportKey,
    base_exports: &ExportRegistry,
    guest_table: &HashMap<(String, ExportKey), ExportResolution>,
    visited: &mut HashSet<(String, ExportKey)>,
) -> HleResult<Option<usize>> {
    if visited.len() >= MAX_FORWARDER_DEPTH {
        return Err(HleError::InvalidPe(format!(
            "export forwarder chain exceeded {MAX_FORWARDER_DEPTH} hops at '{module}'"
        )));
    }
    let norm_mod = normalize_module_name(module);
    if !visited.insert((norm_mod.clone(), key.clone())) {
        return Err(HleError::InvalidPe(format!(
            "circular export forwarder detected at '{norm_mod}'"
        )));
    }

    let imp_sym = match key {
        ExportKey::Name(n) => ImportSymbol::Name {
            hint: 0,
            name: n.clone(),
        },
        ExportKey::Ordinal(o) => ImportSymbol::Ordinal(*o),
    };
    if let Some(addr) = base_exports.resolve(&norm_mod, &imp_sym) {
        return Ok(Some(addr));
    }

    let Some(res) = guest_table.get(&(norm_mod, key.clone())) else {
        return Ok(None);
    };
    match res {
        ExportResolution::Address(addr) => Ok(Some(*addr)),
        ExportResolution::Forwarder(fwd) => {
            let Some((target_dll, target_sym_raw)) = fwd.split_once('.') else {
                return Err(HleError::InvalidPe(format!(
                    "malformed PE export forwarder '{fwd}'"
                )));
            };
            let target_key = if let Some(ord_str) = target_sym_raw.strip_prefix('#') {
                let ord = ord_str.parse::<u16>().map_err(|_| {
                    HleError::InvalidPe(format!("invalid forwarder ordinal in '{fwd}'"))
                })?;
                ExportKey::Ordinal(ord)
            } else {
                ExportKey::Name(target_sym_raw.to_string())
            };
            resolve_export_key(target_dll, &target_key, base_exports, guest_table, visited)
        }
    }
}

/// Helper to read `ExportSymbol` cleanly (verifying public fields).
#[allow(dead_code)]
fn _export_symbol_check(s: &ExportSymbol) -> u32 {
    s.rva
}

/// Result of cycle-safe topological `DllMain` initialization ordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DllInitOrder {
    /// Canonical module names in `DllMain(DLL_PROCESS_ATTACH)` order
    /// (dependencies before dependents).
    pub order: Vec<String>,
    /// Cycle edges `(dependent, dependency)` broken deterministically by DFS post-order.
    pub broken_cycles: Vec<(String, String)>,
}

/// Compute a cycle-safe topological `DllMain` initialization order (`dependencies`
/// before `dependents`) starting from `roots`.
///
/// Cycles are broken deterministically via iterative DFS post-order: a node on the active
/// recursion stack is not re-entered, and each cycle edge encountered is recorded
/// in [`DllInitOrder::broken_cycles`].
#[must_use]
pub fn compute_dll_main_init_order(
    roots: &[String],
    adjacency: &HashMap<String, Vec<String>>,
) -> DllInitOrder {
    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    let mut order = Vec::new();
    let mut broken_cycles = Vec::new();
    let mut stack: Vec<(String, usize)> = Vec::new();

    for root in roots {
        if visited.contains(root) {
            continue;
        }
        visiting.insert(root.clone());
        stack.push((root.clone(), 0));

        while let Some((node, next_idx)) = stack.pop() {
            let next_dep = adjacency
                .get(&node)
                .and_then(|deps| deps.get(next_idx))
                .cloned();
            if let Some(dep) = next_dep {
                stack.push((node.clone(), next_idx + 1));
                if visiting.contains(&dep) {
                    broken_cycles.push((node, dep));
                } else if !visited.contains(&dep) {
                    visiting.insert(dep.clone());
                    stack.push((dep, 0));
                }
            } else {
                visiting.remove(&node);
                if visited.insert(node.clone()) {
                    order.push(node);
                }
            }
        }
    }

    DllInitOrder {
        order,
        broken_cycles,
    }
}

/// Per-module readiness summary inside a [`LaunchPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedModule {
    /// Canonical normalized module name.
    pub canonical_name: String,
    /// Resolved VFS path.
    pub vfs_path: String,
    /// Whether COFF flags mark this module as a DLL.
    pub is_dll: bool,
    /// Declared `SizeOfImage` in bytes.
    pub image_size: usize,
    /// Number of `.reloc` base relocation fixups.
    pub relocation_count: usize,
    /// Number of static TLS callbacks.
    pub tls_callback_count: usize,
    /// Number of `.pdata` `RUNTIME_FUNCTION` entries.
    pub runtime_function_count: usize,
    /// Count of resolved eager imports in this module.
    pub eager_resolved: usize,
    /// Count of missing eager imports in this module.
    pub eager_missing: usize,
    /// Count of resolved delay-load imports in this module.
    pub delay_resolved: usize,
    /// Count of missing delay-load imports in this module.
    pub delay_missing: usize,
}

/// Structured dry-run bootstrap plan produced by [`dry_run_load_plan_from_vfs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    /// Normalized VFS path of the entry executable.
    pub entry_executable: String,
    /// Canonical module name of the entry executable.
    pub entry_module_name: String,
    /// Ordered `DllMain(DLL_PROCESS_ATTACH)` initialization list (dependencies before dependents).
    pub dll_main_init_order: Vec<String>,
    /// Full topological module order for the eager startup closure (including the entry executable).
    pub module_load_order: Vec<String>,
    /// Any dependency cycle edges `(dependent, dependency)` broken deterministically.
    pub broken_cycles: Vec<(String, String)>,
    /// Per-module planned load metadata: eager modules in `module_load_order` followed
    /// by any delay-load-only VFS siblings in discovery order.
    pub modules: Vec<PlannedModule>,
    /// Sum of declared `SizeOfImage` across all modules in the eager closure.
    pub total_image_footprint: usize,
    /// Total `.reloc` fixup count across all modules in the eager closure.
    pub total_relocation_count: usize,
    /// Total static TLS callback count across all modules in the eager closure.
    pub total_tls_callback_count: usize,
    /// Total `.pdata` `RUNTIME_FUNCTION` count across all modules in the eager closure.
    pub total_runtime_function_count: usize,
    /// Total resolved eager imports across the closure.
    pub eager_resolved_count: usize,
    /// Total missing eager imports across the closure.
    pub eager_missing_count: usize,
    /// Total resolved delay-load imports across the closure.
    pub delay_resolved_count: usize,
    /// Total missing delay-load imports across the closure.
    pub delay_missing_count: usize,
    /// Missing eager imports as `(importer_module, dll_name, symbol)`.
    pub missing_eager_imports: Vec<(String, String, String)>,
    /// Missing delay-load imports as `(importer_module, dll_name, symbol)`.
    pub missing_delay_imports: Vec<(String, String, String)>,
}

impl LaunchPlan {
    /// Returns `true` when all eager imports across the entire closure are resolved.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        self.eager_missing_count == 0
    }

    /// Returns `true` when both eager and delay-load imports across the closure are resolved.
    #[must_use]
    pub const fn is_fully_resolved(&self) -> bool {
        self.eager_missing_count == 0 && self.delay_missing_count == 0
    }
}

struct DiscoveredPe {
    canonical_name: String,
    vfs_path: String,
    pe: PeImage,
    tls_callback_count: usize,
    deps: Vec<String>,
}

/// Validate multi-module PE32+ loader readiness from `vfs` without mapping memory
/// or executing any guest code.
///
/// Recursively discovers all guest DLL dependencies of `entry_path`, computes a
/// cycle-safe topological `DllMain` initialization order, validates `.pdata`,
/// `.reloc`, and static TLS tables, and summarizes eager + delay-load import
/// resolution against `base_exports` and bundled VFS DLLs.
pub fn dry_run_load_plan_from_vfs(
    vfs: &dyn TitleVfs,
    entry_path: &str,
    base_exports: &ExportRegistry,
    search_dirs: &[String],
) -> HleResult<LaunchPlan> {
    let mut norm_search_dirs = Vec::with_capacity(search_dirs.len());
    for dir in search_dirs {
        let norm = normalize_path(dir)?;
        if !norm.is_empty() && !norm_search_dirs.contains(&norm) {
            norm_search_dirs.push(norm);
        }
    }

    let entry_vfs_path = resolve_vfs_module_path(vfs, entry_path, None, &norm_search_dirs)?;
    let entry_canon = normalize_module_name(file_name_part(&entry_vfs_path));

    let mut discovered: HashMap<String, DiscoveredPe> = HashMap::new();
    let mut guest_exports: HashMap<String, HashSet<ExportKey>> = HashMap::new();
    let mut adjacency: HashMap<String, Vec<String>> = HashMap::new();
    let mut queue: VecDeque<(String, String)> = VecDeque::new();
    let mut queued: HashSet<String> = HashSet::new();
    let mut discovery_order: Vec<String> = Vec::new();

    queued.insert(entry_canon.clone());
    queue.push_back((entry_canon.clone(), entry_vfs_path.clone()));

    while let Some((canon, vfs_path)) = queue.pop_front() {
        let bytes = read_all_vfs_bytes(vfs, &vfs_path)?;
        let pe = PeImage::parse(&bytes)?;
        let tls_callback_count = count_tls_callbacks_in_pe(&pe, &bytes)?;
        let this_dir = parent_dir(&vfs_path);

        record_pe_exports(&canon, &pe, &mut guest_exports);

        let mut deps = Vec::new();
        for imp in &pe.imports {
            let needs_guest = imp
                .entries
                .iter()
                .any(|e| base_exports.resolve(&imp.name, &e.symbol).is_none());
            if !needs_guest {
                continue;
            }
            if let Ok(dep_vfs_path) =
                resolve_vfs_module_path(vfs, &imp.name, this_dir, &norm_search_dirs)
            {
                let dep_canon = normalize_module_name(file_name_part(&dep_vfs_path));
                if !deps.contains(&dep_canon) {
                    deps.push(dep_canon.clone());
                }
                if queued.insert(dep_canon.clone()) {
                    queue.push_back((dep_canon, dep_vfs_path));
                }
            }
        }

        // Recursively queue bundled VFS DLLs referenced via delay-load imports so their
        // own eager + delay-load closures are audited, while keeping them out of `DllMain` init order.
        for dimp in &pe.delay_imports {
            let needs_guest = dimp
                .entries
                .iter()
                .any(|e| base_exports.resolve(&dimp.name, &e.symbol).is_none());
            if !needs_guest {
                continue;
            }
            if let Ok(dep_vfs_path) =
                resolve_vfs_module_path(vfs, &dimp.name, this_dir, &norm_search_dirs)
            {
                let dep_canon = normalize_module_name(file_name_part(&dep_vfs_path));
                if queued.insert(dep_canon.clone()) {
                    queue.push_back((dep_canon, dep_vfs_path));
                }
            }
        }

        adjacency.insert(canon.clone(), deps.clone());
        discovery_order.push(canon.clone());
        discovered.insert(
            canon.clone(),
            DiscoveredPe {
                canonical_name: canon,
                vfs_path,
                pe,
                tls_callback_count,
                deps,
            },
        );
    }

    // Compute the exact eager-reachable closure over `adjacency` (order-independent of delay edges).
    let mut eager_reachable: HashSet<String> = HashSet::new();
    let mut eager_q: VecDeque<String> = VecDeque::new();
    eager_reachable.insert(entry_canon.clone());
    eager_q.push_back(entry_canon.clone());
    while let Some(cur) = eager_q.pop_front() {
        if let Some(deps) = adjacency.get(&cur) {
            for dep in deps {
                if eager_reachable.insert(dep.clone()) {
                    eager_q.push_back(dep.clone());
                }
            }
        }
    }

    let init_order = compute_dll_main_init_order(std::slice::from_ref(&entry_canon), &adjacency);
    let module_load_order = init_order.order;
    let dll_main_init_order: Vec<String> = module_load_order
        .iter()
        .filter(|name| {
            eager_reachable.contains(*name) && discovered.get(*name).is_some_and(|d| d.pe.is_dll())
        })
        .cloned()
        .collect();

    let mut modules = Vec::with_capacity(discovered.len());
    let mut total_image_footprint = 0usize;
    let mut total_relocation_count = 0usize;
    let mut total_tls_callback_count = 0usize;
    let mut total_runtime_function_count = 0usize;
    let mut eager_resolved_count = 0usize;
    let mut eager_missing_count = 0usize;
    let mut delay_resolved_count = 0usize;
    let mut delay_missing_count = 0usize;
    let mut missing_eager_imports = Vec::new();
    let mut missing_delay_imports = Vec::new();

    // Emit eager modules in topological order first, then any delay-only siblings in discovery order.
    let mut all_ordered: Vec<String> = module_load_order.clone();
    for name in discovery_order {
        if !all_ordered.contains(&name) {
            all_ordered.push(name);
        }
    }

    for mod_name in &all_ordered {
        let Some(rec) = discovered.get(mod_name) else {
            continue;
        };
        let _ = &rec.deps;
        let image_size = rec.pe.optional.size_of_image as usize;
        let relocation_count = rec.pe.relocations.len();
        let runtime_function_count = rec.pe.runtime_functions.len();

        let (eager_resolved, eager_missing) = tally_import_slice(
            &rec.canonical_name,
            &rec.pe.imports,
            base_exports,
            &guest_exports,
            &mut missing_eager_imports,
        );
        let (delay_resolved, delay_missing) = tally_import_slice(
            &rec.canonical_name,
            &rec.pe.delay_imports,
            base_exports,
            &guest_exports,
            &mut missing_delay_imports,
        );

        if eager_reachable.contains(mod_name) {
            total_image_footprint = total_image_footprint.saturating_add(image_size);
            total_relocation_count = total_relocation_count.saturating_add(relocation_count);
            total_tls_callback_count =
                total_tls_callback_count.saturating_add(rec.tls_callback_count);
            total_runtime_function_count =
                total_runtime_function_count.saturating_add(runtime_function_count);
        }
        eager_resolved_count += eager_resolved;
        eager_missing_count += eager_missing;
        delay_resolved_count += delay_resolved;
        delay_missing_count += delay_missing;

        modules.push(PlannedModule {
            canonical_name: rec.canonical_name.clone(),
            vfs_path: rec.vfs_path.clone(),
            is_dll: rec.pe.is_dll(),
            image_size,
            relocation_count,
            tls_callback_count: rec.tls_callback_count,
            runtime_function_count,
            eager_resolved,
            eager_missing,
            delay_resolved,
            delay_missing,
        });
    }

    Ok(LaunchPlan {
        entry_executable: entry_vfs_path,
        entry_module_name: entry_canon,
        dll_main_init_order,
        module_load_order,
        broken_cycles: init_order.broken_cycles,
        modules,
        total_image_footprint,
        total_relocation_count,
        total_tls_callback_count,
        total_runtime_function_count,
        eager_resolved_count,
        eager_missing_count,
        delay_resolved_count,
        delay_missing_count,
        missing_eager_imports,
        missing_delay_imports,
    })
}

fn record_pe_exports(
    canon: &str,
    pe: &PeImage,
    guest_exports: &mut HashMap<String, HashSet<ExportKey>>,
) {
    let entry = guest_exports.entry(canon.to_string()).or_default();
    if let Some(exp) = &pe.exports {
        for sym in &exp.symbols {
            if let Some(name) = &sym.name {
                entry.insert(ExportKey::Name(name.clone()));
            }
            if let Ok(ord) = u16::try_from(sym.ordinal) {
                entry.insert(ExportKey::Ordinal(ord));
            }
        }
    }
}

fn tally_import_slice(
    importer: &str,
    modules: &[ImportModule],
    base_exports: &ExportRegistry,
    guest_exports: &HashMap<String, HashSet<ExportKey>>,
    missing_out: &mut Vec<(String, String, String)>,
) -> (usize, usize) {
    let mut resolved = 0usize;
    let mut missing = 0usize;
    for imp in modules {
        let dep_canon = normalize_module_name(file_name_part(&imp.name));
        let guest_set = guest_exports.get(&dep_canon);
        for entry in &imp.entries {
            let key = match &entry.symbol {
                ImportSymbol::Name { name, .. } => ExportKey::Name(name.clone()),
                ImportSymbol::Ordinal(ord) => ExportKey::Ordinal(*ord),
            };
            if base_exports.resolve(&imp.name, &entry.symbol).is_some()
                || guest_set.is_some_and(|set| set.contains(&key))
            {
                resolved += 1;
            } else {
                missing += 1;
                missing_out.push((
                    importer.to_string(),
                    imp.name.clone(),
                    entry.symbol.display_name(),
                ));
            }
        }
    }
    (resolved, missing)
}
