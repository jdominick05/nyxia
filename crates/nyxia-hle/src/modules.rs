//! Clean-room multi-module PE32+ loader, recursive DLL dependency resolver,
//! export forwarder resolver, and `DllMain` / static TLS lifecycle manager.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use nyxia_os::HostMemory;
use nyxia_vfs::{TitleVfs, VfsError, normalize_path};

use crate::error::{HleError, HleResult};
use crate::exports::{ExportKey, ExportRegistry, normalize_module_name};
use crate::kernel::translate_guest_path;
use crate::loader::{LoadOptions, LoadedImage, PeLoader};
use crate::pe::{ExportSymbol, ImportSymbol, PeImage};
use crate::tls::{DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, DLL_THREAD_ATTACH, DLL_THREAD_DETACH};

const MAX_FORWARDER_DEPTH: usize = 16;

#[derive(Debug)]
struct LoadedModuleRecord {
    canonical_name: String,
    image: Arc<LoadedImage>,
    ref_count: usize,
    is_dll: bool,
    attached: bool,
    attaching: bool,
}

#[derive(Debug)]
struct ModuleManagerState {
    base_exports: ExportRegistry,
    combined_exports: ExportRegistry,
    modules: HashMap<String, LoadedModuleRecord>,
    load_order: Vec<String>,
    primary_module: Option<String>,
    search_dirs: Vec<String>,
    default_options: LoadOptions,
}

/// Thread-safe multi-module PE32+ loader and runtime module registry.
///
/// Manages recursive guest DLL dependency loading out of [`TitleVfs`],
/// export/forwarder resolution, `DllMain` and static TLS callback dispatch,
/// and dynamic `LoadLibrary` / `GetModuleHandle` / `GetProcAddress` / `FreeLibrary`.
#[derive(Debug)]
pub struct ModuleManager {
    state: Mutex<ModuleManagerState>,
}

impl ModuleManager {
    /// Create a new [`ModuleManager`] seeded with host HLE `base_exports`.
    #[must_use]
    pub fn new(base_exports: ExportRegistry, default_options: LoadOptions) -> Self {
        Self {
            state: Mutex::new(ModuleManagerState {
                combined_exports: base_exports.clone(),
                base_exports,
                modules: HashMap::new(),
                load_order: Vec::new(),
                primary_module: None,
                search_dirs: Vec::new(),
                default_options,
            }),
        }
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

    /// Look up a loaded module's [`LoadedImage`] by module name (case-insensitive, `.dll` optional).
    #[must_use]
    pub fn get_image(&self, module_name: &str) -> Option<Arc<LoadedImage>> {
        let key = normalize_module_name(file_name_part(module_name));
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.modules.get(&key).map(|rec| Arc::clone(&rec.image))
    }

    /// Look up a loaded module's base address (`HMODULE`) by name.
    #[must_use]
    pub fn get_module_handle(&self, module_name: Option<&str>) -> Option<usize> {
        match module_name {
            None => self.primary_module_base(),
            Some(name) => self.get_image(name).map(|img| img.base()),
        }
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

    /// Return module canonical names in topological load order.
    #[must_use]
    pub fn load_order(&self) -> Vec<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .load_order
            .clone()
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

    /// Resolve an exported symbol from the loaded module at `hmodule`.
    #[must_use]
    pub fn get_proc_address(&self, hmodule: usize, symbol: &ImportSymbol) -> Option<usize> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let rec = guard.modules.values().find(|r| r.image.base() == hmodule)?;
        guard.combined_exports.resolve(&rec.canonical_name, symbol)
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
        let search_dirs = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.search_dirs.clone()
        };
        let opts = options.unwrap_or_else(|| {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .default_options
        });

        let mut stack = Vec::new();
        let mut newly_loaded = Vec::new();
        let root_image = self.load_recursive(
            vfs,
            memory,
            guest_path_or_name,
            None,
            &search_dirs,
            opts,
            true,
            &mut stack,
            &mut newly_loaded,
        )?;

        // Run static TLS callbacks and DllMain(DLL_PROCESS_ATTACH) in topological order
        // outside the module lock so callbacks may call LoadLibrary/GetModuleHandle/TlsAlloc.
        for (canonical, image, is_dll) in newly_loaded {
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(rec) = guard.modules.get_mut(&canonical) else {
                    continue;
                };
                if rec.attached || rec.attaching {
                    continue;
                }
                rec.attaching = true;
            }

            // SAFETY: caller guarantees mapped TLS callbacks and DllMain are valid Win64 code.
            let attach_res = unsafe {
                image.run_tls_callbacks(DLL_PROCESS_ATTACH)?;
                if is_dll {
                    image.call_dll_main(DLL_PROCESS_ATTACH, 0)
                } else {
                    Ok(true)
                }
            };

            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rec) = guard.modules.get_mut(&canonical) {
                rec.attaching = false;
                if matches!(attach_res, Ok(true)) {
                    rec.attached = true;
                }
            }

            if !attach_res? {
                return Err(HleError::InvalidPe(format!(
                    "DllMain(DLL_PROCESS_ATTACH) returned FALSE for '{canonical}'"
                )));
            }
        }

        Ok(root_image)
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
            if let Some(existing) = guard.modules.get_mut(&canonical) {
                existing.ref_count = existing.ref_count.saturating_add(1);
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

        // Recursively load any guest DLL dependencies not fully satisfied by host HLE exports.
        for imp in &pe.imports {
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
                );
                if let Err(err) = res {
                    loading_stack.pop();
                    return Err(err);
                }
            }
        }

        loading_stack.pop();

        // Map this image using the current combined export registry (host + all loaded dependencies).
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

        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if is_root_request && guard.primary_module.is_none() && !is_dll {
                guard.primary_module = Some(canonical.clone());
            }
            guard.modules.insert(
                canonical.clone(),
                LoadedModuleRecord {
                    canonical_name: canonical.clone(),
                    image: Arc::clone(&image),
                    ref_count: 1,
                    is_dll,
                    attached: false,
                    attaching: false,
                },
            );
            guard.load_order.push(canonical.clone());
            rebuild_combined_exports(&mut guard)?;
        }

        newly_loaded.push((canonical, Arc::clone(&image), is_dll));
        Ok(image)
    }

    /// Decrement the reference count of `hmodule` (`FreeLibrary`), unloading and calling
    /// `DLL_PROCESS_DETACH` when it reaches zero.
    ///
    /// Returns `Ok(true)` if `hmodule` was found, or `Ok(false)` if unknown.
    ///
    /// # Safety
    ///
    /// If the module is unloaded, its TLS callbacks and `DllMain` must be valid Win64 code.
    pub unsafe fn free_library(&self, hmodule: usize) -> HleResult<bool> {
        let removed = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let target_key = guard
                .modules
                .iter()
                .find(|(_, rec)| rec.image.base() == hmodule)
                .map(|(k, _)| k.clone());
            let Some(key) = target_key else {
                return Ok(false);
            };
            let should_unload = {
                let rec = guard.modules.get_mut(&key).expect("key exists");
                rec.ref_count = rec.ref_count.saturating_sub(1);
                rec.ref_count == 0
            };
            if !should_unload {
                return Ok(true);
            }
            let rec = guard.modules.remove(&key).expect("key exists");
            guard.load_order.retain(|name| name != &key);
            if guard.primary_module.as_deref() == Some(key.as_str()) {
                guard.primary_module = None;
            }
            rebuild_combined_exports(&mut guard)?;
            Some(rec)
        };

        if let Some(rec) = removed {
            if rec.attached {
                // SAFETY: caller guarantees mapped TLS callbacks and DllMain are valid Win64 code.
                unsafe {
                    let _ = rec.image.run_tls_callbacks(DLL_PROCESS_DETACH);
                    if rec.is_dll {
                        let _ = rec.image.call_dll_main(DLL_PROCESS_DETACH, 0);
                    }
                }
            }
            drop(rec.image);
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
        let records = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::with_capacity(guard.load_order.len());
            let order: Vec<String> = guard.load_order.drain(..).rev().collect();
            for name in order {
                if let Some(rec) = guard.modules.remove(&name) {
                    out.push(rec);
                }
            }
            guard.primary_module = None;
            guard.combined_exports = guard.base_exports.clone();
            out
        };

        for rec in records {
            if rec.attached {
                // SAFETY: caller guarantees mapped TLS callbacks and DllMain are valid Win64 code.
                unsafe {
                    let _ = rec.image.run_tls_callbacks(DLL_PROCESS_DETACH);
                    if rec.is_dll {
                        let _ = rec.image.call_dll_main(DLL_PROCESS_DETACH, 0);
                    }
                }
            }
            drop(rec.image);
        }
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
