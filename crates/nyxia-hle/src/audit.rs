//! Reusable clean-room PE32+ import auditor for raw PE images and [`TitleVfs`] / `.szvd` archives.

use std::collections::{BTreeMap, HashMap, HashSet};

use nyxia_vfs::{TitleVfs, VfsNodeKind};

use crate::error::HleResult;
use crate::exports::{ExportKey, ExportRegistry, normalize_module_name};
use crate::kernel::register_kernel_exports;
use crate::pe::{ImportModule, ImportSymbol, PeImage};

/// Resolution status for one imported symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolAuditStatus {
    /// Resolved by host HLE [`ExportRegistry`] (with canonical target module name).
    ResolvedHle { target_module: String },
    /// Resolved by a sibling PE32+ DLL bundled in the same VFS/archive.
    ResolvedSiblingDll { target_module: String },
    /// Missing from both host HLE and bundled sibling DLLs.
    Missing,
}

/// Audit record for a single imported symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedSymbolAudit {
    /// Human-readable symbol name (e.g. `"CreateFileW"` or `"Ordinal(#42)"`).
    pub symbol: String,
    /// Whether this entry was imported by ordinal.
    pub is_ordinal: bool,
    /// Resolution outcome.
    pub status: SymbolAuditStatus,
}

impl ImportedSymbolAudit {
    /// Returns `true` if the symbol resolved against HLE or a sibling DLL.
    #[must_use]
    pub const fn is_resolved(&self) -> bool {
        !matches!(self.status, SymbolAuditStatus::Missing)
    }
}

/// Audit summary for one imported DLL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DllImportAudit {
    /// Raw imported DLL name from the PE import table.
    pub dll_name: String,
    /// Normalized DLL name (lowercase, `.dll` stripped).
    pub normalized_name: String,
    /// API-Set / alias redirection target, if applicable.
    pub redirected_to: Option<String>,
    /// Whether a bundled sibling DLL matched this module.
    pub bundled_sibling: bool,
    /// Whether this DLL was declared in `DataDirectory[13]` (delay-load imports).
    pub is_delay_load: bool,
    /// Per-symbol audit entries.
    pub symbols: Vec<ImportedSymbolAudit>,
    /// Count of resolved symbols in this DLL.
    pub resolved_count: usize,
    /// Count of missing symbols in this DLL.
    pub missing_count: usize,
}

/// Structured import audit report for a single PE32+ image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeImportAudit {
    /// Optional VFS/file path label for the audited image.
    pub image_path: Option<String>,
    /// Per-DLL import audit groups, in import-table order.
    pub dlls: Vec<DllImportAudit>,
    /// Total imported symbol count across all DLLs.
    pub total_imports: usize,
    /// Total resolved symbol count.
    pub resolved_count: usize,
    /// Total missing symbol count.
    pub missing_count: usize,
}

impl PeImportAudit {
    /// Number of delay-load DLL descriptors included in [`Self::dlls`].
    #[must_use]
    pub fn delay_dll_count(&self) -> usize {
        self.dlls.iter().filter(|d| d.is_delay_load).count()
    }

    /// Iterate over eager (IAT) DLL import groups.
    pub fn eager_dlls(&self) -> impl Iterator<Item = &DllImportAudit> {
        self.dlls.iter().filter(|d| !d.is_delay_load)
    }

    /// Iterate over delay-load (`DataDirectory[13]`) DLL import groups.
    pub fn delay_dlls(&self) -> impl Iterator<Item = &DllImportAudit> {
        self.dlls.iter().filter(|d| d.is_delay_load)
    }

    /// Format a human-readable, grouped diagnostic summary.
    #[must_use]
    pub fn format_report(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        if let Some(path) = &self.image_path {
            let _ = writeln!(out, "PE32+ Import Audit: {path}");
        } else {
            let _ = writeln!(out, "PE32+ Import Audit:");
        }
        let delay_count = self.delay_dll_count();
        if delay_count > 0 {
            let _ = writeln!(
                out,
                "Summary: {} DLL(s) ({delay_count} delay-load), {} total import(s), {} resolved, {} missing",
                self.dlls.len(),
                self.total_imports,
                self.resolved_count,
                self.missing_count
            );
        } else {
            let _ = writeln!(
                out,
                "Summary: {} DLL(s), {} total import(s), {} resolved, {} missing",
                self.dlls.len(),
                self.total_imports,
                self.resolved_count,
                self.missing_count
            );
        }
        for dll in &self.dlls {
            let mut label = dll.dll_name.clone();
            if dll.is_delay_load {
                label.push_str(" [delay-load]");
            }
            if let Some(target) = &dll.redirected_to {
                let _ = write!(label, " -> {target}");
            } else if dll.bundled_sibling {
                label.push_str(" [bundled sibling]");
            }
            let _ = writeln!(
                out,
                "  {label}: {}/{} resolved ({} missing)",
                dll.resolved_count,
                dll.symbols.len(),
                dll.missing_count
            );
            for sym in &dll.symbols {
                if !sym.is_resolved() {
                    if dll.is_delay_load {
                        let _ = writeln!(out, "    [MISSING] {} (delay-load)", sym.symbol);
                    } else {
                        let _ = writeln!(out, "    [MISSING] {}", sym.symbol);
                    }
                }
            }
        }
        out
    }
}

impl std::fmt::Display for PeImportAudit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.format_report())
    }
}

/// Structured import audit report for an entire [`TitleVfs`] / `.szvd` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsImportAudit {
    /// Bundled sibling DLLs discovered inside the VFS (`normalized_name -> vfs_path`).
    pub sibling_dlls: BTreeMap<String, String>,
    /// Per-executable PE32+ import audit reports.
    pub executables: Vec<PeImportAudit>,
    /// Per-bundled-sibling-DLL PE32+ import audit reports (eager + delay-load).
    pub sibling_dll_audits: Vec<PeImportAudit>,
    /// Files (`.dll` or `.exe`) that could not be read or parsed (`(vfs_path, error)`).
    pub skipped_files: Vec<(String, String)>,
}

impl VfsImportAudit {
    /// Total resolved imports across all executables and bundled sibling DLLs.
    #[must_use]
    pub fn total_resolved(&self) -> usize {
        self.executables
            .iter()
            .chain(self.sibling_dll_audits.iter())
            .map(|a| a.resolved_count)
            .sum()
    }

    /// Total missing imports across all executables and bundled sibling DLLs.
    #[must_use]
    pub fn total_missing(&self) -> usize {
        self.executables
            .iter()
            .chain(self.sibling_dll_audits.iter())
            .map(|a| a.missing_count)
            .sum()
    }

    /// Deduplicated map of `(normalized_dll, symbol_name) -> occurrence_count` for all
    /// missing imports across executables and bundled sibling DLLs.
    #[must_use]
    pub fn deduplicated_missing_symbols(&self) -> BTreeMap<(String, String), usize> {
        let mut counts = BTreeMap::new();
        for audit in self
            .executables
            .iter()
            .chain(self.sibling_dll_audits.iter())
        {
            for dll in &audit.dlls {
                for sym in &dll.symbols {
                    if !sym.is_resolved() {
                        *counts
                            .entry((dll.normalized_name.clone(), sym.symbol.clone()))
                            .or_insert(0) += 1;
                    }
                }
            }
        }
        counts
    }

    /// Format a combined human-readable report covering executables and bundled sibling DLLs.
    #[must_use]
    pub fn format_report(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "VFS Import Audit: {} executable(s), {} bundled sibling DLL(s), {} total resolved, {} total missing",
            self.executables.len(),
            self.sibling_dlls.len(),
            self.total_resolved(),
            self.total_missing()
        );
        for exe in &self.executables {
            out.push_str(&exe.format_report());
        }
        for dll in &self.sibling_dll_audits {
            out.push_str(&dll.format_report());
        }
        for (path, err) in &self.skipped_files {
            let _ = writeln!(out, "Skipped '{path}': {err}");
        }
        out
    }
}

impl std::fmt::Display for VfsImportAudit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.format_report())
    }
}

/// Audit a raw PE32+ image against the built-in clean-room kernel/CRT [`ExportRegistry`].
pub fn audit_pe_imports(pe_bytes: &[u8]) -> HleResult<PeImportAudit> {
    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);
    audit_pe_imports_with_registry(pe_bytes, &registry, None)
}

/// Audit a raw PE32+ image against a caller-supplied [`ExportRegistry`].
pub fn audit_pe_imports_with_registry(
    pe_bytes: &[u8],
    registry: &ExportRegistry,
    image_path: Option<&str>,
) -> HleResult<PeImportAudit> {
    let pe = PeImage::parse(pe_bytes)?;
    let empty_siblings = HashMap::new();
    Ok(audit_parsed_pe(&pe, registry, &empty_siblings, image_path))
}

/// Audit all `.exe` entrypoints inside a [`TitleVfs`] (such as a mounted `.szvd`),
/// indexing all bundled `.dll` exports so sibling DLLs are recognized as resolved.
pub fn audit_vfs_imports(
    vfs: &dyn TitleVfs,
    registry: &ExportRegistry,
) -> HleResult<VfsImportAudit> {
    let mut all_files = Vec::new();
    collect_vfs_files(vfs, "", &mut all_files)?;

    let mut sibling_dlls = BTreeMap::new();
    let mut sibling_exports: HashMap<String, HashSet<ExportKey>> = HashMap::new();
    let mut parsed_dlls: Vec<(String, PeImage)> = Vec::new();
    let mut exe_paths = Vec::new();
    let mut skipped_files = Vec::new();

    for path in all_files {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".dll") {
            match read_vfs_all(vfs, &path).and_then(|bytes| PeImage::parse(&bytes)) {
                Ok(pe) => {
                    let file_name = path.rsplit('/').next().unwrap_or(&path);
                    let norm = normalize_module_name(file_name);
                    sibling_dlls
                        .entry(norm.clone())
                        .or_insert_with(|| path.clone());
                    let keys = sibling_exports.entry(norm).or_default();
                    if let Some(exp) = &pe.exports {
                        for sym in &exp.symbols {
                            if let Some(name) = &sym.name {
                                keys.insert(ExportKey::Name(name.clone()));
                            }
                            if let Ok(ord) = u16::try_from(sym.ordinal) {
                                keys.insert(ExportKey::Ordinal(ord));
                            }
                        }
                    }
                    parsed_dlls.push((path, pe));
                }
                Err(err) => {
                    skipped_files.push((path, err.to_string()));
                }
            }
        } else if lower.ends_with(".exe") {
            exe_paths.push(path);
        }
    }

    let mut executables = Vec::with_capacity(exe_paths.len());
    for exe_path in exe_paths {
        match read_vfs_all(vfs, &exe_path).and_then(|bytes| {
            let pe = PeImage::parse(&bytes)?;
            Ok(audit_parsed_pe(
                &pe,
                registry,
                &sibling_exports,
                Some(&exe_path),
            ))
        }) {
            Ok(audit) => executables.push(audit),
            Err(err) => skipped_files.push((exe_path, err.to_string())),
        }
    }

    let mut sibling_dll_audits = Vec::with_capacity(parsed_dlls.len());
    for (dll_path, pe) in parsed_dlls {
        sibling_dll_audits.push(audit_parsed_pe(
            &pe,
            registry,
            &sibling_exports,
            Some(&dll_path),
        ));
    }

    Ok(VfsImportAudit {
        sibling_dlls,
        executables,
        sibling_dll_audits,
        skipped_files,
    })
}

fn audit_parsed_pe(
    pe: &PeImage,
    registry: &ExportRegistry,
    sibling_exports: &HashMap<String, HashSet<ExportKey>>,
    image_path: Option<&str>,
) -> PeImportAudit {
    let mut dlls = Vec::with_capacity(pe.imports.len() + pe.delay_imports.len());
    let mut total_imports = 0usize;
    let mut total_resolved = 0usize;
    let mut total_missing = 0usize;

    for (modules, is_delay_load) in [(&pe.imports, false), (&pe.delay_imports, true)] {
        audit_import_modules(
            modules,
            is_delay_load,
            registry,
            sibling_exports,
            &mut dlls,
            &mut total_imports,
            &mut total_resolved,
            &mut total_missing,
        );
    }

    PeImportAudit {
        image_path: image_path.map(ToOwned::to_owned),
        dlls,
        total_imports,
        resolved_count: total_resolved,
        missing_count: total_missing,
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_import_modules(
    modules: &[ImportModule],
    is_delay_load: bool,
    registry: &ExportRegistry,
    sibling_exports: &HashMap<String, HashSet<ExportKey>>,
    dlls: &mut Vec<DllImportAudit>,
    total_imports: &mut usize,
    total_resolved: &mut usize,
    total_missing: &mut usize,
) {
    for module in modules {
        let norm = normalize_module_name(&module.name);
        let redirected_to = registry.redirect_target_hint(&module.name);
        let sibling_set = sibling_exports.get(&norm);
        let bundled_sibling = sibling_set.is_some();

        let mut symbols = Vec::with_capacity(module.entries.len());
        let mut resolved_count = 0usize;
        let mut missing_count = 0usize;

        for entry in &module.entries {
            *total_imports += 1;
            let is_ordinal = matches!(entry.symbol, ImportSymbol::Ordinal(_));
            let key = match &entry.symbol {
                ImportSymbol::Name { name, .. } => ExportKey::Name(name.clone()),
                ImportSymbol::Ordinal(ord) => ExportKey::Ordinal(*ord),
            };

            let status = if let Some((target_module, _)) =
                registry.resolve_with_target(&module.name, &entry.symbol)
            {
                resolved_count += 1;
                *total_resolved += 1;
                SymbolAuditStatus::ResolvedHle { target_module }
            } else if sibling_set.is_some_and(|set| set.contains(&key)) {
                resolved_count += 1;
                *total_resolved += 1;
                SymbolAuditStatus::ResolvedSiblingDll {
                    target_module: norm.clone(),
                }
            } else {
                missing_count += 1;
                *total_missing += 1;
                SymbolAuditStatus::Missing
            };

            symbols.push(ImportedSymbolAudit {
                symbol: entry.symbol.display_name(),
                is_ordinal,
                status,
            });
        }

        dlls.push(DllImportAudit {
            dll_name: module.name.clone(),
            normalized_name: norm,
            redirected_to,
            bundled_sibling,
            is_delay_load,
            symbols,
            resolved_count,
            missing_count,
        });
    }
}

fn collect_vfs_files(vfs: &dyn TitleVfs, dir: &str, out: &mut Vec<String>) -> HleResult<()> {
    for entry in vfs.read_dir(dir)? {
        let child = if dir.is_empty() {
            entry.name.clone()
        } else {
            format!("{dir}/{}", entry.name)
        };
        match entry.kind {
            VfsNodeKind::Directory => collect_vfs_files(vfs, &child, out)?,
            VfsNodeKind::File => out.push(child),
        }
    }
    Ok(())
}

fn read_vfs_all(vfs: &dyn TitleVfs, path: &str) -> HleResult<Vec<u8>> {
    let handle = vfs.open(path)?;
    let size = usize::try_from(handle.size()).unwrap_or(0);
    let mut buf = vec![0u8; size];
    let mut offset = 0usize;
    while offset < size {
        let n = vfs.read_at(&handle, offset as u64, &mut buf[offset..])?;
        if n == 0 {
            break;
        }
        offset += n;
    }
    buf.truncate(offset);
    Ok(buf)
}
