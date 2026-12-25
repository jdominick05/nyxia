//! Headless PE32+ import audit, dry-run `LaunchPlan`, and staged live `--boot-probe` CLI helpers.

mod frames;
mod probe;
mod summary;
mod veh;
mod vfs;

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;
use nyxia_hle::ExportRegistry;
use nyxia_vfs::SzvdReader;

#[allow(unused_imports)]
pub(crate) use frames::{
    FirstFrameDumpOutcome, FirstFrameDumper, FirstNonBlackFrameDumpOutcome,
    FirstNonBlackFrameDumper, FrameAtDumpOutcome, LateFrameDumpOutcome, LateFrameDumper,
};
#[allow(unused_imports)]
pub(crate) use probe::{
    BootProbeCliOptions, run_boot_probe, run_boot_probe_cli, run_boot_probe_with_facts,
};
#[allow(unused_imports)]
pub(crate) use summary::{
    BootProbeFacts, fault_exception_name, format_worker_fault_line, fssm_summary_delta,
    host_resources_summary_from_stats, milestones_summary_from_snapshot,
    thread_summary_has_live_threads, upload_flush_summary_from_snapshot,
};
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) use veh::{DiagnosticVehGuard, snapshot_fault_counts};
pub(crate) use vfs::{
    collect_search_dirs, collect_vfs_files_sorted, format_launch_plan, parent_dir,
    resolve_entry_executable,
};

/// Execution stage for `--boot-probe`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BootStage {
    /// Map all modules, apply relocations and eager/delay IATs, and verify .pdata spans without running guest code.
    Map,
    /// Map modules and execute static TLS callbacks and DllMain(DLL_PROCESS_ATTACH) / DLL_PROCESS_DETACH.
    Init,
    /// Run the init stage and invoke the guest entry point on a timeout-bounded worker thread.
    Entry,
}

impl BootStage {
    /// Return the exact lowercase stage token used in JSON and `[nyxia-boot]` stdout lines.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BootStage::Map => "map",
            BootStage::Init => "init",
            BootStage::Entry => "entry",
        }
    }
}

/// Build the full HLE [`ExportRegistry`] covering kernel/CRT and D3D12 exports.
pub(crate) fn build_full_hle_registry() -> ExportRegistry {
    let mut registry = ExportRegistry::new();
    nyxia_hle::register_kernel_exports(&mut registry);
    for &(module, symbol, addr) in nyxia_d3d12::d3d12_export_table() {
        registry.register_fn(module, symbol, addr);
    }
    registry
}

/// Audit PE32+ imports for a raw `.exe`/`.dll` file or a `.szvd` virtual disk.
pub(crate) fn run_audit_imports(path: &Path) -> Result<String> {
    let registry = build_full_hle_registry();
    let is_szvd = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("szvd"));
    if is_szvd {
        let vfs = SzvdReader::open(path)
            .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?;
        let audit = nyxia_hle::audit_vfs_imports(&vfs, &registry)
            .map_err(|e| anyhow::anyhow!("audit .szvd '{}': {e}", path.display()))?;
        let mut out = String::new();
        let _ = writeln!(out, "SZVD Import Audit: {}", path.display());
        out.push_str(&audit.format_report());
        let missing = audit.deduplicated_missing_symbols();
        out.push_str("\nDeduplicated Missing Symbols:\n");
        if missing.is_empty() {
            out.push_str("  None (0 missing)\n");
        } else {
            for ((dll, symbol), count) in missing {
                let _ = writeln!(out, "  {dll}!{symbol} (x{count})");
            }
        }
        Ok(out)
    } else {
        let bytes = std::fs::read(path)
            .map_err(|e| anyhow::anyhow!("read PE '{}': {e}", path.display()))?;
        let label = path.display().to_string();
        let audit = nyxia_hle::audit_pe_imports_with_registry(&bytes, &registry, Some(&label))
            .map_err(|e| anyhow::anyhow!("audit PE '{}': {e}", path.display()))?;
        Ok(audit.format_report())
    }
}

/// Run a dry-run PE32+ loader readiness plan (`LaunchPlan`) on a `.szvd` archive.
pub(crate) fn run_dry_run_boot(path: &Path, entry_override: Option<&str>) -> Result<String> {
    let vfs = SzvdReader::open(path)
        .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?;
    let all_files = collect_vfs_files_sorted(&vfs)?;
    let entry_path = resolve_entry_executable(&vfs, &all_files, entry_override)?;
    let search_dirs = collect_search_dirs(&entry_path);
    let registry = build_full_hle_registry();
    let plan = nyxia_hle::dry_run_load_plan_from_vfs(&vfs, &entry_path, &registry, &search_dirs)
        .map_err(|e| {
            anyhow::anyhow!(
                "dry-run boot '{}' (entry '{entry_path}'): {e}",
                path.display()
            )
        })?;
    Ok(format_launch_plan(&plan))
}

#[cfg(test)]
mod tests;
