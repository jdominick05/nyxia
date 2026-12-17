//! Headless PE32+ import audit and dry-run `LaunchPlan` CLI helpers.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Result, bail};
use nyxia_hle::{ExportRegistry, LaunchPlan};
use nyxia_vfs::{SzvdReader, TitleVfs, VfsNodeKind, normalize_path};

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
    let search_dirs = collect_search_dirs(&entry_path, &all_files);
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

/// Format a [`LaunchPlan`] into a structured human-readable report.
pub(crate) fn format_launch_plan(plan: &LaunchPlan) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Dry-Run LaunchPlan:");
    let _ = writeln!(
        out,
        "Entry Executable: {} ({})",
        plan.entry_executable, plan.entry_module_name
    );

    let eager_status = if plan.is_ready() {
        "READY (all eager imports resolved)".to_string()
    } else {
        format!(
            "BLOCKED ({} missing eager import(s))",
            plan.eager_missing_count
        )
    };
    let delay_status = if plan.delay_missing_count == 0 {
        "fully resolved".to_string()
    } else {
        format!("{} missing delay-load import(s)", plan.delay_missing_count)
    };
    let _ = writeln!(out, "Status: {eager_status}; delay-load: {delay_status}");

    let footprint_mib = plan.total_image_footprint as f64 / (1024.0 * 1024.0);
    let _ = writeln!(
        out,
        "Eager Closure Totals: {} module(s) ({} total planned), {} bytes ({footprint_mib:.2} MiB) image footprint, {} reloc(s), {} TLS callback(s), {} .pdata entry(s)",
        plan.module_load_order.len(),
        plan.modules.len(),
        plan.total_image_footprint,
        plan.total_relocation_count,
        plan.total_tls_callback_count,
        plan.total_runtime_function_count,
    );
    let _ = writeln!(
        out,
        "Import Totals: eager {}/{} resolved ({} missing), delay-load {}/{} resolved ({} missing)",
        plan.eager_resolved_count,
        plan.eager_resolved_count + plan.eager_missing_count,
        plan.eager_missing_count,
        plan.delay_resolved_count,
        plan.delay_resolved_count + plan.delay_missing_count,
        plan.delay_missing_count,
    );

    if plan.dll_main_init_order.is_empty() {
        out.push_str("DllMain Init Order: (none)\n");
    } else {
        let _ = writeln!(
            out,
            "DllMain Init Order: {}",
            plan.dll_main_init_order.join(" -> ")
        );
    }

    if !plan.broken_cycles.is_empty() {
        out.push_str("Broken Dependency Cycles:\n");
        for (dep, target) in &plan.broken_cycles {
            let _ = writeln!(out, "  {dep} -> {target}");
        }
    }

    let eager_set: BTreeSet<&str> = plan.module_load_order.iter().map(String::as_str).collect();
    out.push_str("Modules:\n");
    for m in &plan.modules {
        let kind = if !m.is_dll {
            "exe"
        } else if eager_set.contains(m.canonical_name.as_str()) {
            "dll"
        } else {
            "dll [delay-only]"
        };
        let _ = writeln!(
            out,
            "  {} [{kind}] ({}) - size={} B, relocs={}, tls={}, pdata={}, eager={}/{} ({} missing), delay={}/{} ({} missing)",
            m.canonical_name,
            m.vfs_path,
            m.image_size,
            m.relocation_count,
            m.tls_callback_count,
            m.runtime_function_count,
            m.eager_resolved,
            m.eager_resolved + m.eager_missing,
            m.eager_missing,
            m.delay_resolved,
            m.delay_resolved + m.delay_missing,
            m.delay_missing,
        );
    }

    if !plan.missing_eager_imports.is_empty() {
        out.push_str("Missing Eager Imports:\n");
        for (importer, dll, symbol) in &plan.missing_eager_imports {
            let _ = writeln!(out, "  {importer}: {dll}!{symbol}");
        }
    }

    if !plan.missing_delay_imports.is_empty() {
        out.push_str("Missing Delay-Load Imports:\n");
        for (importer, dll, symbol) in &plan.missing_delay_imports {
            let _ = writeln!(out, "  {importer}: {dll}!{symbol}");
        }
    }

    out
}

fn collect_vfs_files_sorted(vfs: &dyn TitleVfs) -> Result<Vec<String>> {
    let mut files = Vec::new();
    let mut stack = vec![String::new()];
    while let Some(dir) = stack.pop() {
        let mut entries = vfs
            .read_dir(&dir)
            .map_err(|e| anyhow::anyhow!("read VFS directory '{dir}': {e}"))?;
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        for entry in entries {
            match entry.kind {
                VfsNodeKind::Directory => stack.push(entry.path),
                VfsNodeKind::File => files.push(entry.path),
            }
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn read_vfs_text(vfs: &dyn TitleVfs, path: &str) -> Result<String> {
    let handle = vfs
        .open(path)
        .map_err(|e| anyhow::anyhow!("open VFS file '{path}': {e}"))?;
    let total = usize::try_from(handle.size())
        .map_err(|_| anyhow::anyhow!("VFS file '{path}' too large"))?;
    let mut buf = vec![0u8; total];
    let mut offset = 0usize;
    while offset < total {
        let n = vfs
            .read_at(&handle, offset as u64, &mut buf[offset..])
            .map_err(|e| anyhow::anyhow!("read VFS file '{path}': {e}"))?;
        if n == 0 {
            break;
        }
        offset += n;
    }
    buf.truncate(offset);
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn resolve_entry_executable(
    vfs: &dyn TitleVfs,
    all_files: &[String],
    entry_override: Option<&str>,
) -> Result<String> {
    if let Some(raw) = entry_override {
        let trimmed = raw.trim().trim_start_matches(['/', '\\']);
        if trimmed.is_empty() {
            bail!("--entry path must not be empty");
        }
        return normalize_path(trimmed)
            .map_err(|e| anyhow::anyhow!("invalid --entry path '{raw}': {e}"));
    }

    // Search for MicrosoftGame.config (prefer shallowest path, then lexicographical).
    let mut config_paths: Vec<&String> = all_files
        .iter()
        .filter(|p| {
            let file_name = p.rsplit('/').next().unwrap_or(p);
            file_name.eq_ignore_ascii_case("MicrosoftGame.config")
        })
        .collect();
    config_paths.sort_by_key(|p| (p.matches('/').count(), p.as_str()));

    for cfg_path in config_paths {
        if let Ok(xml) = read_vfs_text(vfs, cfg_path)
            && let Some(exe_rel) = parse_microsoft_game_config_executable(&xml)
        {
            let candidate = join_relative_vfs_path(parent_dir(cfg_path), &exe_rel);
            if let Ok(norm) = normalize_path(&candidate)
                && vfs.stat(&norm).is_ok()
            {
                return Ok(norm);
            }
        }
    }

    // Fallback: first .exe discovered in deterministic sorted order.
    if let Some(first_exe) = all_files
        .iter()
        .find(|p| p.to_ascii_lowercase().ends_with(".exe"))
    {
        return Ok(first_exe.clone());
    }

    bail!("no .exe executable found in .szvd archive (pass --entry <VFS_PATH> explicitly)")
}

/// Parse `<Executable ... Name="..."/>` from `MicrosoftGame.config` without external XML crates.
fn parse_microsoft_game_config_executable(xml: &str) -> Option<String> {
    let lower = xml.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel_idx) = lower[search_from..].find("<executable") {
        let tag_start = search_from + rel_idx;
        let after_tag = tag_start + "<executable".len();
        let next_ch = xml.as_bytes().get(after_tag).copied();
        if !matches!(next_ch, Some(b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>')) {
            search_from = after_tag;
            continue;
        }
        let tag_end = xml[after_tag..].find('>')? + after_tag;
        let tag_body = &xml[after_tag..tag_end];
        if let Some(name_val) = extract_xml_attr(tag_body, "Name") {
            let cleaned = name_val.trim();
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
        search_from = tag_end + 1;
    }
    None
}

fn extract_xml_attr(attrs: &str, target_name: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let name = &attrs[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' {
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let val = &attrs[val_start..i];
            if i < bytes.len() {
                i += 1;
            }
            if name.eq_ignore_ascii_case(target_name) {
                return Some(val.to_string());
            }
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = &attrs[val_start..i];
            if name.eq_ignore_ascii_case(target_name) {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn parent_dir(path: &str) -> &str {
    path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("")
}

fn join_relative_vfs_path(base_dir: &str, rel: &str) -> String {
    let cleaned = rel
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string();
    if base_dir.is_empty() {
        cleaned
    } else {
        format!("{base_dir}/{cleaned}")
    }
}

fn collect_search_dirs(entry_path: &str, all_files: &[String]) -> Vec<String> {
    let mut dirs = Vec::new();
    let entry_dir = parent_dir(entry_path);
    if !entry_dir.is_empty() {
        dirs.push(entry_dir.to_string());
    }
    for file in all_files {
        if file.to_ascii_lowercase().ends_with(".dll") {
            let dir = parent_dir(file);
            if !dir.is_empty() && !dirs.iter().any(|d| d == dir) {
                dirs.push(dir.to_string());
            }
        }
    }
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_hle::pe::{
        IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXCEPTION,
        IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_FILE_DLL,
        IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE,
        IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
    };
    use nyxia_vfs::{SzvdOptions, SzvdWriter};

    /// Build a clean-room synthetic PE32+ image with optional exports, eager imports,
    /// delay-load imports, and `.pdata` `RUNTIME_FUNCTION` entries.
    fn build_synthetic_pe(
        is_dll: bool,
        exports: &[&str],
        eager_imports: &[(&str, &[&str])],
        delay_imports: &[(&str, &[&str])],
        pdata_count: usize,
    ) -> Vec<u8> {
        // Layout:
        // 0x0000..0x0200: DOS + NT headers + 2 section headers (.text @ RVA 0x1000, .rdata @ RVA 0x2000)
        // 0x0200..0x0400: .text (file 0x200, RVA 0x1000)
        // 0x0400..0x1400: .rdata (file 0x400, RVA 0x2000)
        let mut pe = vec![0u8; 0x1400];
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");

        let coff = 0x84;
        pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        pe[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
        pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        let chars = if is_dll {
            0x0022u16 | IMAGE_FILE_DLL
        } else {
            0x0022u16
        };
        pe[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

        let opt = 0x98;
        pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        pe[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes()); // ImageBase
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
        pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        let sec0 = opt + 240;
        pe[sec0..sec0 + 5].copy_from_slice(b".text");
        pe[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 36..sec0 + 40].copy_from_slice(
            &(0x0000_0020u32 | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ).to_le_bytes(),
        );

        let sec1 = sec0 + 40;
        pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
        pe[sec1 + 8..sec1 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[sec1 + 16..sec1 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec1 + 20..sec1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
        pe[sec1 + 36..sec1 + 40]
            .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

        // Helper to map RVA in .rdata (0x2000..0x3000) -> file offset (0x400..0x1400)
        let mut cursor = 0x400usize;
        let alloc = |cursor: &mut usize, size: usize| -> (usize, u32) {
            let align = (*cursor + 7) & !7;
            let file_off = align;
            let rva = 0x2000u32 + (file_off - 0x400) as u32;
            *cursor = file_off + size;
            (file_off, rva)
        };
        let dd_base = opt + 112;
        let set_dd = |pe: &mut [u8], idx: usize, rva: u32, size: u32| {
            let off = dd_base + idx * 8;
            pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        };

        // 1. Exports
        if !exports.is_empty() {
            let (dir_off, dir_rva) = alloc(&mut cursor, 40);
            let (eat_off, eat_rva) = alloc(&mut cursor, exports.len() * 4);
            let (npt_off, npt_rva) = alloc(&mut cursor, exports.len() * 4);
            let (ord_off, ord_rva) = alloc(&mut cursor, exports.len() * 2);
            let dll_name = b"sib.dll\0";
            let (name_off, name_rva) = alloc(&mut cursor, dll_name.len());
            pe[name_off..name_off + dll_name.len()].copy_from_slice(dll_name);

            pe[dir_off + 12..dir_off + 16].copy_from_slice(&name_rva.to_le_bytes());
            pe[dir_off + 16..dir_off + 20].copy_from_slice(&1u32.to_le_bytes()); // Base = 1
            pe[dir_off + 20..dir_off + 24].copy_from_slice(&(exports.len() as u32).to_le_bytes());
            pe[dir_off + 24..dir_off + 28].copy_from_slice(&(exports.len() as u32).to_le_bytes());
            pe[dir_off + 28..dir_off + 32].copy_from_slice(&eat_rva.to_le_bytes());
            pe[dir_off + 32..dir_off + 36].copy_from_slice(&npt_rva.to_le_bytes());
            pe[dir_off + 36..dir_off + 40].copy_from_slice(&ord_rva.to_le_bytes());

            for (i, sym) in exports.iter().enumerate() {
                let func_rva = 0x1000u32 + (i as u32) * 16;
                pe[eat_off + i * 4..eat_off + i * 4 + 4].copy_from_slice(&func_rva.to_le_bytes());
                let (s_off, s_rva) = alloc(&mut cursor, sym.len() + 1);
                pe[s_off..s_off + sym.len()].copy_from_slice(sym.as_bytes());
                pe[npt_off + i * 4..npt_off + i * 4 + 4].copy_from_slice(&s_rva.to_le_bytes());
                pe[ord_off + i * 2..ord_off + i * 2 + 2].copy_from_slice(&(i as u16).to_le_bytes());
            }
            set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_EXPORT, dir_rva, 40);
        }

        // 2. Eager imports
        if !eager_imports.is_empty() {
            let desc_bytes = (eager_imports.len() + 1) * 20;
            let (desc_off, desc_rva) = alloc(&mut cursor, desc_bytes);
            for (i, (dll, syms)) in eager_imports.iter().enumerate() {
                let (d_off, d_rva) = alloc(&mut cursor, dll.len() + 1);
                pe[d_off..d_off + dll.len()].copy_from_slice(dll.as_bytes());

                let (ilt_off, ilt_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                let (iat_off, iat_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                for (j, sym) in syms.iter().enumerate() {
                    let (hn_off, hn_rva) = alloc(&mut cursor, 2 + sym.len() + 1);
                    pe[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                    let entry = u64::from(hn_rva);
                    pe[ilt_off + j * 8..ilt_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                    pe[iat_off + j * 8..iat_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                }

                let ent = desc_off + i * 20;
                pe[ent..ent + 4].copy_from_slice(&ilt_rva.to_le_bytes());
                pe[ent + 12..ent + 16].copy_from_slice(&d_rva.to_le_bytes());
                pe[ent + 16..ent + 20].copy_from_slice(&iat_rva.to_le_bytes());
            }
            set_dd(
                &mut pe,
                IMAGE_DIRECTORY_ENTRY_IMPORT,
                desc_rva,
                desc_bytes as u32,
            );
        }

        // 3. Delay-load imports (IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT = 13, 32-byte descriptors)
        if !delay_imports.is_empty() {
            let desc_bytes = (delay_imports.len() + 1) * 32;
            let (desc_off, desc_rva) = alloc(&mut cursor, desc_bytes);
            for (i, (dll, syms)) in delay_imports.iter().enumerate() {
                let (d_off, d_rva) = alloc(&mut cursor, dll.len() + 1);
                pe[d_off..d_off + dll.len()].copy_from_slice(dll.as_bytes());

                let (int_off, int_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                let (_iat_off, iat_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                for (j, sym) in syms.iter().enumerate() {
                    let (hn_off, hn_rva) = alloc(&mut cursor, 2 + sym.len() + 1);
                    pe[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                    let entry = u64::from(hn_rva);
                    pe[int_off + j * 8..int_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                }

                let ent = desc_off + i * 32;
                pe[ent..ent + 4].copy_from_slice(&1u32.to_le_bytes()); // grAttrs = 1 (RVA-based)
                pe[ent + 4..ent + 8].copy_from_slice(&d_rva.to_le_bytes());
                pe[ent + 12..ent + 16].copy_from_slice(&iat_rva.to_le_bytes());
                pe[ent + 16..ent + 20].copy_from_slice(&int_rva.to_le_bytes());
            }
            set_dd(
                &mut pe,
                IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
                desc_rva,
                desc_bytes as u32,
            );
        }

        // 4. .pdata RUNTIME_FUNCTION entries (12 bytes each: BeginAddress, EndAddress, UnwindInfo)
        if pdata_count > 0 {
            let pdata_bytes = pdata_count * 12;
            let (p_off, p_rva) = alloc(&mut cursor, pdata_bytes);
            for i in 0..pdata_count {
                let off = p_off + i * 12;
                let begin = 0x1000u32 + (i as u32) * 16;
                let end = begin + 12;
                pe[off..off + 4].copy_from_slice(&begin.to_le_bytes());
                pe[off + 4..off + 8].copy_from_slice(&end.to_le_bytes());
                pe[off + 8..off + 12].copy_from_slice(&0x2000u32.to_le_bytes());
            }
            set_dd(
                &mut pe,
                IMAGE_DIRECTORY_ENTRY_EXCEPTION,
                p_rva,
                pdata_bytes as u32,
            );
        }

        pe
    }

    #[test]
    fn parse_microsoft_game_config_handles_quotes_and_case() {
        let xml_double = r#"<Game><ExecutableList><Executable Name="bin\GameMain.exe" TargetDeviceFamily="Xbox"/></ExecutableList></Game>"#;
        assert_eq!(
            parse_microsoft_game_config_executable(xml_double).as_deref(),
            Some(r"bin\GameMain.exe")
        );

        let xml_single = r#"<Game><executable id='main' name='sub/app.exe' /></Game>"#;
        assert_eq!(
            parse_microsoft_game_config_executable(xml_single).as_deref(),
            Some("sub/app.exe")
        );
    }

    #[test]
    fn audit_and_dry_run_boot_cover_siblings_delay_pdata_and_blocked_vs_ready() {
        let tmp = std::env::temp_dir().join(format!("nyxia-boot-cli-test-{}", std::process::id()));
        let src_dir = tmp.join("src");
        let bin_dir = src_dir.join("bin");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&bin_dir).unwrap();

        // Sibling DLL: exports SibInit, imports kernel32!GetCurrentThreadId (resolved) + missing!SibMissing
        let sib_dll = build_synthetic_pe(
            true,
            &["SibInit"],
            &[
                ("kernel32.dll", &["GetCurrentThreadId"]),
                ("missing_dep.dll", &["SibMissing"]),
            ],
            &[],
            1,
        );
        std::fs::write(bin_dir.join("sib.dll"), &sib_dll).unwrap();

        // Ready EXE (no missing eager imports): imports sib!SibInit + kernel32!ExitProcess, delay-loads d3d12!D3D12CreateDevice, 2 .pdata entries
        let ready_exe = build_synthetic_pe(
            false,
            &[],
            &[
                ("sib.dll", &["SibInit"]),
                ("kernel32.dll", &["ExitProcess"]),
            ],
            &[("d3d12.dll", &["D3D12CreateDevice"])],
            2,
        );
        std::fs::write(bin_dir.join("ready.exe"), &ready_exe).unwrap();

        // Blocked EXE: imports kernel32!MissingKernelSym
        let blocked_exe = build_synthetic_pe(
            false,
            &[],
            &[("kernel32.dll", &["MissingKernelSym"])],
            &[],
            1,
        );
        std::fs::write(bin_dir.join("blocked.exe"), &blocked_exe).unwrap();

        // MicrosoftGame.config pointing to bin\ready.exe
        std::fs::write(
            src_dir.join("MicrosoftGame.config"),
            r#"<?xml version="1.0" encoding="utf-8"?><Game><ExecutableList><Executable Name="bin\ready.exe"/></ExecutableList></Game>"#,
        )
        .unwrap();

        let szvd_path = tmp.join("title.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        // 1. Audit report includes executables, sibling DLLs, delay-load, and deduplicated missing symbols.
        let audit_report = run_audit_imports(&szvd_path).unwrap();
        assert!(audit_report.contains("SZVD Import Audit:"));
        assert!(audit_report.contains("2 executable(s), 1 bundled sibling DLL(s)"));
        assert!(audit_report.contains("bin/sib.dll"));
        assert!(audit_report.contains("[delay-load]"));
        assert!(audit_report.contains("Deduplicated Missing Symbols:"));
        assert!(audit_report.contains("missing_dep!SibMissing (x1)"));
        assert!(audit_report.contains("kernel32!MissingKernelSym (x1)"));

        // 2. Dry-run boot auto-detects bin/ready.exe via MicrosoftGame.config, but sib.dll has missing eager import -> BLOCKED.
        let plan_auto = run_dry_run_boot(&szvd_path, None).unwrap();
        assert!(plan_auto.contains("Entry Executable: bin/ready.exe (ready.exe)"));
        assert!(plan_auto.contains("DllMain Init Order: sib"));
        assert!(plan_auto.contains("pdata=2"));
        assert!(plan_auto.contains("BLOCKED (1 missing eager import(s))"));
        assert!(plan_auto.contains("delay-load: fully resolved"));

        // 3. Dry-run boot with --entry override to a standalone ready executable.
        let ready_only_dir = tmp.join("ready_only");
        std::fs::create_dir_all(&ready_only_dir).unwrap();
        let sib_clean = build_synthetic_pe(
            true,
            &["SibInit"],
            &[("kernel32.dll", &["GetCurrentThreadId"])],
            &[],
            1,
        );
        std::fs::write(ready_only_dir.join("sib.dll"), &sib_clean).unwrap();
        std::fs::write(ready_only_dir.join("app.exe"), &ready_exe).unwrap();
        std::fs::write(ready_only_dir.join("other.exe"), &blocked_exe).unwrap();
        let ready_szvd = tmp.join("ready.szvd");
        SzvdWriter::pack_dir(&ready_only_dir, &ready_szvd, SzvdOptions::default()).unwrap();

        let plan_override = run_dry_run_boot(&ready_szvd, Some("app.exe")).unwrap();
        assert!(plan_override.contains("Entry Executable: app.exe (app.exe)"));
        assert!(plan_override.contains("Status: READY (all eager imports resolved)"));
        assert!(plan_override.contains("DllMain Init Order: sib"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
