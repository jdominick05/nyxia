//! VFS traversal, `MicrosoftGame.config` parsing, entry resolution, and `LaunchPlan` formatting.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use anyhow::{Result, bail};
use nyxia_hle::LaunchPlan;
use nyxia_vfs::{TitleVfs, VfsNodeKind, normalize_path};

/// Maximum size in bytes for `MicrosoftGame.config` reads to prevent OOM on malformed archives.
pub(super) const MAX_CONFIG_BYTES: usize = 512 * 1024;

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

pub(crate) fn collect_vfs_files_sorted(vfs: &dyn TitleVfs) -> Result<Vec<String>> {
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

pub(super) fn read_vfs_text(vfs: &dyn TitleVfs, path: &str) -> Result<String> {
    let handle = vfs
        .open(path)
        .map_err(|e| anyhow::anyhow!("open VFS file '{path}': {e}"))?;
    if handle.size() > MAX_CONFIG_BYTES as u64 {
        bail!(
            "VFS text file '{path}' exceeds maximum size of {MAX_CONFIG_BYTES} bytes ({} bytes)",
            handle.size()
        );
    }
    let total = handle.size() as usize;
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

pub(crate) fn resolve_entry_executable(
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
        let xml = read_vfs_text(vfs, cfg_path)?;
        for exe_rel in parse_microsoft_game_config_executables(&xml) {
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

fn strip_xml_comments(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 4..];
        if let Some(end) = after_open.find("-->") {
            rest = &after_open[end + 3..];
        } else {
            // Unclosed XML comment: ignore trailing content.
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Parse all `<Executable ... Name="..."/>` entries from `MicrosoftGame.config` without external XML crates.
fn parse_microsoft_game_config_executables(xml: &str) -> Vec<String> {
    let stripped = strip_xml_comments(xml);
    let lower = stripped.to_ascii_lowercase();
    let mut results = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel_idx) = lower[search_from..].find("<executable") {
        let tag_start = search_from + rel_idx;
        let after_tag = tag_start + "<executable".len();
        let next_ch = stripped.as_bytes().get(after_tag).copied();
        if !matches!(next_ch, Some(b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>')) {
            search_from = after_tag;
            continue;
        }
        let Some(rel_end) = stripped[after_tag..].find('>') else {
            break;
        };
        let tag_end = after_tag + rel_end;
        let tag_body = &stripped[after_tag..tag_end];
        if let Some(name_val) = extract_xml_attr(tag_body, "Name") {
            let cleaned = name_val.trim();
            if !cleaned.is_empty() {
                results.push(cleaned.to_string());
            }
        }
        search_from = tag_end + 1;
    }
    results
}

#[cfg(test)]
pub(super) fn parse_microsoft_game_config_executable(xml: &str) -> Option<String> {
    parse_microsoft_game_config_executables(xml)
        .into_iter()
        .next()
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

pub(crate) fn parent_dir(path: &str) -> &str {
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

pub(crate) fn collect_search_dirs(entry_path: &str) -> Vec<String> {
    let entry_dir = parent_dir(entry_path);
    if entry_dir.is_empty() {
        Vec::new()
    } else {
        vec![entry_dir.to_string()]
    }
}
