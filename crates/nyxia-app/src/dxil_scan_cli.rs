//! CLI adapter for the offline DXIL compatibility scanner (`--scan-dxil`).
//!
//! Handles standalone files, recursive directory walks (skipping symlinks),
//! `.szvd` archives via `nyxia_vfs::SzvdReader`, optional `spirv-val` execution
//! over stdin, deterministic privacy-safe JSON schema v1 serialization, and a
//! concise text summary.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use nyxia_d3d12::dxil_scan::{
    DxilScanOptions, DxilScanSummary, DxilScanner, PositionalRead, ShaderModelCount,
};
use nyxia_vfs::{SzvdReader, TitleVfs, VfsFileHandle, VfsNodeKind};
use serde::{Deserialize, Serialize};

struct SzvdEntryReader {
    reader: Arc<SzvdReader>,
    handle: VfsFileHandle,
}

impl PositionalRead for SzvdEntryReader {
    fn len(&self) -> u64 {
        self.handle.size()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.reader
            .read_at(&self.handle, offset, buf)
            .map_err(|e| io::Error::other(e.to_string()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct ContainerKindsJson {
    dxil: u64,
    dxbc_sm45: u64,
    no_shader_chunk: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct CompileOutcomesJson {
    compiled_ok: u64,
    compiled_failed: u64,
    malformed_bitcode: u64,
    skipped_unsupported_header: u64,
    skipped_root_sig_blocked: u64,
    #[serde(default)]
    stripped_nobc: u64,
    #[serde(default)]
    stripped_nobc_with_priv: u64,
    skipped_non_dxil: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct ReasonCountJson {
    reason: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct SpirvValJson {
    requested: bool,
    available: bool,
    passed_unique: u64,
    failed_unique: u64,
    skipped_unique: u64,
    failure_categories: Vec<ReasonCountJson>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct ShaderModelJson {
    kind: String,
    major: u8,
    minor: u8,
    supported: bool,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct DxopJson {
    opcode: u32,
    name: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct DxopVariantJson {
    opcode: u32,
    name: String,
    detail: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct LlvmRecordJson {
    record_code: u64,
    name: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct KeyCountJson {
    key: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct IntrinsicJson {
    symbol: String,
    kind: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct TopBlockerJson {
    category: String,
    key: String,
    unique: u64,
    total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct DxilScanSummaryJson {
    schema_version: u32,
    truncated: bool,
    max_containers: Option<usize>,
    files_scanned: u64,
    files_failed_io: u64,
    decoy_magic_hits: u64,
    containers_total: u64,
    containers_unique: u64,
    duplicates_skipped: u64,
    container_kinds: ContainerKindsJson,
    compile_outcomes: CompileOutcomesJson,
    compile_outcomes_unique: CompileOutcomesJson,
    spirv_val: SpirvValJson,
    shader_models: Vec<ShaderModelJson>,
    #[serde(default)]
    stripped_nobc_shader_models: Vec<ShaderModelJson>,
    unsupported_dxops: Vec<DxopJson>,
    unsupported_dxop_variants: Vec<DxopVariantJson>,
    unsupported_llvm_records: Vec<LlvmRecordJson>,
    unsupported_insts: Vec<KeyCountJson>,
    unsupported_intrinsics: Vec<IntrinsicJson>,
    cfg_failures: Vec<ReasonCountJson>,
    root_sig_issues: Vec<ReasonCountJson>,
    emit_errors: Vec<ReasonCountJson>,
    top_blockers: Vec<TopBlockerJson>,
}

impl From<&DxilScanSummary> for DxilScanSummaryJson {
    fn from(s: &DxilScanSummary) -> Self {
        Self {
            schema_version: s.schema_version,
            truncated: s.truncated,
            max_containers: s.max_containers,
            files_scanned: s.files_scanned,
            files_failed_io: s.files_failed_io,
            decoy_magic_hits: s.decoy_magic_hits,
            containers_total: s.containers_total,
            containers_unique: s.containers_unique,
            duplicates_skipped: s.duplicates_skipped,
            container_kinds: ContainerKindsJson {
                dxil: s.container_kinds.dxil,
                dxbc_sm45: s.container_kinds.dxbc_sm45,
                no_shader_chunk: s.container_kinds.no_shader_chunk,
            },
            compile_outcomes: CompileOutcomesJson {
                compiled_ok: s.compile_outcomes.compiled_ok,
                compiled_failed: s.compile_outcomes.compiled_failed,
                malformed_bitcode: s.compile_outcomes.malformed_bitcode,
                skipped_unsupported_header: s.compile_outcomes.skipped_unsupported_header,
                skipped_root_sig_blocked: s.compile_outcomes.skipped_root_sig_blocked,
                stripped_nobc: s.compile_outcomes.stripped_nobc,
                stripped_nobc_with_priv: s.compile_outcomes.stripped_nobc_with_priv,
                skipped_non_dxil: s.compile_outcomes.skipped_non_dxil,
            },
            compile_outcomes_unique: CompileOutcomesJson {
                compiled_ok: s.compile_outcomes_unique.compiled_ok,
                compiled_failed: s.compile_outcomes_unique.compiled_failed,
                malformed_bitcode: s.compile_outcomes_unique.malformed_bitcode,
                skipped_unsupported_header: s.compile_outcomes_unique.skipped_unsupported_header,
                skipped_root_sig_blocked: s.compile_outcomes_unique.skipped_root_sig_blocked,
                stripped_nobc: s.compile_outcomes_unique.stripped_nobc,
                stripped_nobc_with_priv: s.compile_outcomes_unique.stripped_nobc_with_priv,
                skipped_non_dxil: s.compile_outcomes_unique.skipped_non_dxil,
            },
            spirv_val: SpirvValJson {
                requested: s.spirv_val.requested,
                available: s.spirv_val.available,
                passed_unique: s.spirv_val.passed_unique,
                failed_unique: s.spirv_val.failed_unique,
                skipped_unique: s.spirv_val.skipped_unique,
                failure_categories: s
                    .spirv_val
                    .failure_categories
                    .iter()
                    .map(|r| ReasonCountJson {
                        reason: r.reason.clone(),
                        unique: r.unique,
                        total: r.total,
                    })
                    .collect(),
            },
            shader_models: shader_models_to_json(&s.shader_models),
            stripped_nobc_shader_models: shader_models_to_json(&s.stripped_nobc_shader_models),
            unsupported_dxops: s
                .unsupported_dxops
                .iter()
                .map(|o| DxopJson {
                    opcode: o.opcode,
                    name: o.name.clone(),
                    unique: o.unique,
                    total: o.total,
                })
                .collect(),
            unsupported_dxop_variants: s
                .unsupported_dxop_variants
                .iter()
                .map(|v| DxopVariantJson {
                    opcode: v.opcode,
                    name: v.name.clone(),
                    detail: v.detail.clone(),
                    unique: v.unique,
                    total: v.total,
                })
                .collect(),
            unsupported_llvm_records: s
                .unsupported_llvm_records
                .iter()
                .map(|r| LlvmRecordJson {
                    record_code: r.record_code,
                    name: r.name.clone(),
                    unique: r.unique,
                    total: r.total,
                })
                .collect(),
            unsupported_insts: s
                .unsupported_insts
                .iter()
                .map(|k| KeyCountJson {
                    key: k.key.clone(),
                    unique: k.unique,
                    total: k.total,
                })
                .collect(),
            unsupported_intrinsics: s
                .unsupported_intrinsics
                .iter()
                .map(|i| IntrinsicJson {
                    symbol: i.symbol.clone(),
                    kind: i.kind.clone(),
                    unique: i.unique,
                    total: i.total,
                })
                .collect(),
            cfg_failures: s
                .cfg_failures
                .iter()
                .map(|r| ReasonCountJson {
                    reason: r.reason.clone(),
                    unique: r.unique,
                    total: r.total,
                })
                .collect(),
            root_sig_issues: s
                .root_sig_issues
                .iter()
                .map(|r| ReasonCountJson {
                    reason: r.reason.clone(),
                    unique: r.unique,
                    total: r.total,
                })
                .collect(),
            emit_errors: s
                .emit_errors
                .iter()
                .map(|r| ReasonCountJson {
                    reason: r.reason.clone(),
                    unique: r.unique,
                    total: r.total,
                })
                .collect(),
            top_blockers: s
                .top_blockers
                .iter()
                .map(|b| TopBlockerJson {
                    category: b.category.clone(),
                    key: b.key.clone(),
                    unique: b.unique,
                    total: b.total,
                })
                .collect(),
        }
    }
}

fn is_szvd_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("szvd"))
}

fn probe_spirv_val() -> bool {
    Command::new("spirv-val")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn classify_spirv_val_stderr(stderr: &str) -> &'static str {
    let lower = stderr.to_ascii_lowercase();
    if lower.contains("invalid id")
        || lower.contains("has not been defined")
        || lower.contains("result id")
    {
        "invalid_spirv_id"
    } else if lower.contains("merge")
        || lower.contains("continue target")
        || lower.contains("selection")
        || lower.contains("loop")
        || lower.contains("structured")
        || lower.contains("dominate")
    {
        "structured_cfg"
    } else if lower.contains("storage class")
        || lower.contains("arraystride")
        || lower.contains("offset")
        || lower.contains("layout")
        || lower.contains("block")
    {
        "storage_class_or_layout"
    } else if lower.contains("decoration") || lower.contains("opdecorate") {
        "decoration"
    } else if lower.contains("type") || lower.contains("mismatch") {
        "type_mismatch"
    } else if lower.contains("capability") || lower.contains("extension") {
        "capability_or_extension"
    } else {
        "other"
    }
}

fn run_spirv_val_on_words(words: &[u32]) -> Option<&'static str> {
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return Some("other"),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let _ = stdin.write_all(&bytes);
    }
    match child.wait_with_output() {
        Ok(out) if out.status.success() => None,
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            Some(classify_spirv_val_stderr(&stderr))
        }
        Err(_) => Some("other"),
    }
}

fn scan_directory_recursive<F>(
    dir: &Path,
    scanner: &mut DxilScanner,
    validate_spirv: &mut F,
) -> Result<()>
where
    F: FnMut(&[u32]) -> Option<&'static str>,
{
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => {
            scanner.record_file_io_error();
            return Ok(());
        }
    };
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry_res in rd {
        let Ok(entry) = entry_res else {
            scanner.record_file_io_error();
            continue;
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (_name, path) in entries {
        if scanner.is_truncated() {
            break;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            scanner.record_file_io_error();
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            scan_directory_recursive(&path, scanner, validate_spirv)?;
        } else if meta.is_file() {
            scan_single_file(&path, scanner, validate_spirv);
        }
    }
    Ok(())
}

fn scan_single_file<F>(path: &Path, scanner: &mut DxilScanner, validate_spirv: &mut F)
where
    F: FnMut(&[u32]) -> Option<&'static str>,
{
    let Ok(file) = File::open(path) else {
        scanner.record_file_io_error();
        return;
    };
    scanner.record_file_scanned();
    if scanner
        .scan_reader_with_validator(&file, validate_spirv)
        .is_err()
    {
        scanner.record_file_io_error();
    }
}

fn scan_szvd_recursive<F>(
    reader: &Arc<SzvdReader>,
    vfs_dir: &str,
    scanner: &mut DxilScanner,
    validate_spirv: &mut F,
) where
    F: FnMut(&[u32]) -> Option<&'static str>,
{
    let Ok(mut entries) = reader.read_dir(vfs_dir) else {
        scanner.record_file_io_error();
        return;
    };
    entries.sort_by(|a, b| a.name.cmp(&b.name));

    for entry in entries {
        if scanner.is_truncated() {
            break;
        }
        match entry.kind {
            VfsNodeKind::Directory => {
                scan_szvd_recursive(reader, &entry.path, scanner, validate_spirv);
            }
            VfsNodeKind::File => {
                let Ok(handle) = reader.open(&entry.path) else {
                    scanner.record_file_io_error();
                    continue;
                };
                scanner.record_file_scanned();
                let entry_reader = SzvdEntryReader {
                    reader: Arc::clone(reader),
                    handle,
                };
                if scanner
                    .scan_reader_with_validator(&entry_reader, validate_spirv)
                    .is_err()
                {
                    scanner.record_file_io_error();
                }
            }
        }
    }
}

fn shader_models_to_json(models: &[ShaderModelCount]) -> Vec<ShaderModelJson> {
    models
        .iter()
        .map(|m| ShaderModelJson {
            kind: m.kind.clone(),
            major: m.major,
            minor: m.minor,
            supported: m.supported,
            unique: m.unique,
            total: m.total,
        })
        .collect()
}

fn format_shader_models(models: &[ShaderModelCount]) -> String {
    models
        .iter()
        .map(|m| {
            let mark = if m.supported { "" } else { "*" };
            format!(
                "{} {}.{}{mark} ({}u/{}t)",
                m.kind, m.major, m.minor, m.unique, m.total
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Render a deterministic, privacy-safe schema v1 JSON string.
pub(crate) fn summary_to_json_string(summary: &DxilScanSummary) -> Result<String> {
    let payload = DxilScanSummaryJson::from(summary);
    serde_json::to_string_pretty(&payload).context("serialize DXIL scan JSON report")
}

/// Render a concise human-readable text report.
pub(crate) fn render_text_report(summary: &DxilScanSummary) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "[nyxia-dxil-scan] schema={} containers_total={} unique={} duplicates={} truncated={}\n",
        summary.schema_version,
        summary.containers_total,
        summary.containers_unique,
        summary.duplicates_skipped,
        summary.truncated
    ));
    out.push_str(&format!(
        "Files: scanned={} io_errors={} decoy_magics={}\n",
        summary.files_scanned, summary.files_failed_io, summary.decoy_magic_hits
    ));
    let cu = &summary.compile_outcomes_unique;
    let llvm_dxil = summary
        .container_kinds
        .dxil
        .saturating_sub(cu.stripped_nobc);
    out.push_str(&format!(
        "Kinds: dxil={} (llvm_dxil={} stripped_nobc={} with_priv={}) dxbc_sm45={} no_shader_chunk={} (unique)\n",
        summary.container_kinds.dxil,
        llvm_dxil,
        cu.stripped_nobc,
        cu.stripped_nobc_with_priv,
        summary.container_kinds.dxbc_sm45,
        summary.container_kinds.no_shader_chunk
    ));
    out.push_str(&format!(
        "Compile (unique): ok={}/{} failed={} malformed={} skipped_header={} skipped_rootsig={} stripped_nobc={} (with_priv={}) skipped_non_dxil={}\n",
        cu.compiled_ok,
        llvm_dxil,
        cu.compiled_failed,
        cu.malformed_bitcode,
        cu.skipped_unsupported_header,
        cu.skipped_root_sig_blocked,
        cu.stripped_nobc,
        cu.stripped_nobc_with_priv,
        cu.skipped_non_dxil
    ));
    if !summary.shader_models.is_empty() {
        out.push_str(&format!(
            "Shader Models: {}\n",
            format_shader_models(&summary.shader_models)
        ));
    }
    if !summary.stripped_nobc_shader_models.is_empty() {
        out.push_str(&format!(
            "Stripped NOBC Shader Models: {}\n",
            format_shader_models(&summary.stripped_nobc_shader_models)
        ));
    }
    if !summary.spirv_val.requested {
        out.push_str("SPIR-V Val: skipped (pass --spirv-val to enable)\n");
    } else if !summary.spirv_val.available {
        out.push_str(&format!(
            "SPIR-V Val: unavailable (skipped_unique={})\n",
            summary.spirv_val.skipped_unique
        ));
    } else {
        out.push_str(&format!(
            "SPIR-V Val: passed_unique={} failed_unique={} skipped_unique={}\n",
            summary.spirv_val.passed_unique,
            summary.spirv_val.failed_unique,
            summary.spirv_val.skipped_unique
        ));
    }
    if !summary.top_blockers.is_empty() {
        out.push_str("Top Blockers (unique/total):\n");
        for b in summary.top_blockers.iter().take(15) {
            out.push_str(&format!(
                "  [{}] {}: {}u / {}t\n",
                b.category, b.key, b.unique, b.total
            ));
        }
    }
    out
}

fn write_file_atomically(path: &Path, contents: &[u8]) -> Result<()> {
    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .with_context(|| format!("create parent directory for {}", path.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("report.json");
    let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp-{}-{id}", std::process::id()));
    let write_res = (|| -> io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(contents)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e)
            .with_context(|| format!("write temporary JSON report {}", tmp_path.display()));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| format!("rename JSON report into {}", path.display()));
    }
    Ok(())
}

/// Execute the offline DXIL scan against a file, recursive directory, or `.szvd` archive.
pub(crate) fn run_dxil_scan_with_probe(
    target: &Path,
    spirv_val_requested: bool,
    spirv_val_available: bool,
    max_containers: Option<usize>,
    json_report: Option<&Path>,
) -> Result<DxilScanSummary> {
    let mut scanner = DxilScanner::new(DxilScanOptions {
        max_containers,
        spirv_val_requested,
    });
    scanner.set_spirv_val_available(spirv_val_available);

    let mut validator = |words: &[u32]| run_spirv_val_on_words(words);

    let meta =
        fs::metadata(target).with_context(|| format!("stat scan target {}", target.display()))?;
    if meta.is_dir() {
        scan_directory_recursive(target, &mut scanner, &mut validator)?;
    } else if is_szvd_extension(target) {
        let reader = Arc::new(
            SzvdReader::open(target)
                .with_context(|| format!("open .szvd archive {}", target.display()))?,
        );
        scan_szvd_recursive(&reader, "", &mut scanner, &mut validator);
    } else {
        scan_single_file(target, &mut scanner, &mut validator);
    }

    let summary = scanner.finish();
    if let Some(json_path) = json_report {
        let json = summary_to_json_string(&summary)?;
        write_file_atomically(json_path, json.as_bytes())?;
    }
    Ok(summary)
}

/// CLI entry point for `--scan-dxil`.
pub(crate) fn run_dxil_scan_cli(
    target: &Path,
    spirv_val: bool,
    max_containers: Option<usize>,
    json_report: Option<&Path>,
) -> Result<()> {
    let available = if spirv_val { probe_spirv_val() } else { false };
    let summary =
        run_dxil_scan_with_probe(target, spirv_val, available, max_containers, json_report)?;
    let report = render_text_report(&summary);
    let stdout = io::stdout();
    let lock = stdout.lock();
    crate::write_report_and_flush(lock, &report)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_vfs::{SzvdOptions, SzvdWriter};

    // Minimal clean-room LLVM 3.7 bitcode writer (mirrors nyxia-d3d12 tests).
    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }

        fn write_bits(&mut self, val: u64, width: u32) {
            for i in 0..width {
                let bit = ((val >> i) & 1) as u8;
                self.cur |= bit << self.bits;
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }

        fn write_vbr(&mut self, mut val: u64, width: u32) {
            let mask = (1u64 << (width - 1)) - 1;
            let cont = 1u64 << (width - 1);
            loop {
                let chunk = val & mask;
                val >>= width - 1;
                if val == 0 {
                    self.write_bits(chunk, width);
                    break;
                }
                self.write_bits(chunk | cont, width);
            }
        }

        fn align_32(&mut self) {
            while self.bits != 0 {
                self.write_bits(0, 1);
            }
            while self.bytes.len() % 4 != 0 {
                self.bytes.push(0);
            }
        }

        fn unabbrev_record(&mut self, abbrev_w: u32, code: u64, ops: &[u64]) {
            self.write_bits(3, abbrev_w);
            self.write_vbr(code, 6);
            self.write_vbr(ops.len() as u64, 6);
            for &op in ops {
                self.write_vbr(op, 6);
            }
        }

        fn enter_subblock(&mut self, abbrev_w: u32, block_id: u32, new_w: u32) -> usize {
            self.write_bits(1, abbrev_w);
            self.write_vbr(block_id as u64, 8);
            self.write_vbr(new_w as u64, 4);
            self.align_32();
            let len_pos = self.bytes.len();
            self.bytes.extend_from_slice(&0u32.to_le_bytes());
            len_pos
        }

        fn end_block(&mut self, abbrev_w: u32, len_pos: usize) {
            self.write_bits(0, abbrev_w);
            self.align_32();
            let words = ((self.bytes.len() - (len_pos + 4)) / 4) as u32;
            self.bytes[len_pos..len_pos + 4].copy_from_slice(&words.to_le_bytes());
        }

        fn finish(mut self) -> Vec<u8> {
            self.align_32();
            self.bytes
        }
    }

    fn build_dxil_chunk(kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let prog_ver = (u32::from(kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
        let total_bytes = 24 + bitcode.len();
        let size_u32 = total_bytes.div_ceil(4) as u32;
        out.extend_from_slice(&prog_ver.to_le_bytes());
        out.extend_from_slice(&size_u32.to_le_bytes());
        out.extend_from_slice(&0x4C49_5844u32.to_le_bytes()); // "DXIL"
        out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
        out.extend_from_slice(bitcode);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out
    }

    fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header_size = 32 + chunks.len() * 4;
        let mut total = header_size;
        let mut offsets = Vec::with_capacity(chunks.len());
        for (_, data) in chunks {
            offsets.push(total as u32);
            total += 8 + <[u8]>::len(data);
        }
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for (fourcc, data) in chunks {
            out.extend_from_slice(*fourcc);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    /// Minimal valid CS 6.0 DXBC+DXIL container (entry `void main() { ret void; }`).
    fn build_minimal_valid_cs_dxbc() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bytes.extend_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);
        let m = w.enter_subblock(2, 8, 4);

        let tb = w.enter_subblock(4, 17, 4);
        w.unabbrev_record(4, 1, &[3]); // numentry
        w.unabbrev_record(4, 2, &[]); // 0: void
        w.unabbrev_record(4, 21, &[0, 0]); // 1: void()
        w.unabbrev_record(4, 8, &[1]); // 2: void()*
        w.end_block(4, tb);

        // main = val 0
        w.unabbrev_record(4, 8, &[2, 0, 0]);

        // FUNCTION block
        let fb = w.enter_subblock(4, 12, 4);
        w.unabbrev_record(4, 1, &[1]); // 1 bb
        w.unabbrev_record(4, 10, &[]); // ret void
        w.end_block(4, fb);

        // VALUE_SYMTAB
        let vst = w.enter_subblock(4, 14, 4);
        w.unabbrev_record(
            4,
            1,
            &[0, b'm' as u64, b'a' as u64, b'i' as u64, b'n' as u64],
        );
        w.end_block(4, vst);

        w.end_block(2, m);
        let bc = w.finish();
        let dxil = build_dxil_chunk(5, 6, 0, &bc);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }

    /// Synthetic CS 6.0 DXBC+DXIL with an unsupported dx.op (derivCoarseX = 83).
    fn build_unsupported_dxop_cs_dxbc() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bytes.extend_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);
        let m = w.enter_subblock(2, 8, 4);

        let tb = w.enter_subblock(4, 17, 4);
        w.unabbrev_record(4, 1, &[7]);
        w.unabbrev_record(4, 2, &[]); // 0: void
        w.unabbrev_record(4, 7, &[32]); // 1: i32
        w.unabbrev_record(4, 3, &[]); // 2: f32
        w.unabbrev_record(4, 21, &[0, 0]); // 3: void()
        w.unabbrev_record(4, 8, &[3]); // 4: void()*
        w.unabbrev_record(4, 21, &[0, 2, 1, 2]); // 5: f32(i32, f32)
        w.unabbrev_record(4, 8, &[5]); // 6: f32(i32, f32)*
        w.end_block(4, tb);

        // val 0: main, val 1: dx.op.unary.f32
        w.unabbrev_record(4, 8, &[4, 0, 0]);
        w.unabbrev_record(4, 8, &[6, 0, 1]);

        let cb = w.enter_subblock(4, 11, 4);
        w.unabbrev_record(4, 1, &[1]); // i32
        w.unabbrev_record(4, 4, &[83 * 2]); // val 2: i32 83
        w.unabbrev_record(4, 1, &[2]); // f32
        w.unabbrev_record(4, 6, &[0x3F80_0000]); // val 3: f32 1.0
        w.end_block(4, cb);

        let fb = w.enter_subblock(4, 12, 4);
        w.unabbrev_record(4, 1, &[1]);
        // next_val = 4; call val 1 (rel 3) args [val 2 (rel 2), val 3 (rel 1)]
        w.unabbrev_record(4, 34, &[0, 0, 3, 2, 1]);
        w.unabbrev_record(4, 10, &[]);
        w.end_block(4, fb);

        let vst = w.enter_subblock(4, 14, 4);
        w.unabbrev_record(
            4,
            1,
            &[0, b'm' as u64, b'a' as u64, b'i' as u64, b'n' as u64],
        );
        let mut op_rec = vec![1u64];
        for &b in b"dx.op.unary.f32" {
            op_rec.push(u64::from(b));
        }
        w.unabbrev_record(4, 1, &op_rec);
        w.end_block(4, vst);

        w.end_block(2, m);
        let bc = w.finish();
        let dxil = build_dxil_chunk(5, 6, 0, &bc);
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }

    #[test]
    fn standalone_file_is_deterministic_and_privacy_safe() {
        let tmp =
            std::env::temp_dir().join(format!("nyxia-dxil-scan-file-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let valid = build_minimal_valid_cs_dxbc();
        let bad_op = build_unsupported_dxop_cs_dxbc();
        let mut blob = Vec::new();
        blob.extend_from_slice(b"DXBCgarbage_header_padding_0123456789");
        blob.extend_from_slice(&valid);
        blob.extend_from_slice(&valid); // duplicate
        blob.extend_from_slice(&bad_op);

        let bin_path = tmp.join("secret_bundle_name.bin");
        fs::write(&bin_path, &blob).unwrap();

        let json_a = tmp.join("report_a.json");
        let json_b = tmp.join("report_b.json");
        let sum_a = run_dxil_scan_with_probe(&bin_path, false, false, None, Some(&json_a)).unwrap();
        let sum_b = run_dxil_scan_with_probe(&bin_path, false, false, None, Some(&json_b)).unwrap();

        assert_eq!(sum_a, sum_b);
        assert_eq!(sum_a.schema_version, 1);
        assert_eq!(sum_a.containers_total, 3);
        assert_eq!(sum_a.containers_unique, 2);
        assert_eq!(sum_a.duplicates_skipped, 1);
        assert_eq!(sum_a.decoy_magic_hits, 1);
        assert_eq!(sum_a.compile_outcomes_unique.compiled_ok, 1);
        assert_eq!(sum_a.unsupported_dxops.len(), 1);
        assert_eq!(sum_a.unsupported_dxops[0].opcode, 83);
        assert_eq!(sum_a.unsupported_dxops[0].name, "derivCoarseX");

        let bytes_a = fs::read_to_string(&json_a).unwrap();
        let bytes_b = fs::read_to_string(&json_b).unwrap();
        assert_eq!(bytes_a, bytes_b);
        assert!(!bytes_a.contains("secret_bundle_name"));
        assert!(!bytes_a.contains(&tmp.to_string_lossy().to_string()));

        let parsed: DxilScanSummaryJson = serde_json::from_str(&bytes_a).unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.containers_unique, 2);

        let text = render_text_report(&sum_a);
        assert!(text.contains("[nyxia-dxil-scan] schema=1"));
        assert!(text.contains("dx.op.derivCoarseX (83)"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn recursive_dir_and_szvd_e2e_with_boundary_straddle() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-dxil-scan-dir-szvd-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let src_dir = tmp.join("input_tree");
        let nested = src_dir.join("nested_secret_dir");
        fs::create_dir_all(&nested).unwrap();

        let valid = build_minimal_valid_cs_dxbc();
        let bad_op = build_unsupported_dxop_cs_dxbc();

        // Build > 4 MiB blob where the valid DXBC magic straddles the 4 MiB chunk boundary.
        let boundary = nyxia_d3d12::dxil_scan::SCAN_CHUNK_BYTES;
        let mut big = vec![0xAAu8; boundary - 2];
        big.extend_from_slice(&valid);
        big.extend_from_slice(&[0x55u8; 64]);

        fs::write(src_dir.join("first_archive.bin"), &big).unwrap();
        fs::write(nested.join("second_shader.bin"), &bad_op).unwrap();
        fs::write(nested.join("dup_shader.bin"), &valid).unwrap();

        // Recursive directory scan
        let dir_json = tmp.join("dir_report.json");
        let dir_sum =
            run_dxil_scan_with_probe(&src_dir, false, false, None, Some(&dir_json)).unwrap();
        assert_eq!(dir_sum.files_scanned, 3);
        assert_eq!(dir_sum.containers_total, 3);
        assert_eq!(dir_sum.containers_unique, 2);
        assert_eq!(dir_sum.duplicates_skipped, 1);

        let dir_json_text = fs::read_to_string(&dir_json).unwrap();
        assert!(!dir_json_text.contains("nested_secret_dir"));
        assert!(!dir_json_text.contains("first_archive.bin"));
        assert!(!dir_json_text.contains("second_shader.bin"));

        // .szvd archive scan
        let szvd_path = tmp.join("packed_secret.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let szvd_json = tmp.join("szvd_report.json");
        let szvd_sum =
            run_dxil_scan_with_probe(&szvd_path, false, false, None, Some(&szvd_json)).unwrap();
        assert_eq!(szvd_sum, dir_sum);

        let szvd_json_text = fs::read_to_string(&szvd_json).unwrap();
        assert_eq!(szvd_json_text, dir_json_text);
        assert!(!szvd_json_text.contains("packed_secret"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn spirv_val_unavailable_and_optional_available_paths() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-dxil-scan-spvval-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let valid = build_minimal_valid_cs_dxbc();
        let file = tmp.join("valid.bin");
        fs::write(&file, &valid).unwrap();

        // Unavailable path always succeeds and increments skipped_unique.
        let unavail = run_dxil_scan_with_probe(&file, true, false, None, None).unwrap();
        assert!(unavail.spirv_val.requested);
        assert!(!unavail.spirv_val.available);
        assert_eq!(unavail.spirv_val.skipped_unique, 1);
        assert_eq!(unavail.spirv_val.passed_unique, 0);
        assert_eq!(unavail.spirv_val.failed_unique, 0);

        // Available path runs when spirv-val is present on PATH.
        if probe_spirv_val() {
            let avail = run_dxil_scan_with_probe(&file, true, true, None, None).unwrap();
            assert!(avail.spirv_val.requested);
            assert!(avail.spirv_val.available);
            assert_eq!(avail.spirv_val.passed_unique, 1);
            assert_eq!(avail.spirv_val.failed_unique, 0);
        }

        // Stderr classifier returns sanitized keys only.
        assert_eq!(
            classify_spirv_val_stderr("error: Invalid id %42 in C:\\secret\\path"),
            "invalid_spirv_id"
        );
        assert_eq!(
            classify_spirv_val_stderr("error: Loop header must dominate continue target"),
            "structured_cfg"
        );
        assert_eq!(
            classify_spirv_val_stderr("error: Capability Shader is required"),
            "capability_or_extension"
        );
        assert_eq!(classify_spirv_val_stderr("mystery failure"), "other");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stripped_nobc_json_and_text_report_and_legacy_v1_compat() {
        let tmp =
            std::env::temp_dir().join(format!("nyxia-dxil-scan-nobc-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let valid = build_minimal_valid_cs_dxbc();
        let priv_marker = b"SYNTH_PRIV_MARKER_DO_NOT_EMIT";
        let ps_nobc_dxil = build_dxil_chunk(0, 6, 0, &nyxia_d3d12::dxil_scan::DXIL_NOBC_MAGIC);
        let ps_nobc_priv =
            build_dxbc_container(&[(b"DXIL", &ps_nobc_dxil), (b"PRIV", priv_marker)]);
        let cs_nobc_dxil = build_dxil_chunk(5, 6, 0, &nyxia_d3d12::dxil_scan::DXIL_NOBC_MAGIC);
        let cs_nobc = build_dxbc_container(&[(b"DXIL", &cs_nobc_dxil)]);
        let cs_nope_dxil = build_dxil_chunk(5, 6, 0, b"NOPE");
        let cs_nope = build_dxbc_container(&[(b"DXIL", &cs_nope_dxil)]);

        let mut blob = Vec::new();
        blob.extend_from_slice(&valid);
        blob.extend_from_slice(&ps_nobc_priv);
        blob.extend_from_slice(&cs_nobc);
        blob.extend_from_slice(&cs_nope);

        let bin_path = tmp.join("mixed_nobc_secret.bin");
        fs::write(&bin_path, &blob).unwrap();
        let json_path = tmp.join("report.json");

        let sum =
            run_dxil_scan_with_probe(&bin_path, false, false, None, Some(&json_path)).unwrap();
        assert_eq!(sum.container_kinds.dxil, 4);
        assert_eq!(sum.compile_outcomes_unique.compiled_ok, 1);
        assert_eq!(sum.compile_outcomes_unique.stripped_nobc, 2);
        assert_eq!(sum.compile_outcomes_unique.stripped_nobc_with_priv, 1);
        assert_eq!(sum.compile_outcomes_unique.malformed_bitcode, 1);

        let json_text = fs::read_to_string(&json_path).unwrap();
        assert!(!json_text.contains("SYNTH_PRIV_MARKER_DO_NOT_EMIT"));
        assert!(!json_text.contains("mixed_nobc_secret"));
        assert!(!json_text.contains(&tmp.to_string_lossy().to_string()));

        let parsed: DxilScanSummaryJson = serde_json::from_str(&json_text).unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.compile_outcomes_unique.stripped_nobc, 2);
        assert_eq!(parsed.compile_outcomes_unique.stripped_nobc_with_priv, 1);
        assert_eq!(parsed.stripped_nobc_shader_models.len(), 2);

        let text = render_text_report(&sum);
        assert!(text.contains("llvm_dxil=2"), "unexpected text: {text}");
        assert!(text.contains("ok=1/2"), "unexpected text: {text}");
        assert!(text.contains("stripped_nobc=2"), "unexpected text: {text}");
        assert!(text.contains("with_priv=1"), "unexpected text: {text}");
        assert!(
            text.contains("Stripped NOBC Shader Models:"),
            "unexpected text: {text}"
        );

        let legacy_json = r#"{
            "schema_version": 1,
            "truncated": false,
            "max_containers": null,
            "files_scanned": 1,
            "files_failed_io": 0,
            "decoy_magic_hits": 0,
            "containers_total": 1,
            "containers_unique": 1,
            "duplicates_skipped": 0,
            "container_kinds": { "dxil": 1, "dxbc_sm45": 0, "no_shader_chunk": 0 },
            "compile_outcomes": {
                "compiled_ok": 1,
                "compiled_failed": 0,
                "malformed_bitcode": 0,
                "skipped_unsupported_header": 0,
                "skipped_root_sig_blocked": 0,
                "skipped_non_dxil": 0
            },
            "compile_outcomes_unique": {
                "compiled_ok": 1,
                "compiled_failed": 0,
                "malformed_bitcode": 0,
                "skipped_unsupported_header": 0,
                "skipped_root_sig_blocked": 0,
                "skipped_non_dxil": 0
            },
            "spirv_val": {
                "requested": false,
                "available": false,
                "passed_unique": 0,
                "failed_unique": 0,
                "skipped_unique": 0,
                "failure_categories": []
            },
            "shader_models": [],
            "unsupported_dxops": [],
            "unsupported_dxop_variants": [],
            "unsupported_llvm_records": [],
            "unsupported_insts": [],
            "unsupported_intrinsics": [],
            "cfg_failures": [],
            "root_sig_issues": [],
            "emit_errors": [],
            "top_blockers": []
        }"#;
        let legacy: DxilScanSummaryJson = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy.compile_outcomes.stripped_nobc, 0);
        assert_eq!(legacy.compile_outcomes.stripped_nobc_with_priv, 0);
        assert_eq!(legacy.compile_outcomes_unique.stripped_nobc, 0);
        assert_eq!(legacy.compile_outcomes_unique.stripped_nobc_with_priv, 0);
        assert!(legacy.stripped_nobc_shader_models.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
