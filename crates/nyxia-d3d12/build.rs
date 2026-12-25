//! Build script computing a deterministic SHA-256 fingerprint over the shader
//! translation sources and the `gfx10-spv` lockfile stanza so persistent
//! `ShaderCache` disk files automatically invalidate whenever translator logic or
//! the pinned Gantry translator changes. Unrelated lockfile or workspace-version
//! changes leave the fingerprint untouched.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "build_fingerprint.rs"]
mod build_fingerprint;
use build_fingerprint::{FINGERPRINT_DOMAIN, Sha256, hash_lockfile_scope};

const TRANSLATOR_FILES: &[&str] = &[
    "src/shader.rs",
    "src/nobc_fssm",
    "src/pipeline/spirv_meta/bounds_guard.rs",
    "src/pipeline/spirv_meta/entry.rs",
    "src/pipeline/spirv_meta/fssm_va_rewrite.rs",
    "src/pipeline/spirv_meta/parse.rs",
    "src/pipeline/spirv_meta/provenance.rs",
    "src/pipeline/spirv_meta/psb_analysis.rs",
    "src/pipeline/spirv_meta/va_table_guard.rs",
    "src/dxbc",
    "src/dxil",
    "src/dxil_cfg",
    "src/dxil_console_alu.rs",
    "src/dxil_console_mem.rs",
    "src/dxil_i64.rs",
    "src/dxil_ops.rs",
    "src/dxil_scan.rs",
    "src/root_sig.rs",
    "src/types/root_sig.rs",
    "src/types/sampler.rs",
];

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_PKG_NAME");

    let mut hasher = Sha256::new();
    let pkg_name = env::var("CARGO_PKG_NAME").unwrap_or_default();
    hasher.update(FINGERPRINT_DOMAIN);
    hasher.update(pkg_name.as_bytes());
    hasher.update(b"\0");

    for &rel in TRANSLATOR_FILES {
        let path = Path::new(rel);
        match fs::metadata(path) {
            Ok(meta) if meta.is_dir() => {
                let mut dirs = Vec::new();
                let mut files = Vec::new();
                collect_rs_files(path, &mut dirs, &mut files)
                    .unwrap_or_else(|err| panic!("failed to walk translator dir {rel}: {err}"));
                let mut norm_dirs: Vec<String> =
                    dirs.into_iter().map(|d| normalize_rel_path(&d)).collect();
                norm_dirs.sort();
                for dir in norm_dirs {
                    println!("cargo:rerun-if-changed={dir}");
                }
                hasher.update(rel.as_bytes());
                hasher.update(b"\0<dir>\0");

                let mut norm_files: Vec<(String, PathBuf)> = files
                    .into_iter()
                    .map(|f| (normalize_rel_path(&f), f))
                    .collect();
                norm_files.sort_by(|a, b| a.0.cmp(&b.0));
                for (norm, file_path) in norm_files {
                    println!("cargo:rerun-if-changed={norm}");
                    hash_file(&mut hasher, &norm, &file_path);
                }
            }
            Ok(_) => {
                println!("cargo:rerun-if-changed={rel}");
                hash_file(&mut hasher, rel, path);
            }
            Err(_) => {
                println!("cargo:rerun-if-changed={rel}");
                hasher.update(rel.as_bytes());
                hasher.update(b"\0<missing>\0");
            }
        }
    }

    // Always re-run on lockfile edits, but only the gfx10-spv stanza (or, fail-closed, the
    // whole file when it cannot be isolated) feeds the fingerprint.
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let lock = fs::read("../../Cargo.lock").ok();
    hash_lockfile_scope(&mut hasher, lock.as_deref());

    let digest = hasher.finalize();
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let out_path = out_dir.join("shader_cache_fingerprint.rs");
    let mut source = String::from(
        "/// Deterministic build-time fingerprint of the shader translation sources and lockfile.\n",
    );
    source.push_str("pub const SHADER_CACHE_TRANSLATOR_FINGERPRINT: [u8; 32] = [\n    ");
    for (i, byte) in digest.iter().enumerate() {
        if i > 0 && i % 8 == 0 {
            source.push_str("\n    ");
        }
        source.push_str(&format!("0x{byte:02x}, "));
    }
    source.push_str("\n];\n");
    fs::write(&out_path, source).expect("write shader_cache_fingerprint.rs");
}

fn collect_rs_files(
    dir: &Path,
    out_dirs: &mut Vec<PathBuf>,
    out_files: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    out_dirs.push(dir.to_path_buf());
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_rs_files(&path, out_dirs, out_files)?;
        } else if file_type.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("rs")
        {
            out_files.push(path);
        }
    }
    Ok(())
}

fn normalize_rel_path(path: &Path) -> String {
    path.components()
        .map(|comp| comp.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn hash_file(hasher: &mut Sha256, label: &str, path: &Path) {
    hasher.update(label.as_bytes());
    hasher.update(b"\0");
    match fs::read(path) {
        Ok(bytes) => {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
        Err(_) => {
            hasher.update(b"<missing>\0");
        }
    }
}
