//! Build script computing deterministic SHA-256 per-bucket fingerprints over the
//! shader translation sources and `gfx10_spv::SPIRV_COMPILER_EPOCH` so persistent
//! `ShaderCache` v6 disk files invalidate only the affected translation family
//! when translator logic changes. Unrelated Gantry revision bumps, lockfile edits,
//! or workspace-version changes leave every bucket fingerprint untouched.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "build_fingerprint.rs"]
mod build_fingerprint;
use build_fingerprint::{
    BUCKET_NAMES, SOURCE_BUCKET_DOMAIN, Sha256, SourceBucket, compute_bucket_fingerprints,
    compute_combined_fingerprint, hash_source_contents, is_test_source,
};

/// Translator sources. Test code inside a listed directory is left out (see `is_test_source`), and
/// line endings are not hashed, so every checkout of the same source has the same fingerprints.
const TRANSLATOR_FILES: &[(&str, SourceBucket)] = &[
    // SharedCore: hashed into every effective bucket (plus gfx10_spv::SPIRV_COMPILER_EPOCH).
    ("src/shader.rs", SourceBucket::SharedCore),
    // RootSigTypes: root signature layout and sampler descriptor conversions.
    ("src/root_sig.rs", SourceBucket::RootSigTypes),
    ("src/types/root_sig.rs", SourceBucket::RootSigTypes),
    ("src/types/sampler.rs", SourceBucket::RootSigTypes),
    // DxbcShared: DXBC container parser and family dispatcher.
    ("src/dxbc/compile.rs", SourceBucket::DxbcShared),
    ("src/dxbc/consts.rs", SourceBucket::DxbcShared),
    ("src/dxbc/container.rs", SourceBucket::DxbcShared),
    ("src/dxbc/mod.rs", SourceBucket::DxbcShared),
    // DxbcSpvBuilder: SPIR-V builder shared by SM4/5 DXBC and DXIL emitters.
    ("src/dxbc/spv_builder.rs", SourceBucket::DxbcSpvBuilder),
    // DxbcSm45: SM4/5 DXBC bytecode decoder and emitter only.
    ("src/dxbc/decode.rs", SourceBucket::DxbcSm45),
    ("src/dxbc/emit.rs", SourceBucket::DxbcSm45),
    // DxilHeader: DXIL program header parser shared by DXIL and NOBC/FSSM.
    ("src/dxil/mod.rs", SourceBucket::DxilHeader),
    // Telemetry values compiled into both DXIL and FSSM modules.
    (
        "src/rt_control/telemetry_layout.rs",
        SourceBucket::DxilHeader,
    ),
    // Dxil: DXIL bitcode parser, IR, lowering, CFG, console ALU/mem, and scanner.
    ("src/dxil/audit.rs", SourceBucket::Dxil),
    ("src/dxil/bitcode", SourceBucket::Dxil),
    ("src/dxil/cfg.rs", SourceBucket::Dxil),
    ("src/dxil/consts.rs", SourceBucket::Dxil),
    ("src/dxil/emit", SourceBucket::Dxil),
    ("src/dxil/inline.rs", SourceBucket::Dxil),
    ("src/dxil/ir.rs", SourceBucket::Dxil),
    ("src/dxil/values.rs", SourceBucket::Dxil),
    ("src/dxil_cfg", SourceBucket::Dxil),
    ("src/dxil_console_alu.rs", SourceBucket::Dxil),
    ("src/dxil_console_mem.rs", SourceBucket::Dxil),
    ("src/dxil_i64.rs", SourceBucket::Dxil),
    ("src/dxil_ops.rs", SourceBucket::Dxil),
    ("src/dxil_scan.rs", SourceBucket::Dxil),
    // NobcFssm: console NOBC/FSSM unpacking, ISA patching, and VA rewrite passes.
    ("src/nobc_fssm", SourceBucket::NobcFssm),
    (
        "src/pipeline/spirv_meta/bounds_guard.rs",
        SourceBucket::NobcFssm,
    ),
    ("src/pipeline/spirv_meta/entry.rs", SourceBucket::NobcFssm),
    (
        "src/pipeline/spirv_meta/fssm_va_rewrite.rs",
        SourceBucket::NobcFssm,
    ),
    ("src/pipeline/spirv_meta/parse.rs", SourceBucket::NobcFssm),
    (
        "src/pipeline/spirv_meta/provenance.rs",
        SourceBucket::NobcFssm,
    ),
    (
        "src/pipeline/spirv_meta/psb_analysis.rs",
        SourceBucket::NobcFssm,
    ),
    (
        "src/pipeline/spirv_meta/ray_recorder.rs",
        SourceBucket::NobcFssm,
    ),
    (
        "src/pipeline/spirv_meta/va_table_guard.rs",
        SourceBucket::NobcFssm,
    ),
];

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_PKG_NAME");

    let pkg_name = env::var("CARGO_PKG_NAME").unwrap_or_default();
    let mut source_hashers: Vec<Sha256> = SourceBucket::ALL
        .iter()
        .map(|bucket| {
            let mut h = Sha256::new();
            h.update(SOURCE_BUCKET_DOMAIN);
            h.update(bucket.label().as_bytes());
            h.update(b"\0");
            h
        })
        .collect();
    let mut seen_entries = BTreeSet::new();

    for &(rel, bucket) in TRANSLATOR_FILES {
        assert!(
            seen_entries.insert(rel),
            "duplicate TRANSLATOR_FILES entry: {rel}"
        );
        let hasher = &mut source_hashers[bucket.index()];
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
                    .filter(|(norm, _)| !is_test_source(norm))
                    .collect();
                norm_files.sort_by(|a, b| a.0.cmp(&b.0));
                for (norm, file_path) in norm_files {
                    println!("cargo:rerun-if-changed={norm}");
                    hash_file(hasher, &norm, &file_path);
                }
            }
            Ok(_) => {
                println!("cargo:rerun-if-changed={rel}");
                hash_file(hasher, rel, path);
            }
            Err(_) => {
                println!("cargo:rerun-if-changed={rel}");
                hasher.update(rel.as_bytes());
                hasher.update(b"\0<missing>\0");
            }
        }
    }

    let mut source_digests = [[0u8; 32]; SourceBucket::ALL.len()];
    for (idx, hasher) in source_hashers.into_iter().enumerate() {
        source_digests[idx] = hasher.finalize();
    }

    // Cargo automatically rebuilds `build.rs` whenever the `gfx10-spv` build-dependency changes;
    // feed only the semantic compiler epoch into SharedCore so unrelated Gantry revisions keep
    // all 5 bucket fingerprints bit-for-bit identical. `SPIRV_BVH_EPOCH` is persisted separately
    // in the v6 disk header and gates only BVH-flagged entries at load time.
    let compiler_epoch = gfx10_spv::SPIRV_COMPILER_EPOCH;
    let bucket_fps = compute_bucket_fingerprints(&pkg_name, &source_digests, compiler_epoch);
    let combined_fp = compute_combined_fingerprint(&bucket_fps);

    // The Gantry revision is not part of any fingerprint: a new pin keeps every compiled module.
    // It only names the build whose refusals the disk cache believes.
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let lock = fs::read_to_string("../../Cargo.lock").unwrap_or_default();

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let out_path = out_dir.join("shader_cache_fingerprint.rs");
    let mut source = String::from(
        "/// Deterministic build-time per-bucket fingerprints for v6 scoped `.spvcache` invalidation.\n",
    );
    source.push_str(&format!(
        "pub const SHADER_CACHE_BUCKET_FINGERPRINTS: [[u8; 32]; {}] = [\n",
        bucket_fps.len()
    ));
    for (idx, digest) in bucket_fps.iter().enumerate() {
        source.push_str(&format!(
            "    // bucket {idx}: {}\n    [\n        ",
            BUCKET_NAMES[idx]
        ));
        for (i, byte) in digest.iter().enumerate() {
            if i > 0 && i % 8 == 0 {
                source.push_str("\n        ");
            }
            source.push_str(&format!("0x{byte:02x}, "));
        }
        source.push_str("\n    ],\n");
    }
    source.push_str("];\n\n");
    source.push_str(
        "/// Combined build-time fingerprint derived from all effective bucket fingerprints.\n",
    );
    source.push_str("pub const SHADER_CACHE_TRANSLATOR_FINGERPRINT: [u8; 32] = [\n    ");
    for (i, byte) in combined_fp.iter().enumerate() {
        if i > 0 && i % 8 == 0 {
            source.push_str("\n    ");
        }
        source.push_str(&format!("0x{byte:02x}, "));
    }
    source.push_str("\n];\n");
    source.push_str(&format!(
        "\n/// The locked source of `gfx10-spv`, which names its Gantry revision.\npub const \
         GANTRY_SOURCE: &str = {:?};\n",
        gantry_source(&lock)
    ));
    fs::write(&out_path, source).expect("write shader_cache_fingerprint.rs");
}

fn gantry_source(lock: &str) -> &str {
    lock.split("[[package]]")
        .find(|package| {
            package
                .lines()
                .any(|line| line.trim() == "name = \"gfx10-spv\"")
        })
        .and_then(|package| {
            package
                .lines()
                .find_map(|line| line.trim().strip_prefix("source = \""))
        })
        .map_or("", |source| source.trim_end_matches('"'))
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
        Ok(bytes) => hash_source_contents(hasher, &bytes),
        Err(_) => {
            hasher.update(b"<missing>\0");
        }
    }
}
