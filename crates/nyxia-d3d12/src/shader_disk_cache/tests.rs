use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gantry_host_api::pipeline::ShaderStage;

use super::format::{
    MAX_FAILURE_LABEL_BYTES, SHADER_CACHE_HEADER_LEN_V3, V4_CHUNK_DIR_ENTRY_LEN,
    V4_TARGET_CHUNK_UNCOMPRESSED_BYTES, WAL_CHUNK_HEADER_LEN, ZSTD_COMPRESSION_LEVEL,
    format_header_v3, format_wal_header, parse_header_v4,
};
use super::load::{intern_label_in, recover_failed_entry};
use super::save::{compress_entries_bounded, entry_priority_tier};
use super::*;
use crate::shader::{
    CachedGfx10Error, CachedShaderEntry, CachedShaderErrorKind, InlineStaticSampler,
    ParamWidthsSpec, SPIRV_MAGIC, ShaderBridgeError, ShaderCache, ShaderCacheKey,
};
use crate::shader_word_store::SpirvWordStore;

fn unique_temp_dir(label: &str) -> PathBuf {
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nyxia-shader-disk-cache-{label}-{}-{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn spirv_bytes(word_count: usize) -> Vec<u8> {
    let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    while words.len() < word_count {
        words.push(words.len() as u32);
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn repetitive_spirv_bytes(word_count: usize, tag: u32) -> Vec<u8> {
    let mut words = vec![SPIRV_MAGIC, 0x0001_0600, tag, 1, 0];
    while words.len() < word_count {
        let pattern = [0x0004_0015u32, 0x0001_0000, 0x0002_0020, 0x0000_0042];
        words.push(pattern[words.len() % pattern.len()]);
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn pseudo_random_spirv_bytes(word_count: usize, seed: u32) -> Vec<u8> {
    let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let mut state = seed.wrapping_add(0x9E37_79B9);
    while words.len() < word_count {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        words.push(state);
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn make_v3_file_bytes(
    fingerprint: [u8; 32],
    entry_count: u32,
    compressed: &[u8],
    uncompressed_len: u64,
) -> Vec<u8> {
    let hash = *blake3::hash(compressed).as_bytes();
    let header = format_header_v3(
        fingerprint,
        entry_count,
        compressed.len() as u64,
        uncompressed_len,
        &hash,
    );
    let mut out = Vec::with_capacity(SHADER_CACHE_HEADER_LEN_V3 + compressed.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(compressed);
    out
}

fn encode_v3_file(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
) -> Vec<u8> {
    let mut ordered: Vec<&(ShaderCacheKey, CachedShaderEntry)> = entries.iter().collect();
    ordered.sort_unstable_by_key(|(k, entry)| (entry_priority_tier(entry), *k));
    let (compressed, uncompressed_len) =
        compress_entries_bounded(&ordered, MAX_SHADER_CACHE_BYTES, false)
            .expect("compress v3")
            .expect("fits cap");
    make_v3_file_bytes(
        fingerprint,
        ordered.len() as u32,
        &compressed,
        uncompressed_len,
    )
}

#[test]
fn gfx10_shader_error_display_shapes_are_pinned() {
    // Disk recovery parses these exact `Display` shapes; a pinned Gantry bump that changes
    // them must fail here instead of silently degrading to generic cached labels.
    assert_eq!(
        gfx10_spv::ShaderError::NotDxbc.to_string(),
        "not a DXBC container"
    );
    assert_eq!(
        gfx10_spv::ShaderError::Malformed("pinned malformed msg").to_string(),
        "malformed shader: pinned malformed msg"
    );
    assert_eq!(
        gfx10_spv::ShaderError::Isa {
            offset: 0xDEAD_BEEF,
            reason: "pinned isa reason",
        }
        .to_string(),
        "GFX10 code at 0xdeadbeef: pinned isa reason"
    );
    assert_eq!(
        gfx10_spv::ShaderError::Unsupported {
            offset: 0xDEAD_BEEF,
            what: "pinned feature",
        }
        .to_string(),
        "GFX10 code at 0xdeadbeef: pinned feature is not supported"
    );
}

#[test]
fn intern_label_in_rejects_bad_labels_and_enforces_cap() {
    let mut set = HashSet::new();
    assert_eq!(intern_label_in(&mut set, "", 4), None);
    assert_eq!(intern_label_in(&mut set, "bad\nlabel", 4), None);
    assert_eq!(intern_label_in(&mut set, "bad\u{7f}label", 4), None);
    let oversized = "x".repeat(MAX_FAILURE_LABEL_BYTES + 1);
    assert_eq!(intern_label_in(&mut set, &oversized, 4), None);
    let max_ok = "y".repeat(MAX_FAILURE_LABEL_BYTES);
    assert_eq!(intern_label_in(&mut set, &max_ok, 4), Some(max_ok.as_str()));
    assert!(set.len() == 1);

    let first = intern_label_in(&mut set, "label one", 4).expect("interned");
    let again = intern_label_in(&mut set, "label one", 4).expect("existing");
    assert!(std::ptr::eq(first, again), "re-interning reuses the leak");
    intern_label_in(&mut set, "label two", 4).expect("interned");
    intern_label_in(&mut set, "label three", 4).expect("interned");
    assert_eq!(set.len(), 4);
    assert_eq!(intern_label_in(&mut set, "label four", 4), None);
    // Existing labels still resolve once the cap is reached.
    assert!(intern_label_in(&mut set, "label two", 4).is_some());
    assert_eq!(set.len(), 4);
}

fn failed_parts(entry: &CachedShaderEntry) -> (Option<&'static str>, Option<CachedGfx10Error>) {
    match entry {
        CachedShaderEntry::Failed {
            static_label,
            gfx10_error,
            ..
        } => (*static_label, gfx10_error.clone()),
        _ => panic!("expected Failed entry"),
    }
}

#[test]
fn recover_failed_entry_parses_gfx10_display_shapes() {
    let kind = CachedShaderErrorKind::Gfx10Spv;
    let recovered = |msg: &str| failed_parts(&recover_failed_entry(kind, msg)).1;
    assert_eq!(
        recovered("not a DXBC container"),
        Some(CachedGfx10Error::NotDxbc)
    );
    match recovered("malformed shader: recover malformed one") {
        Some(CachedGfx10Error::Malformed(msg)) => assert_eq!(msg, "recover malformed one"),
        other => panic!("unexpected {other:?}"),
    }
    match recovered("GFX10 code at 0xdeadbeef: recover isa reason") {
        Some(CachedGfx10Error::Isa { offset, reason }) => {
            assert_eq!(offset, 0);
            assert_eq!(reason, "recover isa reason");
        }
        other => panic!("unexpected {other:?}"),
    }
    match recovered("GFX10 code at 0x0: recover feature is not supported") {
        Some(CachedGfx10Error::Unsupported { offset, what }) => {
            assert_eq!(offset, 0);
            assert_eq!(what, "recover feature");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn recover_failed_entry_falls_back_to_generic_for_unrecognized_messages() {
    let gfx10_bad = [
        "",
        "gfx10_spv_error",
        "not a DXBC container ",
        "malformed shader: ",
        "malformed shader: bad\nline",
        "GFX10 code at 0x: no digits",
        "GFX10 code at 0xzz: not hex",
        "GFX10 code at 1234: missing 0x",
        "GFX10 code at 0x1ffffffffffffffff: too many digits",
        "GFX10 code at 0xab: ",
        "GFX10 code at 0xab:  is not supported",
        "GFX10 code at 0xab: ctl\u{1b}char",
        "GFX10 code at 0xab no separator",
    ];
    for msg in gfx10_bad {
        let entry = recover_failed_entry(CachedShaderErrorKind::Gfx10Spv, msg);
        assert_eq!(failed_parts(&entry), (None, None), "msg={msg:?}");
        // Original message is preserved verbatim for the generic fallback.
        match &entry {
            CachedShaderEntry::Failed { message, .. } => assert_eq!(message, msg),
            _ => unreachable!(),
        }
    }
    let oversized = "z".repeat(MAX_FAILURE_LABEL_BYTES + 1);
    for kind in [
        CachedShaderErrorKind::Malformed,
        CachedShaderErrorKind::Unsupported,
        CachedShaderErrorKind::UnsupportedDxil,
    ] {
        for msg in ["", "tab\there", "nl\nhere", oversized.as_str()] {
            let entry = recover_failed_entry(kind, msg);
            assert_eq!(failed_parts(&entry), (None, None), "msg={msg:?}");
        }
    }
    let oversized_gfx10 = format!("malformed shader: {oversized}");
    let entry = recover_failed_entry(CachedShaderErrorKind::Gfx10Spv, &oversized_gfx10);
    assert_eq!(failed_parts(&entry), (None, None));
}

#[test]
fn failed_entries_round_trip_exact_static_labels_through_disk() {
    use crate::shader::{ShaderCompileOptions, ShaderCompileResult};
    use crate::trace::{PsoFailureCategory, PsoTraceStage, classify_shader_bridge_error};

    let cases: Vec<(ShaderBridgeError, PsoFailureCategory, &'static str)> = vec![
        (
            ShaderBridgeError::Malformed("rt malformed label"),
            PsoFailureCategory::MalformedShader,
            "rt malformed label",
        ),
        (
            ShaderBridgeError::Unsupported("rt unsupported label"),
            PsoFailureCategory::UnsupportedShader,
            "rt unsupported label",
        ),
        (
            ShaderBridgeError::UnsupportedDxil("rt unsupported dxil label"),
            PsoFailureCategory::UnsupportedDxil,
            "rt unsupported dxil label",
        ),
        (
            ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::NotDxbc),
            PsoFailureCategory::Gfx10SpvError,
            "not a DXBC container",
        ),
        (
            ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Malformed("rt gfx10 malformed")),
            PsoFailureCategory::Gfx10SpvError,
            "rt gfx10 malformed",
        ),
        (
            ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Isa {
                offset: 0xDEAD_BEEF,
                reason: "rt gfx10 isa reason",
            }),
            PsoFailureCategory::Gfx10SpvError,
            "rt gfx10 isa reason",
        ),
        (
            ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Unsupported {
                offset: 0xDEAD_BEEF,
                what: "rt gfx10 feature",
            }),
            PsoFailureCategory::Gfx10SpvError,
            "rt gfx10 feature",
        ),
    ];

    let dir = unique_temp_dir("failed-label-roundtrip");
    let path = dir.join("shaders.spvcache");
    let blob = |i: usize| vec![0xA0 + i as u8, 0x11, 0x22, 0x33, 0x44, 0x55];
    let translate_with = |cache: &ShaderCache, i: usize, err: Option<ShaderBridgeError>| {
        cache.get_or_compile_with_translator(
            &blob(i),
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
            1024,
            |_| match err {
                Some(e) => Err(e),
                None => panic!("reloaded failure must be served from cache"),
            },
        )
    };

    let cache = ShaderCache::new();
    let mut fresh_labels = Vec::new();
    for (i, (err, cat, label)) in cases.into_iter().enumerate() {
        let res: Result<ShaderCompileResult, ShaderBridgeError> =
            translate_with(&cache, i, Some(err));
        let err = res.err().expect("fresh failure");
        assert_eq!(classify_shader_bridge_error(&err), (cat, label));
        fresh_labels.push((cat, label));
    }
    cache.save_to_path(&path).expect("save cache");

    let (reloaded, outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(outcome.loaded_failed as usize, fresh_labels.len());
    for (i, (cat, label)) in fresh_labels.into_iter().enumerate() {
        let err = translate_with(&reloaded, i, None)
            .err()
            .expect("cached failure");
        assert_eq!(classify_shader_bridge_error(&err), (cat, label), "case {i}");
        let (_, reason) = classify_shader_bridge_error(&err);
        let info = crate::pipeline::UnavailablePsoInfo {
            stage: PsoTraceStage::Compute,
            ordinal: Some(1),
            reason,
        };
        assert_eq!(info.reason, label, "case {i}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tampered_failed_labels_round_trip_to_generic_cached_labels() {
    use crate::shader::ShaderCompileOptions;
    use crate::trace::classify_shader_bridge_error;

    let oversized: &'static str = "q".repeat(MAX_FAILURE_LABEL_BYTES + 1).leak();
    let bad_labels: [&'static str; 3] = ["bad\nlabel", "ctl\u{1b}[0mlabel", oversized];
    let dir = unique_temp_dir("failed-label-tamper");
    let path = dir.join("shaders.spvcache");
    let cache = ShaderCache::new();
    for (i, label) in bad_labels.iter().enumerate() {
        let blob = vec![0xB0 + i as u8, 0x01, 0x02, 0x03, 0x04];
        let res = cache.get_or_compile_with_translator(
            &blob,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
            1024,
            |_| Err(ShaderBridgeError::Malformed(label)),
        );
        assert!(res.is_err());
    }
    cache.save_to_path(&path).expect("save cache");
    let (reloaded, outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    for i in 0..bad_labels.len() {
        let blob = vec![0xB0 + i as u8, 0x01, 0x02, 0x03, 0x04];
        let err = reloaded
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                1024,
                |_| panic!("reloaded failure must be served from cache"),
            )
            .err()
            .expect("cached failure");
        assert_eq!(
            classify_shader_bridge_error(&err).1,
            "cached malformed shader error",
            "case {i}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn round_trip_compiled_budget_and_failed_entries_with_compression() {
    let dir = unique_temp_dir("roundtrip");
    let path = dir.join("nested").join("shaders.spvcache");

    let ok_blob = repetitive_spirv_bytes(1024, 1);
    let big_blob = spirv_bytes(1025);
    let bad_blob = [0xDE, 0xAD, 0xBE, 0xEF];

    let cache = ShaderCache::new();
    assert!(!cache.is_dirty());

    let compiled = cache
        .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 1024)
        .expect("ok compile");
    assert!(!compiled.cache_hit);
    assert_eq!(compiled.words.len(), 1024);

    for i in 2..10u32 {
        let blob = repetitive_spirv_bytes(1024, i);
        cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 1024)
            .expect("compiled entry");
    }

    let over = cache
        .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1024)
        .expect("over budget");
    assert!(!over.cache_hit);
    assert!(over.words.is_empty());
    assert_eq!(over.exceeded_budget_words, Some(1025));

    let err = cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
    assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));

    assert!(cache.is_dirty());
    let saved = cache.save_to_path(&path).expect("save cache");
    assert!(saved.saved);
    assert_eq!(saved.saved_entries, 11);
    assert!(saved.saved_bytes > SHADER_CACHE_HEADER_LEN as u64);
    assert!(!saved.truncated_at_cap);
    assert!(!cache.is_dirty());

    // Verify v4 header fields and >3x compression ratio against uncompressed payload.
    let raw = fs::read(&path).expect("read saved file");
    let parsed = parse_header_v4(&raw).expect("parse v4 header");
    assert_eq!(parsed.format_version, 4);
    assert_ne!(parsed.base_generation, 0);
    assert_eq!(parsed.entry_count, 11);
    assert!(parsed.chunk_count >= 1);
    assert!(
        parsed.uncompressed_len > parsed.compressed_len.saturating_mul(3),
        "expected >3x zstd compression ratio: uncompressed={} compressed={}",
        parsed.uncompressed_len,
        parsed.compressed_len
    );
    assert!(
        saved.saved_bytes * 3 < parsed.uncompressed_len,
        "expected total file bytes < 1/3 of uncompressed payload: file={} uncompressed={}",
        saved.saved_bytes,
        parsed.uncompressed_len
    );

    let saved_clean = cache.save_to_path(&path).expect("clean save");
    assert!(!saved_clean.saved);
    assert_eq!(saved_clean.saved_bytes, 0);

    let info = inspect_shader_cache_header(&path).expect("header info");
    assert_eq!(info.entry_count, 11);
    assert_eq!(info.file_bytes, saved.saved_bytes);
    assert!(info.matches_current_build);

    let (reloaded, outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(outcome.loaded_compiled, 9);
    assert_eq!(outcome.loaded_exceeded_budget, 1);
    assert_eq!(outcome.loaded_failed, 1);
    assert!(!reloaded.is_dirty());
    assert_eq!(reloaded.len(), 11);

    let ok_hit = reloaded
        .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 1024)
        .expect("reloaded compiled hit");
    assert!(ok_hit.cache_hit);
    assert_eq!(ok_hit.words, compiled.words);
    assert_eq!(ok_hit.exceeded_budget_words, None);

    let big_hit = reloaded
        .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1024)
        .expect("reloaded budget hit");
    assert!(big_hit.cache_hit);
    assert!(big_hit.words.is_empty());
    assert_eq!(big_hit.exceeded_budget_words, Some(1025));

    let bad_hit = reloaded.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
    assert!(matches!(bad_hit, Err(ShaderBridgeError::Unsupported(_))));
    assert_eq!(reloaded.negative_hits(), 1);
    assert_eq!(reloaded.budget_hits(), 1);
    assert_eq!(reloaded.hits(), 3);
    assert_eq!(reloaded.misses(), 0);

    let big_raised = reloaded
        .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1025)
        .expect("raised budget recompiles");
    assert!(!big_raised.cache_hit);
    assert_eq!(big_raised.exceeded_budget_words, None);
    assert_eq!(big_raised.words.len(), 1025);
    assert!(reloaded.is_dirty());
    assert_eq!(reloaded.misses(), 1);

    let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["shaders.spvcache"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn param_widths_presence_fidelity_none_vs_empty_vs_half() {
    let dir = unique_temp_dir("param-widths");
    let path = dir.join("pw.spvcache");

    let half_spec = ParamWidthsSpec::from_rows([(0, 0b0011, 0b0111), (3, 0b0001, 0b0001)])
        .expect("valid half spec");
    let k_none: ShaderCacheKey = ([0x10; 32], 1);
    let k_empty: ShaderCacheKey = ([0x20; 32], 1);
    let k_half: ShaderCacheKey = ([0x30; 32], 1);
    let k_memo: ShaderCacheKey = ([0x40; 32], 1);

    let memo_slot = CachedShaderEntry::new_param_widths_slot(None);
    // Simulate lazy memoization via OnceLock::set after initial insertion (as #746 does).
    memo_slot.set(half_spec).expect("memoize");

    let entries = vec![
        (
            k_none,
            CachedShaderEntry::Compiled {
                words: SpirvWordStore::from_words(Arc::new(vec![
                    SPIRV_MAGIC,
                    0x0001_0600,
                    0,
                    1,
                    0,
                ])),
                required_subgroup_size: None,
                inline_static_samplers: Arc::new(Vec::new()),
                param_widths: CachedShaderEntry::new_param_widths_slot(None),
            },
        ),
        (
            k_empty,
            CachedShaderEntry::Compiled {
                words: SpirvWordStore::from_words(Arc::new(vec![
                    SPIRV_MAGIC,
                    0x0001_0600,
                    0,
                    2,
                    0,
                ])),
                required_subgroup_size: None,
                inline_static_samplers: Arc::new(Vec::new()),
                param_widths: CachedShaderEntry::new_param_widths_slot(Some(
                    ParamWidthsSpec::EMPTY,
                )),
            },
        ),
        (
            k_half,
            CachedShaderEntry::Compiled {
                words: SpirvWordStore::from_words(Arc::new(vec![
                    SPIRV_MAGIC,
                    0x0001_0600,
                    0,
                    3,
                    0,
                ])),
                required_subgroup_size: Some(32),
                inline_static_samplers: Arc::new(Vec::new()),
                param_widths: CachedShaderEntry::new_param_widths_slot(Some(half_spec)),
            },
        ),
        (
            k_memo,
            CachedShaderEntry::Compiled {
                words: SpirvWordStore::from_words(Arc::new(vec![
                    SPIRV_MAGIC,
                    0x0001_0600,
                    0,
                    4,
                    0,
                ])),
                required_subgroup_size: None,
                inline_static_samplers: Arc::new(Vec::new()),
                param_widths: memo_slot,
            },
        ),
    ];

    let (encoded, save_outcome) = encode_shader_cache_entries(
        &entries,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        MAX_SHADER_CACHE_BYTES,
    )
    .expect("encode v4");
    assert!(save_outcome.saved);
    assert_eq!(save_outcome.saved_entries, 4);
    fs::write(&path, &encoded).expect("write v4");

    let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    let (_, got) = reloaded.snapshot_entries_with_gen();
    let by_key: HashMap<_, _> = got.into_iter().collect();

    let pw_of = |key: &ShaderCacheKey| match by_key.get(key).expect("present") {
        CachedShaderEntry::Compiled { param_widths, .. } => param_widths.get().copied(),
        _ => panic!("expected Compiled"),
    };

    assert_eq!(pw_of(&k_none), None);
    assert_eq!(pw_of(&k_empty), Some(ParamWidthsSpec::EMPTY));
    assert_eq!(pw_of(&k_half), Some(half_spec));
    assert_eq!(pw_of(&k_memo), Some(half_spec));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v3_read_migration_loads_seamlessly_and_upgrades_to_v4_on_checkpoint() {
    let dir = unique_temp_dir("v3-migrate");
    let path = dir.join("warm.spvcache");

    let inline_samplers = vec![InlineStaticSampler {
        words: [0x0000_0092, 0x00F0_0000, 0x0850_0000, 0x4000_0000],
        is_compare: true,
    }];
    let k1: ShaderCacheKey = ([0xAA; 32], 1);
    let words1 = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, 42];
    let v3_entries = vec![(
        k1,
        CachedShaderEntry::Compiled {
            words: SpirvWordStore::from_words(Arc::new(words1.clone())),
            required_subgroup_size: Some(64),
            inline_static_samplers: Arc::new(inline_samplers.clone()),
            param_widths: CachedShaderEntry::new_param_widths_slot(None),
        },
    )];
    let v3_bytes = encode_v3_file(&v3_entries, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    fs::write(&path, &v3_bytes).expect("write legacy v3");

    // Header-only inspection recognizes v3 with matching fingerprint.
    let info = inspect_shader_cache_header(&path).expect("inspect v3");
    assert_eq!(info.entry_count, 1);
    assert!(info.matches_current_build);

    // Load migrates v3 seamlessly without forcing recompilation.
    let (reloaded, outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(outcome.loaded_compiled, 1);
    assert_eq!(reloaded.len(), 1);
    assert_eq!(reloaded.wal_state().base_generation, 0);

    let (_, got) = reloaded.snapshot_entries_with_gen();
    match &got[0].1 {
        CachedShaderEntry::Compiled {
            words,
            required_subgroup_size,
            inline_static_samplers: got_samplers,
            param_widths,
        } => {
            assert_eq!(
                words.materialize().expect("materialize").as_slice(),
                words1.as_slice()
            );
            assert_eq!(*required_subgroup_size, Some(64));
            assert_eq!(got_samplers.as_slice(), inline_samplers.as_slice());
            assert_eq!(param_widths.get().copied(), None);
        }
        _ => panic!("expected Compiled"),
    }

    // Inserting a new entry and checkpointing upgrades base file to v4 (no orphan WAL).
    let blob2 = spirv_bytes(8);
    reloaded
        .get_or_compile_with_root_info(&blob2, ShaderStage::Compute, None)
        .expect("compile blob2");
    let saved = reloaded.checkpoint_to_path(&path).expect("upgrade to v4");
    assert!(saved.saved);
    assert_eq!(saved.saved_entries, 2);
    assert!(!sibling_shader_cache_wal_path(&path).exists());
    let raw_v4 = fs::read(&path).expect("read upgraded v4");
    let hdr_v4 = parse_header_v4(&raw_v4).expect("parse v4 header");
    assert_eq!(hdr_v4.format_version, 4);
    assert_ne!(hdr_v4.base_generation, 0);

    // Reload upgraded v4 -> both entries preserved.
    let (reloaded2, outcome2) = ShaderCache::load_from_path(&path);
    assert_eq!(outcome2.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(reloaded2.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_chunk_parallel_round_trip_and_corrupt_chunk_fail_closed() {
    let dir = unique_temp_dir("multichunk");
    let path = dir.join("chunks.spvcache");

    let mut entries = Vec::new();
    for i in 0..16u32 {
        let mut key = [0u8; 32];
        key[0..4].copy_from_slice(&i.to_le_bytes());
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, i, 1, 0];
        words.resize(128, i.wrapping_mul(0x0101_0101));
        entries.push((
            (key, 2u8),
            CachedShaderEntry::Compiled {
                words: SpirvWordStore::from_words(Arc::new(words)),
                required_subgroup_size: None,
                inline_static_samplers: Arc::new(Vec::new()),
                param_widths: CachedShaderEntry::new_param_widths_slot(Some(
                    ParamWidthsSpec::EMPTY,
                )),
            },
        ));
    }

    // Force multiple small chunks (~400 B each -> 8+ chunks).
    let (encoded, save_outcome) = encode_shader_cache_entries_with_chunk_target(
        &entries,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        MAX_SHADER_CACHE_BYTES,
        400,
    )
    .expect("encode multi-chunk");
    assert!(save_outcome.saved);
    let hdr = parse_header_v4(&encoded).expect("header");
    assert!(
        hdr.chunk_count >= 4,
        "expected multi-chunk file, got {} chunks",
        hdr.chunk_count
    );

    let (decoded, dec_outcome) =
        decode_shader_cache_bytes(&encoded, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    assert_eq!(dec_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(dec_outcome.loaded_compiled, 16);
    assert_eq!(decoded.len(), 16);

    let (_, got) = decoded.snapshot_entries_with_gen();
    let got_map: HashMap<_, _> = got.into_iter().collect();
    for (k, orig) in &entries {
        let (orig_words, orig_pw) = match orig {
            CachedShaderEntry::Compiled {
                words,
                param_widths,
                ..
            } => (words, param_widths.get().copied()),
            _ => unreachable!(),
        };
        let (got_words, got_pw) = match got_map.get(k).expect("key present") {
            CachedShaderEntry::Compiled {
                words,
                param_widths,
                ..
            } => (words, param_widths.get().copied()),
            _ => unreachable!(),
        };
        assert_eq!(
            got_words.materialize().expect("materialize got").as_slice(),
            orig_words
                .materialize()
                .expect("materialize orig")
                .as_slice()
        );
        assert_eq!(got_pw, orig_pw);
    }

    // Flip a byte in the final chunk payload -> ChecksumMismatch (fail-closed whole file).
    let mut corrupt_chunk = encoded.clone();
    let last = corrupt_chunk.len() - 1;
    corrupt_chunk[last] ^= 0x40;
    let (bad_cache, bad_outcome) =
        decode_shader_cache_bytes(&corrupt_chunk, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    assert_eq!(
        bad_outcome.status,
        ShaderDiskCacheLoadStatus::ChecksumMismatch
    );
    assert!(bad_cache.is_empty());

    // Over-declared summed uncompressed_len -> Oversize BEFORE spawning workers.
    let mut oversize = encoded.clone();
    oversize[68..76]
        .copy_from_slice(&((MAX_SHADER_CACHE_UNCOMPRESSED_BYTES as u64) + 1).to_le_bytes());
    let (ov_cache, ov_outcome) =
        decode_shader_cache_bytes(&oversize, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    assert_eq!(ov_outcome.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(ov_cache.is_empty());

    fs::write(&path, &encoded).expect("write multi-chunk");
    let (reloaded, ro) = ShaderCache::load_from_path(&path);
    assert_eq!(ro.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(reloaded.len(), 16);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wal_incremental_append_tail_recovery_stale_gen_and_compaction() {
    let dir = unique_temp_dir("wal");
    let path = dir.join("cache.spvcache");
    let wal_path = sibling_shader_cache_wal_path(&path);

    // 1. Seed initial v4 base with 1 entry.
    let cache = ShaderCache::new();
    let b0 = repetitive_spirv_bytes(64, 0);
    cache
        .get_or_compile_with_root_info(&b0, ShaderStage::Compute, None)
        .expect("b0");
    let base_save = cache.checkpoint_to_path(&path).expect("initial v4 base");
    assert!(base_save.saved);
    assert!(path.exists());
    assert!(!wal_path.exists());
    let base_gen_1 = parse_header_v4(&fs::read(&path).unwrap())
        .unwrap()
        .base_generation;

    // 2. Append two incremental WAL batches without rewriting the base file.
    let b1 = repetitive_spirv_bytes(64, 1);
    cache
        .get_or_compile_with_root_info(&b1, ShaderStage::Vertex, None)
        .expect("b1");
    let wal1 = cache.checkpoint_to_path(&path).expect("wal1");
    assert!(wal1.saved);
    assert_eq!(wal1.saved_entries, 1);
    assert!(wal_path.exists());
    assert_eq!(
        parse_header_v4(&fs::read(&path).unwrap())
            .unwrap()
            .base_generation,
        base_gen_1
    );

    let b2 = repetitive_spirv_bytes(64, 2);
    cache
        .get_or_compile_with_root_info(&b2, ShaderStage::Fragment, None)
        .expect("b2");
    let wal2 = cache.checkpoint_to_path(&path).expect("wal2");
    assert!(wal2.saved);
    assert_eq!(wal2.saved_entries, 1);

    // 3. Reload recovers base + both WAL batches (3 entries total).
    let (reloaded, outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(outcome.loaded_compiled, 3);
    assert_eq!(reloaded.len(), 3);

    // 4. Corrupt/truncated tail on WAL stops replay cleanly and is truncated on next append.
    let good_wal_len = fs::metadata(&wal_path).unwrap().len();
    let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
    f.write_all(b"partial-tail-junk").unwrap();
    drop(f);

    let (rec, rec_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(rec_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(rec.len(), 3);
    assert!(rec.wal_state().wal_needs_truncate);
    assert_eq!(rec.wal_state().wal_valid_len, good_wal_len);

    let b3 = repetitive_spirv_bytes(64, 3);
    rec.get_or_compile_with_root_info(&b3, ShaderStage::Compute, None)
        .expect("b3");
    let wal3 = rec.checkpoint_to_path(&path).expect("wal3 after truncate");
    assert!(wal3.saved);
    assert_eq!(wal3.saved_entries, 1);

    let (rec2, rec2_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(rec2_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(rec2.len(), 4);

    // 5. Compaction threshold rewrites base with a new generation and removes `.wal`.
    let b4 = repetitive_spirv_bytes(64, 4);
    rec2.get_or_compile_with_root_info(&b4, ShaderStage::Compute, None)
        .expect("b4");
    let compacted = checkpoint_shader_cache_to_path_with_threshold(
        &rec2,
        &path,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        1, // force compaction
        V4_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
    .expect("compact");
    assert!(compacted.saved);
    assert_eq!(compacted.saved_entries, 5);
    assert!(!wal_path.exists());
    let base_gen_2 = parse_header_v4(&fs::read(&path).unwrap())
        .unwrap()
        .base_generation;
    assert_ne!(base_gen_2, base_gen_1);

    // 6. Stale-generation WAL left behind (crash window between rename and unlink) is ignored.
    let b_stale = repetitive_spirv_bytes(64, 99);
    let stale_key = (*blake3::hash(&b_stale).as_bytes(), 2u8);
    let stale_entry = CachedShaderEntry::Compiled {
        words: SpirvWordStore::from_words(Arc::new(vec![SPIRV_MAGIC, 0x0001_0600, 99, 1, 0])),
        required_subgroup_size: None,
        inline_static_samplers: Arc::new(Vec::new()),
        param_widths: CachedShaderEntry::new_param_widths_slot(None),
    };
    let stale_items = vec![(stale_key, stale_entry)];
    let stale_refs: Vec<_> = stale_items.iter().collect();
    let (stale_comp, stale_uncomp) =
        compress_entries_bounded(&stale_refs, MAX_SHADER_CACHE_BYTES, true)
            .unwrap()
            .unwrap();
    let stale_hash = *blake3::hash(&stale_comp).as_bytes();
    let stale_hdr = format_wal_header(
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        base_gen_1, // stale!
        1,
        stale_comp.len() as u64,
        stale_uncomp,
        &stale_hash,
    );
    let mut stale_bytes = Vec::new();
    stale_bytes.extend_from_slice(&stale_hdr);
    stale_bytes.extend_from_slice(&stale_comp);
    fs::write(&wal_path, &stale_bytes).expect("write stale wal");

    let (after_stale, after_stale_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(
        after_stale_outcome.status,
        ShaderDiskCacheLoadStatus::Loaded
    );
    assert_eq!(after_stale.len(), 5);

    // 7. Mismatched-fingerprint WAL is also ignored.
    let mut bad_fp = SHADER_CACHE_TRANSLATOR_FINGERPRINT;
    bad_fp[0] ^= 0xFF;
    let bad_fp_hdr = format_wal_header(
        bad_fp,
        base_gen_2,
        1,
        stale_comp.len() as u64,
        stale_uncomp,
        &stale_hash,
    );
    let mut bad_fp_bytes = Vec::new();
    bad_fp_bytes.extend_from_slice(&bad_fp_hdr);
    bad_fp_bytes.extend_from_slice(&stale_comp);
    fs::write(&wal_path, &bad_fp_bytes).expect("write bad fp wal");

    let (after_bad_fp, after_bad_fp_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(
        after_bad_fp_outcome.status,
        ShaderDiskCacheLoadStatus::Loaded
    );
    assert_eq!(after_bad_fp.len(), 5);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn priority_truncation_preserves_negative_and_budget_entries_before_compiled() {
    let dir = unique_temp_dir("priority-cap");
    let path = dir.join("priority.spvcache");
    let cache = ShaderCache::new();

    for seed in 0..6u32 {
        let blob = pseudo_random_spirv_bytes(256, seed);
        cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 256)
            .expect("compile pseudo-random spirv");
    }

    let mut budget_blobs = Vec::new();
    for i in 0..4usize {
        let blob = spirv_bytes(300 + i);
        let res = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Vertex, None, 256)
            .expect("over budget");
        assert_eq!(res.exceeded_budget_words, Some(300 + i));
        budget_blobs.push(blob);
    }

    let mut failed_blobs = Vec::new();
    for i in 0..3u8 {
        let blob = [0xDE, 0xAD, 0xBE, i];
        let err = cache.get_or_compile_with_root_info(&blob, ShaderStage::Fragment, None);
        assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));
        failed_blobs.push(blob);
    }

    let tight_cap = 2200usize;
    let outcome = save_shader_cache_to_path_with_cap_and_fp(
        &cache,
        &path,
        tight_cap,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    )
    .expect("priority bounded save");
    assert!(outcome.saved);
    assert!(outcome.truncated_at_cap);
    assert!(outcome.saved_bytes <= tight_cap as u64);
    assert!(outcome.saved_entries >= 7);
    assert!(outcome.saved_entries < 13);

    let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(load_outcome.loaded_exceeded_budget, 4);
    assert_eq!(load_outcome.loaded_failed, 3);
    assert!(load_outcome.loaded_compiled < 6);
    assert_eq!(reloaded.len() as u64, outcome.saved_entries);

    for (i, blob) in budget_blobs.iter().enumerate() {
        let hit = reloaded
            .get_or_compile_with_root_info_and_budget(blob, ShaderStage::Vertex, None, 256)
            .expect("budget entry preserved");
        assert!(hit.cache_hit);
        assert_eq!(hit.exceeded_budget_words, Some(300 + i));
    }
    for blob in &failed_blobs {
        let err = reloaded.get_or_compile_with_root_info(blob, ShaderStage::Fragment, None);
        assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_legacy_v1_v2_corrupt_zstd_trailing_and_decompression_bomb() {
    let dir = unique_temp_dir("fail-closed");
    let path = dir.join("cache.spvcache");

    let (missing_cache, missing_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(missing_outcome.status, ShaderDiskCacheLoadStatus::Missing);
    assert!(missing_cache.is_empty());

    // Legacy v1 header -> VersionMismatch.
    let mut legacy_v1_short = vec![0u8; 88];
    legacy_v1_short[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
    legacy_v1_short[8..12].copy_from_slice(&1u32.to_le_bytes());
    legacy_v1_short[12..44].copy_from_slice(&SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    fs::write(&path, &legacy_v1_short).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
    assert!(c.is_empty());
    assert!(inspect_shader_cache_header(&path).is_none());

    // Legacy v2 header -> VersionMismatch.
    let mut legacy_v2 = vec![0u8; 128];
    legacy_v2[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
    legacy_v2[8..12].copy_from_slice(&2u32.to_le_bytes());
    legacy_v2[12..44].copy_from_slice(&SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    fs::write(&path, &legacy_v2).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
    assert!(c.is_empty());
    assert!(
        !inspect_shader_cache_header(&path)
            .unwrap()
            .matches_current_build
    );

    let blob = spirv_bytes(6);
    let cache = ShaderCache::new();
    cache
        .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
        .expect("compile");
    let saved = cache.save_to_path(&path).expect("save");
    assert!(saved.saved);
    let valid = fs::read(&path).expect("read valid");

    // Bad magic.
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0xFF;
    fs::write(&path, &bad_magic).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    // Bad version.
    let mut bad_ver = valid.clone();
    bad_ver[8..12].copy_from_slice(&(SHADER_CACHE_FORMAT_VERSION + 1).to_le_bytes());
    fs::write(&path, &bad_ver).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
    assert!(c.is_empty());

    // Mismatched fingerprint.
    let mut bad_fp = valid.clone();
    bad_fp[12] ^= 0x01;
    fs::write(&path, &bad_fp).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::FingerprintMismatch);
    assert!(c.is_empty());
    assert!(
        !inspect_shader_cache_header(&path)
            .unwrap()
            .matches_current_build
    );

    // Truncated file.
    fs::write(&path, &valid[..10]).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    fs::write(&path, &valid[..valid.len() - 1]).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    // Trailing garbage byte.
    let mut trailing = valid.clone();
    trailing.push(0xAA);
    fs::write(&path, &trailing).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    // Flipped payload bit -> ChecksumMismatch.
    let mut flipped = valid.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x80;
    fs::write(&path, &flipped).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::ChecksumMismatch);
    assert!(c.is_empty());

    // Valid v3 checksum wrapping corrupt zstd bytes -> Corrupt.
    let corrupt_zstd = b"not-a-valid-zstd-frame";
    let corrupt_zstd_file =
        make_v3_file_bytes(SHADER_CACHE_TRANSLATOR_FINGERPRINT, 0, corrupt_zstd, 0);
    fs::write(&path, &corrupt_zstd_file).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    // Decompression bomb under-declared -> Corrupt.
    let bomb_raw = vec![0u8; 256 * 1024];
    let bomb_compressed = zstd::bulk::compress(&bomb_raw, ZSTD_COMPRESSION_LEVEL).unwrap();
    let bomb_underdeclared = make_v3_file_bytes(
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        0,
        &bomb_compressed,
        1024,
    );
    fs::write(&path, &bomb_underdeclared).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    // Decompression bomb exceeding cap -> Oversize.
    let bomb_capped = make_v3_file_bytes(
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        0,
        &bomb_compressed,
        bomb_raw.len() as u64,
    );
    fs::write(&path, &bomb_capped).unwrap();
    let (c, o) = load_shader_cache_from_path_with_caps_and_fp(
        &path,
        MAX_SHADER_CACHE_BYTES,
        64 * 1024,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    );
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Oversize);
    assert!(c.is_empty());

    // Forged huge entry_count with valid checksum -> Corrupt (no unbounded allocation).
    let forged_count_file = make_v3_file_bytes(
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        u32::MAX,
        &bomb_compressed,
        bomb_raw.len() as u64,
    );
    fs::write(&path, &forged_count_file).unwrap();
    let (c, o) = ShaderCache::load_from_path(&path);
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
    assert!(c.is_empty());

    // Oversize compressed file cap -> Oversize.
    fs::write(&path, &valid).unwrap();
    let (c, o) = load_shader_cache_from_path_with_cap_and_fp(
        &path,
        valid.len() - 1,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    );
    assert_eq!(o.status, ShaderDiskCacheLoadStatus::Oversize);
    assert!(c.is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn save_respects_max_bytes_cap_and_sibling_path_helper() {
    let dir = unique_temp_dir("cap");
    let path = dir.join("bounded.spvcache");

    let cache = ShaderCache::new();
    for i in 0..8u32 {
        let blob = pseudo_random_spirv_bytes(64, 100 + i);
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile");
    }
    let outcome = save_shader_cache_to_path_with_cap_and_fp(
        &cache,
        &path,
        1024,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    )
    .expect("bounded save");
    assert!(outcome.saved);
    assert!(outcome.truncated_at_cap);
    assert!(outcome.saved_bytes <= 1024);
    assert!(outcome.saved_entries < 8);
    assert!(outcome.saved_entries > 0);

    let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(reloaded.len() as u64, outcome.saved_entries);

    let (_, entries) = cache.snapshot_entries_with_gen();
    let (encoded, enc_outcome) =
        encode_shader_cache_entries(&entries, SHADER_CACHE_TRANSLATOR_FINGERPRINT, 1024)
            .expect("encode");
    assert!(enc_outcome.truncated_at_cap);
    assert_eq!(encoded.len() as u64, enc_outcome.saved_bytes);
    let (decoded, dec_outcome) =
        decode_shader_cache_bytes(&encoded, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
    assert_eq!(dec_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(decoded.len() as u64, enc_outcome.saved_entries);

    let pc = Path::new("vk_pipeline_cache.bin");
    assert_eq!(
        sibling_shader_cache_path(pc),
        PathBuf::from("vk_pipeline_cache.bin.spvcache")
    );
    assert_eq!(
        sibling_shader_cache_wal_path(&sibling_shader_cache_path(pc)),
        PathBuf::from("vk_pipeline_cache.bin.spvcache.wal")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn generation_dirty_tracking_preserves_concurrent_inserts() {
    let dir = unique_temp_dir("gen-dirty");
    let path = dir.join("gen.spvcache");

    let cache = ShaderCache::new();
    assert!(!cache.is_dirty());

    let blob1 = spirv_bytes(6);
    let blob2 = spirv_bytes(7);
    cache
        .get_or_compile_with_root_info(&blob1, ShaderStage::Compute, None)
        .expect("compile blob1");
    assert!(cache.is_dirty());

    let (gen1, entries1) = cache.snapshot_entries_with_gen();
    assert_eq!(entries1.len(), 1);

    cache
        .get_or_compile_with_root_info(&blob2, ShaderStage::Vertex, None)
        .expect("compile blob2");

    cache.mark_saved(gen1);
    assert!(cache.is_dirty());

    let outcome = cache.save_to_path(&path).expect("save both entries");
    assert!(outcome.saved);
    assert_eq!(outcome.saved_entries, 2);
    assert!(!cache.is_dirty());

    let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(reloaded.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn constants_match_v4_limits() {
    assert_eq!(SHADER_CACHE_FORMAT_VERSION, 4);
    assert_eq!(SHADER_CACHE_HEADER_LEN, 76);
    assert_eq!(V4_CHUNK_DIR_ENTRY_LEN, 52);
    assert_eq!(WAL_CHUNK_HEADER_LEN, 104);
    assert_eq!(SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES, 64 * 1024 * 1024);
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(MAX_SHADER_CACHE_BYTES, 2 * 1024 * 1024 * 1024);
        assert_eq!(MAX_SHADER_CACHE_UNCOMPRESSED_BYTES, 8 * 1024 * 1024 * 1024);
    }
}

mod runtime_wiring_tests {
    use std::sync::Arc;

    use gantry_host_api::pipeline::ShaderStage;

    use crate::device::ID3D12Device;
    use crate::dxgi::FrameSink;
    use crate::exports::{D3D12RuntimeContext, win64_d3d12_create_device};
    use crate::shader::{SPIRV_MAGIC, ShaderCache};

    #[test]
    fn d3d12_runtime_context_with_shader_cache_shares_arc_with_device() {
        let host = Arc::new(gantry_host_api::mock::MockHost::new());
        let cache = Arc::new(ShaderCache::new());
        let words: [u32; 5] = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::new();
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("prime cache");
        assert_eq!(cache.len(), 1);

        let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
            .with_shader_cache(Arc::clone(&cache));
        let _guard = ctx.enter();
        let mut raw_dev: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_create_device(std::ptr::null_mut(), 0, std::ptr::null(), &mut raw_dev)
        };
        assert_eq!(hr, crate::com::S_OK);
        assert!(!raw_dev.is_null());

        let dev = unsafe { ID3D12Device::from_raw(raw_dev) }.expect("valid device");
        assert!(Arc::ptr_eq(&dev.state.shader_cache, &cache));
        assert_eq!(dev.state.shader_cache.len(), 1);
        let hit = dev
            .state
            .shader_cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("hit primed shared cache");
        assert!(hit.cache_hit);
        assert_eq!(cache.hits(), 1);

        let _ = unsafe { crate::com::ComPtr::from_raw_owned(raw_dev.cast::<ID3D12Device>()) };
    }
}

#[test]
fn v4_and_wal_round_trip_compressed_raw_and_incompressible_entries_byte_identical() {
    let dir = unique_temp_dir("zstd-store-roundtrip");
    let path = dir.join("store.spvcache");

    let small_raw = spirv_bytes(64); // 256 B (< 4 KiB -> Raw)
    let large_rep = repetitive_spirv_bytes(4096, 11); // 16 KiB (>= 4 KiB -> Zstd)
    let large_inc = pseudo_random_spirv_bytes(2048, 77); // 8 KiB (>= 4 KiB, incompressible -> Raw)
    let wal_rep = repetitive_spirv_bytes(2048, 22); // 8 KiB via WAL (>= 4 KiB -> Zstd)

    let cache = ShaderCache::new();
    let r_small = cache
        .get_or_compile_with_root_info(&small_raw, ShaderStage::Compute, None)
        .expect("small raw");
    let r_rep = cache
        .get_or_compile_with_root_info(&large_rep, ShaderStage::Vertex, None)
        .expect("large rep");
    let r_inc = cache
        .get_or_compile_with_root_info(&large_inc, ShaderStage::Fragment, None)
        .expect("large inc");

    let base_outcome = cache.checkpoint_to_path(&path).expect("save v4 base");
    assert!(base_outcome.saved);
    assert_eq!(base_outcome.saved_entries, 3);
    let base_bytes_1 = fs::read(&path).expect("read base v4");

    // Append a large compressible entry via WAL (base stays untouched).
    let r_wal = cache
        .get_or_compile_with_root_info(&wal_rep, ShaderStage::Compute, None)
        .expect("wal rep");
    let wal_outcome = cache.checkpoint_to_path(&path).expect("append wal");
    assert!(wal_outcome.saved);
    assert_eq!(wal_outcome.saved_entries, 1);
    let wal_bytes_1 = fs::read(sibling_shader_cache_wal_path(&path)).expect("read wal");
    assert_eq!(fs::read(&path).expect("base unchanged"), base_bytes_1);

    // Reload from disk (parallel chunk decode compresses entries in worker threads).
    let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
    assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
    assert_eq!(load_outcome.loaded_compiled, 4);
    let stats = reloaded.stats();
    assert!(
        stats.in_memory_compressed_bytes < stats.in_memory_uncompressed_bytes,
        "reloaded cache should retain compressed entries: {} / {}",
        stats.in_memory_compressed_bytes,
        stats.in_memory_uncompressed_bytes
    );

    // Verify all 4 entries round-trip bit-identically.
    assert_eq!(
        reloaded
            .get_or_compile_with_root_info(&small_raw, ShaderStage::Compute, None)
            .unwrap()
            .words,
        r_small.words
    );
    assert_eq!(
        reloaded
            .get_or_compile_with_root_info(&large_rep, ShaderStage::Vertex, None)
            .unwrap()
            .words,
        r_rep.words
    );
    assert_eq!(
        reloaded
            .get_or_compile_with_root_info(&large_inc, ShaderStage::Fragment, None)
            .unwrap()
            .words,
        r_inc.words
    );
    assert_eq!(
        reloaded
            .get_or_compile_with_root_info(&wal_rep, ShaderStage::Compute, None)
            .unwrap()
            .words,
        r_wal.words
    );

    // Re-encoding the reloaded base entries produces byte-identical v4 payload bytes
    // (same chunk directory and compressed payload frames).
    let (_, base_only_entries) = reloaded.snapshot_entries_with_gen();
    let wal_key = (*blake3::hash(&wal_rep).as_bytes(), 2u8);
    let base_only: Vec<_> = base_only_entries
        .into_iter()
        .filter(|(k, _)| *k != wal_key)
        .collect();
    let (reencoded_base, _) = encode_shader_cache_entries(
        &base_only,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        MAX_SHADER_CACHE_BYTES,
    )
    .expect("reencode base");
    // Skip base_generation (bytes 44..52) which increments per save.
    assert_eq!(&reencoded_base[..44], &base_bytes_1[..44]);
    assert_eq!(&reencoded_base[52..], &base_bytes_1[52..]);
    assert!(!wal_bytes_1.is_empty());

    let _ = fs::remove_dir_all(&dir);
}
