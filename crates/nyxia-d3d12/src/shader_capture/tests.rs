//! Synthetic inputs only: hand-assembled words and clean-room containers.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::spirv::{BvhFloatMode, F32DenormMode};

use super::record::{Capture, CapturePipelineKind, InputRecord};
use super::*;
use crate::compute_translation::{
    ComputeMaterializerContext, PendingComputeTranslation, translate_compute,
};
use crate::graphics_translation::{
    GraphicsMaterializerContext, PendingGraphicsTranslation, translate_graphics,
};
use crate::host_handle::DeferredHostHandleReaper;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::{
    NyxsShaderPackage, ParamWidthsSpec, ShaderCache, ShaderCompileOptions, stage_key,
};
use crate::shader_mem_cache::CachedShaderEntry;
use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::RootSignatureDesc;

const DXIL_CS: &[u8] = include_bytes!("../../tests/fixtures/fill_cs_6_0.dxil");
const DXIL_PS: &[u8] = include_bytes!("../../tests/fixtures/tri_ps_6_0.dxil");
const DXIL_VS: &[u8] = include_bytes!("../../tests/fixtures/tri_vs_6_0.dxil");
/// `s_nop` x3, `s_endpgm`.
const NOBC_NOP: [u32; 4] = [0xbf80_0000, 0xbf80_0000, 0xbf80_0000, 0xbf81_0000];
/// An encoding no GFX10.3 instruction uses, after one `s_nop`.
const NOBC_BAD: [u32; 3] = [0xbf80_0000, 0xffff_ffff, 0xbf81_0000];
/// `image_bvh_intersect_ray v[12:15], v[1:11], s[8:11]`, `s_endpgm`.
const NOBC_BVH: [u32; 3] = [0xf198_9f01, 0x0002_0c01, 0xbf81_0000];

/// A `NYXS` compute package holding only `s_endpgm`.
fn nyxs_compute() -> Vec<u8> {
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [1, 1, 1],
        code: 0xbf81_0000u32.to_le_bytes().to_vec(),
        inputs: Vec::new(),
        exports: Vec::new(),
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-shader-capture-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spirv_blob(tag: u32) -> Vec<u8> {
    [crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, tag]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

fn dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = 32 + chunks.len() * 4;
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for &(tag, data) in chunks {
        offsets.push((header + body.len()) as u32);
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
    }
    let mut out = b"DXBC".to_vec();
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&((header + body.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for offset in offsets {
        out.extend_from_slice(&offset.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

/// SM5 `cs_5_0` with an empty body (`dcl_thread_group 1, 1, 1; ret`).
fn sm5_compute() -> Vec<u8> {
    let tokens: [u32; 7] = [0x0005_0050, 7, 0x9B | (4 << 24), 1, 1, 1, 0x3E | (1 << 24)];
    let shex: Vec<u8> = tokens.iter().flat_map(|w| w.to_le_bytes()).collect();
    dxbc_container(&[(b"SHEX", &shex)])
}

fn nobc_compute(isa_words: &[u32]) -> Vec<u8> {
    // Compute stages carry their `NUM_THREAD_X` in the header, so it extends to 0x140 bytes.
    nobc_shader(5, 0x140, isa_words, |fssm| {
        fssm[0x13C..0x140].copy_from_slice(&1u32.to_le_bytes());
    })
}

/// A pixel shader that only ends, with one input in its linkage table: parameter 0 into
/// register 7.
fn nobc_pixel_with_input() -> Vec<u8> {
    nobc_shader(0, 0x2c0, &NOBC_NOP, |fssm| {
        fssm[0x138..0x140].copy_from_slice(&[6, 7, 0xF, 0, 0, 0, 0, 2]);
    })
}

/// `kind` is the stage in the DXIL program version: 0 for a pixel shader, 5 for compute.
fn nobc_shader(
    kind: u32,
    code_off: usize,
    isa_words: &[u32],
    header: impl FnOnce(&mut [u8]),
) -> Vec<u8> {
    let isa: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code_end = code_off + isa.len();
    let mut fssm = vec![0u8; code_end];
    fssm[0x00..0x04].copy_from_slice(&crate::nobc_fssm::FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&crate::nobc_fssm::FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(isa.len() as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    header(&mut fssm);
    fssm[code_off..].copy_from_slice(&isa);
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut xbch = vec![0u8; crate::nobc_fssm::XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&crate::nobc_fssm::XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&crate::nobc_fssm::XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[crate::nobc_fssm::XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let magic = crate::nobc_fssm::NOBC_MAGIC;
    let total = 24 + magic.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total);
    dxil.extend_from_slice(&((kind << 16) | (6 << 4)).to_le_bytes());
    dxil.extend_from_slice(&(total.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(magic.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&magic);
    dxil.extend_from_slice(&xbch);
    dxbc_container(&[(b"DXIL", &dxil)])
}

fn root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
        ],
        static_samplers: Vec::new(),
    }
}

struct Request {
    bytes: Vec<u8>,
    stage: ShaderStage,
    root_sig: Option<NyrsRootSignature>,
    options: ShaderCompileOptions,
    max_words: usize,
}

fn request(bytes: Vec<u8>, stage: ShaderStage) -> Request {
    Request {
        bytes,
        stage,
        root_sig: None,
        options: ShaderCompileOptions::default(),
        max_words: 1_000_000,
    }
}

fn rooted(bytes: Vec<u8>, stage: ShaderStage, options: ShaderCompileOptions) -> Request {
    Request {
        root_sig: Some(root_sig()),
        options,
        ..request(bytes, stage)
    }
}

/// Raw SPIR-V, `NYXS`, SM5 DXBC, DXIL, console compute with and without options and with a
/// BVH instruction, a failure and a module over its word budget.
fn requests() -> Vec<Request> {
    let telemetry = ShaderCompileOptions {
        bvh_telemetry: true,
        f32_denorm_mode: F32DenormMode::HardwareFtz32,
        ..ShaderCompileOptions::default()
    };
    vec![
        request(spirv_blob(1), ShaderStage::Vertex),
        request(nyxs_compute(), ShaderStage::Compute),
        request(sm5_compute(), ShaderStage::Compute),
        rooted(
            nobc_compute(&NOBC_BVH),
            ShaderStage::Compute,
            ShaderCompileOptions::default(),
        ),
        rooted(
            DXIL_CS.to_vec(),
            ShaderStage::Compute,
            ShaderCompileOptions::default(),
        ),
        rooted(
            DXIL_PS.to_vec(),
            ShaderStage::Fragment,
            ShaderCompileOptions::default(),
        ),
        rooted(nobc_compute(&NOBC_NOP), ShaderStage::Compute, telemetry),
        rooted(
            nobc_compute(&NOBC_NOP),
            ShaderStage::Compute,
            ShaderCompileOptions::default(),
        ),
        request(b"not a shader".to_vec(), ShaderStage::Compute),
        Request {
            max_words: 4,
            ..request(spirv_blob(2), ShaderStage::Compute)
        },
    ]
}

fn drive(cache: &ShaderCache, requests: &[Request]) {
    for r in requests {
        let _ = cache.get_or_compile_with_root_options_and_budget(
            &r.bytes,
            r.stage,
            r.root_sig.as_ref(),
            r.options,
            r.max_words,
        );
    }
}

fn capturing_cache(dir: &Path) -> (ShaderCache, Arc<ShaderCapture>) {
    open_capturing(dir, ShaderCaptureLimits::default())
}

fn open_capturing(dir: &Path, limits: ShaderCaptureLimits) -> (ShaderCache, Arc<ShaderCapture>) {
    let capture = ShaderCapture::open(dir, limits).expect("open capture");
    let mut cache = ShaderCache::new_uncaptured();
    cache.set_capture(Some(Arc::clone(&capture)));
    (cache, capture)
}

/// Inputs with no usable translation among [`requests`]: a garbage blob, the BVH shader whose
/// registers the root signature does not bind, and a module over its word budget.
const REFUSED_REQUESTS: u64 = 3;

#[test]
fn a_warm_launch_captures_everything_and_a_second_one_writes_nothing() {
    let dir = TempDir::new("warm");
    let requests = requests();
    let cache_path = dir.0.join("live.spvcache");
    let cold = ShaderCache::new_uncaptured();
    drive(&cold, &requests);
    cold.save_to_path(&cache_path).expect("save");

    let captured = dir.0.join("captured");
    let capture = ShaderCapture::open(&captured, ShaderCaptureLimits::default()).expect("open");
    let (mut warm, _) = ShaderCache::load_from_path(&cache_path);
    warm.set_capture(Some(Arc::clone(&capture)));
    drive(&warm, &requests);
    drive(&warm, &requests);
    assert_eq!(warm.misses(), 0);
    let summary = capture.flush();
    assert_eq!(summary.captured, requests.len() as u64);
    assert_eq!(summary.refused, REFUSED_REQUESTS);
    // A refused input arrives on both lanes, so whichever lands second is the duplicate.
    assert!(summary.duplicates >= requests.len() as u64 - REFUSED_REQUESTS);
    assert_eq!(summary.inputs_missing, 0);

    let read = Capture::read(&captured).expect("read");
    assert_eq!(read.inputs.len(), requests.len());
    assert_eq!(read.refusals.len() as u64, REFUSED_REQUESTS);
    assert!(read.refusals.keys().all(|id| read.inputs.contains_key(id)));
    // Each record alone re-derives the key the launch used.
    for input in read.inputs.values() {
        let record = &input.record;
        let bytes = read.load_blob(&record.blob).expect("blob");
        let root_sig = record
            .root_sig
            .as_deref()
            .map(|r| NyrsRootSignature::decode(r).expect("root signature"));
        let key = ShaderCache::cache_key(&bytes, record.stage, root_sig.as_ref(), record.options);
        assert_eq!(key, (record.cache_digest, stage_key(record.stage)));
    }
    let budget = read
        .refusals
        .values()
        .find(|r| r.over_budget)
        .expect("over budget");
    assert_eq!(budget.words, 6);

    let size = read.total_bytes;
    let second = ShaderCapture::open(&captured, ShaderCaptureLimits::default()).expect("open");
    let (mut next, _) = ShaderCache::load_from_path(&cache_path);
    next.set_capture(Some(Arc::clone(&second)));
    drive(&next, &requests);
    let summary = second.flush();
    assert_eq!((summary.captured, summary.refused), (0, 0));
    assert_eq!(Capture::read(&captured).expect("read").total_bytes, size);
}

#[test]
fn a_refusal_from_a_reloaded_entry_keeps_the_code_offset() {
    let dir = TempDir::new("offset");
    let bad = [rooted(
        nobc_compute(&NOBC_BAD),
        ShaderStage::Compute,
        ShaderCompileOptions::default(),
    )];
    let cache_path = dir.0.join("live.spvcache");
    let cold = ShaderCache::new_uncaptured();
    drive(&cold, &bad);
    cold.save_to_path(&cache_path).expect("save");

    let captured = dir.0.join("captured");
    let capture = ShaderCapture::open(&captured, ShaderCaptureLimits::default()).expect("open");
    let (mut warm, _) = ShaderCache::load_from_path(&cache_path);
    warm.set_capture(Some(Arc::clone(&capture)));
    drive(&warm, &bad);
    assert_eq!(capture.flush().refused, 1);
    let read = Capture::read(&captured).expect("read");
    let reason = &read.refusals.values().next().expect("refusal").reason;
    assert!(reason.contains("GFX10 code at 0x4"), "{reason}");
}

#[test]
fn blobs_too_short_for_a_key_and_broken_containers_are_captured_with_reasons() {
    let dir = TempDir::new("broken");
    let (cache, capture) = capturing_cache(&dir.0);
    let mut truncated = sm5_compute();
    truncated.truncate(24);
    drive(
        &cache,
        &[
            request(vec![1, 2], ShaderStage::Compute),
            request(truncated, ShaderStage::Compute),
        ],
    );
    assert_eq!(capture.flush().refused, 2);
    let read = Capture::read(&dir.0).expect("read");
    for (id, refusal) in &read.refusals {
        assert!(!refusal.reason.is_empty());
        assert!(read.load_blob(&read.inputs[id].record.blob).is_some());
    }
}

#[test]
fn a_translator_panic_is_recorded_with_its_input() {
    let dir = TempDir::new("panic");
    let (cache, capture) = capturing_cache(&dir.0);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cache.get_or_compile_with_translator(
            &spirv_blob(9),
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
            0,
            |_| panic!("synthetic translator panic"),
        )
    }));
    assert!(outcome.is_err());
    assert_eq!(capture.flush().refused, 1);
}

#[test]
fn every_option_survives_the_record_encoding() {
    let options = ShaderCompileOptions {
        force_sampler_table: true,
        inline_sampler_base_offset: Some(3),
        param_widths: Some(ParamWidthsSpec::from_rows([(1, 3, 1)]).expect("rows")),
        fssm_bvh_software_guest_va: true,
        force_bvh_stub: true,
        bvh_float_mode: BvhFloatMode::NativeFloatPreserve,
        bvh_telemetry: true,
        f32_denorm_mode: F32DenormMode::HardwareFtz32,
    };
    let dir = TempDir::new("options");
    let (cache, capture) = capturing_cache(&dir.0);
    let input = rooted(sm5_compute(), ShaderStage::Compute, options);
    drive(&cache, std::slice::from_ref(&input));
    capture.flush();

    let read = Capture::read(&dir.0).expect("read");
    let record: &InputRecord = &read.inputs.values().next().expect("one input").record;
    assert_eq!(record.options, options);
    assert_eq!(record.stage, ShaderStage::Compute);
    assert_eq!(record.max_words, 1_000_000);
    assert_eq!(record.root_sig, Some(root_sig().encode()));
    assert_eq!(read.load_blob(&record.blob), Some(input.bytes));
}

#[test]
fn pipelines_record_their_shaders_once() {
    let dir = TempDir::new("pipelines");
    let (cache, capture) = capturing_cache(&dir.0);
    let (vs, ps) = (spirv_blob(1), spirv_blob(2));
    for _ in 0..3 {
        cache.record_pipeline(
            CapturePipelineKind::Graphics,
            &root_sig(),
            &[(ShaderStage::Vertex, &vs), (ShaderStage::Fragment, &ps)],
        );
    }
    assert_eq!(capture.flush().pipelines, 1);
    let read = Capture::read(&dir.0).expect("read");
    let pipeline = read.pipelines.values().next().expect("one pipeline");
    assert_eq!(pipeline.kind, CapturePipelineKind::Graphics);
    assert_eq!(pipeline.stages[1].1, *blake3::hash(&ps).as_bytes());
    // Shaders that are never translated are still on disk.
    assert_eq!(read.load_blob(&pipeline.stages[0].1), Some(vs));
}

#[test]
fn losses_are_counted_and_persisted_but_never_take_a_refusal() {
    let dir = TempDir::new("limit");
    let (cache, capture) = open_capturing(
        &dir.0,
        ShaderCaptureLimits {
            max_disk_bytes: 64,
            ..ShaderCaptureLimits::default()
        },
    );
    drive(&cache, &[request(spirv_blob(1), ShaderStage::Vertex)]);
    let summary = capture.flush();
    assert_eq!(summary.captured, 0);
    assert_eq!(summary.dropped_disk_limit, 1);
    assert_eq!(summary.inputs_missing, 1);
    let read = Capture::read(&dir.0).expect("read");
    assert!(read.inputs.is_empty());
    assert_eq!(read.stats.last().expect("stats").dropped_disk, 1);
    assert_eq!(read.stats.last().expect("stats").dropped_keys.len(), 1);

    // The same full directory still takes a refusal, input and all.
    drive(&cache, &[request(b"junk".to_vec(), ShaderStage::Compute)]);
    assert_eq!(capture.flush().refused, 1);
    let read = Capture::read(&dir.0).expect("read");
    assert_eq!((read.inputs.len(), read.refusals.len()), (1, 1));

    // A queue with no room for a second input drops it, counts it and keeps every refusal.
    let dir = TempDir::new("queue");
    let (cache, capture) = open_capturing(
        &dir.0,
        ShaderCaptureLimits {
            max_queued_bytes: 0,
            ..ShaderCaptureLimits::default()
        },
    );
    for tag in 0..64u32 {
        drive(
            &cache,
            &[
                request(spirv_blob(tag), ShaderStage::Vertex),
                request(format!("junk {tag:04}").into_bytes(), ShaderStage::Compute),
            ],
        );
    }
    let summary = capture.flush();
    assert_eq!(summary.refused, 64);
    // A dropped input that was also refused is written by the refusal, so it is not missing.
    assert!(
        summary.inputs_missing <= summary.dropped_queue.min(64),
        "{summary}"
    );
    let read = Capture::read(&dir.0).expect("read");
    assert_eq!(read.refusals.len(), 64);
}

#[test]
fn damaged_segments_keep_every_intact_record() {
    let dir = TempDir::new("damage");
    let both = [
        request(spirv_blob(1), ShaderStage::Vertex),
        request(spirv_blob(2), ShaderStage::Vertex),
    ];
    let (cache, capture) = capturing_cache(&dir.0);
    drive(&cache, &both);
    capture.flush();
    let segment = fs::read_dir(&dir.0)
        .expect("list")
        .next()
        .expect("segment")
        .expect("entry")
        .path();

    // A torn tail, as left by a killed process.
    let mut bytes = fs::read(&segment).expect("read");
    bytes.extend_from_slice(b"NREC\x02\xff");
    fs::write(&segment, &bytes).expect("write");
    let read = Capture::read(&dir.0).expect("read");
    assert_eq!(read.inputs.len(), 2);
    assert_eq!(read.truncated_segments, 1);

    // One flipped byte in the first record (a blob) costs only that record.
    bytes[52 + 41 + 40] ^= 0xff;
    fs::write(&segment, &bytes).expect("write");
    let read = Capture::read(&dir.0).expect("read");
    assert_eq!(read.corrupt_records, 1);
    assert_eq!(read.inputs.len(), 2);
    let readable = |read: &Capture| {
        read.inputs
            .values()
            .filter(|input| read.load_blob(&input.record.blob).is_some())
            .count()
    };
    assert_eq!(readable(&read), 1);

    // The lost blob is captured again by the next launch.
    let (next, second) = capturing_cache(&dir.0);
    drive(&next, &both);
    second.flush();
    assert_eq!(readable(&Capture::read(&dir.0).expect("read")), 2);
}

#[test]
fn directories_inside_a_git_working_tree_are_refused() {
    let dir = TempDir::new("git");
    // A linked worktree has a `.git` file rather than a directory.
    fs::write(dir.0.join(".git"), "gitdir: elsewhere").expect("write");
    for inside in [dir.0.clone(), dir.0.join("nested").join("capture")] {
        assert!(matches!(
            ShaderCapture::open(&inside, ShaderCaptureLimits::default()),
            Err(ShaderCaptureError::InsideGitTree)
        ));
    }
    assert!(!dir.0.join("nested").exists(), "refusal creates nothing");
}

/// Open a capture whose writer has finished indexing the directory.
fn ready(dir: &Path, limits: ShaderCaptureLimits) -> (ShaderCache, Arc<ShaderCapture>) {
    let (cache, capture) = open_capturing(dir, limits);
    capture.flush();
    (cache, capture)
}

#[test]
fn writes_that_fail_are_not_counted_as_captured_and_are_retried() {
    let dir = TempDir::new("retry");
    let captured = dir.0.join("captured");
    let (cache, capture) = ready(&captured, ShaderCaptureLimits::default());
    let (vs, ps) = (spirv_blob(1), spirv_blob(2));
    let rs = root_sig();
    let record = |stages: &[(ShaderStage, &[u8])]| {
        cache.record_pipeline(CapturePipelineKind::Graphics, &rs, stages);
    };
    // Every write fails while the directory is gone.
    fs::remove_dir_all(&captured).expect("remove");
    record(&[(ShaderStage::Vertex, &vs)]);
    record(&[(ShaderStage::Vertex, &vs), (ShaderStage::Fragment, &ps)]);
    drive(&cache, &[request(b"junk".to_vec(), ShaderStage::Compute)]);
    let summary = capture.flush();
    assert_eq!((summary.pipelines, summary.refused), (0, 0), "{summary}");
    // Both pipelines, the refusal and the refused input itself.
    assert!(summary.records_without_bytes >= 3, "{summary}");
    assert!(summary.write_errors > 0 && !summary.complete(), "{summary}");

    // The refusal is written without being requested again; the pipelines once their shaders
    // arrive, by either route.
    fs::create_dir_all(&captured).expect("restore");
    let summary = capture.flush();
    assert_eq!(summary.refused, 1, "{summary}");
    assert_eq!(summary.refused_with_bytes, 1, "{summary}");
    assert!(!summary.complete(), "{summary}");
    record(&[(ShaderStage::Vertex, &vs)]);
    drive(&cache, &[request(ps.clone(), ShaderStage::Fragment)]);
    let summary = capture.flush();
    assert_eq!(summary.pipelines, 2, "{summary}");
    assert_eq!(summary.missing_bytes(), 0, "{summary}");
    assert!(summary.complete(), "{summary}");
    let read = Capture::read(&captured).expect("read");
    assert_eq!(super::writer::records_without_bytes(&read), 0);
    assert_eq!(read.pipelines.len(), 2);
}

#[test]
fn a_pipeline_without_its_shader_on_disk_is_not_counted() {
    let dir = TempDir::new("dangling");
    let (cache, capture) = ready(
        &dir.0,
        ShaderCaptureLimits {
            max_disk_bytes: 64,
            ..ShaderCaptureLimits::default()
        },
    );
    let vs = spirv_blob(1);
    let ps = spirv_blob(2);
    let rs = root_sig();
    cache.record_pipeline(
        CapturePipelineKind::Graphics,
        &rs,
        &[(ShaderStage::Vertex, &vs)],
    );
    cache.record_pipeline(
        CapturePipelineKind::Graphics,
        &rs,
        &[(ShaderStage::Vertex, &vs), (ShaderStage::Fragment, &ps)],
    );
    let summary = capture.flush();
    assert_eq!(summary.pipelines, 0, "{summary}");
    assert_eq!(summary.records_without_bytes, 2, "{summary}");
    assert!(!summary.complete(), "{summary}");
    assert!(Capture::read(&dir.0).expect("read").pipelines.is_empty());
}

#[test]
fn statistics_stay_small_however_much_is_dropped() {
    let dir = TempDir::new("stats");
    let (cache, capture) = ready(
        &dir.0,
        ShaderCaptureLimits {
            max_disk_bytes: 64,
            ..ShaderCaptureLimits::default()
        },
    );
    const DROPPED: u32 = 600;
    for tag in 0..DROPPED {
        drive(&cache, &[request(spirv_blob(tag), ShaderStage::Vertex)]);
    }
    let summary = capture.flush();
    assert_eq!(summary.inputs_missing, u64::from(DROPPED), "{summary}");
    let read = Capture::read(&dir.0).expect("read");
    let last = read.stats.last().expect("stats");
    assert_eq!(last.dropped_disk, u64::from(DROPPED));
    assert_eq!(last.dropped_keys.len(), DROPPED as usize);
    // One full list and a few counter records, not a list per loss.
    assert!(
        read.total_bytes < 3 * 33 * u64::from(DROPPED),
        "{}",
        read.total_bytes
    );
}

#[test]
fn a_stuck_writer_is_reported_and_never_as_complete() {
    let dir = TempDir::new("stuck");
    let (cache, capture) = ready(
        &dir.0,
        ShaderCaptureLimits {
            flush_stall_timeout: std::time::Duration::from_millis(100),
            ..ShaderCaptureLimits::default()
        },
    );
    capture.pause(true);
    drive(&cache, &[request(spirv_blob(1), ShaderStage::Vertex)]);
    let summary = capture.flush();
    assert!(summary.flush_timed_out && !summary.complete(), "{summary}");
    assert!(
        summary.queued_messages >= 1 && summary.queued_bytes > 0,
        "{summary}"
    );
    let line = final_line(&summary);
    assert!(
        line.contains("final complete=no (gave up waiting"),
        "{line}"
    );

    capture.pause(false);
    // A slow disk can outlast the short limit above, so flush again until the writer is done.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let summary = loop {
        let summary = capture.flush();
        if !summary.flush_timed_out || std::time::Instant::now() >= deadline {
            break summary;
        }
    };
    assert!(summary.complete(), "{summary}");
    let line = final_line(&summary);
    assert!(
        line.contains("final complete=yes requests=1 unique_inputs=1 refused_with_bytes=0"),
        "{line}"
    );
    assert!(
        line.contains("missing_bytes=0 dropped=0 bytes_on_disk="),
        "{line}"
    );
}

#[test]
fn a_warm_launch_does_not_queue_pipelines_it_already_has() {
    let dir = TempDir::new("seeded");
    let vs = spirv_blob(1);
    let rs = root_sig();
    let record = |cache: &ShaderCache| {
        cache.record_pipeline(
            CapturePipelineKind::Graphics,
            &rs,
            &[(ShaderStage::Vertex, &vs)],
        );
    };
    let (cache, capture) = ready(&dir.0, ShaderCaptureLimits::default());
    record(&cache);
    capture.flush();
    let (next, second) = ready(&dir.0, ShaderCaptureLimits::default());
    second.pause(true);
    record(&next);
    assert_eq!(second.summary().queued_messages, 0);
    second.pause(false);
}

#[test]
fn records_left_without_their_bytes_on_disk_are_found_and_repaired() {
    let dir = TempDir::new("repair");
    let vs = spirv_blob(1);
    let rs = root_sig();
    let junk = [request(b"junk".to_vec(), ShaderStage::Compute)];
    let record = |cache: &ShaderCache| {
        cache.record_pipeline(
            CapturePipelineKind::Graphics,
            &rs,
            &[(ShaderStage::Vertex, &vs)],
        );
    };
    let (cache, capture) = ready(&dir.0, ShaderCaptureLimits::default());
    record(&cache);
    drive(&cache, &junk);
    assert!(capture.flush().complete());

    // Damage every blob record.
    let segment = fs::read_dir(&dir.0)
        .expect("list")
        .next()
        .expect("segment")
        .expect("entry")
        .path();
    let mut bytes = fs::read(&segment).expect("read");
    let mut offset = 52;
    while offset + 41 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[offset + 5..offset + 9].try_into().expect("len"));
        if bytes[offset + 4] == 1 {
            bytes[offset + 41 + 32] ^= 0xff;
        }
        offset += 41 + len as usize;
    }
    fs::write(&segment, &bytes).expect("write");

    let (next, second) = ready(&dir.0, ShaderCaptureLimits::default());
    let summary = second.flush();
    assert_eq!(summary.records_without_bytes, 2, "{summary}");
    assert!(!summary.complete(), "{summary}");
    let line = final_line(&summary);
    assert!(line.contains("final complete=no "), "{line}");

    record(&next);
    drive(&next, &junk);
    let summary = second.flush();
    assert_eq!(summary.records_without_bytes, 0, "{summary}");
    assert!(summary.complete(), "{summary}");
}

#[cfg(windows)]
#[test]
fn a_junction_into_a_git_working_tree_is_refused() {
    let dir = TempDir::new("junction");
    let repo = dir.0.join("repo");
    fs::create_dir_all(repo.join(".git")).expect("mkdir");
    fs::create_dir_all(repo.join("inside")).expect("mkdir");
    let link = dir.0.join("link");
    // Junctions, unlike symbolic links, need no privilege.
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&link)
        .arg(repo.join("inside"))
        .output()
        .expect("mklink");
    assert!(made.status.success(), "{made:?}");
    assert!(matches!(
        ShaderCapture::open(&link.join("captured"), ShaderCaptureLimits::default()),
        Err(ShaderCaptureError::InsideGitTree)
    ));
    assert!(!repo.join("inside").join("captured").exists());
    fs::remove_dir(&link).expect("remove junction");
}

#[cfg(unix)]
#[test]
fn a_link_into_a_git_working_tree_is_refused() {
    let dir = TempDir::new("link");
    let repo = dir.0.join("repo");
    fs::create_dir_all(repo.join(".git")).expect("mkdir");
    fs::create_dir_all(repo.join("inside")).expect("mkdir");
    let link = dir.0.join("link");
    std::os::unix::fs::symlink(repo.join("inside"), &link).expect("symlink");
    assert!(matches!(
        ShaderCapture::open(&link.join("captured"), ShaderCaptureLimits::default()),
        Err(ShaderCaptureError::InsideGitTree)
    ));
}

#[test]
fn a_pipeline_dropped_once_and_captured_later_leaves_the_capture_complete() {
    let dir = TempDir::new("redrop");
    let (cache, capture) = ready(
        &dir.0,
        ShaderCaptureLimits {
            max_queued_bytes: 0,
            ..ShaderCaptureLimits::default()
        },
    );
    let rs = root_sig();
    let record = |tag: u32| {
        let vs = spirv_blob(tag);
        cache.record_pipeline(
            CapturePipelineKind::Graphics,
            &rs,
            &[(ShaderStage::Vertex, &vs)],
        );
    };
    // With no queue budget, the second pipeline finds the first one still waiting.
    capture.pause(true);
    record(1);
    record(2);
    assert_eq!(capture.summary().dropped_pipelines, 1);
    capture.pause(false);
    let summary = capture.flush();
    assert_eq!(summary.pipelines_missing, 1, "{summary}");
    assert!(!summary.complete(), "{summary}");

    record(2);
    let summary = capture.flush();
    assert_eq!(summary.dropped_pipelines, 1, "{summary}");
    assert_eq!(
        (summary.pipelines, summary.pipelines_missing),
        (2, 0),
        "{summary}"
    );
    assert!(summary.complete(), "{summary}");
}

/// Everything a cache file persists for each entry.
fn entries_of(cache: &ShaderCache) -> BTreeMap<([u8; 32], u8), String> {
    cache
        .snapshot_entries_with_gen()
        .1
        .into_iter()
        .map(|(key, entry)| {
            let text = match &entry {
                CachedShaderEntry::Compiled {
                    bucket,
                    is_bvh,
                    words,
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths,
                } => format!(
                    "compiled {bucket:?} {is_bvh} {:?} {required_subgroup_size:?} \
                     {inline_static_samplers:?} {:?}",
                    words.materialize().expect("materialize"),
                    param_widths.get()
                ),
                CachedShaderEntry::ExceededBudget {
                    bucket,
                    is_bvh,
                    word_count,
                } => format!("budget {bucket:?} {is_bvh} {word_count}"),
                CachedShaderEntry::Failed {
                    bucket,
                    is_bvh,
                    kind,
                    message,
                    ..
                } => format!("failed {bucket:?} {is_bvh} {kind:?} {message}"),
            };
            (key, text)
        })
        .collect()
}

#[test]
fn rebuilt_cache_matches_the_live_path_and_loads_fully_warm() {
    let dir = TempDir::new("rebuild");
    let captured = dir.0.join("captured");
    let requests = requests();

    let (live, capture) = capturing_cache(&captured);
    drive(&live, &requests);
    let summary = capture.flush();
    assert_eq!(summary.captured, requests.len() as u64);
    assert_eq!(summary.inputs_missing, 0);

    let out = dir.0.join("rebuilt.spvcache");
    let report = rebuild_shader_cache(
        &captured,
        &RebuildOptions {
            jobs: 4,
            output: Some(&out),
            ..RebuildOptions::default()
        },
    )
    .expect("rebuild");
    assert_eq!(report.key_mismatches, 0);
    assert_eq!(report.capture.inputs, requests.len() as u64);
    assert_eq!(report.entries.len(), requests.len());
    let count = |status| report.entries.iter().filter(|e| e.status == status).count();
    // The garbage blob, and the BVH shader whose registers this root signature does not bind.
    assert_eq!(count(RebuildStatus::Failed), 2);
    assert_eq!(count(RebuildStatus::OverBudget), 1);
    assert_eq!(count(RebuildStatus::Compiled), requests.len() - 3);
    assert_eq!(report.cache.expect("written").entries, live.len() as u64);

    let (loaded, outcome) = ShaderCache::load_from_path(&out);
    assert_eq!(
        outcome.status,
        crate::shader_disk_cache::ShaderDiskCacheLoadStatus::Loaded
    );
    assert_eq!(entries_of(&loaded), entries_of(&live));
    drive(&loaded, &requests);
    assert_eq!(loaded.misses(), 0, "a rebuilt cache must be fully warm");

    // An existing cache is only replaced on request.
    let before = fs::read(&out).expect("read");
    let again = RebuildOptions {
        output: Some(&out),
        ..RebuildOptions::default()
    };
    assert!(matches!(
        rebuild_shader_cache(&captured, &again),
        Err(RebuildError::OutputExists)
    ));
    assert_eq!(fs::read(&out).expect("read"), before);
    let overwrite = RebuildOptions {
        overwrite: true,
        ..again
    };
    assert!(rebuild_shader_cache(&captured, &overwrite).is_ok());
    let leftovers: Vec<_> = fs::read_dir(&dir.0)
        .expect("list")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains("rebuild-"))
        .collect();
    assert!(leftovers.is_empty());
}

/// The pipeline translation paths derive options from the other stage's output and from host
/// features, so parity is also checked through them.
#[test]
fn pipeline_translation_finds_every_key_in_a_rebuilt_cache() {
    let dir = TempDir::new("pipeline-paths");
    let captured = dir.0.join("captured");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root signature");
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let translate = |cache: &Arc<ShaderCache>| {
        // `b0` of the triangle vertex shader.
        let rs_meta = NyrsRootSignature {
            parameters: vec![RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        };
        let graphics = PendingGraphicsTranslation {
            mem_charge: Default::default(),
            vs_bytes: DXIL_VS.into(),
            ps_bytes: Some(DXIL_PS.into()),
            rs_meta,
            render_targets: Vec::new(),
            ctx: GraphicsMaterializerContext {
                shader_cache: Arc::clone(cache),
                host: Arc::clone(&host),
                reaper: Arc::clone(&reaper),
                inline_sampler_root_sigs: Arc::default(),
            },
        };
        translate_graphics(&graphics, rs_id, None, 0, None).expect("graphics");
        let compute = PendingComputeTranslation {
            mem_charge: Default::default(),
            raw_bytecode: nobc_compute(&NOBC_NOP).as_slice().into(),
            rs_meta: root_sig(),
            ctx: ComputeMaterializerContext {
                shader_cache: Arc::clone(cache),
                host: Arc::clone(&host),
                reaper: Arc::clone(&reaper),
                inline_sampler_root_sigs: Arc::default(),
            },
        };
        translate_compute(&compute, rs_id, None, 0, None).expect("compute");
    };

    let (live, capture) = capturing_cache(&captured);
    let live = Arc::new(live);
    translate(&live);
    capture.flush();

    let out = dir.0.join("rebuilt.spvcache");
    let report = rebuild_shader_cache(
        &captured,
        &RebuildOptions {
            output: Some(&out),
            ..RebuildOptions::default()
        },
    )
    .expect("rebuild");
    assert_eq!(report.key_mismatches, 0);
    assert_eq!(report.capture.untranslated_pipeline_shaders, 0);
    let (loaded, _) = ShaderCache::load_from_path(&out);
    let loaded = Arc::new(loaded);
    translate(&loaded);
    assert_eq!(loaded.misses(), 0, "a rebuilt cache must be fully warm");
    assert_eq!(loaded.len(), live.len());
}

#[test]
fn variants_add_telemetry_and_float_mode_keys_to_rooted_compute() {
    let compute = |isa: &[u32], telemetry, native| {
        rooted(
            nobc_compute(isa),
            ShaderStage::Compute,
            ShaderCompileOptions {
                bvh_telemetry: telemetry,
                bvh_float_mode: if native {
                    BvhFloatMode::NativeFloatPreserve
                } else {
                    BvhFloatMode::CheckedPortable
                },
                ..ShaderCompileOptions::default()
            },
        )
    };
    // Without a BVH instruction only telemetry changes the key; with one both options do.
    for (isa, expected) in [(&NOBC_NOP[..], 2), (&NOBC_BVH[..], 4)] {
        let dir = TempDir::new("variants");
        let captured = dir.0.join("captured");
        let (live, capture) = capturing_cache(&captured);
        drive(&live, &[compute(isa, false, false)]);
        capture.flush();

        let out = dir.0.join("out.spvcache");
        let report = rebuild_shader_cache(
            &captured,
            &RebuildOptions {
                variants: RebuildVariants {
                    telemetry: true,
                    bvh_float_mode: true,
                },
                output: Some(&out),
                ..RebuildOptions::default()
            },
        )
        .expect("rebuild");
        assert_eq!(report.entries.len(), expected);
        assert_eq!(
            report.entries.iter().filter(|e| e.variant).count(),
            expected - 1
        );
        let (loaded, _) = ShaderCache::load_from_path(&out);
        drive(
            &loaded,
            &[
                compute(isa, false, false),
                compute(isa, true, false),
                compute(isa, false, true),
                compute(isa, true, true),
            ],
        );
        assert_eq!(loaded.misses(), 0);
    }
}

#[test]
fn a_selected_input_shows_its_reason_and_the_operations_around_it() {
    let dir = TempDir::new("selected");
    let captured = dir.0.join("captured");
    let bad = nobc_compute(&NOBC_BAD);
    let over = spirv_blob(3);
    let (live, capture) = capturing_cache(&captured);
    drive(
        &live,
        &[
            rooted(
                bad.clone(),
                ShaderStage::Compute,
                ShaderCompileOptions::default(),
            ),
            Request {
                max_words: 2,
                ..request(over.clone(), ShaderStage::Vertex)
            },
        ],
    );
    capture.flush();

    let prefix = |bytes: &[u8]| vec![blake3::hash(bytes).to_hex()[..16].to_owned()];
    let only = prefix(&bad);
    let report = rebuild_shader_cache(
        &captured,
        &RebuildOptions {
            only: &only,
            ..RebuildOptions::default()
        },
    )
    .expect("selected");
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.capture.inputs, 2);
    let entry = &report.entries[0];
    assert_eq!(entry.shader_digest, *blake3::hash(&bad).as_bytes());
    let reason = entry.reason.as_deref().expect("reason");
    assert!(reason.contains("GFX10 code at 0x4"), "{reason}");
    assert_eq!(entry.captured_reason.as_deref(), Some(reason));
    let window = entry.window.join("\n");
    assert!(window.contains("s_nop"), "{window}");
    assert!(window.contains("> 0x0004"), "{window}");

    // A raised budget gives the real outcome of an oversized module, and writes nothing.
    let only = prefix(&over);
    let raised = RebuildOptions {
        only: &only,
        max_words: Some(0),
        ..RebuildOptions::default()
    };
    let report = rebuild_shader_cache(&captured, &raised).expect("raised");
    assert_eq!(report.entries[0].status, RebuildStatus::Compiled);
    assert_eq!(report.entries[0].words, 6);
    assert!(report.entries[0].captured_reason.is_some());
    let out = dir.0.join("out.spvcache");
    assert!(matches!(
        rebuild_shader_cache(
            &captured,
            &RebuildOptions {
                output: Some(&out),
                ..raised
            }
        ),
        Err(RebuildError::PartialOutput)
    ));
    let none = vec!["0000000000".to_owned()];
    assert!(matches!(
        rebuild_shader_cache(
            &captured,
            &RebuildOptions {
                only: &none,
                ..RebuildOptions::default()
            }
        ),
        Err(RebuildError::NoMatch)
    ));
}

#[test]
fn an_empty_capture_is_an_error() {
    let dir = TempDir::new("empty");
    assert!(matches!(
        rebuild_shader_cache(&dir.0, &RebuildOptions::default()),
        Err(RebuildError::NoInputs)
    ));
    assert_eq!(record::SHADER_CAPTURE_FORMAT_VERSION, 1);
}

#[test]
fn a_rebuild_that_would_lack_or_miskey_inputs_leaves_the_existing_cache_alone() {
    let dir = TempDir::new("partial");
    let captured = dir.0.join("captured");
    let (cache, capture) = capturing_cache(&captured);
    drive(&cache, &[request(spirv_blob(1), ShaderStage::Vertex)]);
    capture.flush();
    let record = Capture::read(&captured)
        .expect("read")
        .inputs
        .values()
        .next()
        .expect("input")
        .record
        .clone();

    // The same input as another process state would have keyed it, and one with a wrong key.
    let mut other_env = record.clone();
    other_env.env_force_bvh_stub = !other_env.env_force_bvh_stub;
    // The key is not part of an input's identity, so the budget sets this one apart.
    let mut wrong_key = record;
    wrong_key.max_words += 1_000_000;
    wrong_key.cache_digest[0] ^= 0xff;
    let out = dir.0.join("out.spvcache");
    for (crafted, env_mismatches, key_mismatches) in [(other_env, 1, 0), (wrong_key, 0, 1)] {
        let mut segment = super::record::encode_file_header(
            &crate::shader_disk_cache::SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            gfx10_spv::SPIRV_COMPILER_EPOCH,
            gfx10_spv::SPIRV_BVH_EPOCH,
        )
        .to_vec();
        segment.extend(super::record::frame_record(
            super::record::KIND_INPUT,
            &crafted.encode(),
        ));
        let path = captured.join("capture-crafted.nyxcap");
        fs::write(&path, segment).expect("write segment");
        fs::write(&out, b"the cache in use").expect("write old cache");
        let report = rebuild_shader_cache(
            &captured,
            &RebuildOptions {
                output: Some(&out),
                overwrite: true,
                ..RebuildOptions::default()
            },
        )
        .expect("rebuild");
        assert_eq!(
            (report.env_mismatch_inputs, report.key_mismatches),
            (env_mismatches, key_mismatches)
        );
        assert!(report.cache.is_none());
        assert_eq!(fs::read(&out).expect("old cache"), b"the cache in use");
        fs::remove_file(path).expect("remove segment");
    }
}

/// A segment of this build holding `records`, then `tail` as it is.
fn crafted_segment(dir: &Path, records: &[(u8, Vec<u8>)], tail: &[u8]) -> PathBuf {
    let mut bytes = super::record::encode_file_header(
        &crate::shader_disk_cache::SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        gfx10_spv::SPIRV_COMPILER_EPOCH,
        gfx10_spv::SPIRV_BVH_EPOCH,
    )
    .to_vec();
    for (kind, payload) in records {
        bytes.extend(super::record::frame_record(*kind, payload));
    }
    bytes.extend_from_slice(tail);
    let path = dir.join("capture-crafted.nyxcap");
    fs::write(&path, bytes).expect("write segment");
    path
}

#[test]
fn the_offline_verdict_judges_what_is_missing_now() {
    use super::record::{KIND_INPUT, KIND_STATS, StatsRecord};
    let dir = TempDir::new("verdict");
    let (cache, capture) = capturing_cache(&dir.0);
    drive(&cache, &[request(spirv_blob(1), ShaderStage::Vertex)]);
    capture.flush();
    let record = Capture::read(&dir.0)
        .expect("read")
        .inputs
        .values()
        .next()
        .expect("input")
        .record
        .clone();
    let judged = |records: &[(u8, Vec<u8>)], tail: &[u8]| {
        let path = crafted_segment(&dir.0, records, tail);
        let info = rebuild_shader_cache(&dir.0, &RebuildOptions::default())
            .expect("rebuild")
            .capture;
        fs::remove_file(path).expect("remove segment");
        (info.incomplete_reasons(), info.unverified_reasons(), info)
    };
    let stats = |dropped_queue, dropped_keys| {
        (
            KIND_STATS,
            StatsRecord {
                dropped_queue,
                dropped_keys,
                ..StatsRecord::default()
            }
            .encode(),
        )
    };

    let (lacking, unverified, _) = judged(&[], &[]);
    assert!(lacking.is_empty() && unverified.is_empty(), "{lacking:?}");

    let mut orphan = record.clone();
    orphan.blob[0] ^= 0xff;
    let (lacking, _, info) = judged(&[(KIND_INPUT, orphan.encode())], &[]);
    assert_eq!(info.inputs_without_bytes, 1);
    assert_eq!(lacking, ["1 inputs lack their shader bytes"]);

    // A dropped input that is still absent, then one that a later attempt captured.
    let stage = crate::shader::stage_key(record.stage);
    let (lacking, unverified, _) = judged(&[stats(1, vec![([7; 32], stage)])], &[]);
    assert_eq!(lacking, ["1 dropped inputs were never captured"]);
    assert!(unverified.is_empty(), "{unverified:?}");
    let (lacking, unverified, _) = judged(&[stats(1, vec![(record.cache_digest, stage)])], &[]);
    assert!(lacking.is_empty() && unverified.is_empty(), "{lacking:?}");

    // Counted drops with no list: not known to be missing, not known to be there.
    let (lacking, unverified, _) = judged(&[stats(2, Vec::new())], &[]);
    assert!(lacking.is_empty(), "{lacking:?}");
    assert_eq!(
        unverified,
        ["2 drops or write errors with no list of what was lost"]
    );

    // A damaged header hides the records after it; a cut one is only a torn record.
    let good = super::record::frame_record(KIND_INPUT, &record.encode());
    let mut damaged = good.clone();
    damaged[0] ^= 0xff;
    damaged.extend_from_slice(&good);
    let (lacking, _, info) = judged(&[], &damaged);
    assert_eq!((info.damaged_segments, info.truncated_segments), (1, 0));
    assert_eq!(info.unread_bytes, damaged.len() as u64);
    assert_eq!(lacking, ["1 segments are damaged part way"]);
    let mut oversized = good.clone();
    oversized[5..9].copy_from_slice(&u32::MAX.to_le_bytes());
    let (_, _, info) = judged(&[], &oversized);
    assert_eq!((info.damaged_segments, info.truncated_segments), (1, 0));
    let (lacking, _, info) = judged(&[], &good[..good.len() - 1]);
    assert_eq!((info.damaged_segments, info.truncated_segments), (0, 1));
    assert!(lacking.is_empty(), "{lacking:?}");
}

/// Everything translated, with the replay asked for.
fn replayed(captured: &Path, range: Option<(usize, usize)>) -> PipelineReplayReport {
    rebuild_shader_cache(
        captured,
        &RebuildOptions {
            pipelines: Some(PipelineReplayOptions { range }),
            ..RebuildOptions::default()
        },
    )
    .expect("rebuild")
    .pipelines
    .expect("replay")
}

/// `b0` of the triangle vertex shader.
fn triangle_root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
}

#[test]
fn a_replayed_pipeline_asks_for_the_keys_the_live_path_asks_for() {
    let dir = TempDir::new("replay-live");
    let captured = dir.0.join("captured");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root signature");
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let (live, capture) = capturing_cache(&captured);
    let live = Arc::new(live);
    let compute = nobc_compute(&NOBC_NOP);
    let graphics = PendingGraphicsTranslation {
        mem_charge: Default::default(),
        vs_bytes: DXIL_VS.into(),
        ps_bytes: Some(DXIL_PS.into()),
        rs_meta: triangle_root_sig(),
        render_targets: Vec::new(),
        ctx: GraphicsMaterializerContext {
            shader_cache: Arc::clone(&live),
            host: Arc::clone(&host),
            reaper: Arc::clone(&reaper),
            inline_sampler_root_sigs: Arc::default(),
        },
    };
    translate_graphics(&graphics, rs_id, None, 0, None).expect("graphics");
    let pending = PendingComputeTranslation {
        mem_charge: Default::default(),
        raw_bytecode: compute.as_slice().into(),
        rs_meta: root_sig(),
        ctx: ComputeMaterializerContext {
            shader_cache: Arc::clone(&live),
            host: Arc::clone(&host),
            reaper: Arc::clone(&reaper),
            inline_sampler_root_sigs: Arc::default(),
        },
    };
    translate_compute(&pending, rs_id, None, 0, None).expect("compute");
    live.record_pipeline(
        CapturePipelineKind::Graphics,
        &triangle_root_sig(),
        &[
            (ShaderStage::Vertex, DXIL_VS),
            (ShaderStage::Fragment, DXIL_PS),
        ],
    );
    live.record_pipeline(
        CapturePipelineKind::Compute,
        &root_sig(),
        &[(ShaderStage::Compute, &compute)],
    );
    capture.flush();

    let replay = replayed(&captured, None);
    assert_eq!((replay.pipelines, replay.replayed), (2, 2));
    assert_eq!((replay.unreadable, replay.panicked), (0, 0));
    assert_eq!((replay.unique_shaders, replay.new_shaders), (3, 0));
    assert_eq!((replay.launch_keys, replay.launch_keys_reproduced), (3, 3));
    assert_eq!(replay.requests.len(), 3);
    assert_eq!(replay.refused_pairs, Vec::new());
    for request in &replay.requests {
        assert!(request.requested && !request.approximate, "{request:?}");
        assert_eq!(request.status, RebuildStatus::Compiled, "{request:?}");
    }
}

#[test]
fn pipeline_shaders_nothing_asked_for_are_translated_and_reported_apart() {
    let dir = TempDir::new("replay-new");
    let captured = dir.0.join("captured");
    let (live, capture) = capturing_cache(&captured);
    // The one input a launch translated; it is in one of the pipelines too.
    let known = nobc_compute(&NOBC_NOP);
    drive(
        &live,
        &[rooted(
            known.clone(),
            ShaderStage::Compute,
            ShaderCompileOptions::default(),
        )],
    );
    let bad = nobc_compute(&NOBC_BAD);
    let bad_pixel = sm5_compute();
    for (shader, rs) in [
        (&known, root_sig()),
        (&bad, root_sig()),
        // The same shader under another layout is the same work only if its key is the same.
        (&bad, triangle_root_sig()),
    ] {
        live.record_pipeline(
            CapturePipelineKind::Compute,
            &rs,
            &[(ShaderStage::Compute, shader)],
        );
    }
    live.record_pipeline(
        CapturePipelineKind::Graphics,
        &triangle_root_sig(),
        &[
            (ShaderStage::Vertex, DXIL_VS),
            (ShaderStage::Fragment, &bad_pixel),
        ],
    );
    capture.flush();

    let report = rebuild_shader_cache(&captured, &RebuildOptions::default()).expect("default");
    assert!(report.pipelines.is_none());
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.capture.untranslated_pipeline_shaders, 3);

    let replay = replayed(&captured, None);
    assert_eq!((replay.pipelines, replay.replayed), (4, 4));
    assert_eq!((replay.shader_references, replay.unique_shaders), (5, 4));
    assert_eq!(replay.new_shaders, 3);
    assert_eq!((replay.launch_keys, replay.launch_keys_reproduced), (1, 1));
    let of = |bytes: &[u8]| {
        let digest = *blake3::hash(bytes).as_bytes();
        replay
            .requests
            .iter()
            .filter(|r| r.shader_digest == digest)
            .collect::<Vec<_>>()
    };
    assert!(of(&known).iter().all(|r| r.requested && !r.new_shader));
    let refused = of(&bad);
    assert_eq!(refused.len(), 2);
    for request in refused {
        assert_eq!(request.status, RebuildStatus::Failed);
        assert!(request.new_shader && !request.requested && !request.approximate);
        let reason = request.reason.as_deref().expect("reason");
        assert!(reason.contains("GFX10 code at 0x4"), "{reason}");
        assert!(
            request.window.is_empty(),
            "windows only for selected shaders"
        );
    }
    let pixel = of(&bad_pixel);
    assert_eq!(pixel.len(), 1);
    assert_eq!(pixel[0].status, RebuildStatus::Failed);
    assert!(!pixel[0].approximate);
    // A launch stops at the refused pixel shader; the vertex shader is translated all the same.
    let vertex = of(DXIL_VS);
    assert_eq!(vertex.len(), 1);
    assert_eq!(vertex[0].status, RebuildStatus::Compiled);
    assert!(vertex[0].approximate);

    // Two halves of the pipelines cover what all of them cover.
    let keys = |replay: &PipelineReplayReport| {
        replay
            .requests
            .iter()
            .map(|r| r.cache_digest)
            .collect::<std::collections::BTreeSet<_>>()
    };
    let first = replayed(&captured, Some((0, 2)));
    let second = replayed(&captured, Some((2, 100)));
    assert_eq!((first.replayed, second.replayed), (2, 2));
    assert_eq!(second.range, (2, 4));
    let mut both = keys(&first);
    both.extend(keys(&second));
    assert_eq!(both, keys(&replay));

    // A shader only pipelines name can be selected, with the operations around its failure.
    let only = vec![blake3::hash(&bad).to_hex()[..16].to_owned()];
    let report = rebuild_shader_cache(
        &captured,
        &RebuildOptions {
            only: &only,
            pipelines: Some(PipelineReplayOptions::default()),
            ..RebuildOptions::default()
        },
    )
    .expect("selected");
    assert!(report.entries.is_empty());
    let selected = report.pipelines.expect("replay");
    assert_eq!((selected.replayed, selected.requests.len()), (2, 2));
    let window = selected.requests[0].window.join("\n");
    assert!(window.contains("> 0x0004"), "{window}");
}

#[test]
fn pipelines_without_any_translated_input_can_be_replayed_but_make_no_cache() {
    let dir = TempDir::new("replay-no-inputs");
    let captured = dir.0.join("captured");
    let (live, capture) = capturing_cache(&captured);
    live.record_pipeline(
        CapturePipelineKind::Compute,
        &root_sig(),
        &[(ShaderStage::Compute, &nobc_compute(&NOBC_NOP))],
    );
    capture.flush();

    let replay = replayed(&captured, None);
    assert_eq!((replay.replayed, replay.requests.len()), (1, 1));
    assert_eq!(replay.requests[0].status, RebuildStatus::Compiled);
    assert_eq!(replay.device.observed_inputs, 0);

    let out = dir.0.join("out.spvcache");
    for (output, pipelines) in [
        (None, None),
        (Some(out.as_path()), Some(PipelineReplayOptions::default())),
    ] {
        let result = rebuild_shader_cache(
            &captured,
            &RebuildOptions {
                output,
                pipelines,
                ..RebuildOptions::default()
            },
        );
        assert!(matches!(result, Err(RebuildError::NoInputs)));
    }
    assert!(!out.exists());
}

#[test]
fn a_shader_whose_check_panics_stays_in_the_replay_report() {
    let dir = TempDir::new("replay-panic");
    let captured = dir.0.join("captured");
    let (live, capture) = capturing_cache(&captured);
    live.record_pipeline(
        CapturePipelineKind::Compute,
        &root_sig(),
        &[(ShaderStage::Compute, &nobc_compute(&NOBC_NOP))],
    );
    capture.flush();
    let report = rebuild_shader_cache(
        &captured,
        &RebuildOptions {
            pipelines: Some(PipelineReplayOptions::default()),
            validator: Some(&|_| panic!("validator")),
            ..RebuildOptions::default()
        },
    )
    .expect("rebuild");
    let replay = report.pipelines.expect("replay");
    assert_eq!((replay.panicked, replay.requests.len()), (1, 1));
    assert_eq!(replay.requests[0].status, RebuildStatus::Panicked);
    assert!(replay.requests[0].reason.is_some());
}

#[test]
fn replay_options_follow_the_capture_and_count_each_dissenter_once() {
    let dir = TempDir::new("replay-options");
    let captured = dir.0.join("captured");
    let (live, capture) = capturing_cache(&captured);
    let shader = nobc_compute(&NOBC_NOP);
    drive(
        &live,
        &[rooted(
            shader.clone(),
            ShaderStage::Compute,
            ShaderCompileOptions::default(),
        )],
    );
    live.record_pipeline(
        CapturePipelineKind::Compute,
        &root_sig(),
        &[(ShaderStage::Compute, &shader)],
    );
    capture.flush();
    let record = Capture::read(&captured)
        .expect("read")
        .inputs
        .values()
        .next()
        .expect("input")
        .record
        .clone();
    // Differs in the budget and in two options, and is still one input.
    let mut other = record.clone();
    other.max_words = 7;
    other.options.bvh_telemetry = !other.options.bvh_telemetry;
    other.options.f32_denorm_mode = match other.options.f32_denorm_mode {
        F32DenormMode::HardwareFtz32 => F32DenormMode::default(),
        _ => F32DenormMode::HardwareFtz32,
    };
    let more = |env: bool| -> Vec<(u8, Vec<u8>)> {
        // Two more inputs that agree with each other, so that the odd one is the minority.
        (1..=2)
            .map(|n| {
                let mut agreeing = record.clone();
                agreeing.blob[0] ^= n;
                agreeing.env_force_bvh_stub ^= env;
                (super::record::KIND_INPUT, agreeing.encode())
            })
            .chain([(super::record::KIND_INPUT, other.encode())])
            .collect()
    };
    let path = crafted_segment(&captured, &more(false), &[]);
    let replay = replayed(&captured, None);
    assert_eq!(replay.device.observed_inputs, 4);
    assert_eq!(replay.device.dissenting_inputs, 1);
    assert_eq!((replay.env_mismatch, replay.requests.len()), (0, 1));
    fs::remove_file(path).expect("remove segment");

    // Most inputs come from a process with the other override: nothing here would match it.
    let mut flipped = more(true);
    flipped.pop();
    let mut third = record.clone();
    third.blob[0] ^= 4;
    third.env_force_bvh_stub = !third.env_force_bvh_stub;
    flipped.push((super::record::KIND_INPUT, third.encode()));
    crafted_segment(&captured, &flipped, &[]);
    let replay = replayed(&captured, None);
    assert_eq!((replay.env_mismatch, replay.requests.len()), (1, 0));
}

#[test]
fn a_pair_that_pipeline_creation_refuses_is_reported_apart() {
    let dir = TempDir::new("replay-refused-pair");
    let captured = dir.0.join("captured");
    let (live, capture) = capturing_cache(&captured);
    let pixel = nobc_pixel_with_input();
    // The pixel shader takes an input from a header table, and the vertex shader has none.
    for _ in 0..2 {
        live.record_pipeline(
            CapturePipelineKind::Graphics,
            &triangle_root_sig(),
            &[
                (ShaderStage::Vertex, DXIL_VS),
                (ShaderStage::Fragment, &pixel),
            ],
        );
    }
    capture.flush();

    let replay = replayed(&captured, None);
    for request in &replay.requests {
        assert_eq!(request.status, RebuildStatus::Compiled, "{request:?}");
    }
    assert_eq!(replay.refused_pairs.len(), 1);
    let refused = &replay.refused_pairs[0];
    assert_eq!(refused.producer_digest, *blake3::hash(DXIL_VS).as_bytes());
    assert_eq!(refused.pixel_digest, *blake3::hash(&pixel).as_bytes());
    assert_eq!(
        refused.reason,
        "NOBC FSSM pixel inputs need a NOBC FSSM producer"
    );
    assert_eq!(refused.pipelines, 1);
}

#[test]
fn a_cache_holds_what_the_pipelines_ask_for_now_besides_the_captured_inputs() {
    let dir = TempDir::new("launch-keys");
    let captured = dir.0.join("captured");
    let out = dir.0.join("rebuilt.spvcache");
    let (live, capture) = capturing_cache(&captured);
    let rs = triangle_root_sig();
    // Both stages were asked for with options that this pipeline no longer leads to.
    let stale = ShaderCompileOptions {
        force_sampler_table: true,
        ..ShaderCompileOptions::default()
    };
    for (stage, bytes) in [
        (ShaderStage::Vertex, DXIL_VS),
        (ShaderStage::Fragment, DXIL_PS),
    ] {
        live.get_or_compile_with_root_options_and_budget(bytes, stage, Some(&rs), stale, 1_000_000)
            .expect("translate");
    }
    live.record_pipeline(
        CapturePipelineKind::Graphics,
        &rs,
        &[
            (ShaderStage::Vertex, DXIL_VS),
            (ShaderStage::Fragment, DXIL_PS),
        ],
    );
    let compute = nobc_compute(&NOBC_NOP);
    live.get_or_compile_with_root_options_and_budget(
        &compute,
        ShaderStage::Compute,
        Some(&root_sig()),
        ShaderCompileOptions::default(),
        1_000_000,
    )
    .expect("translate");
    capture.flush();

    let rebuild = |variants| {
        rebuild_shader_cache(
            &captured,
            &RebuildOptions {
                output: Some(&out),
                overwrite: true,
                variants,
                ..RebuildOptions::default()
            },
        )
        .expect("rebuild")
    };
    // Two stages and the compute input; its telemetry key was not asked for.
    let report = rebuild(RebuildVariants::default());
    let keys = report.launch.expect("launch keys");
    assert_eq!(
        (keys.pipelines, keys.added, keys.not_asked.len()),
        (1, 2, 2)
    );
    assert_eq!(
        (keys.checked, keys.missing, keys.absent_variants),
        (3, Some(0), 1)
    );
    assert_eq!(report.entries.len(), 5);
    let with_telemetry = RebuildVariants {
        telemetry: true,
        ..RebuildVariants::default()
    };
    let keys = rebuild(with_telemetry).launch.expect("launch keys");
    assert_eq!(
        (keys.checked, keys.missing, keys.absent_variants),
        (4, Some(0), 0)
    );
    let (written, _) = ShaderCache::load_from_path(&out);
    let now = ShaderCompileOptions::default();
    assert!(written.contains_entry(DXIL_VS, ShaderStage::Vertex, Some(&rs), now));
    assert!(written.contains_entry(DXIL_PS, ShaderStage::Fragment, Some(&rs), now));
}
