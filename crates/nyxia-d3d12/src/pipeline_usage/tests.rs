use super::*;

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use gantry_host_api::pipeline::{DepthState, RasterState, RenderTargetState};
use gantry_host_api::resource::Format;
use gantry_host_api::{HostGpu, RootSignatureId};

use crate::host_handle::{DeferredHostHandleReaper, OwnedRootSignature};
use crate::pipeline::tests::RecordingPipelineHost;
use crate::pipeline_prewarm::PrewarmConfig;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const TIMEOUT: Duration = Duration::from_secs(20);
/// Marker of the compute job that parks the single prewarm worker until released.
const BLOCKER: u32 = 100;

fn telemetry_guard() -> std::sync::MutexGuard<'static, ()> {
    crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

fn pso_snapshot() -> crate::trace::PsoLifecycleSnapshot {
    crate::trace::snapshot_gpu_execution_milestones().pso
}

fn key(byte: u8, variant: u8) -> PipelineUsageKey {
    PipelineUsageKey {
        digest: [byte; 32],
        variant,
    }
}

fn entry(byte: u8, seq: u32, binds: u64, last_seen: u32) -> UsageEntry {
    UsageEntry {
        key: key(byte, 0),
        stage: UsageStage::Compute,
        min_first_bind_seq: seq,
        bind_count: binds,
        sessions_bound: 1,
        last_seen_session: last_seen,
    }
}

fn observation(byte: u8, first_seq: u32, binds: u64) -> UsageObservation {
    UsageObservation {
        key: key(byte, 0),
        stage: UsageStage::Compute,
        first_seq,
        binds,
    }
}

/// Recompute the trailing checksum after a test patched the body.
fn reseal(mut bytes: Vec<u8>) -> Vec<u8> {
    let body_end = bytes.len() - USAGE_CHECKSUM_LEN;
    let sum = blake3::hash(&bytes[..body_end]);
    bytes[body_end..].copy_from_slice(sum.as_bytes());
    bytes
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nyxia-usage-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------------------------
// Format
// ---------------------------------------------------------------------------------------------

#[test]
fn format_round_trips_with_fixed_size_records() {
    let entries = vec![
        entry(1, 0, 40, 3),
        UsageEntry {
            key: key(2, 4),
            stage: UsageStage::Graphics,
            min_first_bind_seq: 7,
            bind_count: u64::MAX,
            sessions_bound: 9,
            last_seen_session: 5,
        },
        entry(3, 7, 2, 1),
    ];
    let bytes = encode_usage_file(11, &entries);
    assert_eq!(
        bytes.len(),
        USAGE_HEADER_LEN + 3 * USAGE_RECORD_LEN + USAGE_CHECKSUM_LEN
    );
    assert_eq!(&bytes[..8], b"NYXPUSG1");
    let decoded = decode_usage_file(&bytes).expect("valid file");
    assert_eq!(decoded.session, 11);
    let mut expected = entries;
    expected.sort_by(priority_cmp);
    assert_eq!(decoded.entries, expected);
    // Empty journals are valid too.
    let empty = decode_usage_file(&encode_usage_file(0, &[])).expect("empty file");
    assert!(empty.entries.is_empty());
    assert_eq!(MAX_USAGE_FILE_BYTES, 32 + 80_000 * 64 + 32);
}

#[test]
fn corrupt_files_are_rejected() {
    let good = encode_usage_file(2, &[entry(1, 0, 1, 2), entry(2, 1, 1, 2)]);
    assert!(decode_usage_file(&good).is_ok());

    let mut bad_magic = good.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        decode_usage_file(&reseal(bad_magic)),
        Err(UsageFormatError::BadMagic)
    );

    let mut bad_version = good.clone();
    bad_version[8..12].copy_from_slice(&(USAGE_FORMAT_VERSION + 1).to_le_bytes());
    assert_eq!(
        decode_usage_file(&reseal(bad_version)),
        Err(UsageFormatError::VersionMismatch)
    );

    // A version-1 journal (compute entries keyed by translated SPIR-V) is orphaned, not
    // misread: it fails closed so no stale compute identity can ever match a raw-bytecode key.
    assert_eq!(USAGE_FORMAT_VERSION, 2);
    let mut v1_file = good.clone();
    v1_file[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        decode_usage_file(&reseal(v1_file)),
        Err(UsageFormatError::VersionMismatch)
    );

    assert_eq!(
        decode_usage_file(&good[..good.len() - 1]),
        Err(UsageFormatError::Truncated)
    );
    assert_eq!(decode_usage_file(&[]), Err(UsageFormatError::Truncated));
    assert_eq!(
        decode_usage_file(&good[..USAGE_HEADER_LEN]),
        Err(UsageFormatError::Truncated)
    );

    let mut flipped_body = good.clone();
    flipped_body[USAGE_HEADER_LEN + 40] ^= 1;
    assert_eq!(
        decode_usage_file(&flipped_body),
        Err(UsageFormatError::BadChecksum)
    );
    let mut flipped_sum = good.clone();
    let last = flipped_sum.len() - 1;
    flipped_sum[last] ^= 1;
    assert_eq!(
        decode_usage_file(&flipped_sum),
        Err(UsageFormatError::BadChecksum)
    );

    // Entry count disagreeing with the file length.
    let mut wrong_count = good.clone();
    wrong_count[16..20].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        decode_usage_file(&reseal(wrong_count)),
        Err(UsageFormatError::Truncated)
    );
    // Declared entry count over the hard cap.
    let mut huge_count = good.clone();
    huge_count[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        decode_usage_file(&reseal(huge_count)),
        Err(UsageFormatError::Oversized)
    );
    // File larger than the byte cap.
    assert_eq!(
        decode_usage_file(&vec![0u8; MAX_USAGE_FILE_BYTES + 1]),
        Err(UsageFormatError::Oversized)
    );

    // Unknown stage, out-of-range variants, and duplicate keys.
    let mut bad_stage = good.clone();
    bad_stage[USAGE_HEADER_LEN + 33] = 9;
    assert_eq!(
        decode_usage_file(&reseal(bad_stage)),
        Err(UsageFormatError::BadRecord)
    );
    let mut bad_gfx_variant = encode_usage_file(
        1,
        &[UsageEntry {
            key: key(1, 0),
            stage: UsageStage::Graphics,
            ..entry(1, 0, 1, 1)
        }],
    );
    bad_gfx_variant[USAGE_HEADER_LEN + 32] = VARIANT_COUNT as u8;
    assert_eq!(
        decode_usage_file(&reseal(bad_gfx_variant)),
        Err(UsageFormatError::BadRecord)
    );
    let mut bad_compute_variant = good.clone();
    bad_compute_variant[USAGE_HEADER_LEN + 32] = 1;
    assert_eq!(
        decode_usage_file(&reseal(bad_compute_variant)),
        Err(UsageFormatError::BadRecord)
    );
    let dup = encode_usage_file(1, &[entry(5, 0, 1, 1), entry(5, 1, 2, 1)]);
    assert_eq!(decode_usage_file(&dup), Err(UsageFormatError::DuplicateKey));
}

#[test]
fn load_from_path_fails_closed_to_an_empty_journal() {
    let dir = temp_dir("load");
    let missing = dir.join("missing.bin");
    let (j, out) = PipelineUsageJournal::load_from_path(&missing, 16);
    assert_eq!(out.status, UsageLoadStatus::Missing);
    assert_eq!((j.loaded_entries(), j.session()), (0, 1));

    let garbage = dir.join("garbage.bin");
    std::fs::write(
        &garbage,
        b"definitely not a journal at all, but long enough to parse!!",
    )
    .unwrap();
    let (j, out) = PipelineUsageJournal::load_from_path(&garbage, 16);
    assert_eq!(out.status, UsageLoadStatus::Corrupt);
    assert_eq!(j.loaded_entries(), 0);

    let mut truncated = encode_usage_file(3, &[entry(1, 0, 1, 3)]);
    truncated.truncate(USAGE_HEADER_LEN + 10);
    let truncated_path = dir.join("truncated.bin");
    std::fs::write(&truncated_path, &truncated).unwrap();
    assert_eq!(
        PipelineUsageJournal::load_from_path(&truncated_path, 16)
            .1
            .status,
        UsageLoadStatus::Corrupt
    );

    let mut other_version = encode_usage_file(3, &[entry(1, 0, 1, 3)]);
    other_version[8..12].copy_from_slice(&99u32.to_le_bytes());
    let version_path = dir.join("version.bin");
    std::fs::write(&version_path, reseal(other_version)).unwrap();
    assert_eq!(
        PipelineUsageJournal::load_from_path(&version_path, 16)
            .1
            .status,
        UsageLoadStatus::VersionMismatch
    );

    let oversized = dir.join("oversized.bin");
    std::fs::write(&oversized, vec![0u8; MAX_USAGE_FILE_BYTES + 100]).unwrap();
    let (j, out) = PipelineUsageJournal::load_from_path(&oversized, 16);
    assert_eq!(out.status, UsageLoadStatus::Oversized);
    assert_eq!(j.loaded_entries(), 0);
    assert!(
        out.file_bytes <= MAX_USAGE_FILE_BYTES as u64 + 1,
        "bounded read"
    );

    // A directory in place of the file is an unreadable path, never a panic.
    assert_eq!(
        PipelineUsageJournal::load_from_path(&dir, 16).1.status,
        UsageLoadStatus::ReadFailed
    );

    let valid = dir.join("valid.bin");
    std::fs::write(
        &valid,
        encode_usage_file(6, &[entry(1, 0, 4, 6), entry(2, 3, 1, 6)]),
    )
    .unwrap();
    let (j, out) = PipelineUsageJournal::load_from_path(&valid, 16);
    assert_eq!(out.status, UsageLoadStatus::Loaded);
    assert_eq!(out.entries, 2);
    assert_eq!((j.loaded_entries(), j.session()), (2, 7));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sibling_path_and_env_parsers() {
    assert_eq!(
        sibling_pipeline_usage_path(Path::new("cache/vk_pipeline_cache.bin")),
        PathBuf::from("cache/vk_pipeline_cache.bin.pipeline_usage.bin")
    );
    assert!(!parse_usage_disable(None));
    assert!(!parse_usage_disable(Some("0")));
    assert!(!parse_usage_disable(Some("")));
    assert!(parse_usage_disable(Some(" 1 ")));
    assert!(parse_usage_disable(Some("TRUE")));
    assert!(parse_usage_disable(Some("on")));
    assert_eq!(parse_prewarm_usage_cap(None), DEFAULT_PREWARM_USAGE_CAP);
    assert_eq!(
        parse_prewarm_usage_cap(Some("bogus")),
        DEFAULT_PREWARM_USAGE_CAP
    );
    assert_eq!(parse_prewarm_usage_cap(Some(" 12 ")), 12);
    assert_eq!(parse_prewarm_usage_cap(Some("0")), 0);
    assert_eq!(
        parse_prewarm_usage_cap(Some("999999999")),
        MAX_USAGE_ENTRIES
    );
}

// ---------------------------------------------------------------------------------------------
// Rank merge and pruning
// ---------------------------------------------------------------------------------------------

#[test]
fn priority_is_earliest_first_bind_then_most_frequent() {
    let merged = merge_usage(
        &[entry(1, 5, 10, 1), entry(2, 2, 1, 1)],
        2,
        &[observation(3, 2, 50), observation(4, 9, 1000)],
    );
    let order: Vec<u8> = merged.iter().map(|e| e.key.digest[0]).collect();
    // seq 2 ties: more binds first (3 before 2); then seq 5, then seq 9.
    assert_eq!(order, vec![3, 2, 1, 4]);
}

#[test]
fn merge_accumulates_across_sessions_and_keeps_the_best_first_seq() {
    let s1 = merge_usage(&[], 1, &[observation(1, 8, 3)]);
    assert_eq!(s1[0].min_first_bind_seq, 8);
    let s2 = merge_usage(&s1, 2, &[observation(1, 2, 4)]);
    assert_eq!(s2.len(), 1);
    let e = s2[0];
    assert_eq!(e.min_first_bind_seq, 2, "min over sessions");
    assert_eq!(e.bind_count, 7);
    assert_eq!(e.sessions_bound, 2);
    assert_eq!(e.last_seen_session, 2);
    // A later session that binds it later never worsens the persisted rank.
    let s3 = merge_usage(&s2, 3, &[observation(1, 90, 1)]);
    assert_eq!(s3[0].min_first_bind_seq, 2);
    assert_eq!(s3[0].bind_count, 8);
}

#[test]
fn merge_is_idempotent_for_a_fixed_baseline_and_counts_saturate() {
    let baseline = [entry(1, 4, u64::MAX - 1, 1)];
    let obs = [observation(1, 6, 10), observation(2, 0, 1)];
    let a = merge_usage(&baseline, 2, &obs);
    let b = merge_usage(&baseline, 2, &obs);
    assert_eq!(a, b, "re-merging the same session must not double count");
    assert_eq!(
        a.iter().find(|e| e.key.digest[0] == 1).unwrap().bind_count,
        u64::MAX
    );
    // Zero-bind observations are ignored.
    assert!(merge_usage(&[], 1, &[observation(1, 0, 0)]).is_empty());
}

#[test]
fn entries_unbound_for_n_sessions_are_pruned() {
    let baseline = [entry(1, 0, 5, 1), entry(2, 1, 5, 1)];
    // Session 8: unbound for 7 sessions (2..=8 minus none) -> still kept.
    let kept = merge_usage(&baseline, 1 + PRUNE_UNBOUND_SESSIONS - 1, &[]);
    assert_eq!(kept.len(), 2);
    // Session 9: the 8th consecutive unbound session -> pruned.
    let pruned = merge_usage(&baseline, 1 + PRUNE_UNBOUND_SESSIONS, &[]);
    assert!(pruned.is_empty());
    // Binding one of them refreshes only that one.
    let mixed = merge_usage(
        &baseline,
        1 + PRUNE_UNBOUND_SESSIONS,
        &[observation(2, 0, 1)],
    );
    assert_eq!(mixed.len(), 1);
    assert_eq!(mixed[0].key.digest[0], 2);
}

#[test]
fn hard_entry_cap_evicts_the_lowest_priority_tail() {
    let baseline: Vec<UsageEntry> = (0..MAX_USAGE_ENTRIES as u32 + 5)
        .map(|i| UsageEntry {
            key: PipelineUsageKey {
                digest: {
                    let mut d = [0u8; 32];
                    d[..4].copy_from_slice(&i.to_le_bytes());
                    d
                },
                variant: 0,
            },
            stage: UsageStage::Compute,
            min_first_bind_seq: 100 + i,
            bind_count: 1,
            sessions_bound: 1,
            last_seen_session: 1,
        })
        .collect();
    let merged = merge_usage(&baseline, 2, &[observation(250, 0, 1)]);
    assert_eq!(merged.len(), MAX_USAGE_ENTRIES);
    assert_eq!(
        merged[0].key.digest[0], 250,
        "new top-priority entry survives"
    );
    let worst = merged.last().unwrap().min_first_bind_seq;
    assert!(
        worst < 100 + MAX_USAGE_ENTRIES as u32 + 5 - 1,
        "tail was evicted"
    );
    // The encoded file respects the byte cap.
    assert!(encode_usage_file(2, &merged).len() <= MAX_USAGE_FILE_BYTES);
}

// ---------------------------------------------------------------------------------------------
// Fixture: templates over a recording host, with a root-signature content digest
// ---------------------------------------------------------------------------------------------

struct UsageFx {
    host: Arc<RecordingPipelineHost>,
    host_arc: Arc<dyn HostGpu>,
    reaper: Arc<DeferredHostHandleReaper>,
    rs: RootSignatureId,
    owner: Arc<OwnedRootSignature>,
}

impl UsageFx {
    /// `pad` extra root signatures shift the handle numbering so two fixtures with the same
    /// layout digest get different `RootSignatureId` values.
    fn new(layout: &[u8], pad: usize) -> Self {
        let host = Arc::new(RecordingPipelineHost::new());
        let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let desc = gantry_host_api::pipeline::RootSignatureDesc::new(&[]);
        let pads: Vec<_> = (0..pad)
            .map(|_| host.create_root_signature(&desc).unwrap())
            .collect();
        let rs = host.create_root_signature(&desc).unwrap();
        drop(pads);
        let owner = Arc::new(
            OwnedRootSignature::new_detached(Arc::clone(&host_arc), rs)
                .with_content_digest(root_signature_content_digest(layout, &[])),
        );
        Self {
            host,
            host_arc,
            reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
            rs,
            owner,
        }
    }

    fn compute(&self, marker: u32) -> ComputePipelineTemplate {
        ComputePipelineTemplate::new(
            self.rs,
            Arc::new(vec![SPIRV_MAGIC, marker]),
            None,
            None,
            Some(Arc::clone(&self.owner)),
        )
    }

    fn mesh(&self, marker: u32) -> MeshPipelineTemplate {
        MeshPipelineTemplate::new(
            self.rs,
            Arc::new(vec![SPIRV_MAGIC, marker]),
            Arc::new(vec![SPIRV_MAGIC, 7]),
            vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            None,
            None,
            None,
            Some(Arc::clone(&self.owner)),
        )
    }

    fn graphics(&self, ps_marker: u32) -> GraphicsPipelineTemplate {
        GraphicsPipelineTemplate::new(
            self.rs,
            Arc::new(vec![SPIRV_MAGIC, 1]),
            Arc::new(vec![SPIRV_MAGIC, ps_marker]),
            Vec::new(),
            Vec::new(),
            vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            Some(Arc::clone(&self.owner)),
        )
    }
}

fn registries() -> (
    crate::graphics_pso_registry::GraphicsPsoRegistry,
    crate::canonical_registry::CanonicalRegistry<
        crate::mesh_compute_templates::MeshPsoCanonicalKey,
        MeshPipelineTemplate,
    >,
    crate::canonical_registry::CanonicalRegistry<
        crate::mesh_compute_templates::ComputePsoCanonicalKey,
        ComputePipelineTemplate,
    >,
) {
    Default::default()
}

fn journal(entries: Vec<UsageEntry>, cap: usize) -> Arc<PipelineUsageJournal> {
    Arc::new(PipelineUsageJournal::from_file(
        UsageFile {
            session: 4,
            entries,
        },
        cap,
    ))
}

fn graphics_digest(fx: &UsageFx, marker: u32) -> [u8; 32] {
    let (g, _, _) = registries();
    let scratch = journal(Vec::new(), 0);
    let (t, _) = g.intern_with_usage(fx.graphics(marker), Some(&scratch));
    t.variants.usage_tracker().expect("tracker").digest()
}

fn mesh_digest(fx: &UsageFx, marker: u32) -> [u8; 32] {
    let (_, m, _) = registries();
    let scratch = journal(Vec::new(), 0);
    let (t, _) = fx.mesh(marker).intern_with_usage(&m, Some(&scratch));
    t.usage_tracker().expect("tracker").digest()
}

fn compute_digest(fx: &UsageFx, marker: u32) -> [u8; 32] {
    let (_, _, c) = registries();
    let scratch = journal(Vec::new(), 0);
    let (t, _) = fx.compute(marker).intern_with_usage(&c, Some(&scratch));
    t.usage_tracker().expect("tracker").digest()
}

fn persisted(digest: [u8; 32], variant: u8, stage: UsageStage, seq: u32, binds: u64) -> UsageEntry {
    UsageEntry {
        key: PipelineUsageKey { digest, variant },
        stage,
        min_first_bind_seq: seq,
        bind_count: binds,
        sessions_bound: 1,
        last_seen_session: 4,
    }
}

// ---------------------------------------------------------------------------------------------
// Cross-session key stability
// ---------------------------------------------------------------------------------------------

#[test]
fn usage_keys_ignore_session_local_root_signature_handles() {
    let layout = b"layout-A";
    let a = UsageFx::new(layout, 0);
    let b = UsageFx::new(layout, 3);
    assert_ne!(a.rs, b.rs, "fixtures must use different handle numbers");

    assert_eq!(graphics_digest(&a, 10), graphics_digest(&b, 10));
    assert_eq!(mesh_digest(&a, 10), mesh_digest(&b, 10));
    assert_eq!(compute_digest(&a, 10), compute_digest(&b, 10));

    // A different layout, or different shader content, is a different pipeline.
    let other_layout = UsageFx::new(b"layout-B", 0);
    assert_ne!(graphics_digest(&a, 10), graphics_digest(&other_layout, 10));
    assert_ne!(compute_digest(&a, 10), compute_digest(&other_layout, 10));
    assert_ne!(graphics_digest(&a, 10), graphics_digest(&a, 11));
    assert_ne!(mesh_digest(&a, 10), mesh_digest(&a, 11));
    assert_ne!(compute_digest(&a, 10), compute_digest(&a, 11));

    // Domain separation: identical numeric markers never alias across pipeline families.
    assert_ne!(mesh_digest(&a, 10), compute_digest(&a, 10));
    assert_ne!(graphics_digest(&a, 10), mesh_digest(&a, 10));
}

#[test]
fn usage_digest_covers_fixed_function_state_and_variant() {
    let fx = UsageFx::new(b"layout", 0);
    let (g, _, _) = registries();
    let scratch = journal(Vec::new(), 0);
    let digest_of = |mutate: &dyn Fn(&mut GraphicsPipelineTemplate)| {
        let mut t = fx.graphics(10);
        mutate(&mut t);
        let (t, _) = g.intern_with_usage(t, Some(&scratch));
        t.variants.usage_tracker().unwrap().digest()
    };
    let base = digest_of(&|_| {});
    assert_eq!(base, digest_of(&|_| {}));
    assert_ne!(base, digest_of(&|t| t.sample_count = 4));
    assert_ne!(
        base,
        digest_of(&|t| t.base_topology = PrimitiveTopology::LineList)
    );
    assert_ne!(
        base,
        digest_of(&|t| t.depth_format = Some(Format::D32Float))
    );
    assert_ne!(base, digest_of(&|t| t.per_instance_slots = vec![1]));

    let k_list = PipelineUsageKey::graphics(base, PrimitiveTopology::TriangleList);
    let k_strip = PipelineUsageKey::graphics(base, PrimitiveTopology::TriangleStrip);
    assert_ne!(k_list, k_strip);
    assert_eq!(k_list.digest, k_strip.digest);
    for code in 0..VARIANT_COUNT as u8 {
        let topology = topology_from_code(code).expect("variant");
        assert_eq!(topology_code(topology), code);
    }
    assert!(topology_from_code(VARIANT_COUNT as u8).is_none());
}

#[test]
fn root_signature_digest_covers_layout_and_inline_samplers() {
    let s1 = InlineStaticSampler {
        words: [1, 2, 3, 4],
        is_compare: false,
    };
    let s2 = InlineStaticSampler {
        is_compare: true,
        ..s1
    };
    let base = root_signature_content_digest(b"layout", &[]);
    assert_eq!(base, root_signature_content_digest(b"layout", &[]));
    assert_ne!(base, root_signature_content_digest(b"layout2", &[]));
    assert_ne!(base, root_signature_content_digest(b"layout", &[s1]));
    assert_ne!(
        root_signature_content_digest(b"layout", &[s1]),
        root_signature_content_digest(b"layout", &[s2])
    );
    assert_ne!(
        root_signature_content_digest(b"layout", &[s1, s2]),
        root_signature_content_digest(b"layout", &[s2, s1])
    );
}

#[test]
fn templates_without_a_root_signature_digest_are_not_tracked() {
    let fx = UsageFx::new(b"layout", 0);
    let owner_without_digest = Arc::new(OwnedRootSignature::new_detached(
        Arc::clone(&fx.host_arc),
        fx.rs,
    ));
    let (g, _, _) = registries();
    let j = journal(Vec::new(), 8);
    let mut t = fx.graphics(10);
    t.owned_root_signature = Some(owner_without_digest);
    let (t, _) = g.intern_with_usage(t, Some(&j));
    assert!(t.variants.usage_tracker().is_none());
    t.get_or_create(&*fx.host_arc, PrimitiveTopology::TriangleList)
        .unwrap();
    assert!(j.observations().is_empty());
    // No journal attached at all: same.
    let (t2, _) = g.intern_with_usage(fx.graphics(11), None);
    assert!(t2.variants.usage_tracker().is_none());
}

// ---------------------------------------------------------------------------------------------
// Recorder
// ---------------------------------------------------------------------------------------------

#[test]
fn recorder_assigns_monotonic_first_bind_sequences_and_counts() {
    let fx = UsageFx::new(b"layout", 0);
    let (g, m, c) = registries();
    let j = journal(Vec::new(), 8);
    let (gt, _) = g.intern_with_usage(fx.graphics(10), Some(&j));
    let (mt, _) = fx.mesh(20).intern_with_usage(&m, Some(&j));
    let (ct, _) = fx.compute(30).intern_with_usage(&c, Some(&j));

    // Materialization that is not a bind (eager creation, prewarm) records nothing.
    gt.materialize_owned(
        &fx.host_arc,
        &fx.reaper,
        PrimitiveTopology::TriangleList,
        crate::pipeline::MaterializeKind::Eager,
    )
    .unwrap();
    ct.materialize_owned(
        &fx.host_arc,
        &fx.reaper,
        crate::pipeline::MaterializeKind::Prewarm,
    )
    .unwrap();
    assert!(j.observations().is_empty());
    assert!(!j.is_dirty());

    // Binds: compute first, then mesh, then two graphics topology variants.
    ct.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    mt.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    gt.get_or_create(&*fx.host_arc, PrimitiveTopology::TriangleList)
        .unwrap();
    gt.get_or_create_owned(&fx.host_arc, &fx.reaper, PrimitiveTopology::LineList)
        .unwrap();
    // Repeat binds (fast path and owned path) only raise the count.
    for _ in 0..4 {
        gt.get_or_create(&*fx.host_arc, PrimitiveTopology::TriangleList)
            .unwrap();
    }
    ct.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();

    let mut obs = j.observations();
    obs.sort_by_key(|o| o.first_seq);
    let summary: Vec<(UsageStage, u8, u32, u64)> = obs
        .iter()
        .map(|o| (o.stage, o.key.variant, o.first_seq, o.binds))
        .collect();
    assert_eq!(
        summary,
        vec![
            (UsageStage::Compute, 0, 0, 2),
            (UsageStage::Mesh, 0, 1, 1),
            (
                UsageStage::Graphics,
                topology_code(PrimitiveTopology::TriangleList),
                2,
                5
            ),
            (
                UsageStage::Graphics,
                topology_code(PrimitiveTopology::LineList),
                3,
                1
            ),
        ]
    );
    assert!(j.is_dirty());
}

#[test]
fn failed_materialization_is_not_a_bind() {
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let j = journal(Vec::new(), 8);
    let (ct, _) = fx.compute(30).intern_with_usage(&c, Some(&j));
    fx.host
        .fail_compute
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(ct.get_or_create_owned(&fx.host_arc, &fx.reaper).is_err());
    assert!(j.observations().is_empty());
    fx.host
        .fail_compute
        .store(false, std::sync::atomic::Ordering::SeqCst);
    ct.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    assert_eq!(j.observations().len(), 1);
}

#[test]
fn checkpoints_are_dirty_only_and_never_double_count() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let baseline = persisted(compute_digest(&fx, 30), 0, UsageStage::Compute, 9, 10);
    let j = journal(vec![baseline], 8);
    assert!(j.take_save_bytes().is_none(), "nothing recorded yet");
    let (ct, _) = fx.compute(30).intern_with_usage(&c, Some(&j));
    for _ in 0..3 {
        ct.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    }
    let first = decode_usage_file(&j.take_save_bytes().expect("dirty")).unwrap();
    assert!(j.take_save_bytes().is_none(), "clean after a checkpoint");
    ct.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    let second = decode_usage_file(&j.take_save_bytes().expect("dirty again")).unwrap();

    assert_eq!(
        first.session, 5,
        "persisted counter advances by one session"
    );
    assert_eq!(second.session, 5);
    assert_eq!(first.entries.len(), 1);
    // 10 persisted + 3 binds, then 10 + 4 (not 10 + 3 + 4): merging is against the baseline.
    assert_eq!(first.entries[0].bind_count, 13);
    assert_eq!(second.entries[0].bind_count, 14);
    assert_eq!(
        second.entries[0].min_first_bind_seq, 0,
        "better than persisted 9"
    );
    assert_eq!(second.entries[0].sessions_bound, 2);

    // A failed write re-marks the journal so the next checkpoint retries.
    assert!(j.take_save_bytes().is_none());
    j.mark_dirty();
    assert!(j.take_save_bytes().is_some());
}

#[test]
fn recorder_is_correct_under_concurrent_binds() {
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let j = journal(Vec::new(), 8);
    let (ct, _) = fx.compute(30).intern_with_usage(&c, Some(&j));
    let threads = 8;
    let per_thread = 200u64;
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let ct = Arc::clone(&ct);
            let host = Arc::clone(&fx.host_arc);
            let reaper = Arc::clone(&fx.reaper);
            std::thread::spawn(move || {
                for _ in 0..per_thread {
                    ct.get_or_create_owned(&host, &reaper).unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let obs = j.observations();
    assert_eq!(obs.len(), 1);
    assert_eq!(obs[0].binds, threads as u64 * per_thread);
    assert_eq!(
        obs[0].first_seq, 0,
        "exactly one sequence number was allocated"
    );
    assert_eq!(fx.host.compute_create_markers().len(), 1, "one host create");
}

#[test]
fn recreated_templates_share_the_session_slot() {
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let j = journal(Vec::new(), 8);
    let (a, _) = fx.compute(30).intern_with_usage(&c, Some(&j));
    let (other, _) = fx.compute(31).intern_with_usage(&c, Some(&j));
    other.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    a.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    drop(a);
    let (a2, is_new) = fx.compute(30).intern_with_usage(&c, Some(&j));
    assert!(is_new, "the weak registry dropped the first instance");
    a2.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    let mut obs = j.observations();
    obs.sort_by_key(|o| o.first_seq);
    assert_eq!(obs.len(), 2, "one slot per key, not per template instance");
    assert_eq!((obs[0].first_seq, obs[0].binds), (0, 1));
    assert_eq!((obs[1].first_seq, obs[1].binds), (1, 2));
}

#[test]
fn slot_state_machine_counts_prewarm_attribution_exactly_once() {
    let _guard = telemetry_guard();
    let j = journal(Vec::new(), 8);
    let before = pso_snapshot();
    // Prewarmed, then bound: counted once however often either event repeats.
    let slot = UsageSlot::new(UsageStage::Compute);
    slot.note_prewarm_compiled();
    slot.note_prewarm_compiled();
    assert_eq!(
        pso_snapshot().usage_journal_prewarmed_unused,
        before.usage_journal_prewarmed_unused + 1
    );
    slot.note_bind(&j);
    slot.note_bind(&j);
    let after = pso_snapshot();
    assert_eq!(
        after.usage_journal_prewarmed_unused,
        before.usage_journal_prewarmed_unused
    );
    assert_eq!(
        after.usage_journal_prewarmed_before_bind,
        before.usage_journal_prewarmed_before_bind + 1
    );
    // Bound first, prewarm finishing afterwards is not "prewarmed before bind".
    let late = UsageSlot::new(UsageStage::Compute);
    late.note_bind(&j);
    late.note_prewarm_compiled();
    let after_late = pso_snapshot();
    assert_eq!(
        after_late.usage_journal_prewarmed_unused,
        after.usage_journal_prewarmed_unused
    );
    assert_eq!(
        after_late.usage_journal_prewarmed_before_bind,
        after.usage_journal_prewarmed_before_bind
    );
}

// ---------------------------------------------------------------------------------------------
// Prewarm scheduling
// ---------------------------------------------------------------------------------------------

/// A pool whose single worker parks inside the compute create of marker [`BLOCKER`], so every
/// later enqueue stays queued and can be inspected in priority order. Dropping it releases the
/// gate first, so a failing assertion can never leave the pool's worker (and the test) hung.
struct Blocked {
    pool: PipelinePrewarmPool,
    gate: Arc<crate::mesh_compute_templates::tests::Gate>,
}

impl Drop for Blocked {
    fn drop(&mut self) {
        self.gate.release();
    }
}

fn blocked_pool(fx: &UsageFx) -> Blocked {
    let gate = crate::mesh_compute_templates::tests::Gate::new();
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let entered_tx = Mutex::new(entered_tx);
    let hook_gate = Arc::clone(&gate);
    *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
        if marker == BLOCKER {
            let _ = entered_tx.lock().unwrap().send(());
            hook_gate.wait();
        }
    }));
    let pool = PipelinePrewarmPool::new(
        Arc::clone(&fx.host_arc),
        Arc::clone(&fx.reaper),
        PrewarmConfig {
            threads: 1,
            queue_capacity: 64,
        },
    );
    let blocked = Blocked { pool, gate };
    let blocker = Arc::new(fx.compute(BLOCKER));
    assert_eq!(
        blocked.pool.enqueue(0, PrewarmTarget::Compute(blocker)),
        EnqueueOutcome::Queued
    );
    entered_rx.recv_timeout(TIMEOUT).expect("worker parked");
    blocked
}

fn drain_order(pool: &PipelinePrewarmPool) -> Vec<String> {
    let mut order = Vec::new();
    while let Some(job) = pool.pop_next_for_test() {
        order.push(match job {
            PrewarmTarget::Graphics(t, topology) => {
                format!(
                    "gfx:{}:{}",
                    t.ps_words().expect("born-resolved")[1],
                    topology_code(topology)
                )
            }
            PrewarmTarget::Mesh(t) => format!("mesh:{}", t.ms_words().expect("born-resolved")[1]),
            PrewarmTarget::Compute(t) => format!("compute:{}", t.cs_words().expect("resolved")[1]),
        });
    }
    order
}

#[test]
fn canonical_create_enqueues_only_recorded_variants_in_priority_order() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (g, m, c) = registries();
    let blocked = blocked_pool(&fx);
    let pool = &blocked.pool;

    let tri_list = topology_code(PrimitiveTopology::TriangleList);
    let tri_strip = topology_code(PrimitiveTopology::TriangleStrip);
    let history = vec![
        // Persisted in "wrong" order on purpose: ranks come from priority, not file order.
        persisted(compute_digest(&fx, 41), 0, UsageStage::Compute, 5, 3),
        persisted(
            graphics_digest(&fx, 11),
            tri_strip,
            UsageStage::Graphics,
            9,
            1,
        ),
        persisted(
            graphics_digest(&fx, 11),
            tri_list,
            UsageStage::Graphics,
            1,
            8,
        ),
        persisted(mesh_digest(&fx, 21), 0, UsageStage::Mesh, 3, 2),
    ];
    let j = journal(history, 4096);
    let before = pso_snapshot();

    // Created in an order unrelated to priority; includes pipelines the journal never saw.
    let (c_unseen, _) = fx.compute(42).intern_with_usage(&c, Some(&j));
    let (c_hist, c_new) = fx.compute(41).intern_with_usage(&c, Some(&j));
    let (m_hist, _) = fx.mesh(21).intern_with_usage(&m, Some(&j));
    let (g_hist, _) = g.intern_with_usage(fx.graphics(11), Some(&j));
    let (g_unseen, _) = g.intern_with_usage(fx.graphics(12), Some(&j));
    assert!(c_new);
    assert_eq!(prewarm_compute_from_journal(pool, &c_unseen, false), 0);
    assert_eq!(prewarm_compute_from_journal(pool, &c_hist, false), 1);
    assert_eq!(prewarm_mesh_from_journal(pool, &m_hist, false), 1);
    assert_eq!(
        prewarm_graphics_from_journal(pool, &g_hist, false),
        2,
        "every recorded topology variant, nothing else"
    );
    assert_eq!(prewarm_graphics_from_journal(pool, &g_unseen, false), 0);

    assert_eq!(
        drain_order(pool),
        vec![
            format!("gfx:11:{tri_list}"),
            "mesh:21".to_string(),
            "compute:41".to_string(),
            format!("gfx:11:{tri_strip}"),
        ],
        "earliest first bind first; unseen pipelines and unrecorded topologies never enqueued"
    );
    let delta = pso_snapshot().saturating_sub(before);
    assert_eq!(
        delta.usage_journal_matched_on_create, 3,
        "per canonical pipeline"
    );
    assert_eq!(
        delta.usage_journal_prewarm_enqueued, 4,
        "per queued variant"
    );
}

#[test]
fn equal_first_bind_ties_break_by_frequency() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let blocked = blocked_pool(&fx);
    let pool = &blocked.pool;
    let j = journal(
        vec![
            persisted(compute_digest(&fx, 51), 0, UsageStage::Compute, 2, 1),
            persisted(compute_digest(&fx, 52), 0, UsageStage::Compute, 2, 99),
        ],
        64,
    );
    for marker in [51, 52] {
        let (t, _) = fx.compute(marker).intern_with_usage(&c, Some(&j));
        assert_eq!(prewarm_compute_from_journal(pool, &t, false), 1);
    }
    assert_eq!(drain_order(pool), vec!["compute:52", "compute:51"]);
}

#[test]
fn eager_pipelines_never_enqueue_redundant_prewarm() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let blocked = blocked_pool(&fx);
    let pool = &blocked.pool;
    let j = journal(
        vec![persisted(
            compute_digest(&fx, 61),
            0,
            UsageStage::Compute,
            0,
            1,
        )],
        64,
    );
    let before = pso_snapshot();
    let (t, _) = fx.compute(61).intern_with_usage(&c, Some(&j));
    assert_eq!(prewarm_compute_from_journal(pool, &t, true), 0);
    assert!(drain_order(pool).is_empty());
    let delta = pso_snapshot().saturating_sub(before);
    assert_eq!(
        delta.usage_journal_matched_on_create, 1,
        "still a journal match"
    );
    assert_eq!(delta.usage_journal_prewarm_enqueued, 0);
}

#[test]
fn prewarm_cap_keeps_only_the_top_ranked_entries() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let blocked = blocked_pool(&fx);
    let pool = &blocked.pool;
    let history: Vec<UsageEntry> = (0..4u32)
        .map(|i| persisted(compute_digest(&fx, 70 + i), 0, UsageStage::Compute, i, 1))
        .collect();
    let j = journal(history, 2);
    let mut queued = 0;
    for i in (0..4u32).rev() {
        let (t, _) = fx.compute(70 + i).intern_with_usage(&c, Some(&j));
        queued += prewarm_compute_from_journal(pool, &t, false);
    }
    assert_eq!(queued, 2);
    assert_eq!(drain_order(pool), vec!["compute:70", "compute:71"]);
    // Cap 0 records but never prewarms.
    let none = journal(
        vec![persisted(
            compute_digest(&fx, 80),
            0,
            UsageStage::Compute,
            0,
            1,
        )],
        0,
    );
    let (t, _) = fx.compute(80).intern_with_usage(&c, Some(&none));
    assert_eq!(prewarm_compute_from_journal(pool, &t, false), 0);
}

#[test]
fn prewarmed_before_bind_and_unused_are_accounted_separately() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let j = journal(
        vec![
            persisted(compute_digest(&fx, 91), 0, UsageStage::Compute, 0, 5),
            persisted(compute_digest(&fx, 92), 0, UsageStage::Compute, 1, 5),
        ],
        64,
    );
    let pool = PipelinePrewarmPool::new(
        Arc::clone(&fx.host_arc),
        Arc::clone(&fx.reaper),
        PrewarmConfig {
            threads: 2,
            queue_capacity: 64,
        },
    );
    let before = pso_snapshot();
    let (a, _) = fx.compute(91).intern_with_usage(&c, Some(&j));
    let (b, _) = fx.compute(92).intern_with_usage(&c, Some(&j));
    let (unseen, _) = fx.compute(93).intern_with_usage(&c, Some(&j));
    assert_eq!(prewarm_compute_from_journal(&pool, &a, false), 1);
    assert_eq!(prewarm_compute_from_journal(&pool, &b, false), 1);
    assert!(pool.wait_idle(TIMEOUT));
    assert!(a.is_materialized() && b.is_materialized() && !unseen.is_materialized());

    let compiled = pso_snapshot().saturating_sub(before);
    assert_eq!(
        compiled.usage_journal_prewarmed_unused, 2,
        "both prewarmed, none bound yet"
    );
    assert_eq!(compiled.usage_journal_prewarmed_before_bind, 0);
    assert_eq!(compiled.usage_journal_unexpected_demand_compiles, 0);

    // Binding a prewarmed pipeline hits the cache: counted as prewarmed-before-bind.
    a.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    a.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    let one_bound = pso_snapshot().saturating_sub(before);
    assert_eq!(one_bound.usage_journal_prewarmed_before_bind, 1);
    assert_eq!(
        one_bound.usage_journal_prewarmed_unused, 1,
        "b is still prewarmed-but-unused"
    );

    // A pipeline the (non-empty) journal never predicted demand-compiles: unexpected.
    unseen
        .get_or_create_owned(&fx.host_arc, &fx.reaper)
        .unwrap();
    let end = pso_snapshot().saturating_sub(before);
    assert_eq!(end.usage_journal_unexpected_demand_compiles, 1);
    assert_eq!(
        end.usage_journal_prewarmed_before_bind, 1,
        "demand compiles are not prewarm hits"
    );
    assert_eq!(end.usage_journal_prewarmed_unused, 1);
    pool.shutdown();
}

#[test]
fn an_empty_journal_never_counts_unexpected_compiles() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"layout", 0);
    let (_, _, c) = registries();
    let j = journal(Vec::new(), 64);
    let before = pso_snapshot();
    let (t, _) = fx.compute(95).intern_with_usage(&c, Some(&j));
    t.get_or_create_owned(&fx.host_arc, &fx.reaper).unwrap();
    let delta = pso_snapshot().saturating_sub(before);
    assert_eq!(delta.usage_journal_unexpected_demand_compiles, 0);
    assert_eq!(
        j.observations().len(),
        1,
        "still recorded for the next session"
    );
}

// ---------------------------------------------------------------------------------------------
// Device attach and the diagnostic toggle
// ---------------------------------------------------------------------------------------------

#[test]
fn device_attach_honors_the_disable_toggle_and_first_attach_wins() {
    let _guard = telemetry_guard();
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let dev = crate::device::create_device(host);
    assert!(dev.state.usage_journal().is_none());
    let j = journal(vec![entry(1, 0, 1, 4), entry(2, 1, 1, 4)], 16);
    let before = pso_snapshot();

    assert!(!dev.state.attach_usage_journal_unless(Arc::clone(&j), true));
    assert!(
        dev.state.usage_journal().is_none(),
        "disabled: nothing attached"
    );
    assert_eq!(
        pso_snapshot().saturating_sub(before).usage_journal_loaded,
        0
    );

    assert!(dev.state.attach_usage_journal_unless(Arc::clone(&j), false));
    assert!(dev.state.usage_journal().is_some());
    assert_eq!(
        pso_snapshot().saturating_sub(before).usage_journal_loaded,
        2
    );
    let other = journal(Vec::new(), 16);
    assert!(
        !dev.state.attach_usage_journal_unless(other, false),
        "first attach wins"
    );
}

#[test]
fn runtime_context_attaches_the_journal_before_any_pipeline() {
    let _guard = telemetry_guard();
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let j = journal(vec![entry(1, 0, 1, 4)], 16);
    let ctx = crate::exports::D3D12RuntimeContext::new(
        host,
        Arc::new(crate::dxgi::FrameSink::new()),
        None,
    )
    .with_usage_journal(Arc::clone(&j));
    assert!(ctx.usage_journal.is_some());
    let dev = crate::exports::create_runtime_device(&ctx, crate::device::DeviceOrigin::Windows);
    // Honors the env toggle: attached unless the process was started with it set.
    assert_eq!(
        dev.state.usage_journal().is_some(),
        !usage_journal_disabled()
    );
}

#[test]
fn in_flight_first_bind_keeps_the_journal_dirty_until_it_is_observable() {
    let j = journal(Vec::new(), 8);
    let slot = j.slot_for(key(1, 0), UsageStage::Compute).expect("slot");
    j.mark_dirty();
    // A racing recorder has incremented the bind counter (0 -> 1) but not yet stored the
    // first-bind sequence number: the snapshot cannot include it, so it must not be lost.
    slot.binds.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    assert!(j.take_save_bytes().is_none());
    assert!(
        j.is_dirty(),
        "an in-flight first bind re-marks the journal dirty"
    );
    slot.first_seq
        .store(0, std::sync::atomic::Ordering::Release);
    let saved = decode_usage_file(&j.take_save_bytes().expect("now observable")).unwrap();
    assert_eq!(saved.entries.len(), 1);
    assert_eq!(saved.entries[0].bind_count, 1);
    assert!(!j.is_dirty());
}

#[test]
fn mark_dirty_is_unconditional_so_a_racing_checkpoint_cannot_swallow_it() {
    let j = journal(Vec::new(), 8);
    assert!(j.record_bind(key(1, 0), UsageStage::Compute));
    assert!(j.take_save_bytes().is_some());
    assert!(!j.is_dirty());
    // Every bind re-publishes the flag after a checkpoint cleared it.
    assert!(j.record_bind(key(1, 0), UsageStage::Compute));
    assert!(j.is_dirty());
    assert!(j.take_save_bytes().is_some());
}

#[test]
fn concurrent_prewarm_and_first_bind_never_leak_the_unused_gauge() {
    let _guard = telemetry_guard();
    let j = journal(Vec::new(), 8);
    let before = pso_snapshot();
    let rounds = 2000u64;
    for _ in 0..rounds {
        let slot = Arc::new(UsageSlot::new(UsageStage::Compute));
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let prewarm = {
            let (slot, barrier) = (Arc::clone(&slot), Arc::clone(&barrier));
            std::thread::spawn(move || {
                barrier.wait();
                slot.note_prewarm_compiled();
            })
        };
        let bind = {
            let (slot, barrier, j) = (Arc::clone(&slot), Arc::clone(&barrier), Arc::clone(&j));
            std::thread::spawn(move || {
                barrier.wait();
                slot.note_bind(&j);
            })
        };
        prewarm.join().unwrap();
        bind.join().unwrap();
    }
    let after = pso_snapshot();
    assert_eq!(
        after.usage_journal_prewarmed_unused, before.usage_journal_prewarmed_unused,
        "whichever side won each race, the prewarmed-but-unused gauge settles back to its start"
    );
    let hits =
        after.usage_journal_prewarmed_before_bind - before.usage_journal_prewarmed_before_bind;
    assert!(hits <= rounds, "at most one prewarm hit per slot");
}

#[test]
fn rect_list_variant_code_round_trips_and_v2_journals_stay_compatible() {
    assert_eq!(VARIANT_COUNT, 6);
    assert_eq!(topology_code(PrimitiveTopology::RectList), 5);
    assert_eq!(topology_from_code(5), Some(PrimitiveTopology::RectList));
    assert_eq!(topology_from_code(VARIANT_COUNT as u8), None);

    // Existing v2 journals containing only codes 0..=4 must continue to decode cleanly.
    let legacy_entries: Vec<UsageEntry> = (0u8..5)
        .map(|variant| UsageEntry {
            key: key(0x40 + variant, variant),
            stage: UsageStage::Graphics,
            min_first_bind_seq: u32::from(variant),
            bind_count: 1,
            sessions_bound: 1,
            last_seen_session: 1,
        })
        .collect();
    let legacy_bytes = encode_usage_file(1, &legacy_entries);
    let decoded_legacy = decode_usage_file(&legacy_bytes).expect("legacy v2 decode");
    assert_eq!(decoded_legacy.entries.len(), 5);
    for (idx, entry) in decoded_legacy.entries.iter().enumerate() {
        assert_eq!(entry.key.variant, idx as u8);
    }

    // Code 5 (RectList) encodes and decodes cleanly.
    let rect_entry = UsageEntry {
        key: PipelineUsageKey::graphics([0x55; 32], PrimitiveTopology::RectList),
        stage: UsageStage::Graphics,
        min_first_bind_seq: 0,
        bind_count: 2,
        sessions_bound: 1,
        last_seen_session: 2,
    };
    let rect_bytes = encode_usage_file(2, &[rect_entry]);
    let decoded_rect = decode_usage_file(&rect_bytes).expect("rect list v2 decode");
    assert_eq!(decoded_rect.entries, vec![rect_entry]);

    // Code 6 (VARIANT_COUNT) is rejected as BadRecord.
    let bad_entry = UsageEntry {
        key: key(0x66, VARIANT_COUNT as u8),
        stage: UsageStage::Graphics,
        min_first_bind_seq: 0,
        bind_count: 1,
        sessions_bound: 1,
        last_seen_session: 2,
    };
    let bad_bytes = encode_usage_file(2, &[bad_entry]);
    assert_eq!(
        decode_usage_file(&bad_bytes),
        Err(UsageFormatError::BadRecord)
    );
}

#[test]
fn prewarm_skips_rect_list_variant_when_host_lacks_rect_list_feature() {
    let _guard = telemetry_guard();
    let fx = UsageFx::new(b"rectlist-gate", 0);
    let (g, _m, _c) = registries();
    let blocked = blocked_pool(&fx);
    let pool = &blocked.pool;
    assert!(!pool.supports_rect_list());

    let tri_list = topology_code(PrimitiveTopology::TriangleList);
    let rect_list = topology_code(PrimitiveTopology::RectList);
    let history = vec![
        persisted(
            graphics_digest(&fx, 71),
            rect_list,
            UsageStage::Graphics,
            0,
            10,
        ),
        persisted(
            graphics_digest(&fx, 71),
            tri_list,
            UsageStage::Graphics,
            1,
            5,
        ),
    ];
    let j = journal(history, 4096);
    let (tmpl, _) = g.intern_with_usage(fx.graphics(71), Some(&j));
    assert_eq!(prewarm_graphics_from_journal(pool, &tmpl, false), 1);
    assert_eq!(drain_order(pool), vec![format!("gfx:71:{tri_list}")]);
}
