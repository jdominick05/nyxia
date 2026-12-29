use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use gantry_host_api::HostGpu;
use gantry_host_api::pipeline::RootSignatureDesc;

use super::*;
use crate::com::{IID_ID3D12PIPELINE_STATE, S_OK};
use crate::compute_translation::raw_bytecode_digest;
use crate::host_handle::OwnedRootSignature;
use crate::mesh_compute_templates::ComputePsoCanonicalKey;
use crate::mesh_compute_templates::tests::Gate;
use crate::pipeline::tests::RecordingPipelineHost;
use crate::pipeline_usage::{
    PipelineUsageJournal, PipelineUsageKey, UsageEntry, UsageFile, UsageStage,
};
use crate::root_sig::ID3D12RootSignature;
use crate::types::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};

const SPIRV_MAGIC: u32 = 0x0723_0203;
const TIMEOUT: Duration = Duration::from_secs(20);

fn make_compute_spirv_bytes(marker: u32) -> Vec<u8> {
    // 5-word minimal SPIR-V header; `marker` sits in the version slot only to keep raw digests
    // distinct across synthetic templates (RecordingPipelineHost backs creates with MockHost).
    let words: [u32; 5] = [SPIRV_MAGIC, marker, 0, 1, 0];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn create_cs_pso(
    dev: &ComPtr<ID3D12Device>,
    rs: &ComPtr<ID3D12RootSignature>,
    bytes: &[u8],
) -> ComPtr<ID3D12PipelineState> {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs.as_ptr() as *mut c_void,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: bytes.as_ptr() as *const c_void,
            byte_length: bytes.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        dev_create_compute_pipeline_state(
            dev.as_ptr() as *mut c_void,
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    // SAFETY: `dev_create_compute_pipeline_state` returned an owned COM pointer.
    unsafe { ComPtr::from_raw_owned(out as *mut ID3D12PipelineState) }
}

fn make_empty_journal() -> Arc<PipelineUsageJournal> {
    Arc::new(PipelineUsageJournal::from_file(
        UsageFile {
            session: 0,
            entries: Vec::new(),
        },
        4096,
    ))
}

fn make_warm_device_with_journal_entry(
    dyn_host: &Arc<dyn HostGpu>,
    cs_bytes: &[u8],
) -> (
    ComPtr<ID3D12Device>,
    ComPtr<ID3D12RootSignature>,
    Arc<OwnedRootSignature>,
    gantry_host_api::RootSignatureId,
    [u8; 32],
) {
    let dev = create_device(Arc::clone(dyn_host));
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let nyrs = crate::root_sig::NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let rs_digest = crate::pipeline_usage::root_signature_content_digest(&nyrs.encode(), &[]);
    let owned_rs = Arc::new(
        OwnedRootSignature::new(
            Arc::clone(&dev.state.host),
            rs_id,
            Arc::clone(&dev.state.deferred_host_handle_reaper),
        )
        .with_content_digest(rs_digest)
        .with_owner_registry(Arc::downgrade(&dev.state.root_sig_owners)),
    );
    dev.state
        .root_sig_owners
        .lock()
        .unwrap()
        .insert(rs_id, Arc::downgrade(&owned_rs));
    let rs = new_root_signature(Arc::clone(dyn_host), rs_id, Vec::new(), Vec::new());
    let raw_digest = raw_bytecode_digest(cs_bytes);
    let usage_digest = ComputePsoCanonicalKey::new(rs_id, raw_digest, 0).usage_digest(&rs_digest);
    let journal = Arc::new(PipelineUsageJournal::from_file(
        UsageFile {
            session: 1,
            entries: vec![UsageEntry {
                key: PipelineUsageKey::single(usage_digest),
                stage: UsageStage::Compute,
                min_first_bind_seq: 0,
                bind_count: 1,
                sessions_bound: 1,
                last_seen_session: 1,
            }],
        },
        4096,
    ));
    assert!(dev.state.attach_usage_journal_unless(journal, false));
    (dev, rs, owned_rs, rs_id, raw_digest)
}

#[test]
fn cold_compute_prewarm_forced_off_on_empty_journal_does_not_prewarm() {
    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(RecordingPipelineHost::new());
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    dev.state.set_prewarm_cold_compute(false);
    assert_eq!(
        dev.state.prewarm_cold_compute.load(Ordering::Relaxed),
        crate::pipeline_prewarm::COLD_COMPUTE_FORCE_OFF
    );
    let bytes_no_journal = make_compute_spirv_bytes(0x0001_0600);
    let _pso_no_journal = create_cs_pso(&dev, &rs, &bytes_no_journal);
    assert!(dev.state.prewarm.wait_idle(TIMEOUT));
    assert!(
        host.compute_create_markers().is_empty(),
        "forced-off must never prewarm unseen compute templates without a journal"
    );

    assert!(
        dev.state
            .attach_usage_journal_unless(make_empty_journal(), false)
    );
    let bytes_empty_journal = make_compute_spirv_bytes(0x0001_0603);
    let _pso_empty_journal = create_cs_pso(&dev, &rs, &bytes_empty_journal);
    assert!(dev.state.prewarm.wait_idle(TIMEOUT));
    assert!(
        host.compute_create_markers().is_empty(),
        "forced-off must never prewarm unseen compute templates on an empty journal"
    );
}

#[test]
fn cold_compute_prewarm_auto_on_empty_journal_coalesces_with_demand() {
    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(RecordingPipelineHost::new());
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    assert!(
        dev.state
            .attach_usage_journal_unless(make_empty_journal(), false)
    );
    dev.state.set_prewarm_cold_compute_auto();
    assert_eq!(
        dev.state.prewarm_cold_compute.load(Ordering::Relaxed),
        crate::pipeline_prewarm::COLD_COMPUTE_AUTO
    );
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    let gate = Gate::new();
    // Declared after `dev` so a failed assertion unblocks the prewarm worker before
    // `DeviceState::drop` joins it.
    let _release_on_unwind = gate.release_guard();
    let (entered_tx, entered_rx) = mpsc::channel::<u32>();
    let entered_tx = Mutex::new(entered_tx);
    let hook_gate = Arc::clone(&gate);
    *host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
        if marker == 0x0001_0601 {
            let _ = entered_tx.lock().unwrap().send(marker);
            hook_gate.wait();
        }
    }));

    let bytes_on = make_compute_spirv_bytes(0x0001_0601);
    let _pso_on = create_cs_pso(&dev, &rs, &bytes_on);
    if !dev.state.prewarm.enabled() {
        // `NYXIA_PIPELINE_PREWARM_THREADS=0` in the environment: nothing to verify.
        gate.release();
        return;
    }
    entered_rx
        .recv_timeout(TIMEOUT)
        .expect("auto cold prewarm worker entered host create on empty journal");

    let key = ComputePsoCanonicalKey::new(
        rs_id,
        raw_bytecode_digest(&bytes_on),
        pipelines::max_host_spirv_words(),
    );
    let tmpl = dev
        .state
        .compute_pso_registry
        .get(&key)
        .expect("canonical compute template registered");

    let demand = {
        let tmpl = Arc::clone(&tmpl);
        let h = Arc::clone(&dyn_host);
        let reaper = Arc::clone(&dev.state.deferred_host_handle_reaper);
        std::thread::spawn(move || tmpl.get_or_create_owned(&h, &reaper).map(|o| o.id()))
    };
    std::thread::sleep(Duration::from_millis(50));
    gate.release();
    let id = demand.join().unwrap().expect("demand bind");
    assert!(dev.state.prewarm.wait_idle(TIMEOUT));
    assert_eq!(tmpl.materialized_id(), Some(id));
    assert_eq!(
        host.compute_create_markers(),
        vec![0x0001_0601],
        "auto cold prewarm and racing demand bind coalesce to exactly one compile"
    );
}

#[test]
fn cold_compute_prewarm_auto_off_on_warm_journal_and_forced_on_no_duplicate() {
    let _milestone_guard = GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(RecordingPipelineHost::new());
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let bytes_hist = make_compute_spirv_bytes(0x0001_0602);
    let (dev2, rs2, owned_rs2, rs_id2, raw_digest) =
        make_warm_device_with_journal_entry(&dyn_host, &bytes_hist);
    dev2.state.set_prewarm_cold_compute_auto();
    if !dev2.state.prewarm.enabled() {
        // `NYXIA_PIPELINE_PREWARM_THREADS=0` in the environment: nothing to verify.
        drop(owned_rs2);
        return;
    }

    // 1. Auto mode with a warm journal (`loaded_entries() > 0`) must NOT enqueue unseen cold PSOs.
    let bytes_unseen = make_compute_spirv_bytes(0x0001_0604);
    let before_unseen = snapshot_gpu_execution_milestones().pso;
    let _pso_unseen = create_cs_pso(&dev2, &rs2, &bytes_unseen);
    assert!(dev2.state.prewarm.wait_idle(TIMEOUT));
    let after_unseen = snapshot_gpu_execution_milestones()
        .pso
        .saturating_sub(before_unseen);
    assert_eq!(
        after_unseen.prewarm_enqueued, 0,
        "auto mode must stay usage-ranked on a warm journal and skip unseen cold compute PSOs"
    );
    assert!(
        host.compute_create_markers().is_empty(),
        "unseen cold compute PSO must not compile in auto mode on a warm journal"
    );

    // 2. Forced-on with a warm journal still avoids double-enqueueing a journal-matched template.
    dev2.state.set_prewarm_cold_compute(true);
    assert_eq!(
        dev2.state.prewarm_cold_compute.load(Ordering::Relaxed),
        crate::pipeline_prewarm::COLD_COMPUTE_FORCE_ON
    );
    let before = snapshot_gpu_execution_milestones().pso;
    let _pso_hist = create_cs_pso(&dev2, &rs2, &bytes_hist);
    assert!(dev2.state.prewarm.wait_idle(TIMEOUT));
    let after = snapshot_gpu_execution_milestones()
        .pso
        .saturating_sub(before);
    assert!(after.usage_journal_matched_on_create >= 1);
    assert_eq!(
        after.usage_journal_prewarm_enqueued, 1,
        "journal-matched template enqueues once via journal, not duplicated by cold hook"
    );
    assert!(
        after.prewarm_enqueued == 1,
        "expected exactly one prewarm enqueue, got {}",
        after.prewarm_enqueued
    );
    // Bind the journal-prewarmed template once so the process-global live
    // `usage_journal_prewarmed_unused` gauge returns to its baseline for later tests.
    let tmpl_hist = dev2
        .state
        .compute_pso_registry
        .get(&ComputePsoCanonicalKey::new(
            rs_id2,
            raw_digest,
            pipelines::max_host_spirv_words(),
        ))
        .expect("journal-matched canonical compute template registered");
    let _ = tmpl_hist
        .get_or_create_owned(&dyn_host, &dev2.state.deferred_host_handle_reaper)
        .expect("bind journal-prewarmed compute template");
    drop(owned_rs2);
}
