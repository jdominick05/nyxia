//! A dispatch that the PSB bitcast gate refuses leaves its reason in the skip ledger.

use super::*;
use crate::skip_ledger::PipelineIdentity;
use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;

#[test]
fn refused_dispatch_names_its_reason_and_the_written_imported_view() {
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let usage = BufferUsage {
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let buffer = host
        .create_buffer(&BufferDesc::new(4096, usage).in_memory(MemoryClass::Upload))
        .expect("buffer");
    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");
    // Ledger rows are process-wide, so the pipeline needs a hash no other test uses.
    let hash = *b"psb-skip-ledger-test-pipeline-01";

    let mut rec = cl.state.recording.lock().unwrap();
    rec.is_xbox = true;
    rec.skips.compute = Some(Arc::new(PipelineIdentity {
        hash,
        stages: Vec::new(),
    }));
    rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
    rec.compute_pso_mutating_root_param_mask = 1 << 1;
    rec.compute_root.params = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    rec.compute_root
        .set_descriptor(0, 0x1000, 4096, true, true, Some(buffer), None);
    rec.compute_root
        .set_descriptor(1, 0x2000, 4096, true, true, Some(buffer), None);

    let admitted = crate::cmdlist::recording::admit_compute_psb_two_phase(
        &cl,
        rec,
        crate::rt_control::DiagPsbUmaMode::Off,
        8,
        1,
        1,
        crate::cmdlist::recording::SkippedCall::Dispatch {
            groups: [8, 1, 1],
            flags: None,
        },
    );
    assert!(admitted.is_none());

    let rows = crate::skip_ledger::rows_for_test(hash);
    assert_eq!(rows.len(), 1);
    let (reason, recorded, roots) = &rows[0];
    assert_eq!(*reason, "guarded_mutating_psb_unclamped_uma");
    assert_eq!(*recorded, 1);
    assert!(roots[0].contains("binding=uma-unclamped"), "{}", roots[0]);
    assert!(!roots[0].contains("written-by-shader"), "{}", roots[0]);
    assert!(roots[1].contains("binding=uma-unclamped"), "{}", roots[1]);
    assert!(roots[1].contains("written-by-shader"), "{}", roots[1]);
}
