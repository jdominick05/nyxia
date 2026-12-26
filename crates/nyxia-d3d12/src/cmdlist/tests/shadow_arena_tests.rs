use super::*;
use crate::cmdlist::draws::cmd_dispatch_inner;
use crate::cmdlist::recording::{
    DiagComputePsbDecision, diag_compute_psb_shadow_decision, diag_xbox_psb_bitcast_skip_reason,
    xbox_psb_bitcast_skip_reason,
};
use crate::cmdlist::roots::{
    cmd_set_compute_root_shader_resource_view, cmd_set_compute_root_unordered_access_view,
};
use crate::cmdlist::shadow_arena::{
    MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES, MAX_RECORDED_MUTATING_SHADOW_SUBRANGES,
    ShadowArenaOwner, ShadowResolveError, verify_synthetic_canary_span,
};
use crate::cmdlist::va_table::{
    GpuVaTableOwner, VA_ENTRY_FLAG_CHUNK_SPLIT, VaLookupResult,
    build_va_table_snapshot_with_overrides,
};
use crate::exports::{
    D3D12RuntimeContext, GuestLogicalExtent, GuestLogicalExtentQueryCallback,
    GuestLogicalExtentSource,
};
use crate::host_handle::{OwnedComputePipeline, OwnedRootSignature};
use crate::resource::{DeferredBufferReaper, DeviceTimeline};
use crate::rt_control::{DiagPsbUmaMode, RtControlState};
use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;

fn make_slab_buf(host: &dyn HostGpu, size: u64) -> BufferId {
    host.create_buffer(
        &BufferDesc::new(
            size,
            BufferUsage {
                shader_read: true,
                unordered_access: true,
                constant: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )
    .expect("slab buffer")
}

fn make_dummy_compute_pipeline(
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
    params: &[gantry_host_api::pipeline::RootParameter<'_>],
) -> (Arc<OwnedRootSignature>, Arc<OwnedComputePipeline>) {
    let rs_desc = gantry_host_api::pipeline::RootSignatureDesc::new(params);
    let rs_id = host.create_root_signature(&rs_desc).expect("root sig");
    let rs = Arc::new(OwnedRootSignature::new(
        Arc::clone(host),
        rs_id,
        Arc::clone(reaper),
    ));
    // Minimal valid empty compute shader SPIR-V accepted by MockHost.
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let pso_desc = gantry_host_api::pipeline::ComputePipelineDesc::new(
        rs_id,
        gantry_host_api::pipeline::ShaderDesc::new(
            gantry_host_api::pipeline::ShaderStage::Compute,
            gantry_host_api::pipeline::ShaderCode::Spirv(&spirv),
            "main",
        ),
    );
    let pso_id = host
        .create_compute_pipeline(&pso_desc)
        .expect("compute pso");
    (
        rs,
        Arc::new(OwnedComputePipeline::new(
            Arc::clone(host),
            pso_id,
            Arc::clone(reaper),
        )),
    )
}

fn setup_shadow_harness(
    max_buffer_bytes: u64,
) -> (
    Arc<ReplayTestHost>,
    Arc<BufferAddressRegistry>,
    Arc<DeferredBufferReaper>,
    Arc<ShadowArenaOwner>,
    Arc<GpuVaTableOwner>,
    Arc<RtControlState>,
    ComPtr<ID3D12GraphicsCommandList>,
) {
    let test_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(max_buffer_bytes));
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(
        crate::rt_control::RtControlConfig::default(),
    ));
    let shadow_arena = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::new(UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            None,
            None,
            true,
        ))),
        None,
        handle_reaper,
        Some(timeline),
        Some(Arc::clone(&va_table)),
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&shadow_arena));
    (
        test_host,
        buffer_addrs,
        buf_reaper,
        shadow_arena,
        va_table,
        rt_control,
        cl,
    )
}

#[test]
fn shadow_arena_default_off_allocates_zero_and_matches_923() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x6000_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }],
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }];
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 0;
        rec.compute_pso_mutating_unknown_root = false;
    }

    assert_eq!(rt_control.diag_psb_uma_mode(), DiagPsbUmaMode::Off);
    let before = crate::trace::snapshot_gpu_execution_milestones();
    let copies_before = test_host.captured_buffer_copies.lock().unwrap().len();
    let bufs_before = test_host.created_buffers.load(Ordering::Relaxed);

    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }

    {
        let mut rec = cl.state.recording.lock().unwrap();
        let prod = xbox_psb_bitcast_skip_reason(true, false, true, &rec.compute_root);
        let (diag, admitted) = diag_xbox_psb_bitcast_skip_reason(
            DiagPsbUmaMode::Off,
            true,
            false,
            true,
            1u64 << 0,
            false,
            &rec.compute_root,
        );
        assert_eq!(prod, Some("guarded_mutating_psb_unclamped_uma"));
        assert_eq!(diag, prod);
        assert!(!admitted);
        assert!(!rec.diag_psb_uma_admitted_in_list);
        assert_eq!(
            rec.eval_compute_psb_bitcast_skip_reason(DiagPsbUmaMode::Off),
            prod
        );
    }

    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(!shadow_arena.has_any());
    assert_eq!(shadow_arena.generation(), 0);
    assert_eq!(
        test_host.created_buffers.load(Ordering::Relaxed),
        bufs_before
    );
    assert_eq!(
        test_host.captured_buffer_copies.lock().unwrap().len(),
        copies_before
    );
    assert_eq!(delta.diag_shadow_admitted, 0);
    assert_eq!(delta.diag_shadow_slabs_created, 0);
    assert_eq!(delta.diag_shadow_bytes_allocated, 0);
    assert_eq!(delta.diag_shadow_refreshes, 0);
    assert_eq!(delta.diag_shadow_overshoot_writes, 0);
    assert_eq!(delta.diag_psb_uma_admitted, 0);
    assert!(delta.unbounded_psb_bitcast_dispatches_skipped >= 1);
}

#[test]
fn shadow_arena_two_phase_admission_one_way_fill_and_subrange_cap() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x6100_0000u64;
    let slab_size = 128 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    // Write a recognizable sentinel pattern into the guest slab to verify one-way isolation.
    {
        let mut mapped = host.map_buffer(slab_buf, 0, 256).expect("map slab");
        let pattern = [0x5Au8; 256];
        mapped.write(0, &pattern).expect("write pattern");
        host.unmap_buffer(mapped);
    }
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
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
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 1;
        rec.compute_pso_mutating_unknown_root = false;
    }

    let before = crate::trace::snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, slab_va + 1024);
        cmd_dispatch_inner(cl.as_void_ptr(), 2, 1, 1, None);
    }

    let entry = shadow_arena.get(slab_buf).expect("shadow created");
    assert_eq!(entry.chunks.len(), 1);
    let chunk = entry.chunks[0];
    assert_eq!(
        host.buffer_desc(chunk.buffer_id)
            .expect("chunk desc")
            .memory,
        MemoryClass::Device
    );
    assert_ne!(chunk.shadow_bda, slab_bda);
    assert_eq!(entry.total_bytes, slab_size);

    // One-way initial fill: slab -> shadow ONLY (never shadow -> slab!).
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src.buffer, slab_buf);
        assert_eq!(copies[0].dst_buffer, chunk.buffer_id);
        assert_eq!(copies[0].src.size, slab_size);
    }

    // Both SRV (param 0) and UAV (param 1) were redirected to the shadow BDA.
    {
        let roots = test_host.root_descriptor_calls.lock().unwrap();
        let r0 = roots.iter().find(|r| r.parameter == 0).expect("srv root");
        let r1 = roots.iter().find(|r| r.parameter == 1).expect("uav root");
        assert_eq!(r0.address, chunk.shadow_bda + 256);
        assert_eq!(r1.address, chunk.shadow_bda + 1024);
    }

    // Second dispatch targeting the same slab reuses retained shadow with ZERO extra copy_buffer.
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_buffer_copies.lock().unwrap().len(), 1);

    // Guest slab source bytes remain completely untouched.
    {
        let mut mapped = host.map_buffer(slab_buf, 0, 256).expect("map slab");
        let mut out = [0u8; 256];
        mapped.read(0, &mut out).expect("read slab");
        host.unmap_buffer(mapped);
        assert_eq!(out, [0x5Au8; 256]);
    }

    // Bounded mutating subrange telemetry starts at exact bound offset and caps len at 64 KiB.
    let subranges = shadow_arena.recorded_mutating_subranges();
    assert_eq!(subranges.len(), 1);
    assert_eq!(subranges[0].slab_id, slab_buf);
    assert_eq!(subranges[0].chunk_buffer_id, chunk.buffer_id);
    assert_eq!(subranges[0].slab_offset, 1024);
    assert_eq!(subranges[0].chunk_offset, 1024);
    assert_eq!(
        subranges[0].len,
        MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES
    );

    // Verify hard cap of 16 distinct recorded mutating subranges.
    for i in 1..25u64 {
        shadow_arena.record_mutating_subrange(slab_buf, slab_bda + i * 256, 512);
    }
    assert_eq!(
        shadow_arena.recorded_mutating_subranges().len(),
        MAX_RECORDED_MUTATING_SHADOW_SUBRANGES
    );

    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.diag_shadow_slabs_created, 1);
    assert_eq!(delta.diag_shadow_bytes_allocated, slab_size);
    assert_eq!(delta.diag_shadow_admitted, 2);
    assert_eq!(delta.diag_psb_uma_admitted, 2);
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .diag_psb_uma_admitted_in_list
    );
}

#[test]
fn shadow_arena_all_readers_root_va_table_and_replay_redirection() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x6200_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");

    // Initial VA table before shadow creation points at the original slab BDA.
    let va_before = va_table.sync_snapshot().expect("va before");
    let snap_before = va_table.latest_snapshot().expect("snap before");
    assert_eq!(va_before.shadow_generation, 0);
    match snap_before.lookup_guest_va(slab_va + 512, 16) {
        VaLookupResult::Hit { host_bda, .. } => assert_eq!(host_bda, slab_bda + 512),
        other => panic!("expected hit before shadow, got {other:?}"),
    }

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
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
        // Non-mutating traversal reader dispatch runs FIRST while staging slab SRV.
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_unknown_root = false;
    }
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, slab_va + 512);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    // Before shadow exists, reader saw original slab BDA.
    assert_eq!(
        test_host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        slab_bda + 512
    );

    // Mutating dispatch creates the shadow for `slab_buf` while param 0 is STILL bound (dirty=false
    // before param 1!).
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 1;
        rec.compute_pso_mutating_unknown_root = false;
    }
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, slab_va + 1024);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let shadow_bda = shadow_arena.get(slab_buf).expect("shadow").chunks[0].shadow_bda;

    // A later non-mutating traversal reader on the SAME command list (even with dirty==false
    // after eviction/recreate or fresh bind) sees the shadow BDA.
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_root.dirty = false;
        rec.last_shadow_generation = 0; // force stale generation detection
    }
    test_host.root_descriptor_calls.lock().unwrap().clear();
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    {
        let roots = test_host.root_descriptor_calls.lock().unwrap();
        assert_eq!(roots.len(), 2);
        let r0 = roots.iter().find(|r| r.parameter == 0).unwrap();
        let r1 = roots.iter().find(|r| r.parameter == 1).unwrap();
        assert_eq!(r0.address, shadow_bda + 512);
        assert_eq!(r1.address, shadow_bda + 1024);
    }

    // VA table rebuilds automatically on shadow creation and redirects guest VA to shadow BDA.
    let va_after = va_table.sync_snapshot().expect("va after");
    let snap_after = va_table.latest_snapshot().expect("snap after");
    assert_eq!(va_after.shadow_generation, shadow_arena.generation());
    assert!(va_after.header.version > va_before.header.version);
    match snap_after.lookup_guest_va(slab_va + 512, 16) {
        VaLookupResult::Hit { host_bda, .. } => assert_eq!(host_bda, shadow_bda + 512),
        other => panic!("expected shadow hit, got {other:?}"),
    }

    // Replay redirection converts compute `ReplayOp::SetRootDescriptor` referencing orig slab BDA.
    test_host.root_descriptor_calls.lock().unwrap().clear();
    let replay_cl = host.create_command_list(CommandListKind::Compute).unwrap();
    let ops = vec![ReplayOp::SetRootDescriptor(RootDescriptor {
        parameter: 0,
        address: slab_bda + 512,
        size: 1024,
    })];
    replay_ops_with_boundary_and_va(
        &*host,
        replay_cl,
        CommandListKind::Compute,
        &ops,
        &mut None,
        None,
        None,
        Some(shadow_arena.as_ref()),
        true,
    )
    .expect("replay ok");
    host.destroy_command_list(replay_cl);
    let replayed = test_host.root_descriptor_calls.lock().unwrap();
    assert_eq!(replayed.len(), 1);
    assert_eq!(replayed[0].address, shadow_bda + 512);

    // Evicting the shadow bumps both shadow and VA-table generations and restores original BDA.
    assert!(shadow_arena.evict_shadow(slab_buf));
    let va_evicted = va_table.sync_snapshot().expect("va evicted");
    let snap_evicted = va_table.latest_snapshot().expect("snap evicted");
    assert_eq!(va_evicted.shadow_generation, shadow_arena.generation());
    assert!(va_evicted.header.version > va_after.header.version);
    match snap_evicted.lookup_guest_va(slab_va + 512, 16) {
        VaLookupResult::Hit { host_bda, .. } => assert_eq!(host_bda, slab_bda + 512),
        other => panic!("expected original hit after evict, got {other:?}"),
    }
}

#[test]
fn shadow_arena_chunked_slab_rejects_cross_chunk_rooted_descriptor() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let chunk_cap = 32 * 1024u64;
    let slab_size = 80 * 1024u64; // 3 chunks: 32K, 32K, 16K
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(chunk_cap);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x6300_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");

    // Placed buffer strictly inside chunk 1 (offset 32K..40K) must succeed!
    let placed_ok_va = slab_va + 32 * 1024;
    let _tok = buffer_addrs.insert_placed_extent(placed_ok_va, 8192);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }],
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }];
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 0;
        rec.compute_pso_mutating_unknown_root = false;
    }

    // First bind crosses chunk 0 -> chunk 1 boundary (unclamped slab remainder = 80K - 1024 > 31K).
    let before = crate::trace::snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 1024);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    let entry = shadow_arena.get(slab_buf).expect("chunked shadow created");
    assert_eq!(entry.chunks.len(), 3);
    assert_eq!(entry.chunks[0].size, 32 * 1024);
    assert_eq!(entry.chunks[1].size, 32 * 1024);
    assert_eq!(entry.chunks[2].size, 16 * 1024);
    assert_eq!(
        entry.resolve_host_addr(slab_bda + 1024, slab_size - 1024),
        Err(ShadowResolveError::CrossesChunkBoundary)
    );
    assert_eq!(delta.diag_shadow_admitted, 0);
    assert!(delta.diag_psb_uma_rejected_unknown >= 1);
    assert!(delta.unbounded_psb_bitcast_dispatches_skipped >= 1);
    assert!(test_host.captured_dispatches.lock().unwrap().is_empty());

    // VA table snapshot carries all 3 chunks marked with `VA_ENTRY_FLAG_CHUNK_SPLIT`.
    let overrides = shadow_arena.snapshot_va_overrides();
    let snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        1,
        chunk_cap,
        Some(&overrides),
    );
    assert!(snap.entries.len() >= 3);
    for (idx, chunk) in entry.chunks.iter().enumerate() {
        let probe_va = slab_va + chunk.offset + 64;
        match snap.lookup_guest_va(probe_va, 64) {
            VaLookupResult::Hit {
                host_bda, flags, ..
            } => {
                assert_eq!(host_bda, chunk.shadow_bda + 64, "chunk {idx}");
                assert_ne!(flags & VA_ENTRY_FLAG_CHUNK_SPLIT, 0, "chunk {idx}");
            }
            other => panic!("expected chunk {idx} hit, got {other:?}"),
        }
    }

    // Binding the placed subrange wholly inside chunk 1 succeeds on the non-mutating/clamped path.
    let before_ok = crate::trace::snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, placed_ok_va);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let delta_ok = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before_ok);
    assert_eq!(delta_ok.diag_shadow_admitted, 0);
    assert_eq!(
        test_host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        entry.chunks[1].shadow_bda
    );
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
}

#[test]
fn shadow_arena_fail_closed_invariants_and_refresh() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, buf_reaper, shadow_arena, _va, _rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_va = 0x6400_0000u64;
    let xmem_va = 0x6500_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(xmem_va, slab_size, slab_buf);

    let logical_query: GuestLogicalExtentQueryCallback = Arc::new(move |addr| {
        if addr as u64 == xmem_va + 256 {
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 1024,
            })
        } else {
            None
        }
    });
    let _rt_guard =
        D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(crate::FrameSink::new()), None)
            .with_guest_logical_extent_query(logical_query)
            .enter();
    cl.state
        .rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    {
        let mut rec = cl.state.recording.lock().unwrap();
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
    }
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, slab_va + 128);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, slab_va + 256);
    }

    let rec = cl.state.recording.lock().unwrap();
    // 1. `uses_unguarded` stays strictly fail-closed.
    assert!(matches!(
        diag_compute_psb_shadow_decision(
            true,
            true,
            true,
            1u64 << 1,
            false,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ),
        DiagComputePsbDecision::Skip("unbounded_psb_bitcast")
    ));
    // 2. `mutating_unknown_root` stays strictly fail-closed.
    assert!(matches!(
        diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            1u64 << 1,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ),
        DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
    ));
    // 3. Unbound / table-bound mutating param stays strictly fail-closed.
    assert!(matches!(
        diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            1u64 << 5,
            false,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ),
        DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
    ));
    // 4. Graphics draws/dispatches stay strictly fail-closed in `ShadowArena` mode.
    assert_eq!(
        diag_xbox_psb_bitcast_skip_reason(
            DiagPsbUmaMode::ShadowArena,
            true,
            false,
            true,
            1u64 << 1,
            false,
            &rec.compute_root,
        ),
        (Some("guarded_mutating_psb_unclamped_uma"), false)
    );
    drop(rec);

    // 5. Trustworthy `xmem_alloc` param keeps `verified_extent` path without creating a shadow.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, xmem_va + 256);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 1,
                false,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit { via_diag: true }
        ));
    }
    assert!(!shadow_arena.has_any());

    // 6. Generation/metadata change triggers shadow refresh and retires old chunk via reaper.
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    let before_refresh = crate::trace::snapshot_gpu_execution_milestones();
    let first = shadow_arena.ensure_shadow_on_cmd(cmd, slab_buf).unwrap();
    assert!(first.created_new);
    assert!(!first.refreshed);
    let gen_after_first = shadow_arena.generation();

    // Re-register the same BufferId with a bumped sequence number.
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let pending_before = buf_reaper.pending_count();
    let second = shadow_arena.ensure_shadow_on_cmd(cmd, slab_buf).unwrap();
    assert!(second.created_new);
    assert!(second.refreshed);
    assert!(shadow_arena.generation() > gen_after_first);
    assert!(buf_reaper.pending_count() > pending_before);
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);

    let delta_refresh =
        crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before_refresh);
    assert_eq!(delta_refresh.diag_shadow_slabs_created, 2);
    assert_eq!(delta_refresh.diag_shadow_refreshes, 1);
    assert_eq!(delta_refresh.diag_shadow_bytes_allocated, slab_size * 2);
}

#[test]
fn shadow_arena_synthetic_canary_detects_overshoot_only_outside_intended_span() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = crate::trace::snapshot_gpu_execution_milestones();

    let pre = vec![0xCCu8; 64];
    let mut in_span = pre.clone();
    in_span[16..32].fill(0x11);
    let clean = verify_synthetic_canary_span(&pre, &in_span, 16, 32);
    assert_eq!(clean.overshoot_bytes, 0);
    assert_eq!(clean.first_overshoot_offset, None);

    let after_clean = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(after_clean.diag_shadow_overshoot_writes, 0);

    let mut bad = in_span.clone();
    bad[15] = 0xEE;
    bad[40] = 0xFF;
    let tripped = verify_synthetic_canary_span(&pre, &bad, 16, 32);
    assert_eq!(tripped.overshoot_bytes, 2);
    assert_eq!(tripped.first_overshoot_offset, Some(15));

    let after_bad = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(after_bad.diag_shadow_overshoot_writes, 1);
}
