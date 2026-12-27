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
    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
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
    assert_eq!(subranges[0].allocation_len, slab_size - 1024);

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
        false,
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
        false,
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
            false,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ),
        DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
    ));
    // 3. Out-of-range / non-descriptor unbound mutating param stays strictly fail-closed.
    assert!(matches!(
        diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            1u64 << 5,
            false,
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
                false,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit {
                via_diag: true,
                use_shadow_safe_va_table: false,
                ..
            }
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
    assert_eq!(delta_refresh.diag_shadow_refreshes, 2);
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

#[test]
fn shadow_arena_slot_73_create_command_list_x_attaches_and_admits() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let dev = crate::device::create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        crate::device::DeviceOrigin::Xbox,
    );
    dev.state
        .rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let desc_words: [u32; 4] = [D3D12_COMMAND_LIST_TYPE_DIRECT, 0, 0, 0];
    let dummy_alloc: usize = 0x1000;
    let mut cl_raw: *mut c_void = std::ptr::null_mut();
    type Slot73Fn = unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const crate::com::GUID,
        *mut *mut c_void,
    ) -> crate::com::HRESULT;
    let create_hr = unsafe {
        let slot73_ptr = *(dev.vtbl as *const usize).add(73);
        let slot73: Slot73Fn = std::mem::transmute(slot73_ptr);
        slot73(
            dev.as_void_ptr(),
            desc_words.as_ptr().cast::<c_void>(),
            dummy_alloc as *const c_void,
            std::ptr::null_mut(),
            &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
            &mut cl_raw,
        )
    };
    assert_eq!(create_hr, crate::com::S_OK);
    assert!(!cl_raw.is_null());
    let cl_ptr = unsafe { ID3D12GraphicsCommandList::from_raw(cl_raw) }.expect("slot-73 cmdlist");
    let attached = cl_ptr
        .state
        .shadow_arena()
        .expect("slot-73 list must attach device shadow_arena");
    assert!(Arc::ptr_eq(attached, &dev.state.shadow_arena));

    let slab_va = 0x6600_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_va, slab_size, slab_buf);
    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &dev.state.deferred_host_handle_reaper,
        &[gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }],
    );
    {
        let mut rec = cl_ptr.state.recording.lock().unwrap();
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

    let before = crate::trace::snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl_raw, 0, slab_va + 256);
        cmd_dispatch_inner(cl_raw, 1, 1, 1, None);
    }
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(dev.state.shadow_arena.get(slab_buf).is_some());
    assert_eq!(delta.diag_shadow_admitted, 1);
    assert_eq!(delta.diag_shadow_refreshes, 1);
    assert_eq!(delta.diag_shadow_slabs_created, 1);
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    unsafe {
        ((*cl_ptr.vtbl).unknown.release)(cl_raw);
    }
}

#[test]
fn shadow_arena_replay_resolves_original_descriptor_across_refresh_evict_and_first_submit_fill() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x6700_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");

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

    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let first_entry = shadow_arena.get(slab_buf).expect("first shadow");
    let first_shadow_bda = first_entry.chunks[0].shadow_bda;
    assert_eq!(
        unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) },
        crate::com::S_OK
    );

    // Recorded replay op MUST retain the ORIGINAL pre-redirect slab BDA, not the baked-in shadow BDA.
    {
        let rec = cl.state.recording.lock().unwrap();
        let mut saw_fill = false;
        let mut saw_orig_root = false;
        for seg in &rec.segments {
            for op in &seg.replay_ops {
                if let ReplayOp::EnsureShadowInitialFill { slab_id, entry_id } = op {
                    assert_eq!(*slab_id, slab_buf);
                    assert_eq!(*entry_id, first_entry.entry_id);
                    saw_fill = true;
                }
                if let ReplayOp::SetRootDescriptor(desc) = op {
                    assert_eq!(desc.address, slab_bda + 256);
                    assert_ne!(desc.address, first_shadow_bda + 256);
                    saw_orig_root = true;
                }
            }
        }
        assert!(saw_fill, "expected EnsureShadowInitialFill replay op");
        assert!(
            saw_orig_root,
            "expected original slab BDA in SetRootDescriptor replay op"
        );
    }

    // First submit forced through replay materialization (`!submitted_since_reset`) emits the
    // creation fill ONCE onto the materialized command list and binds the live shadow BDA.
    test_host.captured_buffer_copies.lock().unwrap().clear();
    test_host.root_descriptor_calls.lock().unwrap().clear();
    let mat1 = cl
        .state
        .materialize_replay_segments()
        .expect("first materialize");
    for id in mat1 {
        host.destroy_command_list(id);
    }
    assert_eq!(test_host.captured_buffer_copies.lock().unwrap().len(), 1);
    assert_eq!(
        test_host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        first_shadow_bda + 256
    );

    // Second replay materialization (simulating resubmission) MUST NOT re-execute the fill copy.
    cl.state.mark_submitted();
    test_host.captured_buffer_copies.lock().unwrap().clear();
    test_host.root_descriptor_calls.lock().unwrap().clear();
    let mat2 = cl
        .state
        .materialize_replay_segments()
        .expect("second materialize");
    for id in mat2 {
        host.destroy_command_list(id);
    }
    assert_eq!(test_host.captured_buffer_copies.lock().unwrap().len(), 0);
    assert_eq!(
        test_host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        first_shadow_bda + 256
    );

    // After shadow refresh, replay resolves to the NEW shadow chunk BDA (never the retired chunk).
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let refresh_cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(refresh_cmd).unwrap();
    let second_entry = shadow_arena
        .ensure_shadow_on_cmd(refresh_cmd, slab_buf)
        .expect("refresh")
        .entry;
    host.end_command_list(refresh_cmd).unwrap();
    host.destroy_command_list(refresh_cmd);
    let second_shadow_bda = second_entry.chunks[0].shadow_bda;
    assert_ne!(second_shadow_bda, first_shadow_bda);

    test_host.root_descriptor_calls.lock().unwrap().clear();
    let mat3 = cl
        .state
        .materialize_replay_segments()
        .expect("post-refresh materialize");
    for id in mat3 {
        host.destroy_command_list(id);
    }
    assert_eq!(
        test_host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        second_shadow_bda + 256
    );

    // After shadow eviction, replay cleanly falls back to the original slab BDA (never retired BDA).
    assert!(shadow_arena.evict_shadow(slab_buf));
    test_host.root_descriptor_calls.lock().unwrap().clear();
    let mat4 = cl
        .state
        .materialize_replay_segments()
        .expect("post-evict materialize");
    for id in mat4 {
        host.destroy_command_list(id);
    }
    assert_eq!(
        test_host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        slab_bda + 256
    );
}

#[test]
fn shadow_arena_va_table_overrides_all_aliases_of_shadowed_buffer_id() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, _cl) =
        setup_shadow_harness(1024 * 1024);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let alias_a = 0x6800_0000u64; // lower seq
    let alias_b = 0x6900_0000u64; // higher seq (different base, same BufferId)
    let alias_c = 0x6A00_0000u64; // sub-range alias (smaller size, same BufferId)
    buffer_addrs.insert_uma_slab(alias_a, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(alias_b, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(alias_c, 16384, slab_buf);

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    let entry = shadow_arena
        .ensure_shadow_on_cmd(cmd, slab_buf)
        .expect("shadow")
        .entry;
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
    let shadow_bda = entry.chunks[0].shadow_bda;

    va_table.sync_snapshot().expect("va sync");
    let snap = va_table.latest_snapshot().expect("va snap");
    for (va, off, label) in [
        (alias_a + 512, 512u64, "alias_a (older seq)"),
        (alias_b + 1024, 1024u64, "alias_b (newer seq)"),
        (alias_c + 256, 256u64, "alias_c (sub-range alias)"),
    ] {
        match snap.lookup_guest_va(va, 16) {
            VaLookupResult::Hit { host_bda, .. } => {
                assert_eq!(host_bda, shadow_bda + off, "{label}");
            }
            other => panic!("expected shadow hit for {label}, got {other:?}"),
        }
    }
}

#[test]
fn shadow_arena_cross_submission_coherence_preserves_gpu_writes() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl1) =
        setup_shadow_harness(1024 * 1024);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x6B00_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let initial_guest_bytes = vec![0x33u8; slab_size as usize];
    let gpu_bvh_sentinel: [u8; 16] = [
        0xDE, 0xAD, 0xBE, 0xEF, 0x10, 0x20, 0x30, 0x40, 0x55, 0x66, 0x77, 0x88, 0xCA, 0xFE, 0xBA,
        0xBE,
    ];
    {
        let mut mapped = host.map_buffer(slab_buf, 0, slab_size).expect("map slab");
        mapped.write(0, &initial_guest_bytes).expect("init slab");
        host.unmap_buffer(mapped);
    }
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");

    // Simulated device-side backing storage keyed by BufferId so we can deterministically verify
    // copy ordering, one-way isolation, and cross-submission GPU write persistence.
    let mut sim_mem: HashMap<BufferId, Vec<u8>> = HashMap::new();
    sim_mem.insert(slab_buf, initial_guest_bytes.clone());

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl1.state.deferred_host_handle_reaper,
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
    let before = crate::trace::snapshot_gpu_execution_milestones();

    // Submission 1: mutating compute builder creates shadow, fills it once, and writes sentinel
    // BVH node bytes into the shadow buffer.
    {
        let mut rec = cl1.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(Arc::clone(&pso));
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
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl1.as_void_ptr(), 0, slab_va + 512);
        cmd_set_compute_root_unordered_access_view(cl1.as_void_ptr(), 1, slab_va + 1024);
        cmd_dispatch_inner(cl1.as_void_ptr(), 1, 1, 1, None);
    }
    let entry = shadow_arena.get(slab_buf).expect("shadow created");
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;
    sim_mem.insert(shadow_buf, vec![0u8; slab_size as usize]);
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        let c = &copies[0];
        let src_bytes = sim_mem.get(&c.src.buffer).unwrap()
            [c.src.offset as usize..(c.src.offset + c.src.size) as usize]
            .to_vec();
        sim_mem.get_mut(&c.dst_buffer).unwrap()
            [c.dst_offset as usize..c.dst_offset as usize + src_bytes.len()]
            .copy_from_slice(&src_bytes);
    }
    // Simulate Submission 1 GPU dispatch writing sentinel BVH node bytes into shadow at offset 1024.
    sim_mem.get_mut(&shadow_buf).unwrap()[1024..1040].copy_from_slice(&gpu_bvh_sentinel);
    assert_eq!(
        unsafe { ((*cl1.vtbl).close)(cl1.as_void_ptr()) },
        crate::com::S_OK
    );
    cl1.state.mark_submitted();

    // Submission 2: a fresh command list with a second mutating dispatch + non-mutating reader
    // referencing the same shadowed slab.
    let cl2 = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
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
        Arc::clone(&cl1.state.deferred_host_handle_reaper),
        cl1.state.recording.lock().unwrap().device_timeline.clone(),
        Some(Arc::clone(&va_table)),
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl2");
    cl2.state.set_shadow_arena(Arc::clone(&shadow_arena));
    {
        let mut rec = cl2.state.recording.lock().unwrap();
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
    test_host.root_descriptor_calls.lock().unwrap().clear();
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl2.as_void_ptr(), 0, slab_va + 1024);
        cmd_set_compute_root_unordered_access_view(cl2.as_void_ptr(), 1, slab_va + 2048);
        cmd_dispatch_inner(cl2.as_void_ptr(), 1, 1, 1, None);
    }

    // Creation `copy_buffer` fill ran EXACTLY ONCE across both submissions (no overwrite!).
    assert_eq!(test_host.captured_buffer_copies.lock().unwrap().len(), 1);
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.diag_shadow_slabs_created, 1);
    assert_eq!(delta.diag_shadow_refreshes, 1);
    assert_eq!(delta.diag_shadow_admitted, 2);

    // Submission 2's root-descriptor reader AND VA-table reader both resolve to the shadow buffer
    // containing Submission 1's GPU-written sentinel bytes.
    let roots = test_host.root_descriptor_calls.lock().unwrap();
    let srv_root = roots.iter().find(|r| r.parameter == 0).expect("sub2 srv");
    assert_eq!(srv_root.address, shadow_bda + 1024);
    assert_ne!(srv_root.address, slab_bda + 1024);
    let shadow_off = (srv_root.address - shadow_bda) as usize;
    assert_eq!(
        &sim_mem.get(&shadow_buf).unwrap()[shadow_off..shadow_off + 16],
        &gpu_bvh_sentinel
    );

    va_table.sync_snapshot().expect("va sync");
    let snap = va_table.latest_snapshot().expect("va snap");
    match snap.lookup_guest_va(slab_va + 1024, 16) {
        VaLookupResult::Hit { host_bda, .. } => {
            assert_eq!(host_bda, shadow_bda + 1024);
            let va_off = (host_bda - shadow_bda) as usize;
            assert_eq!(
                &sim_mem.get(&shadow_buf).unwrap()[va_off..va_off + 16],
                &gpu_bvh_sentinel
            );
        }
        other => panic!("expected shadow VA hit, got {other:?}"),
    }

    // Original host guest slab remains 100% untouched.
    let mut mapped = host.map_buffer(slab_buf, 0, slab_size).expect("map slab");
    let mut guest_after = vec![0u8; slab_size as usize];
    mapped.read(0, &mut guest_after).expect("read slab");
    host.unmap_buffer(mapped);
    assert_eq!(guest_after, initial_guest_bytes);
}

#[test]
fn shadow_arena_unbound_optional_mutating_root_desc_and_segment_split() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_va = 0x7000_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 1,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 1,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 1,
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask =
            (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << 3);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    }

    // Bind only param 0 (leave optional mutating UAV 1, CBV 2, SRV 3 unbound).
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
    }
    // Off and VerifiedExtent remain strictly fail-closed for unbound mutating root descriptors.
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            diag_xbox_psb_bitcast_skip_reason(
                DiagPsbUmaMode::Off,
                true,
                false,
                true,
                (1u64 << 0) | (1u64 << 1),
                false,
                false,
                &rec.compute_root,
            ),
            (Some("guarded_mutating_psb_unclamped_uma"), false)
        );
        assert_eq!(
            diag_xbox_psb_bitcast_skip_reason(
                DiagPsbUmaMode::VerifiedExtent,
                true,
                false,
                true,
                (1u64 << 0) | (1u64 << 1),
                false,
                false,
                &rec.compute_root,
            ),
            (Some("guarded_mutating_psb_unclamped_uma"), false)
        );
        // Non-descriptor unbound mutating param (param 4 = Constants) stays fail-closed.
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 4,
                false,
                false,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
        ));
        // Unbound Cbv/Srv/Uav mutating params are collected into zero_unbound_params.
        match diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            (1u64 << 1) | (1u64 << 2) | (1u64 << 3),
            false,
            false,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                via_diag,
                zero_unbound_params,
                use_shadow_safe_va_table,
            } => {
                assert!(via_diag);
                assert!(!use_shadow_safe_va_table);
                assert_eq!(zero_unbound_params, vec![1, 2, 3]);
            }
            other => panic!(
                "expected Admit with zero_unbound_params=[1,2,3], got {}",
                match other {
                    DiagComputePsbDecision::Admit { .. } => "Admit",
                    DiagComputePsbDecision::AdmitShadow { .. } => "AdmitShadow",
                    DiagComputePsbDecision::NeedsShadows(_) => "NeedsShadows",
                    DiagComputePsbDecision::Skip(r) => r,
                }
            ),
        }
    }

    // Dispatch 1: params 1, 2, 3 were never written on this segment -> single compute segment!
    let base_segs = cl.state.recording.lock().unwrap().segments.len();
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    let segs_after_d1 = cl.state.recording.lock().unwrap().segments.len();
    assert!(segs_after_d1 <= base_segs + 1);
    assert!(cl.state.last_recorded_error_reason().is_none());

    // Dispatch 2: bind param 1 explicitly so the active segment's push-constant shadow holds it.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, slab_va + 512);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 2);
    assert_eq!(
        cl.state.recording.lock().unwrap().segments.len(),
        segs_after_d1
    );

    // Dispatch 3: simulate root-signature reset leaving param 1 unbound again. Because param 1
    // was written on the active compute segment, ShadowArena splits onto a fresh compute segment
    // whose host RootState::shadow is all-zero [0, 0, 0, 0] and never re-emits stale param 1.
    let seg_before_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.clear();
        rec.compute_root.params = rec.compute_root.pso_params.as_deref().unwrap().clone();
    }
    test_host.root_descriptor_calls.lock().unwrap().clear();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 3);
    assert!(cl.state.last_recorded_error_reason().is_none());
    let segs_len = cl.state.recording.lock().unwrap().segments.len();
    assert_eq!(
        segs_len,
        segs_after_d1 + 1,
        "stale unbound param 1 must trigger compute segment split"
    );
    let seg_after_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;
    assert_ne!(seg_before_id, seg_after_id);
    // Only bound param 0 was emitted onto segment 1 (stale param 1 never re-emitted).
    let emitted = test_host.root_descriptor_calls.lock().unwrap();
    assert!(emitted.iter().any(|r| r.parameter == 0));
    assert!(!emitted.iter().any(|r| r.parameter == 1));
    assert!(!emitted.iter().any(|r| r.parameter == 2));
    assert!(!emitted.iter().any(|r| r.parameter == 3));
}

#[test]
fn shadow_arena_mutating_va_translated_shadows_all_uma_and_binds_shadow_safe_va_table() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let dev_va = 0x8000_0000u64;
    let ro_slab_va = 0x8100_0000u64;
    let rw_slab_va = 0x8200_0000u64;
    let unshadowed_slab_va = 0x8300_0000u64;
    let size = 65536u64;

    let dev_buf = make_slab_buf(&*host, size);
    let dev_bda = host.buffer_address(dev_buf).unwrap();
    let ro_slab_buf = make_slab_buf(&*host, size);
    let rw_slab_buf = make_slab_buf(&*host, size);
    let unshadowed_slab_buf = make_slab_buf(&*host, size);
    let unshadowed_slab_bda = host.buffer_address(unshadowed_slab_buf).unwrap();

    buffer_addrs.insert(dev_va, size, dev_buf);
    buffer_addrs.insert_uma_slab(ro_slab_va, size, ro_slab_buf);
    buffer_addrs.insert_uma_slab(rw_slab_va, size, rw_slab_buf);
    buffer_addrs.insert_uma_slab(unshadowed_slab_va, size, unshadowed_slab_buf);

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
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(2);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 1;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
    }

    // Bind read-only UMA slab on param 0 and mutating UMA slab on param 1.
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, ro_slab_va + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, rw_slab_va + 512);
    }

    // VerifiedExtent stays strictly fail-closed whenever mutating_va_translated is true.
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            diag_xbox_psb_bitcast_skip_reason(
                DiagPsbUmaMode::VerifiedExtent,
                true,
                false,
                true,
                1u64 << 1,
                false,
                true,
                &rec.compute_root,
            ),
            (Some("guarded_mutating_psb_unclamped_uma"), false)
        );
        // mutating_unknown_root + mutating_va_translated stays strictly fail-closed.
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 1,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
        ));
        // Phase 1 requires shadows for BOTH mutating (rw_slab_buf) AND read-only (ro_slab_buf).
        match diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            1u64 << 1,
            false,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert!(ids.contains(&rw_slab_buf), "missing mutating UMA slab");
                assert!(ids.contains(&ro_slab_buf), "missing read-only UMA slab");
                assert!(!ids.contains(&unshadowed_slab_buf));
            }
            _ => panic!("expected NeedsShadows for both bound UMA slabs"),
        }
    }

    // Dispatch: creates shadows for both bound UMA slabs, binds shadow-safe VA table.
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    assert!(shadow_arena.has_current_shadow(ro_slab_buf));
    assert!(shadow_arena.has_current_shadow(rw_slab_buf));
    assert!(!shadow_arena.has_current_shadow(unshadowed_slab_buf));

    // Commit pending VA table upload and verify shadow-safe vs normal snapshots.
    cl.state.commit_pending_va_table_uploads();
    assert!(va_table.current_va_table_binding().is_none());
    let safe_binding = va_table
        .current_shadow_safe_va_table_binding()
        .expect("shadow-safe VA table committed");
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe snapshot");
    let ro_shadow_bda = shadow_arena.get(ro_slab_buf).unwrap().chunks[0].shadow_bda;
    let rw_shadow_bda = shadow_arena.get(rw_slab_buf).unwrap().chunks[0].shadow_bda;
    assert!(matches!(
        safe_snap.lookup_guest_va(dev_va + 64, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == dev_bda + 64
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_slab_va + 256, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == ro_shadow_bda + 256
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(rw_slab_va + 512, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == rw_shadow_bda + 512
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(unshadowed_slab_va + 128, 4),
        VaLookupResult::Miss { .. }
    ));

    // Normal VA table remains independent and still sees the unshadowed UMA slab.
    let normal_binding = va_table.sync_snapshot().expect("normal va table sync");
    assert_ne!(normal_binding.header.version, safe_binding.header.version);
    assert!(matches!(
        va_table
            .latest_snapshot()
            .unwrap()
            .lookup_guest_va(unshadowed_slab_va + 128, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == unshadowed_slab_bda + 128
    ));

    // Replay of `SetVaTableRootConstants { shadow_safe: true }` binds the shadow-safe header,
    // while `shadow_safe: false` binds the normal header.
    let replay_cl = host.create_command_list(CommandListKind::Compute).unwrap();
    replay_ops_with_boundary_and_va(
        &*host,
        replay_cl,
        CommandListKind::Compute,
        &[ReplayOp::SetVaTableRootConstants {
            parameter: 2,
            shadow_safe: true,
        }],
        &mut None,
        Some(va_table.as_ref()),
        None,
        Some(shadow_arena.as_ref()),
        true,
        false,
    )
    .expect("shadow-safe va replay ok");
    host.destroy_command_list(replay_cl);
    let pushed_safe = test_host
        .root_constant_calls
        .lock()
        .unwrap()
        .last()
        .cloned()
        .expect("shadow-safe va root constants");
    assert_eq!(pushed_safe.0, 2);
    assert_eq!(
        pushed_safe.1,
        safe_binding.header.to_shader_dwords().to_vec()
    );

    let replay_cl2 = host.create_command_list(CommandListKind::Compute).unwrap();
    replay_ops_with_boundary_and_va(
        &*host,
        replay_cl2,
        CommandListKind::Compute,
        &[ReplayOp::SetVaTableRootConstants {
            parameter: 2,
            shadow_safe: false,
        }],
        &mut None,
        Some(va_table.as_ref()),
        None,
        Some(shadow_arena.as_ref()),
        true,
        false,
    )
    .expect("normal va replay ok");
    host.destroy_command_list(replay_cl2);
    let pushed_normal = test_host
        .root_constant_calls
        .lock()
        .unwrap()
        .last()
        .cloned()
        .expect("normal va root constants");
    assert_eq!(pushed_normal.0, 2);
    assert_eq!(
        pushed_normal.1,
        normal_binding.header.to_shader_dwords().to_vec()
    );

    // Even when NO unclamped UMA root descriptors are bound, mutating_va_translated still
    // selects the shadow-safe VA table.
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, dev_va);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, dev_va + 1024);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.compute_root.has_unclamped_uma_root_descriptor());
        match diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            1u64 << 1,
            false,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                via_diag,
                use_shadow_safe_va_table,
                ..
            } => {
                assert!(!via_diag);
                assert!(use_shadow_safe_va_table);
            }
            _ => panic!("expected Admit with use_shadow_safe_va_table=true"),
        }
    }
}

#[test]
fn shadow_arena_pure_va_translated_mutating_requires_shadows_and_shadow_safe_va_table() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let dev_va = 0x9000_0000u64;
    let ro_slab_va = 0x9100_0000u64;
    let unshadowed_slab_va = 0x9200_0000u64;
    let size = 65536u64;

    let dev_buf = make_slab_buf(&*host, size);
    let dev_bda = host.buffer_address(dev_buf).unwrap();
    let ro_slab_buf = make_slab_buf(&*host, size);
    let unshadowed_slab_buf = make_slab_buf(&*host, size);
    let unshadowed_slab_bda = host.buffer_address(unshadowed_slab_buf).unwrap();

    buffer_addrs.insert(dev_va, size, dev_buf);
    buffer_addrs.insert_uma_slab(ro_slab_va, size, ro_slab_buf);
    buffer_addrs.insert_uma_slab(unshadowed_slab_va, size, unshadowed_slab_buf);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(1);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
    }

    // Bind a read-only unclamped UMA slab on param 0; pure VA-translated mutating write
    // (`uses_guarded_mutating == false, mutating_va_translated == true`) MUST still require
    // shadowing param 0 and bind the shadow-safe VA table (never the normal VA table).
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, ro_slab_va + 128);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                false,
                0,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
        ));
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(ids, vec![ro_slab_buf]);
            }
            _ => panic!("expected NeedsShadows for bound UMA slab on pure VA mutating shader"),
        }
    }

    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    assert!(shadow_arena.has_current_shadow(ro_slab_buf));
    assert!(!shadow_arena.has_current_shadow(unshadowed_slab_buf));
    cl.state.commit_pending_va_table_uploads();
    assert!(va_table.current_va_table_binding().is_none());
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe snapshot committed");
    let ro_shadow_bda = shadow_arena.get(ro_slab_buf).unwrap().chunks[0].shadow_bda;
    assert!(matches!(
        safe_snap.lookup_guest_va(dev_va, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == dev_bda
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_slab_va + 128, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == ro_shadow_bda + 128
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(unshadowed_slab_va, 4),
        VaLookupResult::Miss { .. }
    ));
    let _ = va_table.sync_snapshot().expect("normal va sync");
    assert!(matches!(
        va_table
            .latest_snapshot()
            .unwrap()
            .lookup_guest_va(unshadowed_slab_va, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == unshadowed_slab_bda
    ));
}

#[test]
fn shadow_arena_unbound_mutating_param_without_uma_forces_segment_split() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let dev_va = 0x9800_0000u64;
    let size = 65536u64;
    let dev_buf = make_slab_buf(&*host, size);
    buffer_addrs.insert(dev_va, size, dev_buf);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 1,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = (1u64 << 0) | (1u64 << 1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    }

    // Dispatch 1 binds BOTH params to a non-UMA device-local buffer (no unclamped UMA bound).
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, dev_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    let segs_after_d1 = cl.state.recording.lock().unwrap().segments.len();
    let seg_before_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;

    // Clear root state leaving param 1 unbound and rebind only device-local param 0.
    // Even with zero unclamped UMA descriptors bound, `zero_unbound_params` must still contain
    // param 1, non-descriptor unbound param 2 must still fail closed, and the stale slot on
    // the active segment must force a compute segment split.
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.clear();
        rec.compute_root.params = rec.compute_root.pso_params.as_deref().unwrap().clone();
    }
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.compute_root.has_unclamped_uma_root_descriptor());
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 2,
                false,
                false,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
        ));
        match diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            (1u64 << 0) | (1u64 << 1),
            false,
            false,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                via_diag,
                zero_unbound_params,
                use_shadow_safe_va_table,
            } => {
                assert!(!via_diag);
                assert!(!use_shadow_safe_va_table);
                assert_eq!(zero_unbound_params, vec![1]);
            }
            _ => panic!("expected Admit with zero_unbound_params=[1]"),
        }
    }

    test_host.root_descriptor_calls.lock().unwrap().clear();
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 2);
    assert_eq!(
        cl.state.recording.lock().unwrap().segments.len(),
        segs_after_d1 + 1,
        "stale unbound param 1 without UMA must still trigger compute segment split"
    );
    let seg_after_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;
    assert_ne!(seg_before_id, seg_after_id);
    let emitted = test_host.root_descriptor_calls.lock().unwrap();
    assert!(emitted.iter().any(|r| r.parameter == 0));
    assert!(!emitted.iter().any(|r| r.parameter == 1));
    assert!(!shadow_arena.has_any());
}

#[test]
fn compute_segment_split_restores_heaps_pso_roots_va_table_and_bvh_telemetry() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let mut test_host_val = ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024);
    test_host_val.features.descriptor_heap_roots = true;
    let test_host = Arc::new(test_host_val);
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(
        crate::rt_control::RtControlConfig {
            bvh_telemetry_enabled: true,
            ..crate::rt_control::RtControlConfig::default()
        },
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
    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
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

    let slab_va = 0xA100_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let dev_va = 0xA200_0000u64;
    let dev_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert(dev_va, slab_size, dev_buf);

    let heap_id = host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc::new(
            gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
            8,
        ))
        .expect("heap");
    let (storage, _) = crate::heap::try_alloc_descriptor_heap_storage(8).expect("storage");
    let srv_heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(heap_id),
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(storage)),
        vec![crate::heap::CpuDescriptorSlot::Empty; 8],
    )
    .expect("srv heap");
    let srv_entry = descriptors
        .get(srv_heap.state.heap_id)
        .expect("srv heap entry");
    let owned_heap = Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
        Arc::clone(&host),
        heap_id,
        Arc::clone(&cl.state.deferred_host_handle_reaper),
    ));

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 1,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 8,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 2,
                register_space: 0,
                dword_count: 2,
            },
            gantry_host_api::pipeline::RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &[gantry_host_api::pipeline::TableRange {
                    kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                    count: 1,
                }],
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 8,
        },
        RootParamMeta::Constants {
            shader_register: 2,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![gantry_host_api::pipeline::TableRange {
                kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                count: 1,
            }],
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    cl.state
        .set_bvh_telemetry(crate::rt_control::BvhTelemetryBuffer::new(Arc::clone(
            &host,
        )));

    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(Arc::clone(&pso));
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.descriptor_heaps.push(Arc::clone(&owned_heap));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(3);
        rec.compute_pso_bvh_telemetry_root_param = Some(4);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = (1u64 << 0) | (1u64 << 1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_root
            .constants
            .insert(2, vec![0x1122_3344, 0x5566_7788]);
        rec.compute_root.tables.insert(
            5,
            crate::cmdlist::recording::BoundTable {
                heap: srv_entry,
                ranges: vec![DescriptorRange::new(heap_id, 0, 1)],
            },
        );
    }

    // Dispatch 1: binds both param 0 (UMA slab) and param 1 (device buf) + shadow_safe VA table.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, dev_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(shadow_arena.has_current_shadow(slab_buf));
    let seg0_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;
    let segs_after_d1 = cl.state.recording.lock().unwrap().segments.len();

    // Clear tracking arrays and switch to normal VA table + unbound optional param 1.
    test_host.descriptor_heap_calls.lock().unwrap().clear();
    test_host.root_constant_calls.lock().unwrap().clear();
    test_host.root_descriptor_calls.lock().unwrap().clear();
    test_host.table_calls.lock().unwrap().clear();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.descriptors.remove(&1);
        rec.compute_root.dirty = true;
        rec.compute_pso_mutating_va_translated = false;
    }

    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(cl.state.has_split_compute_segments());
    let (segs_len, seg1_id) = {
        let rec = cl.state.recording.lock().unwrap();
        (rec.segments.len(), rec.segments.last().unwrap().id)
    };
    assert_eq!(segs_len, segs_after_d1 + 1);
    assert_ne!(seg0_id, seg1_id);

    // Verify descriptor heaps, compute PSO, root constants/descriptors/tables, VA table
    // (switched to shadow_safe = false), and BVH telemetry were all restored on seg1.
    let heap_calls = test_host.descriptor_heap_calls.lock().unwrap();
    assert!(
        heap_calls
            .iter()
            .any(|(id, hs)| *id == seg1_id && hs == &[heap_id]),
        "descriptor heap must be restored on split segment: {heap_calls:?}"
    );
    let ops_seg1 = test_host
        .ops
        .lock()
        .unwrap()
        .get(&seg1_id)
        .cloned()
        .unwrap_or_default();
    assert!(
        ops_seg1.contains(&"bind_compute_pipeline"),
        "compute PSO must be restored on split segment: {ops_seg1:?}"
    );
    let rc_calls = test_host.root_constant_calls.lock().unwrap();
    assert!(
        rc_calls
            .iter()
            .any(|(p, data)| *p == 2 && data == &[0x1122_3344, 0x5566_7788]),
        "root constants must be restored on split segment: {rc_calls:?}"
    );
    assert!(
        rc_calls.iter().any(|(p, data)| *p == 3 && data.len() == 8),
        "VA table root constants must be restored on split segment: {rc_calls:?}"
    );
    assert!(
        rc_calls.iter().any(|(p, data)| *p == 4 && data.len() == 2),
        "BVH telemetry root constants must be restored on split segment: {rc_calls:?}"
    );
    let rd_calls = test_host.root_descriptor_calls.lock().unwrap();
    assert!(rd_calls.iter().any(|d| d.parameter == 0));
    assert!(!rd_calls.iter().any(|d| d.parameter == 1));
    let tbl_calls = test_host.table_calls.lock().unwrap();
    assert!(
        tbl_calls.iter().any(|(id, p, _)| *id == seg1_id && *p == 5),
        "descriptor table must be restored on split segment: {tbl_calls:?}"
    );
    // Commit pending uploads and verify VA table binding exists for both shadow_safe and normal.
    cl.state.commit_pending_va_table_uploads();
    assert!(va_table.current_shadow_safe_va_table_binding().is_some());
    assert!(va_table.current_va_table_binding().is_some());
}

#[test]
fn clear_state_preserves_segment_bound_descriptor_params_and_forces_split() {
    use crate::cmdlist::cmd_clear_state;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, _shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let dev_va = 0xA300_0000u64;
    let dev_buf = make_slab_buf(&*host, 65536);
    buffer_addrs.insert(dev_va, 65536, dev_buf);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 1,
                register_space: 0,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let setup_pso = || {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(Arc::clone(&pso));
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params.clone()));
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = (1u64 << 0) | (1u64 << 1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    };
    setup_pso();

    // Dispatch 1 binds param 0 and param 1 on seg0.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, dev_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let segs_before = cl.state.recording.lock().unwrap().segments.len();
    let seg0_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .segment_bound_descriptor_params
            .contains(&1)
    );

    // Call ClearState: must preserve `segment_bound_descriptor_params` because recording stays
    // on the same host CommandListId whose push-constant shadow still holds param 1.
    unsafe { cmd_clear_state(cl.as_void_ptr(), std::ptr::null_mut()) };
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .segment_bound_descriptor_params
            .contains(&1),
        "ClearState must preserve segment_bound_descriptor_params"
    );

    // Rebind PSO and only param 0 (leaving param 1 unbound), then dispatch: MUST split segment!
    setup_pso();
    test_host.root_descriptor_calls.lock().unwrap().clear();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(cl.state.has_split_compute_segments());
    let segs_after = cl.state.recording.lock().unwrap().segments.len();
    assert_eq!(segs_after, segs_before + 1);
    let seg1_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .last()
        .unwrap()
        .id;
    assert_ne!(seg0_id, seg1_id);
    let rd_calls = test_host.root_descriptor_calls.lock().unwrap();
    assert!(rd_calls.iter().any(|r| r.parameter == 0));
    assert!(!rd_calls.iter().any(|r| r.parameter == 1));
}

#[test]
fn replay_equivalence_preserves_split_compute_segments_and_shadow_safe_va_table() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, _shadow_arena, _va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_va = 0xA400_0000u64;
    let slab_buf = make_slab_buf(&*host, 65536);
    buffer_addrs.insert_uma_slab(slab_va, 65536, slab_buf);
    let dev_va = 0xA500_0000u64;
    let dev_buf = make_slab_buf(&*host, 65536);
    buffer_addrs.insert(dev_va, 65536, dev_buf);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 1,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(Arc::clone(&pso));
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(2);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = (1u64 << 0) | (1u64 << 1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
    }

    // Dispatch 1 (shadow_safe = true) on seg0.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, dev_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 2, 1, 1, None);
    }
    // Dispatch 2 (shadow_safe = false, param 1 unbound -> triggers split) on seg1.
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.descriptors.remove(&1);
        rec.compute_root.dirty = true;
        rec.compute_pso_mutating_va_translated = false;
    }
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 3, 1, 1, None);
    }
    let vtbl = unsafe { &*cl.vtbl };
    assert_eq!(
        unsafe { (vtbl.close)(cl.as_void_ptr()) },
        crate::com::S_OK,
        "close failed: op={:?} reason={:?}",
        cl.state.last_recorded_error_op(),
        cl.state.last_recorded_error_reason()
    );
    assert!(cl.state.has_split_compute_segments());

    let orig_va_ops: Vec<(usize, u32, bool)> = {
        let rec = cl.state.recording.lock().unwrap();
        rec.segments
            .iter()
            .filter(|s| !s.replay_ops.is_empty())
            .enumerate()
            .flat_map(|(seg_idx, s)| {
                s.replay_ops.iter().filter_map(move |op| match *op {
                    ReplayOp::SetVaTableRootConstants {
                        parameter,
                        shadow_safe,
                    } => Some((seg_idx, parameter, shadow_safe)),
                    _ => None,
                })
            })
            .collect()
    };
    let orig_seg_count = cl
        .state
        .recording
        .lock()
        .unwrap()
        .segments
        .iter()
        .filter(|s| !s.replay_ops.is_empty())
        .count();
    assert_eq!(orig_seg_count, 2);
    assert_eq!(orig_va_ops, vec![(0, 2, true), (1, 2, false)]);

    test_host.captured_dispatches.lock().unwrap().clear();
    let (replay_ids, _boundary, replay_uploads) = cl
        .state
        .materialize_replay_segments_for_submit_with_va()
        .expect("materialize replay");
    assert_eq!(replay_ids.len(), orig_seg_count);
    assert!(cl.state.has_split_compute_segments());

    let replayed_dispatches = test_host.captured_dispatches.lock().unwrap().clone();
    assert_eq!(replayed_dispatches.len(), 2);
    assert_eq!(replayed_dispatches[0].0, replay_ids[0]);
    assert_eq!(replayed_dispatches[0].1, DispatchArgs::new(2, 1, 1));
    assert_eq!(replayed_dispatches[1].0, replay_ids[1]);
    assert_eq!(replayed_dispatches[1].1, DispatchArgs::new(3, 1, 1));

    for upload in replay_uploads {
        upload.discard();
    }
    for id in replay_ids {
        host.destroy_command_list(id);
    }
}

#[test]
fn va_table_buffer_lifetime_waits_for_submission_ticket_and_never_destroys_on_device_lost() {
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let va_owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));

    let slab1 = make_slab_buf(&*host, 65536);
    buffer_addrs.insert(0xB100_0000, 65536, slab1);
    let cmd1 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd1");
    host.begin_command_list(cmd1).expect("begin1");
    let up1 = va_owner
        .sync_snapshot_with_copy(cmd1, CommandListKind::Compute)
        .expect("up1");
    let old_table_buf = up1.binding.table_buffer;
    host.end_command_list(cmd1).expect("end1");
    up1.commit_after_submit();
    let _ = buf_reaper.reap_completed(&*host);

    // Pin a queue ticket in flight (fence=0 < ticket=1), then supersede the VA table buffer.
    let fence = host.create_fence(0).expect("fence");
    let queue_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    timeline.register_queue(&queue_reaper);
    queue_reaper.record_submitted(1);

    let slab2 = make_slab_buf(&*host, 65536);
    buffer_addrs.insert(0xB200_0000, 65536, slab2);
    let cmd2 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd2");
    host.begin_command_list(cmd2).expect("begin2");
    let up2 = va_owner
        .sync_snapshot_with_copy(cmd2, CommandListKind::Compute)
        .expect("up2");
    assert_ne!(up2.binding.table_buffer, old_table_buf);
    host.end_command_list(cmd2).expect("end2");
    let destroyed_before_commit = test_host.destroyed_buffers.load(Ordering::Relaxed);
    up2.commit_after_submit();
    // Superseded table buffer + staging buffer must stay alive while ticket 1 is in flight.
    let _ = buf_reaper.reap_completed(&*host);
    assert_eq!(
        test_host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before_commit,
        "VA table buffers must stay alive while submitted ticket is in flight"
    );

    // Complete ticket 1 -> superseded table buffer and staging buffer are destroyed now.
    test_host.inner.signal_fence(fence, 1).expect("signal 1");
    let _ = buf_reaper.reap_completed(&*host);
    assert!(
        test_host.destroyed_buffers.load(Ordering::Relaxed) >= destroyed_before_commit + 2,
        "completed ticket must reap superseded VA table buffer and staging buffer"
    );

    // Case 2: DeviceLost / queue failure -> retiring a VA table buffer must NEVER destroy it.
    queue_reaper.record_submitted(2);
    timeline.mark_queue_failed();
    let slab3 = make_slab_buf(&*host, 65536);
    buffer_addrs.insert(0xB300_0000, 65536, slab3);
    let cmd3 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd3");
    host.begin_command_list(cmd3).expect("begin3");
    let up3 = va_owner
        .sync_snapshot_with_copy(cmd3, CommandListKind::Compute)
        .expect("up3");
    host.end_command_list(cmd3).expect("end3");
    let destroyed_before_fail = test_host.destroyed_buffers.load(Ordering::Relaxed);
    up3.discard();
    let _ = buf_reaper.reap_completed(&*host);
    assert_eq!(
        test_host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before_fail,
        "failed queue / DeviceLost must NEVER destroy retired VA table buffers"
    );
}
