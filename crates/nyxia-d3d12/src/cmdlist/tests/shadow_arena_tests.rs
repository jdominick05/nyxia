use super::*;
use crate::cmdlist::draws::cmd_dispatch_inner;
use crate::cmdlist::recording::{
    DiagComputePsbDecision, IndirectVaDispatchCtx, diag_compute_psb_shadow_decision,
    diag_xbox_psb_bitcast_skip_reason, xbox_psb_bitcast_skip_reason,
};
use crate::cmdlist::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
    cmd_set_compute_root_unordered_access_view,
};
use crate::cmdlist::shadow_arena::{
    MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES, MAX_RECORDED_MUTATING_SHADOW_SUBRANGES,
    ShadowArenaOwner, ShadowResolveError, verify_synthetic_canary_span,
};
use crate::cmdlist::va_table::{
    GpuVaTableOwner, VA_ENTRY_FLAG_CHUNK_SPLIT, VaLookupResult,
    build_va_table_snapshot_with_overrides,
};
use crate::device::tests::ran_alone;
use crate::exports::{
    D3D12RuntimeContext, GuestLogicalExtent, GuestLogicalExtentQueryCallback,
    GuestLogicalExtentSource,
};
use crate::host_handle::{OwnedComputePipeline, OwnedRootSignature};
use crate::resource::{DeferredBufferReaper, DeviceTimeline};
use crate::rt_control::{DiagPsbUmaMode, RtControlConfig, RtControlState};
use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;

pub(crate) fn make_slab_buf(host: &dyn HostGpu, size: u64) -> BufferId {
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
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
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
        Some(Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                None,
                None,
                true,
            )
            .with_device_timeline(Arc::clone(&timeline))
            .with_deferred_buffer_reaper(Arc::clone(&buf_reaper)),
        )),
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
    let before = crate::trace::snapshot_thread_milestones();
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

    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);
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

    let before = crate::trace::snapshot_thread_milestones();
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

    // Under `#1095`, recording queues the two gap-copy spans (`[256..1024)` + `[1024..slab_size)`)
    // instead of emitting in-band copies into the unsubmitted command list. Flushing before submit
    // emits the exact two one-way `slab -> shadow` copies (`shadow -> slab` is never emitted!).
    assert!(
        test_host.captured_buffer_copies.lock().unwrap().is_empty(),
        "recording must NOT emit in-band copy_buffer into unsubmitted cmdlist (#1095)"
    );
    assert!(shadow_arena.has_pending_pre_submit_copies());
    shadow_arena
        .flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
            host.destroy_command_list(copy_cmd);
            Ok(())
        })
        .expect("flush pre-submit copies");
    assert!(!shadow_arena.has_pending_pre_submit_copies());
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        // `flush_pending_pre_submit_copies` coalesces adjacent `[256..1024)` + `[1024..slab_size)`
        // into one single copy `[256..slab_size)` (`#1095`).
        assert_eq!(copies.len(), 1);
        assert!(
            copies
                .iter()
                .all(|c| c.src.buffer == slab_buf && c.dst_buffer == chunk.buffer_id)
        );
        let total_copied: u64 = copies.iter().map(|c| c.src.size).sum();
        assert_eq!(total_copied, slab_size - 256);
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

    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);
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
        rec.compute_root.clear_dirty();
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
    let before = crate::trace::snapshot_thread_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 1024);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);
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

    // VA table snapshot starts `100% Owner::Guest` (live guest BDA) before promotion, and once
    // all chunks are promoted carries all 3 chunks marked with `VA_ENTRY_FLAG_CHUNK_SPLIT`!
    let pre_overrides = shadow_arena.snapshot_va_overrides();
    let pre_snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        1,
        chunk_cap,
        Some(&pre_overrides),
        false,
    );
    match pre_snap.lookup_guest_va(slab_va + 64, 64) {
        VaLookupResult::Hit {
            host_bda, flags, ..
        } => {
            assert_eq!(
                host_bda,
                slab_bda + 64,
                "unpromoted chunk 0 stays on live guest BDA"
            );
            assert_ne!(
                flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED,
                0,
                "unpromoted chunk 0 on shadowed slab is WRITE_PROTECTED"
            );
        }
        other => panic!("expected chunk 0 guest hit, got {other:?}"),
    }
    shadow_arena.record_gpu_written_range(slab_buf, 0, slab_size);
    let overrides = shadow_arena.snapshot_va_overrides();
    let snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        2,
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
                assert_eq!(
                    flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED,
                    0,
                    "promoted chunk {idx} is writable"
                );
            }
            other => panic!("expected chunk {idx} hit, got {other:?}"),
        }
    }

    // Binding the placed subrange wholly inside chunk 1 succeeds and routes through the shadow
    // arena (`AdmitShadow`) because its backing buffer is a UMA slab (`#1050`).
    let before_ok = crate::trace::snapshot_thread_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, placed_ok_va);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let delta_ok = crate::trace::snapshot_thread_milestones().saturating_sub(before_ok);
    assert_eq!(delta_ok.diag_shadow_admitted, 1);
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
            &[],
            None,
            true,
            true,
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
            &[],
            None,
            true,
            true,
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
            &[],
            None,
            true,
            true,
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

    // 5. Trustworthy `xmem_alloc` param still admits without shadow under `VerifiedExtent` mode,
    //    but `ShadowArena` mode MUST route it into `ShadowArenaOwner` (no H2b direct-write bypass,
    //    `#1050`).
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, xmem_va + 256);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.compute_root.verified_bounded_descriptors.contains(&1));
        assert!(rec.compute_root.uma_slab_descriptors.contains(&1));
        assert_eq!(
            diag_xbox_psb_bitcast_skip_reason(
                DiagPsbUmaMode::VerifiedExtent,
                true,
                false,
                true,
                1u64 << 1,
                false,
                false,
                &rec.compute_root,
            ),
            (None, true)
        );
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 1,
                false,
                false,
                &[],
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::NeedsShadows(ref ids) if ids == &vec![slab_buf]
        ));
    }
    assert!(!shadow_arena.has_any());

    // 6. Generation/metadata change triggers shadow refresh and retires old chunk via reaper.
    let before_refresh = crate::trace::snapshot_thread_milestones();
    let first = shadow_arena.ensure_shadow(slab_buf).unwrap();
    assert!(first.created_new);
    assert!(!first.refreshed);
    let gen_after_first = shadow_arena.generation();

    // Re-register the same BufferId with a bumped sequence number.
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let pending_before = buf_reaper.pending_count();
    let second = shadow_arena.ensure_shadow(slab_buf).unwrap();
    assert!(second.created_new);
    assert!(second.refreshed);
    assert!(shadow_arena.generation() > gen_after_first);
    assert!(buf_reaper.pending_count() >= pending_before);

    let delta_refresh = crate::trace::snapshot_thread_milestones().saturating_sub(before_refresh);
    assert_eq!(delta_refresh.diag_shadow_slabs_created, 2);
    assert_eq!(delta_refresh.diag_shadow_refreshes, 1);
    // `#1066`: lazy allocation performs ZERO blocking initial-fill submits at shadow creation.
    assert_eq!(delta_refresh.diag_shadow_initial_fill_submits, 0);
    assert_eq!(delta_refresh.diag_shadow_bytes_allocated, slab_size * 2);
}

#[test]
fn shadow_arena_synthetic_canary_detects_overshoot_only_outside_intended_span() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = crate::trace::snapshot_thread_milestones();

    let pre = vec![0xCCu8; 64];
    let mut in_span = pre.clone();
    in_span[16..32].fill(0x11);
    let clean = verify_synthetic_canary_span(&pre, &in_span, 16, 32);
    assert_eq!(clean.overshoot_bytes, 0);
    assert_eq!(clean.first_overshoot_offset, None);

    let after_clean = crate::trace::snapshot_thread_milestones().saturating_sub(before);
    assert_eq!(after_clean.diag_shadow_overshoot_writes, 0);

    let mut bad = in_span.clone();
    bad[15] = 0xEE;
    bad[40] = 0xFF;
    let tripped = verify_synthetic_canary_span(&pre, &bad, 16, 32);
    assert_eq!(tripped.overshoot_bytes, 2);
    assert_eq!(tripped.first_overshoot_offset, Some(15));

    let after_bad = crate::trace::snapshot_thread_milestones().saturating_sub(before);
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

    let before = crate::trace::snapshot_thread_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl_raw, 0, slab_va + 256);
        cmd_dispatch_inner(cl_raw, 1, 1, 1, None);
    }
    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);
    assert!(dev.state.shadow_arena.get(slab_buf).is_some());
    assert_eq!(delta.diag_shadow_admitted, 1);
    assert_eq!(delta.diag_shadow_refreshes, 0);
    assert_eq!(delta.diag_shadow_slabs_created, 1);
    assert_eq!(delta.diag_shadow_initial_fill_submits, 0);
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

    // Recorded replay op MUST retain the ORIGINAL pre-redirect slab BDA (never the baked-in
    // shadow BDA) and MUST contain ZERO initial-fill copies (because initial fill already
    // submitted and fence-completed before publication, `#1046`).
    {
        let rec = cl.state.recording.lock().unwrap();
        let mut saw_orig_root = false;
        for op in rec.replay_log.iter() {
            assert!(
                !matches!(op, ReplayOpRef::CopyBuffer(_)),
                "initial fill must not live in command-list replay ops"
            );
            if let ReplayOpRef::SetRootDescriptor { desc, .. }
            | ReplayOpRef::SetMutatingRootDescriptor { desc, .. } = op
            {
                assert_eq!(desc.address, slab_bda + 256);
                assert_ne!(desc.address, first_shadow_bda + 256);
                saw_orig_root = true;
            }
        }
        assert!(
            saw_orig_root,
            "expected original slab BDA in SetRootDescriptor replay op"
        );
    }

    // First submit forced through replay materialization emits ZERO extra initial-fill copies
    // (the shadow was already filled before publication) and binds the live shadow BDA.
    test_host.captured_buffer_copies.lock().unwrap().clear();
    test_host.root_descriptor_calls.lock().unwrap().clear();
    let mat1 = cl
        .state
        .materialize_replay_segments()
        .expect("first materialize");
    for id in mat1 {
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
    let second_entry = shadow_arena.ensure_shadow(slab_buf).expect("refresh").entry;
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
fn shadow_arena_va_table_checks_exact_generation_and_redirects_sparse_aliases() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, _cl) =
        setup_shadow_harness(1024 * 1024);
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
    let stale_va = 0x6800_0000u64; // older seq (different base)
    let live_va = 0x6900_0000u64; // newest seq matching shadow_arena entry
    let sparse_dest_va = 0x6A00_0000u64; // UpdatePageMappingsX sparse alias -> live_va
    buffer_addrs.insert_uma_slab(stale_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(live_va, slab_size, slab_buf);
    buffer_addrs.apply_page_mapping_ops(&[crate::exports::XboxPageMappingOp::Map {
        dest_va: sparse_dest_va,
        backing_va: live_va,
        byte_len: slab_size,
    }]);

    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_bda = entry.chunks[0].shadow_bda;
    // Promote full slab to `Owner::Shadow` so VA table redirects both `live_va` and its sparse alias.
    shadow_arena.record_gpu_written_range(slab_buf, 0, slab_size);

    va_table.sync_snapshot().expect("va sync");
    let snap = va_table.latest_snapshot().expect("va snap");
    // Exact `(BufferId, guest_base, slab_size, slab_generation)` entry AND its sparse alias
    // redirect to the shadow chunk BDA.
    for (va, off, label) in [
        (live_va + 1024, 1024u64, "live_va (exact generation)"),
        (
            sparse_dest_va + 256,
            256u64,
            "sparse_dest_va (sparse alias)",
        ),
    ] {
        match snap.lookup_guest_va(va, 16) {
            VaLookupResult::Hit { host_bda, .. } => {
                assert_eq!(host_bda, shadow_bda + off, "{label}");
            }
            other => panic!("expected shadow hit for {label}, got {other:?}"),
        }
    }
    // Older mismatched `(seq, base)` registration MUST NOT inherit the shadow override (`#1046`).
    match snap.lookup_guest_va(stale_va + 512, 16) {
        VaLookupResult::Hit { host_bda, .. } => {
            assert_eq!(
                host_bda,
                slab_bda + 512,
                "stale entry must not use shadow override"
            );
        }
        other => panic!("expected original slab hit for stale_va, got {other:?}"),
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
    let before = crate::trace::snapshot_thread_milestones();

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
    // Under `#1095`, recording queues the promotion gap copies for pre-submit flush.
    assert!(test_host.captured_buffer_copies.lock().unwrap().is_empty());
    shadow_arena
        .flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
            host.destroy_command_list(copy_cmd);
            Ok(())
        })
        .expect("flush submission 1 pre-submit copies");
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        // `flush_pending_pre_submit_copies` coalesces adjacent `[512..1024)` + `[1024..slab_size)`
        // into one single copy `[512..slab_size)` (`#1095`).
        assert_eq!(copies.len(), 1);
        for c in copies.iter() {
            let src_bytes = sim_mem.get(&c.src.buffer).unwrap()
                [c.src.offset as usize..(c.src.offset + c.src.size) as usize]
                .to_vec();
            sim_mem.get_mut(&c.dst_buffer).unwrap()
                [c.dst_offset as usize..c.dst_offset as usize + src_bytes.len()]
                .copy_from_slice(&src_bytes);
        }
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

    // Pre-submit gap fill ran ONLY on Submission 1 (ZERO extra copies on Submission 2, no overwrite!).
    assert_eq!(test_host.captured_buffer_copies.lock().unwrap().len(), 1);
    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);
    assert_eq!(delta.diag_shadow_slabs_created, 1);
    assert_eq!(delta.diag_shadow_refreshes, 0);
    assert_eq!(delta.diag_shadow_initial_fill_submits, 0);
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
                &[],
                None,
                true,
                true,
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
            &[],
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                via_diag,
                zero_unbound_params,
                use_shadow_safe_va_table,
                ..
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
        .id
        .expect("segment id");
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
        .id
        .expect("segment id");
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
    let ro_slab_bda = host.buffer_address(ro_slab_buf).unwrap();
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
                &[],
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma")
        ));
        // Phase 1 requires a shadow ONLY for mutating UAV (`rw_slab_buf`), NOT read-only SRV
        // (`ro_slab_buf`): `#1051` + `#1054` keep unshadowed read-only UMA slabs readable via
        // `VA_ENTRY_FLAG_WRITE_PROTECTED` without allocating gigabytes of shadow VRAM.
        match diag_compute_psb_shadow_decision(
            true,
            false,
            true,
            1u64 << 1,
            false,
            true,
            &[],
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(
                    ids,
                    vec![rw_slab_buf],
                    "only mutating UMA slab needs shadow"
                );
                assert!(!ids.contains(&ro_slab_buf));
                assert!(!ids.contains(&unshadowed_slab_buf));
            }
            _ => panic!("expected NeedsShadows for mutating UMA slab"),
        }
    }

    // Dispatch: creates shadow ONLY for mutating UMA slab, binds shadow-safe VA table.
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    assert!(!shadow_arena.has_current_shadow(ro_slab_buf));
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
    let rw_shadow_bda = shadow_arena.get(rw_slab_buf).unwrap().chunks[0].shadow_bda;
    assert!(matches!(
        safe_snap.lookup_guest_va(dev_va + 64, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dev_bda + 64
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    // Unshadowed read-only SRV slab stays readable (`host_bda == ro_slab_bda + 256`) and
    // write-protected (`VA_ENTRY_FLAG_WRITE_PROTECTED != 0`, so writes route to `sink_sentinel`).
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_slab_va + 256, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == ro_slab_bda + 256
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(
        safe_snap
            .lookup_or_sentinel(ro_slab_va + 256, 4, false, 0x5000_0000, 0x6000_0000)
            .1
    );
    assert!(
        !safe_snap
            .lookup_or_sentinel(ro_slab_va + 256, 4, true, 0x5000_0000, 0x6000_0000)
            .1
    );
    assert!(matches!(
        safe_snap.lookup_guest_va(rw_slab_va + 512, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == rw_shadow_bda + 512
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(unshadowed_slab_va + 128, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_slab_bda + 128
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(
        !safe_snap
            .lookup_or_sentinel(unshadowed_slab_va + 128, 4, true, 0x5000_0000, 0x6000_0000)
            .1
    );

    // Normal VA table remains independent and keeps the unshadowed UMA slab writable (WP cleared).
    let normal_binding = va_table.sync_snapshot().expect("normal va table sync");
    assert_ne!(normal_binding.header.version, safe_binding.header.version);
    assert!(matches!(
        va_table
            .latest_snapshot()
            .unwrap()
            .lookup_guest_va(unshadowed_slab_va + 128, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_slab_bda + 128
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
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
        true,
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
        true,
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
            &[],
            None,
            true,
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
    let ro_slab_bda = host.buffer_address(ro_slab_buf).unwrap();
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
    // (`uses_guarded_mutating == false, mutating_va_translated == true`) MUST bind the shadow-safe
    // VA table (never the normal VA table) while keeping the read-only SRV unshadowed and
    // write-protected (`#1051` + `#1054`).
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
                &[],
                None,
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
            &[],
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table,
                ..
            } => {
                assert!(use_shadow_safe_va_table);
            }
            _ => panic!("expected Admit with shadow-safe VA table for read-only SRV"),
        }
    }

    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    assert!(!shadow_arena.has_current_shadow(ro_slab_buf));
    assert!(!shadow_arena.has_current_shadow(unshadowed_slab_buf));
    cl.state.commit_pending_va_table_uploads();
    assert!(va_table.current_va_table_binding().is_none());
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe snapshot committed");
    assert!(matches!(
        safe_snap.lookup_guest_va(dev_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dev_bda
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_slab_va + 128, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == ro_slab_bda + 128
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(
        safe_snap
            .lookup_or_sentinel(ro_slab_va + 128, 4, false, 0x5000_0000, 0x6000_0000)
            .1
    );
    assert!(
        !safe_snap
            .lookup_or_sentinel(ro_slab_va + 128, 4, true, 0x5000_0000, 0x6000_0000)
            .1
    );
    assert!(matches!(
        safe_snap.lookup_guest_va(unshadowed_slab_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_slab_bda
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(
        !safe_snap
            .lookup_or_sentinel(unshadowed_slab_va, 4, true, 0x5000_0000, 0x6000_0000)
            .1
    );
    let _ = va_table.sync_snapshot().expect("normal va sync");
    assert!(matches!(
        va_table
            .latest_snapshot()
            .unwrap()
            .lookup_guest_va(unshadowed_slab_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_slab_bda
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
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
        .id
        .expect("segment id");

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
                &[],
                None,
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
            true,
            (1u64 << 0) | (1u64 << 1),
            false,
            false,
            &[],
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                via_diag,
                zero_unbound_params,
                use_shadow_safe_va_table,
                ..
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
        .id
        .expect("segment id");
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
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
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
        Some(Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                None,
                None,
                true,
            )
            .with_device_timeline(Arc::clone(&timeline))
            .with_deferred_buffer_reaper(Arc::clone(&buf_reaper)),
        )),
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
        .id
        .expect("segment id");
    let segs_after_d1 = cl.state.recording.lock().unwrap().segments.len();

    // Clear tracking arrays and switch to normal VA table + unbound optional param 1.
    test_host.descriptor_heap_calls.lock().unwrap().clear();
    test_host.root_constant_calls.lock().unwrap().clear();
    test_host.root_descriptor_calls.lock().unwrap().clear();
    test_host.table_calls.lock().unwrap().clear();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.descriptors.remove(&1);
        rec.compute_root.mark_all_dirty();
        rec.compute_pso_mutating_va_translated = false;
    }

    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    // Push-constant reset split (`stale_unbound`) opens a fresh segment without marking a
    // dispatch-budget split (`has_split_compute_segments == false`).
    assert!(!cl.state.has_split_compute_segments());
    let (segs_len, seg1_id) = {
        let rec = cl.state.recording.lock().unwrap();
        (
            rec.segments.len(),
            rec.segments.last().unwrap().id.expect("segment id"),
        )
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
        .id
        .expect("segment id");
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
    // Push-constant reset split (`stale_unbound`) opens a fresh segment without marking a
    // dispatch-budget split (`has_split_compute_segments == false`).
    assert!(!cl.state.has_split_compute_segments());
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
        .id
        .expect("segment id");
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
        rec.compute_root.mark_all_dirty();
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
    // Push-constant reset split (`stale_unbound`) does not set `has_split_compute_segments`.
    assert!(!cl.state.has_split_compute_segments());

    let orig_va_ops: Vec<(usize, u32, bool)> = {
        let rec = cl.state.recording.lock().unwrap();
        rec.replay_log
            .segments()
            .filter(|(_, ops)| !ops.is_empty())
            .enumerate()
            .flat_map(|(seg_idx, (_, ops))| {
                ops.iter().filter_map(move |op| match op {
                    ReplayOpRef::SetVaTableRootConstants {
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
        .replay_log
        .segments()
        .filter(|(_, ops)| !ops.is_empty())
        .count();
    assert_eq!(orig_seg_count, 2);
    assert_eq!(orig_va_ops, vec![(0, 2, true), (1, 2, false)]);

    test_host.captured_dispatches.lock().unwrap().clear();
    let (replay_ids, _boundary, replay_uploads, _replay_epoch) = cl
        .state
        .materialize_replay_segments_for_submit_with_va()
        .expect("materialize replay");
    assert_eq!(replay_ids.len(), orig_seg_count);
    assert!(!cl.state.has_split_compute_segments());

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

/// Custom `MockHost`-backed test host exposing deterministic hooks for `wait_fence`, `submit`,
/// `wait_idle`, `copy_buffer`, `destroy_buffer`, and synthetic recycled host BDA overrides
/// (`#1046`).
struct ShadowHookHost {
    inner: gantry_host_api::mock::MockHost,
    created_cmd_kinds: Mutex<Vec<(CommandListId, CommandListKind)>>,
    copied_buffers: Mutex<Vec<BufferCopy>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    wait_fence_timeouts: Mutex<Vec<Option<u64>>>,
    wait_idle_calls: AtomicUsize,
    submit_error: Mutex<Option<GpuError>>,
    wait_fence_error: Mutex<Option<GpuError>>,
    fail_wait_idle: AtomicBool,
    wait_fence_hook: Mutex<Option<Box<dyn FnMut(FenceId, u64, Option<u64>) + Send>>>,
    bda_overrides: Mutex<HashMap<BufferId, u64>>,
    dispatches: Mutex<Vec<(CommandListId, DispatchArgs)>>,
    root_descriptors: Mutex<Vec<RootDescriptor>>,
    set_root_descriptor_hook: Mutex<Option<Box<dyn FnMut(CommandListId, RootDescriptor) + Send>>>,
    hold_fence_at: Mutex<Option<u64>>,
    end_cmd_error: Mutex<Option<GpuError>>,
    create_buffer_hook: Mutex<Option<Box<dyn FnMut() + Send>>>,
    create_buffer_error: Mutex<Option<GpuError>>,
    copy_buffer_error: Mutex<Option<GpuError>>,
    events: Mutex<Vec<HookEvent>>,
    /// Sizes `buffer_desc` reports in place of the real ones.
    size_overrides: Mutex<HashMap<BufferId, u64>>,
    /// Fail the next `end_command_list` of a non-copy list.
    fail_next_direct_end: AtomicBool,
    /// Run once, inside `submit` and before it takes effect, for the batch holding this list.
    pause_submit: Mutex<Option<SubmitPause>>,
}

type SubmitPause = (CommandListId, Box<dyn FnOnce() + Send>);

/// Host calls in order, for submit-time scan tests.
#[derive(Clone, Debug, PartialEq, Eq)]
enum HookEvent {
    Copy(CommandListId, BufferCopy),
    Dispatch(CommandListId),
    Submit(Vec<CommandListId>),
}

impl ShadowHookHost {
    fn new() -> Self {
        Self {
            inner: gantry_host_api::mock::MockHost::new(),
            created_cmd_kinds: Mutex::new(Vec::new()),
            copied_buffers: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            wait_fence_timeouts: Mutex::new(Vec::new()),
            wait_idle_calls: AtomicUsize::new(0),
            submit_error: Mutex::new(None),
            wait_fence_error: Mutex::new(None),
            fail_wait_idle: AtomicBool::new(false),
            wait_fence_hook: Mutex::new(None),
            bda_overrides: Mutex::new(HashMap::new()),
            dispatches: Mutex::new(Vec::new()),
            root_descriptors: Mutex::new(Vec::new()),
            set_root_descriptor_hook: Mutex::new(None),
            hold_fence_at: Mutex::new(None),
            end_cmd_error: Mutex::new(None),
            create_buffer_hook: Mutex::new(None),
            create_buffer_error: Mutex::new(None),
            copy_buffer_error: Mutex::new(None),
            events: Mutex::new(Vec::new()),
            pause_submit: Mutex::new(None),
            size_overrides: Mutex::new(HashMap::new()),
            fail_next_direct_end: AtomicBool::new(false),
        }
    }

    fn push_event(&self, event: HookEvent) {
        self.events.lock().unwrap().push(event);
    }
}

impl HostGpu for ShadowHookHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        if let Some(err) = self.create_buffer_error.lock().unwrap().take() {
            return Err(err);
        }
        let id = self.inner.create_buffer(desc)?;
        let hook = self.create_buffer_hook.lock().unwrap().take();
        if let Some(mut f) = hook {
            f();
        }
        Ok(id)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(buffer);
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        let mut desc = self.inner.buffer_desc(buffer)?;
        if let Some(&size) = self.size_overrides.lock().unwrap().get(&buffer) {
            desc.size = size;
        }
        Ok(desc)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
        if let Some(&addr) = self.bda_overrides.lock().unwrap().get(&buffer) {
            return Ok(addr);
        }
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: TextureId,
    ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = self.inner.create_command_list(kind)?;
        self.created_cmd_kinds.lock().unwrap().push((id, kind));
        Ok(id)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        if let Some(err) = self.end_cmd_error.lock().unwrap().take() {
            return Err(err);
        }
        let is_copy = self
            .created_cmd_kinds
            .lock()
            .unwrap()
            .iter()
            .any(|&(id, kind)| id == list && kind == CommandListKind::Copy);
        if !is_copy && self.fail_next_direct_end.swap(false, Ordering::AcqRel) {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        if let Some(err) = self.copy_buffer_error.lock().unwrap().take() {
            return Err(err);
        }
        self.copied_buffers.lock().unwrap().push(*copy);
        self.push_event(HookEvent::Copy(list, *copy));
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.inner.set_blend_factor(list, factor)
    }
    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.inner.set_stencil_reference(list, reference)
    }
    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.inner.set_depth_bounds(list, min_depth, max_depth)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.root_descriptors.lock().unwrap().push(descriptor);
        let hook = self.set_root_descriptor_hook.lock().unwrap().take();
        if let Some(mut f) = hook {
            f(list, descriptor);
        }
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.dispatches.lock().unwrap().push((list, args));
        self.push_event(HookEvent::Dispatch(list));
        self.inner.dispatch(list, args)
    }
    fn dispatch_indirect(
        &self,
        list: CommandListId,
        _address: gantry_host_api::resource::GpuAddress,
    ) -> GpuResult<()> {
        self.push_event(HookEvent::Dispatch(list));
        Ok(())
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        let val = self.inner.fence_value(fence)?;
        if let Some(cap) = *self.hold_fence_at.lock().unwrap() {
            return Ok(val.min(cap));
        }
        Ok(val)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        if let Some(err) = self.submit_error.lock().unwrap().take() {
            return Err(err);
        }
        let pause = {
            let mut pause = self.pause_submit.lock().unwrap();
            pause
                .take_if(|(list, _)| desc.command_lists.contains(list))
                .map(|(_, run)| run)
        };
        if let Some(run) = pause {
            run();
        }
        self.push_event(HookEvent::Submit(desc.command_lists.to_vec()));
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.wait_fence_timeouts.lock().unwrap().push(timeout_ns);
        let hook = self.wait_fence_hook.lock().unwrap().take();
        if let Some(mut f) = hook {
            f(fence, value, timeout_ns);
        }
        if let Some(err) = self.wait_fence_error.lock().unwrap().take() {
            return Err(err);
        }
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_wait_idle.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

#[test]
fn shadow_arena_immediate_fill_lock_free_wait_and_concurrent_distinct_slabs() {
    if ran_alone(concat!(
        module_path!(),
        "::",
        "shadow_arena_immediate_fill_lock_free_wait_and_concurrent_distinct_slabs"
    )) {
        return;
    }
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );

    let slab_a_va = 0x1_1000_0000u64;
    let slab_b_va = 0x1_2000_0000u64;
    let slab_size = 65536u64;
    let slab_a = make_slab_buf(&*host, slab_size);
    let slab_b = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_a_va, slab_size, slab_a);
    buffer_addrs.insert_uma_slab(slab_b_va, slab_size, slab_b);

    let owner_in_alloc = Arc::clone(&owner);
    let inner_b_published = Arc::new(AtomicBool::new(false));
    let inner_b_flag = Arc::clone(&inner_b_published);
    *hook_host.create_buffer_hook.lock().unwrap() = Some(Box::new(move || {
        // Entry for slab_a MUST NOT be published before its lazy chunk allocation completes!
        assert!(!owner_in_alloc.has_any());
        assert!(owner_in_alloc.get(slab_a).is_none());
        // VEH try_lock query MUST succeed (not contended!) while allocating shadow chunks.
        assert_eq!(try_query_shadowed_guest_va(slab_a_va + 64), Some(false));
        // Concurrent creation of a DISTINCT slab_b INSIDE `create_buffer` proves zero global lock
        // holding across host allocation and no cross-slab serialization!
        let out_b = owner_in_alloc
            .ensure_shadow(slab_b)
            .expect("distinct slab_b ensure_shadow inside slab_a create_buffer");
        assert!(out_b.created_new);
        assert!(!out_b.refreshed);
        assert!(out_b.entry.shadow_ranges_snapshot().is_empty());
        assert_eq!(try_query_shadowed_guest_va(slab_b_va + 64), Some(true));
        inner_b_flag.store(true, Ordering::Release);
    }));

    let before = crate::trace::snapshot_thread_milestones();
    let out_a = owner.ensure_shadow(slab_a).expect("slab_a ensure_shadow");
    assert!(out_a.created_new);
    assert!(!out_a.refreshed);
    assert!(out_a.entry.shadow_ranges_snapshot().is_empty());
    assert!(inner_b_published.load(Ordering::Acquire));
    assert!(owner.get(slab_a).is_some());
    assert!(owner.get(slab_b).is_some());
    assert_eq!(try_query_shadowed_guest_va(slab_a_va + 64), Some(true));
    assert_eq!(try_query_shadowed_guest_va(slab_b_va + 64), Some(true));

    // `#1066`: lazy allocation emits ZERO blocking `CommandListKind::Copy` submits and ZERO `wait_fence` calls!
    assert!(hook_host.created_cmd_kinds.lock().unwrap().is_empty());
    assert!(hook_host.wait_fence_timeouts.lock().unwrap().is_empty());

    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);
    assert_eq!(delta.diag_shadow_slabs_created, 2);
    assert_eq!(delta.diag_shadow_refreshes, 0);
    assert_eq!(delta.diag_shadow_initial_fill_submits, 0);
}

#[test]
fn shadow_arena_concurrent_eviction_and_generation_mismatch_during_fill_fails_closed() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );

    // Case A: slab evicted concurrently during lazy shadow chunk `create_buffer`.
    let slab_a_va = 0x1_3000_0000u64;
    let slab_a = make_slab_buf(&*host, 65536);
    buffer_addrs.insert_uma_slab(slab_a_va, 65536, slab_a);
    let addrs_evict = Arc::clone(&buffer_addrs);
    *hook_host.create_buffer_hook.lock().unwrap() = Some(Box::new(move || {
        addrs_evict.remove_by_id(slab_a);
    }));
    let destroyed_before_a = hook_host.destroyed_buffers.lock().unwrap().len();
    let err_a = owner.ensure_shadow(slab_a).unwrap_err();
    assert_eq!(err_a, GpuError::InvalidHandle);
    assert!(owner.get(slab_a).is_none());
    assert!(!owner.has_any());
    assert!(
        hook_host.destroyed_buffers.lock().unwrap().len() > destroyed_before_a,
        "evicted mid-alloc unsubmitted shadow chunk must be destroyed cleanly"
    );

    // Case B: slab generation (`seq`) changes concurrently during lazy shadow chunk `create_buffer`.
    let slab_b_va = 0x1_4000_0000u64;
    let slab_b = make_slab_buf(&*host, 65536);
    buffer_addrs.insert_uma_slab(slab_b_va, 65536, slab_b);
    let addrs_bump = Arc::clone(&buffer_addrs);
    *hook_host.create_buffer_hook.lock().unwrap() = Some(Box::new(move || {
        addrs_bump.insert_uma_slab(slab_b_va, 65536, slab_b);
    }));
    let destroyed_before_b = hook_host.destroyed_buffers.lock().unwrap().len();
    let err_b = owner.ensure_shadow(slab_b).unwrap_err();
    assert_eq!(err_b, GpuError::InvalidHandle);
    assert!(owner.get(slab_b).is_none());
    assert!(
        hook_host.destroyed_buffers.lock().unwrap().len() > destroyed_before_b,
        "generation-mismatched unsubmitted shadow chunk must be destroyed cleanly"
    );
}

#[test]
fn shadow_arena_bounded_wait_timeout_and_submit_error_fail_closed() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    )
    .with_device_timeline(Arc::clone(&timeline));

    let slab_va = 0x1_5000_0000u64;
    let slab_buf = make_slab_buf(&*host, 65536);
    buffer_addrs.insert_uma_slab(slab_va, 65536, slab_buf);

    // Case A: lazy chunk allocation failure (`OutOfMemory`) fails closed without publishing.
    *hook_host.create_buffer_error.lock().unwrap() = Some(GpuError::OutOfMemory);
    let err_oom = owner.ensure_shadow(slab_buf).unwrap_err();
    assert_eq!(err_oom, GpuError::OutOfMemory);
    assert!(owner.get(slab_buf).is_none());
    assert!(!owner.has_any());

    // Case B: lazy allocation succeeds cleanly with zero fence waits, and an immediate in-band
    // `promote_range_to_shadow_immediate` `copy_buffer` failure fails closed without marking
    // `Owner::Shadow` (`#1095`).
    let entry = owner.ensure_shadow(slab_buf).expect("lazy shadow").entry;
    assert!(entry.shadow_ranges_snapshot().is_empty());
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    *hook_host.copy_buffer_error.lock().unwrap() = Some(GpuError::DeviceLost);
    let err_copy = owner
        .promote_range_to_shadow_immediate(
            &*host,
            cmd,
            CommandListKind::Compute,
            slab_buf,
            0,
            4096,
            PromoteMode::ReadModifyWrite,
        )
        .unwrap_err();
    assert_eq!(err_copy, GpuError::DeviceLost);
    assert!(
        entry.shadow_ranges_snapshot().is_empty(),
        "failed in-band gap copy must NOT mark range Owner::Shadow"
    );
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_eviction_hook_recycled_bda_and_va_generation_rejection() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    );

    let recycled_bda = 0x0000_0020_0000_0000u64;
    let slab_va = 0x1_6000_0000u64;
    let slab_size = 65536u64;
    let slab_old = make_slab_buf(&*host, slab_size);
    hook_host
        .bda_overrides
        .lock()
        .unwrap()
        .insert(slab_old, recycled_bda);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_old);

    let outcome = owner.ensure_shadow(slab_old).expect("shadow old slab");
    let old_shadow_bda = outcome.entry.chunks[0].shadow_bda;
    // Before promotion, `resolve_by_slab_bda` keeps `AllGuest` ranges on live guest memory (`Ok(None)`).
    assert_eq!(
        owner.resolve_by_slab_bda(recycled_bda + 0x100, 64),
        Ok(None)
    );
    // After promoting `[0x100..0x140)`, `resolve_by_slab_bda` returns the shadow BDA!
    owner.record_gpu_written_range(slab_old, 0x100, 64);
    let old_override = outcome.entry.to_va_override();
    assert_eq!(
        owner.resolve_by_slab_bda(recycled_bda + 0x100, 64),
        Ok(Some((old_shadow_bda + 0x100, 64)))
    );

    // Removing `slab_old` from BufferAddressRegistry MUST automatically evict its shadow entry!
    let gen_before_evict = owner.generation();
    buffer_addrs.remove_by_id(slab_old);
    assert!(owner.get(slab_old).is_none());
    assert!(!owner.has_any());
    assert!(owner.generation() > gen_before_evict);

    // A brand-new buffer allocated at the exact same recycled host BDA must NOT match any zombie
    // shadow entry in `resolve_by_slab_bda`.
    let buf_new = make_slab_buf(&*host, slab_size);
    hook_host
        .bda_overrides
        .lock()
        .unwrap()
        .insert(buf_new, recycled_bda);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, buf_new);
    assert_eq!(
        owner.resolve_by_slab_bda(recycled_bda + 0x100, 64),
        Ok(None)
    );

    // Stale `ShadowVaOverride` whose `slab_generation` does not match `RawBackingEntry::seq` must
    // be rejected by `build_va_table_snapshot_with_overrides`.
    let mut stale_overrides = HashMap::new();
    stale_overrides.insert(buf_new, old_override);
    let snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        1,
        1024 * 1024,
        Some(&stale_overrides),
        false,
    );
    match snap.lookup_guest_va(slab_va + 0x100, 64) {
        VaLookupResult::Hit { host_bda, .. } => {
            assert_eq!(host_bda, recycled_bda + 0x100);
            assert_ne!(host_bda, old_shadow_bda + 0x100);
        }
        other => panic!("expected non-shadowed hit on generation mismatch, got {other:?}"),
    }
    // Under `exclude_unshadowed_uma_slabs = true`, a mismatched override rejects the stale shadow
    // BDA and retains the new UMA slab as write-protected (readable, writes denied to sink_sentinel).
    let safe_snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        2,
        1024 * 1024,
        Some(&stale_overrides),
        true,
    );
    match safe_snap.lookup_guest_va(slab_va + 0x100, 64) {
        VaLookupResult::Hit {
            host_bda, flags, ..
        } => {
            assert_eq!(host_bda, recycled_bda + 0x100);
            assert_ne!(host_bda, old_shadow_bda + 0x100);
            assert_ne!(
                flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED,
                0
            );
        }
        other => panic!("expected write-protected hit on generation mismatch, got {other:?}"),
    }
    let (write_bda, write_hit, _) =
        safe_snap.lookup_or_sentinel(slab_va + 0x100, 64, true, 0x5000_0000, 0x6000_0000);
    assert!(!write_hit);
    assert_eq!(
        write_bda,
        crate::cmdlist::va_table::sentinel_store_bda(0x6000_0000, slab_va + 0x100)
    );
}

#[test]
fn uma_evict_overlapping_slabs_defers_destruction_during_active_recording_epoch() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    const ALIGN: usize = 64 * 1024;
    const PAGE_READWRITE: u32 = 0x04;

    struct TrackedPin(Arc<AtomicUsize>);
    impl Drop for TrackedPin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    impl GuestMemoryPin for TrackedPin {}
    struct TrackedPinner(Arc<AtomicUsize>);
    impl GuestMemoryPinner for TrackedPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.0.fetch_add(1, Ordering::AcqRel);
            Some(Box::new(TrackedPin(Arc::clone(&self.0))))
        }
        fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.0.fetch_add(1, Ordering::AcqRel);
            Some(Box::new(TrackedPin(Arc::clone(&self.0))))
        }
    }

    let backing = vec![0x77u8; 2 * ALIGN];
    let phys_va = (backing.as_ptr() as usize + (ALIGN - 1)) & !(ALIGN - 1);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (phys_va..phys_va + ALIGN).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: phys_va,
                allocation_size: ALIGN,
                region_base: phys_va,
                region_size: ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else {
            None
        }
    });

    let test_host = Arc::new(ReplayTestHost::new());
    *test_host.import_align.lock().unwrap() = Some(ALIGN as u64);
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let shadow_arena = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    )
    .with_device_timeline(Arc::clone(&timeline));
    let live_pins = Arc::new(AtomicUsize::new(0));
    let uma = UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Some(query),
        Some(Arc::new(TrackedPinner(Arc::clone(&live_pins)))),
        true,
    )
    .with_device_timeline(Arc::clone(&timeline))
    .with_deferred_buffer_reaper(Arc::clone(&buf_reaper));

    let (slab_buf, _, _) = uma
        .resolve_or_auto_import_buffer((phys_va + 64) as u64, 128)
        .expect("static MEM_PHYSICAL slab import");
    assert_eq!(live_pins.load(Ordering::Acquire), 1);
    let _ = shadow_arena.ensure_shadow(slab_buf).expect("shadow slab");
    assert!(shadow_arena.get(slab_buf).is_some());

    // Simulate an open command list holding an active recording epoch.
    let epoch = timeline.pin_recording_epoch();
    let destroyed_before = test_host.destroyed_buffers.load(Ordering::Relaxed);

    // Evicting the overlapping slab MUST remove it from BufferAddressRegistry and evict its
    // shadow, while deferring BOTH `destroy_buffer(slab_buf)` and `drop(slab.pin)` until the
    // active recording epoch finishes (`#1046`).
    assert_eq!(
        uma.evict_overlapping_slabs(&[(phys_va as u64, (phys_va + ALIGN) as u64)]),
        1
    );
    assert!(buffer_addrs.resolve((phys_va + 64) as u64).is_none());
    assert!(shadow_arena.get(slab_buf).is_none());
    assert_eq!(
        test_host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before,
        "slab buffer and shadow chunks must NOT be destroyed while recording epoch is active"
    );
    assert_eq!(
        live_pins.load(Ordering::Acquire),
        1,
        "slab pin must remain held while recording epoch is active so UpdatePageMappingsX observes OverlappingPin"
    );
    assert_eq!(
        buf_reaper.pending_count(),
        2,
        "both evicted slab buffer and retired shadow chunk must sit in DeferredBufferReaper"
    );

    // Releasing the recording epoch lets the next retry reap both buffers and drop the pin.
    timeline.release_recording_epoch(epoch);
    assert_eq!(
        uma.evict_overlapping_slabs(&[(phys_va as u64, (phys_va + ALIGN) as u64)]),
        0
    );
    assert_eq!(buf_reaper.pending_count(), 0);
    assert_eq!(live_pins.load(Ordering::Acquire), 0);
    assert_eq!(
        test_host.destroyed_buffers.load(Ordering::Relaxed),
        destroyed_before + 2
    );
}

#[test]
fn shadow_arena_dup_in_batch_preserves_gpu_writes_without_double_initial_fill() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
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

    let slab_va = 0x1_7000_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_va, slab_size, slab_buf);

    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        Some(Arc::clone(&dev.state.uma_importer)),
        None,
        Arc::clone(&dev.state.deferred_host_handle_reaper),
        Some(Arc::clone(&dev.state.device_timeline)),
        Some(Arc::clone(&dev.state.va_table)),
        Arc::clone(&dev.state.rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    cl.state
        .set_shadow_arena(Arc::clone(&dev.state.shadow_arena));

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &dev.state.deferred_host_handle_reaper,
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

    // Recording the dispatch runs the ONE-TIME immediate Copy initial fill BEFORE publication.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 256);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
        assert_eq!(((*cl.vtbl).close)(cl.as_void_ptr()), crate::com::S_OK);
    }
    let shadow_bda = dev
        .state
        .shadow_arena
        .get(slab_buf)
        .expect("shadow live")
        .chunks[0]
        .shadow_bda;
    // Under `#1095`, recording queues the single promotion copy for pre-submit flush instead of
    // emitting it inside the unsubmitted recording command list.
    assert_eq!(hook_host.copied_buffers.lock().unwrap().len(), 0);
    assert!(dev.state.shadow_arena.has_pending_pre_submit_copies());

    // Create a real command queue and execute `[CL, CL]` in a single batch (`dup_in_batch`).
    let queue = crate::queue::new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::clone(&dev.state.upload_tracker),
        crate::types::D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        crate::device::DeviceOrigin::Xbox,
    );
    hook_host.copied_buffers.lock().unwrap().clear();
    hook_host.root_descriptors.lock().unwrap().clear();
    hook_host.dispatches.lock().unwrap().clear();

    let batch = [cl.as_void_ptr(), cl.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 2, batch.as_ptr());
    }

    // Exactly ONE pre-submit copy executes before `[CL, CL]`! Index 1's replay targets the
    // exact same shadow BDA without overwriting index 0's GPU writes.
    assert_eq!(
        hook_host.copied_buffers.lock().unwrap().len(),
        1,
        "ExecuteCommandLists([CL, CL]) must flush the single queued pre-submit copy once (#1095)"
    );
    assert!(!dev.state.shadow_arena.has_pending_pre_submit_copies());
    assert_eq!(
        hook_host.dispatches.lock().unwrap().len(),
        1,
        "index 1 replays dispatch onto fresh handle while index 0 executes pre-recorded segment"
    );
    let replayed_roots = hook_host.root_descriptors.lock().unwrap();
    assert_eq!(replayed_roots.len(), 1);
    assert_eq!(replayed_roots[0].address, shadow_bda + 256);
}

#[test]
fn bvh_validate_evicted_or_refreshed_shadow_counts_unchecked_and_dedups_batch() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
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
    dev.state.rt_control.set_diag_validate_enabled(true);
    let queue = crate::queue::new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::clone(&dev.state.upload_tracker),
        crate::types::D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        crate::device::DeviceOrigin::Xbox,
    );

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &dev.state.deferred_host_handle_reaper,
        &[gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }],
    );

    let make_cl = || {
        let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&dev.state.uma_importer)),
            None,
            Arc::clone(&dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&dev.state.device_timeline)),
            Some(Arc::clone(&dev.state.va_table)),
            Arc::clone(&dev.state.rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl");
        cl.state
            .set_shadow_arena(Arc::clone(&dev.state.shadow_arena));
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.retain_root_signature(&rs);
            rec.compute_pso = Some(Arc::clone(&pso));
            rec.compute_root.params = vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }];
            rec.compute_pso_uses_unguarded_psb_bitcast = false;
            rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
            rec.compute_pso_mutating_root_param_mask = 1u64 << 0;
            rec.compute_pso_mutating_unknown_root = false;
        }
        cl
    };

    // Sub-case A: shadow evicted BEFORE ExecuteCommandLists -> counted as subranges_unchecked,
    // ZERO copy_buffer calls touching the retired chunk!
    let slab_a_va = 0x1_8000_0000u64;
    let slab_a = make_slab_buf(&*host, 65536);
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_a_va, 65536, slab_a);
    let cl_a = make_cl();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl_a.as_void_ptr(), 0, slab_a_va + 256);
        cmd_dispatch_inner(cl_a.as_void_ptr(), 1, 1, 1, None);
        assert_eq!(((*cl_a.vtbl).close)(cl_a.as_void_ptr()), crate::com::S_OK);
    }
    let retired_chunk_a = dev.state.shadow_arena.get(slab_a).expect("shadow a").chunks[0].buffer_id;
    dev.state.buffer_addrs.remove_by_id(slab_a);
    assert!(dev.state.shadow_arena.get(slab_a).is_none());

    hook_host.copied_buffers.lock().unwrap().clear();
    let snap_before_a = dev.state.rt_control.bvh_validation_snapshot();
    let list_a = [cl_a.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_a.as_ptr());
    }
    let delta_a = dev
        .state
        .rt_control
        .bvh_validation_snapshot()
        .saturating_sub(&snap_before_a);
    assert_eq!(delta_a.subranges_checked, 0);
    assert_eq!(delta_a.subranges_unchecked, 1);
    assert!(
        !hook_host
            .copied_buffers
            .lock()
            .unwrap()
            .iter()
            .any(|c| c.src.buffer == retired_chunk_a),
        "retired chunk must never be copied in before_reads or after_reads"
    );

    // Sub-case B: shadow refreshed BETWEEN before_reads and after_reads -> after_reads skips
    // retired chunk, counts cleanly as subranges_unchecked!
    let slab_b_va = 0x1_9000_0000u64;
    let slab_b = make_slab_buf(&*host, 65536);
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_b_va, 65536, slab_b);
    let cl_b = make_cl();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl_b.as_void_ptr(), 0, slab_b_va + 512);
        cmd_dispatch_inner(cl_b.as_void_ptr(), 1, 1, 1, None);
        assert_eq!(((*cl_b.vtbl).close)(cl_b.as_void_ptr()), crate::com::S_OK);
    }
    let old_chunk_b = dev.state.shadow_arena.get(slab_b).expect("shadow b").chunks[0].buffer_id;

    // Hook runs on `before_reads` wait_fence (1st wait_fence) -> evicts `slab_b` BEFORE
    // `after_reads` executes!
    let sa_b = Arc::clone(&dev.state.shadow_arena);
    *hook_host.wait_fence_hook.lock().unwrap() = Some(Box::new(move |_, _, _| {
        assert!(sa_b.evict_shadow(slab_b));
    }));
    hook_host.copied_buffers.lock().unwrap().clear();
    let snap_before_b = dev.state.rt_control.bvh_validation_snapshot();
    let list_b = [cl_b.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_b.as_ptr());
    }
    let delta_b = dev
        .state
        .rt_control
        .bvh_validation_snapshot()
        .saturating_sub(&snap_before_b);
    assert_eq!(delta_b.subranges_checked, 0);
    assert_eq!(delta_b.subranges_unchecked, 1);
    // Only before_reads (1 copy) touched old_chunk_b; after_reads skipped it completely!
    let copies_on_old_b = hook_host
        .copied_buffers
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.src.buffer == old_chunk_b)
        .count();
    assert_eq!(copies_on_old_b, 1);

    // Sub-case C: two command lists in ONE batch touching the exact same
    // `(slab_id, entry_id, slab_offset, len)` with different `allocation_len` dedup to ONE
    // checked subrange (zero double-counting, `#1044`/`#1046`).
    let slab_c_va = 0x1_A000_0000u64;
    let slab_c_size = 256 * 1024u64;
    let slab_c = make_slab_buf(&*host, slab_c_size);
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_c_va, slab_c_size, slab_c);
    let _ = dev
        .state
        .shadow_arena
        .ensure_shadow(slab_c)
        .expect("shadow c");
    let cl_c1 = make_cl();
    let cl_c2 = make_cl();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl_c1.as_void_ptr(), 0, slab_c_va + 4096);
        cmd_dispatch_inner(cl_c1.as_void_ptr(), 1, 1, 1, None);
        assert_eq!(((*cl_c1.vtbl).close)(cl_c1.as_void_ptr()), crate::com::S_OK);
    }
    // Set distinct `allocation_len` (160 KiB vs 200 KiB) at the exact same canonical
    // `(slab_id, entry_id, slab_offset, len)` across two command lists in the same batch.
    {
        let slab_c_bda = host.buffer_address(slab_c).unwrap();
        let sub_160k = dev
            .state
            .shadow_arena
            .record_and_resolve_mutating_subrange(slab_c, slab_c_bda + 4096, 160 * 1024)
            .expect("sub 160k");
        let sub_200k = dev
            .state
            .shadow_arena
            .record_and_resolve_mutating_subrange(slab_c, slab_c_bda + 4096, 200 * 1024)
            .expect("sub 200k");
        assert_eq!(sub_160k.len, sub_200k.len);
        assert_ne!(sub_160k.allocation_len, sub_200k.allocation_len);
        let mut rec1 = cl_c1.state.recording.lock().unwrap();
        rec1.diag_psb_uma_admitted_in_list = true;
        rec1.recorded_mutating_shadow_subranges.clear();
        rec1.recorded_mutating_shadow_subranges.push(sub_160k);
        let mut rec2 = cl_c2.state.recording.lock().unwrap();
        rec2.diag_psb_uma_admitted_in_list = true;
        rec2.recorded_mutating_shadow_subranges.push(sub_200k);
    }
    unsafe {
        assert_eq!(((*cl_c2.vtbl).close)(cl_c2.as_void_ptr()), crate::com::S_OK);
    }
    let snap_before_c = dev.state.rt_control.bvh_validation_snapshot();
    let batch_c = [cl_c1.as_void_ptr(), cl_c2.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 2, batch_c.as_ptr());
    }
    let delta_c = dev
        .state
        .rt_control
        .bvh_validation_snapshot()
        .saturating_sub(&snap_before_c);
    assert_eq!(
        delta_c.subranges_checked, 1,
        "identical (slab_id, entry_id, slab_offset, len) across 2 lists must dedup to 1 checked subrange"
    );
    assert_eq!(delta_c.subranges_unchecked, 0);
}

#[test]
fn try_query_shadowed_guest_va_membership_and_eviction() {
    if ran_alone(concat!(
        module_path!(),
        "::",
        "try_query_shadowed_guest_va_membership_and_eviction"
    )) {
        return;
    }
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let owner = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    );

    let slab_va = 0x1_B000_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

    assert_eq!(try_query_shadowed_guest_va(0), Some(false));
    assert_eq!(try_query_shadowed_guest_va(slab_va + 64), Some(false));

    let _ = owner.ensure_shadow(slab_buf).expect("ensure shadow");
    assert_eq!(try_query_shadowed_guest_va(slab_va), Some(true));
    assert_eq!(
        try_query_shadowed_guest_va(slab_va + slab_size - 1),
        Some(true)
    );
    assert_eq!(try_query_shadowed_guest_va(slab_va - 1), Some(false));
    assert_eq!(
        try_query_shadowed_guest_va(slab_va + slab_size),
        Some(false)
    );

    buffer_addrs.remove_by_id(slab_buf);
    assert_eq!(try_query_shadowed_guest_va(slab_va + 64), Some(false));
}

#[test]
fn shadow_arena_shadows_verified_bounded_sparse_alias_and_placed_uma_uavs_without_va_translation() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_a_va = 0x1_C000_0000u64;
    let alias_dest_va = 0x1_C100_0000u64;
    let slab_b_va = 0x1_C200_0000u64;
    let placed_b_va = slab_b_va + 4096;
    let placed_b_size = 8192u64;
    let dev_va = 0x1_C300_0000u64;
    let slab_size = 65536u64;

    let alias_resolver: crate::exports::BackingAliasResolver = Arc::new(move |va, len| {
        if va >= alias_dest_va && va.saturating_add(len) <= alias_dest_va + 16384 {
            crate::exports::BackingAlias::ContiguousBacking {
                backing_va: slab_a_va + (va - alias_dest_va),
            }
        } else {
            crate::exports::BackingAlias::NotAliased
        }
    });
    let buffer_addrs = Arc::new(BufferAddressRegistry::with_backing_alias_resolver(Some(
        alias_resolver,
    )));
    let slab_a_buf = make_slab_buf(&*host, slab_size);
    let slab_a_bda = host.buffer_address(slab_a_buf).expect("slab a bda");
    let slab_b_buf = make_slab_buf(&*host, slab_size);
    let slab_b_bda = host.buffer_address(slab_b_buf).expect("slab b bda");
    let dev_buf = make_slab_buf(&*host, slab_size);
    let dev_bda = host.buffer_address(dev_buf).expect("dev bda");

    buffer_addrs.insert_uma_slab(slab_a_va, slab_size, slab_a_buf);
    buffer_addrs.apply_page_mapping_ops(&[crate::exports::XboxPageMappingOp::Map {
        dest_va: alias_dest_va,
        backing_va: slab_a_va,
        byte_len: 16384,
    }]);
    buffer_addrs.insert_uma_slab(slab_b_va, slab_size, slab_b_buf);
    let _placed_tok = buffer_addrs
        .insert_placed_extent(placed_b_va, placed_b_size)
        .expect("placed extent");
    buffer_addrs.insert(dev_va, slab_size, dev_buf);

    let buf_reaper = Arc::new(DeferredBufferReaper::new_detached());
    let shadow_arena = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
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
        Arc::new(DualDepthUavRegistry::default()),
        None,
        None,
        Arc::new(DeferredHostHandleReaper::new()),
        None,
        Some(Arc::clone(&va_table)),
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    cl.state.set_shadow_arena(Arc::clone(&shadow_arena));

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }],
    );
    let root_params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 0;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    }

    // 1. `Off` mode (#923) remains strictly fail-closed for sparse_alias unclamped UMA slab.
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, alias_dest_va + 256);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            xbox_psb_bitcast_skip_reason(true, false, true, &rec.compute_root),
            Some("guarded_mutating_psb_unclamped_uma")
        );
        assert!(rec.compute_root.verified_bounded_descriptors.is_empty());
        assert!(rec.compute_root.uma_slab_descriptors.contains(&0));
    }

    // 2. `VerifiedExtent` mode still admits `verified_bounded_descriptors` (`sparse_alias`) without
    //    creating a shadow.
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::VerifiedExtent);
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, alias_dest_va + 256);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.compute_root.verified_bounded_descriptors.contains(&0));
        assert!(rec.compute_root.uma_slab_descriptors.contains(&0));
        assert_eq!(
            diag_xbox_psb_bitcast_skip_reason(
                DiagPsbUmaMode::VerifiedExtent,
                true,
                false,
                true,
                1u64 << 0,
                false,
                false,
                &rec.compute_root,
            ),
            (None, true)
        );
    }
    assert!(!shadow_arena.has_any());

    // 3. `ShadowArena` mode closes the H2b bypass: `sparse_alias`-clamped UAV MUST be shadowed
    //    even with `mutating_va_translated == false` (zero unshadowed writes to live `slab_a`).
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    rt_control.set_diag_validate_enabled(true);
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, alias_dest_va + 256);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.compute_root.verified_bounded_descriptors.contains(&0));
        assert!(rec.compute_root.uma_slab_descriptors.contains(&0));
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 0,
                false,
                false,
                &[],
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::NeedsShadows(ref ids) if ids == &vec![slab_a_buf]
        ));
    }
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let shadow_a = shadow_arena
        .get(slab_a_buf)
        .expect("sparse_alias UMA slab must be shadowed");
    let root_a = *test_host
        .root_descriptor_calls
        .lock()
        .unwrap()
        .last()
        .expect("root call for sparse_alias");
    assert_eq!(root_a.address, shadow_a.chunks[0].shadow_bda + 256);
    assert_ne!(root_a.address, slab_a_bda + 256);
    assert_eq!(root_a.size, 16384 - 256);

    // 4. `ImportedUmaSlab`-backed placed UAV (`is_uma_slab == true && placed_rem.is_some()`):
    //    NOT in `unclamped_uma_descriptors`, but IS in `uma_slab_descriptors` -> MUST route into
    //    `ShadowArenaOwner` in `ShadowArena` mode (closing PSO 34 placed-param bypass!).
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, placed_b_va + 128);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.compute_root.unclamped_uma_descriptors.contains(&0));
        assert!(rec.compute_root.uma_slab_descriptors.contains(&0));
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                true,
                1u64 << 0,
                false,
                false,
                &[],
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::NeedsShadows(ref ids) if ids == &vec![slab_b_buf]
        ));
    }
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let shadow_b = shadow_arena
        .get(slab_b_buf)
        .expect("placed-on-UMA-slab UAV must be shadowed");
    let root_b = *test_host
        .root_descriptor_calls
        .lock()
        .unwrap()
        .last()
        .expect("root call for placed UMA");
    assert_eq!(root_b.address, shadow_b.chunks[0].shadow_bda + 4096 + 128);
    assert_ne!(root_b.address, slab_b_bda + 4096 + 128);
    assert_eq!(root_b.size, placed_b_size - 128);

    // Replay redirection also redirects the placed-on-UMA-slab descriptor to shadow_b.
    let replay_cl = host.create_command_list(CommandListKind::Compute).unwrap();
    replay_ops_with_boundary_and_va(
        &*host,
        replay_cl,
        CommandListKind::Compute,
        &[ReplayOp::SetRootDescriptor(RootDescriptor {
            parameter: 0,
            address: slab_b_bda + 4096 + 128,
            size: placed_b_size - 128,
        })],
        &mut None,
        None,
        None,
        Some(shadow_arena.as_ref()),
        true,
        true,
    )
    .expect("replay placed UMA ok");
    host.destroy_command_list(replay_cl);
    let replayed_b = *test_host
        .root_descriptor_calls
        .lock()
        .unwrap()
        .last()
        .expect("replayed root call");
    assert_eq!(
        replayed_b.address,
        shadow_b.chunks[0].shadow_bda + 4096 + 128
    );
    assert_eq!(replayed_b.size, placed_b_size - 128);

    // Both Loop 1 mutating UAVs (`slab_a` and `slab_b`) were recorded for BVH validation.
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.recorded_mutating_shadow_subranges.len(), 2);
        assert!(
            rec.recorded_mutating_shadow_subranges
                .iter()
                .any(|s| s.slab_id == slab_a_buf && s.slab_offset == 256)
        );
        assert!(
            rec.recorded_mutating_shadow_subranges
                .iter()
                .any(|s| s.slab_id == slab_b_buf && s.slab_offset == 4096 + 128)
        );
    }

    // 5. Rebinding param 0 to an ordinary non-UMA committed buffer clears `uma_slab_descriptors`
    //    and admits directly to `dev_bda` without creating a shadow for `dev_buf`.
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va + 64);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(!shadow_arena.has_current_shadow(dev_buf));
    let root_dev = *test_host
        .root_descriptor_calls
        .lock()
        .unwrap()
        .last()
        .expect("root call for dev_buf");
    assert_eq!(root_dev.address, dev_bda + 64);
}

#[test]
fn shadow_arena_loop2_readonly_uma_not_recorded_in_mutating_subranges() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    rt_control.set_diag_validate_enabled(true);

    let size = 65536u64;
    let cbv_slab_va = 0x1_D000_0000u64;
    let srv_slab_va = 0x1_D100_0000u64;
    let uav_slab_va = 0x1_D200_0000u64;
    let placed_srv_slab_va = 0x1_D300_0000u64;
    let pure_ro_slab_va = 0x1_D400_0000u64;

    let cbv_slab = make_slab_buf(&*host, size);
    let srv_slab = make_slab_buf(&*host, size);
    let uav_slab = make_slab_buf(&*host, size);
    let placed_srv_slab = make_slab_buf(&*host, size);
    let pure_ro_slab = make_slab_buf(&*host, size);

    buffer_addrs.insert_uma_slab(cbv_slab_va, size, cbv_slab);
    buffer_addrs.insert_uma_slab(srv_slab_va, size, srv_slab);
    buffer_addrs.insert_uma_slab(uav_slab_va, size, uav_slab);
    buffer_addrs.insert_uma_slab(placed_srv_slab_va, size, placed_srv_slab);
    let _tok = buffer_addrs
        .insert_placed_extent(placed_srv_slab_va + 2048, 4096)
        .expect("placed srv extent");
    buffer_addrs.insert_uma_slab(pure_ro_slab_va, size, pure_ro_slab);

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 1,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 8,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 8,
        },
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(4);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 2; // ONLY param 2 is mutating
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
    }

    unsafe {
        cmd_set_compute_root_constant_buffer_view(cl.as_void_ptr(), 0, cbv_slab_va + 256);
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 1, srv_slab_va + 512);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 2, uav_slab_va + 1024);
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 3, placed_srv_slab_va + 2048);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }

    // ONLY the mutating UAV (`uav_slab`) is shadowed; read-only CBV/SRV UMA slabs stay unshadowed
    // (`#1054`) and read-only (`VA_ENTRY_FLAG_WRITE_PROTECTED`, `#1051`) in `shadow_safe` VA table.
    assert!(!shadow_arena.has_current_shadow(cbv_slab));
    assert!(!shadow_arena.has_current_shadow(srv_slab));
    assert!(shadow_arena.has_current_shadow(uav_slab));
    assert!(!shadow_arena.has_current_shadow(placed_srv_slab));
    cl.state.commit_pending_va_table_uploads();
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe VA snapshot");
    let uav_shadow_bda = shadow_arena.get(uav_slab).unwrap().chunks[0].shadow_bda;
    assert!(matches!(
        safe_snap.lookup_guest_va(uav_slab_va + 1024, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == uav_shadow_bda + 1024
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    for (va, buf) in [
        (cbv_slab_va + 256, cbv_slab),
        (srv_slab_va + 512, srv_slab),
        (placed_srv_slab_va + 2048, placed_srv_slab),
    ] {
        let off = va & 0xFFFF;
        let expected_bda = host.buffer_address(buf).unwrap() + off;
        assert!(matches!(
            safe_snap.lookup_guest_va(va, 4),
            VaLookupResult::Hit { host_bda, flags, .. }
                if host_bda == expected_bda
                    && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
        ));
    }

    // ONLY Loop 1's mutating UAV (`uav_slab`) is recorded for `bvh_validate`; read-only CBV/SRV
    // slabs are neither shadowed nor recorded (`#1050`, `#1054`).
    let arena_subs = shadow_arena.recorded_mutating_subranges();
    assert_eq!(arena_subs.len(), 1);
    assert_eq!(arena_subs[0].slab_id, uav_slab);
    assert_eq!(arena_subs[0].slab_offset, 1024);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.recorded_mutating_shadow_subranges.len(), 1);
        assert_eq!(rec.recorded_mutating_shadow_subranges[0].slab_id, uav_slab);
        assert_eq!(rec.recorded_mutating_shadow_subranges[0].slab_offset, 1024);
    }

    // Pure VA-translated mutating shader (`mutating_root_param_mask == 0`) with a read-only UMA SRV
    // and NO root-constant VA: keeps `pure_ro_slab` unshadowed and leaves mutating subranges empty.
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_va_translated = true;
        rec.recorded_mutating_shadow_subranges.clear();
    }
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 1, pure_ro_slab_va + 512);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(!shadow_arena.has_current_shadow(pure_ro_slab));
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(
            rec.recorded_mutating_shadow_subranges.is_empty(),
            "read-only SRV must never populate recorded_mutating_shadow_subranges"
        );
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table,
                ..
            } => {
                assert!(use_shadow_safe_va_table);
            }
            _ => panic!("expected Admit with shadow-safe VA table for read-only SRV"),
        }
    }
    // Arena-wide subranges remain strictly the 1 Loop 1 UAV (pure_ro_slab never added).
    assert_eq!(shadow_arena.recorded_mutating_subranges().len(), 1);
}

#[test]
fn try_query_shadowed_guest_va_resolves_sparse_aliases_eviction_and_contention() {
    if ran_alone(concat!(
        module_path!(),
        "::",
        "try_query_shadowed_guest_va_resolves_sparse_aliases_eviction_and_contention"
    )) {
        return;
    }
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let owner = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    );

    let backing_va = 0x1_E000_0000u64;
    let unshadowed_backing_va = 0x1_E100_0000u64;
    let dest_va = 0x1_E200_0000u64;
    let unshadowed_dest_va = 0x1_E300_0000u64;
    let slab_size = 131_072u64;
    let alias_len = 65_536u64;

    let slab_buf = make_slab_buf(&*host, slab_size);
    let unshadowed_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(backing_va, slab_size, slab_buf);
    buffer_addrs.insert_uma_slab(unshadowed_backing_va, slab_size, unshadowed_buf);
    buffer_addrs.apply_page_mapping_ops(&[
        crate::exports::XboxPageMappingOp::Map {
            dest_va,
            backing_va: backing_va + 4096,
            byte_len: alias_len,
        },
        crate::exports::XboxPageMappingOp::Map {
            dest_va: unshadowed_dest_va,
            backing_va: unshadowed_backing_va,
            byte_len: alias_len,
        },
    ]);

    // Direct non-blocking helper unit checks.
    assert_eq!(buffer_addrs.try_translate_lookup_va(0), Some(None));
    assert_eq!(
        buffer_addrs.try_translate_lookup_va(dest_va),
        Some(Some(backing_va + 4096))
    );
    assert_eq!(
        buffer_addrs.try_translate_lookup_va(dest_va + alias_len - 1),
        Some(Some(backing_va + 4096 + alias_len - 1))
    );
    assert_eq!(
        buffer_addrs.try_translate_lookup_va(dest_va + alias_len),
        Some(None)
    );

    // Before shadowing `slab_buf`, neither backing VA nor sparse alias is shadowed.
    assert_eq!(try_query_shadowed_guest_va(dest_va + 128), Some(false));

    // After shadowing `slab_buf`, both backing VA and sparse alias `dest_va` report `Some(true)`.
    let _ = owner.ensure_shadow(slab_buf).expect("ensure shadow");
    assert_eq!(try_query_shadowed_guest_va(backing_va + 4096), Some(true));
    assert_eq!(try_query_shadowed_guest_va(dest_va), Some(true));
    assert_eq!(
        try_query_shadowed_guest_va(dest_va + alias_len - 1),
        Some(true)
    );
    assert_eq!(try_query_shadowed_guest_va(dest_va - 1), Some(false));
    assert_eq!(
        try_query_shadowed_guest_va(dest_va + alias_len),
        Some(false)
    );
    // Sparse alias pointing into an unshadowed backing slab reports `Some(false)`.
    assert_eq!(
        try_query_shadowed_guest_va(unshadowed_dest_va + 128),
        Some(false)
    );

    // Contended `sparse_aliases` lock -> `try_translate_lookup_va` and `try_query_shadowed_guest_va`
    // return `None` cleanly without blocking, while direct backing-VA lookup still returns `Some(true)`.
    {
        let _write_guard = buffer_addrs.lock_sparse_aliases_write_for_test();
        assert_eq!(buffer_addrs.try_translate_lookup_va(dest_va + 128), None);
        assert_eq!(try_query_shadowed_guest_va(dest_va + 128), None);
        assert_eq!(try_query_shadowed_guest_va(backing_va + 4096), Some(true));
    }
    assert_eq!(try_query_shadowed_guest_va(dest_va + 128), Some(true));

    // Contended `ShadowArenaQueryState` mutex -> `try_query_shadowed_guest_va` returns `None` cleanly.
    {
        let _state_guard = owner.lock_query_state_for_test();
        assert_eq!(try_query_shadowed_guest_va(dest_va + 128), None);
        assert_eq!(try_query_shadowed_guest_va(backing_va + 4096), None);
    }
    assert_eq!(try_query_shadowed_guest_va(dest_va + 128), Some(true));

    // Unmapping the sparse alias clears `dest_va` while keeping `backing_va` shadowed.
    buffer_addrs.apply_page_mapping_ops(&[crate::exports::XboxPageMappingOp::Unmap {
        dest_va,
        byte_len: alias_len,
    }]);
    assert_eq!(try_query_shadowed_guest_va(dest_va + 128), Some(false));
    assert_eq!(try_query_shadowed_guest_va(backing_va + 4096), Some(true));

    // Re-mapping restores `Some(true)`, and evicting the backing slab returns `Some(false)`.
    buffer_addrs.apply_page_mapping_ops(&[crate::exports::XboxPageMappingOp::Map {
        dest_va,
        backing_va: backing_va + 4096,
        byte_len: alias_len,
    }]);
    assert_eq!(try_query_shadowed_guest_va(dest_va + 128), Some(true));
    buffer_addrs.remove_by_id(slab_buf);
    assert_eq!(try_query_shadowed_guest_va(dest_va + 128), Some(false));
    assert_eq!(try_query_shadowed_guest_va(backing_va + 4096), Some(false));
}

#[test]
fn shadow_arena_root_constant_64bit_va_scan_shadows_direct_and_sparse_alias_slabs() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let size = 65536u64;
    let direct_rc_slab_va = 0x2_1000_0000u64;
    let sparse_backing_va = 0x2_2000_0000u64;
    let sparse_dest_va = 0x2_3000_0000u64;
    let dev_va = 0x2_4000_0000u64;
    let ro_srv_slab_va = 0x2_5000_0000u64;
    let already_shadowed_va = 0x2_6000_0000u64;
    let ro_rc_slab_va = 0x2_7000_0000u64;
    let false_pos_slab_va = 0x2_7800_0000u64;

    let direct_rc_slab = make_slab_buf(&*host, size);
    let sparse_backing_slab = make_slab_buf(&*host, size);
    let dev_buf = make_slab_buf(&*host, size);
    let ro_srv_slab = make_slab_buf(&*host, size);
    let ro_srv_bda = host.buffer_address(ro_srv_slab).unwrap();
    let already_shadowed_slab = make_slab_buf(&*host, size);
    let ro_rc_slab = make_slab_buf(&*host, size);
    let ro_rc_bda = host.buffer_address(ro_rc_slab).unwrap();
    let false_pos_slab = make_slab_buf(&*host, size);

    buffer_addrs.insert_uma_slab(direct_rc_slab_va, size, direct_rc_slab);
    buffer_addrs.insert_uma_slab(sparse_backing_va, size, sparse_backing_slab);
    buffer_addrs.apply_page_mapping_ops(&[crate::exports::XboxPageMappingOp::Map {
        dest_va: sparse_dest_va,
        backing_va: sparse_backing_va,
        byte_len: size,
    }]);
    buffer_addrs.insert(dev_va, size, dev_buf); // non-UMA device buffer
    buffer_addrs.insert_uma_slab(ro_srv_slab_va, size, ro_srv_slab);
    buffer_addrs.insert_uma_slab(already_shadowed_va, size, already_shadowed_slab);
    buffer_addrs.insert_uma_slab(ro_rc_slab_va, size, ro_rc_slab);
    buffer_addrs.insert_uma_slab(false_pos_slab_va, size, false_pos_slab);

    // Pre-shadow `already_shadowed_slab` (simulating an earlier mutating pass) so we also verify
    // that read-only SRVs referencing an ALREADY-shadowed slab still transparently redirect!
    let pre_shadow = shadow_arena
        .ensure_shadow(already_shadowed_slab)
        .expect("pre-shadow");
    let pre_shadow_bda = pre_shadow.entry.chunks[0].shadow_bda;

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &cl.state.deferred_host_handle_reaper,
        &[
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 16,
            },
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 1,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 8,
            },
        ],
    );
    let root_params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 16,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 8,
        },
    ];
    // Proven mutating root-constant VA pairs (`#1058`):
    // - PC[0..2]: read-only input slab VA (`ro_rc_slab_va + 0x80`) — NOT in proven mutating pairs!
    // - PC[3..5] (ODD dword offset!): proven mutating VA into `direct_rc_slab_va + 0x120`
    // - PC[5..7]: false-positive adjacent scalars matching `false_pos_slab_va + 0x200` — NOT proven!
    // - PC[7..9]: proven mutating VA into `dev_va + 0x40` (non-UMA -> must NOT be shadowed!)
    // - PC[9..11]: proven mutating VA into `sparse_dest_va + 0x340` (`sparse_alias` -> shadows `sparse_backing_slab`!)
    // - PC[11..13]: duplicate proven mutating VA into `direct_rc_slab_va + 0x500` (deduplicated!)
    // - PC[13..15]: proven unmapped high VA `0x7_DEAD_0000` (ignored cleanly!)
    // - PC[15]: trailing scalar
    let proven_rc_pairs: Arc<[crate::pipeline::RootConstVaPair]> = Arc::from([
        crate::pipeline::RootConstVaPair {
            lo_param: 0,
            lo_dword: 3,
            hi_param: 0,
            hi_dword: 4,
        },
        crate::pipeline::RootConstVaPair {
            lo_param: 0,
            lo_dword: 7,
            hi_param: 0,
            hi_dword: 8,
        },
        crate::pipeline::RootConstVaPair {
            lo_param: 0,
            lo_dword: 9,
            hi_param: 0,
            hi_dword: 10,
        },
        crate::pipeline::RootConstVaPair {
            lo_param: 0,
            lo_dword: 11,
            hi_param: 0,
            hi_dword: 12,
        },
        crate::pipeline::RootConstVaPair {
            lo_param: 0,
            lo_dword: 13,
            hi_param: 0,
            hi_dword: 14,
        },
    ]);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(3);
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_root_const_va_pairs = Arc::clone(&proven_rc_pairs);
    }

    let ro_rc_target = ro_rc_slab_va + 0x80;
    let direct_target = direct_rc_slab_va + 0x120;
    let false_pos_target = false_pos_slab_va + 0x200;
    let direct_dup = direct_rc_slab_va + 0x500;
    let dev_target = dev_va + 0x40;
    let sparse_target = sparse_dest_va + 0x340;
    let unmapped_va = 0x7_DEAD_0000u64;
    let pc_words: [u32; 16] = [
        ro_rc_target as u32,
        (ro_rc_target >> 32) as u32,
        0x3F80_0000,
        direct_target as u32,
        (direct_target >> 32) as u32,
        false_pos_target as u32,
        (false_pos_target >> 32) as u32,
        dev_target as u32,
        (dev_target >> 32) as u32,
        sparse_target as u32,
        (sparse_target >> 32) as u32,
        direct_dup as u32,
        (direct_dup >> 32) as u32,
        unmapped_va as u32,
        (unmapped_va >> 32) as u32,
        42,
    ];
    unsafe {
        cmd_set_compute_root_32bit_constants(
            cl.as_void_ptr(),
            0,
            pc_words.len() as u32,
            pc_words.as_ptr().cast(),
            0,
        );
        // Also exercise single-word setter on an unrelated scalar word.
        cmd_set_compute_root_32bit_constant(cl.as_void_ptr(), 0, 0xDEAD, 15);
        // Bind read-only unshadowed SRV (param 1) and read-only already-shadowed SRV (param 2).
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 1, ro_srv_slab_va + 64);
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 2, already_shadowed_va + 128);
    }
    // Promote `[128..slab_size)` on `already_shadowed_slab` so SRV param 2 resolves to `pre_shadow_bda + 128`!
    shadow_arena.record_gpu_written_range(already_shadowed_slab, 0, size);

    // First verify `mutating_va_translated == false` does NOT trigger root-constant shadowing,
    // and empty proven pairs (`&[]`) NEVER trigger blind `words.windows(2)` shadowing (`#1058`)!
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                false,
                0,
                false,
                false,
                &proven_rc_pairs,
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table: false,
                ..
            }
        ));
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                false,
                0,
                false,
                true,
                &[],
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table: true,
                ..
            }
        ));
        // With `mutating_va_translated == true` and `proven_rc_pairs`, Phase 1 requests shadows
        // ONLY for `direct_rc_slab` and `sparse_backing_slab` (deduplicated!), NEVER `ro_rc_slab`,
        // `false_pos_slab`, `dev_buf`, or `ro_srv_slab`.
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &proven_rc_pairs,
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(ids, vec![direct_rc_slab, sparse_backing_slab]);
            }
            _ => panic!("expected NeedsShadows for direct + sparse_alias root-constant slabs"),
        }
    }

    // Dispatch: shadows ONLY proven mutating root-constant target slabs BEFORE syncing `shadow_safe` VA table.
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    assert!(shadow_arena.has_current_shadow(direct_rc_slab));
    assert!(shadow_arena.has_current_shadow(sparse_backing_slab));
    assert!(!shadow_arena.has_current_shadow(ro_rc_slab));
    assert!(!shadow_arena.has_current_shadow(false_pos_slab));
    assert!(!shadow_arena.has_current_shadow(dev_buf));
    assert!(!shadow_arena.has_current_shadow(ro_srv_slab));
    assert!(shadow_arena.has_current_shadow(already_shadowed_slab));

    // Verify root descriptors: unshadowed SRV (param 1) keeps original BDA, while already-shadowed
    // SRV (param 2) transparently redirects to `pre_shadow_bda + 128`!
    {
        let roots = test_host.root_descriptor_calls.lock().unwrap();
        let r1 = roots.iter().rfind(|r| r.parameter == 1).expect("ro srv");
        let r2 = roots
            .iter()
            .rfind(|r| r.parameter == 2)
            .expect("already shadowed srv");
        assert_eq!(r1.address, ro_srv_bda + 64);
        assert_eq!(r2.address, pre_shadow_bda + 128);
    }

    // Verify resulting `shadow_safe` VA table:
    // - `direct_target` and `sparse_target` resolve to shadow BDAs with `WRITE_PROTECTED` CLEARED!
    // - `ro_srv_slab_va` resolves to live `ro_srv_bda` with `WRITE_PROTECTED` SET (readable, write -> sink)!
    // - `already_shadowed_va` resolves to `pre_shadow_bda` with `WRITE_PROTECTED` CLEARED!
    cl.state.commit_pending_va_table_uploads();
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe VA snapshot");
    let direct_shadow_bda = shadow_arena.get(direct_rc_slab).unwrap().chunks[0].shadow_bda;
    let sparse_shadow_bda = shadow_arena.get(sparse_backing_slab).unwrap().chunks[0].shadow_bda;

    assert!(matches!(
        safe_snap.lookup_guest_va(direct_target, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == direct_shadow_bda + 0x120
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert_eq!(
        safe_snap
            .lookup_or_sentinel(direct_target, 4, true, 0x5000_0000, 0x6000_0000)
            .0,
        direct_shadow_bda + 0x120
    );
    assert!(matches!(
        safe_snap.lookup_guest_va(sparse_target, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == sparse_shadow_bda + 0x340
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert_eq!(
        safe_snap
            .lookup_or_sentinel(sparse_target, 4, true, 0x5000_0000, 0x6000_0000)
            .0,
        sparse_shadow_bda + 0x340
    );
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_srv_slab_va + 64, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == ro_srv_bda + 64
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(
        safe_snap
            .lookup_or_sentinel(ro_srv_slab_va + 64, 4, false, 0x5000_0000, 0x6000_0000)
            .1
    );
    assert!(
        !safe_snap
            .lookup_or_sentinel(ro_srv_slab_va + 64, 4, true, 0x5000_0000, 0x6000_0000)
            .1
    );
    assert!(matches!(
        safe_snap.lookup_guest_va(already_shadowed_va + 128, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == pre_shadow_bda + 128
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    // Read-only root-constant VA slab stays unshadowed (live BDA) and write-protected!
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_rc_target, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == ro_rc_bda + 0x80
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
}

#[test]
fn shadow_arena_set_pipeline_state_wires_spirv_proven_rc_va_pairs_and_clears_on_reset() {
    use crate::cmdlist::draws::cmd_set_pipeline_state;
    use crate::pipeline::{
        ComputePipelineTemplate, ComputeSpirvMeta, RootConstVaPair,
        new_compute_pipeline_with_shared_template,
    };

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    // Build a minimal compute SPIR-V module with:
    // - param 0 = Constants(4 dwords): PC[0,1] -> F_va(..., true), PC[2,3] -> F_va(..., false)
    // - private VA-table header at PC[4..12]
    let mut words: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 0, 60, 0];
    let mut emit = |op: u32, ops: &[u32]| {
        words.push((((ops.len() + 1) as u32) << 16) | (op & 0xFFFF));
        words.extend_from_slice(ops);
    };
    emit(17, &[1]); // OpCapability Shader
    emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    emit(15, &[5, 20, 0x6E69_616D, 0]); // OpEntryPoint GLCompute %20 "main"
    emit(19, &[1]); // void
    emit(20, &[2]); // bool
    emit(21, &[3, 32, 0]); // u32
    emit(23, &[4, 3, 2]); // uvec2
    emit(30, &[5, 4, 2]); // { uvec2, bool }
    emit(33, &[6, 5, 4, 3, 2]); // fn(uvec2, u32, bool) -> { uvec2, bool }
    emit(33, &[7, 1]); // fn() -> void
    emit(30, &[8, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]); // RootBlock: 4 guest + 8 VA
    emit(32, &[9, 9, 8]); // ptr PushConstant RootBlock
    emit(32, &[10, 9, 3]); // ptr PushConstant u32
    emit(59, &[9, 11, 9]); // %11 = OpVariable PushConstant
    emit(42, &[2, 12]); // false
    emit(41, &[2, 13]); // true
    emit(43, &[3, 14, 0]); // 0
    emit(43, &[3, 15, 1]); // 1
    emit(43, &[3, 16, 2]); // 2
    emit(43, &[3, 17, 3]); // 3
    emit(43, &[3, 18, 4]); // 4
    emit(43, &[3, 19, 16]); // 16 (VA_ENTRY_FLAG_WRITE_PROTECTED)
    // VA helper %21(uvec2, u32, bool) -> { uvec2, bool }
    emit(54, &[5, 21, 2, 6]);
    emit(55, &[4, 22]);
    emit(55, &[3, 23]);
    emit(55, &[2, 24]);
    emit(248, &[25]);
    emit(65, &[10, 26, 11, 18]); // AC(pc, 4)
    emit(61, &[3, 27, 26]);
    emit(199, &[3, 28, 27, 19]); // & 16
    emit(80, &[5, 29, 22, 24]);
    emit(254, &[29]);
    emit(56, &[]);
    // main %20()
    emit(54, &[1, 20, 0, 7]);
    emit(248, &[30]);
    emit(65, &[10, 31, 11, 14]); // PC[0]
    emit(65, &[10, 32, 11, 15]); // PC[1]
    emit(61, &[3, 33, 31]);
    emit(61, &[3, 34, 32]);
    emit(80, &[4, 35, 33, 34]);
    emit(57, &[5, 36, 21, 35, 18, 13]); // F_va(PC[0,1], 4, true)
    emit(65, &[10, 37, 11, 16]); // PC[2]
    emit(65, &[10, 38, 11, 17]); // PC[3]
    emit(61, &[3, 39, 37]);
    emit(61, &[3, 40, 38]);
    emit(80, &[4, 41, 39, 40]);
    emit(57, &[5, 42, 21, 41, 18, 12]); // F_va(PC[2,3], 4, false)
    emit(253, &[]);
    emit(56, &[]);

    let rs_desc = gantry_host_api::pipeline::RootSignatureDesc::new(&[
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 8,
        },
    ]);
    let rs_id = host.create_root_signature(&rs_desc).expect("root sig");
    let rs_owner = Arc::new(OwnedRootSignature::new(
        Arc::clone(&host),
        rs_id,
        Arc::clone(&cl.state.deferred_host_handle_reaper),
    ));
    let root_params = vec![RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }];
    let meta = ComputeSpirvMeta {
        uses_va_translated_bda: true,
        va_table_root_param: Some(1),
        mutating_unknown_root: false,
        mutating_va_translated: true,
        ..ComputeSpirvMeta::default()
    };
    let tmpl = Arc::new(ComputePipelineTemplate::new(
        rs_id,
        Arc::new(words),
        None,
        None,
        Some(Arc::clone(&rs_owner)),
    ));
    let pso = new_compute_pipeline_with_shared_template(
        Arc::clone(&host),
        tmpl,
        root_params.clone(),
        meta,
    );
    let expected = [RootConstVaPair {
        lo_param: 0,
        lo_dword: 0,
        hi_param: 0,
        hi_dword: 1,
    }];
    assert_eq!(
        pso.state.compute_mutating_root_const_va_pairs().as_ref(),
        &expected
    );

    let size = 65536u64;
    let wr_va = 0x2_C000_0000u64;
    let ro_va = 0x2_D000_0000u64;
    let wr_slab = make_slab_buf(&*host, size);
    let ro_slab = make_slab_buf(&*host, size);
    buffer_addrs.insert_uma_slab(wr_va, size, wr_slab);
    buffer_addrs.insert_uma_slab(ro_va, size, ro_slab);

    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.compute_pso_mutating_root_const_va_pairs.as_ref(),
            &expected
        );
        rec.compute_root.params = root_params;
    }

    let consts = [
        (wr_va + 0x40) as u32,
        ((wr_va + 0x40) >> 32) as u32,
        (ro_va + 0x40) as u32,
        ((ro_va + 0x40) >> 32) as u32,
    ];
    unsafe {
        cmd_set_compute_root_32bit_constants(
            cl.as_void_ptr(),
            0,
            consts.len() as u32,
            consts.as_ptr().cast(),
            0,
        );
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(shadow_arena.has_current_shadow(wr_slab));
    assert!(!shadow_arena.has_current_shadow(ro_slab));

    // ClearState clears `compute_pso_mutating_root_const_va_pairs`.
    unsafe {
        crate::cmdlist::cmd_clear_state(cl.as_void_ptr(), std::ptr::null_mut());
    }
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .compute_pso_mutating_root_const_va_pairs
            .is_empty()
    );
}

#[test]
fn shadow_arena_copy_buffer_region_copy_resource_and_replay_routing() {
    use crate::cmdlist::copy::{cmd_copy_buffer_region, cmd_copy_resource};
    use crate::resource::{ResourceHandle, UploadTracker, new_resource_with_aliased_host_import};
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let chunk_cap = 32 * 1024u64;
    let slab_size = 80 * 1024u64; // 3 chunks: 32K, 32K, 16K
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(chunk_cap);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_a_va = 0x2_8000_0000u64;
    let slab_b_va = 0x2_9000_0000u64;
    let raw_va = 0x2_A000_0000u64;
    let raw2_va = 0x2_B000_0000u64;

    let slab_a_buf = make_slab_buf(&*host, slab_size);
    let slab_b_buf = make_slab_buf(&*host, slab_size);
    let raw_buf = make_slab_buf(&*host, slab_size);
    let raw2_buf = make_slab_buf(&*host, slab_size);

    buffer_addrs.insert_uma_slab(slab_a_va, slab_size, slab_a_buf);
    buffer_addrs.insert_uma_slab(slab_b_va, slab_size, slab_b_buf);
    buffer_addrs.insert(raw_va, slab_size, raw_buf);
    buffer_addrs.insert(raw2_va, slab_size, raw2_buf);

    let shadow_a = shadow_arena
        .ensure_shadow(slab_a_buf)
        .expect("shadow slab_a")
        .entry;
    let shadow_b = shadow_arena
        .ensure_shadow(slab_b_buf)
        .expect("shadow slab_b")
        .entry;
    assert_eq!(shadow_a.chunks.len(), 3);
    assert_eq!(shadow_b.chunks.len(), 3);

    let tracker = Arc::new(UploadTracker::default());
    let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
    let make_buf_res = |buf_id: BufferId, host_off: u64, width: u64, va: u64| {
        let desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        new_resource_with_aliased_host_import(
            Arc::clone(&host),
            ResourceHandle::Buffer(buf_id),
            host_off,
            desc,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            va,
            &tracker,
            va as usize,
            Arc::clone(&owner),
        )
    };

    let slab_a_res = make_buf_res(slab_a_buf, 0, slab_size, slab_a_va);
    let slab_b_res = make_buf_res(slab_b_buf, 0, slab_size, slab_b_va);
    let raw_res = make_buf_res(raw_buf, 0, slab_size, raw_va);
    let raw2_res = make_buf_res(raw2_buf, 0, slab_size, raw2_va);
    let placed_a_res = make_buf_res(slab_a_buf, 28 * 1024, 12 * 1024, slab_a_va + 28 * 1024);
    let placed_raw_res = make_buf_res(raw_buf, 4096, 12 * 1024, raw_va + 4096);

    // 1. Default `Off` mode: zero redirection even when shadow entries exist.
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    test_host.captured_buffer_copies.lock().unwrap().clear();
    unsafe {
        cmd_copy_buffer_region(
            cl.as_void_ptr(),
            slab_a_res.as_void_ptr(),
            1024,
            raw_res.as_void_ptr(),
            2048,
            4096,
        );
    }
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src.buffer, raw_buf);
        assert_eq!(copies[0].dst_buffer, slab_a_buf);
    }

    // Switch to `ShadowArena` mode.
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    // 2. Unshadowed -> unshadowed fast path stays a single direct copy.
    test_host.captured_buffer_copies.lock().unwrap().clear();
    unsafe {
        cmd_copy_buffer_region(
            cl.as_void_ptr(),
            raw2_res.as_void_ptr(),
            512,
            raw_res.as_void_ptr(),
            256,
            8192,
        );
    }
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src.buffer, raw_buf);
        assert_eq!(copies[0].src.offset, 256);
        assert_eq!(copies[0].dst_buffer, raw2_buf);
        assert_eq!(copies[0].dst_offset, 512);
        assert_eq!(copies[0].src.size, 8192);
    }

    // 3. Raw -> shadowed slab crossing ALL 3 chunks (offset 24K, len 48K -> 8K in c0, 32K in c1, 8K in c2).
    test_host.captured_buffer_copies.lock().unwrap().clear();
    unsafe {
        cmd_copy_buffer_region(
            cl.as_void_ptr(),
            slab_a_res.as_void_ptr(),
            24 * 1024,
            raw_res.as_void_ptr(),
            1024,
            48 * 1024,
        );
    }
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 3);
        assert_eq!(copies[0].src.buffer, raw_buf);
        assert_eq!(copies[0].src.offset, 1024);
        assert_eq!(copies[0].src.size, 8 * 1024);
        assert_eq!(copies[0].dst_buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[0].dst_offset, 24 * 1024);

        assert_eq!(copies[1].src.buffer, raw_buf);
        assert_eq!(copies[1].src.offset, 1024 + 8 * 1024);
        assert_eq!(copies[1].src.size, 32 * 1024);
        assert_eq!(copies[1].dst_buffer, shadow_a.chunks[1].buffer_id);
        assert_eq!(copies[1].dst_offset, 0);

        assert_eq!(copies[2].src.buffer, raw_buf);
        assert_eq!(copies[2].src.offset, 1024 + 40 * 1024);
        assert_eq!(copies[2].src.size, 8 * 1024);
        assert_eq!(copies[2].dst_buffer, shadow_a.chunks[2].buffer_id);
        assert_eq!(copies[2].dst_offset, 0);
    }

    // 4. Shadowed slab -> raw buffer crossing chunk 0 -> chunk 1 boundary (offset 28K, len 12K).
    test_host.captured_buffer_copies.lock().unwrap().clear();
    unsafe {
        cmd_copy_buffer_region(
            cl.as_void_ptr(),
            raw_res.as_void_ptr(),
            4096,
            slab_a_res.as_void_ptr(),
            28 * 1024,
            12 * 1024,
        );
    }
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[0].src.buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[0].src.offset, 28 * 1024);
        assert_eq!(copies[0].src.size, 4 * 1024);
        assert_eq!(copies[0].dst_buffer, raw_buf);
        assert_eq!(copies[0].dst_offset, 4096);

        assert_eq!(copies[1].src.buffer, shadow_a.chunks[1].buffer_id);
        assert_eq!(copies[1].src.offset, 0);
        assert_eq!(copies[1].src.size, 8 * 1024);
        assert_eq!(copies[1].dst_buffer, raw_buf);
        assert_eq!(copies[1].dst_offset, 4096 + 4 * 1024);
    }

    // 5. Shadowed slab -> shadowed slab with mismatched chunk alignments:
    //    Mark `[16K..56K)` GPU-written on `slab_a` (for `#1060` interval-gated `src` redirection;
    //    mixed CPU/GPU interval splitting is tested in dedicated `#1060` tests below).
    //    src = slab_a[16K .. 56K) (splits at 32K -> 16K in c0, 24K in c1)
    //    dst = slab_b[24K .. 64K) (splits at 32K -> 8K in c0, 32K in c1)
    //    Combined spans: 8K (a.c0->b.c0), 8K (a.c0->b.c1), 24K (a.c1->b.c1)!
    shadow_arena.record_gpu_written_range(slab_a_buf, 16 * 1024, 40 * 1024);
    test_host.captured_buffer_copies.lock().unwrap().clear();
    unsafe {
        cmd_copy_buffer_region(
            cl.as_void_ptr(),
            slab_b_res.as_void_ptr(),
            24 * 1024,
            slab_a_res.as_void_ptr(),
            16 * 1024,
            40 * 1024,
        );
    }
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 3);
        assert_eq!(copies[0].src.buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[0].src.offset, 16 * 1024);
        assert_eq!(copies[0].src.size, 8 * 1024);
        assert_eq!(copies[0].dst_buffer, shadow_b.chunks[0].buffer_id);
        assert_eq!(copies[0].dst_offset, 24 * 1024);

        assert_eq!(copies[1].src.buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[1].src.offset, 24 * 1024);
        assert_eq!(copies[1].src.size, 8 * 1024);
        assert_eq!(copies[1].dst_buffer, shadow_b.chunks[1].buffer_id);
        assert_eq!(copies[1].dst_offset, 0);

        assert_eq!(copies[2].src.buffer, shadow_a.chunks[1].buffer_id);
        assert_eq!(copies[2].src.offset, 0);
        assert_eq!(copies[2].src.size, 24 * 1024);
        assert_eq!(copies[2].dst_buffer, shadow_b.chunks[1].buffer_id);
        assert_eq!(copies[2].dst_offset, 8 * 1024);
    }

    // 6. Buffer-to-buffer `cmd_copy_resource` (placed subresource on shadowed `slab_a` -> `placed_raw_res`
    //    and `placed_raw_res` -> `placed_a_res`, crossing chunk 0 -> chunk 1!).
    test_host.captured_buffer_copies.lock().unwrap().clear();
    unsafe {
        cmd_copy_resource(
            cl.as_void_ptr(),
            placed_raw_res.as_void_ptr(),
            placed_a_res.as_void_ptr(),
        );
        cmd_copy_resource(
            cl.as_void_ptr(),
            placed_a_res.as_void_ptr(),
            placed_raw_res.as_void_ptr(),
        );
    }
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 4);
        // CopyResource 1: shadow_a[28K..40K] -> raw[4K..16K]
        assert_eq!(copies[0].src.buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[0].src.offset, 28 * 1024);
        assert_eq!(copies[0].src.size, 4 * 1024);
        assert_eq!(copies[0].dst_buffer, raw_buf);
        assert_eq!(copies[0].dst_offset, 4096);
        assert_eq!(copies[1].src.buffer, shadow_a.chunks[1].buffer_id);
        assert_eq!(copies[1].src.offset, 0);
        assert_eq!(copies[1].src.size, 8 * 1024);
        assert_eq!(copies[1].dst_buffer, raw_buf);
        assert_eq!(copies[1].dst_offset, 4096 + 4 * 1024);
        // CopyResource 2: raw[4K..16K] -> shadow_a[28K..40K]
        assert_eq!(copies[2].src.buffer, raw_buf);
        assert_eq!(copies[2].src.offset, 4096);
        assert_eq!(copies[2].src.size, 4 * 1024);
        assert_eq!(copies[2].dst_buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[2].dst_offset, 28 * 1024);
        assert_eq!(copies[3].src.buffer, raw_buf);
        assert_eq!(copies[3].src.offset, 4096 + 4 * 1024);
        assert_eq!(copies[3].src.size, 8 * 1024);
        assert_eq!(copies[3].dst_buffer, shadow_a.chunks[1].buffer_id);
        assert_eq!(copies[3].dst_offset, 0);
    }

    // 7. Out-of-range copy against a shadowed slab fails closed (`GpuError::OutOfRange`).
    assert_eq!(
        shadow_arena.plan_shadow_aware_buffer_copies(
            slab_a_buf,
            slab_size - 1024,
            raw_buf,
            0,
            2048,
        ),
        Err(GpuError::OutOfRange)
    );

    // 8. Replay materialization (`replay_ops_with_boundary_and_va`) resolves `ReplayOp::CopyBuffer`
    //    against live shadow chunks, and falls back to the raw buffer cleanly after eviction!
    let orig_copy = gantry_host_api::command::BufferCopy::new(
        gantry_host_api::command::BufferRange::new(slab_a_buf, 28 * 1024, 12 * 1024),
        raw_buf,
        0,
    );
    test_host.captured_buffer_copies.lock().unwrap().clear();
    let replay_cl = host.create_command_list(CommandListKind::Graphics).unwrap();
    replay_ops_with_boundary_and_va(
        &*host,
        replay_cl,
        CommandListKind::Graphics,
        &[ReplayOp::CopyBuffer(orig_copy)],
        &mut None,
        None,
        None,
        Some(shadow_arena.as_ref()),
        true,
        true,
    )
    .expect("replay shadow copy ok");
    host.destroy_command_list(replay_cl);
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[0].src.buffer, shadow_a.chunks[0].buffer_id);
        assert_eq!(copies[1].src.buffer, shadow_a.chunks[1].buffer_id);
    }

    assert!(shadow_arena.evict_shadow(slab_a_buf));
    test_host.captured_buffer_copies.lock().unwrap().clear();
    let replay_cl2 = host.create_command_list(CommandListKind::Graphics).unwrap();
    replay_ops_with_boundary_and_va(
        &*host,
        replay_cl2,
        CommandListKind::Graphics,
        &[ReplayOp::CopyBuffer(orig_copy)],
        &mut None,
        None,
        None,
        Some(shadow_arena.as_ref()),
        true,
        true,
    )
    .expect("replay after eviction ok");
    host.destroy_command_list(replay_cl2);
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0], orig_copy);
    }
}

#[test]
fn shadow_arena_interval_gated_src_copy_mixed_cpu_gpu_and_straddling_splits() {
    use crate::cmdlist::shadow_arena::{MAX_WRITTEN_INTERVALS, emit_shadow_aware_buffer_copy};
    use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let chunk_cap = 32 * 1024u64;
    let slab_size = 80 * 1024u64; // 3 chunks: [0..32K), [32K..64K), [64K..80K)
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, _rt_control, _cl) =
        setup_shadow_harness(chunk_cap);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_va = 0x3_0000_0000u64;
    let raw_va = 0x3_1000_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let raw_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    buffer_addrs.insert(raw_va, slab_size, raw_buf);

    let shadow = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    assert_eq!(shadow.chunks.len(), 3);
    assert!(shadow.written_intervals_snapshot().is_empty());

    // Record GPU-written subrange [0x1000..0x2000), leaving [0x4000..0x5000) CPU-written.
    shadow_arena.record_gpu_written_range(slab_buf, 0x1000, 0x1000);
    assert_eq!(shadow.written_intervals_snapshot(), vec![(0x1000, 0x2000)]);

    // 1. Copy FROM CPU-written subrange [0x4000..0x5000) -> fast-path live guest `slab_buf`
    //    (NOT stale shadow!) with ZERO barriers.
    let plan_cpu = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0x4000, raw_buf, 0, 0x1000)
        .expect("plan cpu");
    assert!(!plan_cpu.src_shadowed);
    assert!(!plan_cpu.dst_shadowed);
    assert_eq!(
        plan_cpu.copies,
        vec![BufferCopy::new(
            BufferRange::new(slab_buf, 0x4000, 0x1000),
            raw_buf,
            0,
        )]
    );

    let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cmd).unwrap();
    test_host.captured_buffer_copies.lock().unwrap().clear();
    test_host.captured_barriers.lock().unwrap().clear();
    emit_shadow_aware_buffer_copy(
        &*host,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab_buf, 0x4000, 0x1000), raw_buf, 0),
        Some(shadow_arena.as_ref()),
        true,
    )
    .expect("emit cpu copy");
    assert!(test_host.captured_barriers.lock().unwrap().is_empty());
    assert_eq!(
        test_host.captured_buffer_copies.lock().unwrap().as_slice(),
        &[BufferCopy::new(
            BufferRange::new(slab_buf, 0x4000, 0x1000),
            raw_buf,
            0,
        )]
    );

    // 2. Copy FROM GPU-written subrange [0x1000..0x2000) -> reads `S_shadow` chunk 0!
    let plan_gpu = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0x1000, raw_buf, 0x200, 0x1000)
        .expect("plan gpu");
    assert!(plan_gpu.src_shadowed);
    assert!(!plan_gpu.dst_shadowed);
    assert_eq!(
        plan_gpu.copies,
        vec![BufferCopy::new(
            BufferRange::new(shadow.chunks[0].buffer_id, 0x1000, 0x1000),
            raw_buf,
            0x200,
        )]
    );

    // 3. Straddling copy [0x1800..0x4800) splits cleanly into:
    //    - [0x1800..0x2000) from shadow chunk 0 (0x800 bytes)
    //    - [0x2000..0x4800) from live guest `slab_buf` (0x2800 bytes)
    //    AND pre-copy per-buffer barriers ONLY cover `shadow.chunks[0].buffer_id`, NEVER `slab_buf`!
    test_host.captured_buffer_copies.lock().unwrap().clear();
    test_host.captured_barriers.lock().unwrap().clear();
    emit_shadow_aware_buffer_copy(
        &*host,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab_buf, 0x1800, 0x3000), raw_buf, 0x100),
        Some(shadow_arena.as_ref()),
        true,
    )
    .expect("emit straddling copy");
    {
        let copies = test_host.captured_buffer_copies.lock().unwrap();
        assert_eq!(
            copies.as_slice(),
            &[
                BufferCopy::new(
                    BufferRange::new(shadow.chunks[0].buffer_id, 0x1800, 0x800),
                    raw_buf,
                    0x100,
                ),
                BufferCopy::new(BufferRange::new(slab_buf, 0x2000, 0x2800), raw_buf, 0x900,),
            ]
        );
        let barriers = test_host.captured_barriers.lock().unwrap();
        assert_eq!(
            barriers.as_slice(),
            &[Barrier::buffer(
                shadow.chunks[0].buffer_id,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            )]
        );
    }

    // 4. Straddling BOTH interval boundaries AND chunk boundary (28K..36K GPU-written, copy 24K..40K):
    //    -> [24K..28K) live guest, [28K..32K) c0, [32K..36K) c1, [36K..40K) live guest!
    shadow_arena.record_gpu_written_range(slab_buf, 28 * 1024, 8 * 1024);
    let plan_chunk = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 24 * 1024, raw_buf, 0, 16 * 1024)
        .expect("plan chunk straddle");
    assert!(plan_chunk.src_shadowed);
    assert_eq!(
        plan_chunk.copies,
        vec![
            BufferCopy::new(BufferRange::new(slab_buf, 24 * 1024, 4 * 1024), raw_buf, 0),
            BufferCopy::new(
                BufferRange::new(shadow.chunks[0].buffer_id, 28 * 1024, 4 * 1024),
                raw_buf,
                4 * 1024,
            ),
            BufferCopy::new(
                BufferRange::new(shadow.chunks[1].buffer_id, 0, 4 * 1024),
                raw_buf,
                8 * 1024,
            ),
            BufferCopy::new(
                BufferRange::new(slab_buf, 36 * 1024, 4 * 1024),
                raw_buf,
                12 * 1024,
            ),
        ]
    );

    // 5. `dst`-redirected copy marks [0x6000..0x6800) GPU-written so subsequent copy FROM it reads shadow!
    emit_shadow_aware_buffer_copy(
        &*host,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(raw_buf, 0, 0x800), slab_buf, 0x6000),
        Some(shadow_arena.as_ref()),
        true,
    )
    .expect("emit dst copy");
    let plan_after_dst = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0x6000, raw_buf, 0, 0x800)
        .expect("plan after dst");
    assert!(plan_after_dst.src_shadowed);
    assert_eq!(
        plan_after_dst.copies,
        vec![BufferCopy::new(
            BufferRange::new(shadow.chunks[0].buffer_id, 0x6000, 0x800),
            raw_buf,
            0,
        )]
    );

    // 6. Coalescing + defensive `MAX_WRITTEN_INTERVALS` cap keeps memory O(1) bounded.
    let big_slab = make_slab_buf(&*host, 1024 * 1024);
    buffer_addrs.insert_uma_slab(0x3_2000_0000, 1024 * 1024, big_slab);
    let big_shadow = shadow_arena
        .ensure_shadow(big_slab)
        .expect("big shadow")
        .entry;
    for i in 0..(MAX_WRITTEN_INTERVALS as u64 + 16) {
        big_shadow.record_written_range(i * 16, 8);
    }
    assert_eq!(
        big_shadow.written_intervals_snapshot().len(),
        MAX_WRITTEN_INTERVALS
    );

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_loop1_bounded_vs_unclamped_and_loop2_rc_va_written_intervals() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let slab_size = 64 * 1024u64;
    let unclamped_va = 0x3_4000_0000u64;
    let placed_va = 0x3_5000_0000u64;
    let rc_va = 0x3_6000_0000u64;
    let raw_va = 0x3_7000_0000u64;

    let unclamped_slab = make_slab_buf(&*host, slab_size);
    let placed_slab = make_slab_buf(&*host, slab_size);
    let rc_slab = make_slab_buf(&*host, slab_size);
    let raw_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(unclamped_va, slab_size, unclamped_slab);
    buffer_addrs.insert_uma_slab(placed_va, slab_size, placed_slab);
    buffer_addrs.insert_uma_slab(rc_va, slab_size, rc_slab);
    buffer_addrs.insert(raw_va, slab_size, raw_buf);
    // Register a bounded placed buffer at `placed_va + 0x2000` (size 0x1000).
    let _tok = buffer_addrs
        .insert_placed_extent(placed_va + 0x2000, 0x1000)
        .expect("placed extent");

    let host_params = [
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
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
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
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(3);
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = (1u64 << 0) | (1u64 << 1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_root_const_va_pairs =
            Arc::from([crate::pipeline::RootConstVaPair {
                lo_param: 2,
                lo_dword: 0,
                hi_param: 2,
                hi_dword: 1,
            }]);
    }

    let rc_target = rc_va + 0x3000;
    let rc_words = [rc_target as u32, (rc_target >> 32) as u32];
    unsafe {
        // Param 0: unclamped raw UMA descriptor at offset 0x1000 (must NOT mark whole coarse tail!).
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, unclamped_va + 0x1000);
        // Param 1: bounded placed buffer at offset 0x2000, size 0x1000 (MUST mark [0x2000..0x3000)!).
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, placed_va + 0x2000);
        // Param 2: proven mutating root-constant VA at `rc_va + 0x3000` (MUST mark [0x3000..0x3100)!).
        cmd_set_compute_root_32bit_constants(cl.as_void_ptr(), 2, 2, rc_words.as_ptr().cast(), 0);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }

    // 1. Unclamped Loop-1 descriptor promotes `[0x1000..slab_size)` while leaving `[0x0..0x1000)`
    //    live in guest memory!
    let unclamped_entry = shadow_arena
        .get(unclamped_slab)
        .expect("unclamped shadowed");
    assert_eq!(
        unclamped_entry.written_intervals_snapshot(),
        vec![(0x1000, slab_size)]
    );
    let plan_unclamped_guest = shadow_arena
        .plan_shadow_aware_buffer_copies(unclamped_slab, 0x0, raw_buf, 0, 0x1000)
        .expect("plan unclamped guest");
    assert!(!plan_unclamped_guest.src_shadowed);
    assert_eq!(plan_unclamped_guest.copies[0].src.buffer, unclamped_slab);

    // 2. Bounded Loop-1 descriptor DID mark [0x2000..0x3000) GPU-written!
    let placed_entry = shadow_arena.get(placed_slab).expect("placed shadowed");
    assert_eq!(
        placed_entry.written_intervals_snapshot(),
        vec![(0x2000, 0x3000)]
    );
    let plan_inside = shadow_arena
        .plan_shadow_aware_buffer_copies(placed_slab, 0x2000, raw_buf, 0, 0x1000)
        .expect("plan inside placed");
    assert!(plan_inside.src_shadowed);
    assert_eq!(
        plan_inside.copies[0].src.buffer,
        placed_entry.chunks[0].buffer_id
    );
    let plan_outside = shadow_arena
        .plan_shadow_aware_buffer_copies(placed_slab, 0x4000, raw_buf, 0, 0x1000)
        .expect("plan outside placed");
    assert!(!plan_outside.src_shadowed);
    assert_eq!(plan_outside.copies[0].src.buffer, placed_slab);

    // 3. Loop-2 proven root-constant VA write promoted `[0x3000..slab_size)` while leaving
    //    earlier guest range `[0x0..0x3000)` on live guest RAM!
    let rc_entry = shadow_arena.get(rc_slab).expect("rc shadowed");
    assert_eq!(
        rc_entry.written_intervals_snapshot(),
        vec![(0x3000, slab_size)]
    );
    let plan_rc_hit = shadow_arena
        .plan_shadow_aware_buffer_copies(rc_slab, 0x3000, raw_buf, 0, 0x100)
        .expect("plan rc hit");
    assert!(plan_rc_hit.src_shadowed);
    let plan_rc_miss = shadow_arena
        .plan_shadow_aware_buffer_copies(rc_slab, 0x1000, raw_buf, 0, 0x100)
        .expect("plan rc miss");
    assert!(!plan_rc_miss.src_shadowed);
}

#[test]
fn shadow_arena_indirect_va_task_buffer_discovery_and_safety() {
    use crate::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use crate::pipeline::IndirectVaRootDesc;

    struct DenyAllPinner;
    impl GuestMemoryPinner for DenyAllPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            None
        }
    }
    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct CountingAllowPinner {
        pins: std::sync::atomic::AtomicUsize,
    }
    impl GuestMemoryPinner for CountingAllowPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pins.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(Box::new(DummyPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024));
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    // Allocate a real host-backed task buffer containing 4 x 40-byte tasks (160 bytes).
    let mut task_mem = Box::new([0u8; 4 * 40]);
    let task_base_addr = task_mem.as_ptr() as usize;
    let task_base_va = task_base_addr as u64;
    let task_len = task_mem.len();

    let slab_size = 64 * 1024u64;
    let dst_a_va = 0x3_8000_0000u64;
    let dst_b_backing_va = 0x3_9000_0000u64;
    let dst_b_sparse_va = 0x3_A000_0000u64;
    let non_uma_va = 0x3_B000_0000u64;
    let beyond_max_va = 0x3_C000_0000u64;

    let task_buf = make_slab_buf(&*host, task_len as u64);
    let dst_a_slab = make_slab_buf(&*host, slab_size);
    let dst_b_slab = make_slab_buf(&*host, slab_size);
    let non_uma_buf = make_slab_buf(&*host, slab_size);
    let beyond_max_slab = make_slab_buf(&*host, slab_size);

    buffer_addrs.insert_uma_slab(task_base_va, task_len as u64, task_buf);
    buffer_addrs.insert_uma_slab(dst_a_va, slab_size, dst_a_slab);
    buffer_addrs.insert_uma_slab(dst_b_backing_va, slab_size, dst_b_slab);
    buffer_addrs.apply_page_mapping_ops(&[crate::XboxPageMappingOp::Map {
        dest_va: dst_b_sparse_va,
        backing_va: dst_b_backing_va,
        byte_len: slab_size,
    }]);
    buffer_addrs.insert(non_uma_va, slab_size, non_uma_buf);
    buffer_addrs.insert_uma_slab(beyond_max_va, slab_size, beyond_max_slab);

    // Populate task 0 (+0 -> dst_a_va+0x100, +8 -> dst_b_sparse_va+0x200),
    // task 1 (+0 -> non_uma_va+0x40, +8 -> 0),
    // task 2 (+0 -> beyond_max_va+0x80) — outside gx*workgroup_size=2 tasks!
    task_mem[0..8].copy_from_slice(&(dst_a_va + 0x100).to_le_bytes());
    task_mem[8..16].copy_from_slice(&(dst_b_sparse_va + 0x200).to_le_bytes());
    task_mem[40..48].copy_from_slice(&(non_uma_va + 0x40).to_le_bytes());
    task_mem[48..56].copy_from_slice(&0u64.to_le_bytes());
    task_mem[80..88].copy_from_slice(&(beyond_max_va + 0x80).to_le_bytes());

    let va_query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr >= task_base_addr && addr < task_base_addr + task_len {
            Some(GuestVirtualAllocation {
                allocation_base: task_base_addr,
                allocation_size: task_len,
                region_base: task_base_addr,
                region_size: task_len,
                protection: 0x04, // PAGE_READWRITE
                committed: true,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Some(Arc::clone(&va_query)),
                None,
                true,
            )
            .with_device_timeline(Arc::clone(&timeline))
            .with_deferred_buffer_reaper(Arc::clone(&buf_reaper)),
        )),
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

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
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
    let indirect_descs: Arc<[IndirectVaRootDesc]> = Arc::from([
        IndirectVaRootDesc {
            desc_param: 0,
            stride_bytes: 40,
            va_field_offset: 0,
        },
        IndirectVaRootDesc {
            desc_param: 0,
            stride_bytes: 40,
            va_field_offset: 8,
        },
    ]);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_workgroup_size = [2, 1, 1];
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_indirect_va_descs = Arc::clone(&indirect_descs);
    }

    // 1. Unreadable / invalid guest pointer (never registered in `va_query`) MUST fail safely
    //    without crashing or shadowing anything!
    let bad_va = 0x7_DEAD_BEEF_0000u64;
    let bad_buf = make_slab_buf(&*host, 4096);
    buffer_addrs.insert_uma_slab(bad_va, 4096, bad_buf);
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, bad_va);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        let dec = diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(IndirectVaDispatchCtx {
                descs: &indirect_descs,
                gx: 1,
                gy: 1,
                gz: 1,
                workgroup_size: [2, 1, 1],
                is_indirect_dispatch: false,
                va_query: Some(&va_query),
                memory_pinner: None,
                owner: None,
            }),
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        );
        assert!(matches!(
            dec,
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table: true,
                ..
            }
        ));
    }

    // 2. Bind the live committed readable task buffer and verify `diag_compute_psb_shadow_decision`
    //    discovers ONLY `[dst_a_slab, dst_b_slab]` for `gx=1, workgroup_size_x=2` (ignoring
    //    non-UMA, null, and task 2 beyond `max_tasks = 2`), and skips cleanly when `va_query` is None.
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, task_base_va);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        // Without `va_query`, zero guest memory reads occur.
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                false,
                0,
                false,
                true,
                &[],
                Some(IndirectVaDispatchCtx {
                    descs: &indirect_descs,
                    gx: 1,
                    gy: 1,
                    gz: 1,
                    workgroup_size: [2, 1, 1],
                    is_indirect_dispatch: false,
                    va_query: None,
                    memory_pinner: None,
                    owner: None,
                }),
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit { .. }
        ));
        // When a `GuestMemoryPinner` denies pinning, zero guest reads occur.
        let deny_pinner = DenyAllPinner;
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                false,
                0,
                false,
                true,
                &[],
                Some(IndirectVaDispatchCtx {
                    descs: &indirect_descs,
                    gx: 1,
                    gy: 1,
                    gz: 1,
                    workgroup_size: [2, 1, 1],
                    is_indirect_dispatch: false,
                    va_query: Some(&va_query),
                    memory_pinner: Some(&deny_pinner),
                    owner: None,
                }),
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit { .. }
        ));
        // With `va_query` + allowing `GuestMemoryPinner`, discovers `dst_a_slab` and `dst_b_slab`
        // (through sparse alias!).
        let allow_pinner = CountingAllowPinner {
            pins: std::sync::atomic::AtomicUsize::new(0),
        };
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(IndirectVaDispatchCtx {
                descs: &indirect_descs,
                gx: 1,
                gy: 1,
                gz: 1,
                workgroup_size: [2, 1, 1],
                is_indirect_dispatch: false,
                va_query: Some(&va_query),
                memory_pinner: Some(&allow_pinner),
                owner: None,
            }),
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(ids, vec![dst_a_slab, dst_b_slab]);
            }
            _ => panic!("expected NeedsShadows for indirect-VA task destination slabs"),
        }
        assert_eq!(
            allow_pinner.pins.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        // 2D workgroup `[2, 2, 1]` -> 4 threads -> discovers task 2 (`beyond_max_slab`) too!
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(IndirectVaDispatchCtx {
                descs: &indirect_descs,
                gx: 1,
                gy: 1,
                gz: 1,
                workgroup_size: [2, 2, 1],
                is_indirect_dispatch: false,
                va_query: Some(&va_query),
                memory_pinner: Some(&allow_pinner),
                owner: None,
            }),
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(ids, vec![dst_a_slab, dst_b_slab, beyond_max_slab]);
            }
            _ => panic!("expected NeedsShadows including 2D workgroup task 2"),
        }
        // Single-arg `ExecuteIndirect(Dispatch)` passes `(max_command_count, 0, 0)` with
        // `is_indirect_dispatch = true` and MUST discover all task destinations up to bound_size!
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(IndirectVaDispatchCtx {
                descs: &indirect_descs,
                gx: 1,
                gy: 0,
                gz: 0,
                workgroup_size: [2, 1, 1],
                is_indirect_dispatch: true,
                va_query: Some(&va_query),
                memory_pinner: Some(&allow_pinner),
                owner: None,
            }),
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(ids, vec![dst_a_slab, dst_b_slab, beyond_max_slab]);
            }
            _ => panic!("expected NeedsShadows on single-arg ExecuteIndirect(Dispatch)"),
        }
    }

    // 3. End-to-end dispatch shadows `dst_a_slab` and `dst_b_slab`, clears WRITE_PROTECTED on both
    //    in the shadow-safe VA table, and leaves `task_buf`, `non_uma_buf`, and `beyond_max_slab`
    //    unshadowed!
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(test_host.captured_dispatches.lock().unwrap().len(), 1);
    assert!(shadow_arena.has_current_shadow(dst_a_slab));
    assert!(shadow_arena.has_current_shadow(dst_b_slab));
    assert!(!shadow_arena.has_current_shadow(task_buf));
    assert!(!shadow_arena.has_current_shadow(non_uma_buf));
    assert!(!shadow_arena.has_current_shadow(beyond_max_slab));

    // Also verify the shadow-safe VA table clears WRITE_PROTECTED on both shadowed destinations.
    cl.state.commit_pending_va_table_uploads();
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe VA snapshot");
    let dst_a_shadow_bda = shadow_arena.get(dst_a_slab).unwrap().chunks[0].shadow_bda;
    let dst_b_shadow_bda = shadow_arena.get(dst_b_slab).unwrap().chunks[0].shadow_bda;
    assert!(matches!(
        safe_snap.lookup_guest_va(dst_a_va + 0x100, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dst_a_shadow_bda + 0x100
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(dst_b_sparse_va + 0x200, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dst_b_shadow_bda + 0x200
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    // Verify `SlabOwnershipMap` ranges were promoted for the indirect-VA destinations (`#1066`):
    // - `dst_a_slab` has no placed extent -> promotes `[0x100 .. chunk_end)` (`0x100 .. 0x10000`).
    // - `dst_b_slab` resolves through a 64 KiB `sparse_alias` -> promotes `[0x200 .. 0x10000)`.
    let dst_a_entry = shadow_arena.get(dst_a_slab).unwrap();
    assert_eq!(
        dst_a_entry.written_intervals_snapshot(),
        vec![(0x100, 0x10000)]
    );
    let dst_b_entry = shadow_arena.get(dst_b_slab).unwrap();
    assert_eq!(
        dst_b_entry.written_intervals_snapshot(),
        vec![(0x200, 0x10000)]
    );
}

#[test]
fn shadow_arena_written_ranges_redirect_copies_and_preserve_disjoint_cpu_uploads() {
    use crate::cmdlist::shadow_arena::{MAX_OWNERSHIP_RANGES, emit_shadow_aware_buffer_copy};
    use gantry_host_api::command::BufferRange;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // 64 KiB chunk cap so a 64 KiB copy starting at 0x1000 straddles chunk 0 -> chunk 1.
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, _rt_control, _cl) =
        setup_shadow_harness(64 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_size = 256 * 1024u64;
    let slab_va = 0x3_E000_0000u64;
    let raw_va = 0x3_F000_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let raw_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    buffer_addrs.insert(raw_va, slab_size, raw_buf);

    let host_params = [gantry_host_api::pipeline::RootParameter::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let root_params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];

    // Single-chunk 256 KiB slab with a placed 64 KiB Loop-1 mutating root UAV at offset 0x1000.
    let (test_host2, buffer_addrs2, _reaper2, shadow_arena2, _va2, rt_control2, cl2) =
        setup_shadow_harness(256 * 1024);
    let host2: Arc<dyn HostGpu> = test_host2.clone();
    rt_control2.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let slab2 = make_slab_buf(&*host2, slab_size);
    let raw2 = make_slab_buf(&*host2, slab_size);
    buffer_addrs2.insert_uma_slab(slab_va, slab_size, slab2);
    buffer_addrs2.insert(raw_va, slab_size, raw2);
    let _placed_tok2 = buffer_addrs2
        .insert_placed_extent(slab_va + 0x1000, 64 * 1024)
        .expect("placed tok2");
    let (rs2, pso2) =
        make_dummy_compute_pipeline(&host2, &cl2.state.deferred_host_handle_reaper, &host_params);
    {
        let mut rec = cl2.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs2);
        rec.compute_pso = Some(pso2);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = 1u64 << 0;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    }
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl2.as_void_ptr(), 0, slab_va + 0x1000);
        cmd_dispatch_inner(cl2.as_void_ptr(), 1, 1, 1, None);
    }

    // Placed Loop-1 descriptor promoted exact `[0x1000 .. 0x11000)` range in `SlabOwnershipMap`.
    let entry2 = shadow_arena2.get(slab2).expect("slab2 shadowed");
    assert_eq!(entry2.written_intervals_snapshot(), vec![(0x1000, 0x11000)]);

    // 1. Copy [0x1000 .. 0x1000 + 64 KiB) reads ALL 64 KiB from `S_shadow`!
    let plan_full = shadow_arena2
        .plan_shadow_aware_buffer_copies(slab2, 0x1000, raw2, 0, 64 * 1024)
        .expect("plan full 64 KiB copy");
    assert!(plan_full.src_shadowed);
    assert!(!plan_full.src_guest_fallback);
    assert_eq!(
        plan_full.copies,
        vec![BufferCopy::new(
            BufferRange::new(entry2.chunks[0].buffer_id, 0x1000, 64 * 1024),
            raw2,
            0,
        )]
    );

    // 2. Disjoint CPU suballocation [0x20000 .. 0x21000) still reads 100% live guest `slab2`!
    let plan_cpu = shadow_arena2
        .plan_shadow_aware_buffer_copies(slab2, 0x20000, raw2, 0, 4096)
        .expect("plan disjoint cpu");
    assert!(!plan_cpu.src_shadowed);
    assert!(plan_cpu.src_guest_fallback);
    assert_eq!(
        plan_cpu.copies,
        vec![BufferCopy::new(
            BufferRange::new(slab2, 0x20000, 4096),
            raw2,
            0,
        )]
    );

    // 3. Copy straddling [0x800 .. 0x2800) splits strictly at `SlabOwnershipMap` boundary `0x1000`:
    //    `[0x800..0x1000)` from live guest `slab2` + `[0x1000..0x2800)` from `S_shadow`!
    let plan_hybrid = shadow_arena2
        .plan_shadow_aware_buffer_copies(slab2, 0x800, raw2, 0x100, 0x2000)
        .expect("plan hybrid boundary");
    assert!(plan_hybrid.src_shadowed);
    assert!(plan_hybrid.src_guest_fallback);
    assert_eq!(
        plan_hybrid.copies,
        vec![
            BufferCopy::new(BufferRange::new(slab2, 0x800, 0x800), raw2, 0x100),
            BufferCopy::new(
                BufferRange::new(entry2.chunks[0].buffer_id, 0x1000, 0x1800),
                raw2,
                0x900,
            ),
        ]
    );

    // 4. Verify `diag_shadow_copy_{src_shadow_hits,src_guest_fallbacks,hybrid_splits}` increment
    //    accurately inside `emit_shadow_aware_buffer_copy`.
    let cmd = host2
        .create_command_list(CommandListKind::Graphics)
        .unwrap();
    host2.begin_command_list(cmd).unwrap();
    let m0 = crate::trace::snapshot_thread_milestones();
    // Pure shadow hit: hits += 1, fallbacks += 0, hybrid_splits += 0.
    emit_shadow_aware_buffer_copy(
        &*host2,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab2, 0x1000, 64 * 1024), raw2, 0),
        Some(shadow_arena2.as_ref()),
        true,
    )
    .expect("emit shadow hit");
    let d1 = crate::trace::snapshot_thread_milestones().saturating_sub(m0);
    assert_eq!(d1.diag_shadow_copy_src_shadow_hits, 1);
    assert_eq!(d1.diag_shadow_copy_src_guest_fallbacks, 0);
    assert_eq!(d1.diag_shadow_copy_hybrid_splits, 0);

    // Pure guest fallback (shadowed src, unwritten suballocation): hits += 0, fallbacks += 1, hybrid += 0.
    emit_shadow_aware_buffer_copy(
        &*host2,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab2, 0x20000, 4096), raw2, 0),
        Some(shadow_arena2.as_ref()),
        true,
    )
    .expect("emit guest fallback");
    let d2 = crate::trace::snapshot_thread_milestones().saturating_sub(m0);
    assert_eq!(d2.diag_shadow_copy_src_shadow_hits, 1);
    assert_eq!(d2.diag_shadow_copy_src_guest_fallbacks, 1);
    assert_eq!(d2.diag_shadow_copy_hybrid_splits, 0);

    // Hybrid copy straddling [0x800..0x2800): hits += 1, fallbacks += 1, hybrid_splits += 1!
    emit_shadow_aware_buffer_copy(
        &*host2,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab2, 0x800, 0x2000), raw2, 0),
        Some(shadow_arena2.as_ref()),
        true,
    )
    .expect("emit hybrid split 1");
    let d2b = crate::trace::snapshot_thread_milestones().saturating_sub(m0);
    assert_eq!(d2b.diag_shadow_copy_src_shadow_hits, 2);
    assert_eq!(d2b.diag_shadow_copy_src_guest_fallbacks, 2);
    assert_eq!(d2b.diag_shadow_copy_hybrid_splits, 1);

    // Explicit bounded interval [0x30000..0x30800) straddled by copy [0x2F800..0x31000):
    // hits += 1, fallbacks += 1, hybrid_splits += 1!
    shadow_arena2.record_gpu_written_range(slab2, 0x30000, 0x800);
    emit_shadow_aware_buffer_copy(
        &*host2,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab2, 0x2F800, 0x1800), raw2, 0),
        Some(shadow_arena2.as_ref()),
        true,
    )
    .expect("emit bounded hybrid split");
    let d3 = crate::trace::snapshot_thread_milestones().saturating_sub(m0);
    assert_eq!(d3.diag_shadow_copy_src_shadow_hits, 3);
    assert_eq!(d3.diag_shadow_copy_src_guest_fallbacks, 3);
    assert_eq!(d3.diag_shadow_copy_hybrid_splits, 2);

    // Unshadowed src copy & zero-length copy: no counters change.
    emit_shadow_aware_buffer_copy(
        &*host2,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(raw2, 0, 4096), raw2, 4096),
        Some(shadow_arena2.as_ref()),
        true,
    )
    .expect("emit unshadowed");
    let _ = emit_shadow_aware_buffer_copy(
        &*host2,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(slab2, 0x1000, 0), raw2, 0),
        Some(shadow_arena2.as_ref()),
        true,
    );
    let d4 = crate::trace::snapshot_thread_milestones().saturating_sub(m0);
    assert_eq!(d4.diag_shadow_copy_src_shadow_hits, 3);
    assert_eq!(d4.diag_shadow_copy_src_guest_fallbacks, 3);
    assert_eq!(d4.diag_shadow_copy_hybrid_splits, 2);
    host2.end_command_list(cmd).unwrap();
    host2.destroy_command_list(cmd);

    // 5. Multi-chunk range copy + `MAX_OWNERSHIP_RANGES` cap.
    let multi_entry = shadow_arena
        .ensure_shadow(slab_buf)
        .expect("multi shadow")
        .entry;
    assert_eq!(multi_entry.chunks.len(), 4);
    shadow_arena.record_gpu_written_range(slab_buf, 0x1000, 64 * 1024);
    assert_eq!(
        multi_entry.written_intervals_snapshot(),
        vec![(0x1000, 0x11000)]
    );
    let plan_chunked = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0x1000, raw_buf, 0, 64 * 1024)
        .expect("plan chunked range copy");
    assert!(plan_chunked.src_shadowed);
    assert!(!plan_chunked.src_guest_fallback);
    assert_eq!(
        plan_chunked.copies,
        vec![
            BufferCopy::new(
                BufferRange::new(multi_entry.chunks[0].buffer_id, 0x1000, 60 * 1024),
                raw_buf,
                0,
            ),
            BufferCopy::new(
                BufferRange::new(multi_entry.chunks[1].buffer_id, 0, 4 * 1024),
                raw_buf,
                60 * 1024,
            ),
        ]
    );
    for i in 0..(MAX_OWNERSHIP_RANGES as u64 + 32) {
        multi_entry.record_written_range(i * 32, 16);
    }
    assert!(multi_entry.written_intervals_snapshot().len() <= MAX_OWNERSHIP_RANGES);
}

#[test]
fn shadow_arena_loop2_and_loop3_logical_extents_and_anchor_fallback() {
    use crate::exports::{
        GuestLogicalExtent, GuestLogicalExtentQueryCallback, GuestLogicalExtentSource,
        GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use crate::pipeline::{IndirectVaRootDesc, RootConstVaPair};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024));
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let slab_size = 256 * 1024u64;
    let placed_va = 0x4_1000_0000u64;
    let xmem_va = 0x4_2000_0000u64;
    let raw_anchor_va = 0x4_3000_0000u64;
    let ind_placed_va = 0x4_4000_0000u64;
    let ind_xmem_va = 0x4_5000_0000u64;
    let ind_anchor_va = 0x4_6000_0000u64;
    let copy_dst_va = 0x4_7000_0000u64;

    let placed_slab = make_slab_buf(&*host, slab_size);
    let xmem_slab = make_slab_buf(&*host, slab_size);
    let raw_anchor_slab = make_slab_buf(&*host, slab_size);
    let ind_placed_slab = make_slab_buf(&*host, slab_size);
    let ind_xmem_slab = make_slab_buf(&*host, slab_size);
    let ind_anchor_slab = make_slab_buf(&*host, slab_size);
    let copy_dst_buf = make_slab_buf(&*host, slab_size);

    buffer_addrs.insert_uma_slab(placed_va, slab_size, placed_slab);
    buffer_addrs.insert_uma_slab(xmem_va, slab_size, xmem_slab);
    buffer_addrs.insert_uma_slab(raw_anchor_va, slab_size, raw_anchor_slab);
    buffer_addrs.insert_uma_slab(ind_placed_va, slab_size, ind_placed_slab);
    buffer_addrs.insert_uma_slab(ind_xmem_va, slab_size, ind_xmem_slab);
    buffer_addrs.insert_uma_slab(ind_anchor_va, slab_size, ind_anchor_slab);
    buffer_addrs.insert(copy_dst_va, slab_size, copy_dst_buf);

    // Placed extents for Loop 2 (`placed_va + 0x1000`, 64 KiB) and Loop 3 (`ind_placed_va + 0x2000`, 48 KiB).
    let _tok1 = buffer_addrs
        .insert_placed_extent(placed_va + 0x1000, 64 * 1024)
        .expect("placed tok1");
    let _tok2 = buffer_addrs
        .insert_placed_extent(ind_placed_va + 0x2000, 48 * 1024)
        .expect("placed tok2");

    // XMem logical-extent callback covering `xmem_va + 0x2000` (32 KiB) and `ind_xmem_va + 0x3000` (24 KiB).
    let xmem_target_addr = (xmem_va + 0x2000) as usize;
    let ind_xmem_target_addr = (ind_xmem_va + 0x3000) as usize;
    let logical_query: GuestLogicalExtentQueryCallback = Arc::new(move |addr: usize| {
        if addr == xmem_target_addr {
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 32 * 1024,
            })
        } else if addr == ind_xmem_target_addr {
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemMapping,
                remaining_bytes: 24 * 1024,
            })
        } else {
            None
        }
    });

    // Task buffer for Loop 3: 3 tasks x 16 bytes.
    let mut task_mem = Box::new([0u8; 3 * 16]);
    let task_base_addr = task_mem.as_ptr() as usize;
    let task_base_va = task_base_addr as u64;
    let task_len = task_mem.len();
    task_mem[0..8].copy_from_slice(&(ind_placed_va + 0x2000).to_le_bytes());
    task_mem[16..24].copy_from_slice(&(ind_xmem_va + 0x3000).to_le_bytes());
    task_mem[32..40].copy_from_slice(&(ind_anchor_va + 0x5000).to_le_bytes());

    let task_buf = make_slab_buf(&*host, task_len as u64);
    buffer_addrs.insert_uma_slab(task_base_va, task_len as u64, task_buf);

    let va_query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr >= task_base_addr && addr < task_base_addr + task_len {
            Some(GuestVirtualAllocation {
                allocation_base: task_base_addr,
                allocation_size: task_len,
                region_base: task_base_addr,
                region_size: task_len,
                protection: 0x04,
                committed: true,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Some(Arc::clone(&va_query)),
                None,
                true,
            )
            .with_guest_logical_extent_query(Some(Arc::clone(&logical_query)))
            .with_device_timeline(Arc::clone(&timeline))
            .with_deferred_buffer_reaper(Arc::clone(&buf_reaper)),
        )),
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
    cl.state.set_guest_logical_extent_query(Some(logical_query));

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 6,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 8,
        },
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
    let root_params = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 6,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 8,
        },
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_workgroup_size = [4, 1, 1];
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(2);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_root_const_va_pairs = Arc::from([
            RootConstVaPair {
                lo_param: 1,
                lo_dword: 0,
                hi_param: 1,
                hi_dword: 1,
            },
            RootConstVaPair {
                lo_param: 1,
                lo_dword: 2,
                hi_param: 1,
                hi_dword: 3,
            },
            RootConstVaPair {
                lo_param: 1,
                lo_dword: 4,
                hi_param: 1,
                hi_dword: 5,
            },
        ]);
        rec.compute_pso_mutating_indirect_va_descs = Arc::from([IndirectVaRootDesc {
            desc_param: 0,
            stride_bytes: 16,
            va_field_offset: 0,
        }]);
    }

    let t0 = placed_va + 0x1000;
    let t1 = xmem_va + 0x2000;
    let t2 = raw_anchor_va + 0x4000;
    let rc_words = [
        t0 as u32,
        (t0 >> 32) as u32,
        t1 as u32,
        (t1 >> 32) as u32,
        t2 as u32,
        (t2 >> 32) as u32,
    ];
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, task_base_va);
        cmd_set_compute_root_32bit_constants(cl.as_void_ptr(), 1, 6, rc_words.as_ptr().cast(), 0);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }

    // Loop 2 assertions (`#1066` range-level `SlabOwnershipMap`):
    // - Placed target -> exact 64 KiB interval `[0x1000..0x11000)`.
    let e_placed = shadow_arena.get(placed_slab).expect("placed shadowed");
    assert_eq!(
        e_placed.written_intervals_snapshot(),
        vec![(0x1000, 0x11000)]
    );

    // - Unplaced XMem target -> clamped to chunk remaining `[0x2000..slab_size)`.
    let e_xmem = shadow_arena.get(xmem_slab).expect("xmem shadowed");
    assert_eq!(
        e_xmem.written_intervals_snapshot(),
        vec![(0x2000, slab_size)]
    );

    // - Unplaced raw target -> clamped to chunk remaining `[0x4000..slab_size)`; reads from
    //   `[0x4000..)` hit shadow while earlier guest region `[0x0..0x1000)` reads live guest RAM!
    let e_anchor = shadow_arena.get(raw_anchor_slab).expect("anchor shadowed");
    assert_eq!(
        e_anchor.written_intervals_snapshot(),
        vec![(0x4000, slab_size)]
    );
    let p_full = shadow_arena
        .plan_shadow_aware_buffer_copies(raw_anchor_slab, 0x4000, copy_dst_buf, 0, 64 * 1024)
        .expect("full copy");
    assert!(p_full.src_shadowed && !p_full.src_guest_fallback);
    assert_eq!(p_full.copies[0].src.buffer, e_anchor.chunks[0].buffer_id);
    assert_eq!(p_full.copies[0].src.size, 64 * 1024);
    let p_hdr = shadow_arena
        .plan_shadow_aware_buffer_copies(raw_anchor_slab, 0x4020, copy_dst_buf, 0, 8)
        .expect("mid-header copy");
    assert!(p_hdr.src_shadowed && !p_hdr.src_guest_fallback);
    let p_cpu = shadow_arena
        .plan_shadow_aware_buffer_copies(raw_anchor_slab, 0x0, copy_dst_buf, 0, 4096)
        .expect("disjoint cpu copy");
    assert!(!p_cpu.src_shadowed && p_cpu.src_guest_fallback);

    // Loop 3 assertions:
    let e_ind_placed = shadow_arena
        .get(ind_placed_slab)
        .expect("ind placed shadowed");
    assert_eq!(
        e_ind_placed.written_intervals_snapshot(),
        vec![(0x2000, 0xE000)]
    );

    let e_ind_xmem = shadow_arena.get(ind_xmem_slab).expect("ind xmem shadowed");
    assert_eq!(
        e_ind_xmem.written_intervals_snapshot(),
        vec![(0x3000, slab_size)]
    );

    let e_ind_anchor = shadow_arena
        .get(ind_anchor_slab)
        .expect("ind anchor shadowed");
    assert_eq!(
        e_ind_anchor.written_intervals_snapshot(),
        vec![(0x5000, slab_size)]
    );
    let p_ind_full = shadow_arena
        .plan_shadow_aware_buffer_copies(ind_anchor_slab, 0x5000, copy_dst_buf, 0, 64 * 1024)
        .expect("ind full copy");
    assert!(p_ind_full.src_shadowed && !p_ind_full.src_guest_fallback);
    assert_eq!(
        p_ind_full.copies[0].src.buffer,
        e_ind_anchor.chunks[0].buffer_id
    );
    assert_eq!(p_ind_full.copies[0].src.size, 64 * 1024);
}

#[test]
fn shadow_arena_ordinary_compute_uav_tracks_already_shadowed_slabs_without_allocating() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(256 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let slab_size = 256 * 1024u64;
    let bounded_va = 0x5_1000_0000u64;
    let unclamped_va = 0x5_2000_0000u64;
    let unshadowed_va = 0x5_3000_0000u64;
    let raw_va = 0x5_4000_0000u64;

    let bounded_slab = make_slab_buf(&*host, slab_size);
    let unclamped_slab = make_slab_buf(&*host, slab_size);
    let unshadowed_slab = make_slab_buf(&*host, slab_size);
    let raw_buf = make_slab_buf(&*host, slab_size);

    buffer_addrs.insert_uma_slab(bounded_va, slab_size, bounded_slab);
    buffer_addrs.insert_uma_slab(unclamped_va, slab_size, unclamped_slab);
    buffer_addrs.insert_uma_slab(unshadowed_va, slab_size, unshadowed_slab);
    buffer_addrs.insert(raw_va, slab_size, raw_buf);
    let _placed_tok = buffer_addrs
        .insert_placed_extent(bounded_va + 0x1000, 0x2000)
        .expect("placed tok");

    // Pre-shadow ONLY `bounded_slab` and `unclamped_slab`; keep `unshadowed_slab` unshadowed!
    shadow_arena
        .ensure_shadow(bounded_slab)
        .expect("shadow bounded");
    shadow_arena
        .ensure_shadow(unclamped_slab)
        .expect("shadow unclamped");

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 1,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 2,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 2,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        // Ordinary non-guarded compute dispatch: neither guarded-mutating nor VA-translated!
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    }

    let before = crate::trace::snapshot_thread_milestones();
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, bounded_va + 0x1000);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, unclamped_va + 0x3000);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 2, unshadowed_va + 0x1000);
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 3, unclamped_va + 0x18000);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let delta = crate::trace::snapshot_thread_milestones().saturating_sub(before);

    // Must NOT allocate any new shadows or inflate diag shadow admission counters!
    assert!(!shadow_arena.has_current_shadow(unshadowed_slab));
    assert_eq!(delta.diag_shadow_slabs_created, 0);
    assert_eq!(delta.diag_shadow_admitted, 0);
    assert_eq!(delta.diag_psb_uma_admitted, 0);

    // Bounded UAV on already-shadowed slab promoted exact [0x1000..0x3000) range.
    let e_bounded = shadow_arena.get(bounded_slab).expect("bounded shadow");
    assert_eq!(
        e_bounded.written_intervals_snapshot(),
        vec![(0x1000, 0x3000)]
    );

    // Unclamped UAV on already-shadowed slab promoted `[0x3000..slab_size)` (leaving earlier guest
    // region `[0x0..0x3000)` live in guest memory!).
    let e_unclamped = shadow_arena.get(unclamped_slab).expect("unclamped shadow");
    assert_eq!(
        e_unclamped.written_intervals_snapshot(),
        vec![(0x3000, slab_size)]
    );

    // Subsequent copy of [0x3000..0x13000) reads 100% from shadow; copy of earlier guest range
    // [0x0..0x1000) still reads live guest memory!
    let plan_uav = shadow_arena
        .plan_shadow_aware_buffer_copies(unclamped_slab, 0x3000, raw_buf, 0, 64 * 1024)
        .expect("plan uav copy");
    assert!(plan_uav.src_shadowed && !plan_uav.src_guest_fallback);
    let plan_srv = shadow_arena
        .plan_shadow_aware_buffer_copies(unclamped_slab, 0x0, raw_buf, 0, 4096)
        .expect("plan srv copy");
    assert!(!plan_srv.src_shadowed && plan_srv.src_guest_fallback);
}

#[test]
fn shadow_arena_loop3_toggle_disables_indirect_va_task_scanning() {
    use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
    use crate::pipeline::IndirectVaRootDesc;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024));
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    rt_control.set_diag_shadow_loop3_enabled(false);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let slab_size = 64 * 1024u64;
    let dst_va = 0x5_8000_0000u64;
    let dst_slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(dst_va, slab_size, dst_slab);

    let mut task_mem = Box::new([0u8; 16]);
    let task_base_addr = task_mem.as_ptr() as usize;
    let task_base_va = task_base_addr as u64;
    let task_len = task_mem.len();
    task_mem[0..8].copy_from_slice(&(dst_va + 0x100).to_le_bytes());
    let task_buf = make_slab_buf(&*host, task_len as u64);
    buffer_addrs.insert_uma_slab(task_base_va, task_len as u64, task_buf);

    let va_query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr >= task_base_addr && addr < task_base_addr + task_len {
            Some(GuestVirtualAllocation {
                allocation_base: task_base_addr,
                allocation_size: task_len,
                region_base: task_base_addr,
                region_size: task_len,
                protection: 0x04,
                committed: true,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let descriptors = Arc::new(DescriptorRegistry::new());
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Some(Arc::clone(&va_query)),
                None,
                true,
            )
            .with_device_timeline(Arc::clone(&timeline))
            .with_deferred_buffer_reaper(Arc::clone(&buf_reaper)),
        )),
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

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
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
    let indirect_descs: Arc<[IndirectVaRootDesc]> = Arc::from([IndirectVaRootDesc {
        desc_param: 0,
        stride_bytes: 16,
        va_field_offset: 0,
    }]);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_workgroup_size = [2, 1, 1];
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_indirect_va_descs = Arc::clone(&indirect_descs);
    }

    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, task_base_va);
    }

    // Direct predicate check: `shadow_loop3_enabled == false` skips Loop 3 cleanly.
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            diag_compute_psb_shadow_decision(
                true,
                false,
                false,
                0,
                false,
                true,
                &[],
                Some(IndirectVaDispatchCtx {
                    descs: &indirect_descs,
                    gx: 1,
                    gy: 1,
                    gz: 1,
                    workgroup_size: [2, 1, 1],
                    is_indirect_dispatch: false,
                    va_query: Some(&va_query),
                    memory_pinner: None,
                    owner: None,
                }),
                false,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table: true,
                ..
            }
        ));
    }

    // End-to-end dispatch with Loop 3 disabled: does NOT shadow `dst_slab`.
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(!shadow_arena.has_current_shadow(dst_slab));

    // Re-enabling Loop 3 restores indirect-VA destination shadowing on the next dispatch.
    rt_control.set_diag_shadow_loop3_enabled(true);
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(shadow_arena.has_current_shadow(dst_slab));
}

#[test]
fn shadow_arena_exact_base_anchor_toggle_and_coarse_verified_bounded_loop1_and_ordinary_uav() {
    use crate::cmdlist::shadow_arena::emit_shadow_aware_buffer_copy;
    use crate::exports::{
        GuestLogicalExtent, GuestLogicalExtentQueryCallback, GuestLogicalExtentSource,
    };
    use gantry_host_api::command::BufferRange;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(256 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let slab_size = 256 * 1024u64;
    let coarse_loop1_va = 0x6_1000_0000u64;
    let placed_loop1_va = 0x6_2000_0000u64;
    let coarse_uav_va = 0x6_3000_0000u64;
    let placed_uav_va = 0x6_4000_0000u64;
    let raw_va = 0x6_5000_0000u64;

    let coarse_loop1_slab = make_slab_buf(&*host, slab_size);
    let placed_loop1_slab = make_slab_buf(&*host, slab_size);
    let coarse_uav_slab = make_slab_buf(&*host, slab_size);
    let placed_uav_slab = make_slab_buf(&*host, slab_size);
    let raw_buf = make_slab_buf(&*host, slab_size);

    buffer_addrs.insert_uma_slab(coarse_loop1_va, slab_size, coarse_loop1_slab);
    buffer_addrs.insert_uma_slab(placed_loop1_va, slab_size, placed_loop1_slab);
    buffer_addrs.insert_uma_slab(coarse_uav_va, slab_size, coarse_uav_slab);
    buffer_addrs.insert_uma_slab(placed_uav_va, slab_size, placed_uav_slab);
    buffer_addrs.insert(raw_va, slab_size, raw_buf);

    let _tok_l1 = buffer_addrs
        .insert_placed_extent(placed_loop1_va + 0x1000, 0x2000)
        .expect("placed l1");
    let _tok_uav = buffer_addrs
        .insert_placed_extent(placed_uav_va + 0x2000, 0x3000)
        .expect("placed uav");

    // Wire a coarse 128 KiB XMemMapping logical extent for `coarse_loop1_va + 0x4000` and
    // `coarse_uav_va + 0x5000` so bind-time clamping marks them `verified_bounded_descriptors`
    // while they REMAIN in `unclamped_uma_descriptors`!
    let coarse_l1_addr = (coarse_loop1_va + 0x4000) as usize;
    let coarse_uav_addr = (coarse_uav_va + 0x5000) as usize;
    let logical_query: GuestLogicalExtentQueryCallback = Arc::new(move |addr: usize| {
        if addr == coarse_l1_addr || addr == coarse_uav_addr {
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemMapping,
                remaining_bytes: 128 * 1024,
            })
        } else {
            None
        }
    });
    cl.state.set_guest_logical_extent_query(Some(logical_query));

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 1,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 2,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Uav {
            shader_register: 3,
            register_space: 0,
        },
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
    let root_params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 2,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 3,
            register_space: 0,
        },
    ];

    // Pre-shadow the ordinary-UAV slabs (params 2 & 3).
    shadow_arena
        .ensure_shadow(coarse_uav_slab)
        .expect("shadow coarse uav");
    shadow_arena
        .ensure_shadow(placed_uav_slab)
        .expect("shadow placed uav");

    // 1. Dispatch with Loop-1 mutating params {0 (coarse verified_bounded), 1 (placed)} and
    //    ordinary UAV params {2 (coarse verified_bounded), 3 (placed)}.
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(Arc::clone(&pso));
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params.clone()));
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = true;
        rec.compute_pso_mutating_root_param_mask = (1u64 << 0) | (1u64 << 1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = false;
    }
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, coarse_loop1_va + 0x4000);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 1, placed_loop1_va + 0x1000);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 2, coarse_uav_va + 0x5000);
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 3, placed_uav_va + 0x2000);
        // Confirm bind-time classification: params 0 & 2 are `verified_bounded_descriptors` AND
        // `unclamped_uma_descriptors`, while params 1 & 3 are NOT in `unclamped_uma_descriptors`.
        {
            let rec = cl.state.recording.lock().unwrap();
            assert!(rec.compute_root.verified_bounded_descriptors.contains(&0));
            assert!(rec.compute_root.unclamped_uma_descriptors.contains(&0));
            assert!(!rec.compute_root.unclamped_uma_descriptors.contains(&1));
            assert!(rec.compute_root.verified_bounded_descriptors.contains(&2));
            assert!(rec.compute_root.unclamped_uma_descriptors.contains(&2));
            assert!(!rec.compute_root.unclamped_uma_descriptors.contains(&3));
        }
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }

    // Coarse `verified_bounded_descriptors` (params 0 & 2) promote their clamped bound into
    // `SlabOwnershipMap` (`#1066`) rather than using unverified anchor overrides.
    let e_coarse_l1 = shadow_arena.get(coarse_loop1_slab).expect("coarse l1");
    assert_eq!(
        e_coarse_l1.written_intervals_snapshot(),
        vec![(0x4000, 0x24000)]
    );

    let e_coarse_uav = shadow_arena.get(coarse_uav_slab).expect("coarse uav");
    assert_eq!(
        e_coarse_uav.written_intervals_snapshot(),
        vec![(0x5000, 0x25000)]
    );

    // True placed buffers (params 1 & 3) MUST record their exact tight placed intervals!
    let e_placed_l1 = shadow_arena.get(placed_loop1_slab).expect("placed l1");
    assert_eq!(
        e_placed_l1.written_intervals_snapshot(),
        vec![(0x1000, 0x3000)]
    );

    let e_placed_uav = shadow_arena.get(placed_uav_slab).expect("placed uav");
    assert_eq!(
        e_placed_uav.written_intervals_snapshot(),
        vec![(0x2000, 0x5000)]
    );

    // 2. Copy routing follows authoritative `SlabOwnershipMap` regardless of the legacy
    //    `NYXIA_DIAG_SHADOW_ANCHORS` toggle (`#1066` removes unverified anchor heuristics).
    let plan_anchor_on = shadow_arena
        .plan_shadow_aware_buffer_copies_with_anchors(
            coarse_loop1_slab,
            0x4000,
            raw_buf,
            0,
            4096,
            true,
        )
        .expect("anchor on");
    assert!(plan_anchor_on.src_shadowed && !plan_anchor_on.src_guest_fallback);

    let plan_anchor_off = shadow_arena
        .plan_shadow_aware_buffer_copies_with_anchors(
            coarse_loop1_slab,
            0x4000,
            raw_buf,
            0,
            4096,
            false,
        )
        .expect("anchor off");
    assert!(plan_anchor_off.src_shadowed && !plan_anchor_off.src_guest_fallback);

    // Explicitly invalidating `[0x4000..0x5000)` reverts that slice to `Owner::Guest`!
    assert!(shadow_arena.invalidate_cpu_range(coarse_loop1_slab, 0x4000, 4096));
    let plan_after_cpu = shadow_arena
        .plan_shadow_aware_buffer_copies(coarse_loop1_slab, 0x4000, raw_buf, 0, 4096)
        .expect("after cpu invalidation");
    assert!(!plan_after_cpu.src_shadowed && plan_after_cpu.src_guest_fallback);

    // 3. `NYXIA_DIAG_SHADOW_ORDINARY_UAV=0` disables ordinary UAV promotion on compute root flush
    //    while `NYXIA_DIAG_SHADOW_ORDINARY_UAV=1` enables it!
    let ord_off_va = 0x6_6000_0000u64;
    let ord_off_slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(ord_off_va, slab_size, ord_off_slab);
    let _tok_off = buffer_addrs
        .insert_placed_extent(ord_off_va + 0x1000, 0x2000)
        .expect("placed off");
    shadow_arena
        .ensure_shadow(ord_off_slab)
        .expect("shadow ord_off");
    rt_control.set_diag_shadow_ordinary_uav_enabled(false);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_va_translated = false;
    }
    unsafe {
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, ord_off_va + 0x1000);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    // Under `#1066`, `flush_compute_root` ALWAYS promotes bound root UAVs on shadowed slabs so
    // GPU writes never split-brain against `S_shadow`!
    let e_ord_off = shadow_arena.get(ord_off_slab).expect("ord_off");
    assert_eq!(
        e_ord_off.written_intervals_snapshot(),
        vec![(0x1000, 0x3000)]
    );
    rt_control.set_diag_shadow_ordinary_uav_enabled(true);

    // 4. Verify bounded 8-entry shadow diag ring cap on both RT dispatches and shadow copies!
    crate::cmdlist::shadow_arena::clear_shadow_diag_ring_for_test();
    let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cmd).unwrap();
    for i in 0..12u64 {
        crate::cmdlist::shadow_arena::record_shadow_rt_dispatch_diag(
            Some([i as u8; 32]),
            "rt_va_builder",
            [i as u32 + 1, 1, 1],
            2,
        );
        emit_shadow_aware_buffer_copy(
            &*host,
            cmd,
            CommandListKind::Graphics,
            BufferCopy::new(
                BufferRange::new(coarse_loop1_slab, 0x6000, 64 + i),
                raw_buf,
                i * 128,
            ),
            Some(shadow_arena.as_ref()),
            true,
        )
        .expect("emit ring copy");
    }
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
    let snap = crate::cmdlist::shadow_arena::snapshot_shadow_diag_ring();
    assert_eq!(snap.rt_dispatches.len(), 8);
    assert_eq!(snap.rt_dispatches[0].grid, [5, 1, 1]);
    assert_eq!(snap.rt_dispatches[7].grid, [12, 1, 1]);
    assert_eq!(snap.shadow_copies.len(), 8);
    assert_eq!(snap.shadow_copies[0].len, 68);
    assert_eq!(snap.shadow_copies[7].len, 75);
}

#[test]
fn shadow_arena_replay_materialization_pins_recording_epoch_across_concurrent_evict() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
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

    let slab_va = 0x6_A000_0000u64;
    let slab_size = 65536u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    dev.state
        .buffer_addrs
        .insert_uma_slab(slab_va, slab_size, slab_buf);

    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        Some(Arc::clone(&dev.state.uma_importer)),
        None,
        Arc::clone(&dev.state.deferred_host_handle_reaper),
        Some(Arc::clone(&dev.state.device_timeline)),
        Some(Arc::clone(&dev.state.va_table)),
        Arc::clone(&dev.state.rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    cl.state
        .set_shadow_arena(Arc::clone(&dev.state.shadow_arena));

    let (rs, pso) = make_dummy_compute_pipeline(
        &host,
        &dev.state.deferred_host_handle_reaper,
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
        assert_eq!(((*cl.vtbl).close)(cl.as_void_ptr()), crate::com::S_OK);
    }

    let chunk_id = dev
        .state
        .shadow_arena
        .get(slab_buf)
        .expect("shadow live")
        .chunks[0]
        .buffer_id;

    let queue = crate::queue::new_command_queue_for_origin(
        Arc::clone(&host),
        Arc::clone(&dev.state.upload_tracker),
        crate::types::D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        crate::device::DeviceOrigin::Xbox,
    );

    // 1. First submission transitions and retires CL's initial recording epoch (ticket = 1).
    let list_once = [cl.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_once.as_ptr());
    }
    assert!(
        cl.state.recording.lock().unwrap().recording_epoch.is_none(),
        "initial recording epoch must be consumed by first submission"
    );

    // 2. Hold the queue timeline fence at ticket 1 so submission #2 (resubmit replay, ticket = 2)
    //    stays in flight after `HostGpu::submit`, AND inject a concurrent `evict_shadow` +
    //    `reap_completed` right inside replay materialization (`set_root_descriptor`)!
    *hook_host.hold_fence_at.lock().unwrap() = Some(1);
    let sa_hook = Arc::clone(&dev.state.shadow_arena);
    let reaper_hook = Arc::clone(&dev.state.deferred_buffer_reaper);
    let host_hook = Arc::clone(&host);
    let evicted_during_replay = Arc::new(AtomicBool::new(false));
    let evicted_flag = Arc::clone(&evicted_during_replay);
    *hook_host.set_root_descriptor_hook.lock().unwrap() = Some(Box::new(move |_, _| {
        assert!(sa_hook.evict_shadow(slab_buf));
        let reaped = reaper_hook.reap_completed(&*host_hook);
        assert_eq!(
            reaped, 0,
            "evicted shadow chunk must NOT be reaped while replay recording epoch is pinned"
        );
        evicted_flag.store(true, Ordering::Release);
    }));

    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_once.as_ptr());
    }
    assert!(
        evicted_during_replay.load(Ordering::Acquire),
        "replay materialization must have invoked set_root_descriptor hook"
    );

    // While replayed submission #2 (ticket 2) is still in flight (fence held at 1), the evicted
    // shadow chunk MUST remain deferred in `DeferredBufferReaper` and NOT destroyed!
    assert_eq!(dev.state.deferred_buffer_reaper.reap_completed(&*host), 0);
    assert!(dev.state.deferred_buffer_reaper.pending_count() >= 1);
    assert!(
        !hook_host
            .destroyed_buffers
            .lock()
            .unwrap()
            .contains(&chunk_id),
        "shadow chunk referenced by in-flight replayed submission must NEVER be destroyed early"
    );

    // 3. Once the GPU retires ticket 2 (release fence hold), `reap_completed` destroys the chunk!
    *hook_host.hold_fence_at.lock().unwrap() = None;
    assert!(dev.state.deferred_buffer_reaper.reap_completed(&*host) >= 1);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 0);
    assert!(
        hook_host
            .destroyed_buffers
            .lock()
            .unwrap()
            .contains(&chunk_id),
        "shadow chunk must be destroyed cleanly once replayed submission retires"
    );

    // 4. Error during replay materialization MUST release the pinned epoch via RAII `Drop` so
    //    subsequent retirements are not permanently blocked!
    let _ = dev
        .state
        .shadow_arena
        .ensure_shadow(slab_buf)
        .expect("re-shadow");
    let chunk_id2 = dev.state.shadow_arena.get(slab_buf).unwrap().chunks[0].buffer_id;
    let sa_hook2 = Arc::clone(&dev.state.shadow_arena);
    *hook_host.set_root_descriptor_hook.lock().unwrap() = Some(Box::new(move |_, _| {
        assert!(sa_hook2.evict_shadow(slab_buf));
    }));
    *hook_host.end_cmd_error.lock().unwrap() = Some(GpuError::OutOfMemory);
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_once.as_ptr());
    }
    // Since replay failed before submit, `ReplayEpochPinGuard` dropped and released its epoch ->
    // `reap_completed` can immediately destroy `chunk_id2`!
    assert_eq!(dev.state.deferred_buffer_reaper.reap_completed(&*host), 1);
    assert_eq!(dev.state.deferred_buffer_reaper.pending_count(), 0);
    assert!(
        hook_host
            .destroyed_buffers
            .lock()
            .unwrap()
            .contains(&chunk_id2)
    );
}

#[test]
fn shadow_range_ownership_map_promote_coalesce_invalidate_and_cap() {
    use crate::cmdlist::shadow_arena::{
        MAX_OWNERSHIP_RANGES, RangeClassification, RangeOwner, SlabOwnershipMap,
    };

    let mut map = SlabOwnershipMap::new(1024 * 1024);
    assert!(map.ranges().is_empty());
    assert_eq!(map.classify(0, 4096), RangeClassification::AllGuest);
    assert_eq!(map.guest_gaps(0, 4096), vec![(0, 4096)]);
    assert_eq!(
        map.partition_range(0, 4096),
        vec![(0, 4096, RangeOwner::Guest)]
    );

    // Promote [4096..8192) and [12288..16384) -> two disjoint Shadow ranges.
    assert!(map.promote(4096, 8192, &mut |s, e| s ^ e.wrapping_add(100)));
    assert!(!map.promote(4096, 8192, &mut |s, e| s ^ e.wrapping_add(100))); // idempotent
    assert!(map.promote(12288, 16384, &mut |s, e| s ^ e.wrapping_add(200)));
    assert_eq!(map.ranges().len(), 2);
    assert_eq!(map.classify(4096, 8192), RangeClassification::AllShadow);
    assert_eq!(map.classify(0, 16384), RangeClassification::Mixed);
    assert_eq!(map.guest_gaps(0, 16384), vec![(0, 4096), (8192, 12288)]);
    assert_eq!(
        map.partition_range(0, 16384),
        vec![
            (0, 4096, RangeOwner::Guest),
            (4096, 8192, RangeOwner::Shadow),
            (8192, 12288, RangeOwner::Guest),
            (12288, 16384, RangeOwner::Shadow),
        ]
    );

    // Promoting the connecting gap [8192..12288) coalesces into a single [4096..16384) range!
    assert!(map.promote(8192, 12288, &mut |s, e| s ^ e.wrapping_add(300)));
    assert_eq!(map.ranges().len(), 1);
    assert_eq!(map.ranges()[0].start, 4096);
    assert_eq!(map.ranges()[0].end, 16384);
    assert_eq!(map.classify(4096, 16384), RangeClassification::AllShadow);

    // Invalidating middle [6144..10240) splits into [4096..6144) and [10240..16384) and refreshes
    // clamped boundary sub-page hashes (`(4096, 6144)` and `(10240, 12288)`) cleanly.
    assert!(map.invalidate(6144, 10240, Some(&mut |s, e| s.wrapping_add(e) + 900)));
    assert_eq!(map.ranges().len(), 2);
    assert_eq!((map.ranges()[0].start, map.ranges()[0].end), (4096, 6144));
    assert_eq!((map.ranges()[1].start, map.ranges()[1].end), (10240, 16384));
    assert_eq!(
        map.ranges()[0].guest_page_hashes.to_vec(),
        vec![4096 + 6144 + 900]
    );
    assert_eq!(
        map.ranges()[1].guest_page_hashes.to_vec()[0],
        10240 + 12288 + 900
    );

    // Cap test: inserting more than `MAX_OWNERSHIP_RANGES` disjoint intervals stays <= cap.
    let mut cap_map = SlabOwnershipMap::new((MAX_OWNERSHIP_RANGES as u64 + 64) * 64);
    for i in 0..(MAX_OWNERSHIP_RANGES as u64 + 32) {
        let _ = cap_map.promote(i * 64, i * 64 + 16, &mut |_, _| 0);
    }
    assert!(cap_map.ranges().len() <= MAX_OWNERSHIP_RANGES);
}

#[test]
fn shadow_range_ownership_explicit_cpu_invalidations_unmap_sync_readback_and_uma_copy() {
    use crate::cmdlist::queries::PendingQueryResolve;
    use crate::cmdlist::recording::PendingGuestUmaCopy;
    use crate::query_heap::D3D12_QUERY_TYPE_OCCLUSION;
    use crate::queue::completion::{
        QueuedGuestUmaCopy, QueuedQueryResolve, execute_guest_uma_copies, execute_query_resolves,
    };
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE,
    };

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, _rt_control, _cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    let tracker = Arc::new(UploadTracker::default());
    tracker.attach_shadow_arena(&shadow_arena);

    let slab_size = 65536u64;
    let mut guest_mem = vec![0x11u8; slab_size as usize];
    let guest_base = guest_mem.as_mut_ptr() as u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(guest_base, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;

    let res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        guest_base,
        &tracker,
    );

    // 1. Unmap with `End == Begin` (read-only unmap) MUST NOT invalidate Shadow ranges!
    shadow_arena.record_gpu_written_range(slab_buf, 0, 16384);
    let gen0 = shadow_arena.generation();
    let mut ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        let empty_range = D3D12_RANGE {
            begin: 4096,
            end: 4096,
        };
        ((*res.vtbl).unmap)(res.as_void_ptr(), 0, &empty_range);
    }
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 16384)]);
    assert_eq!(shadow_arena.generation(), gen0);

    // 2. Unmap with `pWrittenRange = [4096..8192)` splits Shadow into `[0..4096)` + `[8192..16384)`
    //    and bumps `generation`!
    unsafe {
        assert_eq!(
            ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        let written = D3D12_RANGE {
            begin: 4096,
            end: 8192,
        };
        ((*res.vtbl).unmap)(res.as_void_ptr(), 0, &written);
    }
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(0, 4096), (8192, 16384)]
    );
    let gen1 = shadow_arena.generation();
    assert!(gen1 > gen0);

    // 3. `write_readback_bytes` on `[8192..12288)` invalidates that sub-range!
    res.state
        .inner
        .write_readback_bytes(slab_buf, 8192, &[0xAB; 4096])
        .expect("readback write");
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(0, 4096), (12288, 16384)]
    );
    let gen2 = shadow_arena.generation();
    assert!(gen2 > gen1);

    // 4. `execute_guest_uma_copies` (slot 62) invalidates `[0..1024)` via `invalidate_cpu_va_range`!
    struct OkPin;
    impl crate::exports::GuestMemoryPin for OkPin {}
    struct RwPinner;
    impl crate::exports::GuestMemoryPinner for RwPinner {
        fn pin_readable(
            &self,
            _addr: usize,
            _size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
        fn pin_writable(
            &self,
            _addr: usize,
            _size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }
    let pinner: Arc<dyn crate::exports::GuestMemoryPinner> = Arc::new(RwPinner);
    let mut src_mem = vec![0xCDu8; 1024];
    let src_va = src_mem.as_mut_ptr() as u64;
    let query_cb: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (guest_base..guest_base + slab_size).contains(&addr_u64) {
            Some(crate::exports::GuestVirtualAllocation {
                allocation_base: guest_base as usize,
                allocation_size: slab_size as usize,
                region_base: guest_base as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else if (src_va..src_va + 1024).contains(&addr_u64) {
            Some(crate::exports::GuestVirtualAllocation {
                allocation_base: src_va as usize,
                allocation_size: 1024,
                region_base: src_va as usize,
                region_size: 1024,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    execute_guest_uma_copies(&[QueuedGuestUmaCopy {
        copy: PendingGuestUmaCopy {
            dst_va: guest_base,
            src_va,
            size: 1024,
            flags: 0,
        },
        query: Some(Arc::clone(&query_cb)),
        pinner: Some(Arc::clone(&pinner)),
        shadow_arena: Some(Arc::clone(&shadow_arena)),
    }]);
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(1024, 4096), (12288, 16384)]
    );

    // 5. `execute_query_resolves` invalidates `[12288..12296)`!
    execute_query_resolves(&[QueuedQueryResolve {
        resolve: PendingQueryResolve {
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            entry_size: 8,
            num_queries: 1,
            dst_res: Arc::clone(&res.state.inner),
            dst_offset: 12288,
            is_xbox: true,
        },
        query: Some(query_cb),
        pinner: Some(pinner),
        shadow_arena: Some(Arc::clone(&shadow_arena)),
    }]);
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(1024, 4096), (12296, 16384)]
    );

    // 6. `Unmap(NULL)` invalidates the entire remaining resource range!
    unsafe {
        assert_eq!(
            ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null());
    }
    assert!(entry.shadow_ranges_snapshot().is_empty());
    assert!(shadow_arena.ownership_telemetry().cpu_invalidations >= 5);
}

#[test]
fn shadow_range_ownership_coherent_uma_page_hash_detection_and_epoch_dedup() {
    use crate::cmdlist::shadow_arena::PromoteMode;
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct TestPinner;
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    // 4 pages (16 KiB): pages 0..3 committed+readable, page 3 uncommitted (must be skipped safely).
    let mut guest_ram = vec![0x42u8; 4 * 4096];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let committed_end = base_va + 3 * 4096;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (base_va..committed_end).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: 4 * 4096,
                region_base: base_va as usize,
                region_size: 3 * 4096,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else if (committed_end..base_va + 4 * 4096).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: 4 * 4096,
                region_base: committed_end as usize,
                region_size: 4096,
                committed: false,
                protection: 0x01, // PAGE_NOACCESS
                is_physical: false,
            })
        } else {
            None
        }
    });

    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_guest_memory_hooks(Some(va_query), Some(Arc::new(TestPinner))),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    ));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let slab_buf = make_slab_buf(&*host, 4 * 4096);
    buffer_addrs.insert_uma_slab(base_va, 4 * 4096, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_bda = entry.chunks[0].shadow_bda;

    // Promote all 4 pages [0..16384): pages 0..3 capture hashes, page 3 stays untracked (no crash!).
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                0,
                4 * 4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote")
    );
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 16384)]);

    // Sync shadow-safe VA table before CPU overwrite: page 1 maps to shadow_bda + 4096 (writable).
    va_table.sync_shadow_safe_snapshot().expect("va sync 1");
    let snap1 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert!(matches!(
        snap1.lookup_guest_va(base_va + 4096, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 4096
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // The first walk of this epoch finds nothing written.
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 0);

    // Coherent zero-copy CPU write: mutate ONE byte in page 1 [4096..8192) directly in guest RAM!
    guest_ram[4096 + 123] ^= 0xFF;

    // Without advancing the epoch `reconcile_coherent_cpu_writes()` does not walk again.
    let gen_before = shadow_arena.generation();
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 0);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 16384)]);

    // Advancing the epoch triggers re-hashing and detects ONLY page 1 [4096..8192)!
    shadow_arena.advance_reconcile_epoch();
    let inv1 = shadow_arena.reconcile_coherent_cpu_writes();
    assert_eq!(inv1, 1);
    assert_eq!(
        shadow_arena.generation(),
        gen_before,
        "no ownership changed"
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 16384)]);
    assert!(shadow_arena.has_written_copy(slab_buf, 4096));
    assert!(!shadow_arena.has_written_copy(slab_buf, 0));
    assert_eq!(
        shadow_arena
            .ownership_telemetry()
            .coherent_page_invalidations,
        1
    );

    // Mutate page 0 WITHOUT advancing epoch -> deduplicated (0 invalidations until epoch advances).
    guest_ram[17] ^= 0x55;
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 0);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 16384)]);

    // The written page 1 stays on the shadow in the VA table, as pages 0 and 2 do.
    va_table.sync_shadow_safe_snapshot().expect("va sync 2");
    let snap2 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert!(matches!(
        snap2.lookup_guest_va(base_va + 4096, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 4096
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        snap2.lookup_guest_va(base_va + 8192, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 8192
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // The next epoch finds page 0 written; a VA-table sync walks nothing and changes nothing.
    shadow_arena.advance_reconcile_epoch();
    va_table
        .sync_shadow_safe_snapshot()
        .expect("va sync without a walk");
    assert!(!shadow_arena.has_written_copy(slab_buf, 0));
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 1);
    assert!(shadow_arena.has_written_copy(slab_buf, 0));
    va_table.sync_shadow_safe_snapshot().expect("va sync 3");
    let snap3 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 16384)]);
    assert!(matches!(
        snap3.lookup_guest_va(base_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
}

#[test]
fn shadow_range_ownership_copy_buffer_full_overwrite_dst_and_hybrid_src() {
    use crate::cmdlist::shadow_arena::emit_shadow_aware_buffer_copy;
    use gantry_host_api::command::BufferRange;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, _rt_control, _cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_size = 65536u64;
    let src_slab = make_slab_buf(&*host, slab_size);
    let dst_slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(0x7_1000_0000, slab_size, src_slab);
    buffer_addrs.insert_uma_slab(0x7_2000_0000, slab_size, dst_slab);

    let src_entry = shadow_arena
        .ensure_shadow(src_slab)
        .expect("src shadow")
        .entry;
    let dst_entry = shadow_arena
        .ensure_shadow(dst_slab)
        .expect("dst shadow")
        .entry;
    // Mark ONLY middle [4096..8192) on `src_slab` as `Owner::Shadow`.
    shadow_arena.record_gpu_written_range(src_slab, 4096, 4096);

    let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cmd).unwrap();
    test_host.captured_buffer_copies.lock().unwrap().clear();

    // Copy [0..12288) from `src_slab` ([Guest | Shadow | Guest]) into `dst_slab` [16384..28672).
    // Destination MUST promote via `FullOverwrite` (ZERO pre-copy guest->shadow!) and emit
    // exactly 3 copies directly into `dst_entry.chunks[0]`!
    emit_shadow_aware_buffer_copy(
        &*host,
        cmd,
        CommandListKind::Graphics,
        BufferCopy::new(BufferRange::new(src_slab, 0, 12288), dst_slab, 16384),
        Some(shadow_arena.as_ref()),
        true,
    )
    .expect("emit hybrid -> shadow dst");
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);

    let copies = test_host.captured_buffer_copies.lock().unwrap().clone();
    assert_eq!(
        copies,
        vec![
            BufferCopy::new(
                BufferRange::new(src_slab, 0, 4096),
                dst_entry.chunks[0].buffer_id,
                16384,
            ),
            BufferCopy::new(
                BufferRange::new(src_entry.chunks[0].buffer_id, 4096, 4096),
                dst_entry.chunks[0].buffer_id,
                20480,
            ),
            BufferCopy::new(
                BufferRange::new(src_slab, 8192, 4096),
                dst_entry.chunks[0].buffer_id,
                24576,
            ),
        ]
    );
    assert_eq!(dst_entry.shadow_ranges_snapshot(), vec![(16384, 28672)]);
}

#[test]
fn shadow_range_ownership_descriptor_table_reconcile_copy_and_rtas_untouched() {
    use crate::cmdlist::shadow_arena::reconcile_heap_buffer_views_for_shadow;
    use crate::heap::{
        BufferViewMeta, CpuDescriptorSlot, HeapEntry, OwnedHeapBacking,
        try_alloc_descriptor_heap_storage,
    };
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
    use std::sync::atomic::AtomicU64;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let dev = crate::device::create_device(Arc::clone(&host));
    let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
    let shadow_arena = Arc::clone(&dev.state.shadow_arena);

    let slab_size = 65536u64;
    let slab_va = 0x7_3000_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let _entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;

    // Pre-mark [4096..8192) and [10240..12288) as `Owner::Shadow`:
    // - slot 0 (SRV [0..4096)): AllGuest -> stays guest BDA
    // - slot 1 (SRV [4096..8192)): AllShadow -> switches to shadow BDA
    // - slot 2 (SRV [10240..14336)): Mixed -> promotes [12288..14336) in-band & switches to shadow BDA
    // - slot 3 (UAV [16384..20480)): is_uav -> promotes [16384..20480) & switches to shadow BDA
    // - slot 4 (RTAS SRV at slab_va + 4096): is_rtas -> MUST remain raw guest VA untouched!
    shadow_arena.record_gpu_written_range(slab_buf, 4096, 4096);
    shadow_arena.record_gpu_written_range(slab_buf, 10240, 2048);

    let make_heap = |shader_visible: bool| -> Arc<HeapEntry> {
        let flags = if shader_visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        };
        let host_heap = Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&host),
            host.create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                8,
            ))
            .unwrap(),
            Arc::clone(&dev.state.deferred_host_handle_reaper),
        )));
        let (storage, slots) = try_alloc_descriptor_heap_storage(8).unwrap();
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 8,
                flags,
                node_mask: 0,
            },
            host_heap,
            cpu_backing: crate::heap::HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            slots: RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: Default::default(),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        dev.state.descriptors.insert(Arc::clone(&entry)).unwrap();
        entry
    };

    let src_heap = make_heap(false);
    let dst_heap = make_heap(true);

    let views = [
        (0u32, slab_bda, 4096u64, false, false, slab_va),
        (1u32, slab_bda + 4096, 4096u64, false, false, slab_va + 4096),
        (
            2u32,
            slab_bda + 10240,
            4096u64,
            false,
            false,
            slab_va + 10240,
        ),
        (
            3u32,
            slab_bda + 16384,
            4096u64,
            true,
            false,
            slab_va + 16384,
        ),
        (4u32, slab_va + 4096, 4096u64, false, true, slab_va + 4096),
    ];
    for &(slot, addr, size, is_uav, is_rtas, guest_va) in &views {
        let bv = BufferView::raw(addr, size);
        src_heap.slots.write().unwrap()[slot as usize] =
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv));
        src_heap.set_buffer_view_meta(
            slot,
            Some(BufferViewMeta {
                slab_id: Some(slab_buf),
                slab_offset: guest_va - slab_va,
                size,
                stride: 0,
                format: None,
                is_uav,
                is_rtas,
                guest_va,
                guest_host_bda: addr,
                currently_shadow: false,
            }),
        );
    }

    // `CopyDescriptorsSimple` into shader-visible `dst_heap` MUST propagate `BufferViewMeta`!
    let cpu_addr = |h: &HeapEntry| -> usize {
        match &h.cpu_backing {
            crate::heap::HeapCpuBacking::Owned(b) => b.as_ptr() as usize,
            crate::heap::HeapCpuBacking::Placed(p) => p.address,
        }
    };
    let src_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cpu_addr(&src_heap),
    };
    let dst_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cpu_addr(&dst_heap),
    };
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            5,
            dst_cpu,
            src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    for slot in 0..5u32 {
        assert!(
            dst_heap.get_buffer_view_meta(slot).is_some(),
            "slot {slot} meta must propagate across CopyDescriptors"
        );
    }

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    test_host.take_events();

    // `#1072`: recording-time heap reconciliation MUST NOT mutate live GPU-visible descriptor
    // heaps via unsynchronized CPU `memcpy` (`host.write_descriptors`) and MUST NOT promote
    // un-redirected heap slots into `S_shadow`.
    reconcile_heap_buffer_views_for_shadow(
        &*host,
        cmd,
        CommandListKind::Compute,
        &dst_heap,
        &shadow_arena,
    )
    .expect("safe reconcile heap");

    let slot_addr = |slot: usize| -> u64 {
        match dst_heap.slots.read().unwrap()[slot] {
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) => bv.address,
            other => panic!("expected buffer descriptor at slot {slot}, got {other:?}"),
        }
    };
    assert_eq!(slot_addr(0), slab_bda, "AllGuest SRV stays on guest BDA");
    assert_eq!(
        slot_addr(1),
        slab_bda + 4096,
        "live shader-visible heap slot 1 must NOT be mutated in place during recording"
    );
    assert_eq!(
        slot_addr(2),
        slab_bda + 10240,
        "live shader-visible heap slot 2 must NOT be mutated in place during recording"
    );
    assert_eq!(
        slot_addr(3),
        slab_bda + 16384,
        "live shader-visible heap slot 3 must NOT be mutated in place during recording"
    );
    assert_eq!(
        slot_addr(4),
        slab_va + 4096,
        "RTAS SRV must remain raw guest VA untouched"
    );
    for slot in 0..5u32 {
        assert!(
            !dst_heap
                .get_buffer_view_meta(slot)
                .expect("meta preserved")
                .currently_shadow,
            "slot {slot} meta must remain currently_shadow=false when live heap is untouched"
        );
    }
    let rec_evs = test_host.take_events();
    assert!(
        !rec_evs.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::WriteDescriptors(..)
                | ShadowOrderEvent::DescriptorsWritten(_)
                | ShadowOrderEvent::Copy(_)
        )),
        "recording-time heap hook must emit ZERO write_descriptors/copy_buffer calls: {rec_evs:?}"
    );
    assert_eq!(
        dst_heap.last_reconciled_shadow_gen.load(Ordering::Acquire),
        0,
        "recording-time hook must leave last_reconciled_shadow_gen unadvanced so submit-time reconciliation inspects the heap (#1084)"
    );

    // CPU invalidation + re-reconcile emits zero live-heap mutations and preserves metadata.
    assert!(shadow_arena.invalidate_cpu_range(slab_buf, 4096, 4096));
    reconcile_heap_buffer_views_for_shadow(
        &*host,
        cmd,
        CommandListKind::Compute,
        &dst_heap,
        &shadow_arena,
    )
    .expect("reconcile after cpu invalidation");
    assert_eq!(
        slot_addr(1),
        slab_bda + 4096,
        "slot 1 remains on live guest BDA after invalidation"
    );
    assert_eq!(
        slot_addr(4),
        slab_va + 4096,
        "RTAS SRV must still remain untouched"
    );
    let inv_evs = test_host.take_events();
    assert!(
        !inv_evs.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::WriteDescriptors(..) | ShadowOrderEvent::DescriptorsWritten(_)
        )),
        "generation change must emit ZERO write_descriptors calls: {inv_evs:?}"
    );
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_range_ownership_graphics_roots_vb_ib_indirect_copy_tex_and_clear_uav() {
    use crate::cmdlist::copy::{cmd_clear_unordered_access_view_uint, cmd_copy_texture_region};
    use crate::cmdlist::draws::{
        cmd_draw_indexed_instanced, cmd_ia_set_index_buffer, cmd_ia_set_vertex_buffers,
    };
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::cmdlist::roots::{
        cmd_set_graphics_root_shader_resource_view, cmd_set_graphics_root_unordered_access_view,
    };
    use crate::command_signature::{
        IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
    };
    use crate::heap::{
        BufferViewMeta, CpuDescriptorSlot, HeapEntry, try_alloc_descriptor_heap_storage,
    };
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION,
        D3D12_TEXTURE_COPY_LOCATION_UNION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R32_UINT,
    };
    use gantry_host_api::command::{
        BufferFill, DrawIndexedArgs, IndirectArgs, RenderPassDesc, VertexBufferView,
    };
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::pipeline::{
        GraphicsPipelineDesc, PrimitiveTopology, RootParameter, RootSignatureDesc,
    };
    use gantry_host_api::resource::{TextureDesc, TextureUsage};
    use std::sync::atomic::AtomicU64;

    /// Tiny recording host wrapper that enforces Vulkan's render-pass invariant (ZERO `copy_buffer`
    /// or `barriers` while inside a render pass) and captures VB/IB/root/indirect/fill/copy calls.
    struct InvariantHost {
        inner: gantry_host_api::mock::MockHost,
        features: gantry_host_api::device::Features,
        in_pass: AtomicBool,
        copy_in_pass: AtomicBool,
        roots: Mutex<Vec<RootDescriptor>>,
        vbs: Mutex<Vec<(u32, Vec<VertexBufferView>)>>,
        ibs: Mutex<Vec<IndexBufferView>>,
        copies: Mutex<Vec<BufferCopy>>,
        fills: Mutex<Vec<BufferFill>>,
        tex_to_buf: Mutex<Vec<BufferTextureCopy>>,
        buf_to_tex: Mutex<Vec<BufferTextureCopy>>,
        dispatch_indirects: Mutex<Vec<u64>>,
        draw_indirects: Mutex<Vec<IndirectArgs>>,
    }
    impl InvariantHost {
        fn new() -> Self {
            let inner = gantry_host_api::mock::MockHost::new();
            let mut features = inner.features().clone();
            features.transfer_clears_and_resolve = true;
            Self {
                inner,
                features,
                in_pass: AtomicBool::new(false),
                copy_in_pass: AtomicBool::new(false),
                roots: Mutex::new(Vec::new()),
                vbs: Mutex::new(Vec::new()),
                ibs: Mutex::new(Vec::new()),
                copies: Mutex::new(Vec::new()),
                fills: Mutex::new(Vec::new()),
                tex_to_buf: Mutex::new(Vec::new()),
                buf_to_tex: Mutex::new(Vec::new()),
                dispatch_indirects: Mutex::new(Vec::new()),
                draw_indirects: Mutex::new(Vec::new()),
            }
        }
    }
    impl HostGpu for InvariantHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            &self.features
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer)
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<u64> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range)
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture)
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view)
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap)
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range)
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(signature)
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline)
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline)
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list)
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            if self.in_pass.load(Ordering::Acquire) {
                self.copy_in_pass.store(true, Ordering::Release);
            }
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            if self.in_pass.load(Ordering::Acquire) {
                self.copy_in_pass.store(true, Ordering::Release);
            }
            self.copies.lock().unwrap().push(*copy);
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.buf_to_tex.lock().unwrap().push(*copy);
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.tex_to_buf.lock().unwrap().push(*copy);
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
            self.fills.lock().unwrap().push(*fill);
            self.inner.fill_buffer(list, fill)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.in_pass.store(true, Ordering::Release);
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.in_pass.store(false, Ordering::Release);
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
            self.inner.set_blend_factor(list, factor)
        }
        fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
            self.inner.set_stencil_reference(list, reference)
        }
        fn set_depth_bounds(
            &self,
            list: CommandListId,
            min_depth: f32,
            max_depth: f32,
        ) -> GpuResult<()> {
            self.inner.set_depth_bounds(list, min_depth, max_depth)
        }
        fn set_descriptor_heaps(
            &self,
            list: CommandListId,
            heaps: &[DescriptorHeapId],
        ) -> GpuResult<()> {
            self.inner.set_descriptor_heaps(list, heaps)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.roots.lock().unwrap().push(descriptor);
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.vbs.lock().unwrap().push((first_slot, views.to_vec()));
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.ibs.lock().unwrap().push(view);
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
            self.draw_indirects.lock().unwrap().push(args);
            self.inner.draw_indirect(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn dispatch_indirect(&self, list: CommandListId, address: u64) -> GpuResult<()> {
            self.dispatch_indirects.lock().unwrap().push(address);
            self.inner.dispatch_indirect(list, address)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence)
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain)
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = super::indirect_tests::INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let inv_host = Arc::new(InvariantHost::new());
    let host: Arc<dyn HostGpu> = inv_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let descriptors = Arc::new(DescriptorRegistry::new());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        None,
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&shadow_arena));

    let slab_size = 65536u64;
    let slab_va = 0x7_4000_0000u64;
    let slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    shader_read: true,
                    unordered_access: true,
                    constant: true,
                    vertex: true,
                    index: true,
                    indirect: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    // Placed bounds so each root descriptor / VB / IB / indirect buffer has exact tight ranges:
    let _p_srv_guest = buffer_addrs.insert_placed_extent(slab_va, 4096).unwrap();
    let _p_srv_mixed = buffer_addrs
        .insert_placed_extent(slab_va + 6144, 4096)
        .unwrap();
    let _p_uav = buffer_addrs
        .insert_placed_extent(slab_va + 16384, 4096)
        .unwrap();
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;
    // Pre-mark [4096..8192) and [24576..28672) (VB) and [32768..32832) (indirect args) as Shadow!
    shadow_arena.record_gpu_written_range(slab_buf, 4096, 4096);
    shadow_arena.record_gpu_written_range(slab_buf, 24576, 4096);
    shadow_arena.record_gpu_written_range(slab_buf, 32768, 64);

    // 1. Graphics pipeline with SRV(0)=AllGuest, SRV(1)=Mixed, UAV(2)=promote + shadowed VB + guest IB!
    let gfx_rs_params = [
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Srv {
            shader_register: 1,
            register_space: 0,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let gfx_rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&gfx_rs_params))
        .unwrap();
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let gfx_tmpl = Arc::new(GraphicsPipelineTemplate::new(
        gfx_rs_id,
        Arc::new(spirv.to_vec()),
        Arc::new(spirv.to_vec()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        Default::default(),
        Default::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    ));
    let gfx_pso_id = gfx_tmpl
        .get_or_create_owned(&host, &handle_reaper, PrimitiveTopology::TriangleList)
        .unwrap()
        .id();
    let gfx_root_meta = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_pso = Some(crate::cmdlist::recording::BoundGraphicsPso::Vertex(
            gfx_tmpl,
        ));
        rec.bound_graphics_variant = Some(gfx_pso_id);
        rec.graphics_root.params = gfx_root_meta.clone();
        rec.graphics_root.pso_params = Some(Arc::new(gfx_root_meta));
        rec.viewports.push(Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
    }
    let vb = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: slab_va + 24576,
        size_in_bytes: 4096,
        stride_in_bytes: 16,
    };
    let ib = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: slab_va + 28672,
        size_in_bytes: 256,
        format: DXGI_FORMAT_R32_UINT,
    };
    unsafe {
        cmd_ia_set_vertex_buffers(cl.as_void_ptr(), 0, 1, &vb);
        cmd_ia_set_index_buffer(cl.as_void_ptr(), &ib);
        cmd_set_graphics_root_shader_resource_view(cl.as_void_ptr(), 0, slab_va);
        cmd_set_graphics_root_shader_resource_view(cl.as_void_ptr(), 1, slab_va + 6144);
        cmd_set_graphics_root_unordered_access_view(cl.as_void_ptr(), 2, slab_va + 16384);
        cmd_draw_indexed_instanced(cl.as_void_ptr(), 3, 1, 0, 0, 0);
    }
    assert!(
        !inv_host.copy_in_pass.load(Ordering::Acquire),
        "Vulkan invariant: shadow gap copies & barriers must NEVER execute inside a render pass!"
    );
    {
        let roots = inv_host.roots.lock().unwrap();
        let r0 = roots.iter().rfind(|r| r.parameter == 0).unwrap();
        let r1 = roots.iter().rfind(|r| r.parameter == 1).unwrap();
        let r2 = roots.iter().rfind(|r| r.parameter == 2).unwrap();
        assert_eq!(
            r0.address, slab_bda,
            "graphics AllGuest SRV stays guest BDA"
        );
        assert_eq!(
            r1.address,
            shadow_bda + 6144,
            "graphics Mixed SRV routes to shadow BDA"
        );
        assert_eq!(
            r2.address,
            shadow_bda + 16384,
            "graphics UAV routes to shadow BDA"
        );
    }
    // VB was Shadow -> routed to `shadow_buf`; IB was Guest -> stayed on `slab_buf`!
    assert_eq!(
        inv_host.vbs.lock().unwrap().last().unwrap().1[0].buffer,
        shadow_buf
    );
    assert_eq!(
        inv_host.ibs.lock().unwrap().last().unwrap().buffer,
        slab_buf
    );

    // 2. Graphics `ExecuteIndirect(Draw)` with shadowed arg buffer at offset 32768 routes to
    //    `shadow_bda + 32768` with barrier emitted outside render pass!
    let tracker = Arc::new(UploadTracker::default());
    let slab_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        slab_va,
        &tracker,
    );
    let sig_dev = crate::device::create_device(Arc::clone(&host));
    let draw_sig = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Draw],
            root_signature: None,
        },
    );
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig.as_void_ptr(),
            1,
            slab_res.as_void_ptr(),
            32768,
            std::ptr::null_mut(),
            0,
        );
    }
    assert!(
        !inv_host.copy_in_pass.load(Ordering::Acquire),
        "indirect shadow barrier must NEVER execute inside a render pass!"
    );
    assert_eq!(
        inv_host
            .draw_indirects
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .address,
        shadow_bda + 32768
    );

    // 3. Compute `ExecuteIndirect(Dispatch)` with shadowed arg buffer at offset 32768 routes to
    //    `shadow_bda + 32768`!
    let (cs_rs, cs_pso) = make_dummy_compute_pipeline(&host, &handle_reaper, &[]);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&cs_rs);
        rec.compute_pso = Some(cs_pso);
    }
    let disp_sig = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 12,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Dispatch],
            root_signature: None,
        },
    );
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            disp_sig.as_void_ptr(),
            1,
            slab_res.as_void_ptr(),
            32768,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(
        *inv_host.dispatch_indirects.lock().unwrap().last().unwrap(),
        shadow_bda + 32768
    );

    // 4. `CopyTextureRegion` Tex->Buf (dst at 40960) promotes to shadow & copies to `shadow_buf`,
    //    and Buf->Tex (src at 40960) reads back from `shadow_buf`!
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let tex_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ..Default::default()
    };
    let tex_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        tex_desc,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );
    let tex_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: tex_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    let buf_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: slab_res.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 40960,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
        },
    };
    unsafe {
        cmd_copy_texture_region(
            cl.as_void_ptr(),
            &buf_loc,
            0,
            0,
            0,
            &tex_loc,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl.as_void_ptr(),
            &tex_loc,
            0,
            0,
            0,
            &buf_loc,
            std::ptr::null(),
        );
    }
    assert_eq!(
        inv_host.tex_to_buf.lock().unwrap().last().unwrap().buffer,
        shadow_buf
    );
    assert_eq!(
        inv_host.buf_to_tex.lock().unwrap().last().unwrap().buffer,
        shadow_buf
    );

    // 5. `ClearUnorderedAccessViewUint` on shadowed UMA buffer (`MemoryClass::Upload`) does NOT
    //    return early, promotes `[49152..53248)` via `FullOverwrite` (zero gap copies!), and emits
    //    `fill_buffer` on `shadow_buf`!
    let (storage, mut slots) = try_alloc_descriptor_heap_storage(4).unwrap();
    slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(
        shadow_bda + 49152,
        4096,
    )));
    let sv_heap = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&host),
            host.create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                4,
            ))
            .unwrap(),
            Arc::clone(&handle_reaper),
        ))),
        cpu_backing: crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(
            storage,
        )),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    sv_heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 49152,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: slab_va + 49152,
            guest_host_bda: slab_bda + 49152,
            currently_shadow: true,
        }),
    );
    let heap_id = descriptors.insert(Arc::clone(&sv_heap)).expect("reg heap");
    let gpu_handle = crate::heap::encode_gpu_handle(heap_id, 0);
    let cpu_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: match &sv_heap.cpu_backing {
            crate::heap::HeapCpuBacking::Owned(b) => b.as_ptr() as usize,
            crate::heap::HeapCpuBacking::Placed(p) => p.address,
        },
    };
    let copies_before_clear = inv_host.copies.lock().unwrap().len();
    let clear_val = [0xCAFE_BABEu32, 0, 0, 0];
    unsafe {
        cmd_clear_unordered_access_view_uint(
            cl.as_void_ptr(),
            gpu_handle,
            cpu_handle,
            slab_res.as_void_ptr(),
            &clear_val,
            0,
            std::ptr::null(),
        );
    }
    assert_eq!(
        inv_host.copies.lock().unwrap().len(),
        copies_before_clear,
        "FullOverwrite ClearUAV must emit ZERO gap pre-copies!"
    );
    let last_fill = *inv_host
        .fills
        .lock()
        .unwrap()
        .last()
        .expect("shadow fill_buffer");
    assert_eq!(last_fill.buffer, shadow_buf);
    assert_eq!(last_fill.offset, 49152);
    assert_eq!(last_fill.size, 4096);
    assert_eq!(last_fill.data, 0xCAFE_BABE);
}

#[test]
fn shadow_arena_cap_merge_copies_gaps_under_read_modify_write_and_full_overwrite() {
    use crate::cmdlist::shadow_arena::{MAX_OWNERSHIP_RANGES, PromoteMode, SlabOwnershipMap};
    use gantry_host_api::command::BufferRange;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // 1. Pure `SlabOwnershipMap::plan_cap_merge_gaps` check at small deterministic `max_ranges = 4`
    //    (choosing the smallest adjacent gap deterministically).
    let mut small_map = SlabOwnershipMap::with_max_ranges(65536, 4);
    // 4 disjoint ranges:
    //   [0..100), gap 500 -> [600..700), gap 100 -> [800..900), gap 1000 -> [1900..2000)
    assert!(small_map.promote(0, 100, &mut |_, _| 0));
    assert!(small_map.promote(600, 700, &mut |_, _| 0));
    assert!(small_map.promote(800, 900, &mut |_, _| 0));
    assert!(small_map.promote(1900, 2000, &mut |_, _| 0));
    assert_eq!(small_map.plan_cap_merge_gaps(3000, 3100), vec![(700, 800)]);

    // 2. End-to-end `ShadowArenaOwner::promote_range_to_shadow` across a multi-chunk slab
    //    (`max_buffer_bytes = 4096`) where the merged cap gap straddles the chunk boundary
    //    `4096`, testing BOTH `ReadModifyWrite` AND `FullOverwrite`!
    let test_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(4096));
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );

    let slab_size = 16 * 1024u64; // 4 chunks of 4096 bytes each
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(0x7_8000_0000, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    assert_eq!(entry.chunks.len(), 4);
    entry.set_max_ownership_ranges_for_test(4);

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // Seed 4 disjoint ranges so the smallest gap `[4000..4200)` crosses the chunk 0/1 boundary
    // at byte 4096!
    //   R0: [0..512)          (gap to R1 = 3388)
    //   R1: [3900..4000)      (gap to R2 = 200, crossing chunk boundary 4096!)
    //   R2: [4200..4300)      (gap to R3 = 3700)
    //   R3: [8000..8100)
    for &(off, len) in &[(0u64, 512u64), (3900, 100), (4200, 100), (8000, 100)] {
        assert!(
            shadow_arena
                .promote_range_to_shadow(
                    &*host,
                    cmd,
                    CommandListKind::Compute,
                    slab_buf,
                    off,
                    len,
                    PromoteMode::FullOverwrite,
                )
                .expect("seed promote")
        );
    }
    assert_eq!(entry.shadow_ranges_snapshot().len(), 4);
    // `record_gpu_written_range` (no cmdlist) MUST refuse to silently absorb uncopied cap-merge gaps!
    shadow_arena.record_gpu_written_range(slab_buf, 12000, 100);
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(0, 512), (3900, 4000), (4200, 4300), (8000, 8100)]
    );

    // 2a. Trigger cap overflow under `PromoteMode::FullOverwrite` for `[12000..12100)`:
    //     `[12000..12100)` skips pre-copy, BUT the absorbed guest gap `[4000..4200)` MUST be
    //     copied `guest -> shadow` split cleanly at chunk boundary 4096:
    //     `[4000..4096)` -> chunk 0 @ 4000 (96 B) and `[4096..4200)` -> chunk 1 @ 0 (104 B)!
    //     Use `promote_range_to_shadow_immediate` to assert exact in-band copy emission (`#1095`).
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow_immediate(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                12000,
                100,
                PromoteMode::FullOverwrite,
            )
            .expect("full-overwrite cap promote")
    );
    let fo_copies = test_host.captured_buffer_copies.lock().unwrap().clone();
    assert_eq!(
        fo_copies,
        vec![
            BufferCopy::new(
                BufferRange::new(slab_buf, 4000, 96),
                entry.chunks[0].buffer_id,
                4000,
            ),
            BufferCopy::new(
                BufferRange::new(slab_buf, 4096, 104),
                entry.chunks[1].buffer_id,
                0,
            ),
        ],
        "FullOverwrite cap merge MUST emit chunk-split guest->shadow copies for absorbed gap [4000..4200)"
    );
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(0, 512), (3900, 4300), (8000, 8100), (12000, 12100)]
    );

    // 2b. Trigger cap overflow under `PromoteMode::ReadModifyWrite` for `[15000..15100)`:
    //     Smallest gap among R0..R4 is `[512..3900)` (3388 B) vs `[4300..8000)` (3700 B) vs
    //     `[8100..12000)` (3900 B) vs `[12100..15000)` (2900 B)!
    //     Smallest gap is `[12100..15000)` (2900 B, inside chunk 2 `[8192..12288)` and chunk 3
    //     `[12288..16384)` -> splits at 12288!), AND `ReadModifyWrite` MUST ALSO copy
    //     `[15000..15100)` (which coalesces adjacent with `[12100..15000)` -> `[12100..15100)`!).
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow_immediate(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                15000,
                100,
                PromoteMode::ReadModifyWrite,
            )
            .expect("rmw cap promote")
    );
    let rmw_copies = test_host.captured_buffer_copies.lock().unwrap().clone();
    assert_eq!(
        rmw_copies,
        vec![
            BufferCopy::new(
                BufferRange::new(slab_buf, 12100, 188),
                entry.chunks[2].buffer_id,
                12100 - 8192,
            ),
            BufferCopy::new(
                BufferRange::new(slab_buf, 12288, 15100 - 12288),
                entry.chunks[3].buffer_id,
                0,
            ),
        ],
        "ReadModifyWrite cap merge MUST copy BOTH the target range and the absorbed cap-merge gap"
    );
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(0, 512), (3900, 4300), (8000, 8100), (12000, 15100)]
    );

    // 2c. Concurrent race-window retry test: while `promote_range_to_shadow` is outside the
    //     ownership lock emitting its initial `ReadModifyWrite` gap copy, inject a concurrent
    //     range that pushes the map to `max_ranges = 4` so a brand-new cap-merge gap is needed!
    //     `promote_range_to_shadow` MUST retry and emit a `guest -> shadow` copy for the newly
    //     discovered cap-merge gap BEFORE committing `Shadow` ownership!
    let race_slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(0x7_8500_0000, slab_size, race_slab);
    let race_entry = shadow_arena
        .ensure_shadow(race_slab)
        .expect("race shadow")
        .entry;
    race_entry.set_max_ownership_ranges_for_test(4);
    for &(off, len) in &[(0u64, 100u64), (1000, 100), (1200, 100)] {
        assert!(race_entry.record_written_range(off, len));
    }
    // Currently 3 ranges: promoting `[8000..8100)` initially plans NO cap-merge gap, ONLY
    // `promote_gap = [8000..8100)`. During that `copy_buffer`, concurrently insert `[4000..4100)`
    // (bringing map to 4 ranges), so committing `[8000..8100)` now requires merging `[1000..1100)`
    // and `[1200..1300)` across gap `[1100..1200)`!
    let race_entry_cb = Arc::clone(&race_entry);
    let injected = Arc::new(AtomicBool::new(false));
    let injected_cb = Arc::clone(&injected);
    *test_host.on_copy_buffer.lock().unwrap() = Some(Box::new(move |_| {
        if !injected_cb.swap(true, Ordering::AcqRel) {
            assert!(race_entry_cb.record_written_range(4000, 100));
        }
    }));
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow_immediate(
                &*host,
                cmd,
                CommandListKind::Compute,
                race_slab,
                8000,
                100,
                PromoteMode::ReadModifyWrite,
            )
            .expect("race promote")
    );
    *test_host.on_copy_buffer.lock().unwrap() = None;
    assert!(injected.load(Ordering::Acquire));
    let race_copies = test_host.captured_buffer_copies.lock().unwrap().clone();
    assert_eq!(
        race_copies,
        vec![
            BufferCopy::new(
                BufferRange::new(race_slab, 8000, 100),
                race_entry.chunks[1].buffer_id,
                8000 - 4096,
            ),
            BufferCopy::new(
                BufferRange::new(race_slab, 1100, 100),
                race_entry.chunks[0].buffer_id,
                1100,
            ),
        ],
        "concurrent cap-merge gap [1100..1200) MUST be copied in-band on retry before committing Shadow!"
    );
    assert_eq!(
        race_entry.shadow_ranges_snapshot(),
        vec![(0, 100), (1000, 1300), (4000, 4100), (8000, 8100)]
    );

    // 3. Real `MAX_OWNERSHIP_RANGES` (4096) overflow stress test verifying ZERO uncopied guest
    //    gap bytes ever transition to `RangeOwner::Shadow` under both `ReadModifyWrite` and
    //    `FullOverwrite`!
    let big_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024));
    let bhost: Arc<dyn HostGpu> = big_host.clone();
    let big_addrs = Arc::new(BufferAddressRegistry::default());
    let big_reaper = Arc::new(DeferredBufferReaper::new_detached());
    let big_sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&bhost),
        Arc::clone(&big_addrs),
        Arc::clone(&big_reaper),
    ));
    let big_slab_size = (MAX_OWNERSHIP_RANGES as u64 + 16) * 64;
    let big_slab = make_slab_buf(&*bhost, big_slab_size);
    big_addrs.insert_uma_slab(0x7_9000_0000, big_slab_size, big_slab);
    let big_entry = big_sa.ensure_shadow(big_slab).expect("big shadow").entry;
    let big_cmd = bhost.create_command_list(CommandListKind::Compute).unwrap();
    bhost.begin_command_list(big_cmd).unwrap();

    // Track every slab byte initialized in `S_shadow` (either copied from guest OR explicitly
    // overwritten by a `FullOverwrite` target range).
    let mut initialized = vec![false; big_slab_size as usize];
    for i in 0..(MAX_OWNERSHIP_RANGES as u64 + 8) {
        let start = i * 64;
        let len = 16u64;
        let mode = if i % 2 == 0 {
            PromoteMode::FullOverwrite
        } else {
            PromoteMode::ReadModifyWrite
        };
        big_host.captured_buffer_copies.lock().unwrap().clear();
        assert!(
            big_sa
                .promote_range_to_shadow_immediate(
                    &*bhost,
                    big_cmd,
                    CommandListKind::Compute,
                    big_slab,
                    start,
                    len,
                    mode,
                )
                .expect("cap stress promote")
        );
        let emitted = big_host.captured_buffer_copies.lock().unwrap().clone();
        for copy in &emitted {
            assert_eq!(copy.src.buffer, big_slab);
            let s = copy.src.offset as usize;
            let e = (copy.src.offset + copy.src.size) as usize;
            initialized[s..e].fill(true);
        }
        if mode == PromoteMode::FullOverwrite {
            initialized[start as usize..(start + len) as usize].fill(true);
            if i >= MAX_OWNERSHIP_RANGES as u64 {
                assert!(
                    !emitted.is_empty(),
                    "FullOverwrite exceeding MAX_OWNERSHIP_RANGES MUST emit gap copy for absorbed gap"
                );
            }
        }
    }
    assert!(big_entry.shadow_ranges_snapshot().len() <= MAX_OWNERSHIP_RANGES);
    for (s, e) in big_entry.shadow_ranges_snapshot() {
        for off in s..e {
            assert!(
                initialized[off as usize],
                "uncopied guest byte at offset {off} transitioned to RangeOwner::Shadow!"
            );
        }
    }

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
    bhost.end_command_list(big_cmd).unwrap();
    bhost.destroy_command_list(big_cmd);
}

#[test]
fn shadow_arena_mixed_4kib_page_subpage_clamped_hashing_and_pinner_fail_closed() {
    use crate::cmdlist::shadow_arena::PromoteMode;
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use gantry_host_api::command::BufferRange;

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct TestPinner;
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    let slab_size = 2 * 4096u64;
    let mut guest_ram = vec![0x33u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (base_va..base_va + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });

    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_guest_memory_hooks(Some(Arc::clone(&va_query)), Some(Arc::new(TestPinner))),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    ));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let dst_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // 1. Mixed-ownership 4 KiB page 0: GPU owns `[0..512)` (`RangeOwner::Shadow`), CPU owns
    //    `[2048..2560)` (`RangeOwner::Guest`).
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                0,
                512,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote [0..512)")
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 512)]);

    // Coherent zero-copy CPU write to `[2048..2560)` on the SAME 4 KiB page 0 (no Unmap):
    for byte in &mut guest_ram[2048..2560] {
        *byte = 0xAA;
    }
    shadow_arena.advance_reconcile_epoch();
    assert_eq!(
        shadow_arena.reconcile_coherent_cpu_writes(),
        0,
        "CPU write to Guest region [2048..2560) in page 0 MUST NOT invalidate Shadow [0..512)!"
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 512)]);

    // CopyBufferRegion reads `[0..512)` from `shadow_buf` and `[2048..2560)` from live `slab_buf`,
    // and VA table maps `[0..512)` to `shadow_bda` and `[2048..2560)` to `slab_bda + 2048`!
    let copy_plan = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0, dst_buf, 0, 2560)
        .expect("plan mixed page 0");
    assert_eq!(
        copy_plan.copies,
        vec![
            BufferCopy::new(BufferRange::new(shadow_buf, 0, 512), dst_buf, 0),
            BufferCopy::new(BufferRange::new(slab_buf, 512, 2048), dst_buf, 512),
        ]
    );
    va_table.sync_shadow_safe_snapshot().expect("va sync mixed");
    let snap = va_table.latest_shadow_safe_snapshot().unwrap();
    assert!(matches!(
        snap.lookup_guest_va(base_va, 512),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(base_va + 2048, 512),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == slab_bda + 2048
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));

    // 2. Promote full page 0 `[0..4096)`, then split via explicit `invalidate_cpu_range` of
    //    `[512..768)` into `[0..512)` + `[768..4096)`.
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                0,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote [0..4096)")
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 4096)]);
    assert!(shadow_arena.invalidate_cpu_range(slab_buf, 512, 256));
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 512), (768, 4096)]);

    // Coherent CPU write into `[512..768)` MUST preserve BOTH `[0..512)` AND `[768..4096)`!
    for byte in &mut guest_ram[512..768] {
        *byte = 0x5C;
    }
    shadow_arena.advance_reconcile_epoch();
    assert_eq!(
        shadow_arena.reconcile_coherent_cpu_writes(),
        0,
        "CPU write into invalidated gap [512..768) MUST preserve both [0..512) and [768..4096)"
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 512), (768, 4096)]);

    // 3. Coherent CPU write directly into `[0..512)` queues ONLY `[0..512)` to be copied again;
    //    both ranges stay `RangeOwner::Shadow`.
    guest_ram[100] ^= 0xFF;
    shadow_arena.advance_reconcile_epoch();
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 1);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 512), (768, 4096)]);
    assert!(shadow_arena.has_written_copy(slab_buf, 100));
    assert!(!shadow_arena.has_written_copy(slab_buf, 1000));

    // 4. Mid-page growth re-hashing: promoting `[512..768)` merges both into `[0..4096)` and
    //    refreshes page 0's clamped hash over `[0..4096)` so a subsequent
    //    coherent CPU write inside `[512..768)` is accurately detected!
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                512,
                256,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote [512..768)")
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 4096)]);
    guest_ram[600] ^= 0x77;
    shadow_arena.advance_reconcile_epoch();
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 1);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 4096)]);
    assert!(shadow_arena.has_written_copy(slab_buf, 600));

    // 5. Fail-closed without `GuestMemoryPinner`: even if `virtual_allocation_query` reports an
    //    unmapped sentinel address as committed+readable, `ShadowArenaOwner` with
    //    `memory_pinner == None` MUST fail closed to `PAGE_HASH_UNTRACKED` without dereferencing!
    let unmapped_sentinel_va: u64 = 0x1000_0000;
    let fake_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (unmapped_sentinel_va..unmapped_sentinel_va + 4096).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: unmapped_sentinel_va as usize,
                allocation_size: 4096,
                region_base: unmapped_sentinel_va as usize,
                region_size: 4096,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let no_pin_addrs = Arc::new(BufferAddressRegistry::default());
    let no_pin_sa = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&no_pin_addrs),
            Arc::clone(&reaper),
        )
        .with_guest_memory_hooks(Some(fake_query), None),
    );
    let no_pin_slab = make_slab_buf(&*host, 4096);
    no_pin_addrs.insert_uma_slab(unmapped_sentinel_va, 4096, no_pin_slab);
    let _ = no_pin_sa.ensure_shadow(no_pin_slab).expect("no_pin shadow");
    assert!(
        no_pin_sa
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                no_pin_slab,
                0,
                512,
                PromoteMode::FullOverwrite,
            )
            .expect("no_pin promote")
    );
    assert_eq!(no_pin_sa.reconcile_coherent_cpu_writes_force(), 0);
    assert!(no_pin_sa.invalidate_cpu_range(no_pin_slab, 128, 128));

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_boundary_expand_reconciles_prior_coherent_cpu_write_before_rebaselining() {
    use crate::cmdlist::shadow_arena::{
        PromoteMode, RangeClassification, SlabOwnershipMap, hash_page_bytes,
    };
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use gantry_host_api::command::BufferRange;

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct TestPinner;
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // 1. Pure `SlabOwnershipMap::promote` unit check (plain adjacent expand + partial overlap):
    {
        let mut guest = vec![0x11u8; 8192];
        let mut map = SlabOwnershipMap::new(8192);
        assert!(map.promote(0, 100, &mut |s, e| hash_page_bytes(
            &guest[s as usize..e as usize]
        )));
        // Coherent CPU write modifies `[0..100)` BEFORE any reconcile call.
        guest[50] = 0xEE;
        // Promoting adjacent `[100..200)` MUST detect the CPU write on `[0..100)`, invalidate
        // `[0..100)` back to `RangeOwner::Guest`, and promote ONLY `[100..200)`.
        assert!(map.promote(100, 200, &mut |s, e| hash_page_bytes(
            &guest[s as usize..e as usize]
        )));
        assert_eq!(map.classify(0, 100), RangeClassification::AllGuest);
        assert_eq!(map.classify(100, 200), RangeClassification::AllShadow);
        assert_eq!(
            map.ranges()
                .iter()
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
            vec![(100, 200)]
        );

        // Partial overlap `[150..300)` after a CPU write to `[100..200)` invalidates `[100..200)`
        // first, leaving `[100..150)` as `Guest` and promoting `[150..300)` to `Shadow`.
        guest[120] = 0xDD;
        assert!(map.promote(150, 300, &mut |s, e| hash_page_bytes(
            &guest[s as usize..e as usize]
        )));
        assert_eq!(map.classify(100, 150), RangeClassification::AllGuest);
        assert_eq!(map.classify(150, 300), RangeClassification::AllShadow);
        assert_eq!(
            map.ranges()
                .iter()
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
            vec![(150, 300)]
        );

        // Unmodified boundary `[150..300)` still coalesces cleanly with adjacent `[300..400)`.
        assert!(map.promote(300, 400, &mut |s, e| hash_page_bytes(
            &guest[s as usize..e as usize]
        )));
        assert_eq!(
            map.ranges()
                .iter()
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
            vec![(150, 400)]
        );
    }

    // 2. End-to-end `ShadowArenaOwner::promote_range_to_shadow` (plain expand + overlapping RMW +
    //    FullOverwrite):
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    let slab_size = 2 * 4096u64;
    let mut guest_ram = vec![0x22u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (base_va..base_va + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });

    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_guest_memory_hooks(Some(Arc::clone(&va_query)), Some(Arc::new(TestPinner))),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    ));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let slab_buf = make_slab_buf(&*host, slab_size);
    let dst_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // 2a. Promote `[0..100)`, coherent CPU write to `[0..100)`, then promote adjacent `[100..200)`
    //     BEFORE submit reconcile -> `[0..100)` stays `RangeOwner::Shadow` and MUST be queued to be
    //     copied again before the next batch, since recorded lists may read it there.
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                0,
                100,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote [0..100)")
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 100)]);

    for b in &mut guest_ram[0..100] {
        *b = 0xAA;
    }
    let inv_before = shadow_arena
        .ownership_telemetry()
        .coherent_page_invalidations;
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                100,
                100,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote adjacent [100..200)")
    );
    assert_eq!(
        shadow_arena
            .ownership_telemetry()
            .coherent_page_invalidations,
        inv_before + 1
    );
    assert_eq!(entry.classify_range(0, 100), RangeClassification::AllShadow);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 200)]);
    assert!(shadow_arena.has_written_copy(slab_buf, 0));

    let copy_plan = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0, dst_buf, 0, 200)
        .expect("plan after plain-expand reconcile");
    assert_eq!(
        copy_plan.copies,
        vec![BufferCopy::new(
            BufferRange::new(shadow_buf, 0, 200),
            dst_buf,
            0
        )],
        "[0..200) reads the shadow, which the queued copy brings up to date"
    );
    va_table.sync_shadow_safe_snapshot().expect("va sync");
    let snap = va_table.latest_shadow_safe_snapshot().unwrap();
    assert!(matches!(
        snap.lookup_guest_va(base_va, 100),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(base_va + 100, 100),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 100
                && (flags & crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // 2b. Overlapping `ReadModifyWrite` promotion `[0..300)` after coherent CPU write to `[100..200)`:
    //     `[100..200)` MUST be invalidated FIRST so the in-band `guest -> shadow` copy covers the
    //     ENTIRE `[0..300)` (bringing fresh CPU bytes from `[100..200)` into `S_shadow`) instead
    //     of skipping `[100..200)`!
    guest_ram[150] = 0xBB;
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow_immediate(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                0,
                300,
                PromoteMode::ReadModifyWrite,
            )
            .expect("overlapping rmw promote [0..300)")
    );
    assert_eq!(
        *test_host.captured_buffer_copies.lock().unwrap(),
        vec![BufferCopy::new(
            BufferRange::new(slab_buf, 0, 300),
            shadow_buf,
            0,
        )],
        "invalidated [100..200) MUST be re-copied guest->shadow inside overlapping RMW [0..300)!"
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 300)]);

    // 2c. Adjacent `FullOverwrite` promotion `[300..400)` after coherent CPU write to `[0..300)`:
    //     `[0..300)` stays `RangeOwner::Shadow` and is queued to be copied again.
    guest_ram[10] = 0xCC;
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                300,
                100,
                PromoteMode::FullOverwrite,
            )
            .expect("adjacent full-overwrite promote [300..400)")
    );
    assert!(
        test_host.captured_buffer_copies.lock().unwrap().is_empty(),
        "FullOverwrite [300..400) needs no pre-copy"
    );
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 400)]);
    assert!(shadow_arena.has_written_copy(slab_buf, 10));
    assert!(!shadow_arena.has_written_copy(slab_buf, 300));

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_cap_merge_reconciles_prior_coherent_cpu_write_before_rebaselining() {
    use crate::cmdlist::shadow_arena::{
        PromoteMode, RangeClassification, SlabOwnershipMap, hash_page_bytes,
    };
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use gantry_host_api::command::BufferRange;

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct TestPinner;
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // 1. Pure `SlabOwnershipMap::promote` cap-merge unit check:
    {
        let mut guest = vec![0x33u8; 32 * 1024];
        let mut map = SlabOwnershipMap::with_max_ranges(32 * 1024, 3);
        // Fill `max_ranges = 3`: `[0..100)`, `[200..300)` (smallest gap = 100), `[8192..8292)`.
        for &(s, e) in &[(0u64, 100u64), (200, 300), (8192, 8292)] {
            assert!(map.promote(s, e, &mut |a, b| hash_page_bytes(
                &guest[a as usize..b as usize]
            )));
        }
        // Coherent CPU write modifies `[0..100)` BEFORE submit reconcile.
        guest[42] = 0xF1;
        // Promote disjoint `[16384..16484)` (would trigger cap-merge of `[0..100)` + `[200..300)`).
        assert!(map.promote(16384, 16484, &mut |a, b| hash_page_bytes(
            &guest[a as usize..b as usize]
        )));
        assert_eq!(map.classify(0, 100), RangeClassification::AllGuest);
        assert_eq!(
            map.ranges()
                .iter()
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
            vec![(200, 300), (8192, 8292), (16384, 16484)]
        );
    }

    // 2. End-to-end `ShadowArenaOwner::promote_range_to_shadow` cap-merge paths:
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    let slab_size = 32 * 1024u64;
    let mut guest_ram = vec![0x44u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (base_va..base_va + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });

    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_guest_memory_hooks(Some(Arc::clone(&va_query)), Some(Arc::new(TestPinner))),
    );

    let slab_buf = make_slab_buf(&*host, slab_size);
    let dst_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // 2a. Single-page cap-merge invalidation: fill `max_ranges = 3` with `[0..100)`, `[200..300)`,
    //     and `[8192..8292)`. Coherent CPU write modifies `[0..100)` BEFORE submit reconcile.
    //     Promoting `[16384..16484)` MUST detect the CPU write on `[0..100)`, invalidate `[0..100)`
    //     back to `RangeOwner::Guest`, and leave `[0..100)` serving fresh CPU bytes (never stale
    //     `S_shadow`!).
    entry.set_max_ownership_ranges_for_test(3);
    for &(off, len) in &[(0u64, 100u64), (200, 100), (8192, 100)] {
        assert!(
            shadow_arena
                .promote_range_to_shadow(
                    &*host,
                    cmd,
                    CommandListKind::Compute,
                    slab_buf,
                    off,
                    len,
                    PromoteMode::FullOverwrite,
                )
                .expect("seed cap range")
        );
    }
    guest_ram[25] = 0xE7;
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                16384,
                100,
                PromoteMode::FullOverwrite,
            )
            .expect("cap-merge trigger promote")
    );
    assert_eq!(
        entry.shadow_ranges_snapshot(),
        vec![(0, 300), (8192, 8292), (16384, 16484)]
    );
    assert!(shadow_arena.has_written_copy(slab_buf, 42));
    assert!(
        test_host.captured_buffer_copies.lock().unwrap().is_empty(),
        "the written page and the cap-merge gap are queued for the pre-submit flush"
    );
    let plan_after = shadow_arena
        .plan_shadow_aware_buffer_copies(slab_buf, 0, dst_buf, 0, 300)
        .expect("plan after cap-merge reconcile");
    assert_eq!(
        plan_after.copies,
        vec![BufferCopy::new(
            BufferRange::new(shadow_buf, 0, 300),
            dst_buf,
            0
        )],
        "[0..300) reads the shadow, which the queued copies bring up to date"
    );

    // 2b. Multi-page cap-merge where `max_ranges = 2` STILL overflows after boundary invalidation:
    //     Seed `[0..4200)` (page 0 `[0..4096)` + page 1 `[4096..4200)`) and `[4300..4400)`.
    //     Coherent CPU write modifies `guest_ram[4150]` (inside `[4096..4200)`).
    //     Promoting `[16384..16484)` (`FullOverwrite`) MUST invalidate `[4096..4200)` FIRST (trimming
    //     `[0..4200)` to `[0..4096)`), then re-plan the cap-merge gap as `[4096..4300)` (NOT just
    //     `[4200..4300)`!) and copy ALL of `[4096..4300)` `guest -> shadow` in-band BEFORE
    //     re-baselining page 1!
    let slab2_buf = make_slab_buf(&*host, slab_size);
    let mut guest_ram2 = vec![0x55u8; slab_size as usize];
    let base_va2 = guest_ram2.as_mut_ptr() as u64;
    let va_query2: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (base_va2..base_va2 + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va2 as usize,
                allocation_size: slab_size as usize,
                region_base: base_va2 as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let addrs2 = Arc::new(BufferAddressRegistry::default());
    let sa2 = Arc::new(
        ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&addrs2), Arc::clone(&reaper))
            .with_device_timeline(Arc::clone(&timeline))
            .with_guest_memory_hooks(Some(va_query2), Some(Arc::new(TestPinner))),
    );
    addrs2.insert_uma_slab(base_va2, slab_size, slab2_buf);
    let entry2 = sa2.ensure_shadow(slab2_buf).expect("shadow2").entry;
    let shadow2_buf = entry2.chunks[0].buffer_id;
    entry2.set_max_ownership_ranges_for_test(2);

    assert!(
        sa2.promote_range_to_shadow(
            &*host,
            cmd,
            CommandListKind::Compute,
            slab2_buf,
            0,
            4200,
            PromoteMode::FullOverwrite,
        )
        .expect("seed [0..4200)")
    );
    assert!(
        sa2.promote_range_to_shadow(
            &*host,
            cmd,
            CommandListKind::Compute,
            slab2_buf,
            4300,
            100,
            PromoteMode::FullOverwrite,
        )
        .expect("seed [4300..4400)")
    );

    // Coherent CPU write inside `[4096..4200)` (page 1 tail of `[0..4200)`):
    guest_ram2[4150] = 0x9D;
    test_host.captured_buffer_copies.lock().unwrap().clear();
    assert!(
        sa2.promote_range_to_shadow_immediate(
            &*host,
            cmd,
            CommandListKind::Compute,
            slab2_buf,
            16384,
            100,
            PromoteMode::FullOverwrite,
        )
        .expect("multi-page cap-merge promote")
    );
    assert_eq!(
        *test_host.captured_buffer_copies.lock().unwrap(),
        vec![BufferCopy::new(
            BufferRange::new(slab2_buf, 4096, 204),
            shadow2_buf,
            4096,
        )],
        "invalidated [4096..4200) MUST be re-copied guest->shadow together with [4200..4300) as [4096..4300) before re-baselining!"
    );
    assert_eq!(
        entry2.shadow_ranges_snapshot(),
        vec![(0, 4400), (16384, 16484)]
    );

    // Page 0 (`[0..4096)`) preserved its original baseline hash: a coherent CPU write to page 0
    // is still accurately detected by subsequent reconcile!
    guest_ram2[10] = 0x7A;
    sa2.advance_reconcile_epoch();
    assert_eq!(sa2.reconcile_coherent_cpu_writes(), 1);
    assert_eq!(
        entry2.shadow_ranges_snapshot(),
        vec![(0, 4400), (16384, 16484)]
    );
    assert!(sa2.has_written_copy(slab2_buf, 10));

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

fn barrier_buffer_id(b: &Barrier) -> Option<BufferId> {
    match b.target {
        gantry_host_api::command::BarrierTarget::Buffer(id) => Some(id),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ShadowOrderEvent {
    Barrier(Barrier),
    Copy(BufferCopy),
    WriteDescriptors(DescriptorHeapId, u32, usize),
    WriteDescriptorBda(DescriptorHeapId, u32, u64),
    DescriptorsWritten(DescriptorRange),
    RootDescriptor(RootDescriptor),
    DrawIndirect(gantry_host_api::command::IndirectArgs),
    Submit(usize),
    WaitFence(u64),
}

pub(crate) struct ShadowOrderSpyHost {
    inner: gantry_host_api::mock::MockHost,
    events: Mutex<Vec<ShadowOrderEvent>>,
    /// When `!= u64::MAX`, overrides `fence_value()` so tests can force `wait_fence()` calls.
    pub(crate) reported_fence_value: std::sync::atomic::AtomicU64,
    begin_render_pass_count: std::sync::atomic::AtomicUsize,
    end_render_pass_count: std::sync::atomic::AtomicUsize,
    in_pass: std::sync::atomic::AtomicBool,
    barrier_in_pass: std::sync::atomic::AtomicBool,
    copy_in_pass: std::sync::atomic::AtomicBool,
}

impl ShadowOrderSpyHost {
    pub(crate) fn new() -> Self {
        Self {
            inner: gantry_host_api::mock::MockHost::new(),
            events: Mutex::new(Vec::new()),
            reported_fence_value: std::sync::atomic::AtomicU64::new(u64::MAX),
            begin_render_pass_count: std::sync::atomic::AtomicUsize::new(0),
            end_render_pass_count: std::sync::atomic::AtomicUsize::new(0),
            in_pass: std::sync::atomic::AtomicBool::new(false),
            barrier_in_pass: std::sync::atomic::AtomicBool::new(false),
            copy_in_pass: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub(crate) fn take_events(&self) -> Vec<ShadowOrderEvent> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

impl HostGpu for ShadowOrderSpyHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer)
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range)
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture)
    }
    fn texture_desc(
        &self,
        texture: TextureId,
    ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view)
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap)
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        {
            let mut evs = self.events.lock().unwrap();
            evs.push(ShadowOrderEvent::WriteDescriptors(
                heap,
                first,
                descriptors.len(),
            ));
            for (i, d) in descriptors.iter().enumerate() {
                if let Descriptor::Buffer(bv) = d {
                    evs.push(ShadowOrderEvent::WriteDescriptorBda(
                        heap,
                        first + i as u32,
                        bv.address,
                    ));
                }
            }
        }
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.events
            .lock()
            .unwrap()
            .push(ShadowOrderEvent::DescriptorsWritten(range));
        self.inner.descriptors_written(range)
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature)
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline)
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline)
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list)
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        if self.in_pass.load(Ordering::Acquire) {
            self.barrier_in_pass.store(true, Ordering::Release);
        }
        let mut ev = self.events.lock().unwrap();
        for &b in barriers {
            ev.push(ShadowOrderEvent::Barrier(b));
        }
        drop(ev);
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        if self.in_pass.load(Ordering::Acquire) {
            self.copy_in_pass.store(true, Ordering::Release);
        }
        self.events
            .lock()
            .unwrap()
            .push(ShadowOrderEvent::Copy(*copy));
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.begin_render_pass_count.fetch_add(1, Ordering::AcqRel);
        self.in_pass.store(true, Ordering::Release);
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.end_render_pass_count.fetch_add(1, Ordering::AcqRel);
        self.in_pass.store(false, Ordering::Release);
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.inner.set_blend_factor(list, factor)
    }
    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.inner.set_stencil_reference(list, reference)
    }
    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.inner.set_depth_bounds(list, min_depth, max_depth)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(ShadowOrderEvent::RootDescriptor(descriptor));
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn draw_indirect(
        &self,
        _list: CommandListId,
        args: gantry_host_api::command::IndirectArgs,
    ) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(ShadowOrderEvent::DrawIndirect(args));
        Ok(())
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence)
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        let reported = self.reported_fence_value.load(Ordering::Acquire);
        if reported == u64::MAX {
            self.inner.fence_value(fence)
        } else {
            Ok(reported)
        }
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(ShadowOrderEvent::Submit(desc.command_lists.len()));
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(ShadowOrderEvent::WaitFence(value));
        let res = self.inner.wait_fence(fence, value, timeout_ns);
        if res.is_ok() {
            let cur = self.reported_fence_value.load(Ordering::Acquire);
            if cur != u64::MAX {
                self.reported_fence_value
                    .store(cur.max(value), Ordering::Release);
            }
        }
        res
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain)
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

#[test]
fn shadow_arena_1072_pre_copy_and_post_copy_barriers_in_band_gap_copy() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let sa = ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&buffer_addrs), reaper);

    let slab_size = 16 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(0x7_5000_0000, slab_size, slab_buf);
    let chunk_buf = sa.ensure_shadow(slab_buf).expect("shadow").entry.chunks[0].buffer_id;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    spy.take_events();

    assert!(
        sa.promote_range_to_shadow_immediate(
            &*host,
            cmd,
            CommandListKind::Compute,
            slab_buf,
            0,
            4096,
            PromoteMode::ReadModifyWrite,
        )
        .expect("promote")
    );
    let events = spy.take_events();
    let copy_idx = events
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::Copy(_)))
        .expect("gap copy emitted");
    let pre = &events[..copy_idx];
    let post = &events[copy_idx + 1..];

    assert!(
        pre.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::Barrier(b)
                if barrier_buffer_id(b) == Some(slab_buf) && b.after == ResourceState::CopySource
        )),
        "pre-copy barrier on slab_id -> CopySource missing: {pre:?}"
    );
    assert!(
        pre.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::Barrier(b)
                if barrier_buffer_id(b) == Some(chunk_buf) && b.after == ResourceState::CopyDest
        )),
        "pre-copy barrier on chunk_buf -> CopyDest missing: {pre:?}"
    );
    assert!(
        post.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::Barrier(b)
                if barrier_buffer_id(b) == Some(slab_buf)
                    && b.before == ResourceState::CopySource
                    && b.after == ResourceState::UnorderedAccess
        )),
        "post-copy barrier on slab_id CopySource -> UnorderedAccess missing: {post:?}"
    );
    assert!(
        post.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::Barrier(b)
                if barrier_buffer_id(b) == Some(chunk_buf)
                    && b.before == ResourceState::CopyDest
                    && b.after == ResourceState::UnorderedAccess
        )),
        "post-copy barrier on chunk_buf CopyDest -> UnorderedAccess missing: {post:?}"
    );
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_1072_copy_buffer_dst_only_shadow_emits_pre_copy_barrier() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let sa = ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&buffer_addrs), reaper);

    let slab_size = 16 * 1024u64;
    let src_buf = make_slab_buf(&*host, slab_size);
    let dst_slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(0x7_5100_0000, slab_size, dst_slab);
    let dst_chunk = sa.ensure_shadow(dst_slab).expect("shadow").entry.chunks[0].buffer_id;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    spy.take_events();

    crate::cmdlist::shadow_arena::emit_shadow_aware_buffer_copy(
        &*host,
        cmd,
        CommandListKind::Compute,
        BufferCopy::new(
            gantry_host_api::command::BufferRange::new(src_buf, 0, 4096),
            dst_slab,
            0,
        ),
        Some(&sa),
        false,
    )
    .expect("emit copy");

    let events = spy.take_events();
    let copy_idx = events
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::Copy(_)))
        .expect("copy emitted");
    assert!(
        events[..copy_idx].iter().any(|e| matches!(
            e,
            ShadowOrderEvent::Barrier(b)
                if barrier_buffer_id(b) == Some(dst_chunk)
                    && b.before == ResourceState::UnorderedAccess
                    && b.after == ResourceState::CopyDest
        )),
        "!src_shadowed && dst_shadowed MUST emit pre-copy barrier on dst_shadow_chunk: {events:?}"
    );
    assert!(
        events[copy_idx + 1..].iter().any(|e| matches!(
            e,
            ShadowOrderEvent::Barrier(b)
                if barrier_buffer_id(b) == Some(dst_chunk)
                    && b.before == ResourceState::CopyDest
                    && b.after == ResourceState::UnorderedAccess
        )),
        "!src_shadowed && dst_shadowed MUST emit post-copy barrier on dst_shadow_chunk: {events:?}"
    );
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_1072_d3d12_barriers_mirror_onto_shadow_chunks() {
    use crate::cmdlist::barriers::{cmd_resource_barrier, xbox_cmdlist_ext_slot_146};
    use crate::enhanced_barriers::{
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_UNION, D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_TYPE_BUFFER, D3D12_BUFFER_BARRIER,
    };
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_BARRIER_UNION,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_RESOURCE_UAV_BARRIER,
    };

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let descriptors = Arc::new(DescriptorRegistry::default());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        reaper,
    ));
    let cl = new_command_list(
        Arc::clone(&host),
        descriptors,
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&sa));

    let slab_size = 16 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let tracker = Arc::new(UploadTracker::default());
    let slab_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        0x7_5200_0000,
        &tracker,
    );

    // 1. Unshadowed: emits ONLY the guest slab barrier (zero extra barriers).
    spy.take_events();
    let uav_b = D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        flags: 0,
        u: D3D12_RESOURCE_BARRIER_UNION {
            uav: D3D12_RESOURCE_UAV_BARRIER {
                resource: slab_res.as_void_ptr(),
            },
        },
    };
    unsafe { cmd_resource_barrier(cl.as_void_ptr(), 1, &uav_b) };
    let unshadowed = spy.take_events();
    let unshadowed_bufs: Vec<Option<BufferId>> = unshadowed
        .iter()
        .filter_map(|e| match e {
            ShadowOrderEvent::Barrier(b) => Some(barrier_buffer_id(b)),
            _ => None,
        })
        .collect();
    assert_eq!(unshadowed_bufs, vec![Some(slab_buf)]);

    // 2. Shadowed: legacy UAV & TRANSITION + Enhanced Barrier mirror onto `S_shadow` chunk!
    buffer_addrs.insert_uma_slab(0x7_5200_0000, slab_size, slab_buf);
    let chunk_buf = sa.ensure_shadow(slab_buf).expect("shadow").entry.chunks[0].buffer_id;
    spy.take_events();
    unsafe { cmd_resource_barrier(cl.as_void_ptr(), 1, &uav_b) };
    let uav_evs = spy.take_events();
    let uav_bufs: Vec<Option<BufferId>> = uav_evs
        .iter()
        .filter_map(|e| match e {
            ShadowOrderEvent::Barrier(b) => Some(barrier_buffer_id(b)),
            _ => None,
        })
        .collect();
    assert_eq!(uav_bufs, vec![Some(slab_buf), Some(chunk_buf)]);

    let trans_b = D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        u: D3D12_RESOURCE_BARRIER_UNION {
            transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                resource: slab_res.as_void_ptr(),
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            },
        },
    };
    spy.take_events();
    unsafe { cmd_resource_barrier(cl.as_void_ptr(), 1, &trans_b) };
    let trans_bufs: Vec<Option<BufferId>> = spy
        .take_events()
        .into_iter()
        .filter_map(|e| match e {
            ShadowOrderEvent::Barrier(b) => Some(barrier_buffer_id(&b)),
            _ => None,
        })
        .collect();
    assert_eq!(trans_bufs, vec![Some(slab_buf), Some(chunk_buf)]);

    let enh_buf = D3D12_BUFFER_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_ALL,
        sync_after: D3D12_BARRIER_SYNC_ALL,
        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        p_resource: slab_res.as_void_ptr(),
        offset: 0,
        size: slab_size,
    };
    let group = D3D12_BARRIER_GROUP {
        ty: D3D12_BARRIER_TYPE_BUFFER,
        num_barriers: 1,
        u: D3D12_BARRIER_GROUP_UNION {
            p_buffer_barriers: &enh_buf,
        },
    };
    spy.take_events();
    let hr =
        unsafe { xbox_cmdlist_ext_slot_146(cl.as_void_ptr(), 1, &group as *const _ as usize, 0) };
    assert_eq!(hr, S_OK);
    let enh_bufs: Vec<Option<BufferId>> = spy
        .take_events()
        .into_iter()
        .filter_map(|e| match e {
            ShadowOrderEvent::Barrier(b) => Some(barrier_buffer_id(&b)),
            _ => None,
        })
        .collect();
    assert_eq!(enh_bufs, vec![Some(slab_buf), Some(chunk_buf)]);
}

#[test]
fn shadow_arena_1072_in_pass_and_no_promote_never_bind_unpromoted_shadow_bda() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let sa = ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&buffer_addrs), reaper);

    let slab_size = 32 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    buffer_addrs.insert_uma_slab(0x7_5300_0000, slab_size, slab_buf);
    let entry = sa.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_bda = entry.chunks[0].shadow_bda;

    // Layout:
    // - [0..4096): AllGuest
    // - [4096..8192): AllShadow
    // - [6144..10240): Mixed (half Shadow, half unpromoted Guest!)
    // - [16384..20480): AllGuest (used as unpromoted mutating UAV!)
    sa.record_gpu_written_range(slab_buf, 4096, 4096);

    // 1. `replay_with_bound_tables(..., allow_in_band_promote = false)`.
    let mut root = crate::cmdlist::recording::PhaseRootState::default();
    let params = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 2,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    root.params = params.clone();
    root.pso_params = Some(Arc::new(params));
    root.descriptors
        .insert(0, (slab_bda, 4096, Some(slab_buf), None));
    root.descriptors
        .insert(1, (slab_bda + 4096, 4096, Some(slab_buf), None));
    root.descriptors
        .insert(2, (slab_bda + 6144, 4096, Some(slab_buf), None));
    root.descriptors
        .insert(3, (slab_bda + 16384, 4096, Some(slab_buf), None));

    let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cmd).unwrap();
    spy.take_events();
    root.replay_with_bound_tables(
        &*host,
        cmd,
        CommandListKind::Graphics,
        "graphics",
        None,
        None,
        None,
        Some(&sa),
        1u64 << 3,
        false,
    )
    .expect("no-promote flush");

    let root_addr = |events: &[ShadowOrderEvent], p: u32| -> u64 {
        events
            .iter()
            .rev()
            .find_map(|e| match e {
                ShadowOrderEvent::RootDescriptor(d) if d.parameter == p => Some(d.address),
                _ => None,
            })
            .expect("root descriptor bound")
    };
    let evs = spy.take_events();
    assert_eq!(root_addr(&evs, 0), slab_bda, "AllGuest -> guest BDA");
    assert_eq!(
        root_addr(&evs, 1),
        shadow_bda + 4096,
        "AllShadow -> shadow BDA"
    );
    assert_eq!(
        root_addr(&evs, 2),
        slab_bda + 6144,
        "Mixed with allow_in_band_promote=false MUST NOT bind unpromoted shadow_bda"
    );
    assert_eq!(
        root_addr(&evs, 3),
        slab_bda + 16384,
        "unpromoted UAV with allow_in_band_promote=false MUST NOT bind unpromoted shadow_bda"
    );
    assert!(
        !evs.iter().any(|e| matches!(e, ShadowOrderEvent::Copy(_))),
        "allow_in_band_promote=false must emit zero gap copies"
    );
    host.end_command_list(cmd).unwrap();
    host.reset_command_list(cmd).unwrap();

    // 2. In-pass `replay_ops_with_boundary_and_va`: same safety guarantee + indirect args.
    let ops = vec![
        ReplayOp::BeginRenderPass {
            colors: Vec::new(),
            depth: None,
            area: Some(gantry_host_api::command::Rect {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            }),
        },
        ReplayOp::SetRootDescriptor(RootDescriptor {
            parameter: 0,
            address: slab_bda,
            size: 4096,
        }),
        ReplayOp::SetRootDescriptor(RootDescriptor {
            parameter: 1,
            address: slab_bda + 4096,
            size: 4096,
        }),
        ReplayOp::SetRootDescriptor(RootDescriptor {
            parameter: 2,
            address: slab_bda + 6144,
            size: 4096,
        }),
        ReplayOp::SetMutatingRootDescriptor(RootDescriptor {
            parameter: 3,
            address: slab_bda + 16384,
            size: 4096,
        }),
        ReplayOp::DrawIndirect(gantry_host_api::command::IndirectArgs::draws(
            slab_bda + 6144,
            1,
        )),
        ReplayOp::DrawIndirect(gantry_host_api::command::IndirectArgs::draws(
            slab_bda + 8184,
            1,
        )),
        ReplayOp::EndRenderPass,
    ];
    spy.take_events();
    crate::cmdlist::replay_ops_with_boundary_and_va(
        &*host,
        cmd,
        CommandListKind::Graphics,
        &ops,
        &mut None,
        None,
        None,
        Some(&sa),
        true,
        false,
    )
    .expect("in-pass replay");
    let rep_evs = spy.take_events();
    assert_eq!(root_addr(&rep_evs, 0), slab_bda);
    assert_eq!(root_addr(&rep_evs, 1), shadow_bda + 4096);
    assert_eq!(
        root_addr(&rep_evs, 2),
        slab_bda + 6144,
        "in-pass Mixed SRV replay MUST NOT bind unpromoted shadow_bda"
    );
    assert_eq!(
        root_addr(&rep_evs, 3),
        slab_bda + 16384,
        "in-pass unpromoted mutating UAV replay MUST NOT bind unpromoted shadow_bda"
    );
    let draw_inds: Vec<u64> = rep_evs
        .iter()
        .filter_map(|e| match e {
            ShadowOrderEvent::DrawIndirect(a) => Some(a.address),
            _ => None,
        })
        .collect();
    assert_eq!(
        draw_inds,
        vec![shadow_bda + 6144, slab_bda + 8184],
        "in-pass AllShadow DrawIndirect uses shadow_bda; Mixed DrawIndirect [8184..8200) MUST NOT bind unpromoted shadow_bda"
    );
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_1072_live_heap_zero_write_descriptors_on_gen_change() {
    use crate::heap::{BufferViewMeta, OwnedHeapBacking, try_alloc_descriptor_heap_storage};
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };
    use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
    use std::sync::atomic::AtomicU64;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        reaper,
    ));

    let slab_size = 16 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    buffer_addrs.insert_uma_slab(0x7_5400_0000, slab_size, slab_buf);
    let _entry = sa.ensure_shadow(slab_buf).expect("shadow");

    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let (storage, mut slots) = try_alloc_descriptor_heap_storage(4).unwrap();
    slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
    let heap = Arc::new(crate::heap::HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&host),
            host_heap,
            Arc::clone(&handle_reaper),
        ))),
        cpu_backing: crate::heap::HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: 0x7_5400_0000,
            guest_host_bda: slab_bda,
            currently_shadow: false,
        }),
    );

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    spy.take_events();

    crate::cmdlist::shadow_arena::reconcile_heaps_for_shadow(
        &*host,
        cmd,
        CommandListKind::Compute,
        [heap.as_ref()],
        &sa,
    )
    .expect("reconcile");
    // Bump shadow generation (promotion + invalidation) and re-run.
    sa.record_gpu_written_range(slab_buf, 0, 4096);
    crate::cmdlist::shadow_arena::reconcile_heaps_for_shadow(
        &*host,
        cmd,
        CommandListKind::Compute,
        [heap.as_ref()],
        &sa,
    )
    .expect("reconcile after promote");
    let _ = sa.invalidate_cpu_range(slab_buf, 0, 4096);
    crate::cmdlist::shadow_arena::reconcile_heaps_for_shadow(
        &*host,
        cmd,
        CommandListKind::Compute,
        [heap.as_ref()],
        &sa,
    )
    .expect("reconcile after invalidate");

    let evs = spy.take_events();
    assert!(
        !evs.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::WriteDescriptors(..) | ShadowOrderEvent::DescriptorsWritten(_)
        )),
        "live GPU-visible descriptor heap MUST receive ZERO write_descriptors calls during recording: {evs:?}"
    );
    assert!(
        !evs.iter().any(|e| matches!(e, ShadowOrderEvent::Copy(_))),
        "live GPU-visible descriptor heap hook MUST emit ZERO gap copies: {evs:?}"
    );
    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

pub(crate) fn make_test_sv_heap(
    host: &Arc<dyn HostGpu>,
    handle_reaper: &Arc<crate::host_handle::DeferredHostHandleReaper>,
    num_slots: u32,
) -> (DescriptorHeapId, Arc<crate::heap::HeapEntry>) {
    use crate::heap::{OwnedHeapBacking, try_alloc_descriptor_heap_storage};
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
    use std::sync::atomic::AtomicU64;

    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            num_slots,
        ))
        .unwrap();
    let (storage, slots) = try_alloc_descriptor_heap_storage(num_slots).unwrap();
    let entry = Arc::new(crate::heap::HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: num_slots,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(host),
            host_heap,
            Arc::clone(handle_reaper),
        ))),
        cpu_backing: crate::heap::HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    (host_heap, entry)
}

#[test]
fn shadow_arena_1084_submit_drains_prior_ticket_before_write_descriptors_and_skips_rtas() {
    use crate::cmdlist::shadow_arena::{
        SubmitHeapReconcileOutcome, reconcile_heaps_for_shadow, reconcile_heaps_for_submit,
        record_heap_submit_ticket,
    };
    use crate::heap::BufferViewMeta;
    use gantry_host_api::descriptor::BufferView;

    let spy = Arc::new(ShadowOrderSpyHost::new());
    spy.reported_fence_value.store(0, Ordering::Release);
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        reaper,
    ));

    let slab_size = 32 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let slab_va = 0x7_6100_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let outcome_ensure = sa.ensure_shadow(slab_buf).expect("shadow");
    // Promote [4096, 8192) so slot 1 is AllShadow while slot 0 is AllGuest.
    sa.record_gpu_written_range(slab_buf, 4096, 4096);
    let (shadow_bda_4096, _, _) = outcome_ensure.entry.resolve_range(4096, 4096).unwrap();

    let (host_heap, heap) = make_test_sv_heap(&host, &handle_reaper, 4);
    {
        let mut slots = heap.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
        slots[1] =
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda + 4096, 4096)));
        slots[2] =
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_va + 8192, 0)));
    }
    heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: slab_va,
            guest_host_bda: slab_bda,
            currently_shadow: false,
        }),
    );
    // As it comes out of a view token: the submit finds its buffer by the address.
    heap.set_buffer_view_meta(
        1,
        Some(BufferViewMeta {
            slab_id: None,
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: slab_va + 4096,
            guest_host_bda: slab_bda + 4096,
            currently_shadow: false,
        }),
    );
    heap.set_buffer_view_meta(
        2,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 8192,
            size: 0,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: true,
            guest_va: slab_va + 8192,
            guest_host_bda: slab_bda + 8192,
            currently_shadow: false,
        }),
    );

    // 1. Recording-time hook emits ZERO writes and does NOT advance last_reconciled_shadow_gen.
    let rec_cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(rec_cmd).unwrap();
    spy.take_events();
    reconcile_heaps_for_shadow(
        &*host,
        rec_cmd,
        CommandListKind::Compute,
        [heap.as_ref()],
        &sa,
    )
    .unwrap();
    assert!(spy.take_events().is_empty());
    assert_eq!(heap.last_reconciled_shadow_gen(), 0);
    host.end_command_list(rec_cmd).unwrap();
    host.destroy_command_list(rec_cmd);

    // 2. Simulate an in-flight submission (ticket 1) referencing `heap`.
    let fence = host.create_fence(0).unwrap();
    let q_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    let empty_cmd = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(empty_cmd).unwrap();
    host.end_command_list(empty_cmd).unwrap();
    host.submit(&gantry_host_api::command::SubmitDesc::new(&[empty_cmd]).signalling(fence, 1))
        .unwrap();
    q_reaper.record_submitted(1);
    record_heap_submit_ticket(&heap, &q_reaper, 1);
    spy.take_events();

    let outcome = reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
        panic!("AllShadow slot must not allocate or submit a gap_cmd");
    });
    assert_eq!(outcome, SubmitHeapReconcileOutcome::Ok);
    let evs = spy.take_events();
    let wait_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::WaitFence(1)))
        .expect("must wait on prior in-flight ticket 1 before patching live heap");
    let write_pos = evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::WriteDescriptorBda(h, 1, bda)
                    if *h == host_heap && *bda == shadow_bda_4096
            )
        })
        .expect("slot 1 must patch to shadow_bda");
    assert!(
        wait_pos < write_pos,
        "WaitFence(1) MUST precede WriteDescriptor(slot 1 -> S_shadow): {evs:?}"
    );
    assert!(
        !evs.iter()
            .any(|e| matches!(e, ShadowOrderEvent::WriteDescriptorBda(_, 0 | 2, _))),
        "AllGuest slot 0 and is_rtas slot 2 must NEVER be rewritten: {evs:?}"
    );
    assert!(heap.get_buffer_view_meta(1).unwrap().currently_shadow);
    assert!(!heap.get_buffer_view_meta(2).unwrap().currently_shadow);
    assert!(heap.has_shadow_patched_slots());
    assert_eq!(heap.last_reconciled_shadow_gen(), sa.generation());

    // 3. Steady-state re-check performs ZERO waits, ZERO copies, and ZERO write_descriptors.
    let steady = reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
        panic!("steady state must not emit gap_cmd");
    });
    assert_eq!(steady, SubmitHeapReconcileOutcome::Ok);
    assert!(spy.take_events().is_empty());

    // 4. CPU invalidation reverts slot 1 back to guest_host_bda after draining ticket 2.
    assert!(sa.invalidate_cpu_range(slab_buf, 4096, 4096));
    let cmd2 = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(cmd2).unwrap();
    host.end_command_list(cmd2).unwrap();
    host.submit(&gantry_host_api::command::SubmitDesc::new(&[cmd2]).signalling(fence, 2))
        .unwrap();
    q_reaper.record_submitted(2);
    record_heap_submit_ticket(&heap, &q_reaper, 2);
    spy.take_events();

    let rev = reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
        panic!("revert must not emit gap_cmd");
    });
    assert_eq!(rev, SubmitHeapReconcileOutcome::Ok);
    let rev_evs = spy.take_events();
    let w2 = rev_evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::WaitFence(2)))
        .expect("must wait on ticket 2 before reverting");
    let p2 = rev_evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::WriteDescriptorBda(_, 1, bda) if *bda == slab_bda + 4096
            )
        })
        .expect("slot 1 must revert to guest_host_bda");
    assert!(
        w2 < p2,
        "WaitFence(2) must precede revert write: {rev_evs:?}"
    );
    assert!(!heap.get_buffer_view_meta(1).unwrap().currently_shadow);
    assert!(!heap.has_shadow_patched_slots());

    host.destroy_command_list(empty_cmd);
    host.destroy_command_list(cmd2);
    drop(q_reaper);
    host.destroy_fence(fence);
}

#[test]
fn shadow_arena_1084_mixed_view_gap_fills_and_waits_before_patching() {
    use crate::cmdlist::shadow_arena::{SubmitHeapReconcileOutcome, reconcile_heaps_for_submit};
    use crate::heap::BufferViewMeta;
    use gantry_host_api::descriptor::BufferView;

    let spy = Arc::new(ShadowOrderSpyHost::new());
    spy.reported_fence_value.store(u64::MAX, Ordering::Release);
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        reaper,
    ));

    let slab_size = 32 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let slab_va = 0x7_6200_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let outcome_ensure = sa.ensure_shadow(slab_buf).expect("shadow");
    // Only [4096, 8192) is Shadow; [8192, 12288) is still Guest!
    sa.record_gpu_written_range(slab_buf, 4096, 4096);
    let (shadow_bda_4096, _, _) = outcome_ensure.entry.resolve_range(4096, 8192).unwrap();
    let chunk0 = outcome_ensure.entry.chunks[0].buffer_id;

    let (_host_heap, heap) = make_test_sv_heap(&host, &handle_reaper, 2);
    {
        let mut slots = heap.slots.write().unwrap();
        slots[0] =
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda + 4096, 8192)));
    }
    heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 4096,
            size: 8192,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: slab_va + 4096,
            guest_host_bda: slab_bda + 4096,
            currently_shadow: false,
        }),
    );

    let fence = host.create_fence(0).unwrap();
    spy.take_events();
    let mut gap_submitted = false;
    let outcome =
        reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |gap_cmd, timeout| {
            gap_submitted = true;
            host.submit(
                &gantry_host_api::command::SubmitDesc::new(&[gap_cmd]).signalling(fence, 1),
            )?;
            host.wait_fence(fence, 1, u64::try_from(timeout.as_nanos()).ok())?;
            host.destroy_command_list(gap_cmd);
            Ok((1usize, 1u64))
        });
    assert_eq!(outcome, SubmitHeapReconcileOutcome::Ok);
    assert!(gap_submitted, "Mixed view must submit a gap_cmd");

    let evs = spy.take_events();
    let copy_pos = evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::Copy(c)
                    if c.src.buffer == slab_buf
                        && c.src.offset == 8192
                        && c.dst_buffer == chunk0
                        && c.dst_offset == 8192
                        && c.src.size == 4096
            )
        })
        .expect("must copy ONLY the unpromoted Guest gap [8192, 12288) into S_shadow");
    assert!(
        !evs.iter()
            .any(|e| matches!(e, ShadowOrderEvent::Copy(c) if c.src.offset == 4096)),
        "must NEVER overwrite already-Shadow [4096, 8192) during gap fill: {evs:?}"
    );
    let submit_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::Submit(1)))
        .expect("gap_cmd must submit");
    let wait_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::WaitFence(1)))
        .expect("gap_cmd must wait before patching descriptors");
    let write_pos = evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::WriteDescriptorBda(_, 0, bda) if *bda == shadow_bda_4096
            )
        })
        .expect("slot 0 must patch to shadow_bda after gap fill completes");
    assert!(
        copy_pos < submit_pos && submit_pos < wait_pos && wait_pos < write_pos,
        "required ordering Copy -> Submit -> WaitFence -> WriteDescriptor violated: {evs:?}"
    );
    assert!(heap.get_buffer_view_meta(0).unwrap().currently_shadow);
    host.destroy_fence(fence);
}

#[test]
fn shadow_arena_1084_evicting_last_shadow_reverts_patched_heap_slot() {
    use crate::cmdlist::shadow_arena::{SubmitHeapReconcileOutcome, reconcile_heaps_for_submit};
    use crate::heap::BufferViewMeta;
    use gantry_host_api::descriptor::BufferView;

    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        reaper,
    ));

    let slab_size = 16 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let slab_va = 0x7_6300_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let _entry = sa.ensure_shadow(slab_buf).expect("shadow");
    sa.record_gpu_written_range(slab_buf, 0, 4096);

    let (_host_heap, heap) = make_test_sv_heap(&host, &handle_reaper, 1);
    {
        let mut slots = heap.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
    }
    heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: slab_va,
            guest_host_bda: slab_bda,
            currently_shadow: false,
        }),
    );

    assert_eq!(
        reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
            panic!("no gap_cmd expected")
        }),
        SubmitHeapReconcileOutcome::Ok
    );
    assert!(heap.has_shadow_patched_slots());

    // Evict the ONLY shadowed slab so `sa.has_any()` becomes false.
    assert!(sa.evict_shadow(slab_buf));
    assert!(!sa.has_any());
    spy.take_events();

    assert_eq!(
        reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
            panic!("no gap_cmd expected on revert")
        }),
        SubmitHeapReconcileOutcome::Ok
    );
    let evs = spy.take_events();
    assert!(
        evs.iter().any(|e| matches!(
            e,
            ShadowOrderEvent::WriteDescriptorBda(_, 0, bda) if *bda == slab_bda
        )),
        "evicting last shadow must revert patched slot to guest_host_bda: {evs:?}"
    );
    assert!(!heap.get_buffer_view_meta(0).unwrap().currently_shadow);
    assert!(!heap.has_shadow_patched_slots());

    // Subsequent submit hits fast path with zero writes.
    assert_eq!(
        reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
            panic!("no gap_cmd expected in steady state")
        }),
        SubmitHeapReconcileOutcome::Ok
    );
    assert!(spy.take_events().is_empty());
}

#[test]
fn shadow_arena_1084_cross_chunk_view_never_patched_to_shadow() {
    use crate::cmdlist::shadow_arena::{SubmitHeapReconcileOutcome, reconcile_heaps_for_submit};
    use crate::heap::BufferViewMeta;
    use gantry_host_api::descriptor::BufferView;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let chunk_cap = 32 * 1024u64;
    let slab_size = 64 * 1024u64; // 2 chunks: [0..32K), [32K..64K)
    let (test_host, buffer_addrs, _reaper, sa, _va, _rt_control, cl) =
        setup_shadow_harness(chunk_cap);
    let host: Arc<dyn HostGpu> = test_host.clone();
    let slab_va = 0x7_6400_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let ensure = sa.ensure_shadow(slab_buf).expect("chunked shadow");
    assert_eq!(ensure.entry.chunks.len(), 2);
    // Mark [28K..36K) Shadow (spans chunk boundary) and [0..4K) Shadow (within chunk 0).
    sa.record_gpu_written_range(slab_buf, 28 * 1024, 8 * 1024);
    sa.record_gpu_written_range(slab_buf, 0, 4096);
    let (shadow_bda_0, _, _) = ensure.entry.resolve_range(0, 4096).unwrap();

    let (_host_heap, heap) = make_test_sv_heap(&host, &cl.state.deferred_host_handle_reaper, 2);
    {
        let mut slots = heap.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(
            slab_bda + 28 * 1024,
            8 * 1024,
        )));
        slots[1] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
    }
    heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 28 * 1024,
            size: 8 * 1024,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: slab_va + 28 * 1024,
            guest_host_bda: slab_bda + 28 * 1024,
            currently_shadow: false,
        }),
    );
    heap.set_buffer_view_meta(
        1,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: slab_va,
            guest_host_bda: slab_bda,
            currently_shadow: false,
        }),
    );

    assert_eq!(
        reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
            panic!("chunk-crossing slot must not emit gap_cmd")
        }),
        SubmitHeapReconcileOutcome::Ok
    );
    let slot_addr = |idx: usize| match heap.slots.read().unwrap()[idx] {
        CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) => bv.address,
        other => panic!("expected buffer descriptor at slot {idx}, got {other:?}"),
    };
    assert_eq!(
        slot_addr(0),
        slab_bda + 28 * 1024,
        "chunk-crossing view must stay on live guest BDA"
    );
    assert!(!heap.get_buffer_view_meta(0).unwrap().currently_shadow);
    assert_eq!(
        slot_addr(1),
        shadow_bda_0,
        "in-chunk AllShadow view must patch to S_shadow"
    );
    assert!(heap.get_buffer_view_meta(1).unwrap().currently_shadow);
}

#[test]
fn shadow_arena_1084_phase_d_write_gate_blocks_concurrent_submit() {
    use crate::cmdlist::shadow_arena::{
        SubmitHeapReconcileOutcome, reconcile_heaps_for_submit, record_heap_submit_ticket,
    };
    use crate::heap::BufferViewMeta;
    use gantry_host_api::descriptor::BufferView;
    use std::sync::mpsc;
    use std::time::Duration;

    let spy = Arc::new(ShadowOrderSpyHost::new());
    spy.reported_fence_value.store(0, Ordering::Release);
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        reaper,
    ));

    let slab_size = 16 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let slab_va = 0x7_6400_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let ensure = sa.ensure_shadow(slab_buf).expect("shadow");
    sa.record_gpu_written_range(slab_buf, 0, 4096);
    let (shadow_bda_0, _, _) = ensure.entry.resolve_range(0, 4096).unwrap();

    let (host_heap, heap) = make_test_sv_heap(&host, &handle_reaper, 1);
    {
        let mut slots = heap.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
    }
    heap.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: slab_va,
            guest_host_bda: slab_bda,
            currently_shadow: false,
        }),
    );

    // 1. Verify an exclusive Phase D write guard blocks a concurrent read-guarded submit until
    //    released, preventing the TOCTOU snapshot-to-patch race across queues.
    let write_guard = sa.write_reconcile_gate();
    let (started_tx, started_rx) = mpsc::channel();
    let (acquired_tx, acquired_rx) = mpsc::channel();
    let sa_bg = Arc::clone(&sa);
    let handle = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        let _r = sa_bg.read_reconcile_gate();
        acquired_tx.send(()).unwrap();
    });
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(
        acquired_rx.recv_timeout(Duration::from_millis(50)).is_err(),
        "read_reconcile_gate MUST block while Phase D write_reconcile_gate is held"
    );
    drop(write_guard);
    acquired_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("read_reconcile_gate must unblock once write guard drops");
    handle.join().unwrap();

    // 2. Verify a late ticket recorded right before Phase D acquires write_reconcile_gate is
    //    still drained strictly before write_descriptors mutates the live heap.
    let fence = host.create_fence(0).unwrap();
    let q_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    let cmd = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(cmd).unwrap();
    host.end_command_list(cmd).unwrap();
    host.submit(&gantry_host_api::command::SubmitDesc::new(&[cmd]).signalling(fence, 7))
        .unwrap();
    q_reaper.record_submitted(7);
    record_heap_submit_ticket(&heap, &q_reaper, 7);
    spy.take_events();

    assert_eq!(
        reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
            panic!("AllShadow slot must not emit gap_cmd")
        }),
        SubmitHeapReconcileOutcome::Ok
    );
    let evs = spy.take_events();
    let wait_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::WaitFence(7)))
        .expect("Phase D must drain ticket 7 before patching");
    let write_pos = evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::WriteDescriptorBda(h, 0, bda)
                    if *h == host_heap && *bda == shadow_bda_0
            )
        })
        .expect("slot 0 must patch to shadow_bda");
    assert!(
        wait_pos < write_pos,
        "WaitFence(7) must precede WriteDescriptorBda: {evs:?}"
    );
    host.destroy_command_list(cmd);
    drop(q_reaper);
    host.destroy_fence(fence);
}

#[test]
fn shadow_arena_1091_all_shadow_indirect_draws_single_pass_and_restore_on_close() {
    use crate::cmdlist::cmd_close;
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::com::S_OK;
    use crate::command_signature::{
        IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
    };
    use crate::pipeline::GraphicsPipelineTemplate;
    use crate::resource::{ResourceHandle, UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_UPLOAD,
    };
    use gantry_host_api::command::Viewport;
    use gantry_host_api::pipeline::{PrimitiveTopology, RootSignatureDesc};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = super::indirect_tests::INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let descriptors = Arc::new(DescriptorRegistry::new());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let sa = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        None,
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&sa));

    let slab_size = 64 * 1024u64;
    let slab_va = 0x7_7000_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let entry = sa.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;
    // Mark [0..4096) as steady-state AllShadow.
    sa.record_gpu_written_range(slab_buf, 0, 4096);

    let gfx_rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let gfx_tmpl = Arc::new(GraphicsPipelineTemplate::new(
        gfx_rs_id,
        Arc::new(spirv.to_vec()),
        Arc::new(spirv.to_vec()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        Default::default(),
        Default::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    ));
    let gfx_pso_id = gfx_tmpl
        .get_or_create_owned(&host, &handle_reaper, PrimitiveTopology::TriangleList)
        .unwrap()
        .id();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_pso = Some(crate::cmdlist::recording::BoundGraphicsPso::Vertex(
            gfx_tmpl,
        ));
        rec.bound_graphics_variant = Some(gfx_pso_id);
        rec.viewports.push(Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
    }

    let tracker = Arc::new(UploadTracker::default());
    let slab_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        slab_va,
        &tracker,
    );
    let sig_dev = crate::device::create_device(Arc::clone(&host));
    let draw_sig = new_command_signature(
        sig_dev,
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Draw],
            root_signature: None,
        },
    );

    spy.take_events();
    for i in 0..10u64 {
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                draw_sig.as_void_ptr(),
                1,
                slab_res.as_void_ptr(),
                i * 16,
                std::ptr::null_mut(),
                0,
            );
        }
    }

    assert_eq!(
        spy.begin_render_pass_count.load(Ordering::Acquire),
        1,
        "10 consecutive AllShadow indirect draws must stay inside 1 render pass"
    );
    assert_eq!(
        spy.end_render_pass_count.load(Ordering::Acquire),
        0,
        "no premature render-pass splits allowed on steady-state AllShadow indirect draws"
    );
    assert!(
        !spy.barrier_in_pass.load(Ordering::Acquire),
        "indirect barrier must never be emitted inside an active render pass"
    );
    assert!(
        !spy.copy_in_pass.load(Ordering::Acquire),
        "no copy may be emitted inside an active render pass"
    );

    let pre_close_evs = spy.take_events();
    let ua_to_ind_count = pre_close_evs
        .iter()
        .filter(|e| {
            matches!(
                e,
                ShadowOrderEvent::Barrier(b)
                    if barrier_buffer_id(b) == Some(shadow_buf)
                        && b.before == ResourceState::UnorderedAccess
                        && b.after == ResourceState::IndirectArgument
            )
        })
        .count();
    assert_eq!(
        ua_to_ind_count, 1,
        "expected exactly 1 UA->IndirectArgument barrier before the pass, got {ua_to_ind_count}: {pre_close_evs:?}"
    );
    let draw_addrs: Vec<u64> = pre_close_evs
        .iter()
        .filter_map(|e| match e {
            ShadowOrderEvent::DrawIndirect(args) => Some(args.address),
            _ => None,
        })
        .collect();
    assert_eq!(draw_addrs.len(), 10);
    for (i, addr) in draw_addrs.into_iter().enumerate() {
        assert_eq!(addr, shadow_bda + (i as u64) * 16);
    }

    let hr = unsafe { cmd_close(cl.as_void_ptr()) };
    assert_eq!(hr, S_OK);
    assert_eq!(spy.end_render_pass_count.load(Ordering::Acquire), 1);
    let close_evs = spy.take_events();
    let ind_to_ua_count = close_evs
        .iter()
        .filter(|e| {
            matches!(
                e,
                ShadowOrderEvent::Barrier(b)
                    if barrier_buffer_id(b) == Some(shadow_buf)
                        && b.before == ResourceState::IndirectArgument
                        && b.after == ResourceState::UnorderedAccess
            )
        })
        .count();
    assert_eq!(
        ind_to_ua_count, 1,
        "expected exactly 1 IndirectArgument->UA restore barrier on Close, got {ind_to_ua_count}: {close_evs:?}"
    );
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .shadow_chunks_in_indirect_state
            .is_empty()
    );
}

#[test]
fn shadow_arena_1091_mixed_indirect_arg_breaks_pass_promotes_and_reuses() {
    use crate::cmdlist::cmd_close;
    use crate::cmdlist::draws::cmd_dispatch;
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::com::S_OK;
    use crate::command_signature::{
        IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
    };
    use crate::pipeline::GraphicsPipelineTemplate;
    use crate::resource::{ResourceHandle, UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_UPLOAD,
    };
    use gantry_host_api::command::Viewport;
    use gantry_host_api::pipeline::{PrimitiveTopology, RootSignatureDesc};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = super::indirect_tests::INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let descriptors = Arc::new(DescriptorRegistry::new());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let sa = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        None,
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&sa));

    let slab_size = 64 * 1024u64;
    let slab_va = 0x7_7100_0000u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let entry = sa.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;
    // Mark [0..4096) Shadow so [4088..4104) straddles the Shadow/Guest boundary (Mixed!).
    sa.record_gpu_written_range(slab_buf, 0, 4096);

    let gfx_rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let gfx_tmpl = Arc::new(GraphicsPipelineTemplate::new(
        gfx_rs_id,
        Arc::new(spirv.to_vec()),
        Arc::new(spirv.to_vec()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        Default::default(),
        Default::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    ));
    let gfx_pso_id = gfx_tmpl
        .get_or_create_owned(&host, &handle_reaper, PrimitiveTopology::TriangleList)
        .unwrap()
        .id();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_pso = Some(crate::cmdlist::recording::BoundGraphicsPso::Vertex(
            gfx_tmpl,
        ));
        rec.bound_graphics_variant = Some(gfx_pso_id);
        rec.viewports.push(Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
    }

    let tracker = Arc::new(UploadTracker::default());
    let slab_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        slab_va,
        &tracker,
    );
    let sig_dev = crate::device::create_device(Arc::clone(&host));
    let draw_sig = new_command_signature(
        sig_dev,
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Draw],
            root_signature: None,
        },
    );

    // 1. Open render pass 1 with an AllShadow draw at offset 0.
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig.as_void_ptr(),
            1,
            slab_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(spy.begin_render_pass_count.load(Ordering::Acquire), 1);
    spy.take_events();

    // 2. Mixed indirect arg at [4088..4104) MUST end pass 1, restore chunk to UA, gap-copy
    //    [4096..4104), re-transition to IndirectArgument, and reopen pass 2.
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig.as_void_ptr(),
            1,
            slab_res.as_void_ptr(),
            4088,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(spy.end_render_pass_count.load(Ordering::Acquire), 1);
    assert_eq!(spy.begin_render_pass_count.load(Ordering::Acquire), 2);
    assert!(!spy.barrier_in_pass.load(Ordering::Acquire));
    assert!(!spy.copy_in_pass.load(Ordering::Acquire));
    let mixed_evs = spy.take_events();
    let restore_pos = mixed_evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::Barrier(b)
                    if barrier_buffer_id(b) == Some(shadow_buf)
                        && b.before == ResourceState::IndirectArgument
                        && b.after == ResourceState::UnorderedAccess
            )
        })
        .expect("Mixed promote must restore IndirectArgument->UA");
    // Under `#1095`, recording queues `[4096..4104)` for pre-submit flush rather than emitting an
    // in-band copy inside the unsubmitted command list.
    assert!(
        !mixed_evs
            .iter()
            .any(|e| matches!(e, ShadowOrderEvent::Copy(_))),
        "Mixed indirect arg must NOT emit in-band copy into unsubmitted recording cmd (#1095): {mixed_evs:?}"
    );
    let reenter_pos = mixed_evs
        .iter()
        .rposition(|e| {
            matches!(
                e,
                ShadowOrderEvent::Barrier(b)
                    if barrier_buffer_id(b) == Some(shadow_buf)
                        && b.before == ResourceState::UnorderedAccess
                        && b.after == ResourceState::IndirectArgument
            )
        })
        .expect("Mixed promote must re-transition UA->IndirectArgument");
    assert!(
        restore_pos < reenter_pos,
        "expected restore < reenter ordering: {mixed_evs:?}"
    );
    assert!(sa.has_pending_pre_submit_copies());
    sa.flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
        host.destroy_command_list(copy_cmd);
        Ok(())
    })
    .expect("flush mixed indirect gap copy");
    let flush_evs = spy.take_events();
    assert!(
        flush_evs.iter().any(|e| {
            matches!(
                e,
                ShadowOrderEvent::Copy(c)
                    if c.src.buffer == slab_buf
                        && c.src.offset == 4096
                        && c.src.size == 8
                        && c.dst_buffer == shadow_buf
                        && c.dst_offset == 4096
            )
        }),
        "pre-submit flush must emit guest->shadow gap copy for [4096..4104): {flush_evs:?}"
    );
    assert!(mixed_evs.iter().any(|e| {
        matches!(e, ShadowOrderEvent::DrawIndirect(args) if args.address == shadow_bda + 4088)
    }));

    // 3. Subsequent AllShadow indirect draw on the same chunk stays inside pass 2 with 0 barriers.
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig.as_void_ptr(),
            1,
            slab_res.as_void_ptr(),
            32,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(spy.begin_render_pass_count.load(Ordering::Acquire), 2);
    assert_eq!(spy.end_render_pass_count.load(Ordering::Acquire), 1);
    let follow_evs = spy.take_events();
    assert!(
        !follow_evs
            .iter()
            .any(|e| matches!(e, ShadowOrderEvent::Barrier(_))),
        "follow-up AllShadow indirect draw must emit 0 barriers: {follow_evs:?}"
    );

    // 4. Following compute dispatch restores the shadow chunk to UA before executing; Close emits
    //    no duplicate restore barrier.
    let (cs_rs, cs_pso) = make_dummy_compute_pipeline(&host, &handle_reaper, &[]);
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&cs_rs);
        rec.compute_pso = Some(cs_pso);
    }
    unsafe {
        cmd_dispatch(cl.as_void_ptr(), 1, 1, 1);
    }
    let disp_evs = spy.take_events();
    assert_eq!(
        disp_evs
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    ShadowOrderEvent::Barrier(b)
                        if barrier_buffer_id(b) == Some(shadow_buf)
                            && b.before == ResourceState::IndirectArgument
                            && b.after == ResourceState::UnorderedAccess
                )
            })
            .count(),
        1,
        "compute dispatch must restore tracked indirect chunk to UA: {disp_evs:?}"
    );
    let hr = unsafe { cmd_close(cl.as_void_ptr()) };
    assert_eq!(hr, S_OK);
    let close_evs = spy.take_events();
    assert!(
        !close_evs.iter().any(|e| {
            matches!(
                e,
                ShadowOrderEvent::Barrier(b)
                    if barrier_buffer_id(b) == Some(shadow_buf)
                        && b.before == ResourceState::IndirectArgument
                        && b.after == ResourceState::UnorderedAccess
            )
        }),
        "Close must not emit a duplicate restore barrier after dispatch already restored: {close_evs:?}"
    );
}

#[test]
fn shadow_arena_1095_presubmit_flush_ordering_single_and_multi_cl_batches() {
    use crate::cmdlist::cmd_close;
    use crate::cmdlist::new_command_list_with_reaper_and_timeline;
    use crate::heap::BufferViewMeta;
    use crate::queue::new_command_queue;
    use crate::resource::{UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
    };
    use gantry_host_api::descriptor::BufferView;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    spy.reported_fence_value.store(0, Ordering::Release);
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    ));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));
    let descriptors = Arc::new(DescriptorRegistry::new());
    let tracker = Arc::new(UploadTracker::with_device_reapers(
        &host,
        None,
        Arc::clone(&timeline),
        Arc::clone(&reaper),
    ));
    tracker.attach_shadow_arena(&shadow_arena);

    let slab_size = 64 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let slab_va = 0x7_A000_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;

    // Create a shader-visible CBV_SRV_UAV heap holding a view of `[0..4096)` initially at guest BDA.
    let (host_heap, heap_entry) = make_test_sv_heap(&host, &handle_reaper, 4);
    heap_entry.slots.write().unwrap()[0] =
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(slab_bda, 4096)));
    heap_entry.set_buffer_view_meta(
        0,
        Some(BufferViewMeta {
            slab_id: Some(slab_buf),
            slab_offset: 0,
            size: 4096,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: slab_va,
            guest_host_bda: slab_bda,
            currently_shadow: false,
        }),
    );

    // Record CL[0] (earlier in batch, references heap) and CL[1] (later in batch, promotes [0..4096)).
    let cl0 = new_command_list_with_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        Some(Arc::clone(&va_table)),
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl0");
    let cl1 = new_command_list_with_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        Some(Arc::clone(&va_table)),
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl1");
    cl0.state.ensure_empty_graphics_segment_for_test();
    cl1.state.ensure_empty_graphics_segment_for_test();
    cl0.state
        .recording
        .lock()
        .unwrap()
        .retained_cbv_srv_uav_heaps
        .push(Arc::clone(&heap_entry));
    let cl0_id = host.create_command_list(CommandListKind::Graphics).unwrap();
    let cl1_id = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cl0_id).unwrap();
    host.begin_command_list(cl1_id).unwrap();

    // `promote_range_to_shadow` on CL[1] must NOT emit copy_buffer into CL[1], and MUST queue a
    // pending pre-submit copy while marking `[0..4096)` as `AllShadow`.
    spy.take_events();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cl1_id,
                CommandListKind::Graphics,
                slab_buf,
                0,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote CL[1]")
    );
    assert!(
        spy.take_events().is_empty(),
        "promote_range_to_shadow must NOT emit copy_buffer into unsubmitted recording cmd"
    );
    assert!(shadow_arena.has_pending_pre_submit_copies());
    assert_eq!(
        entry.classify_range(0, 4096),
        RangeClassification::AllShadow
    );

    // CL[0] observing `AllShadow` skips queueing a duplicate copy.
    assert!(
        !shadow_arena
            .promote_range_to_shadow(
                &*host,
                cl0_id,
                CommandListKind::Graphics,
                slab_buf,
                0,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote CL[0]")
    );
    assert_eq!(shadow_arena.pending_pre_submit_copy_count(), 1);

    assert_eq!(unsafe { cmd_close(cl0.as_void_ptr()) }, S_OK);
    assert_eq!(unsafe { cmd_close(cl1.as_void_ptr()) }, S_OK);
    let _ = host.end_command_list(cl0_id);
    let _ = host.end_command_list(cl1_id);
    host.destroy_command_list(cl0_id);
    host.destroy_command_list(cl1_id);

    let queue = new_command_queue(
        Arc::clone(&host),
        Arc::clone(&tracker),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
    );
    let batch = [cl0.as_void_ptr(), cl1.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 2, batch.as_ptr());
    }

    assert!(!shadow_arena.has_pending_pre_submit_copies());
    let tel = shadow_arena.ownership_telemetry();
    assert_eq!(tel.pre_submit_flushes, 1);
    assert_eq!(tel.pre_submit_copy_bytes, 4096);

    let evs = spy.take_events();
    let copy_pos = evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::Copy(c)
                    if c.src.buffer == slab_buf
                        && c.src.offset == 0
                        && c.src.size == 4096
                        && c.dst_buffer == shadow_buf
                        && c.dst_offset == 0
            )
        })
        .expect("pre-submit copy must be emitted");
    let pre_submit_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::Submit(1)))
        .expect("pre-submit copy command list must be submitted");
    let wait_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::WaitFence(1)))
        .expect("pre-submit copy command list must be waited");
    let desc_patch_pos = evs
        .iter()
        .position(|e| {
            matches!(
                e,
                ShadowOrderEvent::WriteDescriptorBda(h, 0, bda)
                    if *h == host_heap && *bda == shadow_bda
            )
        })
        .expect("descriptor heap must be patched to S_shadow");
    let batch_submit_pos = evs
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::Submit(2)))
        .expect("batch [CL0, CL1] must be submitted");

    assert!(
        copy_pos < pre_submit_pos
            && pre_submit_pos < wait_pos
            && wait_pos < desc_patch_pos
            && desc_patch_pos < batch_submit_pos,
        "required order: copy -> pre_submit -> wait -> desc_patch -> batch_submit; got {evs:?}"
    );

    // Also verify single-CL submission WITHOUT any descriptor heaps still flushes pending copies
    // strictly before `host.submit(ids)`.
    let cl_no_heap = new_command_list_with_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        Some(Arc::clone(&va_table)),
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl_no_heap");
    cl_no_heap.state.ensure_empty_graphics_segment_for_test();
    let cl_nh_id = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cl_nh_id).unwrap();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cl_nh_id,
                CommandListKind::Graphics,
                slab_buf,
                8192,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote no-heap")
    );
    let _ = host.end_command_list(cl_nh_id);
    host.destroy_command_list(cl_nh_id);
    assert_eq!(unsafe { cmd_close(cl_no_heap.as_void_ptr()) }, S_OK);
    spy.take_events();
    let single = [cl_no_heap.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, single.as_ptr());
    }
    let evs2 = spy.take_events();
    let copy2 = evs2
        .iter()
        .position(|e| {
            matches!(e, ShadowOrderEvent::Copy(c) if c.src.offset == 8192 && c.src.size == 4096)
        })
        .expect("no-heap pre-submit copy");
    let sub2_pre = evs2
        .iter()
        .position(|e| matches!(e, ShadowOrderEvent::Submit(1)))
        .expect("no-heap pre-submit");
    assert!(copy2 < sub2_pre);
    assert_eq!(shadow_arena.ownership_telemetry().pre_submit_flushes, 2);
    assert_eq!(
        shadow_arena.ownership_telemetry().pre_submit_copy_bytes,
        8192
    );

    drop(new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        slab_va,
        &tracker,
    ));
}

#[test]
fn shadow_arena_1095_concurrent_queue_serialization_retired_slab_and_fail_closed() {
    use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let hook_host = Arc::new(ShadowHookHost::new());
    let host: Arc<dyn HostGpu> = hook_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let sa = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );

    let slab_size = 16 * 1024u64;
    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(0x7_B000_0000, slab_size, slab_buf);
    let _entry = sa.ensure_shadow(slab_buf).expect("shadow").entry;
    let rec_cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(rec_cmd).unwrap();

    // 1. Concurrent queue serialization: Queue 2 must block until Queue 1's in-flight pre-submit
    //    flush finishes even though `pending_pre_submit_copies` was already drained.
    assert!(
        sa.promote_range_to_shadow(
            &*host,
            rec_cmd,
            CommandListKind::Compute,
            slab_buf,
            0,
            4096,
            PromoteMode::ReadModifyWrite,
        )
        .expect("promote")
    );
    let q1_entered = BoundedGate::new();
    let q1_release = BoundedGate::new();
    let _release_q1 = q1_release.release_guard();
    let q1_done = Arc::new(AtomicBool::new(false));
    let q2_finished_after_q1 = Arc::new(AtomicBool::new(false));

    let sa1 = Arc::clone(&sa);
    let host1 = Arc::clone(&host);
    let entered1 = Arc::clone(&q1_entered);
    let release1 = Arc::clone(&q1_release);
    let done1 = Arc::clone(&q1_done);
    let t1 = std::thread::spawn(move || {
        sa1.flush_pending_pre_submit_copies(&*host1, |cmd, _timeout| {
            entered1.release();
            let _ = release1.wait_timeout(DEFAULT_TIMEOUT);
            done1.store(true, Ordering::Release);
            host1.destroy_command_list(cmd);
            Ok(())
        })
        .expect("q1 flush");
    });

    q1_entered.wait("queue 1 entered pre-submit copy flush");
    // Queue 1 drained the Vec, yet `has_pending_pre_submit_copies()` MUST remain `true`!
    assert!(sa.has_pending_pre_submit_copies());

    let sa2 = Arc::clone(&sa);
    let host2 = Arc::clone(&host);
    let done2 = Arc::clone(&q1_done);
    let order_ok = Arc::clone(&q2_finished_after_q1);
    let t2 = std::thread::spawn(move || {
        let res = sa2
            .flush_pending_pre_submit_copies(&*host2, |cmd, _timeout| {
                host2.destroy_command_list(cmd);
                Ok(())
            })
            .expect("q2 flush");
        assert_eq!(res, 0);
        order_ok.store(done2.load(Ordering::Acquire), Ordering::Release);
    });

    std::thread::sleep(std::time::Duration::from_millis(25));
    assert!(!q1_done.load(Ordering::Acquire));
    q1_release.release();
    t1.join().unwrap();
    t2.join().unwrap();
    assert!(
        q2_finished_after_q1.load(Ordering::Acquire),
        "Queue 2 must wait until Queue 1 completes its in-flight pre-submit copy flush"
    );
    assert!(!sa.has_pending_pre_submit_copies());

    // 2. Retired/evicted slab safety: draining a span whose `entry_id` was evicted skips cleanly.
    assert!(
        sa.promote_range_to_shadow(
            &*host,
            rec_cmd,
            CommandListKind::Compute,
            slab_buf,
            4096,
            4096,
            PromoteMode::ReadModifyWrite,
        )
        .expect("promote evicted")
    );
    assert!(sa.has_pending_pre_submit_copies());
    assert!(sa.evict_shadow(slab_buf));
    let flushes_before = sa.ownership_telemetry().pre_submit_flushes;
    let flushed_bytes = sa
        .flush_pending_pre_submit_copies(&*host, |cmd, _| {
            host.destroy_command_list(cmd);
            panic!("retired slab copy must not submit");
        })
        .expect("retired skip");
    assert_eq!(flushed_bytes, 0);
    assert!(!sa.has_pending_pre_submit_copies());
    assert_eq!(sa.ownership_telemetry().pre_submit_flushes, flushes_before);

    // 3. Fail-closed on non-DeviceLost error re-queues live spans accurately.
    let _entry2 = sa.ensure_shadow(slab_buf).expect("re-ensure").entry;
    assert!(
        sa.promote_range_to_shadow(
            &*host,
            rec_cmd,
            CommandListKind::Compute,
            slab_buf,
            0,
            4096,
            PromoteMode::ReadModifyWrite,
        )
        .expect("promote retry")
    );
    let err = sa
        .flush_pending_pre_submit_copies(&*host, |cmd, _| {
            host.destroy_command_list(cmd);
            Err(GpuError::Timeout)
        })
        .unwrap_err();
    assert_eq!(err, GpuError::Timeout);
    assert_eq!(sa.pending_pre_submit_copy_count(), 1);
    let retry_bytes = sa
        .flush_pending_pre_submit_copies(&*host, |cmd, _| {
            host.destroy_command_list(cmd);
            Ok(())
        })
        .expect("retry succeeds");
    assert_eq!(retry_bytes, 4096);
    assert_eq!(sa.pending_pre_submit_copy_count(), 0);

    // 4. Fail-closed on DeviceLost drops pending count cleanly and returns DeviceLost.
    assert!(
        sa.promote_range_to_shadow(
            &*host,
            rec_cmd,
            CommandListKind::Compute,
            slab_buf,
            8192,
            4096,
            PromoteMode::ReadModifyWrite,
        )
        .expect("promote device lost")
    );
    let err_dl = sa
        .flush_pending_pre_submit_copies(&*host, |cmd, _| {
            host.destroy_command_list(cmd);
            Err(GpuError::DeviceLost)
        })
        .unwrap_err();
    assert_eq!(err_dl, GpuError::DeviceLost);
    assert_eq!(sa.pending_pre_submit_copy_count(), 0);

    host.end_command_list(rec_cmd).unwrap();
    host.destroy_command_list(rec_cmd);
}

#[test]
fn shadow_arena_1095_unmap_none_preserves_untouched_shadow_ranges() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::resource::{
        ActiveHostImportRegistry, GuestVaSync, UploadTracker,
        new_resource_with_external_host_import_and_drop_hook, new_resource_with_guest_va_sync,
    };
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE,
    };

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct TestPinner;
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, _shadow_arena, _va, _rt_control, _cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();

    let slab_size = 16 * 1024u64;
    let mut guest_mem = vec![0x33u8; slab_size as usize];
    let guest_base = guest_mem.as_mut_ptr() as u64;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (guest_base..guest_base + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: guest_base as usize,
                allocation_size: slab_size as usize,
                region_base: guest_base as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let shadow_arena_hashed = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::new(DeferredBufferReaper::new_detached()),
        )
        .with_guest_memory_hooks(Some(Arc::clone(&va_query)), Some(Arc::new(TestPinner))),
    );
    let tracker = Arc::new(UploadTracker::default());
    tracker.attach_shadow_arena(&shadow_arena_hashed);

    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(guest_base, slab_size, slab_buf);
    let entry = shadow_arena_hashed
        .ensure_shadow(slab_buf)
        .expect("shadow")
        .entry;

    let active_imports = Arc::new(ActiveHostImportRegistry::default());
    let import_range = active_imports
        .try_reserve(guest_base as usize, slab_size as usize)
        .expect("reserve import range");
    let imported_res = new_resource_with_external_host_import_and_drop_hook(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        guest_base,
        &tracker,
        guest_base as usize,
        Box::new(OkPin),
        import_range,
        None,
    );

    // 1. Imported buffer with hashable guest memory: `Unmap(None)` MUST NOT nuke untouched
    //    `S_shadow` ranges, while selective page hashing detects only modified 4 KiB page 1.
    shadow_arena_hashed.record_gpu_written_range(slab_buf, 0, slab_size);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, slab_size)]);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            ((*imported_res.vtbl).map)(imported_res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        ((*imported_res.vtbl).unmap)(imported_res.as_void_ptr(), 0, std::ptr::null());
    }
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, slab_size)]);
    assert_eq!(shadow_arena_hashed.reconcile_coherent_cpu_writes(), 0);

    // Mutate a byte in page 1 only, then `Unmap(None)`: reconcile invalidates ONLY page 1.
    guest_mem[4096 + 16] ^= 0xFF;
    unsafe {
        assert_eq!(
            ((*imported_res.vtbl).map)(imported_res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        ((*imported_res.vtbl).unmap)(imported_res.as_void_ptr(), 0, std::ptr::null());
    }
    assert_eq!(shadow_arena_hashed.reconcile_coherent_cpu_writes(), 1);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, slab_size)]);
    assert!(shadow_arena_hashed.has_written_copy(slab_buf, 4096));
    assert!(!shadow_arena_hashed.has_written_copy(slab_buf, 0));

    // Explicit `Unmap(Some([0..4096)))` still invalidates immediately.
    unsafe {
        assert_eq!(
            ((*imported_res.vtbl).map)(imported_res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        let written = D3D12_RANGE {
            begin: 0,
            end: 4096,
        };
        ((*imported_res.vtbl).unmap)(imported_res.as_void_ptr(), 0, &written);
    }
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(4096, slab_size)]);

    // 2. Clean `Unmap(None)` on `guest_va_sync` skips invalidating `ShadowArena`.
    let sync_buf = make_slab_buf(&*host, slab_size);
    let mut sync_mem = vec![0x55u8; slab_size as usize];
    let sync_va = sync_mem.as_mut_ptr() as u64;
    buffer_addrs.insert_uma_slab(sync_va, slab_size, sync_buf);
    let sync_entry = shadow_arena_hashed
        .ensure_shadow(sync_buf)
        .expect("sync shadow")
        .entry;
    let sync_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (sync_va..sync_va + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: sync_va as usize,
                allocation_size: slab_size as usize,
                region_base: sync_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let sync = GuestVaSync::with_transient_pinner(
        sync_va as usize,
        slab_size as usize,
        sync_query,
        Some(Arc::new(TestPinner)),
    );
    let sync_res = new_resource_with_guest_va_sync(
        Arc::clone(&host),
        ResourceHandle::Buffer(sync_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        sync_va,
        &tracker,
        sync,
    );
    // Initial flush captures baseline snapshot, then mark `[0..8192)` as Shadow-owned.
    let _ = sync_res.state.inner.flush_upload_detailed();
    shadow_arena_hashed.record_gpu_written_range(sync_buf, 0, 8192);
    assert_eq!(sync_entry.shadow_ranges_snapshot(), vec![(0, 8192)]);
    unsafe {
        assert_eq!(
            ((*sync_res.vtbl).map)(sync_res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            crate::com::S_OK
        );
        ((*sync_res.vtbl).unmap)(sync_res.as_void_ptr(), 0, std::ptr::null());
    }
    assert_eq!(
        sync_entry.shadow_ranges_snapshot(),
        vec![(0, 8192)],
        "clean Unmap(None) on guest_va_sync must preserve untouched Shadow range"
    );
}

#[test]
fn shadow_arena_loop2_shifted40_root_constant_shadows_and_clears_wp_and_clear_state() {
    use crate::cmdlist::draws::cmd_set_pipeline_state;
    use crate::cmdlist::recording::diag_compute_psb_shadow_decision_with_shifted;
    use crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED;
    use crate::pipeline::{
        ComputePipelineTemplate, ComputeSpirvMeta, RootConstShiftedVa,
        new_compute_pipeline_with_shared_template,
    };

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, va_table, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    // Minimal compute SPIR-V:
    // - param 0 = Constants(2 dwords):
    //   PC[0] = u64(PC[0]) << 8 -> F_va(..., true)   (mutating shifted 40-bit VA)
    //   PC[1] = u64(PC[1]) << 8 -> F_va(..., false)  (read-only shifted 40-bit VA -> excluded)
    // - private VA-table header at PC[2..10]
    let mut words: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 0, 80, 0];
    let mut emit = |op: u32, ops: &[u32]| {
        words.push((((ops.len() + 1) as u32) << 16) | (op & 0xFFFF));
        words.extend_from_slice(ops);
    };
    emit(17, &[1]); // OpCapability Shader
    emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    emit(15, &[5, 22, 0x6E69_616D, 0]); // OpEntryPoint GLCompute %22 "main"
    emit(19, &[1]); // void
    emit(20, &[2]); // bool
    emit(21, &[3, 32, 0]); // u32
    emit(21, &[4, 64, 0]); // u64
    emit(23, &[5, 3, 2]); // uvec2
    emit(30, &[6, 5, 2]); // { uvec2, bool }
    emit(33, &[7, 6, 5, 3, 2]); // fn(uvec2, u32, bool) -> { uvec2, bool }
    emit(33, &[8, 1]); // fn() -> void
    emit(30, &[9, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]); // RootBlock: 2 guest + 8 VA
    emit(32, &[10, 9, 9]); // ptr PushConstant RootBlock
    emit(32, &[11, 9, 3]); // ptr PushConstant u32
    emit(59, &[10, 12, 9]); // %12 = OpVariable PushConstant
    emit(42, &[2, 13]); // false
    emit(41, &[2, 14]); // true
    emit(43, &[3, 15, 0]); // 0u32
    emit(43, &[3, 16, 1]); // 1u32
    emit(43, &[3, 17, 2]); // 2u32
    emit(43, &[3, 18, 4]); // 4u32
    emit(43, &[3, 19, VA_ENTRY_FLAG_WRITE_PROTECTED as u32]); // 16u32
    emit(43, &[4, 20, 8, 0]); // 8u64
    emit(43, &[4, 21, 32, 0]); // 32u64
    // VA helper %23(uvec2, u32, bool) -> { uvec2, bool }
    emit(54, &[6, 23, 2, 7]);
    emit(55, &[5, 24]);
    emit(55, &[3, 25]);
    emit(55, &[2, 26]);
    emit(248, &[27]);
    emit(65, &[11, 28, 12, 17]); // AC(pc, 2)
    emit(61, &[3, 29, 28]);
    emit(199, &[3, 30, 29, 19]); // & 16
    emit(80, &[6, 31, 24, 26]);
    emit(254, &[31]);
    emit(56, &[]);
    // main %22()
    emit(54, &[1, 22, 0, 8]);
    emit(248, &[32]);
    // Mutating: u64(PC[0]) << 8 -> split -> F_va(..., true)
    emit(65, &[11, 33, 12, 15]);
    emit(61, &[3, 34, 33]);
    emit(113, &[4, 35, 34]);
    emit(196, &[4, 36, 35, 20]);
    emit(113, &[3, 37, 36]);
    emit(194, &[4, 38, 36, 21]);
    emit(113, &[3, 39, 38]);
    emit(80, &[5, 40, 37, 39]);
    emit(57, &[6, 41, 23, 40, 18, 14]);
    // Read-only: u64(PC[1]) << 8 -> split -> F_va(..., false)
    emit(65, &[11, 42, 12, 16]);
    emit(61, &[3, 43, 42]);
    emit(113, &[4, 44, 43]);
    emit(196, &[4, 45, 44, 20]);
    emit(113, &[3, 46, 45]);
    emit(194, &[4, 47, 45, 21]);
    emit(113, &[3, 48, 47]);
    emit(80, &[5, 49, 46, 48]);
    emit(57, &[6, 50, 23, 49, 18, 13]);
    emit(253, &[]);
    emit(56, &[]);

    let rs_desc = gantry_host_api::pipeline::RootSignatureDesc::new(&[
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
    ]);
    let rs_id = host.create_root_signature(&rs_desc).expect("root sig");
    let rs_owner = Arc::new(OwnedRootSignature::new(
        Arc::clone(&host),
        rs_id,
        Arc::clone(&cl.state.deferred_host_handle_reaper),
    ));
    let root_params = vec![RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let meta = ComputeSpirvMeta {
        uses_va_translated_bda: true,
        va_table_root_param: Some(1),
        mutating_unknown_root: false,
        mutating_va_translated: true,
        ..ComputeSpirvMeta::default()
    };
    let tmpl = Arc::new(ComputePipelineTemplate::new(
        rs_id,
        Arc::new(words),
        None,
        None,
        Some(Arc::clone(&rs_owner)),
    ));
    let pso = new_compute_pipeline_with_shared_template(
        Arc::clone(&host),
        tmpl,
        root_params.clone(),
        meta,
    );
    let expected = [RootConstShiftedVa {
        param: 0,
        dword: 0,
        shift_bits: 8,
    }];
    assert_eq!(
        pso.state.compute_mutating_root_const_shifted_vas().as_ref(),
        &expected
    );

    // 256-byte-aligned 40-bit guest VAs (above 4 GiB so the high byte is non-zero).
    let size = 65536u64;
    let wr_va = 0x2_E000_0100u64;
    let ro_va = 0x2_F000_0100u64;
    let wr_slab = make_slab_buf(&*host, size);
    let ro_slab = make_slab_buf(&*host, size);
    buffer_addrs.insert_uma_slab(0x2_E000_0000u64, size, wr_slab);
    buffer_addrs.insert_uma_slab(0x2_F000_0000u64, size, ro_slab);

    unsafe {
        cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.compute_pso_mutating_root_const_shifted_vas.as_ref(),
            &expected
        );
        rec.compute_root.params = root_params;
    }

    let consts = [(wr_va >> 8) as u32, (ro_va >> 8) as u32];
    unsafe {
        cmd_set_compute_root_32bit_constants(
            cl.as_void_ptr(),
            0,
            consts.len() as u32,
            consts.as_ptr().cast(),
            0,
        );
    }

    // Reject out-of-range shift_bits (0 and 25) and confirm valid shift_bits=8 requests only wr_slab.
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(matches!(
            diag_compute_psb_shadow_decision_with_shifted(
                true,
                false,
                false,
                0,
                false,
                true,
                &[],
                &[
                    RootConstShiftedVa {
                        param: 0,
                        dword: 0,
                        shift_bits: 0,
                    },
                    RootConstShiftedVa {
                        param: 0,
                        dword: 0,
                        shift_bits: 25,
                    },
                ],
                None,
                true,
                true,
                &rec.compute_root,
                Some(shadow_arena.as_ref()),
            ),
            DiagComputePsbDecision::Admit {
                use_shadow_safe_va_table: true,
                ..
            }
        ));
        match diag_compute_psb_shadow_decision_with_shifted(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            &expected,
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => assert_eq!(ids, vec![wr_slab]),
            _ => panic!("expected NeedsShadows([wr_slab]) for shifted 40-bit root constant"),
        }
    }

    // Dispatch creates shadow for wr_slab (never ro_slab) and clears WP on the shadow chunk.
    unsafe {
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(shadow_arena.has_current_shadow(wr_slab));
    assert!(!shadow_arena.has_current_shadow(ro_slab));
    {
        let rec = cl.state.recording.lock().unwrap();
        match diag_compute_psb_shadow_decision_with_shifted(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            &expected,
            None,
            true,
            true,
            &rec.compute_root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::AdmitShadow {
                use_shadow_safe_va_table: true,
                pending_written,
                ..
            } => {
                assert_eq!(pending_written.slab_ranges().len(), 1);
                assert_eq!(pending_written.slab_ranges()[0].0, wr_slab);
                assert_eq!(pending_written.slab_ranges()[0].1, 0x100);
            }
            _ => {
                panic!("expected AdmitShadow with pending written_slab_ranges for shadowed wr_slab")
            }
        }
    }

    cl.state.commit_pending_va_table_uploads();
    let safe_snap = va_table
        .latest_shadow_safe_snapshot()
        .expect("shadow-safe VA snapshot");
    let shadow_bda = shadow_arena.get(wr_slab).expect("shadow").chunks[0].shadow_bda;
    let ro_bda = host.buffer_address(ro_slab).expect("ro_slab host BDA");
    assert!(matches!(
        safe_snap.lookup_guest_va(wr_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 0x100
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(ro_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == ro_bda + 0x100
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));

    // ClearState clears `compute_pso_mutating_root_const_shifted_vas`.
    unsafe {
        crate::cmdlist::cmd_clear_state(cl.as_void_ptr(), std::ptr::null_mut());
    }
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .compute_pso_mutating_root_const_shifted_vas
            .is_empty()
    );
}

#[test]
fn shadow_arena_reconcile_before_promote_preserves_promoted_range_writable() {
    use crate::cmdlist::shadow_arena::PromoteMode;
    use crate::cmdlist::va_table::VA_ENTRY_FLAG_WRITE_PROTECTED;
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct TestPinner;
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    let slab_size = 3 * 4096u64;
    let mut guest_ram = vec![0x33u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        let addr_u64 = addr as u64;
        if (base_va..base_va + slab_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });

    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline))
        .with_guest_memory_hooks(Some(va_query), Some(Arc::new(TestPinner))),
    );
    let va_table = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    ));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    va_table.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let slab_buf = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab_buf);
    let entry = shadow_arena.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_bda = entry.chunks[0].shadow_bda;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // Seed page 0 [0..4096) as Shadow-owned and sync baseline epoch.
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                0,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote page 0")
    );
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 0);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 4096)]);

    // Simulate a prior coherent CPU write on unrelated page 0 signaled by Unmap/submit.
    guest_ram[16] ^= 0xFF;
    shadow_arena.advance_reconcile_epoch();

    // Step 1 (draws.rs / indirect.rs): reconcile coherent CPU writes BEFORE promote_in_band().
    assert_eq!(shadow_arena.reconcile_coherent_cpu_writes(), 1);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 4096)]);

    // Step 2: promote this dispatch's destination range on page 1 [4096..8192).
    // Must bump generation (for VA-table rebuild) without bumping reconcile_epoch (#1139).
    let gen_before_promote = shadow_arena.generation();
    assert!(
        shadow_arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab_buf,
                4096,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote page 1")
    );
    assert!(shadow_arena.generation() > gen_before_promote);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 8192)]);

    // Step 3: concurrent guest CPU write touches another byte on the SAME 4 KiB page 1.
    guest_ram[4096 + 3000] ^= 0xAA;

    // Step 4: the VA-table sync that follows keeps the just-promoted page 1 writable.
    shadow_arena.reconcile_coherent_cpu_writes();
    va_table.sync_shadow_safe_snapshot().expect("va sync 1");
    let snap1 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 8192)]);
    assert_eq!(
        shadow_arena
            .ownership_telemetry()
            .coherent_page_invalidations,
        1
    );
    assert!(matches!(
        snap1.lookup_guest_va(base_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        snap1.lookup_guest_va(base_va + 4096, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 4096
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // A later epoch (a submission) finds the write. The page stays shadow owned, so the VA table
    // does not change and the write reaches it by a copy.
    shadow_arena.advance_reconcile_epoch();
    shadow_arena.reconcile_coherent_cpu_writes();
    va_table.sync_shadow_safe_snapshot().expect("va sync 2");
    let snap2 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 8192)]);
    assert_eq!(
        shadow_arena
            .ownership_telemetry()
            .coherent_page_invalidations,
        2
    );
    assert!(matches!(
        snap2.lookup_guest_va(base_va + 4096, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 4096
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // Same contract for `record_gpu_written_range` on page 2 [8192..12288).
    let gen_before_record = shadow_arena.generation();
    shadow_arena.record_gpu_written_range(slab_buf, 8192, 4096);
    assert!(shadow_arena.generation() > gen_before_record);
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 12288)]);

    guest_ram[8192 + 512] ^= 0x55;
    shadow_arena.reconcile_coherent_cpu_writes();
    va_table.sync_shadow_safe_snapshot().expect("va sync 3");
    let snap3 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 12288)]);
    assert_eq!(
        shadow_arena
            .ownership_telemetry()
            .coherent_page_invalidations,
        2
    );
    assert!(matches!(
        snap3.lookup_guest_va(base_va + 8192, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 8192
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    shadow_arena.advance_reconcile_epoch();
    shadow_arena.reconcile_coherent_cpu_writes();
    va_table.sync_shadow_safe_snapshot().expect("va sync 4");
    let snap4 = va_table.latest_shadow_safe_snapshot().unwrap();
    assert_eq!(entry.shadow_ranges_snapshot(), vec![(0, 12288)]);
    assert_eq!(
        shadow_arena
            .ownership_telemetry()
            .coherent_page_invalidations,
        3
    );
    assert!(matches!(
        snap4.lookup_guest_va(base_va + 8192, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_bda + 8192
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_loop3_host_visible_upload_ring_buffer_host_ptr_and_map_fallback() {
    use crate::pipeline::IndirectVaRootDesc;

    fn run_case(host: Arc<dyn HostGpu>, hold_persistent_map: bool) {
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let timeline = Arc::new(DeviceTimeline::new());
        let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        let shadow_arena = Arc::new(
            ShadowArenaOwner::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Arc::clone(&buf_reaper),
            )
            .with_device_timeline(Arc::clone(&timeline)),
        );

        let ring_size: u64 = 256 * 1024;
        let ring_offset: u64 = 640;
        let slab_size: u64 = 64 * 1024;
        let dst_a_va = 0x3_8100_0000u64;
        let dst_b_va = 0x3_9100_0000u64;
        let beyond_va = 0x3_A100_0000u64;

        let task_buf = make_slab_buf(&*host, ring_size);
        let task_bda = host.buffer_address(task_buf).expect("task bda");
        let dst_a_slab = make_slab_buf(&*host, slab_size);
        let dst_b_slab = make_slab_buf(&*host, slab_size);
        let beyond_slab = make_slab_buf(&*host, slab_size);

        // Committed D3D12_HEAP_TYPE_UPLOAD buffers register their host BDA (`is_uma_slab == false`),
        // not a Win32 VirtualAlloc VA.
        buffer_addrs.insert(task_bda, ring_size, task_buf);
        buffer_addrs.insert_uma_slab(dst_a_va, slab_size, dst_a_slab);
        buffer_addrs.insert_uma_slab(dst_b_va, slab_size, dst_b_slab);
        buffer_addrs.insert_uma_slab(beyond_va, slab_size, beyond_slab);

        // Write 3 x 40-byte tasks at non-zero `ring_offset = 640`.
        // Dispatch covers 2 tasks (`gx = 1, wg = [2, 1, 1]`), so task 2 (`beyond_va`) must be ignored.
        let mut mapped = host
            .map_buffer(task_buf, 0, ring_size)
            .expect("map upload ring");
        mapped
            .write(ring_offset, &(dst_a_va + 0x100).to_le_bytes())
            .unwrap();
        mapped
            .write(ring_offset + 8, &(dst_b_va + 0x200).to_le_bytes())
            .unwrap();
        mapped
            .write(ring_offset + 40 + 8, &0u64.to_le_bytes())
            .unwrap();
        mapped
            .write(ring_offset + 80, &(beyond_va + 0x80).to_le_bytes())
            .unwrap();
        let _kept_map = if hold_persistent_map {
            // Keep the exclusive `map_buffer` slot occupied to prove `buffer_host_ptr` reads
            // succeed on persistently-mapped `Upload` rings without `already mapped` failure.
            Some(mapped)
        } else {
            host.unmap_buffer(mapped);
            None
        };

        let indirect_descs = [
            IndirectVaRootDesc {
                desc_param: 0,
                stride_bytes: 40,
                va_field_offset: 0,
            },
            IndirectVaRootDesc {
                desc_param: 0,
                stride_bytes: 40,
                va_field_offset: 8,
            },
        ];
        let mut root = PhaseRootState::default();
        root.params = vec![RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }];
        root.pso_params = Some(Arc::new(root.params.clone()));
        let sub_addr = task_bda + ring_offset;
        let sub_size = ring_size - ring_offset;
        root.descriptors
            .insert(0, (sub_addr, sub_size, Some(task_buf), None));
        root.descriptor_guest_vas.insert(0, sub_addr);

        let ictx = IndirectVaDispatchCtx {
            descs: &indirect_descs,
            gx: 1,
            gy: 1,
            gz: 1,
            workgroup_size: [2, 1, 1],
            is_indirect_dispatch: false,
            va_query: None,
            memory_pinner: None,
            owner: None,
        };

        // Pass 1: discovers `[dst_a_slab, dst_b_slab]` and requests shadows (`NeedsShadows`).
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(ictx),
            true,
            true,
            &root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::NeedsShadows(ids) => {
                assert_eq!(ids, vec![dst_a_slab, dst_b_slab]);
            }
            _ => panic!("expected NeedsShadows for host-visible upload ring buffer"),
        }

        shadow_arena.ensure_shadow(dst_a_slab).unwrap();
        shadow_arena.ensure_shadow(dst_b_slab).unwrap();

        // Pass 2: returns `AdmitShadow` with exact slab-relative `written_slab_ranges`.
        match diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(ictx),
            true,
            true,
            &root,
            Some(shadow_arena.as_ref()),
        ) {
            DiagComputePsbDecision::AdmitShadow {
                pending_written,
                use_shadow_safe_va_table,
                ..
            } => {
                assert!(use_shadow_safe_va_table);
                assert_eq!(
                    pending_written.slab_ranges(),
                    &[
                        (dst_a_slab, 0x100, slab_size - 0x100),
                        (dst_b_slab, 0x200, slab_size - 0x200),
                    ][..]
                );
            }
            _ => panic!("expected AdmitShadow for host-visible upload ring buffer"),
        }
        assert!(!shadow_arena.has_current_shadow(beyond_slab));

        drop(_kept_map);
        host.destroy_buffer(task_buf);
        host.destroy_buffer(dst_a_slab);
        host.destroy_buffer(dst_b_slab);
        host.destroy_buffer(beyond_slab);
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    // `MockHost` implements `buffer_host_ptr` (tested with an open persistent `map_buffer` window).
    run_case(Arc::new(gantry_host_api::mock::MockHost::new()), true);
    // `ReplayTestHost` leaves `buffer_host_ptr` unimplemented (`Unsupported`), exercising the
    // `map_buffer` / `read` / `unmap_buffer` fallback path.
    run_case(
        Arc::new(ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024)),
        false,
    );
}

#[test]
fn shadow_arena_read_host_visible_buffer_bytes_fail_closed_and_pin_denial() {
    use crate::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use crate::pipeline::IndirectVaRootDesc;

    struct DenyAllPinner;
    impl GuestMemoryPinner for DenyAllPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            None
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );

    let buf_size = 4096u64;
    let usage = BufferUsage {
        shader_read: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..BufferUsage::NONE
    };
    let dev_buf = host
        .create_buffer(&BufferDesc::new(buf_size, usage).in_memory(MemoryClass::Device))
        .expect("create device buffer");
    let up_buf = host
        .create_buffer(&BufferDesc::new(buf_size, usage).in_memory(MemoryClass::Upload))
        .expect("create upload buffer");
    let dst_va = 0x3_B200_0000u64;
    let dst_slab = make_slab_buf(&*host, 64 * 1024);
    buffer_addrs.insert_uma_slab(dst_va, 64 * 1024, dst_slab);

    // Populate `up_buf` at offset 128.
    let mut mapped = host.map_buffer(up_buf, 0, buf_size).unwrap();
    mapped.write(128, &(dst_va + 0x40).to_le_bytes()).unwrap();
    host.unmap_buffer(mapped);

    // Device-local buffer MUST fail closed (`None`).
    assert!(
        shadow_arena
            .read_host_visible_buffer_bytes(dev_buf, 0, 8)
            .is_none()
    );
    // Zero, oversized, OOB, and overflowing reads MUST fail closed (`None`).
    assert!(
        shadow_arena
            .read_host_visible_buffer_bytes(up_buf, 0, 0)
            .is_none()
    );
    assert!(
        shadow_arena
            .read_host_visible_buffer_bytes(up_buf, 0, 16 * 1024 * 1024 + 1)
            .is_none()
    );
    assert!(
        shadow_arena
            .read_host_visible_buffer_bytes(up_buf, buf_size, 1)
            .is_none()
    );
    assert!(
        shadow_arena
            .read_host_visible_buffer_bytes(up_buf, buf_size - 4, 8)
            .is_none()
    );
    assert!(
        shadow_arena
            .read_host_visible_buffer_bytes(up_buf, u64::MAX - 3, 8)
            .is_none()
    );
    // Valid non-zero offset read returns exact bytes.
    assert_eq!(
        shadow_arena.read_host_visible_buffer_bytes(up_buf, 128, 8),
        Some((dst_va + 0x40).to_le_bytes().to_vec())
    );

    // Loop 3 with a `MemoryClass::Device` task buffer fails closed to `Admit` without crashing.
    let dev_bda = host.buffer_address(dev_buf).unwrap();
    let indirect_descs = [IndirectVaRootDesc {
        desc_param: 0,
        stride_bytes: 40,
        va_field_offset: 0,
    }];
    let mut root = PhaseRootState::default();
    root.params = vec![RootParamMeta::Srv {
        shader_register: 0,
        register_space: 0,
    }];
    root.pso_params = Some(Arc::new(root.params.clone()));
    root.descriptors
        .insert(0, (dev_bda, buf_size, Some(dev_buf), None));
    assert!(matches!(
        diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(IndirectVaDispatchCtx {
                descs: &indirect_descs,
                gx: 1,
                gy: 1,
                gz: 1,
                workgroup_size: [1, 1, 1],
                is_indirect_dispatch: false,
                va_query: None,
                memory_pinner: None,
                owner: None,
            }),
            true,
            true,
            &root,
            Some(shadow_arena.as_ref()),
        ),
        DiagComputePsbDecision::Admit {
            use_shadow_safe_va_table: true,
            ..
        }
    ));

    // When `GuestMemoryPinner` denies pinning a guest-backed `is_uma_slab` task buffer, Loop 3
    // must NOT bypass the denial via `read_host_visible_buffer_bytes`.
    let up_bda = host.buffer_address(up_buf).unwrap();
    let guest_task_va = 0x3_C200_0000u64;
    buffer_addrs.insert_uma_slab(guest_task_va, buf_size, up_buf);
    let mut root_uma = PhaseRootState::default();
    root_uma.params = root.params.clone();
    root_uma.pso_params = root.pso_params.clone();
    root_uma
        .descriptors
        .insert(0, (up_bda + 128, buf_size - 128, Some(up_buf), None));
    root_uma.descriptor_guest_vas.insert(0, guest_task_va + 128);
    let va_query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let addr_u64 = addr as u64;
        if (guest_task_va..guest_task_va + buf_size).contains(&addr_u64) {
            Some(GuestVirtualAllocation {
                allocation_base: guest_task_va as usize,
                allocation_size: buf_size as usize,
                region_base: guest_task_va as usize,
                region_size: buf_size as usize,
                protection: 0x04,
                committed: true,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let deny_pinner = DenyAllPinner;
    assert!(matches!(
        diag_compute_psb_shadow_decision(
            true,
            false,
            false,
            0,
            false,
            true,
            &[],
            Some(IndirectVaDispatchCtx {
                descs: &indirect_descs,
                gx: 1,
                gy: 1,
                gz: 1,
                workgroup_size: [1, 1, 1],
                is_indirect_dispatch: false,
                va_query: Some(&va_query),
                memory_pinner: Some(&deny_pinner),
                owner: None,
            }),
            true,
            true,
            &root_uma,
            Some(shadow_arena.as_ref()),
        ),
        DiagComputePsbDecision::Admit {
            use_shadow_safe_va_table: true,
            ..
        }
    ));

    host.destroy_buffer(dev_buf);
    host.destroy_buffer(up_buf);
    host.destroy_buffer(dst_slab);
}

/// Device-backed fixture for the committed `Upload` CPU shadow tests (`#1147`).
struct CommittedUploadFixture {
    host: Arc<dyn HostGpu>,
    dev: ComPtr<crate::device::ID3D12Device>,
}

const UPLOAD_RING_BYTES: u64 = 64 * 1024;
const UPLOAD_SLAB_BYTES: u64 = 64 * 1024;

impl CommittedUploadFixture {
    fn new() -> Self {
        Self::with_host(Arc::new(gantry_host_api::mock::MockHost::new()))
    }

    fn with_host(host: Arc<dyn HostGpu>) -> Self {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            crate::device::d3d12_create_device(
                &host,
                0,
                &crate::com::IID_ID3D12DEVICE,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        let dev = unsafe { ComPtr::from_raw_owned(dev_ptr as *mut crate::device::ID3D12Device) };
        Self { host, dev }
    }

    fn arena(&self) -> &Arc<ShadowArenaOwner> {
        &self.dev.state.shadow_arena
    }

    fn uma_slab(&self, va: u64) -> BufferId {
        let slab = make_slab_buf(&*self.host, UPLOAD_SLAB_BYTES);
        self.dev
            .state
            .buffer_addrs
            .insert_uma_slab(va, UPLOAD_SLAB_BYTES, slab);
        slab
    }

    /// A committed `D3D12_HEAP_TYPE_UPLOAD` buffer of [`UPLOAD_RING_BYTES`], mapped persistently.
    fn mapped_upload(
        &self,
    ) -> (
        ComPtr<crate::resource::ID3D12Resource>,
        BufferId,
        u64,
        *mut u8,
    ) {
        let props = crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_UPLOAD);
        let desc = crate::types::D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: UPLOAD_RING_BYTES,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        };
        let mut res_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*self.dev.vtbl).create_committed_resource)(
                self.dev.as_void_ptr(),
                &props,
                crate::types::D3D12_HEAP_FLAG_NONE,
                &desc,
                crate::types::D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &crate::com::IID_ID3D12RESOURCE,
                &mut res_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        let res =
            unsafe { ComPtr::from_raw_owned(res_ptr as *mut crate::resource::ID3D12Resource) };
        let ResourceHandle::Buffer(buf_id) = res.state.inner.handle else {
            panic!("upload buffer handle");
        };
        let gpu_va = res.state.inner.gpu_address;
        let mut mapped: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped) };
        assert_eq!(hr, S_OK);
        (res, buf_id, gpu_va, mapped.cast::<u8>())
    }
}

/// Write `va` at `offset` through a mapped pointer, as a guest would.
fn store_va(mapped: *mut u8, offset: u64, va: u64) {
    let bytes = va.to_le_bytes();
    // SAFETY: every caller stays inside its live `UPLOAD_RING_BYTES` mapping.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(offset as usize), 8) };
}

fn upload_task_descs() -> [crate::pipeline::IndirectVaRootDesc; 2] {
    [0, 8].map(|va_field_offset| crate::pipeline::IndirectVaRootDesc {
        desc_param: 0,
        stride_bytes: 40,
        va_field_offset,
    })
}

fn upload_task_decision(
    arena: &ShadowArenaOwner,
    buf_id: BufferId,
    address: u64,
    bound_size: u64,
) -> DiagComputePsbDecision {
    let descs = upload_task_descs();
    let mut root = PhaseRootState::default();
    root.params = vec![RootParamMeta::Srv {
        shader_register: 0,
        register_space: 0,
    }];
    root.pso_params = Some(Arc::new(root.params.clone()));
    root.descriptors
        .insert(0, (address, bound_size, Some(buf_id), None));
    root.descriptor_guest_vas.insert(0, address);
    diag_compute_psb_shadow_decision(
        true,
        false,
        false,
        0,
        false,
        true,
        &[],
        Some(IndirectVaDispatchCtx {
            descs: &descs,
            gx: 1,
            gy: 1,
            gz: 1,
            workgroup_size: [2, 1, 1],
            is_indirect_dispatch: false,
            va_query: None,
            memory_pinner: None,
            owner: None,
        }),
        true,
        true,
        &root,
        Some(arena),
    )
}

#[test]
fn shadow_arena_loop3_reads_mapped_committed_upload_shadow_before_host_flush() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = CommittedUploadFixture::new();
    let dst_a_va = 0x3_C100_0000u64;
    let dst_b_va = 0x3_C200_0000u64;
    let host_only_va = 0x3_C300_0000u64;
    let dst_a = fx.uma_slab(dst_a_va);
    let dst_b = fx.uma_slab(dst_b_va);
    let host_only = fx.uma_slab(host_only_va);
    let (res, buf_id, gpu_va, mapped) = fx.mapped_upload();

    let ring_offset = 640u64;
    store_va(mapped, ring_offset, dst_a_va + 0x100);
    store_va(mapped, ring_offset + 8, dst_b_va + 0x200);
    let address = gpu_va + ring_offset;
    let bound = UPLOAD_RING_BYTES - ring_offset;

    // Neither `Unmap` nor a submission happened, so the host buffer is still zero.
    assert_eq!(
        fx.arena()
            .read_host_visible_buffer_bytes(buf_id, ring_offset, 80),
        Some(vec![0u8; 80])
    );
    match upload_task_decision(fx.arena(), buf_id, address, bound) {
        DiagComputePsbDecision::NeedsShadows(ids) => assert_eq!(ids, vec![dst_a, dst_b]),
        _ => panic!("expected NeedsShadows from the mapped CPU shadow"),
    }
    fx.arena().ensure_shadow(dst_a).unwrap();
    fx.arena().ensure_shadow(dst_b).unwrap();
    match upload_task_decision(fx.arena(), buf_id, address, bound) {
        DiagComputePsbDecision::AdmitShadow {
            pending_written, ..
        } => assert_eq!(
            pending_written.slab_ranges(),
            &[
                (dst_a, 0x100, UPLOAD_SLAB_BYTES - 0x100),
                (dst_b, 0x200, UPLOAD_SLAB_BYTES - 0x200),
            ][..]
        ),
        _ => panic!("expected AdmitShadow from the mapped CPU shadow"),
    }

    // Unmapped with an empty written range: the shadow was never flushed, so the host buffer is
    // what the GPU sees and Loop 3 must read it instead.
    let empty = crate::types::D3D12_RANGE { begin: 0, end: 0 };
    unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, &empty) };
    assert_eq!(fx.arena().cpu_shadow_len(buf_id), None);
    assert_eq!(
        fx.arena().read_cpu_shadow_bytes(buf_id, ring_offset, 80),
        None
    );
    let mut host_map = fx.host.map_buffer(buf_id, ring_offset, 8).unwrap();
    host_map
        .write(0, &(host_only_va + 0x300).to_le_bytes())
        .unwrap();
    fx.host.unmap_buffer(host_map);
    match upload_task_decision(fx.arena(), buf_id, address, bound) {
        DiagComputePsbDecision::NeedsShadows(ids) => assert_eq!(ids, vec![host_only]),
        _ => panic!("expected the host buffer fallback after Unmap"),
    }
}

#[test]
fn shadow_arena_cpu_shadow_reads_fail_closed_and_drop_unregisters() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = CommittedUploadFixture::new();
    let dst_va = 0x3_C400_0000u64;
    let dst = fx.uma_slab(dst_va);
    let (res, buf_id, gpu_va, mapped) = fx.mapped_upload();
    let arena = Arc::clone(fx.arena());

    assert_eq!(arena.cpu_shadow_len(buf_id), Some(UPLOAD_RING_BYTES));
    assert!(arena.read_cpu_shadow_bytes(buf_id, 0, 8).is_some());
    for (offset, len) in [
        (0, 0),
        (0, 16 * 1024 * 1024 + 1),
        (UPLOAD_RING_BYTES, 1),
        (UPLOAD_RING_BYTES - 7, 8),
        (u64::MAX, 8),
    ] {
        assert_eq!(arena.read_cpu_shadow_bytes(buf_id, offset, len), None);
    }

    // A footprint past the end of the buffer clamps the task count instead of dropping the read.
    let tail = UPLOAD_RING_BYTES - 40;
    store_va(mapped, tail, dst_va + 0x40);
    match upload_task_decision(&arena, buf_id, gpu_va + tail, UPLOAD_RING_BYTES) {
        DiagComputePsbDecision::NeedsShadows(ids) => assert_eq!(ids, vec![dst]),
        _ => panic!("expected the clamped tail task"),
    }

    drop(res);
    assert!(!arena.cpu_shadows().contains(buf_id));
    assert_eq!(arena.cpu_shadow_len(buf_id), None);
    assert_eq!(arena.read_cpu_shadow_bytes(buf_id, 0, 8), None);
}

#[test]
fn shadow_arena_late_write_probe_finds_bytes_written_after_dispatch() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = CommittedUploadFixture::new();
    let dev_this = fx.dev.as_void_ptr();
    let dst_va = 0x3_C500_0000u64;
    let _dst = fx.uma_slab(dst_va);
    let (_res, _buf_id, gpu_va, mapped) = fx.mapped_upload();
    fx.arena().force_loop3_diag_for_test();
    fx.dev
        .state
        .rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*fx.dev.vtbl).create_command_allocator)(
            dev_this,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &crate::com::IID_ID3D12COMMAND_ALLOCATOR,
            &mut alloc_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let mut list_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*fx.dev.vtbl).create_command_list)(
            dev_this,
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            alloc_ptr,
            std::ptr::null_mut(),
            &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
            &mut list_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let cl = unsafe {
        ComPtr::from_raw_owned(list_ptr as *mut crate::cmdlist::ID3D12GraphicsCommandList)
    };

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    let (rs, pso) = make_dummy_compute_pipeline(
        &fx.host,
        &cl.state.deferred_host_handle_reaper,
        &host_params,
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
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.is_xbox = true;
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_workgroup_size = [2, 1, 1];
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_indirect_va_descs = Arc::from(upload_task_descs());
    }
    let dispatch_at = |offset: u64| unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, gpu_va + offset);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    };
    let list_key = cl.as_void_ptr() as usize;
    let no_inline = |_: usize, _: BufferId, _: u64, _: u64| None;

    // A queue with two tickets outstanding at record time.
    let fence = fx.host.create_fence(0).expect("fence");
    let busy = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&fx.host),
        fence,
    ));
    fx.dev.state.device_timeline.register_queue(&busy);
    busy.record_submitted(2);

    // Zero at `Dispatch()`: queued once, and unrelated submissions neither read nor drop it.
    dispatch_at(640);
    assert_eq!(fx.arena().pending_late_write_probes(), 1);
    store_va(mapped, 640, dst_va + 0x100);
    fx.host.signal_fence(fence, 2).expect("signal");
    assert!(fx.arena().recheck_late_writes(&[0], no_inline).is_empty());
    busy.record_submitted(3);
    let lines = fx.arena().recheck_late_writes(&[list_key], no_inline);
    assert_eq!(lines.len(), 1, "{lines:?}");
    for field in [
        "kind=late_write",
        "src=cpu_shadow",
        "submits_after=2",
        "at_owner_submit=true",
        "valid_vas=1",
        "inflight_at_record=2",
        "inflight_at_owner_submit=1",
        "min_inflight=0",
        "cpu_pending_at_record=0",
        "cpu_pending_at_owner_submit=0",
    ] {
        assert!(lines[0].contains(field), "{field} missing in {}", lines[0]);
    }
    assert_eq!(fx.arena().pending_late_write_probes(), 0);

    fx.host.signal_fence(fence, 3).expect("signal");

    // The same through `ExecuteCommandLists`.
    dispatch_at(1280);
    assert_eq!(fx.arena().pending_late_write_probes(), 1);
    store_va(mapped, 1280, dst_va + 0x200);
    assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
    let queue_desc = crate::types::D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*fx.dev.vtbl).create_command_queue)(
            dev_this,
            &queue_desc,
            &crate::com::IID_ID3D12COMMAND_QUEUE,
            &mut queue_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let queue =
        unsafe { ComPtr::from_raw_owned(queue_ptr as *mut crate::queue::ID3D12CommandQueue) };
    let lists = [cl.as_void_ptr()];
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    assert_eq!(fx.arena().pending_late_write_probes(), 0);
}

#[test]
fn shadow_arena_late_write_probe_queue_is_bounded_and_expires_once() {
    use crate::cmdlist::shadow_arena::{
        LATE_WRITE_SUBMIT_LIMIT, LateWriteProbe, LateWriteSource, MAX_LATE_WRITE_PROBES,
    };

    // Device creation writes process-global PSO gauges that milestone tests assert.
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = CommittedUploadFixture::new();
    let (_res, buf_id, _gpu_va, _mapped) = fx.mapped_upload();
    fx.arena().force_loop3_diag_for_test();
    let probe = |offset: u64| LateWriteProbe {
        list_key: 1,
        source: LateWriteSource::CpuShadow { id: buf_id, offset },
        scan_len: 40,
        stride: 40,
        field_offsets: vec![0],
        va_range: (0x1_0000, 1 << 48),
    };
    fx.arena().queue_late_write_probe(probe(0));
    fx.arena().queue_late_write_probe(probe(0));
    assert_eq!(fx.arena().pending_late_write_probes(), 1);

    let no_inline = |_: usize, _: BufferId, _: u64, _: u64| None;
    for _ in 1..LATE_WRITE_SUBMIT_LIMIT {
        assert!(fx.arena().recheck_late_writes(&[1], no_inline).is_empty());
    }
    let lines = fx.arena().recheck_late_writes(&[1], no_inline);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("kind=still_zero"), "{}", lines[0]);
    assert!(
        lines[0].contains("zero_at_owner_submit=true"),
        "{}",
        lines[0]
    );
    assert!(fx.arena().recheck_late_writes(&[1], no_inline).is_empty());

    for offset in 0..u64::from(MAX_LATE_WRITE_PROBES) + 8 {
        fx.arena().queue_late_write_probe(probe(offset * 40));
    }
    assert_eq!(
        fx.arena().pending_late_write_probes(),
        MAX_LATE_WRITE_PROBES as usize
    );
}

#[test]
fn shadow_arena_loop3_reads_inline_upload_chunk_cpu_memory_before_close() {
    use crate::cmdlist::xbox_slots::xbox_cmdlist_ext_slot_148;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (test_host, buffer_addrs, _reaper, shadow_arena, _va, rt_control, cl) =
        setup_shadow_harness(1024 * 1024);
    let host: Arc<dyn HostGpu> = test_host.clone();
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let dst_va = 0x3_C600_0000u64;
    let dst = make_slab_buf(&*host, UPLOAD_SLAB_BYTES);
    buffer_addrs.insert_uma_slab(dst_va, UPLOAD_SLAB_BYTES, dst);

    let chunk = unsafe { xbox_cmdlist_ext_slot_148(cl.as_void_ptr(), 80, 256) };
    assert!(!chunk.is_null());
    store_va(chunk, 0, dst_va + 0x100);

    let host_params = [
        gantry_host_api::pipeline::RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        gantry_host_api::pipeline::RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
    ];
    let (rs, pso) =
        make_dummy_compute_pipeline(&host, &cl.state.deferred_host_handle_reaper, &host_params);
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
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.retain_root_signature(&rs);
        rec.compute_pso = Some(pso);
        rec.compute_workgroup_size = [2, 1, 1];
        rec.compute_root.params = root_params.clone();
        rec.compute_root.pso_params = Some(Arc::new(root_params));
        rec.compute_pso_uses_va_translated_bda = true;
        rec.compute_pso_va_table_root_param = Some(1);
        rec.compute_pso_mutating_unknown_root = false;
        rec.compute_pso_mutating_va_translated = true;
        rec.compute_pso_mutating_indirect_va_descs = Arc::from(upload_task_descs());
    }
    unsafe {
        cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, chunk as u64);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert!(shadow_arena.has_current_shadow(dst));
}

/// A device on [`ShadowHookHost`] with a mapped task ring and a queue (`#1157`).
struct SubmitScanFixture {
    hook: Arc<ShadowHookHost>,
    fx: CommittedUploadFixture,
    queue: ComPtr<crate::queue::ID3D12CommandQueue>,
    ring: ComPtr<crate::resource::ID3D12Resource>,
    ring_va: u64,
    mapped: *mut u8,
}

type TestList = ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>;

/// Ring offset of the task buffer every list here binds.
const TASKS_AT: u64 = 640;

impl SubmitScanFixture {
    fn new() -> Self {
        let hook = Arc::new(ShadowHookHost::new());
        let fx = CommittedUploadFixture::with_host(hook.clone());
        fx.dev
            .state
            .rt_control
            .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
        let (ring, _, ring_va, mapped) = fx.mapped_upload();
        let queue = Self::new_queue(&fx);
        Self {
            hook,
            fx,
            queue,
            ring,
            ring_va,
            mapped,
        }
    }

    /// A direct queue on the fixture's device.
    fn new_queue(fx: &CommittedUploadFixture) -> ComPtr<crate::queue::ID3D12CommandQueue> {
        let desc = crate::types::D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*fx.dev.vtbl).create_command_queue)(
                fx.dev.as_void_ptr(),
                &desc,
                &crate::com::IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        unsafe { ComPtr::from_raw_owned(queue_ptr as *mut crate::queue::ID3D12CommandQueue) }
    }

    /// Store a destination VA in task `task` of the bound task buffer.
    fn fill(&self, task: u64, va: u64) {
        let _keep_mapped = &self.ring;
        store_va(self.mapped, TASKS_AT + task * 40, va);
    }

    /// An open list with a VA-translated compute PSO that writes through its task buffer.
    fn list(&self) -> TestList {
        let dev = self.fx.dev.as_void_ptr();
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*self.fx.dev.vtbl).create_command_allocator)(
                dev,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &crate::com::IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        let mut list_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*self.fx.dev.vtbl).create_command_list)(
                dev,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        let cl = unsafe {
            ComPtr::from_raw_owned(list_ptr as *mut crate::cmdlist::ID3D12GraphicsCommandList)
        };
        self.bind(&cl);
        cl
    }

    fn bind(&self, cl: &TestList) {
        let host_params = [
            gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
        ];
        let (rs, pso) = make_dummy_compute_pipeline(
            &self.fx.host,
            &cl.state.deferred_host_handle_reaper,
            &host_params,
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
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.is_xbox = true;
            rec.retain_root_signature(&rs);
            rec.compute_pso = Some(pso);
            rec.compute_workgroup_size = [2, 1, 1];
            rec.compute_root.params = root_params.clone();
            rec.compute_root.pso_params = Some(Arc::new(root_params));
            rec.compute_pso_uses_va_translated_bda = true;
            rec.compute_pso_va_table_root_param = Some(1);
            rec.compute_pso_mutating_unknown_root = false;
            rec.compute_pso_mutating_va_translated = true;
            rec.compute_pso_mutating_indirect_va_descs = Arc::from(upload_task_descs());
        }
        unsafe {
            cmd_set_compute_root_shader_resource_view(cl.as_void_ptr(), 0, self.ring_va + TASKS_AT);
        }
    }

    fn close(cl: &TestList) {
        assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
    }

    /// A closed list holding one dispatch.
    fn dispatched_list(&self) -> TestList {
        let cl = self.list();
        unsafe { cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None) };
        Self::close(&cl);
        cl
    }

    /// The recorded host segments of a closed list.
    fn segments(cl: &TestList) -> Vec<CommandListId> {
        cl.state.collect_closed_segments().unwrap()
    }

    /// Record a raw buffer copy on the list's current segment, as `CopyBufferRegion` does.
    fn record_copy(&self, cl: &TestList, src: BufferId, src_off: u64, dst: BufferId, dst_off: u64) {
        let copy = BufferCopy::new(
            gantry_host_api::command::BufferRange::new(src, src_off, 16),
            dst,
            dst_off,
        );
        let mut rec = cl.state.recording.lock().unwrap();
        let id = rec.segments.last().unwrap().id.expect("segment id");
        let result = self.fx.host.copy_buffer(id, &copy);
        assert_eq!(result, Ok(()));
        rec.record_op(
            result,
            crate::cmdlist::recording::ReplayOpRef::CopyBuffer(&copy),
        );
    }

    /// `ExecuteCommandLists`, returning the host calls it made.
    fn execute(&self, lists: &[&TestList]) -> Vec<HookEvent> {
        self.hook.events.lock().unwrap().clear();
        let raw: Vec<*mut c_void> = lists.iter().map(|l| l.as_void_ptr()).collect();
        unsafe {
            ((*self.queue.vtbl).execute_command_lists)(
                self.queue.as_void_ptr(),
                raw.len() as u32,
                raw.as_ptr(),
            );
        }
        self.hook.events.lock().unwrap().clone()
    }

    fn shadow_chunk(&self, slab: BufferId) -> (BufferId, u64) {
        let entry = self.fx.arena().get(slab).expect("shadow entry");
        (entry.chunks[0].buffer_id, entry.chunks[0].shadow_bda)
    }

    fn shadowed_ranges(&self, slab: BufferId) -> usize {
        self.fx
            .arena()
            .get(slab)
            .map_or(0, |e| e.shadow_ranges_snapshot().len())
    }
}

/// The lists of the batch itself: the last submission of `events`.
fn batch_of(events: &[HookEvent]) -> Vec<CommandListId> {
    events
        .iter()
        .rev()
        .find_map(|e| match e {
            HookEvent::Submit(ids) => Some(ids.clone()),
            _ => None,
        })
        .expect("batch submitted")
}

fn scan_delta(
    before: &crate::trace::GpuExecutionMilestonesSnapshot,
) -> crate::trace::GpuExecutionMilestonesSnapshot {
    crate::trace::snapshot_thread_milestones().saturating_sub(*before)
}

/// The host address the committed shadow-safe VA table translates a write to `va` to.
fn translated(cl: &TestList, va: u64) -> Option<u64> {
    let snapshot = cl
        .state
        .va_table
        .as_ref()
        .and_then(|t| t.latest_shadow_safe_snapshot())?;
    let (bda, hit, _) = snapshot.lookup_or_sentinel(va, 4, true, 0, 0);
    hit.then_some(bda)
}

#[test]
fn shadow_arena_submit_scan_promotes_task_buffer_filled_after_dispatch() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_D100_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    let src = make_slab_buf(&*fx.fx.host, 64);

    let cl = fx.list();
    // An earlier write into the destination, then the dispatch that writes it too.
    fx.record_copy(&cl, src, 0, dst, 0x100);
    unsafe { cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None) };
    SubmitScanFixture::close(&cl);
    let original = SubmitScanFixture::segments(&cl);
    assert!(!fx.fx.arena().has_current_shadow(dst));
    let original_versions = cl.state.pending_va_table_upload_versions_for_test();
    assert_eq!(original_versions.len(), 1);

    fx.fill(0, dst_va + 0x100);
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&cl]);

    let (chunk, chunk_bda) = fx.shadow_chunk(dst);
    assert!(fx.shadowed_ranges(dst) > 0);
    let batch = batch_of(&events);
    assert!(
        original.iter().all(|id| !batch.contains(id)),
        "the recorded segments must not run"
    );
    let submit_of = |list: CommandListId| {
        events
            .iter()
            .position(|e| matches!(e, HookEvent::Submit(ids) if ids.contains(&list)))
            .expect("list submitted")
    };
    let (gap_list, gap_at) = events
        .iter()
        .enumerate()
        .find_map(|(i, e)| match e {
            HookEvent::Copy(list, c) if c.src.buffer == dst && c.dst_buffer == chunk => {
                Some((*list, i))
            }
            _ => None,
        })
        .expect("promotion copy");
    let earlier_write = events
        .iter()
        .position(|e| {
            matches!(e, HookEvent::Copy(list, c)
                if batch.contains(list) && c.src.buffer == src && c.dst_buffer == chunk
                    && c.dst_offset == 0x100)
        })
        .expect("earlier write replayed into the shadow");
    let dispatch = events
        .iter()
        .position(|e| matches!(e, HookEvent::Dispatch(list) if batch.contains(list)))
        .expect("replayed dispatch");
    assert!(gap_at < submit_of(gap_list));
    assert!(submit_of(gap_list) < submit_of(batch[0]));
    assert!(earlier_write < dispatch);

    assert_eq!(translated(&cl, dst_va + 0x100), Some(chunk_bda + 0x100));
    let table = cl.state.va_table.as_ref().unwrap();
    let published = table.published_versions_for_test();
    assert_eq!(published.len(), 1, "{published:?}");
    assert!(!published.contains(&original_versions[0]));
    assert!(
        cl.state
            .pending_va_table_upload_versions_for_test()
            .is_empty()
    );

    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_scans, 1);
    assert_eq!(delta.diag_shadow_submit_scan_addresses_found, 1);
    assert_eq!(delta.diag_shadow_submit_scan_ranges_promoted, 1);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 1);
    assert_eq!(delta.diag_shadow_submit_scan_still_zero, 0);
    assert_eq!(delta.diag_shadow_submit_scan_failures, 0);
    assert_eq!(
        delta.diag_shadow_submit_scan_bytes_allocated,
        UPLOAD_SLAB_BYTES
    );

    // A stable resubmit replays as every resubmit does, and promotes nothing.
    let before = crate::trace::snapshot_thread_milestones();
    fx.execute(&[&cl]);
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_scans, 1);
    assert_eq!(delta.diag_shadow_submit_scan_ranges_promoted, 0);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 0);
    assert_eq!(delta.diag_shadow_submit_scan_bytes_allocated, 0);

    // A list recorded now sees the shadow and runs as recorded.
    let next = fx.dispatched_list();
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&next]);
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&next));
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_ranges_promoted, 0);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 0);

    // The same list again after the task buffer changed.
    let dst_b_va = 0x3_D140_0000u64;
    let dst_b = fx.fx.uma_slab(dst_b_va);
    fx.fill(1, dst_b_va + 0x200);
    let before = crate::trace::snapshot_thread_milestones();
    fx.execute(&[&next]);
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_ranges_promoted, 1);
    assert_eq!(
        translated(&next, dst_b_va + 0x200),
        Some(fx.shadow_chunk(dst_b).1 + 0x200)
    );
}

#[test]
fn shadow_arena_submit_scan_replays_only_affected_and_stale_lists() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_D200_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    let a = make_slab_buf(&*fx.fx.host, 64);
    let b = make_slab_buf(&*fx.fx.host, 64);

    // Recorded before anything is shadowed: a reader of the destination, an unrelated list, the
    // owning list, and a second frame of it.
    let reader = fx.list();
    fx.record_copy(&reader, dst, 0x100, b, 0);
    SubmitScanFixture::close(&reader);
    let unrelated = fx.list();
    fx.record_copy(&unrelated, a, 0, b, 16);
    SubmitScanFixture::close(&unrelated);
    let owner = fx.dispatched_list();
    let next_frame = fx.dispatched_list();

    fx.fill(0, dst_va + 0x100);
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&reader, &unrelated, &owner]);
    let batch = batch_of(&events);
    let ran = |cl: &TestList| {
        SubmitScanFixture::segments(cl)
            .iter()
            .any(|id| batch.contains(id))
    };
    assert!(!ran(&reader));
    assert!(ran(&unrelated));
    assert!(!ran(&owner));
    assert_eq!(
        scan_delta(&before).diag_shadow_submit_scan_lists_replayed,
        2
    );
    let (chunk, _) = fx.shadow_chunk(dst);
    assert!(events.iter().any(|e| matches!(e, HookEvent::Copy(list, c)
        if batch.first() == Some(list) && c.src.buffer == chunk && c.dst_buffer == b)));

    // Recorded before the promotion, submitted after it: its VA table is out of date.
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&next_frame]);
    assert_ne!(batch_of(&events), SubmitScanFixture::segments(&next_frame));
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_ranges_promoted, 0);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 1);

    // Reset drops the records.
    assert_eq!(fx.fx.arena().lists_with_submit_scans(), 2);
    let hr = unsafe {
        ((*owner.vtbl).reset)(
            owner.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(fx.fx.arena().lists_with_submit_scans(), 1);
    drop(next_frame);
    assert_eq!(fx.fx.arena().lists_with_submit_scans(), 0);
}

#[test]
fn shadow_arena_submit_scan_replays_later_batch_with_older_va_table_and_no_record() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_D240_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    // Two lists that bind a VA table and hold no scan record.
    let without_record = || {
        let cl = fx.dispatched_list();
        let mut rec = cl.state.recording.lock().unwrap();
        assert!(rec.oldest_va_table_shadow_generation.is_some());
        rec.loop3_scans.clear();
        drop(rec);
        cl
    };
    let before_promotion = without_record();

    // With nothing promoted yet such a list runs as recorded.
    let unpromoted = without_record();
    let events = fx.execute(&[&unpromoted]);
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&unpromoted));

    let owner = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);
    fx.execute(&[&owner]);
    assert!(fx.shadowed_ranges(dst) > 0);
    drop(owner);
    assert_eq!(fx.fx.arena().lists_with_submit_scans(), 0);

    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&before_promotion]);
    assert_ne!(
        batch_of(&events),
        SubmitScanFixture::segments(&before_promotion)
    );
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_stale_lists, 1);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 1);

    // Recorded after the promotion: its table is current.
    let current = without_record();
    let events = fx.execute(&[&current]);
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&current));
}

#[test]
fn shadow_arena_submit_scan_still_zero_submits_recorded_segments() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst = fx.fx.uma_slab(0x3_D300_0000);
    let cl = fx.dispatched_list();
    let original = cl.state.pending_va_table_upload_versions_for_test();
    // Recorded before any table is published, so it carries its own upload.
    let twice = fx.dispatched_list();

    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&cl]);
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&cl));
    assert!(!fx.fx.arena().has_current_shadow(dst));
    assert_eq!(
        cl.state
            .va_table
            .as_ref()
            .unwrap()
            .published_versions_for_test(),
        original
    );
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_scans, 1);
    assert_eq!(delta.diag_shadow_submit_scan_still_zero, 1);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 0);
    assert_eq!(delta.diag_shadow_submit_scan_bytes_allocated, 0);

    // Twice in one batch: the recorded segments run, so their upload is still published.
    let versions = twice.state.pending_va_table_upload_versions_for_test();
    assert_eq!(versions.len(), 1);
    fx.execute(&[&twice, &twice]);
    let published = twice
        .state
        .va_table
        .as_ref()
        .unwrap()
        .published_versions_for_test();
    assert!(published.contains(&versions[0]), "{published:?}");
}

#[test]
fn shadow_arena_submit_scan_execute_indirect_dispatch() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = super::indirect_tests::INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_D400_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    let dev = fx.fx.dev.as_void_ptr();

    let arg_desc = crate::types::D3D12_INDIRECT_ARGUMENT_DESC {
        ty: crate::types::D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        data: unsafe { std::mem::zeroed() },
    };
    let sig_desc = crate::types::D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: 12,
        num_argument_descs: 1,
        p_argument_descs: &arg_desc,
        node_mask: 0,
    };
    let mut sig: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*fx.fx.dev.vtbl).create_command_signature)(
            dev,
            &sig_desc,
            std::ptr::null_mut(),
            &crate::com::IID_ID3D12COMMAND_SIGNATURE,
            &mut sig,
        )
    };
    assert_eq!(hr, S_OK);
    let props = crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT);
    let buf_desc = crate::types::D3D12_RESOURCE_DESC {
        dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let mut arg_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*fx.fx.dev.vtbl).create_committed_resource)(
            dev,
            &props,
            crate::types::D3D12_HEAP_FLAG_NONE,
            &buf_desc,
            crate::types::D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &crate::com::IID_ID3D12RESOURCE,
            &mut arg_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let _args = unsafe { ComPtr::from_raw_owned(arg_ptr as *mut crate::resource::ID3D12Resource) };

    let cl = fx.list();
    unsafe {
        ((*cl.vtbl).execute_indirect)(
            cl.as_void_ptr(),
            sig,
            1,
            arg_ptr,
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    SubmitScanFixture::close(&cl);
    assert_eq!(fx.fx.arena().lists_with_submit_scans(), 1);

    fx.fill(0, dst_va + 0x80);
    let events = fx.execute(&[&cl]);
    let batch = batch_of(&events);
    assert!(
        SubmitScanFixture::segments(&cl)
            .iter()
            .all(|id| !batch.contains(id))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, HookEvent::Dispatch(list) if batch.contains(list)))
    );
    assert_eq!(
        translated(&cl, dst_va + 0x80),
        Some(fx.shadow_chunk(dst).1 + 0x80)
    );
}

#[test]
fn shadow_arena_submit_scan_allocation_bound_and_failures_fall_back() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_D500_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    fx.fill(0, 0);

    // Shadow allocation fails.
    let cl = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);
    *fx.hook.create_buffer_error.lock().unwrap() = Some(GpuError::OutOfMemory);
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&cl]);
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&cl));
    assert!(!fx.fx.arena().has_current_shadow(dst));
    assert_eq!(scan_delta(&before).diag_shadow_submit_scan_failures, 1);

    // The bound refuses the slab.
    fx.fill(0, 0);
    let cl = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);
    fx.fx
        .arena()
        .set_submit_scan_shadow_byte_bound_for_test(UPLOAD_SLAB_BYTES - 1);
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&cl]);
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&cl));
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_refusals, 1);
    assert_eq!(delta.diag_shadow_submit_scan_memory_refusals, 1);
    assert_eq!(delta.diag_shadow_submit_scan_bytes_allocated, 0);
    assert!(!fx.fx.arena().has_current_shadow(dst));

    // The bound covers the total: room for one of two new slabs.
    let other_va = 0x3_D540_0000u64;
    let other = fx.fx.uma_slab(other_va);
    fx.fill(0, 0);
    let cl = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);
    fx.fill(1, other_va + 0x100);
    fx.fx
        .arena()
        .set_submit_scan_shadow_byte_bound_for_test(UPLOAD_SLAB_BYTES);
    let before = crate::trace::snapshot_thread_milestones();
    fx.execute(&[&cl]);
    let delta = scan_delta(&before);
    assert_eq!(
        delta.diag_shadow_submit_scan_bytes_allocated,
        UPLOAD_SLAB_BYTES
    );
    assert_eq!(delta.diag_shadow_submit_scan_refusals, 1);
    assert_eq!(delta.diag_shadow_submit_scan_memory_refusals, 1);
    assert!(fx.fx.arena().has_current_shadow(dst));
    assert!(!fx.fx.arena().has_current_shadow(other));
}

#[test]
fn shadow_arena_submit_scan_allocates_the_whole_slab_and_refuses_2_gib() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    const MIB_16: u64 = 16 << 20;
    const GIB_2: u64 = 2 << 30;
    let small_va = 0x3_D600_0000u64;
    let large_va = 0x4_0000_0000u64;
    let small = make_slab_buf(&*fx.fx.host, MIB_16);
    fx.fx
        .dev
        .state
        .buffer_addrs
        .insert_uma_slab(small_va, MIB_16, small);
    // A 2 GiB registration; only its reported size matters, since no shadow may be created.
    let large = make_slab_buf(&*fx.fx.host, 64 * 1024);
    fx.hook.size_overrides.lock().unwrap().insert(large, GIB_2);
    fx.fx
        .dev
        .state
        .buffer_addrs
        .insert_uma_slab(large_va, GIB_2, large);

    let cl = fx.dispatched_list();
    fx.fill(0, small_va + 0x100);
    fx.fill(1, large_va + 0x100);
    let before = crate::trace::snapshot_thread_milestones();
    fx.execute(&[&cl]);
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_bytes_allocated, MIB_16);
    assert_eq!(delta.diag_shadow_submit_scan_refusals, 1);
    assert_eq!(delta.diag_shadow_submit_scan_memory_refusals, 1);
    assert!(!fx.fx.arena().has_current_shadow(large));
}

#[test]
fn shadow_arena_submit_scan_replay_failure_restores_guest_ownership() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_D700_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    let cl = fx.dispatched_list();
    let original = cl.state.pending_va_table_upload_versions_for_test();
    fx.fill(0, dst_va + 0x100);

    fx.hook.fail_next_direct_end.store(true, Ordering::Release);
    let before = crate::trace::snapshot_thread_milestones();
    let events = fx.execute(&[&cl]);
    assert!(!fx.hook.fail_next_direct_end.load(Ordering::Acquire));
    assert_eq!(batch_of(&events), SubmitScanFixture::segments(&cl));
    assert_eq!(fx.shadowed_ranges(dst), 0);
    assert_eq!(
        cl.state
            .va_table
            .as_ref()
            .unwrap()
            .published_versions_for_test(),
        original
    );
    let delta = scan_delta(&before);
    assert_eq!(delta.diag_shadow_submit_scan_failures, 1);
    assert_eq!(delta.diag_shadow_submit_scan_lists_replayed, 0);

    // The queue still works, and the next submission promotes.
    fx.execute(&[&cl]);
    assert!(fx.shadowed_ranges(dst) > 0);
}

/// `ExecuteCommandLists` of one list, by address, so a test can call it from another thread.
fn execute_on(queue: usize, list: usize) {
    let queue = queue as *mut c_void;
    let raw = [list as *mut c_void];
    let vtbl = unsafe { &*(*(queue as *mut crate::queue::ID3D12CommandQueue)).vtbl };
    unsafe { (vtbl.execute_command_lists)(queue, 1, raw.as_ptr()) };
}

#[test]
fn shadow_arena_submit_of_a_second_queue_waits_until_the_first_is_on_the_host_queue() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let other_queue = SubmitScanFixture::new_queue(&fx.fx);
    let host: Arc<dyn gantry_host_api::HostGpu> = fx.fx.host.clone();
    let fence_id = host.create_fence(0).unwrap();
    let fence = crate::fence::new_fence(host, fence_id, 0, None);
    let fence_addr = fence.as_void_ptr() as usize;
    let dst_va = 0x3_D900_0000u64;
    let dst = fx.fx.uma_slab(dst_va);

    // Holds a VA table from before any promotion and nothing to scan.
    let reader = fx.list();
    reader
        .state
        .recording
        .lock()
        .unwrap()
        .compute_pso_mutating_indirect_va_descs = Arc::from([]);
    unsafe { cmd_dispatch_inner(reader.as_void_ptr(), 1, 1, 1, None) };
    SubmitScanFixture::close(&reader);
    let writer = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);

    let reader_segments = SubmitScanFixture::segments(&reader);
    let (paused_tx, paused_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
    *fx.hook.pause_submit.lock().unwrap() = Some((
        reader_segments[0],
        Box::new(move || {
            paused_tx.send(()).unwrap();
            let _ = resume_rx.recv_timeout(std::time::Duration::from_secs(10));
        }),
    ));
    fx.hook.events.lock().unwrap().clear();
    let reader_call = (
        other_queue.as_void_ptr() as usize,
        reader.as_void_ptr() as usize,
    );
    let writer_call = (
        fx.queue.as_void_ptr() as usize,
        writer.as_void_ptr() as usize,
    );
    let overtook = std::thread::scope(|scope| {
        // The reader is past its staleness check and about to reach the host queue.
        scope.spawn(move || execute_on(reader_call.0, reader_call.1));
        paused_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the reader reaches host submit");
        let second = scope.spawn(move || execute_on(writer_call.0, writer_call.1));
        let started = std::time::Instant::now();
        while fx.fx.arena().submit_gate_waiters() == 0 && !second.is_finished() {
            assert!(started.elapsed() < std::time::Duration::from_secs(10));
            std::thread::yield_now();
        }
        let overtook = second.is_finished();
        // Guest fence operations take no part in the gate, so a queue can still use them while
        // one submission holds it and another waits for it.
        let (fenced_tx, fenced_rx) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let queue = writer_call.0 as *mut c_void;
            let fence = fence_addr as *mut c_void;
            let vtbl = unsafe { &*(*(queue as *mut crate::queue::ID3D12CommandQueue)).vtbl };
            let signalled = unsafe { (vtbl.signal)(queue, fence, 1) };
            let waited = unsafe { (vtbl.wait)(queue, fence, 1) };
            fenced_tx.send((signalled, waited)).unwrap();
        });
        let fenced = fenced_rx.recv_timeout(std::time::Duration::from_secs(5));
        // Leave only what reaches the host queue after the paused reader resumes.
        fx.hook.events.lock().unwrap().clear();
        resume_tx.send(()).unwrap();
        assert_eq!(fenced, Ok((S_OK, S_OK)));
        overtook
    });

    assert!(
        !overtook,
        "the promoting submission must wait for the reader's"
    );
    let first_submit = fx.hook.events.lock().unwrap().iter().find_map(|e| match e {
        HookEvent::Submit(ids) => Some(ids.clone()),
        _ => None,
    });
    assert_eq!(first_submit, Some(reader_segments));
    assert!(fx.shadowed_ranges(dst) > 0);
}

#[test]
fn shadow_arena_submit_scan_revert_leaves_a_rebuilt_shadow_alone() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_DA00_0000u64;
    let dst = fx.fx.uma_slab(dst_va);
    let cl = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);

    // While the replay runs, something else rebuilds the shadow and owns the same range.
    let arena = Arc::clone(&fx.fx.dev.state.shadow_arena);
    let host = Arc::clone(&fx.fx.host);
    *fx.hook.set_root_descriptor_hook.lock().unwrap() = Some(Box::new(move |_, _| {
        assert!(arena.evict_shadow(dst));
        arena.ensure_shadow(dst).unwrap();
        let cmd = host.create_command_list(CommandListKind::Copy).unwrap();
        host.begin_command_list(cmd).unwrap();
        let promoted = arena
            .promote_range_to_shadow_immediate(
                &*host,
                cmd,
                CommandListKind::Copy,
                dst,
                0x100,
                16,
                crate::cmdlist::shadow_arena::PromoteMode::ReadModifyWrite,
            )
            .unwrap();
        assert!(promoted);
        host.end_command_list(cmd).unwrap();
    }));
    fx.hook.fail_next_direct_end.store(true, Ordering::Release);
    fx.execute(&[&cl]);

    assert!(!fx.hook.fail_next_direct_end.load(Ordering::Acquire));
    assert!(fx.shadowed_ranges(dst) > 0);
}

/// Guest RAM for one UMA slab, readable through the arena's guest-memory hooks.
struct GuestSlab {
    _backing: Vec<u8>,
    base: *mut u8,
}

impl GuestSlab {
    fn attach(fx: &SubmitScanFixture) -> Self {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

        struct Pin;
        impl GuestMemoryPin for Pin {}
        struct Pinner;
        impl GuestMemoryPinner for Pinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                Some(Box::new(Pin))
            }
        }

        let size = UPLOAD_SLAB_BYTES as usize;
        let mut backing = vec![0u8; 2 * size];
        let start = backing.as_mut_ptr();
        // SAFETY: the padding to the next multiple of `size` is inside the allocation.
        let aligned = unsafe { start.add(start.align_offset(size)) };
        let base = aligned as usize;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            (base..base + size)
                .contains(&addr)
                .then_some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: size,
                    region_base: base,
                    region_size: size,
                    committed: true,
                    // PAGE_READWRITE.
                    protection: 0x04,
                    is_physical: true,
                })
        });
        fx.fx
            .arena()
            .set_guest_memory_hooks_for_test(query, Arc::new(Pinner));
        Self {
            _backing: backing,
            base: aligned,
        }
    }

    fn va(&self) -> u64 {
        self.base as u64
    }

    /// A CPU write to the byte at `offset` of the slab.
    fn write(&self, offset: usize) {
        // SAFETY: inside the slab; only the arena's hashing reads it at the same time.
        unsafe { self.base.add(offset).write_volatile(0xA5) }
    }
}

/// A list that binds a VA table and has nothing to scan.
fn plain_list(fx: &SubmitScanFixture) -> TestList {
    let list = fx.list();
    list.state
        .recording
        .lock()
        .unwrap()
        .compute_pso_mutating_indirect_va_descs = Arc::from([]);
    unsafe { cmd_dispatch_inner(list.as_void_ptr(), 1, 1, 1, None) };
    SubmitScanFixture::close(&list);
    list
}

/// A CPU write lands in an owned page while one submission sits between its reconcile and
/// `host.submit`, then a second queue submits. Ownership must not move under the first one.
fn second_queue_leaves_ownership_alone_while_the_gate_is_held(second_in_shadow_mode: bool) {
    use crate::cmdlist::shadow_arena::{PromoteMode, RangeClassification};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let other_queue = SubmitScanFixture::new_queue(&fx.fx);
    let guest = GuestSlab::attach(&fx);
    let dst = fx.fx.uma_slab(guest.va());
    let arena = Arc::clone(&fx.fx.dev.state.shadow_arena);
    arena.ensure_shadow(dst).unwrap();
    let host = Arc::clone(&fx.fx.host);
    let cmd = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(cmd).unwrap();
    assert!(
        arena
            .promote_range_to_shadow_immediate(
                &*host,
                cmd,
                CommandListKind::Copy,
                dst,
                0,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .unwrap()
    );
    host.end_command_list(cmd).unwrap();
    let written_pages = || arena.ownership_telemetry().coherent_page_invalidations;

    let first = plain_list(&fx);
    let second = plain_list(&fx);
    let (paused_tx, paused_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
    *fx.hook.pause_submit.lock().unwrap() = Some((
        SubmitScanFixture::segments(&first)[0],
        Box::new(move || {
            paused_tx.send(()).unwrap();
            let _ = resume_rx.recv_timeout(std::time::Duration::from_secs(10));
        }),
    ));
    let first_call = (
        other_queue.as_void_ptr() as usize,
        first.as_void_ptr() as usize,
    );
    let second_call = (
        fx.queue.as_void_ptr() as usize,
        second.as_void_ptr() as usize,
    );
    let held = std::thread::scope(|scope| {
        scope.spawn(move || execute_on(first_call.0, first_call.1));
        paused_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the first submission reaches host submit");
        guest.write(16);
        if !second_in_shadow_mode {
            fx.fx
                .dev
                .state
                .rt_control
                .set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
        }
        let waiting = scope.spawn(move || execute_on(second_call.0, second_call.1));
        let started = std::time::Instant::now();
        while arena.submit_gate_waiters() == 0
            && !waiting.is_finished()
            && started.elapsed() < std::time::Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        let held = (written_pages(), arena.submit_gate_waiters());
        resume_tx.send(()).unwrap();
        held
    });

    assert_eq!(held.0, 0, "no walk while the gate is held");
    assert_eq!(held.1, usize::from(second_in_shadow_mode));
    assert_eq!(arena.submit_gate_waiters(), 0);
    if !second_in_shadow_mode {
        // The walk it left out is made by the next submission that may make it.
        fx.fx
            .dev
            .state
            .rt_control
            .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
        fx.execute(&[&plain_list(&fx)]);
    }
    assert_eq!(written_pages(), 1);
    assert_eq!(
        arena.get(dst).unwrap().classify_range(0, 4096),
        RangeClassification::AllShadow
    );
}

#[test]
fn shadow_arena_submit_of_a_second_queue_reconciles_only_after_the_first_is_submitted() {
    second_queue_leaves_ownership_alone_while_the_gate_is_held(true);
}

#[test]
fn shadow_arena_submit_outside_shadow_mode_defers_the_reconcile_instead_of_waiting() {
    second_queue_leaves_ownership_alone_while_the_gate_is_held(false);
}

#[test]
fn shadow_arena_extent_diag_reports_a_destination_of_unknown_extent() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fx = SubmitScanFixture::new();
    let dst_va = 0x3_DB00_0000u64;
    fx.fx.uma_slab(dst_va);
    fx.fx.arena().force_loop3_diag_for_test();
    let cl = fx.dispatched_list();
    fx.fill(0, dst_va + 0x100);
    fx.execute(&[&cl]);
    // Shadows exist only from the first submission's scan on, so the second one is counted.
    fx.execute(&[&cl]);

    let line = fx.fx.arena().extent_diag_line();
    for field in [
        " slabs=1 unknown_starts=1 known_starts=0 dropped=0 ",
        " submit_scan_known=0 ",
        " bounded_reach_submits=0",
    ] {
        assert!(line.contains(field), "{field:?} in {line}");
    }
    assert!(!line.contains(" submit_scan_unknown=0 "), "{line}");
    assert!(!line.contains(" table_rows_max=0 "), "{line}");
}

#[test]
fn walks_asked_for_at_once_are_one_walk_and_a_later_epoch_gets_its_own() {
    use crate::cmdlist::shadow_arena::PromoteMode;
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT, wait_until};

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    /// Counts pins, and holds the thread that pins while a gate is installed.
    #[derive(Default)]
    struct GatePinner {
        pins: AtomicUsize,
        gate: Mutex<Option<Arc<BoundedGate>>>,
    }
    impl GuestMemoryPinner for GatePinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pins.fetch_add(1, Ordering::SeqCst);
            let gate = self.gate.lock().unwrap_or_else(|p| p.into_inner()).clone();
            if let Some(gate) = gate {
                let _ = gate.wait_timeout(DEFAULT_TIMEOUT);
            }
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let test_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = test_host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let slab_size = 2 * 4096u64;
    let mut guest_ram = vec![0x33u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let va_query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (base_va..base_va + slab_size)
            .contains(&(addr as u64))
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
    });
    let pinner = Arc::new(GatePinner::default());
    let arena = ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&buffer_addrs), reaper)
        .with_device_timeline(timeline)
        .with_guest_memory_hooks(Some(va_query), Some(pinner.clone()));
    let slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab);
    arena.ensure_shadow(slab).expect("shadow");
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    assert!(
        arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab,
                0,
                slab_size,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote")
    );

    let pins = || pinner.pins.load(Ordering::SeqCst);
    let start = pins();
    arena.advance_reconcile_epoch();
    arena.reconcile_coherent_cpu_writes();
    let per_walk = pins() - start;
    assert!(per_walk > 0);

    // Two more callers arrive while a walk is held at its first pin.
    for later_epoch in [false, true] {
        let before = pins();
        arena.advance_reconcile_epoch();
        let pin_gate = BoundedGate::new();
        *pinner.gate.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&pin_gate));
        let while_shut = std::thread::scope(|scope| {
            let _release_pin = pin_gate.release_guard();
            scope.spawn(|| arena.reconcile_coherent_cpu_writes());
            wait_until(DEFAULT_TIMEOUT, "walker reaches first pin", || {
                pins() > before
            });
            if later_epoch {
                arena.advance_reconcile_epoch();
            }
            for _ in 0..2 {
                scope.spawn(|| arena.reconcile_coherent_cpu_writes());
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
            let while_shut = pins() - before;
            *pinner.gate.lock().unwrap_or_else(|p| p.into_inner()) = None;
            pin_gate.release();
            while_shut
        });
        assert_eq!(while_shut, 1, "the others wait for the walk");
        let walks = 1 + usize::from(later_epoch);
        assert_eq!(
            pins() - before,
            walks * per_walk,
            "later_epoch={later_epoch}"
        );
    }

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

/// A CPU write to a part that is already `Shadow` has to reach the shadow before the next
/// submission that reads it there: a recorded root descriptor holds the shadow address, and no
/// later step can point it back at guest memory.
#[test]
fn shadow_arena_cpu_write_to_a_shadowed_part_is_copied_before_the_next_submission() {
    use crate::cmdlist::{cmd_close, new_xbox_command_list_with_uma_allocator_reaper_and_timeline};
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::queue::new_command_queue;
    use crate::resource::UploadTracker;
    use crate::types::D3D12_COMMAND_QUEUE_DESC;

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct OkPinner;
    impl GuestMemoryPinner for OkPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Case {
        WriteThenRecord,
        RecordThenWrite,
        SameListAgain,
        OtherQueue,
    }
    for case in [
        Case::WriteThenRecord,
        Case::RecordThenWrite,
        Case::SameListAgain,
        Case::OtherQueue,
    ] {
        let spy = Arc::new(ShadowOrderSpyHost::new());
        let host: Arc<dyn HostGpu> = spy.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let timeline = Arc::new(DeviceTimeline::new());
        let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
        let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
        rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
        let arena = Arc::new(
            ShadowArenaOwner::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Arc::clone(&reaper),
            )
            .with_device_timeline(Arc::clone(&timeline)),
        );
        let va_table = Arc::new(GpuVaTableOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        ));
        va_table.attach_shadow_arena(Arc::clone(&arena), Arc::clone(&rt_control));
        let descriptors = Arc::new(DescriptorRegistry::new());
        let tracker = Arc::new(UploadTracker::with_device_reapers(
            &host,
            None,
            Arc::clone(&timeline),
            Arc::clone(&reaper),
        ));
        tracker.attach_shadow_arena(&arena);

        let slab_size = 65536u64;
        let mut guest_ram = vec![0x33u8; slab_size as usize];
        let ram = guest_ram.as_mut_ptr();
        let slab_va = ram as u64;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            (slab_va..slab_va + slab_size)
                .contains(&(addr as u64))
                .then_some(GuestVirtualAllocation {
                    allocation_base: slab_va as usize,
                    allocation_size: slab_size as usize,
                    region_base: slab_va as usize,
                    region_size: slab_size as usize,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                    is_physical: false,
                })
        });
        arena.set_guest_memory_hooks_for_test(query, Arc::new(OkPinner));
        let slab_buf = make_slab_buf(&*host, slab_size);
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

        let (rs, pso) = make_dummy_compute_pipeline(
            &host,
            &handle_reaper,
            &[gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            }],
        );
        // A list whose one dispatch writes the slab through a root UAV.
        let record = || {
            let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
                Arc::clone(&host),
                Arc::clone(&descriptors),
                Arc::clone(&buffer_addrs),
                Arc::new(RwLock::new(HashMap::new())),
                Some(Arc::new(
                    UmaAutoImporter::new(
                        Arc::clone(&host),
                        Arc::clone(&buffer_addrs),
                        None,
                        None,
                        true,
                    )
                    .with_device_timeline(Arc::clone(&timeline))
                    .with_deferred_buffer_reaper(Arc::clone(&reaper)),
                )),
                None,
                Arc::clone(&handle_reaper),
                Some(Arc::clone(&timeline)),
                Some(Arc::clone(&va_table)),
                Arc::clone(&rt_control),
                None,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
            )
            .expect("list");
            cl.state.set_shadow_arena(Arc::clone(&arena));
            {
                let mut rec = cl.state.recording.lock().unwrap();
                rec.retain_root_signature(&rs);
                rec.compute_pso = Some(Arc::clone(&pso));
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
                cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, slab_va + 1024);
                cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
                assert_eq!(cmd_close(cl.as_void_ptr()), S_OK);
            }
            cl
        };
        let new_queue = || {
            new_command_queue(
                Arc::clone(&host),
                Arc::clone(&tracker),
                D3D12_COMMAND_QUEUE_DESC {
                    ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    priority: 0,
                    flags: 0,
                    node_mask: 0,
                },
            )
        };
        let (queue, other) = (new_queue(), new_queue());
        let execute = |queue: &ComPtr<crate::queue::ID3D12CommandQueue>,
                       cl: &ComPtr<ID3D12GraphicsCommandList>| {
            let lists = [cl.as_void_ptr()];
            unsafe {
                ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
            }
        };

        let first = record();
        let shadow_buf = arena.get(slab_buf).expect("shadow").chunks[0].buffer_id;
        execute(&queue, &first);
        spy.take_events();
        // SAFETY: inside `guest_ram`, which outlives every use of `slab_va`.
        let write = || unsafe { ram.add(1025).write_volatile(0x77) };
        if case == Case::WriteThenRecord {
            write();
        }
        let second = (case != Case::SameListAgain).then(&record);
        if case != Case::WriteThenRecord {
            write();
        }
        spy.take_events();
        let on = if case == Case::OtherQueue {
            &other
        } else {
            &queue
        };
        // No fence is reached from here on.
        spy.reported_fence_value.store(0, Ordering::Release);
        execute(on, second.as_ref().unwrap_or(&first));

        let events = spy.take_events();
        let batch = events
            .iter()
            .rposition(|e| matches!(e, ShadowOrderEvent::Submit(_)))
            .expect("the batch is submitted");
        assert!(
            events[..batch].iter().any(|e| matches!(
                e,
                ShadowOrderEvent::Copy(c)
                    if c.dst_buffer == shadow_buf
                        && c.dst_offset <= 1025
                        && c.dst_offset + c.src.size > 1025
            )),
            "{case:?}: no copy of the written byte into the shadow before the batch; got {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ShadowOrderEvent::WaitFence(_))),
            "{case:?}: the call waited for the GPU; got {events:?}"
        );
        let staging: Vec<BufferId> = events[..batch]
            .iter()
            .filter_map(|e| match e {
                ShadowOrderEvent::Copy(c) if c.dst_buffer == shadow_buf => Some(c.src.buffer),
                _ => None,
            })
            .filter(|&source| source != slab_buf)
            .collect();
        assert!(!staging.is_empty(), "{case:?}: staged copies");
        for &buffer in &staging {
            assert!(
                host.buffer_desc(buffer).is_ok(),
                "{case:?}: staging is kept until its copy has run"
            );
        }
        // The next submission with a finished fence frees it.
        spy.reported_fence_value.store(u64::MAX, Ordering::Release);
        // SAFETY: inside `guest_ram`, which outlives the device.
        unsafe { (guest_ram.as_mut_ptr().add(2049)).write_volatile(0x5B) };
        execute(on, second.as_ref().unwrap_or(&first));
        for &buffer in &staging {
            assert!(
                host.buffer_desc(buffer).is_err(),
                "{case:?}: staging is freed once its fence is reached"
            );
        }
        spy.take_events();
        drop(guest_ram);
    }
}

/// What a walk and the pre-submit flush put into a shadow, followed byte by byte: the copies are
/// applied to a plain vector as the flush submits them.
#[test]
fn shadow_arena_cpu_writes_to_shadowed_parts_reach_the_shadow_as_they_were_read() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use std::sync::atomic::AtomicBool;

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct OkPinner;
    impl GuestMemoryPinner for OkPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let slab_size = 4 * 4096u64;
    let mut guest_ram = vec![0x33u8; slab_size as usize];
    let ram = guest_ram.as_mut_ptr();
    let base_va = ram as u64;
    let committed = Arc::new(AtomicBool::new(true));
    let query_committed = Arc::clone(&committed);
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (base_va..base_va + slab_size)
            .contains(&(addr as u64))
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: query_committed.load(Ordering::SeqCst),
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
    });
    let arena = ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&buffer_addrs), reaper)
        .with_device_timeline(timeline)
        .with_guest_memory_hooks(Some(query), Some(Arc::new(OkPinner)));
    let slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab);
    let entry = arena.ensure_shadow(slab).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    // SAFETY (both): inside `guest_ram`, which outlives the arena's use of `base_va`.
    let write = |at: usize, value: u8| unsafe { ram.add(at).write_volatile(value) };
    let guest = |at: usize| unsafe { ram.add(at).read_volatile() };
    let promote = |start: u64, len: u64| {
        arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab,
                start,
                len,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote")
    };
    let shadow = Mutex::new(vec![0u8; slab_size as usize]);
    // Run the flush as the queue does, with the slab holding what guest memory holds now. Returns
    // the copies made as `(shadow offset, length)`.
    let flush = |fail: bool| {
        {
            let mut mapped = host.map_buffer(slab, 0, slab_size).expect("map slab");
            let now: Vec<u8> = (0..slab_size as usize).map(&guest).collect();
            mapped.write(0, &now).expect("slab");
            host.unmap_buffer(mapped);
        }
        spy.take_events();
        let mut copies = Vec::new();
        let result = arena.flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
            host.destroy_command_list(copy_cmd);
            if fail {
                return Err(GpuError::OutOfMemory);
            }
            for event in spy.take_events() {
                let ShadowOrderEvent::Copy(copy) = event else {
                    continue;
                };
                assert_eq!(copy.dst_buffer, shadow_buf);
                let mut mapped = host
                    .map_buffer(copy.src.buffer, copy.src.offset, copy.src.size)
                    .expect("map source");
                let mut bytes = vec![0u8; copy.src.size as usize];
                mapped.read(0, &mut bytes).expect("read source");
                host.unmap_buffer(mapped);
                let at = copy.dst_offset as usize;
                shadow.lock().unwrap()[at..at + bytes.len()].copy_from_slice(&bytes);
                copies.push((copy.dst_offset, copy.src.size));
            }
            Ok(())
        });
        assert_eq!(result.is_err(), fail);
        copies
    };
    let in_shadow = |at: usize| shadow.lock().unwrap()[at];
    let walk = || arena.reconcile_coherent_cpu_writes_force();

    // A promotion is copied once: a walk that finds nothing written adds no copy.
    assert!(promote(0, 2 * 4096));
    assert_eq!(walk(), 0);
    assert_eq!(flush(false), vec![(0, 2 * 4096)]);
    assert_eq!(walk(), 0);
    assert!(!arena.has_pending_pre_submit_copies());

    // Written twice, copied twice, the page only, and the range stays `Shadow`.
    for value in [1, 2] {
        write(1025, value);
        assert_eq!(walk(), 1);
        assert_eq!(flush(false), vec![(0, 4096)]);
        assert_eq!(in_shadow(1025), value);
        assert_eq!(
            entry.classify_range(0, 2 * 4096),
            RangeClassification::AllShadow
        );
    }

    // The shadow gets what the walk read. A write after that, even one undone before the next
    // walk, cannot leave the shadow with something the tracked hash does not describe.
    write(1025, 3);
    assert_eq!(walk(), 1);
    write(1025, 4);
    flush(false);
    assert_eq!(in_shadow(1025), 3);
    write(1025, 3);
    assert_eq!(walk(), 0);
    write(1025, 4);
    assert_eq!(walk(), 1);
    flush(false);
    assert_eq!(in_shadow(1025), 4);

    // A page is copied whole: bytes the GPU wrote beside the CPU's write are lost, as they were
    // when the page went back to `Guest` and was promoted again. Other pages keep theirs.
    shadow.lock().unwrap()[2000] = 0xEE;
    shadow.lock().unwrap()[4096 + 2000] = 0xEE;
    write(1025, 5);
    walk();
    flush(false);
    assert_eq!(
        (in_shadow(2000), in_shadow(4096 + 2000)),
        (guest(2000), 0xEE)
    );

    // A failed flush keeps the copy for the next one, and a newer write replaces it.
    write(1025, 6);
    walk();
    flush(true);
    assert!(arena.has_pending_pre_submit_copies());
    write(1025, 7);
    walk();
    assert_eq!(flush(false), vec![(0, 4096)]);
    assert_eq!(in_shadow(1025), 7);
    assert!(!arena.has_pending_pre_submit_copies());

    // A promotion made after a walk reads newer bytes and takes the walk's copy off the queue.
    write(1025, 8);
    walk();
    assert!(arena.invalidate_cpu_range(slab, 0, 4096));
    write(1025, 9);
    assert!(promote(0, 4096));
    assert_eq!(flush(false), vec![(0, 4096)]);
    assert_eq!(in_shadow(1025), 9);

    // Memory decommitted before the walk is not read; the write is found once it is back.
    write(1025, 10);
    committed.store(false, Ordering::SeqCst);
    assert_eq!(walk(), 0);
    assert!(!arena.has_pending_pre_submit_copies());
    committed.store(true, Ordering::SeqCst);
    assert_eq!(walk(), 1);
    flush(false);
    assert_eq!(in_shadow(1025), 10);

    // Four pages written at once go through two staging buffers (8 KiB each in tests).
    assert!(promote(2 * 4096, 2 * 4096));
    assert_eq!(flush(false), vec![(2 * 4096, 2 * 4096)]);
    for page in 0..4 {
        write(page * 4096 + 1, 20 + page as u8);
    }
    assert_eq!(walk(), 4);
    assert_eq!(flush(false), vec![(0, 2 * 4096), (2 * 4096, 2 * 4096)]);
    for page in 0..4 {
        assert_eq!(in_shadow(page * 4096 + 1), 20 + page as u8);
    }

    // Staged pages go without a wait until too many are in flight (32 KiB in tests).
    let fence = host.create_fence(0).expect("fence");
    let queue_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    let mut waits = Vec::new();
    for round in 0..6u8 {
        for page in 0..4 {
            write(page * 4096 + 2, 40 + round);
        }
        assert_eq!(walk(), 4);
        arena
            .flush_pre_submit_copies(&*host, |copy_cmd, _, must_wait| {
                host.destroy_command_list(copy_cmd);
                waits.push(must_wait);
                let ticket = waits.len() as u64;
                Ok((!must_wait).then(|| (Arc::clone(&queue_reaper), ticket)))
            })
            .expect("flush");
    }
    assert_eq!(waits, [false, false, true, false, false, true]);

    // A part becomes `Shadow` while a list is open, and is written before its copy has run: that
    // copy reads guest memory when it runs, and what the walk read goes after it.
    assert!(arena.invalidate_cpu_range(slab, 3 * 4096, 4096));
    assert!(promote(3 * 4096, 4096));
    write(3 * 4096 + 5, 30);
    assert_eq!(walk(), 1);
    write(3 * 4096 + 5, 31);
    assert_eq!(flush(false), vec![(3 * 4096, 4096), (3 * 4096, 4096)]);
    assert_eq!(in_shadow(3 * 4096 + 5), 30);
    assert_eq!(walk(), 1);
    flush(false);
    assert_eq!(in_shadow(3 * 4096 + 5), 31);

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
    drop(guest_ram);
}

/// A promotion beside a part that is written on and on ends: the written page is copied once and
/// then handed back to `Guest`.
#[test]
fn shadow_arena_a_promotion_beside_a_page_that_keeps_changing_ends() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    /// Changes byte 5 of the slab on every pin that covers it, while there is a budget for it.
    #[derive(Default)]
    struct WritingPinner {
        slab: AtomicUsize,
        writes_left: AtomicUsize,
    }
    impl GuestMemoryPinner for WritingPinner {
        fn pin_readable(&self, addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            let byte = self.slab.load(Ordering::SeqCst) + 5;
            if addr <= byte && self.writes_left.load(Ordering::SeqCst) > 0 {
                self.writes_left.fetch_sub(1, Ordering::SeqCst);
                // SAFETY: inside the slab, which outlives the arena's use of it.
                unsafe {
                    let byte = byte as *mut u8;
                    byte.write_volatile(byte.read_volatile().wrapping_add(1));
                }
            }
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let slab_size = 2 * 4096u64;
    let mut guest_ram = vec![0x33u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (base_va..base_va + slab_size)
            .contains(&(addr as u64))
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
    });
    let pinner = Arc::new(WritingPinner::default());
    pinner.slab.store(base_va as usize, Ordering::SeqCst);
    let arena = ShadowArenaOwner::new(Arc::clone(&host), Arc::clone(&buffer_addrs), reaper)
        .with_device_timeline(timeline)
        .with_guest_memory_hooks(Some(query), Some(pinner.clone()));
    let slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab);
    let entry = arena.ensure_shadow(slab).expect("shadow").entry;
    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    let promote = |start: u64| {
        arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab,
                start,
                100,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote")
    };

    // A copying promotion, then one that only records a GPU write.
    for gpu_write in [false, true] {
        arena.invalidate_cpu_range(slab, 0, slab_size);
        pinner.writes_left.store(0, Ordering::SeqCst);
        assert!(promote(0));
        pinner.writes_left.store(1000, Ordering::SeqCst);
        if gpu_write {
            arena.record_gpu_written_range(slab, 100, 100);
        } else {
            assert!(promote(100));
        }
        let writes = 1000 - pinner.writes_left.load(Ordering::SeqCst);
        assert!(writes < 10, "gpu_write={gpu_write}: {writes} rounds");
        assert_eq!(
            entry.classify_range(100, 200),
            RangeClassification::AllShadow,
            "gpu_write={gpu_write}"
        );
    }

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

#[test]
fn shadow_arena_pre_submit_flush_pins_epoch_across_submit_until_ticket_completes() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

    struct OkPin;
    impl GuestMemoryPin for OkPin {}
    struct OkPinner;
    impl GuestMemoryPinner for OkPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(OkPin))
        }
    }

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let slab_size = 2 * 4096u64;
    let mut guest_ram = vec![0x22u8; slab_size as usize];
    let base_va = guest_ram.as_mut_ptr() as u64;
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        (base_va..base_va + slab_size)
            .contains(&(addr as u64))
            .then_some(GuestVirtualAllocation {
                allocation_base: base_va as usize,
                allocation_size: slab_size as usize,
                region_base: base_va as usize,
                region_size: slab_size as usize,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
    });
    let arena = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    )
    .with_device_timeline(Arc::clone(&timeline))
    .with_guest_memory_hooks(Some(query), Some(Arc::new(OkPinner)));

    let slab = make_slab_buf(&*host, slab_size);
    buffer_addrs.insert_uma_slab(base_va, slab_size, slab);
    let entry = arena.ensure_shadow(slab).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();
    assert!(
        arena
            .promote_range_to_shadow(
                &*host,
                cmd,
                CommandListKind::Compute,
                slab,
                0,
                4096,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote")
    );
    // Flush the promotion copy first so the next flush carries only a staged written-page copy
    // (`must_wait == false`).
    arena
        .flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
            host.destroy_command_list(copy_cmd);
            Ok(())
        })
        .expect("initial flush");

    // Mutate page 0 so the walk queues an unwaited staged written-page copy.
    // SAFETY: offset 16 is within `guest_ram`, which stays live for the test.
    unsafe { guest_ram.as_mut_ptr().add(16).write_volatile(0x77) };
    assert_eq!(arena.reconcile_coherent_cpu_writes_force(), 1);

    let fence = host.create_fence(0).expect("fence");
    let queue_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    timeline.register_queue(&queue_reaper);
    // Hold GPU completion at 0 so ticket 1 remains in flight across the assertions below.
    spy.reported_fence_value.store(0, Ordering::Release);

    arena
        .flush_pre_submit_copies(&*host, |copy_cmd, _, must_wait| {
            assert!(!must_wait, "staged written-page copy must be unwaited");
            // Concurrent eviction right before `submit`: the epoch pin must still be active so
            // `reap_completed` cannot destroy `shadow_buf` before `copy_cmd` is submitted.
            assert!(arena.evict_shadow(slab));
            assert_eq!(
                reaper.reap_completed(&*host),
                0,
                "shadow chunk must not be reaped before copy_cmd is submitted"
            );
            assert!(
                host.buffer_desc(shadow_buf).is_ok(),
                "shadow chunk must stay alive while copy_cmd is unsubmitted"
            );
            host.submit(
                &gantry_host_api::command::SubmitDesc::new(&[copy_cmd]).signalling(fence, 1),
            )?;
            queue_reaper.record_submitted(1);
            host.destroy_command_list(copy_cmd);
            Ok(Some((Arc::clone(&queue_reaper), 1)))
        })
        .expect("flush_pre_submit_copies");

    // After return, the pin has transitioned to `(queue_reaper, 1)`: while ticket 1 is still
    // incomplete, `shadow_buf` must remain protected.
    assert_eq!(
        reaper.reap_completed(&*host),
        0,
        "transitioned epoch must protect shadow chunk until ticket 1 completes"
    );
    assert!(host.buffer_desc(shadow_buf).is_ok());

    // Once ticket 1 completes on the GPU, the retired shadow chunk reaps cleanly.
    spy.reported_fence_value.store(1, Ordering::Release);
    assert_eq!(reaper.reap_completed(&*host), 1);
    assert!(matches!(
        host.buffer_desc(shadow_buf),
        Err(GpuError::InvalidHandle)
    ));

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
    drop(guest_ram);
}

#[test]
fn shadow_arena_pre_submit_flush_waited_and_error_paths_pin_then_release_epoch() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(ShadowOrderSpyHost::new());
    let host: Arc<dyn HostGpu> = spy.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let arena = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    )
    .with_device_timeline(Arc::clone(&timeline));

    let cmd = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmd).unwrap();

    for (idx, should_fail) in [false, true].into_iter().enumerate() {
        let slab_size = 4096u64;
        let slab = make_slab_buf(&*host, slab_size);
        let base_va = 0x5000_0000u64 + (idx as u64) * 0x10_0000;
        buffer_addrs.insert_uma_slab(base_va, slab_size, slab);
        let entry = arena.ensure_shadow(slab).expect("shadow").entry;
        let shadow_buf = entry.chunks[0].buffer_id;
        assert!(
            arena
                .promote_range_to_shadow(
                    &*host,
                    cmd,
                    CommandListKind::Compute,
                    slab,
                    0,
                    slab_size,
                    PromoteMode::ReadModifyWrite,
                )
                .expect("promote")
        );

        let res = arena.flush_pending_pre_submit_copies(&*host, |copy_cmd, _| {
            assert!(arena.evict_shadow(slab));
            assert_eq!(
                reaper.reap_completed(&*host),
                0,
                "should_fail={should_fail}: epoch must stay pinned across submit_and_wait"
            );
            assert!(host.buffer_desc(shadow_buf).is_ok());
            host.destroy_command_list(copy_cmd);
            if should_fail {
                Err(GpuError::OutOfMemory)
            } else {
                Ok(())
            }
        });
        assert_eq!(res.is_err(), should_fail);

        // Once the waited submit (or failed submit) returns, the epoch pin is released so the
        // retired shadow chunk reaps cleanly with no leaked epoch.
        assert_eq!(
            reaper.reap_completed(&*host),
            1,
            "should_fail={should_fail}: epoch must be released on return"
        );
        assert!(matches!(
            host.buffer_desc(shadow_buf),
            Err(GpuError::InvalidHandle)
        ));
    }

    host.end_command_list(cmd).unwrap();
    host.destroy_command_list(cmd);
}

/// The size pushed for a root view may be the rest of its whole entry. The arena promotes and
/// resolves a replayed view by its size, which may cross a chunk, so the replay keeps the
/// recorded one.
#[test]
fn a_replayed_root_view_keeps_the_recorded_size_under_the_shadow_arena() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    for (mode, replayed_size) in [
        (DiagPsbUmaMode::ShadowArena, 8 * 1024),
        (DiagPsbUmaMode::Off, 48 * 1024),
    ] {
        let (test_host, _addrs, _reaper, _arena, _va, rt_control, cl) =
            setup_shadow_harness(32 * 1024);
        rt_control.set_diag_psb_uma_mode(mode);
        let host: Arc<dyn HostGpu> = test_host.clone();
        let slab_buf = make_slab_buf(&*host, 80 * 1024);
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        let (rs, pso) = make_dummy_compute_pipeline(
            &host,
            &cl.state.deferred_host_handle_reaper,
            &[gantry_host_api::pipeline::RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            }],
        );
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.retain_root_signature(&rs);
            rec.compute_pso = Some(pso);
            rec.compute_root.params = vec![RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            }];
            rec.compute_root.set_descriptor(
                0,
                slab_bda,
                8 * 1024,
                false,
                false,
                Some(slab_buf),
                None,
            );
            rec.compute_root.set_descriptor_reach(0, 48 * 1024);
        }
        test_host.root_descriptor_calls.lock().unwrap().clear();
        // SAFETY: the list is live and has a pipeline and its root signature.
        unsafe { cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None) };
        let live = test_host.root_descriptor_calls.lock().unwrap().clone();
        assert_eq!(live.last().expect("a live bind").size, 48 * 1024);
        let rec = cl.state.recording.lock().unwrap();
        let replayed = rec.replay_log.iter().find_map(|op| match op {
            ReplayOpRef::SetRootDescriptor { desc: view, .. } => Some(view.size),
            _ => None,
        });
        assert_eq!(replayed, Some(replayed_size), "{mode:?}");
    }
}

#[test]
fn a_view_synced_while_the_submit_waits_for_the_slots_gets_its_buffer() {
    use crate::cmdlist::shadow_arena::{SubmitHeapReconcileOutcome, reconcile_heaps_for_submit};
    use crate::heap::BufferViewMeta;
    use gantry_host_api::descriptor::BufferView;
    use std::time::{Duration, Instant};

    let host: Arc<dyn HostGpu> = Arc::new(ShadowOrderSpyHost::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
    let sa = Arc::new(ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::new(DeferredBufferReaper::new_detached()),
    ));
    let slab_buf = make_slab_buf(&*host, 32 * 1024);
    let slab_bda = host.buffer_address(slab_buf).unwrap();
    let slab_va = 0x7_6200_0000u64;
    buffer_addrs.insert_uma_slab(slab_va, 32 * 1024, slab_buf);
    sa.ensure_shadow(slab_buf).expect("shadow");
    sa.record_gpu_written_range(slab_buf, 4096, 4096);

    let (_, heap) = make_test_sv_heap(&host, &handle_reaper, 2);
    {
        let mut slots = heap.slots.write().unwrap();
        for (slot, offset) in [(0, 0), (1, 4096)] {
            slots[slot] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(
                slab_bda + offset,
                4096,
            )));
        }
    }
    let from_token = |offset: u64| BufferViewMeta {
        slab_id: None,
        slab_offset: 0,
        size: 4096,
        stride: 0,
        format: None,
        is_uav: false,
        is_rtas: false,
        guest_va: slab_va + offset,
        guest_host_bda: slab_bda + offset,
        currently_shadow: false,
    };
    heap.set_buffer_view_meta(0, Some(from_token(0)));
    let filled = |slot: u32| {
        heap.get_buffer_view_meta(slot)
            .is_some_and(|meta| meta.slab_id == Some(slab_buf))
    };

    std::thread::scope(|scope| {
        // The submit cannot take its snapshot while the slots are held.
        let slots = heap.slots.write().unwrap();
        let submit = scope.spawn(|| {
            reconcile_heaps_for_submit(&*host, &[Arc::clone(&heap)], &sa, |_, _| {
                panic!("no slot needs a gap copy")
            })
        });
        // A pass that fills the buffers before the snapshot has run by now.
        let waited = Instant::now();
        while !filled(0) && waited.elapsed() < Duration::from_millis(300) {
            std::thread::sleep(Duration::from_millis(1));
        }
        heap.set_buffer_view_meta(1, Some(from_token(4096)));
        drop(slots);
        assert_eq!(submit.join().unwrap(), SubmitHeapReconcileOutcome::Ok);
    });
    assert!(filled(0));
    assert!(filled(1), "the view synced late was skipped");
}
