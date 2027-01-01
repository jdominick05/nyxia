use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs, RenderPassDesc,
    RootConstants, RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features, MemoryBudgetUsage};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
    RootSignatureDescEx,
};
use gantry_host_api::query::{QueryHeapDesc, QueryKind};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, GpuAddress, MemoryClass, MemoryHeapDesc, ResourceState, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, HostToken, MappedRange, RootSignatureId, SwapchainId, TextureId,
    TextureViewId,
};

use super::{
    MAX_CLOSED_CALL_LINES, ResourceCounterSnapshot, SessionHostGpu, SessionHostResourceStats,
    refused_by_closed_session,
};

mod concurrency;
mod mocks;
use mocks::{CountingMockHost, TrackingHostEvent, TrackingMockHost};

fn test_buffer_desc() -> BufferDesc {
    BufferDesc {
        size: 64,
        usage: BufferUsage {
            copy_dest: true,
            ..BufferUsage::default()
        },
        memory: MemoryClass::Upload,
        initial_state: ResourceState::Common,
    }
}

#[test]
fn session_host_forwards_metadata_and_methods_then_revokes() {
    let wait_idle_calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(CountingMockHost::new(
        HostToken::new(1),
        Arc::clone(&wait_idle_calls),
        Arc::clone(&dropped),
    ));
    let destroy_calls = Arc::clone(&mock.destroy_calls);
    let session = Arc::new(SessionHostGpu::new(mock));
    let leaked_com_ref: Arc<dyn HostGpu> = Arc::clone(&session) as Arc<dyn HostGpu>;

    // Metadata matches before shutdown.
    assert_eq!(session.adapter_info().name, "Synthetic Test Adapter");
    assert!(session.features().indirect_draws);
    assert!(session.features().queries);
    assert_eq!(session.device_info().memory_budget, 1024 * 1024);
    assert_eq!(session.host_memory_import_alignment(), Some(4096));
    assert_eq!(
        session.memory_budget_usage(),
        Some(MemoryBudgetUsage {
            device_local_usage: 256 * 1024,
            device_local_budget: 1024 * 1024,
        })
    );
    assert!(!session.is_revoked());

    // Forwarded calls succeed before shutdown (including overridden growth methods).
    let buf = session.create_buffer(&test_buffer_desc()).unwrap();
    let fence = session.create_fence(0).unwrap();
    let list = session
        .create_command_list(CommandListKind::Graphics)
        .unwrap();
    session
        .submit(&SubmitDesc {
            command_lists: &[list],
            wait: None,
            signal: None,
        })
        .unwrap();
    assert!(
        session
            .draw_indirect(list, IndirectArgs::draws(0x1000, 1))
            .is_ok()
    );
    assert!(
        session
            .create_query_heap(&QueryHeapDesc {
                kind: QueryKind::Occlusion,
                count: 4,
            })
            .is_ok()
    );
    assert!(session.global_barriers(list, &[]).is_ok());
    assert!(
        session
            .clear_depth_stencil_planes(list, TextureViewId::new(1, 0), Some(1.0), None)
            .is_ok()
    );
    assert!(
        session
            .fill_buffer(
                list,
                &BufferFill {
                    buffer: buf,
                    offset: 0,
                    size: 4,
                    data: 0,
                },
            )
            .is_ok()
    );
    assert_eq!(destroy_calls.load(Ordering::Relaxed), 0);

    // Shutdown revokes and drops inner immediately even while `leaked_com_ref` stays alive.
    assert!(session.shutdown());
    assert!(session.is_revoked());
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);
    assert!(dropped.load(Ordering::Acquire));

    // Second shutdown is an idempotent no-op.
    assert!(!session.shutdown());
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);

    // Metadata remains readable without panicking after shutdown.
    assert_eq!(leaked_com_ref.adapter_info().name, "Synthetic Test Adapter");
    assert!(leaked_com_ref.features().indirect_draws);
    assert_eq!(leaked_com_ref.device_info().memory_budget, 1024 * 1024);
    assert_eq!(leaked_com_ref.host_memory_import_alignment(), None);
    assert_eq!(leaked_com_ref.memory_budget_usage(), None);

    // All `GpuResult` methods return `Err(GpuError::DeviceLost)` once revoked.
    assert!(matches!(
        leaked_com_ref.create_buffer(&test_buffer_desc()),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.create_fence(0),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.wait_idle(),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.draw_indirect(list, IndirectArgs::draws(0x1000, 1)),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.create_query_heap(&QueryHeapDesc {
            kind: QueryKind::Occlusion,
            count: 4,
        }),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.global_barriers(list, &[]),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.clear_depth_stencil_planes(list, TextureViewId::new(1, 0), Some(1.0), None),
        Err(GpuError::DeviceLost)
    ));
    assert!(matches!(
        leaked_com_ref.fill_buffer(
            list,
            &BufferFill {
                buffer: buf,
                offset: 0,
                size: 4,
                data: 0,
            },
        ),
        Err(GpuError::DeviceLost)
    ));

    // Destroy calls become no-ops after revocation.
    leaked_com_ref.destroy_buffer(buf);
    leaked_com_ref.destroy_fence(fence);
    leaked_com_ref.destroy_command_list(list);
    assert_eq!(destroy_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn session_host_memory_budget_usage_forwards_live_and_returns_none_after_revocation() {
    let expected = MemoryBudgetUsage {
        device_local_usage: 512 * 1024 * 1024,
        device_local_budget: 8 * 1024 * 1024 * 1024,
    };
    let mut mock = CountingMockHost::new(
        HostToken::new(1),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    mock.memory_budget_usage = Some(expected);
    let session = SessionHostGpu::new(Arc::new(mock));

    assert_eq!(session.memory_budget_usage(), Some(expected));
    assert_eq!(session.memory_stats().map(|s| s.live_image_count), Some(7));
    assert!(session.shutdown());
    assert_eq!(session.memory_budget_usage(), None);
    assert_eq!(session.memory_stats(), None);

    // When the inner host reports `None` (extension unavailable), forwarding preserves `None`.
    let mut none_mock = CountingMockHost::new(
        HostToken::new(2),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    none_mock.memory_budget_usage = None;
    let none_session = SessionHostGpu::new(Arc::new(none_mock));
    assert_eq!(none_session.memory_budget_usage(), None);
    assert!(none_session.shutdown());
    assert_eq!(none_session.memory_budget_usage(), None);
}

#[test]
fn session_host_shutdown_no_quiesce_skips_wait_idle_and_does_not_deadlock() {
    let wait_idle_calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mut mock = CountingMockHost::new(
        HostToken::new(1),
        Arc::clone(&wait_idle_calls),
        Arc::clone(&dropped),
    );
    mock.wait_fence_entered = Some(entered_tx);
    mock.wait_fence_release = Some(Mutex::new(release_rx));
    let session = Arc::new(SessionHostGpu::new(Arc::new(mock)));

    let worker_session = Arc::clone(&session);
    let worker = std::thread::spawn(move || worker_session.wait_fence(FenceId::new(1, 0), 1, None));
    nyxia_os::test_wait::recv_timeout(
        &entered_rx,
        nyxia_os::test_wait::DEFAULT_TIMEOUT,
        "worker entered wait_fence",
    );

    // Must return immediately without blocking on the in-flight `wait_fence`.
    assert!(session.shutdown_quiesce(false));
    assert!(session.is_revoked());
    assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 0);
    // Inner host stays alive while the worker is still executing inside it.
    assert!(!dropped.load(Ordering::Acquire));

    // New calls from another thread immediately observe `DeviceLost`.
    assert!(matches!(session.create_fence(0), Err(GpuError::DeviceLost)));

    // Releasing the blocked call drops the final inner `Arc`.
    release_tx.send(()).unwrap();
    assert!(worker.join().unwrap().is_ok());
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn session_host_map_unmap_survives_concurrent_shutdown_and_rejects_foreign_token() {
    let wait_idle_calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(CountingMockHost::new(
        HostToken::new(1),
        Arc::clone(&wait_idle_calls),
        Arc::clone(&dropped),
    ));
    let unmap_calls = Arc::clone(&mock.unmap_calls);
    let session = Arc::new(SessionHostGpu::new(mock));

    let buf = session.create_buffer(&test_buffer_desc()).unwrap();
    let mut range = session.map_buffer(buf, 0, 16).unwrap();
    assert_eq!(session.active_mapping_count(), 1);

    // Concurrent shutdown while `range` is live must NOT drop `inner`.
    assert!(session.shutdown_quiesce(false));
    assert!(session.is_revoked());
    assert!(!dropped.load(Ordering::Acquire));

    // Live mapping remains sound to read/write after shutdown.
    let payload = [0x11u8, 0x22, 0x33, 0x44];
    range.write(0, &payload).unwrap();
    let mut readback = [0u8; 4];
    range.read(0, &mut readback).unwrap();
    assert_eq!(readback, payload);

    // Foreign token is ignored and leaves the active mapping intact.
    let foreign = unsafe {
        MappedRange::new(
            range.buffer(),
            range.offset(),
            range.len(),
            range.address(),
            HostToken::new(0xDEAD_BEEF),
        )
    };
    session.unmap_buffer(foreign);
    assert_eq!(session.active_mapping_count(), 1);
    assert_eq!(unmap_calls.load(Ordering::Relaxed), 0);
    assert!(!dropped.load(Ordering::Acquire));

    // Real range unmaps cleanly and drops the final inner `Arc`.
    session.unmap_buffer(range);
    assert_eq!(session.active_mapping_count(), 0);
    assert_eq!(unmap_calls.load(Ordering::Relaxed), 1);
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn session_host_rejects_duplicate_active_mapping_and_preserves_first() {
    let wait_idle_calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(CountingMockHost::new(
        HostToken::new(1),
        Arc::clone(&wait_idle_calls),
        Arc::clone(&dropped),
    ));
    let unmap_calls = Arc::clone(&mock.unmap_calls);
    let session = Arc::new(SessionHostGpu::new(mock));

    let buf = session.create_buffer(&test_buffer_desc()).unwrap();
    let first = session.map_buffer(buf, 0, 16).unwrap();
    assert_eq!(session.active_mapping_count(), 1);

    // Second mapping with the exact same `(buffer, offset, len, address)` fails,
    // unmaps the duplicate inner range, and keeps the first mapping active.
    let err = session.map_buffer(buf, 0, 16).unwrap_err();
    assert!(matches!(
        err,
        GpuError::InvalidArgument("duplicate active buffer mapping")
    ));
    assert_eq!(unmap_calls.load(Ordering::Relaxed), 1);
    assert_eq!(session.active_mapping_count(), 1);

    // Shutdown does not drop `inner` while `first` remains live.
    assert!(session.shutdown_quiesce(false));
    assert!(!dropped.load(Ordering::Acquire));

    // Unmapping `first` clears the table, calls inner `unmap_buffer`, and drops `inner`.
    session.unmap_buffer(first);
    assert_eq!(session.active_mapping_count(), 0);
    assert_eq!(unmap_calls.load(Ordering::Relaxed), 2);
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn session_host_resource_stats_tracks_all_kinds_peaks_bytes_and_shutdown() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::{
        DepthBias, DepthState, MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology,
        RasterState, ShaderCode, ShaderDesc, ShaderStage,
    };
    use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

    let mock = Arc::new(TrackingMockHost::new());
    let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);

    assert_eq!(
        session.resource_stats(),
        SessionHostResourceStats::default()
    );

    // Buffers: committed (1024), imported (512), reserved (2048), placed (4096 -> 0 dedicated bytes).
    let buf_desc = |size| BufferDesc {
        size,
        usage: BufferUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let b1 = session.create_buffer(&buf_desc(1024)).unwrap();
    let b2 = unsafe { session.import_host_buffer(&buf_desc(512), 0x1000) }.unwrap();
    let b3 = session.create_reserved_buffer(&buf_desc(2048)).unwrap();
    let heap = session
        .create_heap(&MemoryHeapDesc {
            size: 65536,
            memory: MemoryClass::Device,
            alignment: 65536,
        })
        .unwrap();
    let b4 = session
        .create_placed_buffer(heap, 0, &buf_desc(4096))
        .unwrap();

    let stats = session.resource_stats();
    assert_eq!(
        stats.buffers,
        ResourceCounterSnapshot {
            live: 4,
            peak: 4,
            created: 4,
            destroyed: 0,
        }
    );
    assert_eq!(stats.live_buffer_bytes, 1024 + 512 + 2048);
    assert_eq!(stats.peak_buffer_bytes, 1024 + 512 + 2048);
    assert_eq!(stats.imported_host_buffers_live_count, 1);
    assert_eq!(stats.imported_host_buffers_live_bytes, 512);
    assert_eq!(stats.allocated_buffers_live_count, 2);
    assert_eq!(stats.allocated_buffers_live_bytes, 1024 + 2048);
    assert_eq!(
        stats.heaps,
        ResourceCounterSnapshot {
            live: 1,
            peak: 1,
            created: 1,
            destroyed: 0,
        }
    );
    assert_eq!(stats.live_heap_bytes, 65536);
    assert_eq!(stats.peak_heap_bytes, 65536);

    // Textures: committed 2D mip-chain (4x4, 3 mips, RGBA8, 2 layers, 4 samples),
    // reserved BC7 (6x5, 2 mips), placed (0 dedicated bytes).
    let tex_committed = TextureDesc {
        dimension: TextureDimension::D2,
        format: Format::R8G8B8A8Unorm,
        width: 4,
        height: 4,
        depth: 1,
        mip_levels: 3,
        array_layers: 2,
        sample_count: 4,
        usage: TextureUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let tex_committed_expected = (16 + 4 + 1) * 4 * 2 * 4;
    let tex_bc7 = TextureDesc {
        dimension: TextureDimension::D2,
        format: Format::Bc7Unorm,
        width: 6,
        height: 5,
        depth: 1,
        mip_levels: 2,
        array_layers: 1,
        sample_count: 1,
        usage: TextureUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let tex_bc7_expected = (2 * 2 + 1) * 16;
    let t1 = session.create_texture(&tex_committed).unwrap();
    let t2 = session.create_reserved_texture(&tex_bc7).unwrap();
    let t3 = session
        .create_placed_texture(heap, 0, &tex_committed)
        .unwrap();
    let stats = session.resource_stats();
    assert_eq!(
        stats.textures,
        ResourceCounterSnapshot {
            live: 3,
            peak: 3,
            created: 3,
            destroyed: 0,
        }
    );
    assert_eq!(
        stats.live_texture_estimated_bytes,
        tex_committed_expected + tex_bc7_expected
    );
    assert_eq!(
        stats.peak_texture_estimated_bytes,
        tex_committed_expected + tex_bc7_expected
    );

    // Other handle kinds (including *_ex and mesh pipeline variants).
    let view = session
        .create_texture_view(&TextureViewDesc::level_zero(t1, Format::R8G8B8A8Unorm))
        .unwrap();
    let cl1 = session
        .create_command_list(CommandListKind::Graphics)
        .unwrap();
    let cl2 = session.create_command_list(CommandListKind::Copy).unwrap();
    let dh = session
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::ShaderResourceView,
            count: 8,
            shader_visible: true,
        })
        .unwrap();
    let fence = session.create_fence(0).unwrap();
    let rs1 = session
        .create_root_signature(&RootSignatureDesc {
            parameters: &[],
            static_samplers: &[],
        })
        .unwrap();
    let rs2 = session
        .create_root_signature_ex(&RootSignatureDescEx {
            parameters: &[],
            static_samplers: &[],
        })
        .unwrap();
    let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
    let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
    let ms = ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&[]), "main");
    let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
    let gfx_desc = GraphicsPipelineDesc {
        root_signature: rs1,
        vertex: vs,
        fragment: ps,
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let gp1 = session.create_graphics_pipeline(&gfx_desc).unwrap();
    let gp2 = session
        .create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(gfx_desc))
        .unwrap();
    let mesh_desc = MeshPipelineDesc {
        root_signature: rs1,
        task: None,
        mesh: ms,
        fragment: ps,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let gp3 = session.create_mesh_pipeline(&mesh_desc).unwrap();
    let gp4 = session
        .create_mesh_pipeline_ex(&MeshPipelineDescEx {
            base: mesh_desc,
            subgroup_size: None,
            fragment_subgroup_size: None,
            depth_bias: DepthBias::NONE,
            render_target_slots: None,
        })
        .unwrap();
    let cp = session
        .create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs1,
            shader: cs,
            subgroup_size: None,
        })
        .unwrap();

    // Failed creates must NOT change counts, bytes, or peaks.
    mock.fail_creates.store(true, Ordering::Relaxed);
    assert!(session.create_buffer(&buf_desc(9999)).is_err());
    assert!(session.create_texture(&tex_committed).is_err());
    assert!(
        session
            .create_texture_view(&TextureViewDesc::level_zero(t1, Format::R8G8B8A8Unorm))
            .is_err()
    );
    assert!(
        session
            .create_command_list(CommandListKind::Graphics)
            .is_err()
    );
    assert!(
        session
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: false,
            })
            .is_err()
    );
    assert!(session.create_fence(0).is_err());
    assert!(
        session
            .create_heap(&MemoryHeapDesc {
                size: 4096,
                memory: MemoryClass::Device,
                alignment: 4096,
            })
            .is_err()
    );
    assert!(
        session
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .is_err()
    );
    assert!(
        session
            .create_compute_pipeline(&ComputePipelineDesc {
                root_signature: rs1,
                shader: cs,
                subgroup_size: None,
            })
            .is_err()
    );
    mock.fail_creates.store(false, Ordering::Relaxed);

    let stats = session.resource_stats();
    assert_eq!(stats.buffers.created, 4);
    assert_eq!(stats.buffers.peak, 4);
    assert_eq!(stats.peak_buffer_bytes, 1024 + 512 + 2048);
    assert_eq!(stats.textures.created, 3);
    assert_eq!(stats.texture_views.live, 1);
    assert_eq!(stats.command_lists.live, 2);
    assert_eq!(stats.descriptor_heaps.live, 1);
    assert_eq!(stats.descriptor_heaps_live_count, 1);
    assert_eq!(stats.descriptor_heaps_live_bytes, 8 * 32);
    assert_eq!(stats.fences.live, 1);
    assert_eq!(stats.root_signatures.live, 2);
    assert_eq!(stats.graphics_pipelines.live, 4);
    assert_eq!(stats.compute_pipelines.live, 1);

    // Destroying once decrements; double-destroy and unknown handles are ignored.
    session.destroy_buffer(b1);
    session.destroy_buffer(b1);
    session.destroy_buffer(BufferId::new(9999, 0));
    session.destroy_buffer(b4);
    session.destroy_texture(t2);
    session.destroy_texture(t2);
    session.destroy_texture(t3);
    session.destroy_texture_view(view);
    session.destroy_texture_view(view);
    session.destroy_command_list(cl1);
    session.destroy_command_list(cl1);
    session.destroy_graphics_pipeline(gp1);
    session.destroy_graphics_pipeline(gp1);
    session.destroy_graphics_pipeline(gp2);
    session.destroy_graphics_pipeline(gp3);
    session.destroy_graphics_pipeline(gp4);
    session.destroy_compute_pipeline(cp);
    session.destroy_compute_pipeline(cp);
    session.destroy_heap(heap);
    session.destroy_heap(heap);
    session.destroy_descriptor_heap(dh);
    session.destroy_descriptor_heap(dh);
    session.destroy_fence(fence);
    session.destroy_fence(fence);
    session.destroy_root_signature(rs1);
    session.destroy_root_signature(rs2);
    session.destroy_root_signature(RootSignatureId::new(9999, 0));

    let pre_shutdown = session.resource_stats();
    assert_eq!(
        pre_shutdown.buffers,
        ResourceCounterSnapshot {
            live: 2,
            peak: 4,
            created: 4,
            destroyed: 2,
        }
    );
    assert_eq!(pre_shutdown.live_buffer_bytes, 512 + 2048);
    assert_eq!(pre_shutdown.peak_buffer_bytes, 1024 + 512 + 2048);
    assert_eq!(
        pre_shutdown.textures,
        ResourceCounterSnapshot {
            live: 1,
            peak: 3,
            created: 3,
            destroyed: 2,
        }
    );
    assert_eq!(
        pre_shutdown.live_texture_estimated_bytes,
        tex_committed_expected
    );
    assert_eq!(
        pre_shutdown.peak_texture_estimated_bytes,
        tex_committed_expected + tex_bc7_expected
    );
    assert_eq!(pre_shutdown.texture_views.live, 0);
    assert_eq!(pre_shutdown.texture_views.peak, 1);
    assert_eq!(pre_shutdown.command_lists.live, 1);
    assert_eq!(pre_shutdown.command_lists.peak, 2);
    assert_eq!(pre_shutdown.graphics_pipelines.live, 0);
    assert_eq!(pre_shutdown.graphics_pipelines.peak, 4);
    assert_eq!(pre_shutdown.compute_pipelines.live, 0);
    assert_eq!(pre_shutdown.compute_pipelines.peak, 1);
    assert_eq!(pre_shutdown.heaps.live, 0);
    assert_eq!(pre_shutdown.heaps.peak, 1);
    assert_eq!(pre_shutdown.live_heap_bytes, 0);
    assert_eq!(pre_shutdown.peak_heap_bytes, 65536);
    assert_eq!(pre_shutdown.descriptor_heaps.live, 0);
    assert_eq!(pre_shutdown.fences.live, 0);
    assert_eq!(pre_shutdown.root_signatures.live, 0);
    assert_eq!(pre_shutdown.root_signatures.peak, 2);

    // Duplicate live handle returned by host replaces byte total without drifting `created`.
    mock.reuse_id.store(b2.index(), Ordering::Relaxed);
    let b2_dup = session.create_buffer(&buf_desc(100)).unwrap();
    assert_eq!(b2_dup, b2);
    let dup_stats = session.resource_stats();
    assert_eq!(dup_stats.buffers.live, 2);
    assert_eq!(dup_stats.buffers.created, 4);
    assert_eq!(dup_stats.live_buffer_bytes, 100 + 2048);
    mock.reuse_id.store(0, Ordering::Relaxed);

    // Post-shutdown: stats remain readable and destroy calls are no-ops.
    assert!(session.shutdown());
    session.destroy_buffer(b2);
    session.destroy_buffer(b3);
    session.destroy_command_list(cl2);
    assert_eq!(session.resource_stats(), dup_stats);
}

#[test]
fn shutdown_and_release_resources_quiesce_releases_in_order_and_preserves_stats() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::{
        DepthState, MeshPipelineDesc, PrimitiveTopology, RasterState, ShaderCode, ShaderDesc,
        ShaderStage,
    };
    use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

    let dropped = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(TrackingMockHost::with_dropped(Arc::clone(&dropped)));
    // Retain an external `Arc` simulating `PipelineCacheSaver` keeping `VkHost` alive
    // past `SessionHostGpu` revocation.
    let external_holder = Arc::clone(&mock);
    let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);

    let buf_desc = BufferDesc {
        size: 1024,
        usage: BufferUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let tex_desc = TextureDesc {
        dimension: TextureDimension::D2,
        format: Format::R8G8B8A8Unorm,
        width: 8,
        height: 8,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        usage: TextureUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };

    let heap = session
        .create_heap(&MemoryHeapDesc {
            size: 65536,
            memory: MemoryClass::Device,
            alignment: 65536,
        })
        .unwrap();
    let _buf_committed = session.create_buffer(&buf_desc).unwrap();
    let _buf_placed = session.create_placed_buffer(heap, 0, &buf_desc).unwrap();
    let _cl = session
        .create_command_list(CommandListKind::Graphics)
        .unwrap();
    let _dh = session
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::ShaderResourceView,
            count: 4,
            shader_visible: true,
        })
        .unwrap();
    let _fence = session.create_fence(0).unwrap();
    let rs = session
        .create_root_signature(&RootSignatureDesc {
            parameters: &[],
            static_samplers: &[],
        })
        .unwrap();

    let tex_live_committed = session.create_texture(&tex_desc).unwrap();
    let tex_live_placed = session.create_placed_texture(heap, 0, &tex_desc).unwrap();
    let tex_destroyed = session.create_reserved_texture(&tex_desc).unwrap();
    let view_live_a = session
        .create_texture_view(&TextureViewDesc::level_zero(
            tex_live_committed,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let view_live_b = session
        .create_texture_view(&TextureViewDesc::level_zero(
            tex_live_placed,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let view_destroyed = session
        .create_texture_view(&TextureViewDesc::level_zero(
            tex_destroyed,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();

    let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
    let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
    let ms = ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&[]), "main");
    let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
    let gfx_desc = GraphicsPipelineDesc {
        root_signature: rs,
        vertex: vs,
        fragment: ps,
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let gp_live_a = session.create_graphics_pipeline(&gfx_desc).unwrap();
    let gp_live_b = session
        .create_mesh_pipeline(&MeshPipelineDesc {
            root_signature: rs,
            task: None,
            mesh: ms,
            fragment: ps,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let gp_destroyed = session
        .create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(gfx_desc))
        .unwrap();
    let cp_live = session
        .create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs,
            shader: cs,
            subgroup_size: None,
        })
        .unwrap();
    let cp_destroyed = session
        .create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs,
            shader: cs,
            subgroup_size: None,
        })
        .unwrap();

    // Pre-destroy one handle of each release kind to ensure already-destroyed handles are not
    // re-destroyed during teardown.
    session.destroy_graphics_pipeline(gp_destroyed);
    session.destroy_compute_pipeline(cp_destroyed);
    session.destroy_texture_view(view_destroyed);
    session.destroy_texture(tex_destroyed);

    let pre_stats = session.resource_stats();
    assert_eq!(pre_stats.graphics_pipelines.live, 2);
    assert_eq!(pre_stats.compute_pipelines.live, 1);
    assert_eq!(pre_stats.texture_views.live, 2);
    assert_eq!(pre_stats.textures.live, 2);
    assert_eq!(pre_stats.buffers.live, 2);
    assert_eq!(pre_stats.heaps.live, 1);
    assert!(pre_stats.live_texture_estimated_bytes > 0);
    mock.clear_events();

    assert!(session.shutdown_and_release_resources(true));
    assert!(session.is_revoked());
    // External holder still keeps inner host alive, yet live pipelines/views/textures are
    // already destroyed on inner.
    assert!(!dropped.load(Ordering::Acquire));

    let events = mock.snapshot_events();
    assert_eq!(events.first(), Some(&TrackingHostEvent::WaitIdle));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, TrackingHostEvent::WaitIdle))
            .count(),
        1
    );

    let mut destroyed_gfx = HashSet::new();
    let mut destroyed_comp = HashSet::new();
    let mut destroyed_views = HashSet::new();
    let mut destroyed_tex = HashSet::new();
    let mut max_gfx_idx = 0usize;
    let mut min_comp_idx = usize::MAX;
    let mut max_comp_idx = 0usize;
    let mut min_view_idx = usize::MAX;
    let mut max_view_idx = 0usize;
    let mut min_tex_idx = usize::MAX;

    for (idx, event) in events.iter().enumerate() {
        match *event {
            TrackingHostEvent::WaitIdle => assert_eq!(idx, 0),
            TrackingHostEvent::DestroyGraphicsPipeline(id) => {
                assert!(destroyed_gfx.insert(id), "duplicate destroy for {id:?}");
                max_gfx_idx = max_gfx_idx.max(idx);
            }
            TrackingHostEvent::DestroyComputePipeline(id) => {
                assert!(destroyed_comp.insert(id), "duplicate destroy for {id:?}");
                min_comp_idx = min_comp_idx.min(idx);
                max_comp_idx = max_comp_idx.max(idx);
            }
            TrackingHostEvent::DestroyTextureView(id) => {
                assert!(destroyed_views.insert(id), "duplicate destroy for {id:?}");
                min_view_idx = min_view_idx.min(idx);
                max_view_idx = max_view_idx.max(idx);
            }
            TrackingHostEvent::DestroyTexture(id) => {
                assert!(destroyed_tex.insert(id), "duplicate destroy for {id:?}");
                min_tex_idx = min_tex_idx.min(idx);
            }
            other => panic!("unexpected destroy event during resource release: {other:?}"),
        }
    }

    assert_eq!(destroyed_gfx, HashSet::from([gp_live_a, gp_live_b]));
    assert_eq!(destroyed_comp, HashSet::from([cp_live]));
    assert_eq!(destroyed_views, HashSet::from([view_live_a, view_live_b]));
    assert_eq!(
        destroyed_tex,
        HashSet::from([tex_live_committed, tex_live_placed])
    );
    // Strict dependency ordering: graphics -> compute -> texture views -> textures.
    assert!(max_gfx_idx < min_comp_idx);
    assert!(max_comp_idx < min_view_idx);
    assert!(max_view_idx < min_tex_idx);

    // Pre-teardown resource stats remain completely unchanged.
    assert_eq!(session.resource_stats(), pre_stats);

    // Repeated calls are idempotent no-ops.
    assert!(!session.shutdown_and_release_resources(true));
    assert!(!session.shutdown_and_release_resources(false));
    assert!(!session.shutdown());
    assert!(!session.shutdown_quiesce(true));
    assert_eq!(mock.snapshot_events(), events);
    assert_eq!(session.resource_stats(), pre_stats);

    drop(mock);
    drop(external_holder);
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn shutdown_and_release_resources_no_quiesce_skips_wait_idle_and_still_releases() {
    use gantry_host_api::pipeline::{
        DepthState, PrimitiveTopology, RasterState, ShaderCode, ShaderDesc, ShaderStage,
    };
    use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

    let mock = Arc::new(TrackingMockHost::new());
    let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);

    let heap = session
        .create_heap(&MemoryHeapDesc {
            size: 4096,
            memory: MemoryClass::Device,
            alignment: 4096,
        })
        .unwrap();
    let _buf = session.create_buffer(&test_buffer_desc()).unwrap();
    let tex = session
        .create_texture(&TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::R8G8B8A8Unorm,
            width: 4,
            height: 4,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        })
        .unwrap();
    let view = session
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .unwrap();
    let rs = session
        .create_root_signature(&RootSignatureDesc {
            parameters: &[],
            static_samplers: &[],
        })
        .unwrap();
    let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
    let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
    let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
    let gp = session
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: rs,
            vertex: vs,
            fragment: ps,
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let cp = session
        .create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs,
            shader: cs,
            subgroup_size: None,
        })
        .unwrap();
    let _ = heap;

    let pre_stats = session.resource_stats();
    mock.clear_events();

    assert!(session.shutdown_and_release_resources(false));
    assert!(session.is_revoked());
    assert_eq!(
        mock.snapshot_events(),
        vec![
            TrackingHostEvent::DestroyGraphicsPipeline(gp),
            TrackingHostEvent::DestroyComputePipeline(cp),
            TrackingHostEvent::DestroyTextureView(view),
            TrackingHostEvent::DestroyTexture(tex),
        ]
    );
    assert_eq!(session.resource_stats(), pre_stats);

    assert!(!session.shutdown_and_release_resources(false));
    assert_eq!(mock.snapshot_events().len(), 4);
}

#[test]
fn in_flight_compiles_tracks_all_five_pipeline_sites_errors_and_concurrency() {
    use gantry_host_api::pipeline::{
        DepthState, MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology, RasterState,
        ShaderCode, ShaderDesc, ShaderStage,
    };

    struct GatedPipelineHost {
        inner: TrackingMockHost,
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        fail: AtomicBool,
        panic_on_create: AtomicBool,
    }

    impl GatedPipelineHost {
        fn gate(&self) -> GpuResult<()> {
            let _ = self.entered.send(());
            let _ = self
                .release
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .recv_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
            if self.panic_on_create.load(Ordering::Acquire) {
                panic!("simulated pipeline creation panic");
            }
            if self.fail.load(Ordering::Acquire) {
                return Err(GpuError::InvalidArgument("synthetic compile error"));
            }
            Ok(())
        }
    }

    impl HostGpu for GatedPipelineHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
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
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.gate()?;
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.gate()?;
            self.inner.create_graphics_pipeline_ex(desc)
        }
        fn create_mesh_pipeline(
            &self,
            desc: &MeshPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.gate()?;
            self.inner.create_mesh_pipeline(desc)
        }
        fn create_mesh_pipeline_ex(
            &self,
            desc: &MeshPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.gate()?;
            self.inner.create_mesh_pipeline_ex(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.gate()?;
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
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
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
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
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let gated = Arc::new(GatedPipelineHost {
        inner: TrackingMockHost::new(),
        entered: entered_tx,
        release: Mutex::new(release_rx),
        fail: AtomicBool::new(false),
        panic_on_create: AtomicBool::new(false),
    });
    let session = Arc::new(SessionHostGpu::new(Arc::clone(&gated) as Arc<dyn HostGpu>));
    let other_session = SessionHostGpu::new(Arc::new(TrackingMockHost::new()));
    assert_eq!(session.in_flight_compiles(), 0);
    assert_eq!(other_session.in_flight_compiles(), 0);

    let rs = session
        .create_root_signature(&RootSignatureDesc {
            parameters: &[],
            static_samplers: &[],
        })
        .unwrap();

    // Spawn all 5 pipeline creation sites concurrently and verify the counter reaches 5,
    // stays isolated to `session` (`other_session` stays 0), and returns to 0 after release.
    let barrier = Arc::new(std::sync::Barrier::new(5));
    let mut handles = Vec::new();
    for site in 0..5 {
        let s = Arc::clone(&session);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
            let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
            let ms = ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&[]), "main");
            let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
            let gfx = GraphicsPipelineDesc {
                root_signature: rs,
                vertex: vs,
                fragment: ps,
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            };
            let mesh = MeshPipelineDesc {
                root_signature: rs,
                task: None,
                mesh: ms,
                fragment: ps,
                render_targets: &[],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            };
            b.wait();
            match site {
                0 => s.create_graphics_pipeline(&gfx).map(|_| ()),
                1 => s
                    .create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(gfx))
                    .map(|_| ()),
                2 => s.create_mesh_pipeline(&mesh).map(|_| ()),
                3 => s
                    .create_mesh_pipeline_ex(&MeshPipelineDescEx::new(mesh))
                    .map(|_| ()),
                _ => s
                    .create_compute_pipeline(&ComputePipelineDesc {
                        root_signature: rs,
                        shader: cs,
                        subgroup_size: None,
                    })
                    .map(|_| ()),
            }
        }));
    }

    for _ in 0..5 {
        nyxia_os::test_wait::recv_timeout(
            &entered_rx,
            nyxia_os::test_wait::DEFAULT_TIMEOUT,
            "pipeline site entered host create",
        );
    }
    assert_eq!(session.in_flight_compiles(), 5);
    assert_eq!(
        session.in_flight_compiles_counter().load(Ordering::Acquire),
        5
    );
    assert_eq!(other_session.in_flight_compiles(), 0);

    for _ in 0..5 {
        release_tx.send(()).unwrap();
    }
    for h in handles {
        assert!(h.join().unwrap().is_ok());
    }
    assert_eq!(session.in_flight_compiles(), 0);
    assert_eq!(
        session.pipeline_creations_counter().load(Ordering::Acquire),
        5
    );

    // Error path returns counter to 0 without incrementing pipeline_creations.
    gated.fail.store(true, Ordering::Release);
    release_tx.send(()).unwrap();
    let err_res = session.create_compute_pipeline(&ComputePipelineDesc {
        root_signature: rs,
        shader: ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main"),
        subgroup_size: None,
    });
    assert!(err_res.is_err());
    nyxia_os::test_wait::recv_timeout(
        &entered_rx,
        nyxia_os::test_wait::DEFAULT_TIMEOUT,
        "error-path create entered host",
    );
    assert_eq!(session.in_flight_compiles(), 0);
    assert_eq!(
        session.pipeline_creations_counter().load(Ordering::Acquire),
        5
    );

    // Panic path unwinds the RAII guard cleanly back to 0.
    gated.fail.store(false, Ordering::Release);
    gated.panic_on_create.store(true, Ordering::Release);
    release_tx.send(()).unwrap();
    let s_panic = Arc::clone(&session);
    let panic_res = std::thread::spawn(move || {
        let _ = s_panic.create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs,
            shader: ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main"),
            subgroup_size: None,
        });
    })
    .join();
    assert!(panic_res.is_err());
    nyxia_os::test_wait::recv_timeout(
        &entered_rx,
        nyxia_os::test_wait::DEFAULT_TIMEOUT,
        "panic-path create entered host",
    );
    assert_eq!(session.in_flight_compiles(), 0);
}

#[test]
fn session_host_forwards_signal_fence_and_fails_closed_after_revocation() {
    let wait_idle_calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(CountingMockHost::new(
        HostToken::new(7),
        Arc::clone(&wait_idle_calls),
        Arc::clone(&dropped),
    ));
    let recorded = Arc::clone(&mock.signal_fence_calls);
    let session = Arc::new(SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>));

    let fence = session.create_fence(0).expect("create fence");
    assert_eq!(session.signal_fence(fence, 42), Ok(()));
    assert_eq!(session.signal_fence(fence, 77), Ok(()));
    assert_eq!(*recorded.lock().unwrap(), vec![(fence, 42), (fence, 77)]);

    assert!(session.shutdown());
    assert!(session.is_revoked());
    assert_eq!(
        session.signal_fence(fence, 99),
        Err(GpuError::DeviceLost),
        "revoked session must fail closed with DeviceLost"
    );
    assert_eq!(
        *recorded.lock().unwrap(),
        vec![(fence, 42), (fence, 77)],
        "revoked session must never forward signal_fence to inner host"
    );
}

#[test]
fn session_host_forwards_rect_list_feature_before_and_after_shutdown() {
    struct RectListFeatureHost {
        inner: gantry_host_api::mock::MockHost,
        features: Features,
    }

    impl HostGpu for RectListFeatureHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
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
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, root_signature: RootSignatureId) {
            self.inner.destroy_root_signature(root_signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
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
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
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
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let inner = gantry_host_api::mock::MockHost::new();
    let mut features = *inner.features();
    assert!(!features.rect_list);
    features.rect_list = true;
    let host = Arc::new(RectListFeatureHost { inner, features });
    let session = SessionHostGpu::new(host);
    assert!(session.features().rect_list);
    assert!(session.shutdown());
    assert!(session.features().rect_list);
}

#[test]
fn session_host_buffer_and_descriptor_heap_residency_split() {
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, MemoryClass, MemoryHeapDesc, ResourceState,
    };

    let mock = Arc::new(TrackingMockHost::new());
    let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);
    let buf_desc = |size| BufferDesc {
        size,
        usage: BufferUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };

    let alloc_buf = session.create_buffer(&buf_desc(1024)).unwrap();
    let res_buf = session.create_reserved_buffer(&buf_desc(2048)).unwrap();
    let imp_buf = unsafe { session.import_host_buffer(&buf_desc(4096), 0x2000) }.unwrap();
    let heap = session
        .create_heap(&MemoryHeapDesc {
            size: 65536,
            memory: MemoryClass::Device,
            alignment: 65536,
        })
        .unwrap();
    let placed_buf = session
        .create_placed_buffer(heap, 0, &buf_desc(8192))
        .unwrap();
    let srv_heap = session
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::ShaderResourceView,
            count: 16,
            shader_visible: true,
        })
        .unwrap();
    let samp_heap = session
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::Sampler,
            count: 8,
            shader_visible: true,
        })
        .unwrap();

    let s = session.resource_stats();
    assert_eq!(s.imported_host_buffers_live_count, 1);
    assert_eq!(s.imported_host_buffers_live_bytes, 4096);
    assert_eq!(s.allocated_buffers_live_count, 2);
    assert_eq!(s.allocated_buffers_live_bytes, 1024 + 2048);
    assert_eq!(s.descriptor_heaps_live_count, 2);
    assert_eq!(s.descriptor_heaps_live_bytes, 16 * 32 + 8 * 16);

    session.destroy_buffer(alloc_buf);
    session.destroy_buffer(imp_buf);
    session.destroy_buffer(placed_buf);
    session.destroy_descriptor_heap(samp_heap);

    let s2 = session.resource_stats();
    assert_eq!(s2.imported_host_buffers_live_count, 0);
    assert_eq!(s2.imported_host_buffers_live_bytes, 0);
    assert_eq!(s2.allocated_buffers_live_count, 1);
    assert_eq!(s2.allocated_buffers_live_bytes, 2048);
    assert_eq!(s2.descriptor_heaps_live_count, 1);
    assert_eq!(s2.descriptor_heaps_live_bytes, 16 * 32);

    session.destroy_buffer(res_buf);
    session.destroy_descriptor_heap(srv_heap);
    session.destroy_heap(heap);
    let s3 = session.resource_stats();
    assert_eq!(s3.allocated_buffers_live_count, 0);
    assert_eq!(s3.allocated_buffers_live_bytes, 0);
    assert_eq!(s3.descriptor_heaps_live_count, 0);
    assert_eq!(s3.descriptor_heaps_live_bytes, 0);
}

#[test]
fn live_image_views_balance_across_view_and_texture_destroy() {
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

    let session = SessionHostGpu::new(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    let desc = TextureDesc {
        dimension: TextureDimension::D2,
        format: Format::R8G8B8A8Unorm,
        width: 8,
        height: 8,
        depth: 1,
        array_layers: 1,
        mip_levels: 1,
        sample_count: 1,
        usage: TextureUsage {
            sampled: true,
            ..TextureUsage::default()
        },
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let first = session.create_texture(&desc).unwrap();
    let second = session.create_texture(&desc).unwrap();
    let view = |texture| {
        session
            .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
            .unwrap()
    };
    let (a, _b, c) = (view(first), view(first), view(second));
    assert_eq!(session.resource_stats().live_image_views, 3);
    session.destroy_texture_view(a);
    assert_eq!(session.resource_stats().live_image_views, 2);
    // Releases the remaining view of `first` with it; the older counter still lists it.
    session.destroy_texture(first);
    assert_eq!(session.resource_stats().live_image_views, 1);
    assert_eq!(session.resource_stats().texture_views.live, 2);
    session.destroy_texture_view(c);
    session.destroy_texture(second);
    assert_eq!(session.resource_stats().live_image_views, 0);
}

#[test]
fn closed_session_refusals_are_named_and_bounded() {
    use gantry_host_api::mock::MockHost;
    use std::sync::atomic::Ordering;

    let session = SessionHostGpu::new(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    // While the session is open, errors come from the inner host and are never counted here.
    assert!(
        session
            .buffer_address(gantry_host_api::BufferId::new(u32::MAX, u32::MAX))
            .is_err()
    );
    assert_eq!(session.refused_after_close.load(Ordering::Relaxed), 0);

    session.shutdown();
    // The returned error is unchanged.
    assert!(matches!(session.wait_idle(), Err(GpuError::DeviceLost)));
    assert_eq!(session.refused_after_close.load(Ordering::Relaxed), 1);

    // Asking whether the session is closed is not a refused call of the guest's.
    assert!(refused_by_closed_session(&session, &GpuError::DeviceLost));
    assert_eq!(session.refused_after_close.load(Ordering::Relaxed), 1);

    let line = session.closed_call_line("submit").expect("within budget");
    assert!(
        line.starts_with("[nyxia-d3d12] session_host closed: call refused call=submit refused=2 ")
    );
    assert!(line.contains("not from the GPU"));
    for _ in 2..MAX_CLOSED_CALL_LINES {
        assert!(session.closed_call_line("submit").is_some());
    }
    assert!(session.closed_call_line("submit").is_none());
}

#[test]
fn session_host_forwards_write_descriptor_runs_and_fails_closed_after_shutdown() {
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind};
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    let wait_idle_calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mock = Arc::new(CountingMockHost::new(
        gantry_host_api::HostToken::new(1),
        wait_idle_calls,
        dropped,
    ));
    let calls = Arc::clone(&mock.write_descriptor_runs_calls);
    let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);
    let heap = session
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("heap");
    let d = Descriptor::Buffer(BufferView::raw(0, 16));
    let runs: [(u32, &[Descriptor]); 2] = [(0, &[d, d]), (5, &[d])];
    assert_eq!(session.write_descriptor_runs(heap, &runs), Ok(()));
    assert_eq!(*calls.lock().unwrap(), vec![(heap, vec![(0, 2), (5, 1)])]);

    assert!(session.shutdown());
    assert_eq!(
        session.write_descriptor_runs(heap, &runs),
        Err(GpuError::DeviceLost)
    );
    assert_eq!(calls.lock().unwrap().len(), 1);
}
