use crate::boot_cli::probe::OsDirtyPageTracker;
use crate::boot_cli::summary::{
    DStorageDeltaGuard, ExecuteIndirectDeltaGuard, HostResourcesSnapshotGuard,
    ResourceMemoryProfileDeltaGuard, UploadFlushDeltaGuard, XboxExtSlotDeltaGuard,
    append_thread_summary, dstorage_summary_from_snapshot, execute_indirect_summary_from_snapshot,
    resource_memory_profile_summary_from_snapshot,
};
use crate::boot_cli::*;
use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootFaultSummary, BootGpuMilestonesSummary,
    BootHleSummary, BootProbeStatus, BootProbeSummary, DStorageBcPackModeSummary, DStorageSummary,
    ExecuteIndirectKindSummary, ExecuteIndirectSummary, FssmShaderCompilationSummary,
    GpuRuntimeKind, ResourceCounterSummary, ResourceMemoryProfileSummary, UploadFlushSummary,
    Wave67StderrTelemetry, XboxExtSlotSummary, dstorage_telemetry_delta,
    format_execute_indirect_summary, format_wave67_telemetry_stderr_lines,
    xbox_ext_slot_stats_delta, xbox_ext_slot_summaries_from_stats,
};
use gantry_host_api::HostGpu;
use nyxia_d3d12::SessionHostGpu;
use std::sync::Arc;

#[test]
fn append_thread_summary_formats_contended_and_capped_handles() {
    let summary = nyxia_hle::handles::ThreadSummary {
        created: 3,
        open_thread_handles: 2,
        running: 1,
        suspended: 1,
        exited: 0,
        unknown: 0,
        table_contended: false,
        pending_handles: vec![0x100, 0x104],
    };
    let mut out = String::new();
    append_thread_summary(&mut out, &summary);
    assert_eq!(
        out,
        "Thread Summary: created=3 running=1 suspended=1 exited=0 open_thread_handles=2 unknown=0 table_contended=false\nPending Thread Handles: 0x100, 0x104\n"
    );

    let capped = nyxia_hle::handles::ThreadSummary {
        created: 20,
        open_thread_handles: 20,
        running: 20,
        suspended: 0,
        exited: 0,
        unknown: 0,
        table_contended: false,
        pending_handles: (0..16u64).map(|i| 0x200 + i * 4).collect(),
    };
    let mut out = String::new();
    append_thread_summary(&mut out, &capped);
    assert!(out.contains("open_thread_handles=20"), "{out}");
    assert!(
        out.contains("Pending Thread Handles: 0x200, 0x204, 0x208,"),
        "{out}"
    );
    assert!(out.ends_with(" (+4 more)\n"), "{out}");
    assert_eq!(capped.pending_handles.len(), 16);

    let contended = nyxia_hle::handles::ThreadSummary {
        created: 7,
        table_contended: true,
        ..Default::default()
    };
    let mut out = String::new();
    append_thread_summary(&mut out, &contended);
    assert_eq!(
        out,
        "Thread Summary: created=7 running=0 suspended=0 exited=0 open_thread_handles=0 unknown=0 table_contended=true\nPending Thread Handles: (unavailable)\n"
    );
}

#[test]
fn host_resources_and_fssm_telemetry_guards_and_delta_conversion() {
    use gantry_host_api::command::CommandListKind;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

    // `fssm_summary_delta` computes exact deltas and saturates cleanly.
    let before = nyxia_d3d12::FssmEmitCounters {
        strict_ok: 10,
        approx_fallback_ok: 5,
        bvh_software_ok: 3,
        approx_and_bvh_software_ok: 2,
        bvh_stub_fallback_ok: 2,
        approx_and_bvh_stub_ok: 1,
    };
    let after = nyxia_d3d12::FssmEmitCounters {
        strict_ok: 14,
        approx_fallback_ok: 7,
        bvh_software_ok: 8,
        approx_and_bvh_software_ok: 1,
        bvh_stub_fallback_ok: 1,
        approx_and_bvh_stub_ok: 4,
    };
    assert_eq!(
        fssm_summary_delta(after, before),
        FssmShaderCompilationSummary {
            strict_ok: 4,
            approx_fallback_ok: 2,
            bvh_software_ok: 5,
            approx_and_bvh_software_ok: 0,
            bvh_stub_fallback_ok: 0,
            approx_and_bvh_stub_ok: 3,
        }
    );

    // `HostResourcesSnapshotGuard` yields `None` in CPU-only mode.
    let mut cpu_out = None;
    let mut cpu_buf_res = None;
    {
        let mut guard = HostResourcesSnapshotGuard {
            host: None,
            out: &mut cpu_out,
            out_buffer_residency: &mut cpu_buf_res,
            finalized: false,
        };
        assert_eq!(guard.finalize(), None);
    }
    assert_eq!(cpu_out, None);
    assert_eq!(cpu_buf_res, None);

    // Populated mode captures live/peak/bytes even after `shutdown()`.
    struct MiniHost {
        adapter: gantry_host_api::device::AdapterInfo,
        features: gantry_host_api::device::Features,
        device_info: gantry_host_api::device::DeviceInfo,
    }
    impl HostGpu for MiniHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            &self.adapter
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.device_info
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            &self.features
        }
        fn create_buffer(
            &self,
            _desc: &BufferDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
            Ok(gantry_host_api::BufferId::new(1, 0))
        }
        fn destroy_buffer(&self, _buffer: gantry_host_api::BufferId) {}
        fn buffer_desc(
            &self,
            _buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<BufferDesc> {
            Err(gantry_host_api::GpuError::InvalidHandle)
        }
        fn buffer_address(
            &self,
            _buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
            Ok(0x1000)
        }
        fn map_buffer(
            &self,
            _buffer: gantry_host_api::BufferId,
            _offset: u64,
            _size: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::MappedRange<'_>> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn unmap_buffer(&self, _range: gantry_host_api::MappedRange<'_>) {}
        fn create_texture(
            &self,
            _desc: &gantry_host_api::resource::TextureDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_texture(&self, _texture: gantry_host_api::TextureId) {}
        fn texture_desc(
            &self,
            _texture: gantry_host_api::TextureId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
            Err(gantry_host_api::GpuError::InvalidHandle)
        }
        fn create_texture_view(
            &self,
            _desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_texture_view(&self, _view: gantry_host_api::TextureViewId) {}
        fn create_descriptor_heap(
            &self,
            _desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_descriptor_heap(&self, _heap: gantry_host_api::DescriptorHeapId) {}
        fn write_descriptors(
            &self,
            _heap: gantry_host_api::DescriptorHeapId,
            _first: u32,
            _descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn copy_descriptors(
            &self,
            _copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn descriptors_written(&self, _range: gantry_host_api::descriptor::DescriptorRange) {}
        fn create_root_signature(
            &self,
            _desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_root_signature(&self, _signature: gantry_host_api::RootSignatureId) {}
        fn create_graphics_pipeline(
            &self,
            _desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_graphics_pipeline(&self, _pipeline: gantry_host_api::GraphicsPipelineId) {}
        fn create_compute_pipeline(
            &self,
            _desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_compute_pipeline(&self, _pipeline: gantry_host_api::ComputePipelineId) {}
        fn create_command_list(
            &self,
            _kind: CommandListKind,
        ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
            Ok(gantry_host_api::CommandListId::new(1, 0))
        }
        fn destroy_command_list(&self, _list: gantry_host_api::CommandListId) {}
        fn begin_command_list(
            &self,
            _list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn end_command_list(
            &self,
            _list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn reset_command_list(
            &self,
            _list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn barriers(
            &self,
            _list: gantry_host_api::CommandListId,
            _barriers: &[gantry_host_api::command::Barrier],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn copy_buffer(
            &self,
            _list: gantry_host_api::CommandListId,
            _copy: &gantry_host_api::command::BufferCopy,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn copy_texture(
            &self,
            _list: gantry_host_api::CommandListId,
            _copy: &gantry_host_api::command::TextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn copy_buffer_to_texture(
            &self,
            _list: gantry_host_api::CommandListId,
            _copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            _list: gantry_host_api::CommandListId,
            _copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn clear_render_target(
            &self,
            _list: gantry_host_api::CommandListId,
            _view: gantry_host_api::TextureViewId,
            _color: [f32; 4],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn clear_depth_stencil(
            &self,
            _list: gantry_host_api::CommandListId,
            _view: gantry_host_api::TextureViewId,
            _depth: f32,
            _stencil: u8,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn begin_render_pass(
            &self,
            _list: gantry_host_api::CommandListId,
            _desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn end_render_pass(
            &self,
            _list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_viewports(
            &self,
            _list: gantry_host_api::CommandListId,
            _viewports: &[gantry_host_api::command::Viewport],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_scissors(
            &self,
            _list: gantry_host_api::CommandListId,
            _scissors: &[gantry_host_api::command::ScissorRect],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn bind_graphics_pipeline(
            &self,
            _list: gantry_host_api::CommandListId,
            _pipeline: gantry_host_api::GraphicsPipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn bind_compute_pipeline(
            &self,
            _list: gantry_host_api::CommandListId,
            _pipeline: gantry_host_api::ComputePipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_root_constants(
            &self,
            _list: gantry_host_api::CommandListId,
            _constants: gantry_host_api::command::RootConstants<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_root_descriptor(
            &self,
            _list: gantry_host_api::CommandListId,
            _descriptor: gantry_host_api::command::RootDescriptor,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_descriptor_table(
            &self,
            _list: gantry_host_api::CommandListId,
            _table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_vertex_buffers(
            &self,
            _list: gantry_host_api::CommandListId,
            _first_slot: u32,
            _views: &[gantry_host_api::command::VertexBufferView],
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn set_index_buffer(
            &self,
            _list: gantry_host_api::CommandListId,
            _view: gantry_host_api::command::IndexBufferView,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn draw(
            &self,
            _list: gantry_host_api::CommandListId,
            _args: gantry_host_api::command::DrawArgs,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn draw_indexed(
            &self,
            _list: gantry_host_api::CommandListId,
            _args: gantry_host_api::command::DrawIndexedArgs,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn dispatch(
            &self,
            _list: gantry_host_api::CommandListId,
            _args: gantry_host_api::command::DispatchArgs,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn create_fence(
            &self,
            _initial_value: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_fence(&self, _fence: gantry_host_api::FenceId) {}
        fn fence_value(&self, _fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
            Ok(0)
        }
        fn submit(
            &self,
            _desc: &gantry_host_api::command::SubmitDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn wait_fence(
            &self,
            _fence: gantry_host_api::FenceId,
            _value: u64,
            _timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
            Ok(())
        }
        fn create_swapchain(
            &self,
            _desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
            Err(gantry_host_api::GpuError::Unsupported("unused"))
        }
        fn destroy_swapchain(&self, _swapchain: gantry_host_api::SwapchainId) {}
        fn swapchain_info(
            &self,
            _swapchain: gantry_host_api::SwapchainId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            Err(gantry_host_api::GpuError::InvalidHandle)
        }
        fn acquire_next_image(
            &self,
            _swapchain: gantry_host_api::SwapchainId,
            _timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            Err(gantry_host_api::GpuError::InvalidHandle)
        }
        fn present(
            &self,
            _swapchain: gantry_host_api::SwapchainId,
            _image: gantry_host_api::swapchain::AcquiredImage,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
            Ok(gantry_host_api::swapchain::PresentResult {
                out_of_date: false,
                suboptimal: false,
            })
        }
        fn resize_swapchain(
            &self,
            _swapchain: gantry_host_api::SwapchainId,
            _width: u32,
            _height: u32,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            Err(gantry_host_api::GpuError::InvalidHandle)
        }
    }
    let session = Arc::new(SessionHostGpu::new(Arc::new(MiniHost {
        adapter: gantry_host_api::device::AdapterInfo::new(
            "Telemetry Test Adapter",
            0x1002,
            0x73DF,
            gantry_host_api::device::Api::Vulkan,
        ),
        features: gantry_host_api::device::Features::default(),
        device_info: gantry_host_api::device::DeviceInfo {
            api_version: (1, 3),
            driver_version: (1, 0),
            unified_memory: false,
            memory_budget: 1024 * 1024,
        },
    })));
    let buf = session
        .create_buffer(&BufferDesc {
            size: 4096,
            usage: BufferUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        })
        .unwrap();
    let cl = session
        .create_command_list(CommandListKind::Graphics)
        .unwrap();
    session.destroy_buffer(buf);
    session.shutdown();
    let _ = cl;

    let mut gpu_out = None;
    let mut gpu_buf_res = None;
    {
        let mut guard = HostResourcesSnapshotGuard {
            host: Some(session),
            out: &mut gpu_out,
            out_buffer_residency: &mut gpu_buf_res,
            finalized: false,
        };
        let _ = guard.finalize();
    }
    let summary = gpu_out.expect("host_resources populated");
    assert_eq!(
        summary.buffers,
        ResourceCounterSummary {
            live: 0,
            peak: 1,
            created: 1,
            destroyed: 1,
        }
    );
    assert_eq!(summary.live_buffer_bytes, 0);
    assert_eq!(summary.peak_buffer_bytes, 4096);
    assert_eq!(
        summary.command_lists,
        ResourceCounterSummary {
            live: 1,
            peak: 1,
            created: 1,
            destroyed: 0,
        }
    );
}

#[test]
fn os_dirty_page_tracker_tracks_and_resets_dirty_pages() {
    use nyxia_d3d12::exports::{DirtyPagePoll, DirtyPageTracker};

    let tracker = OsDirtyPageTracker::default_platform();
    let host_page = nyxia_os::default_memory().page_size();
    let requested = (64 * 1024).max(host_page.saturating_mul(8));
    let Some(mem) = tracker.allocate_watched(requested) else {
        // Unsupported OS/kernel configurations fall back cleanly to heap hashing.
        return;
    };
    let base = mem.base_addr();
    let page = mem.page_size();
    assert!(mem.capacity() >= requested);
    assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));

    unsafe {
        let slice = std::slice::from_raw_parts_mut(base as *mut u8, mem.capacity());
        slice[2 * page] = 0xAA;
        slice[7 * page] = 0xBB;
    }
    match mem.poll_dirty_pages(true) {
        DirtyPagePoll::Pages(mut addrs) => {
            addrs.sort_unstable();
            assert_eq!(addrs, vec![base + 2 * page, base + 7 * page]);
        }
        DirtyPagePoll::Overflow => panic!("unexpected dirty page overflow"),
    }
    // Subsequent poll after reset=true must be clean.
    assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));
}

#[test]
#[ignore = "synthetic 64 MiB upload flush benchmark; run in --release with --ignored --nocapture"]
fn bench_upload_flush_dirty_range_64mib() {
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, MemoryClass, ResourceState as GpuResourceState,
    };
    use nyxia_d3d12::resource::{ResourceHandle, UploadTracker, new_resource};
    use nyxia_d3d12::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };

    const BUF_SIZE: usize = 64 * 1024 * 1024;
    const SUBMITS: usize = 200;
    let workloads: &[(usize, &str)] = &[
        (0, "0B"),
        (4 * 1024, "4KiB"),
        (1024 * 1024, "1MiB"),
        (BUF_SIZE, "64MiB"),
    ];

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dirty_tracker = OsDirtyPageTracker::default_platform();
    let upload_tracker = UploadTracker::with_dirty_page_tracker(Some(dirty_tracker));

    let buf_id = host
        .create_buffer(
            &BufferDesc::new(
                BUF_SIZE as u64,
                BufferUsage {
                    constant: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Upload)
            .starting_in(GpuResourceState::Common),
        )
        .expect("create 64 MiB upload buffer");
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: BUF_SIZE as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(buf_id),
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        0x1000,
        &upload_tracker,
    );
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut ptr) },
        nyxia_d3d12::com::S_OK
    );
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), BUF_SIZE) };
    // Pre-fault backing pages before timing.
    slice.fill(0);
    upload_tracker.flush_all_mapped().expect("warmup flush");

    println!(
        "workload,mode,submits,upload_flush_bytes,upload_flush_us,skipped_clean,wall_ms,submits_per_sec"
    );
    for &(dirty_bytes, label) in workloads {
        for &(force_full, mode) in &[(true, "before_full_flush"), (false, "after_dirty_range")] {
            upload_tracker.set_force_full_flush(force_full);
            // Clear dirty bits prior to timing window.
            upload_tracker.flush_all_mapped().expect("mode warmup");
            let before = nyxia_d3d12::trace::snapshot_upload_flush_stats();
            let t0 = std::time::Instant::now();
            for i in 0..SUBMITS {
                if dirty_bytes > 0 {
                    let pat = ((i as u8).wrapping_mul(31)).wrapping_add(1);
                    if dirty_bytes == BUF_SIZE {
                        slice.fill(pat);
                    } else {
                        // Touch the first byte of each 4 KiB page in [0..dirty_bytes).
                        slice[..dirty_bytes].fill(pat);
                    }
                }
                upload_tracker.flush_all_mapped().expect("flush");
            }
            let wall = t0.elapsed();
            let delta = nyxia_d3d12::trace::snapshot_upload_flush_stats().saturating_sub(before);
            let wall_ms = wall.as_secs_f64() * 1000.0;
            let sps = (SUBMITS as f64) / wall.as_secs_f64().max(1e-9);
            println!(
                "{label},{mode},{SUBMITS},{},{},{},{wall_ms:.2},{sps:.1}",
                delta.upload_flush_bytes, delta.upload_flush_us, delta.upload_flush_skipped_clean
            );
            if dirty_bytes > 0 {
                let expected = (((SUBMITS - 1) as u8).wrapping_mul(31)).wrapping_add(1);
                let mut mapped = host.map_buffer(buf_id, 0, dirty_bytes as u64).unwrap();
                let mut verify = vec![0u8; dirty_bytes.min(4096)];
                mapped.read(0, &mut verify).unwrap();
                host.unmap_buffer(mapped);
                assert!(verify.iter().all(|&b| b == expected));
            }
        }
    }
}

#[test]
fn wave67_telemetry_json_roundtrip_includes_all_fields_and_seven_execute_indirect_kinds() {
    use nyxia_d3d12::cmdlist::XboxExtSlotStat;
    use nyxia_d3d12::trace::{
        ExecuteIndirectKindCounts, ExecuteIndirectTelemetrySnapshot, ResourceMemoryProfileSnapshot,
        UploadFlushSnapshot,
    };
    use nyxia_hle::dstorage::{DSTORAGE_BCPACK_MODE_COUNT, DStorageTelemetrySnapshot};

    let upload_snap = UploadFlushSnapshot {
        upload_flush_calls: 15,
        submit_flush_calls: 11,
        unmap_flush_calls: 4,
        upload_flush_buffers: 29,
        upload_flush_bytes: 65_536,
        shadow_bytes: 49_152,
        guest_va_sync_bytes: 16_384,
        upload_flush_us: 1_234,
        submit_flush_us: 1_000,
        unmap_flush_us: 234,
        max_submission_flush_bytes: 32_768,
        max_submission_flush_buffers: 6,
        max_submission_flush_us: 800,
        upload_flush_skipped_clean: 7,
        latency_buckets: [10, 2, 1, 1, 1, 0],
        worst_flush_us: 120_000,
        worst_flush_bytes: 32_768,
        worst_flush_buffers: 6,
        worst_single_buffer_bytes: 16_384,
        clean_scan_us: 111,
        texture_prepare_us: 450,
        texture_staging_submit_us: 320,
        buffer_sync_us: 353,
    };
    let upload_summary = upload_flush_summary_from_snapshot(upload_snap);
    assert_eq!(upload_summary.clean_scan_us, 111);
    assert_eq!(upload_summary.texture_prepare_us, 450);
    assert_eq!(upload_summary.texture_staging_submit_us, 320);
    assert_eq!(upload_summary.buffer_sync_us, 353);

    let mem_snap = ResourceMemoryProfileSnapshot {
        buffers_created: 12,
        buffers_destroyed: 5,
        buffers_live_bytes: 131_072,
        buffers_peak_bytes: 262_144,
        buffer_cpu_shadow_bytes: 65_536,
        buffer_cpu_shadow_peak_bytes: 131_072,
        textures_created: 8,
        textures_destroyed: 2,
        textures_live_bytes: 4_194_304,
        textures_peak_bytes: 8_388_608,
        texture_cpu_shadow_bytes: 1_048_576,
        texture_cpu_shadow_peak_bytes: 2_097_152,
        reserved_created: 3,
        reserved_destroyed: 1,
    };
    let mem_summary = resource_memory_profile_summary_from_snapshot(mem_snap);

    let ei_snap = ExecuteIndirectTelemetrySnapshot {
        draw: ExecuteIndirectKindCounts {
            recorded: 1,
            rejected: 2,
        },
        draw_indexed: ExecuteIndirectKindCounts {
            recorded: 3,
            rejected: 4,
        },
        dispatch: ExecuteIndirectKindCounts {
            recorded: 5,
            rejected: 6,
        },
        dispatch_mesh: ExecuteIndirectKindCounts {
            recorded: 7,
            rejected: 8,
        },
        dispatch_rays: ExecuteIndirectKindCounts {
            recorded: 9,
            rejected: 10,
        },
        xbox_ext: ExecuteIndirectKindCounts {
            recorded: 11,
            rejected: 12,
        },
        unknown: ExecuteIndirectKindCounts {
            recorded: 0,
            rejected: 13,
        },
    };
    let ei_summary = execute_indirect_summary_from_snapshot(ei_snap);

    let before_xbox = vec![
        XboxExtSlotStat {
            slot: 60,
            calls: 5,
            first_caller: 0x1000,
            first_args: [1, 2, 3],
        },
        XboxExtSlotStat {
            slot: 75,
            calls: 10,
            first_caller: 0x2000,
            first_args: [4, 5, 6],
        },
    ];
    let after_xbox = vec![
        XboxExtSlotStat {
            slot: 60,
            calls: 5,
            first_caller: 0x1000,
            first_args: [1, 2, 3],
        },
        XboxExtSlotStat {
            slot: 75,
            calls: 17,
            first_caller: 0x2000,
            first_args: [4, 5, 6],
        },
        XboxExtSlotStat {
            slot: 90,
            calls: 7,
            first_caller: 0x3000,
            first_args: [7, 8, 9],
        },
        XboxExtSlotStat {
            slot: 80,
            calls: 20,
            first_caller: 0x4000,
            first_args: [10, 11, 12],
        },
    ];
    let delta_xbox = xbox_ext_slot_stats_delta(&after_xbox, &before_xbox);
    let xbox_summary = xbox_ext_slot_summaries_from_stats(&delta_xbox);
    // Slot 60 had 0 new calls (omitted); slot 80 (20) comes first; slots 75 & 90 tie at 7 -> 75 before 90.
    assert_eq!(
        xbox_summary,
        vec![
            XboxExtSlotSummary {
                slot: 80,
                calls: 20
            },
            XboxExtSlotSummary { slot: 75, calls: 7 },
            XboxExtSlotSummary { slot: 90, calls: 7 },
        ]
    );

    let mut before_ds = DStorageTelemetrySnapshot {
        status_enqueued: 1,
        bcpack_distinct_dst_count: 1,
        ..DStorageTelemetrySnapshot::default()
    };
    before_ds.bcpack_requests[2] = 2;
    before_ds.bcpack_dst_bytes[2] = 4096;

    let mut after_ds = DStorageTelemetrySnapshot {
        status_enqueued: 6,
        status_completed_ok: 4,
        status_completed_err: 1,
        event_enqueued: 3,
        event_signaled: 2,
        event_failed: 1,
        signal_enqueued: 5,
        signal_signaled: 4,
        signal_failed: 1,
        bcpack_requests: [0; DSTORAGE_BCPACK_MODE_COUNT],
        bcpack_dst_bytes: [0; DSTORAGE_BCPACK_MODE_COUNT],
        bcpack_dst_phys_requests: [0; DSTORAGE_BCPACK_MODE_COUNT],
        bcpack_distinct_dst_count: 9,
        distinct_dst_saturated: true,
        ..DStorageTelemetrySnapshot::default()
    };
    after_ds.bcpack_requests[2] = 5;
    after_ds.bcpack_dst_bytes[2] = 16_384;
    after_ds.bcpack_dst_phys_requests[2] = 2;
    after_ds.bcpack_requests[7] = 1;
    after_ds.bcpack_dst_bytes[7] = 65_536;
    after_ds.bcpack_dst_phys_requests[7] = 1;

    let delta_ds = dstorage_telemetry_delta(&after_ds, &before_ds);
    let ds_summary = dstorage_summary_from_snapshot(&delta_ds);

    let summary = BootProbeSummary {
        schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
        stage: BootStage::Entry,
        status: BootProbeStatus::Exited,
        exit_code: Some(0),
        timeout_ms: 5000,
        elapsed_ms: 42,
        entry: Some("app.exe".to_string()),
        gpu_runtime: GpuRuntimeKind::Vulkan13,
        faults: BootFaultSummary::default(),
        hle: BootHleSummary {
            trace_requested: false,
            recent_calls_retained: 0,
        },
        d3d12: BootD3d12Summary {
            trace_enabled: false,
        },
        frames_presented: 1,
        first_frame_dumped: false,
        first_frame_dimensions: None,
        first_nonblack_frame_dumped: false,
        first_nonblack_frame_dimensions: None,
        first_nonblack_frame_index: None,
        last_frame_dumped: false,
        last_frame_dimensions: None,
        last_frame_index: None,
        frame_at_dumps: Vec::new(),
        gpu_milestones: BootGpuMilestonesSummary::default(),
        host_resources: None,
        fssm_shader_compilation: FssmShaderCompilationSummary::default(),
        upload_flush: upload_summary,
        resource_memory_profile: mem_summary,
        execute_indirect: ei_summary,
        xbox_cmdlist_ext_slots: xbox_summary,
        dstorage: ds_summary,
        pipeline_cache: None,
        shader_cache: None,
        vk_pipeline_feedback: None,
        time_to_first_3d: None,
        phase_timers: None,
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_validation: None,
        bvh_traversal_validate: None,
        frame_time_stats: None,
        rebar_allocator: None,
        rebar_d3d12: None,
        shadow_slabs_by_origin: None,
        vram_residency: None,
        shadow_ownership: None,
        same_root_signature_sets: None,
        direct_mesh_dispatch: None,
        guest_cpu: None,
        console_model: None,
        pso_lead_time: None,
        memory_ledger: None,
        frame_cost: None,
    };

    let json = serde_json::to_string_pretty(&summary).expect("serialize summary");
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse json");

    // Extended upload_flush fields
    assert_eq!(value["upload_flush"]["submit_flush_us"], 1_000);
    assert_eq!(value["upload_flush"]["unmap_flush_us"], 234);
    assert_eq!(
        value["upload_flush"]["latency_buckets"],
        serde_json::json!([10, 2, 1, 1, 1, 0])
    );
    assert_eq!(value["upload_flush"]["worst_flush_us"], 120_000);
    assert_eq!(value["upload_flush"]["worst_flush_bytes"], 32_768);
    assert_eq!(value["upload_flush"]["worst_flush_buffers"], 6);
    assert_eq!(value["upload_flush"]["worst_single_buffer_bytes"], 16_384);

    // resource_memory_profile
    assert_eq!(value["resource_memory_profile"]["buffers_created"], 12);
    assert_eq!(value["resource_memory_profile"]["buffers_destroyed"], 5);
    assert_eq!(
        value["resource_memory_profile"]["buffers_live_bytes"],
        131_072
    );
    assert_eq!(
        value["resource_memory_profile"]["buffers_peak_bytes"],
        262_144
    );
    assert_eq!(
        value["resource_memory_profile"]["buffer_cpu_shadow_bytes"],
        65_536
    );
    assert_eq!(
        value["resource_memory_profile"]["buffer_cpu_shadow_peak_bytes"],
        131_072
    );
    assert_eq!(value["resource_memory_profile"]["textures_created"], 8);
    assert_eq!(value["resource_memory_profile"]["textures_destroyed"], 2);
    assert_eq!(
        value["resource_memory_profile"]["textures_live_bytes"],
        4_194_304
    );
    assert_eq!(
        value["resource_memory_profile"]["textures_peak_bytes"],
        8_388_608
    );
    assert_eq!(
        value["resource_memory_profile"]["texture_cpu_shadow_bytes"],
        1_048_576
    );
    assert_eq!(
        value["resource_memory_profile"]["texture_cpu_shadow_peak_bytes"],
        2_097_152
    );
    assert_eq!(value["resource_memory_profile"]["reserved_created"], 3);
    assert_eq!(value["resource_memory_profile"]["reserved_destroyed"], 1);

    // execute_indirect covers ONLY the 7 actual action kinds (no invented multi_arg key)
    let ei_obj = value["execute_indirect"].as_object().expect("ei object");
    assert_eq!(ei_obj.len(), 7);
    assert!(!ei_obj.contains_key("multi_arg"));
    for (kind, rec, rej) in [
        ("draw", 1, 2),
        ("draw_indexed", 3, 4),
        ("dispatch", 5, 6),
        ("dispatch_mesh", 7, 8),
        ("dispatch_rays", 9, 10),
        ("xbox_ext", 11, 12),
        ("unknown", 0, 13),
    ] {
        assert_eq!(value["execute_indirect"][kind]["recorded"], rec);
        assert_eq!(value["execute_indirect"][kind]["rejected"], rej);
    }

    // xbox_cmdlist_ext_slots
    assert_eq!(
        value["xbox_cmdlist_ext_slots"],
        serde_json::json!([
            { "slot": 80, "calls": 20 },
            { "slot": 75, "calls": 7 },
            { "slot": 90, "calls": 7 },
        ])
    );

    // dstorage
    assert_eq!(value["dstorage"]["status_enqueued"], 5);
    assert_eq!(value["dstorage"]["status_completed_ok"], 4);
    assert_eq!(value["dstorage"]["status_completed_err"], 1);
    assert_eq!(value["dstorage"]["event_enqueued"], 3);
    assert_eq!(value["dstorage"]["event_signaled"], 2);
    assert_eq!(value["dstorage"]["event_failed"], 1);
    assert_eq!(value["dstorage"]["signal_enqueued"], 5);
    assert_eq!(value["dstorage"]["signal_signaled"], 4);
    assert_eq!(value["dstorage"]["signal_failed"], 1);
    assert_eq!(value["dstorage"]["bcpack_distinct_destinations"], 8);
    assert_eq!(
        value["dstorage"]["bcpack_distinct_destinations_saturated"],
        true
    );
    assert_eq!(
        value["dstorage"]["bcpack_modes"],
        serde_json::json!([
            { "mode": 2, "requests": 3, "dst_bytes": 12_288, "dst_phys_requests": 2 },
            { "mode": 7, "requests": 1, "dst_bytes": 65_536, "dst_phys_requests": 1 },
        ])
    );

    // Round-trip deserialize matches exactly.
    let decoded: BootProbeSummary = serde_json::from_str(&json).expect("deserialize summary");
    assert_eq!(decoded, summary);
}

#[test]
fn xbox_cmdlist_ext_slots_json_sanitization_strips_caller_and_args() {
    use nyxia_d3d12::cmdlist::XboxExtSlotStat;

    let raw_stats = vec![XboxExtSlotStat {
        slot: 75,
        calls: 42,
        first_caller: 0x1234_5678_9ABC_u64 as usize,
        first_args: [0xDEAD, 0xBEEF, 0xCAFE],
    }];

    let sanitized = xbox_ext_slot_summaries_from_stats(&raw_stats);
    assert_eq!(
        sanitized,
        vec![XboxExtSlotSummary {
            slot: 75,
            calls: 42,
        }]
    );

    let mut summary = BootProbeSummary::error(BootStage::Entry, 5000, 10, false, false);
    summary.xbox_cmdlist_ext_slots = sanitized;
    let json = serde_json::to_string_pretty(&summary).expect("serialize sanitized summary");
    let lower = json.to_ascii_lowercase();

    for forbidden in [
        "first_caller",
        "first_args",
        "123456789abc",
        "dead",
        "beef",
        "cafe",
        "20015998343868",
        "57005",
        "48879",
        "51966",
    ] {
        assert!(
            !lower.contains(forbidden),
            "sanitized JSON must never contain `{forbidden}`: {json}"
        );
    }

    let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    let slots = parsed["xbox_cmdlist_ext_slots"]
        .as_array()
        .expect("slots array");
    assert_eq!(slots.len(), 1);
    let mut keys: Vec<&str> = slots[0]
        .as_object()
        .expect("slot object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["calls", "slot"]);
    assert_eq!(slots[0]["slot"], 75);
    assert_eq!(slots[0]["calls"], 42);

    // Confirm raw caller/args are still emitted by the stderr-only formatter when D3D12 tracing is enabled.
    let stderr_telemetry = Wave67StderrTelemetry {
        xbox_ext_slots: raw_stats,
        ..Wave67StderrTelemetry::default()
    };
    assert!(format_wave67_telemetry_stderr_lines(&stderr_telemetry, false, false).is_empty());

    let hle_only = format_wave67_telemetry_stderr_lines(&stderr_telemetry, false, true);
    assert_eq!(hle_only.len(), 1);
    assert!(hle_only[0].starts_with("[nyxia-hle] dstorage:"));

    let d3d_only = format_wave67_telemetry_stderr_lines(&stderr_telemetry, true, false);
    assert_eq!(d3d_only.len(), 4);
    assert!(d3d_only[0].contains("slot[75]=42"));
    assert!(d3d_only[0].contains("a1=0xdead"));
    assert!(d3d_only[1].starts_with("[nyxia-d3d12] resource_memory_profile: buffers("));
    assert!(d3d_only[2].starts_with("[nyxia-d3d12] upload_flush_summary: calls("));
    assert!(d3d_only[3].starts_with("[nyxia-hle] dstorage:"));

    // When execute_indirect has activity, a 5th stderr line is emitted cleanly.
    let mut with_ei = stderr_telemetry;
    with_ei.execute_indirect.dispatch.recorded = 4;
    with_ei.execute_indirect.xbox_ext.rejected = 1;
    let both = format_wave67_telemetry_stderr_lines(&with_ei, true, true);
    assert_eq!(both.len(), 5);
    assert_eq!(
        both[3],
        "[nyxia-d3d12] execute_indirect_summary: total(recorded=4, rejected=1) dispatch=4/0 xbox_ext=0/1"
    );
    assert!(both[4].starts_with("[nyxia-hle] dstorage:"));
    assert_eq!(format_execute_indirect_summary(&Default::default()), None);
}

#[test]
fn wave67_summary_json_backward_compat_with_legacy_v1_and_partial_upload_flush() {
    let legacy_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 25,
  "entry": "app.exe",
  "gpu_runtime": "vulkan_1_3",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  },
  "upload_flush": {
    "upload_flush_calls": 9,
    "submit_flush_calls": 6,
    "unmap_flush_calls": 3,
    "upload_flush_buffers": 14,
    "upload_flush_bytes": 16384,
    "shadow_bytes": 12288,
    "guest_va_sync_bytes": 4096,
    "upload_flush_us": 55,
    "max_submission_flush_bytes": 8192,
    "max_submission_flush_buffers": 4,
    "max_submission_flush_us": 20,
    "upload_flush_skipped_clean": 2
  }
}
"#;

    let decoded: BootProbeSummary =
        serde_json::from_str(legacy_json).expect("legacy v1 with partial upload_flush must parse");
    assert_eq!(decoded.schema_version, 1);
    assert_eq!(
        decoded.upload_flush,
        UploadFlushSummary {
            upload_flush_calls: 9,
            submit_flush_calls: 6,
            unmap_flush_calls: 3,
            upload_flush_buffers: 14,
            upload_flush_bytes: 16_384,
            shadow_bytes: 12_288,
            guest_va_sync_bytes: 4_096,
            upload_flush_us: 55,
            max_submission_flush_bytes: 8_192,
            max_submission_flush_buffers: 4,
            max_submission_flush_us: 20,
            upload_flush_skipped_clean: 2,
            submit_flush_us: 0,
            unmap_flush_us: 0,
            latency_buckets: [0; 6],
            worst_flush_us: 0,
            worst_flush_bytes: 0,
            worst_flush_buffers: 0,
            worst_single_buffer_bytes: 0,
            clean_scan_us: 0,
            texture_prepare_us: 0,
            texture_staging_submit_us: 0,
            buffer_sync_us: 0,
        }
    );
    assert_eq!(
        decoded.resource_memory_profile,
        ResourceMemoryProfileSummary::default()
    );
    assert_eq!(decoded.execute_indirect, ExecuteIndirectSummary::default());
    assert!(decoded.xbox_cmdlist_ext_slots.is_empty());
    assert_eq!(decoded.dstorage, DStorageSummary::default());
}

#[test]
fn dstorage_summary_omits_mode_zero_and_zero_request_modes() {
    use nyxia_hle::dstorage::DStorageTelemetrySnapshot;

    let mut snap = DStorageTelemetrySnapshot::default();
    // Mode 0 must always be excluded even if populated.
    snap.bcpack_requests[0] = 99;
    snap.bcpack_dst_bytes[0] = 65_536;
    snap.bcpack_dst_phys_requests[0] = 5;
    // Mode 2 has non-zero requests -> included.
    snap.bcpack_requests[2] = 4;
    snap.bcpack_dst_bytes[2] = 32_768;
    snap.bcpack_dst_phys_requests[2] = 1;
    // Mode 5 has zero requests -> omitted.
    snap.bcpack_requests[5] = 0;
    snap.bcpack_dst_bytes[5] = 0;
    // Mode 15 (max 4-bit mode) has non-zero requests -> included.
    snap.bcpack_requests[15] = 2;
    snap.bcpack_dst_bytes[15] = 8_192;
    snap.bcpack_dst_phys_requests[15] = 2;

    let direct = dstorage_summary_from_snapshot(&snap);
    assert_eq!(
        direct.bcpack_modes,
        vec![
            DStorageBcPackModeSummary {
                mode: 2,
                requests: 4,
                dst_bytes: 32_768,
                dst_phys_requests: 1,
            },
            DStorageBcPackModeSummary {
                mode: 15,
                requests: 2,
                dst_bytes: 8_192,
                dst_phys_requests: 2,
            },
        ]
    );

    // Delta against a pre-saturated baseline with zero new BCPack requests clears saturation.
    let pre_sat = DStorageTelemetrySnapshot {
        distinct_dst_saturated: true,
        bcpack_distinct_dst_count: 65_536,
        ..DStorageTelemetrySnapshot::default()
    };
    let delta_idle = dstorage_telemetry_delta(&pre_sat, &pre_sat);
    let summary_idle = dstorage_summary_from_snapshot(&delta_idle);
    assert!(summary_idle.bcpack_modes.is_empty());
    assert_eq!(summary_idle.bcpack_distinct_destinations, 0);
    assert!(!summary_idle.bcpack_distinct_destinations_saturated);

    // Delta against an empty baseline strips mode 0 and serializes only non-zero modes >= 1.
    let delta_active = dstorage_telemetry_delta(&snap, &DStorageTelemetrySnapshot::default());
    assert_eq!(delta_active.bcpack_requests[0], 0);
    let summary_active = dstorage_summary_from_snapshot(&delta_active);
    let json = serde_json::to_value(&summary_active).expect("serialize dstorage");
    let modes = json["bcpack_modes"].as_array().expect("bcpack_modes array");
    assert_eq!(modes.len(), 2);
    assert!(modes.iter().all(|m| m["mode"].as_u64().unwrap() >= 1));
    assert!(modes.iter().all(|m| m["requests"].as_u64().unwrap() > 0));
}

#[test]
fn wave67_delta_guards_finalize_on_drop_and_noop_when_baseline_none() {
    let mut uf_out = UploadFlushSummary::default();
    let mut uf_snap = nyxia_d3d12::trace::UploadFlushSnapshot::default();
    let mut mem_out = ResourceMemoryProfileSummary::default();
    let mut mem_snap = nyxia_d3d12::trace::ResourceMemoryProfileSnapshot::default();
    let mut ei_out = ExecuteIndirectSummary::default();
    let mut ei_snap = nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot::default();
    let mut xbox_out = Vec::new();
    let mut xbox_raw = Vec::new();
    let mut ds_out = DStorageSummary::default();
    let mut ds_snap = nyxia_hle::dstorage::DStorageTelemetrySnapshot::default();

    // `before: None` guards (Map stage) leave outputs at default on drop.
    {
        let _uf = UploadFlushDeltaGuard {
            before: None,
            out: &mut uf_out,
            snapshot_out: Some(&mut uf_snap),
            finalized: false,
        };
        let _mem = ResourceMemoryProfileDeltaGuard {
            before: None,
            out: &mut mem_out,
            snapshot_out: Some(&mut mem_snap),
            finalized: false,
        };
        let _ei = ExecuteIndirectDeltaGuard {
            before: None,
            out: &mut ei_out,
            snapshot_out: Some(&mut ei_snap),
            finalized: false,
        };
        let _xbox = XboxExtSlotDeltaGuard {
            before: None,
            out: &mut xbox_out,
            raw_out: Some(&mut xbox_raw),
            finalized: false,
        };
        let _ds = DStorageDeltaGuard {
            before: None,
            out: &mut ds_out,
            snapshot_out: Some(&mut ds_snap),
            finalized: false,
        };
    }
    assert_eq!(uf_out, UploadFlushSummary::default());
    assert_eq!(mem_out, ResourceMemoryProfileSummary::default());
    assert_eq!(ei_out, ExecuteIndirectSummary::default());
    assert!(xbox_out.is_empty());
    assert_eq!(ds_out, DStorageSummary::default());

    // `before: Some(...)` guards capture deltas on drop (mirroring error-path unwinding).
    {
        let _uf = UploadFlushDeltaGuard {
            before: Some(nyxia_d3d12::trace::snapshot_upload_flush_stats()),
            out: &mut uf_out,
            snapshot_out: Some(&mut uf_snap),
            finalized: false,
        };
        let _mem = ResourceMemoryProfileDeltaGuard {
            before: Some(nyxia_d3d12::trace::resource_memory_profile_snapshot()),
            out: &mut mem_out,
            snapshot_out: Some(&mut mem_snap),
            finalized: false,
        };
        let _ei = ExecuteIndirectDeltaGuard {
            before: Some(nyxia_d3d12::trace::snapshot_execute_indirect_telemetry()),
            out: &mut ei_out,
            snapshot_out: Some(&mut ei_snap),
            finalized: false,
        };
        let _xbox = XboxExtSlotDeltaGuard {
            before: Some(nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats()),
            out: &mut xbox_out,
            raw_out: Some(&mut xbox_raw),
            finalized: false,
        };
        let _ds = DStorageDeltaGuard {
            before: Some(nyxia_hle::dstorage::dstorage_telemetry_snapshot()),
            out: &mut ds_out,
            snapshot_out: Some(&mut ds_snap),
            finalized: false,
        };
    }
    assert_eq!(uf_out, upload_flush_summary_from_snapshot(uf_snap));
    assert_eq!(
        mem_out,
        resource_memory_profile_summary_from_snapshot(mem_snap)
    );
    assert_eq!(ei_out, execute_indirect_summary_from_snapshot(ei_snap));
    assert_eq!(xbox_out, xbox_ext_slot_summaries_from_stats(&xbox_raw));
    assert_eq!(ds_out, dstorage_summary_from_snapshot(&ds_snap));
    assert_eq!(
        ExecuteIndirectKindSummary::default(),
        ExecuteIndirectKindSummary {
            recorded: 0,
            rejected: 0
        }
    );
}

#[test]
fn milestones_summary_from_snapshot_propagates_stream_reject_counters() {
    let snap = nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot {
        pso_stream_rejects: 11,
        pso_stream_rejects_mesh_stage: 3,
        pso_stream_rejects_depth_bounds: 2,
        pso_stream_rejects_missing_ps: 4,
        ..Default::default()
    };
    let summary = milestones_summary_from_snapshot(snap);
    assert_eq!(summary.pso_stream_rejects, 11);
    assert_eq!(summary.pso_stream_rejects_mesh_stage, 3);
    assert_eq!(summary.pso_stream_rejects_depth_bounds, 2);
    assert_eq!(summary.pso_stream_rejects_missing_ps, 4);
}

#[test]
fn milestones_summary_from_snapshot_propagates_cold_compute_mode_gauge() {
    for mode in [0, 1, 2] {
        let mut snap = nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot::default();
        snap.pso.prewarm_cold_compute_mode = mode;
        let summary = milestones_summary_from_snapshot(snap);
        assert_eq!(summary.pso_prewarm_cold_compute_mode, mode);
    }
}

#[test]
fn milestones_summary_from_snapshot_propagates_ignored_command_list_calls() {
    let snap = nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot {
        ia_vertex_buffer_unbind_unsupported: 1,
        sparse_render_target_unsupported: 2,
        copy_tiles_unsupported: 3,
        discard_resource_unsupported: 4,
        ..Default::default()
    };
    let summary = milestones_summary_from_snapshot(snap);
    assert_eq!(summary.ia_vertex_buffer_unbind_unsupported, 1);
    assert_eq!(summary.sparse_render_target_unsupported, 2);
    assert_eq!(summary.copy_tiles_unsupported, 3);
    assert_eq!(summary.discard_resource_unsupported, 4);
}

#[test]
fn a_dstorage_difference_names_only_the_requests_that_failed_since() {
    use nyxia_hle::dstorage::{DStorageTelemetrySnapshot, format_dstorage_telemetry_summary};

    let mut before = DStorageTelemetrySnapshot::default();
    before.failed_requests.note("src_eof", "none", 0, 8);
    let mut after = before.clone();
    after.failed_requests.note("dst_unpinned", "none", 0, 16);

    let delta = dstorage_telemetry_delta(&after, &before);
    let line = format_dstorage_telemetry_summary(&delta);
    assert!(
        line.contains("failed_requests=[dst_unpinned format=none mode=0 size=16 x1]"),
        "{line}"
    );
}
