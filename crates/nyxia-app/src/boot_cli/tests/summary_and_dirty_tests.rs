use crate::boot_cli::probe::OsDirtyPageTracker;
use crate::boot_cli::summary::{HostResourcesSnapshotGuard, append_thread_summary};
use crate::boot_cli::*;
use crate::boot_summary::{FssmShaderCompilationSummary, ResourceCounterSummary};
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
        bvh_stub_fallback_ok: 2,
        approx_and_bvh_stub_ok: 1,
    };
    let after = nyxia_d3d12::FssmEmitCounters {
        strict_ok: 14,
        approx_fallback_ok: 7,
        bvh_stub_fallback_ok: 1,
        approx_and_bvh_stub_ok: 4,
    };
    assert_eq!(
        fssm_summary_delta(after, before),
        FssmShaderCompilationSummary {
            strict_ok: 4,
            approx_fallback_ok: 2,
            bvh_stub_fallback_ok: 0,
            approx_and_bvh_stub_ok: 3,
        }
    );

    // `HostResourcesSnapshotGuard` yields `None` in CPU-only mode.
    let mut cpu_out = None;
    {
        let mut guard = HostResourcesSnapshotGuard {
            host: None,
            out: &mut cpu_out,
            finalized: false,
        };
        assert_eq!(guard.finalize(), None);
    }
    assert_eq!(cpu_out, None);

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
    {
        let mut guard = HostResourcesSnapshotGuard {
            host: Some(session),
            out: &mut gpu_out,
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
    let Some(mem) = tracker.allocate_watched(64 * 1024) else {
        // Non-Windows backends may return Unsupported; fallback path stays sound.
        return;
    };
    let base = mem.base_addr();
    let page = mem.page_size();
    assert!(mem.capacity() >= 64 * 1024);
    assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));

    unsafe {
        let slice = std::slice::from_raw_parts_mut(base as *mut u8, 64 * 1024);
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
