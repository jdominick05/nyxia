//! Regression tests for `ID3D12GraphicsCommandList::ClearState`.
//!
//! Public D3D12 semantics: `ClearState` resets only pipeline and binding state on an open direct
//! or compute command list; commands recorded before it stay recorded and execute on submission
//! and resubmission as if `ClearState` had not been called. Calling `ClearState` on a bundle is
//! invalid and makes `Close` return `E_FAIL`.

use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, AtomicU64};

use gantry_host_api::descriptor::DescriptorHeapDesc;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, RasterState, RenderTargetState, RootParameter,
    RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, TableRange,
};
use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

use super::*;
use crate::cmdlist::barriers::xbox_cmdlist_ext_slot_72;
use crate::cmdlist::draws::cmd_dispatch_inner;
use crate::cmdlist::roots::{cmd_set_compute_root_unordered_access_view, cmd_set_descriptor_heaps};
use crate::cmdlist::shadow_arena::{MutatingShadowSubrange, ShadowArenaOwner};
use crate::cmdlist::va_table::GpuVaTableOwner;
use crate::cmdlist::xbox_slots::xbox_cmdlist_ext_slot_62;
use crate::device::DeviceOrigin;
use crate::exports::{
    GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use crate::fence::new_fence;
use crate::heap::{
    HeapCpuBacking, OwnedHeapBacking, encode_gpu_handle, new_descriptor_heap,
    try_alloc_descriptor_heap_storage,
};
use crate::host_handle::DeferredHostHandleReaper;
use crate::pipeline::{
    ComputeSpirvMeta, GraphicsVariantCache, new_compute_pipeline,
    new_compute_pipeline_with_root_params_and_meta, new_graphics_pipeline,
};
use crate::query_heap::D3D12_QUERY_TYPE_OCCLUSION;
use crate::queue::new_command_queue_for_origin_with_descriptors;
use crate::resource::{DeferredBufferReaper, DeviceTimeline, UploadTracker, new_resource};
use crate::root_sig::new_root_signature;
use crate::rt_control::{DiagPsbUmaMode, RtControlConfig, RtControlState};
use crate::skip_ledger::{ListPosition, PipelineIdentity};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_R8G8B8A8_UNORM,
};

struct RangePin;
impl GuestMemoryPin for RangePin {}

/// Test pinner that accepts any readable or writable subrange within `[base .. base + len)`.
struct BoundedRangePinner {
    base: usize,
    len: usize,
}

impl BoundedRangePinner {
    fn covers(&self, addr: usize, size: usize) -> bool {
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        addr >= self.base && end <= self.base + self.len
    }
}

impl GuestMemoryPinner for BoundedRangePinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.covers(addr, size)
            .then(|| Box::new(RangePin) as Box<dyn GuestMemoryPin>)
    }

    fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.covers(addr, size)
            .then(|| Box::new(RangePin) as Box<dyn GuestMemoryPin>)
    }
}

/// 8-byte-aligned interior-mutable guest scratch backing shared across the test thread and the
/// queue completion worker (ordered via fence `SetEventOnCompletion` acquire/release).
#[repr(C, align(8))]
struct GuestScratch {
    uma_src: [AtomicU64; 2],
    uma_dst: [AtomicU64; 2],
    bop32: AtomicU32,
    _pad: u32,
    bop64: AtomicU64,
}

fn make_table_root_sig(
    host: &Arc<dyn HostGpu>,
) -> (
    gantry_host_api::RootSignatureId,
    ComPtr<crate::root_sig::ID3D12RootSignature>,
) {
    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        }]))
        .expect("root signature");
    let rs = new_root_signature(
        Arc::clone(host),
        rs_id,
        vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: ranges.to_vec(),
        }],
        Vec::new(),
    );
    (rs_id, rs)
}

fn make_simple_graphics_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: gantry_host_api::RootSignatureId,
) -> ComPtr<ID3D12PipelineState> {
    new_graphics_pipeline(
        Arc::clone(host),
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(vec![0u32; 1]),
            Arc::new(vec![0u32; 1]),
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
            GraphicsVariantCache::new(),
            None,
        ),
    )
}

fn make_simple_compute_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: gantry_host_api::RootSignatureId,
) -> ComPtr<ID3D12PipelineState> {
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let cs = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .expect("compute pipeline");
    new_compute_pipeline(Arc::clone(host), cs)
}

fn make_shader_visible_cbv_heap(
    host: &Arc<dyn HostGpu>,
    descriptors: &Arc<DescriptorRegistry>,
) -> (
    DescriptorHeapId,
    ComPtr<crate::heap::ID3D12DescriptorHeap>,
    crate::types::D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .expect("host descriptor heap");
    let (storage, _) = try_alloc_descriptor_heap_storage(8).expect("heap storage");
    let heap = new_descriptor_heap(
        Arc::clone(host),
        Arc::clone(descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Empty; 8],
    )
    .expect("descriptor heap");
    let table_gpu = encode_gpu_handle(heap.state.heap_id, 1);
    (host_heap, heap, table_gpu)
}

fn make_rtv_texture_and_heap(
    host: &Arc<dyn HostGpu>,
    descriptors: &Arc<DescriptorRegistry>,
    tracker: &UploadTracker,
) -> (
    ComPtr<crate::resource::ID3D12Resource>,
    ComPtr<crate::heap::ID3D12DescriptorHeap>,
    D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("render target texture");
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex_id, Format::R8G8B8A8Unorm))
        .expect("rtv");
    let res = new_resource(
        Arc::clone(host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        tracker,
    );
    let (storage, _) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
    let rtv_heap = new_descriptor_heap(
        Arc::clone(host),
        Arc::clone(descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Rtv {
            view,
            texture: tex_id,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };
    (res, rtv_heap, rtv)
}

#[test]
fn clear_state_preserves_recorded_work_and_resubmission_through_queue() {
    const PAGE_READWRITE: u32 = 0x04;
    const EXPECTED_OCCLUSION: u64 = 1_000_000;
    const SRC_WORD_0: u64 = 0xA5A5_A5A5_A5A5_A5A5;
    const SRC_WORD_1: u64 = 0x5A5A_5A5A_5A5A_5A5A;
    const BOP32_VAL: u32 = 0x1234_5678;
    const BOP64_VAL: u64 = 0x0123_4567_89AB_CDEF;

    // Declare guest backing memory BEFORE the command queue so `queue` drops (and joins its
    // completion worker thread) before `guest` is freed.
    let guest = Arc::new(GuestScratch {
        uma_src: [AtomicU64::new(SRC_WORD_0), AtomicU64::new(SRC_WORD_1)],
        uma_dst: [AtomicU64::new(0), AtomicU64::new(0)],
        bop32: AtomicU32::new(0),
        _pad: 0,
        bop64: AtomicU64::new(0),
    });
    let base_va = Arc::as_ptr(&guest) as usize;
    let byte_len = std::mem::size_of::<GuestScratch>();
    let uma_src_va = (base_va + offset_of!(GuestScratch, uma_src)) as u64;
    let uma_dst_va = (base_va + offset_of!(GuestScratch, uma_dst)) as u64;
    let bop32_va = (base_va + offset_of!(GuestScratch, bop32)) as u64;
    let bop64_va = (base_va + offset_of!(GuestScratch, bop64)) as u64;

    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if (base_va..base_va + byte_len).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: base_va,
                allocation_size: byte_len,
                region_base: base_va,
                region_size: byte_len,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(BoundedRangePinner {
        base: base_va,
        len: byte_len,
    });

    let mut raw_host = ReplayTestHost::new().with_dynamic_om_features();
    raw_host.features.descriptor_heap_roots = true;
    let raw_host = Arc::new(raw_host);
    let host: Arc<dyn HostGpu> = raw_host.clone();

    let descriptors = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = Arc::new(UploadTracker::default());
    let uma_importer = Arc::new(UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&addrs),
        Some(query),
        Some(pinner),
        true,
    ));

    let cl = new_xbox_command_list_with_uma(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(uma_importer),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let queue = new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host),
        Arc::clone(&tracker),
        Arc::clone(&descriptors),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..D3D12_COMMAND_QUEUE_DESC::default()
        },
        DeviceOrigin::Xbox,
    );
    let fence_id = host.create_fence(0).expect("fence");
    let fence = new_fence(Arc::clone(&host), fence_id, 0, None);

    let (rs_id, rs) = make_table_root_sig(&host);
    let gfx_pso = make_simple_graphics_pso(&host, rs_id);
    let (_host_heap, cbv_heap, table_gpu) = make_shader_visible_cbv_heap(&host, &descriptors);
    let (tex_res, _rtv_heap, rtv) = make_rtv_texture_and_heap(&host, &descriptors, &tracker);
    let (_qdev, occ_heap) =
        make_test_device_and_query_heap(Arc::clone(&host), D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2);

    let query_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .expect("query dst buffer");
    let query_dst = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(query_buf_id),
        D3D12_RESOURCE_DESC::buffer(64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Readback,
        0,
        &tracker,
    );

    let cl_ptr = cl.as_void_ptr();
    // SAFETY: `cl` is an Xbox-origin command list backed by `XBOX_CMDLIST_VTBL`.
    let xvt = unsafe { &*(cl.vtbl as *const ID3D12XboxGraphicsCommandListVtbl) };
    let viewport = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = D3D12_RECT {
        left: 0,
        top: 0,
        right: 16,
        bottom: 16,
    };
    let pre_barrier = D3D12_RESOURCE_BARRIER::transition(
        tex_res.as_void_ptr(),
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let heaps = [cbv_heap.as_void_ptr()];

    // Record texture barrier, open render pass with draw + descriptor table, UMA copy,
    // query resolve, and 32/64-bit bottom-of-pipe writes BEFORE ClearState.
    // SAFETY: All COM pointers, descriptors, barriers, and guest addresses are live.
    unsafe {
        (xvt.resource_barrier)(cl_ptr, 1, &pre_barrier);
        (xvt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.set_pipeline_state)(cl_ptr, gfx_pso.as_void_ptr());
        (xvt.om_set_render_targets)(cl_ptr, 1, &rtv, 0, std::ptr::null());
        (xvt.rs_set_viewports)(cl_ptr, 1, &viewport);
        (xvt.rs_set_scissor_rects)(cl_ptr, 1, &scissor);
        (xvt.set_graphics_root_descriptor_table)(cl_ptr, 0, table_gpu);
        (xvt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        assert_eq!(
            xbox_cmdlist_ext_slot_62(cl_ptr, uma_dst_va, uma_src_va, 16, 0),
            S_OK
        );
        (xvt.resolve_query_data)(
            cl_ptr,
            occ_heap.as_void_ptr(),
            D3D12_QUERY_TYPE_OCCLUSION,
            0,
            1,
            query_dst.as_void_ptr(),
            0,
        );
        assert_eq!(
            xbox_cmdlist_ext_slot_71(cl_ptr, bop32_va as usize, BOP32_VAL as usize, 0),
            S_OK
        );
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_ptr, bop64_va as usize, BOP64_VAL as usize, 0),
            S_OK
        );
    }
    assert!(
        cl.state.recording.lock().unwrap().in_pass,
        "draw should leave render pass open before ClearState"
    );

    // First ClearState closes the open render pass and resets binding state; a second consecutive
    // ClearState must be idempotent (no double EndRenderPass) and keep every recorded command.
    // SAFETY: Live open command list.
    unsafe {
        (xvt.clear_state)(cl_ptr, std::ptr::null_mut());
        (xvt.clear_state)(cl_ptr, std::ptr::null_mut());
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.in_pass);
        assert!(rec.bound_rtvs.is_empty());
        assert!(rec.viewports.is_empty());
        assert!(rec.scissors.is_empty());
        assert!(rec.graphics_pso.is_none());
        assert!(rec.descriptor_heaps.is_empty());
        let end_pass_ops = rec
            .segments
            .iter()
            .flat_map(|s| s.replay_ops.iter())
            .filter(|op| matches!(op, ReplayOp::EndRenderPass))
            .count();
        assert_eq!(
            end_pass_ops, 1,
            "two consecutive ClearState calls must emit EndRenderPass only once"
        );
        assert_eq!(rec.pending_texture_state_transitions.len(), 1);
        assert_eq!(rec.pending_bop_writes.len(), 2);
        assert_eq!(rec.pending_uma_copies.len(), 1);
        assert_eq!(rec.pending_query_resolves.len(), 1);
        assert_eq!(rec.bound_table_ranges.len(), 1);
    }

    // Re-bind fresh graphics state after ClearState, record a second pass + draw, and close.
    // SAFETY: All COM pointers and descriptors are live.
    unsafe {
        (xvt.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
        (xvt.set_pipeline_state)(cl_ptr, gfx_pso.as_void_ptr());
        (xvt.om_set_render_targets)(cl_ptr, 1, &rtv, 0, std::ptr::null());
        (xvt.rs_set_viewports)(cl_ptr, 1, &viewport);
        (xvt.rs_set_scissor_rects)(cl_ptr, 1, &scissor);
        (xvt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        assert_eq!((xvt.close)(cl_ptr), S_OK);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        let all_ops: Vec<&ReplayOp> = rec.segments.iter().flat_map(|s| &s.replay_ops).collect();
        assert_eq!(
            all_ops
                .iter()
                .filter(|op| matches!(op, ReplayOp::BeginRenderPass { .. }))
                .count(),
            2
        );
        assert_eq!(
            all_ops
                .iter()
                .filter(|op| matches!(op, ReplayOp::EndRenderPass))
                .count(),
            2
        );
        assert_eq!(
            all_ops
                .iter()
                .filter(|op| matches!(op, ReplayOp::Draw(_)))
                .count(),
            2
        );
    }

    let submit_and_wait = |signal_value: u64| {
        let lists = [cl_ptr];
        // SAFETY: `queue` is an Xbox-origin queue (slot 16 is `Signal`), `cl_ptr` is closed, and
        // `fence` is live.
        unsafe {
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
            assert_eq!(
                ((*queue.vtbl).get_timestamp_frequency.signal)(
                    queue.as_void_ptr(),
                    fence.as_void_ptr(),
                    signal_value,
                ),
                S_OK
            );
            assert_eq!(
                ((*fence.vtbl).set_event_on_completion)(
                    fence.as_void_ptr(),
                    signal_value,
                    std::ptr::null_mut(),
                ),
                S_OK
            );
        }
    };

    let read_query_u64 = || -> u64 {
        let mut mapped = host.map_buffer(query_buf_id, 0, 8).expect("map query dst");
        let mut bytes = [0u8; 8];
        mapped.read(0, &mut bytes).expect("read query dst");
        host.unmap_buffer(mapped);
        u64::from_le_bytes(bytes)
    };
    let clear_query_u64 = || {
        let mut mapped = host.map_buffer(query_buf_id, 0, 8).expect("map query dst");
        mapped.write(0, &[0u8; 8]).expect("zero query dst");
        host.unmap_buffer(mapped);
    };

    // Submission 1 (direct recorded segments). The pre-ClearState texture transition (Common ->
    // RenderTarget) has no post-ClearState override, so this fails if ClearState cleared
    // `pending_texture_state_transitions`.
    submit_and_wait(1);
    assert_eq!(
        tex_res.state.inner.current_texture_state(),
        ResourceState::RenderTarget
    );
    assert_eq!(guest.uma_dst[0].load(Ordering::Acquire), SRC_WORD_0);
    assert_eq!(guest.uma_dst[1].load(Ordering::Acquire), SRC_WORD_1);
    assert_eq!(guest.bop32.load(Ordering::Acquire), BOP32_VAL);
    assert_eq!(guest.bop64.load(Ordering::Acquire), BOP64_VAL);
    assert_eq!(read_query_u64(), EXPECTED_OCCLUSION);

    // Wipe destinations and tracked texture state, then resubmit the SAME closed command list
    // (exercises replay materialization + re-execution of pre-ClearState work).
    guest.uma_dst[0].store(0, Ordering::Release);
    guest.uma_dst[1].store(0, Ordering::Release);
    guest.bop32.store(0, Ordering::Release);
    guest.bop64.store(0, Ordering::Release);
    clear_query_u64();
    tex_res
        .state
        .inner
        .set_tracked_texture_state(ResourceState::Common);
    let created_before_resubmit = raw_host.created_count.load(Ordering::Relaxed);

    submit_and_wait(2);
    assert!(
        raw_host.created_count.load(Ordering::Relaxed) > created_before_resubmit,
        "second submission must materialize a replay command list"
    );
    assert_eq!(
        tex_res.state.inner.current_texture_state(),
        ResourceState::RenderTarget
    );
    assert_eq!(guest.uma_dst[0].load(Ordering::Acquire), SRC_WORD_0);
    assert_eq!(guest.uma_dst[1].load(Ordering::Acquire), SRC_WORD_1);
    assert_eq!(guest.bop32.load(Ordering::Acquire), BOP32_VAL);
    assert_eq!(guest.bop64.load(Ordering::Acquire), BOP64_VAL);
    assert_eq!(read_query_u64(), EXPECTED_OCCLUSION);

    // Reset discards all recorded-command bookkeeping.
    // SAFETY: Live closed command list after GPU and completion worker quiesced.
    assert_eq!(
        unsafe { (xvt.reset)(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.pending_texture_state_transitions.is_empty());
        assert!(rec.pending_bop_writes.is_empty());
        assert!(rec.pending_uma_copies.is_empty());
        assert!(rec.pending_query_resolves.is_empty());
        assert!(rec.bound_table_ranges.is_empty());
    }
}

#[test]
fn clear_state_clears_viewports_scissors_and_bound_skip_identities_while_keeping_pending_skips() {
    let raw_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let (rs_id, _rs) = make_table_root_sig(&host);
    let cs_pso = make_simple_compute_pso(&host, rs_id);
    let gfx_pso = make_simple_graphics_pso(&host, rs_id);
    cs_pso.state.set_identity(Arc::new(PipelineIdentity {
        hash: [0x11; 32],
        stages: Vec::new(),
    }));
    gfx_pso.state.set_identity(Arc::new(PipelineIdentity {
        hash: [0x22; 32],
        stages: Vec::new(),
    }));

    let viewport = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 32.0,
        height: 32.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = D3D12_RECT {
        left: 0,
        top: 0,
        right: 32,
        bottom: 32,
    };
    // SAFETY: Live command list, PSOs, viewport, and scissor pointers.
    unsafe {
        cmd_rs_set_viewports(cl_ptr, 1, &viewport);
        cmd_rs_set_scissor_rects(cl_ptr, 1, &scissor);
        cmd_set_pipeline_state(cl_ptr, cs_pso.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, gfx_pso.as_void_ptr());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.viewports.len(), 1);
        assert_eq!(rec.scissors.len(), 1);
        assert!(rec.skips.compute.is_some());
        assert!(rec.skips.graphics.is_some());
        rec.skips.add(0, ListPosition::default);
    }

    // ClearState must clear viewports, scissors, and bound pipeline skip identities while keeping
    // already-recorded pending skips.
    // SAFETY: Live open command list.
    unsafe { cmd_clear_state(cl_ptr, std::ptr::null_mut()) };
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert!(rec.viewports.is_empty());
        assert!(rec.scissors.is_empty());
        assert!(rec.skips.compute.is_none());
        assert!(rec.skips.graphics.is_none());
        assert_eq!(rec.skips.pending.len(), 1);

        // Switching to a fresh Graphics segment must not replay cleared viewports or scissors.
        let _ = rec.ensure_segment_kind(&*host, CommandListKind::Compute);
        let gfx_seg = rec
            .ensure_segment_kind(&*host, CommandListKind::Graphics)
            .expect("fresh graphics segment");
        let ops = raw_host
            .ops
            .lock()
            .unwrap()
            .get(&gfx_seg)
            .cloned()
            .unwrap_or_default();
        assert!(!ops.contains(&"set_viewports"));
        assert!(!ops.contains(&"set_scissors"));
    }

    // Rebinding only a graphics PSO without RTV/DSV or new viewport/scissor must fail closed on
    // `BeginRenderPass` instead of deriving a render area from stale pre-ClearState rects.
    // SAFETY: Live command list and graphics PSO.
    unsafe {
        cmd_set_pipeline_state(cl_ptr, gfx_pso.as_void_ptr());
        cmd_draw_instanced(cl_ptr, 3, 1, 0, 0);
    }
    assert_eq!(cl.state.last_recorded_error_op(), Some("BeginRenderPass"));
}

#[test]
fn clear_state_rejects_bundle_and_ignores_closed_and_copy_lists() {
    let raw_host = Arc::new(ReplayTestHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let (rs_id, _rs) = make_table_root_sig(&host);
    let cs_pso = make_simple_compute_pso(&host, rs_id);
    let viewport = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };

    // 1. Bundle: ClearState is invalid, leaves state untouched, and causes Close -> E_FAIL.
    let bundle = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_BUNDLE,
        std::ptr::null_mut(),
    )
    .expect("bundle cmdlist");
    // SAFETY: Live bundle command list, viewport, and PSO.
    unsafe {
        cmd_rs_set_viewports(bundle.as_void_ptr(), 1, &viewport);
        cmd_clear_state(bundle.as_void_ptr(), cs_pso.as_void_ptr());
    }
    {
        let rec = bundle.state.recording.lock().unwrap();
        assert_eq!(rec.viewports.len(), 1);
        assert!(rec.compute_pso.is_none());
        assert_eq!(rec.last_error_op, Some("ClearState"));
    }
    // SAFETY: Live open bundle command list.
    assert_eq!(unsafe { cmd_close(bundle.as_void_ptr()) }, E_FAIL);
    // Reset clears the latched error so the bundle can be reused cleanly.
    // SAFETY: Live closed bundle command list.
    assert_eq!(
        unsafe {
            cmd_reset_inner(
                bundle.as_void_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );
    // SAFETY: Live open bundle command list.
    assert_eq!(unsafe { cmd_close(bundle.as_void_ptr()) }, S_OK);

    // 2. Closed direct list: ClearState is a no-op and must not mutate state or bind a PSO.
    let closed_cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    // SAFETY: Live command list and viewport.
    unsafe {
        cmd_rs_set_viewports(closed_cl.as_void_ptr(), 1, &viewport);
        assert_eq!(cmd_close(closed_cl.as_void_ptr()), S_OK);
    }
    // SAFETY: Offset `0x18` lies inside `CommandListState::inline_header_scratch: [AtomicU64; 256]`,
    // which begins at COM object offset `0x10` and is 8-byte aligned.
    let scratch_word =
        unsafe { &*((closed_cl.as_void_ptr().cast::<u8>().add(0x18)) as *const AtomicU64) };
    scratch_word.store(0x55AA_55AA, Ordering::Relaxed);
    // SAFETY: Live closed command list and PSO.
    unsafe { cmd_clear_state(closed_cl.as_void_ptr(), cs_pso.as_void_ptr()) };
    {
        let rec = closed_cl.state.recording.lock().unwrap();
        assert!(rec.closed);
        assert_eq!(rec.viewports.len(), 1);
        assert!(rec.compute_pso.is_none());
        assert!(rec.last_error.is_none());
    }
    assert_eq!(scratch_word.load(Ordering::Relaxed), 0x55AA_55AA);

    // 3. Copy list: ClearState is ignored and must not bind a pipeline or open a compute segment.
    let copy_cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COPY,
        std::ptr::null_mut(),
    )
    .expect("copy cmdlist");
    // SAFETY: Live copy command list and PSO.
    unsafe { cmd_clear_state(copy_cl.as_void_ptr(), cs_pso.as_void_ptr()) };
    {
        let rec = copy_cl.state.recording.lock().unwrap();
        assert!(rec.compute_pso.is_none());
        assert_eq!(rec.segments.len(), 1);
        assert_eq!(rec.segments[0].kind, CommandListKind::Copy);
    }
    // SAFETY: Live open copy command list.
    assert_eq!(unsafe { cmd_close(copy_cl.as_void_ptr()) }, S_OK);
}

#[test]
fn clear_state_reuses_shadow_safe_va_table_upload_while_repushing_root_constants() {
    let raw_host = Arc::new(ReplayTestHost::new().with_max_buffer_bytes(1024 * 1024));
    let host: Arc<dyn HostGpu> = raw_host.clone();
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
    let va_owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));
    va_owner.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let dev_va = 0x7000_0000u64;
    let dev_buf = host
        .create_buffer(
            &BufferDesc::new(
                65536,
                BufferUsage {
                    shader_read: true,
                    unordered_access: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("dev buffer");
    buffer_addrs.insert(dev_va, 65536, dev_buf);

    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
        ]))
        .expect("root sig");
    let root_params = vec![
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
    let rs = new_root_signature(Arc::clone(&host), rs_id, root_params.clone(), Vec::new());
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .expect("compute pso");
    let meta = ComputeSpirvMeta {
        uses_va_translated_bda: true,
        va_table_root_param: Some(1),
        uses_unguarded_psb_bitcast: false,
        uses_guarded_mutating_psb_bitcast: true,
        mutating_root_param_mask: 1u64 << 0,
        mutating_unknown_root: false,
        mutating_va_translated: true,
        ..Default::default()
    };
    let pso =
        new_compute_pipeline_with_root_params_and_meta(Arc::clone(&host), cs_id, root_params, meta);

    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        handle_reaper,
        Some(timeline),
        Some(va_owner),
        rt_control,
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    cl.state.set_shadow_arena(shadow_arena);

    // Dispatch 1 uploads the shadow-safe VA table and pushes its header root constants.
    // SAFETY: Live command list, root signature, PSO, and registered buffer VA.
    unsafe {
        cmd_set_compute_root_signature(cl.as_void_ptr(), rs.as_void_ptr());
        cmd_set_pipeline_state(cl.as_void_ptr(), pso.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    let bufs_after_first = raw_host.created_buffers.load(Ordering::Relaxed);
    let copies_after_first = raw_host.captured_buffer_copies.lock().unwrap().len();
    let consts_after_first = raw_host.root_constant_calls.lock().unwrap().len();
    assert_eq!(consts_after_first, 1);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.last_shadow_safe_va_table_binding.is_some());
        assert_eq!(rec.pending_va_table_uploads.len(), 1);
    }

    // ClearState(pso) resets binding state (including `bound_va_table_state`) and immediately
    // rebinds `pso`, while preserving `last_shadow_safe_va_table_binding`.
    // SAFETY: Live open command list and compute PSO.
    unsafe { cmd_clear_state(cl.as_void_ptr(), pso.as_void_ptr()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.last_shadow_safe_va_table_binding.is_some());
        assert!(rec.bound_va_table_state.is_none());
        assert!(rec.compute_pso.is_some());
    }

    // Dispatch 2 after ClearState with unchanged buffer/shadow generations must reuse the
    // already-uploaded shadow-safe VA table (0 extra buffer creates/copies) while re-pushing the
    // header root constants.
    // SAFETY: Live command list, root signature, and registered buffer VA.
    unsafe {
        cmd_set_compute_root_signature(cl.as_void_ptr(), rs.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(cl.as_void_ptr(), 0, dev_va);
        cmd_dispatch_inner(cl.as_void_ptr(), 1, 1, 1, None);
    }
    assert_eq!(
        raw_host.created_buffers.load(Ordering::Relaxed),
        bufs_after_first,
        "ClearState must not discard last_shadow_safe_va_table_binding and cause extra VA-table allocations"
    );
    assert_eq!(
        raw_host.captured_buffer_copies.lock().unwrap().len(),
        copies_after_first,
        "ClearState must not cause a duplicate shadow-safe VA-table copy"
    );
    assert_eq!(
        raw_host.root_constant_calls.lock().unwrap().len(),
        consts_after_first + 1,
        "ClearState must clear bound_va_table_state so post-ClearState dispatch re-pushes root constants"
    );
    assert_eq!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .pending_va_table_uploads
            .len(),
        1
    );
}

#[test]
fn clear_state_preserves_recorded_diagnostics_and_released_heap_frame_inspect_lookup() {
    let mut raw_host = ReplayTestHost::new();
    raw_host.features.descriptor_heap_roots = true;
    let raw_host = Arc::new(raw_host);
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let tracker = UploadTracker::default();

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let (rs_id, rs) = make_table_root_sig(&host);
    let gfx_pso = make_simple_graphics_pso(&host, rs_id);
    let (host_heap_id, cbv_heap, table_gpu) = make_shader_visible_cbv_heap(&host, &descriptors);
    let (tex_res, _rtv_heap, rtv) = make_rtv_texture_and_heap(&host, &descriptors, &tracker);
    let dummy_buf = host
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("dummy buffer");

    let viewport = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = D3D12_RECT {
        left: 0,
        top: 0,
        right: 16,
        bottom: 16,
    };
    let heaps = [cbv_heap.as_void_ptr()];
    // SAFETY: Live command list, heap, root signature, PSO, RTV, viewport, and scissor.
    unsafe {
        cmd_set_descriptor_heaps(cl_ptr, 1, heaps.as_ptr());
        cmd_set_graphics_root_signature(cl_ptr, rs.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, gfx_pso.as_void_ptr());
        cmd_om_set_render_targets(cl_ptr, 1, &rtv, 0, std::ptr::null());
        cmd_rs_set_viewports(cl_ptr, 1, &viewport);
        cmd_rs_set_scissor_rects(cl_ptr, 1, &scissor);
        cmd_set_graphics_root_descriptor_table(cl_ptr, 0, table_gpu);
        cmd_draw_instanced(cl_ptr, 3, 1, 0, 0);
    }

    // Populate recorded-command diagnostic state directly (so this test does not depend on
    // process-wide OnceLock env flags).
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.last_drawn_rtv0 = Some(Arc::downgrade(&tex_res.state.inner));
        rec.diag_psb_uma_admitted_in_list = true;
        rec.recorded_mutating_shadow_subranges
            .push(MutatingShadowSubrange {
                slab_id: dummy_buf,
                entry_id: 1,
                chunk_buffer_id: dummy_buf,
                slab_offset: 0,
                chunk_offset: 0,
                len: 64,
                allocation_len: 64,
            });
        rec.recorded_traversal_roots.push(0x4000_0000);
    }

    // Call ClearState, then release the CBV/SRV/UAV heap COM object so it leaves
    // `DescriptorRegistry`.
    // SAFETY: Live open command list.
    unsafe { cmd_clear_state(cl_ptr, std::ptr::null_mut()) };
    drop(cbv_heap);

    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.last_drawn_rtv0.is_some());
        assert!(rec.diag_psb_uma_admitted_in_list);
        assert_eq!(rec.recorded_mutating_shadow_subranges.len(), 1);
        assert_eq!(rec.recorded_traversal_roots, vec![0x4000_0000]);
    }
    let (_ops, _skips, heap_lookup) = cl.state.snapshot_for_frame_inspect();
    assert!(
        heap_lookup.contains_key(&host_heap_id),
        "released CBV_SRV_UAV heap referenced before ClearState must remain resolvable for frame_inspect"
    );

    // Reset clears all recorded-command diagnostics.
    // SAFETY: Live command list.
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    // SAFETY: Live closed command list.
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.last_drawn_rtv0.is_none());
        assert!(!rec.diag_psb_uma_admitted_in_list);
        assert!(rec.recorded_mutating_shadow_subranges.is_empty());
        assert!(rec.recorded_traversal_roots.is_empty());
    }
}
