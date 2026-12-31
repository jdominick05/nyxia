//! Unit tests for M8S (#171) command-list scalar pointer and clear rect-array validation.

use super::super::copy::{
    cmd_clear_depth_stencil_view, cmd_clear_render_target_view, cmd_copy_resource,
    cmd_copy_texture_region,
};
use super::super::draws::{
    cmd_ia_set_index_buffer, cmd_om_set_blend_factor, cmd_om_set_render_targets,
    cmd_rs_set_scissor_rects,
};
use super::super::replay_log::ReplayOpRef;
use super::super::roots::checked_ffi_slice_len;
use super::super::xbox_slots::xbox_cmdlist_ext_slot_85;
use super::super::{
    BufferAddressRegistry, D3D12_BOX, D3D12_INDEX_BUFFER_VIEW, D3D12_RECT,
    D3D12_TEXTURE_COPY_LOCATION, DescriptorRegistry, ID3D12GraphicsCommandList, cmd_close,
    ffi_read_aligned, ffi_read_opt_aligned, new_command_list, new_xbox_command_list,
};
use super::ReplayTestHost;
use crate::com::{ComPtr, S_OK};
use crate::heap::{CpuDescriptorSlot, HeapCpuBacking, OwnedHeapBacking, new_descriptor_heap};
use crate::resource::{ID3D12Resource, ResourceHandle, UploadTracker, new_resource};
use crate::types::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use gantry_host_api::command::{Extent3, Offset3, Rect, ScissorRect};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureAspect, TextureDesc,
    TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{HostGpu, TextureViewId};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::{Arc, RwLock};

type RtvAndDsv = (
    ComPtr<crate::heap::ID3D12DescriptorHeap>,
    D3D12_CPU_DESCRIPTOR_HANDLE,
    TextureViewId,
    ComPtr<crate::heap::ID3D12DescriptorHeap>,
    D3D12_CPU_DESCRIPTOR_HANDLE,
);

fn create_rtv_and_dsv(
    host_dyn: &Arc<dyn HostGpu>,
    descriptors: &Arc<DescriptorRegistry>,
) -> RtvAndDsv {
    create_rtv_and_dsv_of(host_dyn, descriptors, 8)
}

/// A colour target of 8 by 8 texels and a square depth buffer of `depth_size`.
fn create_rtv_and_dsv_of(
    host_dyn: &Arc<dyn HostGpu>,
    descriptors: &Arc<DescriptorRegistry>,
    depth_size: u32,
) -> RtvAndDsv {
    let rt_tex = host_dyn
        .create_texture(
            &TextureDesc::texture_2d(
                8,
                8,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(ResourceState::RenderTarget),
        )
        .expect("rt tex");
    let rt_view = host_dyn
        .create_texture_view(&TextureViewDesc::level_zero(rt_tex, Format::R8G8B8A8Unorm))
        .expect("rt view");
    let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("rtv storage");
    let rtv_heap = new_descriptor_heap(
        Arc::clone(host_dyn),
        Arc::clone(descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(rtv_storage)),
        vec![CpuDescriptorSlot::Rtv {
            view: rt_view,
            texture: rt_tex,
            format: Format::R8G8B8A8Unorm,
            width: 8,
            height: 8,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };

    let ds_tex = host_dyn
        .create_texture(
            &TextureDesc::texture_2d(
                depth_size,
                depth_size,
                Format::D32Float,
                TextureUsage {
                    depth_stencil: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(ResourceState::DepthStencilWrite),
        )
        .expect("ds tex");
    let ds_view = host_dyn
        .create_texture_view(&TextureViewDesc {
            texture: ds_tex,
            dimension: TextureViewDimension::D2,
            format: Format::D32Float,
            aspect: TextureAspect::Depth,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("ds view");
    let (dsv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("dsv storage");
    let dsv_heap = new_descriptor_heap(
        Arc::clone(host_dyn),
        Arc::clone(descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(dsv_storage)),
        vec![CpuDescriptorSlot::Dsv {
            view: ds_view,
            texture: ds_tex,
            format: Format::D32Float,
            mip: 0,
            base_layer: 0,
            layer_count: 1,
            res_dxgi_fmt: DXGI_FORMAT_D32_FLOAT,
            res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        }],
    )
    .expect("dsv heap");
    let dsv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: dsv_heap.state.entry.cpu_base(),
    };
    (rtv_heap, rtv_cpu, rt_view, dsv_heap, dsv_cpu)
}

#[test]
fn a_depth_buffer_smaller_than_the_colour_target_does_not_fail_the_list() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    for (depth_size, area) in [
        (4, Some(Rect::new(0, 0, 4, 4))),
        (8, None),
        (16, Some(Rect::new(0, 0, 8, 8))),
    ] {
        let (_rtv_heap, rtv, _, _dsv_heap, dsv) =
            create_rtv_and_dsv_of(&host_dyn, &descriptors, depth_size);
        let cl = new_command_list(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("command list");
        let rect = |left, top, right, bottom| D3D12_RECT {
            left,
            top,
            right,
            bottom,
        };
        let whole = rect(0, 0, 8, 8);
        let scissor = |x, y, width, height| ScissorRect {
            x,
            y,
            width,
            height,
        };
        let nothing = scissor(-1, -1, 1, 1);
        // SAFETY: a live list, live descriptor handles and one rectangle.
        unsafe {
            cmd_om_set_render_targets(cl.as_void_ptr(), 1, &rtv, 0, &dsv);
            cmd_rs_set_scissor_rects(cl.as_void_ptr(), 1, &whole);
        }
        {
            let mut rec = cl.state.recording.lock().unwrap();
            assert_eq!(rec.bound_common_area, area);
            rec.ensure_pass_open(&*host_dyn).expect("open render pass");
        }
        // One in the corner that only the larger target has, and an empty one.
        let others = [rect(5, 5, 8, 8), rect(3, 3, 3, 3)];
        // SAFETY: as above.
        unsafe {
            cmd_rs_set_scissor_rects(cl.as_void_ptr(), 2, others.as_ptr());
        }
        let sent: Vec<Vec<ScissorRect>> = {
            let rec = cl.state.recording.lock().unwrap();
            let ops = rec.replay_log.segment_ops(0).expect("segment");
            ops.iter()
                .filter_map(|op| match op {
                    ReplayOpRef::SetScissors(scissors) => Some(scissors.to_vec()),
                    _ => None,
                })
                .collect()
        };
        let small = depth_size == 4;
        let size = if small { 4 } else { 8 };
        let corner = if small { nothing } else { scissor(5, 5, 3, 3) };
        // Before the pass, at its start, and in it.
        assert_eq!(
            sent[sent.len() - 2..],
            [vec![scissor(0, 0, size, size)], vec![corner, nothing]]
        );
        // SAFETY: as above.
        assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
    }
}

fn open_active_render_pass(
    cl: &ComPtr<ID3D12GraphicsCommandList>,
    host_dyn: &Arc<dyn HostGpu>,
    rt_view: TextureViewId,
) -> gantry_host_api::CommandListId {
    let mut rec = cl.state.recording.lock().unwrap();
    if rec.bound_rtvs.is_empty() {
        rec.bound_rtvs.push(rt_view);
    }
    let cmd = rec.ensure_pass_open(&**host_dyn).expect("open render pass");
    assert!(rec.in_pass, "render pass must be active");
    cmd
}

fn make_2d_texture_resource(
    host_dyn: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    usage: TextureUsage,
    state: ResourceState,
) -> ComPtr<ID3D12Resource> {
    let tex_id = host_dyn
        .create_texture(
            &TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, usage).starting_in(state),
        )
        .expect("create 2d texture");
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    new_resource(
        Arc::clone(host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        0,
        MemoryClass::Device,
        0,
        tracker,
    )
}

#[test]
fn a_copy_of_a_resource_onto_itself_does_nothing_and_does_not_fail_the_list() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let tracker = UploadTracker::default();
    let usage = TextureUsage {
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let texture = make_2d_texture_resource(&host_dyn, &tracker, usage, ResourceState::CopySource);
    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");
    let timeline = Arc::new(crate::resource::DeviceTimeline::new());
    cl.state.recording.lock().unwrap().device_timeline = Some(Arc::clone(&timeline));
    let (buffer, _) = super::indirect_tests::make_buffer_res(
        &host_dyn,
        256,
        MemoryClass::Device,
        false,
        0x5000_0000,
        &tracker,
    );
    for resource in [texture.as_void_ptr(), buffer.as_void_ptr()] {
        // SAFETY: a live list and a live resource.
        unsafe { cmd_copy_resource(cl.as_void_ptr(), resource, resource) };
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.replay_op_len(), 0);
        assert!(rec.recording_epoch.is_none());
    }
    // SAFETY: as above.
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
}

#[test]
fn ffi_scalar_and_rect_slice_helpers_validate_null_alignment_and_checked_overflow() {
    // `ffi_read_aligned`: null, misaligned sentinels, and misaligned readable buffers reject
    // without dereferencing; naturally aligned pointers copy once.
    assert!(unsafe { ffi_read_aligned(std::ptr::null::<[f32; 4]>()) }.is_none());
    assert!(unsafe { ffi_read_aligned(1usize as *const [f32; 4]) }.is_none());
    assert!(
        unsafe { ffi_read_aligned(0xDEAD_BEEFusize as *const D3D12_INDEX_BUFFER_VIEW) }.is_none()
    );
    assert!(unsafe { ffi_read_aligned(1usize as *const D3D12_TEXTURE_COPY_LOCATION) }.is_none());

    let mut guard = [0u64; 8];
    let misaligned_box = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_BOX;
    let sample_box = D3D12_BOX {
        left: 1,
        top: 2,
        front: 0,
        right: 5,
        bottom: 6,
        back: 1,
    };
    unsafe { std::ptr::write_unaligned(misaligned_box, sample_box) };
    assert_ne!((misaligned_box as usize) % align_of::<D3D12_BOX>(), 0);
    assert!(unsafe { ffi_read_aligned(misaligned_box as *const D3D12_BOX) }.is_none());
    assert!(unsafe { ffi_read_opt_aligned(misaligned_box as *const D3D12_BOX) }.is_none());
    assert_eq!(
        unsafe { ffi_read_opt_aligned(std::ptr::null::<D3D12_BOX>()) },
        Some(None)
    );
    assert_eq!(
        unsafe { ffi_read_opt_aligned(&sample_box as *const D3D12_BOX) },
        Some(Some(sample_box))
    );

    // Checked `D3D12_RECT` slice layout arithmetic rejects zero, overflow, and > `isize::MAX`.
    assert!(checked_ffi_slice_len::<D3D12_RECT>(0).is_none());
    assert_eq!(checked_ffi_slice_len::<D3D12_RECT>(1), Some(1));
    assert_eq!(checked_ffi_slice_len::<D3D12_RECT>(16), Some(16));
    assert!(checked_ffi_slice_len::<D3D12_RECT>(usize::MAX).is_none());
    let over_isize = (isize::MAX as usize) / size_of::<D3D12_RECT>() + 1;
    assert!(checked_ffi_slice_len::<D3D12_RECT>(over_isize).is_none());
}

#[test]
fn om_set_blend_factor_validates_alignment_preserves_state_and_handles_null_contract() {
    let host = Arc::new(ReplayTestHost::new().with_dynamic_om_features());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let (_rtv_heap, _rtv_cpu, rt_view, _dsv_heap, _dsv_cpu) =
        create_rtv_and_dsv(&host_dyn, &descriptors);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let initial = [0.25f32, 0.5, 0.75, 1.0];
    unsafe { cmd_om_set_blend_factor(cl_ptr, &initial) };
    let cmd = open_active_render_pass(&cl, &host_dyn, rt_view);
    let ops_before = host.ops_for(cmd);
    let replay_len_before = cl
        .state
        .recording
        .lock()
        .unwrap()
        .replay_log
        .segment_ops(0)
        .expect("segment 0")
        .len();

    // Unmapped misaligned sentinels and a misaligned readable buffer at byte offset +1 must be
    // whole-call no-ops preserving recorded blend factor, active render pass, and host call log.
    let mut guard = [0u64; 4];
    let misaligned_buf = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut [f32; 4];
    unsafe { std::ptr::write_unaligned(misaligned_buf, [0.9, 0.8, 0.7, 0.6]) };
    assert_ne!((misaligned_buf as usize) % align_of::<[f32; 4]>(), 0);

    unsafe {
        cmd_om_set_blend_factor(std::ptr::null_mut(), &initial);
        cmd_om_set_blend_factor(cl_ptr, 1usize as *const [f32; 4]);
        cmd_om_set_blend_factor(cl_ptr, 0xDEAD_BEEFusize as *const [f32; 4]);
        cmd_om_set_blend_factor(cl_ptr, misaligned_buf as *const [f32; 4]);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.blend_factor, Some(initial));
        assert!(rec.in_pass, "active render pass must remain open");
        assert!(rec.last_error.is_none());
        assert_eq!(
            rec.replay_log.segment_ops(0).expect("segment 0").len(),
            replay_len_before
        );
    }
    assert_eq!(host.ops_for(cmd), ops_before);

    // Public D3D12 contract: `BlendFactor == NULL` is valid and stores `{ 1, 1, 1, 1 }`.
    unsafe { cmd_om_set_blend_factor(cl_ptr, std::ptr::null()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.blend_factor, Some([1.0; 4]));
        assert!(
            rec.in_pass,
            "null blend factor must not end active render pass"
        );
        assert!(rec.last_error.is_none());
    }
    let ops_after_null = host.ops_for(cmd);
    assert_eq!(ops_after_null.len(), ops_before.len() + 1);
    assert_eq!(ops_after_null.last().copied(), Some("set_blend_factor"));
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn ia_set_index_buffer_validates_alignment_size_preserves_state_and_null_unbinds() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let (_rtv_heap, _rtv_cpu, rt_view, _dsv_heap, _dsv_cpu) =
        create_rtv_and_dsv(&host_dyn, &descriptors);

    let buf_id = host_dyn
        .create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                index: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("index buffer");
    let gpu_va = 0x1000_0000u64;
    buffer_addrs.insert(gpu_va, 64, buf_id);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let valid_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: gpu_va,
        size_in_bytes: 32,
        format: DXGI_FORMAT_R16_UINT,
    };
    unsafe { cmd_ia_set_index_buffer(cl_ptr, &valid_view) };
    let expected_ib = cl
        .state
        .recording
        .lock()
        .unwrap()
        .index_buffer
        .expect("initial index buffer bound");

    let cmd = open_active_render_pass(&cl, &host_dyn, rt_view);
    let ops_before = host.ops_for(cmd);
    let replay_len_before = cl
        .state
        .recording
        .lock()
        .unwrap()
        .replay_log
        .segment_ops(0)
        .expect("segment 0")
        .len();

    // Prepare a misaligned readable stack buffer containing a valid view at byte offset +1.
    let mut guard = [0u64; 6];
    let misaligned_view =
        unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_INDEX_BUFFER_VIEW;
    let alt_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: gpu_va,
        size_in_bytes: 16,
        format: DXGI_FORMAT_R16_UINT,
    };
    unsafe { std::ptr::write_unaligned(misaligned_view, alt_view) };
    assert_ne!(
        (misaligned_view as usize) % align_of::<D3D12_INDEX_BUFFER_VIEW>(),
        0
    );

    let oversized_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: gpu_va,
        size_in_bytes: 128,
        format: DXGI_FORMAT_R16_UINT,
    };
    let bad_format_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: gpu_va,
        size_in_bytes: 16,
        format: DXGI_FORMAT_UNKNOWN,
    };

    unsafe {
        cmd_ia_set_index_buffer(std::ptr::null_mut(), &valid_view);
        cmd_ia_set_index_buffer(cl_ptr, 1usize as *const D3D12_INDEX_BUFFER_VIEW);
        cmd_ia_set_index_buffer(cl_ptr, 0xDEAD_BEEFusize as *const D3D12_INDEX_BUFFER_VIEW);
        cmd_ia_set_index_buffer(cl_ptr, misaligned_view as *const D3D12_INDEX_BUFFER_VIEW);
        cmd_ia_set_index_buffer(cl_ptr, &oversized_view);
        cmd_ia_set_index_buffer(cl_ptr, &bad_format_view);
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.index_buffer, Some(expected_ib));
        assert_eq!(rec.guest_index_buffer.map(|(_, v)| v), Some(valid_view));
        assert!(rec.in_pass, "active render pass must remain open");
        assert!(rec.last_error.is_none());
        assert_eq!(
            rec.replay_log.segment_ops(0).expect("segment 0").len(),
            replay_len_before
        );
    }
    assert_eq!(host.ops_for(cmd), ops_before);

    // Public D3D12 contract: `pView == NULL` unbinds the index buffer without ending the pass
    // or emitting a host call.
    unsafe { cmd_ia_set_index_buffer(cl_ptr, std::ptr::null()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(rec.index_buffer.is_none());
        assert!(rec.guest_index_buffer.is_none());
        assert!(rec.in_pass);
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.ops_for(cmd), ops_before);

    // Re-binding a valid aligned view afterward succeeds cleanly.
    unsafe { cmd_ia_set_index_buffer(cl_ptr, &alt_view) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.index_buffer.map(|v| v.size), Some(16));
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.ops_for(cmd).last().copied(), Some("set_index_buffer"));
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn clear_render_target_view_validates_rects_before_pass_end_and_preserves_null_zero() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let (_rtv_heap, rtv_cpu, rt_view, _dsv_heap, _dsv_cpu) =
        create_rtv_and_dsv(&host_dyn, &descriptors);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let cmd = open_active_render_pass(&cl, &host_dyn, rt_view);
    let ops_before = host.ops_for(cmd);
    let color = [0.25f32, 0.5, 0.75, 1.0];

    let mut rect_guard = [0u64; 6];
    let misaligned_rect = unsafe { (rect_guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_RECT;
    let valid_rect = D3D12_RECT {
        left: 0,
        top: 0,
        right: 4,
        bottom: 4,
    };
    unsafe { std::ptr::write_unaligned(misaligned_rect, valid_rect) };
    assert_ne!((misaligned_rect as usize) % align_of::<D3D12_RECT>(), 0);

    // Invalid rect arrays must reject as whole-call no-ops before handle resolution, color read,
    // `end_pass_if_active`, or host clear calls.
    unsafe {
        cmd_clear_render_target_view(cl_ptr, rtv_cpu, &color, 1, std::ptr::null());
        cmd_clear_render_target_view(cl_ptr, rtv_cpu, &color, 1, 1usize as *const D3D12_RECT);
        cmd_clear_render_target_view(
            cl_ptr,
            rtv_cpu,
            &color,
            u32::MAX,
            0xDEAD_BEEFusize as *const D3D12_RECT,
        );
        cmd_clear_render_target_view(
            cl_ptr,
            rtv_cpu,
            &color,
            1,
            misaligned_rect as *const D3D12_RECT,
        );
        // Unmapped color pointer paired with invalid rects proves rect validation runs before
        // `read_unaligned(color_rgba)`.
        cmd_clear_render_target_view(
            cl_ptr,
            rtv_cpu,
            1usize as *const [f32; 4],
            1,
            std::ptr::null(),
        );
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(
            rec.in_pass,
            "invalid rects must preserve active render pass"
        );
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.ops_for(cmd), ops_before);

    // Valid regression 1: `NumRects == 0` with `pRects == NULL` executes full clear.
    unsafe { cmd_clear_render_target_view(cl_ptr, rtv_cpu, &color, 0, std::ptr::null()) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.in_pass);
        assert!(rec.last_error.is_none());
    }
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_render_target")
            .count(),
        1
    );

    // Valid regression 2: `NumRects == 0` ignores non-null/misaligned `pRects`.
    let _ = open_active_render_pass(&cl, &host_dyn, rt_view);
    unsafe {
        cmd_clear_render_target_view(cl_ptr, rtv_cpu, &color, 0, 1usize as *const D3D12_RECT);
    }
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_render_target")
            .count(),
        2
    );

    // Valid regression 3: `NumRects > 0` with an aligned partial rect clears only that rectangle
    // via a render pass (`LoadOp::Clear`, `area: Some(...)`) without calling full-view
    // `clear_render_target`.
    let _ = open_active_render_pass(&cl, &host_dyn, rt_view);
    let passes_before = host
        .ops_for(cmd)
        .iter()
        .filter(|&&op| op == "begin_render_pass")
        .count();
    unsafe { cmd_clear_render_target_view(cl_ptr, rtv_cpu, &color, 1, &valid_rect) };
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_render_target")
            .count(),
        2
    );
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "begin_render_pass")
            .count(),
        passes_before + 1
    );
    assert!(
        !cl.state.recording.lock().unwrap().in_pass,
        "partial rect clear must close its temporary clear pass"
    );

    // Full-covering rect collapses back to direct `clear_render_target`.
    let full_rect = D3D12_RECT {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    };
    unsafe { cmd_clear_render_target_view(cl_ptr, rtv_cpu, &color, 1, &full_rect) };
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_render_target")
            .count(),
        3
    );
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn clear_depth_stencil_view_validates_rects_before_pass_end_and_preserves_null_zero() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let (_rtv_heap, _rtv_cpu, rt_view, _dsv_heap, dsv_cpu) =
        create_rtv_and_dsv(&host_dyn, &descriptors);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let cmd = open_active_render_pass(&cl, &host_dyn, rt_view);
    let ops_before = host.ops_for(cmd);

    let mut rect_guard = [0u64; 6];
    let misaligned_rect = unsafe { (rect_guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_RECT;
    let valid_rect = D3D12_RECT {
        left: 0,
        top: 0,
        right: 4,
        bottom: 4,
    };
    unsafe { std::ptr::write_unaligned(misaligned_rect, valid_rect) };
    assert_ne!((misaligned_rect as usize) % align_of::<D3D12_RECT>(), 0);

    unsafe {
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            1,
            std::ptr::null(),
        );
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            1,
            1usize as *const D3D12_RECT,
        );
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            u32::MAX,
            0xDEAD_BEEFusize as *const D3D12_RECT,
        );
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            1,
            misaligned_rect as *const D3D12_RECT,
        );
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(
            rec.in_pass,
            "invalid rects must preserve active render pass"
        );
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.ops_for(cmd), ops_before);

    // Valid regression 1: `NumRects == 0` with `pRects == NULL` performs full clear.
    unsafe {
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.in_pass);
        assert!(rec.last_error.is_none());
    }
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_depth_stencil")
            .count(),
        1
    );

    // Valid regression 2: `NumRects == 0` ignores non-null/misaligned `pRects`.
    let _ = open_active_render_pass(&cl, &host_dyn, rt_view);
    unsafe {
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            0.5,
            0,
            0,
            1usize as *const D3D12_RECT,
        );
    }
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_depth_stencil")
            .count(),
        2
    );

    // Valid regression 3: `NumRects > 0` with an aligned partial rect clears only that rectangle
    // via a render pass (`LoadOp::Clear`, `area: Some(...)`) instead of full-view
    // `clear_depth_stencil`.
    let _ = open_active_render_pass(&cl, &host_dyn, rt_view);
    let passes_before = host
        .ops_for(cmd)
        .iter()
        .filter(|&&op| op == "begin_render_pass")
        .count();
    unsafe {
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            0.25,
            0,
            1,
            &valid_rect,
        );
    }
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_depth_stencil")
            .count(),
        2
    );
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "begin_render_pass")
            .count(),
        passes_before + 1
    );
    assert!(
        !cl.state.recording.lock().unwrap().in_pass,
        "partial rect DSV clear must close its temporary clear pass"
    );

    // Full-covering rect collapses back to direct `clear_depth_stencil`.
    let full_rect = D3D12_RECT {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    };
    unsafe {
        cmd_clear_depth_stencil_view(
            cl_ptr,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            0.25,
            0,
            1,
            &full_rect,
        );
    }
    assert_eq!(
        host.ops_for(cmd)
            .iter()
            .filter(|&&op| op == "clear_depth_stencil")
            .count(),
        3
    );
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn copy_texture_region_validates_pointers_before_pass_end_and_preserves_null_src_box() {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let tracker = UploadTracker::default();
    let (_rtv_heap, _rtv_cpu, rt_view, _dsv_heap, _dsv_cpu) =
        create_rtv_and_dsv(&host_dyn, &descriptors);

    let src_res = make_2d_texture_resource(
        &host_dyn,
        &tracker,
        TextureUsage {
            copy_source: true,
            ..TextureUsage::NONE
        },
        ResourceState::CopySource,
    );
    let dst_res = make_2d_texture_resource(
        &host_dyn,
        &tracker,
        TextureUsage {
            copy_dest: true,
            ..TextureUsage::NONE
        },
        ResourceState::CopyDest,
    );
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(dst_res.as_void_ptr(), 0);
    let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(src_res.as_void_ptr(), 0);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let cmd = open_active_render_pass(&cl, &host_dyn, rt_view);
    let ops_before = host.ops_for(cmd);

    // Prepare misaligned readable buffers for `dst_loc`, `src_loc`, and `src_box`.
    let mut dst_guard = [0u64; 10];
    let misaligned_dst =
        unsafe { (dst_guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_TEXTURE_COPY_LOCATION;
    unsafe { std::ptr::write_unaligned(misaligned_dst, dst_loc) };
    assert_ne!(
        (misaligned_dst as usize) % align_of::<D3D12_TEXTURE_COPY_LOCATION>(),
        0
    );

    let mut src_guard = [0u64; 10];
    let misaligned_src =
        unsafe { (src_guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_TEXTURE_COPY_LOCATION;
    unsafe { std::ptr::write_unaligned(misaligned_src, src_loc) };

    let valid_box = D3D12_BOX {
        left: 1,
        top: 2,
        front: 0,
        right: 5,
        bottom: 6,
        back: 1,
    };
    let mut box_guard = [0u64; 6];
    let misaligned_box = unsafe { (box_guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_BOX;
    unsafe { std::ptr::write_unaligned(misaligned_box, valid_box) };
    assert_ne!((misaligned_box as usize) % align_of::<D3D12_BOX>(), 0);

    let bad_dst_res_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(1usize as *mut c_void, 0);
    let bad_src_res_loc =
        D3D12_TEXTURE_COPY_LOCATION::subresource(0xDEAD_BEEFusize as *mut c_void, 0);

    // Every invalid pointer combination must be a whole-call no-op before lock or
    // `end_pass_if_active` (specifically proving misaligned `src_box` does not end the pass).
    unsafe {
        cmd_copy_texture_region(
            std::ptr::null_mut(),
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            std::ptr::null(),
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            1usize as *const D3D12_TEXTURE_COPY_LOCATION,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            0xDEAD_BEEFusize as *const D3D12_TEXTURE_COPY_LOCATION,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            1usize as *const D3D12_BOX,
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            0xDEAD_BEEFusize as *const D3D12_BOX,
        );
        cmd_copy_texture_region(
            cl_ptr,
            misaligned_dst as *const D3D12_TEXTURE_COPY_LOCATION,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            misaligned_src as *const D3D12_TEXTURE_COPY_LOCATION,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            misaligned_box as *const D3D12_BOX,
        );
        cmd_copy_texture_region(
            cl_ptr,
            &bad_dst_res_loc,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
        );
        cmd_copy_texture_region(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            &bad_src_res_loc,
            std::ptr::null(),
        );
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(
            rec.in_pass,
            "invalid CopyTextureRegion pointers must not end active render pass"
        );
        assert!(rec.last_error.is_none());
    }
    assert_eq!(host.ops_for(cmd), ops_before);
    assert!(host.captured_texture_copies.lock().unwrap().is_empty());

    // Valid regression 1: `src_box == NULL` performs a whole-subresource copy (8x8x1).
    unsafe {
        cmd_copy_texture_region(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert!(!rec.in_pass);
        assert!(rec.last_error.is_none());
    }
    {
        let copies = host.captured_texture_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src.offset, Offset3::ZERO);
        assert_eq!(copies[0].dst.offset, Offset3::ZERO);
        assert_eq!(copies[0].extent, Extent3::new(8, 8, 1));
    }

    // Valid regression 2: aligned non-null `src_box` copies the requested sub-region.
    let _ = open_active_render_pass(&cl, &host_dyn, rt_view);
    unsafe {
        cmd_copy_texture_region(cl_ptr, &dst_loc, 2, 1, 0, &src_loc, &valid_box);
    }
    {
        let copies = host.captured_texture_copies.lock().unwrap();
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[1].src.offset, Offset3::new(1, 2, 0));
        assert_eq!(copies[1].dst.offset, Offset3::new(2, 1, 0));
        assert_eq!(copies[1].extent, Extent3::new(4, 4, 1));
    }
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);

    // Xbox `CopyTextureRegionX` (slot 85) delegates to `cmd_copy_texture_region` and inherits
    // the same validation before pass ending.
    let xcl = new_xbox_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let xcmd = open_active_render_pass(&xcl, &host_dyn, rt_view);
    let xops_before = host.ops_for(xcmd);
    unsafe {
        xbox_cmdlist_ext_slot_85(
            xcl.as_void_ptr(),
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            1usize as *const D3D12_BOX,
            0,
        );
    }
    assert!(xcl.state.recording.lock().unwrap().in_pass);
    assert_eq!(host.ops_for(xcmd), xops_before);
    assert_eq!(unsafe { cmd_close(xcl.as_void_ptr()) }, S_OK);
}
