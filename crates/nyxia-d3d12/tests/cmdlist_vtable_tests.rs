//! Clean-room synthetic tests for M8K: canonical public 60-slot
//! `ID3D12GraphicsCommandList` vtable prefix plus bounded nyxia-owned Xbox discovery tail
//! (slots 60..=255).

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use nyxia_d3d12::cmdlist::{
    BufferAddressRegistry, CommandListState, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandListVtbl, ID3D12XboxGraphicsCommandListVtbl, XBOX_CMDLIST_EXT_BASE_SLOT,
    XBOX_CMDLIST_EXT_SLOT_COUNT, XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT,
    XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT, XBOX_CMDLIST_TAIL_BASE_SLOT, XBOX_CMDLIST_TAIL_SLOT_COUNT,
    XboxCmdlistTailVtbl, XboxGraphicsCommandListExtensionFn, format_xbox_cmdlist_ext_slot_trace,
    format_xbox_cmdlist_pre_heaps_slot_trace, new_command_list, new_xbox_command_list,
};
use nyxia_d3d12::com::{
    ComImpl, ComPtr, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_LIST, IID_ID3D12DEVICE_CHILD, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12OBJECT, IID_IUNKNOWN, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::create_device;
use nyxia_d3d12::heap::DescriptorRegistry;
use nyxia_d3d12::trace::{
    GpuExecutionMilestonesSnapshot, format_hr, snapshot_gpu_execution_milestones,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RECT, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

/// Serializes exact-delta global milestone assertions against sibling tests in this binary that
/// exercise draw/dispatch/execute_indirect/close/reset paths.
static TELEMETRY_LOCK: RwLock<()> = RwLock::new(());

fn new_list(list_type: D3D12_COMMAND_LIST_TYPE) -> ComPtr<ID3D12GraphicsCommandList> {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    new_command_list(
        host,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        list_type,
        std::ptr::null_mut(),
    )
    .expect("create command list")
}

fn new_direct_list() -> ComPtr<ID3D12GraphicsCommandList> {
    new_list(D3D12_COMMAND_LIST_TYPE_DIRECT)
}

macro_rules! slot_fn {
    ($vtbl:expr, $slot:expr, $ty:ty) => {
        // SAFETY: Caller selects a parsed public/discovery slot and its exact Win64 signature.
        unsafe { std::mem::transmute::<usize, $ty>(*$vtbl.add($slot)) }
    };
}

#[test]
fn vtable_layout_matches_public_graphics_command_list_prefix() {
    assert_eq!(size_of::<ID3D12GraphicsCommandListVtbl>(), 2048);
    assert_eq!(align_of::<ID3D12GraphicsCommandListVtbl>(), 8);
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, xbox_discovery),
        480
    );
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT, 60);
    assert_eq!(XBOX_CMDLIST_EXT_SLOT_COUNT, 196);
    assert_eq!(
        size_of::<[XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT]>(),
        1568
    );

    assert_eq!(offset_of!(ID3D12GraphicsCommandListVtbl, unknown), 0);
    assert_eq!(offset_of!(IUnknownVtbl, query_interface), 0);
    assert_eq!(offset_of!(IUnknownVtbl, add_ref), 8);
    assert_eq!(offset_of!(IUnknownVtbl, release), 16);

    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };

    assert_eq!(
        unsafe { *vtbl.add(0) },
        dvt.unknown.query_interface as usize
    );
    assert_eq!(unsafe { *vtbl.add(1) }, dvt.unknown.add_ref as usize);
    assert_eq!(unsafe { *vtbl.add(2) }, dvt.unknown.release as usize);

    macro_rules! assert_public_field {
        ($slot:expr, $field:ident) => {
            assert_eq!(
                offset_of!(ID3D12GraphicsCommandListVtbl, $field),
                $slot * 8,
                concat!(
                    stringify!($field),
                    " offset must match canonical public slot ",
                    stringify!($slot)
                )
            );
            assert_eq!(
                unsafe { *vtbl.add($slot) },
                dvt.$field as usize,
                concat!(
                    stringify!($field),
                    " raw slot pointer must match canonical public slot ",
                    stringify!($slot)
                )
            );
        };
    }

    assert_public_field!(3, get_private_data);
    assert_public_field!(4, set_private_data);
    assert_public_field!(5, set_private_data_interface);
    assert_public_field!(6, set_name);
    assert_public_field!(7, get_device);
    assert_public_field!(8, get_type);
    assert_public_field!(9, close);
    assert_public_field!(10, reset);
    assert_public_field!(11, clear_state);
    assert_public_field!(12, draw_instanced);
    assert_public_field!(13, draw_indexed_instanced);
    assert_public_field!(14, dispatch);
    assert_public_field!(15, copy_buffer_region);
    assert_public_field!(16, copy_texture_region);
    assert_public_field!(17, copy_resource);
    assert_public_field!(18, copy_tiles);
    assert_public_field!(19, resolve_subresource);
    assert_public_field!(20, ia_set_primitive_topology);
    assert_public_field!(21, rs_set_viewports);
    assert_public_field!(22, rs_set_scissor_rects);
    assert_public_field!(23, om_set_blend_factor);
    assert_public_field!(24, om_set_stencil_ref);
    assert_public_field!(25, set_pipeline_state);
    assert_public_field!(26, resource_barrier);
    assert_public_field!(27, execute_bundle);
    assert_public_field!(28, set_descriptor_heaps);
    assert_public_field!(29, set_compute_root_signature);
    assert_public_field!(30, set_graphics_root_signature);
    assert_public_field!(31, set_compute_root_descriptor_table);
    assert_public_field!(32, set_graphics_root_descriptor_table);
    assert_public_field!(33, set_compute_root_32bit_constant);
    assert_public_field!(34, set_graphics_root_32bit_constant);
    assert_public_field!(35, set_compute_root_32bit_constants);
    assert_public_field!(36, set_graphics_root_32bit_constants);
    assert_public_field!(37, set_compute_root_constant_buffer_view);
    assert_public_field!(38, set_graphics_root_constant_buffer_view);
    assert_public_field!(39, set_compute_root_shader_resource_view);
    assert_public_field!(40, set_graphics_root_shader_resource_view);
    assert_public_field!(41, set_compute_root_unordered_access_view);
    assert_public_field!(42, set_graphics_root_unordered_access_view);
    assert_public_field!(43, ia_set_index_buffer);
    assert_public_field!(44, ia_set_vertex_buffers);
    assert_public_field!(45, so_set_targets);
    assert_public_field!(46, om_set_render_targets);
    assert_public_field!(47, clear_depth_stencil_view);
    assert_public_field!(48, clear_render_target_view);
    assert_public_field!(49, clear_unordered_access_view_uint);
    assert_public_field!(50, clear_unordered_access_view_float);
    assert_public_field!(51, discard_resource);
    assert_public_field!(52, begin_query);
    assert_public_field!(53, end_query);
    assert_public_field!(54, resolve_query_data);
    assert_public_field!(55, set_predication);
    assert_public_field!(56, set_marker);
    assert_public_field!(57, begin_event);
    assert_public_field!(58, end_event);
    assert_public_field!(59, execute_indirect);

    for slot in 0..256 {
        assert_ne!(
            unsafe { *vtbl.add(slot) },
            0,
            "raw vtable slot {slot} must be non-null"
        );
    }

    // Optimized/release links may fold identical void no-op public stubs (ICF), so public
    // slots are validated by layout, field mapping, and behavior rather than unique addresses.
    let public: HashSet<usize> = (0..60).map(|slot| unsafe { *vtbl.add(slot) }).collect();
    let discovery: HashSet<usize> = (0..XBOX_CMDLIST_EXT_SLOT_COUNT)
        .map(|i| unsafe { *vtbl.add(XBOX_CMDLIST_EXT_BASE_SLOT as usize + i) })
        .collect();
    assert_eq!(discovery.len(), 196);
    assert!(!discovery.contains(&0));
    assert!(discovery.is_disjoint(&public));

    for i in 0..XBOX_CMDLIST_EXT_SLOT_COUNT {
        let slot = XBOX_CMDLIST_EXT_BASE_SLOT as usize + i;
        assert_eq!(
            unsafe { *vtbl.add(slot) },
            dvt.xbox_discovery[i] as usize,
            "discovery slot {slot} raw pointer must match xbox_discovery[{i}]"
        );
    }
}

#[test]
fn get_type_returns_recorded_command_list_type() {
    type GetTypeFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE);

    for ty in [
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_BUNDLE,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        D3D12_COMMAND_LIST_TYPE_COPY,
    ] {
        let cl = new_list(ty);
        let dvt = unsafe { &*cl.vtbl };
        let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
        let get_type_raw = slot_fn!(vtbl, 8usize, GetTypeFn);
        assert_eq!(unsafe { get_type_raw(cl.as_void_ptr()) }, ty);
        assert_eq!(unsafe { (dvt.get_type)(cl.as_void_ptr()) }, ty);
    }

    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let get_type_raw = slot_fn!(vtbl, 8usize, GetTypeFn);
    assert_eq!(unsafe { (dvt.get_type)(std::ptr::null_mut()) }, 0);
    assert_eq!(unsafe { get_type_raw(std::ptr::null_mut()) }, 0);
}

#[test]
fn base_object_and_device_child_slots_have_expected_safe_results() {
    type GetPrivateDataFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    );
    type SetPrivateDataFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    );
    type SetPrivateDataInterfaceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    );
    type SetNameFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT);
    type GetDeviceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    );

    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let list = cl.as_void_ptr();
    let this_sentinel = 0xDEAD_BEEFusize as *mut c_void;

    let get_private_data = slot_fn!(vtbl, 3usize, GetPrivateDataFn);
    for f in [dvt.get_private_data, get_private_data] {
        assert_eq!(
            unsafe {
                f(
                    list,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe {
                f(
                    this_sentinel,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
    }

    let set_private_data = slot_fn!(vtbl, 4usize, SetPrivateDataFn);
    for f in [dvt.set_private_data, set_private_data] {
        assert_eq!(
            unsafe { f(this_sentinel, std::ptr::null(), 0, std::ptr::null()) },
            S_OK
        );
        assert_eq!(
            unsafe { f(this_sentinel, std::ptr::null(), u32::MAX, std::ptr::null()) },
            S_OK
        );
    }

    let set_private_data_interface = slot_fn!(vtbl, 5usize, SetPrivateDataInterfaceFn);
    for f in [dvt.set_private_data_interface, set_private_data_interface] {
        assert_eq!(
            unsafe { f(this_sentinel, std::ptr::null(), std::ptr::null()) },
            S_OK
        );
    }

    let set_name = slot_fn!(vtbl, 6usize, SetNameFn);
    for f in [dvt.set_name, set_name] {
        assert_eq!(unsafe { f(this_sentinel, std::ptr::null()) }, S_OK);
    }

    // `GetDevice` reads the list: it is no stub. This list was made without a device.
    let get_device = slot_fn!(vtbl, 7usize, GetDeviceFn);
    for f in [dvt.get_device, get_device] {
        let mut ppv = 0x1234usize as *mut c_void;
        assert_eq!(unsafe { f(list, &IID_IUNKNOWN, &mut ppv) }, E_NOTIMPL);
        assert!(ppv.is_null());
        assert_eq!(unsafe { f(list, std::ptr::null(), &mut ppv) }, E_INVALIDARG);
        assert_eq!(
            unsafe { f(std::ptr::null_mut(), &IID_IUNKNOWN, &mut ppv) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { f(list, &IID_IUNKNOWN, std::ptr::null_mut()) },
            E_POINTER
        );
    }
}

#[test]
fn new_public_void_stubs_do_not_dereference_arguments() {
    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let list = cl.as_void_ptr();
    let this_sentinel = 0xDEAD_BEEFusize as *mut c_void;
    let ptr_sentinel = 0xFFFF_FFFFusize as *mut c_void;
    let cptr_sentinel = 0xFFFF_FFFFusize as *const c_void;

    // Slot 18: CopyTiles.
    type CopyTilesFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            *mut c_void,
            u64,
            u32,
        )
    );
    let copy_tiles = slot_fn!(vtbl, 18usize, CopyTilesFn);
    for f in [dvt.copy_tiles, copy_tiles] {
        unsafe {
            f(
                this_sentinel,
                ptr_sentinel,
                cptr_sentinel,
                cptr_sentinel,
                ptr_sentinel,
                u64::MAX,
                u32::MAX,
            );
            f(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                0,
            );
            f(
                list,
                ptr_sentinel,
                cptr_sentinel,
                cptr_sentinel,
                ptr_sentinel,
                u64::MAX,
                u32::MAX,
            );
            f(
                list,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                0,
            );
        }
    }

    // Slot 27: ExecuteBundle.
    type ExecuteBundleFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    let execute_bundle = slot_fn!(vtbl, 27usize, ExecuteBundleFn);
    for f in [dvt.execute_bundle, execute_bundle] {
        unsafe {
            f(this_sentinel, ptr_sentinel);
            f(std::ptr::null_mut(), std::ptr::null_mut());
            f(list, ptr_sentinel);
            f(list, std::ptr::null_mut());
        }
    }

    // Slot 45: SOSetTargets.
    type SoSetTargetsFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void));
    let so_set_targets = slot_fn!(vtbl, 45usize, SoSetTargetsFn);
    for f in [dvt.so_set_targets, so_set_targets] {
        unsafe {
            f(this_sentinel, u32::MAX, u32::MAX, cptr_sentinel);
            f(std::ptr::null_mut(), 0, 0, std::ptr::null());
            f(list, u32::MAX, u32::MAX, cptr_sentinel);
            f(list, 0, 0, std::ptr::null());
        }
    }

    // Slot 51: DiscardResource.
    type DiscardResourceFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void));
    let discard_resource = slot_fn!(vtbl, 51usize, DiscardResourceFn);
    for f in [dvt.discard_resource, discard_resource] {
        unsafe {
            f(this_sentinel, ptr_sentinel, cptr_sentinel);
            f(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null());
            f(list, ptr_sentinel, cptr_sentinel);
            f(list, std::ptr::null_mut(), std::ptr::null());
        }
    }

    // Slots 52 and 53: BeginQuery and EndQuery.
    type QueryFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32));
    let begin_query = slot_fn!(vtbl, 52usize, QueryFn);
    let end_query = slot_fn!(vtbl, 53usize, QueryFn);
    for f in [dvt.begin_query, begin_query] {
        unsafe {
            f(this_sentinel, ptr_sentinel, u32::MAX, u32::MAX);
            f(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0);
            f(list, ptr_sentinel, u32::MAX, u32::MAX);
            f(list, std::ptr::null_mut(), 0, 0);
        }
    }
    for f in [dvt.end_query, end_query] {
        unsafe {
            f(this_sentinel, ptr_sentinel, u32::MAX, u32::MAX);
            f(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0);
            f(list, ptr_sentinel, u32::MAX, u32::MAX);
            f(list, std::ptr::null_mut(), 0, 0);
        }
    }

    // Slot 54: ResolveQueryData.
    type ResolveQueryDataFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64)
    );
    let resolve_query_data = slot_fn!(vtbl, 54usize, ResolveQueryDataFn);
    for f in [dvt.resolve_query_data, resolve_query_data] {
        unsafe {
            f(
                this_sentinel,
                ptr_sentinel,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                ptr_sentinel,
                u64::MAX,
            );
            f(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0,
                0,
                std::ptr::null_mut(),
                0,
            );
            f(
                list,
                ptr_sentinel,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                ptr_sentinel,
                u64::MAX,
            );
            f(list, std::ptr::null_mut(), 0, 0, 0, std::ptr::null_mut(), 0);
        }
    }

    // Slot 55: SetPredication.
    type SetPredicationFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, u32));
    let set_predication = slot_fn!(vtbl, 55usize, SetPredicationFn);
    for f in [dvt.set_predication, set_predication] {
        unsafe {
            f(this_sentinel, ptr_sentinel, u64::MAX, u32::MAX);
            f(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0);
            f(list, ptr_sentinel, u64::MAX, u32::MAX);
            f(list, std::ptr::null_mut(), 0, 0);
        }
    }

    // Slots 56 and 57: SetMarker and BeginEvent.
    type MarkerFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32));
    let set_marker = slot_fn!(vtbl, 56usize, MarkerFn);
    let begin_event = slot_fn!(vtbl, 57usize, MarkerFn);
    for f in [dvt.set_marker, set_marker] {
        unsafe {
            f(this_sentinel, u32::MAX, cptr_sentinel, u32::MAX);
            f(std::ptr::null_mut(), 0, std::ptr::null(), 0);
            f(list, u32::MAX, cptr_sentinel, u32::MAX);
            f(list, 0, std::ptr::null(), 0);
        }
    }
    for f in [dvt.begin_event, begin_event] {
        unsafe {
            f(this_sentinel, u32::MAX, cptr_sentinel, u32::MAX);
            f(std::ptr::null_mut(), 0, std::ptr::null(), 0);
            f(list, u32::MAX, cptr_sentinel, u32::MAX);
            f(list, 0, std::ptr::null(), 0);
        }
    }

    // Slot 58: EndEvent.
    type EndEventFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    let end_event = slot_fn!(vtbl, 58usize, EndEventFn);
    for f in [dvt.end_event, end_event] {
        unsafe {
            f(this_sentinel);
            f(std::ptr::null_mut());
            f(list);
        }
    }

    // Slot 59: ExecuteIndirect.
    type ExecuteIndirectFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)
    );
    let execute_indirect = slot_fn!(vtbl, 59usize, ExecuteIndirectFn);
    for f in [dvt.execute_indirect, execute_indirect] {
        unsafe {
            f(
                this_sentinel,
                ptr_sentinel,
                u32::MAX,
                ptr_sentinel,
                u64::MAX,
                ptr_sentinel,
                u64::MAX,
            );
            f(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
            );
            f(
                list,
                ptr_sentinel,
                u32::MAX,
                ptr_sentinel,
                u64::MAX,
                ptr_sentinel,
                u64::MAX,
            );
            f(
                list,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
    }

    // No stub changed observable recording state on the valid direct list.
    assert_eq!(
        unsafe { (dvt.get_type)(list) },
        D3D12_COMMAND_LIST_TYPE_DIRECT
    );
    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);
}

#[test]
fn representative_existing_handlers_on_null_and_minimal_args() {
    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let list = cl.as_void_ptr();

    type CloseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT);
    type ResetFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
    );
    let close_raw = slot_fn!(vtbl, 9usize, CloseFn);
    let reset_raw = slot_fn!(vtbl, 10usize, ResetFn);

    assert_eq!(unsafe { (dvt.close)(std::ptr::null_mut()) }, E_INVALIDARG);
    assert_eq!(unsafe { close_raw(std::ptr::null_mut()) }, E_INVALIDARG);
    assert_eq!(
        unsafe {
            (dvt.reset)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            reset_raw(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );
    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);
    assert_eq!(unsafe { close_raw(list) }, E_INVALIDARG);
    assert_eq!(
        unsafe { (dvt.reset)(list, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(unsafe { close_raw(list) }, S_OK);

    type IaSetPrimitiveTopologyFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32));
    let ia_topology_raw = slot_fn!(vtbl, 20usize, IaSetPrimitiveTopologyFn);
    unsafe {
        ia_topology_raw(std::ptr::null_mut(), 0);
    }

    let zero_cpu = D3D12_CPU_DESCRIPTOR_HANDLE::default();
    let zero_gpu = D3D12_GPU_DESCRIPTOR_HANDLE::default();
    let null_this = std::ptr::null_mut();

    unsafe {
        (dvt.clear_state)(null_this, std::ptr::null_mut());
        (dvt.draw_instanced)(null_this, 0, 0, 0, 0);
        (dvt.draw_indexed_instanced)(null_this, 0, 0, 0, 0, 0);
        (dvt.dispatch)(null_this, 0, 0, 0);
        (dvt.copy_buffer_region)(
            null_this,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            0,
            0,
        );
        (dvt.copy_texture_region)(
            null_this,
            std::ptr::null(),
            0,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        (dvt.copy_resource)(null_this, std::ptr::null_mut(), std::ptr::null_mut());
        (dvt.ia_set_primitive_topology)(null_this, 0);
        (dvt.rs_set_viewports)(null_this, 0, std::ptr::null());
        (dvt.rs_set_scissor_rects)(null_this, 0, std::ptr::null());
        (dvt.om_set_blend_factor)(null_this, std::ptr::null());
        (dvt.om_set_stencil_ref)(null_this, 0);
        (dvt.set_pipeline_state)(null_this, std::ptr::null_mut());
        (dvt.resource_barrier)(null_this, 0, std::ptr::null());
        (dvt.set_descriptor_heaps)(null_this, 0, std::ptr::null());
        (dvt.set_compute_root_signature)(null_this, std::ptr::null_mut());
        (dvt.set_graphics_root_signature)(null_this, std::ptr::null_mut());
        (dvt.set_compute_root_descriptor_table)(null_this, 0, zero_gpu);
        (dvt.set_graphics_root_descriptor_table)(null_this, 0, zero_gpu);
        (dvt.set_compute_root_32bit_constant)(null_this, 0, 0, 0);
        (dvt.set_graphics_root_32bit_constant)(null_this, 0, 0, 0);
        (dvt.set_compute_root_32bit_constants)(null_this, 0, 0, std::ptr::null(), 0);
        (dvt.set_graphics_root_32bit_constants)(null_this, 0, 0, std::ptr::null(), 0);
        (dvt.set_compute_root_constant_buffer_view)(null_this, 0, 0);
        (dvt.set_graphics_root_constant_buffer_view)(null_this, 0, 0);
        (dvt.set_compute_root_shader_resource_view)(null_this, 0, 0);
        (dvt.set_graphics_root_shader_resource_view)(null_this, 0, 0);
        (dvt.set_compute_root_unordered_access_view)(null_this, 0, 0);
        (dvt.set_graphics_root_unordered_access_view)(null_this, 0, 0);
        (dvt.ia_set_index_buffer)(null_this, std::ptr::null());
        (dvt.ia_set_vertex_buffers)(null_this, 0, 0, std::ptr::null());
        (dvt.om_set_render_targets)(null_this, 0, std::ptr::null(), 0, std::ptr::null());
        (dvt.clear_depth_stencil_view)(null_this, zero_cpu, 0, 0.0, 0, 0, std::ptr::null());
        (dvt.clear_render_target_view)(null_this, zero_cpu, std::ptr::null(), 0, std::ptr::null());
    }

    unsafe {
        (dvt.rs_set_viewports)(list, 0, std::ptr::null());
        (dvt.rs_set_scissor_rects)(list, 0, std::ptr::null());
        (dvt.resource_barrier)(list, 0, std::ptr::null());
        (dvt.set_descriptor_heaps)(list, 0, std::ptr::null());
        (dvt.set_pipeline_state)(list, std::ptr::null_mut());
        (dvt.clear_render_target_view)(list, zero_cpu, std::ptr::null(), 0, std::ptr::null());
        (dvt.om_set_render_targets)(list, 0, std::ptr::null(), 0, std::ptr::null());
    }

    // Slots 19, 49, and 50: implemented handlers reject null, unregistered, and sentinel arguments
    // without dereferencing.
    let this_sentinel = 0xDEAD_BEEFusize as *mut c_void;
    let ptr_sentinel = 0xFFFF_FFFFusize as *mut c_void;
    let values_u32_sentinel = 0xFFFF_FFFFusize as *const [u32; 4];
    let values_f32_sentinel = 0xFFFF_FFFFusize as *const [f32; 4];
    let rect_sentinel = 0xFFFF_FFFFusize as *const D3D12_RECT;
    let gpu_sentinel = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: u64::MAX };
    let cpu_sentinel = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: usize::MAX };

    let cl2 = new_direct_list();
    let dvt2 = unsafe { &*cl2.vtbl };
    let vtbl2 = unsafe { *(cl2.as_void_ptr() as *const *const usize) };
    let list2 = cl2.as_void_ptr();

    type ResolveSubresourceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32)
    );
    let resolve_raw = slot_fn!(vtbl2, 19usize, ResolveSubresourceFn);
    for f in [dvt2.resolve_subresource, resolve_raw] {
        unsafe {
            f(
                this_sentinel,
                ptr_sentinel,
                u32::MAX,
                ptr_sentinel,
                u32::MAX,
                u32::MAX,
            );
            f(
                null_this,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
                0,
            );
            f(
                list2,
                ptr_sentinel,
                u32::MAX,
                ptr_sentinel,
                u32::MAX,
                u32::MAX,
            );
            f(list2, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0);
        }
    }

    type ClearUavUintFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [u32; 4],
            u32,
            *const D3D12_RECT,
        )
    );
    let clear_uav_uint_raw = slot_fn!(vtbl2, 49usize, ClearUavUintFn);
    for f in [dvt2.clear_unordered_access_view_uint, clear_uav_uint_raw] {
        unsafe {
            f(
                this_sentinel,
                gpu_sentinel,
                cpu_sentinel,
                ptr_sentinel,
                values_u32_sentinel,
                u32::MAX,
                rect_sentinel,
            );
            f(
                null_this,
                zero_gpu,
                zero_cpu,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            f(
                list2,
                gpu_sentinel,
                cpu_sentinel,
                ptr_sentinel,
                values_u32_sentinel,
                u32::MAX,
                rect_sentinel,
            );
            f(
                list2,
                zero_gpu,
                zero_cpu,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
    }

    type ClearUavFloatFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_GPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *mut c_void,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    );
    let clear_uav_float_raw = slot_fn!(vtbl2, 50usize, ClearUavFloatFn);
    for f in [dvt2.clear_unordered_access_view_float, clear_uav_float_raw] {
        unsafe {
            f(
                this_sentinel,
                gpu_sentinel,
                cpu_sentinel,
                ptr_sentinel,
                values_f32_sentinel,
                u32::MAX,
                rect_sentinel,
            );
            f(
                null_this,
                zero_gpu,
                zero_cpu,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            f(
                list2,
                gpu_sentinel,
                cpu_sentinel,
                ptr_sentinel,
                values_f32_sentinel,
                u32::MAX,
                rect_sentinel,
            );
            f(
                list2,
                zero_gpu,
                zero_cpu,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
    }
    assert_eq!(unsafe { (dvt2.close)(list2) }, S_OK);
}

#[test]
fn query_interface_supports_command_list_iids_and_rejects_unknown() {
    let expected_iids: &[GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12COMMAND_LIST,
        IID_ID3D12GRAPHICS_COMMAND_LIST,
    ];
    assert_eq!(<CommandListState as ComImpl>::IIDS, expected_iids);

    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let list = cl.as_void_ptr();
    assert_eq!(cl.ref_count(), 1);

    for iid in [
        IID_ID3D12GRAPHICS_COMMAND_LIST,
        IID_ID3D12COMMAND_LIST,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12OBJECT,
        IID_IUNKNOWN,
    ] {
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        let hr = unsafe { (dvt.unknown.query_interface)(list, &iid, &mut out) };
        assert_eq!(hr, S_OK, "QueryInterface failed for {iid:?}");
        assert_eq!(out, list);
        assert_eq!(cl.ref_count(), 2);
        let remaining = unsafe { (dvt.unknown.release)(out) };
        assert_eq!(remaining, 1);
        assert_eq!(cl.ref_count(), 1);
    }

    let unknown_guid = GUID::new(0x1111_2222, 0x3333, 0x4444, [0; 8]);
    let all_ff_guid = GUID::new(0xFFFF_FFFF, 0xFFFF, 0xFFFF, [0xFF; 8]);
    for bogus in [unknown_guid, all_ff_guid] {
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        let hr = unsafe { (dvt.unknown.query_interface)(list, &bogus, &mut out) };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(cl.ref_count(), 1);
    }

    assert_eq!(
        unsafe {
            (dvt.unknown.query_interface)(
                list,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );
    assert_eq!(cl.ref_count(), 1);
}

#[test]
fn xbox_discovery_region_is_safe_bounded_e_notimpl() {
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT, 60);
    assert_eq!(XBOX_CMDLIST_EXT_SLOT_COUNT, 196);
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, xbox_discovery),
        480
    );
    assert_eq!(
        size_of::<[XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT]>(),
        1568
    );

    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    // Identical public no-op stubs may be ICF-folded in release; do not require 60 unique
    // public addresses. Every public slot is still checked non-null and field-mapped above.
    let public: HashSet<usize> = (0..60).map(|slot| unsafe { *vtbl.add(slot) }).collect();

    type XboxSlotFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);
    let mut seen = HashSet::new();
    for i in 0..XBOX_CMDLIST_EXT_SLOT_COUNT {
        let slot = XBOX_CMDLIST_EXT_BASE_SLOT as usize + i;
        let raw = unsafe { *vtbl.add(slot) };
        assert_ne!(raw, 0, "discovery slot {slot} is null");
        assert_eq!(raw, dvt.xbox_discovery[i] as usize);
        assert!(
            seen.insert(raw),
            "discovery slot {slot} must be pairwise distinct"
        );
        assert!(
            !public.contains(&raw),
            "discovery slot {slot} must be disjoint from public slots"
        );
        if slot == 131 || slot == 132 || slot == 139 {
            // Slots 131/132/139 are observed console-origin handlers exercised by
            // cmdlist_ext_slots_tests.rs; remaining discovery slots stay generic E_NOTIMPL.
            continue;
        }
        let f = slot_fn!(vtbl, slot, XboxSlotFn);
        assert_eq!(
            unsafe {
                f(
                    0xDEAD_BEEFusize as *mut c_void,
                    usize::MAX,
                    usize::MAX - 1,
                    0x7FFF_FFFF_FFFF_FFFF,
                )
            },
            E_NOTIMPL
        );
        assert_eq!(unsafe { f(std::ptr::null_mut(), 0, 0, 0) }, E_NOTIMPL);
        assert_eq!(
            unsafe { (dvt.xbox_discovery[i])(std::ptr::null_mut(), 0, 0, 0) },
            E_NOTIMPL
        );
    }
    assert_eq!(seen.len(), 196);

    // Slots 140, 142, 144, and 255 are distinct non-null traced E_NOTIMPL stubs that safely
    // handle live, null, and bogus `this` pointers without dereferencing arguments.
    let mut tail_ptrs = HashSet::new();
    for slot in [140usize, 142, 144, 255] {
        let raw = unsafe { *vtbl.add(slot) };
        assert_ne!(raw, 0, "tail slot {slot} must be non-null");
        assert!(
            tail_ptrs.insert(raw),
            "tail slot {slot} must be distinct from other sampled tail slots"
        );
        let f = slot_fn!(vtbl, slot, XboxSlotFn);
        for this in [
            cl.as_void_ptr(),
            std::ptr::null_mut(),
            0xDEAD_BEEFusize as *mut c_void,
        ] {
            assert_eq!(
                unsafe { f(this, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
                E_NOTIMPL
            );
            assert_eq!(unsafe { f(this, 0, 0, 0) }, E_NOTIMPL);
        }
    }
    assert_eq!(tail_ptrs.len(), 4);

    // Repeated calls through slot 60 always return E_NOTIMPL; first-hit trace state never
    // changes stub return values.
    let slot60 = slot_fn!(vtbl, 60usize, XboxSlotFn);
    for _ in 0..3 {
        assert_eq!(
            unsafe {
                slot60(
                    0xDEAD_BEEFusize as *mut c_void,
                    usize::MAX,
                    usize::MAX - 1,
                    0x7FFF_FFFF_FFFF_FFFF,
                )
            },
            E_NOTIMPL
        );
        assert_eq!(unsafe { slot60(std::ptr::null_mut(), 0, 0, 0) }, E_NOTIMPL);
    }
}

#[test]
fn xbox_discovery_trace_formatter_is_bounded_and_pure() {
    let this = 0xDEAD_BEEFusize as *mut c_void;
    for slot in [59u32, 256, u32::MAX] {
        assert!(format_xbox_cmdlist_ext_slot_trace(slot, this, 0, 0, 0).is_none());
    }
    for slot in [60u32, 123, 138, 140, 142, 144, 255] {
        let first = format_xbox_cmdlist_ext_slot_trace(slot, this, 0x1234, 0x5678, 0x9abc)
            .unwrap_or_else(|| panic!("slot {slot} must format"));
        let second = format_xbox_cmdlist_ext_slot_trace(slot, this, 0x1234, 0x5678, 0x9abc)
            .unwrap_or_else(|| panic!("slot {slot} must format"));
        assert_eq!(first, second);
        assert!(first.contains(&format!("ID3D12GraphicsCommandList.ext_slot[{slot}]")));
        assert!(first.contains("(this=0xdeadbeef, a1=0x1234, a2=0x5678, a3=0x9abc)"));
        assert!(first.contains(&format!("hr={}", format_hr(E_NOTIMPL))));
        assert!(first.contains("0x80004001 (E_NOTIMPL)"));
    }
}

unsafe fn read_u64_unaligned(base: *const u8, offset: usize) -> u64 {
    // SAFETY: Caller ensures `base.add(offset)..base.add(offset + 8)` lies inside the live
    // inline-header scratch region (`+0x10..+0x810`).
    unsafe { std::ptr::read_unaligned(base.add(offset).cast::<u64>()) }
}

unsafe fn assert_inline_header_zeroed(base: *const u8) {
    assert_eq!(unsafe { read_u64_unaligned(base, 0x18) }, 0);
    assert_eq!(unsafe { read_u64_unaligned(base, 0x30) }, 0);
    for offset in (0x10usize..0x810).step_by(8) {
        assert_eq!(
            unsafe { read_u64_unaligned(base, offset) },
            0,
            "inline header scratch at +0x{offset:x} must be zero"
        );
    }
}

unsafe fn dirty_inline_header_region(base: *mut u8, seed: u8) {
    for (i, offset) in (0x18usize..0x20).enumerate() {
        unsafe { base.add(offset).write(seed.wrapping_add(i as u8) | 1) };
    }
    for (i, offset) in (0x30usize..0x38).enumerate() {
        unsafe {
            base.add(offset)
                .write(seed.wrapping_add(0x20 + i as u8) | 1)
        };
    }
    for (i, offset) in (0x140usize..0x148).enumerate() {
        unsafe {
            base.add(offset)
                .write(seed.wrapping_add(0x40 + i as u8) | 1)
        };
    }
    for (i, offset) in (0x544usize..0x564).enumerate() {
        unsafe {
            base.add(offset)
                .write(seed.wrapping_add(0x60 + i as u8) | 1)
        };
    }
}

#[test]
fn inline_header_scratchpad_layout_and_initial_zero_state() {
    assert_eq!(offset_of!(ID3D12GraphicsCommandList, vtbl), 0x00);
    assert_eq!(offset_of!(ID3D12GraphicsCommandList, state), 0x10);
    assert!(offset_of!(CommandListState, host) >= 0x800);

    for ty in [
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_BUNDLE,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        D3D12_COMMAND_LIST_TYPE_COPY,
    ] {
        let cl = new_list(ty);
        let base = cl.as_void_ptr().cast::<u8>();
        unsafe { assert_inline_header_zeroed(base) };
    }
}

#[test]
fn inline_header_scratch_writes_are_isolated_and_rezeroed_on_reset_and_clear_state() {
    type ResetXFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);

    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let list = cl.as_void_ptr();
    let base = list.cast::<u8>();
    let reset_x = slot_fn!(vtbl, 139usize, ResetXFn);
    let fake_allocator = 0x1000usize;
    let triangle_list_topology = 4u32;

    unsafe { assert_inline_header_zeroed(base) };

    // 1. Dirty scratch offsets, exercise command recording + Close, then Reset (slot 10).
    unsafe { dirty_inline_header_region(base, 0xA1) };
    assert_ne!(unsafe { read_u64_unaligned(base, 0x140) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x544) }, 0);
    unsafe { (dvt.ia_set_primitive_topology)(list, triangle_list_topology) };
    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);
    assert_eq!(
        unsafe { (dvt.reset)(list, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    unsafe { assert_inline_header_zeroed(base) };

    // 2. Dirty scratch offsets, exercise command recording + Close, then ResetX (slot 139).
    unsafe { dirty_inline_header_region(base, 0xB3) };
    assert_ne!(unsafe { read_u64_unaligned(base, 0x18) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x30) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x140) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x544) }, 0);
    unsafe { (dvt.ia_set_primitive_topology)(list, triangle_list_topology) };
    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);
    assert_eq!(unsafe { reset_x(list, fake_allocator, 0, 0) }, S_OK);
    unsafe { assert_inline_header_zeroed(base) };

    // 3. Dirty scratch offsets, exercise command recording, ClearState (slot 11), then Close.
    unsafe { dirty_inline_header_region(base, 0xC5) };
    assert_ne!(unsafe { read_u64_unaligned(base, 0x18) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x30) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x140) }, 0);
    assert_ne!(unsafe { read_u64_unaligned(base, 0x544) }, 0);
    unsafe { (dvt.ia_set_primitive_topology)(list, triangle_list_topology) };
    unsafe { (dvt.clear_state)(list, std::ptr::null_mut()) };
    unsafe { assert_inline_header_zeroed(base) };
    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);
}

#[derive(Default)]
struct TelemetryFaultHost {
    inner: MockHost,
    fail_draw: AtomicBool,
    fail_dispatch: AtomicBool,
    fail_begin_render_pass: AtomicBool,
    fail_create_cmdlist: AtomicBool,
    fail_begin_cmdlist: AtomicBool,
    fail_clear_rt: AtomicBool,
    fail_submit: AtomicBool,
}

impl HostGpu for TelemetryFaultHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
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
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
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
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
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
        if self.fail_create_cmdlist.load(Ordering::Acquire) {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        if self.fail_begin_cmdlist.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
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
        if self.fail_clear_rt.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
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
        if self.fail_begin_render_pass.load(Ordering::Acquire) {
            return Err(GpuError::InvalidArgument("pass_failed"));
        }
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
        _list: CommandListId,
        _pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        _list: CommandListId,
        _pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        Ok(())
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
    fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
        if self.fail_draw.load(Ordering::Acquire) {
            Err(GpuError::DeviceLost)
        } else {
            Ok(())
        }
    }
    fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
        if self.fail_draw.load(Ordering::Acquire) {
            Err(GpuError::DeviceLost)
        } else {
            Ok(())
        }
    }
    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        if self.fail_dispatch.load(Ordering::Acquire) {
            Err(GpuError::OutOfMemory)
        } else {
            Ok(())
        }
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
        if self.fail_submit.load(Ordering::Acquire) {
            return Err(GpuError::Unsupported("synthetic submit failure"));
        }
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
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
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

#[test]
fn cmdlist_telemetry_counts_attempted_rejected_succeeded_indirect_clear_and_lifecycle_errors() {
    let _telemetry_guard = TELEMETRY_LOCK.write().unwrap_or_else(|p| p.into_inner());

    let host = Arc::new(TelemetryFaultHost::default());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(host_dyn);
    let dev_vtbl = unsafe { &*dev.vtbl };

    // Create an RTV heap and render-target texture so OMSetRenderTargets and
    // ClearRenderTargetView hit their live host paths.
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut rtv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_descriptor_heap)(
                dev.as_void_ptr(),
                &heap_desc,
                &IID_ID3D12OBJECT,
                &mut rtv_heap,
            )
        },
        S_OK
    );
    let heap_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let tex_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 4,
        height: 4,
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
    let mut rt_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_committed_resource)(
                dev.as_void_ptr(),
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12OBJECT,
                &mut rt_tex,
            )
        },
        S_OK
    );
    let rtv_cpu = {
        let heap = rtv_heap.cast::<nyxia_d3d12::heap::ID3D12DescriptorHeap>();
        unsafe { ((*(*heap).vtbl).get_cpu_handle)(rtv_heap) }
    };
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dev_vtbl.create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_cpu);
    }

    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12OBJECT,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl = cl_ptr.cast::<ID3D12GraphicsCommandList>();
    let dvt = unsafe { &*(*cl).vtbl };
    let color = [0.2f32, 0.4, 0.6, 1.0];

    let cs_pso = nyxia_d3d12::pipeline::new_compute_pipeline(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        ComputePipelineId::new(9001, 1),
    );
    let gfx_pso = {
        use gantry_host_api::pipeline::{DepthState, PrimitiveTopology, RasterState};
        let mut variants = std::collections::HashMap::new();
        variants.insert(
            PrimitiveTopology::TriangleList,
            Arc::new(
                nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                    Arc::clone(&host) as Arc<dyn HostGpu>,
                    GraphicsPipelineId::new(9002, 1),
                ),
            ),
        );
        let tmpl = nyxia_d3d12::pipeline::GraphicsPipelineTemplate::new(
            RootSignatureId::new(1, 1),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
            None,
        );
        nyxia_d3d12::pipeline::new_graphics_pipeline(Arc::clone(&host) as Arc<dyn HostGpu>, tmpl)
    };

    let before = snapshot_gpu_execution_milestones();

    // 1. Null-this rejections for draw, draw_indexed, dispatch, close, reset.
    unsafe {
        (dvt.draw_instanced)(std::ptr::null_mut(), 3, 1, 0, 0);
        (dvt.draw_indexed_instanced)(std::ptr::null_mut(), 3, 1, 0, 0, 0);
        (dvt.dispatch)(std::ptr::null_mut(), 1, 1, 1);
        assert_eq!((dvt.close)(std::ptr::null_mut()), E_INVALIDARG);
        assert_eq!(
            (dvt.reset)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_INVALIDARG
        );
    }

    // 2. Succeeded draws (2) and succeeded ClearRenderTargetView (1).
    unsafe {
        (dvt.set_pipeline_state)(cl_ptr, gfx_pso.as_void_ptr());
        (dvt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
        (dvt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (dvt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
        (dvt.clear_render_target_view)(cl_ptr, rtv_cpu, &color, 0, std::ptr::null());
    }

    // 3. Invalid ClearRenderTargetView (null color) and host-failed clear do not increment.
    host.fail_clear_rt.store(true, Ordering::Release);
    unsafe {
        (dvt.clear_render_target_view)(cl_ptr, rtv_cpu, std::ptr::null(), 0, std::ptr::null());
        (dvt.clear_render_target_view)(cl_ptr, rtv_cpu, &color, 0, std::ptr::null());
    }
    host.fail_clear_rt.store(false, Ordering::Release);

    // 4. Reset clears last_error; test ensure_pass_open_failed for both draw variants.
    assert_eq!(unsafe { (dvt.close)(cl_ptr) }, E_FAIL); // from fail_clear_rt
    assert_eq!(unsafe { (dvt.close)(cl_ptr) }, E_INVALIDARG); // already_closed
    // Calls while closed increment attempted + rejected.
    unsafe {
        (dvt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (dvt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
        (dvt.dispatch)(cl_ptr, 1, 1, 1);
    }
    assert_eq!(
        unsafe { (dvt.reset)(cl_ptr, alloc, std::ptr::null_mut()) },
        S_OK
    );

    host.fail_begin_render_pass.store(true, Ordering::Release);
    unsafe {
        (dvt.set_pipeline_state)(cl_ptr, gfx_pso.as_void_ptr());
        (dvt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
        (dvt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (dvt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
    }
    host.fail_begin_render_pass.store(false, Ordering::Release);

    // 5. Host draw / draw_indexed errors.
    host.fail_draw.store(true, Ordering::Release);
    unsafe {
        (dvt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (dvt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
    }
    host.fail_draw.store(false, Ordering::Release);

    // 6. Dispatch: ensure_segment_failed (Copy -> Compute must allocate a fresh segment),
    // host error, and success (reusing cl_ptr's Direct segment).
    let mut copy_alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_COPY,
                &IID_ID3D12OBJECT,
                &mut copy_alloc,
            )
        },
        S_OK
    );
    let mut copy_cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_COPY,
                copy_alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut copy_cl_ptr,
            )
        },
        S_OK
    );
    let copy_dvt = unsafe { &*(*copy_cl_ptr.cast::<ID3D12GraphicsCommandList>()).vtbl };
    host.fail_create_cmdlist.store(true, Ordering::Release);
    unsafe {
        (copy_dvt.set_pipeline_state)(copy_cl_ptr, cs_pso.as_void_ptr());
        (copy_dvt.dispatch)(copy_cl_ptr, 1, 1, 1);
    }
    host.fail_create_cmdlist.store(false, Ordering::Release);
    unsafe {
        (copy_dvt.unknown.release)(copy_cl_ptr);
        let copy_alloc_vtbl = *copy_alloc.cast::<*const nyxia_d3d12::com::IUnknownVtbl>();
        ((*copy_alloc_vtbl).release)(copy_alloc);
    }

    unsafe { (dvt.set_pipeline_state)(cl_ptr, cs_pso.as_void_ptr()) };
    host.fail_dispatch.store(true, Ordering::Release);
    unsafe { (dvt.dispatch)(cl_ptr, 1, 1, 1) };
    host.fail_dispatch.store(false, Ordering::Release);

    unsafe { (dvt.dispatch)(cl_ptr, 1, 1, 1) };

    // 7. ExecuteIndirect calls (null and non-null sentinel count buffer, never dereferenced).
    unsafe {
        (dvt.execute_indirect)(
            cl_ptr,
            std::ptr::null_mut(),
            4,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            0,
        );
        (dvt.execute_indirect)(
            cl_ptr,
            0xDEADusize as *mut c_void,
            8,
            0xBEEFusize as *mut c_void,
            16,
            0xCAFEusize as *mut c_void,
            32,
        );
    }

    // Close fails due to prior errors, then Reset fails due to begin_command_list failure.
    assert_eq!(unsafe { (dvt.close)(cl_ptr) }, E_FAIL);
    host.fail_begin_cmdlist.store(true, Ordering::Release);
    assert_eq!(
        unsafe { (dvt.reset)(cl_ptr, alloc, std::ptr::null_mut()) },
        E_FAIL
    );
    host.fail_begin_cmdlist.store(false, Ordering::Release);

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(
        delta,
        GpuExecutionMilestonesSnapshot {
            successful_compute_psos: 0,
            successful_graphics_psos: 0,
            compute_dispatches: 1,
            draw_calls: 2,
            command_list_submissions: 0,
            completed_gpu_submissions: 0,
            presented_frames: 0,
            // null(2) + ok(2) + closed(2) + pass_fail(2) + host_err(2) = 10
            draw_calls_attempted: 10,
            // null(2) + closed(2) + pass_fail(2) + host_err(2) = 8
            draw_calls_rejected: 8,
            // null(1) + closed(1) + seg_fail(1) + host_err(1) + ok(1) = 5
            compute_dispatches_attempted: 5,
            // null(1) + closed(1) + seg_fail(1) + host_err(1) = 4
            compute_dispatches_rejected: 4,
            execute_indirect_calls: 2,
            render_target_clears: 1,
            // null(1) + fail_clear_rt(1) + already_closed(1) + final E_FAIL(1) = 4
            cmdlist_close_errors: 4,
            // null(1) + begin_failed(1) = 2
            cmdlist_reset_errors: 2,
            unavailable_psos_created: 0,
            unavailable_pso_draws_skipped: 0,
            unavailable_pso_dispatches_skipped: 0,
            inline_va_dispatches_skipped: 0,
            inline_va_draws_skipped: 0,
            unbounded_psb_bitcast_dispatches_skipped: 0,
            unbounded_psb_bitcast_draws_skipped: 0,
            null_root_views_bound: 0,
            null_root_views_dropped: 0,
            diag_psb_uma_admitted: 0,
            diag_psb_uma_rejected_unknown: 0,
            diag_psb_uma_gpu_faults: 0,
            diag_shadow_admitted: 0,
            diag_shadow_slabs_created: 0,
            diag_shadow_bytes_allocated: 0,
            diag_shadow_refreshes: 0,
            diag_shadow_overshoot_writes: 0,
            diag_shadow_initial_fill_submits: 0,
            diag_shadow_initial_fill_us_total: 0,
            diag_shadow_initial_fill_us_max: 0,
            diag_shadow_copy_src_shadow_hits: 0,
            diag_shadow_copy_src_guest_fallbacks: 0,
            diag_shadow_copy_hybrid_splits: 0,
            diag_shadow_submit_scan_scans: 0,
            diag_shadow_submit_scan_addresses_found: 0,
            diag_shadow_submit_scan_ranges_promoted: 0,
            diag_shadow_submit_scan_lists_replayed: 0,
            diag_shadow_submit_scan_still_zero: 0,
            diag_shadow_submit_scan_refusals: 0,
            diag_shadow_submit_scan_memory_refusals: 0,
            diag_shadow_submit_scan_stale_lists: 0,
            diag_shadow_submit_scan_records_dropped: 0,
            diag_shadow_submit_scan_failures: 0,
            diag_shadow_submit_scan_bytes_allocated: 0,
            diag_shadow_submit_scan_cpu_us: 0,
            rt_stage_gated_dispatches_skipped: 0,
            xbox_pre_heaps_slot_calls: [0; 5],
            root_constants_truncated: 0,
            root_constants_no_root_signature: 0,
            root_constants_no_parameter: 0,
            root_constants_parameter_size: 0,
            root_constants_empty: 0,
            root_constants_offset_past_end: 0,
            root_constants_null_source: 0,
            windows_execute_bundle_calls: 0,
            ia_vertex_buffer_unbind_unsupported: 0,
            sparse_render_target_unsupported: 0,
            copy_tiles_unsupported: 0,
            discard_resource_unsupported: 0,
            pso_stream_rejects: 0,
            pso_stream_rejects_mesh_stage: 0,
            pso_stream_rejects_mesh_only: 0,
            pso_stream_rejects_amp_mesh: 0,
            pso_stream_rejects_depth_bounds: 0,
            pso_stream_rejects_missing_ps: 0,
            pso_calls_graphics_desc: 0,
            pso_calls_compute_desc: 0,
            pso_calls_stream: 0,
            pso_calls_compute_x: 0,
            pso_calls_stream_x: 0,
            successful_mesh_psos: 0,
            mesh_pso_unique_ms_hashes: 0,
            mesh_pso_unique_as_hashes: 0,
            mesh_pso_binds: 0,
            mesh_draws_recorded: 0,
            mesh_draws_skipped: 0,
            // One graphics template and one compute PSO were bound (first-bind accounting).
            pso: nyxia_d3d12::trace::PsoLifecycleSnapshot {
                bound_unique: [1, 0, 1],
                // Gauges are preserved by `saturating_sub`, matching `demand_compile_us_max`.
                prewarm_worker_count: before.pso.prewarm_worker_count,
                prewarm_effective_limit: before.pso.prewarm_effective_limit,
                prewarm_cold_compute_mode: before.pso.prewarm_cold_compute_mode,
                ..Default::default()
            },
        }
    );

    // Release COM objects created through the device.
    unsafe {
        let release = |p: *mut c_void| {
            let vtbl = &*(*p.cast::<ID3D12GraphicsCommandList>()).vtbl;
            (vtbl.unknown.release)(p);
        };
        release(cl_ptr);
        release(alloc);
        release(rt_tex);
        release(rtv_heap);
    }
}

#[test]
fn collect_closed_segments_with_resubmit_tracks_first_repeat_and_reset() {
    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let list = cl.as_void_ptr();

    // Open command list cannot be collected.
    assert!(cl.state.collect_closed_segments().is_none());
    assert!(cl.state.collect_closed_segments_with_resubmit().is_none());

    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);

    // Compatibility helper reads segments without marking submitted.
    let compat_ids = cl
        .state
        .collect_closed_segments()
        .expect("closed command list");
    assert!(!compat_ids.is_empty());

    // First collect is read-only and reports resubmitted=false until mark_submitted is called.
    let (first_ids, first_resubmit) = cl
        .state
        .collect_closed_segments_with_resubmit()
        .expect("first collect");
    assert_eq!(first_ids, compat_ids);
    assert!(!first_resubmit);

    // Collecting again before mark_submitted still reports resubmitted=false.
    let (unmarked_ids, unmarked_resubmit) = cl
        .state
        .collect_closed_segments_with_resubmit()
        .expect("unmarked collect");
    assert_eq!(unmarked_ids, first_ids);
    assert!(!unmarked_resubmit);

    // After mark_submitted, repeat submits before Reset report resubmitted=true.
    cl.state.mark_submitted();
    let (second_ids, second_resubmit) = cl
        .state
        .collect_closed_segments_with_resubmit()
        .expect("second collect");
    assert_eq!(second_ids, first_ids);
    assert!(second_resubmit);
    let (_, third_resubmit) = cl
        .state
        .collect_closed_segments_with_resubmit()
        .expect("third collect");
    assert!(third_resubmit);

    // Reset clears closed and submitted_since_reset.
    assert_eq!(
        unsafe { (dvt.reset)(list, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(cl.state.collect_closed_segments_with_resubmit().is_none());

    assert_eq!(unsafe { (dvt.close)(list) }, S_OK);
    let (after_reset_ids, after_reset_resubmit) = cl
        .state
        .collect_closed_segments_with_resubmit()
        .expect("collect after reset");
    assert!(!after_reset_ids.is_empty());
    assert!(!after_reset_resubmit);
}

#[test]
fn om_set_rt_and_clear_rejection_paths_preserve_state() {
    use nyxia_d3d12::types::{
        D3D12_CLEAR_FLAG_DEPTH, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, DXGI_FORMAT_D32_FLOAT,
    };

    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dev_vtbl = unsafe { &*dev.vtbl };

    let make_heap = |ty: u32, count: u32| -> (*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE) {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_descriptor_heap)(
                    dev.as_void_ptr(),
                    &desc,
                    &IID_ID3D12OBJECT,
                    &mut heap_ptr,
                )
            },
            S_OK
        );
        let cpu = unsafe {
            let h = heap_ptr.cast::<nyxia_d3d12::heap::ID3D12DescriptorHeap>();
            ((*(*h).vtbl).get_cpu_handle)(heap_ptr)
        };
        (heap_ptr, cpu)
    };

    let (rtv_heap, rtv_base) = make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2);
    let (dsv_heap, dsv_base) = make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2);
    let rtv_empty = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_base.ptr + nyxia_d3d12::heap::DESCRIPTOR_HANDLE_INCREMENT as usize,
    };
    let dsv_empty = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: dsv_base.ptr + nyxia_d3d12::heap::DESCRIPTOR_HANDLE_INCREMENT as usize,
    };

    let heap_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let make_tex = |fmt: u32, flags: u32| -> *mut c_void {
        let desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 4,
            height: 4,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: fmt,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags,
        };
        let mut tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_committed_resource)(
                    dev.as_void_ptr(),
                    &heap_props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12OBJECT,
                    &mut tex,
                )
            },
            S_OK
        );
        tex
    };

    let rt_tex = make_tex(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    let ds_tex = make_tex(
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );

    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D32_FLOAT,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        (dev_vtbl.create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_base);
        (dev_vtbl.create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_base);
    }

    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12OBJECT,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl = cl_ptr.cast::<ID3D12GraphicsCommandList>();
    let dvt = unsafe { &*(*cl).vtbl };
    let zero = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 };
    let unresolved = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0xDEAD_BEEF };
    let color = [0.1f32, 0.2, 0.3, 1.0];
    let misaligned_buf = [0u8; 32];
    let misaligned_rtv =
        unsafe { misaligned_buf.as_ptr().add(1) } as *const D3D12_CPU_DESCRIPTOR_HANDLE;

    unsafe {
        // Exercise every OMSetRenderTargets rejection reason.
        (dvt.om_set_render_targets)(
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
        (dvt.om_set_render_targets)(cl_ptr, 9, std::ptr::null(), 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, std::ptr::null(), 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, misaligned_rtv, 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, &zero, 1, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, &unresolved, 1, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, &dsv_base, 1, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 3, &rtv_base, 1, std::ptr::null()); // rtv_slot_oob
        (dvt.om_set_render_targets)(cl_ptr, 2, &rtv_base, 1, std::ptr::null()); // rtv_slot_empty
        (dvt.om_set_render_targets)(cl_ptr, 1, &zero, 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, &unresolved, 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, &dsv_base, 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 1, &rtv_empty, 0, std::ptr::null());
        (dvt.om_set_render_targets)(cl_ptr, 0, std::ptr::null(), 0, &zero);
        (dvt.om_set_render_targets)(cl_ptr, 0, std::ptr::null(), 0, &unresolved);
        (dvt.om_set_render_targets)(cl_ptr, 0, std::ptr::null(), 0, &rtv_base);
        (dvt.om_set_render_targets)(cl_ptr, 0, std::ptr::null(), 0, &dsv_empty);

        // Exercise every ClearRenderTargetView and ClearDepthStencilView rejection reason.
        (dvt.clear_render_target_view)(std::ptr::null_mut(), rtv_base, &color, 0, std::ptr::null());
        (dvt.clear_render_target_view)(cl_ptr, rtv_base, std::ptr::null(), 0, std::ptr::null());
        (dvt.clear_render_target_view)(cl_ptr, zero, &color, 0, std::ptr::null());
        (dvt.clear_render_target_view)(cl_ptr, unresolved, &color, 0, std::ptr::null());
        (dvt.clear_render_target_view)(cl_ptr, dsv_base, &color, 0, std::ptr::null());
        (dvt.clear_render_target_view)(cl_ptr, rtv_empty, &color, 0, std::ptr::null());

        (dvt.clear_depth_stencil_view)(
            std::ptr::null_mut(),
            dsv_base,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        (dvt.clear_depth_stencil_view)(
            cl_ptr,
            zero,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        (dvt.clear_depth_stencil_view)(
            cl_ptr,
            unresolved,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        (dvt.clear_depth_stencil_view)(
            cl_ptr,
            rtv_base,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        (dvt.clear_depth_stencil_view)(
            cl_ptr,
            dsv_empty,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );

        // Valid bind/clear still succeed after all rejections, and Close returns S_OK.
        (dvt.om_set_render_targets)(cl_ptr, 1, &rtv_base, 0, &dsv_base);
        (dvt.clear_render_target_view)(cl_ptr, rtv_base, &color, 0, std::ptr::null());
        (dvt.clear_depth_stencil_view)(
            cl_ptr,
            dsv_base,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        assert_eq!((dvt.close)(cl_ptr), S_OK);
    }

    unsafe {
        let release = |p: *mut c_void| {
            let vtbl = &*(*p.cast::<ID3D12GraphicsCommandList>()).vtbl;
            (vtbl.unknown.release)(p);
        };
        release(cl_ptr);
        release(alloc);
        release(ds_tex);
        release(rt_tex);
        release(dsv_heap);
        release(rtv_heap);
    }
}

const RESUBMIT_CHILD_ENV: &str = "NYXIA_RESUBMIT_CHILD_TEST";

#[test]
fn rejected_batch_child_does_not_mark_closed_list_submitted() {
    if std::env::var_os(RESUBMIT_CHILD_ENV).is_none() {
        return;
    }
    let host_impl = Arc::new(TelemetryFaultHost {
        fail_submit: AtomicBool::new(true),
        ..Default::default()
    });
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let tracker = Arc::new(nyxia_d3d12::resource::UploadTracker::default());
    let queue_desc = nyxia_d3d12::types::D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let queue = nyxia_d3d12::queue::new_command_queue(Arc::clone(&host), tracker, queue_desc);
    let q_vt = unsafe { &*queue.vtbl };

    let closed_cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("closed list");
    let open_cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("open list");
    let cl_vt = unsafe { &*closed_cl.vtbl };
    assert_eq!(unsafe { (cl_vt.close)(closed_cl.as_void_ptr()) }, S_OK);

    // Rejected batch [closed, open] must not mark `closed_cl` submitted or call host.submit.
    let mixed = [closed_cl.as_void_ptr(), open_cl.as_void_ptr()];
    unsafe { (q_vt.execute_command_lists)(queue.as_void_ptr(), 2, mixed.as_ptr()) };
    assert_eq!(host_impl.inner.submissions(), 0);
    assert_eq!(
        closed_cl
            .state
            .collect_closed_segments_with_resubmit()
            .expect("closed")
            .1,
        false
    );

    // First failing submit must report resubmitted=false; repeat must report resubmitted=true.
    let single = [closed_cl.as_void_ptr()];
    unsafe { (q_vt.execute_command_lists)(queue.as_void_ptr(), 1, single.as_ptr()) };
    unsafe { (q_vt.execute_command_lists)(queue.as_void_ptr(), 1, single.as_ptr()) };
    println!("RESUBMIT_CHILD_DONE");
}

#[test]
fn rejected_mixed_batch_preserves_resubmitted_false_on_first_failing_submit() {
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            "rejected_batch_child_does_not_mark_closed_list_submitted",
            "--nocapture",
        ])
        .env(RESUBMIT_CHILD_ENV, "1")
        .output()
        .expect("spawn child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "child failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(stdout.contains("RESUBMIT_CHILD_DONE"), "stdout={stdout}");
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.contains("ID3D12CommandQueue::ExecuteCommandLists submit failed:"))
        .collect();
    assert_eq!(lines.len(), 2, "expected 2 submit failure lines:\n{stderr}");
    assert!(
        lines[0].contains("resubmitted=false"),
        "first failing submit must report resubmitted=false: {}",
        lines[0]
    );
    assert!(
        lines[1].contains("resubmitted=true"),
        "repeat failing submit must report resubmitted=true: {}",
        lines[1]
    );
}

struct RoutingCountHost {
    inner: MockHost,
    features: Features,
    begin_render_pass_calls: std::sync::atomic::AtomicU32,
    draw_calls: std::sync::atomic::AtomicU32,
    clear_rt_calls: std::sync::atomic::AtomicU32,
    set_vb_calls: std::sync::atomic::AtomicU32,
    set_ib_calls: std::sync::atomic::AtomicU32,
    set_heaps_calls: std::sync::atomic::AtomicU32,
}

impl RoutingCountHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.descriptor_heap_roots = true;
        Self {
            inner,
            features,
            begin_render_pass_calls: std::sync::atomic::AtomicU32::new(0),
            draw_calls: std::sync::atomic::AtomicU32::new(0),
            clear_rt_calls: std::sync::atomic::AtomicU32::new(0),
            set_vb_calls: std::sync::atomic::AtomicU32::new(0),
            set_ib_calls: std::sync::atomic::AtomicU32::new(0),
            set_heaps_calls: std::sync::atomic::AtomicU32::new(0),
        }
    }
}

impl HostGpu for RoutingCountHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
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
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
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
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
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
        self.clear_rt_calls.fetch_add(1, Ordering::Relaxed);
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
        self.begin_render_pass_calls.fetch_add(1, Ordering::Relaxed);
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
        _list: CommandListId,
        _pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        _list: CommandListId,
        _pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.set_heaps_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.set_descriptor_heaps(list, heaps)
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
        self.set_vb_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.set_ib_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
        self.draw_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
        self.draw_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        Ok(())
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
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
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

#[test]
fn xbox_and_desktop_vtable_offsets_and_discovery_stubs_match_contract() {
    assert_eq!(
        size_of::<ID3D12XboxGraphicsCommandListVtbl>(),
        size_of::<ID3D12GraphicsCommandListVtbl>()
    );
    assert_eq!(size_of::<ID3D12XboxGraphicsCommandListVtbl>(), 256 * 8);
    assert_eq!(align_of::<ID3D12XboxGraphicsCommandListVtbl>(), 8);
    assert_eq!(XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT, 27);
    assert_eq!(XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT, 5);
    assert_eq!(XBOX_CMDLIST_TAIL_BASE_SLOT, 62);
    assert_eq!(XBOX_CMDLIST_TAIL_SLOT_COUNT, 194);

    // Desktop key slot offsets remain untouched.
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, set_descriptor_heaps),
        28 * 8
    );
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, set_graphics_root_signature),
        30 * 8
    );
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, ia_set_index_buffer),
        43 * 8
    );
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, ia_set_vertex_buffers),
        44 * 8
    );
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, om_set_render_targets),
        46 * 8
    );
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, execute_indirect),
        59 * 8
    );

    // Xbox key slot offsets match the +4 shift and slot-61 ExecuteIndirect layout.
    assert_eq!(offset_of!(ID3D12XboxGraphicsCommandListVtbl, unknown), 0);
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, draw_instanced),
        12 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, resource_barrier),
        26 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_pre_heaps_discovery),
        27 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, set_descriptor_heaps),
        32 * 8
    );
    assert_eq!(
        offset_of!(
            ID3D12XboxGraphicsCommandListVtbl,
            set_compute_root_signature
        ),
        33 * 8
    );
    assert_eq!(
        offset_of!(
            ID3D12XboxGraphicsCommandListVtbl,
            set_graphics_root_signature
        ),
        34 * 8
    );
    assert_eq!(
        offset_of!(
            ID3D12XboxGraphicsCommandListVtbl,
            set_graphics_root_descriptor_table
        ),
        36 * 8
    );
    assert_eq!(
        offset_of!(
            ID3D12XboxGraphicsCommandListVtbl,
            set_graphics_root_32bit_constants
        ),
        40 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, ia_set_index_buffer),
        47 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, ia_set_vertex_buffers),
        48 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, so_set_targets),
        49 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, om_set_render_targets),
        50 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, clear_depth_stencil_view),
        51 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, clear_render_target_view),
        52 * 8
    );
    assert_eq!(
        offset_of!(
            ID3D12XboxGraphicsCommandListVtbl,
            clear_unordered_access_view_uint
        ),
        53 * 8
    );
    assert_eq!(
        offset_of!(
            ID3D12XboxGraphicsCommandListVtbl,
            clear_unordered_access_view_float
        ),
        54 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, discard_resource),
        55 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, begin_query),
        56 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, end_query),
        57 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, resolve_query_data),
        58 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, set_predication),
        59 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_slot_60_discovery),
        60 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, execute_indirect),
        61 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery),
        62 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, om_set_depth_bounds),
        70 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, state_hint_75),
        75 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, dispatch_x),
        80 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, copy_texture_region_x),
        85 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, copy_resource_x),
        86 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, state_hint_101),
        101 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, state_hint_126),
        126 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, state_hint_142),
        142 * 8
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, inline_upload_alloc),
        148 * 8
    );

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let desktop_cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cmdlist");
    let xbox_cl = new_xbox_command_list(
        host,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");

    let d_vtbl = unsafe { *(desktop_cl.as_void_ptr() as *const *const usize) };
    let x_vtbl = unsafe { *(xbox_cl.as_void_ptr() as *const *const usize) };

    // Slots 0..=26 are identical between desktop and Xbox.
    for slot in 0..=26 {
        assert_eq!(
            unsafe { *x_vtbl.add(slot) },
            unsafe { *d_vtbl.add(slot) },
            "slot {slot} must match desktop"
        );
    }
    // Slots 32..=59 on Xbox match desktop slots 28..=55 (+4 shift).
    for offset in 0..=27 {
        assert_eq!(
            unsafe { *x_vtbl.add(32 + offset) },
            unsafe { *d_vtbl.add(28 + offset) },
            "Xbox slot {} must match desktop slot {}",
            32 + offset,
            28 + offset
        );
    }
    // ExecuteIndirect is at Xbox slot 61 matching desktop slot 59.
    assert_eq!(unsafe { *x_vtbl.add(61) }, unsafe { *d_vtbl.add(59) });
    // Tail slots 62..=255 match desktop verbatim except Xbox-specific implemented slots
    // 62 (`CopyMemoryToMemoryX`), 70 (`OMSetDepthBounds`),
    // 71 (`Write32BitValueBottomOfPipeX`), 72 (`Write64BitValueBottomOfPipeX`),
    // 73 (`Wait32BitValueX`), 74 (`Wait64BitValueX`), 75/101/126/142 (void state hints),
    // 80 (`DispatchX`), 85 (`CopyTextureRegionX`), 86 (`CopyResourceX`), 129 (`DispatchMesh`),
    // 146 (Enhanced Barriers `Barrier`), and 148 (inline upload allocation).
    let mut xbox_only_ptrs = HashSet::new();
    for slot in 62..=255 {
        let x_ptr = unsafe { *x_vtbl.add(slot) };
        let d_ptr = unsafe { *d_vtbl.add(slot) };
        if matches!(
            slot,
            62 | 70 | 71 | 72 | 73 | 74 | 75 | 80 | 85 | 86 | 101 | 126 | 129 | 142 | 146 | 148
        ) {
            assert_ne!(x_ptr, 0, "Xbox handler slot {slot} must be non-null");
            assert_ne!(
                x_ptr, d_ptr,
                "Xbox handler slot {slot} must override desktop discovery stub"
            );
            assert!(
                xbox_only_ptrs.insert(x_ptr),
                "Xbox handler slot {slot} must be distinct"
            );
        } else {
            assert_eq!(x_ptr, d_ptr, "tail slot {slot} must match");
        }
    }
    assert_eq!(xbox_only_ptrs.len(), 16);

    // Slots 27..=31 and 60 are distinct non-dereferencing E_NOTIMPL discovery stubs.
    type XboxStubFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);
    let mut discovery_ptrs = HashSet::new();
    for slot in [27usize, 28, 29, 30, 31, 60] {
        let raw = unsafe { *x_vtbl.add(slot) };
        assert_ne!(raw, 0, "Xbox discovery slot {slot} must be non-null");
        assert!(
            discovery_ptrs.insert(raw),
            "Xbox discovery slot {slot} must be distinct"
        );
        let f = slot_fn!(x_vtbl, slot, XboxStubFn);
        for this in [
            xbox_cl.as_void_ptr(),
            std::ptr::null_mut(),
            0xDEAD_BEEFusize as *mut c_void,
        ] {
            assert_eq!(
                unsafe { f(this, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
                E_NOTIMPL
            );
        }
    }
    assert_eq!(discovery_ptrs.len(), 6);

    // Pre-heaps formatter covers strictly 27..=31.
    let sentinel = 0xDEAD_BEEFusize as *mut c_void;
    assert!(format_xbox_cmdlist_pre_heaps_slot_trace(26, sentinel, 0, 0, 0).is_none());
    assert!(format_xbox_cmdlist_pre_heaps_slot_trace(32, sentinel, 0, 0, 0).is_none());
    for slot in 27..=31u32 {
        let line = format_xbox_cmdlist_pre_heaps_slot_trace(slot, sentinel, 1, 2, 3)
            .expect("pre-heaps slot formats");
        assert!(line.contains(&format!("ID3D12GraphicsCommandList.ext_slot[{slot}]")));
        assert!(line.contains("0x80004001 (E_NOTIMPL)"));
    }
}

#[test]
fn xbox_and_desktop_devices_route_command_list_slots_end_to_end() {
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::types::{
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_INDEX_BUFFER_VIEW, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_VERTEX_BUFFER_VIEW, DXGI_FORMAT_R32_UINT,
    };
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
    };

    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    type CreateCmdListXFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            *const c_void,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );
    type CloseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT);
    type ResetXFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);
    type DrawInstancedFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32));
    type SetDescriptorHeapsFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void));
    type SetRootSigFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    type IaSetIbFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW));
    type IaSetVbFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)
    );
    type OmSetRtFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
            i32,
            *const D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    );
    type ClearRtvFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            *const [f32; 4],
            u32,
            *const D3D12_RECT,
        )
    );
    type ExecuteIndirectFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)
    );
    type GetGpuVaFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);

    let _telemetry_guard = TELEMETRY_LOCK.write().unwrap_or_else(|p| p.into_inner());

    let run_xbox_exercise = |via_create_cmd_list_x: bool| {
        let host_impl = Arc::new(RoutingCountHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
        let _guard = ctx.enter();

        let riid = guid_to_bytes(&IID_ID3D12GRAPHICS_COMMAND_LIST);
        let dev_riid = guid_to_bytes(&nyxia_d3d12::com::IID_ID3D12DEVICE11);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &dev_riid,
                    &mut dev_ptr,
                )
            },
            S_OK
        );
        let dev_vtbl = unsafe { &*(*dev_ptr.cast::<nyxia_d3d12::device::ID3D12Device>()).vtbl };

        // RTV heap + RT texture + RTV.
        let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_descriptor_heap)(
                    dev_ptr,
                    &rtv_heap_desc,
                    &IID_ID3D12OBJECT,
                    &mut rtv_heap,
                )
            },
            S_OK
        );
        let rtv_cpu = unsafe {
            let h = rtv_heap.cast::<nyxia_d3d12::heap::ID3D12DescriptorHeap>();
            ((*(*h).vtbl).get_cpu_handle)(rtv_heap)
        };

        let srv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut srv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_descriptor_heap)(
                    dev_ptr,
                    &srv_heap_desc,
                    &IID_ID3D12OBJECT,
                    &mut srv_heap,
                )
            },
            S_OK
        );

        let default_props = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let tex_desc = D3D12_RESOURCE_DESC {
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
        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_committed_resource)(
                    dev_ptr,
                    &default_props,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12OBJECT,
                    &mut rt_tex,
                )
            },
            S_OK
        );
        let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            mip_slice: 0,
            plane_slice: 0,
        };
        unsafe { (dev_vtbl.create_render_target_view)(dev_ptr, rt_tex, &rtv_desc, rtv_cpu) };

        let upload_props = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 256,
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
        let mut buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_committed_resource)(
                    dev_ptr,
                    &upload_props,
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12OBJECT,
                    &mut buf,
                )
            },
            S_OK
        );
        let res_vtbl = unsafe { *(buf as *const *const usize) };
        let get_gpu_va = slot_fn!(res_vtbl, 11usize, GetGpuVaFn);
        let buf_va = unsafe { get_gpu_va(buf) };
        assert_ne!(buf_va, 0);

        let mut alloc: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_command_allocator)(
                    dev_ptr,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12OBJECT,
                    &mut alloc,
                )
            },
            S_OK
        );

        let gfx_pso = {
            use gantry_host_api::pipeline::{DepthState, PrimitiveTopology, RasterState};
            let mut variants = std::collections::HashMap::new();
            variants.insert(
                PrimitiveTopology::TriangleList,
                Arc::new(
                    nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                        Arc::clone(&host_impl) as Arc<dyn HostGpu>,
                        GraphicsPipelineId::new(9101, 1),
                    ),
                ),
            );
            let tmpl = nyxia_d3d12::pipeline::GraphicsPipelineTemplate::new(
                RootSignatureId::new(1, 1),
                Arc::new(Vec::new()),
                Arc::new(Vec::new()),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                DepthState::default(),
                RasterState::default(),
                1,
                PrimitiveTopology::TriangleList,
                None,
                None,
                nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
                None,
            );
            nyxia_d3d12::pipeline::new_graphics_pipeline(
                Arc::clone(&host_impl) as Arc<dyn HostGpu>,
                tmpl,
            )
        };
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        if via_create_cmd_list_x {
            let dev_raw_vtbl = unsafe { *(dev_ptr as *const *const usize) };
            let create_cl_x = slot_fn!(dev_raw_vtbl, 73usize, CreateCmdListXFn);
            let cl_type_word: u32 = D3D12_COMMAND_LIST_TYPE_DIRECT;
            assert_eq!(
                unsafe {
                    create_cl_x(
                        dev_ptr,
                        std::ptr::from_ref(&cl_type_word).cast(),
                        alloc,
                        gfx_pso.as_void_ptr(),
                        riid.as_ptr().cast(),
                        &mut cl_ptr,
                    )
                },
                S_OK
            );
        } else {
            assert_eq!(
                unsafe {
                    (dev_vtbl.create_command_list)(
                        dev_ptr,
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        alloc,
                        gfx_pso.as_void_ptr(),
                        &IID_ID3D12GRAPHICS_COMMAND_LIST,
                        &mut cl_ptr,
                    )
                },
                S_OK
            );
        }
        assert!(!cl_ptr.is_null());

        let x_vtbl = unsafe { *(cl_ptr as *const *const usize) };
        let before = snapshot_gpu_execution_milestones();

        let set_heaps = slot_fn!(x_vtbl, 32usize, SetDescriptorHeapsFn);
        let set_gfx_rs = slot_fn!(x_vtbl, 34usize, SetRootSigFn);
        let ia_set_ib = slot_fn!(x_vtbl, 47usize, IaSetIbFn);
        let ia_set_vb = slot_fn!(x_vtbl, 48usize, IaSetVbFn);
        let om_set_rt = slot_fn!(x_vtbl, 50usize, OmSetRtFn);
        let clear_rtv = slot_fn!(x_vtbl, 52usize, ClearRtvFn);
        let draw_inst = slot_fn!(x_vtbl, 12usize, DrawInstancedFn);
        let exec_ind = slot_fn!(x_vtbl, 61usize, ExecuteIndirectFn);
        let reset_x = slot_fn!(x_vtbl, 139usize, ResetXFn);
        let close = slot_fn!(x_vtbl, 9usize, CloseFn);

        let heaps = [srv_heap];
        let ib_view = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: buf_va,
            size_in_bytes: 16,
            format: DXGI_FORMAT_R32_UINT,
        };
        let vb_view = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: buf_va,
            size_in_bytes: 64,
            stride_in_bytes: 16,
        };
        let clear_color = [0.25f32, 0.5, 0.75, 1.0];

        unsafe {
            set_heaps(cl_ptr, 1, heaps.as_ptr());
            set_gfx_rs(cl_ptr, std::ptr::null_mut());
            clear_rtv(cl_ptr, rtv_cpu, &clear_color, 0, std::ptr::null());
            om_set_rt(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
            ia_set_ib(cl_ptr, &ib_view);
            ia_set_vb(cl_ptr, 0, 1, &vb_view);
            draw_inst(cl_ptr, 3, 1, 0, 0);
            exec_ind(
                cl_ptr,
                std::ptr::null_mut(),
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(close(cl_ptr), S_OK);
            assert_eq!(reset_x(cl_ptr, alloc as usize, 0, 0), S_OK);
            assert_eq!(close(cl_ptr), S_OK);
        }

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.draw_calls, 1);
        assert_eq!(delta.render_target_clears, 1);
        assert_eq!(delta.execute_indirect_calls, 1);
        assert_eq!(host_impl.begin_render_pass_calls.load(Ordering::Relaxed), 1);
        assert_eq!(host_impl.draw_calls.load(Ordering::Relaxed), 1);
        assert_eq!(host_impl.clear_rt_calls.load(Ordering::Relaxed), 1);
        assert_eq!(host_impl.set_vb_calls.load(Ordering::Relaxed), 1);
        assert_eq!(host_impl.set_ib_calls.load(Ordering::Relaxed), 1);
        assert_eq!(host_impl.set_heaps_calls.load(Ordering::Relaxed), 1);

        let release = |p: *mut c_void| {
            let v = unsafe { *(p as *const *const usize) };
            let release_fn = slot_fn!(v, 2usize, ReleaseFn);
            unsafe { release_fn(p) };
        };
        release(cl_ptr);
        release(alloc);
        release(buf);
        release(rt_tex);
        release(srv_heap);
        release(rtv_heap);
        release(dev_ptr);
    };

    run_xbox_exercise(true);
    run_xbox_exercise(false);

    // Desktop D3D12CreateDevice still routes through desktop slots 30, 43, 44, 46, and 59.
    let host_impl = Arc::new(RoutingCountHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &nyxia_d3d12::com::IID_ID3D12DEVICE11,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev_vtbl = unsafe { &*(*dev_ptr.cast::<nyxia_d3d12::device::ID3D12Device>()).vtbl };

    let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut rtv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_descriptor_heap)(
                dev_ptr,
                &rtv_heap_desc,
                &IID_ID3D12OBJECT,
                &mut rtv_heap,
            )
        },
        S_OK
    );
    let rtv_cpu = unsafe {
        let h = rtv_heap.cast::<nyxia_d3d12::heap::ID3D12DescriptorHeap>();
        ((*(*h).vtbl).get_cpu_handle)(rtv_heap)
    };
    let default_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let tex_desc = D3D12_RESOURCE_DESC {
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
    let mut rt_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_committed_resource)(
                dev_ptr,
                &default_props,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12OBJECT,
                &mut rt_tex,
            )
        },
        S_OK
    );
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe { (dev_vtbl.create_render_target_view)(dev_ptr, rt_tex, &rtv_desc, rtv_cpu) };

    let upload_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_UPLOAD,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let buf_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: 256,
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
    let mut buf: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_committed_resource)(
                dev_ptr,
                &upload_props,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12OBJECT,
                &mut buf,
            )
        },
        S_OK
    );
    let res_vtbl = unsafe { *(buf as *const *const usize) };
    let get_gpu_va = slot_fn!(res_vtbl, 11usize, GetGpuVaFn);
    let buf_va = unsafe { get_gpu_va(buf) };
    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12OBJECT,
                &mut alloc,
            )
        },
        S_OK
    );
    let gfx_pso = {
        use gantry_host_api::pipeline::{DepthState, PrimitiveTopology, RasterState};
        let mut variants = std::collections::HashMap::new();
        variants.insert(
            PrimitiveTopology::TriangleList,
            Arc::new(
                nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                    Arc::clone(&host_impl) as Arc<dyn HostGpu>,
                    GraphicsPipelineId::new(9102, 1),
                ),
            ),
        );
        let tmpl = nyxia_d3d12::pipeline::GraphicsPipelineTemplate::new(
            RootSignatureId::new(1, 1),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
            None,
        );
        nyxia_d3d12::pipeline::new_graphics_pipeline(
            Arc::clone(&host_impl) as Arc<dyn HostGpu>,
            tmpl,
        )
    };
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                gfx_pso.as_void_ptr(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let d_vtbl = unsafe { *(cl_ptr as *const *const usize) };
    let before = snapshot_gpu_execution_milestones();
    let set_gfx_rs = slot_fn!(d_vtbl, 30usize, SetRootSigFn);
    let ia_set_ib = slot_fn!(d_vtbl, 43usize, IaSetIbFn);
    let ia_set_vb = slot_fn!(d_vtbl, 44usize, IaSetVbFn);
    let om_set_rt = slot_fn!(d_vtbl, 46usize, OmSetRtFn);
    let draw_inst = slot_fn!(d_vtbl, 12usize, DrawInstancedFn);
    let exec_ind = slot_fn!(d_vtbl, 59usize, ExecuteIndirectFn);
    let close = slot_fn!(d_vtbl, 9usize, CloseFn);
    let ib_view = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: buf_va,
        size_in_bytes: 16,
        format: DXGI_FORMAT_R32_UINT,
    };
    let vb_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: buf_va,
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    unsafe {
        set_gfx_rs(cl_ptr, std::ptr::null_mut());
        om_set_rt(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
        ia_set_ib(cl_ptr, &ib_view);
        ia_set_vb(cl_ptr, 0, 1, &vb_view);
        draw_inst(cl_ptr, 3, 1, 0, 0);
        exec_ind(
            cl_ptr,
            std::ptr::null_mut(),
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(close(cl_ptr), S_OK);
    }
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.draw_calls, 1);
    assert_eq!(delta.execute_indirect_calls, 1);
    assert_eq!(host_impl.begin_render_pass_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host_impl.draw_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host_impl.set_vb_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host_impl.set_ib_calls.load(Ordering::Relaxed), 1);

    let release = |p: *mut c_void| {
        let v = unsafe { *(p as *const *const usize) };
        let release_fn = slot_fn!(v, 2usize, ReleaseFn);
        unsafe { release_fn(p) };
    };
    release(cl_ptr);
    release(alloc);
    release(buf);
    release(rt_tex);
    release(rtv_heap);
    release(dev_ptr);
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LazyRootEvent {
    BindGfx(GraphicsPipelineId),
    BindCs(ComputePipelineId),
    Constants {
        gfx: Option<GraphicsPipelineId>,
        cs: Option<ComputePipelineId>,
        param: u32,
        words: Vec<u32>,
    },
    Descriptor {
        gfx: Option<GraphicsPipelineId>,
        cs: Option<ComputePipelineId>,
        param: u32,
        address: u64,
    },
    Table {
        gfx: Option<GraphicsPipelineId>,
        cs: Option<ComputePipelineId>,
        param: u32,
        first_slot: u32,
    },
    Draw,
    DrawIndexed,
    Dispatch,
}

/// Strict mock host that rejects root bindings against a missing or mismatched pipeline,
/// mirroring Gantry's `InvalidArgument("root parameter kind mismatch")` behavior.
struct StrictLazyRootHost {
    inner: MockHost,
    state: std::sync::Mutex<StrictLazyRootState>,
    gfx_pipe_a: std::sync::atomic::AtomicU64,
    gfx_pipe_b: std::sync::atomic::AtomicU64,
    cs_pipe: std::sync::atomic::AtomicU64,
    constants_attempts: std::sync::atomic::AtomicUsize,
    descriptor_attempts: std::sync::atomic::AtomicUsize,
    next_gfx_pipe: std::sync::atomic::AtomicU64,
    next_cs_pipe: std::sync::atomic::AtomicU64,
    next_rs: std::sync::atomic::AtomicU64,
}

#[derive(Default)]
struct StrictLazyRootState {
    bound_gfx: Option<GraphicsPipelineId>,
    bound_cs: Option<ComputePipelineId>,
    events: Vec<LazyRootEvent>,
}

impl StrictLazyRootHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            state: std::sync::Mutex::new(StrictLazyRootState::default()),
            gfx_pipe_a: std::sync::atomic::AtomicU64::new(0),
            gfx_pipe_b: std::sync::atomic::AtomicU64::new(0),
            cs_pipe: std::sync::atomic::AtomicU64::new(0),
            constants_attempts: std::sync::atomic::AtomicUsize::new(0),
            descriptor_attempts: std::sync::atomic::AtomicUsize::new(0),
            next_gfx_pipe: std::sync::atomic::AtomicU64::new(100),
            next_cs_pipe: std::sync::atomic::AtomicU64::new(200),
            next_rs: std::sync::atomic::AtomicU64::new(10),
        }
    }

    fn alloc_rs_id(&self) -> RootSignatureId {
        let idx = self.next_rs.fetch_add(1, Ordering::Relaxed) as u32;
        RootSignatureId::new(idx, 1)
    }

    fn alloc_gfx_pipe_id(&self) -> GraphicsPipelineId {
        let idx = self.next_gfx_pipe.fetch_add(1, Ordering::Relaxed) as u32;
        GraphicsPipelineId::new(idx, 1)
    }

    fn alloc_cs_pipe_id(&self) -> ComputePipelineId {
        let idx = self.next_cs_pipe.fetch_add(1, Ordering::Relaxed) as u32;
        ComputePipelineId::new(idx, 1)
    }

    fn register_gfx_expect(&self, id: GraphicsPipelineId, is_a: bool) {
        if is_a {
            self.gfx_pipe_a
                .store(u64::from(id.index()), Ordering::Release);
        } else {
            self.gfx_pipe_b
                .store(u64::from(id.index()), Ordering::Release);
        }
    }

    fn register_cs_expect(&self, id: ComputePipelineId) {
        self.cs_pipe.store(u64::from(id.index()), Ordering::Release);
    }

    fn take_events(&self) -> Vec<LazyRootEvent> {
        std::mem::take(&mut self.state.lock().unwrap().events)
    }

    fn events_len(&self) -> usize {
        self.state.lock().unwrap().events.len()
    }
}

impl HostGpu for StrictLazyRootHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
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
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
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
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        _desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Ok(self.alloc_gfx_pipe_id())
    }
    fn destroy_graphics_pipeline(&self, _pipeline: GraphicsPipelineId) {}
    fn create_compute_pipeline(
        &self,
        _desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        Ok(self.alloc_cs_pipe_id())
    }
    fn destroy_compute_pipeline(&self, _pipeline: ComputePipelineId) {}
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
    fn bind_graphics_pipeline(
        &self,
        _list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        st.bound_gfx = Some(pipeline);
        st.events.push(LazyRootEvent::BindGfx(pipeline));
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        _list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        st.bound_cs = Some(pipeline);
        st.events.push(LazyRootEvent::BindCs(pipeline));
        Ok(())
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn set_root_constants(
        &self,
        _list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.constants_attempts.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock().unwrap();
        let pipe_a = self.gfx_pipe_a.load(Ordering::Acquire);
        let cs_pipe = self.cs_pipe.load(Ordering::Acquire);
        let gfx_ok = st.bound_gfx.is_some_and(|p| u64::from(p.index()) == pipe_a);
        let cs_ok = st.bound_cs.is_some_and(|p| u64::from(p.index()) == cs_pipe);
        if !gfx_ok && !cs_ok {
            return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
        }
        let gfx = st.bound_gfx;
        let cs = st.bound_cs;
        st.events.push(LazyRootEvent::Constants {
            gfx,
            cs,
            param: constants.parameter,
            words: constants.data.to_vec(),
        });
        Ok(())
    }
    fn set_root_descriptor(
        &self,
        _list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.descriptor_attempts.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock().unwrap();
        let cs_pipe = self.cs_pipe.load(Ordering::Acquire);
        if !st.bound_cs.is_some_and(|p| u64::from(p.index()) == cs_pipe) {
            return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
        }
        let gfx = st.bound_gfx;
        let cs = st.bound_cs;
        st.events.push(LazyRootEvent::Descriptor {
            gfx,
            cs,
            param: descriptor.parameter,
            address: descriptor.address,
        });
        Ok(())
    }
    fn set_descriptor_table(
        &self,
        _list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        let pipe_b = self.gfx_pipe_b.load(Ordering::Acquire);
        if !st.bound_gfx.is_some_and(|p| u64::from(p.index()) == pipe_b) {
            return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
        }
        let gfx = st.bound_gfx;
        let cs = st.bound_cs;
        let first_slot = table.ranges.first().map(|r| r.first).unwrap_or(u32::MAX);
        st.events.push(LazyRootEvent::Table {
            gfx,
            cs,
            param: table.parameter,
            first_slot,
        });
        Ok(())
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
    fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
        self.state.lock().unwrap().events.push(LazyRootEvent::Draw);
        Ok(())
    }
    fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
        self.state
            .lock()
            .unwrap()
            .events
            .push(LazyRootEvent::DrawIndexed);
        Ok(())
    }
    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        self.state
            .lock()
            .unwrap()
            .events
            .push(LazyRootEvent::Dispatch);
        Ok(())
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
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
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

fn make_test_gfx_pso(
    host: Arc<StrictLazyRootHost>,
    rs_id: RootSignatureId,
    is_a: bool,
) -> (
    ComPtr<nyxia_d3d12::pipeline::ID3D12PipelineState>,
    GraphicsPipelineId,
) {
    use gantry_host_api::pipeline::{DepthState, PrimitiveTopology, RasterState};
    let pipe_id = host.alloc_gfx_pipe_id();
    host.register_gfx_expect(pipe_id, is_a);
    let mut variants = std::collections::HashMap::new();
    variants.insert(
        PrimitiveTopology::TriangleList,
        Arc::new(
            nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                Arc::clone(&host) as Arc<dyn HostGpu>,
                pipe_id,
            ),
        ),
    );
    let tmpl = nyxia_d3d12::pipeline::GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(Vec::new()),
        Arc::new(Vec::new()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        DepthState::default(),
        RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
        None,
    );
    let host_dyn: Arc<dyn HostGpu> = host;
    (
        nyxia_d3d12::pipeline::new_graphics_pipeline(host_dyn, tmpl),
        pipe_id,
    )
}

#[test]
fn lazy_root_flush_switches_graphics_root_signatures_before_pso_without_mismatch() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;
    use nyxia_d3d12::heap::{DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap};
    use nyxia_d3d12::root_sig::{RootParamMeta, new_root_signature};
    use nyxia_d3d12::types::{
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };

    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(StrictLazyRootHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let dev = create_device(Arc::clone(&host));
    let dev_vtbl = unsafe { &*dev.vtbl };

    let desc_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 8,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_descriptor_heap)(
                dev.as_void_ptr(),
                &desc_heap_desc,
                &IID_ID3D12OBJECT,
                &mut heap_ptr,
            )
        },
        S_OK
    );
    let gpu_start = unsafe {
        let h = heap_ptr.cast::<ID3D12DescriptorHeap>();
        ((*(*h).vtbl).get_gpu_handle)(heap_ptr)
    };
    let tbl_gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: gpu_start.ptr + 3 * DESCRIPTOR_HANDLE_INCREMENT as u64,
    };

    let rs_a_id = host_impl.alloc_rs_id();
    let rs_b_id = host_impl.alloc_rs_id();
    let rs_a = new_root_signature(
        Arc::clone(&host),
        rs_a_id,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }],
        Vec::new(),
    );
    let rs_b = new_root_signature(
        Arc::clone(&host),
        rs_b_id,
        vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
        }],
        Vec::new(),
    );
    let (pso_a, pipe_a) = make_test_gfx_pso(Arc::clone(&host_impl), rs_a_id, true);
    let (pso_b, pipe_b) = make_test_gfx_pso(Arc::clone(&host_impl), rs_b_id, false);

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl = cl_ptr.cast::<ID3D12GraphicsCommandList>();
    let v = unsafe { &*(*cl).vtbl };
    let words: [u32; 2] = [0x1122_3344, 0x5566_7788];
    let vp = nyxia_d3d12::types::D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };

    unsafe {
        (v.rs_set_viewports)(cl_ptr, 1, &vp);
        (v.set_graphics_root_signature)(cl_ptr, rs_a.as_void_ptr());
        (v.set_pipeline_state)(cl_ptr, pso_a.as_void_ptr());
        (v.set_graphics_root_32bit_constants)(cl_ptr, 0, 2, words.as_ptr().cast(), 0);
        // Must not flush eagerly before draw.
        assert_eq!(
            host_impl.take_events(),
            vec![LazyRootEvent::BindGfx(pipe_a)]
        );

        (v.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        // Switch root signature and stage descriptor table BEFORE binding PSO_B.
        (v.set_graphics_root_signature)(cl_ptr, rs_b.as_void_ptr());
        (v.set_graphics_root_descriptor_table)(cl_ptr, 0, tbl_gpu);
        // Still must not flush against still-bound pipe_a!
        assert_eq!(
            host_impl.take_events(),
            vec![
                LazyRootEvent::Constants {
                    gfx: Some(pipe_a),
                    cs: None,
                    param: 0,
                    words: words.to_vec(),
                },
                LazyRootEvent::Draw,
            ]
        );

        (v.set_pipeline_state)(cl_ptr, pso_b.as_void_ptr());
        assert_eq!(
            host_impl.take_events(),
            vec![LazyRootEvent::BindGfx(pipe_b)]
        );

        (v.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        assert_eq!(
            host_impl.take_events(),
            vec![
                LazyRootEvent::Table {
                    gfx: Some(pipe_b),
                    cs: None,
                    param: 0,
                    first_slot: 3,
                },
                LazyRootEvent::Draw,
            ]
        );
        assert_eq!((v.close)(cl_ptr), S_OK);
    }
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    let cl_vtbl = unsafe { *(cl_ptr as *const *const usize) };
    let release_cl = slot_fn!(cl_vtbl, 2usize, ReleaseFn);
    unsafe { release_cl(cl_ptr) };
    let h_vtbl = unsafe { *(heap_ptr as *const *const usize) };
    let release_h = slot_fn!(h_vtbl, 2usize, ReleaseFn);
    unsafe { release_h(heap_ptr) };
}

#[test]
fn lazy_root_flush_stages_graphics_constants_before_first_pso_and_draw_indexed() {
    use nyxia_d3d12::root_sig::{RootParamMeta, new_root_signature};

    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(StrictLazyRootHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let rs_a_id = host_impl.alloc_rs_id();
    let rs_a = new_root_signature(
        Arc::clone(&host),
        rs_a_id,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }],
        Vec::new(),
    );
    let (pso_a, pipe_a) = make_test_gfx_pso(Arc::clone(&host_impl), rs_a_id, true);

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create command list");
    let v = unsafe { &*cl.vtbl };
    let words: [u32; 2] = [7, 9];
    let vp = nyxia_d3d12::types::D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };

    unsafe {
        (v.rs_set_viewports)(cl.as_void_ptr(), 1, &vp);
        (v.set_graphics_root_signature)(cl.as_void_ptr(), rs_a.as_void_ptr());
        (v.set_graphics_root_32bit_constants)(cl.as_void_ptr(), 0, 2, words.as_ptr().cast(), 0);
        // Nothing flushed before PSO or draw.
        assert_eq!(host_impl.events_len(), 0);

        (v.set_pipeline_state)(cl.as_void_ptr(), pso_a.as_void_ptr());
        assert_eq!(
            host_impl.take_events(),
            vec![LazyRootEvent::BindGfx(pipe_a)]
        );

        (v.draw_indexed_instanced)(cl.as_void_ptr(), 3, 1, 0, 0, 0);
        assert_eq!(
            host_impl.take_events(),
            vec![
                LazyRootEvent::Constants {
                    gfx: Some(pipe_a),
                    cs: None,
                    param: 0,
                    words: words.to_vec(),
                },
                LazyRootEvent::DrawIndexed,
            ]
        );
        assert_eq!((v.close)(cl.as_void_ptr()), S_OK);
    }
}

#[test]
fn lazy_root_flush_stages_compute_roots_before_first_pso_and_dispatch() {
    use gantry_host_api::resource::{BufferUsage, MemoryClass, ResourceState};
    use nyxia_d3d12::pipeline::new_compute_pipeline;
    use nyxia_d3d12::root_sig::{RootParamMeta, new_root_signature};

    let _telemetry_guard = TELEMETRY_LOCK.read().unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(StrictLazyRootHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let buf_addrs = Arc::new(BufferAddressRegistry::default());
    let usage = BufferUsage {
        constant: true,
        ..BufferUsage::NONE
    };
    let buf = host
        .create_buffer(&BufferDesc {
            size: 256,
            usage,
            memory: MemoryClass::Upload,
            initial_state: ResourceState::Common,
        })
        .expect("create buffer");
    let va = host.buffer_address(buf).expect("buffer address");
    buf_addrs.insert(va, 256, buf);

    let rs_cs_id = host_impl.alloc_rs_id();
    let rs_cs = new_root_signature(
        Arc::clone(&host),
        rs_cs_id,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
        ],
        Vec::new(),
    );
    let cs_pipe = host_impl.alloc_cs_pipe_id();
    host_impl.register_cs_expect(cs_pipe);
    let pso_cs = new_compute_pipeline(Arc::clone(&host), cs_pipe);

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        buf_addrs,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("create compute command list");
    let v = unsafe { &*cl.vtbl };

    unsafe {
        (v.set_compute_root_signature)(cl.as_void_ptr(), rs_cs.as_void_ptr());
        (v.set_compute_root_32bit_constant)(cl.as_void_ptr(), 0, 11, 0);
        (v.set_compute_root_constant_buffer_view)(cl.as_void_ptr(), 1, va);
        assert_eq!(host_impl.events_len(), 0);

        (v.set_pipeline_state)(cl.as_void_ptr(), pso_cs.as_void_ptr());
        assert_eq!(
            host_impl.take_events(),
            vec![LazyRootEvent::BindCs(cs_pipe)]
        );

        (v.dispatch)(cl.as_void_ptr(), 1, 1, 1);
        assert_eq!(
            host_impl.take_events(),
            vec![
                LazyRootEvent::Constants {
                    gfx: None,
                    cs: Some(cs_pipe),
                    param: 0,
                    words: vec![11],
                },
                LazyRootEvent::Descriptor {
                    gfx: None,
                    cs: Some(cs_pipe),
                    param: 1,
                    address: va,
                },
                LazyRootEvent::Dispatch,
            ]
        );
        assert_eq!((v.close)(cl.as_void_ptr()), S_OK);
    }
}

#[test]
fn lazy_root_flush_failure_fails_closed_retries_and_fails_close() {
    use nyxia_d3d12::pipeline::new_compute_pipeline;
    use nyxia_d3d12::root_sig::{RootParamMeta, new_root_signature};

    let _telemetry_guard = TELEMETRY_LOCK.write().unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(StrictLazyRootHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();

    let rs_const_id = host_impl.alloc_rs_id();
    let rs_const = new_root_signature(
        Arc::clone(&host),
        rs_const_id,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        Vec::new(),
    );
    let (pso_a, pipe_a) = make_test_gfx_pso(Arc::clone(&host_impl), rs_const_id, true);
    let (pso_b, pipe_b) = make_test_gfx_pso(Arc::clone(&host_impl), rs_const_id, false);

    // Graphics: constants staged against pipe_b (which rejects constants) must fail closed
    // without calling host.draw, keep dirty=true so a subsequent bare draw retries, and fail
    // Close() with E_FAIL.
    let gfx_cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create graphics command list");
    let gv = unsafe { &*gfx_cl.vtbl };
    let before_gfx = snapshot_gpu_execution_milestones();
    let vp = nyxia_d3d12::types::D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe {
        (gv.rs_set_viewports)(gfx_cl.as_void_ptr(), 1, &vp);
        (gv.set_graphics_root_signature)(gfx_cl.as_void_ptr(), rs_const.as_void_ptr());
        (gv.set_graphics_root_32bit_constant)(gfx_cl.as_void_ptr(), 0, 0xCAFE, 0);
        (gv.set_pipeline_state)(gfx_cl.as_void_ptr(), pso_b.as_void_ptr());
        assert_eq!(
            host_impl.take_events(),
            vec![LazyRootEvent::BindGfx(pipe_b)]
        );

        // First draw: flush fails -> draw is NOT invoked.
        (gv.draw_instanced)(gfx_cl.as_void_ptr(), 3, 1, 0, 0);
        assert_eq!(host_impl.events_len(), 0);
        assert_eq!(host_impl.constants_attempts.load(Ordering::Relaxed), 1);

        // Second bare draw (no new root/PSO calls): retries flush and still fails closed.
        (gv.draw_instanced)(gfx_cl.as_void_ptr(), 3, 1, 0, 0);
        assert_eq!(host_impl.events_len(), 0);
        assert_eq!(host_impl.constants_attempts.load(Ordering::Relaxed), 2);

        // Rebinding the same mismatched PSO is a no-op on bound_graphics_variant/dirty; binding
        // the matching PSO lets the retained dirty constants flush and draw succeed.
        (gv.set_pipeline_state)(gfx_cl.as_void_ptr(), pso_b.as_void_ptr());
        assert_eq!(host_impl.events_len(), 0);
        (gv.set_pipeline_state)(gfx_cl.as_void_ptr(), pso_a.as_void_ptr());
        assert_eq!(
            host_impl.take_events(),
            vec![LazyRootEvent::BindGfx(pipe_a)]
        );
        (gv.draw_instanced)(gfx_cl.as_void_ptr(), 3, 1, 0, 0);
        assert_eq!(host_impl.constants_attempts.load(Ordering::Relaxed), 3);
        assert_eq!(
            host_impl.take_events(),
            vec![
                LazyRootEvent::Constants {
                    gfx: Some(pipe_a),
                    cs: None,
                    param: 0,
                    words: vec![0xCAFE],
                },
                LazyRootEvent::Draw,
            ]
        );
        assert_eq!((gv.close)(gfx_cl.as_void_ptr()), E_FAIL);
    }
    let gfx_delta = snapshot_gpu_execution_milestones().saturating_sub(before_gfx);
    assert_eq!(gfx_delta.draw_calls_attempted, 3);
    assert_eq!(gfx_delta.draw_calls_rejected, 2);
    assert_eq!(gfx_delta.draw_calls, 1);

    // Compute: descriptor staged without matching cs_pipe bound must fail closed on dispatch,
    // keep dirty=true so a second bare dispatch retries, and fail Close() with E_FAIL.
    let cs_host_impl = Arc::new(StrictLazyRootHost::new());
    let cs_host: Arc<dyn HostGpu> = cs_host_impl.clone();
    let rs_cs_id = cs_host_impl.alloc_rs_id();
    let rs_cs = new_root_signature(
        Arc::clone(&cs_host),
        rs_cs_id,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );
    let cs_pipe_ok = cs_host_impl.alloc_cs_pipe_id();
    cs_host_impl.register_cs_expect(cs_pipe_ok);
    let pso_cs_ok = new_compute_pipeline(Arc::clone(&cs_host), cs_pipe_ok);
    let cs_pipe_bad = cs_host_impl.alloc_cs_pipe_id();
    let pso_cs_bad = new_compute_pipeline(Arc::clone(&cs_host), cs_pipe_bad);

    let cs_cl = new_command_list(
        Arc::clone(&cs_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("create compute command list");
    let cv = unsafe { &*cs_cl.vtbl };
    let before_cs = snapshot_gpu_execution_milestones();
    unsafe {
        (cv.set_compute_root_signature)(cs_cl.as_void_ptr(), rs_cs.as_void_ptr());
        (cv.set_compute_root_constant_buffer_view)(cs_cl.as_void_ptr(), 0, 0x4000);
        (cv.set_pipeline_state)(cs_cl.as_void_ptr(), pso_cs_bad.as_void_ptr());
        assert_eq!(
            cs_host_impl.take_events(),
            vec![LazyRootEvent::BindCs(cs_pipe_bad)]
        );

        (cv.dispatch)(cs_cl.as_void_ptr(), 1, 1, 1);
        assert_eq!(cs_host_impl.events_len(), 0);
        assert_eq!(cs_host_impl.descriptor_attempts.load(Ordering::Relaxed), 1);
        (cv.dispatch)(cs_cl.as_void_ptr(), 1, 1, 1);
        assert_eq!(cs_host_impl.events_len(), 0);
        assert_eq!(cs_host_impl.descriptor_attempts.load(Ordering::Relaxed), 2);

        // Switching to matching compute PSO retries the still-dirty descriptor and dispatches.
        (cv.set_pipeline_state)(cs_cl.as_void_ptr(), pso_cs_ok.as_void_ptr());
        assert_eq!(
            cs_host_impl.take_events(),
            vec![LazyRootEvent::BindCs(cs_pipe_ok)]
        );
        (cv.dispatch)(cs_cl.as_void_ptr(), 1, 1, 1);
        assert_eq!(cs_host_impl.descriptor_attempts.load(Ordering::Relaxed), 3);
        assert_eq!(
            cs_host_impl.take_events(),
            vec![
                LazyRootEvent::Descriptor {
                    gfx: None,
                    cs: Some(cs_pipe_ok),
                    param: 0,
                    address: 0x4000,
                },
                LazyRootEvent::Dispatch,
            ]
        );
        assert_eq!((cv.close)(cs_cl.as_void_ptr()), E_FAIL);
    }
    let cs_delta = snapshot_gpu_execution_milestones().saturating_sub(before_cs);
    assert_eq!(cs_delta.compute_dispatches_attempted, 3);
    assert_eq!(cs_delta.compute_dispatches_rejected, 2);
    assert_eq!(cs_delta.compute_dispatches, 1);
}
