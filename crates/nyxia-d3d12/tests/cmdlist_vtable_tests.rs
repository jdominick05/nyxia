//! Clean-room synthetic tests for M8K: canonical public 60-slot
//! `ID3D12GraphicsCommandList` vtable prefix plus bounded nyxia-owned Xbox discovery tail
//! (slots 60..=255).

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::cmdlist::{
    BufferAddressRegistry, CommandListState, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandListVtbl, XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT,
    XboxGraphicsCommandListExtensionFn, format_xbox_cmdlist_ext_slot_trace, new_command_list,
};
use nyxia_d3d12::com::{
    ComImpl, ComPtr, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_LIST, IID_ID3D12DEVICE_CHILD, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12OBJECT, IID_IUNKNOWN, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::heap::DescriptorRegistry;
use nyxia_d3d12::trace::format_hr;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RECT,
};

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
    type GetTypeFn = unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE;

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
    type GetPrivateDataFn =
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT;
    type SetPrivateDataFn =
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT;
    type SetPrivateDataInterfaceFn =
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT;
    type SetNameFn = unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT;
    type GetDeviceFn =
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;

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

    let get_device = slot_fn!(vtbl, 7usize, GetDeviceFn);
    for f in [dvt.get_device, get_device] {
        let mut ppv = 0x1234usize as *mut c_void;
        assert_eq!(
            unsafe { f(this_sentinel, std::ptr::null(), &mut ppv) },
            E_NOTIMPL
        );
        assert!(ppv.is_null());
        assert_eq!(
            unsafe { f(this_sentinel, std::ptr::null(), std::ptr::null_mut()) },
            E_NOTIMPL
        );
    }
}

#[test]
fn new_public_void_stubs_do_not_dereference_arguments() {
    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let list = cl.as_void_ptr();
    let this_sentinel = 0xDEAD_BEEFusize as *mut c_void;
    let ptr_sentinel = 0xFFFF_FFFFusize as *mut c_void;
    let cptr_sentinel = 0xFFFF_FFFFusize as *const c_void;

    // Slot 18: CopyTiles.
    type CopyTilesFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        u64,
        u32,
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
    type ExecuteBundleFn = unsafe extern "win64" fn(*mut c_void, *mut c_void);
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
    type SoSetTargetsFn = unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void);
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
    type DiscardResourceFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void);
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
    type QueryFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32);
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
    type ResolveQueryDataFn =
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64);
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
    type SetPredicationFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, u32);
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
    type MarkerFn = unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32);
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
    type EndEventFn = unsafe extern "win64" fn(*mut c_void);
    let end_event = slot_fn!(vtbl, 58usize, EndEventFn);
    for f in [dvt.end_event, end_event] {
        unsafe {
            f(this_sentinel);
            f(std::ptr::null_mut());
            f(list);
        }
    }

    // Slot 59: ExecuteIndirect.
    type ExecuteIndirectFn =
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64);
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
    let cl = new_direct_list();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = unsafe { *(cl.as_void_ptr() as *const *const usize) };
    let list = cl.as_void_ptr();

    type CloseFn = unsafe extern "win64" fn(*mut c_void) -> HRESULT;
    type ResetFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT;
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

    type IaSetPrimitiveTopologyFn = unsafe extern "win64" fn(*mut c_void, u32);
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

    type ResolveSubresourceFn =
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32);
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

    type ClearUavUintFn = unsafe extern "win64" fn(
        *mut c_void,
        D3D12_GPU_DESCRIPTOR_HANDLE,
        D3D12_CPU_DESCRIPTOR_HANDLE,
        *mut c_void,
        *const [u32; 4],
        u32,
        *const D3D12_RECT,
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

    type ClearUavFloatFn = unsafe extern "win64" fn(
        *mut c_void,
        D3D12_GPU_DESCRIPTOR_HANDLE,
        D3D12_CPU_DESCRIPTOR_HANDLE,
        *mut c_void,
        *const [f32; 4],
        u32,
        *const D3D12_RECT,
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

    type XboxSlotFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32;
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
    type ResetXFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT;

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
