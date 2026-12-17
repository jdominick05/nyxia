//! Clean-room synthetic tests for observed console command-list extension slots 131/132 (M8L).
//!
//! Uses only `MockHost`, synthetic scalar/pointer sentinels, and public vtable/slot layouts.
//! No test mutates process environment variables, touches guest memory, or requires a GPU.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::cmdlist::{
    BufferAddressRegistry, ID3D12GraphicsCommandList, ID3D12GraphicsCommandListVtbl,
    XBOX_CMDLIST_EXT_BASE_SLOT, XBOX_CMDLIST_EXT_SLOT_COUNT, XboxCmdlistExtStateSnapshot,
    XboxGraphicsCommandListExtensionFn, new_command_list,
};
use nyxia_d3d12::com::{
    ComPtr, E_INVALIDARG, E_NOTIMPL, HRESULT, IID_ID3D12GRAPHICS_COMMAND_LIST, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::heap::DescriptorRegistry;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_DIRECT,
};

type CloseFn = unsafe extern "win64" fn(*mut c_void) -> HRESULT;
type ResetFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT;
type ClearStateFn = unsafe extern "win64" fn(*mut c_void, *mut c_void);
type GetTypeFn = unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE;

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

fn raw_vtbl(cl: &ComPtr<ID3D12GraphicsCommandList>) -> *const usize {
    // SAFETY: Live command-list object starts with a pointer to its vtable.
    unsafe { *(cl.as_void_ptr() as *const *const usize) }
}

fn snapshot(cl: &ComPtr<ID3D12GraphicsCommandList>) -> XboxCmdlistExtStateSnapshot {
    cl.state.xbox_ext_state_snapshot()
}

macro_rules! slot_fn {
    ($vtbl:expr, $slot:expr, $ty:ty) => {
        // SAFETY: Caller selects a parsed public/extension slot and its exact Win64 signature.
        unsafe { std::mem::transmute::<usize, $ty>(*$vtbl.add($slot)) }
    };
}

#[test]
fn layout_keeps_public_prefix_and_maps_extension_slots() {
    assert_eq!(size_of::<ID3D12GraphicsCommandListVtbl>(), 1120);
    assert_eq!(align_of::<ID3D12GraphicsCommandListVtbl>(), 8);
    assert_eq!(
        offset_of!(ID3D12GraphicsCommandListVtbl, xbox_discovery),
        480
    );
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT, 60);
    assert_eq!(XBOX_CMDLIST_EXT_SLOT_COUNT, 80);
    assert_eq!(
        size_of::<[XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT]>(),
        640
    );
    let entry_size = size_of::<XboxGraphicsCommandListExtensionFn>();
    assert_eq!(entry_size, 8);
    let tail_offset = offset_of!(ID3D12GraphicsCommandListVtbl, xbox_discovery);
    assert_eq!(tail_offset + 71 * entry_size, 1048);
    assert_eq!(tail_offset + 72 * entry_size, 1056);
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT as usize + 71, 131);
    assert_eq!(XBOX_CMDLIST_EXT_BASE_SLOT as usize + 72, 132);

    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = raw_vtbl(&cl);

    assert_eq!(offset_of!(ID3D12GraphicsCommandListVtbl, unknown), 0);
    assert_eq!(offset_of!(IUnknownVtbl, query_interface), 0);
    assert_eq!(offset_of!(IUnknownVtbl, add_ref), 8);
    assert_eq!(offset_of!(IUnknownVtbl, release), 16);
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

    assert_eq!(unsafe { *vtbl.add(131) }, dvt.xbox_discovery[71] as usize);
    assert_eq!(unsafe { *vtbl.add(132) }, dvt.xbox_discovery[72] as usize);
    for slot in 0..140 {
        assert_ne!(
            unsafe { *vtbl.add(slot) },
            0,
            "raw vtable slot {slot} must be non-null"
        );
    }
    // ICF-safe: public no-op stubs are validated by layout/field mapping, never by
    // pairwise-distinct addresses.
    assert_eq!(
        unsafe { *vtbl.add(131) },
        dvt.xbox_discovery[(131 - XBOX_CMDLIST_EXT_BASE_SLOT as usize) as usize] as usize
    );

    let get_type = slot_fn!(vtbl, 8usize, GetTypeFn);
    assert_eq!(
        unsafe { get_type(cl.as_void_ptr()) },
        D3D12_COMMAND_LIST_TYPE_DIRECT
    );
}

#[test]
fn raw_dispatch_accepts_live_lists_and_observed_scalar_shape() {
    for ty in [
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        D3D12_COMMAND_LIST_TYPE_COPY,
    ] {
        let cl = new_list(ty);
        let list = cl.as_void_ptr();
        let dvt = unsafe { &*cl.vtbl };
        let vtbl = raw_vtbl(&cl);
        assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

        let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
        let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);

        // Observed call order: slot 132 then slot 131. Unconsumed trailing registers are caller
        // garbage (including out-of-width values) and must be ignored.
        assert_eq!(
            unsafe { slot132(list, 0x0000_005a, usize::MAX, 0x0000_7FFF_FFFF_FFFF) },
            S_OK
        );
        let after_132 = snapshot(&cl);
        assert_eq!(after_132.slot_132_a1, Some(0x0000_005a));
        assert_eq!(after_132.slot_132_accepted, 1);
        assert_eq!(after_132.slot_131_a1, None);
        assert_eq!(after_132.slot_131_a2, None);
        assert_eq!(after_132.slot_131_accepted, 0);

        assert_eq!(
            unsafe { slot131(list, 0x0000_0012, 0x0000_0034, usize::MAX) },
            S_OK
        );
        let after_131 = snapshot(&cl);
        assert_eq!(after_131.slot_131_a1, Some(0x0000_0012));
        assert_eq!(after_131.slot_131_a2, Some(0x0000_0034));
        assert_eq!(after_131.slot_131_accepted, 1);
        assert_eq!(after_131.slot_132_a1, Some(0x0000_005a));
        assert_eq!(after_131.slot_132_accepted, 1);

        // The field-mapped array entries dispatch to the same handlers.
        assert_eq!(
            unsafe { (dvt.xbox_discovery[72])(list, 0x0000_000c, 0, 0) },
            S_OK
        );
        assert_eq!(
            unsafe { (dvt.xbox_discovery[71])(list, 0x0000_00ab, 0x0000_00cd, 0) },
            S_OK
        );
        let after_mapped = snapshot(&cl);
        assert_eq!(after_mapped.slot_131_a1, Some(0x0000_00ab));
        assert_eq!(after_mapped.slot_131_a2, Some(0x0000_00cd));
        assert_eq!(after_mapped.slot_131_accepted, 2);
        assert_eq!(after_mapped.slot_132_a1, Some(0x0000_000c));
        assert_eq!(after_mapped.slot_132_accepted, 2);

        // List type/state is not corrupted by extension calls.
        let get_type = slot_fn!(vtbl, 8usize, GetTypeFn);
        assert_eq!(unsafe { get_type(list) }, ty);
        assert_eq!(unsafe { (dvt.get_type)(list) }, ty);
        assert_eq!(cl.ref_count(), 1);
    }
}

#[test]
fn registry_validates_this_lifecycle_and_refcount() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = raw_vtbl(&cl);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);

    // Null and fabricated pointers are refused without dereference or state mutation.
    assert_eq!(
        unsafe { slot132(std::ptr::null_mut(), 0x11, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe { slot131(std::ptr::null_mut(), 0x12, 0x34, 0) },
        E_INVALIDARG
    );
    let fabricated = 0xDEAD_BEEFusize as *mut c_void;
    assert_eq!(unsafe { slot132(fabricated, 0x11, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot131(fabricated, 0x12, 0x34, 0) }, E_INVALIDARG);
    let interior = (list as usize + 8) as *mut c_void;
    assert_eq!(unsafe { slot132(interior, 0x11, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot131(interior, 0x12, 0x34, 0) }, E_INVALIDARG);
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    // Live registered calls succeed without changing the COM refcount.
    assert_eq!(cl.ref_count(), 1);
    assert_eq!(unsafe { slot132(list, 0x5a, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x12, 0x34, 0) }, S_OK);
    assert_eq!(cl.ref_count(), 1);
    assert_eq!(snapshot(&cl).slot_131_accepted, 1);
    assert_eq!(snapshot(&cl).slot_132_accepted, 1);

    // An extra QueryInterface/AddRef keeps the live registration usable; releasing it returns to
    // the original refcount and final release unregisters.
    let mut out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (dvt.unknown.query_interface)(list, &IID_ID3D12GRAPHICS_COMMAND_LIST, &mut out) },
        S_OK
    );
    assert_eq!(out, list);
    assert_eq!(cl.ref_count(), 2);
    assert_eq!(unsafe { slot132(list, 0x5b, 0, 0) }, S_OK);
    assert_eq!(cl.ref_count(), 2);
    assert_eq!(unsafe { (dvt.unknown.release)(out) }, 1);
    assert_eq!(cl.ref_count(), 1);
    assert_eq!(unsafe { slot131(list, 0x13, 0x35, 0) }, S_OK);
    assert_eq!(cl.ref_count(), 1);

    // Two live lists track state independently.
    let a = new_list(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let b = new_list(D3D12_COMMAND_LIST_TYPE_COPY);
    let a_list = a.as_void_ptr();
    let b_list = b.as_void_ptr();
    let vtbl_a = raw_vtbl(&a);
    let vtbl_b = raw_vtbl(&b);
    let a131 = slot_fn!(vtbl_a, 131usize, XboxGraphicsCommandListExtensionFn);
    let b132 = slot_fn!(vtbl_b, 132usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(unsafe { a131(a_list, 0x21, 0x43, 0) }, S_OK);
    assert_eq!(unsafe { b132(b_list, 0x65, 0, 0) }, S_OK);
    let snap_a = snapshot(&a);
    let snap_b = snapshot(&b);
    assert_eq!(snap_a.slot_131_a1, Some(0x21));
    assert_eq!(snap_a.slot_131_a2, Some(0x43));
    assert_eq!(snap_a.slot_132_a1, None);
    assert_eq!(snap_a.slot_131_accepted, 1);
    assert_eq!(snap_a.slot_132_accepted, 0);
    assert_eq!(snap_b.slot_131_a1, None);
    assert_eq!(snap_b.slot_132_a1, Some(0x65));
    assert_eq!(snap_b.slot_131_accepted, 0);
    assert_eq!(snap_b.slot_132_accepted, 1);
    drop(a);
    drop(b);

    // Stale pointer after final ComPtr drop is refused without dereference and before any new
    // allocation can reuse the address.
    let stale_addr: usize;
    let stale_vtbl: *const usize;
    {
        let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
        stale_vtbl = raw_vtbl(&cl);
        let list = cl.as_void_ptr();
        let slot132 = slot_fn!(stale_vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
        assert_eq!(unsafe { slot132(list, 0x5a, 0, 0) }, S_OK);
        stale_addr = list as usize;
    }
    let stale = stale_addr as *mut c_void;
    let stale_131 = slot_fn!(stale_vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let stale_132 = slot_fn!(stale_vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(unsafe { stale_132(stale, 0x5a, 0, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { stale_131(stale, 0x12, 0x34, 0) }, E_INVALIDARG);
}

#[test]
fn argument_validation_rejects_out_of_width_and_ignores_trailing_registers() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);

    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    if let Ok(overflow) = usize::try_from(u64::from(u32::MAX) + 1) {
        let ptr_shaped = 0x0000_7FFF_DEAD_BEEFusize;
        for bad in [overflow, usize::MAX, ptr_shaped] {
            assert_eq!(unsafe { slot132(list, bad, 0, 0) }, E_INVALIDARG);
            assert_eq!(unsafe { slot132(list, bad, 0x34, 0x56) }, E_INVALIDARG);
            assert_eq!(unsafe { slot131(list, bad, 0x34, 0) }, E_INVALIDARG);
            assert_eq!(unsafe { slot131(list, 0x12, bad, 0) }, E_INVALIDARG);
            assert_eq!(unsafe { slot131(list, bad, bad, 0) }, E_INVALIDARG);
        }
    }
    // Refusals never mutate tracked state or counts.
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    // Legal synthetic 32-bit scalar values (including edges) are accepted; trailing registers
    // stay ignored even when they carry out-of-width garbage.
    for v in [0u32, 1, 0x0000_005a, u32::MAX] {
        assert_eq!(
            unsafe { slot132(list, v as usize, 0x0000_7FFF_DEAD_BEEFusize, usize::MAX,) },
            S_OK
        );
    }
    let s = snapshot(&cl);
    assert_eq!(s.slot_132_a1, Some(u32::MAX));
    assert_eq!(s.slot_132_accepted, 4);
    assert_eq!(s.slot_131_a1, None);
    assert_eq!(s.slot_131_accepted, 0);

    assert_eq!(
        unsafe { slot131(list, 0x0000_0012, 0x0000_0034, usize::MAX) },
        S_OK
    );
    assert_eq!(
        unsafe { slot131(list, 0, u32::MAX as usize, 0x0000_7FFF_DEAD_BEEFusize) },
        S_OK
    );
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0));
    assert_eq!(s.slot_131_a2, Some(u32::MAX));
    assert_eq!(s.slot_131_accepted, 2);

    // A pointer-shaped 32-bit scalar sentinel is treated as an opaque scalar and never
    // dereferenced.
    assert_eq!(
        unsafe { slot132(list, 0xDEAD_BEEF_u32 as usize, 0, 0) },
        S_OK
    );
    assert_eq!(snapshot(&cl).slot_132_a1, Some(0xDEAD_BEEF));
}

#[test]
fn discovery_tail_remains_bounded_e_notimpl_for_other_slots() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let dvt = unsafe { &*cl.vtbl };
    let vtbl = raw_vtbl(&cl);
    let this_sentinel = 0xDEAD_BEEFusize as *mut c_void;

    let mut other_slots = 0usize;
    for i in 0..XBOX_CMDLIST_EXT_SLOT_COUNT {
        if i == 71 || i == 72 {
            continue;
        }
        other_slots += 1;
        let slot = XBOX_CMDLIST_EXT_BASE_SLOT as usize + i;
        let raw = unsafe { *vtbl.add(slot) };
        assert_ne!(raw, 0, "discovery slot {slot} is null");
        assert_eq!(raw, dvt.xbox_discovery[i] as usize);
        let f = slot_fn!(vtbl, slot, XboxGraphicsCommandListExtensionFn);
        for _ in 0..2 {
            assert_eq!(
                unsafe {
                    f(
                        this_sentinel,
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
    }
    assert_eq!(other_slots, 78);

    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    let list = cl.as_void_ptr();
    assert_eq!(unsafe { slot132(list, 0x11, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x12, 0x34, 0) }, S_OK);
    assert_ne!(unsafe { slot132(list, 0x11, 0, 0) }, E_NOTIMPL);
    assert_ne!(unsafe { slot131(list, 0x12, 0x34, 0) }, E_NOTIMPL);
    assert_eq!(
        unsafe { slot132(std::ptr::null_mut(), 0, 0, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { slot131(this_sentinel, 0, 0, 0) }, E_INVALIDARG);

    // Repeated generic discovery calls with varying garbage never change their E_NOTIMPL result
    // regardless of first-hit tracing state.
    let slot60 = slot_fn!(vtbl, 60usize, XboxGraphicsCommandListExtensionFn);
    for _ in 0..4 {
        assert_eq!(
            unsafe { slot60(this_sentinel, usize::MAX, usize::MAX, usize::MAX) },
            E_NOTIMPL
        );
    }
}

#[test]
fn tracked_state_order_repeated_calls_reset_clear_and_close() {
    let cl = new_list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let list = cl.as_void_ptr();
    let vtbl = raw_vtbl(&cl);
    let slot131 = slot_fn!(vtbl, 131usize, XboxGraphicsCommandListExtensionFn);
    let slot132 = slot_fn!(vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    let close = slot_fn!(vtbl, 9usize, CloseFn);
    let reset = slot_fn!(vtbl, 10usize, ResetFn);
    let clear_state = slot_fn!(vtbl, 11usize, ClearStateFn);
    let get_type = slot_fn!(vtbl, 8usize, GetTypeFn);

    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());

    // Observed order 132 then 131; repeated calls update last values and counts.
    assert_eq!(unsafe { slot132(list, 0x0000_0099, 0, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, None);
    assert_eq!(s.slot_131_a2, None);
    assert_eq!(s.slot_131_accepted, 0);
    assert_eq!(s.slot_132_a1, Some(0x0000_0099));
    assert_eq!(s.slot_132_accepted, 1);

    assert_eq!(unsafe { slot131(list, 0x0000_0011, 0x0000_0022, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0x0000_0011));
    assert_eq!(s.slot_131_a2, Some(0x0000_0022));
    assert_eq!(s.slot_131_accepted, 1);
    assert_eq!(s.slot_132_a1, Some(0x0000_0099));
    assert_eq!(s.slot_132_accepted, 1);

    assert_eq!(unsafe { slot132(list, 0x0000_00aa, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x0000_0033, 0x0000_0044, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0x0000_0033));
    assert_eq!(s.slot_131_a2, Some(0x0000_0044));
    assert_eq!(s.slot_131_accepted, 2);
    assert_eq!(s.slot_132_a1, Some(0x0000_00aa));
    assert_eq!(s.slot_132_accepted, 2);

    // Independent second list.
    let other = new_list(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let other_list = other.as_void_ptr();
    let other_vtbl = raw_vtbl(&other);
    let other132 = slot_fn!(other_vtbl, 132usize, XboxGraphicsCommandListExtensionFn);
    assert_eq!(unsafe { other132(other_list, 0x0000_0055, 0, 0) }, S_OK);
    let other_snap = snapshot(&other);
    assert_eq!(other_snap.slot_131_a1, None);
    assert_eq!(other_snap.slot_131_accepted, 0);
    assert_eq!(other_snap.slot_132_a1, Some(0x0000_0055));
    assert_eq!(other_snap.slot_132_accepted, 1);
    assert_eq!(snapshot(&cl).slot_131_a1, Some(0x0000_0033));
    assert_eq!(snapshot(&cl).slot_132_a1, Some(0x0000_00aa));
    drop(other);

    // Close succeeds, segments remain collectible, and extension calls remain accepted on the
    // still-live object without corrupting closed state or list type.
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(unsafe { close(list) }, S_OK);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(unsafe { close(list) }, E_INVALIDARG);
    assert_eq!(unsafe { slot132(list, 0x0000_0066, 0, 0) }, S_OK);
    let s = snapshot(&cl);
    assert_eq!(s.slot_131_a1, Some(0x0000_0033));
    assert_eq!(s.slot_131_a2, Some(0x0000_0044));
    assert_eq!(s.slot_131_accepted, 2);
    assert_eq!(s.slot_132_a1, Some(0x0000_0066));
    assert_eq!(s.slot_132_accepted, 3);
    assert!(cl.state.collect_closed_segments().is_some());
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);

    // Reset clears tracked state.
    assert_eq!(
        unsafe { reset(list, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(cl.state.collect_closed_segments().is_none());

    // Accepted calls after reset start fresh; ClearState clears tracked state again.
    assert_eq!(unsafe { slot132(list, 0x0000_0077, 0, 0) }, S_OK);
    assert_eq!(unsafe { slot131(list, 0x0000_0088, 0x0000_0099, 0) }, S_OK);
    let before_clear = snapshot(&cl);
    assert_eq!(before_clear.slot_131_a1, Some(0x0000_0088));
    assert_eq!(before_clear.slot_132_a1, Some(0x0000_0077));
    assert_eq!(before_clear.slot_131_accepted, 1);
    assert_eq!(before_clear.slot_132_accepted, 1);
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    unsafe { clear_state(list, std::ptr::null_mut()) };
    assert_eq!(snapshot(&cl), XboxCmdlistExtStateSnapshot::default());
    assert_eq!(unsafe { get_type(list) }, D3D12_COMMAND_LIST_TYPE_DIRECT);

    assert_eq!(unsafe { slot132(list, 0x0000_00bb, 0, 0) }, S_OK);
    assert_eq!(snapshot(&cl).slot_132_a1, Some(0x0000_00bb));
    assert_eq!(snapshot(&cl).slot_132_accepted, 1);
    assert_eq!(snapshot(&cl).slot_131_accepted, 0);
}
