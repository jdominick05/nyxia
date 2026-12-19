//! Clean-room synthetic tests for `ID3D12CommandAllocator` Xbox extension slot 9
//! and safe discovery tail slots `10..=15`.
//!
//! Uses only `MockHost`, synthetic sentinel values, and public vtable layouts.
//! No test mutates process environment variables, dereferences bogus pointers,
//! or requires a GPU.

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::allocator::{
    ID3D12CommandAllocator, ID3D12CommandAllocatorVtbl, XBOX_ALLOCATOR_EXT_BASE_SLOT,
    XBOX_ALLOCATOR_EXT_SLOT_COUNT, XboxCommandAllocatorExtFn, new_command_allocator,
    new_command_allocator_for_origin,
};
use nyxia_d3d12::com::{
    ComPtr, E_INVALIDARG, E_NOTIMPL, HRESULT, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DEVICE,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device};
use nyxia_d3d12::dxgi::FrameSink;
use nyxia_d3d12::exports::{
    D3D12RuntimeContext, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D_FEATURE_LEVEL_11_0, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
};

fn raw_vtbl(alloc: &ComPtr<ID3D12CommandAllocator>) -> *const usize {
    // SAFETY: Live allocator COM object begins with a pointer to its vtable.
    unsafe { *(alloc.as_void_ptr() as *const *const usize) }
}

unsafe fn ext_slot_fn(vtbl: *const usize, slot: usize) -> XboxCommandAllocatorExtFn {
    // SAFETY: Caller passes a valid allocator vtable pointer and slot in 9..=15.
    unsafe { std::mem::transmute::<usize, XboxCommandAllocatorExtFn>(*vtbl.add(slot)) }
}

unsafe fn create_allocator_from_device(
    dev_raw: *mut c_void,
    list_type: u32,
) -> ComPtr<ID3D12CommandAllocator> {
    let dev = unsafe { &*(dev_raw as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_command_allocator)(
            dev_raw,
            list_type,
            &IID_ID3D12COMMAND_ALLOCATOR,
            &mut alloc_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!alloc_ptr.is_null());
    // SAFETY: `CreateCommandAllocator` returned an owned refcount-1 allocator matching the IID.
    unsafe { ComPtr::from_raw_owned(alloc_ptr as *mut ID3D12CommandAllocator) }
}

unsafe fn release_device(dev_raw: *mut c_void) {
    let dev = unsafe { &*(dev_raw as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    unsafe {
        (dvt.unknown.release)(dev_raw);
    }
}

#[test]
fn allocator_vtable_layout_and_distinct_xbox_slots() {
    assert_eq!(XBOX_ALLOCATOR_EXT_BASE_SLOT, 9);
    assert_eq!(XBOX_ALLOCATOR_EXT_SLOT_COUNT, 7);
    assert_eq!(size_of::<ID3D12CommandAllocatorVtbl>(), 16 * 8);
    assert_eq!(align_of::<ID3D12CommandAllocatorVtbl>(), 8);

    assert_eq!(offset_of!(ID3D12CommandAllocatorVtbl, unknown), 0x00);
    assert_eq!(offset_of!(IUnknownVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IUnknownVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IUnknownVtbl, release), 0x10);
    assert_eq!(
        offset_of!(ID3D12CommandAllocatorVtbl, get_private_data),
        0x18
    );
    assert_eq!(
        offset_of!(ID3D12CommandAllocatorVtbl, set_private_data),
        0x20
    );
    assert_eq!(
        offset_of!(ID3D12CommandAllocatorVtbl, set_private_data_interface),
        0x28
    );
    assert_eq!(offset_of!(ID3D12CommandAllocatorVtbl, set_name), 0x30);
    assert_eq!(offset_of!(ID3D12CommandAllocatorVtbl, get_device), 0x38);
    assert_eq!(offset_of!(ID3D12CommandAllocatorVtbl, reset), 0x40);
    assert_eq!(offset_of!(ID3D12CommandAllocatorVtbl, xbox_ext), 0x48);

    let win_alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let xbox_alloc =
        new_command_allocator_for_origin(D3D12_COMMAND_LIST_TYPE_DIRECT, DeviceOrigin::Xbox);

    assert_eq!(win_alloc.state.device_origin, DeviceOrigin::Windows);
    assert_eq!(xbox_alloc.state.device_origin, DeviceOrigin::Xbox);

    let win_vtbl = raw_vtbl(&win_alloc);
    let xbox_vtbl = raw_vtbl(&xbox_alloc);

    let mut distinct_xbox = HashSet::new();
    for i in 0..XBOX_ALLOCATOR_EXT_SLOT_COUNT {
        let slot = XBOX_ALLOCATOR_EXT_BASE_SLOT as usize + i;
        let addr = unsafe { *xbox_vtbl.add(slot) };
        assert_ne!(addr, 0, "Xbox vtable slot {slot} must be non-null");
        assert!(
            distinct_xbox.insert(addr),
            "Xbox vtable slot {slot} must have a distinct function pointer"
        );
    }
    assert_eq!(distinct_xbox.len(), XBOX_ALLOCATOR_EXT_SLOT_COUNT);

    let win_slot9 = unsafe { *win_vtbl.add(9) };
    let xbox_slot9 = unsafe { *xbox_vtbl.add(9) };
    assert_ne!(win_slot9, xbox_slot9);

    let win_reset = unsafe { (*win_alloc.vtbl).reset };
    let xbox_reset = unsafe { (*xbox_alloc.vtbl).reset };
    assert_eq!(unsafe { win_reset(win_alloc.as_void_ptr()) }, S_OK);
    assert_eq!(unsafe { xbox_reset(xbox_alloc.as_void_ptr()) }, S_OK);
}

#[test]
fn xbox_slot_9_registers_updates_clears_and_validates_this() {
    let alloc =
        new_command_allocator_for_origin(D3D12_COMMAND_LIST_TYPE_DIRECT, DeviceOrigin::Xbox);
    let raw = alloc.as_void_ptr();
    let slot9 = unsafe { ext_slot_fn(raw_vtbl(&alloc), 9) };

    assert_eq!(alloc.state.allocation_callback(), None);

    const CB_A: usize = 0x1111_0000;
    const CTX_A: usize = 0x2222_0000;
    const CB_B: usize = 0x3333_0000;

    // Register non-null callback and context.
    assert_eq!(unsafe { slot9(raw, CB_A, CTX_A, 0) }, S_OK);
    assert_eq!(alloc.state.allocation_callback(), Some((CB_A, CTX_A)));

    // Update callback with null context.
    assert_eq!(unsafe { slot9(raw, CB_B, 0, 0) }, S_OK);
    assert_eq!(alloc.state.allocation_callback(), Some((CB_B, 0)));

    // Clear callback when callback pointer is zero (even if context is non-zero).
    assert_eq!(unsafe { slot9(raw, 0, CTX_A, 0) }, S_OK);
    assert_eq!(alloc.state.allocation_callback(), None);

    // Reject null, fabricated, and interior pointers without dereferencing.
    let bogus = 0x0000_0000_0001_2340usize as *mut c_void;
    let interior = (raw as usize + 8) as *mut c_void;
    assert_eq!(
        unsafe { slot9(std::ptr::null_mut(), CB_A, CTX_A, 0) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { slot9(bogus, CB_A, CTX_A, 0) }, E_INVALIDARG);
    assert_eq!(unsafe { slot9(interior, CB_A, CTX_A, 0) }, E_INVALIDARG);

    // Calling Xbox slot 9 on a live Windows-origin allocator returns E_NOTIMPL without mutating.
    let win_alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let win_raw = win_alloc.as_void_ptr();
    assert_eq!(unsafe { slot9(win_raw, CB_A, CTX_A, 0) }, E_NOTIMPL);
    assert_eq!(win_alloc.state.allocation_callback(), None);

    // Reject dropped allocator pointer.
    drop(alloc);
    assert_eq!(unsafe { slot9(raw, CB_A, CTX_A, 0) }, E_INVALIDARG);
}

#[test]
fn windows_slots_9_through_15_return_notimpl_without_mutation() {
    let alloc = new_command_allocator(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let raw = alloc.as_void_ptr();
    let vtbl = raw_vtbl(&alloc);
    let bogus = 0x0000_0000_0005_6780usize as *mut c_void;

    for slot in 9..=15usize {
        let f = unsafe { ext_slot_fn(vtbl, slot) };
        let hr_live: HRESULT = unsafe { f(raw, 0x1000, 0x2000, 0x3000) };
        let hr_null: HRESULT = unsafe { f(std::ptr::null_mut(), 0x1000, 0x2000, 0x3000) };
        let hr_bogus: HRESULT = unsafe { f(bogus, 0x1000, 0x2000, 0x3000) };
        assert_eq!(hr_live, E_NOTIMPL, "Windows slot {slot} live");
        assert_eq!(hr_null, E_NOTIMPL, "Windows slot {slot} null");
        assert_eq!(hr_bogus, E_NOTIMPL, "Windows slot {slot} bogus");
    }

    assert_eq!(alloc.state.allocation_callback(), None);
}

#[test]
fn xbox_slots_10_through_15_return_notimpl_safely() {
    let alloc =
        new_command_allocator_for_origin(D3D12_COMMAND_LIST_TYPE_DIRECT, DeviceOrigin::Xbox);
    let raw = alloc.as_void_ptr();
    let vtbl = raw_vtbl(&alloc);
    let bogus = 0x0000_0000_0009_abc0usize as *mut c_void;

    // Seed slot 9 state and confirm tail stubs never mutate it.
    let slot9 = unsafe { ext_slot_fn(vtbl, 9) };
    assert_eq!(unsafe { slot9(raw, 0x4444_0000, 0x5555_0000, 0) }, S_OK);

    for slot in 10..=15usize {
        let f = unsafe { ext_slot_fn(vtbl, slot) };
        assert_eq!(
            unsafe { f(raw, 0x10, 0x20, 0x30) },
            E_NOTIMPL,
            "Xbox slot {slot} live"
        );
        assert_eq!(
            unsafe { f(std::ptr::null_mut(), 0x10, 0x20, 0x30) },
            E_NOTIMPL,
            "Xbox slot {slot} null"
        );
        assert_eq!(
            unsafe { f(bogus, 0x10, 0x20, 0x30) },
            E_NOTIMPL,
            "Xbox slot {slot} bogus"
        );
    }

    assert_eq!(
        alloc.state.allocation_callback(),
        Some((0x4444_0000, 0x5555_0000))
    );
}

#[test]
fn device_create_command_allocator_propagates_device_origin() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let riid_bytes = guid_to_bytes(&IID_ID3D12DEVICE);

    let mut win_dev: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                D3D_FEATURE_LEVEL_11_0,
                &IID_ID3D12DEVICE,
                &mut win_dev,
            )
        },
        S_OK
    );
    assert!(!win_dev.is_null());

    let mut xbox_dev: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut xbox_dev,
            )
        },
        S_OK
    );
    assert!(!xbox_dev.is_null());

    let win_alloc =
        unsafe { create_allocator_from_device(win_dev, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    let xbox_alloc =
        unsafe { create_allocator_from_device(xbox_dev, D3D12_COMMAND_LIST_TYPE_DIRECT) };

    assert_eq!(win_alloc.state.device_origin, DeviceOrigin::Windows);
    assert_eq!(xbox_alloc.state.device_origin, DeviceOrigin::Xbox);

    let win_slot9 = unsafe { ext_slot_fn(raw_vtbl(&win_alloc), 9) };
    let xbox_slot9 = unsafe { ext_slot_fn(raw_vtbl(&xbox_alloc), 9) };

    assert_eq!(
        unsafe { win_slot9(win_alloc.as_void_ptr(), 0x1111_0000, 0x2222_0000, 0) },
        E_NOTIMPL
    );
    assert_eq!(win_alloc.state.allocation_callback(), None);

    assert_eq!(
        unsafe { xbox_slot9(xbox_alloc.as_void_ptr(), 0x1111_0000, 0x2222_0000, 0) },
        S_OK
    );
    assert_eq!(
        xbox_alloc.state.allocation_callback(),
        Some((0x1111_0000, 0x2222_0000))
    );

    drop(win_alloc);
    drop(xbox_alloc);
    unsafe {
        release_device(win_dev);
        release_device(xbox_dev);
    }
}
