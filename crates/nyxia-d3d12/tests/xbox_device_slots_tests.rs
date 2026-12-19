//! Clean-room synthetic tests for Xbox-origin `ID3D12Device` slot 61 (`CreateSamplerX`)
//! and slot 74 (`MapVirtualMemoryX`), plus Windows-origin preservation of `CreateMetaCommand`
//! and `ShaderCacheControl`.
//!
//! All descriptors, addresses, handles, and host values are synthetic.

use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{AddressMode, BorderColor, CompareOp, Descriptor, Filter};
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOTIMPL, E_POINTER, HRESULT, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE11,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, XboxVirtualMemoryMapping};
use nyxia_d3d12::heap::{CpuDescriptorSlot, ID3D12DescriptorHeap};
use nyxia_d3d12::trace::{
    format_xbox_create_sampler_x_trace, format_xbox_map_virtual_memory_x_trace, guid_to_bytes,
};
use nyxia_d3d12::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_SAMPLER_DESC_X, d3d12_sampler_x_to_gantry,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

type SlotFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT;

fn make_ctx(host: Arc<dyn HostGpu>) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn with_windows_device<R>(f: impl FnOnce(*mut c_void) -> R) -> R {
    let ctx = make_ctx(Arc::new(MockHost::new()));
    let _guard = ctx.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `IID_ID3D12DEVICE11` is a static GUID and `dev_ptr` is writable.
    let hr = unsafe {
        win64_d3d12_create_device(
            std::ptr::null_mut(),
            0xB000,
            &IID_ID3D12DEVICE11,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    let out = f(dev_ptr);
    // SAFETY: Released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    out
}

fn with_xbox_device<R>(f: impl FnOnce(*mut c_void) -> R) -> R {
    let ctx = make_ctx(Arc::new(MockHost::new()));
    let _guard = ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `riid` is a valid 16-byte IID and `dev_ptr` is writable.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    let out = f(dev_ptr);
    // SAFETY: Released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    out
}

macro_rules! slot_fn {
    ($dev:expr, $slot:expr, $ty:ty) => {{
        let vtbl = unsafe { *($dev as *const *const usize) };
        let raw = unsafe { *vtbl.add($slot) };
        // SAFETY: Reads the live vtable entry word at `$slot` and transmutes to its ABI type.
        unsafe { transmute::<usize, $ty>(raw) }
    }};
}

fn create_descriptor_heap(dev_ptr: *mut c_void, ty: u32, num_descriptors: u32) -> *mut c_void {
    // SAFETY: `dev_ptr` is a live `ID3D12Device`.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev_ptr,
            &desc,
            &IID_ID3D12DESCRIPTOR_HEAP,
            &mut heap_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!heap_ptr.is_null());
    heap_ptr
}

fn heap_cpu_start(heap_ptr: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: `heap_ptr` is a live `ID3D12DescriptorHeap`.
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) }
}

fn read_heap_slot(heap_ptr: *mut c_void, slot: usize) -> CpuDescriptorSlot {
    // SAFETY: `heap_ptr` is a live `ID3D12DescriptorHeap`.
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    let slots = heap.state.entry.slots.read().expect("slots lock");
    slots[slot]
}

#[test]
fn sampler_desc_x_layout_matches_contract() {
    assert_eq!(size_of::<D3D12_SAMPLER_DESC_X>(), 0x54);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, flags), 0x00);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, min_filter), 0x04);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, mag_filter), 0x08);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, mip_filter), 0x0C);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, reduction), 0x10);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, filter_mode_flags), 0x14);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, address_u), 0x18);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, address_v), 0x1C);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, address_w), 0x20);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, min_lod), 0x24);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, max_lod), 0x28);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, reserved0), 0x2C);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, mip_lod_bias), 0x30);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, max_anisotropy), 0x34);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, reserved1), 0x38);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, comparison_func), 0x40);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC_X, border_color), 0x44);
}

#[test]
fn sampler_x_conversion_sanitizes_enums_aniso_and_lods() {
    let point = D3D12_SAMPLER_DESC_X {
        min_filter: 0,
        mag_filter: 0,
        mip_filter: 0,
        address_u: 3,
        address_v: 4,
        address_w: 5,
        max_anisotropy: 12,
        border_color: [1.0, 1.0, 1.0, 1.0],
        min_lod: 1.0,
        max_lod: 8.0,
        mip_lod_bias: -0.5,
        ..Default::default()
    };
    let s = d3d12_sampler_x_to_gantry(&point);
    assert_eq!(s.filter, Filter::Nearest);
    assert_eq!(s.mip_filter, Filter::Nearest);
    assert_eq!(s.address_u, AddressMode::Clamp);
    assert_eq!(s.address_v, AddressMode::Border);
    assert_eq!(s.address_w, AddressMode::MirrorOnce);
    assert_eq!(s.max_anisotropy, 1);
    assert_eq!(s.compare, None);
    assert_eq!(s.border_color, BorderColor::OpaqueWhite);
    assert_eq!(s.min_lod, 1.0);
    assert_eq!(s.max_lod, 8.0);
    assert_eq!(s.mip_lod_bias, -0.5);

    let aniso_cmp = D3D12_SAMPLER_DESC_X {
        min_filter: 2,
        mag_filter: 2,
        mip_filter: 1,
        reduction: 1,
        comparison_func: 2, // Less
        address_u: 99,      // Unknown -> Clamp
        address_v: 0,       // Unknown -> Clamp
        address_w: 2,       // Mirror
        max_anisotropy: 32, // Clamped to 16
        border_color: [0.0, 0.0, 0.0, 1.0],
        min_lod: f32::NAN,
        max_lod: f32::INFINITY,
        mip_lod_bias: f32::NEG_INFINITY,
        ..Default::default()
    };
    let s2 = d3d12_sampler_x_to_gantry(&aniso_cmp);
    assert_eq!(s2.filter, Filter::Linear);
    assert_eq!(s2.mip_filter, Filter::Linear);
    assert_eq!(s2.max_anisotropy, 16);
    assert_eq!(s2.compare, Some(CompareOp::Less));
    assert_eq!(s2.address_u, AddressMode::Clamp);
    assert_eq!(s2.address_v, AddressMode::Clamp);
    assert_eq!(s2.address_w, AddressMode::Mirror);
    assert_eq!(s2.border_color, BorderColor::OpaqueBlack);
    assert_eq!(s2.min_lod, 0.0);
    assert_eq!(s2.max_lod, f32::MAX);
    assert_eq!(s2.mip_lod_bias, 0.0);

    let bad_cmp_and_aniso_zero = D3D12_SAMPLER_DESC_X {
        min_filter: 99, // Unknown -> Linear
        mag_filter: 3,  // Aniso
        mip_filter: 99, // Unknown -> Linear
        reduction: 1,
        comparison_func: 0, // Invalid -> Never
        max_anisotropy: 0,  // Clamped to 1
        min_lod: 4.0,
        max_lod: 2.0, // Inverted -> clamped up to min_lod
        ..Default::default()
    };
    let s3 = d3d12_sampler_x_to_gantry(&bad_cmp_and_aniso_zero);
    assert_eq!(s3.filter, Filter::Linear);
    assert_eq!(s3.mip_filter, Filter::Linear);
    assert_eq!(s3.max_anisotropy, 1);
    assert_eq!(s3.compare, Some(CompareOp::Never));
    assert_eq!(s3.min_lod, 4.0);
    assert_eq!(s3.max_lod, 4.0);
}

#[test]
fn xbox_slot74_maps_virtual_range_and_validates_inputs() {
    with_xbox_device(|dev_ptr| {
        let slot74 = slot_fn!(dev_ptr, 74, SlotFn);
        let backing = vec![0u8; 65_536 * 4];
        let va = backing.as_ptr() as usize;

        // Valid call ignores garbage in upper 32 bits of `num_pages` (r8).
        let mut out = 0xDEAD_BEEF_u64;
        let hr = unsafe {
            slot74(
                dev_ptr,
                va,
                0xABCD_0000_0000_0004usize,
                std::ptr::from_mut(&mut out) as usize,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(out, va as u64);

        // Verify recorded mapping in DeviceState.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        {
            let mappings = dev.state.xbox_virtual_mappings.lock().expect("lock");
            assert_eq!(
                mappings.as_slice(),
                &[XboxVirtualMemoryMapping {
                    va: va as u64,
                    num_pages: 4,
                    byte_len: 4 * 65_536,
                }]
            );
        }

        // Null `p_out` -> E_POINTER.
        assert_eq!(unsafe { slot74(dev_ptr, va, 2, 0) }, E_POINTER);

        // Misaligned `p_out` -> E_INVALIDARG without dereferencing.
        assert_eq!(unsafe { slot74(dev_ptr, va, 2, 0x1001) }, E_INVALIDARG);

        // Null VA -> E_INVALIDARG and zeroes `*p_out`.
        out = 0xCAFE_BABE_u64;
        assert_eq!(
            unsafe { slot74(dev_ptr, 0, 2, std::ptr::from_mut(&mut out) as usize) },
            E_INVALIDARG
        );
        assert_eq!(out, 0);

        // Zero pages (even with non-zero upper 32 bits) -> E_INVALIDARG and zeroes `*p_out`.
        out = 0x1234_5678_u64;
        assert_eq!(
            unsafe {
                slot74(
                    dev_ptr,
                    va,
                    0xFFFF_0000_0000_0000usize,
                    std::ptr::from_mut(&mut out) as usize,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(out, 0);

        // Null device -> E_INVALIDARG and zeroes `*p_out`.
        out = 0x9999_u64;
        assert_eq!(
            unsafe {
                slot74(
                    std::ptr::null_mut(),
                    va,
                    1,
                    std::ptr::from_mut(&mut out) as usize,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(out, 0);

        // Only the valid mapping should have been recorded.
        assert_eq!(
            dev.state.xbox_virtual_mappings.lock().expect("lock").len(),
            1
        );
    });
}

#[test]
fn windows_slot74_remains_notimpl_and_xbox_thunk_rejects_windows_origin() {
    let xbox_slot74 = with_xbox_device(|dev_ptr| slot_fn!(dev_ptr, 74, SlotFn));

    with_windows_device(|dev_ptr| {
        let win_slot74 = slot_fn!(dev_ptr, 74, SlotFn);
        assert_eq!(unsafe { win_slot74(dev_ptr, 0x1000_0000, 4, 0) }, E_NOTIMPL);

        let mut out = 0x5555_u64;
        assert_eq!(
            unsafe {
                xbox_slot74(
                    dev_ptr,
                    0x1000_0000,
                    4,
                    std::ptr::from_mut(&mut out) as usize,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(out, 0);
    });
}

#[test]
fn xbox_slot61_creates_and_copies_sampler_descriptor() {
    with_xbox_device(|dev_ptr| {
        let slot61 = slot_fn!(dev_ptr, 61, SlotFn);
        let src_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4);
        let dst_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4);
        let cbv_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4);
        let src_handle = heap_cpu_start(src_heap);
        let dst_handle = heap_cpu_start(dst_heap);
        let cbv_handle = heap_cpu_start(cbv_heap);

        let desc_x = D3D12_SAMPLER_DESC_X {
            min_filter: 2,
            mag_filter: 2,
            mip_filter: 1,
            reduction: 1,
            address_u: 1,
            address_v: 3,
            address_w: 4,
            min_lod: 0.5,
            max_lod: 10.0,
            mip_lod_bias: 0.25,
            max_anisotropy: 24, // clamped to 16
            comparison_func: 4, // LessEqual
            border_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        let expected = d3d12_sampler_x_to_gantry(&desc_x);

        let hr = unsafe {
            slot61(
                dev_ptr,
                std::ptr::from_ref(&desc_x) as usize,
                src_handle.ptr,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(
            read_heap_slot(src_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Sampler(expected))
        );

        // Copy via CopyDescriptorsSimple into another sampler heap.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev_ptr,
                1,
                dst_handle,
                src_handle,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            );
        }
        assert_eq!(
            read_heap_slot(dst_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Sampler(expected))
        );

        // Null desc, wrong heap type, and invalid device are handled safely.
        assert_eq!(
            unsafe { slot61(dev_ptr, 0, src_handle.ptr, 0) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                slot61(
                    dev_ptr,
                    std::ptr::from_ref(&desc_x) as usize,
                    cbv_handle.ptr,
                    0,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                slot61(
                    std::ptr::null_mut(),
                    std::ptr::from_ref(&desc_x) as usize,
                    src_handle.ptr,
                    0,
                )
            },
            E_INVALIDARG
        );

        // Slot 0 was not clobbered by rejected calls.
        assert_eq!(
            read_heap_slot(src_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Sampler(expected))
        );

        unsafe {
            assert_eq!(com_release(cbv_heap), 0);
            assert_eq!(com_release(dst_heap), 0);
            assert_eq!(com_release(src_heap), 0);
        }
    });
}

#[test]
fn windows_slot61_remains_notimpl_and_xbox_thunk_rejects_windows_origin() {
    let xbox_slot61 = with_xbox_device(|dev_ptr| slot_fn!(dev_ptr, 61, SlotFn));

    with_windows_device(|dev_ptr| {
        let win_slot61 = slot_fn!(dev_ptr, 61, SlotFn);
        assert_eq!(unsafe { win_slot61(dev_ptr, 0, 0, 0) }, E_NOTIMPL);

        let desc_x = D3D12_SAMPLER_DESC_X::default();
        assert_eq!(
            unsafe { xbox_slot61(dev_ptr, std::ptr::from_ref(&desc_x) as usize, 0, 0) },
            E_INVALIDARG
        );
    });
}

#[test]
fn trace_formatters_include_slots_and_key_fields() {
    let map_line = format_xbox_map_virtual_memory_x_trace(
        std::ptr::null_mut(),
        0x1000_0000,
        2,
        131_072,
        0x1000_0000,
        S_OK,
    );
    assert!(map_line.contains("slot=74"));
    assert!(map_line.contains("va=0x10000000"));
    assert!(map_line.contains("numPages=2"));
    assert!(map_line.contains("bytes=131072"));
    assert!(map_line.contains("out=0x10000000"));

    let desc_x = D3D12_SAMPLER_DESC_X {
        min_filter: 1,
        mag_filter: 2,
        mip_filter: 0,
        address_u: 3,
        address_v: 1,
        address_w: 4,
        max_anisotropy: 8,
        ..Default::default()
    };
    let smp_line = format_xbox_create_sampler_x_trace(
        std::ptr::null_mut(),
        Some(&desc_x),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x2000 },
        "written",
        S_OK,
    );
    assert!(smp_line.contains("slot=61"));
    assert!(smp_line.contains("dest=0x2000"));
    assert!(smp_line.contains("filter=(1,2,0)"));
    assert!(smp_line.contains("addr=(3,1,4)"));
    assert!(smp_line.contains("aniso=8"));
    assert!(smp_line.contains("written"));
}
