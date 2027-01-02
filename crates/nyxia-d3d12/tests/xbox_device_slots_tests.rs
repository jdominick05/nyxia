//! Clean-room synthetic tests for Xbox-origin `ID3D12Device` slot 61 (`CreateSamplerX`)
//! and slot 74 (`MapVirtualMemoryX`), plus Windows-origin preservation of `CreateMetaCommand`
//! and `ShaderCacheControl`.
//!
//! All descriptors, addresses, handles, and host values are synthetic.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, BufferView, CompareOp, Descriptor, Filter,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::Format;

use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12DEVICE11, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, XboxVirtualMemoryMapping};
use nyxia_d3d12::heap::{CpuDescriptorSlot, ID3D12DescriptorHeap};
use nyxia_d3d12::pipeline::{ID3D12PipelineState, PipelineKind};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::{
    format_create_pipeline_state_slot_trace, format_xbox_create_sampler_x_trace,
    format_xbox_create_shader_resource_view_x_trace,
    format_xbox_create_unordered_access_view_x_trace,
    format_xbox_get_resource_allocation_info1_trace, format_xbox_map_virtual_memory_x_trace,
    guid_to_bytes,
};
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_ALLOCATION_INFO1, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_NONE, D3D12_RT_FORMAT_ARRAY,
    D3D12_SAMPLER_DESC_X, D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN,
    d3d12_sampler_x_to_gantry,
};
use nyxia_d3d12::xbox_device::{
    ID3D12DeviceXboxDiscoveryVtbl, XboxDeviceExtensionFn, XboxDeviceSretAllocInfo1Fn,
    discovery_vtbl, discovery_vtbl_xbox,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

type SlotFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);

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

fn create_placed_buffer_x(
    dev_ptr: *mut c_void,
    guest_va: u64,
    res_desc: &D3D12_RESOURCE_DESC,
) -> (*mut c_void, u64) {
    let slot133 = slot_fn!(dev_ptr, 133, XboxDeviceExtensionFn);
    let mut res_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        slot133(
            dev_ptr,
            guest_va as usize,
            std::ptr::from_ref(res_desc) as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
            std::ptr::from_mut(&mut res_ptr) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!res_ptr.is_null());
    // SAFETY: `dev_ptr` and `res_ptr` are live COM objects created above.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let res = unsafe { &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource) };
    let nyxia_d3d12::resource::ResourceHandle::Buffer(buf_id) = res.state.inner.handle else {
        panic!("expected buffer resource");
    };
    let host_bda = dev
        .state
        .host
        .buffer_address(buf_id)
        .expect("host buffer address");
    assert_ne!(host_bda, 0);
    (res_ptr, host_bda)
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

    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        first_element_or_mip: 2,
        num_elements_or_mips: 8,
        structure_byte_stride: 16,
        flags: D3D12_BUFFER_SRV_FLAG_RAW,
        gpu_virtual_address: 0x3000_0000,
        ..Default::default()
    };
    let srv_line = format_xbox_create_shader_resource_view_x_trace(
        std::ptr::null_mut(),
        Some(&srv_desc),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
        "written",
        S_OK,
    );
    assert!(srv_line.contains("slot=70"));
    assert!(srv_line.contains("dest=0x4000"));
    assert!(srv_line.contains("va=0x30000000"));
    assert!(srv_line.contains("flags=0x1"));
    assert!(srv_line.contains("written"));

    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 1,
        num_elements_or_plane: 4,
        structure_byte_stride: 32,
        flags: 0,
        gpu_virtual_address: 0x5000_0000,
        counter_gpu_virtual_address: 0x5000_1000,
        ..Default::default()
    };
    let uav_line = format_xbox_create_unordered_access_view_x_trace(
        std::ptr::null_mut(),
        Some(&uav_desc),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x6000 },
        "written",
    );
    assert!(uav_line.contains("slot=71"));
    assert!(uav_line.contains("dest=0x6000"));
    assert!(uav_line.contains("va=0x50000000"));
    assert!(uav_line.contains("counterVa=0x50001000"));
    assert!(uav_line.contains("written"));

    let pso86_line = format_create_pipeline_state_slot_trace(
        86,
        std::ptr::null_mut(),
        true,
        "graphics",
        6,
        0x1f,
        Some(&IID_ID3D12PIPELINE_STATE),
        true,
        S_OK,
    );
    assert!(pso86_line.contains("slot=86"));
    assert!(pso86_line.contains("kind=graphics"));
    assert!(pso86_line.contains("subobjects=6"));
    assert!(pso86_line.contains("S_OK"));
}

#[test]
fn srv_and_uav_desc_x_layouts_match_contract() {
    assert_eq!(size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC_X>(), 64);
    assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, format), 0x00);
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, view_dimension),
        0x04
    );
    assert_eq!(
        offset_of!(
            D3D12_SHADER_RESOURCE_VIEW_DESC_X,
            shader_4_component_mapping
        ),
        0x08
    );
    assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, _pad0), 0x0C);
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, first_element_or_mip),
        0x10
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, num_elements_or_mips),
        0x18
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, structure_byte_stride),
        0x1C
    );
    assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, flags), 0x20);
    assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, _pad1), 0x24);
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, gpu_virtual_address),
        0x28
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, metadata),
        0x30
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC_X, reserved),
        0x34
    );
    // Prefix matches standard D3D12_SHADER_RESOURCE_VIEW_DESC field offsets.
    assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, format), 0x00);
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, view_dimension),
        0x04
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, shader_4_component_mapping),
        0x08
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, first_element_or_mip),
        0x10
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, num_elements_or_mips),
        0x18
    );
    assert_eq!(
        offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, structure_byte_stride),
        0x1C
    );

    assert_eq!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC_X>(), 64);
    assert_eq!(offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, format), 0x00);
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, view_dimension),
        0x04
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, first_element_or_mip),
        0x08
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, num_elements_or_plane),
        0x10
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, structure_byte_stride),
        0x14
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, counter_offset_in_bytes),
        0x18
    );
    assert_eq!(offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, flags), 0x20);
    assert_eq!(offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, _pad1), 0x24);
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, gpu_virtual_address),
        0x28
    );
    assert_eq!(
        offset_of!(
            D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
            counter_gpu_virtual_address
        ),
        0x30
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC_X, reserved),
        0x38
    );
    // Prefix matches standard D3D12_UNORDERED_ACCESS_VIEW_DESC field offsets.
    assert_eq!(offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, format), 0x00);
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, view_dimension),
        0x04
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, first_element_or_mip),
        0x08
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, num_elements_or_plane),
        0x10
    );
    assert_eq!(
        offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, structure_byte_stride),
        0x14
    );
}

type Slot70Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        u64,
        *const c_void,
        u32,
        *const c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

type Slot71Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    )
);

#[test]
fn xbox_slot70_creates_buffer_srvs_copies_and_ignores_stack_garbage() {
    with_xbox_device(|dev_ptr| {
        let slot70 = slot_fn!(dev_ptr, 70, Slot70Fn);
        let src_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        let dst_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        let smp_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4);
        let src0 = heap_cpu_start(src_heap);
        let dst0 = heap_cpu_start(dst_heap);
        let smp0 = heap_cpu_start(smp_heap);
        let res_desc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
        let (buf1, bda1) = create_placed_buffer_x(dev_ptr, 0x1000_0000, &res_desc);
        let (buf2, bda2) = create_placed_buffer_x(dev_ptr, 0x2000_0000, &res_desc);
        let (buf3, bda3) = create_placed_buffer_x(dev_ptr, 0x3000_0000, &res_desc);
        let (buf4, bda4) = create_placed_buffer_x(dev_ptr, 0x4000_0000, &res_desc);

        // Pass non-canonical/sentinel values in stack args 5..8 to prove they are never dereferenced.
        let call_slot70 = |rdesc: *const D3D12_RESOURCE_DESC,
                           sdesc: *const D3D12_SHADER_RESOURCE_VIEW_DESC_X,
                           dest: D3D12_CPU_DESCRIPTOR_HANDLE| unsafe {
            slot70(
                dev_ptr,
                rdesc.cast(),
                sdesc as u64,
                dest.ptr as *const c_void,
                0xDEAD_BEEF,
                0x1000usize as *const c_void,
                0x2000usize as *const GUID,
                0x3000usize as *mut *mut c_void,
            )
        };

        // 1. Raw buffer SRV.
        let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 4,
            num_elements_or_mips: 16,
            structure_byte_stride: 32, // ignored for raw
            flags: D3D12_BUFFER_SRV_FLAG_RAW,
            gpu_virtual_address: 0x1000_0000,
            ..Default::default()
        };
        let slot0_handle = src0;
        assert_eq!(call_slot70(&res_desc, &raw_srv, slot0_handle), S_OK);
        let expected_raw = BufferView {
            address: bda1 + 16,
            size: 64,
            stride: 0,
            format: None,
        };
        assert_eq!(
            read_heap_slot(src_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(expected_raw))
        );

        // 2. Structured buffer SRV.
        let struct_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            first_element_or_mip: 2,
            num_elements_or_mips: 5,
            structure_byte_stride: 16,
            flags: 0,
            gpu_virtual_address: 0x2000_0000,
            ..Default::default()
        };
        let slot1_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src0.ptr + 32 };
        assert_eq!(call_slot70(&res_desc, &struct_srv, slot1_handle), S_OK);
        assert_eq!(
            read_heap_slot(src_heap, 1),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
                address: bda2 + 32,
                size: 80,
                stride: 16,
                format: None,
            }))
        );

        // 3. Typed buffer SRV.
        let typed_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            first_element_or_mip: 1,
            num_elements_or_mips: 4,
            structure_byte_stride: 0,
            flags: 0,
            gpu_virtual_address: 0x3000_0000,
            ..Default::default()
        };
        let slot2_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src0.ptr + 64 };
        assert_eq!(call_slot70(&res_desc, &typed_srv, slot2_handle), S_OK);
        assert_eq!(
            read_heap_slot(src_heap, 2),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
                address: bda3 + 16,
                size: 64,
                stride: 0,
                format: Some(Format::R32G32B32A32Float),
            }))
        );

        // 4. num_elements == 0 falls back to res_desc.width.
        let fallback_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            first_element_or_mip: 0,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
            flags: D3D12_BUFFER_SRV_FLAG_RAW,
            gpu_virtual_address: 0x4000_0000,
            ..Default::default()
        };
        let slot3_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src0.ptr + 96 };
        assert_eq!(call_slot70(&res_desc, &fallback_srv, slot3_handle), S_OK);
        assert_eq!(
            read_heap_slot(src_heap, 3),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
                address: bda4,
                size: 4096,
                stride: 0,
                format: None,
            }))
        );

        // 5. Non-buffer dimension with zero VA writes a valid null descriptor.
        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let tex_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: 4, // Texture2D
            ..Default::default()
        };
        let slot4_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 128,
        };
        assert_eq!(call_slot70(&tex_desc, &tex_srv, slot4_handle), S_OK);
        assert_eq!(
            read_heap_slot(src_heap, 4),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
        );

        // CopyDescriptorsSimple round-trip.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev_ptr,
                3,
                dst0,
                src0,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        assert_eq!(read_heap_slot(dst_heap, 0), read_heap_slot(src_heap, 0));
        assert_eq!(read_heap_slot(dst_heap, 1), read_heap_slot(src_heap, 1));
        assert_eq!(read_heap_slot(dst_heap, 2), read_heap_slot(src_heap, 2));

        // 5b. Mismatched resource/view dimensions fail closed without writing.
        let slot5_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 160,
        };
        assert_eq!(call_slot70(&tex_desc, &raw_srv, slot5_handle), S_OK);
        assert_eq!(read_heap_slot(src_heap, 5), CpuDescriptorSlot::Empty);
        let slot6_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 192,
        };
        assert_eq!(call_slot70(&res_desc, &tex_srv, slot6_handle), S_OK);
        assert_eq!(read_heap_slot(src_heap, 6), CpuDescriptorSlot::Empty);

        // 5c. Unregistered guest VA fails closed without writing a raw VA.
        let unmapped_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            gpu_virtual_address: 0x9000_0000,
            ..raw_srv
        };
        let slot7_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 224,
        };
        assert_eq!(call_slot70(&res_desc, &unmapped_srv, slot7_handle), S_OK);
        assert_eq!(read_heap_slot(src_heap, 7), CpuDescriptorSlot::Empty);

        // Null / invalid args safely rejected without clobbering slot 0.
        assert_eq!(
            call_slot70(std::ptr::null(), &raw_srv, slot0_handle),
            E_INVALIDARG
        );
        assert_eq!(
            call_slot70(&res_desc, std::ptr::null(), slot0_handle),
            E_INVALIDARG
        );
        assert_eq!(call_slot70(&res_desc, &raw_srv, smp0), E_INVALIDARG);
        assert_eq!(
            read_heap_slot(src_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(expected_raw))
        );

        unsafe {
            assert_eq!(com_release(buf4), 0);
            assert_eq!(com_release(buf3), 0);
            assert_eq!(com_release(buf2), 0);
            assert_eq!(com_release(buf1), 0);
            assert_eq!(com_release(smp_heap), 0);
            assert_eq!(com_release(dst_heap), 0);
            assert_eq!(com_release(src_heap), 0);
        }
    });
}

#[test]
fn xbox_slot71_creates_buffer_uavs_and_validates_inputs() {
    with_xbox_device(|dev_ptr| {
        let slot71 = slot_fn!(dev_ptr, 71, Slot71Fn);
        let src_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        let dst_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        let smp_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4);
        let src0 = heap_cpu_start(src_heap);
        let dst0 = heap_cpu_start(dst_heap);
        let smp0 = heap_cpu_start(smp_heap);
        let res_desc = D3D12_RESOURCE_DESC::buffer(2048, D3D12_RESOURCE_FLAG_NONE);
        let (buf5, bda5) = create_placed_buffer_x(dev_ptr, 0x5000_0000, &res_desc);
        let (buf6, bda6) = create_placed_buffer_x(dev_ptr, 0x6000_0000, &res_desc);
        let (buf7, bda7) = create_placed_buffer_x(dev_ptr, 0x7000_0000, &res_desc);
        let (buf8, bda8) = create_placed_buffer_x(dev_ptr, 0x8000_0000, &res_desc);

        // 1. Raw buffer UAV.
        let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: 3,
            num_elements_or_plane: 10,
            structure_byte_stride: 64, // ignored for raw
            flags: D3D12_BUFFER_UAV_FLAG_RAW,
            gpu_virtual_address: 0x5000_0000,
            ..Default::default()
        };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&raw_uav).cast(),
                src0,
            );
        }
        let expected_raw = BufferView {
            address: bda5 + 12,
            size: 40,
            stride: 0,
            format: None,
        };
        assert_eq!(
            read_heap_slot(src_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(expected_raw))
        );

        // 2. Structured buffer UAV.
        let struct_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: 2,
            num_elements_or_plane: 6,
            structure_byte_stride: 24,
            flags: 0,
            gpu_virtual_address: 0x6000_0000,
            counter_gpu_virtual_address: 0x6000_2000,
            ..Default::default()
        };
        let slot1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src0.ptr + 32 };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&struct_uav).cast(),
                slot1,
            );
        }
        assert_eq!(
            read_heap_slot(src_heap, 1),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
                address: bda6 + 48,
                size: 144,
                stride: 24,
                format: None,
            }))
        );

        // 3. Typed buffer UAV.
        let typed_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: 1,
            num_elements_or_plane: 3,
            structure_byte_stride: 0,
            flags: 0,
            gpu_virtual_address: 0x7000_0000,
            ..Default::default()
        };
        let slot2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src0.ptr + 64 };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&typed_uav).cast(),
                slot2,
            );
        }
        assert_eq!(
            read_heap_slot(src_heap, 2),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
                address: bda7 + 16,
                size: 48,
                stride: 0,
                format: Some(Format::R32G32B32A32Float),
            }))
        );

        // 4. num_elements == 0 falls back to res_desc.width.
        let fallback_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
            flags: D3D12_BUFFER_UAV_FLAG_RAW,
            gpu_virtual_address: 0x8000_0000,
            ..Default::default()
        };
        let slot3 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src0.ptr + 96 };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&fallback_uav).cast(),
                slot3,
            );
        }
        assert_eq!(
            read_heap_slot(src_heap, 3),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView {
                address: bda8,
                size: 2048,
                stride: 0,
                format: None,
            }))
        );

        // 5. Non-buffer texture dimension ignored safely.
        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let tex_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: 4,
            ..Default::default()
        };
        let slot4 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 128,
        };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&tex_desc).cast(),
                std::ptr::from_ref(&tex_uav).cast(),
                slot4,
            );
        }
        assert_eq!(
            read_heap_slot(src_heap, 4),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
        );

        // CopyDescriptorsSimple round-trip.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev_ptr,
                3,
                dst0,
                src0,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        assert_eq!(read_heap_slot(dst_heap, 0), read_heap_slot(src_heap, 0));
        assert_eq!(read_heap_slot(dst_heap, 1), read_heap_slot(src_heap, 1));
        assert_eq!(read_heap_slot(dst_heap, 2), read_heap_slot(src_heap, 2));

        // 5b. Mismatched resource/view dimensions fail closed without writing.
        let slot5 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 160,
        };
        let slot6 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 192,
        };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&tex_desc).cast(),
                std::ptr::from_ref(&raw_uav).cast(),
                slot5,
            );
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&tex_uav).cast(),
                slot6,
            );
        }
        assert_eq!(read_heap_slot(src_heap, 5), CpuDescriptorSlot::Empty);
        assert_eq!(read_heap_slot(src_heap, 6), CpuDescriptorSlot::Empty);

        // 5c. Unregistered guest VA fails closed without writing a raw VA.
        let unmapped_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            gpu_virtual_address: 0x9000_0000,
            ..raw_uav
        };
        let slot7 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: src0.ptr + 224,
        };
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&unmapped_uav).cast(),
                slot7,
            );
        }
        assert_eq!(read_heap_slot(src_heap, 7), CpuDescriptorSlot::Empty);

        // Null / invalid args safely ignored without clobbering slot 0.
        unsafe {
            slot71(
                dev_ptr,
                std::ptr::null(),
                std::ptr::from_ref(&raw_uav).cast(),
                src0,
            );
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::null(),
                src0,
            );
            slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&raw_uav).cast(),
                smp0,
            );
        }
        assert_eq!(
            read_heap_slot(src_heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(expected_raw))
        );

        unsafe {
            assert_eq!(com_release(buf8), 0);
            assert_eq!(com_release(buf7), 0);
            assert_eq!(com_release(buf6), 0);
            assert_eq!(com_release(buf5), 0);
            assert_eq!(com_release(smp_heap), 0);
            assert_eq!(com_release(dst_heap), 0);
            assert_eq!(com_release(src_heap), 0);
        }
    });
}

#[test]
fn windows_slots_70_and_71_remain_public_and_reject_xbox_thunks() {
    let (xbox_slot70, xbox_slot71) = with_xbox_device(|dev_ptr| {
        (
            slot_fn!(dev_ptr, 70, Slot70Fn),
            slot_fn!(dev_ptr, 71, Slot71Fn),
        )
    });

    with_windows_device(|dev_ptr| {
        let win_slot70 = slot_fn!(dev_ptr, 70, Slot70Fn);
        let win_slot71 = slot_fn!(dev_ptr, 71, Slot71Fn);
        assert_ne!(win_slot70 as usize, xbox_slot70 as usize);
        assert_ne!(win_slot71 as usize, xbox_slot71 as usize);

        // Windows-origin slot 70 still runs CreatePlacedResource1 validation.
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        let hr = unsafe {
            win_slot70(
                dev_ptr,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());

        // Windows-origin slot 71 remains a safe void no-op.
        let cbv_heap = create_descriptor_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2);
        let dest = heap_cpu_start(cbv_heap);
        unsafe { win_slot71(dev_ptr, std::ptr::null(), std::ptr::null(), dest) };
        assert_eq!(read_heap_slot(cbv_heap, 0), CpuDescriptorSlot::Empty);

        // Calling Xbox thunks directly with a Windows-origin device is safely rejected.
        let res_desc = D3D12_RESOURCE_DESC::buffer(1024, D3D12_RESOURCE_FLAG_NONE);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            gpu_virtual_address: 0x1000_0000,
            ..Default::default()
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            gpu_virtual_address: 0x2000_0000,
            ..Default::default()
        };
        assert_eq!(
            unsafe {
                xbox_slot70(
                    dev_ptr,
                    std::ptr::from_ref(&res_desc).cast(),
                    std::ptr::from_ref(&srv) as u64,
                    dest.ptr as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_INVALIDARG
        );
        unsafe {
            xbox_slot71(
                dev_ptr,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&uav).cast(),
                dest,
            );
        }
        assert_eq!(read_heap_slot(cbv_heap, 0), CpuDescriptorSlot::Empty);
        unsafe {
            assert_eq!(com_release(cbv_heap), 0);
        }
    });
}

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");
const TRI_VS_DXIL: &[u8] = include_bytes!("fixtures/tri_vs_6_0.dxil");
const TRI_PS_DXIL: &[u8] = include_bytes!("fixtures/tri_ps_6_0.dxil");

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct StreamSubobject<T> {
    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    inner: T,
}

#[repr(align(8))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Align8([u8; 8]);

struct StreamBuilder {
    words: Vec<Align8>,
    byte_len: usize,
}

impl StreamBuilder {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            byte_len: 0,
        }
    }

    fn push_subobject<T: Copy>(
        &mut self,
        ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
        inner: T,
    ) -> &mut Self {
        let pad = (8 - (self.byte_len % 8)) % 8;
        let sub = StreamSubobject { ty, inner };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&sub as *const StreamSubobject<T>).cast::<u8>(),
                size_of::<StreamSubobject<T>>(),
            )
        };
        let new_len = self.byte_len + pad + bytes.len();
        let needed_words = new_len.div_ceil(8);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, Align8([0; 8]));
        }
        let dst = self.words.as_mut_ptr() as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                dst.add(self.byte_len + pad),
                bytes.len(),
            );
        }
        self.byte_len = new_len;
        self
    }

    fn desc(&mut self) -> D3D12_PIPELINE_STATE_STREAM_DESC {
        D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: self.byte_len,
            p_pipeline_state_subobject_stream: self.words.as_mut_ptr() as *mut c_void,
        }
    }
}

fn create_root_sig(dev_ptr: *mut c_void, params: Vec<RootParamMeta>) -> *mut c_void {
    type Slot16Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const c_void,
            usize,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );
    let encoded = NyrsRootSignature {
        parameters: params,
        static_samplers: Vec::new(),
    }
    .encode();
    let f16 = slot_fn!(dev_ptr, 16usize, Slot16Fn);
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        f16(
            dev_ptr,
            0,
            encoded.as_ptr() as *const c_void,
            encoded.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    rs_ptr
}

#[test]
fn xbox_slot86_creates_compute_and_graphics_psos_and_checks_optional_stages() {
    with_xbox_device(|dev_ptr| {
        let slot86 = slot_fn!(dev_ptr, 86, XboxDeviceExtensionFn);
        let cs_rs = create_root_sig(
            dev_ptr,
            vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
        );
        let gfx_rs = create_root_sig(
            dev_ptr,
            vec![RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            }],
        );

        let call_slot86 = |desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
                           riid: *const GUID,
                           out: *mut *mut c_void| unsafe {
            slot86(
                dev_ptr,
                desc as *const _ as usize,
                riid as usize,
                out as usize,
                0xDEAD_BEEF,
                0x1000,
                0x2000,
                0x3000,
                0x4000,
                0x5000,
                0x6000,
            )
        };

        // 1. Compute PSO via slot 86.
        let mut cs_stream = StreamBuilder::new();
        cs_stream
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: FILL_CS_DXIL.as_ptr().cast(),
                    byte_length: FILL_CS_DXIL.len(),
                },
            );
        let cs_desc = cs_stream.desc();
        let mut cs_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            call_slot86(&cs_desc, &IID_ID3D12PIPELINE_STATE, &mut cs_pso),
            S_OK
        );
        assert!(!cs_pso.is_null());
        let obj = unsafe { &*(cs_pso as *const ID3D12PipelineState) };
        assert!(matches!(obj.state.kind, PipelineKind::Compute(_)));
        unsafe { assert_eq!(com_release(cs_pso), 0) };

        // 1b. Compute PSO with empty { null, 0 } optional shader stages succeeds via slot 86.
        let mut cs_empty_opt = StreamBuilder::new();
        cs_empty_opt
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: FILL_CS_DXIL.as_ptr().cast(),
                    byte_length: FILL_CS_DXIL.len(),
                },
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
                D3D12_SHADER_BYTECODE::default(),
            );
        let cs_empty_opt_desc = cs_empty_opt.desc();
        let mut cs_empty_opt_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            call_slot86(
                &cs_empty_opt_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut cs_empty_opt_pso
            ),
            S_OK
        );
        assert!(!cs_empty_opt_pso.is_null());
        let obj = unsafe { &*(cs_empty_opt_pso as *const ID3D12PipelineState) };
        assert!(matches!(obj.state.kind, PipelineKind::Compute(_)));
        unsafe { assert_eq!(com_release(cs_empty_opt_pso), 0) };

        // 2. Graphics PSO with empty { null, 0 } DS/HS/GS subobjects.
        let rts = D3D12_RT_FORMAT_ARRAY {
            rt_formats: [
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
            ],
            num_render_targets: 1,
        };
        let mut gfx_stream = StreamBuilder::new();
        gfx_stream
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: TRI_VS_DXIL.as_ptr().cast(),
                    byte_length: TRI_VS_DXIL.len(),
                },
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: TRI_PS_DXIL.as_ptr().cast(),
                    byte_length: TRI_PS_DXIL.len(),
                },
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                rts,
            );
        let gfx_desc = gfx_stream.desc();
        let mut gfx_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            call_slot86(&gfx_desc, &IID_ID3D12PIPELINE_STATE, &mut gfx_pso),
            S_OK
        );
        assert!(!gfx_pso.is_null());
        let obj = unsafe { &*(gfx_pso as *const ID3D12PipelineState) };
        assert!(matches!(obj.state.kind, PipelineKind::Graphics(_)));
        unsafe { assert_eq!(com_release(gfx_pso), 0) };

        // 3. Non-empty DS/HS/GS -> E_NOTIMPL.
        for ty in [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
        ] {
            let mut bad_stage = StreamBuilder::new();
            bad_stage.push_subobject(
                ty,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: 0x1000usize as *const c_void,
                    byte_length: 16,
                },
            );
            let bad_desc = bad_stage.desc();
            let mut out: *mut c_void = 0x9999usize as *mut c_void;
            assert_eq!(
                call_slot86(&bad_desc, &IID_ID3D12PIPELINE_STATE, &mut out),
                E_NOTIMPL
            );
            assert!(out.is_null());
        }

        // 4. { null, non-zero } DS/HS/GS -> E_INVALIDARG.
        for ty in [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
        ] {
            let mut bad_stage = StreamBuilder::new();
            bad_stage.push_subobject(
                ty,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: std::ptr::null(),
                    byte_length: 8,
                },
            );
            let bad_desc = bad_stage.desc();
            let mut out: *mut c_void = 0x8888usize as *mut c_void;
            assert_eq!(
                call_slot86(&bad_desc, &IID_ID3D12PIPELINE_STATE, &mut out),
                E_INVALIDARG
            );
            assert!(out.is_null());
        }

        unsafe {
            assert_eq!(com_release(gfx_rs), 0);
            assert_eq!(com_release(cs_rs), 0);
        }
    });
}

#[test]
fn windows_slot86_remains_notimpl_and_xbox_thunk_rejects_windows_origin() {
    let xbox_slot86 = with_xbox_device(|dev_ptr| slot_fn!(dev_ptr, 86, XboxDeviceExtensionFn));

    with_windows_device(|dev_ptr| {
        let win_slot86 = slot_fn!(dev_ptr, 86, XboxDeviceExtensionFn);
        assert_ne!(win_slot86 as usize, xbox_slot86 as usize);
        assert_eq!(
            unsafe { win_slot86(dev_ptr, 0x1000, 0x2000, 0x3000, 0, 0, 0, 0, 0, 0, 0) },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe { xbox_slot86(dev_ptr, 0x1000, 0x2000, 0x3000, 0, 0, 0, 0, 0, 0, 0) },
            E_NOTIMPL
        );
    });
}

#[test]
fn resource_allocation_info1_layout_matches_contract() {
    assert_eq!(size_of::<D3D12_RESOURCE_ALLOCATION_INFO1>(), 24);
    assert_eq!(std::mem::align_of::<D3D12_RESOURCE_ALLOCATION_INFO1>(), 8);
    assert_eq!(offset_of!(D3D12_RESOURCE_ALLOCATION_INFO1, offset), 0);
    assert_eq!(offset_of!(D3D12_RESOURCE_ALLOCATION_INFO1, alignment), 8);
    assert_eq!(
        offset_of!(D3D12_RESOURCE_ALLOCATION_INFO1, size_in_bytes),
        16
    );
    assert_eq!(size_of::<ID3D12DeviceXboxDiscoveryVtbl>(), 512);
    assert_eq!(discovery_vtbl_xbox().slot_addr(28), unsafe {
        discovery_vtbl_xbox().slots[28].sret_alloc_info1 as usize
    });
    assert_ne!(
        discovery_vtbl_xbox().slot_addr(28),
        discovery_vtbl().slot_addr(28)
    );
}

#[test]
fn xbox_slot108_dual_sret_buffer_and_alignment_rules() {
    const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
    const DXGI_FORMAT_BC7_TYPELESS: u32 = 97;

    with_xbox_device(|dev_ptr| {
        let f108 = slot_fn!(dev_ptr, 108, XboxDeviceSretAllocInfo1Fn);

        // 1. Buffer descriptor in MSVC `(this, sret)` order.
        let buf = D3D12_RESOURCE_DESC::buffer(0x1234, D3D12_RESOURCE_FLAG_NONE);
        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1 = [D3D12_RESOURCE_ALLOCATION_INFO1 {
            offset: 99,
            alignment: 99,
            size_in_bytes: 99,
        }];
        let ret = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out).cast(),
                0,
                1,
                std::ptr::from_ref(&buf),
                info1.as_mut_ptr(),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));
        assert_eq!(out.size_in_bytes, 0x10000);
        assert_eq!(out.alignment, 0x10000);
        assert_eq!(
            info1[0],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0,
                alignment: 0x10000,
                size_in_bytes: 0x10000,
            }
        );

        // 2. Small 2D texture with 4 KiB alignment in guest `(sret, this)` order.
        let mut small_tex = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        small_tex.alignment = 0x1000;
        let mut out2 = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1_small = [D3D12_RESOURCE_ALLOCATION_INFO1::default()];
        let ret2 = unsafe {
            f108(
                std::ptr::from_mut(&mut out2).cast(),
                dev_ptr,
                0,
                1,
                std::ptr::from_ref(&small_tex),
                info1_small.as_mut_ptr(),
            )
        };
        assert_eq!(ret2, std::ptr::from_mut(&mut out2));
        assert_eq!(out2.alignment, 0x1000);
        assert_eq!(out2.size_in_bytes, 0x4000);
        assert_eq!(
            info1_small[0],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0,
                alignment: 0x1000,
                size_in_bytes: 0x4000,
            }
        );

        // 3. Large 2D texture with requested 0x1000 alignment falls back to 64 KiB.
        let mut large_tex = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            256,
            256,
            D3D12_RESOURCE_FLAG_NONE,
        );
        large_tex.alignment = 0x1000;
        let mut out_large = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret_large = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out_large).cast(),
                0,
                1,
                std::ptr::from_ref(&large_tex),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(ret_large, std::ptr::from_mut(&mut out_large));
        assert_eq!(out_large.alignment, 0x10000);
        assert_eq!(out_large.size_in_bytes, 0x40000);

        // 4. Typeless textures (uncompressed & BC7) succeed without u64::MAX.
        let mut typeless_rgba = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        typeless_rgba.alignment = 0x1000;
        let typeless_bc7 = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_BC7_TYPELESS,
            256,
            256,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let mut out_t = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1_t = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 2];
        let descs_t = [typeless_rgba, typeless_bc7];
        let ret_t = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out_t).cast(),
                0,
                descs_t.len() as u32,
                descs_t.as_ptr(),
                info1_t.as_mut_ptr(),
            )
        };
        assert_eq!(ret_t, std::ptr::from_mut(&mut out_t));
        assert_ne!(out_t.size_in_bytes, u64::MAX);
        assert_eq!(
            info1_t[0],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0,
                alignment: 0x1000,
                size_in_bytes: 0x4000,
            }
        );
        assert_eq!(
            info1_t[1],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0x10000,
                alignment: 0x10000,
                size_in_bytes: 0x10000,
            }
        );
        assert_eq!(out_t.size_in_bytes, 0x20000);
        assert_eq!(out_t.alignment, 0x10000);

        // 5. Full mip chain (mip_levels = 0) and 3D texture.
        let mut mip_tex = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            128,
            128,
            D3D12_RESOURCE_FLAG_NONE,
        );
        mip_tex.mip_levels = 0;
        let mut tex_3d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            32,
            32,
            D3D12_RESOURCE_FLAG_NONE,
        );
        tex_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        tex_3d.depth_or_array_size = 8;
        tex_3d.mip_levels = 0;
        let mut out_m = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1_m = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 2];
        let descs_m = [mip_tex, tex_3d];
        let ret_m = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out_m).cast(),
                0,
                2,
                descs_m.as_ptr(),
                info1_m.as_mut_ptr(),
            )
        };
        assert_eq!(ret_m, std::ptr::from_mut(&mut out_m));
        assert_eq!(info1_m[0].offset, 0);
        assert_eq!(info1_m[0].size_in_bytes, 0x20000);
        assert_eq!(info1_m[1].offset, 0x20000);
        assert_eq!(info1_m[1].size_in_bytes, 0x10000);
        assert_eq!(out_m.size_in_bytes, 0x30000);
        assert_eq!(out_m.alignment, 0x10000);

        // 6. MSAA texture ignores 0x1000 small-resource alignment.
        let mut msaa_tex = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            D3D12_RESOURCE_FLAG_NONE,
        );
        msaa_tex.alignment = 0x1000;
        msaa_tex.sample_desc.count = 4;
        let mut out_msaa = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret_msaa = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out_msaa).cast(),
                0,
                1,
                std::ptr::from_ref(&msaa_tex),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(ret_msaa, std::ptr::from_mut(&mut out_msaa));
        assert_eq!(out_msaa.alignment, 0x10000);
        assert_eq!(out_msaa.size_in_bytes, 0x10000);
    });
}

#[test]
fn xbox_slot108_validates_invalid_args_and_preserves_windows_origin() {
    let xbox_f108 = with_xbox_device(|dev_ptr| {
        let f108 = slot_fn!(dev_ptr, 108, XboxDeviceSretAllocInfo1Fn);
        let buf = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);

        // Null sret -> null.
        assert!(
            unsafe {
                f108(
                    dev_ptr,
                    std::ptr::null_mut(),
                    0,
                    1,
                    std::ptr::from_ref(&buf),
                    std::ptr::null_mut(),
                )
            }
            .is_null()
        );

        // Misaligned sret -> null.
        assert!(
            unsafe {
                f108(
                    dev_ptr,
                    0x1001usize as *mut c_void,
                    0,
                    1,
                    std::ptr::from_ref(&buf),
                    std::ptr::null_mut(),
                )
            }
            .is_null()
        );

        // Both arguments registered device -> refused, returns null.
        assert!(
            unsafe {
                f108(
                    dev_ptr,
                    dev_ptr,
                    0,
                    1,
                    std::ptr::from_ref(&buf),
                    std::ptr::null_mut(),
                )
            }
            .is_null()
        );

        // num_resource_descs == 0 -> { 0, 0 }.
        let mut out = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: 7,
            alignment: 7,
        };
        assert_eq!(
            unsafe {
                f108(
                    dev_ptr,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            std::ptr::from_mut(&mut out)
        );
        assert_eq!(
            out,
            D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 0,
                alignment: 0,
            }
        );

        // Null p_resource_descs with count > 0 -> { u64::MAX, 0 }.
        assert_eq!(
            unsafe {
                f108(
                    dev_ptr,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    1,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            std::ptr::from_mut(&mut out)
        );
        assert_eq!(out.size_in_bytes, u64::MAX);
        assert_eq!(out.alignment, 0);

        // Misaligned p_resource_allocation_info1 -> { u64::MAX, 0 }.
        assert_eq!(
            unsafe {
                f108(
                    dev_ptr,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&buf),
                    0x2001usize as *mut D3D12_RESOURCE_ALLOCATION_INFO1,
                )
            },
            std::ptr::from_mut(&mut out)
        );
        assert_eq!(out.size_in_bytes, u64::MAX);
        assert_eq!(out.alignment, 0);

        // Invalid dimension = 0, width = 0, texture format = 0, alignment = u64::MAX.
        let mut bad_dim = buf;
        bad_dim.dimension = 0;
        let mut bad_width = buf;
        bad_width.width = 0;
        let bad_fmt =
            D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_UNKNOWN, 16, 16, D3D12_RESOURCE_FLAG_NONE);
        let mut bad_align = buf;
        bad_align.alignment = u64::MAX;
        for bad in [bad_dim, bad_width, bad_fmt, bad_align] {
            out = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let ret = unsafe {
                f108(
                    dev_ptr,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&bad),
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(ret, std::ptr::from_mut(&mut out));
            assert_eq!(out.size_in_bytes, u64::MAX);
            assert_eq!(out.alignment, 0);
        }

        // Unregistered `this` in guest `(sret, this)` order -> writes `{ u64::MAX, 0 }` to `sret`.
        out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret = unsafe {
            f108(
                std::ptr::from_mut(&mut out).cast(),
                0xDEAD_BEEFusize as *mut c_void,
                0,
                1,
                std::ptr::from_ref(&buf),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));
        assert_eq!(out.size_in_bytes, u64::MAX);
        assert_eq!(out.alignment, 0);

        // When neither pointer is a registered device and `arg1` is misaligned, returns null
        // without dereferencing either pointer.
        assert!(
            unsafe {
                f108(
                    0xDEAD_BEEFusize as *mut c_void,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&buf),
                    std::ptr::null_mut(),
                )
            }
            .is_null()
        );

        f108
    });

    // Windows-origin device slot 108 remains E_NOTIMPL stub and Xbox thunk rejects it.
    with_windows_device(|win_dev| {
        let win_slot108 = slot_fn!(win_dev, 108, XboxDeviceExtensionFn);
        assert_ne!(win_slot108 as usize, xbox_f108 as usize);
        assert_eq!(
            unsafe { win_slot108(win_dev, 0x1000, 0x2000, 0x3000, 0, 0, 0, 0, 0, 0, 0) },
            E_NOTIMPL
        );

        let buf = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);
        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret = unsafe {
            xbox_f108(
                win_dev,
                std::ptr::from_mut(&mut out).cast(),
                0,
                1,
                std::ptr::from_ref(&buf),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));
        assert_eq!(out.size_in_bytes, u64::MAX);
        assert_eq!(out.alignment, 0);
    });
}

#[test]
fn xbox_slot108_trace_formatter_matches_contract() {
    let this = 0x1000usize as *mut c_void;
    let line = format_xbox_get_resource_allocation_info1_trace(this, 2, 0x20000, 0x10000, true);
    assert_eq!(
        line,
        "[nyxia-d3d12] GetResourceAllocationInfo1(slot=108, this=0x1000, count=2, info1=present) -> size=0x20000, align=0x10000"
    );
    let line_null =
        format_xbox_get_resource_allocation_info1_trace(std::ptr::null_mut(), 0, 0, 0, false);
    assert_eq!(
        line_null,
        "[nyxia-d3d12] GetResourceAllocationInfo1(slot=108, this=0x0, count=0, info1=null) -> size=0x0, align=0x0"
    );
}

#[test]
fn xbox_slot108_handles_non_4byte_typeless_formats() {
    const DXGI_FORMAT_R32G32B32A32_TYPELESS: u32 = 1;
    const DXGI_FORMAT_R8_TYPELESS: u32 = 60;

    with_xbox_device(|dev_ptr| {
        let f108 = slot_fn!(dev_ptr, 108, XboxDeviceSretAllocInfo1Fn);

        // 16-byte/texel: 64x64 * 16 = 65536 (0x10000); 128x128 * 16 = 262144 (0x40000).
        let mut rgba32_typeless = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32G32B32A32_TYPELESS,
            128,
            128,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rgba32_typeless.alignment = 0x1000;

        // 1-byte/texel: 64x64 * 1 = 4096 (0x1000), honors 4 KiB small alignment.
        let mut r8_typeless = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8_TYPELESS,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        r8_typeless.alignment = 0x1000;

        let descs = [rgba32_typeless, r8_typeless];
        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1 = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 2];
        let ret = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out).cast(),
                0,
                descs.len() as u32,
                descs.as_ptr(),
                info1.as_mut_ptr(),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));
        assert_eq!(
            info1[0],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0,
                alignment: 0x10000,
                size_in_bytes: 0x40000,
            }
        );
        assert_eq!(
            info1[1],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0x40000,
                alignment: 0x1000,
                size_in_bytes: 0x1000,
            }
        );
        assert_eq!(out.alignment, 0x10000);
        assert_eq!(out.size_in_bytes, 0x41000);
    });
}

#[test]
fn slot25_handles_typeless_depth_stencil_small_align_unaligned_and_invalid_descs() {
    type Slot25Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    );

    const DXGI_FORMAT_R32G32B32A32_TYPELESS: u32 = 1;
    const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
    const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: u32 = 21;
    const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: u32 = 22;
    const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
    const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
    const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
    const DXGI_FORMAT_X24_TYPELESS_G8_UINT: u32 = 47;
    const DXGI_FORMAT_R8_TYPELESS: u32 = 60;
    const DXGI_FORMAT_BC7_TYPELESS: u32 = 97;

    with_windows_device(|dev_ptr| {
        let f25 = slot_fn!(dev_ptr, 25, Slot25Fn);

        // 1. Typeless textures: R8G8B8A8_TYPELESS (4 KiB), BC7_TYPELESS, R32G32B32A32_TYPELESS,
        // and R8_TYPELESS (4 KiB) return exact aligned sizes rather than u64::MAX.
        let mut rgba8_typeless = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rgba8_typeless.alignment = 0x1000;
        let bc7_typeless = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_BC7_TYPELESS,
            256,
            256,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let mut rgba32_typeless = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32G32B32A32_TYPELESS,
            128,
            128,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rgba32_typeless.alignment = 0x1000;
        let mut r8_typeless = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8_TYPELESS,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        r8_typeless.alignment = 0x1000;

        // Place descriptors at a 1-byte unaligned offset to verify `read_unaligned`.
        let descs = [rgba8_typeless, bc7_typeless, rgba32_typeless, r8_typeless];
        let desc_bytes = size_of_val(&descs);
        let mut unaligned_buf = vec![0u8; desc_bytes + 1];
        unsafe {
            std::ptr::copy_nonoverlapping(
                descs.as_ptr().cast::<u8>(),
                unaligned_buf.as_mut_ptr().add(1),
                desc_bytes,
            );
        }
        let unaligned_ptr = unsafe { unaligned_buf.as_ptr().add(1).cast::<D3D12_RESOURCE_DESC>() };

        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret = unsafe {
            f25(
                dev_ptr,
                std::ptr::from_mut(&mut out).cast(),
                0,
                descs.len() as u32,
                unaligned_ptr,
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));
        assert_ne!(out.size_in_bytes, u64::MAX);
        // rgba8_typeless: 0x00000..0x04000 (align 0x1000)
        // bc7_typeless:   0x10000..0x20000 (align 0x10000)
        // rgba32_typeless:0x20000..0x60000 (align 0x10000)
        // r8_typeless:    0x60000..0x61000 (align 0x1000)
        assert_eq!(out.alignment, 0x10000);
        assert_eq!(out.size_in_bytes, 0x61000);

        // Guest sret-first order matches MSVC this-first order.
        let mut sret_out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let sret_ret = unsafe {
            f25(
                std::ptr::from_mut(&mut sret_out).cast(),
                dev_ptr,
                0,
                descs.len() as u32,
                unaligned_ptr,
            )
        };
        assert_eq!(sret_ret, std::ptr::from_mut(&mut sret_out));
        assert_eq!(sret_out, out);

        // 2. Single small 4 KiB-aligned texture preserves 0x1000 alignment.
        let mut small_out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let small_ret = unsafe {
            f25(
                dev_ptr,
                std::ptr::from_mut(&mut small_out).cast(),
                0,
                1,
                std::ptr::from_ref(&r8_typeless),
            )
        };
        assert_eq!(small_ret, std::ptr::from_mut(&mut small_out));
        assert_eq!(small_out.alignment, 0x1000);
        assert_eq!(small_out.size_in_bytes, 0x1000);

        // 3. Depth/stencil and typeless view formats report exact block bytes.
        for (fmt, expected_size) in [
            (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 0x20000u64),
            (DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0x20000u64),
            (DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 0x20000u64),
            (DXGI_FORMAT_D24_UNORM_S8_UINT, 0x10000u64),
            (DXGI_FORMAT_R24_UNORM_X8_TYPELESS, 0x10000u64),
            (DXGI_FORMAT_X24_TYPELESS_G8_UINT, 0x10000u64),
        ] {
            let ds = D3D12_RESOURCE_DESC::texture_2d(fmt, 128, 128, D3D12_RESOURCE_FLAG_NONE);
            let mut ds_out = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let ds_ret = unsafe {
                f25(
                    dev_ptr,
                    std::ptr::from_mut(&mut ds_out).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&ds),
                )
            };
            assert_eq!(ds_ret, std::ptr::from_mut(&mut ds_out));
            assert_eq!(ds_out.alignment, 0x10000, "fmt={fmt}");
            assert_eq!(ds_out.size_in_bytes, expected_size, "fmt={fmt}");
        }

        // 4. MSAA texture requesting 4 MiB alignment honors 0x40_0000.
        let mut msaa_tex = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        msaa_tex.sample_desc.count = 4;
        msaa_tex.alignment = 0x40_0000;
        let mut msaa_out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let msaa_ret = unsafe {
            f25(
                dev_ptr,
                std::ptr::from_mut(&mut msaa_out).cast(),
                0,
                1,
                std::ptr::from_ref(&msaa_tex),
            )
        };
        assert_eq!(msaa_ret, std::ptr::from_mut(&mut msaa_out));
        assert_eq!(msaa_out.alignment, 0x40_0000);
        assert_eq!(msaa_out.size_in_bytes, 0x40_0000);

        // 5. Invalid descriptors return { u64::MAX, 0 }.
        let mut bad_dim0 = rgba8_typeless;
        bad_dim0.dimension = 0;
        let mut bad_dim5 = rgba8_typeless;
        bad_dim5.dimension = 5;
        let mut bad_width = rgba8_typeless;
        bad_width.width = 0;
        let bad_fmt =
            D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_UNKNOWN, 16, 16, D3D12_RESOURCE_FLAG_NONE);
        let mut bad_align = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);
        bad_align.alignment = u64::MAX;
        for bad in [bad_dim0, bad_dim5, bad_width, bad_fmt, bad_align] {
            let mut bad_out = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let bad_ret = unsafe {
                f25(
                    dev_ptr,
                    std::ptr::from_mut(&mut bad_out).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&bad),
                )
            };
            assert_eq!(bad_ret, std::ptr::from_mut(&mut bad_out));
            assert_eq!(bad_out.size_in_bytes, u64::MAX);
            assert_eq!(bad_out.alignment, 0);
        }

        // 6. Preserved slot-25 edge cases: { 0, 0 } for zero count, null descs, unregistered this;
        // null for null/misaligned/both-device sret.
        let sentinel = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: 7,
            alignment: 7,
        };
        let mut z_out = sentinel;
        assert_eq!(
            unsafe {
                f25(
                    dev_ptr,
                    std::ptr::from_mut(&mut z_out).cast(),
                    0,
                    0,
                    std::ptr::null(),
                )
            },
            std::ptr::from_mut(&mut z_out)
        );
        assert_eq!(z_out, D3D12_RESOURCE_ALLOCATION_INFO::default());

        let mut null_desc_out = sentinel;
        assert_eq!(
            unsafe {
                f25(
                    dev_ptr,
                    std::ptr::from_mut(&mut null_desc_out).cast(),
                    0,
                    1,
                    std::ptr::null(),
                )
            },
            std::ptr::from_mut(&mut null_desc_out)
        );
        assert_eq!(null_desc_out, D3D12_RESOURCE_ALLOCATION_INFO::default());

        let mut unreg_out = sentinel;
        assert_eq!(
            unsafe {
                f25(
                    std::ptr::from_mut(&mut unreg_out).cast(),
                    0xDEAD_BEEFusize as *mut c_void,
                    0,
                    1,
                    std::ptr::from_ref(&rgba8_typeless),
                )
            },
            std::ptr::from_mut(&mut unreg_out)
        );
        assert_eq!(unreg_out, D3D12_RESOURCE_ALLOCATION_INFO::default());

        assert!(
            unsafe {
                f25(
                    dev_ptr,
                    std::ptr::null_mut(),
                    0,
                    1,
                    std::ptr::from_ref(&rgba8_typeless),
                )
            }
            .is_null()
        );
        assert!(
            unsafe {
                f25(
                    dev_ptr,
                    0x1001usize as *mut c_void,
                    0,
                    1,
                    std::ptr::from_ref(&rgba8_typeless),
                )
            }
            .is_null()
        );
        assert!(
            unsafe { f25(dev_ptr, dev_ptr, 0, 1, std::ptr::from_ref(&rgba8_typeless)) }.is_null()
        );
    });
}

#[test]
fn xbox_slot80_wait_frame_event_x_layout_tokens_and_validation() {
    assert_eq!(
        offset_of!(nyxia_d3d12::device::ID3D12DeviceVtbl, xbox_discovery),
        0x280
    );
    assert_ne!(
        discovery_vtbl_xbox().slot_addr(0),
        discovery_vtbl().slot_addr(0)
    );

    let xbox_f80 = with_xbox_device(|dev_ptr| {
        let f80 = slot_fn!(dev_ptr, 80, XboxDeviceExtensionFn);

        // Exact slot 80 byte offset 0x280 matches the discovery index 0 entry.
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let slot80_addr = unsafe { *(vtbl.cast::<u8>().add(0x280).cast::<usize>()) };
        assert_eq!(slot80_addr, f80 as usize);
        assert_eq!(slot80_addr, discovery_vtbl_xbox().slot_addr(0));

        // Monotonic non-zero tokens (1, 2, 3), ignoring upper 32 bits of UINT args and opaque
        // p_opt/trailing words.
        let mut t1 = 0xDEAD_BEEF_u64;
        let mut t2 = 0xDEAD_BEEF_u64;
        let mut t3 = 0xDEAD_BEEF_u64;
        assert_eq!(
            unsafe {
                f80(
                    dev_ptr,
                    0xAAAA_0000_0000_0001usize,
                    0xBBBB_0000_0000_0010usize,
                    0xDEAD_BEEFusize,
                    0xCCCC_0000_0000_0002usize,
                    std::ptr::from_mut(&mut t1) as usize,
                    0x1111,
                    0x2222,
                    0x3333,
                    0x4444,
                    0x5555,
                )
            },
            S_OK
        );
        assert_eq!(t1, 1);

        // Null p_out_token succeeds with S_OK without advancing the token counter.
        assert_eq!(unsafe { f80(dev_ptr, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0) }, S_OK);

        // Misaligned p_out_token returns E_INVALIDARG without advancing the token counter.
        assert_eq!(
            unsafe { f80(dev_ptr, 1, 0, 0, 0, 0x1001, 0, 0, 0, 0, 0) },
            E_INVALIDARG
        );

        // Null and unregistered `this` return E_INVALIDARG without advancing the counter.
        let mut bad_token = 0xCAFE_BABE_u64;
        assert_eq!(
            unsafe {
                f80(
                    std::ptr::null_mut(),
                    1,
                    0,
                    0,
                    0,
                    std::ptr::from_mut(&mut bad_token) as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(bad_token, 0xCAFE_BABE_u64);
        assert_eq!(
            unsafe {
                f80(
                    0xDEAD_BEEFusize as *mut c_void,
                    1,
                    0,
                    0,
                    0,
                    std::ptr::from_mut(&mut bad_token) as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(bad_token, 0xCAFE_BABE_u64);

        // Next valid calls receive 2 and 3.
        assert_eq!(
            unsafe {
                f80(
                    dev_ptr,
                    1,
                    100,
                    0,
                    0,
                    std::ptr::from_mut(&mut t2) as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert_eq!(t2, 2);

        assert_eq!(
            unsafe {
                f80(
                    dev_ptr,
                    2,
                    u32::MAX as usize,
                    0,
                    1,
                    std::ptr::from_mut(&mut t3) as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert_eq!(t3, 3);

        f80
    });

    // Windows-origin device slot 80 remains E_NOTIMPL stub and Xbox thunk refuses it.
    with_windows_device(|win_dev| {
        let win_f80 = slot_fn!(win_dev, 80, XboxDeviceExtensionFn);
        assert_ne!(win_f80 as usize, xbox_f80 as usize);
        assert_eq!(
            unsafe { win_f80(win_dev, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0) },
            E_NOTIMPL
        );

        let mut token = 0x5555_u64;
        assert_eq!(
            unsafe {
                xbox_f80(
                    win_dev,
                    1,
                    0,
                    0,
                    0,
                    std::ptr::from_mut(&mut token) as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_NOTIMPL
        );
        assert_eq!(token, 0x5555_u64);
    });
}

// ---------------------------------------------------------------------------
// Issue #327: zero-copy UMA host-memory import and upload sync tests.
// ---------------------------------------------------------------------------

mod uma_placed_sync_tests {
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::mem::transmute;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use gantry_host_api::HostGpu;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::error::{GpuError, GpuResult};
    use gantry_host_api::handle::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
        HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, HostToken, MappedRange, MemoryClass, MemoryHeapDesc, TextureDesc,
        TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

    use nyxia_d3d12::com::{IID_ID3D12DEVICE11, IID_ID3D12RESOURCE, IUnknownVtbl, S_OK};
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use nyxia_d3d12::resource::{ID3D12Resource, ResourceHandle};
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::types::{
        D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    };
    use nyxia_d3d12::xbox_device::XboxDeviceExtensionFn;
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_ALIGN: usize = 4096;

    struct AlignedGuestBuf {
        ptr: *mut u8,
        layout: Layout,
    }

    impl AlignedGuestBuf {
        fn new(size: usize) -> Self {
            assert!(size > 0 && size % PAGE_ALIGN == 0);
            let layout = Layout::from_size_align(size, PAGE_ALIGN).expect("valid page layout");
            // SAFETY: `size > 0` and layout is valid.
            let ptr = unsafe { alloc_zeroed(layout) };
            assert!(!ptr.is_null(), "aligned guest buffer allocation failed");
            Self { ptr, layout }
        }

        fn addr(&self) -> usize {
            self.ptr as usize
        }

        fn len(&self) -> usize {
            self.layout.size()
        }

        fn write_bytes(&self, offset: usize, src: &[u8]) {
            assert!(offset + src.len() <= self.len());
            // SAFETY: Bounds checked above; caller holds exclusive access in tests.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
            }
        }

        fn read_bytes(&self, offset: usize, len: usize) -> Vec<u8> {
            assert!(offset + len <= self.len());
            // SAFETY: Bounds checked above; buffer stays live for `&self`.
            unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len).to_vec() }
        }
    }

    impl Drop for AlignedGuestBuf {
        fn drop(&mut self) {
            // SAFETY: Allocated with `alloc_zeroed(self.layout)` in `new`.
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }

    struct UmaBufEntry {
        desc: BufferDesc,
        data: Vec<u8>,
        imported: bool,
    }

    struct UmaRecordingHost {
        inner: MockHost,
        token: HostToken,
        next_buf: AtomicU32,
        import_alignment: Mutex<Option<u64>>,
        fail_import: Mutex<Option<GpuError>>,
        buffers: Mutex<BTreeMap<BufferId, UmaBufEntry>>,
        create_calls: Mutex<Vec<BufferDesc>>,
        import_calls: Mutex<Vec<(BufferDesc, usize)>>,
        events: Mutex<Vec<String>>,
        tex_creates: Mutex<Vec<(TextureId, TextureDesc)>>,
        tex_view_creates: Mutex<Vec<(TextureViewId, TextureViewDesc)>>,
        tex_events: Mutex<Vec<String>>,
        copied_b2t: Mutex<Vec<(BufferTextureCopy, Vec<u8>)>>,
    }

    impl UmaRecordingHost {
        fn new(alignment: Option<u64>) -> Self {
            Self {
                inner: MockHost::new(),
                token: HostToken::new(0x327_0001),
                next_buf: AtomicU32::new(100),
                import_alignment: Mutex::new(alignment),
                fail_import: Mutex::new(None),
                buffers: Mutex::new(BTreeMap::new()),
                create_calls: Mutex::new(Vec::new()),
                import_calls: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
                tex_creates: Mutex::new(Vec::new()),
                tex_view_creates: Mutex::new(Vec::new()),
                tex_events: Mutex::new(Vec::new()),
                copied_b2t: Mutex::new(Vec::new()),
            }
        }

        fn bda_for(id: BufferId) -> GpuAddress {
            0x0000_0003_0000_0000 + u64::from(id.index()) * 0x10_0000
        }

        fn buffer_bytes(&self, id: BufferId) -> Vec<u8> {
            self.buffers.lock().unwrap()[&id].data.clone()
        }

        fn events(&self) -> Vec<String> {
            self.events.lock().unwrap().clone()
        }

        fn clear_events(&self) {
            self.events.lock().unwrap().clear();
        }
    }

    impl HostGpu for UmaRecordingHost {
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
            self.create_calls.lock().unwrap().push(*desc);
            let idx = self.next_buf.fetch_add(1, Ordering::Relaxed);
            let id = BufferId::new(idx, 1);
            self.buffers.lock().unwrap().insert(
                id,
                UmaBufEntry {
                    desc: *desc,
                    data: vec![0u8; desc.size as usize],
                    imported: false,
                },
            );
            self.events.lock().unwrap().push(format!("create:{idx}"));
            Ok(id)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.events
                .lock()
                .unwrap()
                .push(format!("destroy:{}", buffer.index()));
            self.buffers.lock().unwrap().remove(&buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.buffers
                .lock()
                .unwrap()
                .get(&buffer)
                .map(|b| b.desc)
                .ok_or(GpuError::InvalidHandle)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            if self.buffers.lock().unwrap().contains_key(&buffer) {
                Ok(Self::bda_for(buffer))
            } else {
                Err(GpuError::InvalidHandle)
            }
        }
        unsafe fn import_host_buffer(
            &self,
            desc: &BufferDesc,
            host_ptr: usize,
        ) -> GpuResult<BufferId> {
            self.import_calls.lock().unwrap().push((*desc, host_ptr));
            if let Some(err) = *self.fail_import.lock().unwrap() {
                return Err(err);
            }
            let idx = self.next_buf.fetch_add(1, Ordering::Relaxed);
            let id = BufferId::new(idx, 1);
            self.buffers.lock().unwrap().insert(
                id,
                UmaBufEntry {
                    desc: *desc,
                    data: Vec::new(),
                    imported: true,
                },
            );
            self.events.lock().unwrap().push(format!("import:{idx}"));
            Ok(id)
        }
        fn host_memory_import_alignment(&self) -> Option<u64> {
            *self.import_alignment.lock().unwrap()
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            let buffers = self.buffers.lock().unwrap();
            let entry = buffers.get(&buffer).ok_or(GpuError::InvalidHandle)?;
            if entry.imported {
                return Err(GpuError::Unsupported("imported buffer"));
            }
            let end = offset.checked_add(size).ok_or(GpuError::OutOfRange)?;
            if end as usize > entry.data.len() {
                return Err(GpuError::OutOfRange);
            }
            let addr = entry.data.as_ptr() as usize + offset as usize;
            // SAFETY: Buffer `data` stays allocated in map for test lifetime and is not resized.
            Ok(unsafe { MappedRange::new(buffer, offset, size, addr, self.token) })
        }
        fn unmap_buffer(&self, _range: MappedRange<'_>) {}
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            let id = self.inner.create_texture(desc)?;
            self.tex_creates.lock().unwrap().push((id, *desc));
            self.tex_events.lock().unwrap().push(format!(
                "create_tex:{}:{}",
                id.index(),
                id.generation()
            ));
            Ok(id)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.tex_events.lock().unwrap().push(format!(
                "destroy_tex:{}:{}",
                texture.index(),
                texture.generation()
            ));
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            let id = self.inner.create_texture_view(desc)?;
            self.tex_view_creates.lock().unwrap().push((id, *desc));
            self.tex_events.lock().unwrap().push(format!(
                "create_view:{}:{}",
                id.index(),
                id.generation()
            ));
            Ok(id)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.tex_events.lock().unwrap().push(format!(
                "destroy_view:{}:{}",
                view.index(),
                view.generation()
            ));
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
            descs: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descs)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(&self, desc: &RootSignatureDesc) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc,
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
        fn clear_render_target(
            &self,
            list: CommandListId,
            target: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, target, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            target: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, target, depth, stencil)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            _list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            let data = self
                .buffers
                .lock()
                .unwrap()
                .get(&copy.buffer)
                .map(|b| b.data.clone())
                .unwrap_or_default();
            self.copied_b2t.lock().unwrap().push((*copy, data));
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_descriptor_heaps(
            &self,
            list: CommandListId,
            heaps: &[DescriptorHeapId],
        ) -> GpuResult<()> {
            self.inner.set_descriptor_heaps(list, heaps)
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
        fn set_root_constants(&self, list: CommandListId, c: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(list, c)
        }
        fn set_root_descriptor(&self, list: CommandListId, d: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, d)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            t: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, t)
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
            first: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first, views)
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
            self.events.lock().unwrap().push("wait_idle".to_string());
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
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    struct TestPin {
        events: Arc<Mutex<Vec<String>>>,
        label: String,
    }

    impl GuestMemoryPin for TestPin {}

    impl Drop for TestPin {
        fn drop(&mut self) {
            self.events
                .lock()
                .unwrap()
                .push(format!("pin_drop:{}", self.label));
        }
    }

    struct TestMemoryPinner {
        allow: AtomicBool,
        events: Arc<Mutex<Vec<String>>>,
    }

    impl TestMemoryPinner {
        fn new(allow: bool, events: Arc<Mutex<Vec<String>>>) -> Arc<Self> {
            Arc::new(Self {
                allow: AtomicBool::new(allow),
                events,
            })
        }
    }

    impl GuestMemoryPinner for TestMemoryPinner {
        fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            if !self.allow.load(Ordering::Acquire) {
                return None;
            }
            let label = format!("{size}");
            self.events.lock().unwrap().push(format!("pin:{addr:#x}"));
            Some(Box::new(TestPin {
                events: Arc::clone(&self.events),
                label,
            }))
        }
    }

    fn create_xbox_dev(
        host: Arc<UmaRecordingHost>,
        query: Option<VirtualAllocationQueryCallback>,
        pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) -> *mut c_void {
        let mut ctx = D3D12RuntimeContext::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::new(FrameSink::new()),
            None,
        );
        if let Some(q) = query {
            ctx = ctx.with_virtual_allocation_query(q);
        }
        if let Some(p) = pinner {
            ctx = ctx.with_guest_memory_pinner(p);
        }
        let _guard = ctx.enter();
        let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!dev_ptr.is_null());
        dev_ptr
    }

    unsafe fn release_com(ptr: *mut c_void) -> u32 {
        let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
        unsafe { ((*vtbl).release)(ptr) }
    }

    unsafe fn call_slot133(
        dev_ptr: *mut c_void,
        addr: u64,
        desc: &D3D12_RESOURCE_DESC,
    ) -> *mut c_void {
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let slot133 = unsafe { transmute::<usize, XboxDeviceExtensionFn>(*vtbl.add(133)) };
        let mut res_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            slot133(
                dev_ptr,
                addr as usize,
                std::ptr::from_ref(desc) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
                std::ptr::from_mut(&mut res_ptr) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!res_ptr.is_null());
        res_ptr
    }

    fn single_region_query(
        base: usize,
        size: usize,
        committed: Arc<AtomicBool>,
        protection: u32,
    ) -> VirtualAllocationQueryCallback {
        Arc::new(move |addr: usize| {
            if addr >= base && addr < base + size {
                Some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: size,
                    region_base: base,
                    region_size: size,
                    committed: committed.load(Ordering::Acquire),
                    protection,
                    is_physical: false,
                })
            } else {
                None
            }
        })
    }

    #[test]
    fn create_placed_resource_x_aligned_zero_copy_import_map_and_drop() {
        let guest = AlignedGuestBuf::new(8192);
        guest.write_bytes(0, &[0xA5; 64]);
        let committed = Arc::new(AtomicBool::new(true));
        let query = single_region_query(guest.addr(), guest.len(), committed, PAGE_READWRITE);
        let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let pin_events = Arc::new(Mutex::new(Vec::new()));
        let pinner = TestMemoryPinner::new(true, Arc::clone(&pin_events));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), Some(query), Some(pinner));

        let rd = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let res_ptr = unsafe { call_slot133(dev_ptr, guest.addr() as u64, &rd) };

        let imports = host.import_calls.lock().unwrap().clone();
        assert_eq!(imports.len(), 1);
        assert_eq!(imports[0].1, guest.addr());
        assert_eq!(imports[0].0.memory, MemoryClass::Upload);
        assert_eq!(imports[0].0.size, 8192);
        assert!(imports[0].0.usage.copy_source);
        assert!(imports[0].0.usage.copy_dest);
        assert!(imports[0].0.usage.vertex);
        assert!(imports[0].0.usage.index);
        assert!(imports[0].0.usage.constant);
        assert!(imports[0].0.usage.shader_read);
        assert!(imports[0].0.usage.unordered_access);
        assert!(imports[0].0.usage.indirect);
        assert!(host.create_calls.lock().unwrap().is_empty());
        assert_eq!(pin_events.lock().unwrap().len(), 1);

        let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
        assert_eq!(res.state.inner.memory_class, MemoryClass::Upload);
        let ResourceHandle::Buffer(buf_id) = res.state.inner.handle else {
            panic!("expected buffer");
        };
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        assert_eq!(
            dev.state
                .buffer_addrs
                .resolve_host_address(&*host, guest.addr() as u64 + 64),
            Some((UmaRecordingHost::bda_for(buf_id) + 64, 8192 - 64))
        );

        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut mapped) },
            S_OK
        );
        assert_eq!(mapped as usize, guest.addr());
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, std::ptr::null()) };

        // Shared slab pin must stay live until the owning device/importer drops.
        assert!(
            !pin_events
                .lock()
                .unwrap()
                .iter()
                .any(|e| e.starts_with("pin_drop:"))
        );
        host.clear_events();
        assert_eq!(unsafe { release_com(res_ptr) }, 0);
        assert!(host.events().is_empty());
        assert!(
            !pin_events
                .lock()
                .unwrap()
                .iter()
                .any(|e| e.starts_with("pin_drop:"))
        );
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
        let events = host.events();
        assert_eq!(
            events,
            vec![
                "wait_idle".to_string(),
                format!("destroy:{}", buf_id.index())
            ]
        );
        assert_eq!(
            pin_events.lock().unwrap().last().map(String::as_str),
            Some("pin_drop:8192")
        );
        // Guest memory must still be intact and untouched after device and resource drop.
        assert_eq!(guest.read_bytes(0, 64), vec![0xA5; 64]);
    }

    #[test]
    fn create_placed_resource_x_unaligned_and_import_error_use_upload_sync() {
        let guest = AlignedGuestBuf::new(8192);
        let offset = 16;
        let len = 128;
        let initial = (0u8..len as u8).collect::<Vec<_>>();
        guest.write_bytes(offset, &initial);
        let committed = Arc::new(AtomicBool::new(true));
        let query = single_region_query(
            guest.addr(),
            guest.len(),
            Arc::clone(&committed),
            PAGE_READWRITE,
        );
        // When host memory import is unavailable, unaligned placed buffers fall back to
        // Upload + GuestVaSync.
        let host = Arc::new(UmaRecordingHost::new(None));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), Some(Arc::clone(&query)), None);

        let rd =
            D3D12_RESOURCE_DESC::buffer(len as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let res_ptr = unsafe { call_slot133(dev_ptr, (guest.addr() + offset) as u64, &rd) };

        assert!(host.import_calls.lock().unwrap().is_empty());
        let creates = host.create_calls.lock().unwrap().clone();
        assert_eq!(creates.len(), 1);
        assert_eq!(creates[0].memory, MemoryClass::Upload);
        assert!(creates[0].usage.copy_dest);
        assert!(creates[0].usage.unordered_access);
        assert!(creates[0].usage.indirect);

        let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
        let ResourceHandle::Buffer(buf_id) = res.state.inner.handle else {
            panic!("expected buffer");
        };
        assert_eq!(host.buffer_bytes(buf_id), initial);

        // Map() on a GuestVaSync resource exposes live guest bytes and syncs writes on Unmap().
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut mapped) },
            S_OK
        );
        assert_eq!(mapped as usize, guest.addr() + offset);
        let seen = unsafe { std::slice::from_raw_parts(mapped as *const u8, len) };
        assert_eq!(seen, initial.as_slice());
        let via_map = vec![0x7E; len];
        unsafe {
            std::ptr::copy_nonoverlapping(via_map.as_ptr(), mapped as *mut u8, len);
        }
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, std::ptr::null()) };
        assert_eq!(host.buffer_bytes(buf_id), via_map);

        // Mutate guest UMA bytes directly (no Map()) and verify flush_all_mapped syncs them.
        let updated = vec![0x5A; len];
        guest.write_bytes(offset, &updated);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        assert_eq!(host.buffer_bytes(buf_id), updated);

        // Flip region to uncommitted: flush must skip cleanly and Map() must fail closed.
        committed.store(false, Ordering::Release);
        let mut bad_mapped: *mut c_void = std::ptr::null_mut();
        assert_ne!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut bad_mapped) },
            S_OK
        );
        guest.write_bytes(offset, &vec![0xCC; len]);
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        assert_eq!(host.buffer_bytes(buf_id), updated);

        assert_eq!(unsafe { release_com(res_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);

        // Import error on an aligned buffer must also fall back to Upload + sync, while a
        // sub-page-aligned buffer on a working import host aliases the shared UMA slab.
        committed.store(true, Ordering::Release);
        let host_err = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        *host_err.fail_import.lock().unwrap() = Some(GpuError::Unsupported("import rejected"));
        let pin_events = Arc::new(Mutex::new(Vec::new()));
        let pinner = TestMemoryPinner::new(true, Arc::clone(&pin_events));
        let dev_err_ptr = create_xbox_dev(
            Arc::clone(&host_err),
            Some(Arc::clone(&query)),
            Some(pinner),
        );
        let rd_aligned = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
        let res_ptr2 = unsafe { call_slot133(dev_err_ptr, guest.addr() as u64, &rd_aligned) };
        assert!(!host_err.import_calls.lock().unwrap().is_empty());
        let creates = host_err.create_calls.lock().unwrap().clone();
        assert_eq!(creates.len(), 1);
        assert_eq!(creates[0].memory, MemoryClass::Upload);
        let res2 = unsafe { &*(res_ptr2 as *const ID3D12Resource) };
        let ResourceHandle::Buffer(buf_id2) = res2.state.inner.handle else {
            panic!("expected buffer");
        };
        assert_eq!(
            host_err.buffer_bytes(buf_id2)[offset..offset + len],
            vec![0xCC; len]
        );
        assert_eq!(unsafe { release_com(res_ptr2) }, 0);
        assert_eq!(unsafe { release_com(dev_err_ptr) }, 0);

        let host_alias = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let pin_events_alias = Arc::new(Mutex::new(Vec::new()));
        let pinner_alias = TestMemoryPinner::new(true, Arc::clone(&pin_events_alias));
        let dev_alias_ptr = create_xbox_dev(
            Arc::clone(&host_alias),
            Some(Arc::clone(&query)),
            Some(pinner_alias),
        );
        let alias_ptr = unsafe { call_slot133(dev_alias_ptr, (guest.addr() + offset) as u64, &rd) };
        assert_eq!(host_alias.import_calls.lock().unwrap().len(), 1);
        assert!(host_alias.create_calls.lock().unwrap().is_empty());
        let mut alias_mapped: *mut c_void = std::ptr::null_mut();
        let alias_res = unsafe { &*(alias_ptr as *const ID3D12Resource) };
        assert_eq!(
            unsafe { ((*alias_res.vtbl).map)(alias_ptr, 0, std::ptr::null(), &mut alias_mapped) },
            S_OK
        );
        assert_eq!(alias_mapped as usize, guest.addr() + offset);
        unsafe { ((*alias_res.vtbl).unmap)(alias_ptr, 0, std::ptr::null()) };
        assert_eq!(unsafe { release_com(alias_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_alias_ptr) }, 0);

        // Without a GuestMemoryPinner, even aligned buffers fall back to Upload + sync.
        let host_no_pin = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let dev_no_pin = create_xbox_dev(Arc::clone(&host_no_pin), Some(query), None);
        let res_no_pin = unsafe { call_slot133(dev_no_pin, guest.addr() as u64, &rd_aligned) };
        assert!(host_no_pin.import_calls.lock().unwrap().is_empty());
        assert_eq!(
            host_no_pin.create_calls.lock().unwrap()[0].memory,
            MemoryClass::Upload
        );
        assert_eq!(unsafe { release_com(res_no_pin) }, 0);
        assert_eq!(unsafe { release_com(dev_no_pin) }, 0);
    }

    #[test]
    fn create_placed_resource_x_unverified_or_nonreadable_falls_back_to_device() {
        const FAKE_VA: u64 = 0x0000_0400_0000_0000;
        let rd = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);

        // Case 1: no virtual_allocation_query installed.
        let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), None, None);
        let res_ptr = unsafe { call_slot133(dev_ptr, FAKE_VA, &rd) };
        assert!(host.import_calls.lock().unwrap().is_empty());
        assert_eq!(
            host.create_calls.lock().unwrap()[0].memory,
            MemoryClass::Device
        );
        assert_eq!(unsafe { release_com(res_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);

        // Case 2: uncommitted, PAGE_NOACCESS, PAGE_GUARD, zero base protection, split uncommitted.
        let cases: Vec<(bool, u32)> = vec![
            (false, PAGE_READWRITE),
            (true, PAGE_NOACCESS),
            (true, PAGE_READWRITE | PAGE_GUARD),
            (true, 0x200), // base protection byte == 0
        ];
        for (is_committed, protect) in cases {
            let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
            let committed = Arc::new(AtomicBool::new(is_committed));
            let query = single_region_query(FAKE_VA as usize, 8192, committed, protect);
            let dev_ptr = create_xbox_dev(Arc::clone(&host), Some(query), None);
            let res_ptr = unsafe { call_slot133(dev_ptr, FAKE_VA, &rd) };
            assert!(host.import_calls.lock().unwrap().is_empty());
            assert_eq!(
                host.create_calls.lock().unwrap()[0].memory,
                MemoryClass::Device
            );
            assert_eq!(unsafe { release_com(res_ptr) }, 0);
            assert_eq!(unsafe { release_com(dev_ptr) }, 0);
        }

        // Case 3: split range where second 4 KiB page is uncommitted.
        let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let split_query: VirtualAllocationQueryCallback = Arc::new(|addr: usize| {
            let base = FAKE_VA as usize;
            if addr >= base && addr < base + 4096 {
                Some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: 8192,
                    region_base: base,
                    region_size: 4096,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: false,
                })
            } else if addr >= base + 4096 && addr < base + 8192 {
                Some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: 8192,
                    region_base: base + 4096,
                    region_size: 4096,
                    committed: false,
                    protection: PAGE_READWRITE,
                    is_physical: false,
                })
            } else {
                None
            }
        });
        let rd_8k = D3D12_RESOURCE_DESC::buffer(8192, D3D12_RESOURCE_FLAG_NONE);
        let dev_ptr = create_xbox_dev(Arc::clone(&host), Some(split_query), None);
        let res_ptr = unsafe { call_slot133(dev_ptr, FAKE_VA, &rd_8k) };
        assert!(host.import_calls.lock().unwrap().is_empty());
        assert_eq!(
            host.create_calls.lock().unwrap()[0].memory,
            MemoryClass::Device
        );
        assert_eq!(unsafe { release_com(res_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
    }

    #[test]
    fn create_placed_resource_x_texture_deferred_commit_map_and_flush() {
        use nyxia_d3d12::com::E_FAIL;
        use nyxia_d3d12::types::DXGI_FORMAT_R8G8B8A8_UNORM;

        let guest = AlignedGuestBuf::new(4096);
        let committed = Arc::new(AtomicBool::new(false));
        let query = single_region_query(
            guest.addr(),
            guest.len(),
            Arc::clone(&committed),
            PAGE_READWRITE,
        );
        let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), Some(query), None);

        let rd = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            4,
            2,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let res_ptr = unsafe { call_slot133(dev_ptr, guest.addr() as u64, &rd) };
        let res = unsafe { &*(res_ptr as *const ID3D12Resource) };

        // Initially uncommitted: backing is still attached, so Map returns E_FAIL (not E_INVALIDARG).
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut mapped) },
            E_FAIL
        );
        assert!(host.copied_b2t.lock().unwrap().is_empty());

        // Commit the backing VA (simulating XMemMapPhysicalPages) -> Map now succeeds.
        committed.store(true, Ordering::Release);
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut mapped) },
            S_OK
        );
        assert_eq!(mapped as usize, guest.addr());

        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let initial = [0x10u8, 0x20, 0x30, 0x40];
        guest.write_bytes(0, &initial);
        unsafe { ((*res.vtbl).unmap)(res_ptr, 0, std::ptr::null()) };
        assert!(host.copied_b2t.lock().unwrap().is_empty());
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        {
            let copies = host.copied_b2t.lock().unwrap();
            assert_eq!(copies.len(), 1);
            assert_eq!(&copies[0].1[0..4], &initial);
        }

        // Write updated pixels after Unmap and flush via queue submission.
        let updated = [0xFEu8, 0xED, 0xFA, 0xCE];
        guest.write_bytes(0, &updated);
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        {
            let copies = host.copied_b2t.lock().unwrap();
            assert_eq!(copies.len(), 2);
            assert_eq!(&copies[1].1[0..4], &updated);
        }

        assert_eq!(unsafe { release_com(res_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
    }

    unsafe fn call_slot70_tex(
        dev_ptr: *mut c_void,
        rdesc: &D3D12_RESOURCE_DESC,
        sdesc: &super::D3D12_SHADER_RESOURCE_VIEW_DESC_X,
        dest: super::D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> super::HRESULT {
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let slot70 = unsafe { transmute::<usize, super::Slot70Fn>(*vtbl.add(70)) };
        unsafe {
            slot70(
                dev_ptr,
                std::ptr::from_ref(rdesc).cast_mut().cast(),
                std::ptr::from_ref(sdesc) as u64,
                dest.ptr as *const _,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        }
    }

    fn create_heap(
        dev_ptr: *mut c_void,
        ty: u32,
        count: u32,
    ) -> (*mut c_void, super::D3D12_CPU_DESCRIPTOR_HANDLE) {
        let heap = super::create_descriptor_heap(dev_ptr, ty, count);
        let base = super::heap_cpu_start(heap);
        (heap, base)
    }

    #[test]
    fn create_srv_x_placed_2d_reuses_texture_unpacks_mips_and_unregisters_on_release() {
        use super::{
            CpuDescriptorSlot, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_SHADER_RESOURCE_VIEW_DESC_X, DXGI_FORMAT_R8G8B8A8_UNORM, Format, read_heap_slot,
        };
        use gantry_host_api::resource::TextureViewDimension;
        use nyxia_d3d12::types::D3D12_SRV_DIMENSION_TEXTURE2D;

        const GUEST_VA: u64 = 0x0000_0500_0000_0000;
        let host = Arc::new(UmaRecordingHost::new(None));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), None, None);
        let (heap, base) = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

        let mut rd = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd.mip_levels = 4;

        let res_ptr = unsafe { call_slot133(dev_ptr, GUEST_VA, &rd) };
        let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
        let ResourceHandle::Texture {
            id: placed_id,
            format: placed_fmt,
        } = res.state.inner.handle
        else {
            panic!("expected placed texture handle");
        };
        assert_eq!(placed_fmt, Format::R8G8B8A8Unorm);
        assert_eq!(res.state.inner.gpu_address, GUEST_VA);
        assert_eq!(host.tex_creates.lock().unwrap().len(), 1);

        let reg_entry = dev
            .state
            .texture_addrs
            .resolve(GUEST_VA)
            .expect("placed texture registered by guest VA");
        assert_eq!(reg_entry.texture_id, placed_id);
        assert_eq!(reg_entry.mip_levels, 4);
        assert_eq!(reg_entry.width, 64);
        assert_eq!(reg_entry.height, 64);
        assert_eq!(reg_entry.depth_or_array, 1);

        // Slot 0: packed MostDetailedMip=1, MipLevels=2.
        let srv_sub = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            first_element_or_mip: (2u64 << 32) | 1u64,
            gpu_virtual_address: GUEST_VA,
            ..Default::default()
        };
        let slot0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd, &srv_sub, slot0) },
            S_OK
        );
        assert_eq!(host.tex_creates.lock().unwrap().len(), 1);
        let (view0_id, view0_desc) = host.tex_view_creates.lock().unwrap()[0];
        assert_eq!(view0_desc.texture, placed_id);
        assert_eq!(view0_desc.dimension, TextureViewDimension::D2);
        assert_eq!(view0_desc.format, Format::R8G8B8A8Unorm);
        assert_eq!(view0_desc.base_mip, 1);
        assert_eq!(view0_desc.mip_count, 2);
        assert_eq!(
            read_heap_slot(heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Texture(view0_id))
        );

        // Slot 1: MostDetailedMip=1, MipLevels=u32::MAX (-1 -> all 3 remaining mips).
        let srv_all_rem = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            first_element_or_mip: (u64::from(u32::MAX) << 32) | 1u64,
            ..srv_sub
        };
        let slot1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + 32 };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd, &srv_all_rem, slot1) },
            S_OK
        );
        assert_eq!(host.tex_creates.lock().unwrap().len(), 1);
        let (view1_id, view1_desc) = host.tex_view_creates.lock().unwrap()[1];
        assert_eq!(view1_desc.texture, placed_id);
        assert_eq!(view1_desc.base_mip, 1);
        assert_eq!(view1_desc.mip_count, 3);
        assert_eq!(
            read_heap_slot(heap, 1),
            CpuDescriptorSlot::Shader(Descriptor::Texture(view1_id))
        );

        // Slot 2: live-probe value 4294967296 (0x1_0000_0000 -> MostDetailedMip=0, MipLevels=1).
        let srv_probe = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            first_element_or_mip: 4_294_967_296,
            ..srv_sub
        };
        let slot2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + 64 };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd, &srv_probe, slot2) },
            S_OK
        );
        let (_, view2_desc) = host.tex_view_creates.lock().unwrap()[2];
        assert_eq!(view2_desc.base_mip, 0);
        assert_eq!(view2_desc.mip_count, 1);

        // Releasing the placed resource unregisters its VA immediately and defers host texture
        // destruction until DeviceState::drop quiesces the host.
        assert_eq!(unsafe { release_com(res_ptr) }, 0);
        assert!(dev.state.texture_addrs.resolve(GUEST_VA).is_none());
        let expected_destroy = format!(
            "destroy_tex:{}:{}",
            placed_id.index(),
            placed_id.generation()
        );
        assert!(!host.tex_events.lock().unwrap().contains(&expected_destroy));

        assert_eq!(unsafe { release_com(heap) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
        assert!(host.tex_events.lock().unwrap().contains(&expected_destroy));
    }

    #[test]
    fn create_srv_x_inline_dimensions_typeless_cache_and_drop() {
        use super::{
            CpuDescriptorSlot, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
            DXGI_FORMAT_R8G8B8A8_UNORM, Format, read_heap_slot,
        };
        use gantry_host_api::resource::TextureViewDimension;
        use nyxia_d3d12::types::{
            D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, DXGI_FORMAT_R8G8B8A8_TYPELESS,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        };

        let host = Arc::new(UmaRecordingHost::new(None));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), None, None);
        let (heap, base) = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16);
        let slot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base.ptr + i * 32,
        };

        // 0: Inline Texture2D with typeless resource format + sRGB SRV format + mip_levels=0 (full chain).
        let mut rd_2d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            32,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_2d.mip_levels = 0; // expands to 6 mips for max(32, 16) = 32
        let srv_2d = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            first_element_or_mip: u64::from(u32::MAX) << 32,
            gpu_virtual_address: 0x0000_0600_0000_1000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_2d, &srv_2d, slot(0)) },
            S_OK
        );
        let (tex2d_id, tex2d_desc) = host.tex_creates.lock().unwrap()[0];
        assert_eq!(tex2d_desc.format, Format::R8G8B8A8UnormSrgb);
        assert_eq!(tex2d_desc.mip_levels, 6);
        let (view2d_id, view2d_desc) = host.tex_view_creates.lock().unwrap()[0];
        assert_eq!(view2d_desc.texture, tex2d_id);
        assert_eq!(view2d_desc.dimension, TextureViewDimension::D2);
        assert_eq!(view2d_desc.format, Format::R8G8B8A8UnormSrgb);
        assert_eq!(view2d_desc.base_mip, 0);
        assert_eq!(view2d_desc.mip_count, 6);
        assert_eq!(
            read_heap_slot(heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Texture(view2d_id))
        );

        // 1: Repeated call with same VA/desc reuses cached inline texture and view.
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_2d, &srv_2d, slot(1)) },
            S_OK
        );
        assert_eq!(host.tex_creates.lock().unwrap().len(), 1);
        assert_eq!(host.tex_view_creates.lock().unwrap().len(), 1);
        assert_eq!(
            read_heap_slot(heap, 1),
            CpuDescriptorSlot::Shader(Descriptor::Texture(view2d_id))
        );

        // 2: Inline Texture3D.
        let mut rd_3d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            8,
            8,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        rd_3d.depth_or_array_size = 4;
        rd_3d.mip_levels = 1;
        let srv_3d = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            first_element_or_mip: 1u64 << 32,
            gpu_virtual_address: 0x0000_0600_0000_2000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_3d, &srv_3d, slot(2)) },
            S_OK
        );
        let (tex3d_id, tex3d_desc) = host.tex_creates.lock().unwrap()[1];
        assert_eq!(tex3d_desc.depth, 4);
        assert_eq!(tex3d_desc.array_layers, 1);
        let (view3d_id, view3d_desc) = host.tex_view_creates.lock().unwrap()[1];
        assert_eq!(view3d_desc.texture, tex3d_id);
        assert_eq!(view3d_desc.dimension, TextureViewDimension::D3);
        assert_eq!(view3d_desc.layer_count, 1);
        assert_eq!(
            read_heap_slot(heap, 2),
            CpuDescriptorSlot::Shader(Descriptor::Texture(view3d_id))
        );

        // 3: Inline TextureCube.
        let mut rd_cube = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_cube.depth_or_array_size = 6;
        let srv_cube = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            first_element_or_mip: 1u64 << 32,
            gpu_virtual_address: 0x0000_0600_0000_3000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_cube, &srv_cube, slot(3)) },
            S_OK
        );
        let (tex_cube_id, _) = host.tex_creates.lock().unwrap()[2];
        let (_, view_cube_desc) = host.tex_view_creates.lock().unwrap()[2];
        assert_eq!(view_cube_desc.texture, tex_cube_id);
        assert_eq!(view_cube_desc.dimension, TextureViewDimension::Cube);
        assert_eq!(view_cube_desc.base_layer, 0);
        assert_eq!(view_cube_desc.layer_count, 6);

        // 4: Inline Texture2DArray (slice range 2..6 of 8 layers).
        let mut rd_arr = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_arr.depth_or_array_size = 8;
        let srv_arr = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 2,  // FirstArraySlice
            structure_byte_stride: 4, // ArraySize
            gpu_virtual_address: 0x0000_0600_0000_4000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_arr, &srv_arr, slot(4)) },
            S_OK
        );
        let (tex_arr_id, _) = host.tex_creates.lock().unwrap()[3];
        let (_, view_arr_desc) = host.tex_view_creates.lock().unwrap()[3];
        assert_eq!(view_arr_desc.texture, tex_arr_id);
        assert_eq!(view_arr_desc.dimension, TextureViewDimension::D2Array);
        assert_eq!(view_arr_desc.base_layer, 2);
        assert_eq!(view_arr_desc.layer_count, 4);

        // 5: Inline Texture1D.
        let mut rd_1d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            1,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_1d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        rd_1d.depth_or_array_size = 1;
        rd_1d.mip_levels = 1;
        let srv_1d = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE1D,
            first_element_or_mip: 1u64 << 32,
            gpu_virtual_address: 0x0000_0600_0000_5000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_1d, &srv_1d, slot(5)) },
            S_OK
        );
        let (_, view_1d_desc) = host.tex_view_creates.lock().unwrap()[4];
        assert_eq!(view_1d_desc.dimension, TextureViewDimension::D1);
        assert_eq!(view_1d_desc.layer_count, 1);

        // 6: Inline TextureCubeArray (2 cubes = 12 layers).
        let mut rd_ca = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_ca.depth_or_array_size = 12;
        let srv_ca = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 0,  // First2DArrayFace
            structure_byte_stride: 2, // NumCubes
            gpu_virtual_address: 0x0000_0600_0000_6000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_ca, &srv_ca, slot(6)) },
            S_OK
        );
        let (_, view_ca_desc) = host.tex_view_creates.lock().unwrap()[5];
        assert_eq!(view_ca_desc.dimension, TextureViewDimension::CubeArray);
        assert_eq!(view_ca_desc.base_layer, 0);
        assert_eq!(view_ca_desc.layer_count, 12);

        let created_tex_count = host.tex_creates.lock().unwrap().len();
        let created_view_count = host.tex_view_creates.lock().unwrap().len();
        assert_eq!(created_tex_count, 6);
        assert_eq!(created_view_count, 6);

        // Dropping device destroys all inline views BEFORE destroying inline textures.
        assert_eq!(unsafe { release_com(heap) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);

        let events = host.tex_events.lock().unwrap().clone();
        let last_view_destroy = events
            .iter()
            .rposition(|e| e.starts_with("destroy_view:"))
            .expect("inline views destroyed on device drop");
        let first_tex_destroy = events
            .iter()
            .position(|e| e.starts_with("destroy_tex:"))
            .expect("inline textures destroyed on device drop");
        assert!(last_view_destroy < first_tex_destroy);
        assert_eq!(
            events
                .iter()
                .filter(|e| e.starts_with("destroy_view:"))
                .count(),
            created_view_count
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| e.starts_with("destroy_tex:"))
                .count(),
            created_tex_count
        );
    }

    #[test]
    fn create_srv_x_texture_negative_cases_fail_closed() {
        use super::{
            CpuDescriptorSlot, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_SHADER_RESOURCE_VIEW_DESC_X, DXGI_FORMAT_R8G8B8A8_UNORM, read_heap_slot,
        };
        use nyxia_d3d12::types::{
            D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        };

        let host = Arc::new(UmaRecordingHost::new(None));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), None, None);
        let (heap, base) = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);
        let slot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base.ptr + i * 32,
        };

        let mut rd_2d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_2d.mip_levels = 2;

        // 0: Zero GPU VA -> null descriptor written, no texture created.
        let srv_zero_va = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            gpu_virtual_address: 0,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_2d, &srv_zero_va, slot(0)) },
            S_OK
        );
        assert_eq!(
            read_heap_slot(heap, 0),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(
                gantry_host_api::descriptor::BufferView::raw(0, 0)
            ))
        );

        // 1: Mismatched resource vs view dimension (2D resource, 3D SRV).
        let srv_mismatch_3d = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            gpu_virtual_address: 0x0000_0700_0000_1000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_2d, &srv_mismatch_3d, slot(1)) },
            S_OK
        );
        assert_eq!(read_heap_slot(heap, 1), CpuDescriptorSlot::Empty);

        // 2: Mismatched resource vs view dimension (1D resource, Cube SRV).
        let mut rd_1d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            1,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_1d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        rd_1d.depth_or_array_size = 6;
        rd_1d.mip_levels = 1;
        let srv_mismatch_cube = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            gpu_virtual_address: 0x0000_0700_0000_2000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_1d, &srv_mismatch_cube, slot(2)) },
            S_OK
        );
        assert_eq!(read_heap_slot(heap, 2), CpuDescriptorSlot::Empty);

        // 3: Out-of-range MostDetailedMip (2 >= mip_levels 2).
        let srv_oob_mip = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            first_element_or_mip: (1u64 << 32) | 2u64,
            gpu_virtual_address: 0x0000_0700_0000_3000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_2d, &srv_oob_mip, slot(3)) },
            S_OK
        );
        assert_eq!(read_heap_slot(heap, 3), CpuDescriptorSlot::Empty);

        // 4: Out-of-range FirstArraySlice for Texture2DArray.
        let srv_oob_slice = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            num_elements_or_mips: 4,
            structure_byte_stride: 1,
            gpu_virtual_address: 0x0000_0700_0000_3000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_2d, &srv_oob_slice, slot(4)) },
            S_OK
        );
        assert_eq!(read_heap_slot(heap, 4), CpuDescriptorSlot::Empty);

        // 5: Non-square TextureCube fails closed.
        let mut rd_rect_6 = rd_2d;
        rd_rect_6.depth_or_array_size = 6;
        let srv_rect_cube = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            gpu_virtual_address: 0x0000_0700_0000_4000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_rect_6, &srv_rect_cube, slot(5)) },
            S_OK
        );
        assert_eq!(read_heap_slot(heap, 5), CpuDescriptorSlot::Empty);

        // 6: Unaligned First2DArrayFace for TextureCubeArray fails closed.
        let mut rd_ca = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd_ca.depth_or_array_size = 12;
        let srv_bad_ca = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            num_elements_or_mips: 3, // not a multiple of 6
            structure_byte_stride: 1,
            gpu_virtual_address: 0x0000_0700_0000_5000,
            ..Default::default()
        };
        assert_eq!(
            unsafe { call_slot70_tex(dev_ptr, &rd_ca, &srv_bad_ca, slot(6)) },
            S_OK
        );
        assert_eq!(read_heap_slot(heap, 6), CpuDescriptorSlot::Empty);

        assert!(host.tex_view_creates.lock().unwrap().is_empty());
        assert_eq!(unsafe { release_com(heap) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
    }

    #[test]
    fn packed16_formats_mapping_feature_support_resources_and_views() {
        use super::{D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Format};
        use nyxia_d3d12::device::ID3D12DeviceVtbl;
        use nyxia_d3d12::types::{
            D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT,
            D3D12_FORMAT_SUPPORT1_BLENDABLE, D3D12_FORMAT_SUPPORT1_BUFFER,
            D3D12_FORMAT_SUPPORT1_DISPLAY, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET,
            D3D12_FORMAT_SUPPORT1_RENDER_TARGET, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE,
            D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW, D3D12_HEAP_FLAG_NONE,
            D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RENDER_TARGET_VIEW_DESC,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_TEXTURE2D,
            DXGI_FORMAT_B5G5R5A1_UNORM, DXGI_FORMAT_B5G6R5_UNORM,
            d3d12_committed_resource_footprint, dxgi_format_block_info, dxgi_to_format,
        };

        let cases = [
            (DXGI_FORMAT_B5G6R5_UNORM, 85u32, Format::B5G6R5Unorm),
            (DXGI_FORMAT_B5G5R5A1_UNORM, 86u32, Format::B5G5R5A1Unorm),
        ];

        let host = Arc::new(UmaRecordingHost::new(None));
        let dev_ptr = create_xbox_dev(Arc::clone(&host), None, None);
        let dvt = unsafe { &*(*(dev_ptr as *const *const ID3D12DeviceVtbl)) };
        let (rtv_heap, rtv_base) = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 8);
        let (srv_heap, srv_base) = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8);

        let heap_props = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };

        for (idx, (dxgi_fmt, raw_val, expected_fmt)) in cases.into_iter().enumerate() {
            assert_eq!(dxgi_fmt, raw_val);
            assert_eq!(dxgi_to_format(dxgi_fmt), Some(expected_fmt));
            assert_eq!(dxgi_format_block_info(dxgi_fmt), Some((1, 2)));

            let mut rd = D3D12_RESOURCE_DESC::texture_2d(
                dxgi_fmt,
                256,
                128,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            );
            rd.mip_levels = 1;
            // 256 * 2 = 512 bytes per row (256-aligned), 128 rows = 65536 bytes (64 KiB aligned).
            assert_eq!(d3d12_committed_resource_footprint(&rd), Some(65_536));

            // CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT).
            let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                format: dxgi_fmt,
                support1: 0,
                support2: 0,
            };
            assert_eq!(
                unsafe {
                    (dvt.check_feature_support)(
                        dev_ptr,
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut fs).cast(),
                        std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
                    )
                },
                S_OK
            );
            let required_s1 = D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                | D3D12_FORMAT_SUPPORT1_BLENDABLE
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET;
            assert_eq!(fs.support1 & required_s1, required_s1);
            assert_eq!(
                fs.support1
                    & (D3D12_FORMAT_SUPPORT1_BUFFER
                        | D3D12_FORMAT_SUPPORT1_DISPLAY
                        | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW),
                0
            );
            assert_eq!(fs.support2, 0);

            // CreateCommittedResource with ALLOW_RENDER_TARGET and RENDER_TARGET state.
            let mut committed: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                (dvt.create_committed_resource)(
                    dev_ptr,
                    &heap_props,
                    D3D12_HEAP_FLAG_NONE,
                    &rd,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut committed,
                )
            };
            assert_eq!(hr, S_OK);
            assert!(!committed.is_null());
            let committed_res = unsafe { &*(committed as *const ID3D12Resource) };
            let ResourceHandle::Texture {
                id: committed_id,
                format: committed_fmt,
            } = committed_res.state.inner.handle
            else {
                panic!("expected committed texture handle");
            };
            assert_eq!(committed_fmt, expected_fmt);

            // Console CreatePlacedResourceX (slot 133) with initialLayout = RENDER_TARGET.
            let guest_va = 0x0000_0800_0000_0000u64 + (idx as u64) * 0x0010_0000;
            let vtbl = unsafe { *(dev_ptr as *const *const usize) };
            let slot133 = unsafe { transmute::<usize, XboxDeviceExtensionFn>(*vtbl.add(133)) };
            let mut placed: *mut c_void = std::ptr::null_mut();
            let hr_placed = unsafe {
                slot133(
                    dev_ptr,
                    guest_va as usize,
                    std::ptr::from_ref(&rd) as usize,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                    0,
                    std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
                    std::ptr::from_mut(&mut placed) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr_placed, S_OK);
            assert!(!placed.is_null());
            let placed_res = unsafe { &*(placed as *const ID3D12Resource) };
            let ResourceHandle::Texture {
                id: placed_id,
                format: placed_fmt,
            } = placed_res.state.inner.handle
            else {
                panic!("expected placed texture handle");
            };
            assert_eq!(placed_fmt, expected_fmt);

            // CreateRenderTargetView & CreateShaderResourceView on both resources.
            let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
                format: dxgi_fmt,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                mip_slice: 0,
                plane_slice: 0,
            };
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: dxgi_fmt,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 0,
                num_elements_or_mips: 1,
                structure_byte_stride: 0,
            };
            for (sub, (res_ptr, expected_id)) in [(committed, committed_id), (placed, placed_id)]
                .into_iter()
                .enumerate()
            {
                let slot_idx = idx * 2 + sub;
                let rtv_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: rtv_base.ptr + slot_idx * 32,
                };
                let srv_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_base.ptr + slot_idx * 32,
                };
                let before = host.tex_view_creates.lock().unwrap().len();
                unsafe {
                    (dvt.create_render_target_view)(dev_ptr, res_ptr, &rtv_desc, rtv_handle);
                    (dvt.create_shader_resource_view)(dev_ptr, res_ptr, &srv_desc, srv_handle);
                }
                let views = host.tex_view_creates.lock().unwrap();
                assert_eq!(views.len(), before + 2);
                assert_eq!(views[before].1.texture, expected_id);
                assert_eq!(views[before].1.format, expected_fmt);
                assert_eq!(views[before + 1].1.texture, expected_id);
                assert_eq!(views[before + 1].1.format, expected_fmt);
            }

            assert_eq!(unsafe { release_com(placed) }, 0);
            assert_eq!(unsafe { release_com(committed) }, 0);
        }

        assert_eq!(unsafe { release_com(srv_heap) }, 0);
        assert_eq!(unsafe { release_com(rtv_heap) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
    }

    #[test]
    fn create_placed_resource_x_physical_range_skips_import_and_uses_transient_pin() {
        use nyxia_d3d12::com::IID_ID3D12COMMAND_QUEUE;
        use nyxia_d3d12::exports::{
            BackingAlias, BackingAliasResolver, XboxPageMappingOp, XboxVirtualMemoryMapper,
        };
        use nyxia_d3d12::queue::{
            D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
            XBOX_PAGE_MAPPING_OP_UNMAP, XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
        };
        use nyxia_d3d12::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

        struct TrackingNonContiguousMapper {
            non_contiguous: Arc<AtomicBool>,
        }
        impl XboxVirtualMemoryMapper for TrackingNonContiguousMapper {
            fn apply_page_mappings(&self, _ops: &[XboxPageMappingOp]) -> bool {
                self.non_contiguous.store(true, Ordering::Release);
                true
            }
        }

        const ALIGN_64K: usize = 65_536;
        // Allocate a 64 KiB-aligned backing covering:
        // [static_phys .. static_phys + 64 KiB): static MEM_PHYSICAL (never UpdatePageMappingsX)
        // [sparse_phys .. sparse_phys + 64 KiB): sparse MEM_PHYSICAL (targeted by UpdatePageMappingsX)
        // [reg_addr    .. reg_addr    + 64 KiB): ordinary VirtualAlloc (is_physical: false)
        let mut backing = vec![0u8; 4 * ALIGN_64K];
        let static_phys = (backing.as_ptr() as usize + (ALIGN_64K - 1)) & !(ALIGN_64K - 1);
        let static_off = static_phys - backing.as_ptr() as usize;
        let sparse_phys = static_phys + ALIGN_64K;
        let sparse_off = static_off + ALIGN_64K;
        let reg_addr = sparse_phys + ALIGN_64K;
        let reg_off = sparse_off + ALIGN_64K;
        backing[static_off..static_off + 128].fill(0x52);
        backing[sparse_off..sparse_off + 128].fill(0x3A);
        backing[reg_off..reg_off + 128].fill(0x7B);

        let sparse_committed = Arc::new(AtomicBool::new(true));
        let sparse_committed_q = Arc::clone(&sparse_committed);
        let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            if addr >= static_phys && addr < sparse_phys {
                Some(GuestVirtualAllocation {
                    allocation_base: static_phys,
                    allocation_size: ALIGN_64K,
                    region_base: static_phys,
                    region_size: ALIGN_64K,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: true,
                })
            } else if addr >= sparse_phys && addr < reg_addr {
                Some(GuestVirtualAllocation {
                    allocation_base: sparse_phys,
                    allocation_size: ALIGN_64K,
                    region_base: sparse_phys,
                    region_size: ALIGN_64K,
                    committed: sparse_committed_q.load(Ordering::Acquire),
                    protection: PAGE_READWRITE,
                    is_physical: true,
                })
            } else if addr >= reg_addr && addr < reg_addr + ALIGN_64K {
                Some(GuestVirtualAllocation {
                    allocation_base: reg_addr,
                    allocation_size: ALIGN_64K,
                    region_base: reg_addr,
                    region_size: ALIGN_64K,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: false,
                })
            } else {
                None
            }
        });

        let sparse_non_contiguous = Arc::new(AtomicBool::new(false));
        let sparse_nc_r = Arc::clone(&sparse_non_contiguous);
        let alias_resolver: BackingAliasResolver = Arc::new(move |va: u64, size: u64| {
            let end = va.saturating_add(size.max(1));
            if sparse_nc_r.load(Ordering::Acquire)
                && va < (sparse_phys + ALIGN_64K) as u64
                && end > sparse_phys as u64
            {
                BackingAlias::NonContiguousOrUnmapped
            } else {
                BackingAlias::NotAliased
            }
        });

        let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let pin_events = Arc::new(Mutex::new(Vec::new()));
        let pinner = TestMemoryPinner::new(true, Arc::clone(&pin_events));
        let ctx = D3D12RuntimeContext::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::new(FrameSink::new()),
            None,
        )
        .with_virtual_allocation_query(query)
        .with_guest_memory_pinner(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>)
        .with_backing_alias_resolver(alias_resolver);
        let _ctx_guard = ctx.enter();
        let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &riid,
                    &mut dev_ptr,
                )
            },
            S_OK
        );

        let live_pins = |events: &Arc<Mutex<Vec<String>>>| -> isize {
            let ev = events.lock().unwrap();
            let acq = ev.iter().filter(|e| e.starts_with("pin:")).count() as isize;
            let drp = ev.iter().filter(|e| e.starts_with("pin_drop:")).count() as isize;
            acq - drp
        };

        // 1. Static MEM_PHYSICAL placed UAV buffer (NOT targeted by UpdatePageMappingsX):
        //    bypasses UmaAutoImporter slab aliasing and uses direct exact-range `buffer-imported`
        //    (`import_host_buffer` with exact 4096-byte footprint, NOT 64 KiB).
        let rd_phys = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let static_res_ptr = unsafe { call_slot133(dev_ptr, static_phys as u64, &rd_phys) };
        {
            let imports = host.import_calls.lock().unwrap();
            assert_eq!(imports.len(), 1);
            assert_eq!(imports[0].1, static_phys);
            assert_eq!(imports[0].0.size, 4096);
            assert!(imports[0].0.usage.unordered_access);
        }
        assert!(host.create_calls.lock().unwrap().is_empty());
        assert_eq!(live_pins(&pin_events), 1);
        // Releasing the direct `buffer-imported` resource immediately drops its pin (not retained
        // by UmaAutoImporter).
        assert_eq!(unsafe { release_com(static_res_ptr) }, 0);
        assert_eq!(live_pins(&pin_events), 0);

        // 2. Mark `sparse_phys` as sparse-remapped by running `UpdatePageMappingsX` (queue slot 31)
        //    via an Xbox command queue created on this device.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_queue)(
                    dev_ptr,
                    &q_desc,
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut queue_ptr,
                )
            },
            S_OK
        );
        let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
        queue.set_xbox_vm_mapper(Some(Arc::new(TrackingNonContiguousMapper {
            non_contiguous: Arc::clone(&sparse_non_contiguous),
        })));
        let slot31 = unsafe {
            (*queue.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
                .update_page_mappings_x
        };
        let unmap_range = [D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 0,
            num_pages: 1,
        }];
        let unmap_region = [D3D12XboxPageMappingRegion {
            va: sparse_phys as u64,
            num_ranges: 1,
            _pad: 0,
            p_ranges: unmap_range.as_ptr(),
        }];
        assert_eq!(
            unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
            S_OK
        );
        assert_eq!(unsafe { release_com(queue_ptr) }, 0);

        // 3. Placed buffer over the now sparse-remapped MEM_PHYSICAL reservation: never calls
        //    `import_host_buffer`, holds 0 permanent pins, copies initial bytes under transient
        //    pin, syncs mutations, skips when unmapped, and resumes on remap.
        pin_events.lock().unwrap().clear();
        let phys_res_ptr = unsafe { call_slot133(dev_ptr, sparse_phys as u64, &rd_phys) };
        assert_eq!(host.import_calls.lock().unwrap().len(), 1);
        assert_eq!(host.create_calls.lock().unwrap().len(), 1);
        assert_eq!(
            host.create_calls.lock().unwrap()[0].memory,
            MemoryClass::Upload
        );
        assert_eq!(live_pins(&pin_events), 0);
        assert_eq!(
            pin_events.lock().unwrap().as_slice(),
            &[format!("pin:{sparse_phys:#x}"), "pin_drop:4096".to_string()]
        );

        let phys_res = unsafe { &*(phys_res_ptr as *const ID3D12Resource) };
        let ResourceHandle::Buffer(phys_buf_id) = phys_res.state.inner.handle else {
            panic!("expected buffer");
        };
        assert_eq!(&host.buffer_bytes(phys_buf_id)[..128], &[0x3Au8; 128]);

        // Mutate guest RAM -> flush acquires transient pin, syncs bytes, releases pin immediately.
        backing[sparse_off..sparse_off + 128].fill(0x9C);
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        assert_eq!(live_pins(&pin_events), 0);
        assert_eq!(&host.buffer_bytes(phys_buf_id)[..128], &[0x9Cu8; 128]);

        // Unmap physical range (via query or pinner rejection) -> flush skips cleanly.
        sparse_committed.store(false, Ordering::Release);
        backing[sparse_off..sparse_off + 128].fill(0xDD);
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        assert_eq!(live_pins(&pin_events), 0);
        assert_eq!(&host.buffer_bytes(phys_buf_id)[..128], &[0x9Cu8; 128]);

        sparse_committed.store(true, Ordering::Release);
        pinner.allow.store(false, Ordering::Release);
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        assert_eq!(live_pins(&pin_events), 0);
        assert_eq!(&host.buffer_bytes(phys_buf_id)[..128], &[0x9Cu8; 128]);

        // Remap -> flush resumes syncing and immediately releases transient pin.
        pinner.allow.store(true, Ordering::Release);
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        assert_eq!(live_pins(&pin_events), 0);
        assert_eq!(&host.buffer_bytes(phys_buf_id)[..128], &[0xDDu8; 128]);

        // 4. Ordinary non-physical placed buffer on the same device still uses zero-copy
        //    `import_host_buffer` + permanent pin unchanged.
        let rd_reg = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
        let reg_res_ptr = unsafe { call_slot133(dev_ptr, reg_addr as u64, &rd_reg) };
        assert_eq!(host.import_calls.lock().unwrap().len(), 2);
        assert_eq!(host.import_calls.lock().unwrap()[1].1, reg_addr);
        assert_eq!(live_pins(&pin_events), 1);

        assert_eq!(unsafe { release_com(phys_res_ptr) }, 0);
        assert_eq!(unsafe { release_com(reg_res_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
        assert_eq!(live_pins(&pin_events), 0);

        // 5. Rounding-up tail guards:
        //    (a) a non-physical buffer whose rounded `import_size` extends into an adjacent
        //        `MEM_PHYSICAL` allocation must NOT call `import_host_buffer` or hold a permanent pin;
        //    (b) a static `MEM_PHYSICAL` buffer whose rounded `import_size` extends into a
        //        DIFFERENT `MEM_PHYSICAL` reservation must ALSO fall back without permanent pin.
        let mut tail_backing = vec![0u8; 32_768];
        let tail_non_phys = (tail_backing.as_ptr() as usize + 8191) & !8191;
        let tail_off = tail_non_phys - tail_backing.as_ptr() as usize;
        let tail_phys_a = tail_non_phys + 4096;
        let tail_phys_b = tail_non_phys + 12_288;
        tail_backing[tail_off..tail_off + 256].fill(0x44);
        tail_backing[tail_off + 8192..tail_off + 8192 + 256].fill(0x66);
        let tail_query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            if addr >= tail_non_phys && addr < tail_phys_a {
                Some(GuestVirtualAllocation {
                    allocation_base: tail_non_phys,
                    allocation_size: 4096,
                    region_base: tail_non_phys,
                    region_size: 4096,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: false,
                })
            } else if addr >= tail_phys_a && addr < tail_phys_b {
                Some(GuestVirtualAllocation {
                    allocation_base: tail_phys_a,
                    allocation_size: 8192,
                    region_base: tail_phys_a,
                    region_size: 8192,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: true,
                })
            } else if addr >= tail_phys_b && addr < tail_non_phys + 24_576 {
                Some(GuestVirtualAllocation {
                    allocation_base: tail_phys_b,
                    allocation_size: 12_288,
                    region_base: tail_phys_b,
                    region_size: 12_288,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: true,
                })
            } else {
                None
            }
        });
        // Alignment 8192 forces `import_size` for:
        // - a 256-byte buffer at `tail_non_phys` (8192-aligned) to round up to 8192, straddling
        //   into `tail_phys_a`;
        // - a 256-byte buffer at `tail_phys_a + 4096` (8192-aligned) to round up to 8192,
        //   straddling across `tail_phys_b` (different `allocation_base`).
        let tail_host = Arc::new(UmaRecordingHost::new(Some(8192)));
        let tail_events = Arc::new(Mutex::new(Vec::new()));
        let tail_pinner = TestMemoryPinner::new(true, Arc::clone(&tail_events));
        let tail_dev = create_xbox_dev(
            Arc::clone(&tail_host),
            Some(tail_query),
            Some(tail_pinner as Arc<dyn GuestMemoryPinner>),
        );
        let rd_small = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
        let tail_res = unsafe { call_slot133(tail_dev, tail_non_phys as u64, &rd_small) };
        assert!(tail_host.import_calls.lock().unwrap().is_empty());
        assert_eq!(tail_host.create_calls.lock().unwrap().len(), 1);
        assert_eq!(live_pins(&tail_events), 0);

        let cross_phys_va = tail_phys_a + 4096;
        assert!(cross_phys_va.is_multiple_of(8192));
        assert!(cross_phys_va + 8192 > tail_phys_b);
        let cross_res = unsafe { call_slot133(tail_dev, cross_phys_va as u64, &rd_small) };
        assert!(tail_host.import_calls.lock().unwrap().is_empty());
        assert_eq!(tail_host.create_calls.lock().unwrap().len(), 2);
        assert_eq!(live_pins(&tail_events), 0);

        assert_eq!(unsafe { release_com(cross_res) }, 0);
        assert_eq!(unsafe { release_com(tail_res) }, 0);
        assert_eq!(unsafe { release_com(tail_dev) }, 0);
    }

    #[test]
    fn create_command_queue_x_evicts_live_static_physical_placed_import_and_committed_skips_physical()
     {
        use nyxia_d3d12::com::{E_FAIL, IID_ID3D12COMMAND_QUEUE};
        use nyxia_d3d12::exports::{
            GuestAllocationOutcome, GuestResourceAllocator, XboxPageMappingOp,
            XboxVirtualMemoryMapper,
        };
        use nyxia_d3d12::queue::{
            D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
            XBOX_PAGE_MAPPING_OP_UNMAP, XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
        };
        use nyxia_d3d12::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE,
            D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
        };

        struct PinCheckingMapper {
            pin_events: Arc<Mutex<Vec<String>>>,
            saw_zero_live_pins: Arc<AtomicBool>,
        }
        impl XboxVirtualMemoryMapper for PinCheckingMapper {
            fn apply_page_mappings(&self, _ops: &[XboxPageMappingOp]) -> bool {
                let ev = self.pin_events.lock().unwrap();
                let acq = ev.iter().filter(|e| e.starts_with("pin:")).count() as isize;
                let drp = ev.iter().filter(|e| e.starts_with("pin_drop:")).count() as isize;
                let zero = acq - drp == 0;
                self.saw_zero_live_pins.store(zero, Ordering::Release);
                zero
            }
        }

        struct FixedSequenceAllocator {
            addrs: Mutex<std::collections::VecDeque<usize>>,
        }
        impl GuestResourceAllocator for FixedSequenceAllocator {
            fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
                match self.addrs.lock().unwrap().pop_front() {
                    Some(addr) => GuestAllocationOutcome::Allocated(addr),
                    None => GuestAllocationOutcome::Failed,
                }
            }
            fn free(&self, _address: usize, _attributes: u64) {}
        }

        const ALIGN_64K: usize = 65_536;
        let backing = vec![0x42u8; 4 * ALIGN_64K];
        let phys_base = (backing.as_ptr() as usize + (ALIGN_64K - 1)) & !(ALIGN_64K - 1);
        let addr0 = phys_base;
        let addr1 = phys_base + ALIGN_64K;
        let pool_va = phys_base + 2 * ALIGN_64K;

        let addr0_mapped = Arc::new(AtomicBool::new(true));
        let addr0_mapped_r = Arc::clone(&addr0_mapped);
        let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            if (addr0..addr0 + ALIGN_64K).contains(&addr) && !addr0_mapped_r.load(Ordering::Acquire)
            {
                Some(GuestVirtualAllocation {
                    allocation_base: phys_base,
                    allocation_size: 2 * ALIGN_64K,
                    region_base: addr0,
                    region_size: ALIGN_64K,
                    committed: false,
                    protection: 0,
                    is_physical: true,
                })
            } else if (phys_base..phys_base + 2 * ALIGN_64K).contains(&addr) {
                Some(GuestVirtualAllocation {
                    allocation_base: phys_base,
                    allocation_size: 2 * ALIGN_64K,
                    region_base: phys_base,
                    region_size: 2 * ALIGN_64K,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: true,
                })
            } else if (pool_va..pool_va + ALIGN_64K).contains(&addr) {
                Some(GuestVirtualAllocation {
                    allocation_base: pool_va,
                    allocation_size: ALIGN_64K,
                    region_base: pool_va,
                    region_size: ALIGN_64K,
                    committed: true,
                    protection: PAGE_READWRITE,
                    is_physical: true,
                })
            } else {
                None
            }
        });

        // Dynamic alias mode for `addr0`:
        // 0 => NotAliased (initial static MEM_PHYSICAL)
        // 1 => NonContiguousOrUnmapped (falls back to transient-pinned buffer-upload-sync)
        // 2 => ContiguousBacking { backing_va: pool_va } (zero-copy backing-pool alias)
        let alias_mode = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let alias_mode_r = Arc::clone(&alias_mode);
        let alias_resolver: nyxia_d3d12::BackingAliasResolver =
            Arc::new(move |va: u64, size: u64| {
                let end = va.saturating_add(size.max(1));
                let a0 = addr0 as u64;
                let a0_end = (addr0 + ALIGN_64K) as u64;
                if va >= a0_end || end <= a0 {
                    return nyxia_d3d12::BackingAlias::NotAliased;
                }
                match alias_mode_r.load(Ordering::Acquire) {
                    1 => nyxia_d3d12::BackingAlias::NonContiguousOrUnmapped,
                    2 if va >= a0 && end <= a0_end => {
                        nyxia_d3d12::BackingAlias::ContiguousBacking {
                            backing_va: (pool_va as u64) + (va - a0),
                        }
                    }
                    2 => nyxia_d3d12::BackingAlias::NonContiguousOrUnmapped,
                    _ => nyxia_d3d12::BackingAlias::NotAliased,
                }
            });

        let host = Arc::new(UmaRecordingHost::new(Some(PAGE_ALIGN as u64)));
        let pin_events = Arc::new(Mutex::new(Vec::new()));
        let pinner = TestMemoryPinner::new(true, Arc::clone(&pin_events));
        let alloc = Arc::new(FixedSequenceAllocator {
            addrs: Mutex::new(std::collections::VecDeque::from([addr1])),
        });
        let ctx = D3D12RuntimeContext::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::new(FrameSink::new()),
            None,
        )
        .with_virtual_allocation_query(query)
        .with_guest_memory_pinner(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>)
        .with_guest_resource_allocator(alloc)
        .with_backing_alias_resolver(alias_resolver);
        let _guard = ctx.enter();

        let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &riid,
                    &mut dev_ptr,
                )
            },
            S_OK
        );
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

        let live_pins = |events: &Arc<Mutex<Vec<String>>>| -> isize {
            let ev = events.lock().unwrap();
            let acq = ev.iter().filter(|e| e.starts_with("pin:")).count() as isize;
            let drp = ev.iter().filter(|e| e.starts_with("pin_drop:")).count() as isize;
            acq - drp
        };

        // 1. Committed UPLOAD buffer backed by `MEM_PHYSICAL` skips `import_host_buffer` even
        //    before any `UpdatePageMappingsX` (committed allocations register no kernel pin).
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let rd = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
        let mut committed_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_ptr,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &rd,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut committed_ptr,
                )
            },
            S_OK
        );
        assert!(host.import_calls.lock().unwrap().is_empty());
        assert_eq!(host.create_calls.lock().unwrap().len(), 1);
        assert_eq!(live_pins(&pin_events), 0);

        // 2. Create static-physical `CreatePlacedResourceX` buffer at `addr0` -> zero-copy
        //    `buffer-imported` holding 1 live kernel pin, and KEEP the `ID3D12Resource` LIVE!
        let rd_uav = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let placed_live_ptr = unsafe { call_slot133(dev_ptr, addr0 as u64, &rd_uav) };
        let placed_live = unsafe { &*(placed_live_ptr as *const ID3D12Resource) };
        let ResourceHandle::Buffer(placed_buf_id) = placed_live.state.inner.handle else {
            panic!("expected buffer");
        };
        assert_eq!(host.import_calls.lock().unwrap().len(), 1);
        assert_eq!(host.import_calls.lock().unwrap()[0].1, addr0);
        assert_eq!(live_pins(&pin_events), 1);
        assert_eq!(
            dev.state.buffer_addrs.resolve(addr0 as u64).map(|x| x.0),
            Some(placed_buf_id)
        );
        // Before eviction, `Map()` succeeds and returns `addr0`.
        let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*placed_live.vtbl).map)(placed_live_ptr, 0, std::ptr::null(), &mut mapped_ptr)
            },
            S_OK
        );
        assert_eq!(mapped_ptr as usize, addr0);

        // 3. Create queue via Xbox slot 48 (`CreateCommandQueueX`) and run `UpdatePageMappingsX`
        //    over `addr0` WHILE `placed_live_ptr` IS STILL LIVE!
        let slot48 = slot_fn!(dev_ptr, 48, crate::SlotFn);
        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                slot48(
                    dev_ptr,
                    std::ptr::from_ref(&q_desc) as usize,
                    std::ptr::from_ref(&IID_ID3D12COMMAND_QUEUE) as usize,
                    std::ptr::from_mut(&mut queue_ptr) as usize,
                )
            },
            S_OK
        );
        let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
        let saw_zero_live_pins = Arc::new(AtomicBool::new(false));
        queue.set_xbox_vm_mapper(Some(Arc::new(PinCheckingMapper {
            pin_events: Arc::clone(&pin_events),
            saw_zero_live_pins: Arc::clone(&saw_zero_live_pins),
        })));
        let slot31 = unsafe {
            (*queue.vtbl).xbox_discovery.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX]
                .update_page_mappings_x
        };
        let unmap_range = [D3D12XboxPageMappingRange {
            op: XBOX_PAGE_MAPPING_OP_UNMAP,
            phys_page_index: 0,
            num_pages: 1,
        }];
        let unmap_region = [D3D12XboxPageMappingRegion {
            va: addr0 as u64,
            num_ranges: 1,
            _pad: 0,
            p_ranges: unmap_range.as_ptr(),
        }];
        host.clear_events();
        assert_eq!(
            unsafe { slot31(queue_ptr, 1, unmap_region.as_ptr(), 0, 0, 0) },
            S_OK
        );
        assert!(
            saw_zero_live_pins.load(Ordering::Acquire),
            "placed physical import pin MUST be dropped BEFORE mapper.apply_page_mappings runs"
        );
        assert_eq!(live_pins(&pin_events), 0);
        assert_eq!(dev.state.buffer_addrs.resolve(addr0 as u64), None);
        // Timeline-deferred slab eviction eliminates mid-frame `host.wait_idle()`.
        assert_eq!(
            host.events(),
            vec![format!("destroy:{}", placed_buf_id.index())]
        );
        // With nothing mapped at its address any more, the resource fails closed on `Map()`.
        addr0_mapped.store(false, Ordering::Release);
        let mut evicted_map_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*placed_live.vtbl).map)(
                    placed_live_ptr,
                    0,
                    std::ptr::null(),
                    &mut evicted_map_ptr,
                )
            },
            E_FAIL
        );

        // 4. Subsequent `Release()` of the already-evicted `ID3D12Resource` completes cleanly
        //    with ZERO double-destroy and ZERO second `wait_idle()`.
        host.clear_events();
        assert_eq!(unsafe { release_com(placed_live_ptr) }, 0);
        assert!(
            host.events().is_empty(),
            "releasing an already-evicted placed import must not call wait_idle or destroy_buffer again"
        );

        // 5. Non-contiguous sparse `addr0` (`NonContiguousOrUnmapped`) skips `import_host_buffer`
        //    and falls back to transient-pinned `buffer-upload-sync` (0 permanent pins), while a
        //    contiguous alias (`ContiguousBacking { backing_va: pool_va }`) imports/pins `pool_va`
        //    zero-copy (never pinning `addr0`) and an untouched `NotAliased` page `addr1` STILL
        //    receives zero-copy evictable `import_host_buffer`!
        addr0_mapped.store(true, Ordering::Release);
        alias_mode.store(1, Ordering::Release);
        let placed_sparse_ptr = unsafe { call_slot133(dev_ptr, addr0 as u64, &rd_uav) };
        assert_eq!(host.import_calls.lock().unwrap().len(), 1);
        assert_eq!(host.create_calls.lock().unwrap().len(), 2);
        assert_eq!(live_pins(&pin_events), 0);

        alias_mode.store(2, Ordering::Release);
        let placed_aliased_ptr = unsafe { call_slot133(dev_ptr, addr0 as u64, &rd_uav) };
        let placed_aliased = unsafe { &*(placed_aliased_ptr as *const ID3D12Resource) };
        assert_eq!(placed_aliased.state.inner.gpu_address, addr0 as u64);
        {
            let imports = host.import_calls.lock().unwrap();
            assert_eq!(imports.len(), 2);
            assert_eq!(imports[1].1, pool_va);
            assert_eq!(imports[1].0.size, ALIGN_64K as u64);
        }
        assert_eq!(host.create_calls.lock().unwrap().len(), 2);
        assert_eq!(live_pins(&pin_events), 1);

        let placed_neighbor_ptr = unsafe { call_slot133(dev_ptr, addr1 as u64, &rd_uav) };
        {
            let imports = host.import_calls.lock().unwrap();
            assert_eq!(imports.len(), 3);
            assert_eq!(imports[2].1, addr1);
            assert_eq!(imports[2].0.size, 4096);
        }
        assert_eq!(host.create_calls.lock().unwrap().len(), 2);
        assert_eq!(live_pins(&pin_events), 2);

        assert_eq!(unsafe { release_com(placed_neighbor_ptr) }, 0);
        assert_eq!(live_pins(&pin_events), 1); // backing pool slab owned by UmaAutoImporter
        assert_eq!(unsafe { release_com(placed_aliased_ptr) }, 0);
        assert_eq!(unsafe { release_com(placed_sparse_ptr) }, 0);
        assert_eq!(unsafe { release_com(committed_ptr) }, 0);
        assert_eq!(unsafe { release_com(queue_ptr) }, 0);
        assert_eq!(unsafe { release_com(dev_ptr) }, 0);
        assert_eq!(live_pins(&pin_events), 0);
    }
}

#[test]
fn small_resource_4k_micro_tile_boundaries_rejections_and_slot_parity() {
    type Slot25Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    );

    const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
    const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
    const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
    const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
    const D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE: u32 = 2;
    const D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE: u32 = 3;
    const D3D12_TEXTURE_LAYOUT_XBOX_LINEAR: u32 = 0x100;
    const D3D12_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D: u32 = 0x102;
    const D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S: u32 = 0x105;
    const D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S: u32 = 0x109;
    const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
    const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;

    const DXGI_FORMAT_R32G32B32A32_TYPELESS: u32 = 1;
    const DXGI_FORMAT_R32G32B32_TYPELESS: u32 = 5;
    const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
    const DXGI_FORMAT_R32G32B32_UINT: u32 = 7;
    const DXGI_FORMAT_R32G32B32_SINT: u32 = 8;
    const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
    const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
    const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
    const DXGI_FORMAT_R16_FLOAT: u32 = 54;
    const DXGI_FORMAT_R16_UNORM: u32 = 56;
    const DXGI_FORMAT_R8_TYPELESS: u32 = 60;
    const DXGI_FORMAT_R8_UNORM: u32 = 61;
    const DXGI_FORMAT_BC1_UNORM: u32 = 71;
    const DXGI_FORMAT_BC3_UNORM: u32 = 77;
    const DXGI_FORMAT_BC4_UNORM: u32 = 80;
    const DXGI_FORMAT_BC5_UNORM: u32 = 83;
    const DXGI_FORMAT_BC7_UNORM: u32 = 98;

    let make_tex = |dim: u32,
                    fmt: u32,
                    w: u64,
                    h: u32,
                    depth_or_array: u16,
                    mip_levels: u16,
                    sample_count: u32,
                    layout: u32,
                    flags: u32,
                    alignment: u64| {
        let mut rd = D3D12_RESOURCE_DESC::texture_2d(fmt, w, h, flags);
        rd.dimension = dim;
        rd.depth_or_array_size = depth_or_array;
        rd.mip_levels = mip_levels;
        rd.sample_desc.count = sample_count;
        rd.layout = layout;
        rd.alignment = alignment;
        rd
    };

    let query_slot25 = |dev_ptr: *mut c_void, descs: &[D3D12_RESOURCE_DESC]| {
        let f25 = slot_fn!(dev_ptr, 25, Slot25Fn);
        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret = unsafe {
            f25(
                dev_ptr,
                std::ptr::from_mut(&mut out).cast(),
                0,
                descs.len() as u32,
                descs.as_ptr(),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));
        out
    };
    let query_slot108 =
        |dev_ptr: *mut c_void,
         descs: &[D3D12_RESOURCE_DESC],
         info1: Option<&mut [D3D12_RESOURCE_ALLOCATION_INFO1]>| {
            let f108 = slot_fn!(dev_ptr, 108, XboxDeviceSretAllocInfo1Fn);
            let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let info1_ptr = match info1 {
                Some(slice) => slice.as_mut_ptr(),
                None => std::ptr::null_mut(),
            };
            let ret = unsafe {
                f108(
                    dev_ptr,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    descs.len() as u32,
                    descs.as_ptr(),
                    info1_ptr,
                )
            };
            assert_eq!(ret, std::ptr::from_mut(&mut out));
            out
        };

    with_xbox_device(|xbox_dev| {
        with_windows_device(|win_dev| {
            let assert_xbox_case =
                |label: &str, rd: D3D12_RESOURCE_DESC, expected_size: u64, expected_align: u64| {
                    let descs = [rd];
                    let x25 = query_slot25(xbox_dev, &descs);
                    let mut info1 = [D3D12_RESOURCE_ALLOCATION_INFO1::default()];
                    let x108 = query_slot108(xbox_dev, &descs, Some(&mut info1));
                    let expected = D3D12_RESOURCE_ALLOCATION_INFO {
                        size_in_bytes: expected_size,
                        alignment: expected_align,
                    };
                    assert_eq!(x25, expected, "{label} (xbox slot 25)");
                    assert_eq!(x108, expected, "{label} (xbox slot 108)");
                    assert_eq!(
                        info1[0],
                        D3D12_RESOURCE_ALLOCATION_INFO1 {
                            offset: 0,
                            alignment: expected_align,
                            size_in_bytes: expected_size,
                        },
                        "{label} (info1)"
                    );
                };

            let assert_case =
                |label: &str, rd: D3D12_RESOURCE_DESC, expected_size: u64, expected_align: u64| {
                    assert_xbox_case(label, rd, expected_size, expected_align);
                    let w25 = query_slot25(win_dev, &[rd]);
                    let expected = D3D12_RESOURCE_ALLOCATION_INFO {
                        size_in_bytes: expected_size,
                        alignment: expected_align,
                    };
                    assert_eq!(w25, expected, "{label} (windows slot 25)");
                };

            // 1. Texture2D tile boundaries across 1/2/4/8/16 B/elem uncompressed and BC formats.
            let tex2d_cases: &[(&str, u32, u64, u32, u64, u64)] = &[
                // 8 B/px (tile 32x16) — includes exact concrete bug 128x4 -> 0x4000.
                (
                    "2d rgba16 128x4",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    128,
                    4,
                    0x4000,
                    0x1000,
                ),
                (
                    "2d rgba16 32x16",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    32,
                    16,
                    0x1000,
                    0x1000,
                ),
                (
                    "2d rgba16 33x16",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    33,
                    16,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d rgba16 32x17",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    32,
                    17,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d rgba16 33x17",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    33,
                    17,
                    0x4000,
                    0x1000,
                ),
                (
                    "2d rgba16 256x32 (16 tiles)",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    256,
                    32,
                    0x10000,
                    0x1000,
                ),
                (
                    "2d rgba16 257x32 (18 tiles)",
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    257,
                    32,
                    0x20000,
                    0x10000,
                ),
                // 1 B/px (tile 64x64)
                ("2d r8 64x64", DXGI_FORMAT_R8_UNORM, 64, 64, 0x1000, 0x1000),
                (
                    "2d r8_typeless 65x64",
                    DXGI_FORMAT_R8_TYPELESS,
                    65,
                    64,
                    0x2000,
                    0x1000,
                ),
                ("2d r8 64x65", DXGI_FORMAT_R8_UNORM, 64, 65, 0x2000, 0x1000),
                (
                    "2d r8 256x256 (16 tiles)",
                    DXGI_FORMAT_R8_UNORM,
                    256,
                    256,
                    0x10000,
                    0x1000,
                ),
                (
                    "2d r8 260x256 (20 tiles)",
                    DXGI_FORMAT_R8_UNORM,
                    260,
                    256,
                    0x20000,
                    0x10000,
                ),
                // 2 B/px (tile 64x32)
                (
                    "2d r16 64x32",
                    DXGI_FORMAT_R16_UNORM,
                    64,
                    32,
                    0x1000,
                    0x1000,
                ),
                (
                    "2d r8g8 64x33",
                    DXGI_FORMAT_R8G8_UNORM,
                    64,
                    33,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d r16 128x4",
                    DXGI_FORMAT_R16_UNORM,
                    128,
                    4,
                    0x2000,
                    0x1000,
                ),
                // 4 B/px (tile 32x32)
                (
                    "2d rgba8 32x32",
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    32,
                    32,
                    0x1000,
                    0x1000,
                ),
                (
                    "2d rgba8_typeless 33x32",
                    DXGI_FORMAT_R8G8B8A8_TYPELESS,
                    33,
                    32,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d rgba8 64x64",
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    64,
                    64,
                    0x4000,
                    0x1000,
                ),
                (
                    "2d rgba8 128x128 (16 tiles)",
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    128,
                    128,
                    0x10000,
                    0x1000,
                ),
                (
                    "2d rgba8 129x128 (20 tiles)",
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    129,
                    128,
                    0x20000,
                    0x10000,
                ),
                // 16 B/px (tile 16x16)
                (
                    "2d rgba32f 16x16",
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    16,
                    16,
                    0x1000,
                    0x1000,
                ),
                (
                    "2d rgba32_typeless 17x16",
                    DXGI_FORMAT_R32G32B32A32_TYPELESS,
                    17,
                    16,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d rgba32f 64x64 (16 tiles)",
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    64,
                    64,
                    0x10000,
                    0x1000,
                ),
                (
                    "2d rgba32f 65x64 (20 tiles)",
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    65,
                    64,
                    0x20000,
                    0x10000,
                ),
                // BC1/BC4 (8 B / 4x4 block -> tile 128x64 texels)
                (
                    "2d bc1 128x64",
                    DXGI_FORMAT_BC1_UNORM,
                    128,
                    64,
                    0x1000,
                    0x1000,
                ),
                (
                    "2d bc4 132x64",
                    DXGI_FORMAT_BC4_UNORM,
                    132,
                    64,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d bc1 256x16",
                    DXGI_FORMAT_BC1_UNORM,
                    256,
                    16,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d bc1 512x256 (16 tiles)",
                    DXGI_FORMAT_BC1_UNORM,
                    512,
                    256,
                    0x10000,
                    0x1000,
                ),
                (
                    "2d bc4 516x256 (20 tiles)",
                    DXGI_FORMAT_BC4_UNORM,
                    516,
                    256,
                    0x20000,
                    0x10000,
                ),
                // BC3/BC7 (16 B / 4x4 block -> tile 64x64 texels)
                (
                    "2d bc3 64x64",
                    DXGI_FORMAT_BC3_UNORM,
                    64,
                    64,
                    0x1000,
                    0x1000,
                ),
                (
                    "2d bc7 68x64",
                    DXGI_FORMAT_BC7_UNORM,
                    68,
                    64,
                    0x2000,
                    0x1000,
                ),
                (
                    "2d bc3 256x256 (16 tiles)",
                    DXGI_FORMAT_BC3_UNORM,
                    256,
                    256,
                    0x10000,
                    0x1000,
                ),
                (
                    "2d bc7 260x256 (20 tiles)",
                    DXGI_FORMAT_BC7_UNORM,
                    260,
                    256,
                    0x20000,
                    0x10000,
                ),
            ];
            for &(label, fmt, w, h, expected_size, expected_align) in tex2d_cases {
                let rd = make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    fmt,
                    w,
                    h,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                );
                assert_case(label, rd, expected_size, expected_align);
            }

            // 2. Texture1D boundaries across 1/2/4/8/16 B/elem.
            for (label, fmt, tile_w) in [
                ("1d r8", DXGI_FORMAT_R8_UNORM, 4096u64),
                ("1d r16", DXGI_FORMAT_R16_UNORM, 2048),
                ("1d rgba8", DXGI_FORMAT_R8G8B8A8_UNORM, 1024),
                ("1d rgba16", DXGI_FORMAT_R16G16B16A16_UNORM, 512),
                ("1d rgba32f", DXGI_FORMAT_R32G32B32A32_FLOAT, 256),
            ] {
                for (suffix, w, exp_size, exp_align) in [
                    ("1 tile", tile_w, 0x1000u64, 0x1000u64),
                    ("+1 -> 2 tiles", tile_w + 1, 0x2000, 0x1000),
                    ("16 tiles", tile_w * 16, 0x10000, 0x1000),
                    ("17 tiles -> 64 KiB", tile_w * 16 + 1, 0x20000, 0x10000),
                ] {
                    let rd = make_tex(
                        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                        fmt,
                        w,
                        1,
                        1,
                        1,
                        1,
                        D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        D3D12_RESOURCE_FLAG_NONE,
                        0x1000,
                    );
                    assert_case(&format!("{label} {suffix}"), rd, exp_size, exp_align);
                }
            }

            // 3. Texture3D GFX10 `BLOCK_4K_3D` boundaries across 1/2/4/8/16 B/elem (uncompressed + BC1/BC7).
            for (label, fmt, tw, th, td, step_xy) in [
                ("3d r8", DXGI_FORMAT_R8_UNORM, 16u64, 16u32, 16u16, 1u64),
                ("3d r16", DXGI_FORMAT_R16_UNORM, 8, 16, 16, 1),
                ("3d rgba8", DXGI_FORMAT_R8G8B8A8_UNORM, 8, 16, 8, 1),
                ("3d rgba16", DXGI_FORMAT_R16G16B16A16_UNORM, 8, 8, 8, 1),
                ("3d rgba32f", DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 8, 8, 1),
                ("3d bc1", DXGI_FORMAT_BC1_UNORM, 32, 32, 8, 4),
                ("3d bc7", DXGI_FORMAT_BC7_UNORM, 16, 32, 8, 4),
            ] {
                for (suffix, w, h, d, exp_size, exp_align) in [
                    ("1 tile", tw, th, td, 0x1000u64, 0x1000u64),
                    ("+x", tw + step_xy, th, td, 0x2000, 0x1000),
                    ("+y", tw, th + step_xy as u32, td, 0x2000, 0x1000),
                    ("+z", tw, th, td + 1, 0x2000, 0x1000),
                    ("+xy", tw + step_xy, th + step_xy as u32, td, 0x4000, 0x1000),
                    ("16 tiles", tw, th, td * 16, 0x10000, 0x1000),
                    ("17 tiles -> 64 KiB", tw, th, td * 17, 0x20000, 0x10000),
                ] {
                    let rd = make_tex(
                        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                        fmt,
                        w,
                        h,
                        d,
                        1,
                        1,
                        D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        D3D12_RESOURCE_FLAG_NONE,
                        0x1000,
                    );
                    assert_case(&format!("{label} {suffix}"), rd, exp_size, exp_align);
                }
            }

            // 4. Eligibility rejections must fall back to 0x10000 (or 0x40_0000 for 4 MiB MSAA).
            for (label, fmt) in [
                ("12B/px R32G32B32_TYPELESS", DXGI_FORMAT_R32G32B32_TYPELESS),
                ("12B/px R32G32B32_FLOAT", DXGI_FORMAT_R32G32B32_FLOAT),
                ("12B/px R32G32B32_UINT", DXGI_FORMAT_R32G32B32_UINT),
                ("12B/px R32G32B32_SINT", DXGI_FORMAT_R32G32B32_SINT),
            ] {
                let rd = make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    fmt,
                    16,
                    16,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                );
                assert_case(label, rd, 0x10000, 0x10000);
            }
            for (label, layout, flags, sample_count, req_align, exp_size, exp_align) in [
                (
                    "reject ALLOW_RENDER_TARGET",
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    1,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "reject ALLOW_DEPTH_STENCIL",
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    1,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "reject MSAA 4x w/ 0x1000",
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    4,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "MSAA 4x w/ 0x40_0000",
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    4,
                    0x40_0000,
                    0x40_0000,
                    0x40_0000,
                ),
                (
                    "reject ROW_MAJOR layout",
                    D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    D3D12_RESOURCE_FLAG_NONE,
                    1,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "reject XBOX_LINEAR layout",
                    D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
                    D3D12_RESOURCE_FLAG_NONE,
                    1,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "reject 64KB_UNDEFINED_SWIZZLE layout",
                    D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                    D3D12_RESOURCE_FLAG_NONE,
                    1,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "reject 64KB_STANDARD_SWIZZLE layout",
                    D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
                    D3D12_RESOURCE_FLAG_NONE,
                    1,
                    0x1000,
                    0x10000,
                    0x10000,
                ),
                (
                    "allow XBOX_SWIZZLE_2D (0x102)",
                    D3D12_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D,
                    D3D12_RESOURCE_FLAG_NONE,
                    1,
                    0x1000,
                    0x4000,
                    0x1000,
                ),
            ] {
                let rd = make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    128,
                    4,
                    1,
                    1,
                    sample_count,
                    layout,
                    flags,
                    req_align,
                );
                assert_case(label, rd, exp_size, exp_align);
            }

            // 5. Multi-mip and array-slice small textures (<= 64 KiB and crossing > 64 KiB).
            assert_case(
                "128x4 rgba16 mips=2 (4+2=6 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    128,
                    4,
                    1,
                    2,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x6000,
                0x1000,
            );
            assert_case(
                "128x4 rgba16 mips=0 (full chain 4+2+1 standalone + 1 tail = 8 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    128,
                    4,
                    1,
                    0,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x8000,
                0x1000,
            );
            assert_case(
                "128x4 rgba16 mips=8 (4+2+1 standalone + 1 tail = 8 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    128,
                    4,
                    1,
                    8,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x8000,
                0x1000,
            );
            assert_case(
                "128x128 bc1 mips=6 (2 standalone + 1 tail tile)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC1_UNORM,
                    128,
                    128,
                    1,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x3000,
                0x1000,
            );
            assert_case(
                "128x64 bc5 mips=5 (2+1 standalone + 1 tail = 4 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC5_UNORM,
                    128,
                    64,
                    1,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x4000,
                0x1000,
            );
            assert_case(
                "64x128 bc5 mips=5 (tall asymmetry: 2 standalone + 1 tail = 3 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC5_UNORM,
                    64,
                    128,
                    1,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x3000,
                0x1000,
            );
            assert_case(
                "128x64 bc7 mips=6 (2+1 standalone + 1 tail = 4 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC7_UNORM,
                    128,
                    64,
                    1,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x4000,
                0x1000,
            );
            assert_case(
                "256x128 bc7 mips=7 (8+2+1 standalone + 1 tail = 12 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC7_UNORM,
                    256,
                    128,
                    1,
                    7,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0xC000,
                0x1000,
            );
            assert_case(
                "512x64 bc1 mips=8 (4+2+1 standalone + 1 tail = 8 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC1_UNORM,
                    512,
                    64,
                    1,
                    8,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x8000,
                0x1000,
            );
            assert_case(
                "1x1 rgba8 mips=10 (thin max_mips_in_tail=8: 2 standalone + 1 tail)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    1,
                    1,
                    1,
                    10,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x3000,
                0x1000,
            );
            assert_case(
                "32x32 rgba8 mips=6 (1 exact tile + 1 tail tile)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    32,
                    32,
                    1,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x2000,
                0x1000,
            );
            assert_case(
                "16x16 rgba8 mips=5 (all in 1 tail tile)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    16,
                    16,
                    1,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x1000,
                0x1000,
            );
            assert_case(
                "16x16x16 3d r8 mips=5 (1 exact tile + 1 tail tile)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    16,
                    16,
                    16,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x2000,
                0x1000,
            );
            assert_case(
                "8x8x8 3d r8 mips=4 (all in 1 tail tile)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    8,
                    8,
                    8,
                    4,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x1000,
                0x1000,
            );
            assert_case(
                "8x8x8 3d r8 mips=6 (thick max_mips_in_tail=5: 1 standalone + 1 tail)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    8,
                    8,
                    8,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x2000,
                0x1000,
            );
            assert_case(
                "32x16x16 3d r8 mips=5 (height-halving: mip 1 enters tail -> 3 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    32,
                    16,
                    16,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x3000,
                0x1000,
            );
            assert_case(
                "16x32x16 3d r8 mips=5 (height-halving: mip 1 h>8 standalone -> 4 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    16,
                    32,
                    16,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x4000,
                0x1000,
            );
            assert_case(
                "16x8x32 3d r8 mips=5 (multi-depth-tile 3d tail -> 2 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    16,
                    8,
                    32,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x2000,
                0x1000,
            );
            assert_case(
                "16x8x32 3d r8 mips=6 (2 base depth groups * (1 standalone + 1 tail) = 4 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    16,
                    8,
                    32,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x4000,
                0x1000,
            );
            assert_case(
                "32x16x64 3d r8 mips=5 (4 base depth groups * (2 standalone + 1 tail) = 12 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    32,
                    16,
                    64,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0xC000,
                0x1000,
            );
            assert_case(
                "255x1 1d rgba32f mips=8 (standalone mip 0 + 1 tail tile)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    255,
                    1,
                    1,
                    8,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x2000,
                0x1000,
            );
            assert_case(
                "16x16 rgba8 array=16 mips=5 (16 tiles at cap)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    16,
                    16,
                    16,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x10000,
                0x1000,
            );
            // 17 SW_4KB_S tiles = 0x11000 -> 0x20000 at 64 KiB alignment on Xbox, while Windows
            // stays on host packed estimate (0x10000, 0x10000).
            let array17_rd = make_tex(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                16,
                16,
                17,
                5,
                1,
                D3D12_TEXTURE_LAYOUT_UNKNOWN,
                D3D12_RESOURCE_FLAG_NONE,
                0x1000,
            );
            assert_xbox_case(
                "16x16 rgba8 array=17 mips=5 (17 tiles = 0x11000 -> 0x20000 on xbox)",
                array17_rd,
                0x20000,
                0x10000,
            );
            assert_eq!(
                query_slot25(win_dev, &[array17_rd]),
                D3D12_RESOURCE_ALLOCATION_INFO {
                    size_in_bytes: 0x10000,
                    alignment: 0x10000,
                }
            );
            // Xbox > 16-tile and explicit GFX10 swizzle sizing (slot 25 and slot 108 parity).
            assert_xbox_case(
                "256x32x8 3d r16f mips=1 SW_4KB_S align=0 (64 tiles = 0x40000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R16_FLOAT,
                    256,
                    32,
                    8,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
                    D3D12_RESOURCE_FLAG_NONE,
                    0,
                ),
                0x40000,
                0x10000,
            );
            assert_xbox_case(
                "64x1024 2d bc1 mips=5 align=0x1000 (31 tiles = 0x1F000 -> 0x20000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC1_UNORM,
                    64,
                    1024,
                    1,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x20000,
                0x10000,
            );
            assert_xbox_case(
                "1024x32 2d bc7 mips=4 align=0x1000 (30 tiles = 0x1E000 -> 0x20000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC7_UNORM,
                    1024,
                    32,
                    1,
                    4,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x20000,
                0x10000,
            );
            assert_xbox_case(
                "128x128x6 2d array bc7 mips=6 align=0 (36 tiles = 0x24000 -> 0x30000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC7_UNORM,
                    128,
                    128,
                    6,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0,
                ),
                0x30000,
                0x10000,
            );
            assert_xbox_case(
                "256x256x6 2d array bc7 mips=7 align=0 (132 tiles = 0x84000 -> 0x90000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC7_UNORM,
                    256,
                    256,
                    6,
                    7,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0,
                ),
                0x90000,
                0x10000,
            );
            assert_xbox_case(
                "2048x1024 2d bc5 mips=9 SW_64KB_S (44 * 64 KiB = 0x2C0000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC5_UNORM,
                    2048,
                    1024,
                    1,
                    9,
                    1,
                    D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
                    D3D12_RESOURCE_FLAG_NONE,
                    0,
                ),
                0x2C0000,
                0x10000,
            );
            assert_xbox_case(
                "32x16x64 3d r8 mips=5 SW_64KB_S (2 * 64 KiB = 0x20000)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    DXGI_FORMAT_R8_UNORM,
                    32,
                    16,
                    64,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
                    D3D12_RESOURCE_FLAG_NONE,
                    0,
                ),
                0x20000,
                0x10000,
            );
            assert_case(
                "128x128 rgba8 mips=2 (16+4=20 tiles -> 64 KiB)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    128,
                    128,
                    1,
                    2,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x20000,
                0x10000,
            );
            assert_case(
                "32x32 rgba8 array=4 (4 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    32,
                    32,
                    4,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x4000,
                0x1000,
            );
            assert_case(
                "32x32 rgba8 array=16 (16 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    32,
                    32,
                    16,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x10000,
                0x1000,
            );
            assert_case(
                "32x32 rgba8 array=17 (17 tiles -> 64 KiB)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    32,
                    32,
                    17,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x20000,
                0x10000,
            );
            assert_case(
                "64x64 rgba8 array=4 (16 tiles)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    64,
                    64,
                    4,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x10000,
                0x1000,
            );
            assert_case(
                "64x64 rgba8 array=5 (20 tiles -> 64 KiB)",
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    64,
                    64,
                    5,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ),
                0x20000,
                0x10000,
            );

            // 6. Multi-descriptor offset alignment packing parity between slot 25 and slot 108.
            let batch = [
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R16G16B16A16_UNORM,
                    128,
                    4,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ), // 0x00000..0x04000 (align 0x1000)
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8_UNORM,
                    64,
                    64,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ), // 0x04000..0x05000 (align 0x1000)
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    32,
                    32,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    0x1000,
                ), // 0x10000..0x20000 (rejected RT -> align 0x10000)
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_R32G32B32_FLOAT,
                    16,
                    16,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ), // 0x20000..0x30000 (rejected 12 B/px -> align 0x10000)
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC1_UNORM,
                    256,
                    16,
                    1,
                    1,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ), // 0x30000..0x32000 (align 0x1000)
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC1_UNORM,
                    128,
                    128,
                    1,
                    6,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ), // 0x32000..0x35000 (packed tail, align 0x1000)
                make_tex(
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    DXGI_FORMAT_BC5_UNORM,
                    128,
                    64,
                    1,
                    5,
                    1,
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    D3D12_RESOURCE_FLAG_NONE,
                    0x1000,
                ), // 0x35000..0x39000 (2+1 standalone + 1 tail, align 0x1000)
            ];
            let mut info1 = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 7];
            let x25 = query_slot25(xbox_dev, &batch);
            let x108 = query_slot108(xbox_dev, &batch, Some(&mut info1));
            let w25 = query_slot25(win_dev, &batch);
            let expected_total = D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 0x39000,
                alignment: 0x10000,
            };
            assert_eq!(x25, expected_total);
            assert_eq!(x108, expected_total);
            assert_eq!(w25, expected_total);
            assert_eq!(
                info1,
                [
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x00000,
                        alignment: 0x1000,
                        size_in_bytes: 0x4000,
                    },
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x04000,
                        alignment: 0x1000,
                        size_in_bytes: 0x1000,
                    },
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x10000,
                        alignment: 0x10000,
                        size_in_bytes: 0x10000,
                    },
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x20000,
                        alignment: 0x10000,
                        size_in_bytes: 0x10000,
                    },
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x30000,
                        alignment: 0x1000,
                        size_in_bytes: 0x2000,
                    },
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x32000,
                        alignment: 0x1000,
                        size_in_bytes: 0x3000,
                    },
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: 0x35000,
                        alignment: 0x1000,
                        size_in_bytes: 0x4000,
                    },
                ]
            );
        });
    });
}
