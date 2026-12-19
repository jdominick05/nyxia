//! Clean-room synthetic tests for Xbox-origin `ID3D12Device` slot 61 (`CreateSamplerX`)
//! and slot 74 (`MapVirtualMemoryX`), plus Windows-origin preservation of `CreateMetaCommand`
//! and `ShaderCacheControl`.
//!
//! All descriptors, addresses, handles, and host values are synthetic.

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

type Slot70Fn = unsafe extern "win64" fn(
    *mut c_void,
    *const c_void,
    u64,
    *const c_void,
    u32,
    *const c_void,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;

type Slot71Fn = unsafe extern "win64" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    D3D12_CPU_DESCRIPTOR_HANDLE,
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

        // 5. Non-buffer dimension succeeds safely without faulting or writing.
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
        assert_eq!(read_heap_slot(src_heap, 4), CpuDescriptorSlot::Empty);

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
        assert_eq!(read_heap_slot(src_heap, 4), CpuDescriptorSlot::Empty);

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
    type Slot16Fn = unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const c_void,
        usize,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT;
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
    type Slot25Fn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO;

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
