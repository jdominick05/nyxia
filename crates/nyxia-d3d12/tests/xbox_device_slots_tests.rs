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
    IID_ID3D12DEVICE11, IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, XboxVirtualMemoryMapping};
use nyxia_d3d12::heap::{CpuDescriptorSlot, ID3D12DescriptorHeap};
use nyxia_d3d12::pipeline::{ID3D12PipelineState, PipelineKind};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::{
    format_create_pipeline_state_slot_trace, format_xbox_create_sampler_x_trace,
    format_xbox_create_shader_resource_view_x_trace,
    format_xbox_create_unordered_access_view_x_trace, format_xbox_map_virtual_memory_x_trace,
    guid_to_bytes,
};
use nyxia_d3d12::types::{
    D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_NONE, D3D12_RT_FORMAT_ARRAY, D3D12_SAMPLER_DESC_X,
    D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
    D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_FORMAT_UNKNOWN, d3d12_sampler_x_to_gantry,
};
use nyxia_d3d12::xbox_device::XboxDeviceExtensionFn;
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
            address: 0x1000_0010,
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
                address: 0x2000_0020,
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
                address: 0x3000_0010,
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
                address: 0x4000_0000,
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
            address: 0x5000_000C,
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
                address: 0x6000_0030,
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
                address: 0x7000_0010,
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
                address: 0x8000_0000,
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
