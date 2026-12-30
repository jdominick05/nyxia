use super::*;

use std::ffi::c_void;
use std::sync::Mutex;

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::resource::ResourceState;

use crate::exports::GuestVirtualAllocation;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_HEAP_DESC, D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
    DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_X16_TYPELESS_G8_UINT,
};

#[test]
fn formatters_cover_known_and_unknown_values() {
    assert_eq!(
        format_iid(Some(&IID_ID3D12DEVICE11)),
        "ID3D12Device11 {5405c344-d457-444e-b4dd-2366e45aee39}"
    );
    assert_eq!(format_iid(None), "null");
    assert_eq!(format_iid_bytes(None), "null");
    assert_eq!(
        format_iid_bytes(Some(guid_to_bytes(&IID_ID3D12DEVICE11))),
        "44c3055457d44e44b4dd2366e45aee39"
    );
    let bogus = GUID::new(
        0x0123_4567,
        0x89ab,
        0xcdef,
        [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
    );
    assert_eq!(format_guid(&bogus), "01234567-89ab-cdef-0123-456789abcdef");
    assert_eq!(
        format_iid(Some(&bogus)),
        "unknown {01234567-89ab-cdef-0123-456789abcdef}"
    );
    assert_eq!(iid_name(&bogus), None);

    let bytes = [
        0x44u8, 0xc3, 0x05, 0x54, 0x57, 0xd4, 0x4e, 0x44, 0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee,
        0x39,
    ];
    assert_eq!(guid_from_bytes(bytes), IID_ID3D12DEVICE11);
    assert_eq!(guid_to_bytes(&guid_from_bytes(bytes)), bytes);
}

#[test]
fn format_hr_names_known_codes() {
    assert_eq!(format_hr(S_OK), "0x00000000 (S_OK)");
    assert_eq!(format_hr(S_FALSE), "0x00000001 (S_FALSE)");
    assert_eq!(format_hr(E_NOINTERFACE), "0x80004002 (E_NOINTERFACE)");
    assert_eq!(format_hr(E_NOTIMPL), "0x80004001 (E_NOTIMPL)");
    assert_eq!(format_hr(E_INVALIDARG), "0x80070057 (E_INVALIDARG)");
    assert_eq!(format_hr(E_POINTER), "0x80004003 (E_POINTER)");
    assert_eq!(format_hr(E_FAIL), "0x80004005 (E_FAIL)");
    assert_eq!(format_hr(E_OUTOFMEMORY), "0x8007000e (E_OUTOFMEMORY)");
    assert_eq!(format_hr(0x8000_4004_u32 as i32), "0x80004004");
}

#[test]
fn open_existing_heap_trace_formats_geometry_desc_and_missing_paths() {
    use crate::types::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
        D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };

    let this = 0x1000usize as *mut c_void;
    let p_address = 0x2000_0000usize as *const c_void;
    let allocation = GuestVirtualAllocation {
        allocation_base: 0x2000_0000,
        allocation_size: 0x1_0000,
        region_base: 0x2000_0000,
        region_size: 0x2000,
        committed: true,
        protection: 0x04,
        is_physical: false,
    };
    let desc = D3D12_HEAP_DESC {
        size_in_bytes: 0x1_0000,
        properties: D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
        flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    };

    let line = format_open_existing_heap_trace(
        this,
        p_address,
        Some(IID_ID3D12HEAP),
        Some(allocation),
        Some(desc),
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] OpenExistingHeapFromAddress(this=0x1000, pAddress=0x20000000, riid=ID3D12Heap {6b3b2502-6e51-45b3-90ee-9884265e8df3} bytes=02253b6b516eb34590ee9884265e8df3, allocationBase=0x20000000, allocationSize=0x10000, regionBase=0x20000000, regionSize=0x2000, committed=true, heap={size=0x10000, align=0x10000, type=4, cpuPage=3, pool=1, flags=0x21}) -> hr=0x00000000 (S_OK)"
    );

    let none_line = format_open_existing_heap_trace(
        std::ptr::null_mut(),
        std::ptr::null(),
        None,
        None,
        None,
        E_INVALIDARG,
    );
    assert_eq!(
        none_line,
        "[nyxia-d3d12] OpenExistingHeapFromAddress(this=0x0, pAddress=0x0, riid=null, allocation=none, heap=none) -> hr=0x80070057 (E_INVALIDARG)"
    );
}

#[test]
fn xbox_create_command_queue_trace_formats_parsed_desc_and_missing_paths() {
    use crate::types::D3D12_COMMAND_QUEUE_DESC;

    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_COMMAND_QUEUE_DESC {
        ty: 3,
        priority: 7,
        flags: 0x1,
        node_mask: 0x5,
    };
    let line = format_xbox_create_command_queue_trace(
        this,
        Some(desc),
        Some(IID_ID3D12COMMAND_QUEUE),
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateCommandQueueX(this=0x1000, desc={type=3, priority=7, flags=0x1, node_mask=0x5}, riid=ID3D12CommandQueue {0ec870a6-5d7e-4c22-8cfc-5baae07616ed} bytes=a670c80e7e5d224c8cfc5baae07616ed) -> hr=0x00000000 (S_OK)"
    );

    let none_line =
        format_xbox_create_command_queue_trace(std::ptr::null_mut(), None, None, E_INVALIDARG);
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateCommandQueueX(this=0x0, desc=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
    );
}

#[test]
fn create_shader_cache_session_trace_formats_desc_riid_and_missing_paths() {
    use crate::types::{
        D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED, D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR,
        D3D12_SHADER_CACHE_MODE_MEMORY, D3D12_SHADER_CACHE_SESSION_DESC,
    };

    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_SHADER_CACHE_SESSION_DESC {
        identifier: GUID::new(
            0x0123_4567,
            0x89ab,
            0xcdef,
            [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
        ),
        mode: D3D12_SHADER_CACHE_MODE_MEMORY,
        flags: D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR,
        maximum_in_memory_cache_size_bytes: 0x10000,
        maximum_in_memory_cache_entries: 0x80,
        maximum_value_file_size_bytes: 0x100000,
        version: 0x2,
    };
    let line = format_create_shader_cache_session_trace(
        this,
        Some(desc),
        Some(IID_ID3D12SHADER_CACHE_SESSION),
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateShaderCacheSession(this=0x1000, desc={identifier=01234567-89ab-cdef-0123-456789abcdef, mode=0, flags=0x3, maxMemoryBytes=0x10000, maxEntries=0x80, maxValueFileSize=0x100000, version=0x2}, riid=ID3D12ShaderCacheSession {28e2495d-0f64-4ae4-a6ec-129255dc49a8} bytes=5d49e228640fe44aa6ec129255dc49a8) -> hr=0x00000000 (S_OK)"
    );

    let none_line =
        format_create_shader_cache_session_trace(std::ptr::null_mut(), None, None, E_INVALIDARG);
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateShaderCacheSession(this=0x0, desc=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
    );
    assert_eq!(
        iid_name(&IID_ID3D12SHADER_CACHE_SESSION),
        Some("ID3D12ShaderCacheSession")
    );
}

#[test]
fn xbox_create_command_list_trace_formats_type_riid_and_missing_paths() {
    let this = 0x2000usize as *mut c_void;
    let line = format_xbox_create_command_list_trace(
        this,
        Some(2),
        Some(IID_ID3D12GRAPHICS_COMMAND_LIST),
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateCommandListX(this=0x2000, type=2, riid=ID3D12GraphicsCommandList {5b160d0f-ac1b-4185-8ba8-b3ae42a5a455} bytes=0f0d165b1bac85418ba8b3ae42a5a455) -> hr=0x00000000 (S_OK)"
    );
    let none_line =
        format_xbox_create_command_list_trace(std::ptr::null_mut(), None, None, E_INVALIDARG);
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateCommandListX(this=0x0, type=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
    );
    assert_eq!(
        iid_name(&IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST),
        Some("ID3D12GraphicsCommandListX")
    );
}

#[test]
fn iid_names_cover_device_family() {
    let cases = [
        (IID_IUNKNOWN, "IUnknown"),
        (IID_ID3D12OBJECT, "ID3D12Object"),
        (IID_ID3D12DEVICE, "ID3D12Device"),
        (IID_ID3D12DEVICE1, "ID3D12Device1"),
        (IID_ID3D12DEVICE2, "ID3D12Device2"),
        (IID_ID3D12DEVICE3, "ID3D12Device3"),
        (IID_ID3D12DEVICE4, "ID3D12Device4"),
        (IID_ID3D12DEVICE5, "ID3D12Device5"),
        (IID_ID3D12DEVICE6, "ID3D12Device6"),
        (IID_ID3D12DEVICE7, "ID3D12Device7"),
        (IID_ID3D12DEVICE8, "ID3D12Device8"),
        (IID_ID3D12DEVICE9, "ID3D12Device9"),
        (IID_ID3D12DEVICE10, "ID3D12Device10"),
        (IID_ID3D12DEVICE11, "ID3D12Device11"),
    ];
    for (iid, name) in cases {
        assert_eq!(iid_name(&iid), Some(name));
    }
}

#[test]
fn create_reserved_resource2_trace_formats_all_field_categories() {
    use crate::types::{
        D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 256,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    let line = format_create_reserved_resource2_trace(
        this,
        Some(desc),
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        true,
        false,
        0,
        Some(IID_ID3D12RESOURCE),
        false,
        "sparse",
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateReservedResource2(this=0x1000, desc={dimension=3, width=256, height=128, depthOrArraySize=1, mipLevels=1, format=28, layout=2, flags=0x1}, layout=2, clear=present, protected=null, castableFormats=0, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad} bytes=be4264692ea75940bc795b5c98040fad, probe=false, backing=sparse) -> hr=0x00000000 (S_OK)"
    );

    let none_line = format_create_reserved_resource2_trace(
        std::ptr::null_mut(),
        None,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        false,
        true,
        3,
        None,
        true,
        "none",
        E_NOTIMPL,
    );
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateReservedResource2(this=0x0, desc=none, layout=4294967295, clear=null, protected=present, castableFormats=3, riid=null, probe=true, backing=none) -> hr=0x80004001 (E_NOTIMPL)"
    );

    let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
    let unknown_line = format_create_reserved_resource2_trace(
        this,
        None,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        false,
        false,
        0,
        Some(bogus),
        false,
        "dense-fallback",
        E_INVALIDARG,
    );
    assert_eq!(
        unknown_line,
        "[nyxia-d3d12] CreateReservedResource2(this=0x1000, desc=none, layout=4294967295, clear=null, protected=null, castableFormats=0, riid=unknown {01234567-89ab-cdef-0102-030405060708} bytes=67452301ab89efcd0102030405060708, probe=false, backing=dense-fallback) -> hr=0x80070057 (E_INVALIDARG)"
    );

    for (backing, hr, hr_text) in [
        ("sparse", E_OUTOFMEMORY, "0x8007000e (E_OUTOFMEMORY)"),
        ("none", E_NOINTERFACE, "0x80004002 (E_NOINTERFACE)"),
        ("dense-fallback", E_FAIL, "0x80004005 (E_FAIL)"),
    ] {
        let line = format_create_reserved_resource2_trace(
            this,
            None,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            false,
            false,
            0,
            None,
            false,
            backing,
            hr,
        );
        assert!(line.contains(&format!("backing={backing})")));
        assert!(line.ends_with(&format!("-> hr={hr_text}")));
    }
}

#[test]
fn create_sampler2_trace_formats_all_statuses_and_missing_desc() {
    use crate::types::{
        D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_SAMPLER_BORDER_COLOR, D3D12_SAMPLER_DESC2,
    };

    let this = 0x1000usize as *mut c_void;
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1_0000_0020 };
    let desc = D3D12_SAMPLER_DESC2 {
        border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats([0.0, 0.0, 0.0, 0.0]),
        ..D3D12_SAMPLER_DESC2::default()
    };
    let line = format_create_sampler2_trace(this, Some(desc), dest, "written");
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateSampler2(this=0x1000, desc={filter=0x15, u=1, v=1, w=1, biasBits=0x0, maxAniso=1, compare=8, borderBits=[0x0,0x0,0x0,0x0], minLodBits=0x0, maxLodBits=0x7f7fffff, flags=0x0}, dest=0x100000020, status=written)"
    );

    let none_line =
        format_create_sampler2_trace(std::ptr::null_mut(), None, dest, "skipped-null-desc");
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateSampler2(this=0x0, desc=none, dest=0x100000020, status=skipped-null-desc)"
    );

    for status in [
        "written",
        "skipped-invalid-device",
        "skipped-invalid-handle",
        "skipped-null-desc",
        "skipped-unsupported-desc",
        "skipped-unsupported-feature",
        "skipped-invalid",
        "skipped-unsupported",
        "skipped-out-of-range",
        "skipped-host-error",
    ] {
        let line = format_create_sampler2_trace(this, None, dest, status);
        assert!(line.ends_with(&format!("status={status})")));
    }
}

#[test]
fn xbox_frame_pacing_trace_formats_synthetic_values() {
    let this = 0x1000usize as *mut c_void;
    assert_eq!(
        format_xbox_set_frame_interval_x_trace(this, false, 16667, 2, 0, S_OK),
        "[nyxia-d3d12] SetFrameIntervalX(this=0x1000, output=null, periodUs=16667, maxFrameLatency=2, flags=0x0) -> hr=0x00000000 (S_OK)"
    );
    assert_eq!(
        format_xbox_set_frame_interval_x_trace(std::ptr::null_mut(), true, 0, 0, 1, E_INVALIDARG),
        "[nyxia-d3d12] SetFrameIntervalX(this=0x0, output=present, periodUs=0, maxFrameLatency=0, flags=0x1) -> hr=0x80070057 (E_INVALIDARG)"
    );
    assert_eq!(
        format_xbox_schedule_frame_event_x_trace(this, 0, 0, false, 0, S_OK),
        "[nyxia-d3d12] ScheduleFrameEventX(this=0x1000, event=0, delayUs=0, handle=null, flags=0x0) -> hr=0x00000000 (S_OK)"
    );
    assert_eq!(
        format_xbox_schedule_frame_event_x_trace(std::ptr::null_mut(), 2, 5, true, 3, E_NOTIMPL),
        "[nyxia-d3d12] ScheduleFrameEventX(this=0x0, event=2, delayUs=5, handle=present, flags=0x3) -> hr=0x80004001 (E_NOTIMPL)"
    );

    assert_eq!(
        format_xbox_create_placed_resource_x_trace(
            this,
            0x1_0000,
            Some(D3D12_RESOURCE_DESC::buffer(256, 0)),
            0,
            false,
            Some(&IID_ID3D12RESOURCE),
            false,
            "buffer",
            S_OK
        ),
        "[nyxia-d3d12] CreatePlacedResourceX(slot=133, this=0x1000, va=0x10000, desc=dim=1 width=256 height=1 depthOrArray=1 mips=1 format=0 layout=1 flags=0x0 align=0x0, state=0x0, clear=null, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}, probe=false, backing=buffer) -> hr=0x00000000 (S_OK)"
    );
    assert_eq!(
        format_xbox_create_placed_resource_x_trace(
            std::ptr::null_mut(),
            0x2_0000,
            None,
            0xFFFF_FFFF,
            true,
            None,
            true,
            "none",
            S_FALSE
        ),
        "[nyxia-d3d12] CreatePlacedResourceX(slot=133, this=0x0, va=0x20000, desc=null, state=0xffffffff, clear=present, riid=null, probe=true, backing=none) -> hr=0x00000001 (S_FALSE)"
    );

    // Disabled (or capped) trace entry points must be safe no-ops with synthetic values.
    trace_create_reserved_resource2(
        this,
        None,
        crate::types::D3D12_BARRIER_LAYOUT_UNDEFINED,
        false,
        false,
        0,
        None,
        false,
        "none",
        S_OK,
    );
    trace_create_sampler2(
        this,
        None,
        crate::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 },
        "skipped-invalid-device",
    );
    trace_xbox_set_frame_interval_x(this, false, 16667, 2, 0, S_OK);
    trace_xbox_schedule_frame_event_x(this, 0, 0, false, 0, S_OK);
    trace_xbox_create_placed_resource_x(
        this,
        0x1_0000,
        Some(D3D12_RESOURCE_DESC::buffer(256, 0)),
        0,
        false,
        Some(&IID_ID3D12RESOURCE),
        false,
        "buffer",
        S_OK,
    );
}

#[test]
fn descriptor_heap_trace_formatters_are_deterministic() {
    use crate::types::{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV};

    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: 1,
        node_mask: 1,
    };
    let line = format_create_descriptor_heap_trace(
        this,
        Some(desc),
        false,
        Some(IID_ID3D12DESCRIPTOR_HEAP),
        "host-cbv-srv-uav",
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateDescriptorHeap(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, ppHeap=present, riid=ID3D12DescriptorHeap {8efb471d-616c-4f49-90f7-127bb763fa51}, backing=host-cbv-srv-uav) -> hr=0x00000000 (S_OK)"
    );
    for label in ["placed-cbv-srv-uav", "placed-sampler", "placed-cpu-only"] {
        let placed = format_create_descriptor_heap_trace(
            this,
            Some(desc),
            false,
            Some(IID_ID3D12DESCRIPTOR_HEAP),
            label,
            S_OK,
        );
        assert_eq!(
            placed,
            format!(
                "[nyxia-d3d12] CreateDescriptorHeap(this=0x1000, desc={{type=0, count=4, flags=0x1, nodeMask=0x1}}, ppHeap=present, riid=ID3D12DescriptorHeap {{8efb471d-616c-4f49-90f7-127bb763fa51}}, backing={label}) -> hr=0x00000000 (S_OK)"
            )
        );
    }

    let probe = format_create_descriptor_heap_trace(
        std::ptr::null_mut(),
        None,
        true,
        None,
        "none",
        S_FALSE,
    );
    assert_eq!(
        probe,
        "[nyxia-d3d12] CreateDescriptorHeap(this=0x0, desc=none, ppHeap=null, riid=null, backing=none) -> hr=0x00000001 (S_FALSE)"
    );

    let invalid = format_create_descriptor_heap_trace(
        this,
        Some(D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 0,
            flags: 0,
            node_mask: 0,
        }),
        false,
        None,
        "none",
        E_INVALIDARG,
    );
    assert_eq!(
        invalid,
        "[nyxia-d3d12] CreateDescriptorHeap(this=0x1000, desc={type=2, count=0, flags=0x0, nodeMask=0x0}, ppHeap=present, riid=null, backing=none) -> hr=0x80070057 (E_INVALIDARG)"
    );

    assert_eq!(
        format_heap_get_desc_trace(this, Some(desc)),
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetDesc(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1})"
    );
    assert_eq!(
        format_heap_get_desc_trace(std::ptr::null_mut(), None),
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetDesc(this=0x0, desc=none)"
    );
    assert_eq!(
        format_heap_get_cpu_handle_trace(
            this,
            Some(desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0000 }
        ),
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetCPUDescriptorHandleForHeapStart(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, handle=0x10000000)"
    );
    assert_eq!(
        format_heap_get_cpu_handle_trace(this, Some(desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }),
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetCPUDescriptorHandleForHeapStart(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, handle=null)"
    );
    assert_eq!(
        format_heap_get_gpu_handle_trace(
            this,
            Some(desc),
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: 0x0000_0001_0000_0020
            }
        ),
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetGPUDescriptorHandleForHeapStart(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, gpuHandle=0x100000020)"
    );
    assert_eq!(
        format_heap_get_gpu_handle_trace(
            std::ptr::null_mut(),
            None,
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }
        ),
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetGPUDescriptorHandleForHeapStart(this=0x0, desc=none, gpuHandle=null)"
    );
}

#[test]
fn descriptor_heap_trace_emitters_gate_and_cap() {
    let counter = AtomicU32::new(0);
    assert!(take_trace_budget(&counter, 2));
    assert!(take_trace_budget(&counter, 2));
    assert!(!take_trace_budget(&counter, 2));
    assert!(!take_trace_budget(&counter, 2));

    // Disabled (default test environment) emitters must be safe no-ops with synthetic values.
    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: 0,
        num_descriptors: 1,
        flags: 0,
        node_mask: 0,
    };
    trace_create_descriptor_heap(this, Some(desc), true, None, "none", S_FALSE);
    trace_heap_get_desc(this, Some(desc));
    trace_heap_get_cpu_handle(
        this,
        Some(desc),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000 },
    );
    trace_heap_get_gpu_handle(this, Some(desc), D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 });
}

#[test]
fn xbox_create_committed_resource3_trace_formats_public_fields() {
    use crate::types::{
        D3D12_BARRIER_LAYOUT_COMMON, D3D12_HEAP_FLAG_ALLOW_DISPLAY, D3D12_HEAP_FLAGS_REFUSED_MASK,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let this = 0x1000usize as *mut c_void;
    let heap = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1920,
        1080,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    assert_eq!(desc.dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D);
    assert_eq!(desc.layout, D3D12_TEXTURE_LAYOUT_UNKNOWN);
    let line = format_xbox_create_committed_resource3_trace(
        this,
        Some(heap),
        D3D12_HEAP_FLAG_ALLOW_DISPLAY,
        Some(desc),
        D3D12_BARRIER_LAYOUT_COMMON,
        false,
        false,
        0,
        Some(&IID_ID3D12RESOURCE),
        false,
        "texture",
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x1000, heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}, heapFlags=0x8, desc={dim=3, width=1920, height=1080, depthOrArray=1, mips=1, format=28, layout=0, flags=0x1, align=0x0}, layout=0, clear=null, protected=null, castableFormats=0, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}, probe=false, backing=texture) -> hr=0x00000000 (S_OK)"
    );

    let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
    let none_line = format_xbox_create_committed_resource3_trace(
        std::ptr::null_mut(),
        None,
        D3D12_HEAP_FLAGS_REFUSED_MASK,
        None,
        0xffff_ffff,
        true,
        true,
        3,
        Some(&bogus),
        true,
        "none",
        E_NOTIMPL,
    );
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x0, heap=none, heapFlags=0x2f21, desc=none, layout=4294967295, clear=present, protected=present, castableFormats=3, riid=unknown {01234567-89ab-cdef-0102-030405060708}, probe=true, backing=none) -> hr=0x80004001 (E_NOTIMPL)"
    );

    // Emitter is a safe no-op while tracing is disabled (and bounded when enabled).
    trace_xbox_create_committed_resource3(
        this,
        Some(heap),
        D3D12_HEAP_FLAG_ALLOW_DISPLAY,
        Some(desc),
        D3D12_BARRIER_LAYOUT_COMMON,
        false,
        false,
        0,
        None,
        true,
        "none",
        S_FALSE,
    );
}

#[test]
fn xbox_create_compute_pipeline_state_x_trace_formats_synthetic_fields() {
    use crate::types::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};

    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: 0x1111_2222_3333_4444usize as *mut c_void,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: 0x5555_6666_7777_8888usize as *const c_void,
            byte_length: 128,
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let line = format_xbox_create_compute_pipeline_state_x_trace(
        this,
        0,
        false,
        Some(desc),
        Some(&IID_ID3D12PIPELINE_STATE),
        true,
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=0, ptr=null}, desc={rootSig=present, csBytes=128, nodeMask=0x0, cachedPso=null, flags=0x0}, riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}, ppPipelineState=present) -> hr=0x00000000 (S_OK)"
    );
    // Synthetic descriptor pointer values and bytecode are never printed.
    assert!(!line.contains("1111"));
    assert!(!line.contains("5555"));
    assert!(!line.contains("root_signature"));

    let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
    let present_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: std::ptr::null_mut(),
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: std::ptr::null(),
            byte_length: 7,
        },
        node_mask: 3,
        cached_pso: 0x9999_aaaa_bbbb_ccccusize as *const c_void,
        cached_pso_size: 4096,
        flags: 0x5,
    };
    let present_line = format_xbox_create_compute_pipeline_state_x_trace(
        std::ptr::null_mut(),
        2,
        true,
        Some(present_desc),
        Some(&bogus),
        false,
        E_NOTIMPL,
    );
    assert_eq!(
        present_line,
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x0, extensions={count=2, ptr=present}, desc={rootSig=null, csBytes=7, nodeMask=0x3, cachedPso=present, flags=0x5}, riid=unknown {01234567-89ab-cdef-0102-030405060708}, ppPipelineState=null) -> hr=0x80004001 (E_NOTIMPL)"
    );
    assert!(!present_line.contains("9999"));

    let none_line = format_xbox_create_compute_pipeline_state_x_trace(
        this,
        u32::MAX,
        false,
        None,
        None,
        false,
        E_POINTER,
    );
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=4294967295, ptr=null}, desc=none, riid=null, ppPipelineState=null) -> hr=0x80004003 (E_POINTER)"
    );

    for (hr, hr_text) in [
        (E_INVALIDARG, "0x80070057 (E_INVALIDARG)"),
        (E_FAIL, "0x80004005 (E_FAIL)"),
        (E_NOINTERFACE, "0x80004002 (E_NOINTERFACE)"),
        (S_FALSE, "0x00000001 (S_FALSE)"),
    ] {
        let line = format_xbox_create_compute_pipeline_state_x_trace(
            this,
            0,
            false,
            Some(desc),
            Some(&IID_ID3D12OBJECT),
            true,
            hr,
        );
        assert!(line.ends_with(&format!("-> hr={hr_text}")));
        assert!(line.contains("riid=ID3D12Object {"));
    }

    // Emitter is a safe no-op while tracing is disabled (and bounded when enabled).
    trace_xbox_create_compute_pipeline_state_x(
        this,
        0,
        false,
        Some(desc),
        Some(&IID_ID3D12PIPELINE_STATE),
        true,
        S_FALSE,
    );
}

#[test]
fn pso_diag_trace_formats_all_fields_and_enforces_privacy() {
    let stages = [
        (PsoTraceStage::Compute, "compute"),
        (PsoTraceStage::Vertex, "vertex"),
        (PsoTraceStage::Pixel, "pixel"),
    ];
    let categories = [
        (PsoFailureCategory::Ok, "ok", "none"),
        (
            PsoFailureCategory::MalformedShader,
            "malformed_shader",
            "malformed_blob",
        ),
        (
            PsoFailureCategory::UnsupportedShader,
            "unsupported_shader",
            "unsupported_stage",
        ),
        (
            PsoFailureCategory::UnsupportedDxil,
            "unsupported_dxil",
            "dxil_unsupported",
        ),
        (
            PsoFailureCategory::Gfx10SpvError,
            "gfx10_spv_error",
            "gfx10_spv_error",
        ),
        (
            PsoFailureCategory::InvalidDescriptor,
            "invalid_descriptor",
            "unsupported_rtv_format",
        ),
        (
            PsoFailureCategory::HostPipelineError,
            "host_pipeline_error",
            "device_lost",
        ),
    ];

    for (stage, stage_str) in stages {
        for (cache_hit, cache_str) in [(false, "miss"), (true, "hit")] {
            for (category, cat_str, error_str) in categories {
                let event = PsoDiagEvent {
                    ordinal: 7,
                    stage,
                    duration_us: 123,
                    cache_hit,
                    category,
                    error: error_str,
                    ok_count: 4,
                };
                let line = format_pso_diag_trace(event);
                assert_eq!(
                    line,
                    format!(
                        "[nyxia-d3d12] pso ordinal=7 stage={stage_str} duration_us=123 cache={cache_str} category={cat_str} error={error_str} ok_count=4"
                    )
                );
                assert!(!line.contains('/'));
                assert!(!line.contains('\\'));
                assert!(!line.contains("0x"));
                assert!(!line.contains("bytes"));
                assert!(!line.contains("byte_length"));
            }
        }
    }

    // Disabled env path is a safe no-op.
    trace_pso_diag(PsoDiagEvent {
        ordinal: 1,
        stage: PsoTraceStage::Compute,
        duration_us: 0,
        cache_hit: false,
        category: PsoFailureCategory::Ok,
        error: "none",
        ok_count: 1,
    });
}

#[test]
fn pso_diag_trace_privacy_covers_real_shader_bridge_errors() {
    use crate::shader::{ShaderBridgeError, compile_shader_blob};
    use gantry_host_api::pipeline::ShaderStage;

    // Exercise real errors produced by the shader bridge (including sentences with spaces,
    // punctuation, `/`, and the static word "bytes") rather than only synthetic snake_case.
    let mut sentinel_len_blob = vec![0xDEu8; 137];
    sentinel_len_blob[..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let mut dxbc_sm6_sentinel = vec![0u8; 32];
    dxbc_sm6_sentinel[..4].copy_from_slice(b"DXBC");
    let real_errors: Vec<ShaderBridgeError> = vec![
        compile_shader_blob(&[0x01, 0x02], ShaderStage::Compute)
            .expect_err("short blob triggers real Malformed error"),
        compile_shader_blob(&sentinel_len_blob, ShaderStage::Compute)
            .expect_err("unknown magic triggers real Unsupported error"),
        compile_shader_blob(&dxbc_sm6_sentinel, ShaderStage::Compute)
            .expect_err("short DXBC triggers real Malformed error"),
        ShaderBridgeError::Malformed("invalid SM4/5 token stream"),
        ShaderBridgeError::Unsupported(
            "unrecognized shader blob (expected SPIR-V magic, NYXS container, or DXBC container)",
        ),
        ShaderBridgeError::UnsupportedDxil("unsupported 64-bit integer literal"),
        ShaderBridgeError::Gfx10Spv(
            gfx10_spv::ir::build(&[0xFF, 0xFF, 0xFF], false, 0)
                .expect_err("truncated code triggers real gfx10-spv error"),
        ),
    ];

    let host_temp = std::env::temp_dir().to_string_lossy().into_owned();
    for err in &real_errors {
        let (category, error_msg) = classify_shader_bridge_error(err);
        let line = format_pso_diag_trace(PsoDiagEvent {
            ordinal: 9,
            stage: PsoTraceStage::Compute,
            duration_us: 42,
            cache_hit: false,
            category,
            error: error_msg,
            ok_count: 3,
        });

        // Delimiter contract: `error=` (even when containing spaces) ends at ` ok_count=`.
        assert!(line.starts_with("[nyxia-d3d12] pso "), "line={line}");
        assert!(!line.contains('\n') && !line.contains('\r'), "line={line}");
        assert!(line.ends_with(" ok_count=3"), "line={line}");
        let (_, after_err) = line
            .split_once(" error=")
            .expect("missing error= field delimiter");
        let extracted_error = after_err
            .strip_suffix(" ok_count=3")
            .expect("error= must be terminated by ok_count=");
        assert_eq!(extracted_error, error_msg);

        // Privacy invariants across real error sentences: no host paths, no hex addresses,
        // and no dynamic byte-length leaks (the 137-byte sentinel length must never appear).
        assert!(!line.contains(&host_temp), "host temp leaked: {line}");
        assert!(!line.contains(":\\"), "windows drive path leaked: {line}");
        assert!(!line.contains(":/"), "drive path leaked: {line}");
        assert!(!line.contains("\\\\"), "UNC/escaped path leaked: {line}");
        for prefix in ["home", "Users", "tmp"] {
            let segment = format!("/{prefix}/");
            assert!(!line.contains(&segment), "path prefix leaked: {line}");
        }
        assert!(!line.contains("0x"), "hex address leaked: {line}");
        assert!(!line.contains("137"), "dynamic blob length leaked: {line}");
        assert!(
            !line.contains("byte_length"),
            "byte_length token leaked: {line}"
        );
    }
}

#[test]
fn classify_shader_and_host_errors_emit_static_tokens() {
    use crate::shader::ShaderBridgeError;
    use gantry_host_api::GpuError;

    assert_eq!(
        classify_shader_bridge_error(&ShaderBridgeError::Malformed("bad_header")),
        (PsoFailureCategory::MalformedShader, "bad_header")
    );
    assert_eq!(
        classify_shader_bridge_error(&ShaderBridgeError::Unsupported("bad_stage")),
        (PsoFailureCategory::UnsupportedShader, "bad_stage")
    );
    assert_eq!(
        classify_shader_bridge_error(&ShaderBridgeError::UnsupportedDxil("dxil_sm6")),
        (PsoFailureCategory::UnsupportedDxil, "dxil_sm6")
    );

    let spv_err = gfx10_spv::ir::build(&[0xFF, 0xFF, 0xFF], false, 0)
        .expect_err("truncated code triggers gfx10-spv error");
    let (cat, token) = classify_shader_bridge_error(&ShaderBridgeError::Gfx10Spv(spv_err));
    assert_eq!(cat, PsoFailureCategory::Gfx10SpvError);
    assert_eq!(token, "code size is not a multiple of 4");

    assert_eq!(
        classify_host_pipeline_error(&GpuError::Unsupported("no_tess")),
        "no_tess"
    );
    assert_eq!(
        classify_host_pipeline_error(&GpuError::InvalidArgument("bad_layout")),
        "bad_layout"
    );
    assert_eq!(
        classify_host_pipeline_error(&GpuError::OutOfMemory),
        "out_of_memory"
    );
    assert_eq!(
        classify_host_pipeline_error(&GpuError::DeviceLost),
        "device_lost"
    );
    assert_eq!(
        classify_host_pipeline_error(&GpuError::OutOfRange),
        "out_of_range"
    );
    assert_eq!(
        classify_host_pipeline_error(&GpuError::InvalidHandle),
        "invalid_handle"
    );
    assert_eq!(classify_host_pipeline_error(&GpuError::Timeout), "timeout");
    assert_eq!(
        classify_host_pipeline_error(&GpuError::SurfaceLost),
        "surface_lost"
    );
    assert_eq!(
        classify_host_pipeline_error(&GpuError::OutOfDate),
        "out_of_date"
    );
}

#[test]
fn gpu_execution_milestones_snapshot_delta_and_reset() {
    let m = GpuExecutionMilestones::new();
    assert_eq!(m.snapshot(), GpuExecutionMilestonesSnapshot::default());

    m.successful_compute_psos.fetch_add(1, Ordering::Relaxed);
    m.successful_graphics_psos.fetch_add(2, Ordering::Relaxed);
    m.compute_dispatches.fetch_add(3, Ordering::Relaxed);
    m.draw_calls.fetch_add(4, Ordering::Relaxed);
    m.command_list_submissions.fetch_add(5, Ordering::Relaxed);
    m.completed_gpu_submissions.fetch_add(6, Ordering::Relaxed);
    m.presented_frames.fetch_add(7, Ordering::Relaxed);
    m.draw_calls_attempted.fetch_add(8, Ordering::Relaxed);
    m.draw_calls_rejected.fetch_add(9, Ordering::Relaxed);
    m.compute_dispatches_attempted
        .fetch_add(10, Ordering::Relaxed);
    m.compute_dispatches_rejected
        .fetch_add(11, Ordering::Relaxed);
    m.execute_indirect_calls.fetch_add(12, Ordering::Relaxed);
    m.render_target_clears.fetch_add(13, Ordering::Relaxed);
    m.cmdlist_close_errors.fetch_add(14, Ordering::Relaxed);
    m.cmdlist_reset_errors.fetch_add(15, Ordering::Relaxed);
    m.unavailable_psos_created.fetch_add(16, Ordering::Relaxed);
    m.unavailable_pso_draws_skipped
        .fetch_add(17, Ordering::Relaxed);
    m.unavailable_pso_dispatches_skipped
        .fetch_add(18, Ordering::Relaxed);
    m.inline_va_dispatches_skipped
        .fetch_add(19, Ordering::Relaxed);
    m.inline_va_draws_skipped.fetch_add(20, Ordering::Relaxed);
    m.unbounded_psb_bitcast_dispatches_skipped
        .fetch_add(21, Ordering::Relaxed);
    m.unbounded_psb_bitcast_draws_skipped
        .fetch_add(22, Ordering::Relaxed);
    m.diag_psb_uma_admitted.fetch_add(27, Ordering::Relaxed);
    m.diag_psb_uma_rejected_unknown
        .fetch_add(28, Ordering::Relaxed);
    m.diag_psb_uma_gpu_faults.fetch_add(29, Ordering::Relaxed);
    m.pso_stream_rejects.fetch_add(23, Ordering::Relaxed);
    m.pso_stream_rejects_mesh_stage
        .fetch_add(24, Ordering::Relaxed);
    m.pso_stream_rejects_depth_bounds
        .fetch_add(25, Ordering::Relaxed);
    m.pso_stream_rejects_missing_ps
        .fetch_add(26, Ordering::Relaxed);

    let base = m.snapshot();
    assert_eq!(base.total_successful_psos(), 3);
    assert_eq!(base.successful_compute_psos, 1);
    assert_eq!(base.successful_graphics_psos, 2);
    assert_eq!(base.compute_dispatches, 3);
    assert_eq!(base.draw_calls, 4);
    assert_eq!(base.command_list_submissions, 5);
    assert_eq!(base.completed_gpu_submissions, 6);
    assert_eq!(base.presented_frames, 7);
    assert_eq!(base.draw_calls_attempted, 8);
    assert_eq!(base.draw_calls_rejected, 9);
    assert_eq!(base.compute_dispatches_attempted, 10);
    assert_eq!(base.compute_dispatches_rejected, 11);
    assert_eq!(base.execute_indirect_calls, 12);
    assert_eq!(base.render_target_clears, 13);
    assert_eq!(base.cmdlist_close_errors, 14);
    assert_eq!(base.cmdlist_reset_errors, 15);
    assert_eq!(base.unavailable_psos_created, 16);
    assert_eq!(base.unavailable_pso_draws_skipped, 17);
    assert_eq!(base.unavailable_pso_dispatches_skipped, 18);
    assert_eq!(base.inline_va_dispatches_skipped, 19);
    assert_eq!(base.inline_va_draws_skipped, 20);
    assert_eq!(base.unbounded_psb_bitcast_dispatches_skipped, 21);
    assert_eq!(base.unbounded_psb_bitcast_draws_skipped, 22);
    assert_eq!(base.diag_psb_uma_admitted, 27);
    assert_eq!(base.diag_psb_uma_rejected_unknown, 28);
    assert_eq!(base.diag_psb_uma_gpu_faults, 29);
    assert_eq!(base.pso_stream_rejects, 23);
    assert_eq!(base.pso_stream_rejects_mesh_stage, 24);
    assert_eq!(base.pso_stream_rejects_depth_bounds, 25);
    assert_eq!(base.pso_stream_rejects_missing_ps, 26);

    m.successful_compute_psos.fetch_add(10, Ordering::Relaxed);
    m.successful_graphics_psos.fetch_add(20, Ordering::Relaxed);
    m.compute_dispatches.fetch_add(30, Ordering::Relaxed);
    m.draw_calls.fetch_add(40, Ordering::Relaxed);
    m.command_list_submissions.fetch_add(50, Ordering::Relaxed);
    m.completed_gpu_submissions.fetch_add(60, Ordering::Relaxed);
    m.presented_frames.fetch_add(70, Ordering::Relaxed);
    m.draw_calls_attempted.fetch_add(80, Ordering::Relaxed);
    m.draw_calls_rejected.fetch_add(90, Ordering::Relaxed);
    m.compute_dispatches_attempted
        .fetch_add(100, Ordering::Relaxed);
    m.compute_dispatches_rejected
        .fetch_add(110, Ordering::Relaxed);
    m.execute_indirect_calls.fetch_add(120, Ordering::Relaxed);
    m.render_target_clears.fetch_add(130, Ordering::Relaxed);
    m.cmdlist_close_errors.fetch_add(140, Ordering::Relaxed);
    m.cmdlist_reset_errors.fetch_add(150, Ordering::Relaxed);
    m.unavailable_psos_created.fetch_add(160, Ordering::Relaxed);
    m.unavailable_pso_draws_skipped
        .fetch_add(170, Ordering::Relaxed);
    m.unavailable_pso_dispatches_skipped
        .fetch_add(180, Ordering::Relaxed);
    m.inline_va_dispatches_skipped
        .fetch_add(190, Ordering::Relaxed);
    m.inline_va_draws_skipped.fetch_add(200, Ordering::Relaxed);
    m.unbounded_psb_bitcast_dispatches_skipped
        .fetch_add(210, Ordering::Relaxed);
    m.unbounded_psb_bitcast_draws_skipped
        .fetch_add(220, Ordering::Relaxed);
    m.diag_psb_uma_admitted.fetch_add(270, Ordering::Relaxed);
    m.diag_psb_uma_rejected_unknown
        .fetch_add(280, Ordering::Relaxed);
    m.diag_psb_uma_gpu_faults.fetch_add(290, Ordering::Relaxed);
    m.pso_stream_rejects.fetch_add(230, Ordering::Relaxed);
    m.pso_stream_rejects_mesh_stage
        .fetch_add(240, Ordering::Relaxed);
    m.pso_stream_rejects_depth_bounds
        .fetch_add(250, Ordering::Relaxed);
    m.pso_stream_rejects_missing_ps
        .fetch_add(260, Ordering::Relaxed);

    let delta = m.snapshot().saturating_sub(base);
    assert_eq!(
        delta,
        GpuExecutionMilestonesSnapshot {
            successful_compute_psos: 10,
            successful_graphics_psos: 20,
            compute_dispatches: 30,
            draw_calls: 40,
            command_list_submissions: 50,
            completed_gpu_submissions: 60,
            presented_frames: 70,
            draw_calls_attempted: 80,
            draw_calls_rejected: 90,
            compute_dispatches_attempted: 100,
            compute_dispatches_rejected: 110,
            execute_indirect_calls: 120,
            render_target_clears: 130,
            cmdlist_close_errors: 140,
            cmdlist_reset_errors: 150,
            unavailable_psos_created: 160,
            unavailable_pso_draws_skipped: 170,
            unavailable_pso_dispatches_skipped: 180,
            inline_va_dispatches_skipped: 190,
            inline_va_draws_skipped: 200,
            unbounded_psb_bitcast_dispatches_skipped: 210,
            unbounded_psb_bitcast_draws_skipped: 220,
            null_root_views_bound: 0,
            null_root_views_dropped: 0,
            diag_psb_uma_admitted: 270,
            diag_psb_uma_rejected_unknown: 280,
            diag_psb_uma_gpu_faults: 290,
            pso_stream_rejects: 230,
            pso_stream_rejects_mesh_stage: 240,
            pso_stream_rejects_mesh_only: 0,
            pso_stream_rejects_amp_mesh: 0,
            pso_stream_rejects_depth_bounds: 250,
            pso_stream_rejects_missing_ps: 260,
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
            ..GpuExecutionMilestonesSnapshot::default()
        }
    );
    assert_eq!(delta.total_successful_psos(), 30);

    // Saturating underflow yields zeros.
    assert_eq!(
        base.saturating_sub(m.snapshot()),
        GpuExecutionMilestonesSnapshot::default()
    );

    m.reset();
    assert_eq!(m.snapshot(), GpuExecutionMilestonesSnapshot::default());
}

#[test]
fn mesh_milestone_counters_split_rejects_and_hash_dedup() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    assert_eq!(PsoTraceStage::Mesh.as_str(), "mesh");
    assert_eq!(MAX_MESH_PSO_HASH_SET_LEN, 65_536);

    let m = GpuExecutionMilestones::new();
    record_pso_stream_reject_into(&m, "unsupported_mesh_shaders", Some(25));
    record_pso_stream_reject_into(&m, "unsupported_amp_shader", Some(24));
    record_pso_stream_reject_into(&m, "unsupported_shader_stage", Some(25));
    record_pso_stream_reject_into(&m, "unsupported_shader_stage", Some(24));
    let snap = m.snapshot();
    assert_eq!(snap.pso_stream_rejects, 4);
    assert_eq!(snap.pso_stream_rejects_mesh_stage, 4);
    assert_eq!(snap.pso_stream_rejects_mesh_only, 2);
    assert_eq!(snap.pso_stream_rejects_amp_mesh, 2);

    let before = snapshot_gpu_execution_milestones();
    record_successful_mesh_pso();
    record_mesh_pso_bind();
    record_mesh_draw_recorded();
    record_mesh_draw_skipped();
    record_mesh_ms_hash(b"unique-ms-test-blob-1");
    record_mesh_ms_hash(b"unique-ms-test-blob-1");
    record_mesh_ms_hash(b"unique-ms-test-blob-2");
    record_mesh_as_hash(b"unique-as-test-blob-1");
    record_mesh_as_hash(b"unique-as-test-blob-1");
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_mesh_psos >= 1);
    assert!(delta.successful_graphics_psos >= 1);
    assert!(delta.mesh_pso_binds >= 1);
    assert!(delta.mesh_draws_recorded >= 1);
    assert!(delta.mesh_draws_skipped >= 1);
    assert!(delta.mesh_pso_unique_ms_hashes >= 2);
    assert!(delta.mesh_pso_unique_as_hashes >= 1);
}

#[test]
fn unavailable_pso_skipped_trace_formats_cleanly_and_caps_at_32() {
    assert_eq!(
        format_unavailable_pso_skipped_trace(
            "draw",
            Some(42),
            PsoTraceStage::Pixel,
            "gfx10_spv_error"
        ),
        "[nyxia-d3d12] unavailable_pso_skipped op=draw ordinal=42 stage=pixel reason=gfx10_spv_error"
    );
    assert_eq!(
        format_unavailable_pso_skipped_trace(
            "draw_indexed",
            None,
            PsoTraceStage::Vertex,
            "compiled_spirv_exceeds_budget"
        ),
        "[nyxia-d3d12] unavailable_pso_skipped op=draw_indexed ordinal=none stage=vertex reason=compiled_spirv_exceeds_budget"
    );
    assert_eq!(
        format_unavailable_pso_skipped_trace(
            "dispatch",
            Some(7),
            PsoTraceStage::Compute,
            "out_of_memory"
        ),
        "[nyxia-d3d12] unavailable_pso_skipped op=dispatch ordinal=7 stage=compute reason=out_of_memory"
    );
    assert_eq!(
        format_unavailable_pso_skipped_trace(
            "indirect_draw",
            None,
            PsoTraceStage::Pixel,
            "unsupported"
        ),
        "[nyxia-d3d12] unavailable_pso_skipped op=indirect_draw ordinal=none stage=pixel reason=unsupported"
    );
    assert_eq!(
        format_unavailable_pso_skipped_trace(
            "indirect_dispatch",
            Some(9),
            PsoTraceStage::Compute,
            "device_lost"
        ),
        "[nyxia-d3d12] unavailable_pso_skipped op=indirect_dispatch ordinal=9 stage=compute reason=device_lost"
    );

    let budget = AtomicU32::new(0);
    let mut emitted = Vec::new();
    for i in 1..=(u64::from(UNAVAILABLE_PSO_SKIPPED_TRACE_CAP) + 10) {
        let _ = emit_unavailable_pso_skipped_with(
            &budget,
            UNAVAILABLE_PSO_SKIPPED_TRACE_CAP,
            "draw",
            Some(i),
            PsoTraceStage::Pixel,
            "gfx10_spv_error",
            |line| emitted.push(line),
        );
    }
    assert_eq!(emitted.len(), UNAVAILABLE_PSO_SKIPPED_TRACE_CAP as usize);
    assert_eq!(emitted.len(), 32);
    assert!(emitted.iter().all(|line| !line.contains("0x")));
}

#[test]
fn inline_va_dispatch_skipped_trace_formats_cleanly_and_caps_at_32() {
    assert_eq!(
        format_inline_va_dispatch_skipped_trace(4, 2, 1, 1, 2, 1),
        "[nyxia-d3d12] inline_va_dispatch_skipped groups=4x2x1 inline_blocks=1 root_descs=2 root_consts=1"
    );

    let budget = AtomicU32::new(0);
    let mut emitted = Vec::new();
    for i in 1..=(INLINE_VA_DISPATCH_SKIPPED_TRACE_CAP + 10) {
        let _ = emit_inline_va_dispatch_skipped_with(
            &budget,
            INLINE_VA_DISPATCH_SKIPPED_TRACE_CAP,
            i,
            1,
            1,
            1,
            1,
            0,
            |line| emitted.push(line),
        );
    }
    assert_eq!(emitted.len(), INLINE_VA_DISPATCH_SKIPPED_TRACE_CAP as usize);
    assert_eq!(emitted.len(), 32);
    assert!(
        emitted
            .iter()
            .all(|line| !line.contains(" 0x") && !line.contains("=0x"))
    );
}

#[test]
fn inline_va_draw_skipped_trace_formats_cleanly_and_caps_at_32() {
    assert_eq!(
        format_inline_va_draw_skipped_trace("draw", 36, 2, 0, 1, 3),
        "[nyxia-d3d12] inline_va_draw_skipped op=draw count=36 instances=2 inline_blocks=0 root_descs=1 root_consts=3"
    );
    assert_eq!(
        format_inline_va_draw_skipped_trace("indirect_draw_indexed", 8, 0, 1, 2, 0),
        "[nyxia-d3d12] inline_va_draw_skipped op=indirect_draw_indexed count=8 instances=0 inline_blocks=1 root_descs=2 root_consts=0"
    );

    let budget = AtomicU32::new(0);
    let mut emitted = Vec::new();
    for i in 1..=(INLINE_VA_DRAW_SKIPPED_TRACE_CAP + 10) {
        let _ = emit_inline_va_draw_skipped_with(
            &budget,
            INLINE_VA_DRAW_SKIPPED_TRACE_CAP,
            "draw_indexed",
            i,
            1,
            0,
            1,
            0,
            |line| emitted.push(line),
        );
    }
    assert_eq!(emitted.len(), INLINE_VA_DRAW_SKIPPED_TRACE_CAP as usize);
    assert_eq!(emitted.len(), 32);
    assert!(
        emitted
            .iter()
            .all(|line| !line.contains(" 0x") && !line.contains("=0x") && !line.contains("0x"))
    );
}

#[test]
fn upload_flush_stats_accumulate_peak_delta_and_format() {
    let stats = UploadFlushStats::new();
    assert_eq!(stats.snapshot(), UploadFlushSnapshot::default());

    stats.record_submit_batch(2, 4096, 1024, 15, 1, 4096);
    stats.record_submit_batch(1, 0, 8192, 9, 3, 8192);
    stats.record_unmap_flush(1, 256, 0, 4, 2, 256);
    stats.record_subphase_us(5, 11, 7, 5);
    stats.record_subphase_us(2, 3, 1, 4);

    let snap = stats.snapshot();
    assert_eq!(snap.upload_flush_calls, 3);
    assert_eq!(snap.submit_flush_calls, 2);
    assert_eq!(snap.unmap_flush_calls, 1);
    assert_eq!(snap.upload_flush_buffers, 4);
    assert_eq!(snap.upload_flush_bytes, 13568);
    assert_eq!(snap.shadow_bytes, 4352);
    assert_eq!(snap.guest_va_sync_bytes, 9216);
    assert_eq!(snap.upload_flush_us, 28);
    assert_eq!(snap.submit_flush_us, 24);
    assert_eq!(snap.unmap_flush_us, 4);
    assert_eq!(snap.max_submission_flush_bytes, 8192);
    assert_eq!(snap.max_submission_flush_buffers, 2);
    assert_eq!(snap.max_submission_flush_us, 15);
    assert_eq!(snap.upload_flush_skipped_clean, 6);
    assert_eq!(snap.latency_buckets, [3, 0, 0, 0, 0, 0]);
    assert_eq!(snap.worst_flush_us, 15);
    assert_eq!(snap.worst_flush_bytes, 5120);
    assert_eq!(snap.worst_flush_buffers, 2);
    assert_eq!(snap.worst_single_buffer_bytes, 4096);
    assert_eq!(snap.clean_scan_us, 7);
    assert_eq!(snap.texture_prepare_us, 14);
    assert_eq!(snap.texture_staging_submit_us, 8);
    assert_eq!(snap.buffer_sync_us, 9);

    let base = UploadFlushSnapshot {
        upload_flush_calls: 1,
        submit_flush_calls: 1,
        unmap_flush_calls: 0,
        upload_flush_buffers: 2,
        upload_flush_bytes: 5120,
        shadow_bytes: 4096,
        guest_va_sync_bytes: 1024,
        upload_flush_us: 15,
        submit_flush_us: 15,
        unmap_flush_us: 0,
        max_submission_flush_bytes: 5120,
        max_submission_flush_buffers: 2,
        max_submission_flush_us: 15,
        upload_flush_skipped_clean: 1,
        latency_buckets: [1, 0, 0, 0, 0, 0],
        worst_flush_us: 15,
        worst_flush_bytes: 5120,
        worst_flush_buffers: 2,
        worst_single_buffer_bytes: 4096,
        clean_scan_us: 5,
        texture_prepare_us: 11,
        texture_staging_submit_us: 10,
        buffer_sync_us: 4,
    };
    let delta = snap.saturating_sub(base);
    assert_eq!(delta.upload_flush_calls, 2);
    assert_eq!(delta.submit_flush_calls, 1);
    assert_eq!(delta.unmap_flush_calls, 1);
    assert_eq!(delta.upload_flush_buffers, 2);
    assert_eq!(delta.upload_flush_bytes, 8448);
    assert_eq!(delta.shadow_bytes, 256);
    assert_eq!(delta.guest_va_sync_bytes, 8192);
    assert_eq!(delta.upload_flush_us, 13);
    assert_eq!(delta.submit_flush_us, 9);
    assert_eq!(delta.unmap_flush_us, 4);
    assert_eq!(delta.max_submission_flush_bytes, 8192);
    assert_eq!(delta.max_submission_flush_buffers, 0);
    assert_eq!(delta.max_submission_flush_us, 0);
    assert_eq!(delta.upload_flush_skipped_clean, 5);
    assert_eq!(delta.latency_buckets, [2, 0, 0, 0, 0, 0]);
    assert_eq!(delta.worst_flush_us, 0);
    assert_eq!(delta.worst_flush_bytes, 0);
    assert_eq!(delta.worst_flush_buffers, 0);
    assert_eq!(delta.worst_single_buffer_bytes, 0);
    assert_eq!(delta.clean_scan_us, 2);
    assert_eq!(delta.texture_prepare_us, 3);
    assert_eq!(delta.texture_staging_submit_us, 0);
    assert_eq!(delta.buffer_sync_us, 5);

    let summary = format_upload_flush_summary(&snap);
    assert!(
        summary.contains("phases_us(clean_scan=7, tex_prepare=14, tex_submit=8, buffer_sync=9)")
    );
    assert!(!summary.contains("0x"));

    let line = format_upload_flush_trace("submit", 2, 8192, 4096, 4096, 1, 7);
    assert_eq!(
        line,
        "[nyxia-d3d12] upload_flush(kind=submit, buffers=2, bytes=8192, shadow_bytes=4096, guest_va_sync_bytes=4096, skipped_clean=1, us=7)"
    );
    assert!(!line.contains("0x"));

    stats.reset();
    assert_eq!(stats.snapshot(), UploadFlushSnapshot::default());
}

#[test]
fn cmdlist_telemetry_trace_formatters_and_disabled_emitters() {
    let draw_line = format_cmdlist_draw_rejected_trace("DrawInstanced", "closed");
    assert_eq!(
        draw_line,
        "[nyxia-d3d12] cmdlist_draw_rejected kind=DrawInstanced reason=closed"
    );
    assert_eq!(
        format_cmdlist_draw_rejected_trace("DrawIndexedInstanced", "null_this"),
        "[nyxia-d3d12] cmdlist_draw_rejected kind=DrawIndexedInstanced reason=null_this"
    );
    assert_eq!(
        format_cmdlist_dispatch_rejected_trace("ensure_segment_failed"),
        "[nyxia-d3d12] cmdlist_dispatch_rejected reason=ensure_segment_failed"
    );
    assert_eq!(
        format_cmdlist_execute_indirect_trace(4, true),
        "[nyxia-d3d12] cmdlist_execute_indirect max_command_count=4 has_count_buffer=true"
    );
    assert_eq!(
        format_cmdlist_lifecycle_error_trace("Close", "already_closed"),
        "[nyxia-d3d12] cmdlist_lifecycle_error op=Close reason=already_closed"
    );
    assert_eq!(
        format_cmdlist_lifecycle_error_trace("Reset", "begin_failed"),
        "[nyxia-d3d12] cmdlist_lifecycle_error op=Reset reason=begin_failed"
    );
    assert_eq!(
        format_cmdlist_lifecycle_error_with_first_op_trace(
            "Close",
            "invalid_handle",
            Some("CopyTextureRegion"),
        ),
        "[nyxia-d3d12] cmdlist_lifecycle_error op=Close reason=invalid_handle first_op=CopyTextureRegion"
    );
    assert_eq!(
        format_cmdlist_lifecycle_error_with_first_op_trace("Close", "already_closed", None),
        "[nyxia-d3d12] cmdlist_lifecycle_error op=Close reason=already_closed"
    );
    let tex_id = gantry_host_api::TextureId::new(7, 2);
    assert_eq!(
        format_cmdlist_rt_event_trace("OMSetRenderTargets", 2, true, Some(tex_id)),
        format!(
            "[nyxia-d3d12] cmdlist_rt_event op=OMSetRenderTargets count=2 has_dsv=true rtv0_tex={}",
            opaque_texture_id(tex_id)
        )
    );
    assert_eq!(
        format_cmdlist_rt_event_trace("ClearRenderTargetView", 1, false, None),
        "[nyxia-d3d12] cmdlist_rt_event op=ClearRenderTargetView count=1 has_dsv=false rtv0_tex=none"
    );

    for line in [
        draw_line,
        format_cmdlist_dispatch_rejected_trace("closed"),
        format_cmdlist_execute_indirect_trace(1, false),
        format_cmdlist_lifecycle_error_trace("Close", "null_this"),
        format_cmdlist_lifecycle_error_with_first_op_trace(
            "Close",
            "invalid_handle",
            Some("CopyTextureRegion"),
        ),
        format_cmdlist_rt_event_trace("ClearRenderTargetView", 1, false, None),
    ] {
        assert!(!line.contains("0x"), "unexpected address token: {line}");
        assert!(!line.contains('\\'), "unexpected path separator: {line}");
        assert!(!line.contains('/'), "unexpected path separator: {line}");
    }

    // Emitters are safe no-ops when tracing is disabled.
    trace_cmdlist_draw_rejected("DrawInstanced", "closed");
    trace_cmdlist_dispatch_rejected("closed");
    trace_cmdlist_execute_indirect(2, true);
    trace_cmdlist_lifecycle_error("Close", "already_closed");
    trace_cmdlist_lifecycle_error_with_first_op("Close", "invalid_handle", Some("Dispatch"));
    trace_cmdlist_rt_event("OMSetRenderTargets", 1, false, Some(tex_id));
}

#[test]
fn create_pipeline_state_trace_formats_and_enforces_privacy() {
    let this = 0x2000usize as *mut c_void;
    let line = format_create_pipeline_state_trace(
        this,
        true,
        "compute",
        2,
        0x41,
        Some(&IID_ID3D12PIPELINE_STATE),
        true,
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreatePipelineState(slot=47, this=0x2000, stream=present, kind=compute, subobjects=2, mask=0x41, riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}, ppPipelineState=present) -> hr=0x00000000 (S_OK)"
    );
    assert!(!line.contains("bytes="));
    assert!(!line.contains("cachedPso="));
    assert!(!line.contains('\\'));
    assert!(!line.contains('/'));

    let null_line = format_create_pipeline_state_trace(
        std::ptr::null_mut(),
        false,
        "none",
        0,
        0,
        None,
        false,
        E_POINTER,
    );
    assert_eq!(
        null_line,
        "[nyxia-d3d12] CreatePipelineState(slot=47, this=0x0, stream=null, kind=none, subobjects=0, mask=0x0, riid=null, ppPipelineState=null) -> hr=0x80004003 (E_POINTER)"
    );

    // Emitter is a safe no-op while tracing is disabled.
    trace_create_pipeline_state(
        this,
        true,
        "graphics",
        4,
        0x8007,
        Some(&IID_ID3D12PIPELINE_STATE),
        true,
        S_OK,
    );
}

#[test]
fn rt_bind_diag_trace_formatters_caps_and_privacy() {
    let rtv_line =
        format_rtv_dsv_create_trace("RTV", "ok", "R8G8B8A8Unorm", "R8G8B8A8UnormSrgb", 4, 0);
    assert_eq!(
        rtv_line,
        "[nyxia-d3d12] create_view kind=RTV status=ok tex_fmt=R8G8B8A8Unorm view_fmt=R8G8B8A8UnormSrgb dim=4 mip=0"
    );
    let dsv_line = format_rtv_dsv_create_trace("DSV", "bad_dest", "D32Float", "none", 0, 0);
    assert_eq!(
        dsv_line,
        "[nyxia-d3d12] create_view kind=DSV status=bad_dest tex_fmt=D32Float view_fmt=none dim=0 mip=0"
    );

    let rej_line =
        format_cmdlist_rt_rejected_trace("OMSetRenderTargets", "rtv_zero_handle", 2, true, false);
    assert_eq!(
        rej_line,
        "[nyxia-d3d12] cmdlist_rt_rejected op=OMSetRenderTargets reason=rtv_zero_handle count=2 single_range=true has_dsv_ptr=false"
    );
    let clr_line =
        format_cmdlist_rt_rejected_trace("ClearDepthStencilView", "slot_empty", 1, false, true);
    assert_eq!(
        clr_line,
        "[nyxia-d3d12] cmdlist_rt_rejected op=ClearDepthStencilView reason=slot_empty count=1 single_range=false has_dsv_ptr=true"
    );

    let skip_line = format_queue_cmdlist_skipped_trace("not_closed", 1, 3);
    assert_eq!(
        skip_line,
        "[nyxia-d3d12] queue_cmdlist_skipped reason=not_closed index=1 count=3"
    );

    for line in [rtv_line, dsv_line, rej_line, clr_line, skip_line] {
        assert!(!line.contains("0x"), "unexpected address token: {line}");
        assert!(!line.contains('\\'), "unexpected path separator: {line}");
        assert!(!line.contains('/'), "unexpected path separator: {line}");
    }

    // Verify per-process saturating cap helper.
    let single_cap = AtomicU32::new(0);
    for _ in 0..RTV_DSV_CREATE_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &single_cap,
            RTV_DSV_CREATE_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &single_cap,
        RTV_DSV_CREATE_TRACE_CAP
    ));
    assert_eq!(single_cap.load(Ordering::Relaxed), RTV_DSV_CREATE_TRACE_CAP);

    let saturated = AtomicU32::new(u32::MAX);
    assert!(!take_saturating_trace_budget(
        &saturated,
        QUEUE_CMDLIST_SKIPPED_TRACE_CAP
    ));
    assert_eq!(saturated.load(Ordering::Relaxed), u32::MAX);

    // Verify per-op cap (16) and total cap (48) without burning total on rejected op calls.
    let op_a = AtomicU32::new(0);
    let op_b = AtomicU32::new(0);
    let op_c = AtomicU32::new(0);
    let op_d = AtomicU32::new(0);
    let total = AtomicU32::new(0);
    for _ in 0..CMDLIST_RT_REJECTED_PER_OP_CAP {
        assert!(take_cmdlist_rt_rejected_budget(&op_a, &total));
    }
    // Extra calls to op_a must not consume total budget.
    assert!(!take_cmdlist_rt_rejected_budget(&op_a, &total));
    assert!(!take_cmdlist_rt_rejected_budget(&op_a, &total));
    assert_eq!(
        total.load(Ordering::Relaxed),
        CMDLIST_RT_REJECTED_PER_OP_CAP
    );

    for _ in 0..CMDLIST_RT_REJECTED_PER_OP_CAP {
        assert!(take_cmdlist_rt_rejected_budget(&op_b, &total));
    }
    for _ in 0..CMDLIST_RT_REJECTED_PER_OP_CAP {
        assert!(take_cmdlist_rt_rejected_budget(&op_c, &total));
    }
    assert_eq!(total.load(Ordering::Relaxed), CMDLIST_RT_REJECTED_TOTAL_CAP);
    // Fourth op is blocked by the 48 total cap.
    assert!(!take_cmdlist_rt_rejected_budget(&op_d, &total));
    assert_eq!(total.load(Ordering::Relaxed), CMDLIST_RT_REJECTED_TOTAL_CAP);

    // Disabled emitters must be safe zero-work no-ops.
    trace_rtv_dsv_create("RTV", "null_dev", "none", "none", 0, 0);
    trace_cmdlist_rt_rejected("OMSetRenderTargets", "null_this", 0, false, false);
    trace_queue_cmdlist_skipped("null_or_invalid_cmdlist", 0, 1);
}

#[test]
fn cmdlist_bind_trace_formatters_caps_and_privacy() {
    let heaps_line = format_cmdlist_set_descriptor_heaps_trace(2, 2);
    assert_eq!(
        heaps_line,
        "[nyxia-d3d12] cmdlist_bind op=SetDescriptorHeaps count=2 resolved=2"
    );
    let rs_gfx = format_cmdlist_set_root_signature_trace("SetGraphicsRootSignature", 6);
    assert_eq!(
        rs_gfx,
        "[nyxia-d3d12] cmdlist_bind op=SetGraphicsRootSignature param_count=6"
    );
    let rs_cs = format_cmdlist_set_root_signature_trace("SetComputeRootSignature", 3);
    assert_eq!(
        rs_cs,
        "[nyxia-d3d12] cmdlist_bind op=SetComputeRootSignature param_count=3"
    );
    let vb_line = format_cmdlist_ia_set_vertex_buffers_trace(1, 2, 1);
    assert_eq!(
        vb_line,
        "[nyxia-d3d12] cmdlist_bind op=IASetVertexBuffers start_slot=1 num_views=2 resolved=1"
    );
    let ib_present = format_cmdlist_ia_set_index_buffer_trace(true, 42, true);
    assert_eq!(
        ib_present,
        "[nyxia-d3d12] cmdlist_bind op=IASetIndexBuffer present=true format=42 resolved=true"
    );
    let ib_null = format_cmdlist_ia_set_index_buffer_trace(false, 0, false);
    assert_eq!(
        ib_null,
        "[nyxia-d3d12] cmdlist_bind op=IASetIndexBuffer present=false format=0 resolved=false"
    );

    for line in [heaps_line, rs_gfx, rs_cs, vb_line, ib_present, ib_null] {
        assert!(!line.contains("0x"), "unexpected address token: {line}");
        assert!(!line.contains('\\'), "unexpected path separator: {line}");
        assert!(!line.contains('/'), "unexpected path separator: {line}");
    }

    let op_counters: [AtomicU32; 5] = [
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
    ];
    let total = AtomicU32::new(0);
    for counter in &op_counters[..4] {
        for _ in 0..CMDLIST_BIND_TRACE_PER_OP_CAP {
            assert!(take_cmdlist_bind_budget(counter, &total));
        }
        assert!(!take_cmdlist_bind_budget(counter, &total));
    }
    assert_eq!(total.load(Ordering::Relaxed), CMDLIST_BIND_TRACE_TOTAL_CAP);
    assert!(!take_cmdlist_bind_budget(&op_counters[4], &total));
    assert_eq!(total.load(Ordering::Relaxed), CMDLIST_BIND_TRACE_TOTAL_CAP);

    // Disabled emitters must be safe zero-work no-ops.
    trace_cmdlist_set_descriptor_heaps(1, 1);
    trace_cmdlist_set_root_signature("SetGraphicsRootSignature", 4);
    trace_cmdlist_set_root_signature("SetComputeRootSignature", 2);
    trace_cmdlist_ia_set_vertex_buffers(0, 1, 1);
    trace_cmdlist_ia_set_index_buffer(true, 57, true);
}

#[test]
fn cmdlist_root_flush_err_and_clear_rt_color_trace_formatters_and_caps() {
    let flush_gfx =
        format_cmdlist_root_flush_err_trace("graphics", "table", 2, "root parameter kind mismatch");
    assert_eq!(
        flush_gfx,
        "[nyxia-d3d12] cmdlist_root_flush_err phase=graphics op=table param=2 reason=root parameter kind mismatch"
    );
    let flush_cs = format_cmdlist_root_flush_err_trace("compute", "constants", 0, "device_lost");
    assert_eq!(
        flush_cs,
        "[nyxia-d3d12] cmdlist_root_flush_err phase=compute op=constants param=0 reason=device_lost"
    );
    let flush_tbl_diag = format_cmdlist_root_flush_table_err_trace(
        "compute",
        1,
        "descriptor table does not match the signature",
        &RootFlushTableDiag {
            heap_kind: "cbv_srv_uav",
            bound_ranges: 1,
            bound_descs: 4,
            pso_kind: Some("cbv_srv_uav_table"),
            pso_ranges: Some(1),
            pso_descs: Some(8),
            pso_ordinal: Some(50614),
            empty_slots: 1,
            buffer_slots: 2,
            tex_slots: 1,
            storage_tex_slots: 0,
            sampler_slots: 0,
            first_tex_slot: Some(3),
        },
    );
    assert_eq!(
        flush_tbl_diag,
        "[nyxia-d3d12] cmdlist_root_flush_err phase=compute op=table param=1 reason=descriptor table does not match the signature heap_kind=cbv_srv_uav bound_ranges=1 bound_descs=4 pso_kind=cbv_srv_uav_table pso_ranges=1 pso_descs=8 pso_ord=50614 empty=1 buf=2 tex=1 stex=0 samp=0 first_tex=3"
    );
    let flush_tbl_none = format_cmdlist_root_flush_table_err_trace(
        "graphics",
        3,
        "root parameter does not exist",
        &RootFlushTableDiag {
            heap_kind: "sampler",
            bound_ranges: 1,
            bound_descs: 2,
            pso_kind: None,
            pso_ranges: None,
            pso_descs: None,
            pso_ordinal: None,
            empty_slots: 0,
            buffer_slots: 0,
            tex_slots: 0,
            storage_tex_slots: 0,
            sampler_slots: 2,
            first_tex_slot: None,
        },
    );
    assert_eq!(
        flush_tbl_none,
        "[nyxia-d3d12] cmdlist_root_flush_err phase=graphics op=table param=3 reason=root parameter does not exist heap_kind=sampler bound_ranges=1 bound_descs=2 pso_kind=none pso_ranges=none pso_descs=none pso_ord=none empty=0 buf=0 tex=0 stex=0 samp=2 first_tex=none"
    );
    let clear_col = format_cmdlist_clear_rt_color_trace(true, false);
    assert_eq!(
        clear_col,
        "[nyxia-d3d12] cmdlist_clear_rt_color rgb_nonzero=true alpha_nonzero=false"
    );

    for line in [
        flush_gfx,
        flush_cs,
        flush_tbl_diag,
        flush_tbl_none,
        clear_col,
    ] {
        assert!(!line.contains("0x"), "unexpected address token: {line}");
        assert!(!line.contains('\\'), "unexpected path separator: {line}");
        assert!(!line.contains('/'), "unexpected path separator: {line}");
    }

    let flush_cap = AtomicU32::new(0);
    for _ in 0..CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &flush_cap,
            CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &flush_cap,
        CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP
    ));
    assert_eq!(
        flush_cap.load(Ordering::Relaxed),
        CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP
    );

    let clear_cap = AtomicU32::new(0);
    for _ in 0..CMDLIST_CLEAR_RT_COLOR_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &clear_cap,
            CMDLIST_CLEAR_RT_COLOR_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &clear_cap,
        CMDLIST_CLEAR_RT_COLOR_TRACE_CAP
    ));
    assert_eq!(
        clear_cap.load(Ordering::Relaxed),
        CMDLIST_CLEAR_RT_COLOR_TRACE_CAP
    );

    // Disabled emitters must be safe zero-work no-ops.
    trace_cmdlist_root_flush_err("graphics", "descriptor", 1, "bad_layout");
    trace_cmdlist_root_flush_table_err(
        "compute",
        1,
        "descriptor table does not match the signature",
        &RootFlushTableDiag {
            heap_kind: "cbv_srv_uav",
            bound_ranges: 1,
            bound_descs: 4,
            pso_kind: None,
            pso_ranges: None,
            pso_descs: None,
            pso_ordinal: None,
            empty_slots: 0,
            buffer_slots: 0,
            tex_slots: 0,
            storage_tex_slots: 0,
            sampler_slots: 0,
            first_tex_slot: None,
        },
    );
    trace_cmdlist_clear_rt_color(false, true);
}

#[test]
fn va_translate_miss_trace_formatter_and_cap() {
    let line = format_va_translate_miss_trace("CreateConstantBufferView", "unmapped_va");
    assert_eq!(
        line,
        "[nyxia-d3d12] va_translate_miss op=CreateConstantBufferView reason=unmapped_va"
    );
    let with_span =
        format_va_translate_miss_trace_with_span("IASetVertexBuffers", "import_overlap", 4096);
    assert_eq!(
        with_span,
        "[nyxia-d3d12] va_translate_miss op=IASetVertexBuffers reason=import_overlap span=4096"
    );
    for reason in [
        "zero_va",
        "no_query",
        "unmapped_va",
        "uncommitted",
        "unreadable",
        "no_pinner",
        "no_import_align",
        "unaligned",
        "pin_failed",
        "import_failed",
        "import_overlap",
        "import_unsupported",
    ] {
        let formatted = format_va_translate_miss_trace("CreateConstantBufferView", reason);
        assert!(
            formatted.ends_with(&format!("reason={reason}")),
            "unexpected miss trace line: {formatted}"
        );
        assert!(
            !formatted.contains("0x"),
            "unexpected address token: {formatted}"
        );
        assert!(
            !formatted.contains('\\'),
            "unexpected path separator: {formatted}"
        );
        assert!(
            !formatted.contains('/'),
            "unexpected path separator: {formatted}"
        );
    }

    let cap = AtomicU32::new(0);
    for _ in 0..VA_TRANSLATE_MISS_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &cap,
            VA_TRANSLATE_MISS_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &cap,
        VA_TRANSLATE_MISS_TRACE_CAP
    ));
    assert_eq!(cap.load(Ordering::Relaxed), VA_TRANSLATE_MISS_TRACE_CAP);

    // Disabled emitters must be safe zero-work no-ops.
    trace_va_translate_miss("SetRootDescriptor", "zero_va");
    trace_va_translate_miss_with_span("IASetVertexBuffers", "zero_va", 64);
}

#[test]
fn cmdlist_draw_diag_formatter_cap_and_privacy() {
    let instanced = DrawDiagInfo {
        kind: "instanced",
        ordinal: 1,
        count: 3,
        instance_count: 1,
        first: 0,
        base_vertex: 0,
        has_pipeline: true,
        has_root_sig: true,
        rtv_count: 1,
        has_dsv: false,
        vb_slot_mask: 0x0,
        has_ib: false,
        viewport_count: 1,
        scissor_count: 1,
        root_constants_count: 1,
        root_descriptors_count: 2,
        root_tables_count: 3,
        first_rtv_dims: Some((1920, 1080)),
        cull: "back",
        front_ccw: true,
        depth_test: true,
        stencil_test: true,
        stencil_ref: 7,
        blend0: true,
        wmask0: 0x7,
        int_vfmt: true,
        raw_topo: 4,
        vp0: Some((10, 20, 1920, 1080)),
        sc0: Some((0, 0, 1920, 1080)),
        rtv0_tex_id: Some(42),
    };
    let inst_line = format_cmdlist_draw_diag(&instanced);
    assert_eq!(
        inst_line,
        "[nyxia-d3d12] cmdlist_draw ordinal=1 kind=instanced count=3 instances=1 first=0 base_vertex=0 pso=true root_sig=true rtvs=1 dsv=false vbs=0x0 ib=false vp=1 sc=1 roots={const=1,desc=2,tbl=3} cull=back front_ccw=true depth_test=true stencil_test=true stencil_ref=7 blend0=true wmask0=0x7 int_vfmt=true raw_topo=4 rtv0=1920x1080 vp0=10,20,1920x1080 sc0=0,0,1920x1080 rtv0_tex=42"
    );

    let indexed = DrawDiagInfo {
        kind: "indexed",
        ordinal: 42,
        count: 36,
        instance_count: 4,
        first: 12,
        base_vertex: -5,
        has_pipeline: false,
        has_root_sig: false,
        rtv_count: 0,
        has_dsv: true,
        vb_slot_mask: 0x5,
        has_ib: true,
        viewport_count: 0,
        scissor_count: 2,
        root_constants_count: 0,
        root_descriptors_count: 0,
        root_tables_count: 0,
        first_rtv_dims: None,
        cull: "none",
        front_ccw: false,
        depth_test: false,
        stencil_test: false,
        stencil_ref: 0,
        blend0: false,
        wmask0: 0x0,
        int_vfmt: false,
        raw_topo: 17,
        vp0: None,
        sc0: None,
        rtv0_tex_id: None,
    };
    let idx_line = format_cmdlist_draw_diag(&indexed);
    assert_eq!(
        idx_line,
        "[nyxia-d3d12] cmdlist_draw ordinal=42 kind=indexed count=36 instances=4 first=12 base_vertex=-5 pso=false root_sig=false rtvs=0 dsv=true vbs=0x5 ib=true vp=0 sc=2 roots={const=0,desc=0,tbl=0} cull=none front_ccw=false depth_test=false stencil_test=false stencil_ref=0 blend0=false wmask0=0x0 int_vfmt=false raw_topo=17"
    );

    for line in [&inst_line, &idx_line] {
        assert!(!line.contains('\\'), "unexpected path separator: {line}");
        assert!(!line.contains('/'), "unexpected path separator: {line}");
        assert!(
            line.split_whitespace().all(|tok| {
                tok.starts_with("vbs=0x") || tok.starts_with("wmask0=0x") || !tok.starts_with("0x")
            }),
            "only bitmasks may use hex prefix: {line}"
        );
        assert!(
            line.split_whitespace()
                .filter(|tok| tok.contains("=0x"))
                .all(|tok| tok.starts_with("vbs=0x") || tok.starts_with("wmask0=0x")),
            "only vbs/wmask0 bitmasks may use =0x prefix: {line}"
        );
    }

    // Verify emitter stops emitting after MAX_CMDLIST_DRAW_DIAG_LINES (64) in initial window.
    let counter = AtomicU32::new(0);
    let mut emitted = Vec::new();
    for i in 0..(MAX_CMDLIST_DRAW_DIAG_LINES + 16) {
        let mut info = instanced;
        info.ordinal = (i + 1) as u64;
        emit_cmdlist_draw_diag_with(&counter, &info, |line| emitted.push(line));
    }
    assert_eq!(emitted.len(), MAX_CMDLIST_DRAW_DIAG_LINES);
    assert_eq!(
        counter.load(Ordering::Relaxed),
        MAX_CMDLIST_DRAW_DIAG_LINES as u32
    );
    assert!(emitted[0].contains("ordinal=1 "));
    assert!(emitted[MAX_CMDLIST_DRAW_DIAG_LINES - 1].contains("ordinal=64 "));

    // Verify steady-state sample windows (1000..=1016, 5000..=5016, 15000..=15016) emit while
    // all surrounding ordinals are skipped.
    let steady_counter = AtomicU32::new(0);
    let mut steady_emitted = Vec::new();
    for ordinal in [
        0u64, 1, 64, 65, 999, 1000, 1008, 1016, 1017, 4999, 5000, 5016, 5017, 14999, 15000, 15016,
        15017, 50000,
    ] {
        let mut info = instanced;
        info.ordinal = ordinal;
        emit_cmdlist_draw_diag_with(&steady_counter, &info, |line| steady_emitted.push(line));
    }
    let got_ordinals: Vec<u64> = steady_emitted
        .iter()
        .map(|line| {
            line.split_whitespace()
                .find_map(|tok| tok.strip_prefix("ordinal="))
                .expect("ordinal token")
                .parse::<u64>()
                .expect("ordinal u64")
        })
        .collect();
    assert_eq!(
        got_ordinals,
        vec![0, 1, 64, 1000, 1008, 1016, 5000, 5016, 15000, 15016]
    );

    // Full sweep across all windows matches exact total budget (64 + 3 * 17 = 115).
    let full_counter = AtomicU32::new(0);
    let mut full_count = 0usize;
    for ordinal in 1u64..=16_000 {
        let mut info = instanced;
        info.ordinal = ordinal;
        emit_cmdlist_draw_diag_with(&full_counter, &info, |_| full_count += 1);
    }
    assert_eq!(full_count, MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES as usize);
    assert_eq!(
        full_counter.load(Ordering::Relaxed),
        MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES
    );

    // Disabled emitter must be a safe zero-work no-op.
    trace_cmdlist_draw_diag(&indexed);

    // cmdlist_topo_fallback: format + cap 32.
    let topo_counter = AtomicU32::new(0);
    let mut topo_emitted = Vec::new();
    for _ in 0..(MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES + 5) {
        emit_cmdlist_topo_fallback_with(&topo_counter, 17, "no_readable_vb", |l| {
            topo_emitted.push(l);
        });
    }
    assert_eq!(
        topo_emitted.len(),
        MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES as usize
    );
    assert_eq!(
        topo_emitted[0],
        "[nyxia-d3d12] cmdlist_topo_fallback topo=17 reason=no_readable_vb"
    );
    trace_cmdlist_topo_fallback(17, "no_readable_vb");

    // xbox_uma_tex_flush: format + cap 32.
    let uma_counter = AtomicU32::new(0);
    let mut uma_emitted = Vec::new();
    for _ in 0..(MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES + 5) {
        emit_xbox_uma_tex_flush_with(&uma_counter, 99, 64, 32, 28, 8192, true, |l| {
            uma_emitted.push(l);
        });
    }
    assert_eq!(
        uma_emitted.len(),
        MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES as usize
    );
    assert_eq!(
        uma_emitted[0],
        "[nyxia-d3d12] xbox_uma_tex_flush tex_id=99 dims=64x32 fmt=28 bytes=8192 inline=true"
    );
    trace_xbox_uma_tex_flush(99, 64, 32, 28, 8192, true);
}

#[test]
fn cmdlist_dispatch_diag_and_uma_overlap_fallback_trace() {
    let info = DispatchDiagInfo {
        ordinal: 1,
        x: 8,
        y: 4,
        z: 2,
        has_pipeline: true,
        has_root_sig: true,
        root_constants_count: 1,
        root_descriptors_count: 2,
        root_tables_count: 3,
    };
    let line = format_cmdlist_dispatch_diag(&info);
    assert_eq!(
        line,
        "[nyxia-d3d12] cmdlist_dispatch ordinal=1 x=8 y=4 z=2 pso=true root_sig=true roots={const=1,desc=2,tbl=3}"
    );
    assert!(!line.contains('\\') && !line.contains('/'));
    assert!(!line.contains("0x"));

    // Verify exact window predicate: 1..=16, 500..=508, 1500..=1508.
    let counter = AtomicU32::new(0);
    let mut emitted = Vec::new();
    for ordinal in [
        1u64, 16, 17, 499, 500, 504, 508, 509, 1499, 1500, 1508, 1509, 2000,
    ] {
        let mut d = info;
        d.ordinal = ordinal;
        emit_cmdlist_dispatch_diag_with(&counter, &d, |l| emitted.push(l));
    }
    let got: Vec<u64> = emitted
        .iter()
        .map(|l| {
            l.split_whitespace()
                .find_map(|tok| tok.strip_prefix("ordinal="))
                .expect("ordinal token")
                .parse::<u64>()
                .expect("ordinal u64")
        })
        .collect();
    assert_eq!(got, vec![1, 16, 500, 504, 508, 1500, 1508]);

    // Full sweep across all windows matches exact total budget (16 + 2 * 9 = 34).
    let full_counter = AtomicU32::new(0);
    let mut full_count = 0usize;
    for ordinal in 1u64..=2000 {
        let mut d = info;
        d.ordinal = ordinal;
        emit_cmdlist_dispatch_diag_with(&full_counter, &d, |_| full_count += 1);
    }
    assert_eq!(full_count, MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES as usize);
    assert_eq!(
        full_counter.load(Ordering::Relaxed),
        MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES
    );

    let fb_line = format_uma_overlap_fallback_trace(1_179_648);
    assert_eq!(fb_line, "[nyxia-d3d12] uma_overlap_fallback span=1179648");
    assert!(!fb_line.contains('\\') && !fb_line.contains('/') && !fb_line.contains("0x"));

    // Disabled emitters must be safe zero-work no-ops.
    trace_cmdlist_dispatch_diag(&info);
    trace_uma_overlap_fallback(4096);
}

#[test]
fn sampled_ordinal_and_present_readback_trace_helpers() {
    // clear_rt_color: 0..8, 500..=508, 2000..=2008.
    let clear_ord = AtomicU64::new(0);
    let mut clear_hits = Vec::new();
    for i in 0..=2020u64 {
        if take_sampled_trace_ordinal(
            &clear_ord,
            u64::from(CMDLIST_CLEAR_RT_COLOR_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS,
            CMDLIST_RT_MAX_SAMPLE_ORDINAL,
        ) {
            clear_hits.push(i);
        }
    }
    let mut expected_clear: Vec<u64> = (0..8).collect();
    expected_clear.extend(500..=508);
    expected_clear.extend(2000..=2008);
    assert_eq!(clear_hits, expected_clear);
    assert_eq!(
        clear_ord.load(Ordering::Relaxed),
        CMDLIST_RT_MAX_SAMPLE_ORDINAL + 1
    );

    // rt_event: 0..16, 500..=508, 2000..=2008.
    assert!(should_trace_sampled_ordinal(
        15,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(!should_trace_sampled_ordinal(
        16,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(should_trace_sampled_ordinal(
        500,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(should_trace_sampled_ordinal(
        508,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(!should_trace_sampled_ordinal(
        509,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(should_trace_sampled_ordinal(
        2000,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(should_trace_sampled_ordinal(
        2008,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));
    assert!(!should_trace_sampled_ordinal(
        2009,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS
    ));

    // present_readback sample frames, channel maxima, and privacy format.
    for frame in [0u64, 100, 500, 1000, 2000] {
        assert!(should_trace_present_readback_frame(frame));
    }
    for frame in [1u64, 99, 101, 499, 501, 999, 1001, 1999, 2001] {
        assert!(!should_trace_present_readback_frame(frame));
    }
    assert_eq!(rgba8_max_channels(&[]), (0, 0));
    assert_eq!(
        rgba8_max_channels(&[10, 20, 30, 40, 200, 5, 1, 128]),
        (200, 128)
    );
    assert_eq!(rgba8_max_channels(&[0, 0, 0, 255, 255, 254, 253]), (0, 255));
    assert_eq!(
        rgba8_max_channels(&[255, 0, 0, 255, 1, 2, 3, 4]),
        (255, 255)
    );

    let sample_line = format_present_readback_sample_trace(500, 1920, 1080, 12, 255);
    assert_eq!(
        sample_line,
        "[nyxia-d3d12] present_readback frame=500 dims=1920x1080 max_rgb=12 max_alpha=255"
    );
    let meta_line = format_present_readback_sample_trace_with_meta(
        100,
        1280,
        720,
        240,
        255,
        Some(9),
        Some("RenderTarget"),
    );
    assert_eq!(
        meta_line,
        "[nyxia-d3d12] present_readback frame=100 dims=1280x720 max_rgb=240 max_alpha=255 tex_id=9 state=RenderTarget"
    );
    for line in [&sample_line, &meta_line] {
        assert!(
            line.split_whitespace()
                .all(|tok| !tok.starts_with("0x") && !tok.contains("=0x")),
            "unexpected address token: {line}"
        );
        assert!(!line.contains('\\'));
        assert!(!line.contains('/'));
    }
    assert_eq!(
        opaque_texture_id(gantry_host_api::TextureId::new(7, 2)),
        (2u64 << 32) | 7u64
    );

    // Disabled emitters must be safe zero-work no-ops.
    trace_present_readback_sample(0, 1, 1, &[255, 128, 64, 255]);
    trace_present_readback_sample_with_meta(
        0,
        1,
        1,
        &[255, 128, 64, 255],
        Some(9),
        Some("RenderTarget"),
    );
}

#[test]
fn format_pso_slow_compile_trace_formats_subgroup_and_counters_without_leaks() {
    let with_subgroup =
        format_pso_slow_compile_trace(7, PsoTraceStage::Compute, 750_000, 12_345, Some(64), false);
    assert_eq!(
        with_subgroup,
        "[nyxia-d3d12] pso_slow_compile ordinal=7 stage=compute compile_us=750000 spirv_words=12345 subgroup=64 cache_hit=false"
    );
    assert!(!with_subgroup.contains('\n') && !with_subgroup.contains('\r'));
    assert!(!with_subgroup.contains("0x"));

    let without_subgroup =
        format_pso_slow_compile_trace(8, PsoTraceStage::Compute, 120, 70_000, None, true);
    assert_eq!(
        without_subgroup,
        "[nyxia-d3d12] pso_slow_compile ordinal=8 stage=compute compile_us=120 spirv_words=70000 subgroup=none cache_hit=true"
    );
    assert_eq!(PSO_SLOW_COMPILE_THRESHOLD_US, 500_000);
    assert_eq!(PSO_SLOW_COMPILE_THRESHOLD_WORDS, 65_536);

    // Disabled emitter must be a safe zero-work no-op.
    trace_pso_slow_compile(1, PsoTraceStage::Compute, 999_999, 99_999, Some(64), false);
}

#[test]
fn format_pso_spirv_budget_exceeded_trace_and_cap() {
    let compute =
        format_pso_spirv_budget_exceeded_trace(12, PsoTraceStage::Compute, 1_000_005, 1_000_000);
    assert_eq!(
        compute,
        "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal=12 stage=compute words=1000005 limit=1000000"
    );
    let vertex = format_pso_spirv_budget_exceeded_trace(13, PsoTraceStage::Vertex, 9, 8);
    assert_eq!(
        vertex,
        "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal=13 stage=vertex words=9 limit=8"
    );
    let pixel = format_pso_spirv_budget_exceeded_trace(14, PsoTraceStage::Pixel, 10, 8);
    assert_eq!(
        pixel,
        "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal=14 stage=pixel words=10 limit=8"
    );
    for line in [&compute, &vertex, &pixel] {
        assert!(!line.contains('\n') && !line.contains('\r'));
        assert!(!line.contains("0x"));
    }

    let cap = AtomicU32::new(0);
    for _ in 0..PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &cap,
            PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &cap,
        PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP
    ));
    assert_eq!(
        cap.load(Ordering::Relaxed),
        PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP
    );

    // Disabled emitter must be a safe zero-work no-op.
    trace_pso_spirv_budget_exceeded(1, PsoTraceStage::Compute, 999, 100);
}

#[test]
fn format_create_root_signature_failure_formats_sanitized_summary_and_truncates() {
    use gantry_host_api::descriptor::SamplerDesc;
    use gantry_host_api::pipeline::{StaticSampler, TableRange};

    // Without decoded root signature: detail is sanitized to bounded ASCII printable.
    let decode_line = format_create_root_signature_failure(
        "decode",
        E_INVALIDARG,
        "  bad\nline\r\twith\u{2026}non_ascii  ",
        None,
    );
    assert_eq!(
        decode_line,
        "[nyxia-d3d12] create_root_signature_error stage=decode hr=0x80070057 (E_INVALIDARG) err=bad line with non_ascii"
    );
    assert!(!decode_line.contains('\n') && !decode_line.contains('\r'));
    assert!(decode_line.is_ascii());

    // Overlong detail is bounded.
    let huge = "x".repeat(MAX_ROOT_SIG_ERROR_DETAIL_LEN + 50);
    let bounded = format_create_root_signature_failure("arg", E_INVALIDARG, &huge, None);
    let err_part = bounded.split(" err=").nth(1).expect("err token present");
    assert_eq!(err_part.len(), MAX_ROOT_SIG_ERROR_DETAIL_LEN);

    // Empty/whitespace detail collapses to "none".
    let empty = format_create_root_signature_failure("arg", E_INVALIDARG, " \n\t ", None);
    assert!(empty.ends_with(" err=none"), "unexpected line: {empty}");

    // With decoded root signature covering all parameter kinds and truncation (> 16 params).
    let mut params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParamMeta::Cbv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 1,
        },
        RootParamMeta::Uav {
            shader_register: 2,
            register_space: 0,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::ConstantBufferView, 2),
                TableRange::new(DescriptorKind::ShaderResourceView, 4),
                TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                TableRange::new(DescriptorKind::Sampler, 3),
            ],
        },
        RootParamMeta::ResourceHeap,
        RootParamMeta::SamplerHeap,
    ];
    // Add 11 more params so total is 18 (16 shown + ",+2").
    for i in 0..11u32 {
        params.push(RootParamMeta::Srv {
            shader_register: 10 + i,
            register_space: 0,
        });
    }
    let nyrs = NyrsRootSignature {
        parameters: params,
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    };
    let host_line = format_create_root_signature_failure(
        "host",
        E_FAIL,
        "overlapping root parameter",
        Some(&nyrs),
    );
    assert!(
        host_line.starts_with(
            "[nyxia-d3d12] create_root_signature_error stage=host hr=0x80004005 (E_FAIL) err=overlapping root parameter params=18 const_dwords=4 root_descs=14 tables=1 ranges=4 heaps=2 static_samplers=1 layout=[const(b0,s0,4),cbv(b1,s0),srv(t0,s1),uav(u2,s0),tbl(r0,s0,[cbv:2,srv:4,uav:1,smp:3]),res_heap,smp_heap,"
        ),
        "unexpected host line: {host_line}"
    );
    assert!(
        host_line.ends_with(",+2]"),
        "unexpected truncation: {host_line}"
    );
    assert!(!host_line.contains('\n') && !host_line.contains('\r'));
    assert!(host_line.is_ascii());
    // Only the formatted HRESULT should carry a hex prefix (zero raw pointers).
    assert_eq!(
        host_line.matches("0x").count(),
        1,
        "unexpected hex token: {host_line}"
    );

    // Table range truncation (> 8 ranges).
    let many_ranges: Vec<TableRange> = (0..10u32)
        .map(|_| TableRange::new(DescriptorKind::ShaderResourceView, 1))
        .collect();
    let table_nyrs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 3,
            register_space: 2,
            ranges: many_ranges,
        }],
        static_samplers: Vec::new(),
    };
    let table_line =
        format_create_root_signature_failure("com", E_FAIL, "com_err", Some(&table_nyrs));
    assert!(
        table_line
            .ends_with("layout=[tbl(r3,s2,[srv:1,srv:1,srv:1,srv:1,srv:1,srv:1,srv:1,srv:1,+2])]"),
        "unexpected table truncation: {table_line}"
    );

    let cap = AtomicU32::new(0);
    for _ in 0..CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &cap,
            CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &cap,
        CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP
    ));
    assert_eq!(
        cap.load(Ordering::Relaxed),
        CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP
    );

    // Disabled emitter must be a safe zero-work no-op.
    trace_create_root_signature_failure("host", E_FAIL, "ignored", Some(&nyrs));
}

#[test]
fn format_create_resource_failure_covers_all_fields_and_omits_raw_addresses() {
    use gantry_host_api::GpuError;
    use gantry_host_api::resource::MemoryClass;

    let rd = D3D12_RESOURCE_DESC {
        dimension: 3,
        alignment: 0x10000,
        width: 512,
        height: 256,
        depth_or_array_size: 4,
        mip_levels: 3,
        format: 28,
        sample_desc: crate::types::DXGI_SAMPLE_DESC {
            count: 4,
            quality: 2,
        },
        layout: 0,
        flags: 0x5,
    };
    let hp = D3D12_HEAP_PROPERTIES {
        ty: 1,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };

    let committed_diag = CreateResourceFailureDiag {
        method: "CreateCommittedResource3",
        slot: 76,
        stage: "host_create_texture_failed",
        hr: E_OUTOFMEMORY,
        desc: Some(rd),
        initial: Some(ResourceInitialSpecDiag::Layout(3)),
        clear_present: true,
        protected_present: false,
        castable_formats: 2,
        heap: Some(ResourceHeapDiag::Committed {
            props: hp,
            flags: 0x40,
        }),
        footprint_bytes: Some(1_048_576),
        alloc_align: Some(65_536),
        memory_class: Some(MemoryClass::Device),
        host_error: Some(GpuError::InvalidArgument("bad \"extent\"\nnext")),
    };
    let committed_line = format_create_resource_failure(&committed_diag);
    assert_eq!(
        committed_line,
        "[nyxia-d3d12] create_resource_error method=CreateCommittedResource3 slot=76 stage=host_create_texture_failed hr=0x8007000e (E_OUTOFMEMORY) desc={dim=3, width=512, height=256, depthOrArray=4, mips=3, format=28, sampleCount=4, sampleQuality=2, layout=0, flags=0x5, align=0x10000} initialLayout=3 clear=present protected=null castableFormats=2 heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1, heapFlags=0x40} footprintBytes=1048576 allocAlign=65536 memoryClass=Device hostError=InvalidArgument(\"bad 'extent' next\")"
    );

    let placed_diag = CreateResourceFailureDiag {
        method: "CreatePlacedResource2",
        slot: 77,
        stage: "heap_offset_invalid",
        hr: E_INVALIDARG,
        desc: Some(rd),
        initial: Some(ResourceInitialSpecDiag::State(0x8)),
        clear_present: false,
        protected_present: false,
        castable_formats: 0,
        heap: Some(ResourceHeapDiag::Placed {
            heap_type: 1,
            heap_flags: 0x40,
            heap_size: 0x20_0000,
            heap_offset: 0x1_0000,
            memory_class: MemoryClass::Device,
        }),
        footprint_bytes: Some(0x10_0000),
        alloc_align: Some(0x1_0000),
        memory_class: Some(MemoryClass::Device),
        host_error: Some(GpuError::Unsupported("placed aliasing")),
    };
    let placed_line = format_create_resource_failure(&placed_diag);
    assert!(placed_line.contains("initialState=0x8"), "{placed_line}");
    assert!(
        placed_line.contains(
            "heap={heapType=1, heapFlags=0x40, heapSize=0x200000, heapOffset=0x10000, memoryClass=Device}"
        ),
        "{placed_line}"
    );
    assert!(
        placed_line.contains("hostError=Unsupported(\"placed aliasing\")"),
        "{placed_line}"
    );

    let xbox_diag = CreateResourceFailureDiag {
        method: "XboxCreatePlacedResourceX",
        slot: 133,
        stage: "host_map_failed",
        hr: E_FAIL,
        desc: Some(rd),
        initial: Some(ResourceInitialSpecDiag::Layout(0)),
        clear_present: false,
        protected_present: false,
        castable_formats: 0,
        heap: Some(ResourceHeapDiag::XboxPlacedX {
            memory_class: MemoryClass::Upload,
            location_present: true,
        }),
        footprint_bytes: None,
        alloc_align: None,
        memory_class: Some(MemoryClass::Upload),
        host_error: Some(GpuError::DeviceLost),
    };
    let xbox_line = format_create_resource_failure(&xbox_diag);
    assert!(
        xbox_line.contains("heap={memoryClass=Upload, locationPresent=true}"),
        "{xbox_line}"
    );
    assert!(xbox_line.contains("hostError=DeviceLost"), "{xbox_line}");
    assert!(!xbox_line.contains("this="), "{xbox_line}");
    assert!(!xbox_line.contains("location=0x"), "{xbox_line}");

    // Verify all fixed GpuError variants format cleanly.
    assert_eq!(
        format_gpu_error_summary(GpuError::OutOfMemory),
        "OutOfMemory"
    );
    assert_eq!(
        format_gpu_error_summary(GpuError::InvalidHandle),
        "InvalidHandle"
    );
    assert_eq!(format_gpu_error_summary(GpuError::OutOfRange), "OutOfRange");
    assert_eq!(format_gpu_error_summary(GpuError::Timeout), "Timeout");
    assert_eq!(
        format_gpu_error_summary(GpuError::SurfaceLost),
        "SurfaceLost"
    );
    assert_eq!(format_gpu_error_summary(GpuError::OutOfDate), "OutOfDate");
}

#[test]
fn create_resource_error_trace_budget_and_disabled_noop() {
    assert_eq!(CREATE_RESOURCE_ERROR_TRACE_CAP, 256);
    let cap = AtomicU32::new(0);
    for _ in 0..CREATE_RESOURCE_ERROR_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &cap,
            CREATE_RESOURCE_ERROR_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &cap,
        CREATE_RESOURCE_ERROR_TRACE_CAP
    ));
    assert_eq!(cap.load(Ordering::Relaxed), CREATE_RESOURCE_ERROR_TRACE_CAP);

    let success = CreateResourceFailureDiag::new("CreateCommittedResource", 27, "ok", S_OK);
    let probe = CreateResourceFailureDiag::new("CreateReservedResource2", 78, "probe", S_FALSE);
    let failure =
        CreateResourceFailureDiag::new("CreateReservedResource", 30, "stub_notimpl", E_NOTIMPL);
    let (_, captured) = with_captured_create_resource_failures(|| {
        trace_create_resource_failure(&success);
        trace_create_resource_failure(&probe);
        trace_create_resource_failure(&failure);
    });
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].stage, "stub_notimpl");
    assert_eq!(captured[0].slot, 30);
}

#[test]
fn depth_uav_view_formatter_privacy_and_fields() {
    let diag = DepthUavViewDiag {
        slot: 18,
        method: "CreateShaderResourceView",
        res_dxgi_fmt: DXGI_FORMAT_R16_TYPELESS,
        res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        res_width: 1280,
        res_height: 720,
        res_depth_or_array: 1,
        res_mips: 4,
        view_dim: 4,
        view_dxgi_fmt: 56, // R16_UNORM
        resolved_fmt: "R16Unorm",
        base_mip: 1,
        mip_count: 3,
        base_layer: 0,
        layer_count: 1,
        status: "ok",
        backing: None,
    };
    let line = format_depth_uav_view(&diag);
    assert_eq!(
        line,
        "[nyxia-d3d12] depth_uav_view slot=18 method=CreateShaderResourceView res_dxgi_fmt=53 res_flags=6 res_dims=1280x720x1 mips=4 view_dim=4 view_dxgi_fmt=56 resolved_fmt=R16Unorm base_mip=1 mip_count=3 base_layer=0 layer_count=1 status=ok"
    );
    // Check no hex address prefix (`0x` not preceded by a dimension digit like `1280x720`).
    let has_hex_prefix = line
        .match_indices("0x")
        .any(|(i, _)| i == 0 || !line.as_bytes()[i - 1].is_ascii_digit());
    assert!(!has_hex_prefix, "{line}");
    assert!(!line.contains("this="), "{line}");
    assert!(!line.contains("dest="), "{line}");
    assert!(!line.contains("va="), "{line}");
    assert!(!line.contains("counterVa="), "{line}");
}

#[test]
fn depth_uav_sync_formatter_privacy_and_fields() {
    let transition = DepthUavSyncDiag {
        op: "ResourceBarrierTransition",
        res_dxgi_fmt: DXGI_FORMAT_R32_TYPELESS,
        res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        before: resource_state_name(ResourceState::DepthStencilWrite),
        after: resource_state_name(ResourceState::UnorderedAccess),
        before_raw: 0x10,
        after_raw: 0x8,
        sync_dir: classify_depth_uav_sync_dir(
            ResourceState::DepthStencilWrite,
            ResourceState::UnorderedAccess,
        ),
    };
    let t_line = format_depth_uav_sync_op(&transition);
    assert_eq!(
        t_line,
        "[nyxia-d3d12] depth_uav_sync op=ResourceBarrierTransition res_dxgi_fmt=39 res_flags=6 subresource=all before=DepthStencilWrite after=UnorderedAccess before_raw=16 after_raw=8 sync_dir=depth_to_uav"
    );
    assert!(!t_line.contains("0x"), "{t_line}");
    assert!(!t_line.contains("this="), "{t_line}");

    let clear = DepthUavSyncDiag {
        op: "ClearDepthStencilView",
        res_dxgi_fmt: DXGI_FORMAT_R16_TYPELESS,
        res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        subresource: 2,
        before: "DepthStencilWrite",
        after: "DepthStencilWrite",
        before_raw: 1,
        after_raw: 0,
        sync_dir: "clear_dsv",
    };
    let c_line = format_depth_uav_sync_op(&clear);
    assert!(c_line.contains("subresource=2"), "{c_line}");
    assert!(c_line.contains("sync_dir=clear_dsv"), "{c_line}");
    assert!(!c_line.contains("0x"), "{c_line}");
}

#[test]
fn depth_uav_predicates_and_sync_dir() {
    assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_R16_TYPELESS));
    assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_R32_TYPELESS));
    assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_R24G8_TYPELESS));
    assert!(is_typeless_or_depth_dxgi_format(
        DXGI_FORMAT_R32G8X24_TYPELESS
    ));
    assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_D16_UNORM));
    assert!(is_typeless_or_depth_dxgi_format(
        DXGI_FORMAT_D24_UNORM_S8_UINT
    ));
    assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_D32_FLOAT));
    assert!(is_typeless_or_depth_dxgi_format(
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT
    ));
    assert!(is_typeless_or_depth_dxgi_format(
        DXGI_FORMAT_D16_UNORM_S8_UINT
    ));
    assert!(is_typeless_or_depth_dxgi_format(
        DXGI_FORMAT_R16_UNORM_X8_TYPELESS
    ));
    assert!(is_typeless_or_depth_dxgi_format(
        DXGI_FORMAT_X16_TYPELESS_G8_UINT
    ));
    assert!(!is_typeless_or_depth_dxgi_format(28)); // R8G8B8A8_UNORM

    assert!(is_depth_or_typeless_texture(DXGI_FORMAT_R16_TYPELESS, 0));
    assert!(is_depth_or_typeless_texture(
        28,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    ));
    assert!(!is_depth_or_typeless_texture(
        28,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    ));

    assert!(is_depth_uav_sync_target(
        DXGI_FORMAT_R16_TYPELESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    ));
    assert!(is_depth_uav_sync_target(
        28,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    ));
    assert!(!is_depth_uav_sync_target(
        DXGI_FORMAT_R16_TYPELESS,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    ));
    assert!(!is_depth_uav_sync_target(
        28,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    ));

    // Pure-depth resources emit for depth-state transitions; UAV-only color resources do not.
    assert!(should_trace_depth_uav_transition(
        DXGI_FORMAT_R32_TYPELESS,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ResourceState::DepthStencilWrite,
        ResourceState::ShaderResource
    ));
    assert!(should_trace_depth_uav_transition(
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ResourceState::Common,
        ResourceState::DepthStencilWrite
    ));
    assert!(!should_trace_depth_uav_transition(
        DXGI_FORMAT_R32_TYPELESS,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ResourceState::Common,
        ResourceState::ShaderResource
    ));
    assert!(!should_trace_depth_uav_transition(
        28,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ResourceState::UnorderedAccess,
        ResourceState::ShaderResource
    ));

    assert_eq!(
        classify_depth_uav_sync_dir(
            ResourceState::UnorderedAccess,
            ResourceState::DepthStencilRead
        ),
        "uav_to_depth"
    );
    assert_eq!(
        classify_depth_uav_sync_dir(
            ResourceState::DepthStencilWrite,
            ResourceState::ShaderResource
        ),
        "depth_to_srv"
    );
    assert_eq!(
        classify_depth_uav_sync_dir(
            ResourceState::UnorderedAccess,
            ResourceState::UnorderedAccess
        ),
        "uav_barrier"
    );
}

#[test]
fn depth_uav_trace_caps_independent_and_disabled_noop() {
    assert_eq!(DEPTH_UAV_VIEW_TRACE_CAP, 256);
    assert_eq!(DEPTH_UAV_VIEW_ERROR_TRACE_CAP, 256);
    assert_eq!(DEPTH_UAV_SYNC_TRACE_CAP, 256);

    let view_ok_cap = AtomicU32::new(0);
    let view_err_cap = AtomicU32::new(0);
    let sync_cap = AtomicU32::new(0);
    let other_cap = AtomicU32::new(0);

    for _ in 0..64 {
        assert!(take_saturating_trace_budget(&other_cap, 64));
    }
    assert!(!take_saturating_trace_budget(&other_cap, 64));

    // Exhausting the 256-entry ok budget must not silence failed view diagnostics.
    for _ in 0..DEPTH_UAV_VIEW_TRACE_CAP {
        assert!(take_depth_uav_view_budget(
            "ok",
            &view_ok_cap,
            &view_err_cap
        ));
    }
    assert!(!take_depth_uav_view_budget(
        "ok",
        &view_ok_cap,
        &view_err_cap
    ));
    assert_eq!(
        view_ok_cap.load(Ordering::Relaxed),
        DEPTH_UAV_VIEW_TRACE_CAP
    );
    for _ in 0..DEPTH_UAV_VIEW_ERROR_TRACE_CAP {
        assert!(take_depth_uav_view_budget(
            "unsupported_format",
            &view_ok_cap,
            &view_err_cap
        ));
    }
    assert!(!take_depth_uav_view_budget(
        "host_view_failed",
        &view_ok_cap,
        &view_err_cap
    ));
    assert_eq!(
        view_err_cap.load(Ordering::Relaxed),
        DEPTH_UAV_VIEW_ERROR_TRACE_CAP
    );

    for _ in 0..DEPTH_UAV_SYNC_TRACE_CAP {
        assert!(take_saturating_trace_budget(
            &sync_cap,
            DEPTH_UAV_SYNC_TRACE_CAP
        ));
    }
    assert!(!take_saturating_trace_budget(
        &sync_cap,
        DEPTH_UAV_SYNC_TRACE_CAP
    ));
    assert_eq!(sync_cap.load(Ordering::Relaxed), DEPTH_UAV_SYNC_TRACE_CAP);

    let sample_view = DepthUavViewDiag {
        slot: 21,
        method: "CreateDepthStencilView",
        res_dxgi_fmt: DXGI_FORMAT_R32_TYPELESS,
        res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        res_width: 64,
        res_height: 64,
        res_depth_or_array: 1,
        res_mips: 1,
        view_dim: 3,
        view_dxgi_fmt: DXGI_FORMAT_D32_FLOAT,
        resolved_fmt: "D32Float",
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        status: "ok",
        backing: None,
    };
    let sample_sync = DepthUavSyncDiag {
        op: "ResourceBarrierUav",
        res_dxgi_fmt: DXGI_FORMAT_R32_TYPELESS,
        res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        before: "UnorderedAccess",
        after: "UnorderedAccess",
        before_raw: 0,
        after_raw: 0,
        sync_dir: "uav_barrier",
    };
    // Smoke-check emitter calls succeed cleanly in default (disabled) test env.
    trace_depth_uav_view(&sample_view);
    trace_depth_uav_sync_op(&sample_sync);
}

#[test]
fn srv_x_inline_meta_and_frame_graph_traces_format_and_cap() {
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: 28,
        view_dimension: 4,
        first_element_or_mip: 0,
        num_elements_or_mips: 2,
        structure_byte_stride: 0,
        flags: 0,
        gpu_virtual_address: 0x3000_0000,
        ..Default::default()
    };
    let meta = XboxCreateSrvXInlineMeta {
        inline: true,
        layout: 1,
        uploaded: 512,
    };
    let with_meta = format_xbox_create_shader_resource_view_x_trace_with_meta(
        std::ptr::null_mut(),
        Some(&srv_desc),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
        "written",
        S_OK,
        Some(meta),
    );
    assert!(with_meta.contains("inline=true"));
    assert!(with_meta.contains("layout=1"));
    assert!(with_meta.contains("uploaded=512"));
    assert!(with_meta.contains("status=written"));

    let without_meta = format_xbox_create_shader_resource_view_x_trace(
        std::ptr::null_mut(),
        Some(&srv_desc),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
        "written",
        S_OK,
    );
    assert!(!without_meta.contains("inline="));
    let none_desc = format_xbox_create_shader_resource_view_x_trace_with_meta(
        std::ptr::null_mut(),
        None,
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
        "skipped-null-desc",
        S_OK,
        Some(meta),
    );
    assert!(none_desc.contains("desc=none"));

    // cmdlist_copy: format + sampled windows 0..16 and 500..=508 (25 total).
    let copy_line = format_cmdlist_copy_trace("CopyTextureRegion", "buf_to_tex", 11, 22, 64, 32, 1);
    assert_eq!(
        copy_line,
        "[nyxia-d3d12] cmdlist_copy op=CopyTextureRegion kind=buf_to_tex src_id=11 dst_id=22 dims=64x32x1"
    );
    let copy_ordinal = AtomicU64::new(0);
    let mut copy_emitted = 0usize;
    for _ in 0..600 {
        emit_cmdlist_copy_trace_with(
            &copy_ordinal,
            "CopyResource",
            "tex_to_tex",
            1,
            2,
            8,
            8,
            1,
            |_| copy_emitted += 1,
        );
    }
    assert_eq!(copy_emitted, 16 + 9);

    // cmdlist_set_pso_null: format + cap 16.
    let pso_null = format_cmdlist_set_pso_null_trace(true);
    let pso_non_live = format_cmdlist_set_pso_null_trace(false);
    assert_eq!(pso_null, "[nyxia-d3d12] cmdlist_set_pso_null reason=null");
    assert_eq!(
        pso_non_live,
        "[nyxia-d3d12] cmdlist_set_pso_null reason=non_live"
    );
    let pso_null_counter = AtomicU32::new(0);
    let mut pso_null_emitted = 0usize;
    for _ in 0..32 {
        emit_cmdlist_set_pso_null_with(&pso_null_counter, true, |_| pso_null_emitted += 1);
    }
    assert_eq!(
        pso_null_emitted,
        MAX_CMDLIST_SET_PSO_NULL_TRACE_LINES as usize
    );

    // pso_host_err_detail: format + cap 32.
    let detail = PsoHostErrDetail {
        ordinal: 7,
        vs_sg: Some(32),
        ps_sg: None,
        rt_formats: &["R8G8B8A8Unorm", "R16G16B16A16Float"],
        dsv_format: Some("D32Float"),
        err: "unsupported",
    };
    let detail_line = format_pso_host_err_detail_trace(&detail);
    assert_eq!(
        detail_line,
        "[nyxia-d3d12] pso_host_err_detail ordinal=7 vs_sg=32 ps_sg=none rts=2:[R8G8B8A8Unorm,R16G16B16A16Float] dsv=D32Float err=unsupported"
    );
    let empty_detail = format_pso_host_err_detail_trace(&PsoHostErrDetail {
        ordinal: 8,
        vs_sg: None,
        ps_sg: Some(64),
        rt_formats: &[],
        dsv_format: None,
        err: "invalid_argument",
    });
    assert_eq!(
        empty_detail,
        "[nyxia-d3d12] pso_host_err_detail ordinal=8 vs_sg=none ps_sg=64 rts=0:[] dsv=none err=invalid_argument"
    );
    let detail_seen = Mutex::new(HashSet::new());
    let mut detail_emitted = 0usize;
    // Repeated identical signatures emit only once and never starve distinct ones.
    for _ in 0..48 {
        emit_pso_host_err_detail_with(&detail_seen, &detail, |_| detail_emitted += 1);
    }
    assert_eq!(detail_emitted, 1);
    emit_pso_host_err_detail_with(
        &detail_seen,
        &PsoHostErrDetail {
            ordinal: 8,
            vs_sg: None,
            ps_sg: Some(64),
            rt_formats: &[],
            dsv_format: None,
            err: "invalid_argument",
        },
        |_| detail_emitted += 1,
    );
    assert_eq!(detail_emitted, 2);
    // Distinct signatures cap at MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS (64).
    let cap_seen = Mutex::new(HashSet::new());
    let mut cap_emitted = 0usize;
    for sg in 0..(MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS as u32 + 16) {
        let d = PsoHostErrDetail {
            ordinal: u64::from(sg),
            vs_sg: Some(sg),
            ps_sg: None,
            rt_formats: &["R8G8B8A8Unorm"],
            dsv_format: None,
            err: "unsupported",
        };
        emit_pso_host_err_detail_with(&cap_seen, &d, |_| cap_emitted += 1);
    }
    assert_eq!(cap_emitted, MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS);

    // pso_stream_reject: format + dedup by (reason, subobject_type, mask, hr) + cap 64.
    let r_bounds = PsoStreamRejectDetail {
        slot: 86,
        reason: "unsupported_depth_bounds",
        subobject_type: Some(20),
        mask: 0x100001,
        ds1_bounds: true,
        ib_cut: 0,
        rts_count: 1,
        rejected_topo: None,
        dxil_kind: None,
        hr: E_NOTIMPL,
    };
    let r_bounds_line = format_pso_stream_reject_trace(&r_bounds);
    assert_eq!(
        r_bounds_line,
        "[nyxia-d3d12] pso_stream_reject slot=86 reason=unsupported_depth_bounds subobj=20 mask=0x100001 ds1_bounds=true ib_cut=0 rts=1 hr=0x80004001 (E_NOTIMPL)"
    );
    let r_ib = PsoStreamRejectDetail {
        slot: 47,
        reason: "unsupported_ib_strip_cut",
        subobject_type: Some(9),
        mask: 0x201,
        ds1_bounds: false,
        ib_cut: 2,
        rts_count: 2,
        rejected_topo: None,
        dxil_kind: None,
        hr: E_NOTIMPL,
    };
    let r_ib_line = format_pso_stream_reject_trace(&r_ib);
    assert_eq!(
        r_ib_line,
        "[nyxia-d3d12] pso_stream_reject slot=47 reason=unsupported_ib_strip_cut subobj=9 mask=0x201 ds1_bounds=false ib_cut=2 rts=2 hr=0x80004001 (E_NOTIMPL)"
    );
    let r_unk = PsoStreamRejectDetail {
        slot: 86,
        reason: "unknown_subobject",
        subobject_type: Some(23),
        mask: 0x1,
        ds1_bounds: false,
        ib_cut: 0,
        rts_count: 0,
        rejected_topo: None,
        dxil_kind: None,
        hr: E_INVALIDARG,
    };
    let r_unk_line = format_pso_stream_reject_trace(&r_unk);
    assert_eq!(
        r_unk_line,
        "[nyxia-d3d12] pso_stream_reject slot=86 reason=unknown_subobject subobj=23 mask=0x1 ds1_bounds=false ib_cut=0 rts=0 hr=0x80070057 (E_INVALIDARG)"
    );
    let r_missing_ps = PsoStreamRejectDetail {
        slot: 10,
        reason: "missing_ps",
        subobject_type: None,
        mask: 0,
        ds1_bounds: false,
        ib_cut: 0,
        rts_count: 1,
        rejected_topo: None,
        dxil_kind: None,
        hr: E_INVALIDARG,
    };
    let r_missing_ps_line = format_pso_stream_reject_trace(&r_missing_ps);
    assert_eq!(
        r_missing_ps_line,
        "[nyxia-d3d12] pso_stream_reject slot=10 reason=missing_ps subobj=none mask=0x0 ds1_bounds=false ib_cut=0 rts=1 hr=0x80070057 (E_INVALIDARG)"
    );
    let r_topo_19 = PsoStreamRejectDetail {
        slot: 47,
        reason: "invalid_desc",
        subobject_type: Some(14),
        mask: 0x4000,
        ds1_bounds: false,
        ib_cut: 0,
        rts_count: 0,
        rejected_topo: Some(19),
        dxil_kind: None,
        hr: E_INVALIDARG,
    };
    assert_eq!(
        format_pso_stream_reject_trace(&r_topo_19),
        "[nyxia-d3d12] pso_stream_reject slot=47 reason=invalid_desc subobj=14 mask=0x4000 ds1_bounds=false ib_cut=0 rts=0 hr=0x80070057 (E_INVALIDARG) topo=19"
    );
    let r_dxil_task = PsoStreamRejectDetail {
        slot: 47,
        reason: "unsupported_amp_shader",
        subobject_type: Some(24),
        mask: 0x1000001,
        ds1_bounds: false,
        ib_cut: 0,
        rts_count: 0,
        rejected_topo: None,
        dxil_kind: Some(14),
        hr: E_NOTIMPL,
    };
    assert_eq!(
        format_pso_stream_reject_trace(&r_dxil_task),
        "[nyxia-d3d12] pso_stream_reject slot=47 reason=unsupported_amp_shader subobj=24 mask=0x1000001 ds1_bounds=false ib_cut=0 rts=0 hr=0x80004001 (E_NOTIMPL) dxil_kind=14"
    );
    let r_dxil_none = PsoStreamRejectDetail {
        dxil_kind: None,
        ..r_dxil_task
    };
    assert!(!format_pso_stream_reject_trace(&r_dxil_none).contains("dxil_kind="));
    let r_topo_32 = PsoStreamRejectDetail {
        rejected_topo: Some(32),
        ..r_topo_19
    };
    let reject_seen = Mutex::new(HashSet::new());
    let mut reject_emitted = 0usize;
    for _ in 0..10 {
        emit_pso_stream_reject_with(&reject_seen, &r_bounds, |_| reject_emitted += 1);
    }
    assert_eq!(reject_emitted, 1);
    for d in [&r_ib, &r_unk, &r_missing_ps, &r_topo_19, &r_topo_32] {
        emit_pso_stream_reject_with(&reject_seen, d, |_| reject_emitted += 1);
    }
    assert_eq!(reject_emitted, 6);
    let reject_cap_seen = Mutex::new(HashSet::new());
    let mut reject_cap_emitted = 0usize;
    for mask in 0..(MAX_PSO_STREAM_REJECT_TRACE_SIGS as u32 + 16) {
        let d = PsoStreamRejectDetail {
            slot: 47,
            reason: "unsupported_subobject",
            subobject_type: Some(15),
            mask,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: 0,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_NOTIMPL,
        };
        emit_pso_stream_reject_with(&reject_cap_seen, &d, |_| reject_cap_emitted += 1);
    }
    assert_eq!(reject_cap_emitted, MAX_PSO_STREAM_REJECT_TRACE_SIGS);

    // cmdlist_stub: format + cap 8.
    assert_eq!(
        format_cmdlist_stub_trace("ExecuteBundle"),
        "[nyxia-d3d12] cmdlist_stub op=ExecuteBundle"
    );
    assert_eq!(
        format_cmdlist_stub_trace("SetPredication"),
        "[nyxia-d3d12] cmdlist_stub op=SetPredication"
    );
    let stub_counter = AtomicU32::new(0);
    let mut stub_emitted = 0usize;
    for _ in 0..20 {
        emit_cmdlist_stub_with(&stub_counter, "ExecuteBundle", |_| stub_emitted += 1);
    }
    assert_eq!(stub_emitted, MAX_CMDLIST_STUB_TRACE_LINES as usize);

    // diag_rtv_readback: format check.
    let diag_line = format_diag_rtv_readback_trace(
        500,
        gantry_host_api::TextureId::new(42, 0),
        1280,
        720,
        gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ResourceState::ShaderResource,
        255,
        128,
        42,
    );
    assert_eq!(
        diag_line,
        "[nyxia-d3d12] diag_rtv_readback frame=500 tex_id=42 dims=1280x720 fmt=R8G8B8A8Unorm state=ShaderResource max_rgb=255 max_alpha=128 nonzero_px=42"
    );
    assert!(
        diag_line
            .split_whitespace()
            .all(|tok| !tok.contains("=0x") && !tok.starts_with("0x"))
    );
    assert!(!r_missing_ps_line.contains('\\'));
    assert!(!r_bounds_line.contains('/'));

    // cmdlist_barrier_tex: format + sampled windows 0..16 and 500..=508 (25 total).
    let tex_id = gantry_host_api::TextureId::new(9, 3);
    let barrier_line = format_cmdlist_barrier_tex_trace(
        "EnhancedBarrier",
        tex_id,
        ResourceState::Common,
        ResourceState::ShaderResource,
    );
    assert_eq!(
        barrier_line,
        format!(
            "[nyxia-d3d12] cmdlist_barrier_tex op=EnhancedBarrier tex_id={} before=Common after=ShaderResource",
            opaque_texture_id(tex_id)
        )
    );
    let barrier_ordinal = AtomicU64::new(0);
    let mut barrier_emitted = 0usize;
    for _ in 0..600 {
        emit_cmdlist_barrier_tex_with(
            &barrier_ordinal,
            "ResourceBarrier",
            tex_id,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
            |_| barrier_emitted += 1,
        );
    }
    assert_eq!(barrier_emitted, 16 + 9);

    // Privacy checks: no addresses or host path separators in new lines.
    for line in [
        copy_line,
        pso_null,
        pso_non_live,
        detail_line,
        empty_detail,
        barrier_line,
    ] {
        assert!(!line.contains("0x"), "unexpected address token: {line}");
        assert!(!line.contains('\\'), "unexpected path separator: {line}");
        assert!(!line.contains('/'), "unexpected path separator: {line}");
    }

    // Disabled-path smoke calls are safe no-ops.
    trace_xbox_create_shader_resource_view_x_with_meta(
        std::ptr::null_mut(),
        Some(&srv_desc),
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
        "written",
        S_OK,
        Some(meta),
    );
    trace_cmdlist_copy("CopyResource", "buf_to_buf", 1, 2, 16, 1, 1);
    trace_cmdlist_set_pso_null(true);
    trace_pso_host_err_detail(&detail);
    trace_pso_stream_reject(&r_bounds);
    trace_cmdlist_stub_execute_bundle();
    trace_cmdlist_stub_set_predication();
    trace_cmdlist_barrier_tex(
        "ResourceBarrier",
        tex_id,
        ResourceState::Common,
        ResourceState::CopyDest,
    );
}

#[test]
fn pso_stream_reject_counters_increment_always_and_key_mesh_on_subobj_24_25() {
    // 1. Exact classification check on an isolated counter set (zero parallel-test interference).
    let local = GpuExecutionMilestones::new();
    // DS/HS/GS must NOT increment the mesh-stage counter despite sharing `unsupported_shader_stage`.
    for ty in [3u32, 4, 5] {
        record_pso_stream_reject_into(&local, "unsupported_shader_stage", Some(ty));
    }
    // AS (24) and MS (25) with `unsupported_shader_stage` increment both total and mesh-stage.
    for ty in [24u32, 25] {
        record_pso_stream_reject_into(&local, "unsupported_shader_stage", Some(ty));
    }
    // Non-shader-stage error on subobject 24/25 (e.g. null ptr with nonzero len) increments total only.
    record_pso_stream_reject_into(&local, "invalid_desc", Some(24));
    record_pso_stream_reject_into(&local, "invalid_desc", Some(25));
    // Depth bounds and missing PS.
    record_pso_stream_reject_into(&local, "unsupported_depth_bounds", Some(21));
    record_pso_stream_reject_into(&local, "missing_ps", None);
    record_pso_stream_reject_into(&local, "missing_ps", None);

    let snap = local.snapshot();
    assert_eq!(snap.pso_stream_rejects, 10);
    assert_eq!(snap.pso_stream_rejects_mesh_stage, 2);
    assert_eq!(snap.pso_stream_rejects_depth_bounds, 1);
    assert_eq!(snap.pso_stream_rejects_missing_ps, 2);

    // 2. End-to-end check that `trace_pso_stream_reject` increments the global counters even with
    //    `NYXIA_TRACE_D3D12` disabled (delta-based for parallel test safety).
    let base = snapshot_gpu_execution_milestones();
    let make =
        |reason: &'static str, subobject_type: Option<u32>, hr: HRESULT| PsoStreamRejectDetail {
            slot: 47,
            reason,
            subobject_type,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: 0,
            rejected_topo: None,
            dxil_kind: None,
            hr,
        };
    trace_pso_stream_reject(&make("unsupported_shader_stage", Some(25), E_NOTIMPL));
    trace_pso_stream_reject(&make("unsupported_depth_bounds", Some(21), E_NOTIMPL));
    trace_pso_stream_reject(&make("missing_ps", None, E_INVALIDARG));

    let delta = snapshot_gpu_execution_milestones().saturating_sub(base);
    assert!(delta.pso_stream_rejects >= 3);
    assert!(delta.pso_stream_rejects_mesh_stage >= 1);
    assert!(delta.pso_stream_rejects_depth_bounds >= 1);
    assert!(delta.pso_stream_rejects_missing_ps >= 1);
}

#[test]
fn xbox_desc_mirror_trace_formatters_match_contract() {
    assert_eq!(
        format_xbox_copy_desc_sv_trace(4),
        "[nyxia-d3d12] xbox_copy_desc_sv count=4"
    );
    assert_eq!(
        format_xbox_desc_mirror_trace(7, "cbv_srv_uav", 2, 1, "table"),
        "[nyxia-d3d12] xbox_desc_mirror heap_id=7 kind=cbv_srv_uav mirrored=2 cleared=1 source=table"
    );
    assert_eq!(
        format_xbox_desc_mirror_trace(3, "sampler", 1, 0, "heap_scan"),
        "[nyxia-d3d12] xbox_desc_mirror heap_id=3 kind=sampler mirrored=1 cleared=0 source=heap_scan"
    );
}

#[test]
fn resource_memory_profile_lifecycle_peaks_no_underflow_and_summary() {
    let profile = ResourceMemoryProfile::new();
    assert_eq!(profile.snapshot(), ResourceMemoryProfileSnapshot::default());

    // Create buffers (regular, aliased 0-byte, reserved), textures, and CPU shadows.
    profile.record_buffer_created(4096, false);
    profile.record_buffer_created(0, false); // aliased view: 0 bytes
    profile.record_buffer_created(8192, true); // reserved buffer
    profile.record_buffer_cpu_shadow_alloc(4096);
    profile.record_buffer_cpu_shadow_alloc(2048);

    profile.record_texture_created(65_536, false);
    profile.record_texture_created(16_384, true);
    profile.record_texture_cpu_shadow_alloc(32_768);

    let mid = profile.snapshot();
    assert_eq!(mid.buffers_created, 3);
    assert_eq!(mid.buffers_destroyed, 0);
    assert_eq!(mid.live_buffers(), 3);
    assert_eq!(mid.buffers_live_bytes, 12_288);
    assert_eq!(mid.buffers_peak_bytes, 12_288);
    assert_eq!(mid.buffer_cpu_shadow_bytes, 6144);
    assert_eq!(mid.buffer_cpu_shadow_peak_bytes, 6144);
    assert_eq!(mid.textures_created, 2);
    assert_eq!(mid.textures_destroyed, 0);
    assert_eq!(mid.live_textures(), 2);
    assert_eq!(mid.textures_live_bytes, 81_920);
    assert_eq!(mid.textures_peak_bytes, 81_920);
    assert_eq!(mid.texture_cpu_shadow_bytes, 32_768);
    assert_eq!(mid.texture_cpu_shadow_peak_bytes, 32_768);
    assert_eq!(mid.reserved_created, 2);
    assert_eq!(mid.reserved_destroyed, 0);
    assert_eq!(mid.live_reserved(), 2);

    // Destroy subset: live drops while peaks stay at the observed high-water mark.
    profile.record_buffer_cpu_shadow_free(4096);
    profile.record_buffer_destroyed(4096, false);
    profile.record_buffer_destroyed(0, false);
    profile.record_texture_cpu_shadow_free(32_768);
    profile.record_texture_destroyed(65_536, false);

    let after = profile.snapshot();
    assert_eq!(after.buffers_created, 3);
    assert_eq!(after.buffers_destroyed, 2);
    assert_eq!(after.live_buffers(), 1);
    assert_eq!(after.buffers_live_bytes, 8192);
    assert_eq!(after.buffers_peak_bytes, 12_288);
    assert_eq!(after.buffer_cpu_shadow_bytes, 2048);
    assert_eq!(after.buffer_cpu_shadow_peak_bytes, 6144);
    assert_eq!(after.textures_created, 2);
    assert_eq!(after.textures_destroyed, 1);
    assert_eq!(after.live_textures(), 1);
    assert_eq!(after.textures_live_bytes, 16_384);
    assert_eq!(after.textures_peak_bytes, 81_920);
    assert_eq!(after.texture_cpu_shadow_bytes, 0);
    assert_eq!(after.texture_cpu_shadow_peak_bytes, 32_768);
    assert_eq!(after.reserved_created, 2);
    assert_eq!(after.reserved_destroyed, 0);
    assert_eq!(after.live_reserved(), 2);

    // Saturating no-underflow safety: freeing/destroying more than live clamps to 0 (no wrap).
    profile.record_buffer_destroyed(1_000_000, true);
    profile.record_buffer_cpu_shadow_free(1_000_000);
    profile.record_texture_destroyed(1_000_000, true);
    profile.record_texture_cpu_shadow_free(1_000_000);

    let clamped = profile.snapshot();
    assert_eq!(clamped.buffers_live_bytes, 0);
    assert_eq!(clamped.buffer_cpu_shadow_bytes, 0);
    assert_eq!(clamped.textures_live_bytes, 0);
    assert_eq!(clamped.texture_cpu_shadow_bytes, 0);
    assert_eq!(clamped.live_buffers(), 0);
    assert_eq!(clamped.live_textures(), 0);
    assert_eq!(clamped.live_reserved(), 0);
    assert_eq!(clamped.buffers_peak_bytes, 12_288);
    assert_eq!(clamped.textures_peak_bytes, 81_920);

    // One more underflow subtraction from zero remains zero.
    profile.record_buffer_destroyed(512, false);
    profile.record_buffer_cpu_shadow_free(512);
    assert_eq!(profile.snapshot().buffers_live_bytes, 0);
    assert_eq!(profile.snapshot().buffer_cpu_shadow_bytes, 0);
    assert_eq!(profile.snapshot().live_buffers(), 0);

    // Delta helper & summary formatting (pointer-free and privacy-safe).
    let delta = after.saturating_sub(mid);
    assert_eq!(delta.buffers_created, 0);
    assert_eq!(delta.buffers_destroyed, 2);
    assert_eq!(delta.buffers_live_bytes, 0);
    assert_eq!(delta.buffers_peak_bytes, 0);
    assert_eq!(delta.textures_destroyed, 1);

    let summary = format_resource_memory_profile_summary(&after);
    assert_eq!(
        summary,
        "buffers(created=3, destroyed=2, live=1, live_bytes=8192, peak_bytes=12288, cpu_shadow_bytes=2048, cpu_shadow_peak_bytes=6144) textures(created=2, destroyed=1, live=1, live_bytes=16384, peak_bytes=81920, cpu_shadow_bytes=0, cpu_shadow_peak_bytes=32768) reserved(created=2, destroyed=0, live=2)"
    );
    assert!(!summary.contains("0x"));
    assert!(!summary.contains('\\'));
    assert!(!summary.contains('/'));

    profile.reset();
    assert_eq!(profile.snapshot(), ResourceMemoryProfileSnapshot::default());
}

#[test]
fn upload_flush_latency_buckets_and_correlated_worst_offender() {
    let boundary_cases = [
        (0u64, 0usize),
        (99, 0),
        (100, 1),
        (999, 1),
        (1_000, 2),
        (9_999, 2),
        (10_000, 3),
        (99_999, 3),
        (100_000, 4),
        (499_999, 4),
        (500_000, 5),
        (u64::MAX, 5),
    ];
    for (elapsed_us, expected_bucket) in boundary_cases {
        assert_eq!(
            upload_flush_latency_bucket(elapsed_us),
            expected_bucket,
            "elapsed_us={elapsed_us}"
        );
    }

    let stats = UploadFlushStats::new();
    // Initial record in bucket 3 (10ms..100ms).
    stats.record_submit_batch(5, 4096, 12_288, 25_000, 1, 8192);
    // Shorter flush with MUCH larger byte/buffer counts MUST NOT overwrite worst companion fields.
    stats.record_submit_batch(99, 1_000_000, 2_000_000, 12_000, 0, 500_000);
    // Equal-duration flush MUST NOT overwrite worst companion fields either.
    stats.record_unmap_flush(1, 999_999, 0, 25_000, 0, 999_999);

    let snap_mid = stats.snapshot();
    assert_eq!(snap_mid.worst_flush_us, 25_000);
    assert_eq!(snap_mid.worst_flush_bytes, 16_384);
    assert_eq!(snap_mid.worst_flush_buffers, 5);
    assert_eq!(snap_mid.worst_single_buffer_bytes, 8192);
    assert_eq!(snap_mid.submit_flush_us, 37_000);
    assert_eq!(snap_mid.unmap_flush_us, 25_000);
    assert_eq!(snap_mid.upload_flush_us, 62_000);
    assert_eq!(snap_mid.latency_buckets, [0, 0, 0, 3, 0, 0]);

    // Strictly slower flush (with smaller bytes!) MUST replace ALL FOUR correlated fields.
    stats.record_submit_batch(2, 1024, 2048, 120_000, 0, 2048);
    // Hit remaining buckets (0, 1, 2, 5) via unmap and submit splits.
    stats.record_unmap_flush(1, 64, 0, 50, 0, 64);
    stats.record_unmap_flush(1, 128, 0, 500, 0, 128);
    stats.record_submit_batch(3, 512, 512, 5_000, 0, 512);
    stats.record_submit_batch(7, 4096, 8192, 600_000, 2, 6144);

    let snap = stats.snapshot();
    assert_eq!(snap.upload_flush_calls, 8);
    assert_eq!(snap.submit_flush_calls, 5);
    assert_eq!(snap.unmap_flush_calls, 3);
    assert_eq!(
        snap.submit_flush_us,
        25_000 + 12_000 + 120_000 + 5_000 + 600_000
    );
    assert_eq!(snap.unmap_flush_us, 25_000 + 50 + 500);
    assert_eq!(
        snap.upload_flush_us,
        snap.submit_flush_us + snap.unmap_flush_us
    );
    assert_eq!(snap.latency_buckets, [1, 1, 1, 3, 1, 1]);
    assert_eq!(
        snap.latency_buckets.iter().sum::<u64>(),
        snap.upload_flush_calls
    );
    assert_eq!(snap.worst_flush_us, 600_000);
    assert_eq!(snap.worst_flush_bytes, 12_288);
    assert_eq!(snap.worst_flush_buffers, 7);
    assert_eq!(snap.worst_single_buffer_bytes, 6144);

    // Delta preserves the new correlated worst-offender tuple when worst_flush_us advanced.
    let delta = snap.saturating_sub(snap_mid);
    assert_eq!(delta.worst_flush_us, 600_000);
    assert_eq!(delta.worst_flush_bytes, 12_288);
    assert_eq!(delta.worst_flush_buffers, 7);
    assert_eq!(delta.worst_single_buffer_bytes, 6144);
    assert_eq!(delta.latency_buckets, [1, 1, 1, 0, 1, 1]);

    // Summary formatter is deterministic and pointer-free.
    let summary = format_upload_flush_summary(&snap);
    assert!(summary.contains("calls(total=8, submit=5, unmap=3)"));
    assert!(summary.contains(
        "buckets(<100us=1, 100us..1ms=1, 1ms..10ms=1, 10ms..100ms=3, 100ms..500ms=1, >=500ms=1)"
    ));
    assert!(summary.contains("worst(us=600000, bytes=12288, buffers=7, largest_buf_bytes=6144)"));
    assert!(!summary.contains("0x"));
    assert!(!summary.contains('\\'));
    assert!(!summary.contains('/'));
}

#[test]
fn slow_upload_flush_trace_has_dedicated_cap_and_threshold() {
    let budget = AtomicU32::new(0);
    let mut emitted = Vec::new();

    // Below 50 ms threshold: never emitted and does not consume budget.
    assert!(!emit_slow_upload_flush_with(
        &budget,
        SLOW_UPLOAD_FLUSH_TRACE_CAP,
        4,
        16_384,
        8192,
        SLOW_UPLOAD_FLUSH_THRESHOLD_US - 1,
        |line| emitted.push(line),
    ));
    assert_eq!(budget.load(Ordering::Relaxed), 0);
    assert!(emitted.is_empty());

    // Exactly at and above 50 ms: emits up to SLOW_UPLOAD_FLUSH_TRACE_CAP (8) lines, then caps.
    for i in 0..(SLOW_UPLOAD_FLUSH_TRACE_CAP + 4) {
        let ok = emit_slow_upload_flush_with(
            &budget,
            SLOW_UPLOAD_FLUSH_TRACE_CAP,
            u64::from(i) + 1,
            65_536,
            32_768,
            SLOW_UPLOAD_FLUSH_THRESHOLD_US + u64::from(i),
            |line| emitted.push(line),
        );
        assert_eq!(ok, i < SLOW_UPLOAD_FLUSH_TRACE_CAP);
    }
    assert_eq!(emitted.len(), SLOW_UPLOAD_FLUSH_TRACE_CAP as usize);
    assert_eq!(budget.load(Ordering::Relaxed), SLOW_UPLOAD_FLUSH_TRACE_CAP);
    assert_eq!(
        emitted[0],
        "[nyxia-d3d12] upload_flush_slow(buffers=1, bytes=65536, largest_buf_bytes=32768, elapsed_us=50000)"
    );
    for line in &emitted {
        assert!(!line.contains("0x"));
        assert!(!line.contains('\\'));
        assert!(!line.contains('/'));
    }

    // Disabled-path smoke call is a safe no-op.
    trace_slow_upload_flush(2, 1024, 512, SLOW_UPLOAD_FLUSH_THRESHOLD_US);
}

#[test]
fn unbounded_psb_bitcast_skip_traces_format_cleanly_and_cap_at_32() {
    let dispatch_line = format_unbounded_psb_bitcast_dispatch_skipped_trace(4, 2, 1, 3, 2);
    assert_eq!(
        dispatch_line,
        "[nyxia-d3d12] unbounded_psb_bitcast_dispatch_skipped groups=4x2x1 root_descs=3 root_consts=2"
    );
    assert!(!dispatch_line.contains("0x"));
    assert!(!dispatch_line.contains('\\'));
    assert!(!dispatch_line.contains('/'));

    let draw_line = format_unbounded_psb_bitcast_draw_skipped_trace("draw_indexed", 36, 2, 1, 4);
    assert_eq!(
        draw_line,
        "[nyxia-d3d12] unbounded_psb_bitcast_draw_skipped op=draw_indexed count=36 instances=2 root_descs=1 root_consts=4"
    );
    assert!(!draw_line.contains("0x"));
    assert!(!draw_line.contains('\\'));
    assert!(!draw_line.contains('/'));

    let disp_budget = AtomicU32::new(0);
    let mut disp_lines = Vec::new();
    for i in 0..(UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP + 4) {
        let ok = emit_unbounded_psb_bitcast_dispatch_skipped_with(
            &disp_budget,
            UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP,
            i + 1,
            1,
            1,
            0,
            0,
            |l| disp_lines.push(l),
        );
        assert_eq!(ok, i < UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP);
    }
    assert_eq!(
        disp_lines.len(),
        UNBOUNDED_PSB_BITCAST_DISPATCH_SKIPPED_TRACE_CAP as usize
    );

    let draw_budget = AtomicU32::new(0);
    let mut draw_lines = Vec::new();
    for i in 0..(UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP + 4) {
        let ok = emit_unbounded_psb_bitcast_draw_skipped_with(
            &draw_budget,
            UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP,
            "draw",
            i + 1,
            1,
            0,
            0,
            |l| draw_lines.push(l),
        );
        assert_eq!(ok, i < UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP);
    }
    assert_eq!(
        draw_lines.len(),
        UNBOUNDED_PSB_BITCAST_DRAW_SKIPPED_TRACE_CAP as usize
    );

    // Disabled-path smoke calls are safe no-ops.
    trace_unbounded_psb_bitcast_dispatch_skipped(1, 1, 1, 0, 0);
    trace_unbounded_psb_bitcast_draw_skipped("draw", 3, 1, 0, 0);
}

#[test]
fn pso_lifecycle_counters_split_stages_and_snapshot_delta() {
    let m = GpuExecutionMilestones::new();
    m.pso.add_shader_translate_us(PsoStageKind::Graphics, 100);
    m.pso.add_shader_translate_us(PsoStageKind::Mesh, 200);
    m.pso.add_shader_translate_us(PsoStageKind::Compute, 300);
    m.pso.add_host_pipeline_create_us(PsoStageKind::Graphics, 7);
    m.pso.add_host_pipeline_create_us(PsoStageKind::Mesh, 8);
    m.pso.add_host_pipeline_create_us(PsoStageKind::Compute, 9);
    for stage in [
        PsoStageKind::Graphics,
        PsoStageKind::Graphics,
        PsoStageKind::Mesh,
    ] {
        m.pso.add_created(stage);
    }
    m.pso.add_unique_canonical(PsoStageKind::Graphics);
    m.pso.add_materialized(PsoStageKind::Compute);
    m.pso.add_bound_unique(PsoStageKind::Mesh);
    m.pso.add_deferred_create_error();
    let base = m.snapshot();
    assert_eq!(base.pso.shader_translate_us, [100, 200, 300]);
    assert_eq!(base.pso.host_pipeline_create_us, [7, 8, 9]);
    assert_eq!(base.pso.created_total, [2, 1, 0]);
    assert_eq!(base.pso.unique_canonical, [1, 0, 0]);
    assert_eq!(base.pso.materialized, [0, 0, 1]);
    assert_eq!(base.pso.bound_unique, [0, 1, 0]);
    assert_eq!(base.pso.deferred_create_errors, 1);

    m.pso.add_created(PsoStageKind::Graphics);
    m.pso.add_demand_compile(500);
    let delta = m.snapshot().saturating_sub(base);
    assert_eq!(delta.pso.created_total, [1, 0, 0]);
    assert_eq!(delta.pso.shader_translate_us, [0, 0, 0]);
    assert_eq!(delta.pso.demand_compile_count, 1);
    // The high-water mark is not differenced.
    assert_eq!(delta.pso.demand_compile_us_max, 500);

    m.reset();
    assert_eq!(m.snapshot(), GpuExecutionMilestonesSnapshot::default());
}

#[test]
fn pso_demand_compile_histogram_buckets_and_percentiles() {
    assert_eq!(pso_demand_compile_bucket(0), 0);
    assert_eq!(pso_demand_compile_bucket(1), 0);
    assert_eq!(pso_demand_compile_bucket(2), 1);
    assert_eq!(pso_demand_compile_bucket(3), 1);
    assert_eq!(pso_demand_compile_bucket(1_000), 9);
    assert_eq!(
        pso_demand_compile_bucket(1 << 23),
        PSO_DEMAND_COMPILE_HIST_BUCKETS - 1
    );
    assert_eq!(
        pso_demand_compile_bucket(u64::MAX),
        PSO_DEMAND_COMPILE_HIST_BUCKETS - 1
    );

    let m = GpuExecutionMilestones::new();
    assert_eq!(
        pso_demand_compile_percentile_upper_us(&m.snapshot().pso.demand_compile_hist, 0.99),
        None
    );
    // 99 fast stalls (~100 us) and one slow stall (~40 ms).
    for _ in 0..99 {
        m.pso.add_demand_compile(100);
    }
    m.pso.add_demand_compile(40_000);
    let snap = m.snapshot().pso;
    assert_eq!(snap.demand_compile_count, 100);
    assert_eq!(snap.demand_compile_us_total, 99 * 100 + 40_000);
    assert_eq!(snap.demand_compile_us_max, 40_000);
    assert_eq!(snap.demand_compile_hist.iter().sum::<u64>(), 100);
    // P99 (rank 99 of 100) is still the fast bucket [64, 128); P100 is the slow bucket.
    assert_eq!(
        pso_demand_compile_percentile_upper_us(&snap.demand_compile_hist, 0.99),
        Some(128)
    );
    assert_eq!(
        pso_demand_compile_percentile_upper_us(&snap.demand_compile_hist, 1.0),
        Some(65_536)
    );
}

#[test]
fn pso_phase_timer_feeds_global_translate_and_host_create_counters() {
    let before = snapshot_gpu_execution_milestones();
    let t = PsoPhaseTimer::translate(PsoStageKind::Compute);
    std::thread::sleep(std::time::Duration::from_millis(2));
    t.stop();
    {
        let _host = PsoPhaseTimer::host_create(PsoStageKind::Mesh);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    record_pso_created(PsoStageKind::Mesh);
    record_pso_unique_canonical(PsoStageKind::Mesh);
    record_pso_materialized(PsoStageKind::Mesh);
    record_pso_bound_unique(PsoStageKind::Mesh);
    record_pso_demand_compile(1234);
    record_pso_deferred_create_error();
    // Global counters are shared with parallel tests, so only lower bounds are stable.
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.shader_translate_us[2] >= 1_000);
    assert!(delta.pso.host_pipeline_create_us[1] >= 1_000);
    assert!(delta.pso.created_total[1] >= 1);
    assert!(delta.pso.unique_canonical[1] >= 1);
    assert!(delta.pso.materialized[1] >= 1);
    assert!(delta.pso.bound_unique[1] >= 1);
    assert!(delta.pso.demand_compile_count >= 1);
    assert!(delta.pso.deferred_create_errors >= 1);
}

#[test]
fn pso_deferred_create_error_trace_formats_and_dedups_by_stage_and_reason() {
    assert_eq!(
        format_pso_deferred_create_error_trace(PsoTraceStage::Vertex, "out_of_memory"),
        "[nyxia-d3d12] pso_deferred_create_error stage=vertex reason=out_of_memory"
    );
    let seen = Mutex::new(HashSet::new());
    let mut emitted = Vec::new();
    for _ in 0..16 {
        emit_pso_deferred_create_error_with(&seen, PsoTraceStage::Mesh, "bad", |l| emitted.push(l));
    }
    assert_eq!(emitted.len(), 1);
    emit_pso_deferred_create_error_with(&seen, PsoTraceStage::Compute, "bad", |l| emitted.push(l));
    emit_pso_deferred_create_error_with(&seen, PsoTraceStage::Mesh, "other", |l| emitted.push(l));
    assert_eq!(emitted.len(), 3);

    // Distinct reasons stop at the 64-signature cap.
    let cap_seen = Mutex::new(HashSet::new());
    let reasons: Vec<&'static str> = (0..MAX_PSO_DEFERRED_CREATE_ERR_TRACE_SIGS + 8)
        .map(|i| &*Box::leak(format!("r{i}").into_boxed_str()))
        .collect();
    let mut cap_emitted = 0usize;
    for reason in reasons {
        emit_pso_deferred_create_error_with(&cap_seen, PsoTraceStage::Pixel, reason, |_| {
            cap_emitted += 1;
        });
    }
    assert_eq!(cap_emitted, MAX_PSO_DEFERRED_CREATE_ERR_TRACE_SIGS);
}

#[test]
fn classify_gfx10_spv_errors_return_exact_static_labels_without_offsets() {
    use crate::shader::ShaderBridgeError;

    const SENTINEL_OFFSET: usize = 0xDEAD_BEEF;
    let cases: [(gfx10_spv::ShaderError, &str); 4] = [
        (gfx10_spv::ShaderError::NotDxbc, "not a DXBC container"),
        (
            gfx10_spv::ShaderError::Malformed("bad container table"),
            "bad container table",
        ),
        (
            gfx10_spv::ShaderError::Isa {
                offset: SENTINEL_OFFSET,
                reason: "truncated instruction",
            },
            "truncated instruction",
        ),
        (
            gfx10_spv::ShaderError::Unsupported {
                offset: SENTINEL_OFFSET,
                what: "image atomics",
            },
            "image atomics",
        ),
    ];
    for (inner, expected) in cases {
        assert_eq!(gfx10_shader_error_label(&inner), expected);
        let (cat, label) = classify_shader_bridge_error(&ShaderBridgeError::Gfx10Spv(inner));
        assert_eq!(cat, PsoFailureCategory::Gfx10SpvError);
        assert_eq!(label, expected);
        let lowered = label.to_ascii_lowercase();
        assert!(!lowered.contains("deadbeef"), "offset leaked: {label}");
        assert!(!lowered.contains("0x"), "hex leaked: {label}");
        assert!(
            !label.contains(&SENTINEL_OFFSET.to_string()),
            "decimal offset leaked: {label}"
        );
    }
}

#[test]
fn d3d12_phase_timers_record_delta_and_reset() {
    let timers = D3d12PhaseTimers::new();
    assert_eq!(timers.snapshot(), D3d12PhaseTimersSnapshot::default());

    timers.record_spvcache_load_ns(150_000);
    timers.record_vk_pipeline_cache_init_ns(320_000);
    timers.record_guest_pso_create_ns(PsoStageKind::Graphics, 800);
    timers.record_guest_pso_create_ns(PsoStageKind::Graphics, 600);
    timers.record_guest_pso_create_ns(PsoStageKind::Mesh, 25_000);
    timers.record_guest_pso_create_ns(PsoStageKind::Compute, 10_000);
    timers.record_queue_submit_ns(4_000);
    timers.record_queue_submit_ns(90_000);

    let snap1 = timers.snapshot();
    assert_eq!(snap1.spvcache_load.count, 1);
    assert_eq!(snap1.spvcache_load.total_us, 150);
    assert_eq!(snap1.spvcache_load.max_us, 150);
    assert_eq!(snap1.vk_pipeline_cache_init.count, 1);
    assert_eq!(snap1.vk_pipeline_cache_init.total_us, 320);
    assert_eq!(snap1.vk_pipeline_cache_init.max_us, 320);
    assert_eq!(snap1.guest_pso_create.count, 4);
    assert_eq!(snap1.guest_pso_create.total_us, 36);
    assert_eq!(snap1.guest_pso_create.max_us, 25);
    assert_eq!(snap1.guest_pso_create_by_stage[0].count, 2);
    assert_eq!(snap1.guest_pso_create_by_stage[0].total_us, 1);
    assert_eq!(snap1.guest_pso_create_by_stage[0].max_us, 0);
    assert_eq!(snap1.guest_pso_create_by_stage[1].count, 1);
    assert_eq!(snap1.guest_pso_create_by_stage[1].total_us, 25);
    assert_eq!(snap1.guest_pso_create_by_stage[2].count, 1);
    assert_eq!(snap1.guest_pso_create_by_stage[2].total_us, 10);
    assert_eq!(snap1.queue_submit.count, 2);
    assert_eq!(snap1.queue_submit.total_us, 94);
    assert_eq!(snap1.queue_submit.max_us, 90);

    // Second window tests saturating_sub and high-water peak retention.
    timers.record_guest_pso_create_ns(PsoStageKind::Compute, 50_000);
    timers.record_queue_submit_ns(10_000);
    let snap2 = timers.snapshot();
    let delta = snap2.saturating_sub(snap1);
    assert_eq!(delta.spvcache_load.count, 0);
    assert_eq!(delta.guest_pso_create.count, 1);
    assert_eq!(delta.guest_pso_create.total_us, 50);
    assert_eq!(delta.guest_pso_create.max_us, 50);
    assert_eq!(delta.guest_pso_create_by_stage[2].count, 1);
    assert_eq!(delta.guest_pso_create_by_stage[2].max_us, 50);
    assert_eq!(delta.queue_submit.count, 1);
    assert_eq!(delta.queue_submit.total_us, 10);
    assert_eq!(delta.queue_submit.max_us, 0);

    // Repeat session in the same process uses `begin_session()` so a smaller session-2 max_us
    // is still reported accurately (never masked to 0 by session 1's higher peak).
    let session2_base = timers.begin_session();
    timers.record_guest_pso_create_ns(PsoStageKind::Graphics, 12_000);
    timers.record_queue_submit_ns(15_000);
    let session2_delta = timers.snapshot().saturating_sub(session2_base);
    assert_eq!(session2_delta.guest_pso_create.count, 1);
    assert_eq!(session2_delta.guest_pso_create.total_us, 12);
    assert_eq!(session2_delta.guest_pso_create.max_us, 12);
    assert_eq!(session2_delta.guest_pso_create_by_stage[0].max_us, 12);
    assert_eq!(session2_delta.queue_submit.count, 1);
    assert_eq!(session2_delta.queue_submit.total_us, 15);
    assert_eq!(session2_delta.queue_submit.max_us, 15);

    timers.reset();
    assert_eq!(timers.snapshot(), D3d12PhaseTimersSnapshot::default());
}

#[test]
fn frame_sink_milestone_observer_fires_once_and_never_enables_readback() {
    use crate::dxgi::{FrameSink, FrameSinkMilestone, PresentedFrame};
    use std::sync::Arc;

    let sink = FrameSink::new();
    assert!(!sink.needs_readback());

    let events = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);
    sink.set_milestone_observer(Some(Arc::new(move |m, _at| {
        events_cb.lock().unwrap().push(m);
    })));
    assert!(
        !sink.needs_readback(),
        "observer must never enable readback"
    );

    // Zero-readback present fires FirstPresented only (no draws yet).
    sink.advance_without_readback();
    assert_eq!(
        *events.lock().unwrap(),
        vec![FrameSinkMilestone::FirstPresented]
    );
    assert!(!sink.needs_readback());

    // Record a GPU draw, then present again -> FirstFrameWithDrawsOrDispatches fires once.
    record_draw_call();
    sink.advance_without_readback();
    sink.advance_without_readback();
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            FrameSinkMilestone::FirstPresented,
            FrameSinkMilestone::FirstFrameWithDrawsOrDispatches,
        ]
    );

    // Late observer receives replayed milestones without requiring new presents.
    let replayed = Arc::new(Mutex::new(Vec::new()));
    let replayed_cb = Arc::clone(&replayed);
    sink.set_milestone_observer(Some(Arc::new(move |m, _at| {
        replayed_cb.lock().unwrap().push(m);
    })));
    assert_eq!(
        *replayed.lock().unwrap(),
        vec![
            FrameSinkMilestone::FirstPresented,
            FrameSinkMilestone::FirstFrameWithDrawsOrDispatches,
        ]
    );

    // Publishing a black frame does NOT fire FirstNonBlack; a non-black frame fires it once.
    let black = PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![0, 0, 0, 255],
        frame_index: 3,
        elapsed_ms: 1.0,
    };
    sink.publish(black);
    assert_eq!(replayed.lock().unwrap().len(), 2);

    let nonblack = PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![12, 0, 0, 255],
        frame_index: 4,
        elapsed_ms: 2.0,
    };
    sink.publish(nonblack.clone());
    sink.publish(nonblack);
    assert_eq!(
        *replayed.lock().unwrap(),
        vec![
            FrameSinkMilestone::FirstPresented,
            FrameSinkMilestone::FirstFrameWithDrawsOrDispatches,
            FrameSinkMilestone::FirstNonBlack,
        ]
    );

    // Without an observer AND without `retain_first_nonblack_frame`, publishing a non-black frame
    // must NOT scan pixels or latch `FirstNonBlack`.
    let unobserved_sink = FrameSink::new();
    unobserved_sink.publish(PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![42, 0, 0, 255],
        frame_index: 0,
        elapsed_ms: 1.0,
    });
    let late_events = Arc::new(Mutex::new(Vec::new()));
    let late_cb = Arc::clone(&late_events);
    unobserved_sink.set_milestone_observer(Some(Arc::new(move |m, _at| {
        late_cb.lock().unwrap().push(m);
    })));
    assert_eq!(
        *late_events.lock().unwrap(),
        vec![FrameSinkMilestone::FirstPresented]
    );
}
