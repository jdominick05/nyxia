//! Synthetic tests for M8N issue #154: Xbox-origin device discovery slot 133
//! (`CreatePlacedResourceX`).
//!
//! All VAs, descriptors, and GUIDs are synthetic; no live title data is used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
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
    BufferDesc, Format, GpuAddress, MappedRange, MemoryHeapDesc, ResourceState, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, GUID, HRESULT,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE11, IID_ID3D12OBJECT, IID_ID3D12RESOURCE,
    IUnknownVtbl, S_FALSE, S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device};
use nyxia_d3d12::heap::{CpuDescriptorSlot, ID3D12DescriptorHeap};
use nyxia_d3d12::resource::{ID3D12Resource, ResourceHandle};
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_B8G8R8A8_TYPELESS,
    DXGI_FORMAT_B8G8R8X8_TYPELESS, DXGI_FORMAT_BC1_TYPELESS, DXGI_FORMAT_BC2_TYPELESS,
    DXGI_FORMAT_BC3_TYPELESS, DXGI_FORMAT_BC4_TYPELESS, DXGI_FORMAT_BC5_TYPELESS,
    DXGI_FORMAT_BC6H_TYPELESS, DXGI_FORMAT_BC7_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8G8_TYPELESS, DXGI_FORMAT_R8G8B8A8_TYPELESS,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R16G16_TYPELESS, DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS,
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32G32_TYPELESS,
    DXGI_FORMAT_R32G32B32_TYPELESS, DXGI_FORMAT_R32G32B32A32_TYPELESS, DXGI_FORMAT_UNKNOWN,
    dxgi_format_block_info, dxgi_resource_to_format, dxgi_to_format,
};
use nyxia_d3d12::xbox_device::{discovery_vtbl, discovery_vtbl_xbox};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

type Slot133Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> i32
);

fn make_ctx(host: Arc<dyn HostGpu>) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
}

fn create_xbox_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    assert!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        "runtime context must be entered before creating its device"
    );
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `riid` is a stack 16-byte IID and `dev_ptr` is a writable out pointer.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

fn create_windows_device_ptr(_ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `IID_ID3D12DEVICE11` is a static GUID and `dev_ptr` is a writable out pointer.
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
    dev_ptr
}

fn slot133_fn(dev_ptr: *mut c_void) -> Slot133Fn {
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw = unsafe { *vtbl.add(133) };
    assert_ne!(raw, 0, "slot 133 pointer must be non-null");
    unsafe { std::mem::transmute::<usize, Slot133Fn>(raw) }
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn com_qi(ptr: *mut c_void, iid: &GUID, out: &mut *mut c_void) -> HRESULT {
    // SAFETY: `ptr` is a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).query_interface)(ptr, iid, out) }
}

fn resource_desc(ptr: *mut c_void) -> D3D12_RESOURCE_DESC {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    let mut desc = D3D12_RESOURCE_DESC::buffer(0, 0);
    let ret = unsafe { ((*res.vtbl).get_desc)(ptr, std::ptr::from_mut(&mut desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut desc));
    desc
}

fn resource_gpu_va(ptr: *mut c_void) -> u64 {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    unsafe { ((*res.vtbl).get_gpu_virtual_address)(ptr) }
}

fn resource_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    res.ref_count()
}

fn bogus_guid() -> GUID {
    GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn with_xbox_device<R>(
    host: Arc<dyn HostGpu>,
    f: impl FnOnce(*mut c_void, Slot133Fn, &Arc<D3D12RuntimeContext>) -> R,
) -> R {
    let ctx = make_ctx(host);
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_device_ptr(&ctx);
    let f133 = slot133_fn(dev_ptr);
    let result = f(dev_ptr, f133, &ctx);
    // SAFETY: `dev_ptr` is a live device pointer released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    result
}

#[test]
fn xbox_slot_133_binding_and_windows_tail_behavior() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    with_xbox_device(host, |dev_ptr, f133, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        assert_eq!(dev.state.device_origin, DeviceOrigin::Xbox);
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let raw133 = unsafe { *vtbl.add(133) };
        let generic = discovery_vtbl().slot_addr((133 - 80) as usize);
        let xbox = discovery_vtbl_xbox().slot_addr((133 - 80) as usize);
        assert_eq!(raw133, xbox);
        assert_ne!(raw133, generic);
        // Other discovery slots remain generic E_NOTIMPL stubs.
        let raw132 = unsafe { *vtbl.add(132) };
        assert_eq!(raw132, discovery_vtbl().slot_addr((132 - 80) as usize));
        // Invalid device pointer fails validation.
        assert_eq!(
            unsafe {
                f133(
                    0xDEAD_BEEFusize as *mut c_void,
                    0x1000,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );

        // Windows-origin slot 133 stays the generic E_NOTIMPL discovery stub.
        let wctx = make_ctx(Arc::new(MockHost::new()));
        let wguard = wctx.enter();
        let wdev = create_windows_device_ptr(&wctx);
        let wf = slot133_fn(wdev);
        let wvtbl = unsafe { *(wdev as *const *const usize) };
        assert_eq!(
            unsafe { *wvtbl.add(133) },
            generic,
            "Windows discovery slot 133 must remain generic"
        );
        assert_eq!(
            unsafe { wf(wdev, 0x1000, 0, 0, 0, 0, 0, 0, 0, 0, 0) },
            E_NOTIMPL
        );
        drop(wguard);
        assert_eq!(unsafe { com_release(wdev) }, 0);
    });
}

#[test]
fn xbox_slot_133_creates_buffer_and_texture_and_handles_qi_and_probe() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    with_xbox_device(host, |dev_ptr, f133, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let va = 0x0000_0001_2345_0000usize;
        let width = 0x4000u64;
        let desc = D3D12_RESOURCE_DESC::buffer(width, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            f133(
                dev_ptr,
                va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                (&mut out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(resource_desc(out), desc);
        assert_eq!(resource_gpu_va(out), va as u64);
        assert_eq!(resource_ref_count(out), 1);

        // Placement VA is registered in the device buffer-address registry.
        let resolved = dev
            .state
            .buffer_addrs
            .resolve(va as u64)
            .expect("placed buffer VA must resolve");
        assert_eq!(resolved.1, 0);
        assert_eq!(resolved.2, width);
        let interior = dev
            .state
            .buffer_addrs
            .resolve(va as u64 + 128)
            .expect("interior placed buffer VA must resolve");
        assert_eq!(interior.1, 128);
        assert_eq!(interior.2, width - 128);

        // QI returns the requested interface and releases cleanly.
        let mut obj: *mut c_void = std::ptr::null_mut();
        assert_eq!(com_qi(out, &IID_ID3D12OBJECT, &mut obj), S_OK);
        assert!(!obj.is_null());
        assert_eq!(unsafe { com_release(obj) }, 1);
        assert_eq!(resource_ref_count(out), 1);
        assert_eq!(unsafe { com_release(out) }, 0);

        // Bogus IID returns E_NOINTERFACE and leaves out null.
        let mut bad_va = 0x0000_0002_0000_0000usize;
        let mut rejected_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            f133(
                dev_ptr,
                bad_va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                (&bogus_guid() as *const GUID) as usize,
                (&mut rejected_out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(rejected_out.is_null());

        // Null riid follows existing device behavior (raw interface pointer, S_OK).
        bad_va = 0x0000_0003_0000_0000usize;
        let mut raw_out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            f133(
                dev_ptr,
                bad_va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                0,
                (&mut raw_out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!raw_out.is_null());
        assert_eq!(unsafe { com_release(raw_out) }, 0);

        // Valid 2D texture creation: descriptor preserved, GPU VA reports placement VA,
        // registered only in texture_addrs (never buffer_addrs), and unregistered on release.
        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let tex_va = 0x0000_0004_0000_0000usize;
        let mut tex_out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            f133(
                dev_ptr,
                tex_va,
                (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                (&mut tex_out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!tex_out.is_null());
        assert_eq!(resource_desc(tex_out), tex_desc);
        assert_eq!(resource_gpu_va(tex_out), tex_va as u64);
        assert!(dev.state.buffer_addrs.resolve(tex_va as u64).is_none());
        assert!(dev.state.texture_addrs.resolve(tex_va as u64).is_some());
        assert_eq!(unsafe { com_release(tex_out) }, 0);
        assert!(dev.state.texture_addrs.resolve(tex_va as u64).is_none());

        // Capability probe: valid desc with null out pointer returns S_FALSE and
        // does not register a buffer address.
        let probe_va = 0x0000_0005_0000_0000usize;
        let hr = unsafe {
            f133(
                dev_ptr,
                probe_va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_FALSE);
        assert!(dev.state.buffer_addrs.resolve(probe_va as u64).is_none());
        assert_eq!(dev.state.device_origin, DeviceOrigin::Xbox);
    });
}

#[test]
fn xbox_slot_133_rejects_invalid_desc_va_and_out_pointer() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    with_xbox_device(host, |dev_ptr, f133, _| {
        let va = 0x0000_0010_0000_0000usize;
        let valid = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
        let riid = (&IID_ID3D12RESOURCE as *const GUID) as usize;

        // Null descriptor.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    va,
                    0,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    (&mut out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Zero placement VA.
        out = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    0,
                    (&valid as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    (&mut out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Zero-width buffer, unknown dimension.
        let zero_width = D3D12_RESOURCE_DESC::buffer(0, D3D12_RESOURCE_FLAG_NONE);
        let mut out1: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    va,
                    (&zero_width as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    (&mut out1 as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );
        let mut unknown = valid;
        unknown.dimension = D3D12_RESOURCE_DIMENSION_UNKNOWN;
        let mut out2: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    va,
                    (&unknown as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    riid,
                    (&mut out2 as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );

        // Unaligned out pointer is rejected without writing.
        let mut raw = [0xCCu8; 24];
        let unaligned_ppv = unsafe { raw.as_mut_ptr().add(1) } as *mut *mut c_void;
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    va,
                    (&valid as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    unaligned_ppv as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );
        assert!(raw.iter().all(|&b| b == 0xCC));

        // Invalid desc with null out pointer still returns descriptor error.
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    va,
                    (&zero_width as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_INVALIDARG
        );

        // A real buffer call succeeds and registers a registry entry whose buffer
        // id becomes stale only after release; ensure no panic on later queries.
        let mut out3: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    va,
                    (&valid as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    (&mut out3 as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert_eq!(unsafe { com_release(out3) }, 0);

        // Non-Xbox device direct handler call is rejected (defense in depth).
        let wctx = make_ctx(Arc::new(MockHost::new()));
        let _wguard = wctx.enter();
        let wdev = create_windows_device_ptr(&wctx);
        let wf = slot133_fn(wdev);
        let mut wout: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                wf(
                    wdev,
                    va,
                    (&valid as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    (&mut wout as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_NOTIMPL
        );
        assert_eq!(unsafe { com_release(wdev) }, 0);
    });
}

#[test]
fn dxgi_resource_to_format_maps_all_22_typeless_formats() {
    let cases = [
        (
            DXGI_FORMAT_R32G32B32A32_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R32G32B32A32Float,
            (1, 16),
        ),
        (
            DXGI_FORMAT_R32G32B32_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R32G32B32Float,
            (1, 12),
        ),
        (
            DXGI_FORMAT_R16G16B16A16_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R16G16B16A16Float,
            (1, 8),
        ),
        (
            DXGI_FORMAT_R32G32_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R32G32Float,
            (1, 8),
        ),
        (
            DXGI_FORMAT_R32G8X24_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::D32FloatS8Uint,
            (1, 8),
        ),
        (
            DXGI_FORMAT_R10G10B10A2_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R10G10B10A2Unorm,
            (1, 4),
        ),
        (
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R8G8B8A8Unorm,
            (1, 4),
        ),
        (
            DXGI_FORMAT_R16G16_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R16G16Float,
            (1, 4),
        ),
        (
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R32Float,
            (1, 4),
        ),
        (
            DXGI_FORMAT_R24G8_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::D24UnormS8Uint,
            (1, 4),
        ),
        (
            DXGI_FORMAT_R8G8_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R8G8Unorm,
            (1, 2),
        ),
        (
            DXGI_FORMAT_R16_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R16Float,
            (1, 2),
        ),
        (
            DXGI_FORMAT_R8_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::R8Unorm,
            (1, 1),
        ),
        (
            DXGI_FORMAT_BC1_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc1Unorm,
            (4, 8),
        ),
        (
            DXGI_FORMAT_BC2_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc2Unorm,
            (4, 16),
        ),
        (
            DXGI_FORMAT_BC3_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc3Unorm,
            (4, 16),
        ),
        (
            DXGI_FORMAT_BC4_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc4Unorm,
            (4, 8),
        ),
        (
            DXGI_FORMAT_BC5_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc5Unorm,
            (4, 16),
        ),
        (
            DXGI_FORMAT_B8G8R8A8_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::B8G8R8A8Unorm,
            (1, 4),
        ),
        (
            DXGI_FORMAT_B8G8R8X8_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::B8G8R8A8Unorm,
            (1, 4),
        ),
        (
            DXGI_FORMAT_BC6H_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc6hUfloat,
            (4, 16),
        ),
        (
            DXGI_FORMAT_BC7_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            Format::Bc7Unorm,
            (4, 16),
        ),
    ];
    assert_eq!(cases.len(), 22);
    for (fmt, flags, expected, expected_block) in cases {
        assert_eq!(
            dxgi_to_format(fmt),
            None,
            "dxgi_to_format({fmt}) must stay None"
        );
        assert_eq!(
            dxgi_resource_to_format(fmt, flags),
            Some(expected),
            "dxgi_resource_to_format({fmt}, {flags:#x})"
        );
        assert_eq!(
            dxgi_format_block_info(fmt),
            Some(expected_block),
            "dxgi_format_block_info({fmt})"
        );
    }

    // R32_TYPELESS and R16_TYPELESS pick depth formats when ALLOW_DEPTH_STENCIL is set.
    assert_eq!(
        dxgi_resource_to_format(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        ),
        Some(Format::D32Float)
    );
    assert_eq!(
        dxgi_resource_to_format(
            DXGI_FORMAT_R16_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        ),
        Some(Format::D16Unorm)
    );
    // Typed formats pass through unchanged.
    assert_eq!(
        dxgi_resource_to_format(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE),
        Some(Format::R8G8B8A8Unorm)
    );
    assert_eq!(
        dxgi_resource_to_format(DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE),
        None
    );
}

#[test]
fn typeless_textures_succeed_and_reject_invalid_depth_flags() {
    let host = Arc::new(MockHost::new());
    let ctx = make_ctx(host.clone());
    let _guard = ctx.enter();

    let dev_ptr = create_xbox_device_ptr(&ctx);
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let f133 = slot133_fn(dev_ptr);
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let riid = &IID_ID3D12RESOURCE as *const GUID;

    // Create a DSV descriptor heap to verify D32_FLOAT_S8X24_UINT view creation.
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev_ptr,
                &heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut dsv_heap_ptr,
            )
        },
        S_OK
    );
    let dsv_heap = unsafe { &*(dsv_heap_ptr as *const ID3D12DescriptorHeap) };
    let dsv_cpu = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };

    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };

    let dsv_entry = dsv_heap
        .state
        .registry
        .resolve_cpu_handle(dsv_cpu)
        .unwrap()
        .entry;

    let resource_format = |ptr: *mut c_void| -> Format {
        let res = unsafe { &*(ptr as *const ID3D12Resource) };
        match res.state.inner.handle {
            ResourceHandle::Texture { format, .. } => format,
            other => panic!("expected texture handle, got {other:?}"),
        }
    };

    // 1. R32G8X24_TYPELESS + ALLOW_DEPTH_STENCIL via CreateCommittedResource + DSV creation.
    let ds_desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R32G8X24_TYPELESS,
        64,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let mut committed_ds: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_committed_resource)(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &ds_desc,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                std::ptr::null(),
                riid,
                &mut committed_ds,
            )
        },
        S_OK
    );
    assert_eq!(resource_format(committed_ds), Format::D32FloatS8Uint);
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev_ptr, committed_ds, &dsv_desc, dsv_cpu);
    }
    match dsv_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Dsv { format, mip, .. } => {
            assert_eq!(format, Format::D32FloatS8Uint);
            assert_eq!(mip, 0);
        }
        ref other => panic!("expected DSV slot after committed DS, got {other:?}"),
    }
    assert_eq!(unsafe { com_release(committed_ds) }, 0);

    // 2. R32G8X24_TYPELESS + ALLOW_DEPTH_STENCIL via Xbox CreatePlacedResourceX + DSV creation.
    let mut placed_ds: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            f133(
                dev_ptr,
                0x2000_0000,
                (&ds_desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as usize,
                0,
                riid as usize,
                (&mut placed_ds as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    assert_eq!(resource_format(placed_ds), Format::D32FloatS8Uint);
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev_ptr, placed_ds, &dsv_desc, dsv_cpu);
    }
    match dsv_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Dsv { format, mip, .. } => {
            assert_eq!(format, Format::D32FloatS8Uint);
            assert_eq!(mip, 0);
        }
        ref other => panic!("expected DSV slot after placed_x DS, got {other:?}"),
    }
    assert_eq!(unsafe { com_release(placed_ds) }, 0);

    // 3. Valid typeless color, dual-purpose R32_TYPELESS, and BC7_TYPELESS textures succeed.
    let valid_cases = [
        (
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_TYPELESS,
                32,
                32,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            Format::R8G8B8A8Unorm,
        ),
        (
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R32_TYPELESS,
                32,
                32,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ),
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            Format::D32Float,
        ),
        (
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R32_TYPELESS,
                32,
                32,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            Format::R32Float,
        ),
        (
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_BC7_TYPELESS,
                16,
                16,
                D3D12_RESOURCE_FLAG_NONE,
            ),
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_BARRIER_LAYOUT_COMMON,
            Format::Bc7Unorm,
        ),
    ];
    for (idx, (desc, state, layout, expected_fmt)) in valid_cases.iter().enumerate() {
        let mut res_c: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_ptr,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    desc,
                    *state,
                    std::ptr::null(),
                    riid,
                    &mut res_c,
                )
            },
            S_OK,
            "committed valid case {idx}"
        );
        assert_eq!(resource_format(res_c), *expected_fmt);
        assert_eq!(unsafe { com_release(res_c) }, 0);

        let mut res_x: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    0x2100_0000usize + idx * 0x1_0000,
                    (desc as *const D3D12_RESOURCE_DESC) as usize,
                    *layout as usize,
                    0,
                    riid as usize,
                    (&mut res_x as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK,
            "placed_x valid case {idx}"
        );
        assert_eq!(resource_format(res_x), *expected_fmt);
        assert_eq!(unsafe { com_release(res_x) }, 0);
    }

    // 4. Invalid depth-format + RT/UAV flag combinations return E_INVALIDARG.
    let invalid_cases = [
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            32,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            32,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R24G8_TYPELESS,
            32,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32_TYPELESS,
            32,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R16_TYPELESS,
            32,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
    ];
    for (idx, desc) in invalid_cases.iter().enumerate() {
        let mut res_c: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_ptr,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    riid,
                    &mut res_c,
                )
            },
            E_INVALIDARG,
            "committed invalid case {idx}"
        );
        assert!(res_c.is_null());

        let mut res_x: *mut c_void = std::ptr::null_mut();
        let expected_x = if idx == 4 { S_OK } else { E_INVALIDARG };
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    0x2200_0000,
                    (desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    riid as usize,
                    (&mut res_x as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            expected_x,
            "placed_x case {idx}"
        );
        if expected_x == S_OK {
            assert!(!res_x.is_null());
            unsafe {
                com_release(res_x);
            }
        } else {
            assert!(res_x.is_null());
        }
    }

    assert_eq!(unsafe { com_release(dsv_heap_ptr) }, 0);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

struct RecordingHost {
    inner: MockHost,
    features: Features,
    created_buffers: Mutex<Vec<BufferDesc>>,
    created_textures: Mutex<Vec<TextureDesc>>,
    fail_create_buffer: Mutex<Option<GpuError>>,
    fail_create_texture: Mutex<Option<GpuError>>,
    next_buffer: AtomicU32,
    next_texture: AtomicU32,
}

impl RecordingHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let features = *inner.features();
        Self {
            inner,
            features,
            created_buffers: Mutex::new(Vec::new()),
            created_textures: Mutex::new(Vec::new()),
            fail_create_buffer: Mutex::new(None),
            fail_create_texture: Mutex::new(None),
            next_buffer: AtomicU32::new(0),
            next_texture: AtomicU32::new(0),
        }
    }

    fn set_fail_create_buffer(&self, error: Option<GpuError>) {
        *self.fail_create_buffer.lock().unwrap() = error;
    }

    fn set_fail_create_texture(&self, error: Option<GpuError>) {
        *self.fail_create_texture.lock().unwrap() = error;
    }
}

impl HostGpu for RecordingHost {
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
        self.created_buffers.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_buffer.lock().unwrap() {
            return Err(error);
        }
        Ok(BufferId::new(
            self.next_buffer.fetch_add(1, Ordering::Relaxed),
            1,
        ))
    }
    fn destroy_buffer(&self, _buffer: BufferId) {}
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        Ok(0x1000_0000 + u64::from(buffer.index()) * 0x1_0000)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.created_textures.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_texture.lock().unwrap() {
            return Err(error);
        }
        Ok(TextureId::new(
            self.next_texture.fetch_add(1, Ordering::Relaxed),
            1,
        ))
    }
    fn destroy_texture(&self, _texture: TextureId) {}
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
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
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
    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_reserved_buffer(desc)
    }
    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_reserved_texture(desc)
    }
}

#[test]
fn xbox_slot_133_validates_barrier_layout_for_buffers_and_textures() {
    let rec = Arc::new(RecordingHost::new());
    let host: Arc<dyn HostGpu> = rec.clone();
    with_xbox_device(host, |dev_ptr, f133, _| {
        let riid = (&IID_ID3D12RESOURCE as *const GUID) as usize;
        let buf_desc = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);

        // Buffer with UNDEFINED succeeds and resolves to Common.
        let mut buf_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    0x3000_0000,
                    (&buf_desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    riid,
                    (&mut buf_out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert_eq!(rec.created_buffers.lock().unwrap().len(), 1);
        assert_eq!(
            rec.created_buffers.lock().unwrap()[0].initial_state,
            ResourceState::Common
        );
        assert_eq!(unsafe { com_release(buf_out) }, 0);

        // Buffer with non-UNDEFINED layout returns E_INVALIDARG before host creation
        // (and on capability probe).
        for bad_layout in [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            11,
            0x1234,
        ] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x3001_0000,
                        (&buf_desc as *const D3D12_RESOURCE_DESC) as usize,
                        bad_layout as usize,
                        0,
                        riid,
                        (&mut out as *mut *mut c_void) as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                E_INVALIDARG,
                "buffer layout {bad_layout}"
            );
            assert!(out.is_null());
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x3001_0000,
                        (&buf_desc as *const D3D12_RESOURCE_DESC) as usize,
                        bad_layout as usize,
                        0,
                        riid,
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                E_INVALIDARG,
                "buffer probe layout {bad_layout}"
            );
        }
        assert_eq!(rec.created_buffers.lock().unwrap().len(), 1);

        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );

        // Documented unsupported layouts 11..=30 return E_NOTIMPL before probe/host creation.
        for layout in 11u32..=30u32 {
            let mut out: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x3100_0000,
                        (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                        layout as usize,
                        0,
                        riid,
                        (&mut out as *mut *mut c_void) as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                E_NOTIMPL,
                "texture unsupported layout {layout}"
            );
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x3100_0000,
                        (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                        layout as usize,
                        0,
                        riid,
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                E_NOTIMPL,
                "texture probe unsupported layout {layout}"
            );
        }

        // Unknown numeric layouts return E_INVALIDARG before probe/host creation.
        for layout in [31u32, 0x1234, u32::MAX - 1] {
            let mut out: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x3100_0000,
                        (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                        layout as usize,
                        0,
                        riid,
                        (&mut out as *mut *mut c_void) as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                E_INVALIDARG,
                "texture unknown layout {layout:#x}"
            );
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x3100_0000,
                        (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                        layout as usize,
                        0,
                        riid,
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                E_INVALIDARG,
                "texture probe unknown layout {layout:#x}"
            );
        }
        assert!(rec.created_textures.lock().unwrap().is_empty());
    });
}

#[test]
fn xbox_slot_133_sampled_depth_stencil_and_deny_shader_resource() {
    let rec = Arc::new(RecordingHost::new());
    let host: Arc<dyn HostGpu> = rec.clone();
    with_xbox_device(host, |dev_ptr, f133, _| {
        let riid = (&IID_ID3D12RESOURCE as *const GUID) as usize;

        // Sampleable depth-stencil texture created in D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.
        let sampled_ds = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            128,
            128,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let mut out_sampled: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    0x4000_0000,
                    (&sampled_ds as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE as usize,
                    0,
                    riid,
                    (&mut out_sampled as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert!(!out_sampled.is_null());
        let recorded = rec.created_textures.lock().unwrap()[0];
        assert_eq!(recorded.format, Format::D32FloatS8Uint);
        assert!(recorded.usage.sampled);
        assert!(recorded.usage.depth_stencil);
        assert_eq!(recorded.initial_state, ResourceState::ShaderResource);
        assert_eq!(unsafe { com_release(out_sampled) }, 0);

        // Depth-stencil texture with DENY_SHADER_RESOURCE opts out of sampling.
        let denied_ds = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            128,
            128,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
        );
        let mut out_denied: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f133(
                    dev_ptr,
                    0x4100_0000,
                    (&denied_ds as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as usize,
                    0,
                    riid,
                    (&mut out_denied as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert!(!out_denied.is_null());
        let recorded = rec.created_textures.lock().unwrap()[1];
        assert_eq!(recorded.format, Format::D32FloatS8Uint);
        assert!(!recorded.usage.sampled);
        assert!(recorded.usage.depth_stencil);
        assert_eq!(recorded.initial_state, ResourceState::DepthStencilWrite);
        assert_eq!(unsafe { com_release(out_denied) }, 0);
    });
}

#[test]
fn xbox_slot_133_maps_host_errors() {
    let rec = Arc::new(RecordingHost::new());
    let host: Arc<dyn HostGpu> = rec.clone();
    with_xbox_device(host, |dev_ptr, f133, _| {
        let riid = (&IID_ID3D12RESOURCE as *const GUID) as usize;
        let buf_desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let cases = [
            (GpuError::OutOfMemory, E_OUTOFMEMORY),
            (GpuError::Unsupported("nope"), E_NOTIMPL),
            (GpuError::InvalidArgument("bad"), E_INVALIDARG),
            (GpuError::OutOfRange, E_INVALIDARG),
            (GpuError::DeviceLost, E_FAIL),
        ];
        for (idx, (err, expected_hr)) in cases.into_iter().enumerate() {
            rec.set_fail_create_buffer(Some(err));
            let mut out_b: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x5000_0000usize + idx * 0x1000,
                        (&buf_desc as *const D3D12_RESOURCE_DESC) as usize,
                        D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                        0,
                        riid,
                        (&mut out_b as *mut *mut c_void) as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                expected_hr,
                "buffer host error {err:?}"
            );
            assert!(out_b.is_null());
            rec.set_fail_create_buffer(None);

            rec.set_fail_create_texture(Some(err));
            let mut out_t: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    f133(
                        dev_ptr,
                        0x5100_0000usize + idx * 0x1000,
                        (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                        D3D12_BARRIER_LAYOUT_COMMON as usize,
                        0,
                        riid,
                        (&mut out_t as *mut *mut c_void) as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                expected_hr,
                "texture host error {err:?}"
            );
            assert!(out_t.is_null());
            rec.set_fail_create_texture(None);
        }
    });
}

#[test]
fn xbox_slot_133_texture_subpaths_return_placement_va_and_clean_up_texture_addrs() {
    use nyxia_d3d12::exports::GuestVirtualAllocation;

    let riid = (&IID_ID3D12RESOURCE as *const GUID) as usize;
    let bad_riid = (&bogus_guid() as *const GUID) as usize;

    // 1. Fallback `texture` sub-path (no virtual_allocation_query).
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        with_xbox_device(host, |dev_ptr, f133, _| {
            let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
            let tex_va = 0x0000_0006_1000_0000usize;
            let mut tex_desc = D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                32,
                16,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            );
            tex_desc.mip_levels = 3;
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                f133(
                    dev_ptr,
                    tex_va,
                    (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                    0,
                    riid,
                    (&mut out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            let res = unsafe { &*(out as *const ID3D12Resource) };
            let ResourceHandle::Texture { id: tex_id, format } = res.state.inner.handle else {
                panic!("expected texture handle");
            };
            assert!(res.state.inner.dual_depth_uav.is_none());
            // Fallback path has no `xbox_texture_backing`, so Map returns E_INVALIDARG.
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { ((*res.vtbl).map)(out, 0, std::ptr::null(), &mut mapped) },
                E_INVALIDARG
            );
            assert_eq!(resource_gpu_va(out), tex_va as u64);
            assert!(dev.state.buffer_addrs.resolve(tex_va as u64).is_none());
            let entry = dev
                .state
                .texture_addrs
                .resolve(tex_va as u64)
                .expect("fallback texture must register in texture_addrs");
            assert_eq!(entry.texture_id, tex_id);
            assert_eq!(entry.format, format);
            assert_eq!(entry.width, 32);
            assert_eq!(entry.height, 16);
            assert_eq!(entry.depth_or_array, 1);
            assert_eq!(entry.mip_levels, 3);
            assert_eq!(unsafe { com_release(out) }, 0);
            assert!(dev.state.texture_addrs.resolve(tex_va as u64).is_none());

            // Failed QI cleans up texture_addrs.
            let bad_va = 0x0000_0006_1100_0000usize;
            let mut bad_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                f133(
                    dev_ptr,
                    bad_va,
                    (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                    0,
                    bad_riid,
                    (&mut bad_out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, E_NOINTERFACE);
            assert!(bad_out.is_null());
            assert!(dev.state.texture_addrs.resolve(bad_va as u64).is_none());
            assert!(dev.state.buffer_addrs.resolve(bad_va as u64).is_none());
        });
    }

    // 2. `texture-xbox-uma` sub-path (with virtual_allocation_query + readable guest backing).
    {
        let mut guest_mem = vec![0x5Au8; 64 * 1024];
        let base = guest_mem.as_mut_ptr() as usize;
        let len = guest_mem.len();
        let query: nyxia_d3d12::exports::VirtualAllocationQueryCallback =
            Arc::new(move |addr: usize| {
                if addr >= base && addr < base + len {
                    Some(GuestVirtualAllocation {
                        allocation_base: base,
                        allocation_size: len,
                        region_base: base,
                        region_size: len,
                        committed: true,
                        protection: 0x04, // PAGE_READWRITE
                        is_physical: false,
                    })
                } else {
                    None
                }
            });
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
            .with_virtual_allocation_query(query);
        let _guard = ctx.enter();
        let dev_ptr = create_xbox_device_ptr(&ctx);
        let f133 = slot133_fn(dev_ptr);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

        let mut tex_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        // Exercise mip_levels=0 expansion (16x16 -> 5 mips).
        tex_desc.mip_levels = 0;
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            f133(
                dev_ptr,
                base,
                (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_COMMON as usize,
                0,
                riid,
                (&mut out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        let res = unsafe { &*(out as *const ID3D12Resource) };
        let ResourceHandle::Texture { id: tex_id, format } = res.state.inner.handle else {
            panic!("expected texture handle");
        };
        assert!(res.state.inner.dual_depth_uav.is_none());
        // Confirm `texture-xbox-uma` backing is attached via Map returning `base`.
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(out, 0, std::ptr::null(), &mut mapped) },
            S_OK
        );
        assert_eq!(mapped as usize, base);
        unsafe { ((*res.vtbl).unmap)(out, 0, std::ptr::null()) };

        assert_eq!(resource_gpu_va(out), base as u64);
        assert!(dev.state.buffer_addrs.resolve(base as u64).is_none());
        let entry = dev
            .state
            .texture_addrs
            .resolve(base as u64)
            .expect("texture-xbox-uma must register in texture_addrs");
        assert_eq!(entry.texture_id, tex_id);
        assert_eq!(entry.format, format);
        assert_eq!(entry.width, 16);
        assert_eq!(entry.height, 16);
        assert_eq!(entry.depth_or_array, 1);
        assert_eq!(entry.mip_levels, 5);
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(dev.state.texture_addrs.resolve(base as u64).is_none());

        // Failed QI on texture-xbox-uma cleans up texture_addrs.
        let mut bad_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            f133(
                dev_ptr,
                base,
                (&tex_desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_COMMON as usize,
                0,
                bad_riid,
                (&mut bad_out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(bad_out.is_null());
        assert!(dev.state.texture_addrs.resolve(base as u64).is_none());
        assert!(dev.state.buffer_addrs.resolve(base as u64).is_none());

        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        drop(guest_mem);
    }

    // 3. `texture-dual-depth-uav` sub-path (ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS).
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        with_xbox_device(host, |dev_ptr, f133, _| {
            let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
            let dual_va = 0x0000_0006_2000_0000usize;
            let dual_desc = D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R32_TYPELESS,
                64,
                32,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                f133(
                    dev_ptr,
                    dual_va,
                    (&dual_desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    riid,
                    (&mut out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            let res = unsafe { &*(out as *const ID3D12Resource) };
            let ResourceHandle::Texture { id: tex_id, format } = res.state.inner.handle else {
                panic!("expected dual depth+UAV texture handle");
            };
            assert!(res.state.inner.dual_depth_uav.is_some());
            assert_eq!(format, Format::D32Float);
            assert_eq!(resource_gpu_va(out), dual_va as u64);
            assert!(dev.state.buffer_addrs.resolve(dual_va as u64).is_none());
            let entry = dev
                .state
                .texture_addrs
                .resolve(dual_va as u64)
                .expect("texture-dual-depth-uav must register in texture_addrs");
            assert_eq!(entry.texture_id, tex_id);
            assert_eq!(entry.format, Format::D32Float);
            assert_eq!(entry.width, 64);
            assert_eq!(entry.height, 32);
            assert!(
                dev.state
                    .dual_depth_uav_textures
                    .read()
                    .unwrap()
                    .contains_key(&tex_id)
            );
            assert_eq!(unsafe { com_release(out) }, 0);
            assert!(dev.state.texture_addrs.resolve(dual_va as u64).is_none());
            assert!(
                !dev.state
                    .dual_depth_uav_textures
                    .read()
                    .unwrap()
                    .contains_key(&tex_id)
            );

            // Failed QI cleans up both texture_addrs and dual_depth_uav_textures.
            let bad_va = 0x0000_0006_2100_0000usize;
            let mut bad_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                f133(
                    dev_ptr,
                    bad_va,
                    (&dual_desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    bad_riid,
                    (&mut bad_out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, E_NOINTERFACE);
            assert!(bad_out.is_null());
            assert!(dev.state.texture_addrs.resolve(bad_va as u64).is_none());
            assert!(dev.state.dual_depth_uav_textures.read().unwrap().is_empty());
        });
    }
}

#[test]
fn xbox_slot_133_expands_a_zero_mip_count_on_every_texture_path() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    with_xbox_device(host, |dev_ptr, f133, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        // 64x32 has seven mip levels.
        for (va, format, flags) in [
            (
                0x0000_0006_3000_0000usize,
                DXGI_FORMAT_R32_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ),
            (
                0x0000_0006_3100_0000usize,
                DXGI_FORMAT_R32_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ),
        ] {
            let mut desc = D3D12_RESOURCE_DESC::texture_2d(format, 64, 32, flags);
            desc.mip_levels = 0;
            let mut out: *mut c_void = std::ptr::null_mut();
            // SAFETY: Synthetic descriptor and writable out pointer.
            let hr = unsafe {
                f133(
                    dev_ptr,
                    va,
                    (&desc as *const D3D12_RESOURCE_DESC) as usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    (&IID_ID3D12RESOURCE as *const GUID) as usize,
                    (&mut out as *mut *mut c_void) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            assert_eq!(resource_desc(out).mip_levels, 7);
            let entry = dev
                .state
                .texture_addrs
                .resolve(va as u64)
                .expect("the texture is registered at its address");
            assert_eq!(entry.mip_levels, 7, "the host texture has the full chain");
            // SAFETY: `out` is a live resource released once.
            assert_eq!(unsafe { com_release(out) }, 0);
        }
    });
}
