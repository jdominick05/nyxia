//! Synthetic tests for M8N issue #154: Xbox-origin device discovery slot 133
//! (`CreatePlacedResourceX`).
//!
//! All VAs, descriptors, and GUIDs are synthetic; no live title data is used.

use std::ffi::c_void;
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE11, IID_ID3D12OBJECT,
    IID_ID3D12RESOURCE, IUnknownVtbl, S_FALSE, S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device};
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_R8G8B8A8_UNORM,
};
use nyxia_d3d12::xbox_device::{discovery_vtbl, discovery_vtbl_xbox};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

type Slot133Fn = unsafe extern "win64" fn(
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
) -> i32;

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
    unsafe { ((*res.vtbl).get_desc)(ptr) }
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
        let generic = discovery_vtbl().slots[(133 - 80) as usize] as usize;
        let xbox = discovery_vtbl_xbox().slots[(133 - 80) as usize] as usize;
        assert_eq!(raw133, xbox);
        assert_ne!(raw133, generic);
        // Other discovery slots remain generic E_NOTIMPL stubs.
        let raw132 = unsafe { *vtbl.add(132) };
        assert_eq!(raw132, discovery_vtbl().slots[(132 - 80) as usize] as usize);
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
                D3D12_RESOURCE_STATE_GENERIC_READ as usize,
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
                D3D12_RESOURCE_STATE_GENERIC_READ as usize,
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
                D3D12_RESOURCE_STATE_GENERIC_READ as usize,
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

        // Valid 2D texture creation: descriptor preserved, GPU VA reports 0.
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
                D3D12_RESOURCE_STATE_RENDER_TARGET as usize,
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
        assert_eq!(resource_gpu_va(tex_out), 0);
        assert!(dev.state.buffer_addrs.resolve(tex_va as u64).is_none());
        assert_eq!(unsafe { com_release(tex_out) }, 0);

        // Capability probe: valid desc with null out pointer returns S_FALSE and
        // does not register a buffer address.
        let probe_va = 0x0000_0005_0000_0000usize;
        let hr = unsafe {
            f133(
                dev_ptr,
                probe_va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_RESOURCE_STATE_GENERIC_READ as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
                    D3D12_RESOURCE_STATE_COMMON as usize,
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
