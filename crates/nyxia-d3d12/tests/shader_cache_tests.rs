//! Clean-room synthetic tests for M8K: `ID3D12Device9::CreateShaderCacheSession` (slot 73,
//! Windows-origin public ABI), the minimal `ID3D12ShaderCacheSession` COM object, the
//! Xbox-origin slot-73 console `CreateCommandListX` extension, shader-cache feature support,
//! and tracing.
//!
//! All descriptors, GUIDs, and buffers are synthetic; no third-party or title data is used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of, transmute};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_LIST,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12DEVICE11, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12HEAP,
    IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12SHADER_CACHE_SESSION, IID_IUNKNOWN,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::ID3D12Device;
use nyxia_d3d12::dxgi::DXGI_ERROR_NOT_FOUND;
use nyxia_d3d12::shader_cache::{
    DXGI_ERROR_ALREADY_EXISTS, DXGI_ERROR_CACHE_FULL, ID3D12ShaderCacheSession,
    ID3D12ShaderCacheSessionVtbl,
};
use nyxia_d3d12::trace::{
    format_create_shader_cache_session_trace, format_guid, format_iid, format_iid_bytes,
    format_xbox_create_command_list_trace, guid_to_bytes, iid_name,
    trace_create_shader_cache_session, trace_xbox_create_command_list,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FEATURE,
    D3D12_FEATURE_DATA_SHADER_CACHE, D3D12_FEATURE_SHADER_CACHE,
    D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED, D3D12_SHADER_CACHE_FLAG_NONE,
    D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR, D3D12_SHADER_CACHE_MODE_DISK,
    D3D12_SHADER_CACHE_MODE_MEMORY, D3D12_SHADER_CACHE_SESSION_DESC,
    D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE,
    D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE,
    D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE, D3D12_SHADER_CACHE_SUPPORT_LIBRARY,
    D3D12_SHADER_CACHE_SUPPORT_NONE, D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR,
    D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE, D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

/// Serializes tests that allocate or release `ID3D12ShaderCacheSession` objects so the
/// allocator cannot reuse a just-freed address in `ACTIVE_SESSIONS` across stale-pointer checks.
static SESSION_TEST_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy)]
enum TestOrigin {
    Windows,
    Xbox,
}

fn synthetic_guid(seed: u8) -> GUID {
    GUID::new(
        0x0123_4567,
        0x89ab,
        0xcdef,
        [seed, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
    )
}

fn bogus_guid() -> GUID {
    GUID::new(0xdead_beef, 0x1234, 0x5678, [9, 8, 7, 6, 5, 4, 3, 2])
}

fn desc_memory() -> D3D12_SHADER_CACHE_SESSION_DESC {
    D3D12_SHADER_CACHE_SESSION_DESC {
        identifier: synthetic_guid(1),
        mode: D3D12_SHADER_CACHE_MODE_MEMORY,
        flags: D3D12_SHADER_CACHE_FLAG_NONE,
        maximum_in_memory_cache_size_bytes: 0x1000,
        maximum_in_memory_cache_entries: 16,
        maximum_value_file_size_bytes: 0x10000,
        version: 7,
    }
}

fn desc_disk() -> D3D12_SHADER_CACHE_SESSION_DESC {
    D3D12_SHADER_CACHE_SESSION_DESC {
        identifier: synthetic_guid(2),
        mode: D3D12_SHADER_CACHE_MODE_DISK,
        flags: D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR,
        maximum_in_memory_cache_size_bytes: 0x2000,
        maximum_in_memory_cache_entries: 32,
        maximum_value_file_size_bytes: 0x20000,
        version: 9,
    }
}

type CreateShaderCacheSessionFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_SHADER_CACHE_SESSION_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);
type FindValueFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *mut c_void, *mut u32) -> HRESULT
);
type StoreValueFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *const c_void, u32) -> HRESULT
);
type GetDescFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_SHADER_CACHE_SESSION_DESC
);
type XboxCreateCommandListXFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

#[repr(C, align(8))]
struct GuardedDesc {
    value: D3D12_SHADER_CACHE_SESSION_DESC,
    trailing: [u8; 16],
}

#[repr(C, align(8))]
struct XboxCommandListDesc {
    words: [u32; 4],
}

#[repr(C, align(8))]
struct GuardedBytes<const N: usize>([u8; N]);

fn create_device_ptr(origin: TestOrigin) -> *mut c_void {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = match origin {
        TestOrigin::Windows => unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &IID_ID3D12DEVICE11,
                &mut dev_ptr,
            )
        },
        TestOrigin::Xbox => {
            let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &riid,
                    &mut dev_ptr,
                )
            }
        }
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

fn create_session_fn(dev_ptr: *mut c_void) -> CreateShaderCacheSessionFn {
    // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer whose slot 73 is the public
    // Windows-origin `CreateShaderCacheSession` four-register ABI.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let slot = unsafe { (*dev.vtbl).create_shader_cache_session };
    unsafe { transmute(slot) }
}

fn xbox_create_command_list_fn(dev_ptr: *mut c_void) -> XboxCreateCommandListXFn {
    // SAFETY: `dev_ptr` is a live Xbox-origin `ID3D12Device` COM pointer whose slot 73 is the
    // observed console `CreateCommandListX` six-argument ABI.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let slot = unsafe { (*dev.vtbl).create_shader_cache_session };
    unsafe { transmute(slot) }
}

fn create_allocator_ptr(dev_ptr: *mut c_void, ty: u32) -> *mut c_void {
    // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer and `alloc` is writable storage.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut alloc: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_allocator)(
            dev_ptr,
            ty,
            &IID_ID3D12COMMAND_ALLOCATOR,
            &mut alloc,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!alloc.is_null());
    alloc
}

fn command_list_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live `ID3D12GraphicsCommandList` COM pointer.
    let list = unsafe { &*(ptr as *const ID3D12GraphicsCommandList) };
    list.ref_count()
}

fn command_list_type(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live `ID3D12GraphicsCommandList` COM pointer.
    let list = unsafe { &*(ptr as *const ID3D12GraphicsCommandList) };
    unsafe { ((*list.vtbl).get_type)(ptr) }
}

fn raw_dev_vtbl(dev_ptr: *mut c_void) -> *const usize {
    // SAFETY: `dev_ptr` is a live COM object whose first word is its vtable pointer.
    unsafe { *(dev_ptr as *const *const usize) }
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

fn create_session(
    create: CreateShaderCacheSessionFn,
    dev_ptr: *mut c_void,
    desc: &D3D12_SHADER_CACHE_SESSION_DESC,
    riid: *const GUID,
) -> (HRESULT, *mut c_void) {
    let mut session_ptr = 0x1234usize as *mut c_void;
    let hr = unsafe { create(dev_ptr, desc, riid, &mut session_ptr) };
    (hr, session_ptr)
}

fn session_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live `ID3D12ShaderCacheSession` COM pointer.
    let session = unsafe { &*(ptr as *const ID3D12ShaderCacheSession) };
    session.ref_count()
}

fn session_get_desc_fn(ptr: *mut c_void) -> GetDescFn {
    // SAFETY: `ptr` is a live `ID3D12ShaderCacheSession` COM pointer.
    let session = unsafe { &*(ptr as *const ID3D12ShaderCacheSession) };
    unsafe { (*session.vtbl).get_desc }
}

fn session_get_desc_this_first(
    sess_ptr: *mut c_void,
    out: *mut c_void,
) -> *mut D3D12_SHADER_CACHE_SESSION_DESC {
    let get_desc = session_get_desc_fn(sess_ptr);
    unsafe { get_desc(sess_ptr, out) }
}

fn session_find_fn(ptr: *mut c_void) -> FindValueFn {
    // SAFETY: `ptr` is a live `ID3D12ShaderCacheSession` COM pointer.
    let session = unsafe { &*(ptr as *const ID3D12ShaderCacheSession) };
    unsafe { (*session.vtbl).find_value }
}

fn session_store_fn(ptr: *mut c_void) -> StoreValueFn {
    // SAFETY: `ptr` is a live `ID3D12ShaderCacheSession` COM pointer.
    let session = unsafe { &*(ptr as *const ID3D12ShaderCacheSession) };
    unsafe { (*session.vtbl).store_value }
}

fn session_state_desc(ptr: *mut c_void) -> D3D12_SHADER_CACHE_SESSION_DESC {
    // SAFETY: `ptr` is a live `ID3D12ShaderCacheSession` COM pointer.
    let session = unsafe { &*(ptr as *const ID3D12ShaderCacheSession) };
    session.state.desc
}

fn session_delete_on_destroy(ptr: *mut c_void) -> bool {
    // SAFETY: `ptr` is a live `ID3D12ShaderCacheSession` COM pointer.
    let session = unsafe { &*(ptr as *const ID3D12ShaderCacheSession) };
    session.state.delete_on_destroy.load(Ordering::Acquire)
}

fn session_vtbl_ptr(ptr: *mut c_void) -> *const ID3D12ShaderCacheSessionVtbl {
    // SAFETY: `ptr` is a live COM object whose first word is its vtable pointer.
    unsafe { *(ptr as *const *const ID3D12ShaderCacheSessionVtbl) }
}

fn session_vtbl_identity(ptr: *mut c_void) -> usize {
    // SAFETY: `ptr` is a live COM object whose first word is its vtable pointer.
    unsafe { *(ptr as *const *const usize) as usize }
}

fn store(sess_ptr: *mut c_void, store_fn: StoreValueFn, key: &[u8], value: &[u8]) -> HRESULT {
    unsafe {
        store_fn(
            sess_ptr,
            key.as_ptr().cast(),
            key.len() as u32,
            value.as_ptr().cast(),
            value.len() as u32,
        )
    }
}

fn find(sess_ptr: *mut c_void, find_fn: FindValueFn, key: &[u8]) -> Option<Vec<u8>> {
    let mut size = 0u32;
    let hr = unsafe {
        find_fn(
            sess_ptr,
            key.as_ptr().cast(),
            key.len() as u32,
            std::ptr::null_mut(),
            &mut size,
        )
    };
    match hr {
        S_OK => {
            let mut buffer = vec![0u8; size as usize];
            let mut capacity = size;
            let hr2 = unsafe {
                find_fn(
                    sess_ptr,
                    key.as_ptr().cast(),
                    key.len() as u32,
                    buffer.as_mut_ptr().cast(),
                    &mut capacity,
                )
            };
            assert_eq!(hr2, S_OK);
            assert_eq!(capacity, size);
            buffer.truncate(capacity as usize);
            Some(buffer)
        }
        DXGI_ERROR_NOT_FOUND => None,
        other => panic!("unexpected FindValue HRESULT {other:#x}"),
    }
}

fn check_feature_support(
    dev_ptr: *mut c_void,
    feature: D3D12_FEATURE,
    data: *mut c_void,
    size: u32,
) -> HRESULT {
    // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    unsafe { ((*dev.vtbl).check_feature_support)(dev_ptr, feature, data, size) }
}

#[test]
fn constants_layout_and_iid_match_public_sdk() {
    assert_eq!(D3D12_SHADER_CACHE_MODE_MEMORY, 0);
    assert_eq!(D3D12_SHADER_CACHE_MODE_DISK, 1);
    assert_eq!(D3D12_SHADER_CACHE_FLAG_NONE, 0);
    assert_eq!(D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED, 0x1);
    assert_eq!(D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR, 0x2);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_NONE, 0);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO, 0x1);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_LIBRARY, 0x2);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE, 0x4);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE, 0x8);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE, 0x10);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR, 0x20);
    assert_eq!(D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE, 0x40);
    assert_eq!(D3D12_FEATURE_SHADER_CACHE, 19);

    assert_eq!(size_of::<D3D12_SHADER_CACHE_SESSION_DESC>(), 48);
    assert_eq!(align_of::<D3D12_SHADER_CACHE_SESSION_DESC>(), 8);
    assert_eq!(offset_of!(D3D12_SHADER_CACHE_SESSION_DESC, identifier), 0);
    assert_eq!(offset_of!(D3D12_SHADER_CACHE_SESSION_DESC, mode), 16);
    assert_eq!(offset_of!(D3D12_SHADER_CACHE_SESSION_DESC, flags), 20);
    assert_eq!(
        offset_of!(
            D3D12_SHADER_CACHE_SESSION_DESC,
            maximum_in_memory_cache_size_bytes
        ),
        24
    );
    assert_eq!(
        offset_of!(
            D3D12_SHADER_CACHE_SESSION_DESC,
            maximum_in_memory_cache_entries
        ),
        28
    );
    assert_eq!(
        offset_of!(
            D3D12_SHADER_CACHE_SESSION_DESC,
            maximum_value_file_size_bytes
        ),
        32
    );
    assert_eq!(offset_of!(D3D12_SHADER_CACHE_SESSION_DESC, version), 40);
    assert_eq!(
        D3D12_SHADER_CACHE_SESSION_DESC::default(),
        D3D12_SHADER_CACHE_SESSION_DESC {
            identifier: GUID::new(0, 0, 0, [0; 8]),
            mode: 0,
            flags: 0,
            maximum_in_memory_cache_size_bytes: 0,
            maximum_in_memory_cache_entries: 0,
            maximum_value_file_size_bytes: 0,
            version: 0,
        }
    );
    assert_eq!(size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>(), 4);

    let expected_iid = GUID::new(
        0x28e2_495d,
        0x0f64,
        0x4ae4,
        [0xa6, 0xec, 0x12, 0x92, 0x55, 0xdc, 0x49, 0xa8],
    );
    assert_eq!(IID_ID3D12SHADER_CACHE_SESSION, expected_iid);
    assert_eq!(
        guid_to_bytes(&IID_ID3D12SHADER_CACHE_SESSION),
        [
            0x5d, 0x49, 0xe2, 0x28, 0x64, 0x0f, 0xe4, 0x4a, 0xa6, 0xec, 0x12, 0x92, 0x55, 0xdc,
            0x49, 0xa8,
        ]
    );
    assert_eq!(
        format_guid(&expected_iid),
        "28e2495d-0f64-4ae4-a6ec-129255dc49a8"
    );
    assert_eq!(
        format_iid_bytes(Some(guid_to_bytes(&IID_ID3D12SHADER_CACHE_SESSION))),
        "5d49e228640fe44aa6ec129255dc49a8"
    );
    assert_eq!(
        iid_name(&IID_ID3D12SHADER_CACHE_SESSION),
        Some("ID3D12ShaderCacheSession")
    );
    assert_eq!(
        format_iid(Some(&IID_ID3D12SHADER_CACHE_SESSION)),
        "ID3D12ShaderCacheSession {28e2495d-0f64-4ae4-a6ec-129255dc49a8}"
    );

    assert_eq!(size_of::<ID3D12ShaderCacheSessionVtbl>(), 96);
    assert_eq!(align_of::<ID3D12ShaderCacheSessionVtbl>(), 8);
    assert_eq!(offset_of!(ID3D12ShaderCacheSessionVtbl, unknown), 0);
    assert_eq!(
        offset_of!(ID3D12ShaderCacheSessionVtbl, get_private_data),
        24
    );
    assert_eq!(
        offset_of!(ID3D12ShaderCacheSessionVtbl, set_private_data),
        32
    );
    assert_eq!(
        offset_of!(ID3D12ShaderCacheSessionVtbl, set_private_data_interface),
        40
    );
    assert_eq!(offset_of!(ID3D12ShaderCacheSessionVtbl, set_name), 48);
    assert_eq!(offset_of!(ID3D12ShaderCacheSessionVtbl, get_device), 56);
    assert_eq!(offset_of!(ID3D12ShaderCacheSessionVtbl, find_value), 64);
    assert_eq!(offset_of!(ID3D12ShaderCacheSessionVtbl, store_value), 72);
    assert_eq!(
        offset_of!(ID3D12ShaderCacheSessionVtbl, set_delete_on_destroy),
        80
    );
    assert_eq!(offset_of!(ID3D12ShaderCacheSessionVtbl, get_desc), 88);

    assert_eq!(DXGI_ERROR_ALREADY_EXISTS, 0x887A_0036_u32 as i32);
    assert_eq!(DXGI_ERROR_CACHE_FULL, 0x887A_0034_u32 as i32);
    assert_eq!(DXGI_ERROR_NOT_FOUND, 0x887A_0002_u32 as i32);
}

#[test]
fn create_session_succeeds_on_windows_origin() {
    let _session_guard = SESSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let create = create_session_fn(dev_ptr);
        let desc = desc_memory();

        let (hr, session_ptr) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        assert!(!session_ptr.is_null());
        assert_ne!(session_ptr, 0x1234usize as *mut c_void);
        assert_eq!(session_ref_count(session_ptr), 1);

        let mut out = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let out_ptr = std::ptr::from_mut(&mut out);
        assert_eq!(
            session_get_desc_this_first(session_ptr, out_ptr.cast()),
            out_ptr
        );
        assert_eq!(out, desc);

        for iid in [
            IID_ID3D12SHADER_CACHE_SESSION,
            IID_IUNKNOWN,
            IID_ID3D12OBJECT,
            IID_ID3D12DEVICE_CHILD,
        ] {
            let mut qi_out = 0x9999usize as *mut c_void;
            assert_eq!(com_qi(session_ptr, &iid, &mut qi_out), S_OK);
            assert_eq!(qi_out, session_ptr);
            assert_eq!(session_ref_count(session_ptr), 2);
            assert_eq!(unsafe { com_release(qi_out) }, 1);
            assert_eq!(session_ref_count(session_ptr), 1);
        }
        for iid in [bogus_guid(), IID_ID3D12PAGEABLE] {
            let mut qi_out = 0x9999usize as *mut c_void;
            assert_eq!(com_qi(session_ptr, &iid, &mut qi_out), E_NOINTERFACE);
            assert!(qi_out.is_null());
            assert_eq!(session_ref_count(session_ptr), 1);
        }

        // Mode DISK + known flags are accepted and round-trip verbatim via GetDesc.
        let disk_desc = desc_disk();
        let (disk_hr, disk_ptr) =
            create_session(create, dev_ptr, &disk_desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(disk_hr, S_OK);
        assert!(!disk_ptr.is_null());
        let mut disk_out = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let disk_out_ptr = std::ptr::from_mut(&mut disk_out);
        assert_eq!(
            session_get_desc_this_first(disk_ptr, disk_out_ptr.cast()),
            disk_out_ptr
        );
        assert_eq!(disk_out, disk_desc);
        assert_eq!(unsafe { com_release(disk_ptr) }, 0);

        // Raw slot-73 dispatch path with the canonical win64 ABI.
        let raw_vtbl = raw_dev_vtbl(dev_ptr);
        let raw_create: CreateShaderCacheSessionFn = unsafe { transmute(*raw_vtbl.add(73)) };
        let mut raw_session = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                raw_create(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12SHADER_CACHE_SESSION,
                    &mut raw_session,
                )
            },
            S_OK
        );
        assert!(!raw_session.is_null());
        assert_eq!(session_ref_count(raw_session), 1);
        let mut usable = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let usable_ptr = std::ptr::from_mut(&mut usable);
        assert_eq!(
            session_get_desc_this_first(raw_session, usable_ptr.cast()),
            usable_ptr
        );
        assert_eq!(usable, desc);
        assert_eq!(unsafe { com_release(raw_session) }, 0);

        assert_eq!(unsafe { com_release(session_ptr) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn create_session_validation_output_zeroing_and_riid_conventions() {
    let _session_guard = SESSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let create = create_session_fn(dev_ptr);
        let desc = desc_memory();

        // Null ppvSession -> E_POINTER before any other argument is read.
        assert_eq!(
            unsafe {
                create(
                    dev_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_POINTER
        );
        assert_eq!(
            unsafe {
                create(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_POINTER
        );

        // Misaligned ppvSession -> E_INVALIDARG and no write.
        let mut guard = GuardedBytes([0xA5u8; 32]);
        let misaligned_out = unsafe { guard.0.as_mut_ptr().add(1).cast::<*mut c_void>() };
        assert_eq!(
            unsafe {
                create(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12SHADER_CACHE_SESSION,
                    misaligned_out,
                )
            },
            E_INVALIDARG
        );
        assert!(guard.0.iter().all(|&b| b == 0xA5));

        // Null pDesc -> E_INVALIDARG and output zeroed.
        let mut out = 0x7777usize as *mut c_void;
        assert_eq!(
            unsafe {
                create(
                    dev_ptr,
                    std::ptr::null(),
                    &IID_ID3D12SHADER_CACHE_SESSION,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Null this -> E_INVALIDARG and output zeroed.
        let mut out = 0x7777usize as *mut c_void;
        assert_eq!(
            unsafe {
                create(
                    std::ptr::null_mut(),
                    &desc,
                    &IID_ID3D12SHADER_CACHE_SESSION,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Fabricated sentinel this with sentinel desc/riid pointers (never dereferenced).
        let mut out = 0x7777usize as *mut c_void;
        let sentinel_desc = 0x1001usize as *const D3D12_SHADER_CACHE_SESSION_DESC;
        let sentinel_riid = 0x2002usize as *const GUID;
        assert_eq!(
            unsafe {
                create(
                    0x1001_0000usize as *mut c_void,
                    sentinel_desc,
                    sentinel_riid,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        for mode in [2u32, u32::MAX] {
            let mut bad = desc;
            bad.mode = mode;
            let mut out = 0x7777usize as *mut c_void;
            assert_eq!(
                unsafe { create(dev_ptr, &bad, &IID_ID3D12SHADER_CACHE_SESSION, &mut out) },
                E_INVALIDARG
            );
            assert!(out.is_null());
        }
        for flags in [0x4u32, u32::MAX] {
            let mut bad = desc;
            bad.flags = flags;
            let mut out = 0x7777usize as *mut c_void;
            assert_eq!(
                unsafe { create(dev_ptr, &bad, &IID_ID3D12SHADER_CACHE_SESSION, &mut out) },
                E_INVALIDARG
            );
            assert!(out.is_null());
        }

        // Misaligned descriptor and riid pointers are copied safely with unaligned reads.
        let expected = desc_disk();
        let mut desc_buf = GuardedBytes([0xA5u8; 64]);
        unsafe {
            std::ptr::write_unaligned(
                desc_buf
                    .0
                    .as_mut_ptr()
                    .add(1)
                    .cast::<D3D12_SHADER_CACHE_SESSION_DESC>(),
                expected,
            );
        }
        let mut riid_buf = GuardedBytes([0x5Au8; 32]);
        unsafe {
            std::ptr::write_unaligned(
                riid_buf.0.as_mut_ptr().add(1).cast::<GUID>(),
                IID_ID3D12SHADER_CACHE_SESSION,
            );
        }
        let misaligned_desc = unsafe {
            desc_buf
                .0
                .as_ptr()
                .add(1)
                .cast::<D3D12_SHADER_CACHE_SESSION_DESC>()
        };
        let misaligned_riid = unsafe { riid_buf.0.as_ptr().add(1).cast::<GUID>() };
        let mut out = std::ptr::null_mut();
        assert_eq!(
            unsafe { create(dev_ptr, misaligned_desc, misaligned_riid, &mut out) },
            S_OK
        );
        assert!(!out.is_null());
        let mut got = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let got_ptr = std::ptr::from_mut(&mut got);
        assert_eq!(session_get_desc_this_first(out, got_ptr.cast()), got_ptr);
        assert_eq!(got, expected);
        let mut qi_out = std::ptr::null_mut();
        assert_eq!(
            com_qi(out, &IID_ID3D12SHADER_CACHE_SESSION, &mut qi_out),
            S_OK
        );
        assert_eq!(unsafe { com_release(qi_out) }, 1);
        assert_eq!(unsafe { com_release(out) }, 0);

        // Null riid -> S_OK raw pointer convention.
        let (hr, raw_ptr) = create_session(create, dev_ptr, &desc, std::ptr::null());
        assert_eq!(hr, S_OK);
        assert!(!raw_ptr.is_null());
        let mut qi_out = std::ptr::null_mut();
        assert_eq!(com_qi(raw_ptr, &IID_IUNKNOWN, &mut qi_out), S_OK);
        assert_eq!(qi_out, raw_ptr);
        assert_eq!(unsafe { com_release(qi_out) }, 1);
        assert_eq!(unsafe { com_release(raw_ptr) }, 0);

        // Unsupported riid -> E_NOINTERFACE, output zeroed, local session dropped.
        for iid in [bogus_guid(), IID_ID3D12HEAP] {
            let mut out = 0x7777usize as *mut c_void;
            assert_eq!(
                unsafe { create(dev_ptr, &desc, &iid, &mut out) },
                E_NOINTERFACE
            );
            assert!(out.is_null());
        }
        // Session creation still succeeds after refused QI (no leaked live registry entry).
        let (hr, after_ptr) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        assert_eq!(unsafe { com_release(after_ptr) }, 0);

        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn session_get_desc_roundtrips_both_sret_orders_and_refuses_unsafe_targets() {
    let _session_guard = SESSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let create = create_session_fn(dev_ptr);
        let desc = desc_disk();
        let (hr, sess_ptr) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        let get_desc_fn = session_get_desc_fn(sess_ptr);

        let mut guard = GuardedDesc {
            value: D3D12_SHADER_CACHE_SESSION_DESC::default(),
            trailing: [0x5A; 16],
        };
        let out_ptr = std::ptr::from_mut(&mut guard.value);
        assert_eq!(unsafe { get_desc_fn(sess_ptr, out_ptr.cast()) }, out_ptr);
        assert_eq!(guard.value, desc);
        assert!(guard.trailing.iter().all(|&b| b == 0x5A));

        guard.value = D3D12_SHADER_CACHE_SESSION_DESC::default();
        guard.trailing = [0x5A; 16];
        let out_ptr = std::ptr::from_mut(&mut guard.value);
        assert_eq!(unsafe { get_desc_fn(out_ptr.cast(), sess_ptr) }, out_ptr);
        assert_eq!(guard.value, desc);
        assert!(guard.trailing.iter().all(|&b| b == 0x5A));

        // Raw vtable slot 11 typed call matches both orders.
        let raw_vtbl = unsafe { *(sess_ptr as *const *const usize) };
        let raw_get_desc: GetDescFn = unsafe { transmute(*raw_vtbl.add(11)) };
        let mut raw_out = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let raw_out_ptr = std::ptr::from_mut(&mut raw_out);
        assert_eq!(
            unsafe { raw_get_desc(sess_ptr, raw_out_ptr.cast()) },
            raw_out_ptr
        );
        assert_eq!(raw_out, desc);
        raw_out = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let raw_out_ptr = std::ptr::from_mut(&mut raw_out);
        assert_eq!(
            unsafe { raw_get_desc(raw_out_ptr.cast(), sess_ptr) },
            raw_out_ptr
        );
        assert_eq!(raw_out, desc);

        // Null result in either order -> null.
        assert!(unsafe { get_desc_fn(sess_ptr, std::ptr::null_mut()) }.is_null());
        assert!(unsafe { get_desc_fn(std::ptr::null_mut(), sess_ptr) }.is_null());
        assert!(unsafe { get_desc_fn(std::ptr::null_mut(), std::ptr::null_mut()) }.is_null());

        // Misaligned result sentinel and guarded misaligned buffer -> null and no write.
        let sentinel = 0x1001usize as *mut c_void;
        assert!(unsafe { get_desc_fn(sess_ptr, sentinel) }.is_null());
        assert!(unsafe { get_desc_fn(sentinel, sess_ptr) }.is_null());
        let mut misaligned_guard = GuardedBytes([0xA5u8; 64]);
        let misaligned_ptr = unsafe { misaligned_guard.0.as_mut_ptr().add(1).cast::<c_void>() };
        assert!(unsafe { get_desc_fn(sess_ptr, misaligned_ptr) }.is_null());
        assert!(unsafe { get_desc_fn(misaligned_ptr, sess_ptr) }.is_null());
        assert!(misaligned_guard.0.iter().all(|&b| b == 0xA5));

        // Unregistered fabricated session pointer with valid out -> null and out unchanged.
        let mut sentinel_value = desc;
        sentinel_value.version = 0xDEAD_BEEF;
        let mut refuse_out = GuardedDesc {
            value: sentinel_value,
            trailing: [0x33; 16],
        };
        let refuse_out_ptr = std::ptr::from_mut(&mut refuse_out.value);
        let fake = 0x2002_0000usize as *mut c_void;
        assert!(unsafe { get_desc_fn(refuse_out_ptr.cast(), fake) }.is_null());
        assert!(unsafe { get_desc_fn(fake, refuse_out_ptr.cast()) }.is_null());
        assert_eq!(refuse_out.value, sentinel_value);
        assert!(refuse_out.trailing.iter().all(|&b| b == 0x33));

        // Two live sessions -> refused, neither session header or state changes.
        let disk_desc = desc_memory();
        let (hr_b, sess_b_ptr) =
            create_session(create, dev_ptr, &disk_desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr_b, S_OK);
        let a_vtbl = session_vtbl_identity(sess_ptr);
        let b_vtbl = session_vtbl_identity(sess_b_ptr);
        assert!(unsafe { get_desc_fn(sess_ptr, sess_b_ptr) }.is_null());
        assert!(unsafe { get_desc_fn(sess_b_ptr, sess_ptr) }.is_null());
        assert!(unsafe { get_desc_fn(sess_ptr, sess_ptr) }.is_null());
        assert_eq!(session_vtbl_identity(sess_ptr), a_vtbl);
        assert_eq!(session_vtbl_identity(sess_b_ptr), b_vtbl);
        assert_eq!(session_ref_count(sess_ptr), 1);
        assert_eq!(session_ref_count(sess_b_ptr), 1);
        assert_eq!(session_state_desc(sess_ptr), desc);
        assert_eq!(session_state_desc(sess_b_ptr), disk_desc);
        assert_eq!(unsafe { com_release(sess_b_ptr) }, 0);

        // After final release, the stale pointer is refused without deref or output write.
        let (hr_c, sess_c_ptr) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr_c, S_OK);
        let get_desc_c = session_get_desc_fn(sess_c_ptr);
        assert_eq!(unsafe { com_release(sess_c_ptr) }, 0);
        let mut stale_value = desc;
        stale_value.version = 0xAAAA;
        let mut stale_out = GuardedDesc {
            value: stale_value,
            trailing: [0x44; 16],
        };
        let stale_out_ptr = std::ptr::from_mut(&mut stale_out.value);
        assert!(unsafe { get_desc_c(stale_out_ptr.cast(), sess_c_ptr) }.is_null());
        assert!(unsafe { get_desc_c(sess_c_ptr, stale_out_ptr.cast()) }.is_null());
        assert_eq!(stale_out.value, stale_value);
        assert!(stale_out.trailing.iter().all(|&b| b == 0x44));

        assert_eq!(unsafe { com_release(sess_ptr) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn session_find_store_two_call_pattern_and_error_codes() {
    let _session_guard = SESSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let create = create_session_fn(dev_ptr);
        let mut desc = desc_memory();
        desc.maximum_in_memory_cache_size_bytes = 0x1000;
        desc.maximum_in_memory_cache_entries = 16;
        let (hr, sess_ptr) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        let find_fn = session_find_fn(sess_ptr);
        let store_fn = session_store_fn(sess_ptr);

        let missing_key = b"missing";
        let mut guard_value = [0xCCu8; 32];
        let mut size = 123u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    missing_key.as_ptr().cast(),
                    missing_key.len() as u32,
                    guard_value.as_mut_ptr().cast(),
                    &mut size,
                )
            },
            DXGI_ERROR_NOT_FOUND
        );
        assert_eq!(size, 123);
        assert!(guard_value.iter().all(|&b| b == 0xCC));
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    missing_key.as_ptr().cast(),
                    missing_key.len() as u32,
                    std::ptr::null_mut(),
                    &mut size,
                )
            },
            DXGI_ERROR_NOT_FOUND
        );
        assert_eq!(size, 123);

        let key_alpha = b"alpha";
        let value_hello = b"hello-world";
        let value_other = b"other";
        assert_eq!(store(sess_ptr, store_fn, key_alpha, value_hello), S_OK);
        assert_eq!(
            store(sess_ptr, store_fn, key_alpha, value_other),
            DXGI_ERROR_ALREADY_EXISTS
        );

        // Two-call pattern: size query with null pValue.
        let mut required = 0u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    std::ptr::null_mut(),
                    &mut required,
                )
            },
            S_OK
        );
        assert_eq!(required, value_hello.len() as u32);

        // Hit with capacity 0 and non-null buffer -> size set, buffer untouched.
        let mut data = [0xABu8; 32];
        let mut capacity = 0u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    data.as_mut_ptr().cast(),
                    &mut capacity,
                )
            },
            S_OK
        );
        assert_eq!(capacity, value_hello.len() as u32);
        assert!(data.iter().all(|&b| b == 0xAB));

        // Hit with non-null pValue and too-small capacity -> size set, buffer untouched.
        let mut small = [0x11u8; 8];
        let mut small_cap = 4u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    small.as_mut_ptr().cast(),
                    &mut small_cap,
                )
            },
            S_OK
        );
        assert_eq!(small_cap, value_hello.len() as u32);
        assert!(small.iter().all(|&b| b == 0x11));

        // Hit with null pValue and any capacity -> size set, no write.
        let mut null_cap = 32u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    std::ptr::null_mut(),
                    &mut null_cap,
                )
            },
            S_OK
        );
        assert_eq!(null_cap, value_hello.len() as u32);

        // Second call with larger guarded buffer and unaligned pValueSize: exact value copied,
        // excess buffer bytes and pValueSize guard bytes stay untouched.
        let mut data = [0xABu8; 32];
        let mut size_buf = [0xEEu8; 12];
        let size_ptr = unsafe { size_buf.as_mut_ptr().add(4).cast::<u32>() };
        unsafe { std::ptr::write_unaligned(size_ptr, 32) };
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    data.as_mut_ptr().cast(),
                    size_ptr,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe { std::ptr::read_unaligned(size_ptr) },
            value_hello.len() as u32
        );
        assert_eq!(&data[..value_hello.len()], value_hello.as_slice());
        assert!(data[value_hello.len()..].iter().all(|&b| b == 0xAB));
        assert!(size_buf[..4].iter().all(|&b| b == 0xEE));
        assert!(size_buf[8..].iter().all(|&b| b == 0xEE));

        // Null pValueSize -> E_INVALIDARG, output untouched.
        let mut untouched = [0x22u8; 32];
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    untouched.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                )
            },
            E_INVALIDARG
        );
        assert!(untouched.iter().all(|&b| b == 0x22));

        // Null pKey with nonzero KeySize -> E_INVALIDARG.
        let mut size = 7u32;
        let mut untouched = [0x22u8; 32];
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    std::ptr::null(),
                    4,
                    untouched.as_mut_ptr().cast(),
                    &mut size,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(size, 7);
        assert!(untouched.iter().all(|&b| b == 0x22));

        // Null pValue with nonzero ValueSize in StoreValue -> E_INVALIDARG, nothing inserted.
        let key_never = b"never";
        assert_eq!(
            unsafe {
                store_fn(
                    sess_ptr,
                    key_never.as_ptr().cast(),
                    key_never.len() as u32,
                    std::ptr::null(),
                    4,
                )
            },
            E_INVALIDARG
        );
        size = 7;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_never.as_ptr().cast(),
                    key_never.len() as u32,
                    std::ptr::null_mut(),
                    &mut size,
                )
            },
            DXGI_ERROR_NOT_FOUND
        );
        assert_eq!(size, 7);

        // Null pointers with zero sizes are accepted as empty key/value and round-trip.
        let value_ev = b"ev";
        assert_eq!(
            unsafe {
                store_fn(
                    sess_ptr,
                    std::ptr::null(),
                    0,
                    value_ev.as_ptr().cast(),
                    value_ev.len() as u32,
                )
            },
            S_OK
        );
        let mut empty_val = [0x33u8; 8];
        let mut empty_len = 8u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    std::ptr::null(),
                    0,
                    empty_val.as_mut_ptr().cast(),
                    &mut empty_len,
                )
            },
            S_OK
        );
        assert_eq!(empty_len, value_ev.len() as u32);
        assert_eq!(&empty_val[..value_ev.len()], value_ev.as_slice());
        assert!(empty_val[value_ev.len()..].iter().all(|&b| b == 0x33));
        let key_e = b"e";
        empty_len = 8;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_e.as_ptr().cast(),
                    1,
                    empty_val.as_mut_ptr().cast(),
                    &mut empty_len,
                )
            },
            DXGI_ERROR_NOT_FOUND
        );
        assert_eq!(empty_len, 8);
        assert_eq!(&empty_val[..value_ev.len()], value_ev.as_slice());
        assert!(empty_val[value_ev.len()..].iter().all(|&b| b == 0x33));

        // Empty value with null pointer and zero size accepted and round-tripped.
        let key_k = b"k";
        assert_eq!(
            unsafe { store_fn(sess_ptr, key_k.as_ptr().cast(), 1, std::ptr::null(), 0) },
            S_OK
        );
        let mut zero_len = 99u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_k.as_ptr().cast(),
                    1,
                    std::ptr::null_mut(),
                    &mut zero_len,
                )
            },
            S_OK
        );
        assert_eq!(zero_len, 0);
        let mut zero_buf = [0x44u8; 8];
        let mut zero_cap = 8u32;
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    key_k.as_ptr().cast(),
                    1,
                    zero_buf.as_mut_ptr().cast(),
                    &mut zero_cap,
                )
            },
            S_OK
        );
        assert_eq!(zero_cap, 0);
        assert!(zero_buf.iter().all(|&b| b == 0x44));

        // Null/fabricated/stale this -> E_INVALIDARG without deref or output writes.
        let mut size_guard = 55u32;
        let mut out_guard = [0x55u8; 8];
        assert_eq!(
            unsafe {
                find_fn(
                    std::ptr::null_mut(),
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    out_guard.as_mut_ptr().cast(),
                    &mut size_guard,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(size_guard, 55);
        assert!(out_guard.iter().all(|&b| b == 0x55));
        let fabricated = 0x2002_0000usize as *mut c_void;
        assert_eq!(
            unsafe {
                store_fn(
                    fabricated,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    value_other.as_ptr().cast(),
                    value_other.len() as u32,
                )
            },
            E_INVALIDARG
        );
        let (hr_s, stale_sess) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr_s, S_OK);
        let find_fn_copy = find_fn;
        assert_eq!(unsafe { com_release(stale_sess) }, 0);
        assert_eq!(
            unsafe {
                find_fn_copy(
                    stale_sess,
                    key_alpha.as_ptr().cast(),
                    key_alpha.len() as u32,
                    out_guard.as_mut_ptr().cast(),
                    &mut size_guard,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(size_guard, 55);
        assert!(out_guard.iter().all(|&b| b == 0x55));

        assert_eq!(unsafe { com_release(sess_ptr) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn session_store_value_cache_full_defaults_and_huge_size_guards() {
    let _session_guard = SESSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let create = create_session_fn(dev_ptr);

        // Explicit byte cap.
        let mut small = desc_memory();
        small.maximum_in_memory_cache_size_bytes = 20;
        small.maximum_in_memory_cache_entries = 4;
        let (hr, sess_ptr) =
            create_session(create, dev_ptr, &small, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        let store_fn = session_store_fn(sess_ptr);
        let find_fn = session_find_fn(sess_ptr);
        assert_eq!(store(sess_ptr, store_fn, b"a", b"1234567890"), S_OK);
        assert_eq!(store(sess_ptr, store_fn, b"b", b"12345678"), S_OK);
        assert_eq!(store(sess_ptr, store_fn, b"c", b""), DXGI_ERROR_CACHE_FULL);
        assert_eq!(
            store(sess_ptr, store_fn, b"a", b"overwrite"),
            DXGI_ERROR_ALREADY_EXISTS
        );
        assert!(find(sess_ptr, find_fn, b"c").is_none());
        assert_eq!(
            find(sess_ptr, find_fn, b"a").unwrap(),
            b"1234567890".to_vec()
        );
        assert_eq!(unsafe { com_release(sess_ptr) }, 0);

        // Explicit entry cap (existing key still ALREADY_EXISTS before entry-cap refusal).
        let mut entries_desc = desc_memory();
        entries_desc.maximum_in_memory_cache_size_bytes = 0x1000;
        entries_desc.maximum_in_memory_cache_entries = 2;
        let (hr, sess_ptr) = create_session(
            create,
            dev_ptr,
            &entries_desc,
            &IID_ID3D12SHADER_CACHE_SESSION,
        );
        assert_eq!(hr, S_OK);
        let store_fn = session_store_fn(sess_ptr);
        let find_fn = session_find_fn(sess_ptr);
        assert_eq!(store(sess_ptr, store_fn, b"a", b"1"), S_OK);
        assert_eq!(store(sess_ptr, store_fn, b"b", b"2"), S_OK);
        assert_eq!(store(sess_ptr, store_fn, b"c", b"3"), DXGI_ERROR_CACHE_FULL);
        assert_eq!(
            store(sess_ptr, store_fn, b"a", b"x"),
            DXGI_ERROR_ALREADY_EXISTS
        );
        assert!(find(sess_ptr, find_fn, b"c").is_none());
        assert_eq!(find(sess_ptr, find_fn, b"b").unwrap(), b"2".to_vec());
        assert_eq!(unsafe { com_release(sess_ptr) }, 0);

        // Defaults when both maxima are 0: 1 KB total and 128 entries.
        let mut default_limits = desc_memory();
        default_limits.maximum_in_memory_cache_size_bytes = 0;
        default_limits.maximum_in_memory_cache_entries = 0;
        let (hr, sess_ptr) = create_session(
            create,
            dev_ptr,
            &default_limits,
            &IID_ID3D12SHADER_CACHE_SESSION,
        );
        assert_eq!(hr, S_OK);
        let store_fn = session_store_fn(sess_ptr);
        let find_fn = session_find_fn(sess_ptr);
        assert_eq!(store(sess_ptr, store_fn, b"a", b"1"), S_OK);
        let big_value = vec![0x5Au8; 1024];
        assert_eq!(
            store(sess_ptr, store_fn, b"big", &big_value),
            DXGI_ERROR_CACHE_FULL
        );
        assert!(find(sess_ptr, find_fn, b"big").is_none());
        assert_eq!(unsafe { com_release(sess_ptr) }, 0);

        let (hr, sess_ptr) = create_session(
            create,
            dev_ptr,
            &default_limits,
            &IID_ID3D12SHADER_CACHE_SESSION,
        );
        assert_eq!(hr, S_OK);
        let store_fn = session_store_fn(sess_ptr);
        let find_fn = session_find_fn(sess_ptr);
        for i in 0..128u32 {
            let key = format!("k{i}");
            let value = [i as u8];
            assert_eq!(
                store(sess_ptr, store_fn, key.as_bytes(), &value),
                S_OK,
                "entry {i}"
            );
        }
        assert_eq!(
            store(sess_ptr, store_fn, b"overflow", b"x"),
            DXGI_ERROR_CACHE_FULL
        );
        assert_eq!(
            store(sess_ptr, store_fn, b"k5", b"x"),
            DXGI_ERROR_ALREADY_EXISTS
        );
        assert_eq!(find(sess_ptr, find_fn, b"k127").unwrap(), vec![127u8]);
        assert!(find(sess_ptr, find_fn, b"overflow").is_none());
        assert_eq!(unsafe { com_release(sess_ptr) }, 0);

        // Huge sizes with sentinel non-null pointers are rejected before any guest read.
        let mut tiny = desc_memory();
        tiny.maximum_in_memory_cache_size_bytes = 16;
        tiny.maximum_in_memory_cache_entries = 4;
        let (hr, sess_ptr) =
            create_session(create, dev_ptr, &tiny, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        let store_fn = session_store_fn(sess_ptr);
        let find_fn = session_find_fn(sess_ptr);
        let sentinel_ptr = 0x1001usize as *const c_void;
        assert_eq!(
            unsafe { store_fn(sess_ptr, sentinel_ptr, u32::MAX, sentinel_ptr, u32::MAX) },
            DXGI_ERROR_CACHE_FULL
        );
        assert_eq!(
            unsafe { store_fn(sess_ptr, sentinel_ptr, u32::MAX, std::ptr::null(), 0) },
            DXGI_ERROR_CACHE_FULL
        );
        assert_eq!(
            unsafe { store_fn(sess_ptr, std::ptr::null(), 0, sentinel_ptr, u32::MAX) },
            DXGI_ERROR_CACHE_FULL
        );
        let mut size_guard = 77u32;
        let mut out_guard = [0x77u8; 8];
        assert_eq!(
            unsafe {
                find_fn(
                    sess_ptr,
                    sentinel_ptr,
                    u32::MAX,
                    out_guard.as_mut_ptr().cast(),
                    &mut size_guard,
                )
            },
            DXGI_ERROR_NOT_FOUND
        );
        assert_eq!(size_guard, 77);
        assert!(out_guard.iter().all(|&b| b == 0x77));
        assert_eq!(store(sess_ptr, store_fn, b"ok", b"v"), S_OK);
        assert_eq!(find(sess_ptr, find_fn, b"ok").unwrap(), b"v".to_vec());
        assert_eq!(unsafe { com_release(sess_ptr) }, 0);

        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn session_set_delete_on_destroy_and_stub_methods_are_safe() {
    let _session_guard = SESSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let create = create_session_fn(dev_ptr);
        let desc = desc_memory();
        let (hr, sess_ptr) =
            create_session(create, dev_ptr, &desc, &IID_ID3D12SHADER_CACHE_SESSION);
        assert_eq!(hr, S_OK);
        let vtbl = unsafe { &*session_vtbl_ptr(sess_ptr) };
        assert!(!session_delete_on_destroy(sess_ptr));

        let set_delete_on_destroy = vtbl.set_delete_on_destroy;
        unsafe { set_delete_on_destroy(sess_ptr) };
        assert!(session_delete_on_destroy(sess_ptr));
        unsafe { set_delete_on_destroy(sess_ptr) };
        assert!(session_delete_on_destroy(sess_ptr));

        // Invalid this -> no-op without crash.
        unsafe { set_delete_on_destroy(std::ptr::null_mut()) };
        unsafe { set_delete_on_destroy(0x1001_0000usize as *mut c_void) };

        // Session remains usable while alive after SetDeleteOnDestroy.
        let store_fn = vtbl.store_value;
        let find_fn = vtbl.find_value;
        assert_eq!(store(sess_ptr, store_fn, b"k", b"v"), S_OK);
        assert_eq!(find(sess_ptr, find_fn, b"k").unwrap(), b"v".to_vec());

        // GetDevice answers with the device; a null out pointer is refused.
        let mut get_dev_out = 0x4321usize as *mut c_void;
        assert_eq!(
            unsafe { (vtbl.get_device)(sess_ptr, &IID_ID3D12DEVICE11, &mut get_dev_out) },
            S_OK
        );
        assert_eq!(get_dev_out, dev_ptr, "the device that made the session");
        unsafe { com_release(get_dev_out) };
        assert_eq!(
            unsafe { (vtbl.get_device)(sess_ptr, std::ptr::null(), std::ptr::null_mut()) },
            E_POINTER
        );

        // Object stubs never touch guest pointers.
        assert_eq!(
            unsafe {
                (vtbl.get_private_data)(
                    sess_ptr,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe {
                (vtbl.set_private_data)(
                    sess_ptr,
                    std::ptr::null(),
                    u32::MAX,
                    0x1001usize as *const c_void,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                (vtbl.set_private_data_interface)(sess_ptr, std::ptr::null(), std::ptr::null())
            },
            S_OK
        );
        assert_eq!(
            unsafe { (vtbl.set_name)(sess_ptr, 0x1001usize as *const u16) },
            S_OK
        );
        // Stubs are also safe with a null this.
        assert_eq!(
            unsafe {
                (vtbl.get_private_data)(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe {
                (vtbl.set_private_data)(std::ptr::null_mut(), std::ptr::null(), 0, std::ptr::null())
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                (vtbl.set_private_data_interface)(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe { (vtbl.set_name)(std::ptr::null_mut(), std::ptr::null()) },
            S_OK
        );
        assert_eq!(
            unsafe {
                (vtbl.get_device)(std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut())
            },
            E_POINTER
        );

        // Final release unregisters the session; stale pointer is a safe no-op.
        let get_desc_fn = vtbl.get_desc;
        assert_eq!(unsafe { com_release(sess_ptr) }, 0);
        let mut stale_out = D3D12_SHADER_CACHE_SESSION_DESC::default();
        let out_ptr = std::ptr::from_mut(&mut stale_out);
        assert!(unsafe { get_desc_fn(out_ptr.cast(), sess_ptr) }.is_null());
        assert!(unsafe { get_desc_fn(sess_ptr, out_ptr.cast()) }.is_null());
        assert_eq!(stale_out, D3D12_SHADER_CACHE_SESSION_DESC::default());
        unsafe { set_delete_on_destroy(sess_ptr) };

        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn check_feature_support_shader_cache_and_remaining_slot74_stub() {
    // Windows-origin devices keep the public shader-cache feature arm.
    for origin in [TestOrigin::Windows] {
        let dev_ptr = create_device_ptr(origin);
        let mut data = D3D12_FEATURE_DATA_SHADER_CACHE {
            support_flags: 0xFFFF_FFFF,
        };
        assert_eq!(
            check_feature_support(
                dev_ptr,
                D3D12_FEATURE_SHADER_CACHE,
                std::ptr::from_mut(&mut data).cast(),
                size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() as u32,
            ),
            S_OK
        );
        assert_eq!(
            data.support_flags,
            D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE
        );
        assert_eq!(data.support_flags, 0x40);

        for size in [0u32, 3, 5] {
            let mut bad = D3D12_FEATURE_DATA_SHADER_CACHE {
                support_flags: 0x1234_5678,
            };
            assert_eq!(
                check_feature_support(
                    dev_ptr,
                    D3D12_FEATURE_SHADER_CACHE,
                    std::ptr::from_mut(&mut bad).cast(),
                    size,
                ),
                E_INVALIDARG
            );
            assert_eq!(bad.support_flags, 0x1234_5678);
        }
        assert_eq!(
            check_feature_support(dev_ptr, D3D12_FEATURE_SHADER_CACHE, std::ptr::null_mut(), 4,),
            E_INVALIDARG
        );

        let mut unknown = D3D12_FEATURE_DATA_SHADER_CACHE {
            support_flags: 0xABCD,
        };
        assert_eq!(
            check_feature_support(dev_ptr, 9999, std::ptr::from_mut(&mut unknown).cast(), 4,),
            E_INVALIDARG
        );
        assert_eq!(unknown.support_flags, 0xABCD);

        // Slot 74 (and other generic slots) remain E_NOTIMPL with sentinel and null args.
        let raw_vtbl = raw_dev_vtbl(dev_ptr);
        type HrSlotFn = nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT
        );
        let slot74: HrSlotFn = unsafe { transmute(*raw_vtbl.add(74)) };
        assert_eq!(
            unsafe { slot74(dev_ptr, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
            E_NOTIMPL
        );
        assert_eq!(unsafe { slot74(std::ptr::null_mut(), 0, 0, 0) }, E_NOTIMPL);
        let slot75: HrSlotFn = unsafe { transmute(*raw_vtbl.add(75)) };
        assert_eq!(
            unsafe { slot75(dev_ptr, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
            E_NOTIMPL
        );

        // Slot 73 raw pointer equals the public field pointer and is non-null.
        let slot73 = unsafe { *raw_vtbl.add(73) };
        let field_73 = {
            // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer.
            let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
            unsafe { (*dev.vtbl).create_shader_cache_session as usize }
        };
        assert_ne!(slot73, 0);
        assert_eq!(field_73, slot73);

        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // Xbox-origin devices route slot 73 to the console handler; the public Windows
    // shader-cache feature arm is not advertised there.
    let dev_ptr = create_device_ptr(TestOrigin::Xbox);
    let mut data = D3D12_FEATURE_DATA_SHADER_CACHE {
        support_flags: 0xFFFF_FFFF,
    };
    assert_eq!(
        check_feature_support(
            dev_ptr,
            D3D12_FEATURE_SHADER_CACHE,
            std::ptr::from_mut(&mut data).cast(),
            size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() as u32,
        ),
        E_INVALIDARG
    );
    assert_eq!(data.support_flags, 0xFFFF_FFFF);
    assert_eq!(
        check_feature_support(dev_ptr, D3D12_FEATURE_SHADER_CACHE, std::ptr::null_mut(), 4,),
        E_INVALIDARG
    );
    let mut unknown = D3D12_FEATURE_DATA_SHADER_CACHE {
        support_flags: 0xABCD,
    };
    assert_eq!(
        check_feature_support(dev_ptr, 9999, std::ptr::from_mut(&mut unknown).cast(), 4,),
        E_INVALIDARG
    );
    assert_eq!(unknown.support_flags, 0xABCD);
    let raw_vtbl = raw_dev_vtbl(dev_ptr);
    type HrSlotFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);
    let slot74: HrSlotFn = unsafe { transmute(*raw_vtbl.add(74)) };
    // Xbox-origin slot 74 now maps virtual memory ranges instead of stubbing `ShaderCacheControl`.
    assert_eq!(
        unsafe { slot74(dev_ptr, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
        E_INVALIDARG
    );
    assert_eq!(unsafe { slot74(std::ptr::null_mut(), 0, 0, 0) }, E_POINTER);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn xbox_slot73_create_command_list_x_returns_queryable_list() {
    let dev_ptr = create_device_ptr(TestOrigin::Xbox);
    let create = xbox_create_command_list_fn(dev_ptr);
    let allocator = create_allocator_ptr(dev_ptr, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let desc = XboxCommandListDesc {
        words: [D3D12_COMMAND_LIST_TYPE_COMPUTE, 0x11, 0x22, 0x33],
    };
    let mut list_ptr = 0x1234usize as *mut c_void;
    let hr = unsafe {
        create(
            dev_ptr,
            std::ptr::from_ref(&desc).cast::<c_void>(),
            allocator as *const c_void,
            std::ptr::null_mut(),
            &IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST,
            &mut list_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!list_ptr.is_null());
    assert_ne!(list_ptr, 0x1234usize as *mut c_void);
    assert_eq!(command_list_ref_count(list_ptr), 1);
    assert_eq!(command_list_type(list_ptr), D3D12_COMMAND_LIST_TYPE_COMPUTE);

    for iid in [
        IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST,
        IID_ID3D12GRAPHICS_COMMAND_LIST,
        IID_ID3D12COMMAND_LIST,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_IUNKNOWN,
    ] {
        let mut qi_out = 0x9999usize as *mut c_void;
        assert_eq!(com_qi(list_ptr, &iid, &mut qi_out), S_OK);
        assert_eq!(qi_out, list_ptr);
        assert_eq!(command_list_ref_count(list_ptr), 2);
        assert_eq!(unsafe { com_release(qi_out) }, 1);
        assert_eq!(command_list_ref_count(list_ptr), 1);
    }
    for iid in [bogus_guid(), IID_ID3D12HEAP, IID_ID3D12SHADER_CACHE_SESSION] {
        let mut qi_out = 0x9999usize as *mut c_void;
        assert_eq!(com_qi(list_ptr, &iid, &mut qi_out), E_NOINTERFACE);
        assert!(qi_out.is_null());
        assert_eq!(command_list_ref_count(list_ptr), 1);
    }

    // Raw vtable slot 73 typed dispatch with DIRECT type and null riid -> raw pointer convention.
    let raw_vtbl = raw_dev_vtbl(dev_ptr);
    let raw_create: XboxCreateCommandListXFn = unsafe { transmute(*raw_vtbl.add(73)) };
    let desc_direct = XboxCommandListDesc {
        words: [D3D12_COMMAND_LIST_TYPE_DIRECT, 0, 0, 0],
    };
    let mut raw_list = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            raw_create(
                dev_ptr,
                std::ptr::from_ref(&desc_direct).cast::<c_void>(),
                allocator as *const c_void,
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut raw_list,
            )
        },
        S_OK
    );
    assert!(!raw_list.is_null());
    assert_eq!(command_list_ref_count(raw_list), 1);
    assert_eq!(command_list_type(raw_list), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(unsafe { com_release(raw_list) }, 0);

    // Unsupported riid -> E_NOINTERFACE, zeroed output, local list dropped; next create succeeds.
    let mut failed = 0x5555usize as *mut c_void;
    assert_eq!(
        unsafe {
            create(
                dev_ptr,
                std::ptr::from_ref(&desc).cast::<c_void>(),
                allocator as *const c_void,
                std::ptr::null_mut(),
                &bogus_guid(),
                &mut failed,
            )
        },
        E_NOINTERFACE
    );
    assert!(failed.is_null());
    let mut ok_list = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create(
                dev_ptr,
                std::ptr::from_ref(&desc).cast::<c_void>(),
                allocator as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut ok_list,
            )
        },
        S_OK
    );
    assert!(!ok_list.is_null());
    assert_eq!(unsafe { com_release(ok_list) }, 0);

    assert_eq!(unsafe { com_release(list_ptr) }, 0);
    assert_eq!(unsafe { com_release(allocator) }, 0);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn xbox_slot73_create_command_list_x_validation_and_origin_dispatch() {
    let xbox_dev = create_device_ptr(TestOrigin::Xbox);
    let xbox_create = xbox_create_command_list_fn(xbox_dev);
    let allocator = create_allocator_ptr(xbox_dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let desc = XboxCommandListDesc {
        words: [D3D12_COMMAND_LIST_TYPE_DIRECT, 0, 0, 0],
    };

    // Null ppCommandList -> E_POINTER before any other argument is read.
    assert_eq!(
        unsafe {
            xbox_create(
                xbox_dev,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );

    // Misaligned ppCommandList -> E_INVALIDARG and no write.
    let mut guard = GuardedBytes([0xA5u8; 32]);
    let misaligned = unsafe { guard.0.as_mut_ptr().add(1).cast::<*mut c_void>() };
    assert_eq!(
        unsafe {
            xbox_create(
                xbox_dev,
                std::ptr::from_ref(&desc).cast::<c_void>(),
                allocator as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                misaligned,
            )
        },
        E_INVALIDARG
    );
    assert!(guard.0.iter().all(|&b| b == 0xA5));

    // Null descriptor or null allocator -> E_INVALIDARG and zeroed output.
    let mut out = 0x7777usize as *mut c_void;
    assert_eq!(
        unsafe {
            xbox_create(
                xbox_dev,
                std::ptr::null(),
                allocator as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());
    let mut out = 0x7777usize as *mut c_void;
    assert_eq!(
        unsafe {
            xbox_create(
                xbox_dev,
                std::ptr::from_ref(&desc).cast::<c_void>(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Null/fabricated this with sentinel pointer arguments: never dereferenced.
    let sentinel_desc = 0x1001usize as *const c_void;
    let sentinel_alloc = 0x2002usize as *const c_void;
    let sentinel_riid = 0x3003usize as *const GUID;
    let mut out = 0x7777usize as *mut c_void;
    assert_eq!(
        unsafe {
            xbox_create(
                std::ptr::null_mut(),
                sentinel_desc,
                sentinel_alloc,
                std::ptr::null_mut(),
                sentinel_riid,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());
    let mut out = 0x7777usize as *mut c_void;
    assert_eq!(
        unsafe {
            xbox_create(
                0x1001_0000usize as *mut c_void,
                sentinel_desc,
                sentinel_alloc,
                std::ptr::null_mut(),
                sentinel_riid,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Misaligned descriptor pointer is read unaligned (only the first type word).
    let mut desc_buf = GuardedBytes([0xA5u8; 64]);
    unsafe {
        std::ptr::write_unaligned(
            desc_buf.0.as_mut_ptr().add(1).cast::<u32>(),
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
        );
    }
    let misaligned_desc = unsafe { desc_buf.0.as_ptr().add(1).cast::<c_void>() };
    let mut list = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            xbox_create(
                xbox_dev,
                misaligned_desc,
                allocator as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list,
            )
        },
        S_OK
    );
    assert!(!list.is_null());
    assert_eq!(command_list_type(list), D3D12_COMMAND_LIST_TYPE_COMPUTE);
    assert_eq!(unsafe { com_release(list) }, 0);
    assert_eq!(desc_buf.0[0], 0xA5);
    assert!(desc_buf.0[5..].iter().all(|&b| b == 0xA5));

    // Wrong-origin dispatch: a Windows-origin device slot 73 is the public
    // CreateShaderCacheSession handler, not the console six-argument handler. Calling it with
    // the console register layout hits null ppvSession (R9) -> E_POINTER without side effects.
    let win_dev = create_device_ptr(TestOrigin::Windows);
    let win_console_abi = xbox_create_command_list_fn(win_dev);
    let mut win_out = 0x7777usize as *mut c_void;
    assert_eq!(
        unsafe {
            win_console_abi(
                win_dev,
                std::ptr::from_ref(&desc).cast::<c_void>(),
                allocator as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut win_out,
            )
        },
        E_POINTER
    );
    assert_eq!(win_out, 0x7777usize as *mut c_void);
    assert_eq!(unsafe { com_release(win_dev) }, 0);

    assert_eq!(unsafe { com_release(allocator) }, 0);
    assert_eq!(unsafe { com_release(xbox_dev) }, 0);
}

#[test]
fn trace_formatter_integration() {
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
    let this = 0x1000usize as *mut c_void;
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

    // The disabled/capped trace entry never panics on missing or synthetic values.
    trace_create_shader_cache_session(std::ptr::null_mut(), None, None, E_INVALIDARG);
    trace_create_shader_cache_session(this, Some(desc), Some(IID_ID3D12SHADER_CACHE_SESSION), S_OK);
    assert_eq!(
        iid_name(&IID_ID3D12SHADER_CACHE_SESSION),
        Some("ID3D12ShaderCacheSession")
    );
    assert_eq!(
        iid_name(&IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST),
        Some("ID3D12GraphicsCommandListX")
    );

    let xbox_this = 0x2000usize as *mut c_void;
    let xbox_line = format_xbox_create_command_list_trace(
        xbox_this,
        Some(D3D12_COMMAND_LIST_TYPE_COMPUTE),
        Some(IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST),
        S_OK,
    );
    assert_eq!(
        xbox_line,
        "[nyxia-d3d12] CreateCommandListX(this=0x2000, type=2, riid=ID3D12GraphicsCommandListX {c3827890-4024-474c-98cf-645b51dc4874} bytes=907882c324404c4798cf645b51dc4874) -> hr=0x00000000 (S_OK)"
    );
    let xbox_none =
        format_xbox_create_command_list_trace(std::ptr::null_mut(), None, None, E_INVALIDARG);
    assert_eq!(
        xbox_none,
        "[nyxia-d3d12] CreateCommandListX(this=0x0, type=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
    );
    trace_xbox_create_command_list(std::ptr::null_mut(), None, None, E_INVALIDARG);
}
