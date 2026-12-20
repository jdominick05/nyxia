use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::sync::Mutex;

use nyxia_hle::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use nyxia_hle::gdk::{
    E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_XGAME_PROVIDER,
    IID_XSYSTEM_PROVIDER, IXGameProviderVtbl, IXSystemProviderVtbl, PROVIDER_XGAME,
    PROVIDER_XSYSTEM, S_OK, SYNTHETIC_XBOX_TITLE_ID, win64_query_api_impl,
    win64_xsystem_get_app_specific_device_id, win64_xsystem_get_console_id,
};

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

static TRACE_LOCK: Mutex<()> = Mutex::new(());

fn unknown_guid() -> [u8; 16] {
    [
        0x78, 0x56, 0x34, 0x12, // Data1 LE
        0xBC, 0x9A, // Data2 LE
        0xF0, 0xDE, // Data3 LE
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, // Data4 BE
    ]
}

fn read_expected_from_flat(
    f: unsafe extern "win64" fn(usize, *mut u8, *mut usize) -> i32,
) -> Vec<u8> {
    let mut needed = 0usize;
    // SAFETY: querying required length with null buffer and valid `used` pointer.
    let hr = unsafe { f(0, std::ptr::null_mut(), &mut needed) };
    assert_eq!(hr, E_INSUFFICIENT_BUFFER);
    assert!(needed > 1);

    let mut buf = vec![0u8; needed];
    let mut used = 0usize;
    // SAFETY: buffer has exact capacity reported above.
    let hr = unsafe { f(buf.len(), buf.as_mut_ptr(), &mut used) };
    assert_eq!(hr, S_OK);
    assert_eq!(used, needed);
    assert_eq!(buf[used - 1], 0);
    buf
}

#[test]
fn query_api_provider_vtables_match_win64_com_offsets() {
    assert_eq!(size_of::<IXSystemProviderVtbl>(), 6 * size_of::<usize>());
    assert_eq!(offset_of!(IXSystemProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXSystemProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXSystemProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXSystemProviderVtbl, get_console_id), 0x18);
    assert_eq!(
        offset_of!(IXSystemProviderVtbl, get_xbox_live_sandbox_id),
        0x20
    );
    assert_eq!(
        offset_of!(IXSystemProviderVtbl, get_app_specific_device_id),
        0x28
    );

    assert_eq!(size_of::<IXGameProviderVtbl>(), 5 * size_of::<usize>());
    assert_eq!(offset_of!(IXGameProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXGameProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXGameProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXGameProviderVtbl, get_xbox_title_id), 0x18);
    assert_eq!(offset_of!(IXGameProviderVtbl, launch_title), 0x20);
}

#[test]
fn query_api_impl_xsystem_provider_methods_and_validation() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    nyxia_hle::clear_hle_trace();

    let mut obj: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid mixed-endian GUID pointers and writable output slot.
    let hr = unsafe { win64_query_api_impl(&PROVIDER_XSYSTEM, &IID_XSYSTEM_PROVIDER, &mut obj) };
    assert_eq!(hr, S_OK);
    assert!(!obj.is_null());

    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={E349BD1A-FC20-4E40-B99C-4178CC6B409F}, iid={1861CF2E-E18B-4834-A9F5-B4A4E6EFB4CF}) -> S_OK"
    )));

    // SAFETY: `obj` is a valid `XSystem` provider returned by `win64_query_api_impl`.
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXSystemProviderVtbl>)).lp_vtbl };

    let expected_console_id = read_expected_from_flat(win64_xsystem_get_console_id);
    let expected_device_id = read_expected_from_flat(win64_xsystem_get_app_specific_device_id);
    let expected_sandbox_id = b"RETAIL\0";

    // Slot 3: GetConsoleId
    let mut small = [0xCCu8; 4];
    let mut used = 0usize;
    let mut buf = [0u8; 128];
    unsafe {
        assert_eq!(
            (vtbl.get_console_id)(std::ptr::null_mut(), buf.len(), buf.as_mut_ptr(), &mut used),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.get_console_id)(obj, small.len(), small.as_mut_ptr(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, expected_console_id.len());
        assert_eq!(small, [0xCCu8; 4]);

        used = 0;
        assert_eq!(
            (vtbl.get_console_id)(obj, 64, std::ptr::null_mut(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, expected_console_id.len());

        used = 0;
        assert_eq!(
            (vtbl.get_console_id)(obj, buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(used, expected_console_id.len());
        assert_eq!(&buf[..used], expected_console_id.as_slice());

        buf.fill(0xAA);
        assert_eq!(
            (vtbl.get_console_id)(obj, buf.len(), buf.as_mut_ptr(), std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(
            &buf[..expected_console_id.len()],
            expected_console_id.as_slice()
        );
    }

    // Slot 4: GetXboxLiveSandboxId
    buf.fill(0);
    used = 0;
    unsafe {
        assert_eq!(
            (vtbl.get_xbox_live_sandbox_id)(
                std::ptr::null_mut(),
                buf.len(),
                buf.as_mut_ptr(),
                &mut used
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.get_xbox_live_sandbox_id)(obj, small.len(), small.as_mut_ptr(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, expected_sandbox_id.len());

        used = 0;
        assert_eq!(
            (vtbl.get_xbox_live_sandbox_id)(obj, 64, std::ptr::null_mut(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, expected_sandbox_id.len());

        used = 0;
        assert_eq!(
            (vtbl.get_xbox_live_sandbox_id)(obj, buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(used, expected_sandbox_id.len());
        assert_eq!(&buf[..used], expected_sandbox_id);

        buf.fill(0xAA);
        assert_eq!(
            (vtbl.get_xbox_live_sandbox_id)(obj, buf.len(), buf.as_mut_ptr(), std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(&buf[..expected_sandbox_id.len()], expected_sandbox_id);
    }

    // Slot 5: GetAppSpecificDeviceId
    buf.fill(0);
    used = 0;
    unsafe {
        assert_eq!(
            (vtbl.get_app_specific_device_id)(
                std::ptr::null_mut(),
                buf.len(),
                buf.as_mut_ptr(),
                &mut used
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.get_app_specific_device_id)(obj, small.len(), small.as_mut_ptr(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, expected_device_id.len());

        used = 0;
        assert_eq!(
            (vtbl.get_app_specific_device_id)(obj, 64, std::ptr::null_mut(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, expected_device_id.len());

        used = 0;
        assert_eq!(
            (vtbl.get_app_specific_device_id)(obj, buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(used, expected_device_id.len());
        assert_eq!(&buf[..used], expected_device_id.as_slice());

        buf.fill(0xAA);
        assert_eq!(
            (vtbl.get_app_specific_device_id)(
                obj,
                buf.len(),
                buf.as_mut_ptr(),
                std::ptr::null_mut()
            ),
            S_OK
        );
        assert_eq!(
            &buf[..expected_device_id.len()],
            expected_device_id.as_slice()
        );
    }

    // QueryInterface, AddRef, Release
    unsafe {
        let mut qi_out: *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, IID_XSYSTEM_PROVIDER.as_ptr(), std::ptr::null_mut()),
            E_POINTER
        );
        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(
                std::ptr::null_mut(),
                IID_XSYSTEM_PROVIDER.as_ptr(),
                &mut qi_out
            ),
            E_INVALIDARG
        );
        assert!(qi_out.is_null());

        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, std::ptr::null(), &mut qi_out),
            E_POINTER
        );
        assert!(qi_out.is_null());

        let bogus = unknown_guid();
        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, bogus.as_ptr(), &mut qi_out),
            E_NOINTERFACE
        );
        assert!(qi_out.is_null());

        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, IID_XGAME_PROVIDER.as_ptr(), &mut qi_out),
            E_NOINTERFACE
        );
        assert!(qi_out.is_null());

        assert_eq!(
            (vtbl.query_interface)(obj, IID_XSYSTEM_PROVIDER.as_ptr(), &mut qi_out),
            S_OK
        );
        assert_eq!(qi_out, obj);

        let mut unk_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (vtbl.query_interface)(obj, IID_IUNKNOWN.as_ptr(), &mut unk_out),
            S_OK
        );
        assert_eq!(unk_out, obj);

        assert_eq!((vtbl.add_ref)(std::ptr::null_mut()), 0);
        assert_eq!((vtbl.release)(std::ptr::null_mut()), 0);
        assert_eq!((vtbl.add_ref)(obj), 4);
        assert_eq!((vtbl.release)(obj), 3);
        assert_eq!((vtbl.release)(unk_out), 2);
        assert_eq!((vtbl.release)(qi_out), 1);
        assert_eq!((vtbl.release)(obj), 0);
    }
}

#[test]
fn query_api_impl_xgame_provider_methods_and_com_lifetime() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    nyxia_hle::clear_hle_trace();

    let mut obj: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid mixed-endian GUID pointers and writable output slot.
    let hr = unsafe { win64_query_api_impl(&PROVIDER_XGAME, &IID_XGAME_PROVIDER, &mut obj) };
    assert_eq!(hr, S_OK);
    assert!(!obj.is_null());

    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={973A344E-24BF-4D0F-8457-56C534892B29}, iid={2549F142-6419-4A06-97B5-931AAB7C2F34}) -> S_OK"
    )));

    // SAFETY: `obj` is a valid `XGame` provider returned by `win64_query_api_impl`.
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXGameProviderVtbl>)).lp_vtbl };

    // Slot 3: GetXboxTitleId & Slot 4: LaunchTitle (returns E_NOTIMPL)
    let mut title_id = 0u32;
    unsafe {
        assert_eq!(
            (vtbl.get_xbox_title_id)(std::ptr::null_mut(), &mut title_id),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.get_xbox_title_id)(obj, std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!((vtbl.get_xbox_title_id)(obj, &mut title_id), S_OK);
        assert_eq!(title_id, SYNTHETIC_XBOX_TITLE_ID);
        assert_ne!(title_id, 0);

        nyxia_hle::clear_hle_trace();
        assert_eq!((vtbl.launch_title)(obj, 1, 2, 3), E_NOTIMPL);
        assert_eq!(
            (vtbl.launch_title)(std::ptr::null_mut(), 0, 0, 0),
            E_NOTIMPL
        );
        let launch_trace = nyxia_hle::recent_hle_calls(8);
        assert!(launch_trace.iter().any(|line| {
            line.contains("IXGameProvider::LaunchTitle(a1=0x1, a2=0x2, a3=0x3) -> E_NOTIMPL")
        }));
    }

    // QueryInterface, AddRef, Release
    unsafe {
        let mut qi_out: *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, IID_XGAME_PROVIDER.as_ptr(), std::ptr::null_mut()),
            E_POINTER
        );
        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(
                std::ptr::null_mut(),
                IID_XGAME_PROVIDER.as_ptr(),
                &mut qi_out
            ),
            E_INVALIDARG
        );
        assert!(qi_out.is_null());

        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, std::ptr::null(), &mut qi_out),
            E_POINTER
        );
        assert!(qi_out.is_null());

        let bogus = unknown_guid();
        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, bogus.as_ptr(), &mut qi_out),
            E_NOINTERFACE
        );
        assert!(qi_out.is_null());

        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, IID_XSYSTEM_PROVIDER.as_ptr(), &mut qi_out),
            E_NOINTERFACE
        );
        assert!(qi_out.is_null());

        assert_eq!(
            (vtbl.query_interface)(obj, IID_XGAME_PROVIDER.as_ptr(), &mut qi_out),
            S_OK
        );
        assert_eq!(qi_out, obj);

        let mut unk_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (vtbl.query_interface)(obj, IID_IUNKNOWN.as_ptr(), &mut unk_out),
            S_OK
        );
        assert_eq!(unk_out, obj);

        assert_eq!((vtbl.add_ref)(std::ptr::null_mut()), 0);
        assert_eq!((vtbl.release)(std::ptr::null_mut()), 0);
        assert_eq!((vtbl.add_ref)(obj), 4);
        assert_eq!((vtbl.release)(obj), 3);
        assert_eq!((vtbl.release)(unk_out), 2);
        assert_eq!((vtbl.release)(qi_out), 1);
        assert_eq!((vtbl.release)(obj), 0);
    }
}

#[test]
fn query_api_impl_rejects_mismatched_and_unknown_guids() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bogus = unknown_guid();

    let cases = [
        (PROVIDER_XSYSTEM, IID_XGAME_PROVIDER),
        (PROVIDER_XGAME, IID_XSYSTEM_PROVIDER),
        (PROVIDER_XSYSTEM, IID_IUNKNOWN),
        (PROVIDER_XGAME, IID_IUNKNOWN),
        (bogus, IID_XSYSTEM_PROVIDER),
        (PROVIDER_XSYSTEM, bogus),
        (bogus, bogus),
    ];

    for (provider, iid) in cases {
        let mut out: *mut c_void = 0xDEADusize as *mut c_void;
        // SAFETY: valid GUID pointers and writable output pointer.
        let hr = unsafe { win64_query_api_impl(&provider, &iid, &mut out) };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
    }

    nyxia_hle::clear_hle_trace();
    let mut out: *mut c_void = 0xDEADusize as *mut c_void;
    let hr = unsafe { win64_query_api_impl(&bogus, &bogus, &mut out) };
    assert_eq!(hr, E_NOINTERFACE);
    assert!(out.is_null());
    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={12345678-9ABC-DEF0-1122-334455667788}, iid={12345678-9ABC-DEF0-1122-334455667788}) -> E_NOINTERFACE"
    )));
}
