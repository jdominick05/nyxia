use nyxia_hle::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::sync::Mutex;

use nyxia_hle::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use nyxia_hle::gdk::{
    E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_XGAME_PROVIDER,
    IID_XNETWORKING_PROVIDER, IID_XSYSTEM_PROVIDER, IXGameProviderVtbl, IXNetworkingProviderVtbl,
    IXSystemProviderVtbl, PROVIDER_XGAME, PROVIDER_XNETWORKING, PROVIDER_XSYSTEM, S_OK,
    SYNTHETIC_XBOX_TITLE_ID, XNETWORKING_CONNECTIVITY_COST_UNKNOWN,
    XNETWORKING_CONNECTIVITY_LEVEL_NONE, XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT,
    XNetworkingConnectivityHint, win64_query_api_impl, win64_xsystem_get_app_specific_device_id,
    win64_xsystem_get_console_id,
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
    f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *mut u8, *mut usize) -> i32),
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

    assert_eq!(size_of::<XNetworkingConnectivityHint>(), 16);
    assert_eq!(
        offset_of!(XNetworkingConnectivityHint, connectivity_level),
        0
    );
    assert_eq!(
        offset_of!(XNetworkingConnectivityHint, connectivity_cost),
        4
    );
    assert_eq!(
        offset_of!(XNetworkingConnectivityHint, iana_interface_type),
        8
    );
    assert_eq!(
        offset_of!(XNetworkingConnectivityHint, network_initialized),
        12
    );
    assert_eq!(
        offset_of!(XNetworkingConnectivityHint, approaching_data_limit),
        13
    );
    assert_eq!(offset_of!(XNetworkingConnectivityHint, over_data_limit), 14);
    assert_eq!(offset_of!(XNetworkingConnectivityHint, roaming), 15);

    assert_eq!(
        size_of::<IXNetworkingProviderVtbl>(),
        18 * size_of::<usize>()
    );
    assert_eq!(offset_of!(IXNetworkingProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXNetworkingProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXNetworkingProviderVtbl, release), 0x10);
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            get_preferred_local_udp_multiplayer_port
        ),
        0x18
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_preferred_local_udp_multiplayer_port_async
        ),
        0x20
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_preferred_local_udp_multiplayer_port_async_result
        ),
        0x28
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            register_preferred_local_udp_multiplayer_port_changed
        ),
        0x30
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            unregister_preferred_local_udp_multiplayer_port_changed
        ),
        0x38
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_security_information_for_url_async
        ),
        0x40
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_security_information_for_url_async_result_size
        ),
        0x48
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_security_information_for_url_async_result
        ),
        0x50
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_security_information_for_url_utf16_async
        ),
        0x58
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_security_information_for_url_utf16_async_result_size
        ),
        0x60
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            query_security_information_for_url_utf16_async_result
        ),
        0x68
    );
    assert_eq!(offset_of!(IXNetworkingProviderVtbl, query_statistics), 0x70);
    assert_eq!(
        offset_of!(IXNetworkingProviderVtbl, get_connectivity_hint),
        0x78
    );
    assert_eq!(
        offset_of!(IXNetworkingProviderVtbl, register_connectivity_hint_changed),
        0x80
    );
    assert_eq!(
        offset_of!(
            IXNetworkingProviderVtbl,
            unregister_connectivity_hint_changed
        ),
        0x88
    );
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
fn query_api_impl_xnetworking_provider_methods_and_com_lifetime() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    nyxia_hle::clear_hle_trace();

    let mut obj: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid mixed-endian GUID pointers and writable output slot.
    let hr =
        unsafe { win64_query_api_impl(&PROVIDER_XNETWORKING, &IID_XNETWORKING_PROVIDER, &mut obj) };
    assert_eq!(hr, S_OK);
    assert!(!obj.is_null());

    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={37E56907-2F10-41E8-B72F-36EDB185331A}, iid={BF2346B2-39AF-4658-B5EA-44713C7E83B3}) -> S_OK"
    )));

    // Also verify QueryApiImpl accepts IID_IUnknown for PROVIDER_XNETWORKING.
    let mut unk_obj: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid mixed-endian GUID pointers and writable output slot.
    let hr = unsafe { win64_query_api_impl(&PROVIDER_XNETWORKING, &IID_IUNKNOWN, &mut unk_obj) };
    assert_eq!(hr, S_OK);
    assert!(!unk_obj.is_null());
    // SAFETY: `unk_obj` is a valid `XNetworking` provider returned by `win64_query_api_impl`.
    let unk_vtbl = unsafe { &*(*(unk_obj as *const ComObject<IXNetworkingProviderVtbl>)).lp_vtbl };
    assert_eq!(unsafe { (unk_vtbl.release)(unk_obj) }, 0);

    // SAFETY: `obj` is a valid `XNetworking` provider returned by `win64_query_api_impl`.
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXNetworkingProviderVtbl>)).lp_vtbl };

    // Slot 3: GetPreferredLocalUdpMultiplayerPort
    let mut port = 0u16;
    unsafe {
        assert_eq!(
            (vtbl.get_preferred_local_udp_multiplayer_port)(std::ptr::null_mut(), &mut port),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.get_preferred_local_udp_multiplayer_port)(obj, std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            (vtbl.get_preferred_local_udp_multiplayer_port)(obj, &mut port),
            S_OK
        );
        assert_eq!(port, XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT);
        assert_eq!(port, 3074);
    }

    // Slot 15: GetConnectivityHint
    let mut hint = XNetworkingConnectivityHint {
        connectivity_level: 0xFFFF,
        connectivity_cost: 0xFFFF,
        iana_interface_type: 0xFFFF,
        network_initialized: 0,
        approaching_data_limit: 1,
        over_data_limit: 1,
        roaming: 1,
    };
    unsafe {
        assert_eq!(
            (vtbl.get_connectivity_hint)(std::ptr::null_mut(), &mut hint),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.get_connectivity_hint)(obj, std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!((vtbl.get_connectivity_hint)(obj, &mut hint), S_OK);
        assert_eq!(hint.connectivity_level, XNETWORKING_CONNECTIVITY_LEVEL_NONE);
        assert_eq!(hint.connectivity_level, 1);
        assert_eq!(
            hint.connectivity_cost,
            XNETWORKING_CONNECTIVITY_COST_UNKNOWN
        );
        assert_eq!(hint.connectivity_cost, 0);
        assert_eq!(hint.iana_interface_type, 0);
        assert_eq!(hint.network_initialized, 1);
        assert_eq!(hint.approaching_data_limit, 0);
        assert_eq!(hint.over_data_limit, 0);
        assert_eq!(hint.roaming, 0);
    }

    // Slots 16 & 17: RegisterConnectivityHintChanged / UnregisterConnectivityHintChanged
    let dummy_cb = 0x1234usize as *const c_void;
    let mut token1 = 0xDEAD_BEEFu64;
    let mut token2 = 0xDEAD_BEEFu64;
    unsafe {
        assert_eq!(
            (vtbl.register_connectivity_hint_changed)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                std::ptr::null_mut(),
            ),
            E_POINTER
        );
        assert_eq!(
            (vtbl.register_connectivity_hint_changed)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                &mut token1,
            ),
            E_INVALIDARG
        );
        assert_eq!(token1, 0);

        token1 = 0xDEAD_BEEFu64;
        assert_eq!(
            (vtbl.register_connectivity_hint_changed)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token1,
            ),
            E_INVALIDARG
        );
        assert_eq!(token1, 0);

        assert_eq!(
            (vtbl.register_connectivity_hint_changed)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                &mut token1,
            ),
            S_OK
        );
        assert_ne!(token1, 0);

        assert_eq!(
            (vtbl.register_connectivity_hint_changed)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                &mut token2,
            ),
            S_OK
        );
        assert_ne!(token2, 0);
        assert_ne!(token1, token2);

        assert_eq!(
            (vtbl.unregister_connectivity_hint_changed)(std::ptr::null_mut(), token1, 0),
            0
        );
        assert_eq!((vtbl.unregister_connectivity_hint_changed)(obj, 0, 0), 0);
        assert_eq!(
            (vtbl.unregister_connectivity_hint_changed)(obj, token1 + 1000, 0),
            0
        );
        assert_eq!(
            (vtbl.unregister_connectivity_hint_changed)(obj, token1, 1),
            1
        );
        assert_eq!(
            (vtbl.unregister_connectivity_hint_changed)(obj, token1, 1),
            0
        );
        assert_eq!(
            (vtbl.unregister_connectivity_hint_changed)(obj, token2, 0),
            1
        );
        assert_eq!(
            (vtbl.unregister_connectivity_hint_changed)(obj, token2, 0),
            0
        );
    }

    // Slots 4..=14: honest E_NOTIMPL (and slot 7 returns 0)
    nyxia_hle::clear_hle_trace();
    unsafe {
        assert_eq!(
            (vtbl.query_preferred_local_udp_multiplayer_port_async)(obj, std::ptr::null_mut()),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_preferred_local_udp_multiplayer_port_async_result)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.register_preferred_local_udp_multiplayer_port_changed)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.unregister_preferred_local_udp_multiplayer_port_changed)(obj, 7, 0),
            0
        );
        assert_eq!(
            (vtbl.query_security_information_for_url_async)(
                obj,
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_security_information_for_url_async_result_size)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_security_information_for_url_async_result)(
                obj,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_security_information_for_url_utf16_async)(
                obj,
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_security_information_for_url_utf16_async_result_size)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_security_information_for_url_utf16_async_result)(
                obj,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.query_statistics)(obj, 0, std::ptr::null_mut()),
            E_NOTIMPL
        );
    }
    let unimpl_trace = nyxia_hle::recent_hle_calls(16);
    assert!(
        unimpl_trace
            .iter()
            .any(|line| line.contains("QueryPreferredLocalUdpMultiplayerPortAsync() -> E_NOTIMPL"))
    );
    assert!(
        unimpl_trace
            .iter()
            .any(|line| line.contains("QueryStatistics(stat_type=0x0) -> E_NOTIMPL"))
    );

    // QueryInterface, AddRef, Release
    unsafe {
        let mut qi_out: *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(obj, IID_XNETWORKING_PROVIDER.as_ptr(), std::ptr::null_mut()),
            E_POINTER
        );
        qi_out = 0x1234usize as *mut c_void;
        assert_eq!(
            (vtbl.query_interface)(
                std::ptr::null_mut(),
                IID_XNETWORKING_PROVIDER.as_ptr(),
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
            (vtbl.query_interface)(obj, IID_XNETWORKING_PROVIDER.as_ptr(), &mut qi_out),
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
        (PROVIDER_XSYSTEM, IID_XNETWORKING_PROVIDER),
        (PROVIDER_XGAME, IID_XSYSTEM_PROVIDER),
        (PROVIDER_XGAME, IID_XNETWORKING_PROVIDER),
        (PROVIDER_XNETWORKING, IID_XSYSTEM_PROVIDER),
        (PROVIDER_XNETWORKING, IID_XGAME_PROVIDER),
        (PROVIDER_XSYSTEM, IID_IUNKNOWN),
        (PROVIDER_XGAME, IID_IUNKNOWN),
        (bogus, IID_XSYSTEM_PROVIDER),
        (bogus, IID_XNETWORKING_PROVIDER),
        (PROVIDER_XSYSTEM, bogus),
        (PROVIDER_XNETWORKING, bogus),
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
