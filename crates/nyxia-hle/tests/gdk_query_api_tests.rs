use nyxia_hle::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::sync::Mutex;

use nyxia_hle::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use nyxia_hle::gdk::{
    DEFAULT_USER_LOCAL_ID, DEFAULT_USER_XUID, E_ABORT, E_GAMEUSER_FAILED_TO_GET_TOKEN,
    E_GAMEUSER_USER_NOT_FOUND, E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE,
    E_PENDING, E_POINTER, IID_XGAME_PROVIDER, IID_XNETWORKING_PROVIDER, IID_XSYSTEM_PROVIDER,
    IID_XUSER_DEVICE, IID_XUSER_GAMERTAG, IID_XUSER_PROVIDER, IXAsyncProviderVtbl,
    IXGameProviderVtbl, IXNetworkingProviderVtbl, IXSystemProviderVtbl, IXUserDeviceProviderVtbl,
    IXUserGamertagProviderVtbl, IXUserProviderVtbl, LocalUserProfile, PROVIDER_XASYNC,
    PROVIDER_XGAME, PROVIDER_XNETWORKING, PROVIDER_XSYSTEM, PROVIDER_XUSER, PROVIDER_XUSER_DEVICE,
    S_OK, SYNTHETIC_XBOX_TITLE_ID, XAsyncBlock, XAsyncProviderData,
    XNETWORKING_CONNECTIVITY_COST_UNKNOWN, XNETWORKING_CONNECTIVITY_LEVEL_NONE,
    XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT, XNetworkingConnectivityHint, XTaskQueueDispatchMode,
    XTaskQueueHandle, XTaskQueuePort, XTaskQueuePortHandle, XUSER_AGE_GROUP_ADULT,
    XUSER_GAMERTAG_COMPONENT_CLASSIC, XUSER_GAMERTAG_COMPONENT_MODERN,
    XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX, XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN,
    XUSER_STATE_SIGNED_IN, XUserHandle, local_user_profile, set_local_user_profile,
    win64_query_api_impl, win64_xsystem_get_app_specific_device_id, win64_xsystem_get_console_id,
    win64_xtask_queue_close_handle, win64_xtask_queue_create, win64_xtask_queue_create_composite,
    win64_xtask_queue_dispatch, win64_xtask_queue_duplicate_handle, win64_xtask_queue_get_port,
    win64_xtask_queue_submit_callback, win64_xtask_queue_submit_delayed_callback,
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

    assert_eq!(size_of::<IXUserProviderVtbl>(), 35 * size_of::<usize>());
    assert_eq!(offset_of!(IXUserProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXUserProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXUserProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXUserProviderVtbl, duplicate_handle), 0x18);
    assert_eq!(offset_of!(IXUserProviderVtbl, close_handle), 0x20);
    assert_eq!(offset_of!(IXUserProviderVtbl, compare), 0x28);
    assert_eq!(offset_of!(IXUserProviderVtbl, get_max_users), 0x30);
    assert_eq!(offset_of!(IXUserProviderVtbl, add_async), 0x38);
    assert_eq!(offset_of!(IXUserProviderVtbl, add_result), 0x40);
    assert_eq!(offset_of!(IXUserProviderVtbl, get_local_id), 0x48);
    assert_eq!(offset_of!(IXUserProviderVtbl, find_user_by_local_id), 0x50);
    assert_eq!(offset_of!(IXUserProviderVtbl, get_id), 0x58);
    assert_eq!(offset_of!(IXUserProviderVtbl, find_user_by_id), 0x60);
    assert_eq!(offset_of!(IXUserProviderVtbl, get_is_guest), 0x68);
    assert_eq!(offset_of!(IXUserProviderVtbl, get_state), 0x70);
    assert_eq!(offset_of!(IXUserProviderVtbl, get_gamertag), 0x78);
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_gamer_picture_async),
        0x80
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_gamer_picture_result_size),
        0x88
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_gamer_picture_result),
        0x90
    );
    assert_eq!(offset_of!(IXUserProviderVtbl, get_age_group), 0x98);
    assert_eq!(offset_of!(IXUserProviderVtbl, check_privilege), 0xA0);
    assert_eq!(
        offset_of!(IXUserProviderVtbl, resolve_privilege_with_ui_async),
        0xA8
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, resolve_privilege_with_ui_result),
        0xB0
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_token_and_signature_async),
        0xB8
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_token_and_signature_result_size),
        0xC0
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_token_and_signature_result),
        0xC8
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_token_and_signature_utf16_async),
        0xD0
    );
    assert_eq!(
        offset_of!(
            IXUserProviderVtbl,
            get_token_and_signature_utf16_result_size
        ),
        0xD8
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, get_token_and_signature_utf16_result),
        0xE0
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, resolve_issue_with_ui_async),
        0xE8
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, resolve_issue_with_ui_result),
        0xF0
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, resolve_issue_with_ui_utf16_async),
        0xF8
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, resolve_issue_with_ui_utf16_result),
        0x100
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, register_for_change_event),
        0x108
    );
    assert_eq!(
        offset_of!(IXUserProviderVtbl, unregister_for_change_event),
        0x110
    );

    assert_eq!(
        size_of::<IXUserGamertagProviderVtbl>(),
        4 * size_of::<usize>()
    );
    assert_eq!(
        offset_of!(IXUserGamertagProviderVtbl, query_interface),
        0x00
    );
    assert_eq!(offset_of!(IXUserGamertagProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXUserGamertagProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXUserGamertagProviderVtbl, get_gamertag), 0x18);

    assert_eq!(
        size_of::<IXUserDeviceProviderVtbl>(),
        6 * size_of::<usize>()
    );
    assert_eq!(offset_of!(IXUserDeviceProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXUserDeviceProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXUserDeviceProviderVtbl, release), 0x10);
    assert_eq!(
        offset_of!(IXUserDeviceProviderVtbl, find_user_by_device),
        0x18
    );
    assert_eq!(
        offset_of!(
            IXUserDeviceProviderVtbl,
            register_for_device_association_changed
        ),
        0x20
    );
    assert_eq!(
        offset_of!(
            IXUserDeviceProviderVtbl,
            unregister_for_device_association_changed
        ),
        0x28
    );

    assert_eq!(size_of::<XAsyncProviderData>(), 32);
    assert_eq!(offset_of!(XAsyncProviderData, async_block), 0x00);
    assert_eq!(offset_of!(XAsyncProviderData, buffer_size), 0x08);
    assert_eq!(offset_of!(XAsyncProviderData, buffer), 0x10);
    assert_eq!(offset_of!(XAsyncProviderData, context), 0x18);

    assert_eq!(size_of::<IXAsyncProviderVtbl>(), 31 * size_of::<usize>());
    assert_eq!(offset_of!(IXAsyncProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_get_status), 0x18);
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xasync_get_result_size),
        0x20
    );
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_cancel), 0x28);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_run), 0x30);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_begin), 0x38);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_begin_alloc), 0x40);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_schedule), 0x48);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_complete), 0x50);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xasync_get_result), 0x58);
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xtask_queue_create), 0x60);
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_create_composite),
        0x68
    );
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xtask_queue_get_port), 0x70);
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_duplicate_handle),
        0x78
    );
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xtask_queue_dispatch), 0x80);
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_close_handle),
        0x88
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_submit_callback),
        0x90
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_submit_delayed_callback),
        0x98
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_register_wait_handle),
        0xA0
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_unregister_wait_handle),
        0xA8
    );
    assert_eq!(offset_of!(IXAsyncProviderVtbl, xtask_queue_terminate), 0xB0);
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_register_monitor),
        0xB8
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xtask_queue_unregister_monitor),
        0xC0
    );
    assert_eq!(
        offset_of!(
            IXAsyncProviderVtbl,
            xtask_queue_get_current_process_task_queue
        ),
        0xC8
    );
    assert_eq!(
        offset_of!(
            IXAsyncProviderVtbl,
            xtask_queue_set_current_process_task_queue
        ),
        0xD0
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xthread_is_time_sensitive),
        0xD8
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xthread_set_time_sensitive),
        0xE0
    );
    assert_eq!(
        offset_of!(IXAsyncProviderVtbl, xthread_assert_not_time_sensitive),
        0xE8
    );
    assert_eq!(offset_of!(IXAsyncProviderVtbl, reserved), 0xF0);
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
        let prev_trace = nyxia_hle::hle_trace_stderr_enabled();
        nyxia_hle::set_hle_trace_stderr(true);
        assert_eq!((vtbl.launch_title)(obj, 1, 2, 3), E_NOTIMPL);
        assert_eq!(
            (vtbl.launch_title)(std::ptr::null_mut(), 0, 0, 0),
            E_NOTIMPL
        );
        let launch_trace = nyxia_hle::recent_hle_calls(8);
        nyxia_hle::set_hle_trace_stderr(prev_trace);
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
    let prev_trace = nyxia_hle::hle_trace_stderr_enabled();
    nyxia_hle::set_hle_trace_stderr(true);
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
    nyxia_hle::set_hle_trace_stderr(prev_trace);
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
        (PROVIDER_XUSER, IID_XSYSTEM_PROVIDER),
        (PROVIDER_XUSER, IID_XUSER_DEVICE),
        (PROVIDER_XUSER_DEVICE, IID_XUSER_PROVIDER),
        (PROVIDER_XUSER_DEVICE, IID_XUSER_GAMERTAG),
        (PROVIDER_XASYNC, IID_XUSER_PROVIDER),
        (PROVIDER_XASYNC, IID_XSYSTEM_PROVIDER),
        (bogus, IID_XSYSTEM_PROVIDER),
        (bogus, IID_XNETWORKING_PROVIDER),
        (bogus, IID_XUSER_PROVIDER),
        (bogus, IID_XUSER_DEVICE),
        (PROVIDER_XSYSTEM, bogus),
        (PROVIDER_XNETWORKING, bogus),
        (PROVIDER_XUSER, bogus),
        (PROVIDER_XUSER_DEVICE, bogus),
        (PROVIDER_XASYNC, bogus),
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

#[test]
fn query_api_impl_xuser_provider_and_gamertag_multi_iid() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let saved_profile = local_user_profile();
    set_local_user_profile(LocalUserProfile {
        gamertag: "Nyxia User".to_string(),
        xuid: DEFAULT_USER_XUID,
        local_id: DEFAULT_USER_LOCAL_ID,
    });
    nyxia_hle::clear_hle_trace();

    let mut obj: *mut c_void = std::ptr::null_mut();
    let hr = unsafe { win64_query_api_impl(&PROVIDER_XUSER, &IID_XUSER_PROVIDER, &mut obj) };
    assert_eq!(hr, S_OK);
    assert!(!obj.is_null());
    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={01ACD177-91F9-4763-A38E-CCBB55CE32E0}, iid={EB9BF948-18DC-4D82-BBCC-40E0A809C4C0}) -> S_OK"
    )));

    // Self-IID & IUnknown queries succeed cleanly.
    for iid in [PROVIDER_XUSER, IID_IUNKNOWN] {
        let mut p: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { win64_query_api_impl(&PROVIDER_XUSER, &iid, &mut p) },
            S_OK
        );
        let pv = unsafe { &*(*(p as *const ComObject<IXUserProviderVtbl>)).lp_vtbl };
        let rel = pv.release;
        assert_eq!(unsafe { rel(p) }, 0);
    }

    // Direct QueryApiImpl for IID_XUSER_GAMERTAG works and can QI back to IXUserProvider.
    let mut direct_gt: *mut c_void = std::ptr::null_mut();
    nyxia_hle::clear_hle_trace();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XUSER, &IID_XUSER_GAMERTAG, &mut direct_gt) },
        S_OK
    );
    let gt_trace = nyxia_hle::recent_hle_calls(8);
    assert!(gt_trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={01ACD177-91F9-4763-A38E-CCBB55CE32E0}, iid={CEF4FAC0-7676-4A94-A119-4C43F9EB5B74}) -> S_OK"
    )));
    let direct_gt_vtbl =
        unsafe { &*(*(direct_gt as *const ComObject<IXUserGamertagProviderVtbl>)).lp_vtbl };
    let direct_gt_rel = direct_gt_vtbl.release;
    let mut back_to_user: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (direct_gt_vtbl.query_interface)(
                direct_gt,
                IID_XUSER_PROVIDER.as_ptr(),
                &mut back_to_user,
            )
        },
        S_OK
    );
    let back_rel =
        unsafe { &*(*(back_to_user as *const ComObject<IXUserProviderVtbl>)).lp_vtbl }.release;
    assert_eq!(unsafe { back_rel(back_to_user) }, 1);
    assert_eq!(unsafe { direct_gt_rel(direct_gt) }, 0);

    let vtbl = unsafe { &*(*(obj as *const ComObject<IXUserProviderVtbl>)).lp_vtbl };
    let user_rel = vtbl.release;
    let mut gt_obj: *mut c_void = std::ptr::null_mut();
    let mut unk_from_user: *mut c_void = std::ptr::null_mut();
    let mut unk_from_gt: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.query_interface)(obj, IID_XUSER_GAMERTAG.as_ptr(), &mut gt_obj),
            S_OK
        );
        assert_eq!(
            (vtbl.query_interface)(obj, IID_IUNKNOWN.as_ptr(), &mut unk_from_user),
            S_OK
        );
        let gt_vtbl = &*(*(gt_obj as *const ComObject<IXUserGamertagProviderVtbl>)).lp_vtbl;
        assert_eq!(
            (gt_vtbl.query_interface)(gt_obj, IID_IUNKNOWN.as_ptr(), &mut unk_from_gt),
            S_OK
        );
        assert_eq!(unk_from_user, unk_from_gt);

        let mut max_users = 0u32;
        assert_eq!((vtbl.get_max_users)(obj, &mut max_users), S_OK);
        assert_eq!(max_users, 1);

        let mut block = XAsyncBlock::default();
        let mut user: XUserHandle = std::ptr::null_mut();
        assert_eq!((vtbl.add_async)(obj, 0, &mut block), S_OK);
        assert_eq!((vtbl.add_result)(obj, &mut block, &mut user), S_OK);
        assert!(!user.is_null());

        let mut dup: XUserHandle = std::ptr::null_mut();
        assert_eq!((vtbl.duplicate_handle)(obj, user, &mut dup), S_OK);
        assert_eq!((vtbl.compare)(obj, user, dup), 0);

        let mut local_id = 0u64;
        let mut xuid = 0u64;
        let mut is_guest = true;
        let mut state = 99u32;
        let mut age = 0u32;
        let mut has_priv = false;
        let mut priv_reason = 99u32;
        assert_eq!((vtbl.get_local_id)(obj, user, &mut local_id), S_OK);
        assert_eq!(local_id, DEFAULT_USER_LOCAL_ID);
        assert_eq!((vtbl.get_id)(obj, user, &mut xuid), S_OK);
        assert_eq!(xuid, DEFAULT_USER_XUID);
        assert_eq!((vtbl.get_is_guest)(obj, user, &mut is_guest), S_OK);
        assert!(!is_guest);
        assert_eq!((vtbl.get_state)(obj, user, &mut state), S_OK);
        assert_eq!(state, XUSER_STATE_SIGNED_IN);
        assert_eq!((vtbl.get_age_group)(obj, user, &mut age), S_OK);
        assert_eq!(age, XUSER_AGE_GROUP_ADULT);
        assert_eq!(
            (vtbl.check_privilege)(obj, user, 0, 1, &mut has_priv, &mut priv_reason),
            S_OK
        );
        assert!(has_priv);
        assert_eq!(priv_reason, 0);

        let mut found: XUserHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.find_user_by_local_id)(obj, DEFAULT_USER_LOCAL_ID, &mut found),
            S_OK
        );
        assert_eq!((vtbl.compare)(obj, user, found), 0);
        (vtbl.close_handle)(obj, found);
        assert_eq!(
            (vtbl.find_user_by_local_id)(obj, 999, &mut found),
            E_GAMEUSER_USER_NOT_FOUND
        );
        assert!(found.is_null());
        assert_eq!(
            (vtbl.find_user_by_id)(obj, DEFAULT_USER_XUID, &mut found),
            S_OK
        );
        (vtbl.close_handle)(obj, found);
        assert_eq!(
            (vtbl.find_user_by_id)(obj, 0xDEAD, &mut found),
            E_GAMEUSER_USER_NOT_FOUND
        );
        assert!(found.is_null());

        // Gamertag via both IXUserProvider and IXUserGamertagProvider.
        let mut buf = [0u8; 64];
        let mut used = 0usize;
        for comp in [
            XUSER_GAMERTAG_COMPONENT_CLASSIC,
            XUSER_GAMERTAG_COMPONENT_MODERN,
            XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN,
        ] {
            assert_eq!(
                (vtbl.get_gamertag)(obj, user, comp, buf.len(), buf.as_mut_ptr(), &mut used),
                S_OK
            );
            assert_eq!(&buf[..used], b"Nyxia User\0");
            assert_eq!(
                (gt_vtbl.get_gamertag)(gt_obj, user, comp, buf.len(), buf.as_mut_ptr(), &mut used),
                S_OK
            );
            assert_eq!(&buf[..used], b"Nyxia User\0");
        }
        assert_eq!(
            (vtbl.get_gamertag)(
                obj,
                user,
                XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX,
                buf.len(),
                buf.as_mut_ptr(),
                &mut used
            ),
            S_OK
        );
        assert_eq!(&buf[..used], b"\0");

        // Privilege UI resolve succeeds; token & signature returns offline error.
        let mut priv_block = XAsyncBlock::default();
        assert_eq!(
            (vtbl.resolve_privilege_with_ui_async)(obj, user, 0, 1, &mut priv_block),
            S_OK
        );
        assert_eq!(
            (vtbl.resolve_privilege_with_ui_result)(obj, &mut priv_block),
            S_OK
        );

        let mut tok_block = XAsyncBlock::default();
        let mut tok_size = 0usize;
        assert_eq!(
            (vtbl.get_token_and_signature_async)(
                obj,
                user,
                0,
                b"GET\0".as_ptr(),
                b"https://example.invalid\0".as_ptr(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &mut tok_block
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.get_token_and_signature_result_size)(obj, &mut tok_block, &mut tok_size),
            E_GAMEUSER_FAILED_TO_GET_TOKEN
        );
        assert_eq!(
            (vtbl.get_token_and_signature_result)(
                obj,
                &mut tok_block,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_GAMEUSER_FAILED_TO_GET_TOKEN
        );

        // Fail-closed E_NOTIMPL slots (16..=18, 26..=32).
        assert_eq!(
            (vtbl.get_gamer_picture_async)(obj, user, 0, std::ptr::null_mut()),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.get_gamer_picture_result_size)(obj, std::ptr::null_mut(), std::ptr::null_mut()),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.get_gamer_picture_result)(
                obj,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.get_token_and_signature_utf16_async)(
                obj,
                user,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.get_token_and_signature_utf16_result_size)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.get_token_and_signature_utf16_result)(
                obj,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.resolve_issue_with_ui_async)(obj, user, std::ptr::null(), std::ptr::null_mut()),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.resolve_issue_with_ui_result)(obj, std::ptr::null_mut()),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.resolve_issue_with_ui_utf16_async)(
                obj,
                user,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.resolve_issue_with_ui_utf16_result)(obj, std::ptr::null_mut()),
            E_NOTIMPL
        );

        // Change event registration.
        let dummy_cb = 0x1234usize as *const c_void;
        let mut t1 = 0u64;
        let mut t2 = 0u64;
        assert_eq!(
            (vtbl.register_for_change_event)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                &mut t1
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.register_for_change_event)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                &mut t2
            ),
            S_OK
        );
        assert_ne!(t1, 0);
        assert_ne!(t1, t2);
        assert!((vtbl.unregister_for_change_event)(obj, t1, true));
        assert!(!(vtbl.unregister_for_change_event)(obj, t1, true));
        assert!((vtbl.unregister_for_change_event)(obj, t2, false));

        (vtbl.close_handle)(obj, dup);
        (vtbl.close_handle)(obj, user);

        let gt_rel = gt_vtbl.release;
        assert_eq!(unk_from_gt, obj);
        assert_eq!(user_rel(unk_from_gt), 3);
        assert_eq!(user_rel(unk_from_user), 2);
        assert_eq!(gt_rel(gt_obj), 1);
        assert_eq!(user_rel(obj), 0);
    }

    set_local_user_profile(saved_profile);
}

#[test]
fn query_api_impl_xuser_device_provider() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    nyxia_hle::clear_hle_trace();

    let mut obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XUSER_DEVICE, &IID_XUSER_DEVICE, &mut obj) },
        S_OK
    );
    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={7D824997-10DC-45AB-86B7-2737767C0BF1}, iid={0CC6A956-E7E1-4FDF-9341-9D5DA649EBC8}) -> S_OK"
    )));

    let mut unk_obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XUSER_DEVICE, &IID_IUNKNOWN, &mut unk_obj) },
        S_OK
    );
    let unk_rel =
        unsafe { &*(*(unk_obj as *const ComObject<IXUserDeviceProviderVtbl>)).lp_vtbl }.release;
    assert_eq!(unsafe { unk_rel(unk_obj) }, 0);

    let vtbl = unsafe { &*(*(obj as *const ComObject<IXUserDeviceProviderVtbl>)).lp_vtbl };
    let rel = vtbl.release;
    unsafe {
        let mut user: XUserHandle = 0x1234usize as XUserHandle;
        assert_eq!(
            (vtbl.find_user_by_device)(obj, std::ptr::null(), &mut user),
            E_GAMEUSER_USER_NOT_FOUND
        );
        assert!(user.is_null());

        let dummy_cb = 0x5678usize as *const c_void;
        let mut tok = 0u64;
        assert_eq!(
            (vtbl.register_for_device_association_changed)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_cb,
                &mut tok
            ),
            S_OK
        );
        assert_ne!(tok, 0);
        assert!((vtbl.unregister_for_device_association_changed)(
            obj, tok, false
        ));
        assert!(!(vtbl.unregister_for_device_association_changed)(
            obj, tok, false
        ));
        assert_eq!(rel(obj), 0);
    }
}

#[test]
fn query_api_impl_xasync_provider_async_queue_and_thread() {
    use nyxia_hle::nyxia_guest_fn;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    nyxia_hle::clear_hle_trace();

    let mut obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XASYNC, &PROVIDER_XASYNC, &mut obj) },
        S_OK
    );
    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={073B7DCB-1FCF-4030-94BE-E3C9EB623428}, iid={073B7DCB-1FCF-4030-94BE-E3C9EB623428}) -> S_OK"
    )));

    let mut unk_obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XASYNC, &IID_IUNKNOWN, &mut unk_obj) },
        S_OK
    );
    let unk_rel =
        unsafe { &*(*(unk_obj as *const ComObject<IXAsyncProviderVtbl>)).lp_vtbl }.release;
    assert_eq!(unsafe { unk_rel(unk_obj) }, 0);

    let vtbl = unsafe { &*(*(obj as *const ComObject<IXAsyncProviderVtbl>)).lp_vtbl };
    let rel = vtbl.release;

    static WORK_CALLED: AtomicBool = AtomicBool::new(false);
    static TERM_CALLED: AtomicBool = AtomicBool::new(false);
    static COMPLETION_COUNT: AtomicU32 = AtomicU32::new(0);
    static RESULT_VAL: AtomicU32 = AtomicU32::new(0x1122_3344);
    static TEST_IDENTITY: u32 = 0x5A;
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_async_work(_block: *mut XAsyncBlock) -> i32 {
            WORK_CALLED.store(true, Ordering::Release);
            S_OK
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_async_work_pending(_block: *mut XAsyncBlock) -> i32 {
            E_PENDING
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_term_cb(_ctx: *mut c_void) {
            TERM_CALLED.store(true, Ordering::Release);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_completion_cb(_block: *mut XAsyncBlock) {
            COMPLETION_COUNT.fetch_add(1, Ordering::AcqRel);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_provider_cb(op: u32, data: *const XAsyncProviderData) -> i32 {
            match op {
                0 => S_OK,
                1 => {
                    // Match Microsoft's documented custom-provider example verbatim:
                    // call XAsyncComplete(block, S_OK, 4) inside DoWork, then return S_OK.
                    let block = unsafe { (*data).async_block };
                    let p_obj = unsafe { (*data).context };
                    let p_vtbl = unsafe { &*(*(p_obj as *const ComObject<IXAsyncProviderVtbl>)).lp_vtbl };
                    unsafe { (p_vtbl.xasync_complete)(p_obj, block, S_OK, 4) };
                    S_OK
                }
                2 => {
                    let val = RESULT_VAL.load(Ordering::Acquire).to_le_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(val.as_ptr(), (*data).buffer.cast::<u8>(), 4);
                    }
                    S_OK
                }
                _ => E_INVALIDARG,
            }
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_failing_begin_cb(
            op: u32,
            _data: *const XAsyncProviderData,
        ) -> i32 {
            if op == 0 { E_INVALIDARG } else { S_OK }
        }
    }

    WORK_CALLED.store(false, Ordering::Release);
    TERM_CALLED.store(false, Ordering::Release);
    COMPLETION_COUNT.store(0, Ordering::Release);

    unsafe {
        let mut q: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_create)(
                obj,
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut q
            ),
            S_OK
        );
        let mut q_dup: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_duplicate_handle)(obj, q, &mut q_dup),
            S_OK
        );
        assert_eq!(q_dup, q);

        // XAsyncRun on manual queue.
        let mut run_block = XAsyncBlock {
            queue: q,
            ..XAsyncBlock::default()
        };
        assert_eq!(
            (vtbl.xasync_run)(obj, &mut run_block, test_async_work as *const c_void),
            S_OK
        );
        assert_eq!(
            (vtbl.xasync_get_status)(obj, &mut run_block, false),
            E_PENDING
        );
        assert!((vtbl.xtask_queue_dispatch)(
            obj,
            q,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert!(WORK_CALLED.load(Ordering::Acquire));
        assert_eq!((vtbl.xasync_get_status)(obj, &mut run_block, false), S_OK);

        // XAsyncRun work returning E_PENDING stays pending until explicitly completed.
        let mut pending_run = XAsyncBlock {
            queue: q,
            ..XAsyncBlock::default()
        };
        assert_eq!(
            (vtbl.xasync_run)(
                obj,
                &mut pending_run,
                test_async_work_pending as *const c_void
            ),
            S_OK
        );
        assert!((vtbl.xtask_queue_dispatch)(
            obj,
            q,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert_eq!(
            (vtbl.xasync_get_status)(obj, &mut pending_run, false),
            E_PENDING
        );
        // XAsyncComplete(E_PENDING) is a no-op; failure discards required size.
        (vtbl.xasync_complete)(obj, &mut pending_run, E_PENDING, 16);
        assert_eq!(
            (vtbl.xasync_get_status)(obj, &mut pending_run, false),
            E_PENDING
        );
        (vtbl.xasync_complete)(obj, &mut pending_run, E_INVALIDARG, 99);
        assert_eq!(
            (vtbl.xasync_get_status)(obj, &mut pending_run, false),
            E_INVALIDARG
        );
        let mut fail_sz = 123usize;
        assert_eq!(
            (vtbl.xasync_get_result_size)(obj, &mut pending_run, &mut fail_sz),
            S_OK
        );
        assert_eq!(fail_sz, 0);

        // Failing Begin completes block with failure HRESULT and XAsyncBegin returns S_OK.
        let mut fail_begin_block = XAsyncBlock {
            queue: q,
            ..XAsyncBlock::default()
        };
        assert_eq!(
            (vtbl.xasync_begin)(
                obj,
                &mut fail_begin_block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                test_failing_begin_cb as *const c_void
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.xasync_get_status)(obj, &mut fail_begin_block, false),
            E_INVALIDARG
        );

        // XAsyncBegin -> XAsyncSchedule -> DoWork completes(S_OK, 4) and returns S_OK ->
        // first-terminal-wins preserves size=4, fires completion callback once, checks identity.
        let id_ptr = (&TEST_IDENTITY as *const u32).cast::<c_void>();
        let mut prov_block = XAsyncBlock {
            queue: q,
            callback: Some(test_completion_cb),
            ..XAsyncBlock::default()
        };
        assert_eq!(
            (vtbl.xasync_begin)(
                obj,
                &mut prov_block,
                obj,
                id_ptr,
                b"test\0".as_ptr(),
                test_provider_cb as *const c_void
            ),
            S_OK
        );
        assert_eq!((vtbl.xasync_schedule)(obj, &mut prov_block, 0), S_OK);
        assert!((vtbl.xtask_queue_dispatch)(
            obj,
            q,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert!((vtbl.xtask_queue_dispatch)(
            obj,
            q,
            XTaskQueuePort::Completion as u32,
            0
        ));
        assert_eq!(COMPLETION_COUNT.load(Ordering::Acquire), 1);
        assert_eq!((vtbl.xasync_get_status)(obj, &mut prov_block, false), S_OK);
        let mut sz = 0usize;
        assert_eq!(
            (vtbl.xasync_get_result_size)(obj, &mut prov_block, &mut sz),
            S_OK
        );
        assert_eq!(sz, 4);
        let mut out_val = 0u32;
        let mut used = 0usize;
        // Mismatched identity is rejected with E_INVALIDARG.
        assert_eq!(
            (vtbl.xasync_get_result)(
                obj,
                &mut prov_block,
                std::ptr::null(),
                4,
                (&mut out_val as *mut u32).cast::<c_void>(),
                &mut used
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.xasync_get_result)(
                obj,
                &mut prov_block,
                id_ptr,
                4,
                (&mut out_val as *mut u32).cast::<c_void>(),
                &mut used
            ),
            S_OK
        );
        assert_eq!(used, 4);
        assert_eq!(out_val, 0x1122_3344);

        // XAsyncCancel on pending block.
        let mut cancel_block = XAsyncBlock {
            queue: q,
            ..XAsyncBlock::default()
        };
        assert_eq!(
            (vtbl.xasync_begin)(
                obj,
                &mut cancel_block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null()
            ),
            S_OK
        );
        (vtbl.xasync_cancel)(obj, &mut cancel_block);
        assert_eq!(
            (vtbl.xasync_get_status)(obj, &mut cancel_block, false),
            E_ABORT
        );

        // Monitor token & terminate marks queue closed, drains pending work, fires callback.
        let mut mon_tok = 0u64;
        assert_eq!(
            (vtbl.xtask_queue_register_monitor)(
                obj,
                q,
                std::ptr::null_mut(),
                test_term_cb as *const c_void,
                &mut mon_tok
            ),
            S_OK
        );
        assert_ne!(mon_tok, 0);
        (vtbl.xtask_queue_unregister_monitor)(obj, q, mon_tok);
        let mut after_term = XAsyncBlock {
            queue: q,
            ..XAsyncBlock::default()
        };
        assert_eq!(
            (vtbl.xasync_run)(obj, &mut after_term, test_async_work as *const c_void),
            S_OK
        );
        WORK_CALLED.store(false, Ordering::Release);
        assert_eq!(
            (vtbl.xtask_queue_terminate)(
                obj,
                q,
                true,
                std::ptr::null_mut(),
                test_term_cb as *const c_void
            ),
            S_OK
        );
        assert!(TERM_CALLED.load(Ordering::Acquire));
        assert!(!(vtbl.xtask_queue_dispatch)(
            obj,
            q,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert!(!WORK_CALLED.load(Ordering::Acquire));
        assert_eq!(
            (vtbl.xtask_queue_submit_callback)(
                obj,
                q,
                XTaskQueuePort::Work as u32,
                std::ptr::null_mut(),
                test_term_cb as *const c_void
            ),
            E_ABORT
        );

        // XThread* time sensitivity helpers.
        let prev_sens = (vtbl.xthread_is_time_sensitive)(obj);
        assert_eq!((vtbl.xthread_set_time_sensitive)(obj, true), S_OK);
        assert!((vtbl.xthread_is_time_sensitive)(obj));
        (vtbl.xthread_assert_not_time_sensitive)(obj);
        assert_eq!((vtbl.xthread_set_time_sensitive)(obj, prev_sens), S_OK);

        // Current process task queue get/set (restore previous).
        let mut prev_ptq: XTaskQueueHandle = std::ptr::null_mut();
        assert!((vtbl.xtask_queue_get_current_process_task_queue)(
            obj,
            &mut prev_ptq
        ));
        (vtbl.xtask_queue_set_current_process_task_queue)(obj, q);
        let mut fetched: XTaskQueueHandle = std::ptr::null_mut();
        assert!((vtbl.xtask_queue_get_current_process_task_queue)(
            obj,
            &mut fetched
        ));
        assert_eq!(fetched, q);
        (vtbl.xtask_queue_close_handle)(obj, fetched);
        (vtbl.xtask_queue_set_current_process_task_queue)(obj, prev_ptq);
        (vtbl.xtask_queue_close_handle)(obj, prev_ptq);

        // Fail-closed E_NOTIMPL slots.
        assert_eq!(
            (vtbl.xasync_begin_alloc)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.xtask_queue_register_wait_handle)(
                obj,
                q,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.xtask_queue_unregister_wait_handle)(obj, q, 1),
            E_NOTIMPL
        );
        assert_eq!((vtbl.reserved)(obj), E_NOTIMPL);

        // Slots 13 and 14 reject null `this` with E_INVALIDARG and validate args when live.
        assert_eq!(
            (vtbl.xtask_queue_create_composite)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.xtask_queue_get_port)(std::ptr::null_mut(), q, 0, std::ptr::null_mut()),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.xtask_queue_create_composite)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        assert_eq!(
            (vtbl.xtask_queue_get_port)(obj, q, 0, std::ptr::null_mut()),
            E_POINTER
        );

        (vtbl.xtask_queue_close_handle)(obj, q_dup);
        (vtbl.xtask_queue_close_handle)(obj, q);
        assert_eq!(rel(obj), 0);
    }
}

#[test]
fn task_queue_get_port_and_create_composite_exports_and_validation() {
    use nyxia_hle::ExportRegistry;
    use nyxia_hle::pe::ImportSymbol;

    let mut reg = ExportRegistry::new();
    nyxia_hle::register_gdk_exports(&mut reg);
    for module in ["xgameruntime.dll", "xgameplatform.dll"] {
        for sym in ["XTaskQueueGetPort", "XTaskQueueCreateComposite"] {
            assert!(
                reg.resolve(
                    module,
                    &ImportSymbol::Name {
                        name: sym.into(),
                        hint: 0,
                    },
                )
                .is_some(),
                "expected {module}!{sym} to be registered"
            );
        }
    }

    unsafe {
        // XTaskQueueGetPort validation order: E_POINTER -> E_HANDLE -> E_INVALIDARG.
        assert_eq!(
            win64_xtask_queue_get_port(std::ptr::null_mut(), 99, std::ptr::null_mut()),
            E_POINTER
        );
        let sentinel = 0xDEAD_BEEFusize as XTaskQueuePortHandle;
        let mut out_port = sentinel;
        assert_eq!(
            win64_xtask_queue_get_port(std::ptr::null_mut(), 99, &mut out_port),
            E_HANDLE
        );
        assert!(out_port.is_null());

        out_port = sentinel;
        assert_eq!(
            win64_xtask_queue_get_port(0xBAD0_0001usize as XTaskQueueHandle, 99, &mut out_port),
            E_HANDLE
        );
        assert!(out_port.is_null());

        let mut q: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut q,
            ),
            S_OK
        );

        out_port = sentinel;
        assert_eq!(
            win64_xtask_queue_get_port(q, 2, &mut out_port),
            E_INVALIDARG
        );
        assert!(out_port.is_null());

        // Stable retrieval for both Work and Completion, including through duplicate handle.
        let mut work_a: XTaskQueuePortHandle = std::ptr::null_mut();
        let mut work_b: XTaskQueuePortHandle = std::ptr::null_mut();
        let mut comp_a: XTaskQueuePortHandle = std::ptr::null_mut();
        let mut comp_b: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_get_port(q, XTaskQueuePort::Work as u32, &mut work_a),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_get_port(q, XTaskQueuePort::Completion as u32, &mut comp_a),
            S_OK
        );
        assert!(!work_a.is_null());
        assert!(!comp_a.is_null());
        assert_ne!(work_a, comp_a);

        let mut q_dup: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(win64_xtask_queue_duplicate_handle(q, &mut q_dup), S_OK);
        assert_eq!(
            win64_xtask_queue_get_port(q_dup, XTaskQueuePort::Work as u32, &mut work_b),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_get_port(q_dup, XTaskQueuePort::Completion as u32, &mut comp_b),
            S_OK
        );
        assert_eq!(work_a, work_b);
        assert_eq!(comp_a, comp_b);

        // XTaskQueueCreateComposite validation: E_POINTER, null/unknown/queue handle as port.
        assert_eq!(
            win64_xtask_queue_create_composite(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_POINTER
        );
        let q_sentinel = 0xCAFE_BABEusize as XTaskQueueHandle;
        let mut out_q = q_sentinel;
        assert_eq!(
            win64_xtask_queue_create_composite(std::ptr::null_mut(), comp_a, &mut out_q),
            E_HANDLE
        );
        assert!(out_q.is_null());

        out_q = q_sentinel;
        assert_eq!(
            win64_xtask_queue_create_composite(work_a, std::ptr::null_mut(), &mut out_q),
            E_HANDLE
        );
        assert!(out_q.is_null());

        out_q = q_sentinel;
        assert_eq!(
            win64_xtask_queue_create_composite(
                0xBAD1_0001usize as XTaskQueuePortHandle,
                comp_a,
                &mut out_q,
            ),
            E_HANDLE
        );
        assert!(out_q.is_null());

        // Passing a queue handle instead of a port handle must fail with E_HANDLE.
        out_q = q_sentinel;
        assert_eq!(
            win64_xtask_queue_create_composite(q, comp_a, &mut out_q),
            E_HANDLE
        );
        assert!(out_q.is_null());

        // Closing one duplicate handle keeps port handles live; closing the last invalidates them.
        win64_xtask_queue_close_handle(q);
        let mut still_valid: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_create_composite(work_a, work_a, &mut still_valid),
            S_OK
        );
        assert!(!still_valid.is_null());

        win64_xtask_queue_close_handle(q_dup);
        out_q = q_sentinel;
        assert_eq!(
            win64_xtask_queue_create_composite(work_a, comp_a, &mut out_q),
            E_HANDLE
        );
        assert!(out_q.is_null());

        // Closed queue fails GetPort with E_HANDLE.
        out_port = sentinel;
        assert_eq!(
            win64_xtask_queue_get_port(q_dup, XTaskQueuePort::Work as u32, &mut out_port),
            E_HANDLE
        );
        assert!(out_port.is_null());

        win64_xtask_queue_close_handle(still_valid);
    }
}

#[test]
fn task_queue_composite_manual_immediate_and_cross_queue_dispatch() {
    use nyxia_hle::nyxia_guest_fn;
    use std::sync::atomic::{AtomicU32, Ordering};

    nyxia_guest_fn! {
        unsafe extern "win64" fn bump_counter(ctx: *mut c_void, _canceled: bool) {
            unsafe {
                let counter = &*(ctx as *const AtomicU32);
                counter.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    let work_hits = AtomicU32::new(0);
    let comp_hits = AtomicU32::new(0);
    let imm_hits = AtomicU32::new(0);

    unsafe {
        // q1: (Manual, Manual), q2: (Manual, Immediate)
        let mut q1: XTaskQueueHandle = std::ptr::null_mut();
        let mut q2: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut q1,
            ),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Immediate as u32,
                &mut q2,
            ),
            S_OK
        );

        let mut q1_work: XTaskQueuePortHandle = std::ptr::null_mut();
        let mut q2_comp: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_get_port(q1, XTaskQueuePort::Work as u32, &mut q1_work),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_get_port(q2, XTaskQueuePort::Completion as u32, &mut q2_comp),
            S_OK
        );

        // Same-port composite: both Work and Completion route onto q1.work.
        let mut same_port_q: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_create_composite(q1_work, q1_work, &mut same_port_q),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_submit_callback(
                same_port_q,
                XTaskQueuePort::Work as u32,
                (&work_hits as *const AtomicU32) as *mut c_void,
                Some(bump_counter),
            ),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_submit_callback(
                same_port_q,
                XTaskQueuePort::Completion as u32,
                (&comp_hits as *const AtomicU32) as *mut c_void,
                Some(bump_counter),
            ),
            S_OK
        );
        // Dispatching q1.work drains both work and completion items submitted to same_port_q.
        assert!(win64_xtask_queue_dispatch(
            q1,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert!(win64_xtask_queue_dispatch(
            q1,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert!(!win64_xtask_queue_dispatch(
            q1,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert_eq!(work_hits.load(Ordering::Acquire), 1);
        assert_eq!(comp_hits.load(Ordering::Acquire), 1);

        // Cross-queue composite: (q1.work [Manual], q2.completion [Immediate]).
        let mut cross_q: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xtask_queue_create_composite(q1_work, q2_comp, &mut cross_q),
            S_OK
        );
        // Immediate completion executes inline on submit.
        assert_eq!(
            win64_xtask_queue_submit_callback(
                cross_q,
                XTaskQueuePort::Completion as u32,
                (&imm_hits as *const AtomicU32) as *mut c_void,
                Some(bump_counter),
            ),
            S_OK
        );
        assert_eq!(imm_hits.load(Ordering::Acquire), 1);

        // Close originating queues BEFORE submitting/dispatching more work on cross_q.
        win64_xtask_queue_close_handle(q1);
        win64_xtask_queue_close_handle(q2);

        assert_eq!(
            win64_xtask_queue_submit_callback(
                cross_q,
                XTaskQueuePort::Work as u32,
                (&work_hits as *const AtomicU32) as *mut c_void,
                Some(bump_counter),
            ),
            S_OK
        );
        assert!(win64_xtask_queue_dispatch(
            cross_q,
            XTaskQueuePort::Work as u32,
            0
        ));
        assert_eq!(work_hits.load(Ordering::Acquire), 2);
        assert_eq!(
            win64_xtask_queue_submit_callback(
                cross_q,
                XTaskQueuePort::Completion as u32,
                (&imm_hits as *const AtomicU32) as *mut c_void,
                Some(bump_counter),
            ),
            S_OK
        );
        assert_eq!(imm_hits.load(Ordering::Acquire), 2);

        win64_xtask_queue_close_handle(same_port_q);
        win64_xtask_queue_close_handle(cross_q);
    }
}

#[test]
fn task_queue_composite_threadpool_survives_origin_close_and_provider_terminate_isolation() {
    use nyxia_hle::nyxia_guest_fn;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    nyxia_guest_fn! {
        unsafe extern "win64" fn bump_counter(ctx: *mut c_void, _canceled: bool) {
            unsafe {
                let counter = &*(ctx as *const AtomicU32);
                counter.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn set_flag(ctx: *mut c_void) {
            unsafe {
                let flag = &*(ctx as *const AtomicBool);
                flag.store(true, Ordering::Release);
            }
        }
    }

    let mut obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XASYNC, &PROVIDER_XASYNC, &mut obj) },
        S_OK
    );
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXAsyncProviderVtbl>)).lp_vtbl };
    let rel = vtbl.release;

    struct HitRecord {
        normal: AtomicU32,
        canceled: AtomicU32,
    }

    nyxia_guest_fn! {
        unsafe extern "win64" fn record_hit(ctx: *mut c_void, canceled: bool) {
            unsafe {
                let rec = &*(ctx as *const HitRecord);
                if canceled {
                    rec.canceled.fetch_add(1, Ordering::AcqRel);
                } else {
                    rec.normal.fetch_add(1, Ordering::AcqRel);
                }
            }
        }
    }

    let tp_hits = AtomicU32::new(0);
    let delayed_rec = HitRecord {
        normal: AtomicU32::new(0),
        canceled: AtomicU32::new(0),
    };
    let orig_rec = HitRecord {
        normal: AtomicU32::new(0),
        canceled: AtomicU32::new(0),
    };
    let term_fired = AtomicBool::new(false);

    let wait_for = |counter: &AtomicU32, target: u32| {
        let deadline = Instant::now() + Duration::from_secs(2);
        while counter.load(Ordering::Acquire) < target && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(counter.load(Ordering::Acquire), target);
    };

    unsafe {
        // Part 1: ThreadPool composite created via IXAsyncProvider slots 14 & 13 survives
        // closing the originating queue handle.
        let mut orig: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_create)(
                obj,
                XTaskQueueDispatchMode::ThreadPool as u32,
                XTaskQueueDispatchMode::ThreadPool as u32,
                &mut orig,
            ),
            S_OK
        );
        let mut orig_work: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_get_port)(obj, orig, XTaskQueuePort::Work as u32, &mut orig_work),
            S_OK
        );
        let mut comp: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_create_composite)(obj, orig_work, orig_work, &mut comp),
            S_OK
        );

        // Close originating queue first; shared ThreadPool worker must keep serving composite.
        (vtbl.xtask_queue_close_handle)(obj, orig);

        assert_eq!(
            (vtbl.xtask_queue_submit_callback)(
                obj,
                comp,
                XTaskQueuePort::Work as u32,
                (&tp_hits as *const AtomicU32) as *mut c_void,
                bump_counter as *const c_void,
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.xtask_queue_submit_callback)(
                obj,
                comp,
                XTaskQueuePort::Completion as u32,
                (&tp_hits as *const AtomicU32) as *mut c_void,
                bump_counter as *const c_void,
            ),
            S_OK
        );
        wait_for(&tp_hits, 2);
        (vtbl.xtask_queue_close_handle)(obj, comp);

        // Part 2: Terminating a composite queue rejects new submissions on that queue (E_ABORT),
        // invokes its pending delayed submission exactly once with canceled=true, and fires its
        // termination callback WITHOUT killing a still-live originating queue sharing the port.
        let mut live_orig: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_create)(
                obj,
                XTaskQueueDispatchMode::ThreadPool as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut live_orig,
            ),
            S_OK
        );
        let mut live_work: XTaskQueuePortHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_get_port)(
                obj,
                live_orig,
                XTaskQueuePort::Work as u32,
                &mut live_work
            ),
            S_OK
        );
        let mut doomed_comp: XTaskQueueHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.xtask_queue_create_composite)(obj, live_work, live_work, &mut doomed_comp),
            S_OK
        );

        assert_eq!(
            win64_xtask_queue_submit_delayed_callback(
                doomed_comp,
                XTaskQueuePort::Work as u32,
                60,
                (&delayed_rec as *const HitRecord) as *mut c_void,
                Some(record_hit),
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.xtask_queue_terminate)(
                obj,
                doomed_comp,
                true,
                (&term_fired as *const AtomicBool) as *mut c_void,
                set_flag as *const c_void,
            ),
            S_OK
        );
        assert!(term_fired.load(Ordering::Acquire));
        assert_eq!(delayed_rec.normal.load(Ordering::Acquire), 0);
        assert_eq!(delayed_rec.canceled.load(Ordering::Acquire), 1);

        // Future submissions on the terminated composite fail with E_ABORT.
        assert_eq!(
            (vtbl.xtask_queue_submit_callback)(
                obj,
                doomed_comp,
                XTaskQueuePort::Work as u32,
                (&tp_hits as *const AtomicU32) as *mut c_void,
                bump_counter as *const c_void,
            ),
            E_ABORT
        );
        assert!(!(vtbl.xtask_queue_dispatch)(
            obj,
            doomed_comp,
            XTaskQueuePort::Work as u32,
            0
        ));

        // Live originating queue sharing the port still accepts and executes callbacks normally.
        assert_eq!(
            (vtbl.xtask_queue_submit_callback)(
                obj,
                live_orig,
                XTaskQueuePort::Work as u32,
                (&orig_rec as *const HitRecord) as *mut c_void,
                record_hit as *const c_void,
            ),
            S_OK
        );
        wait_for(&orig_rec.normal, 1);
        assert_eq!(orig_rec.canceled.load(Ordering::Acquire), 0);

        // Allow delayed timer window to elapse and confirm it never fires a second time.
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(delayed_rec.normal.load(Ordering::Acquire), 0);
        assert_eq!(delayed_rec.canceled.load(Ordering::Acquire), 1);

        (vtbl.xtask_queue_close_handle)(obj, doomed_comp);
        (vtbl.xtask_queue_close_handle)(obj, live_orig);
        assert_eq!(rel(obj), 0);
    }
}
