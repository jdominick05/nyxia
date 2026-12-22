use std::ffi::{CStr, c_void};

use nyxia_hle::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use nyxia_hle::gdk::{
    E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE, IID_XPACKAGE_PROVIDER,
    IXPackageProviderVtbl, PROVIDER_XPACKAGE, S_OK, SYNTHETIC_PACKAGE_IDENTIFIER, XAsyncBlock,
    XPACKAGE_IDENTIFIER_MAX_LENGTH, XPackageChunkAvailability, XPackageDetails,
    XPackageEnumerationScope, XPackageInstallationMonitorHandle, XPackageInstallationProgress,
    XPackageKind, XPackageMountHandle, XVersion, win64_query_api_impl,
};
use nyxia_hle::nyxia_guest_fn;

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

#[repr(C)]
struct XPackageDetailsExView {
    base: XPackageDetails,
    installing: bool,
    index: u32,
    count: u32,
    age_restricted: bool,
    title_id: *const u8,
}

fn unknown_guid() -> [u8; 16] {
    [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
        0x00,
    ]
}

struct EnumCollect {
    entries: Vec<(
        String,
        XVersion,
        u32,
        String,
        String,
        String,
        bool,
        u32,
        u32,
        bool,
    )>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn enum_collect_cb(
    context: *mut c_void,
    details: *const XPackageDetails,
) -> bool {
    let state = unsafe { &mut *(context as *mut EnumCollect) };
    let ex = unsafe { &*(details as *const XPackageDetailsExView) };
    let id = unsafe { CStr::from_ptr(ex.base.package_identifier as *const _) }
        .to_string_lossy()
        .into_owned();
    let display = unsafe { CStr::from_ptr(ex.base.display_name as *const _) }
        .to_string_lossy()
        .into_owned();
    let publisher = unsafe { CStr::from_ptr(ex.base.publisher as *const _) }
        .to_string_lossy()
        .into_owned();
    let title_id = unsafe { CStr::from_ptr(ex.title_id as *const _) }
        .to_string_lossy()
        .into_owned();
    state.entries.push((
        id,
        ex.base.version,
        ex.base.kind,
        display,
        publisher,
        title_id,
        ex.installing,
        ex.index,
        ex.count,
        ex.age_restricted,
    ));
    true
}
}

#[test]
fn xpackage_com_provider_qi_refcount_and_reserved_slots() {
    for iid in [IID_XPACKAGE_PROVIDER, PROVIDER_XPACKAGE, IID_IUNKNOWN] {
        let mut obj: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { win64_query_api_impl(&PROVIDER_XPACKAGE, &iid, &mut obj) };
        assert_eq!(hr, S_OK);
        assert!(!obj.is_null());

        let vtbl = unsafe { &*(*(obj as *const ComObject<IXPackageProviderVtbl>)).lp_vtbl };
        let qi = vtbl.query_interface;
        let add_ref = vtbl.add_ref;
        let release = vtbl.release;

        let bogus = unknown_guid();
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(unsafe { qi(obj, bogus.as_ptr(), &mut out) }, E_NOINTERFACE);
        assert!(out.is_null());

        let mut self_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { qi(obj, IID_XPACKAGE_PROVIDER.as_ptr(), &mut self_out) },
            S_OK
        );
        assert_eq!(self_out, obj);
        assert_eq!(unsafe { add_ref(obj) }, 3);

        // Reserved slots return E_NOTIMPL cleanly without dereferencing arguments.
        for slot in [
            vtbl.reserved_11,
            vtbl.reserved_13,
            vtbl.reserved_15,
            vtbl.reserved_20,
            vtbl.reserved_21,
            vtbl.reserved_22,
            vtbl.reserved_23,
            vtbl.reserved_27,
            vtbl.reserved_28,
            vtbl.reserved_29,
            vtbl.reserved_30,
            vtbl.reserved_31,
            vtbl.reserved_32,
            vtbl.reserved_33,
            vtbl.reserved_35,
            vtbl.reserved_36,
        ] {
            assert_eq!(unsafe { slot(obj) }, E_NOTIMPL);
        }

        assert_eq!(unsafe { release(self_out) }, 2);
        assert_eq!(unsafe { release(obj) }, 1);
        assert_eq!(unsafe { release(obj) }, 0);
    }
}

#[test]
fn xpackage_identity_monitors_chunks_mounts_and_enumeration() {
    let mut obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XPACKAGE, &IID_XPACKAGE_PROVIDER, &mut obj) },
        S_OK
    );
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXPackageProviderVtbl>)).lp_vtbl };

    // Slot 3 & 4: package ID & packaged flag.
    assert!(unsafe { (vtbl.is_packaged_process)(obj) });
    assert_eq!(
        unsafe {
            (vtbl.get_current_process_package_identifier)(
                obj,
                XPACKAGE_IDENTIFIER_MAX_LENGTH,
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );
    let mut short_id = [0xAAu8; 32];
    assert_eq!(
        unsafe {
            (vtbl.get_current_process_package_identifier)(
                obj,
                short_id.len(),
                short_id.as_mut_ptr(),
            )
        },
        E_INSUFFICIENT_BUFFER
    );
    assert_eq!(short_id, [0xAA; 32]);
    let mut id_buf = [0u8; XPACKAGE_IDENTIFIER_MAX_LENGTH];
    assert_eq!(
        unsafe {
            (vtbl.get_current_process_package_identifier)(obj, id_buf.len(), id_buf.as_mut_ptr())
        },
        S_OK
    );
    assert_eq!(&id_buf, SYNTHETIC_PACKAGE_IDENTIFIER);

    // Slots 5..=10: monitor lifecycle + progress + notifications.
    let mut monitor: XPackageInstallationMonitorHandle = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (vtbl.create_installation_monitor)(
                obj,
                std::ptr::null(),
                1,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                &mut monitor,
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (vtbl.create_installation_monitor)(
                obj,
                SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                0,
                std::ptr::null(),
                100,
                std::ptr::null_mut(),
                &mut monitor,
            )
        },
        S_OK
    );
    assert!(!monitor.is_null());
    assert!(unsafe { (vtbl.update_installation_monitor)(obj, monitor) });

    let mut progress = XPackageInstallationProgress::default();
    unsafe { (vtbl.get_installation_progress)(obj, monitor, &mut progress) };
    assert_eq!(
        progress,
        XPackageInstallationProgress {
            total_bytes: 1,
            installed_bytes: 1,
            launch_bytes: 1,
            launchable: true,
            completed: true,
        }
    );

    let dummy_cb = enum_collect_cb as *const () as *const c_void;
    let mut token = 0u64;
    assert_eq!(
        unsafe {
            (vtbl.register_installation_progress_changed)(
                obj,
                monitor,
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (vtbl.register_installation_progress_changed)(
                obj,
                monitor,
                std::ptr::null_mut(),
                dummy_cb,
                &mut token,
            )
        },
        S_OK
    );
    assert_ne!(token, 0);

    // Slot 34 safely recognizes a live monitor handle without removing it.
    assert!(unsafe { (vtbl.unregister_package_installed)(obj, monitor as usize as u64, false) });
    assert!(unsafe { (vtbl.update_installation_monitor)(obj, monitor) });
    assert!(!unsafe { (vtbl.unregister_package_installed)(obj, 0, false) });

    assert!(unsafe { (vtbl.unregister_installation_progress_changed)(obj, monitor, token, false) });
    assert!(!unsafe {
        (vtbl.unregister_installation_progress_changed)(obj, monitor, token, false)
    });
    unsafe { (vtbl.close_installation_monitor_handle)(obj, std::ptr::null_mut()) };
    unsafe { (vtbl.close_installation_monitor_handle)(obj, monitor) };
    assert!(!unsafe { (vtbl.update_installation_monitor)(obj, monitor) });

    // Slots 12, 14, 16..=19: chunks.
    let mut availability = 99u32;
    assert_eq!(
        unsafe {
            (vtbl.find_chunk_availability)(
                obj,
                SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                0,
                std::ptr::null(),
                &mut availability,
            )
        },
        S_OK
    );
    assert_eq!(availability, XPackageChunkAvailability::Ready as u32);
    assert_eq!(
        unsafe {
            (vtbl.change_chunk_install_order)(
                obj,
                SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                0,
                std::ptr::null(),
            )
        },
        S_OK
    );

    let mut dl_size = 99u64;
    let mut confirm = true;
    assert_eq!(
        unsafe {
            (vtbl.estimate_download_size)(
                obj,
                SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                0,
                std::ptr::null(),
                &mut dl_size,
                &mut confirm,
            )
        },
        S_OK
    );
    assert_eq!(dl_size, 0);
    assert!(!confirm);
    assert_eq!(
        unsafe {
            (vtbl.uninstall_chunks)(
                obj,
                SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                0,
                std::ptr::null(),
            )
        },
        S_OK
    );

    let mut install_block = XAsyncBlock::default();
    let mut installed_monitor: XPackageInstallationMonitorHandle = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (vtbl.install_chunks_async)(
                obj,
                SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(),
                0,
                std::ptr::null(),
                50,
                true,
                &mut install_block,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe { (vtbl.install_chunks_result)(obj, &mut install_block, &mut installed_monitor) },
        S_OK
    );
    assert!(!installed_monitor.is_null());
    assert!(unsafe { (vtbl.update_installation_monitor)(obj, installed_monitor) });
    unsafe { (vtbl.close_installation_monitor_handle)(obj, installed_monitor) };

    // Slots 37, 38, 24, 25, 26: mount lifecycle.
    let mut mount_block = XAsyncBlock::default();
    let mut mount: XPackageMountHandle = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (vtbl.mount_with_ui_async)(obj, SYNTHETIC_PACKAGE_IDENTIFIER.as_ptr(), &mut mount_block)
        },
        S_OK
    );
    assert_eq!(
        unsafe { (vtbl.mount_with_ui_result)(obj, &mut mount_block, &mut mount) },
        S_OK
    );
    assert!(!mount.is_null());

    let mut path_size = 0usize;
    assert_eq!(
        unsafe { (vtbl.get_mount_path_size)(obj, mount, &mut path_size) },
        S_OK
    );
    assert_eq!(path_size, 4);

    let mut short_path = [0xBBu8; 3];
    assert_eq!(
        unsafe { (vtbl.get_mount_path)(obj, mount, short_path.len(), short_path.as_mut_ptr()) },
        E_INSUFFICIENT_BUFFER
    );
    let mut path_buf = [0u8; 8];
    assert_eq!(
        unsafe { (vtbl.get_mount_path)(obj, mount, path_buf.len(), path_buf.as_mut_ptr()) },
        S_OK
    );
    assert_eq!(&path_buf[..4], b"G:\\\0");

    unsafe { (vtbl.close_mount_handle)(obj, mount) };
    assert_eq!(
        unsafe { (vtbl.get_mount_path_size)(obj, mount, &mut path_size) },
        E_HANDLE
    );
    assert_eq!(
        unsafe { (vtbl.get_mount_path)(obj, mount, path_buf.len(), path_buf.as_mut_ptr()) },
        E_HANDLE
    );

    // Slot 39: enumerate packages.
    let mut collected = EnumCollect {
        entries: Vec::new(),
    };
    assert_eq!(
        unsafe {
            (vtbl.enumerate_packages)(
                obj,
                XPackageKind::Game as u32,
                XPackageEnumerationScope::ThisAndRelated as u32,
                (&mut collected as *mut EnumCollect).cast(),
                Some(enum_collect_cb),
            )
        },
        S_OK
    );
    assert_eq!(collected.entries.len(), 1);
    assert_eq!(collected.entries[0].0, "NYXIA000-0000-0000-0000-00000001");
    assert_eq!(collected.entries[0].2, XPackageKind::Game as u32);
    assert_eq!(collected.entries[0].5, "4E595831");
    assert!(!collected.entries[0].6);
    assert_eq!(collected.entries[0].7, 0);
    assert_eq!(collected.entries[0].8, 1);
    assert!(!collected.entries[0].9);

    // Content enumeration returns empty list with S_OK.
    collected.entries.clear();
    assert_eq!(
        unsafe {
            (vtbl.enumerate_packages)(
                obj,
                XPackageKind::Content as u32,
                XPackageEnumerationScope::ThisAndRelated as u32,
                (&mut collected as *mut EnumCollect).cast(),
                Some(enum_collect_cb),
            )
        },
        S_OK
    );
    assert!(collected.entries.is_empty());

    // Null callback rejected.
    assert_eq!(
        unsafe {
            (vtbl.enumerate_packages)(
                obj,
                XPackageKind::Game as u32,
                XPackageEnumerationScope::ThisOnly as u32,
                std::ptr::null_mut(),
                None,
            )
        },
        E_INVALIDARG
    );

    assert_eq!(unsafe { (vtbl.release)(obj) }, 0);
}
