use std::ffi::{CStr, CString, c_void};
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};

use nyxia_hle::ExportRegistry;
use nyxia_hle::dstorage::IID_IUNKNOWN;
use nyxia_hle::gdk::{
    E_GS_BLOB_NOT_FOUND, E_GS_INVALID_CONTAINER_NAME, E_GS_PROVIDED_BUFFER_TOO_SMALL,
    E_GS_QUOTA_EXCEEDED, E_GS_UPDATE_TOO_BIG, E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG,
    E_NOINTERFACE, E_POINTER, IID_XGAMESAVE_PROVIDER, IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER,
    IXGameSaveProviderVtbl, IXPersistentLocalStorageProviderVtbl, PERSISTENT_LOCAL_STORAGE_PATH,
    PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES, PROVIDER_XGAMESAVE, PROVIDER_XPERSISTENT_LOCAL_STORAGE,
    S_OK, XAsyncBlock, XGAMESAVE_DEFAULT_QUOTA_BYTES, XGAMESAVE_MAX_CONTAINER_NAME_LEN,
    XGAMESAVE_MAX_UPDATE_SIZE_BYTES, XGameSaveBlob, XGameSaveBlobInfo, XGameSaveContainerHandle,
    XGameSaveContainerInfo, XGameSaveProviderHandle, XGameSaveUpdateHandle,
    XPersistentLocalStorageSpaceInfo, XUserHandle, register_gdk_exports, win64_query_api_impl,
    win64_xasync_get_result_size, win64_xasync_get_status, win64_xgame_save_close_container,
    win64_xgame_save_close_provider, win64_xgame_save_close_update,
    win64_xgame_save_create_container, win64_xgame_save_create_update,
    win64_xgame_save_delete_container, win64_xgame_save_delete_container_async,
    win64_xgame_save_delete_container_result, win64_xgame_save_enumerate_blob_info,
    win64_xgame_save_enumerate_blob_info_by_name, win64_xgame_save_enumerate_container_info,
    win64_xgame_save_enumerate_container_info_by_name, win64_xgame_save_get_container_info,
    win64_xgame_save_get_remaining_quota, win64_xgame_save_get_remaining_quota_async,
    win64_xgame_save_get_remaining_quota_result, win64_xgame_save_initialize_provider,
    win64_xgame_save_initialize_provider_async, win64_xgame_save_initialize_provider_result,
    win64_xgame_save_read_blob_data, win64_xgame_save_read_blob_data_async,
    win64_xgame_save_read_blob_data_result, win64_xgame_save_submit_blob_delete,
    win64_xgame_save_submit_blob_write, win64_xgame_save_submit_update,
    win64_xgame_save_submit_update_async, win64_xgame_save_submit_update_result,
    win64_xpersistent_local_storage_get_path, win64_xpersistent_local_storage_get_path_size,
    win64_xpersistent_local_storage_get_space_info,
    win64_xpersistent_local_storage_prompt_user_for_space_async,
    win64_xpersistent_local_storage_prompt_user_for_space_result, win64_xuser_add_async,
    win64_xuser_add_result, win64_xuser_close_handle,
};
use nyxia_hle::nyxia_guest_fn;
use nyxia_hle::pe::ImportSymbol;

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

static NEXT_SCID: AtomicU64 = AtomicU64::new(1);

fn unique_scid(label: &str) -> CString {
    let id = NEXT_SCID.fetch_add(1, Ordering::Relaxed);
    CString::new(format!(
        "00000000-0000-0000-0000-{id:08x}{:04x}",
        label.len()
    ))
    .unwrap()
}

fn unknown_guid() -> [u8; 16] {
    [
        0x78, 0x56, 0x34, 0x12, 0xBC, 0x9A, 0xF0, 0xDE, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ]
}

fn new_signed_in_user() -> XUserHandle {
    let mut block = XAsyncBlock::default();
    let mut user: XUserHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(win64_xuser_add_async(0, &mut block), S_OK);
        assert_eq!(win64_xuser_add_result(&mut block, &mut user), S_OK);
    }
    assert!(!user.is_null());
    user
}

fn init_provider(user: XUserHandle, scid: &CStr) -> XGameSaveProviderHandle {
    let mut provider: XGameSaveProviderHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_initialize_provider(
                user,
                scid.as_ptr() as *const u8,
                false,
                &mut provider,
            ),
            S_OK
        );
    }
    assert!(!provider.is_null());
    provider
}

struct ContainerCollect {
    items: Vec<(String, String, u32, u64, i64, bool)>,
    stop_after: Option<usize>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn collect_container_cb(
    info: *const XGameSaveContainerInfo,
    context: *mut c_void,
) -> bool {
    let state = unsafe { &mut *(context as *mut ContainerCollect) };
    let info = unsafe { &*info };
    let name = unsafe { CStr::from_ptr(info.name as *const _) }
        .to_string_lossy()
        .into_owned();
    let display = unsafe { CStr::from_ptr(info.display_name as *const _) }
        .to_string_lossy()
        .into_owned();
    state.items.push((
        name,
        display,
        info.blob_count,
        info.total_size,
        info.last_modified_time,
        info.needs_sync,
    ));
    if let Some(limit) = state.stop_after {
        return state.items.len() < limit;
    }
    true
}
}

struct BlobCollect {
    items: Vec<(String, u32)>,
    stop_after: Option<usize>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn collect_blob_cb(
    info: *const XGameSaveBlobInfo,
    context: *mut c_void,
) -> bool {
    let state = unsafe { &mut *(context as *mut BlobCollect) };
    let info = unsafe { &*info };
    let name = unsafe { CStr::from_ptr(info.name as *const _) }
        .to_string_lossy()
        .into_owned();
    state.items.push((name, info.size));
    if let Some(limit) = state.stop_after {
        return state.items.len() < limit;
    }
    true
}
}

#[test]
fn storage_and_gamesave_abi_layouts_match_gdk() {
    assert_eq!(size_of::<XPersistentLocalStorageSpaceInfo>(), 32);
    assert_eq!(
        offset_of!(XPersistentLocalStorageSpaceInfo, available_free_bytes),
        0
    );
    assert_eq!(
        offset_of!(XPersistentLocalStorageSpaceInfo, total_free_bytes),
        8
    );
    assert_eq!(offset_of!(XPersistentLocalStorageSpaceInfo, used_bytes), 16);
    assert_eq!(
        offset_of!(XPersistentLocalStorageSpaceInfo, total_bytes),
        24
    );

    assert_eq!(
        size_of::<IXPersistentLocalStorageProviderVtbl>(),
        8 * size_of::<usize>()
    );
    assert_eq!(
        offset_of!(IXPersistentLocalStorageProviderVtbl, query_interface),
        0x00
    );
    assert_eq!(
        offset_of!(IXPersistentLocalStorageProviderVtbl, add_ref),
        0x08
    );
    assert_eq!(
        offset_of!(IXPersistentLocalStorageProviderVtbl, release),
        0x10
    );
    assert_eq!(
        offset_of!(IXPersistentLocalStorageProviderVtbl, get_path_size),
        0x18
    );
    assert_eq!(
        offset_of!(IXPersistentLocalStorageProviderVtbl, get_path),
        0x20
    );
    assert_eq!(
        offset_of!(IXPersistentLocalStorageProviderVtbl, get_space_info),
        0x28
    );
    assert_eq!(
        offset_of!(
            IXPersistentLocalStorageProviderVtbl,
            prompt_user_for_space_async
        ),
        0x30
    );
    assert_eq!(
        offset_of!(
            IXPersistentLocalStorageProviderVtbl,
            prompt_user_for_space_result
        ),
        0x38
    );

    // On x64 MSVC #[repr(C)], `XGameSaveContainerInfo` is 48 bytes:
    // name(0..8), display_name(8..16), blob_count(16..20), pad(20..24),
    // total_size(24..32), last_modified_time(32..40), needs_sync(40..41), pad(41..48).
    assert_eq!(size_of::<XGameSaveContainerInfo>(), 48);
    assert_eq!(offset_of!(XGameSaveContainerInfo, name), 0);
    assert_eq!(offset_of!(XGameSaveContainerInfo, display_name), 8);
    assert_eq!(offset_of!(XGameSaveContainerInfo, blob_count), 16);
    assert_eq!(offset_of!(XGameSaveContainerInfo, total_size), 24);
    assert_eq!(offset_of!(XGameSaveContainerInfo, last_modified_time), 32);
    assert_eq!(offset_of!(XGameSaveContainerInfo, needs_sync), 40);

    assert_eq!(size_of::<XGameSaveBlobInfo>(), 16);
    assert_eq!(offset_of!(XGameSaveBlobInfo, name), 0);
    assert_eq!(offset_of!(XGameSaveBlobInfo, size), 8);

    assert_eq!(size_of::<XGameSaveBlob>(), 24);
    assert_eq!(offset_of!(XGameSaveBlob, info), 0);
    assert_eq!(offset_of!(XGameSaveBlob, data), 16);

    assert_eq!(size_of::<IXGameSaveProviderVtbl>(), 30 * size_of::<usize>());
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, release), 0x10);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, initialize_provider),
        0x18
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, initialize_provider_async),
        0x20
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, initialize_provider_result),
        0x28
    );
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, close_provider), 0x30);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, get_remaining_quota),
        0x38
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, get_remaining_quota_async),
        0x40
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, get_remaining_quota_result),
        0x48
    );
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, delete_container), 0x50);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, delete_container_async),
        0x58
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, delete_container_result),
        0x60
    );
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, get_container_info), 0x68);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, enumerate_container_info),
        0x70
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, enumerate_container_info_by_name),
        0x78
    );
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, create_container), 0x80);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, close_container), 0x88);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, enumerate_blob_info),
        0x90
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, enumerate_blob_info_by_name),
        0x98
    );
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, read_blob_data), 0xA0);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, read_blob_data_async),
        0xA8
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, read_blob_data_result),
        0xB0
    );
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, create_update), 0xB8);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, close_update), 0xC0);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, submit_blob_write), 0xC8);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, submit_blob_delete), 0xD0);
    assert_eq!(offset_of!(IXGameSaveProviderVtbl, submit_update), 0xD8);
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, submit_update_async),
        0xE0
    );
    assert_eq!(
        offset_of!(IXGameSaveProviderVtbl, submit_update_result),
        0xE8
    );
}

#[test]
fn storage_and_gamesave_exports_are_registered() {
    let mut reg = ExportRegistry::new();
    register_gdk_exports(&mut reg);

    let names = [
        "XPersistentLocalStorageGetPathSize",
        "XPersistentLocalStorageGetPath",
        "XPersistentLocalStorageGetSpaceInfo",
        "XPersistentLocalStoragePromptUserForSpaceAsync",
        "XPersistentLocalStoragePromptUserForSpaceResult",
        "XGameSaveInitializeProvider",
        "XGameSaveInitializeProviderAsync",
        "XGameSaveInitializeProviderResult",
        "XGameSaveCloseProvider",
        "XGameSaveGetRemainingQuota",
        "XGameSaveGetRemainingQuotaAsync",
        "XGameSaveGetRemainingQuotaResult",
        "XGameSaveDeleteContainer",
        "XGameSaveDeleteContainerAsync",
        "XGameSaveDeleteContainerResult",
        "XGameSaveGetContainerInfo",
        "XGameSaveEnumerateContainerInfo",
        "XGameSaveEnumerateContainerInfoByName",
        "XGameSaveCreateContainer",
        "XGameSaveCloseContainer",
        "XGameSaveEnumerateBlobInfo",
        "XGameSaveEnumerateBlobInfoByName",
        "XGameSaveReadBlobData",
        "XGameSaveReadBlobDataAsync",
        "XGameSaveReadBlobDataResult",
        "XGameSaveCreateUpdate",
        "XGameSaveCloseUpdate",
        "XGameSaveSubmitBlobWrite",
        "XGameSaveSubmitBlobDelete",
        "XGameSaveSubmitUpdate",
        "XGameSaveSubmitUpdateAsync",
        "XGameSaveSubmitUpdateResult",
    ];
    for name in names {
        let sym = ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        };
        assert!(
            reg.resolve("xgameruntime", &sym).is_some(),
            "missing xgameruntime export {name}"
        );
        assert!(
            reg.resolve("xgameplatform", &sym).is_some(),
            "missing xgameplatform alias export {name}"
        );
    }
}

#[test]
fn persistent_local_storage_provider_and_exports() {
    for iid in [
        IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER,
        PROVIDER_XPERSISTENT_LOCAL_STORAGE,
        IID_IUNKNOWN,
    ] {
        let mut obj: *mut c_void = std::ptr::null_mut();
        let hr =
            unsafe { win64_query_api_impl(&PROVIDER_XPERSISTENT_LOCAL_STORAGE, &iid, &mut obj) };
        assert_eq!(hr, S_OK);
        assert!(!obj.is_null());

        let vtbl =
            unsafe { &*(*(obj as *const ComObject<IXPersistentLocalStorageProviderVtbl>)).lp_vtbl };
        let add_ref = vtbl.add_ref;
        let release = vtbl.release;
        let qi = vtbl.query_interface;

        let mut bogus_out = 0x1234usize as *mut c_void;
        let bogus = unknown_guid();
        assert_eq!(
            unsafe { qi(obj, bogus.as_ptr(), &mut bogus_out) },
            E_NOINTERFACE
        );
        assert!(bogus_out.is_null());

        let mut size = 0usize;
        assert_eq!(
            unsafe { (vtbl.get_path_size)(std::ptr::null_mut(), &mut size) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { (vtbl.get_path_size)(obj, std::ptr::null_mut()) },
            E_POINTER
        );
        assert_eq!(unsafe { (vtbl.get_path_size)(obj, &mut size) }, S_OK);
        assert_eq!(size, 4);

        let mut small = [0xAAu8; 3];
        let mut used = 0usize;
        assert_eq!(
            unsafe { (vtbl.get_path)(obj, small.len(), small.as_mut_ptr(), &mut used) },
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, 4);
        assert_eq!(small, [0xAA; 3]);

        used = 0;
        assert_eq!(
            unsafe { (vtbl.get_path)(obj, 16, std::ptr::null_mut(), &mut used) },
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, 4);

        let mut buf = [0u8; 16];
        used = 0;
        assert_eq!(
            unsafe { (vtbl.get_path)(obj, buf.len(), buf.as_mut_ptr(), &mut used) },
            S_OK
        );
        assert_eq!(used, 4);
        assert_eq!(&buf[..4], PERSISTENT_LOCAL_STORAGE_PATH);

        let mut info = XPersistentLocalStorageSpaceInfo::default();
        assert_eq!(
            unsafe { (vtbl.get_space_info)(obj, std::ptr::null_mut()) },
            E_POINTER
        );
        assert_eq!(unsafe { (vtbl.get_space_info)(obj, &mut info) }, S_OK);
        assert_eq!(info.total_bytes, PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES);
        assert_eq!(
            info.available_free_bytes,
            PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES
        );
        assert_eq!(info.total_free_bytes, PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES);
        assert_eq!(info.used_bytes, 0);

        let mut block = XAsyncBlock::default();
        assert_eq!(
            unsafe { (vtbl.prompt_user_for_space_async)(obj, 4096, std::ptr::null_mut()) },
            E_POINTER
        );
        assert_eq!(
            unsafe { (vtbl.prompt_user_for_space_async)(obj, 4096, &mut block) },
            S_OK
        );
        let mut result_size = 99usize;
        assert_eq!(
            unsafe { win64_xasync_get_result_size(&mut block, &mut result_size) },
            S_OK
        );
        assert_eq!(result_size, 0);
        assert_eq!(
            unsafe { (vtbl.prompt_user_for_space_result)(obj, &mut block) },
            S_OK
        );

        assert_eq!(unsafe { add_ref(obj) }, 2);
        assert_eq!(unsafe { release(obj) }, 1);
        assert_eq!(unsafe { release(obj) }, 0);
    }

    // Direct C exports sanity check.
    let mut size = 0usize;
    let mut buf = [0u8; 8];
    let mut used = 0usize;
    let mut info = XPersistentLocalStorageSpaceInfo::default();
    let mut block = XAsyncBlock::default();
    unsafe {
        assert_eq!(
            win64_xpersistent_local_storage_get_path_size(&mut size),
            S_OK
        );
        assert_eq!(size, 4);
        assert_eq!(
            win64_xpersistent_local_storage_get_path(buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(&buf[..4], b"p:\\\0");
        assert_eq!(
            win64_xpersistent_local_storage_get_space_info(&mut info),
            S_OK
        );
        assert_eq!(info.total_bytes, PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES);
        assert_eq!(
            win64_xpersistent_local_storage_prompt_user_for_space_async(1024, &mut block),
            S_OK
        );
        assert_eq!(
            win64_xpersistent_local_storage_prompt_user_for_space_result(&mut block),
            S_OK
        );
    }
}

#[test]
fn gamesave_com_provider_qi_and_lifetime() {
    for iid in [IID_XGAMESAVE_PROVIDER, PROVIDER_XGAMESAVE, IID_IUNKNOWN] {
        let mut obj: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { win64_query_api_impl(&PROVIDER_XGAMESAVE, &iid, &mut obj) };
        assert_eq!(hr, S_OK);
        assert!(!obj.is_null());

        let vtbl = unsafe { &*(*(obj as *const ComObject<IXGameSaveProviderVtbl>)).lp_vtbl };
        let qi = vtbl.query_interface;
        let add_ref = vtbl.add_ref;
        let release = vtbl.release;

        let bogus = unknown_guid();
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(unsafe { qi(obj, bogus.as_ptr(), &mut out) }, E_NOINTERFACE);
        assert!(out.is_null());

        let mut self_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { qi(obj, IID_XGAMESAVE_PROVIDER.as_ptr(), &mut self_out) },
            S_OK
        );
        assert_eq!(self_out, obj);
        assert_eq!(unsafe { add_ref(obj) }, 3);
        assert_eq!(unsafe { release(self_out) }, 2);
        assert_eq!(unsafe { release(obj) }, 1);
        assert_eq!(unsafe { release(obj) }, 0);
    }
}

#[test]
fn gamesave_container_name_validation_and_invalid_handles() {
    let user = new_signed_in_user();
    let scid = unique_scid("validate");
    let provider = init_provider(user, &scid);

    let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
    let invalid_names = [
        "",
        "bad name",
        "dir\\file",
        "dir/",
        "file.",
        "file..sav",
        "bad-dir/file",
        "bad.dir/file",
        "a".repeat(XGAMESAVE_MAX_CONTAINER_NAME_LEN + 1).leak(),
    ];
    for raw in invalid_names {
        let c = CString::new(raw).unwrap();
        let hr = unsafe {
            win64_xgame_save_create_container(provider, c.as_ptr() as *const u8, &mut container)
        };
        assert_eq!(
            hr, E_GS_INVALID_CONTAINER_NAME,
            "expected invalid for {raw:?}"
        );
        assert!(container.is_null());
    }

    let valid_max = CString::new("a".repeat(XGAMESAVE_MAX_CONTAINER_NAME_LEN)).unwrap();
    for c in [
        CString::new("slot-1.sav").unwrap(),
        CString::new("profile/sub_0/save-1.bin").unwrap(),
        valid_max,
    ] {
        let hr = unsafe {
            win64_xgame_save_create_container(provider, c.as_ptr() as *const u8, &mut container)
        };
        assert_eq!(hr, S_OK, "expected valid for {:?}", c);
        assert!(!container.is_null());
        win64_xgame_save_close_container(container);
    }

    // Closed container handle is rejected.
    let mut update: XGameSaveUpdateHandle = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_xgame_save_create_update(container, std::ptr::null(), &mut update) },
        E_HANDLE
    );

    // Closed provider handle is rejected.
    win64_xgame_save_close_provider(provider);
    let mut rem = 0i64;
    assert_eq!(
        unsafe { win64_xgame_save_get_remaining_quota(provider, &mut rem) },
        E_HANDLE
    );
    let valid_name = CString::new("after_close").unwrap();
    assert_eq!(
        unsafe {
            win64_xgame_save_create_container(
                provider,
                valid_name.as_ptr() as *const u8,
                &mut container,
            )
        },
        E_HANDLE
    );

    win64_xuser_close_handle(user);
}

#[test]
fn gamesave_read_blob_data_caps_absurd_count_and_checks_handle_first() {
    let user = new_signed_in_user();
    let scid = unique_scid("read_cap");
    let provider = init_provider(user, &scid);
    let c_name = CString::new("cap_slot").unwrap();
    let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_create_container(
                provider,
                c_name.as_ptr() as *const u8,
                &mut container,
            ),
            S_OK
        );
    }

    // Absurd count fails closed with E_INVALIDARG before allocating (sync and async).
    let mut count = u32::MAX;
    let mut block = XAsyncBlock::default();
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data(
                container,
                std::ptr::null(),
                &mut count,
                0,
                std::ptr::null_mut(),
            ),
            E_INVALIDARG
        );
        assert_eq!(count, 0);
        assert_eq!(
            win64_xgame_save_read_blob_data_async(
                container,
                std::ptr::null(),
                u32::MAX,
                &mut block
            ),
            E_INVALIDARG
        );
    }

    // Closed container fails with E_HANDLE before dereferencing blob_names.
    win64_xgame_save_close_container(container);
    count = 1;
    let invalid_names_ptr = 0x10usize as *const *const u8;
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data(
                container,
                invalid_names_ptr,
                &mut count,
                0,
                std::ptr::null_mut(),
            ),
            E_HANDLE
        );
        assert_eq!(count, 0);
        assert_eq!(
            win64_xgame_save_read_blob_data_async(container, invalid_names_ptr, 1, &mut block),
            E_HANDLE
        );
    }

    win64_xgame_save_close_provider(provider);
    win64_xuser_close_handle(user);
}

#[test]
fn gamesave_full_lifecycle_atomicity_and_async_reads() {
    let user = new_signed_in_user();
    let scid = unique_scid("lifecycle");

    // Async provider init.
    let mut init_block = XAsyncBlock::default();
    let mut provider: XGameSaveProviderHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_initialize_provider_async(
                user,
                scid.as_ptr() as *const u8,
                false,
                &mut init_block,
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_initialize_provider_result(&mut init_block, &mut provider),
            S_OK
        );
    }
    assert!(!provider.is_null());

    // Initial quota (sync and async).
    let mut rem = 0i64;
    let mut rem_async = 0i64;
    let mut quota_block = XAsyncBlock::default();
    unsafe {
        assert_eq!(
            win64_xgame_save_get_remaining_quota(provider, &mut rem),
            S_OK
        );
        assert_eq!(rem, XGAMESAVE_DEFAULT_QUOTA_BYTES as i64);
        assert_eq!(
            win64_xgame_save_get_remaining_quota_async(provider, &mut quota_block),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_get_remaining_quota_result(&mut quota_block, &mut rem_async),
            S_OK
        );
        assert_eq!(rem_async, rem);
    }

    // Create two containers and commit blobs.
    let c1_name = CString::new("saves/slot1").unwrap();
    let c2_name = CString::new("saves/slot2").unwrap();
    let c3_name = CString::new("settings").unwrap();
    let display1 = CString::new("Slot One").unwrap();
    let b_alpha = CString::new("alpha").unwrap();
    let b_beta = CString::new("beta").unwrap();
    let b_empty = CString::new("empty").unwrap();
    let data_alpha = b"hello world";
    let data_beta = b"123456";

    let mut c1: XGameSaveContainerHandle = std::ptr::null_mut();
    let mut c2: XGameSaveContainerHandle = std::ptr::null_mut();
    let mut c3: XGameSaveContainerHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_create_container(provider, c1_name.as_ptr() as *const u8, &mut c1),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_create_container(provider, c2_name.as_ptr() as *const u8, &mut c2),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_create_container(provider, c3_name.as_ptr() as *const u8, &mut c3),
            S_OK
        );
    }

    // Commit c1 with alpha, beta, empty.
    let mut upd: XGameSaveUpdateHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_create_update(c1, display1.as_ptr() as *const u8, &mut upd),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                upd,
                b_alpha.as_ptr() as *const u8,
                data_alpha.as_ptr(),
                data_alpha.len(),
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                upd,
                b_beta.as_ptr() as *const u8,
                data_beta.as_ptr(),
                data_beta.len(),
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                upd,
                b_empty.as_ptr() as *const u8,
                std::ptr::null(),
                0,
            ),
            S_OK
        );
        assert_eq!(win64_xgame_save_submit_update(upd), S_OK);
        // Double-submit rejected.
        assert_eq!(win64_xgame_save_submit_update(upd), E_INVALIDARG);
        win64_xgame_save_close_update(upd);
    }

    // Uncommitted update on c1 must be discarded on CloseUpdate.
    let mut discarded: XGameSaveUpdateHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xgame_save_create_update(c1, std::ptr::null(), &mut discarded),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                discarded,
                b_alpha.as_ptr() as *const u8,
                b"CORRUPT".as_ptr(),
                7,
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_delete(discarded, b_beta.as_ptr() as *const u8),
            S_OK
        );
        win64_xgame_save_close_update(discarded);
    }

    // Commit c2 and c3 via SubmitUpdateAsync.
    for (ch, name_c, bytes) in [(c2, &b_alpha, b"two".as_slice()), (c3, &b_alpha, b"cfg")] {
        let mut u: XGameSaveUpdateHandle = std::ptr::null_mut();
        let mut ub = XAsyncBlock::default();
        unsafe {
            assert_eq!(
                win64_xgame_save_create_update(ch, std::ptr::null(), &mut u),
                S_OK
            );
            assert_eq!(
                win64_xgame_save_submit_blob_write(
                    u,
                    name_c.as_ptr() as *const u8,
                    bytes.as_ptr(),
                    bytes.len(),
                ),
                S_OK
            );
            assert_eq!(win64_xgame_save_submit_update_async(u, &mut ub), S_OK);
            assert_eq!(win64_xgame_save_submit_update_result(&mut ub), S_OK);
            win64_xgame_save_close_update(u);
        }
    }

    // Verify quota decreased by exact committed bytes.
    let expected_used = (data_alpha.len() + data_beta.len() + 3 + 3) as i64;
    unsafe {
        assert_eq!(
            win64_xgame_save_get_remaining_quota(provider, &mut rem),
            S_OK
        );
        assert_eq!(rem, XGAMESAVE_DEFAULT_QUOTA_BYTES as i64 - expected_used);
    }

    // GetContainerInfo on c1.
    let mut collect = ContainerCollect {
        items: Vec::new(),
        stop_after: None,
    };
    unsafe {
        assert_eq!(
            win64_xgame_save_get_container_info(
                provider,
                c1_name.as_ptr() as *const u8,
                (&mut collect as *mut ContainerCollect) as *mut c_void,
                Some(collect_container_cb),
            ),
            S_OK
        );
    }
    assert_eq!(collect.items.len(), 1);
    assert_eq!(collect.items[0].0, "saves/slot1");
    assert_eq!(collect.items[0].1, "Slot One");
    assert_eq!(collect.items[0].2, 3);
    assert_eq!(
        collect.items[0].3,
        (data_alpha.len() + data_beta.len()) as u64
    );
    assert!(!collect.items[0].5);

    // GetContainerInfo on nonexistent valid container returns S_OK and invokes no callback.
    let missing_c = CString::new("does_not_exist").unwrap();
    collect.items.clear();
    unsafe {
        assert_eq!(
            win64_xgame_save_get_container_info(
                provider,
                missing_c.as_ptr() as *const u8,
                (&mut collect as *mut ContainerCollect) as *mut c_void,
                Some(collect_container_cb),
            ),
            S_OK
        );
    }
    assert!(collect.items.is_empty());

    // EnumerateContainerInfo with early stop after 1 item.
    collect.items.clear();
    collect.stop_after = Some(1);
    unsafe {
        assert_eq!(
            win64_xgame_save_enumerate_container_info(
                provider,
                (&mut collect as *mut ContainerCollect) as *mut c_void,
                Some(collect_container_cb),
            ),
            S_OK
        );
    }
    assert_eq!(collect.items.len(), 1);

    // EnumerateContainerInfoByName prefix filter.
    let prefix = CString::new("saves/").unwrap();
    collect.items.clear();
    collect.stop_after = None;
    unsafe {
        assert_eq!(
            win64_xgame_save_enumerate_container_info_by_name(
                provider,
                prefix.as_ptr() as *const u8,
                (&mut collect as *mut ContainerCollect) as *mut c_void,
                Some(collect_container_cb),
            ),
            S_OK
        );
    }
    assert_eq!(collect.items.len(), 2);
    assert_eq!(collect.items[0].0, "saves/slot1");
    assert_eq!(collect.items[1].0, "saves/slot2");

    // EnumerateBlobInfo + early stop + prefix filter.
    let mut bcollect = BlobCollect {
        items: Vec::new(),
        stop_after: Some(1),
    };
    unsafe {
        assert_eq!(
            win64_xgame_save_enumerate_blob_info(
                c1,
                (&mut bcollect as *mut BlobCollect) as *mut c_void,
                Some(collect_blob_cb),
            ),
            S_OK
        );
    }
    assert_eq!(bcollect.items.len(), 1);

    bcollect.items.clear();
    bcollect.stop_after = None;
    let b_prefix = CString::new("a").unwrap();
    unsafe {
        assert_eq!(
            win64_xgame_save_enumerate_blob_info_by_name(
                c1,
                b_prefix.as_ptr() as *const u8,
                (&mut bcollect as *mut BlobCollect) as *mut c_void,
                Some(collect_blob_cb),
            ),
            S_OK
        );
    }
    assert_eq!(
        bcollect.items,
        vec![("alpha".to_string(), data_alpha.len() as u32)]
    );

    // ReadBlobDataAsync + XAsyncGetResultSize + too-small check + exact read.
    let requested = [
        b_alpha.as_ptr() as *const u8,
        b_beta.as_ptr() as *const u8,
        b_empty.as_ptr() as *const u8,
    ];
    let mut rblock = XAsyncBlock::default();
    let mut result_size = 0usize;
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data_async(c1, requested.as_ptr(), 3, &mut rblock),
            S_OK
        );
        assert_eq!(win64_xasync_get_status(&mut rblock, false), S_OK);
        assert_eq!(
            win64_xasync_get_result_size(&mut rblock, &mut result_size),
            S_OK
        );
    }
    let expected_packed =
        3 * size_of::<XGameSaveBlob>() + (6 + data_alpha.len()) + (5 + data_beta.len()) + 6;
    assert_eq!(result_size, expected_packed);

    let mut short_buf = vec![0u8; result_size - 1];
    let mut count = 99u32;
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data_result(
                &mut rblock,
                short_buf.len(),
                short_buf.as_mut_ptr() as *mut XGameSaveBlob,
                &mut count,
            ),
            E_GS_PROVIDED_BUFFER_TOO_SMALL
        );
        assert_eq!(count, 0);
    }

    let mut full_buf = vec![0u8; result_size];
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data_result(
                &mut rblock,
                full_buf.len(),
                full_buf.as_mut_ptr() as *mut XGameSaveBlob,
                &mut count,
            ),
            S_OK
        );
        assert_eq!(count, 3);
        let arr = full_buf.as_ptr() as *const XGameSaveBlob;
        let b0 = &*arr.add(0);
        let b1 = &*arr.add(1);
        let b2 = &*arr.add(2);
        assert_eq!(
            CStr::from_ptr(b0.info.name as *const _).to_str().unwrap(),
            "alpha"
        );
        assert_eq!(b0.info.size as usize, data_alpha.len());
        assert_eq!(
            std::slice::from_raw_parts(b0.data, b0.info.size as usize),
            data_alpha
        );
        assert_eq!(
            CStr::from_ptr(b1.info.name as *const _).to_str().unwrap(),
            "beta"
        );
        assert_eq!(b1.info.size as usize, data_beta.len());
        assert_eq!(
            std::slice::from_raw_parts(b1.data, b1.info.size as usize),
            data_beta
        );
        assert_eq!(
            CStr::from_ptr(b2.info.name as *const _).to_str().unwrap(),
            "empty"
        );
        assert_eq!(b2.info.size, 0);
    }

    // Sync ReadBlobData with too-small buffer and exact buffer.
    count = 3;
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data(
                c1,
                requested.as_ptr(),
                &mut count,
                result_size - 1,
                full_buf.as_mut_ptr() as *mut XGameSaveBlob,
            ),
            E_GS_PROVIDED_BUFFER_TOO_SMALL
        );
        assert_eq!(count, 0);

        count = 3;
        assert_eq!(
            win64_xgame_save_read_blob_data(
                c1,
                requested.as_ptr(),
                &mut count,
                full_buf.len(),
                full_buf.as_mut_ptr() as *mut XGameSaveBlob,
            ),
            S_OK
        );
        assert_eq!(count, 3);
    }

    // Missing blob returns E_GS_BLOB_NOT_FOUND (sync and async).
    let missing_blob = CString::new("missing").unwrap();
    let missing_list = [missing_blob.as_ptr() as *const u8];
    count = 1;
    let mut miss_block = XAsyncBlock::default();
    unsafe {
        assert_eq!(
            win64_xgame_save_read_blob_data(
                c1,
                missing_list.as_ptr(),
                &mut count,
                full_buf.len(),
                full_buf.as_mut_ptr() as *mut XGameSaveBlob,
            ),
            E_GS_BLOB_NOT_FOUND
        );
        assert_eq!(count, 0);
        assert_eq!(
            win64_xgame_save_read_blob_data_async(c1, missing_list.as_ptr(), 1, &mut miss_block),
            S_OK
        );
        assert_eq!(
            win64_xasync_get_status(&mut miss_block, false),
            E_GS_BLOB_NOT_FOUND
        );
        assert_eq!(
            win64_xgame_save_read_blob_data_result(
                &mut miss_block,
                full_buf.len(),
                full_buf.as_mut_ptr() as *mut XGameSaveBlob,
                &mut count,
            ),
            E_GS_BLOB_NOT_FOUND
        );
    }

    // DeleteContainer (sync & async) restores quota.
    let mut del_block = XAsyncBlock::default();
    unsafe {
        assert_eq!(
            win64_xgame_save_delete_container(provider, c1_name.as_ptr() as *const u8),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_delete_container_async(
                provider,
                c2_name.as_ptr() as *const u8,
                &mut del_block,
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_delete_container_result(&mut del_block),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_get_remaining_quota(provider, &mut rem),
            S_OK
        );
        assert_eq!(rem, XGAMESAVE_DEFAULT_QUOTA_BYTES as i64 - 3);
    }

    win64_xgame_save_close_container(c1);
    win64_xgame_save_close_container(c2);
    win64_xgame_save_close_container(c3);
    win64_xgame_save_close_provider(provider);
    win64_xuser_close_handle(user);
}

#[test]
fn gamesave_update_too_big_and_quota_exceeded() {
    let user = new_signed_in_user();
    let scid = unique_scid("limits");
    let provider = init_provider(user, &scid);

    // 1. E_GS_UPDATE_TOO_BIG: single blob > 16 MiB and cumulative > 16 MiB.
    let c_name = CString::new("big").unwrap();
    let mut c: XGameSaveContainerHandle = std::ptr::null_mut();
    let mut u: XGameSaveUpdateHandle = std::ptr::null_mut();
    let b1 = CString::new("b1").unwrap();
    let b2 = CString::new("b2").unwrap();
    unsafe {
        assert_eq!(
            win64_xgame_save_create_container(provider, c_name.as_ptr() as *const u8, &mut c),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_create_update(c, std::ptr::null(), &mut u),
            S_OK
        );
        let too_big = vec![0x11u8; XGAMESAVE_MAX_UPDATE_SIZE_BYTES + 1];
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                u,
                b1.as_ptr() as *const u8,
                too_big.as_ptr(),
                too_big.len(),
            ),
            E_GS_UPDATE_TOO_BIG
        );

        let nine_mib = vec![0x22u8; 9 * 1024 * 1024];
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                u,
                b1.as_ptr() as *const u8,
                nine_mib.as_ptr(),
                nine_mib.len(),
            ),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                u,
                b2.as_ptr() as *const u8,
                nine_mib.as_ptr(),
                nine_mib.len(),
            ),
            E_GS_UPDATE_TOO_BIG
        );
        // Overwriting the same blob stays within 16 MiB.
        assert_eq!(
            win64_xgame_save_submit_blob_write(
                u,
                b1.as_ptr() as *const u8,
                nine_mib.as_ptr(),
                nine_mib.len(),
            ),
            S_OK
        );
        win64_xgame_save_close_update(u);
    }

    // 2. E_GS_QUOTA_EXCEEDED: fill 16 * 16 MiB = 256 MiB, then fail on +1 byte.
    let chunk = vec![0x33u8; XGAMESAVE_MAX_UPDATE_SIZE_BYTES];
    let blob_name = CString::new("chunk").unwrap();
    for i in 0..16 {
        let name = CString::new(format!("q{i:02}")).unwrap();
        let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
        let mut uh: XGameSaveUpdateHandle = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                win64_xgame_save_create_container(provider, name.as_ptr() as *const u8, &mut ch),
                S_OK
            );
            assert_eq!(
                win64_xgame_save_create_update(ch, std::ptr::null(), &mut uh),
                S_OK
            );
            assert_eq!(
                win64_xgame_save_submit_blob_write(
                    uh,
                    blob_name.as_ptr() as *const u8,
                    chunk.as_ptr(),
                    chunk.len(),
                ),
                S_OK
            );
            assert_eq!(win64_xgame_save_submit_update(uh), S_OK);
            win64_xgame_save_close_update(uh);
            win64_xgame_save_close_container(ch);
        }
    }

    let mut rem = -1i64;
    unsafe {
        assert_eq!(
            win64_xgame_save_get_remaining_quota(provider, &mut rem),
            S_OK
        );
        assert_eq!(rem, 0);

        let mut uh: XGameSaveUpdateHandle = std::ptr::null_mut();
        assert_eq!(
            win64_xgame_save_create_update(c, std::ptr::null(), &mut uh),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_submit_blob_write(uh, b1.as_ptr() as *const u8, b"x".as_ptr(), 1),
            S_OK
        );
        assert_eq!(win64_xgame_save_submit_update(uh), E_GS_QUOTA_EXCEEDED);
        win64_xgame_save_close_update(uh);

        assert_eq!(
            win64_xgame_save_get_remaining_quota(provider, &mut rem),
            S_OK
        );
        assert_eq!(rem, 0);

        // Deleting one container restores 16 MiB of quota.
        let q00 = CString::new("q00").unwrap();
        assert_eq!(
            win64_xgame_save_delete_container(provider, q00.as_ptr() as *const u8),
            S_OK
        );
        assert_eq!(
            win64_xgame_save_get_remaining_quota(provider, &mut rem),
            S_OK
        );
        assert_eq!(rem, XGAMESAVE_MAX_UPDATE_SIZE_BYTES as i64);
    }

    // Free remaining containers immediately so test RAM stays tiny.
    for i in 1..16 {
        let name = CString::new(format!("q{i:02}")).unwrap();
        unsafe {
            assert_eq!(
                win64_xgame_save_delete_container(provider, name.as_ptr() as *const u8),
                S_OK
            );
        }
    }
    win64_xgame_save_close_container(c);
    win64_xgame_save_close_provider(provider);
    win64_xuser_close_handle(user);
}
