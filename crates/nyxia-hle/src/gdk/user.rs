use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, init_async_block, lookup_async_block,
};
use super::common::{
    E_ABORT, E_FAIL, E_HANDLE, E_INVALIDARG, E_PENDING, E_POINTER, S_OK,
    XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX, XUSER_STATE_SIGNED_IN, XUserHandle, local_user_profile,
    write_utf8_z_field,
};

#[derive(Clone, Copy)]
pub(super) struct UserRecord {
    pub(super) xuid: u64,
    pub(super) local_id: u64,
    refcount: usize,
}

struct UserTable {
    next_id: usize,
    entries: HashMap<usize, UserRecord>,
}

impl UserTable {
    fn new() -> Self {
        Self {
            next_id: 0x5553_0001,
            entries: HashMap::new(),
        }
    }
}

static USERS: LazyLock<Mutex<UserTable>> = LazyLock::new(|| Mutex::new(UserTable::new()));

pub(super) fn alloc_user(xuid: u64, local_id: u64) -> XUserHandle {
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.next_id;
    guard.next_id = guard.next_id.wrapping_add(1).max(0x5553_0001);
    guard.entries.insert(
        id,
        UserRecord {
            xuid,
            local_id,
            refcount: 1,
        },
    );
    id as XUserHandle
}

pub(super) fn lookup_user_record(handle: XUserHandle) -> Option<UserRecord> {
    if handle.is_null() {
        return None;
    }
    let key = handle as usize;
    USERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entries
        .get(&key)
        .copied()
}

pub(super) fn lookup_user_xuid(handle: XUserHandle) -> Option<u64> {
    lookup_user_record(handle).map(|u| u.xuid)
}

nyxia_guest_fn! {
/// `XUserAddAsync(options, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid, writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xuser_add_async(
    _options: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return E_POINTER;
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return E_FAIL;
    }
    let profile = local_user_profile();
    let handle = alloc_user(profile.xuid, profile.local_id) as usize as u64;
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, handle.to_le_bytes().to_vec());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XUserAddAsync() -> S_OK (user={handle:#x})"));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XUserAddResult(async_block, new_user) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `new_user` must be valid pointers.
pub unsafe extern "win64" fn win64_xuser_add_result(
    async_block: *mut XAsyncBlock,
    new_user: *mut XUserHandle,
) -> i32 {
    if async_block.is_null() || new_user.is_null() {
        return E_POINTER;
    }
    // SAFETY: caller guarantees `async_block` is valid.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return E_INVALIDARG;
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => E_ABORT,
        AsyncStatus::Completed {
            result, payload, ..
        } => {
            if *result != S_OK {
                return *result;
            }
            if payload.len() < 8 {
                return E_FAIL;
            }
            let raw = u64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
            // SAFETY: `new_user` is non-null and writable.
            unsafe {
                *new_user = raw as usize as XUserHandle;
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
/// `XUserCloseHandle(user)`.
pub extern "win64" fn win64_xuser_close_handle(user: XUserHandle) {
    if user.is_null() {
        return;
    }
    let key = user as usize;
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = guard.entries.get_mut(&key) {
        entry.refcount = entry.refcount.saturating_sub(1);
        if entry.refcount == 0 {
            guard.entries.remove(&key);
        }
    }
}
}

nyxia_guest_fn! {
/// `XUserDuplicateHandle(user, duplicated_user) -> HRESULT`.
///
/// # Safety
///
/// `duplicated_user` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xuser_duplicate_handle(
    user: XUserHandle,
    duplicated_user: *mut XUserHandle,
) -> i32 {
    if duplicated_user.is_null() {
        return E_POINTER;
    }
    if user.is_null() {
        return E_HANDLE;
    }
    let key = user as usize;
    let mut guard = USERS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = guard.entries.get_mut(&key) else {
        return E_HANDLE;
    };
    entry.refcount = entry.refcount.saturating_add(1);
    // SAFETY: `duplicated_user` is non-null and writable.
    unsafe {
        *duplicated_user = user;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XUserGetId(user, user_id) -> HRESULT`.
///
/// # Safety
///
/// `user_id` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xuser_get_id(user: XUserHandle, user_id: *mut u64) -> i32 {
    if user_id.is_null() {
        return E_POINTER;
    }
    let Some(xuid) = lookup_user_xuid(user) else {
        return E_HANDLE;
    };
    // SAFETY: `user_id` is non-null and writable.
    unsafe {
        *user_id = xuid;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XUserGetGamertag(user, component, gamertag_size, gamertag, gamertag_used) -> HRESULT`.
///
/// # Safety
///
/// `gamertag` (if non-null) must be writable for `gamertag_size` bytes, and
/// `gamertag_used` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xuser_get_gamertag(
    user: XUserHandle,
    component: u32,
    gamertag_size: usize,
    gamertag: *mut u8,
    gamertag_used: *mut usize,
) -> i32 {
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    if component == XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX {
        // SAFETY: caller guarantees `gamertag` and `gamertag_used` validity per contract.
        return unsafe { write_utf8_z_field(b"\0", gamertag_size, gamertag, gamertag_used) };
    }
    let profile = local_user_profile();
    let mut bytes = profile.gamertag.into_bytes();
    bytes.push(0);
    // SAFETY: caller guarantees `gamertag` and `gamertag_used` validity per contract.
    unsafe { write_utf8_z_field(&bytes, gamertag_size, gamertag, gamertag_used) }
}
}

nyxia_guest_fn! {
/// `XUserGetState(user, state) -> HRESULT`.
///
/// # Safety
///
/// `state` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xuser_get_state(user: XUserHandle, state: *mut u32) -> i32 {
    if state.is_null() {
        return E_POINTER;
    }
    if lookup_user_xuid(user).is_none() {
        return E_HANDLE;
    }
    // SAFETY: `state` is non-null and writable.
    unsafe {
        *state = XUSER_STATE_SIGNED_IN;
    }
    S_OK
}
}
