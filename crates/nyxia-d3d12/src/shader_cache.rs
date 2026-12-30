//! Minimal clean-room `ID3D12ShaderCacheSession` COM object and volatile in-memory cache.
//!
//! Public `um/d3d12.h` (Windows SDK 10.0.26100.0) defines `ID3D12ShaderCacheSession : public
//! ID3D12DeviceChild` with a 12-slot Win64 vtable (`IUnknown`, `ID3D12Object`,
//! `ID3D12DeviceChild::GetDevice`, `FindValue`, `StoreValue`, `SetDeleteOnDestroy`, `GetDesc`).
//! Sessions held here are independent in-memory objects backed by exact-key byte maps; no
//! `HostGpu`, filesystem, or process-wide identifier table is touched, so `Mode = DISK` and the
//! documented disk flags are accepted and round-tripped without disk side effects.
//!
//! All handlers validate `this` through a pointer-value-only live-session registry before any
//! dereference, read and write guest scalars/buffers with unaligned-safe operations, use fallible
//! reservations before guest copies, and recover from poisoned locks so no handler panics across
//! the `extern "win64"` boundary.

use crate::device_child::{DeviceChild, DeviceLink};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12SHADER_CACHE_SESSION, IUnknownVtbl, S_OK,
    unknown_vtbl,
};
use crate::dxgi::DXGI_ERROR_NOT_FOUND;
use crate::types::D3D12_SHADER_CACHE_SESSION_DESC;

/// `DXGI_ERROR_CACHE_FULL` (`0x887A0034`): the store would exceed the configured cache maximum.
pub const DXGI_ERROR_CACHE_FULL: HRESULT = 0x887A_0034_u32 as i32;
/// `DXGI_ERROR_ALREADY_EXISTS` (`0x887A0036`): an entry with the exact key already exists.
pub const DXGI_ERROR_ALREADY_EXISTS: HRESULT = 0x887A_0036_u32 as i32;

/// Documented default maximum in-memory cache size when the descriptor field is zero (1 KB).
const DEFAULT_IN_MEMORY_CACHE_SIZE_BYTES: u32 = 1024;
/// Documented default maximum in-memory cache entries when the descriptor field is zero.
const DEFAULT_IN_MEMORY_CACHE_ENTRIES: u32 = 128;

/// `ID3D12ShaderCacheSession` Win64 COM vtable (12 slots, 96 bytes, align 8).
#[repr(C)]
pub struct ID3D12ShaderCacheSessionVtbl {
    /// `IUnknown` base (slots 0..=2).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12ShaderCacheSession::FindValue` (slot 8).
    pub find_value: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *mut c_void, *mut u32) -> HRESULT
    ),
    /// `ID3D12ShaderCacheSession::StoreValue` (slot 9).
    pub store_value: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *const c_void, u32) -> HRESULT
    ),
    /// `ID3D12ShaderCacheSession::SetDeleteOnDestroy` (slot 10, returns `void`).
    pub set_delete_on_destroy: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    /// `ID3D12ShaderCacheSession::GetDesc` (slot 11, dual-convention sret).
    ///
    /// Accepts both `(this, result)` (MSVC member order) and `(result, this)` (guest sret-first
    /// order) on live sessions, resolving roles by live-session registry membership.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_SHADER_CACHE_SESSION_DESC
    ),
}

#[derive(Default)]
struct CacheEntries {
    entries: HashMap<Vec<u8>, Vec<u8>>,
    total_bytes: usize,
}

/// Inner state of an `ID3D12ShaderCacheSession`.
///
/// Constructed only through [`new_shader_cache_session`] so live-session registration cannot be
/// bypassed by literal construction.
pub struct ShaderCacheSessionState {
    /// Exact descriptor supplied to `ID3D12Device9::CreateShaderCacheSession`.
    pub desc: D3D12_SHADER_CACHE_SESSION_DESC,
    /// Exact-key in-memory entries and running byte total (poison-tolerant lock).
    entries: Mutex<CacheEntries>,
    /// Whether `SetDeleteOnDestroy` was invoked on this session (initially `false`).
    pub delete_on_destroy: AtomicBool,
    /// Exact heap address of this COM object as registered in the live-session registry.
    com_this: AtomicUsize,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for ShaderCacheSessionState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

impl Drop for ShaderCacheSessionState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_session(this as *mut c_void);
        }
    }
}

impl ComImpl for ShaderCacheSessionState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12SHADER_CACHE_SESSION,
    ];
}

/// `ID3D12ShaderCacheSession` COM object type.
pub type ID3D12ShaderCacheSession =
    ComObject<ID3D12ShaderCacheSessionVtbl, ShaderCacheSessionState>;

static ACTIVE_SESSIONS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_sessions() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_SESSIONS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_session(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_sessions()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key);
}

fn unregister_session(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_sessions()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&key);
}

fn is_active_session(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_sessions()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key)
}

static SHADER_CACHE_SESSION_VTBL: ID3D12ShaderCacheSessionVtbl = ID3D12ShaderCacheSessionVtbl {
    unknown: unknown_vtbl::<ID3D12ShaderCacheSessionVtbl, ShaderCacheSessionState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: ID3D12ShaderCacheSession::get_device,
    find_value: session_find_value,
    store_value: session_store_value,
    set_delete_on_destroy: session_set_delete_on_destroy,
    get_desc: session_get_desc,
};

/// Construct a new independent in-memory `ID3D12ShaderCacheSession` COM object.
///
/// The supplied `desc` is stored verbatim and returned by `GetDesc`. No host GPU, filesystem, or
/// process-wide identifier table is touched; each call creates an independent reference-count-1
/// object.
pub fn new_shader_cache_session(
    desc: D3D12_SHADER_CACHE_SESSION_DESC,
) -> ComPtr<ID3D12ShaderCacheSession> {
    let session = ComObject::new(
        &SHADER_CACHE_SESSION_VTBL,
        ShaderCacheSessionState {
            desc,
            entries: Mutex::new(CacheEntries::default()),
            delete_on_destroy: AtomicBool::new(false),
            com_this: AtomicUsize::new(0),
            device: Default::default(),
        },
    );
    let this = session.as_void_ptr();
    session
        .state
        .com_this
        .store(this as usize, Ordering::Release);
    register_session(this);
    session
}

fn effective_max_bytes(desc: &D3D12_SHADER_CACHE_SESSION_DESC) -> u32 {
    if desc.maximum_in_memory_cache_size_bytes == 0 {
        DEFAULT_IN_MEMORY_CACHE_SIZE_BYTES
    } else {
        desc.maximum_in_memory_cache_size_bytes
    }
}

fn effective_max_entries(desc: &D3D12_SHADER_CACHE_SESSION_DESC) -> u32 {
    if desc.maximum_in_memory_cache_entries == 0 {
        DEFAULT_IN_MEMORY_CACHE_ENTRIES
    } else {
        desc.maximum_in_memory_cache_entries
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn session_find_value(
    this: *mut c_void,
    p_key: *const c_void,
    key_size: u32,
    p_value: *mut c_void,
    p_value_size: *mut u32,
) -> HRESULT {
    if !is_active_session(this) {
        return E_INVALIDARG;
    }
    if p_value_size.is_null() {
        return E_INVALIDARG;
    }
    if p_key.is_null() && key_size != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_session(this)` confirmed a live registered session pointer.
    let Some(session) = (unsafe { ID3D12ShaderCacheSession::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let max_bytes = effective_max_bytes(&session.state.desc);
    if u64::from(key_size) > u64::from(max_bytes) {
        return DXGI_ERROR_NOT_FOUND;
    }
    let mut key = Vec::new();
    if key_size > 0 {
        let key_len = key_size as usize;
        if key.try_reserve_exact(key_len).is_err() {
            return E_OUTOFMEMORY;
        }
        // SAFETY: `p_key` was checked non-null for `key_size > 0`, and the caller guarantees
        // `key_size` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(p_key.cast::<u8>(), key_len) };
        key.extend_from_slice(bytes);
    }
    let (value, len) = {
        let guard = session
            .state
            .entries
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(stored) = guard.entries.get(&key) else {
            return DXGI_ERROR_NOT_FOUND;
        };
        let Ok(len) = u32::try_from(stored.len()) else {
            return E_FAIL;
        };
        let mut value = Vec::new();
        if value.try_reserve_exact(stored.len()).is_err() {
            return E_OUTOFMEMORY;
        }
        value.extend_from_slice(stored);
        (value, len)
    };
    let len_usize = len as usize;
    // SAFETY: `p_value_size` was checked non-null and is caller-provided storage.
    let capacity = unsafe { std::ptr::read_unaligned(p_value_size) };
    if p_value.is_null() || capacity < len {
        // SAFETY: `p_value_size` was checked non-null.
        unsafe { std::ptr::write_unaligned(p_value_size, len) };
        return S_OK;
    }
    if len > 0 {
        // SAFETY: `p_value` is non-null (`p_value.is_null()` took the branch above) and the
        // caller guarantees at least `capacity >= len` writable bytes at `p_value`.
        unsafe {
            std::ptr::copy_nonoverlapping(value.as_ptr(), p_value.cast::<u8>(), len_usize);
        }
    }
    // SAFETY: `p_value_size` was checked non-null.
    unsafe { std::ptr::write_unaligned(p_value_size, len) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn session_store_value(
    this: *mut c_void,
    p_key: *const c_void,
    key_size: u32,
    p_value: *const c_void,
    value_size: u32,
) -> HRESULT {
    if !is_active_session(this) {
        return E_INVALIDARG;
    }
    if p_key.is_null() && key_size != 0 {
        return E_INVALIDARG;
    }
    if p_value.is_null() && value_size != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_session(this)` confirmed a live registered session pointer.
    let Some(session) = (unsafe { ID3D12ShaderCacheSession::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let desc = session.state.desc;
    let max_bytes = effective_max_bytes(&desc);
    let max_entries = effective_max_entries(&desc);
    let Some(total_request) = u64::from(key_size).checked_add(u64::from(value_size)) else {
        return DXGI_ERROR_CACHE_FULL;
    };
    if total_request > u64::from(max_bytes) {
        return DXGI_ERROR_CACHE_FULL;
    }
    let Ok(key_len) = usize::try_from(key_size) else {
        return E_OUTOFMEMORY;
    };
    let Ok(value_len) = usize::try_from(value_size) else {
        return E_OUTOFMEMORY;
    };
    let mut key = Vec::new();
    if key.try_reserve_exact(key_len).is_err() {
        return E_OUTOFMEMORY;
    }
    if key_len > 0 {
        // SAFETY: `p_key` was checked non-null for `key_size > 0`, and the caller guarantees
        // `key_size` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(p_key.cast::<u8>(), key_len) };
        key.extend_from_slice(bytes);
    }
    let mut value = Vec::new();
    if value.try_reserve_exact(value_len).is_err() {
        return E_OUTOFMEMORY;
    }
    if value_len > 0 {
        // SAFETY: `p_value` was checked non-null for `value_size > 0`, and the caller guarantees
        // `value_size` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(p_value.cast::<u8>(), value_len) };
        value.extend_from_slice(bytes);
    }
    let mut guard = session
        .state
        .entries
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if guard.entries.contains_key(&key) {
        return DXGI_ERROR_ALREADY_EXISTS;
    }
    if guard.entries.len() >= max_entries as usize {
        return DXGI_ERROR_CACHE_FULL;
    }
    let Some(entry_bytes) = key.len().checked_add(value.len()) else {
        return DXGI_ERROR_CACHE_FULL;
    };
    let Some(new_total) = guard.total_bytes.checked_add(entry_bytes) else {
        return DXGI_ERROR_CACHE_FULL;
    };
    if new_total > max_bytes as usize {
        return DXGI_ERROR_CACHE_FULL;
    }
    guard.entries.insert(key, value);
    guard.total_bytes = new_total;
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn session_set_delete_on_destroy(this: *mut c_void) {
    if !is_active_session(this) {
        return;
    }
    // SAFETY: `is_active_session(this)` confirmed a live registered session pointer.
    let Some(session) = (unsafe { ID3D12ShaderCacheSession::from_raw(this) }) else {
        return;
    };
    session
        .state
        .delete_on_destroy
        .store(true, Ordering::Release);
}
}

#[derive(Clone, Copy, Debug)]
struct ResolvedSessionSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_session: bool,
    result_refused_session: bool,
}

fn resolve_session_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedSessionSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_session, a2_is_session) = {
        let guard = active_sessions().read().unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
        )
    };
    if a1_is_session {
        if a2_is_session {
            ResolvedSessionSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_session: true,
                result_refused_session: true,
            }
        } else {
            ResolvedSessionSret {
                this: arg1,
                result: arg2,
                this_is_session: true,
                result_refused_session: false,
            }
        }
    } else if a2_is_session {
        ResolvedSessionSret {
            this: arg2,
            result: arg1,
            this_is_session: true,
            result_refused_session: false,
        }
    } else {
        ResolvedSessionSret {
            this: arg2,
            result: arg1,
            this_is_session: false,
            result_refused_session: false,
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn session_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_SHADER_CACHE_SESSION_DESC {
    let call = resolve_session_sret(arg1, arg2);
    if !call.this_is_session
        || call.result_refused_session
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_SHADER_CACHE_SESSION_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_session` was confirmed by live-session registry membership above.
    let Some(session) = (unsafe { ID3D12ShaderCacheSession::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_SHADER_CACHE_SESSION_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live session
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, session.state.desc) };
    result
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}
