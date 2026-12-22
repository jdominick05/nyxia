//! Clean-room offline `XDisplay` provider (`IXDisplayProvider`) matching the
//! public Microsoft GDK `XDisplay.h` contract.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::common::{
    E_INVALIDARG, E_POINTER, IID_XDISPLAY_PROVIDER, PROVIDER_XDISPLAY, S_OK, alloc_provider_token,
    com_add_ref_count, com_query_interface_multi, com_release_obj, remove_provider_token,
};
use crate::dstorage::E_NOTIMPL;

/// Opaque handle to an `XDisplay` screen timeout deferral.
pub type XDisplayTimeoutDeferralHandle = *mut c_void;

/// `XDisplayHdrModePreference` matching the public Microsoft GDK `XDisplay.h` enum (`uint32_t`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XDisplayHdrModePreference {
    /// Prefer HDR over a higher refresh rate when the display cannot support both.
    PreferHdr = 0,
    /// Prefer a higher refresh rate over HDR when the display cannot support both.
    PreferRefreshRate = 1,
}

/// `XDisplayHdrModeResult` matching the public Microsoft GDK `XDisplay.h` enum (`uint32_t`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XDisplayHdrModeResult {
    /// An error occurred and HDR support state is unknown (`0`).
    Unknown = 0,
    /// HDR mode is enabled (`1`).
    Enabled = 1,
    /// HDR mode is disabled or unsupported (`2`).
    Disabled = 2,
}

/// Clean-room `XDisplayHdrModeInfo` matching the public Win64 GDK `XDisplay.h` layout (12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct XDisplayHdrModeInfo {
    /// Minimum tone map luminance (MinTML) in nits.
    pub min_tone_map_luminance: f32,
    /// Maximum tone map luminance (MaxTML) in nits.
    pub max_tone_map_luminance: f32,
    /// Maximum full-frame tone map luminance (MaxFFTML) in nits.
    pub max_full_frame_tone_map_luminance: f32,
}

/// COM vtable for the `XDisplay` `QueryApiImpl` provider (8 slots, `0..=7`).
#[repr(C)]
pub struct IXDisplayProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `AcquireTimeoutDeferral` (slot 3, `+0x18`).
    pub acquire_timeout_deferral: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            handle_out: *mut XDisplayTimeoutDeferralHandle,
        ) -> i32
    ),
    /// `TryEnableHdrMode` (slot 4, `+0x20`).
    pub try_enable_hdr_mode: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            preference: u32,
            info_out: *mut XDisplayHdrModeInfo,
        ) -> u32
    ),
    /// `CloseTimeoutDeferralHandle` (slot 5, `+0x28`).
    pub close_timeout_deferral_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, handle: XDisplayTimeoutDeferralHandle)
    ),
    /// Reserved unimplemented slot (slot 6, `+0x30`).
    pub reserved_6: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// Reserved unimplemented slot (slot 7, `+0x38`).
    pub reserved_7: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
}

#[repr(C)]
pub(super) struct XDisplayProviderObject {
    pub(super) lp_vtbl: *const IXDisplayProviderVtbl,
    pub(super) refcount: AtomicU32,
}

static NEXT_DEFERRAL_TOKEN: AtomicU64 = AtomicU64::new(0x4450_0001);
static DEFERRAL_TOKENS: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

nyxia_guest_fn! {
/// `XDisplayAcquireTimeoutDeferral(handle_out) -> HRESULT`.
///
/// # Safety
///
/// `handle_out` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xdisplay_acquire_timeout_deferral(
    handle_out: *mut XDisplayTimeoutDeferralHandle,
) -> i32 {
    if handle_out.is_null() {
        return E_POINTER;
    }
    let token = alloc_provider_token(&NEXT_DEFERRAL_TOKEN, &DEFERRAL_TOKENS);
    // SAFETY: `handle_out` is non-null and writable; unaligned write guards packed buffers.
    unsafe {
        std::ptr::write_unaligned(handle_out, token as usize as XDisplayTimeoutDeferralHandle);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XDisplayTryEnableHdrMode(preference, info_out) -> XDisplayHdrModeResult`.
///
/// Reports clean SDR mode (`XDisplayHdrModeResult::Disabled`, `2`) and zeroes
/// `info_out` when non-null.
///
/// # Safety
///
/// `info_out` (if non-null) must be a valid writable pointer to [`XDisplayHdrModeInfo`].
pub unsafe extern "win64" fn win64_xdisplay_try_enable_hdr_mode(
    _preference: u32,
    info_out: *mut XDisplayHdrModeInfo,
) -> u32 {
    if !info_out.is_null() {
        // SAFETY: `info_out` is non-null and writable; unaligned write guards packed buffers.
        unsafe {
            std::ptr::write_unaligned(info_out, XDisplayHdrModeInfo::default());
        }
    }
    XDisplayHdrModeResult::Disabled as u32
}
}

nyxia_guest_fn! {
/// `XDisplayCloseTimeoutDeferralHandle(handle)`.
pub extern "win64" fn win64_xdisplay_close_timeout_deferral_handle(
    handle: XDisplayTimeoutDeferralHandle,
) {
    let _ = remove_provider_token(&DEFERRAL_TOKENS, handle as usize as u64);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xdisplay_provider_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` points to a live `XDisplayProviderObject`.
    let obj = unsafe { &*(this as *const XDisplayProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XDISPLAY_PROVIDER, PROVIDER_XDISPLAY],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xdisplay_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XDisplayProviderObject`.
    let obj = unsafe { &*(this as *const XDisplayProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xdisplay_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XDisplayProviderObject;
    // SAFETY: `obj` points to a live `XDisplayProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XDisplayProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xdisplay_provider_acquire_timeout_deferral(
    this: *mut c_void,
    handle_out: *mut XDisplayTimeoutDeferralHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to `win64_xdisplay_acquire_timeout_deferral`.
    unsafe { win64_xdisplay_acquire_timeout_deferral(handle_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xdisplay_provider_try_enable_hdr_mode(
    this: *mut c_void,
    preference: u32,
    info_out: *mut XDisplayHdrModeInfo,
) -> u32 {
    if this.is_null() {
        if !info_out.is_null() {
            // SAFETY: `info_out` is non-null and writable.
            unsafe {
                std::ptr::write_unaligned(info_out, XDisplayHdrModeInfo::default());
            }
        }
        return XDisplayHdrModeResult::Unknown as u32;
    }
    // SAFETY: delegates to `win64_xdisplay_try_enable_hdr_mode`.
    unsafe { win64_xdisplay_try_enable_hdr_mode(preference, info_out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xdisplay_provider_close_timeout_deferral_handle(
    this: *mut c_void,
    handle: XDisplayTimeoutDeferralHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xdisplay_close_timeout_deferral_handle(handle);
}
}

macro_rules! xdisplay_unimpl_slot {
    ($fn_name:ident, $label:expr) => {
        nyxia_guest_fn! {
            unsafe extern "win64" fn $fn_name(_this: *mut c_void) -> i32 {
                if crate::trace::hle_trace_stderr_enabled()
                    && crate::trace::should_trace_capped(
                        crate::trace::HleTraceCategory::GdkProviderUnimpl,
                    )
                {
                    crate::trace::record_hle_call($label);
                }
                E_NOTIMPL
            }
        }
    };
}

xdisplay_unimpl_slot!(
    xdisplay_provider_reserved_6,
    "IXDisplayProvider::Slot6() -> E_NOTIMPL"
);
xdisplay_unimpl_slot!(
    xdisplay_provider_reserved_7,
    "IXDisplayProvider::Slot7() -> E_NOTIMPL"
);

pub(super) fn xdisplay_provider_vtbl() -> &'static IXDisplayProviderVtbl {
    static VTBL: OnceLock<IXDisplayProviderVtbl> = OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXDisplayProviderVtbl {
            query_interface: xdisplay_provider_query_interface,
            add_ref: xdisplay_provider_add_ref,
            release: xdisplay_provider_release,
            acquire_timeout_deferral: xdisplay_provider_acquire_timeout_deferral,
            try_enable_hdr_mode: xdisplay_provider_try_enable_hdr_mode,
            close_timeout_deferral_handle: xdisplay_provider_close_timeout_deferral_handle,
            reserved_6: xdisplay_provider_reserved_6,
            reserved_7: xdisplay_provider_reserved_7,
        };
        // SAFETY: `IXDisplayProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
