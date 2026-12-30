use super::common::{
    E_POINTER, GdkGuid, S_OK, SYNTHETIC_APP_DEVICE_ID, SYNTHETIC_CONSOLE_ID, SYNTHETIC_SANDBOX_ID,
    SYNTHETIC_XBOX_TITLE_ID, XSystemAnalyticsInfo, XVersion, copy_fixed_cstr, write_utf8_z_field,
};
use crate::console_model::{Source, active_console_model, asked};

nyxia_guest_fn! {
/// `XSystemGetDeviceType() -> u32`.
pub extern "win64" fn win64_xsystem_get_device_type() -> u32 {
    let answer = active_console_model().device_type();
    asked(Source::DeviceType);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XSystemGetDeviceType() -> {answer}"));
    }
    answer
}
}

nyxia_guest_fn! {
/// `XSystemGetConsoleId(console_id_size, console_id, console_id_used) -> HRESULT`.
///
/// # Safety
///
/// `console_id` (if non-null) must be writable for `console_id_size` bytes, and
/// `console_id_used` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xsystem_get_console_id(
    console_id_size: usize,
    console_id: *mut u8,
    console_id_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `console_id` and `console_id_used` validity per contract.
    unsafe {
        write_utf8_z_field(
            SYNTHETIC_CONSOLE_ID,
            console_id_size,
            console_id,
            console_id_used,
        )
    }
}
}

nyxia_guest_fn! {
/// `XSystemGetAppSpecificDeviceId(size, id, used) -> HRESULT`.
///
/// # Safety
///
/// `id` (if non-null) must be writable for `size` bytes, and `used` (if non-null)
/// must be writable.
pub unsafe extern "win64" fn win64_xsystem_get_app_specific_device_id(
    app_specific_device_id_size: usize,
    app_specific_device_id: *mut u8,
    app_specific_device_id_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `app_specific_device_id` and `used` validity per contract.
    unsafe {
        write_utf8_z_field(
            SYNTHETIC_APP_DEVICE_ID,
            app_specific_device_id_size,
            app_specific_device_id,
            app_specific_device_id_used,
        )
    }
}
}

nyxia_guest_fn! {
/// `XGameGetXboxTitleId(title_id) -> HRESULT`.
///
/// # Safety
///
/// `title_id` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xgame_get_xbox_title_id(title_id: *mut u32) -> i32 {
    if title_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: `title_id` is non-null and writable.
    unsafe {
        *title_id = SYNTHETIC_XBOX_TITLE_ID;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XSystemGetXboxLiveSandboxId(sandbox_id_size, sandbox_id, sandbox_id_used) -> HRESULT`.
///
/// # Safety
///
/// `sandbox_id` (if non-null) must be writable for `sandbox_id_size` bytes, and
/// `sandbox_id_used` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xsystem_get_xbox_live_sandbox_id(
    sandbox_id_size: usize,
    sandbox_id: *mut u8,
    sandbox_id_used: *mut usize,
) -> i32 {
    // SAFETY: caller guarantees `sandbox_id` and `sandbox_id_used` validity per contract.
    let hr = unsafe {
        write_utf8_z_field(
            SYNTHETIC_SANDBOX_ID,
            sandbox_id_size,
            sandbox_id,
            sandbox_id_used,
        )
    };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XSystemGetXboxLiveSandboxId() -> {hr:#x}"));
    }
    hr
}
}

nyxia_guest_fn! {
/// `XSystemGetAnalyticsInfo() -> XSystemAnalyticsInfo`.
pub extern "win64" fn win64_xsystem_get_analytics_info() -> XSystemAnalyticsInfo {
    asked(Source::AnalyticsInfo);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("XSystemGetAnalyticsInfo()".to_string());
    }
    let ver = XVersion {
        major: 10,
        minor: 0,
        build: 22621,
        revision: 0,
    };
    XSystemAnalyticsInfo {
        os_version: ver,
        hosting_os_version: ver,
        family: copy_fixed_cstr(b"Xbox"),
        form: copy_fixed_cstr(active_console_model().form()),
    }
}
}

nyxia_guest_fn! {
/// `XSystemGetInstallationId(installation_id) -> HRESULT`.
///
/// # Safety
///
/// `installation_id` must be a valid writable pointer to [`GdkGuid`].
pub unsafe extern "win64" fn win64_xsystem_get_installation_id(
    installation_id: *mut GdkGuid,
) -> i32 {
    if installation_id.is_null() {
        return E_POINTER;
    }
    // SAFETY: `installation_id` is non-null and writable.
    unsafe {
        *installation_id = GdkGuid {
            data1: 0x4E59_5849,
            data2: 0x4130,
            data3: 0x4744,
            data4: [0x4B, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07],
        };
    }
    S_OK
}
}
