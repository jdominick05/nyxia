//! Clean-room `gameinput.dll` (`GameInputCreate` + `Ordinal(#1)`) HLE.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use nyxia_os::GamepadState;

use crate::dstorage::E_NOTIMPL;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::KernelContext;

const GAMEINPUT_E_READING_NOT_FOUND: i32 = 0x838A_0001u32 as i32;
const GAMEINPUT_E_DEVICE_NOT_FOUND: i32 = 0x838A_0002u32 as i32;

static PROCESS_START: LazyLock<Instant> = LazyLock::new(Instant::now);

// ============================================================================
// GameInput (`gameinput.dll` — `GameInputCreate` + `Ordinal(#1)`)
// ============================================================================

/// Clean-room `GameInputGamepadState` (`#[repr(C)]`, 28 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GameInputGamepadState {
    /// Bitmask of `GameInputGamepadButtons`.
    pub buttons: u32,
    /// Left trigger `[0.0, 1.0]`.
    pub left_trigger: f32,
    /// Right trigger `[0.0, 1.0]`.
    pub right_trigger: f32,
    /// Left thumbstick X `[-1.0, 1.0]`.
    pub left_thumbstick_x: f32,
    /// Left thumbstick Y `[-1.0, 1.0]`.
    pub left_thumbstick_y: f32,
    /// Right thumbstick X `[-1.0, 1.0]`.
    pub right_thumbstick_x: f32,
    /// Right thumbstick Y `[-1.0, 1.0]`.
    pub right_thumbstick_y: f32,
}

#[repr(C)]
pub(super) struct IGameInputVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_current_timestamp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    get_current_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> i32
    ),
    get_next_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32
    ),
    get_previous_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32
    ),
    get_temporal_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u64, *mut c_void, *mut *mut c_void) -> i32
    ),
    pub(super) register_reading_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            f32,
            *mut c_void,
            usize,
            *mut u64,
        ) -> i32
    ),
    pub(super) register_device_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *mut c_void,
            usize,
            *mut u64,
        ) -> i32
    ),
    pub(super) register_system_button_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            usize,
            *mut u64,
        ) -> i32
    ),
    pub(super) register_keyboard_layout_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, usize, *mut u64) -> i32
    ),
    pub(super) stop_callback: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64)),
    pub(super) unregister_callback:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, u64) -> bool),
    create_dispatcher:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32),
    create_aggregate_device:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
    find_device_from_id: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    find_device_from_object: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32
    ),
    find_device_from_platform_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, *mut *mut c_void) -> i32),
    find_device_from_platform_string: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32
    ),
    enable_oem_device_support:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u16, u16, u16, u16) -> i32),
    set_focus_policy: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
}

#[repr(C)]
pub(super) struct GameInputObject {
    pub(super) lp_vtbl: *const IGameInputVtbl,
    pub(super) refcount: AtomicU32,
    pub(super) focus_policy: AtomicU32,
    pub(super) next_callback_token: AtomicU64,
    pub(super) registered_tokens: Mutex<HashSet<u64>>,
}

impl GameInputObject {
    /// Allocate a unique non-zero callback token, skipping `0` on wraparound
    /// and any token still present in `registered_tokens`.
    pub(super) fn register_callback_token(&self) -> u64 {
        let mut tokens = self
            .registered_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            let candidate = self.next_callback_token.fetch_add(1, Ordering::Relaxed);
            if candidate != 0 && tokens.insert(candidate) {
                return candidate;
            }
        }
    }
}

/// Validates and records a headless `IGameInput` callback registration.
///
/// Always zeroes `*token` first when non-null. Returns `E_INVALIDARG` if `this`
/// is null or `cb` is zero; otherwise records a unique non-zero token without
/// ever invoking the guest callback pointer.
unsafe fn register_game_input_callback(
    this: *mut c_void,
    cb: usize,
    token: *mut u64,
) -> (i32, u64) {
    if !token.is_null() {
        // SAFETY: caller guarantees `token` is either null or writable for `u64`.
        unsafe { *token = 0 };
    }
    if this.is_null() || cb == 0 {
        return (E_INVALIDARG, 0);
    }
    // SAFETY: caller guarantees non-null `this` points to a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    let tok = obj.register_callback_token();
    if !token.is_null() {
        // SAFETY: caller guarantees `token` is writable for `u64`.
        unsafe { *token = tok };
    }
    (S_OK, tok)
}

fn format_gi_callback_hr(hr: i32) -> String {
    match hr {
        S_OK => "S_OK".to_owned(),
        E_INVALIDARG => format!("E_INVALIDARG ({E_INVALIDARG:#x})"),
        _ => format!("{hr:#x}"),
    }
}

#[repr(C)]
struct IGameInputReadingVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_input_kind: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_sequence_number: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> u64),
    get_timestamp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    get_device: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void)),
    get_raw_report:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> bool),
    get_controller_axis_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_controller_axis_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut f32) -> u32),
    get_controller_button_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_controller_button_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut bool) -> u32),
    get_controller_switch_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_controller_switch_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut u32) -> u32),
    get_key_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_key_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut u8) -> u32),
    get_mouse_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool),
    get_touch_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_touch_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut u8) -> u32),
    get_motion_state: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool),
    get_arcade_stick_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool),
    get_flight_stick_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool),
    get_gamepad_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> bool
    ),
    get_racing_wheel_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool),
    get_ui_navigation_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool),
}

#[repr(C)]
struct GameInputReadingObject {
    lp_vtbl: *const IGameInputReadingVtbl,
    refcount: AtomicU32,
    timestamp_us: u64,
    gamepad: GamepadState,
}

fn translate_xinput_to_gameinput_buttons(buttons: u32) -> u32 {
    // Map XInput button bits to GameInputGamepadButtons bits
    let mut out = 0u32;
    if (buttons & 0x0010) != 0 {
        out |= 0x0000_0001; // Menu (Start)
    }
    if (buttons & 0x0020) != 0 {
        out |= 0x0000_0002; // View (Back)
    }
    if (buttons & 0x1000) != 0 {
        out |= 0x0000_0004; // A
    }
    if (buttons & 0x2000) != 0 {
        out |= 0x0000_0008; // B
    }
    if (buttons & 0x4000) != 0 {
        out |= 0x0000_0010; // X
    }
    if (buttons & 0x8000) != 0 {
        out |= 0x0000_0020; // Y
    }
    if (buttons & 0x0001) != 0 {
        out |= 0x0000_0040; // DPadUp
    }
    if (buttons & 0x0002) != 0 {
        out |= 0x0000_0080; // DPadDown
    }
    if (buttons & 0x0004) != 0 {
        out |= 0x0000_0100; // DPadLeft
    }
    if (buttons & 0x0008) != 0 {
        out |= 0x0000_0200; // DPadRight
    }
    if (buttons & 0x0100) != 0 {
        out |= 0x0000_0400; // LeftShoulder
    }
    if (buttons & 0x0200) != 0 {
        out |= 0x0000_0800; // RightShoulder
    }
    if (buttons & 0x0040) != 0 {
        out |= 0x0000_1000; // LeftThumbstick
    }
    if (buttons & 0x0080) != 0 {
        out |= 0x0000_2000; // RightThumbstick
    }
    out
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { crate::dstorage::format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "IGameInput::QueryInterface(riid={riid_str}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `GameInputObject`.
    unsafe {
        gi_add_ref(this);
        *ppv = this;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { crate::dstorage::format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IGameInput::QueryInterface(riid={riid_str}, ppv={:#x}) -> S_OK",
            ppv as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut GameInputObject)) };
        return 0;
    }
    prev - 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_current_timestamp(_this: *mut c_void) -> u64 {
    PROCESS_START.elapsed().as_micros() as u64
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_current_reading(
    _this: *mut c_void,
    input_kind: u32,
    _device: *mut c_void,
    reading: *mut *mut c_void,
) -> i32 {
    if reading.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IGameInput::GetCurrentReading(kind={input_kind:#x}, reading=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    let gamepad = KernelContext::current()
        .and_then(|ctx| ctx.input().gamepad_state(0).ok())
        .unwrap_or_default();
    let obj = Box::new(GameInputReadingObject {
        lp_vtbl: game_input_reading_vtbl(),
        refcount: AtomicU32::new(1),
        timestamp_us: PROCESS_START.elapsed().as_micros() as u64,
        gamepad,
    });
    let ptr = Box::into_raw(obj) as *mut c_void;
    // SAFETY: `reading` is non-null.
    unsafe { *reading = ptr };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IGameInput::GetCurrentReading(kind={input_kind:#x}) -> S_OK ({:#x})",
            ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_reading_not_found_4(
    _this: *mut c_void,
    _a: *mut c_void,
    _b: u32,
    _c: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    GAMEINPUT_E_READING_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_temporal_reading(
    _this: *mut c_void,
    _ts: u64,
    _dev: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    GAMEINPUT_E_READING_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_register_reading_cb(
    this: *mut c_void,
    _dev: *mut c_void,
    kind: u32,
    _threshold: f32,
    _ctx: *mut c_void,
    cb: usize,
    token: *mut u64,
) -> i32 {
    // SAFETY: forwards caller-provided pointers to `register_game_input_callback`.
    let (hr, tok) = unsafe { register_game_input_callback(this, cb, token) };
    if crate::trace::hle_trace_stderr_enabled() {
        let hr_str = format_gi_callback_hr(hr);
        crate::trace::record_hle_call(format!(
            "IGameInput::RegisterReadingCallback(kind={kind:#x}, token={tok}) -> {hr_str}"
        ));
    }
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_register_device_cb(
    this: *mut c_void,
    _dev: *mut c_void,
    kind: u32,
    status: u32,
    _enum_kind: u32,
    _ctx: *mut c_void,
    cb: usize,
    token: *mut u64,
) -> i32 {
    // SAFETY: forwards caller-provided pointers to `register_game_input_callback`.
    let (hr, tok) = unsafe { register_game_input_callback(this, cb, token) };
    if crate::trace::hle_trace_stderr_enabled() {
        let hr_str = format_gi_callback_hr(hr);
        crate::trace::record_hle_call(format!(
            "IGameInput::RegisterDeviceCallback(kind={kind:#x}, status={status:#x}, token={tok}) -> {hr_str}"
        ));
    }
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_register_sysbtn_cb(
    this: *mut c_void,
    _dev: *mut c_void,
    mask: u32,
    _ctx: *mut c_void,
    cb: usize,
    token: *mut u64,
) -> i32 {
    // SAFETY: forwards caller-provided pointers to `register_game_input_callback`.
    let (hr, tok) = unsafe { register_game_input_callback(this, cb, token) };
    if crate::trace::hle_trace_stderr_enabled() {
        let hr_str = format_gi_callback_hr(hr);
        crate::trace::record_hle_call(format!(
            "IGameInput::RegisterSystemButtonCallback(mask={mask:#x}, token={tok}) -> {hr_str}"
        ));
    }
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_register_kbd_cb(
    this: *mut c_void,
    _dev: *mut c_void,
    _ctx: *mut c_void,
    cb: usize,
    token: *mut u64,
) -> i32 {
    // SAFETY: forwards caller-provided pointers to `register_game_input_callback`.
    let (hr, tok) = unsafe { register_game_input_callback(this, cb, token) };
    if crate::trace::hle_trace_stderr_enabled() {
        let hr_str = format_gi_callback_hr(hr);
        crate::trace::record_hle_call(format!(
            "IGameInput::RegisterKeyboardLayoutCallback(token={tok}) -> {hr_str}"
        ));
    }
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_stop_callback(_this: *mut c_void, _token: u64) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_unregister_callback(
    this: *mut c_void,
    token: u64,
    _timeout: u64,
) -> bool {
    if this.is_null() || token == 0 {
        return false;
    }
    let obj = unsafe { &*(this as *const GameInputObject) };
    obj.registered_tokens
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&token)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_create_dispatcher(_this: *mut c_void, out: *mut *mut c_void) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IGameInput::CreateDispatcher(out={:#x}) -> E_NOTIMPL",
            out as usize
        ));
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_create_aggregate_device(
    _this: *mut c_void,
    _kind: u32,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_find_device(
    _this: *mut c_void,
    _arg: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    GAMEINPUT_E_DEVICE_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_find_device_handle(
    _this: *mut c_void,
    _arg: usize,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    GAMEINPUT_E_DEVICE_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_find_device_wstr(
    _this: *mut c_void,
    _arg: *const u16,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    GAMEINPUT_E_DEVICE_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_enable_oem_device_support(
    _this: *mut c_void,
    _vendor_id: u16,
    _product_id: u16,
    _interface_number: u16,
    _collection_number: u16,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_set_focus_policy(this: *mut c_void, policy: u32) {
    let obj = unsafe { &*(this as *const GameInputObject) };
    obj.focus_policy.store(policy, Ordering::Relaxed);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IGameInput::SetFocusPolicy(policy={policy:#x})"));
    }
}
}

pub(super) fn game_input_vtbl() -> &'static IGameInputVtbl {
    static VTBL: std::sync::OnceLock<IGameInputVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IGameInputVtbl {
            query_interface: gi_query_interface,
            add_ref: gi_add_ref,
            release: gi_release,
            get_current_timestamp: gi_get_current_timestamp,
            get_current_reading: gi_get_current_reading,
            get_next_reading: gi_reading_not_found_4,
            get_previous_reading: gi_reading_not_found_4,
            get_temporal_reading: gi_get_temporal_reading,
            register_reading_callback: gi_register_reading_cb,
            register_device_callback: gi_register_device_cb,
            register_system_button_callback: gi_register_sysbtn_cb,
            register_keyboard_layout_callback: gi_register_kbd_cb,
            stop_callback: gi_stop_callback,
            unregister_callback: gi_unregister_callback,
            create_dispatcher: gi_create_dispatcher,
            create_aggregate_device: gi_create_aggregate_device,
            find_device_from_id: gi_find_device,
            find_device_from_object: gi_find_device_handle_wrap,
            find_device_from_platform_handle: gi_find_device_handle,
            find_device_from_platform_string: gi_find_device_wstr,
            enable_oem_device_support: gi_enable_oem_device_support,
            set_focus_policy: gi_set_focus_policy,
        };
        // SAFETY: `IGameInputVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_find_device_handle_wrap(
    this: *mut c_void,
    arg: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to `gi_find_device_handle`.
    unsafe { gi_find_device_handle(this, arg as usize, out) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_query_interface(
    this: *mut c_void,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is valid `GameInputReadingObject`.
    unsafe {
        gir_add_ref(this);
        *ppv = this;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut GameInputReadingObject)) };
        return 0;
    }
    prev - 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_input_kind(_this: *mut c_void) -> u32 {
    0x0008_0000 // GameInputKindGamepad
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_sequence_number(_this: *mut c_void, _kind: u32) -> u64 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_timestamp(this: *mut c_void) -> u64 {
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    obj.timestamp_us
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_device(_this: *mut c_void, device: *mut *mut c_void) {
    if !device.is_null() {
        // SAFETY: non-null.
        unsafe { *device = std::ptr::null_mut() };
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_raw_report(_this: *mut c_void, report: *mut *mut c_void) -> bool {
    if !report.is_null() {
        // SAFETY: non-null.
        unsafe { *report = std::ptr::null_mut() };
    }
    false
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_ret_zero_u32(_this: *mut c_void) -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_ret_zero_state(_this: *mut c_void, _c: u32, _p: *mut f32) -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_ret_zero_btn(_this: *mut c_void, _c: u32, _p: *mut bool) -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_ret_zero_sw(_this: *mut c_void, _c: u32, _p: *mut u32) -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_ret_zero_u8(_this: *mut c_void, _c: u32, _p: *mut u8) -> u32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_ret_false(_this: *mut c_void, _p: *mut u8) -> bool {
    false
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_gamepad_state(
    this: *mut c_void,
    state: *mut GameInputGamepadState,
) -> bool {
    if state.is_null() {
        return false;
    }
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    let gp = obj.gamepad;
    // SAFETY: `state` is non-null.
    unsafe {
        *state = GameInputGamepadState {
            buttons: translate_xinput_to_gameinput_buttons(gp.buttons),
            left_trigger: f32::from(gp.left_trigger) / 255.0,
            right_trigger: f32::from(gp.right_trigger) / 255.0,
            left_thumbstick_x: f32::from(gp.thumb_lx) / 32767.0,
            left_thumbstick_y: f32::from(gp.thumb_ly) / 32767.0,
            right_thumbstick_x: f32::from(gp.thumb_rx) / 32767.0,
            right_thumbstick_y: f32::from(gp.thumb_ry) / 32767.0,
        };
    }
    true
}
}

fn game_input_reading_vtbl() -> &'static IGameInputReadingVtbl {
    static VTBL: std::sync::OnceLock<IGameInputReadingVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IGameInputReadingVtbl {
            query_interface: gir_query_interface,
            add_ref: gir_add_ref,
            release: gir_release,
            get_input_kind: gir_get_input_kind,
            get_sequence_number: gir_get_sequence_number,
            get_timestamp: gir_get_timestamp,
            get_device: gir_get_device,
            get_raw_report: gir_get_raw_report,
            get_controller_axis_count: gir_ret_zero_u32,
            get_controller_axis_state: gir_ret_zero_state,
            get_controller_button_count: gir_ret_zero_u32,
            get_controller_button_state: gir_ret_zero_btn,
            get_controller_switch_count: gir_ret_zero_u32,
            get_controller_switch_state: gir_ret_zero_sw,
            get_key_count: gir_ret_zero_u32,
            get_key_state: gir_ret_zero_u8,
            get_mouse_state: gir_ret_false,
            get_touch_count: gir_ret_zero_u32,
            get_touch_state: gir_ret_zero_u8,
            get_motion_state: gir_ret_false,
            get_arcade_stick_state: gir_ret_false,
            get_flight_stick_state: gir_ret_false,
            get_gamepad_state: gir_get_gamepad_state,
            get_racing_wheel_state: gir_ret_false,
            get_ui_navigation_state: gir_ret_false,
        };
        // SAFETY: `IGameInputReadingVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `gameinput.dll!GameInputCreate` (also exported as `Ordinal(#1)`).
///
/// # Safety
/// `game_input` must be a valid writable pointer to receive `IGameInput*`.
pub unsafe extern "win64" fn win64_game_input_create(game_input: *mut *mut c_void) -> i32 {
    if game_input.is_null() {
        crate::trace::record_hle_call(format!("GameInputCreate(gameInput=0x0) -> {E_POINTER:#x}"));
        return E_POINTER;
    }
    let obj = Box::new(GameInputObject {
        lp_vtbl: game_input_vtbl(),
        refcount: AtomicU32::new(1),
        focus_policy: AtomicU32::new(0),
        next_callback_token: AtomicU64::new(1),
        registered_tokens: Mutex::new(HashSet::new()),
    });
    let ptr = Box::into_raw(obj) as *mut c_void;
    // SAFETY: `game_input` is non-null.
    unsafe { *game_input = ptr };
    crate::trace::record_hle_call(format!(
        "GameInputCreate(gameInput={:#x}) -> S_OK ({:#x})",
        game_input as usize, ptr as usize
    ));
    S_OK
}
}
