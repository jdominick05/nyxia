//! Clean-room Xbox GDK / GameCore HLE (`xcrdapi`, `gameinput`, `xmem`, `d3d12_xs`, `xg_xs`).
//!
//! Implemented strictly from public Microsoft GDK / Direct3D12 / GameInput documentation.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

use nyxia_os::{ALLOCATION_GRANULARITY, GamepadState, HostMemory, MemoryProtection, VirtualRegion};

use crate::dstorage::E_NOTIMPL;
use crate::exports::ExportRegistry;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, MEM_COMMIT, MEM_DECOMMIT,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, set_last_error,
};

const GAMEINPUT_E_READING_NOT_FOUND: i32 = 0x838A_0001u32 as i32;
const GAMEINPUT_E_DEVICE_NOT_FOUND: i32 = 0x838A_0002u32 as i32;

const XMEM_PAGE_SIZE_DEFAULT: usize = 65_536; // 64 KiB
const XMEM_ALIGNMENT: usize = 64;
const XMEM_PAGE_CLASS_MASK: u64 = 0xC000;
const XMEM_PAGE_CLASS_64K: u64 = 0x4000;
const XMEM_PAGE_CLASS_2M: u64 = 0x8000;
const XMEM_CLASS_2M_ALIGNMENT: usize = 2 * 1024 * 1024;
const XMEM_HOOK_TABLE_SYMBOL: &str = "__XMemAllocationHooks__";
const XMEM_MAX_PAGES_PER_CALL: u64 = 262_144; // 16 GiB physical / 64 KiB page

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
struct IGameInputVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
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
    register_reading_callback: nyxia_guest_fn_ptr!(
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
    register_device_callback: nyxia_guest_fn_ptr!(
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
    register_system_button_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            usize,
            *mut u64,
        ) -> i32
    ),
    register_keyboard_layout_callback: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, usize, *mut u64) -> i32
    ),
    stop_callback: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64)),
    unregister_callback:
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
struct GameInputObject {
    lp_vtbl: *const IGameInputVtbl,
    refcount: AtomicU32,
    focus_policy: AtomicU32,
    next_callback_token: AtomicU64,
    registered_tokens: Mutex<HashSet<u64>>,
}

impl GameInputObject {
    /// Allocate a unique non-zero callback token, skipping `0` on wraparound
    /// and any token still present in `registered_tokens`.
    fn register_callback_token(&self) -> u64 {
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

fn game_input_vtbl() -> &'static IGameInputVtbl {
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

// ============================================================================
// `xmem.dll` — GameCore Physical / Virtual Memory HLE
// ============================================================================

/// Clean-room `XMEM_WORKING_SET_STATISTICS` (`#[repr(C)]`, 0x78 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XMemWorkingSetStatistics {
    /// Total physical memory available to the title (bytes).
    pub total_physical_bytes: u64,
    /// Currently allocated physical pages (bytes).
    pub allocated_physical_bytes: u64,
    /// Currently allocated virtual/heap memory via XMem (bytes).
    pub allocated_virtual_bytes: u64,
    /// Peak allocated bytes.
    pub peak_allocated_bytes: u64,
    /// Number of active physical pages.
    pub active_physical_pages: u64,
    /// Number of active mappings.
    pub active_mappings: u64,
    /// Reserved words at offsets `0x30..0x48` (always zero).
    pub reserved_30: [u64; 3],
    /// Reserved word at offset `0x48` (always zero).
    pub reserved_48: u32,
    /// Reserved word at offset `0x4C` (always zero).
    pub reserved_4c: u32,
    /// Reserved words at offsets `0x50..0x78` (always zero).
    pub reserved_50: [u64; 5],
}

/// Backing storage for a tracked default `XMemAlloc` allocation.
enum XMemBacking {
    Heap {
        size: usize,
        alignment: usize,
    },
    Virtual {
        region: VirtualRegion,
        memory: Arc<dyn HostMemory>,
    },
}

struct XMemAllocationRecord {
    requested_size: usize,
    backing: XMemBacking,
}

#[derive(Default)]
struct XMemState {
    allocs: HashMap<usize, XMemAllocationRecord>,
    physical_pages: HashMap<u64, usize>,
    /// Non-empty disjoint mapped intervals (`base -> len`).
    mappings: BTreeMap<usize, usize>,
    next_page_id: u64,
    allocated_virtual_bytes: u64,
    allocated_physical_bytes: u64,
    peak_allocated_bytes: u64,
}

impl XMemState {
    fn update_peak(&mut self) {
        let total = self
            .allocated_virtual_bytes
            .saturating_add(self.allocated_physical_bytes);
        if total > self.peak_allocated_bytes {
            self.peak_allocated_bytes = total;
        }
    }
}

static XMEM_STATE: LazyLock<Mutex<XMemState>> = LazyLock::new(|| {
    Mutex::new(XMemState {
        next_page_id: 1,
        ..XMemState::default()
    })
});

fn xmem_trace(render: impl FnOnce() -> String) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Xmem) {
        crate::trace::record_hle_call(render());
    }
}

enum XMemMappingOp {
    Map { start: usize, len: usize },
    Unmap { start: usize, end: usize },
}

/// Remove every interval overlapping `[start, end)` from a disjoint `base -> len` map in
/// `O(log N + K)` time, preserving any prefix or suffix outside `[start, end)`.
fn xmem_remove_mappings_in_range(mappings: &mut BTreeMap<usize, usize>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    if let Some((&base, len)) = mappings.range_mut(..start).next_back() {
        let map_end = base.saturating_add(*len);
        if map_end > start {
            *len = start - base;
            if map_end > end {
                mappings.insert(end, map_end - end);
                return;
            }
        }
    }
    let overlapping: Vec<usize> = mappings.range(start..end).map(|(&base, _)| base).collect();
    let mut tail: Option<(usize, usize)> = None;
    for base in overlapping {
        if let Some(len) = mappings.remove(&base) {
            let map_end = base.saturating_add(len);
            if map_end > end {
                tail = Some((end, map_end - end));
            }
        }
    }
    if let Some((tail_start, tail_len)) = tail {
        mappings.insert(tail_start, tail_len);
    }
}

fn xmem_apply_mapping_ops(ops: &[XMemMappingOp]) {
    if ops.is_empty() {
        return;
    }
    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    for op in ops {
        match *op {
            XMemMappingOp::Unmap { start, end } => {
                xmem_remove_mappings_in_range(&mut guard.mappings, start, end);
            }
            XMemMappingOp::Map { start, len } => {
                let end = start.saturating_add(len);
                xmem_remove_mappings_in_range(&mut guard.mappings, start, end);
                if len > 0 {
                    guard.mappings.insert(start, len);
                }
            }
        }
    }
}

/// Outcome of requesting a guest allocation through the title `XMemAlloc` hook pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XMemTitleHookAllocOutcome {
    /// No complete title hook pair is currently resolved (or depth routing skipped it).
    Absent,
    /// The allocation succeeded at the non-zero guest pointer.
    Allocated(usize),
    /// The hook ran and returned null, or the default allocator failed.
    Failed,
}

type XMemAllocHook =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(size: usize, attributes: u64) -> *mut c_void);
type XMemFreeHook =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(address: *mut c_void, attributes: u64));

thread_local! {
    static XMEM_HOOK_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

struct XMemHookDepthGuard;

impl XMemHookDepthGuard {
    fn try_enter() -> Option<Self> {
        XMEM_HOOK_DEPTH
            .try_with(|depth| {
                let current = depth.get();
                if current != 0 {
                    return None;
                }
                depth.set(current.saturating_add(1));
                Some(Self)
            })
            .ok()
            .flatten()
    }
}

impl Drop for XMemHookDepthGuard {
    fn drop(&mut self) {
        let _ = XMEM_HOOK_DEPTH.try_with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

fn xmem_resolve_hooks(kernel: &KernelContext) -> Option<(usize, usize)> {
    let (alloc, free) = kernel
        .modules()
        .guest_export_table_pair(XMEM_HOOK_TABLE_SYMBOL)?;
    if alloc == 0 || free == 0 {
        return None;
    }
    let alloc = usize::try_from(alloc).ok()?;
    let free = usize::try_from(free).ok()?;
    Some((alloc, free))
}

fn xmem_trace_alloc(size: usize, attributes: u64, route: &str, result: &str) {
    xmem_trace(|| {
        format!("XMemAlloc(size={size}, attrs={attributes:#x}, route={route}) -> {result}")
    });
}

fn xmem_trace_free(attributes: u64, route: &str, result: &str) {
    xmem_trace(|| format!("XMemFree(attrs={attributes:#x}, route={route}) -> {result}"));
}

fn xmem_default_alignment(size: usize, attributes: u64) -> usize {
    match attributes & XMEM_PAGE_CLASS_MASK {
        XMEM_PAGE_CLASS_2M => XMEM_CLASS_2M_ALIGNMENT,
        XMEM_PAGE_CLASS_64K => XMEM_PAGE_SIZE_DEFAULT,
        _ if size >= XMEM_PAGE_SIZE_DEFAULT => XMEM_PAGE_SIZE_DEFAULT,
        _ => XMEM_ALIGNMENT,
    }
}

fn xmem_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// # Safety
/// `address` must have been returned by [`xmem_alloc_default`] together with `backing`
/// and must not have been released before.
unsafe fn xmem_release_backing(address: usize, backing: XMemBacking) {
    match backing {
        XMemBacking::Heap { size, alignment } => {
            if let Ok(layout) = Layout::from_size_align(size, alignment) {
                // SAFETY: `address` was allocated by `alloc_zeroed` with this exact layout.
                unsafe { dealloc(address as *mut u8, layout) };
            }
        }
        XMemBacking::Virtual { region, memory } => {
            let _ = memory.free(region);
        }
    }
}

fn xmem_alloc_default(size: usize, attributes: u64, kernel: Option<&KernelContext>) -> *mut c_void {
    let requested = size.max(1);
    let alignment = xmem_default_alignment(requested, attributes);
    let use_virtual = kernel.is_some()
        && (alignment >= XMEM_PAGE_SIZE_DEFAULT || requested >= XMEM_PAGE_SIZE_DEFAULT);
    let (ptr, backing) = if use_virtual {
        let Some(kernel) = kernel else {
            return std::ptr::null_mut();
        };
        let memory = kernel.host_memory();
        let Some(reserve_size) = xmem_align_up(requested, ALLOCATION_GRANULARITY) else {
            return std::ptr::null_mut();
        };
        if !reserve_size.is_multiple_of(ALLOCATION_GRANULARITY) {
            return std::ptr::null_mut();
        }
        let Ok(region) = memory.reserve(reserve_size, alignment) else {
            return std::ptr::null_mut();
        };
        if memory
            .commit(&region, 0, region.size(), MemoryProtection::ReadWrite)
            .is_err()
        {
            let _ = memory.free(region);
            return std::ptr::null_mut();
        }
        let base = region.base();
        if base == 0 {
            let _ = memory.free(region);
            return std::ptr::null_mut();
        }
        (base as *mut c_void, XMemBacking::Virtual { region, memory })
    } else {
        let Ok(layout) = Layout::from_size_align(requested, alignment) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `requested >= 1` and `alignment` is a non-zero power of two.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return std::ptr::null_mut();
        }
        (
            ptr as *mut c_void,
            XMemBacking::Heap {
                size: requested,
                alignment,
            },
        )
    };

    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.allocs.contains_key(&(ptr as usize)) {
        drop(guard);
        // SAFETY: `ptr`/`backing` were just created above and never inserted.
        unsafe { xmem_release_backing(ptr as usize, backing) };
        return std::ptr::null_mut();
    }
    guard.allocs.insert(
        ptr as usize,
        XMemAllocationRecord {
            requested_size: requested,
            backing,
        },
    );
    guard.allocated_virtual_bytes = guard
        .allocated_virtual_bytes
        .saturating_add(requested as u64);
    guard.update_peak();
    ptr
}

/// Returns whether `address` removed a tracked default allocation and released its backing.
fn xmem_free_default(address: *mut c_void, _attributes: u64) -> bool {
    if address.is_null() {
        return false;
    }
    let record = {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(record) = guard.allocs.remove(&(address as usize)) else {
            return false;
        };
        guard.allocated_virtual_bytes = guard
            .allocated_virtual_bytes
            .saturating_sub(record.requested_size as u64);
        record
    };
    // SAFETY: the removed record proves `address` was allocated with this backing.
    unsafe { xmem_release_backing(address as usize, record.backing) };
    true
}

/// Allocate guest memory through the current title's `XMemAlloc` hook pair when resolved
/// and the calling thread is not already inside a hook; otherwise use the default allocator.
pub fn xmem_alloc_guest(kernel: &KernelContext, size: usize, attributes: u64) -> *mut c_void {
    if let Some((alloc_raw, _)) = xmem_resolve_hooks(kernel)
        && crate::error::may_invoke_guest_callback(alloc_raw)
    {
        if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
            let ptr = {
                let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
                // SAFETY: the resolved table entry is non-zero and follows the public
                // `XMemAlloc(size, attributes) -> void*` Win64 hook contract.
                unsafe { std::mem::transmute::<usize, XMemAllocHook>(alloc_raw)(size, attributes) }
            };
            drop(depth_guard);
            xmem_trace_alloc(
                size,
                attributes,
                "hook",
                if ptr.is_null() { "null" } else { "ok" },
            );
            return ptr;
        }
        let ptr = xmem_alloc_default(size, attributes, Some(kernel));
        xmem_trace_alloc(
            size,
            attributes,
            "nested",
            if ptr.is_null() { "null" } else { "ok" },
        );
        return ptr;
    }
    let ptr = xmem_alloc_default(size, attributes, Some(kernel));
    xmem_trace_alloc(
        size,
        attributes,
        "absent",
        if ptr.is_null() { "null" } else { "ok" },
    );
    ptr
}

/// Free guest memory through the current title's `XMemFree` hook pair when resolved and
/// the calling thread is not already inside a hook; otherwise use the default free path.
pub fn xmem_free_guest(kernel: &KernelContext, address: *mut c_void, attributes: u64) {
    if address.is_null() {
        xmem_trace_free(attributes, "null", "ignored");
        return;
    }
    if let Some((_, free_raw)) = xmem_resolve_hooks(kernel)
        && crate::error::may_invoke_guest_callback(free_raw)
    {
        if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
            {
                let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
                // SAFETY: the resolved table entry is non-zero and follows the public
                // `XMemFree(address, attributes)` Win64 hook contract.
                unsafe {
                    std::mem::transmute::<usize, XMemFreeHook>(free_raw)(address, attributes)
                };
            }
            drop(depth_guard);
            xmem_trace_free(attributes, "hook", "ok");
            return;
        }
        let freed = xmem_free_default(address, attributes);
        xmem_trace_free(attributes, "nested", if freed { "ok" } else { "ignored" });
        return;
    }
    let freed = xmem_free_default(address, attributes);
    xmem_trace_free(attributes, "absent", if freed { "ok" } else { "ignored" });
}

/// Request a guest allocation through the title's `XMemAlloc` hook pair for a committed
/// D3D12 resource.
///
/// Returns [`XMemTitleHookAllocOutcome::Absent`] without allocating when no complete hook
/// pair is resolved. At nonzero hook depth (reentrant call from inside a hook) this routes
/// to the default allocator and reports `Allocated`/`Failed` without invoking title code.
pub fn xmem_alloc_through_title_hooks(
    kernel: &KernelContext,
    size: usize,
    attributes: u64,
) -> XMemTitleHookAllocOutcome {
    let Some((alloc_raw, _)) = xmem_resolve_hooks(kernel) else {
        // No complete hook pair: the committed-resource path skips guest allocation and
        // continues with the existing host-only backing rather than reporting a failure.
        xmem_trace_alloc(size, attributes, "absent", "skipped");
        return XMemTitleHookAllocOutcome::Absent;
    };
    if !crate::error::may_invoke_guest_callback(alloc_raw) {
        xmem_trace_alloc(size, attributes, "absent", "skipped");
        return XMemTitleHookAllocOutcome::Absent;
    }
    let ptr = if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
        let ptr = {
            let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
            // SAFETY: the resolved table entry is non-zero and follows the public
            // `XMemAlloc(size, attributes) -> void*` Win64 hook contract.
            unsafe { std::mem::transmute::<usize, XMemAllocHook>(alloc_raw)(size, attributes) }
        };
        drop(depth_guard);
        xmem_trace_alloc(
            size,
            attributes,
            "hook",
            if ptr.is_null() { "null" } else { "ok" },
        );
        ptr
    } else {
        let ptr = xmem_alloc_default(size, attributes, Some(kernel));
        xmem_trace_alloc(
            size,
            attributes,
            "nested",
            if ptr.is_null() { "null" } else { "ok" },
        );
        ptr
    };
    if ptr.is_null() {
        XMemTitleHookAllocOutcome::Failed
    } else {
        XMemTitleHookAllocOutcome::Allocated(ptr as usize)
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_alloc(size: usize, attributes: u64) -> *mut c_void {
    match KernelContext::current() {
        Some(kernel) => xmem_alloc_guest(&kernel, size, attributes),
        None => {
            let ptr = xmem_alloc_default(size, attributes, None);
            xmem_trace_alloc(
                size,
                attributes,
                "no_context",
                if ptr.is_null() { "null" } else { "ok" },
            );
            ptr
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_alloc_default(size: usize, attributes: u64) -> *mut c_void {
    let kernel = KernelContext::current();
    let ptr = xmem_alloc_default(size, attributes, kernel.as_deref());
    xmem_trace_alloc(
        size,
        attributes,
        "default",
        if ptr.is_null() { "null" } else { "ok" },
    );
    ptr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_free(address: *mut c_void, attributes: u64) {
    if let Some(kernel) = KernelContext::current() {
        xmem_free_guest(&kernel, address, attributes);
        return;
    }
    if address.is_null() {
        xmem_trace_free(attributes, "no_context", "ignored");
        return;
    }
    let freed = xmem_free_default(address, attributes);
    xmem_trace_free(
        attributes,
        "no_context",
        if freed { "ok" } else { "ignored" },
    );
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_free_default(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        xmem_trace_free(attributes, "default", "ignored");
        return;
    }
    let freed = xmem_free_default(address, attributes);
    xmem_trace_free(attributes, "default", if freed { "ok" } else { "ignored" });
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_allocate_physical_pages(
    flags: u32,
    num_pages: *mut u64,
    page_numbers: *mut u64,
) -> i32 {
    let num_pages_ptr = num_pages as usize;
    let page_numbers_ptr = page_numbers as usize;
    if num_pages.is_null() || page_numbers.is_null() {
        let reason = if num_pages.is_null() {
            "null_num_pages"
        } else {
            "null_page_numbers"
        };
        xmem_trace(|| {
            format!(
                "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}) -> 0 ({reason})"
            )
        });
        return 0;
    }
    // SAFETY: `num_pages` is non-null and guest guarantees a readable `u64` count.
    let count = unsafe { *num_pages };
    let Some(total_bytes) = count.checked_mul(XMEM_PAGE_SIZE_DEFAULT as u64) else {
        xmem_trace(|| {
            format!(
                "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (size_overflow)"
            )
        });
        return 0;
    };
    if count == 0 || count > XMEM_MAX_PAGES_PER_CALL {
        xmem_trace(|| {
            format!(
                "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (invalid_count)"
            )
        });
        return 0;
    }
    let page_size = XMEM_PAGE_SIZE_DEFAULT;
    let ids: Vec<u64> = {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(end_id) = guard.next_page_id.checked_add(count) else {
            drop(guard);
            xmem_trace(|| {
                format!(
                    "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (page_id_overflow)"
                )
            });
            return 0;
        };
        let start_id = guard.next_page_id;
        guard.next_page_id = end_id;
        let ids: Vec<u64> = (0..count).map(|offset| start_id + offset).collect();
        for &id in &ids {
            guard.physical_pages.insert(id, page_size);
        }
        guard.allocated_physical_bytes = guard.allocated_physical_bytes.saturating_add(total_bytes);
        guard.update_peak();
        ids
    };
    for (index, id) in ids.iter().enumerate() {
        // SAFETY: caller guarantees `page_numbers` holds `count` writable `u64` elements.
        unsafe { *page_numbers.add(index) = *id };
    }
    // SAFETY: `num_pages` is non-null and writable per the in/out count guest contract.
    unsafe { *num_pages = count };
    xmem_trace(|| {
        format!(
            "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 1"
        )
    });
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_free_physical_pages(
    num_pages: usize,
    page_numbers: *const u64,
) -> i32 {
    let page_numbers_ptr = page_numbers as usize;
    if num_pages == 0 {
        xmem_trace(|| {
            format!(
                "XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> 1"
            )
        });
        return 1;
    }
    if page_numbers.is_null() || num_pages > XMEM_MAX_PAGES_PER_CALL as usize {
        xmem_trace(|| {
            format!(
                "XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> 0"
            )
        });
        return 0;
    }
    let ids: Vec<u64> = (0..num_pages)
        // SAFETY: caller guarantees `page_numbers` has `num_pages` readable `u64` elements.
        .map(|index| unsafe { *page_numbers.add(index) })
        .collect();
    let mut freed_count = 0usize;
    {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed_bytes = 0u64;
        for id in ids {
            if let Some(page_size) = guard.physical_pages.remove(&id) {
                freed_count += 1;
                freed_bytes = freed_bytes.saturating_add(page_size as u64);
            }
        }
        guard.allocated_physical_bytes = guard.allocated_physical_bytes.saturating_sub(freed_bytes);
    }
    let ok = i32::from(freed_count == num_pages);
    xmem_trace(|| {
        format!(
            "XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> {ok}"
        )
    });
    ok
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_map_physical_pages(
    virtual_address: *mut c_void,
    num_pages: usize,
    page_numbers: *const u64,
) -> *mut c_void {
    let va = virtual_address as usize;
    let page_numbers_ptr = page_numbers as usize;
    let trace_result = |mapped: usize| {
        xmem_trace(|| {
            format!(
                "XMemMapPhysicalPages(va={va:#x}, num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> {mapped:#x}"
            )
        });
    };
    if virtual_address.is_null() || num_pages == 0 || num_pages > XMEM_MAX_PAGES_PER_CALL as usize {
        trace_result(0);
        return std::ptr::null_mut();
    }
    let Some(total_size) = num_pages.checked_mul(XMEM_PAGE_SIZE_DEFAULT) else {
        trace_result(0);
        return std::ptr::null_mut();
    };
    let Some(end) = va.checked_add(total_size) else {
        trace_result(0);
        return std::ptr::null_mut();
    };
    let Some(ctx) = KernelContext::current() else {
        trace_result(0);
        return std::ptr::null_mut();
    };
    if page_numbers.is_null() {
        // Public contract: a NULL PageArray unmaps/decommits the range while
        // preserving the underlying reservation.
        if !ctx.virtual_free(va, total_size, MEM_DECOMMIT) {
            trace_result(0);
            return std::ptr::null_mut();
        }
        xmem_apply_mapping_ops(&[XMemMappingOp::Unmap { start: va, end }]);
        trace_result(va);
        return va as *mut c_void;
    }
    // Non-NULL PageArray: unmap existing pages first, then commit the range.
    if !ctx.virtual_free(va, total_size, MEM_DECOMMIT) {
        trace_result(0);
        return std::ptr::null_mut();
    }
    let mapped = ctx.virtual_alloc(va, total_size, MEM_COMMIT, PAGE_READWRITE);
    if mapped == 0 {
        xmem_apply_mapping_ops(&[XMemMappingOp::Unmap { start: va, end }]);
        trace_result(0);
        return std::ptr::null_mut();
    }
    xmem_apply_mapping_ops(&[XMemMappingOp::Map {
        start: mapped,
        len: total_size,
    }]);
    trace_result(mapped);
    mapped as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_map_physical_pages_scatter(
    virtual_addresses: *const *mut c_void,
    num_pages: usize,
    page_numbers: *const u64,
) -> i32 {
    let vas_ptr = virtual_addresses as usize;
    let page_numbers_ptr = page_numbers as usize;
    let trace_result = |ok: i32| {
        xmem_trace(|| {
            format!(
                "XMemMapPhysicalPagesScatter(vas={vas_ptr:#x}, num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> {ok}"
            )
        });
    };
    if virtual_addresses.is_null() || num_pages == 0 || num_pages > XMEM_MAX_PAGES_PER_CALL as usize
    {
        trace_result(0);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        trace_result(0);
        return 0;
    };
    let vas: Vec<usize> = (0..num_pages)
        // SAFETY: caller guarantees `virtual_addresses` has `num_pages` readable elements.
        .map(|index| unsafe { *virtual_addresses.add(index) } as usize)
        .collect();
    let pfns: Option<Vec<u64>> = if page_numbers.is_null() {
        None
    } else {
        Some(
            (0..num_pages)
                // SAFETY: non-null `page_numbers` has `num_pages` readable elements.
                .map(|index| unsafe { *page_numbers.add(index) })
                .collect(),
        )
    };
    let mut ops: Vec<XMemMappingOp> = Vec::with_capacity(num_pages);
    let mut failed = false;
    for (index, va) in vas.into_iter().enumerate() {
        if va == 0 {
            failed = true;
            break;
        }
        let Some(end) = va.checked_add(XMEM_PAGE_SIZE_DEFAULT) else {
            failed = true;
            break;
        };
        let unmap_only = match &pfns {
            None => true,
            Some(entries) => entries[index] == 0,
        };
        if unmap_only {
            if !ctx.virtual_free(va, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT) {
                failed = true;
                break;
            }
            ops.push(XMemMappingOp::Unmap { start: va, end });
        } else {
            // Non-zero PFN: unmap any existing page first, then commit the new mapping.
            if !ctx.virtual_free(va, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT) {
                failed = true;
                break;
            }
            let mapped = ctx.virtual_alloc(va, XMEM_PAGE_SIZE_DEFAULT, MEM_COMMIT, PAGE_READWRITE);
            if mapped == 0 {
                ops.push(XMemMappingOp::Unmap { start: va, end });
                failed = true;
                break;
            }
            ops.push(XMemMappingOp::Map {
                start: mapped,
                len: XMEM_PAGE_SIZE_DEFAULT,
            });
        }
    }
    // Apply operations recorded for every entry that succeeded before any failure so
    // tracked mappings stay consistent with the committed/decommitted kernel state.
    xmem_apply_mapping_ops(&ops);
    if failed {
        trace_result(0);
        0
    } else {
        trace_result(1);
        1
    }
}
}

fn normalize_xmem_protect(alloc_bits: u32, fl_protect: u32) -> u32 {
    if (alloc_bits & MEM_COMMIT) == 0 {
        return PAGE_NOACCESS;
    }
    let lower = fl_protect & 0xFF;
    if (lower & (0x40 | 0x80)) != 0 {
        PAGE_EXECUTE_READWRITE
    } else if (lower & 0x20) != 0 && (lower & 0x01) == 0 {
        PAGE_EXECUTE_READ
    } else if (lower & 0x10) != 0 {
        PAGE_EXECUTE
    } else if (lower & (0x04 | 0x08)) != 0 {
        PAGE_READWRITE
    } else if (lower & 0x02) != 0 {
        PAGE_READONLY
    } else if lower == PAGE_NOACCESS {
        PAGE_NOACCESS
    } else {
        PAGE_READWRITE
    }
}

fn trace_xmem_virtual_alloc(
    preferred: usize,
    dw_size: usize,
    fl_allocation_type: u32,
    xmem_flags: u64,
    fl_protect: u32,
    result: usize,
) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XMemVirtualAlloc(addr={preferred:#x}, size={dw_size:#x}, type={fl_allocation_type:#x}, flags={xmem_flags:#x}, prot={fl_protect:#x}) -> {result:#x}"
        ));
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_virtual_alloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    xmem_flags: u64,
    fl_protect: u32,
) -> *mut c_void {
    // Xbox console-specific VirtualAlloc flags; host backing uses standard Win32 reserve/commit bits.
    const MEM_GRAPHICS: u32 = 0x1000_0000;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const MEM_TITLE: u32 = 0x4000_0000;
    const MEM_4MB_PAGES: u32 = 0x8000_0000;

    let preferred = if lp_address.is_null() {
        0
    } else {
        lp_address as usize
    };
    if dw_size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        trace_xmem_virtual_alloc(
            preferred,
            dw_size,
            fl_allocation_type,
            xmem_flags,
            fl_protect,
            0,
        );
        return std::ptr::null_mut();
    }

    if (fl_allocation_type & MEM_REPLACE_PLACEHOLDER) != 0 {
        let Some(ctx) = KernelContext::current() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        };
        if lp_address.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        }
        let prot = normalize_xmem_protect(fl_allocation_type, fl_protect);
        let ptr = ctx.virtual_replace_placeholder(
            preferred,
            dw_size,
            fl_allocation_type,
            prot,
            xmem_flags,
        );
        trace_xmem_virtual_alloc(
            preferred,
            dw_size,
            fl_allocation_type,
            xmem_flags,
            fl_protect,
            ptr,
        );
        return ptr as *mut c_void;
    }

    if (fl_allocation_type & MEM_RESERVE_PLACEHOLDER) != 0 {
        if (fl_allocation_type & MEM_RESERVE) == 0 || (fl_allocation_type & MEM_COMMIT) != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        }
        let Some(ctx) = KernelContext::current() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        };
        let ptr = ctx.virtual_alloc_placeholder(preferred, dw_size, xmem_flags);
        trace_xmem_virtual_alloc(
            preferred,
            dw_size,
            fl_allocation_type,
            xmem_flags,
            fl_protect,
            ptr,
        );
        return ptr as *mut c_void;
    }

    let _console_flags =
        fl_allocation_type & (MEM_GRAPHICS | MEM_LARGE_PAGES | MEM_TITLE | MEM_4MB_PAGES);
    let raw_alloc_bits = fl_allocation_type & (MEM_RESERVE | MEM_COMMIT);
    let alloc_bits = if raw_alloc_bits == 0 {
        MEM_RESERVE | MEM_COMMIT
    } else {
        raw_alloc_bits
    };
    let prot = normalize_xmem_protect(alloc_bits, fl_protect);

    if let Some(ctx) = KernelContext::current() {
        let ptr = ctx.virtual_alloc(preferred, dw_size, alloc_bits, prot);
        if ptr != 0 {
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                ptr,
            );
            return ptr as *mut c_void;
        }
        if (alloc_bits & MEM_COMMIT) == 0 {
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        }
    }
    // Fallback to tracked XMem allocation without `XMemAlloc` trace double-logging.
    let ptr = xmem_alloc_default(dw_size, 0, None);
    trace_xmem_virtual_alloc(
        preferred,
        dw_size,
        fl_allocation_type,
        xmem_flags,
        fl_protect,
        ptr as usize,
    );
    ptr
}
}

/// Win64 `MEMORY_BASIC_INFORMATION` (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct XMemBasicInformation {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition_id: u16,
    _pad: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    memory_type: u32,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_virtual_query(
    lp_address: *const c_void,
    lp_buffer: *mut XMemBasicInformation,
    dw_length: usize,
) -> usize {
    const MEM_PRIVATE: u32 = 0x0002_0000;
    let needed = std::mem::size_of::<XMemBasicInformation>();
    if lp_buffer.is_null() || dw_length < needed {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let addr = lp_address as usize;
    let xmem_hit = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .allocs
            .iter()
            .find(|&(&b, rec)| addr >= b && addr < b.saturating_add(rec.requested_size))
            .map(|(&b, rec)| (b, b, rec.requested_size, MEM_COMMIT, PAGE_READWRITE))
    };
    let (base, alloc_base, size, state, protect) = if let Some(hit) = xmem_hit {
        hit
    } else if let Some((region_base, allocation_base, region_size, is_committed, win32_protect)) =
        KernelContext::current().and_then(|ctx| ctx.query_virtual_region(addr))
    {
        (
            region_base,
            allocation_base,
            region_size,
            if is_committed {
                MEM_COMMIT
            } else {
                MEM_RESERVE
            },
            if is_committed { win32_protect } else { 0 },
        )
    } else {
        let fallback_base = addr & !0xFFF;
        (
            fallback_base,
            fallback_base,
            XMEM_PAGE_SIZE_DEFAULT,
            MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    // SAFETY: Caller guarantees `lp_buffer` has `dw_length >= needed` writable bytes.
    unsafe {
        *lp_buffer = XMemBasicInformation {
            base_address: base,
            allocation_base: alloc_base,
            allocation_protect: PAGE_READWRITE,
            partition_id: 0,
            _pad: 0,
            region_size: size,
            state,
            protect,
            memory_type: MEM_PRIVATE,
        };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XMemVirtualQuery(addr={addr:#x}, len={dw_length:#x}) -> base={base:#x}, size={size:#x}, state={state:#x}"
        ));
    }
    set_last_error(ERROR_SUCCESS);
    needed
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_transfer_memory(flags: u32, size: usize) -> i32 {
    xmem_trace(|| format!("XMemTransferMemory(flags={flags:#x}, size={size}) -> 1"));
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_get_working_set_statistics(
    flags: u32,
    stats: *mut XMemWorkingSetStatistics,
) -> i32 {
    let stats_ptr = stats as usize;
    if stats.is_null() {
        xmem_trace(|| {
            format!("XMemGetWorkingSetStatistics(flags={flags:#x}, stats={stats_ptr:#x}) -> 0")
        });
        return 0;
    }
    let snapshot = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.allocated_physical_bytes,
            guard.allocated_virtual_bytes,
            guard.peak_allocated_bytes,
            guard.physical_pages.len() as u64,
            guard.mappings.len() as u64,
        )
    };
    // SAFETY: `stats` is non-null and guest guarantees a writable 0x78-byte buffer.
    unsafe {
        *stats = XMemWorkingSetStatistics {
            total_physical_bytes: 16u64 * 1024 * 1024 * 1024,
            allocated_physical_bytes: snapshot.0,
            allocated_virtual_bytes: snapshot.1,
            peak_allocated_bytes: snapshot.2,
            active_physical_pages: snapshot.3,
            active_mappings: snapshot.4,
            reserved_30: [0; 3],
            reserved_48: 0,
            reserved_4c: 0,
            reserved_50: [0; 5],
        };
    }
    xmem_trace(|| {
        format!("XMemGetWorkingSetStatistics(flags={flags:#x}, stats={stats_ptr:#x}) -> 1")
    });
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xmem_is_tools_mem_available() -> i32 {
    xmem_trace(|| "XMemIsToolsMemAvailable() -> 1".to_string());
    1
}
}

// ============================================================================
// `d3d12_xs.dll` — GameCore Direct3D 12 Entrypoints
// ============================================================================

#[repr(C)]
struct ID3DBlobVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_buffer_pointer: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *mut c_void),
    get_buffer_size: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> usize),
}

#[repr(C)]
struct D3DBlobObject {
    lp_vtbl: *const ID3DBlobVtbl,
    refcount: AtomicU32,
    data: Vec<u8>,
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_query_interface(
    this: *mut c_void,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is valid `D3DBlobObject`.
    unsafe {
        blob_add_ref(this);
        *ppv = this;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3DBlobObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const D3DBlobObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut D3DBlobObject)) };
        return 0;
    }
    prev - 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_get_buffer_pointer(this: *mut c_void) -> *mut c_void {
    let obj = unsafe { &mut *(this as *mut D3DBlobObject) };
    obj.data.as_mut_ptr() as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn blob_get_buffer_size(this: *mut c_void) -> usize {
    let obj = unsafe { &*(this as *const D3DBlobObject) };
    obj.data.len()
}
}

fn d3d_blob_vtbl() -> &'static ID3DBlobVtbl {
    static VTBL: std::sync::OnceLock<ID3DBlobVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = ID3DBlobVtbl {
            query_interface: blob_query_interface,
            add_ref: blob_add_ref,
            release: blob_release,
            get_buffer_pointer: blob_get_buffer_pointer,
            get_buffer_size: blob_get_buffer_size,
        };
        // SAFETY: `ID3DBlobVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_d3d12_xbox_create_device(
    _adapter: *mut c_void,
    _params: *const c_void,
    _riid: *const u8,
    ppv_device: *mut *mut c_void,
) -> i32 {
    if !ppv_device.is_null() {
        // SAFETY: non-null.
        unsafe { *ppv_device = std::ptr::null_mut() };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("D3D12XboxCreateDevice(...) -> E_NOTIMPL".to_string());
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_d3d12_configure_virtual_memory_x(_config: *const c_void) -> i32 {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("D3D12ConfigureVirtualMemoryX(...) -> S_OK".to_string());
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_d3d12_serialize_versioned_root_signature(
    root_signature: *const c_void,
    blob: *mut *mut c_void,
    error_blob: *mut *mut c_void,
) -> i32 {
    if !error_blob.is_null() {
        // SAFETY: non-null.
        unsafe { *error_blob = std::ptr::null_mut() };
    }
    if root_signature.is_null() || blob.is_null() {
        return E_INVALIDARG;
    }
    // Minimal clean-room DXBC RDEF/RTS0 container header (32 bytes)
    let mut bytes = vec![0u8; 32];
    bytes[0..4].copy_from_slice(b"DXBC");
    bytes[24..28].copy_from_slice(&32u32.to_le_bytes());
    let obj = Box::new(D3DBlobObject {
        lp_vtbl: d3d_blob_vtbl(),
        refcount: AtomicU32::new(1),
        data: bytes,
    });
    // SAFETY: `blob` is non-null.
    unsafe { *blob = Box::into_raw(obj) as *mut c_void };
    S_OK
}
}

// ============================================================================
// `xg_xs.dll` — Clean-Room Texture Layout / Swizzle Helper
// ============================================================================

const XG_RESOURCE_DIMENSION_BUFFER: u32 = 1;
const XG_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
const XG_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

const XG_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
const XG_TEXTURE_LAYOUT_XBOX_LINEAR: u32 = 0x100;
const XG_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D: u32 = 0x102;

const XG_DEFAULT_RESOURCE_ALIGNMENT: u64 = 65_536;
const XG_ROW_PITCH_ALIGNMENT: u64 = 256;
const XG_STENCIL_PLANE_ALIGNMENT: u64 = 256;
const XG_STANDARD_TILE_BYTES: u64 = 65_536;
const XG_MAX_MIP_LEVELS: usize = 15;
const XG_PACKED_TILE: u32 = u32::MAX;

const XG_PLANE_USAGE_DEFAULT: u32 = 0;
const XG_PLANE_USAGE_DEPTH: u32 = 1;
const XG_PLANE_USAGE_STENCIL: u32 = 2;

/// Public `D3D12_RESOURCE_DESC` / `XG_RESOURCE_DESC` (`#[repr(C)]`, `0x38` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XGResourceDesc {
    /// `D3D12_RESOURCE_DIMENSION` (`1` = Buffer, `2` = Texture1D, `3` = Texture2D, `4` = Texture3D).
    pub dimension: u32,
    /// Alignment padding for `u64` `alignment`.
    pub _pad0: u32,
    /// Alignment in bytes (`0` = default 64 KiB).
    pub alignment: u64,
    /// Width in texels or buffer bytes.
    pub width: u64,
    /// Height in texels.
    pub height: u32,
    /// Depth (for Texture3D) or array size (for Texture1D/Texture2D).
    pub depth_or_array_size: u16,
    /// Mip levels (`0` = full mip chain, clamped to 15).
    pub mip_levels: u16,
    /// `DXGI_FORMAT`.
    pub format: u32,
    /// `DXGI_SAMPLE_DESC.Count`.
    pub sample_count: u32,
    /// `DXGI_SAMPLE_DESC.Quality`.
    pub sample_quality: u32,
    /// `D3D12_TEXTURE_LAYOUT` (`0` = Unknown, `1` = RowMajor, `0x100` = Xbox linear, `0x101..=0x1FF` = swizzle mode).
    pub tile_mode: u32,
    /// `D3D12_RESOURCE_FLAGS` bitmask.
    pub misc_flags: u32,
}

/// Clean-room `XG_MIPLEVEL_LAYOUT` (`#[repr(C)]`, `0x70` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGMipLevelLayout {
    /// Total byte size of this mip level (across all depth slices and samples for one array slice).
    pub size_bytes: u64,
    /// Byte offset of this mip level relative to the start of its array slice.
    pub offset_bytes: u64,
    /// Byte size of one 2D slice (`pitch_bytes * padded_height_elements`).
    pub slice_2d_size_bytes: u64,
    /// Row pitch in pixels/texels.
    pub pitch_pixels: u32,
    /// Row pitch in bytes.
    pub pitch_bytes: u32,
    /// Required subresource alignment in bytes.
    pub alignment_bytes: u32,
    /// Padded width in texel/block elements.
    pub padded_width_elements: u32,
    /// Padded height in texel/block elements.
    pub padded_height_elements: u32,
    /// Padded depth (Texture3D) or array size (Texture1D/Texture2D).
    pub padded_depth_or_array_size: u32,
    /// Reserved trailing bytes (zero-initialized).
    pub _reserved: [u8; 0x40],
}

impl Default for XGMipLevelLayout {
    fn default() -> Self {
        Self {
            size_bytes: 0,
            offset_bytes: 0,
            slice_2d_size_bytes: 0,
            pitch_pixels: 0,
            pitch_bytes: 0,
            alignment_bytes: 0,
            padded_width_elements: 0,
            padded_height_elements: 0,
            padded_depth_or_array_size: 0,
            _reserved: [0u8; 0x40],
        }
    }
}

/// Clean-room `XG_PLANE_LAYOUT` (`#[repr(C)]`, `0x6C8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XGPlaneLayout {
    /// Plane usage (`0` = Default, `1` = Depth, `2` = Stencil).
    pub usage: u32,
    /// Padding.
    pub _pad0: u32,
    /// Total bytes for this plane (across all array slices and mips).
    pub size_bytes: u64,
    /// Byte stride between consecutive array slices in this plane.
    pub array_slice_stride_bytes: u64,
    /// Base byte offset of this plane from the resource base address.
    pub base_offset_bytes: u64,
    /// Base alignment requirement for this plane in bytes.
    pub base_alignment_bytes: u64,
    /// Bytes per texel/block element.
    pub bytes_per_element: u64,
    /// Reserved field (zero).
    pub _reserved: u64,
    /// Per-mip layout descriptors.
    pub mip_layout: [XGMipLevelLayout; XG_MAX_MIP_LEVELS],
}

/// Clean-room `XG_RESOURCE_LAYOUT` (`#[repr(C)]`, `0x1B38` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XGResourceLayout {
    /// Total resource size in bytes (aligned to `base_alignment_bytes`).
    pub size_bytes: u64,
    /// Base alignment in bytes.
    pub base_alignment_bytes: u64,
    /// Number of active planes.
    pub planes: u32,
    /// `D3D12_RESOURCE_DIMENSION`.
    pub dimension: u32,
    /// Per-plane layout descriptors.
    pub plane: [XGPlaneLayout; 4],
}

/// Clean-room `D3D12_PACKED_MIP_INFO` (`#[repr(C)]`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XGPackedMipInfo {
    /// Number of standard (unpacked) mip levels.
    pub num_standard_mips: u8,
    /// Number of packed tail mip levels.
    pub num_packed_mips: u8,
    /// Struct padding.
    pub _pad: [u8; 2],
    /// Number of tiles occupied by all packed mip levels.
    pub num_tiles_for_packed_mips: u32,
    /// Tile index of the first packed mip level in the resource.
    pub start_tile_index_in_overall_resource: u32,
}

/// Clean-room `D3D12_TILE_SHAPE` (`#[repr(C)]`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XGTileShape {
    /// Tile width in texels.
    pub width_in_texels: u32,
    /// Tile height in texels.
    pub height_in_texels: u32,
    /// Tile depth in texels.
    pub depth_in_texels: u32,
}

/// Clean-room `D3D12_SUBRESOURCE_TILING` (`#[repr(C)]`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XGSubresourceTiling {
    /// Subresource width in tiles (`0` for packed mip levels).
    pub width_in_tiles: u32,
    /// Subresource height in tiles (`0` for packed mip levels).
    pub height_in_tiles: u16,
    /// Subresource depth in tiles (`0` for packed mip levels).
    pub depth_in_tiles: u16,
    /// Starting tile index in the overall resource (`u32::MAX` for packed mip levels).
    pub start_tile_index_in_overall_resource: u32,
}

#[repr(C)]
struct IXGTextureAddressComputerVtbl {
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_resource_layout:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut XGResourceLayout) -> i32),
    get_resource_size_bytes: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    get_resource_base_alignment_bytes:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    get_mip_level_offset_bytes:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> u64),
    get_texel_element_offset_bytes: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, u64, u64, u32, u32) -> u64
    ),
    get_texel_coordinate: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u64,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
            *mut u32,
            *mut u32,
        ) -> i32
    ),
    copy_into_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    ),
    copy_from_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    ),
    get_resource_tiling: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut u32,
            *mut XGPackedMipInfo,
            *mut XGTileShape,
            *mut u32,
            u32,
            *mut XGSubresourceTiling,
        ) -> i32
    ),
}

const _: () = {
    assert!(std::mem::size_of::<XGResourceDesc>() == 0x38);
    assert!(std::mem::offset_of!(XGResourceDesc, dimension) == 0x00);
    assert!(std::mem::offset_of!(XGResourceDesc, alignment) == 0x08);
    assert!(std::mem::offset_of!(XGResourceDesc, width) == 0x10);
    assert!(std::mem::offset_of!(XGResourceDesc, height) == 0x18);
    assert!(std::mem::offset_of!(XGResourceDesc, depth_or_array_size) == 0x1C);
    assert!(std::mem::offset_of!(XGResourceDesc, mip_levels) == 0x1E);
    assert!(std::mem::offset_of!(XGResourceDesc, format) == 0x20);
    assert!(std::mem::offset_of!(XGResourceDesc, sample_count) == 0x24);
    assert!(std::mem::offset_of!(XGResourceDesc, sample_quality) == 0x28);
    assert!(std::mem::offset_of!(XGResourceDesc, tile_mode) == 0x2C);
    assert!(std::mem::offset_of!(XGResourceDesc, misc_flags) == 0x30);

    assert!(std::mem::size_of::<XGMipLevelLayout>() == 0x70);
    assert!(std::mem::offset_of!(XGMipLevelLayout, size_bytes) == 0x00);
    assert!(std::mem::offset_of!(XGMipLevelLayout, offset_bytes) == 0x08);
    assert!(std::mem::offset_of!(XGMipLevelLayout, slice_2d_size_bytes) == 0x10);
    assert!(std::mem::offset_of!(XGMipLevelLayout, pitch_pixels) == 0x18);
    assert!(std::mem::offset_of!(XGMipLevelLayout, pitch_bytes) == 0x1C);
    assert!(std::mem::offset_of!(XGMipLevelLayout, alignment_bytes) == 0x20);
    assert!(std::mem::offset_of!(XGMipLevelLayout, padded_width_elements) == 0x24);
    assert!(std::mem::offset_of!(XGMipLevelLayout, padded_height_elements) == 0x28);
    assert!(std::mem::offset_of!(XGMipLevelLayout, padded_depth_or_array_size) == 0x2C);
    assert!(std::mem::offset_of!(XGMipLevelLayout, _reserved) == 0x30);

    assert!(std::mem::size_of::<XGPlaneLayout>() == 0x6C8);
    assert!(std::mem::offset_of!(XGPlaneLayout, usage) == 0x00);
    assert!(std::mem::offset_of!(XGPlaneLayout, size_bytes) == 0x08);
    assert!(std::mem::offset_of!(XGPlaneLayout, array_slice_stride_bytes) == 0x10);
    assert!(std::mem::offset_of!(XGPlaneLayout, base_offset_bytes) == 0x18);
    assert!(std::mem::offset_of!(XGPlaneLayout, base_alignment_bytes) == 0x20);
    assert!(std::mem::offset_of!(XGPlaneLayout, bytes_per_element) == 0x28);
    assert!(std::mem::offset_of!(XGPlaneLayout, _reserved) == 0x30);
    assert!(std::mem::offset_of!(XGPlaneLayout, mip_layout) == 0x38);

    assert!(std::mem::size_of::<XGResourceLayout>() == 0x1B38);
    assert!(std::mem::offset_of!(XGResourceLayout, size_bytes) == 0x00);
    assert!(std::mem::offset_of!(XGResourceLayout, base_alignment_bytes) == 0x08);
    assert!(std::mem::offset_of!(XGResourceLayout, planes) == 0x10);
    assert!(std::mem::offset_of!(XGResourceLayout, dimension) == 0x14);
    assert!(std::mem::offset_of!(XGResourceLayout, plane) == 0x18);

    assert!(std::mem::size_of::<XGPackedMipInfo>() == 12);
    assert!(std::mem::size_of::<XGTileShape>() == 12);
    assert!(std::mem::size_of::<XGSubresourceTiling>() == 12);

    assert!(std::mem::size_of::<IXGTextureAddressComputerVtbl>() == 11 * 8);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, add_ref) == 0x00);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, release) == 0x08);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_resource_layout) == 0x10);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_resource_size_bytes) == 0x18);
    assert!(
        std::mem::offset_of!(
            IXGTextureAddressComputerVtbl,
            get_resource_base_alignment_bytes
        ) == 0x20
    );
    assert!(
        std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_mip_level_offset_bytes) == 0x28
    );
    assert!(
        std::mem::offset_of!(
            IXGTextureAddressComputerVtbl,
            get_texel_element_offset_bytes
        ) == 0x30
    );
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_texel_coordinate) == 0x38);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, copy_into_subresource) == 0x40);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, copy_from_subresource) == 0x48);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_resource_tiling) == 0x50);
};

#[repr(C)]
struct XGTextureComputerObject {
    lp_vtbl: *const IXGTextureAddressComputerVtbl,
    refcount: AtomicU32,
    desc: XGResourceDesc,
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut XGTextureComputerObject)) };
        return 0;
    }
    prev - 1
}
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    if align.is_power_of_two() {
        let mask = align - 1;
        val.saturating_add(mask) & !mask
    } else {
        val.div_ceil(align).saturating_mul(align)
    }
}

/// Returns `(bytes_per_element, is_4x4_block_compressed)` for a DXGI format.
fn dxgi_format_element_layout(format: u32) -> (u64, bool) {
    match format {
        1..=4 => (16, false),
        5..=8 => (12, false),
        9..=22 => (8, false),
        23..=47 | 87..=93 => (4, false),
        48..=59 | 85..=86 | 115 | 118 => (2, false),
        60..=65 => (1, false),
        70..=72 | 79..=81 => (8, true),
        73..=78 | 82..=84 | 94..=99 => (16, true),
        _ => (4, false),
    }
}

/// Returns the per-plane `(usage, bytes_per_element, is_bc)` descriptors for a DXGI format.
fn dxgi_format_planes(format: u32) -> (u32, [(u32, u64, bool); 2]) {
    match format {
        // D32_FLOAT_S8X24_UINT: plane 0 = depth (4 B/px), plane 1 = stencil (1 B/px)
        20 => (
            2,
            [
                (XG_PLANE_USAGE_DEPTH, 4, false),
                (XG_PLANE_USAGE_STENCIL, 1, false),
            ],
        ),
        // D24_UNORM_S8_UINT: plane 0 = depth (4 B/px), plane 1 = stencil (1 B/px)
        45 => (
            2,
            [
                (XG_PLANE_USAGE_DEPTH, 4, false),
                (XG_PLANE_USAGE_STENCIL, 1, false),
            ],
        ),
        // D16_UNORM_S8_UINT: plane 0 = depth (2 B/px), plane 1 = stencil (1 B/px)
        118 => (
            2,
            [
                (XG_PLANE_USAGE_DEPTH, 2, false),
                (XG_PLANE_USAGE_STENCIL, 1, false),
            ],
        ),
        _ => {
            let (bpe, is_bc) = dxgi_format_element_layout(format);
            (1, [(XG_PLANE_USAGE_DEFAULT, bpe, is_bc), (0, 0, false)])
        }
    }
}

fn xg_is_linear_layout(tile_mode: u32) -> bool {
    tile_mode == XG_TEXTURE_LAYOUT_ROW_MAJOR || tile_mode == XG_TEXTURE_LAYOUT_XBOX_LINEAR
}

struct XgNormalizedDesc {
    width: u64,
    height: u64,
    base_depth: u64,
    array_size: u64,
    samples: u64,
    mips: usize,
    is_buffer: bool,
    is_1d: bool,
    is_3d: bool,
    is_linear: bool,
    base_align: u64,
}

fn normalize_xg_desc(d: &XGResourceDesc) -> XgNormalizedDesc {
    let is_buffer = d.dimension == XG_RESOURCE_DIMENSION_BUFFER;
    let is_1d = d.dimension == XG_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = d.dimension == XG_RESOURCE_DIMENSION_TEXTURE3D;
    let base_align = if d.alignment == 0 {
        XG_DEFAULT_RESOURCE_ALIGNMENT
    } else {
        d.alignment
    };
    let width = d.width.max(1);
    let height = if is_buffer || is_1d {
        1
    } else {
        u64::from(d.height.max(1))
    };
    let depth_or_array = if is_buffer {
        1
    } else {
        u64::from(d.depth_or_array_size.max(1))
    };
    let base_depth = if is_3d { depth_or_array } else { 1 };
    let array_size = if is_3d { 1 } else { depth_or_array };
    let samples = if is_buffer {
        1
    } else {
        u64::from(d.sample_count.max(1))
    };
    let mips = if is_buffer {
        1
    } else if d.mip_levels == 0 {
        let max_dim = width.max(height).max(base_depth);
        (64 - max_dim.leading_zeros() as usize).min(XG_MAX_MIP_LEVELS)
    } else {
        usize::from(d.mip_levels).min(XG_MAX_MIP_LEVELS)
    };
    let is_linear = is_buffer || xg_is_linear_layout(d.tile_mode);

    XgNormalizedDesc {
        width,
        height,
        base_depth,
        array_size,
        samples,
        mips,
        is_buffer,
        is_1d,
        is_3d,
        is_linear,
        base_align,
    }
}

fn compute_xg_resource_layout(d: &XGResourceDesc) -> XGResourceLayout {
    let norm = normalize_xg_desc(d);
    let mut layout = XGResourceLayout {
        base_alignment_bytes: norm.base_align,
        dimension: d.dimension,
        ..XGResourceLayout::default()
    };

    if norm.is_buffer {
        let bytes = norm.width;
        let bytes_u32 = bytes.min(u32::MAX as u64) as u32;
        layout.planes = 1;
        layout.size_bytes = align_up_u64(bytes, norm.base_align);
        let p = &mut layout.plane[0];
        p.usage = XG_PLANE_USAGE_DEFAULT;
        p.size_bytes = bytes;
        p.array_slice_stride_bytes = bytes;
        p.base_offset_bytes = 0;
        p.base_alignment_bytes = norm.base_align;
        p.bytes_per_element = 1;
        p.mip_layout[0] = XGMipLevelLayout {
            size_bytes: bytes,
            offset_bytes: 0,
            slice_2d_size_bytes: bytes,
            pitch_pixels: bytes_u32,
            pitch_bytes: bytes_u32,
            alignment_bytes: 1,
            padded_width_elements: bytes_u32,
            padded_height_elements: 1,
            padded_depth_or_array_size: 1,
            _reserved: [0u8; 0x40],
        };
        return layout;
    }

    let (plane_count, plane_descs) = dxgi_format_planes(d.format);
    layout.planes = plane_count;

    let mut total_offset = 0u64;
    for (plane_idx, &(usage, bpe, is_bc)) in
        plane_descs.iter().enumerate().take(plane_count as usize)
    {
        let plane_align = if plane_idx == 0 {
            norm.base_align
        } else {
            XG_STENCIL_PLANE_ALIGNMENT
        };
        let plane_base_offset = if plane_idx == 0 {
            0
        } else {
            align_up_u64(total_offset, plane_align)
        };
        let mut mip_offset = 0u64;
        let plane_layout = &mut layout.plane[plane_idx];
        plane_layout.usage = usage;
        plane_layout.base_offset_bytes = plane_base_offset;
        plane_layout.base_alignment_bytes = plane_align;
        plane_layout.bytes_per_element = bpe;

        for mip in 0..norm.mips {
            let mw = (norm.width >> mip).max(1);
            let mh = (norm.height >> mip).max(1);
            let md = if norm.is_3d {
                (norm.base_depth >> mip).max(1)
            } else {
                1
            };
            let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
            let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
            let row_bytes = elem_w.saturating_mul(bpe);
            let pitch_bytes = if norm.is_linear {
                align_up_u64(row_bytes, XG_ROW_PITCH_ALIGNMENT)
            } else {
                row_bytes
            };
            let padded_w_elems = if bpe > 0 {
                pitch_bytes.div_ceil(bpe).max(elem_w)
            } else {
                elem_w
            };
            let pitch_pixels = if is_bc {
                padded_w_elems.saturating_mul(4)
            } else {
                padded_w_elems
            };
            let slice_2d_size_bytes = pitch_bytes.saturating_mul(elem_h);
            let mip_size_bytes = slice_2d_size_bytes
                .saturating_mul(md)
                .saturating_mul(norm.samples);
            let mip_align = if norm.is_linear {
                XG_ROW_PITCH_ALIGNMENT as u32
            } else {
                bpe.max(1).min(u32::MAX as u64) as u32
            };

            plane_layout.mip_layout[mip] = XGMipLevelLayout {
                size_bytes: mip_size_bytes,
                offset_bytes: mip_offset,
                slice_2d_size_bytes,
                pitch_pixels: pitch_pixels.min(u32::MAX as u64) as u32,
                pitch_bytes: pitch_bytes.min(u32::MAX as u64) as u32,
                alignment_bytes: mip_align,
                padded_width_elements: padded_w_elems.min(u32::MAX as u64) as u32,
                padded_height_elements: elem_h.min(u32::MAX as u64) as u32,
                padded_depth_or_array_size: if norm.is_3d { md } else { norm.array_size }
                    .min(u32::MAX as u64) as u32,
                _reserved: [0u8; 0x40],
            };
            mip_offset = mip_offset.saturating_add(mip_size_bytes);
        }

        plane_layout.array_slice_stride_bytes = mip_offset;
        plane_layout.size_bytes = mip_offset.saturating_mul(norm.array_size);
        total_offset = plane_base_offset.saturating_add(plane_layout.size_bytes);
    }

    layout.size_bytes = align_up_u64(total_offset, norm.base_align);
    layout
}

fn xg_standard_tile_shape_elements(norm: &XgNormalizedDesc, bpe: u64) -> (u64, u64, u64) {
    let bpe = bpe.max(1);
    let elems_per_tile = (XG_STANDARD_TILE_BYTES / bpe).max(1);
    if norm.is_buffer || norm.is_1d {
        return (elems_per_tile, 1, 1);
    }
    if norm.is_3d {
        return match bpe {
            1 => (64, 32, 32),
            2 => (32, 32, 32),
            4 => (32, 32, 16),
            8 => (32, 16, 16),
            12 | 16 => (16, 16, 16),
            _ => {
                let log2 = elems_per_tile.ilog2();
                let x_bits = (log2 + 2) / 3;
                let y_bits = (log2 + 1) / 3;
                let z_bits = log2 - x_bits - y_bits;
                (1u64 << x_bits, 1u64 << y_bits, 1u64 << z_bits)
            }
        };
    }
    match bpe {
        1 => (256, 256, 1),
        2 => (256, 128, 1),
        4 => (128, 128, 1),
        8 => (128, 64, 1),
        12 | 16 => (64, 64, 1),
        _ => {
            let log2 = elems_per_tile.ilog2();
            let x_bits = log2.div_ceil(2);
            let y_bits = log2 / 2;
            (1u64 << x_bits, 1u64 << y_bits, 1)
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_layout(
    this: *mut c_void,
    layout_out: *mut XGResourceLayout,
) -> i32 {
    if this.is_null() || layout_out.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let layout = compute_xg_resource_layout(&obj.desc);
    // SAFETY: `layout_out` is verified non-null and caller provides writable `XGResourceLayout`.
    unsafe { std::ptr::write_unaligned(layout_out, layout) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_size_bytes(this: *mut c_void) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    compute_xg_resource_layout(&obj.desc).size_bytes
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_base_alignment_bytes(this: *mut c_void) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    normalize_xg_desc(&obj.desc).base_align
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_mip_level_offset_bytes(
    this: *mut c_void,
    plane: u32,
    mip: u32,
) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let norm = normalize_xg_desc(&obj.desc);
    let layout = compute_xg_resource_layout(&obj.desc);
    if plane >= layout.planes || (mip as usize) >= norm.mips {
        return 0;
    }
    let pl = &layout.plane[plane as usize];
    pl.base_offset_bytes
        .saturating_add(pl.mip_layout[mip as usize].offset_bytes)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_texel_element_offset_bytes(
    this: *mut c_void,
    plane: u32,
    mip: u32,
    x: u64,
    y: u64,
    z: u32,
    sample: u32,
) -> u64 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let layout = compute_xg_resource_layout(d);
    if plane >= layout.planes || (mip as usize) >= norm.mips {
        return 0;
    }
    let pl = &layout.plane[plane as usize];
    let ml = &pl.mip_layout[mip as usize];
    if norm.is_buffer {
        return pl.base_offset_bytes.saturating_add(x);
    }
    let (_, plane_descs) = dxgi_format_planes(d.format);
    let (_, bpe, is_bc) = plane_descs[plane as usize];
    let ex = if is_bc { x / 4 } else { x };
    let ey = if is_bc { y / 4 } else { y };
    let md = if norm.is_3d {
        (norm.base_depth >> mip).max(1)
    } else {
        1
    };
    let slice_base = if norm.is_3d {
        u64::from(z).saturating_mul(ml.slice_2d_size_bytes)
    } else {
        u64::from(z).saturating_mul(pl.array_slice_stride_bytes)
    };
    let sample_stride = ml.slice_2d_size_bytes.saturating_mul(md);
    pl.base_offset_bytes
        .saturating_add(slice_base)
        .saturating_add(ml.offset_bytes)
        .saturating_add(u64::from(sample).saturating_mul(sample_stride))
        .saturating_add(ey.saturating_mul(u64::from(ml.pitch_bytes)))
        .saturating_add(ex.saturating_mul(bpe))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_texel_coordinate(
    this: *mut c_void,
    offset: u64,
    plane: *mut u32,
    mip: *mut u32,
    x: *mut u64,
    y: *mut u64,
    z: *mut u32,
    sample: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let layout = compute_xg_resource_layout(d);
    let (_, plane_descs) = dxgi_format_planes(d.format);

    let mut found_plane = None;
    for p_idx in 0..(layout.planes as usize) {
        let pl = &layout.plane[p_idx];
        let end = pl.base_offset_bytes.saturating_add(pl.size_bytes);
        if offset >= pl.base_offset_bytes && offset < end {
            found_plane = Some(p_idx);
            break;
        }
    }
    let Some(p_idx) = found_plane else {
        return E_INVALIDARG;
    };
    let pl = &layout.plane[p_idx];
    let rel_plane = offset - pl.base_offset_bytes;

    if norm.is_buffer {
        unsafe {
            if !plane.is_null() {
                std::ptr::write_unaligned(plane, 0);
            }
            if !mip.is_null() {
                std::ptr::write_unaligned(mip, 0);
            }
            if !x.is_null() {
                std::ptr::write_unaligned(x, rel_plane);
            }
            if !y.is_null() {
                std::ptr::write_unaligned(y, 0);
            }
            if !z.is_null() {
                std::ptr::write_unaligned(z, 0);
            }
            if !sample.is_null() {
                std::ptr::write_unaligned(sample, 0);
            }
        }
        return S_OK;
    }

    let array_slice = if norm.is_3d || pl.array_slice_stride_bytes == 0 {
        0u64
    } else {
        rel_plane / pl.array_slice_stride_bytes
    };
    let rel_slice = if norm.is_3d || pl.array_slice_stride_bytes == 0 {
        rel_plane
    } else {
        rel_plane % pl.array_slice_stride_bytes
    };

    let mut found_mip = None;
    for m_idx in 0..norm.mips {
        let ml = &pl.mip_layout[m_idx];
        let end = ml.offset_bytes.saturating_add(ml.size_bytes);
        if rel_slice >= ml.offset_bytes && rel_slice < end {
            found_mip = Some(m_idx);
            break;
        }
    }
    let Some(m_idx) = found_mip else {
        return E_INVALIDARG;
    };
    let ml = &pl.mip_layout[m_idx];
    let (_, bpe, is_bc) = plane_descs[p_idx];
    let md = if norm.is_3d {
        (norm.base_depth >> m_idx).max(1)
    } else {
        1
    };
    let sample_stride = ml.slice_2d_size_bytes.saturating_mul(md);
    let pitch = u64::from(ml.pitch_bytes);
    if sample_stride == 0 || pitch == 0 || bpe == 0 || ml.slice_2d_size_bytes == 0 {
        return E_INVALIDARG;
    }
    let rel_mip = rel_slice - ml.offset_bytes;
    let sample_idx = rel_mip / sample_stride;
    let rel_sample = rel_mip % sample_stride;
    let depth_idx = rel_sample / ml.slice_2d_size_bytes;
    let rel_2d = rel_sample % ml.slice_2d_size_bytes;
    let ey = rel_2d / pitch;
    let ex = (rel_2d % pitch) / bpe;
    let out_z = if norm.is_3d { depth_idx } else { array_slice };
    let out_x = if is_bc { ex * 4 } else { ex };
    let out_y = if is_bc { ey * 4 } else { ey };

    unsafe {
        if !plane.is_null() {
            std::ptr::write_unaligned(plane, p_idx as u32);
        }
        if !mip.is_null() {
            std::ptr::write_unaligned(mip, m_idx as u32);
        }
        if !x.is_null() {
            std::ptr::write_unaligned(x, out_x);
        }
        if !y.is_null() {
            std::ptr::write_unaligned(y, out_y);
        }
        if !z.is_null() {
            std::ptr::write_unaligned(z, out_z.min(u32::MAX as u64) as u32);
        }
        if !sample.is_null() {
            std::ptr::write_unaligned(sample, sample_idx.min(u32::MAX as u64) as u32);
        }
    }
    S_OK
}
}

unsafe fn xg_copy_subresource_impl(
    this: *mut c_void,
    base_address: *mut u8,
    plane: u32,
    subresource: u32,
    cpu_data: *mut u8,
    cpu_row_pitch: u32,
    cpu_slice_pitch: u32,
    into_resource: bool,
) -> i32 {
    if this.is_null() || base_address.is_null() || cpu_data.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let layout = compute_xg_resource_layout(d);

    if norm.is_buffer {
        if plane != 0 || subresource != 0 {
            return E_INVALIDARG;
        }
        let Ok(len) = usize::try_from(norm.width) else {
            return E_INVALIDARG;
        };
        if len > isize::MAX as usize {
            return E_INVALIDARG;
        }
        // SAFETY: caller provides valid readable/writable `base_address` and `cpu_data` for `len` bytes.
        unsafe {
            if into_resource {
                std::ptr::copy(cpu_data as *const u8, base_address, len);
            } else {
                std::ptr::copy(base_address as *const u8, cpu_data, len);
            }
        }
        return S_OK;
    }

    if plane >= layout.planes {
        return E_INVALIDARG;
    }
    let Some(total_subresources) = (norm.mips as u64).checked_mul(norm.array_size) else {
        return E_INVALIDARG;
    };
    if u64::from(subresource) >= total_subresources {
        return E_INVALIDARG;
    }
    let mips_u32 = norm.mips as u32;
    let mip = (subresource % mips_u32) as usize;
    let array_slice = u64::from(subresource / mips_u32);

    let pl = &layout.plane[plane as usize];
    let ml = &pl.mip_layout[mip];
    let (_, plane_descs) = dxgi_format_planes(d.format);
    let (_, bpe, is_bc) = plane_descs[plane as usize];

    let mw = (norm.width >> mip).max(1);
    let mh = (norm.height >> mip).max(1);
    let mip_depth = if norm.is_3d {
        (norm.base_depth >> mip).max(1)
    } else {
        1
    };
    let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
    let elem_h = if is_bc { mh.div_ceil(4) } else { mh };

    let Some(row_bytes) = elem_w.checked_mul(bpe) else {
        return E_INVALIDARG;
    };
    let Ok(row_bytes_usize) = usize::try_from(row_bytes) else {
        return E_INVALIDARG;
    };
    let res_pitch = u64::from(ml.pitch_bytes);
    if res_pitch < row_bytes {
        return E_INVALIDARG;
    }

    let eff_row_pitch = if cpu_row_pitch == 0 && elem_h == 1 {
        row_bytes
    } else {
        u64::from(cpu_row_pitch)
    };
    if eff_row_pitch < row_bytes {
        return E_INVALIDARG;
    }
    let Some(min_slice_pitch) = eff_row_pitch.checked_mul(elem_h) else {
        return E_INVALIDARG;
    };
    let eff_slice_pitch = if cpu_slice_pitch == 0 && mip_depth == 1 {
        min_slice_pitch
    } else {
        u64::from(cpu_slice_pitch)
    };
    if mip_depth > 1 && eff_slice_pitch < min_slice_pitch {
        return E_INVALIDARG;
    }

    let Some(slice_offset) = array_slice.checked_mul(pl.array_slice_stride_bytes) else {
        return E_INVALIDARG;
    };
    let Some(subres_base) = pl
        .base_offset_bytes
        .checked_add(slice_offset)
        .and_then(|v| v.checked_add(ml.offset_bytes))
    else {
        return E_INVALIDARG;
    };
    let Some(last_res_end) = (mip_depth - 1)
        .checked_mul(ml.slice_2d_size_bytes)
        .and_then(|v| v.checked_add((elem_h - 1).checked_mul(res_pitch)?))
        .and_then(|v| v.checked_add(row_bytes))
        .and_then(|v| subres_base.checked_add(v))
    else {
        return E_INVALIDARG;
    };
    if last_res_end > layout.size_bytes || last_res_end > isize::MAX as u64 {
        return E_INVALIDARG;
    }
    let Some(last_cpu_end) = (mip_depth - 1)
        .checked_mul(eff_slice_pitch)
        .and_then(|v| v.checked_add((elem_h - 1).checked_mul(eff_row_pitch)?))
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return E_INVALIDARG;
    };
    if last_cpu_end > isize::MAX as u64 {
        return E_INVALIDARG;
    }

    for z in 0..mip_depth {
        let res_slice_off = subres_base + z * ml.slice_2d_size_bytes;
        let cpu_slice_off = z * eff_slice_pitch;
        for y in 0..elem_h {
            let res_off = (res_slice_off + y * res_pitch) as usize;
            let cpu_off = (cpu_slice_off + y * eff_row_pitch) as usize;
            // SAFETY: offsets and `row_bytes_usize` were checked against `layout.size_bytes` and `isize::MAX`.
            unsafe {
                if into_resource {
                    std::ptr::copy(
                        cpu_data.add(cpu_off) as *const u8,
                        base_address.add(res_off),
                        row_bytes_usize,
                    );
                } else {
                    std::ptr::copy(
                        base_address.add(res_off) as *const u8,
                        cpu_data.add(cpu_off),
                        row_bytes_usize,
                    );
                }
            }
        }
    }
    S_OK
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_copy_into_subresource(
    this: *mut c_void,
    base_address: *mut c_void,
    plane: u32,
    subresource: u32,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_slice_pitch: u32,
) -> i32 {
    unsafe {
        xg_copy_subresource_impl(
            this,
            base_address as *mut u8,
            plane,
            subresource,
            src_data as *mut u8,
            src_row_pitch,
            src_slice_pitch,
            true,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_copy_from_subresource(
    this: *mut c_void,
    dst_data: *mut c_void,
    plane: u32,
    subresource: u32,
    base_address: *const c_void,
    dst_row_pitch: u32,
    dst_slice_pitch: u32,
) -> i32 {
    unsafe {
        xg_copy_subresource_impl(
            this,
            base_address as *mut u8,
            plane,
            subresource,
            dst_data as *mut u8,
            dst_row_pitch,
            dst_slice_pitch,
            false,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xg_get_resource_tiling(
    this: *mut c_void,
    num_tiles_for_entire_resource: *mut u32,
    packed_mip_desc: *mut XGPackedMipInfo,
    standard_tile_shape: *mut XGTileShape,
    num_subresource_tilings: *mut u32,
    first_subresource_tiling_to_get: u32,
    subresource_tilings: *mut XGSubresourceTiling,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XGTextureComputerObject) };
    let d = &obj.desc;
    let norm = normalize_xg_desc(d);
    let (_, bpe, is_bc) = dxgi_format_planes(d.format).1[0];
    let bpe = if norm.is_buffer { 1 } else { bpe.max(1) };

    let (tw_elem, th_elem, td_elem) = xg_standard_tile_shape_elements(&norm, bpe);
    let tile_shape = XGTileShape {
        width_in_texels: if is_bc {
            tw_elem.saturating_mul(4)
        } else {
            tw_elem
        }
        .min(u32::MAX as u64) as u32,
        height_in_texels: if is_bc {
            th_elem.saturating_mul(4)
        } else {
            th_elem
        }
        .min(u32::MAX as u64) as u32,
        depth_in_texels: td_elem.min(u32::MAX as u64) as u32,
    };

    let (total_tiles, packed_info, tilings) = if norm.is_buffer {
        let tiles = norm
            .width
            .div_ceil(XG_STANDARD_TILE_BYTES)
            .min(u32::MAX as u64) as u32;
        (
            tiles,
            XGPackedMipInfo {
                num_standard_mips: 1,
                num_packed_mips: 0,
                _pad: [0; 2],
                num_tiles_for_packed_mips: 0,
                start_tile_index_in_overall_resource: tiles,
            },
            vec![XGSubresourceTiling {
                width_in_tiles: tiles,
                height_in_tiles: 1,
                depth_in_tiles: 1,
                start_tile_index_in_overall_resource: 0,
            }],
        )
    } else {
        let mut num_standard_mips = 0usize;
        for mip in 0..norm.mips {
            let mw = (norm.width >> mip).max(1);
            let mh = (norm.height >> mip).max(1);
            let md = if norm.is_3d {
                (norm.base_depth >> mip).max(1)
            } else {
                1
            };
            let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
            let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
            if elem_w >= tw_elem && elem_h >= th_elem && md >= td_elem {
                num_standard_mips += 1;
            } else {
                break;
            }
        }
        let num_packed_mips = norm.mips - num_standard_mips;
        let mut packed_bytes_per_slice = 0u64;
        for mip in num_standard_mips..norm.mips {
            let mw = (norm.width >> mip).max(1);
            let mh = (norm.height >> mip).max(1);
            let md = if norm.is_3d {
                (norm.base_depth >> mip).max(1)
            } else {
                1
            };
            let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
            let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
            let mip_bytes = elem_w
                .saturating_mul(elem_h)
                .saturating_mul(md)
                .saturating_mul(bpe)
                .saturating_mul(norm.samples);
            packed_bytes_per_slice = packed_bytes_per_slice.saturating_add(mip_bytes);
        }
        let packed_tiles_per_slice = if num_packed_mips > 0 {
            packed_bytes_per_slice
                .div_ceil(XG_STANDARD_TILE_BYTES)
                .max(1)
        } else {
            0
        };

        let mut tilings = Vec::with_capacity(norm.mips.saturating_mul(norm.array_size as usize));
        let mut running_tiles = 0u64;
        let mut first_packed_tile = 0u64;
        for slice in 0..norm.array_size {
            for mip in 0..num_standard_mips {
                let mw = (norm.width >> mip).max(1);
                let mh = (norm.height >> mip).max(1);
                let md = if norm.is_3d {
                    (norm.base_depth >> mip).max(1)
                } else {
                    1
                };
                let elem_w = if is_bc { mw.div_ceil(4) } else { mw };
                let elem_h = if is_bc { mh.div_ceil(4) } else { mh };
                let wt = elem_w.div_ceil(tw_elem);
                let ht = elem_h.div_ceil(th_elem);
                let dt = md.div_ceil(td_elem);
                let mip_tiles = wt.saturating_mul(ht).saturating_mul(dt);
                tilings.push(XGSubresourceTiling {
                    width_in_tiles: wt.min(u32::MAX as u64) as u32,
                    height_in_tiles: ht.min(u16::MAX as u64) as u16,
                    depth_in_tiles: dt.min(u16::MAX as u64) as u16,
                    start_tile_index_in_overall_resource: running_tiles.min(u32::MAX as u64) as u32,
                });
                running_tiles = running_tiles.saturating_add(mip_tiles);
            }
            if slice == 0 {
                first_packed_tile = running_tiles;
            }
            for _ in num_standard_mips..norm.mips {
                tilings.push(XGSubresourceTiling {
                    width_in_tiles: 0,
                    height_in_tiles: 0,
                    depth_in_tiles: 0,
                    start_tile_index_in_overall_resource: XG_PACKED_TILE,
                });
            }
            running_tiles = running_tiles.saturating_add(packed_tiles_per_slice);
        }
        let packed_info = XGPackedMipInfo {
            num_standard_mips: num_standard_mips.min(u8::MAX as usize) as u8,
            num_packed_mips: num_packed_mips.min(u8::MAX as usize) as u8,
            _pad: [0; 2],
            num_tiles_for_packed_mips: packed_tiles_per_slice
                .saturating_mul(norm.array_size)
                .min(u32::MAX as u64) as u32,
            start_tile_index_in_overall_resource: first_packed_tile.min(u32::MAX as u64) as u32,
        };
        (
            running_tiles.min(u32::MAX as u64) as u32,
            packed_info,
            tilings,
        )
    };

    // SAFETY: each optional out-pointer is checked non-null before writing.
    unsafe {
        if !num_tiles_for_entire_resource.is_null() {
            std::ptr::write_unaligned(num_tiles_for_entire_resource, total_tiles);
        }
        if !packed_mip_desc.is_null() {
            std::ptr::write_unaligned(packed_mip_desc, packed_info);
        }
        if !standard_tile_shape.is_null() {
            std::ptr::write_unaligned(standard_tile_shape, tile_shape);
        }
        if !num_subresource_tilings.is_null() {
            let total_sr = tilings.len() as u32;
            let capacity = std::ptr::read_unaligned(num_subresource_tilings);
            if first_subresource_tiling_to_get >= total_sr {
                std::ptr::write_unaligned(num_subresource_tilings, 0);
            } else {
                let available = total_sr - first_subresource_tiling_to_get;
                if subresource_tilings.is_null() {
                    std::ptr::write_unaligned(num_subresource_tilings, available);
                } else {
                    let count = capacity.min(available);
                    for i in 0..count {
                        let idx = (first_subresource_tiling_to_get + i) as usize;
                        std::ptr::write_unaligned(subresource_tilings.add(i as usize), tilings[idx]);
                    }
                    std::ptr::write_unaligned(num_subresource_tilings, count);
                }
            }
        }
    }
    S_OK
}
}

fn xg_computer_vtbl() -> &'static IXGTextureAddressComputerVtbl {
    static VTBL: std::sync::OnceLock<IXGTextureAddressComputerVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXGTextureAddressComputerVtbl {
            add_ref: xg_add_ref,
            release: xg_release,
            get_resource_layout: xg_get_resource_layout,
            get_resource_size_bytes: xg_get_resource_size_bytes,
            get_resource_base_alignment_bytes: xg_get_resource_base_alignment_bytes,
            get_mip_level_offset_bytes: xg_get_mip_level_offset_bytes,
            get_texel_element_offset_bytes: xg_get_texel_element_offset_bytes,
            get_texel_coordinate: xg_get_texel_coordinate,
            copy_into_subresource: xg_copy_into_subresource,
            copy_from_subresource: xg_copy_from_subresource,
            get_resource_tiling: xg_get_resource_tiling,
        };
        // SAFETY: `IXGTextureAddressComputerVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xg_create_texture_computer(
    desc: *const XGResourceDesc,
    computer: *mut *mut c_void,
) -> i32 {
    if desc.is_null() || computer.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is verified non-null; use `read_unaligned` for guest pointers.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    let obj = Box::new(XGTextureComputerObject {
        lp_vtbl: xg_computer_vtbl(),
        refcount: AtomicU32::new(1),
        desc: d,
    });
    // SAFETY: `computer` is non-null.
    unsafe { std::ptr::write_unaligned(computer, Box::into_raw(obj) as *mut c_void) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_xg_suggest_swizzle_mode(
    desc: *const XGResourceDesc,
    flags: u32,
    suggested_layout: *mut u32,
) -> i32 {
    if desc.is_null() || suggested_layout.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` and `suggested_layout` are verified non-null.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    let layout = if d.dimension == XG_RESOURCE_DIMENSION_BUFFER
        || d.dimension == XG_RESOURCE_DIMENSION_TEXTURE1D
        || xg_is_linear_layout(d.tile_mode)
        || (flags & 1) != 0
        || d.width <= 1
        || d.height <= 1
    {
        XG_TEXTURE_LAYOUT_XBOX_LINEAR
    } else {
        XG_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D
    };
    // SAFETY: `suggested_layout` is verified non-null.
    unsafe { std::ptr::write_unaligned(suggested_layout, layout) };
    S_OK
}
}

/// Register all Xbox GameCore HLE exports (`xcrdapi`, `gameinput`, `xmem`, `d3d12_xs`, `xg_xs`).
pub fn register_gamecore_exports(registry: &mut ExportRegistry) {
    // xcrdapi.dll -> DirectStorage HLE (Xbox IDStorageFactoryX* default)
    registry.register_fn(
        "xcrdapi",
        "DStorageGetFactory",
        crate::dstorage::win64_xcrdapi_dstorage_get_factory as *const () as usize,
    );

    // gameinput.dll -> named + Ordinal(#1)
    let gi_addr = win64_game_input_create as *const () as usize;
    registry.register_fn("gameinput", "GameInputCreate", gi_addr);
    registry.register_ordinal("gameinput", 1, gi_addr);

    // xmem.dll
    let xmem_fns: [(&str, usize); 13] = [
        ("XMemAlloc", win64_xmem_alloc as *const () as usize),
        (
            "XMemAllocDefault",
            win64_xmem_alloc_default as *const () as usize,
        ),
        ("XMemFree", win64_xmem_free as *const () as usize),
        (
            "XMemFreeDefault",
            win64_xmem_free_default as *const () as usize,
        ),
        (
            "XMemAllocatePhysicalPages",
            win64_xmem_allocate_physical_pages as *const () as usize,
        ),
        (
            "XMemFreePhysicalPages",
            win64_xmem_free_physical_pages as *const () as usize,
        ),
        (
            "XMemMapPhysicalPages",
            win64_xmem_map_physical_pages as *const () as usize,
        ),
        (
            "XMemMapPhysicalPagesScatter",
            win64_xmem_map_physical_pages_scatter as *const () as usize,
        ),
        (
            "XMemVirtualAlloc",
            win64_xmem_virtual_alloc as *const () as usize,
        ),
        (
            "XMemVirtualQuery",
            win64_xmem_virtual_query as *const () as usize,
        ),
        (
            "XMemTransferMemory",
            win64_xmem_transfer_memory as *const () as usize,
        ),
        (
            "XMemGetWorkingSetStatistics",
            win64_xmem_get_working_set_statistics as *const () as usize,
        ),
        (
            "XMemIsToolsMemAvailable",
            win64_xmem_is_tools_mem_available as *const () as usize,
        ),
    ];
    for (name, addr) in xmem_fns {
        registry.register_fn("xmem", name, addr);
    }

    // d3d12_xs.dll
    registry.register_fn(
        "d3d12_xs",
        "D3D12XboxCreateDevice",
        win64_d3d12_xbox_create_device as *const () as usize,
    );
    registry.register_fn(
        "d3d12_xs",
        "D3D12ConfigureVirtualMemoryX",
        win64_d3d12_configure_virtual_memory_x as *const () as usize,
    );
    registry.register_fn(
        "d3d12_xs",
        "D3D12SerializeVersionedRootSignature",
        win64_d3d12_serialize_versioned_root_signature as *const () as usize,
    );

    // xg_xs.dll
    registry.register_fn(
        "xg_xs",
        "XGCreateTextureComputer",
        win64_xg_create_texture_computer as *const () as usize,
    );
    registry.register_fn(
        "xg_xs",
        "XGSuggestSwizzleMode",
        win64_xg_suggest_swizzle_mode as *const () as usize,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    nyxia_guest_fn! {
    extern "win64" fn never_invoked_cb() {
            panic!("headless IGameInput callback registration must never invoke guest callbacks");
        }
    }

    unsafe fn create_gi() -> (*mut c_void, &'static IGameInputVtbl) {
        let mut gi_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { win64_game_input_create(&mut gi_ptr) }, S_OK);
        assert!(!gi_ptr.is_null());
        let vtbl = unsafe { &**(gi_ptr as *const *const IGameInputVtbl) };
        (gi_ptr, vtbl)
    }

    #[test]
    fn game_input_registers_all_four_callbacks_with_monotonic_nonzero_tokens() {
        let cb = never_invoked_cb as *const () as usize;
        unsafe {
            let (gi, vtbl) = create_gi();

            let mut t_reading = 0u64;
            let mut t_device = 0u64;
            let mut t_sysbtn = 0u64;
            let mut t_kbd = 0u64;

            assert_eq!(
                (vtbl.register_reading_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0x0008_0000,
                    0.0,
                    std::ptr::null_mut(),
                    cb,
                    &mut t_reading,
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_device_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0x0008_0000,
                    1,
                    0,
                    std::ptr::null_mut(),
                    cb,
                    &mut t_device,
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_system_button_callback)(
                    gi,
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null_mut(),
                    cb,
                    &mut t_sysbtn,
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_keyboard_layout_callback)(
                    gi,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    cb,
                    &mut t_kbd,
                ),
                S_OK
            );

            assert!(t_reading > 0);
            assert!(t_device > t_reading);
            assert!(t_sysbtn > t_device);
            assert!(t_kbd > t_sysbtn);

            assert_eq!((vtbl.release)(gi), 0);
        }
    }

    #[test]
    fn game_input_allows_null_callback_token_out_pointer() {
        let cb = never_invoked_cb as *const () as usize;
        unsafe {
            let (gi, vtbl) = create_gi();

            assert_eq!(
                (vtbl.register_reading_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    0.0,
                    std::ptr::null_mut(),
                    cb,
                    std::ptr::null_mut(),
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_device_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                    cb,
                    std::ptr::null_mut(),
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_system_button_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    cb,
                    std::ptr::null_mut(),
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_keyboard_layout_callback)(
                    gi,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    cb,
                    std::ptr::null_mut(),
                ),
                S_OK
            );

            // Subsequent registration with an out-pointer must continue monotonically.
            let mut next_tok = 0u64;
            assert_eq!(
                (vtbl.register_reading_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    0.0,
                    std::ptr::null_mut(),
                    cb,
                    &mut next_tok,
                ),
                S_OK
            );
            assert_eq!(next_tok, 5);

            assert_eq!((vtbl.release)(gi), 0);
        }
    }

    #[test]
    fn game_input_rejects_null_this_or_callback_and_zeroes_token() {
        let cb = never_invoked_cb as *const () as usize;
        let sentinel = 0x1234_5678u64;

        unsafe {
            let (gi, vtbl) = create_gi();

            for (this, func) in [
                (std::ptr::null_mut(), cb),
                (gi, 0),
                (std::ptr::null_mut(), 0),
            ] {
                let mut tok = sentinel;
                assert_eq!(
                    (vtbl.register_reading_callback)(
                        this,
                        std::ptr::null_mut(),
                        0,
                        0.0,
                        std::ptr::null_mut(),
                        func,
                        &mut tok,
                    ),
                    E_INVALIDARG
                );
                assert_eq!(tok, 0);

                let mut tok = sentinel;
                assert_eq!(
                    (vtbl.register_device_callback)(
                        this,
                        std::ptr::null_mut(),
                        0,
                        0,
                        0,
                        std::ptr::null_mut(),
                        func,
                        &mut tok,
                    ),
                    E_INVALIDARG
                );
                assert_eq!(tok, 0);

                let mut tok = sentinel;
                assert_eq!(
                    (vtbl.register_system_button_callback)(
                        this,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                        func,
                        &mut tok,
                    ),
                    E_INVALIDARG
                );
                assert_eq!(tok, 0);

                let mut tok = sentinel;
                assert_eq!(
                    (vtbl.register_keyboard_layout_callback)(
                        this,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        func,
                        &mut tok,
                    ),
                    E_INVALIDARG
                );
                assert_eq!(tok, 0);
            }

            // Null out-pointer with invalid args still returns E_INVALIDARG safely.
            assert_eq!(
                (vtbl.register_reading_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    0.0,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                ),
                E_INVALIDARG
            );

            assert_eq!((vtbl.release)(gi), 0);
        }
    }

    #[test]
    fn game_input_stop_and_single_shot_unregister_lifecycle() {
        let cb = never_invoked_cb as *const () as usize;
        unsafe {
            let (gi, vtbl) = create_gi();

            let mut tok1 = 0u64;
            let mut tok2 = 0u64;
            assert_eq!(
                (vtbl.register_reading_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    0.0,
                    std::ptr::null_mut(),
                    cb,
                    &mut tok1,
                ),
                S_OK
            );
            assert_eq!(
                (vtbl.register_device_callback)(
                    gi,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                    cb,
                    &mut tok2,
                ),
                S_OK
            );

            // StopCallback is safe for null this, 0, unknown token, and registered tokens.
            (vtbl.stop_callback)(std::ptr::null_mut(), tok1);
            (vtbl.stop_callback)(gi, 0);
            (vtbl.stop_callback)(gi, 999);
            (vtbl.stop_callback)(gi, tok1);

            // UnregisterCallback rejects 0, null this, and unknown tokens.
            assert!(!(vtbl.unregister_callback)(gi, 0, 0));
            assert!(!(vtbl.unregister_callback)(std::ptr::null_mut(), tok1, 0));
            assert!(!(vtbl.unregister_callback)(gi, 999, 0));

            // Registered token unregisters exactly once.
            assert!((vtbl.unregister_callback)(gi, tok1, 0));
            assert!(!(vtbl.unregister_callback)(gi, tok1, 0));

            // Independent token remains registered until unregistered once.
            (vtbl.stop_callback)(gi, tok2);
            assert!((vtbl.unregister_callback)(gi, tok2, 0));
            assert!(!(vtbl.unregister_callback)(gi, tok2, 0));

            assert_eq!((vtbl.release)(gi), 0);
        }
    }

    #[test]
    fn game_input_callback_token_skips_zero_and_active_tokens_on_wrap() {
        let obj = GameInputObject {
            lp_vtbl: game_input_vtbl(),
            refcount: AtomicU32::new(1),
            focus_policy: AtomicU32::new(0),
            next_callback_token: AtomicU64::new(u64::MAX),
            registered_tokens: Mutex::new(HashSet::from([1])),
        };

        assert_eq!(obj.register_callback_token(), u64::MAX);
        // Wraparound hits 0 (skipped) and 1 (already active, skipped), returning 2.
        assert_eq!(obj.register_callback_token(), 2);
        assert_eq!(obj.register_callback_token(), 3);
    }

    #[test]
    fn xmem_remove_mappings_in_range_handles_all_overlap_shapes() {
        // Disjoint: removing outside existing intervals leaves them untouched.
        let mut m = BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]);
        xmem_remove_mappings_in_range(&mut m, 0x2000, 0x4000);
        assert_eq!(m, BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]));

        // Empty/inverted ranges are no-ops.
        xmem_remove_mappings_in_range(&mut m, 0x1000, 0x1000);
        xmem_remove_mappings_in_range(&mut m, 0x5000, 0x4000);
        assert_eq!(m, BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]));

        // Full overlap removes the exact interval.
        let mut m = BTreeMap::from([(0x1000, 0x1000), (0x3000, 0x1000)]);
        xmem_remove_mappings_in_range(&mut m, 0x1000, 0x2000);
        assert_eq!(m, BTreeMap::from([(0x3000, 0x1000)]));

        // Partial left overlap trims the prefix of an interval starting at `start..end`.
        let mut m = BTreeMap::from([(0x2000, 0x3000)]);
        xmem_remove_mappings_in_range(&mut m, 0x1000, 0x3000);
        assert_eq!(m, BTreeMap::from([(0x3000, 0x2000)]));

        // Partial left overlap starting exactly at `base`.
        let mut m = BTreeMap::from([(0x2000, 0x3000)]);
        xmem_remove_mappings_in_range(&mut m, 0x2000, 0x3000);
        assert_eq!(m, BTreeMap::from([(0x3000, 0x2000)]));

        // Partial right overlap trims the tail of a predecessor interval.
        let mut m = BTreeMap::from([(0x2000, 0x3000)]);
        xmem_remove_mappings_in_range(&mut m, 0x4000, 0x6000);
        assert_eq!(m, BTreeMap::from([(0x2000, 0x2000)]));

        // Interior split: predecessor strictly containing `[start, end)` splits into two.
        let mut m = BTreeMap::from([(0x1000, 0x5000)]);
        xmem_remove_mappings_in_range(&mut m, 0x2000, 0x4000);
        assert_eq!(m, BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]));

        // Multi-interval span: trims predecessor tail, drops middle intervals, trims final head.
        let mut m = BTreeMap::from([
            (0x0000, 0x1000),
            (0x1000, 0x3000),
            (0x5000, 0x1000),
            (0x7000, 0x1000),
            (0x9000, 0x4000),
            (0xE000, 0x1000),
        ]);
        xmem_remove_mappings_in_range(&mut m, 0x2000, 0xB000);
        assert_eq!(
            m,
            BTreeMap::from([
                (0x0000, 0x1000),
                (0x1000, 0x1000),
                (0xB000, 0x2000),
                (0xE000, 0x1000),
            ])
        );

        // Saturating end bound at usize::MAX leaves no zero-length suffix.
        let max_base = usize::MAX - 0x1FFF;
        let mut m = BTreeMap::from([(max_base, 0x1FFF)]);
        xmem_remove_mappings_in_range(&mut m, max_base + 0x1000, usize::MAX);
        assert_eq!(m, BTreeMap::from([(max_base, 0x1000)]));
    }

    #[test]
    fn xmem_mapping_ops_scale_linear_log_for_many_single_pages() {
        const PAGE_COUNT: usize = 24_000;
        const BASE_VA: usize = 0x4000_0000_0000;

        let baseline = {
            let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
            guard.mappings.len()
        };

        let start = Instant::now();
        for i in 0..PAGE_COUNT {
            let va = BASE_VA + i * XMEM_PAGE_SIZE_DEFAULT;
            xmem_apply_mapping_ops(&[XMemMappingOp::Map {
                start: va,
                len: XMEM_PAGE_SIZE_DEFAULT,
            }]);
        }
        let after_map = {
            let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
            guard.mappings.len()
        };
        assert_eq!(after_map, baseline + PAGE_COUNT);

        for i in 0..PAGE_COUNT {
            let va = BASE_VA + i * XMEM_PAGE_SIZE_DEFAULT;
            xmem_apply_mapping_ops(&[XMemMappingOp::Unmap {
                start: va,
                end: va + XMEM_PAGE_SIZE_DEFAULT,
            }]);
        }
        let elapsed = start.elapsed();

        let after_unmap = {
            let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
            guard.mappings.len()
        };
        assert_eq!(after_unmap, baseline);
        assert!(
            elapsed.as_secs() < 10,
            "mapping and unmapping {PAGE_COUNT} pages took {elapsed:?} (expected O(N log N))"
        );
    }
}
