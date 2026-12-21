//! Clean-room `gameinput.dll` (`GameInputCreate` + `Ordinal(#1)`) HLE.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use nyxia_os::GamepadState;

use crate::dstorage::E_NOTIMPL;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{KernelContext, WorkerContextGuard};

/// `GAMEINPUT_E_DEVICE_DISCONNECTED` (`0x838A_0001`).
pub const GAMEINPUT_E_DEVICE_DISCONNECTED: i32 = 0x838A_0001u32 as i32;
/// `GAMEINPUT_E_DEVICE_NOT_FOUND` (`0x838A_0002`).
pub const GAMEINPUT_E_DEVICE_NOT_FOUND: i32 = 0x838A_0002u32 as i32;
/// `GAMEINPUT_E_READING_NOT_FOUND` (`0x838A_0003`).
pub const GAMEINPUT_E_READING_NOT_FOUND: i32 = 0x838A_0003u32 as i32;
/// `GAMEINPUT_E_REFERENCE_TOO_OLD` (`0x838A_0004`).
pub const GAMEINPUT_E_REFERENCE_TOO_OLD: i32 = 0x838A_0004u32 as i32;

/// `GameInputKindUnknown`.
pub const GAMEINPUT_KIND_UNKNOWN: u32 = 0x0000_0000;
/// `GameInputKindKeyboard`.
pub const GAMEINPUT_KIND_KEYBOARD: u32 = 0x0000_0010;
/// `GameInputKindMouse`.
pub const GAMEINPUT_KIND_MOUSE: u32 = 0x0000_0020;
/// `GameInputKindGamepad`.
pub const GAMEINPUT_KIND_GAMEPAD: u32 = 0x0004_0000;
/// `GameInputKindRacingWheel`.
pub const GAMEINPUT_KIND_RACING_WHEEL: u32 = 0x0008_0000;

/// `GameInputDeviceNoStatus`.
pub const GAMEINPUT_DEVICE_NO_STATUS: u32 = 0x0000_0000;
/// `GameInputDeviceConnected`.
pub const GAMEINPUT_DEVICE_CONNECTED: u32 = 0x0000_0001;
/// `GameInputDeviceInputEnabled`.
pub const GAMEINPUT_DEVICE_INPUT_ENABLED: u32 = 0x0000_0002;
/// `GameInputDeviceConnected | GameInputDeviceInputEnabled`.
const VIRTUAL_GAMEPAD_STATUS: u32 = GAMEINPUT_DEVICE_CONNECTED | GAMEINPUT_DEVICE_INPUT_ENABLED;

/// `GameInputNoEnumeration`.
pub const GAMEINPUT_NO_ENUMERATION: u32 = 0;
/// `GameInputAsyncEnumeration`.
pub const GAMEINPUT_ASYNC_ENUMERATION: u32 = 1;
/// `GameInputBlockingEnumeration`.
pub const GAMEINPUT_BLOCKING_ENUMERATION: u32 = 2;

/// `GameInputFamilyVirtual` (`-1`).
pub const GAMEINPUT_FAMILY_VIRTUAL: i32 = -1;
/// `GameInputBatteryNotPresent` (`0`).
pub const GAMEINPUT_BATTERY_NOT_PRESENT: i32 = 0;

/// Number of gamepad reading snapshots retained per `IGameInput` instance.
const READING_HISTORY_CAPACITY: usize = 128;

/// Deterministic 32-byte `APP_LOCAL_DEVICE_ID` for virtual gamepad slot 0.
const VIRTUAL_GAMEPAD_DEVICE_ID: [u8; 32] = *b"NYXIA-VIRTUAL-GAMEPAD-SLOT-00000";

static PROCESS_START: LazyLock<Instant> = LazyLock::new(Instant::now);

static VIRTUAL_GAMEPAD_INFO: LazyLock<GameInputDeviceInfo> =
    LazyLock::new(|| GameInputDeviceInfo {
        info_size: std::mem::size_of::<GameInputDeviceInfo>() as u32,
        vendor_id: 0x045E,
        product_id: 0x02EA,
        revision_number: 0x0100,
        interface_number: 0,
        collection_number: 0,
        usage: GameInputUsage {
            page: 0x0001, // Generic Desktop
            id: 0x0005,   // Game Pad
        },
        hardware_version: GameInputVersion {
            major: 1,
            minor: 0,
            build: 0,
            revision: 0,
        },
        firmware_version: GameInputVersion {
            major: 1,
            minor: 0,
            build: 0,
            revision: 0,
        },
        device_id: VIRTUAL_GAMEPAD_DEVICE_ID,
        device_root_id: VIRTUAL_GAMEPAD_DEVICE_ID,
        device_family: GAMEINPUT_FAMILY_VIRTUAL,
        capabilities: 0,
        supported_input: GAMEINPUT_KIND_GAMEPAD,
        supported_rumble_motors: 0,
        input_report_count: 0,
        output_report_count: 0,
        feature_report_count: 0,
        controller_axis_count: 0,
        controller_button_count: 0,
        controller_switch_count: 0,
        touch_point_count: 0,
        touch_sensor_count: 0,
        force_feedback_motor_count: 0,
        haptic_feedback_motor_count: 0,
        device_string_count: 0,
        device_descriptor_size: 0,
        input_report_info: std::ptr::null(),
        output_report_info: std::ptr::null(),
        feature_report_info: std::ptr::null(),
        controller_axis_info: std::ptr::null(),
        controller_button_info: std::ptr::null(),
        controller_switch_info: std::ptr::null(),
        keyboard_info: std::ptr::null(),
        mouse_info: std::ptr::null(),
        touch_sensor_info: std::ptr::null(),
        motion_info: std::ptr::null(),
        arcade_stick_info: std::ptr::null(),
        flight_stick_info: std::ptr::null(),
        gamepad_info: std::ptr::null(),
        racing_wheel_info: std::ptr::null(),
        ui_navigation_info: std::ptr::null(),
        force_feedback_motor_info: std::ptr::null(),
        haptic_feedback_motor_info: std::ptr::null(),
        display_name: std::ptr::null(),
        device_strings: std::ptr::null(),
        device_descriptor_data: std::ptr::null(),
    });

// ============================================================================
// GameInput (`gameinput.dll` — `GameInputCreate` + `Ordinal(#1)`)
// ============================================================================

/// Clean-room `GameInputUsage` (`#[repr(C)]`, 4 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GameInputUsage {
    /// HID usage page.
    pub page: u16,
    /// HID usage ID.
    pub id: u16,
}

/// Clean-room `GameInputVersion` (`#[repr(C)]`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GameInputVersion {
    /// Major version.
    pub major: u16,
    /// Minor version.
    pub minor: u16,
    /// Build number.
    pub build: u16,
    /// Revision number.
    pub revision: u16,
}

/// Clean-room `GameInputBatteryState` (`#[repr(C)]`, 20 bytes) matching public GDK v0.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GameInputBatteryState {
    /// Charge rate in watt-hours (`0.0` when not present).
    pub charge_rate: f32,
    /// Maximum charge rate in watt-hours (`0.0` when not present).
    pub max_charge_rate: f32,
    /// Remaining capacity in watt-hours (`0.0` when not present).
    pub remaining_capacity: f32,
    /// Full charge capacity in watt-hours (`0.0` when not present).
    pub full_charge_capacity: f32,
    /// `GameInputBatteryStatus` value (`0` = `GameInputBatteryNotPresent`).
    pub status: i32,
}

/// Clean-room `GameInputDeviceInfo` matching the public GDK v0 layout (`0x140` bytes).
#[repr(C)]
pub struct GameInputDeviceInfo {
    /// Total byte size of this `GameInputDeviceInfo` structure (`0x00`).
    pub info_size: u32,
    /// Hardware vendor ID (`0x04`).
    pub vendor_id: u16,
    /// Hardware product ID (`0x06`).
    pub product_id: u16,
    /// Hardware revision number (`0x08`).
    pub revision_number: u16,
    /// USB/HID interface number (`0x0A`).
    pub interface_number: u8,
    /// HID collection number (`0x0B`).
    pub collection_number: u8,
    /// Primary HID usage (`0x0C`).
    pub usage: GameInputUsage,
    /// Hardware version (`0x10`).
    pub hardware_version: GameInputVersion,
    /// Firmware version (`0x18`).
    pub firmware_version: GameInputVersion,
    /// Application-local 256-bit device ID (`0x20`).
    pub device_id: [u8; 32],
    /// Application-local 256-bit root device ID (`0x40`).
    pub device_root_id: [u8; 32],
    /// `GameInputDeviceFamily` value (`0x60`; `-1` = `GameInputFamilyVirtual`).
    pub device_family: i32,
    /// `GameInputDeviceCapabilities` bitmask (`0x64`).
    pub capabilities: u32,
    /// Bitmask of supported `GameInputKind` flags (`0x68`).
    pub supported_input: u32,
    /// Bitmask of supported rumble motors (`0x6C`).
    pub supported_rumble_motors: u32,
    /// Number of raw input reports (`0x70`).
    pub input_report_count: u32,
    /// Number of raw output reports (`0x74`).
    pub output_report_count: u32,
    /// Number of raw feature reports (`0x78`).
    pub feature_report_count: u32,
    /// Number of raw controller axes (`0x7C`).
    pub controller_axis_count: u32,
    /// Number of raw controller buttons (`0x80`).
    pub controller_button_count: u32,
    /// Number of raw controller switches (`0x84`).
    pub controller_switch_count: u32,
    /// Number of simultaneous touch points (`0x88`).
    pub touch_point_count: u32,
    /// Number of touch sensors (`0x8C`).
    pub touch_sensor_count: u32,
    /// Number of force-feedback motors (`0x90`).
    pub force_feedback_motor_count: u32,
    /// Number of haptic feedback motors (`0x94`).
    pub haptic_feedback_motor_count: u32,
    /// Number of device strings (`0x98`).
    pub device_string_count: u32,
    /// Size in bytes of raw device descriptor data (`0x9C`).
    pub device_descriptor_size: u32,
    /// Optional raw input report info array (`0xA0`).
    pub input_report_info: *const c_void,
    /// Optional raw output report info array (`0xA8`).
    pub output_report_info: *const c_void,
    /// Optional raw feature report info array (`0xB0`).
    pub feature_report_info: *const c_void,
    /// Optional raw controller axis info array (`0xB8`).
    pub controller_axis_info: *const c_void,
    /// Optional raw controller button info array (`0xC0`).
    pub controller_button_info: *const c_void,
    /// Optional raw controller switch info array (`0xC8`).
    pub controller_switch_info: *const c_void,
    /// Optional keyboard info pointer (`0xD0`).
    pub keyboard_info: *const c_void,
    /// Optional mouse info pointer (`0xD8`).
    pub mouse_info: *const c_void,
    /// Optional touch sensor info array (`0xE0`).
    pub touch_sensor_info: *const c_void,
    /// Optional motion info pointer (`0xE8`).
    pub motion_info: *const c_void,
    /// Optional arcade stick info pointer (`0xF0`).
    pub arcade_stick_info: *const c_void,
    /// Optional flight stick info pointer (`0xF8`).
    pub flight_stick_info: *const c_void,
    /// Optional gamepad info pointer (`0x100`).
    pub gamepad_info: *const c_void,
    /// Optional racing wheel info pointer (`0x108`).
    pub racing_wheel_info: *const c_void,
    /// Optional UI navigation info pointer (`0x110`).
    pub ui_navigation_info: *const c_void,
    /// Optional force-feedback motor info array (`0x118`).
    pub force_feedback_motor_info: *const c_void,
    /// Optional haptic feedback motor info array (`0x120`).
    pub haptic_feedback_motor_info: *const c_void,
    /// Optional `GameInputString*` display name pointer (`0x128`).
    pub display_name: *const c_void,
    /// Optional `GameInputString*` device strings array (`0x130`).
    pub device_strings: *const c_void,
    /// Optional raw device descriptor data pointer (`0x138`).
    pub device_descriptor_data: *const c_void,
}

// SAFETY: `VIRTUAL_GAMEPAD_INFO` holds only null pointers and immutable scalar data.
unsafe impl Send for GameInputDeviceInfo {}
// SAFETY: `VIRTUAL_GAMEPAD_INFO` holds only null pointers and immutable scalar data.
unsafe impl Sync for GameInputDeviceInfo {}

const _: () = {
    assert!(std::mem::size_of::<GameInputBatteryState>() == 20);
    assert!(std::mem::size_of::<GameInputDeviceInfo>() == 0x140);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, info_size) == 0x00);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, device_id) == 0x20);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, device_root_id) == 0x40);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, device_family) == 0x60);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, capabilities) == 0x64);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, supported_input) == 0x68);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, supported_rumble_motors) == 0x6C);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, display_name) == 0x128);
    assert!(std::mem::offset_of!(GameInputDeviceInfo, device_descriptor_data) == 0x138);
};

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

type GameInputDeviceCallbackFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64, *mut c_void, *mut c_void, u64, u32, u32));

/// 22-slot `IGameInputDevice` vtable matching the public GDK `GameInput.h` v0 layout.
#[repr(C)]
pub(super) struct IGameInputDeviceVtbl {
    pub(super) query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    pub(super) add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) get_device_info:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *const GameInputDeviceInfo),
    pub(super) get_device_status: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) get_battery_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut GameInputBatteryState)),
    pub(super) create_force_feedback_effect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32
    ),
    pub(super) is_force_feedback_motor_powered_on:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> bool),
    pub(super) set_force_feedback_motor_gain:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, f32)),
    pub(super) set_haptic_motor_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void) -> i32),
    pub(super) set_rumble_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void)),
    pub(super) set_input_synchronization_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, bool)),
    pub(super) send_input_synchronization_hint:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    pub(super) power_off: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    pub(super) create_raw_device_report: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32
    ),
    pub(super) get_raw_device_feature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
    pub(super) set_raw_device_feature:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
    pub(super) send_raw_device_output:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
    pub(super) send_raw_device_output_with_response: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32
    ),
    pub(super) execute_raw_device_io_control: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            usize,
            *const c_void,
            usize,
            *mut c_void,
            *mut usize,
        ) -> i32
    ),
    pub(super) acquire_exclusive_raw_device_access:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> bool),
    pub(super) release_exclusive_raw_device_access:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
}

const _: () = {
    assert!(std::mem::size_of::<IGameInputDeviceVtbl>() == 22 * std::mem::size_of::<usize>());
};

#[repr(C)]
pub(super) struct GameInputDeviceObject {
    pub(super) lp_vtbl: *const IGameInputDeviceVtbl,
    pub(super) refcount: AtomicU32,
    pub(super) slot: u8,
    pub(super) device_id: [u8; 32],
    pub(super) info: *const GameInputDeviceInfo,
}

// SAFETY: `lp_vtbl` and `info` point to immutable `'static` data; `refcount` is atomic.
unsafe impl Send for GameInputDeviceObject {}
// SAFETY: `lp_vtbl` and `info` point to immutable `'static` data; `refcount` is atomic.
unsafe impl Sync for GameInputDeviceObject {}

/// RAII wrapper ensuring an async device callback worker signals completion
/// and releases its `AddRef`'d device pointer even if the thread unwinds.
struct AsyncCallbackGuard {
    state: Arc<CallbackState>,
    device_ptr: usize,
}

impl Drop for AsyncCallbackGuard {
    fn drop(&mut self) {
        // SAFETY: `device_ptr` was `AddRef`'d before spawning this thread.
        unsafe { gid_release(self.device_ptr as *mut c_void) };
        let mut done = self.state.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.state.done_cv.notify_all();
    }
}

pub(super) struct CallbackState {
    stopped: AtomicBool,
    done: Mutex<bool>,
    done_cv: Condvar,
    thread_id: OnceLock<ThreadId>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl CallbackState {
    fn new_inert() -> Arc<Self> {
        Arc::new(Self {
            stopped: AtomicBool::new(false),
            done: Mutex::new(true),
            done_cv: Condvar::new(),
            thread_id: OnceLock::new(),
            handle: Mutex::new(None),
        })
    }

    fn new_pending() -> Arc<Self> {
        Arc::new(Self {
            stopped: AtomicBool::new(false),
            done: Mutex::new(false),
            done_cv: Condvar::new(),
            thread_id: OnceLock::new(),
            handle: Mutex::new(None),
        })
    }

    fn is_current_thread(&self) -> bool {
        self.thread_id.get().copied() == Some(thread::current().id())
    }

    fn wait_and_join(&self, timeout: Option<Duration>) -> bool {
        if self.is_current_thread() {
            return true;
        }
        let finished = {
            let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
            if *done {
                true
            } else if let Some(limit) = timeout {
                let deadline = Instant::now() + limit;
                loop {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        break *done;
                    }
                    let (next_done, res) = self
                        .done_cv
                        .wait_timeout(done, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    done = next_done;
                    if *done || res.timed_out() {
                        break *done;
                    }
                }
            } else {
                while !*done {
                    done = self.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
                }
                true
            }
        };
        if finished {
            let handle = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(h) = handle {
                let _ = h.join();
            }
        }
        finished
    }
}

#[derive(Debug, Clone, Copy)]
struct ReadingSnapshot {
    sequence_number: u64,
    timestamp_us: u64,
    gamepad: GamepadState,
}

#[derive(Debug, Default)]
pub(super) struct ReadingHistory {
    entries: VecDeque<ReadingSnapshot>,
    next_sequence: u64,
    oldest_evicted_seq: u64,
}

/// Compare gamepad payload fields while ignoring `packet_number`, which
/// `VirtualInput::set_gamepad_state` bumps unconditionally on every frame update.
fn gamepad_payload_eq(a: &GamepadState, b: &GamepadState) -> bool {
    a.connected == b.connected
        && a.buttons == b.buttons
        && a.left_trigger == b.left_trigger
        && a.right_trigger == b.right_trigger
        && a.thumb_lx == b.thumb_lx
        && a.thumb_ly == b.thumb_ly
        && a.thumb_rx == b.thumb_rx
        && a.thumb_ry == b.thumb_ry
}

impl ReadingHistory {
    fn sample_and_record(&mut self, gp: GamepadState, timestamp_us: u64) -> ReadingSnapshot {
        if let Some(latest) = self.entries.back()
            && gamepad_payload_eq(&latest.gamepad, &gp)
        {
            return *latest;
        }
        self.next_sequence = self.next_sequence.wrapping_add(1).max(1);
        let snap = ReadingSnapshot {
            sequence_number: self.next_sequence,
            timestamp_us,
            gamepad: gp,
        };
        if self.entries.len() == READING_HISTORY_CAPACITY
            && let Some(evicted) = self.entries.pop_front()
        {
            self.oldest_evicted_seq = evicted.sequence_number;
        }
        self.entries.push_back(snap);
        snap
    }

    fn find_next(&self, ref_seq: u64) -> Result<ReadingSnapshot, i32> {
        if ref_seq == 0 {
            return Err(GAMEINPUT_E_READING_NOT_FOUND);
        }
        if self.oldest_evicted_seq != 0 && ref_seq <= self.oldest_evicted_seq {
            return Err(GAMEINPUT_E_REFERENCE_TOO_OLD);
        }
        self.entries
            .iter()
            .find(|entry| entry.sequence_number > ref_seq)
            .copied()
            .ok_or(GAMEINPUT_E_READING_NOT_FOUND)
    }

    fn find_previous(&self, ref_seq: u64) -> Result<ReadingSnapshot, i32> {
        if ref_seq == 0 {
            return Err(GAMEINPUT_E_READING_NOT_FOUND);
        }
        if self.oldest_evicted_seq != 0 && ref_seq <= self.oldest_evicted_seq {
            return Err(GAMEINPUT_E_REFERENCE_TOO_OLD);
        }
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.sequence_number < ref_seq)
            .copied()
            .ok_or(GAMEINPUT_E_READING_NOT_FOUND)
    }

    fn find_temporal(&self, timestamp_us: u64) -> Result<ReadingSnapshot, i32> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.timestamp_us <= timestamp_us)
            .copied()
            .ok_or(GAMEINPUT_E_READING_NOT_FOUND)
    }
}

#[repr(C)]
pub(super) struct IGameInputVtbl {
    query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
    ),
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    get_current_timestamp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    pub(super) get_current_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> i32
    ),
    pub(super) get_next_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32
    ),
    pub(super) get_previous_reading: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32
    ),
    pub(super) get_temporal_reading: nyxia_guest_fn_ptr!(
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
    pub(super) find_device_from_id: nyxia_guest_fn_ptr!(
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
    pub(super) registered_callbacks: Mutex<HashMap<u64, Arc<CallbackState>>>,
    pub(super) reading_history: Mutex<ReadingHistory>,
    pub(super) gamepad_device: *mut GameInputDeviceObject,
}

// SAFETY: `lp_vtbl` is `'static`, `gamepad_device` is atomically refcounted and `Send + Sync`,
// and all mutable state is guarded by `Mutex` or atomics.
unsafe impl Send for GameInputObject {}
// SAFETY: same as `Send`.
unsafe impl Sync for GameInputObject {}

impl GameInputObject {
    pub(super) fn new() -> Self {
        let device = Box::into_raw(Box::new(GameInputDeviceObject {
            lp_vtbl: game_input_device_vtbl(),
            refcount: AtomicU32::new(1),
            slot: 0,
            device_id: VIRTUAL_GAMEPAD_DEVICE_ID,
            info: &*VIRTUAL_GAMEPAD_INFO,
        }));
        Self {
            lp_vtbl: game_input_vtbl(),
            refcount: AtomicU32::new(1),
            focus_policy: AtomicU32::new(0),
            next_callback_token: AtomicU64::new(1),
            registered_callbacks: Mutex::new(HashMap::new()),
            reading_history: Mutex::new(ReadingHistory::default()),
            gamepad_device: device,
        }
    }

    /// Allocate a unique non-zero callback token, skipping `0` on wraparound
    /// and any token still present in `registered_callbacks`.
    pub(super) fn register_callback_token_with_state(&self, state: Arc<CallbackState>) -> u64 {
        let mut callbacks = self
            .registered_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            let candidate = self.next_callback_token.fetch_add(1, Ordering::Relaxed);
            if candidate != 0 && !callbacks.contains_key(&candidate) {
                callbacks.insert(candidate, state);
                return candidate;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn register_callback_token(&self) -> u64 {
        self.register_callback_token_with_state(CallbackState::new_inert())
    }

    fn matches_device(&self, device: *mut c_void) -> bool {
        device.is_null() || device == self.gamepad_device as *mut c_void
    }

    fn sample_current_snapshot(&self) -> ReadingSnapshot {
        let gp = sample_slot0_gamepad();
        let ts = current_timestamp_us();
        let mut history = self
            .reading_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        history.sample_and_record(gp, ts)
    }

    fn create_reading(&self, snap: ReadingSnapshot) -> *mut c_void {
        // SAFETY: `self.gamepad_device` is alive for the lifetime of `self`.
        unsafe { gid_add_ref(self.gamepad_device as *mut c_void) };
        let obj = Box::new(GameInputReadingObject {
            lp_vtbl: game_input_reading_vtbl(),
            refcount: AtomicU32::new(1),
            sequence_number: snap.sequence_number,
            timestamp_us: snap.timestamp_us,
            device: self.gamepad_device,
            gamepad: snap.gamepad,
        });
        Box::into_raw(obj) as *mut c_void
    }
}

impl Drop for GameInputObject {
    fn drop(&mut self) {
        let active: Vec<Arc<CallbackState>> = {
            let mut callbacks = self
                .registered_callbacks
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            callbacks.drain().map(|(_, state)| state).collect()
        };
        for state in active {
            state.stopped.store(true, Ordering::Release);
            let _ = state.wait_and_join(None);
        }
        if !self.gamepad_device.is_null() {
            // SAFETY: `self.gamepad_device` holds the owner reference acquired in `new()`.
            unsafe { gid_release(self.gamepad_device as *mut c_void) };
            self.gamepad_device = std::ptr::null_mut();
        }
    }
}

fn current_timestamp_us() -> u64 {
    PROCESS_START.elapsed().as_micros() as u64
}

fn sample_slot0_gamepad() -> GamepadState {
    KernelContext::current()
        .and_then(|ctx| ctx.input().gamepad_state(0).ok())
        .unwrap_or_default()
}

/// Validates and records an `IGameInput` callback registration.
///
/// Always zeroes `*token` first when non-null. Returns `E_INVALIDARG` if `this`
/// is null or `cb` is zero; otherwise records a unique non-zero token.
unsafe fn register_game_input_callback(
    this: *mut c_void,
    cb: usize,
    token: *mut u64,
    state: Arc<CallbackState>,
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
    let tok = obj.register_callback_token_with_state(state);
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
    sequence_number: u64,
    timestamp_us: u64,
    device: *mut GameInputDeviceObject,
    gamepad: GamepadState,
}

fn translate_xinput_to_gameinput_buttons(buttons: u32) -> u32 {
    // Map XInput button bits to GameInputGamepadButtons bits.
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

// ============================================================================
// IGameInputDevice implementation (21-slot vtable)
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn gid_query_interface(
    this: *mut c_void,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        // SAFETY: `ppv` is non-null.
        unsafe { *ppv = std::ptr::null_mut() };
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `GameInputDeviceObject` and `ppv` is writable.
    unsafe {
        gid_add_ref(this);
        *ppv = this;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputDeviceObject) };
    obj.refcount.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const GameInputDeviceObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `this` was allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this as *mut GameInputDeviceObject)) };
        return 0;
    }
    prev - 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_get_device_info(this: *mut c_void) -> *const GameInputDeviceInfo {
    if this.is_null() {
        return std::ptr::null();
    }
    // SAFETY: caller guarantees non-null `this` points to a valid `GameInputDeviceObject`.
    let obj = unsafe { &*(this as *const GameInputDeviceObject) };
    obj.info
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_get_device_status(_this: *mut c_void) -> u32 {
    VIRTUAL_GAMEPAD_STATUS
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_get_battery_state(
    _this: *mut c_void,
    state: *mut GameInputBatteryState,
) {
    if !state.is_null() {
        // SAFETY: caller guarantees non-null `state` is writable for `GameInputBatteryState`.
        unsafe {
            *state = GameInputBatteryState {
                charge_rate: 0.0,
                max_charge_rate: 0.0,
                remaining_capacity: 0.0,
                full_charge_capacity: 0.0,
                status: GAMEINPUT_BATTERY_NOT_PRESENT,
            };
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_create_force_feedback_effect(
    _this: *mut c_void,
    _motor_index: u32,
    _params: *const c_void,
    effect: *mut *mut c_void,
) -> i32 {
    if !effect.is_null() {
        // SAFETY: non-null.
        unsafe { *effect = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_is_force_feedback_motor_powered_on(
    _this: *mut c_void,
    _motor_index: u32,
) -> bool {
    false
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_set_force_feedback_motor_gain(
    _this: *mut c_void,
    _motor_index: u32,
    _gain: f32,
) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_set_haptic_motor_state(
    _this: *mut c_void,
    _motor_index: u32,
    _params: *const c_void,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_set_rumble_state(_this: *mut c_void, _params: *const c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_set_input_synchronization_state(_this: *mut c_void, _enabled: bool) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_send_input_synchronization_hint(_this: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_power_off(_this: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_create_raw_device_report(
    _this: *mut c_void,
    _report_id: u32,
    _report_kind: u32,
    report: *mut *mut c_void,
) -> i32 {
    if !report.is_null() {
        // SAFETY: non-null.
        unsafe { *report = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_get_raw_device_feature(
    _this: *mut c_void,
    _report_id: u32,
    report: *mut *mut c_void,
) -> i32 {
    if !report.is_null() {
        // SAFETY: non-null.
        unsafe { *report = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_set_raw_device_feature(
    _this: *mut c_void,
    _report: *mut c_void,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_send_raw_device_output(
    _this: *mut c_void,
    _report: *mut c_void,
) -> i32 {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_send_raw_device_output_with_response(
    _this: *mut c_void,
    _request: *mut c_void,
    response: *mut *mut c_void,
) -> i32 {
    if !response.is_null() {
        // SAFETY: non-null.
        unsafe { *response = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_execute_raw_device_io_control(
    _this: *mut c_void,
    _control_code: u32,
    _input_buffer_size: usize,
    _input_buffer: *const c_void,
    _output_buffer_size: usize,
    _output_buffer: *mut c_void,
    output_size: *mut usize,
) -> i32 {
    if !output_size.is_null() {
        // SAFETY: non-null.
        unsafe { *output_size = 0 };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_acquire_exclusive_raw_device_access(
    _this: *mut c_void,
    _timeout_us: u64,
) -> bool {
    false
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gid_release_exclusive_raw_device_access(_this: *mut c_void) {}
}

fn game_input_device_vtbl() -> &'static IGameInputDeviceVtbl {
    static VTBL: std::sync::OnceLock<IGameInputDeviceVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IGameInputDeviceVtbl {
            query_interface: gid_query_interface,
            add_ref: gid_add_ref,
            release: gid_release,
            get_device_info: gid_get_device_info,
            get_device_status: gid_get_device_status,
            get_battery_state: gid_get_battery_state,
            create_force_feedback_effect: gid_create_force_feedback_effect,
            is_force_feedback_motor_powered_on: gid_is_force_feedback_motor_powered_on,
            set_force_feedback_motor_gain: gid_set_force_feedback_motor_gain,
            set_haptic_motor_state: gid_set_haptic_motor_state,
            set_rumble_state: gid_set_rumble_state,
            set_input_synchronization_state: gid_set_input_synchronization_state,
            send_input_synchronization_hint: gid_send_input_synchronization_hint,
            power_off: gid_power_off,
            create_raw_device_report: gid_create_raw_device_report,
            get_raw_device_feature: gid_get_raw_device_feature,
            set_raw_device_feature: gid_set_raw_device_feature,
            send_raw_device_output: gid_send_raw_device_output,
            send_raw_device_output_with_response: gid_send_raw_device_output_with_response,
            execute_raw_device_io_control: gid_execute_raw_device_io_control,
            acquire_exclusive_raw_device_access: gid_acquire_exclusive_raw_device_access,
            release_exclusive_raw_device_access: gid_release_exclusive_raw_device_access,
        };
        // SAFETY: `IGameInputDeviceVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IGameInput implementation
// ============================================================================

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
    current_timestamp_us()
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_current_reading(
    this: *mut c_void,
    input_kind: u32,
    device: *mut c_void,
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
    // SAFETY: `reading` is non-null.
    unsafe { *reading = std::ptr::null_mut() };
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is non-null and points to a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    if !obj.matches_device(device) {
        return GAMEINPUT_E_DEVICE_NOT_FOUND;
    }
    if (input_kind & GAMEINPUT_KIND_GAMEPAD) == 0 {
        return GAMEINPUT_E_READING_NOT_FOUND;
    }
    let snap = obj.sample_current_snapshot();
    let ptr = obj.create_reading(snap);
    // SAFETY: `reading` is non-null.
    unsafe { *reading = ptr };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IGameInput::GetCurrentReading(kind={input_kind:#x}, seq={}) -> S_OK ({:#x})",
            snap.sequence_number, ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_next_reading(
    this: *mut c_void,
    reference_reading: *mut c_void,
    input_kind: u32,
    device: *mut c_void,
    reading: *mut *mut c_void,
) -> i32 {
    if reading.is_null() {
        return E_POINTER;
    }
    // SAFETY: `reading` is non-null.
    unsafe { *reading = std::ptr::null_mut() };
    if this.is_null() {
        return E_INVALIDARG;
    }
    if reference_reading.is_null() {
        return GAMEINPUT_E_READING_NOT_FOUND;
    }
    // SAFETY: `this` is a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    if !obj.matches_device(device) {
        return GAMEINPUT_E_DEVICE_NOT_FOUND;
    }
    if (input_kind & GAMEINPUT_KIND_GAMEPAD) == 0 {
        return GAMEINPUT_E_READING_NOT_FOUND;
    }
    // SAFETY: caller guarantees non-null `reference_reading` is a valid `GameInputReadingObject`.
    let ref_seq = unsafe { (*(reference_reading as *const GameInputReadingObject)).sequence_number };
    let gp = sample_slot0_gamepad();
    let ts = current_timestamp_us();
    let res = {
        let mut history = obj
            .reading_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        history.sample_and_record(gp, ts);
        history.find_next(ref_seq)
    };
    match res {
        Ok(snap) => {
            // SAFETY: `reading` is non-null.
            unsafe { *reading = obj.create_reading(snap) };
            S_OK
        }
        Err(hr) => hr,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_previous_reading(
    this: *mut c_void,
    reference_reading: *mut c_void,
    input_kind: u32,
    device: *mut c_void,
    reading: *mut *mut c_void,
) -> i32 {
    if reading.is_null() {
        return E_POINTER;
    }
    // SAFETY: `reading` is non-null.
    unsafe { *reading = std::ptr::null_mut() };
    if this.is_null() {
        return E_INVALIDARG;
    }
    if reference_reading.is_null() {
        return GAMEINPUT_E_READING_NOT_FOUND;
    }
    // SAFETY: `this` is a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    if !obj.matches_device(device) {
        return GAMEINPUT_E_DEVICE_NOT_FOUND;
    }
    if (input_kind & GAMEINPUT_KIND_GAMEPAD) == 0 {
        return GAMEINPUT_E_READING_NOT_FOUND;
    }
    // SAFETY: caller guarantees non-null `reference_reading` is a valid `GameInputReadingObject`.
    let ref_seq = unsafe { (*(reference_reading as *const GameInputReadingObject)).sequence_number };
    let res = {
        let history = obj
            .reading_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        history.find_previous(ref_seq)
    };
    match res {
        Ok(snap) => {
            // SAFETY: `reading` is non-null.
            unsafe { *reading = obj.create_reading(snap) };
            S_OK
        }
        Err(hr) => hr,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_get_temporal_reading(
    this: *mut c_void,
    timestamp_us: u64,
    device: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: non-null.
    unsafe { *out = std::ptr::null_mut() };
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    if !obj.matches_device(device) {
        return GAMEINPUT_E_DEVICE_NOT_FOUND;
    }
    let res = {
        let history = obj
            .reading_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        history.find_temporal(timestamp_us)
    };
    match res {
        Ok(snap) => {
            // SAFETY: `out` is non-null.
            unsafe { *out = obj.create_reading(snap) };
            S_OK
        }
        Err(hr) => hr,
    }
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
    let (hr, tok) =
        unsafe { register_game_input_callback(this, cb, token, CallbackState::new_inert()) };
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
    dev: *mut c_void,
    kind: u32,
    status: u32,
    enum_kind: u32,
    ctx: *mut c_void,
    cb: usize,
    token: *mut u64,
) -> i32 {
    let should_enumerate = enum_kind != GAMEINPUT_NO_ENUMERATION
        && (status & GAMEINPUT_DEVICE_CONNECTED) != 0
        && (kind & GAMEINPUT_KIND_GAMEPAD) != 0
        && !this.is_null()
        && cb != 0
        && unsafe { &*(this as *const GameInputObject) }.matches_device(dev);

    let state = if should_enumerate && enum_kind == GAMEINPUT_ASYNC_ENUMERATION {
        CallbackState::new_pending()
    } else {
        CallbackState::new_inert()
    };

    // SAFETY: forwards caller-provided pointers to `register_game_input_callback`.
    // `*token` is written BEFORE any callback invocation.
    let (hr, tok) = unsafe { register_game_input_callback(this, cb, token, Arc::clone(&state)) };
    if hr == S_OK && should_enumerate {
        // SAFETY: `this` is non-null and validated above.
        let obj = unsafe { &*(this as *const GameInputObject) };
        let dev_ptr = obj.gamepad_device as *mut c_void;
        let ts = current_timestamp_us();
        if enum_kind == GAMEINPUT_BLOCKING_ENUMERATION {
            // SAFETY: hold an extra reference across the guest callback in case it releases `this`.
            unsafe { gid_add_ref(dev_ptr) };
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
            // SAFETY: `cb` is a caller-supplied `extern "win64"` device callback function pointer.
            let callback: GameInputDeviceCallbackFn = unsafe { std::mem::transmute(cb) };
            // SAFETY: `dev_ptr` is valid and `AddRef`'d for the duration of this call.
            unsafe {
                callback(
                    tok,
                    ctx,
                    dev_ptr,
                    ts,
                    VIRTUAL_GAMEPAD_STATUS,
                    GAMEINPUT_DEVICE_NO_STATUS,
                );
            }
            drop(_exec_scope);
            // SAFETY: release the temporary reference acquired above.
            unsafe { gid_release(dev_ptr) };
        } else if enum_kind == GAMEINPUT_ASYNC_ENUMERATION {
            // SAFETY: transfer one device reference to the async worker thread.
            unsafe { gid_add_ref(dev_ptr) };
            let parent_ctx = KernelContext::current();
            let ctx_addr = ctx as usize;
            let dev_addr = dev_ptr as usize;
            let worker_state = Arc::clone(&state);
            let spawn_res = thread::Builder::new()
                .name("nyxia-gameinput-enum".to_owned())
                .spawn(move || {
                    let _ = worker_state.thread_id.set(thread::current().id());
                    let _cb_guard = AsyncCallbackGuard {
                        state: Arc::clone(&worker_state),
                        device_ptr: dev_addr,
                    };
                    if worker_state.stopped.load(Ordering::Acquire) {
                        return;
                    }
                    let _worker_ctx = parent_ctx.as_ref().map(WorkerContextGuard::enter);
                    if worker_state.stopped.load(Ordering::Acquire) {
                        return;
                    }
                    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                    // SAFETY: `cb` is a caller-supplied `extern "win64"` device callback pointer.
                    let callback: GameInputDeviceCallbackFn = unsafe { std::mem::transmute(cb) };
                    // SAFETY: `dev_addr` holds an active `AddRef` released by `_cb_guard`.
                    unsafe {
                        callback(
                            tok,
                            ctx_addr as *mut c_void,
                            dev_addr as *mut c_void,
                            ts,
                            VIRTUAL_GAMEPAD_STATUS,
                            GAMEINPUT_DEVICE_NO_STATUS,
                        );
                    }
                });
            match spawn_res {
                Ok(handle) => {
                    let _ = state.thread_id.set(handle.thread().id());
                    *state.handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
                }
                Err(_) => {
                    // Thread creation failed; release device ref and mark done so unregister won't hang.
                    let _cleanup = AsyncCallbackGuard {
                        state,
                        device_ptr: dev_addr,
                    };
                }
            }
        }
    }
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
    let (hr, tok) =
        unsafe { register_game_input_callback(this, cb, token, CallbackState::new_inert()) };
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
    let (hr, tok) =
        unsafe { register_game_input_callback(this, cb, token, CallbackState::new_inert()) };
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
unsafe extern "win64" fn gi_stop_callback(this: *mut c_void, token: u64) {
    if this.is_null() || token == 0 {
        return;
    }
    // SAFETY: `this` is non-null and points to a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    let state = obj
        .registered_callbacks
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&token)
        .cloned();
    if let Some(state) = state {
        state.stopped.store(true, Ordering::Release);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gi_unregister_callback(
    this: *mut c_void,
    token: u64,
    timeout_us: u64,
) -> bool {
    if this.is_null() || token == 0 {
        return false;
    }
    // SAFETY: `this` is non-null and points to a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    let Some(state) = obj
        .registered_callbacks
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&token)
        .cloned()
    else {
        return false;
    };
    state.stopped.store(true, Ordering::Release);
    let timeout = if timeout_us > 0 {
        Some(Duration::from_micros(timeout_us))
    } else {
        None
    };
    if !state.wait_and_join(timeout) {
        // Keep the token registered so callers can retry `UnregisterCallback` after timeout.
        return false;
    }
    obj.registered_callbacks
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&token)
        .is_some()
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
unsafe extern "win64" fn gi_find_device_from_id(
    this: *mut c_void,
    value: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: non-null.
        unsafe { *out = std::ptr::null_mut() };
    }
    if this.is_null() || value.is_null() || out.is_null() {
        return GAMEINPUT_E_DEVICE_NOT_FOUND;
    }
    // SAFETY: `this` is a valid `GameInputObject`.
    let obj = unsafe { &*(this as *const GameInputObject) };
    // SAFETY: caller guarantees `value` points to a readable 32-byte `APP_LOCAL_DEVICE_ID`.
    let id = unsafe { std::slice::from_raw_parts(value, 32) };
    // SAFETY: `obj.gamepad_device` is alive for the lifetime of `obj`.
    let dev_id = unsafe { &(*obj.gamepad_device).device_id };
    if id == dev_id {
        let dev_ptr = obj.gamepad_device as *mut c_void;
        // SAFETY: `out` is non-null and `dev_ptr` is valid.
        unsafe {
            gid_add_ref(dev_ptr);
            *out = dev_ptr;
        }
        return S_OK;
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
            get_next_reading: gi_get_next_reading,
            get_previous_reading: gi_get_previous_reading,
            get_temporal_reading: gi_get_temporal_reading,
            register_reading_callback: gi_register_reading_cb,
            register_device_callback: gi_register_device_cb,
            register_system_button_callback: gi_register_sysbtn_cb,
            register_keyboard_layout_callback: gi_register_kbd_cb,
            stop_callback: gi_stop_callback,
            unregister_callback: gi_unregister_callback,
            create_dispatcher: gi_create_dispatcher,
            create_aggregate_device: gi_create_aggregate_device,
            find_device_from_id: gi_find_device_from_id,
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

// ============================================================================
// IGameInputReading implementation
// ============================================================================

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
        let reading = unsafe { Box::from_raw(this as *mut GameInputReadingObject) };
        if !reading.device.is_null() {
            // SAFETY: release the reference acquired when creating this reading.
            unsafe { gid_release(reading.device as *mut c_void) };
        }
        return 0;
    }
    prev - 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_input_kind(_this: *mut c_void) -> u32 {
    GAMEINPUT_KIND_GAMEPAD
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_sequence_number(this: *mut c_void, input_kind: u32) -> u64 {
    if this.is_null() {
        return 0;
    }
    if input_kind != GAMEINPUT_KIND_UNKNOWN && (input_kind & GAMEINPUT_KIND_GAMEPAD) == 0 {
        return 0;
    }
    // SAFETY: `this` is non-null and points to a valid `GameInputReadingObject`.
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    obj.sequence_number
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_timestamp(this: *mut c_void) -> u64 {
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    obj.timestamp_us
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gir_get_device(this: *mut c_void, device: *mut *mut c_void) {
    if device.is_null() {
        return;
    }
    if this.is_null() {
        // SAFETY: `device` is non-null.
        unsafe { *device = std::ptr::null_mut() };
        return;
    }
    // SAFETY: `this` is non-null and points to a valid `GameInputReadingObject`.
    let obj = unsafe { &*(this as *const GameInputReadingObject) };
    if obj.device.is_null() {
        // SAFETY: `device` is non-null.
        unsafe { *device = std::ptr::null_mut() };
        return;
    }
    let dev_ptr = obj.device as *mut c_void;
    // SAFETY: `obj.device` holds an active ref owned by this reading; `device` is writable.
    unsafe {
        gid_add_ref(dev_ptr);
        *device = dev_ptr;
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
            left_trigger: (f32::from(gp.left_trigger) / 255.0).clamp(0.0, 1.0),
            right_trigger: (f32::from(gp.right_trigger) / 255.0).clamp(0.0, 1.0),
            left_thumbstick_x: (f32::from(gp.thumb_lx) / 32767.0).clamp(-1.0, 1.0),
            left_thumbstick_y: (f32::from(gp.thumb_ly) / 32767.0).clamp(-1.0, 1.0),
            right_thumbstick_x: (f32::from(gp.thumb_rx) / 32767.0).clamp(-1.0, 1.0),
            right_thumbstick_y: (f32::from(gp.thumb_ry) / 32767.0).clamp(-1.0, 1.0),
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
    let obj = Box::new(GameInputObject::new());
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
