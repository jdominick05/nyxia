//! Clean-room virtual controller and event queue [`HostInput`] backend.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::error::{OsError, OsResult};
use crate::stubs::{HostInput, InputEvent};

/// Maximum number of virtual controller slots supported by [`VirtualInput`].
pub const MAX_GAMEPAD_SLOTS: usize = 4;

/// Thread-safe snapshot of a single virtual gamepad slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GamepadState {
    /// Whether a controller is currently connected in this slot.
    pub connected: bool,
    /// Monotonically incremented state packet counter.
    pub packet_number: u32,
    /// Platform-neutral digital button bitmask.
    pub buttons: u32,
    /// Analog left trigger (`0..=255`).
    pub left_trigger: u8,
    /// Analog right trigger (`0..=255`).
    pub right_trigger: u8,
    /// Left thumbstick X axis (`-32768..=32767`).
    pub thumb_lx: i16,
    /// Left thumbstick Y axis (`-32768..=32767`).
    pub thumb_ly: i16,
    /// Right thumbstick X axis (`-32768..=32767`).
    pub thumb_rx: i16,
    /// Right thumbstick Y axis (`-32768..=32767`).
    pub thumb_ry: i16,
}

#[derive(Debug, Default)]
struct VirtualInputState {
    pads: [GamepadState; MAX_GAMEPAD_SLOTS],
    events: VecDeque<InputEvent>,
}

/// Thread-safe virtual input backend implementing [`HostInput`].
#[derive(Debug, Default)]
pub struct VirtualInput {
    state: Mutex<VirtualInputState>,
}

impl VirtualInput {
    /// Create a new [`VirtualInput`] with 4 disconnected gamepad slots and an empty event queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn validate_slot(slot: u8) -> OsResult<usize> {
        let idx = usize::from(slot);
        if idx >= MAX_GAMEPAD_SLOTS {
            return Err(OsError::InvalidArgument(
                "gamepad slot index must be in 0..4",
            ));
        }
        Ok(idx)
    }

    /// Update the connection status of controller `slot` (`0..4`).
    pub fn set_gamepad_connected(&self, slot: u8, connected: bool) -> OsResult<()> {
        let idx = Self::validate_slot(slot)?;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let pad = &mut guard.pads[idx];
        pad.connected = connected;
        if !connected {
            pad.buttons = 0;
            pad.left_trigger = 0;
            pad.right_trigger = 0;
            pad.thumb_lx = 0;
            pad.thumb_ly = 0;
            pad.thumb_rx = 0;
            pad.thumb_ry = 0;
        }
        pad.packet_number = pad.packet_number.wrapping_add(1);
        Ok(())
    }

    /// Replace the state of controller `slot` (`0..4`), advancing its `packet_number`.
    ///
    /// If `buttons` changed while connected, enqueues an [`InputEvent::GamepadButtons`] event.
    pub fn set_gamepad_state(&self, slot: u8, mut next: GamepadState) -> OsResult<()> {
        let idx = Self::validate_slot(slot)?;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let prev = guard.pads[idx];
        next.packet_number = prev.packet_number.wrapping_add(1);
        let buttons_changed = next.buttons != prev.buttons;
        guard.pads[idx] = next;
        if buttons_changed {
            guard.events.push_back(InputEvent::GamepadButtons {
                pad: slot,
                buttons: next.buttons,
            });
        }
        Ok(())
    }

    /// Read the current [`GamepadState`] snapshot for controller `slot` (`0..4`).
    pub fn gamepad_state(&self, slot: u8) -> OsResult<GamepadState> {
        let idx = Self::validate_slot(slot)?;
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard.pads[idx])
    }

    /// Inject an [`InputEvent`] into the pending event queue.
    pub fn push_event(&self, event: InputEvent) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let InputEvent::GamepadButtons { pad, buttons } = event
            && usize::from(pad) < MAX_GAMEPAD_SLOTS
        {
            let slot = &mut guard.pads[usize::from(pad)];
            slot.connected = true;
            slot.buttons = buttons;
            slot.packet_number = slot.packet_number.wrapping_add(1);
        }
        guard.events.push_back(event);
    }

    /// Number of queued input events waiting to be polled.
    #[must_use]
    pub fn pending_event_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .len()
    }
}

impl HostInput for VirtualInput {
    fn poll_events(&self, out: &mut Vec<InputEvent>) -> OsResult<usize> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let count = guard.events.len();
        out.extend(guard.events.drain(..));
        Ok(count)
    }
}

/// Merge a physical hardware [`GamepadState`] with a keyboard-emulated overlay.
///
/// Digital buttons are combined with bitwise OR, `connected` is true if either
/// source is connected, and analog triggers/thumbsticks come from `hw` when a
/// physical controller is connected (otherwise from `kb`).
#[must_use]
pub fn merge_gamepad_with_keyboard(hw: GamepadState, kb: GamepadState) -> GamepadState {
    GamepadState {
        connected: hw.connected || kb.connected,
        packet_number: if hw.connected {
            hw.packet_number
        } else {
            kb.packet_number
        },
        buttons: hw.buttons | kb.buttons,
        left_trigger: if hw.connected {
            hw.left_trigger
        } else {
            kb.left_trigger
        },
        right_trigger: if hw.connected {
            hw.right_trigger
        } else {
            kb.right_trigger
        },
        thumb_lx: if hw.connected {
            hw.thumb_lx
        } else {
            kb.thumb_lx
        },
        thumb_ly: if hw.connected {
            hw.thumb_ly
        } else {
            kb.thumb_ly
        },
        thumb_rx: if hw.connected {
            hw.thumb_rx
        } else {
            kb.thumb_rx
        },
        thumb_ry: if hw.connected {
            hw.thumb_ry
        } else {
            kb.thumb_ry
        },
    }
}

#[cfg(windows)]
mod platform_gamepad {
    use super::{GamepadState, MAX_GAMEPAD_SLOTS};
    use windows_sys::Win32::Foundation::{ERROR_SUCCESS, FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

    #[repr(C)]
    #[derive(Default)]
    struct RawXInputGamepad {
        buttons: u16,
        left_trigger: u8,
        right_trigger: u8,
        thumb_lx: i16,
        thumb_ly: i16,
        thumb_rx: i16,
        thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Default)]
    struct RawXInputState {
        packet_number: u32,
        gamepad: RawXInputGamepad,
    }

    type XInputGetStateFn = unsafe extern "system" fn(u32, *mut RawXInputState) -> u32;

    /// Clean-room host physical gamepad poller backed by dynamically loaded XInput on Windows.
    pub struct HostGamepadPoller {
        module: HMODULE,
        get_state: Option<XInputGetStateFn>,
    }

    // SAFETY: `XInputGetState` is thread-safe for concurrent polling and `module` is only
    // unloaded in `Drop` when `&mut self` has exclusive ownership.
    unsafe impl Send for HostGamepadPoller {}
    // SAFETY: `XInputGetState` takes a slot index and caller-owned output buffer with no
    // unsynchronized shared mutation inside `HostGamepadPoller`.
    unsafe impl Sync for HostGamepadPoller {}

    impl std::fmt::Debug for HostGamepadPoller {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("HostGamepadPoller")
                .field("available", &self.get_state.is_some())
                .finish()
        }
    }

    impl Default for HostGamepadPoller {
        fn default() -> Self {
            Self::new()
        }
    }

    impl HostGamepadPoller {
        /// Dynamically load `xinput1_4.dll` (falling back to `xinput9_1_0.dll`) and
        /// resolve `XInputGetState`.
        #[must_use]
        pub fn new() -> Self {
            for dll in [
                b"xinput1_4.dll\0".as_slice(),
                b"xinput9_1_0.dll\0".as_slice(),
            ] {
                // SAFETY: `dll` is a static null-terminated ASCII DLL name.
                let module = unsafe { LoadLibraryA(dll.as_ptr()) };
                if module.is_null() {
                    continue;
                }
                // SAFETY: `module` is a valid loaded library handle and `"XInputGetState\0"`
                // is a static null-terminated ASCII symbol name.
                let proc = unsafe { GetProcAddress(module, b"XInputGetState\0".as_ptr()) };
                if let Some(addr) = proc {
                    // SAFETY: `XInputGetState` matches `extern "system" fn(u32, *mut RawXInputState) -> u32`.
                    let get_state: XInputGetStateFn = unsafe { std::mem::transmute(addr) };
                    return Self {
                        module,
                        get_state: Some(get_state),
                    };
                }
                // SAFETY: `module` was returned by `LoadLibraryA` and is not stored.
                unsafe {
                    FreeLibrary(module);
                }
            }
            Self {
                module: std::ptr::null_mut(),
                get_state: None,
            }
        }

        /// Poll physical XInput controller slots `0..4`.
        ///
        /// Disconnected slots or unavailable XInput DLLs return [`GamepadState::default()`].
        #[must_use]
        pub fn poll_slots(&self) -> [GamepadState; MAX_GAMEPAD_SLOTS] {
            let mut out = [GamepadState::default(); MAX_GAMEPAD_SLOTS];
            let Some(get_state) = self.get_state else {
                return out;
            };
            for (idx, slot_out) in out.iter_mut().enumerate() {
                let mut raw = RawXInputState::default();
                // SAFETY: `idx < 4` and `raw` is a valid initialized `RawXInputState` buffer.
                let status = unsafe { get_state(idx as u32, &mut raw) };
                if status == ERROR_SUCCESS {
                    *slot_out = GamepadState {
                        connected: true,
                        packet_number: raw.packet_number,
                        buttons: u32::from(raw.gamepad.buttons),
                        left_trigger: raw.gamepad.left_trigger,
                        right_trigger: raw.gamepad.right_trigger,
                        thumb_lx: raw.gamepad.thumb_lx,
                        thumb_ly: raw.gamepad.thumb_ly,
                        thumb_rx: raw.gamepad.thumb_rx,
                        thumb_ry: raw.gamepad.thumb_ry,
                    };
                }
            }
            out
        }
    }

    impl Drop for HostGamepadPoller {
        fn drop(&mut self) {
            if !self.module.is_null() {
                // SAFETY: `self.module` was obtained from `LoadLibraryA` and is freed once here.
                unsafe {
                    FreeLibrary(self.module);
                }
                self.module = std::ptr::null_mut();
                self.get_state = None;
            }
        }
    }
}

#[cfg(not(windows))]
mod platform_gamepad {
    use super::{GamepadState, MAX_GAMEPAD_SLOTS};

    /// Clean-room host physical gamepad poller (no-op returning disconnected slots on non-Windows).
    #[derive(Debug, Default)]
    pub struct HostGamepadPoller;

    impl HostGamepadPoller {
        /// Create a new non-Windows no-op [`HostGamepadPoller`].
        #[must_use]
        pub fn new() -> Self {
            Self
        }

        /// Return 4 disconnected [`GamepadState`] slots.
        #[must_use]
        pub fn poll_slots(&self) -> [GamepadState; MAX_GAMEPAD_SLOTS] {
            [GamepadState::default(); MAX_GAMEPAD_SLOTS]
        }
    }
}

pub use platform_gamepad::HostGamepadPoller;
