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
