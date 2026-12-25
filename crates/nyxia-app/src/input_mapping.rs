//! Configurable, title-neutral keyboard-to-gamepad input mapping schema, presets,
//! hotkey conflict checking, and overlay label formatting.

use std::collections::HashSet;

use egui::Key;
use serde::{Deserialize, Serialize};

use crate::config::MouseReleaseShortcut;

/// Serializable subset of physical keyboard keys supported for controller rebinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindableKey {
    // Letters
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    // Digits
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    // Arrows
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    // Commands / editing
    Space,
    Enter,
    Escape,
    Tab,
    Backspace,
    Insert,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    // Left/right physical modifiers
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    // Punctuation
    Comma,
    Period,
    Slash,
    Semicolon,
    Quote,
    OpenBracket,
    CloseBracket,
    Backslash,
    Minus,
    Equals,
    Backtick,
    // Function & lock keys (included so reserved-hotkey collisions are detected explicitly)
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    ScrollLock,
}

impl BindableKey {
    /// All supported bindable keys in canonical order.
    #[cfg(test)]
    pub const ALL: &[Self] = &[
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
        Self::Q,
        Self::R,
        Self::S,
        Self::T,
        Self::U,
        Self::V,
        Self::W,
        Self::X,
        Self::Y,
        Self::Z,
        Self::Num0,
        Self::Num1,
        Self::Num2,
        Self::Num3,
        Self::Num4,
        Self::Num5,
        Self::Num6,
        Self::Num7,
        Self::Num8,
        Self::Num9,
        Self::ArrowUp,
        Self::ArrowDown,
        Self::ArrowLeft,
        Self::ArrowRight,
        Self::Space,
        Self::Enter,
        Self::Escape,
        Self::Tab,
        Self::Backspace,
        Self::Insert,
        Self::Delete,
        Self::Home,
        Self::End,
        Self::PageUp,
        Self::PageDown,
        Self::ShiftLeft,
        Self::ShiftRight,
        Self::ControlLeft,
        Self::ControlRight,
        Self::AltLeft,
        Self::AltRight,
        Self::Comma,
        Self::Period,
        Self::Slash,
        Self::Semicolon,
        Self::Quote,
        Self::OpenBracket,
        Self::CloseBracket,
        Self::Backslash,
        Self::Minus,
        Self::Equals,
        Self::Backtick,
        Self::F1,
        Self::F2,
        Self::F3,
        Self::F4,
        Self::F5,
        Self::F6,
        Self::F7,
        Self::F8,
        Self::F9,
        Self::F10,
        Self::F11,
        Self::F12,
        Self::ScrollLock,
    ];

    /// Convert to the corresponding [`egui::Key`].
    #[must_use]
    pub const fn to_egui_key(self) -> Key {
        match self {
            Self::A => Key::A,
            Self::B => Key::B,
            Self::C => Key::C,
            Self::D => Key::D,
            Self::E => Key::E,
            Self::F => Key::F,
            Self::G => Key::G,
            Self::H => Key::H,
            Self::I => Key::I,
            Self::J => Key::J,
            Self::K => Key::K,
            Self::L => Key::L,
            Self::M => Key::M,
            Self::N => Key::N,
            Self::O => Key::O,
            Self::P => Key::P,
            Self::Q => Key::Q,
            Self::R => Key::R,
            Self::S => Key::S,
            Self::T => Key::T,
            Self::U => Key::U,
            Self::V => Key::V,
            Self::W => Key::W,
            Self::X => Key::X,
            Self::Y => Key::Y,
            Self::Z => Key::Z,
            Self::Num0 => Key::Num0,
            Self::Num1 => Key::Num1,
            Self::Num2 => Key::Num2,
            Self::Num3 => Key::Num3,
            Self::Num4 => Key::Num4,
            Self::Num5 => Key::Num5,
            Self::Num6 => Key::Num6,
            Self::Num7 => Key::Num7,
            Self::Num8 => Key::Num8,
            Self::Num9 => Key::Num9,
            Self::ArrowUp => Key::ArrowUp,
            Self::ArrowDown => Key::ArrowDown,
            Self::ArrowLeft => Key::ArrowLeft,
            Self::ArrowRight => Key::ArrowRight,
            Self::Space => Key::Space,
            Self::Enter => Key::Enter,
            Self::Escape => Key::Escape,
            Self::Tab => Key::Tab,
            Self::Backspace => Key::Backspace,
            Self::Insert => Key::Insert,
            Self::Delete => Key::Delete,
            Self::Home => Key::Home,
            Self::End => Key::End,
            Self::PageUp => Key::PageUp,
            Self::PageDown => Key::PageDown,
            Self::ShiftLeft => Key::ShiftLeft,
            Self::ShiftRight => Key::ShiftRight,
            Self::ControlLeft => Key::ControlLeft,
            Self::ControlRight => Key::ControlRight,
            Self::AltLeft => Key::AltLeft,
            Self::AltRight => Key::AltRight,
            Self::Comma => Key::Comma,
            Self::Period => Key::Period,
            Self::Slash => Key::Slash,
            Self::Semicolon => Key::Semicolon,
            Self::Quote => Key::Quote,
            Self::OpenBracket => Key::OpenBracket,
            Self::CloseBracket => Key::CloseBracket,
            Self::Backslash => Key::Backslash,
            Self::Minus => Key::Minus,
            Self::Equals => Key::Equals,
            Self::Backtick => Key::Backtick,
            Self::F1 => Key::F1,
            Self::F2 => Key::F2,
            Self::F3 => Key::F3,
            Self::F4 => Key::F4,
            Self::F5 => Key::F5,
            Self::F6 => Key::F6,
            Self::F7 => Key::F7,
            Self::F8 => Key::F8,
            Self::F9 => Key::F9,
            Self::F10 => Key::F10,
            Self::F11 => Key::F11,
            Self::F12 => Key::F12,
            Self::ScrollLock => Key::ScrollLock,
        }
    }

    /// Convert from an [`egui::Key`], returning `None` for unsupported keys.
    #[must_use]
    pub const fn from_egui_key(key: Key) -> Option<Self> {
        Some(match key {
            Key::A => Self::A,
            Key::B => Self::B,
            Key::C => Self::C,
            Key::D => Self::D,
            Key::E => Self::E,
            Key::F => Self::F,
            Key::G => Self::G,
            Key::H => Self::H,
            Key::I => Self::I,
            Key::J => Self::J,
            Key::K => Self::K,
            Key::L => Self::L,
            Key::M => Self::M,
            Key::N => Self::N,
            Key::O => Self::O,
            Key::P => Self::P,
            Key::Q => Self::Q,
            Key::R => Self::R,
            Key::S => Self::S,
            Key::T => Self::T,
            Key::U => Self::U,
            Key::V => Self::V,
            Key::W => Self::W,
            Key::X => Self::X,
            Key::Y => Self::Y,
            Key::Z => Self::Z,
            Key::Num0 => Self::Num0,
            Key::Num1 => Self::Num1,
            Key::Num2 => Self::Num2,
            Key::Num3 => Self::Num3,
            Key::Num4 => Self::Num4,
            Key::Num5 => Self::Num5,
            Key::Num6 => Self::Num6,
            Key::Num7 => Self::Num7,
            Key::Num8 => Self::Num8,
            Key::Num9 => Self::Num9,
            Key::ArrowUp => Self::ArrowUp,
            Key::ArrowDown => Self::ArrowDown,
            Key::ArrowLeft => Self::ArrowLeft,
            Key::ArrowRight => Self::ArrowRight,
            Key::Space => Self::Space,
            Key::Enter => Self::Enter,
            Key::Escape => Self::Escape,
            Key::Tab => Self::Tab,
            Key::Backspace => Self::Backspace,
            Key::Insert => Self::Insert,
            Key::Delete => Self::Delete,
            Key::Home => Self::Home,
            Key::End => Self::End,
            Key::PageUp => Self::PageUp,
            Key::PageDown => Self::PageDown,
            Key::ShiftLeft => Self::ShiftLeft,
            Key::ShiftRight => Self::ShiftRight,
            Key::ControlLeft => Self::ControlLeft,
            Key::ControlRight => Self::ControlRight,
            Key::AltLeft => Self::AltLeft,
            Key::AltRight => Self::AltRight,
            Key::Comma => Self::Comma,
            Key::Period => Self::Period,
            Key::Slash => Self::Slash,
            Key::Semicolon => Self::Semicolon,
            Key::Quote => Self::Quote,
            Key::OpenBracket => Self::OpenBracket,
            Key::CloseBracket => Self::CloseBracket,
            Key::Backslash => Self::Backslash,
            Key::Minus => Self::Minus,
            Key::Equals => Self::Equals,
            Key::Backtick => Self::Backtick,
            Key::F1 => Self::F1,
            Key::F2 => Self::F2,
            Key::F3 => Self::F3,
            Key::F4 => Self::F4,
            Key::F5 => Self::F5,
            Key::F6 => Self::F6,
            Key::F7 => Self::F7,
            Key::F8 => Self::F8,
            Key::F9 => Self::F9,
            Key::F10 => Self::F10,
            Key::F11 => Self::F11,
            Key::F12 => Self::F12,
            Key::ScrollLock => Self::ScrollLock,
            _ => return None,
        })
    }

    /// Short human-readable label for Settings and the in-game overlay.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::E => "E",
            Self::F => "F",
            Self::G => "G",
            Self::H => "H",
            Self::I => "I",
            Self::J => "J",
            Self::K => "K",
            Self::L => "L",
            Self::M => "M",
            Self::N => "N",
            Self::O => "O",
            Self::P => "P",
            Self::Q => "Q",
            Self::R => "R",
            Self::S => "S",
            Self::T => "T",
            Self::U => "U",
            Self::V => "V",
            Self::W => "W",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Num0 => "0",
            Self::Num1 => "1",
            Self::Num2 => "2",
            Self::Num3 => "3",
            Self::Num4 => "4",
            Self::Num5 => "5",
            Self::Num6 => "6",
            Self::Num7 => "7",
            Self::Num8 => "8",
            Self::Num9 => "9",
            Self::ArrowUp => "Up",
            Self::ArrowDown => "Down",
            Self::ArrowLeft => "Left",
            Self::ArrowRight => "Right",
            Self::Space => "Space",
            Self::Enter => "Enter",
            Self::Escape => "Esc",
            Self::Tab => "Tab",
            Self::Backspace => "Backspace",
            Self::Insert => "Insert",
            Self::Delete => "Delete",
            Self::Home => "Home",
            Self::End => "End",
            Self::PageUp => "Page Up",
            Self::PageDown => "Page Down",
            Self::ShiftLeft => "L-Shift",
            Self::ShiftRight => "R-Shift",
            Self::ControlLeft => "L-Ctrl",
            Self::ControlRight => "R-Ctrl",
            Self::AltLeft => "L-Alt",
            Self::AltRight => "R-Alt",
            Self::Comma => ",",
            Self::Period => ".",
            Self::Slash => "/",
            Self::Semicolon => ";",
            Self::Quote => "'",
            Self::OpenBracket => "[",
            Self::CloseBracket => "]",
            Self::Backslash => "\\",
            Self::Minus => "-",
            Self::Equals => "=",
            Self::Backtick => "`",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
            Self::F6 => "F6",
            Self::F7 => "F7",
            Self::F8 => "F8",
            Self::F9 => "F9",
            Self::F10 => "F10",
            Self::F11 => "F11",
            Self::F12 => "F12",
            Self::ScrollLock => "Scroll Lock",
        }
    }
}

/// Return a human-readable reason if `key` is unconditionally reserved by an emulator hotkey.
///
/// Contextual chords (`Shift+Tab`, `Alt+Enter`) and overlay-close `Esc` are guarded in
/// `game_window.rs` instead of blocked here so standard default bindings stay conflict-free.
#[must_use]
pub const fn reserved_hotkey_reason(
    key: BindableKey,
    release_shortcut: MouseReleaseShortcut,
) -> Option<&'static str> {
    match key {
        BindableKey::F3 => Some("Performance HUD (F3)"),
        BindableKey::F11 => Some("Fullscreen (F11)"),
        BindableKey::F12 => Some("Screenshot (F12)"),
        BindableKey::F10 if matches!(release_shortcut, MouseReleaseShortcut::F10) => {
            Some("Mouse release (F10)")
        }
        BindableKey::ScrollLock if matches!(release_shortcut, MouseReleaseShortcut::ScrollLock) => {
            Some("Mouse release (Scroll Lock)")
        }
        _ => None,
    }
}

/// Return a short note when `key` participates in a guarded hotkey chord,
/// multi-key mouse-release shortcut, or bench-only page-switch shortcut.
#[must_use]
pub const fn contextual_hotkey_note(
    key: BindableKey,
    release_shortcut: MouseReleaseShortcut,
) -> Option<&'static str> {
    match key {
        BindableKey::Tab => Some("Shift+Tab opens the overlay"),
        BindableKey::Enter => Some("Alt+Enter toggles fullscreen"),
        BindableKey::Escape => Some("Closes the overlay when open"),
        BindableKey::Num0
        | BindableKey::Num1
        | BindableKey::Num2
        | BindableKey::Num3
        | BindableKey::Num4
        | BindableKey::Num5
        | BindableKey::Num6
        | BindableKey::Num7
        | BindableKey::Num8
        | BindableKey::Num9 => Some("Switches pages in benchmark mode"),
        BindableKey::ControlLeft
        | BindableKey::ControlRight
        | BindableKey::AltLeft
        | BindableKey::AltRight
            if matches!(release_shortcut, MouseReleaseShortcut::CtrlAlt) =>
        {
            Some("Part of Ctrl+Alt mouse release")
        }
        _ => None,
    }
}

/// Built-in title-neutral keyboard-to-gamepad presets plus `Custom` after any manual edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InputPreset {
    /// Default layout matching Nyxia's standard keyboard fallback bindings.
    #[default]
    StandardGamepad,
    /// Alternative keyboard layout placing primary actions near WASD and right stick on arrows.
    PcAction,
    /// User-edited layout diverging from the built-in presets.
    Custom,
}

impl InputPreset {
    /// Built-in selectable presets shown as copy-on-select buttons.
    pub const SELECTABLE: [Self; 2] = [Self::StandardGamepad, Self::PcAction];

    /// Short human-readable label for Settings badges and buttons.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StandardGamepad => "Standard Gamepad",
            Self::PcAction => "PC Action",
            Self::Custom => "Custom",
        }
    }
}

/// Individual bindable gamepad control slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlSlot {
    A,
    B,
    X,
    Y,
    Menu,
    View,
    LeftBumper,
    RightBumper,
    LeftThumb,
    RightThumb,
    LeftTrigger,
    RightTrigger,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    LeftStickUp,
    LeftStickDown,
    LeftStickLeft,
    LeftStickRight,
    RightStickUp,
    RightStickDown,
    RightStickLeft,
    RightStickRight,
    /// Optional secondary binding for `A` (defaults to `Enter` in `Standard Gamepad`).
    AAlt,
}

impl ControlSlot {
    /// Canonical priority order used during duplicate-binding normalization.
    ///
    /// Primary controls precede `AAlt` so `A` and other primary slots always win ties.
    pub const ALL: [Self; 25] = [
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::Menu,
        Self::View,
        Self::LeftBumper,
        Self::RightBumper,
        Self::LeftThumb,
        Self::RightThumb,
        Self::LeftTrigger,
        Self::RightTrigger,
        Self::DpadUp,
        Self::DpadDown,
        Self::DpadLeft,
        Self::DpadRight,
        Self::LeftStickUp,
        Self::LeftStickDown,
        Self::LeftStickLeft,
        Self::LeftStickRight,
        Self::RightStickUp,
        Self::RightStickDown,
        Self::RightStickLeft,
        Self::RightStickRight,
        Self::AAlt,
    ];

    /// Human-readable control label shown in Settings.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::AAlt => "A (Alt)",
            Self::B => "B",
            Self::X => "X",
            Self::Y => "Y",
            Self::Menu => "Menu / Start",
            Self::View => "View / Back",
            Self::LeftBumper => "LB",
            Self::RightBumper => "RB",
            Self::LeftThumb => "LS Click",
            Self::RightThumb => "RS Click",
            Self::LeftTrigger => "LT",
            Self::RightTrigger => "RT",
            Self::DpadUp => "D-Pad Up",
            Self::DpadDown => "D-Pad Down",
            Self::DpadLeft => "D-Pad Left",
            Self::DpadRight => "D-Pad Right",
            Self::LeftStickUp => "Left Stick Up",
            Self::LeftStickDown => "Left Stick Down",
            Self::LeftStickLeft => "Left Stick Left",
            Self::LeftStickRight => "Left Stick Right",
            Self::RightStickUp => "Right Stick Up",
            Self::RightStickDown => "Right Stick Down",
            Self::RightStickLeft => "Right Stick Left",
            Self::RightStickRight => "Right Stick Right",
        }
    }
}

/// Configurable keyboard-to-gamepad mapping persisted inside `GameWindowConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputMapping {
    pub preset: InputPreset,
    pub a: Option<BindableKey>,
    pub a_alt: Option<BindableKey>,
    pub b: Option<BindableKey>,
    pub x: Option<BindableKey>,
    pub y: Option<BindableKey>,
    pub menu: Option<BindableKey>,
    pub view: Option<BindableKey>,
    pub left_bumper: Option<BindableKey>,
    pub right_bumper: Option<BindableKey>,
    pub left_thumb: Option<BindableKey>,
    pub right_thumb: Option<BindableKey>,
    pub left_trigger: Option<BindableKey>,
    pub right_trigger: Option<BindableKey>,
    pub dpad_up: Option<BindableKey>,
    pub dpad_down: Option<BindableKey>,
    pub dpad_left: Option<BindableKey>,
    pub dpad_right: Option<BindableKey>,
    pub left_stick_up: Option<BindableKey>,
    pub left_stick_down: Option<BindableKey>,
    pub left_stick_left: Option<BindableKey>,
    pub left_stick_right: Option<BindableKey>,
    pub right_stick_up: Option<BindableKey>,
    pub right_stick_down: Option<BindableKey>,
    pub right_stick_left: Option<BindableKey>,
    pub right_stick_right: Option<BindableKey>,
}

impl Default for InputMapping {
    fn default() -> Self {
        Self::standard_gamepad()
    }
}

impl InputMapping {
    /// Default `Standard Gamepad` preset matching Nyxia's built-in keyboard layout.
    #[must_use]
    pub const fn standard_gamepad() -> Self {
        Self {
            preset: InputPreset::StandardGamepad,
            a: Some(BindableKey::Space),
            a_alt: Some(BindableKey::Enter),
            b: Some(BindableKey::Backspace),
            x: Some(BindableKey::X),
            y: Some(BindableKey::Y),
            menu: Some(BindableKey::Escape),
            view: Some(BindableKey::Tab),
            left_bumper: Some(BindableKey::Q),
            right_bumper: Some(BindableKey::E),
            left_thumb: Some(BindableKey::F),
            right_thumb: Some(BindableKey::H),
            left_trigger: Some(BindableKey::Z),
            right_trigger: Some(BindableKey::C),
            dpad_up: Some(BindableKey::ArrowUp),
            dpad_down: Some(BindableKey::ArrowDown),
            dpad_left: Some(BindableKey::ArrowLeft),
            dpad_right: Some(BindableKey::ArrowRight),
            left_stick_up: Some(BindableKey::W),
            left_stick_down: Some(BindableKey::S),
            left_stick_left: Some(BindableKey::A),
            left_stick_right: Some(BindableKey::D),
            right_stick_up: Some(BindableKey::I),
            right_stick_down: Some(BindableKey::K),
            right_stick_left: Some(BindableKey::J),
            right_stick_right: Some(BindableKey::L),
        }
    }

    /// Alternative title-neutral `PC Action` preset with WASD movement, right stick on arrows,
    /// and face/shoulder/trigger keys clustered under the left hand.
    #[must_use]
    pub const fn pc_action() -> Self {
        Self {
            preset: InputPreset::PcAction,
            a: Some(BindableKey::Space),
            a_alt: None,
            b: Some(BindableKey::C),
            x: Some(BindableKey::R),
            y: Some(BindableKey::F),
            menu: Some(BindableKey::Enter),
            view: Some(BindableKey::Tab),
            left_bumper: Some(BindableKey::Q),
            right_bumper: Some(BindableKey::E),
            left_thumb: Some(BindableKey::V),
            right_thumb: Some(BindableKey::B),
            left_trigger: Some(BindableKey::Z),
            right_trigger: Some(BindableKey::X),
            dpad_up: Some(BindableKey::I),
            dpad_down: Some(BindableKey::K),
            dpad_left: Some(BindableKey::J),
            dpad_right: Some(BindableKey::L),
            left_stick_up: Some(BindableKey::W),
            left_stick_down: Some(BindableKey::S),
            left_stick_left: Some(BindableKey::A),
            left_stick_right: Some(BindableKey::D),
            right_stick_up: Some(BindableKey::ArrowUp),
            right_stick_down: Some(BindableKey::ArrowDown),
            right_stick_left: Some(BindableKey::ArrowLeft),
            right_stick_right: Some(BindableKey::ArrowRight),
        }
    }

    /// Copy a built-in preset into `self` (copy-on-select; `Custom` is a no-op).
    pub fn apply_preset(&mut self, preset: InputPreset) {
        match preset {
            InputPreset::StandardGamepad => *self = Self::standard_gamepad(),
            InputPreset::PcAction => *self = Self::pc_action(),
            InputPreset::Custom => {}
        }
    }

    /// Return the currently bound key for `slot`.
    #[must_use]
    pub const fn get_slot(&self, slot: ControlSlot) -> Option<BindableKey> {
        match slot {
            ControlSlot::A => self.a,
            ControlSlot::AAlt => self.a_alt,
            ControlSlot::B => self.b,
            ControlSlot::X => self.x,
            ControlSlot::Y => self.y,
            ControlSlot::Menu => self.menu,
            ControlSlot::View => self.view,
            ControlSlot::LeftBumper => self.left_bumper,
            ControlSlot::RightBumper => self.right_bumper,
            ControlSlot::LeftThumb => self.left_thumb,
            ControlSlot::RightThumb => self.right_thumb,
            ControlSlot::LeftTrigger => self.left_trigger,
            ControlSlot::RightTrigger => self.right_trigger,
            ControlSlot::DpadUp => self.dpad_up,
            ControlSlot::DpadDown => self.dpad_down,
            ControlSlot::DpadLeft => self.dpad_left,
            ControlSlot::DpadRight => self.dpad_right,
            ControlSlot::LeftStickUp => self.left_stick_up,
            ControlSlot::LeftStickDown => self.left_stick_down,
            ControlSlot::LeftStickLeft => self.left_stick_left,
            ControlSlot::LeftStickRight => self.left_stick_right,
            ControlSlot::RightStickUp => self.right_stick_up,
            ControlSlot::RightStickDown => self.right_stick_down,
            ControlSlot::RightStickLeft => self.right_stick_left,
            ControlSlot::RightStickRight => self.right_stick_right,
        }
    }

    /// Mutably access the binding stored in `slot`.
    pub fn slot_mut(&mut self, slot: ControlSlot) -> &mut Option<BindableKey> {
        match slot {
            ControlSlot::A => &mut self.a,
            ControlSlot::AAlt => &mut self.a_alt,
            ControlSlot::B => &mut self.b,
            ControlSlot::X => &mut self.x,
            ControlSlot::Y => &mut self.y,
            ControlSlot::Menu => &mut self.menu,
            ControlSlot::View => &mut self.view,
            ControlSlot::LeftBumper => &mut self.left_bumper,
            ControlSlot::RightBumper => &mut self.right_bumper,
            ControlSlot::LeftThumb => &mut self.left_thumb,
            ControlSlot::RightThumb => &mut self.right_thumb,
            ControlSlot::LeftTrigger => &mut self.left_trigger,
            ControlSlot::RightTrigger => &mut self.right_trigger,
            ControlSlot::DpadUp => &mut self.dpad_up,
            ControlSlot::DpadDown => &mut self.dpad_down,
            ControlSlot::DpadLeft => &mut self.dpad_left,
            ControlSlot::DpadRight => &mut self.dpad_right,
            ControlSlot::LeftStickUp => &mut self.left_stick_up,
            ControlSlot::LeftStickDown => &mut self.left_stick_down,
            ControlSlot::LeftStickLeft => &mut self.left_stick_left,
            ControlSlot::LeftStickRight => &mut self.left_stick_right,
            ControlSlot::RightStickUp => &mut self.right_stick_up,
            ControlSlot::RightStickDown => &mut self.right_stick_down,
            ControlSlot::RightStickLeft => &mut self.right_stick_left,
            ControlSlot::RightStickRight => &mut self.right_stick_right,
        }
    }

    /// Bind `key` to `slot`, clearing any other slot that previously held `key` and marking
    /// [`Self::preset`] as [`InputPreset::Custom`].
    ///
    /// Returns the displaced slot, if another control had been using `key`.
    pub fn rebind_slot(&mut self, slot: ControlSlot, key: BindableKey) -> Option<ControlSlot> {
        let mut displaced = None;
        for other in ControlSlot::ALL {
            if other != slot && self.get_slot(other) == Some(key) {
                *self.slot_mut(other) = None;
                displaced = Some(other);
            }
        }
        *self.slot_mut(slot) = Some(key);
        self.preset = InputPreset::Custom;
        displaced
    }

    /// Clear `slot` to unbound (`None`) and mark [`Self::preset`] as [`InputPreset::Custom`].
    pub fn clear_slot(&mut self, slot: ControlSlot) {
        *self.slot_mut(slot) = None;
        self.preset = InputPreset::Custom;
    }

    /// Clear hard-reserved hotkey collisions and duplicate bindings in canonical priority order.
    ///
    /// Returns the list of slots that were cleared so callers (e.g. UI) can inform the user.
    pub fn normalize(&mut self, release_shortcut: MouseReleaseShortcut) -> Vec<ControlSlot> {
        let mut seen = HashSet::new();
        let mut cleared = Vec::new();
        for slot in ControlSlot::ALL {
            if let Some(key) = self.get_slot(slot) {
                if reserved_hotkey_reason(key, release_shortcut).is_some() || !seen.insert(key) {
                    *self.slot_mut(slot) = None;
                    cleared.push(slot);
                }
            }
        }
        if !cleared.is_empty() {
            self.preset = InputPreset::Custom;
        }
        cleared
    }

    /// Count how many primary control slots (excluding optional `AAlt`) are currently unbound.
    #[must_use]
    pub fn unbound_primary_count(&self) -> usize {
        ControlSlot::ALL
            .iter()
            .filter(|&&slot| slot != ControlSlot::AAlt && self.get_slot(slot).is_none())
            .count()
    }

    /// Format live control rows for the `Shift+Tab` overlay's Controller page.
    #[must_use]
    pub fn overlay_binding_rows(&self) -> Vec<(&'static str, String)> {
        fn key_label(key: Option<BindableKey>) -> &'static str {
            key.map_or("Unbound", BindableKey::label)
        }
        fn quad_label(
            up: Option<BindableKey>,
            left: Option<BindableKey>,
            down: Option<BindableKey>,
            right: Option<BindableKey>,
        ) -> String {
            if (up, left, down, right)
                == (
                    Some(BindableKey::ArrowUp),
                    Some(BindableKey::ArrowLeft),
                    Some(BindableKey::ArrowDown),
                    Some(BindableKey::ArrowRight),
                )
            {
                return "Arrow keys".to_string();
            }
            format!(
                "{} / {} / {} / {}",
                key_label(up),
                key_label(left),
                key_label(down),
                key_label(right)
            )
        }

        let a_label = match (self.a, self.a_alt) {
            (Some(p), Some(alt)) => format!("{} or {}", p.label(), alt.label()),
            (Some(p), None) => p.label().to_string(),
            (None, Some(alt)) => alt.label().to_string(),
            (None, None) => "Unbound".to_string(),
        };

        vec![
            (
                "A / B / X / Y",
                format!(
                    "{a_label} / {} / {} / {}",
                    key_label(self.b),
                    key_label(self.x),
                    key_label(self.y)
                ),
            ),
            (
                "Menu / View",
                format!("{} / {}", key_label(self.menu), key_label(self.view)),
            ),
            (
                "D-Pad",
                quad_label(
                    self.dpad_up,
                    self.dpad_left,
                    self.dpad_down,
                    self.dpad_right,
                ),
            ),
            (
                "Left Stick",
                quad_label(
                    self.left_stick_up,
                    self.left_stick_left,
                    self.left_stick_down,
                    self.left_stick_right,
                ),
            ),
            (
                "Right Stick",
                quad_label(
                    self.right_stick_up,
                    self.right_stick_left,
                    self.right_stick_down,
                    self.right_stick_right,
                ),
            ),
            (
                "LB / RB",
                format!(
                    "{} / {}",
                    key_label(self.left_bumper),
                    key_label(self.right_bumper)
                ),
            ),
            (
                "LT / RT",
                format!(
                    "{} / {}",
                    key_label(self.left_trigger),
                    key_label(self.right_trigger)
                ),
            ),
            (
                "LS / RS Click",
                format!(
                    "{} / {}",
                    key_label(self.left_thumb),
                    key_label(self.right_thumb)
                ),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindable_key_round_trips_with_egui_key() {
        for &bk in BindableKey::ALL {
            let ek = bk.to_egui_key();
            assert_eq!(BindableKey::from_egui_key(ek), Some(bk));
        }
        assert_eq!(BindableKey::from_egui_key(Key::F24), None);
    }

    #[test]
    fn built_in_presets_are_conflict_free_for_all_release_shortcuts() {
        for shortcut in MouseReleaseShortcut::ALL {
            let mut std_map = InputMapping::standard_gamepad();
            assert!(
                std_map.normalize(shortcut).is_empty(),
                "Standard Gamepad conflicted with {shortcut:?}"
            );
            assert_eq!(std_map.preset, InputPreset::StandardGamepad);
            assert_eq!(std_map.unbound_primary_count(), 0);

            let mut pc_map = InputMapping::pc_action();
            assert!(
                pc_map.normalize(shortcut).is_empty(),
                "PC Action conflicted with {shortcut:?}"
            );
            assert_eq!(pc_map.preset, InputPreset::PcAction);
            assert_eq!(pc_map.unbound_primary_count(), 0);
        }
    }

    #[test]
    fn normalize_clears_duplicates_and_reserved_hotkeys() {
        let mut mapping = InputMapping::standard_gamepad();
        mapping.b = Some(BindableKey::Space); // duplicate of A
        mapping.x = Some(BindableKey::F3); // reserved Perf HUD
        mapping.y = Some(BindableKey::F11); // reserved Fullscreen
        mapping.left_bumper = Some(BindableKey::F12); // reserved Screenshot
        mapping.right_bumper = Some(BindableKey::F10); // reserved only when release=F10
        mapping.left_thumb = Some(BindableKey::ScrollLock); // allowed when release=F10

        let cleared = mapping.normalize(MouseReleaseShortcut::F10);
        assert_eq!(
            cleared,
            vec![
                ControlSlot::B,
                ControlSlot::X,
                ControlSlot::Y,
                ControlSlot::LeftBumper,
                ControlSlot::RightBumper,
            ]
        );
        assert_eq!(mapping.a, Some(BindableKey::Space));
        assert_eq!(mapping.b, None);
        assert_eq!(mapping.x, None);
        assert_eq!(mapping.y, None);
        assert_eq!(mapping.left_bumper, None);
        assert_eq!(mapping.right_bumper, None);
        assert_eq!(mapping.left_thumb, Some(BindableKey::ScrollLock));
        assert_eq!(mapping.preset, InputPreset::Custom);

        let cleared_scroll = mapping.normalize(MouseReleaseShortcut::ScrollLock);
        assert_eq!(cleared_scroll, vec![ControlSlot::LeftThumb]);
        assert_eq!(mapping.left_thumb, None);
    }

    #[test]
    fn rebind_and_preset_copy_on_select_transition_to_custom() {
        let mut mapping = InputMapping::standard_gamepad();
        assert_eq!(mapping.preset, InputPreset::StandardGamepad);

        // Moving Space from A to B clears A and switches preset to Custom.
        let displaced = mapping.rebind_slot(ControlSlot::B, BindableKey::Space);
        assert_eq!(displaced, Some(ControlSlot::A));
        assert_eq!(mapping.a, None);
        assert_eq!(mapping.b, Some(BindableKey::Space));
        assert_eq!(mapping.preset, InputPreset::Custom);

        // Applying PC Action copies that preset cleanly.
        mapping.apply_preset(InputPreset::PcAction);
        assert_eq!(mapping, InputMapping::pc_action());

        // Clearing a slot switches to Custom.
        mapping.clear_slot(ControlSlot::X);
        assert_eq!(mapping.x, None);
        assert_eq!(mapping.preset, InputPreset::Custom);
    }

    #[test]
    fn overlay_binding_rows_reflect_defaults_presets_and_rebinds() {
        let rows = InputMapping::standard_gamepad().overlay_binding_rows();
        let joined = rows
            .iter()
            .map(|(c, k)| format!("{c}: {k}"))
            .collect::<Vec<_>>()
            .join("\n");
        for expected in [
            "A / B / X / Y: Space or Enter / Backspace / X / Y",
            "Menu / View: Esc / Tab",
            "D-Pad: Arrow keys",
            "Left Stick: W / A / S / D",
            "Right Stick: I / J / K / L",
            "LB / RB: Q / E",
            "LT / RT: Z / C",
            "LS / RS Click: F / H",
        ] {
            assert!(
                joined.contains(expected),
                "missing `{expected}` in:\n{joined}"
            );
        }

        let mut custom = InputMapping::pc_action();
        custom.clear_slot(ControlSlot::LeftTrigger);
        custom.rebind_slot(ControlSlot::A, BindableKey::G);
        let custom_rows = custom.overlay_binding_rows();
        assert_eq!(custom_rows[0].1, "G / C / R / F");
        assert_eq!(custom_rows[4].1, "Arrow keys");
        assert_eq!(custom_rows[6].1, "Unbound / X");

        custom.rebind_slot(ControlSlot::RightStickUp, BindableKey::U);
        let partial_rows = custom.overlay_binding_rows();
        assert_eq!(partial_rows[4].1, "U / Left / Down / Right");
    }

    #[test]
    fn contextual_hotkey_notes_cover_bench_digits_and_ctrl_alt_components() {
        assert!(contextual_hotkey_note(BindableKey::Num1, MouseReleaseShortcut::CtrlAlt).is_some());
        assert!(contextual_hotkey_note(BindableKey::Num0, MouseReleaseShortcut::F10).is_some());
        assert!(
            contextual_hotkey_note(BindableKey::ControlLeft, MouseReleaseShortcut::CtrlAlt)
                .is_some()
        );
        assert!(
            contextual_hotkey_note(BindableKey::AltRight, MouseReleaseShortcut::CtrlAlt).is_some()
        );
        assert_eq!(
            contextual_hotkey_note(BindableKey::ControlLeft, MouseReleaseShortcut::F10),
            None
        );
        assert_eq!(
            contextual_hotkey_note(BindableKey::G, MouseReleaseShortcut::CtrlAlt),
            None
        );
    }

    #[test]
    fn serde_round_trip_and_missing_fields_default_cleanly() {
        let mut custom = InputMapping::pc_action();
        custom.rebind_slot(ControlSlot::B, BindableKey::G);
        custom.clear_slot(ControlSlot::RightThumb);

        let json = serde_json::to_string(&custom).expect("serialize input mapping");
        let parsed: InputMapping = serde_json::from_str(&json).expect("deserialize input mapping");
        assert_eq!(parsed, custom);

        let empty: InputMapping = serde_json::from_str("{}").expect("parse empty object");
        assert_eq!(empty, InputMapping::default());
    }
}
