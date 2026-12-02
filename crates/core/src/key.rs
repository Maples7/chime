//! Typed `macOS` virtual key representation replacing raw hexadecimal key codes across the
//! IME session state machine.

use serde::{Deserialize, Serialize};

/// Typed `macOS` virtual key classification decoded from [`KeyEvent::key_code`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VirtualKey {
    /// Return / Enter (`0x24`).
    Return,
    /// Tab (`0x30`).
    Tab,
    /// Space bar (`0x31`).
    Space,
    /// Backspace / Delete (`0x33`).
    Delete,
    /// Escape (`0x35`).
    Escape,
    /// Page Up (`0x74`).
    PageUp,
    /// Page Down (`0x79`).
    PageDown,
    /// Left Arrow (`0x7B`).
    Left,
    /// Right Arrow (`0x7C`).
    Right,
    /// Down Arrow (`0x7D`).
    Down,
    /// Up Arrow (`0x7E`).
    Up,
    /// Any other hardware virtual key code.
    Other(u16),
}

impl VirtualKey {
    /// Converts a raw `macOS` hardware virtual key code into [`Self`].
    #[must_use]
    pub const fn from_code(code: u16) -> Self {
        match code {
            0x24 => Self::Return,
            0x30 => Self::Tab,
            0x31 => Self::Space,
            0x33 => Self::Delete,
            0x35 => Self::Escape,
            0x74 => Self::PageUp,
            0x79 => Self::PageDown,
            0x7B => Self::Left,
            0x7C => Self::Right,
            0x7D => Self::Down,
            0x7E => Self::Up,
            other => Self::Other(other),
        }
    }
}

/// Key event passed across the FFI boundary from `macOS` `InputMethodKit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyEvent {
    /// Printable ASCII byte (`0` when non-ASCII special key such as Arrow/PageUp).
    pub ascii_char: u8,
    /// `macOS` virtual key code (`0x24` Return, `0x30` Tab, `0x31` Space, `0x33` Delete,
    /// `0x35` Escape, `0x7B..0x7E` Arrows, `0x74`/`0x79` PageUp/Down).
    pub key_code: u16,
    /// True if Shift is held.
    pub shift: bool,
    /// True if Command, Control, or Option is held.
    pub has_command_or_ctrl: bool,
    /// True if `macOS` `IsSecureEventInputEnabled()` is active (password / `sudo` field).
    pub secure_input: bool,
}

impl KeyEvent {
    /// Returns the typed [`VirtualKey`] for `self.key_code`.
    #[must_use]
    pub const fn virtual_key(&self) -> VirtualKey {
        VirtualKey::from_code(self.key_code)
    }
}
