//! App-wide keyboard shortcuts that map to an `AppCmd`.  Pure key → action tables,
//! so every platform's bindings are unit-testable on any host.

use eframe::egui::{Event, Key, Modifiers};

/// An edit-history step requested from the keyboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum History { Undo, Redo }

/// The undo/redo action bound to `key` + `mods`, if any.  `mac` selects the macOS
/// table: Cmd+Z / Cmd+Shift+Z there; Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z elsewhere.
pub(crate) fn history_shortcut(key: Key, mods: Modifiers, mac: bool) -> Option<History> {
    // `command` is Ctrl on Linux/Windows, Cmd on macOS.  Alt excludes AltGr (= Ctrl+Alt);
    // on macOS an extra Control makes it a different chord.
    if !mods.command || mods.alt || (mac && mods.ctrl) {
        return None;
    }
    match (key, mods.shift) {
        (Key::Z, false)         => Some(History::Undo),
        (Key::Z, true)          => Some(History::Redo),
        (Key::Y, false) if !mac => Some(History::Redo),
        _                       => None,
    }
}

/// The undo/redo action a raw key event asks for.  One press is one step: OS key
/// auto-repeat (holding the chord down) and key releases are ignored.
pub(crate) fn history_from_event(event: &Event, mac: bool) -> Option<History> {
    match event {
        Event::Key { key, pressed: true, repeat: false, modifiers, .. } => history_shortcut(*key, *modifiers, mac),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINUX: bool = false;
    const MAC:   bool = true;

    // Modifiers as egui-winit fills them: `command` is Ctrl on Linux/Windows, Cmd on macOS.
    const CTRL:       Modifiers = Modifiers { ctrl: true, command: true, ..Modifiers::NONE };
    const CTRL_SHIFT: Modifiers = Modifiers { shift: true, ..CTRL };
    const CTRL_ALT:   Modifiers = Modifiers { alt: true, ..CTRL };
    const CMD:        Modifiers = Modifiers { mac_cmd: true, command: true, ..Modifiers::NONE };
    const CMD_SHIFT:  Modifiers = Modifiers { shift: true, ..CMD };
    const MAC_CTRL:   Modifiers = Modifiers { ctrl: true, ..Modifiers::NONE };

    #[test]
    fn ctrl_z_undoes_on_linux_windows() {
        assert_eq!(history_shortcut(Key::Z, CTRL, LINUX), Some(History::Undo));
    }

    #[test]
    fn ctrl_y_redoes_on_linux_windows() {
        assert_eq!(history_shortcut(Key::Y, CTRL, LINUX), Some(History::Redo));
    }

    #[test]
    fn ctrl_shift_z_redoes_on_linux_windows() {
        assert_eq!(history_shortcut(Key::Z, CTRL_SHIFT, LINUX), Some(History::Redo));
    }

    #[test]
    fn cmd_z_undoes_on_mac() {
        assert_eq!(history_shortcut(Key::Z, CMD, MAC), Some(History::Undo));
    }

    #[test]
    fn cmd_shift_z_redoes_on_mac() {
        assert_eq!(history_shortcut(Key::Z, CMD_SHIFT, MAC), Some(History::Redo));
    }

    /// Cmd+Y is not redo on macOS.
    #[test]
    fn cmd_y_does_nothing_on_mac() {
        assert_eq!(history_shortcut(Key::Y, CMD, MAC), None);
    }

    /// The Control key on macOS is not the command key.
    #[test]
    fn control_z_does_nothing_on_mac() {
        assert_eq!(history_shortcut(Key::Z, MAC_CTRL, MAC), None);
    }

    /// Cmd+Ctrl+Z is a different chord on macOS, not undo.
    #[test]
    fn cmd_ctrl_z_does_nothing_on_mac() {
        let cmd_ctrl = Modifiers { ctrl: true, ..CMD };
        assert_eq!(history_shortcut(Key::Z, cmd_ctrl, MAC), None);
        assert_eq!(history_shortcut(Key::Z, Modifiers { shift: true, ..cmd_ctrl }, MAC), None);
    }

    #[test]
    fn bare_letters_do_nothing() {
        for mac in [LINUX, MAC] {
            assert_eq!(history_shortcut(Key::Z, Modifiers::NONE,  mac), None);
            assert_eq!(history_shortcut(Key::Z, Modifiers::SHIFT, mac), None);
            assert_eq!(history_shortcut(Key::Y, Modifiers::NONE,  mac), None);
        }
    }

    /// AltGr arrives as Ctrl+Alt on Windows; AltGr+Z/Y must not touch the history.
    #[test]
    fn altgr_does_not_trigger() {
        assert_eq!(history_shortcut(Key::Z, CTRL_ALT, LINUX), None);
        assert_eq!(history_shortcut(Key::Y, CTRL_ALT, LINUX), None);
    }

    #[test]
    fn ctrl_shift_y_does_nothing() {
        assert_eq!(history_shortcut(Key::Y, CTRL_SHIFT, LINUX), None);
    }

    /// Other command chords (Save, Select-all) are left to their own handlers.
    #[test]
    fn other_command_keys_ignored() {
        assert_eq!(history_shortcut(Key::S, CTRL, LINUX), None);
        assert_eq!(history_shortcut(Key::A, CTRL, LINUX), None);
        assert_eq!(history_shortcut(Key::S, CMD,  MAC),   None);
    }

    fn key_event(key: Key, modifiers: Modifiers, pressed: bool, repeat: bool) -> Event {
        Event::Key { key, physical_key: None, pressed, repeat, modifiers }
    }

    #[test]
    fn first_press_steps_once() {
        assert_eq!(history_from_event(&key_event(Key::Z, CTRL, true, false), LINUX), Some(History::Undo));
        assert_eq!(history_from_event(&key_event(Key::Z, CMD_SHIFT, true, false), MAC), Some(History::Redo));
    }

    /// Holding the chord down makes the OS send repeat presses; they must not step again.
    #[test]
    fn auto_repeat_ignored() {
        assert_eq!(history_from_event(&key_event(Key::Z, CTRL, true, true), LINUX), None);
        assert_eq!(history_from_event(&key_event(Key::Y, CTRL, true, true), LINUX), None);
        assert_eq!(history_from_event(&key_event(Key::Z, CMD,  true, true), MAC),   None);
    }

    #[test]
    fn release_ignored() {
        assert_eq!(history_from_event(&key_event(Key::Z, CTRL, false, false), LINUX), None);
    }
}
