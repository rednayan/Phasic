//! App-wide keyboard shortcuts that map to an `AppCmd` or plot action.  Pure
//! key → action tables, so every platform's bindings are unit-testable on any host.

use eframe::egui::{Event, Key, Modifiers};

/// An edit-history step requested from the keyboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum History { Undo, Redo }

/// High-level non-history keyboard actions resolved from a single key press.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyAction {
    // ── Command chords (Ctrl / Cmd) ───────────────────────────────────────────
    Export,
    OpenFile,
    ToggleSidebar,
    // ── Plot navigation & display ─────────────────────────────────────────────
    PanLeft { page: bool },
    PanRight { page: bool },
    ChUp { page: bool },
    ChDown { page: bool },
    GoStart,
    GoEnd,
    AmpUp,
    AmpDown,
    // ── Annotations, modes & rapid clinical marking ───────────────────────────
    PrevAnnotation,
    NextAnnotation,
    DeleteSelected,
    Escape,
    ToggleAnnotate,
    ToggleCrop,
    QuickMark,
    /// Rapid single-key clinical/expert label stamp (`0..=8` for keys `1`–`9` in Annotate mode).
    QuickStamp(usize),
    ToggleShortcuts,
}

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

/// Classify a non-history key press into a [`KeyAction`].  Returns `None` for
/// unbound chords or AltGr combinations.
pub(crate) fn classify_key(
    key:           Key,
    mods:          Modifiers,
    mac:           bool,
    annotate_mode: bool,
) -> Option<KeyAction> {
    if mods.alt {
        return None;
    }
    // Command chords (Ctrl on Linux/Windows, Cmd on macOS).
    if mods.command {
        if (mac && mods.ctrl) || mods.shift {
            return None;
        }
        return match key {
            Key::S => Some(KeyAction::Export),
            Key::O => Some(KeyAction::OpenFile),
            Key::B => Some(KeyAction::ToggleSidebar),
            _      => None,
        };
    }
    if mods.ctrl {
        return None;
    }
    match key {
        Key::ArrowLeft    => Some(KeyAction::PanLeft { page: mods.shift }),
        Key::ArrowRight   => Some(KeyAction::PanRight { page: mods.shift }),
        Key::ArrowUp      => Some(KeyAction::ChUp { page: mods.shift }),
        Key::ArrowDown    => Some(KeyAction::ChDown { page: mods.shift }),
        Key::PageUp       => Some(KeyAction::ChUp { page: true }),
        Key::PageDown     => Some(KeyAction::ChDown { page: true }),
        Key::Home         => Some(KeyAction::GoStart),
        Key::End          => Some(KeyAction::GoEnd),
        Key::Plus | Key::Equals => Some(KeyAction::AmpUp),
        Key::Minus        => Some(KeyAction::AmpDown),
        Key::OpenBracket  => Some(KeyAction::PrevAnnotation),
        Key::CloseBracket => Some(KeyAction::NextAnnotation),
        Key::Delete | Key::Backspace => Some(KeyAction::DeleteSelected),
        Key::Escape       => Some(KeyAction::Escape),
        Key::F1 | Key::Questionmark => Some(KeyAction::ToggleShortcuts),
        Key::Slash if mods.shift    => Some(KeyAction::ToggleShortcuts),
        Key::A if !mods.shift => Some(KeyAction::ToggleAnnotate),
        Key::C if !mods.shift => Some(KeyAction::ToggleCrop),
        Key::M if !mods.shift => Some(KeyAction::QuickMark),
        Key::Num1 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(0)),
        Key::Num2 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(1)),
        Key::Num3 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(2)),
        Key::Num4 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(3)),
        Key::Num5 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(4)),
        Key::Num6 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(5)),
        Key::Num7 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(6)),
        Key::Num8 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(7)),
        Key::Num9 if !mods.shift && annotate_mode => Some(KeyAction::QuickStamp(8)),
        _ => None,
    }
}

/// Grouped human-readable keyboard shortcut reference for the `?` cheat-sheet modal.
pub(crate) fn shortcut_groups(mac: bool) -> Vec<(&'static str, Vec<(String, &'static str)>)> {
    let m = if mac { "Cmd" } else { "Ctrl" };
    let redo = if mac { "Cmd+Shift+Z".to_string() } else { "Ctrl+Shift+Z / Ctrl+Y".to_string() };
    vec![
        ("Navigation", vec![
            ("← / →".into(),          "Pan left / right (25% window)"),
            ("Shift + ← / →".into(),  "Step full page / epoch (100% window)"),
            ("↑ / ↓".into(),          "Scroll channels up / down (Shift: page)"),
            ("PageUp / PageDn".into(),"Scroll one page of channels"),
            ("Home / End".into(),     "Jump to start / end (Live: return to live edge)"),
            ("Scroll / Drag".into(),  "Zoom time / Pan (Middle or Shift+drag in Edit modes)"),
        ]),
        ("Display & Amplitude", vec![
            ("+ / −".into(),          "Increase / decrease trace amplitude"),
            ("Shift + Scroll".into(), "Fine-tune trace amplitude"),
            ("Alt + Scroll".into(),   "Scroll channels smoothly"),
            (format!("{m}+B"),        "Toggle left inspector sidebar"),
        ]),
        ("Annotations & Rapid Marking", vec![
            ("A".into(),              "Toggle Annotate mode (click: add, drag: span/move/resize)"),
            ("C".into(),              "Toggle Crop mode (drag to keep region)"),
            ("M".into(),              "Quick-drop active label at pointer (or view center)"),
            ("1 – 9".into(),          "Rapid single-key stamp from quick-label preset (Annotate mode)"),
            ("[ / ]".into(),          "Jump to previous / next annotation (respects filter)"),
            ("Del / Backspace".into(),"Delete selected annotation or crop region"),
            ("Esc".into(),            "Cancel drag, exit Annotate/Crop mode, or close modal"),
        ]),
        ("Files & History", vec![
            (format!("{m}+O"),        "Open biosignal file(s)"),
            (format!("{m}+S"),        "Export focused recording"),
            (format!("{m}+Z"),        "Undo last edit"),
            (redo,                    "Redo edit"),
            ("? / F1".into(),         "Show / hide this keyboard shortcuts reference"),
        ]),
    ]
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

    #[test]
    fn classify_key_maps_navigation_marking_and_command_chords() {
        assert_eq!(classify_key(Key::S, CTRL, LINUX, false), Some(KeyAction::Export));
        assert_eq!(classify_key(Key::O, CMD, MAC, false), Some(KeyAction::OpenFile));
        assert_eq!(classify_key(Key::B, CTRL, LINUX, false), Some(KeyAction::ToggleSidebar));
        // Ctrl+A / Ctrl+C must NOT trigger bare A / C mode toggles.
        assert_eq!(classify_key(Key::A, CTRL, LINUX, false), None);
        assert_eq!(classify_key(Key::C, CTRL, LINUX, false), None);
        assert_eq!(classify_key(Key::A, Modifiers::NONE, LINUX, false), Some(KeyAction::ToggleAnnotate));
        assert_eq!(classify_key(Key::C, Modifiers::NONE, LINUX, false), Some(KeyAction::ToggleCrop));
        assert_eq!(classify_key(Key::M, Modifiers::NONE, LINUX, false), Some(KeyAction::QuickMark));
        // Arrows & Shift+Arrows (epoch stepping).
        assert_eq!(classify_key(Key::ArrowRight, Modifiers::NONE, LINUX, false), Some(KeyAction::PanRight { page: false }));
        assert_eq!(classify_key(Key::ArrowRight, Modifiers::SHIFT, LINUX, false), Some(KeyAction::PanRight { page: true }));
        assert_eq!(classify_key(Key::OpenBracket, Modifiers::NONE, LINUX, false), Some(KeyAction::PrevAnnotation));
        assert_eq!(classify_key(Key::CloseBracket, Modifiers::NONE, LINUX, false), Some(KeyAction::NextAnnotation));
        assert_eq!(classify_key(Key::Backspace, Modifiers::NONE, MAC, false), Some(KeyAction::DeleteSelected));
        assert_eq!(classify_key(Key::Escape, Modifiers::NONE, LINUX, true), Some(KeyAction::Escape));
        assert_eq!(classify_key(Key::Questionmark, Modifiers::SHIFT, LINUX, false), Some(KeyAction::ToggleShortcuts));
        assert_eq!(classify_key(Key::F1, Modifiers::NONE, LINUX, false), Some(KeyAction::ToggleShortcuts));
        // Digits 1–9 only trigger rapid stamping in Annotate mode.
        assert_eq!(classify_key(Key::Num1, Modifiers::NONE, LINUX, false), None);
        assert_eq!(classify_key(Key::Num1, Modifiers::NONE, LINUX, true), Some(KeyAction::QuickStamp(0)));
        assert_eq!(classify_key(Key::Num9, Modifiers::NONE, LINUX, true), Some(KeyAction::QuickStamp(8)));
        // AltGr chords are ignored.
        assert_eq!(classify_key(Key::S, CTRL_ALT, LINUX, false), None);
    }
}
