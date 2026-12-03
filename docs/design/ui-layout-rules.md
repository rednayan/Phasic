# Phasic UI Layout & Spacing System (Permanent Rule)

Every UI element in Phasic — existing and upcoming — **must** obey this layout system. All constants and primitives live in `src/ui/theme.rs` (single source of truth). Do not invent ad-hoc margins, hardcoded pixel subtractions, or unframed control bars.

## 1. Spacing Rhythm (`theme::space`)

| Token | Value | Use |
|---|---|---|
| `space::XS` | `2 px` | Tight inline pairing, minimal list-row vertical gap |
| `space::SM` | `4 px` | Label-to-value pair gap, compact sub-section separation |
| `space::GAP` | `6 px` | Standard vertical row spacing, chip/pill gap, compact bar vertical gap |
| `space::MD` | `8 px` | Standard horizontal sibling spacing (`item_spacing.x`), left inspector section margin |
| `space::LG` | `12 px` | Major section separation |
| `space::XL` | `16 px` | Empty-state / canvas breathing room |
| `space::BAR_PAD_X` | `10 px` | Horizontal inner padding of every pane control bar and toolbar |
| `space::BAR_PAD_Y` | `6 px` | Vertical inner padding of every pane control bar and toolbar |
| `space::PAD_X` | `10 px` | Horizontal inner padding of framed cards and side-panel drawer bodies |
| `space::PAD_Y` | `8 px` | Vertical inner padding of framed cards and outer vertical clearance |

## 2. Uniform Control Geometry

- **Bar control height:** `theme::CONTROL_H = 26.0 px`. Every `Button`, `ComboBox`, `menu_button`, `DragValue`, `TextEdit`, and `theme::segmented` switch shares this height.
- **Chip / pill height:** `theme::CHIP_H = 24.0 px`.
- **Corner radii:** `theme::RADIUS = 6.0 px` for buttons, cards, and panels; `theme::RADIUS_SM = 4.0 px` for chips, pills, badges, and swatches.
- **Hairline borders:** `theme::BORDER_W = 1.0 px` (`theme::border()` resting, `theme::accent()` hovered/active).

## 3. Mandatory Primitives

| UI Pattern | Required Helper (`src/ui/theme.rs`) | Never Do |
|---|---|---|
| Pane control bar / sub-bar | `theme::pane_bar` or `theme::pane_bar_wrapped` | Raw `ui.horizontal` directly inside `pane_ui` (clips against tab bar & splitters) |
| Divider between bar groups | `theme::bar_divider(ui)` | Raw `ui.separator()` in horizontal bars (stretches full height into borders) |
| Binary / multi-choice bar switch | `theme::segmented` or `theme::segmented_tips` | Bare adjacent `ui.selectable_value` calls (`dB` / `Linear`, `Fixed` / `Knee`) |
| Framed summary card in an analysis pane | `theme::pane_card(ui, ...)` | Raw `Frame::none()` flush with pane splitters or colliding with plots |
| Framed sub-module inside a drawer | `theme::card(ui, ...)` | Hand-rolled card frames with mismatched margins |
| Clickable filter / preset chip | `theme::chip_toggle(ui, label, active, dot)` | Mixing `selectable_label` with custom painted pills of different heights |
| Non-breaking 2-part data pill | `theme::chip_kv(ui, key, kcol, val, vcol)` | Ad-hoc painted rects or wrapping mid-pill |
| Inline row status / flag badge | `theme::chip_badge(ui, label, tint)` | Hardcoded RGB pills or Unicode symbols (`●`, `⚑`) that render as tofu |
| Right tool drawer body | `theme::drawer_body(ui, ...)` (applied automatically by `tools_panel::section`) | 0 px edge-flush drawer content or hardcoded width subtractions like `- 10.0` |

## 4. Overflow & Width Stability Rules

- **No hardcoded remaining-width guesses:** Use `ui.allocate_ui_with_layout(vec2(ui.available_width(), CONTROL_H), Layout::right_to_left(Align::Center), ...)` for trailing action buttons + stretching input/label cells so side panels never creep wider across frames.
- **Wrap narrow bars:** Use `horizontal_wrapped` inside `theme::pane_bar` so narrow split panes wrap cleanly instead of clipping right-aligned controls.
- **No tofu glyphs:** Always use `egui_phosphor::regular::*` icons or vector painter shapes (`circle_filled`, `line_segment`), never raw Unicode geometric symbols (`●`, `▬`, `⚑`, `▸`, `✓`, `✗`). Never apply `.monospace()` to strings containing `egui_phosphor` icons (Phosphor glyphs are only registered on `FontFamily::Proportional`).
