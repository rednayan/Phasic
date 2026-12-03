//! Window / taskbar icon, rasterised from an SVG once at startup.
//!
//! **To swap the icon:** point [`ICON_SVG`] at a different file in
//! `assets/icons/` and rebuild — that's the whole swap.  Any valid SVG works; it
//! is rendered to a square RGBA bitmap and handed to the windowing system.

use eframe::egui;

/// The app-icon SVG — the navy tile with heavier strokes (design system §2).
/// The `≤20px` `phasic-mark-small.svg` is a separate concern (favicon-scale) and
/// not used here; a desktop taskbar/dock downsamples from this 256px raster.
pub const ICON_SVG: &[u8] = include_bytes!("../../assets/icons/phasic-app-icon.svg");

/// Brand mark SVGs for in-app placement (welcome header, etc.) on light (`Bench`)
/// and dark (`Console`) grounds.
pub const MARK_LIGHT_SVG: &[u8] = include_bytes!("../../assets/icons/phasic-mark.svg");
pub const MARK_DARK_SVG:  &[u8] = include_bytes!("../../assets/icons/phasic-mark-dark.svg");

/// Side length (px) of the rasterised icon.  A multiple of 4 (egui asks for that);
/// 256 is a good source size for taskbar/dock, which downscale as needed.
const ICON_PX: u32 = 256;

/// Rasterise an embedded brand mark SVG into an [`egui::TextureHandle`], cached in
/// `ctx` per ground (`dark: bool`) so it renders once and swaps cleanly on theme toggle.
pub fn brand_mark_texture(ctx: &egui::Context, dark: bool) -> Option<egui::TextureHandle> {
    let cache_id = egui::Id::new(("phasic_brand_mark_tex", dark));
    if let Some(tex) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(cache_id)) {
        return Some(tex);
    }
    use resvg::{tiny_skia, usvg};
    let svg = if dark { MARK_DARK_SVG } else { MARK_LIGHT_SVG };
    let px = 128u32;
    let tree = usvg::Tree::from_data(svg, &usvg::Options::default()).ok()?;
    let mut pixmap = tiny_skia::Pixmap::new(px, px)?;
    let size = tree.size();
    let scale = (px as f32 / size.width()).min(px as f32 / size.height());
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pixmap.as_mut());
    let img = egui::ColorImage::from_rgba_premultiplied([px as usize, px as usize], pixmap.data());
    let name = if dark { "phasic_mark_dark" } else { "phasic_mark_light" };
    let tex = ctx.load_texture(name, img, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(cache_id, tex.clone()));
    Some(tex)
}

/// Rasterise [`ICON_SVG`] into an [`egui::IconData`] for the window/taskbar.
///
/// Returns `None` if the SVG can't be parsed or the pixmap can't be allocated —
/// the app then just launches with the platform default icon rather than failing.
pub fn load() -> Option<egui::IconData> {
    use resvg::{tiny_skia, usvg};

    let tree = usvg::Tree::from_data(ICON_SVG, &usvg::Options::default()).ok()?;
    let mut pixmap = tiny_skia::Pixmap::new(ICON_PX, ICON_PX)?;

    // Fit the SVG's own viewBox into the square target, preserving aspect (the
    // brand tile is already square, so this is uniform scale).
    let size = tree.size();
    let scale = (ICON_PX as f32 / size.width()).min(ICON_PX as f32 / size.height());
    let transform = tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // tiny-skia stores *premultiplied* RGBA; `egui::IconData` wants straight
    // (unmultiplied) alpha, so divide the colour back out on the anti-aliased
    // edge pixels (the rounded corners), where 0 < a < 255.
    let mut rgba = pixmap.take();
    for px in rgba.chunks_exact_mut(4) {
        let a = px[3] as u32;
        if a > 0 && a < 255 {
            px[0] = (px[0] as u32 * 255 / a).min(255) as u8;
            px[1] = (px[1] as u32 * 255 / a).min(255) as u8;
            px[2] = (px[2] as u32 * 255 / a).min(255) as u8;
        }
    }

    Some(egui::IconData { rgba, width: ICON_PX, height: ICON_PX })
}

#[cfg(test)]
mod tests {
    use super::{load, ICON_PX};

    #[test]
    fn icon_rasterises_to_navy_tile_with_rounded_corners() {
        let icon = load().expect("brand SVG should parse and render");
        assert_eq!(icon.width, ICON_PX);
        assert_eq!(icon.height, ICON_PX);
        assert_eq!(icon.rgba.len(), (ICON_PX * ICON_PX * 4) as usize);

        let at = |x: u32, y: u32| {
            let i = ((y * ICON_PX + x) * 4) as usize;
            [icon.rgba[i], icon.rgba[i + 1], icon.rgba[i + 2], icon.rgba[i + 3]]
        };
        // Centre sits on the navy background (#1B3A4B): opaque, dark, blue-leaning.
        let [r, g, b, a] = at(ICON_PX / 2, ICON_PX / 2);
        assert_eq!(a, 255, "centre should be opaque, not transparent");
        assert!(r < 140 && g < 140 && b < 160 && b >= r, "centre isn't navy: {r},{g},{b}");
        // The top-left corner is outside the rounded tile → fully transparent
        // (proves the SVG actually rendered and the alpha/demultiply path ran).
        assert_eq!(at(0, 0)[3], 0, "corner should be transparent (rounded tile)");
    }
}
