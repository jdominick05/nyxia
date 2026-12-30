//! Where each plane goes in the composed image.

use gantry_host_api::command::{ScissorRect, Viewport};

use crate::native_present::compute_letterbox_viewport;

use super::read::{PlaneArea, PlaneRect, area_text, floats_of};

/// The largest composed image, and the furthest a plane may reach outside it. Every desktop
/// Vulkan device takes viewports of this size.
pub(super) const MAX_EXTENT: u32 = 16_384;

/// The source rectangle to show a resource of `size` with, clipped to it, or why the plane shows
/// nothing.
pub(super) fn source_rect(
    source: PlaneArea,
    size: (u32, u32),
) -> Result<Option<PlaneRect>, String> {
    let clipped = source.rect().map(|r| r.within(PlaneRect::of(size)));
    if clipped.is_some_and(|r| given(Some(r)).is_none()) {
        return Err(format!(
            "source={} covers nothing of the resource",
            area_text(source)
        ));
    }
    Ok(clipped)
}

/// Left, top, right and bottom as fractions of the output.
pub(super) type Fractions = [f64; 4];

pub(super) const WHOLE_OUTPUT: Fractions = [0.0, 0.0, 1.0, 1.0];
/// Fractions further from zero than this are taken to be something else.
const MAX_FRACTION: f32 = 16.0;

/// A plane's destination before converting pixel coordinates into fractions of the output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Destination {
    Fractions(Fractions),
    Pixels(PlaneRect),
}

impl Destination {
    /// Express this destination as fractions of `output`.
    pub(super) fn fractions(self, output: (u32, u32)) -> Fractions {
        match self {
            Self::Fractions(fractions) => fractions,
            Self::Pixels(rect) => {
                let (width, height) = (f64::from(output.0), f64::from(output.1));
                [
                    f64::from(rect.left) / width,
                    f64::from(rect.top) / height,
                    f64::from(rect.right) / width,
                    f64::from(rect.bottom) / height,
                ]
            }
        }
    }
}

/// Parse a plane's destination without needing the output size. `None` for a destination that is
/// empty, the only one that shows nothing.
pub(super) fn parse_destination(area: PlaneArea) -> Option<(Destination, Option<&'static str>)> {
    let rect = match area {
        PlaneArea::Null => return Some((Destination::Fractions(WHOLE_OUTPUT), None)),
        PlaneArea::Unreadable => {
            return Some((
                Destination::Fractions(WHOLE_OUTPUT),
                Some("destination is unreadable: the whole output"),
            ));
        }
        PlaneArea::Rect(rect) => rect,
    };
    let floats = floats_of(rect);
    // Whole numbers of pixels read as floats are denormal or not numbers.
    if floats
        .iter()
        .all(|f| (*f == 0.0 || f.is_normal()) && f.abs() <= MAX_FRACTION)
    {
        let [left, top, right, bottom] = floats;
        return (right > left && bottom > top)
            .then(|| (Destination::Fractions(floats.map(f64::from)), None));
    }
    let pixels = [rect.left, rect.top, rect.right, rect.bottom];
    if given(Some(rect)).is_some() && pixels.iter().all(|v| v.unsigned_abs() <= MAX_EXTENT) {
        return Some((
            Destination::Pixels(rect),
            Some("destination is taken as pixels"),
        ));
    }
    Some((
        Destination::Fractions(WHOLE_OUTPUT),
        Some("destination is neither fractions nor pixels: the whole output"),
    ))
}

/// Where a plane goes in an output of `size`, and what was not understood about it. `None` for a
/// destination that is empty, the only one that shows nothing.
#[cfg(all(test, any(windows, target_os = "linux")))]
pub(super) fn destination_of(
    area: PlaneArea,
    size: (u32, u32),
) -> Option<(Fractions, Option<&'static str>)> {
    parse_destination(area).map(|(destination, odd)| (destination.fractions(size), odd))
}

/// The pixels of an image of `size` that `fractions` of it cover, rounded.
fn pixels_of(fractions: Fractions, size: (u32, u32)) -> PlaneRect {
    let [left, top, right, bottom] = fractions;
    let (width, height) = (f64::from(size.0), f64::from(size.1));
    PlaneRect {
        left: (left * width).round() as i32,
        top: (top * height).round() as i32,
        right: (right * width).round() as i32,
        bottom: (bottom * height).round() as i32,
    }
}

/// A rectangle that covers something: an empty or inverted one counts as not given.
pub(super) fn given(rect: Option<PlaneRect>) -> Option<PlaneRect> {
    rect.filter(|r| r.width() > 0 && r.height() > 0)
}

/// The part of the resource a plane shows.
pub(super) fn source_of(size: (u32, u32), source: Option<PlaneRect>) -> PlaneRect {
    let whole = PlaneRect::of(size);
    given(source)
        .and_then(|r| given(Some(r.within(whole))))
        .unwrap_or(whole)
}

/// The size of the output: the largest source.
pub(super) fn output_size(
    sources: impl Iterator<Item = ((u32, u32), Option<PlaneRect>)>,
) -> (u32, u32) {
    sources.fold((1, 1), |(width, height), (size, source)| {
        let shown = source_of(size, source);
        let (w, h) = (shown.width(), shown.height());
        (
            width.max(w.clamp(1, i64::from(MAX_EXTENT)) as u32),
            height.max(h.clamp(1, i64::from(MAX_EXTENT)) as u32),
        )
    })
}

/// The viewport and scissor that draw the source part of a resource of `size` into the
/// destination part of `output`. The viewport places the whole resource; the scissor cuts the
/// shown part out of it. `None` when nothing of the plane can be drawn.
pub(super) fn placement(
    size: (u32, u32),
    source: Option<PlaneRect>,
    destination: Fractions,
    output: (u32, u32),
) -> Option<(Viewport, ScissorRect)> {
    let source = source_of(size, source);
    let destination = given(Some(pixels_of(destination, output)))?;
    let scale_x = destination.width() as f64 / source.width() as f64;
    let scale_y = destination.height() as f64 / source.height() as f64;
    let x = f64::from(destination.left) - f64::from(source.left) * scale_x;
    let y = f64::from(destination.top) - f64::from(source.top) * scale_y;
    let width = f64::from(size.0) * scale_x;
    let height = f64::from(size.1) * scale_y;
    let limit = f64::from(MAX_EXTENT);
    let shown = destination.within(PlaneRect::of(output));
    if [x.abs(), y.abs(), width, height].iter().any(|v| *v > limit)
        || shown.width() <= 0
        || shown.height() <= 0
    {
        return None;
    }
    Some((
        Viewport {
            x: x as f32,
            y: y as f32,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        ScissorRect {
            x: shown.left,
            y: shown.top,
            width: shown.width() as u32,
            height: shown.height() as u32,
        },
    ))
}

/// Whether showing this one plane is showing its resource as it is.
pub(super) fn is_whole(
    size: (u32, u32),
    source: Option<PlaneRect>,
    destination: Fractions,
    output: (u32, u32),
) -> bool {
    size == output
        && source_of(size, source) == PlaneRect::of(size)
        && pixels_of(destination, output) == PlaneRect::of(output)
}

/// One plane that is to be drawn.
#[derive(Clone, Copy)]
pub(super) struct Draw {
    /// Its place among the planes that can be shown.
    pub(super) at: usize,
    pub(super) source: Option<PlaneRect>,
    pub(super) destination: Destination,
}

/// The size to compose at: the output's, or, when only a window takes the frame, the size the
/// presenter would scale it to, if that is smaller.
pub(super) fn composed_size(output: (u32, u32), window: Option<(u32, u32)>) -> (u32, u32) {
    window
        .and_then(|(width, height)| compute_letterbox_viewport(output.0, output.1, width, height))
        .map(|v| (v.width.round() as u32, v.height.round() as u32))
        .filter(|&(width, height)| width > 0 && height > 0 && width < output.0 && height < output.1)
        .unwrap_or(output)
}
