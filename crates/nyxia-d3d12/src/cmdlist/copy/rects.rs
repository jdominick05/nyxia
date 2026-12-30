//! Rectangle clipping and full-view coverage helpers for D3D12 RTV, DSV, and UAV clears.

use crate::trace::{CopyPath, record_copy_path};
use crate::types::D3D12_RECT;
use gantry_host_api::command::Rect;
use std::collections::HashSet;

/// Maximum number of clipped rectangles evaluated by the exact 2D cell-coverage sweep.
///
/// Beyond this bound, [`rects_cover_whole_view`] falls back to checking whether any single
/// clipped rectangle covers the whole view, avoiding quadratic work on pathological inputs while
/// remaining exact on individual rectangle clears.
const MAX_EXACT_COVERAGE_RECTS: usize = 256;

/// How many rectangles of one clear are honoured. Each records a render pass of its own, or a
/// staging buffer for a UAV.
pub(super) const MAX_CLEAR_RECTS: usize = 1024;

/// Clip D3D12 clear rectangles to `[0, width) x [0, height)`, discarding empty, inverted, and
/// out-of-bounds rectangles as well as exact duplicates while preserving order.
///
/// A rectangle that covers the view stands alone. Otherwise the first [`MAX_CLEAR_RECTS`] are
/// kept and the rest are counted: a clear may reach less than was asked, never more.
pub(super) fn clip_d3d12_rects(rects: &[D3D12_RECT], width: u32, height: u32) -> Vec<Rect> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let max_x = i64::from(width);
    let max_y = i64::from(height);
    let full = Rect::new(0, 0, width, height);
    let mut out = Vec::new();
    let mut kept = HashSet::new();
    let mut over_bound = false;
    for r in rects {
        let x0 = i64::from(r.left).clamp(0, max_x) as u32;
        let y0 = i64::from(r.top).clamp(0, max_y) as u32;
        let x1 = i64::from(r.right).clamp(0, max_x) as u32;
        let y1 = i64::from(r.bottom).clamp(0, max_y) as u32;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let clipped = Rect::new(x0, y0, x1 - x0, y1 - y0);
        if clipped == full {
            return vec![full];
        }
        if out.len() < MAX_CLEAR_RECTS {
            if kept.insert(clipped) {
                out.push(clipped);
            }
        } else {
            over_bound |= !kept.contains(&clipped);
        }
    }
    if over_bound {
        record_copy_path(CopyPath::ClearRectsOverBound);
    }
    out
}

/// Return `true` when the union of `clipped` rectangles covers every texel in
/// `[0, width) x [0, height)`.
///
/// Callers must pass rectangles already clipped to `[0, width) x [0, height)` with non-zero
/// width and height (such as the output of [`clip_d3d12_rects`]).
pub(super) fn rects_cover_whole_view(clipped: &[Rect], width: u32, height: u32) -> bool {
    if width == 0 || height == 0 || clipped.is_empty() {
        return false;
    }
    let full = Rect::new(0, 0, width, height);
    if clipped.contains(&full) {
        return true;
    }
    if clipped.len() == 1 || clipped.len() > MAX_EXACT_COVERAGE_RECTS {
        return false;
    }

    let mut xs = Vec::with_capacity(clipped.len() * 2);
    let mut ys = Vec::with_capacity(clipped.len() * 2);
    for r in clipped {
        xs.push(r.x);
        xs.push(r.x.saturating_add(r.width));
        ys.push(r.y);
        ys.push(r.y.saturating_add(r.height));
    }
    xs.sort_unstable();
    xs.dedup();
    ys.sort_unstable();
    ys.dedup();

    if xs.first() != Some(&0)
        || xs.last() != Some(&width)
        || ys.first() != Some(&0)
        || ys.last() != Some(&height)
    {
        return false;
    }

    for x_pair in xs.windows(2) {
        let (x0, x1) = (x_pair[0], x_pair[1]);
        for y_pair in ys.windows(2) {
            let (y0, y1) = (y_pair[0], y_pair[1]);
            let covered = clipped.iter().any(|r| {
                r.x <= x0
                    && r.x.saturating_add(r.width) >= x1
                    && r.y <= y0
                    && r.y.saturating_add(r.height) >= y1
            });
            if !covered {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texel(x: i32) -> D3D12_RECT {
        D3D12_RECT {
            left: x,
            top: 0,
            right: x + 1,
            bottom: 1,
        }
    }

    #[test]
    fn a_long_rectangle_list_is_bounded_and_never_widened() {
        // Twice the bound, each twice over: repeats are dropped and the first ones are kept.
        let mut rects: Vec<D3D12_RECT> = (0..2 * MAX_CLEAR_RECTS as i32)
            .flat_map(|x| [texel(x), texel(x)])
            .collect();
        let clipped = clip_d3d12_rects(&rects, 4096, 4);
        assert_eq!(clipped.len(), MAX_CLEAR_RECTS);
        assert_eq!(clipped[1], Rect::new(1, 0, 1, 1));
        assert!(!rects_cover_whole_view(&clipped, 4096, 4));

        // A rectangle over the whole view counts wherever it is in the list.
        rects.push(D3D12_RECT {
            left: -1,
            top: -1,
            right: 8192,
            bottom: 8,
        });
        assert_eq!(
            clip_d3d12_rects(&rects, 4096, 4),
            [Rect::new(0, 0, 4096, 4)]
        );
    }
}
