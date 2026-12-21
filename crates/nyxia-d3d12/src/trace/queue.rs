//! Command-queue skip and present-readback diagnostic traces.

use std::fmt::Write as _;
use std::sync::atomic::AtomicU32;

use super::{d3d12_trace_enabled, take_saturating_trace_budget};

/// Process-wide cap on `queue_cmdlist_skipped` trace lines.
pub(super) const QUEUE_CMDLIST_SKIPPED_TRACE_CAP: u32 = 16;

/// Pure formatter for a skipped command-list submission trace line.
///
/// Accepts only a static reason string and scalar counts; never formats pointers or paths.
#[must_use]
pub fn format_queue_cmdlist_skipped_trace(reason: &'static str, index: u32, count: u32) -> String {
    format!("[nyxia-d3d12] queue_cmdlist_skipped reason={reason} index={index} count={count}")
}

/// Emit one skipped command-list submission trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_queue_cmdlist_skipped(reason: &'static str, index: u32, count: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, QUEUE_CMDLIST_SKIPPED_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_queue_cmdlist_skipped_trace(reason, index, count)
    );
}

/// Returns `true` when `frame_index` is one of the bounded `present_readback` sample frames.
#[must_use]
pub const fn should_trace_present_readback_frame(frame_index: u64) -> bool {
    matches!(frame_index, 0 | 100 | 500 | 1000 | 2000)
}

/// Compute `(max_rgb, max_alpha)` across all complete 4-byte RGBA8 pixels in `rgba8`.
///
/// Trailing incomplete bytes are ignored; exits early once both maxima reach `255`.
#[must_use]
pub fn rgba8_max_channels(rgba8: &[u8]) -> (u8, u8) {
    let mut max_rgb = 0u8;
    let mut max_alpha = 0u8;
    for px in rgba8.chunks_exact(4) {
        let rgb = px[0].max(px[1]).max(px[2]);
        if rgb > max_rgb {
            max_rgb = rgb;
        }
        if px[3] > max_alpha {
            max_alpha = px[3];
        }
        if max_rgb == u8::MAX && max_alpha == u8::MAX {
            break;
        }
    }
    (max_rgb, max_alpha)
}

/// Pure formatter for a bounded `present_readback` channel-maxima diagnostic trace line.
#[must_use]
pub fn format_present_readback_sample_trace(
    frame_index: u64,
    width: u32,
    height: u32,
    max_rgb: u8,
    max_alpha: u8,
) -> String {
    format_present_readback_sample_trace_with_meta(
        frame_index,
        width,
        height,
        max_rgb,
        max_alpha,
        None,
        None,
    )
}

/// Pure formatter for a bounded `present_readback` trace line with optional opaque host
/// texture ID and tracked layout/state token.
#[must_use]
pub(crate) fn format_present_readback_sample_trace_with_meta(
    frame_index: u64,
    width: u32,
    height: u32,
    max_rgb: u8,
    max_alpha: u8,
    tex_id: Option<u64>,
    tex_state: Option<&'static str>,
) -> String {
    let mut line = format!(
        "[nyxia-d3d12] present_readback frame={frame_index} dims={width}x{height} max_rgb={max_rgb} max_alpha={max_alpha}"
    );
    if let Some(id) = tex_id {
        let _ = write!(&mut line, " tex_id={id}");
    }
    if let Some(state) = tex_state {
        let _ = write!(&mut line, " state={state}");
    }
    line
}

/// Emit one `present_readback` sample trace line on frames `0`, `100`, `500`, `1000`, and `2000`
/// when `NYXIA_TRACE_D3D12` is active.
///
/// Returns immediately without scanning `rgba8` when tracing is disabled or on non-sampled frames.
pub fn trace_present_readback_sample(frame_index: u64, width: u32, height: u32, rgba8: &[u8]) {
    trace_present_readback_sample_with_meta(frame_index, width, height, rgba8, None, None);
}

/// Emit one `present_readback` sample trace line with optional opaque host texture ID and tracked
/// resource state token on sampled frames when `NYXIA_TRACE_D3D12` is active.
///
/// Returns immediately without scanning `rgba8` or allocating when tracing is disabled or on
/// non-sampled frames.
pub(crate) fn trace_present_readback_sample_with_meta(
    frame_index: u64,
    width: u32,
    height: u32,
    rgba8: &[u8],
    tex_id: Option<u64>,
    tex_state: Option<&'static str>,
) {
    if !d3d12_trace_enabled() || !should_trace_present_readback_frame(frame_index) {
        return;
    }
    let (max_rgb, max_alpha) = rgba8_max_channels(rgba8);
    eprintln!(
        "{}",
        format_present_readback_sample_trace_with_meta(
            frame_index,
            width,
            height,
            max_rgb,
            max_alpha,
            tex_id,
            tex_state,
        )
    );
}
