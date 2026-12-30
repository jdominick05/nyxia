// SPDX-License-Identifier: AGPL-3.0-or-later
//! The blend state of one render target of a pipeline description.
//!
//! An integer target is never blended, but a description may still enable
//! blending for it, as when one blend state covers several targets. The host
//! refuses such a pipeline, so blending is turned off for that target alone:
//! its write mask and the other targets stay as described. A float format the
//! device cannot blend is left to the host to refuse.

use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::pipeline::{BlendState, ColorWriteMask};
use gantry_host_api::resource::Format;

use crate::types::{D3D12_RENDER_TARGET_BLEND_DESC, d3d12_rt_blend_to_gantry};

/// Targets whose blend was turned off, over the run.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// The host blend state and write mask of a target of `format`.
pub(super) fn target_blend(
    desc: &D3D12_RENDER_TARGET_BLEND_DESC,
    format: Format,
) -> (BlendState, ColorWriteMask) {
    let (blend, write_mask) = d3d12_rt_blend_to_gantry(desc);
    if !(blend.enabled && format.is_integer()) {
        return (blend, write_mask);
    }
    let count = DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 4 || count.is_power_of_two() {
        eprintln!("[nyxia-d3d12] integer_target_blend_off format={format:?} count={count}");
    }
    (BlendState::replace(), write_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blending() -> D3D12_RENDER_TARGET_BLEND_DESC {
        D3D12_RENDER_TARGET_BLEND_DESC {
            blend_enable: 1,
            render_target_write_mask: 1,
            ..Default::default()
        }
    }

    #[test]
    fn an_integer_target_does_not_blend_and_keeps_its_write_mask() {
        for format in [Format::R8Uint, Format::R32Uint] {
            let (blend, mask) = target_blend(&blending(), format);
            assert_eq!(
                (blend, mask.bits()),
                (BlendState::replace(), 1),
                "{format:?}"
            );
        }
    }

    #[test]
    fn a_float_or_unorm_target_blends_as_described() {
        for format in [Format::R32Float, Format::B8G8R8A8Unorm] {
            let want = d3d12_rt_blend_to_gantry(&blending());
            assert_eq!(target_blend(&blending(), format), want, "{format:?}");
            assert!(want.0.enabled);
        }
    }
}
