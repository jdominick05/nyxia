//! The part of the bound targets that all of them have.
//!
//! D3D12 accepts targets of different sizes together, a depth buffer smaller than the colour
//! target for instance, and draws where all of them have texels. A host pass takes the size of its
//! first target unless it is told otherwise, and refuses one that does not reach that far.

use gantry_host_api::command::{Rect, ScissorRect};
use gantry_host_api::{GpuResult, HostGpu, TextureId};

use super::Recording;

/// The area that every one of `targets` (texture and mip level) has, or `None` when the first
/// has no more than that and a pass may take its size.
pub(in crate::cmdlist) fn common_area(
    host: &dyn HostGpu,
    targets: &[(TextureId, u32)],
) -> Option<Rect> {
    if targets.len() < 2 {
        return None;
    }
    let mut sizes = targets.iter().filter_map(|&(texture, mip)| {
        let desc = host.texture_desc(texture).ok()?;
        let level = |size: u32| size.checked_shr(mip).unwrap_or(0).max(1);
        Some((level(desc.width), level(desc.height)))
    });
    let first = sizes.next()?;
    let common = sizes.fold(first, |all, one| (all.0.min(one.0), all.1.min(one.1)));
    (common != first).then(|| Rect::new(0, 0, common.0, common.1))
}

/// `scissor` without what lies outside `area`.
fn clip(scissor: ScissorRect, area: Rect) -> ScissorRect {
    let span = |start: i32, size: u32, from: u32, len: u32| {
        let low = i64::from(start).max(i64::from(from));
        let high = (i64::from(start) + i64::from(size)).min(i64::from(from) + i64::from(len));
        // Both ends lie inside the area, or the span is empty.
        let size = u32::try_from(high - low).unwrap_or(0);
        let low = if size == 0 { i64::from(from) } else { low };
        (i32::try_from(low).unwrap_or(0), size)
    };
    let (x, width) = span(scissor.x, scissor.width, area.x, area.width);
    let (y, height) = span(scissor.y, scissor.height, area.y, area.height);
    ScissorRect {
        x,
        y,
        width,
        height,
    }
}

impl Recording {
    /// Give the scissors to the host. A pass smaller than its first target must not be drawn
    /// outside of, so there they are clipped.
    pub(in crate::cmdlist) fn send_scissors(
        &mut self,
        host: &dyn HostGpu,
        cmd: gantry_host_api::CommandListId,
    ) -> GpuResult<()> {
        let Some(area) = self.bound_common_area.filter(|_| self.in_pass) else {
            host.set_scissors(cmd, &self.scissors)?;
            self.push_current_scissors();
            return Ok(());
        };
        let clipped: Vec<ScissorRect> = self.scissors.iter().map(|&s| clip(s, area)).collect();
        host.set_scissors(cmd, &clipped)?;
        self.push_replay_op(super::super::replay_log::ReplayOpRef::SetScissors(&clipped));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{Format, TextureDesc, TextureUsage};

    fn rect(x: i32, y: i32, width: u32, height: u32) -> ScissorRect {
        ScissorRect {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn targets_of_different_size_share_the_smaller_area() {
        let host = MockHost::new();
        let target = |width, height| {
            let usage = TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            };
            let mut desc = TextureDesc::texture_2d(width, height, Format::R8G8B8A8Unorm, usage);
            desc.mip_levels = 3;
            host.create_texture(&desc).unwrap()
        };
        let (large, wide, small) = (target(64, 64), target(128, 32), target(16, 16));
        let area = |targets: &[(TextureId, u32)]| common_area(&host, targets);

        assert_eq!(area(&[(large, 0)]), None);
        assert_eq!(area(&[(large, 0), (large, 0)]), None);
        // The first target decides on its own when it is the smallest.
        assert_eq!(area(&[(small, 0), (large, 0)]), None);
        assert_eq!(
            area(&[(large, 0), (small, 0)]),
            Some(Rect::new(0, 0, 16, 16))
        );
        assert_eq!(
            area(&[(large, 0), (wide, 0)]),
            Some(Rect::new(0, 0, 64, 32))
        );
        // It is the bound mip level that counts.
        assert_eq!(area(&[(small, 0), (large, 2)]), None);
        assert_eq!(area(&[(small, 0), (small, 1)]), Some(Rect::new(0, 0, 8, 8)));
    }

    #[test]
    fn scissors_are_clipped_to_the_area() {
        let area = Rect::new(0, 0, 64, 32);
        assert_eq!(clip(rect(8, 4, 8, 8), area), rect(8, 4, 8, 8));
        assert_eq!(clip(rect(0, 0, 128, 128), area), rect(0, 0, 64, 32));
        assert_eq!(clip(rect(-8, 16, 16, 100), area), rect(0, 16, 8, 16));
        assert_eq!(clip(rect(64, 0, 8, 8), area), rect(0, 0, 0, 8));
        assert_eq!(clip(rect(-9, 0, 8, 8), area), rect(0, 0, 0, 8));
        assert_eq!(clip(rect(i32::MAX, 0, u32::MAX, 8), area).width, 0);
    }
}
