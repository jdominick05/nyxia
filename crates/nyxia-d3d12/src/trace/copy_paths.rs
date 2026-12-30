//! Always-on counts of the copy and clear calls whose handling depends on mips, slices, offsets
//! or rectangles, and of the subresources a `CopyResource` had to leave out.
//!
//! A line with every count is printed when one of them reaches 1, 2, 4, 8 and so on, so a run
//! that is killed still shows which of the calls a program makes.

use gantry_host_api::GpuError;
use gantry_host_api::resource::Format;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// One counted kind of copy or clear call.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CopyPath {
    /// `CopyResource` between two textures.
    Resource,
    /// The same, where the source has more than one mip or slice.
    ResourceMultiSubresource,
    /// `CopyTextureRegion` into a buffer at a non-zero `DstX`, `DstY` or `DstZ`.
    RegionToBufferOffset,
    /// `CopyTextureRegion` out of a buffer from a box that does not start at the origin.
    RegionFromBufferOrigin,
    /// `CopyTextureRegion` with an empty box, which copies nothing.
    RegionEmptyBox,
    /// A later mip or slice of a `CopyResource` that the host refused.
    SubresourceLeftOut,
    /// A clear of a texture view whose rectangles do not cover it.
    ClearPartialRects,
    /// A clear with more rectangles than are honoured.
    ClearRectsOverBound,
    /// A clear with rectangles of a view whose size the host did not give: nothing is cleared.
    ClearSizeUnknown,
}

const COUNT: usize = CopyPath::ClearSizeUnknown as usize + 1;

static COUNTS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

/// The current counts, in the order of [`CopyPath`].
pub(crate) fn copy_path_counts() -> [u64; COUNT] {
    std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed))
}

pub(crate) fn format_copy_path_counts(counts: [u64; COUNT]) -> String {
    let [
        resource,
        multi,
        to_offset,
        from_origin,
        empty_box,
        left_out,
        partial_clears,
        over_bound,
        size_unknown,
    ] = counts;
    format!(
        "[nyxia-d3d12] copy_paths resource={resource} resource_multi={multi} \
         region_to_buffer_offset={to_offset} region_from_buffer_origin={from_origin} \
         region_empty_box={empty_box} subresources_left_out={left_out} \
         clear_partial_rects={partial_clears} clear_rects_over_bound={over_bound} \
         clear_size_unknown={size_unknown}"
    )
}

pub(crate) fn record_copy_path(path: CopyPath) {
    let count = COUNTS[path as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        eprintln!("{}", format_copy_path_counts(copy_path_counts()));
    }
}

pub(crate) fn format_left_out_subresource(
    format: Format,
    mip: u32,
    slice: u32,
    reason: &GpuError,
) -> String {
    format!(
        "[nyxia-d3d12] CopyResource left out a subresource the host refused: format={format:?} \
         mip={mip} slice={slice} reason={reason}"
    )
}

/// Count a subresource that was left out, and name the first one.
pub(crate) fn record_left_out_subresource(format: Format, mip: u32, slice: u32, reason: &GpuError) {
    static NAMED: AtomicBool = AtomicBool::new(false);
    if !NAMED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "{}",
            format_left_out_subresource(format, mip, slice, reason)
        );
    }
    record_copy_path(CopyPath::SubresourceLeftOut);
}
