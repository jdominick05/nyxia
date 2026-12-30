//! Resource/buffer/texture copies, clears (RTV/DSV/UAV), and MSAA resolve handlers.

mod clears;
mod copies;
mod footprint;
mod mips;
mod rects;
mod resolve;
mod texel;
mod uav_clear;

pub(super) use clears::{cmd_clear_depth_stencil_view, cmd_clear_render_target_view};
pub(super) use copies::{cmd_copy_buffer_region, cmd_copy_resource, cmd_copy_texture_region};
pub(super) use resolve::cmd_resolve_subresource;
pub(super) use texel::align_up_u64;
#[allow(unused_imports)]
pub(super) use texel::{
    f32_to_f16_bits, f32_to_ufloat_bits, pack_uav_clear_texel_float, pack_uav_clear_texel_uint,
};
pub(super) use uav_clear::{
    cmd_clear_unordered_access_view_float, cmd_clear_unordered_access_view_uint,
};
