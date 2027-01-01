//! Descriptor heaps, CBV/SRV/UAV/RTV/DSV/sampler views, and descriptor copying.

mod copy;
mod heaps;
mod resolve;
mod sampler;
mod views;

pub(super) use crate::format_name::format_name;

#[allow(unused_imports)]
#[cfg(not(test))]
pub(super) use copy::{DescriptorCopyChunk, copy_host_descriptor_chunks};
#[cfg(test)]
pub(crate) use copy::{DescriptorCopyChunk, copy_host_descriptor_chunks};
pub(super) use copy::{
    dev_copy_descriptors, dev_copy_descriptors_simple, write_shader_descriptor,
    write_shader_descriptor_with_buffer_meta, write_shader_descriptor_with_uav_subresource,
};
#[allow(unused_imports)]
pub(super) use heaps::{create_descriptor_heap_inner_with_probe, validate_descriptor_heap_desc};
pub(super) use heaps::{
    dev_create_descriptor_heap, dev_get_descriptor_handle_increment_size, is_valid_node_mask,
};
#[allow(unused_imports)]
pub(super) use resolve::{
    DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
    DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
};
pub(super) use resolve::{
    ResolvedUavSubresource, acquire_inline_texture_view, acquire_resource_child_view,
    depth_stencil_plane_srv_format, resolve_descriptor_destination,
    resolve_dual_uav_storage_format, resolve_non_dual_depth_srv_format,
    resolve_or_auto_import_xbox_host_address, resolve_uav_texture_subresource,
    resolve_uav_texture_view_dimension, srv_aspect_for_format,
};
pub(super) use sampler::{dev_create_sampler, dev_create_sampler2};
pub(super) use views::{
    dev_create_constant_buffer_view, dev_create_depth_stencil_view, dev_create_render_target_view,
    dev_create_shader_resource_view, dev_create_unordered_access_view, is_valid_rtas_srv_location,
};
