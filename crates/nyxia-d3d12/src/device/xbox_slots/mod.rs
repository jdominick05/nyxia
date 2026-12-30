//! Xbox-origin extended device slots and `ID3D12DeviceX` handlers.

mod commands;
pub(crate) mod committed;
mod frame_events;
mod pipelines;
mod resources;
mod views;
mod virtual_memory;

pub(crate) use frame_events::dev_xbox_wait_frame_event_x;
pub(crate) use pipelines::{
    dev_xbox_create_compute_pipeline_state_x, dev_xbox_create_pipeline_state,
};
pub(crate) use resources::{
    dev_xbox_create_committed_resource3, dev_xbox_create_placed_resource_x,
};

pub(super) use commands::{dev_xbox_create_command_list_x, dev_xbox_create_command_queue_x};
pub(super) use committed::dev_xbox_committed_resource_slot76;
#[allow(unused_imports)]
pub(super) use frame_events::allocate_frame_pipeline_token;
pub(super) use frame_events::{dev_xbox_schedule_frame_event_x, dev_xbox_set_frame_interval_x};
#[allow(unused_imports)]
pub(super) use resources::{compute_placed_buffer_import_size, xbox_slot133_dual_depth_uav_desc};
#[allow(unused_imports)]
pub(super) use views::{XboxCreateSrvXTrace, xbox_create_shader_resource_view_x_inner};
pub(super) use views::{
    dev_xbox_create_sampler_x, dev_xbox_create_shader_resource_view_x,
    dev_xbox_create_unordered_access_view_x,
};
pub(super) use virtual_memory::dev_xbox_map_virtual_memory_x;
