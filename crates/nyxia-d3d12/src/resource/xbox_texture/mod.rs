//! Guest UMA backing metadata and asynchronous staging-upload helpers for Xbox placed textures.

mod batch;
mod guest_backing;
mod layout;
mod staging;

pub(crate) use batch::{PreparedTextureUpload, TextureUploadBatch};
#[cfg(test)]
pub(crate) use guest_backing::SPARE_IDLE;
pub(crate) use guest_backing::XboxTextureGuestBacking;
#[allow(unused_imports)]
pub(super) use guest_backing::XboxTextureUploadState;
pub(crate) use guest_backing::arriving_counts;
pub(crate) use guest_backing::report_upload_failure;
#[allow(unused_imports)]
pub(crate) use layout::has_any_nonzero_byte;
pub(crate) use layout::{
    XboxTextureLayout, XboxTextureSubresourceLayout, compute_xbox_texture_layout,
};
pub(crate) use staging::{
    BATCH_STAGING_CHUNK_BYTES, MAX_POOLED_STAGING_BUFFERS, MAX_POOLED_STAGING_BYTES,
    XboxTextureStagingReaper,
};
#[allow(unused_imports)]
pub(crate) use staging::{MAX_INFLIGHT_STAGING_BUFFERS, MAX_INFLIGHT_STAGING_BYTES};
#[cfg(test)]
pub(crate) use staging::{
    MAX_POOLED_CMDLISTS_PER_KIND, MAX_POOLED_SNAPSHOT_BUFFERS, MAX_POOLED_SNAPSHOT_BYTES,
    MIN_POOLED_SNAPSHOT_BYTES, POOL_IDLE, STAGING_REUSE_MAX_FACTOR,
};
