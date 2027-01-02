//! Measurement-only byte accounting for the D3D12 layer (`#1155`).
//!
//! Always-on counters are atomic adds and subtracts tied to the owning value's lifetime. The
//! walks behind [`snapshot_memory_ledger`] run only when a caller asks for a snapshot. Nothing
//! here changes allocation, eviction, admission or rendering.

mod baselines;
mod blobs;
mod intervals;
mod live;
mod nonblocking;
mod objects;
mod overlap;
mod resource_textures;
mod snapshot;
mod tiles;

#[cfg(test)]
mod tests;

pub use crate::cmdlist::{ShadowArenaWalk, ShadowOriginWalk};

pub(crate) use self::baselines::{BaselineCounters, SpareBytes, TrackedBytes};
pub use self::blobs::SpirvReleaseStats;
pub(crate) use self::blobs::{BlobLedger, PendingBlobCharge, PrivateCopyCharge, SpirvCharge};
pub(crate) use self::live::LiveObject;
pub use self::live::LiveObjectWalk;
pub use self::nonblocking::{
    MemoryLedgerBusy, TryAllocationOriginQuery, TryVirtualAllocationQuery,
    try_snapshot_memory_ledger, try_snapshot_memory_ledger_with_origin,
};
pub(crate) use self::objects::register_shader_cache;
pub use self::objects::{PendingFreeWalk, ShaderCacheWalk, ViewWalk};
pub use self::overlap::{InlineOverlapWalk, KeyFieldDiffs, OverlapClass};
pub use self::resource_textures::ResourceTextureWalk;
pub(crate) use self::resource_textures::{
    ResourceTextureLedger, ResourceTextureTicket, TextureClass, TextureRecord,
};
pub use self::snapshot::{
    D3d12MemorySnapshot, ImportedGuestWalk, InlineTextureWalk, snapshot_memory_ledger,
    snapshot_memory_ledger_with_origin,
};
pub(crate) use self::snapshot::{
    DeviceProbe, InlineCacheLedger, InlineKeyFields, InlineLedgerEntry, register_device,
};
pub(crate) use self::tiles::{TILE_BYTES, TILES_PER_BLOCK, TileBitmap, TileRecord};
