//! Non-blocking on-demand memory ledger walk for live read-only inspection.
//!
//! Uses `try_lock` / `try_read` on every D3D12 registry, cache, shadow arena, and reaper lock
//! so a caller (such as the local debug channel) never waits on recording, submission, or
//! presentation locks. Returns [`MemoryLedgerBusy`] naming the contended lock instead.

use std::collections::HashSet;
use std::sync::TryLockError;
use std::sync::atomic::Ordering;

use crate::cmdlist::try_walk_shadow_arenas;
use crate::exports::{GuestAllocationOrigin, GuestVirtualAllocation};
use crate::shader_word_store::decompression_totals;

use super::blobs::BlobLedger;
use super::live::live_objects;
use super::objects::{PendingFreeWalk, ViewWalk, try_walk_shader_caches};
use super::overlap;
use super::resource_textures;
use super::snapshot::{
    D3d12MemorySnapshot, DEVICES, DeviceProbe, ImportedGuestWalk, add_inline_cache,
    aggregate_inline, count_inside_resources,
};

/// Contended lock reported by [`try_snapshot_memory_ledger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryLedgerBusy {
    /// Short, stable description of the lock that was held.
    pub reason: &'static str,
}

/// Non-blocking guest virtual-memory page query: returns `Ok(info)` when the VM read lock was
/// acquired immediately, or `Err(MemoryLedgerBusy)` when a writer currently holds it.
pub type TryVirtualAllocationQuery<'a> =
    dyn Fn(usize) -> Result<Option<GuestVirtualAllocation>, MemoryLedgerBusy> + 'a;

/// Non-blocking guest allocation origin query for the live imported-buffer breakdown.
pub type TryAllocationOriginQuery<'a> =
    dyn Fn(usize) -> Result<Option<GuestAllocationOrigin>, MemoryLedgerBusy> + 'a;

/// Non-blocking variant of [`super::snapshot_memory_ledger`].
///
/// Acquires every lock with `try_lock`/`try_read` and returns `Err(MemoryLedgerBusy)` immediately
/// if any lock is contended. When `try_query` is `Some`, inline-texture page readability is checked
/// through `try_query` instead of the blocking callback stored on texture backings; when `None`,
/// page-state queries are skipped rather than risking a blocking VM lock.
pub fn try_snapshot_memory_ledger(
    try_query: Option<&TryVirtualAllocationQuery<'_>>,
) -> Result<D3d12MemorySnapshot, MemoryLedgerBusy> {
    try_snapshot_memory_ledger_with_origin(try_query, None)
}

/// Non-blocking variant of [`super::snapshot_memory_ledger_with_origin`].
pub fn try_snapshot_memory_ledger_with_origin(
    try_query: Option<&TryVirtualAllocationQuery<'_>>,
    try_origin_query: Option<&TryAllocationOriginQuery<'_>>,
) -> Result<D3d12MemorySnapshot, MemoryLedgerBusy> {
    let busy = |reason: &'static str| MemoryLedgerBusy { reason };
    let devices: Vec<DeviceProbe> = {
        let mut devices = match DEVICES.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(busy("d3d12 device registry lock held")),
        };
        devices.retain(|d| !d.is_dead());
        devices.iter().map(DeviceProbe::clone_weak).collect()
    };
    let (pending, pending_unique, spirv) = BlobLedger::process().bytes();
    let (spirv_decompress_count, spirv_decompress_us) = decompression_totals();
    let shader_cache = try_walk_shader_caches().map_err(busy)?;
    let mut out = D3d12MemorySnapshot {
        spirv_release: BlobLedger::process().release_stats(),
        spirv_decompress_count,
        spirv_decompress_us,
        pending_blob_bytes: pending,
        pending_blob_unique_bytes: pending_unique,
        resolved_spirv_bytes: spirv,
        shader_cache,
        live_objects: live_objects(),
        ..D3d12MemorySnapshot::default()
    };
    let mut inline = Vec::new();
    let mut textures = Vec::new();
    let mut imports = Vec::new();
    for device in &devices {
        if let Some(baselines) = device.baselines.upgrade() {
            let (linear, tiled) = baselines.bytes();
            out.texture_baseline_linear_bytes += linear;
            out.texture_baseline_tiled_bytes += tiled;
        }
        if let Some(imported) = device.imported_guest_bytes.upgrade() {
            out.imported_guest_bytes += imported.load(Ordering::Relaxed);
        }
        if !device.import_ranges.try_collect_guest_imports(&mut imports) {
            return Err(busy("active_host_imports lock held"));
        }
        if let Some(ledger) = device.resource_textures.upgrade()
            && !ledger.try_collect(&mut textures)
        {
            return Err(busy("resource_textures ledger lock held"));
        }
        if let Some(cache) = device.inline_textures.upgrade() {
            let bound = match device.descriptors.upgrade() {
                Some(d) => d.try_texture_views_in_slots().map_err(busy)?,
                None => HashSet::new(),
            };
            let start = inline.len();
            let ledger = cache
                .try_collect_ledger_entries(&bound, &mut inline)
                .ok_or_else(|| busy("inline_texture_cache lock held"))?;
            if ledger.query.is_some()
                && let Some(query) = try_query
            {
                overlap::try_mark_unreadable(&mut inline[start..], query)?;
            }
            add_inline_cache(&ledger, &mut out.views, &mut out.pending_free);
        }
        try_add_device_objects(device, &mut out.views, &mut out.pending_free)?;
    }
    let mut imported_guest = ImportedGuestWalk::default();
    for &(base, bytes, used_as) in &imports {
        let origin = match try_origin_query {
            Some(q) => q(base)?.unwrap_or(GuestAllocationOrigin::Unknown),
            None => GuestAllocationOrigin::Unknown,
        };
        imported_guest.add(bytes, used_as, origin);
    }
    out.imported_guest = imported_guest;
    out.inline_textures = aggregate_inline(&inline);
    count_inside_resources(&mut out.inline_textures, &inline, &textures);
    out.resource_textures = resource_textures::aggregate(&textures);
    out.shadow_arena = try_walk_shadow_arenas().map_err(busy)?;
    Ok(out)
}

fn try_add_device_objects(
    device: &DeviceProbe,
    views: &mut ViewWalk,
    pending: &mut PendingFreeWalk,
) -> Result<(), MemoryLedgerBusy> {
    let busy = |reason: &'static str| MemoryLedgerBusy { reason };
    if let Some(descriptors) = device.descriptors.upgrade() {
        let counts = descriptors
            .try_token_counts()
            .ok_or_else(|| busy("descriptor_registry tokens lock held"))?;
        views.tokens_live += counts.live;
        views.tokens_texture_view += counts.texture_view;
        views.token_slots += counts.slots;
        views.tokens_refused += counts.refused;
        views.token_buffer_rows += counts.buffer_rows;
    }
    if let Some(reaper) = device.buffer_reaper.upgrade() {
        let (count, bytes) = reaper
            .try_pending_counts()
            .ok_or_else(|| busy("buffer_reaper lock held"))?;
        pending.buffers += count;
        pending.buffer_bytes += bytes;
    }
    if let Some(reaper) = device.texture_reaper.upgrade() {
        let (count, bytes, child_views) = reaper
            .try_ledger_counts()
            .ok_or_else(|| busy("texture_reaper lock held"))?;
        pending.textures += count;
        pending.texture_bytes += bytes;
        views.resource_child += child_views;
    }
    if let Some(reaper) = device.view_reaper.upgrade() {
        let count = reaper
            .try_pending_count()
            .ok_or_else(|| busy("texture_view_reaper lock held"))?;
        pending.image_views += count as u64;
    }
    if let Some(reaper) = device.staging_reaper.upgrade() {
        let (inflight, inflight_bytes, pooled, pooled_bytes) = reaper
            .try_ledger_counts()
            .ok_or_else(|| busy("staging_reaper lock held"))?;
        pending.staging_inflight += inflight;
        pending.staging_inflight_bytes += inflight_bytes;
        pending.staging_pooled += pooled;
        pending.staging_pooled_bytes += pooled_bytes;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use gantry_host_api::resource::Format;

    use super::*;
    use crate::mem_ledger::snapshot::{InlineKeyFields, InlineLedgerEntry};

    #[test]
    fn try_snapshot_memory_ledger_reports_busy_when_devices_lock_is_held() {
        let _held = DEVICES.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(
            try_snapshot_memory_ledger(None),
            Err(MemoryLedgerBusy {
                reason: "d3d12 device registry lock held"
            })
        );
    }

    #[test]
    fn try_mark_unreadable_propagates_busy_vm_query() {
        let mut entries = [InlineLedgerEntry {
            guest_va: 0x10_0000,
            guest_len: Some(4096),
            estimated_bytes: 4096,
            linear: true,
            unordered_access: false,
            in_descriptor: false,
            key: InlineKeyFields {
                dimension: 3,
                width: 64,
                height: 16,
                depth_or_array: 1,
                mip_levels: 1,
                format: Format::R8G8B8A8Unorm,
                layout: 1,
            },
            unreadable: false,
        }];
        let expected = MemoryLedgerBusy {
            reason: "kernel virtual_memory lock held",
        };
        let busy_query = |_addr: usize| Err(expected);
        assert_eq!(
            overlap::try_mark_unreadable(&mut entries, &busy_query),
            Err(expected)
        );
    }
}
