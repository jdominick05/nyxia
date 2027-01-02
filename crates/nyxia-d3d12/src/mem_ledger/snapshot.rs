//! Device registry and the on-demand walk behind [`snapshot_memory_ledger`].
//!
//! Devices register weak handles only. The walk takes one lock at a time, never holds one across
//! a host call, and copies plain data out before aggregating it.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Weak};

use gantry_host_api::resource::Format;

use crate::cmdlist::{ShadowArenaWalk, walk_shadow_arenas};
use crate::device::InlineTextureCache;
use crate::exports::{GuestAllocationOrigin, VirtualAllocationQueryCallback};
use crate::heap::{DeferredTextureViewReaper, DescriptorRegistry};
use crate::resource::{
    DeferredBufferReaper, DeferredTextureReaper, WeakHostImportRegistry, XboxTextureStagingReaper,
};
use crate::shader_word_store::decompression_totals;

use super::baselines::BaselineCounters;
use super::blobs::{BlobLedger, SpirvReleaseStats};
use super::intervals::union_len;
use super::live::{LiveObjectWalk, live_objects};
use super::objects::{PendingFreeWalk, ShaderCacheWalk, ViewWalk, walk_shader_caches};
use super::overlap::{self, InlineOverlapWalk};
use super::resource_textures::{
    self, ResourceTextureLedger, ResourceTextureWalk, TextureClass, TextureRecord,
};

/// Weak handles to the state of one device.
pub(crate) struct DeviceProbe {
    pub(crate) descriptors: Weak<DescriptorRegistry>,
    pub(crate) inline_textures: Weak<InlineTextureCache>,
    pub(crate) resource_textures: Weak<ResourceTextureLedger>,
    pub(crate) baselines: Weak<BaselineCounters>,
    pub(crate) imported_guest_bytes: Weak<AtomicU64>,
    pub(crate) import_ranges: WeakHostImportRegistry,
    pub(crate) buffer_reaper: Weak<DeferredBufferReaper>,
    pub(crate) texture_reaper: Weak<DeferredTextureReaper>,
    pub(crate) view_reaper: Weak<DeferredTextureViewReaper>,
    pub(crate) staging_reaper: Weak<XboxTextureStagingReaper>,
}

impl DeviceProbe {
    pub(super) fn is_dead(&self) -> bool {
        self.descriptors.strong_count() == 0
            && self.inline_textures.strong_count() == 0
            && self.resource_textures.strong_count() == 0
            && self.baselines.strong_count() == 0
            && self.imported_guest_bytes.strong_count() == 0
            && !self.import_ranges.is_alive()
    }

    pub(super) fn clone_weak(&self) -> Self {
        Self {
            descriptors: Weak::clone(&self.descriptors),
            inline_textures: Weak::clone(&self.inline_textures),
            resource_textures: Weak::clone(&self.resource_textures),
            baselines: Weak::clone(&self.baselines),
            imported_guest_bytes: Weak::clone(&self.imported_guest_bytes),
            import_ranges: self.import_ranges.clone(),
            buffer_reaper: Weak::clone(&self.buffer_reaper),
            texture_reaper: Weak::clone(&self.texture_reaper),
            view_reaper: Weak::clone(&self.view_reaper),
            staging_reaper: Weak::clone(&self.staging_reaper),
        }
    }
}

pub(super) static DEVICES: Mutex<Vec<DeviceProbe>> = Mutex::new(Vec::new());

/// Make a device's state visible to later snapshots.
pub(crate) fn register_device(probe: DeviceProbe) {
    let mut devices = DEVICES.lock().unwrap_or_else(|p| p.into_inner());
    devices.retain(|d| !d.is_dead());
    devices.push(probe);
}

/// One cached inline texture, copied out of the cache lock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InlineLedgerEntry {
    pub(crate) guest_va: u64,
    /// Guest byte length, when the entry has a tracked guest backing.
    pub(crate) guest_len: Option<u64>,
    pub(crate) estimated_bytes: u64,
    pub(crate) linear: bool,
    pub(crate) unordered_access: bool,
    /// Whether any of the entry's cached views is in a descriptor slot.
    pub(crate) in_descriptor: bool,
    /// The rest of the cache key, for classifying entries that share a guest address.
    pub(crate) key: InlineKeyFields,
    /// The guest range was not committed and readable when sampled.
    pub(crate) unreadable: bool,
}

/// Inline cache key fields other than the guest address and UAV flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InlineKeyFields {
    pub(crate) dimension: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth_or_array: u16,
    pub(crate) mip_levels: u16,
    pub(crate) format: Format,
    pub(crate) layout: u32,
}

/// What one inline cache holds besides the entries copied out of it.
#[derive(Default)]
pub(crate) struct InlineCacheLedger {
    pub(crate) live_views: u64,
    pub(crate) unindexed_views: u64,
    pub(crate) retired_views: u64,
    pub(crate) retired_textures: u64,
    pub(crate) retired_estimated_bytes: u64,
    /// Page query of the entries' guest backings, to run outside the cache lock.
    pub(crate) query: Option<VirtualAllocationQueryCallback>,
}

/// Aggregate of the inline Xbox texture cache. Byte figures are estimates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InlineTextureWalk {
    pub entries: u64,
    pub estimated_bytes: u64,
    pub distinct_guest_va: u64,
    /// Sum of the known guest ranges.
    pub guest_range_bytes: u64,
    /// Interval union of the known guest ranges.
    pub guest_union_bytes: u64,
    pub without_guest_range: u64,
    /// Entries with no cached view in any descriptor slot.
    pub unbound_entries: u64,
    pub unbound_bytes: u64,
    pub linear_entries: u64,
    pub linear_bytes: u64,
    pub tiled_entries: u64,
    pub tiled_bytes: u64,
    pub unordered_access_entries: u64,
    pub unordered_access_bytes: u64,
    /// Entries whose guest range is not committed and readable (stale or speculative).
    pub unreadable_entries: u64,
    pub unreadable_bytes: u64,
    /// Entries that are both unbound and unreadable.
    pub unbound_unreadable_entries: u64,
    pub unbound_unreadable_bytes: u64,
    /// Entries whose guest range lies within the range of one live resource texture.
    pub inside_resource_entries: u64,
    pub inside_resource_bytes: u64,
    pub overlap: InlineOverlapWalk,
}

/// Count the inline entries that copy guest memory a resource texture also covers.
pub(super) fn count_inside_resources(
    walk: &mut InlineTextureWalk,
    entries: &[InlineLedgerEntry],
    textures: &[TextureRecord],
) {
    let mut ranges: Vec<(u64, u64)> = textures
        .iter()
        .filter(|record| record.class != TextureClass::Reserved)
        .filter_map(|record| record.guest_range)
        .map(|(start, len)| (start, start.saturating_add(len)))
        .collect();
    ranges.sort_unstable();
    // `ranges[i].1` becomes the furthest end of any range starting at or before `ranges[i].0`.
    let mut furthest = 0;
    for range in &mut ranges {
        furthest = furthest.max(range.1);
        range.1 = furthest;
    }
    for entry in entries {
        let Some(len) = entry.guest_len else {
            continue;
        };
        let before = ranges.partition_point(|&(start, _)| start <= entry.guest_va);
        if before > 0 && ranges[before - 1].1 >= entry.guest_va.saturating_add(len) {
            walk.inside_resource_entries += 1;
            walk.inside_resource_bytes = walk
                .inside_resource_bytes
                .saturating_add(entry.estimated_bytes);
        }
    }
}

pub(super) fn aggregate_inline(entries: &[InlineLedgerEntry]) -> InlineTextureWalk {
    let mut walk = InlineTextureWalk::default();
    let mut addresses = Vec::with_capacity(entries.len());
    let mut ranges = Vec::with_capacity(entries.len());
    for entry in entries {
        let bytes = entry.estimated_bytes;
        walk.entries += 1;
        walk.estimated_bytes = walk.estimated_bytes.saturating_add(bytes);
        addresses.push(entry.guest_va);
        match entry.guest_len {
            Some(len) => {
                walk.guest_range_bytes = walk.guest_range_bytes.saturating_add(len);
                ranges.push((entry.guest_va, len));
            }
            None => walk.without_guest_range += 1,
        }
        if !entry.in_descriptor {
            walk.unbound_entries += 1;
            walk.unbound_bytes = walk.unbound_bytes.saturating_add(bytes);
        }
        let (count, total) = if entry.linear {
            (&mut walk.linear_entries, &mut walk.linear_bytes)
        } else {
            (&mut walk.tiled_entries, &mut walk.tiled_bytes)
        };
        *count += 1;
        *total = total.saturating_add(bytes);
        if entry.unordered_access {
            walk.unordered_access_entries += 1;
            walk.unordered_access_bytes = walk.unordered_access_bytes.saturating_add(bytes);
        }
        if entry.unreadable {
            walk.unreadable_entries += 1;
            walk.unreadable_bytes = walk.unreadable_bytes.saturating_add(bytes);
            if !entry.in_descriptor {
                walk.unbound_unreadable_entries += 1;
                walk.unbound_unreadable_bytes = walk.unbound_unreadable_bytes.saturating_add(bytes);
            }
        }
    }
    walk.overlap = overlap::classify(entries);
    addresses.sort_unstable();
    addresses.dedup();
    walk.distinct_guest_va = addresses.len() as u64;
    walk.guest_union_bytes = union_len(&mut ranges);
    walk
}

/// Live breakdown of guest-imported host buffers by `DeviceUse` and guest allocation origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportedGuestWalk {
    /// Bytes tagged with `DeviceUse::PlacedBuffer`.
    pub placed_bytes: u64,
    /// Bytes tagged with `DeviceUse::ClampedSlab` (UMA auto-import slabs).
    pub uma_bytes: u64,
    /// Bytes tagged with `DeviceUse::Other` / `TitleOrderMirror`.
    pub other_use_bytes: u64,
    /// Bytes backed by `XMemVirtualAlloc`.
    pub origin_xmem_va_bytes: u64,
    /// Bytes backed by `MEM_PHYSICAL`.
    pub origin_mem_phys_bytes: u64,
    /// Bytes backed by `XMemAllocDefault`.
    pub origin_xmem_def_bytes: u64,
    /// Bytes backed by plain `VirtualAlloc`.
    pub origin_valloc_bytes: u64,
    /// Bytes whose origin is `XMemGraphics`, `Unknown`, or unqueried.
    pub origin_other_bytes: u64,
}

impl ImportedGuestWalk {
    pub(super) fn add(
        &mut self,
        bytes: u64,
        used_as: nyxia_os::write_track::DeviceUse,
        origin: GuestAllocationOrigin,
    ) {
        match used_as {
            nyxia_os::write_track::DeviceUse::PlacedBuffer => {
                self.placed_bytes = self.placed_bytes.saturating_add(bytes);
            }
            nyxia_os::write_track::DeviceUse::ClampedSlab => {
                self.uma_bytes = self.uma_bytes.saturating_add(bytes);
            }
            nyxia_os::write_track::DeviceUse::TitleOrderMirror
            | nyxia_os::write_track::DeviceUse::Other => {
                self.other_use_bytes = self.other_use_bytes.saturating_add(bytes);
            }
        }
        match origin {
            GuestAllocationOrigin::XMemVirtualAlloc => {
                self.origin_xmem_va_bytes = self.origin_xmem_va_bytes.saturating_add(bytes);
            }
            GuestAllocationOrigin::MemPhysical => {
                self.origin_mem_phys_bytes = self.origin_mem_phys_bytes.saturating_add(bytes);
            }
            GuestAllocationOrigin::XMemAllocDefault => {
                self.origin_xmem_def_bytes = self.origin_xmem_def_bytes.saturating_add(bytes);
            }
            GuestAllocationOrigin::VirtualAlloc => {
                self.origin_valloc_bytes = self.origin_valloc_bytes.saturating_add(bytes);
            }
            GuestAllocationOrigin::XMemGraphics | GuestAllocationOrigin::Unknown => {
                self.origin_other_bytes = self.origin_other_bytes.saturating_add(bytes);
            }
        }
    }
}

pub(super) fn aggregate_imported_guest(
    entries: &[(usize, u64, nyxia_os::write_track::DeviceUse)],
    origin_query: Option<&dyn Fn(usize) -> Option<GuestAllocationOrigin>>,
) -> ImportedGuestWalk {
    let mut walk = ImportedGuestWalk::default();
    for &(base, bytes, used_as) in entries {
        let origin = origin_query
            .and_then(|q| q(base))
            .unwrap_or(GuestAllocationOrigin::Unknown);
        walk.add(bytes, used_as, origin);
    }
    walk
}

/// Everything the D3D12 layer contributes to the memory ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12MemorySnapshot {
    /// Retained CPU baselines of linear guest textures.
    pub texture_baseline_linear_bytes: u64,
    /// Retained CPU baselines of tiled guest textures.
    pub texture_baseline_tiled_bytes: u64,
    /// Bytecode held by pending translations, counted per holder.
    pub pending_blob_bytes: u64,
    /// The same bytecode counted once per digest.
    pub pending_blob_unique_bytes: u64,
    /// SPIR-V words held by resolved pipelines, counted once per allocation.
    pub resolved_spirv_bytes: u64,
    /// Words dropped after materialization, and what getting them back cost.
    pub spirv_release: SpirvReleaseStats,
    /// Every decompression of a stored module, including shader cache hits and saves.
    pub spirv_decompress_count: u64,
    pub spirv_decompress_us: u64,
    /// Guest memory currently imported as host buffers. Already part of guest committed memory.
    pub imported_guest_bytes: u64,
    /// Live breakdown of guest-imported host buffers by `DeviceUse` and guest allocation origin.
    pub imported_guest: ImportedGuestWalk,
    pub inline_textures: InlineTextureWalk,
    pub resource_textures: ResourceTextureWalk,
    pub shadow_arena: ShadowArenaWalk,
    pub shader_cache: ShaderCacheWalk,
    pub views: ViewWalk,
    pub pending_free: PendingFreeWalk,
    pub live_objects: LiveObjectWalk,
}

/// Read the counters and walk every live device. Call only when sampling.
#[must_use]
pub fn snapshot_memory_ledger() -> D3d12MemorySnapshot {
    snapshot_memory_ledger_with_origin(None)
}

/// Read the counters and walk every live device, classifying live guest host-imports via
/// `origin_query` outside the import registry lock.
#[must_use]
pub fn snapshot_memory_ledger_with_origin(
    origin_query: Option<&dyn Fn(usize) -> Option<GuestAllocationOrigin>>,
) -> D3d12MemorySnapshot {
    let devices: Vec<DeviceProbe> = {
        let mut devices = DEVICES.lock().unwrap_or_else(|p| p.into_inner());
        devices.retain(|d| !d.is_dead());
        devices.iter().map(DeviceProbe::clone_weak).collect()
    };
    let (pending, pending_unique, spirv) = BlobLedger::process().bytes();
    let (spirv_decompress_count, spirv_decompress_us) = decompression_totals();
    let mut out = D3d12MemorySnapshot {
        spirv_release: BlobLedger::process().release_stats(),
        spirv_decompress_count,
        spirv_decompress_us,
        pending_blob_bytes: pending,
        pending_blob_unique_bytes: pending_unique,
        resolved_spirv_bytes: spirv,
        shader_cache: walk_shader_caches(),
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
        device.import_ranges.collect_guest_imports(&mut imports);
        if let Some(ledger) = device.resource_textures.upgrade() {
            ledger.collect(&mut textures);
        }
        if let Some(cache) = device.inline_textures.upgrade() {
            let bound = device
                .descriptors
                .upgrade()
                .map_or_else(HashSet::new, |d| d.texture_views_in_slots());
            let start = inline.len();
            let ledger = cache.collect_ledger_entries(&bound, &mut inline);
            // The cache lock is released: page queries only see the copies.
            if let Some(query) = &ledger.query {
                overlap::mark_unreadable(&mut inline[start..], query);
            }
            add_inline_cache(&ledger, &mut out.views, &mut out.pending_free);
        }
        add_device_objects(device, &mut out.views, &mut out.pending_free);
    }
    out.imported_guest = aggregate_imported_guest(&imports, origin_query);
    out.inline_textures = aggregate_inline(&inline);
    count_inside_resources(&mut out.inline_textures, &inline, &textures);
    out.resource_textures = resource_textures::aggregate(&textures);
    out.shadow_arena = walk_shadow_arenas();
    out
}

pub(super) fn add_inline_cache(
    cache: &InlineCacheLedger,
    views: &mut ViewWalk,
    pending: &mut PendingFreeWalk,
) {
    views.inline_live += cache.live_views;
    views.inline_unindexed += cache.unindexed_views;
    views.inline_retired += cache.retired_views;
    pending.inline_textures += cache.retired_textures;
    pending.inline_texture_bytes += cache.retired_estimated_bytes;
}

/// Read one device's token table and deferred queues, one lock at a time.
fn add_device_objects(device: &DeviceProbe, views: &mut ViewWalk, pending: &mut PendingFreeWalk) {
    if let Some(descriptors) = device.descriptors.upgrade() {
        let (live, texture_view, slots) = descriptors.token_counts();
        views.tokens_live += live;
        views.tokens_texture_view += texture_view;
        views.token_slots += slots;
        views.tokens_refused += descriptors.token_refusals();
        views.token_buffer_rows += descriptors.token_buffer_rows();
    }
    if let Some(reaper) = device.buffer_reaper.upgrade() {
        pending.buffers += reaper.pending_count() as u64;
        pending.buffer_bytes += reaper.pending_bytes();
    }
    if let Some(reaper) = device.texture_reaper.upgrade() {
        pending.textures += reaper.pending_count() as u64;
        pending.texture_bytes += reaper.pending_bytes();
        views.resource_child += reaper.child_view_count();
    }
    if let Some(reaper) = device.view_reaper.upgrade() {
        pending.image_views += reaper.pending_count() as u64;
    }
    if let Some(reaper) = device.staging_reaper.upgrade() {
        let (inflight, inflight_bytes, pooled, pooled_bytes) = reaper.ledger_counts();
        pending.staging_inflight += inflight;
        pending.staging_inflight_bytes += inflight_bytes;
        pending.staging_pooled += pooled;
        pending.staging_pooled_bytes += pooled_bytes;
    }
}
