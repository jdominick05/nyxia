//! Always-on privacy-safe telemetry for ReBAR direct slab aliasing and `ShadowArena`
//! slab-origin attribution (`#1075`).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::exports::GuestAllocationOrigin;

/// Per-device or process-global relaxed-atomic counters for ReBAR direct resolution and
/// `ShadowArena` bypasses (`#1075`).
#[derive(Debug, Default)]
pub struct RebarTelemetry {
    /// `UmaAutoImporter` resolutions satisfied directly by `rebar_resolver` without host import.
    pub rebar_uma_direct_hits: AtomicU64,
    /// `CreatePlacedResourceX` (or guest-VA-backed buffer) creations aliased onto a ReBAR slab.
    pub rebar_placed_alias_hits: AtomicU64,
    /// Guarded/VA-translated dispatches or `ensure_shadow` calls that bypassed `ShadowArena`
    /// because the target backing is ReBAR-coherent.
    pub rebar_shadow_bypasses: AtomicU64,
    /// Distinct ReBAR slab registrations recorded in `BufferAddressRegistry`.
    pub rebar_slabs_registered: AtomicU64,
    /// Cumulative bytes registered across ReBAR slab registrations.
    pub rebar_bytes_registered: AtomicU64,
}

/// Plain-data snapshot of [`RebarTelemetry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebarTelemetrySnapshot {
    pub rebar_uma_direct_hits: u64,
    pub rebar_placed_alias_hits: u64,
    pub rebar_shadow_bypasses: u64,
    pub rebar_slabs_registered: u64,
    pub rebar_bytes_registered: u64,
}

impl RebarTelemetry {
    /// Construct a zeroed [`RebarTelemetry`] counter block.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rebar_uma_direct_hits: AtomicU64::new(0),
            rebar_placed_alias_hits: AtomicU64::new(0),
            rebar_shadow_bypasses: AtomicU64::new(0),
            rebar_slabs_registered: AtomicU64::new(0),
            rebar_bytes_registered: AtomicU64::new(0),
        }
    }

    /// Record a direct `UmaAutoImporter` ReBAR slab hit (both local and global).
    pub fn record_uma_direct_hit(&self) {
        self.rebar_uma_direct_hits.fetch_add(1, Ordering::Relaxed);
        GLOBAL_REBAR_TELEMETRY
            .rebar_uma_direct_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a placed-resource direct ReBAR slab alias hit (both local and global).
    pub fn record_placed_alias_hit(&self) {
        self.rebar_placed_alias_hits.fetch_add(1, Ordering::Relaxed);
        GLOBAL_REBAR_TELEMETRY
            .rebar_placed_alias_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record `count` `ShadowArena` bypasses for ReBAR-coherent slabs (both local and global).
    pub fn record_shadow_bypass(&self, count: u64) {
        if count == 0 {
            return;
        }
        self.rebar_shadow_bypasses
            .fetch_add(count, Ordering::Relaxed);
        GLOBAL_REBAR_TELEMETRY
            .rebar_shadow_bypasses
            .fetch_add(count, Ordering::Relaxed);
    }

    /// Record a newly registered ReBAR slab and its byte size (both local and global).
    pub fn record_slab_registered(&self, bytes: u64) {
        self.rebar_slabs_registered.fetch_add(1, Ordering::Relaxed);
        self.rebar_bytes_registered
            .fetch_add(bytes, Ordering::Relaxed);
        GLOBAL_REBAR_TELEMETRY
            .rebar_slabs_registered
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_REBAR_TELEMETRY
            .rebar_bytes_registered
            .fetch_add(bytes, Ordering::Relaxed);
    }

    /// Capture a plain-data snapshot of this counter block.
    #[must_use]
    pub fn snapshot(&self) -> RebarTelemetrySnapshot {
        RebarTelemetrySnapshot {
            rebar_uma_direct_hits: self.rebar_uma_direct_hits.load(Ordering::Relaxed),
            rebar_placed_alias_hits: self.rebar_placed_alias_hits.load(Ordering::Relaxed),
            rebar_shadow_bypasses: self.rebar_shadow_bypasses.load(Ordering::Relaxed),
            rebar_slabs_registered: self.rebar_slabs_registered.load(Ordering::Relaxed),
            rebar_bytes_registered: self.rebar_bytes_registered.load(Ordering::Relaxed),
        }
    }
}

/// Shadow slab count and cumulative byte count for one [`GuestAllocationOrigin`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowOriginBucket {
    pub count: u64,
    pub bytes: u64,
}

#[derive(Debug, Default)]
struct AtomicShadowOriginBucket {
    count: AtomicU64,
    bytes: AtomicU64,
}

impl AtomicShadowOriginBucket {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    fn record(&self, bytes: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    fn snapshot(&self) -> ShadowOriginBucket {
        ShadowOriginBucket {
            count: self.count.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
        }
    }
}

/// Per-device or process-global breakdown of created/refreshed `ShadowArena` slabs by allocator
/// origin (`#1075`).
#[derive(Debug, Default)]
pub struct ShadowSlabOriginStats {
    buckets: [AtomicShadowOriginBucket; 6],
}

/// Plain-data snapshot of `ShadowArena` slab creation counts and bytes grouped by
/// [`GuestAllocationOrigin`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowSlabOriginSnapshot {
    pub xmem_graphics: ShadowOriginBucket,
    pub xmem_virtual_alloc: ShadowOriginBucket,
    pub virtual_alloc: ShadowOriginBucket,
    pub xmem_alloc_default: ShadowOriginBucket,
    pub mem_physical: ShadowOriginBucket,
    pub unknown: ShadowOriginBucket,
}

impl ShadowSlabOriginSnapshot {
    /// Return the bucket for a specific [`GuestAllocationOrigin`].
    #[must_use]
    pub const fn by_origin(self, origin: GuestAllocationOrigin) -> ShadowOriginBucket {
        match origin {
            GuestAllocationOrigin::XMemGraphics => self.xmem_graphics,
            GuestAllocationOrigin::XMemVirtualAlloc => self.xmem_virtual_alloc,
            GuestAllocationOrigin::VirtualAlloc => self.virtual_alloc,
            GuestAllocationOrigin::XMemAllocDefault => self.xmem_alloc_default,
            GuestAllocationOrigin::MemPhysical => self.mem_physical,
            GuestAllocationOrigin::Unknown => self.unknown,
        }
    }

    /// Total shadow slabs recorded across all origins.
    #[must_use]
    pub const fn total_count(self) -> u64 {
        self.xmem_graphics
            .count
            .saturating_add(self.xmem_virtual_alloc.count)
            .saturating_add(self.virtual_alloc.count)
            .saturating_add(self.xmem_alloc_default.count)
            .saturating_add(self.mem_physical.count)
            .saturating_add(self.unknown.count)
    }

    /// Total shadow bytes recorded across all origins.
    #[must_use]
    pub const fn total_bytes(self) -> u64 {
        self.xmem_graphics
            .bytes
            .saturating_add(self.xmem_virtual_alloc.bytes)
            .saturating_add(self.virtual_alloc.bytes)
            .saturating_add(self.xmem_alloc_default.bytes)
            .saturating_add(self.mem_physical.bytes)
            .saturating_add(self.unknown.bytes)
    }

    /// Component-wise saturating difference (`self - baseline`).
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            xmem_graphics: ShadowOriginBucket {
                count: self
                    .xmem_graphics
                    .count
                    .saturating_sub(baseline.xmem_graphics.count),
                bytes: self
                    .xmem_graphics
                    .bytes
                    .saturating_sub(baseline.xmem_graphics.bytes),
            },
            xmem_virtual_alloc: ShadowOriginBucket {
                count: self
                    .xmem_virtual_alloc
                    .count
                    .saturating_sub(baseline.xmem_virtual_alloc.count),
                bytes: self
                    .xmem_virtual_alloc
                    .bytes
                    .saturating_sub(baseline.xmem_virtual_alloc.bytes),
            },
            virtual_alloc: ShadowOriginBucket {
                count: self
                    .virtual_alloc
                    .count
                    .saturating_sub(baseline.virtual_alloc.count),
                bytes: self
                    .virtual_alloc
                    .bytes
                    .saturating_sub(baseline.virtual_alloc.bytes),
            },
            xmem_alloc_default: ShadowOriginBucket {
                count: self
                    .xmem_alloc_default
                    .count
                    .saturating_sub(baseline.xmem_alloc_default.count),
                bytes: self
                    .xmem_alloc_default
                    .bytes
                    .saturating_sub(baseline.xmem_alloc_default.bytes),
            },
            mem_physical: ShadowOriginBucket {
                count: self
                    .mem_physical
                    .count
                    .saturating_sub(baseline.mem_physical.count),
                bytes: self
                    .mem_physical
                    .bytes
                    .saturating_sub(baseline.mem_physical.bytes),
            },
            unknown: ShadowOriginBucket {
                count: self.unknown.count.saturating_sub(baseline.unknown.count),
                bytes: self.unknown.bytes.saturating_sub(baseline.unknown.bytes),
            },
        }
    }
}

impl ShadowSlabOriginStats {
    /// Construct a zeroed [`ShadowSlabOriginStats`] counter table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buckets: [
                AtomicShadowOriginBucket::new(),
                AtomicShadowOriginBucket::new(),
                AtomicShadowOriginBucket::new(),
                AtomicShadowOriginBucket::new(),
                AtomicShadowOriginBucket::new(),
                AtomicShadowOriginBucket::new(),
            ],
        }
    }

    /// Record one created/refreshed shadow slab for `origin` (both local and global).
    pub fn record(&self, origin: GuestAllocationOrigin, bytes: u64) {
        let idx = origin.index();
        self.buckets[idx].record(bytes);
        GLOBAL_SHADOW_SLAB_ORIGINS.buckets[idx].record(bytes);
    }

    /// Capture a plain-data snapshot of this counter table.
    #[must_use]
    pub fn snapshot(&self) -> ShadowSlabOriginSnapshot {
        ShadowSlabOriginSnapshot {
            xmem_graphics: self.buckets[GuestAllocationOrigin::XMemGraphics.index()].snapshot(),
            xmem_virtual_alloc: self.buckets[GuestAllocationOrigin::XMemVirtualAlloc.index()]
                .snapshot(),
            virtual_alloc: self.buckets[GuestAllocationOrigin::VirtualAlloc.index()].snapshot(),
            xmem_alloc_default: self.buckets[GuestAllocationOrigin::XMemAllocDefault.index()]
                .snapshot(),
            mem_physical: self.buckets[GuestAllocationOrigin::MemPhysical.index()].snapshot(),
            unknown: self.buckets[GuestAllocationOrigin::Unknown.index()].snapshot(),
        }
    }
}

/// Per-device or process-global relaxed-atomic counters and gauges for inline Xbox texture cache
/// residency, `texture_addrs` lookup breakdown, LRU eviction, and deferred timeline retirement
/// (`#1083`).
#[derive(Debug, Default)]
pub struct InlineTextureResidencyTelemetry {
    pub created: AtomicU64,
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
    pub texture_addr_hits: AtomicU64,
    pub texture_addr_miss_untracked: AtomicU64,
    pub texture_addr_miss_desc_mismatch: AtomicU64,
    pub texture_addr_miss_uav_unsupported: AtomicU64,
    pub live_count: AtomicU64,
    pub live_estimated_bytes: AtomicU64,
    pub peak_live_count: AtomicU64,
    pub peak_live_estimated_bytes: AtomicU64,
    pub evicted_count: AtomicU64,
    pub evicted_bytes: AtomicU64,
    pub retired_destroyed_count: AtomicU64,
    pub retired_destroyed_bytes: AtomicU64,
    pub pending_retire_count: AtomicU64,
    pub pending_retire_bytes: AtomicU64,
    pub views_live_count: AtomicU64,
    pub views_purged_count: AtomicU64,
    pub budget_bytes: AtomicU64,
    pub max_entries: AtomicU64,
    /// Subresource uploads left out because the guest bytes had not changed.
    pub reupload_skipped: AtomicU64,
    pub reupload_skipped_bytes: AtomicU64,
    /// Guest bytes hashed to find that out.
    pub reupload_hashed_bytes: AtomicU64,
    /// Descriptor references whose comparison waited for the next submission.
    pub reupload_deferred: AtomicU64,
    /// Uploads for a new reference that failed; the texture kept its old content. A first-upload
    /// batch that fails counts once.
    pub reupload_failed: AtomicU64,
    /// Textures whose guest range was not readable when the descriptor was written.
    pub unreadable_created: AtomicU64,
    pub unreadable_created_bytes: AtomicU64,
    /// Of those, the ones that were read later.
    pub readable_later: AtomicU64,
    pub readable_later_bytes: AtomicU64,
}

/// Plain-data snapshot of [`InlineTextureResidencyTelemetry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InlineTextureResidencySnapshot {
    pub created: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub texture_addr_hits: u64,
    pub texture_addr_miss_untracked: u64,
    pub texture_addr_miss_desc_mismatch: u64,
    pub texture_addr_miss_uav_unsupported: u64,
    pub live_count: u64,
    pub live_estimated_bytes: u64,
    pub peak_live_count: u64,
    pub peak_live_estimated_bytes: u64,
    pub evicted_count: u64,
    pub evicted_bytes: u64,
    pub retired_destroyed_count: u64,
    pub retired_destroyed_bytes: u64,
    pub pending_retire_count: u64,
    pub pending_retire_bytes: u64,
    pub views_live_count: u64,
    pub views_purged_count: u64,
    pub budget_bytes: u64,
    pub max_entries: u64,
    pub reupload_skipped: u64,
    pub reupload_skipped_bytes: u64,
    pub reupload_hashed_bytes: u64,
    pub reupload_deferred: u64,
    pub reupload_failed: u64,
    pub unreadable_created: u64,
    pub unreadable_created_bytes: u64,
    pub readable_later: u64,
    pub readable_later_bytes: u64,
}

impl InlineTextureResidencySnapshot {
    /// Subtract cumulative counters from `baseline` while preserving current live gauges, peaks,
    /// and configured caps from `self`.
    #[must_use]
    pub const fn delta_since(self, baseline: Self) -> Self {
        Self {
            created: self.created.saturating_sub(baseline.created),
            cache_hits: self.cache_hits.saturating_sub(baseline.cache_hits),
            cache_misses: self.cache_misses.saturating_sub(baseline.cache_misses),
            texture_addr_hits: self
                .texture_addr_hits
                .saturating_sub(baseline.texture_addr_hits),
            texture_addr_miss_untracked: self
                .texture_addr_miss_untracked
                .saturating_sub(baseline.texture_addr_miss_untracked),
            texture_addr_miss_desc_mismatch: self
                .texture_addr_miss_desc_mismatch
                .saturating_sub(baseline.texture_addr_miss_desc_mismatch),
            texture_addr_miss_uav_unsupported: self
                .texture_addr_miss_uav_unsupported
                .saturating_sub(baseline.texture_addr_miss_uav_unsupported),
            live_count: self.live_count,
            live_estimated_bytes: self.live_estimated_bytes,
            peak_live_count: self.peak_live_count,
            peak_live_estimated_bytes: self.peak_live_estimated_bytes,
            evicted_count: self.evicted_count.saturating_sub(baseline.evicted_count),
            evicted_bytes: self.evicted_bytes.saturating_sub(baseline.evicted_bytes),
            retired_destroyed_count: self
                .retired_destroyed_count
                .saturating_sub(baseline.retired_destroyed_count),
            retired_destroyed_bytes: self
                .retired_destroyed_bytes
                .saturating_sub(baseline.retired_destroyed_bytes),
            pending_retire_count: self.pending_retire_count,
            pending_retire_bytes: self.pending_retire_bytes,
            views_live_count: self.views_live_count,
            views_purged_count: self
                .views_purged_count
                .saturating_sub(baseline.views_purged_count),
            budget_bytes: self.budget_bytes,
            max_entries: self.max_entries,
            reupload_skipped: self
                .reupload_skipped
                .saturating_sub(baseline.reupload_skipped),
            reupload_skipped_bytes: self
                .reupload_skipped_bytes
                .saturating_sub(baseline.reupload_skipped_bytes),
            reupload_hashed_bytes: self
                .reupload_hashed_bytes
                .saturating_sub(baseline.reupload_hashed_bytes),
            reupload_deferred: self
                .reupload_deferred
                .saturating_sub(baseline.reupload_deferred),
            reupload_failed: self
                .reupload_failed
                .saturating_sub(baseline.reupload_failed),
            unreadable_created: self
                .unreadable_created
                .saturating_sub(baseline.unreadable_created),
            unreadable_created_bytes: self
                .unreadable_created_bytes
                .saturating_sub(baseline.unreadable_created_bytes),
            readable_later: self.readable_later.saturating_sub(baseline.readable_later),
            readable_later_bytes: self
                .readable_later_bytes
                .saturating_sub(baseline.readable_later_bytes),
        }
    }
}

fn atomic_add_live_peak(live: &AtomicU64, peak: &AtomicU64, delta: u64) {
    let next = live
        .fetch_add(delta, Ordering::Relaxed)
        .saturating_add(delta);
    peak.fetch_max(next, Ordering::Relaxed);
}

fn atomic_sub_saturating(live: &AtomicU64, delta: u64) {
    let mut cur = live.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(delta);
        match live.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(observed) => cur = observed,
        }
    }
}

impl InlineTextureResidencyTelemetry {
    /// Construct a zeroed [`InlineTextureResidencyTelemetry`] block.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            created: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            texture_addr_hits: AtomicU64::new(0),
            texture_addr_miss_untracked: AtomicU64::new(0),
            texture_addr_miss_desc_mismatch: AtomicU64::new(0),
            texture_addr_miss_uav_unsupported: AtomicU64::new(0),
            live_count: AtomicU64::new(0),
            live_estimated_bytes: AtomicU64::new(0),
            peak_live_count: AtomicU64::new(0),
            peak_live_estimated_bytes: AtomicU64::new(0),
            evicted_count: AtomicU64::new(0),
            evicted_bytes: AtomicU64::new(0),
            retired_destroyed_count: AtomicU64::new(0),
            retired_destroyed_bytes: AtomicU64::new(0),
            pending_retire_count: AtomicU64::new(0),
            pending_retire_bytes: AtomicU64::new(0),
            views_live_count: AtomicU64::new(0),
            views_purged_count: AtomicU64::new(0),
            budget_bytes: AtomicU64::new(0),
            max_entries: AtomicU64::new(0),
            reupload_skipped: AtomicU64::new(0),
            reupload_skipped_bytes: AtomicU64::new(0),
            reupload_hashed_bytes: AtomicU64::new(0),
            reupload_deferred: AtomicU64::new(0),
            reupload_failed: AtomicU64::new(0),
            unreadable_created: AtomicU64::new(0),
            unreadable_created_bytes: AtomicU64::new(0),
            readable_later: AtomicU64::new(0),
            readable_later_bytes: AtomicU64::new(0),
        }
    }

    pub fn set_limits(&self, budget_bytes: u64, max_entries: u64) {
        self.budget_bytes.store(budget_bytes, Ordering::Relaxed);
        self.max_entries.store(max_entries, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .budget_bytes
            .store(budget_bytes, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .max_entries
            .store(max_entries, Ordering::Relaxed);
    }

    /// One comparison of a texture that keeps no baseline.
    pub fn record_reupload_check(&self, hashed_bytes: u64, skipped: u64, skipped_bytes: u64) {
        for block in [self, &GLOBAL_INLINE_TEXTURE_TELEMETRY] {
            block
                .reupload_hashed_bytes
                .fetch_add(hashed_bytes, Ordering::Relaxed);
            block.reupload_skipped.fetch_add(skipped, Ordering::Relaxed);
            block
                .reupload_skipped_bytes
                .fetch_add(skipped_bytes, Ordering::Relaxed);
        }
    }

    pub fn record_reupload_failed(&self) {
        for block in [self, &GLOBAL_INLINE_TEXTURE_TELEMETRY] {
            block.reupload_failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_unreadable_created(&self, bytes: u64) {
        for block in [self, &GLOBAL_INLINE_TEXTURE_TELEMETRY] {
            block.unreadable_created.fetch_add(1, Ordering::Relaxed);
            block
                .unreadable_created_bytes
                .fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub fn record_readable_later(&self, bytes: u64) {
        for block in [self, &GLOBAL_INLINE_TEXTURE_TELEMETRY] {
            block.readable_later.fetch_add(1, Ordering::Relaxed);
            block
                .readable_later_bytes
                .fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub fn record_reupload_deferred(&self) {
        for block in [self, &GLOBAL_INLINE_TEXTURE_TELEMETRY] {
            block.reupload_deferred.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_texture_addr_hit(&self) {
        self.texture_addr_hits.fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .texture_addr_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_texture_addr_miss_untracked(&self) {
        self.texture_addr_miss_untracked
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .texture_addr_miss_untracked
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_texture_addr_miss_desc_mismatch(&self) {
        self.texture_addr_miss_desc_mismatch
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .texture_addr_miss_desc_mismatch
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_texture_addr_miss_uav_unsupported(&self) {
        self.texture_addr_miss_uav_unsupported
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .texture_addr_miss_uav_unsupported
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .cache_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cache_miss(&self) {
        self.cache_misses.fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .cache_misses
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_created(&self, estimated_bytes: u64) {
        self.created.fetch_add(1, Ordering::Relaxed);
        atomic_add_live_peak(&self.live_count, &self.peak_live_count, 1);
        atomic_add_live_peak(
            &self.live_estimated_bytes,
            &self.peak_live_estimated_bytes,
            estimated_bytes,
        );
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .created
            .fetch_add(1, Ordering::Relaxed);
        atomic_add_live_peak(
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.live_count,
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.peak_live_count,
            1,
        );
        atomic_add_live_peak(
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.live_estimated_bytes,
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.peak_live_estimated_bytes,
            estimated_bytes,
        );
    }

    /// Record replacement texture views whose deferred destruction completed after timeline wait.
    pub fn record_view_retired_destroyed(&self, count: u64) {
        if count == 0 {
            return;
        }
        for block in [self, &GLOBAL_INLINE_TEXTURE_TELEMETRY] {
            block.views_purged_count.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub fn record_evicted(&self, estimated_bytes: u64, purged_views: u64) {
        atomic_sub_saturating(&self.live_count, 1);
        atomic_sub_saturating(&self.live_estimated_bytes, estimated_bytes);
        self.evicted_count.fetch_add(1, Ordering::Relaxed);
        self.evicted_bytes
            .fetch_add(estimated_bytes, Ordering::Relaxed);
        self.pending_retire_count.fetch_add(1, Ordering::Relaxed);
        self.pending_retire_bytes
            .fetch_add(estimated_bytes, Ordering::Relaxed);
        if purged_views > 0 {
            atomic_sub_saturating(&self.views_live_count, purged_views);
            self.views_purged_count
                .fetch_add(purged_views, Ordering::Relaxed);
        }
        atomic_sub_saturating(&GLOBAL_INLINE_TEXTURE_TELEMETRY.live_count, 1);
        atomic_sub_saturating(
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.live_estimated_bytes,
            estimated_bytes,
        );
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .evicted_count
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .evicted_bytes
            .fetch_add(estimated_bytes, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .pending_retire_count
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .pending_retire_bytes
            .fetch_add(estimated_bytes, Ordering::Relaxed);
        if purged_views > 0 {
            atomic_sub_saturating(
                &GLOBAL_INLINE_TEXTURE_TELEMETRY.views_live_count,
                purged_views,
            );
            GLOBAL_INLINE_TEXTURE_TELEMETRY
                .views_purged_count
                .fetch_add(purged_views, Ordering::Relaxed);
        }
    }

    pub fn record_retired_destroyed(&self, count: u64, estimated_bytes: u64) {
        atomic_sub_saturating(&self.pending_retire_count, count);
        atomic_sub_saturating(&self.pending_retire_bytes, estimated_bytes);
        self.retired_destroyed_count
            .fetch_add(count, Ordering::Relaxed);
        self.retired_destroyed_bytes
            .fetch_add(estimated_bytes, Ordering::Relaxed);
        atomic_sub_saturating(&GLOBAL_INLINE_TEXTURE_TELEMETRY.pending_retire_count, count);
        atomic_sub_saturating(
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.pending_retire_bytes,
            estimated_bytes,
        );
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .retired_destroyed_count
            .fetch_add(count, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .retired_destroyed_bytes
            .fetch_add(estimated_bytes, Ordering::Relaxed);
    }

    pub fn record_retired_failed_closed(&self, count: u64, estimated_bytes: u64) {
        atomic_sub_saturating(&self.pending_retire_count, count);
        atomic_sub_saturating(&self.pending_retire_bytes, estimated_bytes);
        atomic_sub_saturating(&GLOBAL_INLINE_TEXTURE_TELEMETRY.pending_retire_count, count);
        atomic_sub_saturating(
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.pending_retire_bytes,
            estimated_bytes,
        );
    }

    pub fn record_live_dropped_on_shutdown(&self, count: u64, estimated_bytes: u64, views: u64) {
        atomic_sub_saturating(&self.live_count, count);
        atomic_sub_saturating(&self.live_estimated_bytes, estimated_bytes);
        atomic_sub_saturating(&self.views_live_count, views);
        atomic_sub_saturating(&GLOBAL_INLINE_TEXTURE_TELEMETRY.live_count, count);
        atomic_sub_saturating(
            &GLOBAL_INLINE_TEXTURE_TELEMETRY.live_estimated_bytes,
            estimated_bytes,
        );
        atomic_sub_saturating(&GLOBAL_INLINE_TEXTURE_TELEMETRY.views_live_count, views);
    }

    pub fn record_view_registered_live(&self) {
        self.views_live_count.fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .views_live_count
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_view_attached_to_retired(&self) {
        self.views_purged_count.fetch_add(1, Ordering::Relaxed);
        GLOBAL_INLINE_TEXTURE_TELEMETRY
            .views_purged_count
            .fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> InlineTextureResidencySnapshot {
        InlineTextureResidencySnapshot {
            created: self.created.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            texture_addr_hits: self.texture_addr_hits.load(Ordering::Relaxed),
            texture_addr_miss_untracked: self.texture_addr_miss_untracked.load(Ordering::Relaxed),
            texture_addr_miss_desc_mismatch: self
                .texture_addr_miss_desc_mismatch
                .load(Ordering::Relaxed),
            texture_addr_miss_uav_unsupported: self
                .texture_addr_miss_uav_unsupported
                .load(Ordering::Relaxed),
            live_count: self.live_count.load(Ordering::Relaxed),
            live_estimated_bytes: self.live_estimated_bytes.load(Ordering::Relaxed),
            peak_live_count: self.peak_live_count.load(Ordering::Relaxed),
            peak_live_estimated_bytes: self.peak_live_estimated_bytes.load(Ordering::Relaxed),
            evicted_count: self.evicted_count.load(Ordering::Relaxed),
            evicted_bytes: self.evicted_bytes.load(Ordering::Relaxed),
            retired_destroyed_count: self.retired_destroyed_count.load(Ordering::Relaxed),
            retired_destroyed_bytes: self.retired_destroyed_bytes.load(Ordering::Relaxed),
            pending_retire_count: self.pending_retire_count.load(Ordering::Relaxed),
            pending_retire_bytes: self.pending_retire_bytes.load(Ordering::Relaxed),
            views_live_count: self.views_live_count.load(Ordering::Relaxed),
            views_purged_count: self.views_purged_count.load(Ordering::Relaxed),
            budget_bytes: self.budget_bytes.load(Ordering::Relaxed),
            max_entries: self.max_entries.load(Ordering::Relaxed),
            reupload_skipped: self.reupload_skipped.load(Ordering::Relaxed),
            reupload_skipped_bytes: self.reupload_skipped_bytes.load(Ordering::Relaxed),
            reupload_hashed_bytes: self.reupload_hashed_bytes.load(Ordering::Relaxed),
            reupload_deferred: self.reupload_deferred.load(Ordering::Relaxed),
            reupload_failed: self.reupload_failed.load(Ordering::Relaxed),
            unreadable_created: self.unreadable_created.load(Ordering::Relaxed),
            unreadable_created_bytes: self.unreadable_created_bytes.load(Ordering::Relaxed),
            readable_later: self.readable_later.load(Ordering::Relaxed),
            readable_later_bytes: self.readable_later_bytes.load(Ordering::Relaxed),
        }
    }
}

/// Combined privacy-safe telemetry summary for ReBAR direct slab usage, `ShadowArena`
/// slab-origin attribution (`#1075`), and inline Xbox texture residency (`#1083`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12TelemetrySummary {
    pub rebar: RebarTelemetrySnapshot,
    pub shadow_slabs_by_origin: ShadowSlabOriginSnapshot,
    pub inline_textures: InlineTextureResidencySnapshot,
}

static GLOBAL_REBAR_TELEMETRY: RebarTelemetry = RebarTelemetry::new();
static GLOBAL_SHADOW_SLAB_ORIGINS: ShadowSlabOriginStats = ShadowSlabOriginStats::new();
static GLOBAL_INLINE_TEXTURE_TELEMETRY: InlineTextureResidencyTelemetry =
    InlineTextureResidencyTelemetry::new();

/// Snapshot process-global ReBAR telemetry counters.
#[must_use]
pub fn snapshot_global_rebar_telemetry() -> RebarTelemetrySnapshot {
    GLOBAL_REBAR_TELEMETRY.snapshot()
}

/// Snapshot process-global `ShadowArena` slab-origin statistics.
#[must_use]
pub fn snapshot_global_shadow_slabs_by_origin() -> ShadowSlabOriginSnapshot {
    GLOBAL_SHADOW_SLAB_ORIGINS.snapshot()
}

/// Snapshot process-global inline Xbox texture residency telemetry (`#1083`).
#[must_use]
pub fn snapshot_global_inline_texture_telemetry() -> InlineTextureResidencySnapshot {
    GLOBAL_INLINE_TEXTURE_TELEMETRY.snapshot()
}

/// Snapshot combined process-global ReBAR, `ShadowArena` slab-origin, and inline texture
/// residency telemetry.
#[must_use]
pub fn snapshot_global_d3d12_telemetry_summary() -> D3D12TelemetrySummary {
    D3D12TelemetrySummary {
        rebar: snapshot_global_rebar_telemetry(),
        shadow_slabs_by_origin: snapshot_global_shadow_slabs_by_origin(),
        inline_textures: snapshot_global_inline_texture_telemetry(),
    }
}

/// One line per this many linear inline textures.
const LINEAR_TEXTURE_REPORT: u64 = 4096;

/// Count a new linear inline texture by DXGI format and size, and print the most frequent ones
/// now and then: what they are decides whether each needs its own image. Only with the memory
/// ledger on (`NYXIA_MEM_LEDGER=1`).
pub(crate) fn note_linear_inline_texture(format: u32, width: u32, height: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("NYXIA_MEM_LEDGER").is_ok_and(|v| v == "1")) {
        return;
    }
    static SEEN: std::sync::Mutex<(u64, std::collections::BTreeMap<(u32, u32, u32), u64>)> =
        std::sync::Mutex::new((0, std::collections::BTreeMap::new()));
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    seen.0 += 1;
    *seen.1.entry((format, width, height)).or_default() += 1;
    if !seen.0.is_multiple_of(LINEAR_TEXTURE_REPORT) {
        return;
    }
    let mut top: Vec<_> = seen.1.iter().map(|(&key, &count)| (count, key)).collect();
    top.sort_unstable_by(|a, b| b.cmp(a));
    let listed: Vec<String> = top
        .iter()
        .take(8)
        .map(|(count, (format, width, height))| format!("{format}:{width}x{height}={count}"))
        .collect();
    eprintln!(
        "[nyxia-d3d12] linear_inline_textures total={} kinds={} dxgi:size=count {}",
        seen.0,
        top.len(),
        listed.join(" ")
    );
}
