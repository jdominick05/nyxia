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

/// Combined privacy-safe telemetry summary for ReBAR direct slab usage and `ShadowArena`
/// slab-origin attribution (`#1075`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12TelemetrySummary {
    pub rebar: RebarTelemetrySnapshot,
    pub shadow_slabs_by_origin: ShadowSlabOriginSnapshot,
}

static GLOBAL_REBAR_TELEMETRY: RebarTelemetry = RebarTelemetry::new();
static GLOBAL_SHADOW_SLAB_ORIGINS: ShadowSlabOriginStats = ShadowSlabOriginStats::new();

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

/// Snapshot combined process-global ReBAR + `ShadowArena` slab-origin telemetry.
#[must_use]
pub fn snapshot_global_d3d12_telemetry_summary() -> D3D12TelemetrySummary {
    D3D12TelemetrySummary {
        rebar: snapshot_global_rebar_telemetry(),
        shadow_slabs_by_origin: snapshot_global_shadow_slabs_by_origin(),
    }
}
