//! On-demand `ShadowArena` totals for the memory ledger (`#1155`).

use std::collections::HashMap;
use std::sync::Arc;

use crate::exports::GuestAllocationOrigin;
use crate::mem_ledger::TileBitmap;

use super::owner::{
    ShadowArenaEntry, ShadowArenaQueryState, live_shadow_arena_queries,
    try_live_shadow_arena_queries,
};

const TILE_BYTES: u64 = crate::mem_ledger::TILE_BYTES;
const BLOCK_BYTES: u64 = crate::mem_ledger::TILE_BYTES * crate::mem_ledger::TILES_PER_BLOCK;
const ORIGINS: usize = 6;

/// `ShadowArena` totals for one guest allocation origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowOriginWalk {
    /// Live shadow slab entries.
    pub slabs: u64,
    /// Host bytes allocated for those entries' shadow chunks.
    pub allocated_bytes: u64,
    /// Bytes of those entries currently owned by `Shadow`.
    pub shadow_owned_bytes: u64,
    /// Union of guest 64 KiB tiles ever promoted on this device, in bytes (includes slabs since
    /// retired or refreshed).
    pub promoted_64k_bytes: u64,
    /// The same union rounded out to 2 MiB blocks.
    pub promoted_2m_bytes: u64,
}

/// `ShadowArena` totals by guest allocation origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowArenaWalk {
    pub xmem_graphics: ShadowOriginWalk,
    pub xmem_virtual_alloc: ShadowOriginWalk,
    pub virtual_alloc: ShadowOriginWalk,
    pub xmem_alloc_default: ShadowOriginWalk,
    pub mem_physical: ShadowOriginWalk,
    pub unknown: ShadowOriginWalk,
}

const fn origin_index(origin: GuestAllocationOrigin) -> usize {
    match origin {
        GuestAllocationOrigin::XMemGraphics => 0,
        GuestAllocationOrigin::XMemVirtualAlloc => 1,
        GuestAllocationOrigin::VirtualAlloc => 2,
        GuestAllocationOrigin::XMemAllocDefault => 3,
        GuestAllocationOrigin::MemPhysical => 4,
        GuestAllocationOrigin::Unknown => 5,
    }
}

/// Tiles ever promoted by published slabs, by origin.
#[derive(Default)]
pub(super) struct ShadowTileHistory {
    /// Bitmaps that a live slab may still update.
    live: Vec<(GuestAllocationOrigin, Arc<TileBitmap>)>,
    /// Tiles of retired slabs, bounded by the guest address range they covered.
    retired: [HashMap<u64, u32>; ORIGINS],
}

impl ShadowTileHistory {
    /// Track a newly published slab and fold bitmaps whose slab is gone.
    pub(super) fn publish(&mut self, origin: GuestAllocationOrigin, bitmap: Arc<TileBitmap>) {
        let retired = &mut self.retired;
        self.live.retain(|(origin, bitmap)| {
            // No other handle exists, so nothing can mark further tiles.
            let gone = Arc::strong_count(bitmap) == 1;
            if gone {
                bitmap.union_into(&mut retired[origin_index(*origin)]);
            }
            !gone
        });
        self.live.push((origin, bitmap));
    }
}

#[derive(Default)]
pub(super) struct WalkAccumulator {
    totals: [ShadowOriginWalk; ORIGINS],
    blocks: [HashMap<u64, u32>; ORIGINS],
}

impl WalkAccumulator {
    /// Add one device's arena, taking one of its locks at a time.
    pub(super) fn add(&mut self, query: &ShadowArenaQueryState) {
        let count = query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .len();
        let mut entries: Vec<Arc<ShadowArenaEntry>> = Vec::with_capacity(count);
        entries.extend(
            query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .entries
                .values()
                .cloned(),
        );
        for entry in &entries {
            let origin = entry
                .origin
                .get()
                .copied()
                .unwrap_or(GuestAllocationOrigin::Unknown);
            let owned = entry
                .ownership
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .shadow_owned_bytes();
            let total = &mut self.totals[origin_index(origin)];
            total.slabs += 1;
            total.allocated_bytes = total.allocated_bytes.saturating_add(entry.total_bytes);
            total.shadow_owned_bytes = total.shadow_owned_bytes.saturating_add(owned);
        }
        let live = {
            let history = query.tile_history.lock().unwrap_or_else(|p| p.into_inner());
            for (blocks, retired) in self.blocks.iter_mut().zip(&history.retired) {
                for (block, mask) in retired {
                    *blocks.entry(*block).or_insert(0) |= mask;
                }
            }
            history.live.clone()
        };
        for (origin, bitmap) in live {
            bitmap.union_into(&mut self.blocks[origin_index(origin)]);
        }
    }

    /// Non-blocking variant of [`Self::add`]. Returns `Err(reason)` immediately if any arena
    /// state, entry ownership, or tile-history lock is contended.
    pub(super) fn try_add(&mut self, query: &ShadowArenaQueryState) -> Result<(), &'static str> {
        let entries: Vec<Arc<ShadowArenaEntry>> = {
            let state = match query.state.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    return Err("shadow_arena state lock held");
                }
            };
            state.entries.values().cloned().collect()
        };
        for entry in &entries {
            let origin = entry
                .origin
                .get()
                .copied()
                .unwrap_or(GuestAllocationOrigin::Unknown);
            let owned = match entry.ownership.try_lock() {
                Ok(guard) => guard.shadow_owned_bytes(),
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().shadow_owned_bytes(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    return Err("shadow_arena ownership lock held");
                }
            };
            let total = &mut self.totals[origin_index(origin)];
            total.slabs += 1;
            total.allocated_bytes = total.allocated_bytes.saturating_add(entry.total_bytes);
            total.shadow_owned_bytes = total.shadow_owned_bytes.saturating_add(owned);
        }
        let live = {
            let history = match query.tile_history.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    return Err("shadow_arena tile_history lock held");
                }
            };
            for (blocks, retired) in self.blocks.iter_mut().zip(&history.retired) {
                for (block, mask) in retired {
                    *blocks.entry(*block).or_insert(0) |= mask;
                }
            }
            history.live.clone()
        };
        for (origin, bitmap) in live {
            bitmap.union_into(&mut self.blocks[origin_index(origin)]);
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> ShadowArenaWalk {
        for (total, blocks) in self.totals.iter_mut().zip(&self.blocks) {
            let tiles: u64 = blocks.values().map(|m| u64::from(m.count_ones())).sum();
            total.promoted_64k_bytes = tiles * TILE_BYTES;
            total.promoted_2m_bytes = blocks.len() as u64 * BLOCK_BYTES;
        }
        let [
            xmem_graphics,
            xmem_virtual_alloc,
            virtual_alloc,
            xmem_alloc_default,
            mem_physical,
            unknown,
        ] = self.totals;
        ShadowArenaWalk {
            xmem_graphics,
            xmem_virtual_alloc,
            virtual_alloc,
            xmem_alloc_default,
            mem_physical,
            unknown,
        }
    }
}

/// Totals over every live device's arena.
pub(crate) fn walk_shadow_arenas() -> ShadowArenaWalk {
    let mut acc = WalkAccumulator::default();
    for query in live_shadow_arena_queries() {
        acc.add(&query);
    }
    acc.finish()
}

/// Non-blocking variant of [`walk_shadow_arenas`]. Returns `Err(reason)` immediately if any
/// shadow-arena lock is held.
pub(crate) fn try_walk_shadow_arenas() -> Result<ShadowArenaWalk, &'static str> {
    let Some(queries) = try_live_shadow_arena_queries() else {
        return Err("shadow_arena registry lock held");
    };
    let mut acc = WalkAccumulator::default();
    for query in queries {
        acc.try_add(&query)?;
    }
    Ok(acc.finish())
}

#[cfg(test)]
mod tests {
    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

    use crate::cmdlist::uma::BufferAddressRegistry;
    use crate::resource::DeferredBufferReaper;

    use super::super::owner::ShadowArenaOwner;
    use super::*;

    #[test]
    fn tile_history_keeps_origins_and_folds_retired_slabs() {
        let mut history = ShadowTileHistory::default();
        let first = Arc::new(TileBitmap::new(0, BLOCK_BYTES));
        first.mark(0, 1);
        history.publish(GuestAllocationOrigin::VirtualAlloc, Arc::clone(&first));
        // The same range published again under another origin keeps the first attribution.
        let second = Arc::new(TileBitmap::new(0, BLOCK_BYTES));
        history.publish(GuestAllocationOrigin::MemPhysical, Arc::clone(&second));
        assert_eq!(history.live.len(), 2);

        drop((first, second));
        for _ in 0..8 {
            history.publish(
                GuestAllocationOrigin::MemPhysical,
                Arc::new(TileBitmap::new(0, BLOCK_BYTES)),
            );
        }
        assert_eq!(history.live.len(), 1);
        let tiles = |origin| {
            history.retired[origin_index(origin)]
                .values()
                .copied()
                .sum::<u32>()
        };
        assert_eq!(tiles(GuestAllocationOrigin::VirtualAlloc), 1);
        assert_eq!(tiles(GuestAllocationOrigin::MemPhysical), 0);
    }

    #[test]
    fn walk_counts_live_slabs_and_keeps_promoted_tiles_after_retire() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let reaper = Arc::new(DeferredBufferReaper::new_detached());
        let owner = ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        );
        let slab_size = 4 * BLOCK_BYTES;
        let usage = BufferUsage {
            shader_read: true,
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        };
        let slab = host
            .create_buffer(&BufferDesc::new(slab_size, usage).in_memory(MemoryClass::Upload))
            .expect("create slab");
        buffer_addrs.insert_uma_slab(0x4000_0000, slab_size, slab);
        let entry = owner.ensure_shadow(slab).expect("ensure shadow").entry;

        // One range straddling a 2 MiB boundary touches two tiles in two blocks.
        assert!(entry.record_written_range(BLOCK_BYTES - 16, 32));
        let walk = || {
            let mut acc = WalkAccumulator::default();
            acc.add(&owner.core.query);
            acc.finish()
        };
        let live = walk();
        assert_eq!(
            live.unknown,
            ShadowOriginWalk {
                slabs: 1,
                allocated_bytes: slab_size,
                shadow_owned_bytes: 32,
                promoted_64k_bytes: 2 * TILE_BYTES,
                promoted_2m_bytes: 2 * BLOCK_BYTES,
            }
        );
        assert_eq!(live.virtual_alloc, ShadowOriginWalk::default());

        drop(entry);
        owner.retire_all_for_device_drop();
        let retired = walk().unknown;
        assert_eq!(retired.slabs, 0);
        assert_eq!(retired.allocated_bytes, 0);
        assert_eq!(retired.promoted_64k_bytes, 2 * TILE_BYTES);
        host.destroy_buffer(slab);
    }
}
