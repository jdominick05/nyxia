//! Compact record of the guest 64 KiB tiles a `ShadowArena` slab ever promoted to `Shadow`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const TILE_BYTES: u64 = 64 * 1024;
/// 64 KiB tiles in one 2 MiB block.
pub(crate) const TILES_PER_BLOCK: u64 = 32;
/// Largest slab a bitmap covers (64 GiB); promotions beyond it are not recorded.
const MAX_TILES: u64 = 1 << 20;

/// One bit per guest tile overlapped by a slab, aligned to guest addresses.
#[derive(Debug)]
pub(crate) struct TileBitmap {
    guest_base: u64,
    words: Box<[AtomicU64]>,
}

impl TileBitmap {
    pub(crate) fn new(guest_base: u64, total_bytes: u64) -> Self {
        let first = guest_base / TILE_BYTES;
        let end = guest_base.saturating_add(total_bytes).div_ceil(TILE_BYTES);
        let tiles = end.saturating_sub(first).min(MAX_TILES);
        let words = (0..tiles.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        Self { guest_base, words }
    }

    /// Record the slab-relative byte range `[start, end)`.
    pub(crate) fn mark(&self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let first = self.guest_base / TILE_BYTES;
        let mut bit = self.guest_base.saturating_add(start) / TILE_BYTES - first;
        let stop = (self.guest_base.saturating_add(end).div_ceil(TILE_BYTES) - first)
            .min(self.words.len() as u64 * 64);
        while bit < stop {
            let low = bit % 64;
            let count = (64 - low).min(stop - bit);
            let mask = if count == 64 {
                u64::MAX
            } else {
                ((1u64 << count) - 1) << low
            };
            self.words[(bit / 64) as usize].fetch_or(mask, Ordering::Relaxed);
            bit += count;
        }
    }

    /// Add the recorded tiles to `blocks`, a map from 2 MiB block index to its tile mask.
    pub(crate) fn union_into(&self, blocks: &mut HashMap<u64, u32>) {
        let first = self.guest_base / TILE_BYTES;
        for (index, word) in self.words.iter().enumerate() {
            let mut bits = word.load(Ordering::Relaxed);
            while bits != 0 {
                let tile = first + index as u64 * 64 + u64::from(bits.trailing_zeros());
                *blocks.entry(tile / TILES_PER_BLOCK).or_insert(0) |=
                    1u32 << (tile % TILES_PER_BLOCK);
                bits &= bits - 1;
            }
        }
    }
}

/// The optional bitmap attached to an ownership map.
///
/// It is diagnostic history, not ownership state, so it never affects equality.
#[derive(Clone, Debug, Default)]
pub(crate) struct TileRecord(Option<Arc<TileBitmap>>);

impl TileRecord {
    pub(crate) fn attach(bitmap: Arc<TileBitmap>) -> Self {
        Self(Some(bitmap))
    }

    pub(crate) fn mark(&self, start: u64, end: u64) {
        if let Some(bitmap) = &self.0 {
            bitmap.mark(start, end);
        }
    }
}

impl PartialEq for TileRecord {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for TileRecord {}
