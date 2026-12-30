//! The texture views that the tokens in descriptor memory name, for the idle sweep.
//!
//! The slots are read without a lock: the title writes them at any time, and so do the
//! descriptor writes. The token table is locked only to turn the rows found into views, a few
//! thousand at a time, so that a thread that interns a token does not wait for a whole read of
//! descriptor memory.
//!
//! Taking the lock in parts mistakes nothing. The table only appends, so a row found in a slot
//! is the same view for good, or none once that view is invalidated, which is only done to one
//! on its way to be destroyed. A slot that changes after it was read still counts for what it
//! held, so its texture looks used until the next pass.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::TextureViewId;

use super::DescriptorRegistry;
use super::encoding::{
    DESCRIPTOR_HANDLE_INCREMENT, MAX_XBOX_DESC_TOKENS, XBOX_DESC_TOKEN_MAGIC,
    decode_xbox_desc_token,
};
use super::registry::descriptor_texture_view_id;
use super::storage::HeapCpuBacking;
use crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

/// Rows resolved under one hold of the table's lock.
const RESOLVE_BATCH: usize = 4096;

/// The rows of the token table that slots name, one bit each.
#[derive(Default)]
struct NamedRows(Vec<u64>);

impl NamedRows {
    fn insert(&mut self, id: u32) {
        let id = id as usize;
        if id > MAX_XBOX_DESC_TOKENS {
            return;
        }
        if id / 64 >= self.0.len() {
            self.0.resize(id / 64 + 1, 0);
        }
        self.0[id / 64] |= 1 << (id % 64);
    }

    fn ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        for (at, &word) in self.0.iter().enumerate() {
            let mut left = word;
            while left != 0 {
                ids.push(at as u32 * 64 + left.trailing_zeros());
                left &= left - 1;
            }
        }
        ids
    }

    /// Read `count` slots at `slots` for rows of the table `generation`.
    ///
    /// # Safety
    /// `slots` covers `count` aligned slots that stay readable for the call.
    unsafe fn read(&mut self, slots: *const [AtomicU64; 4], count: u32, generation: u32) {
        for i in 0..count as usize {
            // SAFETY: as the caller guarantees.
            let cell = unsafe { &*slots.add(i) };
            let w0 = cell[0].load(Ordering::Acquire);
            // A view that is its own token is a buffer view: it names no row.
            if w0 != XBOX_DESC_TOKEN_MAGIC {
                continue;
            }
            let words = [
                w0,
                cell[1].load(Ordering::Relaxed),
                cell[2].load(Ordering::Relaxed),
                cell[3].load(Ordering::Relaxed),
            ];
            if let Some((id, of, _)) = decode_xbox_desc_token(words)
                && of == generation
            {
                self.insert(id);
            }
        }
    }
}

impl DescriptorRegistry {
    /// Every texture view that a descriptor token in the CPU memory of a `CBV_SRV_UAV` heap
    /// refers to, mirrored into the host heap or not: a guest `memcpy` can leave a token that no
    /// slot mirror knows about until a later submit or `CopyDescriptors*`.
    pub(crate) fn texture_views_held_by_tokens(&self) -> HashSet<TextureViewId> {
        self.views_of_tokens(RESOLVE_BATCH, || {})
    }

    /// [`Self::texture_views_held_by_tokens`], calling `between` after each batch, when no lock
    /// is held.
    fn views_of_tokens(&self, batch: usize, mut between: impl FnMut()) -> HashSet<TextureViewId> {
        let ids = self.rows_named_in_slots().ids();
        let mut views = HashSet::new();
        let mut found = Vec::with_capacity(batch.min(ids.len()));
        for rows in ids.chunks(batch) {
            {
                let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
                found.extend(
                    rows.iter()
                        .filter_map(|&id| {
                            table.resolve(
                                id,
                                self.view_generation,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            )
                        })
                        .filter_map(|record| descriptor_texture_view_id(record.desc)),
                );
            }
            views.extend(found.drain(..));
            between();
        }
        views
    }

    fn rows_named_in_slots(&self) -> NamedRows {
        let mut named = NamedRows::default();
        for entry in self.all_heap_entries() {
            if entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
                continue;
            }
            let count = entry.desc.num_descriptors;
            match &entry.cpu_backing {
                HeapCpuBacking::Owned(storage) => {
                    if let Some(slice) = storage.get_range(0..count as usize) {
                        // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]` wrapping
                        // `[AtomicU64; 4]` with identical size and alignment; `slice` holds
                        // `count` of them.
                        unsafe {
                            named.read(slice.as_ptr().cast(), count, self.view_generation);
                        }
                    }
                }
                HeapCpuBacking::Placed(backing) => {
                    let Some(range_end) =
                        backing.address.checked_add(backing.byte_len).filter(|_| {
                            backing.address != 0
                                && backing.address.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT)
                        })
                    else {
                        continue;
                    };
                    let len = (count as usize).saturating_mul(DESCRIPTOR_HANDLE_INCREMENT);
                    let range_end = range_end.min(backing.address.saturating_add(len));
                    for (addr, _, run, _pin) in
                        self.readable_placed_runs(backing.address, backing.address, range_end, 0)
                    {
                        // SAFETY: the run is readable, slot aligned, and pinned by `_pin` or
                        // committed, for as long as this iteration.
                        unsafe {
                            named.read(addr as *const _, run, self.view_generation);
                        }
                    }
                }
            }
        }
        named
    }
}

#[cfg(test)]
mod tests;
