//! Batched Xbox descriptor token interning, CPU slot token writes, and sparse side-table helpers
//! for contiguous `CopyDescriptors*` destination runs.
//!
//! # Lock Order & Memory Ordering
//!
//! - [`DescriptorRegistry::intern_xbox_token_batch`] preserves `retired_texture_views` (read) ->
//!   `tokens` (read, dropped before any write) -> `tokens` (write, at most once per run). It
//!   never acquires per-heap locks or runs guest memory callbacks.
//! - [`DescriptorRegistry::write_xbox_slot_tokens_run`] snapshots `memory_pinner` and
//!   `placed_range_query` once, acquires any guest writable pin strictly BEFORE locking
//!   `entry.last_synced`, and unlocks `entry.last_synced` strictly BEFORE dropping the pin, so no
//!   guest pinner or virtual-memory callback ever executes under `last_synced`.
//! - Each 32-byte CPU descriptor slot publishes words `3`, `2`, `1` with `Ordering::Relaxed` and
//!   word `0` with `Ordering::Release`, pairing with `Ordering::Acquire` on word `0` in
//!   [`DescriptorRegistry::collect_slot_changes`] across x86-64 and ARM64.

use std::mem::align_of;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::descriptor::Descriptor;

use crate::resource::is_committed_writable_guest_range;

use super::encoding::{DESCRIPTOR_HANDLE_INCREMENT, encode_xbox_desc_token};
use super::registry::{DescriptorRegistry, DescriptorTokenKey, descriptor_texture_view_id};
use super::storage::{BufferViewMeta, HeapCpuBacking, HeapEntry, SlotMap, UavTextureSubresource};

/// Input for one slot in a contiguous Xbox `CopyDescriptors*` destination run.
#[derive(Clone, Copy)]
pub(crate) enum XboxCopyTokenSlot {
    /// Leave the CPU token slot and `last_synced` entry untouched.
    Skip,
    /// Write an all-zero token (`[0; 4]`) and `last_synced = 0` (empty or retired source slot).
    Zero,
    /// Encode or intern the Xbox CPU token for a live shader descriptor.
    Descriptor {
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
        buffer_view_meta: Option<BufferViewMeta>,
    },
}

/// Write one 32-byte Xbox descriptor token to pinned, 8-byte-aligned placed guest memory.
///
/// # Safety
///
/// `addr` must be non-null, aligned to `align_of::<AtomicU64>()`, and cover 32 bytes of
/// committed, writable guest memory held under a live writable pin or verified writable via
/// the virtual-memory query callback for the duration of this call.
#[inline]
unsafe fn store_placed_slot(addr: usize, words: [u64; 4]) {
    // SAFETY: Caller guarantees `addr` points to 32 valid, aligned, writable bytes.
    let atomics = unsafe { &*(addr as *const [AtomicU64; 4]) };
    atomics[3].store(words[3], Ordering::Relaxed);
    atomics[2].store(words[2], Ordering::Relaxed);
    atomics[1].store(words[1], Ordering::Relaxed);
    atomics[0].store(words[0], Ordering::Release);
}

impl DescriptorRegistry {
    /// Resolve or intern Xbox CPU descriptor tokens for a contiguous destination run using at
    /// most one shared `tokens.read()` lock and, only when at least one slot misses, one
    /// exclusive `tokens.write()` lock for the whole run.
    ///
    /// Buffer views handled by inline view tokens take neither lock. Retired texture views
    /// always map to `[0; 4]` without taking `tokens.write()`. Returns `None` only on allocation
    /// failure.
    pub(crate) fn intern_xbox_token_batch(
        &self,
        heap_type: u32,
        slots: &[XboxCopyTokenSlot],
    ) -> Option<Vec<Option<[u64; 4]>>> {
        let mut out = Vec::new();
        out.try_reserve_exact(slots.len()).ok()?;
        let mut pending: Vec<(usize, DescriptorTokenKey, Descriptor)> = Vec::new();
        let mut has_texture_view = false;

        for (i, item) in slots.iter().enumerate() {
            match *item {
                XboxCopyTokenSlot::Skip => out.push(None),
                XboxCopyTokenSlot::Zero => out.push(Some([0; 4])),
                XboxCopyTokenSlot::Descriptor {
                    desc,
                    uav_subresource,
                    buffer_view_meta,
                } => {
                    if let Some(words) = self.try_encode_buffer_view_token(
                        heap_type,
                        desc,
                        uav_subresource,
                        buffer_view_meta,
                    ) {
                        out.push(Some(words));
                        continue;
                    }
                    let Some(key) = DescriptorTokenKey::from_parts(
                        heap_type,
                        desc,
                        uav_subresource,
                        buffer_view_meta,
                    ) else {
                        out.push(Some([0; 4]));
                        continue;
                    };
                    out.push(Some([0; 4]));
                    has_texture_view |= descriptor_texture_view_id(desc).is_some();
                    pending.push((i, key, desc));
                }
            }
        }

        if pending.is_empty() {
            return Some(out);
        }

        // Preserve strict lock order: `retired_texture_views` -> `tokens`.
        let retired_guard = has_texture_view.then(|| {
            self.retired_texture_views
                .read()
                .unwrap_or_else(|p| p.into_inner())
        });
        if let Some(ref retired) = retired_guard {
            pending.retain(|&(_, _, desc)| {
                !descriptor_texture_view_id(desc).is_some_and(|view| retired.contains(&view))
            });
            if pending.is_empty() {
                return Some(out);
            }
        }

        let mut misses: Vec<(usize, DescriptorTokenKey, Descriptor)> = Vec::new();
        let mut shared_hits = 0u64;
        {
            let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
            for (i, key, desc) in pending {
                if let Some((token_id, generation)) = table.lookup(&key) {
                    out[i] = Some(encode_xbox_desc_token(token_id, generation));
                    shared_hits += 1;
                } else {
                    misses.push((i, key, desc));
                }
            }
        }
        if shared_hits > 0 {
            self.record_token_shared_hits(shared_hits);
        }

        if !misses.is_empty() {
            let mut table = self.lock_tokens_write();
            for (i, key, desc) in misses {
                let words = table
                    .intern_key(key, desc)
                    .map_or([0; 4], |(id, generation)| {
                        encode_xbox_desc_token(id, generation)
                    });
                out[i] = Some(words);
            }
        }

        drop(retired_guard);
        Some(out)
    }

    /// Write a contiguous run of encoded 32-byte Xbox CPU descriptor tokens to `entry` starting
    /// at `start_slot` and commit their `last_synced` words under one lock.
    ///
    /// For `Placed` heaps, validates or pins the whole `[start_slot .. start_slot + words.len())`
    /// byte range once, writes every slot and updates `last_synced` under one mutex acquisition
    /// (unlocking `last_synced` before releasing the pin), and falls back to per-slot pinning
    /// only when the whole range cannot be pinned at once (e.g. a partially writable heap).
    pub(crate) fn write_xbox_slot_tokens_run(
        &self,
        entry: &HeapEntry,
        start_slot: u32,
        words: &[Option<[u64; 4]>],
    ) {
        if words.is_empty() || words.iter().all(Option::is_none) {
            return;
        }
        let Ok(count) = u32::try_from(words.len()) else {
            return;
        };
        let Some(end_slot) = start_slot.checked_add(count) else {
            return;
        };
        if end_slot > entry.desc.num_descriptors {
            return;
        }
        let start_idx = start_slot as usize;
        let end_idx = end_slot as usize;
        match &entry.cpu_backing {
            HeapCpuBacking::Owned(storage) => {
                let Some(slice) = storage.get_range(start_idx..end_idx) else {
                    return;
                };
                let mut last_synced = entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                for (i, maybe_words) in words.iter().enumerate() {
                    if let Some(w) = *maybe_words {
                        slice[i].write_words(w);
                        if let Some(word) = last_synced.get_mut(start_idx + i) {
                            *word = w[1];
                        }
                    }
                }
            }
            HeapCpuBacking::Placed(backing) => {
                let Some(start_off) = start_idx.checked_mul(DESCRIPTOR_HANDLE_INCREMENT) else {
                    return;
                };
                let Some(byte_len) = words.len().checked_mul(DESCRIPTOR_HANDLE_INCREMENT) else {
                    return;
                };
                let Some(end_off) = start_off.checked_add(byte_len) else {
                    return;
                };
                if end_off > backing.byte_len {
                    return;
                }
                let Some(run_addr) = backing.address.checked_add(start_off) else {
                    return;
                };
                if run_addr == 0
                    || !run_addr.is_multiple_of(align_of::<AtomicU64>())
                    || run_addr.checked_add(byte_len).is_none()
                {
                    return;
                }
                let pinner = self
                    .memory_pinner
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let query = self
                    .placed_range_query
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                if let Some(pinner) = pinner {
                    if let Some(_pin) = pinner.pin_writable(run_addr, byte_len) {
                        {
                            let mut last_synced =
                                entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                            for (i, maybe_words) in words.iter().enumerate() {
                                if let Some(w) = *maybe_words {
                                    let slot_addr = run_addr + i * DESCRIPTOR_HANDLE_INCREMENT;
                                    // SAFETY: `slot_addr` is non-null, 8-byte aligned, inside
                                    // `backing`, and covered by the live writable `_pin`.
                                    unsafe { store_placed_slot(slot_addr, w) };
                                    if let Some(word) = last_synced.get_mut(start_idx + i) {
                                        *word = w[1];
                                    }
                                }
                            }
                        }
                        drop(_pin);
                        return;
                    }
                    if words.len() <= 1 {
                        return;
                    }
                    let mut written: Vec<(usize, u64)> = Vec::new();
                    for (i, maybe_words) in words.iter().enumerate() {
                        let Some(w) = *maybe_words else {
                            continue;
                        };
                        let slot_addr = run_addr + i * DESCRIPTOR_HANDLE_INCREMENT;
                        let Some(_pin) =
                            pinner.pin_writable(slot_addr, DESCRIPTOR_HANDLE_INCREMENT)
                        else {
                            continue;
                        };
                        // SAFETY: `slot_addr` is non-null, 8-byte aligned, inside `backing`, and
                        // covered by the live writable `_pin`.
                        unsafe { store_placed_slot(slot_addr, w) };
                        drop(_pin);
                        written.push((start_idx + i, w[1]));
                    }
                    if !written.is_empty() {
                        let mut last_synced =
                            entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                        if !last_synced.is_empty() {
                            for (slot_idx, w1) in written {
                                if let Some(word) = last_synced.get_mut(slot_idx) {
                                    *word = w1;
                                }
                            }
                        }
                    }
                } else if let Some(query) = query {
                    if is_committed_writable_guest_range(&query, run_addr as u64, byte_len as u64) {
                        let mut last_synced =
                            entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                        for (i, maybe_words) in words.iter().enumerate() {
                            if let Some(w) = *maybe_words {
                                let slot_addr = run_addr + i * DESCRIPTOR_HANDLE_INCREMENT;
                                // SAFETY: `slot_addr` is non-null, 8-byte aligned, inside
                                // `backing`, and verified committed+writable via `query`.
                                unsafe { store_placed_slot(slot_addr, w) };
                                if let Some(word) = last_synced.get_mut(start_idx + i) {
                                    *word = w[1];
                                }
                            }
                        }
                        return;
                    }
                    if words.len() <= 1 {
                        return;
                    }
                    let mut written: Vec<(usize, u64)> = Vec::new();
                    for (i, maybe_words) in words.iter().enumerate() {
                        let Some(w) = *maybe_words else {
                            continue;
                        };
                        let slot_addr = run_addr + i * DESCRIPTOR_HANDLE_INCREMENT;
                        if !is_committed_writable_guest_range(
                            &query,
                            slot_addr as u64,
                            DESCRIPTOR_HANDLE_INCREMENT as u64,
                        ) {
                            continue;
                        }
                        // SAFETY: `slot_addr` is non-null, 8-byte aligned, inside `backing`, and
                        // verified committed+writable via `query`.
                        unsafe { store_placed_slot(slot_addr, w) };
                        written.push((start_idx + i, w[1]));
                    }
                    if !written.is_empty() {
                        let mut last_synced =
                            entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
                        if !last_synced.is_empty() {
                            for (slot_idx, w1) in written {
                                if let Some(word) = last_synced.get_mut(slot_idx) {
                                    *word = w1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Snapshot `[start .. start + count)` from a sparse per-slot side table under one read lock.
///
/// Allocates `out` lazily only if at least one copied slot holds a `Some` entry; when all copied
/// ranges have no metadata, `*out` remains `None` with zero heap allocation. Returns `false` on
/// allocation failure.
pub(crate) fn snapshot_slot_map_range<V: Copy>(
    map: &RwLock<SlotMap<V>>,
    start: u32,
    count: u32,
    prefix_len: usize,
    total: usize,
    out: &mut Option<Vec<Option<V>>>,
) -> bool {
    if count == 0 {
        return true;
    }
    let guard = map.read().unwrap_or_else(|p| p.into_inner());
    if guard.is_empty() {
        if let Some(vec) = out {
            vec.resize(vec.len() + count as usize, None);
        }
        return true;
    }
    for i in 0..count {
        let val = guard.get(&(start + i)).copied();
        if val.is_some() && out.is_none() {
            let mut vec = Vec::new();
            if vec.try_reserve_exact(total).is_err() {
                return false;
            }
            vec.resize(prefix_len + i as usize, None);
            *out = Some(vec);
        }
        if let Some(vec) = out {
            vec.push(val);
        }
    }
    true
}

/// Apply a contiguous destination run of sparse per-slot metadata under at most one write lock.
///
/// When no slot in the run inserts a `Some` value and `map` is already empty, returns `false`
/// without taking a write lock. Returns `true` iff at least one `Some` entry was inserted.
pub(crate) fn apply_slot_map_run<V: Copy>(
    map: &RwLock<SlotMap<V>>,
    dst_start: u32,
    count: u32,
    values: Option<&[Option<V>]>,
    retired: Option<&[bool]>,
) -> bool {
    if count == 0 {
        return false;
    }
    let count_usize = count as usize;
    let has_insert = values.is_some_and(|slice| {
        slice.iter().take(count_usize).enumerate().any(|(i, val)| {
            val.is_some() && !retired.is_some_and(|mask| mask.get(i).copied().unwrap_or(false))
        })
    });
    if !has_insert {
        if map.read().unwrap_or_else(|p| p.into_inner()).is_empty() {
            return false;
        }
        let mut dst = map.write().unwrap_or_else(|p| p.into_inner());
        if !dst.is_empty() {
            for i in 0..count {
                dst.remove(&(dst_start + i));
            }
        }
        return false;
    }
    let values = values.expect("checked has_insert");
    let mut inserted_any = false;
    let mut dst = map.write().unwrap_or_else(|p| p.into_inner());
    for i in 0..count_usize {
        let dst_slot = dst_start + i as u32;
        let effective = if retired.is_some_and(|mask| mask.get(i).copied().unwrap_or(false)) {
            None
        } else {
            values.get(i).copied().flatten()
        };
        match effective {
            Some(v) => {
                dst.insert(dst_slot, v);
                inserted_any = true;
            }
            None => {
                dst.remove(&dst_slot);
            }
        }
    }
    inserted_any
}
