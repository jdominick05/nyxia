//! Writing what a descriptor scan resolved to the host and to the heap's CPU mirror.
//!
//! In three passes: choose the slots that still need writing, hand them to the host in runs of
//! neighbours, then record the accepted ones. Each pass locks the heap's side tables once, and
//! none of them holds the mirror or a side table across a host call. The caller holds the slots in
//! the heap's `order` throughout, which is what keeps two commits of one slot apart.

use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{Descriptor, DescriptorRange};

use crate::frame_cost::DescriptorMirrorCost;

use super::registry::{ClearedTokenCandidate, ResolvedMirrorEntry};
use super::storage::{
    CpuDescriptorSlot, HeapEntry, apply_texture_view_slot_change, slot_texture_view_id,
};
use gantry_host_api::DescriptorHeapId;

/// What a commit did.
pub(super) struct Committed {
    /// Slots whose new descriptor the host accepted.
    pub(super) mirrored: u64,
    /// Slots the host was given a null descriptor for.
    pub(super) cleared: u64,
    /// Whether every slot was as the scan left it and the host accepted every write.
    pub(super) undisturbed: bool,
}

/// The host side of one commit.
struct HostWrites<'a> {
    host: &'a dyn HostGpu,
    heap: DescriptorHeapId,
    timing: bool,
    cost: &'a mut DescriptorMirrorCost,
}

impl HostWrites<'_> {
    fn write(&mut self, first: u32, descriptors: &[Descriptor]) -> bool {
        let started = self.timing.then(Instant::now);
        let accepted = self
            .host
            .write_descriptors(self.heap, first, descriptors)
            .is_ok();
        if accepted {
            let count = descriptors.len() as u32;
            self.host
                .descriptors_written(DescriptorRange::new(self.heap, first, count));
        }
        self.cost.host += started.map_or(Duration::ZERO, |at| at.elapsed());
        self.cost.host_writes += 1;
        accepted
    }

    /// Write `items` in runs of neighbouring slots and keep, in order, the ones the host
    /// accepted. A refused run is written again slot by slot, so that one stale token (a
    /// destroyed texture, say) does not abort its neighbours. Returns the refused slots.
    fn write_runs<T: Copy>(
        &mut self,
        items: &mut Vec<T>,
        slot: impl Fn(&T) -> u32,
        descriptor: impl Fn(&T) -> Descriptor,
    ) -> Vec<u32> {
        let mut refused = Vec::new();
        let mut run = Vec::new();
        let (mut next, mut kept) = (0, 0);
        while next < items.len() {
            let start = next;
            let first = slot(&items[start]);
            run.clear();
            run.push(descriptor(&items[start]));
            next += 1;
            while next < items.len()
                && first.checked_add((next - start) as u32) == Some(slot(&items[next]))
            {
                run.push(descriptor(&items[next]));
                next += 1;
            }
            if self.write(first, &run) {
                items.copy_within(start..next, kept);
                kept += next - start;
                continue;
            }
            for index in start..next {
                let item = items[index];
                if self.write(slot(&item), &[descriptor(&item)]) {
                    items[kept] = item;
                    kept += 1;
                } else {
                    refused.push(slot(&item));
                }
            }
        }
        items.truncate(kept);
        refused
    }
}

/// Keep the slots that still need writing. Returns `false` when another sync changed one of them
/// since the scan read it.
fn choose(
    entry: &HeapEntry,
    slots: &[CpuDescriptorSlot],
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut Vec<ResolvedMirrorEntry>,
    cleared: &mut Vec<ClearedTokenCandidate>,
) -> bool {
    let uavs = entry
        .uav_subresources
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let buffers = entry
        .buffer_view_meta
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let already_clear = |slot: u32| {
        slots.get(slot as usize).is_none_or(|current| {
            matches!(current, CpuDescriptorSlot::Empty)
                || (*current == CpuDescriptorSlot::Shader(null)
                    && !uavs.contains_key(&slot)
                    && !buffers.contains_key(&slot))
        })
    };
    if !uses_last_synced {
        // Staging slots that already hold both the descriptor and the subresource are left.
        resolved.retain(|item| {
            let same_descriptor = slots
                .get(item.slot as usize)
                .is_some_and(|current| *current == CpuDescriptorSlot::Shader(item.desc));
            !(same_descriptor && uavs.get(&item.slot).copied() == item.uav_subresource)
        });
        cleared.retain(|item| !already_clear(item.slot));
        return true;
    }
    let mut undisturbed = true;
    let mut words = entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());
    let word = |words: &[u64], slot: u32| words.get(slot as usize).copied().unwrap_or(0);
    resolved.retain(|item| {
        let unchanged = word(&words, item.slot) == item.prev_w1;
        undisturbed &= unchanged;
        unchanged
    });
    cleared.retain(|item| {
        if word(&words, item.slot) != item.prev_w1 {
            undisturbed = false;
            return false;
        }
        if !already_clear(item.slot) {
            return true;
        }
        if item.prev_w1 != item.judged_w1
            && let Some(word) = words.get_mut(item.slot as usize)
        {
            *word = item.judged_w1;
        }
        false
    });
    undisturbed
}

/// Record the written slots in the CPU mirror and its side tables.
fn record(
    entry: &HeapEntry,
    slots: &mut [CpuDescriptorSlot],
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &[ResolvedMirrorEntry],
    cleared: &[ClearedTokenCandidate],
) {
    if resolved.is_empty() && cleared.is_empty() {
        return;
    }
    // Lock order: `slots` (held by the caller) -> `texture_view_slots` -> `uav_subresources` ->
    // `buffer_view_meta` -> `last_synced`.
    let mut views = entry
        .texture_view_slots
        .write()
        .unwrap_or_else(|p| p.into_inner());
    let mut uavs = entry
        .uav_subresources
        .write()
        .unwrap_or_else(|p| p.into_inner());
    let mut buffers = entry
        .buffer_view_meta
        .write()
        .unwrap_or_else(|p| p.into_inner());
    let mut words = entry.last_synced.lock().unwrap_or_else(|p| p.into_inner());

    let mut put = |slot: u32, descriptor: Descriptor, word: u64| {
        if let Some(current) = slots.get_mut(slot as usize) {
            let new = CpuDescriptorSlot::Shader(descriptor);
            let (old_view, new_view) = (slot_texture_view_id(*current), slot_texture_view_id(new));
            *current = new;
            entry.mark_slot_written(slot);
            apply_texture_view_slot_change(&mut views, slot, old_view, new_view);
        }
        if uses_last_synced && let Some(current) = words.get_mut(slot as usize) {
            *current = word;
        }
    };
    let mut new_buffer_view = false;
    for item in resolved {
        put(item.slot, item.desc, item.packed_w1);
        // A removal from an empty table is skipped without hashing the slot.
        match item.uav_subresource {
            Some(subresource) => {
                uavs.insert(item.slot, subresource);
            }
            None if !uavs.is_empty() => {
                uavs.remove(&item.slot);
            }
            None => {}
        }
        match item.buffer_view_meta {
            Some(meta) => {
                buffers.insert(item.slot, meta);
                new_buffer_view = true;
            }
            None if !buffers.is_empty() => {
                buffers.remove(&item.slot);
            }
            None => {}
        }
    }
    for item in cleared {
        put(item.slot, null, item.judged_w1);
        if !uavs.is_empty() {
            uavs.remove(&item.slot);
        }
        if !buffers.is_empty() {
            buffers.remove(&item.slot);
        }
    }
    if new_buffer_view {
        // The next shadow reconciliation has to look at the newly written slots.
        entry.clear_reconciled_shadow_gen_preserving_patched();
    }
}

/// Empty the slots whose new descriptor the host refused. The title replaced what they held, so
/// the old descriptor must not stay readable: a shader that expects a texture would take the
/// address in an old buffer view for a texture index. Their last judged words are forgotten: the
/// next sync offers the new descriptor again, and also takes the old one if the title writes it
/// back. Returns how many slots it emptied.
fn empty_refused(
    writes: &mut HostWrites<'_>,
    entry: &HeapEntry,
    slots: &mut [CpuDescriptorSlot],
    null: Descriptor,
    uses_last_synced: bool,
    mut refused: Vec<u32>,
) -> u64 {
    refused.retain(|&slot| {
        slots.get(slot as usize).is_some_and(|current| {
            !matches!(current, CpuDescriptorSlot::Empty)
                && *current != CpuDescriptorSlot::Shader(null)
        })
    });
    if refused.is_empty() {
        return 0;
    }
    writes.write_runs(&mut refused, |&slot| slot, |_| null);
    let emptied: Vec<ClearedTokenCandidate> = refused
        .iter()
        .map(|&slot| ClearedTokenCandidate {
            slot,
            prev_w1: 0,
            judged_w1: 0,
        })
        .collect();
    record(entry, slots, null, uses_last_synced, &[], &emptied);
    emptied.len() as u64
}

/// Write `resolved` descriptors and a `null` one for each of `cleared` to the host, and record
/// what it accepted. The caller holds all their slots in the heap's `order`.
#[allow(clippy::too_many_arguments)]
pub(super) fn commit(
    host: &dyn HostGpu,
    host_heap: DescriptorHeapId,
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    mut resolved: Vec<ResolvedMirrorEntry>,
    mut cleared: Vec<ClearedTokenCandidate>,
    timing: bool,
    cost: &mut DescriptorMirrorCost,
) -> Committed {
    let mut undisturbed = choose(
        entry,
        &entry.slots.read().unwrap_or_else(|p| p.into_inner()),
        null,
        uses_last_synced,
        &mut resolved,
        &mut cleared,
    );
    let mut writes = HostWrites {
        host,
        heap: host_heap,
        timing,
        cost,
    };
    let refused = writes.write_runs(&mut resolved, |item| item.slot, |item| item.desc);
    undisturbed &= refused.is_empty();
    undisturbed &= writes
        .write_runs(&mut cleared, |item| item.slot, |_| null)
        .is_empty();
    let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
    record(
        entry,
        &mut slots,
        null,
        uses_last_synced,
        &resolved,
        &cleared,
    );
    let emptied = empty_refused(
        &mut writes,
        entry,
        &mut slots,
        null,
        uses_last_synced,
        refused,
    );
    Committed {
        mirrored: resolved.len() as u64,
        cleared: cleared.len() as u64 + emptied,
        undisturbed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, BufferUsage};

    #[test]
    fn a_refused_descriptor_costs_only_its_own_slot() {
        let host = MockHost::new();
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                8,
            ))
            .expect("heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let good = Descriptor::Buffer(BufferView::raw(address, 16));
        // A raw view has to start on a multiple of four.
        let bad = Descriptor::Buffer(BufferView::raw(address + 2, 16));
        let mut items = vec![(0u32, good), (1, bad), (2, good), (4, good)];
        let mut cost = DescriptorMirrorCost::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
        };
        assert_eq!(
            writes.write_runs(&mut items, |item| item.0, |item| item.1),
            [1]
        );
        let kept: Vec<u32> = items.iter().map(|item| item.0).collect();
        assert_eq!(kept, [0, 2, 4]);
        // The refused run of three, each of its slots alone, and the run of one.
        assert_eq!(cost.host_writes, 5);
    }
}
