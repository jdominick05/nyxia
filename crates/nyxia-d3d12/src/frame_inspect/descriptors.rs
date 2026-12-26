//! Descriptor-table scanning, compute binding resolution, and watched-slot snapshotting.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::{DescriptorHeapId, TextureId, TextureViewId};

use crate::heap::{CpuDescriptorSlot, HeapEntry};
use crate::trace::opaque_texture_id;

use super::config::{
    MAX_COMPUTE_BINDING_IDS, MAX_DESCRIPTOR_SLOT_SAMPLES, MAX_SCANNED_SLOTS_PER_RANGE,
    MAX_SCANNED_SLOTS_PER_RESOLUTION,
};
use super::decode::format_token;
use super::graph::{
    DescriptorSlotSampleReport, MAX_SKIP_BOUND_TABLE_BUFFERS, MAX_SKIP_BOUND_UAVS,
    SkipBoundTableBuffer,
};
use super::harvest::ActiveCapture;
use super::registry::{TextureViewKind, TextureViewMeta};

/// Heap entries referenced by a submitted command list, keyed by host descriptor heap ID.
pub(crate) type HeapLookup = HashMap<DescriptorHeapId, Arc<HeapEntry>>;

/// Visit `Shader` descriptors in one descriptor-table range under the heap's slot read lock.
///
/// Inspects at most [`MAX_SCANNED_SLOTS_PER_RANGE`] slots and at most `*budget` slots, which is
/// decremented by the slots inspected. `visit` returns `false` to stop early. Returns `false`
/// when scanning should stop for the remaining ranges as well.
fn scan_descriptor_range(
    heap: &HeapEntry,
    range: &DescriptorRange,
    budget: &mut usize,
    visit: &mut dyn FnMut(&Descriptor) -> bool,
) -> bool {
    if *budget == 0 {
        return false;
    }
    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
    let start = range.first as usize;
    let want = (range.count as usize)
        .min(MAX_SCANNED_SLOTS_PER_RANGE)
        .min(*budget);
    let end = start.saturating_add(want).min(slots.len());
    if start >= end {
        return true;
    }
    *budget -= end - start;
    for slot in &slots[start..end] {
        if let CpuDescriptorSlot::Shader(desc) = slot
            && !visit(desc)
        {
            return false;
        }
    }
    *budget > 0
}

/// Collect UAV texture views reachable through the given bound descriptor tables, capped at
/// [`MAX_SKIP_BOUND_UAVS`] and bounded in slots inspected. Called only while capturing.
pub(crate) fn collect_bound_uav_views<'a>(
    tables: impl IntoIterator<Item = (&'a HeapEntry, &'a [DescriptorRange])>,
) -> Vec<TextureViewId> {
    let mut out: Vec<TextureViewId> = Vec::new();
    let mut budget = MAX_SCANNED_SLOTS_PER_RESOLUTION;
    'tables: for (heap, ranges) in tables {
        for range in ranges {
            let keep_going = scan_descriptor_range(heap, range, &mut budget, &mut |desc| {
                if let Descriptor::StorageTexture(view) = desc
                    && !out.contains(view)
                {
                    out.push(*view);
                }
                out.len() < MAX_SKIP_BOUND_UAVS
            });
            if !keep_going {
                break 'tables;
            }
        }
    }
    out
}

/// Collect `Descriptor::Buffer` entries reachable through the given bound descriptor tables,
/// capped at [`MAX_SKIP_BOUND_TABLE_BUFFERS`] and bounded in slots inspected.
///
/// Emits byte size and stride only (no raw device address and no `clamped` claim, since the
/// unclamped UMA gate tracks root descriptors only). Called only while capturing.
pub(crate) fn collect_bound_table_buffers<'a>(
    tables: impl IntoIterator<Item = (u32, &'a HeapEntry, &'a [DescriptorRange])>,
) -> Vec<SkipBoundTableBuffer> {
    let mut out: Vec<SkipBoundTableBuffer> = Vec::new();
    let mut budget = MAX_SCANNED_SLOTS_PER_RESOLUTION;
    'tables: for (param_index, heap, ranges) in tables {
        let mut table_slot = 0u32;
        for range in ranges {
            if budget == 0 || out.len() >= MAX_SKIP_BOUND_TABLE_BUFFERS {
                break 'tables;
            }
            let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
            let start = range.first as usize;
            let want = (range.count as usize)
                .min(MAX_SCANNED_SLOTS_PER_RANGE)
                .min(budget);
            let end = start.saturating_add(want).min(slots.len());
            if start < end {
                budget -= end - start;
                for (offset, slot) in slots[start..end].iter().enumerate() {
                    if let CpuDescriptorSlot::Shader(Descriptor::Buffer(bv)) = slot {
                        out.push(SkipBoundTableBuffer {
                            param_index,
                            slot_index: table_slot
                                .saturating_add(u32::try_from(offset).unwrap_or(u32::MAX)),
                            size_bytes: bv.size,
                            stride: bv.stride,
                        });
                        if out.len() >= MAX_SKIP_BOUND_TABLE_BUFFERS {
                            break 'tables;
                        }
                    }
                }
            }
            table_slot = table_slot.saturating_add(range.count);
        }
    }
    out
}

/// Texture IDs resolved from the currently bound compute descriptor tables.
pub(super) struct ComputeBindingIds {
    pub(super) reads: Vec<TextureId>,
    pub(super) writes: Vec<TextureId>,
}

fn push_unique_capped<T: PartialEq + Copy>(vec: &mut Vec<T>, val: T) {
    if vec.len() < MAX_COMPUTE_BINDING_IDS && !vec.contains(&val) {
        vec.push(val);
    }
}

/// Resolve one watched `(param, slot)` entry through `tables` and `heaps` at consumption time.
#[allow(clippy::too_many_arguments)]
fn snapshot_one_watched_slot(
    cap: &mut ActiveCapture,
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, &[DescriptorRange]>,
    pass_ordinal: Option<u32>,
    submission_index: u32,
    pso_ordinal: Option<u64>,
    param: u32,
    slot: u32,
) -> Option<usize> {
    if cap.descriptor_slot_samples.len() >= MAX_DESCRIPTOR_SLOT_SAMPLES {
        cap.truncated = true;
        return None;
    }
    let mut found_slot: Option<CpuDescriptorSlot> = None;
    if let Some(ranges) = tables.get(&param) {
        let mut cursor = 0u32;
        for range in *ranges {
            let end = cursor.saturating_add(range.count);
            if slot >= cursor && slot < end {
                let rel = slot - cursor;
                if let Some(heap_idx) = range.first.checked_add(rel)
                    && let Some(heap) = heaps.get(&range.heap)
                {
                    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
                    found_slot = slots.get(heap_idx as usize).copied();
                }
                break;
            }
            cursor = end;
        }
    }

    let mut report = DescriptorSlotSampleReport {
        pass_ordinal,
        submission_index,
        pso_ordinal,
        param,
        slot,
        kind: "unbound",
        address: None,
        size: None,
        stride: None,
        format: None,
        buffer_sample_index: None,
        tex_id: None,
    };

    match found_slot {
        None => report.kind = "unbound",
        Some(CpuDescriptorSlot::Empty) => report.kind = "empty",
        Some(CpuDescriptorSlot::Shader(desc)) => match desc {
            Descriptor::Buffer(bv) => {
                report.kind = "buffer";
                report.address = Some(bv.address);
                report.size = Some(bv.size);
                report.stride = Some(bv.stride);
                report.format = bv.format.map(format_token);
                cap.record_watched_buffer_view(bv.address, bv.size);
            }
            Descriptor::Texture(view_id) => {
                report.kind = "texture";
                report.tex_id = views
                    .get(&(hkey, view_id))
                    .map(|vm| opaque_texture_id(vm.tex_id));
            }
            Descriptor::StorageTexture(view_id) => {
                report.kind = "storage_texture";
                report.tex_id = views
                    .get(&(hkey, view_id))
                    .map(|vm| opaque_texture_id(vm.tex_id));
            }
            Descriptor::Sampler(_) | Descriptor::SamplerEx(_) => {
                report.kind = "sampler";
            }
            _ => report.kind = "unbound",
        },
        Some(_) => report.kind = "unbound",
    }

    let idx = cap.descriptor_slot_samples.len();
    cap.descriptor_slot_samples.push(report);
    Some(idx)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn snapshot_watched_slots(
    cap: &mut ActiveCapture,
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, &[DescriptorRange]>,
    pass_ordinal: Option<u32>,
    submission_index: u32,
    pso_ordinal: Option<u64>,
    pending_local: Option<(usize, &mut Vec<(usize, usize)>)>,
) {
    let pairs = cap.watch_desc_slots.clone();
    let mut pending_out = pending_local;
    for (param, slot) in pairs {
        let Some(sample_idx) = snapshot_one_watched_slot(
            cap,
            hkey,
            views,
            heaps,
            tables,
            pass_ordinal,
            submission_index,
            pso_ordinal,
            param,
            slot,
        ) else {
            break;
        };
        if let Some((li, ref mut vec)) = pending_out {
            vec.push((li, sample_idx));
        }
    }
}

pub(super) fn is_watched_consumption(
    cap: &ActiveCapture,
    writes: &[u64],
    pso_ordinal: Option<u64>,
) -> bool {
    if cap.watch_desc_slots.is_empty() {
        return false;
    }
    let writes_watched =
        !cap.watch_tex_ids.is_empty() && writes.iter().any(|w| cap.watch_tex_ids.contains(w));
    let pso_watched =
        !cap.watch_psos.is_empty() && pso_ordinal.is_some_and(|o| cap.watch_psos.contains(&o));
    writes_watched || pso_watched
}

/// Resolve bound compute descriptor tables to SRV (`reads`) and UAV (`writes`) texture IDs.
pub(super) fn resolve_compute_bindings(
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, &[DescriptorRange]>,
) -> ComputeBindingIds {
    let mut ids = ComputeBindingIds {
        reads: Vec::new(),
        writes: Vec::new(),
    };
    let mut budget = MAX_SCANNED_SLOTS_PER_RESOLUTION;
    'tables: for ranges in tables.values() {
        for range in *ranges {
            let Some(heap) = heaps.get(&range.heap) else {
                continue;
            };
            let keep_going = scan_descriptor_range(heap, range, &mut budget, &mut |desc| {
                match desc {
                    Descriptor::Texture(view) => {
                        if let Some(vm) = views.get(&(hkey, *view))
                            && vm.kind == TextureViewKind::Srv
                        {
                            push_unique_capped(&mut ids.reads, vm.tex_id);
                        }
                    }
                    Descriptor::StorageTexture(view) => {
                        if let Some(vm) = views.get(&(hkey, *view))
                            && vm.kind == TextureViewKind::Uav
                        {
                            push_unique_capped(&mut ids.writes, vm.tex_id);
                        }
                    }
                    _ => {}
                }
                ids.reads.len() < MAX_COMPUTE_BINDING_IDS
                    || ids.writes.len() < MAX_COMPUTE_BINDING_IDS
            });
            if !keep_going {
                break 'tables;
            }
        }
    }
    ids
}

/// Resolve watched `StorageTexture` UAV views bound through compute descriptor tables,
/// preserving view metadata and deduplicating by backing `TextureId`.
pub(super) fn resolve_watched_compute_uav_views(
    hkey: usize,
    views: &HashMap<(usize, TextureViewId), TextureViewMeta>,
    heaps: &HeapLookup,
    tables: &BTreeMap<u32, Vec<DescriptorRange>>,
    watch_tex_ids: &[u64],
) -> Vec<TextureViewMeta> {
    let mut out: Vec<TextureViewMeta> = Vec::new();
    if watch_tex_ids.is_empty() || tables.is_empty() {
        return out;
    }
    let mut budget = MAX_SCANNED_SLOTS_PER_RESOLUTION;
    'tables: for ranges in tables.values() {
        for range in ranges {
            let Some(heap) = heaps.get(&range.heap) else {
                continue;
            };
            let keep_going = scan_descriptor_range(heap, range, &mut budget, &mut |desc| {
                if let Descriptor::StorageTexture(view) = desc
                    && let Some(vm) = views.get(&(hkey, *view))
                    && vm.kind == TextureViewKind::Uav
                    && watch_tex_ids.contains(&opaque_texture_id(vm.tex_id))
                    && !out.iter().any(|m| m.tex_id == vm.tex_id)
                {
                    out.push(*vm);
                }
                out.len() < watch_tex_ids.len()
            });
            if !keep_going {
                break 'tables;
            }
        }
    }
    out
}
