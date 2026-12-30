//! Descriptor heaps, root signatures, parameter staging, and descriptor table bindings.

use crate::heap::decode_gpu_handle;
use crate::root_sig::{ID3D12RootSignature, RootParamMeta};
use crate::trace::{
    RootConstantShortfall, record_root_constant_shortfall, trace_va_translate_miss_with_span,
};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GPU_VIRTUAL_ADDRESS,
};
use gantry_host_api::DescriptorHeapId;
use gantry_host_api::descriptor::{DescriptorKind, DescriptorRange};
use gantry_host_api::pipeline::TableRange;
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::{Arc, Mutex};

use super::ID3D12GraphicsCommandList;
use super::epoch_pin::EpochForLookup;
use super::recording::{BoundTable, PhaseRootState, ReplayOp};

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_descriptor_heaps(
    this: *mut c_void,
    num_heaps: u32,
    heaps: *const *mut c_void,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Set for a call that is refused below too: it only costs that list's submission a sync.
    if num_heaps != 0 {
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .uses_descriptor_heaps = true;
    }
    if !obj.state.host.features().descriptor_heap_roots {
        crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, 0);
        return;
    }
    if num_heaps == 0 {
        // A zero count is the only clear form; the pointer argument is ignored and never
        // dereferenced.
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.descriptor_heaps.clear();
        rec.bound_cbv_srv_uav_heap = None;
        if let Some(seg) = rec.active_segment() {
            if obj.state.host.set_descriptor_heaps(seg.id, &[]).is_ok() {
                rec.push_replay_op(ReplayOp::SetDescriptorHeaps(Vec::new()));
            }
        }
        crate::trace::trace_cmdlist_set_descriptor_heaps(0, 0);
        return;
    }
    // Positive counts require a non-null, aligned pointer array of at most one CBV/SRV/UAV
    // heap and one sampler heap. Any violation is a whole-call no-op preserving prior bindings.
    if num_heaps > 2 || heaps.is_null() {
        crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, 0);
        return;
    }
    if !(heaps as usize).is_multiple_of(align_of::<*mut c_void>()) {
        crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, 0);
        return;
    }
    let mut ids = Vec::with_capacity(num_heaps as usize);
    let mut owned_heaps = Vec::with_capacity(num_heaps as usize);
    let mut cbv_srv_uav_entry: Option<Arc<crate::heap::HeapEntry>> = None;
    let mut saw_cbv_srv_uav = false;
    let mut saw_sampler = false;
    for index in 0..num_heaps as usize {
        // SAFETY: `heaps` was checked non-null, pointer-aligned, and `num_heaps` is 1 or 2,
        // so `num_heaps` live `*mut c_void` words are readable by the caller contract.
        let ptr = unsafe { *heaps.add(index) };
        let Some(entry) = obj.state.descriptors.resolve_heap_object(ptr) else {
            crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
            return;
        };
        if entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE == 0 {
            crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
            return;
        }
        let Some(host_heap) = entry.host_heap.as_ref() else {
            crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
            return;
        };
        match entry.desc.ty {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
                if saw_cbv_srv_uav {
                    crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
                    return;
                }
                saw_cbv_srv_uav = true;
                ids.push(host_heap.id());
                owned_heaps.push(Arc::clone(host_heap));
                cbv_srv_uav_entry = Some(Arc::clone(&entry));
            }
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
                if saw_sampler {
                    crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
                    return;
                }
                saw_sampler = true;
                ids.push(host_heap.id());
                owned_heaps.push(Arc::clone(host_heap));
            }
            _ => {
                crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, ids.len() as u32);
                return;
            }
        }
    }
    let resolved_count = ids.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.descriptor_heaps = owned_heaps.clone();
    if let Some(entry) = cbv_srv_uav_entry.as_ref() {
        rec.retain_cbv_srv_uav_heap(entry);
    }
    rec.bound_cbv_srv_uav_heap = cbv_srv_uav_entry;
    for heap in &owned_heaps {
        rec.retain_descriptor_heap(heap);
    }
    rec.ensure_recording_epoch();
    if let Some(cmd) = rec.active_segment_id_pinned() {
        if obj.state.host.set_descriptor_heaps(cmd, &ids).is_ok() {
            rec.push_replay_op(ReplayOp::SetDescriptorHeaps(ids));
        }
    }
    crate::trace::trace_cmdlist_set_descriptor_heaps(num_heaps, resolved_count);
}
}

static COMPUTE_REBINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRAPHICS_REBINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How often this process set the root signature that was already set while root arguments were
/// bound: the calls after which the bindings must still be there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SameRootSignatureSets {
    /// `SetComputeRootSignature`.
    pub compute: u64,
    /// `SetGraphicsRootSignature`.
    pub graphics: u64,
}

/// Read the [`SameRootSignatureSets`] counters.
#[must_use]
pub fn snapshot_same_root_signature_sets() -> SameRootSignatureSets {
    SameRootSignatureSets {
        compute: COMPUTE_REBINDS.load(std::sync::atomic::Ordering::Relaxed),
        graphics: GRAPHICS_REBINDS.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// Apply `Set*RootSignature` to one phase. A different root signature drops every binding; the
/// one already set keeps them all.
///
/// <https://learn.microsoft.com/windows/win32/direct3d12/using-a-root-signature#command-list-semantic>
fn set_root_signature(
    phase: &mut PhaseRootState,
    parameters: &[RootParamMeta],
    kept: &std::sync::atomic::AtomicU64,
) {
    if phase.is_same_signature(parameters) {
        if phase.has_bindings() {
            kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
    phase.clear();
    phase.bound = true;
    phase.params.extend_from_slice(parameters);
    phase.mark_all_dirty();
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_signature(this: *mut c_void, root_sig: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_sig) }) else {
        crate::trace::trace_cmdlist_set_root_signature("SetComputeRootSignature", 0);
        return;
    };
    let param_count = rs.state.parameters.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    set_root_signature(&mut rec.compute_root, &rs.state.parameters, &COMPUTE_REBINDS);
    rec.bound_va_table_state = None;
    crate::trace::trace_cmdlist_set_root_signature("SetComputeRootSignature", param_count);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_signature(this: *mut c_void, root_sig: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_sig) }) else {
        crate::trace::trace_cmdlist_set_root_signature("SetGraphicsRootSignature", 0);
        return;
    };
    let param_count = rs.state.parameters.len() as u32;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    set_root_signature(&mut rec.graphics_root, &rs.state.parameters, &GRAPHICS_REBINDS);
    crate::trace::trace_cmdlist_set_root_signature("SetGraphicsRootSignature", param_count);
}
}

/// Whether a public descriptor range kind is compatible with a D3D12 descriptor heap type.
///
/// A CBV/SRV/UAV heap serves view ranges only and a sampler heap serves sampler ranges only;
/// mixed ranges, RTV/DSV/unknown heap types, and future unknown descriptor kinds are rejected.
fn table_range_compatible(heap_ty: u32, kind: DescriptorKind) -> bool {
    match heap_ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => matches!(
            kind,
            DescriptorKind::ConstantBufferView
                | DescriptorKind::ShaderResourceView
                | DescriptorKind::UnorderedAccessView
        ),
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => matches!(kind, DescriptorKind::Sampler),
        _ => false,
    }
}

/// Validate and coalesce a D3D12 descriptor table's ranges into the single host
/// [`DescriptorRange`] matching [`crate::root_sig::coalesce_host_table_ranges`] without
/// allocating intermediate vectors.
///
/// Validates that every declared range has a non-zero count compatible with `heap_ty` (which also
/// guarantees all ranges map to one host descriptor kind), sums their counts without `u32`
/// overflow, and bounds-checks `start_slot + total` against `heap_num_descriptors`. Returns
/// `None` on any violation.
pub(super) fn build_coalesced_table_descriptor_range(
    host_heap: DescriptorHeapId,
    heap_ty: u32,
    heap_num_descriptors: u32,
    start_slot: u32,
    ranges: &[TableRange],
) -> Option<DescriptorRange> {
    if ranges.is_empty() || start_slot >= heap_num_descriptors {
        return None;
    }
    let mut total = 0u32;
    for r in ranges {
        if r.count == 0 || !table_range_compatible(heap_ty, r.kind) {
            return None;
        }
        total = total.checked_add(r.count)?;
    }
    let end_slot = start_slot.checked_add(total)?;
    if end_slot > heap_num_descriptors {
        return None;
    }
    Some(DescriptorRange::new(host_heap, start_slot, total))
}

/// Fill caller-kept `out` with the validated, coalesced host [`DescriptorRange`] matching
/// [`crate::root_sig::coalesce_host_table_ranges`] without allocating intermediate vectors.
///
/// Clears `out` before returning `false` on any violation.
pub(super) fn fill_table_descriptor_ranges(
    host_heap: DescriptorHeapId,
    heap_ty: u32,
    heap_num_descriptors: u32,
    start_slot: u32,
    ranges: &[TableRange],
    out: &mut Vec<DescriptorRange>,
) -> bool {
    out.clear();
    let Some(range) = build_coalesced_table_descriptor_range(
        host_heap,
        heap_ty,
        heap_num_descriptors,
        start_slot,
        ranges,
    ) else {
        return false;
    };
    out.push(range);
    true
}

/// Validate and record a descriptor table binding.
///
/// Invalid handles, heaps, parameter metadata, range kinds, or bounds return before any
/// recording-state mutation or host call (whole-call no-op).
pub(super) fn record_root_table(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let Some((heap_id, start_slot)) = decode_gpu_handle(base_descriptor) else {
        return;
    };
    let Some(heap) = obj.state.descriptors.get(heap_id) else {
        return;
    };
    let Some(host_heap) = heap.host_heap_id() else {
        return;
    };
    let shader_visible = heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    let shader_heap_type = heap.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || heap.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    if !shader_visible || !shader_heap_type {
        return;
    }
    if start_slot >= heap.desc.num_descriptors {
        return;
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.uses_descriptor_heaps = true;
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    let Some(RootParamMeta::Table { ranges, .. }) = phase.params.get(param_index as usize) else {
        return;
    };
    let Some(range) = build_coalesced_table_descriptor_range(
        host_heap,
        heap.desc.ty,
        heap.desc.num_descriptors,
        start_slot,
        ranges,
    ) else {
        // For the skipped-work log only, when it is the size that the host cannot bind. It
        // supersedes `tables`, which stays as it is: this call changes nothing on the host.
        if ranges
            .iter()
            .all(|r| table_range_compatible(heap.desc.ty, r.kind))
        {
            phase.unbound_tables.insert(param_index, (heap, start_slot));
        }
        return;
    };
    phase.unbound_tables.remove(&param_index);
    match phase.tables.entry(param_index) {
        std::collections::hash_map::Entry::Occupied(mut occupied) => {
            let bound = occupied.get_mut();
            if !Arc::ptr_eq(&bound.heap, &heap) {
                bound.heap = Arc::clone(&heap);
            }
            bound.ranges.clear();
            bound.ranges.push(range);
        }
        std::collections::hash_map::Entry::Vacant(vacant) => {
            vacant.insert(BoundTable {
                heap: Arc::clone(&heap),
                ranges: vec![range],
            });
        }
    }
    phase.mark_param_dirty(param_index);
    rec.retain_cbv_srv_uav_heap(&heap);
    rec.ensure_recording_epoch();
    if obj.state.is_xbox {
        if !rec
            .bound_table_ranges
            .iter()
            .any(|(h, s, c)| Arc::ptr_eq(h, &heap) && *s == range.first && *c == range.count)
        {
            rec.bound_table_ranges
                .push((Arc::clone(&heap), range.first, range.count));
        }
        drop(rec);
        let _apart = crate::frame_cost::off_submit_sync();
        obj.state.descriptors.sync_heap_range(
            &*obj.state.host,
            &heap,
            range.first,
            range.count,
            "table",
        );
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_descriptor_table(
    this: *mut c_void,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_table(obj, true, param_index, base_descriptor);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_descriptor_table(
    this: *mut c_void,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_table(obj, false, param_index, base_descriptor);
}
}

/// Public D3D12 per-parameter maximum for inline 32-bit root constants.
const MAX_ROOT_CONSTANTS_DWORDS: u32 = 64;

/// Public D3D12 maximum viewport/scissor entry count per pipeline
/// (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`).
pub(super) const MAX_VIEWPORTS_PER_PIPELINE: u32 = 16;

/// Public D3D12 maximum input-assembler vertex-buffer slot count
/// (`D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT`).
pub(super) const MAX_VERTEX_BUFFER_SLOTS: u32 = 32;

/// Validate the byte layout of a counted FFI array of `T`.
///
/// Returns `None` for a zero count, a `count * size_of::<T>()` overflow, or a total byte
/// length above `isize::MAX`. Performs no memory access.
pub(super) fn checked_ffi_slice_len<T>(count: usize) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let bytes = count.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    Some(count)
}

/// Validate a counted guest pointer array without dereferencing it.
///
/// Returns `None` when `count` is zero or exceeds `max_count`, `ptr` is null or not aligned
/// for `T`, or the array byte layout overflows or exceeds `isize::MAX`.
///
/// # Safety
///
/// When this returns `Some`, the caller must guarantee that `ptr` points to `count`
/// initialized, readable `T` values for the lifetime of the returned slice.
pub(super) unsafe fn ffi_array<'a, T>(
    ptr: *const T,
    count: u32,
    max_count: u32,
) -> Option<&'a [T]> {
    if count == 0 || count > max_count {
        return None;
    }
    if ptr.is_null() {
        return None;
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    let len = checked_ffi_slice_len::<T>(count as usize)?;
    // SAFETY: Caller guarantees `ptr` is readable for `count` initialized `T` values; the
    // count bound, non-null check, alignment check, and layout check all passed above.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Source of validated 32-bit root-constant words passed to [`record_root_constants`].
enum RootConstantSource<'a> {
    /// One or more owned words (singular setters).
    Words(&'a [u32]),
    /// Guest pointer to `count` readable 32-bit words (plural setters), at any alignment.
    ///
    /// The pointer is never dereferenced until the root parameter metadata and the
    /// destination range have been validated, and no further than the words that fit.
    GuestArray { ptr: *const u32, count: u32 },
}

impl RootConstantSource<'_> {
    fn word_count(&self) -> usize {
        match self {
            RootConstantSource::Words(words) => words.len(),
            RootConstantSource::GuestArray { count, .. } => *count as usize,
        }
    }

    /// Whether the source has `fit` readable words (non-null for guest arrays, in-bounds for
    /// slices). Checked before mutating or inserting a shadow entry.
    fn is_readable(&self, fit: usize) -> bool {
        match self {
            RootConstantSource::Words(words) => words.len() >= fit,
            RootConstantSource::GuestArray { ptr, .. } => !ptr.is_null(),
        }
    }

    /// Copy `dst.len()` validated source words directly into `dst` without allocating.
    /// Returns `true` if any destination word changed value.
    fn write_into(&self, dst: &mut [u32]) -> bool {
        match self {
            RootConstantSource::Words(words) => {
                let src = &words[..dst.len()];
                if dst == src {
                    return false;
                }
                dst.copy_from_slice(src);
                true
            }
            RootConstantSource::GuestArray { ptr, .. } => {
                let mut changed = false;
                for (index, slot) in dst.iter_mut().enumerate() {
                    // SAFETY: Caller checked `is_readable(dst.len())` (non-null) and the guest
                    // declares `count >= dst.len()` readable words at `ptr`, bounded by the
                    // validated root-parameter dword count.
                    let word = unsafe { ptr.add(index).read_unaligned() };
                    if *slot != word {
                        *slot = word;
                        changed = true;
                    }
                }
                changed
            }
        }
    }
}

/// Distinct short calls named in the log. Every call is counted, named or not.
const MAX_SHORT_CONSTANT_LINES: usize = 64;

/// Count a call that wrote fewer words than it carried, and name each distinct shape once.
fn note_short_constants(
    why: RootConstantShortfall,
    is_compute: bool,
    param_index: u32,
    param_dwords: u32,
    dest_offset: u32,
    count: usize,
) {
    record_root_constant_shortfall(why);
    static SEEN: Mutex<Vec<(&str, bool, u32, u32, u32, usize)>> = Mutex::new(Vec::new());
    let reason = match why {
        RootConstantShortfall::Truncated => "truncated",
        RootConstantShortfall::NoRootSignature => "no_root_signature",
        RootConstantShortfall::NoParameter => "no_parameter",
        RootConstantShortfall::ParameterSize => "parameter_size",
        RootConstantShortfall::Empty => "empty",
        RootConstantShortfall::OffsetPastEnd => "offset_past_end",
        RootConstantShortfall::NullSource => "null_source",
    };
    let call = (
        reason,
        is_compute,
        param_index,
        param_dwords,
        dest_offset,
        count,
    );
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    if seen.len() >= MAX_SHORT_CONSTANT_LINES || seen.contains(&call) {
        return;
    }
    seen.push(call);
    let bind = if is_compute { "compute" } else { "graphics" };
    eprintln!(
        "[nyxia-d3d12] root_constants_short reason={reason} bind={bind} param={param_index} \
         param_dwords={param_dwords} offset={dest_offset} count={count}"
    );
}

/// Validate and record inline 32-bit root constants.
///
/// A call may carry more words than its parameter holds. The public contract does not define
/// such a call, and it happens with a source struct that the compiler padded to a multiple of
/// eight bytes. The words that fit are written, so the shader sees every constant it declares,
/// and the rest are left out: they never reach another parameter.
///
/// A call that can write nothing returns before any shadow allocation or host call. Every
/// call that writes less than it carried is counted by reason. The shadow is sized only from
/// validated root-parameter metadata.
fn record_root_constants(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    source: RootConstantSource<'_>,
    dest_offset: u32,
) {
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    let count = source.word_count();
    let short = |why, param_dwords| {
        note_short_constants(
            why,
            is_compute,
            param_index,
            param_dwords,
            dest_offset,
            count,
        )
    };
    let Some(&RootParamMeta::Constants { dword_count, .. }) =
        phase.params.get(param_index as usize)
    else {
        let why = if phase.bound {
            RootConstantShortfall::NoParameter
        } else {
            RootConstantShortfall::NoRootSignature
        };
        return short(why, 0);
    };
    let expected = dword_count as usize;
    let max_dwords = obj.state.host.features().max_root_constants_dwords as usize;
    if expected == 0 || expected > max_dwords || expected > MAX_ROOT_CONSTANTS_DWORDS as usize {
        return short(RootConstantShortfall::ParameterSize, dword_count);
    }
    if count == 0 {
        return short(RootConstantShortfall::Empty, dword_count);
    }
    let offset = dest_offset as usize;
    if offset >= expected {
        return short(RootConstantShortfall::OffsetPastEnd, dword_count);
    }
    let fit = count.min(expected - offset);
    if !source.is_readable(fit) {
        return short(RootConstantShortfall::NullSource, dword_count);
    }
    if fit < count {
        short(RootConstantShortfall::Truncated, dword_count);
    }
    let (newly_inserted, shadow) = match phase.constants.entry(param_index) {
        std::collections::hash_map::Entry::Occupied(entry) => (false, entry.into_mut()),
        std::collections::hash_map::Entry::Vacant(entry) => {
            (true, entry.insert(vec![0u32; expected]))
        }
    };
    let mut resized = false;
    // The shadow is always sized from validated metadata, never from the guest offset/count.
    if shadow.len() != expected {
        shadow.resize(expected, 0);
        resized = true;
    }
    let Some(target) = shadow.get_mut(offset..offset + fit) else {
        return;
    };
    let words_changed = source.write_into(target);
    if newly_inserted || resized || words_changed {
        phase.mark_param_dirty(param_index);
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_32bit_constant(
    this: *mut c_void,
    param_index: u32,
    src_data: u32,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(
        obj,
        true,
        param_index,
        RootConstantSource::Words(&[src_data]),
        dest_offset,
    );
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_32bit_constant(
    this: *mut c_void,
    param_index: u32,
    src_data: u32,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(
        obj,
        false,
        param_index,
        RootConstantSource::Words(&[src_data]),
        dest_offset,
    );
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_32bit_constants(
    this: *mut c_void,
    param_index: u32,
    num_32bit_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(
        obj,
        true,
        param_index,
        RootConstantSource::GuestArray {
            ptr: src_data as *const u32,
            count: num_32bit_values,
        },
        dest_offset,
    );
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_32bit_constants(
    this: *mut c_void,
    param_index: u32,
    num_32bit_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(
        obj,
        false,
        param_index,
        RootConstantSource::GuestArray {
            ptr: src_data as *const u32,
            count: num_32bit_values,
        },
        dest_offset,
    );
}
}

/// Root-descriptor setter family, matched against the active root parameter metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RootDescriptorKind {
    /// `Set*RootConstantBufferView`.
    Cbv,
    /// `Set*RootShaderResourceView`.
    Srv,
    /// `Set*RootUnorderedAccessView`.
    Uav,
}

impl RootDescriptorKind {
    /// Whether `meta` declares the exact root parameter type required by this setter family.
    pub(super) fn matches(self, meta: &RootParamMeta) -> bool {
        matches!(
            (self, meta),
            (RootDescriptorKind::Cbv, RootParamMeta::Cbv { .. })
                | (RootDescriptorKind::Srv, RootParamMeta::Srv { .. })
                | (RootDescriptorKind::Uav, RootParamMeta::Uav { .. })
        )
    }
}

/// Validate and record a root-descriptor GPU virtual address binding.
///
/// Missing/out-of-range parameters, non-descriptor roots (`Constants`/`Table`/heap roots), and
/// cross-kind descriptor setters return before any recording-state mutation or host call
/// (whole-call no-op). When a live placed buffer covers `gpu_va`, the stored span is clamped to
/// that placed buffer's remaining logical bytes (`logical_size - offset`); otherwise the
/// underlying slab or buffer remainder is preserved.
/// Capture zero-cost internal bind-time metadata for guest extent attribution on guarded PSB skips.
///
/// Performs NO `resolve_sparse_alias_remaining`, `virtual_allocation_query`, or capture-state
/// checks on the bind hot path:
/// - direct or backing-alias `placed_rem_src` -> carries `placed_rem_src` only (`guest_va = 0`)
/// - ordinary committed buffer (`!is_unclamped_uma`) -> `None`
/// - unclamped UMA (`is_unclamped_uma`) -> stores `gpu_va` for lazy classification ONLY at
///   guarded PSB skip-capture time outside the `rec` mutex.
#[inline]
fn capture_guest_extent_meta(
    gpu_va: u64,
    placed_rem_src: Option<(u64, bool)>,
    is_unclamped_uma: bool,
) -> Option<super::recording::GuestExtentBindMeta> {
    if placed_rem_src.is_some() {
        Some(super::recording::GuestExtentBindMeta {
            guest_va: 0,
            placed_rem_src,
        })
    } else if is_unclamped_uma {
        Some(super::recording::GuestExtentBindMeta {
            guest_va: gpu_va,
            placed_rem_src: None,
        })
    } else {
        None
    }
}

/// Resolve a trustworthy logical extent (`sparse_alias`, `xmem_alloc`, or `xmem_mapping`)
/// strictly outside the `rec` mutex. Invoked ONLY when `NYXIA_DIAG_PSB_UMA_MODE=verified_extent`
/// is active and the bound root descriptor is an unclamped UMA slab (`#1009`).
fn resolve_trustworthy_uma_extent(
    obj: &ID3D12GraphicsCommandList,
    gpu_va: u64,
) -> Option<(&'static str, u64)> {
    if let Some(rem) = obj
        .state
        .buffer_addrs
        .resolve_sparse_alias_remaining(gpu_va)
        && rem > 0
    {
        return Some(("sparse_alias", rem));
    }
    if let Some(q) = obj.state.guest_logical_extent_query()
        && let Ok(addr) = usize::try_from(gpu_va)
        && let Some(ext) = q(addr)
        && ext.remaining_bytes > 0
    {
        return Some((ext.source.as_str(), ext.remaining_bytes));
    }
    None
}

/// The size a null root view is bound with: the host refuses 0, and one byte is below every dword
/// access.
const NULL_ROOT_VIEW_SIZE: u64 = 1;

/// Bind a null root view: a page of zeros that the shader's size check keeps it out of.
fn record_null_root_view(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    kind: RootDescriptorKind,
) {
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    if !phase
        .params
        .get(param_index as usize)
        .is_some_and(|meta| kind.matches(meta))
    {
        return;
    }
    // Under the lock, which is this list's own: only a device's first null view allocates.
    let writable = matches!(kind, RootDescriptorKind::Uav);
    match obj
        .state
        .descriptors
        .null_root_pages
        .address(&obj.state.host, writable)
    {
        // No buffer id and no guest address: nothing may treat the page as guest memory.
        Ok(address) => {
            phase.set_descriptor(
                param_index,
                address,
                NULL_ROOT_VIEW_SIZE,
                false,
                false,
                None,
                None,
            );
            rec.ensure_recording_epoch();
            crate::trace::record_null_root_view_bound();
        }
        // As for an address with no translation, an Xbox list records nothing.
        Err(_) if obj.state.is_xbox => {
            trace_va_translate_miss_with_span(
                "SetRootDescriptor",
                "null_page_unavailable",
                NULL_ROOT_VIEW_SIZE,
            );
            crate::trace::record_null_root_view_dropped();
        }
        Err(err) => rec.record_err(Err(err)),
    }
}

/// `found` for an address no placed buffer describes, or a window that reaches further behind
/// it; see the importer's `reach_behind`.
fn reach_further(
    obj: &ID3D12GraphicsCommandList,
    gpu_va: u64,
    whole_placed: Option<u64>,
    found: (gantry_host_api::BufferId, u64, u64, bool, bool),
) -> (gantry_host_api::BufferId, u64, u64, bool, bool) {
    let (_, _, rem, imported, rebar) = found;
    if !obj.state.is_xbox || whole_placed.is_some() || !imported || rebar {
        return found;
    }
    // The shadow arena knows the buffers of the first windows only.
    if obj.state.rt_control.diag_psb_uma_mode() == crate::rt_control::DiagPsbUmaMode::ShadowArena {
        return found;
    }
    // With enough behind the address, no lock is taken.
    let Some(importer) = obj.state.uma_importer.as_ref() else {
        return found;
    };
    if rem >= importer.reach_bytes() {
        return found;
    }
    let recording = || {
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    };
    // Taken out while the lookup runs: it may import, which the lock must not wait for.
    let mut held = std::mem::take(&mut recording().held_windows);
    let longer = importer.reach_behind(gpu_va, rem, &mut held);
    recording().held_windows = held;
    longer.unwrap_or(found)
}

fn record_root_descriptor(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
    kind: RootDescriptorKind,
) {
    const ROOT_DESC_MIN_SPAN: u64 = 256;
    // Address 0 names no buffer on either path, and it is a binding: it replaces the last one.
    if gpu_va == 0 {
        record_null_root_view(obj, is_compute, param_index, kind);
        return;
    }
    // Before any lookup: what is found has to outlast it until it is recorded.
    let epoch = EpochForLookup::take(obj);
    let placed_rem_src = obj
        .state
        .buffer_addrs
        .resolve_placed_remaining_with_source(gpu_va);
    let placed_rem = placed_rem_src.map(|(r, _)| r);
    // A shader holds this one address and walks on from it with a limit of its own, so a placed
    // buffer has to lie behind it to its end in one host buffer. The newest entry with a few bytes
    // left may be a window that stops inside the buffer.
    let whole_placed = obj.state.buffer_addrs.longest_placed_remaining(gpu_va);
    let min_span = whole_placed.map_or(ROOT_DESC_MIN_SPAN, |r| r.max(1));
    let translated_covering = obj
        .state
        .buffer_addrs
        .resolve_host_address_covering_with_rebar_provenance(&*obj.state.host, gpu_va, min_span);
    // An address near the end of its window: bind it through one that reaches further.
    let uav = matches!(kind, RootDescriptorKind::Uav);
    let translated_covering = match translated_covering {
        Some(found) if !uav => Some(reach_further(obj, gpu_va, whole_placed, found)),
        // Nothing with the least span behind it, or a UAV: it may be a first window that ends
        // here, with only a copy behind the address.
        found => match obj
            .state
            .uma_importer
            .as_ref()
            .filter(|_| obj.state.is_xbox && whole_placed.is_none())
            .and_then(|importer| {
                // What a UAV found in an import, which may be a copy.
                let imported = found.filter(|&(_, _, _, imported, rebar)| imported && !rebar);
                let found = imported.map(|(buffer, _, rem, _, _)| (buffer, rem));
                importer.cut_window(gpu_va, ROOT_DESC_MIN_SPAN, found)
            }) {
            Some(short) => {
                let longer = reach_further(obj, gpu_va, whole_placed, short);
                // With no further window a UAV keeps its own: a copy would take the GPU's
                // writes and never give them back.
                if longer.2 > short.2 || uav {
                    Some(longer)
                } else {
                    found
                }
            }
            None => found.map(|found| reach_further(obj, gpu_va, whole_placed, found)),
        },
    };
    // In default `Off` mode, perform ZERO extra extent lookups or clamps on the bind path.
    let diag_mode = obj.state.rt_control.diag_psb_uma_mode();
    let fast_verified_extent = if diag_mode.uses_verified_extent()
        && let Some((_, _, _, is_uma_slab, _)) = translated_covering
        && is_uma_slab
        && placed_rem.is_none()
    {
        resolve_trustworthy_uma_extent(obj, gpu_va)
    } else {
        None
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let phase = if is_compute {
        &mut rec.compute_root
    } else {
        &mut rec.graphics_root
    };
    let Some(meta) = phase.params.get(param_index as usize) else {
        return;
    };
    if !kind.matches(meta) {
        return;
    }
    // Bytes behind the address in the entry it was found in, for the counts.
    let entry_rem;
    let (
        addr,
        size,
        is_unclamped_uma,
        is_uma_slab,
        is_rebar_coherent,
        buffer_id,
        extent_meta,
        is_verified_bounded,
    ) = if let Some((buf_id, host_addr, rem, is_uma_slab, is_rebar_coherent)) = translated_covering
    {
        entry_rem = rem;
        let base_bounded = placed_rem.map_or(rem, |logical_rem| rem.min(logical_rem));
        let is_unclamped_uma = is_uma_slab && !is_rebar_coherent && placed_rem.is_none();
        let (bounded, is_verified_bounded) = match fast_verified_extent {
            Some((_, verified_rem)) if is_unclamped_uma => (base_bounded.min(verified_rem), true),
            _ => (base_bounded, false),
        };
        let extent_meta = capture_guest_extent_meta(gpu_va, placed_rem_src, is_unclamped_uma);
        (
            host_addr,
            bounded,
            is_unclamped_uma,
            is_uma_slab && !is_rebar_coherent,
            is_rebar_coherent,
            Some(buf_id),
            extent_meta,
            is_verified_bounded,
        )
    } else if obj.state.is_xbox {
        drop(rec);
        let fallback = match obj.state.uma_importer.as_ref() {
            Some(importer) => importer
                .resolve_or_auto_import_host_address_with_rebar_provenance(gpu_va, min_span)
                .or_else(|reason| {
                    // Rather a view that reaches less, which is counted, than none.
                    let short =
                        placed_rem.map_or(ROOT_DESC_MIN_SPAN, |r| ROOT_DESC_MIN_SPAN.min(r).max(1));
                    if min_span <= short {
                        return Err(reason);
                    }
                    importer
                        .resolve_or_auto_import_host_address_with_rebar_provenance(gpu_va, short)
                }),
            None => obj
                .state
                .buffer_addrs
                .resolve_host_address_with_rebar_provenance(&*obj.state.host, gpu_va)
                .ok_or(if gpu_va == 0 {
                    "zero_va"
                } else {
                    "unmapped_va"
                }),
        };
        let (buf_id, host_addr, rem, is_uma_slab, is_rebar_coherent) = match fallback {
            Ok(res) => reach_further(obj, gpu_va, whole_placed, res),
            Err(reason) => {
                crate::short_views::note_unresolved(is_compute, reason);
                trace_va_translate_miss_with_span("SetRootDescriptor", reason, min_span);
                return;
            }
        };
        let placed_rem_after_src = obj
            .state
            .buffer_addrs
            .resolve_placed_remaining_with_source(gpu_va);
        let placed_rem_after = placed_rem_after_src.map(|(r, _)| r);
        let base_bounded = placed_rem_after.map_or(rem, |logical_rem| rem.min(logical_rem));
        let is_unclamped_uma = is_uma_slab && !is_rebar_coherent && placed_rem_after.is_none();
        let (bounded, is_verified_bounded) = if diag_mode.uses_verified_extent()
            && is_unclamped_uma
            && let Some((_, verified_rem)) = resolve_trustworthy_uma_extent(obj, gpu_va)
        {
            (base_bounded.min(verified_rem), true)
        } else {
            (base_bounded, false)
        };
        rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let phase = if is_compute {
            &mut rec.compute_root
        } else {
            &mut rec.graphics_root
        };
        // Re-validate after releasing and reacquiring `rec` in case roots changed concurrently.
        let Some(meta) = phase.params.get(param_index as usize) else {
            return;
        };
        if !kind.matches(meta) {
            return;
        }
        let extent_meta = capture_guest_extent_meta(gpu_va, placed_rem_after_src, is_unclamped_uma);
        phase.set_descriptor(
            param_index,
            host_addr,
            bounded,
            is_unclamped_uma,
            is_uma_slab && !is_rebar_coherent,
            Some(buf_id),
            extent_meta,
        );
        phase.set_descriptor_guest_va(param_index, gpu_va);
        if is_rebar_coherent {
            phase.mark_rebar_coherent(param_index);
        }
        if is_verified_bounded {
            phase.mark_verified_bounded(param_index);
        } else {
            phase.set_descriptor_reach(param_index, rem);
        }
        rec.ensure_recording_epoch();
        drop(rec);
        epoch.keep();
        crate::short_views::note(&obj.state, is_compute, buf_id, host_addr, rem, whole_placed);
        return;
    } else {
        let (buf_id, host_addr, rem, is_uma_slab, is_rebar_coherent) = match obj
            .state
            .buffer_addrs
            .resolve_host_address_with_rebar_provenance(&*obj.state.host, gpu_va)
        {
            Some((buf_id, host_addr, rem, is_uma_slab, is_rebar_coherent)) => {
                (Some(buf_id), host_addr, rem, is_uma_slab, is_rebar_coherent)
            }
            None => (None, gpu_va, ROOT_DESC_MIN_SPAN, false, false),
        };
        entry_rem = rem;
        let base_bounded = placed_rem.map_or(rem, |logical_rem| rem.min(logical_rem));
        let is_unclamped_uma = is_uma_slab && !is_rebar_coherent && placed_rem.is_none();
        if diag_mode.uses_verified_extent() && is_unclamped_uma {
            drop(rec);
            let verified_extent = resolve_trustworthy_uma_extent(obj, gpu_va);
            rec = obj
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let phase = if is_compute {
                &mut rec.compute_root
            } else {
                &mut rec.graphics_root
            };
            let Some(meta) = phase.params.get(param_index as usize) else {
                return;
            };
            if !kind.matches(meta) {
                return;
            }
            let (bounded, is_verified_bounded) = match verified_extent {
                Some((_, verified_rem)) => (base_bounded.min(verified_rem), true),
                None => (base_bounded, false),
            };
            let extent_meta = capture_guest_extent_meta(gpu_va, placed_rem_src, is_unclamped_uma);
            phase.set_descriptor(
                param_index,
                host_addr,
                bounded,
                is_unclamped_uma,
                is_uma_slab && !is_rebar_coherent,
                buf_id,
                extent_meta,
            );
            phase.set_descriptor_guest_va(param_index, gpu_va);
            if is_rebar_coherent {
                phase.mark_rebar_coherent(param_index);
            }
            if is_verified_bounded {
                phase.mark_verified_bounded(param_index);
            }
            rec.ensure_recording_epoch();
            drop(rec);
            epoch.keep();
            count_root_view(obj, is_compute, buf_id, host_addr, rem, whole_placed);
            return;
        }
        let extent_meta = capture_guest_extent_meta(gpu_va, placed_rem_src, is_unclamped_uma);
        (
            host_addr,
            base_bounded,
            is_unclamped_uma,
            is_uma_slab && !is_rebar_coherent,
            is_rebar_coherent,
            buf_id,
            extent_meta,
            false,
        )
    };
    phase.set_descriptor(
        param_index,
        addr,
        size,
        is_unclamped_uma,
        is_uma_slab,
        buffer_id,
        extent_meta,
    );
    phase.set_descriptor_guest_va(param_index, gpu_va);
    if is_rebar_coherent {
        phase.mark_rebar_coherent(param_index);
    }
    if is_verified_bounded {
        phase.mark_verified_bounded(param_index);
    } else if let Some((_, _, rem, _, _)) = translated_covering
        && obj.state.is_xbox
    {
        phase.set_descriptor_reach(param_index, rem);
    }
    rec.ensure_recording_epoch();
    drop(rec);
    epoch.keep();
    count_root_view(obj, is_compute, buffer_id, addr, entry_rem, whole_placed);
}

/// Count a view that was recorded. A list of another origin keeps an address that names no
/// buffer as it is.
fn count_root_view(
    obj: &ID3D12GraphicsCommandList,
    compute: bool,
    buffer: Option<gantry_host_api::BufferId>,
    bound_at: u64,
    reached: u64,
    whole_placed: Option<u64>,
) {
    match buffer {
        Some(buffer) => {
            crate::short_views::note(&obj.state, compute, buffer, bound_at, reached, whole_placed);
        }
        None => crate::short_views::note_unresolved(compute, "unmapped_va"),
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_constant_buffer_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, true, param_index, gpu_va, RootDescriptorKind::Cbv);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_constant_buffer_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, false, param_index, gpu_va, RootDescriptorKind::Cbv);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_shader_resource_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, true, param_index, gpu_va, RootDescriptorKind::Srv);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_shader_resource_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, false, param_index, gpu_va, RootDescriptorKind::Srv);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_compute_root_unordered_access_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, true, param_index, gpu_va, RootDescriptorKind::Uav);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_graphics_root_unordered_access_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, false, param_index, gpu_va, RootDescriptorKind::Uav);
}
}
