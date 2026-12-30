//! Xbox `ID3D12CommandQueue` slot `31` (`+0xF8`, discovery index `12`) virtual-memory page
//! mapping updates.

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::atomic::AtomicU32;
use std::time::{Duration, Instant};

use crate::com::{E_FAIL, E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK};
use crate::device::DeviceOrigin;
use crate::exports::{BackingAlias, XboxPageMappingOp, XboxPageMappingOutcome};

use super::diag::{claim_queue_trace_slot, emit_queue_diag_line};
use super::{
    CommandQueueState, D3D12XboxPageMappingRange, D3D12XboxPageMappingRegion, ID3D12CommandQueue,
    XBOX_PAGE_MAPPING_OP_MAP, XBOX_PAGE_MAPPING_OP_SKIP, XBOX_PAGE_MAPPING_OP_UNMAP,
    XBOX_QUEUE_PAGE_SIZE, XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT, is_active_queue,
};

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated slot-31 trace lines.
const QUEUE_UPDATE_PAGE_MAPPINGS_X_TRACE_CAP: u32 = 64;

/// Maximum attempts for `UpdatePageMappingsX` when `apply_page_mappings_attempt` rejects due to a
/// transient overlapping guest-memory pin (for example, a concurrent UMA auto-import ABA check or
/// transient snapshot pin).
const UPDATE_PAGE_MAPPINGS_MAX_ATTEMPTS: usize = 100;

/// Fast spin-yield attempts before falling back to short sleeps under scheduler contention.
const UPDATE_PAGE_MAPPINGS_YIELD_ATTEMPTS: usize = 64;

/// Wall-clock cap for the sleep backoff phase so a genuinely retained permanent pin still fails
/// closed promptly even on platforms with coarse sleep timer ticks.
const UPDATE_PAGE_MAPPINGS_MAX_RETRY_WAIT: Duration = Duration::from_millis(50);

static QUEUE_UPDATE_PAGE_MAPPINGS_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

fn trace_update_page_mappings_x(
    num_regions: u32,
    op_count: usize,
    backing_page_count: u32,
    flags: u32,
    hr: HRESULT,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_UPDATE_PAGE_MAPPINGS_X_TRACE_STATE,
        true,
        QUEUE_UPDATE_PAGE_MAPPINGS_X_TRACE_CAP,
    ) {
        return;
    }
    emit_queue_diag_line(&format!(
        "[nyxia-d3d12] ID3D12CommandQueue::UpdatePageMappingsX(slot={XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT}, regions={num_regions}, ops={op_count}, backing_pages={backing_page_count}, flags={flags:#x}) -> hr={}",
        crate::trace::format_hr(hr)
    ));
}

/// Two-phase validator and coalescer for Xbox `ID3D12CommandQueue` slot `31` (`+0xF8`).
///
/// Validates every region and every range entry (pointer alignment, non-null, integer overflow,
/// 64 KiB VA alignment, `phys_page_index + num_pages <= backing_page_count`, and known `op`)
/// before returning any operations, so a malformed trailing region never leaves a half-applied
/// batch.
///
/// # Safety
/// When `num_regions > 0` and `p_regions` is non-null and aligned, the caller must guarantee
/// `p_regions` is readable for `num_regions` elements and each region's `p_ranges` (when
/// `num_ranges > 0`, non-null, and aligned) is readable for `num_ranges` elements.
pub(super) unsafe fn validate_and_coalesce_page_mappings(
    num_regions: u32,
    p_regions: *const D3D12XboxPageMappingRegion,
    backing_base_va: u64,
    backing_page_count: u32,
) -> Result<Vec<XboxPageMappingOp>, HRESULT> {
    if num_regions == 0 {
        return Ok(Vec::new());
    }
    if p_regions.is_null()
        || !(p_regions as usize).is_multiple_of(align_of::<D3D12XboxPageMappingRegion>())
    {
        return Err(E_INVALIDARG);
    }
    let region_count = usize::try_from(num_regions).map_err(|_| E_INVALIDARG)?;
    let region_bytes = region_count
        .checked_mul(size_of::<D3D12XboxPageMappingRegion>())
        .ok_or(E_INVALIDARG)?;
    if region_bytes > isize::MAX as usize {
        return Err(E_INVALIDARG);
    }

    let mut backing_checked = false;
    let mut ops: Vec<XboxPageMappingOp> = Vec::new();

    for r_idx in 0..region_count {
        // SAFETY: `p_regions` was validated non-null, aligned, and bounded by `isize::MAX`.
        let region = unsafe { *p_regions.add(r_idx) };
        if region.va == 0 || !region.va.is_multiple_of(XBOX_QUEUE_PAGE_SIZE) {
            return Err(E_INVALIDARG);
        }
        if region.num_ranges == 0 {
            continue;
        }
        if region.p_ranges.is_null()
            || !(region.p_ranges as usize).is_multiple_of(align_of::<D3D12XboxPageMappingRange>())
        {
            return Err(E_INVALIDARG);
        }
        let range_count = usize::try_from(region.num_ranges).map_err(|_| E_INVALIDARG)?;
        let range_bytes = range_count
            .checked_mul(size_of::<D3D12XboxPageMappingRange>())
            .ok_or(E_INVALIDARG)?;
        if range_bytes > isize::MAX as usize {
            return Err(E_INVALIDARG);
        }

        let mut cursor = region.va;
        for range_idx in 0..range_count {
            // SAFETY: `region.p_ranges` was validated non-null, aligned, and bounded by `isize::MAX`.
            let range = unsafe { *region.p_ranges.add(range_idx) };
            let byte_len = u64::from(range.num_pages)
                .checked_mul(XBOX_QUEUE_PAGE_SIZE)
                .ok_or(E_INVALIDARG)?;
            let next_cursor = cursor.checked_add(byte_len).ok_or(E_INVALIDARG)?;
            // Ensure addresses fit in host `usize` before submitting to the mapper.
            usize::try_from(cursor).map_err(|_| E_INVALIDARG)?;
            usize::try_from(byte_len).map_err(|_| E_INVALIDARG)?;

            match range.op {
                XBOX_PAGE_MAPPING_OP_SKIP => {
                    // Advance destination cursor without touching existing mappings.
                }
                XBOX_PAGE_MAPPING_OP_MAP => {
                    let page_end = u64::from(range.phys_page_index)
                        .checked_add(u64::from(range.num_pages))
                        .ok_or(E_INVALIDARG)?;
                    if page_end > u64::from(backing_page_count) {
                        return Err(E_INVALIDARG);
                    }
                    if range.num_pages > 0 {
                        if !backing_checked {
                            if backing_base_va == 0
                                || !backing_base_va.is_multiple_of(XBOX_QUEUE_PAGE_SIZE)
                            {
                                return Err(E_INVALIDARG);
                            }
                            let backing_total_bytes = u64::from(backing_page_count)
                                .checked_mul(XBOX_QUEUE_PAGE_SIZE)
                                .ok_or(E_INVALIDARG)?;
                            backing_base_va
                                .checked_add(backing_total_bytes)
                                .ok_or(E_INVALIDARG)?;
                            backing_checked = true;
                        }
                        let backing_off = u64::from(range.phys_page_index)
                            .checked_mul(XBOX_QUEUE_PAGE_SIZE)
                            .ok_or(E_INVALIDARG)?;
                        let backing_va = backing_base_va
                            .checked_add(backing_off)
                            .ok_or(E_INVALIDARG)?;
                        usize::try_from(backing_va).map_err(|_| E_INVALIDARG)?;

                        let coalesced = matches!(
                            ops.last_mut(),
                            Some(XboxPageMappingOp::Map {
                                dest_va,
                                backing_va: prev_backing,
                                byte_len: prev_len,
                            }) if dest_va.checked_add(*prev_len) == Some(cursor)
                                && prev_backing.checked_add(*prev_len) == Some(backing_va)
                                && prev_len.checked_add(byte_len).is_some()
                        );
                        if coalesced {
                            if let Some(XboxPageMappingOp::Map {
                                byte_len: prev_len, ..
                            }) = ops.last_mut()
                            {
                                *prev_len += byte_len;
                            }
                        } else {
                            ops.push(XboxPageMappingOp::Map {
                                dest_va: cursor,
                                backing_va,
                                byte_len,
                            });
                        }
                    }
                }
                XBOX_PAGE_MAPPING_OP_UNMAP => {
                    if range.num_pages > 0 {
                        let coalesced = matches!(
                            ops.last_mut(),
                            Some(XboxPageMappingOp::Unmap {
                                dest_va,
                                byte_len: prev_len,
                            }) if dest_va.checked_add(*prev_len) == Some(cursor)
                                && prev_len.checked_add(byte_len).is_some()
                        );
                        if coalesced {
                            if let Some(XboxPageMappingOp::Unmap {
                                byte_len: prev_len, ..
                            }) = ops.last_mut()
                            {
                                *prev_len += byte_len;
                            }
                        } else {
                            ops.push(XboxPageMappingOp::Unmap {
                                dest_va: cursor,
                                byte_len,
                            });
                        }
                    }
                }
                _ => return Err(E_INVALIDARG),
            }
            cursor = next_cursor;
        }
    }

    Ok(ops)
}

/// The destination pages of `ops`, as half-open ranges.
fn dest_ranges(ops: &[XboxPageMappingOp]) -> Vec<(u64, u64)> {
    ops.iter()
        .map(|op| match *op {
            XboxPageMappingOp::Map {
                dest_va, byte_len, ..
            }
            | XboxPageMappingOp::Unmap { dest_va, byte_len } => {
                (dest_va, dest_va.saturating_add(byte_len))
            }
        })
        .collect()
}

fn prepare_page_mapping_ops(queue: &CommandQueueState, ops: &[XboxPageMappingOp]) {
    if ops.is_empty() {
        return;
    }
    let Some(uma) = queue.uma_importer() else {
        return;
    };
    let mut candidate_evict_ranges: Vec<(u64, u64)> = Vec::new();
    for op in ops {
        let (dest_va, byte_len) = match *op {
            XboxPageMappingOp::Map {
                dest_va, byte_len, ..
            }
            | XboxPageMappingOp::Unmap { dest_va, byte_len } => (dest_va, byte_len),
        };
        if byte_len == 0 {
            continue;
        }
        let Some(end) = dest_va.checked_add(byte_len) else {
            continue;
        };
        // Contiguously aliased destinations never hold permanent pins or host imports on
        // `dest_va` (imports land in the stable backing pool), so skip eviction completely.
        // For `NotAliased` (or mixed `NonContiguousOrUnmapped` batches that may include a
        // previously static `MEM_PHYSICAL` page), retain rare first-time eviction so
        // `apply_page_mappings` never encounters `overlapping_pin` without permanently
        // blacklisting `dest_va`.
        if !matches!(
            uma.resolve_backing_alias(dest_va, byte_len),
            BackingAlias::ContiguousBacking { .. }
        ) {
            candidate_evict_ranges.push((dest_va, end));
        }
    }
    if !candidate_evict_ranges.is_empty() {
        let _ = uma.evict_overlapping_slabs(&candidate_evict_ranges);
    }
}

nyxia_guest_fn! {
/// Xbox `ID3D12CommandQueue` slot `31` (`+0xF8`, discovery index `12`) handler for
/// virtual-memory GPU page mapping updates.
///
/// Uses a dedicated 6-argument Win64 signature because parameters 5 and 6
/// (`backing_page_count`, `flags`) spill onto the stack. `flags` is reserved/ignored.
pub(super) unsafe extern "win64" fn xbox_queue_update_page_mappings_x(
    this: *mut c_void,
    num_regions: u32,
    p_regions: *const D3D12XboxPageMappingRegion,
    backing_base_va: u64,
    backing_page_count: u32,
    flags: u32,
) -> HRESULT {
    if !is_active_queue(this) {
        trace_update_page_mappings_x(num_regions, 0, backing_page_count, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_queue(this)` confirmed a live registered `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        trace_update_page_mappings_x(num_regions, 0, backing_page_count, flags, E_INVALIDARG);
        return E_INVALIDARG;
    };
    if obj.state.device_origin != DeviceOrigin::Xbox {
        trace_update_page_mappings_x(num_regions, 0, backing_page_count, flags, E_NOTIMPL);
        return E_NOTIMPL;
    }
    // SAFETY: Validation of `p_regions`, `p_ranges`, alignments, and bounds occurs in phase 1
    // before any mapping operation is executed.
    let ops = match unsafe {
        validate_and_coalesce_page_mappings(
            num_regions,
            p_regions,
            backing_base_va,
            backing_page_count,
        )
    } {
        Ok(ops) => ops,
        Err(hr) => {
            trace_update_page_mappings_x(num_regions, 0, backing_page_count, flags, hr);
            return hr;
        }
    };
    if ops.is_empty() {
        trace_update_page_mappings_x(num_regions, 0, backing_page_count, flags, S_OK);
        return S_OK;
    }
    let Some(mapper) = obj.state.resolve_xbox_vm_mapper() else {
        trace_update_page_mappings_x(num_regions, ops.len(), backing_page_count, flags, E_NOTIMPL);
        return E_NOTIMPL;
    };
    // No further window is laid over these pages meanwhile, so a retry meets no new pin.
    let _held_off = obj
        .state
        .uma_importer()
        .map(|uma| uma.hold_off_further(dest_ranges(&ops)));
    let mut hr = E_FAIL;
    let mut retry_start: Option<Instant> = None;
    for attempt in 0..UPDATE_PAGE_MAPPINGS_MAX_ATTEMPTS {
        let time_exhausted = retry_start
            .is_some_and(|start| start.elapsed() >= UPDATE_PAGE_MAPPINGS_MAX_RETRY_WAIT);
        let is_final_attempt = attempt + 1 == UPDATE_PAGE_MAPPINGS_MAX_ATTEMPTS || time_exhausted;
        // Re-run preparation on every attempt so any slab imported onto a non-aliased range
        // during a retry window is evicted before re-applying.
        prepare_page_mapping_ops(&obj.state, &ops);
        match mapper.apply_page_mappings_attempt(&ops, is_final_attempt) {
            XboxPageMappingOutcome::Applied => {
                if let Some(buffer_addrs) = obj.state.buffer_addrs() {
                    buffer_addrs.apply_page_mapping_ops(&ops);
                }
                hr = S_OK;
                break;
            }
            XboxPageMappingOutcome::Failed => {
                hr = E_FAIL;
                break;
            }
            XboxPageMappingOutcome::OverlappingPin => {
                if is_final_attempt {
                    hr = E_FAIL;
                    break;
                }
                if attempt < UPDATE_PAGE_MAPPINGS_YIELD_ATTEMPTS {
                    std::thread::yield_now();
                } else {
                    retry_start.get_or_insert_with(Instant::now);
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }
    trace_update_page_mappings_x(num_regions, ops.len(), backing_page_count, flags, hr);
    hr
}
}
