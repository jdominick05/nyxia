//! Public `ID3D12GraphicsCommandList` query handlers (`BeginQuery`, `EndQuery`,
//! `ResolveQueryData`).

use std::ffi::c_void;
use std::sync::Arc;

use gantry_host_api::BufferId;

use crate::query_heap::{query_entry_size_for_heap, query_heap_desc};
use crate::resource::{
    BufferSubrangeResolution, ID3D12Resource, ResourceInner, is_active_resource,
};
use crate::trace::trace_cmdlist_query;
use crate::types::D3D12_RESOURCE_DIMENSION_BUFFER;

use super::epoch_pin::EpochForLookup;
use super::{ID3D12GraphicsCommandList, is_active_cmdlist};

/// Deferred query resolution operation recorded via `ResolveQueryData`.
///
/// Snapshotted on `ExecuteCommandLists` so closed command-list resubmission re-materializes
/// query results, and cleared on `Reset` and `Drop` (`ClearState` keeps already-recorded query
/// resolves).
#[derive(Clone)]
pub(crate) struct PendingQueryResolve {
    /// Public `D3D12_QUERY_TYPE` value validated against the query heap.
    pub(crate) query_type: u32,
    /// Exact public SDK byte size of a single resolved query entry.
    pub(crate) entry_size: u64,
    /// Number of contiguous queries to resolve.
    pub(crate) num_queries: u32,
    /// Destination buffer resource kept alive until `Reset`/`Drop`.
    pub(crate) dst_res: Arc<ResourceInner>,
    /// Underlying host `BufferId` of `dst_res`.
    #[allow(dead_code)]
    pub(crate) dst_buf_id: BufferId,
    /// Guest-relative destination byte offset (`aligned_destination_buffer_offset`).
    pub(crate) dst_offset: u64,
    /// Host-buffer destination byte offset (`dst_offset + dst_res.host_buffer_offset()`).
    #[allow(dead_code)]
    pub(crate) host_offset: u64,
    /// `true` for Xbox-origin command lists where `dst_res.gpu_address` may name a guest VA.
    pub(crate) is_xbox: bool,
}

fn validate_single_query(
    op: &'static str,
    this: *mut c_void,
    query_heap: *mut c_void,
    ty: u32,
    index: u32,
) {
    if !is_active_cmdlist(this) {
        trace_cmdlist_query(op, ty, 1, "invalid_cmdlist");
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        trace_cmdlist_query(op, ty, 1, "invalid_cmdlist");
        return;
    };
    {
        let rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            trace_cmdlist_query(op, ty, 1, "closed_cmdlist");
            return;
        }
    }
    let Some(heap_desc) = query_heap_desc(query_heap) else {
        trace_cmdlist_query(op, ty, 1, "invalid_query_heap");
        return;
    };
    if query_entry_size_for_heap(ty, heap_desc.ty).is_none() {
        trace_cmdlist_query(op, ty, 1, "incompatible_query_type");
        return;
    }
    if index >= heap_desc.count {
        trace_cmdlist_query(op, ty, 1, "index_out_of_bounds");
        return;
    }
    trace_cmdlist_query(op, ty, 1, "ok");
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::BeginQuery` (public slot 52, Xbox slot 56).
pub(super) unsafe extern "win64" fn cmd_begin_query(
    this: *mut c_void,
    query_heap: *mut c_void,
    ty: u32,
    index: u32,
) {
    validate_single_query("BeginQuery", this, query_heap, ty, index);
}
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::EndQuery` (public slot 53, Xbox slot 57).
pub(super) unsafe extern "win64" fn cmd_end_query(
    this: *mut c_void,
    query_heap: *mut c_void,
    ty: u32,
    index: u32,
) {
    validate_single_query("EndQuery", this, query_heap, ty, index);
}
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ResolveQueryData` (public slot 54, Xbox slot 58).
pub(super) unsafe extern "win64" fn cmd_resolve_query_data(
    this: *mut c_void,
    query_heap: *mut c_void,
    ty: u32,
    start_index: u32,
    num_queries: u32,
    destination_buffer: *mut c_void,
    aligned_destination_buffer_offset: u64,
) {
    if !is_active_cmdlist(this) {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "invalid_cmdlist");
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "invalid_cmdlist");
        return;
    };
    let Some(heap_desc) = query_heap_desc(query_heap) else {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "invalid_query_heap");
        return;
    };
    let Some(entry_size) = query_entry_size_for_heap(ty, heap_desc.ty) else {
        trace_cmdlist_query(
            "ResolveQueryData",
            ty,
            num_queries,
            "incompatible_query_type",
        );
        return;
    };
    let Some(end_index) = start_index.checked_add(num_queries) else {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "query_range_overflow");
        return;
    };
    if end_index > heap_desc.count {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "query_out_of_bounds");
        return;
    }
    if !aligned_destination_buffer_offset.is_multiple_of(8) {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "unaligned_offset");
        return;
    }
    if !is_active_resource(destination_buffer) {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "invalid_destination");
        return;
    }
    // SAFETY: `is_active_resource` confirmed a live registered `ID3D12Resource`.
    let Some(dst_obj) = (unsafe { ID3D12Resource::from_raw(destination_buffer) }) else {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "invalid_destination");
        return;
    };
    let inner = &dst_obj.state.inner;
    if inner.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER || !inner.is_buffer() {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "destination_not_buffer");
        return;
    }
    let Some(byte_len) = u64::from(num_queries).checked_mul(entry_size) else {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "size_overflow");
        return;
    };
    let Some(end_offset) = aligned_destination_buffer_offset.checked_add(byte_len) else {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "offset_overflow");
        return;
    };
    if end_offset > inner.desc.width {
        trace_cmdlist_query("ResolveQueryData", ty, num_queries, "destination_too_small");
        return;
    }
    {
        let Some(epoch) = EpochForLookup::take_if_open(obj) else {
            trace_cmdlist_query("ResolveQueryData", ty, num_queries, "closed_cmdlist");
            return;
        };
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            trace_cmdlist_query("ResolveQueryData", ty, num_queries, "closed_cmdlist");
            return;
        }
        if num_queries == 0 {
            trace_cmdlist_query("ResolveQueryData", ty, 0, "noop");
            return;
        }
        let resolved = match inner.try_buffer_handle_fast() {
            Some(Ok(h)) => {
                let Some(host_offset) = aligned_destination_buffer_offset.checked_add(h.host_offset)
                else {
                    trace_cmdlist_query("ResolveQueryData", ty, num_queries, "host_offset_overflow");
                    return;
                };
                (h.buf_id, host_offset)
            }
            Some(Err(())) => {
                let mut pinned_epoch = rec.recording_epoch;
                drop(rec);
                let (again, found) = 'found: {
                    for _ in 0..3 {
                        let sub = match inner.resolve_buffer_subrange(
                            aligned_destination_buffer_offset,
                            byte_len,
                            "ResolveQueryData",
                        ) {
                            BufferSubrangeResolution::Ready(sub) => sub,
                            BufferSubrangeResolution::NotBuffer => {
                                trace_cmdlist_query(
                                    "ResolveQueryData",
                                    ty,
                                    num_queries,
                                    "destination_not_buffer",
                                );
                                return;
                            }
                            BufferSubrangeResolution::Refused(reason) => {
                                trace_cmdlist_query(
                                    "ResolveQueryData",
                                    ty,
                                    num_queries,
                                    reason.as_str(),
                                );
                                return;
                            }
                        };
                        let mut again = obj
                            .state
                            .recording
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        if again.closed {
                            trace_cmdlist_query(
                                "ResolveQueryData",
                                ty,
                                num_queries,
                                "closed_cmdlist",
                            );
                            return;
                        }
                        again.ensure_recording_epoch();
                        if let Some(Ok(h)) = inner.try_buffer_handle_fast() {
                            let Some(host_offset) =
                                aligned_destination_buffer_offset.checked_add(h.host_offset)
                            else {
                                trace_cmdlist_query(
                                    "ResolveQueryData",
                                    ty,
                                    num_queries,
                                    "host_offset_overflow",
                                );
                                return;
                            };
                            break 'found (again, (h.buf_id, host_offset));
                        }
                        if pinned_epoch.is_some() && again.recording_epoch == pinned_epoch {
                            break 'found (again, (sub.buf_id, sub.host_offset));
                        }
                        pinned_epoch = again.recording_epoch;
                    }
                    trace_cmdlist_query("ResolveQueryData", ty, num_queries, "destination_evicted");
                    return;
                };
                rec = again;
                found
            }
            None => {
                trace_cmdlist_query("ResolveQueryData", ty, num_queries, "destination_not_buffer");
                return;
            }
        };
        epoch.keep();
        rec.pending_query_resolves.push(PendingQueryResolve {
            query_type: ty,
            entry_size,
            num_queries,
            dst_res: Arc::clone(inner),
            dst_buf_id: resolved.0,
            dst_offset: aligned_destination_buffer_offset,
            host_offset: resolved.1,
            is_xbox: obj.state.is_xbox,
        });
    }
    trace_cmdlist_query("ResolveQueryData", ty, num_queries, "ok");
}
}
