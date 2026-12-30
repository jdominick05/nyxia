//! A bound compute pipeline that is still compiling. It is waited for at the dispatch, when the
//! bindings are there to say what it may write.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use gantry_host_api::descriptor::{Descriptor, DescriptorKind};
use gantry_host_api::pipeline::TableRange;
use gantry_host_api::resource::MemoryClass;

use super::{PhaseRootState, Recording};
use crate::cmdlist::{CommandListState, ID3D12GraphicsCommandList};
use crate::com::ComPtr;
use crate::mesh_compute_templates::ComputePipelineTemplate;
use crate::pipeline::{ID3D12PipelineState, PipelineState, UnavailablePsoInfo};
use crate::pipeline_wait::{
    self, Job, MAX_SEARCHED_UAV_SLOTS, WRITES_UNKNOWN, Waited, Writes, note_left_out,
};
use crate::resource::ResourceInner;
use crate::root_sig::RootParamMeta;

/// A reference to a pipeline state object, held so that it can be bound later.
#[derive(Clone)]
pub(crate) struct HeldPso(pub(crate) ComPtr<ID3D12PipelineState>);

// SAFETY: the reference count is atomic and the vtable static; the state is `PipelineState`,
// which the assertion below holds to `Send + Sync`.
unsafe impl Send for HeldPso {}
// SAFETY: as above.
unsafe impl Sync for HeldPso {}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<PipelineState>();
};

/// The compute pipeline a list has bound and cannot use yet.
#[derive(Clone)]
pub(crate) struct PendingCompute {
    pub(crate) pso: HeldPso,
    pub(crate) template: Arc<ComputePipelineTemplate>,
    pub(crate) job: Arc<Job>,
}

impl std::fmt::Debug for PendingCompute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingCompute")
            .field("shader", &self.job.shader())
            .finish_non_exhaustive()
    }
}

fn compiling(info: Option<UnavailablePsoInfo>) -> bool {
    info.is_some_and(|info| info.reason.starts_with("compiling"))
}

fn same_pending(rec: &Recording, pending: &PendingCompute) -> bool {
    !rec.closed
        && compiling(rec.unavailable_compute_pso)
        && rec
            .skips
            .pending_compute
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(&cur.job, &pending.job))
}

/// What the pending pipeline's dispatch may write with what is bound now, and its translation
/// if that is done.
fn pending_writes(
    obj: &ID3D12GraphicsCommandList,
    pending: &PendingCompute,
) -> (Writes, Option<()>) {
    let pso = &pending.pso.0.state;
    // Written through addresses that are not bindings.
    let through_constants = !pso.compute_mutating_root_const_va_pairs().is_empty()
        || !pso.compute_mutating_root_const_shifted_vas().is_empty()
        || !pso.compute_mutating_indirect_va_descs().is_empty();
    let resolved = pending.template.resolved_meta();
    let translated = resolved.as_ref().map(drop);
    let meta = resolved.filter(|_| !through_constants);
    let writes = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .dispatch_writes(&obj.state, meta);
    (writes, translated)
}

/// Before a dispatch: wait for the list's compute pipeline if it is still compiling, and bind it
/// when it is ready. No lock is held across a wait.
pub(in crate::cmdlist) fn wait_for_compute(this: *mut c_void, obj: &ID3D12GraphicsCommandList) {
    // Fast path before the first present, when disabled, or before any background compile ran:
    // one `Acquire` load and zero recording lock.
    if !pipeline_wait::any_background_compile() {
        return;
    }
    let lock = || {
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    };
    let pending = {
        let rec = lock();
        if rec.closed || !compiling(rec.unavailable_compute_pso) {
            return;
        }
        rec.skips.pending_compute.clone()
    };
    let (Some(pending), Some(interval)) = (pending, pipeline_wait::interval()) else {
        return;
    };
    let pipeline = Arc::as_ptr(&pending.template) as usize;
    let device = Arc::as_ptr(&obj.state.deferred_host_handle_reaper) as usize;
    // Said before the wait, so that other threads' lists do not read what this may leave stale.
    if let (writes, Some(())) = pending_writes(obj, &pending) {
        pipeline_wait::mark_stale(pipeline, device, &writes);
    }
    // A dispatch may be the only one of its kind, and nothing tells that before it has run: each
    // is waited for as long as any wait may hold the title's frames.
    let from = Instant::now();
    let waited = pending
        .job
        .wait_unless_stalled(interval.ceiling, pipeline_wait::since_last_present);
    if let Waited::Left { first } = waited {
        let (writes, _) = pending_writes(obj, &pending);
        pipeline_wait::mark_stale(pipeline, device, &writes);
        // It may have ended since the wait did.
        if let Some(result) = pending.job.result() {
            pipeline_wait::stale_compiled(pipeline, result.is_ok());
        }
        let reason = if writes.unknown {
            WRITES_UNKNOWN
        } else {
            "compiling"
        };
        if first {
            note_left_out(&pending.job, reason, from.elapsed());
        }
        let mut rec = lock();
        if same_pending(&rec, &pending)
            && let Some(info) = rec.unavailable_compute_pso.as_mut()
        {
            info.reason = reason;
        }
        return;
    }
    match waited {
        Waited::Ready(Ok(())) => {
            // Re-check under the recording lock so a concurrent `Reset`, `ClearState`, `Close`,
            // or replacement `SetPipelineState` is never overwritten by the older pending PSO.
            if !same_pending(&lock(), &pending) {
                return;
            }
            // SAFETY: `this` is the live list of this call and `pso` holds a reference.
            unsafe {
                super::super::draws::cmd_set_pipeline_state(this, pending.pso.0.as_void_ptr());
            }
        }
        Waited::Ready(Err(error)) => {
            // Left out for good, as any pipeline that cannot be made.
            pipeline_wait::stale_compiled(pipeline, false);
            let mut rec = lock();
            if !same_pending(&rec, &pending) {
                return;
            }
            rec.skips.pending_compute = None;
            rec.unavailable_compute_pso = None;
            rec.fail_deferred_compute_bind(error);
        }
        Waited::Left { .. } => {}
    }
}

/// The argument or count bytes an `ExecuteIndirect` reads: a resource, offset and length.
pub(in crate::cmdlist) type IndirectRead<'a> = (&'a ResourceInner, u64, u64);

/// Before an `ExecuteIndirect`: wait for a compiling compute pipeline it dispatches, and say
/// whether the call must be left out because what it reads may be stale.
pub(in crate::cmdlist) fn before_indirect(
    this: *mut c_void,
    obj: &ID3D12GraphicsCommandList,
    dispatch: bool,
    reads: [Option<IndirectRead<'_>>; 2],
) -> bool {
    let address = |resource: &ResourceInner, offset: u64| match resource.gpu_address {
        0 => 0,
        base => obj
            .state
            .buffer_addrs
            .translate_lookup_va(base.saturating_add(offset), 1),
    };
    if dispatch {
        wait_for_compute(this, obj);
    }
    let stale = pipeline_wait::anything_stale()
        && reads.into_iter().flatten().any(|(resource, offset, len)| {
            // What the CPU writes is never stale.
            resource.memory_class != MemoryClass::Upload
                && pipeline_wait::reads_stale(address(resource, offset), len)
        });
    if stale {
        pipeline_wait::note_indirect_left_out();
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .skips
            .gap = true;
    }
    stale
}

impl Recording {
    /// Keep what a compute bind left compiling; a bind of a graphics pipeline changes nothing.
    pub(in crate::cmdlist) fn note_compiling(
        &mut self,
        compute_bind: bool,
        pending: Option<PendingCompute>,
    ) {
        if compute_bind {
            self.skips.pending_compute = pending;
        }
    }

    /// What a dispatch of the bound compute state may write.
    pub(in crate::cmdlist) fn dispatch_writes(
        &self,
        list: &CommandListState,
        meta: Option<crate::pipeline::ComputeSpirvMeta>,
    ) -> Writes {
        let mut writes = Writes::default();
        let Some(meta) = meta else {
            writes.unknown = true;
            return writes;
        };
        writes.unknown = meta.mutating_unknown_root || meta.mutating_va_translated;
        let root = &self.compute_root;
        for (index, param) in root.params.iter().enumerate() {
            let index = index as u32;
            let through_address =
                index < 64 && meta.mutating_root_param_mask & (1_u64 << index) != 0;
            let told = match param {
                RootParamMeta::Uav { .. } => view_writes(list, root, index, &mut writes),
                RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } if through_address => {
                    view_writes(list, root, index, &mut writes)
                }
                RootParamMeta::Constants { .. } => !through_address,
                RootParamMeta::Table { ranges, .. } => {
                    table_writes(list, root, index, ranges, &mut writes)
                }
                RootParamMeta::ResourceHeap => false,
                _ => true,
            };
            writes.unknown |= !told;
        }
        writes
    }
}

/// Add `len` bytes at the guest address; `false` if the address says nothing.
fn add_write(list: &CommandListState, address: u64, len: u64, writes: &mut Writes) -> bool {
    if list.buffer_addrs.resolve_covering(address, 1).is_none() {
        return false;
    }
    writes
        .ranges
        .push((list.buffer_addrs.translate_lookup_va(address, 1), len));
    true
}

fn view_writes(
    list: &CommandListState,
    root: &PhaseRootState,
    index: u32,
    writes: &mut Writes,
) -> bool {
    let Some(&(_, size, ..)) = root.descriptors.get(&index) else {
        return true;
    };
    super::skips::root_guest_va(root, index)
        .is_some_and(|address| add_write(list, address, size, writes))
}

fn table_writes(
    list: &CommandListState,
    root: &PhaseRootState,
    index: u32,
    ranges: &[TableRange],
    writes: &mut Writes,
) -> bool {
    if !ranges
        .iter()
        .any(|r| r.kind == DescriptorKind::UnorderedAccessView)
    {
        return true;
    }
    let unbound = root
        .unbound_tables
        .get(&index)
        .map(|(heap, first)| (heap, *first));
    let bound = || {
        let table = root.tables.get(&index)?;
        Some((&table.heap, table.ranges.first()?.first))
    };
    let Some((heap, first)) = unbound.or_else(bound) else {
        return true;
    };
    let slots = heap.desc.num_descriptors as usize;
    let mut offset = 0_usize;
    let mut told = true;
    for range in ranges {
        if range.kind == DescriptorKind::UnorderedAccessView {
            if range.count > MAX_SEARCHED_UAV_SLOTS {
                return false;
            }
            let start = (first as usize).saturating_add(offset).min(slots);
            let present = (range.count as usize).min(slots - start);
            for (_, descriptor) in super::skips::read_slots(heap, start, present) {
                if let Descriptor::Buffer(view) = descriptor
                    && view.address != 0
                {
                    told &= add_write(list, view.address, view.size, writes);
                }
            }
        }
        offset = offset.saturating_add(range.count as usize);
    }
    told
}
