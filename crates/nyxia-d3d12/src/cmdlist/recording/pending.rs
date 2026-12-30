//! A bound compute pipeline that is still compiling. It is waited for at the dispatch, when the
//! bindings are there to say what it may write.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::time::Instant;

use gantry_host_api::GpuError;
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

#[cfg(test)]
thread_local! {
    /// Run once, on the thread that is about to wait for a compile: where the title's other
    /// threads go on while the call stands.
    pub(in crate::cmdlist) static BEFORE_WAIT: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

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
    // Read first: the translation is published once and whole, so with it here, what follows sees
    // it too. The other way round, a translation that ends in between looks like one that writes
    // through bindings only.
    let resolved = pending.template.resolved_meta();
    let pso = &pending.pso.0.state;
    // Written through addresses that are not bindings.
    let through_constants = !pso.compute_mutating_root_const_va_pairs().is_empty()
        || !pso.compute_mutating_root_const_shifted_vas().is_empty()
        || !pso.compute_mutating_indirect_va_descs().is_empty();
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

/// How an `ExecuteIndirect` call relates to a compiling compute pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cmdlist) enum IndirectDispatch {
    /// Graphics draw or mesh dispatch (not a compute dispatch).
    None,
    /// Single-argument compute dispatch: current root bindings are what the dispatch will see.
    Exact,
    /// Multi-argument compute dispatch whose signature modifies root views or constants before
    /// the dispatch, so pre-call root bindings do not tell what the dispatch would write.
    ChangesRoots,
}

/// Before a dispatch: wait for the list's compute pipeline if it is still compiling, and bind it
/// when it is ready. No lock is held across a wait.
///
/// Returns `true` when the list's compute pipeline is unavailable (still compiling or failed) so
/// `ExecuteIndirect` routes through its normal unavailable-PSO `skip_ledger` path instead of
/// dropping the call as `stale_arguments`.
pub(in crate::cmdlist) fn wait_for_compute(
    this: *mut c_void,
    obj: &ID3D12GraphicsCommandList,
) -> bool {
    wait_for_compute_inner(this, obj, false)
}

fn wait_for_compute_inner(
    this: *mut c_void,
    obj: &ID3D12GraphicsCommandList,
    writes_unknown_from_signature: bool,
) -> bool {
    // Fast path before the first present, when disabled, or before any background compile ran:
    // one `Acquire` load and zero recording lock.
    if !pipeline_wait::any_background_compile() {
        return false;
    }
    let lock = || {
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    };
    let pending = {
        let rec = lock();
        if rec.closed {
            return false;
        }
        if !compiling(rec.unavailable_compute_pso) {
            return rec.unavailable_compute_pso.is_some();
        }
        rec.skips.pending_compute.clone()
    };
    let (Some(pending), Some(interval)) = (pending, pipeline_wait::interval()) else {
        return true;
    };
    let pipeline = pending.template.id();
    let device = obj.state.deferred_host_handle_reaper.id();
    // Mark `Waiting` ONLY while the job has not finished yet (re-checked under `Job::state`
    // inside `begin_wait_stale`), so an already-finished compile never spuriously blocks
    // concurrent `ExecuteIndirect` calls and an early return can never leak a stale entry
    // (`WaitGuard` cleans up on drop unless promoted by `mark_left_out_stale`).
    let wait_guard = if pending.job.result().is_none() {
        let writes = if writes_unknown_from_signature {
            Some(Writes {
                ranges: Vec::new(),
                unknown: true,
            })
        } else {
            match pending_writes(obj, &pending) {
                (writes, Some(())) => Some(writes),
                (_, None) => None,
            }
        };
        writes.and_then(|writes| {
            pending.job.begin_wait_stale(
                pipeline,
                device,
                Some(Arc::downgrade(&obj.state.host)),
                &writes,
            )
        })
    } else {
        None
    };
    // A dispatch may be the only one of its kind, and nothing tells that before it has run: each
    // is waited for as long as any wait may hold the title's frames.
    let from = Instant::now();
    #[cfg(test)]
    if let Some(meanwhile) = BEFORE_WAIT.with_borrow_mut(Option::take) {
        meanwhile();
    }
    let waited = pending
        .job
        .wait_unless_stalled(interval.ceiling, pipeline_wait::since_last_present);
    match waited {
        Waited::Left { first } => {
            let writes = if writes_unknown_from_signature {
                Writes {
                    ranges: Vec::new(),
                    unknown: true,
                }
            } else {
                pending_writes(obj, &pending).0
            };
            pending.job.mark_left_out_stale(
                pipeline,
                device,
                Some(Arc::downgrade(&obj.state.host)),
                &writes,
            );
            drop(wait_guard);
            // Paired with the `SeqCst` fence in `note_session_revoked`: if this host was revoked
            // concurrently with `mark_left_out_stale`, either `clear_revoked_sessions` observes
            // our `STALE`/`ENTRIES` write or we observe revocation here and drop the entry.
            fence(Ordering::SeqCst);
            if crate::session_host::refused_by_closed_session(
                &*obj.state.host,
                &GpuError::DeviceLost,
            ) {
                pipeline_wait::forget_stale(pipeline);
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
            true
        }
        Waited::Ready(Ok(())) => {
            drop(wait_guard);
            // `Job::finish` already transitioned any prior `Compiling` entry to `Compiled` under
            // `Job::state` before `wait_unless_stalled` could observe `state.result == Some(Ok)`.
            // Re-check under the recording lock so a concurrent `Reset`, `ClearState`, `Close`,
            // or replacement `SetPipelineState` is never overwritten by the older pending PSO.
            {
                let rec = lock();
                if !same_pending(&rec, &pending) {
                    return rec.unavailable_compute_pso.is_some();
                }
            }
            // SAFETY: `this` is the live list of this call and `pso` holds a reference.
            unsafe {
                super::super::draws::cmd_set_pipeline_state(this, pending.pso.0.as_void_ptr());
            }
            lock().unavailable_compute_pso.is_some()
        }
        Waited::Ready(Err(error)) => {
            drop(wait_guard);
            // `Job::finish` already removed any stale entry under `Job::state` on error.
            let mut rec = lock();
            if !same_pending(&rec, &pending) {
                return rec.unavailable_compute_pso.is_some();
            }
            rec.skips.pending_compute = None;
            rec.unavailable_compute_pso = None;
            rec.fail_deferred_compute_bind(error);
            true
        }
    }
}

/// The argument or count bytes an `ExecuteIndirect` reads: a resource, offset and length.
pub(in crate::cmdlist) type IndirectRead<'a> = (&'a ResourceInner, u64, u64);

/// Before an `ExecuteIndirect`: wait for a compiling compute pipeline it dispatches, and say
/// whether the call must be left out because what it reads may be stale.
pub(in crate::cmdlist) fn before_indirect(
    this: *mut c_void,
    obj: &ID3D12GraphicsCommandList,
    dispatch: IndirectDispatch,
    reads: [Option<IndirectRead<'_>>; 2],
) -> bool {
    let is_dispatch = match dispatch {
        IndirectDispatch::None => false,
        IndirectDispatch::Exact => {
            if wait_for_compute_inner(this, obj, false) {
                return false;
            }
            true
        }
        IndirectDispatch::ChangesRoots => {
            if wait_for_compute_inner(this, obj, true) {
                return false;
            }
            true
        }
    };
    if !pipeline_wait::anything_stale() {
        return false;
    }
    if !is_dispatch
        && obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .unavailable_graphics_pso
            .is_some()
    {
        return false;
    }
    let address = |resource: &ResourceInner, offset: u64| match resource.gpu_address {
        0 => 0,
        base => obj
            .state
            .buffer_addrs
            .translate_lookup_va(base.saturating_add(offset), 1),
    };
    let stale = reads.into_iter().flatten().any(|(resource, offset, len)| {
        // What the CPU writes is never stale.
        resource.memory_class != MemoryClass::Upload
            && pipeline_wait::reads_stale(address(resource, offset), len)
    });
    if stale {
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .skips
            .gap = true;
        pipeline_wait::note_indirect_left_out();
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
            for (slot, descriptor) in super::skips::read_slots(heap, start, present) {
                if let Descriptor::Buffer(view) = descriptor
                    && view.address != 0
                {
                    let guest_va = u32::try_from(start.saturating_add(slot))
                        .ok()
                        .and_then(|slot_idx| heap.get_buffer_view_meta(slot_idx))
                        .map(|meta| meta.guest_va)
                        .filter(|&va| va != 0);
                    told &= guest_va.is_some_and(|va| add_write(list, va, view.size, writes));
                }
            }
        }
        offset = offset.saturating_add(range.count as usize);
    }
    told
}
