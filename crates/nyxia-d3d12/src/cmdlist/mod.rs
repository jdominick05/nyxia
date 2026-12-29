//! `ID3D12GraphicsCommandList` COM object with lazy Vulkan 1.3 dynamic render pass scoping.

mod barriers;
mod copy;
mod draws;
mod indirect;
pub(crate) mod null_view;
mod queries;
mod readback;
mod recording;
mod roots;
mod rt_replay;
pub mod shadow_arena;
mod uma;
pub mod va_table;
mod vtable;
mod xbox_slots;

#[cfg(test)]
pub(crate) mod tests;

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, GUID, HRESULT, IID_ID3D12COMMAND_LIST,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12OBJECT, S_OK,
};
#[cfg(test)]
use crate::enhanced_barriers::D3D12_BARRIER_TYPE_TEXTURE;
#[cfg(test)]
use crate::heap::CpuDescriptorSlot;
use crate::heap::{DescriptorRegistry, HeapEntry};
use crate::host_handle::DeferredHostHandleReaper;
#[cfg(test)]
use crate::pipeline::{GraphicsPipelineTemplate, ID3D12PipelineState};
use crate::resource::{DualDepthUavRegistry, ResourceInner};
#[cfg(test)]
use crate::resource::{DualDepthUavState, ResourceHandle};
#[cfg(test)]
use crate::root_sig::RootParamMeta;
#[cfg(test)]
use crate::trace::opaque_buffer_id;
#[cfg(test)]
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST, D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST, D3D12_BOX,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_INDEX_BUFFER_VIEW, D3D12_RECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_UNKNOWN,
};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
};
#[cfg(test)]
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, DescriptorTable, DispatchArgs, DrawArgs,
    DrawIndexedArgs, Extent3, IndexBufferView, Offset3, RenderPassDesc, RootDescriptor,
    ScissorRect, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::command::{CommandListKind, RootConstants};
#[cfg(test)]
use gantry_host_api::descriptor::{Descriptor, DescriptorKind, DescriptorRange};
#[cfg(test)]
use gantry_host_api::pipeline::{PrimitiveTopology, VertexElement, VertexFormat};
#[cfg(test)]
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};
#[cfg(test)]
use gantry_host_api::{
    ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId, TextureId, TextureViewId,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::mem::align_of;
#[cfg(test)]
use std::mem::size_of;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use draws::cmd_set_pipeline_state;
use readback::flush_b4g4r4a4_readbacks_for_staging;
use recording::{InlineUploadBlock, PhaseRootState, Recording, Segment, trace_cmdlist_resubmit};
use vtable::{CMDLIST_VTBL, XBOX_CMDLIST_VTBL};

pub(crate) use queries::PendingQueryResolve;
pub(crate) use readback::{
    PendingB4g4r4a4Readback, destroy_retired_buffers_after_b4g4r4a4,
    drop_b4g4r4a4_readbacks_for_fence, enqueue_b4g4r4a4_readbacks_shared,
    flush_b4g4r4a4_readbacks_for_buffer, flush_b4g4r4a4_readbacks_for_fence,
    flush_ready_b4g4r4a4_readbacks, has_pending_b4g4r4a4_readbacks,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use recording::COMPUTE_SEGMENT_MAX_DISPATCHES;
pub(crate) use recording::recheck_loop3_late_writes;
pub(crate) use recording::{Bindings, PendingTable, SkipTextures};
pub(crate) use recording::{PendingBottomOfPipeWrite, PendingGuestUmaCopy, ReplayOp};
pub use roots::{SameRootSignatureSets, snapshot_same_root_signature_sets};
pub(crate) use shadow_arena::walk_shadow_arenas;
pub use shadow_arena::{
    DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT, MAX_OWNERSHIP_RANGES,
    MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES, MAX_RECORDED_MUTATING_SHADOW_SUBRANGES,
    MutatingShadowSubrange, OWNERSHIP_HASH_PAGE_BYTES, PageHashes, PromoteMode,
    RangeClassification, RangeOwner, ResolvedShadowBuffer, ShadowArenaEnsureOutcome,
    ShadowArenaEntry, ShadowArenaOwner, ShadowChunk, ShadowOwnershipTelemetry, ShadowRange,
    ShadowResolveError, ShadowVaOverride, SlabOwnershipMap, SyntheticCanaryCheck,
    try_query_shadowed_guest_va, verify_synthetic_canary_span,
};
pub use shadow_arena::{ShadowArenaWalk, ShadowOriginWalk};
#[cfg(test)]
pub(crate) use uma::compute_uma_auto_import_window;
pub use uma::{
    BufferAddressRegistry, BufferAddressRegistryTelemetry, UmaAutoImporter,
    validate_rebar_slab_covers,
};
#[allow(unused_imports)]
pub(crate) use uma::{MAX_UMA_AUTO_IMPORT_WINDOW, contiguous_committed_readable_span};
pub use va_table::{
    GpuVaTableOwner, VA_ENTRY_FLAG_CHUNK_SPLIT, VA_ENTRY_FLAG_PLACED_CLAMPED,
    VA_ENTRY_FLAG_SPARSE_ALIAS, VA_ENTRY_FLAG_UMA_SLAB, VA_SENTINEL_ALLOC_BYTES,
    VA_SENTINEL_OFFSET_MASK, VA_SENTINEL_OFFSET_MASK_16, VA_SENTINEL_TAIL_SLACK_BYTES,
    VA_SENTINEL_WINDOW_BYTES, VA_TABLE_ENTRY_STRIDE_BYTES, VaLookupResult, VaTableBinding,
    VaTableBuildStats, VaTableEntry, VaTableHeader, VaTableSnapshot, VaTableUpload,
    build_va_table_snapshot, sentinel_load_bda, sentinel_store_bda,
    va_table_upload_visibility_barrier,
};
pub use vtable::{
    ID3D12GraphicsCommandListVtbl, ID3D12XboxGraphicsCommandListVtbl, XBOX_CMDLIST_EXT_BASE_SLOT,
    XBOX_CMDLIST_EXT_SLOT_COUNT, XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT,
    XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT, XBOX_CMDLIST_TAIL_BASE_SLOT, XBOX_CMDLIST_TAIL_SLOT_COUNT,
    XboxCmdlistTailVtbl, XboxGraphicsCommandListExtensionFn, XboxGraphicsCommandListVoidHintFn,
};
pub use xbox_slots::{DirectMeshDrawStats, snapshot_direct_mesh_draw_stats};
pub use xbox_slots::{
    XboxExtSlotStat, format_xbox_cmdlist_ext_slot_summary, format_xbox_cmdlist_ext_slot_trace,
    format_xbox_cmdlist_pre_heaps_slot_trace, snapshot_xbox_cmdlist_ext_slot_stats,
};

/// Process-wide pointer-value-only registry of live `ID3D12GraphicsCommandList` COM objects.
///
/// The registry stores only `usize` pointer values. It is a leaf lock: no pointer is
/// dereferenced, no guest input is allocated from, and no host call or trace formatting happens
/// while the lock is held. Poisoned locks are recovered with `into_inner`.
static ACTIVE_CMDLISTS: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_cmdlists() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_CMDLISTS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_cmdlist(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_cmdlists()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key);
}

fn unregister_cmdlist(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_cmdlists()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&key);
}

fn is_active_cmdlist(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_cmdlists()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key)
}

/// Validate a non-null, naturally aligned guest scalar pointer and copy one `T` value.
///
/// Returns `None` without dereferencing when `ptr` is null or not aligned for `T`.
///
/// # Safety
///
/// When `ptr` is non-null and aligned for `T`, the caller must guarantee that `ptr` points to
/// one initialized, readable `T` value.
pub(super) unsafe fn ffi_read_aligned<T: Copy>(ptr: *const T) -> Option<T> {
    if ptr.is_null() || !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    // SAFETY: Non-null and natural alignment of `T` were checked above; caller guarantees
    // readable initialized storage for one `T`.
    Some(unsafe { std::ptr::read(ptr) })
}

/// Validate an optional guest scalar pointer (`NULL` -> `Some(None)`, aligned non-null ->
/// `Some(Some(value))`, misaligned non-null -> `None`).
///
/// Returns `None` without dereferencing when `ptr` is non-null and misaligned for `T`.
///
/// # Safety
///
/// When `ptr` is non-null and aligned for `T`, the caller must guarantee that `ptr` points to
/// one initialized, readable `T` value.
pub(super) unsafe fn ffi_read_opt_aligned<T: Copy>(ptr: *const T) -> Option<Option<T>> {
    if ptr.is_null() {
        return Some(None);
    }
    // SAFETY: Caller guarantees readable initialized `T` when non-null and aligned.
    unsafe { ffi_read_aligned(ptr) }.map(Some)
}

/// RAII guard holding a pinned [`crate::resource::DeviceTimeline`] recording epoch across
/// command-list replay materialization and queue submission (`#1064`).
///
/// Releases the pinned epoch automatically on `Drop` if replay or queue submission fails before
/// [`Self::transition_to_submitted`] binds it to the submitted queue `(reaper, ticket)`.
pub(crate) struct ReplayEpochPinGuard {
    timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    epoch: u64,
    /// RT timestamp slots written by this replay, released unless it is submitted.
    rt_slots: Vec<crate::rt_control::RecordedRtTimestamp>,
    rt_collector: Option<Arc<crate::rt_control::RtTimestampCollector>>,
}

impl ReplayEpochPinGuard {
    pub(crate) fn pin(timeline: Option<Arc<crate::resource::DeviceTimeline>>) -> Self {
        let epoch = timeline.as_deref().map_or(0, |tl| tl.pin_recording_epoch());
        Self {
            timeline,
            epoch,
            rt_slots: Vec::new(),
            rt_collector: None,
        }
    }

    /// Whether the submission needs a ticket so the replay's timestamps can be read.
    pub(crate) fn has_rt_timestamps(&self) -> bool {
        !self.rt_slots.is_empty()
    }

    #[inline]
    pub(crate) fn is_pinned(&self) -> bool {
        self.timeline.is_some() && self.epoch != 0
    }

    pub(crate) fn mark_queue_failed(&self) {
        if let Some(ref tl) = self.timeline {
            tl.mark_queue_failed();
        }
    }

    pub(crate) fn transition_to_submitted(
        mut self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        if let Some(collector) = self.rt_collector.as_ref() {
            collector.commit_submitted_slots(std::mem::take(&mut self.rt_slots), reaper, ticket);
        }
        if let Some(tl) = self.timeline.take()
            && self.epoch != 0
        {
            tl.transition_epoch_to_submitted(self.epoch, reaper, ticket);
            self.epoch = 0;
        }
    }
}

impl Drop for ReplayEpochPinGuard {
    fn drop(&mut self) {
        if let Some(collector) = self.rt_collector.as_ref() {
            collector.release_unsubmitted_slots(&self.rt_slots);
        }
        if let Some(tl) = self.timeline.take()
            && self.epoch != 0
        {
            tl.release_recording_epoch(self.epoch);
            self.epoch = 0;
        }
    }
}

/// Replay `ops` onto the fresh one-shot host command list `id` (`begin` .. `end`).
///
/// When `injector` is present it observes every op: pass-boundary samples are emitted
/// immediately before `BeginRenderPass` and immediately after `EndRenderPass` replay, never
/// between them. With `None` the host sees exactly the recorded op stream.
#[cfg(test)]
pub(crate) fn replay_ops_with_boundary(
    host: &dyn HostGpu,
    id: CommandListId,
    ops: &[ReplayOp],
    injector: &mut Option<crate::frame_inspect::BoundaryInjector>,
) -> GpuResult<()> {
    replay_ops_with_boundary_and_va(
        host,
        id,
        CommandListKind::Compute,
        ops,
        injector,
        None,
        None,
        None,
        false,
        true,
    )
}

fn restore_replay_indirect_chunk(
    host: &dyn HostGpu,
    cmd: CommandListId,
    indirect_chunks: &mut Vec<BufferId>,
    buf_id: BufferId,
) -> GpuResult<()> {
    let Some(pos) = indirect_chunks.iter().position(|&id| id == buf_id) else {
        return Ok(());
    };
    let barrier = gantry_host_api::command::Barrier::buffer(
        buf_id,
        gantry_host_api::resource::ResourceState::IndirectArgument,
        gantry_host_api::resource::ResourceState::UnorderedAccess,
    );
    host.barriers(cmd, &[barrier])?;
    indirect_chunks.swap_remove(pos);
    Ok(())
}

fn restore_all_replay_indirect_chunks(
    host: &dyn HostGpu,
    cmd: CommandListId,
    indirect_chunks: &mut Vec<BufferId>,
) -> GpuResult<()> {
    if indirect_chunks.is_empty() {
        return Ok(());
    }
    let barriers: Vec<gantry_host_api::command::Barrier> = indirect_chunks
        .iter()
        .map(|&buf_id| {
            gantry_host_api::command::Barrier::buffer(
                buf_id,
                gantry_host_api::resource::ResourceState::IndirectArgument,
                gantry_host_api::resource::ResourceState::UnorderedAccess,
            )
        })
        .collect();
    host.barriers(cmd, &barriers)?;
    indirect_chunks.clear();
    Ok(())
}

fn collect_pass_indirect_shadow_chunks(
    sa: &ShadowArenaOwner,
    ops_in_pass: &[ReplayOp],
    already_indirect: &[BufferId],
) -> Vec<BufferId> {
    let mut to_transition = Vec::new();
    let mut push_addr = |address: u64, span: u64| {
        let Some((_slab_id, slab_off, entry)) = sa.find_by_slab_bda(address) else {
            return;
        };
        let end = slab_off.saturating_add(span);
        if entry.classify_range(slab_off, end) != RangeClassification::AllShadow {
            return;
        }
        if let Ok((_, _, chunk_buf)) = entry.resolve_range(slab_off, span)
            && !already_indirect.contains(&chunk_buf)
            && !to_transition.contains(&chunk_buf)
        {
            to_transition.push(chunk_buf);
        }
    };
    for op in ops_in_pass {
        match op {
            ReplayOp::EndRenderPass => break,
            ReplayOp::DrawIndirect(args)
            | ReplayOp::DrawIndexedIndirect(args)
            | ReplayOp::DrawMeshTasksIndirect(args) => {
                let default_stride = match op {
                    ReplayOp::DrawIndexedIndirect(_) => 20u32,
                    ReplayOp::DrawIndirect(_) => 16u32,
                    _ => 12u32,
                };
                let arg_span = u64::from(args.count.max(1))
                    .saturating_mul(u64::from(args.stride.max(default_stride)));
                push_addr(args.address, arg_span);
                if let Some(cnt_addr) = args.count_address {
                    push_addr(cnt_addr, 4);
                }
            }
            _ => {}
        }
    }
    to_transition
}

struct PlannedReplayIndirect {
    orig_addr: u64,
    slab_id: BufferId,
    slab_off: u64,
    span: u64,
    chunk_buf: BufferId,
    shadow_bda: u64,
    needs_promote: bool,
}

fn plan_replay_indirect_addr(
    sa: &ShadowArenaOwner,
    address: u64,
    span: u64,
) -> GpuResult<Option<PlannedReplayIndirect>> {
    let Some((slab_id, slab_off, entry)) = sa.find_by_slab_bda(address) else {
        return Ok(None);
    };
    let end = slab_off.saturating_add(span);
    match entry.classify_range(slab_off, end) {
        RangeClassification::AllGuest => Ok(None),
        class @ (RangeClassification::AllShadow | RangeClassification::Mixed) => {
            let (shadow_bda, _, chunk_buf) = match entry.resolve_range(slab_off, span) {
                Ok(r) => r,
                Err(ShadowResolveError::CrossesChunkBoundary) => return Err(GpuError::OutOfRange),
                Err(_) => return Err(GpuError::InvalidHandle),
            };
            Ok(Some(PlannedReplayIndirect {
                orig_addr: address,
                slab_id,
                slab_off,
                span,
                chunk_buf,
                shadow_bda,
                needs_promote: class == RangeClassification::Mixed,
            }))
        }
    }
}

/// Resolve recorded indirect argument and optional count buffer BDAs against live
/// [`ShadowArenaOwner`] state during replay (`#1072`, `#1096`).
///
/// - Never returns an unpromoted `S_shadow` BDA when `allow_promote == false` (inside an active
///   render pass) or after a concurrent CPU invalidation.
/// - When `allow_promote == true`, promotes all `Mixed` ranges first (restoring any chunk already
///   in `indirect_chunks` to `UnorderedAccess` before gap copies), then transitions each
///   newly-needed unique `AllShadow` chunk once from `UnorderedAccess -> IndirectArgument`.
/// - When `allow_promote == false`, only redirects `AllShadow` ranges whose chunk was already
///   pre-transitioned into `IndirectArgument` before `BeginRenderPass`.
#[allow(clippy::too_many_arguments)]
fn resolve_indirect_args_for_replay(
    host: &dyn HostGpu,
    cmd: CommandListId,
    kind: CommandListKind,
    sa: &ShadowArenaOwner,
    arg_address: u64,
    arg_span: u64,
    count_address: Option<u64>,
    allow_promote: bool,
    indirect_chunks: &mut Vec<BufferId>,
) -> GpuResult<(u64, Option<u64>)> {
    let arg_plan = plan_replay_indirect_addr(sa, arg_address, arg_span)?;
    let count_plan = match count_address {
        Some(addr) => plan_replay_indirect_addr(sa, addr, 4)?,
        None => None,
    };

    if !allow_promote {
        let eff_arg = match arg_plan {
            Some(p) if !p.needs_promote && indirect_chunks.contains(&p.chunk_buf) => p.shadow_bda,
            _ => arg_address,
        };
        let eff_cnt = match (count_address, count_plan) {
            (Some(_), Some(p)) if !p.needs_promote && indirect_chunks.contains(&p.chunk_buf) => {
                Some(p.shadow_bda)
            }
            (Some(addr), _) => Some(addr),
            (None, _) => None,
        };
        return Ok((eff_arg, eff_cnt));
    }

    // Phase 1: promote all `Mixed` ranges before emitting any `UnorderedAccess -> IndirectArgument`
    // barrier, restoring any chunk currently in `IndirectArgument` first.
    let mut arg_active = arg_plan.as_ref().is_some_and(|p| !p.needs_promote);
    if let Some(p) = arg_plan.as_ref()
        && p.needs_promote
    {
        restore_replay_indirect_chunk(host, cmd, indirect_chunks, p.chunk_buf)?;
        let _ = sa.promote_range_to_shadow(
            host,
            cmd,
            kind,
            p.slab_id,
            p.slab_off,
            p.span,
            PromoteMode::ReadModifyWrite,
        )?;
        arg_active = sa.get(p.slab_id).is_some_and(|e| {
            e.classify_range(p.slab_off, p.slab_off.saturating_add(p.span))
                == RangeClassification::AllShadow
        });
    }
    let mut count_active = count_plan.as_ref().is_some_and(|p| !p.needs_promote);
    if let Some(p) = count_plan.as_ref()
        && p.needs_promote
    {
        restore_replay_indirect_chunk(host, cmd, indirect_chunks, p.chunk_buf)?;
        let _ = sa.promote_range_to_shadow(
            host,
            cmd,
            kind,
            p.slab_id,
            p.slab_off,
            p.span,
            PromoteMode::ReadModifyWrite,
        )?;
        count_active = sa.get(p.slab_id).is_some_and(|e| {
            e.classify_range(p.slab_off, p.slab_off.saturating_add(p.span))
                == RangeClassification::AllShadow
        });
    }

    // Phase 2: transition each newly-needed unique shadow chunk once to `IndirectArgument`.
    let mut to_transition = Vec::new();
    if arg_active
        && let Some(p) = arg_plan.as_ref()
        && !indirect_chunks.contains(&p.chunk_buf)
        && !to_transition.contains(&p.chunk_buf)
    {
        to_transition.push(p.chunk_buf);
    }
    if count_active
        && let Some(p) = count_plan.as_ref()
        && !indirect_chunks.contains(&p.chunk_buf)
        && !to_transition.contains(&p.chunk_buf)
    {
        to_transition.push(p.chunk_buf);
    }
    if !to_transition.is_empty() {
        let barriers: Vec<gantry_host_api::command::Barrier> = to_transition
            .iter()
            .map(|&buf_id| {
                gantry_host_api::command::Barrier::buffer(
                    buf_id,
                    gantry_host_api::resource::ResourceState::UnorderedAccess,
                    gantry_host_api::resource::ResourceState::IndirectArgument,
                )
            })
            .collect();
        host.barriers(cmd, &barriers)?;
        indirect_chunks.extend(to_transition);
    }

    let eff_arg = match arg_plan {
        Some(p) if arg_active => p.shadow_bda,
        Some(p) => p.orig_addr,
        None => arg_address,
    };
    let eff_cnt = match (count_address, count_plan) {
        (Some(_), Some(p)) if count_active => Some(p.shadow_bda),
        (Some(_), Some(p)) => Some(p.orig_addr),
        (Some(addr), None) => Some(addr),
        (None, _) => None,
    };
    Ok((eff_arg, eff_cnt))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn replay_ops_with_boundary_and_va(
    host: &dyn HostGpu,
    id: CommandListId,
    kind: CommandListKind,
    ops: &[ReplayOp],
    injector: &mut Option<crate::frame_inspect::BoundaryInjector>,
    va_owner: Option<&GpuVaTableOwner>,
    pending_va_uploads: Option<&mut Vec<VaTableUpload>>,
    shadow_arena: Option<&ShadowArenaOwner>,
    shadow_mode: bool,
    anchors_enabled: bool,
) -> GpuResult<()> {
    replay_ops_timed(
        host,
        id,
        kind,
        ops,
        injector,
        va_owner,
        pending_va_uploads,
        shadow_arena,
        shadow_mode,
        anchors_enabled,
        None,
    )
}

/// [`replay_ops_with_boundary_and_va`], also timing marked RT dispatches.
#[allow(clippy::too_many_arguments)]
fn replay_ops_timed(
    host: &dyn HostGpu,
    id: CommandListId,
    kind: CommandListKind,
    ops: &[ReplayOp],
    injector: &mut Option<crate::frame_inspect::BoundaryInjector>,
    va_owner: Option<&GpuVaTableOwner>,
    mut pending_va_uploads: Option<&mut Vec<VaTableUpload>>,
    shadow_arena: Option<&ShadowArenaOwner>,
    shadow_mode: bool,
    anchors_enabled: bool,
    mut rt_timer: Option<rt_replay::ReplayRtTimer<'_>>,
) -> GpuResult<()> {
    host.begin_command_list(id)?;
    let active_sa = shadow_mode
        .then_some(shadow_arena)
        .flatten()
        .filter(|sa| sa.has_any());
    let mut in_pass = false;
    let mut indirect_chunks: Vec<BufferId> = Vec::new();
    for (op_idx, op) in ops.iter().enumerate() {
        if let Some(inj) = injector.as_mut() {
            inj.before_replay(id, op)?;
        }
        let rt_span = rt_timer.as_mut().and_then(|t| t.before(host, id, op));
        match op {
            ReplayOp::BeginRenderPass { .. } => {
                if let Some(sa) = active_sa {
                    let to_transition = collect_pass_indirect_shadow_chunks(
                        sa,
                        &ops[op_idx + 1..],
                        &indirect_chunks,
                    );
                    if !to_transition.is_empty() {
                        let barriers: Vec<gantry_host_api::command::Barrier> = to_transition
                            .iter()
                            .map(|&buf_id| {
                                gantry_host_api::command::Barrier::buffer(
                                    buf_id,
                                    gantry_host_api::resource::ResourceState::UnorderedAccess,
                                    gantry_host_api::resource::ResourceState::IndirectArgument,
                                )
                            })
                            .collect();
                        host.barriers(id, &barriers)?;
                        indirect_chunks.extend(to_transition);
                    }
                }
                in_pass = true;
                op.replay(host, id)?;
            }
            ReplayOp::EndRenderPass => {
                in_pass = false;
                op.replay(host, id)?;
            }
            ReplayOp::Barriers(barriers) => {
                if !in_pass
                    && !indirect_chunks.is_empty()
                    && barriers.iter().any(|b| {
                        matches!(
                            b.target,
                            gantry_host_api::command::BarrierTarget::Buffer(buf_id)
                                if indirect_chunks.contains(&buf_id)
                        )
                    })
                {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::GlobalBarriers(_) => {
                if !in_pass && !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::Dispatch(_) => {
                if !in_pass && !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::CopyBuffer(copy) if let Some(sa) = active_sa => {
                if !in_pass && kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                shadow_arena::emit_shadow_aware_buffer_copy(
                    host,
                    id,
                    kind,
                    *copy,
                    Some(sa),
                    anchors_enabled,
                )?;
            }
            ReplayOp::CopyBufferToTexture(copy) if !in_pass && let Some(sa) = active_sa => {
                let height = u64::from(copy.extent.height.max(1));
                let depth = u64::from(copy.extent.depth.max(1));
                let slice = u64::from(copy.slice_pitch)
                    .max(u64::from(copy.row_pitch).saturating_mul(height));
                let span = slice.saturating_mul(depth);
                if kind != CommandListKind::Copy
                    && span > 0
                    && !indirect_chunks.is_empty()
                    && let Some(entry) = sa.get(copy.buffer)
                    && let Some(end) = copy.buffer_offset.checked_add(span)
                    && end <= entry.total_bytes
                    && entry.classify_range(copy.buffer_offset, end)
                        != RangeClassification::AllGuest
                    && let Ok((_, _, chunk_buf)) = entry.resolve_range(copy.buffer_offset, span)
                {
                    restore_replay_indirect_chunk(host, id, &mut indirect_chunks, chunk_buf)?;
                }
                let mut exec_copy = *copy;
                let mut src_shadow_chunk = None;
                if let Some(resolved) =
                    sa.resolve_read_buffer(host, id, kind, copy.buffer, copy.buffer_offset, span)?
                    && resolved.is_shadow
                {
                    restore_replay_indirect_chunk(
                        host,
                        id,
                        &mut indirect_chunks,
                        resolved.buffer_id,
                    )?;
                    let barrier = gantry_host_api::command::Barrier::buffer(
                        resolved.buffer_id,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                        gantry_host_api::resource::ResourceState::CopySource,
                    );
                    host.barriers(id, &[barrier])?;
                    exec_copy.buffer = resolved.buffer_id;
                    exec_copy.buffer_offset = resolved.offset;
                    src_shadow_chunk = Some(resolved.buffer_id);
                }
                let copy_res = host.copy_buffer_to_texture(id, &exec_copy);
                if let Some(chunk_buf) = src_shadow_chunk {
                    let to_uav = gantry_host_api::command::Barrier::buffer(
                        chunk_buf,
                        gantry_host_api::resource::ResourceState::CopySource,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                    );
                    let _ = host.barriers(id, &[to_uav]);
                }
                copy_res?;
            }
            ReplayOp::CopyTextureToBuffer(copy) if !in_pass && let Some(sa) = active_sa => {
                let height = u64::from(copy.extent.height.max(1));
                let depth = u64::from(copy.extent.depth.max(1));
                let slice = u64::from(copy.slice_pitch)
                    .max(u64::from(copy.row_pitch).saturating_mul(height));
                let span = slice.saturating_mul(depth);
                let mut exec_copy = *copy;
                let mut dst_shadow_chunk = None;
                if span > 0
                    && let Some(entry) = sa.get(copy.buffer)
                    && let Ok((chunk_buf, off_in_chunk, _)) =
                        entry.resolve_chunk_range(copy.buffer_offset, span)
                {
                    if kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
                        restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                    }
                    let _ = sa.promote_range_to_shadow(
                        host,
                        id,
                        kind,
                        copy.buffer,
                        copy.buffer_offset,
                        span,
                        PromoteMode::ReadModifyWrite,
                    )?;
                    let to_dst = gantry_host_api::command::Barrier::buffer(
                        chunk_buf,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                        gantry_host_api::resource::ResourceState::CopyDest,
                    );
                    host.barriers(id, &[to_dst])?;
                    exec_copy.buffer = chunk_buf;
                    exec_copy.buffer_offset = off_in_chunk;
                    dst_shadow_chunk = Some(chunk_buf);
                }
                host.copy_texture_to_buffer(id, &exec_copy)?;
                if let Some(chunk_buf) = dst_shadow_chunk {
                    let to_uav = gantry_host_api::command::Barrier::buffer(
                        chunk_buf,
                        gantry_host_api::resource::ResourceState::CopyDest,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                    );
                    host.barriers(id, &[to_uav])?;
                }
            }
            ReplayOp::FillBuffer(fill) if !in_pass && let Some(sa) = active_sa => {
                if let Some(entry) = sa.get(fill.buffer) {
                    if kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
                        restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                    }
                    let _ = sa.promote_range_to_shadow(
                        host,
                        id,
                        kind,
                        fill.buffer,
                        fill.offset,
                        fill.size,
                        PromoteMode::FullOverwrite,
                    )?;
                    let end = fill.offset.saturating_add(fill.size);
                    for chunk in &entry.chunks {
                        let s = fill.offset.max(chunk.offset);
                        let e = end.min(chunk.offset.saturating_add(chunk.size));
                        if s < e {
                            let to_dst = gantry_host_api::command::Barrier::buffer(
                                chunk.buffer_id,
                                gantry_host_api::resource::ResourceState::UnorderedAccess,
                                gantry_host_api::resource::ResourceState::CopyDest,
                            );
                            host.barriers(id, &[to_dst])?;
                            let sub_fill = gantry_host_api::command::BufferFill::new(
                                chunk.buffer_id,
                                s - chunk.offset,
                                e - s,
                                fill.data,
                            );
                            host.fill_buffer(id, &sub_fill)?;
                            let to_uav = gantry_host_api::command::Barrier::buffer(
                                chunk.buffer_id,
                                gantry_host_api::resource::ResourceState::CopyDest,
                                gantry_host_api::resource::ResourceState::UnorderedAccess,
                            );
                            host.barriers(id, &[to_uav])?;
                        }
                    }
                } else {
                    op.replay(host, id)?;
                }
            }
            ReplayOp::SetVertexBuffers { first_slot, views }
                if !in_pass && let Some(sa) = active_sa =>
            {
                let mut resolved_views = Vec::with_capacity(views.len());
                for vb in views {
                    if !indirect_chunks.is_empty()
                        && let Some(entry) = sa.get(vb.buffer)
                        && let Some(end) = vb.offset.checked_add(vb.size)
                        && end <= entry.total_bytes
                        && entry.classify_range(vb.offset, end) == RangeClassification::Mixed
                        && let Ok((_, _, chunk_buf)) = entry.resolve_range(vb.offset, vb.size)
                    {
                        restore_replay_indirect_chunk(host, id, &mut indirect_chunks, chunk_buf)?;
                    }
                    if let Some(resolved) =
                        sa.resolve_read_buffer(host, id, kind, vb.buffer, vb.offset, vb.size)?
                    {
                        resolved_views.push(gantry_host_api::command::VertexBufferView {
                            buffer: resolved.buffer_id,
                            offset: resolved.offset,
                            stride: vb.stride,
                            size: vb.size,
                        });
                    } else {
                        resolved_views.push(*vb);
                    }
                }
                host.set_vertex_buffers(id, *first_slot, &resolved_views)?;
            }
            ReplayOp::SetIndexBuffer(ib) if !in_pass && let Some(sa) = active_sa => {
                if !indirect_chunks.is_empty()
                    && let Some(entry) = sa.get(ib.buffer)
                    && let Some(end) = ib.offset.checked_add(ib.size)
                    && end <= entry.total_bytes
                    && entry.classify_range(ib.offset, end) == RangeClassification::Mixed
                    && let Ok((_, _, chunk_buf)) = entry.resolve_range(ib.offset, ib.size)
                {
                    restore_replay_indirect_chunk(host, id, &mut indirect_chunks, chunk_buf)?;
                }
                if let Some(resolved) =
                    sa.resolve_read_buffer(host, id, kind, ib.buffer, ib.offset, ib.size)?
                {
                    let resolved_ib = gantry_host_api::command::IndexBufferView {
                        buffer: resolved.buffer_id,
                        offset: resolved.offset,
                        size: ib.size,
                        format: ib.format,
                    };
                    host.set_index_buffer(id, resolved_ib)?;
                } else {
                    op.replay(host, id)?;
                }
            }
            ReplayOp::SetMutatingRootDescriptor(desc) if let Some(sa) = active_sa => {
                if let Some((slab_id, slab_off, entry)) = sa.find_by_slab_bda(desc.address) {
                    let end = slab_off.saturating_add(desc.size);
                    let mut class = entry.classify_range(slab_off, end);
                    if !in_pass && !indirect_chunks.is_empty() {
                        match entry.resolve_range(slab_off, desc.size) {
                            Ok((_, _, chunk_buf)) => {
                                restore_replay_indirect_chunk(
                                    host,
                                    id,
                                    &mut indirect_chunks,
                                    chunk_buf,
                                )?;
                            }
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                    }
                    if class != RangeClassification::AllShadow && !in_pass {
                        match entry.resolve_range(slab_off, desc.size) {
                            Ok(_) => {}
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                        let _ = sa.promote_range_to_shadow(
                            host,
                            id,
                            kind,
                            slab_id,
                            slab_off,
                            desc.size,
                            PromoteMode::ReadModifyWrite,
                        )?;
                        class = entry.classify_range(slab_off, end);
                    }
                    if class == RangeClassification::AllShadow {
                        match entry.resolve_range(slab_off, desc.size) {
                            Ok((shadow_bda, _, _)) => {
                                host.set_root_descriptor(
                                    id,
                                    gantry_host_api::command::RootDescriptor {
                                        parameter: desc.parameter,
                                        address: shadow_bda,
                                        size: desc.size,
                                    },
                                )?;
                            }
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                    } else {
                        // Unpromoted / Mixed while `in_pass == true` (or raced invalidation):
                        // NEVER bind uninitialized `S_shadow` VRAM (`#1072`).
                        op.replay(host, id)?;
                    }
                } else {
                    op.replay(host, id)?;
                }
            }
            ReplayOp::SetRootDescriptor(desc) if let Some(sa) = active_sa => {
                if let Some((slab_id, slab_off, entry)) = sa.find_by_slab_bda(desc.address) {
                    let end = slab_off.saturating_add(desc.size);
                    let class = entry.classify_range(slab_off, end);
                    match class {
                        RangeClassification::AllGuest => op.replay(host, id)?,
                        RangeClassification::AllShadow => {
                            match entry.resolve_range(slab_off, desc.size) {
                                Ok((shadow_bda, _, _)) => {
                                    host.set_root_descriptor(
                                        id,
                                        gantry_host_api::command::RootDescriptor {
                                            parameter: desc.parameter,
                                            address: shadow_bda,
                                            size: desc.size,
                                        },
                                    )?;
                                }
                                Err(ShadowResolveError::CrossesChunkBoundary) => {
                                    return Err(GpuError::OutOfRange);
                                }
                                Err(_) => return Err(GpuError::InvalidHandle),
                            }
                        }
                        RangeClassification::Mixed => {
                            if !in_pass {
                                let chunk_buf = match entry.resolve_range(slab_off, desc.size) {
                                    Ok((_, _, chunk_buf)) => chunk_buf,
                                    Err(ShadowResolveError::CrossesChunkBoundary) => {
                                        return Err(GpuError::OutOfRange);
                                    }
                                    Err(_) => return Err(GpuError::InvalidHandle),
                                };
                                restore_replay_indirect_chunk(
                                    host,
                                    id,
                                    &mut indirect_chunks,
                                    chunk_buf,
                                )?;
                                let _ = sa.promote_range_to_shadow(
                                    host,
                                    id,
                                    kind,
                                    slab_id,
                                    slab_off,
                                    desc.size,
                                    PromoteMode::ReadModifyWrite,
                                )?;
                                if entry.classify_range(slab_off, end)
                                    == RangeClassification::AllShadow
                                {
                                    match entry.resolve_range(slab_off, desc.size) {
                                        Ok((shadow_bda, _, _)) => {
                                            host.set_root_descriptor(
                                                id,
                                                gantry_host_api::command::RootDescriptor {
                                                    parameter: desc.parameter,
                                                    address: shadow_bda,
                                                    size: desc.size,
                                                },
                                            )?;
                                        }
                                        Err(ShadowResolveError::CrossesChunkBoundary) => {
                                            return Err(GpuError::OutOfRange);
                                        }
                                        Err(_) => return Err(GpuError::InvalidHandle),
                                    }
                                } else {
                                    op.replay(host, id)?;
                                }
                            } else {
                                // `in_pass == true`: NEVER bind `shadow_bda` over unpromoted
                                // `Guest` gaps (`#1072`).
                                op.replay(host, id)?;
                            }
                        }
                    }
                } else {
                    op.replay(host, id)?;
                }
            }
            ReplayOp::DispatchIndirect(address) if !in_pass && let Some(sa) = active_sa => {
                if !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                let (eff_addr, _) = resolve_indirect_args_for_replay(
                    host,
                    id,
                    kind,
                    sa,
                    *address,
                    12,
                    None,
                    true,
                    &mut indirect_chunks,
                )?;
                host.dispatch_indirect(id, eff_addr)?;
            }
            ReplayOp::DispatchIndirectEx(args) if !in_pass && let Some(sa) = active_sa => {
                if !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                let arg_span =
                    u64::from(args.count.max(1)).saturating_mul(u64::from(args.stride.max(12)));
                let (eff_arg, eff_cnt) = resolve_indirect_args_for_replay(
                    host,
                    id,
                    kind,
                    sa,
                    args.address,
                    arg_span,
                    args.count_address,
                    true,
                    &mut indirect_chunks,
                )?;
                let mut eff_args = *args;
                eff_args.address = eff_arg;
                eff_args.count_address = eff_cnt;
                host.dispatch_indirect_ex(id, eff_args)?;
            }
            ReplayOp::DrawIndirect(args)
            | ReplayOp::DrawIndexedIndirect(args)
            | ReplayOp::DrawMeshTasksIndirect(args)
                if let Some(sa) = active_sa =>
            {
                let default_stride = match op {
                    ReplayOp::DrawIndexedIndirect(_) => 20u32,
                    ReplayOp::DrawIndirect(_) => 16u32,
                    _ => 12u32,
                };
                let arg_span = u64::from(args.count.max(1))
                    .saturating_mul(u64::from(args.stride.max(default_stride)));
                let (eff_arg, eff_cnt) = resolve_indirect_args_for_replay(
                    host,
                    id,
                    kind,
                    sa,
                    args.address,
                    arg_span,
                    args.count_address,
                    !in_pass,
                    &mut indirect_chunks,
                )?;
                let mut eff_args = *args;
                eff_args.address = eff_arg;
                eff_args.count_address = eff_cnt;
                match op {
                    ReplayOp::DrawIndirect(_) => host.draw_indirect(id, eff_args)?,
                    ReplayOp::DrawIndexedIndirect(_) => host.draw_indexed_indirect(id, eff_args)?,
                    ReplayOp::DrawMeshTasksIndirect(_) => {
                        host.draw_mesh_tasks_indirect(id, eff_args)?
                    }
                    _ => unreachable!(),
                }
            }
            ReplayOp::SetVaTableRootConstants {
                parameter,
                shadow_safe,
            } => {
                let Some(owner) = va_owner else {
                    return Err(GpuError::InvalidHandle);
                };
                let use_shadow_safe = *shadow_safe && shadow_mode;
                let binding = if !in_pass && let Some(uploads) = pending_va_uploads.as_deref_mut() {
                    let upload = if use_shadow_safe {
                        owner.sync_shadow_safe_snapshot_with_copy(id, kind)?
                    } else {
                        owner.sync_snapshot_with_copy(id, kind)?
                    };
                    let binding = upload.binding;
                    if upload.uploaded_new_version {
                        uploads.push(upload);
                    }
                    binding
                } else if use_shadow_safe {
                    owner.sync_shadow_safe_snapshot()?
                } else {
                    owner.sync_snapshot()?
                };
                let dwords = binding.header.to_shader_dwords();
                host.set_root_constants(id, RootConstants::new(*parameter, &dwords))?;
            }
            _ => op.replay(host, id)?,
        }
        if let (Some(timer), Some(span)) = (rt_timer.as_mut(), rt_span) {
            timer.after(host, id, span);
        }
        if let Some(inj) = injector.as_mut() {
            inj.after_replay(id, op)?;
        }
    }
    if kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
        restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
    }
    host.end_command_list(id)?;
    Ok(())
}

/// Read-only diagnostic snapshot of tracked Xbox command-list extension slot 131/132 state.
///
/// Mirrors only decoded, bounded scalar state observed on live console command-list calls. It
/// contains no guest pointers or raw addresses and has no setter; tracked values and counters
/// are cleared on list creation, `Reset`, and `ClearState`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XboxCmdlistExtStateSnapshot {
    /// Last accepted slot-131 first consumed scalar word (`rdx` low 32 bits), if any.
    pub slot_131_a1: Option<u32>,
    /// Last accepted slot-131 second consumed scalar word (`r8` low 32 bits), if any.
    pub slot_131_a2: Option<u32>,
    /// Last accepted slot-132 consumed scalar flag word (`rdx` low 32 bits), if any.
    pub slot_132_a1: Option<u32>,
    /// Accepted slot-131 call count since creation, reset, or clear-state.
    pub slot_131_accepted: u64,
    /// Accepted slot-132 call count since creation, reset, or clear-state.
    pub slot_132_accepted: u64,
}

/// Inner state of `ID3D12GraphicsCommandList`.
#[repr(C)]
pub struct CommandListState {
    /// Zeroed inline-header scratchpad mapped to COM object offsets `+0x10..+0x810`.
    ///
    /// Inline fast paths compare the `u64` at `[this + 0x18]` against the `u64` at `[this + 0x30]`
    /// and fall back to virtual dispatch when `0 >= 0`, while higher offsets (including `+0x140`
    /// and `+0x544..+0x564`) absorb inline state writes without corrupting Rust fields.
    inline_header_scratch: [AtomicU64; 256],
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Device-scoped deferred reaper for host root signatures, pipelines, and descriptor heaps.
    pub(crate) deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    /// Descriptor registry.
    pub descriptors: Arc<DescriptorRegistry>,
    /// Buffer VA registry.
    pub buffer_addrs: Arc<BufferAddressRegistry>,
    /// Live Xbox slot-133 dual depth+UAV texture registry.
    pub dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    /// Shared Xbox UMA guest-VA auto-importer retaining pins past `DeviceState` drop.
    pub uma_importer: Option<Arc<UmaAutoImporter>>,
    /// Optional read-only guest XMem logical-extent query captured from the owning device so
    /// worker threads recording command lists never depend on thread-local runtime context.
    guest_logical_extent_query:
        std::sync::OnceLock<crate::exports::GuestLogicalExtentQueryCallback>,
    /// Optional guest allocator used by Xbox slot-148 inline command-buffer upload allocations.
    pub resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    /// Device-scoped GPU VA->BDA table owner (`#933`) synchronized before VA-translated compute
    /// dispatches (`#934`).
    pub va_table: Option<Arc<GpuVaTableOwner>>,
    /// Device-scoped RT stage gate, PSO allow/deny filter, and timestamp enable flag (`#937`).
    pub rt_control: Arc<crate::rt_control::RtControlState>,
    /// Optional device-scoped internal RT GPU timestamp collector (`#937`).
    pub rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    /// Where the skipped-work log finds the texture behind a view.
    skip_textures: std::sync::OnceLock<SkipTextures>,
    /// Device-scoped retained GPU-only shadow arena owner (`#1015`), attached by `DeviceState`.
    shadow_arena: std::sync::OnceLock<Arc<ShadowArenaOwner>>,
    /// Device-scoped lazy `u32[8]` software BVH telemetry counter buffer (`#1019`), attached by
    /// `DeviceState`.
    bvh_telemetry: std::sync::OnceLock<Arc<crate::rt_control::BvhTelemetryBuffer>>,
    /// True for Xbox-origin command lists (fail-closed guest-VA translation).
    is_xbox: bool,
    recording: Mutex<Recording>,
    /// Exact COM object address of this instance (zero before registration).
    com_this: AtomicUsize,
    /// Memory ledger count.
    _live: crate::mem_ledger::LiveObject,
}

impl CommandListState {
    /// Re-zero the inline-header scratchpad so `[this + 0x18]` and `[this + 0x30]` stay `0`
    /// across command-list reuse.
    fn zero_inline_header_scratch(&self) {
        for word in &self.inline_header_scratch {
            word.store(0, Ordering::Relaxed);
        }
    }

    /// Collect closed [`CommandListId`] segments for `ExecuteCommandLists`.
    pub fn collect_closed_segments(&self) -> Option<Vec<CommandListId>> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            return None;
        }
        Some(guard.segments.iter().map(|s| s.id).collect())
    }

    /// Collect closed [`CommandListId`] segments for `ExecuteCommandLists` together with
    /// whether this command list had already been handed to `HostGpu::submit` since creation or
    /// its last `Reset`.
    ///
    /// Does not mutate `submitted_since_reset`; callers must invoke [`Self::mark_submitted`]
    /// only after the entire submission batch has been validated and is being submitted.
    pub fn collect_closed_segments_with_resubmit(&self) -> Option<(Vec<CommandListId>, bool)> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            return None;
        }
        Some((
            guard.segments.iter().map(|s| s.id).collect(),
            guard.submitted_since_reset,
        ))
    }

    /// Record that this command list has been handed to `HostGpu::submit` since creation or
    /// its last `Reset`.
    pub fn mark_submitted(&self) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.submitted_since_reset = true;
    }

    /// Transition any active recording epoch pin held by this command list to the submitted queue
    /// `(reaper, ticket)` so resources retired while this list was open/unsubmitted remain
    /// protected until `ticket` completes.
    pub(crate) fn transition_recording_epoch_to_submitted(
        &self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.transition_recording_epoch_to_submitted(reaper, ticket);
    }

    /// Return whether this command list split one or more `Compute` segments after reaching
    /// [`COMPUTE_SEGMENT_MAX_DISPATCHES`].
    pub(crate) fn has_split_compute_segments(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .has_split_compute_segments
    }

    /// Return whether this command list holds temporary scratch buffers or slot-148 inline upload
    /// blocks requiring timeline-fence retirement after queue submission.
    pub(crate) fn has_scratch_buffers(&self) -> bool {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        !guard.scratch_buffers.is_empty() || !guard.inline_upload_blocks.is_empty()
    }

    /// Return whether this command list carries uncommitted device-local VA->BDA table uploads
    /// awaiting publication after `HostGpu::submit` succeeds (`#933` / `#934`).
    pub(crate) fn has_pending_va_table_uploads(&self) -> bool {
        !self
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_va_table_uploads
            .is_empty()
    }

    /// Publish all recorded device-local VA->BDA table uploads after `HostGpu::submit` succeeds.
    ///
    /// Must only be called **after** `HostGpu::submit` accepts this command list (and after the
    /// submitting queue records its timeline ticket so retired staging/previous tables stay
    /// pinned until GPU completion).
    pub(crate) fn commit_pending_va_table_uploads(&self) {
        let uploads: Vec<VaTableUpload> = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            guard.pending_va_table_uploads.drain(..).collect()
        };
        for upload in uploads {
            upload.commit_after_submit();
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_va_table_upload_versions_for_test(&self) -> Vec<u64> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_va_table_uploads
            .iter()
            .map(|upload| upload.binding.header.version)
            .collect()
    }

    /// Drop what only the originally recorded segments could publish, after their replacement
    /// by replayed segments was submitted: their VA-table copies never ran, and their RT
    /// timestamp slots have no replay operation to write them (`#1157`).
    pub(crate) fn discard_recorded_uploads_after_replay(&self) {
        let (uploads, timestamps) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            (
                std::mem::take(&mut guard.pending_va_table_uploads),
                std::mem::take(&mut guard.recorded_rt_timestamps),
            )
        };
        drop(uploads);
        if let Some(collector) = self.rt_timestamps.as_ref() {
            collector.release_unsubmitted_slots(&timestamps);
        }
    }

    /// Return whether this command list carries recorded internal RT GPU timestamp slots
    /// awaiting submission fence tracking (`#937`).
    pub(crate) fn has_recorded_rt_timestamps(&self) -> bool {
        !self
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .recorded_rt_timestamps
            .is_empty()
    }

    #[cfg(test)]
    pub(crate) fn inject_rt_timestamp_submitted_without_tickets_for_test(&self, slot_index: u32) {
        let mut rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        rec.recorded_rt_timestamps
            .push(crate::rt_control::RecordedRtTimestamp {
                slot_index,
                tag: None,
            });
        rec.submitted_since_reset = true;
    }

    #[cfg(test)]
    pub(crate) fn recorded_rt_timestamps_len_for_test(&self) -> usize {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .recorded_rt_timestamps
            .len()
    }

    /// Transition recorded RT GPU timestamp slots into `InFlight` tied to `(reaper, ticket)`
    /// strictly AFTER `HostGpu::submit` succeeds.
    /// Free the slots recorded into this list when only a replay of it was submitted: they are
    /// never executed.
    pub(crate) fn release_unexecuted_rt_timestamps(&self) {
        let recorded = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut guard.recorded_rt_timestamps)
        };
        if let Some(collector) = self.rt_timestamps.as_ref() {
            collector.release_unsubmitted_slots(&recorded);
        }
    }

    pub(crate) fn commit_rt_timestamps_for_submit(
        &self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        let recorded: Vec<crate::rt_control::RecordedRtTimestamp> = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut guard.recorded_rt_timestamps)
        };
        if !recorded.is_empty()
            && let Some(collector) = self.rt_timestamps.as_ref()
        {
            collector.commit_submitted_slots(recorded, reaper, ticket);
        }
    }

    /// Record that this command list's current scratch buffers or inline upload blocks were
    /// submitted on `reaper`'s queue at monotonic timeline `ticket`. Repeated submissions on the
    /// same queue advance `ticket` in place to the latest submission.
    pub(crate) fn record_scratch_retire(
        &self,
        reaper: Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if guard.scratch_buffers.is_empty() && guard.inline_upload_blocks.is_empty() {
            return;
        }
        if let Some((_, existing)) = guard
            .scratch_retire_tickets
            .iter_mut()
            .find(|(r, _)| Arc::ptr_eq(r, &reaper))
        {
            *existing = (*existing).max(ticket);
        } else {
            guard.scratch_retire_tickets.push((reaper, ticket));
        }
    }

    #[cfg(test)]
    pub(crate) fn push_scratch_buffer_for_test(&self, buf_id: BufferId) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .scratch_buffers
            .push(buf_id);
    }

    #[cfg(test)]
    pub(crate) fn push_b4g4r4a4_readback_for_test(
        &self,
        staging_id: BufferId,
        dst_res: Arc<ResourceInner>,
        dst_buf_id: BufferId,
        width: u32,
        height: u32,
    ) {
        let staging_row_pitch = width * 4;
        let staging_slice_pitch = staging_row_pitch * height;
        let dst_row_pitch = width * 2;
        let dst_slice_pitch = u64::from(dst_row_pitch) * u64::from(height);
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_b4g4r4a4_readbacks
            .push(PendingB4g4r4a4Readback {
                staging_id,
                staging_row_pitch,
                staging_slice_pitch,
                dst_res,
                dst_buf_id,
                dst_base_off: 0,
                dst_row_pitch,
                dst_slice_pitch,
                extent: Extent3 {
                    width,
                    height,
                    depth: 1,
                },
            });
    }

    /// Snapshot any pending texture-to-buffer `DXGI_FORMAT_B4G4R4A4_UNORM` readback repacks
    /// recorded on this command list so resubmission enqueues them per submission without
    /// blocking `ExecuteCommandLists`.
    pub(crate) fn snapshot_pending_b4g4r4a4_readbacks(&self) -> Vec<PendingB4g4r4a4Readback> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending_b4g4r4a4_readbacks.clone()
    }

    /// Apply recorded Xbox placed texture state transitions after `HostGpu::submit` succeeds.
    pub(crate) fn apply_xbox_texture_state_transitions(&self) {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        for (backing, sub_opt, after) in &guard.pending_xbox_texture_transitions {
            backing.update_tracked_state_range(*sub_opt, *after);
        }
    }

    /// Apply recorded per-resource subresource-0 texture layout/state transitions after
    /// `HostGpu::submit` succeeds.
    pub(crate) fn apply_texture_state_transitions(&self) {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        for (inner_weak, after) in &guard.pending_texture_state_transitions {
            if let Some(inner) = inner_weak.upgrade() {
                inner.set_tracked_texture_state(*after);
            }
        }
    }

    /// Return a weak reference to the last RTV0 resource drawn on this command list (trace-only).
    pub(crate) fn last_drawn_rtv0(&self) -> Option<Weak<ResourceInner>> {
        if !crate::trace::d3d12_trace_enabled() {
            return None;
        }
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_drawn_rtv0
            .clone()
    }

    /// Snapshot shader-visible descriptor table ranges bound on this Xbox command list so
    /// `queue_execute_command_lists` can mirror post-bind CPU copies with `source=table` before
    /// the full shader-visible heap scan.
    pub(crate) fn snapshot_bound_table_ranges(&self) -> Vec<(Arc<HeapEntry>, u32, u32)> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.bound_table_ranges.clone()
    }

    #[cfg(test)]
    pub(crate) fn retain_cbv_srv_uav_heap_for_test(&self, heap: &Arc<HeapEntry>) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain_cbv_srv_uav_heap(heap);
    }

    #[cfg(test)]
    pub(crate) fn ensure_empty_graphics_segment_for_test(&self) {
        let mut rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let _ = rec.ensure_segment_kind(&*self.host, CommandListKind::Graphics);
    }

    /// Whether the recorded work binds a VA table, through which it can reach any address.
    pub(crate) fn binds_va_table(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .oldest_va_table_shadow_generation
            .is_some()
    }

    /// Snapshot every unique shader-visible `CBV_SRV_UAV` [`HeapEntry`] referenced by this
    /// command list (compute tables, graphics tables, and bound/previously-bound bindless heaps)
    /// for submit-safe `ShadowArena` descriptor reconciliation (`#1084`).
    pub(crate) fn snapshot_referenced_cbv_srv_uav_heaps(&self) -> Vec<Arc<HeapEntry>> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let mut out: Vec<Arc<HeapEntry>> = Vec::new();
        let mut push_unique = |heap: &Arc<HeapEntry>| {
            if heap.desc.ty != crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                || (heap.desc.flags & crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) == 0
                || heap.host_heap_id().is_none()
            {
                return;
            }
            if !out.iter().any(|existing| Arc::ptr_eq(existing, heap)) {
                out.push(Arc::clone(heap));
            }
        };
        for heap in &guard.retained_cbv_srv_uav_heaps {
            push_unique(heap);
        }
        if let Some(heap) = guard.bound_cbv_srv_uav_heap.as_ref() {
            push_unique(heap);
        }
        for bound in guard.compute_root.tables.values() {
            push_unique(&bound.heap);
        }
        for bound in guard.graphics_root.tables.values() {
            push_unique(&bound.heap);
        }
        out
    }

    /// Snapshot pending bottom-of-pipe guest-memory writes so closed command-list resubmission
    /// re-triggers them after each execution completes on the GPU.
    pub(crate) fn snapshot_pending_bop_writes(&self) -> Vec<PendingBottomOfPipeWrite> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending_bop_writes.clone()
    }

    /// Snapshot pending deferred guest-UMA memory copies (`CopyMemoryToMemoryX`, slot 62) so
    /// closed command-list resubmission replays them on each submission.
    pub(crate) fn snapshot_pending_uma_copies(&self) -> Vec<PendingGuestUmaCopy> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending_uma_copies.clone()
    }

    /// Snapshot pending deferred query resolutions (`ResolveQueryData`) so closed command-list
    /// resubmission re-materializes them on each submission.
    pub(crate) fn snapshot_pending_query_resolves(&self) -> Vec<PendingQueryResolve> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending_query_resolves.clone()
    }

    /// Install the owning device's read-only XMem logical-extent query on this command list.
    pub(crate) fn set_guest_logical_extent_query(
        &self,
        query: Option<crate::exports::GuestLogicalExtentQueryCallback>,
    ) {
        if let Some(q) = query {
            let _ = self.guest_logical_extent_query.set(q);
        }
    }

    /// Install the owning device's retained [`ShadowArenaOwner`] on this command list (`#1015`).
    pub(crate) fn set_shadow_arena(&self, owner: Arc<ShadowArenaOwner>) {
        let _ = self.shadow_arena.set(owner);
    }

    /// Access the owning device's retained [`ShadowArenaOwner`], if attached (`#1015`).
    #[inline]
    #[must_use]
    pub fn shadow_arena(&self) -> Option<&Arc<ShadowArenaOwner>> {
        self.shadow_arena.get()
    }

    /// Whether the list has bound a pipeline that follows guest pointers, so that it can read any
    /// mapped guest range.
    pub(crate) fn binds_va_pipeline(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .binds_va_pipeline
    }

    /// Install the owning device's lazy [`crate::rt_control::BvhTelemetryBuffer`] (`#1019`).
    pub(crate) fn set_bvh_telemetry(&self, owner: Arc<crate::rt_control::BvhTelemetryBuffer>) {
        let _ = self.bvh_telemetry.set(owner);
    }

    /// Access the owning device's lazy [`crate::rt_control::BvhTelemetryBuffer`], if attached.
    #[inline]
    #[must_use]
    pub fn bvh_telemetry(&self) -> Option<&Arc<crate::rt_control::BvhTelemetryBuffer>> {
        self.bvh_telemetry.get()
    }

    /// Resolve the active `GuestLogicalExtentQueryCallback` from this command list's owning
    /// device, its Xbox UMA importer, or the current `D3D12RuntimeContext` as a fallback.
    pub(crate) fn guest_logical_extent_query(
        &self,
    ) -> Option<crate::exports::GuestLogicalExtentQueryCallback> {
        self.guest_logical_extent_query
            .get()
            .cloned()
            .or_else(|| {
                self.uma_importer
                    .as_ref()
                    .and_then(|u| u.guest_logical_extent_query().cloned())
            })
            .or_else(|| {
                crate::exports::D3D12RuntimeContext::current()
                    .and_then(|ctx| ctx.guest_logical_extent_query.clone())
            })
    }

    /// Whether any draw/dispatch recorded since the last `Reset` was admitted via
    /// `NYXIA_DIAG_PSB_UMA_MODE=verified_extent` (`#1009`).
    pub(crate) fn has_diag_psb_uma_admitted(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .diag_psb_uma_admitted_in_list
    }

    /// Snapshot the per-command-list bounded mutating shadow subranges recorded since the last
    /// `Reset` / `ClearState` while `NYXIA_RT_DIAG_VALIDATE` was enabled (`#1016`).
    pub(crate) fn snapshot_recorded_mutating_shadow_subranges(
        &self,
    ) -> Vec<MutatingShadowSubrange> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .recorded_mutating_shadow_subranges
            .clone()
    }

    /// Instrumented shaders dispatched by this list (`NYXIA_RT_BVH_TELEMETRY=1`).
    pub(crate) fn telemetry_shaders(&self) -> Vec<crate::rt_control::TelemetryShader> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .telemetry_shaders
            .clone()
    }

    /// Snapshot candidate TLAS root guest VAs harvested from active BVH software traversal
    /// dispatches on this command list since creation or last `Reset`/`ClearState` (`#1067`).
    pub(crate) fn snapshot_recorded_traversal_roots(&self) -> Vec<u64> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .recorded_traversal_roots
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn set_diag_psb_uma_admitted_for_test(&self, admitted: bool) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .diag_psb_uma_admitted_in_list = admitted;
    }

    /// Resolve the active `VirtualAllocationQueryCallback` from the command list's Xbox UMA
    /// importer or the current `D3D12RuntimeContext`.
    pub(crate) fn virtual_allocation_query(
        &self,
    ) -> Option<crate::exports::VirtualAllocationQueryCallback> {
        self.uma_importer
            .as_ref()
            .and_then(|u| u.virtual_allocation_query().cloned())
            .or_else(|| {
                crate::exports::D3D12RuntimeContext::current()
                    .and_then(|ctx| ctx.virtual_allocation_query.clone())
            })
    }

    /// Resolve the active `GuestMemoryPinner` from the command list's Xbox UMA importer or the
    /// current `D3D12RuntimeContext` so deferred bottom-of-pipe writes hold a live writable pin.
    pub(crate) fn memory_pinner(&self) -> Option<Arc<dyn crate::exports::GuestMemoryPinner>> {
        self.uma_importer
            .as_ref()
            .and_then(|u| u.memory_pinner.clone())
            .or_else(|| {
                crate::exports::D3D12RuntimeContext::current()
                    .and_then(|ctx| ctx.memory_pinner.clone())
            })
    }

    /// Resolve the active `GuestResourceAllocator` from the command list or the current
    /// `D3D12RuntimeContext` for Xbox slot-148 inline command-buffer upload allocations.
    pub(crate) fn resource_allocator(
        &self,
    ) -> Option<Arc<dyn crate::exports::GuestResourceAllocator>> {
        self.resource_allocator.clone().or_else(|| {
            crate::exports::D3D12RuntimeContext::current()
                .and_then(|ctx| ctx.resource_allocator.clone())
        })
    }

    /// Materialize fresh one-shot [`CommandListId`] segments by replaying the recorded host
    /// command stream onto newly created command lists.
    ///
    /// For closed empty command lists (no recorded host operations), materializes a single fresh
    /// empty one-shot command list (`create` + `begin` + `end`) so D3D12 submission and
    /// device-lost/failure semantics are preserved without double-submitting a spent handle.
    /// On error, any command lists created during this call are destroyed before returning.
    ///
    /// Returned handles are not retained on this command list; callers must destroy every
    /// returned handle via [`HostGpu::destroy_command_list`] immediately after submitting them
    /// (or if the batch is aborted prior to submission).
    ///
    /// Note: this convenience wrapper releases the replay [`crate::resource::DeviceTimeline`]
    /// recording epoch pin upon return and does **not** hold it across a subsequent
    /// `HostGpu::submit`. Production queue submission must use
    /// `materialize_replay_segments_for_submit_with_va` and retain its `ReplayEpochPinGuard`
    /// through submission and `transition_to_submitted`.
    pub fn materialize_replay_segments(&self) -> GpuResult<Vec<CommandListId>> {
        self.materialize_replay_segments_impl(false, false)
            .map(|(ids, _, _, _)| ids)
    }

    /// Test-only helper mirroring [`Self::materialize_replay_segments_for_submit_with_va`]
    /// without VA-table upload collection; releases the replay epoch pin upon return (see
    /// [`Self::materialize_replay_segments`]).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn materialize_replay_segments_for_submit(
        &self,
    ) -> GpuResult<(Vec<CommandListId>, Option<u64>)> {
        self.materialize_replay_segments_impl(true, false)
            .map(|(ids, group, _, _)| (ids, group))
    }

    /// Submit-path variant of [`Self::materialize_replay_segments_for_submit`] that also collects
    /// any device-local VA->BDA table uploads recorded during replay and returns a pinned
    /// [`ReplayEpochPinGuard`] keeping referenced shadow chunks and resources alive across
    /// `submit_ids_possibly_chunked` -> `transition_epoch_to_submitted` (`#1064`).
    pub(crate) fn materialize_replay_segments_for_submit_with_va(
        &self,
    ) -> GpuResult<(
        Vec<CommandListId>,
        Option<u64>,
        Vec<VaTableUpload>,
        ReplayEpochPinGuard,
    )> {
        self.materialize_replay_segments_impl(true, true)
    }

    fn materialize_replay_segments_impl(
        &self,
        inject_boundary_samples: bool,
        collect_va_uploads: bool,
    ) -> GpuResult<(
        Vec<CommandListId>,
        Option<u64>,
        Vec<VaTableUpload>,
        ReplayEpochPinGuard,
    )> {
        let (snapshot, total_ops, empty, boundary_heaps, device_timeline) = {
            let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            if !guard.closed {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            let device_timeline = guard.device_timeline.clone().or_else(|| {
                self.shadow_arena
                    .get()
                    .and_then(|sa| sa.device_timeline().cloned())
            });
            let non_empty: Vec<(CommandListKind, Vec<ReplayOp>)> = guard
                .segments
                .iter()
                .filter(|s| !s.replay_ops.is_empty())
                .map(|s| (s.kind, s.replay_ops.clone()))
                .collect();
            let total_ops: usize = non_empty.iter().map(|(_, ops)| ops.len()).sum();
            let boundary_heaps = if inject_boundary_samples
                && crate::frame_inspect::is_capturing()
                && crate::frame_inspect::has_watched_textures()
            {
                Some(self.collect_heaps_for_ops(
                    non_empty.iter().flat_map(|(_, ops)| ops.iter()),
                    &guard,
                ))
            } else {
                None
            };
            if non_empty.is_empty() {
                let kind = guard
                    .segments
                    .first()
                    .map(|s| s.kind)
                    .unwrap_or_else(|| default_kind_for_type(guard.list_type));
                (
                    vec![(kind, Vec::new())],
                    0,
                    true,
                    boundary_heaps,
                    device_timeline,
                )
            } else {
                (non_empty, total_ops, false, boundary_heaps, device_timeline)
            }
        };
        // Pin a `DeviceTimeline` recording epoch BEFORE `replay_ops_with_boundary_and_va`
        // resolves live shadow chunks or `shadow_bda`s so concurrent `evict_shadow` cannot destroy
        // referenced chunks before the replayed submission retires (`#1064`). Automatically
        // releases on any error return before caller transitions it to a submitted queue ticket.
        let mut replay_epoch_guard = ReplayEpochPinGuard::pin(device_timeline);
        // Only a submitted replay is timed: the other callers discard it.
        if collect_va_uploads && self.rt_control.timestamps_enabled() {
            replay_epoch_guard.rt_collector = self.rt_timestamps.clone();
        }
        let host = &*self.host;
        let mut injector = match boundary_heaps.as_ref() {
            Some(heaps) => crate::frame_inspect::begin_boundary_injection(&self.host, heaps),
            None => None,
        };
        let mut created: Vec<CommandListId> = Vec::with_capacity(snapshot.len());
        let mut va_uploads: Vec<VaTableUpload> = Vec::new();
        for (kind, ops) in snapshot {
            let id = match host.create_command_list(kind) {
                Ok(id) => id,
                Err(e) => {
                    for prev in created {
                        host.destroy_command_list(prev);
                    }
                    trace_cmdlist_resubmit(
                        total_ops,
                        empty,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    return Err(e);
                }
            };
            let shadow_mode = self.rt_control.diag_psb_uma_mode()
                == crate::rt_control::DiagPsbUmaMode::ShadowArena;
            let anchors_enabled = self.rt_control.diag_shadow_anchors_enabled();
            let rt_timer = replay_epoch_guard
                .rt_collector
                .as_deref()
                .map(|c| rt_replay::ReplayRtTimer::new(c, &mut replay_epoch_guard.rt_slots));
            let replay_res = replay_ops_timed(
                host,
                id,
                kind,
                &ops,
                &mut injector,
                self.va_table.as_deref(),
                collect_va_uploads.then_some(&mut va_uploads),
                self.shadow_arena.get().map(Arc::as_ref),
                shadow_mode,
                anchors_enabled,
                rt_timer,
            );
            if let Err(e) = replay_res {
                host.destroy_command_list(id);
                for prev in created {
                    host.destroy_command_list(prev);
                }
                trace_cmdlist_resubmit(
                    total_ops,
                    empty,
                    crate::trace::classify_host_pipeline_error(&e),
                );
                return Err(e);
            }
            created.push(id);
        }
        trace_cmdlist_resubmit(total_ops, empty, "ok");
        Ok((
            created,
            injector.map(|i| i.finish()),
            va_uploads,
            replay_epoch_guard,
        ))
    }

    /// Return a read-only snapshot of tracked Xbox extension slot 131/132 state.
    #[must_use]
    pub fn xbox_ext_state_snapshot(&self) -> XboxCmdlistExtStateSnapshot {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        XboxCmdlistExtStateSnapshot {
            slot_131_a1: guard.ext_slot_131.map(|(a1, _)| a1),
            slot_131_a2: guard.ext_slot_131.map(|(_, a2)| a2),
            slot_132_a1: guard.ext_slot_132,
            slot_131_accepted: guard.ext_slot_131_accepted,
            slot_132_accepted: guard.ext_slot_132_accepted,
        }
    }

    /// Return the static label of the command-list operation that first latched a host recording
    /// error since creation or the last `Reset`, if any.
    #[must_use]
    pub fn last_recorded_error_op(&self) -> Option<&'static str> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_error_op
    }

    /// Return the classified static reason of the first latched host recording error since
    /// creation or the last `Reset`, if any.
    #[must_use]
    pub fn last_recorded_error_reason(&self) -> Option<&'static str> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_error
            .as_ref()
            .map(crate::trace::classify_host_pipeline_error)
    }

    /// Snapshot recorded indirect draw argument captures for the opt-in frame inspector.
    ///
    /// Callers must guard this behind [`crate::frame_inspect::is_capturing`].
    pub(crate) fn snapshot_indirect_captures_for_frame_inspect(
        &self,
    ) -> Vec<crate::frame_inspect::LocalIndirectCapture> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.local_indirect_captures.clone()
    }

    fn collect_heaps_for_ops<'a>(
        &self,
        ops: impl IntoIterator<Item = &'a ReplayOp>,
        guard: &Recording,
    ) -> crate::frame_inspect::HeapLookup {
        let mut wanted: HashSet<gantry_host_api::DescriptorHeapId> = HashSet::new();
        for op in ops {
            if let ReplayOp::SetDescriptorTable { ranges, .. } = op {
                wanted.extend(ranges.iter().map(|r| r.heap));
            }
        }
        let mut heaps = self.descriptors.heaps_by_host_ids(&wanted);
        if heaps.len() < wanted.len() {
            // Heaps released since recording are gone from the registry; the command list's own
            // bound-table state may still keep them alive.
            let bound = guard
                .compute_root
                .tables
                .values()
                .chain(guard.graphics_root.tables.values())
                .map(|t| &t.heap)
                .chain(guard.bound_table_ranges.iter().map(|(h, _, _)| h));
            for heap in bound {
                if let Some(id) = heap.host_heap_id()
                    && wanted.contains(&id)
                {
                    heaps.entry(id).or_insert_with(|| Arc::clone(heap));
                }
            }
        }
        heaps
    }

    /// Snapshot recorded replay operations, local skip events, and the descriptor heaps referenced
    /// by recorded `SetDescriptorTable` ops for the opt-in frame inspector.
    ///
    /// Callers must guard this behind [`crate::frame_inspect::is_capturing`].
    pub(crate) fn snapshot_for_frame_inspect(
        &self,
    ) -> (
        Vec<ReplayOp>,
        Vec<crate::frame_inspect::LocalSkipEvent>,
        crate::frame_inspect::HeapLookup,
    ) {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let ops: Vec<ReplayOp> = guard
            .segments
            .iter()
            .flat_map(|s| s.replay_ops.iter().cloned())
            .collect();
        let skips = guard.local_skip_events.clone();
        let heaps = self.collect_heaps_for_ops(ops.iter(), &guard);
        (ops, skips, heaps)
    }
}

impl Drop for CommandListState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_cmdlist(this as *mut c_void);
        }
        let (segs, pending, inline_blocks, was_submitted, mut retire_tickets, unsubmitted_rt_ts) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            let segs: Vec<Segment> = guard.segments.drain(..).collect();
            let pending: Vec<BufferId> = guard.scratch_buffers.drain(..).collect();
            let inline_blocks: Vec<InlineUploadBlock> =
                std::mem::take(&mut guard.inline_upload_blocks);
            let retire_tickets = std::mem::take(&mut guard.scratch_retire_tickets);
            let unsubmitted_rt_ts = std::mem::take(&mut guard.recorded_rt_timestamps);
            guard.pending_b4g4r4a4_readbacks.clear();
            guard.pending_xbox_texture_transitions.clear();
            guard.pending_texture_state_transitions.clear();
            guard.pending_bop_writes.clear();
            guard.pending_uma_copies.clear();
            guard.pending_query_resolves.clear();
            guard.bound_table_ranges.clear();
            guard.retained_cbv_srv_uav_heaps.clear();
            guard.pending_va_table_uploads.clear();
            guard.last_va_table_binding = None;
            guard.last_shadow_safe_va_table_binding = None;
            guard.bound_va_table_state = None;
            guard.segment_bound_descriptor_params.clear();
            guard.release_recording_epoch();
            (
                segs,
                pending,
                inline_blocks,
                guard.submitted_since_reset,
                retire_tickets,
                unsubmitted_rt_ts,
            )
        };
        if !unsubmitted_rt_ts.is_empty()
            && let Some(collector) = self.rt_timestamps.as_ref()
        {
            if !was_submitted || self.host.wait_idle().is_ok() {
                collector.release_unsubmitted_slots(&unsubmitted_rt_ts);
            } else {
                // Fail closed when `wait_idle()` fails on a submitted-without-tickets command list:
                // poison the slots (mirroring fence-failure poisoning) so Vulkan never reuses
                // query indices from potentially still-executing submissions.
                collector.poison_unsubmitted_slots(&unsubmitted_rt_ts);
            }
        }
        for seg in segs {
            self.host.destroy_command_list(seg.id);
        }
        if !inline_blocks.is_empty() {
            for block in &inline_blocks {
                self.buffer_addrs.remove_by_id(block.buf_id);
            }
            let quiesced = if !retire_tickets.is_empty() {
                let mut all_ok = true;
                for (reaper, ticket) in &retire_tickets {
                    if reaper.wait_and_reap_ticket(*ticket).is_err() {
                        all_ok = false;
                        break;
                    }
                }
                all_ok
            } else if was_submitted {
                self.host.wait_idle().is_ok()
            } else {
                true
            };
            if quiesced {
                for block in inline_blocks {
                    block.destroy_after_quiesce(&*self.host);
                }
                if !pending.is_empty() {
                    if let Some((last_reaper, last_ticket)) = retire_tickets.pop() {
                        last_reaper.retire(last_ticket, pending);
                    } else if was_submitted {
                        flush_b4g4r4a4_readbacks_for_staging(&self.host, &pending);
                        for buf_id in pending {
                            self.host.destroy_buffer(buf_id);
                        }
                    } else {
                        for buf_id in pending {
                            self.host.destroy_buffer(buf_id);
                        }
                    }
                }
            } else {
                for block in inline_blocks {
                    block.leak_on_quiesce_failure();
                }
            }
        } else if !pending.is_empty() {
            if let Some((last_reaper, last_ticket)) = retire_tickets.pop() {
                let mut earlier_ok = true;
                for (reaper, ticket) in retire_tickets {
                    if reaper.wait_and_reap_ticket(ticket).is_err() {
                        earlier_ok = false;
                        break;
                    }
                }
                if earlier_ok {
                    last_reaper.retire(last_ticket, pending);
                }
            } else if was_submitted {
                // Fallback for command lists submitted directly via raw `HostGpu::submit` outside
                // `CommandQueue`: confirm GPU quiescence before destroying scratch buffers. On
                // failure (e.g. device loss) skip destroying potentially in-flight handles.
                if self.host.wait_idle().is_ok() {
                    flush_b4g4r4a4_readbacks_for_staging(&self.host, &pending);
                    for buf_id in pending {
                        self.host.destroy_buffer(buf_id);
                    }
                }
            } else {
                // Never submitted: destroy scratch buffers immediately with zero `wait_idle()`.
                for buf_id in pending {
                    self.host.destroy_buffer(buf_id);
                }
            }
        }
    }
}

impl ComImpl for CommandListState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12COMMAND_LIST,
        IID_ID3D12GRAPHICS_COMMAND_LIST,
    ];
}

/// `ID3D12GraphicsCommandList` COM object type.
pub type ID3D12GraphicsCommandList = ComObject<ID3D12GraphicsCommandListVtbl, CommandListState>;
fn default_kind_for_type(ty: D3D12_COMMAND_LIST_TYPE) -> CommandListKind {
    match ty {
        D3D12_COMMAND_LIST_TYPE_COMPUTE => CommandListKind::Compute,
        D3D12_COMMAND_LIST_TYPE_COPY => CommandListKind::Copy,
        _ => CommandListKind::Graphics,
    }
}

/// Create a new desktop `ID3D12GraphicsCommandList` COM object in the recording state.
pub fn new_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_reaper(
        host,
        descriptors,
        buffer_addrs,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        list_type,
        initial_pso,
    )
}

/// Create a new desktop `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`].
pub fn new_command_list_with_reaper(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_reaper_and_timeline(
        host,
        descriptors,
        buffer_addrs,
        deferred_host_handle_reaper,
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new desktop `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`] and [`crate::resource::DeviceTimeline`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_command_list_with_reaper_and_timeline(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_vtbl(
        &CMDLIST_VTBL,
        host,
        descriptors,
        buffer_addrs,
        Arc::new(RwLock::new(HashMap::new())),
        None,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        initial_pso,
        false,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object using
/// [`ID3D12XboxGraphicsCommandListVtbl`] (`XBOX_CMDLIST_VTBL`) in the recording state.
pub fn new_xbox_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object with an optional shared
/// [`UmaAutoImporter`] for zero-copy UMA guest-VA buffer resolution.
pub fn new_xbox_command_list_with_uma(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma_and_allocator(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` COM object with an optional shared
/// [`UmaAutoImporter`] and an optional [`crate::exports::GuestResourceAllocator`] backing
/// slot-148 inline command-buffer upload allocations.
#[allow(clippy::too_many_arguments)]
pub fn new_xbox_command_list_with_uma_and_allocator(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma_allocator_and_reaper(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        Arc::new(DeferredHostHandleReaper::new_detached()),
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`].
#[allow(clippy::too_many_arguments)]
pub fn new_xbox_command_list_with_uma_allocator_and_reaper(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        deferred_host_handle_reaper,
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        list_type,
        initial_pso,
    )
}

/// Create a new Xbox-origin `ID3D12GraphicsCommandList` sharing the device's
/// [`DeferredHostHandleReaper`] and [`crate::resource::DeviceTimeline`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    // SAFETY: `ID3D12XboxGraphicsCommandListVtbl` and `ID3D12GraphicsCommandListVtbl` are both
    // `#[repr(C)]` structs of exactly 256 non-null `extern "win64"` function pointers (verified by
    // compile-time assertions above). `ComObject::new` stores the pointer (or copies 256 `usize`
    // words when wrapping), and `IUnknown` slots `0..=2` use
    // `unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>()` so `Release` drops the
    // exact same `ComObject<ID3D12GraphicsCommandListVtbl, CommandListState>` allocation. No Rust
    // code dereferences shifted desktop fields through `obj.vtbl` on an Xbox command list.
    let vtbl: &'static ID3D12GraphicsCommandListVtbl = unsafe {
        &*(&XBOX_CMDLIST_VTBL as *const ID3D12XboxGraphicsCommandListVtbl
            as *const ID3D12GraphicsCommandListVtbl)
    };
    new_command_list_with_vtbl_and_allocator(
        vtbl,
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        resource_allocator,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        initial_pso,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn new_command_list_with_vtbl(
    vtbl: &'static ID3D12GraphicsCommandListVtbl,
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
    is_xbox: bool,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    new_command_list_with_vtbl_and_allocator(
        vtbl,
        host,
        descriptors,
        buffer_addrs,
        dual_depth_uav_textures,
        uma_importer,
        None,
        deferred_host_handle_reaper,
        device_timeline,
        va_table,
        rt_control,
        rt_timestamps,
        list_type,
        initial_pso,
        is_xbox,
    )
}

#[allow(clippy::too_many_arguments)]
fn new_command_list_with_vtbl_and_allocator(
    vtbl: &'static ID3D12GraphicsCommandListVtbl,
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    resource_allocator: Option<Arc<dyn crate::exports::GuestResourceAllocator>>,
    deferred_host_handle_reaper: Arc<DeferredHostHandleReaper>,
    device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    va_table: Option<Arc<GpuVaTableOwner>>,
    rt_control: Arc<crate::rt_control::RtControlState>,
    rt_timestamps: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
    is_xbox: bool,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    let kind = default_kind_for_type(list_type);
    let id = host.create_command_list(kind)?;
    if let Err(e) = host.begin_command_list(id) {
        host.destroy_command_list(id);
        return Err(e);
    }
    let rec = Recording {
        list_type,
        is_xbox,
        segments: vec![Segment {
            id,
            kind,
            ended: false,
            dispatch_count: 0,
            replay_ops: Vec::new(),
        }],
        has_split_compute_segments: false,
        scratch_buffers: Vec::new(),
        inline_upload_blocks: Vec::new(),
        scratch_retire_tickets: Vec::new(),
        pending_b4g4r4a4_readbacks: Vec::new(),
        pending_xbox_texture_transitions: Vec::new(),
        pending_texture_state_transitions: Vec::new(),
        pending_bop_writes: Vec::new(),
        pending_uma_copies: Vec::new(),
        pending_query_resolves: Vec::new(),
        bound_table_ranges: Vec::new(),
        closed: false,
        submitted_since_reset: false,
        in_pass: false,
        device_timeline,
        recording_epoch: None,
        bound_rtvs: Vec::new(),
        bound_rtv0_dims: None,
        bound_rtv0_tex_id: None,
        last_drawn_rtv0: None,
        bound_dsv: None,
        compute_root: PhaseRootState::default(),
        graphics_root: PhaseRootState::default(),
        compute_pso: None,
        compute_workgroup_size: [1, 1, 1],
        compute_pso_uses_unrooted_bda: false,
        compute_pso_uses_va_translated_bda: false,
        binds_va_pipeline: false,
        compute_pso_uses_bvh_software_traversal: false,
        compute_pso_shader_digest: None,
        compute_pso_va_table_root_param: None,
        compute_pso_bvh_telemetry_root_param: None,
        recorded_rt_timestamps: Vec::new(),
        pending_va_table_uploads: Vec::new(),
        loop3_scans: Default::default(),
        oldest_va_table_shadow_generation: None,
        last_va_table_binding: None,
        last_shadow_safe_va_table_binding: None,
        bound_va_table_state: None,
        segment_bound_descriptor_params: HashSet::new(),
        compute_pso_uses_unguarded_psb_bitcast: false,
        compute_pso_uses_guarded_mutating_psb_bitcast: false,
        compute_pso_uses_unbounded_psb_bitcast: false,
        compute_pso_mutating_root_param_mask: 0,
        compute_pso_mutating_unknown_root: true,
        compute_pso_mutating_va_translated: false,
        compute_pso_mutating_root_const_va_pairs: Arc::from([]),
        compute_pso_mutating_root_const_shifted_vas: Arc::from([]),
        compute_pso_mutating_indirect_va_descs: Arc::from([]),
        graphics_pso: None,
        graphics_pso_uses_unrooted_bda: false,
        graphics_pso_uses_va_translated_bda: false,
        graphics_pso_va_table_root_param: None,
        graphics_pso_uses_unguarded_psb_bitcast: false,
        graphics_pso_uses_guarded_mutating_psb_bitcast: false,
        graphics_pso_uses_unbounded_psb_bitcast: false,
        graphics_pso_mutating_root_param_mask: 0,
        graphics_pso_mutating_unknown_root: true,
        graphics_pso_mutating_va_translated: false,
        diag_psb_uma_admitted_in_list: false,
        recorded_mutating_shadow_subranges: Vec::new(),
        recorded_traversal_roots: Vec::new(),
        telemetry_shaders: Vec::new(),
        last_shadow_generation: 0,
        last_graphics_shadow_generation: 0,
        last_ia_shadow_generation: 0,
        ia_shadow_redirected: false,
        shadow_chunks_in_indirect_state: Vec::new(),
        unavailable_compute_pso: None,
        unavailable_graphics_pso: None,
        skips: Default::default(),
        bound_graphics_variant: None,
        topology: None,
        raw_topology: 0,
        descriptor_heaps: Vec::new(),
        bound_cbv_srv_uav_heap: None,
        retained_cbv_srv_uav_heaps: Vec::new(),
        retained_compute_pipelines: Vec::new(),
        retained_graphics_pipelines: Vec::new(),
        retained_mesh_pipelines: Vec::new(),
        retained_descriptor_heaps: Vec::new(),
        retained_root_signatures: Vec::new(),
        viewports: Vec::new(),
        scissors: Vec::new(),
        stencil_ref: None,
        blend_factor: None,
        depth_bounds: None,
        vertex_buffers: Vec::new(),
        guest_vertex_buffers: BTreeMap::new(),
        index_buffer: None,
        guest_index_buffer: None,
        last_error: None,
        last_error_op: None,
        ext_slot_131: None,
        ext_slot_132: None,
        ext_slot_131_accepted: 0,
        ext_slot_132_accepted: 0,
        local_skip_events: Vec::new(),
        local_indirect_captures: Vec::new(),
    };
    let ptr = ComObject::new(
        vtbl,
        CommandListState {
            _live: crate::mem_ledger::LiveObject::command_list(),
            inline_header_scratch: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            deferred_host_handle_reaper,
            descriptors,
            buffer_addrs,
            dual_depth_uav_textures,
            uma_importer,
            guest_logical_extent_query: std::sync::OnceLock::new(),
            resource_allocator,
            va_table,
            rt_control,
            rt_timestamps,
            skip_textures: std::sync::OnceLock::new(),
            shadow_arena: std::sync::OnceLock::new(),
            bvh_telemetry: std::sync::OnceLock::new(),
            is_xbox,
            recording: Mutex::new(rec),
            com_this: AtomicUsize::new(0),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_cmdlist(this);
    if !initial_pso.is_null() {
        // SAFETY: Caller passed a valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(ptr.as_void_ptr(), initial_pso) };
    }
    Ok(ptr)
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return 0;
    };
    obj.state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .list_type
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_close(this: *mut c_void) -> HRESULT {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error("Close", "null_this");
        return E_INVALIDARG;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error("Close", "already_closed");
        return E_INVALIDARG;
    }
    rec.end_pass_if_active(&*obj.state.host);
    if let Some(seg) = rec.segments.last_mut() {
        if !seg.ended {
            let seg_id = seg.id;
            let seg_kind = seg.kind;
            if seg_kind != gantry_host_api::command::CommandListKind::Copy {
                let restore_res =
                    rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, seg_id);
                rec.record_err_for("ShadowRestoreIndirectChunks", restore_res);
            }
            let r = obj.state.host.end_command_list(seg_id);
            if let Some(seg) = rec.segments.last_mut() {
                seg.ended = true;
            }
            rec.record_err_for("EndCommandList", r);
        }
    }
    let mut inline_flush_err = None;
    for block in &rec.inline_upload_blocks {
        if let Err(e) = block.flush_on_close(&*obj.state.host)
            && inline_flush_err.is_none()
        {
            inline_flush_err = Some(e);
        }
    }
    if let Some(e) = inline_flush_err {
        rec.record_err_for("FlushInlineUpload", Err(e));
    }
    rec.closed = true;
    xbox_slots::probe_slot_args_on_close(this, &rec);
    if let Some(err) = rec.last_error.as_ref() {
        // Nothing is submitted during a quiet exit, so a list the closed session could not
        // close does no harm.
        if crate::exports::refused_by_quiet_exit(&*obj.state.host, err) {
            return S_OK;
        }
        crate::trace::record_cmdlist_close_error();
        crate::trace::trace_cmdlist_lifecycle_error_with_first_op(
            "Close",
            crate::trace::classify_host_pipeline_error(err),
            rec.last_error_op,
        );
        E_FAIL
    } else {
        S_OK
    }
}
}

/// Shared reset implementation for standard `ID3D12GraphicsCommandList::Reset` (slot 10) and
/// Xbox `ResetX` (slot 139).
unsafe fn cmd_reset_inner(
    this: *mut c_void,
    _allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_cmdlist_reset_error();
        crate::trace::trace_cmdlist_lifecycle_error("Reset", "null_this");
        return E_INVALIDARG;
    };
    let (needs_retire_wait, was_submitted_without_tickets, tickets_to_wait) = {
        let rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let has_scratch = !rec.scratch_buffers.is_empty();
        let has_inline = !rec.inline_upload_blocks.is_empty();
        let has_rt_ts = !rec.recorded_rt_timestamps.is_empty();
        let tickets = if has_inline {
            // Inline upload blocks own host-imported or CPU-backed buffers that cannot be pushed
            // onto `ScratchBufferReaper`'s `Vec<BufferId>`, so confirm completion on all recorded
            // queue timeline tickets before tearing them down.
            rec.scratch_retire_tickets.clone()
        } else if has_scratch && rec.scratch_retire_tickets.len() > 1 {
            rec.scratch_retire_tickets[..rec.scratch_retire_tickets.len() - 1].to_vec()
        } else {
            Vec::new()
        };
        (
            has_scratch || has_inline || has_rt_ts,
            rec.submitted_since_reset && rec.scratch_retire_tickets.is_empty(),
            tickets,
        )
    };
    let mut waited_tickets: Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)> = Vec::new();
    let mut waited_idle = false;
    // Set when the closed session of a quiet exit refused a wait. The GPU may still be using
    // what the list owns, so nothing it owns may be destroyed or reused.
    let mut wait_refused = false;
    if needs_retire_wait {
        if !tickets_to_wait.is_empty() {
            // Wait on recorded queue timeline fences before destroying inline upload blocks (or
            // before retiring scratch buffers across multiple queues). On failure, leave the list
            // intact (fail closed).
            for (reaper, ticket) in tickets_to_wait {
                if let Err(error) = reaper.wait_and_reap_ticket(ticket) {
                    if crate::exports::refused_by_quiet_exit(&*obj.state.host, &error) {
                        wait_refused = true;
                        break;
                    }
                    crate::trace::record_cmdlist_reset_error();
                    crate::trace::trace_cmdlist_lifecycle_error(
                        "Reset",
                        "scratch_fence_wait_failed",
                    );
                    return E_FAIL;
                }
                waited_tickets.push((reaper, ticket));
            }
        } else if was_submitted_without_tickets {
            // Fallback for command lists submitted directly via raw `HostGpu::submit` outside
            // `CommandQueue`: wait for GPU quiescence before resetting/destroying buffers.
            match obj.state.host.wait_idle() {
                Ok(()) => waited_idle = true,
                Err(error) if crate::exports::refused_by_quiet_exit(&*obj.state.host, &error) => {
                    wait_refused = true;
                }
                Err(_) => {
                    crate::trace::record_cmdlist_reset_error();
                    crate::trace::trace_cmdlist_lifecycle_error("Reset", "wait_idle_failed");
                    return E_FAIL;
                }
            }
        }
    }
    let (
        drained,
        drained_inline,
        retire_tickets,
        submitted_without_tickets,
        unsubmitted_rt_ts,
        begin_err,
    ) = {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let has_unwaited_inline = !rec.inline_upload_blocks.is_empty()
            && ((rec.submitted_since_reset
                && rec.scratch_retire_tickets.is_empty()
                && !waited_idle)
                || rec.scratch_retire_tickets.iter().any(|(r, t)| {
                    !waited_tickets
                        .iter()
                        .any(|(wr, wt)| Arc::ptr_eq(r, wr) && *wt >= *t)
                }));
        let has_unwaited_rt_ts = !rec.recorded_rt_timestamps.is_empty()
            && rec.submitted_since_reset
            && rec.scratch_retire_tickets.is_empty()
            && !waited_idle;
        if !wait_refused && (has_unwaited_inline || has_unwaited_rt_ts) {
            crate::trace::record_cmdlist_reset_error();
            crate::trace::trace_cmdlist_lifecycle_error("Reset", "concurrent_submit_during_reset");
            return E_FAIL;
        }
        for seg in rec.segments.drain(1..) {
            obj.state.host.destroy_command_list(seg.id);
        }
        let wanted = default_kind_for_type(rec.list_type);
        let seg_id = if let Some(seg) = rec.segments.first_mut() {
            let _ = obj.state.host.reset_command_list(seg.id);
            seg.ended = false;
            seg.dispatch_count = 0;
            seg.replay_ops.clear();
            seg.id
        } else {
            let Ok(id) = obj.state.host.create_command_list(wanted) else {
                crate::trace::record_cmdlist_reset_error();
                crate::trace::trace_cmdlist_lifecycle_error("Reset", "create_segment_failed");
                return E_FAIL;
            };
            rec.segments.push(Segment {
                id,
                kind: wanted,
                ended: false,
                dispatch_count: 0,
                replay_ops: Vec::new(),
            });
            id
        };
        let drained: Vec<BufferId> = rec.scratch_buffers.drain(..).collect();
        let drained_inline: Vec<InlineUploadBlock> = std::mem::take(&mut rec.inline_upload_blocks);
        let retire_tickets = std::mem::take(&mut rec.scratch_retire_tickets);
        let submitted_without_tickets = rec.submitted_since_reset && retire_tickets.is_empty();
        let unsubmitted_rt_ts = std::mem::take(&mut rec.recorded_rt_timestamps);
        rec.pending_b4g4r4a4_readbacks.clear();
        rec.pending_xbox_texture_transitions.clear();
        rec.pending_texture_state_transitions.clear();
        rec.pending_bop_writes.clear();
        rec.pending_uma_copies.clear();
        rec.pending_query_resolves.clear();
        rec.bound_table_ranges.clear();
        rec.pending_va_table_uploads.clear();
        rec.loop3_scans.clear();
        rec.oldest_va_table_shadow_generation = None;
        rec.binds_va_pipeline = false;
        rec.last_va_table_binding = None;
        rec.last_shadow_safe_va_table_binding = None;
        rec.bound_va_table_state = None;
        rec.segment_bound_descriptor_params.clear();
        rec.release_recording_epoch();
        // A refusal by the closed session still counts as a reset: the list gets the same clean
        // state, and the session refuses whatever is recorded into it.
        let begin_err = obj
            .state
            .host
            .begin_command_list(seg_id)
            .is_err_and(|error| !crate::exports::refused_by_quiet_exit(&*obj.state.host, &error));
        if !begin_err {
            rec.has_split_compute_segments = false;
            rec.closed = false;
            rec.submitted_since_reset = false;
            rec.in_pass = false;
            rec.bound_rtvs.clear();
            rec.bound_rtv0_dims = None;
            rec.bound_rtv0_tex_id = None;
            rec.last_drawn_rtv0 = None;
            rec.bound_dsv = None;
            rec.compute_root.clear_all();
            rec.graphics_root.clear_all();
            rec.compute_pso = None;
            rec.compute_workgroup_size = [1, 1, 1];
            rec.compute_pso_uses_unrooted_bda = false;
            rec.compute_pso_uses_va_translated_bda = false;
            rec.compute_pso_uses_bvh_software_traversal = false;
            rec.compute_pso_shader_digest = None;
            rec.compute_pso_va_table_root_param = None;
            rec.compute_pso_bvh_telemetry_root_param = None;
            rec.bound_va_table_state = None;
            rec.compute_pso_uses_unguarded_psb_bitcast = false;
            rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
            rec.compute_pso_uses_unbounded_psb_bitcast = false;
            rec.compute_pso_mutating_root_param_mask = 0;
            rec.compute_pso_mutating_unknown_root = true;
            rec.compute_pso_mutating_va_translated = false;
            rec.compute_pso_mutating_root_const_va_pairs = Arc::from([]);
            rec.compute_pso_mutating_root_const_shifted_vas = Arc::from([]);
            rec.compute_pso_mutating_indirect_va_descs = Arc::from([]);
            rec.graphics_pso = None;
            rec.graphics_pso_uses_unrooted_bda = false;
            rec.graphics_pso_uses_va_translated_bda = false;
            rec.graphics_pso_va_table_root_param = None;
            rec.graphics_pso_uses_unguarded_psb_bitcast = false;
            rec.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
            rec.graphics_pso_uses_unbounded_psb_bitcast = false;
            rec.graphics_pso_mutating_root_param_mask = 0;
            rec.graphics_pso_mutating_unknown_root = true;
            rec.graphics_pso_mutating_va_translated = false;
            rec.diag_psb_uma_admitted_in_list = false;
            rec.recorded_mutating_shadow_subranges.clear();
            rec.recorded_traversal_roots.clear();
            rec.telemetry_shaders.clear();
            rec.last_shadow_generation = 0;
            rec.last_graphics_shadow_generation = 0;
            rec.last_ia_shadow_generation = 0;
            rec.ia_shadow_redirected = false;
            rec.shadow_chunks_in_indirect_state.clear();
            rec.unavailable_compute_pso = None;
            rec.unavailable_graphics_pso = None;
            rec.bound_graphics_variant = None;
            rec.topology = None;
            rec.raw_topology = 0;
            rec.descriptor_heaps.clear();
            rec.bound_cbv_srv_uav_heap = None;
            rec.retained_cbv_srv_uav_heaps.clear();
            rec.retained_compute_pipelines.clear();
            rec.retained_graphics_pipelines.clear();
            rec.retained_mesh_pipelines.clear();
            rec.retained_descriptor_heaps.clear();
            rec.retained_root_signatures.clear();
            rec.viewports.clear();
            rec.scissors.clear();
            rec.stencil_ref = None;
            rec.blend_factor = None;
            rec.depth_bounds = None;
            rec.vertex_buffers.clear();
            rec.guest_vertex_buffers.clear();
            rec.index_buffer = None;
            rec.guest_index_buffer = None;
            rec.last_error = None;
            rec.last_error_op = None;
            rec.ext_slot_131 = None;
            rec.ext_slot_132 = None;
            rec.ext_slot_131_accepted = 0;
            rec.ext_slot_132_accepted = 0;
            rec.local_skip_events.clear();
            rec.skips = Default::default();
            rec.local_indirect_captures.clear();
            obj.state.zero_inline_header_scratch();
        }
        (
            drained,
            drained_inline,
            retire_tickets,
            submitted_without_tickets,
            unsubmitted_rt_ts,
            begin_err,
        )
    };
    if !wait_refused
        && !unsubmitted_rt_ts.is_empty()
        && let Some(collector) = obj.state.rt_timestamps.as_ref()
    {
        // `has_unwaited_rt_ts` above already verified `!submitted_without_tickets || waited_idle`,
        // so every drained slot is guaranteed safe to release back into the ring.
        collector.release_unsubmitted_slots(&unsubmitted_rt_ts);
    }
    for block in drained_inline {
        obj.state.buffer_addrs.remove_by_id(block.buf_id);
        if wait_refused {
            block.leak_on_quiesce_failure();
        } else {
            block.destroy_after_quiesce(&*obj.state.host);
        }
    }
    if !wait_refused && !drained.is_empty() {
        let mut retire_tickets = retire_tickets;
        if let Some((last_reaper, last_ticket)) = retire_tickets.pop() {
            last_reaper.retire(last_ticket, drained);
        } else if submitted_without_tickets {
            flush_b4g4r4a4_readbacks_for_staging(&obj.state.host, &drained);
            for buf_id in drained {
                obj.state.host.destroy_buffer(buf_id);
            }
        } else {
            for buf_id in drained {
                obj.state.host.destroy_buffer(buf_id);
            }
        }
    }
    if begin_err {
        crate::trace::record_cmdlist_reset_error();
        crate::trace::trace_cmdlist_lifecycle_error("Reset", "begin_failed");
        return E_FAIL;
    }
    if !initial_pso.is_null() {
        // SAFETY: Valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(this, initial_pso) };
    }
    S_OK
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_reset(
    this: *mut c_void,
    allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Reset);
    // SAFETY: Caller passes a valid command list pointer and optional PSO pointer.
    unsafe { cmd_reset_inner(this, allocator, initial_pso) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmd_clear_state(this: *mut c_void, pso: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.end_pass_if_active(&*obj.state.host);
        rec.bound_rtvs.clear();
        rec.bound_rtv0_dims = None;
        rec.bound_rtv0_tex_id = None;
        rec.last_drawn_rtv0 = None;
        rec.bound_dsv = None;
        rec.compute_root.clear_all();
        rec.graphics_root.clear_all();
        rec.compute_pso = None;
        rec.compute_workgroup_size = [1, 1, 1];
        rec.compute_pso_uses_unrooted_bda = false;
        rec.compute_pso_uses_va_translated_bda = false;
        rec.compute_pso_uses_bvh_software_traversal = false;
        rec.compute_pso_shader_digest = None;
        rec.compute_pso_va_table_root_param = None;
        rec.compute_pso_bvh_telemetry_root_param = None;
        rec.bound_va_table_state = None;
        rec.last_shadow_safe_va_table_binding = None;
        // Preserve `segment_bound_descriptor_params`: `ClearState` keeps recording onto the same
        // active host `CommandListId`, whose push-constant shadow retains prior non-zero root
        // descriptors until a fresh segment is opened (or `Reset`/`Drop`).
        rec.compute_pso_uses_unguarded_psb_bitcast = false;
        rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.compute_pso_uses_unbounded_psb_bitcast = false;
        rec.compute_pso_mutating_root_param_mask = 0;
        rec.compute_pso_mutating_unknown_root = true;
        rec.compute_pso_mutating_va_translated = false;
        rec.compute_pso_mutating_root_const_va_pairs = Arc::from([]);
        rec.compute_pso_mutating_root_const_shifted_vas = Arc::from([]);
        rec.compute_pso_mutating_indirect_va_descs = Arc::from([]);
        rec.graphics_pso = None;
        rec.graphics_pso_uses_unrooted_bda = false;
        rec.graphics_pso_uses_va_translated_bda = false;
        rec.graphics_pso_va_table_root_param = None;
        rec.graphics_pso_uses_unguarded_psb_bitcast = false;
        rec.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
        rec.graphics_pso_uses_unbounded_psb_bitcast = false;
        rec.graphics_pso_mutating_root_param_mask = 0;
        rec.graphics_pso_mutating_unknown_root = true;
        rec.graphics_pso_mutating_va_translated = false;
        rec.diag_psb_uma_admitted_in_list = false;
        rec.recorded_mutating_shadow_subranges.clear();
        rec.recorded_traversal_roots.clear();
        rec.last_shadow_generation = 0;
        rec.last_graphics_shadow_generation = 0;
        rec.last_ia_shadow_generation = 0;
        rec.ia_shadow_redirected = false;
        rec.unavailable_compute_pso = None;
        rec.unavailable_graphics_pso = None;
        rec.bound_graphics_variant = None;
        rec.topology = None;
        rec.raw_topology = 0;
        rec.descriptor_heaps.clear();
        rec.bound_cbv_srv_uav_heap = None;
        rec.stencil_ref = None;
        rec.blend_factor = None;
        rec.depth_bounds = None;
        rec.vertex_buffers.clear();
        rec.guest_vertex_buffers.clear();
        rec.index_buffer = None;
        rec.guest_index_buffer = None;
        rec.ext_slot_131 = None;
        rec.ext_slot_132 = None;
        rec.ext_slot_131_accepted = 0;
        rec.ext_slot_132_accepted = 0;
        rec.pending_texture_state_transitions.clear();
        rec.pending_bop_writes.clear();
        rec.pending_uma_copies.clear();
        rec.pending_query_resolves.clear();
        rec.bound_table_ranges.clear();
        // Preserve `scratch_buffers` and `inline_upload_blocks`: `ClearState` only resets
        // recording pipeline/binding state on an open list and never invalidates already-recorded
        // commands that reference those buffers.
        obj.state.zero_inline_header_scratch();
    }
    if !pso.is_null() {
        // SAFETY: Valid PSO pointer.
        unsafe { cmd_set_pipeline_state(this, pso) };
    }
}
}
