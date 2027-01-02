//! `ID3D12GraphicsCommandList` COM object with lazy Vulkan 1.3 dynamic render pass scoping.

mod barriers;
mod copy;
mod cover_list;
mod draws;
mod epoch_pin;
mod indirect;
mod lifecycle;
pub(crate) mod null_view;
mod placed_extents;
mod queries;
mod readback;
mod recording;
#[cfg(test)]
pub(crate) use recording::ensure_table_ranges_written;
mod replay;
mod replay_log;
#[cfg(test)]
mod root_lookup_bench;
#[cfg(test)]
mod root_lookup_tests;
mod roots;
mod rt_replay;
pub mod shadow_arena;
mod uma;
pub(crate) use uma::{EvictSlabScope, committed_slice, past_window};
pub mod va_table;
mod vtable;
mod xbox_slots;

#[cfg(test)]
pub(crate) mod tests;

use crate::com::{
    ComImpl, ComObject, GUID, IID_ID3D12COMMAND_LIST, IID_ID3D12DEVICE_CHILD,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12OBJECT,
};
#[cfg(test)]
use crate::com::{ComPtr, E_FAIL, E_INVALIDARG, S_OK};
use crate::device_child::{DeviceChild, DeviceLink};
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
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_INDEX_BUFFER_VIEW, D3D12_RECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_UNKNOWN,
};
#[cfg(test)]
use gantry_host_api::command::CommandListKind;
#[cfg(test)]
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, DescriptorTable, DispatchArgs, DrawArgs,
    DrawIndexedArgs, Extent3, IndexBufferView, Offset3, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, TextureCopy, VertexBufferView, Viewport,
};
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
use std::collections::HashSet;
#[cfg(test)]
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::mem::align_of;
#[cfg(test)]
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

#[cfg(test)]
use lifecycle::new_command_list_with_vtbl;
use lifecycle::{
    cmd_clear_state, cmd_close, cmd_get_type, cmd_reset, cmd_reset_inner, default_kind_for_type,
};
use readback::flush_b4g4r4a4_readbacks_for_staging;
use recording::{Recording, Segment, trace_cmdlist_resubmit};
use replay::replay_ops_timed;
#[cfg(test)]
use replay::replay_ops_with_boundary_and_va;

#[cfg(test)]
pub(crate) use barriers::{
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73,
    xbox_cmdlist_ext_slot_74,
};
pub(crate) use lifecycle::{
    new_closed_command_list_with_reaper_and_timeline,
    new_closed_xbox_command_list_with_uma_allocator_reaper_and_timeline,
    new_command_list_with_reaper_and_timeline,
    new_xbox_command_list_with_uma_allocator_reaper_and_timeline,
};
pub use lifecycle::{
    new_command_list, new_command_list_with_reaper, new_xbox_command_list,
    new_xbox_command_list_with_uma, new_xbox_command_list_with_uma_allocator_and_reaper,
    new_xbox_command_list_with_uma_and_allocator,
};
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
pub(crate) use recording::{Bindings, PendingCompute, PendingTable, SkipTextures};
pub(crate) use recording::{
    InlineUploadBlock, PendingBottomOfPipeWrite, PendingGuestUmaCopy, PendingValueWait,
    retire_inline_upload_blocks,
};
pub(crate) use replay::ReplayEpochPinGuard;
#[cfg(test)]
pub(crate) use replay::replay_ops_with_boundary;
#[cfg(test)]
pub(crate) use replay_log::{ReplayLog, ReplayOp};
pub(crate) use replay_log::{ReplayOpRef, ReplaySlice, ReplaySnapshot};
pub use roots::{SameRootSignatureSets, snapshot_same_root_signature_sets};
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
pub(crate) use shadow_arena::{try_walk_shadow_arenas, walk_shadow_arenas};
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
    VaTableBuildCounts, VaTableBuildStats, VaTableEntry, VaTableHeader, VaTableSnapshot,
    VaTableUpload, build_va_table_snapshot, sentinel_load_bda, sentinel_store_bda,
    va_table_upload_visibility_barrier,
};
pub use vtable::{
    ID3D12GraphicsCommandListVtbl, ID3D12XboxGraphicsCommandListVtbl, XBOX_CMDLIST_EXT_BASE_SLOT,
    XBOX_CMDLIST_EXT_SLOT_COUNT, XBOX_CMDLIST_PRE_HEAPS_BASE_SLOT,
    XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT, XBOX_CMDLIST_TAIL_BASE_SLOT, XBOX_CMDLIST_TAIL_SLOT_COUNT,
    XboxCmdlistTailVtbl, XboxGraphicsCommandListExtensionFn, XboxGraphicsCommandListVoidHintFn,
};
pub(crate) use xbox_slots::capture_caller_address;
pub use xbox_slots::{DirectMeshDrawStats, snapshot_direct_mesh_draw_stats};
pub use xbox_slots::{
    XboxExtSlotStat, format_xbox_cmdlist_ext_slot_summary, format_xbox_cmdlist_ext_slot_trace,
    format_xbox_cmdlist_pre_heaps_slot_trace, snapshot_xbox_cmdlist_ext_slot_stats,
};

/// Number of cache-line-padded shards backing [`ACTIVE_CMDLISTS`] (power of two).
const ACTIVE_CMDLIST_SHARDS: usize = 64;
/// Number of recently confirmed-live command-list pointers kept per recording thread.
const ACTIVE_CMDLIST_TLS_SLOTS: usize = 8;

#[repr(align(64))]
struct ActiveCmdlistShard(RwLock<HashSet<usize>>);

#[repr(align(64))]
struct CachePaddedAtomicU64(AtomicU64);

/// Monotonic epoch incremented with `AcqRel` ordering strictly **after** removing a pointer from
/// its shard under the shard write lock. Starts at `1` so fresh TLS caches (`epoch = 0`) miss on
/// first lookup.
static ACTIVE_CMDLIST_UNREGISTER_EPOCH: CachePaddedAtomicU64 =
    CachePaddedAtomicU64(AtomicU64::new(1));

#[derive(Clone, Copy)]
struct ActiveCmdlistTlsCache {
    epoch: u64,
    len: u8,
    next_evict: u8,
    slots: [usize; ACTIVE_CMDLIST_TLS_SLOTS],
}

impl ActiveCmdlistTlsCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            len: 0,
            next_evict: 0,
            slots: [0; ACTIVE_CMDLIST_TLS_SLOTS],
        }
    }

    #[inline]
    fn contains(&self, key: usize) -> bool {
        let len = self.len as usize;
        for &slot in &self.slots[..len] {
            if slot == key {
                return true;
            }
        }
        false
    }

    #[inline]
    fn record(&mut self, epoch: u64, key: usize) {
        // Coherence on `ACTIVE_CMDLIST_UNREGISTER_EPOCH` ensures `self.epoch <= epoch`.
        if self.epoch != epoch {
            self.epoch = epoch;
            self.len = 0;
            self.next_evict = 0;
        }
        if self.contains(key) {
            return;
        }
        let len = self.len as usize;
        if len < ACTIVE_CMDLIST_TLS_SLOTS {
            self.slots[len] = key;
            self.len += 1;
        } else {
            let idx = self.next_evict as usize % ACTIVE_CMDLIST_TLS_SLOTS;
            self.slots[idx] = key;
            self.next_evict = ((idx + 1) % ACTIVE_CMDLIST_TLS_SLOTS) as u8;
        }
    }
}

std::thread_local! {
    static ACTIVE_CMDLIST_TLS: std::cell::Cell<ActiveCmdlistTlsCache> =
        const { std::cell::Cell::new(ActiveCmdlistTlsCache::new()) };
}

/// Process-wide pointer-value-only registry of live `ID3D12GraphicsCommandList` COM objects.
///
/// The registry stores only `usize` pointer values across cache-line-padded shards paired with a
/// thread-local cache validated by [`ACTIVE_CMDLIST_UNREGISTER_EPOCH`]. It is a leaf lock: no
/// pointer is dereferenced, no guest input is allocated from, and no host call or trace formatting
/// happens while any shard lock is held. Poisoned locks are recovered with `into_inner`.
static ACTIVE_CMDLISTS: OnceLock<Box<[ActiveCmdlistShard; ACTIVE_CMDLIST_SHARDS]>> =
    OnceLock::new();

fn active_cmdlists() -> &'static [ActiveCmdlistShard; ACTIVE_CMDLIST_SHARDS] {
    ACTIVE_CMDLISTS.get_or_init(|| {
        Box::new(std::array::from_fn(|_| {
            ActiveCmdlistShard(RwLock::new(HashSet::new()))
        }))
    })
}

#[inline]
fn active_cmdlist_shard_index(key: usize) -> usize {
    // Mix pointer alignment and high bits (SplitMix64 finalizer).
    let mut x = key as u64;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as usize) & (ACTIVE_CMDLIST_SHARDS - 1)
}

fn register_cmdlist(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_cmdlists()[active_cmdlist_shard_index(key)]
        .0
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key);
}

fn unregister_cmdlist(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    let removed = active_cmdlists()[active_cmdlist_shard_index(key)]
        .0
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&key);
    if removed {
        // Ordered strictly after releasing the shard write lock. Any reader whose `Acquire` load
        // of `ACTIVE_CMDLIST_UNREGISTER_EPOCH` observes this (or a later) epoch happens-after the
        // shard removal and cannot observe `key` as active or re-cache it under the new epoch.
        ACTIVE_CMDLIST_UNREGISTER_EPOCH
            .0
            .fetch_add(1, Ordering::AcqRel);
    }
}

fn is_active_cmdlist(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    let epoch = ACTIVE_CMDLIST_UNREGISTER_EPOCH.0.load(Ordering::Acquire);
    let tls_hit = ACTIVE_CMDLIST_TLS
        .try_with(|cell| {
            let cache = cell.get();
            cache.epoch == epoch && cache.contains(key)
        })
        .unwrap_or(false);
    if tls_hit {
        return true;
    }
    // Sample `epoch_before` before acquiring the shard read lock: if `found` is `true`, the read
    // preceded any concurrent `unregister_cmdlist(key)` shard removal, so `epoch_before` is
    // strictly less than the epoch written by that unregister. Any subsequent call that happens-
    // after `unregister_cmdlist(key)` returns will observe the bumped epoch and drop this entry.
    let epoch_before = ACTIVE_CMDLIST_UNREGISTER_EPOCH.0.load(Ordering::Acquire);
    let found = active_cmdlists()[active_cmdlist_shard_index(key)]
        .0
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key);
    if found {
        let _ = ACTIVE_CMDLIST_TLS.try_with(|cell| {
            let mut cache = cell.get();
            cache.record(epoch_before, key);
            cell.set(cache);
        });
    }
    found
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

/// Read-only diagnostic snapshot of tracked Xbox command-list extension slot 131/132 state.
///
/// Mirrors only decoded, bounded scalar state observed on live console command-list calls. It
/// contains no guest pointers or raw addresses and has no setter; tracked values and counters
/// Owned one-shot replay or directly-transferred recorded command-list segment paired with its
/// value-sync metadata and dispatch count.
pub(crate) struct MaterializedSyncSegment {
    pub(crate) id: CommandListId,
    pub(crate) value_waits: Vec<PendingValueWait>,
    pub(crate) bop_writes: Vec<PendingBottomOfPipeWrite>,
    pub(crate) dispatch_count: u32,
}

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
    /// Lock-free mirror of `Recording::recording_epoch.is_some()` shared with `Recording` so
    /// `EpochForLookup::take` avoids locking `recording` on the steady-state hot path.
    has_recording_epoch: Arc<AtomicBool>,
    /// Exact COM object address of this instance (zero before registration).
    com_this: AtomicUsize,
    /// Memory ledger count.
    _live: crate::mem_ledger::LiveObject,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for CommandListState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

/// Clones of the `Arc` handles retained by a command list at deferred-enqueue time so a
/// subsequent `Reset()` cannot drop pipelines, descriptor heaps, or root signatures while
/// deferred segments still hold raw host handles to them.
#[derive(Default)]
pub(crate) struct RetainedCommandListHandles {
    pub(crate) _cbv_srv_uav_heaps: Vec<Arc<HeapEntry>>,
    pub(crate) _compute_pipelines: Vec<Arc<crate::host_handle::OwnedComputePipeline>>,
    pub(crate) _graphics_pipelines: Vec<Arc<crate::pipeline::GraphicsPipelineTemplate>>,
    pub(crate) _mesh_pipelines: Vec<Arc<crate::pipeline::MeshPipelineTemplate>>,
    pub(crate) _descriptor_heaps: Vec<Arc<crate::host_handle::OwnedDescriptorHeap>>,
    /// Declared after pipeline/heap retention so pipelines drop before root signatures.
    pub(crate) _root_signatures: Vec<Arc<crate::host_handle::OwnedRootSignature>>,
}

/// Buffers and queue tickets detached by `Reset()` while deferred submissions were still queued,
/// handed to the last deferred submission to retire once GPU execution completes.
pub(crate) struct DeferredResetBuffers {
    pub(crate) scratch_buffers: Vec<BufferId>,
    pub(crate) inline_blocks: Vec<InlineUploadBlock>,
    pub(crate) tickets: Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)>,
}

fn upsert_retire_ticket(
    tickets: &mut Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)>,
    reaper: Arc<crate::queue::ScratchBufferReaper>,
    ticket: u64,
) {
    if let Some((_, existing)) = tickets.iter_mut().find(|(r, _)| Arc::ptr_eq(r, &reaper)) {
        *existing = (*existing).max(ticket);
    } else {
        tickets.push((reaper, ticket));
    }
}

/// Per-command-list flags inspected under a single `recording` lock during the pre-validation
/// pass of `queue_execute_command_lists`.
#[derive(Default)]
pub(crate) struct SubmitPreScanEntry {
    pub(crate) uses_directly_indexed_heap: bool,
    pub(crate) has_bound_table_ranges: bool,
    pub(crate) has_value_waits: bool,
    /// Bound shader-visible heap IDs when `uses_directly_indexed_heap` is `true` and
    /// `collect_heap_ids` was requested; `None` means unknown (fall back to scanning all heaps).
    pub(crate) bound_shader_visible_heap_ids:
        Option<std::collections::HashSet<gantry_host_api::DescriptorHeapId>>,
}

/// Combined frame-inspector snapshot captured under a single `recording` mutex lock.
pub(crate) struct FrameInspectSnapshot {
    pub(crate) ops: ReplaySnapshot,
    pub(crate) skips: Vec<crate::frame_inspect::LocalSkipEvent>,
    pub(crate) indirects: Vec<crate::frame_inspect::LocalIndirectCapture>,
    pub(crate) heaps: crate::frame_inspect::HeapLookup,
}

/// Consolidated per-command-list submission metadata snapshot for the deferred `value_sync`
/// path, acquired under a single `recording` mutex lock.
pub(crate) struct DeferredSubmitMeta {
    pub(crate) pending_rbs: Vec<PendingB4g4r4a4Readback>,
    pub(crate) pending_uma_copies: Vec<PendingGuestUmaCopy>,
    pub(crate) pending_query_resolves: Vec<PendingQueryResolve>,
    pub(crate) xbox_texture_transitions: Vec<(
        Arc<crate::resource::XboxTextureGuestBacking>,
        Option<u32>,
        gantry_host_api::resource::ResourceState,
    )>,
    pub(crate) texture_state_transitions: Vec<(
        Weak<ResourceInner>,
        gantry_host_api::resource::ResourceState,
    )>,
    pub(crate) has_scratch: bool,
    pub(crate) split_compute: bool,
    pub(crate) submitted_reset_gen: u64,
    pub(crate) retained_handles: RetainedCommandListHandles,
    pub(crate) frame_inspect: Option<FrameInspectSnapshot>,
}

/// Consolidated per-command-list submission metadata snapshot for the direct submit path,
/// acquired under a single `recording` mutex lock.
pub(crate) struct DirectSubmitMeta {
    pub(crate) pending_rbs: Vec<PendingB4g4r4a4Readback>,
    pub(crate) pending_uma_copies: Vec<PendingGuestUmaCopy>,
    pub(crate) pending_query_resolves: Vec<PendingQueryResolve>,
    pub(crate) pending_bop_writes: Vec<PendingBottomOfPipeWrite>,
    pub(crate) has_split_compute_segments: bool,
    pub(crate) has_scratch: bool,
    pub(crate) has_pending_va_table_uploads: bool,
    pub(crate) has_recorded_rt_timestamps: bool,
    pub(crate) has_diag_psb_uma_admitted: bool,
    pub(crate) mutating_shadow_subranges: Vec<MutatingShadowSubrange>,
    pub(crate) traversal_roots: Vec<u64>,
    pub(crate) telemetry_shaders: Vec<crate::rt_control::TelemetryShader>,
}

/// Post-submit side effects returned by [`CommandListState::finish_direct_list_after_submit`]
/// after releasing the `recording` mutex.
pub(crate) struct DirectPostSubmitResult {
    pub(crate) frame_inspect: Option<FrameInspectSnapshot>,
    pub(crate) last_drawn_rtv0: Option<Weak<ResourceInner>>,
}

impl CommandListState {
    fn snapshot_retained_handles_locked(guard: &Recording) -> RetainedCommandListHandles {
        RetainedCommandListHandles {
            _cbv_srv_uav_heaps: guard.retained_cbv_srv_uav_heaps.clone(),
            _compute_pipelines: guard.retained_compute_pipelines.clone(),
            _graphics_pipelines: guard.retained_graphics_pipelines.clone(),
            _mesh_pipelines: guard.retained_mesh_pipelines.clone(),
            _descriptor_heaps: guard.retained_descriptor_heaps.clone(),
            _root_signatures: guard.retained_root_signatures.clone(),
        }
    }

    fn collect_bound_shader_visible_heap_ids_locked(
        guard: &Recording,
    ) -> Option<std::collections::HashSet<gantry_host_api::DescriptorHeapId>> {
        let mut ids = std::collections::HashSet::new();
        for heap in &guard.retained_descriptor_heaps {
            ids.insert(heap.id());
        }
        for heap in &guard.descriptor_heaps {
            ids.insert(heap.id());
        }
        for heap in &guard.retained_cbv_srv_uav_heaps {
            if let Some(id) = heap.host_heap_id() {
                ids.insert(id);
            }
        }
        if let Some(heap) = guard.bound_cbv_srv_uav_heap.as_ref()
            && let Some(id) = heap.host_heap_id()
        {
            ids.insert(id);
        }
        for bound in guard.compute_root.tables.values() {
            if let Some(id) = bound.heap.host_heap_id() {
                ids.insert(id);
            }
        }
        for bound in guard.graphics_root.tables.values() {
            if let Some(id) = bound.heap.host_heap_id() {
                ids.insert(id);
            }
        }
        (!ids.is_empty()).then_some(ids)
    }

    /// Snapshot pre-validation flags for `queue_execute_command_lists` under a single `recording`
    /// mutex lock.
    pub(crate) fn pre_scan_for_submit(&self, collect_heap_ids: bool) -> SubmitPreScanEntry {
        let heap_roots = collect_heap_ids && self.host.features().descriptor_heap_roots;
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let uses_directly_indexed_heap = guard.uses_directly_indexed_heap;
        let bound_shader_visible_heap_ids = if uses_directly_indexed_heap && heap_roots {
            Self::collect_bound_shader_visible_heap_ids_locked(&guard)
        } else {
            None
        };
        SubmitPreScanEntry {
            uses_directly_indexed_heap,
            has_bound_table_ranges: !guard.bound_table_ranges.is_empty(),
            has_value_waits: guard.has_value_sync
                && guard.segments.iter().any(|s| !s.value_waits.is_empty()),
            bound_shader_visible_heap_ids,
        }
    }

    /// Snapshot all per-list metadata needed to enqueue onto `ValueSyncScheduler` and increment
    /// `deferred_in_flight` under a single `recording` mutex lock.
    pub(crate) fn snapshot_deferred_submit_meta(
        &self,
        capture_frame_inspect: bool,
    ) -> DeferredSubmitMeta {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.deferred_in_flight = guard.deferred_in_flight.saturating_add(1);
        let submitted_reset_gen = guard.reset_gen;
        let frame_inspect = if capture_frame_inspect {
            let ops = guard.replay_log.snapshot_flat();
            let skips = guard.local_skip_events.clone();
            let indirects = guard.local_indirect_captures.clone();
            let heaps = self.collect_heaps_for_ops(ops.iter(), &guard);
            Some(FrameInspectSnapshot {
                ops,
                skips,
                indirects,
                heaps,
            })
        } else {
            None
        };
        DeferredSubmitMeta {
            pending_rbs: guard.pending_b4g4r4a4_readbacks.clone(),
            pending_uma_copies: guard.pending_uma_copies.clone(),
            pending_query_resolves: guard.pending_query_resolves.clone(),
            xbox_texture_transitions: guard.pending_xbox_texture_transitions.clone(),
            texture_state_transitions: guard.pending_texture_state_transitions.clone(),
            has_scratch: !guard.scratch_buffers.is_empty()
                || !guard.inline_upload_blocks.is_empty(),
            split_compute: guard.has_split_compute_segments,
            submitted_reset_gen,
            retained_handles: Self::snapshot_retained_handles_locked(&guard),
            frame_inspect,
        }
    }

    /// Snapshot all per-list pre-submit metadata needed by the direct submission path under a
    /// single `recording` mutex lock.
    pub(crate) fn snapshot_direct_submit_meta(&self) -> DirectSubmitMeta {
        let diag_validate = self.rt_control.diag_validate_enabled();
        let bvh_telemetry = self.rt_control.bvh_telemetry_enabled();
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let has_diag_psb_uma_admitted = guard.diag_psb_uma_admitted_in_list;
        let mutating_shadow_subranges = if diag_validate && has_diag_psb_uma_admitted {
            guard.recorded_mutating_shadow_subranges.clone()
        } else {
            Vec::new()
        };
        let traversal_roots = if diag_validate {
            guard.recorded_traversal_roots.clone()
        } else {
            Vec::new()
        };
        let telemetry_shaders = if bvh_telemetry {
            guard.telemetry_shaders.clone()
        } else {
            Vec::new()
        };
        DirectSubmitMeta {
            pending_rbs: guard.pending_b4g4r4a4_readbacks.clone(),
            pending_uma_copies: guard.pending_uma_copies.clone(),
            pending_query_resolves: guard.pending_query_resolves.clone(),
            pending_bop_writes: guard.pending_bop_writes.clone(),
            has_split_compute_segments: guard.has_split_compute_segments,
            has_scratch: !guard.scratch_buffers.is_empty()
                || !guard.inline_upload_blocks.is_empty(),
            has_pending_va_table_uploads: !guard.pending_va_table_uploads.is_empty(),
            has_recorded_rt_timestamps: !guard.recorded_rt_timestamps.is_empty(),
            has_diag_psb_uma_admitted,
            mutating_shadow_subranges,
            traversal_roots,
            telemetry_shaders,
        }
    }

    /// Perform all post-submit state transitions, scratch ticket tracking, VA-table upload
    /// publication, RT timestamp commit/release, and optional diagnostic snapshots for the direct
    /// timeline submission path under a single `recording` mutex lock.
    ///
    /// When `was_replayed` is `true` and `discard_now` is `false` (mixed direct + replayed batch),
    /// recorded `pending_va_table_uploads` are left in place so callers can run
    /// [`Self::discard_recorded_uploads_after_replay`] after every non-replayed list has
    /// committed.
    pub(crate) fn finish_direct_list_after_submit(
        &self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
        was_replayed: bool,
        discard_now: bool,
        capture_frame_inspect: bool,
        capture_last_rtv0: bool,
    ) -> DirectPostSubmitResult {
        let (
            va_uploads_to_commit,
            va_uploads_to_drop,
            rt_timestamps,
            frame_inspect,
            last_drawn_rtv0,
        ) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            guard.transition_recording_epoch_to_submitted(reaper, ticket);
            let rt_timestamps = std::mem::take(&mut guard.recorded_rt_timestamps);
            let (va_uploads_to_commit, va_uploads_to_drop) = if !was_replayed {
                (
                    std::mem::take(&mut guard.pending_va_table_uploads),
                    Vec::new(),
                )
            } else if discard_now {
                (
                    Vec::new(),
                    std::mem::take(&mut guard.pending_va_table_uploads),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            for (backing, sub_opt, after) in &guard.pending_xbox_texture_transitions {
                backing.update_tracked_state_range(*sub_opt, *after);
            }
            for (inner_weak, after) in &guard.pending_texture_state_transitions {
                if let Some(inner) = inner_weak.upgrade() {
                    inner.set_tracked_texture_state(*after);
                }
            }
            if !guard.scratch_buffers.is_empty() || !guard.inline_upload_blocks.is_empty() {
                upsert_retire_ticket(
                    &mut guard.scratch_retire_tickets,
                    Arc::clone(reaper),
                    ticket,
                );
            }
            let frame_inspect = if capture_frame_inspect {
                let ops = guard.replay_log.snapshot_flat();
                let skips = guard.local_skip_events.clone();
                let indirects = guard.local_indirect_captures.clone();
                let heaps = self.collect_heaps_for_ops(ops.iter(), &guard);
                Some(FrameInspectSnapshot {
                    ops,
                    skips,
                    indirects,
                    heaps,
                })
            } else {
                None
            };
            let last_drawn_rtv0 = if capture_last_rtv0 {
                guard.last_drawn_rtv0.clone()
            } else {
                None
            };
            (
                va_uploads_to_commit,
                va_uploads_to_drop,
                rt_timestamps,
                frame_inspect,
                last_drawn_rtv0,
            )
        };
        drop(va_uploads_to_drop);
        if !rt_timestamps.is_empty()
            && let Some(collector) = self.rt_timestamps.as_ref()
        {
            if was_replayed {
                collector.release_unsubmitted_slots(&rt_timestamps);
            } else {
                collector.commit_submitted_slots(rt_timestamps, reaper, ticket);
            }
        }
        for upload in va_uploads_to_commit {
            upload.commit_after_submit();
        }
        DirectPostSubmitResult {
            frame_inspect,
            last_drawn_rtv0,
        }
    }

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
        Some(guard.segments.iter().filter_map(|s| s.id).collect())
    }

    /// Collect closed [`CommandListId`] segments for `ExecuteCommandLists` together with
    /// whether this command list had already been handed to `HostGpu::submit` since creation or
    /// its last `Reset`.
    ///
    /// Does not mutate `submitted_since_reset`; callers must invoke [`Self::mark_submitted`]
    /// only after the entire submission batch has been validated and is being submitted.
    pub fn collect_closed_segments_with_resubmit(&self) -> Option<(Vec<CommandListId>, bool)> {
        let (segments, resubmitted) = self.collect_closed_segments_for_submit()?;
        let ids = segments.into_iter().map(|(id, _)| id).collect();
        Some((ids, resubmitted))
    }

    /// [`Self::collect_closed_segments_with_resubmit`], each segment with the number of
    /// dispatches recorded into it.
    ///
    /// If any recorded segment's host [`CommandListId`] was already transferred to the
    /// `ValueSyncScheduler` on an earlier direct submission, `resubmitted` is forced `true` so
    /// callers cleanly replay from `ReplayLog`.
    pub(crate) fn collect_closed_segments_for_submit(
        &self,
    ) -> Option<(Vec<(CommandListId, u32)>, bool)> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            return None;
        }
        let has_missing_id = guard.segments.iter().any(|s| s.id.is_none());
        let resubmitted = guard.submitted_since_reset || has_missing_id;
        let segments = guard
            .segments
            .iter()
            .filter_map(|s| s.id.map(|id| (id, s.dispatch_count)))
            .collect();
        Some((segments, resubmitted))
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
    #[cfg(test)]
    pub(crate) fn transition_recording_epoch_to_submitted(
        &self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.transition_recording_epoch_to_submitted(reaper, ticket);
    }

    /// Move `rec.recording_epoch` into a standalone [`ReplayEpochPinGuard`] without releasing it.
    ///
    /// Used when enqueueing a deferred submission so a subsequent `Reset()` cannot release the
    /// epoch before the deferred segments execute on the host queue.
    pub(crate) fn take_recording_epoch_guard(&self) -> Option<ReplayEpochPinGuard> {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let epoch = guard.recording_epoch.take()?;
        guard.has_recording_epoch.store(false, Ordering::Release);
        let timeline = guard.device_timeline.clone()?;
        Some(ReplayEpochPinGuard::from_pinned(Some(timeline), epoch))
    }

    pub(crate) fn buffer_addrs(&self) -> Arc<BufferAddressRegistry> {
        Arc::clone(&self.buffer_addrs)
    }

    /// Register an in-flight deferred submission and return the current `reset_gen`.
    #[cfg(test)]
    pub(crate) fn begin_deferred_submission(&self) -> u64 {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.deferred_in_flight = guard.deferred_in_flight.saturating_add(1);
        guard.reset_gen
    }

    /// Whether a deferred `Reset()` left inline upload blocks or extra queue tickets that need a
    /// completion worker to retire cleanly without blocking the submitting thread.
    pub(crate) fn has_deferred_reset_buffers_for_worker(&self) -> bool {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        !guard.deferred_reset_inline.is_empty() || !guard.deferred_reset_tickets.is_empty()
    }

    /// Complete a deferred submission that submitted on `(reaper, ticket)`.
    ///
    /// Records `(reaper, ticket)` against either the active recording (if `Reset()` has not run
    /// since enqueue) or the detached `deferred_reset_tickets`. When `deferred_in_flight` drops to
    /// 0, retires simple single-ticket scratch buffers directly via `reaper.retire` and returns
    /// any remaining `DeferredResetBuffers` (inline upload blocks or multi-queue tickets) for
    /// completion-worker retirement.
    pub(crate) fn finish_deferred_submission_submitted(
        &self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
        has_scratch: bool,
        submitted_reset_gen: u64,
    ) -> Option<DeferredResetBuffers> {
        let (scratch, inline, tickets) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            if has_scratch {
                if guard.reset_gen == submitted_reset_gen {
                    if !guard.scratch_buffers.is_empty() || !guard.inline_upload_blocks.is_empty() {
                        upsert_retire_ticket(
                            &mut guard.scratch_retire_tickets,
                            Arc::clone(reaper),
                            ticket,
                        );
                    }
                } else if !guard.deferred_reset_scratch.is_empty()
                    || !guard.deferred_reset_inline.is_empty()
                {
                    upsert_retire_ticket(
                        &mut guard.deferred_reset_tickets,
                        Arc::clone(reaper),
                        ticket,
                    );
                }
            }
            guard.deferred_in_flight = guard.deferred_in_flight.saturating_sub(1);
            if guard.deferred_in_flight == 0 {
                (
                    std::mem::take(&mut guard.deferred_reset_scratch),
                    std::mem::take(&mut guard.deferred_reset_inline),
                    std::mem::take(&mut guard.deferred_reset_tickets),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            }
        };
        if scratch.is_empty() && inline.is_empty() {
            return None;
        }
        if inline.is_empty()
            && tickets.len() == 1
            && Arc::ptr_eq(&tickets[0].0, reaper)
            && tickets[0].1 <= ticket
        {
            reaper.retire(ticket, scratch);
            return None;
        }
        if inline.is_empty() && tickets.is_empty() {
            for buf_id in scratch {
                self.host.destroy_buffer(buf_id);
            }
            return None;
        }
        Some(DeferredResetBuffers {
            scratch_buffers: scratch,
            inline_blocks: inline,
            tickets,
        })
    }

    /// Complete a deferred submission that was dropped/aborted without submitting any segment.
    ///
    /// When `deferred_in_flight` drops to 0, destroys or retires any buffers detached by an
    /// intervening `Reset()` strictly outside the `recording` lock.
    pub(crate) fn finish_deferred_submission_aborted(&self) {
        let (scratch, inline, mut tickets) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            guard.deferred_in_flight = guard.deferred_in_flight.saturating_sub(1);
            if guard.deferred_in_flight == 0 {
                (
                    std::mem::take(&mut guard.deferred_reset_scratch),
                    std::mem::take(&mut guard.deferred_reset_inline),
                    std::mem::take(&mut guard.deferred_reset_tickets),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            }
        };
        if scratch.is_empty() && inline.is_empty() {
            return;
        }
        if !inline.is_empty() {
            let deferred_reaper = self.deferred_buffer_reaper();
            let has_timeline_reaper = deferred_reaper.as_ref().is_some_and(|r| r.has_timeline());
            if has_timeline_reaper {
                retire_inline_upload_blocks(
                    &*self.host,
                    &self.buffer_addrs,
                    deferred_reaper.as_deref(),
                    inline,
                    false,
                );
                self.retire_scratch_buffers(scratch, tickets, false);
            } else {
                let mut all_ok = true;
                for (r, t) in &tickets {
                    if r.wait_and_reap_ticket(*t).is_err() {
                        all_ok = false;
                        break;
                    }
                }
                retire_inline_upload_blocks(&*self.host, &self.buffer_addrs, None, inline, !all_ok);
                if all_ok && !scratch.is_empty() {
                    if let Some((last_reaper, last_ticket)) = tickets.pop() {
                        last_reaper.retire(last_ticket, scratch);
                    } else {
                        for buf_id in scratch {
                            self.host.destroy_buffer(buf_id);
                        }
                    }
                }
            }
        } else {
            self.retire_scratch_buffers(scratch, tickets, false);
        }
    }

    /// Retire scratch buffers against `tickets` (or via `wait_idle` / immediate destroy when no
    /// tickets are recorded).
    fn retire_scratch_buffers(
        &self,
        scratch: Vec<BufferId>,
        mut tickets: Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)>,
        was_submitted: bool,
    ) {
        if scratch.is_empty() {
            return;
        }
        if let Some((last_reaper, last_ticket)) = tickets.pop() {
            let mut earlier_ok = true;
            for (r, t) in tickets {
                if r.wait_and_reap_ticket(t).is_err() {
                    earlier_ok = false;
                    break;
                }
            }
            if earlier_ok {
                last_reaper.retire(last_ticket, scratch);
            }
        } else if was_submitted {
            // Fallback for command lists submitted directly via raw `HostGpu::submit` outside
            // `CommandQueue`: confirm GPU quiescence before destroying scratch buffers. On
            // failure (e.g. device loss) skip destroying potentially in-flight handles.
            if self.host.wait_idle().is_ok() {
                flush_b4g4r4a4_readbacks_for_staging(&self.host, &scratch);
                for buf_id in scratch {
                    self.host.destroy_buffer(buf_id);
                }
            }
        } else {
            for buf_id in scratch {
                self.host.destroy_buffer(buf_id);
            }
        }
    }

    /// Return whether this command list split one or more `Compute` segments after reaching
    /// [`COMPUTE_SEGMENT_MAX_DISPATCHES`].
    #[cfg(test)]
    pub(crate) fn has_split_compute_segments(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .has_split_compute_segments
    }

    /// Force a dispatch-budget compute segment split for unit tests.
    #[cfg(test)]
    pub(crate) fn split_compute_segment_for_test(&self) -> Option<CommandListId> {
        let mut rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        rec.split_compute_segment(&*self.host)
    }

    /// Return whether any segment in this command list holds a `PendingValueWait`.
    #[cfg(test)]
    pub(crate) fn has_value_waits(&self) -> bool {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        guard.has_value_sync && guard.segments.iter().any(|s| !s.value_waits.is_empty())
    }

    #[cfg(test)]
    pub(crate) fn record_fill_marker_for_test(&self, buf: BufferId, marker: u32) {
        let mut rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let cmd = rec
            .active_segment_id_pinned(&*self.host)
            .expect("active seg");
        let fill = gantry_host_api::command::BufferFill {
            buffer: buf,
            offset: 0,
            size: 16,
            data: marker,
        };
        self.host.fill_buffer(cmd, &fill).expect("fill_buffer");
        rec.push_replay_op(ReplayOpRef::FillBuffer(&fill));
    }

    #[cfg(test)]
    pub(crate) fn segment_ids_for_test(&self) -> Vec<Option<CommandListId>> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .segments
            .iter()
            .map(|s| s.id)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn deferred_in_flight_for_test(&self) -> usize {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .deferred_in_flight
    }

    #[cfg(test)]
    pub(crate) fn push_pending_va_table_upload_for_test(&self, upload: VaTableUpload) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_va_table_uploads
            .push(upload);
    }

    #[cfg(test)]
    pub(crate) fn push_rt_timestamp_slot_for_test(&self, slot_index: u32) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .recorded_rt_timestamps
            .push(crate::rt_control::RecordedRtTimestamp {
                slot_index,
                tag: None,
            });
    }

    #[cfg(test)]
    pub(crate) fn sync_segments_summary_for_test(&self) -> (usize, Vec<(usize, usize)>, bool) {
        let rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let counts = rec
            .segments
            .iter()
            .map(|s| (s.value_waits.len(), s.bop_writes.len()))
            .collect();
        (
            rec.segments.len(),
            counts,
            rec.seal_segment_before_next_work,
        )
    }

    /// Return whether this command list holds temporary scratch buffers or slot-148 inline upload
    /// blocks requiring timeline-fence retirement after queue submission.
    #[cfg(test)]
    pub(crate) fn has_scratch_buffers(&self) -> bool {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        !guard.scratch_buffers.is_empty() || !guard.inline_upload_blocks.is_empty()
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

    /// Record that this command list's current scratch buffers or inline upload blocks were
    /// submitted on `reaper`'s queue at monotonic timeline `ticket`. Repeated submissions on the
    /// same queue advance `ticket` in place to the latest submission.
    #[cfg(test)]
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
    pub(crate) fn pin_recording_epoch_for_test(&self) -> u64 {
        let mut rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        rec.ensure_recording_epoch();
        rec.recording_epoch.expect("device timeline wired")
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

    /// Whether any draw or dispatch on this command list can directly index a shader-visible
    /// descriptor heap (or ran without known root-signature metadata).
    pub(crate) fn uses_directly_indexed_heap(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .uses_directly_indexed_heap
    }

    /// Whether this command list recorded any shader-visible descriptor table ranges.
    pub(crate) fn has_bound_table_ranges(&self) -> bool {
        !self
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .bound_table_ranges
            .is_empty()
    }

    #[cfg(test)]
    pub(crate) fn set_uses_directly_indexed_heap_for_test(&self, val: bool) {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .uses_directly_indexed_heap = val;
    }

    /// Whether the recorded work binds a VA table, through which it can reach any address.
    pub(crate) fn binds_va_table(&self) -> bool {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .oldest_va_table_shadow_generation
            .is_some()
    }

    /// Snapshot every unique shader-visible descriptor heap ID bound by this command list
    /// (`CBV_SRV_UAV` and `SAMPLER`, via `SetDescriptorHeaps` or bound tables). Returns `None`
    /// when the host does not track `SetDescriptorHeaps` or when no bound heaps are known so
    /// submit-time full scans fail safe to all shader-visible heaps.
    pub(crate) fn snapshot_bound_shader_visible_heap_ids(
        &self,
    ) -> Option<std::collections::HashSet<gantry_host_api::DescriptorHeapId>> {
        if !self.host.features().descriptor_heap_roots {
            return None;
        }
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        Self::collect_bound_shader_visible_heap_ids_locked(&guard)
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
    #[cfg(test)]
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

    /// Instrumented shaders dispatched by this list (`NYXIA_RT_BVH_TELEMETRY=1`).
    #[cfg(test)]
    pub(crate) fn telemetry_shaders(&self) -> Vec<crate::rt_control::TelemetryShader> {
        self.recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .telemetry_shaders
            .clone()
    }

    /// Snapshot candidate TLAS root guest VAs harvested from active BVH software traversal
    /// dispatches on this command list since creation or last `Reset` (`ClearState` keeps
    /// already-recorded dispatches) (`#1067`).
    #[cfg(test)]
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

    /// Resolve the owning device's [`crate::resource::DeferredBufferReaper`] so Xbox slot-148
    /// inline upload blocks retire safely across active recording epochs, queues, and descriptor
    /// heaps.
    pub(crate) fn deferred_buffer_reaper(
        &self,
    ) -> Option<Arc<crate::resource::DeferredBufferReaper>> {
        self.uma_importer
            .as_ref()
            .and_then(|u| u.deferred_buffer_reaper())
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
            let default_kind = guard
                .segments
                .first()
                .map(|s| s.kind)
                .unwrap_or_else(|| default_kind_for_type(guard.list_type));
            let snapshot = guard.replay_log.snapshot_for_replay(default_kind);
            let total_ops = snapshot.total_ops();
            let empty = total_ops == 0;
            let boundary_heaps = if inject_boundary_samples
                && crate::frame_inspect::is_capturing()
                && crate::frame_inspect::has_watched_textures()
            {
                Some(self.collect_heaps_for_ops(snapshot.iter(), &guard))
            } else {
                None
            };
            (snapshot, total_ops, empty, boundary_heaps, device_timeline)
        };
        // Pin a `DeviceTimeline` recording epoch BEFORE `replay_ops_timed`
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
        let mut created: Vec<CommandListId> = Vec::with_capacity(snapshot.segment_count());
        let mut va_uploads: Vec<VaTableUpload> = Vec::new();
        for (kind, ops) in snapshot.segments() {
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
                ops,
                &mut injector,
                self.va_table.as_deref(),
                collect_va_uploads.then_some(&mut va_uploads),
                self.shadow_arena.get().map(Arc::as_ref),
                shadow_mode,
                anchors_enabled,
                rt_timer,
                Some(self.buffer_addrs.as_ref()),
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

    /// Transfer ownership of all already-recorded closed host segment [`CommandListId`]s directly
    /// into [`MaterializedSyncSegment`]s without allocating fresh command lists or replaying
    /// `ReplayLog`.
    ///
    /// Preserves each segment's `kind`, `dispatch_count`, `has_recorded_work`, `value_waits`,
    /// `bop_writes`, and `has_value_sync` (as well as `ReplayLog`) so `has_value_waits()` and any
    /// subsequent resubmission without `Reset()` still replay accurately. Also moves out pending
    /// recorded VA-table uploads and RT timestamp slots so they are committed on submit success
    /// (never discarded) or released cleanly on abort/drop.
    ///
    /// Returns `None` without mutating any state if the list is not closed, is empty, or if any
    /// segment handle was already taken.
    pub(crate) fn take_recorded_sync_segments_for_submit(
        &self,
    ) -> Option<(
        Vec<MaterializedSyncSegment>,
        Vec<VaTableUpload>,
        Vec<crate::rt_control::RecordedRtTimestamp>,
    )> {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed
            || guard.segments.is_empty()
            || guard.segments.iter().any(|s| s.id.is_none())
        {
            return None;
        }
        let mut out = Vec::with_capacity(guard.segments.len());
        for seg in &mut guard.segments {
            let id = seg.id.take()?;
            out.push(MaterializedSyncSegment {
                id,
                value_waits: seg.value_waits.clone(),
                bop_writes: seg.bop_writes.clone(),
                dispatch_count: seg.dispatch_count,
            });
        }
        let va_uploads = std::mem::take(&mut guard.pending_va_table_uploads);
        let rt_timestamps = std::mem::take(&mut guard.recorded_rt_timestamps);
        Some((out, va_uploads, rt_timestamps))
    }

    /// Materialize every segment of a closed command list into fresh one-shot replay command lists
    /// paired with each segment's `value_waits` and `bop_writes` so the `ValueSyncScheduler` can
    /// defer and execute phases independently across queues without aliasing the command list's
    /// recorded segments.
    pub(crate) fn materialize_sync_segments_for_submit(
        &self,
    ) -> GpuResult<(
        Vec<MaterializedSyncSegment>,
        Option<u64>,
        Vec<VaTableUpload>,
        ReplayEpochPinGuard,
    )> {
        let (snapshot, seg_sync, total_ops, empty, boundary_heaps, device_timeline) = {
            let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            if !guard.closed {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            let device_timeline = guard.device_timeline.clone().or_else(|| {
                self.shadow_arena
                    .get()
                    .and_then(|sa| sa.device_timeline().cloned())
            });
            let default_kind = guard
                .segments
                .first()
                .map(|s| s.kind)
                .unwrap_or_else(|| default_kind_for_type(guard.list_type));
            let keep_mask: Vec<bool> = guard
                .segments
                .iter()
                .map(|s| !s.value_waits.is_empty() || !s.bop_writes.is_empty())
                .collect();
            let (snapshot, orig_indices) = guard
                .replay_log
                .snapshot_segments_for_sync_replay(default_kind, &keep_mask);
            let seg_sync: Vec<(Vec<PendingValueWait>, Vec<PendingBottomOfPipeWrite>, u32)> =
                orig_indices
                    .into_iter()
                    .map(|idx| match guard.segments.get(idx) {
                        Some(seg) => (
                            seg.value_waits.clone(),
                            seg.bop_writes.clone(),
                            seg.dispatch_count,
                        ),
                        None => (Vec::new(), Vec::new(), 0),
                    })
                    .collect();
            let total_ops = snapshot.total_ops();
            let empty = total_ops == 0;
            let boundary_heaps = if crate::frame_inspect::is_capturing()
                && crate::frame_inspect::has_watched_textures()
            {
                Some(self.collect_heaps_for_ops(snapshot.iter(), &guard))
            } else {
                None
            };
            (
                snapshot,
                seg_sync,
                total_ops,
                empty,
                boundary_heaps,
                device_timeline,
            )
        };
        let mut replay_epoch_guard = ReplayEpochPinGuard::pin(device_timeline);
        if self.rt_control.timestamps_enabled() {
            replay_epoch_guard.rt_collector = self.rt_timestamps.clone();
        }
        let host = &*self.host;
        let mut injector = match boundary_heaps.as_ref() {
            Some(heaps) => crate::frame_inspect::begin_boundary_injection(&self.host, heaps),
            None => None,
        };
        let mut out: Vec<MaterializedSyncSegment> = Vec::with_capacity(snapshot.segment_count());
        let mut va_uploads: Vec<VaTableUpload> = Vec::new();
        for (pos, (kind, ops)) in snapshot.segments().enumerate() {
            let id = match host.create_command_list(kind) {
                Ok(id) => id,
                Err(e) => {
                    for prev in out {
                        host.destroy_command_list(prev.id);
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
                ops,
                &mut injector,
                self.va_table.as_deref(),
                Some(&mut va_uploads),
                self.shadow_arena.get().map(Arc::as_ref),
                shadow_mode,
                anchors_enabled,
                rt_timer,
                Some(self.buffer_addrs.as_ref()),
            );
            if let Err(e) = replay_res {
                host.destroy_command_list(id);
                for prev in out {
                    host.destroy_command_list(prev.id);
                }
                trace_cmdlist_resubmit(
                    total_ops,
                    empty,
                    crate::trace::classify_host_pipeline_error(&e),
                );
                return Err(e);
            }
            let (value_waits, bop_writes, dispatch_count) = seg_sync
                .get(pos)
                .cloned()
                .unwrap_or_else(|| (Vec::new(), Vec::new(), 0));
            out.push(MaterializedSyncSegment {
                id,
                value_waits,
                bop_writes,
                dispatch_count,
            });
        }
        trace_cmdlist_resubmit(total_ops, empty, "ok");
        Ok((
            out,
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
        ops: impl IntoIterator<Item = ReplayOpRef<'a>>,
        guard: &Recording,
    ) -> crate::frame_inspect::HeapLookup {
        let mut wanted: HashSet<gantry_host_api::DescriptorHeapId> = HashSet::new();
        for op in ops {
            if let ReplayOpRef::SetDescriptorTable { ranges, .. } = op {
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
                .chain(guard.bound_table_ranges.iter().map(|(h, _, _)| h))
                .chain(guard.retained_cbv_srv_uav_heaps.iter());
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
        ReplaySnapshot,
        Vec<crate::frame_inspect::LocalSkipEvent>,
        crate::frame_inspect::HeapLookup,
    ) {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        let ops = guard.replay_log.snapshot_flat();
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
        let (
            segs,
            pending,
            inline_blocks,
            was_submitted,
            mut retire_tickets,
            unsubmitted_rt_ts,
            deferred_scratch,
            deferred_inline,
            mut deferred_tickets,
        ) = {
            let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
            let segs: Vec<Segment> = guard.segments.drain(..).collect();
            let pending: Vec<BufferId> = guard.scratch_buffers.drain(..).collect();
            let inline_blocks: Vec<InlineUploadBlock> =
                std::mem::take(&mut guard.inline_upload_blocks);
            let retire_tickets = std::mem::take(&mut guard.scratch_retire_tickets);
            let unsubmitted_rt_ts = std::mem::take(&mut guard.recorded_rt_timestamps);
            let deferred_scratch = std::mem::take(&mut guard.deferred_reset_scratch);
            let deferred_inline = std::mem::take(&mut guard.deferred_reset_inline);
            let deferred_tickets = std::mem::take(&mut guard.deferred_reset_tickets);
            guard.pending_b4g4r4a4_readbacks.clear();
            guard.pending_xbox_texture_transitions.clear();
            guard.pending_texture_state_transitions.clear();
            guard.pending_bop_writes.clear();
            guard.seal_segment_before_next_work = false;
            guard.has_value_sync = false;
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
                deferred_scratch,
                deferred_inline,
                deferred_tickets,
            )
        };
        let deferred_reaper = self.deferred_buffer_reaper();
        let has_timeline_reaper = deferred_reaper.as_ref().is_some_and(|r| r.has_timeline());
        if !deferred_inline.is_empty() {
            if has_timeline_reaper {
                retire_inline_upload_blocks(
                    &*self.host,
                    &self.buffer_addrs,
                    deferred_reaper.as_deref(),
                    deferred_inline,
                    false,
                );
                self.retire_scratch_buffers(deferred_scratch, deferred_tickets, false);
            } else {
                let mut all_ok = true;
                for (r, t) in &deferred_tickets {
                    if r.wait_and_reap_ticket(*t).is_err() {
                        all_ok = false;
                        break;
                    }
                }
                retire_inline_upload_blocks(
                    &*self.host,
                    &self.buffer_addrs,
                    None,
                    deferred_inline,
                    !all_ok,
                );
                if all_ok && !deferred_scratch.is_empty() {
                    if let Some((last_reaper, last_ticket)) = deferred_tickets.pop() {
                        last_reaper.retire(last_ticket, deferred_scratch);
                    } else {
                        for buf_id in deferred_scratch {
                            self.host.destroy_buffer(buf_id);
                        }
                    }
                }
            }
        } else {
            self.retire_scratch_buffers(deferred_scratch, deferred_tickets, false);
        }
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
            if let Some(id) = seg.id {
                self.host.destroy_command_list(id);
            }
        }
        if !inline_blocks.is_empty() {
            let submitted_without_tickets = retire_tickets.is_empty() && was_submitted;
            if has_timeline_reaper && !submitted_without_tickets {
                retire_inline_upload_blocks(
                    &*self.host,
                    &self.buffer_addrs,
                    deferred_reaper.as_deref(),
                    inline_blocks,
                    false,
                );
                self.retire_scratch_buffers(pending, retire_tickets, was_submitted);
            } else {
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
                retire_inline_upload_blocks(
                    &*self.host,
                    &self.buffer_addrs,
                    deferred_reaper.as_deref(),
                    inline_blocks,
                    !quiesced,
                );
                if quiesced && !pending.is_empty() {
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
            }
        } else {
            self.retire_scratch_buffers(pending, retire_tickets, was_submitted);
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

#[cfg(test)]
mod active_cmdlist_tests {
    use super::*;
    use std::sync::Barrier as ThreadBarrier;

    #[test]
    fn active_cmdlist_tls_cache_invalidates_on_unregister_and_evicts_round_robin() {
        assert!(!is_active_cmdlist(std::ptr::null()));
        register_cmdlist(std::ptr::null_mut());
        unregister_cmdlist(std::ptr::null_mut());

        // Distinct non-zero synthetic tokens outside normal heap addresses.
        const BASE: usize = 0xDEAD_0000_0010_0000;
        let ptrs: Vec<*mut c_void> = (0..12).map(|i| (BASE + i * 0x100) as *mut c_void).collect();

        for &p in &ptrs {
            assert!(!is_active_cmdlist(p));
            register_cmdlist(p);
            assert!(is_active_cmdlist(p));
            // Second lookup hits the TLS cache.
            assert!(is_active_cmdlist(p));
        }

        // Unregistering one invalidates cached hits across all pointers; remaining stay active.
        unregister_cmdlist(ptrs[0]);
        assert!(!is_active_cmdlist(ptrs[0]));
        for &p in &ptrs[1..] {
            assert!(is_active_cmdlist(p));
        }

        // Re-registering the same pointer works cleanly after unregister.
        register_cmdlist(ptrs[0]);
        assert!(is_active_cmdlist(ptrs[0]));

        for &p in &ptrs {
            unregister_cmdlist(p);
            assert!(!is_active_cmdlist(p));
        }
    }

    #[test]
    fn active_cmdlist_concurrent_register_check_unregister_has_no_stale_hits() {
        // Test across multiple threads: once an owner thread finishes `unregister_cmdlist(ptr)`
        // and publishes via Release/Acquire, NO reader thread (even with a hot TLS entry) may ever
        // observe `is_active_cmdlist(ptr) == true`.
        const ROUNDS: usize = 200;
        const READERS: usize = 6;
        const BASE: usize = 0xBEEF_0000_0020_0000;
        const ROUND_STRIDE: usize = 0x10000;

        let start = Arc::new(ThreadBarrier::new(READERS + 1));
        let active_round = Arc::new(AtomicUsize::new(0));
        let phase = Arc::new(AtomicUsize::new(0));
        let stale_hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::with_capacity(READERS);
        for tid in 0..READERS {
            let start = Arc::clone(&start);
            let active_round = Arc::clone(&active_round);
            let phase = Arc::clone(&phase);
            let stale_hits = Arc::clone(&stale_hits);
            let stop = Arc::clone(&stop);
            handles.push(std::thread::spawn(move || {
                // Also hammer a thread-local dummy entry to force TLS cache churn.
                let own_ptr = (BASE + (tid + 1) * 0x1000) as *mut c_void;
                register_cmdlist(own_ptr);
                let _ = is_active_cmdlist(own_ptr);
                start.wait();
                while !stop.load(Ordering::Acquire) {
                    let p_before = phase.load(Ordering::Acquire);
                    let r = active_round.load(Ordering::Acquire);
                    let ptr = (BASE + r * ROUND_STRIDE) as *const c_void;
                    let active = is_active_cmdlist(ptr);
                    let p_after = phase.load(Ordering::Acquire);
                    // Only assert when the owner stayed in the same odd (post-unregister) phase
                    // across the entire lookup, avoiding false positives from re-registration.
                    if p_before == p_after && (p_before & 1) == 1 && active {
                        stale_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = is_active_cmdlist(own_ptr);
                }
                unregister_cmdlist(own_ptr);
            }));
        }

        start.wait();
        for round in 1..=ROUNDS {
            let ptr = (BASE + round * ROUND_STRIDE) as *mut c_void;
            register_cmdlist(ptr);
            active_round.store(round, Ordering::Release);
            phase.store(round * 2, Ordering::Release);
            // Let readers populate their TLS caches with `ptr`.
            for _ in 0..32 {
                assert!(is_active_cmdlist(ptr));
                std::thread::yield_now();
            }
            unregister_cmdlist(ptr);
            phase.store(round * 2 + 1, Ordering::Release);
            // Verify immediate invalidation on the unregistering thread too.
            assert!(!is_active_cmdlist(ptr));
            std::thread::yield_now();
        }
        stop.store(true, Ordering::Release);
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(stale_hits.load(Ordering::Relaxed), 0);
    }
}
