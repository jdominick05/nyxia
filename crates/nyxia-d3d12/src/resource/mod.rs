//! `ID3D12Resource` COM object and sound `Map`/`Unmap` shadow-buffer staging.

mod buffer_reaper;
mod cpu_shadow;
mod dual_depth_uav;
pub(crate) mod gfx10_swizzle;
mod imported_backing;
mod reaper;
mod reaper_try;
mod timeline_poll;
mod upload;
mod upload_buckets;
mod upload_pool;
mod upload_watch;
mod va_index;
pub(crate) use upload_pool::UploadPreparePool;
mod vtable;
mod xbox_texture;

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering, compiler_fence};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::Instant;

use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState as GpuResourceState, TextureDesc, TextureUsage,
};
use gantry_host_api::{BufferId, GpuResult, HostGpu, TextureId};

use crate::com::{E_FAIL, E_INVALIDARG, HRESULT, S_OK};
use crate::exports::{DirtyPagePoll, DirtyPageTracker, GuestMemoryPin};
use crate::mem_ledger::{TextureClass, TextureRecord};
pub use crate::trace::{
    ResourceMemoryProfile, ResourceMemoryProfileSnapshot, format_resource_memory_profile_summary,
    reset_resource_memory_profile, resource_memory_profile, resource_memory_profile_snapshot,
};
use crate::types::{
    D3D12_GPU_VIRTUAL_ADDRESS, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS, is_linear_texture_layout,
};

pub use buffer_reaper::{
    DEFAULT_LIVE_BUFFER_RECLAIM_BYTES_WATERMARK, DEFAULT_LIVE_BUFFER_RECLAIM_COUNT_WATERMARK,
    DeferredBufferReaper, DeviceTimeline,
};
pub(crate) use buffer_reaper::{
    DEFAULT_TIMELINE_RECLAIM_TIMEOUT, InflightSample, RetiredBuffer, TimelineTicketSnapshot,
    buffer_bda_range, destroy_retired_buffer, fail_closed_retired_buffer,
};
pub(crate) use cpu_shadow::CpuShadowIndex;
use cpu_shadow::ShadowCell;
pub use dual_depth_uav::{
    DirtyState, DualDepthUavRegistry, DualDepthUavState, DualPlaneCompanions, PlaneSync,
    SubresourceSync,
};
pub(crate) use imported_backing::{
    BufferHandleResolution, BufferSubrangeResolution, DynamicImportedBacking, ResolvedBufferHandle,
    ResolvedBufferSubrange, ScopedTimelineEpoch,
};
pub use imported_backing::{
    EvictedBufferRefusalSnapshot, ImportedBackingRefusal, snapshot_evicted_buffer_refusals,
};
pub(crate) use reaper::{
    ChildViewRegistration, RetiredTexture, TextureViewCacheKey, destroy_retired_texture,
    fail_closed_retired_texture,
};
pub use reaper::{
    DEFAULT_LIVE_RECLAIM_BYTES_WATERMARK, DEFAULT_LIVE_RECLAIM_COUNT_WATERMARK,
    DeferredTextureReaper,
};
#[cfg(test)]
pub(crate) use upload::FIRST_UPLOAD_BATCH_TEXTURES;
#[allow(unused_imports)]
pub(crate) use upload::is_writable_page_protection;
#[cfg(test)]
pub(crate) use upload::parallel_texture_prepare_workers;
pub use upload::{
    ActiveHostImportRegistry, DEFAULT_PENDING_TILED_BUDGET_BYTES, DIRTY_PAGE_WATCH_MIN_BYTES,
    DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD, GUEST_VA_SYNC_COLD_MIN_BYTES,
    GUEST_VA_SYNC_COLD_STREAK_THRESHOLD, HostImportRangeGuard, LINEAR_COLD_STREAK_THRESHOLD,
    MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT, MAX_COLD_LINEAR_SCANS_PER_SUBMIT,
    MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT, MAX_PENDING_TILED_SCANS_PER_SUBMIT,
    NoImportRangeGuard, PARALLEL_TEXTURE_PREPARE_MAX_WORKERS, PARALLEL_TEXTURE_PREPARE_MIN_BYTES,
    PARALLEL_TEXTURE_PREPARE_MIN_COUNT, UploadTracker, parse_force_full_flush_env,
    parse_upload_pending_budget_bytes, upload_force_full_flush, upload_pending_budget_bytes,
};
pub(crate) use upload::{
    CommittedReadableRuns, DeferredInlineTextureReaper, GuestAllocation, GuestVaSync,
    UploadFlushOutcome, WeakHostImportRegistry, coalesce_dirty_pages,
    collect_committed_readable_runs_in, committed_readable_prefix_len, committed_readable_runs,
    has_any_committed_readable_guest_byte, is_committed_readable_guest_range,
    is_committed_writable_guest_range, is_readable_page_protection, normalize_written_range,
    range_touches_physical_allocation,
};
use upload::{ShadowBacking, ShadowBuffer, merge_spans, union_range};
pub(crate) use upload_buckets::TrackerBinding;
pub use upload_buckets::{UploadBucketCounts, UploadWalkStats};
pub(crate) use upload_watch::on_present as on_frame_presented;
pub use upload_watch::{ArrivingLevelCounters, snapshot_arriving_levels};
pub use vtable::{
    ID3D12Resource, ID3D12ResourceVtbl, ResourceState, new_reserved_resource, new_resource,
};
pub(crate) use vtable::{
    new_guest_va_sync_buffer_inner, new_guest_va_sync_buffer_inner_with_drop_hook,
    new_reserved_resource_with_reaper_and_drop_hook,
    new_resource_with_aliased_host_import_and_drop_hook, new_resource_with_drop_hook,
    new_resource_with_dual_depth_uav_and_reaper,
    new_resource_with_dynamic_aliased_host_import_and_drop_hook,
    new_resource_with_evictable_external_host_import_and_importer,
    new_resource_with_external_host_import_and_drop_hook,
    new_resource_with_guest_allocation_and_xbox_texture_backing,
    new_resource_with_guest_va_sync_and_drop_hook, new_resource_with_reaper,
    new_resource_with_xbox_texture_backing_and_reaper,
};
#[cfg(test)]
pub(crate) use vtable::{
    new_resource_with_aliased_host_import, new_resource_with_dual_depth_uav,
    new_resource_with_evictable_external_host_import, new_resource_with_guest_va_sync,
    new_resource_with_xbox_texture_backing,
};
#[allow(unused_imports)]
pub(crate) use xbox_texture::{
    BATCH_STAGING_CHUNK_BYTES, MAX_POOLED_STAGING_BUFFERS, MAX_POOLED_STAGING_BYTES,
    PreparedTextureUpload, TextureUploadBatch, XboxTextureLayout, XboxTextureStagingReaper,
    XboxTextureSubresourceLayout,
};
pub(crate) use xbox_texture::{XboxTextureGuestBacking, compute_xbox_texture_layout};

/// Underlying Gantry resource handle.
#[derive(Clone, Copy, Debug)]
pub enum ResourceHandle {
    /// Buffer resource.
    Buffer(BufferId),
    /// Texture resource.
    Texture {
        /// Gantry texture ID.
        id: TextureId,
        /// Gantry texture format.
        format: Format,
    },
}

/// Owned backing of an externally host-imported `MEM_PHYSICAL` placed buffer that may be torn down
/// either on `ResourceInner::drop` or earlier on-demand by `UmaAutoImporter::evict_overlapping_slabs`
/// when `UpdatePageMappingsX` remaps overlapping physical pages.
pub(crate) struct ExternalHostImportBacking {
    pub(crate) base: u64,
    pub(crate) size: u64,
    pub(crate) buf_id: BufferId,
    pub(crate) pin: Box<dyn GuestMemoryPin>,
    pub(crate) range_guard: HostImportRangeGuard,
    /// Monotonic eviction flag flipped (`SeqCst`) before quiesce/destroy.
    pub(crate) evicted: Arc<AtomicBool>,
}

/// Shared exact-once teardown slot for an evictable external host-imported placed buffer.
///
/// Whichever side takes `Some(ExternalHostImportBacking)` owns `wait_idle()`, `destroy_buffer()`,
/// and dropping (or fail-closed leaking) `pin` and `range_guard`, guaranteeing zero double-destroy
/// and zero double-unpin.
pub(crate) type EvictableExternalHostImport = Arc<Mutex<Option<ExternalHostImportBacking>>>;

/// Shared inner resource state so `ID3D12CommandQueue::ExecuteCommandLists` can
/// flush any persistently-mapped Upload buffers before `HostGpu::submit`.
pub struct ResourceInner {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Underlying Gantry handle.
    pub handle: ResourceHandle,
    /// D3D12 resource description.
    pub desc: D3D12_RESOURCE_DESC,
    /// Heap properties.
    pub heap_props: D3D12_HEAP_PROPERTIES,
    /// Heap flags reported by `ID3D12Resource::GetHeapProperties`.
    pub heap_flags: D3D12_HEAP_FLAGS,
    /// Memory class (`Device`, `Upload`, or `Readback`).
    pub memory_class: MemoryClass,
    /// Cached GPU virtual address (`0` for Windows-origin, reserved, heap-placed, and host-only
    /// committed textures; guest VA for Xbox-origin placed and guest-allocated committed
    /// textures).
    pub gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Whether this resource was created as a reserved resource (`GetHeapProperties` returns
    /// `E_INVALIDARG` for reserved resources).
    pub reserved: bool,
    /// Logical byte count added to [`ResourceMemoryProfile`] on creation and subtracted on drop
    /// (`0` for aliased subrange views where `owns_host_buffer == false`).
    pub(super) tracked_live_bytes: u64,
    /// Safe heap-allocated shadow buffer for `Map`/`Unmap` (no lifetime-transmutation UB).
    /// `Arc` so [`CpuShadowIndex`] can reference the cell weakly (`#1147`).
    shadow: Arc<ShadowCell>,
    /// Atomic mirror of `shadow.map_count` for shadow-buffered Upload resources so
    /// [`UploadTracker`] can classify mapped vs dormant buffers without locking `self.shadow`.
    pub(super) shadow_map_count: AtomicU32,
    /// Persistent slot binding into the owning [`UploadTracker`], set once at registration.
    tracker_binding: OnceLock<Arc<TrackerBinding>>,
    /// Index holding this resource's shadow, set only for committed `Upload` buffers (`#1147`).
    cpu_shadow_index: OnceLock<Weak<CpuShadowIndex>>,
    /// Active direct-map count for a zero-copy imported buffer.
    pub(super) imported_map_count: AtomicU32,
    /// Optional guest allocation retained for exact-once release on drop.
    guest_allocation: Option<GuestAllocation>,
    /// Optional non-owning guest VA for externally host-imported placed buffers.
    ///
    /// Kept separate from [`Self::guest_allocation`] so drop never frees guest-owned memory.
    external_host_import_addr: Option<usize>,
    /// Lifetime pin preventing release, decommit, or readability revocation on an externally
    /// host-imported guest range until after `wait_idle()` and `destroy_buffer()`.
    external_host_import_pin: Option<Box<dyn GuestMemoryPin>>,
    /// Active-import non-overlap reservation for an externally host-imported placed buffer.
    external_host_import_range: Option<HostImportRangeGuard>,
    /// Optional evictable external host-import backing for static `MEM_PHYSICAL` placed buffers,
    /// shared via `Weak` with `UmaAutoImporter` so `UpdatePageMappingsX` can quiesce, destroy,
    /// and unpin the import while this `ID3D12Resource` is still live.
    evictable_external_host_import: Option<EvictableExternalHostImport>,
    /// Byte offset inside the underlying host `BufferId` (non-zero for aliased UMA slab views).
    host_buffer_offset: u64,
    /// Whether dropping this `ResourceInner` owns and destroys the underlying host `BufferId`.
    owns_host_buffer: bool,
    /// Retained shared owner keeping an aliased host-imported slab alive strictly longer than
    /// this resource.
    aliased_host_import_owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// Eviction tracker and on-demand re-acquisition state for placed buffers backed by evictable
    /// `MEM_PHYSICAL` imports (UMA slab aliases and evictable direct placed imports).
    dynamic_import: Option<DynamicImportedBacking>,
    /// Optional guest-VA sync source for unaligned console placed upload buffers.
    pub(super) guest_va_sync: Option<GuestVaSync>,
    /// Optional guest UMA backing metadata for Xbox placed or committed color textures.
    pub(crate) xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    /// Memory ledger record of a texture or reserved resource; dropped with the resource.
    _mem_ticket: Option<crate::mem_ledger::ResourceTextureTicket>,
    /// Optional dual depth+UAV companion state for Xbox-origin slot-133 depth+UAV resources.
    pub dual_depth_uav: Option<Arc<DualDepthUavState>>,
    /// Tracked subresource-0 layout/state for texture resources (initialized from creation state
    /// and advanced only after `HostGpu::submit` succeeds on barrier-bearing command lists).
    tracked_texture_state: Mutex<GpuResourceState>,
    /// Optional OS dirty-page tracker factory for shadow-buffered upload buffers `>= 16 KiB`.
    dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
    /// Shared kill-switch forcing conservative full-range upload flushes.
    force_full_flush: Arc<AtomicBool>,
    /// Optional cleanup hook invoked before the host resource handle is destroyed and before any
    /// guest allocation is freed on drop.
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    /// Device-scoped deferred destruction queue for host textures (or a detached reaper for
    /// standalone resources constructed without a parent device).
    deferred_texture_reaper: Arc<DeferredTextureReaper>,
    /// Device-scoped timeline-deferred destruction queue for owned host buffers (or a detached
    /// reaper for standalone resources constructed without a parent device).
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    /// Set when resource creation fails COM `QueryInterface` before returning the object to the
    /// caller, allowing unexposed resources to destroy immediately without entering the reaper.
    skip_deferred_reap: AtomicBool,
    /// Cached `TextureUsage::sampled` queried once from `self.host.texture_desc`:
    /// `0` = unknown, `1` = not sampleable, `2` = sampleable.
    host_sampled: AtomicU8,
    /// Optional weak reference to the owning device's [`crate::cmdlist::ShadowArenaOwner`] so
    /// explicit CPU writes invalidate overlapping `Shadow` ranges back to `Guest` (`#1066`).
    shadow_arena: Option<Weak<crate::cmdlist::ShadowArenaOwner>>,
}

pub(super) fn estimate_d3d12_texture_bytes(desc: &D3D12_RESOURCE_DESC, format: Format) -> u64 {
    if desc.width == 0 {
        return 0;
    }
    let width = u32::try_from(desc.width).unwrap_or(u32::MAX).max(1);
    let height = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        desc.height.max(1)
    };
    let is_3d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let depth = if is_3d {
        u32::from(desc.depth_or_array_size).max(1)
    } else {
        1
    };
    let array_layers = if is_3d {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mips = u32::from(desc.resolved_mip_levels());
    let mut tex_desc = match desc.dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            TextureDesc::texture_1d(width, format, TextureUsage::NONE).with_layers(array_layers)
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            TextureDesc::texture_3d(width, height, depth, format, TextureUsage::NONE)
        }
        _ => TextureDesc::texture_2d(width, height, format, TextureUsage::NONE)
            .with_layers(array_layers),
    }
    .with_mips(mips);
    tex_desc.sample_count = desc.sample_desc.count.max(1);
    crate::session_host::estimate_texture_bytes(&tex_desc)
}

/// Describe a live texture (or reserved) resource for the memory ledger. Flags pick one texture
/// class in the order depth, render target, UAV; anything else is sampled only.
fn texture_ledger_record(
    desc: &D3D12_RESOURCE_DESC,
    reserved: bool,
    gpu_address: D3D12_GPU_VIRTUAL_ADDRESS,
    backing: Option<&XboxTextureGuestBacking>,
    estimated_bytes: u64,
) -> TextureRecord {
    let class = if reserved {
        TextureClass::Reserved
    } else if desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0 {
        TextureClass::DepthStencil
    } else if desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET != 0 {
        TextureClass::RenderTarget
    } else if desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != 0 {
        TextureClass::UnorderedAccess
    } else {
        TextureClass::SampledOnly
    };
    let guest_range = match backing {
        Some(backing) => Some((backing.base_addr as u64, backing.layout.total_size as u64)),
        None => (gpu_address != 0).then_some((gpu_address, estimated_bytes)),
    };
    TextureRecord {
        class,
        guest_range,
        estimated_bytes,
    }
}

impl ResourceInner {
    /// Byte offset inside the underlying host `BufferId` (zero for non-aliased resources).
    #[cfg(test)]
    pub(crate) fn host_buffer_offset(&self) -> u64 {
        self.host_buffer_offset
    }

    /// Whether it was imported on its own when it was placed, not through a shared window.
    #[cfg(test)]
    pub(crate) fn has_evictable_import(&self) -> bool {
        self.evictable_external_host_import.is_some()
    }

    /// Return the currently tracked subresource-0 layout/state for this texture resource.
    #[inline]
    pub(crate) fn current_texture_state(&self) -> GpuResourceState {
        let mut tracked = self
            .tracked_texture_state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // A resource never transitioned takes over what an upload gave its guest backing: one
        // made through the backing alone does not say so here.
        if *tracked == GpuResourceState::Undefined
            && self
                .xbox_texture_backing
                .as_ref()
                .and_then(|backing| backing.tracked_state(0))
                == Some(GpuResourceState::Common)
        {
            *tracked = GpuResourceState::Common;
        }
        *tracked
    }

    /// Update the tracked subresource-0 layout/state for this texture resource.
    #[inline]
    pub(crate) fn set_tracked_texture_state(&self, state: GpuResourceState) {
        *self
            .tracked_texture_state
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = state;
    }

    /// Mark an unexposed resource whose creation failed before returning to the caller so drop
    /// destroys its host resource immediately instead of retaining it in a deferred reaper.
    #[inline]
    pub(crate) fn mark_unexposed_for_immediate_drop(&self) {
        self.skip_deferred_reap.store(true, Ordering::Release);
    }

    /// Whether the underlying host texture was created with `TextureUsage::sampled`.
    ///
    /// Queries `self.host.texture_desc` at most once and caches the immutable result in
    /// `host_sampled` (`Ordering::Relaxed`: the texture description is fixed at creation before
    /// this `ResourceInner` is published, and no other state depends on this flag).
    pub(crate) fn is_host_texture_sampled(&self) -> GpuResult<bool> {
        const UNKNOWN: u8 = 0;
        const NOT_SAMPLED: u8 = 1;
        const SAMPLED: u8 = 2;
        match self.host_sampled.load(Ordering::Relaxed) {
            SAMPLED => return Ok(true),
            NOT_SAMPLED => return Ok(false),
            _ => {}
        }
        let ResourceHandle::Texture { id, .. } = self.handle else {
            self.host_sampled.store(NOT_SAMPLED, Ordering::Relaxed);
            return Ok(false);
        };
        let sampled = self.host.texture_desc(id)?.usage.sampled;
        let encoded = if sampled { SAMPLED } else { NOT_SAMPLED };
        debug_assert_ne!(encoded, UNKNOWN);
        self.host_sampled.store(encoded, Ordering::Relaxed);
        Ok(sampled)
    }

    /// Publish this buffer's `Map` shadow to record-time readers (`#1147`).
    ///
    /// Only committed resources may call this: placed `Upload` resources can alias one another in
    /// a heap, so one shadow would miss another's writes. Imported, guest-VA-synced, aliased and
    /// UAV-capable (GPU-writable) buffers are ineligible as well.
    pub(super) fn register_committed_cpu_shadow(&self) {
        let ResourceHandle::Buffer(buf_id) = self.handle else {
            return;
        };
        if self.memory_class != MemoryClass::Upload
            || self.is_imported()
            || self.evictable_external_host_import.is_some()
            || self.dynamic_import.is_some()
            || self.guest_va_sync.is_some()
            || !self.owns_host_buffer
            || self.host_buffer_offset != 0
            || (self.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0
        {
            return;
        }
        let Some(sa) = self.shadow_arena.as_ref().and_then(Weak::upgrade) else {
            return;
        };
        let index = sa.cpu_shadows();
        index.register(buf_id, &self.shadow);
        let _ = self.cpu_shadow_index.set(Arc::downgrade(index));
    }

    /// Attach the owning [`UploadTracker`] slot binding (called once at registration).
    #[inline]
    pub(super) fn attach_tracker_binding(&self, binding: &Arc<TrackerBinding>) {
        let _ = self.tracker_binding.set(Arc::clone(binding));
    }

    /// Return the owning [`UploadTracker`] slot binding, if registered.
    #[inline]
    pub(super) fn tracker_binding(&self) -> Option<&Arc<TrackerBinding>> {
        self.tracker_binding.get()
    }

    /// Notify the owning [`UploadTracker`] to re-evaluate this resource's persistent bucket.
    #[inline]
    pub(super) fn notify_tracker_reclassify(&self) {
        if let Some(binding) = self.tracker_binding.get() {
            binding.notify_reclassify();
        }
    }

    /// Notify the owning [`UploadTracker`] to remove this resource's slot in O(1).
    #[inline]
    pub(super) fn notify_tracker_remove(&self) {
        if let Some(binding) = self.tracker_binding.get() {
            binding.notify_remove();
        }
    }

    pub(super) fn is_imported(&self) -> bool {
        self.external_host_import_addr.is_some()
            || self.aliased_host_import_owner.is_some()
            || self.dynamic_import.is_some()
            || self
                .guest_allocation
                .as_ref()
                .is_some_and(|allocation| allocation.imported)
    }

    #[inline]
    fn notify_shadow_cpu_write(
        &self,
        buf_id: BufferId,
        host_offset: u64,
        len: u64,
        guest_offset: Option<u64>,
    ) {
        if len == 0 {
            return;
        }
        let Some(sa) = self.shadow_arena.as_ref().and_then(Weak::upgrade) else {
            return;
        };
        if !sa.has_any() {
            return;
        }
        let _ = sa.invalidate_cpu_range(buf_id, host_offset, len);
        if let Some(g_off) = guest_offset
            && self.gpu_address != 0
            && let Some(g_va) = self.gpu_address.checked_add(g_off)
        {
            let _ = sa.invalidate_cpu_va_range(g_va, len);
        }
    }

    fn flush_slice(&self, buf_id: BufferId, dst_offset: usize, data: &[u8]) -> GpuResult<u64> {
        let len = data.len();
        if len == 0 {
            return Ok(0);
        }
        let mut mapped = self
            .host
            .map_buffer(buf_id, dst_offset as u64, len as u64)?;
        let write_res = mapped.write(0, data);
        self.host.unmap_buffer(mapped);
        write_res?;
        self.notify_shadow_cpu_write(
            buf_id,
            dst_offset as u64,
            len as u64,
            Some(dst_offset as u64),
        );
        Ok(len as u64)
    }

    fn flush_spans_with<'a>(
        &self,
        buf_id: BufferId,
        spans: &[Range<usize>],
        mut chunk_for: impl FnMut(&Range<usize>) -> &'a [u8],
    ) -> GpuResult<u64> {
        let mut map_start = usize::MAX;
        let mut map_end = 0usize;
        for span in spans {
            if span.end > span.start {
                map_start = map_start.min(span.start);
                map_end = map_end.max(span.end);
            }
        }
        if map_end <= map_start {
            return Ok(0);
        }
        let map_len = map_end - map_start;
        let mut mapped = self
            .host
            .map_buffer(buf_id, map_start as u64, map_len as u64)?;
        let mut write_res = Ok(());
        let mut written_spans = 0usize;
        let mut total_written = 0u64;
        for span in spans {
            let span_len = span.end.saturating_sub(span.start);
            if span_len == 0 {
                written_spans += 1;
                continue;
            }
            let chunk = chunk_for(span);
            debug_assert_eq!(chunk.len(), span_len);
            let rel_offset = (span.start - map_start) as u64;
            if let Err(err) = mapped.write(rel_offset, chunk) {
                write_res = Err(err);
                break;
            }
            total_written = total_written.saturating_add(span_len as u64);
            written_spans += 1;
        }
        self.host.unmap_buffer(mapped);
        for span in &spans[..written_spans] {
            let span_len = span.end.saturating_sub(span.start);
            if span_len > 0 {
                self.notify_shadow_cpu_write(
                    buf_id,
                    span.start as u64,
                    span_len as u64,
                    Some(span.start as u64),
                );
            }
        }
        write_res?;
        Ok(total_written)
    }

    fn flush_packed_spans(
        &self,
        buf_id: BufferId,
        spans: &[Range<usize>],
        staging: &[u8],
    ) -> GpuResult<u64> {
        let mut staging_off = 0usize;
        self.flush_spans_with(buf_id, spans, |span| {
            let span_len = span.end - span.start;
            let chunk = &staging[staging_off..staging_off + span_len];
            staging_off += span_len;
            chunk
        })
    }

    fn flush_spans_from_slice(
        &self,
        buf_id: BufferId,
        data: &[u8],
        spans: &[Range<usize>],
    ) -> GpuResult<u64> {
        self.flush_spans_with(buf_id, spans, |span| &data[span.clone()])
    }

    #[inline]
    fn small_shadow_key(&self) -> usize {
        Arc::as_ptr(&self.shadow) as usize
    }

    fn clear_small_shadow_last_flushed(&self) {
        if let Some(map) = SMALL_SHADOW_LAST_FLUSHED.get() {
            let removed = map
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&self.small_shadow_key());
            if let Some(entry) = removed {
                crate::trace::resource_memory_profile()
                    .record_buffer_cpu_shadow_free(entry.bytes.len() as u64);
            }
        }
    }

    fn store_small_shadow_last_flushed(&self, buf_id: BufferId, snapshot: Vec<u8>) {
        let new_len = snapshot.len() as u64;
        let entry = SmallShadowLastFlushed {
            host_key: host_arc_key(&self.host),
            buf_id,
            bytes: snapshot,
        };
        let old_len = small_shadow_last_flushed()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(self.small_shadow_key(), entry)
            .map_or(0, |prev| prev.bytes.len() as u64);
        if new_len > old_len {
            crate::trace::resource_memory_profile()
                .record_buffer_cpu_shadow_alloc(new_len - old_len);
        } else if old_len > new_len {
            crate::trace::resource_memory_profile()
                .record_buffer_cpu_shadow_free(old_len - new_len);
        }
    }

    fn flush_small_shadow_unmap_span(
        &self,
        buf_id: BufferId,
        data: &[u8],
        span: Range<usize>,
    ) -> u64 {
        let size = data.len();
        if span.start >= span.end || span.end > size {
            return 0;
        }
        let span_len = span.end - span.start;
        // SAFETY: Caller holds `self.shadow`, keeping `data` allocated for `size` bytes, and
        // `span.end <= size` was verified above.
        let staging = unsafe { copy_snapshot_once(data.as_ptr().add(span.start), span_len) };
        match self.flush_slice(buf_id, span.start, &staging) {
            Ok(bytes) => {
                if span.start == 0 && span.end == size {
                    self.store_small_shadow_last_flushed(buf_id, staging);
                } else {
                    let key = self.small_shadow_key();
                    let host_key = host_arc_key(&self.host);
                    if let Some(map) = SMALL_SHADOW_LAST_FLUSHED.get() {
                        let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(entry) = guard.get_mut(&key)
                            && entry.host_key == host_key
                            && entry.buf_id == buf_id
                            && entry.bytes.len() == size
                        {
                            entry.bytes[span].copy_from_slice(&staging);
                        }
                    }
                }
                bytes
            }
            Err(_) => {
                self.clear_small_shadow_last_flushed();
                0
            }
        }
    }

    /// Write repacked CPU readback bytes into the host buffer and mirror into any active shadow
    /// backing so both unmapped `Map()` calls and persistently mapped pointers observe the data.
    pub(crate) fn write_readback_bytes(
        &self,
        buf_id: BufferId,
        offset: u64,
        data: &[u8],
    ) -> GpuResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut mapped = self.host.map_buffer(buf_id, offset, data.len() as u64)?;
        let write_res = mapped.write(0, data);
        self.host.unmap_buffer(mapped);
        write_res?;
        let base_off = self
            .current_live_buffer_no_import()
            .filter(|live| live.buf_id == buf_id)
            .map_or(self.host_buffer_offset, |live| live.host_offset);
        let guest_off = offset.checked_sub(base_off);
        self.notify_shadow_cpu_write(buf_id, offset, data.len() as u64, guest_off);
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        if self.memory_class == MemoryClass::Upload {
            self.clear_small_shadow_last_flushed();
        }
        if let Some(shadow) = guard.as_mut()
            && shadow.map_count > 0
            && let Ok(start) = usize::try_from(offset)
            && let Some(end) = start.checked_add(data.len())
            && end <= shadow.backing.len()
        {
            match &mut shadow.backing {
                ShadowBacking::Heap(buf) => buf[start..end].copy_from_slice(data),
                ShadowBacking::Watched { memory, .. } => {
                    // SAFETY: `memory` is committed, writable, and `end <= backing.len()`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (memory.base_addr() + start) as *mut u8,
                            data.len(),
                        )
                    };
                    dst.copy_from_slice(data);
                }
            }
        }
        Ok(())
    }

    fn flush_span(&self, buf_id: BufferId, data: &[u8], span: Range<usize>) -> GpuResult<u64> {
        let len = span.end.saturating_sub(span.start);
        if len == 0 {
            return Ok(0);
        }
        self.flush_slice(buf_id, span.start, &data[span])
    }

    /// Flush shadow buffer or guest-VA UMA contents to the host Upload buffer if active.
    pub fn flush_upload_if_mapped(&self) -> GpuResult<()> {
        let _ = self.flush_upload_detailed()?;
        Ok(())
    }

    #[inline]
    pub(crate) fn is_non_writable_xbox_texture(&self) -> bool {
        const GPU_WRITABLE_FLAGS: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        (self.desc.flags & GPU_WRITABLE_FLAGS) == 0
    }

    fn flush_xbox_texture_detailed(&self) -> GpuResult<UploadFlushOutcome> {
        let Some(backing) = self.xbox_texture_backing.as_ref() else {
            return Ok(UploadFlushOutcome::default());
        };
        if backing.is_destroyed() {
            return Ok(UploadFlushOutcome::default());
        }
        let is_non_writable = self.is_non_writable_xbox_texture();
        let is_actively_mapped = backing.map_count.load(Ordering::Acquire) > 0;
        let is_ever_mapped = backing.ever_mapped.load(Ordering::Acquire);
        let is_tiled = backing.layout.is_tiled();
        if !is_actively_mapped && !is_non_writable {
            return Ok(UploadFlushOutcome::default());
        }
        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        let uploaded_bytes = if force_full {
            let eligible = is_actively_mapped
                || is_ever_mapped
                || is_linear_texture_layout(self.desc.layout)
                || (is_tiled && backing.has_pending_unpopulated());
            if !eligible {
                return Ok(UploadFlushOutcome::default());
            }
            let all_subs: Vec<usize> = (0..backing.layout.subresources.len()).collect();
            backing.upload_subresources(&self.host, &all_subs)?
        } else if is_tiled {
            if is_actively_mapped || is_ever_mapped || backing.is_dstorage_dirty() {
                backing.upload_dirty_subresources(&self.host)?
            } else if backing.has_pending_unpopulated() {
                backing.upload_pending_subresources(&self.host)?
            } else {
                return Ok(UploadFlushOutcome::default());
            }
        } else if is_actively_mapped || is_linear_texture_layout(self.desc.layout) || is_ever_mapped
        {
            backing.upload_dirty_subresources(&self.host)?
        } else {
            return Ok(UploadFlushOutcome::default());
        };
        self.current_texture_state(); // takes over what the upload did
        if uploaded_bytes == 0 {
            return Ok(UploadFlushOutcome::skipped_clean());
        }
        let (w, h) = backing.trace_dims();
        crate::trace::trace_xbox_uma_tex_flush(
            crate::trace::opaque_texture_id(backing.tex_id),
            w,
            h,
            backing.guest_dxgi_format,
            uploaded_bytes,
            false,
        );
        Ok(UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: uploaded_bytes,
            skipped_clean: 0,
        })
    }

    pub(super) fn prepare_xbox_texture_upload(
        self: &Arc<Self>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        let Some(backing) = self.xbox_texture_backing.as_ref() else {
            return Ok(None);
        };
        if backing.is_destroyed() {
            return Ok(None);
        }
        let is_non_writable = self.is_non_writable_xbox_texture();
        let is_actively_mapped = backing.map_count.load(Ordering::Acquire) > 0;
        let is_ever_mapped = backing.ever_mapped.load(Ordering::Acquire);
        let is_tiled = backing.layout.is_tiled();
        if !is_actively_mapped && !is_non_writable {
            return Ok(None);
        }
        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        if force_full {
            let eligible = is_actively_mapped
                || is_ever_mapped
                || is_linear_texture_layout(self.desc.layout)
                || (is_tiled && backing.has_pending_unpopulated());
            if !eligible {
                return Ok(None);
            }
            let all_subs: Vec<usize> = (0..backing.layout.subresources.len()).collect();
            backing.prepare_upload_from_subs(
                &self.host,
                &all_subs,
                None,
                false,
                Some(Arc::clone(self)),
            )
        } else if is_tiled {
            if is_actively_mapped || is_ever_mapped || backing.is_dstorage_dirty() {
                backing.prepare_dirty_upload(&self.host, false, Some(Arc::clone(self)))
            } else if backing.has_pending_unpopulated() {
                backing.prepare_pending_upload(&self.host, false, Some(Arc::clone(self)))
            } else {
                Ok(None)
            }
        } else if is_actively_mapped || is_linear_texture_layout(self.desc.layout) || is_ever_mapped
        {
            backing.prepare_dirty_upload(&self.host, false, Some(Arc::clone(self)))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn flush_upload_detailed(&self) -> GpuResult<UploadFlushOutcome> {
        self.flush_upload_detailed_inner(false)
    }

    pub(super) fn flush_upload_detailed_for_tracker(&self) -> GpuResult<UploadFlushOutcome> {
        self.flush_upload_detailed_inner(true)
    }

    /// Perform pure-CPU diff/snapshot preparation for a `GuestVaSync` upload buffer without
    /// invoking any `HostGpu` method.
    ///
    /// Other buffer shapes (`Watched` OS dirty-page polling, small/large heap shadows, non-Upload,
    /// imported) return [`PreparedBufferUpload::FallbackSequential`] or [`PreparedBufferUpload::NoOp`]
    /// so they stay on the submitting thread without holding `self.shadow` across threads.
    pub(super) fn prepare_buffer_upload_for_tracker(&self) -> PreparedBufferUpload {
        self.prepare_buffer_upload_for_tracker_inner(false)
    }

    /// Variant of [`Self::prepare_buffer_upload_for_tracker`] for a `GuestVaSync` buffer that has
    /// already been atomically verified committed, CPU-readable, and pinned by a live batch pin
    /// guard held strictly across the caller's CPU prepare phase.
    pub(super) fn prepare_buffer_upload_for_tracker_prepinned(&self) -> PreparedBufferUpload {
        self.prepare_buffer_upload_for_tracker_inner(true)
    }

    fn prepare_buffer_upload_for_tracker_inner(&self, prepinned: bool) -> PreparedBufferUpload {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => return PreparedBufferUpload::FallbackSequential,
        };
        if self.memory_class != MemoryClass::Upload || self.is_imported() {
            return PreparedBufferUpload::NoOp;
        }
        let Some(sync) = self.guest_va_sync.as_ref() else {
            return PreparedBufferUpload::FallbackSequential;
        };
        if sync.size == 0 {
            return PreparedBufferUpload::NoOp;
        }
        let transient_pin = if prepinned {
            // Caller guarantees `pin_readable_batch` atomically verified commit/readability and
            // holds a live batch pin guard across this entire CPU-only preparation call.
            None
        } else {
            if !is_committed_readable_guest_range(&sync.query, sync.addr as u64, sync.size as u64) {
                return PreparedBufferUpload::NoOp;
            }
            if !sync.has_lifetime_pin()
                && let Some(pinner) = sync.transient_pinner.as_ref()
            {
                let Some(pin) = pinner.pin_readable(sync.addr, sync.size) else {
                    return PreparedBufferUpload::NoOp;
                };
                if !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                ) {
                    drop(pin);
                    return PreparedBufferUpload::NoOp;
                }
                Some(pin)
            } else {
                None
            }
        };
        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        let guard = sync.last_flushed.lock().unwrap_or_else(|p| p.into_inner());
        let generation = sync.generation();
        if !force_full
            && let Some(prev) = guard.as_ref()
            && prev.len() == sync.size
        {
            let (spans, staging) = {
                // SAFETY: either `prepinned` guarantees readability under a live batch pin, or
                // `is_committed_readable_guest_range` verified readability and `sync._pin` /
                // `transient_pin` guards the range for the duration of the scan.
                unsafe { diff_blocks_single_pass(sync.addr as *const u8, prev.as_slice()) }
            };
            drop(transient_pin);
            if spans.is_empty() {
                let _ = sync.record_clean_scan();
                drop(guard);
                return PreparedBufferUpload::SkippedClean;
            }
            drop(guard);
            return PreparedBufferUpload::GuestVaSync {
                buf_id,
                generation,
                spans: Some(spans),
                staging,
            };
        }
        // SAFETY: either `prepinned` guarantees readability under a live batch pin, or
        // `is_committed_readable_guest_range` verified readability and `sync._pin` /
        // `transient_pin` guards the range for the duration of the snapshot copy.
        let staging = unsafe { copy_snapshot_once(sync.addr as *const u8, sync.size) };
        drop(transient_pin);
        drop(guard);
        PreparedBufferUpload::GuestVaSync {
            buf_id,
            generation,
            spans: None,
            staging,
        }
    }

    /// Commit a [`PreparedBufferUpload`] produced by [`Self::prepare_buffer_upload_for_tracker`]
    /// on the submitting thread.
    ///
    /// Falls back to [`Self::flush_upload_detailed_for_tracker`] if a concurrent `Unmap` or flush
    /// bumped `sync.generation` between preparation and commit.
    pub(super) fn apply_prepared_buffer_upload(
        &self,
        prepared: PreparedBufferUpload,
    ) -> GpuResult<UploadFlushOutcome> {
        match prepared {
            PreparedBufferUpload::NoOp => Ok(UploadFlushOutcome::default()),
            PreparedBufferUpload::SkippedClean => Ok(UploadFlushOutcome::skipped_clean()),
            PreparedBufferUpload::FallbackSequential => self.flush_upload_detailed_for_tracker(),
            PreparedBufferUpload::GuestVaSync {
                buf_id,
                generation,
                spans,
                staging,
            } => {
                let Some(sync) = self.guest_va_sync.as_ref() else {
                    return self.flush_upload_detailed_for_tracker();
                };
                let mut guard = sync.last_flushed.lock().unwrap_or_else(|p| p.into_inner());
                if sync.generation() != generation {
                    drop(guard);
                    return self.flush_upload_detailed_for_tracker();
                }
                match spans {
                    Some(spans) => {
                        let Some(prev) = guard.as_mut().filter(|p| p.len() == sync.size) else {
                            drop(guard);
                            return self.flush_upload_detailed_for_tracker();
                        };
                        let _ = sync.record_dirty_upload();
                        let total_written = self.flush_packed_spans(buf_id, &spans, &staging)?;
                        apply_packed_spans(prev, &spans, &staging);
                        sync.bump_generation();
                        drop(guard);
                        Ok(UploadFlushOutcome {
                            buffers: 1,
                            shadow_bytes: 0,
                            guest_va_sync_bytes: total_written,
                            skipped_clean: 0,
                        })
                    }
                    None => {
                        let bytes = self.flush_slice(buf_id, 0, &staging)?;
                        let new_len = staging.len() as u64;
                        let old_len = guard.replace(staging).map_or(0, |prev| prev.len() as u64);
                        sync.bump_generation();
                        if new_len > old_len {
                            crate::trace::resource_memory_profile()
                                .record_buffer_cpu_shadow_alloc(new_len - old_len);
                        } else if old_len > new_len {
                            crate::trace::resource_memory_profile()
                                .record_buffer_cpu_shadow_free(old_len - new_len);
                        }
                        let _ = sync.record_dirty_upload();
                        drop(guard);
                        Ok(UploadFlushOutcome {
                            buffers: 1,
                            shadow_bytes: 0,
                            guest_va_sync_bytes: bytes,
                            skipped_clean: 0,
                        })
                    }
                }
            }
        }
    }

    fn flush_upload_detailed_inner(&self, from_tracker: bool) -> GpuResult<UploadFlushOutcome> {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => return self.flush_xbox_texture_detailed(),
        };
        if self.memory_class != MemoryClass::Upload {
            return Ok(UploadFlushOutcome::default());
        }
        if self.is_imported() {
            // Imported Upload memory is coherent; direct Map writes need no staging copy.
            return Ok(UploadFlushOutcome::default());
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            // Console UMA writes directly to `resource_location` without `Map()`.
            // Re-verify before every copy so an unmapped/freed range is skipped cleanly.
            if sync.size == 0
                || !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                )
            {
                return Ok(UploadFlushOutcome::default());
            }
            // When no permanent pin is held and a transient pinner is installed (e.g.
            // `MEM_PHYSICAL` ranges), hold a short-lived readable pin strictly across the
            // guest-RAM diff/staging copy and drop it BEFORE any host upload call.
            let transient_pin = if !sync.has_lifetime_pin()
                && let Some(pinner) = sync.transient_pinner.as_ref()
            {
                let Some(pin) = pinner.pin_readable(sync.addr, sync.size) else {
                    return Ok(UploadFlushOutcome::default());
                };
                if !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                ) {
                    drop(pin);
                    return Ok(UploadFlushOutcome::default());
                }
                Some(pin)
            } else {
                None
            };
            let force_full = self.force_full_flush.load(Ordering::Relaxed);
            let mut guard = sync.last_flushed.lock().unwrap_or_else(|p| p.into_inner());
            if !force_full
                && let Some(prev) = guard.as_mut()
                && prev.len() == sync.size
            {
                let (spans, staging) = {
                    // SAFETY: `is_committed_readable_guest_range` verified that
                    // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable, and
                    // either `sync._pin` or `transient_pin` (when installed) prevents unmap,
                    // decommit, or readability revocation for the duration of this single-pass
                    // scan (`prev.len() == sync.size`).
                    unsafe { diff_blocks_single_pass(sync.addr as *const u8, prev.as_slice()) }
                };
                // Drop the transient pin BEFORE any host upload call (`flush_packed_spans`) so
                // concurrent `UpdatePageMappingsX` batches are never blocked during host I/O.
                drop(transient_pin);
                if spans.is_empty() {
                    let streak = sync.record_clean_scan();
                    drop(guard);
                    if !from_tracker
                        && sync.size >= GUEST_VA_SYNC_COLD_MIN_BYTES
                        && streak == GUEST_VA_SYNC_COLD_STREAK_THRESHOLD
                    {
                        self.notify_tracker_reclassify();
                    }
                    return Ok(UploadFlushOutcome::skipped_clean());
                }
                let prev_streak = sync.record_dirty_upload();
                let total_written = match self.flush_packed_spans(buf_id, &spans, &staging) {
                    Ok(total_written) => {
                        // Update snapshot from the exact staged bytes written to the host
                        // (TOCTOU-safe against concurrent guest CPU writes and never hides failed
                        // flushes).
                        apply_packed_spans(prev, &spans, &staging);
                        sync.bump_generation();
                        drop(guard);
                        if !from_tracker && prev_streak >= GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
                            self.notify_tracker_reclassify();
                        }
                        total_written
                    }
                    Err(err) => {
                        drop(guard);
                        if !from_tracker && prev_streak >= GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
                            self.notify_tracker_reclassify();
                        }
                        return Err(err);
                    }
                };
                return Ok(UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: 0,
                    guest_va_sync_bytes: total_written,
                    skipped_clean: 0,
                });
            }
            let staging = {
                // SAFETY: `is_committed_readable_guest_range` verified that
                // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable, and
                // either `sync._pin` or `transient_pin` (when installed) prevents unmap,
                // decommit, or readability revocation for the duration of this copy.
                unsafe { copy_snapshot_once(sync.addr as *const u8, sync.size) }
            };
            // Drop the transient pin BEFORE the host upload (`flush_slice`).
            drop(transient_pin);
            let bytes = self.flush_slice(buf_id, 0, &staging)?;
            let new_len = staging.len() as u64;
            let old_len = guard.replace(staging).map_or(0, |prev| prev.len() as u64);
            sync.bump_generation();
            if new_len > old_len {
                crate::trace::resource_memory_profile()
                    .record_buffer_cpu_shadow_alloc(new_len - old_len);
            } else if old_len > new_len {
                crate::trace::resource_memory_profile()
                    .record_buffer_cpu_shadow_free(old_len - new_len);
            }
            let prev_streak = sync.record_dirty_upload();
            drop(guard);
            if !from_tracker && prev_streak >= GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
                self.notify_tracker_reclassify();
            }
            return Ok(UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: 0,
                guest_va_sync_bytes: bytes,
                skipped_clean: 0,
            });
        }
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let Some(shadow) = guard.as_mut() else {
            return Ok(UploadFlushOutcome::default());
        };
        if shadow.map_count == 0 {
            return Ok(UploadFlushOutcome::default());
        }
        let size = shadow.backing.len();
        if size == 0 {
            return Ok(UploadFlushOutcome::default());
        }
        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        if force_full {
            shadow.pending_dirty = None;
            if let ShadowBacking::Heap(data) = &shadow.backing
                && size < DIRTY_PAGE_WATCH_MIN_BYTES
            {
                // SAFETY: `self.shadow` is locked so `data` stays allocated for `size` bytes.
                let staging = unsafe { copy_snapshot_once(data.as_ptr(), size) };
                let bytes = self.flush_slice(buf_id, 0, &staging)?;
                self.store_small_shadow_last_flushed(buf_id, staging);
                return Ok(UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: bytes,
                    guest_va_sync_bytes: 0,
                    skipped_clean: 0,
                });
            }
            let bytes = self.flush_span(buf_id, shadow.backing.as_slice(), 0..size)?;
            return Ok(UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: bytes,
                guest_va_sync_bytes: 0,
                skipped_clean: 0,
            });
        }
        let pending = shadow.pending_dirty.take();
        match &shadow.backing {
            ShadowBacking::Heap(data) => {
                if size >= DIRTY_PAGE_WATCH_MIN_BYTES {
                    let bytes = self.flush_span(buf_id, data, 0..size)?;
                    return Ok(UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: bytes,
                        guest_va_sync_bytes: 0,
                        skipped_clean: 0,
                    });
                }
                let key = self.small_shadow_key();
                let host_key = host_arc_key(&self.host);
                let diff_result = {
                    let map = small_shadow_last_flushed()
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    match map.get(&key) {
                        Some(entry)
                            if entry.host_key == host_key
                                && entry.buf_id == buf_id
                                && entry.bytes.len() == size =>
                        {
                            // SAFETY: `self.shadow` is locked so `data` stays allocated for
                            // `size == entry.bytes.len()` bytes.
                            Some(unsafe { diff_blocks_single_pass(data.as_ptr(), &entry.bytes) })
                        }
                        _ => None,
                    }
                };
                match diff_result {
                    Some((spans, staging)) => {
                        if spans.is_empty() {
                            return Ok(UploadFlushOutcome::skipped_clean());
                        }
                        let bytes = self.flush_packed_spans(buf_id, &spans, &staging)?;
                        let mut map = small_shadow_last_flushed()
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        if let Some(entry) = map.get_mut(&key)
                            && entry.host_key == host_key
                            && entry.buf_id == buf_id
                            && entry.bytes.len() == size
                        {
                            apply_packed_spans(&mut entry.bytes, &spans, &staging);
                        }
                        Ok(UploadFlushOutcome {
                            buffers: 1,
                            shadow_bytes: bytes,
                            guest_va_sync_bytes: 0,
                            skipped_clean: 0,
                        })
                    }
                    None => {
                        // A new or recreated host buffer has no matching kept copy and must get a
                        // full upload before subsequent clean flushes can be skipped.
                        // SAFETY: `self.shadow` is locked so `data` stays allocated for `size`
                        // bytes.
                        let staging = unsafe { copy_snapshot_once(data.as_ptr(), size) };
                        let bytes = self.flush_slice(buf_id, 0, &staging)?;
                        self.store_small_shadow_last_flushed(buf_id, staging);
                        Ok(UploadFlushOutcome {
                            buffers: 1,
                            shadow_bytes: bytes,
                            guest_va_sync_bytes: 0,
                            skipped_clean: 0,
                        })
                    }
                }
            }
            ShadowBacking::Watched {
                memory,
                logical_size,
            } => {
                // Soundness invariant (reset-before-read): poll with reset=true BEFORE reading
                // any bytes so concurrent guest CPU stores re-arm the dirty bit for next submit.
                let poll = memory.poll_dirty_pages(true);
                let maybe_spans = match poll {
                    DirtyPagePoll::Pages(mut addrs) => coalesce_dirty_pages(
                        &mut addrs,
                        memory.base_addr(),
                        memory.capacity(),
                        memory.page_size(),
                        *logical_size,
                    ),
                    DirtyPagePoll::Overflow => None,
                };
                let Some(mut spans) = maybe_spans else {
                    let bytes = self.flush_span(buf_id, shadow.backing.as_slice(), 0..size)?;
                    return Ok(UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: bytes,
                        guest_va_sync_bytes: 0,
                        skipped_clean: 0,
                    });
                };
                if let Some(p) = pending {
                    spans.push(p);
                    merge_spans(&mut spans);
                }
                if spans.is_empty() {
                    return Ok(UploadFlushOutcome::skipped_clean());
                }
                let total_bytes =
                    self.flush_spans_from_slice(buf_id, shadow.backing.as_slice(), &spans)?;
                Ok(UploadFlushOutcome {
                    buffers: 1,
                    shadow_bytes: total_bytes,
                    guest_va_sync_bytes: 0,
                    skipped_clean: 0,
                })
            }
        }
    }

    fn map(&self, subresource: u32, pp_data: *mut *mut c_void) -> HRESULT {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => {
                let Some(backing) = self.xbox_texture_backing.as_ref() else {
                    return E_INVALIDARG;
                };
                let Some(sub) = backing.layout.subresources.get(subresource as usize) else {
                    return E_INVALIDARG;
                };
                if !is_committed_readable_guest_range(
                    &backing.query,
                    backing.base_addr as u64,
                    backing.layout.total_size as u64,
                ) {
                    return E_FAIL;
                }
                let Some(ptr) = backing.base_addr.checked_add(sub.offset) else {
                    return E_FAIL;
                };
                backing.map_count.fetch_add(1, Ordering::AcqRel);
                backing.ever_mapped.store(true, Ordering::Release);
                backing.leave_watch();
                let _ = backing.record_dirty_upload();
                backing.notify_tracker_reclassify();
                if !pp_data.is_null() {
                    // SAFETY: `is_committed_readable_guest_range` verified that
                    // `[base_addr .. base_addr + total_size)` is committed and CPU-readable,
                    // and `sub.offset <= total_size`.
                    unsafe { *pp_data = ptr as *mut c_void };
                }
                return S_OK;
            }
        };
        if !self.memory_class.is_host_visible() {
            return E_INVALIDARG;
        }
        if self.is_imported() {
            let Ok(resolved) = self.resolve_imported_for_map() else {
                return E_FAIL;
            };
            if resolved.map_addr == 0 {
                return E_FAIL;
            }
            self.imported_map_count.fetch_add(1, Ordering::AcqRel);
            if !pp_data.is_null() {
                // SAFETY: the guest allocation range is pinned/committed and CPU-accessible for
                // its lifetime; caller receives a writable pointer into that imported range.
                unsafe { *pp_data = resolved.map_addr as *mut c_void };
            }
            return S_OK;
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            if sync.addr == 0
                || sync.size == 0
                || !is_committed_readable_guest_range(
                    &sync.query,
                    sync.addr as u64,
                    sync.size as u64,
                )
            {
                return E_FAIL;
            }
            self.imported_map_count.fetch_add(1, Ordering::AcqRel);
            let _ = sync.record_dirty_upload();
            self.notify_tracker_reclassify();
            if !pp_data.is_null() {
                // SAFETY: `is_committed_readable_guest_range` verified that
                // `[sync.addr .. sync.addr + sync.size)` is committed and CPU-readable.
                // Mapping directly exposes live guest UMA bytes and syncs writes on Unmap/submit.
                unsafe { *pp_data = sync.addr as *mut c_void };
            }
            return S_OK;
        }
        let size = self.desc.width;
        let size_usize = size as usize;
        if self.memory_class == MemoryClass::Readback {
            // Wait only on pending B4G4R4A4 readback submissions targeting this buffer before
            // taking `self.shadow` so we never deadlock or nest locks.
            let _ = crate::cmdlist::flush_b4g4r4a4_readbacks_for_buffer(&self.host, buf_id);
        }
        let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
        let shadow = guard.get_or_insert_with(|| {
            let backing = if self.memory_class == MemoryClass::Upload
                && size_usize >= DIRTY_PAGE_WATCH_MIN_BYTES
                && let Some(tracker) = self.dirty_page_tracker.as_ref()
                && let Some(memory) = tracker.allocate_watched(size_usize)
                && memory.capacity() >= size_usize
            {
                ShadowBacking::Watched {
                    memory,
                    logical_size: size_usize,
                }
            } else {
                ShadowBacking::Heap(vec![0u8; size_usize].into_boxed_slice())
            };
            crate::trace::resource_memory_profile()
                .record_buffer_cpu_shadow_alloc(backing.len() as u64);
            ShadowBuffer {
                backing,
                map_count: 0,
                pending_dirty: None,
            }
        });
        if self.memory_class == MemoryClass::Readback && shadow.map_count == 0 && size > 0 {
            let Ok(mut mapped) = self.host.map_buffer(buf_id, 0, size) else {
                return E_FAIL;
            };
            let dst = match &mut shadow.backing {
                ShadowBacking::Heap(data) => data.as_mut(),
                ShadowBacking::Watched {
                    memory,
                    logical_size,
                } => {
                    // SAFETY: `memory` is committed, writable, and has capacity >= logical_size.
                    unsafe {
                        std::slice::from_raw_parts_mut(memory.base_addr() as *mut u8, *logical_size)
                    }
                }
            };
            if mapped.read(0, dst).is_err() {
                self.host.unmap_buffer(mapped);
                return E_FAIL;
            }
            self.host.unmap_buffer(mapped);
        }
        shadow.map_count = shadow.map_count.saturating_add(1);
        if self.memory_class == MemoryClass::Upload {
            self.shadow_map_count
                .store(shadow.map_count, Ordering::SeqCst);
        }
        if !pp_data.is_null() {
            // SAFETY: Caller passed a valid output pointer; `shadow.backing` stays at a stable
            // heap/virtual address for the lifetime of `ResourceInner`.
            unsafe { *pp_data = shadow.backing.as_mut_ptr() as *mut c_void };
        }
        drop(guard);
        if self.memory_class == MemoryClass::Upload {
            self.notify_tracker_reclassify();
        }
        S_OK
    }

    fn unmap(&self, subresource: u32, written_range: Option<D3D12_RANGE>) {
        self.unmap_with_clock(
            subresource,
            written_range,
            unmap_timing_enabled(),
            Instant::now,
        );
    }

    fn unmap_with_clock<F: FnMut() -> Instant>(
        &self,
        subresource: u32,
        written_range: Option<D3D12_RANGE>,
        timing_enabled: bool,
        mut now: F,
    ) {
        let buf_id = match self.handle {
            ResourceHandle::Buffer(buf_id) => buf_id,
            ResourceHandle::Texture { .. } => {
                let Some(backing) = self.xbox_texture_backing.as_ref() else {
                    return;
                };
                let decremented =
                    backing
                        .map_count
                        .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                            count.checked_sub(1)
                        });
                if decremented.is_err() {
                    return;
                }
                let _ = backing.record_dirty_upload();
                let should_upload = written_range.is_none_or(|r| r.end > r.begin);
                if should_upload {
                    let total_subs = backing.layout.subresources.len();
                    let targets: Vec<usize> = if subresource == 0 {
                        if let Some(r) = written_range {
                            let tail_block_bytes =
                                backing.layout.swizzle_mode.map_or(0, |m| m.block_size());
                            let mut matched: Vec<usize> = backing
                                .layout
                                .subresources
                                .iter()
                                .enumerate()
                                .filter_map(|(i, sub)| {
                                    let sub_start = sub.offset;
                                    let span = if sub.in_mip_tail && tail_block_bytes > 0 {
                                        tail_block_bytes
                                    } else {
                                        sub.size
                                    };
                                    let sub_end = sub.offset.saturating_add(span);
                                    (sub_start < r.end && sub_end > r.begin).then_some(i)
                                })
                                .collect();
                            if matched.is_empty() && total_subs > 0 {
                                // Caller passed a subresource-local written range on subresource 0.
                                matched.push(0);
                            }
                            matched
                        } else {
                            (0..total_subs).collect()
                        }
                    } else if (subresource as usize) < total_subs {
                        vec![subresource as usize]
                    } else {
                        Vec::new()
                    };
                    if !targets.is_empty()
                        && let Err(targets) = backing.try_queue_unmap_upload(targets)
                    {
                        let _ = backing.upload_subresources(&self.host, &targets);
                        self.current_texture_state(); // takes over what the upload did
                    }
                }
                // Notify unconditionally after `map_count` decrements (and any queued or fallback
                // upload) so GPU-writable textures return to dormant and non-writable textures
                // remain properly classified.
                backing.notify_tracker_reclassify();
                return;
            }
        };
        if !self.memory_class.is_host_visible() {
            return;
        }
        if self.is_imported() {
            let _ =
                self.imported_map_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        count.checked_sub(1)
                    });
            let sa_opt = self.shadow_arena.as_ref().and_then(Weak::upgrade);
            let live = self.current_live_buffer_no_import();
            let size = usize::try_from(self.desc.width).unwrap_or(usize::MAX);
            match written_range {
                Some(r) => {
                    // Honor explicit `pWrittenRange`: `End <= Begin` skips invalidation.
                    if let Some(span) = normalize_written_range(Some(r), size) {
                        let start_u64 = span.start as u64;
                        let len_u64 = (span.end - span.start) as u64;
                        if let Some(live) = live {
                            if let Some(host_off) = live.host_offset.checked_add(start_u64) {
                                self.notify_shadow_cpu_write(
                                    live.buf_id,
                                    host_off,
                                    len_u64,
                                    Some(start_u64),
                                );
                            }
                        } else if let Some(sa) = sa_opt.as_deref()
                            && sa.has_any()
                            && self.gpu_address != 0
                            && let Some(g_va) = self.gpu_address.checked_add(start_u64)
                        {
                            let _ = sa.invalidate_cpu_va_range(g_va, len_u64);
                        }
                    }
                }
                None => {
                    // On `Unmap(None)` for coherent zero-copy imported slabs (`#1095`), avoid
                    // invalidating every GPU-owned `S_shadow` range in a shared UMA slab when
                    // 4 KiB page hashing is wired; `advance_reconcile_epoch()` below triggers
                    // selective invalidation of only modified sub-pages. Fall back to full-range
                    // invalidation only when guest-RAM hashing is unavailable.
                    if let Some(sa) = sa_opt.as_deref()
                        && !sa.can_hash_guest_memory()
                        && let Some(span) = normalize_written_range(None, size)
                    {
                        let start_u64 = span.start as u64;
                        let len_u64 = (span.end - span.start) as u64;
                        if let Some(live) = live {
                            if let Some(host_off) = live.host_offset.checked_add(start_u64) {
                                self.notify_shadow_cpu_write(
                                    live.buf_id,
                                    host_off,
                                    len_u64,
                                    Some(start_u64),
                                );
                            }
                        } else if sa.has_any()
                            && self.gpu_address != 0
                            && let Some(g_va) = self.gpu_address.checked_add(start_u64)
                        {
                            let _ = sa.invalidate_cpu_va_range(g_va, len_u64);
                        }
                    }
                }
            }
            if let Some(sa) = sa_opt {
                sa.advance_reconcile_epoch();
            }
            return;
        }
        if let Some(sync) = self.guest_va_sync.as_ref() {
            let _ =
                self.imported_map_count
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        count.checked_sub(1)
                    });
            let _ = sync.record_dirty_upload();
            let started = timing_enabled.then(&mut now);
            let flush_res = self.flush_upload_detailed_inner(true);
            let flushed_dirty = matches!(&flush_res, Ok(outcome) if outcome.buffers > 0);
            let explicit_span =
                written_range.and_then(|r| normalize_written_range(Some(r), sync.size));
            if let Some(ref span) = explicit_span {
                let start_u64 = span.start as u64;
                let len_u64 = (span.end - span.start) as u64;
                if let Some(host_off) = self.host_buffer_offset.checked_add(start_u64) {
                    self.notify_shadow_cpu_write(buf_id, host_off, len_u64, Some(start_u64));
                }
            }
            // Skip invalidating `ShadowArena` on clean `Unmap(None)` (`skipped_clean`) so
            // untouched GPU-owned `S_shadow` ranges stay resident (`#1095`).
            if (explicit_span.is_some() || flushed_dirty)
                && let Some(sa) = self.shadow_arena.as_ref().and_then(Weak::upgrade)
            {
                sa.advance_reconcile_epoch();
            }
            if let Ok(outcome) = flush_res
                && (outcome.buffers > 0 || outcome.skipped_clean > 0)
            {
                let elapsed_us = started.map_or(0, |start| {
                    u64::try_from(now().saturating_duration_since(start).as_micros())
                        .unwrap_or(u64::MAX)
                });
                let flush_stats = crate::trace::upload_flush_stats();
                flush_stats.record_unmap_flush(
                    outcome.buffers,
                    outcome.shadow_bytes,
                    outcome.guest_va_sync_bytes,
                    elapsed_us,
                    outcome.skipped_clean,
                    outcome.largest_single_buffer_bytes(),
                );
                if elapsed_us > 0 {
                    if outcome.buffers == 0 && outcome.skipped_clean > 0 {
                        flush_stats.record_subphase_us(elapsed_us, 0, 0, 0);
                    } else {
                        flush_stats.record_subphase_us(0, 0, 0, elapsed_us);
                    }
                }
                crate::trace::trace_upload_flush(
                    "unmap",
                    outcome.buffers,
                    outcome
                        .shadow_bytes
                        .saturating_add(outcome.guest_va_sync_bytes),
                    outcome.shadow_bytes,
                    outcome.guest_va_sync_bytes,
                    outcome.skipped_clean,
                    elapsed_us,
                );
            }
            // Keep `Unmap()` leaving the streak at 0 even when the immediate flush saw no delta.
            let _ = sync.record_dirty_upload();
            self.notify_tracker_reclassify();
            return;
        }
        let unmapped_to_zero = {
            let mut guard = self.shadow.lock().unwrap_or_else(|p| p.into_inner());
            let Some(shadow) = guard.as_mut() else {
                return;
            };
            if shadow.map_count == 0 {
                return;
            }
            shadow.map_count -= 1;
            let remaining = shadow.map_count;
            if self.memory_class != MemoryClass::Upload {
                return;
            }
            self.shadow_map_count.store(remaining, Ordering::SeqCst);
            let size = shadow.backing.len();
            if size == 0 {
                remaining == 0
            } else if self.force_full_flush.load(Ordering::Relaxed) {
                let started = timing_enabled.then(&mut now);
                shadow.pending_dirty = None;
                let bytes = match &shadow.backing {
                    ShadowBacking::Heap(data) if size < DIRTY_PAGE_WATCH_MIN_BYTES => {
                        self.flush_small_shadow_unmap_span(buf_id, data, 0..size)
                    }
                    ShadowBacking::Watched { memory, .. } => {
                        memory.reset_dirty_pages();
                        self.flush_span(buf_id, shadow.backing.as_slice(), 0..size)
                            .unwrap_or(0)
                    }
                    ShadowBacking::Heap(data) => {
                        self.flush_span(buf_id, data, 0..size).unwrap_or(0)
                    }
                };
                let elapsed_us = started.map_or(0, |start| {
                    u64::try_from(now().saturating_duration_since(start).as_micros())
                        .unwrap_or(u64::MAX)
                });
                let flush_stats = crate::trace::upload_flush_stats();
                flush_stats.record_unmap_flush(
                    u64::from(bytes > 0),
                    bytes,
                    0,
                    elapsed_us,
                    0,
                    bytes,
                );
                if elapsed_us > 0 {
                    flush_stats.record_subphase_us(0, 0, 0, elapsed_us);
                }
                crate::trace::trace_upload_flush(
                    "unmap",
                    u64::from(bytes > 0),
                    bytes,
                    bytes,
                    0,
                    0,
                    elapsed_us,
                );
                remaining == 0
            } else {
                let normalized = normalize_written_range(written_range, size);
                shadow.pending_dirty = union_range(shadow.pending_dirty.take(), normalized);
                if remaining > 0 {
                    // Preserve pending dirty bytes owed by remaining live mappings.
                    false
                } else {
                    if let Some(span) = shadow.pending_dirty.take() {
                        let started = timing_enabled.then(&mut now);
                        let bytes = match &shadow.backing {
                            ShadowBacking::Heap(data) if size < DIRTY_PAGE_WATCH_MIN_BYTES => {
                                self.flush_small_shadow_unmap_span(buf_id, data, span)
                            }
                            ShadowBacking::Watched { memory, .. } => {
                                if span.start == 0 && span.end == size {
                                    // Reset-before-read for full-buffer flush on final unmap.
                                    memory.reset_dirty_pages();
                                }
                                self.flush_span(buf_id, shadow.backing.as_slice(), span)
                                    .unwrap_or(0)
                            }
                            ShadowBacking::Heap(data) => {
                                self.flush_span(buf_id, data, span).unwrap_or(0)
                            }
                        };
                        let elapsed_us = started.map_or(0, |start| {
                            u64::try_from(now().saturating_duration_since(start).as_micros())
                                .unwrap_or(u64::MAX)
                        });
                        let buffers = u64::from(bytes > 0);
                        let flush_stats = crate::trace::upload_flush_stats();
                        flush_stats.record_unmap_flush(buffers, bytes, 0, elapsed_us, 0, bytes);
                        if elapsed_us > 0 {
                            flush_stats.record_subphase_us(0, 0, 0, elapsed_us);
                        }
                        crate::trace::trace_upload_flush(
                            "unmap", buffers, bytes, bytes, 0, 0, elapsed_us,
                        );
                    } else {
                        let flush_stats = crate::trace::upload_flush_stats();
                        flush_stats.record_unmap_flush(0, 0, 0, 0, 1, 0);
                        crate::trace::trace_upload_flush("unmap", 0, 0, 0, 0, 1, 0);
                    }
                    true
                }
            }
        };
        if unmapped_to_zero {
            self.notify_tracker_reclassify();
        }
    }
}

impl Drop for ResourceInner {
    fn drop(&mut self) {
        self.notify_tracker_remove();
        if let ResourceHandle::Buffer(id) = self.handle
            && let Some(index) = self.cpu_shadow_index.get().and_then(Weak::upgrade)
        {
            index.unregister(id, &self.shadow);
        }
        // Take first so the guard is released before the backing is freed here (never by a
        // reader that still holds the cell).
        let taken = self.shadow.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(shadow) = taken {
            if matches!(shadow.backing, ShadowBacking::Heap(_)) {
                self.clear_small_shadow_last_flushed();
            }
            crate::trace::resource_memory_profile()
                .record_buffer_cpu_shadow_free(shadow.backing.len() as u64);
        }
        match self.handle {
            ResourceHandle::Buffer(id) => {
                crate::trace::resource_memory_profile()
                    .record_buffer_destroyed(self.tracked_live_bytes, self.reserved);
                if let Some(on_drop) = self.on_drop.take() {
                    on_drop();
                }
                if !self.owns_host_buffer {
                    // Shared host buffer is owned by `aliased_host_import_owner`, which drops
                    // after `Drop::drop` finishes so the slab strictly outlives this resource.
                } else if let Some(evictable) = self.evictable_external_host_import.take() {
                    // Hold `evictable` across taking `backing` so a racing `UpdatePageMappingsX`
                    // skips teardown cleanly if already evicted (or vice versa). The address
                    // entries go in the same breath: whoever finds the import gone finds them gone
                    // too, and once lent to another buffer both are the importer's.
                    let addrs = self
                        .dynamic_import
                        .as_ref()
                        .and_then(DynamicImportedBacking::buffer_addrs);
                    let (taken, listed) = {
                        let mut slot = evictable.lock().unwrap_or_else(|p| p.into_inner());
                        let taken = slot.take();
                        let listed = taken
                            .as_ref()
                            .zip(addrs)
                            .is_some_and(|(b, addrs)| addrs.remove_entries_by_id(b.buf_id));
                        (taken, listed)
                    };
                    if let Some(backing) = taken {
                        backing.evicted.store(true, Ordering::SeqCst);
                        std::sync::atomic::fence(Ordering::SeqCst);
                        if let Some(addrs) = addrs.filter(|_| listed) {
                            addrs.notify_shadow_evict(backing.buf_id);
                        }
                        let skip_reap = self.skip_deferred_reap.load(Ordering::Acquire);
                        let host_bda_range = (!skip_reap
                            && self.deferred_buffer_reaper.has_buffer_descriptors())
                        .then(|| {
                            buffer_reaper::buffer_bda_range(
                                self.host.as_ref(),
                                backing.buf_id,
                                self.tracked_live_bytes,
                            )
                        })
                        .flatten();
                        let retired = RetiredBuffer {
                            buf_id: backing.buf_id,
                            estimated_bytes: self.tracked_live_bytes,
                            host_bda_range,
                            pin: Some(backing.pin),
                            range_guard: Some(backing.range_guard),
                            guest_allocation: None,
                            tickets: Vec::new(),
                            retire_epoch: 0,
                        };
                        if skip_reap {
                            destroy_retired_buffer(self.host.as_ref(), retired);
                        } else {
                            self.deferred_buffer_reaper
                                .retire_or_drain_on_resource_drop(self.host.as_ref(), retired);
                        }
                    }
                } else if self.is_imported() {
                    // Retire the imported buffer, its pin, its active-import range guard, and any
                    // owned guest allocation against the device timeline fence so steady-state
                    // drops never stall mid-frame with `host.wait_idle()`.
                    let skip_reap = self.skip_deferred_reap.load(Ordering::Acquire);
                    let host_bda_range = (!skip_reap
                        && self.deferred_buffer_reaper.has_buffer_descriptors())
                    .then(|| {
                        buffer_reaper::buffer_bda_range(
                            self.host.as_ref(),
                            id,
                            self.tracked_live_bytes,
                        )
                    })
                    .flatten();
                    let retired = RetiredBuffer {
                        buf_id: id,
                        estimated_bytes: self.tracked_live_bytes,
                        host_bda_range,
                        pin: self.external_host_import_pin.take(),
                        range_guard: self.external_host_import_range.take(),
                        guest_allocation: self.guest_allocation.take(),
                        tickets: Vec::new(),
                        retire_epoch: 0,
                    };
                    if skip_reap {
                        destroy_retired_buffer(self.host.as_ref(), retired);
                    } else {
                        self.deferred_buffer_reaper
                            .retire_or_drain_on_resource_drop(self.host.as_ref(), retired);
                    }
                } else {
                    // Route all owned non-imported buffers (committed `DEFAULT`, placed,
                    // shadow/`GuestVaSync` upload, etc.) through `DeferredBufferReaper` so host
                    // handles and guest allocations outlive active recording epochs and in-flight
                    // queue submissions.
                    let skip_reap = self.skip_deferred_reap.load(Ordering::Acquire);
                    let host_bda_range = (!skip_reap
                        && self.deferred_buffer_reaper.has_buffer_descriptors())
                    .then(|| {
                        buffer_reaper::buffer_bda_range(
                            self.host.as_ref(),
                            id,
                            self.tracked_live_bytes,
                        )
                    })
                    .flatten();
                    let retired = RetiredBuffer {
                        buf_id: id,
                        estimated_bytes: self.tracked_live_bytes,
                        host_bda_range,
                        pin: None,
                        range_guard: None,
                        guest_allocation: self.guest_allocation.take(),
                        tickets: Vec::new(),
                        retire_epoch: 0,
                    };
                    if skip_reap {
                        destroy_retired_buffer(self.host.as_ref(), retired);
                    } else {
                        self.deferred_buffer_reaper
                            .retire_or_drain_on_resource_drop(self.host.as_ref(), retired);
                    }
                }
            }
            ResourceHandle::Texture { id, .. } => {
                crate::trace::resource_memory_profile()
                    .record_texture_destroyed(self.tracked_live_bytes, self.reserved);
                if let Some(on_drop) = self.on_drop.take() {
                    on_drop();
                }
                unregister_trace_rtv_resource(&self.host, id);
                let xbox_texture_backing = self.xbox_texture_backing.take();
                if let Some(ref backing) = xbox_texture_backing {
                    // Stop upload tracking immediately without calling `destroy_host_resources()`,
                    // which could block mid-frame on `wait_for_ticket`.
                    backing.mark_destroyed();
                }
                let mut companion_textures = [None; 2];
                let mut staging_buffer = None;
                if let Some(dual) = self.dual_depth_uav.take() {
                    let companions = {
                        let mut guard = dual.storage.lock().unwrap_or_else(|p| p.into_inner());
                        std::mem::take(&mut *guard)
                    };
                    companion_textures[0] = companions
                        .depth
                        .map(|(depth_storage_id, _)| depth_storage_id);
                    companion_textures[1] = companions
                        .stencil
                        .map(|(stencil_storage_id, _)| stencil_storage_id);
                    staging_buffer = dual
                        .staging_buffer
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take();
                }
                let retired = RetiredTexture {
                    id,
                    estimated_bytes: self.tracked_live_bytes,
                    companion_textures,
                    staging_buffer,
                    xbox_texture_backing,
                    guest_allocation: self.guest_allocation.take(),
                    tickets: Vec::new(),
                    retire_epoch: 0,
                };
                if self.skip_deferred_reap.load(Ordering::Acquire) {
                    destroy_retired_texture(self.host.as_ref(), retired);
                } else {
                    self.deferred_texture_reaper
                        .retire_or_drain_on_resource_drop(self.host.as_ref(), retired);
                }
            }
        }
    }
}

/// Process-wide registry of live `ID3D12Resource` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
static ACTIVE_RESOURCES: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_resources() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_RESOURCES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_resource(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_resources()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
}

fn unregister_resource(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_resources()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Return `true` if `this` currently refers to a live registered `ID3D12Resource`.
#[must_use]
pub fn is_active_resource(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_resources()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

/// Trace-only registry mapping `(host_ptr, TextureId)` to `Weak<ResourceInner>` for RTVs.
///
/// Never initialized or locked when `NYXIA_TRACE_D3D12` is disabled. Uses `Weak` so destroyed
/// resources are never retained.
static TRACE_RTV_RESOURCES: OnceLock<RwLock<HashMap<(usize, TextureId), Weak<ResourceInner>>>> =
    OnceLock::new();

fn trace_rtv_resources() -> &'static RwLock<HashMap<(usize, TextureId), Weak<ResourceInner>>> {
    TRACE_RTV_RESOURCES.get_or_init(|| RwLock::new(HashMap::new()))
}

#[inline]
fn host_arc_key(host: &Arc<dyn HostGpu>) -> usize {
    Arc::as_ptr(host) as *const () as usize
}

/// Record a weak reference to a texture resource with an RTV while `NYXIA_TRACE_D3D12` is active.
pub(crate) fn register_trace_rtv_resource(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let mut map = trace_rtv_resources()
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= 1024 {
        map.retain(|_, w| w.strong_count() > 0);
    }
    map.insert((host_arc_key(host), tex_id), Arc::downgrade(inner));
}

/// Look up the weak resource reference for `tex_id` on `host` while `NYXIA_TRACE_D3D12` is active.
pub(crate) fn lookup_trace_rtv_resource(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
) -> Option<Weak<ResourceInner>> {
    if !crate::trace::d3d12_trace_enabled() {
        return None;
    }
    trace_rtv_resources()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(host_arc_key(host), tex_id))
        .filter(|w| w.strong_count() > 0)
        .cloned()
}

/// Remove a dropped texture resource's weak entry from the trace RTV registry when tracing is on.
fn unregister_trace_rtv_resource(host: &Arc<dyn HostGpu>, tex_id: TextureId) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if let Some(map) = TRACE_RTV_RESOURCES.get() {
        let mut guard = map.write().unwrap_or_else(|p| p.into_inner());
        let key = (host_arc_key(host), tex_id);
        if guard.get(&key).is_some_and(|w| w.strong_count() == 0) {
            guard.remove(&key);
        }
    }
}

/// Block size used for single-pass diffing of `GuestVaSync` and small heap shadow buffers.
const UPLOAD_DIFF_CHUNK_BYTES: usize = 4096;

/// Result of pure-CPU upload buffer preparation executed off-thread without touching `HostGpu`.
pub(super) enum PreparedBufferUpload {
    /// No upload needed (not Upload, imported, unreadable, or zero-sized).
    NoOp,
    /// Verified clean with no bytes modified since the last flush.
    SkippedClean,
    /// `GuestVaSync` dirty spans (`Some`) or full snapshot (`None`) ready to write on submit.
    GuestVaSync {
        buf_id: BufferId,
        generation: u64,
        spans: Option<Vec<Range<usize>>>,
        staging: Vec<u8>,
    },
    /// Handled on the submitting thread (e.g. `Watched` shadow, heap shadow, or non-buffer).
    FallbackSequential,
}

/// Scalar fallback for [`block_differs_raw`] using 4x unrolled unaligned `u64` loads.
///
/// # Safety
/// `[src .. src + prev.len())` must be committed, CPU-readable memory for the duration of this
/// call.
#[inline]
unsafe fn block_differs_raw_scalar(src: *const u8, prev: &[u8]) -> bool {
    let len = prev.len();
    let prev_ptr = prev.as_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: Caller guarantees `[src .. src + len)` is readable and `i + 32 <= len`.
        let diff = unsafe {
            let s0 = src.add(i).cast::<u64>().read_unaligned();
            let p0 = prev_ptr.add(i).cast::<u64>().read_unaligned();
            let s1 = src.add(i + 8).cast::<u64>().read_unaligned();
            let p1 = prev_ptr.add(i + 8).cast::<u64>().read_unaligned();
            let s2 = src.add(i + 16).cast::<u64>().read_unaligned();
            let p2 = prev_ptr.add(i + 16).cast::<u64>().read_unaligned();
            let s3 = src.add(i + 24).cast::<u64>().read_unaligned();
            let p3 = prev_ptr.add(i + 24).cast::<u64>().read_unaligned();
            (s0 ^ p0) | (s1 ^ p1) | (s2 ^ p2) | (s3 ^ p3)
        };
        if diff != 0 {
            return true;
        }
        i += 32;
    }
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let diff = unsafe {
            src.add(i).cast::<u64>().read_unaligned()
                ^ prev_ptr.add(i).cast::<u64>().read_unaligned()
        };
        if diff != 0 {
            return true;
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`.
        if unsafe { src.add(i).read() != prev_ptr.add(i).read() } {
            return true;
        }
        i += 1;
    }
    false
}

/// AVX2 fast path for [`block_differs_raw`] using 128-byte unrolled 256-bit unaligned loads,
/// a 32-byte AVX2 tail, and a scalar tail.
///
/// # Safety
/// - The calling CPU must support AVX2.
/// - `[src .. src + prev.len())` must be committed, CPU-readable memory for the duration of this
///   call.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn block_differs_raw_avx2(src: *const u8, prev: &[u8]) -> bool {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256, _mm256_xor_si256,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256, _mm256_xor_si256,
    };

    let len = prev.len();
    let prev_ptr = prev.as_ptr();
    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: Caller guarantees AVX2 support, `[src .. src + len)` is readable, and
        // `i + 128 <= len`.
        let differs = unsafe {
            let s0 = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
            let p0 = _mm256_loadu_si256(prev_ptr.add(i).cast::<__m256i>());
            let d0 = _mm256_xor_si256(s0, p0);

            let s1 = _mm256_loadu_si256(src.add(i + 32).cast::<__m256i>());
            let p1 = _mm256_loadu_si256(prev_ptr.add(i + 32).cast::<__m256i>());
            let d1 = _mm256_xor_si256(s1, p1);

            let s2 = _mm256_loadu_si256(src.add(i + 64).cast::<__m256i>());
            let p2 = _mm256_loadu_si256(prev_ptr.add(i + 64).cast::<__m256i>());
            let d2 = _mm256_xor_si256(s2, p2);

            let s3 = _mm256_loadu_si256(src.add(i + 96).cast::<__m256i>());
            let p3 = _mm256_loadu_si256(prev_ptr.add(i + 96).cast::<__m256i>());
            let d3 = _mm256_xor_si256(s3, p3);

            let acc = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
            _mm256_testz_si256(acc, acc) == 0
        };
        if differs {
            return true;
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let differs = unsafe {
            let s = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
            let p = _mm256_loadu_si256(prev_ptr.add(i).cast::<__m256i>());
            let d = _mm256_xor_si256(s, p);
            _mm256_testz_si256(d, d) == 0
        };
        if differs {
            return true;
        }
        i += 32;
    }
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let diff = unsafe {
            src.add(i).cast::<u64>().read_unaligned()
                ^ prev_ptr.add(i).cast::<u64>().read_unaligned()
        };
        if diff != 0 {
            return true;
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`.
        if unsafe { src.add(i).read() != prev_ptr.add(i).read() } {
            return true;
        }
        i += 1;
    }
    false
}

/// Return `true` when the `prev.len()` bytes starting at `src` differ from `prev`.
///
/// Compares raw memory using runtime-detected AVX2 (128-byte unrolled) on x86/x86-64 with a
/// 4x unrolled unaligned `u64` fallback elsewhere, without forming a `&[u8]` reference over
/// concurrently mutable guest memory.
///
/// # Safety
/// `[src .. src + prev.len())` must be committed, CPU-readable memory for the duration of this
/// call.
#[inline]
unsafe fn block_differs_raw(src: *const u8, prev: &[u8]) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if prev.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support, and caller
            // guarantees `[src .. src + prev.len())` is committed and CPU-readable.
            return unsafe { block_differs_raw_avx2(src, prev) };
        }
    }
    // SAFETY: Caller guarantees `[src .. src + prev.len())` is committed and CPU-readable.
    unsafe { block_differs_raw_scalar(src, prev) }
}

/// Return `true` when a diagnostic consumer of per-unmap upload durations is active.
#[inline]
fn unmap_timing_enabled() -> bool {
    crate::trace::d3d12_trace_enabled()
}

/// Copy `size` bytes once from `src` into a fresh `Vec<u8>`.
///
/// # Safety
/// `[src .. src + size)` must be committed, CPU-readable memory for the duration of this call.
unsafe fn copy_snapshot_once(src: *const u8, size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(size);
    if size > 0 {
        // SAFETY: Caller guarantees `[src .. src + size)` is readable; `out` is a fresh disjoint
        // allocation with capacity `size` and every byte is initialized before `set_len(size)`.
        unsafe {
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), size);
            out.set_len(size);
        }
        // Prevent the compiler from forwarding subsequent reads of `out` back to `src`.
        compiler_fence(Ordering::Acquire);
    }
    out
}

/// Compare `prev.len()` bytes at `src` against `prev` in 4 KiB blocks, copying a block into
/// `staging` only when it differs.
///
/// Clean blocks perform zero copies, zero scratch writes, and zero allocations. For any block
/// where `block_differs_raw` observes a mismatch, the block is copied once into `staging`; both
/// the host write and the `prev` update after a successful host write derive from that single
/// `staging` copy, keeping host and `prev` TOCTOU-consistent under concurrent guest writes (any
/// torn or subsequent write is repaired on the next flush rather than lost).
///
/// Allocates nothing when `src` matches `prev`.
///
/// # Safety
/// `[src .. src + prev.len())` must be committed, CPU-readable memory for the duration of this
/// call.
unsafe fn diff_blocks_single_pass(src: *const u8, prev: &[u8]) -> (Vec<Range<usize>>, Vec<u8>) {
    let size = prev.len();
    if size == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut staging: Vec<u8> = Vec::new();
    let mut offset = 0usize;
    while offset < size {
        let end = offset.saturating_add(UPLOAD_DIFF_CHUNK_BYTES).min(size);
        let len = end - offset;
        // SAFETY: Caller guarantees `[src .. src + size)` is readable and `end <= size`.
        let differs = unsafe { block_differs_raw(src.add(offset), &prev[offset..end]) };
        if differs {
            if let Some(last) = spans.last_mut()
                && last.end == offset
            {
                last.end = end;
            } else {
                spans.push(offset..end);
            }
            let staging_off = staging.len();
            staging.reserve(len);
            // SAFETY: `staging` has capacity for `len` more bytes, `src.add(offset)` is disjoint
            // readable memory of `len` bytes, and `copy_nonoverlapping` initializes all `len`
            // bytes before `set_len`. The Acquire fence prevents subsequent reads of `staging`
            // from folding back to re-reads of `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(offset),
                    staging.as_mut_ptr().add(staging_off),
                    len,
                );
                compiler_fence(Ordering::Acquire);
                staging.set_len(staging_off + len);
            }
        }
        offset = end;
    }
    (spans, staging)
}

/// Apply packed `staging` bytes matching `spans` into `dst`.
fn apply_packed_spans(dst: &mut [u8], spans: &[Range<usize>], staging: &[u8]) {
    let mut staging_off = 0usize;
    for span in spans {
        let span_len = span.end - span.start;
        dst[span.clone()].copy_from_slice(&staging[staging_off..staging_off + span_len]);
        staging_off += span_len;
    }
    debug_assert_eq!(staging_off, staging.len());
}

/// Kept last-flushed CPU snapshot for a small (`< DIRTY_PAGE_WATCH_MIN_BYTES`)
/// `ShadowBacking::Heap` upload buffer, tagged with host key and `BufferId` so any new or
/// recreated host buffer starts with a full copy.
struct SmallShadowLastFlushed {
    host_key: usize,
    buf_id: BufferId,
    bytes: Vec<u8>,
}

/// Process-wide map of kept snapshots for small mapped `ShadowBacking::Heap` upload buffers,
/// keyed by `Arc::as_ptr(&ResourceInner::shadow) as usize`.
///
/// Lock order: strict leaf lock, always acquired after `ResourceInner::shadow` (or in
/// `ResourceInner::drop` before `self.shadow` drops) and never held across any `HostGpu` or
/// `ShadowArena` call.
///
/// It follows CPU writes only. After a GPU copy into the host buffer an unchanged shadow is not
/// uploaded again, so the copy stays; a CPU write of the very bytes flushed last is not seen as a
/// change then.
static SMALL_SHADOW_LAST_FLUSHED: OnceLock<Mutex<HashMap<usize, SmallShadowLastFlushed>>> =
    OnceLock::new();

fn small_shadow_last_flushed() -> &'static Mutex<HashMap<usize, SmallShadowLastFlushed>> {
    SMALL_SHADOW_LAST_FLUSHED.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(test)]
mod tests;
