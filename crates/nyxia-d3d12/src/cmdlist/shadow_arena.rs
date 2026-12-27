//! Device-scoped retained GPU-only shadow arena cache for diagnostic execution of
//! `#715`-guarded mutating compute dispatches targeting coarse host-imported UMA slabs (`#1015`).
//!
//! # Coherence Contract (Creation-Only, One-Way)
//!
//! - When a shadow entry is first allocated for a slab `BufferId` (or refreshed because the slab's
//!   `(guest_base, slab_size, slab_generation)` changed), each GPU-only (`MemoryClass::Device`)
//!   shadow chunk is initialized once via a host `copy_buffer` from the host-imported guest slab
//!   on the active recording command list before the dispatch (no CPU staging).
//! - **Shadow writes are NEVER copied back to live guest CPU memory.**
//! - Subsequent dispatches targeting an already-shadowed slab reuse the retained shadow chunks
//!   without re-copying, preserving GPU writes across builder -> traversal sequences.
//! - Guest CPU writes to a zero-copy imported slab after shadow creation are not cheaply
//!   detectable; this creation-only one-way coherence is an intentional diagnostic limitation.
//! - Eviction, replacement, and device drop retire shadow chunk buffers strictly through the
//!   shared [`DeferredBufferReaper`] timeline (never destroying live GPU buffers synchronously).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::uma::BufferAddressRegistry;
use crate::resource::DeferredBufferReaper;

/// Hard cap on distinct admitted mutating shadow subranges retained for follow-up validation
/// (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGES: usize = 16;

/// Maximum byte length recorded per admitted mutating shadow subrange (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES: u64 = 65_536;

/// One GPU-only (`MemoryClass::Device`) chunk backing part or all of a shadowed UMA slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowChunk {
    /// Byte offset of this chunk relative to the start of the guest slab.
    pub offset: u64,
    /// Byte length of this chunk (`1..=host.features().max_buffer_bytes`).
    pub size: u64,
    /// GPU-only host buffer backing this chunk.
    pub buffer_id: BufferId,
    /// Verified non-zero host `VkDeviceAddress` for `buffer_id`.
    pub shadow_bda: u64,
}

/// Retained device-scoped shadow entry for one host-imported UMA slab `BufferId`.
#[derive(Debug)]
pub struct ShadowArenaEntry {
    /// Monotonic identifier unique to this created/refreshed shadow generation.
    pub entry_id: u64,
    /// Backing guest slab host `BufferId`.
    pub slab_id: BufferId,
    /// Guest virtual base address of the slab at creation time.
    pub guest_base: u64,
    /// Registered slab byte size at creation time.
    pub slab_size: u64,
    /// `BufferAddressRegistry` entry sequence number (`RawBackingEntry::seq`) at creation time.
    pub slab_generation: u64,
    /// Verified non-zero host `VkDeviceAddress` of `slab_id` at creation time.
    pub slab_host_bda: u64,
    /// Contiguous GPU-only shadow chunks covering `[0 .. total_bytes)` of the slab.
    pub chunks: Vec<ShadowChunk>,
    /// Total shadowed byte length (`sum(chunk.size)`).
    pub total_bytes: u64,
    /// Guards one-time creation `copy_buffer` emission when the first submit is forced through
    /// replay materialization (e.g., watched-frame capture). Once `true`, subsequent replays never
    /// re-emit the initial fill and never overwrite GPU-written shadow contents.
    replay_filled: AtomicBool,
}

/// Error returned when resolving a root descriptor against [`ShadowArenaOwner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowResolveError {
    /// No active shadow exists for the referenced `BufferId`.
    NotShadowed,
    /// The descriptor address lies outside the shadowed slab's host BDA range.
    InvalidOffset,
    /// The descriptor's `(offset, size)` crosses a shadow chunk boundary and cannot be expressed
    /// as a single rooted `BufferView`.
    CrossesChunkBoundary,
}

impl ShadowArenaEntry {
    /// Resolve a slab-relative `(offset, size)` range to `(shadow_bda, size, chunk_buffer_id)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// spans more than one shadow chunk.
    pub fn resolve_range(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        let Some(chunk) = self.chunks.iter().find(|c| {
            offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
        }) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        let off_in_chunk = offset - chunk.offset;
        let chunk_rem = chunk.size - off_in_chunk;
        if size > chunk_rem {
            return Err(ShadowResolveError::CrossesChunkBoundary);
        }
        let Some(bda) = chunk.shadow_bda.checked_add(off_in_chunk) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        Ok((bda, size, chunk.buffer_id))
    }

    /// Resolve a slab host BDA `(orig_host_addr, size)` to `(shadow_bda, size, chunk_buffer_id)`.
    pub fn resolve_host_addr(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        let Some(offset) = orig_host_addr.checked_sub(self.slab_host_bda) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        self.resolve_range(offset, size)
    }

    /// Export a VA-table override descriptor for this shadowed slab.
    #[must_use]
    pub fn to_va_override(&self) -> ShadowVaOverride {
        ShadowVaOverride {
            guest_base: self.guest_base,
            slab_size: self.slab_size,
            slab_generation: self.slab_generation,
            chunks: self
                .chunks
                .iter()
                .map(|c| (c.offset, c.size, c.shadow_bda))
                .collect(),
        }
    }
}

/// Immutable per-slab override passed into `build_va_table_snapshot_with_overrides` so every
/// VA-translated reader (including software BVH traversal) resolves guest VAs inside a shadowed
/// slab to its GPU-only shadow BDA(s).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowVaOverride {
    /// Expected `RawBackingEntry::base`.
    pub guest_base: u64,
    /// Expected `RawBackingEntry::size`.
    pub slab_size: u64,
    /// Expected `RawBackingEntry::seq`.
    pub slab_generation: u64,
    /// Ordered shadow chunk tuples `(slab_offset, chunk_size, shadow_bda)`.
    pub chunks: Vec<(u64, u64, u64)>,
}

/// Bounded record of an admitted mutating shadow root-descriptor subrange exposed for `#1016`'s
/// BVH validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MutatingShadowSubrange {
    /// Backing guest slab `BufferId`.
    pub slab_id: BufferId,
    /// GPU-only shadow chunk `BufferId` holding `slab_offset`.
    pub chunk_buffer_id: BufferId,
    /// Exact byte offset of the bound UAV/root descriptor inside the slab.
    pub slab_offset: u64,
    /// Exact byte offset inside `chunk_buffer_id`.
    pub chunk_offset: u64,
    /// Bounded span starting at `slab_offset` (`<= MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES`).
    pub len: u64,
    /// Remaining shadowed allocation extent starting at `slab_offset`
    /// (`bound_size.min(entry.slab_size.min(entry.total_bytes).saturating_sub(slab_offset))`,
    /// always `>= len`), allowing `#1043`'s BVH validator to distinguish sampled-window truncation
    /// from genuine out-of-allocation child pointers.
    pub allocation_len: u64,
}

/// Outcome returned by [`ShadowArenaOwner::ensure_shadow_on_cmd`].
#[derive(Clone, Debug)]
pub struct ShadowArenaEnsureOutcome {
    /// `true` when new shadow chunk buffer(s) were allocated and filled on `cmd`.
    pub created_new: bool,
    /// `true` when an existing shadow entry for the same `BufferId` was replaced because its
    /// `(guest_base, slab_size, slab_generation)` changed.
    pub refreshed: bool,
    /// Live retained shadow entry.
    pub entry: Arc<ShadowArenaEntry>,
}

/// Result of comparing pre- and post-dispatch bytes across a synthetic bounded buffer with
/// test-defined guard/canary margins outside `[intended_start .. intended_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntheticCanaryCheck {
    /// Number of bytes mutated strictly outside `[intended_start .. intended_end)`.
    pub overshoot_bytes: usize,
    /// Byte offset of the first detected out-of-span mutation, if any.
    pub first_overshoot_offset: Option<usize>,
}

/// Verify a synthetic bounded buffer where `[intended_start .. intended_end)` is the known
/// intended write span and every byte outside that range acts as a canary/guard margin.
///
/// Increments `diag_shadow_overshoot_writes` strictly when out-of-span mutations are detected.
/// Never invoke this on live multi-suballocation UMA arenas (where a bound descriptor's size is
/// the slab remainder and writes outside a single suballocation are legitimate).
#[must_use]
pub fn verify_synthetic_canary_span(
    pre: &[u8],
    post: &[u8],
    intended_start: usize,
    intended_end: usize,
) -> SyntheticCanaryCheck {
    let min_len = pre.len().min(post.len());
    let s = intended_start.min(min_len);
    let e = intended_end.min(min_len).max(s);
    let mut overshoot_bytes = 0usize;
    let mut first_overshoot_offset: Option<usize> = None;
    for i in (0..s).chain(e..min_len) {
        if pre[i] != post[i] {
            if first_overshoot_offset.is_none() {
                first_overshoot_offset = Some(i);
            }
            overshoot_bytes += 1;
        }
    }
    if pre.len() != post.len() {
        let extra = pre.len().abs_diff(post.len());
        if first_overshoot_offset.is_none() {
            first_overshoot_offset = Some(min_len);
        }
        overshoot_bytes = overshoot_bytes.saturating_add(extra);
    }
    if overshoot_bytes > 0 {
        crate::trace::record_diag_shadow_overshoot_write();
    }
    SyntheticCanaryCheck {
        overshoot_bytes,
        first_overshoot_offset,
    }
}

#[derive(Default)]
struct ShadowArenaState {
    entries: HashMap<BufferId, Arc<ShadowArenaEntry>>,
    mutating_subranges: Vec<MutatingShadowSubrange>,
    retired_for_drop: bool,
}

/// Record one-way creation-time `copy_buffer` fills (`guest slab -> shadow chunks`) followed by
/// a compute visibility barrier onto `cmd`.
///
/// Returns `(recorded_any_copy, result)`. Callers must retire chunks via `DeferredBufferReaper`
/// whenever `recorded_any_copy` is `true` and `result` is `Err(_)`.
fn record_shadow_initial_fill_and_barrier(
    host: &dyn HostGpu,
    slab_id: BufferId,
    chunks: &[ShadowChunk],
    cmd: CommandListId,
) -> (bool, GpuResult<()>) {
    let mut recorded_any = false;
    for chunk in chunks {
        let copy = BufferCopy::new(
            BufferRange::new(slab_id, chunk.offset, chunk.size),
            chunk.buffer_id,
            0,
        );
        if let Err(err) = host.copy_buffer(cmd, &copy) {
            return (recorded_any, Err(err));
        }
        recorded_any = true;
    }
    let barrier_res = if host.features().global_barriers {
        let gb = GlobalBarrier {
            before: SyncStages::COPY,
            before_access: MemoryAccess::COPY_WRITE,
            after: SyncStages::COMPUTE_SHADING,
            after_access: MemoryAccess::SHADER_READ.union(MemoryAccess::SHADER_WRITE),
        };
        host.global_barriers(cmd, &[gb])
    } else {
        let barriers: Vec<Barrier> = chunks
            .iter()
            .map(|c| {
                Barrier::buffer(
                    c.buffer_id,
                    ResourceState::CopyDest,
                    ResourceState::UnorderedAccess,
                )
            })
            .collect();
        host.barriers(cmd, &barriers)
    };
    (recorded_any, barrier_res)
}

/// Device-scoped owner for retained GPU-only shadow arenas (`#1015`).
pub struct ShadowArenaOwner {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    /// Monotonic generation bumped on every shadow creation, replacement, eviction, or teardown.
    generation: AtomicU64,
    /// Monotonic unique ID assigned to each newly created/refreshed [`ShadowArenaEntry`].
    next_entry_id: AtomicU64,
    /// Lock-free fast-path indicator (`false` while no shadow entries exist).
    has_shadows: AtomicBool,
    state: Mutex<ShadowArenaState>,
}

impl ShadowArenaOwner {
    /// Construct a new lazily-initialized [`ShadowArenaOwner`] sharing the device's
    /// [`BufferAddressRegistry`] and [`DeferredBufferReaper`].
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    ) -> Self {
        Self {
            host,
            buffer_addrs,
            deferred_buffer_reaper,
            generation: AtomicU64::new(0),
            next_entry_id: AtomicU64::new(1),
            has_shadows: AtomicBool::new(false),
            state: Mutex::new(ShadowArenaState::default()),
        }
    }

    /// Monotonic generation counter bumped whenever a shadow entry is created, replaced, or
    /// evicted. Used to invalidate root-flush caches and GPU VA->BDA table snapshots.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Lock-free fast check returning `true` when at least one shadow entry is live.
    #[inline]
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.has_shadows.load(Ordering::Acquire)
    }

    /// Look up the live shadow entry for `slab_id`, if any.
    #[must_use]
    pub fn get(&self, slab_id: BufferId) -> Option<Arc<ShadowArenaEntry>> {
        if !self.has_any() {
            return None;
        }
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.entries.get(&slab_id).cloned()
    }

    /// Return `true` when a live shadow entry already exists for `slab_id` and matches its
    /// current `(guest_base, slab_size, slab_generation)` metadata in [`BufferAddressRegistry`].
    #[must_use]
    pub fn has_current_shadow(&self, slab_id: BufferId) -> bool {
        if !self.has_any() {
            return false;
        }
        let Some(raw) = self.buffer_addrs.lookup_backing_by_id(slab_id) else {
            return false;
        };
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.entries.get(&slab_id).is_some_and(|e| {
            e.guest_base == raw.base && e.slab_size == raw.size && e.slab_generation == raw.seq
        })
    }

    /// Snapshot all live shadow entries as a VA-table override map keyed by slab `BufferId`.
    ///
    /// Lock-free and allocation-free when no shadow entries exist.
    #[must_use]
    pub fn snapshot_va_overrides(&self) -> HashMap<BufferId, ShadowVaOverride> {
        if !self.has_any() {
            return HashMap::new();
        }
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state
            .entries
            .iter()
            .map(|(&id, entry)| (id, entry.to_va_override()))
            .collect()
    }

    /// Resolve a bound root descriptor referencing `slab_id` to its shadow `(bda, size, chunk_id)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// crosses a chunk boundary.
    pub fn resolve_root_descriptor(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        if !self.has_any() {
            return Err(ShadowResolveError::NotShadowed);
        }
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&slab_id) else {
            return Err(ShadowResolveError::NotShadowed);
        };
        entry.resolve_host_addr(orig_host_addr, size)
    }

    /// Resolve a raw host BDA during command-list replay when only `(address, size)` is retained.
    ///
    /// Returns `Ok(Some((shadow_bda, shadow_size)))` if `orig_host_addr` falls inside a live
    /// shadowed slab's original host BDA range, `Ok(None)` if it does not match any live shadowed
    /// slab (idempotent for already-redirected shadow BDAs), or `Err(CrossesChunkBoundary)` if a
    /// matching descriptor crosses a chunk boundary.
    pub fn resolve_by_slab_bda(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<Option<(u64, u64)>, ShadowResolveError> {
        if !self.has_any() {
            return Ok(None);
        }
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for entry in state.entries.values() {
            if let Some(end) = entry.slab_host_bda.checked_add(entry.total_bytes)
                && orig_host_addr >= entry.slab_host_bda
                && orig_host_addr < end
            {
                let (bda, sz, _) = entry.resolve_host_addr(orig_host_addr, size)?;
                return Ok(Some((bda, sz)));
            }
        }
        Ok(None)
    }

    /// Ensure a retained GPU-only shadow arena exists for `slab_id`, allocating chunked
    /// `MemoryClass::Device` buffers at `host.features().max_buffer_bytes` and recording a
    /// creation-time one-way `copy_buffer` fill + visibility barrier directly onto `cmd`.
    ///
    /// Must be called **outside** the command-list `recording` mutex. Never copies shadow writes
    /// back to guest CPU memory. On replacement or racing duplicate installation, superseded chunk
    /// buffers are retired strictly through [`DeferredBufferReaper`].
    pub fn ensure_shadow_on_cmd(
        &self,
        cmd: CommandListId,
        slab_id: BufferId,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        let Some(raw) = self.buffer_addrs.lookup_backing_by_id(slab_id) else {
            return Err(GpuError::InvalidHandle);
        };
        if raw.size == 0 {
            return Err(GpuError::InvalidArgument("shadow slab has zero size"));
        }

        let refreshed = {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return Err(GpuError::DeviceLost);
            }
            if let Some(existing) = state.entries.get(&slab_id) {
                if existing.guest_base == raw.base
                    && existing.slab_size == raw.size
                    && existing.slab_generation == raw.seq
                {
                    return Ok(ShadowArenaEnsureOutcome {
                        created_new: false,
                        refreshed: false,
                        entry: Arc::clone(existing),
                    });
                }
                true
            } else {
                false
            }
        };

        // Allocate and record the one-way initial fill strictly outside `self.state`.
        let slab_host_bda = self.host.buffer_address(slab_id)?;
        if slab_host_bda == 0 {
            return Err(GpuError::Unsupported("shadow slab missing BDA"));
        }
        let host_slab_size = self.host.buffer_desc(slab_id)?.size;
        let eff_size = raw.size.min(host_slab_size);
        if eff_size == 0 {
            return Err(GpuError::InvalidArgument("shadow slab has zero host size"));
        }
        let chunk_cap = self.host.features().max_buffer_bytes;
        if chunk_cap == 0 {
            return Err(GpuError::OutOfRange);
        }

        let shadow_usage = BufferUsage {
            shader_read: true,
            unordered_access: true,
            constant: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        };

        let mut chunks: Vec<ShadowChunk> = Vec::new();
        let mut offset = 0u64;
        while offset < eff_size {
            let chunk_len = (eff_size - offset).min(chunk_cap);
            let desc = BufferDesc::new(chunk_len, shadow_usage).in_memory(MemoryClass::Device);
            let buf_id = match self.host.create_buffer(&desc) {
                Ok(id) => id,
                Err(err) => {
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(err);
                }
            };
            let shadow_bda = match self.host.buffer_address(buf_id) {
                Ok(bda) if bda != 0 => bda,
                Ok(_) => {
                    self.host.destroy_buffer(buf_id);
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(GpuError::Unsupported("shadow chunk missing BDA"));
                }
                Err(err) => {
                    self.host.destroy_buffer(buf_id);
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(err);
                }
            };
            chunks.push(ShadowChunk {
                offset,
                size: chunk_len,
                buffer_id: buf_id,
                shadow_bda,
            });
            offset += chunk_len;
        }

        // One-way creation-time initial fill (`guest slab -> shadow chunk`), paired with a
        // `ReplayOp::EnsureShadowInitialFill` guard so a first submit forced through replay
        // materialization (e.g., watched-frame capture) still fills once, while subsequent
        // resubmissions never overwrite GPU-written shadow contents.
        let (recorded_any, fill_res) =
            record_shadow_initial_fill_and_barrier(&*self.host, slab_id, &chunks, cmd);
        if let Err(err) = fill_res {
            if recorded_any {
                for c in chunks {
                    self.deferred_buffer_reaper
                        .retire_buffer(&*self.host, c.buffer_id, c.size);
                }
            } else {
                for c in chunks {
                    self.host.destroy_buffer(c.buffer_id);
                }
            }
            return Err(err);
        }

        let entry_id = self.next_entry_id.fetch_add(1, Ordering::Relaxed);
        let new_entry = Arc::new(ShadowArenaEntry {
            entry_id,
            slab_id,
            guest_base: raw.base,
            slab_size: raw.size,
            slab_generation: raw.seq,
            slab_host_bda,
            chunks,
            total_bytes: eff_size,
            replay_filled: AtomicBool::new(false),
        });

        let mut to_retire: Vec<(BufferId, u64)> = Vec::new();
        let (installed, outcome_created, outcome_refreshed, outcome_entry) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                (false, false, false, None)
            } else if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                (false, false, false, Some(Arc::clone(existing)))
            } else {
                let replaced = state.entries.insert(slab_id, Arc::clone(&new_entry));
                let was_refresh = replaced.is_some();
                if let Some(old) = replaced {
                    for c in &old.chunks {
                        to_retire.push((c.buffer_id, c.size));
                    }
                }
                self.has_shadows.store(true, Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
                (true, true, was_refresh || refreshed, Some(new_entry))
            }
        };

        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }

        let Some(entry) = outcome_entry else {
            return Err(GpuError::DeviceLost);
        };
        if installed {
            crate::trace::record_diag_shadow_slab_created(entry.total_bytes);
            // Count every one-way guest -> shadow fill (1 on initial creation, incremented on
            // each metadata/generation refresh).
            crate::trace::record_diag_shadow_refresh();
        }
        Ok(ShadowArenaEnsureOutcome {
            created_new: outcome_created,
            refreshed: outcome_refreshed,
            entry,
        })
    }

    /// Emit the one-way creation fill onto a replay-materialized command list `cmd` strictly once
    /// for `(slab_id, entry_id)` (used when the first submit is forced through replay
    /// materialization, e.g., watched-frame capture). Subsequent replays and stale/evicted entry
    /// IDs are guaranteed no-ops so GPU-written shadow contents are never overwritten.
    pub fn try_record_initial_fill_on_replay(
        &self,
        cmd: CommandListId,
        slab_id: BufferId,
        entry_id: u64,
    ) -> GpuResult<()> {
        let Some(entry) = self.get(slab_id) else {
            return Ok(());
        };
        if entry.entry_id != entry_id {
            return Ok(());
        }
        if entry
            .replay_filled
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }
        let (recorded_any, res) =
            record_shadow_initial_fill_and_barrier(&*self.host, slab_id, &entry.chunks, cmd);
        if res.is_err() && !recorded_any {
            entry.replay_filled.store(false, Ordering::Release);
        }
        res
    }

    /// Evict the shadow entry for `slab_id` (if present), bump the generation counter so VA tables
    /// and root flushes observe the eviction, and retire all chunk buffers via
    /// [`DeferredBufferReaper`].
    pub fn evict_shadow(&self, slab_id: BufferId) -> bool {
        let removed = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let old = state.entries.remove(&slab_id);
            if old.is_some() {
                self.has_shadows
                    .store(!state.entries.is_empty(), Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
            old
        };
        if let Some(entry) = removed {
            for c in &entry.chunks {
                self.deferred_buffer_reaper
                    .retire_buffer(&*self.host, c.buffer_id, c.size);
            }
            true
        } else {
            false
        }
    }

    /// Record an admitted mutating shadow root-descriptor subrange (bounded to
    /// [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`] distinct `(slab_id, slab_offset, len)` entries
    /// with `len <= MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES`) for `#1016`'s BVH validator.
    pub fn record_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) {
        let _ = self.record_and_resolve_mutating_subrange(slab_id, orig_host_addr, bound_size);
    }

    /// Resolve a mutating shadow root-descriptor subrange and record it in the arena-wide bounded
    /// list (if below [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`]).
    ///
    /// Always returns the resolved [`MutatingShadowSubrange`] when the slab/offset is valid — even
    /// after the arena-wide lifetime list reaches its cap — so per-command-list tracking in
    /// `#1016` remains exact for each submitted batch.
    pub(crate) fn record_and_resolve_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) -> Option<MutatingShadowSubrange> {
        if !self.has_any() {
            return None;
        }
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let entry = state.entries.get(&slab_id)?;
        let slab_offset = orig_host_addr.checked_sub(entry.slab_host_bda)?;
        let chunk = entry.chunks.iter().find(|c| {
            slab_offset >= c.offset
                && c.offset
                    .checked_add(c.size)
                    .is_some_and(|end| slab_offset < end)
        })?;
        let chunk_buffer_id = chunk.buffer_id;
        let chunk_offset = slab_offset - chunk.offset;
        let max_len = (chunk.size - chunk_offset).min(MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        let len = bound_size.min(max_len);
        if len == 0 {
            return None;
        }
        let remaining_allocation = entry
            .slab_size
            .min(entry.total_bytes)
            .saturating_sub(slab_offset);
        let allocation_len = bound_size.min(remaining_allocation).max(len);
        let subrange = MutatingShadowSubrange {
            slab_id,
            chunk_buffer_id,
            slab_offset,
            chunk_offset,
            len,
            allocation_len,
        };
        if state.mutating_subranges.len() < MAX_RECORDED_MUTATING_SHADOW_SUBRANGES {
            let exists = state.mutating_subranges.iter().any(|r| {
                r.slab_id == slab_id
                    && r.slab_offset == slab_offset
                    && r.len == len
                    && r.allocation_len == allocation_len
            });
            if !exists {
                state.mutating_subranges.push(subrange);
            }
        }
        Some(subrange)
    }

    /// Snapshot the bounded list of admitted mutating shadow subranges (`#1016`).
    #[must_use]
    pub fn recorded_mutating_subranges(&self) -> Vec<MutatingShadowSubrange> {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.mutating_subranges.clone()
    }

    /// Retire every retained shadow chunk buffer into [`DeferredBufferReaper`] so
    /// `DeviceState::drop` destroys them under its single `wait_idle()` quiesce pass.
    pub(crate) fn retire_all_for_device_drop(&self) {
        let mut to_retire = Vec::new();
        {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return;
            }
            state.retired_for_drop = true;
            for (_, entry) in state.entries.drain() {
                for c in &entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
            }
            state.mutating_subranges.clear();
            self.has_shadows.store(false, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }
    }
}

impl Drop for ShadowArenaOwner {
    fn drop(&mut self) {
        self.retire_all_for_device_drop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;

    #[test]
    fn record_mutating_subrange_captures_remaining_allocation_len() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let reaper = Arc::new(DeferredBufferReaper::new_detached());
        let owner = ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        );

        let slab_size: u64 = 256 * 1024; // 256 KiB (> 64 KiB readback cap)
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create slab");
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        buffer_addrs.insert_uma_slab(0x4000_0000, slab_size, slab_buf);

        let cmd = host
            .create_command_list(gantry_host_api::command::CommandListKind::Compute)
            .expect("create cmd");
        host.begin_command_list(cmd).expect("begin cmd");
        owner
            .ensure_shadow_on_cmd(cmd, slab_buf)
            .expect("ensure shadow");
        host.end_command_list(cmd).expect("end cmd");

        // 1. Bound span larger than the 64 KiB readback window but within the slab:
        //    `len` caps at 64 KiB, `allocation_len` preserves the full bound span (160 KiB).
        let sub_large = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 160 * 1024)
            .expect("large subrange");
        assert_eq!(sub_large.slab_offset, 4096);
        assert_eq!(sub_large.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_large.allocation_len, 160 * 1024);
        assert!(sub_large.allocation_len >= sub_large.len);

        // 2. Bound span larger than remaining slab bytes clamps `allocation_len` to remaining slab.
        let sub_clamped = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 128 * 1024, 512 * 1024)
            .expect("clamped subrange");
        assert_eq!(sub_clamped.slab_offset, 128 * 1024);
        assert_eq!(sub_clamped.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_clamped.allocation_len, slab_size - 128 * 1024);

        // 3. Bound span smaller than 64 KiB: both `len` and `allocation_len` equal bound span.
        let sub_small = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 8192, 2048)
            .expect("small subrange");
        assert_eq!(sub_small.len, 2048);
        assert_eq!(sub_small.allocation_len, 2048);

        // 4. Same `(slab_id, slab_offset, len)` with a different `allocation_len` is kept distinct.
        let sub_diff_alloc = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 200 * 1024)
            .expect("distinct allocation_len subrange");
        assert_eq!(
            sub_diff_alloc.len,
            MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES
        );
        assert_eq!(sub_diff_alloc.allocation_len, 200 * 1024);

        let recorded = owner.recorded_mutating_subranges();
        assert_eq!(recorded.len(), 4);
        assert_eq!(recorded[0], sub_large);
        assert_eq!(recorded[1], sub_clamped);
        assert_eq!(recorded[2], sub_small);
        assert_eq!(recorded[3], sub_diff_alloc);

        host.destroy_command_list(cmd);
        host.destroy_buffer(slab_buf);
    }
}
