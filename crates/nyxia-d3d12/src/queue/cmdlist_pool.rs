//! Ticket-aware, queue-kind-aware, bounded pool of host [`CommandListId`] handles.
//!
//! Recycles retired host command lists whose GPU submission tickets have already completed
//! instead of unconditionally calling [`HostGpu::destroy_command_list`] /
//! [`HostGpu::create_command_list`] on every `ValueSyncScheduler` segment retirement,
//! `ID3D12GraphicsCommandList::Reset` segment drain, or segment split.
//!
//! Safety invariants:
//! - A pooled handle is **never** handed to an acquirer while its prior GPU submission ticket is
//!   still in flight. Acquirers perform strictly non-blocking ticket polls and fall back to
//!   [`HostGpu::create_command_list`] when no handle is ready.
//! - Handles whose queue timeline failed are destroyed rather than recycled.
//! - Handles are partitioned strictly by [`CommandListKind`]; handles whose kind was not recorded
//!   through the pool fall back to [`HostGpu::destroy_command_list`].
//! - Pool capacity is bounded per [`CommandListKind`]; overflow handles are destroyed outside the
//!   pool lock.
//! - No [`HostGpu`] method is ever invoked while holding the pool mutex.
//! - [`Drop`] destroys every remaining pooled handle via [`HostGpu::destroy_command_list`].

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::{CommandListId, GpuResult, HostGpu};

use super::completion::ScratchBufferReaper;

/// Default maximum number of pooled (ready + pending) host command lists per [`CommandListKind`].
pub(crate) const MAX_POOLED_CMDLISTS_PER_KIND: usize = 512;

/// Maximum number of live recorded `(CommandListId -> CommandListKind)` entries tracked so
/// command lists dropped directly without going through the pool can never grow this map without
/// bound.
const MAX_TRACKED_LIVE_KINDS: usize = 4096;

const KIND_COUNT: usize = 4;

#[inline]
const fn kind_index(kind: CommandListKind) -> usize {
    match kind {
        CommandListKind::Graphics => 0,
        CommandListKind::Compute => 1,
        CommandListKind::Copy => 2,
        CommandListKind::Direct => 3,
    }
}

/// GPU submission completion dependency guarding reuse of a retired [`CommandListId`].
#[derive(Clone)]
pub(crate) enum CmdlistTicket {
    /// Never submitted (or host idle already confirmed): immediately reusable.
    Ready,
    /// Submitted on one queue timeline fence.
    Single(Arc<ScratchBufferReaper>, u64),
    /// Submitted across multiple queue timeline fences.
    Multi(Vec<(Arc<ScratchBufferReaper>, u64)>),
}

impl CmdlistTicket {
    /// Build a [`CmdlistTicket`] from a command list's `scratch_retire_tickets`.
    pub(crate) fn from_retire_tickets(tickets: &[(Arc<ScratchBufferReaper>, u64)]) -> Self {
        match tickets {
            [] => Self::Ready,
            [(reaper, ticket)] => Self::Single(Arc::clone(reaper), *ticket),
            many => Self::Multi(many.to_vec()),
        }
    }

    #[inline]
    pub(crate) fn is_ready_variant(&self) -> bool {
        matches!(self, Self::Ready)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TicketStatus {
    Complete,
    InFlight,
    Failed,
}

fn check_reaper_ticket(
    reaper: &Arc<ScratchBufferReaper>,
    ticket: u64,
    cache: &mut Vec<(usize, Result<u64, ()>)>,
) -> TicketStatus {
    if ticket == 0 {
        return TicketStatus::Complete;
    }
    let key = Arc::as_ptr(reaper) as usize;
    let completed = match cache.iter().find(|(k, _)| *k == key) {
        Some(&(_, res)) => res,
        None => {
            let res = reaper.completed_ticket();
            cache.push((key, res));
            res
        }
    };
    match completed {
        Ok(done) if done >= ticket => TicketStatus::Complete,
        Ok(_) => TicketStatus::InFlight,
        Err(()) => TicketStatus::Failed,
    }
}

fn eval_ticket_status(
    ticket: &CmdlistTicket,
    cache: &mut Vec<(usize, Result<u64, ()>)>,
) -> TicketStatus {
    match ticket {
        CmdlistTicket::Ready => TicketStatus::Complete,
        CmdlistTicket::Single(reaper, t) => check_reaper_ticket(reaper, *t, cache),
        CmdlistTicket::Multi(tickets) => {
            let mut any_in_flight = false;
            for (reaper, t) in tickets {
                match check_reaper_ticket(reaper, *t, cache) {
                    TicketStatus::Complete => {}
                    TicketStatus::InFlight => any_in_flight = true,
                    TicketStatus::Failed => return TicketStatus::Failed,
                }
            }
            if any_in_flight {
                TicketStatus::InFlight
            } else {
                TicketStatus::Complete
            }
        }
    }
}

struct PendingEntry {
    id: CommandListId,
    ticket: CmdlistTicket,
}

#[derive(Default)]
struct KindBucket {
    ready: VecDeque<CommandListId>,
    pending: VecDeque<PendingEntry>,
}

impl KindBucket {
    #[inline]
    fn total_len(&self) -> usize {
        self.ready.len() + self.pending.len()
    }

    fn evict_overflow(&mut self, max_per_kind: usize, to_destroy: &mut Vec<CommandListId>) {
        while self.total_len() > max_per_kind {
            if let Some(id) = self.ready.pop_front() {
                to_destroy.push(id);
            } else if let Some(entry) = self.pending.pop_front() {
                to_destroy.push(entry.id);
            } else {
                break;
            }
        }
    }
}

struct PoolInner {
    buckets: [KindBucket; KIND_COUNT],
    live_kinds: HashMap<CommandListId, (CommandListKind, u64)>,
    live_order: VecDeque<(CommandListId, u64)>,
    next_live_gen: u64,
}

impl PoolInner {
    fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| KindBucket::default()),
            live_kinds: HashMap::new(),
            live_order: VecDeque::new(),
            next_live_gen: 1,
        }
    }

    fn track_kind(&mut self, id: CommandListId, kind: CommandListKind) {
        let live_gen = self.next_live_gen;
        self.next_live_gen = self.next_live_gen.wrapping_add(1).max(1);
        self.live_kinds.insert(id, (kind, live_gen));
        self.live_order.push_back((id, live_gen));
        while let Some(&(front_id, front_gen)) = self.live_order.front() {
            if self
                .live_kinds
                .get(&front_id)
                .is_some_and(|&(_, g)| g == front_gen)
            {
                break;
            }
            self.live_order.pop_front();
        }
        while self.live_kinds.len() > MAX_TRACKED_LIVE_KINDS {
            let Some((oldest_id, oldest_gen)) = self.live_order.pop_front() else {
                break;
            };
            if self
                .live_kinds
                .get(&oldest_id)
                .is_some_and(|&(_, g)| g == oldest_gen)
            {
                self.live_kinds.remove(&oldest_id);
            }
        }
        if self.live_order.len() > MAX_TRACKED_LIVE_KINDS.saturating_mul(2) {
            let live_kinds = &self.live_kinds;
            self.live_order.retain(|&(entry_id, entry_gen)| {
                live_kinds
                    .get(&entry_id)
                    .is_some_and(|&(_, g)| g == entry_gen)
            });
        }
    }

    fn untrack_kind(&mut self, id: CommandListId) -> Option<CommandListKind> {
        self.live_kinds.remove(&id).map(|(kind, _)| kind)
    }

    fn push_retired(
        &mut self,
        id: CommandListId,
        kind: CommandListKind,
        ticket: CmdlistTicket,
        max_per_kind: usize,
        to_destroy: &mut Vec<CommandListId>,
    ) {
        if max_per_kind == 0 {
            to_destroy.push(id);
            return;
        }
        let bucket = &mut self.buckets[kind_index(kind)];
        match ticket {
            CmdlistTicket::Ready => bucket.ready.push_back(id),
            other => bucket.pending.push_back(PendingEntry { id, ticket: other }),
        }
        bucket.evict_overflow(max_per_kind, to_destroy);
    }
}

#[derive(Clone, Copy, Debug)]
struct RegistryEntry {
    pool_id: u64,
    host_ptr: usize,
}

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);
static HOST_POOLS: OnceLock<RwLock<HashMap<usize, (u64, Weak<CommandListPool>)>>> = OnceLock::new();

fn host_pools() -> &'static RwLock<HashMap<usize, (u64, Weak<CommandListPool>)>> {
    HOST_POOLS.get_or_init(|| RwLock::new(HashMap::new()))
}

#[inline]
fn host_data_ptr(host: &dyn HostGpu) -> usize {
    (host as *const dyn HostGpu).cast::<()>() as usize
}

/// Shared ticket-aware pool of retired host command lists for one [`HostGpu`].
pub(crate) struct CommandListPool {
    host: Arc<dyn HostGpu>,
    max_per_kind: usize,
    inner: Mutex<PoolInner>,
    registry: Option<RegistryEntry>,
}

impl CommandListPool {
    /// Create a standalone pool (not registered in the host lookup table) for unit tests.
    #[cfg(test)]
    pub(crate) fn new_standalone(host: Arc<dyn HostGpu>, max_per_kind: usize) -> Self {
        Self {
            host,
            max_per_kind,
            inner: Mutex::new(PoolInner::new()),
            registry: None,
        }
    }

    fn new_registered(host: Arc<dyn HostGpu>, max_per_kind: usize, pool_id: u64) -> Self {
        let host_ptr = host_data_ptr(&*host);
        Self {
            host,
            max_per_kind,
            inner: Mutex::new(PoolInner::new()),
            registry: Some(RegistryEntry { pool_id, host_ptr }),
        }
    }

    /// Return the pool's host data pointer identity for tests and assertions.
    #[cfg(test)]
    pub(crate) fn host_ptr_matches(&self, other: &Arc<dyn HostGpu>) -> bool {
        host_data_ptr(&*self.host) == host_data_ptr(&**other)
    }

    /// Pop an already-completed pooled [`CommandListId`] of `kind` without allocating a new one.
    ///
    /// Never blocks and never returns a handle whose prior GPU submission ticket is still in
    /// flight.
    pub(crate) fn try_acquire_ready(&self, kind: CommandListKind) -> Option<CommandListId> {
        let idx = kind_index(kind);
        let (fast_hit, pending_snapshot) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let bucket = &mut inner.buckets[idx];
            if let Some(id) = bucket.ready.pop_front() {
                (Some(id), VecDeque::new())
            } else {
                (None, std::mem::take(&mut bucket.pending))
            }
        };

        let candidate = if let Some(id) = fast_hit {
            Some(id)
        } else if pending_snapshot.is_empty() {
            None
        } else {
            let mut cache: Vec<(usize, Result<u64, ()>)> = Vec::new();
            let mut chosen: Option<CommandListId> = None;
            let mut still_pending: Vec<PendingEntry> = Vec::new();
            let mut newly_ready: Vec<CommandListId> = Vec::new();
            let mut failed_destroy: Vec<CommandListId> = Vec::new();

            for entry in pending_snapshot {
                match eval_ticket_status(&entry.ticket, &mut cache) {
                    TicketStatus::Complete => {
                        if chosen.is_none() {
                            chosen = Some(entry.id);
                        } else {
                            newly_ready.push(entry.id);
                        }
                    }
                    TicketStatus::InFlight => still_pending.push(entry),
                    TicketStatus::Failed => failed_destroy.push(entry.id),
                }
            }

            if !still_pending.is_empty() || !newly_ready.is_empty() {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                let bucket = &mut inner.buckets[idx];
                for id in newly_ready {
                    bucket.ready.push_back(id);
                }
                for entry in still_pending {
                    bucket.pending.push_back(entry);
                }
                bucket.evict_overflow(self.max_per_kind, &mut failed_destroy);
            }

            for id in failed_destroy {
                self.host.destroy_command_list(id);
            }
            chosen
        };

        let id = candidate?;
        if self.host.reset_command_list(id).is_err() {
            self.host.destroy_command_list(id);
            return None;
        }
        Some(id)
    }

    /// Acquire a closed [`CommandListId`] of `kind` if a completed handle is already pooled,
    /// tracking `(id, kind)` in the bounded live-kind map. Returns `None` without allocating.
    pub(crate) fn try_acquire_recorded_ready(
        &self,
        kind: CommandListKind,
    ) -> Option<CommandListId> {
        let id = self.try_acquire_ready(kind)?;
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.track_kind(id, kind);
        Some(id)
    }

    /// Acquire a closed [`CommandListId`] of `kind`, reusing a completed pooled handle when
    /// available and falling back to [`HostGpu::create_command_list`] otherwise.
    ///
    /// Tracks `(id, kind)` in the bounded live-kind map so `ValueSyncScheduler` can recycle
    /// directly transferred recorded segments without knowing their kind out of band.
    pub(crate) fn acquire_recorded(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = match self.try_acquire_ready(kind) {
            Some(id) => id,
            None => self.host.create_command_list(kind)?,
        };
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.track_kind(id, kind);
        Ok(id)
    }

    /// Check non-blockingly whether `ticket` is already confirmed complete.
    pub(crate) fn is_ticket_complete_now(&self, ticket: &CmdlistTicket) -> bool {
        let mut cache = Vec::new();
        eval_ticket_status(ticket, &mut cache) == TicketStatus::Complete
    }

    /// Remove `id` from the live-kind tracker (used when a newly acquired handle fails
    /// `begin_command_list` and is destroyed instead of recycled).
    pub(crate) fn untrack(&self, id: CommandListId) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.untrack_kind(id);
    }

    /// Return a handle of known `kind` to the pool gated by `ticket`.
    ///
    /// Evicted overflow handles are destroyed outside the pool lock.
    pub(crate) fn retire(&self, id: CommandListId, kind: CommandListKind, ticket: CmdlistTicket) {
        let mut to_destroy = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.untrack_kind(id);
            inner.push_retired(id, kind, ticket, self.max_per_kind, &mut to_destroy);
        }
        for evicted in to_destroy {
            self.host.destroy_command_list(evicted);
        }
    }

    /// Return a handle whose [`CommandListKind`] was tracked by [`Self::acquire_recorded`].
    ///
    /// Falls back to [`HostGpu::destroy_command_list`] if `id` is not tracked (for example,
    /// one-shot replay segments created outside the pool or entries evicted from the bounded
    /// tracker).
    pub(crate) fn retire_if_tracked(&self, id: CommandListId, ticket: CmdlistTicket) {
        let mut to_destroy = Vec::new();
        let tracked = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(kind) = inner.untrack_kind(id) {
                inner.push_retired(id, kind, ticket, self.max_per_kind, &mut to_destroy);
                true
            } else {
                false
            }
        };
        if !tracked {
            self.host.destroy_command_list(id);
            return;
        }
        for evicted in to_destroy {
            self.host.destroy_command_list(evicted);
        }
    }

    /// Snapshot `(ready, pending)` counts for `kind` (unit tests).
    #[cfg(test)]
    pub(crate) fn counts_for_kind(&self, kind: CommandListKind) -> (usize, usize) {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let bucket = &inner.buckets[kind_index(kind)];
        (bucket.ready.len(), bucket.pending.len())
    }

    /// Total number of tracked live-kind entries (unit tests).
    #[cfg(test)]
    pub(crate) fn tracked_live_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .live_kinds
            .len()
    }
}

impl Drop for CommandListPool {
    fn drop(&mut self) {
        if let Some(reg) = self.registry {
            let mut map = host_pools().write().unwrap_or_else(|p| p.into_inner());
            if map
                .get(&reg.host_ptr)
                .is_some_and(|&(id, _)| id == reg.pool_id)
            {
                map.remove(&reg.host_ptr);
            }
        }
        let mut to_destroy = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            for bucket in &mut inner.buckets {
                to_destroy.extend(bucket.ready.drain(..));
                to_destroy.extend(bucket.pending.drain(..).map(|e| e.id));
            }
            inner.live_kinds.clear();
            inner.live_order.clear();
        }
        for id in to_destroy {
            self.host.destroy_command_list(id);
        }
    }
}

/// Return the shared [`CommandListPool`] registered for `host`, creating and registering one if
/// none is currently alive.
pub(crate) fn get_or_create_cmdlist_pool(host: &Arc<dyn HostGpu>) -> Arc<CommandListPool> {
    let key = host_data_ptr(&**host);
    {
        let map = host_pools().read().unwrap_or_else(|p| p.into_inner());
        if let Some((_, weak)) = map.get(&key)
            && let Some(pool) = weak.upgrade()
        {
            return pool;
        }
    }
    let mut map = host_pools().write().unwrap_or_else(|p| p.into_inner());
    if let Some((_, weak)) = map.get(&key)
        && let Some(pool) = weak.upgrade()
    {
        return pool;
    }
    let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
    let pool = Arc::new(CommandListPool::new_registered(
        Arc::clone(host),
        MAX_POOLED_CMDLISTS_PER_KIND,
        pool_id,
    ));
    map.insert(key, (pool_id, Arc::downgrade(&pool)));
    pool
}

/// Look up the live [`CommandListPool`] registered for `host`, if any.
pub(crate) fn lookup_cmdlist_pool(host: &dyn HostGpu) -> Option<Arc<CommandListPool>> {
    let key = host_data_ptr(host);
    let map = host_pools().read().unwrap_or_else(|p| p.into_inner());
    map.get(&key).and_then(|(_, weak)| weak.upgrade())
}

/// Acquire a closed [`CommandListId`] of `kind` from `host`'s pool when registered, or directly
/// from `host.create_command_list(kind)` otherwise.
pub(crate) fn acquire_pooled_command_list(
    host: &dyn HostGpu,
    kind: CommandListKind,
) -> GpuResult<CommandListId> {
    if let Some(pool) = lookup_cmdlist_pool(host) {
        pool.acquire_recorded(kind)
    } else {
        host.create_command_list(kind)
    }
}

/// Untrack and destroy a newly acquired handle whose `begin_command_list` failed.
pub(crate) fn destroy_failed_command_list(host: &dyn HostGpu, id: CommandListId) {
    if let Some(pool) = lookup_cmdlist_pool(host) {
        pool.untrack(id);
    }
    host.destroy_command_list(id);
}

/// Retire a known-kind segment handle to `host`'s pool when registered, or destroy it directly.
pub(crate) fn retire_pooled_command_list(
    host: &dyn HostGpu,
    id: CommandListId,
    kind: CommandListKind,
    ticket: CmdlistTicket,
) {
    if let Some(pool) = lookup_cmdlist_pool(host) {
        pool.retire(id, kind, ticket);
    } else {
        host.destroy_command_list(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, DescriptorTable, DispatchArgs, DrawArgs,
        DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{BufferDesc, MappedRange, TextureDesc, TextureViewDesc};
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GraphicsPipelineId,
        QueryHeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::collections::HashSet;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    /// `MockHost` wrapper tracking command-list create/destroy/live counts and allowing tests to
    /// hold a timeline fence below a submitted ticket until explicitly completed.
    struct CountingHost {
        inner: MockHost,
        created: AtomicUsize,
        destroyed: AtomicUsize,
        live_ids: Mutex<HashSet<CommandListId>>,
        gated_fences: Mutex<HashMap<FenceId, u64>>,
    }

    impl CountingHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                created: AtomicUsize::new(0),
                destroyed: AtomicUsize::new(0),
                live_ids: Mutex::new(HashSet::new()),
                gated_fences: Mutex::new(HashMap::new()),
            }
        }

        fn created_count(&self) -> usize {
            self.created.load(Ordering::Acquire)
        }

        fn destroyed_count(&self) -> usize {
            self.destroyed.load(Ordering::Acquire)
        }

        fn live_count(&self) -> usize {
            self.live_ids.lock().unwrap().len()
        }

        fn set_fence_completed_value(&self, fence: FenceId, completed: u64) {
            self.gated_fences.lock().unwrap().insert(fence, completed);
        }

        fn clear_fence_gate(&self, fence: FenceId) {
            self.gated_fences.lock().unwrap().remove(&fence);
        }
    }

    impl HostGpu for CountingHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<u64> {
            self.inner.buffer_address(buffer)
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            let id = self.inner.create_command_list(kind)?;
            self.created.fetch_add(1, Ordering::AcqRel);
            self.live_ids.lock().unwrap().insert(id);
            Ok(id)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            if self.live_ids.lock().unwrap().remove(&list) {
                self.destroyed.fetch_add(1, Ordering::AcqRel);
            }
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.gated_fences.lock().unwrap().remove(&fence);
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            if let Some(&val) = self.gated_fences.lock().unwrap().get(&fence) {
                return Ok(val);
            }
            self.inner.fence_value(fence)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            if let Some(&val) = self.gated_fences.lock().unwrap().get(&fence) {
                return if val >= value {
                    Ok(())
                } else {
                    Err(GpuError::Timeout)
                };
            }
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn destroy_query_heap(&self, _heap: QueryHeapId) {}
    }

    #[test]
    fn pool_reuses_ready_handles_per_queue_kind_and_destroys_on_drop() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 8);

        let gfx = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
        let cmp = pool.acquire_recorded(CommandListKind::Compute).unwrap();
        assert_eq!(host.created_count(), 2);

        pool.retire(gfx, CommandListKind::Graphics, CmdlistTicket::Ready);
        pool.retire(cmp, CommandListKind::Compute, CmdlistTicket::Ready);
        assert_eq!(pool.counts_for_kind(CommandListKind::Graphics), (1, 0));
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (1, 0));
        assert_eq!(pool.counts_for_kind(CommandListKind::Copy), (0, 0));

        // Copy must not reuse a Graphics or Compute handle.
        let cpy = pool.acquire_recorded(CommandListKind::Copy).unwrap();
        assert_ne!(cpy, gfx);
        assert_ne!(cpy, cmp);
        assert_eq!(host.created_count(), 3);

        // Graphics and Compute recycle their exact handles without creating new ones.
        let gfx2 = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
        let cmp2 = pool.acquire_recorded(CommandListKind::Compute).unwrap();
        assert_eq!(gfx2, gfx);
        assert_eq!(cmp2, cmp);
        assert_eq!(host.created_count(), 3);

        pool.retire(gfx2, CommandListKind::Graphics, CmdlistTicket::Ready);
        pool.retire(cmp2, CommandListKind::Compute, CmdlistTicket::Ready);
        pool.retire(cpy, CommandListKind::Copy, CmdlistTicket::Ready);
        assert_eq!(host.live_count(), 3);

        drop(pool);
        assert_eq!(host.destroyed_count(), 3);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn pool_never_recycles_in_flight_ticket_until_complete() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let fence = host.create_fence(0).unwrap();
        host.set_fence_completed_value(fence, 0);
        let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 8);

        let id1 = pool.acquire_recorded(CommandListKind::Compute).unwrap();
        pool.retire(
            id1,
            CommandListKind::Compute,
            CmdlistTicket::Single(Arc::clone(&reaper), 5),
        );
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (0, 1));

        // While ticket 5 is incomplete, acquiring must NOT reuse id1 and must fall back cleanly.
        let id2 = pool.acquire_recorded(CommandListKind::Compute).unwrap();
        assert_ne!(id2, id1);
        assert_eq!(host.created_count(), 2);
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (0, 1));

        // Advancing to 4 is still incomplete.
        host.set_fence_completed_value(fence, 4);
        assert!(pool.try_acquire_ready(CommandListKind::Compute).is_none());

        // Advancing to 5 completes the ticket so id1 is immediately reusable.
        host.set_fence_completed_value(fence, 5);
        let id3 = pool.acquire_recorded(CommandListKind::Compute).unwrap();
        assert_eq!(id3, id1);
        assert_eq!(host.created_count(), 2);

        pool.retire(id2, CommandListKind::Compute, CmdlistTicket::Ready);
        pool.retire(id3, CommandListKind::Compute, CmdlistTicket::Ready);
        drop(pool);
        host.clear_fence_gate(fence);
        reaper.drain_clean_for_test(5);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn pool_handles_multi_queue_tickets_and_destroys_failed_ticket_handles() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let fence_a = host.create_fence(0).unwrap();
        let fence_b = host.create_fence(0).unwrap();
        host.set_fence_completed_value(fence_a, 1);
        host.set_fence_completed_value(fence_b, 0);
        let reaper_a = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence_a));
        let reaper_b = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence_b));
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 8);

        let multi = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
        pool.retire(
            multi,
            CommandListKind::Graphics,
            CmdlistTicket::Multi(vec![(Arc::clone(&reaper_a), 1), (Arc::clone(&reaper_b), 2)]),
        );
        // Only queue A is complete: must not reuse yet.
        assert!(pool.try_acquire_ready(CommandListKind::Graphics).is_none());

        host.set_fence_completed_value(fence_b, 2);
        assert_eq!(
            pool.try_acquire_ready(CommandListKind::Graphics),
            Some(multi)
        );

        // Failed queue timeline must destroy rather than recycle.
        let doomed = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
        reaper_a.mark_failed_for_test();
        pool.retire(
            doomed,
            CommandListKind::Graphics,
            CmdlistTicket::Single(Arc::clone(&reaper_a), 1),
        );
        assert!(pool.try_acquire_ready(CommandListKind::Graphics).is_none());
        assert_eq!(host.destroyed_count(), 1);

        pool.retire(multi, CommandListKind::Graphics, CmdlistTicket::Ready);
        drop(pool);
        host.clear_fence_gate(fence_b);
        reaper_b.drain_clean_for_test(2);
        host.clear_fence_gate(fence_a);
        host.destroy_fence(fence_a);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn pool_enforces_bounded_capacity_and_evicts_overflow() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 4);

        let ids: Vec<CommandListId> = (0..10)
            .map(|_| pool.acquire_recorded(CommandListKind::Graphics).unwrap())
            .collect();
        assert_eq!(host.created_count(), 10);

        for id in ids {
            pool.retire(id, CommandListKind::Graphics, CmdlistTicket::Ready);
        }
        assert_eq!(pool.counts_for_kind(CommandListKind::Graphics), (4, 0));
        assert_eq!(host.destroyed_count(), 6);
        assert_eq!(host.live_count(), 4);

        drop(pool);
        assert_eq!(host.destroyed_count(), 10);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn default_pool_retains_above_64_up_to_cap_and_evicts_overflow() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let pool =
            CommandListPool::new_standalone(Arc::clone(&host_dyn), MAX_POOLED_CMDLISTS_PER_KIND);

        let extra = 5;
        let total = MAX_POOLED_CMDLISTS_PER_KIND + extra;
        assert!(MAX_POOLED_CMDLISTS_PER_KIND > 64);
        let ids: Vec<CommandListId> = (0..total)
            .map(|_| pool.acquire_recorded(CommandListKind::Graphics).unwrap())
            .collect();
        assert_eq!(host.created_count(), total);

        for &id in &ids[..MAX_POOLED_CMDLISTS_PER_KIND] {
            pool.retire(id, CommandListKind::Graphics, CmdlistTicket::Ready);
        }
        assert_eq!(
            pool.counts_for_kind(CommandListKind::Graphics),
            (MAX_POOLED_CMDLISTS_PER_KIND, 0)
        );
        assert_eq!(host.destroyed_count(), 0);

        for &id in &ids[MAX_POOLED_CMDLISTS_PER_KIND..] {
            pool.retire(id, CommandListKind::Graphics, CmdlistTicket::Ready);
        }
        assert_eq!(
            pool.counts_for_kind(CommandListKind::Graphics),
            (MAX_POOLED_CMDLISTS_PER_KIND, 0)
        );
        assert_eq!(host.destroyed_count(), extra);
        assert_eq!(host.live_count(), MAX_POOLED_CMDLISTS_PER_KIND);

        drop(pool);
        assert_eq!(host.destroyed_count(), total);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn live_kind_tracker_keeps_active_handles_across_churn_and_bounds_leaks() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 8);

        // Keep one handle live across > MAX_TRACKED_LIVE_KINDS acquire/retire cycles reusing a
        // second pooled handle. Neither stale `live_order` entries nor compaction may evict the
        // live handles or trigger unexpected destroys.
        let long_lived = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
        for _ in 0..(MAX_TRACKED_LIVE_KINDS + 100) {
            let churn = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
            pool.retire_if_tracked(churn, CmdlistTicket::Ready);
        }
        assert_eq!(host.created_count(), 2);
        assert_eq!(host.destroyed_count(), 0);
        assert_eq!(pool.tracked_live_len(), 1);
        assert!(
            pool.inner.lock().unwrap().live_order.len() <= MAX_TRACKED_LIVE_KINDS.saturating_mul(2)
        );
        pool.retire_if_tracked(long_lived, CmdlistTicket::Ready);
        assert_eq!(host.destroyed_count(), 0);
        assert_eq!(pool.tracked_live_len(), 0);
        assert_eq!(pool.counts_for_kind(CommandListKind::Graphics), (2, 0));

        // Leaked (never-retired) handles past MAX_TRACKED_LIVE_KINDS stay strictly bounded: the
        // oldest leaked entries are evicted from `live_kinds` and destroyed on retire_if_tracked.
        let leak_count = MAX_TRACKED_LIVE_KINDS + 10;
        let leaked: Vec<CommandListId> = (0..leak_count)
            .map(|_| pool.acquire_recorded(CommandListKind::Compute).unwrap())
            .collect();
        assert_eq!(pool.tracked_live_len(), MAX_TRACKED_LIVE_KINDS);
        // The oldest 10 leaked handles were evicted from `live_kinds`.
        for &id in &leaked[..10] {
            pool.retire_if_tracked(id, CmdlistTicket::Ready);
        }
        assert_eq!(host.destroyed_count(), 10);
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (0, 0));
        // Clean up the remaining tracked Compute handles (8 retained in pool, rest overflow-destroyed).
        for &id in &leaked[10..] {
            pool.retire_if_tracked(id, CmdlistTicket::Ready);
        }
        assert_eq!(pool.tracked_live_len(), 0);
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (8, 0));

        drop(pool);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn pool_destroys_untracked_handles_instead_of_guessing_kind() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 8);

        let untracked = host.create_command_list(CommandListKind::Compute).unwrap();
        pool.retire_if_tracked(untracked, CmdlistTicket::Ready);
        assert_eq!(host.destroyed_count(), 1);
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (0, 0));

        let tracked = pool.acquire_recorded(CommandListKind::Compute).unwrap();
        assert_eq!(pool.tracked_live_len(), 1);
        pool.retire_if_tracked(tracked, CmdlistTicket::Ready);
        assert_eq!(pool.tracked_live_len(), 0);
        assert_eq!(pool.counts_for_kind(CommandListKind::Compute), (1, 0));

        drop(pool);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn value_sync_and_reset_segment_churn_reuse_pooled_command_lists() {
        use crate::com::ComPtr;
        use crate::device::create_device;
        use crate::queue::new_command_queue_for_device;
        use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let dev = create_device(Arc::clone(&host_dyn));
        assert!(dev.state.cmdlist_pool.host_ptr_matches(&host_dyn));

        let q = new_command_queue_for_device(
            Arc::clone(&host_dyn),
            Arc::clone(&dev.state.upload_tracker),
            Arc::clone(&dev.state.descriptors),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            },
            dev.state.device_origin,
            Some(Arc::clone(&dev.state.uma_importer)),
            Some(Arc::clone(&dev.state.buffer_addrs)),
            dev.state.virtual_allocation_query.clone(),
        );
        unsafe {
            (*q.as_ptr())
                .state
                .set_value_sync_scheduler(Arc::clone(&dev.state.value_sync_scheduler));
        }

        // Create one command list, force segment splits + Reset churn, and verify create count
        // stays strictly bounded instead of growing linearly with iteration count.
        let mut cl_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut cl_ptr,
            )
        };
        assert_eq!(hr, crate::com::S_OK);
        let cl = unsafe {
            ComPtr::<crate::cmdlist::ID3D12GraphicsCommandList>::from_raw_owned(cl_ptr.cast())
        };

        // Run 40 close/submit/reset cycles with an extra split segment each iteration.
        for _ in 0..40 {
            cl.state.ensure_empty_graphics_segment_for_test();
            // Switch to compute segment to force a split on the DIRECT list.
            unsafe {
                let vtbl = cl.vtbl;
                assert_eq!(((*vtbl).close)(cl.as_void_ptr()), crate::com::S_OK);
                let lists = [cl.as_void_ptr()];
                ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, lists.as_ptr());
                assert_eq!(
                    ((*vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()),
                    crate::com::S_OK
                );
            }
        }
        // Trigger a direct value-sync segment split path via scheduler retire.
        let pool = Arc::clone(&dev.state.cmdlist_pool);
        for _ in 0..30 {
            let seg = pool.acquire_recorded(CommandListKind::Graphics).unwrap();
            pool.retire_if_tracked(seg, CmdlistTicket::Ready);
        }
        let created_after_churn = host.created_count();
        assert!(
            created_after_churn <= 8,
            "expected bounded command list creations across churn, got {created_after_churn}"
        );

        // Drop the pool clone before checking for zero leaked host command lists.
        drop(pool);
        drop(cl);
        drop(q);
        drop(dev);
        assert_eq!(
            host.live_count(),
            0,
            "expected zero leaked command lists after device/queue/cmdlist drop"
        );
        // Verify `Duration` is usable without warnings.
        let _ = Duration::ZERO;
    }

    #[test]
    fn reset_recycles_unsubmitted_split_segments_and_destroys_unticketed_submitted_splits() {
        use crate::com::ComPtr;
        use crate::device::create_device;
        use crate::queue::new_command_queue_for_device;
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_QUEUE_DESC,
        };

        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let dev = create_device(Arc::clone(&host_dyn));
        let q = new_command_queue_for_device(
            Arc::clone(&host_dyn),
            Arc::clone(&dev.state.upload_tracker),
            Arc::clone(&dev.state.descriptors),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            },
            dev.state.device_origin,
            Some(Arc::clone(&dev.state.uma_importer)),
            Some(Arc::clone(&dev.state.buffer_addrs)),
            dev.state.virtual_allocation_query.clone(),
        );
        unsafe {
            (*q.as_ptr())
                .state
                .set_value_sync_scheduler(Arc::clone(&dev.state.value_sync_scheduler));
        }

        // A COMPUTE list starts with a Compute segment; calling `ensure_empty_graphics_segment_for_test`
        // forces a real segment split onto a Graphics segment.
        let mut cl_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut cl_ptr,
            )
        };
        assert_eq!(hr, crate::com::S_OK);
        let cl = unsafe {
            ComPtr::<crate::cmdlist::ID3D12GraphicsCommandList>::from_raw_owned(cl_ptr.cast())
        };

        // 40 unsubmitted split + Reset cycles must reuse the exact same Compute + Graphics handles.
        for _ in 0..40 {
            cl.state.ensure_empty_graphics_segment_for_test();
            assert_eq!(cl.state.segment_ids_for_test().len(), 2);
            unsafe {
                let vtbl = cl.vtbl;
                assert_eq!(((*vtbl).close)(cl.as_void_ptr()), crate::com::S_OK);
                assert_eq!(
                    ((*vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()),
                    crate::com::S_OK
                );
            }
        }
        assert_eq!(
            host.created_count(),
            2,
            "expected Reset + split churn to create only 2 host command lists (1 Compute + 1 Graphics)"
        );

        // When submitted without scratch tickets, Reset must NOT recycle the extra Graphics
        // segment as Ready because no exact covering ticket is stored on the command list.
        let destroyed_before_submit_reset = host.destroyed_count();
        cl.state.ensure_empty_graphics_segment_for_test();
        unsafe {
            let vtbl = cl.vtbl;
            assert_eq!(((*vtbl).close)(cl.as_void_ptr()), crate::com::S_OK);
            let lists = [cl.as_void_ptr()];
            ((*q.vtbl).execute_command_lists)(q.as_void_ptr(), 1, lists.as_ptr());
            assert_eq!(
                ((*vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()),
                crate::com::S_OK
            );
        }
        assert_eq!(
            host.destroyed_count(),
            destroyed_before_submit_reset + 1,
            "un-ticketed submitted split segment must be destroyed safely instead of recycled as Ready"
        );
        assert_eq!(
            dev.state
                .cmdlist_pool
                .counts_for_kind(CommandListKind::Graphics),
            (0, 0)
        );

        drop(cl);
        drop(q);
        drop(dev);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn value_sync_scheduler_holds_in_flight_taken_segment_until_ticket_completes() {
        use crate::device::create_device;
        use crate::queue::new_command_queue_for_device;
        use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let dev = create_device(Arc::clone(&host_dyn));
        let q = new_command_queue_for_device(
            Arc::clone(&host_dyn),
            Arc::clone(&dev.state.upload_tracker),
            Arc::clone(&dev.state.descriptors),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            },
            dev.state.device_origin,
            Some(Arc::clone(&dev.state.uma_importer)),
            Some(Arc::clone(&dev.state.buffer_addrs)),
            dev.state.virtual_allocation_query.clone(),
        );
        unsafe {
            (*q.as_ptr())
                .state
                .set_value_sync_scheduler(Arc::clone(&dev.state.value_sync_scheduler));
        }

        let ctx = q.state.queue_submit_ctx();
        let sched = Arc::clone(&dev.state.value_sync_scheduler);
        let make_shared = || {
            Arc::new(super::super::value_sync::SharedListSubmissionMeta {
                va_uploads: Mutex::new(Vec::new()),
                replay_epoch: Mutex::new(None),
                recording_epoch: Mutex::new(None),
                submit_sync_epoch: Mutex::new(None),
                _retained_handles: Default::default(),
                shadow_arena: None,
                is_shadow_mode: false,
                referenced_shadow_heaps: Arc::new(Vec::new()),
                xbox_texture_transitions: Vec::new(),
                texture_state_transitions: Vec::new(),
                pending_rbs: Mutex::new(Vec::new()),
                pending_uma_copies: Mutex::new(Vec::new()),
                pending_query_resolves: Mutex::new(Vec::new()),
                host: Arc::clone(&host_dyn),
                cl_for_epoch_and_scratch: None,
                has_scratch: false,
                submitted_reset_gen: 0,
                last_submitted_ticket: Mutex::new(None),
                deferred_released: std::sync::atomic::AtomicBool::new(false),
                frame_inspect: Mutex::new(None),
                remaining_segments: std::sync::atomic::AtomicUsize::new(1),
            })
        };

        // Submit segment 1 so the queue initializes its timeline fence.
        let seg1 = ctx
            .cmdlist_pool
            .acquire_recorded(CommandListKind::Graphics)
            .unwrap();
        host.begin_command_list(seg1).unwrap();
        host.end_command_list(seg1).unwrap();
        sched.enqueue_segments(
            ctx.queue_id,
            vec![super::super::value_sync::DeferredSegment {
                queue_ctx: ctx.clone(),
                cmd_id: Some(seg1),
                value_waits: Vec::new(),
                bop_writes: Vec::new(),
                dispatch_count: 0,
                split_compute: false,
                pinner: None,
                va_query: None,
                scheduler_weak: Some(Arc::downgrade(&sched)),
                shared: make_shared(),
            }],
        );
        sched.drain_ready();
        let fence = ctx
            .timeline
            .lock()
            .unwrap()
            .as_ref()
            .expect("timeline initialized")
            .reaper
            .fence();

        // Gate the timeline fence at 0 so ticket 1 remains in flight.
        host.set_fence_completed_value(fence, 0);
        let seg2 = ctx
            .cmdlist_pool
            .acquire_recorded(CommandListKind::Graphics)
            .unwrap();
        assert_ne!(
            seg2, seg1,
            "in-flight seg1 must not be recycled while fence < ticket"
        );
        assert_eq!(host.created_count(), 2);

        // Once the fence reaches ticket 1, seg1 becomes reusable without creating a third handle.
        host.set_fence_completed_value(fence, 1);
        let seg3 = ctx
            .cmdlist_pool
            .acquire_recorded(CommandListKind::Graphics)
            .unwrap();
        assert_eq!(
            seg3, seg1,
            "completed seg1 should be recycled once fence >= ticket"
        );
        assert_eq!(host.created_count(), 2);

        ctx.cmdlist_pool
            .retire_if_tracked(seg2, CmdlistTicket::Ready);
        ctx.cmdlist_pool
            .retire_if_tracked(seg3, CmdlistTicket::Ready);
        host.clear_fence_gate(fence);
        drop(ctx);
        drop(q);
        drop(dev);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn pool_handles_zero_capacity_without_retaining_handles() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let pool = CommandListPool::new_standalone(Arc::clone(&host_dyn), 0);

        let id = pool.acquire_recorded(CommandListKind::Copy).unwrap();
        pool.retire(id, CommandListKind::Copy, CmdlistTicket::Ready);
        assert_eq!(pool.counts_for_kind(CommandListKind::Copy), (0, 0));
        assert_eq!(host.destroyed_count(), 1);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn value_sync_scheduler_recycles_taken_segments_after_ticket_completes() {
        use crate::device::create_device;
        use crate::queue::new_command_queue_for_device;
        use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let dev = create_device(Arc::clone(&host_dyn));
        let q = new_command_queue_for_device(
            Arc::clone(&host_dyn),
            Arc::clone(&dev.state.upload_tracker),
            Arc::clone(&dev.state.descriptors),
            D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            },
            dev.state.device_origin,
            Some(Arc::clone(&dev.state.uma_importer)),
            Some(Arc::clone(&dev.state.buffer_addrs)),
            dev.state.virtual_allocation_query.clone(),
        );
        unsafe {
            (*q.as_ptr())
                .state
                .set_value_sync_scheduler(Arc::clone(&dev.state.value_sync_scheduler));
        }

        let ctx = q.state.queue_submit_ctx();
        let sched = Arc::clone(&dev.state.value_sync_scheduler);

        // Submit 20 deferred segments sequentially through `ValueSyncScheduler`; `MockHost`
        // completes each fence immediately so the pool should recycle a single host command list.
        for _ in 0..20 {
            let cmd_id = ctx
                .cmdlist_pool
                .acquire_recorded(CommandListKind::Graphics)
                .unwrap();
            host.begin_command_list(cmd_id).unwrap();
            host.end_command_list(cmd_id).unwrap();
            let shared = Arc::new(super::super::value_sync::SharedListSubmissionMeta {
                va_uploads: Mutex::new(Vec::new()),
                replay_epoch: Mutex::new(None),
                recording_epoch: Mutex::new(None),
                submit_sync_epoch: Mutex::new(None),
                _retained_handles: Default::default(),
                shadow_arena: None,
                is_shadow_mode: false,
                referenced_shadow_heaps: Arc::new(Vec::new()),
                xbox_texture_transitions: Vec::new(),
                texture_state_transitions: Vec::new(),
                pending_rbs: Mutex::new(Vec::new()),
                pending_uma_copies: Mutex::new(Vec::new()),
                pending_query_resolves: Mutex::new(Vec::new()),
                host: Arc::clone(&host_dyn),
                cl_for_epoch_and_scratch: None,
                has_scratch: false,
                submitted_reset_gen: 0,
                last_submitted_ticket: Mutex::new(None),
                deferred_released: std::sync::atomic::AtomicBool::new(false),
                frame_inspect: Mutex::new(None),
                remaining_segments: std::sync::atomic::AtomicUsize::new(1),
            });
            sched.enqueue_segments(
                ctx.queue_id,
                vec![super::super::value_sync::DeferredSegment {
                    queue_ctx: ctx.clone(),
                    cmd_id: Some(cmd_id),
                    value_waits: Vec::new(),
                    bop_writes: Vec::new(),
                    dispatch_count: 0,
                    split_compute: false,
                    pinner: None,
                    va_query: None,
                    scheduler_weak: Some(Arc::downgrade(&sched)),
                    shared,
                }],
            );
            sched.drain_ready();
        }
        assert_eq!(
            host.created_count(),
            1,
            "expected ValueSyncScheduler to recycle the single pooled command list"
        );
        drop(ctx);
        drop(q);
        drop(dev);
        assert_eq!(host.live_count(), 0);
        let _ = D3D12_COMMAND_LIST_TYPE_DIRECT;
    }
}
