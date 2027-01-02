//! Shared timeline-fence staging buffer pool and asynchronous reaper for Xbox texture uploads.

use crate::frame_cost;
use crate::mem_ledger::BaselineCounters;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::{CommandListKind, SubmitDesc};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu};

/// Maximum number of reusable completed staging buffers retained in [`XboxTextureStagingReaper`].
pub(crate) const MAX_POOLED_STAGING_BUFFERS: usize = 16;

/// Maximum cumulative byte capacity of reusable completed staging buffers retained in
/// [`XboxTextureStagingReaper`] (128 MiB).
pub(crate) const MAX_POOLED_STAGING_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum ratio of pooled staging buffer capacity to requested bytes before allocating fresh.
pub(crate) const STAGING_REUSE_MAX_FACTOR: u64 = 4;

/// Threshold above which fresh staging allocations round up to [`STAGING_LARGE_ROUND_STEP`]
/// instead of the next power of two, avoiding excessive headroom on multi-16 MiB chunks.
const STAGING_POW2_ROUND_LIMIT: u64 = 16 * 1024 * 1024;

/// Alignment step for large staging allocations between [`STAGING_POW2_ROUND_LIMIT`] and
/// [`MAX_POOLED_STAGING_BYTES`].
const STAGING_LARGE_ROUND_STEP: u64 = 1024 * 1024;

/// Maximum number of completed upload command lists retained per [`CommandListKind`] in
/// [`XboxTextureStagingReaper`].
pub(crate) const MAX_POOLED_CMDLISTS_PER_KIND: usize = 64;

/// Maximum number of reusable host `Vec<u8>` snapshot buffers retained for detiled texture uploads.
pub(crate) const MAX_POOLED_SNAPSHOT_BUFFERS: usize = 8;

/// Maximum cumulative byte capacity of reusable host `Vec<u8>` snapshot buffers (32 MiB).
pub(crate) const MAX_POOLED_SNAPSHOT_BYTES: usize = 32 * 1024 * 1024;

/// Minimum buffer size eligible for snapshot buffer pooling so tiny mip tails never evict
/// multi-MiB upload buffers from the bounded pool.
pub(crate) const MIN_POOLED_SNAPSHOT_BYTES: usize = 64 * 1024;

/// Number of [`CommandListKind`] buckets (`Graphics`, `Compute`, `Copy`, `Direct`).
const CMDLIST_KIND_COUNT: usize = 4;

#[inline]
const fn cmdlist_kind_index(kind: CommandListKind) -> usize {
    match kind {
        CommandListKind::Graphics => 0,
        CommandListKind::Compute => 1,
        CommandListKind::Copy => 2,
        CommandListKind::Direct => 3,
    }
}

/// Threshold below which fresh staging allocations keep their exact requested byte size.
const STAGING_SIZE_CLASS_MIN: u64 = 64 * 1024;

/// Round a fresh staging allocation up to a reusable size class while keeping exact sizes for tiny
/// (`< STAGING_SIZE_CLASS_MIN`) or oversized (`> MAX_POOLED_STAGING_BYTES`) buffers.
#[inline]
fn staging_alloc_size(needed: u64) -> u64 {
    if needed < STAGING_SIZE_CLASS_MIN || needed > MAX_POOLED_STAGING_BYTES {
        return needed;
    }
    if needed <= STAGING_POW2_ROUND_LIMIT {
        needed
            .checked_next_power_of_two()
            .filter(|&sz| sz <= MAX_POOLED_STAGING_BYTES)
            .unwrap_or(needed)
    } else {
        needed
            .checked_next_multiple_of(STAGING_LARGE_ROUND_STEP)
            .filter(|&sz| sz <= MAX_POOLED_STAGING_BYTES)
            .unwrap_or(needed)
    }
}

/// Maximum number of in-flight staging buffers allowed in [`XboxTextureStagingReaper`] before
/// applying timeline-fence backpressure.
pub(crate) const MAX_INFLIGHT_STAGING_BUFFERS: usize = 64;

/// Maximum cumulative byte capacity of in-flight staging buffers allowed in
/// [`XboxTextureStagingReaper`] before applying timeline-fence backpressure (256 MiB).
pub(crate) const MAX_INFLIGHT_STAGING_BYTES: u64 = 256 * 1024 * 1024;

/// Target staging buffer chunk size for batched `UploadTracker::flush_all_mapped` texture
/// uploads (32 MiB). Textures whose staging footprint exceeds this size flush in their own chunk.
pub(crate) const BATCH_STAGING_CHUNK_BYTES: u64 = 32 * 1024 * 1024;
/// How long no staging buffer is taken before the pool is released.
pub(crate) const POOL_IDLE: Duration = Duration::from_secs(10);

struct ReaperState {
    host: Option<Weak<dyn HostGpu>>,
    fence: Option<FenceId>,
    next_fence_value: u64,
    last_submitted_value: u64,
    completed_value: u64,
    pending_staging: Vec<(u64, BufferId, u64)>,
    pending_bytes: u64,
    max_inflight_buffers: usize,
    max_inflight_bytes: u64,
    pooled_staging: VecDeque<(BufferId, u64)>,
    pooled_bytes: u64,
    pending_cmdlists: Vec<(u64, CommandListKind, CommandListId)>,
    pooled_cmdlists: [VecDeque<CommandListId>; CMDLIST_KIND_COUNT],
    /// When a staging buffer or command list was last taken.
    last_taken: Instant,
    closed: bool,
    is_drained: bool,
    wait_failed: bool,
}

impl Default for ReaperState {
    fn default() -> Self {
        Self {
            host: None,
            fence: None,
            next_fence_value: 1,
            last_submitted_value: 0,
            completed_value: 0,
            pending_staging: Vec::new(),
            pending_bytes: 0,
            max_inflight_buffers: MAX_INFLIGHT_STAGING_BUFFERS,
            max_inflight_bytes: MAX_INFLIGHT_STAGING_BYTES,
            pooled_staging: VecDeque::new(),
            pooled_bytes: 0,
            pending_cmdlists: Vec::new(),
            pooled_cmdlists: std::array::from_fn(|_| VecDeque::new()),
            last_taken: Instant::now(),
            closed: false,
            is_drained: false,
            wait_failed: false,
        }
    }
}

#[derive(Default)]
struct SnapshotBufferPool {
    buffers: VecDeque<Vec<u8>>,
    total_bytes: usize,
    last_used: Option<Instant>,
}

impl SnapshotBufferPool {
    fn take(&mut self, len: usize) -> Option<Vec<u8>> {
        let max_cap = len.saturating_mul(4);
        let best = self
            .buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len && b.capacity() <= max_cap)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(idx, _)| idx)?;
        let buf = self.buffers.remove(best)?;
        self.total_bytes = self.total_bytes.saturating_sub(buf.capacity());
        self.last_used = Some(Instant::now());
        Some(buf)
    }

    fn recycle(&mut self, mut buf: Vec<u8>) -> Vec<Vec<u8>> {
        let mut evicted = Vec::new();
        let cap = buf.capacity();
        if cap < MIN_POOLED_SNAPSHOT_BYTES || cap > MAX_POOLED_SNAPSHOT_BYTES {
            evicted.push(buf);
            return evicted;
        }
        buf.clear();
        while self.buffers.len() >= MAX_POOLED_SNAPSHOT_BUFFERS
            || self.total_bytes.saturating_add(cap) > MAX_POOLED_SNAPSHOT_BYTES
        {
            let Some(old) = self.buffers.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(old.capacity());
            evicted.push(old);
        }
        self.total_bytes = self.total_bytes.saturating_add(cap);
        self.buffers.push_back(buf);
        self.last_used = Some(Instant::now());
        evicted
    }

    fn take_if_idle(&mut self, idle: Duration) -> Vec<Vec<u8>> {
        if self.buffers.is_empty() || self.last_used.is_none_or(|used| used.elapsed() < idle) {
            return Vec::new();
        }
        self.total_bytes = 0;
        self.buffers.drain(..).collect()
    }
}

/// Shared (per-device) or standalone (per-backing unit test) timeline-fence reaper for Xbox
/// texture staging buffers.
///
/// Lazily allocates a single timeline [`FenceId`] across all attached
/// [`super::XboxTextureGuestBacking`] instances so one-shot static texture uploads never leak one fence
/// per texture, and reaps completed staging buffers non-blockingly on subsequent uploads and on
/// every [`super::super::UploadTracker::flush_all_mapped`].
///
/// # Lock Order
///
/// `first_uploads` (`first_upload_order()`) -> per-backing batch gate wait
/// (`XboxTextureGuestBacking` active batch guard) -> `UploadTracker::buckets` ->
/// `XboxTextureGuestBacking::upload_state` -> `submit_order` -> `state` -> leaf locks
/// (`tracked_states`, `spare`, `batch_gate` mutex, `TrackerWakeState::events`).
///
/// `XboxTextureGuestBacking::destroy_host_resources` never acquires `first_uploads` and holds no
/// locks while waiting on a backing's `batch_gate` condition variable.
pub(crate) struct XboxTextureStagingReaper {
    shared: bool,
    /// Lock-free mirrors updated under `state` / `snapshot_pool` so empty-reaper `reap_completed`
    /// calls return immediately with zero mutex locks and zero `fence_value` polls.
    has_pending: AtomicBool,
    has_pooled_gpu: AtomicBool,
    has_pooled_snaps: AtomicBool,
    state: Mutex<ReaperState>,
    /// Bounded leaf pool of reusable host `Vec<u8>` buffers for detiled texture upload snapshots.
    snapshot_pool: Mutex<SnapshotBufferPool>,
    /// CPU baseline bytes of the backings attached to this reaper (memory ledger).
    baselines: Arc<BaselineCounters>,
    /// Held from reading the next signal value until that submission is retired. The values of a
    /// timeline fence must reach the queue in increasing order, and a buffer must not count as
    /// done before the copy out of it has run. `state` is not held across the submission, so
    /// taking and reaping buffers never waits for the queue.
    ///
    /// Taken after a backing's upload state (and any active batch guard) and before `state`.
    submit_order: Mutex<()>,
    /// Held from the moment first uploads leave their list until they are submitted.
    ///
    /// Outermost lock in the texture-upload hierarchy; never acquired by
    /// `XboxTextureGuestBacking::destroy_host_resources`.
    first_uploads: Mutex<()>,
}

impl XboxTextureStagingReaper {
    #[inline]
    fn sync_state_flags(&self, st: &ReaperState) {
        self.has_pending.store(
            !st.pending_staging.is_empty() || !st.pending_cmdlists.is_empty(),
            Ordering::Release,
        );
        self.has_pooled_gpu.store(
            !st.pooled_staging.is_empty() || st.pooled_cmdlists.iter().any(|q| !q.is_empty()),
            Ordering::Release,
        );
    }

    fn lock_submit_order(&self) -> std::sync::MutexGuard<'_, ()> {
        self.submit_order.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Whoever holds this knows that no first upload is between its list and the queue.
    pub(crate) fn first_upload_order(&self) -> std::sync::MutexGuard<'_, ()> {
        self.first_uploads.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Create a shared device-wide reaper optionally bound to `host` (held weakly to avoid `Arc`
    /// cycles).
    pub(crate) fn new_shared(host: Option<Weak<dyn HostGpu>>) -> Self {
        Self {
            shared: true,
            has_pending: AtomicBool::new(false),
            has_pooled_gpu: AtomicBool::new(false),
            has_pooled_snaps: AtomicBool::new(false),
            state: Mutex::new(ReaperState {
                host: host.filter(|w| w.strong_count() > 0),
                ..ReaperState::default()
            }),
            snapshot_pool: Mutex::new(SnapshotBufferPool::default()),
            baselines: Arc::default(),
            submit_order: Mutex::new(()),
            first_uploads: Mutex::new(()),
        }
    }

    /// Create a shared reaper with custom in-flight backpressure watermarks (clamped to `>= 1`)
    /// for deterministic unit tests.
    #[cfg(test)]
    pub(crate) fn new_shared_with_limits(
        host: Option<Weak<dyn HostGpu>>,
        max_inflight_buffers: usize,
        max_inflight_bytes: u64,
    ) -> Self {
        Self {
            shared: true,
            has_pending: AtomicBool::new(false),
            has_pooled_gpu: AtomicBool::new(false),
            has_pooled_snaps: AtomicBool::new(false),
            state: Mutex::new(ReaperState {
                host: host.filter(|w| w.strong_count() > 0),
                max_inflight_buffers: max_inflight_buffers.max(1),
                max_inflight_bytes: max_inflight_bytes.max(1),
                ..ReaperState::default()
            }),
            snapshot_pool: Mutex::new(SnapshotBufferPool::default()),
            baselines: Arc::default(),
            submit_order: Mutex::new(()),
            first_uploads: Mutex::new(()),
        }
    }

    /// Create a standalone single-backing reaper for unit tests calling
    /// [`super::XboxTextureGuestBacking::new`]. Destroys its fence when the backing is destroyed.
    #[cfg(test)]
    pub(crate) fn new_standalone() -> Self {
        Self {
            shared: false,
            has_pending: AtomicBool::new(false),
            has_pooled_gpu: AtomicBool::new(false),
            has_pooled_snaps: AtomicBool::new(false),
            state: Mutex::new(ReaperState::default()),
            snapshot_pool: Mutex::new(SnapshotBufferPool::default()),
            baselines: Arc::default(),
            submit_order: Mutex::new(()),
            first_uploads: Mutex::new(()),
        }
    }

    /// Acquire a zero-filled `Vec<u8>` of exact length `len` for detiled texture upload snapshots,
    /// reusing a warm pooled buffer when available to avoid OS page faults.
    pub(in super::super) fn take_snapshot_buffer(&self, len: usize) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        if len >= MIN_POOLED_SNAPSHOT_BYTES && len <= MAX_POOLED_SNAPSHOT_BYTES {
            let pooled = {
                let mut pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
                let taken = pool.take(len);
                self.has_pooled_snaps
                    .store(!pool.buffers.is_empty(), Ordering::Release);
                taken
            };
            if let Some(mut buf) = pooled {
                buf.clear();
                buf.resize(len, 0);
                return buf;
            }
        }
        vec![0u8; len]
    }

    /// Acquire an empty `Vec<u8>` with capacity at least `min_cap`, reusing a warm pooled buffer
    /// without zero-filling when the caller will overwrite it immediately.
    pub(super) fn take_snapshot_buffer_empty(&self, min_cap: usize) -> Vec<u8> {
        if min_cap == 0 {
            return Vec::new();
        }
        if min_cap >= MIN_POOLED_SNAPSHOT_BYTES && min_cap <= MAX_POOLED_SNAPSHOT_BYTES {
            let pooled = {
                let mut pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
                let taken = pool.take(min_cap);
                self.has_pooled_snaps
                    .store(!pool.buffers.is_empty(), Ordering::Release);
                taken
            };
            if let Some(mut buf) = pooled {
                buf.clear();
                return buf;
            }
        }
        Vec::with_capacity(min_cap)
    }

    /// Return a `Vec<u8>` snapshot buffer to the bounded pool (dropping evicted or out-of-range
    /// buffers strictly outside the pool lock).
    pub(in super::super) fn recycle_snapshot_buffer(&self, buf: Vec<u8>) {
        if buf.capacity() < MIN_POOLED_SNAPSHOT_BYTES || buf.capacity() > MAX_POOLED_SNAPSHOT_BYTES
        {
            return;
        }
        let evicted = {
            let mut pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
            let evicted = pool.recycle(buf);
            self.has_pooled_snaps
                .store(!pool.buffers.is_empty(), Ordering::Release);
            evicted
        };
        drop(evicted);
    }

    #[cfg(test)]
    pub(crate) fn pooled_snapshot_stats(&self) -> (usize, usize) {
        let pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
        (pool.buffers.len(), pool.total_bytes)
    }

    #[cfg(test)]
    pub(crate) fn pooled_cmdlist_counts(&self, kind: CommandListKind) -> (usize, usize) {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let pending = st
            .pending_cmdlists
            .iter()
            .filter(|(_, k, _)| *k == kind)
            .count();
        let pooled = st.pooled_cmdlists[cmdlist_kind_index(kind)].len();
        (pooled, pending)
    }

    #[cfg(test)]
    pub(crate) fn age_snapshot_pool(&self, by: Duration) {
        let mut pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(used) = pool.last_used.as_mut() {
            *used = used.checked_sub(by).expect("uptime");
        }
    }

    pub(crate) const fn baselines(&self) -> &Arc<BaselineCounters> {
        &self.baselines
    }

    /// `(in-flight buffers, their bytes, pooled buffers, their bytes)` for the memory ledger.
    pub(crate) fn ledger_counts(&self) -> (u64, u64, u64, u64) {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        (
            st.pending_staging.len() as u64,
            st.pending_bytes,
            st.pooled_staging.len() as u64,
            st.pooled_bytes,
        )
    }

    /// Non-blocking variant of [`Self::ledger_counts`]. Returns `None` when `state` is held.
    pub(crate) fn try_ledger_counts(&self) -> Option<(u64, u64, u64, u64)> {
        let st = match self.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some((
            st.pending_staging.len() as u64,
            st.pending_bytes,
            st.pooled_staging.len() as u64,
            st.pooled_bytes,
        ))
    }

    #[inline]
    pub(crate) const fn is_shared(&self) -> bool {
        self.shared
    }

    #[cfg(test)]
    pub(crate) fn pending_staging_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_staging
            .len()
    }

    #[cfg(test)]
    pub(crate) fn pending_staging_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_bytes
    }

    #[cfg(test)]
    pub(crate) fn pending_staging_tickets(&self) -> Vec<u64> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_staging
            .iter()
            .map(|(ticket, _, _)| *ticket)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn with_state_locked_for_test<R>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        f()
    }

    #[cfg(test)]
    pub(crate) fn pooled_staging_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pooled_staging
            .len()
    }

    #[cfg(test)]
    pub(crate) fn pooled_staging_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pooled_bytes
    }

    /// Non-blockingly reap any staging buffers whose timeline fence ticket has completed into the
    /// bounded reusable staging pool (destroying overflow or oversized buffers).
    ///
    /// Uses `try_lock()` end-to-end so render-thread callers (`UploadTracker::flush_all_mapped`)
    /// never block behind another thread in the reaper. Skipping on `WouldBlock` is safe because
    /// the next flush or upload reaps.
    pub(crate) fn reap_completed(&self) {
        self.release_idle_pool();
        if !self.has_pending.load(Ordering::Acquire) {
            return;
        }
        let (host, fence) = {
            let st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            if st.closed
                || st.is_drained
                || (st.pending_staging.is_empty() && st.pending_cmdlists.is_empty())
            {
                return;
            }
            let Some(fence) = st.fence else {
                return;
            };
            let Some(host) = st.host.as_ref().and_then(Weak::upgrade) else {
                return;
            };
            (host, fence)
        };
        if let Ok(cur_val) = host.fence_value(fence) {
            self.try_reap_up_to(host.as_ref(), cur_val);
        }
    }

    /// Pretend the last staging buffer was taken `by` earlier.
    #[cfg(test)]
    pub(crate) fn age_pool(&self, by: Duration) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_taken = st.last_taken.checked_sub(by).expect("uptime");
    }

    /// Destroy the pooled buffers, pooled command lists, and idle snapshot buffers once none was
    /// taken for [`POOL_IDLE`]. Pooled GPU handles have already completed on the timeline fence.
    fn release_idle_pool(&self) {
        if self.has_pooled_snaps.load(Ordering::Acquire) {
            let idle_snaps = match self.snapshot_pool.try_lock() {
                Ok(mut pool) => {
                    let evicted = pool.take_if_idle(POOL_IDLE);
                    if pool.buffers.is_empty() {
                        self.has_pooled_snaps.store(false, Ordering::Release);
                    }
                    evicted
                }
                Err(TryLockError::Poisoned(p)) => {
                    let mut pool = p.into_inner();
                    let evicted = pool.take_if_idle(POOL_IDLE);
                    if pool.buffers.is_empty() {
                        self.has_pooled_snaps.store(false, Ordering::Release);
                    }
                    evicted
                }
                Err(TryLockError::WouldBlock) => Vec::new(),
            };
            drop(idle_snaps);
        }
        if !self.has_pooled_gpu.load(Ordering::Acquire) {
            return;
        }
        let (host, idle_bufs, idle_cmds) = {
            let mut st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            let has_pooled_cmds = st.pooled_cmdlists.iter().any(|q| !q.is_empty());
            if st.closed
                || (st.pooled_staging.is_empty() && !has_pooled_cmds)
                || st.last_taken.elapsed() < POOL_IDLE
            {
                return;
            }
            let Some(host) = st.host.as_ref().and_then(Weak::upgrade) else {
                return;
            };
            st.pooled_bytes = 0;
            let mut cmds = Vec::new();
            for bucket in &mut st.pooled_cmdlists {
                cmds.extend(bucket.drain(..));
            }
            let bufs = std::mem::take(&mut st.pooled_staging);
            self.sync_state_flags(&st);
            (host, bufs, cmds)
        };
        for (buffer, _) in idle_bufs {
            host.destroy_buffer(buffer);
        }
        for cmd in idle_cmds {
            host.destroy_command_list(cmd);
        }
    }

    fn reap_up_to_locked(
        st: &mut ReaperState,
        completed: u64,
    ) -> (Vec<BufferId>, Vec<CommandListId>) {
        st.completed_value = st.completed_value.max(completed);
        let done_val = st.completed_value;
        let can_pool = !st.closed && !st.is_drained && !st.wait_failed;
        let mut drained = Vec::new();
        let mut drained_cmds = Vec::new();
        let pending_bytes = &mut st.pending_bytes;
        let pooled_staging = &mut st.pooled_staging;
        let pooled_bytes = &mut st.pooled_bytes;
        st.pending_staging.retain(|&(ticket, buf_id, buf_size)| {
            if done_val >= ticket {
                *pending_bytes = pending_bytes.saturating_sub(buf_size);
                if can_pool && buf_size > 0 && buf_size <= MAX_POOLED_STAGING_BYTES {
                    pooled_staging.push_back((buf_id, buf_size));
                    *pooled_bytes = pooled_bytes.saturating_add(buf_size);
                } else {
                    drained.push(buf_id);
                }
                false
            } else {
                true
            }
        });
        if st.pending_staging.is_empty() {
            st.pending_bytes = 0;
        }
        if can_pool {
            while st.pooled_staging.len() > MAX_POOLED_STAGING_BUFFERS
                || st.pooled_bytes > MAX_POOLED_STAGING_BYTES
            {
                let Some((evicted_id, evicted_size)) = st.pooled_staging.pop_front() else {
                    break;
                };
                st.pooled_bytes = st.pooled_bytes.saturating_sub(evicted_size);
                drained.push(evicted_id);
            }
        }
        let pooled_cmdlists = &mut st.pooled_cmdlists;
        st.pending_cmdlists.retain(|&(ticket, kind, cmd_id)| {
            if done_val >= ticket {
                if can_pool {
                    let bucket = &mut pooled_cmdlists[cmdlist_kind_index(kind)];
                    bucket.push_back(cmd_id);
                    while bucket.len() > MAX_POOLED_CMDLISTS_PER_KIND {
                        if let Some(evicted) = bucket.pop_front() {
                            drained_cmds.push(evicted);
                        }
                    }
                } else {
                    drained_cmds.push(cmd_id);
                }
                false
            } else {
                true
            }
        });
        (drained, drained_cmds)
    }

    fn reap_up_to(&self, host: &dyn HostGpu, completed: u64) {
        let (to_destroy, cmds_to_destroy) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let res = Self::reap_up_to_locked(&mut st, completed);
            self.sync_state_flags(&st);
            res
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        for cmd_id in cmds_to_destroy {
            host.destroy_command_list(cmd_id);
        }
    }

    fn try_reap_up_to(&self, host: &dyn HostGpu, completed: u64) {
        let (to_destroy, cmds_to_destroy) = {
            let mut st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            let res = Self::reap_up_to_locked(&mut st, completed);
            self.sync_state_flags(&st);
            res
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        for cmd_id in cmds_to_destroy {
            host.destroy_command_list(cmd_id);
        }
    }

    fn throttle_inflight_if_needed(&self, host: &dyn HostGpu, fence: FenceId) -> GpuResult<bool> {
        const MAX_THROTTLE_ITERS: usize = 32;
        for _ in 0..MAX_THROTTLE_ITERS {
            let target_ticket = {
                let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                if st.closed || st.is_drained || st.fence != Some(fence) {
                    return Ok(false);
                }
                if st.wait_failed {
                    return Ok(true);
                }
                let len = st.pending_staging.len();
                if len == 0
                    || (len < st.max_inflight_buffers && st.pending_bytes < st.max_inflight_bytes)
                {
                    return Ok(true);
                }
                let mid = (len - 1) / 2;
                st.pending_staging[mid].0
            };
            if target_ticket == 0 {
                return Ok(true);
            }
            host.wait_fence(fence, target_ticket, None)?;
            let cur_val = host
                .fence_value(fence)
                .unwrap_or(target_ticket)
                .max(target_ticket);
            self.reap_up_to(host, cur_val);
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        Ok(!st.closed && !st.is_drained && st.fence == Some(fence))
    }

    /// Acquire a completed reusable `Upload` staging buffer satisfying `buf_size >= needed` and
    /// `buf_size <= needed * STAGING_REUSE_MAX_FACTOR` (best-fit smallest match), or allocate a
    /// fresh size-classed buffer covering `needed`. Returns `(buffer_id, allocated_capacity)`.
    pub(in super::super) fn acquire_staging_buffer(
        &self,
        host: &dyn HostGpu,
        needed: u64,
    ) -> GpuResult<(BufferId, u64)> {
        let max_size = needed.saturating_mul(STAGING_REUSE_MAX_FACTOR);
        let pooled = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.last_taken = Instant::now();
            if st.closed || st.is_drained {
                None
            } else {
                let best = st
                    .pooled_staging
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, sz))| *sz >= needed && *sz <= max_size)
                    .min_by_key(|(_, (_, sz))| *sz)
                    .map(|(idx, _)| idx);
                if let Some(idx) = best {
                    let (buf_id, buf_size) = st.pooled_staging.remove(idx).unwrap();
                    st.pooled_bytes = st.pooled_bytes.saturating_sub(buf_size);
                    self.sync_state_flags(&st);
                    Some((buf_id, buf_size))
                } else {
                    None
                }
            }
        };
        if let Some(entry) = pooled {
            return Ok(entry);
        }
        let alloc_size = staging_alloc_size(needed);
        let staging_desc = BufferDesc::new(
            alloc_size,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload);
        let staging_id = host.create_buffer(&staging_desc)?;
        Ok((staging_id, alloc_size))
    }

    /// Acquire a completed reusable upload command list of `kind`, resetting it before reuse, or
    /// create a fresh command list when none is ready.
    pub(in super::super) fn acquire_command_list(
        &self,
        host: &dyn HostGpu,
        kind: CommandListKind,
    ) -> GpuResult<CommandListId> {
        let candidate = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.last_taken = Instant::now();
            if st.closed || st.is_drained || st.wait_failed {
                None
            } else {
                let cmd = st.pooled_cmdlists[cmdlist_kind_index(kind)].pop_front();
                if cmd.is_some() {
                    self.sync_state_flags(&st);
                }
                cmd
            }
        };
        if let Some(cmd_id) = candidate {
            if host.reset_command_list(cmd_id).is_ok() {
                return Ok(cmd_id);
            }
            host.destroy_command_list(cmd_id);
        }
        host.create_command_list(kind)
    }

    pub(in super::super) fn ensure_fence_and_reap(
        &self,
        host: &Arc<dyn HostGpu>,
    ) -> GpuResult<Option<FenceId>> {
        let (fence_opt, has_pending) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.closed || st.is_drained {
                return Ok(None);
            }
            if st.host.is_none() {
                st.host = Some(Arc::downgrade(host));
            }
            (
                st.fence,
                !st.pending_staging.is_empty() || !st.pending_cmdlists.is_empty(),
            )
        };
        let (fence, needs_initial_reap) = if let Some(fence) = fence_opt {
            (fence, has_pending)
        } else {
            let created = host.create_fence(0)?;
            let result = {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                if st.closed || st.is_drained {
                    Err(None)
                } else if let Some(existing) = st.fence {
                    Err(Some((
                        existing,
                        !st.pending_staging.is_empty() || !st.pending_cmdlists.is_empty(),
                    )))
                } else {
                    st.fence = Some(created);
                    Ok(created)
                }
            };
            match result {
                Ok(fence) => return Ok(Some(fence)),
                Err(None) => {
                    host.destroy_fence(created);
                    return Ok(None);
                }
                Err(Some((existing, pending))) => {
                    host.destroy_fence(created);
                    (existing, pending)
                }
            }
        };
        if needs_initial_reap && let Ok(cur_val) = host.fence_value(fence) {
            self.reap_up_to(host.as_ref(), cur_val);
        }
        if !self.throttle_inflight_if_needed(host.as_ref(), fence)? {
            return Ok(None);
        }
        Ok(Some(fence))
    }

    pub(in super::super) fn submit_staging(
        &self,
        host: &dyn HostGpu,
        fence: FenceId,
        cmd: CommandListId,
        staging_id: BufferId,
        staging_capacity: u64,
    ) -> GpuResult<Option<u64>> {
        self.submit_staging_or_retry_buffer(host, fence, cmd, staging_id, staging_capacity)
            .map_err(|(err, preserved)| {
                if let Some(buf) = preserved {
                    host.destroy_buffer(buf);
                }
                err
            })
    }

    /// Like [`Self::submit_staging`], except when `host.submit` fails with
    /// [`GpuError::InvalidHandle`] the caller retains `Some(staging_id)` so a batch can drop dead
    /// members and retry once against the same staging buffer without copying again.
    ///
    /// On successful submission, `cmd` is tracked in `pending_cmdlists` and recycled into the
    /// bounded per-kind pool once its timeline fence ticket completes. On `Ok(None)` or any error,
    /// `cmd` is destroyed before returning. On `Ok(None)` or any error other than
    /// [`GpuError::InvalidHandle`], `staging_id` is destroyed before returning.
    pub(in super::super) fn submit_staging_or_retry_buffer(
        &self,
        host: &dyn HostGpu,
        fence: FenceId,
        cmd: CommandListId,
        staging_id: BufferId,
        staging_capacity: u64,
    ) -> Result<Option<u64>, (GpuError, Option<BufferId>)> {
        self.submit_staging_kind_or_retry_buffer(
            host,
            fence,
            CommandListKind::Graphics,
            cmd,
            staging_id,
            staging_capacity,
        )
    }

    pub(in super::super) fn submit_staging_kind_or_retry_buffer(
        &self,
        host: &dyn HostGpu,
        fence: FenceId,
        cmd_kind: CommandListKind,
        cmd: CommandListId,
        staging_id: BufferId,
        staging_capacity: u64,
    ) -> Result<Option<u64>, (GpuError, Option<BufferId>)> {
        let submit_outcome = {
            let _order = {
                let _cost = frame_cost::scope(frame_cost::Category::TextureSubmitWait);
                self.lock_submit_order()
            };
            let ticket = {
                let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                (!st.closed && !st.is_drained && st.fence == Some(fence))
                    .then_some(st.next_fence_value)
            };
            ticket.map(|ticket| {
                host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, ticket))?;
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                st.next_fence_value = ticket.saturating_add(1);
                st.last_submitted_value = ticket;
                st.pending_staging
                    .push((ticket, staging_id, staging_capacity));
                st.pending_bytes = st.pending_bytes.saturating_add(staging_capacity);
                st.pending_cmdlists.push((ticket, cmd_kind, cmd));
                self.sync_state_flags(&st);
                Ok::<_, GpuError>(ticket)
            })
        };
        match submit_outcome {
            None => {
                host.destroy_command_list(cmd);
                host.destroy_buffer(staging_id);
                Ok(None)
            }
            Some(Ok(ticket)) => Ok(Some(ticket)),
            Some(Err(GpuError::InvalidHandle)) => {
                host.destroy_command_list(cmd);
                Err((GpuError::InvalidHandle, Some(staging_id)))
            }
            Some(Err(err)) => {
                host.destroy_command_list(cmd);
                host.destroy_buffer(staging_id);
                Err((err, None))
            }
        }
    }

    pub(super) fn wait_for_ticket(&self, host: &dyn HostGpu, ticket: u64) -> bool {
        if ticket == 0 {
            return true;
        }
        let fence = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.wait_failed {
                return false;
            }
            if st.is_drained {
                return ticket <= st.last_submitted_value;
            }
            if st.completed_value >= ticket {
                drop(st);
                self.reap_up_to(host, ticket);
                return true;
            }
            let Some(fence) = st.fence else {
                return false;
            };
            fence
        };
        if let Ok(cur_val) = host.fence_value(fence)
            && cur_val >= ticket
        {
            self.reap_up_to(host, cur_val);
            return true;
        }
        if host.wait_fence(fence, ticket, None).is_err() {
            return false;
        }
        self.reap_up_to(host, ticket);
        true
    }

    /// Wait for all currently submitted staging buffers to complete and destroy them without
    /// closing the reaper or destroying the shared fence (used when other `Arc` holders survive
    /// `DeviceState::drop`). Fails closed (leaving in-flight buffers and fence alive) on wait
    /// failure.
    pub(crate) fn reap_and_wait_all(&self, host: &dyn HostGpu) -> bool {
        let (fence, target, already_done) = {
            // A submission in progress is waited for too.
            let _order = self.lock_submit_order();
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.is_drained {
                return true;
            }
            if st.wait_failed {
                return false;
            }
            let Some(fence) = st.fence else {
                return st.last_submitted_value == 0;
            };
            let target = st.last_submitted_value;
            let already_done = st.completed_value >= target;
            (fence, target, already_done)
        };
        if target > 0 && !already_done && host.wait_fence(fence, target, None).is_err() {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.wait_failed = true;
            return false;
        }
        let (to_destroy, cmds_to_destroy): (Vec<BufferId>, Vec<CommandListId>) = {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let st = &mut *guard;
            st.completed_value = st.completed_value.max(target);
            let done_val = st.completed_value;
            let mut drained = Vec::new();
            let pending_bytes = &mut st.pending_bytes;
            st.pending_staging.retain(|&(ticket, buf_id, buf_size)| {
                if done_val >= ticket {
                    *pending_bytes = pending_bytes.saturating_sub(buf_size);
                    drained.push(buf_id);
                    false
                } else {
                    true
                }
            });
            if st.pending_staging.is_empty() {
                st.pending_bytes = 0;
            }
            drained.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
            st.pooled_bytes = 0;
            let mut drained_cmds = Vec::new();
            st.pending_cmdlists.retain(|&(ticket, _, cmd_id)| {
                if done_val >= ticket {
                    drained_cmds.push(cmd_id);
                    false
                } else {
                    true
                }
            });
            for bucket in &mut st.pooled_cmdlists {
                drained_cmds.extend(bucket.drain(..));
            }
            self.sync_state_flags(st);
            (drained, drained_cmds)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        for cmd_id in cmds_to_destroy {
            host.destroy_command_list(cmd_id);
        }
        let drained_snaps: Vec<Vec<u8>> = {
            let mut pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
            pool.total_bytes = 0;
            self.has_pooled_snaps.store(false, Ordering::Release);
            pool.buffers.drain(..).collect()
        };
        drop(drained_snaps);
        true
    }

    /// Wait for all submitted staging buffers to complete, destroy them (along with all pooled
    /// idle buffers and command lists), and destroy the single shared fence. Fails closed (leaving
    /// in-flight and pooled buffers, command lists, and fence alive) if waiting fails.
    pub(crate) fn drain_and_destroy(&self, host: &dyn HostGpu) -> bool {
        let (fence, target, already_done) = {
            // A submission in progress is retired first; later ones find the reaper closed.
            let _order = self.lock_submit_order();
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.closed = true;
            if st.is_drained {
                return true;
            }
            if st.wait_failed {
                return false;
            }
            let Some(fence) = st.fence else {
                if st.last_submitted_value == 0 {
                    let mut to_destroy: Vec<BufferId> =
                        st.pending_staging.drain(..).map(|(_, id, _)| id).collect();
                    st.pending_bytes = 0;
                    to_destroy.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
                    st.pooled_bytes = 0;
                    let mut cmds_to_destroy: Vec<CommandListId> =
                        st.pending_cmdlists.drain(..).map(|(_, _, id)| id).collect();
                    for bucket in &mut st.pooled_cmdlists {
                        cmds_to_destroy.extend(bucket.drain(..));
                    }
                    st.is_drained = true;
                    self.sync_state_flags(&st);
                    drop(st);
                    for buf_id in to_destroy {
                        host.destroy_buffer(buf_id);
                    }
                    for cmd_id in cmds_to_destroy {
                        host.destroy_command_list(cmd_id);
                    }
                    return true;
                }
                st.wait_failed = true;
                return false;
            };
            let target = st.last_submitted_value;
            let already_done = st.completed_value >= target;
            (fence, target, already_done)
        };
        if target > 0 && !already_done && host.wait_fence(fence, target, None).is_err() {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.wait_failed = true;
            return false;
        }
        let (to_destroy, cmds_to_destroy, fence_to_destroy) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.completed_value = st.completed_value.max(target);
            let mut drained: Vec<BufferId> =
                st.pending_staging.drain(..).map(|(_, id, _)| id).collect();
            st.pending_bytes = 0;
            drained.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
            st.pooled_bytes = 0;
            let mut drained_cmds: Vec<CommandListId> =
                st.pending_cmdlists.drain(..).map(|(_, _, id)| id).collect();
            for bucket in &mut st.pooled_cmdlists {
                drained_cmds.extend(bucket.drain(..));
            }
            let fence_id = st.fence.take();
            st.is_drained = true;
            self.sync_state_flags(&st);
            (drained, drained_cmds, fence_id)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        for cmd_id in cmds_to_destroy {
            host.destroy_command_list(cmd_id);
        }
        if let Some(f) = fence_to_destroy {
            host.destroy_fence(f);
        }
        let drained_snaps: Vec<Vec<u8>> = {
            let mut pool = self.snapshot_pool.lock().unwrap_or_else(|p| p.into_inner());
            pool.total_bytes = 0;
            self.has_pooled_snaps.store(false, Ordering::Release);
            pool.buffers.drain(..).collect()
        };
        drop(drained_snaps);
        true
    }
}

impl Drop for XboxTextureStagingReaper {
    fn drop(&mut self) {
        let (host, has_fence, target, skip) = {
            let st = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
            (
                st.host.as_ref().and_then(Weak::upgrade),
                st.fence.is_some(),
                st.last_submitted_value,
                st.is_drained || st.wait_failed,
            )
        };
        if skip {
            return;
        }
        let Some(host) = host else {
            return;
        };
        if has_fence || target == 0 {
            let _ = self.drain_and_destroy(host.as_ref());
        }
    }
}
