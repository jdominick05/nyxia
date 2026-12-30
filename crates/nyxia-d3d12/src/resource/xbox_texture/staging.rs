//! Shared timeline-fence staging buffer pool and asynchronous reaper for Xbox texture uploads.

use crate::frame_cost;
use crate::mem_ledger::BaselineCounters;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, TryLockError, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::SubmitDesc;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu};

/// Maximum number of reusable completed staging buffers retained in [`XboxTextureStagingReaper`].
pub(crate) const MAX_POOLED_STAGING_BUFFERS: usize = 16;

/// Maximum cumulative byte capacity of reusable completed staging buffers retained in
/// [`XboxTextureStagingReaper`] (128 MiB).
pub(crate) const MAX_POOLED_STAGING_BYTES: u64 = 128 * 1024 * 1024;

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
    /// When a staging buffer was last taken.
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
            last_taken: Instant::now(),
            closed: false,
            is_drained: false,
            wait_failed: false,
        }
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
    state: Mutex<ReaperState>,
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
            state: Mutex::new(ReaperState {
                host: host.filter(|w| w.strong_count() > 0),
                ..ReaperState::default()
            }),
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
            state: Mutex::new(ReaperState {
                host: host.filter(|w| w.strong_count() > 0),
                max_inflight_buffers: max_inflight_buffers.max(1),
                max_inflight_bytes: max_inflight_bytes.max(1),
                ..ReaperState::default()
            }),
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
            state: Mutex::new(ReaperState::default()),
            baselines: Arc::default(),
            submit_order: Mutex::new(()),
            first_uploads: Mutex::new(()),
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
        let (host, fence) = {
            let st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            if st.closed || st.is_drained || st.pending_staging.is_empty() {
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

    /// Destroy the pooled buffers once none was taken for [`POOL_IDLE`]. Pooled buffers have
    /// left the GPU.
    fn release_idle_pool(&self) {
        let (host, idle) = {
            let mut st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            if st.closed || st.pooled_staging.is_empty() || st.last_taken.elapsed() < POOL_IDLE {
                return;
            }
            let Some(host) = st.host.as_ref().and_then(Weak::upgrade) else {
                return;
            };
            st.pooled_bytes = 0;
            (host, std::mem::take(&mut st.pooled_staging))
        };
        for (buffer, _) in idle {
            host.destroy_buffer(buffer);
        }
    }

    fn reap_up_to_locked(st: &mut ReaperState, completed: u64) -> Vec<BufferId> {
        st.completed_value = st.completed_value.max(completed);
        let done_val = st.completed_value;
        let can_pool = !st.closed && !st.is_drained && !st.wait_failed;
        let mut drained = Vec::new();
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
        drained
    }

    fn reap_up_to(&self, host: &dyn HostGpu, completed: u64) {
        let to_destroy = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            Self::reap_up_to_locked(&mut st, completed)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
    }

    fn try_reap_up_to(&self, host: &dyn HostGpu, completed: u64) {
        let to_destroy = {
            let mut st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            Self::reap_up_to_locked(&mut st, completed)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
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
    /// `buf_size <= needed * 2` (best-fit smallest match), or allocate a fresh buffer of size
    /// `needed`. Returns `(buffer_id, allocated_capacity)`.
    pub(in super::super) fn acquire_staging_buffer(
        &self,
        host: &dyn HostGpu,
        needed: u64,
    ) -> GpuResult<(BufferId, u64)> {
        let max_size = needed.saturating_mul(2);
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
                    Some((buf_id, buf_size))
                } else {
                    None
                }
            }
        };
        if let Some(entry) = pooled {
            return Ok(entry);
        }
        let staging_desc = BufferDesc::new(
            needed,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload);
        let staging_id = host.create_buffer(&staging_desc)?;
        Ok((staging_id, needed))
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
            (st.fence, !st.pending_staging.is_empty())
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
                    Err(Some((existing, !st.pending_staging.is_empty())))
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
    /// `cmd` is always destroyed before returning. On `Ok(None)` or any error other than
    /// [`GpuError::InvalidHandle`], `staging_id` is destroyed before returning.
    pub(in super::super) fn submit_staging_or_retry_buffer(
        &self,
        host: &dyn HostGpu,
        fence: FenceId,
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
                Ok::<_, GpuError>(ticket)
            })
        };
        // VkHost timeline-retires command lists automatically; destroy immediately after submit.
        host.destroy_command_list(cmd);
        match submit_outcome {
            None => {
                host.destroy_buffer(staging_id);
                Ok(None)
            }
            Some(Ok(ticket)) => Ok(Some(ticket)),
            Some(Err(GpuError::InvalidHandle)) => Err((GpuError::InvalidHandle, Some(staging_id))),
            Some(Err(err)) => {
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
        let to_destroy: Vec<BufferId> = {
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
            drained
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        true
    }

    /// Wait for all submitted staging buffers to complete, destroy them (along with all pooled
    /// idle buffers), and destroy the single shared fence. Fails closed (leaving in-flight and
    /// pooled buffers and fence alive) if waiting fails.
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
                    st.is_drained = true;
                    drop(st);
                    for buf_id in to_destroy {
                        host.destroy_buffer(buf_id);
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
        let (to_destroy, fence_to_destroy) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.completed_value = st.completed_value.max(target);
            let mut drained: Vec<BufferId> =
                st.pending_staging.drain(..).map(|(_, id, _)| id).collect();
            st.pending_bytes = 0;
            drained.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
            st.pooled_bytes = 0;
            let fence_id = st.fence.take();
            st.is_drained = true;
            (drained, fence_id)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        if let Some(f) = fence_to_destroy {
            host.destroy_fence(f);
        }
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
