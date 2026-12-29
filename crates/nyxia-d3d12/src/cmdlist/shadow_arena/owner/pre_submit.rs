//! The queued guest-to-shadow copies and their flush before a submission.

use super::*;

impl ShadowArenaCore {
    /// Keep the lock-free count of pending written copies with the queue it describes.
    pub(in crate::cmdlist::shadow_arena) fn note_written_pending(&self, pending: &PendingCopies) {
        self.written_pending.store(
            pending.written.len() + pending.written_in_flight,
            Ordering::Release,
        );
    }
}

impl ShadowArenaOwner {
    /// Lock-free check returning `true` when any pre-submit `S_guest -> S_shadow` promotion copy
    /// is queued or currently in flight (`#1095`).
    #[inline]
    #[must_use]
    pub fn has_pending_pre_submit_copies(&self) -> bool {
        self.core
            .pending_or_in_flight_pre_submit_copies
            .load(Ordering::Acquire)
            != 0
            || self.core.written_pending.load(Ordering::Acquire) != 0
    }

    /// Number of queued plus in-flight pre-submit `S_guest -> S_shadow` copies (`#1095`).
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn pending_pre_submit_copy_count(&self) -> usize {
        self.core
            .pending_or_in_flight_pre_submit_copies
            .load(Ordering::Acquire)
            + self.core.written_pending.load(Ordering::Acquire)
    }

    /// The written copies a flush took have run, or never will.
    pub(super) fn finish_written_copies(&self) {
        let mut q = self
            .core
            .pending_pre_submit_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        q.written_in_flight = 0;
        self.core.note_written_pending(&q);
    }

    /// Flush all queued pre-submit `S_guest -> S_shadow` copies on a dedicated
    /// `CommandListKind::Copy` command list, put on the host queue before `CL[0]` (`#1095`).
    ///
    /// Serialized across concurrent queues by `pre_submit_flush_gate`. The `submit_and_wait`
    /// callback owns `cmd` and is responsible for calling `host.destroy_command_list(cmd)` on
    /// completion (and on pre-submit failure / `DeviceLost`, matching `reconcile_heaps_for_submit`).
    ///
    /// On any error before `submit_and_wait`, or on a non-`DeviceLost` error returned from
    /// `submit_and_wait`, everything taken is queued again so no copy is ever lost.
    pub fn flush_pending_pre_submit_copies(
        &self,
        host: &dyn HostGpu,
        submit_and_wait: impl FnOnce(CommandListId, Duration) -> GpuResult<()>,
    ) -> GpuResult<u64> {
        self.flush_pre_submit_copies(host, |cmd, timeout, _| {
            submit_and_wait(cmd, timeout).map(|()| None)
        })
    }

    /// [`Self::flush_pending_pre_submit_copies`] for a caller that submits its batch to the same
    /// host queue next, and so need not always wait.
    ///
    /// `submit` is told whether it must wait: the list reads guest memory (promotion copies), or
    /// too many staged bytes are unwaited. If so, it waits as above and returns `None`. If not,
    /// it may submit without waiting, release `cmd` and return the queue reaper and ticket, on which the
    /// staging buffers are then retired. All D3D12 queues are one host queue, and the barriers of
    /// the list order it after what was submitted before and before what is submitted after.
    pub(crate) fn flush_pre_submit_copies(
        &self,
        host: &dyn HostGpu,
        submit: impl FnOnce(
            CommandListId,
            Duration,
            bool,
        ) -> GpuResult<Option<(Arc<ScratchBufferReaper>, u64)>>,
    ) -> GpuResult<u64> {
        // Fast path: safe because `pending_or_in_flight_pre_submit_copies` stays non-zero until
        // `submit` returns inside `pre_submit_flush_gate`, so Queue 2 cannot bypass Queue 1's
        // pre-submit copy.
        if !self.has_pending_pre_submit_copies() {
            return Ok(0);
        }
        let _flush_gate = self
            .core
            .pre_submit_flush_gate
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let (drained, written): (Vec<PendingShadowCopy>, WrittenCopies) = {
            let mut q = self
                .core
                .pending_pre_submit_copies
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let written = q.written.take();
            q.written_in_flight = written.len();
            (std::mem::take(&mut q.live), written)
        };
        if drained.is_empty() && written.is_empty() {
            return Ok(0);
        }
        let drained_count = drained.len();

        let mut live_items: Vec<PendingShadowCopy> = Vec::with_capacity(drained_count);
        let mut grouped: Vec<(BufferId, Arc<ShadowArenaEntry>, Vec<(u64, u64)>)> = Vec::new();
        for item in drained {
            let Some(entry) = self.get(item.slab_id) else {
                continue;
            };
            if entry.entry_id != item.entry_id {
                continue;
            }
            let s = item.start.min(entry.total_bytes);
            let e = item.end.min(entry.total_bytes);
            if s >= e {
                continue;
            }
            live_items.push(PendingShadowCopy {
                slab_id: item.slab_id,
                entry_id: item.entry_id,
                start: s,
                end: e,
            });
            if let Some((_, _, spans)) = grouped
                .iter_mut()
                .find(|(id, ent, _)| *id == item.slab_id && ent.entry_id == item.entry_id)
            {
                spans.push((s, e));
            } else {
                grouped.push((item.slab_id, entry, vec![(s, e)]));
            }
        }
        let live_count = live_items.len();
        let retired_count = drained_count - live_count;

        if grouped.is_empty() && written.is_empty() {
            self.core
                .pending_or_in_flight_pre_submit_copies
                .fetch_sub(drained_count, Ordering::AcqRel);
            return Ok(0);
        }

        let mut total_copy_bytes = 0u64;
        for (_, _, spans) in &mut grouped {
            normalize_spans(spans);
            for &(s, e) in spans.iter() {
                total_copy_bytes = total_copy_bytes.saturating_add(e - s);
            }
        }

        let requeue_live = |live: Vec<PendingShadowCopy>, written: WrittenCopies| {
            let mut q = self
                .core
                .pending_pre_submit_copies
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            q.live.extend(live);
            q.written.put_back(written);
            q.written_in_flight = 0;
            self.core.note_written_pending(&q);
            drop(q);
            if retired_count > 0 {
                self.core
                    .pending_or_in_flight_pre_submit_copies
                    .fetch_sub(retired_count, Ordering::AcqRel);
            }
        };

        let epoch_pin = CopyEpochPinGuard::pin(self.core.device_timeline.get().map(Arc::as_ref));
        let cmd = match host.create_command_list(CommandListKind::Copy) {
            Ok(c) => c,
            Err(err) => {
                drop(epoch_pin);
                requeue_live(live_items, written);
                return Err(err);
            }
        };
        if let Err(err) = host.begin_command_list(cmd) {
            host.destroy_command_list(cmd);
            drop(epoch_pin);
            requeue_live(live_items, written);
            return Err(err);
        }
        for (slab_id, entry, spans) in &grouped {
            if let Err(err) = self.emit_in_band_guest_to_shadow_copies(
                host,
                cmd,
                CommandListKind::Copy,
                *slab_id,
                entry,
                spans,
            ) {
                let _ = host.end_command_list(cmd);
                host.destroy_command_list(cmd);
                drop(epoch_pin);
                requeue_live(live_items, written);
                return Err(err);
            }
        }
        // After the promotion copies, so that what was copied aside is what the shadow ends with.
        let staging = match self.emit_written_copies(host, cmd, &written) {
            Ok(staging) => staging,
            Err(err) => {
                let _ = host.end_command_list(cmd);
                host.destroy_command_list(cmd);
                drop(epoch_pin);
                requeue_live(live_items, written);
                return Err(err);
            }
        };
        if let Err(err) = host.end_command_list(cmd) {
            host.destroy_command_list(cmd);
            for (buffer, _) in staging {
                host.destroy_buffer(buffer);
            }
            drop(epoch_pin);
            requeue_live(live_items, written);
            return Err(err);
        }
        // Keep `epoch_pin` alive across `submit` so `slab_id` and shadow chunk buffers cannot be
        // reaped between recording and recording the submitted queue ticket.
        let staged: u64 = staging.iter().map(|&(_, size)| size).sum();
        total_copy_bytes += staged;
        let unwaited = self.core.staged_unwaited.load(Ordering::Relaxed) + staged;
        let must_wait = drained_count > 0 || unwaited > STAGING_UNWAITED_BYTES;

        let timeout = self.configured_initial_fill_timeout();
        match submit(cmd, timeout, must_wait) {
            Ok(in_queue) => {
                self.core.pre_submit_flushes.fetch_add(1, Ordering::Relaxed);
                self.core
                    .pre_submit_copy_bytes
                    .fetch_add(total_copy_bytes, Ordering::Relaxed);
                record_global_shadow_pre_submit_flush(total_copy_bytes);
                self.core
                    .pending_or_in_flight_pre_submit_copies
                    .fetch_sub(drained_count, Ordering::AcqRel);
                self.finish_written_copies();
                let in_flight = if in_queue.is_some() { unwaited } else { 0 };
                self.core
                    .staged_unwaited
                    .store(in_flight, Ordering::Relaxed);
                let waited = in_queue.is_none();
                match in_queue {
                    Some((reaper, ticket)) => {
                        epoch_pin.transition_to_submitted(&reaper, ticket);
                        reaper.retire(ticket, staging.into_iter().map(|(b, _)| b).collect());
                    }
                    None => {
                        drop(epoch_pin);
                        for (buffer, _) in staging {
                            host.destroy_buffer(buffer);
                        }
                    }
                }
                crate::rt_control::shadow_late_pages::note_copy_flush(waited, in_flight);
                Ok(total_copy_bytes)
            }
            Err(err) => {
                // The list may still run, or the device is lost.
                for (buffer, size) in staging {
                    self.core
                        .deferred_buffer_reaper
                        .retire_buffer(host, buffer, size);
                }
                drop(epoch_pin);
                if matches!(err, GpuError::DeviceLost) {
                    self.core
                        .pending_or_in_flight_pre_submit_copies
                        .fetch_sub(drained_count, Ordering::AcqRel);
                    self.finish_written_copies();
                } else {
                    requeue_live(live_items, written);
                }
                Err(err)
            }
        }
    }
}
