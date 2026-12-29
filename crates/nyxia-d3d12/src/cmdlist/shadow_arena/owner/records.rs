//! What the arena records for later checks and diagnostics: late writes, unknown extents,
//! mutating subranges and builder ranges.

use super::*;

impl ShadowArenaOwner {
    #[cfg(test)]
    pub(crate) fn pending_late_write_probes(&self) -> usize {
        self.core.late_writes.len()
    }

    /// Queue a task-buffer range for the submit-time recheck (`#1147`).
    pub(crate) fn queue_late_write_probe(&self, probe: LateWriteProbe) {
        self.core.late_writes.push(probe, self.inflight_sample());
    }

    pub(super) fn inflight_sample(&self) -> InflightSample {
        self.core
            .device_timeline
            .get()
            .map(|timeline| timeline.inflight_sample())
            .unwrap_or_default()
    }

    /// Account one `ExecuteCommandLists` of the lists identified by `batch`, rescan due probes
    /// through the reader that served them, and return the diagnostic lines (`#1147`).
    ///
    /// `read_inline(list_key, id, offset, len)` reads inline upload chunk CPU memory of a list in
    /// `batch`.
    pub(crate) fn recheck_late_writes(
        &self,
        batch: &[usize],
        read_inline: impl Fn(usize, BufferId, u64, u64) -> Option<Vec<u8>>,
    ) -> Vec<String> {
        let now = self.inflight_sample();
        self.core.late_writes.recheck(batch, now, |probe| {
            let len = probe.scan_len;
            match probe.source {
                // An `Unmap` since record time has flushed to the host buffer.
                LateWriteSource::CpuShadow { id, offset } => self
                    .read_cpu_shadow_bytes(id, offset, len)
                    .or_else(|| self.read_host_visible_buffer_bytes(id, offset, len)),
                LateWriteSource::GuestRam { va } => self.read_guest_task_bytes(va, len),
                LateWriteSource::InlineCpu { id, offset } => {
                    read_inline(probe.list_key, id, offset, len)
                        .or_else(|| self.read_host_visible_buffer_bytes(id, offset, len))
                }
                LateWriteSource::HostBuf { id, offset } => {
                    self.read_host_visible_buffer_bytes(id, offset, len)
                }
            }
        })
    }

    /// Pinned, readability-checked copy of guest memory for the late-write recheck.
    pub(super) fn read_guest_task_bytes(&self, va: u64, len: u64) -> Option<Vec<u8>> {
        let query = self.core.virtual_allocation_query.get()?;
        let ptr = usize::try_from(va).ok()?;
        let len_usize = usize::try_from(len).ok()?;
        let _pin = match self.core.memory_pinner.get() {
            Some(pinner) => Some(pinner.pin_readable(ptr, len_usize)?),
            None => None,
        };
        if !is_committed_readable_guest_range(query, va, len) {
            return None;
        }
        let mut out = vec![0u8; len_usize];
        // SAFETY: the range was verified committed and readable under `_pin` (when a pinner is
        // wired), and `out` is a distinct allocation of `len_usize` bytes.
        unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), len_usize) };
        Some(out)
    }

    /// Whether a test enabled Loop 3 diagnostics for this arena.
    #[inline]
    pub(crate) fn loop3_diag_forced(&self) -> bool {
        self.core.late_writes.forced()
    }

    #[cfg(test)]
    pub(crate) fn force_loop3_diag_for_test(&self) {
        self.core.late_writes.force_for_test();
    }

    /// Whether the unknown-extent diagnostic collects (`NYXIA_RT_DIAG_VALIDATE=1`).
    #[inline]
    pub(crate) fn extent_diag_on(&self) -> bool {
        crate::rt_control::rt_diag_validate_env_enabled() || self.loop3_diag_forced()
    }

    pub(crate) fn note_va_table_rows(&self, rows: usize) {
        if self.extent_diag_on() {
            self.extent_diag.note_table_rows(rows as u64);
        }
    }

    /// One submission made while shadows exist; `bounded_reach` when everything it can reach is
    /// named by its lists.
    pub(crate) fn note_submit_reach(&self, bounded_reach: bool) {
        self.extent_diag.note_submit(bounded_reach);
    }

    pub(crate) fn report_extent_diag_if_due(&self) {
        if self.extent_diag_on() {
            self.extent_diag.report_if_due();
        }
    }

    #[cfg(test)]
    pub(crate) fn extent_diag_line(&self) -> String {
        self.extent_diag.line()
    }

    /// Record an admitted mutating shadow root-descriptor subrange for `#1016`'s BVH validator.
    pub fn record_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) {
        let _ = self.record_and_resolve_mutating_subrange(slab_id, orig_host_addr, bound_size);
    }

    /// Resolve a mutating shadow root-descriptor subrange and record it in the arena-wide bounded
    /// list.
    pub(crate) fn record_and_resolve_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) -> Option<MutatingShadowSubrange> {
        if !self.has_any() {
            return None;
        }
        let mut state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entry = state.entries.get(&slab_id)?;
        let entry_id = entry.entry_id;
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
            entry_id,
            chunk_buffer_id,
            slab_offset,
            chunk_offset,
            len,
            allocation_len,
        };
        push_or_merge_mutating_subrange(&mut state.mutating_subranges, subrange);
        Some(subrange)
    }

    /// Snapshot the bounded list of admitted mutating shadow subranges (`#1016`).
    #[must_use]
    pub fn recorded_mutating_subranges(&self) -> Vec<MutatingShadowSubrange> {
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state.mutating_subranges.clone()
    }

    /// Record an `rt_va_builder` host-address range into the dedicated coalesced builder-overlap
    /// tracker (`#1118`). Callers must invoke this strictly when `NYXIA_RT_DIAG_VALIDATE=1`.
    pub(crate) fn record_rt_builder_host_range(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) {
        if bound_size == 0 || !self.has_any() {
            return;
        }
        let mut state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&slab_id) else {
            return;
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return;
        };
        let max_len = entry
            .slab_size
            .min(entry.total_bytes)
            .saturating_sub(slab_offset);
        let len = bound_size.min(max_len);
        if len == 0 {
            return;
        }
        let sub = RtBuilderSubrange {
            slab_id,
            entry_id: entry.entry_id,
            slab_offset,
            len,
        };
        let ShadowArenaState {
            rt_builder_subranges,
            rt_builder_subranges_dropped,
            ..
        } = &mut *state;
        push_or_merge_rt_builder_subrange(rt_builder_subranges, rt_builder_subranges_dropped, sub);
    }

    /// Record an `rt_va_builder` slab-relative range into the dedicated coalesced builder-overlap
    /// tracker (`#1118`). Callers must invoke this strictly when `NYXIA_RT_DIAG_VALIDATE=1`.
    pub(crate) fn record_rt_builder_slab_range(
        &self,
        slab_id: BufferId,
        slab_offset: u64,
        len: u64,
    ) {
        if len == 0 || !self.has_any() {
            return;
        }
        let mut state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&slab_id) else {
            return;
        };
        let max_len = entry
            .slab_size
            .min(entry.total_bytes)
            .saturating_sub(slab_offset);
        let clamped_len = len.min(max_len);
        if clamped_len == 0 {
            return;
        }
        let sub = RtBuilderSubrange {
            slab_id,
            entry_id: entry.entry_id,
            slab_offset,
            len: clamped_len,
        };
        let ShadowArenaState {
            rt_builder_subranges,
            rt_builder_subranges_dropped,
            ..
        } = &mut *state;
        push_or_merge_rt_builder_subrange(rt_builder_subranges, rt_builder_subranges_dropped, sub);
    }

    /// Snapshot the dedicated coalesced `rt_va_builder` subranges and dropped count (`#1118`).
    #[must_use]
    pub(crate) fn snapshot_rt_builder_subranges(&self) -> (Vec<RtBuilderSubrange>, u64) {
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        (
            state.rt_builder_subranges.clone(),
            state.rt_builder_subranges_dropped,
        )
    }
}
