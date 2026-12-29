//! Moving ranges between `Guest` and `Shadow` ownership.

use super::*;

impl ShadowArenaOwner {
    /// Promote `[start, start + len)` on shadowed slab `slab_id` from `Guest` to `Shadow`
    /// (`#1066`, `#1070`, `#1095`).
    ///
    /// Instead of emitting `vkCmdCopyBuffer(S_guest -> S_shadow)` into the unsubmitted recording
    /// `cmd` (which risks reading uninitialized `S_shadow` VRAM or reverse-overwriting GPU writes
    /// across parallel command lists or descriptor-heap reconciliation), this queues all required
    /// `promote_gaps + cap_merge_gaps` into `pending_pre_submit_copies` while still holding
    /// `entry.ownership.lock()` right when ownership commits. `ExecuteCommandLists` drains and
    /// GPU-waits them via [`Self::flush_pending_pre_submit_copies`] strictly before
    /// `reconcile_heaps_for_submit` and `CL[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn promote_range_to_shadow(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        start: u64,
        len: u64,
        mode: PromoteMode,
    ) -> GpuResult<bool> {
        let _ = (cmd, cmd_kind);
        self.promote_range_to_shadow_inner(host, None, slab_id, start, len, mode)
    }

    /// Return the written `modified` sub-pages of `entry` to `Guest`.
    pub(super) fn give_back_written(&self, entry: &ShadowArenaEntry, modified: &[(u64, u64, u64)]) {
        let inv = {
            let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
            map.apply_modified_subpages(modified)
        };
        if inv > 0 {
            self.core.note_written_pages(inv);
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Promote `[start, start + len)` on shadowed slab `slab_id` from `Guest` to `Shadow`,
    /// emitting `guest -> shadow` gap copies **immediately** into `cmd` (`#1095`).
    ///
    /// Intended strictly for pre-submit command lists that are submitted and fence-waited before
    /// any consumer command list or descriptor patch observes `Owner::Shadow` (specifically
    /// `reconcile_heaps_for_submit`'s `gap_cmd`). Recording/replay call sites MUST use
    /// [`Self::promote_range_to_shadow`].
    #[allow(clippy::too_many_arguments)]
    pub fn promote_range_to_shadow_immediate(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        start: u64,
        len: u64,
        mode: PromoteMode,
    ) -> GpuResult<bool> {
        self.promote_range_to_shadow_inner(host, Some((cmd, cmd_kind)), slab_id, start, len, mode)
    }

    /// [`Self::promote_range_to_shadow`] for the submit-time scan (`#1157`), which has no command
    /// list: gap copies are queued for the pre-submit flush.
    pub(in crate::cmdlist::shadow_arena) fn promote_range_to_shadow_at_submit(
        &self,
        slab_id: BufferId,
        start: u64,
        len: u64,
    ) -> GpuResult<bool> {
        self.promote_range_to_shadow_inner(
            &*self.core.host,
            None,
            slab_id,
            start,
            len,
            PromoteMode::ReadModifyWrite,
        )
    }

    /// `immediate` names the command list that receives the gap copies now; `None` queues them for
    /// the pre-submit flush.
    pub(super) fn promote_range_to_shadow_inner(
        &self,
        host: &dyn HostGpu,
        immediate: Option<(CommandListId, CommandListKind)>,
        slab_id: BufferId,
        start: u64,
        len: u64,
        mode: PromoteMode,
    ) -> GpuResult<bool> {
        if !self.has_any() || len == 0 {
            return Ok(false);
        }
        let Some(entry) = self.get(slab_id) else {
            return Ok(false);
        };
        let clamped_start = start.min(entry.total_bytes);
        let clamped_end = start.saturating_add(len).min(entry.total_bytes);
        if clamped_start >= clamped_end {
            return Ok(false);
        }

        let mut copied_spans: Vec<(u64, u64)> = Vec::new();
        let mut precomputed_subpages: HashMap<(u64, u64), u64> = HashMap::new();
        let mut verified_boundaries: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
        let mut observed_invalidation_seq: Option<u64> = None;
        let mut copied_boundaries = false;
        let can_hash = self.core.can_hash_guest_memory();

        let changed = loop {
            enum PromoteWork {
                VerifyBoundaries(Vec<(u64, u64, u64)>),
                CopyAndHash {
                    missing_copies: Vec<(u64, u64)>,
                    missing_subpages: Vec<(u64, u64)>,
                },
            }

            let work = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if map.classify(clamped_start, clamped_end) == RangeClassification::AllShadow {
                    return Ok(false);
                }
                let cur_inv_seq = map.invalidation_seq();
                if observed_invalidation_seq.is_some_and(|prev| prev != cur_inv_seq) {
                    copied_spans.clear();
                    precomputed_subpages.clear();
                    verified_boundaries.clear();
                }
                observed_invalidation_seq = Some(cur_inv_seq);

                let plan = map.plan_promote(
                    clamped_start,
                    clamped_end,
                    mode == PromoteMode::ReadModifyWrite,
                    can_hash,
                );
                let unverified: Vec<(u64, u64, u64)> = if can_hash {
                    plan.boundary_subpages_to_verify
                        .into_iter()
                        .filter(|&(old_s, old_e, old_h)| {
                            !matches!(
                                verified_boundaries.get(&(old_s, old_e)),
                                Some(&(exp_h, _)) if exp_h == old_h
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if !unverified.is_empty() {
                    PromoteWork::VerifyBoundaries(unverified)
                } else {
                    let mut needed_copies = plan.promote_gaps;
                    needed_copies.extend(plan.cap_merge_gaps);
                    let missing_subpages: Vec<(u64, u64)> = plan
                        .subpages_to_hash
                        .into_iter()
                        .filter(|sub| !precomputed_subpages.contains_key(sub))
                        .collect();

                    if immediate.is_some() {
                        let missing_copies =
                            subtract_sorted_spans(&mut needed_copies, &copied_spans);
                        if missing_copies.is_empty() && missing_subpages.is_empty() {
                            break map.promote(clamped_start, clamped_end, &mut |sub_s, sub_e| {
                                precomputed_subpages
                                    .get(&(sub_s, sub_e))
                                    .copied()
                                    .or_else(|| {
                                        verified_boundaries
                                            .get(&(sub_s, sub_e))
                                            .map(|&(_, cur_h)| cur_h)
                                    })
                                    .unwrap_or(PAGE_HASH_UNTRACKED)
                            });
                        }
                        PromoteWork::CopyAndHash {
                            missing_copies,
                            missing_subpages,
                        }
                    } else if missing_subpages.is_empty() {
                        normalize_spans(&mut needed_copies);
                        let did_change =
                            map.promote(clamped_start, clamped_end, &mut |sub_s, sub_e| {
                                precomputed_subpages
                                    .get(&(sub_s, sub_e))
                                    .copied()
                                    .or_else(|| {
                                        verified_boundaries
                                            .get(&(sub_s, sub_e))
                                            .map(|&(_, cur_h)| cur_h)
                                    })
                                    .unwrap_or(PAGE_HASH_UNTRACKED)
                            });
                        // Enqueue required pre-submit copies while still holding `entry.ownership`
                        // so zero threads/queues can observe `Owner::Shadow` before the spans are
                        // visible in `pending_pre_submit_copies` (`#1095`).
                        if did_change && !needed_copies.is_empty() {
                            let mut q = self
                                .core
                                .pending_pre_submit_copies
                                .lock()
                                .unwrap_or_else(|p| p.into_inner());
                            let mut added = 0usize;
                            for &(gs, ge) in &needed_copies {
                                if gs < ge {
                                    // This copy reads newer bytes than one a walk queued.
                                    q.written.trim((slab_id, entry.entry_id), gs, ge);
                                    q.live.push(PendingShadowCopy {
                                        slab_id,
                                        entry_id: entry.entry_id,
                                        start: gs,
                                        end: ge,
                                    });
                                    added += 1;
                                }
                            }
                            if added > 0 {
                                self.core
                                    .pending_or_in_flight_pre_submit_copies
                                    .fetch_add(added, Ordering::Release);
                            }
                            self.core.note_written_pending(&q);
                        }
                        break did_change;
                    } else {
                        PromoteWork::CopyAndHash {
                            missing_copies: Vec::new(),
                            missing_subpages,
                        }
                    }
                }
            };

            match work {
                PromoteWork::VerifyBoundaries(unverified) => {
                    let mut modified: Vec<(u64, u64, u64)> = Vec::new();
                    for (old_s, old_e, old_h) in unverified {
                        let cur_h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, old_s, old_e);
                        if cur_h != PAGE_HASH_UNTRACKED && cur_h != old_h {
                            modified.push((old_s, old_e, old_h));
                        } else {
                            verified_boundaries.insert((old_s, old_e), (old_h, cur_h));
                        }
                    }
                    // Once only: a page that is written on and on is handed back instead, or this
                    // loop would never end. The immediate copies of `cmd` also need `Guest`, as
                    // the queued ones of this call have run.
                    if immediate.is_none() && !copied_boundaries {
                        let (pages, _) = self.keep_written(&entry, &modified);
                        self.core.note_written_pages(pages);
                        copied_boundaries = !modified.is_empty();
                    } else {
                        self.give_back_written(&entry, &modified);
                    }
                }
                PromoteWork::CopyAndHash {
                    missing_copies,
                    missing_subpages,
                } => {
                    if let Some((cmd, cmd_kind)) = immediate
                        && !missing_copies.is_empty()
                    {
                        self.emit_in_band_guest_to_shadow_copies(
                            host,
                            cmd,
                            cmd_kind,
                            slab_id,
                            &entry,
                            &missing_copies,
                        )?;
                        merge_into_sorted_spans(&mut copied_spans, &missing_copies);
                    }
                    precomputed_subpages.extend(
                        hashed_subpages(&self.core, entry.guest_base, &missing_subpages)
                            .into_iter()
                            .map(|(sub_s, sub_e, h)| ((sub_s, sub_e), h)),
                    );
                }
            }
        };

        if changed {
            self.core.promotions.fetch_add(1, Ordering::Relaxed);
            record_global_shadow_promotion();
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
        Ok(changed)
    }

    /// Host-BDA variant of [`Self::promote_range_to_shadow`].
    #[allow(clippy::too_many_arguments)]
    pub fn promote_host_addr_to_shadow(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        orig_host_addr: u64,
        len: u64,
        mode: PromoteMode,
    ) -> GpuResult<bool> {
        if !self.has_any() || len == 0 {
            return Ok(false);
        }
        let Some(entry) = self.get(slab_id) else {
            return Ok(false);
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return Ok(false);
        };
        self.promote_range_to_shadow(host, cmd, cmd_kind, slab_id, slab_offset, len, mode)
    }

    /// Explicitly invalidate `[start, start + len)` on shadowed slab `slab_id` back to
    /// [`RangeOwner::Guest`] after a CPU write (`#1066`, `#1070`).
    pub fn invalidate_cpu_range(&self, slab_id: BufferId, start: u64, len: u64) -> bool {
        if !self.has_any() || len == 0 {
            return false;
        }
        let Some(entry) = self.get(slab_id) else {
            return false;
        };
        self.invalidate_entry_range(&entry, start, len)
    }

    /// [`Self::invalidate_cpu_range`] on `entry` itself, so a caller that means one particular
    /// shadow never changes a successor of the same slab.
    pub(in crate::cmdlist::shadow_arena) fn invalidate_entry_range(
        &self,
        entry: &ShadowArenaEntry,
        start: u64,
        len: u64,
    ) -> bool {
        let s = start.min(entry.total_bytes);
        let e = start.saturating_add(len).min(entry.total_bytes);
        if len == 0 || s >= e {
            return false;
        }
        let can_hash = self.core.can_hash_guest_memory();
        let mut precomputed: HashMap<(u64, u64), u64> = HashMap::new();
        let changed = loop {
            let missing_boundaries = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if map.classify(s, e) == RangeClassification::AllGuest {
                    return false;
                }
                let needed = if can_hash {
                    map.plan_invalidate_boundary_subpages(s, e)
                } else {
                    Vec::new()
                };
                let missing: Vec<(u64, u64)> = needed
                    .into_iter()
                    .filter(|sub| !precomputed.contains_key(sub))
                    .collect();
                if missing.is_empty() {
                    if can_hash {
                        let mut lookup = |sub_s: u64, sub_e: u64| -> u64 {
                            precomputed
                                .get(&(sub_s, sub_e))
                                .copied()
                                .unwrap_or(PAGE_HASH_UNTRACKED)
                        };
                        break map.invalidate(s, e, Some(&mut lookup));
                    }
                    break map.invalidate(s, e, None);
                }
                missing
            };
            for (sub_s, sub_e) in missing_boundaries {
                let h = self
                    .core
                    .hash_guest_subrange(entry.guest_base, sub_s, sub_e);
                precomputed.insert((sub_s, sub_e), h);
            }
        };
        if changed {
            self.core.cpu_invalidations.fetch_add(1, Ordering::Relaxed);
            record_global_shadow_cpu_invalidation();
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
        changed
    }

    /// Guest-VA variant of [`Self::invalidate_cpu_range`].
    pub fn invalidate_cpu_va_range(&self, guest_va: u64, len: u64) -> bool {
        if !self.has_any() || guest_va == 0 || len == 0 {
            return false;
        }
        let mut any_changed = false;
        if let Some((slab_id, slab_off)) = self.core.buffer_addrs.resolve_uma_slab_for_va(guest_va)
        {
            any_changed |= self.invalidate_cpu_range(slab_id, slab_off, len);
        }
        let end_va = guest_va.saturating_add(len);
        let targets: Vec<(BufferId, u64, u64)> = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut out = Vec::new();
            for entry in state.entries.values() {
                if entry.guest_base == 0 || entry.total_bytes == 0 {
                    continue;
                }
                let entry_end = entry.guest_base.saturating_add(entry.total_bytes);
                let ov_s = guest_va.max(entry.guest_base);
                let ov_e = end_va.min(entry_end);
                if ov_s < ov_e {
                    out.push((entry.slab_id, ov_s - entry.guest_base, ov_e - ov_s));
                }
            }
            out
        };
        for (slab_id, off, sub_len) in targets {
            any_changed |= self.invalidate_cpu_range(slab_id, off, sub_len);
        }
        any_changed
    }

    /// Metadata-only promotion of `[slab_offset, slab_offset + len)` on `slab_id` for unit tests.
    pub fn record_gpu_written_range(&self, slab_id: BufferId, slab_offset: u64, len: u64) {
        if !self.has_any() || len == 0 {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        let s = slab_offset.min(entry.total_bytes);
        let e = slab_offset.saturating_add(len).min(entry.total_bytes);
        if s >= e {
            return;
        }
        let can_hash = self.core.can_hash_guest_memory();
        let mut precomputed: HashMap<(u64, u64), u64> = HashMap::new();
        let mut verified_boundaries: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
        let mut observed_invalidation_seq: Option<u64> = None;
        let mut copied_boundaries = false;
        let changed = loop {
            enum RecordWork {
                VerifyBoundaries(Vec<(u64, u64, u64)>),
                HashSubpages(Vec<(u64, u64)>),
            }
            let work = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if map.classify(s, e) == RangeClassification::AllShadow {
                    return;
                }
                let cur_inv_seq = map.invalidation_seq();
                if observed_invalidation_seq.is_some_and(|prev| prev != cur_inv_seq) {
                    precomputed.clear();
                    verified_boundaries.clear();
                }
                observed_invalidation_seq = Some(cur_inv_seq);

                let plan = map.plan_promote(s, e, false, can_hash);
                let unverified: Vec<(u64, u64, u64)> = if can_hash {
                    plan.boundary_subpages_to_verify
                        .into_iter()
                        .filter(|&(old_s, old_e, old_h)| {
                            !matches!(
                                verified_boundaries.get(&(old_s, old_e)),
                                Some(&(exp_h, _)) if exp_h == old_h
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if !unverified.is_empty() {
                    RecordWork::VerifyBoundaries(unverified)
                } else {
                    if !plan.cap_merge_gaps.is_empty() {
                        return;
                    }
                    let missing: Vec<(u64, u64)> = plan
                        .subpages_to_hash
                        .into_iter()
                        .filter(|sub| !precomputed.contains_key(sub))
                        .collect();
                    if missing.is_empty() {
                        break map.promote(s, e, &mut |sub_s, sub_e| {
                            precomputed
                                .get(&(sub_s, sub_e))
                                .copied()
                                .or_else(|| {
                                    verified_boundaries
                                        .get(&(sub_s, sub_e))
                                        .map(|&(_, cur_h)| cur_h)
                                })
                                .unwrap_or(PAGE_HASH_UNTRACKED)
                        });
                    }
                    RecordWork::HashSubpages(missing)
                }
            };
            match work {
                RecordWork::VerifyBoundaries(unverified) => {
                    let mut modified = Vec::new();
                    for (old_s, old_e, old_h) in unverified {
                        let cur_h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, old_s, old_e);
                        if cur_h != PAGE_HASH_UNTRACKED && cur_h != old_h {
                            modified.push((old_s, old_e, old_h));
                        } else {
                            verified_boundaries.insert((old_s, old_e), (old_h, cur_h));
                        }
                    }
                    // Once only, as in a promotion.
                    if !copied_boundaries {
                        let (pages, _) = self.keep_written(&entry, &modified);
                        self.core.note_written_pages(pages);
                        copied_boundaries = !modified.is_empty();
                    } else {
                        self.give_back_written(&entry, &modified);
                    }
                }
                RecordWork::HashSubpages(missing_subpages) => {
                    for (sub_s, sub_e) in missing_subpages {
                        let h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, sub_s, sub_e);
                        precomputed.insert((sub_s, sub_e), h);
                    }
                }
            }
        };
        if changed {
            self.core.promotions.fetch_add(1, Ordering::Relaxed);
            record_global_shadow_promotion();
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Record `[orig_host_addr - entry.slab_host_bda, ... + len)` as `Shadow`-owned on `slab_id`.
    pub fn record_gpu_written_host_addr(&self, slab_id: BufferId, orig_host_addr: u64, len: u64) {
        if !self.has_any() || len == 0 {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return;
        };
        self.record_gpu_written_range(slab_id, slab_offset, len);
    }
}
