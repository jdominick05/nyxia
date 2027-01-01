//! Making the shadow of a slab: the lazy build, and the single flight of builders.

use super::*;

struct SingleFlightGuard<'a> {
    core: &'a ShadowArenaCore,
    slab_id: BufferId,
    slot: Arc<SlabInFlight>,
    completed: bool,
}

impl SingleFlightGuard<'_> {
    fn finish(mut self, res: Result<(), GpuError>) {
        self.completed = true;
        {
            let mut map = self
                .core
                .in_flight
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if map
                .get(&self.slab_id)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
            {
                map.remove(&self.slab_id);
            }
        }
        let mut st = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
        st.done = true;
        st.result = Some(res);
        self.slot.cv.notify_all();
    }
}

impl Drop for SingleFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            {
                let mut map = self
                    .core
                    .in_flight
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if map
                    .get(&self.slab_id)
                    .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
                {
                    map.remove(&self.slab_id);
                }
            }
            let mut st = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
            st.done = true;
            st.result = Some(Err(GpuError::InvalidHandle));
            self.slot.cv.notify_all();
        }
    }
}

impl ShadowArenaCore {
    pub(super) fn build_and_publish_shadow(
        &self,
        slab_id: BufferId,
        _timeout: Duration,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        let raw = {
            let state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return Err(GpuError::DeviceLost);
            }
            let Some(raw) = self.buffer_addrs.lookup_backing_by_id(slab_id) else {
                return Err(GpuError::InvalidHandle);
            };
            if raw.size == 0 {
                return Err(GpuError::InvalidArgument("shadow slab has zero size"));
            }
            if raw.is_rebar_coherent {
                self.rebar_telemetry_arc().record_shadow_bypass(1);
                return Err(GpuError::Unsupported(
                    "rebar coherent slab bypasses shadow arena",
                ));
            }
            if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                return Ok(ShadowArenaEnsureOutcome {
                    created_new: false,
                    refreshed: false,
                    entry: Arc::clone(existing),
                });
            }
            raw
        };

        let epoch_pin = CopyEpochPinGuard::pin(self.device_timeline.get().map(Arc::as_ref));

        let slab_host_bda = self.host.buffer_address(slab_id)?;
        if slab_host_bda == 0 {
            return Err(GpuError::Unsupported("shadow slab missing BDA"));
        }
        let host_slab_size = self.host.buffer_desc(slab_id)?.size;
        drop(epoch_pin);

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
            vertex: true,
            index: true,
            indirect: true,
        };

        let mut chunks: Vec<ShadowChunk> = Vec::new();
        let mut offset = 0u64;
        while offset < eff_size {
            let chunk_len = (eff_size - offset).min(chunk_cap);
            let desc = BufferDesc::new(chunk_len, shadow_usage).in_memory(MemoryClass::Device);
            let buf_id = match self.host.create_buffer(&desc) {
                Ok(id) => {
                    self.deferred_buffer_reaper
                        .note_live_buffer(&*self.host, id, chunk_len);
                    id
                }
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

        let entry_id = self.next_entry_id.fetch_add(1, Ordering::Relaxed);
        let tiles = Arc::new(TileBitmap::new(raw.base, eff_size));
        let new_entry = Arc::new(ShadowArenaEntry {
            entry_id,
            slab_id,
            guest_base: raw.base,
            slab_size: raw.size,
            slab_generation: raw.seq,
            slab_host_bda,
            chunks,
            total_bytes: eff_size,
            ownership: Mutex::new(
                SlabOwnershipMap::new(eff_size)
                    .with_tile_record(TileRecord::attach(Arc::clone(&tiles))),
            ),
            origin: OnceLock::new(),
        });

        let mut to_retire: Vec<(BufferId, u64)> = Vec::new();
        let pub_outcome: Result<(bool, bool, bool, Arc<ShadowArenaEntry>), GpuError> = {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            let still_valid = self
                .buffer_addrs
                .lookup_backing_by_id(slab_id)
                .is_some_and(|cur| {
                    cur.base == raw.base && cur.size == raw.size && cur.seq == raw.seq
                });
            if state.retired_for_drop {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Err(GpuError::DeviceLost)
            } else if !still_valid {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Err(GpuError::InvalidHandle)
            } else if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Ok((false, false, false, Arc::clone(existing)))
            } else {
                let replaced = state.entries.insert(slab_id, Arc::clone(&new_entry));
                let was_refresh = replaced.is_some();
                if let Some(old) = replaced {
                    for c in &old.chunks {
                        to_retire.push((c.buffer_id, c.size));
                    }
                }
                self.query
                    .live_slab_count
                    .store(state.entries.len(), Ordering::Release);
                self.query.has_shadows.store(true, Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
                Ok((true, true, was_refresh, new_entry))
            }
        };

        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }

        let (installed, outcome_created, outcome_refreshed, entry) = pub_outcome?;
        if installed {
            crate::trace::record_diag_shadow_slab_created(entry.total_bytes);
            let origin = self.classify_guest_origin(entry.guest_base);
            self.origin_stats.record(origin, entry.total_bytes);
            let _ = entry.origin.set(origin);
            self.query
                .tile_history
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .publish(origin, tiles);
            if outcome_refreshed {
                crate::trace::record_diag_shadow_refresh();
            }
        }
        Ok(ShadowArenaEnsureOutcome {
            created_new: outcome_created,
            refreshed: outcome_refreshed,
            entry,
        })
    }
}

impl ShadowArenaOwner {
    /// Ensure a retained GPU-only shadow arena exists for `slab_id` with lazy chunk allocation.
    pub fn ensure_shadow(&self, slab_id: BufferId) -> GpuResult<ShadowArenaEnsureOutcome> {
        self.ensure_shadow_with_timeout(slab_id, self.configured_initial_fill_timeout())
    }

    /// [`Self::ensure_shadow`] for the submit-time scan (`#1157`), bounded by
    /// [`MAX_SUBMIT_SCAN_SHADOW_BYTES`] over the live shadows such scans created. A shadow covers
    /// its whole slab, so the slab size is checked before anything is allocated.
    ///
    /// Returns the bytes newly allocated, or `None` when the bound refused the slab.
    pub(in crate::cmdlist::shadow_arena) fn ensure_shadow_for_submit_scan(
        &self,
        slab_id: BufferId,
    ) -> GpuResult<Option<u64>> {
        if self.has_current_shadow(slab_id) {
            return Ok(Some(0));
        }
        let raw = self
            .core
            .buffer_addrs
            .lookup_backing_by_id(slab_id)
            .ok_or(GpuError::InvalidHandle)?;
        let guest_base = raw.base;
        let bytes = raw.size.min(self.core.host.buffer_desc(slab_id)?.size);
        // Leaf gate: held across `ensure_shadow` so two queues cannot both pass the bound.
        let mut owned = self
            .submit_scan
            .shadows
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        owned.retain(|&(id, entry_id, _)| {
            self.get(id).is_some_and(|entry| entry.entry_id == entry_id)
        });
        let live: u64 = owned.iter().map(|&(_, _, bytes)| bytes).sum();
        let bound = self.submit_scan.byte_bound.load(Ordering::Relaxed);
        if live.saturating_add(bytes) > bound {
            drop(owned);
            if let Some(line) = self.memory_refusal_line(slab_id, guest_base, bytes, live, bound) {
                eprintln!("{line}");
            }
            return Ok(None);
        }
        let outcome = self.ensure_shadow(slab_id)?;
        if !outcome.created_new {
            return Ok(Some(0));
        }
        owned.push((slab_id, outcome.entry.entry_id, outcome.entry.total_bytes));
        Ok(Some(outcome.entry.total_bytes))
    }

    /// The line describing a slab the submit-time scan refused for memory, or `None` when
    /// diagnostics are off, the slab was already reported or the line budget is spent. Carries no
    /// address or handle.
    pub(super) fn memory_refusal_line(
        &self,
        slab_id: BufferId,
        guest_base: u64,
        slab_bytes: u64,
        live_bytes: u64,
        bound_bytes: u64,
    ) -> Option<String> {
        if !self.submit_scan.log_refusals.load(Ordering::Relaxed) {
            return None;
        }
        let index = {
            let mut logged = self
                .submit_scan
                .refusals_logged
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if logged.len() >= MAX_MEMORY_REFUSAL_LINES || logged.contains(&slab_id) {
                return None;
            }
            logged.push(slab_id);
            logged.len() - 1
        };
        let origin = self.core.classify_guest_origin(guest_base);
        // `has_current_shadow` was false, so any entry here is an outdated one.
        let stale_shadow = self.get(slab_id).is_some();
        Some(format!(
            "[nyxia-rt-validate] submit_scan_memory_refusal idx={index} slab_bytes={slab_bytes} origin={} had_stale_shadow={stale_shadow} live_scan_shadow_bytes={live_bytes} bound_bytes={bound_bytes} traversal_dispatches={} uptime_ms={}",
            origin.as_str(),
            crate::rt_control::observed_rt_bvh_traversal_dispatches(),
            self.submit_scan.created.elapsed().as_millis(),
        ))
    }

    #[cfg(test)]
    pub(crate) fn set_submit_scan_shadow_byte_bound_for_test(&self, bytes: u64) {
        self.submit_scan.byte_bound.store(bytes, Ordering::Relaxed);
    }

    /// Same as [`Self::ensure_shadow`] with an explicit timeout parameter.
    pub fn ensure_shadow_with_timeout(
        &self,
        slab_id: BufferId,
        timeout: Duration,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        for _attempt in 0..3 {
            {
                let state = self
                    .core
                    .query
                    .state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if state.retired_for_drop {
                    return Err(GpuError::DeviceLost);
                }
                let Some(raw) = self.core.buffer_addrs.lookup_backing_by_id(slab_id) else {
                    return Err(GpuError::InvalidHandle);
                };
                if raw.size == 0 {
                    return Err(GpuError::InvalidArgument("shadow slab has zero size"));
                }
                if raw.is_rebar_coherent {
                    self.core.rebar_telemetry_arc().record_shadow_bypass(1);
                    return Err(GpuError::Unsupported(
                        "rebar coherent slab bypasses shadow arena",
                    ));
                }
                if let Some(existing) = state.entries.get(&slab_id)
                    && existing.guest_base == raw.base
                    && existing.slab_size == raw.size
                    && existing.slab_generation == raw.seq
                {
                    return Ok(ShadowArenaEnsureOutcome {
                        created_new: false,
                        refreshed: false,
                        entry: Arc::clone(existing),
                    });
                }
            }

            enum FlightRole {
                Leader(Arc<SlabInFlight>),
                Waiter(Arc<SlabInFlight>),
            }

            let role = {
                let mut map = self
                    .core
                    .in_flight
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some(existing) = map.get(&slab_id) {
                    FlightRole::Waiter(Arc::clone(existing))
                } else {
                    let slot = Arc::new(SlabInFlight {
                        state: Mutex::new(SlabInFlightState {
                            done: false,
                            result: None,
                        }),
                        cv: Condvar::new(),
                    });
                    map.insert(slab_id, Arc::clone(&slot));
                    FlightRole::Leader(slot)
                }
            };

            match role {
                FlightRole::Waiter(slot) => {
                    let res = {
                        let mut st = slot.state.lock().unwrap_or_else(|p| p.into_inner());
                        while !st.done {
                            st = slot.cv.wait(st).unwrap_or_else(|p| p.into_inner());
                        }
                        st.result.unwrap_or(Err(GpuError::InvalidHandle))
                    };
                    match res {
                        Ok(()) => continue,
                        Err(err) => return Err(err),
                    }
                }
                FlightRole::Leader(slot) => {
                    let guard = SingleFlightGuard {
                        core: &self.core,
                        slab_id,
                        slot,
                        completed: false,
                    };
                    let outcome = self.core.build_and_publish_shadow(slab_id, timeout);
                    guard.finish(outcome.as_ref().map(|_| ()).map_err(|&e| e));
                    return outcome;
                }
            }
        }
        Err(GpuError::InvalidHandle)
    }

    /// Evict the shadow entry for `slab_id` (if present) and retire all chunk buffers via
    /// [`DeferredBufferReaper`].
    pub fn evict_shadow(&self, slab_id: BufferId) -> bool {
        self.core.evict_shadow(slab_id)
    }
}
