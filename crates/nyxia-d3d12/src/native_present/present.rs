use std::sync::TryLockError;
use std::sync::atomic::Ordering;
use std::time::Instant;

use gantry_host_api::command::{
    Barrier, ColorAttachment, DescriptorTable, DrawArgs, Extent3, LoadOp, RenderPassDesc,
    ScissorRect, StoreOp, SubmitDesc, TextureCopy, TextureSubresource, Viewport,
};
use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::query::QueryRange;
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult};
use gantry_host_api::{
    CommandListId, DescriptorHeapId, FenceId, GpuError, GpuResult, GraphicsPipelineId, HostGpu,
    TextureId, TextureViewId,
};

use super::mesh_overlay::PreparedMeshOverlayFrame;
use super::overlay::PreparedOverlayFrame;
use super::shaders::{BlitPipelineState, CachedSrcView, StagingBlitTexture};
use super::swapchain::{TIMESTAMP_QUERIES_PER_SLOT, TimestampRecordSlot};
use super::{
    BLACK_CLEAR, MAX_CACHED_SRC_VIEWS, MAX_NATIVE_OVERLAY_LAYERS, NativeSwapchainPresenter,
    PresenterInner, RETAINED_FRAME_REFRESH_INTERVAL, RetainedFrame, blit_sample_format,
    compute_letterbox_viewport, linear_partner_format, scissor_for_viewport,
};

pub(super) enum PreparedOverlayWork {
    Legacy(PreparedOverlayFrame),
    Mesh(PreparedMeshOverlayFrame),
}

impl PreparedOverlayWork {
    fn has_draws(&self) -> bool {
        match self {
            Self::Legacy(ov) => !ov.draws.is_empty(),
            Self::Mesh(ov) => !ov.draws.is_empty(),
        }
    }

    fn has_uploads(&self) -> bool {
        match self {
            Self::Legacy(ov) => !ov.uploads.is_empty(),
            Self::Mesh(ov) => !ov.atlas_copies.is_empty(),
        }
    }

    fn has_work(&self) -> bool {
        self.has_draws() || self.has_uploads()
    }

    fn push_barriers_to_copy_dest(&self, out: &mut Vec<Barrier>) {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        match self {
            Self::Legacy(ov) => {
                for up in &ov.uploads {
                    out.push(Barrier::texture(
                        up.texture,
                        whole,
                        up.state_before,
                        ResourceState::CopyDest,
                    ));
                }
            }
            Self::Mesh(ov) => ov.push_barriers_to_copy_dest(out),
        }
    }

    fn push_barriers_to_shader_resource(&self, out: &mut Vec<Barrier>) {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        match self {
            Self::Legacy(ov) => {
                for up in &ov.uploads {
                    out.push(Barrier::texture(
                        up.texture,
                        whole,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    ));
                }
            }
            Self::Mesh(ov) => ov.push_barriers_to_shader_resource(out),
        }
    }

    fn record_uploads(
        &self,
        host: &std::sync::Arc<dyn HostGpu>,
        cmd: CommandListId,
    ) -> GpuResult<()> {
        match self {
            Self::Legacy(ov) => {
                for up in &ov.uploads {
                    host.copy_buffer_to_texture(cmd, &up.copy)?;
                }
                Ok(())
            }
            Self::Mesh(ov) => {
                let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
                let mut written: Vec<TextureId> = Vec::new();
                for copy in &ov.atlas_copies {
                    let tex = copy.texture.texture;
                    if written.contains(&tex) {
                        if host.features().global_barriers {
                            host.global_barriers(
                                cmd,
                                &[GlobalBarrier::new(
                                    SyncStages::COPY,
                                    MemoryAccess::COPY_WRITE,
                                    SyncStages::COPY,
                                    MemoryAccess::COPY_WRITE,
                                )],
                            )?;
                        } else {
                            host.barriers(
                                cmd,
                                &[Barrier::texture(
                                    tex,
                                    whole,
                                    ResourceState::CopyDest,
                                    ResourceState::CopyDest,
                                )],
                            )?;
                        }
                        written.clear();
                    }
                    host.copy_buffer_to_texture(cmd, copy)?;
                    written.push(tex);
                }
                Ok(())
            }
        }
    }

    fn record_draws(
        &self,
        presenter: &NativeSwapchainPresenter,
        cmd: CommandListId,
    ) -> GpuResult<()> {
        match self {
            Self::Legacy(ov) => presenter.record_overlay_draws(cmd, ov),
            Self::Mesh(ov) => presenter.record_mesh_overlay_draws(cmd, ov),
        }
    }

    fn is_mesh(&self) -> bool {
        matches!(self, Self::Mesh(_))
    }
}

impl NativeSwapchainPresenter {
    /// Present `src_tex` directly to the swapchain with zero CPU readback.
    ///
    /// Handles pending resizes and `out_of_date` / `suboptimal` transparently.
    pub fn present_texture(
        &self,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_state: ResourceState,
    ) -> GpuResult<PresentResult> {
        let (res, _transitioned) =
            self.present_texture_with_barrier_flag(src_tex, src_w, src_h, src_fmt, src_state)?;
        Ok(res)
    }

    /// Present `src_tex` and report whether a layout transition on `src_tex` was submitted.
    ///
    /// Callers tracking subresource-0 state promote [`ResourceState::Undefined`] to
    /// [`ResourceState::Common`] only when the returned `bool` is `true`.
    pub(crate) fn present_texture_with_barrier_flag(
        &self,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_state: ResourceState,
    ) -> GpuResult<(PresentResult, bool)> {
        self.present_texture_with_barrier_flag_at(
            src_tex,
            src_w,
            src_h,
            src_fmt,
            src_state,
            Instant::now(),
        )
    }

    /// Re-present the presenter-owned retained copy of the last guest frame (or a pure black
    /// backdrop before the first retained frame exists) with the currently staged overlay layers.
    ///
    /// Keeps native GPU-composited overlays (such as the shader compilation pill) visually live
    /// while guest `Present` calls are stalled, without touching any guest-owned texture or
    /// blocking on a concurrent guest `present_texture` call.
    pub fn represent_last_frame(&self) -> GpuResult<PresentResult> {
        let mut inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => {
                // A guest `present_texture` is already executing and will consume the staged
                // overlays immediately; avoid blocking the UI thread on swapchain contention.
                return Ok(PresentResult {
                    out_of_date: false,
                    suboptimal: false,
                });
            }
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
        };

        let Some(acquired) = self.acquire_swapchain_image_locked(&mut inner)? else {
            return Ok(PresentResult {
                out_of_date: true,
                suboptimal: false,
            });
        };

        let dst_w = inner.info.width;
        let dst_h = inner.info.height;
        let dst_fmt = inner.info.format;
        let dst_desc = match self.host.texture_desc(acquired.texture) {
            Ok(d) => d,
            Err(e) => {
                inner.needs_resize = true;
                return Err(e);
            }
        };

        if let Some(ref mut overlay) = inner.overlay {
            overlay.reap_retired(&self.host);
        }
        if let Some(ref mut mesh_overlay) = inner.mesh_overlay {
            mesh_overlay.reap_retired(&self.host);
        }

        let mesh_frame = self
            .overlay_mesh_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let overlay_layers = self
            .overlay_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();

        let acquired_slot = match inner.cmd_ring.acquire(&self.host) {
            Ok(slot) => slot,
            Err(err) => {
                inner.needs_resize = true;
                return Err(err);
            }
        };
        self.harvest_completed_timestamps(&mut inner);
        let ring_index = acquired_slot.ring_index();
        let cmd_list = acquired_slot.cmd_list();
        let fence = acquired_slot.fence();
        let signal_value = acquired_slot.signal_value();

        let mut prepared_overlays = self.prepare_active_overlay_work(
            &mut inner,
            mesh_frame.as_ref(),
            &overlay_layers,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
        );

        let retained_src = inner.retained_frame.as_ref().and_then(|rf| {
            (rf.valid
                && rf.width == dst_w
                && rf.height == dst_h
                && rf.format == dst_fmt
                && dst_desc.usage.copy_dest)
                .then_some((rf.texture, rf.state))
        });

        let record_result = if let Some((ret_tex, ret_state)) = retained_src {
            let direct_dst_view = if prepared_overlays
                .as_ref()
                .is_some_and(PreparedOverlayWork::has_draws)
            {
                match self.get_or_create_swapchain_view(&mut inner, acquired.texture, dst_fmt) {
                    Ok(view) => Some(view),
                    Err(_) => {
                        self.mark_overlay_work_failed(&mut inner, prepared_overlays.take());
                        None
                    }
                }
            } else {
                None
            };
            match self.record_direct_copy(
                cmd_list,
                None,
                ret_tex,
                dst_w,
                dst_h,
                ret_state,
                acquired.texture,
                direct_dst_view,
                prepared_overlays.as_ref(),
                None,
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.mark_overlay_work_failed(&mut inner, prepared_overlays.take());
                    self.record_direct_copy(
                        cmd_list,
                        None,
                        ret_tex,
                        dst_w,
                        dst_h,
                        ret_state,
                        acquired.texture,
                        None,
                        None,
                        None,
                    )
                    .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        } else {
            let dst_view =
                match self.get_or_create_swapchain_view(&mut inner, acquired.texture, dst_fmt) {
                    Ok(view) => view,
                    Err(err) => {
                        self.discard_prepared_overlay_work(&mut inner, prepared_overlays.take());
                        inner.cmd_ring.abort(&self.host, acquired_slot);
                        inner.needs_resize = true;
                        return Err(err);
                    }
                };
            match self.record_clear_and_overlays(
                cmd_list,
                acquired.texture,
                dst_view,
                prepared_overlays.as_ref(),
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.mark_overlay_work_failed(&mut inner, prepared_overlays.take());
                    self.record_clear_and_overlays(cmd_list, acquired.texture, dst_view, None)
                        .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        };

        if let Err(err) = record_result {
            self.discard_prepared_overlay_work(&mut inner, prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        if let Err(err) = self
            .host
            .submit(&SubmitDesc::new(&[cmd_list]).signalling(fence, signal_value))
        {
            self.discard_prepared_overlay_work(&mut inner, prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        inner.cmd_ring.commit(acquired_slot);
        if let Some(prepared) = prepared_overlays {
            self.commit_prepared_overlay_work(&mut inner, prepared, fence, signal_value);
        }

        let present_res = match self.host.present(inner.swapchain, acquired) {
            Ok(res) => res,
            Err(err) => {
                inner.needs_resize = true;
                return Err(err);
            }
        };
        if present_res.out_of_date || present_res.suboptimal || acquired.suboptimal {
            inner.needs_resize = true;
        }
        Ok(PresentResult {
            out_of_date: present_res.out_of_date,
            suboptimal: present_res.suboptimal || acquired.suboptimal,
        })
    }

    fn acquire_swapchain_image_locked(
        &self,
        inner: &mut PresenterInner,
    ) -> GpuResult<Option<AcquiredImage>> {
        // Apply any queued resize request before acquiring.
        if self.resize_pending.swap(false, Ordering::AcqRel) {
            let packed = self.pending_extent.load(Ordering::Acquire);
            let req_w = (packed >> 32) as u32;
            let req_h = packed as u32;
            self.resize_locked(inner, req_w, req_h)?;
        } else if inner.needs_resize
            && inner.last_nonzero_extent.0 > 0
            && inner.last_nonzero_extent.1 > 0
        {
            let (w, h) = inner.last_nonzero_extent;
            self.resize_locked(inner, w, h)?;
        }

        if inner.info.is_empty() {
            return Ok(None);
        }

        // Acquire the next swapchain image, recovering once from `OutOfDate`.
        match self.host.acquire_next_image(inner.swapchain, None) {
            Ok(img) => Ok(Some(img)),
            Err(GpuError::OutOfDate) => {
                let (w, h) = if self.resize_pending.swap(false, Ordering::AcqRel) {
                    let packed = self.pending_extent.load(Ordering::Acquire);
                    ((packed >> 32) as u32, packed as u32)
                } else {
                    inner.last_nonzero_extent
                };
                if w == 0 || h == 0 {
                    return Ok(None);
                }
                self.resize_locked(inner, w, h)?;
                if inner.info.is_empty() {
                    return Ok(None);
                }
                match self.host.acquire_next_image(inner.swapchain, None) {
                    Ok(img) => Ok(Some(img)),
                    Err(GpuError::OutOfDate) => Ok(None),
                    Err(err) => Err(err),
                }
            }
            Err(err) => Err(err),
        }
    }

    fn ensure_retained_frame_target(
        &self,
        inner: &mut PresenterInner,
        width: u32,
        height: u32,
        format: Format,
    ) -> Option<RetainedCopyTarget> {
        if let Some(ref rf) = inner.retained_frame {
            if rf.width == width && rf.height == height && rf.format == format {
                return Some(RetainedCopyTarget {
                    texture: rf.texture,
                    state_before: rf.state,
                });
            }
            let _ = self.host.wait_idle();
            self.clear_retained_frame(inner);
        }

        let desc = TextureDesc::texture_2d(
            width,
            height,
            format,
            TextureUsage {
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(ResourceState::Undefined);
        let texture = self.host.create_texture(&desc).ok()?;
        inner.retained_frame = Some(RetainedFrame {
            texture,
            width,
            height,
            format,
            state: ResourceState::Undefined,
            valid: false,
        });
        Some(RetainedCopyTarget {
            texture,
            state_before: ResourceState::Undefined,
        })
    }

    pub(super) fn present_texture_with_barrier_flag_at(
        &self,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_state: ResourceState,
        now: Instant,
    ) -> GpuResult<(PresentResult, bool)> {
        if src_w == 0 || src_h == 0 {
            return Err(GpuError::InvalidArgument(
                "presented texture dimensions must be non-zero",
            ));
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());

        let Some(acquired) = self.acquire_swapchain_image_locked(&mut inner)? else {
            return Ok((
                PresentResult {
                    out_of_date: true,
                    suboptimal: false,
                },
                false,
            ));
        };

        let dst_w = inner.info.width;
        let dst_h = inner.info.height;
        let dst_fmt = inner.info.format;
        let src_desc = self.host.texture_desc(src_tex);
        let dst_desc = self.host.texture_desc(acquired.texture);
        let (src_desc, dst_desc) = match (src_desc, dst_desc) {
            (Ok(s), Ok(d)) => (s, d),
            (Err(e), _) | (_, Err(e)) => {
                // Force recreate on the next call so the acquired image cannot wedge the swapchain.
                inner.needs_resize = true;
                return Err(e);
            }
        };

        let same_copy_layout =
            src_fmt == dst_fmt || linear_partner_format(src_fmt) == linear_partner_format(dst_fmt);
        let use_direct_copy = src_w == dst_w
            && src_h == dst_h
            && same_copy_layout
            && src_desc.usage.copy_source
            && dst_desc.usage.copy_dest;

        // Reap any retired overlay textures/views/buffers whose fences have completed.
        if let Some(ref mut overlay) = inner.overlay {
            overlay.reap_retired(&self.host);
        }
        if let Some(ref mut mesh_overlay) = inner.mesh_overlay {
            mesh_overlay.reap_retired(&self.host);
        }

        let mesh_frame = self
            .overlay_mesh_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let overlay_layers = self
            .overlay_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();

        let acquired_slot = match inner.cmd_ring.acquire(&self.host) {
            Ok(slot) => slot,
            Err(err) => {
                inner.needs_resize = true;
                return Err(err);
            }
        };
        // Harvest any retired timestamp ring slots (including the newly acquired ring slot before
        // we overwrite its queries/readback slice) with zero synchronous GPU waits.
        self.harvest_completed_timestamps(&mut inner);
        let ring_index = acquired_slot.ring_index();
        let ts_slot =
            ring_index.and_then(|idx| inner.timestamps.as_ref().map(|ts| ts.record_slot(idx)));
        let cmd_list = acquired_slot.cmd_list();
        let fence = acquired_slot.fence();
        let signal_value = acquired_slot.signal_value();

        let mut prepared_overlays = self.prepare_active_overlay_work(
            &mut inner,
            mesh_frame.as_ref(),
            &overlay_layers,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
        );

        let should_refresh_retained = prepared_overlays
            .as_ref()
            .is_some_and(PreparedOverlayWork::has_draws)
            && dst_desc.usage.copy_source
            && dst_desc.usage.copy_dest
            && inner.last_retained_refresh.is_none_or(|t| {
                now.saturating_duration_since(t) >= RETAINED_FRAME_REFRESH_INTERVAL
            });
        let retained_target = if should_refresh_retained {
            self.ensure_retained_frame_target(&mut inner, dst_w, dst_h, dst_fmt)
        } else {
            None
        };
        let mut retained_copied = retained_target.is_some();

        let record_result = if use_direct_copy {
            let direct_dst_view = if prepared_overlays
                .as_ref()
                .is_some_and(PreparedOverlayWork::has_draws)
            {
                match self.get_or_create_swapchain_view(&mut inner, acquired.texture, dst_fmt) {
                    Ok(view) => Some(view),
                    Err(_) => {
                        self.mark_overlay_work_failed(&mut inner, prepared_overlays.take());
                        retained_copied = false;
                        None
                    }
                }
            } else {
                None
            };
            let direct_retained = if direct_dst_view.is_some() {
                retained_target
            } else {
                retained_copied = false;
                None
            };
            match self.record_direct_copy(
                cmd_list,
                ts_slot,
                src_tex,
                src_w,
                src_h,
                src_state,
                acquired.texture,
                direct_dst_view,
                prepared_overlays.as_ref(),
                direct_retained,
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.mark_overlay_work_failed(&mut inner, prepared_overlays.take());
                    retained_copied = false;
                    self.record_direct_copy(
                        cmd_list,
                        ts_slot,
                        src_tex,
                        src_w,
                        src_h,
                        src_state,
                        acquired.texture,
                        None,
                        None,
                        None,
                    )
                    .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        } else {
            let prepared_blit = match self.prepare_blit(
                &mut inner,
                src_tex,
                src_w,
                src_h,
                src_fmt,
                src_desc.usage,
                src_state,
                acquired.texture,
                dst_w,
                dst_h,
                dst_fmt,
            ) {
                Ok(b) => b,
                Err(err) => {
                    self.discard_prepared_overlay_work(&mut inner, prepared_overlays.take());
                    inner.cmd_ring.abort(&self.host, acquired_slot);
                    inner.needs_resize = true;
                    return Err(err);
                }
            };
            match self.record_blit(
                cmd_list,
                ts_slot,
                &prepared_blit,
                prepared_overlays.as_ref(),
                retained_target,
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.mark_overlay_work_failed(&mut inner, prepared_overlays.take());
                    retained_copied = false;
                    self.record_blit(cmd_list, ts_slot, &prepared_blit, None, None)
                        .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        };

        if let Err(err) = record_result {
            self.discard_prepared_overlay_work(&mut inner, prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        if let Err(err) = self
            .host
            .submit(&SubmitDesc::new(&[cmd_list]).signalling(fence, signal_value))
        {
            self.discard_prepared_overlay_work(&mut inner, prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        inner.cmd_ring.commit(acquired_slot);
        if let (Some(idx), Some(ts)) = (ring_index, inner.timestamps.as_mut()) {
            ts.mark_submitted(idx);
        }
        if let Some(prepared) = prepared_overlays {
            self.commit_prepared_overlay_work(&mut inner, prepared, fence, signal_value);
        }
        if retained_copied && let Some(ref mut rf) = inner.retained_frame {
            rf.state = ResourceState::CopySource;
            rf.valid = true;
            inner.last_retained_refresh = Some(now);
        }
        if !use_direct_copy
            && let Some(ref mut blit) = inner.blit
            && let Some(ref mut st) = blit.staging
        {
            st.state = ResourceState::ShaderResource;
        }

        let present_res = match self.host.present(inner.swapchain, acquired) {
            Ok(res) => res,
            Err(err) => {
                // If the host did not release the acquired image on failure, force recreate on
                // the next call rather than wedging subsequent acquires.
                inner.needs_resize = true;
                return Err(err);
            }
        };
        if present_res.out_of_date || present_res.suboptimal || acquired.suboptimal {
            inner.needs_resize = true;
        }
        Ok((
            PresentResult {
                out_of_date: present_res.out_of_date,
                suboptimal: present_res.suboptimal || acquired.suboptimal,
            },
            true,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_active_overlay_work(
        &self,
        inner: &mut PresenterInner,
        mesh_frame: Option<&super::OverlayMeshFrame>,
        legacy_layers: &[super::NativeOverlayLayer],
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
    ) -> Option<PreparedOverlayWork> {
        if let Some(frame) = mesh_frame {
            return self
                .prepare_mesh_overlays(inner, frame, ring_index, dst_w, dst_h, dst_fmt)
                .map(PreparedOverlayWork::Mesh);
        }
        self.process_idle_mesh_atlas_frees(inner);
        self.prepare_overlays(inner, legacy_layers, ring_index, dst_w, dst_h, dst_fmt)
            .map(PreparedOverlayWork::Legacy)
    }

    fn discard_prepared_overlay_work(
        &self,
        inner: &mut PresenterInner,
        prepared: Option<PreparedOverlayWork>,
    ) {
        match prepared {
            Some(PreparedOverlayWork::Legacy(ov)) => self.discard_prepared_overlays(Some(ov)),
            Some(PreparedOverlayWork::Mesh(ov)) => {
                self.discard_prepared_mesh_overlays(inner, Some(ov))
            }
            None => {}
        }
    }

    fn mark_overlay_work_failed(
        &self,
        inner: &mut PresenterInner,
        prepared: Option<PreparedOverlayWork>,
    ) {
        let is_mesh = prepared.as_ref().is_some_and(PreparedOverlayWork::is_mesh);
        self.discard_prepared_overlay_work(inner, prepared);
        if is_mesh {
            self.overlay_mesh_compositor_ready
                .store(false, Ordering::Release);
        } else {
            self.overlay_compositor_ready
                .store(false, Ordering::Release);
        }
    }

    fn commit_prepared_overlay_work(
        &self,
        inner: &mut PresenterInner,
        prepared: PreparedOverlayWork,
        fence: FenceId,
        signal_value: u64,
    ) {
        match prepared {
            PreparedOverlayWork::Legacy(ov) => {
                self.commit_prepared_overlays(inner, ov, fence, signal_value)
            }
            PreparedOverlayWork::Mesh(ov) => {
                self.commit_prepared_mesh_overlays(inner, ov, fence, signal_value)
            }
        }
    }

    fn record_end_timestamp(
        &self,
        cmd: CommandListId,
        ts_slot: Option<TimestampRecordSlot>,
    ) -> Result<(), RecordError> {
        if let Some(ts) = ts_slot {
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query + 1)
                .map_err(RecordError::Guest)?;
            self.host
                .barriers(
                    cmd,
                    &[Barrier::buffer(
                        ts.readback_buf,
                        ts.buf_before,
                        ResourceState::CopyDest,
                    )],
                )
                .map_err(RecordError::Guest)?;
            self.host
                .resolve_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                    ts.dst_addr,
                )
                .map_err(RecordError::Guest)?;
        }
        Ok(())
    }

    fn record_clear_and_overlays(
        &self,
        cmd: CommandListId,
        dst_tex: TextureId,
        dst_view: TextureViewId,
        overlays: Option<&PreparedOverlayWork>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| ov.has_work());

        self.host
            .begin_command_list(cmd)
            .map_err(RecordError::Guest)?;

        let mut pre = Vec::with_capacity(1 + MAX_NATIVE_OVERLAY_LAYERS);
        pre.push(Barrier::texture(
            dst_tex,
            whole,
            ResourceState::Present,
            ResourceState::RenderTarget,
        ));
        if let Some(ov) = active_overlays {
            ov.push_barriers_to_copy_dest(&mut pre);
        }
        self.host
            .barriers(cmd, &pre)
            .map_err(if active_overlays.is_some() {
                RecordError::Overlay
            } else {
                RecordError::Guest
            })?;

        if let Some(ov) = active_overlays
            && ov.has_uploads()
        {
            ov.record_uploads(&self.host, cmd)
                .map_err(RecordError::Overlay)?;
            let mut mid = Vec::new();
            ov.push_barriers_to_shader_resource(&mut mid);
            if !mid.is_empty() {
                self.host
                    .barriers(cmd, &mid)
                    .map_err(RecordError::Overlay)?;
            }
        }

        let colors = [ColorAttachment {
            view: dst_view,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear: BLACK_CLEAR,
        }];
        let pass = RenderPassDesc {
            colors: &colors,
            depth: None,
            area: None,
        };
        self.host
            .begin_render_pass(cmd, &pass)
            .map_err(RecordError::Guest)?;
        if let Some(ov) = active_overlays
            && ov.has_draws()
        {
            ov.record_draws(self, cmd).map_err(RecordError::Overlay)?;
        }
        self.host.end_render_pass(cmd).map_err(RecordError::Guest)?;

        let post = [Barrier::texture(
            dst_tex,
            whole,
            ResourceState::RenderTarget,
            ResourceState::Present,
        )];
        self.host.barriers(cmd, &post).map_err(RecordError::Guest)?;
        self.host
            .end_command_list(cmd)
            .map_err(RecordError::Guest)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_direct_copy(
        &self,
        cmd: CommandListId,
        ts_slot: Option<TimestampRecordSlot>,
        src_tex: TextureId,
        width: u32,
        height: u32,
        src_state: ResourceState,
        dst_tex: TextureId,
        dst_view: Option<TextureViewId>,
        overlays: Option<&PreparedOverlayWork>,
        retained: Option<RetainedCopyTarget>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| ov.has_work());
        let draw_overlays = active_overlays.filter(|ov| ov.has_draws() && dst_view.is_some());
        let restore_state = if src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            src_state
        };

        let mut guest_pre = Vec::with_capacity(2);
        if src_state != ResourceState::CopySource {
            guest_pre.push(Barrier::texture(
                src_tex,
                whole,
                src_state,
                ResourceState::CopySource,
            ));
        }
        guest_pre.push(Barrier::texture(
            dst_tex,
            whole,
            ResourceState::Present,
            ResourceState::CopyDest,
        ));

        let copy = TextureCopy {
            src: TextureSubresource::whole(src_tex, TextureAspect::Color),
            dst: TextureSubresource::whole(dst_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(width, height),
        };

        self.host
            .begin_command_list(cmd)
            .map_err(RecordError::Guest)?;
        if let Some(ts) = ts_slot {
            self.host
                .reset_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                )
                .map_err(RecordError::Guest)?;
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query)
                .map_err(RecordError::Guest)?;
        }
        self.host
            .barriers(cmd, &guest_pre)
            .map_err(RecordError::Guest)?;
        self.host
            .copy_texture(cmd, &copy)
            .map_err(RecordError::Guest)?;

        // End guest GPU present timestamp bracket strictly before retained-frame copies,
        // overlay uploads, and overlay draws so active overlays never contaminate `Present GPU`.
        self.record_end_timestamp(cmd, ts_slot)?;

        // Refresh the presenter-owned retained copy from the acquired swapchain image BEFORE
        // drawing overlays so the retained frame never bakes in the old overlays.
        let dst_state_after_copy = if let Some(ret) = retained {
            let mut to_ret = Vec::with_capacity(2);
            to_ret.push(Barrier::texture(
                dst_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::CopySource,
            ));
            if ret.state_before != ResourceState::CopyDest {
                to_ret.push(Barrier::texture(
                    ret.texture,
                    whole,
                    ret.state_before,
                    ResourceState::CopyDest,
                ));
            }
            self.host
                .barriers(cmd, &to_ret)
                .map_err(RecordError::Overlay)?;
            let retain_copy = TextureCopy {
                src: TextureSubresource::whole(dst_tex, TextureAspect::Color),
                dst: TextureSubresource::whole(ret.texture, TextureAspect::Color),
                extent: Extent3::texture_2d(width, height),
            };
            self.host
                .copy_texture(cmd, &retain_copy)
                .map_err(RecordError::Overlay)?;
            ResourceState::CopySource
        } else {
            ResourceState::CopyDest
        };

        if let Some(ov) = active_overlays
            && ov.has_uploads()
        {
            let mut up_pre = Vec::new();
            ov.push_barriers_to_copy_dest(&mut up_pre);
            if !up_pre.is_empty() {
                self.host
                    .barriers(cmd, &up_pre)
                    .map_err(RecordError::Overlay)?;
            }
            ov.record_uploads(&self.host, cmd)
                .map_err(RecordError::Overlay)?;
        }

        if let (Some(ov), Some(view)) = (draw_overlays, dst_view) {
            let mut mid = Vec::with_capacity(3 + MAX_NATIVE_OVERLAY_LAYERS);
            if src_state != ResourceState::CopySource {
                mid.push(Barrier::texture(
                    src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_state,
                ));
            }
            mid.push(Barrier::texture(
                dst_tex,
                whole,
                dst_state_after_copy,
                ResourceState::RenderTarget,
            ));
            if let Some(ret) = retained {
                mid.push(Barrier::texture(
                    ret.texture,
                    whole,
                    ResourceState::CopyDest,
                    ResourceState::CopySource,
                ));
            }
            if ov.has_uploads() {
                ov.push_barriers_to_shader_resource(&mut mid);
            }
            self.host
                .barriers(cmd, &mid)
                .map_err(RecordError::Overlay)?;

            let colors = [ColorAttachment::load(view)];
            let pass = RenderPassDesc {
                colors: &colors,
                depth: None,
                area: None,
            };
            self.host
                .begin_render_pass(cmd, &pass)
                .map_err(RecordError::Overlay)?;
            ov.record_draws(self, cmd).map_err(RecordError::Overlay)?;
            self.host
                .end_render_pass(cmd)
                .map_err(RecordError::Overlay)?;

            self.host
                .barriers(
                    cmd,
                    &[Barrier::texture(
                        dst_tex,
                        whole,
                        ResourceState::RenderTarget,
                        ResourceState::Present,
                    )],
                )
                .map_err(RecordError::Overlay)?;
        } else {
            let mut post = Vec::with_capacity(3);
            if src_state != ResourceState::CopySource {
                post.push(Barrier::texture(
                    src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_state,
                ));
            }
            post.push(Barrier::texture(
                dst_tex,
                whole,
                dst_state_after_copy,
                ResourceState::Present,
            ));
            if let Some(ret) = retained {
                post.push(Barrier::texture(
                    ret.texture,
                    whole,
                    ResourceState::CopyDest,
                    ResourceState::CopySource,
                ));
            }
            if let Some(ov) = active_overlays
                && ov.has_uploads()
            {
                ov.push_barriers_to_shader_resource(&mut post);
            }
            self.host.barriers(cmd, &post).map_err(
                if retained.is_some() || active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                },
            )?;
        }

        self.host
            .end_command_list(cmd)
            .map_err(RecordError::Guest)?;
        Ok(())
    }

    fn get_or_create_src_view_slot(
        &self,
        blit: &mut BlitPipelineState,
        texture: TextureId,
        format: Format,
    ) -> GpuResult<u32> {
        if let Some(entry) = blit
            .src_views
            .iter()
            .find(|e| e.texture == texture && e.format == format)
        {
            return Ok(entry.heap_slot);
        }

        // Create the replacement view before evicting or assigning a slot so a failed
        // `create_texture_view` leaves the cache intact and never creates slot collisions.
        let view = self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))?;

        let (slot, evict_idx) = if blit.src_views.len() < MAX_CACHED_SRC_VIEWS {
            let free_slot = (0..MAX_CACHED_SRC_VIEWS as u32)
                .find(|s| blit.src_views.iter().all(|e| e.heap_slot != *s))
                .expect("free SRV heap slot when src_views.len() < MAX_CACHED_SRC_VIEWS");
            (free_slot, None)
        } else {
            let evict_idx = blit.next_evict_slot % MAX_CACHED_SRC_VIEWS;
            let slot = blit.src_views[evict_idx].heap_slot;
            // Evicting a cached slot could touch an in-flight view or descriptor; wait once here
            // (never on steady-state frames).
            let _ = self.host.wait_idle();
            (slot, Some(evict_idx))
        };

        if let Err(err) =
            self.host
                .write_descriptors(blit.srv_heap, slot, &[Descriptor::Texture(view)])
        {
            self.host.destroy_texture_view(view);
            return Err(err);
        }
        self.host.descriptors_written(DescriptorRange {
            heap: blit.srv_heap,
            first: slot,
            count: 1,
        });

        if let Some(evict_idx) = evict_idx {
            let old = blit.src_views.remove(evict_idx);
            self.host.destroy_texture_view(old.view);
            blit.next_evict_slot = (evict_idx + 1) % MAX_CACHED_SRC_VIEWS;
        }
        blit.src_views.push(CachedSrcView {
            texture,
            format,
            view,
            heap_slot: slot,
        });
        Ok(slot)
    }

    fn ensure_staging_texture(
        &self,
        blit: &mut BlitPipelineState,
        width: u32,
        height: u32,
        format: Format,
    ) -> GpuResult<(TextureId, u32, ResourceState)> {
        if let Some(ref staging) = blit.staging {
            if staging.width == width && staging.height == height && staging.format == format {
                return Ok((staging.texture, staging.heap_slot, staging.state));
            }
            let _ = self.host.wait_idle();
            if let Some(old) = blit.staging.take() {
                self.host.destroy_texture_view(old.view);
                self.host.destroy_texture(old.texture);
            }
        }

        let heap_slot = MAX_CACHED_SRC_VIEWS as u32;
        let tex_desc = TextureDesc::texture_2d(
            width,
            height,
            format,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(ResourceState::ShaderResource);
        let texture = self.host.create_texture(&tex_desc)?;
        let view = match self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))
        {
            Ok(v) => v,
            Err(err) => {
                self.host.destroy_texture(texture);
                return Err(err);
            }
        };
        if let Err(err) =
            self.host
                .write_descriptors(blit.srv_heap, heap_slot, &[Descriptor::Texture(view)])
        {
            self.host.destroy_texture_view(view);
            self.host.destroy_texture(texture);
            return Err(err);
        }
        self.host.descriptors_written(DescriptorRange {
            heap: blit.srv_heap,
            first: heap_slot,
            count: 1,
        });
        blit.staging = Some(StagingBlitTexture {
            texture,
            view,
            width,
            height,
            format,
            heap_slot,
            state: ResourceState::ShaderResource,
        });
        Ok((texture, heap_slot, ResourceState::ShaderResource))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_blit(
        &self,
        inner: &mut PresenterInner,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_usage: TextureUsage,
        src_state: ResourceState,
        dst_tex: TextureId,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
    ) -> GpuResult<PreparedBlit> {
        let viewport = compute_letterbox_viewport(src_w, src_h, dst_w, dst_h)
            .ok_or(GpuError::InvalidArgument("zero blit viewport extent"))?;
        let scissor = scissor_for_viewport(viewport, dst_w, dst_h);

        self.ensure_blit_pipeline(inner, dst_fmt)?;
        let dst_view = self.get_or_create_swapchain_view(inner, dst_tex, dst_fmt)?;

        let sample_fmt = blit_sample_format(src_fmt, dst_fmt);
        let use_staging = !src_usage.sampled;
        if use_staging && !src_usage.copy_source {
            return Err(GpuError::Unsupported(
                "presented texture lacks sampled and copy_source usage",
            ));
        }

        let blit = inner
            .blit
            .as_mut()
            .ok_or(GpuError::InvalidArgument("blit pipeline unavailable"))?;

        let (srv_heap, pipeline, srv_slot, staging_info) = if use_staging {
            let (st_tex, st_slot, st_state) =
                self.ensure_staging_texture(blit, src_w, src_h, sample_fmt)?;
            (
                blit.srv_heap,
                blit.pipeline,
                st_slot,
                Some((st_tex, st_state)),
            )
        } else {
            match self.get_or_create_src_view_slot(blit, src_tex, sample_fmt) {
                Ok(slot) => (blit.srv_heap, blit.pipeline, slot, None),
                // If a host forbids sRGB->linear view reinterpretation on a sampled texture,
                // preserve raw encoded bytes via a linear-partner staging texture copy.
                Err(_) if src_fmt.is_srgb() && sample_fmt != src_fmt && src_usage.copy_source => {
                    let (st_tex, st_slot, st_state) =
                        self.ensure_staging_texture(blit, src_w, src_h, sample_fmt)?;
                    (
                        blit.srv_heap,
                        blit.pipeline,
                        st_slot,
                        Some((st_tex, st_state)),
                    )
                }
                Err(err) => return Err(err),
            }
        };

        Ok(PreparedBlit {
            viewport,
            scissor,
            dst_tex,
            dst_view,
            dst_w,
            dst_h,
            src_tex,
            src_w,
            src_h,
            src_state,
            srv_heap,
            pipeline,
            srv_slot,
            staging_info,
        })
    }

    fn record_blit(
        &self,
        cmd: CommandListId,
        ts_slot: Option<TimestampRecordSlot>,
        blit: &PreparedBlit,
        overlays: Option<&PreparedOverlayWork>,
        retained: Option<RetainedCopyTarget>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| ov.has_work());
        let restore_src = if blit.src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            blit.src_state
        };

        self.host
            .begin_command_list(cmd)
            .map_err(RecordError::Guest)?;
        if let Some(ts) = ts_slot {
            self.host
                .reset_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                )
                .map_err(RecordError::Guest)?;
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query)
                .map_err(RecordError::Guest)?;
        }

        if let Some((st_tex, st_state)) = blit.staging_info {
            let mut pre = Vec::with_capacity(3);
            if blit.src_state != ResourceState::CopySource {
                pre.push(Barrier::texture(
                    blit.src_tex,
                    whole,
                    blit.src_state,
                    ResourceState::CopySource,
                ));
            }
            pre.push(Barrier::texture(
                st_tex,
                whole,
                st_state,
                ResourceState::CopyDest,
            ));
            pre.push(Barrier::texture(
                blit.dst_tex,
                whole,
                ResourceState::Present,
                ResourceState::RenderTarget,
            ));
            self.host.barriers(cmd, &pre).map_err(RecordError::Guest)?;

            let copy = TextureCopy {
                src: TextureSubresource::whole(blit.src_tex, TextureAspect::Color),
                dst: TextureSubresource::whole(st_tex, TextureAspect::Color),
                extent: Extent3::texture_2d(blit.src_w, blit.src_h),
            };
            self.host
                .copy_texture(cmd, &copy)
                .map_err(RecordError::Guest)?;

            let mut mid = Vec::with_capacity(2);
            mid.push(Barrier::texture(
                st_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ));
            if blit.src_state != ResourceState::CopySource {
                mid.push(Barrier::texture(
                    blit.src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_src,
                ));
            }
            self.host.barriers(cmd, &mid).map_err(RecordError::Guest)?;
        } else {
            let mut pre = Vec::with_capacity(2);
            if blit.src_state != ResourceState::ShaderResource {
                pre.push(Barrier::texture(
                    blit.src_tex,
                    whole,
                    blit.src_state,
                    ResourceState::ShaderResource,
                ));
            }
            pre.push(Barrier::texture(
                blit.dst_tex,
                whole,
                ResourceState::Present,
                ResourceState::RenderTarget,
            ));
            self.host.barriers(cmd, &pre).map_err(RecordError::Guest)?;
        }

        let colors = [ColorAttachment {
            view: blit.dst_view,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear: BLACK_CLEAR,
        }];
        let pass = RenderPassDesc {
            colors: &colors,
            depth: None,
            area: None,
        };
        self.host
            .begin_render_pass(cmd, &pass)
            .map_err(RecordError::Guest)?;
        self.host
            .bind_graphics_pipeline(cmd, blit.pipeline)
            .map_err(RecordError::Guest)?;
        let srv_ranges = [DescriptorRange {
            heap: blit.srv_heap,
            first: blit.srv_slot,
            count: 1,
        }];
        self.host
            .set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))
            .map_err(RecordError::Guest)?;
        self.host
            .set_viewports(cmd, &[blit.viewport])
            .map_err(RecordError::Guest)?;
        self.host
            .set_scissors(cmd, &[blit.scissor])
            .map_err(RecordError::Guest)?;
        self.host
            .draw(cmd, DrawArgs::new(3))
            .map_err(RecordError::Guest)?;
        self.host.end_render_pass(cmd).map_err(RecordError::Guest)?;

        // End guest GPU present timestamp bracket strictly before retained-frame copies,
        // overlay uploads, and overlay draws so active overlays never contaminate `Present GPU`.
        self.record_end_timestamp(cmd, ts_slot)?;

        // Refresh the retained frame from the guest swapchain image BEFORE drawing overlays so
        // the retained copy never bakes in old overlays.
        let mut dst_final_state = if let Some(ret) = retained {
            let mut to_copy = Vec::with_capacity(2);
            to_copy.push(Barrier::texture(
                blit.dst_tex,
                whole,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ));
            if ret.state_before != ResourceState::CopyDest {
                to_copy.push(Barrier::texture(
                    ret.texture,
                    whole,
                    ret.state_before,
                    ResourceState::CopyDest,
                ));
            }
            self.host
                .barriers(cmd, &to_copy)
                .map_err(RecordError::Overlay)?;
            let retain_copy = TextureCopy {
                src: TextureSubresource::whole(blit.dst_tex, TextureAspect::Color),
                dst: TextureSubresource::whole(ret.texture, TextureAspect::Color),
                extent: Extent3::texture_2d(blit.dst_w, blit.dst_h),
            };
            self.host
                .copy_texture(cmd, &retain_copy)
                .map_err(RecordError::Overlay)?;
            ResourceState::CopySource
        } else {
            ResourceState::RenderTarget
        };

        if let Some(ov) = active_overlays {
            if ov.has_uploads() {
                let mut up_pre = Vec::new();
                ov.push_barriers_to_copy_dest(&mut up_pre);
                if !up_pre.is_empty() {
                    self.host
                        .barriers(cmd, &up_pre)
                        .map_err(RecordError::Overlay)?;
                }
                ov.record_uploads(&self.host, cmd)
                    .map_err(RecordError::Overlay)?;
            }

            let mut ov_mid = Vec::new();
            if let Some(ret) = retained {
                ov_mid.push(Barrier::texture(
                    ret.texture,
                    whole,
                    ResourceState::CopyDest,
                    ResourceState::CopySource,
                ));
            }
            if ov.has_draws() && dst_final_state != ResourceState::RenderTarget {
                ov_mid.push(Barrier::texture(
                    blit.dst_tex,
                    whole,
                    dst_final_state,
                    ResourceState::RenderTarget,
                ));
            }
            if ov.has_uploads() {
                ov.push_barriers_to_shader_resource(&mut ov_mid);
            }
            if !ov_mid.is_empty() {
                self.host
                    .barriers(cmd, &ov_mid)
                    .map_err(RecordError::Overlay)?;
            }

            if ov.has_draws() {
                if retained.is_none() {
                    if self.host.features().global_barriers {
                        self.host
                            .global_barriers(
                                cmd,
                                &[GlobalBarrier::new(
                                    SyncStages::RENDER_TARGET,
                                    MemoryAccess::RENDER_TARGET_WRITE,
                                    SyncStages::RENDER_TARGET,
                                    MemoryAccess::RENDER_TARGET_READ
                                        | MemoryAccess::RENDER_TARGET_WRITE,
                                )],
                            )
                            .map_err(RecordError::Overlay)?;
                    } else {
                        self.host
                            .barriers(
                                cmd,
                                &[
                                    Barrier::texture(
                                        blit.dst_tex,
                                        whole,
                                        ResourceState::RenderTarget,
                                        ResourceState::Common,
                                    ),
                                    Barrier::texture(
                                        blit.dst_tex,
                                        whole,
                                        ResourceState::Common,
                                        ResourceState::RenderTarget,
                                    ),
                                ],
                            )
                            .map_err(RecordError::Overlay)?;
                    }
                }
                let ov_colors = [ColorAttachment::load(blit.dst_view)];
                let ov_pass = RenderPassDesc {
                    colors: &ov_colors,
                    depth: None,
                    area: None,
                };
                self.host
                    .begin_render_pass(cmd, &ov_pass)
                    .map_err(RecordError::Overlay)?;
                ov.record_draws(self, cmd).map_err(RecordError::Overlay)?;
                self.host
                    .end_render_pass(cmd)
                    .map_err(RecordError::Overlay)?;
                dst_final_state = ResourceState::RenderTarget;
            }
        } else if let Some(ret) = retained {
            self.host
                .barriers(
                    cmd,
                    &[Barrier::texture(
                        ret.texture,
                        whole,
                        ResourceState::CopyDest,
                        ResourceState::CopySource,
                    )],
                )
                .map_err(RecordError::Overlay)?;
        }

        let mut post = Vec::with_capacity(2);
        if blit.staging_info.is_none() && blit.src_state != ResourceState::ShaderResource {
            post.push(Barrier::texture(
                blit.src_tex,
                whole,
                ResourceState::ShaderResource,
                restore_src,
            ));
        }
        post.push(Barrier::texture(
            blit.dst_tex,
            whole,
            dst_final_state,
            ResourceState::Present,
        ));
        self.host.barriers(cmd, &post).map_err(RecordError::Guest)?;
        self.host
            .end_command_list(cmd)
            .map_err(RecordError::Guest)?;
        Ok(())
    }
}

enum RecordError {
    Guest(GpuError),
    Overlay(GpuError),
}

impl RecordError {
    fn into_gpu_error(self) -> GpuError {
        match self {
            Self::Guest(e) | Self::Overlay(e) => e,
        }
    }
}

#[derive(Clone, Copy)]
struct RetainedCopyTarget {
    texture: TextureId,
    state_before: ResourceState,
}

struct PreparedBlit {
    viewport: Viewport,
    scissor: ScissorRect,
    dst_tex: TextureId,
    dst_view: TextureViewId,
    dst_w: u32,
    dst_h: u32,
    src_tex: TextureId,
    src_w: u32,
    src_h: u32,
    src_state: ResourceState,
    srv_heap: DescriptorHeapId,
    pipeline: GraphicsPipelineId,
    srv_slot: u32,
    staging_info: Option<(TextureId, ResourceState)>,
}
