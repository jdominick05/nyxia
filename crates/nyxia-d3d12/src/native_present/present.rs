use std::sync::atomic::Ordering;

use gantry_host_api::command::{
    Barrier, ColorAttachment, DescriptorTable, DrawArgs, Extent3, LoadOp, RenderPassDesc,
    ScissorRect, StoreOp, SubmitDesc, TextureCopy, TextureSubresource, Viewport,
};
use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::query::QueryRange;
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::swapchain::PresentResult;
use gantry_host_api::{
    CommandListId, DescriptorHeapId, GpuError, GpuResult, GraphicsPipelineId, TextureId,
    TextureViewId,
};

use super::overlay::PreparedOverlayFrame;
use super::shaders::{BlitPipelineState, CachedSrcView, StagingBlitTexture};
use super::swapchain::{TIMESTAMP_QUERIES_PER_SLOT, TimestampRecordSlot};
use super::{
    BLACK_CLEAR, MAX_CACHED_SRC_VIEWS, MAX_NATIVE_OVERLAY_LAYERS, NativeSwapchainPresenter,
    PresenterInner, blit_sample_format, compute_letterbox_viewport, linear_partner_format,
    scissor_for_viewport,
};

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
        if src_w == 0 || src_h == 0 {
            return Err(GpuError::InvalidArgument(
                "presented texture dimensions must be non-zero",
            ));
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());

        // Apply any queued resize request before acquiring.
        if self.resize_pending.swap(false, Ordering::AcqRel) {
            let packed = self.pending_extent.load(Ordering::Acquire);
            let req_w = (packed >> 32) as u32;
            let req_h = packed as u32;
            self.resize_locked(&mut inner, req_w, req_h)?;
        } else if inner.needs_resize
            && inner.last_nonzero_extent.0 > 0
            && inner.last_nonzero_extent.1 > 0
        {
            let (w, h) = inner.last_nonzero_extent;
            self.resize_locked(&mut inner, w, h)?;
        }

        if inner.info.is_empty() {
            return Ok((
                PresentResult {
                    out_of_date: true,
                    suboptimal: false,
                },
                false,
            ));
        }

        // Acquire the next swapchain image, recovering once from `OutOfDate`.
        let acquired = match self.host.acquire_next_image(inner.swapchain, None) {
            Ok(img) => img,
            Err(GpuError::OutOfDate) => {
                let (w, h) = if self.resize_pending.swap(false, Ordering::AcqRel) {
                    let packed = self.pending_extent.load(Ordering::Acquire);
                    ((packed >> 32) as u32, packed as u32)
                } else {
                    inner.last_nonzero_extent
                };
                if w == 0 || h == 0 {
                    return Ok((
                        PresentResult {
                            out_of_date: true,
                            suboptimal: false,
                        },
                        false,
                    ));
                }
                self.resize_locked(&mut inner, w, h)?;
                if inner.info.is_empty() {
                    return Ok((
                        PresentResult {
                            out_of_date: true,
                            suboptimal: false,
                        },
                        false,
                    ));
                }
                match self.host.acquire_next_image(inner.swapchain, None) {
                    Ok(img) => img,
                    Err(GpuError::OutOfDate) => {
                        return Ok((
                            PresentResult {
                                out_of_date: true,
                                suboptimal: false,
                            },
                            false,
                        ));
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(err) => return Err(err),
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

        let mut prepared_overlays = self.prepare_overlays(
            &mut inner,
            &overlay_layers,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
        );

        let record_result = if use_direct_copy {
            let direct_dst_view = if prepared_overlays.is_some() {
                match self.get_or_create_swapchain_view(&mut inner, acquired.texture, dst_fmt) {
                    Ok(view) => Some(view),
                    Err(_) => {
                        self.discard_prepared_overlays(prepared_overlays.take());
                        self.overlay_compositor_ready
                            .store(false, Ordering::Release);
                        None
                    }
                }
            } else {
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
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.discard_prepared_overlays(prepared_overlays.take());
                    self.overlay_compositor_ready
                        .store(false, Ordering::Release);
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
                    self.discard_prepared_overlays(prepared_overlays.take());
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
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.discard_prepared_overlays(prepared_overlays.take());
                    self.overlay_compositor_ready
                        .store(false, Ordering::Release);
                    self.record_blit(cmd_list, ts_slot, &prepared_blit, None)
                        .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        };

        if let Err(err) = record_result {
            self.discard_prepared_overlays(prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        if let Err(err) = self
            .host
            .submit(&SubmitDesc::new(&[cmd_list]).signalling(fence, signal_value))
        {
            self.discard_prepared_overlays(prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        inner.cmd_ring.commit(acquired_slot);
        if let (Some(idx), Some(ts)) = (ring_index, inner.timestamps.as_mut()) {
            ts.mark_submitted(idx);
        }
        if let Some(prepared) = prepared_overlays {
            self.commit_prepared_overlays(&mut inner, prepared, fence, signal_value);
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
        overlays: Option<&PreparedOverlayFrame>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| !ov.draws.is_empty() && dst_view.is_some());
        let restore_state = if src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            src_state
        };

        let mut pre = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
        if src_state != ResourceState::CopySource {
            pre.push(Barrier::texture(
                src_tex,
                whole,
                src_state,
                ResourceState::CopySource,
            ));
        }
        pre.push(Barrier::texture(
            dst_tex,
            whole,
            ResourceState::Present,
            ResourceState::CopyDest,
        ));
        if let Some(ov) = active_overlays {
            for up in &ov.uploads {
                pre.push(Barrier::texture(
                    up.texture,
                    whole,
                    up.state_before,
                    ResourceState::CopyDest,
                ));
            }
        }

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
            .barriers(cmd, &pre)
            .map_err(if active_overlays.is_some() {
                RecordError::Overlay
            } else {
                RecordError::Guest
            })?;
        self.host
            .copy_texture(cmd, &copy)
            .map_err(RecordError::Guest)?;

        if let (Some(ov), Some(view)) = (active_overlays, dst_view) {
            for up in &ov.uploads {
                self.host
                    .copy_buffer_to_texture(cmd, &up.copy)
                    .map_err(RecordError::Overlay)?;
            }
            let mut mid = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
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
                ResourceState::CopyDest,
                ResourceState::RenderTarget,
            ));
            for up in &ov.uploads {
                mid.push(Barrier::texture(
                    up.texture,
                    whole,
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource,
                ));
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
            self.record_overlay_draws(cmd, ov)
                .map_err(RecordError::Overlay)?;
            self.host
                .end_render_pass(cmd)
                .map_err(RecordError::Overlay)?;

            let mut post = Vec::with_capacity(2);
            post.push(Barrier::texture(
                dst_tex,
                whole,
                ResourceState::RenderTarget,
                ResourceState::Present,
            ));
            if let Some(ts) = ts_slot {
                post.push(Barrier::buffer(
                    ts.readback_buf,
                    ts.buf_before,
                    ResourceState::CopyDest,
                ));
            }
            self.host
                .barriers(cmd, &post)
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
                ResourceState::CopyDest,
                ResourceState::Present,
            ));
            if let Some(ts) = ts_slot {
                post.push(Barrier::buffer(
                    ts.readback_buf,
                    ts.buf_before,
                    ResourceState::CopyDest,
                ));
            }
            self.host.barriers(cmd, &post).map_err(RecordError::Guest)?;
        }

        if let Some(ts) = ts_slot {
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query + 1)
                .map_err(RecordError::Guest)?;
            self.host
                .resolve_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                    ts.dst_addr,
                )
                .map_err(RecordError::Guest)?;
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
        overlays: Option<&PreparedOverlayFrame>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| !ov.draws.is_empty());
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
            let mut pre = Vec::with_capacity(3 + MAX_NATIVE_OVERLAY_LAYERS);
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
            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    pre.push(Barrier::texture(
                        up.texture,
                        whole,
                        up.state_before,
                        ResourceState::CopyDest,
                    ));
                }
            }
            self.host
                .barriers(cmd, &pre)
                .map_err(if active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                })?;

            let copy = TextureCopy {
                src: TextureSubresource::whole(blit.src_tex, TextureAspect::Color),
                dst: TextureSubresource::whole(st_tex, TextureAspect::Color),
                extent: Extent3::texture_2d(blit.src_w, blit.src_h),
            };
            self.host
                .copy_texture(cmd, &copy)
                .map_err(RecordError::Guest)?;

            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    self.host
                        .copy_buffer_to_texture(cmd, &up.copy)
                        .map_err(RecordError::Overlay)?;
                }
            }

            let mut mid = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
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
            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    mid.push(Barrier::texture(
                        up.texture,
                        whole,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    ));
                }
            }
            self.host
                .barriers(cmd, &mid)
                .map_err(if active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                })?;
        } else {
            let mut pre = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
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
            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    pre.push(Barrier::texture(
                        up.texture,
                        whole,
                        up.state_before,
                        ResourceState::CopyDest,
                    ));
                }
            }
            self.host
                .barriers(cmd, &pre)
                .map_err(if active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                })?;

            if let Some(ov) = active_overlays
                && !ov.uploads.is_empty()
            {
                for up in &ov.uploads {
                    self.host
                        .copy_buffer_to_texture(cmd, &up.copy)
                        .map_err(RecordError::Overlay)?;
                }
                let mut mid = Vec::with_capacity(ov.uploads.len());
                for up in &ov.uploads {
                    mid.push(Barrier::texture(
                        up.texture,
                        whole,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    ));
                }
                self.host
                    .barriers(cmd, &mid)
                    .map_err(RecordError::Overlay)?;
            }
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
        if let Some(ov) = active_overlays {
            self.record_overlay_draws(cmd, ov)
                .map_err(RecordError::Overlay)?;
        }
        self.host.end_render_pass(cmd).map_err(RecordError::Guest)?;

        let mut post = Vec::with_capacity(3);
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
            ResourceState::RenderTarget,
            ResourceState::Present,
        ));
        if let Some(ts) = ts_slot {
            post.push(Barrier::buffer(
                ts.readback_buf,
                ts.buf_before,
                ResourceState::CopyDest,
            ));
        }
        self.host.barriers(cmd, &post).map_err(RecordError::Guest)?;
        if let Some(ts) = ts_slot {
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query + 1)
                .map_err(RecordError::Guest)?;
            self.host
                .resolve_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                    ts.dst_addr,
                )
                .map_err(RecordError::Guest)?;
        }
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

struct PreparedBlit {
    viewport: Viewport,
    scissor: ScissorRect,
    dst_tex: TextureId,
    dst_view: TextureViewId,
    src_tex: TextureId,
    src_w: u32,
    src_h: u32,
    src_state: ResourceState,
    srv_heap: DescriptorHeapId,
    pipeline: GraphicsPipelineId,
    srv_slot: u32,
    staging_info: Option<(TextureId, ResourceState)>,
}
