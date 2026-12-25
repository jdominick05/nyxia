use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::command::{
    BufferTextureCopy, DescriptorTable, DrawArgs, Extent3, ScissorRect, TextureSubresource,
    Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    BlendState, CullMode, DepthState, FillMode, FrontFace, GraphicsPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage, StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureAspect, TextureDesc,
    TextureUsage, TextureViewDesc,
};
use gantry_host_api::{
    BufferId, CommandListId, DescriptorHeapId, FenceId, GpuError, GpuResult, GraphicsPipelineId,
    HostGpu, RootSignatureId, TextureId, TextureViewId,
};

use super::swapchain::PRESENTER_CMD_RING_SLOTS;
use super::{
    MAX_NATIVE_OVERLAY_LAYERS, MAX_OVERLAY_DIM, NativeOverlayLayer, NativeSwapchainPresenter,
    OVERLAY_SRV_HEAP_SLOTS, OVERLAY_UPLOAD_ALIGN, OVERLAY_UPLOAD_MIN_BYTES, PresenterInner,
    blit_fragment_spirv, blit_vertex_spirv,
};

/// Compute the 1:1 texel-to-pixel `(Viewport, ScissorRect)` pair for drawing an overlay subrect
/// uploaded at `(0, 0)..(layer_w, layer_h)` inside a grow-only `(tex_w, tex_h)` texture onto a
/// `(dst_w, dst_h)` swapchain image.
///
/// The viewport spans `(x, y, tex_w, tex_h)` so the fullscreen triangle's `[0, 1]^2` UVs map 1:1
/// onto texel centers of the backing texture, while the scissor clips strictly to the intersection
/// of `[x, x + layer_w) x [y, y + layer_h)` with `[0, dst_w) x [0, dst_h)`. Returns `None` when
/// empty, completely off-screen, or out of safe viewport bounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_overlay_draw_rects(
    x: i32,
    y: i32,
    layer_w: u32,
    layer_h: u32,
    tex_w: u32,
    tex_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Option<(Viewport, ScissorRect)> {
    if layer_w == 0
        || layer_h == 0
        || tex_w == 0
        || tex_h == 0
        || dst_w == 0
        || dst_h == 0
        || tex_w < layer_w
        || tex_h < layer_h
        || tex_w > MAX_OVERLAY_DIM
        || tex_h > MAX_OVERLAY_DIM
    {
        return None;
    }
    let max_coord = MAX_OVERLAY_DIM as i32;
    if x < -max_coord || y < -max_coord || x > max_coord || y > max_coord {
        return None;
    }
    let x0 = i64::from(x).clamp(0, i64::from(dst_w));
    let y0 = i64::from(y).clamp(0, i64::from(dst_h));
    let x1 = (i64::from(x) + i64::from(layer_w)).clamp(0, i64::from(dst_w));
    let y1 = (i64::from(y) + i64::from(layer_h)).clamp(0, i64::from(dst_h));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let viewport = Viewport {
        x: x as f32,
        y: y as f32,
        width: tex_w as f32,
        height: tex_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = ScissorRect {
        x: x0 as i32,
        y: y0 as i32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    Some((viewport, scissor))
}

/// GPU-resident grow-only RGBA8 texture backing one active overlay slot.
struct OverlaySlotGpu {
    texture: TextureId,
    view: TextureViewId,
    tex_w: u32,
    tex_h: u32,
    heap_slot: u32,
    state: ResourceState,
    has_uploaded: bool,
    uploaded_generation: u64,
    uploaded_width: u32,
    uploaded_height: u32,
}

/// Reusable grow-only `MemoryClass::Upload` staging buffer owned by one cmd-ring slot.
struct OverlayUploadBuf {
    buffer: BufferId,
    capacity: u64,
}

/// Overlay texture/view/SRV-slot or upload buffer awaiting GPU fence retirement before destruction.
struct RetiredOverlayResource {
    texture: Option<TextureId>,
    view: Option<TextureViewId>,
    heap_slot: Option<u32>,
    buffer: Option<BufferId>,
    wait_fences: Vec<(FenceId, u64)>,
}

impl RetiredOverlayResource {
    fn is_reapable(&self, host: &Arc<dyn HostGpu>) -> bool {
        self.wait_fences.iter().all(|&(fence, val)| {
            val == 0
                || match host.fence_value(fence) {
                    Ok(v) => v >= val,
                    Err(GpuError::InvalidHandle | GpuError::DeviceLost) => true,
                    Err(_) => false,
                }
        })
    }

    fn destroy(self, host: &Arc<dyn HostGpu>, free_slots: &mut Vec<u32>) {
        if let Some(view) = self.view {
            host.destroy_texture_view(view);
        }
        if let Some(tex) = self.texture {
            host.destroy_texture(tex);
        }
        if let Some(buf) = self.buffer {
            host.destroy_buffer(buf);
        }
        if let Some(slot) = self.heap_slot {
            free_slots.push(slot);
        }
    }
}

/// Alpha-blended fullscreen-triangle overlay compositor state owned by [`NativeSwapchainPresenter`].
pub(super) struct OverlayCompositorState {
    root_sig: RootSignatureId,
    pub(super) pipeline: GraphicsPipelineId,
    pipeline_format: Format,
    pub(super) srv_heap: DescriptorHeapId,
    free_slots: Vec<u32>,
    slots: [Option<OverlaySlotGpu>; MAX_NATIVE_OVERLAY_LAYERS],
    ring_upload_bufs: [Option<OverlayUploadBuf>; PRESENTER_CMD_RING_SLOTS],
    retired: Vec<RetiredOverlayResource>,
}

impl OverlayCompositorState {
    pub(super) fn try_new(host: &Arc<dyn HostGpu>, dst_format: Format) -> GpuResult<Self> {
        let srv_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            OVERLAY_SRV_HEAP_SLOTS,
        ))?;

        let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
        let params = [RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        }];
        let static_samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc {
                filter: Filter::Nearest,
                mip_filter: Filter::Nearest,
                address_u: AddressMode::Clamp,
                address_v: AddressMode::Clamp,
                address_w: AddressMode::Clamp,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                compare: None,
                min_lod: 0.0,
                max_lod: 0.0,
                border_color: BorderColor::TransparentBlack,
            },
        }];
        let root_sig = match host.create_root_signature(
            &RootSignatureDesc::new(&params).with_static_samplers(&static_samplers),
        ) {
            Ok(rs) => rs,
            Err(err) => {
                host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        let vs_words = blit_vertex_spirv();
        let ps_words = blit_fragment_spirv();
        let rts = [RenderTargetState::new(dst_format).with_blend(BlendState::alpha())];
        let pso_desc = GraphicsPipelineDesc {
            root_signature: root_sig,
            vertex: ShaderDesc {
                stage: ShaderStage::Vertex,
                code: ShaderCode::Spirv(&vs_words),
                entry_point: "main",
            },
            fragment: ShaderDesc {
                stage: ShaderStage::Fragment,
                code: ShaderCode::Spirv(&ps_words),
                entry_point: "main",
            },
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &rts,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState {
                fill: FillMode::Solid,
                cull: CullMode::None,
                front_face: FrontFace::Clockwise,
                depth_clip: false,
                conservative_raster: Default::default(),
            },
            sample_count: 1,
        };
        let pipeline = match host.create_graphics_pipeline(&pso_desc) {
            Ok(p) => p,
            Err(err) => {
                host.destroy_root_signature(root_sig);
                host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        let free_slots = (0..OVERLAY_SRV_HEAP_SLOTS).rev().collect();
        Ok(Self {
            root_sig,
            pipeline,
            pipeline_format: dst_format,
            srv_heap,
            free_slots,
            slots: std::array::from_fn(|_| None),
            ring_upload_bufs: std::array::from_fn(|_| None),
            retired: Vec::new(),
        })
    }

    pub(super) fn reap_retired(&mut self, host: &Arc<dyn HostGpu>) {
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].is_reapable(host) {
                let entry = self.retired.swap_remove(i);
                entry.destroy(host, &mut self.free_slots);
            } else {
                i += 1;
            }
        }
    }

    pub(super) fn force_reap_all_after_idle(&mut self, host: &Arc<dyn HostGpu>) {
        for entry in self.retired.drain(..) {
            entry.destroy(host, &mut self.free_slots);
        }
    }

    pub(super) fn alloc_srv_slot(&mut self, host: &Arc<dyn HostGpu>) -> GpuResult<u32> {
        self.reap_retired(host);
        if let Some(slot) = self.free_slots.pop() {
            return Ok(slot);
        }
        // Only reached if OVERLAY_SRV_HEAP_SLOTS growths happened before any frame retired.
        let _ = host.wait_idle();
        self.force_reap_all_after_idle(host);
        self.free_slots.pop().ok_or(GpuError::OutOfMemory)
    }

    fn retire_resource(&mut self, host: &Arc<dyn HostGpu>, entry: RetiredOverlayResource) {
        if entry.is_reapable(host) {
            entry.destroy(host, &mut self.free_slots);
        } else {
            self.retired.push(entry);
        }
    }

    pub(super) fn destroy(mut self, host: &Arc<dyn HostGpu>) {
        self.force_reap_all_after_idle(host);
        for slot in &mut self.slots {
            if let Some(s) = slot.take() {
                host.destroy_texture_view(s.view);
                host.destroy_texture(s.texture);
            }
        }
        for buf in &mut self.ring_upload_bufs {
            if let Some(b) = buf.take() {
                host.destroy_buffer(b.buffer);
            }
        }
        host.destroy_graphics_pipeline(self.pipeline);
        host.destroy_root_signature(self.root_sig);
        host.destroy_descriptor_heap(self.srv_heap);
    }
}

pub(super) struct PreparedOverlayUpload {
    slot_index: usize,
    pub(super) texture: TextureId,
    pub(super) state_before: ResourceState,
    pub(super) copy: BufferTextureCopy,
    generation: u64,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
pub(super) struct PreparedOverlayDraw {
    srv_slot: u32,
    viewport: Viewport,
    scissor: ScissorRect,
}

pub(super) struct PreparedOverlayFrame {
    pipeline: GraphicsPipelineId,
    srv_heap: DescriptorHeapId,
    pub(super) uploads: Vec<PreparedOverlayUpload>,
    pub(super) draws: Vec<PreparedOverlayDraw>,
    overflow_upload_buf: Option<BufferId>,
}

fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

impl NativeSwapchainPresenter {
    /// Replace the active GPU-composited overlay layers (up to [`MAX_NATIVE_OVERLAY_LAYERS`]).
    ///
    /// Non-blocking: never contends with `present_texture` on the swapchain mutex, and pixel
    /// uploads occur on the GPU only when a layer's `generation` changes.
    pub fn set_overlay_layers(&self, mut layers: Vec<NativeOverlayLayer>) {
        layers.truncate(MAX_NATIVE_OVERLAY_LAYERS);
        let mut staging = self
            .overlay_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *staging = layers;
    }

    pub(super) fn discard_prepared_overlays(&self, prepared: Option<PreparedOverlayFrame>) {
        if let Some(p) = prepared
            && let Some(buf) = p.overflow_upload_buf
        {
            self.host.destroy_buffer(buf);
        }
    }

    pub(super) fn commit_prepared_overlays(
        &self,
        inner: &mut PresenterInner,
        prepared: PreparedOverlayFrame,
        fence: FenceId,
        signal_value: u64,
    ) {
        let Some(ref mut overlay) = inner.overlay else {
            if let Some(buf) = prepared.overflow_upload_buf {
                self.host.destroy_buffer(buf);
            }
            return;
        };
        for upload in prepared.uploads {
            if let Some(Some(slot)) = overlay.slots.get_mut(upload.slot_index) {
                slot.state = ResourceState::ShaderResource;
                slot.has_uploaded = true;
                slot.uploaded_generation = upload.generation;
                slot.uploaded_width = upload.width;
                slot.uploaded_height = upload.height;
            }
        }
        if let Some(buf) = prepared.overflow_upload_buf {
            overlay.retire_resource(
                &self.host,
                RetiredOverlayResource {
                    texture: None,
                    view: None,
                    heap_slot: None,
                    buffer: Some(buf),
                    wait_fences: vec![(fence, signal_value)],
                },
            );
        }
    }

    pub(super) fn prepare_overlays(
        &self,
        inner: &mut PresenterInner,
        layers: &[NativeOverlayLayer],
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
    ) -> Option<PreparedOverlayFrame> {
        if layers.is_empty() || !self.overlay_compositor_ready.load(Ordering::Acquire) {
            return None;
        }
        let in_flight_fences = inner.cmd_ring.in_flight_fences(&self.host);
        match self.try_prepare_overlays(
            inner,
            layers,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
            &in_flight_fences,
        ) {
            Ok(frame) => frame,
            Err(_) => {
                self.overlay_compositor_ready
                    .store(false, Ordering::Release);
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_prepare_overlays(
        &self,
        inner: &mut PresenterInner,
        layers: &[NativeOverlayLayer],
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
        in_flight_fences: &[(FenceId, u64)],
    ) -> GpuResult<Option<PreparedOverlayFrame>> {
        if inner
            .overlay
            .as_ref()
            .is_none_or(|ov| ov.pipeline_format != dst_fmt)
        {
            if let Some(old) = inner.overlay.take() {
                let _ = self.host.wait_idle();
                old.destroy(&self.host);
            }
            inner.overlay = Some(OverlayCompositorState::try_new(&self.host, dst_fmt)?);
        }
        let overlay = inner
            .overlay
            .as_mut()
            .ok_or(GpuError::InvalidArgument("overlay compositor unavailable"))?;

        let mut active_indices: Vec<(usize, &NativeOverlayLayer)> =
            Vec::with_capacity(MAX_NATIVE_OVERLAY_LAYERS);
        for (slot_idx, layer) in layers.iter().take(MAX_NATIVE_OVERLAY_LAYERS).enumerate() {
            let expected_len = (layer.width as usize)
                .checked_mul(layer.height as usize)
                .and_then(|px| px.checked_mul(4));
            let Some(expected_len) = expected_len else {
                continue;
            };
            if layer.width == 0 || layer.height == 0 || layer.rgba8.len() != expected_len {
                continue;
            }
            let (cur_w, cur_h) = overlay.slots[slot_idx]
                .as_ref()
                .map_or((0, 0), |s| (s.tex_w, s.tex_h));
            let target_w = cur_w.max(layer.width);
            let target_h = cur_h.max(layer.height);
            if compute_overlay_draw_rects(
                layer.x,
                layer.y,
                layer.width,
                layer.height,
                target_w,
                target_h,
                dst_w,
                dst_h,
            )
            .is_none()
            {
                continue;
            }
            active_indices.push((slot_idx, layer));
        }
        if active_indices.is_empty() {
            return Ok(None);
        }

        // First pass: ensure grow-only backing textures exist for each active slot and compute
        // dirty upload byte layout.
        let mut dirty_entries: Vec<(usize, &NativeOverlayLayer, u64)> =
            Vec::with_capacity(active_indices.len());
        let mut total_upload_bytes: u64 = 0;

        for &(slot_idx, layer) in &active_indices {
            let needs_grow = overlay.slots[slot_idx]
                .as_ref()
                .is_none_or(|s| s.tex_w < layer.width || s.tex_h < layer.height);
            if needs_grow {
                let (prev_w, prev_h) = overlay.slots[slot_idx]
                    .as_ref()
                    .map_or((0, 0), |s| (s.tex_w, s.tex_h));
                let new_w = prev_w.max(layer.width);
                let new_h = prev_h.max(layer.height);
                let tex_desc = TextureDesc::texture_2d(
                    new_w,
                    new_h,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        sampled: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Undefined);
                let texture = self.host.create_texture(&tex_desc)?;
                let view = match self.host.create_texture_view(&TextureViewDesc::level_zero(
                    texture,
                    Format::R8G8B8A8Unorm,
                )) {
                    Ok(v) => v,
                    Err(err) => {
                        self.host.destroy_texture(texture);
                        return Err(err);
                    }
                };
                let heap_slot = match overlay.alloc_srv_slot(&self.host) {
                    Ok(s) => s,
                    Err(err) => {
                        self.host.destroy_texture_view(view);
                        self.host.destroy_texture(texture);
                        return Err(err);
                    }
                };
                if let Err(err) = self.host.write_descriptors(
                    overlay.srv_heap,
                    heap_slot,
                    &[Descriptor::Texture(view)],
                ) {
                    overlay.free_slots.push(heap_slot);
                    self.host.destroy_texture_view(view);
                    self.host.destroy_texture(texture);
                    return Err(err);
                }
                self.host.descriptors_written(DescriptorRange {
                    heap: overlay.srv_heap,
                    first: heap_slot,
                    count: 1,
                });

                if let Some(old) = overlay.slots[slot_idx].take() {
                    overlay.retire_resource(
                        &self.host,
                        RetiredOverlayResource {
                            texture: Some(old.texture),
                            view: Some(old.view),
                            heap_slot: Some(old.heap_slot),
                            buffer: None,
                            wait_fences: in_flight_fences.to_vec(),
                        },
                    );
                }
                overlay.slots[slot_idx] = Some(OverlaySlotGpu {
                    texture,
                    view,
                    tex_w: new_w,
                    tex_h: new_h,
                    heap_slot,
                    state: ResourceState::Undefined,
                    has_uploaded: false,
                    uploaded_generation: 0,
                    uploaded_width: 0,
                    uploaded_height: 0,
                });
            }

            let slot = overlay.slots[slot_idx]
                .as_ref()
                .expect("overlay slot created above");
            let needs_upload = !slot.has_uploaded
                || slot.uploaded_generation != layer.generation
                || slot.uploaded_width != layer.width
                || slot.uploaded_height != layer.height;
            if needs_upload {
                let offset = align_up_u64(total_upload_bytes, OVERLAY_UPLOAD_ALIGN)
                    .ok_or(GpuError::OutOfRange)?;
                let byte_len = layer.rgba8.len() as u64;
                total_upload_bytes = offset.checked_add(byte_len).ok_or(GpuError::OutOfRange)?;
                dirty_entries.push((slot_idx, layer, offset));
            }
        }

        let mut uploads = Vec::with_capacity(dirty_entries.len());
        let mut overflow_upload_buf = None;
        if !dirty_entries.is_empty() {
            let upload_buf = if let Some(idx) = ring_index {
                let needs_buf = overlay.ring_upload_bufs[idx]
                    .as_ref()
                    .is_none_or(|b| b.capacity < total_upload_bytes);
                if needs_buf {
                    let alloc_bytes = total_upload_bytes
                        .checked_next_power_of_two()
                        .unwrap_or(total_upload_bytes)
                        .max(OVERLAY_UPLOAD_MIN_BYTES);
                    let desc = BufferDesc::new(
                        alloc_bytes,
                        BufferUsage {
                            copy_source: true,
                            ..BufferUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Upload);
                    let buffer = self.host.create_buffer(&desc)?;
                    if let Some(old) = overlay.ring_upload_bufs[idx].replace(OverlayUploadBuf {
                        buffer,
                        capacity: alloc_bytes,
                    }) {
                        // Ring slot `idx` just retired before acquisition, so `old.buffer` is
                        // idle on the GPU.
                        self.host.destroy_buffer(old.buffer);
                    }
                }
                overlay.ring_upload_bufs[idx]
                    .as_ref()
                    .expect("ring upload buffer initialized")
                    .buffer
            } else {
                let alloc_bytes = total_upload_bytes.max(4096);
                let desc = BufferDesc::new(
                    alloc_bytes,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let buffer = self.host.create_buffer(&desc)?;
                overflow_upload_buf = Some(buffer);
                buffer
            };

            let map_res = self.host.map_buffer(upload_buf, 0, total_upload_bytes);
            let mut mapped = match map_res {
                Ok(m) => m,
                Err(err) => {
                    if let Some(buf) = overflow_upload_buf.take() {
                        self.host.destroy_buffer(buf);
                    }
                    return Err(err);
                }
            };
            let mut write_err = None;
            for &(slot_idx, layer, offset) in &dirty_entries {
                if let Err(err) = mapped.write(offset, &layer.rgba8) {
                    write_err = Some(err);
                    break;
                }
                let slot = overlay.slots[slot_idx]
                    .as_ref()
                    .expect("overlay slot present");
                let row_pitch = layer.width.saturating_mul(4);
                let slice_pitch = row_pitch.saturating_mul(layer.height);
                uploads.push(PreparedOverlayUpload {
                    slot_index: slot_idx,
                    texture: slot.texture,
                    state_before: slot.state,
                    copy: BufferTextureCopy {
                        buffer: upload_buf,
                        buffer_offset: offset,
                        row_pitch,
                        slice_pitch,
                        texture: TextureSubresource::whole(slot.texture, TextureAspect::Color),
                        extent: Extent3::texture_2d(layer.width, layer.height),
                    },
                    generation: layer.generation,
                    width: layer.width,
                    height: layer.height,
                });
            }
            self.host.unmap_buffer(mapped);
            if let Some(err) = write_err {
                if let Some(buf) = overflow_upload_buf.take() {
                    self.host.destroy_buffer(buf);
                }
                return Err(err);
            }
        }

        let mut draws = Vec::with_capacity(active_indices.len());
        for &(slot_idx, layer) in &active_indices {
            let slot = overlay.slots[slot_idx]
                .as_ref()
                .expect("overlay slot present");
            if let Some((viewport, scissor)) = compute_overlay_draw_rects(
                layer.x,
                layer.y,
                layer.width,
                layer.height,
                slot.tex_w,
                slot.tex_h,
                dst_w,
                dst_h,
            ) {
                draws.push(PreparedOverlayDraw {
                    srv_slot: slot.heap_slot,
                    viewport,
                    scissor,
                });
            }
        }
        if draws.is_empty() {
            if let Some(buf) = overflow_upload_buf.take() {
                self.host.destroy_buffer(buf);
            }
            return Ok(None);
        }

        Ok(Some(PreparedOverlayFrame {
            pipeline: overlay.pipeline,
            srv_heap: overlay.srv_heap,
            uploads,
            draws,
            overflow_upload_buf,
        }))
    }

    pub(super) fn record_overlay_draws(
        &self,
        cmd: CommandListId,
        overlays: &PreparedOverlayFrame,
    ) -> GpuResult<()> {
        self.host.bind_graphics_pipeline(cmd, overlays.pipeline)?;
        for draw in &overlays.draws {
            let srv_ranges = [DescriptorRange {
                heap: overlays.srv_heap,
                first: draw.srv_slot,
                count: 1,
            }];
            self.host
                .set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))?;
            self.host.set_viewports(cmd, &[draw.viewport])?;
            self.host.set_scissors(cmd, &[draw.scissor])?;
            self.host.draw(cmd, DrawArgs::new(3))?;
        }
        Ok(())
    }
}
