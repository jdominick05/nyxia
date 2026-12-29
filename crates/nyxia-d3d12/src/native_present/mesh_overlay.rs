//! Framework-neutral indexed-mesh and RGBA8 texture-atlas GPU overlay compositor (`#1166`).
//!
//! Keeps `nyxia-d3d12` completely free of any `egui` dependency while letting `nyxia-app` drive
//! all in-game overlays (`F3` HUD, compilation pill, corner toasts, and interactive `Shift+Tab`)
//! through a single zero-readback Vulkan compositor inside [`NativeSwapchainPresenter`].

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, DescriptorTable, DrawIndexedArgs, Extent3, IndexBufferView,
    IndexFormat, Offset3, RootConstants, ScissorRect, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, CullMode, DepthState, FillMode, FrontFace,
    GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState, RootParameter,
    RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, StaticSampler, TableRange,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{
    BufferId, CommandListId, DescriptorHeapId, FenceId, GpuError, GpuResult, GraphicsPipelineId,
    HostGpu, RootSignatureId, TextureId, TextureViewId,
};

use super::swapchain::PRESENTER_CMD_RING_SLOTS;
use super::{
    MAX_OVERLAY_DIM, NativeSwapchainPresenter, PresenterInner, overlay_mesh_fragment_spirv,
    overlay_mesh_vertex_spirv,
};

/// Number of SRV descriptor slots reserved for overlay atlas textures and in-flight replacements.
pub(super) const OVERLAY_MESH_SRV_HEAP_SLOTS: u32 = 64;

/// Byte alignment between packed atlas uploads inside a shared per-ring staging buffer.
const OVERLAY_MESH_UPLOAD_ALIGN: u64 = 256;

/// Minimum allocation size for a per-ring-slot atlas upload staging buffer (256 KiB).
const OVERLAY_MESH_UPLOAD_MIN_BYTES: u64 = 256 * 1024;

/// Minimum allocation size for a geometry (vertex + index) upload buffer (64 KiB).
const OVERLAY_MESH_GEOM_MIN_BYTES: u64 = 64 * 1024;

/// Upper bound on clipped mesh draws accepted in a single overlay frame.
pub const MAX_OVERLAY_MESH_DRAWS: usize = 4096;

/// One packed overlay mesh vertex matching `epaint::Vertex` field-for-field (`20` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OverlayVertex {
    /// Position in logical UI points (`(0, 0)` top-left to `(screen_w, screen_h)` bottom-right).
    pub pos: [f32; 2],
    /// Normalized atlas texture coordinates in `[0, 1]^2`.
    pub uv: [f32; 2],
    /// Premultiplied sRGBA8 vertex color.
    pub color: [u8; 4],
}

const _: () = {
    assert!(std::mem::size_of::<OverlayVertex>() == 20);
    assert!(std::mem::align_of::<OverlayVertex>() == 4);
};

/// Opaque caller-chosen identifier for an overlay atlas texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OverlayTextureId(pub u64);

/// One delta update applied to the overlay compositor's RGBA8 premultiplied texture atlas set.
#[derive(Clone, Debug)]
pub enum OverlayAtlasUpdate {
    /// Create or replace an atlas texture with tightly packed premultiplied RGBA8 texels
    /// (`width * height * 4` bytes).
    SetFull {
        /// Target atlas identifier.
        id: OverlayTextureId,
        /// Texture width in texels (`1..=MAX_OVERLAY_DIM`).
        width: u32,
        /// Texture height in texels (`1..=MAX_OVERLAY_DIM`).
        height: u32,
        /// Tightly packed premultiplied sRGBA8 pixels (`width * height * 4` bytes).
        rgba8: Arc<[u8]>,
    },
    /// Patch a sub-rectangle `(x, y, width, height)` inside an existing atlas texture.
    SetSubRect {
        /// Existing atlas identifier.
        id: OverlayTextureId,
        /// Sub-rectangle left edge in texels.
        x: u32,
        /// Sub-rectangle top edge in texels.
        y: u32,
        /// Sub-rectangle width in texels (`> 0`).
        width: u32,
        /// Sub-rectangle height in texels (`> 0`).
        height: u32,
        /// Tightly packed premultiplied sRGBA8 pixels (`width * height * 4` bytes).
        rgba8: Arc<[u8]>,
    },
    /// Schedule an atlas texture for fence-tracked deferred destruction.
    Free {
        /// Atlas identifier to release.
        id: OverlayTextureId,
    },
}

/// One clipped indexed-triangle draw call referencing [`OverlayMeshFrame::vertices`] and
/// [`OverlayMeshFrame::indices`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayMeshDraw {
    /// Atlas texture bound to `t0` for this draw.
    pub texture_id: OverlayTextureId,
    /// Clip rectangle in physical swapchain pixels (clamped to `[0, dst_w) x [0, dst_h)`).
    pub scissor: ScissorRect,
    /// First index inside [`OverlayMeshFrame::indices`].
    pub first_index: u32,
    /// Number of indices to draw (`> 0`).
    pub index_count: u32,
    /// Signed base vertex offset added to every index.
    pub base_vertex: i32,
}

/// Generation-stamped snapshot of tessellated UI overlay geometry staged from the UI thread.
#[derive(Clone, Debug)]
pub struct OverlayMeshFrame {
    /// Monotonic generation stamped by the UI thread; unchanged generations skip VB/IB uploads.
    pub generation: u64,
    /// Logical UI screen size in points matching [`OverlayVertex::pos`].
    pub screen_size_points: [f32; 2],
    /// Packed overlay vertices shared across all draws in this frame.
    pub vertices: Arc<[OverlayVertex]>,
    /// Packed `u32` triangle-list indices shared across all draws in this frame.
    pub indices: Arc<[u32]>,
    /// Ordered clipped draws (back-to-front).
    pub draws: Arc<[OverlayMeshDraw]>,
}

/// Premultiplied alpha-over blend state (`One`, `OneMinusSrcAlpha`, `Add` for RGB and alpha).
pub(super) const fn premultiplied_blend_state() -> BlendState {
    BlendState::separate(
        BlendFactor::One,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
        BlendFactor::One,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
    )
}

/// Clamp a caller-supplied scissor rectangle to `[0, dst_w) x [0, dst_h)`.
///
/// Returns `None` when the clamped intersection is empty.
#[must_use]
pub(super) fn clamp_mesh_scissor(
    scissor: ScissorRect,
    dst_w: u32,
    dst_h: u32,
) -> Option<ScissorRect> {
    if dst_w == 0 || dst_h == 0 || scissor.width == 0 || scissor.height == 0 {
        return None;
    }
    let x0 = i64::from(scissor.x).clamp(0, i64::from(dst_w));
    let y0 = i64::from(scissor.y).clamp(0, i64::from(dst_h));
    let x1 = (i64::from(scissor.x) + i64::from(scissor.width)).clamp(0, i64::from(dst_w));
    let y1 = (i64::from(scissor.y) + i64::from(scissor.height)).clamp(0, i64::from(dst_h));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(ScissorRect {
        x: x0 as i32,
        y: y0 as i32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    })
}

/// GPU-resident RGBA8 premultiplied atlas texture.
struct OverlayAtlasTexGpu {
    texture: TextureId,
    view: TextureViewId,
    width: u32,
    height: u32,
    heap_slot: u32,
    state: ResourceState,
}

/// Grow-only `MemoryClass::Upload` staging buffer owned by one command-ring slot.
struct OverlayMeshUploadBuf {
    buffer: BufferId,
    capacity: u64,
}

/// Immutable uploaded geometry buffer (`vertex + index`) for one overlay generation.
struct OverlayGeomBuf {
    buffer: BufferId,
    capacity: u64,
    generation: u64,
    vertex_bytes: u64,
    index_offset: u64,
    index_bytes: u64,
}

/// Previous geometry buffer awaiting GPU fence completion before recycling into the pool.
struct RetiredGeomBuf {
    buf: OverlayGeomBuf,
    wait_fences: Vec<(FenceId, u64)>,
}

/// Atlas texture/view/SRV-slot or overflow staging buffer awaiting fence retirement.
struct RetiredMeshResource {
    texture: Option<TextureId>,
    view: Option<TextureViewId>,
    heap_slot: Option<u32>,
    buffer: Option<BufferId>,
    wait_fences: Vec<(FenceId, u64)>,
}

fn fences_complete(host: &Arc<dyn HostGpu>, wait_fences: &[(FenceId, u64)]) -> bool {
    wait_fences.iter().all(|&(fence, val)| {
        val == 0
            || match host.fence_value(fence) {
                Ok(v) => v >= val,
                Err(GpuError::InvalidHandle | GpuError::DeviceLost) => true,
                Err(_) => false,
            }
    })
}

impl RetiredMeshResource {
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

/// Premultiplied indexed-mesh + RGBA8 atlas overlay compositor owned by [`NativeSwapchainPresenter`].
pub(super) struct OverlayMeshCompositorState {
    root_sig: RootSignatureId,
    pub(super) pipeline: GraphicsPipelineId,
    pipeline_format: Format,
    pub(super) srv_heap: DescriptorHeapId,
    free_slots: Vec<u32>,
    atlases: HashMap<OverlayTextureId, OverlayAtlasTexGpu>,
    ring_upload_bufs: [Option<OverlayMeshUploadBuf>; PRESENTER_CMD_RING_SLOTS],
    current_geom: Option<OverlayGeomBuf>,
    recycled_geom_bufs: Vec<OverlayGeomBuf>,
    retired_geom_bufs: Vec<RetiredGeomBuf>,
    retired_resources: Vec<RetiredMeshResource>,
}

impl OverlayMeshCompositorState {
    fn create_pipeline(
        host: &Arc<dyn HostGpu>,
        root_sig: RootSignatureId,
        dst_format: Format,
    ) -> GpuResult<GraphicsPipelineId> {
        if dst_format.is_srgb() {
            return Err(GpuError::Unsupported("srgb overlay target"));
        }
        let vs_words = overlay_mesh_vertex_spirv();
        let ps_words = overlay_mesh_fragment_spirv();
        let vertices = [
            VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
            VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
            VertexElement::new(2, 0, 16, VertexFormat::Unorm8x4),
        ];
        let rts = [RenderTargetState::new(dst_format).with_blend(premultiplied_blend_state())];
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
            vertices: &vertices,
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
        host.create_graphics_pipeline(&pso_desc)
    }

    pub(super) fn try_new(host: &Arc<dyn HostGpu>, dst_format: Format) -> GpuResult<Self> {
        let srv_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            OVERLAY_MESH_SRV_HEAP_SLOTS,
        ))?;

        let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
        let params = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &ranges,
            },
        ];
        let static_samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc {
                filter: Filter::Linear,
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

        let pipeline = match Self::create_pipeline(host, root_sig, dst_format) {
            Ok(p) => p,
            Err(err) => {
                host.destroy_root_signature(root_sig);
                host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        let free_slots = (0..OVERLAY_MESH_SRV_HEAP_SLOTS).rev().collect();
        Ok(Self {
            root_sig,
            pipeline,
            pipeline_format: dst_format,
            srv_heap,
            free_slots,
            atlases: HashMap::new(),
            ring_upload_bufs: std::array::from_fn(|_| None),
            current_geom: None,
            recycled_geom_bufs: Vec::new(),
            retired_geom_bufs: Vec::new(),
            retired_resources: Vec::new(),
        })
    }

    pub(super) fn recreate_pipeline_for_format(
        &mut self,
        host: &Arc<dyn HostGpu>,
        dst_format: Format,
    ) -> GpuResult<()> {
        if self.pipeline_format == dst_format {
            return Ok(());
        }
        let new_pipeline = Self::create_pipeline(host, self.root_sig, dst_format)?;
        let old_pipeline = std::mem::replace(&mut self.pipeline, new_pipeline);
        self.pipeline_format = dst_format;
        host.destroy_graphics_pipeline(old_pipeline);
        Ok(())
    }

    pub(super) fn reap_retired(&mut self, host: &Arc<dyn HostGpu>) {
        let mut i = 0;
        while i < self.retired_resources.len() {
            if fences_complete(host, &self.retired_resources[i].wait_fences) {
                let entry = self.retired_resources.swap_remove(i);
                entry.destroy(host, &mut self.free_slots);
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.retired_geom_bufs.len() {
            if fences_complete(host, &self.retired_geom_bufs[j].wait_fences) {
                let entry = self.retired_geom_bufs.swap_remove(j);
                self.recycle_geom_buf(host, entry.buf);
            } else {
                j += 1;
            }
        }
    }

    pub(super) fn force_reap_all_after_idle(&mut self, host: &Arc<dyn HostGpu>) {
        for entry in self.retired_resources.drain(..) {
            entry.destroy(host, &mut self.free_slots);
        }
        let retired_geoms: Vec<_> = self.retired_geom_bufs.drain(..).collect();
        for entry in retired_geoms {
            self.recycle_geom_buf(host, entry.buf);
        }
    }

    fn recycle_geom_buf(&mut self, host: &Arc<dyn HostGpu>, buf: OverlayGeomBuf) {
        if self.recycled_geom_bufs.len() < PRESENTER_CMD_RING_SLOTS {
            self.recycled_geom_bufs.push(buf);
        } else {
            host.destroy_buffer(buf.buffer);
        }
    }

    pub(super) fn alloc_srv_slot(&mut self, host: &Arc<dyn HostGpu>) -> GpuResult<u32> {
        self.reap_retired(host);
        if let Some(slot) = self.free_slots.pop() {
            return Ok(slot);
        }
        let _ = host.wait_idle();
        self.force_reap_all_after_idle(host);
        self.free_slots.pop().ok_or(GpuError::OutOfMemory)
    }

    fn retire_resource(&mut self, host: &Arc<dyn HostGpu>, entry: RetiredMeshResource) {
        if fences_complete(host, &entry.wait_fences) {
            entry.destroy(host, &mut self.free_slots);
        } else {
            self.retired_resources.push(entry);
        }
    }

    fn retire_geom(
        &mut self,
        host: &Arc<dyn HostGpu>,
        buf: OverlayGeomBuf,
        fences: &[(FenceId, u64)],
    ) {
        if fences_complete(host, fences) {
            self.recycle_geom_buf(host, buf);
        } else {
            self.retired_geom_bufs.push(RetiredGeomBuf {
                buf,
                wait_fences: fences.to_vec(),
            });
        }
    }

    pub(super) fn destroy(mut self, host: &Arc<dyn HostGpu>) {
        self.force_reap_all_after_idle(host);
        for (_, atlas) in self.atlases.drain() {
            host.destroy_texture_view(atlas.view);
            host.destroy_texture(atlas.texture);
        }
        if let Some(geom) = self.current_geom.take() {
            host.destroy_buffer(geom.buffer);
        }
        for geom in self.recycled_geom_bufs.drain(..) {
            host.destroy_buffer(geom.buffer);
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

pub(super) struct PreparedAtlasTextureTransition {
    pub(super) id: OverlayTextureId,
    pub(super) texture: TextureId,
    pub(super) state_before: ResourceState,
}

#[derive(Clone, Copy)]
pub(super) struct PreparedMeshDrawCall {
    srv_slot: u32,
    scissor: ScissorRect,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
}

pub(super) struct PreparedMeshOverlayFrame {
    pipeline: GraphicsPipelineId,
    srv_heap: DescriptorHeapId,
    viewport: Viewport,
    push_constants: [u32; 4],
    geom_buffer: BufferId,
    vertex_bytes: u64,
    index_offset: u64,
    index_bytes: u64,
    pub(super) atlas_transitions: Vec<PreparedAtlasTextureTransition>,
    pub(super) atlas_copies: Vec<BufferTextureCopy>,
    pub(super) draws: Vec<PreparedMeshDrawCall>,
    staged_atlases: HashMap<OverlayTextureId, OverlayAtlasTexGpu>,
    staged_freed_atlases: Vec<OverlayTextureId>,
    atlas_retire_fences: Vec<(FenceId, u64)>,
    consumed_atlas_updates: Vec<OverlayAtlasUpdate>,
    staged_geom: Option<OverlayGeomBuf>,
    staged_geom_retire_fences: Vec<(FenceId, u64)>,
    overflow_upload_buf: Option<BufferId>,
}

fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

fn vertices_as_bytes(vertices: &[OverlayVertex]) -> &[u8] {
    // SAFETY: `OverlayVertex` is `#[repr(C)]` with no padding (`[f32; 2]`, `[f32; 2]`, `[u8; 4]`,
    // size 20, align 4), so every byte of the slice is initialized and valid to read as `u8`.
    unsafe {
        std::slice::from_raw_parts(
            vertices.as_ptr().cast::<u8>(),
            std::mem::size_of_val(vertices),
        )
    }
}

fn indices_as_bytes(indices: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding and every byte is initialized.
    unsafe {
        std::slice::from_raw_parts(
            indices.as_ptr().cast::<u8>(),
            std::mem::size_of_val(indices),
        )
    }
}

impl NativeSwapchainPresenter {
    /// Return `true` when the indexed-mesh GPU overlay compositor is ready.
    ///
    /// Lock-free and non-blocking; clears automatically to `false` on any overlay pipeline,
    /// atlas upload, or recording error so the UI gate falls back cleanly.
    #[must_use]
    pub fn overlay_mesh_compositor_ready(&self) -> bool {
        self.overlay_mesh_compositor_ready.load(Ordering::Acquire)
    }

    /// Append delta updates for overlay atlas textures in strict FIFO order.
    ///
    /// Non-blocking: never drops prior unconsumed deltas if multiple UI ticks occur between
    /// guest `Present` calls.
    pub fn enqueue_overlay_atlas_updates(&self, mut updates: Vec<OverlayAtlasUpdate>) {
        if updates.is_empty() {
            return;
        }
        let mut queue = self
            .overlay_atlas_queue
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        queue.append(&mut updates);
    }

    /// Replace the active indexed-mesh overlay frame snapshot (or `None` to hide the overlay
    /// without freeing cached atlas textures).
    ///
    /// Non-blocking: vertex/index GPU uploads occur only when `generation` changes.
    pub fn set_overlay_mesh_frame(&self, frame: Option<OverlayMeshFrame>) {
        let mut staging = self
            .overlay_mesh_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *staging = frame;
    }

    pub(super) fn discard_prepared_mesh_overlays(
        &self,
        inner: &mut PresenterInner,
        prepared: Option<PreparedMeshOverlayFrame>,
    ) {
        let Some(mut p) = prepared else {
            return;
        };
        if let Some(buf) = p.overflow_upload_buf.take() {
            self.host.destroy_buffer(buf);
        }
        for (_, staged) in p.staged_atlases.drain() {
            if let Some(ref mut mesh) = inner.mesh_overlay {
                mesh.retire_resource(
                    &self.host,
                    RetiredMeshResource {
                        texture: Some(staged.texture),
                        view: Some(staged.view),
                        heap_slot: Some(staged.heap_slot),
                        buffer: None,
                        wait_fences: p.atlas_retire_fences.clone(),
                    },
                );
            } else {
                self.host.destroy_texture_view(staged.view);
                self.host.destroy_texture(staged.texture);
            }
        }
        if let Some(geom) = p.staged_geom.take() {
            if let Some(ref mut mesh) = inner.mesh_overlay {
                mesh.recycle_geom_buf(&self.host, geom);
            } else {
                self.host.destroy_buffer(geom.buffer);
            }
        }
        if !p.consumed_atlas_updates.is_empty()
            && self.overlay_mesh_compositor_ready.load(Ordering::Acquire)
        {
            let mut queue = self
                .overlay_atlas_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut restored = p.consumed_atlas_updates;
            restored.append(&mut *queue);
            *queue = restored;
        }
    }

    pub(super) fn commit_prepared_mesh_overlays(
        &self,
        inner: &mut PresenterInner,
        prepared: PreparedMeshOverlayFrame,
        fence: FenceId,
        signal_value: u64,
    ) {
        let Some(ref mut mesh) = inner.mesh_overlay else {
            for (_, staged) in prepared.staged_atlases {
                self.host.destroy_texture_view(staged.view);
                self.host.destroy_texture(staged.texture);
            }
            if let Some(buf) = prepared.overflow_upload_buf {
                self.host.destroy_buffer(buf);
            }
            if let Some(geom) = prepared.staged_geom {
                self.host.destroy_buffer(geom.buffer);
            }
            return;
        };
        for (id, mut staged) in prepared.staged_atlases {
            staged.state = ResourceState::ShaderResource;
            if let Some(old) = mesh.atlases.insert(id, staged) {
                mesh.retire_resource(
                    &self.host,
                    RetiredMeshResource {
                        texture: Some(old.texture),
                        view: Some(old.view),
                        heap_slot: Some(old.heap_slot),
                        buffer: None,
                        wait_fences: prepared.atlas_retire_fences.clone(),
                    },
                );
            }
        }
        for id in prepared.staged_freed_atlases {
            if let Some(old) = mesh.atlases.remove(&id) {
                mesh.retire_resource(
                    &self.host,
                    RetiredMeshResource {
                        texture: Some(old.texture),
                        view: Some(old.view),
                        heap_slot: Some(old.heap_slot),
                        buffer: None,
                        wait_fences: prepared.atlas_retire_fences.clone(),
                    },
                );
            }
        }
        for tr in prepared.atlas_transitions {
            if let Some(atlas) = mesh.atlases.get_mut(&tr.id)
                && atlas.texture == tr.texture
            {
                atlas.state = ResourceState::ShaderResource;
            }
        }
        if let Some(new_geom) = prepared.staged_geom {
            let old = mesh.current_geom.replace(new_geom);
            if let Some(old_geom) = old {
                mesh.retire_geom(&self.host, old_geom, &prepared.staged_geom_retire_fences);
            }
        }
        if let Some(buf) = prepared.overflow_upload_buf {
            mesh.retire_resource(
                &self.host,
                RetiredMeshResource {
                    texture: None,
                    view: None,
                    heap_slot: None,
                    buffer: Some(buf),
                    wait_fences: vec![(fence, signal_value)],
                },
            );
        }
    }

    /// Process queued `Free` updates when no mesh overlay frame is currently active so closed
    /// overlays do not retain freed atlas textures indefinitely.
    pub(super) fn process_idle_mesh_atlas_frees(&self, inner: &mut PresenterInner) {
        let pending_all_frees = {
            let mut queue = self
                .overlay_atlas_queue
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if !queue.is_empty()
                && queue
                    .iter()
                    .all(|u| matches!(u, OverlayAtlasUpdate::Free { .. }))
            {
                std::mem::take(&mut *queue)
            } else {
                Vec::new()
            }
        };
        if pending_all_frees.is_empty() {
            return;
        }
        let Some(ref mut mesh) = inner.mesh_overlay else {
            return;
        };
        let in_flight_fences = inner.cmd_ring.in_flight_fences(&self.host);
        for upd in pending_all_frees {
            if let OverlayAtlasUpdate::Free { id } = upd
                && let Some(old) = mesh.atlases.remove(&id)
            {
                mesh.retire_resource(
                    &self.host,
                    RetiredMeshResource {
                        texture: Some(old.texture),
                        view: Some(old.view),
                        heap_slot: Some(old.heap_slot),
                        buffer: None,
                        wait_fences: in_flight_fences.to_vec(),
                    },
                );
            }
        }
    }

    pub(super) fn prepare_mesh_overlays(
        &self,
        inner: &mut PresenterInner,
        frame: &OverlayMeshFrame,
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
    ) -> Option<PreparedMeshOverlayFrame> {
        if frame.draws.is_empty()
            || frame.vertices.is_empty()
            || frame.indices.is_empty()
            || !self.overlay_mesh_compositor_ready.load(Ordering::Acquire)
        {
            return None;
        }
        if dst_w == 0
            || dst_h == 0
            || !frame.screen_size_points[0].is_finite()
            || !frame.screen_size_points[1].is_finite()
            || frame.screen_size_points[0] <= 0.0
            || frame.screen_size_points[1] <= 0.0
        {
            return None;
        }

        let atlas_updates = {
            let mut queue = self
                .overlay_atlas_queue
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *queue)
        };
        let in_flight_fences = inner.cmd_ring.in_flight_fences(&self.host);

        match self.try_prepare_mesh_overlays(
            inner,
            frame,
            atlas_updates,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
            &in_flight_fences,
        ) {
            Ok(prepared) => prepared,
            Err(_) => {
                self.overlay_mesh_compositor_ready
                    .store(false, Ordering::Release);
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_prepare_mesh_overlays(
        &self,
        inner: &mut PresenterInner,
        frame: &OverlayMeshFrame,
        atlas_updates: Vec<OverlayAtlasUpdate>,
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
        in_flight_fences: &[(FenceId, u64)],
    ) -> GpuResult<Option<PreparedMeshOverlayFrame>> {
        if inner.mesh_overlay.is_none() {
            inner.mesh_overlay = Some(OverlayMeshCompositorState::try_new(&self.host, dst_fmt)?);
        }
        let mesh = inner
            .mesh_overlay
            .as_mut()
            .ok_or(GpuError::InvalidArgument(
                "mesh overlay compositor unavailable",
            ))?;
        if mesh.pipeline_format != dst_fmt {
            let _ = self.host.wait_idle();
            mesh.recreate_pipeline_for_format(&self.host, dst_fmt)?;
        }

        // 1. Stage FIFO atlas delta updates WITHOUT mutating `mesh.atlases` until commit so any
        //    pre-submit failure discards staged textures cleanly and restores unconsumed deltas.
        struct PendingCopy {
            texture: TextureId,
            x: u32,
            y: u32,
            width: u32,
            height: u32,
            rgba8: Arc<[u8]>,
            buf_offset: u64,
        }

        let mut staged_atlases: HashMap<OverlayTextureId, OverlayAtlasTexGpu> = HashMap::new();
        let mut staged_freed_atlases: Vec<OverlayTextureId> = Vec::new();
        let mut pending_copies: Vec<PendingCopy> = Vec::new();
        let mut touched_textures: Vec<PreparedAtlasTextureTransition> = Vec::new();
        let mut total_upload_bytes: u64 = 0;

        let cleanup_staged = |host: &Arc<dyn HostGpu>,
                              mesh: &mut OverlayMeshCompositorState,
                              staged: &mut HashMap<OverlayTextureId, OverlayAtlasTexGpu>,
                              overflow: &mut Option<BufferId>| {
            if let Some(buf) = overflow.take() {
                host.destroy_buffer(buf);
            }
            for (_, tex) in staged.drain() {
                mesh.retire_resource(
                    host,
                    RetiredMeshResource {
                        texture: Some(tex.texture),
                        view: Some(tex.view),
                        heap_slot: Some(tex.heap_slot),
                        buffer: None,
                        wait_fences: in_flight_fences.to_vec(),
                    },
                );
            }
        };

        for update in &atlas_updates {
            match update {
                OverlayAtlasUpdate::SetFull {
                    id,
                    width,
                    height,
                    rgba8,
                } => {
                    let expected = (*width as usize)
                        .checked_mul(*height as usize)
                        .and_then(|px| px.checked_mul(4));
                    if *width == 0
                        || *height == 0
                        || *width > MAX_OVERLAY_DIM
                        || *height > MAX_OVERLAY_DIM
                        || expected != Some(rgba8.len())
                    {
                        continue;
                    }
                    let tex_desc = TextureDesc::texture_2d(
                        *width,
                        *height,
                        Format::R8G8B8A8Unorm,
                        TextureUsage {
                            sampled: true,
                            copy_dest: true,
                            ..TextureUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Device)
                    .starting_in(ResourceState::Undefined);
                    let texture = match self.host.create_texture(&tex_desc) {
                        Ok(t) => t,
                        Err(err) => {
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(err);
                        }
                    };
                    let view = match self.host.create_texture_view(&TextureViewDesc::level_zero(
                        texture,
                        Format::R8G8B8A8Unorm,
                    )) {
                        Ok(v) => v,
                        Err(err) => {
                            self.host.destroy_texture(texture);
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(err);
                        }
                    };
                    let heap_slot = match mesh.alloc_srv_slot(&self.host) {
                        Ok(s) => s,
                        Err(err) => {
                            self.host.destroy_texture_view(view);
                            self.host.destroy_texture(texture);
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(err);
                        }
                    };
                    if let Err(err) = self.host.write_descriptors(
                        mesh.srv_heap,
                        heap_slot,
                        &[Descriptor::Texture(view)],
                    ) {
                        mesh.free_slots.push(heap_slot);
                        self.host.destroy_texture_view(view);
                        self.host.destroy_texture(texture);
                        let mut none = None;
                        cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                        return Err(err);
                    }
                    self.host.descriptors_written(DescriptorRange {
                        heap: mesh.srv_heap,
                        first: heap_slot,
                        count: 1,
                    });

                    staged_freed_atlases.retain(|fid| fid != id);
                    if let Some(prev_staged) = staged_atlases.insert(
                        *id,
                        OverlayAtlasTexGpu {
                            texture,
                            view,
                            width: *width,
                            height: *height,
                            heap_slot,
                            state: ResourceState::Undefined,
                        },
                    ) {
                        // Previous staged texture in the same batch was never submitted to GPU;
                        // retire behind in-flight fences because its SRV descriptor was published.
                        pending_copies.retain(|c| c.texture != prev_staged.texture);
                        touched_textures.retain(|t| t.texture != prev_staged.texture);
                        mesh.retire_resource(
                            &self.host,
                            RetiredMeshResource {
                                texture: Some(prev_staged.texture),
                                view: Some(prev_staged.view),
                                heap_slot: Some(prev_staged.heap_slot),
                                buffer: None,
                                wait_fences: in_flight_fences.to_vec(),
                            },
                        );
                    } else if let Some(prev_live) = mesh.atlases.get(id) {
                        pending_copies.retain(|c| c.texture != prev_live.texture);
                        touched_textures.retain(|t| t.texture != prev_live.texture);
                    }

                    let offset = match align_up_u64(total_upload_bytes, OVERLAY_MESH_UPLOAD_ALIGN) {
                        Some(o) => o,
                        None => {
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(GpuError::OutOfRange);
                        }
                    };
                    total_upload_bytes = match offset.checked_add(rgba8.len() as u64) {
                        Some(b) => b,
                        None => {
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(GpuError::OutOfRange);
                        }
                    };
                    touched_textures.push(PreparedAtlasTextureTransition {
                        id: *id,
                        texture,
                        state_before: ResourceState::Undefined,
                    });
                    pending_copies.push(PendingCopy {
                        texture,
                        x: 0,
                        y: 0,
                        width: *width,
                        height: *height,
                        rgba8: Arc::clone(rgba8),
                        buf_offset: offset,
                    });
                }
                OverlayAtlasUpdate::SetSubRect {
                    id,
                    x,
                    y,
                    width,
                    height,
                    rgba8,
                } => {
                    let atlas = staged_atlases.get(id).or_else(|| {
                        (!staged_freed_atlases.contains(id))
                            .then(|| mesh.atlases.get(id))
                            .flatten()
                    });
                    let Some(atlas) = atlas else {
                        continue;
                    };
                    let expected = (*width as usize)
                        .checked_mul(*height as usize)
                        .and_then(|px| px.checked_mul(4));
                    let x_end = x.checked_add(*width);
                    let y_end = y.checked_add(*height);
                    if *width == 0
                        || *height == 0
                        || expected != Some(rgba8.len())
                        || x_end.is_none_or(|e| e > atlas.width)
                        || y_end.is_none_or(|e| e > atlas.height)
                    {
                        continue;
                    }
                    let offset = match align_up_u64(total_upload_bytes, OVERLAY_MESH_UPLOAD_ALIGN) {
                        Some(o) => o,
                        None => {
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(GpuError::OutOfRange);
                        }
                    };
                    total_upload_bytes = match offset.checked_add(rgba8.len() as u64) {
                        Some(b) => b,
                        None => {
                            let mut none = None;
                            cleanup_staged(&self.host, mesh, &mut staged_atlases, &mut none);
                            return Err(GpuError::OutOfRange);
                        }
                    };
                    if !touched_textures.iter().any(|t| t.texture == atlas.texture) {
                        touched_textures.push(PreparedAtlasTextureTransition {
                            id: *id,
                            texture: atlas.texture,
                            state_before: atlas.state,
                        });
                    }
                    pending_copies.push(PendingCopy {
                        texture: atlas.texture,
                        x: *x,
                        y: *y,
                        width: *width,
                        height: *height,
                        rgba8: Arc::clone(rgba8),
                        buf_offset: offset,
                    });
                }
                OverlayAtlasUpdate::Free { id } => {
                    if let Some(prev_staged) = staged_atlases.remove(id) {
                        pending_copies.retain(|c| c.texture != prev_staged.texture);
                        touched_textures.retain(|t| t.texture != prev_staged.texture);
                        mesh.retire_resource(
                            &self.host,
                            RetiredMeshResource {
                                texture: Some(prev_staged.texture),
                                view: Some(prev_staged.view),
                                heap_slot: Some(prev_staged.heap_slot),
                                buffer: None,
                                wait_fences: in_flight_fences.to_vec(),
                            },
                        );
                    }
                    if let Some(live) = mesh.atlases.get(id) {
                        pending_copies.retain(|c| c.texture != live.texture);
                        touched_textures.retain(|t| t.texture != live.texture);
                        if !staged_freed_atlases.contains(id) {
                            staged_freed_atlases.push(*id);
                        }
                    }
                }
            }
        }

        // 2. Stage atlas upload bytes into the ring's grow-only upload buffer (only when dirty).
        let mut atlas_copies = Vec::with_capacity(pending_copies.len());
        let mut overflow_upload_buf = None;
        if !pending_copies.is_empty() {
            // Re-pack offsets tightly in case superseded copies were retained out.
            let mut packed_bytes: u64 = 0;
            for c in &mut pending_copies {
                let off = match align_up_u64(packed_bytes, OVERLAY_MESH_UPLOAD_ALIGN) {
                    Some(o) => o,
                    None => {
                        cleanup_staged(
                            &self.host,
                            mesh,
                            &mut staged_atlases,
                            &mut overflow_upload_buf,
                        );
                        return Err(GpuError::OutOfRange);
                    }
                };
                c.buf_offset = off;
                packed_bytes = match off.checked_add(c.rgba8.len() as u64) {
                    Some(b) => b,
                    None => {
                        cleanup_staged(
                            &self.host,
                            mesh,
                            &mut staged_atlases,
                            &mut overflow_upload_buf,
                        );
                        return Err(GpuError::OutOfRange);
                    }
                };
            }

            let upload_buf = if let Some(idx) = ring_index {
                let needs_buf = mesh.ring_upload_bufs[idx]
                    .as_ref()
                    .is_none_or(|b| b.capacity < packed_bytes);
                if needs_buf {
                    let alloc_bytes = packed_bytes
                        .checked_next_power_of_two()
                        .unwrap_or(packed_bytes)
                        .max(OVERLAY_MESH_UPLOAD_MIN_BYTES);
                    let desc = BufferDesc::new(
                        alloc_bytes,
                        BufferUsage {
                            copy_source: true,
                            ..BufferUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Upload);
                    let buffer = match self.host.create_buffer(&desc) {
                        Ok(b) => b,
                        Err(err) => {
                            cleanup_staged(
                                &self.host,
                                mesh,
                                &mut staged_atlases,
                                &mut overflow_upload_buf,
                            );
                            return Err(err);
                        }
                    };
                    if let Some(old) = mesh.ring_upload_bufs[idx].replace(OverlayMeshUploadBuf {
                        buffer,
                        capacity: alloc_bytes,
                    }) {
                        // Ring slot `idx` already retired before acquisition.
                        self.host.destroy_buffer(old.buffer);
                    }
                }
                mesh.ring_upload_bufs[idx]
                    .as_ref()
                    .expect("ring upload buffer initialized")
                    .buffer
            } else {
                let alloc_bytes = packed_bytes.max(4096);
                let desc = BufferDesc::new(
                    alloc_bytes,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let buffer = match self.host.create_buffer(&desc) {
                    Ok(b) => b,
                    Err(err) => {
                        cleanup_staged(
                            &self.host,
                            mesh,
                            &mut staged_atlases,
                            &mut overflow_upload_buf,
                        );
                        return Err(err);
                    }
                };
                overflow_upload_buf = Some(buffer);
                buffer
            };

            let mut mapped = match self.host.map_buffer(upload_buf, 0, packed_bytes) {
                Ok(m) => m,
                Err(err) => {
                    cleanup_staged(
                        &self.host,
                        mesh,
                        &mut staged_atlases,
                        &mut overflow_upload_buf,
                    );
                    return Err(err);
                }
            };
            let mut write_err = None;
            for copy in &pending_copies {
                if let Err(err) = mapped.write(copy.buf_offset, &copy.rgba8) {
                    write_err = Some(err);
                    break;
                }
                let row_pitch = copy.width.saturating_mul(4);
                let slice_pitch = row_pitch.saturating_mul(copy.height);
                atlas_copies.push(BufferTextureCopy {
                    buffer: upload_buf,
                    buffer_offset: copy.buf_offset,
                    row_pitch,
                    slice_pitch,
                    texture: TextureSubresource::whole(copy.texture, TextureAspect::Color)
                        .at(Offset3::new(copy.x, copy.y, 0)),
                    extent: Extent3::texture_2d(copy.width, copy.height),
                });
            }
            self.host.unmap_buffer(mapped);
            if let Some(err) = write_err {
                cleanup_staged(
                    &self.host,
                    mesh,
                    &mut staged_atlases,
                    &mut overflow_upload_buf,
                );
                return Err(err);
            }
        }

        // 3. Validate and collect clipped draw calls referencing staged or live atlas textures.
        let total_indices = frame.indices.len() as u64;
        let mut draws = Vec::with_capacity(frame.draws.len().min(MAX_OVERLAY_MESH_DRAWS));
        for draw in frame.draws.iter().take(MAX_OVERLAY_MESH_DRAWS) {
            if draw.index_count == 0 {
                continue;
            }
            let end_idx = u64::from(draw.first_index).saturating_add(u64::from(draw.index_count));
            if end_idx > total_indices {
                continue;
            }
            let atlas = staged_atlases.get(&draw.texture_id).or_else(|| {
                (!staged_freed_atlases.contains(&draw.texture_id))
                    .then(|| mesh.atlases.get(&draw.texture_id))
                    .flatten()
            });
            let Some(atlas) = atlas else {
                continue;
            };
            let Some(scissor) = clamp_mesh_scissor(draw.scissor, dst_w, dst_h) else {
                continue;
            };
            draws.push(PreparedMeshDrawCall {
                srv_slot: atlas.heap_slot,
                scissor,
                first_index: draw.first_index,
                index_count: draw.index_count,
                base_vertex: draw.base_vertex,
            });
        }
        if draws.is_empty() && atlas_copies.is_empty() && staged_freed_atlases.is_empty() {
            cleanup_staged(
                &self.host,
                mesh,
                &mut staged_atlases,
                &mut overflow_upload_buf,
            );
            return Ok(None);
        }

        // 4. Upload vertex + index buffer ONLY when `generation` changed (zero steady-state uploads).
        let v_bytes = vertices_as_bytes(&frame.vertices);
        let i_bytes = indices_as_bytes(&frame.indices);
        let vertex_bytes = v_bytes.len() as u64;
        let index_offset = match align_up_u64(vertex_bytes, 4) {
            Some(o) => o,
            None => {
                cleanup_staged(
                    &self.host,
                    mesh,
                    &mut staged_atlases,
                    &mut overflow_upload_buf,
                );
                return Err(GpuError::OutOfRange);
            }
        };
        let index_bytes = i_bytes.len() as u64;
        let geom_total_bytes = match index_offset.checked_add(index_bytes) {
            Some(b) => b,
            None => {
                cleanup_staged(
                    &self.host,
                    mesh,
                    &mut staged_atlases,
                    &mut overflow_upload_buf,
                );
                return Err(GpuError::OutOfRange);
            }
        };

        let reuse_current = mesh.current_geom.as_ref().is_some_and(|g| {
            g.generation == frame.generation
                && g.vertex_bytes == vertex_bytes
                && g.index_bytes == index_bytes
        });

        let (geom_buffer, staged_geom, staged_geom_retire_fences) = if reuse_current {
            let cur = mesh
                .current_geom
                .as_ref()
                .expect("current_geom checked above");
            (cur.buffer, None, Vec::new())
        } else {
            let mut chosen = mesh
                .recycled_geom_bufs
                .iter()
                .position(|b| b.capacity >= geom_total_bytes)
                .map(|idx| mesh.recycled_geom_bufs.swap_remove(idx));
            if chosen.is_none() {
                let alloc_bytes = geom_total_bytes
                    .checked_next_power_of_two()
                    .unwrap_or(geom_total_bytes)
                    .max(OVERLAY_MESH_GEOM_MIN_BYTES);
                let desc = BufferDesc::new(
                    alloc_bytes,
                    BufferUsage {
                        vertex: true,
                        index: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let buffer = match self.host.create_buffer(&desc) {
                    Ok(b) => b,
                    Err(err) => {
                        cleanup_staged(
                            &self.host,
                            mesh,
                            &mut staged_atlases,
                            &mut overflow_upload_buf,
                        );
                        return Err(err);
                    }
                };
                chosen = Some(OverlayGeomBuf {
                    buffer,
                    capacity: alloc_bytes,
                    generation: 0,
                    vertex_bytes: 0,
                    index_offset: 0,
                    index_bytes: 0,
                });
            }
            let mut geom = chosen.expect("geometry buffer allocated or recycled");
            let mut mapped = match self.host.map_buffer(geom.buffer, 0, geom_total_bytes) {
                Ok(m) => m,
                Err(err) => {
                    mesh.recycle_geom_buf(&self.host, geom);
                    cleanup_staged(
                        &self.host,
                        mesh,
                        &mut staged_atlases,
                        &mut overflow_upload_buf,
                    );
                    return Err(err);
                }
            };
            let write_res = mapped
                .write(0, v_bytes)
                .and_then(|()| mapped.write(index_offset, i_bytes));
            self.host.unmap_buffer(mapped);
            if let Err(err) = write_res {
                mesh.recycle_geom_buf(&self.host, geom);
                cleanup_staged(
                    &self.host,
                    mesh,
                    &mut staged_atlases,
                    &mut overflow_upload_buf,
                );
                return Err(err);
            }
            geom.generation = frame.generation;
            geom.vertex_bytes = vertex_bytes;
            geom.index_offset = index_offset;
            geom.index_bytes = index_bytes;
            let buf_id = geom.buffer;
            (buf_id, Some(geom), in_flight_fences.to_vec())
        };

        let scale_x = 2.0f32 / frame.screen_size_points[0];
        let scale_y = 2.0f32 / frame.screen_size_points[1];
        let push_constants = [scale_x.to_bits(), scale_y.to_bits(), 0, 0];

        Ok(Some(PreparedMeshOverlayFrame {
            pipeline: mesh.pipeline,
            srv_heap: mesh.srv_heap,
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: dst_w as f32,
                height: dst_h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            push_constants,
            geom_buffer,
            vertex_bytes,
            index_offset,
            index_bytes,
            atlas_transitions: touched_textures,
            atlas_copies,
            draws,
            staged_atlases,
            staged_freed_atlases,
            atlas_retire_fences: in_flight_fences.to_vec(),
            consumed_atlas_updates: atlas_updates,
            staged_geom,
            staged_geom_retire_fences,
            overflow_upload_buf,
        }))
    }

    pub(super) fn record_mesh_overlay_draws(
        &self,
        cmd: CommandListId,
        prepared: &PreparedMeshOverlayFrame,
    ) -> GpuResult<()> {
        if prepared.draws.is_empty() {
            return Ok(());
        }
        self.host.bind_graphics_pipeline(cmd, prepared.pipeline)?;
        self.host.set_viewports(cmd, &[prepared.viewport])?;
        self.host
            .set_root_constants(cmd, RootConstants::new(0, &prepared.push_constants))?;
        self.host.set_vertex_buffers(
            cmd,
            0,
            &[VertexBufferView {
                buffer: prepared.geom_buffer,
                offset: 0,
                stride: std::mem::size_of::<OverlayVertex>() as u32,
                size: prepared.vertex_bytes,
            }],
        )?;
        self.host.set_index_buffer(
            cmd,
            IndexBufferView {
                buffer: prepared.geom_buffer,
                offset: prepared.index_offset,
                size: prepared.index_bytes,
                format: IndexFormat::Uint32,
            },
        )?;

        let mut bound_slot: Option<u32> = None;
        for draw in &prepared.draws {
            if bound_slot != Some(draw.srv_slot) {
                let srv_ranges = [DescriptorRange {
                    heap: prepared.srv_heap,
                    first: draw.srv_slot,
                    count: 1,
                }];
                self.host
                    .set_descriptor_table(cmd, DescriptorTable::new(1, &srv_ranges))?;
                bound_slot = Some(draw.srv_slot);
            }
            self.host.set_scissors(cmd, &[draw.scissor])?;
            self.host.draw_indexed(
                cmd,
                DrawIndexedArgs {
                    index_count: draw.index_count,
                    instance_count: 1,
                    first_index: draw.first_index,
                    base_vertex: draw.base_vertex,
                    first_instance: 0,
                },
            )?;
        }
        Ok(())
    }
}

impl PreparedMeshOverlayFrame {
    pub(super) fn push_barriers_to_copy_dest(&self, out: &mut Vec<Barrier>) {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        for tr in &self.atlas_transitions {
            if tr.state_before != ResourceState::CopyDest {
                out.push(Barrier::texture(
                    tr.texture,
                    whole,
                    tr.state_before,
                    ResourceState::CopyDest,
                ));
            }
        }
    }

    pub(super) fn push_barriers_to_shader_resource(&self, out: &mut Vec<Barrier>) {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        for tr in &self.atlas_transitions {
            out.push(Barrier::texture(
                tr.texture,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ));
        }
    }
}
