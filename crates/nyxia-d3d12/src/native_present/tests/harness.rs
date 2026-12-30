use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, CommandListKind, DescriptorTable, DrawArgs, LoadOp, RenderPassDesc, ScissorRect,
    SubmitDesc, TextureCopy, Viewport,
};
use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorRange};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{BlendState, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress, GpuError,
    GpuResult, GraphicsPipelineId, HostGpu, QueryHeapId, RootSignatureId, SwapchainId, TextureId,
    TextureViewId, TilePoolId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RecordedQueryOp {
    Reset {
        heap: QueryHeapId,
        first: u32,
        count: u32,
    },
    WriteTimestamp {
        heap: QueryHeapId,
        index: u32,
    },
    Resolve {
        heap: QueryHeapId,
        first: u32,
        count: u32,
        destination: GpuAddress,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordedCmdEvent {
    WriteTimestamp(u32),
    ResolveQueries,
    CopyTexture { src: TextureId, dst: TextureId },
    CopyBufferToTexture,
    BeginRenderPass(LoadOp),
    EndRenderPass,
    Draw,
    DrawIndexed(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordedViewEvent {
    BeginList(CommandListId),
    Write {
        heap: DescriptorHeapId,
        slot: u32,
        view: TextureViewId,
    },
    Bind {
        list: CommandListId,
        heap: DescriptorHeapId,
        first: u32,
        count: u32,
    },
    Destroy(TextureViewId),
    Submit {
        list: CommandListId,
        fence: Option<(FenceId, u64)>,
    },
    WaitFence {
        fence: FenceId,
        value: u64,
    },
    WaitIdle,
}

/// Test stub wrapping [`MockHost`] with a working single-plane swapchain and call counters.
pub(crate) struct StubSwapchainHost {
    mock: MockHost,
    features: Features,
    pub(super) state: Mutex<StubState>,
    pub(super) map_calls: AtomicU32,
    pub(crate) texture_desc_calls: AtomicU32,
    pub(super) wait_fence_calls: AtomicU32,
    pub(super) wait_idle_calls: AtomicU32,
    pub(crate) copy_texture_calls: AtomicU32,
    pub(super) copy_buffer_to_texture_calls: AtomicU32,
    pub(crate) draw_calls: AtomicU32,
    pub(super) draw_indexed_calls: AtomicU32,
    pub(super) create_buffer_calls: AtomicU32,
    pub(super) acquire_calls: AtomicU32,
    pub(super) present_calls: AtomicU32,
    pub(super) resize_calls: AtomicU32,
    pub(super) destroy_swapchain_calls: AtomicU32,
    pub(super) create_query_heap_calls: AtomicU32,
    pub(super) reset_queries_calls: AtomicU32,
    pub(super) write_timestamp_calls: AtomicU32,
    pub(super) resolve_queries_calls: AtomicU32,
    pub(super) live_buffers: AtomicU32,
    pub(super) live_query_heaps: AtomicU32,
    pub(crate) live_views: AtomicU32,
    pub(super) live_pipelines: AtomicU32,
    pub(super) live_root_sigs: AtomicU32,
    pub(super) live_heaps: AtomicU32,
    pub(super) live_cmd_lists: AtomicU32,
    pub(super) live_fences: AtomicU32,
    pub(crate) live_textures: AtomicU32,
    pub(super) live_swapchains: AtomicU32,
    pub(super) manual_fences: Mutex<Option<HashMap<FenceId, u64>>>,
    pub(super) next_acquire_out_of_date: AtomicBool,
    pub(super) next_present_out_of_date: AtomicBool,
    pub(super) next_present_suboptimal: AtomicBool,
    pub(super) next_present_error: AtomicBool,
    pub(super) fail_next_view_create: AtomicBool,
    pub(super) next_resize_format: Mutex<Option<Format>>,
    pub(super) fail_create_query_heap: AtomicBool,
    pub(super) fail_create_buffer: AtomicBool,
    pub(super) fail_create_graphics_pipeline: AtomicBool,
    pub(super) fail_copy_buffer_to_texture: AtomicBool,
    pub(super) reject_srgb_reinterpret_view: AtomicBool,
    pub(super) created_view_formats: Mutex<Vec<Format>>,
    pub(super) created_texture_formats: Mutex<Vec<Format>>,
    pub(crate) recorded_barriers: Mutex<Vec<(TextureId, ResourceState, ResourceState)>>,
    pub(super) recorded_texture_copies: Mutex<Vec<(TextureId, TextureId)>>,
    pub(super) recorded_buffer_to_texture_copies:
        Mutex<Vec<gantry_host_api::command::BufferTextureCopy>>,
    pub(crate) recorded_cmd_events: Mutex<Vec<RecordedCmdEvent>>,
    pub(super) recorded_render_pass_loads: Mutex<Vec<LoadOp>>,
    pub(crate) recorded_blend_states: Mutex<Vec<BlendState>>,
    pub(crate) recorded_viewports: Mutex<Vec<Viewport>>,
    pub(crate) recorded_scissors: Mutex<Vec<ScissorRect>>,
    pub(crate) record_view_events: AtomicBool,
    pub(crate) recorded_view_events: Mutex<Vec<RecordedViewEvent>>,
    pub(crate) present_delay_ms: AtomicU64,
    pub(crate) resize_delay_ms: AtomicU64,
    pub(crate) acquire_delay_ms: AtomicU64,
    pub(crate) copy_texture_delay_ms: AtomicU64,
    pub(crate) map_upload_delay_ms: AtomicU64,
    pub(crate) map_readback_delay_ms: AtomicU64,
    pub(crate) present_entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

struct StubSwapchain {
    info: SwapchainInfo,
    images: Vec<TextureId>,
    next_idx: u32,
    acquired: Option<u32>,
}

pub(super) struct StubState {
    next_sc_idx: u32,
    swapchains: HashMap<u32, StubSwapchain>,
    max_images: u32,
    next_qh_idx: u32,
    query_heaps: HashMap<u32, QueryHeapDesc>,
    buffers: HashMap<BufferId, (GpuAddress, u64)>,
    in_render_pass: HashMap<CommandListId, bool>,
    pub(super) recorded_query_ops: Vec<RecordedQueryOp>,
    pub(super) pending_timestamp_pairs: VecDeque<(u64, u64)>,
    pub(super) submitted_signals: Vec<(FenceId, u64)>,
}

impl StubSwapchainHost {
    pub(crate) fn new(single_plane_swapchain: bool) -> Arc<Self> {
        Self::with_timestamps(single_plane_swapchain, false, 0)
    }

    pub(crate) fn with_timestamps(
        single_plane_swapchain: bool,
        timestamps: bool,
        timestamp_frequency: u64,
    ) -> Arc<Self> {
        let mut features = Features::default();
        features.single_plane_swapchain = single_plane_swapchain;
        features.timestamps = timestamps;
        features.timestamp_frequency = timestamp_frequency;
        Arc::new(Self {
            mock: MockHost::new(),
            features,
            state: Mutex::new(StubState {
                next_sc_idx: 1,
                swapchains: HashMap::new(),
                max_images: 4,
                next_qh_idx: 1,
                query_heaps: HashMap::new(),
                buffers: HashMap::new(),
                in_render_pass: HashMap::new(),
                recorded_query_ops: Vec::new(),
                pending_timestamp_pairs: VecDeque::new(),
                submitted_signals: Vec::new(),
            }),
            map_calls: AtomicU32::new(0),
            texture_desc_calls: AtomicU32::new(0),
            wait_fence_calls: AtomicU32::new(0),
            wait_idle_calls: AtomicU32::new(0),
            copy_texture_calls: AtomicU32::new(0),
            copy_buffer_to_texture_calls: AtomicU32::new(0),
            draw_calls: AtomicU32::new(0),
            draw_indexed_calls: AtomicU32::new(0),
            create_buffer_calls: AtomicU32::new(0),
            acquire_calls: AtomicU32::new(0),
            present_calls: AtomicU32::new(0),
            resize_calls: AtomicU32::new(0),
            destroy_swapchain_calls: AtomicU32::new(0),
            create_query_heap_calls: AtomicU32::new(0),
            reset_queries_calls: AtomicU32::new(0),
            write_timestamp_calls: AtomicU32::new(0),
            resolve_queries_calls: AtomicU32::new(0),
            live_buffers: AtomicU32::new(0),
            live_query_heaps: AtomicU32::new(0),
            live_views: AtomicU32::new(0),
            live_pipelines: AtomicU32::new(0),
            live_root_sigs: AtomicU32::new(0),
            live_heaps: AtomicU32::new(0),
            live_cmd_lists: AtomicU32::new(0),
            live_fences: AtomicU32::new(0),
            live_textures: AtomicU32::new(0),
            live_swapchains: AtomicU32::new(0),
            manual_fences: Mutex::new(None),
            next_acquire_out_of_date: AtomicBool::new(false),
            next_present_out_of_date: AtomicBool::new(false),
            next_present_suboptimal: AtomicBool::new(false),
            next_present_error: AtomicBool::new(false),
            fail_next_view_create: AtomicBool::new(false),
            next_resize_format: Mutex::new(None),
            fail_create_query_heap: AtomicBool::new(false),
            fail_create_buffer: AtomicBool::new(false),
            fail_create_graphics_pipeline: AtomicBool::new(false),
            fail_copy_buffer_to_texture: AtomicBool::new(false),
            reject_srgb_reinterpret_view: AtomicBool::new(false),
            created_view_formats: Mutex::new(Vec::new()),
            created_texture_formats: Mutex::new(Vec::new()),
            recorded_barriers: Mutex::new(Vec::new()),
            recorded_texture_copies: Mutex::new(Vec::new()),
            recorded_buffer_to_texture_copies: Mutex::new(Vec::new()),
            recorded_cmd_events: Mutex::new(Vec::new()),
            recorded_render_pass_loads: Mutex::new(Vec::new()),
            recorded_blend_states: Mutex::new(Vec::new()),
            recorded_viewports: Mutex::new(Vec::new()),
            recorded_scissors: Mutex::new(Vec::new()),
            record_view_events: AtomicBool::new(false),
            recorded_view_events: Mutex::new(Vec::new()),
            present_delay_ms: AtomicU64::new(0),
            resize_delay_ms: AtomicU64::new(0),
            acquire_delay_ms: AtomicU64::new(0),
            copy_texture_delay_ms: AtomicU64::new(0),
            map_upload_delay_ms: AtomicU64::new(0),
            map_readback_delay_ms: AtomicU64::new(0),
            present_entered: Mutex::new(None),
        })
    }

    pub(crate) fn push_timestamp_pair(&self, start: u64, end: u64) {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_timestamp_pairs
            .push_back((start, end));
    }

    fn create_sc_images(
        &self,
        width: u32,
        height: u32,
        format: Format,
        count: u32,
    ) -> Vec<TextureId> {
        let mut imgs = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let desc = TextureDesc::texture_2d(
                width,
                height,
                format,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device)
            .starting_in(ResourceState::Present);
            imgs.push(self.mock.create_texture(&desc).expect("create sc image"));
        }
        imgs
    }
}

impl HostGpu for StubSwapchainHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.mock.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.mock.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn create_buffer(&self, desc: &gantry_host_api::resource::BufferDesc) -> GpuResult<BufferId> {
        if self.fail_create_buffer.load(Ordering::Acquire) {
            return Err(GpuError::OutOfMemory);
        }
        let id = self.mock.create_buffer(desc)?;
        let addr = self.mock.buffer_address(id)?;
        self.create_buffer_calls.fetch_add(1, Ordering::AcqRel);
        self.live_buffers.fetch_add(1, Ordering::AcqRel);
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .buffers
            .insert(id, (addr, desc.size));
        Ok(id)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        if self
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .buffers
            .remove(&buffer)
            .is_some()
        {
            self.live_buffers.fetch_sub(1, Ordering::AcqRel);
        }
        self.mock.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<gantry_host_api::resource::BufferDesc> {
        self.mock.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<u64> {
        self.mock.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.map_calls.fetch_add(1, Ordering::AcqRel);
        let upload_delay = self.map_upload_delay_ms.load(Ordering::Acquire);
        let readback_delay = self.map_readback_delay_ms.load(Ordering::Acquire);
        if (upload_delay > 0 || readback_delay > 0)
            && let Ok(desc) = self.mock.buffer_desc(buffer)
        {
            let delay = match desc.memory {
                MemoryClass::Upload => upload_delay,
                MemoryClass::Readback => readback_delay,
                _ => 0,
            };
            if delay > 0 {
                std::thread::sleep(std::time::Duration::from_millis(delay));
            }
        }
        self.mock.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.mock.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let id = self.mock.create_texture(desc)?;
        self.live_textures.fetch_add(1, Ordering::AcqRel);
        self.created_texture_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(desc.format);
        Ok(id)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.live_textures.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.texture_desc_calls.fetch_add(1, Ordering::AcqRel);
        self.mock.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        if self.fail_next_view_create.swap(false, Ordering::AcqRel) {
            return Err(GpuError::OutOfMemory);
        }
        if self.reject_srgb_reinterpret_view.load(Ordering::Acquire) {
            let tex_fmt = self.mock.texture_desc(desc.texture)?.format;
            if tex_fmt.is_srgb() && desc.format != tex_fmt {
                return Err(GpuError::Unsupported("srgb view reinterpretation"));
            }
        }
        let id = self.mock.create_texture_view(desc)?;
        self.live_views.fetch_add(1, Ordering::AcqRel);
        self.created_view_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(desc.format);
        Ok(id)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        if self.record_view_events.load(Ordering::Acquire) {
            self.recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(RecordedViewEvent::Destroy(view));
        }
        self.live_views.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_texture_view(view);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        let id = self.mock.create_descriptor_heap(desc)?;
        self.live_heaps.fetch_add(1, Ordering::AcqRel);
        Ok(id)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.live_heaps.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.mock.write_descriptors(heap, first, descriptors)?;
        if self.record_view_events.load(Ordering::Acquire) {
            let mut events = self
                .recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for (offset, descriptor) in descriptors.iter().enumerate() {
                if let Descriptor::Texture(view) = *descriptor {
                    events.push(RecordedViewEvent::Write {
                        heap,
                        slot: first + offset as u32,
                        view,
                    });
                }
            }
        }
        Ok(())
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.mock.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.mock.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let id = self.mock.create_root_signature(desc)?;
        self.live_root_sigs.fetch_add(1, Ordering::AcqRel);
        Ok(id)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.live_root_sigs.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if self.fail_create_graphics_pipeline.load(Ordering::Acquire) {
            return Err(GpuError::Unsupported("injected graphics pipeline failure"));
        }
        let id = self.mock.create_graphics_pipeline(desc)?;
        self.live_pipelines.fetch_add(1, Ordering::AcqRel);
        if let Some(rt) = desc.render_targets.first() {
            self.recorded_blend_states
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(rt.blend);
        }
        Ok(id)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.live_pipelines.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.mock.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.mock.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = self.mock.create_command_list(kind)?;
        self.live_cmd_lists.fetch_add(1, Ordering::AcqRel);
        Ok(id)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.live_cmd_lists.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .in_render_pass
            .insert(list, false);
        let res = self.mock.begin_command_list(list);
        if res.is_ok() && self.record_view_events.load(Ordering::Acquire) {
            self.recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(RecordedViewEvent::BeginList(list));
        }
        res
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.mock.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .in_render_pass
            .insert(list, false);
        self.mock.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        {
            let mut rec = self
                .recorded_barriers
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for b in barriers {
                if let gantry_host_api::command::BarrierTarget::Texture { texture, .. } = b.target {
                    rec.push((texture, b.before, b.after));
                }
            }
        }
        self.mock.barriers(list, barriers)
    }
    fn copy_buffer(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> GpuResult<()> {
        self.mock.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.copy_texture_calls.fetch_add(1, Ordering::AcqRel);
        let delay = self.copy_texture_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
        self.recorded_texture_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((copy.src.texture, copy.dst.texture));
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::CopyTexture {
                src: copy.src.texture,
                dst: copy.dst.texture,
            });
        self.mock.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        if self.fail_copy_buffer_to_texture.load(Ordering::Acquire) {
            return Err(GpuError::OutOfMemory);
        }
        self.copy_buffer_to_texture_calls
            .fetch_add(1, Ordering::AcqRel);
        self.recorded_buffer_to_texture_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(*copy);
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::CopyBufferToTexture);
        self.mock.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.mock.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.mock.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.mock.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        if let Some(c) = desc.colors.first() {
            self.recorded_render_pass_loads
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(c.load);
            self.recorded_cmd_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(RecordedCmdEvent::BeginRenderPass(c.load));
        }
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .in_render_pass
            .insert(list, true);
        self.mock.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::EndRenderPass);
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .in_render_pass
            .insert(list, false);
        self.mock.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.recorded_viewports
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(viewports);
        self.mock.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.recorded_scissors
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(scissors);
        self.mock.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.mock.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.mock.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> GpuResult<()> {
        self.mock.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> GpuResult<()> {
        self.mock.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.mock.set_descriptor_table(list, table)?;
        if self.record_view_events.load(Ordering::Acquire) {
            let mut events = self
                .recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for range in table.ranges {
                events.push(RecordedViewEvent::Bind {
                    list,
                    heap: range.heap,
                    first: range.first,
                    count: range.count,
                });
            }
        }
        Ok(())
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> GpuResult<()> {
        self.mock.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        list: CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> GpuResult<()> {
        self.mock.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.draw_calls.fetch_add(1, Ordering::AcqRel);
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::Draw);
        self.mock.draw(list, args)
    }
    fn draw_indexed(
        &self,
        list: CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> GpuResult<()> {
        self.draw_indexed_calls.fetch_add(1, Ordering::AcqRel);
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::DrawIndexed(args.index_count));
        self.mock.draw_indexed(list, args)
    }
    fn dispatch(
        &self,
        list: CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> GpuResult<()> {
        self.mock.dispatch(list, args)
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        let id = self.mock.create_fence(initial_value)?;
        self.live_fences.fetch_add(1, Ordering::AcqRel);
        if let Some(map) = self
            .manual_fences
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_mut()
        {
            map.insert(id, initial_value);
        }
        Ok(id)
    }
    fn destroy_fence(&self, fence: FenceId) {
        if let Some(map) = self
            .manual_fences
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_mut()
        {
            map.remove(&fence);
        }
        self.live_fences.fetch_sub(1, Ordering::AcqRel);
        self.mock.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        if let Some(map) = self
            .manual_fences
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            return Ok(*map.get(&fence).unwrap_or(&0));
        }
        self.mock.fence_value(fence)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.mock.submit(desc)?;
        if let Some(signal) = desc.signal {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .submitted_signals
                .push((signal.fence, signal.value));
        }
        if self.record_view_events.load(Ordering::Acquire) {
            let fence = desc.signal.map(|s| (s.fence, s.value));
            let mut events = self
                .recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for &list in desc.command_lists {
                events.push(RecordedViewEvent::Submit { list, fence });
            }
        }
        Ok(())
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.wait_fence_calls.fetch_add(1, Ordering::AcqRel);
        self.mock.wait_fence(fence, value, timeout_ns)?;
        if self.record_view_events.load(Ordering::Acquire) {
            self.recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(RecordedViewEvent::WaitFence { fence, value });
        }
        Ok(())
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::AcqRel);
        self.mock.wait_idle()?;
        if self.record_view_events.load(Ordering::Acquire) {
            self.recorded_view_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(RecordedViewEvent::WaitIdle);
        }
        Ok(())
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        if !self.features.single_plane_swapchain {
            return Err(GpuError::Unsupported("swapchain"));
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if desc.image_count > st.max_images {
            return Err(GpuError::Unsupported("swapchain image count"));
        }
        let idx = st.next_sc_idx;
        st.next_sc_idx += 1;
        let images = self.create_sc_images(desc.width, desc.height, desc.format, desc.image_count);
        let info = SwapchainInfo {
            width: desc.width,
            height: desc.height,
            format: desc.format,
            image_count: desc.image_count,
            generation: 0,
        };
        st.swapchains.insert(
            idx,
            StubSwapchain {
                info,
                images,
                next_idx: 0,
                acquired: None,
            },
        );
        self.live_swapchains.fetch_add(1, Ordering::AcqRel);
        Ok(SwapchainId::new(idx, 0))
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(sc) = st.swapchains.remove(&swapchain.index()) {
            for img in sc.images {
                self.mock.destroy_texture(img);
            }
            self.live_swapchains.fetch_sub(1, Ordering::AcqRel);
            self.destroy_swapchain_calls.fetch_add(1, Ordering::AcqRel);
        }
    }
    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.swapchains
            .get(&swapchain.index())
            .map(|s| s.info)
            .ok_or(GpuError::InvalidHandle)
    }
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        _timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.acquire_calls.fetch_add(1, Ordering::AcqRel);
        std::thread::sleep(std::time::Duration::from_millis(
            self.acquire_delay_ms.load(Ordering::Acquire),
        ));
        if self.next_acquire_out_of_date.swap(false, Ordering::AcqRel) {
            return Err(GpuError::OutOfDate);
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let sc = st
            .swapchains
            .get_mut(&swapchain.index())
            .ok_or(GpuError::InvalidHandle)?;
        if sc.info.is_empty() {
            return Err(GpuError::OutOfDate);
        }
        if sc.acquired.is_some() {
            return Err(GpuError::InvalidArgument("an image is still acquired"));
        }
        let idx = sc.next_idx % sc.info.image_count;
        sc.next_idx = sc.next_idx.wrapping_add(1);
        sc.acquired = Some(idx);
        Ok(AcquiredImage {
            index: idx,
            texture: sc.images[idx as usize],
            suboptimal: false,
        })
    }
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.present_calls.fetch_add(1, Ordering::AcqRel);
        let delay = self.present_delay_ms.load(Ordering::Acquire);
        if let Some(tx) = self
            .present_entered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            let _ = tx.send(());
        }
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
        if self.next_present_error.swap(false, Ordering::AcqRel) {
            // Intentionally leave `sc.acquired` set to simulate a host that did not release.
            return Err(GpuError::OutOfMemory);
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let sc = st
            .swapchains
            .get_mut(&swapchain.index())
            .ok_or(GpuError::InvalidHandle)?;
        if sc.acquired != Some(image.index) {
            return Err(GpuError::InvalidArgument("image is not currently acquired"));
        }
        sc.acquired = None;
        Ok(PresentResult {
            out_of_date: self.next_present_out_of_date.swap(false, Ordering::AcqRel),
            suboptimal: self.next_present_suboptimal.swap(false, Ordering::AcqRel),
        })
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.resize_calls.fetch_add(1, Ordering::AcqRel);
        let delay = self.resize_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let sc = st
            .swapchains
            .get_mut(&swapchain.index())
            .ok_or(GpuError::InvalidHandle)?;
        if width == 0 || height == 0 {
            sc.info.width = 0;
            sc.info.height = 0;
            return Ok(sc.info);
        }
        let old_imgs = std::mem::take(&mut sc.images);
        for img in old_imgs {
            self.mock.destroy_texture(img);
        }
        if let Some(format) = self
            .next_resize_format
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            sc.info.format = format;
        }
        sc.images = self.create_sc_images(width, height, sc.info.format, sc.info.image_count);
        sc.info.width = width;
        sc.info.height = height;
        sc.info.generation = sc.info.generation.wrapping_add(1);
        sc.acquired = None;
        Ok(sc.info)
    }
    fn create_query_heap(
        &self,
        desc: &gantry_host_api::query::QueryHeapDesc,
    ) -> GpuResult<QueryHeapId> {
        self.create_query_heap_calls.fetch_add(1, Ordering::AcqRel);
        if self.fail_create_query_heap.load(Ordering::Acquire) {
            return Err(GpuError::OutOfMemory);
        }
        if desc.kind == QueryKind::Timestamp && !self.features.timestamps {
            return Err(GpuError::Unsupported("timestamps"));
        }
        if desc.count == 0 {
            return Err(GpuError::InvalidArgument("empty query heap"));
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let idx = st.next_qh_idx;
        st.next_qh_idx += 1;
        st.query_heaps.insert(idx, *desc);
        self.live_query_heaps.fetch_add(1, Ordering::AcqRel);
        Ok(QueryHeapId::new(idx, 0))
    }
    fn destroy_query_heap(&self, heap: QueryHeapId) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.query_heaps.remove(&heap.index()).is_some() {
            self.live_query_heaps.fetch_sub(1, Ordering::AcqRel);
        }
    }
    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.reset_queries_calls.fetch_add(1, Ordering::AcqRel);
        if !self.features.timestamps {
            return Err(GpuError::Unsupported("queries"));
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if *st.in_render_pass.get(&list).unwrap_or(&false) {
            return Err(GpuError::InvalidArgument(
                "query reset inside a render pass",
            ));
        }
        let desc = *st
            .query_heaps
            .get(&range.heap.index())
            .ok_or(GpuError::InvalidHandle)?;
        if range.end() > desc.count {
            return Err(GpuError::OutOfRange);
        }
        st.recorded_query_ops.push(RecordedQueryOp::Reset {
            heap: range.heap,
            first: range.first,
            count: range.count,
        });
        Ok(())
    }
    fn write_timestamp(
        &self,
        _list: CommandListId,
        heap: QueryHeapId,
        index: u32,
    ) -> GpuResult<()> {
        self.write_timestamp_calls.fetch_add(1, Ordering::AcqRel);
        if !self.features.timestamps {
            return Err(GpuError::Unsupported("timestamps"));
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let desc = *st
            .query_heaps
            .get(&heap.index())
            .ok_or(GpuError::InvalidHandle)?;
        if desc.kind != QueryKind::Timestamp {
            return Err(GpuError::InvalidArgument(
                "query heap is not a timestamp heap",
            ));
        }
        if index >= desc.count {
            return Err(GpuError::OutOfRange);
        }
        st.recorded_query_ops
            .push(RecordedQueryOp::WriteTimestamp { heap, index });
        drop(st);
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::WriteTimestamp(index));
        Ok(())
    }
    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.resolve_queries_calls.fetch_add(1, Ordering::AcqRel);
        if !self.features.timestamps {
            return Err(GpuError::Unsupported("queries"));
        }
        if destination % QueryRange::RESULT_BYTES != 0 {
            return Err(GpuError::InvalidArgument(
                "query resolve destination alignment",
            ));
        }
        let (target_buf, target_offset, pair) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if *st.in_render_pass.get(&list).unwrap_or(&false) {
                return Err(GpuError::InvalidArgument(
                    "query resolve inside a render pass",
                ));
            }
            let desc = *st
                .query_heaps
                .get(&range.heap.index())
                .ok_or(GpuError::InvalidHandle)?;
            if range.end() > desc.count {
                return Err(GpuError::OutOfRange);
            }
            let found = st.buffers.iter().find_map(|(&id, &(base, size))| {
                if destination >= base && destination + range.resolved_bytes() <= base + size {
                    Some((id, destination - base))
                } else {
                    None
                }
            });
            let (buf_id, offset) =
                found.ok_or(GpuError::InvalidArgument("address is not in a buffer"))?;
            st.recorded_query_ops.push(RecordedQueryOp::Resolve {
                heap: range.heap,
                first: range.first,
                count: range.count,
                destination,
            });
            let pair = st.pending_timestamp_pairs.pop_front();
            (buf_id, offset, pair)
        };
        self.recorded_cmd_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCmdEvent::ResolveQueries);
        if let Some((t0, t1)) = pair {
            let mut bytes = [0u8; 16];
            bytes[0..8].copy_from_slice(&t0.to_le_bytes());
            bytes[8..16].copy_from_slice(&t1.to_le_bytes());
            let mut mapped = self.mock.map_buffer(target_buf, target_offset, 16)?;
            let write_res = mapped.write(0, &bytes);
            self.mock.unmap_buffer(mapped);
            write_res?;
        }
        Ok(())
    }
    fn create_tile_pool(
        &self,
        desc: &gantry_host_api::sparse::TilePoolDesc,
    ) -> GpuResult<TilePoolId> {
        self.mock.create_tile_pool(desc)
    }
}

pub(super) fn make_src_tex(
    host: &Arc<StubSwapchainHost>,
    w: u32,
    h: u32,
    fmt: Format,
    sampled: bool,
) -> TextureId {
    host.create_texture(
        &TextureDesc::texture_2d(
            w,
            h,
            fmt,
            TextureUsage {
                sampled,
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(ResourceState::Common),
    )
    .expect("create src texture")
}
