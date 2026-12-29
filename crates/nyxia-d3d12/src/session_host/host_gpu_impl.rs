use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs,
    RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor, ScissorRect, SubmitDesc,
    TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features, MemoryBudgetUsage};
use gantry_host_api::execution::{GlobalBarrier, MemoryCopy, SyncStages, ValueWait, ValueWrite};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx, ShaderCode, ShaderDesc,
};
use gantry_host_api::query::{QueryHeapDesc, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MemoryHeapDesc, MemoryRequirements, ResourceState, SubresourceRange,
    TextureDesc, TextureViewDesc,
};
use gantry_host_api::sparse::{TileMapping, TilePoolDesc};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, MappedRange, QueryHeapId, RootSignatureId, SwapchainId,
    TextureId, TextureViewId, TilePoolId,
};

use super::counters::{BufferResidencyKind, ResourceTracker, estimate_texture_bytes};
use super::{ActiveMapping, CLOSED_PROBE_FENCE, MappingKey, SessionHostGpu};
use crate::frame_cost::{self, Breakdown, Category, gpu::SpanKind};

/// Tell the frame accounting when the host reports a lost device.
fn noting_device_loss<T>(result: GpuResult<T>) -> GpuResult<T> {
    if matches!(result, Err(GpuError::DeviceLost)) {
        frame_cost::note_device_lost();
    }
    result
}

struct InFlightCompileGuard<'a>(&'a AtomicU64);

impl<'a> InFlightCompileGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InFlightCompileGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The SPIR-V words of a stage, empty for other code.
fn spirv<'a>(shader: &ShaderDesc<'a>) -> &'a [u32] {
    match shader.code {
        ShaderCode::Spirv(words) => words,
        ShaderCode::Dxil(_) => &[],
    }
}

impl HostGpu for SessionHostGpu {
    // ── device ──────────────────────────────────────────────────────────────

    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    fn device_info(&self) -> DeviceInfo {
        self.inner_arc()
            .map_or(self.cached_device_info, |h| h.device_info())
    }

    fn features(&self) -> &Features {
        &self.features
    }

    // ── buffers ─────────────────────────────────────────────────────────────

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let _cost = frame_cost::scope(Category::HostAlloc);
        let id = self.require_inner("create_buffer")?.create_buffer(desc)?;
        self.track_resources(|t| {
            t.insert_buffer(id, desc.size, BufferResidencyKind::Allocated);
        });
        Ok(id)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        let _cost = frame_cost::scope(Category::HostAlloc);
        if let Some(inner) = self.inner_arc() {
            inner.destroy_buffer(buffer);
            self.track_resources(|t| {
                t.remove_buffer(buffer);
            });
        }
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.require_inner("buffer_desc")?.buffer_desc(buffer)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.require_inner("buffer_address")?.buffer_address(buffer)
    }

    fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
        self.require_inner("buffer_host_ptr")?
            .buffer_host_ptr(buffer)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let inner = self.require_inner("map_buffer")?;
        let inner_range = inner.map_buffer(buffer, offset, size)?;
        let key = MappingKey {
            buffer: inner_range.buffer(),
            offset: inner_range.offset(),
            len: inner_range.len(),
            address: inner_range.address(),
        };
        let inner_token = inner_range.host();
        let _ = inner_range;
        let inserted = {
            let mut mappings = self
                .active_mappings
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match mappings.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(ActiveMapping { inner, inner_token });
                    None
                }
                Entry::Occupied(_) => Some(inner),
            }
        };
        if let Some(dup_inner) = inserted {
            // SAFETY: `dup_inner` just returned this exact range with `inner_token`.
            let dup_range = unsafe {
                MappedRange::new(key.buffer, key.offset, key.len, key.address, inner_token)
            };
            dup_inner.unmap_buffer(dup_range);
            return Err(GpuError::InvalidArgument("duplicate active buffer mapping"));
        }
        // SAFETY: `ActiveMapping` retains `inner` until `unmap_buffer` removes `key`,
        // keeping `key.address..key.address + key.len` valid even across a concurrent
        // `shutdown()`. `self.session_token` is unique to this `SessionHostGpu`.
        Ok(unsafe {
            MappedRange::new(
                key.buffer,
                key.offset,
                key.len,
                key.address,
                self.session_token,
            )
        })
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        if range.host() != self.session_token {
            return;
        }
        let key = MappingKey {
            buffer: range.buffer(),
            offset: range.offset(),
            len: range.len(),
            address: range.address(),
        };
        let entry = {
            let mut mappings = self
                .active_mappings
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            mappings.remove(&key)
        };
        let Some(entry) = entry else {
            return;
        };
        // SAFETY: `entry` was inserted by `map_buffer` on this `SessionHostGpu` with the
        // matching `entry.inner` and `entry.inner_token` that minted the mapping.
        let inner_range = unsafe {
            MappedRange::new(
                key.buffer,
                key.offset,
                key.len,
                key.address,
                entry.inner_token,
            )
        };
        entry.inner.unmap_buffer(inner_range);
        drop(entry.inner);
    }

    // ── textures and views ───────────────────────────────────────────────────

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let _cost = frame_cost::scope(Category::HostAlloc);
        let id = self.require_inner("create_texture")?.create_texture(desc)?;
        let estimated_bytes = estimate_texture_bytes(desc);
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.textures,
                &mut t.stats.textures,
                &mut t.stats.live_texture_estimated_bytes,
                &mut t.stats.peak_texture_estimated_bytes,
                id,
                estimated_bytes,
            );
        });
        Ok(id)
    }

    fn destroy_texture(&self, texture: TextureId) {
        let _cost = frame_cost::scope(Category::HostAlloc);
        if let Some(inner) = self.inner_arc() {
            inner.destroy_texture(texture);
            self.track_resources(|t| {
                ResourceTracker::remove_sized(
                    &mut t.textures,
                    &mut t.stats.textures,
                    &mut t.stats.live_texture_estimated_bytes,
                    texture,
                );
                t.remove_image_views_of(texture);
            });
        }
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.require_inner("texture_desc")?.texture_desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let id = self
            .require_inner("create_texture_view")?
            .create_texture_view(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(&mut t.texture_views, &mut t.stats.texture_views, id);
            t.insert_image_view(desc.texture, id);
        });
        Ok(id)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_texture_view(view);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.texture_views,
                    &mut t.stats.texture_views,
                    view,
                );
                t.remove_image_view(view);
            });
        }
    }

    // ── descriptors ──────────────────────────────────────────────────────────

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        let id = self
            .require_inner("create_descriptor_heap")?
            .create_descriptor_heap(desc)?;
        let stride = if desc.kind.is_sampler() { 16u64 } else { 32u64 };
        let estimated_bytes = u64::from(desc.count).saturating_mul(stride);
        self.track_resources(|t| {
            t.insert_descriptor_heap(id, estimated_bytes);
        });
        Ok(id)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_descriptor_heap(heap);
            self.track_resources(|t| {
                t.remove_descriptor_heap(heap);
            });
        }
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.require_inner("write_descriptors")?
            .write_descriptors(heap, first, descriptors)
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.require_inner("copy_descriptors")?
            .copy_descriptors(copies)
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        if let Some(inner) = self.inner_arc() {
            inner.descriptors_written(range);
        }
    }

    // ── pipelines ────────────────────────────────────────────────────────────

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let id = self
            .require_inner("create_root_signature")?
            .create_root_signature(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.root_signatures,
                &mut t.stats.root_signatures,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_root_signature(signature);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.root_signatures,
                    &mut t.stats.root_signatures,
                    signature,
                );
            });
        }
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner("create_graphics_pipeline")?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let _cost = frame_cost::scope(Category::PipelineCreate);
        let id = inner.create_graphics_pipeline(desc)?;
        if frame_cost::gpu_timing_enabled() {
            frame_cost::gpu::describe_graphics_pipeline(
                id,
                &[spirv(&desc.vertex), spirv(&desc.fragment)],
            );
        }
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_graphics_pipeline(pipeline);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.graphics_pipelines,
                    &mut t.stats.graphics_pipelines,
                    pipeline,
                );
            });
        }
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let inner = self.require_inner("create_compute_pipeline")?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let _cost = frame_cost::scope(Category::PipelineCreate);
        let id = inner.create_compute_pipeline(desc)?;
        if frame_cost::gpu_timing_enabled() {
            frame_cost::gpu::describe_compute_pipeline(id, &[spirv(&desc.shader)]);
        }
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.compute_pipelines,
                &mut t.stats.compute_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_compute_pipeline(pipeline);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.compute_pipelines,
                    &mut t.stats.compute_pipelines,
                    pipeline,
                );
            });
        }
    }

    // ── command lists ────────────────────────────────────────────────────────

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let inner = self.require_inner("create_command_list")?;
        let id = noting_device_loss(inner.create_command_list(kind))?;
        frame_cost::add_list_created();
        crate::cmdlist::host_lists::note_created();
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.list_created(id, kind);
        }
        self.track_resources(|t| {
            ResourceTracker::insert_handle(&mut t.command_lists, &mut t.stats.command_lists, id);
        });
        Ok(id)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        if let Some(inner) = self.inner_arc() {
            if let Some(timer) = self.gpu_timer(&inner) {
                timer.list_released(list, true);
            }
            inner.destroy_command_list(list);
            self.submitted_lists().remove(&list);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.command_lists,
                    &mut t.stats.command_lists,
                    list,
                );
            });
        }
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let inner = self.require_inner("begin_command_list")?;
        if frame_cost::enabled() && self.submitted_lists().remove(&list) {
            frame_cost::add_list_rebegun();
        }
        // Whatever was recorded and not submitted is gone, so are its spans.
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.list_released(list, false);
        }
        noting_device_loss(inner.begin_command_list(list))
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let inner = self.require_inner("end_command_list")?;
        noting_device_loss(match self.gpu_timer(&inner) {
            Some(timer) => timer.end_list(&*inner, list, || inner.end_command_list(list)),
            None => inner.end_command_list(list),
        })
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let inner = self.require_inner("reset_command_list")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.list_released(list, false);
        }
        inner.reset_command_list(list)
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        let inner = self.require_inner("barriers")?;
        if barriers.is_empty() || frame_cost::gpu_breakdown() == Breakdown::Off {
            return inner.barriers(list, barriers);
        }
        // `Common` and `Present` mean every stage, so such a call waits for all work before it.
        let every = |state| matches!(state, ResourceState::Common | ResourceState::Present);
        let all_stages = barriers.iter().any(|b| every(b.before) || every(b.after));
        let uav = barriers
            .iter()
            .filter(|b| {
                b.before == ResourceState::UnorderedAccess
                    && b.after == ResourceState::UnorderedAccess
            })
            .count() as u64;
        let tag = if all_stages {
            "resource_all_stages"
        } else {
            "resource"
        };
        self.gpu_command(
            &inner,
            list,
            SpanKind::Barrier,
            tag,
            |c| {
                c.barrier_calls += 1;
                c.all_stage_barrier_calls += u64::from(all_stages);
                c.barrier_entries += barriers.len() as u64;
                c.uav_entries += uav;
            },
            || inner.barriers(list, barriers),
        )
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        let inner = self.require_inner("copy_buffer")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "buffer",
            |c| c.copies += 1,
            || inner.copy_buffer(list, copy),
        )
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        let inner = self.require_inner("copy_texture")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "texture",
            |c| c.copies += 1,
            || inner.copy_texture(list, copy),
        )
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        let inner = self.require_inner("copy_buffer_to_texture")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "buffer_to_texture",
            |c| c.copies += 1,
            || inner.copy_buffer_to_texture(list, copy),
        )
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        let inner = self.require_inner("copy_texture_to_buffer")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "texture_to_buffer",
            |c| c.copies += 1,
            || inner.copy_texture_to_buffer(list, copy),
        )
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        let inner = self.require_inner("clear_render_target")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Clear,
            "render_target",
            |c| c.clears += 1,
            || inner.clear_render_target(list, view, color),
        )
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        let inner = self.require_inner("clear_depth_stencil")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Clear,
            "depth",
            |c| c.clears += 1,
            || inner.clear_depth_stencil(list, view, depth, stencil),
        )
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        let inner = self.require_inner("begin_render_pass")?;
        match self.gpu_timer(&inner) {
            Some(timer) => timer.begin_pass(&*inner, list, || inner.begin_render_pass(list, desc)),
            None => inner.begin_render_pass(list, desc),
        }
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        let inner = self.require_inner("end_render_pass")?;
        match self.gpu_timer(&inner) {
            Some(timer) => timer.end_pass(&*inner, list, || inner.end_render_pass(list)),
            None => inner.end_render_pass(list),
        }
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.require_inner("set_viewports")?
            .set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.require_inner("set_scissors")?
            .set_scissors(list, scissors)
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        let inner = self.require_inner("bind_graphics_pipeline")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.bound_graphics(list, pipeline);
        }
        inner.bind_graphics_pipeline(list, pipeline)
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        let inner = self.require_inner("bind_compute_pipeline")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.bound_compute(list, pipeline);
        }
        inner.bind_compute_pipeline(list, pipeline)
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.require_inner("set_root_constants")?
            .set_root_constants(list, constants)
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.require_inner("set_root_descriptor")?
            .set_root_descriptor(list, descriptor)
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.require_inner("set_descriptor_table")?
            .set_descriptor_table(list, table)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.require_inner("set_vertex_buffers")?
            .set_vertex_buffers(list, first_slot, views)
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.require_inner("set_index_buffer")?
            .set_index_buffer(list, view)
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        let inner = self.require_inner("draw")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.draw(list);
        }
        inner.draw(list, args)
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        let inner = self.require_inner("draw_indexed")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.draw(list);
        }
        inner.draw_indexed(list, args)
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        let inner = self.require_inner("dispatch")?;
        match self.gpu_timer(&inner) {
            Some(timer) => timer.dispatch(&*inner, list, false, || inner.dispatch(list, args)),
            None => inner.dispatch(list, args),
        }
    }

    // ── fences and submission ────────────────────────────────────────────────

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        let id = self
            .require_inner("create_fence")?
            .create_fence(initial_value)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(&mut t.fences, &mut t.stats.fences, id);
        });
        Ok(id)
    }

    fn destroy_fence(&self, fence: FenceId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_fence(fence);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(&mut t.fences, &mut t.stats.fences, fence);
            });
        }
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        if fence == CLOSED_PROBE_FENCE && self.inner_arc().is_none() {
            return Err(GpuError::DeviceLost);
        }
        noting_device_loss(self.require_inner("fence_value")?.fence_value(fence))
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let inner = self.require_inner("submit")?;
        frame_cost::add_submit();
        if frame_cost::enabled() {
            self.submitted_lists().extend(desc.command_lists);
        }
        let _cost = frame_cost::scope(Category::VkSubmit);
        noting_device_loss(match self.gpu_timer(&inner) {
            Some(timer) => timer.submit(&*inner, desc, frame_cost::current_queue(), |desc| {
                inner.submit(desc)
            }),
            None => inner.submit(desc),
        })
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        let inner = self.require_inner("wait_fence")?;
        let _cost = frame_cost::gpu_wait(value);
        noting_device_loss(inner.wait_fence(fence, value, timeout_ns))
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        noting_device_loss(
            self.require_inner("signal_fence")?
                .signal_fence(fence, value),
        )
    }

    fn wait_idle(&self) -> GpuResult<()> {
        let inner = self.require_inner("wait_idle")?;
        let _cost = frame_cost::gpu_wait(0);
        noting_device_loss(inner.wait_idle())
    }

    // ── swapchain ────────────────────────────────────────────────────────────

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.require_inner("create_swapchain")?
            .create_swapchain(desc)
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_swapchain(swapchain);
        }
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.require_inner("swapchain_info")?
            .swapchain_info(swapchain)
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        let _cost = frame_cost::scope(Category::PresentAcquire);
        noting_device_loss(
            self.require_inner("acquire_next_image")?
                .acquire_next_image(swapchain, timeout_ns),
        )
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        let _cost = frame_cost::scope(Category::VkPresent);
        noting_device_loss(self.require_inner("present")?.present(swapchain, image))
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        let _cost = frame_cost::scope(Category::PresentResize);
        self.require_inner("resize_swapchain")?
            .resize_swapchain(swapchain, width, height)
    }

    // ── indirect draws (RFC 0009) ────────────────────────────────────────────

    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let inner = self.require_inner("draw_indirect")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.draw(list);
        }
        inner.draw_indirect(list, args)
    }

    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let inner = self.require_inner("draw_indexed_indirect")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.draw(list);
        }
        inner.draw_indexed_indirect(list, args)
    }

    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        let inner = self.require_inner("dispatch_indirect")?;
        match self.gpu_timer(&inner) {
            Some(timer) => timer.dispatch(&*inner, list, true, || {
                inner.dispatch_indirect(list, address)
            }),
            None => inner.dispatch_indirect(list, address),
        }
    }

    // ── queries and timestamps (RFC 0009) ────────────────────────────────────

    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.require_inner("create_query_heap")?
            .create_query_heap(desc)
    }

    fn destroy_query_heap(&self, heap: QueryHeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_query_heap(heap);
        }
    }

    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.require_inner("reset_queries")?
            .reset_queries(list, range)
    }

    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.require_inner("begin_query")?
            .begin_query(list, heap, index)
    }

    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.require_inner("end_query")?
            .end_query(list, heap, index)
    }

    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.require_inner("resolve_queries")?
            .resolve_queries(list, range, destination)
    }

    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.require_inner("write_timestamp")?
            .write_timestamp(list, heap, index)
    }

    // ── mesh shaders (RFC 0009 / RFC 0014) ───────────────────────────────────

    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner("create_mesh_pipeline")?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let _cost = frame_cost::scope(Category::PipelineCreate);
        let id = inner.create_mesh_pipeline(desc)?;
        if frame_cost::gpu_timing_enabled() {
            frame_cost::gpu::describe_graphics_pipeline(
                id,
                &[
                    desc.task.as_ref().map_or(&[][..], spirv),
                    spirv(&desc.mesh),
                    spirv(&desc.fragment),
                ],
            );
        }
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        let inner = self.require_inner("draw_mesh_tasks")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.draw(list);
        }
        inner.draw_mesh_tasks(list, args)
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner("create_mesh_pipeline_ex")?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let _cost = frame_cost::scope(Category::PipelineCreate);
        let id = inner.create_mesh_pipeline_ex(desc)?;
        if frame_cost::gpu_timing_enabled() {
            frame_cost::gpu::describe_graphics_pipeline(
                id,
                &[
                    desc.base.task.as_ref().map_or(&[][..], spirv),
                    spirv(&desc.base.mesh),
                    spirv(&desc.base.fragment),
                ],
            );
        }
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let inner = self.require_inner("draw_mesh_tasks_indirect")?;
        if let Some(timer) = self.gpu_timer(&inner) {
            timer.draw(list);
        }
        inner.draw_mesh_tasks_indirect(list, args)
    }

    // ── sparse resources (RFC 0009) ──────────────────────────────────────────

    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self
            .require_inner("create_reserved_buffer")?
            .create_reserved_buffer(desc)?;
        self.track_resources(|t| {
            t.insert_buffer(id, desc.size, BufferResidencyKind::Allocated);
        });
        Ok(id)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let id = self
            .require_inner("create_reserved_texture")?
            .create_reserved_texture(desc)?;
        let estimated_bytes = estimate_texture_bytes(desc);
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.textures,
                &mut t.stats.textures,
                &mut t.stats.live_texture_estimated_bytes,
                &mut t.stats.peak_texture_estimated_bytes,
                id,
                estimated_bytes,
            );
        });
        Ok(id)
    }

    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.require_inner("create_tile_pool")?
            .create_tile_pool(desc)
    }

    fn destroy_tile_pool(&self, pool: TilePoolId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_tile_pool(pool);
        }
    }

    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        let _cost = frame_cost::scope(Category::HostAlloc);
        self.require_inner("update_tile_mappings")?
            .update_tile_mappings(mappings)
    }

    // ── global barriers (RFC 0010) ───────────────────────────────────────────

    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        let inner = self.require_inner("global_barriers")?;
        if barriers.is_empty() || frame_cost::gpu_breakdown() == Breakdown::Off {
            return inner.global_barriers(list, barriers);
        }
        let every = |stages: SyncStages| stages.contains(SyncStages::ALL);
        let full = barriers.iter().any(|b| every(b.before) && every(b.after));
        let one_sided = !full && barriers.iter().any(|b| every(b.before) || every(b.after));
        let tag = if full {
            "full"
        } else if one_sided {
            "one_sided"
        } else {
            "narrow"
        };
        self.gpu_command(
            &inner,
            list,
            SpanKind::Barrier,
            tag,
            |c| {
                if full {
                    c.full_barriers += 1;
                } else if one_sided {
                    c.one_sided_barriers += 1;
                } else {
                    c.narrow_barriers += 1;
                }
            },
            || inner.global_barriers(list, barriers),
        )
    }

    // ── memory commands (RFC 0010) ───────────────────────────────────────────

    fn copy_memory(&self, list: CommandListId, copy: MemoryCopy) -> GpuResult<()> {
        let inner = self.require_inner("copy_memory")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "memory",
            |c| c.copies += 1,
            || inner.copy_memory(list, copy),
        )
    }

    fn write_value(&self, list: CommandListId, write: ValueWrite) -> GpuResult<()> {
        self.require_inner("write_value")?.write_value(list, write)
    }

    // ── value waits (RFC 0010) ───────────────────────────────────────────────

    fn wait_value(&self, list: CommandListId, wait: ValueWait) -> GpuResult<()> {
        self.require_inner("wait_value")?.wait_value(list, wait)
    }

    // ── selective depth/stencil clears ──────────────────────────────────────

    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        let inner = self.require_inner("clear_depth_stencil_planes")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Clear,
            "depth_planes",
            |c| c.clears += 1,
            || inner.clear_depth_stencil_planes(list, view, depth, stencil),
        )
    }

    // ── extended samplers (RFC 0012) ─────────────────────────────────────────

    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        let id = self
            .require_inner("create_root_signature_ex")?
            .create_root_signature_ex(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.root_signatures,
                &mut t.stats.root_signatures,
                id,
            );
        });
        Ok(id)
    }

    // ── descriptor heap roots (RFC 0013) ─────────────────────────────────────

    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.require_inner("set_descriptor_heaps")?
            .set_descriptor_heaps(list, heaps)
    }

    // ── stencil reference ────────────────────────────────────────────────────

    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.require_inner("set_stencil_reference")?
            .set_stencil_reference(list, reference)
    }

    // ── depth bounds ─────────────────────────────────────────────────────────

    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.require_inner("set_depth_bounds")?
            .set_depth_bounds(list, min_depth, max_depth)
    }

    // ── graphics subgroup-size pinning ───────────────────────────────────────

    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner("create_graphics_pipeline_ex")?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let _cost = frame_cost::scope(Category::PipelineCreate);
        let id = inner.create_graphics_pipeline_ex(desc)?;
        if frame_cost::gpu_timing_enabled() {
            frame_cost::gpu::describe_graphics_pipeline(
                id,
                &[spirv(&desc.base.vertex), spirv(&desc.base.fragment)],
            );
        }
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    // ── blend factor, sparse render targets, multi/counted indirect dispatch ──

    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.require_inner("set_blend_factor")?
            .set_blend_factor(list, factor)
    }

    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        let inner = self.require_inner("begin_render_pass_ex")?;
        match self.gpu_timer(&inner) {
            Some(timer) => {
                timer.begin_pass(&*inner, list, || inner.begin_render_pass_ex(list, desc))
            }
            None => inner.begin_render_pass_ex(list, desc),
        }
    }

    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let inner = self.require_inner("dispatch_indirect_ex")?;
        match self.gpu_timer(&inner) {
            Some(timer) => timer.dispatch(&*inner, list, true, || {
                inner.dispatch_indirect_ex(list, args)
            }),
            None => inner.dispatch_indirect_ex(list, args),
        }
    }

    // ── host memory import ───────────────────────────────────────────────────

    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.inner_arc()
            .and_then(|h| h.host_memory_import_alignment())
    }

    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        let inner = self.require_inner("import_host_buffer")?;
        // SAFETY: caller upholds `HostGpu::import_host_buffer` preconditions.
        let id = unsafe { inner.import_host_buffer(desc, host_ptr)? };
        self.track_resources(|t| {
            t.insert_buffer(id, desc.size, BufferResidencyKind::ImportedHost);
        });
        Ok(id)
    }

    // ── placed resources & aliased heaps (RFC 0021) ──────────────────────────

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.require_inner("buffer_memory_requirements")?
            .buffer_memory_requirements(desc)
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.require_inner("texture_memory_requirements")?
            .texture_memory_requirements(desc)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        let _cost = frame_cost::scope(Category::HostAlloc);
        let id = self.require_inner("create_heap")?.create_heap(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.heaps,
                &mut t.stats.heaps,
                &mut t.stats.live_heap_bytes,
                &mut t.stats.peak_heap_bytes,
                id,
                desc.size,
            );
        });
        Ok(id)
    }

    fn destroy_heap(&self, heap: HeapId) {
        let _cost = frame_cost::scope(Category::HostAlloc);
        if let Some(inner) = self.inner_arc() {
            inner.destroy_heap(heap);
            self.track_resources(|t| {
                ResourceTracker::remove_sized(
                    &mut t.heaps,
                    &mut t.stats.heaps,
                    &mut t.stats.live_heap_bytes,
                    heap,
                );
            });
        }
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        let id = self
            .require_inner("create_placed_buffer")?
            .create_placed_buffer(heap, offset, desc)?;
        // Placed buffers share backing memory with `heap` (already counted in `live_heap_bytes`).
        self.track_resources(|t| {
            t.insert_buffer(id, 0, BufferResidencyKind::Placed);
        });
        Ok(id)
    }

    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        let id = self
            .require_inner("create_placed_texture")?
            .create_placed_texture(heap, offset, desc)?;
        // Placed textures share backing memory with `heap` (already counted in `live_heap_bytes`).
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.textures,
                &mut t.stats.textures,
                &mut t.stats.live_texture_estimated_bytes,
                &mut t.stats.peak_texture_estimated_bytes,
                id,
                0,
            );
        });
        Ok(id)
    }

    // ── transfer clears and resolve ──────────────────────────────────────────

    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        let inner = self.require_inner("resolve_texture")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "resolve",
            |c| c.copies += 1,
            || inner.resolve_texture(list, resolve),
        )
    }

    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        let inner = self.require_inner("fill_buffer")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Copy,
            "fill",
            |c| c.copies += 1,
            || inner.fill_buffer(list, fill),
        )
    }

    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        let inner = self.require_inner("clear_color_texture")?;
        self.gpu_command(
            &inner,
            list,
            SpanKind::Clear,
            "color",
            |c| c.clears += 1,
            || inner.clear_color_texture(list, texture, subresource, color),
        )
    }

    // ── live memory budget & usage ───────────────────────────────────────────

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        self.inner_arc().and_then(|h| h.memory_budget_usage())
    }

    fn memory_stats(&self) -> Option<gantry_host_api::HostMemoryStats> {
        self.inner_arc().and_then(|h| h.memory_stats())
    }
}
