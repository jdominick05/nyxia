//! Draw the planes of a multi-plane present into one image, which the presenter and the readback
//! then take like any other back buffer.
//!
//! Ordinary Gantry calls only: one render pass, one draw per plane and the fixed-function blend.
//! No overlay hardware and nothing that belongs to one host platform or GPU vendor. Where each
//! plane goes is decided by the caller ([`crate::queue`]).
//!
//! Blend: source over destination with premultiplied alpha, on black, writing colour only. Over
//! black the bottom plane keeps its colour whatever its alpha, and the image stays opaque.

use std::sync::Arc;

use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DescriptorTable, DrawArgs, LoadOp, RenderPassDesc,
    ScissorRect, StoreOp, SubmitDesc, Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, CullMode, DepthState, FillMode, FrontFace,
    GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState, RootParameter,
    RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    Format, ResourceState, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::{
    CommandListId, DescriptorHeapId, FenceId, GpuError, GpuResult, GraphicsPipelineId, HostGpu,
    RootSignatureId, TextureId, TextureViewId,
};

use super::shaders::{blit_fragment_spirv, blit_vertex_spirv};

/// Compositions that may be on the GPU at once before the next one waits.
const SLOTS: usize = 3;
/// The most planes one call can name.
pub(crate) const MAX_LAYERS: usize = 4;
/// Source views kept from one frame to the next: one per layer of every slot that may be in
/// flight plus the picture being recorded, so an eviction never touches a view still in use.
const VIEWS: usize = SLOTS * MAX_LAYERS;

const _: () = {
    assert!(SLOTS > 0);
    assert!(MAX_LAYERS > 0);
    assert!(VIEWS == SLOTS * MAX_LAYERS);
};

/// One plane, ready to draw.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    pub(crate) texture: TextureId,
    /// The format the plane is sampled as: the raw, not sRGB-decoding one.
    pub(crate) sample_format: Format,
    /// The state the texture is in, and is left in.
    pub(crate) state: ResourceState,
    /// Where the whole texture would land; `scissor` cuts out the part that is shown.
    pub(crate) viewport: Viewport,
    pub(crate) scissor: ScissorRect,
}

struct Slot {
    list: CommandListId,
    fence: FenceId,
    value: u64,
    /// Whether the last submission on this slot has not been waited on yet.
    in_flight: bool,
    heap: DescriptorHeapId,
    /// Views written into `heap` for the current recording or in-flight submission.
    views: Vec<TextureViewId>,
}

struct Pipeline {
    root_signature: RootSignatureId,
    pipeline: GraphicsPipelineId,
    format: Format,
}

struct Target {
    texture: TextureId,
    view: TextureViewId,
    width: u32,
    height: u32,
    format: Format,
}

/// The pass, its pipeline and the composed image. One per queue, made at the first use.
pub(crate) struct PlaneComposer {
    host: Arc<dyn HostGpu>,
    slots: Vec<Slot>,
    next: usize,
    /// Views of the planes' textures, least recently used first. A hit moves the entry to the
    /// back; eviction skips any view still referenced by the current or an in-flight slot. A
    /// texture that has been destroyed took its view with it, and its id is not used again.
    views: Vec<(TextureId, Format, TextureViewId)>,
    pipeline: Option<Pipeline>,
    target: Option<Target>,
}

impl PlaneComposer {
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> Self {
        Self {
            host,
            slots: Vec::new(),
            next: 0,
            views: Vec::with_capacity(VIEWS),
            pipeline: None,
            target: None,
        }
    }

    /// Width, height and format of the composed image, if there is one.
    pub(crate) fn output(&self) -> Option<(u32, u32, Format)> {
        self.target.as_ref().map(|t| (t.width, t.height, t.format))
    }

    /// Draw `layers`, bottom first, into the composed image and return it, with the layers that
    /// were left out because the host would not describe their texture. The image is left in
    /// [`ResourceState::ShaderResource`].
    pub(crate) fn compose(
        &mut self,
        layers: &[Layer],
        width: u32,
        height: u32,
        format: Format,
    ) -> GpuResult<(TextureId, Vec<(usize, GpuError)>)> {
        let layers = &layers[..layers.len().min(MAX_LAYERS)];
        self.ensure_pipeline(format)?;
        self.ensure_target(width, height, format)?;
        let index = self.take_slot()?;
        let heap = self.slots[index].heap;
        let mut drawn = Vec::with_capacity(layers.len());
        let mut failed = Vec::new();
        for (number, layer) in layers.iter().enumerate() {
            let at = drawn.len() as u32;
            let view = match self.source_view(layer) {
                Ok(view) => view,
                Err(err @ GpuError::DeviceLost) => {
                    self.slots[index].views.clear();
                    return Err(err);
                }
                Err(err) => {
                    failed.push((number, err));
                    continue;
                }
            };
            match self
                .host
                .write_descriptors(heap, at, &[Descriptor::Texture(view)])
            {
                Ok(()) => {
                    self.host.descriptors_written(DescriptorRange {
                        heap,
                        first: at,
                        count: 1,
                    });
                    let used = &mut self.slots[index].views;
                    if !used.contains(&view) {
                        used.push(view);
                    }
                    drawn.push(*layer);
                }
                Err(err @ GpuError::DeviceLost) => {
                    self.slots[index].views.clear();
                    return Err(err);
                }
                Err(err) => failed.push((number, err)),
            }
        }
        if drawn.is_empty()
            && let Some((_, err)) = failed.pop()
        {
            self.slots[index].views.clear();
            return Err(err);
        }

        let (target_texture, list, fence, value) = {
            let (Some(target), Some(pipeline)) = (&self.target, &self.pipeline) else {
                unreachable!("both were just made");
            };
            let slot = &self.slots[index];
            if let Err(err) = record(&*self.host, slot, target, pipeline.pipeline, &drawn) {
                let list = slot.list;
                if self.host.reset_command_list(list).is_err() {
                    let _ = self.host.end_command_list(list);
                }
                self.slots[index].views.clear();
                return Err(err);
            }
            (target.texture, slot.list, slot.fence, slot.value + 1)
        };
        if let Err(err) = self
            .host
            .submit(&SubmitDesc::new(&[list]).signalling(fence, value))
        {
            self.slots[index].views.clear();
            return Err(err);
        }
        self.slots[index].value = value;
        self.slots[index].in_flight = true;
        self.next = (index + 1) % SLOTS;
        Ok((target_texture, failed))
    }

    /// Wait for the GPU to finish all work and drop in-flight view pins on success.
    fn wait_idle_and_clear_slots(&mut self) {
        if self.host.wait_idle().is_ok() {
            for slot in &mut self.slots {
                slot.in_flight = false;
                slot.views.clear();
            }
        }
    }

    /// The view a plane is sampled through, kept in LRU order (oldest first, newest last).
    ///
    /// A hit moves the entry to the newest end. On a miss once the cache reaches [`VIEWS`],
    /// eviction destroys only the oldest entry not referenced by the current picture or any
    /// in-flight slot, so even a host that destroys views immediately never loses a live view.
    fn source_view(&mut self, layer: &Layer) -> GpuResult<TextureViewId> {
        let key = (layer.texture, layer.sample_format);
        if let Some(pos) = self.views.iter().position(|&(t, f, _)| (t, f) == key) {
            let view = self.views[pos].2;
            self.views[pos..].rotate_left(1);
            return Ok(view);
        }
        let view = self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(key.0, key.1))?;
        while self.views.len() >= VIEWS {
            let Some(evict) = self
                .views
                .iter()
                .position(|&(_, _, id)| !self.slots.iter().any(|slot| slot.views.contains(&id)))
            else {
                break;
            };
            let (_, _, old) = self.views.remove(evict);
            self.host.destroy_texture_view(old);
        }
        self.views.push((key.0, key.1, view));
        Ok(view)
    }

    /// The next slot, once the GPU has finished what it last drew with it.
    fn take_slot(&mut self) -> GpuResult<usize> {
        if self.slots.len() <= self.next {
            let list = self.host.create_command_list(CommandListKind::Graphics)?;
            let fence = match self.host.create_fence(0) {
                Ok(fence) => fence,
                Err(err) => {
                    self.host.destroy_command_list(list);
                    return Err(err);
                }
            };
            let heap = match self.host.create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                MAX_LAYERS as u32,
            )) {
                Ok(heap) => heap,
                Err(err) => {
                    self.host.destroy_fence(fence);
                    self.host.destroy_command_list(list);
                    return Err(err);
                }
            };
            self.slots.push(Slot {
                list,
                fence,
                value: 0,
                in_flight: false,
                heap,
                views: Vec::with_capacity(MAX_LAYERS),
            });
        }
        let index = self.next;
        if self.slots[index].in_flight {
            self.host
                .wait_fence(self.slots[index].fence, self.slots[index].value, None)?;
            self.slots[index].in_flight = false;
            self.slots[index].views.clear();
        }
        Ok(index)
    }

    fn ensure_target(&mut self, width: u32, height: u32, format: Format) -> GpuResult<()> {
        if self.output() == Some((width, height, format)) {
            return Ok(());
        }
        if let Some(old) = self.target.take() {
            // A present or a readback of the old image may still be on the GPU.
            self.wait_idle_and_clear_slots();
            self.host.destroy_texture_view(old.view);
            self.host.destroy_texture(old.texture);
        }
        let usage = TextureUsage {
            sampled: true,
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        };
        let texture = self.host.create_texture(
            &TextureDesc::texture_2d(width, height, format, usage)
                .starting_in(ResourceState::ShaderResource),
        )?;
        let view = match self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))
        {
            Ok(view) => view,
            Err(err) => {
                self.host.destroy_texture(texture);
                return Err(err);
            }
        };
        self.target = Some(Target {
            texture,
            view,
            width,
            height,
            format,
        });
        Ok(())
    }

    fn ensure_pipeline(&mut self, format: Format) -> GpuResult<()> {
        if self.pipeline.as_ref().is_some_and(|p| p.format == format) {
            return Ok(());
        }
        if let Some(old) = self.pipeline.take() {
            self.wait_idle_and_clear_slots();
            self.host.destroy_graphics_pipeline(old.pipeline);
            self.host.destroy_root_signature(old.root_signature);
        }
        let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
        let parameters = [RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        }];
        let samplers = [StaticSampler {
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
                border_color: BorderColor::OpaqueBlack,
            },
        }];
        let root_signature = self.host.create_root_signature(
            &RootSignatureDesc::new(&parameters).with_static_samplers(&samplers),
        )?;
        let premultiplied_over = BlendState::separate(
            BlendFactor::One,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::One,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
        );
        let mut color_target = RenderTargetState::new(format).with_blend(premultiplied_over);
        color_target.write_mask =
            ColorWriteMask::RED | ColorWriteMask::GREEN | ColorWriteMask::BLUE;
        let vertex = blit_vertex_spirv();
        let fragment = blit_fragment_spirv();
        let pipeline = self.host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc {
                stage: ShaderStage::Vertex,
                code: ShaderCode::Spirv(&vertex),
                entry_point: "main",
            },
            fragment: ShaderDesc {
                stage: ShaderStage::Fragment,
                code: ShaderCode::Spirv(&fragment),
                entry_point: "main",
            },
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[color_target],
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
        });
        match pipeline {
            Ok(pipeline) => {
                // Its own name in the GPU time of a frame.
                crate::frame_cost::gpu::label_graphics_pipeline(pipeline, || {
                    "present_compose".to_string()
                });
                self.pipeline = Some(Pipeline {
                    root_signature,
                    pipeline,
                    format,
                });
                Ok(())
            }
            Err(err) => {
                self.host.destroy_root_signature(root_signature);
                Err(err)
            }
        }
    }
}

fn record(
    host: &dyn HostGpu,
    slot: &Slot,
    target: &Target,
    pipeline: GraphicsPipelineId,
    layers: &[Layer],
) -> GpuResult<()> {
    let list = slot.list;
    let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
    let mut before = vec![Barrier::texture(
        target.texture,
        whole,
        ResourceState::ShaderResource,
        ResourceState::RenderTarget,
    )];
    let mut after = vec![Barrier::texture(
        target.texture,
        whole,
        ResourceState::RenderTarget,
        ResourceState::ShaderResource,
    )];
    for (at, layer) in layers.iter().enumerate() {
        // Two planes may name one texture: one transition.
        if layer.state == ResourceState::ShaderResource
            || layers[..at].iter().any(|l| l.texture == layer.texture)
        {
            continue;
        }
        before.push(Barrier::texture(
            layer.texture,
            whole,
            layer.state,
            ResourceState::ShaderResource,
        ));
        after.push(Barrier::texture(
            layer.texture,
            whole,
            ResourceState::ShaderResource,
            layer.state,
        ));
    }

    host.begin_command_list(list)?;
    host.barriers(list, &before)?;
    host.begin_render_pass(
        list,
        &RenderPassDesc {
            colors: &[ColorAttachment {
                view: target.view,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear: [0.0, 0.0, 0.0, 1.0],
            }],
            depth: None,
            area: None,
        },
    )?;
    host.bind_graphics_pipeline(list, pipeline)?;
    for (at, layer) in (0u32..).zip(layers) {
        let ranges = [DescriptorRange {
            heap: slot.heap,
            first: at,
            count: 1,
        }];
        host.set_descriptor_table(list, DescriptorTable::new(0, &ranges))?;
        host.set_viewports(list, &[layer.viewport])?;
        host.set_scissors(list, &[layer.scissor])?;
        host.draw(list, DrawArgs::new(3))?;
    }
    host.end_render_pass(list)?;
    host.barriers(list, &after)?;
    host.end_command_list(list)
}

impl Drop for PlaneComposer {
    fn drop(&mut self) {
        let _ = self.host.wait_idle();
        for (_, _, view) in self.views.drain(..) {
            self.host.destroy_texture_view(view);
        }
        for slot in self.slots.drain(..) {
            self.host.destroy_descriptor_heap(slot.heap);
            self.host.destroy_command_list(slot.list);
            self.host.destroy_fence(slot.fence);
        }
        if let Some(target) = self.target.take() {
            self.host.destroy_texture_view(target.view);
            self.host.destroy_texture(target.texture);
        }
        if let Some(pipeline) = self.pipeline.take() {
            self.host.destroy_graphics_pipeline(pipeline.pipeline);
            self.host.destroy_root_signature(pipeline.root_signature);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::Ordering;

    use gantry_host_api::resource::MemoryClass;

    use super::*;
    use crate::native_present::tests::harness::{RecordedViewEvent, StubSwapchainHost};

    fn make_layer(host: &dyn HostGpu) -> Layer {
        let texture = host
            .create_texture(
                &TextureDesc::texture_2d(
                    16,
                    16,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        sampled: true,
                        render_target: true,
                        copy_source: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Common),
            )
            .expect("layer texture");
        Layer {
            texture,
            sample_format: Format::R8G8B8A8Unorm,
            state: ResourceState::Common,
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: 16.0,
                height: 16.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: ScissorRect {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            },
        }
    }

    /// Model a host that destroys `TextureViewId` immediately inside `destroy_texture_view`
    /// without deferring destruction on its own timeline: every view bound by a submission must
    /// still be alive at submit time and must stay alive until that submission's fence is waited
    /// or the host goes idle.
    fn assert_strict_view_lifetimes(events: &[RecordedViewEvent]) {
        let mut heap_slots: HashMap<(DescriptorHeapId, u32), TextureViewId> = HashMap::new();
        let mut list_bindings: HashMap<CommandListId, Vec<(DescriptorHeapId, u32)>> =
            HashMap::new();
        let mut destroyed: HashSet<TextureViewId> = HashSet::new();
        let mut in_flight: Vec<(Option<(FenceId, u64)>, Vec<TextureViewId>)> = Vec::new();

        for (step, &event) in events.iter().enumerate() {
            match event {
                RecordedViewEvent::BeginList(list) => {
                    list_bindings.insert(list, Vec::new());
                }
                RecordedViewEvent::Write { heap, slot, view } => {
                    assert!(
                        !destroyed.contains(&view),
                        "step {step}: wrote already-destroyed view {view:?}"
                    );
                    heap_slots.insert((heap, slot), view);
                }
                RecordedViewEvent::Bind {
                    list,
                    heap,
                    first,
                    count,
                } => {
                    let entry = list_bindings.entry(list).or_default();
                    for offset in 0..count {
                        entry.push((heap, first + offset));
                    }
                }
                RecordedViewEvent::Submit { list, fence } => {
                    let mut used = Vec::new();
                    if let Some(bindings) = list_bindings.get(&list) {
                        for key in bindings {
                            let view = *heap_slots
                                .get(key)
                                .expect("bound descriptor slot was written");
                            assert!(
                                !destroyed.contains(&view),
                                "step {step}: submitted list {list:?} referencing destroyed view {view:?}"
                            );
                            used.push(view);
                        }
                    }
                    in_flight.push((fence, used));
                }
                RecordedViewEvent::Destroy(view) => {
                    for (fence, views) in &in_flight {
                        assert!(
                            !views.contains(&view),
                            "step {step}: destroyed view {view:?} while still in flight ({fence:?})"
                        );
                    }
                    destroyed.insert(view);
                }
                RecordedViewEvent::WaitFence { fence, value } => {
                    in_flight.retain(
                        |(sig, _)| !matches!(*sig, Some((f, v)) if f == fence && v <= value),
                    );
                }
                RecordedViewEvent::WaitIdle => {
                    in_flight.clear();
                }
            }
        }
    }

    #[test]
    fn hit_on_oldest_entry_followed_by_miss_in_same_picture_keeps_view_alive() {
        let stub = StubSwapchainHost::new(true);
        stub.record_view_events.store(true, Ordering::Release);
        let host: Arc<dyn HostGpu> = stub.clone();
        let mut composer = PlaneComposer::new(Arc::clone(&host));

        // Fill the view cache to capacity (`VIEWS = SLOTS * MAX_LAYERS`).
        let initial: Vec<Layer> = (0..VIEWS).map(|_| make_layer(&*host)).collect();
        for chunk in initial.chunks(MAX_LAYERS) {
            let (_, failed) = composer
                .compose(chunk, 16, 16, Format::R8G8B8A8Unorm)
                .expect("fill compose");
            assert!(failed.is_empty());
        }
        assert_eq!(composer.views.len(), VIEWS);
        let oldest_tex = initial[0].texture;
        let oldest_view = composer.views[0].2;

        // Next picture: layer 0 hits the oldest entry, layer 1 misses with a brand-new texture.
        let fresh = make_layer(&*host);
        let (_, failed) = composer
            .compose(&[initial[0], fresh], 16, 16, Format::R8G8B8A8Unorm)
            .expect("hit-then-miss compose");
        assert!(failed.is_empty());

        // The hit entry was promoted to newest before eviction, so it survived and is still cached.
        assert!(
            composer
                .views
                .iter()
                .any(|&(tex, _, view)| tex == oldest_tex && view == oldest_view),
            "hit on oldest entry must stay alive and cached"
        );
        assert_eq!(composer.views[composer.views.len() - 2].2, oldest_view);
        assert_eq!(composer.views[composer.views.len() - 1].0, fresh.texture);

        drop(composer);
        let events = stub.recorded_view_events.lock().unwrap();
        assert_strict_view_lifetimes(&events);
    }

    #[test]
    fn views_used_by_in_flight_slots_survive_until_their_fence_completes() {
        let stub = StubSwapchainHost::new(true);
        stub.record_view_events.store(true, Ordering::Release);
        let host: Arc<dyn HostGpu> = stub.clone();
        let mut composer = PlaneComposer::new(Arc::clone(&host));

        // Submit `SLOTS` full `MAX_LAYERS` pictures with distinct textures: zero views may be
        // destroyed while all `SLOTS` pictures are still in flight.
        let all: Vec<Layer> = (0..VIEWS + MAX_LAYERS)
            .map(|_| make_layer(&*host))
            .collect();
        for slot in 0..SLOTS {
            let slice = &all[slot * MAX_LAYERS..(slot + 1) * MAX_LAYERS];
            let (_, failed) = composer
                .compose(slice, 16, 16, Format::R8G8B8A8Unorm)
                .expect("in-flight compose");
            assert!(failed.is_empty());
        }
        assert_eq!(VIEWS, SLOTS * MAX_LAYERS);
        assert_eq!(composer.views.len(), VIEWS);
        {
            let events = stub.recorded_view_events.lock().unwrap();
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, RecordedViewEvent::Destroy(_))),
                "no view may be destroyed while all {SLOTS} slots of {MAX_LAYERS} layers are in flight"
            );
        }

        // One more full picture waits on slot 0 first and may only evict slot 0's views; slots 1
        // and 2 remain in flight and their views must stay intact.
        let (_, failed) = composer
            .compose(
                &all[VIEWS..VIEWS + MAX_LAYERS],
                16,
                16,
                Format::R8G8B8A8Unorm,
            )
            .expect("rollover compose");
        assert!(failed.is_empty());
        assert_eq!(composer.views.len(), VIEWS);

        // Reuse the oldest view from slot 1 in a later picture while still keeping slot 2 in
        // flight, then roll over slot 1: the reused view must stay alive.
        let reused_from_slot1 = all[MAX_LAYERS];
        let reused_view = composer
            .views
            .iter()
            .find(|&&(tex, _, _)| tex == reused_from_slot1.texture)
            .expect("slot 1 view still cached")
            .2;
        let fresh_batch: Vec<Layer> = (0..MAX_LAYERS).map(|_| make_layer(&*host)).collect();
        composer
            .compose(
                &[
                    reused_from_slot1,
                    fresh_batch[0],
                    fresh_batch[1],
                    fresh_batch[2],
                ],
                16,
                16,
                Format::R8G8B8A8Unorm,
            )
            .expect("reuse compose");
        composer
            .compose(&fresh_batch, 16, 16, Format::R8G8B8A8Unorm)
            .expect("post-reuse compose");
        assert!(
            composer.views.iter().any(|&(_, _, v)| v == reused_view),
            "reused view still pinned by an in-flight slot must not be evicted"
        );

        drop(composer);
        let events = stub.recorded_view_events.lock().unwrap();
        assert_strict_view_lifetimes(&events);
    }
}
