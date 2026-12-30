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
/// Source views kept from one frame to the next: a title's planes take turns among a few
/// textures. Destroying a view makes the host check every later submission again, so none is
/// destroyed per frame.
const VIEWS: usize = 8;
/// The most planes one call can name.
pub(crate) const MAX_LAYERS: usize = 4;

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
    heap: DescriptorHeapId,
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
    /// Views of the planes' textures, oldest first. A texture that has been destroyed took its
    /// view with it, and its id is not used again.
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
        let host = Arc::clone(&self.host);
        let (Some(target), Some(pipeline)) = (&self.target, &self.pipeline) else {
            unreachable!("both were just made");
        };
        let slot = &self.slots[index];
        let mut drawn = Vec::with_capacity(layers.len());
        let mut failed = Vec::new();
        for (number, layer) in layers.iter().enumerate() {
            let at = drawn.len() as u32;
            let described = source_view(&*host, &mut self.views, layer).and_then(|view| {
                host.write_descriptors(slot.heap, at, &[Descriptor::Texture(view)])
            });
            match described {
                Ok(()) => {
                    host.descriptors_written(DescriptorRange {
                        heap: slot.heap,
                        first: at,
                        count: 1,
                    });
                    drawn.push(*layer);
                }
                Err(err @ GpuError::DeviceLost) => return Err(err),
                Err(err) => failed.push((number, err)),
            }
        }
        if drawn.is_empty()
            && let Some((_, err)) = failed.pop()
        {
            return Err(err);
        }

        if let Err(err) = record(&*host, slot, target, pipeline.pipeline, &drawn) {
            if host.reset_command_list(slot.list).is_err() {
                let _ = host.end_command_list(slot.list);
            }
            return Err(err);
        }
        let value = slot.value + 1;
        host.submit(&SubmitDesc::new(&[slot.list]).signalling(slot.fence, value))?;
        self.slots[index].value = value;
        Ok((target.texture, failed))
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
                heap,
            });
        }
        let index = self.next;
        let slot = &self.slots[index];
        if slot.value != 0 {
            self.host.wait_fence(slot.fence, slot.value, None)?;
        }
        self.next = (index + 1) % SLOTS;
        Ok(index)
    }

    fn ensure_target(&mut self, width: u32, height: u32, format: Format) -> GpuResult<()> {
        if self.output() == Some((width, height, format)) {
            return Ok(());
        }
        if let Some(old) = self.target.take() {
            // A present or a readback of the old image may still be on the GPU.
            let _ = self.host.wait_idle();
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
            let _ = self.host.wait_idle();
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

/// The view a plane is sampled through, kept for the next frames.
fn source_view(
    host: &dyn HostGpu,
    views: &mut Vec<(TextureId, Format, TextureViewId)>,
    layer: &Layer,
) -> GpuResult<TextureViewId> {
    let key = (layer.texture, layer.sample_format);
    if let Some(&(_, _, view)) = views.iter().find(|v| (v.0, v.1) == key) {
        return Ok(view);
    }
    let view = host.create_texture_view(&TextureViewDesc::level_zero(key.0, key.1))?;
    if views.len() == VIEWS {
        // The host keeps it until the work already submitted has run.
        host.destroy_texture_view(views.remove(0).2);
    }
    views.push((key.0, key.1, view));
    Ok(view)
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
