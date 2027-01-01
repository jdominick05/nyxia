//! Flat per-command-list replay operation log and payload arena.
//!
//! Each `ID3D12GraphicsCommandList` keeps recorded operations in one flat [`ReplayLog`]:
//! - `ops: Vec<StoredReplayOp>` holds compact fixed-size operation records (`!needs_drop`).
//! - `segments: Vec<SegmentSpan>` partitions `ops` into host command-list segments.
//! - `arena: ReplayArena` holds one flat `Vec` per variable-length payload element type.
//!
//! Every range (`ArenaRange<T>`) and index (`ArenaIndex<T>`) is private to this module. Callers
//! outside `replay_log` only ever observe borrowed [`ReplayOpRef`] values yielded by the owning
//! [`ReplayLog`], [`ReplaySnapshot`], or [`ReplaySlice`], so a range can never be read against a
//! different command list's storage.
//!
//! On `Reset`, [`ReplayLog::reset`] clears lengths while retaining capacities up to bounded
//! per-buffer and per-list byte ceilings so steady-state recording performs zero per-op heap
//! allocations without letting a one-off huge list hold megabytes forever.

use std::fmt;
use std::iter::FusedIterator;
use std::marker::PhantomData;
use std::mem::size_of;

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    IndexBufferView, IndirectArgs, Rect, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::resource::{GpuAddress, SubresourceRange};
use gantry_host_api::{
    CommandListId, ComputePipelineId, DescriptorHeapId, GpuError, GpuResult, GraphicsPipelineId,
    HostGpu, TextureId, TextureViewId,
};

use crate::rt_control::RtTimestampDispatchTag;

/// Maximum byte capacity retained on `Reset` for the flat operation stream (`Vec<StoredReplayOp>`).
pub(crate) const REPLAY_OPS_MAX_RETAINED_BYTES: usize = 128 * 1024;

/// Maximum byte capacity retained on `Reset` for each per-element-type payload buffer.
pub(crate) const REPLAY_PAYLOAD_MAX_RETAINED_BYTES: usize = 16 * 1024;

/// Maximum byte capacity retained on `Reset` for the segment-span table.
pub(crate) const REPLAY_SEGMENTS_MAX_RETAINED_BYTES: usize = 4 * 1024;

/// Hard upper bound on total byte capacity retained by one [`ReplayLog`] across `Reset`
/// (sum of `ops`, `segments`, and every payload buffer).
pub(crate) const REPLAY_LOG_MAX_RETAINED_BYTES: usize = 192 * 1024;

/// Compact typed range `(start, len)` into one flat `Vec<T>` owned by a [`ReplayArena`].
///
/// Private to this module so no external code can construct a range or pair it with the wrong
/// storage. `PhantomData<fn() -> T>` enforces element-type safety internally while staying
/// unconditionally `Send + Sync + Copy`.
struct ArenaRange<T> {
    start: u32,
    len: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> ArenaRange<T> {
    const EMPTY: Self = Self {
        start: 0,
        len: 0,
        _marker: PhantomData,
    };
}

impl<T> Clone for ArenaRange<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ArenaRange<T> {}

impl<T> fmt::Debug for ArenaRange<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.start.saturating_add(self.len))
    }
}

/// Compact typed index into one flat `Vec<T>` owned by a [`ReplayArena`].
struct ArenaIndex<T> {
    index: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for ArenaIndex<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ArenaIndex<T> {}

impl<T> fmt::Debug for ArenaIndex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.index)
    }
}

/// Zero-sized in non-test builds; counts `Vec` capacity growths in `#[cfg(test)]` builds.
#[derive(Clone, Copy, Debug, Default)]
struct AllocTracker {
    #[cfg(test)]
    growth_allocs: usize,
}

impl AllocTracker {
    #[inline]
    fn record_growth(&mut self, cap_before: usize, cap_after: usize) {
        #[cfg(test)]
        if cap_after != cap_before {
            self.growth_allocs = self.growth_allocs.saturating_add(1);
        }
        #[cfg(not(test))]
        let _ = (cap_before, cap_after);
    }

    #[cfg(test)]
    #[inline]
    fn count(self) -> usize {
        self.growth_allocs
    }

    #[cfg(test)]
    #[inline]
    fn reset(&mut self) {
        self.growth_allocs = 0;
    }
}

#[inline]
fn vec_cap_bytes<T>(vec: &Vec<T>) -> usize {
    vec.capacity().saturating_mul(size_of::<T>())
}

#[inline]
fn clear_vec_with_cap<T>(vec: &mut Vec<T>, max_bytes: usize) {
    vec.clear();
    if vec_cap_bytes(vec) > max_bytes {
        *vec = Vec::new();
    }
}

#[inline]
fn push_slice<T: Clone>(vec: &mut Vec<T>, src: &[T], tracker: &mut AllocTracker) -> ArenaRange<T> {
    if src.is_empty() {
        return ArenaRange::EMPTY;
    }
    let start = vec.len();
    let end = start
        .checked_add(src.len())
        .expect("replay arena length overflow");
    let start_u32 = u32::try_from(start).expect("replay arena exceeded u32::MAX elements");
    let len_u32 = u32::try_from(src.len()).expect("replay arena slice exceeded u32::MAX elements");
    let _ = u32::try_from(end).expect("replay arena exceeded u32::MAX elements");
    let cap_before = vec.capacity();
    vec.extend_from_slice(src);
    tracker.record_growth(cap_before, vec.capacity());
    ArenaRange {
        start: start_u32,
        len: len_u32,
        _marker: PhantomData,
    }
}

#[inline]
fn get_slice<T>(vec: &[T], range: ArenaRange<T>) -> &[T] {
    let start = range.start as usize;
    let end = start + range.len as usize;
    &vec[start..end]
}

#[inline]
fn push_item<T>(vec: &mut Vec<T>, item: T, tracker: &mut AllocTracker) -> ArenaIndex<T> {
    let idx = vec.len();
    let next_len = idx.checked_add(1).expect("replay arena length overflow");
    let index = u32::try_from(idx).expect("replay arena exceeded u32::MAX elements");
    let _ = u32::try_from(next_len).expect("replay arena exceeded u32::MAX elements");
    let cap_before = vec.capacity();
    vec.push(item);
    tracker.record_growth(cap_before, vec.capacity());
    ArenaIndex {
        index,
        _marker: PhantomData,
    }
}

/// Flat per-element-type payload buffers owned by a [`ReplayLog`] or [`ReplaySnapshot`].
#[derive(Clone, Debug, Default)]
struct ReplayArena {
    barriers: Vec<Barrier>,
    global_barriers: Vec<GlobalBarrier>,
    color_attachments: Vec<ColorAttachment>,
    descriptor_heaps: Vec<DescriptorHeapId>,
    root_constants: Vec<u32>,
    descriptor_ranges: Vec<DescriptorRange>,
    viewports: Vec<Viewport>,
    scissors: Vec<ScissorRect>,
    vertex_buffers: Vec<VertexBufferView>,
    rt_timestamps: Vec<RtTimestampDispatchTag>,
}

impl ReplayArena {
    fn clear_with_cap(&mut self, max_bytes: usize) {
        clear_vec_with_cap(&mut self.barriers, max_bytes);
        clear_vec_with_cap(&mut self.global_barriers, max_bytes);
        clear_vec_with_cap(&mut self.color_attachments, max_bytes);
        clear_vec_with_cap(&mut self.descriptor_heaps, max_bytes);
        clear_vec_with_cap(&mut self.root_constants, max_bytes);
        clear_vec_with_cap(&mut self.descriptor_ranges, max_bytes);
        clear_vec_with_cap(&mut self.viewports, max_bytes);
        clear_vec_with_cap(&mut self.scissors, max_bytes);
        clear_vec_with_cap(&mut self.vertex_buffers, max_bytes);
        clear_vec_with_cap(&mut self.rt_timestamps, max_bytes);
    }

    fn retained_capacity_bytes(&self) -> usize {
        vec_cap_bytes(&self.barriers)
            .saturating_add(vec_cap_bytes(&self.global_barriers))
            .saturating_add(vec_cap_bytes(&self.color_attachments))
            .saturating_add(vec_cap_bytes(&self.descriptor_heaps))
            .saturating_add(vec_cap_bytes(&self.root_constants))
            .saturating_add(vec_cap_bytes(&self.descriptor_ranges))
            .saturating_add(vec_cap_bytes(&self.viewports))
            .saturating_add(vec_cap_bytes(&self.scissors))
            .saturating_add(vec_cap_bytes(&self.vertex_buffers))
            .saturating_add(vec_cap_bytes(&self.rt_timestamps))
    }

    #[inline]
    fn resolve<'a>(&'a self, op: &'a StoredReplayOp) -> ReplayOpRef<'a> {
        match op {
            StoredReplayOp::RtTimestamp(idx) => {
                ReplayOpRef::RtTimestamp(&self.rt_timestamps[idx.index as usize])
            }
            StoredReplayOp::Barriers(range) => {
                ReplayOpRef::Barriers(get_slice(&self.barriers, *range))
            }
            StoredReplayOp::GlobalBarriers(range) => {
                ReplayOpRef::GlobalBarriers(get_slice(&self.global_barriers, *range))
            }
            StoredReplayOp::CopyBuffer(copy) => ReplayOpRef::CopyBuffer(copy),
            StoredReplayOp::CopyTexture(copy) => ReplayOpRef::CopyTexture(copy),
            StoredReplayOp::CopyBufferToTexture(copy) => ReplayOpRef::CopyBufferToTexture(copy),
            StoredReplayOp::CopyTextureToBuffer(copy) => ReplayOpRef::CopyTextureToBuffer(copy),
            StoredReplayOp::FillBuffer(fill) => ReplayOpRef::FillBuffer(fill),
            StoredReplayOp::ClearColorTexture {
                texture,
                subresource,
                color,
            } => ReplayOpRef::ClearColorTexture {
                texture: *texture,
                subresource: *subresource,
                color: *color,
            },
            StoredReplayOp::ClearRenderTarget { view, color } => ReplayOpRef::ClearRenderTarget {
                view: *view,
                color: *color,
            },
            StoredReplayOp::ClearDepthStencil {
                view,
                depth,
                stencil,
            } => ReplayOpRef::ClearDepthStencil {
                view: *view,
                depth: *depth,
                stencil: *stencil,
            },
            StoredReplayOp::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            } => ReplayOpRef::ClearDepthStencilPlanes {
                view: *view,
                depth: *depth,
                stencil: *stencil,
            },
            StoredReplayOp::ResolveTexture(resolve) => ReplayOpRef::ResolveTexture(resolve),
            StoredReplayOp::BeginRenderPass {
                colors,
                depth,
                area,
            } => ReplayOpRef::BeginRenderPass {
                colors: get_slice(&self.color_attachments, *colors),
                depth: *depth,
                area: *area,
            },
            StoredReplayOp::EndRenderPass => ReplayOpRef::EndRenderPass,
            StoredReplayOp::SetDescriptorHeaps(range) => {
                ReplayOpRef::SetDescriptorHeaps(get_slice(&self.descriptor_heaps, *range))
            }
            StoredReplayOp::BindGraphicsPipeline(pipe) => ReplayOpRef::BindGraphicsPipeline(*pipe),
            StoredReplayOp::BindComputePipeline(pipe) => ReplayOpRef::BindComputePipeline(*pipe),
            StoredReplayOp::SetRootConstants { parameter, data } => ReplayOpRef::SetRootConstants {
                parameter: *parameter,
                data: get_slice(&self.root_constants, *data),
            },
            StoredReplayOp::SetVaTableRootConstants {
                parameter,
                shadow_safe,
            } => ReplayOpRef::SetVaTableRootConstants {
                parameter: *parameter,
                shadow_safe: *shadow_safe,
            },
            StoredReplayOp::SetRootDescriptor { desc, guest_va } => {
                ReplayOpRef::SetRootDescriptor {
                    desc: *desc,
                    guest_va: *guest_va,
                }
            }
            StoredReplayOp::SetMutatingRootDescriptor { desc, guest_va } => {
                ReplayOpRef::SetMutatingRootDescriptor {
                    desc: *desc,
                    guest_va: *guest_va,
                }
            }
            StoredReplayOp::SetDescriptorTable { parameter, ranges } => {
                ReplayOpRef::SetDescriptorTable {
                    parameter: *parameter,
                    ranges: get_slice(&self.descriptor_ranges, *ranges),
                }
            }
            StoredReplayOp::SetViewports(range) => {
                ReplayOpRef::SetViewports(get_slice(&self.viewports, *range))
            }
            StoredReplayOp::SetScissors(range) => {
                ReplayOpRef::SetScissors(get_slice(&self.scissors, *range))
            }
            StoredReplayOp::SetBlendFactor(factor) => ReplayOpRef::SetBlendFactor(*factor),
            StoredReplayOp::SetStencilReference(reference) => {
                ReplayOpRef::SetStencilReference(*reference)
            }
            StoredReplayOp::SetDepthBounds(min_depth, max_depth) => {
                ReplayOpRef::SetDepthBounds(*min_depth, *max_depth)
            }
            StoredReplayOp::SetVertexBuffers { first_slot, views } => {
                ReplayOpRef::SetVertexBuffers {
                    first_slot: *first_slot,
                    views: get_slice(&self.vertex_buffers, *views),
                }
            }
            StoredReplayOp::SetIndexBuffer(view) => ReplayOpRef::SetIndexBuffer(*view),
            StoredReplayOp::Draw(args) => ReplayOpRef::Draw(*args),
            StoredReplayOp::DrawIndexed(args) => ReplayOpRef::DrawIndexed(*args),
            StoredReplayOp::Dispatch(args) => ReplayOpRef::Dispatch(*args),
            StoredReplayOp::DrawIndirect(args) => ReplayOpRef::DrawIndirect(*args),
            StoredReplayOp::DrawIndexedIndirect(args) => ReplayOpRef::DrawIndexedIndirect(*args),
            StoredReplayOp::DispatchIndirect(address) => ReplayOpRef::DispatchIndirect(*address),
            StoredReplayOp::DispatchIndirectEx(args) => ReplayOpRef::DispatchIndirectEx(*args),
            StoredReplayOp::DrawMeshTasks(args) => ReplayOpRef::DrawMeshTasks(*args),
            StoredReplayOp::DrawMeshTasksIndirect(args) => {
                ReplayOpRef::DrawMeshTasksIndirect(*args)
            }
        }
    }
}

/// Compact stored operation record inside [`ReplayLog`] / [`ReplaySnapshot`].
///
/// Holds no heap allocations of its own (`!std::mem::needs_drop::<StoredReplayOp>()`).
#[derive(Clone, Debug)]
enum StoredReplayOp {
    RtTimestamp(ArenaIndex<RtTimestampDispatchTag>),
    Barriers(ArenaRange<Barrier>),
    GlobalBarriers(ArenaRange<GlobalBarrier>),
    CopyBuffer(BufferCopy),
    CopyTexture(TextureCopy),
    CopyBufferToTexture(BufferTextureCopy),
    CopyTextureToBuffer(BufferTextureCopy),
    FillBuffer(BufferFill),
    ClearColorTexture {
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    },
    ClearRenderTarget {
        view: TextureViewId,
        color: [f32; 4],
    },
    ClearDepthStencil {
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    },
    ClearDepthStencilPlanes {
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
    ResolveTexture(TextureResolve),
    BeginRenderPass {
        colors: ArenaRange<ColorAttachment>,
        depth: Option<DepthAttachment>,
        area: Option<Rect>,
    },
    EndRenderPass,
    SetDescriptorHeaps(ArenaRange<DescriptorHeapId>),
    BindGraphicsPipeline(GraphicsPipelineId),
    BindComputePipeline(ComputePipelineId),
    SetRootConstants {
        parameter: u32,
        data: ArenaRange<u32>,
    },
    SetVaTableRootConstants {
        parameter: u32,
        shadow_safe: bool,
    },
    SetRootDescriptor {
        desc: RootDescriptor,
        guest_va: u64,
    },
    SetMutatingRootDescriptor {
        desc: RootDescriptor,
        guest_va: u64,
    },
    SetDescriptorTable {
        parameter: u32,
        ranges: ArenaRange<DescriptorRange>,
    },
    SetViewports(ArenaRange<Viewport>),
    SetScissors(ArenaRange<ScissorRect>),
    SetBlendFactor([f32; 4]),
    SetStencilReference(u32),
    SetDepthBounds(f32, f32),
    SetVertexBuffers {
        first_slot: u32,
        views: ArenaRange<VertexBufferView>,
    },
    SetIndexBuffer(IndexBufferView),
    Draw(DrawArgs),
    DrawIndexed(DrawIndexedArgs),
    Dispatch(DispatchArgs),
    DrawIndirect(IndirectArgs),
    DrawIndexedIndirect(IndirectArgs),
    DispatchIndirect(GpuAddress),
    DispatchIndirectEx(IndirectArgs),
    DrawMeshTasks(DispatchArgs),
    DrawMeshTasksIndirect(IndirectArgs),
}

/// Borrowed view of one recorded `HostGpu` command-list operation.
///
/// Variable-length payloads borrow directly from the owning [`ReplayLog`] / [`ReplaySnapshot`]
/// arena (when reading) or from the caller's stack/state slice (when recording via
/// [`ReplayLog::push`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ReplayOpRef<'a> {
    /// Marks the next dispatch as RT-timed; records nothing itself.
    RtTimestamp(&'a RtTimestampDispatchTag),
    Barriers(&'a [Barrier]),
    GlobalBarriers(&'a [GlobalBarrier]),
    CopyBuffer(&'a BufferCopy),
    CopyTexture(&'a TextureCopy),
    CopyBufferToTexture(&'a BufferTextureCopy),
    CopyTextureToBuffer(&'a BufferTextureCopy),
    FillBuffer(&'a BufferFill),
    ClearColorTexture {
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    },
    ClearRenderTarget {
        view: TextureViewId,
        color: [f32; 4],
    },
    ClearDepthStencil {
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    },
    ClearDepthStencilPlanes {
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
    ResolveTexture(&'a TextureResolve),
    BeginRenderPass {
        colors: &'a [ColorAttachment],
        depth: Option<DepthAttachment>,
        area: Option<Rect>,
    },
    EndRenderPass,
    SetDescriptorHeaps(&'a [DescriptorHeapId]),
    BindGraphicsPipeline(GraphicsPipelineId),
    BindComputePipeline(ComputePipelineId),
    SetRootConstants {
        parameter: u32,
        data: &'a [u32],
    },
    SetVaTableRootConstants {
        parameter: u32,
        /// When `true` and replaying in `ShadowArena` mode, bind the shadow-safe VA table
        /// snapshot excluding unshadowed host-imported UMA slabs (`#1036`).
        shadow_safe: bool,
    },
    SetRootDescriptor {
        desc: RootDescriptor,
        /// Non-zero when `desc.address` was translated from `BufferAddressRegistry`; re-resolved
        /// live on replay (failing closed with `GpuError::InvalidHandle` on a miss). `0` marks a
        /// passthrough descriptor (null root page or untranslated host address).
        guest_va: u64,
    },
    /// Mutating/UAV root descriptor (always promotes `[slab_off, slab_off + size)` to `S_shadow`
    /// on replay when its slab is shadowed, even after shadow refresh or CPU invalidation, `#1066`).
    SetMutatingRootDescriptor {
        desc: RootDescriptor,
        /// Non-zero when `desc.address` was translated from `BufferAddressRegistry`; re-resolved
        /// live on replay (failing closed with `GpuError::InvalidHandle` on a miss). `0` marks a
        /// passthrough descriptor (null root page or untranslated host address).
        guest_va: u64,
    },
    SetDescriptorTable {
        parameter: u32,
        ranges: &'a [DescriptorRange],
    },
    SetViewports(&'a [Viewport]),
    SetScissors(&'a [ScissorRect]),
    SetBlendFactor([f32; 4]),
    SetStencilReference(u32),
    SetDepthBounds(f32, f32),
    SetVertexBuffers {
        first_slot: u32,
        views: &'a [VertexBufferView],
    },
    SetIndexBuffer(IndexBufferView),
    Draw(DrawArgs),
    DrawIndexed(DrawIndexedArgs),
    Dispatch(DispatchArgs),
    DrawIndirect(IndirectArgs),
    DrawIndexedIndirect(IndirectArgs),
    DispatchIndirect(GpuAddress),
    DispatchIndirectEx(IndirectArgs),
    DrawMeshTasks(DispatchArgs),
    DrawMeshTasksIndirect(IndirectArgs),
}

impl ReplayOpRef<'_> {
    /// Returns `true` when this operation represents actual GPU work or ordering (not pure
    /// pipeline/root/descriptor/IA/RS/OM state setup).
    pub(super) const fn is_gpu_work(self) -> bool {
        !matches!(
            self,
            ReplayOpRef::SetDescriptorHeaps(_)
                | ReplayOpRef::BindGraphicsPipeline(_)
                | ReplayOpRef::BindComputePipeline(_)
                | ReplayOpRef::SetRootConstants { .. }
                | ReplayOpRef::SetVaTableRootConstants { .. }
                | ReplayOpRef::SetRootDescriptor { .. }
                | ReplayOpRef::SetMutatingRootDescriptor { .. }
                | ReplayOpRef::SetDescriptorTable { .. }
                | ReplayOpRef::SetViewports(_)
                | ReplayOpRef::SetScissors(_)
                | ReplayOpRef::SetBlendFactor(_)
                | ReplayOpRef::SetStencilReference(_)
                | ReplayOpRef::SetDepthBounds(_, _)
                | ReplayOpRef::SetVertexBuffers { .. }
                | ReplayOpRef::SetIndexBuffer(_)
        )
    }

    /// Privacy-safe static command-list operation name for first-error attribution.
    pub(super) const fn op_name(self) -> &'static str {
        match self {
            ReplayOpRef::RtTimestamp(_) => "Dispatch",
            ReplayOpRef::Barriers(_) => "ResourceBarrier",
            ReplayOpRef::GlobalBarriers(_) => "GlobalBarrier",
            ReplayOpRef::CopyBuffer(_) => "CopyBuffer",
            ReplayOpRef::CopyTexture(_) => "CopyTexture",
            ReplayOpRef::CopyBufferToTexture(_) => "CopyBufferToTexture",
            ReplayOpRef::CopyTextureToBuffer(_) => "CopyTextureToBuffer",
            ReplayOpRef::FillBuffer(_) => "FillBuffer",
            ReplayOpRef::ClearColorTexture { .. } => "ClearUnorderedAccessView",
            ReplayOpRef::ClearRenderTarget { .. } => "ClearRenderTargetView",
            ReplayOpRef::ClearDepthStencil { .. } | ReplayOpRef::ClearDepthStencilPlanes { .. } => {
                "ClearDepthStencilView"
            }
            ReplayOpRef::ResolveTexture(_) => "ResolveSubresource",
            ReplayOpRef::BeginRenderPass { .. } => "BeginRenderPass",
            ReplayOpRef::EndRenderPass => "EndRenderPass",
            ReplayOpRef::SetDescriptorHeaps(_) => "SetDescriptorHeaps",
            ReplayOpRef::BindGraphicsPipeline(_) | ReplayOpRef::BindComputePipeline(_) => {
                "SetPipelineState"
            }
            ReplayOpRef::SetRootConstants { .. } | ReplayOpRef::SetVaTableRootConstants { .. } => {
                "SetRootConstants"
            }
            ReplayOpRef::SetRootDescriptor { .. } => "SetRootDescriptor",
            ReplayOpRef::SetMutatingRootDescriptor { .. } => "SetMutatingRootDescriptor",
            ReplayOpRef::SetDescriptorTable { .. } => "SetDescriptorTable",
            ReplayOpRef::SetViewports(_) => "RSSetViewports",
            ReplayOpRef::SetScissors(_) => "RSSetScissorRects",
            ReplayOpRef::SetBlendFactor(_) => "OMSetBlendFactor",
            ReplayOpRef::SetStencilReference(_) => "OMSetStencilRef",
            ReplayOpRef::SetDepthBounds(_, _) => "OMSetDepthBounds",
            ReplayOpRef::SetVertexBuffers { .. } => "IASetVertexBuffers",
            ReplayOpRef::SetIndexBuffer(_) => "IASetIndexBuffer",
            ReplayOpRef::Draw(_) => "DrawInstanced",
            ReplayOpRef::DrawIndexed(_) => "DrawIndexedInstanced",
            ReplayOpRef::Dispatch(_) => "Dispatch",
            ReplayOpRef::DrawIndirect(_)
            | ReplayOpRef::DrawIndexedIndirect(_)
            | ReplayOpRef::DispatchIndirect(_)
            | ReplayOpRef::DispatchIndirectEx(_)
            | ReplayOpRef::DrawMeshTasksIndirect(_) => "ExecuteIndirect",
            ReplayOpRef::DrawMeshTasks(_) => "DrawMeshTasks",
        }
    }

    pub(super) fn replay(self, host: &dyn HostGpu, cmd: CommandListId) -> GpuResult<()> {
        match self {
            ReplayOpRef::RtTimestamp(_) => Ok(()),
            ReplayOpRef::Barriers(barriers) => host.barriers(cmd, barriers),
            ReplayOpRef::GlobalBarriers(barriers) => host.global_barriers(cmd, barriers),
            ReplayOpRef::CopyBuffer(copy) => host.copy_buffer(cmd, copy),
            ReplayOpRef::CopyTexture(copy) => host.copy_texture(cmd, copy),
            ReplayOpRef::CopyBufferToTexture(copy) => host.copy_buffer_to_texture(cmd, copy),
            ReplayOpRef::CopyTextureToBuffer(copy) => host.copy_texture_to_buffer(cmd, copy),
            ReplayOpRef::FillBuffer(fill) => host.fill_buffer(cmd, fill),
            ReplayOpRef::ClearColorTexture {
                texture,
                subresource,
                color,
            } => host.clear_color_texture(cmd, texture, subresource, color),
            ReplayOpRef::ClearRenderTarget { view, color } => {
                host.clear_render_target(cmd, view, color)
            }
            ReplayOpRef::ClearDepthStencil {
                view,
                depth,
                stencil,
            } => host.clear_depth_stencil(cmd, view, depth, stencil),
            ReplayOpRef::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            } => host.clear_depth_stencil_planes(cmd, view, depth, stencil),
            ReplayOpRef::ResolveTexture(resolve) => host.resolve_texture(cmd, resolve),
            ReplayOpRef::BeginRenderPass {
                colors,
                depth,
                area,
            } => {
                let mut desc = RenderPassDesc::color(colors);
                if let Some(d) = depth {
                    desc = desc.with_depth(d);
                }
                if let Some(r) = area {
                    desc = desc.in_area(r);
                }
                host.begin_render_pass(cmd, &desc)
            }
            ReplayOpRef::EndRenderPass => host.end_render_pass(cmd),
            ReplayOpRef::SetDescriptorHeaps(heaps) => host.set_descriptor_heaps(cmd, heaps),
            ReplayOpRef::BindGraphicsPipeline(pipe) => host.bind_graphics_pipeline(cmd, pipe),
            ReplayOpRef::BindComputePipeline(pipe) => host.bind_compute_pipeline(cmd, pipe),
            ReplayOpRef::SetRootConstants { parameter, data } => {
                host.set_root_constants(cmd, RootConstants::new(parameter, data))
            }
            ReplayOpRef::SetVaTableRootConstants { .. } => Err(GpuError::InvalidHandle),
            ReplayOpRef::SetRootDescriptor { desc, guest_va }
            | ReplayOpRef::SetMutatingRootDescriptor { desc, guest_va } => {
                if guest_va != 0 {
                    Err(GpuError::InvalidHandle)
                } else {
                    host.set_root_descriptor(cmd, desc)
                }
            }
            ReplayOpRef::SetDescriptorTable { parameter, ranges } => {
                host.set_descriptor_table(cmd, DescriptorTable::new(parameter, ranges))
            }
            ReplayOpRef::SetViewports(viewports) => host.set_viewports(cmd, viewports),
            ReplayOpRef::SetScissors(scissors) => host.set_scissors(cmd, scissors),
            ReplayOpRef::SetBlendFactor(factor) => host.set_blend_factor(cmd, factor),
            ReplayOpRef::SetStencilReference(reference) => {
                host.set_stencil_reference(cmd, reference)
            }
            ReplayOpRef::SetDepthBounds(min_depth, max_depth) => {
                host.set_depth_bounds(cmd, min_depth, max_depth)
            }
            ReplayOpRef::SetVertexBuffers { first_slot, views } => {
                host.set_vertex_buffers(cmd, first_slot, views)
            }
            ReplayOpRef::SetIndexBuffer(view) => host.set_index_buffer(cmd, view),
            ReplayOpRef::Draw(args) => host.draw(cmd, args),
            ReplayOpRef::DrawIndexed(args) => host.draw_indexed(cmd, args),
            ReplayOpRef::Dispatch(args) => host.dispatch(cmd, args),
            ReplayOpRef::DrawIndirect(args) => host.draw_indirect(cmd, args),
            ReplayOpRef::DrawIndexedIndirect(args) => host.draw_indexed_indirect(cmd, args),
            ReplayOpRef::DispatchIndirect(address) => host.dispatch_indirect(cmd, address),
            ReplayOpRef::DispatchIndirectEx(args) => host.dispatch_indirect_ex(cmd, args),
            ReplayOpRef::DrawMeshTasks(args) => host.draw_mesh_tasks(cmd, args),
            ReplayOpRef::DrawMeshTasksIndirect(args) => host.draw_mesh_tasks_indirect(cmd, args),
        }
    }
}

/// Contiguous slice of `ReplayLog::ops` belonging to one host command-list segment.
#[derive(Clone, Copy, Debug)]
struct SegmentSpan {
    kind: CommandListKind,
    start: u32,
    len: u32,
}

/// Borrowed slice of recorded operations paired with the [`ReplayArena`] holding their payloads.
///
/// Constructed only by [`ReplayLog`] or [`ReplaySnapshot`], so every yielded [`ReplayOpRef`] is
/// guaranteed to read from the matching storage.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReplaySlice<'a> {
    ops: &'a [StoredReplayOp],
    arena: &'a ReplayArena,
}

impl<'a> ReplaySlice<'a> {
    #[cfg(test)]
    #[inline]
    pub(crate) const fn len(self) -> usize {
        self.ops.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        self.ops.is_empty()
    }

    #[inline]
    pub(crate) fn last(self) -> Option<ReplayOpRef<'a>> {
        self.ops.last().map(|op| self.arena.resolve(op))
    }

    /// Borrow the suffix starting at `start` (clamped to `self.len()`), tied to the same arena.
    #[inline]
    pub(crate) fn slice_from(self, start: usize) -> Self {
        let clamped = start.min(self.ops.len());
        Self {
            ops: &self.ops[clamped..],
            arena: self.arena,
        }
    }

    /// Borrow the subrange `start..end`, tied to the same arena.
    #[cfg(test)]
    #[inline]
    pub(crate) fn slice_range(self, start: usize, end: usize) -> Self {
        Self {
            ops: &self.ops[start..end],
            arena: self.arena,
        }
    }

    #[inline]
    pub(crate) fn iter(self) -> ReplaySliceIter<'a> {
        ReplaySliceIter {
            ops: self.ops.iter(),
            arena: self.arena,
        }
    }
}

impl<'a> IntoIterator for ReplaySlice<'a> {
    type Item = ReplayOpRef<'a>;
    type IntoIter = ReplaySliceIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Iterator over [`ReplayOpRef`] items from a [`ReplaySlice`].
#[derive(Clone, Debug)]
pub(crate) struct ReplaySliceIter<'a> {
    ops: std::slice::Iter<'a, StoredReplayOp>,
    arena: &'a ReplayArena,
}

impl<'a> Iterator for ReplaySliceIter<'a> {
    type Item = ReplayOpRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.ops.next().map(|op| self.arena.resolve(op))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ops.size_hint()
    }
}

impl DoubleEndedIterator for ReplaySliceIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.ops.next_back().map(|op| self.arena.resolve(op))
    }
}

impl ExactSizeIterator for ReplaySliceIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.ops.len()
    }
}

impl FusedIterator for ReplaySliceIter<'_> {}

/// Self-contained owned snapshot of recorded operations, segment spans, and flat payload storage.
///
/// Created when a command list hands its operations to replay materialization or the frame
/// inspector so the recording lock can be released before host calls run. Moving or cloning a
/// [`ReplaySnapshot`] always keeps every operation paired with its matching arena.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReplaySnapshot {
    ops: Vec<StoredReplayOp>,
    segments: Vec<SegmentSpan>,
    arena: ReplayArena,
}

impl ReplaySnapshot {
    #[inline]
    pub(crate) fn total_ops(&self) -> usize {
        self.ops.len()
    }

    #[inline]
    pub(crate) fn segment_count(&self) -> usize {
        self.segments.len()
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> ReplaySlice<'_> {
        ReplaySlice {
            ops: &self.ops,
            arena: &self.arena,
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> ReplaySliceIter<'_> {
        self.as_slice().iter()
    }

    /// Iterate `(kind, ops)` for every segment in this snapshot.
    pub(crate) fn segments(&self) -> impl Iterator<Item = (CommandListKind, ReplaySlice<'_>)> {
        self.segments.iter().map(|seg| {
            let start = seg.start as usize;
            let end = start + seg.len as usize;
            (
                seg.kind,
                ReplaySlice {
                    ops: &self.ops[start..end],
                    arena: &self.arena,
                },
            )
        })
    }
}

/// Capacity snapshot of one [`ReplayLog`]'s internal buffers, for retention tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReplayCapacityBreakdown {
    pub(crate) ops: usize,
    pub(crate) segments: usize,
    pub(crate) barriers: usize,
    pub(crate) global_barriers: usize,
    pub(crate) color_attachments: usize,
    pub(crate) descriptor_heaps: usize,
    pub(crate) root_constants: usize,
    pub(crate) descriptor_ranges: usize,
    pub(crate) viewports: usize,
    pub(crate) scissors: usize,
    pub(crate) vertex_buffers: usize,
    pub(crate) rt_timestamps: usize,
    pub(crate) total_bytes: usize,
}

/// Per-command-list flat storage for recorded replay operations, segment boundaries, and
/// variable-length payloads.
///
/// Owned exclusively by `Recording` under `CommandListState::recording: Mutex<Recording>`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReplayLog {
    ops: Vec<StoredReplayOp>,
    segments: Vec<SegmentSpan>,
    arena: ReplayArena,
    allocs: AllocTracker,
}

impl ReplayLog {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Start recording into a new host segment of `kind`.
    pub(crate) fn begin_segment(&mut self, kind: CommandListKind) {
        let start = u32::try_from(self.ops.len()).expect("replay op count exceeded u32::MAX");
        let cap_before = self.segments.capacity();
        self.segments.push(SegmentSpan {
            kind,
            start,
            len: 0,
        });
        self.allocs
            .record_growth(cap_before, self.segments.capacity());
    }

    /// Clear all recorded operations and payloads while retaining buffer capacities within the
    /// configured per-buffer and per-list byte ceilings.
    pub(crate) fn reset(&mut self) {
        clear_vec_with_cap(&mut self.ops, REPLAY_OPS_MAX_RETAINED_BYTES);
        clear_vec_with_cap(&mut self.segments, REPLAY_SEGMENTS_MAX_RETAINED_BYTES);
        self.arena.clear_with_cap(REPLAY_PAYLOAD_MAX_RETAINED_BYTES);
        while self.retained_capacity_bytes() > REPLAY_LOG_MAX_RETAINED_BYTES {
            if !self.drop_largest_retained_buffer() {
                break;
            }
        }
    }

    /// Reset for a new command-list recording and open its initial segment of `kind`.
    pub(crate) fn reset_and_begin(&mut self, kind: CommandListKind) {
        self.reset();
        self.begin_segment(kind);
    }

    /// Total heap bytes currently held by this log's internal `Vec` capacities.
    pub(crate) fn retained_capacity_bytes(&self) -> usize {
        vec_cap_bytes(&self.ops)
            .saturating_add(vec_cap_bytes(&self.segments))
            .saturating_add(self.arena.retained_capacity_bytes())
    }

    fn drop_largest_retained_buffer(&mut self) -> bool {
        let sizes = [
            vec_cap_bytes(&self.ops),
            vec_cap_bytes(&self.segments),
            vec_cap_bytes(&self.arena.barriers),
            vec_cap_bytes(&self.arena.global_barriers),
            vec_cap_bytes(&self.arena.color_attachments),
            vec_cap_bytes(&self.arena.descriptor_heaps),
            vec_cap_bytes(&self.arena.root_constants),
            vec_cap_bytes(&self.arena.descriptor_ranges),
            vec_cap_bytes(&self.arena.viewports),
            vec_cap_bytes(&self.arena.scissors),
            vec_cap_bytes(&self.arena.vertex_buffers),
            vec_cap_bytes(&self.arena.rt_timestamps),
        ];
        let mut best_idx = 0usize;
        let mut best_bytes = 0usize;
        for (idx, &bytes) in sizes.iter().enumerate() {
            if bytes > best_bytes {
                best_bytes = bytes;
                best_idx = idx;
            }
        }
        if best_bytes == 0 {
            return false;
        }
        match best_idx {
            0 => self.ops = Vec::new(),
            1 => self.segments = Vec::new(),
            2 => self.arena.barriers = Vec::new(),
            3 => self.arena.global_barriers = Vec::new(),
            4 => self.arena.color_attachments = Vec::new(),
            5 => self.arena.descriptor_heaps = Vec::new(),
            6 => self.arena.root_constants = Vec::new(),
            7 => self.arena.descriptor_ranges = Vec::new(),
            8 => self.arena.viewports = Vec::new(),
            9 => self.arena.scissors = Vec::new(),
            10 => self.arena.vertex_buffers = Vec::new(),
            11 => self.arena.rt_timestamps = Vec::new(),
            _ => unreachable!(),
        }
        true
    }

    #[inline]
    fn push_stored(&mut self, op: StoredReplayOp) {
        let next_len = self
            .ops
            .len()
            .checked_add(1)
            .expect("replay op count overflow");
        let _ = u32::try_from(next_len).expect("replay op count exceeded u32::MAX");
        let cap_before = self.ops.capacity();
        self.ops.push(op);
        self.allocs.record_growth(cap_before, self.ops.capacity());
        if let Some(seg) = self.segments.last_mut() {
            seg.len = seg
                .len
                .checked_add(1)
                .expect("segment replay op count exceeded u32::MAX");
            debug_assert_eq!(seg.start as usize + seg.len as usize, self.ops.len());
        }
    }

    /// Move an RT timestamp marker into the arena without cloning its owned `String`.
    pub(crate) fn push_rt_timestamp(&mut self, tag: RtTimestampDispatchTag) {
        let idx = push_item(&mut self.arena.rt_timestamps, tag, &mut self.allocs);
        self.push_stored(StoredReplayOp::RtTimestamp(idx));
    }

    /// Append one operation into the flat log, copying any variable-length slice into the arena.
    pub(crate) fn push(&mut self, op: ReplayOpRef<'_>) {
        let stored = match op {
            ReplayOpRef::RtTimestamp(tag) => {
                let idx = push_item(&mut self.arena.rt_timestamps, tag.clone(), &mut self.allocs);
                StoredReplayOp::RtTimestamp(idx)
            }
            ReplayOpRef::Barriers(barriers) => {
                let range = push_slice(&mut self.arena.barriers, barriers, &mut self.allocs);
                StoredReplayOp::Barriers(range)
            }
            ReplayOpRef::GlobalBarriers(barriers) => {
                let range = push_slice(&mut self.arena.global_barriers, barriers, &mut self.allocs);
                StoredReplayOp::GlobalBarriers(range)
            }
            ReplayOpRef::CopyBuffer(copy) => StoredReplayOp::CopyBuffer(*copy),
            ReplayOpRef::CopyTexture(copy) => StoredReplayOp::CopyTexture(*copy),
            ReplayOpRef::CopyBufferToTexture(copy) => StoredReplayOp::CopyBufferToTexture(*copy),
            ReplayOpRef::CopyTextureToBuffer(copy) => StoredReplayOp::CopyTextureToBuffer(*copy),
            ReplayOpRef::FillBuffer(fill) => StoredReplayOp::FillBuffer(*fill),
            ReplayOpRef::ClearColorTexture {
                texture,
                subresource,
                color,
            } => StoredReplayOp::ClearColorTexture {
                texture,
                subresource,
                color,
            },
            ReplayOpRef::ClearRenderTarget { view, color } => {
                StoredReplayOp::ClearRenderTarget { view, color }
            }
            ReplayOpRef::ClearDepthStencil {
                view,
                depth,
                stencil,
            } => StoredReplayOp::ClearDepthStencil {
                view,
                depth,
                stencil,
            },
            ReplayOpRef::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            } => StoredReplayOp::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            },
            ReplayOpRef::ResolveTexture(resolve) => StoredReplayOp::ResolveTexture(*resolve),
            ReplayOpRef::BeginRenderPass {
                colors,
                depth,
                area,
            } => {
                let range = push_slice(&mut self.arena.color_attachments, colors, &mut self.allocs);
                StoredReplayOp::BeginRenderPass {
                    colors: range,
                    depth,
                    area,
                }
            }
            ReplayOpRef::EndRenderPass => StoredReplayOp::EndRenderPass,
            ReplayOpRef::SetDescriptorHeaps(heaps) => {
                let range = push_slice(&mut self.arena.descriptor_heaps, heaps, &mut self.allocs);
                StoredReplayOp::SetDescriptorHeaps(range)
            }
            ReplayOpRef::BindGraphicsPipeline(pipe) => StoredReplayOp::BindGraphicsPipeline(pipe),
            ReplayOpRef::BindComputePipeline(pipe) => StoredReplayOp::BindComputePipeline(pipe),
            ReplayOpRef::SetRootConstants { parameter, data } => {
                let range = push_slice(&mut self.arena.root_constants, data, &mut self.allocs);
                StoredReplayOp::SetRootConstants {
                    parameter,
                    data: range,
                }
            }
            ReplayOpRef::SetVaTableRootConstants {
                parameter,
                shadow_safe,
            } => StoredReplayOp::SetVaTableRootConstants {
                parameter,
                shadow_safe,
            },
            ReplayOpRef::SetRootDescriptor { desc, guest_va } => {
                StoredReplayOp::SetRootDescriptor { desc, guest_va }
            }
            ReplayOpRef::SetMutatingRootDescriptor { desc, guest_va } => {
                StoredReplayOp::SetMutatingRootDescriptor { desc, guest_va }
            }
            ReplayOpRef::SetDescriptorTable { parameter, ranges } => {
                let range = push_slice(&mut self.arena.descriptor_ranges, ranges, &mut self.allocs);
                StoredReplayOp::SetDescriptorTable {
                    parameter,
                    ranges: range,
                }
            }
            ReplayOpRef::SetViewports(viewports) => {
                let range = push_slice(&mut self.arena.viewports, viewports, &mut self.allocs);
                StoredReplayOp::SetViewports(range)
            }
            ReplayOpRef::SetScissors(scissors) => {
                let range = push_slice(&mut self.arena.scissors, scissors, &mut self.allocs);
                StoredReplayOp::SetScissors(range)
            }
            ReplayOpRef::SetBlendFactor(factor) => StoredReplayOp::SetBlendFactor(factor),
            ReplayOpRef::SetStencilReference(reference) => {
                StoredReplayOp::SetStencilReference(reference)
            }
            ReplayOpRef::SetDepthBounds(min_depth, max_depth) => {
                StoredReplayOp::SetDepthBounds(min_depth, max_depth)
            }
            ReplayOpRef::SetVertexBuffers { first_slot, views } => {
                let range = push_slice(&mut self.arena.vertex_buffers, views, &mut self.allocs);
                StoredReplayOp::SetVertexBuffers {
                    first_slot,
                    views: range,
                }
            }
            ReplayOpRef::SetIndexBuffer(view) => StoredReplayOp::SetIndexBuffer(view),
            ReplayOpRef::Draw(args) => StoredReplayOp::Draw(args),
            ReplayOpRef::DrawIndexed(args) => StoredReplayOp::DrawIndexed(args),
            ReplayOpRef::Dispatch(args) => StoredReplayOp::Dispatch(args),
            ReplayOpRef::DrawIndirect(args) => StoredReplayOp::DrawIndirect(args),
            ReplayOpRef::DrawIndexedIndirect(args) => StoredReplayOp::DrawIndexedIndirect(args),
            ReplayOpRef::DispatchIndirect(address) => StoredReplayOp::DispatchIndirect(address),
            ReplayOpRef::DispatchIndirectEx(args) => StoredReplayOp::DispatchIndirectEx(args),
            ReplayOpRef::DrawMeshTasks(args) => StoredReplayOp::DrawMeshTasks(args),
            ReplayOpRef::DrawMeshTasksIndirect(args) => StoredReplayOp::DrawMeshTasksIndirect(args),
        };
        self.push_stored(stored);
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.ops.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> ReplaySlice<'_> {
        ReplaySlice {
            ops: &self.ops,
            arena: &self.arena,
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> ReplaySliceIter<'_> {
        self.as_slice().iter()
    }

    #[inline]
    pub(crate) fn last(&self) -> Option<ReplayOpRef<'_>> {
        self.as_slice().last()
    }

    /// Snapshot all non-empty segments together with the flat payload arena for replay
    /// materialization. For an empty command list, yields one empty segment of `default_kind`
    /// with zero payload allocations.
    pub(crate) fn snapshot_for_replay(&self, default_kind: CommandListKind) -> ReplaySnapshot {
        if self.is_empty() {
            return ReplaySnapshot {
                ops: Vec::new(),
                segments: vec![SegmentSpan {
                    kind: default_kind,
                    start: 0,
                    len: 0,
                }],
                arena: ReplayArena::default(),
            };
        }
        let segments: Vec<SegmentSpan> = self
            .segments
            .iter()
            .copied()
            .filter(|s| s.len > 0)
            .collect();
        let segments = if segments.is_empty() {
            vec![SegmentSpan {
                kind: default_kind,
                start: 0,
                len: u32::try_from(self.ops.len()).expect("replay op count exceeded u32::MAX"),
            }]
        } else {
            segments
        };
        ReplaySnapshot {
            ops: self.ops.clone(),
            segments,
            arena: self.arena.clone(),
        }
    }

    /// Snapshot segments for value-sync replay, keeping every segment that either has recorded ops
    /// (`len > 0`) or has `keep_mask[idx] == true` (e.g. a wait-only or BOP-only segment).
    ///
    /// Returns `(snapshot, original_segment_indices)` so callers can pair each emitted replay
    /// segment with its per-segment `value_waits` and `bop_writes`.
    pub(crate) fn snapshot_segments_for_sync_replay(
        &self,
        default_kind: CommandListKind,
        keep_mask: &[bool],
    ) -> (ReplaySnapshot, Vec<usize>) {
        if self.segments.is_empty() {
            if self.is_empty() {
                let kept: Vec<usize> = keep_mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &k)| k.then_some(i))
                    .collect();
                if kept.is_empty() {
                    return (
                        ReplaySnapshot {
                            ops: Vec::new(),
                            segments: vec![SegmentSpan {
                                kind: default_kind,
                                start: 0,
                                len: 0,
                            }],
                            arena: ReplayArena::default(),
                        },
                        vec![0],
                    );
                }
                let segments = vec![
                    SegmentSpan {
                        kind: default_kind,
                        start: 0,
                        len: 0,
                    };
                    kept.len()
                ];
                return (
                    ReplaySnapshot {
                        ops: Vec::new(),
                        segments,
                        arena: ReplayArena::default(),
                    },
                    kept,
                );
            }
            return (
                ReplaySnapshot {
                    ops: self.ops.clone(),
                    segments: vec![SegmentSpan {
                        kind: default_kind,
                        start: 0,
                        len: u32::try_from(self.ops.len())
                            .expect("replay op count exceeded u32::MAX"),
                    }],
                    arena: self.arena.clone(),
                },
                vec![0],
            );
        }
        let mut segments = Vec::with_capacity(self.segments.len());
        let mut orig_indices = Vec::with_capacity(self.segments.len());
        for (idx, seg) in self.segments.iter().copied().enumerate() {
            if seg.len > 0 || keep_mask.get(idx).copied().unwrap_or(false) {
                segments.push(seg);
                orig_indices.push(idx);
            }
        }
        if segments.is_empty() {
            segments.push(SegmentSpan {
                kind: default_kind,
                start: 0,
                len: 0,
            });
            orig_indices.push(0);
        }
        (
            ReplaySnapshot {
                ops: self.ops.clone(),
                segments,
                arena: self.arena.clone(),
            },
            orig_indices,
        )
    }

    /// Snapshot the flat operation stream together with its payload arena for frame inspection.
    pub(crate) fn snapshot_flat(&self) -> ReplaySnapshot {
        ReplaySnapshot {
            ops: self.ops.clone(),
            segments: Vec::new(),
            arena: self.arena.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn segment_ops(&self, index: usize) -> Option<ReplaySlice<'_>> {
        let seg = self.segments.get(index)?;
        let start = seg.start as usize;
        let end = start + seg.len as usize;
        Some(ReplaySlice {
            ops: &self.ops[start..end],
            arena: &self.arena,
        })
    }

    #[cfg(test)]
    pub(crate) fn last_segment_ops(&self) -> Option<ReplaySlice<'_>> {
        self.segments
            .len()
            .checked_sub(1)
            .and_then(|idx| self.segment_ops(idx))
    }

    #[cfg(test)]
    pub(crate) fn segments(&self) -> impl Iterator<Item = (CommandListKind, ReplaySlice<'_>)> {
        self.segments.iter().map(|seg| {
            let start = seg.start as usize;
            let end = start + seg.len as usize;
            (
                seg.kind,
                ReplaySlice {
                    ops: &self.ops[start..end],
                    arena: &self.arena,
                },
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn growth_allocations(&self) -> usize {
        self.allocs.count()
    }

    #[cfg(test)]
    pub(crate) fn reset_growth_allocations(&mut self) {
        self.allocs.reset();
    }

    #[cfg(test)]
    pub(crate) fn capacity_breakdown(&self) -> ReplayCapacityBreakdown {
        ReplayCapacityBreakdown {
            ops: self.ops.capacity(),
            segments: self.segments.capacity(),
            barriers: self.arena.barriers.capacity(),
            global_barriers: self.arena.global_barriers.capacity(),
            color_attachments: self.arena.color_attachments.capacity(),
            descriptor_heaps: self.arena.descriptor_heaps.capacity(),
            root_constants: self.arena.root_constants.capacity(),
            descriptor_ranges: self.arena.descriptor_ranges.capacity(),
            viewports: self.arena.viewports.capacity(),
            scissors: self.arena.scissors.capacity(),
            vertex_buffers: self.arena.vertex_buffers.capacity(),
            rt_timestamps: self.arena.rt_timestamps.capacity(),
            total_bytes: self.retained_capacity_bytes(),
        }
    }

    #[cfg(test)]
    pub(crate) fn stored_op_needs_drop() -> bool {
        std::mem::needs_drop::<StoredReplayOp>()
    }

    #[cfg(test)]
    pub(crate) fn from_test_ops(ops: &[ReplayOp]) -> Self {
        let mut log = Self::new();
        for op in ops {
            log.push(op.as_ref());
        }
        log
    }
}

/// Test-only owned operation builder used by existing unit-test fixtures that construct literal
/// operation arrays before packing them into a [`ReplayLog`].
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) enum ReplayOp {
    RtTimestamp(RtTimestampDispatchTag),
    Barriers(Vec<Barrier>),
    GlobalBarriers(Vec<GlobalBarrier>),
    CopyBuffer(BufferCopy),
    CopyTexture(TextureCopy),
    CopyBufferToTexture(BufferTextureCopy),
    CopyTextureToBuffer(BufferTextureCopy),
    FillBuffer(BufferFill),
    ClearColorTexture {
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    },
    ClearRenderTarget {
        view: TextureViewId,
        color: [f32; 4],
    },
    ClearDepthStencil {
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    },
    ClearDepthStencilPlanes {
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
    ResolveTexture(TextureResolve),
    BeginRenderPass {
        colors: Vec<ColorAttachment>,
        depth: Option<DepthAttachment>,
        area: Option<Rect>,
    },
    EndRenderPass,
    SetDescriptorHeaps(Vec<DescriptorHeapId>),
    BindGraphicsPipeline(GraphicsPipelineId),
    BindComputePipeline(ComputePipelineId),
    SetRootConstants {
        parameter: u32,
        data: Vec<u32>,
    },
    SetVaTableRootConstants {
        parameter: u32,
        shadow_safe: bool,
    },
    SetRootDescriptor(RootDescriptor),
    SetMutatingRootDescriptor(RootDescriptor),
    SetDescriptorTable {
        parameter: u32,
        ranges: Vec<DescriptorRange>,
    },
    SetViewports(Vec<Viewport>),
    SetScissors(Vec<ScissorRect>),
    SetBlendFactor([f32; 4]),
    SetStencilReference(u32),
    SetDepthBounds(f32, f32),
    SetVertexBuffers {
        first_slot: u32,
        views: Vec<VertexBufferView>,
    },
    SetIndexBuffer(IndexBufferView),
    Draw(DrawArgs),
    DrawIndexed(DrawIndexedArgs),
    Dispatch(DispatchArgs),
    DrawIndirect(IndirectArgs),
    DrawIndexedIndirect(IndirectArgs),
    DispatchIndirect(GpuAddress),
    DispatchIndirectEx(IndirectArgs),
    DrawMeshTasks(DispatchArgs),
    DrawMeshTasksIndirect(IndirectArgs),
}

#[cfg(test)]
impl ReplayOp {
    fn as_ref(&self) -> ReplayOpRef<'_> {
        match self {
            ReplayOp::RtTimestamp(tag) => ReplayOpRef::RtTimestamp(tag),
            ReplayOp::Barriers(barriers) => ReplayOpRef::Barriers(barriers),
            ReplayOp::GlobalBarriers(barriers) => ReplayOpRef::GlobalBarriers(barriers),
            ReplayOp::CopyBuffer(copy) => ReplayOpRef::CopyBuffer(copy),
            ReplayOp::CopyTexture(copy) => ReplayOpRef::CopyTexture(copy),
            ReplayOp::CopyBufferToTexture(copy) => ReplayOpRef::CopyBufferToTexture(copy),
            ReplayOp::CopyTextureToBuffer(copy) => ReplayOpRef::CopyTextureToBuffer(copy),
            ReplayOp::FillBuffer(fill) => ReplayOpRef::FillBuffer(fill),
            ReplayOp::ClearColorTexture {
                texture,
                subresource,
                color,
            } => ReplayOpRef::ClearColorTexture {
                texture: *texture,
                subresource: *subresource,
                color: *color,
            },
            ReplayOp::ClearRenderTarget { view, color } => ReplayOpRef::ClearRenderTarget {
                view: *view,
                color: *color,
            },
            ReplayOp::ClearDepthStencil {
                view,
                depth,
                stencil,
            } => ReplayOpRef::ClearDepthStencil {
                view: *view,
                depth: *depth,
                stencil: *stencil,
            },
            ReplayOp::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            } => ReplayOpRef::ClearDepthStencilPlanes {
                view: *view,
                depth: *depth,
                stencil: *stencil,
            },
            ReplayOp::ResolveTexture(resolve) => ReplayOpRef::ResolveTexture(resolve),
            ReplayOp::BeginRenderPass {
                colors,
                depth,
                area,
            } => ReplayOpRef::BeginRenderPass {
                colors,
                depth: *depth,
                area: *area,
            },
            ReplayOp::EndRenderPass => ReplayOpRef::EndRenderPass,
            ReplayOp::SetDescriptorHeaps(heaps) => ReplayOpRef::SetDescriptorHeaps(heaps),
            ReplayOp::BindGraphicsPipeline(pipe) => ReplayOpRef::BindGraphicsPipeline(*pipe),
            ReplayOp::BindComputePipeline(pipe) => ReplayOpRef::BindComputePipeline(*pipe),
            ReplayOp::SetRootConstants { parameter, data } => ReplayOpRef::SetRootConstants {
                parameter: *parameter,
                data,
            },
            ReplayOp::SetVaTableRootConstants {
                parameter,
                shadow_safe,
            } => ReplayOpRef::SetVaTableRootConstants {
                parameter: *parameter,
                shadow_safe: *shadow_safe,
            },
            ReplayOp::SetRootDescriptor(desc) => ReplayOpRef::SetRootDescriptor {
                desc: *desc,
                guest_va: 0,
            },
            ReplayOp::SetMutatingRootDescriptor(desc) => ReplayOpRef::SetMutatingRootDescriptor {
                desc: *desc,
                guest_va: 0,
            },
            ReplayOp::SetDescriptorTable { parameter, ranges } => ReplayOpRef::SetDescriptorTable {
                parameter: *parameter,
                ranges,
            },
            ReplayOp::SetViewports(viewports) => ReplayOpRef::SetViewports(viewports),
            ReplayOp::SetScissors(scissors) => ReplayOpRef::SetScissors(scissors),
            ReplayOp::SetBlendFactor(factor) => ReplayOpRef::SetBlendFactor(*factor),
            ReplayOp::SetStencilReference(reference) => {
                ReplayOpRef::SetStencilReference(*reference)
            }
            ReplayOp::SetDepthBounds(min_depth, max_depth) => {
                ReplayOpRef::SetDepthBounds(*min_depth, *max_depth)
            }
            ReplayOp::SetVertexBuffers { first_slot, views } => ReplayOpRef::SetVertexBuffers {
                first_slot: *first_slot,
                views,
            },
            ReplayOp::SetIndexBuffer(view) => ReplayOpRef::SetIndexBuffer(*view),
            ReplayOp::Draw(args) => ReplayOpRef::Draw(*args),
            ReplayOp::DrawIndexed(args) => ReplayOpRef::DrawIndexed(*args),
            ReplayOp::Dispatch(args) => ReplayOpRef::Dispatch(*args),
            ReplayOp::DrawIndirect(args) => ReplayOpRef::DrawIndirect(*args),
            ReplayOp::DrawIndexedIndirect(args) => ReplayOpRef::DrawIndexedIndirect(*args),
            ReplayOp::DispatchIndirect(address) => ReplayOpRef::DispatchIndirect(*address),
            ReplayOp::DispatchIndirectEx(args) => ReplayOpRef::DispatchIndirectEx(*args),
            ReplayOp::DrawMeshTasks(args) => ReplayOpRef::DrawMeshTasks(*args),
            ReplayOp::DrawMeshTasksIndirect(args) => ReplayOpRef::DrawMeshTasksIndirect(*args),
        }
    }
}
