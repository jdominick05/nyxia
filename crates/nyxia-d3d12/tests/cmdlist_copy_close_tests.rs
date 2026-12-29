//! Clean-room synthetic tests for issue #691:
//! - `CopyTextureRegion` (`Texture -> Texture`) depth/stencil plane aspect selection and
//!   aspect-aware dual depth+UAV sync / dirty tracking.
//! - Compute root descriptor table coalescing parity (`coalesce_host_table_ranges`), same-heap
//!   PSO table-count adaptation across PSO switches and replay, and fail-closed rejection on
//!   genuine mismatches.
//! - `Close()` first-error operation attribution (`last_recorded_error_op`) and explicit
//!   `GpuError` classification (`InvalidHandle`, `Timeout`, `SurfaceLost`, `OutOfDate`).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootParameter, RootSignatureDesc, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, Format, GpuAddress, MappedRange, MemoryHeapDesc, TextureAspect, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    E_FAIL, GUID, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE11,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::heap::{DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap};
use nyxia_d3d12::nyxia_guest_fn_ptr;
use nyxia_d3d12::pipeline::new_compute_pipeline_with_root_params;
use nyxia_d3d12::resource::{DirtyState, ID3D12Resource};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BLEND_DESC,
    D3D12_CLEAR_FLAG_DEPTH, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    D3D12_RASTERIZER_DESC, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8_UINT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");
const TRI_VS_DXIL: &[u8] = include_bytes!("fixtures/tri_vs_6_0.dxil");
const TRI_PS_DXIL: &[u8] = include_bytes!("fixtures/tri_ps_6_0.dxil");

type Slot133Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> i32
);

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        shader_bytecode: bytes.as_ptr() as *const c_void,
        byte_length: bytes.len(),
    }
}

#[derive(Clone, Debug)]
enum OwnedRootParam {
    Other,
    Table(Vec<TableRange>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedTableBind {
    cmd: CommandListId,
    parameter: u32,
    ranges: Vec<DescriptorRange>,
}

#[derive(Default)]
struct Faults {
    copy_texture: Option<GpuError>,
    copy_buffer: Option<GpuError>,
    end_command_list: Option<GpuError>,
    bind_compute: Option<GpuError>,
    dispatch: Option<GpuError>,
    draw: Option<GpuError>,
    clear_rtv: Option<GpuError>,
    clear_dsv: Option<GpuError>,
    barriers: Option<GpuError>,
}

/// Test host wrapping `MockHost` that mirrors pinned Gantry `VkHost` validation for:
/// - `copy_texture` depth/stencil plane aspects (`textures.rs:1185-1238`)
/// - `set_descriptor_table` signature range matching (`roots.rs:1224-1236`)
/// - programmable host error injection for `Close()` first-op attribution.
struct GantryStrictTestHost {
    inner: MockHost,
    gantry_depth_copy_mode: bool,
    strict_root_table_validation: bool,
    textures: Mutex<HashMap<TextureId, Format>>,
    heaps: Mutex<HashMap<DescriptorHeapId, DescriptorHeapDesc>>,
    written_slots: Mutex<HashSet<(DescriptorHeapId, u32)>>,
    root_sigs: Mutex<HashMap<RootSignatureId, Vec<OwnedRootParam>>>,
    compute_pipes: Mutex<HashMap<ComputePipelineId, RootSignatureId>>,
    graphics_pipes: Mutex<HashMap<GraphicsPipelineId, RootSignatureId>>,
    bound_root_sig: Mutex<HashMap<CommandListId, RootSignatureId>>,
    texture_copies: Mutex<Vec<TextureCopy>>,
    buf_to_tex_copies: Mutex<Vec<BufferTextureCopy>>,
    table_binds: Mutex<Vec<RecordedTableBind>>,
    faults: Mutex<Faults>,
}

impl GantryStrictTestHost {
    fn new(gantry_depth_copy_mode: bool, strict_root_table_validation: bool) -> Self {
        Self {
            inner: MockHost::new(),
            gantry_depth_copy_mode,
            strict_root_table_validation,
            textures: Mutex::new(HashMap::new()),
            heaps: Mutex::new(HashMap::new()),
            written_slots: Mutex::new(HashSet::new()),
            root_sigs: Mutex::new(HashMap::new()),
            compute_pipes: Mutex::new(HashMap::new()),
            graphics_pipes: Mutex::new(HashMap::new()),
            bound_root_sig: Mutex::new(HashMap::new()),
            texture_copies: Mutex::new(Vec::new()),
            buf_to_tex_copies: Mutex::new(Vec::new()),
            table_binds: Mutex::new(Vec::new()),
            faults: Mutex::new(Faults::default()),
        }
    }

    fn take_texture_copies(&self) -> Vec<TextureCopy> {
        std::mem::take(&mut *self.texture_copies.lock().unwrap())
    }

    fn take_buf_to_tex_copies(&self) -> Vec<BufferTextureCopy> {
        std::mem::take(&mut *self.buf_to_tex_copies.lock().unwrap())
    }

    fn take_table_binds(&self) -> Vec<RecordedTableBind> {
        std::mem::take(&mut *self.table_binds.lock().unwrap())
    }

    fn validate_depth_copy(&self, copy: &TextureCopy) -> GpuResult<()> {
        let textures = self.textures.lock().unwrap();
        let src_fmt = *textures
            .get(&copy.src.texture)
            .ok_or(GpuError::InvalidHandle)?;
        let dst_fmt = *textures
            .get(&copy.dst.texture)
            .ok_or(GpuError::InvalidHandle)?;
        let src_aspect = copy.src.subresource.aspect;
        let dst_aspect = copy.dst.subresource.aspect;

        let depth_plane_pair = matches!(
            (src_fmt, dst_fmt),
            (Format::D32FloatS8Uint, Format::D32Float) | (Format::D32Float, Format::D32FloatS8Uint)
        );
        if depth_plane_pair {
            if src_aspect == TextureAspect::Depth && dst_aspect == TextureAspect::Depth {
                return Ok(());
            }
            return Err(GpuError::InvalidArgument("copy aspects differ"));
        }

        let depth_or_stencil_to_color = (src_fmt.is_depth() && !dst_fmt.is_depth())
            || (!src_fmt.is_depth() && dst_fmt.is_depth());
        if depth_or_stencil_to_color {
            let valid = (matches!(src_aspect, TextureAspect::Depth | TextureAspect::Stencil)
                && dst_aspect == TextureAspect::Color)
                || (src_aspect == TextureAspect::Color
                    && matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil));
            return if valid {
                Ok(())
            } else {
                Err(GpuError::InvalidArgument("copy aspects differ"))
            };
        }

        if src_aspect != dst_aspect {
            return Err(GpuError::InvalidArgument("copy aspects differ"));
        }
        Ok(())
    }

    fn validate_strict_table(
        &self,
        list: CommandListId,
        table: &DescriptorTable<'_>,
    ) -> GpuResult<()> {
        let rs_id = *self
            .bound_root_sig
            .lock()
            .unwrap()
            .get(&list)
            .ok_or(GpuError::InvalidArgument("no pipeline bound"))?;
        let root_sigs = self.root_sigs.lock().unwrap();
        let params = root_sigs.get(&rs_id).ok_or(GpuError::InvalidHandle)?;
        let Some(param) = params.get(table.parameter as usize) else {
            return Err(GpuError::InvalidArgument("root parameter out of range"));
        };
        let OwnedRootParam::Table(declared) = param else {
            return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
        };
        if declared.len() != table.ranges.len() {
            return Err(GpuError::InvalidArgument(
                "descriptor table does not match the signature",
            ));
        }
        let heaps = self.heaps.lock().unwrap();
        let written = self.written_slots.lock().unwrap();
        for (exp, range) in declared.iter().zip(table.ranges.iter()) {
            let heap = heaps.get(&range.heap).ok_or(GpuError::InvalidHandle)?;
            let heap_kind_matches = match heap.kind {
                DescriptorKind::Sampler => exp.kind == DescriptorKind::Sampler,
                _ => exp.kind != DescriptorKind::Sampler,
            };
            let end = range
                .first
                .checked_add(range.count)
                .ok_or(GpuError::OutOfRange)?;
            if !heap_kind_matches || range.count != exp.count || end > heap.count {
                return Err(GpuError::InvalidArgument(
                    "descriptor table does not match the signature",
                ));
            }
            for slot in range.first..end {
                if !written.contains(&(range.heap, slot)) {
                    return Err(GpuError::InvalidArgument("unwritten descriptor slot"));
                }
            }
        }
        Ok(())
    }
}

impl HostGpu for GantryStrictTestHost {
    fn global_barriers(
        &self,
        _list: CommandListId,
        _barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> GpuResult<()> {
        Ok(())
    }
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let id = self.inner.create_texture(desc)?;
        self.textures.lock().unwrap().insert(id, desc.format);
        Ok(id)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.textures.lock().unwrap().remove(&texture);
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        let id = self.inner.create_descriptor_heap(desc)?;
        self.heaps.lock().unwrap().insert(id, *desc);
        Ok(id)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.heaps.lock().unwrap().remove(&heap);
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        let res = self.inner.write_descriptors(heap, first, descriptors);
        if res.is_ok() {
            let mut written = self.written_slots.lock().unwrap();
            for offset in 0..descriptors.len() as u32 {
                written.insert((heap, first + offset));
            }
        }
        res
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        let mut written = self.written_slots.lock().unwrap();
        for slot in range.first..range.first.saturating_add(range.count) {
            written.insert((range.heap, slot));
        }
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let id = self.inner.create_root_signature(desc)?;
        let owned = desc
            .parameters
            .iter()
            .map(|p| match *p {
                RootParameter::Table { ranges, .. } => OwnedRootParam::Table(ranges.to_vec()),
                _ => OwnedRootParam::Other,
            })
            .collect();
        self.root_sigs.lock().unwrap().insert(id, owned);
        Ok(id)
    }
    fn destroy_root_signature(&self, root: RootSignatureId) {
        self.root_sigs.lock().unwrap().remove(&root);
        self.inner.destroy_root_signature(root);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let id = self.inner.create_graphics_pipeline(desc)?;
        self.graphics_pipes
            .lock()
            .unwrap()
            .insert(id, desc.root_signature);
        Ok(id)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.graphics_pipes.lock().unwrap().remove(&pipeline);
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let id = self.inner.create_compute_pipeline(desc)?;
        self.compute_pipes
            .lock()
            .unwrap()
            .insert(id, desc.root_signature);
        Ok(id)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.compute_pipes.lock().unwrap().remove(&pipeline);
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.bound_root_sig.lock().unwrap().remove(&list);
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.bound_root_sig.lock().unwrap().remove(&list);
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().end_command_list {
            return Err(err);
        }
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.bound_root_sig.lock().unwrap().remove(&list);
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().barriers {
            return Err(err);
        }
        self.inner.barriers(list, barriers)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().clear_rtv {
            return Err(err);
        }
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().clear_dsv {
            return Err(err);
        }
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().copy_buffer {
            return Err(err);
        }
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.texture_copies.lock().unwrap().push(*copy);
        if let Some(err) = self.faults.lock().unwrap().copy_texture {
            return Err(err);
        }
        if self.gantry_depth_copy_mode {
            return self.validate_depth_copy(copy);
        }
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.buf_to_tex_copies.lock().unwrap().push(*copy);
        if self.gantry_depth_copy_mode {
            return Ok(());
        }
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        if self.gantry_depth_copy_mode {
            return Ok(());
        }
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        if let Some(&rs) = self.graphics_pipes.lock().unwrap().get(&pipeline) {
            self.bound_root_sig.lock().unwrap().insert(list, rs);
        }
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().bind_compute {
            return Err(err);
        }
        if let Some(&rs) = self.compute_pipes.lock().unwrap().get(&pipeline) {
            self.bound_root_sig.lock().unwrap().insert(list, rs);
        }
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.table_binds.lock().unwrap().push(RecordedTableBind {
            cmd: list,
            parameter: table.parameter,
            ranges: table.ranges.to_vec(),
        });
        if self.strict_root_table_validation {
            self.validate_strict_table(list, &table)?;
        }
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().draw {
            return Err(err);
        }
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().unwrap().dispatch {
            return Err(err);
        }
        self.inner.dispatch(list, args)
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        self.inner.create_heap(desc)
    }
    fn destroy_heap(&self, heap: HeapId) {
        self.inner.destroy_heap(heap);
    }
    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        self.inner.create_placed_buffer(heap, offset, desc)
    }
    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        let id = self.inner.create_placed_texture(heap, offset, desc)?;
        self.textures.lock().unwrap().insert(id, desc.format);
        Ok(id)
    }
}

fn tex2d_desc(
    format: DXGI_FORMAT,
    width: u64,
    height: u32,
    layers: u16,
    mips: u16,
    flags: u32,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: layers,
        mip_levels: mips,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    }
}

fn create_committed_resource(
    dev_ptr: *mut c_void,
    desc: &D3D12_RESOURCE_DESC,
    initial_state: u32,
) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_committed_resource)(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            desc,
            initial_state,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK, "CreateCommittedResource failed");
    assert!(!out.is_null());
    out
}

fn create_allocator_and_list(dev_ptr: *mut c_void) -> (*mut c_void, *mut c_void) {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl,
            )
        },
        S_OK
    );
    (alloc, cl)
}

fn create_root_sig(dev_ptr: *mut c_void, params: Vec<RootParamMeta>) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let blob = NyrsRootSignature {
        parameters: params,
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_root_signature)(
            dev_ptr,
            0,
            blob.as_ptr() as *const c_void,
            blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs,
        )
    };
    assert_eq!(hr, S_OK, "CreateRootSignature failed");
    rs
}

fn create_compute_pso(dev_ptr: *mut c_void, root_sig: *mut c_void) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: root_sig,
        cs: bytecode(FILL_CS_DXIL),
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut pso: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_compute_pipeline_state)(dev_ptr, &desc, &IID_ID3D12PIPELINE_STATE, &mut pso)
    };
    assert_eq!(hr, S_OK, "CreateComputePipelineState failed");
    pso
}

fn create_heap(dev_ptr: *mut c_void, ty: u32, count: u32, shader_visible: bool) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors: count,
        flags: if shader_visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        },
        node_mask: 0,
    };
    let mut heap: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_descriptor_heap)(dev_ptr, &desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap)
    };
    assert_eq!(hr, S_OK, "CreateDescriptorHeap failed");
    heap
}

fn heap_gpu_handle(heap_ptr: *mut c_void, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    let base = unsafe { ((*heap.vtbl).get_gpu_handle)(heap_ptr) };
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + u64::from(slot) * DESCRIPTOR_HANDLE_INCREMENT as u64,
    }
}

fn heap_cpu_handle(heap_ptr: *mut c_void, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    let base = unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) };
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + (slot as usize) * DESCRIPTOR_HANDLE_INCREMENT,
    }
}

fn cmdlist_obj(ptr: *mut c_void) -> &'static ID3D12GraphicsCommandList {
    unsafe { &*(ptr as *const ID3D12GraphicsCommandList) }
}

// =========================================================================
// Section A: CopyTextureRegion depth/stencil plane aspects & dual depth-UAV
// =========================================================================

#[test]
fn copy_texture_region_d32s8_to_d32_and_reverse_uses_depth_aspect() {
    let host = Arc::new(GantryStrictTestHost::new(true, false));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    let d32s8_desc = tex2d_desc(
        DXGI_FORMAT_R32G8X24_TYPELESS,
        64,
        64,
        1,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let d32_desc = tex2d_desc(
        DXGI_FORMAT_R32_TYPELESS,
        64,
        64,
        1,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let d32s8 = create_committed_resource(dev_ptr, &d32s8_desc, D3D12_RESOURCE_STATE_COMMON);
    let d32 = create_committed_resource(dev_ptr, &d32_desc, D3D12_RESOURCE_STATE_COMMON);

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let dst_d32 = D3D12_TEXTURE_COPY_LOCATION::subresource(d32, 0);
    let src_d32s8 = D3D12_TEXTURE_COPY_LOCATION::subresource(d32s8, 0);
    unsafe {
        (cvt.copy_texture_region)(cl, &dst_d32, 0, 0, 0, &src_d32s8, std::ptr::null());
        (cvt.copy_texture_region)(cl, &src_d32s8, 0, 0, 0, &dst_d32, std::ptr::null());
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_reason(), None);

    let copies = host.take_texture_copies();
    assert_eq!(copies.len(), 2);
    assert_eq!(copies[0].src.subresource.aspect, TextureAspect::Depth);
    assert_eq!(copies[0].dst.subresource.aspect, TextureAspect::Depth);
    assert_eq!(copies[1].src.subresource.aspect, TextureAspect::Depth);
    assert_eq!(copies[1].dst.subresource.aspect, TextureAspect::Depth);

    unsafe {
        assert_eq!(com_release(d32s8), 0);
        assert_eq!(com_release(d32), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

#[test]
fn copy_texture_region_d32s8_same_format_preserves_depth_stencil_and_splits_stencil_plane() {
    let host = Arc::new(GantryStrictTestHost::new(true, false));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    // 2 mips * 2 layers = 4 subresources per plane:
    // plane 0: subresources 0..=3, plane 1 (stencil): subresources 4..=7.
    let desc = tex2d_desc(
        DXGI_FORMAT_R32G8X24_TYPELESS,
        32,
        32,
        2,
        2,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let src = create_committed_resource(dev_ptr, &desc, D3D12_RESOURCE_STATE_COMMON);
    let dst = create_committed_resource(dev_ptr, &desc, D3D12_RESOURCE_STATE_COMMON);

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let p0_m0_l0_src = D3D12_TEXTURE_COPY_LOCATION::subresource(src, 0);
    let p0_m0_l0_dst = D3D12_TEXTURE_COPY_LOCATION::subresource(dst, 0);
    let p0_m1_l1_src = D3D12_TEXTURE_COPY_LOCATION::subresource(src, 3);
    let p0_m1_l1_dst = D3D12_TEXTURE_COPY_LOCATION::subresource(dst, 3);
    let p1_m0_l0_src = D3D12_TEXTURE_COPY_LOCATION::subresource(src, 4);
    let p1_m0_l0_dst = D3D12_TEXTURE_COPY_LOCATION::subresource(dst, 4);
    let p1_m1_l1_src = D3D12_TEXTURE_COPY_LOCATION::subresource(src, 7);
    let p1_m1_l1_dst = D3D12_TEXTURE_COPY_LOCATION::subresource(dst, 7);

    unsafe {
        (cvt.copy_texture_region)(cl, &p0_m0_l0_dst, 0, 0, 0, &p0_m0_l0_src, std::ptr::null());
        (cvt.copy_texture_region)(cl, &p0_m1_l1_dst, 0, 0, 0, &p0_m1_l1_src, std::ptr::null());
        (cvt.copy_texture_region)(cl, &p1_m0_l0_dst, 0, 0, 0, &p1_m0_l0_src, std::ptr::null());
        (cvt.copy_texture_region)(cl, &p1_m1_l1_dst, 0, 0, 0, &p1_m1_l1_src, std::ptr::null());
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);

    let copies = host.take_texture_copies();
    assert_eq!(copies.len(), 4);
    // Plane 0 -> Plane 0 preserves DepthStencil on both sides.
    assert_eq!(
        copies[0].src.subresource.aspect,
        TextureAspect::DepthStencil
    );
    assert_eq!(
        copies[0].dst.subresource.aspect,
        TextureAspect::DepthStencil
    );
    assert_eq!(
        (
            copies[1].src.subresource.base_mip,
            copies[1].src.subresource.base_layer
        ),
        (1, 1)
    );
    assert_eq!(
        copies[1].dst.subresource.aspect,
        TextureAspect::DepthStencil
    );
    // Plane 1 -> Plane 1 splits to Stencil on both sides with exact mip/layer.
    assert_eq!(copies[2].src.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(copies[2].dst.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(
        (
            copies[2].src.subresource.base_mip,
            copies[2].src.subresource.base_layer
        ),
        (0, 0)
    );
    assert_eq!(copies[3].src.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(copies[3].dst.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(
        (
            copies[3].src.subresource.base_mip,
            copies[3].src.subresource.base_layer
        ),
        (1, 1)
    );

    // Cross-plane copy (plane 1 -> plane 0) splits both sides (Stencil vs Depth) and host rejects.
    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    unsafe {
        (cvt.copy_texture_region)(cl, &p0_m0_l0_dst, 0, 0, 0, &p1_m0_l0_src, std::ptr::null());
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("CopyTextureRegion")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("copy aspects differ")
    );
    let bad_copies = host.take_texture_copies();
    assert_eq!(bad_copies.len(), 1);
    assert_eq!(bad_copies[0].src.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(bad_copies[0].dst.subresource.aspect, TextureAspect::Depth);

    unsafe {
        assert_eq!(com_release(src), 0);
        assert_eq!(com_release(dst), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

#[test]
fn copy_texture_region_depth_to_color_splits_stencil_aspect() {
    let host = Arc::new(GantryStrictTestHost::new(true, false));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    let d32s8 = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let d32 = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_D32_FLOAT,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let r32f = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_R32_FLOAT,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_NONE,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let r8u = create_committed_resource(
        dev_ptr,
        &tex2d_desc(DXGI_FORMAT_R8_UINT, 16, 16, 1, 1, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COMMON,
    );

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let loc_d32s8_p0 = D3D12_TEXTURE_COPY_LOCATION::subresource(d32s8, 0);
    let loc_d32s8_p1 = D3D12_TEXTURE_COPY_LOCATION::subresource(d32s8, 1);
    let loc_d32 = D3D12_TEXTURE_COPY_LOCATION::subresource(d32, 0);
    let loc_r32f = D3D12_TEXTURE_COPY_LOCATION::subresource(r32f, 0);
    let loc_r8u = D3D12_TEXTURE_COPY_LOCATION::subresource(r8u, 0);

    unsafe {
        (cvt.copy_texture_region)(cl, &loc_r32f, 0, 0, 0, &loc_d32s8_p0, std::ptr::null());
        (cvt.copy_texture_region)(cl, &loc_r32f, 0, 0, 0, &loc_d32, std::ptr::null());
        (cvt.copy_texture_region)(cl, &loc_r8u, 0, 0, 0, &loc_d32s8_p1, std::ptr::null());
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);

    let copies = host.take_texture_copies();
    assert_eq!(copies.len(), 3);
    assert_eq!(copies[0].src.subresource.aspect, TextureAspect::Depth);
    assert_eq!(copies[0].dst.subresource.aspect, TextureAspect::Color);
    assert_eq!(copies[1].src.subresource.aspect, TextureAspect::Depth);
    assert_eq!(copies[1].dst.subresource.aspect, TextureAspect::Color);
    assert_eq!(copies[2].src.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(copies[2].dst.subresource.aspect, TextureAspect::Color);

    unsafe {
        assert_eq!(com_release(d32s8), 0);
        assert_eq!(com_release(d32), 0);
        assert_eq!(com_release(r32f), 0);
        assert_eq!(com_release(r8u), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

#[test]
fn copy_texture_region_dual_depth_uav_respects_plane_aspect_for_src_and_dst() {
    let host = Arc::new(GantryStrictTestHost::new(true, false));
    let ctx = D3D12RuntimeContext::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    );
    let _guard = ctx.enter();

    let riid_dev = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_dev,
                &mut dev_ptr,
            )
        },
        S_OK
    );

    let vtbl_words = unsafe { *(dev_ptr as *const *const usize) };
    let f133: Slot133Fn = unsafe { std::mem::transmute(*vtbl_words.add(133)) };
    let riid_res = (&IID_ID3D12RESOURCE as *const GUID) as usize;

    let create_dual_d32s8 = |va: usize| -> *mut c_void {
        let desc = tex2d_desc(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            32,
            32,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            f133(
                dev_ptr,
                va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_COMMON as usize,
                0,
                riid_res,
                (&mut out as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        out
    };

    let dual_a = create_dual_d32s8(0x2000_0000);
    let dual_b = create_dual_d32s8(0x2100_0000);
    let d32 = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_R32_TYPELESS,
            32,
            32,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    );

    let dual_a_state = unsafe { &*(dual_a as *const ID3D12Resource) }
        .state
        .inner
        .dual_depth_uav
        .as_ref()
        .expect("dual_a must have DualDepthUavState");
    let dual_b_state = unsafe { &*(dual_b as *const ID3D12Resource) }
        .state
        .inner
        .dual_depth_uav
        .as_ref()
        .expect("dual_b must have DualDepthUavState");

    // Lazily allocate both depth (R32Float) and stencil (R8Uint) companions on both dual textures.
    dual_a_state
        .ensure_storage(&*host, Format::R32Float)
        .expect("depth companion");
    dual_a_state
        .ensure_storage(&*host, Format::R8Uint)
        .expect("stencil companion");
    dual_b_state
        .ensure_storage(&*host, Format::R32Float)
        .expect("depth companion");
    dual_b_state
        .ensure_storage(&*host, Format::R8Uint)
        .expect("stencil companion");

    // Use a desktop-vtable command list bound to the same host/registries so we can call
    // standard CopyTextureRegion/Close/Reset vtable slots directly.
    let dev_obj = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let cl_ptr = nyxia_d3d12::cmdlist::new_command_list(
        Arc::clone(&dev_obj.state.host),
        Arc::clone(&dev_obj.state.descriptors),
        Arc::clone(&dev_obj.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create desktop command list");
    let cvt = unsafe { &*cl_ptr.vtbl };
    let cl = cl_ptr.as_void_ptr();

    // Case 1: dual_a (src, both planes StorageDirty) -> d32 (dst).
    // Only the depth plane should sync to Clean; stencil must stay StorageDirty.
    {
        let mut coh = dual_a_state.coherence.lock().unwrap();
        coh[0].depth_plane.dirty = DirtyState::StorageDirty;
        coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
    }
    let loc_dual_a_p0 = D3D12_TEXTURE_COPY_LOCATION::subresource(dual_a, 0);
    let loc_dual_b_p0 = D3D12_TEXTURE_COPY_LOCATION::subresource(dual_b, 0);
    let loc_d32_p0 = D3D12_TEXTURE_COPY_LOCATION::subresource(d32, 0);
    unsafe {
        (cvt.copy_texture_region)(cl, &loc_d32_p0, 0, 0, 0, &loc_dual_a_p0, std::ptr::null());
    }
    {
        let coh = dual_a_state.coherence.lock().unwrap();
        assert_eq!(coh[0].depth_plane.dirty, DirtyState::Clean);
        assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
    }
    let staged_b2t = host.take_buf_to_tex_copies();
    assert_eq!(staged_b2t.len(), 1);
    assert_eq!(
        staged_b2t[0].texture.subresource.aspect,
        TextureAspect::Depth
    );

    // Case 2: d32 (src) -> dual_a (dst, both planes Clean).
    // Only depth plane becomes DepthDirty; stencil remains Clean.
    {
        let mut coh = dual_a_state.coherence.lock().unwrap();
        coh[0].depth_plane.dirty = DirtyState::Clean;
        coh[0].stencil_plane.dirty = DirtyState::Clean;
    }
    unsafe {
        (cvt.copy_texture_region)(cl, &loc_dual_a_p0, 0, 0, 0, &loc_d32_p0, std::ptr::null());
    }
    {
        let coh = dual_a_state.coherence.lock().unwrap();
        assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
        assert_eq!(coh[0].stencil_plane.dirty, DirtyState::Clean);
    }

    // Case 3: dual_a (src, both planes StorageDirty) -> dual_b (dst, both planes Clean), plane 0.
    // Same format keeps DepthStencil so BOTH src planes sync and BOTH dst planes become DepthDirty.
    {
        let mut coh_a = dual_a_state.coherence.lock().unwrap();
        coh_a[0].depth_plane.dirty = DirtyState::StorageDirty;
        coh_a[0].stencil_plane.dirty = DirtyState::StorageDirty;
        let mut coh_b = dual_b_state.coherence.lock().unwrap();
        coh_b[0].depth_plane.dirty = DirtyState::Clean;
        coh_b[0].stencil_plane.dirty = DirtyState::Clean;
    }
    let _ = host.take_buf_to_tex_copies();
    unsafe {
        (cvt.copy_texture_region)(
            cl,
            &loc_dual_b_p0,
            0,
            0,
            0,
            &loc_dual_a_p0,
            std::ptr::null(),
        );
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    {
        let coh_a = dual_a_state.coherence.lock().unwrap();
        assert_eq!(coh_a[0].depth_plane.dirty, DirtyState::Clean);
        assert_eq!(coh_a[0].stencil_plane.dirty, DirtyState::Clean);
        let coh_b = dual_b_state.coherence.lock().unwrap();
        assert_eq!(coh_b[0].depth_plane.dirty, DirtyState::DepthDirty);
        assert_eq!(coh_b[0].stencil_plane.dirty, DirtyState::DepthDirty);
    }
    let both_b2t = host.take_buf_to_tex_copies();
    assert_eq!(both_b2t.len(), 2);
    assert_eq!(both_b2t[0].texture.subresource.aspect, TextureAspect::Depth);
    assert_eq!(
        both_b2t[1].texture.subresource.aspect,
        TextureAspect::Stencil
    );

    drop(cl_ptr);
    unsafe {
        assert_eq!(com_release(dual_a), 0);
        assert_eq!(com_release(dual_b), 0);
        assert_eq!(com_release(d32), 0);
        assert_eq!(com_release(dev_ptr), 0);
    }
}

// =========================================================================
// Section B: Compute root descriptor table parity & PSO table adaptation
// =========================================================================

#[test]
fn compute_root_table_multi_range_coalescing_matches_host_signature() {
    let host = Arc::new(GantryStrictTestHost::new(false, true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    let rs_params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                TableRange::new(DescriptorKind::ConstantBufferView, 2),
                TableRange::new(DescriptorKind::ShaderResourceView, 3),
            ],
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::Sampler, 2),
                TableRange::new(DescriptorKind::Sampler, 3),
            ],
        },
    ];
    let rs = create_root_sig(dev_ptr, rs_params);
    let pso = create_compute_pso(dev_ptr, rs);

    let view_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16, true);
    let smp_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 16, true);
    let view_host_heap = unsafe { &*(view_heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .expect("view host heap");
    let smp_host_heap = unsafe { &*(smp_heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .expect("sampler host heap");

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let heaps = [view_heap, smp_heap];
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 2, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs);
        (cvt.set_pipeline_state)(cl, pso);
        (cvt.set_compute_root_descriptor_table)(cl, 1, heap_gpu_handle(view_heap, 2));
        (cvt.set_compute_root_descriptor_table)(cl, 2, heap_gpu_handle(smp_heap, 1));
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);

    let mut binds = host.take_table_binds();
    binds.sort_by_key(|b| b.parameter);
    assert_eq!(binds.len(), 2);
    assert_eq!(binds[0].parameter, 1);
    assert_eq!(
        binds[0].ranges,
        vec![DescriptorRange::new(view_host_heap, 2, 6)]
    );
    assert_eq!(binds[1].parameter, 2);
    assert_eq!(
        binds[1].ranges,
        vec![DescriptorRange::new(smp_host_heap, 1, 5)]
    );

    // Mixed sampler + view table in a root signature must be rejected as a whole-call no-op
    // in `record_root_table` (never emitting any host `set_descriptor_table` call).
    let mixed_rs_host = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("empty host rs");
    let mixed_rs = nyxia_d3d12::root_sig::new_root_signature(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        mixed_rs_host,
        vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 2),
                TableRange::new(DescriptorKind::Sampler, 1),
            ],
        }],
        Vec::new(),
    );
    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 2, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, mixed_rs.as_void_ptr());
        (cvt.set_pipeline_state)(cl, pso);
        (cvt.set_compute_root_descriptor_table)(cl, 0, heap_gpu_handle(view_heap, 0));
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert!(
        host.take_table_binds().is_empty(),
        "mixed sampler+view table must be ignored as a whole-call no-op"
    );

    drop(mixed_rs);
    unsafe {
        assert_eq!(com_release(view_heap), 0);
        assert_eq!(com_release(smp_heap), 0);
        assert_eq!(com_release(pso), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

#[test]
fn compute_root_table_adapts_same_heap_count_across_pso_switch_and_replays() {
    let host = Arc::new(GantryStrictTestHost::new(false, true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    let make_rs_params = |table_count: u32| {
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(
                    DescriptorKind::UnorderedAccessView,
                    table_count,
                )],
            },
        ]
    };

    // Command-list root signature declares 8 descriptors at param 1;
    // PSO narrow declares 4; PSO wider declares 12 (all within the 16-slot heap starting at 2).
    let rs_cmd = create_root_sig(dev_ptr, make_rs_params(8));
    let rs_narrow = create_root_sig(dev_ptr, make_rs_params(4));
    let rs_wider = create_root_sig(dev_ptr, make_rs_params(12));
    let pso_narrow = create_compute_pso(dev_ptr, rs_narrow);
    let pso_wider = create_compute_pso(dev_ptr, rs_wider);

    let view_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 16, true);
    let view_host_heap = unsafe { &*(view_heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .expect("view host heap");

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let heaps = [view_heap];
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 1, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs_cmd);
        (cvt.set_compute_root_descriptor_table)(cl, 1, heap_gpu_handle(view_heap, 2));
        // Switch to narrow PSO (4 descriptors) and dispatch.
        (cvt.set_pipeline_state)(cl, pso_narrow);
        (cvt.dispatch)(cl, 1, 1, 1);
        // Switch directly to wider PSO (12 descriptors) WITHOUT re-calling
        // SetComputeRootSignature or SetComputeRootDescriptorTable, and dispatch.
        (cvt.set_pipeline_state)(cl, pso_wider);
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);

    let binds = host.take_table_binds();
    assert_eq!(binds.len(), 2);
    assert_eq!(binds[0].parameter, 1);
    assert_eq!(
        binds[0].ranges,
        vec![DescriptorRange::new(view_host_heap, 2, 4)]
    );
    assert_eq!(binds[1].parameter, 1);
    assert_eq!(
        binds[1].ranges,
        vec![DescriptorRange::new(view_host_heap, 2, 12)]
    );

    // Resubmission replay must emit the exact adapted ranges under strict validation.
    let replayed = cmdlist_obj(cl)
        .state
        .materialize_replay_segments()
        .expect("replay must succeed with adapted ranges");
    assert_eq!(replayed.len(), 1);
    let replay_binds = host.take_table_binds();
    assert_eq!(replay_binds.len(), 2);
    assert_eq!(
        replay_binds[0].ranges,
        vec![DescriptorRange::new(view_host_heap, 2, 4)]
    );
    assert_eq!(
        replay_binds[1].ranges,
        vec![DescriptorRange::new(view_host_heap, 2, 12)]
    );
    for id in replayed {
        host.destroy_command_list(id);
    }

    unsafe {
        assert_eq!(com_release(view_heap), 0);
        assert_eq!(com_release(pso_wider), 0);
        assert_eq!(com_release(pso_narrow), 0);
        assert_eq!(com_release(rs_wider), 0);
        assert_eq!(com_release(rs_narrow), 0);
        assert_eq!(com_release(rs_cmd), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

#[test]
fn compute_root_table_genuine_mismatches_still_fail_closed() {
    let host = Arc::new(GantryStrictTestHost::new(false, true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    let view_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, true);
    let smp_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 8, true);
    let heaps = [view_heap, smp_heap];
    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };

    // 1. Heap kind mismatch: cmd root binds Sampler(4), PSO expects UAV/SRV(4).
    let rs_cmd_smp = create_root_sig(
        dev_ptr,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 4)],
            },
        ],
    );
    let rs_pso_view = create_root_sig(
        dev_ptr,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
        ],
    );
    let pso_view = create_compute_pso(dev_ptr, rs_pso_view);

    unsafe {
        (cvt.set_descriptor_heaps)(cl, 2, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs_cmd_smp);
        (cvt.set_compute_root_descriptor_table)(cl, 1, heap_gpu_handle(smp_heap, 0));
        (cvt.set_pipeline_state)(cl, pso_view);
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("FlushComputeRoot")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("descriptor table does not match the signature")
    );

    // 2. PSO table count exceeds heap bounds: 8-slot heap, start=4, cmd binds 4, PSO expects 6.
    let rs_pso_oob = create_root_sig(
        dev_ptr,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 6)],
            },
        ],
    );
    let pso_oob = create_compute_pso(dev_ptr, rs_pso_oob);

    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 2, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs_pso_view);
        (cvt.set_compute_root_descriptor_table)(cl, 1, heap_gpu_handle(view_heap, 4));
        (cvt.set_pipeline_state)(cl, pso_oob);
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("FlushComputeRoot")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("descriptor table does not match the signature")
    );

    // 3. Parameter kind mismatch: cmd binds Table at param 1, PSO declares Constants at param 1.
    let pso_const_params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 4,
        },
    ];
    let host_rs_const = host
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 4,
            },
        ]))
        .expect("host rs with constants at param 1");
    let dummy_spv = [0x0723_0203u32, 0x0001_0500, 0, 1, 0];
    let host_cs_const = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            host_rs_const,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&dummy_spv),
                "main",
            ),
        ))
        .expect("host compute pipeline");
    let pso_const = new_compute_pipeline_with_root_params(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        host_cs_const,
        pso_const_params,
    );

    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 2, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs_pso_view);
        (cvt.set_compute_root_descriptor_table)(cl, 1, heap_gpu_handle(view_heap, 0));
        (cvt.set_pipeline_state)(cl, pso_const.as_void_ptr());
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("FlushComputeRoot")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("root parameter kind mismatch")
    );

    drop(pso_const);
    host.destroy_root_signature(host_rs_const);
    unsafe {
        assert_eq!(com_release(pso_oob), 0);
        assert_eq!(com_release(rs_pso_oob), 0);
        assert_eq!(com_release(pso_view), 0);
        assert_eq!(com_release(rs_pso_view), 0);
        assert_eq!(com_release(rs_cmd_smp), 0);
        assert_eq!(com_release(smp_heap), 0);
        assert_eq!(com_release(view_heap), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

// =========================================================================
// Section C: Close() first-error op attribution & GpuError classification
// =========================================================================

#[test]
fn close_attributes_first_recording_error_op_and_resets_cleanly() {
    let host = Arc::new(GantryStrictTestHost::new(false, false));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let (alloc, cl) = create_allocator_and_list(dev_ptr);

    let tex_a = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_NONE,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let tex_b = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_NONE,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let buf_a = create_committed_resource(
        dev_ptr,
        &D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let buf_b = create_committed_resource(
        dev_ptr,
        &D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COMMON,
    );

    {
        let mut f = host.faults.lock().unwrap();
        f.copy_texture = Some(GpuError::InvalidHandle);
        f.copy_buffer = Some(GpuError::OutOfMemory);
    }

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(tex_b, 0);
    let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(tex_a, 0);
    unsafe {
        // First failure: CopyTextureRegion -> InvalidHandle.
        (cvt.copy_texture_region)(cl, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        // Second failure: CopyBufferRegion -> OutOfMemory (must NOT overwrite first error).
        (cvt.copy_buffer_region)(cl, buf_b, 0, buf_a, 0, 64);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("CopyTextureRegion")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("invalid_handle")
    );

    // Clear faults and Reset: both error and first-op must clear cleanly.
    *host.faults.lock().unwrap() = Faults::default();
    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_reason(), None);
    unsafe {
        (cvt.copy_buffer_region)(cl, buf_b, 0, buf_a, 0, 64);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);

    unsafe {
        assert_eq!(com_release(tex_a), 0);
        assert_eq!(com_release(tex_b), 0);
        assert_eq!(com_release(buf_a), 0);
        assert_eq!(com_release(buf_b), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}

/// Record one command (a UAV barrier on nothing), so that the list takes its host list.
fn open_host_list(list: *mut c_void) {
    let barrier = nyxia_d3d12::types::D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
    // SAFETY: A live command list and one valid barrier.
    unsafe {
        let vtbl = (*list.cast::<ID3D12GraphicsCommandList>()).vtbl;
        ((*vtbl).resource_barrier)(list, 1, &barrier);
    }
}

#[test]
fn close_attributes_end_command_list_and_recording_op_labels() {
    let host = Arc::new(GantryStrictTestHost::new(false, false));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let (alloc, cl) = create_allocator_and_list(dev_ptr);
    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };

    // 1. EndCommandList failures with Timeout, SurfaceLost, and OutOfDate.
    for (err, expected_reason) in [
        (GpuError::Timeout, "timeout"),
        (GpuError::SurfaceLost, "surface_lost"),
        (GpuError::OutOfDate, "out_of_date"),
    ] {
        // A list with no command has no host list to end.
        open_host_list(cl);
        host.faults.lock().unwrap().end_command_list = Some(err);
        assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
        assert_eq!(
            cmdlist_obj(cl).state.last_recorded_error_op(),
            Some("EndCommandList")
        );
        assert_eq!(
            cmdlist_obj(cl).state.last_recorded_error_reason(),
            Some(expected_reason)
        );
        host.faults.lock().unwrap().end_command_list = None;
        assert_eq!(
            unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
            S_OK
        );
    }

    // 2. SetPipelineState (compute bind) failure.
    let cs_rs = create_root_sig(
        dev_ptr,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
    );
    let cs_pso = create_compute_pso(dev_ptr, cs_rs);
    open_host_list(cl);
    host.faults.lock().unwrap().bind_compute = Some(GpuError::InvalidHandle);
    unsafe {
        (cvt.set_pipeline_state)(cl, cs_pso);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("SetPipelineState")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("invalid_handle")
    );

    // 2b. The same bind set before the list has a host list: it fails when the first dispatch
    // takes one, and Close still reports it.
    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    unsafe {
        (cvt.set_pipeline_state)(cl, cs_pso);
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("SetPipelineState")
    );

    // 3. Dispatch failure.
    host.faults.lock().unwrap().bind_compute = None;
    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    host.faults.lock().unwrap().dispatch = Some(GpuError::OutOfMemory);
    unsafe {
        (cvt.set_pipeline_state)(cl, cs_pso);
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("Dispatch")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("out_of_memory")
    );
    host.faults.lock().unwrap().dispatch = None;

    // 4. ClearRenderTargetView and ClearDepthStencilView failures.
    let rt_tex = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let ds_tex = create_committed_resource(
        dev_ptr,
        &tex2d_desc(
            DXGI_FORMAT_D32_FLOAT,
            16,
            16,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    let dsv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false);
    let rtv_cpu = heap_cpu_handle(rtv_heap, 0);
    let dsv_cpu = heap_cpu_handle(dsv_heap, 0);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D32_FLOAT,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt_tex, &rtv_desc, rtv_cpu);
        (dvt.create_depth_stencil_view)(dev_ptr, ds_tex, &dsv_desc, dsv_cpu);
    }

    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    host.faults.lock().unwrap().clear_rtv = Some(GpuError::InvalidHandle);
    let color = [0.0f32; 4];
    unsafe {
        (cvt.clear_render_target_view)(cl, rtv_cpu, &color, 0, std::ptr::null());
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("ClearRenderTargetView")
    );
    host.faults.lock().unwrap().clear_rtv = None;

    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    host.faults.lock().unwrap().clear_dsv = Some(GpuError::InvalidHandle);
    unsafe {
        (cvt.clear_depth_stencil_view)(
            cl,
            dsv_cpu,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("ClearDepthStencilView")
    );
    host.faults.lock().unwrap().clear_dsv = None;

    // 5. ResourceBarrier failure.
    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    host.faults.lock().unwrap().barriers = Some(GpuError::InvalidHandle);
    let barrier = D3D12_RESOURCE_BARRIER::transition(
        rt_tex,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        (cvt.resource_barrier)(cl, 1, &barrier);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("ResourceBarrier")
    );
    host.faults.lock().unwrap().barriers = None;

    // 6. DrawInstanced failure.
    let gfx_rs = create_root_sig(
        dev_ptr,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
    );
    let mut gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        root_signature: gfx_rs,
        vs: bytecode(TRI_VS_DXIL),
        ps: bytecode(TRI_PS_DXIL),
        blend_state: D3D12_BLEND_DESC::default(),
        sample_mask: u32::MAX,
        rasterizer_state: D3D12_RASTERIZER_DESC::default(),
        depth_stencil_state: D3D12_DEPTH_STENCIL_DESC::default(),
        input_layout: D3D12_INPUT_LAYOUT_DESC {
            input_element_descs: std::ptr::null(),
            num_elements: 0,
        },
        primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        num_render_targets: 1,
        rtv_formats: [0; 8],
        dsv_format: 0,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        node_mask: 0,
        flags: 0,
    };
    gfx_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut gfx_pso: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_graphics_pipeline_state)(
                dev_ptr,
                &gfx_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut gfx_pso,
            )
        },
        S_OK
    );

    assert_eq!(
        unsafe { (cvt.reset)(cl, alloc, std::ptr::null_mut()) },
        S_OK
    );
    host.faults.lock().unwrap().draw = Some(GpuError::DeviceLost);
    unsafe {
        (cvt.set_pipeline_state)(cl, gfx_pso);
        (cvt.ia_set_primitive_topology)(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cvt.om_set_render_targets)(cl, 1, &rtv_cpu, 0, std::ptr::null());
        (cvt.draw_instanced)(cl, 3, 1, 0, 0);
    }
    assert_eq!(unsafe { (cvt.close)(cl) }, E_FAIL);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("DrawInstanced")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("device_lost")
    );

    unsafe {
        assert_eq!(com_release(gfx_pso), 0);
        assert_eq!(com_release(gfx_rs), 0);
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(dsv_heap), 0);
        assert_eq!(com_release(rt_tex), 0);
        assert_eq!(com_release(ds_tex), 0);
        assert_eq!(com_release(cs_pso), 0);
        assert_eq!(com_release(cs_rs), 0);
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
    }
}
