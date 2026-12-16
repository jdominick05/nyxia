//! `ID3D12GraphicsCommandList` COM object with lazy Vulkan 1.3 dynamic render pass scoping.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, ColorAttachment, CommandListKind,
    DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, Extent3,
    IndexBufferView, LoadOp, Offset3, RenderPassDesc, RootConstants, RootDescriptor, ScissorRect,
    StoreOp, TextureCopy, TextureSubresource, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::resource::{ResourceState, SubresourceRange};
use gantry_host_api::{BufferId, CommandListId, GpuResult, HostGpu, TextureViewId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12COMMAND_LIST, IID_ID3D12DEVICE_CHILD, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12OBJECT, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::heap::{CpuDescriptorSlot, DescriptorRegistry, decode_cpu_handle, decode_gpu_handle};
use crate::pipeline::{ID3D12PipelineState, PipelineKind};
use crate::resource::{ID3D12Resource, ResourceHandle};
use crate::root_sig::{ID3D12RootSignature, RootParamMeta};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY, D3D12_BOX, D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL,
    D3D12_CLEAR_FLAGS, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_GPU_VIRTUAL_ADDRESS, D3D12_INDEX_BUFFER_VIEW, D3D12_RECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
    d3d12_state_to_gantry, dxgi_to_format, dxgi_to_index_format,
};

/// Registry of live buffer GPU virtual address ranges for `IASetVertexBuffers`,
/// `IASetIndexBuffer`, and `Set*Root*View` resolution.
#[derive(Default)]
pub struct BufferAddressRegistry {
    entries: RwLock<Vec<(u64, u64, BufferId)>>,
}

impl BufferAddressRegistry {
    /// Register a buffer's `(gpu_address, size, id)`.
    pub fn insert(&self, address: u64, size: u64, id: BufferId) {
        if address != 0 && size != 0 {
            self.entries
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .push((address, size, id));
        }
    }

    /// Resolve a GPU virtual address to `(BufferId, offset, remaining_size)`.
    pub fn resolve(&self, address: u64) -> Option<(BufferId, u64, u64)> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        for &(base, size, id) in guard.iter().rev() {
            if address >= base && address < base.saturating_add(size) {
                let offset = address - base;
                return Some((id, offset, size - offset));
            }
        }
        None
    }
}

/// `ID3D12GraphicsCommandList` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12GraphicsCommandListVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    /// `ID3D12CommandList::GetType`.
    pub get_type: unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE,
    /// `ID3D12GraphicsCommandList::Close`.
    pub close: unsafe extern "win64" fn(*mut c_void) -> HRESULT,
    /// `ID3D12GraphicsCommandList::Reset`.
    pub reset: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT,
    /// `ID3D12GraphicsCommandList::ClearState`.
    pub clear_state: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    /// `ID3D12GraphicsCommandList::DrawInstanced`.
    pub draw_instanced: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32),
    /// `ID3D12GraphicsCommandList::DrawIndexedInstanced`.
    pub draw_indexed_instanced: unsafe extern "win64" fn(*mut c_void, u32, u32, u32, i32, u32),
    /// `ID3D12GraphicsCommandList::Dispatch`.
    pub dispatch: unsafe extern "win64" fn(*mut c_void, u32, u32, u32),
    /// `ID3D12GraphicsCommandList::CopyBufferRegion`.
    pub copy_buffer_region:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64),
    /// `ID3D12GraphicsCommandList::CopyTextureRegion`.
    pub copy_texture_region: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_TEXTURE_COPY_LOCATION,
        u32,
        u32,
        u32,
        *const D3D12_TEXTURE_COPY_LOCATION,
        *const D3D12_BOX,
    ),
    /// `ID3D12GraphicsCommandList::CopyResource`.
    pub copy_resource: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void),
    /// `ID3D12GraphicsCommandList::IASetPrimitiveTopology`.
    pub ia_set_primitive_topology: unsafe extern "win64" fn(*mut c_void, D3D_PRIMITIVE_TOPOLOGY),
    /// `ID3D12GraphicsCommandList::RSSetViewports`.
    pub rs_set_viewports: unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_VIEWPORT),
    /// `ID3D12GraphicsCommandList::RSSetScissorRects`.
    pub rs_set_scissor_rects: unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RECT),
    /// `ID3D12GraphicsCommandList::OMSetBlendFactor`.
    pub om_set_blend_factor: unsafe extern "win64" fn(*mut c_void, *const [f32; 4]),
    /// `ID3D12GraphicsCommandList::OMSetStencilRef`.
    pub om_set_stencil_ref: unsafe extern "win64" fn(*mut c_void, u32),
    /// `ID3D12GraphicsCommandList::SetPipelineState`.
    pub set_pipeline_state: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    /// `ID3D12GraphicsCommandList::ResourceBarrier`.
    pub resource_barrier: unsafe extern "win64" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER),
    /// `ID3D12GraphicsCommandList::SetDescriptorHeaps`.
    pub set_descriptor_heaps: unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void),
    /// `ID3D12GraphicsCommandList::SetComputeRootSignature`.
    pub set_compute_root_signature: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootSignature`.
    pub set_graphics_root_signature: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    /// `ID3D12GraphicsCommandList::SetComputeRootDescriptorTable`.
    pub set_compute_root_descriptor_table:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable`.
    pub set_graphics_root_descriptor_table:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstant`.
    pub set_compute_root_32bit_constant: unsafe extern "win64" fn(*mut c_void, u32, u32, u32),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant`.
    pub set_graphics_root_32bit_constant: unsafe extern "win64" fn(*mut c_void, u32, u32, u32),
    /// `ID3D12GraphicsCommandList::SetComputeRoot32BitConstants`.
    pub set_compute_root_32bit_constants:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32),
    /// `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants`.
    pub set_graphics_root_32bit_constants:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void, u32),
    /// `ID3D12GraphicsCommandList::SetComputeRootConstantBufferView`.
    pub set_compute_root_constant_buffer_view:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView`.
    pub set_graphics_root_constant_buffer_view:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12GraphicsCommandList::SetComputeRootShaderResourceView`.
    pub set_compute_root_shader_resource_view:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView`.
    pub set_graphics_root_shader_resource_view:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView`.
    pub set_compute_root_unordered_access_view:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView`.
    pub set_graphics_root_unordered_access_view:
        unsafe extern "win64" fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS),
    /// `ID3D12GraphicsCommandList::IASetIndexBuffer`.
    pub ia_set_index_buffer: unsafe extern "win64" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW),
    /// `ID3D12GraphicsCommandList::IASetVertexBuffers`.
    pub ia_set_vertex_buffers:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW),
    /// `ID3D12GraphicsCommandList::OMSetRenderTargets`.
    pub om_set_render_targets: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const D3D12_CPU_DESCRIPTOR_HANDLE,
        i32,
        *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12GraphicsCommandList::ClearDepthStencilView`.
    pub clear_depth_stencil_view: unsafe extern "win64" fn(
        *mut c_void,
        D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_CLEAR_FLAGS,
        f32,
        u8,
        u32,
        *const D3D12_RECT,
    ),
    /// `ID3D12GraphicsCommandList::ClearRenderTargetView`.
    pub clear_render_target_view: unsafe extern "win64" fn(
        *mut c_void,
        D3D12_CPU_DESCRIPTOR_HANDLE,
        *const [f32; 4],
        u32,
        *const D3D12_RECT,
    ),
}

struct Segment {
    id: CommandListId,
    kind: CommandListKind,
    ended: bool,
}

struct Recording {
    list_type: D3D12_COMMAND_LIST_TYPE,
    segments: Vec<Segment>,
    closed: bool,
    in_pass: bool,
    bound_rtvs: Vec<TextureViewId>,
    bound_dsv: Option<TextureViewId>,
    compute_root_params: Vec<RootParamMeta>,
    graphics_root_params: Vec<RootParamMeta>,
    root_constants_shadow: HashMap<u32, Vec<u32>>,
    viewports: Vec<Viewport>,
    scissors: Vec<ScissorRect>,
    last_error: Option<gantry_host_api::GpuError>,
}

impl Recording {
    fn active_segment(&self) -> Option<&Segment> {
        self.segments.last()
    }

    fn record_err(&mut self, res: GpuResult<()>) {
        if let Err(e) = res {
            if self.last_error.is_none() {
                self.last_error = Some(e);
            }
        }
    }

    fn ensure_segment_kind(
        &mut self,
        host: &dyn HostGpu,
        wanted: CommandListKind,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        if let Some(seg) = self.segments.last() {
            if seg.kind == wanted && !seg.ended {
                return Some(seg.id);
            }
        }
        // End current pass and current segment if switching kind on a DIRECT list.
        if self.in_pass {
            if let Some(seg) = self.segments.last() {
                let r = host.end_render_pass(seg.id);
                self.record_err(r);
            }
            self.in_pass = false;
        }
        if let Some(seg) = self.segments.last_mut() {
            if !seg.ended {
                let seg_id = seg.id;
                seg.ended = true;
                let r = host.end_command_list(seg_id);
                self.record_err(r);
            }
        }
        match host.create_command_list(wanted) {
            Ok(id) => {
                if let Err(e) = host.begin_command_list(id) {
                    self.record_err(Err(e));
                    host.destroy_command_list(id);
                    return None;
                }
                self.segments.push(Segment {
                    id,
                    kind: wanted,
                    ended: false,
                });
                Some(id)
            }
            Err(e) => {
                self.record_err(Err(e));
                None
            }
        }
    }

    fn end_pass_if_active(&mut self, host: &dyn HostGpu) {
        if self.in_pass {
            if let Some(seg) = self.active_segment() {
                let r = host.end_render_pass(seg.id);
                self.record_err(r);
            }
            self.in_pass = false;
        }
    }

    fn ensure_pass_open(&mut self, host: &dyn HostGpu) -> Option<CommandListId> {
        let cmd = self.active_segment()?.id;
        if !self.in_pass {
            if self.bound_rtvs.is_empty() && self.bound_dsv.is_none() {
                return Some(cmd);
            }
            let colors: Vec<ColorAttachment> = self
                .bound_rtvs
                .iter()
                .map(|&v| ColorAttachment::load(v))
                .collect();
            let depth = self.bound_dsv.map(|v| DepthAttachment {
                view: v,
                depth_load: LoadOp::Load,
                depth_store: StoreOp::Store,
                stencil_load: LoadOp::Load,
                stencil_store: StoreOp::Store,
                clear_depth: 0.0,
                clear_stencil: 0,
                read_only: false,
                stencil_read_only: None,
            });
            let mut desc = RenderPassDesc::color(&colors);
            if let Some(d) = depth {
                desc = desc.with_depth(d);
            }
            if let Err(e) = host.begin_render_pass(cmd, &desc) {
                self.record_err(Err(e));
                return None;
            }
            self.in_pass = true;
            // Re-apply dynamic viewport/scissor state inside the newly opened render pass.
            if !self.viewports.is_empty() {
                let r = host.set_viewports(cmd, &self.viewports);
                self.record_err(r);
            }
            if !self.scissors.is_empty() {
                let r = host.set_scissors(cmd, &self.scissors);
                self.record_err(r);
            }
        }
        Some(cmd)
    }
}

/// Inner state of `ID3D12GraphicsCommandList`.
pub struct CommandListState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Descriptor registry.
    pub descriptors: Arc<DescriptorRegistry>,
    /// Buffer VA registry.
    pub buffer_addrs: Arc<BufferAddressRegistry>,
    recording: Mutex<Recording>,
}

impl CommandListState {
    /// Collect closed [`CommandListId`] segments for `ExecuteCommandLists`.
    pub fn collect_closed_segments(&self) -> Option<Vec<CommandListId>> {
        let guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            return None;
        }
        Some(guard.segments.iter().map(|s| s.id).collect())
    }
}

impl Drop for CommandListState {
    fn drop(&mut self) {
        let mut guard = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        for seg in guard.segments.drain(..) {
            self.host.destroy_command_list(seg.id);
        }
    }
}

impl ComImpl for CommandListState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12COMMAND_LIST,
        IID_ID3D12GRAPHICS_COMMAND_LIST,
    ];
}

/// `ID3D12GraphicsCommandList` COM object type.
pub type ID3D12GraphicsCommandList = ComObject<ID3D12GraphicsCommandListVtbl, CommandListState>;

static CMDLIST_VTBL: ID3D12GraphicsCommandListVtbl = ID3D12GraphicsCommandListVtbl {
    unknown: unknown_vtbl::<ID3D12GraphicsCommandListVtbl, CommandListState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_type: cmd_get_type,
    close: cmd_close,
    reset: cmd_reset,
    clear_state: cmd_clear_state,
    draw_instanced: cmd_draw_instanced,
    draw_indexed_instanced: cmd_draw_indexed_instanced,
    dispatch: cmd_dispatch,
    copy_buffer_region: cmd_copy_buffer_region,
    copy_texture_region: cmd_copy_texture_region,
    copy_resource: cmd_copy_resource,
    ia_set_primitive_topology: cmd_ia_set_primitive_topology,
    rs_set_viewports: cmd_rs_set_viewports,
    rs_set_scissor_rects: cmd_rs_set_scissor_rects,
    om_set_blend_factor: cmd_om_set_blend_factor,
    om_set_stencil_ref: cmd_om_set_stencil_ref,
    set_pipeline_state: cmd_set_pipeline_state,
    resource_barrier: cmd_resource_barrier,
    set_descriptor_heaps: cmd_set_descriptor_heaps,
    set_compute_root_signature: cmd_set_compute_root_signature,
    set_graphics_root_signature: cmd_set_graphics_root_signature,
    set_compute_root_descriptor_table: cmd_set_compute_root_descriptor_table,
    set_graphics_root_descriptor_table: cmd_set_graphics_root_descriptor_table,
    set_compute_root_32bit_constant: cmd_set_compute_root_32bit_constant,
    set_graphics_root_32bit_constant: cmd_set_graphics_root_32bit_constant,
    set_compute_root_32bit_constants: cmd_set_compute_root_32bit_constants,
    set_graphics_root_32bit_constants: cmd_set_graphics_root_32bit_constants,
    set_compute_root_constant_buffer_view: cmd_set_compute_root_constant_buffer_view,
    set_graphics_root_constant_buffer_view: cmd_set_graphics_root_constant_buffer_view,
    set_compute_root_shader_resource_view: cmd_set_compute_root_shader_resource_view,
    set_graphics_root_shader_resource_view: cmd_set_graphics_root_shader_resource_view,
    set_compute_root_unordered_access_view: cmd_set_compute_root_unordered_access_view,
    set_graphics_root_unordered_access_view: cmd_set_graphics_root_unordered_access_view,
    ia_set_index_buffer: cmd_ia_set_index_buffer,
    ia_set_vertex_buffers: cmd_ia_set_vertex_buffers,
    om_set_render_targets: cmd_om_set_render_targets,
    clear_depth_stencil_view: cmd_clear_depth_stencil_view,
    clear_render_target_view: cmd_clear_render_target_view,
};

fn default_kind_for_type(ty: D3D12_COMMAND_LIST_TYPE) -> CommandListKind {
    match ty {
        D3D12_COMMAND_LIST_TYPE_COMPUTE => CommandListKind::Compute,
        D3D12_COMMAND_LIST_TYPE_COPY => CommandListKind::Copy,
        _ => CommandListKind::Graphics,
    }
}

/// Create a new `ID3D12GraphicsCommandList` COM object in the recording state.
pub fn new_command_list(
    host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    list_type: D3D12_COMMAND_LIST_TYPE,
    initial_pso: *mut c_void,
) -> GpuResult<ComPtr<ID3D12GraphicsCommandList>> {
    let kind = default_kind_for_type(list_type);
    let id = host.create_command_list(kind)?;
    if let Err(e) = host.begin_command_list(id) {
        host.destroy_command_list(id);
        return Err(e);
    }
    let rec = Recording {
        list_type,
        segments: vec![Segment {
            id,
            kind,
            ended: false,
        }],
        closed: false,
        in_pass: false,
        bound_rtvs: Vec::new(),
        bound_dsv: None,
        compute_root_params: Vec::new(),
        graphics_root_params: Vec::new(),
        root_constants_shadow: HashMap::new(),
        viewports: Vec::new(),
        scissors: Vec::new(),
        last_error: None,
    };
    let ptr = ComObject::new(
        &CMDLIST_VTBL,
        CommandListState {
            host,
            descriptors,
            buffer_addrs,
            recording: Mutex::new(rec),
        },
    );
    if !initial_pso.is_null() {
        // SAFETY: Caller passed a valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(ptr.as_void_ptr(), initial_pso) };
    }
    Ok(ptr)
}

unsafe extern "win64" fn cmd_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return 0;
    };
    obj.state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .list_type
}

unsafe extern "win64" fn cmd_close(this: *mut c_void) -> HRESULT {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        return E_INVALIDARG;
    }
    rec.end_pass_if_active(&*obj.state.host);
    if let Some(seg) = rec.segments.last_mut() {
        if !seg.ended {
            let r = obj.state.host.end_command_list(seg.id);
            seg.ended = true;
            rec.record_err(r);
        }
    }
    rec.closed = true;
    if rec.last_error.is_some() {
        E_FAIL
    } else {
        S_OK
    }
}

unsafe extern "win64" fn cmd_reset(
    this: *mut c_void,
    _allocator: *mut c_void,
    initial_pso: *mut c_void,
) -> HRESULT {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for seg in rec.segments.drain(1..) {
            obj.state.host.destroy_command_list(seg.id);
        }
        let wanted = default_kind_for_type(rec.list_type);
        let seg_id = if let Some(seg) = rec.segments.first_mut() {
            let _ = obj.state.host.reset_command_list(seg.id);
            seg.ended = false;
            seg.id
        } else {
            let Ok(id) = obj.state.host.create_command_list(wanted) else {
                return E_FAIL;
            };
            rec.segments.push(Segment {
                id,
                kind: wanted,
                ended: false,
            });
            id
        };
        if obj.state.host.begin_command_list(seg_id).is_err() {
            return E_FAIL;
        }
        rec.closed = false;
        rec.in_pass = false;
        rec.bound_rtvs.clear();
        rec.bound_dsv = None;
        rec.compute_root_params.clear();
        rec.graphics_root_params.clear();
        rec.root_constants_shadow.clear();
        rec.viewports.clear();
        rec.scissors.clear();
        rec.last_error = None;
    }
    if !initial_pso.is_null() {
        // SAFETY: Valid `ID3D12PipelineState` or null.
        unsafe { cmd_set_pipeline_state(this, initial_pso) };
    }
    S_OK
}

unsafe extern "win64" fn cmd_clear_state(this: *mut c_void, pso: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.end_pass_if_active(&*obj.state.host);
        rec.bound_rtvs.clear();
        rec.bound_dsv = None;
        rec.root_constants_shadow.clear();
    }
    if !pso.is_null() {
        // SAFETY: Valid PSO pointer.
        unsafe { cmd_set_pipeline_state(this, pso) };
    }
}

unsafe extern "win64" fn cmd_draw_instanced(
    this: *mut c_void,
    vertex_count_per_instance: u32,
    instance_count: u32,
    start_vertex_location: u32,
    start_instance_location: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(cmd) = rec.ensure_pass_open(&*obj.state.host) else {
        return;
    };
    let args = DrawArgs {
        vertex_count: vertex_count_per_instance,
        instance_count,
        first_vertex: start_vertex_location,
        first_instance: start_instance_location,
    };
    let r = obj.state.host.draw(cmd, args);
    rec.record_err(r);
}

unsafe extern "win64" fn cmd_draw_indexed_instanced(
    this: *mut c_void,
    index_count_per_instance: u32,
    instance_count: u32,
    start_index_location: u32,
    base_vertex_location: i32,
    start_instance_location: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(cmd) = rec.ensure_pass_open(&*obj.state.host) else {
        return;
    };
    let args = DrawIndexedArgs {
        index_count: index_count_per_instance,
        instance_count,
        first_index: start_index_location,
        base_vertex: base_vertex_location,
        first_instance: start_instance_location,
    };
    let r = obj.state.host.draw_indexed(cmd, args);
    rec.record_err(r);
}

unsafe extern "win64" fn cmd_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Compute) else {
        return;
    };
    let r = obj.state.host.dispatch(cmd, DispatchArgs::new(x, y, z));
    rec.record_err(r);
}

unsafe extern "win64" fn cmd_copy_buffer_region(
    this: *mut c_void,
    dst_resource: *mut c_void,
    dst_offset: u64,
    src_resource: *mut c_void,
    src_offset: u64,
    num_bytes: u64,
) {
    // SAFETY: Valid command list and resource pointers.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst), Some(src)) = (unsafe { ID3D12Resource::from_raw(dst_resource) }, unsafe {
        ID3D12Resource::from_raw(src_resource)
    }) else {
        return;
    };
    let (ResourceHandle::Buffer(dst_buf), ResourceHandle::Buffer(src_buf)) =
        (dst.state.inner.handle, src.state.inner.handle)
    else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;
    let r = obj.state.host.copy_buffer(
        cmd,
        &BufferCopy::new(
            BufferRange::new(src_buf, src_offset, num_bytes),
            dst_buf,
            dst_offset,
        ),
    );
    rec.record_err(r);
}

unsafe extern "win64" fn cmd_copy_texture_region(
    this: *mut c_void,
    dst_loc: *const D3D12_TEXTURE_COPY_LOCATION,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src_loc: *const D3D12_TEXTURE_COPY_LOCATION,
    src_box: *const D3D12_BOX,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if dst_loc.is_null() || src_loc.is_null() {
        return;
    }
    // SAFETY: Checked non-null.
    let dst = unsafe { &*dst_loc };
    // SAFETY: Checked non-null.
    let src = unsafe { &*src_loc };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst_res), Some(src_res)) =
        (unsafe { ID3D12Resource::from_raw(dst.resource) }, unsafe {
            ID3D12Resource::from_raw(src.resource)
        })
    else {
        return;
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;

    let box_extent = if src_box.is_null() {
        None
    } else {
        // SAFETY: Checked non-null.
        let b = unsafe { &*src_box };
        Some(Extent3::new(
            b.right.saturating_sub(b.left),
            b.bottom.saturating_sub(b.top),
            b.back.saturating_sub(b.front).max(1),
        ))
    };
    let src_offset = if src_box.is_null() {
        Offset3::ZERO
    } else {
        // SAFETY: Checked non-null.
        let b = unsafe { &*src_box };
        Offset3::new(b.left, b.top, b.front)
    };

    match (
        dst.ty,
        dst_res.state.inner.handle,
        src.ty,
        src_res.state.inner.handle,
    ) {
        // Texture -> Buffer
        (
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ResourceHandle::Buffer(buf_id),
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
        ) => {
            // SAFETY: `dst.ty == PLACED_FOOTPRINT`.
            let fp = unsafe { dst.u.placed_footprint };
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let slice_pitch = fp.row_pitch.saturating_mul(extent.height);
            let copy = BufferTextureCopy {
                buffer: buf_id,
                buffer_offset: fp.offset,
                row_pitch: fp.row_pitch,
                slice_pitch,
                texture: TextureSubresource::whole(tex_id, format.aspect()).at(src_offset),
                extent,
            };
            let r = obj.state.host.copy_texture_to_buffer(cmd, &copy);
            rec.record_err(r);
        }
        // Buffer -> Texture
        (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ResourceHandle::Buffer(buf_id),
        ) => {
            // SAFETY: `src.ty == PLACED_FOOTPRINT`.
            let fp = unsafe { src.u.placed_footprint };
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let slice_pitch = fp.row_pitch.saturating_mul(extent.height);
            let copy = BufferTextureCopy {
                buffer: buf_id,
                buffer_offset: fp.offset,
                row_pitch: fp.row_pitch,
                slice_pitch,
                texture: TextureSubresource::whole(tex_id, format.aspect())
                    .at(Offset3::new(dst_x, dst_y, dst_z)),
                extent,
            };
            let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
            rec.record_err(r);
        }
        // Texture -> Texture
        (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture {
                id: dst_tex,
                format: dst_fmt,
            },
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture {
                id: src_tex,
                format: src_fmt,
            },
        ) => {
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(
                    src_res.state.inner.desc.width as u32,
                    src_res.state.inner.desc.height,
                    u32::from(src_res.state.inner.desc.depth_or_array_size).max(1),
                )
            });
            let copy = TextureCopy {
                src: TextureSubresource::whole(src_tex, src_fmt.aspect()).at(src_offset),
                dst: TextureSubresource::whole(dst_tex, dst_fmt.aspect())
                    .at(Offset3::new(dst_x, dst_y, dst_z)),
                extent,
            };
            let r = obj.state.host.copy_texture(cmd, &copy);
            rec.record_err(r);
        }
        _ => {}
    }
}

unsafe extern "win64" fn cmd_copy_resource(
    this: *mut c_void,
    dst_resource: *mut c_void,
    src_resource: *mut c_void,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst), Some(src)) = (unsafe { ID3D12Resource::from_raw(dst_resource) }, unsafe {
        ID3D12Resource::from_raw(src_resource)
    }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;
    match (dst.state.inner.handle, src.state.inner.handle) {
        (ResourceHandle::Buffer(dst_buf), ResourceHandle::Buffer(src_buf)) => {
            let size = dst.state.inner.desc.width.min(src.state.inner.desc.width);
            let r = obj.state.host.copy_buffer(
                cmd,
                &BufferCopy::new(BufferRange::new(src_buf, 0, size), dst_buf, 0),
            );
            rec.record_err(r);
        }
        (
            ResourceHandle::Texture {
                id: dst_tex,
                format: dst_fmt,
            },
            ResourceHandle::Texture {
                id: src_tex,
                format: src_fmt,
            },
        ) => {
            let extent = Extent3::new(
                src.state.inner.desc.width as u32,
                src.state.inner.desc.height,
                u32::from(src.state.inner.desc.depth_or_array_size).max(1),
            );
            let r = obj.state.host.copy_texture(
                cmd,
                &TextureCopy {
                    src: TextureSubresource::whole(src_tex, src_fmt.aspect()),
                    dst: TextureSubresource::whole(dst_tex, dst_fmt.aspect()),
                    extent,
                },
            );
            rec.record_err(r);
        }
        _ => {}
    }
}

unsafe extern "win64" fn cmd_ia_set_primitive_topology(
    _this: *mut c_void,
    _topology: D3D_PRIMITIVE_TOPOLOGY,
) {
    // Topology is baked into the graphics pipeline state in Gantry.
}

unsafe extern "win64" fn cmd_rs_set_viewports(
    this: *mut c_void,
    num_viewports: u32,
    viewports: *const D3D12_VIEWPORT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_viewports == 0 || viewports.is_null() {
        return;
    }
    // SAFETY: Caller passes `num_viewports` valid `D3D12_VIEWPORT` structs.
    let slice = unsafe { std::slice::from_raw_parts(viewports, num_viewports as usize) };
    let mapped: Vec<Viewport> = slice
        .iter()
        .map(|v| Viewport {
            x: v.top_left_x,
            y: v.top_left_y,
            width: v.width,
            height: v.height,
            min_depth: v.min_depth,
            max_depth: v.max_depth,
        })
        .collect();
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.viewports = mapped.clone();
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_viewports(cmd, &mapped);
            rec.record_err(r);
        }
    }
}

unsafe extern "win64" fn cmd_rs_set_scissor_rects(
    this: *mut c_void,
    num_rects: u32,
    rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_rects == 0 || rects.is_null() {
        return;
    }
    // SAFETY: Caller passes `num_rects` valid `D3D12_RECT` structs.
    let slice = unsafe { std::slice::from_raw_parts(rects, num_rects as usize) };
    let mapped: Vec<ScissorRect> = slice
        .iter()
        .map(|r| ScissorRect {
            x: r.left,
            y: r.top,
            width: r.right.saturating_sub(r.left).max(0) as u32,
            height: r.bottom.saturating_sub(r.top).max(0) as u32,
        })
        .collect();
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.scissors = mapped.clone();
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_scissors(cmd, &mapped);
            rec.record_err(r);
        }
    }
}

unsafe extern "win64" fn cmd_om_set_blend_factor(this: *mut c_void, factor: *const [f32; 4]) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if factor.is_null() {
        return;
    }
    // SAFETY: Checked non-null.
    let f = unsafe { *factor };
    let rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics && obj.state.host.features().blend_factor {
            let _ = obj.state.host.set_blend_factor(seg.id, f);
        }
    }
}

unsafe extern "win64" fn cmd_om_set_stencil_ref(this: *mut c_void, stencil_ref: u32) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics && obj.state.host.features().stencil_reference {
            let _ = obj.state.host.set_stencil_reference(seg.id, stencil_ref);
        }
    }
}

unsafe extern "win64" fn cmd_set_pipeline_state(this: *mut c_void, pso_ptr: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12PipelineState` pointer.
    let Some(pso) = (unsafe { ID3D12PipelineState::from_raw(pso_ptr) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    match pso.state.kind {
        PipelineKind::Compute(id) => {
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Compute) {
                let r = obj.state.host.bind_compute_pipeline(cmd, id);
                rec.record_err(r);
            }
        }
        PipelineKind::Graphics(id) => {
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
            {
                let r = obj.state.host.bind_graphics_pipeline(cmd, id);
                rec.record_err(r);
            }
        }
    }
}

unsafe extern "win64" fn cmd_resource_barrier(
    this: *mut c_void,
    num_barriers: u32,
    barriers: *const D3D12_RESOURCE_BARRIER,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_barriers == 0 || barriers.is_null() {
        return;
    }
    // SAFETY: Caller passes `num_barriers` valid `D3D12_RESOURCE_BARRIER` structs.
    let slice = unsafe { std::slice::from_raw_parts(barriers, num_barriers as usize) };
    let mut translated = Vec::with_capacity(slice.len());

    for b in slice {
        match b.ty {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                // SAFETY: `b.ty == TRANSITION`.
                let t = unsafe { b.u.transition };
                // SAFETY: Valid `ID3D12Resource` pointer.
                let Some(res) = (unsafe { ID3D12Resource::from_raw(t.resource) }) else {
                    continue;
                };
                let before = d3d12_state_to_gantry(t.state_before);
                let after = d3d12_state_to_gantry(t.state_after);
                if before == after {
                    continue;
                }
                match res.state.inner.handle {
                    ResourceHandle::Buffer(buf_id) => {
                        translated.push(Barrier::buffer(buf_id, before, after));
                    }
                    ResourceHandle::Texture { id: tex_id, format } => {
                        let range = SubresourceRange::whole(
                            format.aspect(),
                            u32::from(res.state.inner.desc.mip_levels).max(1),
                            u32::from(res.state.inner.desc.depth_or_array_size).max(1),
                        );
                        translated.push(Barrier::texture(tex_id, range, before, after));
                    }
                }
            }
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: `b.ty == UAV`.
                let u = unsafe { b.u.uav };
                if let Some(res) = unsafe { ID3D12Resource::from_raw(u.resource) } {
                    match res.state.inner.handle {
                        ResourceHandle::Buffer(buf_id) => {
                            translated.push(Barrier::buffer(
                                buf_id,
                                ResourceState::UnorderedAccess,
                                ResourceState::UnorderedAccess,
                            ));
                        }
                        ResourceHandle::Texture { id: tex_id, format } => {
                            let range = SubresourceRange::whole(
                                format.aspect(),
                                u32::from(res.state.inner.desc.mip_levels).max(1),
                                u32::from(res.state.inner.desc.depth_or_array_size).max(1),
                            );
                            translated.push(Barrier::texture(
                                tex_id,
                                range,
                                ResourceState::UnorderedAccess,
                                ResourceState::UnorderedAccess,
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if translated.is_empty() {
        return;
    }

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    if let Some(seg) = rec.active_segment() {
        let cmd = seg.id;
        let r = obj.state.host.barriers(cmd, &translated);
        rec.record_err(r);
    }
}

unsafe extern "win64" fn cmd_set_descriptor_heaps(
    this: *mut c_void,
    num_heaps: u32,
    heaps: *const *mut c_void,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if !obj.state.host.features().descriptor_heap_roots {
        return;
    }
    if num_heaps == 0 || heaps.is_null() {
        let rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(seg) = rec.active_segment() {
            let _ = obj.state.host.set_descriptor_heaps(seg.id, &[]);
        }
        return;
    }
    // SAFETY: Caller passes `num_heaps` valid `ID3D12DescriptorHeap` pointers.
    let slice = unsafe { std::slice::from_raw_parts(heaps, num_heaps as usize) };
    let mut ids = Vec::with_capacity(slice.len());
    for &ptr in slice {
        // SAFETY: Valid `ID3D12DescriptorHeap` pointer.
        if let Some(h) = unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(ptr) } {
            if let Some(host_heap) = h.state.entry.host_heap {
                ids.push(host_heap);
            }
        }
    }
    let rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(seg) = rec.active_segment() {
        let _ = obj.state.host.set_descriptor_heaps(seg.id, &ids);
    }
}

unsafe extern "win64" fn cmd_set_compute_root_signature(this: *mut c_void, root_sig: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_sig) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.compute_root_params = rs.state.parameters.clone();
    rec.root_constants_shadow.clear();
}

unsafe extern "win64" fn cmd_set_graphics_root_signature(this: *mut c_void, root_sig: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_sig) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.graphics_root_params = rs.state.parameters.clone();
    rec.root_constants_shadow.clear();
}

fn record_root_table(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let Some((heap_id, start_slot)) = decode_gpu_handle(base_descriptor) else {
        return;
    };
    let Some(heap) = obj.state.descriptors.get(heap_id) else {
        return;
    };
    let Some(host_heap) = heap.host_heap else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let params = if is_compute {
        &rec.compute_root_params
    } else {
        &rec.graphics_root_params
    };
    let Some(RootParamMeta::Table { ranges, .. }) = params.get(param_index as usize) else {
        return;
    };
    let mut cursor = start_slot;
    let desc_ranges: Vec<DescriptorRange> = ranges
        .iter()
        .map(|r| {
            let dr = DescriptorRange::new(host_heap, cursor, r.count);
            cursor = cursor.saturating_add(r.count);
            dr
        })
        .collect();
    if let Some(seg) = rec.active_segment() {
        let cmd = seg.id;
        let r = obj
            .state
            .host
            .set_descriptor_table(cmd, DescriptorTable::new(param_index, &desc_ranges));
        rec.record_err(r);
    }
}

unsafe extern "win64" fn cmd_set_compute_root_descriptor_table(
    this: *mut c_void,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_table(obj, true, param_index, base_descriptor);
}

unsafe extern "win64" fn cmd_set_graphics_root_descriptor_table(
    this: *mut c_void,
    param_index: u32,
    base_descriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_table(obj, false, param_index, base_descriptor);
}

fn record_root_constants(
    obj: &ID3D12GraphicsCommandList,
    is_compute: bool,
    param_index: u32,
    words: &[u32],
    dest_offset: u32,
) {
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let expected_len = {
        let params = if is_compute {
            &rec.compute_root_params
        } else {
            &rec.graphics_root_params
        };
        match params.get(param_index as usize) {
            Some(RootParamMeta::Constants { dword_count, .. }) => *dword_count as usize,
            _ => dest_offset as usize + words.len(),
        }
    };
    let shadow = rec
        .root_constants_shadow
        .entry(param_index)
        .or_insert_with(|| vec![0u32; expected_len]);
    let needed = dest_offset as usize + words.len();
    if shadow.len() < needed {
        shadow.resize(needed, 0);
    }
    shadow[dest_offset as usize..needed].copy_from_slice(words);
    let data = shadow.clone();
    if let Some(seg) = rec.active_segment() {
        let cmd = seg.id;
        let r = obj
            .state
            .host
            .set_root_constants(cmd, RootConstants::new(param_index, &data));
        rec.record_err(r);
    }
}

unsafe extern "win64" fn cmd_set_compute_root_32bit_constant(
    this: *mut c_void,
    param_index: u32,
    src_data: u32,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(obj, true, param_index, &[src_data], dest_offset);
}

unsafe extern "win64" fn cmd_set_graphics_root_32bit_constant(
    this: *mut c_void,
    param_index: u32,
    src_data: u32,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_constants(obj, false, param_index, &[src_data], dest_offset);
}

unsafe extern "win64" fn cmd_set_compute_root_32bit_constants(
    this: *mut c_void,
    param_index: u32,
    num_32bit_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_32bit_values == 0 || src_data.is_null() {
        return;
    }
    // SAFETY: Caller passes `num_32bit_values` `u32` words.
    let words =
        unsafe { std::slice::from_raw_parts(src_data as *const u32, num_32bit_values as usize) };
    record_root_constants(obj, true, param_index, words, dest_offset);
}

unsafe extern "win64" fn cmd_set_graphics_root_32bit_constants(
    this: *mut c_void,
    param_index: u32,
    num_32bit_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_32bit_values == 0 || src_data.is_null() {
        return;
    }
    // SAFETY: Caller passes `num_32bit_values` `u32` words.
    let words =
        unsafe { std::slice::from_raw_parts(src_data as *const u32, num_32bit_values as usize) };
    record_root_constants(obj, false, param_index, words, dest_offset);
}

fn record_root_descriptor(
    obj: &ID3D12GraphicsCommandList,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    let size = obj
        .state
        .buffer_addrs
        .resolve(gpu_va)
        .map(|(_, _, rem)| rem)
        .unwrap_or(256);
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(seg) = rec.active_segment() {
        let cmd = seg.id;
        let r = obj.state.host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: param_index,
                address: gpu_va,
                size,
            },
        );
        rec.record_err(r);
    }
}

unsafe extern "win64" fn cmd_set_compute_root_constant_buffer_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, param_index, gpu_va);
}

unsafe extern "win64" fn cmd_set_graphics_root_constant_buffer_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, param_index, gpu_va);
}

unsafe extern "win64" fn cmd_set_compute_root_shader_resource_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, param_index, gpu_va);
}

unsafe extern "win64" fn cmd_set_graphics_root_shader_resource_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, param_index, gpu_va);
}

unsafe extern "win64" fn cmd_set_compute_root_unordered_access_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, param_index, gpu_va);
}

unsafe extern "win64" fn cmd_set_graphics_root_unordered_access_view(
    this: *mut c_void,
    param_index: u32,
    gpu_va: D3D12_GPU_VIRTUAL_ADDRESS,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    record_root_descriptor(obj, param_index, gpu_va);
}

unsafe extern "win64" fn cmd_ia_set_index_buffer(
    this: *mut c_void,
    view: *const D3D12_INDEX_BUFFER_VIEW,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if view.is_null() {
        return;
    }
    // SAFETY: Checked non-null.
    let v = unsafe { *view };
    let Some((buffer, offset, _)) = obj.state.buffer_addrs.resolve(v.buffer_location) else {
        return;
    };
    let Some(format) = dxgi_to_index_format(v.format) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_index_buffer(
                cmd,
                IndexBufferView {
                    buffer,
                    offset,
                    size: u64::from(v.size_in_bytes),
                    format,
                },
            );
            rec.record_err(r);
        }
    }
}

unsafe extern "win64" fn cmd_ia_set_vertex_buffers(
    this: *mut c_void,
    start_slot: u32,
    num_views: u32,
    views: *const D3D12_VERTEX_BUFFER_VIEW,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_views == 0 || views.is_null() {
        return;
    }
    // SAFETY: Caller passes `num_views` valid `D3D12_VERTEX_BUFFER_VIEW` structs.
    let slice = unsafe { std::slice::from_raw_parts(views, num_views as usize) };
    let mut mapped = Vec::with_capacity(slice.len());
    for v in slice {
        let Some((buffer, offset, _)) = obj.state.buffer_addrs.resolve(v.buffer_location) else {
            return;
        };
        mapped.push(VertexBufferView {
            buffer,
            offset,
            stride: v.stride_in_bytes,
            size: u64::from(v.size_in_bytes),
        });
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(seg) = rec.active_segment() {
        if seg.kind == CommandListKind::Graphics {
            let cmd = seg.id;
            let r = obj.state.host.set_vertex_buffers(cmd, start_slot, &mapped);
            rec.record_err(r);
        }
    }
}

unsafe extern "win64" fn cmd_om_set_render_targets(
    this: *mut c_void,
    num_rtvs: u32,
    rtv_descriptors: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    rts_single_handle_to_descriptor_range: i32,
    dsv_descriptor: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rtvs = Vec::with_capacity(num_rtvs as usize);
    if num_rtvs > 0 && !rtv_descriptors.is_null() {
        if rts_single_handle_to_descriptor_range != 0 {
            // SAFETY: Single contiguous descriptor handle.
            let base = unsafe { *rtv_descriptors };
            if let Some((heap_id, start_slot)) = decode_cpu_handle(base) {
                if let Some(heap) = obj.state.descriptors.get(heap_id) {
                    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
                    for i in 0..num_rtvs {
                        if let Some(CpuDescriptorSlot::Rtv { view, .. }) =
                            slots.get((start_slot + i) as usize)
                        {
                            rtvs.push(*view);
                        }
                    }
                }
            }
        } else {
            // SAFETY: Array of `num_rtvs` handles.
            let slice = unsafe { std::slice::from_raw_parts(rtv_descriptors, num_rtvs as usize) };
            for &h in slice {
                if let Some((heap_id, slot)) = decode_cpu_handle(h) {
                    if let Some(heap) = obj.state.descriptors.get(heap_id) {
                        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
                        if let Some(CpuDescriptorSlot::Rtv { view, .. }) = slots.get(slot as usize)
                        {
                            rtvs.push(*view);
                        }
                    }
                }
            }
        }
    }

    let dsv = if dsv_descriptor.is_null() {
        None
    } else {
        // SAFETY: Checked non-null.
        let h = unsafe { *dsv_descriptor };
        decode_cpu_handle(h).and_then(|(heap_id, slot)| {
            let heap = obj.state.descriptors.get(heap_id)?;
            let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
            match slots.get(slot as usize) {
                Some(CpuDescriptorSlot::Dsv { view, .. }) => Some(*view),
                _ => None,
            }
        })
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    rec.bound_rtvs = rtvs;
    rec.bound_dsv = dsv;
}

unsafe extern "win64" fn cmd_clear_depth_stencil_view(
    this: *mut c_void,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    clear_flags: D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    _num_rects: u32,
    _rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let Some((heap_id, slot)) = decode_cpu_handle(dsv) else {
        return;
    };
    let Some(heap) = obj.state.descriptors.get(heap_id) else {
        return;
    };
    let view = {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        match slots.get(slot as usize) {
            Some(CpuDescriptorSlot::Dsv { view, .. }) => *view,
            _ => return,
        }
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;
    let clear_d = (clear_flags & D3D12_CLEAR_FLAG_DEPTH) != 0;
    let clear_s = (clear_flags & D3D12_CLEAR_FLAG_STENCIL) != 0;
    if obj.state.host.features().selective_depth_stencil_clears && (clear_d != clear_s) {
        let r = obj.state.host.clear_depth_stencil_planes(
            cmd,
            view,
            clear_d.then_some(depth),
            clear_s.then_some(stencil),
        );
        rec.record_err(r);
    } else {
        let r = obj
            .state
            .host
            .clear_depth_stencil(cmd, view, depth, stencil);
        rec.record_err(r);
    }
}

unsafe extern "win64" fn cmd_clear_render_target_view(
    this: *mut c_void,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    color_rgba: *const [f32; 4],
    _num_rects: u32,
    _rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if color_rgba.is_null() {
        return;
    }
    // SAFETY: Checked non-null.
    let color = unsafe { *color_rgba };
    let Some((heap_id, slot)) = decode_cpu_handle(rtv) else {
        return;
    };
    let Some(heap) = obj.state.descriptors.get(heap_id) else {
        return;
    };
    let view = {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        match slots.get(slot as usize) {
            Some(CpuDescriptorSlot::Rtv { view, .. }) => *view,
            _ => return,
        }
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(seg) = rec.active_segment() else {
        return;
    };
    let cmd = seg.id;
    let r = obj.state.host.clear_render_target(cmd, view, color);
    rec.record_err(r);
}

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_NOTIMPL
}

// Keep `dxgi_to_format` imported/used for future placed footprint overrides.
const _: fn(u32) -> Option<gantry_host_api::resource::Format> = dxgi_to_format;
