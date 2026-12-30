use super::*;

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange, SamplerDesc, SamplerDescEx,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootParameter, RootSignatureDesc,
    RootSignatureDescEx, StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError,
    GraphicsPipelineId, SwapchainId, TextureId, TextureViewId,
};

use crate::com::{E_FAIL, IID_ID3D12ROOT_SIGNATURE, S_OK};
use crate::compute_translation::{
    InlineSamplerRootSigCache, get_or_create_augmented_root_signature_with_force_in,
};
use crate::device::create_device;
use crate::host_handle::DeferredHostHandleReaper;
use crate::root_sig::{
    ID3D12RootSignature, create_root_signature_deserializer,
    create_versioned_root_signature_deserializer, serialize_root_signature_desc,
    serialize_versioned_root_signature_desc,
};
use crate::root_sig_container::decode_root_signature_blob_with_visibilities;
use crate::types::{
    D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
    D3D12_DESCRIPTOR_RANGE1, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE,
    D3D12_ROOT_DESCRIPTOR_TABLE1, D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER,
    D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
    D3D12_ROOT_PARAMETER_UNION, D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_UNION,
    D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAG_NONE,
    D3D12_STATIC_SAMPLER_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum CapturedParam {
    Constants {
        shader_register: u32,
        register_space: u32,
        dword_count: u32,
    },
    Cbv {
        shader_register: u32,
        register_space: u32,
    },
    Srv {
        shader_register: u32,
        register_space: u32,
    },
    Uav {
        shader_register: u32,
        register_space: u32,
    },
    Table {
        shader_register: u32,
        register_space: u32,
        ranges: Vec<TableRange>,
    },
    ResourceHeap,
    SamplerHeap,
}

#[derive(Clone, Debug, PartialEq)]
struct CapturedHostRootSig {
    extended: bool,
    parameters: Vec<CapturedParam>,
    static_samplers: Vec<(u32, u32, SamplerDescEx)>,
}

/// `MockHost` wrapper enforcing Gantry's `vkhost/roots.rs` validation (including
/// `"root register overlap"`, table range checks, and push-constant limits) while
/// capturing the exact host description received.
pub(super) struct OverlapCheckingMockHost {
    inner: MockHost,
    features: Features,
    captured: Mutex<Vec<CapturedHostRootSig>>,
}

impl OverlapCheckingMockHost {
    pub(super) fn new() -> Self {
        Self::with_extended_samplers(false)
    }

    pub(super) fn with_extended_samplers(extended_samplers: bool) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.extended_samplers = extended_samplers;
        Self {
            inner,
            features,
            captured: Mutex::new(Vec::new()),
        }
    }

    fn captured(&self) -> Vec<CapturedHostRootSig> {
        self.captured.lock().unwrap().clone()
    }

    fn last_captured(&self) -> CapturedHostRootSig {
        self.captured
            .lock()
            .unwrap()
            .last()
            .expect("expected at least one captured root signature")
            .clone()
    }

    fn validate_like_vkhost(
        parameters: &[RootParameter<'_>],
        static_samplers: &[(u32, u32)],
    ) -> GpuResult<Vec<CapturedParam>> {
        let mut registers: Vec<(RegClass, u32, u64, u64)> = Vec::new();
        let mut captured = Vec::with_capacity(parameters.len());
        let mut cost = 0u64;
        let mut at = 0u64;

        for parameter in parameters {
            match *parameter {
                RootParameter::Constants {
                    shader_register,
                    register_space,
                    dword_count,
                } => {
                    if dword_count == 0 || u64::from(dword_count) > 64 {
                        return Err(GpuError::InvalidArgument("root constants size"));
                    }
                    let start = u64::from(shader_register);
                    registers.push((RegClass::B, register_space, start, start + 1));
                    cost += u64::from(dword_count);
                    at += u64::from(dword_count);
                    captured.push(CapturedParam::Constants {
                        shader_register,
                        register_space,
                        dword_count,
                    });
                }
                RootParameter::Cbv {
                    shader_register,
                    register_space,
                } => {
                    let start = u64::from(shader_register);
                    registers.push((RegClass::B, register_space, start, start + 1));
                    cost += 2;
                    at = at.next_multiple_of(4) + 4;
                    captured.push(CapturedParam::Cbv {
                        shader_register,
                        register_space,
                    });
                }
                RootParameter::Srv {
                    shader_register,
                    register_space,
                } => {
                    let start = u64::from(shader_register);
                    registers.push((RegClass::T, register_space, start, start + 1));
                    cost += 2;
                    at = at.next_multiple_of(4) + 4;
                    captured.push(CapturedParam::Srv {
                        shader_register,
                        register_space,
                    });
                }
                RootParameter::Uav {
                    shader_register,
                    register_space,
                } => {
                    let start = u64::from(shader_register);
                    registers.push((RegClass::U, register_space, start, start + 1));
                    cost += 2;
                    at = at.next_multiple_of(4) + 4;
                    captured.push(CapturedParam::Uav {
                        shader_register,
                        register_space,
                    });
                }
                RootParameter::Table {
                    shader_register,
                    register_space,
                    ranges,
                } => {
                    if ranges.is_empty() || ranges.iter().any(|r| r.count == 0) {
                        return Err(GpuError::InvalidArgument("empty descriptor table"));
                    }
                    let classes = ranges
                        .iter()
                        .map(|r| {
                            descriptor_kind_class(r.kind)
                                .ok_or(GpuError::Unsupported("descriptor kind"))
                        })
                        .collect::<GpuResult<Vec<_>>>()?;
                    let has_sampler = classes.contains(&RegClass::S);
                    if has_sampler && classes.iter().any(|&c| c != RegClass::S) {
                        return Err(GpuError::Unsupported(
                            "descriptor table mixes samplers and views",
                        ));
                    }
                    let mut next = [0u64; 4];
                    for (range, class) in ranges.iter().zip(classes) {
                        let first = u64::from(shader_register) + next[class as usize];
                        let end = first + u64::from(range.count);
                        if end - 1 > u64::from(u32::MAX) {
                            return Err(GpuError::InvalidArgument("root register range"));
                        }
                        registers.push((class, register_space, first, end));
                        next[class as usize] += u64::from(range.count);
                    }
                    cost += 1;
                    at = at.next_multiple_of(2) + 2 * ranges.len() as u64;
                    captured.push(CapturedParam::Table {
                        shader_register,
                        register_space,
                        ranges: ranges.to_vec(),
                    });
                }
                RootParameter::ResourceHeap => {
                    at = at.next_multiple_of(4) + 4;
                    captured.push(CapturedParam::ResourceHeap);
                }
                RootParameter::SamplerHeap => {
                    at = at.next_multiple_of(4) + 4;
                    captured.push(CapturedParam::SamplerHeap);
                }
                _ => return Err(GpuError::Unsupported("root parameter")),
            }
        }

        RootParameter::check_heap_roots(parameters)?;

        for &(register_space, shader_register) in static_samplers {
            let start = u64::from(shader_register);
            registers.push((RegClass::S, register_space, start, start + 1));
        }

        registers.sort_unstable();
        if registers
            .windows(2)
            .any(|pair| pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 && pair[1].2 < pair[0].3)
        {
            return Err(GpuError::InvalidArgument("root register overlap"));
        }

        if cost > 64 {
            return Err(GpuError::Unsupported("root signature exceeds 64 dwords"));
        }
        if !static_samplers.is_empty() {
            at = at.next_multiple_of(2) + 2;
        }
        if at > 64 {
            return Err(GpuError::Unsupported(
                "root signature exceeds push constants",
            ));
        }

        Ok(captured)
    }
}

impl HostGpu for OverlapCheckingMockHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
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
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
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
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let sampler_regs: Vec<(u32, u32)> = desc
            .static_samplers
            .iter()
            .map(|s| (s.register_space, s.shader_register))
            .collect();
        let params = Self::validate_like_vkhost(desc.parameters, &sampler_regs)?;
        let id = if desc
            .parameters
            .iter()
            .any(|p| matches!(p, RootParameter::ResourceHeap | RootParameter::SamplerHeap))
        {
            self.inner
                .create_root_signature(&RootSignatureDesc::new(&[]))?
        } else {
            self.inner.create_root_signature(desc)?
        };
        let static_samplers = desc
            .static_samplers
            .iter()
            .map(|s| {
                (
                    s.shader_register,
                    s.register_space,
                    SamplerDescEx::from_legacy(&s.desc),
                )
            })
            .collect();
        self.captured.lock().unwrap().push(CapturedHostRootSig {
            extended: false,
            parameters: params,
            static_samplers,
        });
        Ok(id)
    }
    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        if !self.features.extended_samplers {
            return Err(GpuError::Unsupported("extended samplers"));
        }
        let sampler_regs: Vec<(u32, u32)> = desc
            .static_samplers
            .iter()
            .map(|s| (s.register_space, s.shader_register))
            .collect();
        let params = Self::validate_like_vkhost(desc.parameters, &sampler_regs)?;
        let id = self
            .inner
            .create_root_signature(&RootSignatureDesc::new(&[]))?;
        let static_samplers = desc
            .static_samplers
            .iter()
            .map(|s| (s.shader_register, s.register_space, s.desc))
            .collect();
        self.captured.lock().unwrap().push(CapturedHostRootSig {
            extended: true,
            parameters: params,
            static_samplers,
        });
        Ok(id)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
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
        self.inner.set_descriptor_table(list, table)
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
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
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
}

fn reported_signature(uav_first: bool) -> NyrsRootSignature {
    let uav_table = RootParamMeta::Table {
        shader_register: 0,
        register_space: 0,
        ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 13)],
    };
    let srv_table = RootParamMeta::Table {
        shader_register: 0,
        register_space: 0,
        ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 21)],
    };
    let mut parameters = if uav_first {
        vec![uav_table, srv_table]
    } else {
        vec![srv_table, uav_table]
    };
    for reg in 0..4 {
        parameters.push(RootParamMeta::Cbv {
            shader_register: reg,
            register_space: 0,
        });
    }
    NyrsRootSignature {
        parameters,
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    }
}

#[test]
fn uav_and_srv_tables_at_register_zero_succeed_without_mutating_guest_metadata() {
    let host = Arc::new(OverlapCheckingMockHost::new());
    let rs = reported_signature(true);

    // Raw host creation fails with the exact Gantry refusal because both tables map to t0.
    assert_eq!(
        rs.create_on_host(host.as_ref()),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    let id = create_on_host(&rs, host.as_ref()).expect("disambiguated host signature");
    host.destroy_root_signature(id);

    let captured = host.last_captured();
    assert_eq!(captured.parameters.len(), 6);
    assert_eq!(
        captured.parameters[0],
        CapturedParam::Table {
            shader_register: 0,
            register_space: u32::MAX,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 13)],
        }
    );
    assert_eq!(
        captured.parameters[1],
        CapturedParam::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 21)],
        }
    );
    for reg in 0..4u32 {
        assert_eq!(
            captured.parameters[2 + reg as usize],
            CapturedParam::Cbv {
                shader_register: reg,
                register_space: 0,
            }
        );
    }
    assert_eq!(captured.static_samplers.len(), 1);
    assert_eq!(captured.static_samplers[0].0, 0);
    assert_eq!(captured.static_samplers[0].1, 0);

    // End-to-end through ID3D12Device::CreateRootSignature preserves guest registers & digest.
    let orig_bytes = rs.encode();
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            orig_bytes.as_ptr().cast(),
            orig_bytes.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs_ptr.is_null());
    let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    assert_eq!(rs_obj.state.parameters, rs.parameters);
    assert_eq!(rs_obj.state.static_samplers, rs.static_samplers);
    let deser = create_root_signature_deserializer(&orig_bytes).expect("deserializer");
    let desc = unsafe { &*((*deser.vtbl).get_root_signature_desc)(deser.as_void_ptr()) };
    assert_eq!(desc.num_parameters, 6);
    let d0 = unsafe { &*desc.p_parameters };
    let r0 = unsafe { &*d0.u.descriptor_table.p_descriptor_ranges };
    assert_eq!(r0.range_type, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
    assert_eq!(r0.base_shader_register, 0);
    assert_eq!(r0.register_space, 0);
    assert_eq!(r0.num_descriptors, 13);
    unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };
}

#[test]
fn reversed_order_srv_then_uav_tables_succeeds() {
    let host = OverlapCheckingMockHost::new();
    let rs = reported_signature(false);

    assert_eq!(
        rs.create_on_host(&host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    let id = create_on_host(&rs, &host).expect("reversed order disambiguated");
    host.destroy_root_signature(id);

    let captured = host.last_captured();
    assert_eq!(
        captured.parameters[0],
        CapturedParam::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 21)],
        }
    );
    assert_eq!(
        captured.parameters[1],
        CapturedParam::Table {
            shader_register: 0,
            register_space: u32::MAX,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 13)],
        }
    );
}

#[test]
fn multi_range_tables_disambiguate_widened_host_spans() {
    let host = OverlapCheckingMockHost::new();

    // Table 0 claims b0..b2, t0..t4, u0..u3 in space 0 (guest t ends at t4),
    // but coalescing merges all 9 descriptors into t0..t9 on the host, colliding with
    // Table 1 (t4..t8) and Root SRV t6.
    let widened = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ConstantBufferView, 2),
                    TableRange::new(DescriptorKind::ShaderResourceView, 4),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                ],
            },
            RootParamMeta::Table {
                shader_register: 4,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            },
            RootParamMeta::Srv {
                shader_register: 6,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        widened.create_on_host(&host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );
    let id = create_on_host(&widened, &host).expect("widened multi-range table succeeds");
    host.destroy_root_signature(id);
    let cap = host.last_captured();
    assert_eq!(
        cap.parameters[0],
        CapturedParam::Table {
            shader_register: 0,
            register_space: u32::MAX,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 9)],
        }
    );
    assert_eq!(
        cap.parameters[1],
        CapturedParam::Table {
            shader_register: 4,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
        }
    );
    assert_eq!(
        cap.parameters[2],
        CapturedParam::Srv {
            shader_register: 6,
            register_space: 0,
        }
    );

    // Two multi-range tables whose guest ranges are disjoint (`b0..b2, u0..u3` vs
    // `t3..t5, u3..u6`) collide on host (`t0..t5` vs `t3..t8`).
    let two_multi = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ConstantBufferView, 2),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                ],
            },
            RootParamMeta::Table {
                shader_register: 3,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 2),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                ],
            },
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        two_multi.create_on_host(&host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );
    let id = create_on_host(&two_multi, &host).expect("two multi-range tables succeed");
    host.destroy_root_signature(id);

    // Three tables at register 0 space 0 covering UAV, CBV, and SRV all get distinct spaces.
    let three_tables = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let id = create_on_host(&three_tables, &host).expect("three tables succeed");
    host.destroy_root_signature(id);
    let cap = host.last_captured();
    assert_eq!(
        cap.parameters,
        vec![
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX - 1,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            CapturedParam::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
        ]
    );
}

#[test]
fn real_overlaps_are_still_refused() {
    let host = OverlapCheckingMockHost::new();

    // Two SRV tables overlapping on t2..t4.
    let two_srvs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 2,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host(&two_srvs, &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    // SRV table overlapping a root SRV on t2.
    let table_and_root_srv = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            RootParamMeta::Srv {
                shader_register: 2,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host(&table_and_root_srv, &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    // Two UAV tables overlapping on u2..u4.
    let two_uavs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 2,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host(&two_uavs, &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    // A false collision (UAV vs SRV at r0) must not hide a real overlap (SRV at r0 vs r2).
    let mixed_with_real_overlap = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 2,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host(&mixed_with_real_overlap, &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    // Same stage (VERTEX + VERTEX) and ALL + PIXEL overlaps must still be refused.
    let same_stage_vis = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_VERTEX,
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host_with_visibilities(&two_srvs, Some(&same_stage_vis), &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );
    let all_and_pixel_vis = RootSignatureVisibilities {
        params: vec![D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_PIXEL],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host_with_visibilities(&two_srvs, Some(&all_and_pixel_vis), &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    // Non-adjacent stage conflict inside a wider span: t0..t10 (VS), t2..t4 (PS), t5..t8 (VS).
    let nested_conflict = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 10)],
            },
            RootParamMeta::Table {
                shader_register: 2,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            },
            RootParamMeta::Table {
                shader_register: 5,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 3)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let nested_vis = RootSignatureVisibilities {
        params: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_SHADER_VISIBILITY_VERTEX,
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(
        create_on_host_with_visibilities(&nested_conflict, Some(&nested_vis), &host),
        Err(GpuError::InvalidArgument("root register overlap"))
    );
}

#[test]
fn disjoint_shader_visibility_registers_succeed_and_preserve_deserializer() {
    let host = Arc::new(OverlapCheckingMockHost::new());

    // Same t0 table, b0 root CBV, and s0 static sampler declared once for VERTEX and once
    // for PIXEL: legal in D3D12.
    let vs_ranges = [D3D12_DESCRIPTOR_RANGE {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        num_descriptors: 4,
        base_shader_register: 0,
        register_space: 0,
        offset_in_descriptors_from_table_start: 0,
    }];
    let ps_ranges = [D3D12_DESCRIPTOR_RANGE {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        num_descriptors: 4,
        base_shader_register: 0,
        register_space: 0,
        offset_in_descriptors_from_table_start: 0,
    }];
    let params = [
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: vs_ranges.as_ptr(),
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: ps_ranges.as_ptr(),
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    let samplers = [
        D3D12_STATIC_SAMPLER_DESC {
            shader_register: 0,
            register_space: 0,
            shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
            ..D3D12_STATIC_SAMPLER_DESC::default()
        },
        D3D12_STATIC_SAMPLER_DESC {
            shader_register: 0,
            register_space: 0,
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..D3D12_STATIC_SAMPLER_DESC::default()
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params.len() as u32,
        p_parameters: params.as_ptr(),
        num_static_samplers: samplers.len() as u32,
        p_static_samplers: samplers.as_ptr(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let blob = unsafe { serialize_root_signature_desc(&desc) }.expect("serialize v1.0");
    let (decoded, vis) =
        decode_root_signature_blob_with_visibilities(&blob).expect("decode with visibilities");
    assert_eq!(
        vis.params,
        vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ]
    );
    assert_eq!(
        vis.static_samplers,
        vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ]
    );

    // Without visibilities, this is refused as a real overlap.
    assert_eq!(
        create_on_host(&decoded, host.as_ref()),
        Err(GpuError::InvalidArgument("root register overlap"))
    );

    // Through ID3D12Device::CreateRootSignature, the NYRM visibilities are used and it passes.
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            blob.as_ptr().cast(),
            blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    assert_eq!(rs_obj.state.parameters, decoded.parameters);
    assert_eq!(rs_obj.state.static_samplers, decoded.static_samplers);
    let cap = host.last_captured();
    assert_eq!(
        cap.parameters,
        vec![
            CapturedParam::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            CapturedParam::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            CapturedParam::Cbv {
                shader_register: 0,
                register_space: u32::MAX - 1,
            },
        ]
    );
    assert_eq!(cap.static_samplers[0].1, 0);
    assert_eq!(cap.static_samplers[1].1, u32::MAX - 2);
    unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };

    // Versioned v1.1 serialization and deserializer also keep original registers & visibilities.
    let r1 = [D3D12_DESCRIPTOR_RANGE1 {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        num_descriptors: 2,
        base_shader_register: 0,
        register_space: 0,
        flags: 0,
        offset_in_descriptors_from_table_start: 0,
    }];
    let p1 = [
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: r1.as_ptr(),
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    let vdesc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
            desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                num_parameters: p1.len() as u32,
                p_parameters: p1.as_ptr(),
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let vblob = unsafe { serialize_versioned_root_signature_desc(&vdesc) }.expect("v1.1 blob");
    let vdeser = create_versioned_root_signature_deserializer(&vblob).expect("v1.1 deser");
    let unconv =
        unsafe { &*((*vdeser.vtbl).get_unconverted_root_signature_desc)(vdeser.as_void_ptr()) };
    let d11 = unsafe { unconv.u.desc_1_1 };
    let out_params =
        unsafe { std::slice::from_raw_parts(d11.p_parameters, d11.num_parameters as usize) };
    assert_eq!(
        out_params[0].shader_visibility,
        D3D12_SHADER_VISIBILITY_VERTEX
    );
    assert_eq!(
        out_params[1].shader_visibility,
        D3D12_SHADER_VISIBILITY_PIXEL
    );

    // Real overlap through CreateRootSignature returns E_FAIL.
    let bad_params = [
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    let bad_desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: bad_params.len() as u32,
        p_parameters: bad_params.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let bad_blob = unsafe { serialize_root_signature_desc(&bad_desc) }.expect("bad blob");
    let mut bad_ptr: *mut c_void = std::ptr::null_mut();
    let bad_hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            bad_blob.as_ptr().cast(),
            bad_blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut bad_ptr,
        )
    };
    assert_eq!(bad_hr, E_FAIL);
    assert!(bad_ptr.is_null());
}

#[test]
fn non_colliding_signature_reaches_host_identically() {
    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 8)],
            },
            RootParamMeta::Table {
                shader_register: 8,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 2,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 3)],
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 1,
            },
        ],
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    };

    assert!(matches!(prepare_for_host(&rs, None), Cow::Borrowed(_)));

    let direct_host = OverlapCheckingMockHost::new();
    let via_module_host = OverlapCheckingMockHost::new();

    let id_direct = rs.create_on_host(&direct_host).expect("direct");
    let id_via_module = create_on_host(&rs, &via_module_host).expect("via module");
    direct_host.destroy_root_signature(id_direct);
    via_module_host.destroy_root_signature(id_via_module);
    assert_eq!(direct_host.captured(), via_module_host.captured());

    // Same guarantee for augmented signatures with inline static samplers.
    let inline_legacy = [InlineStaticSampler {
        words: [0x0000_0092, 0x00F0_0000, 0x0850_0000, 0],
        is_compare: false,
    }];
    let direct_aug = OverlapCheckingMockHost::new();
    let via_module_aug = OverlapCheckingMockHost::new();
    let id_direct_aug = rs
        .create_augmented_on_host(&direct_aug, &inline_legacy)
        .expect("direct aug");
    let id_via_aug =
        create_augmented_on_host(&rs, &via_module_aug, &inline_legacy).expect("via module aug");
    direct_aug.destroy_root_signature(id_direct_aug);
    via_module_aug.destroy_root_signature(id_via_aug);
    assert_eq!(direct_aug.captured(), via_module_aug.captured());
}

#[test]
fn augmented_va_table_telemetry_and_inline_samplers_work_on_colliding_signatures() {
    let host = Arc::new(OverlapCheckingMockHost::with_extended_samplers(true));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let cache = InlineSamplerRootSigCache::default();

    let base = reported_signature(true);
    let base_id = create_on_host(&base, host.as_ref()).expect("base");
    let (with_va, _) = base.with_appended_va_table_param();
    let (with_va_and_telem, _) = with_va.with_appended_bvh_telemetry_param();
    let inline_min = [InlineStaticSampler {
        words: [1u32 << 29, 0, 0, 0],
        is_compare: false,
    }];

    let (aug_id, aug_owned) = get_or_create_augmented_root_signature_with_force_in(
        &host_dyn,
        &reaper,
        &cache,
        base_id,
        &with_va_and_telem,
        None,
        &inline_min,
        true,
    )
    .expect("augmented RS with VA table, telemetry, and inline sampler succeeds");
    assert!(aug_owned.is_some());
    assert_ne!(aug_id, base_id);

    // The relocated UAV table must avoid the spaces already taken by VA table (u32::MAX)
    // and BVH telemetry (u32::MAX - 1).
    let cap = host.last_captured();
    assert!(cap.extended);
    assert_eq!(cap.parameters.len(), 8);
    assert_eq!(
        cap.parameters[0],
        CapturedParam::Table {
            shader_register: 0,
            register_space: u32::MAX - 2,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 13)],
        }
    );
    assert_eq!(
        cap.parameters[6],
        CapturedParam::Constants {
            shader_register: 0,
            register_space: u32::MAX,
            dword_count: crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS,
        }
    );
    assert_eq!(
        cap.parameters[7],
        CapturedParam::Constants {
            shader_register: 0,
            register_space: u32::MAX - 1,
            dword_count: crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS,
        }
    );
    assert_eq!(cap.static_samplers.len(), 2);
    assert_eq!(cap.static_samplers[0].1, 0);
    assert_eq!(cap.static_samplers[1].1, u32::MAX);

    // Also verify inline samplers alongside visibility-disjoint static samplers.
    let vis_samplers_rs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: vec![
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
            StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            },
        ],
    };
    let vis = RootSignatureVisibilities {
        params: Vec::new(),
        static_samplers: vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ],
    };
    let aug_vis_id = create_augmented_on_host_with_visibilities(
        &vis_samplers_rs,
        Some(&vis),
        host.as_ref(),
        &inline_min,
    )
    .expect("visibility-disjoint static samplers + inline sampler succeeds");
    let vis_cap = host.last_captured();
    assert_eq!(vis_cap.static_samplers.len(), 3);
    assert_eq!(vis_cap.static_samplers[0].1, 0);
    assert_eq!(vis_cap.static_samplers[1].1, u32::MAX);
    assert_eq!(vis_cap.static_samplers[2].1, u32::MAX - 1);

    host.destroy_root_signature(aug_vis_id);
    drop(aug_owned);
    drop(cache);
    host.destroy_root_signature(base_id);
}

#[test]
fn encoded_len_and_invalid_table_errors_stay_exact() {
    let rich = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 2,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ConstantBufferView, 1),
                    TableRange::new(DescriptorKind::ShaderResourceView, 2),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                ],
            },
            RootParamMeta::ResourceHeap,
            RootParamMeta::SamplerHeap,
        ],
        static_samplers: vec![StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc::default(),
        }],
    };
    assert_eq!(encoded_nyrs_byte_len(&rich), rich.encode().len());

    let host = OverlapCheckingMockHost::new();
    for (ranges, expected) in [
        (vec![], GpuError::InvalidArgument("empty descriptor table")),
        (
            vec![TableRange::new(DescriptorKind::ShaderResourceView, 0)],
            GpuError::InvalidArgument("empty descriptor table"),
        ),
        (
            vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 1),
                TableRange::new(DescriptorKind::Sampler, 1),
            ],
            GpuError::Unsupported("descriptor table mixes samplers and views"),
        ),
        (
            vec![
                TableRange::new(DescriptorKind::ShaderResourceView, u32::MAX),
                TableRange::new(DescriptorKind::UnorderedAccessView, 2),
            ],
            GpuError::InvalidArgument("root register range"),
        ),
    ] {
        let invalid = NyrsRootSignature {
            parameters: vec![RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges,
            }],
            static_samplers: Vec::new(),
        };
        assert!(matches!(prepare_for_host(&invalid, None), Cow::Borrowed(_)));
        assert_eq!(create_on_host(&invalid, &host), Err(expected));
    }

    // Non-NYRM plain blob parses to empty visibilities without failing.
    assert_eq!(
        parse_nyrm_visibilities(&rich.encode(), &rich),
        RootSignatureVisibilities::default()
    );

    // Unbounded SRV table at t0 + UAV table at u0 succeeds; overflowing t2..t2+u32::MAX
    // passes through untouched so the host rejects it with "root register range".
    let unbounded_with_uav = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(
                    DescriptorKind::ShaderResourceView,
                    u32::MAX,
                )],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 13)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let unbounded_id =
        create_on_host(&unbounded_with_uav, &host).expect("unbounded t0 SRV + u0 UAV succeeds");
    host.destroy_root_signature(unbounded_id);

    let overflowing = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 2,
                register_space: 0,
                ranges: vec![TableRange::new(
                    DescriptorKind::ShaderResourceView,
                    u32::MAX,
                )],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
            },
        ],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        prepare_for_host(&overflowing, None),
        Cow::Borrowed(_)
    ));
    assert_eq!(
        create_on_host(&overflowing, &host),
        Err(GpuError::InvalidArgument("root register range"))
    );
}

#[test]
fn dxbc_rts0_visibility_and_augmented_owner_propagation_succeed() {
    // Minimal DXBC container with one RTS0 v1.0 part declaring two root CBVs at b0 space0:
    // param 0 visible to VERTEX, param 1 visible to PIXEL.
    let mut rts0 = Vec::new();
    rts0.extend_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_0.to_le_bytes());
    rts0.extend_from_slice(&2u32.to_le_bytes()); // num_parameters
    rts0.extend_from_slice(&24u32.to_le_bytes()); // parameters_offset
    rts0.extend_from_slice(&0u32.to_le_bytes()); // num_static_samplers
    rts0.extend_from_slice(&64u32.to_le_bytes()); // static_samplers_offset
    rts0.extend_from_slice(&D3D12_ROOT_SIGNATURE_FLAG_NONE.to_le_bytes());
    // Param 0 header (12 bytes): CBV, VERTEX, payload at offset 48.
    rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_CBV.to_le_bytes());
    rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_VERTEX.to_le_bytes());
    rts0.extend_from_slice(&48u32.to_le_bytes());
    // Param 1 header (12 bytes): CBV, PIXEL, payload at offset 56.
    rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_CBV.to_le_bytes());
    rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_PIXEL.to_le_bytes());
    rts0.extend_from_slice(&56u32.to_le_bytes());
    // Payloads (8 bytes each): b0 space0, b0 space0.
    rts0.extend_from_slice(&0u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(rts0.len(), 64);

    let total_size = (32 + 4 + 8 + rts0.len()) as u32;
    let mut dxbc = Vec::with_capacity(total_size as usize);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u16.to_le_bytes());
    dxbc.extend_from_slice(&0u16.to_le_bytes());
    dxbc.extend_from_slice(&total_size.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // part_count
    dxbc.extend_from_slice(&36u32.to_le_bytes()); // part 0 offset
    dxbc.extend_from_slice(b"RTS0");
    dxbc.extend_from_slice(&(rts0.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&rts0);

    let (decoded, vis) = decode_root_signature_blob_with_visibilities(&dxbc)
        .expect("decode DXBC+RTS0 with visibilities");
    assert_eq!(
        vis.params,
        vec![
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_SHADER_VISIBILITY_PIXEL,
        ]
    );

    let host = Arc::new(OverlapCheckingMockHost::with_extended_samplers(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            dxbc.as_ptr().cast(),
            dxbc.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs_ptr.is_null());

    let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    let base_id = rs_obj.state.id;
    assert_eq!(rs_obj.state.parameters, decoded.parameters);

    let owner = dev
        .state
        .root_sig_owners
        .lock()
        .unwrap()
        .get(&base_id)
        .and_then(std::sync::Weak::upgrade)
        .expect("base root signature owner registered");
    assert_eq!(owner.visibilities(), Some(&vis));

    // Propagating `owner.visibilities()` into an augmented root signature (VA table +
    // inline sampler) succeeds on the overlap-checking host.
    let (with_va, _) = decoded.with_appended_va_table_param();
    let inline_min = [InlineStaticSampler {
        words: [1u32 << 29, 0, 0, 0],
        is_compare: false,
    }];
    let (aug_id, aug_owned) = get_or_create_augmented_root_signature_with_force_in(
        &dev.state.host,
        &dev.state.deferred_host_handle_reaper,
        &dev.state.inline_sampler_root_sigs,
        base_id,
        &with_va,
        owner.visibilities(),
        &inline_min,
        true,
    )
    .expect("augmented RS propagates DXBC+RTS0 visibilities");
    assert_ne!(aug_id, base_id);
    assert_eq!(
        aug_owned.as_deref().and_then(|o| o.visibilities()),
        Some(&vis)
    );
    let cap = host.last_captured();
    assert_eq!(
        cap.parameters,
        vec![
            CapturedParam::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            CapturedParam::Cbv {
                shader_register: 0,
                register_space: u32::MAX - 1,
            },
            CapturedParam::Constants {
                shader_register: 0,
                register_space: u32::MAX,
                dword_count: crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS,
            },
        ]
    );
    assert_eq!(cap.static_samplers.len(), 1);
    assert_eq!(cap.static_samplers[0].1, u32::MAX);

    drop(aug_owned);
    drop(owner);
    unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };
}
