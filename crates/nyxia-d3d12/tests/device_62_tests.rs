//! Synthetic tests for M8W issue #185: Xbox-origin device slot 62
//! (`CreateComputePipelineStateX`), Windows-origin slot 62 `CreateStateObject` preservation,
//! shared compute-PSO validation/creation semantics, and bounded slot-62 tracing.
//!
//! All pointers, descriptors, GUIDs, shaders, and host values are synthetic; no live data is used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of, transmute};
use std::process::Command;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, ShaderCode, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12DEVICE11, IID_ID3D12HEAP, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE, IID_IUNKNOWN,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, ID3D12DeviceVtbl};
use nyxia_d3d12::pipeline::{ID3D12PipelineState, PipelineKind};
use nyxia_d3d12::root_sig::{ID3D12RootSignature, NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{
    NYXS_MAGIC, NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
    SPIRV_MAGIC,
};
use nyxia_d3d12::trace::{
    PsoTraceStage, format_xbox_create_compute_pipeline_state_x_trace, guid_to_bytes,
    snapshot_gpu_execution_milestones,
};
use nyxia_d3d12::types::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_FEATURE_D3D12_OPTIONS7,
    D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_SHADER_BYTECODE,
};
use nyxia_d3d12::xbox_device::{
    ID3D12DeviceXboxDiscoveryVtbl, discovery_vtbl, discovery_vtbl_xbox,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");

type Slot62Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, usize, usize, usize, usize, usize) -> HRESULT
);
type Slot62PublicFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);
type Slot11Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);
type Slot16Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const c_void,
        usize,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

macro_rules! slot_fn {
    ($dev:expr, $slot:expr, $ty:ty) => {{
        let vtbl = unsafe { *($dev as *const *const usize) };
        let raw = unsafe { *vtbl.add($slot) };
        assert_ne!(raw, 0, "slot {} pointer must be non-null", $slot);
        // SAFETY: Tests read the live vtable slot word and call it with the documented ABI.
        unsafe { transmute::<usize, $ty>(raw) }
    }};
}

fn bogus_guid() -> GUID {
    GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn make_ctx(host: Arc<dyn HostGpu>) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
}

fn create_windows_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    assert!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        "runtime context must be entered before creating its device"
    );
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `IID_ID3D12DEVICE11` is a static GUID and `dev_ptr` is a writable out pointer.
    let hr = unsafe {
        win64_d3d12_create_device(
            std::ptr::null_mut(),
            0xB000,
            &IID_ID3D12DEVICE11,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

fn create_xbox_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    assert!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        "runtime context must be entered before creating its device"
    );
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `riid` is a stack 16-byte IID and `dev_ptr` is a writable out pointer.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn com_qi(ptr: *mut c_void, iid: &GUID, out: &mut *mut c_void) -> HRESULT {
    // SAFETY: `ptr` is a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).query_interface)(ptr, iid, out) }
}

fn pso_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live ID3D12PipelineState COM pointer.
    let pso = unsafe { &*(ptr as *const ID3D12PipelineState) };
    pso.ref_count()
}

fn raw_slot(dev_ptr: *mut c_void, slot: usize) -> usize {
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    unsafe { *vtbl.add(slot) }
}

fn slot62_fn(dev_ptr: *mut c_void) -> Slot62Fn {
    slot_fn!(dev_ptr, 62usize, Slot62Fn)
}

unsafe fn call_slot62_raw(
    f: Slot62Fn,
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    extension_count: usize,
    extensions: *const c_void,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller supplies a live vtable entry and values matching the observed ABI; tests
    // intentionally pass sentinel values only where the handler must never dereference them.
    unsafe {
        f(
            this,
            desc as usize,
            extension_count,
            extensions as usize,
            riid as usize,
            out as usize,
        )
    }
}

fn cache_stats(dev_ptr: *mut c_void) -> (usize, u64, u64) {
    // SAFETY: `dev_ptr` is a live ID3D12Device COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    (
        dev.state.shader_cache.len(),
        dev.state.shader_cache.hits(),
        dev.state.shader_cache.misses(),
    )
}

fn feature_options7(dev_ptr: *mut c_void) -> (HRESULT, u32, u32) {
    // SAFETY: `dev_ptr` is a live ID3D12Device COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    let hr = unsafe {
        ((*dev.vtbl).check_feature_support)(
            dev_ptr,
            D3D12_FEATURE_D3D12_OPTIONS7,
            (&mut opts as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS7).cast::<c_void>(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32,
        )
    };
    (hr, opts.mesh_shader_tier, opts.sampler_feedback_tier)
}

fn nyxs_root_params() -> Vec<RootParamMeta> {
    vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ]
}

fn uav_root_params() -> Vec<RootParamMeta> {
    vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }]
}

fn second_dxil_root_params() -> Vec<RootParamMeta> {
    vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
    ]
}

fn create_root_signature(dev_ptr: *mut c_void, parameters: Vec<RootParamMeta>) -> *mut c_void {
    let encoded = NyrsRootSignature {
        parameters,
        static_samplers: Vec::new(),
    }
    .encode();
    let f16: Slot16Fn = slot_fn!(dev_ptr, 16usize, Slot16Fn);
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `encoded` is a readable synthetic NYRS blob and `rs_ptr` is a writable out pointer.
    let hr = unsafe {
        f16(
            dev_ptr,
            0,
            encoded.as_ptr() as *const c_void,
            encoded.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs_ptr.is_null());
    rs_ptr
}

fn root_signature_id(rs_ptr: *mut c_void) -> RootSignatureId {
    // SAFETY: `rs_ptr` is a live ID3D12RootSignature COM pointer.
    let rs = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    rs.state.id
}

fn compute_desc(root_signature: *mut c_void, shader: &[u8]) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
    D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: shader.as_ptr() as *const c_void,
            byte_length: shader.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    }
}

fn encode_mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let null_soffset = gfx10_spv::gfx10::NULL as u32;
    let w0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let w1 = (null_soffset << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

fn build_nyxs_compute() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 4, 0, true)); // buffer_load_dword v1, v2, s[4:7] offen
    words.push(0x4A02_0200); // v_add_nc_u32 v1, s0, v1
    words.push(0x4A02_0201); // v_add_nc_u32 v1, s1, v1
    words.push(0x4A02_0300); // v_add_nc_u32 v1, v0, v1
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();

    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

fn build_nyxs_wrong_stage() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Fragment,
        workgroup: [1, 1, 1],
        code,
        inputs: Vec::new(),
        exports: Vec::new(),
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

fn sm_inst(opcode: u16, extra_bits: u32, operands: &[u32]) -> Vec<u32> {
    let len = (1 + operands.len()) as u32;
    let mut words = Vec::with_capacity(len as usize);
    words.push(u32::from(opcode) | extra_bits | (len << 24));
    words.extend_from_slice(operands);
    words
}

fn op_mask(reg_type: u32, mask: u8, reg: u32) -> [u32; 2] {
    let tok = 2 | (u32::from(mask) << 4) | (reg_type << 12) | (1 << 20);
    [tok, reg]
}

fn op_imm4(vals: [f32; 4]) -> [u32; 5] {
    let tok = 2 | (1 << 2) | (0xE4 << 4) | (4 << 12);
    [
        tok,
        vals[0].to_bits(),
        vals[1].to_bits(),
        vals[2].to_bits(),
        vals[3].to_bits(),
    ]
}

fn build_shex(prog_type: u16, major: u8, minor: u8, body_words: &[u32]) -> Vec<u8> {
    let ver = (u32::from(prog_type) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let total_dwords = (2 + body_words.len()) as u32;
    let mut out = Vec::with_capacity(total_dwords as usize * 4);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for w in body_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_size;
    for (_, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(nyxia_d3d12::dxbc::DXBC_MAGIC.as_slice());
    out.extend_from_slice(&[0u8; 16]); // checksum
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cursor as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, payload) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out
}

fn build_dxbc_sm5_compute() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(sm_inst(0x9B, 0, &[8, 8, 1])); // dcl_thread_group 8,8,1
    body.extend(sm_inst(0x68, 0, &[1])); // dcl_temps 1
    let r0_dst = op_mask(0, 0xF, 0);
    let imm = op_imm4([0.0, 0.0, 0.0, 0.0]);
    body.extend(sm_inst(
        0x36,
        0,
        &[r0_dst[0], r0_dst[1], imm[0], imm[1], imm[2], imm[3], imm[4]],
    )); // mov r0, l(0,0,0,0)
    body.extend(sm_inst(0x3E, 0, &[])); // ret
    let shex = build_shex(5, 5, 0, &body);
    build_dxbc_container(&[(b"SHEX", &shex)])
}

fn build_dxbc_sm5_pixel() -> Vec<u8> {
    let body = sm_inst(0x3E, 0, &[]); // ret
    let shex = build_shex(0, 5, 0, &body);
    build_dxbc_container(&[(b"SHEX", &shex)])
}

fn build_malformed_dxil_container() -> Vec<u8> {
    build_dxbc_container(&[(b"DXIL", &[0x42, 0x43, 0xC0, 0xDE])])
}

// ---------------------------------------------------------------------------
// Recording host wrapper
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct CreatedCompute {
    root_signature: RootSignatureId,
    stage: ShaderStage,
    entry_point: String,
    spirv_words: usize,
    first_word: u32,
}

macro_rules! forward_pipeline_hostgpu_rest {
    () => {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }

        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }

        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }

        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }

        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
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

        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }

        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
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

        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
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

        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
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
    };
}

struct PipelineTestHost {
    inner: MockHost,
    created: Mutex<Vec<CreatedCompute>>,
    created_ids: Mutex<Vec<ComputePipelineId>>,
    destroyed: Mutex<Vec<ComputePipelineId>>,
    fail_create: Mutex<Option<GpuError>>,
}

impl PipelineTestHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            created: Mutex::new(Vec::new()),
            created_ids: Mutex::new(Vec::new()),
            destroyed: Mutex::new(Vec::new()),
            fail_create: Mutex::new(None),
        }
    }

    fn set_fail_create(&self, error: Option<GpuError>) {
        *self.fail_create.lock().unwrap() = error;
    }

    fn created(&self) -> Vec<CreatedCompute> {
        self.created.lock().unwrap().clone()
    }

    fn created_count(&self) -> usize {
        self.created.lock().unwrap().len()
    }

    fn created_ids(&self) -> Vec<ComputePipelineId> {
        self.created_ids.lock().unwrap().clone()
    }

    fn destroyed(&self) -> Vec<ComputePipelineId> {
        self.destroyed.lock().unwrap().clone()
    }
}

impl HostGpu for PipelineTestHost {
    forward_pipeline_hostgpu_rest!();

    fn features(&self) -> &Features {
        self.inner.features()
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let (spirv_words, first_word) = match desc.shader.code {
            ShaderCode::Spirv(words) => (words.len(), words.first().copied().unwrap_or(0)),
            ShaderCode::Dxil(bytes) => (bytes.len(), 0),
        };
        self.created.lock().unwrap().push(CreatedCompute {
            root_signature: desc.root_signature,
            stage: desc.shader.stage,
            entry_point: desc.shader.entry_point.to_string(),
            spirv_words,
            first_word,
        });
        if let Some(error) = *self.fail_create.lock().unwrap() {
            return Err(error);
        }
        let id = self.inner.create_compute_pipeline(desc)?;
        self.created_ids.lock().unwrap().push(id);
        Ok(id)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.destroyed.lock().unwrap().push(pipeline);
        self.inner.destroy_compute_pipeline(pipeline);
    }
}

/// These tests assert create-time host behavior (host call counts, create-time failures and the
/// Xbox unavailable fallback), which the default deferred mode moves to first bind.
fn set_eager_pipelines(dev_ptr: *mut c_void) {
    // SAFETY: `dev_ptr` is a live `ID3D12Device` COM pointer owned by the caller.
    let dev = unsafe { &*(dev_ptr as *const nyxia_d3d12::device::ID3D12Device) };
    dev.state.set_eager_pipelines(true);
}

fn with_xbox_pipeline_device<R>(
    host: &Arc<PipelineTestHost>,
    f: impl FnOnce(*mut c_void, &Arc<D3D12RuntimeContext>) -> R,
) -> R {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let ctx = make_ctx(host_dyn);
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_device_ptr(&ctx);
    set_eager_pipelines(dev_ptr);
    let result = f(dev_ptr, &ctx);
    // SAFETY: `dev_ptr` is a live device pointer released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    result
}

fn with_windows_pipeline_device<R>(
    host: &Arc<PipelineTestHost>,
    f: impl FnOnce(*mut c_void, &Arc<D3D12RuntimeContext>) -> R,
) -> R {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let ctx = make_ctx(host_dyn);
    let _guard = ctx.enter();
    let dev_ptr = create_windows_device_ptr(&ctx);
    set_eager_pipelines(dev_ptr);
    let result = f(dev_ptr, &ctx);
    // SAFETY: `dev_ptr` is a live device pointer released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    result
}

// ---------------------------------------------------------------------------
// 1. Vtable layout and origin dispatch invariants
// ---------------------------------------------------------------------------

#[test]
fn vtable_layout_and_origin_dispatch_invariants() {
    assert_eq!(size_of::<ID3D12DeviceVtbl>(), 1152);
    assert_eq!(align_of::<ID3D12DeviceVtbl>(), 8);
    assert_eq!(offset_of!(ID3D12DeviceVtbl, create_state_object), 62 * 8);
    assert_eq!(offset_of!(ID3D12DeviceVtbl, create_state_object), 496);
    assert_eq!(offset_of!(ID3D12DeviceVtbl, xbox_discovery), 640);
    assert_eq!(
        size_of::<ID3D12DeviceXboxDiscoveryVtbl>(),
        64 * size_of::<usize>()
    );
    assert_eq!(size_of::<ID3D12DeviceXboxDiscoveryVtbl>(), 512);

    let xbox_host = Arc::new(PipelineTestHost::new());
    let windows_host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();
    assert_eq!(&nyxs[..4], &NYXS_MAGIC);

    let xbox_slot62 = with_xbox_pipeline_device(&xbox_host, |xdev, _| {
        let xvtbl = unsafe { *(xdev as *const *const usize) };
        for slot in 0..144 {
            assert_ne!(unsafe { *xvtbl.add(slot) }, 0, "Xbox slot {slot} is null");
        }
        let public: std::collections::HashSet<usize> =
            (0..80).map(|slot| unsafe { *xvtbl.add(slot) }).collect();
        assert_eq!(public.len(), 80);
        let discovery: std::collections::HashSet<usize> = discovery_vtbl_xbox()
            .slots
            .iter()
            .map(|f| f.addr())
            .collect();
        assert_eq!(discovery.len(), 64);
        assert!(!discovery.contains(&0));
        assert!(discovery.is_disjoint(&public));

        // Discovery-region bindings are unchanged: slots 127/133 stay Xbox-specific.
        assert_eq!(
            raw_slot(xdev, 127),
            discovery_vtbl_xbox().slot_addr((127 - 80) as usize)
        );
        assert_eq!(
            raw_slot(xdev, 133),
            discovery_vtbl_xbox().slot_addr((133 - 80) as usize)
        );

        // Observed-shape success through the Xbox-origin raw slot 62.
        let rs_ptr = create_root_signature(xdev, nyxs_root_params());
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(xdev);
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                xdev,
                &desc,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
        raw_slot(xdev, 62)
    });

    let windows_slot62 = with_windows_pipeline_device(&windows_host, |wdev, _| {
        let wvtbl = unsafe { *(wdev as *const *const usize) };
        for slot in 0..144 {
            assert_ne!(
                unsafe { *wvtbl.add(slot) },
                0,
                "Windows slot {slot} is null"
            );
        }
        let public: std::collections::HashSet<usize> =
            (0..80).map(|slot| unsafe { *wvtbl.add(slot) }).collect();
        assert_eq!(public.len(), 80);

        // Windows discovery region retains generic bindings at 127/133.
        assert_eq!(
            raw_slot(wdev, 127),
            discovery_vtbl().slot_addr((127 - 80) as usize)
        );
        assert_eq!(
            raw_slot(wdev, 133),
            discovery_vtbl().slot_addr((133 - 80) as usize)
        );

        let f62 = slot62_fn(wdev);
        // Public Windows-origin CreateStateObject shape: E_NOTIMPL, no dereference, output
        // untouched, no host side effects.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let readable_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: 0x1usize as *mut c_void,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: 0x2usize as *const c_void,
                byte_length: 4,
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let hr = unsafe {
            f62(
                wdev,
                (&readable_desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC) as usize,
                (&IID_ID3D12PIPELINE_STATE as *const GUID) as usize,
                (&mut out as *mut *mut c_void) as usize,
                0x1111_2222_3333_4444,
                0x5555_6666_7777_8888,
            )
        };
        assert_eq!(hr, E_NOTIMPL);
        assert_eq!(out, 0xDEAD_BEEFusize as *mut c_void);

        // Public 4-register call shape with sentinel pointers must not dereference anything.
        let f62_public: Slot62PublicFn = unsafe { transmute(raw_slot(wdev, 62)) };
        let hr = unsafe { f62_public(wdev, 0x1usize, 0x1usize, 0x1usize) };
        assert_eq!(hr, E_NOTIMPL);
        let hr = unsafe { f62_public(0x2usize as *mut c_void, 0, 0, 0) };
        assert_eq!(hr, E_NOTIMPL);

        // Direct call to the captured Xbox slot-62 handler with a Windows-origin device must
        // reject with E_INVALIDARG, zero a writable output, and make no host calls.
        let xbox_handler: Slot62Fn = unsafe { transmute(xbox_slot62) };
        let mut forged_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                xbox_handler,
                wdev,
                &readable_desc,
                1,
                0x1usize as *const c_void,
                0x1usize as *const GUID,
                &mut forged_out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(forged_out.is_null());
        raw_slot(wdev, 62)
    });

    assert_ne!(xbox_slot62, 0);
    assert_ne!(windows_slot62, 0);
    assert_ne!(xbox_slot62, windows_slot62, "slot 62 must be origin-gated");
    assert_eq!(windows_host.created_count(), 0);
    assert!(windows_host.created_ids().is_empty());
    assert!(windows_host.destroyed().is_empty());
    assert_eq!(xbox_host.created_count(), 1);
    assert_eq!(xbox_host.created_ids().len(), 1);
    assert_eq!(xbox_host.destroyed(), xbox_host.created_ids());

    // Slot 11 binding is origin-independent; origin-dependent slots differ.
    let ctx = make_ctx(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    let _guard = ctx.enter();
    let xdev = create_xbox_device_ptr(&ctx);
    let wctx = make_ctx(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    let _wguard = wctx.enter();
    let wdev = create_windows_device_ptr(&wctx);
    assert_eq!(raw_slot(xdev, 11), raw_slot(wdev, 11));
    for slot in [48usize, 62, 73, 78, 79] {
        assert_ne!(
            raw_slot(xdev, slot),
            raw_slot(wdev, slot),
            "slot {slot} must differ by origin"
        );
    }
    assert_eq!(unsafe { com_release(wdev) }, 0);
    drop(_wguard);
    assert_eq!(unsafe { com_release(xdev) }, 0);
    drop(_guard);
}

// ---------------------------------------------------------------------------
// 2. Xbox slot 62 observed-shape success, host call, cache, COM/QI/lifetime
// ---------------------------------------------------------------------------

#[test]
fn xbox_slot62_observed_shape_success_com_qi_lifetime_and_host_call() {
    let host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();

    with_xbox_pipeline_device(&host, |dev_ptr, _| {
        let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
        let rs_id = root_signature_id(rs_ptr);
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(dev_ptr);

        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_ne!(out, 0xDEAD_BEEFusize as *mut c_void);

        // Host recorded exactly one compute pipeline create with the expected root signature.
        assert_eq!(host.created_count(), 1);
        let created = host.created();
        assert_eq!(created[0].root_signature, rs_id);
        assert_eq!(created[0].stage, ShaderStage::Compute);
        assert_eq!(created[0].entry_point, "main");
        assert!(created[0].spirv_words > 0);
        assert_eq!(created[0].first_word, SPIRV_MAGIC);
        assert_eq!(host.created_ids().len(), 1);
        let created_id = host.created_ids()[0];

        let (len, hits, misses) = cache_stats(dev_ptr);
        assert_eq!((len, hits, misses), (1, 0, 1));

        // Pipeline object is the compute kind and starts with refcount 1.
        let pso = unsafe { &*(out as *const ID3D12PipelineState) };
        match &pso.state.kind {
            PipelineKind::Compute(t) => assert_eq!(t.materialized_id(), Some(created_id)),
            _ => panic!("slot 62 must return a compute pipeline"),
        }
        assert_eq!(pso_ref_count(out), 1);

        // Supported IIDs all QI to the same object, bump refcount, and release back to 1.
        for iid in [
            IID_ID3D12PIPELINE_STATE,
            IID_ID3D12OBJECT,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12PAGEABLE,
            IID_IUNKNOWN,
        ] {
            let mut q: *mut c_void = std::ptr::null_mut();
            assert_eq!(com_qi(out, &iid, &mut q), S_OK);
            assert_eq!(q, out);
            assert_eq!(pso_ref_count(out), 2);
            assert_eq!(unsafe { com_release(q) }, 1);
            assert_eq!(pso_ref_count(out), 1);
        }

        // Final release retires to device reaper; destroyed once when device drops.
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(host.destroyed().is_empty());

        // Second call with same shader/root signature hits the shader cache.
        let mut out2: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out2,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out2.is_null());
        let (len2, hits2, misses2) = cache_stats(dev_ptr);
        assert_eq!((len2, hits2, misses2), (1, 1, 1));
        assert_eq!(host.created_count(), 2);
        assert_eq!(unsafe { com_release(out2) }, 0);
        assert!(host.destroyed().is_empty());

        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    });
    assert_eq!(host.created_ids(), host.destroyed());
}

#[test]
fn xbox_slot62_dxil_dxbc_and_root_metadata_cache_key() {
    let host = Arc::new(PipelineTestHost::new());

    with_xbox_pipeline_device(&host, |dev_ptr, _| {
        let f62 = slot62_fn(dev_ptr);

        // DXIL fixture with a synthetic NYRS root signature containing one UAV root parameter.
        let rs_a = create_root_signature(dev_ptr, uav_root_params());
        let rs_a_id = root_signature_id(rs_a);
        let desc_a = compute_desc(rs_a, FILL_CS_DXIL);
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc_a,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(cache_stats(dev_ptr), (1, 0, 1));
        assert_eq!(host.created_count(), 1);
        assert_eq!(host.created()[0].root_signature, rs_a_id);
        assert_eq!(host.created()[0].first_word, SPIRV_MAGIC);
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(host.destroyed().is_empty());

        // Same DXBC/DXIL bytes and identical root metadata -> cache hit.
        let rs_a2 = create_root_signature(dev_ptr, uav_root_params());
        let desc_a2 = compute_desc(rs_a2, FILL_CS_DXIL);
        let mut out2: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc_a2,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out2,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(cache_stats(dev_ptr), (1, 1, 1));
        assert_eq!(host.created_count(), 2);
        assert_eq!(host.created()[1].root_signature, root_signature_id(rs_a2));
        assert_eq!(unsafe { com_release(out2) }, 0);
        assert!(host.destroyed().is_empty());
        assert_eq!(unsafe { com_release(rs_a) }, 0);
        assert_eq!(unsafe { com_release(rs_a2) }, 0);

        // Different root metadata for the same DXBC/DXIL container -> cache miss/new entry.
        let rs_b = create_root_signature(dev_ptr, second_dxil_root_params());
        let desc_b = compute_desc(rs_b, FILL_CS_DXIL);
        let mut out3: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc_b,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out3,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(cache_stats(dev_ptr), (2, 1, 2));
        assert_eq!(host.created_count(), 3);
        assert_eq!(host.created()[2].root_signature, root_signature_id(rs_b));
        assert_eq!(unsafe { com_release(out3) }, 0);
        assert!(host.destroyed().is_empty());

        // Synthetic DXBC SM5 compute container compiles through the same shared core.
        let dxbc = build_dxbc_sm5_compute();
        let desc_c = compute_desc(rs_b, &dxbc);
        let mut out4: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc_c,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out4,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out4.is_null());
        assert_eq!(cache_stats(dev_ptr), (3, 1, 3));
        assert_eq!(host.created_count(), 4);
        assert_eq!(host.created()[3].root_signature, root_signature_id(rs_b));
        assert_eq!(host.created()[3].first_word, SPIRV_MAGIC);
        assert_eq!(unsafe { com_release(out4) }, 0);
        assert!(host.destroyed().is_empty());
        assert_eq!(unsafe { com_release(rs_b) }, 0);
    });

    assert_eq!(host.created_ids(), host.destroyed());
}

#[test]
fn xbox_slot62_qi_failure_null_riid_and_misaligned_arguments() {
    let host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();

    with_xbox_pipeline_device(&host, |dev_ptr, _| {
        let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(dev_ptr);

        // Known non-pipeline IID -> E_NOINTERFACE, output null, pipeline destroyed once.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                std::ptr::null(),
                &IID_ID3D12HEAP,
                &mut out,
            )
        };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(host.created_count(), 1);
        assert!(host.destroyed().is_empty());

        // Bogus readable GUID -> E_NOINTERFACE, output null, retired until device drop.
        let bogus = bogus_guid();
        let mut out2: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr =
            unsafe { call_slot62_raw(f62, dev_ptr, &desc, 0, std::ptr::null(), &bogus, &mut out2) };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out2.is_null());
        assert_eq!(host.created_count(), 2);
        assert!(host.destroyed().is_empty());

        // Null riid -> S_OK with raw object pointer at refcount 1; retired until device drop.
        let mut raw_out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut raw_out,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!raw_out.is_null());
        assert_eq!(pso_ref_count(raw_out), 1);
        assert_eq!(unsafe { com_release(raw_out) }, 0);
        assert_eq!(host.created_count(), 3);
        assert!(host.destroyed().is_empty());

        // Misaligned descriptor pointer succeeds via the one unaligned copy.
        assert_eq!(size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>(), 56);
        let mut desc_bytes = [0xCCu8; 64];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC).cast::<u8>(),
                desc_bytes.as_mut_ptr().add(1),
                size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>(),
            );
        }
        let misaligned_desc =
            unsafe { desc_bytes.as_ptr().add(1) } as *const D3D12_COMPUTE_PIPELINE_STATE_DESC;
        let mut out3: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                misaligned_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out3,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out3.is_null());
        assert_eq!(desc_bytes[0], 0xCC);
        assert_eq!(desc_bytes[63], 0xCC);
        assert_eq!(unsafe { com_release(out3) }, 0);
        assert_eq!(host.created_count(), 4);
        assert!(host.destroyed().is_empty());

        // Misaligned riid pointer succeeds via the unaligned local GUID copy.
        let mut iid_bytes = [0xCCu8; 24];
        let iid_raw = &IID_ID3D12PIPELINE_STATE as *const GUID as *const u8;
        unsafe {
            std::ptr::copy_nonoverlapping(iid_raw, iid_bytes.as_mut_ptr().add(1), 16);
        }
        let misaligned_iid = unsafe { iid_bytes.as_ptr().add(1) } as *const GUID;
        let mut out4: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                std::ptr::null(),
                misaligned_iid,
                &mut out4,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out4.is_null());
        assert_eq!(iid_bytes[0], 0xCC);
        assert!(iid_bytes[17..].iter().all(|&b| b == 0xCC));
        assert_eq!(unsafe { com_release(out4) }, 0);
        assert_eq!(host.created_count(), 5);
        assert!(host.destroyed().is_empty());

        // Misaligned output pointer -> E_INVALIDARG with guard bytes unchanged, no host call.
        let mut out_guard = [0xCCu8; 24];
        let misaligned_out = unsafe { out_guard.as_mut_ptr().add(1) } as *mut *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                misaligned_out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out_guard.iter().all(|&b| b == 0xCC));
        assert_eq!(host.created_count(), 5);
        assert!(host.destroyed().is_empty());

        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    });

    assert_eq!(host.created_ids(), host.destroyed());
}

// ---------------------------------------------------------------------------
// 3. Validation errors/order and no-deref sentinels
// ---------------------------------------------------------------------------

#[test]
fn xbox_slot62_output_and_device_validation_order() {
    let host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();

    with_xbox_pipeline_device(&host, |dev_ptr, _| {
        let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(dev_ptr);
        let before = cache_stats(dev_ptr);

        // Null output pointer wins over null this/desc/shader/extensions/bogus riid.
        let hr = unsafe {
            call_slot62_raw(
                f62,
                std::ptr::null_mut(),
                std::ptr::null(),
                1,
                0x1usize as *const c_void,
                0x1usize as *const GUID,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr, E_POINTER);
        assert_eq!(cache_stats(dev_ptr), before);

        // Null, unregistered, and wrong-origin `this` zero a writable output and never deref
        // sentinel desc/extension/riid pointers or touch the shader cache.
        for (label, this) in [
            ("null", std::ptr::null_mut()),
            ("forged", 0xDEAD_BEEFusize as *mut c_void),
        ] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    this,
                    &desc,
                    1,
                    0x1usize as *const c_void,
                    0x1usize as *const GUID,
                    &mut out,
                )
            };
            assert_eq!(hr, E_INVALIDARG, "case {label}");
            assert!(out.is_null(), "out must be zeroed for {label}");
        }
        assert_eq!(host.created_count(), 0);
        assert_eq!(cache_stats(dev_ptr), before);

        // Null desc with valid output -> E_INVALIDARG, out null, sentinel ext/riid unread.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                std::ptr::null(),
                0,
                0x1usize as *const c_void,
                0x1usize as *const GUID,
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(host.created_count(), 0);
        assert_eq!(cache_stats(dev_ptr), before);

        // Null or zero-length shader fails before root-signature resolution: a fabricated root
        // signature sentinel is never dereferenced.
        let mut null_shader = compute_desc(0x1usize as *mut c_void, &nyxs);
        null_shader.cs.shader_bytecode = std::ptr::null();
        let mut zero_len = compute_desc(0x1usize as *mut c_void, &nyxs);
        zero_len.cs.byte_length = 0;
        for (label, bad_desc) in [("null-shader", null_shader), ("zero-len", zero_len)] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &bad_desc,
                    0,
                    0x1usize as *const c_void,
                    0x1usize as *const GUID,
                    &mut out,
                )
            };
            assert_eq!(hr, E_INVALIDARG, "case {label}");
            assert!(out.is_null());
        }

        // Null root signature -> E_INVALIDARG, out null, no compile/host.
        let null_root = compute_desc(std::ptr::null_mut(), &nyxs);
        let mut out_null_root: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &null_root,
                0,
                0x1usize as *const c_void,
                0x1usize as *const GUID,
                &mut out_null_root,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out_null_root.is_null());
        assert_eq!(cache_stats(dev_ptr), before);
        assert_eq!(host.created_count(), 0);

        // Shader-invalid paths also ignore a non-null extension pointer with nonzero count
        // because descriptor validation precedes the extension protocol.
        let mut ext_and_shader = compute_desc(rs_ptr, &nyxs);
        ext_and_shader.cs.shader_bytecode = std::ptr::null();
        let mut out_ext = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &ext_and_shader,
                3,
                0x1usize as *const c_void,
                &IID_ID3D12PIPELINE_STATE,
                &mut out_ext,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out_ext.is_null());
        assert_eq!(host.created_count(), 0);
        assert_eq!(cache_stats(dev_ptr), before);

        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    });

    // Direct call to the Xbox slot-62 handler with a Windows-origin device: output zeroed,
    // no host calls/cache changes.
    let xbox_host = Arc::new(PipelineTestHost::new());
    let xbox_handler: Slot62Fn = with_xbox_pipeline_device(&xbox_host, |xdev, _| slot62_fn(xdev));
    let windows_host = Arc::new(PipelineTestHost::new());
    with_windows_pipeline_device(&windows_host, |wdev, _| {
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                xbox_handler,
                wdev,
                std::ptr::null(),
                1,
                0x1usize as *const c_void,
                0x1usize as *const GUID,
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
    });
    assert_eq!(windows_host.created_count(), 0);
    assert_eq!(windows_host.created_ids(), Vec::<ComputePipelineId>::new());
    assert!(windows_host.destroyed().is_empty());
    assert_eq!(xbox_host.created_count(), 0);
    assert!(xbox_host.destroyed().is_empty());
}

#[test]
fn xbox_slot62_shader_compile_and_host_failure_mapping() {
    let host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();

    with_xbox_pipeline_device(&host, |dev_ptr, _| {
        let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
        let f62 = slot62_fn(dev_ptr);

        // On Xbox-origin devices, malformed, wrong-stage, and DXBC/DXIL compile failures
        // return S_OK with an observable `PipelineKind::Unavailable` COM object (no host
        // pipeline create/destroy, no successful compute PSO milestone increment).
        let before = snapshot_gpu_execution_milestones();
        let malformed = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02, 0x03];
        let wrong_nyxs = build_nyxs_wrong_stage();
        let wrong_dxbc = build_dxbc_sm5_pixel();
        let bad_dxil = build_malformed_dxil_container();
        for (label, shader) in [
            ("malformed-bytes", &malformed[..]),
            ("nyxs-wrong-stage", &wrong_nyxs[..]),
            ("dxbc-wrong-stage", &wrong_dxbc[..]),
            ("dxil-malformed", &bad_dxil[..]),
        ] {
            let desc = compute_desc(rs_ptr, shader);
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            assert_eq!(hr, S_OK, "case {label}");
            assert!(!out.is_null(), "unavailable PSO non-null for {label}");
            assert_eq!((out as usize) % 16, 0, "16B alignment for {label}");
            let obj = unsafe { &*(out as *const ID3D12PipelineState) };
            match obj.state.kind {
                PipelineKind::Unavailable(info) => {
                    assert_eq!(info.stage, PsoTraceStage::Compute, "case {label}");
                    assert!(!info.reason.is_empty(), "case {label}");
                }
                _ => panic!("expected PipelineKind::Unavailable for {label}"),
            }
            assert_eq!(unsafe { com_release(out) }, 0, "release {label}");
        }
        assert_eq!(host.created_count(), 0);
        assert!(host.created_ids().is_empty());
        assert!(host.destroyed().is_empty());

        let desc = compute_desc(rs_ptr, &nyxs);
        let errors = [
            (GpuError::OutOfMemory, "out_of_memory"),
            (
                GpuError::Unsupported("synthetic unsupported"),
                "synthetic unsupported",
            ),
            (
                GpuError::InvalidArgument("synthetic invalid"),
                "synthetic invalid",
            ),
            (GpuError::OutOfRange, "out_of_range"),
            (GpuError::DeviceLost, "device_lost"),
        ];
        for (index, (error, expected_reason)) in errors.into_iter().enumerate() {
            host.set_fail_create(Some(error));
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            assert_eq!(
                hr, S_OK,
                "Xbox host error {error:?} must return S_OK unavailable PSO"
            );
            assert!(
                !out.is_null(),
                "Xbox host error {error:?} must yield non-null unavailable PSO"
            );
            let obj = unsafe { &*(out as *const ID3D12PipelineState) };
            match obj.state.kind {
                PipelineKind::Unavailable(info) => {
                    assert_eq!(info.stage, PsoTraceStage::Compute);
                    assert_eq!(info.reason, expected_reason);
                }
                _ => panic!("expected PipelineKind::Unavailable for {error:?}"),
            }
            assert_eq!(unsafe { com_release(out) }, 0);
            // create_compute_pipeline was attempted but returned no id; nothing to destroy.
            assert_eq!(host.created_count(), index + 1);
            assert!(host.created_ids().is_empty());
            assert!(host.destroyed().is_empty());
        }

        // Unsupported IID on an Xbox unavailable fallback still fails strictly with E_NOINTERFACE.
        host.set_fail_create(Some(GpuError::OutOfMemory));
        let bogus = bogus_guid();
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr =
            unsafe { call_slot62_raw(f62, dev_ptr, &desc, 0, std::ptr::null(), &bogus, &mut out) };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
        assert!(host.destroyed().is_empty());
        host.set_fail_create(None);

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.unavailable_psos_created >= 10);
        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    });
}

// ---------------------------------------------------------------------------
// 4. Extension argument handling and no-dereference proof
// ---------------------------------------------------------------------------

#[test]
fn xbox_slot62_extension_argument_protocol_and_no_dereference() {
    let host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();

    with_xbox_pipeline_device(&host, |dev_ptr, _| {
        let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(dev_ptr);

        // count 0 + null pointer.
        let mut out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            S_OK
        );
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(host.created_count(), 1);
        assert!(host.destroyed().is_empty());

        // count 0 + non-null unmapped sentinel pointers -> pointer ignored, success.
        for sentinel in [0x1usize, usize::MAX] {
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    0,
                    sentinel as *const c_void,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            assert_eq!(hr, S_OK, "count 0 must ignore sentinel {sentinel:#x}");
            assert!(!out.is_null());
            assert_eq!(unsafe { com_release(out) }, 0);
        }

        // count 0 + guarded non-null buffer pointer -> success, contents untouched.
        let extension_guard = [0xABu8; 32];
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                dev_ptr,
                &desc,
                0,
                extension_guard.as_ptr() as *const c_void,
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(extension_guard.iter().all(|&b| b == 0xAB));
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(host.created_count(), 4);
        assert!(host.destroyed().is_empty());

        let cache_before = cache_stats(dev_ptr);
        let creates_before = host.created_count();

        // count > 0 + null pointer -> E_INVALIDARG, output null, no compile/host.
        for count in [1usize, 2, u32::MAX as usize] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    count,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            assert_eq!(hr, E_INVALIDARG, "count {count} + null");
            assert!(out.is_null());
            assert_eq!(cache_stats(dev_ptr), cache_before);
            assert_eq!(host.created_count(), creates_before);
        }

        // count > 0 + non-null sentinel pointer -> E_NOTIMPL, output null, no deref/compile/host.
        for (count, sentinel) in [
            (1usize, 0x1usize),
            (2usize, usize::MAX),
            (u32::MAX as usize, 0x1usize),
        ] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    count,
                    sentinel as *const c_void,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            assert_eq!(hr, E_NOTIMPL, "count {count} + sentinel");
            assert!(out.is_null());
            assert_eq!(cache_stats(dev_ptr), cache_before);
            assert_eq!(host.created_count(), creates_before);
        }

        // Upper 32 bits of r8 must never affect validation: low count 0 accepts a sentinel
        // pointer, low count 1 follows the nonzero-count protocol.
        for upper_bits in [0x1usize << 32, 0xFFFF_FFFFusize << 32] {
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    upper_bits,
                    0x1usize as *const c_void,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            assert_eq!(hr, S_OK, "low zero count must ignore upper bits");
            assert!(!out.is_null());
            assert_eq!(unsafe { com_release(out) }, 0);

            let mut out_null: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    upper_bits | 1,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out_null,
                )
            };
            assert_eq!(hr, E_INVALIDARG);
            assert!(out_null.is_null());

            let mut out_present: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    upper_bits | 1,
                    0x1usize as *const c_void,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out_present,
                )
            };
            assert_eq!(hr, E_NOTIMPL);
            assert!(out_present.is_null());
        }

        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    });
    assert_eq!(host.created_ids(), host.destroyed());
}

// ---------------------------------------------------------------------------
// 5. Slot 11 regression and existing boundaries
// ---------------------------------------------------------------------------

fn exercise_slot11(dev_ptr: *mut c_void, host: &Arc<PipelineTestHost>, is_xbox: bool) {
    let nyxs = build_nyxs_compute();
    let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
    let desc = compute_desc(rs_ptr, &nyxs);
    let f11: Slot11Fn = slot_fn!(dev_ptr, 11usize, Slot11Fn);

    // Valid desc -> S_OK, one host create, release destroys once.
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe { f11(dev_ptr, &desc, &IID_ID3D12PIPELINE_STATE, &mut out) };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    assert_eq!(host.created_count(), 1);
    assert_eq!(host.created()[0].root_signature, root_signature_id(rs_ptr));
    assert_eq!(host.created()[0].stage, ShaderStage::Compute);
    assert_eq!(unsafe { com_release(out) }, 0);
    assert!(host.destroyed().is_empty());

    // Null output -> E_POINTER.
    assert_eq!(
        unsafe {
            f11(
                dev_ptr,
                &desc,
                &IID_ID3D12PIPELINE_STATE,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );

    // Null descriptor -> E_INVALIDARG, output null.
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    assert_eq!(
        unsafe {
            f11(
                dev_ptr,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Null shader pointer and zero byte length -> E_INVALIDARG.
    let mut null_shader = desc;
    null_shader.cs.shader_bytecode = std::ptr::null();
    let mut zero_len = desc;
    zero_len.cs.byte_length = 0;
    for bad in [null_shader, zero_len] {
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe { f11(dev_ptr, &bad, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );
        assert!(out.is_null());
    }

    // Null root signature -> E_INVALIDARG.
    let null_root = compute_desc(std::ptr::null_mut(), &nyxs);
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    assert_eq!(
        unsafe { f11(dev_ptr, &null_root, &IID_ID3D12PIPELINE_STATE, &mut out) },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Malformed shader -> E_FAIL on Windows, S_OK Unavailable on Xbox; no host create.
    let bad_shader = [0xDEu8, 0xAD, 0xBE, 0xEF];
    let bad_desc = compute_desc(rs_ptr, &bad_shader);
    let creates = host.created_count();
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    let bad_hr = unsafe { f11(dev_ptr, &bad_desc, &IID_ID3D12PIPELINE_STATE, &mut out) };
    if is_xbox {
        assert_eq!(bad_hr, S_OK);
        assert!(!out.is_null());
        let obj = unsafe { &*(out as *const ID3D12PipelineState) };
        assert!(matches!(
            obj.state.kind,
            PipelineKind::Unavailable(info) if info.stage == PsoTraceStage::Compute
        ));
        assert_eq!(unsafe { com_release(out) }, 0);
    } else {
        assert_eq!(bad_hr, E_FAIL);
        assert!(out.is_null());
    }
    assert_eq!(host.created_count(), creates);

    // Host failure -> E_FAIL on Windows, S_OK Unavailable on Xbox; no id retained or destroy call.
    host.set_fail_create(Some(GpuError::OutOfMemory));
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    let host_err_hr = unsafe { f11(dev_ptr, &desc, &IID_ID3D12PIPELINE_STATE, &mut out) };
    if is_xbox {
        assert_eq!(host_err_hr, S_OK);
        assert!(!out.is_null());
        let obj = unsafe { &*(out as *const ID3D12PipelineState) };
        assert!(matches!(
            obj.state.kind,
            PipelineKind::Unavailable(info)
                if info.stage == PsoTraceStage::Compute && info.reason == "out_of_memory"
        ));
        assert_eq!(unsafe { com_release(out) }, 0);
    } else {
        assert_eq!(host_err_hr, E_FAIL);
        assert!(out.is_null());
    }
    assert_eq!(host.created_count(), creates + 1);
    assert_eq!(host.created_ids().len(), 1);
    assert!(host.destroyed().is_empty());
    host.set_fail_create(None);

    // Unsupported IID -> E_NOINTERFACE, output null, retired until device drop.
    let bogus = bogus_guid();
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    assert_eq!(
        unsafe { f11(dev_ptr, &desc, &bogus, &mut out) },
        E_NOINTERFACE
    );
    assert!(out.is_null());
    assert_eq!(host.created_ids().len(), 2);
    assert!(host.destroyed().is_empty());

    // Null riid -> S_OK raw pointer, retired until device drop.
    let mut raw_out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { f11(dev_ptr, &desc, std::ptr::null(), &mut raw_out) },
        S_OK
    );
    assert!(!raw_out.is_null());
    assert_eq!(unsafe { com_release(raw_out) }, 0);
    assert_eq!(host.created_ids().len(), 3);
    assert!(host.destroyed().is_empty());

    // Shared cache counters reflect the same shared shader cache: one miss for the valid
    // desc, one negatively cached miss for the rejected bad shader, plus hits for the
    // host-failure, unsupported-IID, and null-riid calls.
    let (len, hits, misses) = cache_stats(dev_ptr);
    assert_eq!((len, hits, misses), (2, 3, 2));

    assert_eq!(unsafe { com_release(rs_ptr) }, 0);
}

#[test]
fn slot11_regression_and_slot62_boundary_preservation() {
    let xbox_host = Arc::new(PipelineTestHost::new());
    with_xbox_pipeline_device(&xbox_host, |dev_ptr, _| {
        exercise_slot11(dev_ptr, &xbox_host, true);
    });
    assert_eq!(xbox_host.created_ids(), xbox_host.destroyed());

    let windows_host = Arc::new(PipelineTestHost::new());
    with_windows_pipeline_device(&windows_host, |dev_ptr, _| {
        exercise_slot11(dev_ptr, &windows_host, false);
    });
    assert_eq!(windows_host.created_ids(), windows_host.destroyed());

    // Slot 62 calls do not alter slot 11/127/133/78/79 bindings or feature reporting.
    let boundary_host = Arc::new(PipelineTestHost::new());
    let nyxs = build_nyxs_compute();
    with_xbox_pipeline_device(&boundary_host, |dev_ptr, _| {
        let slots = [11usize, 62, 78, 79, 127, 133];
        let before: Vec<usize> = slots.iter().map(|&s| raw_slot(dev_ptr, s)).collect();
        let features_before = feature_options7(dev_ptr);
        assert_eq!(features_before.0, S_OK);

        let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(dev_ptr);
        let mut out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            S_OK
        );
        assert_eq!(unsafe { com_release(out) }, 0);
        let mut bad_out = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                call_slot62_raw(
                    f62,
                    dev_ptr,
                    &desc,
                    1,
                    0x1usize as *const c_void,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut bad_out,
                )
            },
            E_NOTIMPL
        );
        assert!(bad_out.is_null());

        let after: Vec<usize> = slots.iter().map(|&s| raw_slot(dev_ptr, s)).collect();
        assert_eq!(before, after);
        assert_eq!(feature_options7(dev_ptr), features_before);
        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    });
}

// ---------------------------------------------------------------------------
// 6. Trace formatter and gating/cap tests
// ---------------------------------------------------------------------------

#[test]
fn slot62_trace_formatter_privacy_synthetic() {
    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: 0x1111_2222_3333_4444usize as *mut c_void,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: 0x5555_6666_7777_8888usize as *const c_void,
            byte_length: 128,
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let line = format_xbox_create_compute_pipeline_state_x_trace(
        this,
        0,
        false,
        Some(desc),
        Some(&IID_ID3D12PIPELINE_STATE),
        true,
        S_OK,
    );
    assert_eq!(
        line,
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=0, ptr=null}, desc={rootSig=present, csBytes=128, nodeMask=0x0, cachedPso=null, flags=0x0}, riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}, ppPipelineState=present) -> hr=0x00000000 (S_OK)"
    );
    assert!(!line.contains("1111"));
    assert!(!line.contains("2222"));
    assert!(!line.contains("5555"));
    assert!(!line.contains("6666"));
    assert!(!line.contains("7777"));
    assert!(!line.contains("8888"));

    let bogus = bogus_guid();
    let present_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: std::ptr::null_mut(),
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: std::ptr::null(),
            byte_length: 7,
        },
        node_mask: 3,
        cached_pso: 0x9999_aaaa_bbbb_ccccusize as *const c_void,
        cached_pso_size: 4096,
        flags: 0x5,
    };
    let present_line = format_xbox_create_compute_pipeline_state_x_trace(
        std::ptr::null_mut(),
        2,
        true,
        Some(present_desc),
        Some(&bogus),
        false,
        E_NOTIMPL,
    );
    assert_eq!(
        present_line,
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x0, extensions={count=2, ptr=present}, desc={rootSig=null, csBytes=7, nodeMask=0x3, cachedPso=present, flags=0x5}, riid=unknown {01234567-89ab-cdef-0102-030405060708}, ppPipelineState=null) -> hr=0x80004001 (E_NOTIMPL)"
    );
    assert!(!present_line.contains("9999"));
    assert!(!present_line.contains("aaaa"));

    let none_line = format_xbox_create_compute_pipeline_state_x_trace(
        this, 0, false, None, None, false, E_POINTER,
    );
    assert_eq!(
        none_line,
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=0, ptr=null}, desc=none, riid=null, ppPipelineState=null) -> hr=0x80004003 (E_POINTER)"
    );

    for (hr, hr_text) in [
        (E_INVALIDARG, "0x80070057 (E_INVALIDARG)"),
        (E_FAIL, "0x80004005 (E_FAIL)"),
        (E_NOINTERFACE, "0x80004002 (E_NOINTERFACE)"),
    ] {
        let line = format_xbox_create_compute_pipeline_state_x_trace(
            this,
            1,
            true,
            Some(desc),
            Some(&IID_ID3D12OBJECT),
            true,
            hr,
        );
        assert!(line.ends_with(&format!("-> hr={hr_text}")));
        assert!(line.contains("riid=ID3D12Object {"));
    }
}

fn run_xbox_first_child() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = make_ctx(host);
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_device_ptr(&ctx);
    let nyxs = build_nyxs_compute();
    let rs_ptr = create_root_signature(dev_ptr, nyxs_root_params());
    let desc = compute_desc(rs_ptr, &nyxs);
    let f62 = slot62_fn(dev_ptr);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        call_slot62_raw(
            f62,
            dev_ptr,
            &desc,
            0,
            std::ptr::null(),
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    assert_eq!(unsafe { com_release(out) }, 0);
    assert_eq!(unsafe { com_release(rs_ptr) }, 0);
    for _ in 0..70 {
        let mut bad_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            call_slot62_raw(
                f62,
                0xDEAD_BEEFusize as *mut c_void,
                0x1usize as *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
                1,
                0x1usize as *const c_void,
                1usize as *const GUID,
                &mut bad_out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(bad_out.is_null());
    }
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

fn run_windows_first_child() {
    // First call slot 62 on a Windows-origin device in its own isolated context.
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = make_ctx(host);
        let guard = ctx.enter();
        let wdev = create_windows_device_ptr(&ctx);
        let f62 = slot62_fn(wdev);
        let out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe { f62(wdev, 0x1usize, 0x1usize, 0x1usize, 0x1usize, 0x1usize) };
        assert_eq!(hr, E_NOTIMPL);
        assert_eq!(out, 0xDEAD_BEEFusize as *mut c_void);
        let mut preserved: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            f62(
                wdev,
                0,
                0,
                0,
                (&mut preserved as *mut *mut c_void) as usize,
                0,
            )
        };
        assert_eq!(hr, E_NOTIMPL);
        assert_eq!(preserved, 0xDEAD_BEEFusize as *mut c_void);
        assert_eq!(unsafe { com_release(wdev) }, 0);
        drop(guard);
    }
    // Then a valid Xbox-origin slot 62 call still emits its dedicated trace line.
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = make_ctx(host);
        let guard = ctx.enter();
        let xdev = create_xbox_device_ptr(&ctx);
        let nyxs = build_nyxs_compute();
        let rs_ptr = create_root_signature(xdev, nyxs_root_params());
        let desc = compute_desc(rs_ptr, &nyxs);
        let f62 = slot62_fn(xdev);
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            call_slot62_raw(
                f62,
                xdev,
                &desc,
                0,
                std::ptr::null(),
                &IID_ID3D12PIPELINE_STATE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(unsafe { com_release(rs_ptr) }, 0);
        assert_eq!(unsafe { com_release(xdev) }, 0);
        drop(guard);
    }
}

#[test]
fn slot62_trace_child_mode() {
    let Ok(mode) = std::env::var("NYXIA_SLOT62_TRACE_CHILD") else {
        return;
    };
    match mode.as_str() {
        "xbox_first" => run_xbox_first_child(),
        "windows_first" => run_windows_first_child(),
        other => panic!("unknown slot-62 trace child mode {other}"),
    }
    println!("SLOT62_TRACE_CHILD_RAN");
}

fn run_trace_child(exe: &std::path::Path, mode: &str, enabled: bool) -> String {
    let mut command = Command::new(exe);
    command
        .args([
            "--exact",
            "slot62_trace_child_mode",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("NYXIA_SLOT62_TRACE_CHILD", mode);
    if enabled {
        command.env("NYXIA_TRACE_D3D12", "1");
    } else {
        command.env_remove("NYXIA_TRACE_D3D12");
    }
    let output = command.output().expect("spawn slot-62 trace child");
    assert!(
        output.status.success(),
        "slot-62 trace child failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn slot62_trace_enabled_xbox_first_capped_and_first_hit_once() {
    let exe = std::env::current_exe().expect("current test executable");
    let text = run_trace_child(&exe, "xbox_first", true);
    assert!(text.contains("SLOT62_TRACE_CHILD_RAN"));

    let dedicated_marker = "[nyxia-d3d12] CreateComputePipelineStateX(slot=62,";
    assert_eq!(text.matches(dedicated_marker).count(), 64);
    assert_eq!(
        text.matches("ID3D12Device.slot[62] CreateComputePipelineStateX")
            .count(),
        1
    );
    assert_eq!(text.matches("ID3D12Device.slot[62]").count(), 1);

    let first_line = text
        .lines()
        .find(|line| line.contains(dedicated_marker))
        .expect("first dedicated slot-62 trace line");
    assert!(first_line.contains("extensions={count=0, ptr=null}"));
    assert!(first_line.contains("desc={rootSig=present, csBytes="));
    assert!(first_line.contains("nodeMask=0x0, cachedPso=null, flags=0x0}"));
    assert!(first_line.contains("riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}"));
    assert!(first_line.contains("ppPipelineState=present"));
    assert!(first_line.ends_with("-> hr=0x00000000 (S_OK)"));

    let dedicated_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains(dedicated_marker))
        .collect();
    for line in &dedicated_lines[1..] {
        assert!(line.contains("extensions={count=1, ptr=present}"));
        assert!(line.contains("desc=none"));
        assert!(line.contains("riid=null"));
        assert!(line.contains("ppPipelineState=present"));
        assert!(line.ends_with("-> hr=0x80070057 (E_INVALIDARG)"));
    }
}

#[test]
fn slot62_trace_disabled_silent() {
    let exe = std::env::current_exe().expect("current test executable");
    let text = run_trace_child(&exe, "xbox_first", false);
    assert!(text.contains("SLOT62_TRACE_CHILD_RAN"));
    assert!(!text.contains("[nyxia-d3d12]"));
    assert_eq!(
        text.matches("CreateComputePipelineStateX(slot=62,").count(),
        0
    );
}

#[test]
fn slot62_trace_enabled_windows_first_first_hit_names_state_object_only() {
    let exe = std::env::current_exe().expect("current test executable");
    let text = run_trace_child(&exe, "windows_first", true);
    assert!(text.contains("SLOT62_TRACE_CHILD_RAN"));

    assert_eq!(text.matches("ID3D12Device.slot[62]").count(), 1);
    assert_eq!(
        text.matches("ID3D12Device.slot[62] CreateStateObject")
            .count(),
        1
    );
    assert_eq!(
        text.matches("ID3D12Device.slot[62] CreateComputePipelineStateX")
            .count(),
        0
    );
    let dedicated_marker = "[nyxia-d3d12] CreateComputePipelineStateX(slot=62,";
    assert_eq!(text.matches(dedicated_marker).count(), 1);
    assert!(text.contains("ppPipelineState=present"));
    assert!(text.contains("-> hr=0x00000000 (S_OK)"));
}
