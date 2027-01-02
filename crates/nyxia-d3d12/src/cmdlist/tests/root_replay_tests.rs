//! Counting-host tests for per-parameter root flushing, lock-free written-slot tracking, and
//! zero-allocation range/parameter reuse.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, RwLock};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, PrimitiveTopology, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage, TableRange,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, Format, MemoryClass, TextureDesc};
use gantry_host_api::{HostGpu, RootSignatureId};

use super::*;
use crate::cmdlist::draws::{
    cmd_dispatch, cmd_draw_instanced, cmd_ia_set_primitive_topology, cmd_om_set_render_targets,
    cmd_rs_set_scissor_rects, cmd_rs_set_viewports, cmd_set_pipeline_state,
};
use crate::cmdlist::indirect::cmd_execute_indirect;
use crate::cmdlist::recording::{ReplayOpRef, RootDirtySet, ensure_table_ranges_written};
use crate::cmdlist::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_descriptor_table,
    cmd_set_compute_root_signature, cmd_set_compute_root_unordered_access_view,
    cmd_set_descriptor_heaps, cmd_set_graphics_root_32bit_constant,
    cmd_set_graphics_root_32bit_constants, cmd_set_graphics_root_constant_buffer_view,
    cmd_set_graphics_root_descriptor_table, cmd_set_graphics_root_shader_resource_view,
    cmd_set_graphics_root_signature, fill_table_descriptor_ranges,
};
use crate::com::{IID_ID3D12COMMAND_SIGNATURE, IUnknownVtbl, S_OK};
use crate::device::create_device;
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DescriptorRegistry, HeapCpuBacking,
    OwnedHeapBacking, encode_gpu_handle, new_descriptor_heap, try_alloc_descriptor_heap_storage,
};
use crate::host_handle::DeferredHostHandleReaper;
use crate::pipeline::{
    GraphicsPipelineTemplate, GraphicsVariantCache, new_compute_pipeline_with_root_params,
    new_graphics_pipeline_with_root_params,
};
use crate::resource::{
    DeferredBufferReaper, DeviceTimeline, ResourceHandle, UploadTracker, new_resource,
};
use crate::root_sig::{RootParamMeta, new_root_signature};
use crate::rt_control::{DiagPsbUmaMode, RtControlConfig, RtControlState};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_SIGNATURE_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_INDIRECT_ARGUMENT_CONSTANT, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_UNION, D3D12_RECT, D3D12_RESOURCE_DESC, D3D12_VIEWPORT,
};

const CONST0: [u32; 4] = [11, 22, 33, 44];
const CONST1: [u32; 2] = [55, 66];

struct RootReplayEnv {
    host: Arc<ReplayTestHost>,
    host_dyn: Arc<dyn HostGpu>,
    dev: crate::com::ComPtr<crate::device::ID3D12Device>,
    cl: crate::com::ComPtr<ID3D12GraphicsCommandList>,
    rs_a: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    rs_b: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    gfx_pso_a: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    gfx_pso_b: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    cs_pso_a: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    cs_pso_b: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
    host_heap: DescriptorHeapId,
    table_a: D3D12_GPU_DESCRIPTOR_HANDLE,
    table_b: D3D12_GPU_DESCRIPTOR_HANDLE,
    cbv_a: u64,
    cbv_b: u64,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    _rtv_heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
}

fn build_signature(
    host: &Arc<dyn HostGpu>,
    const1_dwords: u32,
    table_count: u32,
) -> (
    RootSignatureId,
    Vec<RootParamMeta>,
    crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
) {
    let ranges = [TableRange::new(
        DescriptorKind::ShaderResourceView,
        table_count,
    )];
    let id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: const1_dwords,
            },
            RootParameter::Cbv {
                shader_register: 2,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &ranges,
            },
        ]))
        .expect("create root signature");
    let params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: const1_dwords,
        },
        RootParamMeta::Cbv {
            shader_register: 2,
            register_space: 0,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: ranges.to_vec(),
        },
    ];
    let rs = new_root_signature(Arc::clone(host), id, params.clone(), Vec::new());
    (id, params, rs)
}

fn build_graphics_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: RootSignatureId,
    params: Vec<RootParamMeta>,
) -> crate::com::ComPtr<crate::pipeline::ID3D12PipelineState> {
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0x0723_0203u32]),
        Arc::new(vec![0x0723_0203u32]),
        Vec::new(),
        Vec::new(),
        vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
        None,
        gantry_host_api::pipeline::DepthState::default(),
        gantry_host_api::pipeline::RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        GraphicsVariantCache::new(),
        // A variant for another topology is made at the draw, and needs an owner to belong to.
        Some(Arc::new(
            crate::host_handle::OwnedRootSignature::new_detached(Arc::clone(host), rs_id),
        )),
    );
    new_graphics_pipeline_with_root_params(Arc::clone(host), tmpl, params)
}

fn build_compute_pso(
    host: &Arc<dyn HostGpu>,
    rs_id: RootSignatureId,
    params: Vec<RootParamMeta>,
) -> crate::com::ComPtr<crate::pipeline::ID3D12PipelineState> {
    let cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("create compute pipeline");
    new_compute_pipeline_with_root_params(Arc::clone(host), cs_id, params)
}

fn new_env() -> RootReplayEnv {
    let mut host = ReplayTestHost::new();
    host.features.descriptor_heap_roots = true;
    let host = Arc::new(host);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&host_dyn));
    let descriptors = Arc::clone(&dev.state.descriptors);

    let host_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("host descriptor heap");
    let (storage, _) = try_alloc_descriptor_heap_storage(16).expect("storage");
    let heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Empty; 16],
    )
    .expect("shader-visible heap");
    let table_a = encode_gpu_handle(heap.state.heap_id, 2);
    let table_b = encode_gpu_handle(heap.state.heap_id, 6);

    let buf_a = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("cbv a");
    let buf_b = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("cbv b");
    let cbv_a = host_dyn.buffer_address(buf_a).expect("addr a");
    let cbv_b = host_dyn.buffer_address(buf_b).expect("addr b");

    let target = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rtv texture");
    let view = host_dyn
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            target,
            Format::R8G8B8A8Unorm,
        ))
        .expect("rtv view");
    let (rtv_storage, _) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
    let rtv_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        },
        None,
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(rtv_storage)),
        vec![CpuDescriptorSlot::Rtv {
            view,
            texture: target,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };

    let (rs_a_id, params_a, rs_a) = build_signature(&host_dyn, 2, 4);
    let (rs_b_id, params_b, rs_b) = build_signature(&host_dyn, 4, 2);

    let gfx_pso_a = build_graphics_pso(&host_dyn, rs_a_id, params_a.clone());
    let gfx_pso_b = build_graphics_pso(&host_dyn, rs_b_id, params_b.clone());
    let cs_pso_a = build_compute_pso(&host_dyn, rs_a_id, params_a);
    let cs_pso_b = build_compute_pso(&host_dyn, rs_b_id, params_b);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        descriptors,
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");

    RootReplayEnv {
        host,
        host_dyn,
        dev,
        cl,
        rs_a,
        rs_b,
        gfx_pso_a,
        gfx_pso_b,
        cs_pso_a,
        cs_pso_b,
        heap,
        host_heap,
        table_a,
        table_b,
        cbv_a,
        cbv_b,
        rtv,
        _rtv_heap: rtv_heap,
    }
}

impl RootReplayEnv {
    fn clear_host_calls(&self) {
        self.host.root_constant_calls.lock().unwrap().clear();
        self.host.root_descriptor_calls.lock().unwrap().clear();
        self.host.table_calls.lock().unwrap().clear();
        self.host.write_descriptor_calls.lock().unwrap().clear();
    }

    fn bind_graphics_all(&self) {
        let list = self.cl.as_void_ptr();
        let heaps = [self.heap.as_void_ptr()];
        let viewport = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = D3D12_RECT {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        };
        // SAFETY: Live command list, heap, signature, pipeline, and view handles.
        unsafe {
            cmd_set_descriptor_heaps(list, 1, heaps.as_ptr());
            cmd_set_graphics_root_signature(list, self.rs_a.as_void_ptr());
            cmd_set_pipeline_state(list, self.gfx_pso_a.as_void_ptr());
            cmd_rs_set_viewports(list, 1, &viewport);
            cmd_rs_set_scissor_rects(list, 1, &scissor);
            cmd_om_set_render_targets(list, 1, &self.rtv, 0, std::ptr::null());
            cmd_set_graphics_root_32bit_constants(list, 0, 4, CONST0.as_ptr().cast(), 0);
            cmd_set_graphics_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
            cmd_set_graphics_root_constant_buffer_view(list, 2, self.cbv_a);
            cmd_set_graphics_root_descriptor_table(list, 3, self.table_a);
        }
    }

    fn bind_compute_all(&self) {
        let list = self.cl.as_void_ptr();
        let heaps = [self.heap.as_void_ptr()];
        // SAFETY: Live command list, heap, signature, and pipeline handles.
        unsafe {
            cmd_set_descriptor_heaps(list, 1, heaps.as_ptr());
            cmd_set_compute_root_signature(list, self.rs_a.as_void_ptr());
            cmd_set_pipeline_state(list, self.cs_pso_a.as_void_ptr());
            cmd_set_compute_root_32bit_constants(list, 0, 4, CONST0.as_ptr().cast(), 0);
            cmd_set_compute_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
            cmd_set_compute_root_constant_buffer_view(list, 2, self.cbv_a);
            cmd_set_compute_root_descriptor_table(list, 3, self.table_a);
        }
    }

    fn assert_full_replay(&self, label: &str) {
        let refused = format!("{:?}", self.cl.state.recording.lock().unwrap().last_error);
        assert_eq!(refused, "None", "{label}: the list refused a call");
        let rcs = self.host.root_constant_calls.lock().unwrap();
        let rds = self.host.root_descriptor_calls.lock().unwrap();
        let tbls = self.host.table_calls.lock().unwrap();
        assert_eq!(rcs.len(), 2, "{label}: expected both constant params");
        assert!(
            rcs.iter().any(|(p, _)| *p == 0) && rcs.iter().any(|(p, _)| *p == 1),
            "{label}: missing constant param in {rcs:?}"
        );
        assert_eq!(rds.len(), 1, "{label}: expected root descriptor param 2");
        assert_eq!(rds[0].parameter, 2, "{label}: wrong descriptor param");
        assert_eq!(tbls.len(), 1, "{label}: expected descriptor table param 3");
        assert_eq!(tbls[0].1, 3, "{label}: wrong table param");
    }
}

#[test]
fn one_changed_constant_sends_one_host_call_graphics_and_compute() {
    let env = new_env();
    let list = env.cl.as_void_ptr();

    // Graphics phase: first draw sends all 4 bound root parameters.
    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    env.assert_full_replay("graphics initial draw");

    // Changing one constant sends ONLY that one constant call (0 descriptor/table/write calls).
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_32bit_constant(list, 0, 99, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert_eq!(
        *env.host.root_constant_calls.lock().unwrap(),
        vec![(0, vec![99, 22, 33, 44])],
        "only changed root constant param 0 must be sent"
    );
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());
    assert!(env.host.write_descriptor_calls.lock().unwrap().is_empty());

    // Setting the exact same constant value sends zero host calls.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_32bit_constant(list, 0, 99, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // Changing only the root descriptor sends ONLY param 2.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_constant_buffer_view(list, 2, env.cbv_b);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert_eq!(env.host.root_descriptor_calls.lock().unwrap().len(), 1);
    assert_eq!(
        env.host.root_descriptor_calls.lock().unwrap()[0].address,
        env.cbv_b
    );
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // Changing only the descriptor table sends ONLY param 3.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_descriptor_table(list, 3, env.table_b);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);
    assert_eq!(env.host.table_calls.lock().unwrap()[0].1, 3);

    // Compute phase: initial dispatch sends all 4; changing one constant sends ONLY 1 call.
    env.clear_host_calls();
    env.bind_compute_all();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    env.assert_full_replay("compute initial dispatch");

    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 1, 777, 1);
        cmd_dispatch(list, 1, 1, 1);
    }
    assert_eq!(
        *env.host.root_constant_calls.lock().unwrap(),
        vec![(1, vec![55, 777])],
        "only changed compute root constant param 1 must be sent"
    );
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());
}

#[test]
fn param_index_64_or_above_replays_all_bindings() {
    let mut dirty = RootDirtySet::default();
    assert!(!dirty.is_dirty());
    dirty.mark_param(63);
    assert!(dirty.is_dirty());
    assert!(!dirty.is_all());
    assert!(dirty.contains(63));
    assert!(!dirty.contains(0));

    dirty.mark_param(64);
    assert!(dirty.is_all());
    assert!(dirty.contains(0));
    assert!(dirty.contains(63));
    assert!(dirty.contains(64));
    assert!(dirty.contains(100));

    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs_params: Vec<RootParameter<'_>> = (0..65)
        .map(|i| RootParameter::Constants {
            shader_register: i,
            register_space: 0,
            dword_count: 1,
        })
        .collect();
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&rs_params))
        .expect("65-param root signature");
    let cs_id = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pipeline");
    let cmd = host_dyn
        .create_command_list(CommandListKind::Compute)
        .expect("cmd");
    host_dyn.begin_command_list(cmd).expect("begin");
    host_dyn.bind_compute_pipeline(cmd, cs_id).expect("bind");

    let mut phase = PhaseRootState::default();
    phase.constants.insert(0, vec![1]);
    phase.constants.insert(63, vec![2]);
    phase.constants.insert(64, vec![3]);
    phase.mark_all_dirty();

    let first_dirty = phase.dirty;
    phase
        .flush_dirty_with_bound_tables(
            &*host_dyn,
            cmd,
            CommandListKind::Compute,
            "compute",
            None,
            None,
            None,
            None,
            0,
            false,
            first_dirty,
            None,
        )
        .expect("first flush");
    assert_eq!(host.root_constant_calls.lock().unwrap().len(), 3);

    // Changing param 63 alone sends only param 63.
    host.root_constant_calls.lock().unwrap().clear();
    phase.constants.insert(63, vec![20]);
    phase.mark_param_dirty(63);
    let d63 = phase.dirty;
    phase
        .flush_dirty_with_bound_tables(
            &*host_dyn,
            cmd,
            CommandListKind::Compute,
            "compute",
            None,
            None,
            None,
            None,
            0,
            false,
            d63,
            None,
        )
        .expect("flush 63");
    assert_eq!(
        *host.root_constant_calls.lock().unwrap(),
        vec![(63, vec![20])]
    );

    // Changing param 64 promotes to `all` and replays 0, 63, and 64.
    host.root_constant_calls.lock().unwrap().clear();
    phase.constants.insert(64, vec![30]);
    phase.mark_param_dirty(64);
    assert!(phase.dirty.is_all());
    let d64 = phase.dirty;
    phase
        .flush_dirty_with_bound_tables(
            &*host_dyn,
            cmd,
            CommandListKind::Compute,
            "compute",
            None,
            None,
            None,
            None,
            0,
            false,
            d64,
            None,
        )
        .expect("flush 64");
    assert_eq!(host.root_constant_calls.lock().unwrap().len(), 3);

    host_dyn.end_command_list(cmd).expect("end");
    host_dyn.destroy_command_list(cmd);
}

#[test]
fn full_replay_after_segment_pipeline_topology_root_sig_resubmit_and_inspect() {
    let env = new_env();
    let list = env.cl.as_void_ptr();

    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };

    // 1. Interleaved graphics -> compute -> graphics stays on one Direct segment with zero
    // redundant graphics root pushes.
    env.bind_compute_all();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // 1b. An actual segment split must replay all graphics bindings.
    {
        let mut rec = env.cl.state.recording.lock().unwrap();
        rec.seal_segment_before_next_work = true;
    }
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    env.assert_full_replay("after segment split back to graphics");

    // 2. Pipeline switch to a different layout must replay all bindings.
    env.clear_host_calls();
    // SAFETY: Live command list and pipeline.
    unsafe {
        cmd_set_pipeline_state(list, env.gfx_pso_b.as_void_ptr());
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    env.assert_full_replay("after graphics pipeline layout change");
    assert_eq!(
        env.host.table_calls.lock().unwrap()[0].2,
        vec![DescriptorRange::new(env.host_heap, 2, 2)],
        "kept range buffer must adapt descriptor table length to the new PSO layout"
    );

    // 3. Topology variant change (TriangleList -> LineList) binds a new host variant and must
    //    replay all bindings.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_ia_set_primitive_topology(list, D3D_PRIMITIVE_TOPOLOGY_LINELIST);
        cmd_draw_instanced(list, 2, 1, 0, 0);
    }
    env.assert_full_replay("after topology variant change");

    // 4. Compute pipeline switch to a different layout must replay all compute bindings.
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    env.clear_host_calls();
    // SAFETY: Live command list and compute pipeline.
    unsafe {
        cmd_set_pipeline_state(list, env.cs_pso_b.as_void_ptr());
        cmd_dispatch(list, 1, 1, 1);
    }
    env.assert_full_replay("after compute pipeline layout change");

    // 5. Root signature change drops bindings and marks dirty as `all`; redundant same-signature
    //    set keeps bindings without replaying unchanged params.
    // SAFETY: Live command list and root signatures.
    unsafe {
        cmd_set_graphics_root_signature(list, env.rs_b.as_void_ptr());
    }
    {
        let rec = env.cl.state.recording.lock().unwrap();
        assert!(rec.graphics_root.dirty.is_all());
        assert!(!rec.graphics_root.has_bindings());
    }
    // Re-bind graphics under rs_a on a fresh final segment, draw once, change 1 constant, draw a
    // second time, close, resubmit via `materialize_replay_segments`, and check frame-inspection
    // heap collection.
    {
        let mut rec = env.cl.state.recording.lock().unwrap();
        rec.seal_segment_before_next_work = true;
    }
    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe {
        cmd_draw_instanced(list, 3, 1, 0, 0);
        cmd_set_graphics_root_signature(list, env.rs_a.as_void_ptr());
        cmd_set_graphics_root_32bit_constant(list, 0, 1234, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
        assert_eq!(cmd_close(list), S_OK);
    }

    // Frame inspection: heap lookup over the recorded ops still resolves the bound heap even
    // though the second draw omitted the unchanged `SetDescriptorTable` op.
    {
        let rec = env.cl.state.recording.lock().unwrap();
        let last_ops = rec
            .replay_log
            .last_segment_ops()
            .expect("final graphics segment");
        let heaps = env.cl.state.collect_heaps_for_ops(last_ops, &rec);
        assert!(
            heaps.contains_key(&env.host_heap),
            "frame inspection must still resolve heap for persistent table bindings"
        );
        let table_ops = last_ops
            .iter()
            .filter(|op| matches!(op, ReplayOpRef::SetDescriptorTable { parameter: 3, .. }))
            .count();
        assert_eq!(
            table_ops, 1,
            "unchanged table must not be re-emitted on draw 2"
        );
    }

    // Resubmission replay: final segment replays all 4 bindings before draw 1, and only the
    // updated constant param 0 before draw 2.
    env.clear_host_calls();
    let replayed = env.cl.state.materialize_replay_segments().expect("replay");
    let last_replayed = *replayed.last().expect("replayed graphics segment");
    let ops = env.host.ops_for(last_replayed);
    let draw_positions: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, &op)| (op == "draw").then_some(i))
        .collect();
    assert_eq!(
        draw_positions.len(),
        2,
        "expected 2 replayed draws: {ops:?}"
    );
    let before_draw1 = &ops[..draw_positions[0]];
    assert!(before_draw1.contains(&"set_root_constants"));
    assert!(before_draw1.contains(&"set_root_descriptor"));
    assert!(before_draw1.contains(&"set_descriptor_table"));
    let between_draws = &ops[draw_positions[0] + 1..draw_positions[1]];
    assert_eq!(
        between_draws,
        &["set_root_constants"],
        "resubmitted list must replay only the changed constant between draw 1 and draw 2"
    );
    for id in replayed {
        env.host_dyn.destroy_command_list(id);
    }
}

#[test]
fn execute_indirect_multi_arg_sends_only_changed_root_constants() {
    let env = new_env();
    let list = env.cl.as_void_ptr();
    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };

    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        },
    ];
    let stride = 20u32;
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: stride,
        num_argument_descs: args.len() as u32,
        p_argument_descs: args.as_ptr(),
        node_mask: 0,
    };
    let mut cmd_sig: *mut c_void = std::ptr::null_mut();
    // SAFETY: Live device, valid desc, live root signature.
    let hr = unsafe {
        ((*env.dev.vtbl).create_command_signature)(
            env.dev.as_void_ptr(),
            &desc,
            env.rs_a.as_void_ptr(),
            &IID_ID3D12COMMAND_SIGNATURE,
            &mut cmd_sig,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!cmd_sig.is_null());

    // Build 3 indirect commands in an Upload buffer: constants 101, 102, 103 + Draw(3, 1, 0, 0).
    let tracker = UploadTracker::default();
    let buf_id = env
        .host_dyn
        .create_buffer(
            &BufferDesc::new(
                u64::from(stride) * 3,
                BufferUsage {
                    copy_source: true,
                    indirect: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("indirect arg buf");
    {
        let mut mapped = env
            .host_dyn
            .map_buffer(buf_id, 0, u64::from(stride) * 3)
            .expect("map");
        for (i, val) in [101u32, 102, 103].into_iter().enumerate() {
            let mut rec = [0u8; 20];
            rec[0..4].copy_from_slice(&val.to_le_bytes());
            rec[4..8].copy_from_slice(&3u32.to_le_bytes());
            rec[8..12].copy_from_slice(&1u32.to_le_bytes());
            mapped
                .write((i as u64) * u64::from(stride), &rec)
                .expect("write cmd");
        }
        env.host_dyn.unmap_buffer(mapped);
    }
    let arg_res = new_resource(
        Arc::clone(&env.host_dyn),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(u64::from(stride) * 3, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        env.host_dyn.buffer_address(buf_id).expect("addr"),
        &tracker,
    );

    env.clear_host_calls();
    // SAFETY: Live command list, command signature, and argument buffer.
    unsafe {
        cmd_execute_indirect(
            list,
            cmd_sig,
            3,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }

    let rcs = env.host.root_constant_calls.lock().unwrap().clone();
    assert_eq!(
        rcs,
        vec![
            (0, vec![101, 22, 33, 44]),
            (0, vec![102, 22, 33, 44]),
            (0, vec![103, 22, 33, 44]),
        ],
        "ExecuteIndirect must flush only the mutated constant parameter per command"
    );
    assert!(
        env.host.root_descriptor_calls.lock().unwrap().is_empty(),
        "unchanged root descriptor must not replay during multi-arg ExecuteIndirect"
    );
    assert!(
        env.host.table_calls.lock().unwrap().is_empty(),
        "unchanged descriptor table must not replay during multi-arg ExecuteIndirect"
    );

    // SAFETY: Release COM command signature created above.
    unsafe {
        let vtbl = *(cmd_sig as *const *const IUnknownVtbl);
        ((*vtbl).release)(cmd_sig);
    }
}

#[test]
fn never_written_and_re_emptied_slots_receive_null_descriptors_while_written_ranges_fast_path() {
    let env = new_env();
    let list = env.cl.as_void_ptr();
    let dst_entry = Arc::clone(&env.heap.state.entry);
    let tracker = dst_entry.written_slots().expect("host-backed tracker");
    assert!(!tracker.all_written());
    assert_eq!(tracker.unwritten_count(), 16);

    // First draw over never-written slots [2..6) writes 4 null descriptors to host.
    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    {
        let writes = env.host.write_descriptor_calls.lock().unwrap();
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].0, env.host_heap);
        assert_eq!(writes[0].1, 2);
        assert_eq!(
            writes[0].2,
            vec![Descriptor::Buffer(BufferView::raw(0, 0)); 4]
        );
    }
    assert!(tracker.range_all_written(2, 4));
    assert!(!tracker.all_written());
    assert_eq!(tracker.unwritten_count(), 12);

    // Rebinding the same written table range emits zero `write_descriptors` calls.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_descriptor_table(list, 3, env.table_a);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert!(env.host.write_descriptor_calls.lock().unwrap().is_empty());

    // Populate the remaining slots [0..2) and [6..16) -> whole heap reaches `all_written`.
    ensure_table_ranges_written(
        &*env.host_dyn,
        &dst_entry,
        &[
            DescriptorRange::new(env.host_heap, 0, 2),
            DescriptorRange::new(env.host_heap, 6, 10),
        ],
    )
    .expect("fill remaining slots");
    assert!(tracker.all_written());
    assert_eq!(tracker.unwritten_count(), 0);

    // Copy an `Empty` slot from a CPU staging heap onto slot 3 of the shader-visible heap.
    let src_host_heap = env
        .host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("src host heap");
    let (src_storage, _) = try_alloc_descriptor_heap_storage(4).expect("src storage");
    let src_heap = new_descriptor_heap(
        Arc::clone(&env.host_dyn),
        Arc::clone(&env.dev.state.descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        },
        Some(src_host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(src_storage)),
        vec![CpuDescriptorSlot::Empty; 4],
    )
    .expect("src heap");
    let dst_slot_3 = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: dst_entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT,
    };
    let src_slot_0 = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: src_heap.state.entry.cpu_base(),
    };
    // SAFETY: Live device and registered CPU descriptor handles.
    unsafe {
        ((*env.dev.vtbl).copy_descriptors_simple)(
            env.dev.as_void_ptr(),
            1,
            dst_slot_3,
            src_slot_0,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert!(!tracker.all_written());
    assert_eq!(tracker.unwritten_count(), 1);
    assert!(!tracker.range_all_written(2, 4));
    assert!(tracker.range_all_written(0, 2));
    assert!(tracker.range_all_written(4, 12));

    // Rebinding table [2..6) and drawing MUST refill slot 3 with a null descriptor.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_descriptor_table(list, 3, env.table_a);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    {
        let writes = env.host.write_descriptor_calls.lock().unwrap();
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].0, env.host_heap);
        assert_eq!(writes[0].1, 3);
        assert_eq!(writes[0].2, vec![Descriptor::Buffer(BufferView::raw(0, 0))]);
    }
    assert!(tracker.all_written());
    assert_eq!(tracker.unwritten_count(), 0);
}

#[test]
fn shared_pso_params_and_kept_range_buffer_avoid_clone_and_reallocation() {
    let env = new_env();
    let list = env.cl.as_void_ptr();

    // First bind shares the PSO's `Arc<Vec<RootParamMeta>>` without cloning the Vec.
    // SAFETY: Live command list and pipeline.
    unsafe { cmd_set_pipeline_state(list, env.gfx_pso_a.as_void_ptr()) };
    let pso_arc = env
        .gfx_pso_a
        .state
        .root_params
        .as_ref()
        .expect("pso root_params");
    {
        let rec = env.cl.state.recording.lock().unwrap();
        let bound_arc = rec
            .graphics_root
            .pso_params
            .as_ref()
            .expect("bound pso_params");
        assert!(Arc::ptr_eq(pso_arc, bound_arc));
    }
    let count_before = Arc::strong_count(pso_arc);
    // Redundant bind of the same PSO leaves the Arc pointer and strong count untouched.
    // SAFETY: Live command list and pipeline.
    unsafe { cmd_set_pipeline_state(list, env.gfx_pso_a.as_void_ptr()) };
    assert_eq!(Arc::strong_count(pso_arc), count_before);

    // `fill_table_descriptor_ranges` matches `coalesce_host_table_ranges` and reuses `out`.
    let mut kept = Vec::with_capacity(4);
    let kept_ptr = kept.as_ptr();
    let kept_cap = kept.capacity();

    let multi_view = [
        TableRange::new(DescriptorKind::ConstantBufferView, 2),
        TableRange::new(DescriptorKind::ShaderResourceView, 3),
        TableRange::new(DescriptorKind::UnorderedAccessView, 1),
    ];
    assert!(fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        16,
        2,
        &multi_view,
        &mut kept,
    ));
    assert_eq!(kept, vec![DescriptorRange::new(env.host_heap, 2, 6)]);
    assert_eq!(kept.as_ptr(), kept_ptr);
    assert_eq!(kept.capacity(), kept_cap);

    let sampler_ranges = [TableRange::new(DescriptorKind::Sampler, 4)];
    assert!(fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        8,
        1,
        &sampler_ranges,
        &mut kept,
    ));
    assert_eq!(kept, vec![DescriptorRange::new(env.host_heap, 1, 4)]);
    assert_eq!(kept.as_ptr(), kept_ptr);

    // Invalid tables (empty, zero count, mixed, overflow, OOB) fail closed and clear `out`.
    assert!(!fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        16,
        0,
        &[],
        &mut kept,
    ));
    assert!(kept.is_empty());
    assert!(!fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        16,
        0,
        &[TableRange::new(DescriptorKind::ShaderResourceView, 0)],
        &mut kept,
    ));
    assert!(!fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        16,
        0,
        &[
            TableRange::new(DescriptorKind::ShaderResourceView, 1),
            TableRange::new(DescriptorKind::Sampler, 1),
        ],
        &mut kept,
    ));
    assert!(!fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        u32::MAX,
        0,
        &[
            TableRange::new(DescriptorKind::ShaderResourceView, u32::MAX),
            TableRange::new(DescriptorKind::ShaderResourceView, 1),
        ],
        &mut kept,
    ));
    assert!(!fill_table_descriptor_ranges(
        env.host_heap,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        8,
        5,
        &[TableRange::new(DescriptorKind::ShaderResourceView, 4)],
        &mut kept,
    ));
    assert_eq!(kept.as_ptr(), kept_ptr);
    assert_eq!(kept.capacity(), kept_cap);
}

struct ShadowReplayEnv {
    host: Arc<ReplayTestHost>,
    host_dyn: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    shadow_arena: Arc<ShadowArenaOwner>,
    rt_control: Arc<RtControlState>,
    cl: crate::com::ComPtr<ID3D12GraphicsCommandList>,
    heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
    table_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    slab_va: u64,
    slab_buf: BufferId,
    slab_bda: u64,
    shadow_bda: u64,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    _rtv_heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
}

fn new_shadow_replay_env(slab_size: u64) -> ShadowReplayEnv {
    let mut host = ReplayTestHost::new();
    host.features.descriptor_heap_roots = true;
    let host = Arc::new(host);
    let host_dyn: Arc<dyn HostGpu> = host.clone();

    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host_dyn),
            Arc::clone(&buffer_addrs),
            Arc::clone(&buf_reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let descriptors = Arc::new(DescriptorRegistry::new());

    let host_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .expect("shadow host heap");
    let (heap_storage, _) = try_alloc_descriptor_heap_storage(8).expect("heap storage");
    let heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(heap_storage)),
        vec![CpuDescriptorSlot::Empty; 8],
    )
    .expect("shader-visible heap");
    let table_handle = encode_gpu_handle(heap.state.heap_id, 0);

    let slab_va = 0x7300_0000u64;
    let slab_buf = host_dyn
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    constant: true,
                    shader_read: true,
                    unordered_access: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab buf");
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let slab_bda = host_dyn.buffer_address(slab_buf).expect("slab bda");
    let _ = shadow_arena.ensure_shadow(slab_buf).expect("ensure shadow");
    let shadow_bda = shadow_arena
        .get(slab_buf)
        .expect("shadow entry")
        .resolve_range(0, 4096)
        .expect("chunk 0 bda")
        .0;

    let target = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rtv texture");
    let view = host_dyn
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            target,
            Format::R8G8B8A8Unorm,
        ))
        .expect("rtv view");
    let (rtv_storage, _) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
    let rtv_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        },
        None,
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(rtv_storage)),
        vec![CpuDescriptorSlot::Rtv {
            view,
            texture: target,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };

    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host_dyn),
        descriptors,
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        handle_reaper,
        Some(timeline),
        None,
        Arc::clone(&rt_control),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");
    cl.state.set_shadow_arena(Arc::clone(&shadow_arena));

    ShadowReplayEnv {
        host,
        host_dyn,
        buffer_addrs,
        shadow_arena,
        rt_control,
        cl,
        heap,
        table_handle,
        slab_va,
        slab_buf,
        slab_bda,
        shadow_bda,
        rtv,
        _rtv_heap: rtv_heap,
    }
}

fn build_shadow_signature(
    host: &Arc<dyn HostGpu>,
    descriptor_is_uav: bool,
) -> (
    RootSignatureId,
    Vec<RootParamMeta>,
    crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
) {
    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let desc_param = if descriptor_is_uav {
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }
    } else {
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        }
    };
    let desc_meta = if descriptor_is_uav {
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }
    } else {
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }
    };
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            desc_param,
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &ranges,
            },
        ]))
        .expect("shadow rs");
    let params = vec![
        desc_meta,
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 4,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: ranges.to_vec(),
        },
    ];
    let rs = new_root_signature(Arc::clone(host), rs_id, params.clone(), Vec::new());
    (rs_id, params, rs)
}

impl ShadowReplayEnv {
    fn clear_host_calls(&self) {
        self.host.root_descriptor_calls.lock().unwrap().clear();
        self.host.root_constant_calls.lock().unwrap().clear();
        self.host.table_calls.lock().unwrap().clear();
    }

    fn root_descriptor_tuples(&self) -> Vec<(u32, u64, u64)> {
        self.host
            .root_descriptor_calls
            .lock()
            .unwrap()
            .iter()
            .map(|d| (d.parameter, d.address, d.size))
            .collect()
    }

    fn promote_range(&self, start: u64, len: u64) {
        let scratch = self
            .host_dyn
            .create_command_list(CommandListKind::Compute)
            .expect("scratch cl");
        let _ = self
            .shadow_arena
            .promote_range_to_shadow(
                &*self.host_dyn,
                scratch,
                CommandListKind::Compute,
                self.slab_buf,
                start,
                len,
                PromoteMode::ReadModifyWrite,
            )
            .expect("promote range");
        self.host_dyn.destroy_command_list(scratch);
    }

    fn setup_graphics_om_rs(&self) {
        let list = self.cl.as_void_ptr();
        let viewport = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = D3D12_RECT {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        };
        // SAFETY: Live command list and RTV handle.
        unsafe {
            cmd_rs_set_viewports(list, 1, &viewport);
            cmd_rs_set_scissor_rects(list, 1, &scissor);
            cmd_om_set_render_targets(list, 1, &self.rtv, 0, std::ptr::null());
        }
    }
}

#[test]
fn shadow_arena_single_changed_constant_sends_all_root_arguments_graphics_and_compute() {
    let env = new_shadow_replay_env(65536);
    let _tok = env
        .buffer_addrs
        .insert_placed_extent(env.slab_va, 4096)
        .expect("tok");

    let (cs_rs_id, cs_params, cs_rs) = build_shadow_signature(&env.host_dyn, true);
    let cs_pso = build_compute_pso(&env.host_dyn, cs_rs_id, cs_params);
    let (gfx_rs_id, gfx_params, gfx_rs) = build_shadow_signature(&env.host_dyn, false);
    let gfx_pso = build_graphics_pso(&env.host_dyn, gfx_rs_id, gfx_params);

    let list = env.cl.as_void_ptr();
    let heaps = [env.heap.as_void_ptr()];

    // --- Part A: Compute with ShadowArena ON ---
    // SAFETY: Live command list and D3D12 COM objects.
    unsafe {
        cmd_set_descriptor_heaps(list, 1, heaps.as_ptr());
        cmd_set_compute_root_signature(list, cs_rs.as_void_ptr());
        cmd_set_pipeline_state(list, cs_pso.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(list, 0, env.slab_va);
        cmd_set_compute_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
        cmd_set_compute_root_32bit_constants(list, 2, 4, CONST0.as_ptr().cast(), 0);
        cmd_set_compute_root_descriptor_table(list, 3, env.table_handle);
        cmd_dispatch(list, 1, 1, 1);
    }
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 4096)]
    );
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);
    let gen_after_d1 = env.shadow_arena.generation();

    // Changing only constant param 1 at the same shadow generation must still send ALL 4 root
    // arguments (matching `main`) and record all 4 in `replay_ops`.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 1, 888, 0);
        cmd_dispatch(list, 1, 1, 1);
    }
    assert_eq!(env.shadow_arena.generation(), gen_after_d1);
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 4096)],
        "ShadowArena compute flush must re-send unchanged root descriptor"
    );
    {
        let rcs = env.host.root_constant_calls.lock().unwrap();
        assert_eq!(
            rcs.len(),
            2,
            "ShadowArena compute flush must send both constant params: {rcs:?}"
        );
        assert!(rcs.contains(&(1, vec![888, 66])));
        assert!(rcs.contains(&(2, CONST0.to_vec())));
    }
    {
        let tbls = env.host.table_calls.lock().unwrap();
        assert_eq!(
            tbls.len(),
            1,
            "ShadowArena compute flush must re-send unchanged descriptor table"
        );
        assert_eq!(tbls[0].1, 3);
    }
    {
        let rec = env.cl.state.recording.lock().unwrap();
        let seg_ops = rec.replay_log.last_segment_ops().expect("compute segment");
        let dispatches: Vec<usize> = seg_ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| matches!(op, ReplayOpRef::Dispatch(_)).then_some(i))
            .collect();
        assert_eq!(dispatches.len(), 2);
        let between = seg_ops.slice_range(dispatches[0] + 1, dispatches[1]);
        assert_eq!(
            between
                .iter()
                .filter(|op| {
                    matches!(
                        op,
                        ReplayOpRef::SetMutatingRootDescriptor { desc: d, .. } if d.parameter == 0
                    )
                })
                .count(),
            1,
            "compute replay_ops must record full descriptor set before dispatch 2"
        );
        assert_eq!(
            between
                .iter()
                .filter(|op| matches!(op, ReplayOpRef::SetRootConstants { .. }))
                .count(),
            2,
            "compute replay_ops must record all constants before dispatch 2"
        );
        assert_eq!(
            between
                .iter()
                .filter(|op| matches!(op, ReplayOpRef::SetDescriptorTable { parameter: 3, .. }))
                .count(),
            1,
            "compute replay_ops must record descriptor table before dispatch 2"
        );
    }

    // Dispatch 3 with zero root edits at the same shadow generation emits zero root calls.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // Advancing shadow generation with zero root edits replays all 4 bindings.
    assert!(env.shadow_arena.invalidate_cpu_range(env.slab_buf, 0, 4096));
    assert!(env.shadow_arena.generation() > gen_after_d1);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 4096)]
    );
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    // --- Part B: Graphics with ShadowArena ON ---
    env.promote_range(0, 4096);
    env.setup_graphics_om_rs();
    env.clear_host_calls();
    // SAFETY: Live command list and D3D12 COM objects.
    unsafe {
        cmd_set_graphics_root_signature(list, gfx_rs.as_void_ptr());
        cmd_set_pipeline_state(list, gfx_pso.as_void_ptr());
        cmd_set_graphics_root_shader_resource_view(list, 0, env.slab_va);
        cmd_set_graphics_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
        cmd_set_graphics_root_32bit_constants(list, 2, 4, CONST0.as_ptr().cast(), 0);
        cmd_set_graphics_root_descriptor_table(list, 3, env.table_handle);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 4096)]
    );
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);
    let gen_after_g1 = env.shadow_arena.generation();

    // Changing only constant param 1 at the same shadow generation must still send ALL 4 root
    // arguments (matching `main`) and record all 4 in `replay_ops`.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_32bit_constant(list, 1, 999, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert_eq!(env.shadow_arena.generation(), gen_after_g1);
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 4096)],
        "ShadowArena graphics flush must re-send unchanged root descriptor"
    );
    {
        let rcs = env.host.root_constant_calls.lock().unwrap();
        assert_eq!(
            rcs.len(),
            2,
            "ShadowArena graphics flush must send both constant params: {rcs:?}"
        );
        assert!(rcs.contains(&(1, vec![999, 66])));
        assert!(rcs.contains(&(2, CONST0.to_vec())));
    }
    {
        let tbls = env.host.table_calls.lock().unwrap();
        assert_eq!(
            tbls.len(),
            1,
            "ShadowArena graphics flush must re-send unchanged descriptor table"
        );
        assert_eq!(tbls[0].1, 3);
    }
    {
        let rec = env.cl.state.recording.lock().unwrap();
        let seg_ops = rec.replay_log.last_segment_ops().expect("graphics segment");
        let draws: Vec<usize> = seg_ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| matches!(op, ReplayOpRef::Draw(_)).then_some(i))
            .collect();
        assert_eq!(draws.len(), 2);
        let between = seg_ops.slice_range(draws[0] + 1, draws[1]);
        assert_eq!(
            between
                .iter()
                .filter(|op| {
                    matches!(
                        op,
                        ReplayOpRef::SetRootDescriptor { desc: d, .. } if d.parameter == 0
                    )
                })
                .count(),
            1,
            "graphics replay_ops must record full descriptor set before draw 2"
        );
        assert_eq!(
            between
                .iter()
                .filter(|op| matches!(op, ReplayOpRef::SetRootConstants { .. }))
                .count(),
            2,
            "graphics replay_ops must record all constants before draw 2"
        );
        assert_eq!(
            between
                .iter()
                .filter(|op| matches!(op, ReplayOpRef::SetDescriptorTable { parameter: 3, .. }))
                .count(),
            1,
            "graphics replay_ops must record descriptor table before draw 2"
        );
    }

    // Draw 3 with zero root edits at the same shadow generation emits zero root calls.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // Advancing shadow generation with zero root edits replays all 4 bindings back to guest BDA.
    assert!(env.shadow_arena.invalidate_cpu_range(env.slab_buf, 0, 4096));
    assert!(env.shadow_arena.generation() > gen_after_g1);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert_eq!(env.root_descriptor_tuples(), vec![(0, env.slab_bda, 4096)]);
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);
}

#[test]
fn re_emptied_slot_in_unchanged_bound_table_is_refilled_before_next_draw_and_dispatch() {
    let env = new_env();
    let list = env.cl.as_void_ptr();
    let dst_entry = Arc::clone(&env.heap.state.entry);
    let tracker = dst_entry.written_slots().expect("host-backed tracker");

    let src_host_heap = env
        .host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("src host heap");
    let (src_storage, _) = try_alloc_descriptor_heap_storage(4).expect("src storage");
    let src_heap = new_descriptor_heap(
        Arc::clone(&env.host_dyn),
        Arc::clone(&env.dev.state.descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        },
        Some(src_host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(src_storage)),
        vec![CpuDescriptorSlot::Empty; 4],
    )
    .expect("src heap");
    let src_slot_0 = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: src_heap.state.entry.cpu_base(),
    };
    let copy_empty_to_slot = |slot: usize| {
        let dst_slot = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: dst_entry.cpu_base() + slot * DESCRIPTOR_HANDLE_INCREMENT,
        };
        // SAFETY: Live device and registered CPU descriptor handles.
        unsafe {
            ((*env.dev.vtbl).copy_descriptors_simple)(
                env.dev.as_void_ptr(),
                1,
                dst_slot,
                src_slot_0,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    };

    // Graphics Draw 1 populates bound table [2..6).
    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert!(tracker.range_all_written(2, 4));

    // Re-empty slot 3 inside unchanged bound table [2..6), then change ONLY constant param 0.
    copy_empty_to_slot(3);
    assert!(!tracker.range_all_written(2, 4));
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_32bit_constant(list, 0, 123, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    {
        let writes = env.host.write_descriptor_calls.lock().unwrap();
        assert_eq!(writes.len(), 1, "re-emptied slot 3 must be refilled");
        assert_eq!(writes[0].0, env.host_heap);
        assert_eq!(writes[0].1, 3);
        assert_eq!(writes[0].2, vec![Descriptor::Buffer(BufferView::raw(0, 0))]);
    }
    assert!(
        env.host.table_calls.lock().unwrap().is_empty(),
        "refilling re-emptied slot must not re-send unchanged set_descriptor_table"
    );
    assert_eq!(
        *env.host.root_constant_calls.lock().unwrap(),
        vec![(0, vec![123, 22, 33, 44])]
    );

    // Re-empty slot 4 and draw with ZERO root changes at all.
    copy_empty_to_slot(4);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    {
        let writes = env.host.write_descriptor_calls.lock().unwrap();
        assert_eq!(
            writes.len(),
            1,
            "re-emptied slot 4 must be refilled even on a clean draw"
        );
        assert_eq!(writes[0].1, 4);
    }
    assert!(env.host.table_calls.lock().unwrap().is_empty());
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());

    // Subsequent clean draw with no new re-empties emits zero writes.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert!(env.host.write_descriptor_calls.lock().unwrap().is_empty());

    // Compute path: bind table [2..6), dispatch, re-empty slot 5, change only constant param 0.
    // SAFETY: Live command list and D3D12 COM objects.
    unsafe {
        cmd_set_compute_root_signature(list, env.rs_a.as_void_ptr());
        cmd_set_pipeline_state(list, env.cs_pso_a.as_void_ptr());
        cmd_set_compute_root_32bit_constants(list, 0, 4, CONST0.as_ptr().cast(), 0);
        cmd_set_compute_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
        cmd_set_compute_root_constant_buffer_view(list, 2, env.cbv_a);
        cmd_set_compute_root_descriptor_table(list, 3, env.table_a);
        cmd_dispatch(list, 1, 1, 1);
    }
    copy_empty_to_slot(5);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 0, 456, 0);
        cmd_dispatch(list, 1, 1, 1);
    }
    {
        let writes = env.host.write_descriptor_calls.lock().unwrap();
        assert_eq!(
            writes.len(),
            1,
            "compute dispatch must refill re-emptied slot 5"
        );
        assert_eq!(writes[0].1, 5);
    }
    assert!(
        env.host.table_calls.lock().unwrap().is_empty(),
        "compute dispatch must not re-send unchanged set_descriptor_table"
    );
}

#[test]
fn shadow_mode_switch_off_mid_list_flushes_all_then_resumes_partial_graphics_and_compute() {
    let env = new_shadow_replay_env(65536);
    // Placed extent [0..8192) on a 64 KiB slab: recorded size is 8192, descriptor_reach is 65536.
    let _tok = env
        .buffer_addrs
        .insert_placed_extent(env.slab_va, 8192)
        .expect("tok");

    let (cs_rs_id, cs_params, cs_rs) = build_shadow_signature(&env.host_dyn, true);
    let cs_pso = build_compute_pso(&env.host_dyn, cs_rs_id, cs_params);
    let (gfx_rs_id, gfx_params, gfx_rs) = build_shadow_signature(&env.host_dyn, false);
    let gfx_pso = build_graphics_pso(&env.host_dyn, gfx_rs_id, gfx_params);

    let list = env.cl.as_void_ptr();
    let heaps = [env.heap.as_void_ptr()];

    // --- Part A: Compute ---
    // Dispatch 1 with ShadowArena ON binds (shadow_bda, 8192) plus both constants and table.
    // SAFETY: Live command list and D3D12 COM objects.
    unsafe {
        cmd_set_descriptor_heaps(list, 1, heaps.as_ptr());
        cmd_set_compute_root_signature(list, cs_rs.as_void_ptr());
        cmd_set_pipeline_state(list, cs_pso.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(list, 0, env.slab_va);
        cmd_set_compute_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
        cmd_set_compute_root_32bit_constants(list, 2, 4, CONST0.as_ptr().cast(), 0);
        cmd_set_compute_root_descriptor_table(list, 3, env.table_handle);
        cmd_dispatch(list, 1, 1, 1);
    }
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 8192)]
    );

    // Switch ShadowArena OFF mid-list and change ONLY constant param 1 -> Dispatch 2 must treat
    // every argument as changed and flush ALL 4, reverting param 0 to guest (slab_bda, 65536).
    env.rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 1, 321, 0);
        cmd_dispatch(list, 1, 1, 1);
    }
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.slab_bda, 65536)],
        "switching ShadowArena off mid-list must revert unchanged compute descriptor to guest reach"
    );
    {
        let rcs = env.host.root_constant_calls.lock().unwrap();
        assert_eq!(rcs.len(), 2);
        assert!(rcs.contains(&(1, vec![321, 66])));
        assert!(rcs.contains(&(2, CONST0.to_vec())));
    }
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    // Subsequent change of constant param 1 with ShadowArena still OFF sends ONLY param 1.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_compute_root_32bit_constant(list, 1, 654, 0);
        cmd_dispatch(list, 1, 1, 1);
    }
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert_eq!(
        *env.host.root_constant_calls.lock().unwrap(),
        vec![(1, vec![654, 66])]
    );
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // Switching ShadowArena back ON at the same shadow generation (zero root edits) replays all
    // bindings back to shadow, and switching OFF with zero root edits replays back to guest reach.
    env.rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 8192)]
    );
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    env.rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    assert_eq!(env.root_descriptor_tuples(), vec![(0, env.slab_bda, 65536)]);
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    // Steady-state dispatch with ShadowArena OFF emits zero calls.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_dispatch(list, 1, 1, 1) };
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // --- Part B: Graphics ---
    env.rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    env.promote_range(0, 8192);
    env.setup_graphics_om_rs();
    env.clear_host_calls();
    // SAFETY: Live command list and D3D12 COM objects.
    unsafe {
        cmd_set_graphics_root_signature(list, gfx_rs.as_void_ptr());
        cmd_set_pipeline_state(list, gfx_pso.as_void_ptr());
        cmd_set_graphics_root_shader_resource_view(list, 0, env.slab_va);
        cmd_set_graphics_root_32bit_constants(list, 1, 2, CONST1.as_ptr().cast(), 0);
        cmd_set_graphics_root_32bit_constants(list, 2, 4, CONST0.as_ptr().cast(), 0);
        cmd_set_graphics_root_descriptor_table(list, 3, env.table_handle);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 8192)]
    );

    // Switch ShadowArena OFF mid-list and change ONLY constant param 1 -> Draw 2 must flush ALL 4,
    // reverting unchanged graphics SRV param 0 back to guest (slab_bda, 65536).
    env.rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_32bit_constant(list, 1, 111, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.slab_bda, 65536)],
        "switching ShadowArena off mid-list must revert unchanged graphics descriptor to guest reach"
    );
    {
        let rcs = env.host.root_constant_calls.lock().unwrap();
        assert_eq!(rcs.len(), 2);
        assert!(rcs.contains(&(1, vec![111, 66])));
        assert!(rcs.contains(&(2, CONST0.to_vec())));
    }
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    // Subsequent change of constant param 1 with ShadowArena still OFF sends ONLY param 1.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe {
        cmd_set_graphics_root_32bit_constant(list, 1, 222, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
    }
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert_eq!(
        *env.host.root_constant_calls.lock().unwrap(),
        vec![(1, vec![222, 66])]
    );
    assert!(env.host.table_calls.lock().unwrap().is_empty());

    // Switching ShadowArena back ON then OFF with zero root edits replays both transitions cleanly.
    env.rt_control
        .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 8192)]
    );
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    env.rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert_eq!(env.root_descriptor_tuples(), vec![(0, env.slab_bda, 65536)]);
    assert_eq!(env.host.root_constant_calls.lock().unwrap().len(), 2);
    assert_eq!(env.host.table_calls.lock().unwrap().len(), 1);

    // Steady-state draw with ShadowArena OFF emits zero calls.
    env.clear_host_calls();
    // SAFETY: Live command list.
    unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.table_calls.lock().unwrap().is_empty());
}

fn create_test_rw_buffer(host: &Arc<dyn HostGpu>, size: u64) -> (BufferId, u64) {
    let id = host
        .create_buffer(
            &BufferDesc::new(
                size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    constant: true,
                    shader_read: true,
                    unordered_access: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("rw buffer");
    let bda = host.buffer_address(id).expect("buffer address");
    (id, bda)
}

#[test]
fn resubmit_after_dropped_buffer_reap_fails_closed_without_emitting_freed_bda() {
    for is_compute in [true, false] {
        let mut host = ReplayTestHost::new();
        host.features.descriptor_heap_roots = true;
        let host = Arc::new(host);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let timeline = Arc::new(DeviceTimeline::new());
        let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        let fence = host_dyn.create_fence(0).expect("fence");
        let scratch_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
            Arc::clone(&host_dyn),
            fence,
        ));
        let descriptors = Arc::new(DescriptorRegistry::new());
        let (rs_id, params, rs) = build_shadow_signature(&host_dyn, is_compute);
        let pso = if is_compute {
            build_compute_pso(&host_dyn, rs_id, params)
        } else {
            build_graphics_pso(&host_dyn, rs_id, params)
        };
        let target = host_dyn
            .create_texture(&TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                gantry_host_api::resource::TextureUsage {
                    render_target: true,
                    ..gantry_host_api::resource::TextureUsage::NONE
                },
            ))
            .expect("rtv texture");
        let view = host_dyn
            .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
                target,
                Format::R8G8B8A8Unorm,
            ))
            .expect("rtv view");
        let (rtv_storage, _) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
        let rtv_heap = new_descriptor_heap(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 1,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                node_mask: 0,
            },
            None,
            HeapCpuBacking::Owned(OwnedHeapBacking::Heap(rtv_storage)),
            vec![CpuDescriptorSlot::Rtv {
                view,
                texture: target,
                format: Format::R8G8B8A8Unorm,
                width: 16,
                height: 16,
                mip: 0,
            }],
        )
        .expect("rtv heap");
        let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_heap.state.entry.cpu_base(),
        };

        let cl = crate::cmdlist::lifecycle::new_command_list_with_reaper_and_timeline(
            Arc::clone(&host_dyn),
            Arc::clone(&descriptors),
            Arc::clone(&buffer_addrs),
            Arc::new(DeferredHostHandleReaper::new()),
            Some(Arc::clone(&timeline)),
            None,
            Arc::new(RtControlState::with_config(RtControlConfig::default())),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("command list");

        let guest_va = 0x7400_0000u64;
        let (buf_id, freed_bda) = create_test_rw_buffer(&host_dyn, 4096);
        buffer_addrs.insert(guest_va, 4096, buf_id);

        let list = cl.as_void_ptr();
        let viewport = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = D3D12_RECT {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        };
        // SAFETY: Live command list, signature, pipeline, and view handles.
        unsafe {
            if is_compute {
                cmd_set_compute_root_signature(list, rs.as_void_ptr());
                cmd_set_pipeline_state(list, pso.as_void_ptr());
                cmd_set_compute_root_unordered_access_view(list, 0, guest_va);
                cmd_dispatch(list, 1, 1, 1);
            } else {
                cmd_set_graphics_root_signature(list, rs.as_void_ptr());
                cmd_set_pipeline_state(list, pso.as_void_ptr());
                cmd_rs_set_viewports(list, 1, &viewport);
                cmd_rs_set_scissor_rects(list, 1, &scissor);
                cmd_om_set_render_targets(list, 1, &rtv, 0, std::ptr::null());
                cmd_set_graphics_root_shader_resource_view(list, 0, guest_va);
                cmd_draw_instanced(list, 3, 1, 0, 0);
            }
            assert_eq!(cmd_close(list), S_OK);
        }

        // First submission while buffer is alive transitions the pinned epoch to ticket 1.
        host.root_descriptor_calls.lock().unwrap().clear();
        let (ids, _, _, epoch_guard) = cl
            .state
            .materialize_replay_segments_for_submit_with_va()
            .expect("first submit materialize");
        assert!(
            host.root_descriptor_calls
                .lock()
                .unwrap()
                .iter()
                .any(|d| d.address == freed_bda),
            "first submit must emit live buffer BDA (is_compute={is_compute})"
        );
        scratch_reaper.record_submitted(1);
        epoch_guard.transition_to_submitted(&scratch_reaper, 1);
        for id in ids {
            host_dyn.destroy_command_list(id);
        }

        // Complete ticket 1, drop the buffer from `BufferAddressRegistry`, retire through
        // `DeferredBufferReaper`, and reap so `destroy_buffer` runs on the host.
        host_dyn
            .submit(&gantry_host_api::command::SubmitDesc::new(&[]).signalling(fence, 1))
            .expect("signal ticket 1");
        scratch_reaper.reap_completed();
        buffer_addrs.remove_by_id(buf_id);
        buf_reaper.retire_buffer(&*host_dyn, buf_id, 4096);
        buf_reaper.reap_completed(&*host_dyn);

        // Resubmit closed list WITHOUT `Reset()` through BOTH materializers: must fail closed
        // with `InvalidHandle` and never emit the destroyed buffer's BDA.
        host.root_descriptor_calls.lock().unwrap().clear();
        let replay_err = cl
            .state
            .materialize_replay_segments_for_submit_with_va()
            .err();
        assert_eq!(
            replay_err,
            Some(gantry_host_api::GpuError::InvalidHandle),
            "resubmit after drop/reap must fail closed (is_compute={is_compute})"
        );
        assert!(
            host.root_descriptor_calls.lock().unwrap().is_empty(),
            "destroyed buffer BDA must never be emitted on replay (is_compute={is_compute})"
        );

        let sync_err = cl.state.materialize_sync_segments_for_submit().err();
        assert_eq!(
            sync_err,
            Some(gantry_host_api::GpuError::InvalidHandle),
            "sync resubmit after drop/reap must fail closed (is_compute={is_compute})"
        );
        assert!(
            host.root_descriptor_calls.lock().unwrap().is_empty(),
            "destroyed buffer BDA must never be emitted on sync replay (is_compute={is_compute})"
        );
    }
}

#[test]
fn resubmit_after_evicted_slab_fails_closed_and_re_registered_va_binds_new_bda() {
    let env = new_shadow_replay_env(65536);
    env.rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    let timeline = env
        .shadow_arena
        .device_timeline()
        .cloned()
        .expect("timeline");
    let buf_reaper = DeferredBufferReaper::with_timeline(Arc::clone(&timeline));
    let fence = env.host_dyn.create_fence(0).expect("fence");
    let scratch_reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&env.host_dyn),
        fence,
    ));

    let (cs_rs_id, cs_params, cs_rs) = build_shadow_signature(&env.host_dyn, true);
    let cs_pso = build_compute_pso(&env.host_dyn, cs_rs_id, cs_params);

    let list = env.cl.as_void_ptr();
    // SAFETY: Live command list, signature, and compute pipeline.
    unsafe {
        cmd_set_compute_root_signature(list, cs_rs.as_void_ptr());
        cmd_set_pipeline_state(list, cs_pso.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(list, 0, env.slab_va);
        cmd_dispatch(list, 1, 1, 1);
        assert_eq!(cmd_close(list), S_OK);
    }

    // Confirm recorded replay op stores `guest_va == env.slab_va`.
    {
        let rec = env.cl.state.recording.lock().unwrap();
        let seen = rec.replay_log.iter().find_map(|op| match op {
            ReplayOpRef::SetMutatingRootDescriptor { desc, guest_va } if desc.parameter == 0 => {
                Some((desc.address, guest_va))
            }
            _ => None,
        });
        assert_eq!(seen, Some((env.slab_bda, env.slab_va)));
    }

    // First submit + complete ticket 1.
    let (ids, _, _, epoch_guard) = env
        .cl
        .state
        .materialize_replay_segments_for_submit_with_va()
        .expect("first submit");
    scratch_reaper.record_submitted(1);
    epoch_guard.transition_to_submitted(&scratch_reaper, 1);
    for id in ids {
        env.host_dyn.destroy_command_list(id);
    }
    env.host_dyn
        .submit(&gantry_host_api::command::SubmitDesc::new(&[]).signalling(fence, 1))
        .expect("signal ticket 1");
    scratch_reaper.reap_completed();

    // Evict the slab (mirrors `UmaAutoImporter::evict_overlapping_slabs_detailed`) and reap it.
    assert!(env.buffer_addrs.remove_entries_by_id(env.slab_buf));
    buf_reaper.retire_buffer(&*env.host_dyn, env.slab_buf, 65536);
    buf_reaper.reap_completed(&*env.host_dyn);

    // Resubmit while unmapped -> fails closed with `InvalidHandle`, never emits `env.slab_bda`.
    env.clear_host_calls();
    assert_eq!(
        env.cl
            .state
            .materialize_replay_segments_for_submit_with_va()
            .err(),
        Some(gantry_host_api::GpuError::InvalidHandle)
    );
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());

    // Replace the guest VA with a NEW, smaller buffer -> resubmit binds the new BDA clamped to
    // the replacement buffer's remaining size and never emits the freed slab BDA.
    let (new_buf, new_bda) = create_test_rw_buffer(&env.host_dyn, 8192);
    assert_ne!(new_bda, env.slab_bda);
    env.buffer_addrs.insert_uma_slab(env.slab_va, 8192, new_buf);

    env.clear_host_calls();
    let (replayed, _, _, epoch_guard2) = env
        .cl
        .state
        .materialize_replay_segments_for_submit_with_va()
        .expect("resubmit after replacement");
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, new_bda, 8192)],
        "resubmit must bind replacement buffer BDA clamped to its remaining size"
    );
    drop(epoch_guard2);
    for id in replayed {
        env.host_dyn.destroy_command_list(id);
    }
}

#[test]
fn resubmit_reresolved_shadowed_slab_keeps_shadow_redirection() {
    let env = new_shadow_replay_env(65536);
    let _tok = env
        .buffer_addrs
        .insert_placed_extent(env.slab_va, 8192)
        .expect("placed extent");
    let timeline = env
        .shadow_arena
        .device_timeline()
        .cloned()
        .expect("timeline");
    let buf_reaper = DeferredBufferReaper::with_timeline(Arc::clone(&timeline));
    let (cs_rs_id, cs_params, cs_rs) = build_shadow_signature(&env.host_dyn, true);
    let cs_pso = build_compute_pso(&env.host_dyn, cs_rs_id, cs_params);

    let list = env.cl.as_void_ptr();
    // SAFETY: Live command list, signature, and compute pipeline.
    unsafe {
        cmd_set_compute_root_signature(list, cs_rs.as_void_ptr());
        cmd_set_pipeline_state(list, cs_pso.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(list, 0, env.slab_va);
        cmd_dispatch(list, 1, 1, 1);
        assert_eq!(cmd_close(list), S_OK);
    }

    // While shadowed, re-resolved slab BDA redirects to `env.shadow_bda` with recorded size 8192.
    env.clear_host_calls();
    let (replayed, _, _, epoch_guard) = env
        .cl
        .state
        .materialize_replay_segments_for_submit_with_va()
        .expect("shadowed replay");
    assert_eq!(
        env.root_descriptor_tuples(),
        vec![(0, env.shadow_bda, 8192)]
    );
    drop(epoch_guard);
    for id in replayed {
        env.host_dyn.destroy_command_list(id);
    }

    // After evicting only the shadow, replay resolves the live slab BDA.
    assert!(env.shadow_arena.evict_shadow(env.slab_buf));
    env.clear_host_calls();
    let (replayed, _, _, epoch_guard) = env
        .cl
        .state
        .materialize_replay_segments_for_submit_with_va()
        .expect("post-shadow-evict replay");
    assert_eq!(env.root_descriptor_tuples(), vec![(0, env.slab_bda, 8192)]);
    drop(epoch_guard);
    for id in replayed {
        env.host_dyn.destroy_command_list(id);
    }

    // Once the slab itself is removed and reaped, replay fails closed.
    assert!(env.buffer_addrs.remove_entries_by_id(env.slab_buf));
    buf_reaper.retire_buffer(&*env.host_dyn, env.slab_buf, 65536);
    buf_reaper.reap_completed(&*env.host_dyn);

    env.clear_host_calls();
    assert_eq!(
        env.cl
            .state
            .materialize_replay_segments_for_submit_with_va()
            .err(),
        Some(gantry_host_api::GpuError::InvalidHandle)
    );
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());
}

#[test]
fn resubmit_passthrough_and_null_root_view_replay_unchanged() {
    let env = new_env();
    let list = env.cl.as_void_ptr();
    env.bind_graphics_all();
    // SAFETY: Live command list.
    unsafe {
        cmd_draw_instanced(list, 3, 1, 0, 0);
        // Replace CBV param 2 with a null root view and draw again.
        cmd_set_graphics_root_constant_buffer_view(list, 2, 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
        assert_eq!(cmd_close(list), S_OK);
    }

    {
        let rec = env.cl.state.recording.lock().unwrap();
        let guest_vas: Vec<u64> = rec
            .replay_log
            .iter()
            .filter_map(|op| match op {
                ReplayOpRef::SetRootDescriptor { guest_va, .. }
                | ReplayOpRef::SetMutatingRootDescriptor { guest_va, .. } => Some(guest_va),
                _ => None,
            })
            .collect();
        assert_eq!(guest_vas, vec![0, 0]);
    }

    env.clear_host_calls();
    let replayed = env
        .cl
        .state
        .materialize_replay_segments()
        .expect("passthrough and null root view must replay unchanged");
    assert_eq!(env.host.root_descriptor_calls.lock().unwrap().len(), 2);
    for id in replayed {
        env.host_dyn.destroy_command_list(id);
    }
}

#[test]
fn direct_list_interleaves_graphics_and_compute_in_one_segment_without_redundant_flushes() {
    let env = new_env();
    let list = env.cl.as_void_ptr();

    env.bind_graphics_all();
    // SAFETY: Live command list with graphics and compute PSOs.
    unsafe {
        // 1. Graphics draw opens a render pass on the Direct segment.
        cmd_draw_instanced(list, 3, 1, 0, 0);

        // 2. Compute bind + dispatch must close the render pass and stay on the same Direct segment.
        env.bind_compute_all();
        cmd_dispatch(list, 1, 1, 1);

        env.clear_host_calls();

        // 3. Re-binding the SAME graphics PSO and drawing must NOT re-push descriptor tables or roots.
        cmd_set_pipeline_state(list, env.gfx_pso_a.as_void_ptr());
        cmd_draw_instanced(list, 3, 1, 0, 0);

        // 4. Re-binding the SAME compute PSO and dispatching must NOT re-push descriptor tables or roots.
        cmd_set_pipeline_state(list, env.cs_pso_a.as_void_ptr());
        cmd_dispatch(list, 1, 1, 1);

        assert_eq!(cmd_close(list), S_OK);
    }

    // Exactly 1 Direct host segment was created for all 4 interleaved phases.
    assert_eq!(env.host.created_count.load(Ordering::Acquire), 1);
    let (seg_id, seg_kind) = {
        let rec = env.cl.state.recording.lock().unwrap();
        assert_eq!(rec.segments.len(), 1);
        assert_eq!(rec.segments[0].kind, CommandListKind::Direct);
        (
            rec.segments[0].id.expect("segment id"),
            rec.segments[0].kind,
        )
    };
    assert_eq!(seg_kind, CommandListKind::Direct);
    assert!(env.host.table_calls.lock().unwrap().is_empty());
    assert!(env.host.root_constant_calls.lock().unwrap().is_empty());
    assert!(env.host.root_descriptor_calls.lock().unwrap().is_empty());

    // Verify the render pass closed strictly before the first dispatch.
    let ops = env
        .host
        .ops
        .lock()
        .unwrap()
        .get(&seg_id)
        .cloned()
        .unwrap_or_default();
    let end_pass = ops
        .iter()
        .position(|&op| op == "end_render_pass")
        .expect("render pass must close before compute dispatch");
    let first_dispatch = ops
        .iter()
        .position(|&op| op == "dispatch")
        .expect("first dispatch");
    assert!(end_pass < first_dispatch);
}

#[test]
fn dirty_graphics_root_after_compute_switches_host_phase_before_pushing_constants() {
    let env = new_env();
    let list = env.cl.as_void_ptr();
    let updated: [u32; 4] = [91, 92, 93, 94];

    env.bind_graphics_all();
    // SAFETY: Live command list with graphics and compute PSOs.
    unsafe {
        cmd_draw_instanced(list, 3, 1, 0, 0);
        env.bind_compute_all();
        cmd_dispatch(list, 1, 1, 1);

        // Record baseline ops length, dirty graphics root constants, and Draw WITHOUT re-calling
        // SetPipelineState(gfx_pso_a).
        let seg_id = env.cl.state.recording.lock().unwrap().segments[0]
            .id
            .expect("segment id");
        let ops_before = env
            .host
            .ops
            .lock()
            .unwrap()
            .get(&seg_id)
            .map_or(0, Vec::len);
        env.clear_host_calls();

        cmd_set_graphics_root_32bit_constants(list, 0, 4, updated.as_ptr().cast(), 0);
        cmd_draw_instanced(list, 3, 1, 0, 0);
        assert_eq!(cmd_close(list), S_OK);

        let tail = env.host.ops.lock().unwrap().get(&seg_id).unwrap()[ops_before..].to_vec();
        let bind_gfx = tail
            .iter()
            .position(|&op| op == "bind_graphics_pipeline")
            .expect("must switch active host phase back to graphics before flushing dirty roots");
        let set_consts = tail
            .iter()
            .position(|&op| op == "set_root_constants")
            .expect("dirty graphics constants must be pushed");
        assert!(
            bind_gfx < set_consts,
            "bind_graphics_pipeline must precede set_root_constants: {tail:?}"
        );
        assert!(
            !tail.contains(&"bind_compute_pipeline"),
            "unexpected compute bind during graphics flush: {tail:?}"
        );
    }

    assert_eq!(
        *env.host.root_constant_calls.lock().unwrap(),
        vec![(0, updated.to_vec())]
    );
    assert_eq!(env.host.created_count.load(Ordering::Acquire), 1);
}

#[test]
fn compute_and_copy_lists_keep_their_kinds_and_splits_open_fresh_segments() {
    let env = new_env();
    let descriptors = Arc::clone(&env.dev.state.descriptors);
    let buffer_addrs = Arc::clone(&env.dev.state.buffer_addrs);
    let compute_cl = new_command_list(
        Arc::clone(&env.host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("compute cmdlist");
    let copy_cl = new_command_list(
        Arc::clone(&env.host_dyn),
        descriptors,
        buffer_addrs,
        crate::types::D3D12_COMMAND_LIST_TYPE_COPY,
        std::ptr::null_mut(),
    )
    .expect("copy cmdlist");

    assert_eq!(
        compute_cl.state.recording.lock().unwrap().segments[0].kind,
        CommandListKind::Compute
    );
    assert_eq!(
        copy_cl.state.recording.lock().unwrap().segments[0].kind,
        CommandListKind::Copy
    );

    // `split_compute_segment` on a COMPUTE list opens a fresh Compute segment.
    {
        let mut rec = compute_cl.state.recording.lock().unwrap();
        let _ = rec
            .split_compute_segment(&*env.host_dyn)
            .expect("split compute");
        assert_eq!(rec.segments.len(), 2);
        assert_eq!(rec.segments[1].kind, CommandListKind::Compute);
    }

    // `split_compute_segment` and `seal_segment_before_next_work` on a DIRECT list open fresh
    // Direct segments.
    {
        let mut rec = env.cl.state.recording.lock().unwrap();
        let _ = rec
            .split_compute_segment(&*env.host_dyn)
            .expect("split direct");
        assert_eq!(rec.segments.len(), 2);
        assert_eq!(rec.segments[1].kind, CommandListKind::Direct);
        rec.seal_segment_before_next_work = true;
        let _ = rec
            .ensure_segment_kind(&*env.host_dyn, CommandListKind::Graphics)
            .expect("seal split");
        assert_eq!(rec.segments.len(), 3);
        assert_eq!(rec.segments[2].kind, CommandListKind::Direct);
    }
}

#[test]
fn stale_unbound_split_does_not_set_has_split_compute_segments_until_budget_reached() {
    use crate::cmdlist::COMPUTE_SEGMENT_MAX_DISPATCHES;

    let env = new_env();
    let compute_cl = new_command_list(
        Arc::clone(&env.host_dyn),
        Arc::clone(&env.dev.state.descriptors),
        Arc::clone(&env.dev.state.buffer_addrs),
        crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("compute cmdlist");
    let mut rec = compute_cl.state.recording.lock().unwrap();
    let seg0 = rec
        .ensure_segment_kind(&*env.host_dyn, CommandListKind::Compute)
        .expect("seg0");
    rec.segment_bound_descriptor_params.insert(1);

    // 1. A `stale_unbound` push-constant reset split opens a clean segment without marking a
    //    dispatch-budget split (`has_split_compute_segments == false`).
    let seg1 = rec
        .ensure_compute_segment_for_dispatch_with_zero_params(&*env.host_dyn, &[1])
        .expect("seg1");
    assert_ne!(seg0, seg1);
    assert_eq!(rec.segments.len(), 2);
    assert!(!rec.has_split_compute_segments);
    assert!(rec.segment_bound_descriptor_params.is_empty());

    // 2. Reaching `COMPUTE_SEGMENT_MAX_DISPATCHES` sets `has_split_compute_segments = true`
    //    even when `stale_unbound` is also true on the same dispatch.
    rec.segment_bound_descriptor_params.insert(2);
    rec.segments.last_mut().unwrap().dispatch_count = COMPUTE_SEGMENT_MAX_DISPATCHES;
    let seg2 = rec
        .ensure_compute_segment_for_dispatch_with_zero_params(&*env.host_dyn, &[2])
        .expect("seg2");
    assert_ne!(seg1, seg2);
    assert_eq!(rec.segments.len(), 3);
    assert!(rec.has_split_compute_segments);
    assert!(rec.segment_bound_descriptor_params.is_empty());

    // 3. Dispatch-budget split with no stale params also sets `has_split_compute_segments = true`.
    rec.has_split_compute_segments = false;
    rec.segments.last_mut().unwrap().dispatch_count = COMPUTE_SEGMENT_MAX_DISPATCHES;
    let seg3 = rec
        .ensure_compute_segment_for_dispatch_with_zero_params(&*env.host_dyn, &[])
        .expect("seg3");
    assert_ne!(seg2, seg3);
    assert_eq!(rec.segments.len(), 4);
    assert!(rec.has_split_compute_segments);
}
