//! The Xbox direct `DispatchMesh` slot.

use std::sync::{Arc, MutexGuard};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc};
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};

use super::*;
use crate::cmdlist::recording::ReplayOpRef;
use crate::cmdlist::roots::cmd_set_graphics_root_32bit_constants;
use crate::cmdlist::{DirectMeshDrawStats, snapshot_direct_mesh_draw_stats};
use crate::pipeline::{MeshPipelineTemplate, UnavailablePsoInfo};
use crate::trace::PsoTraceStage;

type DispatchMeshFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);
type Cl = crate::com::ComPtr<ID3D12GraphicsCommandList>;

/// Binding and drawing move process-wide counters and milestones, which other tests compare
/// exactly, so these tests hold the shared lock.
fn turn() -> MutexGuard<'static, ()> {
    crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

/// The counts added since `before`: recorded, zero, skipped, refused.
fn added(before: DirectMeshDrawStats) -> [u64; 4] {
    let now = snapshot_direct_mesh_draw_stats();
    [
        now.recorded - before.recorded,
        now.zero_groups - before.zero_groups,
        now.skipped - before.skipped,
        now.refused - before.refused,
    ]
}

/// Call vtable slot 129, as the title does.
fn dispatch_mesh(cl: &Cl, x: usize, y: usize, z: usize) -> i32 {
    let list = cl.as_void_ptr();
    // SAFETY: A live Xbox command list, whose vtable has 256 slots.
    unsafe {
        let vtbl = *list.cast::<*const usize>();
        let slot: DispatchMeshFn = std::mem::transmute::<usize, DispatchMeshFn>(*vtbl.add(129));
        slot(list, x, y, z)
    }
}

struct Env {
    host: Arc<ReplayTestHost>,
    host_dyn: Arc<dyn HostGpu>,
    cl: Cl,
    _signature: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    mesh_pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    vertex_pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    _rtv_heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
}

/// An Xbox command list of `list_type` with a root signature, its constants, a render target, a
/// viewport and a scissor, and no pipeline.
fn env(list_type: crate::types::D3D12_COMMAND_LIST_TYPE) -> Env {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());

    let params = [RootParamMeta::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }]))
        .expect("root signature");
    let signature =
        crate::root_sig::new_root_signature(Arc::clone(&host_dyn), id, params.to_vec(), Vec::new());

    let vertex_template = || {
        GraphicsPipelineTemplate::new(
            id,
            Arc::new(vec![0u32; 1]),
            Arc::new(vec![0u32; 1]),
            Vec::new(),
            Vec::new(),
            vec![gantry_host_api::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            None,
            gantry_host_api::pipeline::DepthState::default(),
            gantry_host_api::pipeline::RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            None,
        )
    };
    let vertex_pso =
        crate::pipeline::new_graphics_pipeline(Arc::clone(&host_dyn), vertex_template());
    // The mock has no mesh pipelines; a plain host pipeline backs the mesh pipeline object.
    let spirv = [crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let host_pipeline = {
        use gantry_host_api::pipeline::{
            DepthState, GraphicsPipelineDesc, RasterState, ShaderCode, ShaderDesc, ShaderStage,
        };
        host_dyn
            .create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: id,
                vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&spirv), "main"),
                fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&spirv), "main"),
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[gantry_host_api::pipeline::RenderTargetState::new(
                    Format::R8G8B8A8Unorm,
                )],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            })
            .expect("host pipeline")
    };
    let mesh_pso = crate::pipeline::new_mesh_pipeline_with_root_params(
        Arc::clone(&host_dyn),
        MeshPipelineTemplate::from_materialized(
            id,
            Arc::new(crate::host_handle::OwnedGraphicsPipeline::new_detached(
                Arc::clone(&host_dyn),
                host_pipeline,
            )),
            None,
        ),
        &[],
        &[],
        params.to_vec(),
    );

    let target = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("render target");
    let view = host_dyn
        .create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))
        .expect("render target view");
    let (storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
    let rtv_heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        },
        None,
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Rtv {
            view,
            texture: target,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("render target heap");
    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };

    let cl = crate::cmdlist::new_xbox_command_list(
        Arc::clone(&host_dyn),
        descriptors,
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        list_type,
        std::ptr::null_mut(),
    )
    .expect("command list");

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
    let constants = [5u32, 6];
    // SAFETY: Live command list, view and root signature.
    unsafe {
        cmd_set_graphics_root_signature(list, signature.as_void_ptr());
        cmd_rs_set_viewports(list, 1, &viewport);
        cmd_rs_set_scissor_rects(list, 1, &scissor);
        cmd_om_set_render_targets(list, 1, &rtv, 0, std::ptr::null());
        cmd_set_graphics_root_32bit_constants(list, 0, 2, constants.as_ptr().cast(), 0);
    }

    Env {
        host,
        host_dyn,
        cl,
        _signature: signature,
        mesh_pso,
        vertex_pso,
        _rtv_heap: rtv_heap,
    }
}

fn direct() -> Env {
    env(crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT)
}

impl Env {
    fn bind(&self, pso: &crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>) {
        // SAFETY: Live command list and pipeline.
        unsafe { cmd_set_pipeline_state(self.cl.as_void_ptr(), pso.as_void_ptr()) };
    }

    fn drawn(&self) -> Vec<(CommandListId, DispatchArgs)> {
        self.host.captured_mesh_draws.lock().unwrap().clone()
    }

    fn close(&self) -> i32 {
        // SAFETY: Live command list.
        unsafe { cmd_close(self.cl.as_void_ptr()) }
    }
}

#[test]
fn direct_dispatch_mesh_flushes_the_root_bindings_and_is_replayed() {
    let _turn = turn();
    let env = direct();
    env.bind(&env.mesh_pso);
    let before = snapshot_direct_mesh_draw_stats();

    assert_eq!(dispatch_mesh(&env.cl, 3, 2, 1), 0);
    assert_eq!(added(before), [1, 0, 0, 0]);
    assert_eq!(env.close(), S_OK);
    {
        let rec = env.cl.state.recording.lock().unwrap();
        assert!(rec.replay_log.segments().any(|(kind, ops)| {
            kind == CommandListKind::Graphics
                && ops.iter().any(
                    |op| matches!(op, ReplayOpRef::DrawMeshTasks(a) if a == DispatchArgs::new(3, 2, 1)),
                )
        }));
    }
    let recorded = env.drawn()[0].0;
    let replayed = env.cl.state.materialize_replay_segments().expect("replay");
    assert_eq!(
        env.drawn(),
        [
            (recorded, DispatchArgs::new(3, 2, 1)),
            (*replayed.last().unwrap(), DispatchArgs::new(3, 2, 1)),
        ]
    );
    for list in [recorded, *replayed.last().unwrap()] {
        let ops = env.host.ops_for(list);
        let draw = ops.iter().position(|&op| op == "draw_mesh_tasks").unwrap();
        let constants = ops
            .iter()
            .position(|&op| op == "set_root_constants")
            .expect("root constants");
        assert!(constants < draw, "{ops:?}");
    }
    for id in replayed {
        env.host_dyn.destroy_command_list(id);
    }
}

#[test]
fn direct_dispatch_mesh_with_a_zero_group_count_draws_nothing() {
    let _turn = turn();
    let env = direct();
    env.bind(&env.mesh_pso);
    let before = snapshot_direct_mesh_draw_stats();

    for (x, y, z) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
        assert_eq!(dispatch_mesh(&env.cl, x, y, z), 0);
    }
    assert_eq!(added(before), [0, 3, 0, 0]);
    assert!(env.drawn().is_empty());
    assert_eq!(env.close(), S_OK);
}

#[test]
fn direct_dispatch_mesh_does_nothing_without_a_mesh_pipeline() {
    let _turn = turn();
    let env = direct();
    let before = snapshot_direct_mesh_draw_stats();

    dispatch_mesh(&env.cl, 1, 1, 1);
    env.bind(&env.vertex_pso);
    dispatch_mesh(&env.cl, 1, 1, 1);
    assert_eq!(added(before), [0, 0, 0, 2]);
    assert!(env.drawn().is_empty());
    assert_eq!(env.close(), S_OK);
}

#[test]
fn direct_dispatch_mesh_refuses_values_that_are_not_group_counts() {
    let _turn = turn();
    let env = direct();
    env.bind(&env.mesh_pso);
    let before = snapshot_direct_mesh_draw_stats();

    let pointer = std::ptr::from_ref(&env).addr();
    for (x, y, z) in [
        (pointer, 1, 1),
        (1, 1, usize::MAX),
        (65536, 1, 1),
        (1, 65536, 1),
        (1025, 4096, 1),
        (65535, 65535, 65535),
    ] {
        assert_eq!(dispatch_mesh(&env.cl, x, y, z), 0);
    }
    assert_eq!(added(before), [0, 0, 0, 6]);
    assert!(env.drawn().is_empty());

    // Both limits are inclusive: 65535 in one dimension, 2^22 groups in all.
    dispatch_mesh(&env.cl, 65535, 1, 1);
    dispatch_mesh(&env.cl, 1024, 4096, 1);
    assert_eq!(added(before), [2, 0, 0, 6]);
    assert_eq!(env.close(), S_OK);
}

#[test]
fn direct_dispatch_mesh_is_refused_on_a_compute_list_and_after_close() {
    let _turn = turn();
    let env = env(crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE);
    env.bind(&env.mesh_pso);
    let before = snapshot_direct_mesh_draw_stats();

    dispatch_mesh(&env.cl, 1, 1, 1);
    env.close();
    dispatch_mesh(&env.cl, 1, 1, 1);
    assert_eq!(added(before), [0, 0, 0, 2]);
    assert!(env.drawn().is_empty());
}

#[test]
fn direct_dispatch_mesh_is_skipped_with_an_unavailable_mesh_pipeline() {
    let _turn = turn();
    let env = direct();
    // What a bind leaves behind when the mesh pipeline could not be translated or created.
    env.cl
        .state
        .recording
        .lock()
        .unwrap()
        .unavailable_graphics_pso = Some(UnavailablePsoInfo {
        stage: PsoTraceStage::Mesh,
        ordinal: None,
        reason: "test",
    });
    let before = snapshot_direct_mesh_draw_stats();

    dispatch_mesh(&env.cl, 1, 1, 1);
    assert_eq!(added(before), [0, 0, 1, 0]);
    assert!(env.drawn().is_empty());
    assert_eq!(env.close(), S_OK);
}

#[test]
fn direct_dispatch_mesh_over_the_device_limit_leaves_the_list_usable() {
    let _turn = turn();
    let env = direct();
    env.bind(&env.mesh_pso);
    env.host.refuse_mesh_groups.store(true, Ordering::Relaxed);
    let before = snapshot_direct_mesh_draw_stats();

    dispatch_mesh(&env.cl, 100, 100, 1);
    assert_eq!(added(before), [0, 0, 0, 1]);
    assert_eq!(env.close(), S_OK);
}

/// The logs number this slot from 0, so it is discovery stub 69 and not stub 129.
#[test]
fn only_slot_129_of_an_xbox_list_is_dispatch_mesh() {
    let env = direct();
    let xbox = env.cl.as_void_ptr();
    let desktop = new_command_list(
        Arc::clone(&env.host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop command list");
    // SAFETY: Both lists are live and have 256-slot vtables.
    let (x, d) = unsafe {
        (
            *xbox.cast::<*const usize>(),
            *desktop.as_void_ptr().cast::<*const usize>(),
        )
    };
    // SAFETY: Slots below 256.
    unsafe {
        assert_ne!(*x.add(129), *d.add(129), "a desktop list keeps the stub");
        assert_eq!(*x.add(189), *d.add(189), "slot 189 stays a stub");
        assert_eq!(*x.add(69), *d.add(69), "slot 69 stays a stub");
    }
}
