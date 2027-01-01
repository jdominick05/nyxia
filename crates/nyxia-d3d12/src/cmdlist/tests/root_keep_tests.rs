//! D3D12 keeps every root binding when the root signature that is already set is set again.
//!
//! <https://learn.microsoft.com/windows/win32/direct3d12/using-a-root-signature#command-list-semantic>

use std::sync::Arc;

use gantry_host_api::command::{CommandListKind, RootDescriptor};
use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind, DescriptorRange};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, Format, MemoryClass};

use super::*;
use crate::cmdlist::draws::{cmd_dispatch, cmd_draw_instanced};
use crate::cmdlist::recording::ReplayOpRef;
use crate::cmdlist::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_descriptor_table,
    cmd_set_compute_root_signature, cmd_set_descriptor_heaps, cmd_set_graphics_root_32bit_constant,
    cmd_set_graphics_root_32bit_constants, cmd_set_graphics_root_constant_buffer_view,
    cmd_set_graphics_root_descriptor_table, cmd_set_graphics_root_signature,
};

const CONSTANTS: [u32; 4] = [11, 22, 33, 44];
/// [`CONSTANTS`] after the one dword that is set again behind the redundant set.
const UPDATED: [u32; 4] = [99, 22, 33, 44];

struct Env {
    host: Arc<ReplayTestHost>,
    host_dyn: Arc<dyn HostGpu>,
    cl: crate::com::ComPtr<ID3D12GraphicsCommandList>,
    signature: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    /// A second object with the same parameters, as a second `CreateRootSignature` gives.
    twin: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    other: crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
    compute_pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    graphics_pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
    table: crate::types::D3D12_GPU_DESCRIPTOR_HANDLE,
    table_range: DescriptorRange,
    cbv: u64,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    _rtv_heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
}

fn signature(
    host: &Arc<dyn HostGpu>,
    dword_count: u32,
) -> (
    gantry_host_api::RootSignatureId,
    crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
) {
    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count,
            },
            RootParameter::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &ranges,
            },
        ]))
        .expect("root signature");
    let object = crate::root_sig::new_root_signature(
        Arc::clone(host),
        id,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: ranges.to_vec(),
            },
        ],
        Vec::new(),
    );
    (id, object)
}

fn env() -> Env {
    let mut host = ReplayTestHost::new();
    host.features.descriptor_heap_roots = true;
    let host = Arc::new(host);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());

    let host_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            16,
        ))
        .expect("host descriptor heap");
    let (storage, _) = crate::heap::try_alloc_descriptor_heap_storage(16).expect("storage");
    let heap = crate::heap::new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Empty; 16],
    )
    .expect("descriptor heap");
    let table = crate::heap::encode_gpu_handle(heap.state.heap_id, 2);

    let cbv_buffer = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("constant buffer");
    let cbv = host_dyn.buffer_address(cbv_buffer).expect("address");

    let target = host_dyn
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("render target");
    let view = host_dyn
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            target,
            Format::R8G8B8A8Unorm,
        ))
        .expect("render target view");
    let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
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
        crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(rtv_storage)),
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

    let (id, first) = signature(&host_dyn, 4);
    let (_, twin) = signature(&host_dyn, 4);
    let (_, other) = signature(&host_dyn, 8);

    let cs = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pipeline");
    let compute_pso = crate::pipeline::new_compute_pipeline(Arc::clone(&host_dyn), cs);
    let graphics_pso = crate::pipeline::new_graphics_pipeline(
        Arc::clone(&host_dyn),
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
        ),
    );

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        descriptors,
        Arc::new(BufferAddressRegistry::default()),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");

    Env {
        host,
        host_dyn,
        cl,
        signature: first,
        twin,
        other,
        compute_pso,
        graphics_pso,
        heap,
        table,
        table_range: DescriptorRange::new(host_heap, 2, 2),
        cbv,
        rtv,
        _rtv_heap: rtv_heap,
    }
}

impl Env {
    fn bind_compute(&self) {
        let list = self.cl.as_void_ptr();
        let heaps = [self.heap.as_void_ptr()];
        // SAFETY: Live command list, heap, root signature and pipeline objects.
        unsafe {
            cmd_set_descriptor_heaps(list, 1, heaps.as_ptr());
            cmd_set_compute_root_signature(list, self.signature.as_void_ptr());
            cmd_set_pipeline_state(list, self.compute_pso.as_void_ptr());
            cmd_set_compute_root_32bit_constants(list, 0, 4, CONSTANTS.as_ptr().cast(), 0);
            cmd_set_compute_root_constant_buffer_view(list, 1, self.cbv);
            cmd_set_compute_root_descriptor_table(list, 2, self.table);
        }
    }

    fn bind_graphics(&self) {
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
        // SAFETY: Live command list, heap, view, root signature and pipeline objects.
        unsafe {
            cmd_set_descriptor_heaps(list, 1, heaps.as_ptr());
            cmd_set_graphics_root_signature(list, self.signature.as_void_ptr());
            cmd_set_pipeline_state(list, self.graphics_pso.as_void_ptr());
            cmd_rs_set_viewports(list, 1, &viewport);
            cmd_rs_set_scissor_rects(list, 1, &scissor);
            cmd_om_set_render_targets(list, 1, &self.rtv, 0, std::ptr::null());
            cmd_set_graphics_root_32bit_constants(list, 0, 4, CONSTANTS.as_ptr().cast(), 0);
            cmd_set_graphics_root_constant_buffer_view(list, 1, self.cbv);
            cmd_set_graphics_root_descriptor_table(list, 2, self.table);
        }
    }

    /// Start a segment of `kind`, so that the next work of the other kind needs a new one.
    fn break_segment(&self, kind: CommandListKind) {
        let mut rec = self.cl.state.recording.lock().unwrap();
        rec.ensure_segment_kind(&*self.host_dyn, kind)
            .expect("new segment");
    }

    /// The last segment holds `work`, with all three bindings set on it ahead of that work, both
    /// as recorded and when the closed list is replayed.
    fn assert_bindings_reach_last_segment(&self, work: &str) {
        // SAFETY: Live command list.
        assert_eq!(unsafe { cmd_close(self.cl.as_void_ptr()) }, S_OK);
        {
            let rec = self.cl.state.recording.lock().unwrap();
            let ops = rec.replay_log.last_segment_ops().expect("segment");
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    ReplayOpRef::SetRootConstants { parameter: 0, data } if data == UPDATED.as_slice()
                )),
                "constants are missing from the new segment"
            );
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    ReplayOpRef::SetRootDescriptor { desc: RootDescriptor { parameter: 1, address, .. }, .. }
                        if address == self.cbv
                )),
                "the root view is missing from the new segment"
            );
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    ReplayOpRef::SetDescriptorTable { parameter: 2, ranges }
                        if ranges == [self.table_range].as_slice()
                )),
                "the table is missing from the new segment"
            );
        }
        let recorded = *self
            .cl
            .state
            .collect_closed_segments()
            .expect("closed")
            .last()
            .expect("segment");
        let replayed = self.cl.state.materialize_replay_segments().expect("replay");
        for list in [recorded, *replayed.last().expect("segment")] {
            let ops = self.host.ops_for(list);
            let at = ops.iter().position(|&op| op == work).expect("work");
            for wanted in [
                "set_root_constants",
                "set_root_descriptor",
                "set_descriptor_table",
            ] {
                assert!(
                    ops[..at].contains(&wanted),
                    "no {wanted} before {work}: {ops:?}"
                );
            }
        }
        for list in replayed {
            self.host_dyn.destroy_command_list(list);
        }
        let constants = self.host.root_constant_calls.lock().unwrap();
        assert_eq!(constants.last(), Some(&(0, UPDATED.to_vec())));
    }
}

#[test]
fn compute_bindings_survive_setting_the_same_root_signature() {
    for twin in [false, true] {
        let env = env();
        let list = env.cl.as_void_ptr();
        env.bind_compute();
        let again = if twin { &env.twin } else { &env.signature };
        // SAFETY: Live command list and root signature.
        unsafe {
            cmd_dispatch(list, 1, 1, 1);
            cmd_set_compute_root_signature(list, again.as_void_ptr());
            cmd_set_compute_root_32bit_constant(list, 0, UPDATED[0], 0);
        }
        env.break_segment(CommandListKind::Graphics);
        // SAFETY: Live command list.
        unsafe { cmd_dispatch(list, 1, 1, 1) };
        env.assert_bindings_reach_last_segment("dispatch");
    }
}

#[test]
fn graphics_bindings_survive_setting_the_same_root_signature() {
    for twin in [false, true] {
        let env = env();
        let list = env.cl.as_void_ptr();
        env.bind_graphics();
        let again = if twin { &env.twin } else { &env.signature };
        // SAFETY: Live command list and root signature.
        unsafe {
            cmd_draw_instanced(list, 3, 1, 0, 0);
            cmd_set_graphics_root_signature(list, again.as_void_ptr());
            cmd_set_graphics_root_32bit_constant(list, 0, UPDATED[0], 0);
        }
        env.break_segment(CommandListKind::Compute);
        // SAFETY: Live command list.
        unsafe { cmd_draw_instanced(list, 3, 1, 0, 0) };
        env.assert_bindings_reach_last_segment("draw");
    }
}

#[test]
fn a_different_or_cleared_root_signature_drops_every_binding() {
    let env = env();
    let list = env.cl.as_void_ptr();
    let empty = |state: &PhaseRootState| {
        state.constants.is_empty() && state.descriptors.is_empty() && state.tables.is_empty()
    };

    env.bind_compute();
    env.bind_graphics();
    // SAFETY: Live command list and root signature.
    unsafe { cmd_set_compute_root_signature(list, env.other.as_void_ptr()) };
    {
        let rec = env.cl.state.recording.lock().unwrap();
        assert!(empty(&rec.compute_root));
        // The two phases have their own root signature.
        assert!(!empty(&rec.graphics_root));
    }
    // SAFETY: Live command list and root signature.
    unsafe { cmd_set_graphics_root_signature(list, env.other.as_void_ptr()) };
    assert!(empty(&env.cl.state.recording.lock().unwrap().graphics_root));

    env.bind_compute();
    env.bind_graphics();
    // SAFETY: Live command list and root signature.
    unsafe {
        cmd_clear_state(list, std::ptr::null_mut());
        cmd_set_compute_root_signature(list, env.signature.as_void_ptr());
        cmd_set_graphics_root_signature(list, env.signature.as_void_ptr());
    }
    {
        let rec = env.cl.state.recording.lock().unwrap();
        assert!(empty(&rec.compute_root) && empty(&rec.graphics_root));
    }

    env.bind_compute();
    env.bind_graphics();
    // SAFETY: Live command list and root signature.
    unsafe {
        assert_eq!(cmd_close(list), S_OK);
        assert_eq!(
            cmd_reset_inner(list, std::ptr::null_mut(), std::ptr::null_mut()),
            S_OK
        );
        cmd_set_compute_root_signature(list, env.signature.as_void_ptr());
        cmd_set_graphics_root_signature(list, env.signature.as_void_ptr());
    }
    let rec = env.cl.state.recording.lock().unwrap();
    assert!(empty(&rec.compute_root) && empty(&rec.graphics_root));
}

#[test]
fn a_redundant_set_over_live_bindings_is_counted_per_phase() {
    let env = env();
    let list = env.cl.as_void_ptr();
    // Other tests count too, so only growth is meaningful.
    let before = crate::cmdlist::snapshot_same_root_signature_sets();
    env.bind_compute();
    env.bind_graphics();
    // SAFETY: Live command list and root signature.
    unsafe {
        cmd_set_compute_root_signature(list, env.signature.as_void_ptr());
        cmd_set_graphics_root_signature(list, env.twin.as_void_ptr());
    }
    let after = crate::cmdlist::snapshot_same_root_signature_sets();
    assert!(after.compute > before.compute);
    assert!(after.graphics > before.graphics);

    let mut phase = PhaseRootState::default();
    assert!(!phase.has_bindings());
    assert!(
        !phase.is_same_signature(&[]),
        "no root signature is set yet"
    );
    phase.bound = true;
    assert!(phase.is_same_signature(&[]));
    assert!(!phase.has_bindings());
    phase.constants.insert(0, vec![1]);
    assert!(phase.has_bindings());
}

#[test]
fn a_multi_argument_signature_is_logged_once_per_layout_with_its_indices() {
    use crate::cmdlist::indirect::MultiArgLog;
    use crate::command_signature::IndirectArgumentDesc as Argument;
    let layout = |root_parameter_index| {
        [
            Argument::Constant {
                root_parameter_index,
                dest_offset_in_32bit_values: 3,
                num_32bit_values_to_set: 2,
            },
            Argument::VertexBufferView { slot: 1 },
            Argument::UnorderedAccessView {
                root_parameter_index: 9,
            },
            Argument::Dispatch,
        ]
    };
    let log = MultiArgLog::default();
    assert_eq!(
        log.claim(&layout(7)).as_deref(),
        Some(
            "[nyxia-d3d12] execute_indirect_multi_arg args=4 \
             layout=constant(param=7,offset=3,count=2),vertex_buffer_view(slot=1),\
             unordered_access_view(param=9),dispatch"
        )
    );
    assert_eq!(log.claim(&layout(7)), None);
    // The same kinds with another index are another layout.
    assert!(log.claim(&layout(8)).is_some());

    let claimed = (0..100).filter_map(|index| log.claim(&layout(100 + index)));
    assert_eq!(claimed.count(), 64 - 2, "64 layouts in all");
    assert_eq!(log.claim(&layout(1000)), None);
}
