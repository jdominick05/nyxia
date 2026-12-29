//! A null root view replaces the binding with one the shader's size check refuses.

use std::sync::Arc;

use gantry_host_api::command::{CommandListKind, RootDescriptor};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

use super::*;
use crate::cmdlist::draws::cmd_dispatch;
use crate::cmdlist::recording::ReplayOp;
use crate::cmdlist::roots::{
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
    cmd_set_compute_root_signature, cmd_set_compute_root_unordered_access_view,
};

const GUEST_VA: u64 = 0x4_0000_0000;

/// Set the CBV, SRV and UAV of a three-parameter signature to `address`, dispatch, and return
/// what the host was given.
fn bind_and_dispatch(
    host: &ReplayTestHost,
    list: *mut std::ffi::c_void,
    address: u64,
) -> Vec<RootDescriptor> {
    host.root_descriptor_calls.lock().unwrap().clear();
    // SAFETY: Live command list with a root signature and pipeline set.
    unsafe {
        cmd_set_compute_root_constant_buffer_view(list, 0, address);
        cmd_set_compute_root_shader_resource_view(list, 1, address);
        cmd_set_compute_root_unordered_access_view(list, 2, address);
        cmd_dispatch(list, 1, 1, 1);
    }
    let mut calls = host.root_descriptor_calls.lock().unwrap().clone();
    calls.sort_by_key(|call| call.parameter);
    calls
}

fn assert_null_views_replace_bindings(xbox: bool) {
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer = host_dyn
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("buffer");
    let bda = host_dyn.buffer_address(buffer).expect("address");
    let addrs = Arc::new(BufferAddressRegistry::default());
    addrs.insert(GUEST_VA, 512, buffer);

    let id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ]))
        .expect("root signature");
    let signature = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        id,
        vec![
            RootParamMeta::Cbv {
                shader_register: 0,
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
        ],
        Vec::new(),
    );
    let pipeline = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pipeline");
    let pso = crate::pipeline::new_compute_pipeline(Arc::clone(&host_dyn), pipeline);

    let descriptors = Arc::new(DescriptorRegistry::new());
    let kind = crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
    let cl = if xbox {
        let dual = Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
        new_xbox_command_list(
            Arc::clone(&host_dyn),
            descriptors,
            addrs,
            dual,
            kind,
            std::ptr::null_mut(),
        )
    } else {
        new_command_list(
            Arc::clone(&host_dyn),
            descriptors,
            addrs,
            kind,
            std::ptr::null_mut(),
        )
    }
    .expect("command list");
    let list = cl.as_void_ptr();
    // SAFETY: Live command list, root signature and pipeline objects.
    unsafe {
        cmd_set_compute_root_signature(list, signature.as_void_ptr());
        cmd_set_pipeline_state(list, pso.as_void_ptr());
    }

    let null = |parameter| RootDescriptor {
        parameter,
        address: 0,
        size: 1,
    };
    let nulls = [null(0), null(1), null(2)];
    // Set before anything is bound, and again over live bindings.
    assert_eq!(bind_and_dispatch(&host, list, 0), nulls, "xbox={xbox}");
    let bound = bind_and_dispatch(&host, list, GUEST_VA);
    assert_eq!(bound.len(), 3, "xbox={xbox}");
    assert!(
        bound
            .iter()
            .all(|call| call.address == bda && call.size > 1),
        "xbox={xbox}: {bound:?}"
    );
    // The setter for another kind of parameter changes nothing, null or not.
    // SAFETY: Live command list.
    unsafe { cmd_set_compute_root_shader_resource_view(list, 0, 0) };
    assert_eq!(
        cl.state.recording.lock().unwrap().compute_root.descriptors[&0].0,
        bda,
        "xbox={xbox}"
    );
    assert_eq!(bind_and_dispatch(&host, list, 0), nulls, "xbox={xbox}");

    // A new segment starts from the tracked bindings, so the null views have to be among them.
    cl.state
        .recording
        .lock()
        .unwrap()
        .ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
        .expect("new segment");
    // SAFETY: Live command list with a root signature and pipeline set.
    unsafe {
        cmd_dispatch(list, 1, 1, 1);
        assert_eq!(cmd_close(list), S_OK);
    }
    let rec = cl.state.recording.lock().unwrap();
    let ops = &rec.segments.last().expect("segment").replay_ops;
    let mut replayed: Vec<RootDescriptor> = ops
        .iter()
        .filter_map(|op| match op {
            ReplayOp::SetRootDescriptor(view) | ReplayOp::SetMutatingRootDescriptor(view) => {
                Some(*view)
            }
            _ => None,
        })
        .collect();
    replayed.sort_by_key(|view| view.parameter);
    assert_eq!(replayed, nulls, "xbox={xbox}");
}

#[test]
fn a_null_root_view_replaces_the_binding_on_a_desktop_list() {
    assert_null_views_replace_bindings(false);
}

#[test]
fn a_null_root_view_replaces_the_binding_on_an_xbox_list() {
    assert_null_views_replace_bindings(true);
}
