//! A null root view replaces the binding: a zeroed page, bound with a size that the shader's
//! size check refuses.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::command::{CommandListKind, RootDescriptor};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

use super::*;
use crate::cmdlist::draws::cmd_dispatch;
use crate::cmdlist::null_view::NullRootPages;
use crate::cmdlist::recording::ReplayOpRef;
use crate::cmdlist::roots::{
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
    cmd_set_compute_root_signature, cmd_set_compute_root_unordered_access_view,
};

const GUEST_VA: u64 = 0x4_0000_0000;

fn null_views_counted() -> u64 {
    crate::trace::snapshot_gpu_execution_milestones().null_root_views_bound
}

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
    // Held because other tests reset the process-wide counters.
    let _milestones = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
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

    // The setter for another kind of parameter makes no page.
    let buffers = host.created_buffers.load(Ordering::Relaxed);
    // SAFETY: Live command list.
    unsafe { cmd_set_compute_root_shader_resource_view(list, 0, 0) };
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), buffers);

    // Set before anything is bound.
    let count = null_views_counted();
    let first = bind_and_dispatch(&host, list, 0);
    assert!(null_views_counted() >= count + 3);
    let pages = &cl.state.descriptors.null_root_pages;
    let page = |writable| pages.address(&host_dyn, writable).expect("null page");
    let (read, write) = (page(false), page(true));
    assert!(read != 0 && write != 0 && read != write && read != bda && write != bda);
    for writable in [false, true] {
        let buffer = pages.buffer(writable).expect("null page buffer");
        let mut mapped = host_dyn.map_buffer(buffer, 0, 64 * 1024).expect("map");
        let mut bytes = vec![0xFF; 64 * 1024];
        mapped.read(0, &mut bytes).expect("read");
        assert!(bytes.iter().all(|byte| *byte == 0), "writable={writable}");
        host_dyn.unmap_buffer(mapped);
    }
    // CBV and SRV read one page, the UAV has its own.
    let null = |parameter, address| RootDescriptor {
        parameter,
        address,
        size: 1,
    };
    let nulls = [null(0, read), null(1, read), null(2, write)];
    assert_eq!(first, nulls, "xbox={xbox}");
    // And again over live bindings.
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
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.seal_segment_before_next_work = true;
        rec.ensure_segment_kind(&*host_dyn, CommandListKind::Graphics)
            .expect("new segment");
    }
    // SAFETY: Live command list with a root signature and pipeline set.
    unsafe {
        cmd_dispatch(list, 1, 1, 1);
        assert_eq!(cmd_close(list), S_OK);
    }
    let rec = cl.state.recording.lock().unwrap();
    let ops = rec.replay_log.last_segment_ops().expect("segment");
    let mut replayed: Vec<RootDescriptor> = ops
        .iter()
        .filter_map(|op| match op {
            ReplayOpRef::SetRootDescriptor { desc: view, .. }
            | ReplayOpRef::SetMutatingRootDescriptor { desc: view, .. } => Some(view),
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

/// A list with one root CBV and no page for a null view yet.
fn list_without_pages(
    host: &Arc<ReplayTestHost>,
    xbox: bool,
) -> (
    crate::com::ComPtr<ID3D12GraphicsCommandList>,
    crate::com::ComPtr<crate::root_sig::ID3D12RootSignature>,
) {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Cbv {
            shader_register: 0,
            register_space: 0,
        }]))
        .expect("root signature");
    let signature = crate::root_sig::new_root_signature(
        Arc::clone(&host_dyn),
        id,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );
    let descriptors = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let kind = crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
    let cl = if xbox {
        let dual = Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
        new_xbox_command_list(
            host_dyn,
            descriptors,
            addrs,
            dual,
            kind,
            std::ptr::null_mut(),
        )
    } else {
        new_command_list(host_dyn, descriptors, addrs, kind, std::ptr::null_mut())
    }
    .expect("command list");
    // SAFETY: Live command list and root signature.
    unsafe { cmd_set_compute_root_signature(cl.as_void_ptr(), signature.as_void_ptr()) };
    (cl, signature)
}

fn set_null_view_without_memory(xbox: bool) {
    let host = Arc::new(ReplayTestHost::new());
    let (cl, _signature) = list_without_pages(&host, xbox);
    let _milestones = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = crate::trace::snapshot_gpu_execution_milestones();
    host.fail_create_buffer.store(true, Ordering::Release);
    // SAFETY: Live command list.
    unsafe { cmd_set_compute_root_constant_buffer_view(cl.as_void_ptr(), 0, 0) };
    host.fail_create_buffer.store(false, Ordering::Release);

    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.null_root_views_bound, 0);
    assert_eq!(delta.null_root_views_dropped, u64::from(xbox));
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .compute_root
            .descriptors
            .is_empty()
    );
    // SAFETY: Live command list.
    let closed = unsafe { cmd_close(cl.as_void_ptr()) };
    assert_eq!(closed == S_OK, xbox, "xbox={xbox}");
}

#[test]
fn an_xbox_list_records_nothing_when_there_is_no_memory_for_a_null_view() {
    set_null_view_without_memory(true);
}

#[test]
fn a_desktop_list_fails_close_when_there_is_no_memory_for_a_null_view() {
    set_null_view_without_memory(false);
}

#[test]
fn the_null_pages_are_destroyed_only_after_the_host_has_gone_idle() {
    for idle_fails in [false, true] {
        let host = Arc::new(ReplayTestHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let pages = NullRootPages::default();
        pages.address(&host_dyn, false).expect("read page");
        pages.address(&host_dyn, true).expect("write page");
        host.fail_wait_idle.store(idle_fails, Ordering::Release);
        let destroyed = host.destroyed_buffers.load(Ordering::Relaxed);
        let waits = host.wait_idle_calls.load(Ordering::Relaxed);
        drop(pages);
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), waits + 1);
        assert_eq!(
            host.destroyed_buffers.load(Ordering::Relaxed) - destroyed,
            if idle_fails { 0 } else { 2 },
            "idle_fails={idle_fails}"
        );
    }
}
