//! Draws and dispatches whose pipeline is still compiling.

use super::*;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc};
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc, TableRange};

use super::indirect_tests::{
    IndirectRecordingHost, RecordedIndirectCall, arg_simple, make_buffer_res, make_cmdsig,
};
use super::recording::{GuestExtentBindMeta, ReplayOpRef};
use crate::cmdlist::draws::{
    cmd_draw_indexed_instanced, cmd_ia_set_primitive_topology, cmd_rs_set_viewports,
};
use crate::cmdlist::roots::{
    cmd_set_compute_root_32bit_constants, cmd_set_compute_root_constant_buffer_view,
    cmd_set_compute_root_unordered_access_view, cmd_set_descriptor_heaps,
};
use crate::device::{DeviceOrigin, create_device, create_device_with_callbacks_and_origin};
use crate::heap::{
    BufferViewMeta, DESCRIPTOR_HANDLE_INCREMENT, HeapCpuBacking, OwnedHeapBacking,
    encode_gpu_handle, new_descriptor_heap, try_alloc_descriptor_heap_storage,
};
use crate::pipeline::{
    ComputePipelineTemplate, ComputeSpirvMeta, PipelineKind,
    new_compute_pipeline_with_shared_template,
};
use crate::pipeline_wait::{
    self, Interval, Request, TEST_INTERVAL, TEST_LOCK, TEST_PRESENTED, WRITES_UNKNOWN, Writes,
};
use crate::queue::new_command_queue_for_origin_with_descriptors;
use crate::resource::{ID3D12Resource, UploadTracker};
use crate::root_sig::{RootParamMeta, new_root_signature};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_INDIRECT_ARGUMENT_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_DESC, D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105, D3D12_INDIRECT_ARGUMENT_UNION, D3D12_VIEWPORT,
};

const CEILING: Duration = Duration::from_secs(2);
const LIMIT: Duration = Duration::from_millis(50);

/// The limit switched on for this thread, until the guard drops.
pub(super) struct Limited(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Limited {
    pub(super) fn new(presents: u64) -> Self {
        let guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        pipeline_wait::clear_stale_for_test();
        pipeline_wait::reset_budget_for_test();
        TEST_INTERVAL.set(Some(Interval {
            limit: LIMIT,
            ceiling: CEILING,
            heavy_bytes: 0,
            presents,
            since_present: Duration::ZERO,
        }));
        // The title presented just now, and does not again.
        TEST_PRESENTED.set(Some(Instant::now()));
        Self(guard)
    }

    /// Bounded waits time out immediately (zero real-time wait).
    fn instant(presents: u64) -> Self {
        let guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        pipeline_wait::clear_stale_for_test();
        pipeline_wait::exhaust_budget_for_test(presents);
        TEST_INTERVAL.set(Some(Interval {
            limit: Duration::ZERO,
            ceiling: Duration::ZERO,
            heavy_bytes: 0,
            presents,
            since_present: Duration::ZERO,
        }));
        TEST_PRESENTED.set(Some(Instant::now()));
        Self(guard)
    }
}

impl Drop for Limited {
    fn drop(&mut self) {
        TEST_PRESENTED.set(None);
        TEST_INTERVAL.set(None);
        pipeline_wait::clear_stale_for_test();
        pipeline_wait::reset_budget_for_test();
    }
}

/// Start the compile the template's bind will find, held until the sender is used.
fn hold(
    key: (u64, Option<PrimitiveTopology>),
    compile: impl FnOnce() + Send + 'static,
) -> Sender<()> {
    hold_result(key, move || {
        compile();
        Ok(())
    })
}

fn hold_result(
    key: (u64, Option<PrimitiveTopology>),
    compile: impl FnOnce() -> GpuResult<()> + Send + 'static,
) -> Sender<()> {
    let (release, held) = channel::<()>();
    let held = Mutex::new(held);
    pipeline_wait::start(
        Request {
            key,
            device: 0,
            stage: "compute",
            digest: [7; 32],
            heavy: false,
        },
        move || {
            held.lock().unwrap().recv().ok();
            compile()
        },
    )
    .expect("a compile thread");
    release
}

fn until(done: impl Fn() -> bool) {
    let waiting = Instant::now();
    while !done() {
        assert!(waiting.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn empty_root_signature(host: &Arc<dyn HostGpu>) -> gantry_host_api::RootSignatureId {
    host.create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs")
}

/// A held compute pipeline: the state, its template and what lets the compile end.
pub(super) fn held_compute(
    host: &Arc<dyn HostGpu>,
    marker: u32,
) -> (
    ComPtr<crate::pipeline::ID3D12PipelineState>,
    Arc<ComputePipelineTemplate>,
    Sender<()>,
) {
    let pso = deferred_compute_pso(host, empty_root_signature(host), marker);
    let PipelineKind::Compute(template) = &pso.state.kind else {
        panic!("compute");
    };
    let template = Arc::clone(template);
    let (job_template, job_host) = (Arc::clone(&template), Arc::clone(host));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold((template.id(), None), move || {
        job_template
            .get_or_create_owned(&job_host, &reaper)
            .map(drop)
            .expect("compiles");
    });
    (pso, template, release)
}

fn compute_reason(list: &ComPtr<ID3D12GraphicsCommandList>) -> Option<&'static str> {
    let rec = list.state.recording.lock().unwrap();
    rec.unavailable_compute_pso.map(|info| info.reason)
}

#[test]
fn a_dispatch_is_held_then_left_out_and_runs_once_its_pipeline_is_ready() {
    let _limited = Limited::new(4_000_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let (pso, template, release) = held_compute(&host_dyn, 77);
    let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: a live list and pipeline.
    let dispatch = || unsafe { super::draws::cmd_dispatch(list.as_void_ptr(), 1, 1, 1) };
    let bind = Instant::now();
    // SAFETY: as above.
    unsafe { cmd_set_pipeline_state(list.as_void_ptr(), pso.as_void_ptr()) };
    assert!(bind.elapsed() < CEILING, "the bind waits the limit only");
    assert_eq!(compute_reason(&list), Some("compiling"));

    // It may run only this once, so it is held until the title has gone the ceiling without a
    // present.
    dispatch();
    let presented = TEST_PRESENTED.get().expect("presented");
    assert!(presented.elapsed() >= CEILING);
    assert_eq!(compute_reason(&list), Some(WRITES_UNKNOWN));
    dispatch();
    assert!(host.captured_dispatches.lock().unwrap().is_empty());

    release.send(()).unwrap();
    until(|| template.is_materialized());
    // The same list, without binding again: the dispatch finds it ready.
    dispatch();
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    assert_eq!(compute_reason(&list), None);
    assert!(list.state.recording.lock().unwrap().skips.gap);
    assert!(!pipeline_wait::anything_stale(), "it ran");
    // SAFETY: as above.
    assert_eq!(unsafe { cmd_close(list.as_void_ptr()) }, S_OK);
}

#[test]
fn what_a_dispatch_may_write_is_told_from_its_bindings() {
    let _limited = Limited::new(4_100_000);
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let buffer = BufferId::new(77_001, 0);
    list.state.buffer_addrs.insert(0x7700_0000, 0x1000, buffer);
    let meta = ComputeSpirvMeta {
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };
    let told = |ranges: &[(u64, u64)], unknown| Writes {
        ranges: ranges.to_vec(),
        unknown,
    };
    let mut rec = list.state.recording.lock().unwrap();
    let writes = |rec: &Recording, meta| rec.dispatch_writes(&list.state, meta);
    assert_eq!(
        writes(&rec, Some(meta)),
        told(&[], false),
        "no root signature, no writes"
    );
    assert_eq!(writes(&rec, None), told(&[], true), "not translated yet");

    rec.compute_root.params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let bind = |rec: &mut Recording, va: u64, size: u64| {
        rec.compute_root
            .descriptors
            .insert(0, (va, size, None, None));
        rec.compute_root.descriptor_guest_vas.insert(0, va);
    };
    bind(&mut rec, 0x7700_0200, 0x100);
    assert_eq!(
        writes(&rec, Some(meta)),
        told(&[(0x7700_0200, 0x100)], false)
    );
    bind(&mut rec, 0x9900_0000, 0x100);
    assert_eq!(writes(&rec, Some(meta)), told(&[], true), "no buffer there");

    rec.compute_root.params = vec![RootParamMeta::ResourceHeap];
    assert_eq!(writes(&rec, Some(meta)), told(&[], true));
}

#[test]
fn arguments_a_left_out_dispatch_should_have_written_are_not_read() {
    let _limited = Limited::new(4_200_000);
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let device = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    // The first time such a dispatch is seen: no draw has read these arguments yet.
    let (gpu_args, _) =
        make_buffer_res(&host, 64, MemoryClass::Device, true, 0x6600_0000, &tracker);
    let (cpu_args, _) =
        make_buffer_res(&host, 64, MemoryClass::Upload, true, 0x6700_0000, &tracker);
    let signature = make_cmdsig(
        &device,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );
    let (writer, writer_template, release) = held_compute(&host, 78);
    let other = deferred_compute_pso(&host, empty_root_signature(&host), 79);
    let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let cp = list.as_void_ptr();
    let indirect = |args: &ComPtr<ID3D12Resource>| {
        // SAFETY: a live list, signature and buffer.
        unsafe {
            ((*list.vtbl).execute_indirect)(
                cp,
                signature,
                1,
                args.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
    };
    let recorded = || host_impl.calls.lock().unwrap().len();
    let left_out = || pipeline_wait::pipeline_wait_snapshot().indirect_left_out;
    let ready = |pso: &ComPtr<crate::pipeline::ID3D12PipelineState>| {
        // SAFETY: as above.
        unsafe { cmd_set_pipeline_state(cp, pso.as_void_ptr()) };
    };

    // The other pipeline is compiled before the writer is left out.
    TEST_INTERVAL.set(None);
    ready(&other);
    TEST_INTERVAL.set(Some(Interval {
        limit: LIMIT,
        ceiling: CEILING,
        heavy_bytes: 0,
        presents: 4_200_000,
        since_present: Duration::ZERO,
    }));
    ready(&writer);
    // SAFETY: as above.
    unsafe { super::draws::cmd_dispatch(cp, 1, 1, 1) };
    ready(&other);
    let (calls, skipped) = (recorded(), left_out());
    indirect(&gpu_args);
    assert_eq!(recorded(), calls, "GPU-written arguments may be stale");
    assert_eq!(left_out(), skipped + 1);
    indirect(&cpu_args);
    assert_eq!(left_out(), skipped + 1, "what the CPU wrote is not stale");

    release.send(()).unwrap();
    until(|| writer_template.is_materialized());
    ready(&writer);
    // SAFETY: as above.
    unsafe { super::draws::cmd_dispatch(cp, 1, 1, 1) };
    ready(&other);
    let calls = recorded();
    indirect(&gpu_args);
    assert_eq!(recorded(), calls + 1, "the writer ran");
    assert_eq!(left_out(), skipped + 1);
    // SAFETY: as above.
    assert_eq!(unsafe { cmd_close(cp) }, S_OK);
}

#[test]
fn an_xbox_ext_indirect_dispatch_waits_for_its_pipeline_too() {
    let _limited = Limited::new(4_250_000);
    let host: Arc<dyn HostGpu> = Arc::new(IndirectRecordingHost::new());
    let device = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let tracker = UploadTracker::default();
    let (args, _) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0x6800_0000, &tracker);
    let signature = make_cmdsig(
        &device,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)],
        std::ptr::null_mut(),
    );
    let (pso, template, release) = held_compute(&host, 80);
    let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let left_out_before = pipeline_wait::pipeline_wait_snapshot().indirect_left_out;
    // SAFETY: a live list, pipeline, signature and buffer.
    unsafe {
        cmd_set_pipeline_state(list.as_void_ptr(), pso.as_void_ptr());
        ((*list.vtbl).execute_indirect)(
            list.as_void_ptr(),
            signature,
            1,
            args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(compute_reason(&list), Some(WRITES_UNKNOWN), "waited for");
    assert!(pipeline_wait::anything_stale(), "and its outputs noted");
    assert_eq!(
        pipeline_wait::pipeline_wait_snapshot().indirect_left_out,
        left_out_before,
        "compiling indirect dispatch skips via skip_ledger, not stale_arguments"
    );
    {
        let rec = list.state.recording.lock().unwrap();
        assert!(rec.skips.gap);
        assert_eq!(rec.skips.pending.iter().map(|&(_, c, _)| c).sum::<u64>(), 1);
    }

    release.send(()).unwrap();
    until(|| template.is_materialized());
    // SAFETY: as above.
    unsafe {
        cmd_set_pipeline_state(list.as_void_ptr(), pso.as_void_ptr());
    }
    assert!(
        pipeline_wait::anything_stale(),
        "rebinding without dispatching keeps outputs stale"
    );
    // SAFETY: as above.
    unsafe {
        super::draws::cmd_dispatch(list.as_void_ptr(), 1, 1, 1);
        assert_eq!(cmd_close(list.as_void_ptr()), S_OK);
    }
    assert!(!pipeline_wait::anything_stale());
}

#[test]
fn a_draw_is_left_out_while_its_graphics_pipeline_compiles() {
    let _limited = Limited::new(4_300_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let pso = deferred_graphics_pso(&host_dyn, empty_root_signature(&host_dyn), 3);
    let PipelineKind::Graphics(template) = &pso.state.kind else {
        panic!("graphics");
    };
    let template = Arc::clone(template);
    let (job_template, job_host) = (Arc::clone(&template), Arc::clone(&host_dyn));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold(
        (template.id(), Some(PrimitiveTopology::TriangleList)),
        move || {
            job_template
                .get_or_create_owned(&job_host, &reaper, PrimitiveTopology::TriangleList)
                .map(drop)
                .expect("compiles");
        },
    );
    let record = |draw: bool| {
        let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
        let started = Instant::now();
        // SAFETY: a live list and pipeline.
        unsafe {
            cmd_set_pipeline_state(list.as_void_ptr(), pso.as_void_ptr());
            if draw {
                super::draws::cmd_draw_instanced(list.as_void_ptr(), 3, 1, 0, 0);
            }
            assert_eq!(cmd_close(list.as_void_ptr()), S_OK, "the list stays good");
        }
        assert!(started.elapsed() < CEILING);
        (replay_draw_op_count(&host, &list), list)
    };
    let (draws, list) = record(true);
    assert_eq!(draws, 0);
    assert_eq!(
        list.state
            .recording
            .lock()
            .unwrap()
            .unavailable_graphics_pso
            .map(|info| info.reason),
        Some("compiling")
    );
    release.send(()).unwrap();
    until(|| template.is_settled(PrimitiveTopology::TriangleList));
    // No render target is bound here, so only the bind is looked at.
    let (_, list) = record(false);
    assert!(
        list.state
            .recording
            .lock()
            .unwrap()
            .unavailable_graphics_pso
            .is_none(),
        "used from the next bind"
    );
}

#[test]
fn a_mesh_draw_is_left_out_while_its_pipeline_compiles() {
    let _limited = Limited::new(4_400_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let pso = deferred_mesh_pso(&host_dyn, empty_root_signature(&host_dyn), 4);
    let PipelineKind::Mesh(template) = &pso.state.kind else {
        panic!("mesh");
    };
    let template = Arc::clone(template);
    let (job_template, job_host) = (Arc::clone(&template), Arc::clone(&host_dyn));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold((template.id(), None), move || {
        job_template
            .get_or_create_owned(&job_host, &reaper)
            .map(drop)
            .expect("compiles");
    });
    let bind = || {
        let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
        // SAFETY: a live list and pipeline.
        unsafe { cmd_set_pipeline_state(list.as_void_ptr(), pso.as_void_ptr()) };
        let bound = list.state.recording.lock().unwrap().graphics_pso.is_some();
        // SAFETY: as above.
        assert_eq!(unsafe { cmd_close(list.as_void_ptr()) }, S_OK);
        bound
    };
    assert!(!bind());
    release.send(()).unwrap();
    until(|| template.is_materialized());
    assert!(bind());
}

#[test]
fn pending_compute_dispatch_flushes_all_roots_tables_and_copied_slots_under_partial_flush() {
    let _limited = Limited::new(4_500_000);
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
    let (dst_storage, _) = try_alloc_descriptor_heap_storage(16).expect("dst storage");
    let dst_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(dst_storage)),
        vec![CpuDescriptorSlot::Empty; 16],
    )
    .expect("dst heap");
    let table_handle = encode_gpu_handle(dst_heap.state.heap_id, 2);

    let buf_a = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("cbv a");
    let buf_b = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("cbv b");
    let cbv_a = host_dyn.buffer_address(buf_a).expect("addr a");
    let cbv_b = host_dyn.buffer_address(buf_b).expect("addr b");

    let mut src_heap_desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, 4);
    src_heap_desc.shader_visible = false;
    let src_host_heap = host_dyn
        .create_descriptor_heap(&src_heap_desc)
        .expect("src host descriptor heap");
    host_dyn
        .write_descriptors(
            src_host_heap,
            0,
            &[Descriptor::Buffer(BufferView::raw(cbv_b, 256))],
        )
        .expect("write src slot 0");
    let (src_storage, _) = try_alloc_descriptor_heap_storage(4).expect("src storage");
    let src_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        },
        Some(src_host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(src_storage)),
        vec![
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(cbv_b, 256))),
            CpuDescriptorSlot::Empty,
            CpuDescriptorSlot::Empty,
            CpuDescriptorSlot::Empty,
        ],
    )
    .expect("src heap");

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 4)];
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &table_ranges,
            },
        ]))
        .expect("rs");
    let params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParamMeta::Cbv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: table_ranges.to_vec(),
        },
    ];
    let rs = new_root_signature(Arc::clone(&host_dyn), rs_id, params.clone(), Vec::new());

    let pso_ready = new_compute_pipeline_with_shared_template(
        Arc::clone(&host_dyn),
        Arc::new(ComputePipelineTemplate::new(
            rs_id,
            Arc::new(vec![0x0723_0203, 101]),
            None,
            None,
            None,
        )),
        params.clone(),
        ComputeSpirvMeta::default(),
    );
    let pending_template = Arc::new(ComputePipelineTemplate::new(
        rs_id,
        Arc::new(vec![0x0723_0203, 102]),
        None,
        None,
        None,
    ));
    let pso_pending = new_compute_pipeline_with_shared_template(
        Arc::clone(&host_dyn),
        Arc::clone(&pending_template),
        params,
        ComputeSpirvMeta::default(),
    );

    let (job_tmpl, job_host) = (Arc::clone(&pending_template), Arc::clone(&host_dyn));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold((pending_template.id(), None), move || {
        job_tmpl
            .get_or_create_owned(&job_host, &reaper)
            .map(drop)
            .expect("compiles");
    });

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");
    let cp = cl.as_void_ptr();
    let consts = [11u32, 22, 33, 44];
    let heaps = [dst_heap.as_void_ptr()];

    // Pre-compile `pso_ready` and run an initial dispatch so partial-root-flush clears all dirty bits.
    TEST_INTERVAL.set(None);
    // SAFETY: live command list, root signature, heap, and pipelines.
    unsafe {
        cmd_set_compute_root_signature(cp, rs.as_void_ptr());
        cmd_set_descriptor_heaps(cp, 1, heaps.as_ptr());
        cmd_set_compute_root_32bit_constants(cp, 0, 4, consts.as_ptr().cast(), 0);
        cmd_set_compute_root_constant_buffer_view(cp, 1, cbv_a);
        cmd_set_compute_root_descriptor_table(cp, 2, table_handle);
        cmd_set_pipeline_state(cp, pso_ready.as_void_ptr());
        super::draws::cmd_dispatch(cp, 1, 1, 1);
    }
    assert!(
        !cl.state.recording.lock().unwrap().compute_root.is_dirty(),
        "initial dispatch cleared dirty bits"
    );

    // Clear recorded host calls before binding the pending compute pipeline.
    host.root_constant_calls.lock().unwrap().clear();
    host.root_descriptor_calls.lock().unwrap().clear();
    host.table_calls.lock().unwrap().clear();
    host.write_descriptor_calls.lock().unwrap().clear();
    host.captured_dispatches.lock().unwrap().clear();

    TEST_INTERVAL.set(Some(Interval {
        limit: LIMIT,
        ceiling: CEILING,
        heavy_bytes: 0,
        presents: 4_500_000,
        since_present: Duration::ZERO,
    }));

    // Bind `pso_pending` (past limit -> pending), update ONLY param 1, leave param 0 constants
    // and param 2 table untouched, and copy descriptors by run (slot 2 populated, slot 3 emptied).
    // SAFETY: live command list, device, and descriptor handles.
    unsafe {
        cmd_set_pipeline_state(cp, pso_pending.as_void_ptr());
        cmd_set_compute_root_constant_buffer_view(cp, 1, cbv_b);
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            2,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: dst_heap.state.entry.cpu_base() + 2 * DESCRIPTOR_HANDLE_INCREMENT,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: src_heap.state.entry.cpu_base(),
            },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert_eq!(compute_reason(&cl), Some("compiling"));

    // Finish compiling `pso_pending`, then dispatch without re-binding PSO or untouched roots.
    release.send(()).unwrap();
    until(|| pending_template.is_materialized());
    // SAFETY: live command list.
    unsafe {
        super::draws::cmd_dispatch(cp, 2, 3, 4);
        assert_eq!(cmd_close(cp), S_OK);
    }

    assert_eq!(
        host.captured_dispatches.lock().unwrap().len(),
        1,
        "pending dispatch ran once compiled"
    );
    assert_eq!(
        host.captured_dispatches.lock().unwrap()[0].1,
        DispatchArgs::new(2, 3, 4)
    );
    // Unchanged param 0 constants MUST be flushed when the pending pipeline binds.
    assert!(
        host.root_constant_calls
            .lock()
            .unwrap()
            .contains(&(0, consts.to_vec())),
        "unchanged root constants must be flushed for the newly bound pending pipeline"
    );
    // Updated param 1 CBV MUST see `cbv_b`.
    assert!(
        host.root_descriptor_calls
            .lock()
            .unwrap()
            .iter()
            .any(|d| d.parameter == 1 && d.address == cbv_b),
        "updated root view must be flushed"
    );
    // Unchanged param 2 table MUST be flushed and slot 3 (emptied by CopyDescriptorsSimple)
    // backfilled with a null descriptor while slot 2 retains the copied buffer view.
    assert!(
        host.table_calls
            .lock()
            .unwrap()
            .iter()
            .any(|(_, param, ranges)| {
                *param == 2 && ranges.as_slice() == [DescriptorRange::new(host_heap, 2, 4)]
            }),
        "unchanged descriptor table must be flushed"
    );
    assert!(
        host.write_descriptor_calls
            .lock()
            .unwrap()
            .iter()
            .any(|(h, start, descs)| {
                *h == host_heap
                    && *start == 3
                    && descs.as_slice() == [Descriptor::Buffer(BufferView::raw(0, 0))]
            }),
        "emptied table slot must receive null backfill before pending dispatch"
    );
    assert_eq!(
        dst_heap.state.entry.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(cbv_b, 256)))
    );
}

#[test]
fn clear_state_drops_pending_compute_and_keeps_recorded_gap() {
    let _limited = Limited::new(4_600_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let (pso, template, release) = held_compute(&host_dyn, 81);
    let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
    let cp = list.as_void_ptr();
    // SAFETY: live command list and pipeline.
    unsafe {
        cmd_set_pipeline_state(cp, pso.as_void_ptr());
        super::draws::cmd_dispatch(cp, 1, 1, 1);
    }
    {
        let rec = list.state.recording.lock().unwrap();
        assert!(rec.skips.pending_compute.is_some());
        assert!(rec.skips.gap);
    }
    // SAFETY: live command list.
    unsafe { cmd_clear_state(cp, std::ptr::null_mut()) };
    {
        let rec = list.state.recording.lock().unwrap();
        assert!(
            rec.skips.pending_compute.is_none(),
            "ClearState must drop pending pipeline binding"
        );
        assert!(rec.unavailable_compute_pso.is_none());
        assert!(
            rec.skips.gap,
            "ClearState must keep gap flag from already-recorded work"
        );
    }
    release.send(()).unwrap();
    until(|| template.is_materialized());
    // Dispatch after ClearState(null) must not re-bind the cleared pending pipeline.
    // SAFETY: live command list.
    unsafe {
        super::draws::cmd_dispatch(cp, 1, 1, 1);
        assert_eq!(cmd_close(cp), S_OK);
    }
    assert!(host.captured_dispatches.lock().unwrap().is_empty());
}

#[test]
fn nothing_changes_before_first_present() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    TEST_INTERVAL.set(None);
    TEST_PRESENTED.set(None);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let rs = empty_root_signature(&host_dyn);
    let gfx = deferred_graphics_pso(&host_dyn, rs, 201);
    let mesh = deferred_mesh_pso(&host_dyn, rs, 202);
    let cs = deferred_compute_pso(&host_dyn, rs, 203);
    let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
    let cp = list.as_void_ptr();
    let bg_before = pipeline_wait::pipeline_wait_snapshot().background_compiles;
    // SAFETY: live command list and pipelines.
    unsafe {
        cmd_set_pipeline_state(cp, gfx.as_void_ptr());
        cmd_set_pipeline_state(cp, mesh.as_void_ptr());
        cmd_set_pipeline_state(cp, cs.as_void_ptr());
        super::draws::cmd_dispatch(cp, 1, 1, 1);
        assert_eq!(cmd_close(cp), S_OK);
    }
    assert_eq!(
        pipeline_wait::pipeline_wait_snapshot().background_compiles,
        bg_before,
        "no background compile thread before first present"
    );
    assert_eq!(host.graphics_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.mesh_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.compute_create_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
}

#[test]
fn reset_and_drop_while_compute_compiles_do_not_block() {
    let _limited = Limited::new(4_700_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let (pso, template, release) = held_compute(&host_dyn, 82);
    let list1 = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let list2 = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: live command lists and pipeline.
    unsafe {
        cmd_set_pipeline_state(list1.as_void_ptr(), pso.as_void_ptr());
        cmd_set_pipeline_state(list2.as_void_ptr(), pso.as_void_ptr());
        assert_eq!(cmd_close(list1.as_void_ptr()), S_OK);
        assert_eq!(
            cmd_reset(
                list1.as_void_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            S_OK
        );
    }
    assert!(
        list1
            .state
            .recording
            .lock()
            .unwrap()
            .skips
            .pending_compute
            .is_none()
    );
    drop(list2);

    release.send(()).unwrap();
    until(|| template.is_materialized());
    // SAFETY: live command list and pipeline.
    unsafe {
        cmd_set_pipeline_state(list1.as_void_ptr(), pso.as_void_ptr());
        super::draws::cmd_dispatch(list1.as_void_ptr(), 1, 1, 1);
        assert_eq!(cmd_close(list1.as_void_ptr()), S_OK);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
}

#[test]
fn failed_pending_compute_compile_degrades_on_xbox_and_fails_close_on_windows() {
    let _limited = Limited::new(4_800_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();

    let run = |is_xbox: bool, marker: u32| {
        let pso = deferred_compute_pso(&host_dyn, empty_root_signature(&host_dyn), marker);
        let PipelineKind::Compute(template) = &pso.state.kind else {
            panic!("compute");
        };
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let release = hold_result((template.id(), None), move || {
            done_bg.store(true, Ordering::Release);
            Err(GpuError::InvalidArgument("synthetic_compute_fail"))
        });
        let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_COMPUTE, is_xbox);
        let cp = list.as_void_ptr();
        // SAFETY: live command list and pipeline.
        unsafe { cmd_set_pipeline_state(cp, pso.as_void_ptr()) };
        assert_eq!(compute_reason(&list), Some("compiling"));
        release.send(()).unwrap();
        until(|| done.load(Ordering::Acquire));
        // Wait briefly for `Job::finish` to publish `state.result` after `compile()` returns.
        until(|| {
            list.state
                .recording
                .lock()
                .unwrap()
                .skips
                .pending_compute
                .as_ref()
                .is_none_or(|p| p.job.result().is_some())
        });
        // SAFETY: live command list.
        unsafe { super::draws::cmd_dispatch(cp, 1, 1, 1) };
        let reason = compute_reason(&list);
        let pending_left = list
            .state
            .recording
            .lock()
            .unwrap()
            .skips
            .pending_compute
            .is_some();
        // SAFETY: live command list.
        let close_hr = unsafe { cmd_close(cp) };
        (reason, pending_left, close_hr)
    };

    let (xbox_reason, xbox_pending, xbox_close) = run(true, 83);
    assert_eq!(xbox_reason, Some("synthetic_compute_fail"));
    assert!(!xbox_pending);
    assert_eq!(xbox_close, S_OK);
    assert!(!pipeline_wait::anything_stale());

    let (win_reason, win_pending, win_close) = run(false, 84);
    assert_eq!(win_reason, None);
    assert!(!win_pending);
    assert_eq!(win_close, E_FAIL);
    assert!(!pipeline_wait::anything_stale());
}

#[test]
fn two_lists_waiting_on_the_same_compute_pipeline_share_one_compile() {
    let _limited = Limited::new(4_900_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let bg_before = pipeline_wait::pipeline_wait_snapshot().background_compiles;
    let (pso, template, release) = held_compute(&host_dyn, 85);
    let list1 = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let list2 = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: live command lists and pipeline.
    unsafe {
        cmd_set_pipeline_state(list1.as_void_ptr(), pso.as_void_ptr());
        cmd_set_pipeline_state(list2.as_void_ptr(), pso.as_void_ptr());
    }
    release.send(()).unwrap();
    until(|| template.is_materialized());
    assert_eq!(
        pipeline_wait::pipeline_wait_snapshot().background_compiles,
        bg_before + 1,
        "both lists must coalesce onto the single compile job"
    );
    // SAFETY: live command lists.
    unsafe {
        super::draws::cmd_dispatch(list1.as_void_ptr(), 1, 1, 1);
        super::draws::cmd_dispatch(list2.as_void_ptr(), 2, 1, 1);
        assert_eq!(cmd_close(list1.as_void_ptr()), S_OK);
        assert_eq!(cmd_close(list2.as_void_ptr()), S_OK);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 2);
}

#[test]
fn submitted_list_with_gap_counts_first_and_replayed_submissions() {
    let _limited = Limited::new(4_950_000);
    let host = Arc::new(ReplayTestHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let tracker = Arc::new(UploadTracker::default());
    let descriptors = Arc::new(DescriptorRegistry::new());
    let queue = new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host_dyn),
        Arc::clone(&tracker),
        Arc::clone(&descriptors),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..D3D12_COMMAND_QUEUE_DESC::default()
        },
        DeviceOrigin::Xbox,
    );
    let pso = deferred_graphics_pso(&host_dyn, empty_root_signature(&host_dyn), 86);
    let PipelineKind::Graphics(template) = &pso.state.kind else {
        panic!("graphics");
    };
    let template = Arc::clone(template);
    let (job_template, job_host) = (Arc::clone(&template), Arc::clone(&host_dyn));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold(
        (template.id(), Some(PrimitiveTopology::TriangleList)),
        move || {
            job_template
                .get_or_create_owned(&job_host, &reaper, PrimitiveTopology::TriangleList)
                .map(drop)
                .expect("compiles");
        },
    );
    let list = new_origin_test_list(&host_dyn, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
    let cp = list.as_void_ptr();
    // SAFETY: live command list and pipeline.
    unsafe {
        cmd_set_pipeline_state(cp, pso.as_void_ptr());
        super::draws::cmd_draw_instanced(cp, 3, 1, 0, 0);
        assert_eq!(cmd_close(cp), S_OK);
    }
    assert!(list.state.recording.lock().unwrap().skips.gap);

    let before = pipeline_wait::pipeline_wait_snapshot();
    let lists = [cp];
    // SAFETY: live queue and closed command list.
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    let after_first = pipeline_wait::pipeline_wait_snapshot();
    assert_eq!(after_first.lists_with_gap, before.lists_with_gap + 1);
    assert_eq!(
        after_first.replayed_lists_with_gap,
        before.replayed_lists_with_gap
    );

    // SAFETY: live queue and closed command list submitted again without Reset.
    unsafe {
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    let after_replay = pipeline_wait::pipeline_wait_snapshot();
    assert_eq!(after_replay.lists_with_gap, before.lists_with_gap + 1);
    assert_eq!(
        after_replay.replayed_lists_with_gap,
        before.replayed_lists_with_gap + 1
    );

    release.send(()).unwrap();
    until(|| template.is_settled(PrimitiveTopology::TriangleList));
}

#[test]
fn table_writes_uses_guest_va_from_buffer_view_meta_not_host_bda() {
    let _limited = Limited::instant(5_000_000);
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let dev = create_device(Arc::clone(&host));
    let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let uav_buf = BufferId::new(77_101, 0);
    let unrelated_buf = BufferId::new(77_102, 0);
    list.state.buffer_addrs.insert(0x7700_0000, 0x1000, uav_buf);
    // An unrelated guest VA that happens to equal the descriptor's host BDA.
    list.state
        .buffer_addrs
        .insert(0x8800_0000, 0x1000, unrelated_buf);

    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .expect("host heap");
    let (storage, _) = try_alloc_descriptor_heap_storage(8).expect("storage");
    let mut slots = vec![CpuDescriptorSlot::Empty; 8];
    slots[2] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0x8800_0200, 0x100)));
    let heap = new_descriptor_heap(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        slots,
    )
    .expect("heap");
    let make_meta = |guest_va: u64, guest_host_bda: u64, size: u64| BufferViewMeta {
        slab_id: None,
        slab_offset: 0,
        size,
        stride: 0,
        format: None,
        is_uav: true,
        is_rtas: false,
        guest_va,
        guest_host_bda,
        currently_shadow: false,
    };
    heap.state
        .entry
        .set_buffer_view_meta(2, Some(make_meta(0x7700_0200, 0x8800_0200, 0x100)));

    let meta = ComputeSpirvMeta {
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };
    let mut rec = list.state.recording.lock().unwrap();
    rec.compute_root.params = vec![RootParamMeta::Table {
        shader_register: 0,
        register_space: 0,
        ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 2)],
    }];
    rec.compute_root
        .unbound_tables
        .insert(0, (Arc::clone(&heap.state.entry), 2));

    // Must resolve `meta.guest_va` (0x7700_0200), not `view.address` (0x8800_0200).
    assert_eq!(
        rec.dispatch_writes(&list.state, Some(meta)),
        Writes {
            ranges: vec![(0x7700_0200, 0x100)],
            unknown: false,
        }
    );

    // Real VkHost case: host BDA is not in `buffer_addrs`, only `meta.guest_va` is.
    heap.state.entry.slots.write().unwrap()[2] =
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0x9999_0000, 0x80)));
    heap.state
        .entry
        .set_buffer_view_meta(2, Some(make_meta(0x7700_0400, 0x9999_0000, 0x80)));
    assert_eq!(
        rec.dispatch_writes(&list.state, Some(meta)),
        Writes {
            ranges: vec![(0x7700_0400, 0x80)],
            unknown: false,
        }
    );

    // Missing `BufferViewMeta` or zero `guest_va` must mark writes unknown even when the host BDA
    // happens to match a registered guest address.
    heap.state.entry.slots.write().unwrap()[2] =
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0x8800_0200, 0x100)));
    heap.state.entry.set_buffer_view_meta(2, None);
    assert!(rec.dispatch_writes(&list.state, Some(meta)).unknown);

    heap.state
        .entry
        .set_buffer_view_meta(2, Some(make_meta(0, 0x8800_0200, 0x100)));
    assert!(rec.dispatch_writes(&list.state, Some(meta)).unknown);

    // Placed-buffer root UAV (`GuestExtentBindMeta { guest_va: 0, placed_rem_src: Some(..) }`)
    // must fall through to `descriptor_guest_vas` instead of returning `0`.
    rec.compute_root.unbound_tables.clear();
    rec.compute_root.params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    rec.compute_root.descriptors.insert(
        0,
        (
            0x9999_0000,
            0x200,
            Some(uav_buf),
            Some(GuestExtentBindMeta {
                guest_va: 0,
                placed_rem_src: Some((0x200, true)),
            }),
        ),
    );
    rec.compute_root.descriptor_guest_vas.insert(0, 0x7700_0500);
    assert_eq!(
        rec.dispatch_writes(&list.state, Some(meta)),
        Writes {
            ranges: vec![(0x7700_0500, 0x200)],
            unknown: false,
        }
    );
}

#[test]
fn compiling_compute_execute_indirect_records_skip_ledger_not_stale_arguments() {
    let _limited = Limited::instant(5_100_000);
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let device = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let (gpu_args, _) =
        make_buffer_res(&host, 64, MemoryClass::Device, true, 0x6900_0000, &tracker);
    let dispatch_sig = make_cmdsig(
        &device,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );
    let draw_sig = make_cmdsig(
        &device,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );

    let (cs_pso, cs_template, cs_release) = held_compute(&host, 180);
    let cs_list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let left_out_before = pipeline_wait::pipeline_wait_snapshot().indirect_left_out;
    // SAFETY: live command list, pipeline, signature, and buffer.
    unsafe {
        cmd_set_pipeline_state(cs_list.as_void_ptr(), cs_pso.as_void_ptr());
        ((*cs_list.vtbl).execute_indirect)(
            cs_list.as_void_ptr(),
            dispatch_sig,
            1,
            gpu_args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(cmd_close(cs_list.as_void_ptr()), S_OK);
    }
    assert_eq!(compute_reason(&cs_list), Some(WRITES_UNKNOWN));
    assert!(pipeline_wait::anything_stale());
    assert_eq!(
        pipeline_wait::pipeline_wait_snapshot().indirect_left_out,
        left_out_before,
        "compiling compute ExecuteIndirect must not be dropped as stale_arguments"
    );
    {
        let rec = cs_list.state.recording.lock().unwrap();
        assert!(rec.skips.gap);
        assert_eq!(
            rec.skips.pending.iter().map(|&(_, c, _)| c).sum::<u64>(),
            1,
            "compiling compute ExecuteIndirect must record in skip_ledger"
        );
    }

    // While compute outputs are stale, a compiling graphics ExecuteIndirect must also route
    // through skip_ledger rather than stale_arguments.
    let gfx_pso = deferred_graphics_pso(&host, empty_root_signature(&host), 181);
    let PipelineKind::Graphics(gfx_template) = &gfx_pso.state.kind else {
        panic!("graphics");
    };
    let gfx_template = Arc::clone(gfx_template);
    let (job_gfx, job_host) = (Arc::clone(&gfx_template), Arc::clone(&host));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let gfx_release = hold(
        (gfx_template.id(), Some(PrimitiveTopology::TriangleList)),
        move || {
            job_gfx
                .get_or_create_owned(&job_host, &reaper, PrimitiveTopology::TriangleList)
                .map(drop)
                .expect("compiles");
        },
    );
    let gfx_list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
    // SAFETY: live command list, pipeline, signature, and buffer.
    unsafe {
        cmd_set_pipeline_state(gfx_list.as_void_ptr(), gfx_pso.as_void_ptr());
        ((*gfx_list.vtbl).execute_indirect)(
            gfx_list.as_void_ptr(),
            draw_sig,
            1,
            gpu_args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(cmd_close(gfx_list.as_void_ptr()), S_OK);
    }
    assert_eq!(
        pipeline_wait::pipeline_wait_snapshot().indirect_left_out,
        left_out_before,
        "compiling graphics ExecuteIndirect must not be dropped as stale_arguments"
    );
    {
        let rec = gfx_list.state.recording.lock().unwrap();
        assert!(rec.skips.gap);
        assert_eq!(
            rec.skips.pending.iter().map(|&(_, c, _)| c).sum::<u64>(),
            1,
            "compiling graphics ExecuteIndirect must record in skip_ledger"
        );
    }
    assert!(
        !host_impl.calls.lock().unwrap().iter().any(|c| matches!(
            c,
            RecordedIndirectCall::Draw(..)
                | RecordedIndirectCall::DrawIndirect(..)
                | RecordedIndirectCall::Dispatch(..)
                | RecordedIndirectCall::DispatchIndirect(..)
                | RecordedIndirectCall::DispatchIndirectEx(..)
        )),
        "no host draw or dispatch should have been recorded"
    );

    cs_release.send(()).unwrap();
    gfx_release.send(()).unwrap();
    until(|| cs_template.is_materialized());
    until(|| gfx_template.is_settled(PrimitiveTopology::TriangleList));
}

#[test]
fn templates_and_reapers_get_distinct_monotonic_ids_across_drops() {
    let _limited = Limited::instant(5_200_000);
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let rs = empty_root_signature(&host);

    let mut template_ids = HashSet::new();
    let mut prev_template_id = 0u64;
    let mut reaper_ids = HashSet::new();
    let mut prev_reaper_id = 0u64;
    for i in 0..64u32 {
        let gfx = deferred_graphics_pso(&host, rs, i);
        let PipelineKind::Graphics(g) = &gfx.state.kind else {
            panic!("graphics");
        };
        assert!(g.id() > prev_template_id);
        prev_template_id = g.id();
        assert!(template_ids.insert(g.id()));
        drop(gfx);

        let mesh = deferred_mesh_pso(&host, rs, i);
        let PipelineKind::Mesh(m) = &mesh.state.kind else {
            panic!("mesh");
        };
        assert!(m.id() > prev_template_id);
        prev_template_id = m.id();
        assert!(template_ids.insert(m.id()));
        drop(mesh);

        let cs = deferred_compute_pso(&host, rs, i);
        let PipelineKind::Compute(c) = &cs.state.kind else {
            panic!("compute");
        };
        assert!(c.id() > prev_template_id);
        prev_template_id = c.id();
        assert!(template_ids.insert(c.id()));
        drop(cs);

        let reaper = DeferredHostHandleReaper::new_detached();
        assert!(reaper.id() > prev_reaper_id);
        prev_reaper_id = reaper.id();
        assert!(reaper_ids.insert(reaper.id()));
        drop(reaper);
    }

    // A newly allocated compute template after drop gets a new ID and cannot clear the dropped
    // template's stale entry; draining the owning device reaper clears it.
    let reaper = DeferredHostHandleReaper::new_detached();
    let t1 = ComputePipelineTemplate::new(rs, Arc::new(vec![0x0723_0203, 901]), None, None, None);
    let id1 = t1.id();
    pipeline_wait::mark_stale(
        id1,
        reaper.id(),
        &Writes {
            ranges: vec![(0x5500_0000, 0x100)],
            unknown: false,
        },
    );
    drop(t1);

    let t2 = ComputePipelineTemplate::new(rs, Arc::new(vec![0x0723_0203, 902]), None, None, None);
    assert_ne!(t2.id(), id1);
    pipeline_wait::stale_ran(t2.id());
    assert!(pipeline_wait::reads_stale(0x5500_0000, 4));

    pipeline_wait::drain(reaper.id());
    assert!(!pipeline_wait::anything_stale());
}

#[test]
fn wait_for_compute_on_finished_job_or_early_return_does_not_leak_stale_entry() {
    let _limited = Limited::instant(5_300_000);
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let meta = ComputeSpirvMeta {
        mutating_unknown_root: true,
        ..ComputeSpirvMeta::default()
    };
    let held_with_meta = |marker: u32| {
        let rs = empty_root_signature(&host);
        let template = Arc::new(ComputePipelineTemplate::new_with_meta(
            rs,
            Arc::new(vec![0x0723_0203, marker]),
            meta,
        ));
        let pso = new_compute_pipeline_with_shared_template(
            Arc::clone(&host),
            Arc::clone(&template),
            Vec::new(),
            meta,
        );
        let (job_tmpl, job_host) = (Arc::clone(&template), Arc::clone(&host));
        let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
        let release = hold((template.id(), None), move || {
            job_tmpl
                .get_or_create_owned(&job_host, &reaper)
                .map(drop)
                .expect("compiles");
        });
        (pso, template, release)
    };

    // Case A: compile finishes `Ok(())` (so `Job::finish` already ran `stale::compiled`) before
    // `wait_for_compute` runs. Calling `wait_for_compute` without dispatching must never insert a
    // leaked `compiled: false` stale entry.
    let (pso1, tmpl1, rel1) = held_with_meta(182);
    let list1 = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: live command list and pipeline.
    unsafe { cmd_set_pipeline_state(list1.as_void_ptr(), pso1.as_void_ptr()) };
    let job1 = Arc::clone(
        &list1
            .state
            .recording
            .lock()
            .unwrap()
            .skips
            .pending_compute
            .as_ref()
            .expect("pending compute")
            .job,
    );
    rel1.send(()).unwrap();
    until(|| job1.result().is_some());
    assert!(!pipeline_wait::anything_stale());
    assert!(!super::recording::wait_for_compute(
        list1.as_void_ptr(),
        &list1
    ));
    assert!(
        !pipeline_wait::anything_stale(),
        "already-finished job must not leave a stale entry"
    );
    // SAFETY: live command list.
    unsafe {
        cmd_clear_state(list1.as_void_ptr(), std::ptr::null_mut());
        assert_eq!(cmd_close(list1.as_void_ptr()), S_OK);
    }
    assert!(tmpl1.is_materialized());

    // Case B: `wait_for_compute` starts while compiling (`Phase::Waiting`), `ClearState` runs
    // concurrently so `same_pending` is false when the compile finishes `Ok(())`; `WaitGuard`
    // must remove the `Waiting` entry on exit.
    let (pso2, tmpl2, rel2) = held_with_meta(183);
    let list2 = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: live command list and pipeline.
    unsafe { cmd_set_pipeline_state(list2.as_void_ptr(), pso2.as_void_ptr()) };
    assert!(!pipeline_wait::anything_stale());
    let list2_addr = list2.as_void_ptr() as usize;
    let waiter_result = std::thread::scope(|scope| {
        let waiter = scope.spawn(move || {
            struct ResetThreadLocal;
            impl Drop for ResetThreadLocal {
                fn drop(&mut self) {
                    TEST_PRESENTED.set(None);
                    TEST_INTERVAL.set(None);
                }
            }
            let _reset = ResetThreadLocal;
            TEST_INTERVAL.set(Some(Interval {
                limit: Duration::ZERO,
                ceiling: Duration::from_secs(20),
                heavy_bytes: 0,
                presents: 5_300_000,
                since_present: Duration::ZERO,
            }));
            TEST_PRESENTED.set(Some(Instant::now()));
            let ptr = list2_addr as *mut c_void;
            // SAFETY: `list2` stays alive for the full duration of this scope.
            let obj = unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }.expect("live list");
            super::recording::wait_for_compute(ptr, obj)
        });
        until(pipeline_wait::anything_stale);
        // SAFETY: live command list.
        unsafe { cmd_clear_state(list2.as_void_ptr(), std::ptr::null_mut()) };
        rel2.send(()).unwrap();
        waiter.join().unwrap()
    });
    assert!(!waiter_result);
    assert!(
        !pipeline_wait::anything_stale(),
        "WaitGuard must clear Waiting entry when wait ends without leaving out work"
    );
    until(|| tmpl2.is_materialized());
    // SAFETY: live command list.
    unsafe { assert_eq!(cmd_close(list2.as_void_ptr()), S_OK) };
}

#[test]
fn topology_override_draw_past_limit_skips_in_ledger_and_opens_no_empty_pass() {
    let _limited = Limited::instant(5_400_000);
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let device = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let (upload_args, _) =
        make_buffer_res(&host, 64, MemoryClass::Upload, true, 0x6A00_0000, &tracker);
    let draw_sig = make_cmdsig(
        &device,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );
    let rs = empty_root_signature(&host);
    let pso = deferred_graphics_pso(&host, rs, 185);
    let PipelineKind::Graphics(gfx_template) = &pso.state.kind else {
        panic!("graphics");
    };
    let gfx_template = Arc::clone(gfx_template);
    let cs_pso = deferred_compute_pso(&host, rs, 186);
    let PipelineKind::Compute(cs_template) = &cs_pso.state.kind else {
        panic!("compute");
    };
    let cs_template = Arc::clone(cs_template);

    // Pre-compile base `TriangleList` and the compute pipeline so only the `TriangleStrip`
    // topology-override variant is compiling.
    let precompile_reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    gfx_template
        .get_or_create_owned(&host, &precompile_reaper, PrimitiveTopology::TriangleList)
        .expect("base graphics variant");
    cs_template
        .get_or_create_owned(&host, &precompile_reaper)
        .expect("compute pipeline");

    let (job_tmpl, job_host) = (Arc::clone(&gfx_template), Arc::clone(&host));
    let job_reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold(
        (gfx_template.id(), Some(PrimitiveTopology::TriangleStrip)),
        move || {
            job_tmpl
                .get_or_create_owned(&job_host, &job_reaper, PrimitiveTopology::TriangleStrip)
                .map(drop)
                .expect("override variant compiles");
        },
    );

    let vp = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 64.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let setup_list = || {
        let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
        let cp = list.as_void_ptr();
        // SAFETY: live command list, viewport, and pipeline.
        unsafe {
            cmd_rs_set_viewports(cp, 1, &vp);
            cmd_set_pipeline_state(cp, pso.as_void_ptr());
            cmd_ia_set_primitive_topology(cp, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        }
        list
    };
    let assert_skipped = |list: &ComPtr<ID3D12GraphicsCommandList>, label: &str| {
        {
            let rec = list.state.recording.lock().unwrap();
            assert!(!rec.in_pass, "{label}: must not leave a render pass open");
            assert!(
                !rec.replay_log
                    .iter()
                    .any(|op| matches!(op, ReplayOpRef::BeginRenderPass { .. })),
                "{label}: must not open an empty render pass"
            );
            assert_eq!(
                rec.unavailable_graphics_pso.map(|i| i.reason),
                Some("compiling"),
                "{label}: unavailable compiling reason"
            );
            assert!(rec.skips.gap, "{label}: gap flag");
            assert_eq!(
                rec.skips.pending.iter().map(|&(_, c, _)| c).sum::<u64>(),
                1,
                "{label}: skip_ledger must record the skipped draw"
            );
            assert!(rec.last_error.is_none(), "{label}: no Close error");
        }
        // SAFETY: live command list.
        assert_eq!(unsafe { cmd_close(list.as_void_ptr()) }, S_OK, "{label}");
    };

    // 1. Open Graphics segment: DrawInstanced.
    let list_draw = setup_list();
    // SAFETY: live command list.
    unsafe { super::draws::cmd_draw_instanced(list_draw.as_void_ptr(), 3, 1, 0, 0) };
    assert_skipped(&list_draw, "open_seg_draw");

    // 2. Open Graphics segment: DrawIndexedInstanced.
    let list_indexed = setup_list();
    // SAFETY: live command list.
    unsafe { cmd_draw_indexed_instanced(list_indexed.as_void_ptr(), 3, 1, 0, 0, 0) };
    assert_skipped(&list_indexed, "open_seg_draw_indexed");

    // 3. Open Graphics segment: single-arg ExecuteIndirect(Draw).
    let list_indirect = setup_list();
    // SAFETY: live command list, signature, and buffer.
    unsafe {
        ((*list_indirect.vtbl).execute_indirect)(
            list_indirect.as_void_ptr(),
            draw_sig,
            1,
            upload_args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_skipped(&list_indirect, "open_seg_indirect_draw");

    // 4. Fresh Graphics segment after a Compute dispatch: ensure_segment_kind fails variant
    // materialization and must not fall through to begin_render_pass with no pipeline bound.
    let list_after_compute = setup_list();
    let cp = list_after_compute.as_void_ptr();
    // SAFETY: live command list and pipelines.
    unsafe {
        cmd_set_pipeline_state(cp, cs_pso.as_void_ptr());
        super::draws::cmd_dispatch(cp, 1, 1, 1);
        super::draws::cmd_draw_instanced(cp, 3, 1, 0, 0);
    }
    assert_skipped(&list_after_compute, "fresh_seg_after_compute_draw");

    assert!(
        !host_impl.calls.lock().unwrap().iter().any(|c| matches!(
            c,
            RecordedIndirectCall::Draw(..)
                | RecordedIndirectCall::DrawIndexed(..)
                | RecordedIndirectCall::DrawIndirect(..)
        )),
        "no host draw should have been emitted"
    );

    release.send(()).unwrap();
    until(|| gfx_template.is_settled(PrimitiveTopology::TriangleStrip));
}

#[test]
fn rebinding_compiled_compute_pso_without_dispatching_keeps_stale_until_dispatch() {
    let _limited = Limited::instant(5_500_000);
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let device = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let (gpu_args, gpu_args_buf) =
        make_buffer_res(&host, 256, MemoryClass::Device, true, 0x6B00_0000, &tracker);
    let (cpu_args, _) =
        make_buffer_res(&host, 64, MemoryClass::Upload, true, 0x6C00_0000, &tracker);
    let sig = make_cmdsig(
        &device,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );

    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }]))
        .expect("uav rs");
    let params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let rs = new_root_signature(Arc::clone(&host), rs_id, params.clone(), Vec::new());
    // Writes through its root UAV and nowhere else.
    let meta = ComputeSpirvMeta {
        mutating_root_param_mask: 1,
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };
    let writer_template = Arc::new(ComputePipelineTemplate::new_with_meta(
        rs_id,
        Arc::new(vec![0x0723_0203, 187]),
        meta,
    ));
    let writer = new_compute_pipeline_with_shared_template(
        Arc::clone(&host),
        Arc::clone(&writer_template),
        params,
        meta,
    );
    let (job_tmpl, job_host) = (Arc::clone(&writer_template), Arc::clone(&host));
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let release = hold((writer_template.id(), None), move || {
        job_tmpl
            .get_or_create_owned(&job_host, &reaper)
            .map(drop)
            .expect("compiles");
    });

    let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    list.state
        .buffer_addrs
        .insert(0x6B00_0000, 256, gpu_args_buf);
    let cp = list.as_void_ptr();
    let indirect_dispatches = || {
        host_impl
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| {
                matches!(
                    c,
                    RecordedIndirectCall::DispatchIndirect(..)
                        | RecordedIndirectCall::DispatchIndirectEx(..)
                )
            })
            .count()
    };
    let left_out = || pipeline_wait::pipeline_wait_snapshot().indirect_left_out;
    let indirect = |args: &ComPtr<ID3D12Resource>| {
        // SAFETY: live command list, signature, and buffer.
        unsafe {
            ((*list.vtbl).execute_indirect)(
                cp,
                sig,
                1,
                args.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
    };

    // Left-out dispatch marks the known UAV range stale.
    // SAFETY: live command list, root signature, and pipeline.
    unsafe {
        cmd_set_compute_root_signature(cp, rs.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(cp, 0, 0x6B00_0000);
        cmd_set_pipeline_state(cp, writer.as_void_ptr());
        super::draws::cmd_dispatch(cp, 1, 1, 1);
    }
    assert_eq!(compute_reason(&list), Some("compiling"));
    assert!(pipeline_wait::reads_stale(0x6B00_0000, 12));

    let job = Arc::clone(
        &list
            .state
            .recording
            .lock()
            .unwrap()
            .skips
            .pending_compute
            .as_ref()
            .expect("pending compute")
            .job,
    );
    release.send(()).unwrap();
    until(|| writer_template.is_materialized() && job.result().is_some());

    // Rebinding the compiled PSO WITHOUT dispatching must NOT clear its stale outputs.
    // SAFETY: live command list and pipeline.
    unsafe { cmd_set_pipeline_state(cp, writer.as_void_ptr()) };
    assert!(pipeline_wait::anything_stale());
    assert!(pipeline_wait::reads_stale(0x6B00_0000, 12));
    let (before_calls, before_left) = (indirect_dispatches(), left_out());
    indirect(&gpu_args);
    assert_eq!(indirect_dispatches(), before_calls);
    assert_eq!(left_out(), before_left + 1);

    // Recording an actual Dispatch clears stale outputs and unblocks ExecuteIndirect.
    // SAFETY: live command list.
    unsafe { super::draws::cmd_dispatch(cp, 1, 1, 1) };
    assert!(!pipeline_wait::anything_stale());
    indirect(&gpu_args);
    assert_eq!(indirect_dispatches(), before_calls + 1);
    assert_eq!(left_out(), before_left + 1);

    // Recording a single-arg ExecuteIndirect dispatch also clears stale outputs.
    pipeline_wait::mark_stale(
        writer_template.id(),
        list.state.deferred_host_handle_reaper.id(),
        &Writes {
            ranges: vec![(0x6B00_0000, 256)],
            unknown: false,
        },
    );
    assert!(pipeline_wait::anything_stale());
    indirect(&cpu_args);
    assert_eq!(indirect_dispatches(), before_calls + 2);
    assert!(!pipeline_wait::anything_stale());
    // SAFETY: live command list.
    assert_eq!(unsafe { cmd_close(cp) }, S_OK);
}

#[test]
fn root_changing_indirect_dispatch_marks_writes_unknown_while_dispatch_only_stays_exact() {
    let _limited = Limited::instant(5_600_000);
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let device = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();

    let (buf_a, buf_a_id) =
        make_buffer_res(&host, 256, MemoryClass::Device, true, 0x6D00_0000, &tracker);
    let (buf_b, buf_b_id) =
        make_buffer_res(&host, 256, MemoryClass::Device, true, 0x6E00_0000, &tracker);
    let (upload_args, _) =
        make_buffer_res(&host, 128, MemoryClass::Upload, true, 0x6F00_0000, &tracker);
    let _keep = (&buf_a, &buf_b);

    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
        ]))
        .expect("rs");
    let params = vec![
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
    ];
    let rs = new_root_signature(Arc::clone(&host), rs_id, params.clone(), Vec::new());

    // Writes only through root UAV param 0 so pre-call root state is exact when the signature
    // does not modify root bindings.
    let meta = ComputeSpirvMeta {
        mutating_root_param_mask: 1,
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };

    let make_held_writer = |marker: u32| {
        let template = Arc::new(ComputePipelineTemplate::new_with_meta(
            rs_id,
            Arc::new(vec![0x0723_0203, marker]),
            meta,
        ));
        let pso = new_compute_pipeline_with_shared_template(
            Arc::clone(&host),
            Arc::clone(&template),
            params.clone(),
            meta,
        );
        let (job_tmpl, job_host) = (Arc::clone(&template), Arc::clone(&host));
        let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
        let release = hold((template.id(), None), move || {
            job_tmpl
                .get_or_create_owned(&job_host, &reaper)
                .map(drop)
                .expect("compiles");
        });
        (pso, template, release)
    };

    let make_list = || {
        let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
        list.state.buffer_addrs.insert(0x6D00_0000, 256, buf_a_id);
        list.state.buffer_addrs.insert(0x6E00_0000, 256, buf_b_id);
        list
    };

    // 1. Dispatch-only command signature keeps exact writes (only pre-bound UAV `0x6D00_0000`).
    let sig_dispatch_only = make_cmdsig(
        &device,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );
    let (pso_exact, tmpl_exact, rel_exact) = make_held_writer(290);
    let list_exact = make_list();
    let cp_exact = list_exact.as_void_ptr();
    // SAFETY: live command list, root signature, pipeline, command signature, and buffer.
    unsafe {
        cmd_set_compute_root_signature(cp_exact, rs.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(cp_exact, 0, 0x6D00_0000);
        cmd_set_pipeline_state(cp_exact, pso_exact.as_void_ptr());
        ((*list_exact.vtbl).execute_indirect)(
            cp_exact,
            sig_dispatch_only,
            1,
            upload_args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(cmd_close(cp_exact), S_OK);
    }
    assert_eq!(compute_reason(&list_exact), Some("compiling"));
    assert!(pipeline_wait::reads_stale(0x6D00_0000, 12));
    assert!(
        !pipeline_wait::reads_stale(0x6E00_0000, 12),
        "dispatch-only indirect signature must keep exact writes"
    );
    rel_exact.send(()).unwrap();
    until(|| tmpl_exact.is_materialized());
    pipeline_wait::clear_stale_for_test();

    // 2. Signature modifying a root UAV before Dispatch must mark writes unknown when the wait
    // ends without a pipeline.
    let sig_uav_dispatch = make_cmdsig(
        &device,
        20,
        &[
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
                data: D3D12_INDIRECT_ARGUMENT_UNION {
                    unordered_access_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
                        root_parameter_index: 0,
                    },
                },
            },
            arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
        ],
        rs.as_void_ptr(),
    );
    let (pso_uav, tmpl_uav, rel_uav) = make_held_writer(291);
    let list_uav = make_list();
    let cp_uav = list_uav.as_void_ptr();
    // SAFETY: live command list, root signature, pipeline, command signature, and buffer.
    unsafe {
        cmd_set_compute_root_signature(cp_uav, rs.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(cp_uav, 0, 0x6D00_0000);
        cmd_set_pipeline_state(cp_uav, pso_uav.as_void_ptr());
        ((*list_uav.vtbl).execute_indirect)(
            cp_uav,
            sig_uav_dispatch,
            1,
            upload_args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(cmd_close(cp_uav), S_OK);
    }
    assert_eq!(compute_reason(&list_uav), Some(WRITES_UNKNOWN));
    assert!(
        pipeline_wait::reads_stale(0x6E00_0000, 12),
        "root-view-modifying indirect dispatch must mark writes unknown"
    );
    rel_uav.send(()).unwrap();
    until(|| tmpl_uav.is_materialized());
    pipeline_wait::clear_stale_for_test();

    // 3. Signature modifying root constants before Dispatch must also mark writes unknown.
    let sig_const_dispatch = make_cmdsig(
        &device,
        20,
        &[
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                data: D3D12_INDIRECT_ARGUMENT_UNION {
                    constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                        root_parameter_index: 1,
                        dest_offset_in_32bit_values: 0,
                        num_32bit_values_to_set: 2,
                    },
                },
            },
            arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
        ],
        rs.as_void_ptr(),
    );
    let (pso_const, tmpl_const, rel_const) = make_held_writer(292);
    let list_const = make_list();
    let cp_const = list_const.as_void_ptr();
    // SAFETY: live command list, root signature, pipeline, command signature, and buffer.
    unsafe {
        cmd_set_compute_root_signature(cp_const, rs.as_void_ptr());
        cmd_set_compute_root_unordered_access_view(cp_const, 0, 0x6D00_0000);
        cmd_set_pipeline_state(cp_const, pso_const.as_void_ptr());
        ((*list_const.vtbl).execute_indirect)(
            cp_const,
            sig_const_dispatch,
            1,
            upload_args.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!(cmd_close(cp_const), S_OK);
    }
    assert_eq!(compute_reason(&list_const), Some(WRITES_UNKNOWN));
    assert!(
        pipeline_wait::reads_stale(0x6E00_0000, 12),
        "root-constant-modifying indirect dispatch must mark writes unknown"
    );
    rel_const.send(()).unwrap();
    until(|| tmpl_const.is_materialized());
}

#[test]
fn revoking_session_host_cancels_queued_compile_and_clears_stale_without_waiting_for_running() {
    const SOON: Duration = Duration::from_secs(20);
    let _limited = Limited::instant(5_700_000);

    let inner = Arc::new(ReplayTestHost::new());
    let session = Arc::new(crate::SessionHostGpu::new(
        Arc::clone(&inner) as Arc<dyn HostGpu>
    ));
    let host: Arc<dyn HostGpu> = Arc::clone(&session) as Arc<dyn HostGpu>;
    // Keep the device alive across session revocation so `DeviceState::drop` does not run.
    let _leaked_device = create_device(Arc::clone(&host));

    let other_inner = Arc::new(ReplayTestHost::new());
    let other_session = Arc::new(crate::SessionHostGpu::new(
        Arc::clone(&other_inner) as Arc<dyn HostGpu>
    ));
    let other_host: Arc<dyn HostGpu> = Arc::clone(&other_session) as Arc<dyn HostGpu>;

    let meta = ComputeSpirvMeta {
        mutating_root_param_mask: 1,
        mutating_unknown_root: false,
        ..ComputeSpirvMeta::default()
    };
    let uav_params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let tracker = UploadTracker::default();
    let setup_compiled_stale = |session_host: &Arc<dyn HostGpu>, guest_va: u64, marker: u32| {
        let (uav_res, uav_buf) = make_buffer_res(
            session_host,
            256,
            MemoryClass::Device,
            true,
            guest_va,
            &tracker,
        );
        let rs_id = session_host
            .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            }]))
            .expect("uav rs");
        let rs = new_root_signature(
            Arc::clone(session_host),
            rs_id,
            uav_params.clone(),
            Vec::new(),
        );
        let template = Arc::new(ComputePipelineTemplate::new_with_meta(
            rs_id,
            Arc::new(vec![0x0723_0203, marker]),
            meta,
        ));
        let pso = new_compute_pipeline_with_shared_template(
            Arc::clone(session_host),
            Arc::clone(&template),
            uav_params.clone(),
            meta,
        );
        let (job_tmpl, job_host) = (Arc::clone(&template), Arc::clone(session_host));
        let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
        let release = hold((template.id(), None), move || {
            job_tmpl
                .get_or_create_owned(&job_host, &reaper)
                .map(drop)
                .expect("compiles");
        });
        let list = new_origin_test_list(session_host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
        list.state.buffer_addrs.insert(guest_va, 256, uav_buf);
        let cp = list.as_void_ptr();
        // SAFETY: live command list, root signature, and pipeline.
        unsafe {
            cmd_set_compute_root_signature(cp, rs.as_void_ptr());
            cmd_set_compute_root_unordered_access_view(cp, 0, guest_va);
            cmd_set_pipeline_state(cp, pso.as_void_ptr());
            super::draws::cmd_dispatch(cp, 1, 1, 1);
        }
        let job = Arc::clone(
            &list
                .state
                .recording
                .lock()
                .unwrap()
                .skips
                .pending_compute
                .as_ref()
                .expect("pending compute")
                .job,
        );
        release.send(()).unwrap();
        until(|| template.is_materialized() && job.result().is_some());
        (list, rs, rs_id, pso, uav_res)
    };

    // 1. Leave an already-compiled (`Phase::Compiled`) stale entry on `session` (so its compile
    // job has already ended and only session revocation can remove it while `_leaked_device`
    // stays alive) and another on `other_session`.
    let (list, _rs, rs_id, _pso_compiled, _uav_res) = setup_compiled_stale(&host, 0x7100_0000, 301);
    let (_other_list, _other_rs, _other_rs_id, _other_pso, _other_uav_res) =
        setup_compiled_stale(&other_host, 0x7200_0000, 302);
    assert!(pipeline_wait::reads_stale(0x7100_0000, 12));
    assert!(pipeline_wait::reads_stale(0x7200_0000, 12));
    assert_eq!(inner.compute_create_calls.load(Ordering::Acquire), 1);

    // 2. Fill all 4 test-cap heavy admission slots: 3 external blockers plus 1 already-running
    // heavy compile on `session`'s device, so the next heavy compile on `session` queues.
    let spawn_heavy_blocker = |key: u64, device_id: u64| {
        let (enter_tx, enter_rx) = channel();
        let (release_tx, release_rx) = channel::<()>();
        let release_rx = Mutex::new(release_rx);
        let job = pipeline_wait::start(
            Request {
                key: (key, None),
                device: device_id,
                stage: "compute",
                digest: [9; 32],
                heavy: true,
            },
            move || {
                enter_tx.send(()).ok();
                release_rx.lock().unwrap().recv().ok();
                Ok(())
            },
        )
        .expect("heavy blocker thread");
        enter_rx.recv_timeout(SOON).expect("blocker entered");
        (job, release_tx)
    };
    let mut blockers = Vec::new();
    for i in 0..3u64 {
        blockers.push(spawn_heavy_blocker(0x5700 + i, 9_001));
    }
    let (running_job, running_release) =
        spawn_heavy_blocker(0x5710, list.state.deferred_host_handle_reaper.id());

    // 3. Bind a new deferred compute PSO on `list`: `heavy_bytes == 0` makes it heavy, so its
    // compile queues in admission with the real `SessionHostGpu` revoke check.
    let pso_queued = new_compute_pipeline_with_shared_template(
        Arc::clone(&host),
        Arc::new(ComputePipelineTemplate::new_with_meta(
            rs_id,
            Arc::new(vec![0x0723_0203, 303]),
            meta,
        )),
        uav_params,
        meta,
    );
    // SAFETY: live command list and pipeline.
    unsafe { cmd_set_pipeline_state(list.as_void_ptr(), pso_queued.as_void_ptr()) };
    let queued_job = Arc::clone(
        &list
            .state
            .recording
            .lock()
            .unwrap()
            .skips
            .pending_compute
            .as_ref()
            .expect("queued pending compute")
            .job,
    );
    assert!(queued_job.result().is_none());

    // 4. Revoke `session` while `_leaked_device` stays alive and `running_job` stays blocked:
    // shutdown must return without waiting for `running_job`, remove `session`'s stale entry
    // immediately (leaving `other_session`'s intact), and cancel `queued_job` without compiling.
    assert!(session.shutdown_quiesce(false));
    assert!(
        !pipeline_wait::reads_stale(0x7100_0000, 12),
        "revoking SessionHostGpu must remove its stale entries without waiting for device drop"
    );
    assert!(
        pipeline_wait::reads_stale(0x7200_0000, 12),
        "revoking one SessionHostGpu must not remove another live session's stale entries"
    );
    assert_eq!(
        queued_job
            .wait_done_timeout(SOON)
            .expect("queued compile did not cancel on SessionHostGpu revoke"),
        Err(GpuError::DeviceLost)
    );
    assert_eq!(
        inner.compute_create_calls.load(Ordering::Acquire),
        1,
        "cancelled queued compile must never reach the inner host"
    );
    assert!(
        running_job.result().is_none(),
        "session revoke must not wait for already-running compiles"
    );

    // 5. Release the running compile and blockers, then verify revoking `other_session` clears
    // its stale entry too.
    running_release.send(()).unwrap();
    for (_, release) in &blockers {
        release.send(()).unwrap();
    }
    assert_eq!(running_job.wait_done_timeout(SOON), Some(Ok(())));
    pipeline_wait::drain(9_001);
    pipeline_wait::drain(list.state.deferred_host_handle_reaper.id());
    assert!(other_session.shutdown_quiesce(false));
    assert!(!pipeline_wait::anything_stale());
}

#[test]
fn a_bind_waits_for_nothing_of_the_pipeline_it_replaces() {
    let _limited = Limited::instant(5_800_000);
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let rs = empty_root_signature(&host);
    let outgoing = deferred_graphics_pso(&host, rs, 187);
    let incoming = deferred_graphics_pso(&host, rs, 188);
    let compute = deferred_compute_pso(&host, rs, 189);
    let (
        PipelineKind::Graphics(outgoing_template),
        PipelineKind::Graphics(incoming_template),
        PipelineKind::Compute(compute_template),
    ) = (
        &outgoing.state.kind,
        &incoming.state.kind,
        &compute.state.kind,
    )
    else {
        panic!("two graphics pipelines and a compute one");
    };
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let ready = |template: &Arc<crate::pipeline::GraphicsPipelineTemplate>, topology| {
        template
            .get_or_create_owned(&host, &reaper, topology)
            .expect("compiles");
    };
    ready(outgoing_template, PrimitiveTopology::TriangleList);
    ready(incoming_template, PrimitiveTopology::TriangleList);
    ready(incoming_template, PrimitiveTopology::TriangleStrip);
    compute_template
        .get_or_create_owned(&host, &reaper)
        .expect("compiles");
    // Only the outgoing pipeline's strip variant is still compiling.
    let release = hold(
        (
            outgoing_template.id(),
            Some(PrimitiveTopology::TriangleStrip),
        ),
        || {},
    );

    let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
    let cp = list.as_void_ptr();
    // SAFETY: a live list and pipelines.
    unsafe {
        cmd_set_pipeline_state(cp, outgoing.as_void_ptr());
        // The dispatch ends the graphics segment; the bind below starts the next one.
        cmd_set_pipeline_state(cp, compute.as_void_ptr());
        super::draws::cmd_dispatch(cp, 1, 1, 1);
        cmd_ia_set_primitive_topology(cp, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    }
    // The held job is counted by the stage it was started with, so both counts.
    let left_out = || {
        let snapshot = pipeline_wait::pipeline_wait_snapshot();
        snapshot.left_out_graphics + snapshot.left_out_compute
    };
    let before = left_out();
    // SAFETY: as above.
    unsafe { cmd_set_pipeline_state(cp, incoming.as_void_ptr()) };
    assert_eq!(
        left_out(),
        before,
        "the replaced pipeline was not waited for"
    );
    {
        let rec = list.state.recording.lock().unwrap();
        assert!(rec.unavailable_graphics_pso.is_none());
        assert!(rec.last_error.is_none());
    }
    // SAFETY: as above.
    assert_eq!(unsafe { cmd_close(cp) }, S_OK);
    release.send(()).unwrap();
}

#[test]
fn an_indirect_call_that_is_refused_anyway_waits_for_no_pipeline() {
    let _limited = Limited::instant(5_900_000);
    let host: Arc<dyn HostGpu> = Arc::new(IndirectRecordingHost::new());
    let device = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let (args, _) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0x7300_0000, &tracker);
    let single = make_cmdsig(
        &device,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );
    let params = vec![RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }]))
        .expect("uav rs");
    let rs = new_root_signature(Arc::clone(&host), rs_id, params, Vec::new());
    // Expanded on the CPU, which cannot read this buffer.
    let multi = make_cmdsig(
        &device,
        20,
        &[
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
                data: D3D12_INDIRECT_ARGUMENT_UNION {
                    unordered_access_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
                        root_parameter_index: 0,
                    },
                },
            },
            arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
        ],
        rs.as_void_ptr(),
    );

    for (marker, signature, offset) in [(190, single, 2), (191, multi, 0)] {
        let (pso, _template, release) = held_compute(&host, marker);
        let list = new_origin_test_list(&host, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
        let cp = list.as_void_ptr();
        // SAFETY: a live list, pipeline, signature and buffer.
        unsafe {
            cmd_set_pipeline_state(cp, pso.as_void_ptr());
            ((*list.vtbl).execute_indirect)(
                cp,
                signature,
                1,
                args.as_void_ptr(),
                offset,
                std::ptr::null_mut(),
                0,
            );
        }
        assert_eq!(compute_reason(&list), Some("compiling"), "not waited for");
        assert!(
            !pipeline_wait::anything_stale(),
            "nothing it would have written is noted"
        );
        release.send(()).unwrap();
    }
}
