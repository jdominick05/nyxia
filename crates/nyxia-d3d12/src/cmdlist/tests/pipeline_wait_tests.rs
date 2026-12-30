//! Draws and dispatches whose pipeline is still compiling.

use super::*;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc};
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc, TableRange};

use super::indirect_tests::{IndirectRecordingHost, arg_simple, make_buffer_res, make_cmdsig};
use crate::cmdlist::roots::{
    cmd_set_compute_root_32bit_constants, cmd_set_compute_root_constant_buffer_view,
    cmd_set_descriptor_heaps,
};
use crate::device::{DeviceOrigin, create_device, create_device_with_callbacks_and_origin};
use crate::heap::{
    DESCRIPTOR_HANDLE_INCREMENT, HeapCpuBacking, OwnedHeapBacking, encode_gpu_handle,
    new_descriptor_heap, try_alloc_descriptor_heap_storage,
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
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
};

const CEILING: Duration = Duration::from_secs(2);
const LIMIT: Duration = Duration::from_millis(50);

/// The limit switched on for this thread, until the guard drops.
struct Limited(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Limited {
    fn new(presents: u64) -> Self {
        let guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        pipeline_wait::clear_stale_for_test();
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
}

impl Drop for Limited {
    fn drop(&mut self) {
        TEST_PRESENTED.set(None);
        TEST_INTERVAL.set(None);
        pipeline_wait::clear_stale_for_test();
    }
}

/// Start the compile the template's bind will find, held until the sender is used.
fn hold(
    key: (usize, Option<PrimitiveTopology>),
    compile: impl FnOnce() + Send + 'static,
) -> Sender<()> {
    hold_result(key, move || {
        compile();
        Ok(())
    })
}

fn hold_result(
    key: (usize, Option<PrimitiveTopology>),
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
fn held_compute(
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
    let release = hold((Arc::as_ptr(&template) as usize, None), move || {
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

    release.send(()).unwrap();
    until(|| template.is_materialized());
    // SAFETY: as above.
    unsafe {
        cmd_set_pipeline_state(list.as_void_ptr(), pso.as_void_ptr());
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
        (
            Arc::as_ptr(&template) as usize,
            Some(PrimitiveTopology::TriangleList),
        ),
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
    let release = hold((Arc::as_ptr(&template) as usize, None), move || {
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
        None,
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
    let release = hold((Arc::as_ptr(&pending_template) as usize, None), move || {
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
        let release = hold_result((Arc::as_ptr(template) as usize, None), move || {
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
    assert_eq!(
        pipeline_wait::pipeline_wait_snapshot().background_compiles,
        bg_before + 1,
        "both lists must coalesce onto the single compile job"
    );
    release.send(()).unwrap();
    until(|| template.is_materialized());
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
        (
            Arc::as_ptr(&template) as usize,
            Some(PrimitiveTopology::TriangleList),
        ),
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
