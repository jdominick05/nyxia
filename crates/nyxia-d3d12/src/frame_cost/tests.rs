use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::sleep;
use std::time::Duration;

use gantry_host_api::command::{Barrier, BufferFill, CommandListKind, DispatchArgs, SubmitDesc};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::ResourceState;
use gantry_host_api::{BufferId, CommandListId, ComputePipelineId, GpuError, HostGpu};

use super::gpu::{GpuTimer, SpanKind};
use super::*;
use crate::rt_control::tests::TimestampTestHost;

/// Accounting is process-wide, so tests that turn it on take turns.
fn enabled_session(gpu: bool) -> (Disable, MutexGuard<'static, ()>) {
    static TURN: Mutex<()> = Mutex::new(());
    let guard = TURN.lock().unwrap_or_else(|p| p.into_inner());
    IN_TEST_SESSION.set(true);
    configure(1, gpu);
    // `Disable` drops first, while the turn is still held.
    (Disable, guard)
}

struct Disable;

impl Drop for Disable {
    fn drop(&mut self) {
        configure(0, false);
        IN_TEST_SESSION.set(false);
    }
}

fn pause() {
    sleep(Duration::from_millis(5));
}

fn close(session: &mut Session) -> Option<SlowFrame> {
    let now = Instant::now();
    let cycles = cpu_clock::thread_cycles();
    with_thread(|state| session.close(state, now, cycles)).flatten()
}

fn ms(frame: &SlowFrame, category: Category) -> f64 {
    frame.thread[category as usize]
}

fn assert_adds_up(frame: &SlowFrame) {
    let sum = frame.thread.iter().sum::<f64>() + frame.guest_cpu_ms + frame.unexplained_ms;
    assert!(
        (sum - frame.ms).abs() < 0.5,
        "parts {sum} of frame {} ms",
        frame.ms
    );
}

#[test]
fn a_present_outside_the_test_session_does_not_move_its_frame() {
    let _on = enabled_session(false);
    let frame = current_frame();
    // What a test of the queue or the swap chain does while this one runs.
    std::thread::spawn(on_present).join().expect("present");
    assert_eq!(current_frame(), frame);
}

#[test]
fn environment_values_select_the_limit_and_gpu_timing() {
    assert_eq!(parse_config(None, None), (DEFAULT_SLOW_FRAME_MS, false));
    assert_eq!(parse_config(Some("40"), Some("1")), (40, true));
    assert_eq!(parse_config(Some("0"), Some("0")), (0, false));
    assert_eq!(
        parse_config(Some("soon"), Some("")),
        (DEFAULT_SLOW_FRAME_MS, false)
    );
}

#[test]
fn nested_scopes_are_exclusive_and_the_parts_add_up_to_the_frame() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    assert!(close(&mut session).is_none(), "nothing to measure from yet");
    {
        let _record = scope(Category::Record);
        pause();
        let _upload = scope(Category::Upload);
        pause();
    }
    // Off the CPU outside every scope.
    pause();
    let frame = close(&mut session).expect("over the 1 ms limit");
    assert_adds_up(&frame);
    assert!(ms(&frame, Category::Record) >= 4.0);
    assert!(ms(&frame, Category::Upload) >= 4.0);
    assert!(
        ms(&frame, Category::Record) < frame.ms - 8.0,
        "the nested scope is not counted twice"
    );
    assert!(frame.unexplained_ms >= 3.0, "{}", frame.unexplained_ms);
}

#[test]
fn readback_is_counted_per_frame_with_its_reason() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    lock(readback_reason()).take();
    assert!(close(&mut session).is_none());
    {
        let _present = scope(Category::Present);
        let _readback = readback("screenshot_f12");
        pause();
    }
    let frame = close(&mut session).expect("over the 1 ms limit");
    assert_eq!(frame.readback, Some("screenshot_f12"));
    assert!(ms(&frame, Category::Readback) >= 4.0);
    assert!(format_slow_frame(&frame).contains("readback_reason=screenshot_f12"));
    pause();
    let next = close(&mut session).expect("over the 1 ms limit");
    assert_eq!(next.readback, None, "the reason does not carry over");
    let total = session.readback["screenshot_f12"];
    assert_eq!(total.frames, 1);
    assert!(total.ms >= 4.0);
}

#[test]
fn a_scope_open_across_a_present_is_split_between_the_frames() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    let outer = scope(Category::Present);
    let inner = scope(Category::Pacing);
    pause();
    let first = close(&mut session).expect("slow");
    pause();
    drop(inner);
    pause();
    drop(outer);
    let second = close(&mut session).expect("slow");
    for frame in [&first, &second] {
        assert_adds_up(frame);
        assert!(ms(frame, Category::Pacing) >= 4.0);
    }
    assert!(ms(&second, Category::Present) >= 4.0);
    // The time after the inner scope closed is not its own. Sleeps can take any time longer.
    assert!(ms(&second, Category::Pacing) <= second.ms - 4.0);
}

#[test]
fn a_wait_inside_a_diagnostic_is_the_diagnostics_cost() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    let started = Instant::now();
    {
        let _validate = scope(Category::DiagValidate);
        let _wait = gpu_wait(7);
        pause();
    }
    let first = started.elapsed();
    {
        let _reset = scope(Category::Reset);
        let _wait = gpu_wait(8);
        // Longer than the first wait, however long that sleep really took.
        let started = Instant::now();
        while started.elapsed() <= first + Duration::from_millis(5) {
            pause();
        }
    }
    let frame = close(&mut session).expect("slow");
    assert_adds_up(&frame);
    assert!(ms(&frame, Category::DiagValidate) >= 4.0);
    assert!(ms(&frame, Category::GpuWait) >= 8.0);
    assert!(ms(&frame, Category::GpuWait) <= frame.ms - ms(&frame, Category::DiagValidate));
    assert_eq!(frame.waits[0].0, "reset");
    assert!(frame.waits.iter().any(|w| w.0 == "diag_validate"));
    let longest = frame.longest_wait.expect("a wait");
    assert_eq!((longest.1, longest.3), ("reset", 8));

    let line = format_slow_frame(&frame);
    assert!(line.starts_with("[nyxia-frame] frame="), "{line}");
    assert!(line.contains(" diag_validate="), "{line}");
    assert!(line.contains(" unexplained="), "{line}");
    assert!(line.contains(" gpu_waits_by_caller: reset="), "{line}");
    assert_eq!(line.lines().count(), 1);
}

#[test]
fn disabled_scopes_record_nothing() {
    let (on, _turn) = enabled_session(false);
    drop(on);
    let before = with_thread(|s| s.ns).expect("thread state");
    {
        let _record = scope(Category::Record);
        let _wait = gpu_wait(1);
        pause();
    }
    assert_eq!(with_thread(|s| s.ns).expect("thread state"), before);
}

#[test]
fn a_shadow_walk_is_charged_to_shadow_reconcile_and_not_left_unexplained() {
    let walk = crate::cmdlist::shadow_arena::large_slab_walk();
    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    for _ in 0..4 {
        walk();
    }
    let frame = close(&mut session).expect("slow");
    assert_adds_up(&frame);
    let reconcile = ms(&frame, Category::ShadowReconcile);
    assert!(
        reconcile > frame.unexplained_ms + frame.guest_cpu_ms,
        "{reconcile} of {}",
        frame.ms
    );
    assert!(
        frame.shadow_mb_hashed >= 128.0,
        "{}",
        frame.shadow_mb_hashed
    );
}

#[test]
fn descriptor_scans_are_reported_for_the_frame_they_ran_in() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    add_descriptor_submission();
    add_descriptor_scan(1000, Duration::from_millis(3), None);
    add_descriptor_slot_results(3, 2, 1);
    pause();
    let frame = close(&mut session).expect("slow");
    // Other tests may scan while accounting is on, so these are lower bounds.
    let scans = frame.descriptors;
    assert!(scans.submissions >= 1 && scans.slots >= 1000, "{scans:?}");
    assert!(scans.ms >= 3.0 && scans.cpu_ms >= 3.0, "{scans:?}");
    assert!(
        scans.mirrored_slots >= 3 && scans.cleared_slots >= 2 && scans.left_slots >= 1,
        "{scans:?}"
    );
    let line = format_slow_frame(&frame);
    assert!(line.contains(" desc_submissions="), "{line}");
    assert!(line.contains(" desc_scan_cpu_ms="), "{line}");
}

#[test]
fn guest_waits_on_fence_events_are_gpu_waits() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    note_fence_event(0x5150);
    {
        let _wait = guest_wait(&[1, 0x5150]);
        pause();
    }
    {
        let _wait = guest_wait(&[2]);
        pause();
    }
    {
        let _sleep = guest_wait(&[]);
        pause();
    }
    let frame = close(&mut session).expect("slow");
    for category in [
        Category::GuestWaitGpu,
        Category::GuestWait,
        Category::GuestSleep,
    ] {
        assert!(ms(&frame, category) >= 4.0, "{}", category.name());
        assert_eq!(frame.other[category as usize], 0.0);
    }
}

#[test]
fn gpu_spans_are_reported_per_frame_and_queue_once_the_fence_passes() {
    let _on = enabled_session(true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);

    let new_list = |kind| {
        let list = host.create_command_list(kind).expect("list");
        timer.list_created(list, kind);
        host.begin_command_list(list).expect("begin");
        list
    };
    let compute = new_list(CommandListKind::Compute);
    let pipeline = ComputePipelineId::new(0x7001, 1);
    gpu::label_compute_pipeline(pipeline, || "abc123".to_string());
    timer.bound_compute(compute, pipeline);
    for _ in 0..3 {
        timer
            .dispatch(&*host, compute, false, || Ok(()))
            .expect("dispatch");
    }
    let graphics = new_list(CommandListKind::Graphics);
    timer.begin_pass(&*host, graphics, || Ok(())).expect("pass");
    timer.draw(graphics);
    timer.draw(graphics);
    timer
        .end_pass(&*host, graphics, || Ok(()))
        .expect("end pass");
    for list in [compute, graphics] {
        timer
            .end_list(&*host, list, || host.end_command_list(list))
            .expect("end");
    }

    let frame = current_frame();
    let ids = [compute, graphics];
    let desc = SubmitDesc::new(&ids);
    timer
        .submit(&*host, &desc, "compute", |desc| host.submit(desc))
        .expect("submit");

    let pending = gpu::take_frame(frame, false);
    assert!(
        pending.is_none(),
        "not complete and still the current frame"
    );
    mock.complete_all_fences();
    gpu::harvest_all();
    let report = gpu::take_frame(frame, true).expect("flushed");
    assert_eq!(report.submits, 1);
    assert_eq!(report.spans, 4);
    assert_eq!(report.incomplete, 0);
    // The test host reports 1 ms per timestamp pair.
    assert!((report.compute_ms - 1.0).abs() < 1e-9, "{report:?}");
    assert_eq!(report.direct_ms, 0.0);
    let dispatches = &report.top[0];
    assert_eq!((dispatches.kind, dispatches.count), (SpanKind::Dispatch, 3));
    assert!((dispatches.ms - 3.0).abs() < 1e-9);
    let pass = &report.top[1];
    assert_eq!((pass.kind, pass.count, pass.draws), (SpanKind::Pass, 1, 2));

    let line = gpu::format_frame(frame, &report);
    assert!(line.contains("compute=1.0"), "{line}");
    assert!(line.contains("dispatch:abc123 x3 3.0ms;"), "{line}");
    assert!(line.contains("pass:- x1 1.0ms draws=2;"), "{line}");
    timer.destroy(&*host);
}

#[cfg(windows)]
#[test]
fn a_wait_inside_recording_is_not_counted_as_cpu() {
    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    {
        let _record = scope(Category::Record);
        let _wait = gpu_wait(1);
        sleep(Duration::from_millis(40));
    }
    // CPU work outside every scope.
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(40) {
        std::hint::black_box(start);
    }
    let frame = close(&mut session).expect("slow");
    assert_adds_up(&frame);
    assert!(frame.guest_cpu_ms > 20.0, "{}", frame.guest_cpu_ms);
}

#[test]
fn gpu_query_slots_are_read_back_while_frames_are_fast_and_when_none_is_left() {
    let _on = enabled_session(true);
    // No frame is slow, so no frame is ever waiting for its GPU line.
    configure(3_600_000, true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    let dropped = gpu::dropped_spans();
    let per_frame = 1000u64;
    let frames_past_the_ring = u64::from(gpu::SPAN_SLOTS) / per_frame + 4;
    let run_frame = || {
        let list = host
            .create_command_list(CommandListKind::Compute)
            .expect("list");
        timer.list_created(list, CommandListKind::Compute);
        host.begin_command_list(list).expect("begin");
        for _ in 0..per_frame {
            timer
                .dispatch(&*host, list, false, || Ok(()))
                .expect("dispatch");
        }
        timer
            .end_list(&*host, list, || host.end_command_list(list))
            .expect("end");
        let ids = [list];
        let desc = SubmitDesc::new(&ids);
        timer
            .submit(&*host, &desc, "direct", |desc| host.submit(desc))
            .expect("submit");
        timer.list_released(list, true);
        mock.complete_all_fences();
    };

    for presents in [true, false] {
        for _ in 0..frames_past_the_ring {
            run_frame();
            if presents {
                on_present();
            }
        }
        assert_eq!(gpu::dropped_spans(), dropped, "presents={presents}");
    }
    on_present();
    let frame = current_frame();
    run_frame();
    gpu::harvest_all();
    let report = gpu::take_frame(frame, true).expect("flushed");
    assert_eq!(report.spans, per_frame, "{report:?}");
    timer.destroy(&*host);
}

#[test]
fn failed_submissions_signals_and_passes_neither_lose_slots_nor_report_old_values() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    let dropped = gpu::dropped_spans();
    let run = |submission_fails: bool, pass_fails: bool| {
        let list = host
            .create_command_list(CommandListKind::Graphics)
            .expect("list");
        timer.list_created(list, CommandListKind::Graphics);
        host.begin_command_list(list).expect("begin");
        for _ in 0..500 {
            timer
                .dispatch(&*host, list, false, || Ok(()))
                .expect("dispatch");
        }
        let _ = timer.begin_pass(&*host, list, || {
            if pass_fails {
                Err(GpuError::OutOfMemory)
            } else {
                Ok(())
            }
        });
        let _ = timer.end_pass(&*host, list, || Ok(()));
        timer
            .end_list(&*host, list, || host.end_command_list(list))
            .expect("end");
        let ids = [list];
        let desc = SubmitDesc::new(&ids);
        let result = timer.submit(&*host, &desc, "direct", |desc| {
            if submission_fails {
                Err(GpuError::OutOfMemory)
            } else {
                host.submit(desc)
            }
        });
        assert_eq!(result.is_err(), submission_fails);
        timer.list_released(list, true);
        mock.complete_all_fences();
    };
    // Far more slots than the pool has, all through submissions that fail.
    for _ in 0..80 {
        run(true, false);
    }
    run(false, false);
    gpu::harvest_all();
    assert_eq!(gpu::dropped_spans(), dropped);
    on_present();
    let frame = current_frame();
    run(false, true);
    // The signal fails once; the next one covers the same submission.
    mock.fail_submits.store(1, Ordering::Release);
    gpu::harvest_all();
    assert!(gpu::take_frame(frame, false).is_none(), "still unsignalled");
    gpu::harvest_all();
    let report = gpu::take_frame(frame, true).expect("flushed");
    assert_eq!(report.submits, 1);
    assert_eq!(report.incomplete, 0);
    // The dispatches are all timed, and the pass that failed to begin is left out.
    assert_eq!(report.spans, 500, "{report:?}");
    assert!(
        report.top.iter().all(|e| e.kind == SpanKind::Dispatch),
        "{report:?}"
    );
    timer.destroy(&*host);
}

#[test]
fn markers_sit_inside_the_submission_and_are_reused_with_one_signal_per_frame() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    let guest = host
        .create_command_list(CommandListKind::Compute)
        .expect("list");
    timer.list_created(guest, CommandListKind::Compute);
    let ids = [guest];
    let frames = 8;
    let per_frame = 5;
    for _ in 0..frames {
        for _ in 0..per_frame {
            host.reset_command_list(guest).expect("reset");
            host.begin_command_list(guest).expect("begin");
            host.end_command_list(guest).expect("end");
            let desc = SubmitDesc::new(&ids);
            timer
                .submit(&*host, &desc, "direct", |bracketed| {
                    assert_eq!(bracketed.command_lists.len(), 3);
                    assert_eq!(bracketed.command_lists[1], guest);
                    assert_eq!((bracketed.wait, bracketed.signal), (desc.wait, desc.signal));
                    assert!(timer.marker_state().1, "recording is not locked out");
                    host.submit(bracketed)
                })
                .expect("submit");
        }
        gpu::harvest_all();
        mock.complete_all_fences();
    }
    assert_eq!(
        mock.signal_only_submits.load(Ordering::Relaxed),
        frames,
        "one extra submission per frame"
    );
    assert!(
        timer.marker_state().0 <= 2 * per_frame * 2,
        "lists are reused: {}",
        timer.marker_state().0
    );
    timer.destroy(&*host);
}

#[test]
fn translating_and_waiting_for_a_translation_are_kept_apart() {
    use gantry_host_api::pipeline::ShaderStage;

    use crate::shader::{ShaderBridgeError, ShaderCache, ShaderCompileOptions};

    let _on = enabled_session(false);
    let cache = Arc::new(ShaderCache::new());
    const BLOB: &[u8] = b"not a shader";
    let translate = |started: Option<std::sync::mpsc::Sender<()>>, cache: &ShaderCache| {
        let _ = cache.get_or_compile_with_translator(
            BLOB,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
            0,
            |_| {
                if let Some(started) = started {
                    started.send(()).expect("listener");
                    sleep(Duration::from_millis(60));
                }
                Err(ShaderBridgeError::Unsupported("test"))
            },
        );
    };
    let mut session = Session::new();
    close(&mut session);
    let (started, listening) = std::sync::mpsc::channel();
    let leader = {
        let cache = Arc::clone(&cache);
        std::thread::spawn(move || {
            IN_TEST_SESSION.set(true);
            translate(Some(started), &cache);
        })
    };
    listening.recv().expect("the leader is translating");
    translate(None, &cache);
    leader.join().expect("leader");
    let frame = close(&mut session).expect("over the limit");
    assert!(ms(&frame, Category::TranslateWait) >= 20.0);
    assert_eq!(ms(&frame, Category::Translate), 0.0);
    assert!(frame.other[Category::Translate as usize] >= 40.0);
}

#[test]
fn a_frame_counts_the_lists_it_creates_and_begins_again() {
    use gantry_host_api::HostGpu;
    use gantry_host_api::command::{CommandListKind, SubmitDesc};

    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    let host =
        crate::SessionHostGpu::new(std::sync::Arc::new(gantry_host_api::mock::MockHost::new()));
    let list = host
        .create_command_list(CommandListKind::Graphics)
        .expect("list");
    host.begin_command_list(list).expect("begin");
    host.end_command_list(list).expect("end");
    host.submit(&SubmitDesc::new(&[list])).expect("submit");
    host.begin_command_list(list).expect("begin again");
    sleep(Duration::from_millis(5));

    let frame = close(&mut session).expect("slow");
    // Other tests create lists too while accounting is on.
    assert!(frame.lists_created >= 1, "{}", frame.lists_created);
    assert!(frame.lists_rebegun >= 1, "{}", frame.lists_rebegun);
}

#[test]
fn upload_pool_batches_are_charged_to_their_category() {
    use crate::resource::UploadPreparePool;

    let _on = enabled_session(false);
    let mut session = Session::new();
    close(&mut session);
    let pool = UploadPreparePool::new(2);

    // Parallel batch booked under Descriptors must not leak into TexturePrepare.
    let out = pool.execute_batch(
        vec![0u32; 4],
        2,
        Category::Descriptors,
        |&v| {
            sleep(Duration::from_millis(5));
            v + 1
        },
        |_| 0,
    );
    assert_eq!(out, vec![1, 1, 1, 1]);
    let frame = close(&mut session).expect("over the 1 ms limit");
    assert_adds_up(&frame);
    assert!(
        ms(&frame, Category::Descriptors) >= 4.0,
        "descriptors={} ms",
        ms(&frame, Category::Descriptors)
    );
    assert_eq!(ms(&frame, Category::TexturePrepare), 0.0);

    // Inline batch booked under TexturePrepare must not leak into Descriptors.
    let out = pool.execute_batch(
        vec![0u32; 2],
        1,
        Category::TexturePrepare,
        |&v| {
            sleep(Duration::from_millis(5));
            v + 2
        },
        |_| 0,
    );
    assert_eq!(out, vec![2, 2]);
    let frame = close(&mut session).expect("over the 1 ms limit");
    assert_adds_up(&frame);
    assert!(
        ms(&frame, Category::TexturePrepare) >= 4.0,
        "texture_prepare={} ms",
        ms(&frame, Category::TexturePrepare)
    );
    assert_eq!(ms(&frame, Category::Descriptors), 0.0);
}

#[test]
fn a_clear_inside_a_pass_is_counted_and_gets_no_span_of_its_own() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    set_gpu_breakdown(Breakdown::All);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    on_present();
    let frame = current_frame();
    let list = timed_list(&timer, &*host, CommandListKind::Graphics);
    let clear = |timer: &GpuTimer| {
        timer
            .command(
                &*host,
                list,
                SpanKind::Clear,
                "depth",
                |c| c.clears += 1,
                || Ok(()),
            )
            .expect("clear");
    };
    timer.begin_pass(&*host, list, || Ok(())).expect("pass");
    clear(&timer);
    timer.end_pass(&*host, list, || Ok(())).expect("end pass");
    clear(&timer);
    submit_timed(&timer, &*host, list);
    let report = read_frame(&mock, frame);
    assert_eq!(
        (report.counts.clears, report.counts.passes, report.spans),
        (2, 1, 2),
        "{report:?}"
    );
    timer.destroy(&*host);
}

/// A list of `kind`, begun and known to `timer`.
fn timed_list(timer: &GpuTimer, host: &dyn HostGpu, kind: CommandListKind) -> CommandListId {
    let list = host.create_command_list(kind).expect("list");
    timer.list_created(list, kind);
    host.begin_command_list(list).expect("begin");
    list
}

fn submit_timed(timer: &GpuTimer, host: &dyn HostGpu, list: CommandListId) {
    timer
        .end_list(host, list, || host.end_command_list(list))
        .expect("end");
    let ids = [list];
    let desc = SubmitDesc::new(&ids);
    timer
        .submit(host, &desc, "direct", |desc| host.submit(desc))
        .expect("submit");
}

fn read_frame(mock: &TimestampTestHost, frame: u64) -> gpu::FrameGpu {
    gpu::harvest_all();
    mock.complete_all_fences();
    gpu::harvest_all();
    gpu::take_frame(frame, true).expect("flushed")
}

#[test]
fn busy_and_idle_time_come_from_the_brackets_in_tick_order() {
    // Out of order, one inside another, and a gap before and between.
    let mut brackets = [(50, 70), (10, 30), (15, 20)];
    assert_eq!(gpu::busy_and_idle(&mut brackets, None), (40, 20));
    let mut brackets = [(10, 30), (50, 70)];
    assert_eq!(gpu::busy_and_idle(&mut brackets, Some(4)), (40, 26));
    // Work that began before the frame before ended is not counted twice.
    let mut brackets = [(10, 30)];
    assert_eq!(gpu::busy_and_idle(&mut brackets, Some(25)), (5, 0));
}

#[test]
fn the_breakdown_switch_reads_one_as_alternate_frames() {
    assert_eq!(parse_breakdown(None), Breakdown::Off);
    assert_eq!(parse_breakdown(Some("0")), Breakdown::Off);
    assert_eq!(parse_breakdown(Some("1")), Breakdown::Alternate);
    assert_eq!(parse_breakdown(Some(" all ")), Breakdown::All);
}

#[test]
fn a_list_copies_its_span_results_out_once_and_idle_time_is_the_gap() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    mock.use_clock();
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    // The clock of this host is not that of the frames other tests left behind.
    gpu::begin_session();
    on_present();
    let frame = current_frame();
    for _ in 0..2 {
        let list = timed_list(&timer, &*host, CommandListKind::Compute);
        for _ in 0..100 {
            timer
                .dispatch(&*host, list, false, || Ok(()))
                .expect("dispatch");
        }
        let before = mock.resolve_count();
        submit_timed(&timer, &*host, list);
        // One copy for the list's hundred spans and one for the bracket.
        assert_eq!(mock.resolve_count() - before, 2);
        mock.advance_clock(50_000_000);
    }
    let report = read_frame(&mock, frame);
    assert_eq!(report.spans, 200);
    // The clock steps 1 ms per timestamp: 1 ms per span and per bracket.
    assert!((report.covered_ms - 200.0).abs() < 1e-6, "{report:?}");
    assert!((report.busy_ms - 2.0).abs() < 1e-6, "{report:?}");
    // 50 ms advanced plus the 200 timestamps of the second list.
    assert!((report.idle_ms - 250.0).abs() < 2.0, "{report:?}");
    timer.destroy(&*host);
}

#[test]
fn the_breakdown_counts_and_times_what_goes_through_the_session_host() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    set_gpu_breakdown(Breakdown::All);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let inner: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let host = crate::SessionHostGpu::new(inner);
    on_present();
    let frame = current_frame();
    let list = host
        .create_command_list(CommandListKind::Compute)
        .expect("list");
    host.begin_command_list(list).expect("begin");
    let narrow = GlobalBarrier::new(
        SyncStages::COPY,
        MemoryAccess::COPY_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ,
    );
    let one_sided = GlobalBarrier::new(
        SyncStages::ALL,
        MemoryAccess::ANY_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    // The mock may refuse what has no real resources behind it; it is counted all the same.
    let _ = host.global_barriers(list, &[GlobalBarrier::FULL]);
    let _ = host.global_barriers(list, &[one_sided]);
    let _ = host.global_barriers(list, &[narrow]);
    let buffer = BufferId::new(0x7002, 1);
    let uav = ResourceState::UnorderedAccess;
    let _ = host.barriers(list, &[Barrier::buffer(buffer, uav, uav)]);
    let _ = host.barriers(list, &[Barrier::buffer(buffer, ResourceState::Common, uav)]);
    let _ = host.fill_buffer(list, &BufferFill::new(buffer, 0, 16, 0));
    let _ = host.dispatch(list, DispatchArgs::new(1, 1, 1));
    host.end_command_list(list).expect("end");
    host.submit(&SubmitDesc::new(&[list])).expect("submit");

    let report = read_frame(&mock, frame);
    let counts = report.counts;
    assert_eq!(
        (
            counts.full_barriers,
            counts.one_sided_barriers,
            counts.narrow_barriers
        ),
        (1, 1, 1),
        "{report:?}"
    );
    assert_eq!(
        (
            counts.barrier_calls,
            counts.all_stage_barrier_calls,
            counts.uav_entries,
            counts.copies,
            counts.dispatches
        ),
        (2, 1, 1, 1, 1),
        "{report:?}"
    );
    assert_eq!(report.spans, 7, "{report:?}");
    let line = gpu::format_frame(frame, &report);
    for part in [
        "full_barriers=1",
        "barrier_full x1",
        "barrier_resource_all_stages x1",
        "copy x1",
        "copy:fill x1",
        "idle_ms=",
    ] {
        assert!(line.contains(part), "{part}: {line}");
    }
    host.shutdown();
}

#[test]
fn every_other_frame_is_untimed_and_a_frame_has_a_span_cap() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    set_gpu_breakdown(Breakdown::Alternate);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    mock.use_clock();
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    on_present();
    if current_frame() & 1 == 1 {
        on_present();
    }
    let run = |dispatches: u64| {
        let frame = current_frame();
        let list = timed_list(&timer, &*host, CommandListKind::Compute);
        for _ in 0..dispatches {
            timer
                .dispatch(&*host, list, false, || Ok(()))
                .expect("dispatch");
        }
        submit_timed(&timer, &*host, list);
        read_frame(&mock, frame)
    };
    let timed = run(gpu::MAX_FRAME_SPANS + 5);
    assert_eq!(
        (timed.spans, timed.counts.capped, timed.counts.off),
        (gpu::MAX_FRAME_SPANS, 5, 0),
        "{timed:?}"
    );
    on_present();
    let untimed = run(7);
    assert_eq!(
        (untimed.spans, untimed.counts.off, untimed.counts.dispatches),
        (0, 7, 7),
        "{untimed:?}"
    );
    // The bracket is there either way.
    assert!(untimed.busy_ms > 0.0, "{untimed:?}");
    timer.destroy(&*host);
}

#[test]
fn spans_whose_results_cannot_be_copied_out_are_counted_as_lost() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    let dropped = gpu::dropped_spans();
    on_present();
    let frame = current_frame();
    let list = timed_list(&timer, &*host, CommandListKind::Compute);
    for _ in 0..3 {
        timer
            .dispatch(&*host, list, false, || Ok(()))
            .expect("dispatch");
    }
    mock.fail_next_resolve.store(true, Ordering::Release);
    submit_timed(&timer, &*host, list);
    let report = read_frame(&mock, frame);
    assert_eq!((report.spans, report.counts.lost), (0, 3), "{report:?}");
    assert_eq!(gpu::dropped_spans() - dropped, 3);
    let line = gpu::format_frame(frame, &report);
    assert!(line.contains("lost_spans=3"), "{line}");
    timer.destroy(&*host);
}
