use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::sleep;
use std::time::Duration;

use gantry_host_api::command::{CommandListKind, SubmitDesc};
use gantry_host_api::{ComputePipelineId, GpuError, HostGpu};

use super::gpu::{GpuTimer, SpanKind};
use super::*;
use crate::rt_control::tests::TimestampTestHost;

/// Accounting is process-wide, so tests that turn it on take turns.
fn enabled_session(gpu: bool) -> (Disable, MutexGuard<'static, ()>) {
    static TURN: Mutex<()> = Mutex::new(());
    let guard = TURN.lock().unwrap_or_else(|p| p.into_inner());
    configure(1, gpu);
    // `Disable` drops first, while the turn is still held.
    (Disable, guard)
}

struct Disable;

impl Drop for Disable {
    fn drop(&mut self) {
        configure(0, false);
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
    pause();
    let frame = close(&mut session).expect("slow");
    // Other tests may scan while accounting is on, so these are lower bounds.
    let scans = frame.descriptors;
    assert!(scans.submissions >= 1 && scans.slots >= 1000, "{scans:?}");
    assert!(scans.ms >= 3.0 && scans.cpu_ms >= 3.0, "{scans:?}");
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
        host.end_command_list(list).expect("end");
    }

    let frame = current_frame();
    let ids = [compute, graphics];
    let desc = SubmitDesc::new(&ids);
    timer
        .submit(&*host, &desc, "compute", || host.submit(&desc))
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
        host.end_command_list(list).expect("end");
        let ids = [list];
        let desc = SubmitDesc::new(&ids);
        timer
            .submit(&*host, &desc, "direct", || host.submit(&desc))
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
fn failed_gpu_markers_and_passes_neither_lose_slots_nor_report_old_values() {
    let _on = enabled_session(true);
    configure(3_600_000, true);
    let mock = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let host: Arc<dyn HostGpu> = Arc::clone(&mock) as Arc<dyn HostGpu>;
    let timer = GpuTimer::new(&host);
    let run = |failing_markers: usize, pass_fails: bool| {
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
        host.end_command_list(list).expect("end");
        let ids = [list];
        let desc = SubmitDesc::new(&ids);
        // 1 fails the opening marker, 2 fails the closing one as well.
        mock.fail_submits
            .store(failing_markers.min(1), Ordering::Release);
        timer
            .submit(&*host, &desc, "direct", || {
                mock.fail_submits
                    .store(failing_markers.saturating_sub(1), Ordering::Release);
                Ok(())
            })
            .expect("the guest submission itself succeeds");
        assert_eq!(mock.fail_submits.load(Ordering::Acquire), 0);
        timer.list_released(list, true);
        mock.complete_all_fences();
    };
    // Far more slots than the pool has, all through submissions whose markers fail.
    for round in 0..80 {
        run(2 - round % 2, false);
    }
    run(0, false);
    gpu::harvest_all();
    on_present();
    let frame = current_frame();
    run(0, true);
    gpu::harvest_all();
    let report = gpu::take_frame(frame, true).expect("flushed");
    // The dispatches are all timed, and the pass that failed to begin is left out.
    assert_eq!(report.spans, 500, "{report:?}");
    assert!(
        report.top.iter().all(|e| e.kind == SpanKind::Dispatch),
        "{report:?}"
    );
    timer.destroy(&*host);
}
