#[cfg(windows)]
use crate::com::E_NOTIMPL;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::discovery::capture_caller_address;
#[cfg(windows)]
use super::discovery::{MAX_CALLER_CAPTURE_FRAMES, current_host_module_bounds, xbox_ext_slot_194};
#[cfg(windows)]
use super::snapshot_xbox_cmdlist_ext_slot_stats;
use super::{
    XboxExtSlotStat, XboxExtSlotTable, XboxExtSlotTraceKind, XboxExtSlotTraceOutput,
    format_xbox_cmdlist_ext_slot_summary, format_xbox_cmdlist_ext_slot_trace,
    record_xbox_cmdlist_ext_slot_kind_with, record_xbox_cmdlist_ext_slot_with,
    select_external_caller_frame, should_emit_periodic_summary,
    snapshot_xbox_cmdlist_ext_slot_stats_from,
};

#[test]
fn ext_slot_counting_with_tracing_disabled_and_enabled() {
    let table = XboxExtSlotTable::new();
    let this = 0xDEAD_BEEFusize as *mut c_void;

    // Tracing disabled: counters and first-hit metadata still record, zero trace lines emitted.
    for call in 0..70usize {
        let out = record_xbox_cmdlist_ext_slot_with(
            70,
            this,
            [0x10 + call, 0x20 + call, 0x30 + call],
            false,
            &table,
            || 0x1111 + call,
        );
        assert_eq!(out, XboxExtSlotTraceOutput::default());
    }

    // Tracing enabled with non-zero caller: first hit emits trace with `caller=0x2222`,
    // call 64 emits periodic summary, intermediate calls emit nothing.
    let mut summary_calls = Vec::new();
    for call in 1..=65usize {
        let out = record_xbox_cmdlist_ext_slot_with(
            75,
            this,
            [0xA0 + call, 0xB0 + call, 0xC0 + call],
            true,
            &table,
            || 0x2222 + call,
        );
        if call == 1 {
            let line = out.first_hit_line.expect("first hit trace line");
            assert!(line.contains("ID3D12GraphicsCommandList.ext_slot[75]"));
            assert!(line.contains("(this=0xdeadbeef, a1=0xa1, a2=0xb1, a3=0xc1)"));
            assert!(line.contains("hr=0x80004001 (E_NOTIMPL)"));
            assert!(line.ends_with(" caller=0x2223"));
        } else {
            assert!(out.first_hit_line.is_none());
        }
        if let Some(summary) = out.summary_line {
            assert!(summary.contains("ID3D12GraphicsCommandList.ext_slot_summary"));
            assert!(summary.contains("slot[70]=70"));
            assert!(summary.contains("slot[75]=64"));
            summary_calls.push(call);
        }
    }
    assert_eq!(summary_calls, vec![64]);

    // Tracing enabled with caller == 0 preserves exact `format_xbox_cmdlist_ext_slot_trace` text.
    let zero_caller = record_xbox_cmdlist_ext_slot_with(85, this, [1, 2, 3], true, &table, || 0);
    assert_eq!(
        zero_caller.first_hit_line,
        format_xbox_cmdlist_ext_slot_trace(85, this, 1, 2, 3)
    );
    assert!(zero_caller.summary_line.is_none());

    let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
    assert_eq!(
        stats,
        vec![
            XboxExtSlotStat {
                slot: 70,
                calls: 70,
                first_caller: 0x1111,
                first_args: [0x10, 0x20, 0x30],
            },
            XboxExtSlotStat {
                slot: 75,
                calls: 65,
                first_caller: 0x2223,
                first_args: [0xA1, 0xB1, 0xC1],
            },
            XboxExtSlotStat {
                slot: 85,
                calls: 1,
                first_caller: 0,
                first_args: [1, 2, 3],
            },
        ]
    );
}

#[test]
fn ext_slot_first_caller_and_args_captured_once_even_when_zero() {
    let table = XboxExtSlotTable::new();
    let this = 0x1000usize as *mut c_void;

    // Non-zero first caller: capture closure runs once and later calls never overwrite it.
    let non_zero_captures = AtomicUsize::new(0);
    for i in 0..10usize {
        let _ = record_xbox_cmdlist_ext_slot_with(
            85,
            this,
            [0x100 + i, 0x200 + i, 0x300 + i],
            false,
            &table,
            || {
                non_zero_captures.fetch_add(1, Ordering::Relaxed);
                0xABCD_1234 + i
            },
        );
    }
    assert_eq!(non_zero_captures.load(Ordering::Relaxed), 1);

    // Zero first caller (non-Windows behavior): HIT_MASK still gates capture so calls 2..N
    // never re-invoke the capture closure or overwrite first_args.
    let zero_captures = AtomicUsize::new(0);
    for i in 0..10usize {
        let _ = record_xbox_cmdlist_ext_slot_with(
            101,
            this,
            [0xAA + i, 0xBB + i, 0xCC + i],
            false,
            &table,
            || {
                let n = zero_captures.fetch_add(1, Ordering::Relaxed);
                if n == 0 { 0 } else { 0x9999_9999 }
            },
        );
    }
    assert_eq!(zero_captures.load(Ordering::Relaxed), 1);

    let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
    assert_eq!(
        stats,
        vec![
            XboxExtSlotStat {
                slot: 85,
                calls: 10,
                first_caller: 0xABCD_1234,
                first_args: [0x100, 0x200, 0x300],
            },
            XboxExtSlotStat {
                slot: 101,
                calls: 10,
                first_caller: 0,
                first_args: [0xAA, 0xBB, 0xCC],
            },
        ]
    );
}

#[test]
fn ext_slot_periodic_summary_trigger_is_power_of_two_from_64() {
    for count in [
        0u64,
        1,
        2,
        4,
        8,
        16,
        32,
        63,
        65,
        127,
        129,
        255,
        257,
        u64::MAX,
    ] {
        assert!(
            !should_emit_periodic_summary(count),
            "count {count} must not trigger periodic summary"
        );
    }
    for count in [64u64, 128, 256, 512, 1024, 1 << 20, 1 << 63] {
        assert!(
            should_emit_periodic_summary(count),
            "count {count} must trigger periodic summary"
        );
    }

    let table = XboxExtSlotTable::new();
    let this = 0x2000usize as *mut c_void;
    let mut emitted_at = Vec::new();
    for call in 1..=130u64 {
        let out = record_xbox_cmdlist_ext_slot_with(126, this, [1, 2, 3], true, &table, || 0);
        if out.summary_line.is_some() {
            emitted_at.push(call);
        }
    }
    assert_eq!(emitted_at, vec![64, 128]);
}

#[test]
fn ext_slot_snapshot_sorting_and_summary_formatting() {
    let table = XboxExtSlotTable::new();
    let this = 0x3000usize as *mut c_void;

    assert!(snapshot_xbox_cmdlist_ext_slot_stats_from(&table).is_empty());
    assert_eq!(
        format_xbox_cmdlist_ext_slot_summary(&[]),
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot_summary total_calls=0 slots=0"
    );

    for (slot, count, caller, args) in [
        (142u32, 5usize, 0x4000usize, [0x4, 0x5, 0x6]),
        (255u32, 10, 0x2000, [0x7, 0x8, 0x9]),
        (70u32, 10, 0x1000, [0x1, 0x2, 0x3]),
        (101u32, 5, 0x3000, [0xA, 0xB, 0xC]),
        (60u32, 1, 0x5000, [0xD, 0xE, 0xF]),
    ] {
        for _ in 0..count {
            let _ = record_xbox_cmdlist_ext_slot_with(slot, this, args, false, &table, || caller);
        }
    }

    let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
    let order: Vec<(u32, u64)> = stats.iter().map(|s| (s.slot, s.calls)).collect();
    assert_eq!(
        order,
        vec![(70, 10), (255, 10), (101, 5), (142, 5), (60, 1)]
    );

    let summary = format_xbox_cmdlist_ext_slot_summary(&stats);
    assert!(summary.starts_with(
        "[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot_summary total_calls=31 slots=5 top=["
    ));
    let idx_70 = summary
        .find("slot[70]=10(caller=0x1000,a1=0x1,a2=0x2,a3=0x3)")
        .expect("slot 70 entry");
    let idx_255 = summary
        .find("slot[255]=10(caller=0x2000,a1=0x7,a2=0x8,a3=0x9)")
        .expect("slot 255 entry");
    let idx_101 = summary
        .find("slot[101]=5(caller=0x3000,a1=0xa,a2=0xb,a3=0xc)")
        .expect("slot 101 entry");
    let idx_142 = summary
        .find("slot[142]=5(caller=0x4000,a1=0x4,a2=0x5,a3=0x6)")
        .expect("slot 142 entry");
    let idx_60 = summary
        .find("slot[60]=1(caller=0x5000,a1=0xd,a2=0xe,a3=0xf)")
        .expect("slot 60 entry");
    assert!(idx_70 < idx_255 && idx_255 < idx_101 && idx_101 < idx_142 && idx_142 < idx_60);

    // Verify summary display cap bounds long snapshots cleanly.
    let many: Vec<XboxExtSlotStat> = (0..30u32)
        .map(|i| XboxExtSlotStat {
            slot: 60 + i,
            calls: u64::from(30 - i),
            first_caller: 0x1000 + i as usize,
            first_args: [i as usize, 0, 0],
        })
        .collect();
    let bounded = format_xbox_cmdlist_ext_slot_summary(&many);
    assert!(bounded.contains("slots=30"));
    assert!(bounded.ends_with(", (+6 more)]"));
    assert!(!bounded.contains("slot[84]="));
}

#[test]
fn ext_slot_out_of_range_slots_safely_ignored() {
    let table = XboxExtSlotTable::new();
    let this = 0x4000usize as *mut c_void;
    let captures = AtomicUsize::new(0);

    for slot in [0u32, 1, 59, 256, 257, u32::MAX] {
        let out = record_xbox_cmdlist_ext_slot_with(slot, this, [1, 2, 3], true, &table, || {
            captures.fetch_add(1, Ordering::Relaxed);
            0xBEEF
        });
        assert_eq!(out, XboxExtSlotTraceOutput::default());
    }

    assert_eq!(captures.load(Ordering::Relaxed), 0);
    assert!(snapshot_xbox_cmdlist_ext_slot_stats_from(&table).is_empty());
    for word in &table.hit_mask {
        assert_eq!(word.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn select_external_caller_frame_skips_host_image_and_falls_back_cleanly() {
    let base = 0x0000_7FF6_1000_0000usize;
    let size = 0x0020_0000usize;
    let end = base + size;

    // Skips frames inside `[base .. base + size)` and picks the first external frame.
    assert_eq!(
        select_external_caller_frame(
            &[
                base + 0x100,
                base + 0x2000,
                0x0000_0001_4000_1234,
                0x0000_0001_4000_5678
            ],
            base,
            size,
        ),
        0x0000_0001_4000_1234
    );

    // Inclusive start (`base`) and last byte (`end - 1`) are inside the host image;
    // `base - 1` and `end` are outside.
    assert_eq!(
        select_external_caller_frame(&[base, end - 1, end], base, size),
        end
    );
    assert_eq!(
        select_external_caller_frame(&[base + 0x42, base - 1, end + 0x10], base, size),
        base - 1
    );

    // Skips leading nulls before external or fallback frames.
    assert_eq!(
        select_external_caller_frame(&[0, base + 0x10, 0, 0x0000_0001_5000_0000], base, size),
        0x0000_0001_5000_0000
    );

    // Falls back to the first non-null frame when all captured frames are inside host image.
    assert_eq!(
        select_external_caller_frame(&[0, base + 0x100, base + 0x200, end - 1], base, size),
        base + 0x100
    );

    // Empty or all-zero slices return 0.
    assert_eq!(select_external_caller_frame(&[], base, size), 0);
    assert_eq!(select_external_caller_frame(&[0, 0, 0], base, size), 0);

    // Unknown host module bounds (`base == 0` or `size == 0`) return first non-null frame.
    assert_eq!(
        select_external_caller_frame(&[0, base + 0x100, 0x5000], 0, size),
        base + 0x100
    );
    assert_eq!(
        select_external_caller_frame(&[0, base + 0x100, 0x5000], base, 0),
        base + 0x100
    );

    // Overflow-safe upper bound near `usize::MAX`.
    let near_max = usize::MAX - 0x10;
    assert_eq!(
        select_external_caller_frame(&[near_max, usize::MAX, 0x4000], near_max, 0x100),
        0x4000
    );
    assert_eq!(
        select_external_caller_frame(&[near_max, usize::MAX], near_max, 0x100),
        near_max
    );
}

#[test]
fn ext_slot_state_hint_trace_uses_hint_label_and_counts_always() {
    let table = XboxExtSlotTable::new();
    let this = 0xDEAD_BEEFusize as *mut c_void;

    let out = record_xbox_cmdlist_ext_slot_kind_with(
        75,
        this,
        [0x11, 0x22, 0x33],
        true,
        &table,
        XboxExtSlotTraceKind::StateHint,
        || 0x0000_0001_4000_2000,
    );
    let line = out.first_hit_line.expect("first-hit state-hint trace line");
    assert!(line.contains("ID3D12GraphicsCommandList.ext_slot[75]"));
    assert!(line.contains("(this=0xdeadbeef, a1=0x11, a2=0x22, a3=0x33)"));
    assert!(line.contains("-> noop (state_hint)"));
    assert!(!line.contains("E_NOTIMPL"));
    assert!(line.ends_with(" caller=0x140002000"));
    assert!(out.summary_line.is_none());

    // Subsequent calls suppress first-hit line while still incrementing counters.
    for _ in 0..5 {
        let next = record_xbox_cmdlist_ext_slot_kind_with(
            75,
            this,
            [0x99, 0x88, 0x77],
            true,
            &table,
            XboxExtSlotTraceKind::StateHint,
            || 0x9999,
        );
        assert!(next.first_hit_line.is_none());
        assert!(next.summary_line.is_none());
    }
    let stats = snapshot_xbox_cmdlist_ext_slot_stats_from(&table);
    assert_eq!(
        stats,
        vec![XboxExtSlotStat {
            slot: 75,
            calls: 6,
            first_caller: 0x0000_0001_4000_2000,
            first_args: [0x11, 0x22, 0x33],
        }]
    );
}

#[cfg(windows)]
#[test]
fn ext_slot_windows_capture_caller_address_reaches_stub_caller() {
    #[inline(never)]
    fn capture_immediate_caller() -> usize {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn RtlCaptureStackBackTrace(
                frames_to_skip: u32,
                frames_to_capture: u32,
                back_trace: *mut *mut c_void,
                back_trace_hash: *mut u32,
            ) -> u16;
        }
        let mut frame: *mut c_void = std::ptr::null_mut();
        // SAFETY: Single-element stack out-buffer matching `frames_to_capture = 1`.
        let n = unsafe { RtlCaptureStackBackTrace(1, 1, &mut frame, std::ptr::null_mut()) };
        if n == 1 { frame as usize } else { 0 }
    }

    #[inline(never)]
    fn probe_stub_caller() -> (usize, usize, usize) {
        let baseline_before = std::hint::black_box(capture_immediate_caller());
        // SAFETY: Discovery stub `xbox_ext_slot_194` (slot 254) never dereferences arguments.
        let hr1 = unsafe { xbox_ext_slot_194(std::ptr::null_mut(), 0x1111, 0x2222, 0x3333) };
        let baseline_after = std::hint::black_box(capture_immediate_caller());
        let hr2 = unsafe { xbox_ext_slot_194(std::ptr::null_mut(), 0x4444, 0x5555, 0x6666) };
        assert_eq!(hr1, E_NOTIMPL);
        assert_eq!(hr2, E_NOTIMPL);
        let direct = std::hint::black_box(capture_caller_address());
        (baseline_before, baseline_after, direct)
    }

    // Pad the host stack by `MAX_CALLER_CAPTURE_FRAMES` frames inside this host image so all
    // 8 captured frames are deterministically in-host across debug and release builds,
    // verifying both `current_host_module_bounds()` and the first-non-null fallback path.
    #[inline(never)]
    fn pad_host_frames(depth: usize) -> (usize, usize, usize) {
        if depth == 0 {
            std::hint::black_box(probe_stub_caller())
        } else {
            let res = std::hint::black_box(pad_host_frames(depth - 1));
            std::hint::black_box(res)
        }
    }

    let (host_base, host_size) = current_host_module_bounds();
    assert_ne!(
        host_base, 0,
        "current_host_module_bounds base must be non-zero"
    );
    assert_ne!(
        host_size, 0,
        "current_host_module_bounds size must be non-zero"
    );

    let (baseline_before, baseline_after, direct) = pad_host_frames(MAX_CALLER_CAPTURE_FRAMES);
    assert_ne!(
        direct, 0,
        "capture_caller_address() must return non-zero on Windows"
    );
    assert_ne!(baseline_before, 0, "baseline_before capture must succeed");
    assert!(
        baseline_before
            .checked_sub(host_base)
            .is_some_and(|off| off < host_size),
        "baseline_before {baseline_before:#x} must lie inside host module [{host_base:#x}..{:#x})",
        host_base.saturating_add(host_size)
    );
    assert!(
        baseline_before < baseline_after,
        "two sequential captures in probe_stub_caller must yield distinct ascending IPs ({baseline_before:#x} vs {baseline_after:#x})"
    );

    let stat = snapshot_xbox_cmdlist_ext_slot_stats()
        .into_iter()
        .find(|s| s.slot == 254)
        .expect("slot 254 must appear in global snapshot after stub invocation");
    assert!(stat.calls >= 2);
    assert_eq!(stat.first_args, [0x1111, 0x2222, 0x3333]);
    assert_ne!(
        stat.first_caller, 0,
        "captured first_caller must be non-zero on Windows"
    );
    // Proves `STUB_CALLER_FRAMES_TO_SKIP` skips `capture_caller_address`,
    // `trace_xbox_cmdlist_ext_slot_kind`, and `xbox_ext_slot_194` exactly, falling back to
    // frame 0 inside `probe_stub_caller` when all 8 captured frames reside in the host image.
    assert!(
        baseline_before < stat.first_caller && stat.first_caller < baseline_after,
        "captured first_caller {:#x} must lie strictly between probe_stub_caller IPs ({baseline_before:#x}..{baseline_after:#x})",
        stat.first_caller
    );
}

#[cfg(not(windows))]
#[test]
fn ext_slot_non_windows_capture_caller_address_returns_zero() {
    assert_eq!(capture_caller_address(), 0);
}
