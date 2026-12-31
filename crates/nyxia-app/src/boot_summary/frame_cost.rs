//! The `frame_cost` section of the probe summary: where slow frames' time went.

use std::collections::BTreeMap;

use nyxia_d3d12::frame_cost::{
    Category, CategoryMs, DescriptorScans, SlowFrame, Snapshot, UploadCopies, gpu,
};
use serde::{Deserialize, Serialize};

/// When a summary was written.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SummarySnapshot {
    /// The session ended.
    #[default]
    Final,
    /// Written while the session was still running.
    Periodic,
    /// Written because the GPU reported a fault or was lost.
    GpuFault,
}

/// Milliseconds by category name; zero categories are left out.
pub(crate) type CategoryMap = BTreeMap<String, f64>;

/// One timed kind and pipeline.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct GpuEntrySummary {
    pub(crate) kind: String,
    pub(crate) pipeline: String,
    pub(crate) count: u64,
    pub(crate) draws: u64,
    pub(crate) gpu_ms: f64,
}

/// GPU time of one frame's submissions.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct FrameGpuSummary {
    pub(crate) direct_ms: f64,
    pub(crate) compute_ms: f64,
    pub(crate) copy_ms: f64,
    pub(crate) other_ms: f64,
    pub(crate) submits: u64,
    pub(crate) spans: u64,
    pub(crate) incomplete_submits: u64,
    pub(crate) top: Vec<GpuEntrySummary>,
}

/// Descriptor slot scans.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct DescriptorScanSummary {
    pub(crate) submissions: u64,
    pub(crate) slots: u64,
    pub(crate) changed_blocks: u64,
    #[serde(default)]
    pub(crate) mirrored_slots: u64,
    #[serde(default)]
    pub(crate) cleared_slots: u64,
    #[serde(default)]
    pub(crate) left_slots: u64,
    pub(crate) ms: f64,
    pub(crate) cpu_ms: f64,
    #[serde(default)]
    pub(crate) token_exclusive_locks: u64,
    #[serde(default)]
    pub(crate) token_shared_hits: u64,
    #[serde(default)]
    pub(crate) copied_slots: u64,
    #[serde(default)]
    pub(crate) copied_runs: u64,
}

/// Texture upload copies.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct UploadCopySummary {
    pub(crate) snapshot_bytes: u64,
    pub(crate) staged_bytes: u64,
    pub(crate) baseline_bytes: u64,
    pub(crate) fresh_buffers: u64,
    pub(crate) scan_ms: f64,
    pub(crate) prepare_ms: f64,
    pub(crate) stage_ms: f64,
}

/// One slow frame.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct SlowFrameSummary {
    pub(crate) frame: u64,
    pub(crate) ms: f64,
    /// Presenting thread; with `guest_cpu_ms` and `unexplained_ms` this adds up to `ms`.
    pub(crate) thread_ms: CategoryMap,
    pub(crate) guest_cpu_ms: f64,
    pub(crate) unexplained_ms: f64,
    pub(crate) other_threads_ms: CategoryMap,
    pub(crate) gpu_waits_ms: CategoryMap,
    pub(crate) submits: u64,
    /// Host command lists created, each with a command pool.
    #[serde(default)]
    pub(crate) lists_created: u64,
    /// Begins of an already submitted list.
    #[serde(default)]
    pub(crate) lists_rebegun: u64,
    /// CPU VA-table snapshot builds performed during the frame.
    #[serde(default)]
    pub(crate) va_table_builds: u64,
    /// Subset of `va_table_builds` that rebuilt a recently built generation for the same slot.
    #[serde(default)]
    pub(crate) va_table_repeat_gen_builds: u64,
    pub(crate) shadow_mb_hashed: f64,
    #[serde(default)]
    pub(crate) descriptors: DescriptorScanSummary,
    pub(crate) uploads: UploadCopySummary,
    #[serde(default)]
    pub(crate) upload_spare_bytes: u64,
    /// Hard page faults of the whole process during the frame.
    #[serde(default)]
    pub(crate) hard_faults: u64,
    pub(crate) present_thread_changed: bool,
    pub(crate) context: String,
    /// Why this frame was copied back to the CPU, when it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) readback_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu: Option<FrameGpuSummary>,
}

/// Frames copied back to the CPU for one reason.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct ReadbackSummary {
    pub(crate) frames: u64,
    /// CPU time of the copies on every thread.
    pub(crate) ms: f64,
}

/// Session totals of the slow-frame accounting (`NYXIA_SLOW_FRAME_MS`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct FrameCostSummary {
    pub(crate) snapshot: SummarySnapshot,
    pub(crate) limit_ms: u64,
    pub(crate) gpu_timing: bool,
    pub(crate) frames: u64,
    pub(crate) slow_frames: u64,
    /// Time since the last presented frame when this was written.
    pub(crate) in_progress_ms: f64,
    pub(crate) thread_total_ms: CategoryMap,
    pub(crate) slow_frames_total_ms: CategoryMap,
    pub(crate) other_threads_total_ms: CategoryMap,
    /// CPU time of the diagnostics alone, on every thread.
    pub(crate) diagnostics_total_ms: CategoryMap,
    pub(crate) gpu_dropped_spans: u64,
    /// Frames copied back to the CPU, by reason; empty when none was.
    #[serde(default)]
    pub(crate) readback: std::collections::BTreeMap<String, ReadbackSummary>,
    /// Hard page faults of the process since the session began, where the OS gives the count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) hard_faults: Option<u64>,
    /// Hard page faults during slow frames.
    #[serde(default)]
    pub(crate) slow_frames_hard_faults: u64,
    pub(crate) worst: Vec<SlowFrameSummary>,
    /// Descriptor slot scans of all frames.
    #[serde(default)]
    pub(crate) descriptors: DescriptorScanSummary,
    /// Texture upload copies of all frames.
    #[serde(default)]
    pub(crate) uploads: UploadCopySummary,
    /// CPU VA-table snapshot builds across the session.
    #[serde(default)]
    pub(crate) va_table_builds: u64,
    /// Subset of `va_table_builds` that rebuilt a recently built generation for the same slot.
    #[serde(default)]
    pub(crate) va_table_repeat_gen_builds: u64,
}

fn categories(ms: &CategoryMs) -> CategoryMap {
    Category::ALL
        .iter()
        .filter(|&&c| ms[c as usize] > 0.0)
        .map(|&c| (c.name().to_string(), ms[c as usize]))
        .collect()
}

fn frame_gpu(g: &gpu::FrameGpu) -> FrameGpuSummary {
    FrameGpuSummary {
        direct_ms: g.direct_ms,
        compute_ms: g.compute_ms,
        copy_ms: g.copy_ms,
        other_ms: g.other_ms,
        submits: g.submits,
        spans: g.spans,
        incomplete_submits: g.incomplete,
        top: g
            .top
            .iter()
            .map(|e| GpuEntrySummary {
                kind: format!("{:?}", e.kind),
                pipeline: e.pipeline.to_string(),
                count: e.count,
                draws: e.draws,
                gpu_ms: e.ms,
            })
            .collect(),
    }
}

fn descriptor_scans(d: DescriptorScans) -> DescriptorScanSummary {
    DescriptorScanSummary {
        submissions: d.submissions,
        slots: d.slots,
        changed_blocks: d.changed_blocks,
        mirrored_slots: d.mirrored_slots,
        cleared_slots: d.cleared_slots,
        left_slots: d.left_slots,
        ms: d.ms,
        cpu_ms: d.cpu_ms,
        token_exclusive_locks: d.token_exclusive_locks,
        token_shared_hits: d.token_shared_hits,
        copied_slots: d.copied_slots,
        copied_runs: d.copied_runs,
    }
}

fn upload_copies(u: UploadCopies) -> UploadCopySummary {
    UploadCopySummary {
        snapshot_bytes: u.snapshot_bytes,
        staged_bytes: u.staged_bytes,
        baseline_bytes: u.baseline_bytes,
        fresh_buffers: u.fresh_buffers,
        scan_ms: u.scan_ms,
        prepare_ms: u.prepare_ms,
        stage_ms: u.stage_ms,
    }
}

fn slow_frame(f: &SlowFrame) -> SlowFrameSummary {
    SlowFrameSummary {
        frame: f.frame,
        ms: f.ms,
        thread_ms: categories(&f.thread),
        guest_cpu_ms: f.guest_cpu_ms,
        unexplained_ms: f.unexplained_ms,
        other_threads_ms: categories(&f.other),
        gpu_waits_ms: f
            .waits
            .iter()
            .map(|(name, ms)| ((*name).to_string(), *ms))
            .collect(),
        submits: f.submits,
        lists_created: f.lists_created,
        lists_rebegun: f.lists_rebegun,
        va_table_builds: f.va_table_builds,
        va_table_repeat_gen_builds: f.va_table_repeat_gen_builds,
        shadow_mb_hashed: f.shadow_mb_hashed,
        descriptors: descriptor_scans(f.descriptors),
        uploads: upload_copies(f.uploads),
        upload_spare_bytes: f.upload_spare_bytes,
        hard_faults: f.hard_faults,
        present_thread_changed: f.thread_moved,
        context: f.context.clone(),
        readback_reason: f.readback.map(str::to_string),
        gpu: f.gpu.as_ref().map(frame_gpu),
    }
}

/// Result of a non-blocking, read-only [`FrameCostSummary::try_capture_read_only`] call.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FrameCostReadOnly {
    /// Slow-frame accounting (`NYXIA_SLOW_FRAME_MS`) is disabled.
    Disabled,
    /// Slow-frame accounting is enabled, but the session lock is currently held.
    Busy,
    /// Snapshot captured without harvesting GPU timestamps, submitting, printing, or mutating state.
    Ready(Box<FrameCostSummary>),
}

impl FrameCostSummary {
    pub(crate) fn from_snapshot(s: &Snapshot, snapshot: SummarySnapshot) -> Self {
        let diagnostics = CategoryMs(std::array::from_fn(|i| {
            if Category::ALL[i].is_diagnostic() {
                s.total[i] + s.other_total[i]
            } else {
                0.0
            }
        }));
        Self {
            snapshot,
            limit_ms: s.limit_ms,
            gpu_timing: s.gpu_timing,
            frames: s.frames,
            slow_frames: s.slow_frames,
            in_progress_ms: s.in_progress_ms,
            thread_total_ms: categories(&s.total),
            slow_frames_total_ms: categories(&s.slow_total),
            other_threads_total_ms: categories(&s.other_total),
            diagnostics_total_ms: categories(&diagnostics),
            gpu_dropped_spans: s.gpu_dropped_spans,
            readback: s
                .readback
                .iter()
                .map(|(reason, total)| {
                    (
                        (*reason).to_string(),
                        ReadbackSummary {
                            frames: total.frames,
                            ms: total.ms,
                        },
                    )
                })
                .collect(),
            hard_faults: s.hard_faults,
            slow_frames_hard_faults: s.slow_hard_faults,
            worst: s.worst.iter().map(slow_frame).collect(),
            descriptors: descriptor_scans(s.descriptors),
            uploads: upload_copies(s.uploads),
            va_table_builds: s.va_table_builds,
            va_table_repeat_gen_builds: s.va_table_repeat_gen_builds,
        }
    }

    /// The section for this session, or `None` when accounting is off.
    pub(crate) fn capture(snapshot: SummarySnapshot) -> Option<Self> {
        nyxia_d3d12::frame_cost::enabled()
            .then(|| Self::from_snapshot(&nyxia_d3d12::frame_cost::snapshot(), snapshot))
    }

    /// Non-blocking, read-only capture for live diagnostics (such as the debug channel).
    ///
    /// Skips GPU timestamp harvesting and OS fault sampling so the caller never submits,
    /// prints, mutates state, or waits on presentation/submission locks.
    pub(crate) fn try_capture_read_only(snapshot: SummarySnapshot) -> FrameCostReadOnly {
        if !nyxia_d3d12::frame_cost::enabled() {
            return FrameCostReadOnly::Disabled;
        }
        match nyxia_d3d12::frame_cost::try_snapshot_read_only() {
            Some(s) => FrameCostReadOnly::Ready(Box::new(Self::from_snapshot(&s, snapshot))),
            None => FrameCostReadOnly::Busy,
        }
    }
}

#[cfg(test)]
mod tests {
    use nyxia_d3d12::frame_cost::{Category, SlowFrame, Snapshot};

    use super::*;

    #[test]
    fn the_section_names_categories_and_keeps_diagnostics_apart() {
        let mut frame = SlowFrame {
            frame: 7,
            ms: 300.0,
            guest_cpu_ms: 100.0,
            unexplained_ms: 50.0,
            waits: vec![("reset", 90.0)],
            ..SlowFrame::default()
        };
        frame.thread[Category::GpuWait as usize] = 90.0;
        frame.thread[Category::DiagValidate as usize] = 60.0;
        let mut source = Snapshot {
            slow_frames: 1,
            worst: vec![frame],
            ..Snapshot::default()
        };
        source.total[Category::DiagValidate as usize] = 60.0;
        source.other_total[Category::DiagCapture as usize] = 5.0;
        source.total[Category::GpuWait as usize] = 90.0;
        source.descriptors.slots = 4096;
        source.descriptors.token_exclusive_locks = 3;
        source.descriptors.token_shared_hits = 42;
        source.descriptors.copied_slots = 64;
        source.descriptors.copied_runs = 2;
        source.uploads.staged_bytes = 4096;

        let summary = FrameCostSummary::from_snapshot(&source, SummarySnapshot::GpuFault);
        let worst = &summary.worst[0];
        assert_eq!(worst.thread_ms.len(), 2);
        assert_eq!(worst.thread_ms["gpu_wait"], 90.0);
        assert_eq!(worst.gpu_waits_ms["reset"], 90.0);
        let parts: f64 = worst.thread_ms.values().sum();
        assert_eq!(parts + worst.guest_cpu_ms + worst.unexplained_ms, worst.ms);
        assert_eq!(summary.descriptors.slots, 4096);
        assert_eq!(summary.descriptors.token_exclusive_locks, 3);
        assert_eq!(summary.descriptors.token_shared_hits, 42);
        assert_eq!(summary.descriptors.copied_slots, 64);
        assert_eq!(summary.descriptors.copied_runs, 2);
        assert_eq!(summary.uploads.staged_bytes, 4096);
        assert_eq!(summary.diagnostics_total_ms.len(), 2);
        assert_eq!(summary.diagnostics_total_ms["diag_capture"], 5.0);

        let json = serde_json::to_string(&summary).expect("serialize");
        assert!(json.contains("\"snapshot\":\"gpu_fault\""), "{json}");
        let back: FrameCostSummary = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, summary);
    }

    #[test]
    fn the_section_reports_all_present_breakdown_categories_and_preserves_the_sum() {
        let present_categories = [
            (Category::PresentLock, "present_lock", 11.0),
            (Category::PresentAcquire, "present_acquire", 1.0),
            (Category::PresentResize, "present_resize", 12.0),
            (Category::PresentOverlay, "present_overlay", 13.0),
            (Category::PresentRecord, "present_record", 14.0),
            (Category::PresentTimestamps, "present_timestamps", 15.0),
            (Category::VkPresent, "vk_present", 16.0),
            (Category::PresentSink, "present_sink", 17.0),
            (Category::PresentPacer, "present_pacer", 18.0),
            (Category::Present, "present", 3.0),
        ];
        let mut frame = SlowFrame {
            frame: 12,
            ms: 200.0,
            guest_cpu_ms: 50.0,
            unexplained_ms: 30.0,
            ..SlowFrame::default()
        };
        let mut source = Snapshot {
            slow_frames: 1,
            ..Snapshot::default()
        };
        for &(cat, _, ms) in &present_categories {
            frame.thread[cat as usize] = ms;
            source.total[cat as usize] = ms;
            source.slow_total[cat as usize] = ms;
        }
        source.worst.push(frame);

        let summary = FrameCostSummary::from_snapshot(&source, SummarySnapshot::Final);
        let worst = &summary.worst[0];
        for &(_, name, ms) in &present_categories {
            assert_eq!(worst.thread_ms.get(name), Some(&ms), "worst.{name}");
            assert_eq!(summary.thread_total_ms.get(name), Some(&ms), "total.{name}");
            assert_eq!(
                summary.slow_frames_total_ms.get(name),
                Some(&ms),
                "slow.{name}"
            );
        }
        let parts: f64 = worst.thread_ms.values().sum();
        assert_eq!(parts + worst.guest_cpu_ms + worst.unexplained_ms, worst.ms);

        let json = serde_json::to_string(&summary).expect("serialize");
        for &(_, name, _) in &present_categories {
            assert!(json.contains(&format!("\"{name}\":")), "{json}");
        }
        let back: FrameCostSummary = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, summary);
    }

    #[test]
    fn va_table_build_counts_round_trip_and_default_when_missing() {
        let frame = SlowFrame {
            frame: 4,
            ms: 120.0,
            va_table_builds: 5,
            va_table_repeat_gen_builds: 3,
            ..SlowFrame::default()
        };
        let source = Snapshot {
            slow_frames: 1,
            va_table_builds: 9,
            va_table_repeat_gen_builds: 4,
            worst: vec![frame],
            ..Snapshot::default()
        };
        let summary = FrameCostSummary::from_snapshot(&source, SummarySnapshot::Final);
        assert_eq!(summary.va_table_builds, 9);
        assert_eq!(summary.va_table_repeat_gen_builds, 4);
        assert_eq!(summary.worst[0].va_table_builds, 5);
        assert_eq!(summary.worst[0].va_table_repeat_gen_builds, 3);

        let json = serde_json::to_string(&summary).expect("serialize");
        let back: FrameCostSummary = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, summary);

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        let obj = old.as_object_mut().expect("root object");
        obj.remove("va_table_builds");
        obj.remove("va_table_repeat_gen_builds");
        let worst_obj = old["worst"][0].as_object_mut().expect("worst object");
        worst_obj.remove("va_table_builds");
        worst_obj.remove("va_table_repeat_gen_builds");
        let parsed: FrameCostSummary = serde_json::from_value(old).expect("parse old");
        assert_eq!(parsed.va_table_builds, 0);
        assert_eq!(parsed.va_table_repeat_gen_builds, 0);
        assert_eq!(parsed.worst[0].va_table_builds, 0);
        assert_eq!(parsed.worst[0].va_table_repeat_gen_builds, 0);
    }
}
