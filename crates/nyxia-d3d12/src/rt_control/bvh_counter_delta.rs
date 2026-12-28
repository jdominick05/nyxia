//! Per-submit software BVH and `F_va` counter deltas (`NYXIA_RT_BVH_TELEMETRY=1`), attributed to
//! the instrumented shaders of the sampled batch.
//!
//! The counters are device-wide, so attribution comes from reading them after a batch has
//! completed: nothing is added to the recorded command lists, and ordering inside a batch is left
//! as the title recorded it. Sampling a batch makes its submit wait for completion, so only the
//! first [`SESSION_SAMPLE_BATCHES`] instrumented batches and the first
//! [`CAPTURE_SAMPLE_BATCHES`] after a frame capture starts are sampled. Batches with a traversal
//! shader and batches without one (address-rewritten builders, which only count missed reads)
//! each have their own allowance, so neither can use up the other's.

use std::fmt::Write as _;
use std::sync::{MutexGuard, PoisonError};

use super::bvh_telemetry::{
    BVH_TELEMETRY_COUNTER_COUNT, BvhTelemetryBuffer, BvhTelemetrySnapshot, FvaMissSample,
    live_bvh_telemetry_buffers,
};

/// Instrumented batches of each kind sampled from the start of a device.
pub(crate) const SESSION_SAMPLE_BATCHES: u32 = 16;
/// Instrumented batches of each kind sampled after a frame capture starts.
pub(crate) const CAPTURE_SAMPLE_BATCHES: u32 = 32;
/// Reads of a capture's baseline tried before its window is given up. Each can wait the whole
/// readback timeout, and readback ends for good after
/// [`MAX_TIMED_OUT_WAITS`](super::bvh_telemetry::MAX_TIMED_OUT_WAITS) of those, so this stays
/// below it.
pub(crate) const CAPTURE_BASELINE_ATTEMPTS: u32 = 3;
/// Most distinct shaders remembered per command list and per batch.
const MAX_TELEMETRY_SHADERS: usize = 16;

/// Names of the counter words, in [`BvhTelemetrySnapshot::to_words`] order.
const COUNTER_NAMES: [&str; BVH_TELEMETRY_COUNTER_COUNT] = [
    "box16_tests",
    "box32_tests",
    "tri_tests",
    "tri_hits",
    "box_hits",
    "invalid_nodes",
    "tri_bad_or_degenerate",
    "translate_invalid_nodes",
    "box_inverted_bounds",
    "box_hit_child_box",
    "box_hit_child_tri",
    "box_hit_child_instance",
    "box_hit_child_other",
    "box_nan_bounds",
    "box_ray_bad",
    "box_miss_slab",
    "fva_read_misses",
    "fva_wp_dropped_writes",
    "fva_write_misses",
    "fva_null_read_misses",
];

/// One telemetry-instrumented compute shader and how many dispatch calls used it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TelemetryShader {
    pub(crate) digest: Option<[u8; 32]>,
    /// Whether the shader runs software BVH traversal.
    pub(crate) bvh: bool,
    pub(crate) calls: u32,
}

/// Merge `shader` into a bounded per-list or per-batch set.
pub(crate) fn add_telemetry_shader(shaders: &mut Vec<TelemetryShader>, shader: TelemetryShader) {
    if let Some(seen) = shaders
        .iter_mut()
        .find(|s| s.digest == shader.digest && s.bvh == shader.bvh)
    {
        seen.calls = seen.calls.saturating_add(shader.calls);
    } else if shaders.len() < MAX_TELEMETRY_SHADERS {
        shaders.push(shader);
    }
}

/// Sampling position of one device's counters.
pub(super) struct CounterSampler {
    previous: BvhTelemetrySnapshot,
    /// Remaining samples, indexed by "the batch has a traversal shader".
    session_left: [u32; 2],
    capture_left: [u32; 2],
    /// Slots handed out whose batch has not been read yet.
    pending: u32,
    /// Instrumented batches submitted so far.
    batches: u64,
    /// Instrumented batches since the last sample that have no line of their own.
    unsampled: u64,
    /// Failed reads of the current capture's baseline while another is due at the next
    /// instrumented batch; 0 when none is.
    failed_baselines: u32,
}

impl Default for CounterSampler {
    fn default() -> Self {
        Self {
            previous: BvhTelemetrySnapshot::default(),
            session_left: [SESSION_SAMPLE_BATCHES; 2],
            capture_left: [0; 2],
            pending: 0,
            batches: 0,
            unsampled: 0,
            failed_baselines: 0,
        }
    }
}

/// Permission to sample one submitted batch. Dropping it without calling [`SampleSlot::sample`]
/// counts the batch as unsampled, whichever way the submit path was left.
#[must_use]
pub(crate) struct SampleSlot<'a> {
    buffer: &'a BvhTelemetryBuffer,
    pub(crate) phase: &'static str,
    pub(crate) batch: u64,
    read: bool,
}

impl Drop for SampleSlot<'_> {
    fn drop(&mut self) {
        if !self.read {
            let mut sampler = self.buffer.sampler();
            sampler.pending = sampler.pending.saturating_sub(1);
            sampler.unsampled += 1;
        }
    }
}

impl SampleSlot<'_> {
    /// Say that the batch could not be waited for; dropping the slot does the bookkeeping.
    pub(crate) fn abandon(self) -> String {
        format!(
            "[nyxia-rt-validate] bvh_counter_delta phase={} batch={} unread=batch_wait_failed",
            self.phase, self.batch
        )
    }

    /// Read the counters after the batch has completed and describe what changed since the
    /// previous sample.
    pub(crate) fn sample(mut self, shaders: &[TelemetryShader]) -> String {
        let Some(current) = self.buffer.readback() else {
            return self.abandon();
        };
        self.read = true;
        let mut sampler = self.buffer.sampler();
        sampler.pending = sampler.pending.saturating_sub(1);
        // Exact only when one shader could have produced the change: nothing unsampled or unread
        // beside this batch and no later batch submitted while it was being read.
        let exact = shaders.len() == 1
            && sampler.unsampled == 0
            && sampler.pending == 0
            && sampler.batches == self.batch;
        let line = format_counter_delta(
            self.phase,
            self.batch,
            sampler.unsampled,
            exact,
            shaders,
            &sampler.previous,
            &current,
        );
        sampler.previous = current;
        sampler.unsampled = 0;
        drop(sampler);
        if shaders.iter().any(|s| s.bvh) {
            with_lines(line, self.buffer.sample_rays(self.phase, self.batch))
        } else {
            line
        }
    }
}

/// `first` followed by `more`, one per line.
fn with_lines(first: String, more: Vec<String>) -> String {
    more.into_iter().fold(first, |mut text, line| {
        text.push('\n');
        text.push_str(&line);
        text
    })
}

impl BvhTelemetryBuffer {
    fn sampler(&self) -> MutexGuard<'_, CounterSampler> {
        self.sampler.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Slots not yet read or dropped, and batches without a line since the last sample.
    #[cfg(test)]
    pub(crate) fn sampler_backlog(&self) -> (u32, u64) {
        let sampler = self.sampler();
        (sampler.pending, sampler.unsampled)
    }

    /// Count one instrumented batch and say whether it is to be sampled. `traversal` says
    /// whether one of its shaders runs software BVH traversal.
    pub(crate) fn take_sample_slot(&self, traversal: bool) -> Option<SampleSlot<'_>> {
        if !self.has_allocated_host_resources() {
            return None;
        }
        // Taken while it is tried, so that only one submitting thread tries it.
        let failed = std::mem::take(&mut self.sampler().failed_baselines);
        if failed > 0 {
            let line = self
                .read_capture_baseline()
                .unwrap_or_else(|| self.note_failed_baseline(failed + 1));
            eprintln!("{line}");
        }
        let mut sampler = self.sampler();
        sampler.batches += 1;
        let kind = usize::from(traversal);
        let phase = if sampler.capture_left[kind] > 0 {
            sampler.capture_left[kind] -= 1;
            sampler.session_left[kind] = sampler.session_left[kind].saturating_sub(1);
            "capture"
        } else if sampler.session_left[kind] > 0 {
            sampler.session_left[kind] -= 1;
            "session"
        } else {
            sampler.unsampled += 1;
            return None;
        };
        sampler.pending += 1;
        Some(SampleSlot {
            buffer: self,
            phase,
            batch: sampler.batches,
            read: false,
        })
    }

    /// Open the capture sampling window from a baseline of everything counted so far. Without a
    /// baseline the window stays shut, and the following instrumented batches try again, up to
    /// [`CAPTURE_BASELINE_ATTEMPTS`] reads in all.
    pub(crate) fn begin_capture_sampling(&self) -> Option<String> {
        if !self.has_allocated_host_resources() {
            return None;
        }
        // A window still open from an earlier capture must not run on into this one.
        {
            let mut sampler = self.sampler();
            sampler.capture_left = [0; 2];
            sampler.failed_baselines = 0;
        }
        Some(
            self.read_capture_baseline()
                .unwrap_or_else(|| self.note_failed_baseline(1)),
        )
    }

    /// Record that read number `attempt` of a capture's baseline failed, and describe what
    /// happens next.
    fn note_failed_baseline(&self, attempt: u32) -> String {
        let line = format!(
            "[nyxia-rt-validate] bvh_counter_delta phase=capture_start unread=baseline_read_failed attempt={attempt}/{CAPTURE_BASELINE_ATTEMPTS}"
        );
        if attempt < CAPTURE_BASELINE_ATTEMPTS {
            self.sampler().failed_baselines = attempt;
            format!("{line} (retrying at the next instrumented batch)")
        } else {
            format!("{line} gave_up: this capture gets no counter window and no new rays")
        }
    }

    fn read_capture_baseline(&self) -> Option<String> {
        // The capture gets its own miss samples: the rings are emptied as they are read.
        let current = self.readback_and_rearm()?;
        let mut sampler = self.sampler();
        sampler.capture_left = [CAPTURE_SAMPLE_BATCHES; 2];
        sampler.failed_baselines = 0;
        let line = format_counter_delta(
            "capture_start",
            sampler.batches,
            sampler.unsampled,
            false,
            &[],
            &sampler.previous,
            &current,
        );
        sampler.previous = current;
        sampler.previous.fva_miss_sample_count = 0;
        sampler.unsampled = 0;
        let batch = sampler.batches;
        drop(sampler);
        // The capture gets its own rays too.
        Some(with_lines(line, self.rearm_rays_for_capture(batch)))
    }
}

/// Open the capture sampling window on every live device and print the baselines.
pub(crate) fn begin_bvh_counter_capture_window() {
    for buffer in live_bvh_telemetry_buffers() {
        if let Some(line) = buffer.begin_capture_sampling() {
            eprintln!("{line}");
        }
    }
}

fn format_miss_sample(sample: &FvaMissSample) -> String {
    // Near-null addresses are offsets from a null base; others are reduced to page offsets.
    let place = if sample.guest_va < 0x1_0000 {
        format!("null+0x{:x}", sample.guest_va)
    } else {
        format!("va_low12=0x{:03x}", sample.guest_va & 0xFFF)
    };
    format!(
        "{}:{}:{}:{place}:tag={:08x}:pso_hash={}:site={}",
        sample.path.name(),
        sample.kind_name(),
        sample.access_bytes,
        sample.shader_tag,
        super::bvh_telemetry::resolve_shader_tag(sample.shader_tag),
        sample.site
    )
}

/// One `bvh_counter_delta` line: the change of every counter between two snapshots, running box
/// totals, and miss samples the previous snapshot did not hold.
fn format_counter_delta(
    phase: &str,
    batch: u64,
    unsampled: u64,
    exact: bool,
    shaders: &[TelemetryShader],
    previous: &BvhTelemetrySnapshot,
    current: &BvhTelemetrySnapshot,
) -> String {
    let shaders = shaders
        .iter()
        .map(|s| {
            let hash = s.digest.map_or_else(
                || "unknown".to_string(),
                super::config::format_pso_hash_prefix,
            );
            let kind = if s.bvh { "bvh" } else { "non_bvh" };
            format!("{hash}:{kind}:{}", s.calls)
        })
        .collect::<Vec<_>>()
        .join(",");
    let mut line = format!(
        "[nyxia-rt-validate] bvh_counter_delta phase={phase} batch={batch} unsampled_batches={unsampled} exact={exact} shaders=[{shaders}]"
    );
    let (before, after) = (previous.to_words(), current.to_words());
    for (name, (before, after)) in COUNTER_NAMES.iter().zip(before.iter().zip(after)) {
        let _ = write!(line, " {name}={}", after.wrapping_sub(*before));
    }
    let _ = write!(
        line,
        " total_box_tests={} total_box_hits={}",
        u64::from(current.box16_tests) + u64::from(current.box32_tests),
        current.box_hits
    );
    let new_samples = current
        .fva_miss_samples_slice()
        .iter()
        .filter(|s| !previous.fva_miss_samples_slice().contains(s))
        .map(format_miss_sample)
        .collect::<Vec<_>>()
        .join(",");
    let _ = write!(line, " new_miss_samples=[{new_samples}]");
    let misses = current.fva_path_misses;
    let _ = write!(
        line,
        " path_misses_since_rearm=[dxil_read={},dxil_write={},fssm_read={},fssm_write={}]",
        misses.dxil_read, misses.dxil_write, misses.fssm_read, misses.fssm_write
    );
    line
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gantry_host_api::mock::MockHost;

    use super::*;
    use crate::rt_control::FVA_MISS_KIND_NONZERO_READ_MISS;

    fn shader(byte: u8, bvh: bool, calls: u32) -> TelemetryShader {
        TelemetryShader {
            digest: Some([byte; 32]),
            bvh,
            calls,
        }
    }

    #[test]
    fn delta_line_names_shaders_counter_changes_and_new_miss_samples() {
        let previous = BvhTelemetrySnapshot {
            box32_tests: 100,
            fva_all_read_misses: 7,
            ..BvhTelemetrySnapshot::default()
        };
        let mut current = BvhTelemetrySnapshot {
            box32_tests: 140,
            box_miss_slab: 40,
            fva_all_read_misses: 50,
            fva_null_read_misses: 3,
            fva_miss_sample_count: 2,
            ..BvhTelemetrySnapshot::default()
        };
        current.fva_miss_samples[0] = FvaMissSample {
            path: crate::rt_control::FvaSamplePath::Dxil,
            guest_va: 0x40,
            kind: FVA_MISS_KIND_NONZERO_READ_MISS,
            access_bytes: 4,
            site: 3,
            shader_tag: 0x0BAD_F00D,
        };
        current.fva_path_misses.fssm_read = 12;
        current.fva_miss_samples[1] = FvaMissSample {
            path: crate::rt_control::FvaSamplePath::Fssm,
            guest_va: 0x7_1234_5678,
            kind: FVA_MISS_KIND_NONZERO_READ_MISS,
            access_bytes: 8,
            site: 7,
            shader_tag: 0x0BAD_F00D,
        };
        let line = format_counter_delta(
            "capture",
            9,
            0,
            true,
            &[shader(0xAB, true, 2)],
            &previous,
            &current,
        );
        assert!(line.starts_with(
            "[nyxia-rt-validate] bvh_counter_delta phase=capture batch=9 unsampled_batches=0 exact=true shaders=[abababababababab:bvh:2] box16_tests=0 box32_tests=40 "
        ));
        assert!(line.contains(" box_miss_slab=40 fva_read_misses=43 "));
        assert!(line.contains(" fva_null_read_misses=3 total_box_tests=140 total_box_hits=0 "));
        assert!(line.ends_with(
            "new_miss_samples=[dxil:nonzero_read_miss:4:null+0x40:tag=0badf00d:pso_hash=unknown:site=3,fssm:nonzero_read_miss:8:va_low12=0x678:tag=0badf00d:pso_hash=unknown:site=7] path_misses_since_rearm=[dxil_read=0,dxil_write=0,fssm_read=12,fssm_write=0]"
        ), "{line}");
        assert!(!line.contains("12345678"), "no raw guest address");
    }

    #[test]
    fn sampling_is_bounded_and_reports_unsampled_batches() {
        let host = Arc::new(MockHost::new());
        let buffer = BvhTelemetryBuffer::new_isolated(host);
        assert!(buffer.take_sample_slot(true).is_none(), "nothing allocated");
        assert!(buffer.begin_capture_sampling().is_none());
        buffer.ensure_bda(true).expect("telemetry buffer");

        for _ in 0..SESSION_SAMPLE_BATCHES {
            let slot = buffer.take_sample_slot(true).expect("session window");
            assert_eq!(slot.phase, "session");
            let line = slot.sample(&[shader(1, true, 1)]);
            assert!(line.contains(" unsampled_batches=0 exact=true "), "{line}");
        }
        assert!(buffer.take_sample_slot(true).is_none());
        // Traversal batches leave the other allowance alone.
        let slot = buffer.take_sample_slot(false).expect("builder allowance");
        let line = slot.sample(&[shader(2, false, 1)]);
        assert!(line.contains(" unsampled_batches=1 exact=false "), "{line}");
        assert!(buffer.take_sample_slot(true).is_none());
        assert!(buffer.take_sample_slot(true).is_none());

        let baseline = buffer.begin_capture_sampling().expect("baseline");
        assert!(baseline.contains("phase=capture_start"));
        assert!(baseline.contains(" unsampled_batches=2 exact=false shaders=[] "));
        let slot = buffer.take_sample_slot(true).expect("capture window");
        assert_eq!(slot.phase, "capture");
        // Two shaders in one batch cannot be told apart.
        let line = slot.sample(&[shader(1, true, 1), shader(2, false, 3)]);
        assert!(
            line.contains(
                "exact=false shaders=[0101010101010101:bvh:1,0202020202020202:non_bvh:3]"
            )
        );
        for _ in 1..CAPTURE_SAMPLE_BATCHES {
            assert!(buffer.take_sample_slot(true).is_some());
        }
        assert!(buffer.take_sample_slot(true).is_none());
        assert!(buffer.take_sample_slot(false).is_some());
        buffer.destroy_after_quiesce();
    }

    #[test]
    fn a_dropped_slot_counts_as_unsampled_and_later_lines_are_exact_again() {
        let buffer = BvhTelemetryBuffer::new_isolated(Arc::new(MockHost::new()));
        buffer.ensure_bda(true).expect("telemetry buffer");
        drop(buffer.take_sample_slot(true).expect("slot"));
        assert_eq!(buffer.sampler_backlog(), (0, 1));
        let slot = buffer.take_sample_slot(true).expect("slot");
        let line = slot.sample(&[shader(1, true, 1)]);
        assert!(line.contains(" unsampled_batches=1 exact=false "), "{line}");
        let slot = buffer.take_sample_slot(true).expect("slot");
        let line = slot.sample(&[shader(1, true, 1)]);
        assert!(line.contains(" unsampled_batches=0 exact=true "), "{line}");
        buffer.destroy_after_quiesce();
    }

    #[test]
    fn shader_set_merges_calls_and_is_bounded() {
        let mut shaders = Vec::new();
        add_telemetry_shader(&mut shaders, shader(1, true, 1));
        add_telemetry_shader(&mut shaders, shader(1, true, 2));
        assert_eq!(shaders, vec![shader(1, true, 3)]);
        for byte in 2..40 {
            add_telemetry_shader(&mut shaders, shader(byte, false, 1));
        }
        assert_eq!(shaders.len(), MAX_TELEMETRY_SHADERS);
    }
}
