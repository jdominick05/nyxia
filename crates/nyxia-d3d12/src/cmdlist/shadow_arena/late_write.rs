//! Diagnostic-only submit-time recheck of indirect-VA task buffers that held no VA when Loop 3
//! scanned them at `Dispatch()` record time (`#1147`). Never changes admission.
//!
//! Each line also says how far behind the queues were (`#1157`); see `docs/learnings/testing.md`
//! for how to read those fields.

#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use gantry_host_api::BufferId;

use crate::resource::InflightSample;

/// Cap on queued probes, per arena and (as a lifetime total) per process.
pub(crate) const MAX_LATE_WRITE_PROBES: u32 = 24;
/// Submissions after which an unresolved probe is reported and dropped.
pub(crate) const LATE_WRITE_SUBMIT_LIMIT: u32 = 64;

static PENDING_PROBES: AtomicU32 = AtomicU32::new(0);
static CLAIMED_PROBES: AtomicU32 = AtomicU32::new(0);

/// Idle fast path for `ExecuteCommandLists`: one relaxed load.
#[inline]
pub(crate) fn late_write_probes_pending() -> bool {
    PENDING_PROBES.load(Ordering::Relaxed) != 0
}

/// Lowercase hex of the first 16 bytes of `bytes`.
pub(crate) fn head16_hex(bytes: &[u8]) -> String {
    bytes.iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// Number of non-zero bytes in `bytes`.
pub(crate) fn nonzero_bytes(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&b| b != 0).count()
}

/// Reader that produced the record-time bytes, and where it read them. Never a raw pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LateWriteSource {
    CpuShadow { id: BufferId, offset: u64 },
    GuestRam { va: u64 },
    InlineCpu { id: BufferId, offset: u64 },
    HostBuf { id: BufferId, offset: u64 },
}

impl LateWriteSource {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::CpuShadow { .. } => "cpu_shadow",
            Self::GuestRam { .. } => "guest_ram",
            Self::InlineCpu { .. } => "inline_cpu",
            Self::HostBuf { .. } => "host_buf",
        }
    }
}

/// One task-buffer range to scan again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LateWriteProbe {
    /// Identity of the recording command list; compared, never dereferenced.
    pub(crate) list_key: usize,
    pub(crate) source: LateWriteSource,
    pub(crate) scan_len: u64,
    pub(crate) stride: usize,
    pub(crate) field_offsets: Vec<usize>,
    /// Half-open range a task field must fall in to count as a candidate VA.
    pub(crate) va_range: (u64, u64),
}

impl LateWriteProbe {
    fn candidate_vas(&self, bytes: &[u8]) -> usize {
        let mut count = 0;
        for task in bytes.chunks_exact(self.stride.max(1)) {
            for &offset in &self.field_offsets {
                let field = offset
                    .checked_add(8)
                    .and_then(|end| task.get(offset..end))
                    .and_then(|field| <[u8; 8]>::try_from(field).ok());
                if let Some(field) = field {
                    let va = u64::from_le_bytes(field);
                    if va >= self.va_range.0 && va < self.va_range.1 {
                        count += 1;
                    }
                }
            }
        }
        count
    }
}

struct PendingProbe {
    probe: LateWriteProbe,
    submits_after: u32,
    owner_submitted: bool,
    zero_at_owner_submit: bool,
    at_record: InflightSample,
    at_owner_submit: Option<InflightSample>,
    /// Lowest ticket count seen from record up to and including the owner submit.
    min_inflight: Option<u64>,
}

fn count_text(count: Option<u64>) -> String {
    count.map_or_else(|| "unknown".to_owned(), |n| n.to_string())
}

/// Bounded per-arena probe queue.
#[derive(Default)]
pub(crate) struct LateWriteQueue {
    /// Leaf lock: never held across a read.
    pending: Mutex<Vec<PendingProbe>>,
    /// Serializes concurrent submissions so a drained probe is neither missed nor reported twice.
    /// Outermost: never acquired while holding a recording lock.
    recheck_gate: Mutex<()>,
    #[cfg(test)]
    forced: AtomicBool,
}

impl LateWriteQueue {
    fn pending(&self) -> MutexGuard<'_, Vec<PendingProbe>> {
        self.pending.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Whether a test enabled Loop 3 diagnostics without the process-wide environment flag.
    #[inline]
    pub(super) fn forced(&self) -> bool {
        #[cfg(test)]
        {
            self.forced.load(Ordering::Relaxed)
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    #[cfg(test)]
    pub(super) fn force_for_test(&self) {
        self.forced.store(true, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.pending().len()
    }

    /// Queue `probe` unless an equal one is pending (Loop 3 runs once per admission phase) or a
    /// cap is reached.
    pub(super) fn push(&self, probe: LateWriteProbe, at_record: InflightSample) {
        let mut pending = self.pending();
        if pending.len() >= MAX_LATE_WRITE_PROBES as usize
            || pending.iter().any(|p| p.probe == probe)
        {
            return;
        }
        if !self.forced()
            && CLAIMED_PROBES
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                    (n < MAX_LATE_WRITE_PROBES).then_some(n + 1)
                })
                .is_err()
        {
            return;
        }
        pending.push(PendingProbe {
            probe,
            submits_after: 0,
            owner_submitted: false,
            zero_at_owner_submit: false,
            at_record,
            at_owner_submit: None,
            min_inflight: at_record.tickets,
        });
        PENDING_PROBES.fetch_add(1, Ordering::Relaxed);
    }

    /// Account one submission of `batch` and return the lines of the probes it resolves.
    ///
    /// A probe is read only once its own list has been submitted (or at expiry), so unrelated
    /// submissions cannot consume it early.
    pub(super) fn recheck(
        &self,
        batch: &[usize],
        now: InflightSample,
        read: impl Fn(&LateWriteProbe) -> Option<Vec<u8>>,
    ) -> Vec<String> {
        let _gate = self.recheck_gate.lock().unwrap_or_else(|p| p.into_inner());
        let work = std::mem::take(&mut *self.pending());
        let mut keep = Vec::with_capacity(work.len());
        let mut lines = Vec::new();
        for mut entry in work {
            entry.submits_after += 1;
            let at_owner_submit = !entry.owner_submitted && batch.contains(&entry.probe.list_key);
            if !entry.owner_submitted {
                entry.min_inflight = match (entry.min_inflight, now.tickets) {
                    (Some(low), Some(tickets)) => Some(low.min(tickets)),
                    (low, tickets) => low.or(tickets),
                };
            }
            if at_owner_submit {
                entry.at_owner_submit = Some(now);
            }
            entry.owner_submitted |= at_owner_submit;
            let expired = entry.submits_after >= LATE_WRITE_SUBMIT_LIMIT;
            if !entry.owner_submitted && !expired {
                keep.push(entry);
                continue;
            }
            let bytes = read(&entry.probe);
            let valid_vas = bytes.as_deref().map_or(0, |b| entry.probe.candidate_vas(b));
            if at_owner_submit {
                entry.zero_at_owner_submit = bytes.is_some() && valid_vas == 0;
            }
            let kind = if valid_vas > 0 {
                "late_write"
            } else if !expired {
                keep.push(entry);
                continue;
            } else if bytes.is_some() {
                "still_zero"
            } else {
                "unreadable"
            };
            let bytes = bytes.unwrap_or_default();
            lines.push(format!(
                "[nyxia-rt-validate] loop3_diag kind={kind} src={} submits_after={} owner_submitted={} at_owner_submit={at_owner_submit} zero_at_owner_submit={} valid_vas={valid_vas} head16={} nz_bytes={} inflight_at_record={} inflight_at_owner_submit={} min_inflight={} cpu_pending_at_record={} cpu_pending_at_owner_submit={}",
                entry.probe.source.label(),
                entry.submits_after,
                entry.owner_submitted,
                entry.zero_at_owner_submit,
                head16_hex(&bytes),
                nonzero_bytes(&bytes),
                count_text(entry.at_record.tickets),
                entry
                    .at_owner_submit
                    .map_or_else(|| "na".to_owned(), |s| count_text(s.tickets)),
                count_text(entry.min_inflight),
                count_text(entry.at_record.cpu_pending),
                entry
                    .at_owner_submit
                    .map_or_else(|| "na".to_owned(), |s| count_text(s.cpu_pending)),
            ));
            PENDING_PROBES.fetch_sub(1, Ordering::Relaxed);
        }
        let mut pending = self.pending();
        keep.append(&mut pending);
        *pending = keep;
        lines
    }
}

impl Drop for LateWriteQueue {
    fn drop(&mut self) {
        let left = self.pending().len();
        PENDING_PROBES.fetch_sub(u32::try_from(left).unwrap_or(0), Ordering::Relaxed);
    }
}
