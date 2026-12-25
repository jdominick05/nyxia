use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

/// Recorded vs rejected/skipped counts for one `ExecuteIndirect` action kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ExecuteIndirectKindSummary {
    /// Number of `ExecuteIndirect` calls successfully recorded for this kind.
    pub(crate) recorded: u64,
    /// Number of `ExecuteIndirect` calls rejected or skipped as unsupported for this kind.
    pub(crate) rejected: u64,
}

impl ExecuteIndirectKindSummary {
    fn from_counts(counts: nyxia_d3d12::trace::ExecuteIndirectKindCounts) -> Self {
        Self {
            recorded: counts.recorded,
            rejected: counts.rejected,
        }
    }
}

/// Per-action-kind `ExecuteIndirect` telemetry counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ExecuteIndirectSummary {
    /// `Draw` indirect counts.
    pub(crate) draw: ExecuteIndirectKindSummary,
    /// `DrawIndexed` indirect counts.
    pub(crate) draw_indexed: ExecuteIndirectKindSummary,
    /// `Dispatch` indirect counts.
    pub(crate) dispatch: ExecuteIndirectKindSummary,
    /// `DispatchMesh` indirect counts.
    pub(crate) dispatch_mesh: ExecuteIndirectKindSummary,
    /// `DispatchRays` indirect counts.
    pub(crate) dispatch_rays: ExecuteIndirectKindSummary,
    /// Console extended indirect action counts.
    pub(crate) xbox_ext: ExecuteIndirectKindSummary,
    /// Calls rejected before an action kind could be decoded.
    pub(crate) unknown: ExecuteIndirectKindSummary,
}

impl ExecuteIndirectSummary {
    /// Construct a summary from an `ExecuteIndirectTelemetrySnapshot` (or delta snapshot).
    pub(crate) fn from_snapshot(
        snapshot: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
    ) -> Self {
        Self {
            draw: ExecuteIndirectKindSummary::from_counts(snapshot.draw),
            draw_indexed: ExecuteIndirectKindSummary::from_counts(snapshot.draw_indexed),
            dispatch: ExecuteIndirectKindSummary::from_counts(snapshot.dispatch),
            dispatch_mesh: ExecuteIndirectKindSummary::from_counts(snapshot.dispatch_mesh),
            dispatch_rays: ExecuteIndirectKindSummary::from_counts(snapshot.dispatch_rays),
            xbox_ext: ExecuteIndirectKindSummary::from_counts(snapshot.xbox_ext),
            unknown: ExecuteIndirectKindSummary::from_counts(snapshot.unknown),
        }
    }
}

/// Format a concise single-line `stderr` summary for `ExecuteIndirect` telemetry when at least
/// one recorded or rejected call occurred; returns `None` when all counters are zero.
pub(crate) fn format_execute_indirect_summary(
    snap: &nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
) -> Option<String> {
    use nyxia_d3d12::trace::ExecuteIndirectActionKind;

    let kinds = [
        (ExecuteIndirectActionKind::Draw, snap.draw),
        (ExecuteIndirectActionKind::DrawIndexed, snap.draw_indexed),
        (ExecuteIndirectActionKind::Dispatch, snap.dispatch),
        (ExecuteIndirectActionKind::DispatchMesh, snap.dispatch_mesh),
        (ExecuteIndirectActionKind::DispatchRays, snap.dispatch_rays),
        (ExecuteIndirectActionKind::XboxExt, snap.xbox_ext),
        (ExecuteIndirectActionKind::Unknown, snap.unknown),
    ];
    let total_recorded = kinds
        .iter()
        .fold(0u64, |acc, (_, counts)| acc.saturating_add(counts.recorded));
    let total_rejected = kinds
        .iter()
        .fold(0u64, |acc, (_, counts)| acc.saturating_add(counts.rejected));
    if total_recorded == 0 && total_rejected == 0 {
        return None;
    }
    let mut out = format!(
        "[nyxia-d3d12] execute_indirect_summary: total(recorded={total_recorded}, rejected={total_rejected})"
    );
    for (kind, counts) in kinds {
        if counts.recorded > 0 || counts.rejected > 0 {
            let _ = write!(
                out,
                " {}={}/{}",
                kind.as_str(),
                counts.recorded,
                counts.rejected
            );
        }
    }
    Some(out)
}
