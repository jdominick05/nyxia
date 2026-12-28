use serde::{Deserialize, Serialize};

/// Per-stage counter triple (`graphics`, `mesh`, `compute`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PsoStageCountsSummary {
    pub(crate) graphics: u64,
    pub(crate) mesh: u64,
    pub(crate) compute: u64,
}

impl PsoStageCountsSummary {
    pub(crate) const fn from_counts(c: nyxia_d3d12::StageCounts) -> Self {
        Self {
            graphics: c.graphics,
            mesh: c.mesh,
            compute: c.compute,
        }
    }
}

/// Lead-time percentile summary in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct LeadTimePercentilesSummary {
    pub(crate) count: u64,
    pub(crate) min: f64,
    pub(crate) p50: f64,
    pub(crate) p95: f64,
    pub(crate) max: f64,
}

impl LeadTimePercentilesSummary {
    pub(crate) const fn from_percentiles(p: nyxia_d3d12::LeadTimePercentilesMs) -> Self {
        Self {
            count: p.count,
            min: p.min,
            p50: p.p50,
            p95: p.p95,
            max: p.max,
        }
    }
}

/// Snapshot of the demand-aware heavy-shader concurrency and memory-reservation gate (#1099).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HeavyGateSummary {
    pub(crate) heavy_bytecode_threshold_bytes: u64,
    pub(crate) heavy_max_inflight: usize,
    pub(crate) reserved_peak_bytes: u64,
    pub(crate) speculative_memory_deferrals: u64,
    pub(crate) speculative_heavy_deferrals: u64,
    pub(crate) speculative_demand_yields: u64,
    pub(crate) demand_heavy_compiles: u64,
    #[serde(default)]
    pub(crate) journal_cold_miss_fallbacks: u64,
    #[serde(default)]
    pub(crate) warm_journal_heavy_parallel_hits: u64,
}

impl HeavyGateSummary {
    pub(crate) const fn from_snapshot(s: nyxia_d3d12::HeavyGateSnapshot) -> Self {
        Self {
            heavy_bytecode_threshold_bytes: s.heavy_bytecode_threshold_bytes,
            heavy_max_inflight: s.heavy_max_inflight,
            reserved_peak_bytes: s.reserved_peak_bytes,
            speculative_memory_deferrals: s.speculative_memory_deferrals,
            speculative_heavy_deferrals: s.speculative_heavy_deferrals,
            speculative_demand_yields: s.speculative_demand_yields,
            demand_heavy_compiles: s.demand_heavy_compiles,
            journal_cold_miss_fallbacks: s.journal_cold_miss_fallbacks,
            warm_journal_heavy_parallel_hits: s.warm_journal_heavy_parallel_hits,
        }
    }
}

/// Privacy-safe record for one slow first-bound PSO in `pso_lead_time.top_slow_first_binds`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SlowFirstBindSummary {
    pub(crate) stage: String,
    pub(crate) key_prefix: String,
    pub(crate) create_seq: u64,
    pub(crate) first_bind_seq: u64,
    pub(crate) raw_bytecode_bytes: u32,
    pub(crate) spirv_words: u32,
    pub(crate) translate_us: u64,
    pub(crate) driver_compile_us: u64,
    pub(crate) wall_lead_us: u64,
    pub(crate) stall_adjusted_lead_us: u64,
    pub(crate) blocked_guest: bool,
    pub(crate) guest_wait_us: u64,
    pub(crate) materialize_kind: String,
}

impl SlowFirstBindSummary {
    pub(crate) fn from_record(r: &nyxia_d3d12::FirstBindRecord) -> Self {
        Self {
            stage: r.stage.as_str().to_string(),
            key_prefix: r.key_prefix.clone(),
            create_seq: r.create_seq,
            first_bind_seq: r.first_bind_seq,
            raw_bytecode_bytes: r.raw_bytecode_bytes,
            spirv_words: r.spirv_words,
            translate_us: r.translate_us,
            driver_compile_us: r.driver_compile_us,
            wall_lead_us: r.wall_lead_us,
            stall_adjusted_lead_us: r.stall_adjusted_lead_us,
            blocked_guest: r.blocked_guest,
            guest_wait_us: r.guest_wait_us,
            materialize_kind: r.materialize_kind.as_str().to_string(),
        }
    }
}

/// Privacy-safe creation-to-first-bind PSO lead-time and heavy-gate summary (`#1099`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct PsoLeadTimeSummary {
    pub(crate) created_by_stage: PsoStageCountsSummary,
    pub(crate) created_heavy_by_stage: PsoStageCountsSummary,
    pub(crate) first_bound_by_stage: PsoStageCountsSummary,
    pub(crate) first_bound_heavy_by_stage: PsoStageCountsSummary,
    pub(crate) blocked_guest_count: u64,
    pub(crate) blocked_guest_heavy_count: u64,
    pub(crate) blocked_guest_us_total: u64,
    pub(crate) prewarm_ready_hits: u64,
    pub(crate) demand_wall_lead_ms: LeadTimePercentilesSummary,
    pub(crate) demand_adj_lead_ms: LeadTimePercentilesSummary,
    pub(crate) slow_demand_wall_lead_ms: LeadTimePercentilesSummary,
    pub(crate) slow_demand_adj_lead_ms: LeadTimePercentilesSummary,
    pub(crate) heavy_gate: HeavyGateSummary,
    pub(crate) slow_demand_journal_flushes: u64,
    pub(crate) top_slow_first_binds: Vec<SlowFirstBindSummary>,
}

impl PsoLeadTimeSummary {
    pub(crate) fn from_snapshot(snap: &nyxia_d3d12::PsoLeadTimeSnapshot) -> Self {
        Self {
            created_by_stage: PsoStageCountsSummary::from_counts(snap.created_by_stage),
            created_heavy_by_stage: PsoStageCountsSummary::from_counts(snap.created_heavy_by_stage),
            first_bound_by_stage: PsoStageCountsSummary::from_counts(snap.first_bound_by_stage),
            first_bound_heavy_by_stage: PsoStageCountsSummary::from_counts(
                snap.first_bound_heavy_by_stage,
            ),
            blocked_guest_count: snap.blocked_guest_count,
            blocked_guest_heavy_count: snap.blocked_guest_heavy_count,
            blocked_guest_us_total: snap.blocked_guest_us_total,
            prewarm_ready_hits: snap.prewarm_ready_hits,
            demand_wall_lead_ms: LeadTimePercentilesSummary::from_percentiles(
                snap.demand_wall_lead_ms,
            ),
            demand_adj_lead_ms: LeadTimePercentilesSummary::from_percentiles(
                snap.demand_adj_lead_ms,
            ),
            slow_demand_wall_lead_ms: LeadTimePercentilesSummary::from_percentiles(
                snap.slow_demand_wall_lead_ms,
            ),
            slow_demand_adj_lead_ms: LeadTimePercentilesSummary::from_percentiles(
                snap.slow_demand_adj_lead_ms,
            ),
            heavy_gate: HeavyGateSummary::from_snapshot(snap.heavy_gate),
            slow_demand_journal_flushes: snap.slow_demand_journal_flushes,
            top_slow_first_binds: snap
                .top_slow_first_binds
                .iter()
                .map(SlowFirstBindSummary::from_record)
                .collect(),
        }
    }
}
