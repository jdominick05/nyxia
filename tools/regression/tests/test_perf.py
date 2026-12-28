"""Deterministic offline unit tests for tools/regression/perf.py."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

from regression.contracts import (
    SCHEMA_VERSION,
    CaptureBundle,
    CheckResult,
    ComparisonReport,
    Verdict,
    combine_verdicts,
)
from regression.fixtures import make_synthetic_summary
from regression.perf import (
    classify_regime,
    evaluate,
    evaluate_multi_sample,
    extract_metrics,
)

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _make_warm_summary(**overrides: Any) -> dict[str, Any]:
    """Build a clean, bounded, fully-warm synthetic summary.json v1 dict."""
    base = make_synthetic_summary(
        elapsed_ms=240_000,
        frames_presented=2400,
        gpu_milestones={
            "draw_calls": 45_000,
            "compute_dispatches": 12_000,
            "pso_demand_compile_count": 17,
            "pso_demand_compile_us_total": 1_967_300,
            "pso_demand_compile_us_max": 450_000,
            "pso_prewarm_enqueued": 1603,
            "pso_prewarm_completed": 1601,
            "pso_prewarm_dropped": 0,
            "pso_prewarm_failed": 0,
            "pso_prewarm_worker_count": 4,
            "host_create_us_demand_graphics": 400_000,
            "host_create_us_demand_mesh": 0,
            "host_create_us_demand_compute": 1_500_000,
            "host_create_us_prewarm_graphics": 2_000_000,
            "host_create_us_prewarm_mesh": 0,
            "host_create_us_prewarm_compute": 8_000_000,
            "pso_materialized_demand_graphics": 5,
            "pso_materialized_demand_mesh": 0,
            "pso_materialized_demand_compute": 12,
            "pso_materialized_prewarm_graphics": 900,
            "pso_materialized_prewarm_mesh": 0,
            "pso_materialized_prewarm_compute": 701,
            "diag_shadow_slabs_created": 60,
            "diag_shadow_bytes_allocated": int(3.3 * _GIB),
        },
        host_resources={
            "peak_texture_estimated_bytes": int(13.8 * _GIB),
            "peak_buffer_bytes": int(10.0 * _GIB),
        },
        resource_memory_profile={
            "buffers_peak_bytes": int(6.0 * _GIB),
            "textures_peak_bytes": int(8.0 * _GIB),
        },
    )
    extra: dict[str, Any] = {
        "pipeline_cache": {
            "status": "accepted",
            "load_outcome": "loaded",
            "supplied_bytes": 64 * _MIB,
            "post_init_bytes": 64 * _MIB,
            "empty_baseline_bytes": 64,
            "driver_retained_data": True,
            "replaced_with_empty": False,
        },
        "shader_cache": {
            "load_outcome": "loaded",
            "loaded_compiled": 1500,
            "hits": 1960,
            "misses": 40,
        },
        "vk_pipeline_feedback": {
            "feedback_cache_hit_graphics": 990,
            "feedback_cache_miss_graphics": 6,
            "feedback_cache_hit_mesh": 0,
            "feedback_cache_miss_mesh": 0,
            "feedback_cache_hit_compute": 600,
            "feedback_cache_miss_compute": 4,
            "vk_create_peak_in_flight_total": 4,
            "vk_create_peak_in_flight_graphics": 3,
            "vk_create_peak_in_flight_mesh": 0,
            "vk_create_peak_in_flight_compute": 2,
            "vk_create_overlapping_calls_total": 195,
            "vk_create_overlapping_calls_compute": 80,
        },
        "time_to_first_3d": {
            "startup_barrier_end_ms": 2_000,
            "first_presented_frame_ms": 3_500,
            "first_frame_with_draws_or_dispatches_ms": 4_600,
            "first_nonblack_frame_ms": 230_000,
            "startup_to_first_3d_ms": 2_600,
            "first_nonblack_frame_host_commit_bytes": 28 * _GIB,
        },
        "phase_timers": {
            "d3d12": {
                "spvcache_load": {"count": 1, "total_us": 850_000, "max_us": 850_000},
                "vk_pipeline_cache_init": {"count": 1, "total_us": 1_040_000, "max_us": 1_040_000},
                "guest_pso_create": {"count": 1600, "total_us": 5_000_000, "max_us": 250_000},
                "queue_submit": {"count": 4800, "total_us": 5_200_000, "max_us": 40_000},
            }
        },
        "frame_time_stats": {
            "warmup_frames": 60,
            "streaming": {"count": 60, "p50_ms": 33.34, "p95_ms": 120.0, "p99_ms": 400.0, "max_ms": 900.0},
            "steady_state": {"count": 2340, "p50_ms": 33.40, "p95_ms": 138.0, "p99_ms": 660.0, "max_ms": 58_000.0},
            "peak_host_commit_bytes": 28 * _GIB,
        },
        "pso_lead_time": {
            "blocked_guest_count": 8,
            "blocked_guest_heavy_count": 1,
            "blocked_guest_us_total": 1_898_400,
            "prewarm_ready_hits": 1509,
            "heavy_gate": {
                "heavy_bytecode_threshold_bytes": 65536,
                "heavy_max_inflight": 2,
                "reserved_peak_bytes": 512 * _MIB,
                "speculative_memory_deferrals": 0,
                "speculative_heavy_deferrals": 3,
                "speculative_demand_yields": 0,
                "demand_heavy_compiles": 5,
                "warm_journal_heavy_parallel_hits": 247,
                "journal_cold_miss_fallbacks": 0,
            },
        },
        "vram_residency": {
            "inline_textures": {
                "created": 40_000,
                "cache_hits": 95_000,
                "cache_misses": 5_000,
                "live_count": 20_000,
                "live_estimated_bytes": 4 * _GIB,
                "peak_live_count": 21_000,
                "peak_live_estimated_bytes": int(4.2 * _GIB),
                "evicted_count": 19_000,
                "budget_bytes": 6 * _GIB,
                "max_entries": 32_000,
            },
            "buffer_residency": {
                "imported_host_buffers_live_bytes": 2 * _GIB,
                "allocated_buffers_live_bytes": 3 * _GIB,
            },
        },
        "rebar_allocator": {
            "enabled": False,
            "budget_bytes": 0,
            "attempts": 0,
            "allocs": 0,
            "peak_bytes": 0,
            "fallbacks_budget": 0,
            "fallbacks_headroom": 0,
            "fallbacks_va_ceiling": 0,
            "fallbacks_small": 0,
            "fallbacks_driver": 0,
        },
        "rebar_d3d12": {
            "uma_direct_hits": 0,
            "placed_alias_hits": 0,
            "shadow_bypasses": 0,
        },
    }
    merged = _deep_merge(base, extra)
    return _deep_merge(merged, overrides)


def _make_bundle(
    bundle_id: str,
    summary: dict[str, Any] | None,
    *,
    run_meta: dict[str, Any] | None = None,
    build_profile: str = "release",
) -> CaptureBundle:
    meta = (
        {
            "word_budget": "750k",
            "workload_class": "step_750k",
            "build_profile": build_profile,
            "hardware_tier": "discrete_tier_a",
            "platform": {"os": "unknown", "arch": "x86_64", "gpu_runtime": "vulkan_1_3"},
        }
        if run_meta is None
        else run_meta
    )
    return CaptureBundle(
        schema_version=SCHEMA_VERSION,
        bundle_id=bundle_id,
        source_kind="synthetic",
        capture_dir=None,
        capture_dir_label=bundle_id,
        build_profile=build_profile,
        platform={"os": "unknown", "arch": "x86_64", "gpu_runtime": "vulkan_1_3"},
        summary=summary,
        run_meta=meta,
    )


def _by_id(checks: list[CheckResult]) -> dict[str, CheckResult]:
    return {c.id: c for c in checks}


class TestPerfRegression(unittest.TestCase):
    def test_clean_warm_baseline_vs_candidate_passes(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        cand = _make_bundle(
            "cand",
            _make_warm_summary(
                frame_time_stats={"steady_state": {"p50_ms": 33.42, "p95_ms": 140.0, "p99_ms": 700.0}}
            ),
        )
        checks = evaluate(cand, base)
        self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.PASS.value)
        for check in checks:
            self.assertEqual(check.domain, "perf")

    def test_pass4_heavy_gate_regression_fails_immediately(self) -> None:
        base = _make_bundle("base-p5", _make_warm_summary())
        pass4 = _make_bundle(
            "cand-p4",
            _make_warm_summary(
                gpu_milestones={
                    "pso_demand_compile_count": 136,
                    "pso_demand_compile_us_total": 602_265_000,
                    "pso_prewarm_enqueued": 1534,
                    "pso_prewarm_completed": 1471,
                },
                vk_pipeline_feedback={"vk_create_peak_in_flight_total": 3},
                frame_time_stats={"steady_state": {"max_ms": 326_933.0}},
                pso_lead_time={
                    "blocked_guest_count": 85,
                    "blocked_guest_heavy_count": 68,
                    "blocked_guest_us_total": 306_923_800,
                    "prewarm_ready_hits": 1415,
                    "heavy_gate": {
                        "speculative_memory_deferrals": 2801,
                        "speculative_heavy_deferrals": 2418,
                        "speculative_demand_yields": 5,
                        "demand_heavy_compiles": 73,
                        "warm_journal_heavy_parallel_hits": 0,
                        "journal_cold_miss_fallbacks": 0,
                    },
                },
            ),
        )
        checks = evaluate(pass4, base)
        idx = _by_id(checks)
        self.assertEqual(idx["perf.heavy_gate.warm_deferrals"].verdict, Verdict.FAIL.value)
        self.assertEqual(idx["perf.heavy_gate.demand_heavy_compiles"].verdict, Verdict.FAIL.value)
        self.assertEqual(idx["perf.pso.blocked_guest_heavy_count"].verdict, Verdict.FAIL.value)
        self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.FAIL.value)

    def test_pass5_6_heavy_gate_fix_passes(self) -> None:
        base = _make_bundle(
            "base-p5",
            _make_warm_summary(
                pso_lead_time={
                    "blocked_guest_count": 42,
                    "blocked_guest_heavy_count": 5,
                    "blocked_guest_us_total": 64_719_100,
                    "prewarm_ready_hits": 1511,
                    "heavy_gate": {
                        "speculative_memory_deferrals": 0,
                        "speculative_heavy_deferrals": 3,
                        "demand_heavy_compiles": 9,
                        "warm_journal_heavy_parallel_hits": 242,
                        "journal_cold_miss_fallbacks": 0,
                    },
                },
            ),
        )
        pass6 = _make_bundle(
            "cand-p6",
            _make_warm_summary(
                pso_lead_time={
                    "blocked_guest_count": 8,
                    "blocked_guest_heavy_count": 1,
                    "blocked_guest_us_total": 1_898_400,
                    "prewarm_ready_hits": 1509,
                    "heavy_gate": {
                        "speculative_memory_deferrals": 0,
                        "speculative_heavy_deferrals": 3,
                        "demand_heavy_compiles": 5,
                        "warm_journal_heavy_parallel_hits": 247,
                        "journal_cold_miss_fallbacks": 0,
                    },
                },
                vk_pipeline_feedback={"vk_create_peak_in_flight_total": 4},
            ),
        )
        checks = evaluate(pass6, base)
        self.assertEqual(combine_verdicts(c.verdict for c in checks), Verdict.PASS.value)

    def test_regime_classification_and_cold_vs_warm_inconclusive(self) -> None:
        cold = _make_bundle(
            "cold",
            _make_warm_summary(
                pipeline_cache={
                    "load_outcome": "missing",
                    "supplied_bytes": 0,
                    "driver_retained_data": False,
                },
                shader_cache={"loaded_compiled": 0, "hits": 10, "misses": 190},
                vk_pipeline_feedback={
                    "feedback_cache_hit_graphics": 5,
                    "feedback_cache_miss_graphics": 195,
                    "feedback_cache_hit_compute": 0,
                    "feedback_cache_miss_compute": 0,
                },
            ),
        )
        partial = _make_bundle(
            "partial",
            _make_warm_summary(
                shader_cache={"loaded_compiled": 0, "hits": 160, "misses": 40},
                pipeline_cache={"load_outcome": "loaded", "supplied_bytes": 32 * _MIB, "driver_retained_data": True},
            ),
        )
        warm = _make_bundle("warm", _make_warm_summary())

        self.assertEqual(classify_regime(cold)["cache_regime"], "cold")
        self.assertEqual(classify_regime(partial)["cache_regime"], "partially_warm")
        self.assertEqual(classify_regime(warm)["cache_regime"], "fully_warm")

        checks = evaluate(cold, warm)
        idx = _by_id(checks)
        self.assertEqual(idx["perf.regime.compatibility"].verdict, Verdict.INCONCLUSIVE.value)
        self.assertNotIn(Verdict.FAIL.value, [c.verdict for c in checks])

    def test_rebar_and_word_budget_mismatch_inconclusive(self) -> None:
        base = _make_bundle("base-r0", _make_warm_summary(rebar_allocator={"enabled": False}))
        cand_r1 = _make_bundle("cand-r1", _make_warm_summary(rebar_allocator={"enabled": True}))
        checks_r = evaluate(cand_r1, base)
        self.assertEqual(_by_id(checks_r)["perf.regime.compatibility"].verdict, Verdict.INCONCLUSIVE.value)
        self.assertNotIn(Verdict.FAIL.value, [c.verdict for c in checks_r])

        # Missing rebar_allocator (unknown) vs explicit enabled=False -> INCONCLUSIVE.
        s_no_rebar = _make_warm_summary()
        s_no_rebar.pop("rebar_allocator", None)
        cand_unknown_r = _make_bundle("cand-ru", s_no_rebar)
        self.assertEqual(
            _by_id(evaluate(cand_unknown_r, base))["perf.regime.compatibility"].verdict,
            Verdict.INCONCLUSIVE.value,
        )

        # word_budget mismatch -> INCONCLUSIVE.
        cand_300k = _make_bundle(
            "cand-300k",
            _make_warm_summary(),
            run_meta={
                "word_budget": "300k",
                "workload_class": "step_300k",
                "build_profile": "release",
                "hardware_tier": "discrete_tier_a",
            },
        )
        checks_wb = evaluate(cand_300k, base)
        self.assertEqual(_by_id(checks_wb)["perf.regime.compatibility"].verdict, Verdict.INCONCLUSIVE.value)
        self.assertNotIn(Verdict.FAIL.value, [c.verdict for c in checks_wb])

    def test_workload_integrity_rejects_stalled_menu_loop(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        stalled_summary = _make_warm_summary(
            frames_presented=15_000,
            shader_cache={"loaded_compiled": 0, "hits": 0, "misses": 0},
            pipeline_cache={"load_outcome": "loaded", "supplied_bytes": 64 * _MIB, "driver_retained_data": True},
            frame_time_stats={"peak_host_commit_bytes": 17 * _GIB},
            vram_residency={
                "inline_textures": {
                    "created": 469,
                    "live_count": 469,
                    "live_estimated_bytes": 102 * _MIB,
                }
            },
        )
        # Keep cache_regime aligned so the workload integrity gate is exercised directly.
        stalled = _make_bundle("stalled", stalled_summary)
        base_partial = _make_bundle(
            "base-p",
            _make_warm_summary(shader_cache={"loaded_compiled": 0, "hits": 160, "misses": 40}),
        )
        checks = evaluate(stalled, base_partial)
        idx = _by_id(checks)
        self.assertEqual(idx["perf.workload.integrity"].verdict, Verdict.INCONCLUSIVE.value)
        self.assertNotIn(Verdict.FAIL.value, [c.verdict for c in checks])
        self.assertNotIn("perf.memory.effective_peak_host_commit_bytes", idx)

        # Also test inline_textures collapse against a full-3D baseline (> 10000 live).
        collapse_summary = _make_warm_summary(
            vram_residency={
                "inline_textures": {
                    "created": 469,
                    "live_count": 469,
                    "live_estimated_bytes": 102 * _MIB,
                }
            }
        )
        checks2 = evaluate(_make_bundle("collapse", collapse_summary), base)
        self.assertEqual(_by_id(checks2)["perf.workload.integrity"].verdict, Verdict.INCONCLUSIVE.value)

    def test_noisy_class_c_p99_warns_single_fails_n3(self) -> None:
        baselines = [
            _make_bundle(f"b{i}", _make_warm_summary(frame_time_stats={"steady_state": {"p99_ms": 600.0 + i * 20.0}}))
            for i in range(3)
        ]
        spiky_single = _make_bundle(
            "c0",
            _make_warm_summary(frame_time_stats={"steady_state": {"p99_ms": 2200.0}}),
        )
        single_idx = _by_id(evaluate(spiky_single, baselines[0]))
        self.assertEqual(single_idx["perf.frametime.steady_state_p99_ms"].verdict, Verdict.WARN.value)

        spiky_three = [
            _make_bundle(
                f"c{i}",
                _make_warm_summary(frame_time_stats={"steady_state": {"p99_ms": val}}),
            )
            for i, val in enumerate((2100.0, 2250.0, 2400.0))
        ]
        multi_idx = _by_id(evaluate_multi_sample(spiky_three, baselines))
        self.assertEqual(multi_idx["perf.frametime.steady_state_p99_ms"].verdict, Verdict.FAIL.value)

        # Two samples still insufficient for Class C FAIL.
        two_idx = _by_id(evaluate_multi_sample(spiky_three[:2], baselines))
        self.assertEqual(two_idx["perf.frametime.steady_state_p99_ms"].verdict, Verdict.WARN.value)

    def test_inline_textures_unbounded_and_bounded_regression(self) -> None:
        # Unbounded with high live_count and zero evictions -> WARN.
        unbounded_base = _make_bundle(
            "ub-base",
            _make_warm_summary(
                vram_residency={
                    "inline_textures": {
                        "budget_bytes": 0,
                        "max_entries": 0,
                        "live_count": 39_000,
                        "live_estimated_bytes": int(4.4 * _GIB),
                        "peak_live_estimated_bytes": int(4.4 * _GIB),
                        "evicted_count": 0,
                    }
                }
            ),
        )
        idx_warn = _by_id(evaluate(unbounded_base, unbounded_base))
        self.assertEqual(idx_warn["perf.memory.inline_textures_unbounded"].verdict, Verdict.WARN.value)

        # Unbounded growth past fail threshold (+1.2 GiB > +768 MiB / +15%) -> FAIL.
        unbounded_grown = _make_bundle(
            "ub-grown",
            _make_warm_summary(
                vram_residency={
                    "inline_textures": {
                        "budget_bytes": 0,
                        "max_entries": 0,
                        "live_count": 43_000,
                        "live_estimated_bytes": int(5.6 * _GIB),
                        "peak_live_estimated_bytes": int(5.6 * _GIB),
                        "evicted_count": 0,
                    }
                }
            ),
        )
        idx_grow = _by_id(evaluate(unbounded_grown, unbounded_base))
        self.assertEqual(idx_grow["perf.memory.inline_textures_unbounded"].verdict, Verdict.FAIL.value)

        # Bounded baseline regressing to unbounded (budget_bytes=0) -> FAIL.
        bounded_base = _make_bundle("bd-base", _make_warm_summary())
        idx_reg = _by_id(evaluate(unbounded_base, bounded_base))
        self.assertEqual(idx_reg["perf.memory.inline_textures_unbounded"].verdict, Verdict.FAIL.value)

        # Bounded candidate exceeding budget * 1.15 -> FAIL.
        over_budget = _make_bundle(
            "over-bd",
            _make_warm_summary(
                vram_residency={
                    "inline_textures": {
                        "budget_bytes": 4 * _GIB,
                        "live_estimated_bytes": int(4.8 * _GIB),
                        "peak_live_estimated_bytes": int(4.8 * _GIB),
                    }
                }
            ),
        )
        idx_over = _by_id(evaluate(over_budget, bounded_base))
        self.assertEqual(idx_over["perf.memory.inline_textures_unbounded"].verdict, Verdict.FAIL.value)

    def test_effective_peak_host_commit_catches_sampling_blind_spot(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        clipped = _make_bundle(
            "clipped",
            _make_warm_summary(
                frame_time_stats={"peak_host_commit_bytes": 28 * _GIB},
                time_to_first_3d={"first_nonblack_frame_host_commit_bytes": 34 * _GIB},
            ),
        )
        metrics = extract_metrics(clipped)
        self.assertEqual(metrics["effective_peak_host_commit_bytes"], 34 * _GIB)
        self.assertTrue(metrics["host_commit_sampling_clipped"])

        idx = _by_id(evaluate(clipped, base))
        check = idx["perf.memory.effective_peak_host_commit_bytes"]
        self.assertEqual(check.verdict, Verdict.FAIL.value)
        self.assertEqual(check.metric.value, float(34 * _GIB))
        self.assertTrue(any("blind spot" in n for n in check.details["notices"]))

        # When OS peak is available, prefer it over both sampled and 1st-nonblack.
        os_peak = _make_bundle(
            "os-peak",
            _make_warm_summary(
                process_memory={"peak_host_commit_bytes_os": 36 * _GIB, "working_set_bytes": 20 * _GIB}
            ),
        )
        self.assertEqual(extract_metrics(os_peak)["effective_peak_host_commit_bytes"], 36 * _GIB)
        self.assertEqual(extract_metrics(os_peak)["working_set_bytes"], 20 * _GIB)

    def test_warm_cache_retention_failure_fails(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        bad_pc = _make_bundle(
            "bad-pc",
            _make_warm_summary(
                pipeline_cache={
                    "status": "rejected",
                    "load_outcome": "loaded",
                    "supplied_bytes": 64 * _MIB,
                    "driver_retained_data": False,
                }
            ),
        )
        # Regime is partially_warm because driver_retained_data is False, so compare against self or warm check.
        idx = _by_id(evaluate(bad_pc, None))
        self.assertEqual(idx["perf.cache.driver_retained_data"].verdict, Verdict.FAIL.value)
        # Comparing against fully_warm base yields INCONCLUSIVE due to regime mismatch (no false timing FAIL).
        self.assertEqual(_by_id(evaluate(bad_pc, base))["perf.regime.compatibility"].verdict, Verdict.INCONCLUSIVE.value)

    def test_concurrency_collapse_fails(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        serialized = _make_bundle(
            "serial",
            _make_warm_summary(vk_pipeline_feedback={"vk_create_peak_in_flight_total": 1}),
        )
        idx = _by_id(evaluate(serialized, base))
        self.assertEqual(idx["perf.compile.concurrency_collapse"].verdict, Verdict.FAIL.value)

    def test_rebar_fallback_and_coverage_regression(self) -> None:
        base = _make_bundle(
            "rebar-base",
            _make_warm_summary(
                rebar_allocator={
                    "enabled": True,
                    "attempts": 100,
                    "allocs": 95,
                    "peak_bytes": 512 * _MIB,
                    "fallbacks_budget": 5,
                }
            ),
        )
        cand = _make_bundle(
            "rebar-cand",
            _make_warm_summary(
                rebar_allocator={
                    "enabled": True,
                    "attempts": 100,
                    "allocs": 60,
                    "peak_bytes": 384 * _MIB,
                    "fallbacks_budget": 25,
                    "fallbacks_va_ceiling": 15,
                },
                rebar_d3d12={"uma_direct_hits": 10, "placed_alias_hits": 5, "shadow_bypasses": 3},
            ),
        )
        idx = _by_id(evaluate(cand, base))
        self.assertEqual(idx["perf.rebar.coverage"].verdict, Verdict.FAIL.value)
        self.assertEqual(idx["perf.rebar.fallbacks"].verdict, Verdict.FAIL.value)
        self.assertAlmostEqual(idx["perf.rebar.coverage"].details["fallback_shares"]["fallbacks_budget"], 0.25)
        self.assertEqual(extract_metrics(cand)["rebar_shadow_bypasses"], 3)

    def test_missing_optional_sections_produce_unknown_never_pass(self) -> None:
        s_min = _make_warm_summary()
        s_min.pop("pso_lead_time", None)
        s_min.pop("vram_residency", None)
        s_min.pop("frame_time_stats", None)
        base = _make_bundle("base-min", s_min)
        cand = _make_bundle("cand-min", copy.deepcopy(s_min))

        metrics = extract_metrics(cand)
        self.assertIsNone(metrics["speculative_memory_deferrals"])
        self.assertIsNone(metrics["inline_textures_live_count"])
        self.assertIsNone(metrics["steady_state_p50_ms"])

        idx = _by_id(evaluate(cand, base))
        self.assertEqual(idx["perf.heavy_gate.warm_deferrals"].verdict, Verdict.UNKNOWN.value)
        self.assertEqual(idx["perf.memory.inline_textures_unbounded"].verdict, Verdict.UNKNOWN.value)
        self.assertEqual(idx["perf.frametime.steady_state_p50_ms"].verdict, Verdict.UNKNOWN.value)
        self.assertNotEqual(combine_verdicts(c.verdict for c in idx.values()), Verdict.PASS.value)

    def test_zero_baseline_division_safe_and_startup_ordering_guard(self) -> None:
        base = _make_bundle(
            "z-base",
            _make_warm_summary(
                gpu_milestones={"pso_demand_compile_us_total": 0},
                time_to_first_3d={
                    "startup_barrier_end_ms": 9_500,
                    "first_presented_frame_ms": 3_200,
                    "first_frame_with_draws_or_dispatches_ms": 4_600,
                    "startup_to_first_3d_ms": 0,
                },
            ),
        )
        cand = _make_bundle(
            "z-cand",
            _make_warm_summary(
                gpu_milestones={"pso_demand_compile_us_total": 120_000},
                time_to_first_3d={
                    "startup_barrier_end_ms": 9_600,
                    "first_presented_frame_ms": 3_300,
                    "first_frame_with_draws_or_dispatches_ms": 4_700,
                    "startup_to_first_3d_ms": 0,
                },
            ),
        )
        metrics = extract_metrics(cand)
        self.assertFalse(metrics["startup_ordering_valid"])
        self.assertIsNone(metrics["startup_to_first_3d_ms"])

        checks = evaluate(cand, base)
        idx = _by_id(checks)
        demand_check = idx["perf.compile.pso_demand_compile_us_total"]
        self.assertIsNone(demand_check.details["delta_pct"])
        self.assertEqual(demand_check.verdict, Verdict.PASS.value)

        t3d_check = idx["perf.startup.first_frame_with_draws_or_dispatches_ms"]
        self.assertTrue(any("startup_to_first_3d_ms excluded" in n for n in t3d_check.details["notices"]))

        # Verify strict JSON roundtrip determinism (allow_nan=False).
        report = ComparisonReport.build(
            candidate=cand.to_summary_dict(),
            baseline=base.to_summary_dict(),
            checks=checks,
            generated_utc="2026-01-01T00:00:00Z",
        )
        blob1 = json.dumps(report.to_dict(), sort_keys=True, allow_nan=False)
        blob2 = json.dumps(
            ComparisonReport.build(
                candidate=cand.to_summary_dict(),
                baseline=base.to_summary_dict(),
                checks=evaluate(cand, base),
                generated_utc="2026-01-01T00:00:00Z",
            ).to_dict(),
            sort_keys=True,
            allow_nan=False,
        )
        self.assertEqual(blob1, blob2)

    def test_multisample_concurrency_no_cross_pairing(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        # Alone: WARN (peak=1 < baseline 4 - 1, but prewarm_completed=10 < 50).
        run_a = _make_bundle(
            "run-a",
            _make_warm_summary(
                gpu_milestones={"pso_prewarm_enqueued": 10, "pso_prewarm_completed": 10},
                vk_pipeline_feedback={"vk_create_peak_in_flight_total": 1},
            ),
        )
        # Alone: PASS (peak=4, prewarm_completed=1600).
        run_b = _make_bundle(
            "run-b",
            _make_warm_summary(
                gpu_milestones={"pso_prewarm_enqueued": 1600, "pso_prewarm_completed": 1600},
                vk_pipeline_feedback={"vk_create_peak_in_flight_total": 4},
            ),
        )
        self.assertEqual(
            _by_id(evaluate(run_a, base))["perf.compile.concurrency_collapse"].verdict,
            Verdict.WARN.value,
        )
        self.assertEqual(
            _by_id(evaluate(run_b, base))["perf.compile.concurrency_collapse"].verdict,
            Verdict.PASS.value,
        )

        for pair in ([run_a, run_b], [run_b, run_a]):
            check = _by_id(evaluate_multi_sample(pair, [base]))["perf.compile.concurrency_collapse"]
            self.assertEqual(check.verdict, Verdict.WARN.value)
            self.assertEqual(check.metric.value, 1)
            self.assertEqual(check.details["pso_prewarm_completed"], 10)

        # A genuinely serialized run still FAILs with its own prewarm_completed count.
        run_fail = _make_bundle(
            "run-fail",
            _make_warm_summary(
                gpu_milestones={"pso_prewarm_enqueued": 1600, "pso_prewarm_completed": 1600},
                vk_pipeline_feedback={"vk_create_peak_in_flight_total": 1},
            ),
        )
        fail_check = _by_id(evaluate_multi_sample([run_b, run_fail], [base]))[
            "perf.compile.concurrency_collapse"
        ]
        self.assertEqual(fail_check.verdict, Verdict.FAIL.value)
        self.assertEqual(fail_check.metric.value, 1)
        self.assertEqual(fail_check.details["pso_prewarm_completed"], 1600)

    def test_multisample_inline_textures_no_cross_pairing(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        # Alone: PASS (3.8 GiB <= 4 GiB budget).
        run_a = _make_bundle(
            "it-a",
            _make_warm_summary(
                vram_residency={
                    "inline_textures": {
                        "budget_bytes": 4 * _GIB,
                        "live_estimated_bytes": int(3.8 * _GIB),
                        "peak_live_estimated_bytes": int(3.8 * _GIB),
                    }
                }
            ),
        )
        # Alone: PASS (5.5 GiB <= 6 GiB budget).
        run_b = _make_bundle(
            "it-b",
            _make_warm_summary(
                vram_residency={
                    "inline_textures": {
                        "budget_bytes": 6 * _GIB,
                        "live_estimated_bytes": int(5.5 * _GIB),
                        "peak_live_estimated_bytes": int(5.5 * _GIB),
                    }
                }
            ),
        )
        self.assertEqual(
            _by_id(evaluate(run_a, base))["perf.memory.inline_textures_unbounded"].verdict,
            Verdict.PASS.value,
        )
        self.assertEqual(
            _by_id(evaluate(run_b, base))["perf.memory.inline_textures_unbounded"].verdict,
            Verdict.PASS.value,
        )
        joint = _by_id(evaluate_multi_sample([run_a, run_b], [base]))[
            "perf.memory.inline_textures_unbounded"
        ]
        self.assertEqual(joint.verdict, Verdict.PASS.value)

        # When one run genuinely breaches its own budget cap, FAIL reports that run's values.
        run_fail = _make_bundle(
            "it-fail",
            _make_warm_summary(
                vram_residency={
                    "inline_textures": {
                        "budget_bytes": 6 * _GIB,
                        "live_estimated_bytes": 8 * _GIB,
                        "peak_live_estimated_bytes": 8 * _GIB,
                    }
                }
            ),
        )
        joint_fail = _by_id(evaluate_multi_sample([run_a, run_fail], [base]))[
            "perf.memory.inline_textures_unbounded"
        ]
        self.assertEqual(joint_fail.verdict, Verdict.FAIL.value)
        self.assertEqual(joint_fail.metric.value, 8 * _GIB)
        self.assertEqual(joint_fail.metric.baseline, 6 * _GIB)

    def test_multisample_prewarm_ratio_no_cross_pairing(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        low_enq = _make_bundle(
            "pw-low",
            _make_warm_summary(
                gpu_milestones={
                    "pso_prewarm_enqueued": 10,
                    "pso_prewarm_completed": 5,
                    "pso_prewarm_dropped": 0,
                    "pso_prewarm_failed": 0,
                }
            ),
        )
        healthy = _make_bundle(
            "pw-ok",
            _make_warm_summary(
                gpu_milestones={
                    "pso_prewarm_enqueued": 200,
                    "pso_prewarm_completed": 199,
                    "pso_prewarm_dropped": 0,
                    "pso_prewarm_failed": 0,
                }
            ),
        )
        joint = _by_id(evaluate_multi_sample([low_enq, healthy], [base]))[
            "perf.prewarm.completion_ratio"
        ]
        self.assertEqual(joint.verdict, Verdict.PASS.value)
        self.assertAlmostEqual(joint.metric.value, 199 / 200)

    def test_retention_missing_aux_fields_unknown_not_pass(self) -> None:
        summary = _make_warm_summary(
            shader_cache={"loaded_compiled": 100, "hits": 160, "misses": 40},
        )
        summary["pipeline_cache"] = {"driver_retained_data": False}
        cand = _make_bundle("ret-missing-aux", summary)
        self.assertEqual(classify_regime(cand)["cache_regime"], "partially_warm")
        idx = _by_id(evaluate(cand, None))
        self.assertEqual(idx["perf.cache.driver_retained_data"].verdict, Verdict.UNKNOWN.value)

    def test_effective_peak_commit_uses_max_of_all_sources(self) -> None:
        cand = _make_bundle(
            "os-lower",
            _make_warm_summary(
                frame_time_stats={"peak_host_commit_bytes": 28 * _GIB},
                time_to_first_3d={"first_nonblack_frame_host_commit_bytes": 28 * _GIB},
                process_memory={"peak_host_commit_bytes_os": 20 * _GIB},
            ),
        )
        self.assertEqual(extract_metrics(cand)["effective_peak_host_commit_bytes"], 28 * _GIB)

    def test_unknown_and_cold_regime_emit_stable_check_ids(self) -> None:
        stable_ids = (
            "perf.heavy_gate.warm_deferrals",
            "perf.heavy_gate.demand_heavy_compiles",
            "perf.pso.blocked_guest_heavy_count",
            "perf.cache.shader_cache_hit_rate",
        )
        s_unknown = _make_warm_summary()
        s_unknown.pop("pipeline_cache", None)
        s_unknown.pop("shader_cache", None)
        s_unknown.pop("vk_pipeline_feedback", None)
        unk_bundle = _make_bundle("unk", s_unknown)
        self.assertEqual(classify_regime(unk_bundle)["cache_regime"], "unknown")
        unk_idx = _by_id(evaluate(unk_bundle, None))
        for cid in stable_ids:
            self.assertIn(cid, unk_idx)
            self.assertEqual(unk_idx[cid].verdict, Verdict.UNKNOWN.value)

        cold = _make_bundle(
            "cold",
            _make_warm_summary(
                pipeline_cache={
                    "load_outcome": "missing",
                    "supplied_bytes": 0,
                    "driver_retained_data": False,
                },
                shader_cache={"loaded_compiled": 0, "hits": 10, "misses": 190},
                vk_pipeline_feedback={
                    "feedback_cache_hit_graphics": 5,
                    "feedback_cache_miss_graphics": 195,
                    "feedback_cache_hit_compute": 0,
                    "feedback_cache_miss_compute": 0,
                },
            ),
        )
        cold_idx = _by_id(evaluate(cold, cold))
        for cid in stable_ids:
            self.assertIn(cid, cold_idx)
            self.assertEqual(cold_idx[cid].verdict, Verdict.PASS.value)

    def test_config_expected_statuses_string_and_invalid_threshold_fail_closed(self) -> None:
        base = _make_bundle("base", _make_warm_summary())
        cand = _make_bundle("cand", _make_warm_summary())

        checks_str = evaluate(cand, base, config={"expected_statuses": "EXITED"})
        idx_str = _by_id(checks_str)
        self.assertEqual(idx_str["perf.workload.integrity"].verdict, Verdict.PASS.value)

        checks_bad_thresh = evaluate(
            cand,
            base,
            config={"thresholds": {"steady_state_p50_ms": {"warn_abs": "not-a-number"}}},
        )
        self.assertEqual(len(checks_bad_thresh), 1)
        self.assertEqual(checks_bad_thresh[0].id, "perf.config.valid")
        self.assertEqual(checks_bad_thresh[0].verdict, Verdict.INCONCLUSIVE.value)

        checks_bad_map = evaluate(cand, base, config={"thresholds": "invalid"})
        self.assertEqual(checks_bad_map[0].id, "perf.config.valid")
        self.assertEqual(checks_bad_map[0].verdict, Verdict.INCONCLUSIVE.value)


if __name__ == "__main__":
    unittest.main()
