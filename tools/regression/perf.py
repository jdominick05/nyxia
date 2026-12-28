"""Performance and memory regression checker with regime separation and variance rules.

Operates on read-only :class:`~regression.contracts.CaptureBundle` instances using the
Python 3 standard library only. Enforces:

1. Deterministic regime classification and compatibility gating (``INCONCLUSIVE`` on
   mismatch, never false timing ``FAIL``s).
2. Workload integrity pre-checks (rejects stalled / menu-looping runs as
   ``INCONCLUSIVE`` rather than misleading memory "improvements").
3. Three-tier noise-tolerant rule taxonomy:
   - Class A: structural / concurrency / cache-retention invariants (1-sample ``FAIL``).
   - Class B: tight timing / residency / cache hit-rate metrics (abs floor + pct + MAD;
     single-sample timing breach capped at ``WARN`` unless extreme or confirmed with
     ``n >= 2``; memory residency growth beyond fail threshold emits ``FAIL``).
   - Class C: high-variance tail metrics (never ``FAIL`` on a single sample; ``FAIL``
     only when confirmed across ``n >= 3`` samples via :func:`evaluate_multi_sample`).
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from .contracts import VERDICT_PRECEDENCE, CaptureBundle, CheckResult, MetricDelta, Verdict

DOMAIN = "perf"

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_MAD_TO_SIGMA = 1.4826

_VALID_CACHE_REGIMES = frozenset({"cold", "partially_warm", "fully_warm", "unknown"})
_REBAR_FALLBACK_KEYS = (
    "fallbacks_budget",
    "fallbacks_headroom",
    "fallbacks_va_ceiling",
    "fallbacks_small",
    "fallbacks_driver",
)

DEFAULT_CONFIG: dict[str, Any] = {
    # Regime classification thresholds.
    "warm_spv_min_lookups": 100,
    "warm_spv_hit_rate": 0.95,
    "warm_vk_min_lookups": 100,
    "warm_vk_hit_rate": 0.98,
    # Workload integrity thresholds.
    "expected_statuses": ("EXITED",),
    "stalled_frames_threshold": 5000,
    "inline_textures_low_count": 1000,
    "inline_textures_full_3d_count": 10000,
    "baseline_shader_lookups_min": 100,
    # Class A structural thresholds.
    "heavy_gate_mem_deferrals_warn": 0,
    "heavy_gate_mem_deferrals_fail": 100,
    "heavy_gate_heavy_deferrals_warn": 20,
    "heavy_gate_heavy_deferrals_fail": 100,
    "heavy_gate_cold_miss_warn": 5,
    "heavy_gate_cold_miss_fail": 25,
    "heavy_gate_parallel_hits_min_base": 50,
    "heavy_gate_parallel_hits_warn_drop": 0.20,
    "heavy_gate_parallel_hits_fail_drop": 0.50,
    "heavy_gate_demand_heavy_warn_delta": 10,
    "heavy_gate_demand_heavy_fail_floor": 20,
    "heavy_gate_demand_heavy_fail_ratio": 3.0,
    "heavy_gate_demand_heavy_no_base_fail": 30,
    "blocked_guest_heavy_warn_delta": 10,
    "blocked_guest_heavy_fail_floor": 20,
    "blocked_guest_heavy_fail_ratio": 3.0,
    "concurrency_min_prewarm_completed": 50,
    "prewarm_min_enqueued": 100,
    "prewarm_ratio_warn": 0.98,
    "prewarm_ratio_fail": 0.95,
    "inline_textures_unbounded_warn_count": 10000,
    "inline_textures_budget_fail_ratio": 1.15,
    "rebar_coverage_warn_drop": 0.10,
    "rebar_coverage_fail_drop": 0.25,
    "rebar_fallback_ratio_warn": 0.15,
    "rebar_fallback_ratio_fail": 0.25,
    # Multi-sample MAD multipliers.
    "k_mad_warn": 3.0,
    "k_mad_fail": 5.0,
    # Extreme single-sample breach multiplier for Class B timing metrics.
    "extreme_breach_multiplier": 2.0,
    # Minimum sample counts for Class B/C FAIL confirmation.
    "class_b_timing_min_fail_samples": 2,
    "class_c_min_fail_samples": 3,
    # Per-metric Class B/C specs: (abs_floor, pct_limit) for warn and fail.
    "thresholds": {
        "steady_state_p50_ms": {"warn_abs": 0.5, "warn_pct": 0.02, "fail_abs": 1.5, "fail_pct": 0.05},
        "steady_state_p95_ms": {"warn_abs": 20.0, "warn_pct": 0.15, "fail_abs": 40.0, "fail_pct": 0.30},
        "first_frame_with_draws_or_dispatches_ms": {
            "warn_abs": 400.0,
            "warn_pct": 0.10,
            "fail_abs": 800.0,
            "fail_pct": 0.20,
        },
        "guest_pso_create_ms": {"warn_abs": 400.0, "warn_pct": 0.10, "fail_abs": 800.0, "fail_pct": 0.20},
        "vk_pc_init_ms": {"warn_abs": 150.0, "warn_pct": 0.20, "fail_abs": 350.0, "fail_pct": 0.40},
        "vk_fb_hit_rate": {"warn_abs": 0.01, "warn_pct": 0.0, "fail_abs": 0.03, "fail_pct": 0.0},
        "shader_cache_hit_rate": {"warn_abs": 0.02, "warn_pct": 0.0, "fail_abs": 0.05, "fail_pct": 0.0},
        "effective_peak_host_commit_bytes": {
            "warn_abs": 2.0 * _GIB,
            "warn_pct": 0.08,
            "fail_abs": 4.0 * _GIB,
            "fail_pct": 0.15,
        },
        "textures_peak_bytes": {
            "warn_abs": 512.0 * _MIB,
            "warn_pct": 0.10,
            "fail_abs": 1.0 * _GIB,
            "fail_pct": 0.15,
        },
        "host_peak_texture_estimated_bytes": {
            "warn_abs": 512.0 * _MIB,
            "warn_pct": 0.05,
            "fail_abs": 1.0 * _GIB,
            "fail_pct": 0.10,
        },
        "inline_textures_peak_live_estimated_bytes": {
            "warn_abs": 384.0 * _MIB,
            "warn_pct": 0.08,
            "fail_abs": 768.0 * _MIB,
            "fail_pct": 0.15,
        },
        "diag_shadow_bytes_allocated": {
            "warn_abs": 384.0 * _MIB,
            "warn_pct": 0.15,
            "fail_abs": 768.0 * _MIB,
            "fail_pct": 0.30,
        },
        "rebar_coverage": {"warn_abs": 0.10, "warn_pct": 0.0, "fail_abs": 0.25, "fail_pct": 0.0},
        # Class C noisy tail metrics.
        "steady_state_p99_ms": {
            "warn_abs": 300.0,
            "warn_pct": 0.50,
            "fail_abs": 800.0,
            "fail_pct": 1.00,
        },
        "steady_state_max_ms": {
            "warn_abs": 30000.0,
            "warn_pct": 1.00,
            "fail_abs": 100000.0,
            "fail_pct": 2.00,
        },
        "spvcache_load_ms": {
            "warn_abs": 400.0,
            "warn_pct": 0.50,
            "fail_abs": 900.0,
            "fail_pct": 1.00,
        },
        "pso_demand_compile_us_total": {
            "warn_abs": 5_000_000.0,
            "warn_pct": 0.50,
            "fail_abs": 15_000_000.0,
            "fail_pct": 1.00,
        },
        "blocked_guest_us_total": {
            "warn_abs": 2_000_000.0,
            "warn_pct": 0.50,
            "fail_abs": 10_000_000.0,
            "fail_pct": 1.00,
        },
    },
}


def _merge_config(overrides: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {
        k: (
            {mk: dict(mv) for mk, mv in v.items()}
            if isinstance(v, dict)
            else v
        )
        for k, v in DEFAULT_CONFIG.items()
    }
    if not overrides:
        return merged
    for key, value in overrides.items():
        if key == "thresholds":
            if isinstance(value, dict):
                target = merged["thresholds"]
                for metric_key, spec in value.items():
                    if isinstance(spec, dict):
                        base_spec = dict(target.get(metric_key, {}))
                        base_spec.update(spec)
                        target[metric_key] = base_spec
                    else:
                        target[metric_key] = spec
            else:
                merged["thresholds"] = value
        elif key == "expected_statuses" and isinstance(value, str):
            merged["expected_statuses"] = (value,) if value else ()
        else:
            merged[key] = value
    return merged


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_config(cfg: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key, default_val in DEFAULT_CONFIG.items():
        if key in ("thresholds", "expected_statuses"):
            continue
        if isinstance(default_val, (int, float)) and not isinstance(default_val, bool):
            val = cfg.get(key)
            if not _is_finite_number(val):
                errors.append(f"{key} must be a finite number (got {val!r})")

    expected = cfg.get("expected_statuses")
    if isinstance(expected, str):
        pass
    elif isinstance(expected, (list, tuple, set, frozenset)):
        if not all(isinstance(item, str) for item in expected):
            errors.append(f"expected_statuses entries must be strings (got {expected!r})")
    else:
        errors.append(f"expected_statuses must be a string or sequence of strings (got {expected!r})")

    for opt_int_key in ("min_draw_calls", "min_inline_textures"):
        val = cfg.get(opt_int_key)
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            errors.append(f"{opt_int_key} must be an integer or None (got {val!r})")

    thresholds = cfg.get("thresholds")
    if not isinstance(thresholds, dict):
        errors.append(f"thresholds must be a mapping (got {thresholds!r})")
    else:
        for metric_key, spec in thresholds.items():
            if not isinstance(spec, dict):
                errors.append(f"thresholds.{metric_key} must be a mapping (got {spec!r})")
                continue
            for field_name in ("warn_abs", "warn_pct", "fail_abs", "fail_pct"):
                val = spec.get(field_name)
                if not _is_finite_number(val):
                    errors.append(
                        f"thresholds.{metric_key}.{field_name} must be a finite number (got {val!r})"
                    )
    return errors


def _pick_worst_candidate(
    outcomes: list[tuple[str, tuple[float, ...], CheckResult]],
) -> CheckResult:
    best = max(
        outcomes,
        key=lambda item: (VERDICT_PRECEDENCE[item[0]], item[1]),
    )
    return best[2]


def _as_dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _get_path(root: Any, *keys: str) -> Any:
    cur = root
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _as_num(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return value


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _us_to_ms(value: Any) -> float | None:
    num = _as_num(value)
    if num is None:
        return None
    return float(num) / 1000.0


def _ratio(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    result = float(numerator) / float(denominator)
    return result if math.isfinite(result) else None


def _median_and_mad(values: list[float]) -> tuple[float, float]:
    med = float(statistics.median(values))
    deviations = [abs(v - med) for v in values]
    mad = float(statistics.median(deviations))
    return med, mad


def _sum_if_any_int(mapping: dict[str, Any] | None, keys: tuple[str, ...]) -> int | None:
    if mapping is None:
        return None
    total = 0
    found = False
    for key in keys:
        val = _as_int(mapping.get(key))
        if val is not None:
            total += val
            found = True
    return total if found else None


def _parse_bool_env(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
    return None


def _norm_token(value: Any) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return "unknown"


def _effective_bound(
    base_value: float,
    abs_floor: float,
    pct_limit: float,
    k_mad: float,
    base_mad: float,
) -> float:
    pct_term = pct_limit * abs(base_value) if base_value != 0.0 else 0.0
    mad_term = k_mad * _MAD_TO_SIGMA * max(0.0, base_mad)
    return max(abs_floor, pct_term, mad_term)


def _delta_pct(value: float, baseline: float) -> float | None:
    if baseline == 0.0:
        return None
    pct = ((value - baseline) / abs(baseline)) * 100.0
    return pct if math.isfinite(pct) else None


def _make_metric(
    value: float | int | None,
    baseline: float | int | None = None,
    unit: str = "",
    threshold_warn: float | int | None = None,
    threshold_fail: float | int | None = None,
) -> MetricDelta:
    delta: float | int | None = None
    if value is not None and baseline is not None:
        if isinstance(value, int) and isinstance(baseline, int):
            delta = value - baseline
        else:
            diff = float(value) - float(baseline)
            delta = diff if math.isfinite(diff) else None
    return MetricDelta(
        value=value,
        baseline=baseline,
        delta=delta,
        unit=unit,
        threshold_warn=threshold_warn,
        threshold_fail=threshold_fail,
    )


def _extract_vk_fb_rates(vk_fb: dict[str, Any] | None) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {
        "vk_fb_hit_rate_graphics": None,
        "vk_fb_hit_rate_mesh": None,
        "vk_fb_hit_rate_compute": None,
        "vk_fb_hit_rate": None,
        "vk_fb_lookups_total": None,
    }
    if vk_fb is None:
        return out
    total_hits = 0
    total_misses = 0
    any_stage = False
    for stage in ("graphics", "mesh", "compute"):
        hits = _as_int(vk_fb.get(f"feedback_cache_hit_{stage}"))
        misses = _as_int(vk_fb.get(f"feedback_cache_miss_{stage}"))
        if hits is not None and misses is not None:
            any_stage = True
            total_hits += hits
            total_misses += misses
            out[f"vk_fb_hit_rate_{stage}"] = _ratio(hits, hits + misses)
    if any_stage:
        total = total_hits + total_misses
        out["vk_fb_lookups_total"] = total
        out["vk_fb_hit_rate"] = _ratio(total_hits, total)
    return out


def extract_metrics(bundle: CaptureBundle) -> dict[str, float | int | bool | None]:
    """Extract normalized performance and memory metrics from ``bundle``.

    Missing fields stay ``None`` (never defaulted to ``0``).
    """
    summary = _as_dict(bundle.summary)
    meta = _as_dict(bundle.run_meta)

    gm = _as_dict(_get_path(summary, "gpu_milestones"))
    t3d = _as_dict(_get_path(summary, "time_to_first_3d"))
    fts = _as_dict(_get_path(summary, "frame_time_stats"))
    streaming = _as_dict(_get_path(fts, "streaming"))
    steady = _as_dict(_get_path(fts, "steady_state"))
    phase_d3d12 = _as_dict(_get_path(summary, "phase_timers", "d3d12"))
    plt = _as_dict(_get_path(summary, "pso_lead_time"))
    heavy_gate = _as_dict(_get_path(plt, "heavy_gate"))
    pc = _as_dict(_get_path(summary, "pipeline_cache"))
    sc = _as_dict(_get_path(summary, "shader_cache"))
    vk_fb = _as_dict(_get_path(summary, "vk_pipeline_feedback"))
    rmp = _as_dict(_get_path(summary, "resource_memory_profile"))
    host_res = _as_dict(_get_path(summary, "host_resources"))
    vram = _as_dict(_get_path(summary, "vram_residency"))
    buf_res = _as_dict(_get_path(vram, "buffer_residency"))
    inline_tex = _as_dict(_get_path(vram, "inline_textures"))
    rebar = _as_dict(_get_path(summary, "rebar_allocator"))
    rebar_d3d12 = _as_dict(_get_path(summary, "rebar_d3d12"))
    proc_mem = _as_dict(_get_path(summary, "process_memory"))
    gpu_mem = _as_dict(_get_path(summary, "gpu_memory_budget"))
    milestones_block = _as_dict(_get_path(summary, "milestones"))

    # Startup ordering guard (probe replay bug can make barrier_end > first_presented).
    barrier_end_ms = _as_num(_get_path(t3d, "startup_barrier_end_ms"))
    first_present_ms = _as_num(_get_path(t3d, "first_presented_frame_ms"))
    startup_ordering_valid: bool | None = None
    if barrier_end_ms is not None and first_present_ms is not None:
        startup_ordering_valid = float(barrier_end_ms) <= float(first_present_ms)

    # Optional milestone timestamps (generic keys only).
    time_to_checkpoint_ms = _as_num(_get_path(t3d, "time_to_checkpoint_ms"))
    if time_to_checkpoint_ms is None:
        time_to_checkpoint_ms = _as_num(_get_path(milestones_block, "time_to_checkpoint_ms"))
    if time_to_checkpoint_ms is None:
        time_to_checkpoint_ms = _as_num(_get_path(meta, "time_to_checkpoint_ms"))

    time_to_first_traversal_ms = _as_num(_get_path(t3d, "first_rt_traversal_ms"))
    if time_to_first_traversal_ms is None:
        time_to_first_traversal_ms = _as_num(_get_path(t3d, "time_to_first_traversal_ms"))
    if time_to_first_traversal_ms is None:
        time_to_first_traversal_ms = _as_num(_get_path(milestones_block, "time_to_first_traversal_ms"))
    if time_to_first_traversal_ms is None:
        time_to_first_traversal_ms = _as_num(_get_path(meta, "time_to_first_traversal_ms"))

    # Shader cache hit rate.
    sc_hits = _as_int(_get_path(sc, "hits"))
    sc_misses = _as_int(_get_path(sc, "misses"))
    sc_lookups: int | None = None
    sc_hit_rate: float | None = None
    if sc_hits is not None and sc_misses is not None:
        sc_lookups = sc_hits + sc_misses
        sc_hit_rate = _ratio(sc_hits, sc_lookups)

    # VkPipelineFeedback cache hit rates.
    vk_rates = _extract_vk_fb_rates(vk_fb)

    # Effective peak host commit (defends against 60-frame sampling blind spot).
    sampled_commit = _as_int(_get_path(fts, "peak_host_commit_bytes"))
    first_nb_commit = _as_int(_get_path(t3d, "first_nonblack_frame_host_commit_bytes"))
    os_peak_commit = _as_int(_get_path(proc_mem, "peak_host_commit_bytes_os"))
    if os_peak_commit is None:
        os_peak_commit = _as_int(_get_path(fts, "peak_host_commit_bytes_os"))

    candidates_commit = [
        c for c in (os_peak_commit, sampled_commit, first_nb_commit) if c is not None
    ]
    effective_peak_commit: int | None = max(candidates_commit) if candidates_commit else None

    commit_clipped: bool | None = None
    if sampled_commit is not None and first_nb_commit is not None:
        commit_clipped = first_nb_commit > sampled_commit

    working_set_bytes = _as_int(_get_path(proc_mem, "working_set_bytes"))
    if working_set_bytes is None:
        working_set_bytes = _as_int(_get_path(fts, "working_set_bytes"))
    peak_working_set_bytes = _as_int(_get_path(proc_mem, "peak_working_set_bytes"))
    if peak_working_set_bytes is None:
        peak_working_set_bytes = _as_int(_get_path(fts, "peak_working_set_bytes"))

    # Inline texture cache hit rate.
    it_hits = _as_int(_get_path(inline_tex, "cache_hits"))
    it_misses = _as_int(_get_path(inline_tex, "cache_misses"))
    it_hit_rate = _ratio(it_hits, it_hits + it_misses) if (it_hits is not None and it_misses is not None) else None

    # Prewarm completion ratio.
    pw_enqueued = _as_int(_get_path(gm, "pso_prewarm_enqueued"))
    pw_completed = _as_int(_get_path(gm, "pso_prewarm_completed"))
    pw_ratio = _ratio(pw_completed, pw_enqueued)

    # ReBAR metrics.
    rebar_enabled = _as_bool(_get_path(rebar, "enabled"))
    if rebar_enabled is None:
        rebar_enabled = _parse_bool_env(_get_path(meta, "rebar_enabled"))
    if rebar_enabled is None:
        rebar_enabled = _parse_bool_env(_get_path(meta, "rebar_env"))

    rebar_attempts = _as_int(_get_path(rebar, "attempts"))
    rebar_allocs = _as_int(_get_path(rebar, "allocs"))
    rebar_peak_bytes = _as_int(_get_path(rebar, "peak_bytes"))
    rebar_peak_mib = float(rebar_peak_bytes) / float(_MIB) if rebar_peak_bytes is not None else None
    rebar_fallbacks = _sum_if_any_int(rebar, _REBAR_FALLBACK_KEYS)
    if rebar_fallbacks is None:
        rebar_fallbacks = _as_int(_get_path(rebar, "fallbacks"))
    rebar_coverage = _ratio(rebar_allocs, rebar_attempts)

    metrics: dict[str, float | int | bool | None] = {
        # Session / workload.
        "elapsed_ms": _as_num(_get_path(summary, "elapsed_ms")),
        "frames_presented": _as_int(_get_path(summary, "frames_presented")),
        "draw_calls": _as_int(_get_path(gm, "draw_calls")),
        "compute_dispatches": _as_int(_get_path(gm, "compute_dispatches")),
        # Startup & milestones.
        "first_presented_frame_ms": first_present_ms,
        "first_frame_with_draws_or_dispatches_ms": _as_num(
            _get_path(t3d, "first_frame_with_draws_or_dispatches_ms")
        ),
        "first_nonblack_frame_ms": _as_num(_get_path(t3d, "first_nonblack_frame_ms")),
        "startup_barrier_end_ms": barrier_end_ms,
        "startup_to_first_3d_ms": (
            _as_num(_get_path(t3d, "startup_to_first_3d_ms"))
            if startup_ordering_valid is not False
            else None
        ),
        "startup_ordering_valid": startup_ordering_valid,
        "time_to_checkpoint_ms": time_to_checkpoint_ms,
        "time_to_first_traversal_ms": time_to_first_traversal_ms,
        "spvcache_load_ms": _us_to_ms(_get_path(phase_d3d12, "spvcache_load", "total_us")),
        "vk_pc_init_ms": _us_to_ms(_get_path(phase_d3d12, "vk_pipeline_cache_init", "total_us")),
        "guest_pso_create_ms": _us_to_ms(_get_path(phase_d3d12, "guest_pso_create", "total_us")),
        "queue_submit_total_ms": _us_to_ms(_get_path(phase_d3d12, "queue_submit", "total_us")),
        # Frame times & stalls.
        "streaming_p50_ms": _as_num(_get_path(streaming, "p50_ms")),
        "streaming_p95_ms": _as_num(_get_path(streaming, "p95_ms")),
        "streaming_p99_ms": _as_num(_get_path(streaming, "p99_ms")),
        "streaming_max_ms": _as_num(_get_path(streaming, "max_ms")),
        "steady_state_p50_ms": _as_num(_get_path(steady, "p50_ms")),
        "steady_state_p95_ms": _as_num(_get_path(steady, "p95_ms")),
        "steady_state_p99_ms": _as_num(_get_path(steady, "p99_ms")),
        "steady_state_max_ms": _as_num(_get_path(steady, "max_ms")),
        "blocked_guest_us_total": _as_int(_get_path(plt, "blocked_guest_us_total")),
        "blocked_guest_count": _as_int(_get_path(plt, "blocked_guest_count")),
        "blocked_guest_heavy_count": _as_int(_get_path(plt, "blocked_guest_heavy_count")),
        # Compilation & concurrency.
        "host_create_us_demand_graphics": _as_int(_get_path(gm, "host_create_us_demand_graphics")),
        "host_create_us_demand_mesh": _as_int(_get_path(gm, "host_create_us_demand_mesh")),
        "host_create_us_demand_compute": _as_int(_get_path(gm, "host_create_us_demand_compute")),
        "host_create_us_prewarm_graphics": _as_int(_get_path(gm, "host_create_us_prewarm_graphics")),
        "host_create_us_prewarm_mesh": _as_int(_get_path(gm, "host_create_us_prewarm_mesh")),
        "host_create_us_prewarm_compute": _as_int(_get_path(gm, "host_create_us_prewarm_compute")),
        "pso_demand_compile_count": _as_int(_get_path(gm, "pso_demand_compile_count")),
        "pso_demand_compile_us_total": _as_int(_get_path(gm, "pso_demand_compile_us_total")),
        "pso_demand_compile_us_max": _as_int(_get_path(gm, "pso_demand_compile_us_max")),
        "pso_materialized_demand_graphics": _as_int(_get_path(gm, "pso_materialized_demand_graphics")),
        "pso_materialized_demand_mesh": _as_int(_get_path(gm, "pso_materialized_demand_mesh")),
        "pso_materialized_demand_compute": _as_int(_get_path(gm, "pso_materialized_demand_compute")),
        "pso_materialized_prewarm_graphics": _as_int(_get_path(gm, "pso_materialized_prewarm_graphics")),
        "pso_materialized_prewarm_mesh": _as_int(_get_path(gm, "pso_materialized_prewarm_mesh")),
        "pso_materialized_prewarm_compute": _as_int(_get_path(gm, "pso_materialized_prewarm_compute")),
        "prewarm_ready_hits": _as_int(_get_path(plt, "prewarm_ready_hits")),
        "pso_prewarm_enqueued": pw_enqueued,
        "pso_prewarm_completed": pw_completed,
        "pso_prewarm_dropped": _as_int(_get_path(gm, "pso_prewarm_dropped")),
        "pso_prewarm_failed": _as_int(_get_path(gm, "pso_prewarm_failed")),
        "pso_prewarm_worker_count": _as_int(_get_path(gm, "pso_prewarm_worker_count")),
        "prewarm_completion_ratio": pw_ratio,
        "vk_create_peak_in_flight_total": _as_int(_get_path(vk_fb, "vk_create_peak_in_flight_total")),
        "vk_create_peak_in_flight_graphics": _as_int(_get_path(vk_fb, "vk_create_peak_in_flight_graphics")),
        "vk_create_peak_in_flight_mesh": _as_int(_get_path(vk_fb, "vk_create_peak_in_flight_mesh")),
        "vk_create_peak_in_flight_compute": _as_int(_get_path(vk_fb, "vk_create_peak_in_flight_compute")),
        "vk_create_overlapping_calls_total": _as_int(_get_path(vk_fb, "vk_create_overlapping_calls_total")),
        "vk_create_overlapping_calls_compute": _as_int(_get_path(vk_fb, "vk_create_overlapping_calls_compute")),
        # HeavyCompileGate.
        "speculative_memory_deferrals": _as_int(_get_path(heavy_gate, "speculative_memory_deferrals")),
        "speculative_heavy_deferrals": _as_int(_get_path(heavy_gate, "speculative_heavy_deferrals")),
        "speculative_demand_yields": _as_int(_get_path(heavy_gate, "speculative_demand_yields")),
        "demand_heavy_compiles": _as_int(_get_path(heavy_gate, "demand_heavy_compiles")),
        "warm_journal_heavy_parallel_hits": _as_int(
            _get_path(heavy_gate, "warm_journal_heavy_parallel_hits")
        ),
        "journal_cold_miss_fallbacks": _as_int(_get_path(heavy_gate, "journal_cold_miss_fallbacks")),
        # Cache hit rates & retention.
        "pipeline_cache_driver_retained_data": _as_bool(_get_path(pc, "driver_retained_data")),
        "pipeline_cache_supplied_bytes": _as_int(_get_path(pc, "supplied_bytes")),
        "shader_cache_loaded_compiled": _as_int(_get_path(sc, "loaded_compiled")),
        "shader_cache_hits": sc_hits,
        "shader_cache_misses": sc_misses,
        "shader_cache_lookups": sc_lookups,
        "shader_cache_hit_rate": sc_hit_rate,
        "vk_fb_hit_rate_graphics": vk_rates["vk_fb_hit_rate_graphics"],
        "vk_fb_hit_rate_mesh": vk_rates["vk_fb_hit_rate_mesh"],
        "vk_fb_hit_rate_compute": vk_rates["vk_fb_hit_rate_compute"],
        "vk_fb_hit_rate": vk_rates["vk_fb_hit_rate"],
        "vk_fb_lookups_total": vk_rates["vk_fb_lookups_total"],
        # Memory & residency.
        "frame_time_peak_host_commit_bytes": sampled_commit,
        "first_nonblack_frame_host_commit_bytes": first_nb_commit,
        "peak_host_commit_bytes_os": os_peak_commit,
        "effective_peak_host_commit_bytes": effective_peak_commit,
        "host_commit_sampling_clipped": commit_clipped,
        "working_set_bytes": working_set_bytes,
        "peak_working_set_bytes": peak_working_set_bytes,
        "gpu_device_local_usage_bytes": _as_int(_get_path(gpu_mem, "device_local_usage_bytes")),
        "gpu_device_local_budget_bytes": _as_int(_get_path(gpu_mem, "device_local_budget_bytes")),
        "gpu_shared_usage_bytes": _as_int(_get_path(gpu_mem, "shared_usage_bytes")),
        "gpu_shared_budget_bytes": _as_int(_get_path(gpu_mem, "shared_budget_bytes")),
        "buffers_peak_bytes": _as_int(_get_path(rmp, "buffers_peak_bytes")),
        "textures_peak_bytes": _as_int(_get_path(rmp, "textures_peak_bytes")),
        "host_peak_texture_estimated_bytes": _as_int(_get_path(host_res, "peak_texture_estimated_bytes")),
        "host_peak_buffer_bytes": _as_int(_get_path(host_res, "peak_buffer_bytes")),
        "imported_host_buffers_live_bytes": _as_int(_get_path(buf_res, "imported_host_buffers_live_bytes")),
        "allocated_buffers_live_bytes": _as_int(_get_path(buf_res, "allocated_buffers_live_bytes")),
        # Inline texture cache.
        "inline_textures_created": _as_int(_get_path(inline_tex, "created")),
        "inline_textures_live_count": _as_int(_get_path(inline_tex, "live_count")),
        "inline_textures_live_estimated_bytes": _as_int(_get_path(inline_tex, "live_estimated_bytes")),
        "inline_textures_peak_live_estimated_bytes": _as_int(
            _get_path(inline_tex, "peak_live_estimated_bytes")
        ),
        "inline_textures_budget_bytes": _as_int(_get_path(inline_tex, "budget_bytes")),
        "inline_textures_max_entries": _as_int(_get_path(inline_tex, "max_entries")),
        "inline_textures_evicted_count": _as_int(_get_path(inline_tex, "evicted_count")),
        "inline_textures_cache_hit_rate": it_hit_rate,
        # ShadowArena & ReBAR.
        "diag_shadow_slabs_created": _as_int(_get_path(gm, "diag_shadow_slabs_created")),
        "diag_shadow_bytes_allocated": _as_int(_get_path(gm, "diag_shadow_bytes_allocated")),
        "rebar_enabled": rebar_enabled,
        "rebar_attempts": rebar_attempts,
        "rebar_allocs": rebar_allocs,
        "rebar_peak_mib": rebar_peak_mib,
        "rebar_fallbacks": rebar_fallbacks,
        "rebar_fallbacks_budget": _as_int(_get_path(rebar, "fallbacks_budget")),
        "rebar_fallbacks_headroom": _as_int(_get_path(rebar, "fallbacks_headroom")),
        "rebar_fallbacks_va_ceiling": _as_int(_get_path(rebar, "fallbacks_va_ceiling")),
        "rebar_fallbacks_small": _as_int(_get_path(rebar, "fallbacks_small")),
        "rebar_fallbacks_driver": _as_int(_get_path(rebar, "fallbacks_driver")),
        "rebar_coverage": rebar_coverage,
        "rebar_uma_direct_hits": _as_int(_get_path(rebar_d3d12, "uma_direct_hits")),
        "rebar_placed_alias_hits": _as_int(_get_path(rebar_d3d12, "placed_alias_hits")),
        "rebar_shadow_bypasses": _as_int(_get_path(rebar_d3d12, "shadow_bypasses")),
    }
    return metrics


def classify_regime(
    bundle: CaptureBundle,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a bundle's performance regime from ``summary.json`` and ``run_meta.json``."""
    cfg = _merge_config(config)
    summary = _as_dict(bundle.summary)
    meta = _as_dict(bundle.run_meta)
    pc = _as_dict(_get_path(summary, "pipeline_cache"))
    sc = _as_dict(_get_path(summary, "shader_cache"))
    vk_fb = _as_dict(_get_path(summary, "vk_pipeline_feedback"))
    rebar = _as_dict(_get_path(summary, "rebar_allocator"))

    spv_loaded = _as_int(_get_path(sc, "loaded_compiled"))
    spv_hits = _as_int(_get_path(sc, "hits"))
    spv_misses = _as_int(_get_path(sc, "misses"))
    spv_lookups = (spv_hits + spv_misses) if (spv_hits is not None and spv_misses is not None) else None
    spv_hit_rate = _ratio(spv_hits, spv_lookups)

    pc_outcome = _get_path(pc, "load_outcome")
    pc_supplied = _as_int(_get_path(pc, "supplied_bytes"))
    pc_retained = _as_bool(_get_path(pc, "driver_retained_data"))

    vk_rates = _extract_vk_fb_rates(vk_fb)
    vk_hit_rate = vk_rates["vk_fb_hit_rate"]
    vk_lookups = _as_int(vk_rates["vk_fb_lookups_total"])

    cache_regime = "unknown"
    has_cache_signals = (sc is not None) or (pc is not None) or (vk_fb is not None)
    if has_cache_signals:
        pc_cold = (
            pc_retained is False
            or pc_outcome == "missing"
            or (pc_supplied is not None and pc_supplied == 0)
        )
        spv_cold = spv_loaded == 0
        spv_fully_warm = (
            spv_hit_rate is not None
            and spv_lookups is not None
            and spv_lookups >= int(cfg["warm_spv_min_lookups"])
            and spv_hit_rate >= float(cfg["warm_spv_hit_rate"])
        )
        vk_fully_warm = (
            vk_hit_rate is not None
            and vk_lookups is not None
            and vk_lookups >= int(cfg["warm_vk_min_lookups"])
            and float(vk_hit_rate) >= float(cfg["warm_vk_hit_rate"])
        )
        if spv_fully_warm and pc_retained is True and vk_fully_warm:
            cache_regime = "fully_warm"
        elif (spv_cold and pc_cold) or (
            sc is None and pc_cold and (vk_hit_rate is None or float(vk_hit_rate) < 0.25)
        ):
            cache_regime = "cold"
        elif (
            pc_retained is True
            or (spv_loaded is not None and spv_loaded > 0)
            or (spv_hit_rate is not None and spv_hit_rate > 0.0)
            or (vk_hit_rate is not None and float(vk_hit_rate) > 0.0)
            or (pc_supplied is not None and pc_supplied > 0)
        ):
            cache_regime = "partially_warm"
    else:
        meta_regime = _get_path(meta, "cache_regime")
        if isinstance(meta_regime, str) and meta_regime in _VALID_CACHE_REGIMES:
            cache_regime = meta_regime
        elif _get_path(meta, "cache_dir_seeded") is False:
            cache_regime = "cold"

    # Workload class and word/step budget.
    word_budget: int | str | None = _get_path(meta, "word_budget")
    if word_budget is None:
        word_budget = _get_path(meta, "step_budget")
    if word_budget is None:
        word_budget = _get_path(summary, "word_budget")
    if word_budget is None:
        word_budget = _get_path(summary, "step_budget")
    if isinstance(word_budget, bool) or not isinstance(word_budget, (int, str)):
        word_budget = None

    raw_wl = _get_path(meta, "workload_class")
    if not isinstance(raw_wl, str) or not raw_wl.strip():
        raw_wl = _get_path(summary, "workload_class")
    if isinstance(raw_wl, str) and raw_wl.strip():
        workload_class = raw_wl.strip()
    elif word_budget is not None:
        workload_class = f"budget_{word_budget}"
    else:
        workload_class = "unknown"

    rebar_enabled = _as_bool(_get_path(rebar, "enabled"))
    if rebar_enabled is None:
        rebar_enabled = _parse_bool_env(_get_path(meta, "rebar_enabled"))
    if rebar_enabled is None:
        rebar_enabled = _parse_bool_env(_get_path(meta, "rebar_env"))

    gpu_runtime = _norm_token(_get_path(summary, "gpu_runtime"))
    if gpu_runtime == "unknown":
        gpu_runtime = _norm_token(_get_path(bundle.platform, "gpu_runtime"))

    build_profile = _norm_token(bundle.build_profile)
    if build_profile == "unknown":
        build_profile = _norm_token(_get_path(meta, "build_profile"))

    hardware_tier = _norm_token(_get_path(meta, "hardware_tier"))

    return {
        "cache_regime": cache_regime,
        "workload_class": workload_class,
        "word_budget": word_budget,
        "rebar_enabled": rebar_enabled,
        "gpu_runtime": gpu_runtime,
        "build_profile": build_profile,
        "hardware_tier": hardware_tier,
        "signals": {
            "pipeline_cache_load_outcome": pc_outcome if isinstance(pc_outcome, str) else None,
            "pipeline_cache_supplied_bytes": pc_supplied,
            "pipeline_cache_driver_retained_data": pc_retained,
            "shader_cache_loaded_compiled": spv_loaded,
            "shader_cache_lookups": spv_lookups,
            "shader_cache_hit_rate": spv_hit_rate,
            "vk_fb_lookups_total": vk_lookups,
            "vk_fb_hit_rate": vk_hit_rate,
        },
    }


def _regime_mismatches(cand: dict[str, Any], base: dict[str, Any]) -> list[str]:
    mismatches: list[str] = []
    if cand["cache_regime"] != base["cache_regime"]:
        mismatches.append(f"cache_regime: candidate={cand['cache_regime']} vs baseline={base['cache_regime']}")
    if cand["rebar_enabled"] != base["rebar_enabled"] and (
        cand["rebar_enabled"] is not None or base["rebar_enabled"] is not None
    ):
        mismatches.append(f"rebar_enabled: candidate={cand['rebar_enabled']} vs baseline={base['rebar_enabled']}")
    if cand["word_budget"] != base["word_budget"] and (
        cand["word_budget"] is not None or base["word_budget"] is not None
    ):
        mismatches.append(f"word_budget: candidate={cand['word_budget']} vs baseline={base['word_budget']}")
    elif cand["workload_class"] != base["workload_class"] and (
        cand["workload_class"] != "unknown" or base["workload_class"] != "unknown"
    ):
        mismatches.append(
            f"workload_class: candidate={cand['workload_class']} vs baseline={base['workload_class']}"
        )
    for key in ("gpu_runtime", "build_profile", "hardware_tier"):
        cv = cand[key]
        bv = base[key]
        if cv != "unknown" and bv != "unknown" and cv != bv:
            mismatches.append(f"{key}: candidate={cv} vs baseline={bv}")
    return mismatches


def _compact_regime(regime: dict[str, Any]) -> dict[str, Any]:
    return {
        "cache_regime": regime["cache_regime"],
        "workload_class": regime["workload_class"],
        "word_budget": regime["word_budget"],
        "rebar_enabled": regime["rebar_enabled"],
        "gpu_runtime": regime["gpu_runtime"],
        "build_profile": regime["build_profile"],
        "hardware_tier": regime["hardware_tier"],
    }


def _check_workload_integrity(
    bundle: CaptureBundle,
    metrics: dict[str, float | int | bool | None],
    base_metrics: dict[str, float | int | bool | None] | None,
    cfg: dict[str, Any],
) -> list[str]:
    reasons: list[str] = []
    summary = _as_dict(bundle.summary)
    if summary is None:
        reasons.append("missing_summary")
        return reasons

    raw_expected = cfg["expected_statuses"]
    expected_statuses = (raw_expected,) if isinstance(raw_expected, str) else tuple(raw_expected)
    status = summary.get("status")
    if isinstance(status, str) and expected_statuses and status not in expected_statuses:
        reasons.append(f"unexpected_status:{status}")

    frames = metrics["frames_presented"]
    sc_hits = metrics["shader_cache_hits"]
    sc_lookups = metrics["shader_cache_lookups"]
    stalled_frames = int(cfg["stalled_frames_threshold"])

    if sc_hits == 0 and isinstance(frames, int) and frames > stalled_frames:
        reasons.append(f"stalled_zero_shader_hits:frames={frames}")
    if (
        sc_lookups == 0
        and base_metrics is not None
        and isinstance(base_metrics["shader_cache_lookups"], int)
        and base_metrics["shader_cache_lookups"] >= int(cfg["baseline_shader_lookups_min"])
    ):
        reasons.append("zero_shader_lookups_vs_baseline")

    inline_live = metrics["inline_textures_live_count"]
    base_inline_live = base_metrics["inline_textures_live_count"] if base_metrics is not None else None
    if (
        isinstance(inline_live, int)
        and inline_live < int(cfg["inline_textures_low_count"])
        and isinstance(base_inline_live, int)
        and base_inline_live > int(cfg["inline_textures_full_3d_count"])
    ):
        reasons.append(
            f"inline_textures_collapse:candidate={inline_live},baseline={base_inline_live}"
        )

    min_draws = cfg.get("min_draw_calls")
    draws = metrics["draw_calls"]
    if isinstance(min_draws, int) and isinstance(draws, int) and draws < min_draws:
        reasons.append(f"low_draw_calls:{draws}<{min_draws}")

    min_inline = cfg.get("min_inline_textures")
    inline_created = metrics["inline_textures_created"]
    if isinstance(min_inline, int) and isinstance(inline_created, int) and inline_created < min_inline:
        reasons.append(f"low_inline_textures_created:{inline_created}<{min_inline}")

    return reasons


def _eval_class_a_invariants(
    cand_metrics_list: list[dict[str, float | int | bool | None]],
    cand_regimes: list[dict[str, Any]],
    base_metrics_list: list[dict[str, float | int | bool | None]],
    cfg: dict[str, Any],
) -> list[CheckResult]:
    results: list[CheckResult] = []
    cache_regime = cand_regimes[0]["cache_regime"]

    # 1. Pipeline cache retention (Class A, evaluated per candidate).
    ret_vals = [m["pipeline_cache_driver_retained_data"] for m in cand_metrics_list]
    ret_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m, reg in zip(cand_metrics_list, cand_regimes):
        ret = m["pipeline_cache_driver_retained_data"]
        cand_regime = reg["cache_regime"]
        sig = reg["signals"]
        load_outcome = sig["pipeline_cache_load_outcome"]
        supplied = sig["pipeline_cache_supplied_bytes"]
        if ret is None:
            ret_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0,),
                    CheckResult(
                        id="perf.cache.driver_retained_data",
                        domain=DOMAIN,
                        name="VkPipelineCache driver retention",
                        verdict=Verdict.UNKNOWN.value,
                        message="pipeline_cache.driver_retained_data is missing",
                        details={"stability_class": "A", "cache_regime": cache_regime, "values": ret_vals},
                    ),
                )
            )
        elif cand_regime == "cold":
            ret_outcomes.append(
                (
                    Verdict.PASS.value,
                    (0.0,),
                    CheckResult(
                        id="perf.cache.driver_retained_data",
                        domain=DOMAIN,
                        name="VkPipelineCache driver retention",
                        verdict=Verdict.PASS.value,
                        message="cold cache regime; driver retention not required",
                        details={"stability_class": "A", "cache_regime": cache_regime},
                    ),
                )
            )
        elif ret is False:
            loaded_and_nonempty = (
                load_outcome == "loaded"
                and isinstance(supplied, int)
                and supplied > 0
            )
            confirmed_not_loaded = (
                load_outcome == "missing"
                or (isinstance(supplied, int) and supplied == 0)
            )
            if cand_regime == "fully_warm" or loaded_and_nonempty:
                ret_outcomes.append(
                    (
                        Verdict.FAIL.value,
                        (float(supplied) if isinstance(supplied, int) else 0.0,),
                        CheckResult(
                            id="perf.cache.driver_retained_data",
                            domain=DOMAIN,
                            name="VkPipelineCache driver retention",
                            verdict=Verdict.FAIL.value,
                            message="warm pipeline cache was not retained by driver",
                            details={"stability_class": "A", "cache_regime": cache_regime, "values": ret_vals},
                        ),
                    )
                )
            elif not confirmed_not_loaded and (load_outcome is None or supplied is None):
                ret_outcomes.append(
                    (
                        Verdict.UNKNOWN.value,
                        (1.0,),
                        CheckResult(
                            id="perf.cache.driver_retained_data",
                            domain=DOMAIN,
                            name="VkPipelineCache driver retention",
                            verdict=Verdict.UNKNOWN.value,
                            message=(
                                "driver_retained_data is false with missing load_outcome/supplied_bytes; "
                                "cannot confirm whether warm cache data was loaded"
                            ),
                            details={"stability_class": "A", "cache_regime": cache_regime, "values": ret_vals},
                        ),
                    )
                )
            else:
                ret_outcomes.append(
                    (
                        Verdict.PASS.value,
                        (0.0,),
                        CheckResult(
                            id="perf.cache.driver_retained_data",
                            domain=DOMAIN,
                            name="VkPipelineCache driver retention",
                            verdict=Verdict.PASS.value,
                            message="pipeline cache retention invariant satisfied",
                            details={"stability_class": "A", "cache_regime": cache_regime, "values": ret_vals},
                        ),
                    )
                )
        else:
            ret_outcomes.append(
                (
                    Verdict.PASS.value,
                    (0.0,),
                    CheckResult(
                        id="perf.cache.driver_retained_data",
                        domain=DOMAIN,
                        name="VkPipelineCache driver retention",
                        verdict=Verdict.PASS.value,
                        message="pipeline cache retention invariant satisfied",
                        details={"stability_class": "A", "cache_regime": cache_regime, "values": ret_vals},
                    ),
                )
            )
    results.append(_pick_worst_candidate(ret_outcomes))

    # 2. HeavyCompileGate warm deferrals (Class A, evaluated per candidate).
    base_parallel = [
        float(m["warm_journal_heavy_parallel_hits"])
        for m in base_metrics_list
        if m["warm_journal_heavy_parallel_hits"] is not None
    ]
    base_ph_med = _median_and_mad(base_parallel)[0] if base_parallel else None
    mem_fail = int(cfg["heavy_gate_mem_deferrals_fail"])
    mem_warn = int(cfg["heavy_gate_mem_deferrals_warn"])
    heavy_fail = int(cfg["heavy_gate_heavy_deferrals_fail"])
    heavy_warn = int(cfg["heavy_gate_heavy_deferrals_warn"])
    cold_fb_fail = int(cfg["heavy_gate_cold_miss_fail"])
    cold_fb_warn = int(cfg["heavy_gate_cold_miss_warn"])
    min_ph_base = float(cfg["heavy_gate_parallel_hits_min_base"])
    ph_fail_drop = float(cfg["heavy_gate_parallel_hits_fail_drop"])
    ph_warn_drop = float(cfg["heavy_gate_parallel_hits_warn_drop"])

    hg_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m, reg in zip(cand_metrics_list, cand_regimes):
        cand_regime = reg["cache_regime"]
        mem_d = m["speculative_memory_deferrals"]
        heavy_d = m["speculative_heavy_deferrals"]
        cold_fb = m["journal_cold_miss_fallbacks"]
        ph = m["warm_journal_heavy_parallel_hits"]
        if cand_regime == "unknown":
            hg_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (1.0, 0.0, 0.0),
                    CheckResult(
                        id="perf.heavy_gate.warm_deferrals",
                        domain=DOMAIN,
                        name="HeavyCompileGate warm deferrals",
                        verdict=Verdict.UNKNOWN.value,
                        message="deferral invariant cannot be classified on unknown cache regime",
                        details={"stability_class": "A", "cache_regime": cand_regime},
                    ),
                )
            )
        elif cand_regime != "fully_warm":
            hg_outcomes.append(
                (
                    Verdict.PASS.value,
                    (0.0, 0.0, 0.0),
                    CheckResult(
                        id="perf.heavy_gate.warm_deferrals",
                        domain=DOMAIN,
                        name="HeavyCompileGate warm deferrals",
                        verdict=Verdict.PASS.value,
                        message=f"deferral invariant only enforced on fully_warm runs (got {cand_regime})",
                        details={"stability_class": "A", "cache_regime": cand_regime},
                    ),
                )
            )
        elif mem_d is None and heavy_d is None:
            hg_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0, 0.0, 0.0),
                    CheckResult(
                        id="perf.heavy_gate.warm_deferrals",
                        domain=DOMAIN,
                        name="HeavyCompileGate warm deferrals",
                        verdict=Verdict.UNKNOWN.value,
                        message="pso_lead_time.heavy_gate deferral counters are missing",
                        details={"stability_class": "A"},
                    ),
                )
            )
        else:
            mem_v = int(mem_d) if mem_d is not None else 0
            heavy_v = int(heavy_d) if heavy_d is not None else 0
            cold_fb_v = int(cold_fb) if cold_fb is not None else 0
            verdict = Verdict.PASS.value
            issues: list[str] = []
            if mem_d is not None:
                if mem_v > mem_fail:
                    verdict = Verdict.FAIL.value
                    issues.append(f"speculative_memory_deferrals={mem_v}>{mem_fail}")
                elif mem_v > mem_warn:
                    verdict = Verdict.WARN.value if verdict == Verdict.PASS.value else verdict
                    issues.append(f"speculative_memory_deferrals={mem_v}>{mem_warn}")
            if heavy_d is not None:
                if heavy_v > heavy_fail:
                    verdict = Verdict.FAIL.value
                    issues.append(f"speculative_heavy_deferrals={heavy_v}>{heavy_fail}")
                elif heavy_v > heavy_warn:
                    verdict = Verdict.WARN.value if verdict == Verdict.PASS.value else verdict
                    issues.append(f"speculative_heavy_deferrals={heavy_v}>{heavy_warn}")
            if cold_fb is not None:
                if cold_fb_v > cold_fb_fail:
                    verdict = Verdict.FAIL.value
                    issues.append(f"journal_cold_miss_fallbacks={cold_fb_v}>{cold_fb_fail}")
                elif cold_fb_v > cold_fb_warn:
                    verdict = Verdict.WARN.value if verdict == Verdict.PASS.value else verdict
                    issues.append(f"journal_cold_miss_fallbacks={cold_fb_v}>{cold_fb_warn}")
            if base_ph_med is not None and ph is not None and base_ph_med > min_ph_base:
                ph_v = int(ph)
                if ph_v == 0 or ph_v < base_ph_med * (1.0 - ph_fail_drop):
                    verdict = Verdict.FAIL.value
                    issues.append(f"warm_journal_heavy_parallel_hits={ph_v} vs baseline={base_ph_med:.1f}")
                elif ph_v < base_ph_med * (1.0 - ph_warn_drop):
                    verdict = Verdict.WARN.value if verdict == Verdict.PASS.value else verdict
                    issues.append(f"warm_journal_heavy_parallel_hits={ph_v} vs baseline={base_ph_med:.1f}")
            hg_outcomes.append(
                (
                    verdict,
                    (float(len(issues)), float(max(mem_v, heavy_v)), float(cold_fb_v)),
                    CheckResult(
                        id="perf.heavy_gate.warm_deferrals",
                        domain=DOMAIN,
                        name="HeavyCompileGate warm deferrals",
                        verdict=verdict,
                        message=("; ".join(issues) if issues else "warm HeavyCompileGate deferrals within bounds"),
                        metric=_make_metric(
                            max(mem_v, heavy_v),
                            None,
                            unit="count",
                            threshold_warn=max(mem_warn, heavy_warn),
                            threshold_fail=max(mem_fail, heavy_fail),
                        ),
                        details={
                            "stability_class": "A",
                            "max_memory_deferrals": mem_v if mem_d is not None else None,
                            "max_heavy_deferrals": heavy_v if heavy_d is not None else None,
                            "max_journal_cold_miss_fallbacks": cold_fb_v if cold_fb is not None else None,
                            "min_warm_journal_heavy_parallel_hits": int(ph) if ph is not None else None,
                        },
                    ),
                )
            )
    results.append(_pick_worst_candidate(hg_outcomes))

    # 3. Heavy demand compiles explosion (Class A on fully_warm, evaluated per candidate).
    base_demand_heavy = [
        float(m["demand_heavy_compiles"])
        for m in base_metrics_list
        if m["demand_heavy_compiles"] is not None
    ]
    base_dh_med = _median_and_mad(base_demand_heavy)[0] if base_demand_heavy else None
    dh_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m, reg in zip(cand_metrics_list, cand_regimes):
        cand_regime = reg["cache_regime"]
        dh = m["demand_heavy_compiles"]
        if cand_regime == "unknown":
            dh_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (1.0,),
                    CheckResult(
                        id="perf.heavy_gate.demand_heavy_compiles",
                        domain=DOMAIN,
                        name="Heavy demand compile count",
                        verdict=Verdict.UNKNOWN.value,
                        message="demand_heavy_compiles cannot be classified on unknown cache regime",
                        details={"stability_class": "A", "cache_regime": cand_regime},
                    ),
                )
            )
        elif cand_regime != "fully_warm":
            dh_outcomes.append(
                (
                    Verdict.PASS.value,
                    (0.0,),
                    CheckResult(
                        id="perf.heavy_gate.demand_heavy_compiles",
                        domain=DOMAIN,
                        name="Heavy demand compile count",
                        verdict=Verdict.PASS.value,
                        message=f"demand_heavy_compiles invariant only enforced on fully_warm runs (got {cand_regime})",
                        details={"stability_class": "A", "cache_regime": cand_regime},
                    ),
                )
            )
        elif dh is None:
            dh_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0,),
                    CheckResult(
                        id="perf.heavy_gate.demand_heavy_compiles",
                        domain=DOMAIN,
                        name="Heavy demand compile count",
                        verdict=Verdict.UNKNOWN.value,
                        message="pso_lead_time.heavy_gate.demand_heavy_compiles is missing",
                        details={"stability_class": "A"},
                    ),
                )
            )
        else:
            dh_i = int(dh)
            if base_dh_med is not None:
                fail_bound = max(
                    float(cfg["heavy_gate_demand_heavy_fail_floor"]),
                    base_dh_med * float(cfg["heavy_gate_demand_heavy_fail_ratio"]),
                )
                warn_bound = base_dh_med + float(cfg["heavy_gate_demand_heavy_warn_delta"])
                if float(dh_i) > fail_bound:
                    verdict = Verdict.FAIL.value
                    msg = f"demand_heavy_compiles exploded: {dh_i} > {fail_bound:.1f} (baseline={base_dh_med:.1f})"
                elif float(dh_i) > warn_bound:
                    verdict = Verdict.WARN.value
                    msg = f"demand_heavy_compiles elevated: {dh_i} > {warn_bound:.1f} (baseline={base_dh_med:.1f})"
                else:
                    verdict = Verdict.PASS.value
                    msg = f"demand_heavy_compiles within bounds ({dh_i} vs baseline={base_dh_med:.1f})"
                dh_outcomes.append(
                    (
                        verdict,
                        (float(dh_i),),
                        CheckResult(
                            id="perf.heavy_gate.demand_heavy_compiles",
                            domain=DOMAIN,
                            name="Heavy demand compile count",
                            verdict=verdict,
                            message=msg,
                            metric=_make_metric(
                                dh_i,
                                base_dh_med,
                                unit="count",
                                threshold_warn=warn_bound,
                                threshold_fail=fail_bound,
                            ),
                            details={"stability_class": "A", "delta_pct": _delta_pct(float(dh_i), base_dh_med)},
                        ),
                    )
                )
            else:
                no_base_fail = int(cfg["heavy_gate_demand_heavy_no_base_fail"])
                verdict = Verdict.FAIL.value if dh_i > no_base_fail else Verdict.PASS.value
                dh_outcomes.append(
                    (
                        verdict,
                        (float(dh_i),),
                        CheckResult(
                            id="perf.heavy_gate.demand_heavy_compiles",
                            domain=DOMAIN,
                            name="Heavy demand compile count",
                            verdict=verdict,
                            message=f"demand_heavy_compiles={dh_i} (no baseline; fail>{no_base_fail})",
                            metric=_make_metric(dh_i, None, unit="count", threshold_fail=no_base_fail),
                            details={"stability_class": "A"},
                        ),
                    )
                )
    results.append(_pick_worst_candidate(dh_outcomes))

    # 4. Blocked guest heavy compile count (Class A on fully_warm, evaluated per candidate).
    base_bg_heavy = [
        float(m["blocked_guest_heavy_count"])
        for m in base_metrics_list
        if m["blocked_guest_heavy_count"] is not None
    ]
    base_bgh_med = _median_and_mad(base_bg_heavy)[0] if base_bg_heavy else None
    bgh_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m, reg in zip(cand_metrics_list, cand_regimes):
        cand_regime = reg["cache_regime"]
        bgh = m["blocked_guest_heavy_count"]
        if cand_regime == "unknown":
            bgh_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (1.0,),
                    CheckResult(
                        id="perf.pso.blocked_guest_heavy_count",
                        domain=DOMAIN,
                        name="Guest-blocked heavy PSO compiles",
                        verdict=Verdict.UNKNOWN.value,
                        message="blocked_guest_heavy_count cannot be classified on unknown cache regime",
                        details={"stability_class": "A", "cache_regime": cand_regime},
                    ),
                )
            )
        elif cand_regime != "fully_warm":
            bgh_outcomes.append(
                (
                    Verdict.PASS.value,
                    (0.0,),
                    CheckResult(
                        id="perf.pso.blocked_guest_heavy_count",
                        domain=DOMAIN,
                        name="Guest-blocked heavy PSO compiles",
                        verdict=Verdict.PASS.value,
                        message=f"blocked_guest_heavy_count only enforced on fully_warm runs (got {cand_regime})",
                        details={"stability_class": "A", "cache_regime": cand_regime},
                    ),
                )
            )
        elif bgh is None:
            bgh_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0,),
                    CheckResult(
                        id="perf.pso.blocked_guest_heavy_count",
                        domain=DOMAIN,
                        name="Guest-blocked heavy PSO compiles",
                        verdict=Verdict.UNKNOWN.value,
                        message="pso_lead_time.blocked_guest_heavy_count is missing",
                        details={"stability_class": "A"},
                    ),
                )
            )
        elif base_bgh_med is None:
            bgh_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0,),
                    CheckResult(
                        id="perf.pso.blocked_guest_heavy_count",
                        domain=DOMAIN,
                        name="Guest-blocked heavy PSO compiles",
                        verdict=Verdict.UNKNOWN.value,
                        message="no baseline sample available for blocked_guest_heavy_count",
                        metric=_make_metric(int(bgh), None, unit="count"),
                        details={"stability_class": "A"},
                    ),
                )
            )
        else:
            bgh_i = int(bgh)
            fail_bound = max(
                float(cfg["blocked_guest_heavy_fail_floor"]),
                base_bgh_med * float(cfg["blocked_guest_heavy_fail_ratio"]),
            )
            warn_bound = base_bgh_med + float(cfg["blocked_guest_heavy_warn_delta"])
            if float(bgh_i) > fail_bound:
                verdict = Verdict.FAIL.value
                msg = f"blocked_guest_heavy_count regressed: {bgh_i} > {fail_bound:.1f}"
            elif float(bgh_i) > warn_bound:
                verdict = Verdict.WARN.value
                msg = f"blocked_guest_heavy_count elevated: {bgh_i} > {warn_bound:.1f}"
            else:
                verdict = Verdict.PASS.value
                msg = f"blocked_guest_heavy_count within bounds ({bgh_i} vs baseline={base_bgh_med:.1f})"
            bgh_outcomes.append(
                (
                    verdict,
                    (float(bgh_i),),
                    CheckResult(
                        id="perf.pso.blocked_guest_heavy_count",
                        domain=DOMAIN,
                        name="Guest-blocked heavy PSO compiles",
                        verdict=verdict,
                        message=msg,
                        metric=_make_metric(
                            bgh_i,
                            base_bgh_med,
                            unit="count",
                            threshold_warn=warn_bound,
                            threshold_fail=fail_bound,
                        ),
                        details={"stability_class": "A", "delta_pct": _delta_pct(float(bgh_i), base_bgh_med)},
                    ),
                )
            )
    results.append(_pick_worst_candidate(bgh_outcomes))

    # 5. Vulkan pipeline create concurrency collapse (Class A, evaluated per candidate).
    base_peak = [
        float(m["vk_create_peak_in_flight_total"])
        for m in base_metrics_list
        if m["vk_create_peak_in_flight_total"] is not None
    ]
    base_peak_med = _median_and_mad(base_peak)[0] if base_peak else None
    min_pw_req = int(cfg["concurrency_min_prewarm_completed"])
    conc_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m in cand_metrics_list:
        peak = m["vk_create_peak_in_flight_total"]
        if peak is None:
            conc_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0, 0.0),
                    CheckResult(
                        id="perf.compile.concurrency_collapse",
                        domain=DOMAIN,
                        name="Vulkan pipeline create concurrency",
                        verdict=Verdict.UNKNOWN.value,
                        message="vk_pipeline_feedback.vk_create_peak_in_flight_total is missing",
                        details={"stability_class": "A"},
                    ),
                )
            )
            continue
        peak_i = int(peak)
        pw_comp = m["pso_prewarm_completed"]
        pw_comp_i = int(pw_comp) if pw_comp is not None else 0
        if pw_comp_i >= min_pw_req and peak_i <= 1:
            conc_outcomes.append(
                (
                    Verdict.FAIL.value,
                    (float(-peak_i), float(pw_comp_i)),
                    CheckResult(
                        id="perf.compile.concurrency_collapse",
                        domain=DOMAIN,
                        name="Vulkan pipeline create concurrency",
                        verdict=Verdict.FAIL.value,
                        message=(
                            f"pipeline creation serialized: peak_in_flight={peak_i} "
                            f"with pso_prewarm_completed={pw_comp_i}"
                        ),
                        metric=_make_metric(peak_i, base_peak_med, unit="threads", threshold_fail=1),
                        details={"stability_class": "A", "pso_prewarm_completed": pw_comp_i},
                    ),
                )
            )
        elif base_peak_med is not None and base_peak_med >= 3.0 and float(peak_i) < base_peak_med - 1.0:
            conc_outcomes.append(
                (
                    Verdict.WARN.value,
                    (float(-peak_i), float(pw_comp_i)),
                    CheckResult(
                        id="perf.compile.concurrency_collapse",
                        domain=DOMAIN,
                        name="Vulkan pipeline create concurrency",
                        verdict=Verdict.WARN.value,
                        message=f"peak_in_flight dropped: {peak_i} vs baseline={base_peak_med:.1f}",
                        metric=_make_metric(
                            peak_i,
                            base_peak_med,
                            unit="threads",
                            threshold_warn=base_peak_med - 1.0,
                            threshold_fail=1,
                        ),
                        details={"stability_class": "A", "pso_prewarm_completed": pw_comp_i},
                    ),
                )
            )
        else:
            conc_outcomes.append(
                (
                    Verdict.PASS.value,
                    (float(-peak_i), float(pw_comp_i)),
                    CheckResult(
                        id="perf.compile.concurrency_collapse",
                        domain=DOMAIN,
                        name="Vulkan pipeline create concurrency",
                        verdict=Verdict.PASS.value,
                        message=f"pipeline creation concurrency healthy (peak_in_flight={peak_i})",
                        metric=_make_metric(peak_i, base_peak_med, unit="threads", threshold_fail=1),
                        details={"stability_class": "A", "pso_prewarm_completed": pw_comp_i},
                    ),
                )
            )
    results.append(_pick_worst_candidate(conc_outcomes))

    # 6. Prewarm completion ratio (Class A when enqueued >= threshold, evaluated per candidate).
    min_enq = int(cfg["prewarm_min_enqueued"])
    ratio_warn = float(cfg["prewarm_ratio_warn"])
    ratio_fail = float(cfg["prewarm_ratio_fail"])
    pw_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m in cand_metrics_list:
        ratio = m["prewarm_completion_ratio"]
        enq = m["pso_prewarm_enqueued"]
        if ratio is None or enq is None or int(enq) < min_enq:
            continue
        ratio_f = float(ratio)
        drop_i = int(m["pso_prewarm_dropped"]) if m["pso_prewarm_dropped"] is not None else 0
        fail_i = int(m["pso_prewarm_failed"]) if m["pso_prewarm_failed"] is not None else 0
        if drop_i > 0 or fail_i > 0 or ratio_f < ratio_fail:
            verdict = Verdict.FAIL.value
            msg = f"prewarm health failure: ratio={ratio_f:.3f}, dropped={drop_i}, failed={fail_i}"
        elif ratio_f < ratio_warn:
            verdict = Verdict.WARN.value
            msg = f"prewarm completion below target: ratio={ratio_f:.3f}"
        else:
            verdict = Verdict.PASS.value
            msg = f"prewarm completion healthy: ratio={ratio_f:.3f}"
        pw_outcomes.append(
            (
                verdict,
                (float(drop_i + fail_i), -ratio_f),
                CheckResult(
                    id="perf.prewarm.completion_ratio",
                    domain=DOMAIN,
                    name="PSO prewarm completion ratio",
                    verdict=verdict,
                    message=msg,
                    metric=_make_metric(
                        ratio_f,
                        None,
                        unit="ratio",
                        threshold_warn=ratio_warn,
                        threshold_fail=ratio_fail,
                    ),
                    details={"stability_class": "A", "dropped": drop_i, "failed": fail_i},
                ),
            )
        )
    if pw_outcomes:
        results.append(_pick_worst_candidate(pw_outcomes))

    # 7. Inline texture cache bounds invariant (Class A, evaluated per candidate).
    base_budgets = [
        int(m["inline_textures_budget_bytes"])
        for m in base_metrics_list
        if m["inline_textures_budget_bytes"] is not None
    ]
    base_it_bytes = [
        float(
            m["inline_textures_live_estimated_bytes"]
            if m["inline_textures_live_estimated_bytes"] is not None
            else m["inline_textures_peak_live_estimated_bytes"]
        )
        for m in base_metrics_list
        if m["inline_textures_live_estimated_bytes"] is not None
        or m["inline_textures_peak_live_estimated_bytes"] is not None
    ]
    base_had_budget = any(b > 0 for b in base_budgets)
    it_spec = cfg["thresholds"]["inline_textures_peak_live_estimated_bytes"]
    base_med: float | None = None
    fail_bound: float | None = None
    if base_it_bytes:
        base_med, base_mad = _median_and_mad(base_it_bytes)
        fail_bound = _effective_bound(
            base_med,
            float(it_spec["fail_abs"]),
            float(it_spec["fail_pct"]),
            float(cfg["k_mad_fail"]),
            base_mad,
        )
    budget_fail_ratio = float(cfg["inline_textures_budget_fail_ratio"])
    unbounded_warn_count = int(cfg["inline_textures_unbounded_warn_count"])

    it_outcomes: list[tuple[str, tuple[float, ...], CheckResult]] = []
    for m in cand_metrics_list:
        budget = m["inline_textures_budget_bytes"]
        live = m["inline_textures_live_count"]
        evict = m["inline_textures_evicted_count"]
        it_byte = (
            m["inline_textures_live_estimated_bytes"]
            if m["inline_textures_live_estimated_bytes"] is not None
            else m["inline_textures_peak_live_estimated_bytes"]
        )
        if budget is None or live is None:
            it_outcomes.append(
                (
                    Verdict.UNKNOWN.value,
                    (0.0, 0.0),
                    CheckResult(
                        id="perf.memory.inline_textures_unbounded",
                        domain=DOMAIN,
                        name="Inline texture cache bounds",
                        verdict=Verdict.UNKNOWN.value,
                        message="vram_residency.inline_textures bounds telemetry is missing",
                        details={"stability_class": "A"},
                    ),
                )
            )
            continue

        budget_i = int(budget)
        live_i = int(live)
        evict_i = int(evict) if evict is not None else None
        bytes_i = int(it_byte) if it_byte is not None else None

        if base_had_budget and budget_i == 0:
            it_outcomes.append(
                (
                    Verdict.FAIL.value,
                    (float("inf"), float(live_i)),
                    CheckResult(
                        id="perf.memory.inline_textures_unbounded",
                        domain=DOMAIN,
                        name="Inline texture cache bounds",
                        verdict=Verdict.FAIL.value,
                        message="inline texture cache regressed from bounded to unbounded (budget_bytes=0)",
                        details={"stability_class": "A", "unbounded": True, "live_count": live_i},
                    ),
                )
            )
        elif budget_i > 0:
            fail_cap = float(budget_i) * budget_fail_ratio
            ratio_val = (float(bytes_i) / float(budget_i)) if bytes_i is not None else 0.0
            if bytes_i is not None and float(bytes_i) > fail_cap:
                verdict = Verdict.FAIL.value
                msg = f"inline texture live bytes exceeded budget cap: {bytes_i} > {fail_cap:.0f}"
            elif bytes_i is not None and bytes_i > budget_i:
                verdict = Verdict.WARN.value
                msg = f"inline texture live bytes exceeded budget: {bytes_i} > {budget_i}"
            else:
                verdict = Verdict.PASS.value
                msg = "inline texture cache stayed within configured budget"
            it_outcomes.append(
                (
                    verdict,
                    (ratio_val, float(live_i)),
                    CheckResult(
                        id="perf.memory.inline_textures_unbounded",
                        domain=DOMAIN,
                        name="Inline texture cache bounds",
                        verdict=verdict,
                        message=msg,
                        metric=_make_metric(
                            bytes_i,
                            budget_i,
                            unit="bytes",
                            threshold_warn=budget_i,
                            threshold_fail=fail_cap,
                        ),
                        details={"stability_class": "A", "unbounded": False, "live_count": live_i},
                    ),
                )
            )
        else:
            # Unbounded cache (budget_bytes == 0).
            grew_past_fail = (
                base_med is not None
                and fail_bound is not None
                and bytes_i is not None
                and (float(bytes_i) - base_med) > fail_bound
            )
            if grew_past_fail:
                assert base_med is not None and fail_bound is not None and bytes_i is not None
                it_outcomes.append(
                    (
                        Verdict.FAIL.value,
                        (float(bytes_i) - base_med, float(live_i)),
                        CheckResult(
                            id="perf.memory.inline_textures_unbounded",
                            domain=DOMAIN,
                            name="Inline texture cache bounds",
                            verdict=Verdict.FAIL.value,
                            message=(
                                f"unbounded inline texture cache grew past fail bound: "
                                f"{bytes_i} vs baseline={base_med:.0f}"
                            ),
                            metric=_make_metric(bytes_i, base_med, unit="bytes", threshold_fail=fail_bound),
                            details={
                                "stability_class": "A",
                                "unbounded": True,
                                "live_count": live_i,
                                "evicted_count": evict_i,
                            },
                        ),
                    )
                )
            elif live_i >= unbounded_warn_count and evict_i == 0:
                it_outcomes.append(
                    (
                        Verdict.WARN.value,
                        (float(live_i), 0.0),
                        CheckResult(
                            id="perf.memory.inline_textures_unbounded",
                            domain=DOMAIN,
                            name="Inline texture cache bounds",
                            verdict=Verdict.WARN.value,
                            message=(
                                f"inline texture cache is unbounded (budget_bytes=0, "
                                f"live_count={live_i}, evicted_count=0)"
                            ),
                            metric=_make_metric(live_i, None, unit="count"),
                            details={
                                "stability_class": "A",
                                "unbounded": True,
                                "live_count": live_i,
                                "evicted_count": evict_i,
                            },
                        ),
                    )
                )
            else:
                it_outcomes.append(
                    (
                        Verdict.PASS.value,
                        (float(live_i), 0.0),
                        CheckResult(
                            id="perf.memory.inline_textures_unbounded",
                            domain=DOMAIN,
                            name="Inline texture cache bounds",
                            verdict=Verdict.PASS.value,
                            message="inline texture cache unbounded notice below warning count",
                            details={
                                "stability_class": "A",
                                "unbounded": True,
                                "live_count": live_i,
                                "evicted_count": evict_i,
                            },
                        ),
                    )
                )
    results.append(_pick_worst_candidate(it_outcomes))

    return results


def _eval_rebar_checks(
    cand_metrics_list: list[dict[str, float | int | bool | None]],
    base_metrics_list: list[dict[str, float | int | bool | None]],
    cfg: dict[str, Any],
) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not any(m["rebar_enabled"] is True for m in cand_metrics_list):
        return results

    cov_vals = [float(m["rebar_coverage"]) for m in cand_metrics_list if m["rebar_coverage"] is not None]
    base_cov = [float(m["rebar_coverage"]) for m in base_metrics_list if m["rebar_coverage"] is not None]
    attempts_list = [int(m["rebar_attempts"]) for m in cand_metrics_list if m["rebar_attempts"] is not None]
    fallbacks_list = [int(m["rebar_fallbacks"]) for m in cand_metrics_list if m["rebar_fallbacks"] is not None]

    # Build fallback breakdown from last candidate (or summed across candidates).
    breakdown: dict[str, int] = {}
    for key in _REBAR_FALLBACK_KEYS:
        vals = [int(m[f"rebar_{key}"]) for m in cand_metrics_list if m[f"rebar_{key}"] is not None]
        if vals:
            breakdown[key] = sum(vals)
    total_attempts = sum(attempts_list) if attempts_list else 0
    fallback_shares = (
        {k: float(v) / float(total_attempts) for k, v in breakdown.items()}
        if total_attempts > 0
        else {}
    )

    if not cov_vals:
        results.append(
            CheckResult(
                id="perf.rebar.coverage",
                domain=DOMAIN,
                name="ReBAR allocator coverage",
                verdict=Verdict.UNKNOWN.value,
                message="rebar_allocator.attempts/allocs missing while ReBAR is enabled",
                details={"stability_class": "B"},
            )
        )
    else:
        cand_cov, _ = _median_and_mad(cov_vals)
        base_cov_med = _median_and_mad(base_cov)[0] if base_cov else None
        warn_drop = float(cfg["rebar_coverage_warn_drop"])
        fail_drop = float(cfg["rebar_coverage_fail_drop"])
        if base_cov_med is not None:
            drop = base_cov_med - cand_cov
            if drop > fail_drop:
                verdict = Verdict.FAIL.value
                msg = f"ReBAR coverage dropped: {cand_cov:.3f} vs baseline={base_cov_med:.3f} (drop={drop:.3f})"
            elif drop > warn_drop:
                verdict = Verdict.WARN.value
                msg = f"ReBAR coverage drifted: {cand_cov:.3f} vs baseline={base_cov_med:.3f} (drop={drop:.3f})"
            else:
                verdict = Verdict.PASS.value
                msg = f"ReBAR coverage healthy: {cand_cov:.3f} vs baseline={base_cov_med:.3f}"
            results.append(
                CheckResult(
                    id="perf.rebar.coverage",
                    domain=DOMAIN,
                    name="ReBAR allocator coverage",
                    verdict=verdict,
                    message=msg,
                    metric=_make_metric(cand_cov, base_cov_med, unit="ratio", threshold_warn=warn_drop, threshold_fail=fail_drop),
                    details={
                        "stability_class": "B",
                        "fallback_breakdown": breakdown,
                        "fallback_shares": fallback_shares,
                    },
                )
            )
        else:
            verdict = Verdict.FAIL.value if cand_cov == 0.0 and total_attempts > 0 else Verdict.PASS.value
            results.append(
                CheckResult(
                    id="perf.rebar.coverage",
                    domain=DOMAIN,
                    name="ReBAR allocator coverage",
                    verdict=verdict,
                    message=f"ReBAR coverage={cand_cov:.3f} (no baseline)",
                    metric=_make_metric(cand_cov, None, unit="ratio"),
                    details={
                        "stability_class": "B",
                        "fallback_breakdown": breakdown,
                        "fallback_shares": fallback_shares,
                    },
                )
            )

    if fallbacks_list and total_attempts > 0:
        total_fb = sum(fallbacks_list)
        fb_ratio = float(total_fb) / float(total_attempts)
        warn_r = float(cfg["rebar_fallback_ratio_warn"])
        fail_r = float(cfg["rebar_fallback_ratio_fail"])
        if fb_ratio > fail_r:
            verdict = Verdict.FAIL.value
            msg = f"ReBAR fallback ratio exceeded fail bound: {fb_ratio:.3f} > {fail_r:.3f}"
        elif fb_ratio > warn_r:
            verdict = Verdict.WARN.value
            msg = f"ReBAR fallback ratio elevated: {fb_ratio:.3f} > {warn_r:.3f}"
        else:
            verdict = Verdict.PASS.value
            msg = f"ReBAR fallback ratio within bounds: {fb_ratio:.3f}"
        results.append(
            CheckResult(
                id="perf.rebar.fallbacks",
                domain=DOMAIN,
                name="ReBAR allocator fallback rate",
                verdict=verdict,
                message=msg,
                metric=_make_metric(fb_ratio, None, unit="ratio", threshold_warn=warn_r, threshold_fail=fail_r),
                details={
                    "stability_class": "B",
                    "total_fallbacks": total_fb,
                    "total_attempts": total_attempts,
                    "fallback_breakdown": breakdown,
                    "fallback_shares": fallback_shares,
                },
            )
        )

    return results


def _eval_delta_check(
    *,
    check_id: str,
    name: str,
    metric_key: str,
    unit: str,
    direction: str,
    stability_class: str,
    allow_single_sample_fail: bool,
    cand_metrics_list: list[dict[str, float | int | bool | None]],
    base_metrics_list: list[dict[str, float | int | bool | None]],
    cfg: dict[str, Any],
    notices: list[str] | None = None,
) -> CheckResult:
    cand_vals = [float(m[metric_key]) for m in cand_metrics_list if m[metric_key] is not None]
    base_vals = [float(m[metric_key]) for m in base_metrics_list if m[metric_key] is not None]
    extra_notices = list(notices or [])

    if not cand_vals:
        return CheckResult(
            id=check_id,
            domain=DOMAIN,
            name=name,
            verdict=Verdict.UNKNOWN.value,
            message=f"metric {metric_key} is missing in candidate bundle",
            metric=_make_metric(None, None, unit=unit),
            details={"stability_class": stability_class, "notices": extra_notices},
        )
    cand_med, cand_mad = _median_and_mad(cand_vals)
    if not base_vals:
        return CheckResult(
            id=check_id,
            domain=DOMAIN,
            name=name,
            verdict=Verdict.UNKNOWN.value,
            message=f"no baseline sample available for {metric_key}",
            metric=_make_metric(cand_med, None, unit=unit),
            details={
                "stability_class": stability_class,
                "candidate_n": len(cand_vals),
                "candidate_values": cand_vals,
                "notices": extra_notices,
            },
        )

    base_med, base_mad = _median_and_mad(base_vals)
    spec = cfg["thresholds"][metric_key]
    warn_bound = _effective_bound(
        base_med,
        float(spec["warn_abs"]),
        float(spec["warn_pct"]),
        float(cfg["k_mad_warn"]),
        base_mad,
    )
    fail_bound = _effective_bound(
        base_med,
        float(spec["fail_abs"]),
        float(spec["fail_pct"]),
        float(cfg["k_mad_fail"]),
        base_mad,
    )

    if direction == "lower_is_better":
        regression = cand_med - base_med
    else:
        regression = base_med - cand_med

    delta_pct = _delta_pct(cand_med, base_med)
    cand_n = len(cand_vals)

    if regression > fail_bound:
        if stability_class == "C":
            if cand_n >= int(cfg["class_c_min_fail_samples"]):
                verdict = Verdict.FAIL.value
                reason = f"confirmed Class C median shift ({cand_n} samples)"
            else:
                verdict = Verdict.WARN.value
                reason = f"Class C tail spike capped at WARN on n={cand_n} (<{cfg['class_c_min_fail_samples']})"
        elif allow_single_sample_fail:
            verdict = Verdict.FAIL.value
            reason = f"regressed past fail bound ({regression:.2f} > {fail_bound:.2f} {unit})"
        else:
            extreme = regression >= fail_bound * float(cfg["extreme_breach_multiplier"])
            if cand_n >= int(cfg["class_b_timing_min_fail_samples"]) or extreme:
                verdict = Verdict.FAIL.value
                reason = (
                    f"confirmed regression (n={cand_n})"
                    if cand_n >= int(cfg["class_b_timing_min_fail_samples"])
                    else f"extreme single-sample breach (>={cfg['extreme_breach_multiplier']}x fail bound)"
                )
            else:
                verdict = Verdict.WARN.value
                reason = f"single-sample Class B breach capped at WARN (n={cand_n})"
    elif regression > warn_bound:
        verdict = Verdict.WARN.value
        reason = f"drifted past warn bound ({regression:.2f} > {warn_bound:.2f} {unit})"
    else:
        verdict = Verdict.PASS.value
        reason = "within bounds"

    return CheckResult(
        id=check_id,
        domain=DOMAIN,
        name=name,
        verdict=verdict,
        message=f"{metric_key}: {reason} (cand={cand_med:.3f}, base={base_med:.3f} {unit})",
        metric=_make_metric(
            cand_med,
            base_med,
            unit=unit,
            threshold_warn=warn_bound,
            threshold_fail=fail_bound,
        ),
        details={
            "stability_class": stability_class,
            "direction": direction,
            "candidate_n": cand_n,
            "baseline_n": len(base_vals),
            "candidate_values": cand_vals,
            "candidate_mad": cand_mad,
            "baseline_median": base_med,
            "baseline_mad": base_mad,
            "robust_sigma": _MAD_TO_SIGMA * base_mad,
            "delta_pct": delta_pct,
            "notices": extra_notices,
        },
    )


def evaluate_multi_sample(
    candidates: list[CaptureBundle],
    baselines: list[CaptureBundle],
    config: dict[str, Any] | None = None,
) -> list[CheckResult]:
    """Evaluate one or more candidate bundles against optional baseline bundles.

    Use ``n >= 2`` candidates to confirm Class B timing regressions and ``n >= 3``
    candidates to confirm Class C noisy tail regressions via median + MAD.
    """
    cfg = _merge_config(config)
    cfg_errors = _validate_config(cfg)
    if cfg_errors:
        return [
            CheckResult(
                id="perf.config.valid",
                domain=DOMAIN,
                name="Performance checker configuration",
                verdict=Verdict.INCONCLUSIVE.value,
                message=f"invalid perf configuration ({len(cfg_errors)} error(s))",
                details={"errors": cfg_errors},
            )
        ]
    if not candidates:
        return [
            CheckResult(
                id="perf.input.empty",
                domain=DOMAIN,
                name="Candidate bundles present",
                verdict=Verdict.UNKNOWN.value,
                message="no candidate capture bundles supplied",
            )
        ]

    # Missing summary.json on any candidate -> UNKNOWN (never PASS).
    missing_summary = [b.bundle_id for b in candidates if not isinstance(b.summary, dict) or not b.summary]
    if missing_summary:
        return [
            CheckResult(
                id="perf.summary.available",
                domain=DOMAIN,
                name="Summary telemetry available",
                verdict=Verdict.UNKNOWN.value,
                message="one or more candidate bundles are missing summary.json",
                details={"missing_count": len(missing_summary)},
            )
        ]

    cand_regimes = [classify_regime(b, config=cfg) for b in candidates]
    cand_metrics_list = [extract_metrics(b) for b in candidates]
    base_regimes = [classify_regime(b, config=cfg) for b in baselines if isinstance(b.summary, dict) and b.summary]
    base_metrics_list = [extract_metrics(b) for b in baselines if isinstance(b.summary, dict) and b.summary]

    results: list[CheckResult] = []

    # 1. Regime compatibility gate.
    mismatches: list[str] = []
    ref_regime = cand_regimes[0]
    for idx, reg in enumerate(cand_regimes[1:], start=1):
        for mm in _regime_mismatches(reg, ref_regime):
            mismatches.append(f"candidate[{idx}] {mm}")
    if base_regimes:
        base_ref = base_regimes[0]
        for idx, breg in enumerate(base_regimes[1:], start=1):
            for mm in _regime_mismatches(breg, base_ref):
                mismatches.append(f"baseline[{idx}] {mm}")
        for mm in _regime_mismatches(ref_regime, base_ref):
            mismatches.append(mm)

    if mismatches:
        results.append(
            CheckResult(
                id="perf.regime.compatibility",
                domain=DOMAIN,
                name="Regime compatibility",
                verdict=Verdict.INCONCLUSIVE.value,
                message=f"incompatible regimes ({len(mismatches)} mismatch(es)); skipping perf comparisons",
                details={
                    "mismatches": mismatches,
                    "candidate_regime": _compact_regime(ref_regime),
                    "baseline_regime": _compact_regime(base_regimes[0]) if base_regimes else None,
                },
            )
        )
        return results

    results.append(
        CheckResult(
            id="perf.regime.compatibility",
            domain=DOMAIN,
            name="Regime compatibility",
            verdict=Verdict.PASS.value,
            message="candidate and baseline regimes are compatible",
            details={
                "candidate_regime": _compact_regime(ref_regime),
                "baseline_regime": _compact_regime(base_regimes[0]) if base_regimes else None,
            },
        )
    )

    # 2. Workload integrity gate.
    base_ref_metrics = base_metrics_list[0] if base_metrics_list else None
    integrity_reasons: list[str] = []
    for idx, (bundle, metrics) in enumerate(zip(candidates, cand_metrics_list)):
        reasons = _check_workload_integrity(bundle, metrics, base_ref_metrics, cfg)
        for reason in reasons:
            integrity_reasons.append(f"candidate[{idx}]: {reason}" if len(candidates) > 1 else reason)

    if integrity_reasons:
        results.append(
            CheckResult(
                id="perf.workload.integrity",
                domain=DOMAIN,
                name="Workload integrity",
                verdict=Verdict.INCONCLUSIVE.value,
                message=f"workload integrity failed ({len(integrity_reasons)} reason(s)); skipping perf comparisons",
                details={"reasons": integrity_reasons},
            )
        )
        return results

    results.append(
        CheckResult(
            id="perf.workload.integrity",
            domain=DOMAIN,
            name="Workload integrity",
            verdict=Verdict.PASS.value,
            message="workload integrity checks passed",
        )
    )

    # 3. Class A structural / concurrency / cache-retention invariants (1-sample FAIL).
    results.extend(_eval_class_a_invariants(cand_metrics_list, cand_regimes, base_metrics_list, cfg))

    # 4. ReBAR checks (only when enabled).
    results.extend(_eval_rebar_checks(cand_metrics_list, base_metrics_list, cfg))

    # Collect notices for known telemetry caveats.
    startup_notices: list[str] = []
    if any(m["startup_ordering_valid"] is False for m in cand_metrics_list):
        startup_notices.append(
            "startup_barrier_end_ms > first_presented_frame_ms; startup_to_first_3d_ms excluded"
        )
    commit_notices: list[str] = []
    if any(m["host_commit_sampling_clipped"] is True for m in cand_metrics_list):
        commit_notices.append(
            "peak_host_commit_bytes sampling blind spot detected; first_nonblack_frame_host_commit_bytes used as floor"
        )

    # 5. Class B tight timing, cache hit-rate, and memory residency checks.
    class_b_specs: list[tuple[str, str, str, str, str, bool, list[str] | None]] = [
        ("perf.frametime.steady_state_p50_ms", "Steady-state P50 frame time", "steady_state_p50_ms", "ms", "lower_is_better", False, None),
        ("perf.frametime.steady_state_p95_ms", "Steady-state P95 frame time", "steady_state_p95_ms", "ms", "lower_is_better", False, None),
        ("perf.startup.first_frame_with_draws_or_dispatches_ms", "Time to first 3D frame", "first_frame_with_draws_or_dispatches_ms", "ms", "lower_is_better", False, startup_notices),
        ("perf.startup.guest_pso_create_ms", "Guest PSO create CPU time", "guest_pso_create_ms", "ms", "lower_is_better", False, None),
        ("perf.startup.vk_pc_init_ms", "VkPipelineCache init time", "vk_pc_init_ms", "ms", "lower_is_better", False, None),
        ("perf.cache.vk_fb_hit_rate", "VkPipelineFeedback cache hit rate", "vk_fb_hit_rate", "ratio", "higher_is_better", False, None),
        ("perf.memory.effective_peak_host_commit_bytes", "Effective peak host commit", "effective_peak_host_commit_bytes", "bytes", "lower_is_better", True, commit_notices),
        ("perf.memory.textures_peak_bytes", "Guest texture peak bytes", "textures_peak_bytes", "bytes", "lower_is_better", True, None),
        ("perf.memory.host_peak_texture_estimated_bytes", "Host texture peak estimated bytes", "host_peak_texture_estimated_bytes", "bytes", "lower_is_better", True, None),
        ("perf.memory.inline_textures_peak_live_estimated_bytes", "Inline texture peak live bytes", "inline_textures_peak_live_estimated_bytes", "bytes", "lower_is_better", True, None),
        ("perf.memory.diag_shadow_bytes_allocated", "ShadowArena bytes allocated", "diag_shadow_bytes_allocated", "bytes", "lower_is_better", True, None),
    ]
    if ref_regime["cache_regime"] == "fully_warm":
        class_b_specs.append(
            ("perf.cache.shader_cache_hit_rate", "Shader cache hit rate", "shader_cache_hit_rate", "ratio", "higher_is_better", False, None)
        )

    for cid, cname, mkey, unit, direction, single_fail, notices in class_b_specs:
        results.append(
            _eval_delta_check(
                check_id=cid,
                name=cname,
                metric_key=mkey,
                unit=unit,
                direction=direction,
                stability_class="B",
                allow_single_sample_fail=single_fail,
                cand_metrics_list=cand_metrics_list,
                base_metrics_list=base_metrics_list,
                cfg=cfg,
                notices=notices,
            )
        )
    if ref_regime["cache_regime"] != "fully_warm":
        if ref_regime["cache_regime"] == "unknown":
            results.append(
                CheckResult(
                    id="perf.cache.shader_cache_hit_rate",
                    domain=DOMAIN,
                    name="Shader cache hit rate",
                    verdict=Verdict.UNKNOWN.value,
                    message="shader_cache_hit_rate cannot be classified on unknown cache regime",
                    details={"stability_class": "B", "cache_regime": ref_regime["cache_regime"]},
                )
            )
        else:
            results.append(
                CheckResult(
                    id="perf.cache.shader_cache_hit_rate",
                    domain=DOMAIN,
                    name="Shader cache hit rate",
                    verdict=Verdict.PASS.value,
                    message=(
                        f"shader_cache_hit_rate only enforced on fully_warm runs "
                        f"(got {ref_regime['cache_regime']})"
                    ),
                    details={"stability_class": "B", "cache_regime": ref_regime["cache_regime"]},
                )
            )

    # 6. Class C high-variance tail checks (never FAIL on a single sample).
    class_c_specs: list[tuple[str, str, str, str]] = [
        ("perf.frametime.steady_state_p99_ms", "Steady-state P99 frame time", "steady_state_p99_ms", "ms"),
        ("perf.frametime.steady_state_max_ms", "Steady-state max frame time", "steady_state_max_ms", "ms"),
        ("perf.startup.spvcache_load_ms", "SPIR-V cache load time", "spvcache_load_ms", "ms"),
        ("perf.compile.pso_demand_compile_us_total", "Total demand PSO compile time", "pso_demand_compile_us_total", "us"),
        ("perf.compile.blocked_guest_us_total", "Total guest-blocked compile stall", "blocked_guest_us_total", "us"),
    ]
    for cid, cname, mkey, unit in class_c_specs:
        results.append(
            _eval_delta_check(
                check_id=cid,
                name=cname,
                metric_key=mkey,
                unit=unit,
                direction="lower_is_better",
                stability_class="C",
                allow_single_sample_fail=False,
                cand_metrics_list=cand_metrics_list,
                base_metrics_list=base_metrics_list,
                cfg=cfg,
            )
        )

    return results


def evaluate(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None = None,
    config: dict[str, Any] | None = None,
) -> list[CheckResult]:
    """Evaluate performance and memory checks for ``candidate`` vs optional ``baseline``."""
    baselines = [baseline] if baseline is not None else []
    return evaluate_multi_sample([candidate], baselines, config=config)
