"""Unified comparison and supervised execution harness for Nyxia regression."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from . import baselines, correctness, perf, visual
from .bundle import check_bundle_completeness, load_bundle
from .contracts import (
    PRIVACY_MODE_SANITIZED,
    VALID_PRIVACY_MODES,
    CaptureBundle,
    CheckResult,
    ComparisonReport,
    Verdict,
    sanitize_text,
    utc_now_iso,
)
from .fixtures import make_synthetic_bundle, make_synthetic_summary

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024

_FULL_SYNTHETIC_STDERR = (
    "[nyxia-d3d12] frame_inspect action=init trigger_frame=Some(100) trigger_file=false "
    "trigger_after_3d_frames=None trigger_after_rt_frames=None "
    "trigger_after_rt_traversal_frames=None max_bytes=67108864 png_targets=8 "
    "exit_after_capture=true watch_tex_ids=0 watch_desc_slots=0 watch_psos=0\n"
    "[nyxia-d3d12] frame_inspect action=start frame_index=100\n"
    "[nyxia-rt-validate] tlas_builder_overlap overlap=0 outside=0 builder_subranges=4\n"
    "[nyxia-d3d12] frame_inspect action=done start_frame=100 end_frame=100 passes=4 "
    "targets=5 pngs=5 bytes_used=4096 max_bytes=67108864 truncated=false\n"
)


def _full_synthetic_summary() -> dict[str, Any]:
    """Return a clean-room synthetic summary populated for visual, correctness, and perf."""
    return make_synthetic_summary(
        elapsed_ms=240_000,
        frames_presented=2400,
        gpu_milestones={
            "command_list_submissions": 240,
            "completed_gpu_submissions": 240,
            "draw_calls": 45_000,
            "compute_dispatches": 12_000,
            "cmdlist_close_errors": 0,
            "cmdlist_reset_errors": 0,
            "draw_calls_rejected": 0,
            "compute_dispatches_rejected": 0,
            "unavailable_psos_created": 0,
            "unavailable_pso_draws_skipped": 0,
            "unavailable_pso_dispatches_skipped": 0,
            "inline_va_draws_skipped": 0,
            "inline_va_dispatches_skipped": 0,
            "unbounded_psb_bitcast_draws_skipped": 0,
            "unbounded_psb_bitcast_dispatches_skipped": 0,
            "rt_stage_gated_dispatches_skipped": 0,
            "pso_deferred_create_errors": 0,
            "diag_psb_uma_gpu_faults": 0,
            "diag_shadow_overshoot_writes": 0,
            "diag_shadow_copy_src_shadow_hits": 42,
            "diag_shadow_copy_src_guest_fallbacks": 0,
            "diag_shadow_copy_hybrid_splits": 0,
            "diag_shadow_slabs_created": 40,
            "diag_shadow_bytes_allocated": 2 * _GIB,
            "pso_demand_compile_count": 12,
            "pso_demand_compile_us_total": 1_200_000,
            "pso_demand_compile_us_max": 250_000,
            "pso_prewarm_enqueued": 1600,
            "pso_prewarm_completed": 1600,
            "pso_prewarm_dropped": 0,
            "pso_prewarm_failed": 0,
            "pso_prewarm_worker_count": 4,
        },
        host_resources={
            "peak_texture_estimated_bytes": 8 * _GIB,
            "peak_buffer_bytes": 6 * _GIB,
        },
        resource_memory_profile={
            "buffers_peak_bytes": 4 * _GIB,
            "textures_peak_bytes": 6 * _GIB,
        },
        shadow_ownership={
            "promotions": 8,
            "gap_copies": 2,
            "cpu_invalidations": 0,
            "coherent_page_invalidations": 1,
            "pre_submit_flushes": 8,
            "pre_submit_copy_bytes": 4096,
        },
        bvh_telemetry={
            "box16_tests": 1000,
            "box32_tests": 2000,
            "tri_tests": 5000,
            "tri_hits": 1200,
            "box_hits": 800,
            "invalid_nodes": 0,
            "tri_bad_or_degenerate": 0,
            "translate_invalid_nodes": 0,
            "box_inverted_bounds_rejected": 0,
            "box_hit_child_box": 500,
            "box_hit_child_tri": 300,
            "box_hit_child_instance": 10,
            "box_hit_child_other": 0,
            "box_nan_bounds_rejected": 0,
            "box_ray_bad_rejected": 0,
            "box_miss_slab": 0,
            "fva_all_read_misses": 0,
            "fva_read_misses_non_bvh": 0,
            "fva_wp_dropped_writes": 0,
            "fva_write_misses_unmapped": 0,
        },
        bvh_traversal_validate={
            "tlas_roots_inspected": 4,
            "tlas_root_unmapped": 0,
            "tlas_root_zeroed": 0,
            "tlas_root_inverted_aabb": 0,
            "tlas_box16_nodes": 2,
            "tlas_box32_nodes": 6,
            "tlas_box_inverted_aabb": 0,
            "tlas_child_unmapped": 0,
            "tlas_child_zeroed": 0,
            "instance_nodes_inspected": 12,
            "instance_node_unmapped": 0,
            "instance_node_zeroed": 0,
            "instance_xform_invalid": 0,
            "instance_mask_zero": 0,
            "instance_blas_sentinel": 0,
            "instance_blas_unmapped": 0,
            "instance_blas_zeroed": 0,
            "unique_blas_reached": 4,
            "blas_root_inverted_aabb": 0,
            "blas_box_inverted_aabb": 0,
            "blas_child_unmapped": 0,
            "blas_child_zeroed": 0,
            "blas_reachable_tri_nodes": 64,
            "blas_tri_zeroed": 0,
            "blas_tri_degenerate": 0,
        },
        bvh_validation={
            "subranges_checked": 10,
            "subranges_unchecked": 0,
            "mutated_bytes": 128,
            "populated_granules": 4,
            "nonzero_after_bytes": 128,
            "box16_child_ptrs": 2,
            "box32_child_ptrs": 6,
            "tri_child_ptrs": 64,
            "valid_child_ptrs": 72,
            "valid_box16_child_ptrs": 2,
            "valid_box32_child_ptrs": 6,
            "valid_tri_child_ptrs": 64,
            "invalid_child_ptrs": 0,
            "invalid_unsupported_tag": 0,
            "invalid_outside_sampled_window": 0,
            "invalid_arithmetic_overflow": 0,
            "invalid_outside_allocation": 0,
        },
        pipeline_cache={
            "status": "accepted",
            "load_outcome": "loaded",
            "supplied_bytes": 64 * _MIB,
            "post_init_bytes": 64 * _MIB,
            "empty_baseline_bytes": 64,
            "driver_retained_data": True,
            "replaced_with_empty": False,
        },
        shader_cache={
            "load_outcome": "loaded",
            "loaded_compiled": 1500,
            "hits": 1960,
            "misses": 40,
        },
        vk_pipeline_feedback={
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
        time_to_first_3d={
            "startup_barrier_end_ms": 2_000,
            "first_presented_frame_ms": 3_500,
            "first_frame_with_draws_or_dispatches_ms": 4_600,
            "first_nonblack_frame_ms": 6_000,
            "startup_to_first_3d_ms": 2_600,
            "first_nonblack_frame_host_commit_bytes": 16 * _GIB,
        },
        phase_timers={
            "d3d12": {
                "spvcache_load": {"count": 1, "total_us": 850_000, "max_us": 850_000},
                "vk_pipeline_cache_init": {"count": 1, "total_us": 1_040_000, "max_us": 1_040_000},
                "guest_pso_create": {"count": 1600, "total_us": 5_000_000, "max_us": 250_000},
                "queue_submit": {"count": 4800, "total_us": 5_200_000, "max_us": 40_000},
            }
        },
        frame_time_stats={
            "warmup_frames": 60,
            "streaming": {
                "count": 60,
                "p50_ms": 33.34,
                "p95_ms": 120.0,
                "p99_ms": 400.0,
                "max_ms": 900.0,
            },
            "steady_state": {
                "count": 2340,
                "p50_ms": 33.40,
                "p95_ms": 138.0,
                "p99_ms": 660.0,
                "max_ms": 1200.0,
            },
            "peak_host_commit_bytes": 16 * _GIB,
        },
        pso_lead_time={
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
        vram_residency={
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
    )


def make_full_synthetic_bundle(root_dir: Path | str) -> Path:
    """Create a complete clean-room synthetic bundle that passes all domains."""
    return make_synthetic_bundle(
        root_dir,
        summary=_full_synthetic_summary(),
        stderr_text=_FULL_SYNTHETIC_STDERR,
    )

DEFAULT_DOMAINS: tuple[str, ...] = ("visual", "correctness", "perf")
VALID_DOMAINS: frozenset[str] = frozenset({"visual", "correctness", "perf", "memory"})
VALID_MODES: frozenset[str] = frozenset({"cpu", "synthetic", "archive", "supervised-local"})

DEFAULT_TIMEOUT_S = 360.0
DEFAULT_MAX_BYTES = 201326592
DEFAULT_PNG_TARGETS = 12
DEFAULT_TRIGGER = "after-rt-traversal"
DEFAULT_TRIGGER_FRAMES = 10
DEFAULT_GRACE_SECONDS = 5.0
DEFAULT_POLL_INTERVAL_S = 0.05
DEFAULT_LOCK_FILENAME = "nyxia-regression-heavy.lock"
DEFAULT_RECOVERY_THRESHOLD = 2

MILESTONE_TRIGGER_ENV: dict[str, str] = {
    "after-3d": "NYXIA_FRAME_INSPECT_TRIGGER_AFTER_3D_FRAMES",
    "after-rt": "NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_FRAMES",
    "after-rt-traversal": "NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES",
    "frame": "NYXIA_FRAME_INSPECT_FRAME",
    "file": "NYXIA_FRAME_INSPECT_TRIGGER_FILE",
}

_STALE_ENV_PREFIXES: tuple[str, ...] = (
    "NYXIA_TRACE_",
    "NYXIA_FRAME_INSPECT_",
)
_STALE_ENV_EXACT: frozenset[str] = frozenset(
    {
        "NYXIA_UPLOAD_FORCE_FULL_FLUSH",
    }
)

_OVERSHOOT_RE = re.compile(
    r"(?:overshoot[_ ]writes?\s*[:=]\s*([1-9]\d*)|non[- ]zero\s+overshoot)",
    re.IGNORECASE,
)
_WORKER_RECOVERY_RE = re.compile(r"worker_fault_recovery", re.IGNORECASE)
_FRAME_INSPECT_DONE_RE = re.compile(r"frame_inspect.*action=done", re.IGNORECASE)


class LockError(RuntimeError):
    """Raised when the atomic GPU execution lock cannot be acquired."""


def _validate_domains(domains: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in domains:
        dom = str(item).strip().lower()
        if not dom:
            continue
        if dom not in VALID_DOMAINS:
            raise ValueError(
                f"invalid domain {item!r}; expected one of {sorted(VALID_DOMAINS)}"
            )
        if dom not in seen:
            seen.add(dom)
            cleaned.append(dom)
    if not cleaned:
        raise ValueError("at least one evaluation domain must be selected")
    return tuple(cleaned)


def _validate_privacy_mode(privacy_mode: str) -> str:
    if privacy_mode not in VALID_PRIVACY_MODES:
        raise ValueError(f"invalid privacy_mode: {privacy_mode!r}")
    return privacy_mode


def acquire_lock(lock_path: Path | str, *, tag: str = "regression-runner") -> Path:
    """Acquire an exclusive lock file atomically using ``O_CREAT | O_EXCL``."""
    target = Path(lock_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "pid": os.getpid(),
            "tag": tag,
            "created_utc": utc_now_iso(),
        },
        separators=(",", ":"),
    ).encode("utf-8")

    try:
        fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise LockError(f"execution lock is already held: {target.name}") from exc
    except OSError as exc:
        raise LockError(f"failed to acquire execution lock {target.name}: {type(exc).__name__}") from exc

    try:
        os.write(fd, payload)
    finally:
        os.close(fd)
    return target


def release_lock(lock_path: Path | str) -> None:
    """Release a lock file acquired by :func:`acquire_lock`."""
    try:
        Path(lock_path).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def build_isolated_env(
    *,
    base_env: dict[str, str] | None = None,
    frame_inspect_out: Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    png_targets: int = DEFAULT_PNG_TARGETS,
    trigger: str = DEFAULT_TRIGGER,
    trigger_frames: int = DEFAULT_TRIGGER_FRAMES,
    trigger_file: Path | str | None = None,
    exit_after_capture: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a clean subprocess environment with milestone trigger isolation."""
    if trigger not in MILESTONE_TRIGGER_ENV:
        raise ValueError(
            f"invalid trigger {trigger!r}; expected one of {sorted(MILESTONE_TRIGGER_ENV)}"
        )

    env: dict[str, str] = {}
    source = os.environ if base_env is None else base_env
    for key, value in source.items():
        if key in _STALE_ENV_EXACT:
            continue
        if any(key.startswith(prefix) for prefix in _STALE_ENV_PREFIXES):
            continue
        env[key] = value

    env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"

    if extra_env:
        for key, value in extra_env.items():
            env[str(key)] = str(value)

    if frame_inspect_out is not None:
        env["NYXIA_FRAME_INSPECT_OUT"] = str(frame_inspect_out)
    env["NYXIA_FRAME_INSPECT_MAX_BYTES"] = str(int(max_bytes))
    env["NYXIA_FRAME_INSPECT_PNG_TARGETS"] = str(int(png_targets))
    if exit_after_capture:
        env["NYXIA_FRAME_INSPECT_EXIT_AFTER_CAPTURE"] = "1"

    trigger_var = MILESTONE_TRIGGER_ENV[trigger]
    if trigger == "file":
        if trigger_file is not None:
            env[trigger_var] = str(trigger_file)
    else:
        env[trigger_var] = str(int(trigger_frames))

    return env


class FaultMonitor:
    """Streaming stderr scanner for immediate stop-on-fault termination."""

    def __init__(self, *, recovery_threshold: int = DEFAULT_RECOVERY_THRESHOLD) -> None:
        self.recovery_threshold = max(1, int(recovery_threshold))
        self.frame_inspect_done = False
        self.worker_recoveries = 0
        self.fault_reason: str | None = None
        self.fault_code: str | None = None

    def feed_line(self, line: str) -> str | None:
        """Inspect one stderr line and return a fault reason if execution must stop."""
        if _FRAME_INSPECT_DONE_RE.search(line):
            self.frame_inspect_done = True

        if self.fault_reason is not None:
            return self.fault_reason

        if "[vk-fault]" in line:
            self.fault_code = "vk_fault"
            self.fault_reason = "detected [vk-fault] marker on stderr"
            return self.fault_reason

        if "DeviceLost" in line and not self.frame_inspect_done:
            self.fault_code = "device_lost"
            self.fault_reason = "detected DeviceLost before frame_inspect action=done"
            return self.fault_reason

        if _OVERSHOOT_RE.search(line):
            self.fault_code = "overshoot_writes"
            self.fault_reason = "detected non-zero overshoot writes on stderr"
            return self.fault_reason

        if _WORKER_RECOVERY_RE.search(line) and "watchdog" not in line.lower():
            self.worker_recoveries += 1
            if self.worker_recoveries >= self.recovery_threshold:
                self.fault_code = "worker_recovery_loop"
                self.fault_reason = (
                    f"detected {self.worker_recoveries} non-watchdog worker_fault_recovery events"
                )
                return self.fault_reason

        return None


def _terminate_bounded(proc: subprocess.Popen[Any], grace_s: float = DEFAULT_GRACE_SECONDS) -> bool:
    """Attempt graceful termination, escalating to ``kill()`` after ``grace_s``."""
    if proc.poll() is not None:
        return False
    try:
        proc.terminate()
    except OSError:
        return False
    try:
        proc.wait(timeout=max(0.1, grace_s))
        return False
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=max(0.5, grace_s))
        except subprocess.TimeoutExpired:
            pass
        return True


def _merge_thresholds(
    base_thresholds: dict[str, Any] | None,
    override_thresholds: dict[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(base_thresholds, dict):
        for key, value in base_thresholds.items():
            if key == baselines.METADATA_KEY:
                continue
            merged[key] = value
    if isinstance(override_thresholds, dict):
        for key, value in override_thresholds.items():
            merged[key] = value
    return merged


def _domain_config(thresholds: dict[str, Any], domain: str) -> dict[str, Any]:
    if not thresholds:
        return {}
    nested = thresholds.get(domain)
    if isinstance(nested, dict):
        return dict(nested)
    return dict(thresholds)


def _bundle_report_meta(
    bundle: CaptureBundle,
    *,
    baseline_id: str | None = None,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
) -> dict[str, Any]:
    meta = bundle.to_summary_dict(privacy_mode=privacy_mode)
    meta["id"] = baseline_id
    return meta


def _build_error_report(
    *,
    check_id: str,
    name: str,
    message: str,
    candidate_label: str = "none",
    baseline_id: str | None = None,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
    notes: list[str] | None = None,
    extra_checks: list[CheckResult] | None = None,
    artifacts: dict[str, Any] | None = None,
) -> ComparisonReport:
    checks = list(extra_checks or [])
    checks.append(
        CheckResult(
            id=check_id,
            domain="harness",
            name=name,
            verdict=Verdict.BUILD_ERROR.value,
            message=sanitize_text(message, privacy_mode=privacy_mode),
            evidence={"target": candidate_label},
        )
    )
    baseline_meta = {"id": baseline_id, "bundle_id": baseline_id, "source_kind": "unknown"} if baseline_id else None
    candidate_meta = {"id": None, "bundle_id": candidate_label, "source_kind": "unknown"}
    return ComparisonReport.build(
        baseline=baseline_meta,
        candidate=candidate_meta,
        checks=checks,
        privacy_mode=privacy_mode,
        artifacts=artifacts,
        notes=notes,
    )


def run_compare(
    candidate_dir: Path | str,
    *,
    baseline_dir: Path | str | None = None,
    baseline_id: str | None = None,
    manifest_path: Path | str | None = None,
    domains: Sequence[str] = DEFAULT_DOMAINS,
    thresholds: dict[str, Any] | None = None,
    diff_dir: Path | str | None = None,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
    require_summary: bool = False,
    require_frame_inspect: bool = False,
    require_stderr: bool = False,
    require_pngs: bool = False,
) -> ComparisonReport:
    """Load bundles read-only and run selected domain evaluators."""
    mode = _validate_privacy_mode(privacy_mode)
    selected_domains = _validate_domains(domains)

    if baseline_id is not None and baseline_dir is not None:
        raise ValueError("specify at most one of baseline_id or baseline_dir")

    cand_path = Path(candidate_dir)
    candidate = load_bundle(cand_path)
    checks: list[CheckResult] = []
    notes: list[str] = []

    check_fi_dir = "visual" in selected_domains or require_frame_inspect
    checks.extend(
        check_bundle_completeness(
            candidate,
            require_summary=require_summary,
            require_frame_inspect=require_frame_inspect,
            require_stderr=require_stderr,
            require_pngs=require_pngs,
            check_frame_inspect_dir=check_fi_dir,
        )
    )

    baseline: CaptureBundle | None = None
    baseline_meta: dict[str, Any] | None = None
    baseline_thresholds: dict[str, Any] | None = None

    if baseline_id is not None:
        resolved_manifest = baselines.resolve_manifest_path(manifest_path)
        manifest = baselines.load_manifest(resolved_manifest)
        entry = baselines.get_baseline(manifest, baseline_id)
        if entry is None:
            raise baselines.BaselineError(f"baseline not found: {baseline_id!r}")
        integrity_checks = baselines.verify_baseline_integrity(entry)
        checks.extend(integrity_checks)
        baseline_thresholds = entry.thresholds_override
        if entry.capture_path:
            baseline = load_bundle(entry.capture_path, bundle_id=entry.id)
            baseline_meta = _bundle_report_meta(
                baseline,
                baseline_id=entry.id,
                privacy_mode=mode,
            )
            checks.extend(
                check_bundle_completeness(
                    baseline,
                    check_frame_inspect_dir=check_fi_dir,
                )
            )
        else:
            baseline_meta = {
                "id": entry.id,
                "bundle_id": entry.id,
                "source_kind": entry.source_kind,
            }
            notes.append(f"baseline {entry.id!r} has no capture_path on disk")
    elif baseline_dir is not None:
        base_path = Path(baseline_dir)
        baseline = load_bundle(base_path)
        baseline_meta = _bundle_report_meta(baseline, privacy_mode=mode)
        checks.extend(
            check_bundle_completeness(
                baseline,
                check_frame_inspect_dir=check_fi_dir,
            )
        )

    merged_thresholds = _merge_thresholds(baseline_thresholds, thresholds)

    if "visual" in selected_domains:
        vis_cfg = _domain_config(merged_thresholds, "visual")
        checks.extend(visual.evaluate(candidate, baseline, vis_cfg))

    if "correctness" in selected_domains:
        corr_cfg = _domain_config(merged_thresholds, "correctness")
        checks.extend(correctness.evaluate(candidate, baseline, corr_cfg))

    if "perf" in selected_domains or "memory" in selected_domains:
        perf_cfg = _domain_config(merged_thresholds, "perf")
        perf_checks = perf.evaluate(candidate, baseline, perf_cfg)
        if "perf" in selected_domains:
            checks.extend(perf_checks)
        else:
            checks.extend(
                c
                for c in perf_checks
                if c.domain == "memory" or c.id.startswith("perf.memory.")
            )

    artifacts: dict[str, Any] = {}
    if diff_dir is not None:
        diff_path = Path(diff_dir)
        artifacts["diff_dir"] = diff_path.name if mode == PRIVACY_MODE_SANITIZED else str(diff_path)
        if diff_path.is_dir():
            artifacts["diff_pngs"] = sorted(p.name for p in diff_path.glob("*.png") if p.is_file())

    return ComparisonReport.build(
        baseline=baseline_meta,
        candidate=_bundle_report_meta(candidate, privacy_mode=mode),
        checks=checks,
        privacy_mode=mode,
        artifacts=artifacts,
        notes=notes,
    )


def _load_run_config(config_path: Path | str | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"run config not found: {path.name}")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("run config JSON root must be an object")
    return parsed


def _resolve_command(config: dict[str, Any]) -> list[str]:
    raw_cmd = config.get("command")
    if isinstance(raw_cmd, list) and raw_cmd:
        return [str(part) for part in raw_cmd]
    exe = config.get("executable") or os.environ.get("NYXIA_REGRESSION_EXE", "").strip()
    if not exe:
        return []
    args = config.get("args")
    if isinstance(args, list):
        return [str(exe), *[str(a) for a in args]]
    env_args = os.environ.get("NYXIA_REGRESSION_ARGS", "").strip()
    if env_args:
        return [str(exe), *env_args.split()]
    return [str(exe)]


def _execute_supervised_subprocess(
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None,
    capture_dir: Path,
    timeout_s: float,
    grace_s: float = DEFAULT_GRACE_SECONDS,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    recovery_threshold: int = DEFAULT_RECOVERY_THRESHOLD,
) -> dict[str, Any]:
    """Run ``command`` once with streaming stderr stop-on-fault monitoring."""
    capture_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = capture_dir / "stdout.log"
    stderr_path = capture_dir / "stderr.log"

    monitor = FaultMonitor(recovery_threshold=recovery_threshold)
    timed_out = False
    force_killed = False
    start = time.monotonic()
    read_offset = 0
    pending_line = ""

    with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
        proc = subprocess.Popen(
            command,
            stdout=out_fh,
            stderr=err_fh,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
        )
        try:
            with stderr_path.open("rb") as tail_fh:
                while True:
                    tail_fh.seek(read_offset)
                    chunk = tail_fh.read()
                    if chunk:
                        read_offset += len(chunk)
                        decoded = pending_line + chunk.decode("utf-8", errors="replace")
                        lines = decoded.splitlines(keepends=True)
                        pending_line = ""
                        for raw_line in lines:
                            if raw_line.endswith(("\n", "\r")):
                                reason = monitor.feed_line(raw_line.rstrip("\r\n"))
                                if reason is not None:
                                    break
                            else:
                                pending_line = raw_line
                        if monitor.fault_reason is not None:
                            force_killed = _terminate_bounded(proc, grace_s=grace_s)
                            break

                    rc = proc.poll()
                    if rc is not None:
                        # Drain any final bytes written right before exit.
                        tail_fh.seek(read_offset)
                        tail_chunk = tail_fh.read()
                        if tail_chunk:
                            decoded = pending_line + tail_chunk.decode("utf-8", errors="replace")
                            pending_line = ""
                            for raw_line in decoded.splitlines():
                                monitor.feed_line(raw_line)
                        elif pending_line:
                            monitor.feed_line(pending_line)
                            pending_line = ""
                        break

                    if (time.monotonic() - start) >= timeout_s:
                        timed_out = True
                        force_killed = _terminate_bounded(proc, grace_s=grace_s)
                        break

                    time.sleep(poll_interval_s)
        finally:
            if proc.poll() is None:
                _terminate_bounded(proc, grace_s=grace_s)

    elapsed_s = time.monotonic() - start
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed_s, 3),
        "timed_out": timed_out,
        "force_killed": force_killed,
        "fault_reason": monitor.fault_reason,
        "fault_code": monitor.fault_code,
        "worker_recoveries": monitor.worker_recoveries,
        "frame_inspect_done": monitor.frame_inspect_done,
    }


def _run_synthetic(
    *,
    out_dir: Path | None,
    domains: Sequence[str],
    thresholds: dict[str, Any] | None,
    privacy_mode: str,
) -> ComparisonReport:
    if out_dir is not None:
        base_root = Path(out_dir)
        base_root.mkdir(parents=True, exist_ok=True)
        base_dir = make_full_synthetic_bundle(base_root / "baseline")
        cand_dir = make_full_synthetic_bundle(base_root / "candidate")
        return run_compare(
            cand_dir,
            baseline_dir=base_dir,
            domains=domains,
            thresholds=thresholds,
            privacy_mode=privacy_mode,
        )

    with tempfile.TemporaryDirectory(prefix="nyxia-reg-synth-") as tmp:
        tmp_root = Path(tmp)
        base_dir = make_full_synthetic_bundle(tmp_root / "baseline")
        cand_dir = make_full_synthetic_bundle(tmp_root / "candidate")
        return run_compare(
            cand_dir,
            baseline_dir=base_dir,
            domains=domains,
            thresholds=thresholds,
            privacy_mode=privacy_mode,
        )


def _run_archive(
    *,
    capture_dir: Path | None,
    baseline_id: str | None,
    baseline_dir: Path | None,
    manifest_path: Path | str | None,
    domains: Sequence[str],
    thresholds: dict[str, Any] | None,
    diff_dir: Path | str | None,
    privacy_mode: str,
) -> ComparisonReport:
    if capture_dir is None:
        return _build_error_report(
            check_id="runner.archive.missing_dir",
            name="Archive capture directory provided",
            message="archive mode requires capture_dir (via --capture-dir, --out-dir, or config capture_dir)",
            privacy_mode=privacy_mode,
        )
    if not capture_dir.is_dir():
        return _build_error_report(
            check_id="runner.archive.not_found",
            name="Archive capture directory exists",
            message=f"archive capture directory not found: {capture_dir.name}",
            candidate_label=capture_dir.name,
            privacy_mode=privacy_mode,
        )
    return run_compare(
        capture_dir,
        baseline_dir=baseline_dir,
        baseline_id=baseline_id,
        manifest_path=manifest_path,
        domains=domains,
        thresholds=thresholds,
        diff_dir=diff_dir,
        privacy_mode=privacy_mode,
    )


def run_regression(
    *,
    mode: str,
    config_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    capture_dir: Path | str | None = None,
    baseline_id: str | None = None,
    baseline_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    domains: Sequence[str] = DEFAULT_DOMAINS,
    thresholds: dict[str, Any] | None = None,
    diff_dir: Path | str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_bytes: int = DEFAULT_MAX_BYTES,
    png_targets: int = DEFAULT_PNG_TARGETS,
    trigger: str = DEFAULT_TRIGGER,
    trigger_frames: int = DEFAULT_TRIGGER_FRAMES,
    trigger_file: Path | str | None = None,
    lock_path: Path | str | None = None,
    approve_local_run: bool = False,
    dry_run: bool = False,
    privacy_mode: str = PRIVACY_MODE_SANITIZED,
) -> ComparisonReport:
    """Execute a regression run in ``cpu``, ``synthetic``, ``archive``, or ``supervised-local`` mode."""
    pm = _validate_privacy_mode(privacy_mode)
    if mode not in VALID_MODES:
        raise ValueError(f"invalid run mode {mode!r}; expected one of {sorted(VALID_MODES)}")
    selected_domains = _validate_domains(domains)

    try:
        config = _load_run_config(config_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _build_error_report(
            check_id="runner.config.invalid",
            name="Run config readable",
            message=f"failed to load run config: {exc}",
            privacy_mode=pm,
        )

    eff_baseline_id = baseline_id if baseline_id is not None else config.get("baseline_id")
    eff_baseline_dir = baseline_dir if baseline_dir is not None else config.get("baseline_dir")
    eff_manifest = manifest_path if manifest_path is not None else config.get("manifest_path")
    eff_thresholds = _merge_thresholds(config.get("thresholds"), thresholds)

    resolved_capture: Path | None = None
    if capture_dir is not None:
        resolved_capture = Path(capture_dir)
    elif config.get("capture_dir"):
        resolved_capture = Path(str(config["capture_dir"]))
    elif out_dir is not None and mode == "archive":
        resolved_capture = Path(out_dir)

    if mode == "synthetic":
        return _run_synthetic(
            out_dir=Path(out_dir) if out_dir is not None else None,
            domains=selected_domains,
            thresholds=eff_thresholds or None,
            privacy_mode=pm,
        )

    if mode == "cpu":
        if resolved_capture is not None:
            return _run_archive(
                capture_dir=resolved_capture,
                baseline_id=eff_baseline_id,
                baseline_dir=eff_baseline_dir,
                manifest_path=eff_manifest,
                domains=selected_domains,
                thresholds=eff_thresholds or None,
                diff_dir=diff_dir,
                privacy_mode=pm,
            )
        return _run_synthetic(
            out_dir=Path(out_dir) if out_dir is not None else None,
            domains=selected_domains,
            thresholds=eff_thresholds or None,
            privacy_mode=pm,
        )

    if mode == "archive":
        return _run_archive(
            capture_dir=resolved_capture,
            baseline_id=eff_baseline_id,
            baseline_dir=eff_baseline_dir,
            manifest_path=eff_manifest,
            domains=selected_domains,
            thresholds=eff_thresholds or None,
            diff_dir=diff_dir,
            privacy_mode=pm,
        )

    # mode == "supervised-local"
    command = _resolve_command(config)
    eff_lock_path = Path(
        lock_path
        or config.get("lock_path")
        or (Path(tempfile.gettempdir()) / DEFAULT_LOCK_FILENAME)
    )
    eff_out_dir = Path(out_dir) if out_dir is not None else (
        Path(str(config["out_dir"]))
        if config.get("out_dir")
        else Path(tempfile.gettempdir()) / "nyxia-regression-local"
    )
    eff_trigger = str(config.get("trigger", trigger))
    eff_trigger_frames = int(config.get("trigger_frames", trigger_frames))
    eff_max_bytes = int(config.get("max_bytes", max_bytes))
    eff_png_targets = int(config.get("png_targets", png_targets))
    eff_timeout_s = float(config.get("timeout_s", timeout_s))
    eff_grace_s = float(config.get("grace_s", DEFAULT_GRACE_SECONDS))
    eff_poll_s = float(config.get("poll_interval_s", DEFAULT_POLL_INTERVAL_S))
    eff_cwd = Path(str(config["cwd"])) if config.get("cwd") else None
    extra_env = config.get("env") if isinstance(config.get("env"), dict) else None

    if dry_run:
        if not command:
            return _build_error_report(
                check_id="runner.supervised.missing_command",
                name="Supervised command configured",
                message="supervised-local dry-run requires command/executable via --config or env",
                privacy_mode=pm,
            )
        plan_env = build_isolated_env(
            frame_inspect_out=eff_out_dir / "frame_inspect",
            max_bytes=eff_max_bytes,
            png_targets=eff_png_targets,
            trigger=eff_trigger,
            trigger_frames=eff_trigger_frames,
            trigger_file=trigger_file or config.get("trigger_file"),
            exit_after_capture=True,
            extra_env=extra_env,
        )
        trigger_env_name = MILESTONE_TRIGGER_ENV[eff_trigger]
        return ComparisonReport.build(
            baseline={"id": eff_baseline_id, "bundle_id": eff_baseline_id, "source_kind": "unknown"}
            if eff_baseline_id
            else None,
            candidate={"id": None, "bundle_id": "dry-run", "source_kind": "synthetic"},
            checks=[
                CheckResult(
                    id="runner.supervised.dry_run",
                    domain="harness",
                    name="Supervised local run plan (dry-run)",
                    verdict=Verdict.UNKNOWN.value,
                    message="dry-run validated config; no binary executed and no GPU lock acquired",
                    evidence={"target": "dry-run"},
                    details={
                        "arg_count": len(command),
                        "executable_name": Path(command[0]).name,
                        "lock_name": eff_lock_path.name,
                        "timeout_s": eff_timeout_s,
                        "trigger_env": trigger_env_name,
                        "trigger_value": plan_env.get(trigger_env_name),
                        "vk_loader_layers_disable": plan_env.get("VK_LOADER_LAYERS_DISABLE"),
                        "exit_after_capture": plan_env.get("NYXIA_FRAME_INSPECT_EXIT_AFTER_CAPTURE"),
                    },
                )
            ],
            privacy_mode=pm,
            notes=["dry-run mode: no subprocess spawned"],
        )

    # Hard approval gate for live local execution.
    if not approve_local_run:
        return _build_error_report(
            check_id="runner.supervised.approval_required",
            name="Supervised local execution approval",
            message="supervised-local mode refused: explicit --approve-local-run is required",
            privacy_mode=pm,
        )

    if not command:
        return _build_error_report(
            check_id="runner.supervised.missing_command",
            name="Supervised command configured",
            message="supervised-local mode requires command/executable via --config or env",
            privacy_mode=pm,
        )

    try:
        acquire_lock(eff_lock_path, tag="nyxia-regression-supervised")
    except LockError as exc:
        return _build_error_report(
            check_id="runner.supervised.lock_busy",
            name="Exclusive GPU execution lock",
            message=str(exc),
            privacy_mode=pm,
        )

    run_meta: dict[str, Any]
    try:
        env = build_isolated_env(
            frame_inspect_out=eff_out_dir / "frame_inspect",
            max_bytes=eff_max_bytes,
            png_targets=eff_png_targets,
            trigger=eff_trigger,
            trigger_frames=eff_trigger_frames,
            trigger_file=trigger_file or config.get("trigger_file"),
            exit_after_capture=True,
            extra_env=extra_env,
        )
        try:
            run_meta = _execute_supervised_subprocess(
                command,
                env=env,
                cwd=eff_cwd,
                capture_dir=eff_out_dir,
                timeout_s=eff_timeout_s,
                grace_s=eff_grace_s,
                poll_interval_s=eff_poll_s,
                recovery_threshold=int(
                    config.get("recovery_threshold", DEFAULT_RECOVERY_THRESHOLD)
                ),
            )
        except OSError as exc:
            return _build_error_report(
                check_id="runner.supervised.spawn_failed",
                name="Supervised subprocess launch",
                message=f"failed to launch configured executable: {type(exc).__name__}",
                privacy_mode=pm,
            )
    finally:
        release_lock(eff_lock_path)

    # Zero auto-retries: evaluate produced artifacts once and record exact outcome.
    report = run_compare(
        eff_out_dir,
        baseline_dir=eff_baseline_dir,
        baseline_id=eff_baseline_id,
        manifest_path=eff_manifest,
        domains=selected_domains,
        thresholds=eff_thresholds or None,
        diff_dir=diff_dir,
        privacy_mode=pm,
    )

    harness_checks: list[CheckResult] = []
    if run_meta["fault_reason"] is not None:
        harness_checks.append(
            CheckResult(
                id="runner.supervised.stop_on_fault",
                domain="harness",
                name="Stop-on-fault monitor",
                verdict=Verdict.FAIL.value,
                message=f"stopped immediately without retry: {run_meta['fault_reason']}",
                evidence={"target": eff_out_dir.name},
                details={
                    "fault_code": run_meta["fault_code"],
                    "returncode": run_meta["returncode"],
                    "elapsed_s": run_meta["elapsed_s"],
                    "force_killed": run_meta["force_killed"],
                    "retries": 0,
                },
            )
        )
    elif run_meta["timed_out"]:
        harness_checks.append(
            CheckResult(
                id="runner.supervised.timeout",
                domain="harness",
                name="Supervised run timeout",
                verdict=Verdict.INCONCLUSIVE.value,
                message=f"run timed out after {eff_timeout_s:.1f}s and was terminated without retry",
                evidence={"target": eff_out_dir.name},
                details={
                    "returncode": run_meta["returncode"],
                    "elapsed_s": run_meta["elapsed_s"],
                    "force_killed": run_meta["force_killed"],
                    "retries": 0,
                },
            )
        )
    elif run_meta["returncode"] != 0:
        harness_checks.append(
            CheckResult(
                id="runner.supervised.exit_code",
                domain="harness",
                name="Supervised subprocess exit code",
                verdict=Verdict.FAIL.value,
                message=f"subprocess exited with non-zero status {run_meta['returncode']} (no retry)",
                evidence={"target": eff_out_dir.name},
                details={
                    "returncode": run_meta["returncode"],
                    "elapsed_s": run_meta["elapsed_s"],
                    "retries": 0,
                },
            )
        )
    else:
        harness_checks.append(
            CheckResult(
                id="runner.supervised.execution",
                domain="harness",
                name="Supervised subprocess execution",
                verdict=Verdict.PASS.value,
                message=f"subprocess completed cleanly in {run_meta['elapsed_s']:.2f}s",
                evidence={"target": eff_out_dir.name},
                details={
                    "returncode": 0,
                    "elapsed_s": run_meta["elapsed_s"],
                    "frame_inspect_done": run_meta["frame_inspect_done"],
                    "retries": 0,
                },
            )
        )

    return ComparisonReport.build(
        baseline=report.baseline,
        candidate=report.candidate,
        checks=[*harness_checks, *report.checks],
        privacy_mode=pm,
        artifacts=report.artifacts,
        notes=report.notes,
    )


__all__ = [
    "DEFAULT_DOMAINS",
    "DEFAULT_LOCK_FILENAME",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_PNG_TARGETS",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_TRIGGER",
    "DEFAULT_TRIGGER_FRAMES",
    "FaultMonitor",
    "LockError",
    "MILESTONE_TRIGGER_ENV",
    "VALID_DOMAINS",
    "VALID_MODES",
    "acquire_lock",
    "build_isolated_env",
    "make_full_synthetic_bundle",
    "release_lock",
    "run_compare",
    "run_regression",
]
