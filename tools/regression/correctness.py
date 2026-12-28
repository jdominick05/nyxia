"""GPU, RT BVH, ShadowArena, and resource-correctness checker.

Pure Python 3 stdlib analyzer that parses ``stderr.log`` diagnostics, classifies
``DeviceLost`` and Vulkan fault events (distinguishing genuine runtime faults from
post-capture teardown and tail shutdown-window events), and evaluates absolute and
baseline-relative invariants across ``summary.json``, ``frame_inspect.json``, and
``stderr.log``.

Core invariant: missing, omitted, or unreadable evidence never produces ``PASS``.
"""

from __future__ import annotations

import re
from typing import Any

from .contracts import (
    PRIVACY_MODE_SANITIZED,
    CaptureBundle,
    CheckResult,
    MetricDelta,
    Verdict,
    sanitize_text,
)

DOMAIN_CORRECTNESS = "correctness"
_U32_MAX = 0xFFFF_FFFF
_U32_WRAP_WARN_THRESHOLD = int(_U32_MAX * 0.9)

DEFAULT_SHUTDOWN_BP_WINDOW_MS = 5000
DEFAULT_SKIP_ALLOW_DELTA = 0
DEFAULT_TRI_BAD_FAIL_PCT = 0.25
DEFAULT_MIN_TRI_HIT_RATIO = 0.5
DEFAULT_OWNERSHIP_WARN_RATIO = 1.0

_SKIP_MILESTONE_KEYS: tuple[str, ...] = (
    "unavailable_psos_created",
    "unavailable_pso_draws_skipped",
    "unavailable_pso_dispatches_skipped",
    "inline_va_draws_skipped",
    "inline_va_dispatches_skipped",
    "unbounded_psb_bitcast_draws_skipped",
    "unbounded_psb_bitcast_dispatches_skipped",
    "rt_stage_gated_dispatches_skipped",
    "pso_deferred_create_errors",
)

_CORE_SKIP_MILESTONE_KEYS: tuple[str, ...] = (
    "unavailable_pso_draws_skipped",
    "unavailable_pso_dispatches_skipped",
    "inline_va_draws_skipped",
    "inline_va_dispatches_skipped",
    "unbounded_psb_bitcast_draws_skipped",
    "unbounded_psb_bitcast_dispatches_skipped",
)

_FRAME_INSPECT_SKIP_KEYS: tuple[str, ...] = (
    "unavailable_pso_draws",
    "unavailable_pso_dispatches",
    "inline_va_draws",
    "inline_va_dispatches",
    "unbounded_psb_bitcast_draws",
    "unbounded_psb_bitcast_dispatches",
    "rt_stage_gated_dispatches",
)

_SHADOW_OWNERSHIP_KEYS: tuple[str, ...] = (
    "promotions",
    "gap_copies",
    "cpu_invalidations",
    "coherent_page_invalidations",
    "pre_submit_flushes",
    "pre_submit_copy_bytes",
)

_INVALID_CHILD_PTR_BUCKETS: tuple[str, ...] = (
    "invalid_unsupported_tag",
    "invalid_outside_sampled_window",
    "invalid_arithmetic_overflow",
    "invalid_outside_allocation",
)

_TEARDOWN_SAFE_STAGES = frozenset(
    {
        "begin_command_list",
        "create_command_list",
        "shadow_desc_reconcile_wait",
    }
)

_RUNTIME_ONLY_STAGES = frozenset({"reaper_failed", "flush_uploads", "replay"})
_POST_DONE_TEARDOWN_STAGES = _TEARDOWN_SAFE_STAGES | frozenset({"flush_uploads"})
_POST_DONE_SIGNAL_STAGES = _TEARDOWN_SAFE_STAGES | frozenset({"end_command_list", "submit"})
_POST_DONE_TEARDOWN_QUEUE_TYPES = frozenset({0, 2})

_TRUNCATION_MARKER = "...[truncated by regression bundle loader]..."

# ---------------------------------------------------------------------------
# Compiled stderr.log patterns

_VK_FAULT_HDR_RE = re.compile(
    r"\[vk-fault\]\s+site=(?P<site>[^\s:]+)"
    r"(?::\s*(?P<colon_msg>.*)|\s+(?P<kv>.*))$"
)
_VK_FAULT_ADDR_RE = re.compile(
    r"\[vk-fault\]\s+addr\[(?P<idx>\d+)\]:\s+"
    r"type=(?P<type>\S+)\s+reported=(?P<reported>0x[0-9a-fA-F]+)"
    r"(?:\s+precision=(?P<precision>0x[0-9a-fA-F]+))?"
)
_VK_FAULT_DESC_RE = re.compile(r'desc="(?P<desc>[^"]*)"')
_VK_FAULT_RES_RE = re.compile(r"\bres=(?P<res>\S+)")
_VK_FAULT_INT_KV_RE = re.compile(r"\b(?P<k>addrs|vendors|vendor_bin)=(?P<v>\d+)")

_QUEUE_DIAG_RE = re.compile(
    r"\[nyxia-d3d12\]\s+ID3D12CommandQueue::(?P<op>\S+)\s+(?P<stage>\S+)\s+"
    r"(?P<status>ok|failed):\s+queue=\{(?P<queue>[^}]*)\}(?P<rest>.*)$"
)
_QUEUE_SUPPRESSED_RE = re.compile(
    r"\[nyxia-d3d12\]\s+ID3D12CommandQueue diagnostics:\s+"
    r"further submit failure warnings suppressed(?:\s*\((?P<note>[^)]*)\))?"
)
_QUEUE_FIELD_TYPE_RE = re.compile(r"\btype=(?P<v>\d+)")
_QUEUE_FIELD_PRIO_RE = re.compile(r"\bpriority=(?P<v>-?\d+)")
_QUEUE_FIELD_FLAGS_RE = re.compile(r"\bflags=(?P<v>0x[0-9a-fA-F]+|\d+)")
_QUEUE_FIELD_NODE_RE = re.compile(r"\bnode_mask=(?P<v>0x[0-9a-fA-F]+|\d+)")
_QUEUE_FENCE_RE = re.compile(r"\bfence_value=(?P<v>\d+)")
_QUEUE_CMDLISTS_RE = re.compile(r"\bcommand_lists=(?P<v>\d+)")
_QUEUE_SEGMENTS_RE = re.compile(r"\bsegments=(?P<v>\d+)")
_QUEUE_RESUBMIT_RE = re.compile(r"\bresubmitted=(?P<v>true|false)")
_QUEUE_ERROR_RE = re.compile(r",\s*error=(?P<err>.*)$")

_SHADOW_DIAG_RE = re.compile(
    r"\[nyxia-d3d12\]\s+device_lost_shadow_diag\s+(?P<rest>.*)$"
)
_SHADOW_DIAG_KV_RE = re.compile(
    r"\b(?P<k>diag_shadow_copy_src_shadow_hits"
    r"|diag_shadow_copy_src_guest_fallbacks"
    r"|diag_shadow_copy_hybrid_splits)=(?P<v>\d+)"
)
_OWNERSHIP_BLOCK_RE = re.compile(r"\bownership=\{(?P<body>[^}]*)\}")
_INT_KV_RE = re.compile(r"\b(?P<k>[a-zA-Z0-9_]+)=(?P<v>\d+)")

_FRAME_INSPECT_RE = re.compile(
    r"\[(?:nyxia-d3d12\]\s+frame_inspect|frame_inspect\])\s+"
    r"action=(?P<action>init|start|done)\b(?P<rest>.*)$"
)
_BOOL_KV_RE = re.compile(r"\b(?P<k>[a-zA-Z0-9_]+)=(?P<v>true|false)\b")

_WORKER_FAULT_RE = re.compile(
    r"\[nyxia-kernel\]\s+worker_fault_recovery\s+"
    r"t_ms=(?P<t_ms>\d+)\s+tid=(?P<tid>\d+)\s+"
    r"code=(?P<code>0x[0-9a-fA-F]+)\s+rva=(?P<rva>0x[0-9a-fA-F]+|unknown)"
)

_TLAS_OVERLAP_RE = re.compile(
    r"\[nyxia-rt-validate\]\s+tlas_builder_overlap\s+"
    r"overlap=(?P<overlap>\d+)\s+outside=(?P<outside>\d+)\s+"
    r"builder_subranges=(?P<builder_subranges>\d+)"
)

# ---------------------------------------------------------------------------
# Small typed helpers


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _get_dict(parent: Any, key: str) -> dict[str, Any] | None:
    if not isinstance(parent, dict):
        return None
    val = parent.get(key)
    return val if isinstance(val, dict) else None


def _get_int(mapping: dict[str, Any] | None, key: str) -> int | None:
    if mapping is None:
        return None
    return _as_int(mapping.get(key))


_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")


def _redact_hex_addrs(text: str) -> str:
    return _HEX_ADDR_RE.sub("<redacted-addr>", text)


def _cfg_int(cfg: dict[str, Any], key: str, default: int, *, min_value: int = 0) -> int:
    raw = cfg.get(key)
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return raw if raw >= min_value else default
    if isinstance(raw, str):
        try:
            val = int(raw.strip())
        except ValueError:
            return default
        return val if val >= min_value else default
    return default


def _cfg_float(cfg: dict[str, Any], key: str, default: float, *, min_value: float = 0.0) -> float:
    raw = cfg.get(key)
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        try:
            val = float(raw.strip())
        except ValueError:
            return default
    else:
        return default
    if val != val or val in (float("inf"), float("-inf")) or val < min_value:
        return default
    return val


def _cfg_bool(cfg: dict[str, Any], key: str, default: bool = False) -> bool:
    raw = cfg.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw != 0
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off", ""):
            return False
    return default


def _san(text: str) -> str:
    return sanitize_text(text, privacy_mode=PRIVACY_MODE_SANITIZED)


def _check(
    check_id: str,
    name: str,
    verdict: str,
    message: str,
    *,
    bundle: CaptureBundle,
    baseline: CaptureBundle | None = None,
    mode: str = "absolute",
    evidence_sources: list[str] | None = None,
    metric: MetricDelta | None = None,
    details: dict[str, Any] | None = None,
) -> CheckResult:
    evidence: dict[str, Any] = {"target": bundle.bundle_id}
    if baseline is not None:
        evidence["baseline"] = baseline.bundle_id
    det: dict[str, Any] = {
        "mode": mode,
        "evidence_sources": list(evidence_sources or []),
    }
    if details:
        det.update(details)
    return CheckResult(
        id=check_id,
        domain=DOMAIN_CORRECTNESS,
        name=name,
        verdict=verdict,
        message=_san(message),
        metric=metric,
        evidence=evidence,
        details=det,
    )


def _cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    return config if isinstance(config, dict) else {}


def _looks_like_truncated_tail(lines: list[str], ends_with_newline: bool) -> bool:
    if not lines or ends_with_newline:
        return False
    last = lines[-1].strip()
    if not last:
        return False
    if last.count("{") > last.count("}") or last.count("[") > last.count("]"):
        return True
    if last.count('"') % 2 == 1:
        return True
    if last.endswith(("=", ",", ":", "(", "error=")):
        return True
    return False


# ---------------------------------------------------------------------------
# Structured stderr.log parser


def parse_stderr_log(stderr_text: str | None) -> dict[str, Any]:
    """Parse Nyxia/Gantry ``stderr.log`` lines into structured diagnostic records."""
    if stderr_text is None:
        return {
            "present": False,
            "empty": True,
            "line_count": 0,
            "truncated_marker": False,
            "truncated_tail": False,
            "vk_faults": [],
            "vk_fault_addrs": [],
            "has_vk_fault": False,
            "has_vk_fault_addr": False,
            "has_vk_fault_info_only": False,
            "queue_events": [],
            "queue_failures": [],
            "device_lost_events": [],
            "non_device_lost_queue_errors": [],
            "reaper_failed": False,
            "resubmitted_failure": False,
            "device_lost_shadow_diag": None,
            "frame_inspect": {
                "init_line_idx": None,
                "exit_after_capture": None,
                "start_line_idx": None,
                "done_line_idx": None,
                "done_events": [],
                "events": [],
            },
            "worker_fault_recovery": [],
            "tlas_builder_overlap": [],
            "suppressed_notices": [],
        }

    ends_with_newline = stderr_text.endswith(("\n", "\r"))
    lines = stderr_text.splitlines()
    truncated_marker = False

    vk_faults: list[dict[str, Any]] = []
    vk_fault_addrs: list[dict[str, Any]] = []
    has_vk_fault_info_only = False

    queue_events: list[dict[str, Any]] = []
    queue_failures: list[dict[str, Any]] = []
    device_lost_events: list[dict[str, Any]] = []
    non_dl_errors: list[dict[str, Any]] = []
    reaper_failed = False
    resubmitted_failure = False

    shadow_diag: dict[str, Any] | None = None

    fi_init_idx: int | None = None
    fi_exit_after_capture: bool | None = None
    fi_start_idx: int | None = None
    fi_done_idx: int | None = None
    fi_done_events: list[dict[str, Any]] = []
    fi_events: list[dict[str, Any]] = []

    worker_fault_recovery: list[dict[str, Any]] = []
    tlas_builder_overlap: list[dict[str, Any]] = []
    suppressed_notices: list[dict[str, Any]] = []

    last_t_ms: int | None = None

    for line_idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        if _TRUNCATION_MARKER in line:
            truncated_marker = True
            continue

        # Worker fault recovery (carries wall-relative t_ms).
        m_wfr = _WORKER_FAULT_RE.search(line)
        if m_wfr:
            t_ms = int(m_wfr.group("t_ms"))
            last_t_ms = t_ms
            rva_raw = m_wfr.group("rva")
            worker_fault_recovery.append(
                {
                    "line_idx": line_idx,
                    "t_ms": t_ms,
                    "tid": int(m_wfr.group("tid")),
                    "code": "0x" + m_wfr.group("code")[2:].upper(),
                    "rva": None if rva_raw == "unknown" else rva_raw,
                }
            )
            continue

        # Vulkan fault address line (check before header regex).
        m_addr = _VK_FAULT_ADDR_RE.search(line)
        if m_addr:
            addr_entry = {
                "line_idx": line_idx,
                "index": int(m_addr.group("idx")),
                "type": m_addr.group("type"),
                "reported": m_addr.group("reported"),
                "precision": m_addr.group("precision"),
            }
            vk_fault_addrs.append(addr_entry)
            if vk_faults:
                vk_faults[-1]["addr_entries"].append(addr_entry)
            continue

        # Vulkan fault header line.
        m_vf = _VK_FAULT_HDR_RE.search(line)
        if m_vf:
            site = m_vf.group("site")
            colon_msg = m_vf.group("colon_msg")
            kv = m_vf.group("kv") or ""
            if colon_msg is not None:
                informational = "VK_EXT_device_fault not enabled" in colon_msg
                if informational:
                    has_vk_fault_info_only = True
                vk_faults.append(
                    {
                        "line_idx": line_idx,
                        "site": site,
                        "res": None,
                        "desc": _san(colon_msg.strip()),
                        "addrs": None,
                        "vendors": None,
                        "vendor_bin": None,
                        "informational": informational,
                        "addr_entries": [],
                    }
                )
            else:
                m_desc = _VK_FAULT_DESC_RE.search(kv)
                m_res = _VK_FAULT_RES_RE.search(kv)
                ints = {m.group("k"): int(m.group("v")) for m in _VK_FAULT_INT_KV_RE.finditer(kv)}
                vk_faults.append(
                    {
                        "line_idx": line_idx,
                        "site": site,
                        "res": m_res.group("res") if m_res else None,
                        "desc": _san(m_desc.group("desc")) if m_desc else None,
                        "addrs": ints.get("addrs"),
                        "vendors": ints.get("vendors"),
                        "vendor_bin": ints.get("vendor_bin"),
                        "informational": False,
                        "addr_entries": [],
                    }
                )
            continue

        # Frame inspect lifecycle lines (exact emitted token: action=done).
        m_fi = _FRAME_INSPECT_RE.search(line)
        if m_fi:
            action = m_fi.group("action")
            rest = m_fi.group("rest") or ""
            bools = {m.group("k"): (m.group("v") == "true") for m in _BOOL_KV_RE.finditer(rest)}
            ints = {m.group("k"): int(m.group("v")) for m in _INT_KV_RE.finditer(rest)}
            ev: dict[str, Any] = {
                "line_idx": line_idx,
                "action": action,
                **ints,
                **bools,
            }
            fi_events.append(ev)
            if action == "init":
                if fi_init_idx is None:
                    fi_init_idx = line_idx
                if "exit_after_capture" in bools:
                    fi_exit_after_capture = bools["exit_after_capture"]
            elif action == "start":
                if fi_start_idx is None:
                    fi_start_idx = line_idx
            elif action == "done":
                if fi_done_idx is None:
                    fi_done_idx = line_idx
                fi_done_events.append(ev)
            continue

        # Queue failure suppression notice.
        m_sup = _QUEUE_SUPPRESSED_RE.search(line)
        if m_sup:
            suppressed_notices.append(
                {
                    "line_idx": line_idx,
                    "note": m_sup.group("note") or "queue_submit_failures_suppressed",
                }
            )
            continue

        # Queue diagnostic lines.
        m_q = _QUEUE_DIAG_RE.search(line)
        if m_q:
            q_body = m_q.group("queue")
            rest = m_q.group("rest") or ""
            m_qtype = _QUEUE_FIELD_TYPE_RE.search(q_body)
            m_qprio = _QUEUE_FIELD_PRIO_RE.search(q_body)
            m_qflags = _QUEUE_FIELD_FLAGS_RE.search(q_body)
            m_qnode = _QUEUE_FIELD_NODE_RE.search(q_body)
            m_fence = _QUEUE_FENCE_RE.search(rest)
            m_cls = _QUEUE_CMDLISTS_RE.search(rest)
            m_segs = _QUEUE_SEGMENTS_RE.search(rest)
            m_resub = _QUEUE_RESUBMIT_RE.search(rest)
            m_err = _QUEUE_ERROR_RE.search(rest)

            stage = m_q.group("stage")
            status = m_q.group("status")
            error_text = _san(m_err.group("err").strip()) if m_err else None
            resubmitted = (m_resub.group("v") == "true") if m_resub else None
            is_device_lost = bool(
                status == "failed" and error_text and error_text.startswith("DeviceLost")
            )

            q_ev = {
                "line_idx": line_idx,
                "op": m_q.group("op"),
                "stage": stage,
                "status": status,
                "queue_type": int(m_qtype.group("v")) if m_qtype else None,
                "priority": int(m_qprio.group("v")) if m_qprio else None,
                "flags": m_qflags.group("v") if m_qflags else None,
                "node_mask": m_qnode.group("v") if m_qnode else None,
                "fence_value": int(m_fence.group("v")) if m_fence else None,
                "command_lists": int(m_cls.group("v")) if m_cls else None,
                "segments": int(m_segs.group("v")) if m_segs else None,
                "resubmitted": resubmitted,
                "error": error_text,
                "is_device_lost": is_device_lost,
                "last_t_ms_before": last_t_ms,
            }
            queue_events.append(q_ev)
            if status == "failed":
                queue_failures.append(q_ev)
                if stage == "reaper_failed":
                    reaper_failed = True
                if resubmitted is True:
                    resubmitted_failure = True
                if is_device_lost:
                    device_lost_events.append(q_ev)
                else:
                    non_dl_errors.append(q_ev)
            continue

        # One-shot DeviceLost shadow diagnostic line.
        m_sd = _SHADOW_DIAG_RE.search(line)
        if m_sd and shadow_diag is None:
            rest = m_sd.group("rest") or ""
            counters = {m.group("k"): int(m.group("v")) for m in _SHADOW_DIAG_KV_RE.finditer(rest)}
            ownership: dict[str, int] = {}
            m_own = _OWNERSHIP_BLOCK_RE.search(rest)
            if m_own:
                ownership = {
                    m.group("k"): int(m.group("v")) for m in _INT_KV_RE.finditer(m_own.group("body"))
                }
            shadow_diag = {
                "line_idx": line_idx,
                "diag_shadow_copy_src_shadow_hits": counters.get("diag_shadow_copy_src_shadow_hits"),
                "diag_shadow_copy_src_guest_fallbacks": counters.get(
                    "diag_shadow_copy_src_guest_fallbacks"
                ),
                "diag_shadow_copy_hybrid_splits": counters.get("diag_shadow_copy_hybrid_splits"),
                "ownership": ownership,
                "bvh_present": "bvh={" in rest,
                "last_t_ms_before": last_t_ms,
            }
            continue

        # TLAS builder overlap validation snapshot.
        m_ov = _TLAS_OVERLAP_RE.search(line)
        if m_ov:
            tlas_builder_overlap.append(
                {
                    "line_idx": line_idx,
                    "overlap": int(m_ov.group("overlap")),
                    "outside": int(m_ov.group("outside")),
                    "builder_subranges": int(m_ov.group("builder_subranges")),
                }
            )
            continue

    has_vk_fault = bool(vk_fault_addrs) or any(not vf["informational"] for vf in vk_faults)

    return {
        "present": True,
        "empty": not any(line.strip() for line in lines),
        "line_count": len(lines),
        "truncated_marker": truncated_marker,
        "truncated_tail": _looks_like_truncated_tail(lines, ends_with_newline),
        "vk_faults": vk_faults,
        "vk_fault_addrs": vk_fault_addrs,
        "has_vk_fault": has_vk_fault,
        "has_vk_fault_addr": bool(vk_fault_addrs),
        "has_vk_fault_info_only": has_vk_fault_info_only and not has_vk_fault,
        "queue_events": queue_events,
        "queue_failures": queue_failures,
        "device_lost_events": device_lost_events,
        "non_device_lost_queue_errors": non_dl_errors,
        "reaper_failed": reaper_failed,
        "resubmitted_failure": resubmitted_failure,
        "device_lost_shadow_diag": shadow_diag,
        "frame_inspect": {
            "init_line_idx": fi_init_idx,
            "exit_after_capture": fi_exit_after_capture,
            "start_line_idx": fi_start_idx,
            "done_line_idx": fi_done_idx,
            "done_events": fi_done_events,
            "events": fi_events,
        },
        "worker_fault_recovery": worker_fault_recovery,
        "tlas_builder_overlap": tlas_builder_overlap,
        "suppressed_notices": suppressed_notices,
    }


# ---------------------------------------------------------------------------
# Deterministic 10-step DeviceLost & GPU fault classifier


def _all_in_tail_shutdown_window(
    dl_events: list[dict[str, Any]],
    shadow_diag: dict[str, Any] | None,
    worker_fault_recovery: list[dict[str, Any]],
    *,
    elapsed_ms: int | None,
    status: Any,
    window_ms: int,
) -> bool:
    if not dl_events:
        return False

    # Direct-queue or reaper/resubmit failures never qualify as teardown.
    for ev in dl_events:
        if ev.get("stage") in _RUNTIME_ONLY_STAGES:
            return False
        if ev.get("resubmitted") is True:
            return False
        if ev.get("queue_type") != 2:
            return False
        if ev.get("stage") not in _TEARDOWN_SAFE_STAGES:
            return False

    if status != "EXITED" or elapsed_ms is None:
        return False

    tail_start_ms = elapsed_ms - window_ms
    tail_bps = [
        ev for ev in worker_fault_recovery if ev.get("code") == "0x80000003" and ev.get("t_ms", -1) >= tail_start_ms
    ]
    if not tail_bps:
        return False

    first_tail_bp_line = min(bp["line_idx"] for bp in tail_bps)
    for ev in dl_events:
        if ev["line_idx"] <= first_tail_bp_line:
            return False
    if shadow_diag is not None and shadow_diag["line_idx"] < first_tail_bp_line:
        return False
    return True


def classify_gpu_faults(
    bundle: CaptureBundle,
    parsed_log: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> CheckResult:
    """Classify GPU faults and ``DeviceLost`` events using deterministic priority rules."""
    cfg = _cfg(config)
    window_ms = _cfg_int(cfg, "shutdown_bp_window_ms", DEFAULT_SHUTDOWN_BP_WINDOW_MS)

    summary = bundle.summary if isinstance(bundle.summary, dict) else None
    has_summary = summary is not None
    stderr_present = bool(parsed_log.get("present"))

    sources: list[str] = []
    if has_summary:
        sources.append("summary.json")
    if stderr_present:
        sources.append("stderr.log")

    milestones = _get_dict(summary, "gpu_milestones")
    faults = _get_dict(summary, "faults")
    status = summary.get("status") if has_summary else None
    elapsed_ms = _get_int(summary, "elapsed_ms") if has_summary else None

    submitted = _get_int(milestones, "command_list_submissions")
    completed = _get_int(milestones, "completed_gpu_submissions")
    psb_faults = _get_int(milestones, "diag_psb_uma_gpu_faults")
    host_fault_logs = _get_int(faults, "host_fault_logs")

    has_vk_fault = bool(parsed_log.get("has_vk_fault"))
    has_vk_fault_addr = bool(parsed_log.get("has_vk_fault_addr"))
    has_vk_fault_info_only = bool(parsed_log.get("has_vk_fault_info_only"))
    dl_events: list[dict[str, Any]] = list(parsed_log.get("device_lost_events") or [])
    non_dl_errors: list[dict[str, Any]] = list(parsed_log.get("non_device_lost_queue_errors") or [])
    reaper_failed = bool(parsed_log.get("reaper_failed"))
    resubmitted_failure = bool(parsed_log.get("resubmitted_failure"))
    shadow_diag = parsed_log.get("device_lost_shadow_diag")
    fi = parsed_log.get("frame_inspect") or {}
    fi_done_line_idx = fi.get("done_line_idx")
    fi_exit_after_capture = fi.get("exit_after_capture")
    wfr: list[dict[str, Any]] = list(parsed_log.get("worker_fault_recovery") or [])

    base_details: dict[str, Any] = {
        "vk_fault_count": sum(1 for vf in (parsed_log.get("vk_faults") or []) if not vf.get("informational")),
        "vk_fault_addr_count": len(parsed_log.get("vk_fault_addrs") or []),
        "device_lost_event_count": len(dl_events),
        "non_device_lost_error_count": len(non_dl_errors),
        "shadow_diag_seen": shadow_diag is not None,
        "frame_inspect_done_line_idx": fi_done_line_idx,
        "frame_inspect_exit_after_capture": fi_exit_after_capture,
        "summary_status": status,
        "reaper_failed": reaper_failed,
        "resubmitted_failure": resubmitted_failure,
    }

    def _emit(verdict: str, classification: str, sub_class: str, message: str, extra: dict[str, Any] | None = None) -> CheckResult:
        det = dict(base_details)
        det["classification"] = classification
        det["sub_class"] = sub_class
        if extra:
            det.update(extra)
        return _check(
            "correctness.gpu.fault_classification",
            "GPU fault and DeviceLost classification",
            verdict,
            message,
            bundle=bundle,
            evidence_sources=sources,
            details=det,
        )

    # Step 0: Missing BOTH summary and stderr -> UNKNOWN.
    if not has_summary and not stderr_present:
        return _emit(
            Verdict.UNKNOWN.value,
            "missing_evidence",
            "missing_summary_and_stderr",
            "cannot classify GPU faults: both summary.json and stderr.log are missing",
        )

    # Step 1: Vulkan GPU page fault address record -> FAIL (omit raw guest addresses).
    if has_vk_fault_addr:
        first_addr = parsed_log["vk_fault_addrs"][0]
        safe_addr = {
            "line_idx": first_addr.get("line_idx"),
            "index": first_addr.get("index"),
            "type": first_addr.get("type"),
            "has_reported": bool(first_addr.get("reported")),
            "has_precision": bool(first_addr.get("precision")),
        }
        return _emit(
            Verdict.FAIL.value,
            "genuine_vk_fault",
            "runtime_gpu_page_fault",
            (
                f"GPU page fault detected in stderr.log "
                f"(type={first_addr['type']}, addrs={len(parsed_log['vk_fault_addrs'])})"
            ),
            {"first_vk_fault_addr": safe_addr},
        )

    # Step 2: Any non-informational [vk-fault] line -> FAIL (even if summary reports EXITED!).
    if has_vk_fault:
        first_vf = next(vf for vf in parsed_log["vk_faults"] if not vf.get("informational"))
        desc = _redact_hex_addrs(first_vf["desc"]) if first_vf.get("desc") else None
        safe_vf = {
            "line_idx": first_vf.get("line_idx"),
            "site": first_vf.get("site"),
            "res": first_vf.get("res"),
            "desc": desc,
            "addrs": first_vf.get("addrs"),
            "vendors": first_vf.get("vendors"),
            "vendor_bin": first_vf.get("vendor_bin"),
            "informational": first_vf.get("informational"),
        }
        label = desc or first_vf.get("site")
        return _emit(
            Verdict.FAIL.value,
            "genuine_vk_fault",
            "runtime_vk_fault",
            f"Vulkan device fault logged in stderr.log ({label})",
            {"first_vk_fault": safe_vf},
        )

    has_dl = bool(dl_events) or (shadow_diag is not None)

    # Informational "VK_EXT_device_fault not enabled" paired with DeviceLost -> unconfirmed fault (FAIL).
    if has_vk_fault_info_only and has_dl:
        return _emit(
            Verdict.FAIL.value,
            "genuine_vk_fault",
            "runtime_vk_fault_unconfirmed",
            "DeviceLost occurred with VK_EXT_device_fault unavailable; cannot rule out runtime fault",
        )

    # Step 3: PSB UMA GPU fault, host_fault_logs, or reaper/resubmit failure -> FAIL.
    if psb_faults is not None and psb_faults > 0:
        return _emit(
            Verdict.FAIL.value,
            "runtime_psb_uma_fault",
            "runtime_psb_uma_fault",
            f"summary.json reported diag_psb_uma_gpu_faults={psb_faults}",
            {"diag_psb_uma_gpu_faults": psb_faults},
        )
    if host_fault_logs is not None and host_fault_logs > 0:
        return _emit(
            Verdict.FAIL.value,
            "runtime_host_fault",
            "runtime_host_fault",
            f"summary.json reported faults.host_fault_logs={host_fault_logs}",
            {"host_fault_logs": host_fault_logs},
        )
    if reaper_failed or resubmitted_failure:
        return _emit(
            Verdict.FAIL.value,
            "runtime_reaper_fault",
            "reaper_or_resubmit_failed",
            "command queue reported reaper_failed or resubmitted submission failure",
        )

    # Step 4: Incomplete GPU submissions -> FAIL.
    if completed is not None and submitted is not None and completed < submitted:
        return _emit(
            Verdict.FAIL.value,
            "incomplete_gpu_submissions",
            "runtime_submission_lost",
            f"completed_gpu_submissions ({completed}) < command_list_submissions ({submitted})",
            {"completed_gpu_submissions": completed, "command_list_submissions": submitted},
        )
    if completed is not None and submitted is not None and completed > submitted:
        return _emit(
            Verdict.FAIL.value,
            "invalid_submission_count",
            "submission_counter_mismatch",
            f"completed_gpu_submissions ({completed}) > command_list_submissions ({submitted})",
            {"completed_gpu_submissions": completed, "command_list_submissions": submitted},
        )

    # Step 5: Non-DeviceLost command queue errors -> FAIL.
    if non_dl_errors:
        first_err = non_dl_errors[0]
        return _emit(
            Verdict.FAIL.value,
            "queue_non_device_lost_error",
            "queue_non_device_lost_error",
            f"non-DeviceLost queue error in {first_err['op']} {first_err['stage']}: {first_err.get('error')}",
            {"first_queue_error": first_err},
        )

    # Steps 6-8: DeviceLost classification (runtime vs post-done teardown vs shutdown window).
    if has_dl:
        if not has_summary or status in ("FAULTED", "ERROR"):
            return _emit(
                Verdict.FAIL.value,
                "runtime_device_lost",
                "runtime_submission_lost",
                "DeviceLost occurred with missing or faulted summary.json",
            )

        dl_line_indices = [ev["line_idx"] for ev in dl_events]
        if shadow_diag is not None:
            dl_line_indices.append(shadow_diag["line_idx"])

        counters_clean = (
            completed is not None
            and submitted is not None
            and completed == submitted
            and psb_faults == 0
        )

        # Case with frame_inspect action=done present.
        if fi_done_line_idx is not None:
            if any(idx < fi_done_line_idx for idx in dl_line_indices):
                return _emit(
                    Verdict.FAIL.value,
                    "runtime_device_lost",
                    "runtime_device_lost_pre_done",
                    f"DeviceLost occurred before frame_inspect action=done (line {fi_done_line_idx})",
                )
            # Strictly after frame_inspect action=done with exit_after_capture=true and clean
            # counters (completed == submitted, psb_faults == 0, zero [vk-fault]):
            # - direct/copy flush_uploads and Signal teardown stages are expected during exit.
            # - copy-queue (type=2) ExecuteCommandLists submit (resubmitted=false) can also log
            #   after summary.json has already been snapshotted at action=done (or on pre-counter
            #   lazy timeline-init failure); any pre-snapshot submit failure leaves
            #   completed < submitted and fails earlier at Step 4 (runtime_submission_lost).
            has_non_teardown_dl = any(
                ev.get("stage") in ("reaper_failed", "replay")
                or ev.get("resubmitted") is True
                or ev.get("queue_type") not in _POST_DONE_TEARDOWN_QUEUE_TYPES
                or not (
                    ev.get("stage") in _POST_DONE_TEARDOWN_STAGES
                    or (ev.get("op") == "Signal" and ev.get("stage") in _POST_DONE_SIGNAL_STAGES)
                    or (
                        ev.get("queue_type") == 2
                        and ev.get("op") == "ExecuteCommandLists"
                        and ev.get("stage") == "submit"
                    )
                )
                for ev in dl_events
            )
            if (
                all(idx > fi_done_line_idx for idx in dl_line_indices)
                and fi_exit_after_capture is True
                and counters_clean
                and not has_non_teardown_dl
            ):
                return _emit(
                    Verdict.WARN.value,
                    "teardown_device_lost",
                    "teardown_device_lost",
                    (
                        f"DeviceLost occurred strictly after frame_inspect action=done "
                        f"(line {fi_done_line_idx}) with exit_after_capture=true and clean counters"
                    ),
                )
            return _emit(
                Verdict.FAIL.value,
                "runtime_device_lost",
                "runtime_device_lost_post_done_unverified",
                "DeviceLost after frame_inspect action=done failed teardown safety invariants",
            )

        # No frame_inspect action=done: allow WARN only inside tail shutdown window.
        if counters_clean and _all_in_tail_shutdown_window(
            dl_events,
            shadow_diag,
            wfr,
            elapsed_ms=elapsed_ms,
            status=status,
            window_ms=window_ms,
        ):
            return _emit(
                Verdict.WARN.value,
                "shutdown_window_device_lost",
                "shutdown_window_device_lost",
                "DeviceLost occurred exclusively inside tail shutdown window on copy/teardown queue with clean counters",
            )

        return _emit(
            Verdict.FAIL.value,
            "runtime_device_lost",
            "runtime_device_lost_active",
            "DeviceLost occurred during active execution outside teardown/shutdown windows",
        )

    # Summary reports FAULTED/ERROR without stderr fault details.
    if has_summary and status in ("FAULTED", "ERROR"):
        return _emit(
            Verdict.FAIL.value,
            "summary_faulted_status",
            "summary_faulted_status",
            f"summary.json reported status={status}",
        )

    # Step 9: Clean summary with missing stderr.log -> UNKNOWN (never silent PASS).
    if has_summary and not stderr_present:
        return _emit(
            Verdict.UNKNOWN.value,
            "missing_stderr_log",
            "missing_stderr_log",
            "cannot prove zero [vk-fault] events: stderr.log is missing",
        )

    # Clean stderr with missing summary.json -> UNKNOWN.
    if not has_summary and stderr_present:
        return _emit(
            Verdict.UNKNOWN.value,
            "missing_summary_json",
            "missing_summary_json",
            "cannot verify submission completion or PSB faults: summary.json is missing",
        )

    # Step 10: Require core gpu_milestones counters before claiming PASS.
    missing_milestones = [
        name
        for name, val in (
            ("command_list_submissions", submitted),
            ("completed_gpu_submissions", completed),
            ("diag_psb_uma_gpu_faults", psb_faults),
        )
        if val is None
    ]
    if missing_milestones:
        return _emit(
            Verdict.UNKNOWN.value,
            "missing_telemetry",
            "missing_gpu_milestones",
            (
                "cannot prove zero GPU faults: missing or invalid summary.json "
                f"gpu_milestones field(s): {', '.join(missing_milestones)}"
            ),
            {"missing_fields": missing_milestones},
        )

    # Clean run with both summary and stderr present, required counters valid, and zero faults.
    return _emit(
        Verdict.PASS.value,
        "none",
        "none",
        "no [vk-fault], DeviceLost, queue errors, or GPU fault counters observed",
    )


# ---------------------------------------------------------------------------
# Individual correctness checks


def _check_submissions_completed(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    milestones = _get_dict(candidate.summary, "gpu_milestones")
    submitted = _get_int(milestones, "command_list_submissions")
    completed = _get_int(milestones, "completed_gpu_submissions")
    base_ms = _get_dict(baseline.summary, "gpu_milestones") if baseline is not None else None
    base_completed = _get_int(base_ms, "completed_gpu_submissions")
    if submitted is None or completed is None:
        return _check(
            "correctness.gpu.submissions_completed",
            "GPU command list submissions completed",
            Verdict.UNKNOWN.value,
            "command_list_submissions or completed_gpu_submissions missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"submitted": submitted, "completed": completed},
        )
    metric = MetricDelta(
        value=completed,
        baseline=base_completed,
        delta=(completed - base_completed) if base_completed is not None else None,
        unit="submissions",
    )
    if completed < submitted or completed > submitted:
        return _check(
            "correctness.gpu.submissions_completed",
            "GPU command list submissions completed",
            Verdict.FAIL.value,
            f"completed_gpu_submissions ({completed}) != command_list_submissions ({submitted})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
            details={"submitted": submitted, "completed": completed},
        )
    if submitted == 0:
        verdict = Verdict.FAIL.value if _cfg_bool(cfg, "require_nonzero_submissions") else Verdict.WARN.value
        return _check(
            "correctness.gpu.submissions_completed",
            "GPU command list submissions completed",
            verdict,
            "zero command list submissions recorded",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
            details={"submitted": submitted, "completed": completed},
        )
    return _check(
        "correctness.gpu.submissions_completed",
        "GPU command list submissions completed",
        Verdict.PASS.value,
        f"all {completed} GPU command list submission(s) accepted",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=metric,
        details={"submitted": submitted, "completed": completed},
    )


def _check_pair_zero(
    check_id: str,
    name: str,
    keys: tuple[str, str],
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
) -> CheckResult:
    milestones = _get_dict(candidate.summary, "gpu_milestones")
    values = {k: _get_int(milestones, k) for k in keys}
    negative = {
        k: milestones.get(k)
        for k in keys
        if milestones is not None
        and not isinstance(milestones.get(k), bool)
        and isinstance(milestones.get(k), int)
        and milestones.get(k) < 0
    }
    missing = [k for k, v in values.items() if v is None]
    nonzero = {k: v for k, v in values.items() if v is not None and v > 0}
    total = sum(v for v in values.values() if v is not None)
    metric = MetricDelta(value=total, baseline=0, delta=total, unit="count", threshold_fail=1)
    if nonzero:
        detail_str = ", ".join(f"{k}={v}" for k, v in nonzero.items())
        return _check(
            check_id,
            name,
            Verdict.FAIL.value,
            f"non-zero error/rejection counter(s): {detail_str}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
            details={"observed": values, "nonzero": nonzero, "missing_fields": missing},
        )
    if missing:
        msg = (
            f"invalid negative gpu_milestones field(s): {', '.join(sorted(negative))}"
            if negative
            else f"missing gpu_milestones field(s): {', '.join(missing)}"
        )
        det: dict[str, Any] = {"observed": values, "missing_fields": missing}
        if negative:
            det["invalid_negative_fields"] = negative
        return _check(
            check_id,
            name,
            Verdict.UNKNOWN.value,
            msg,
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details=det,
        )
    return _check(
        check_id,
        name,
        Verdict.PASS.value,
        f"all counters zero ({', '.join(keys)})",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=metric,
        details={"observed": values},
    )


def _check_skipped_ops(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    cand_ms = _get_dict(candidate.summary, "gpu_milestones")
    base_ms = _get_dict(baseline.summary, "gpu_milestones") if baseline is not None else None
    cand_fi_skips = _get_dict(candidate.frame_inspect, "skip_counter_deltas")
    base_fi_skips = (
        _get_dict(baseline.frame_inspect, "skip_counter_deltas") if baseline is not None else None
    )

    observed: dict[str, int | None] = {k: _get_int(cand_ms, k) for k in _SKIP_MILESTONE_KEYS}
    present = {k: v for k, v in observed.items() if v is not None}
    missing = [k for k, v in observed.items() if v is None]
    missing_core = [k for k in _CORE_SKIP_MILESTONE_KEYS if observed.get(k) is None]

    sources: list[str] = []
    if cand_ms is not None:
        sources.append("summary.json")
    if cand_fi_skips is not None:
        sources.append("frame_inspect.json")

    if not present or missing_core:
        return _check(
            "correctness.gpu.skipped_ops",
            "Skipped GPU operations and deferred PSO errors",
            Verdict.UNKNOWN.value,
            "core skip counters missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta" if base_ms is not None else "absolute",
            evidence_sources=sources or ["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )

    allow_delta = _cfg_int(cfg, "skip_allow_delta", DEFAULT_SKIP_ALLOW_DELTA)
    total_skips = sum(present.values())
    fi_observed = (
        {k: _get_int(cand_fi_skips, k) for k in _FRAME_INSPECT_SKIP_KEYS}
        if cand_fi_skips is not None
        else None
    )

    # Baseline-relative comparison.
    if base_ms is not None:
        base_vals = {k: _get_int(base_ms, k) for k in _SKIP_MILESTONE_KEYS}
        regressions: dict[str, dict[str, int]] = {}
        for key, cand_val in present.items():
            base_val = base_vals.get(key)
            if base_val is not None and cand_val > base_val + allow_delta:
                regressions[key] = {"candidate": cand_val, "baseline": base_val, "delta": cand_val - base_val}
        fi_regressions: dict[str, dict[str, int]] = {}
        if cand_fi_skips is not None and base_fi_skips is not None:
            for key in _FRAME_INSPECT_SKIP_KEYS:
                cv = _get_int(cand_fi_skips, key)
                bv = _get_int(base_fi_skips, key)
                if cv is not None and bv is not None and cv > bv + allow_delta:
                    fi_regressions[key] = {"candidate": cv, "baseline": bv, "delta": cv - bv}

        base_total = sum(v for v in base_vals.values() if v is not None)
        metric = MetricDelta(
            value=total_skips,
            baseline=base_total,
            delta=total_skips - base_total,
            unit="skips",
            threshold_fail=allow_delta + 1,
        )
        details: dict[str, Any] = {
            "observed": observed,
            "baseline": base_vals,
            "missing_fields": missing,
            "regressions": regressions,
        }
        if fi_observed is not None:
            details["frame_inspect_skip_deltas"] = fi_observed
            details["frame_inspect_regressions"] = fi_regressions

        if regressions or fi_regressions:
            combined = {
                **regressions,
                **{f"frame_inspect.{k}": v for k, v in fi_regressions.items()},
            }
            formatted = [
                f"{name}: {combined[name]['baseline']} -> {combined[name]['candidate']}"
                for name in sorted(combined.keys())
            ]
            return _check(
                "correctness.gpu.skipped_ops",
                "Skipped GPU operations and deferred PSO errors",
                Verdict.FAIL.value,
                f"skip counter(s) regressed vs baseline: {', '.join(formatted)}",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=sources,
                metric=metric,
                details=details,
            )
        return _check(
            "correctness.gpu.skipped_ops",
            "Skipped GPU operations and deferred PSO errors",
            Verdict.PASS.value,
            "no skip counter regressions vs baseline",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta",
            evidence_sources=sources,
            metric=metric,
            details=details,
        )

    # No baseline: warn on known non-zero skips (or FAIL if strict_skips=True).
    nonzero = {k: v for k, v in present.items() if v > 0}
    fi_nonzero = (
        {k: v for k, v in fi_observed.items() if v is not None and v > 0}
        if fi_observed is not None
        else {}
    )
    metric = MetricDelta(value=total_skips, baseline=None, delta=None, unit="skips")
    details = {
        "observed": observed,
        "missing_fields": missing,
        "nonzero": nonzero,
    }
    if fi_observed is not None:
        details["frame_inspect_skip_deltas"] = fi_observed
        details["frame_inspect_nonzero"] = fi_nonzero

    if nonzero or fi_nonzero:
        verdict = Verdict.FAIL.value if _cfg_bool(cfg, "strict_skips") else Verdict.WARN.value
        items = [f"{k}={v}" for k, v in sorted(nonzero.items())] + [
            f"frame_inspect.{k}={v}" for k, v in sorted(fi_nonzero.items())
        ]
        return _check(
            "correctness.gpu.skipped_ops",
            "Skipped GPU operations and deferred PSO errors",
            verdict,
            f"non-zero skip counter(s) without baseline: {', '.join(items)}",
            bundle=candidate,
            evidence_sources=sources,
            metric=metric,
            details=details,
        )
    return _check(
        "correctness.gpu.skipped_ops",
        "Skipped GPU operations and deferred PSO errors",
        Verdict.PASS.value,
        "all present skip counters and deferred PSO errors are zero",
        bundle=candidate,
        evidence_sources=sources,
        metric=metric,
        details=details,
    )


def _check_shadow_overshoot(candidate: CaptureBundle, baseline: CaptureBundle | None) -> CheckResult:
    milestones = _get_dict(candidate.summary, "gpu_milestones")
    val = _get_int(milestones, "diag_shadow_overshoot_writes")
    if val is None:
        return _check(
            "correctness.shadow.overshoot_writes",
            "ShadowArena overshoot writes",
            Verdict.UNKNOWN.value,
            "diag_shadow_overshoot_writes missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
        )
    metric = MetricDelta(value=val, baseline=0, delta=val, unit="writes", threshold_fail=1)
    if val > 0:
        return _check(
            "correctness.shadow.overshoot_writes",
            "ShadowArena overshoot writes",
            Verdict.FAIL.value,
            f"diag_shadow_overshoot_writes={val} (hard invariant requires 0)",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
        )
    return _check(
        "correctness.shadow.overshoot_writes",
        "ShadowArena overshoot writes",
        Verdict.PASS.value,
        "diag_shadow_overshoot_writes=0",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=metric,
    )


def _check_shadow_descriptor_coherence(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    cand_ms = _get_dict(candidate.summary, "gpu_milestones")
    cand_own = _get_dict(candidate.summary, "shadow_ownership")
    base_ms = _get_dict(baseline.summary, "gpu_milestones") if baseline is not None else None
    base_own = _get_dict(baseline.summary, "shadow_ownership") if baseline is not None else None

    guest_fb = _get_int(cand_ms, "diag_shadow_copy_src_guest_fallbacks")
    hybrid_splits = _get_int(cand_ms, "diag_shadow_copy_hybrid_splits")
    cpu_inv = _get_int(cand_own, "cpu_invalidations")

    observed = {
        "diag_shadow_copy_src_guest_fallbacks": guest_fb,
        "diag_shadow_copy_hybrid_splits": hybrid_splits,
        "shadow_ownership.cpu_invalidations": cpu_inv,
    }
    missing = [k for k, v in observed.items() if v is None]

    if guest_fb is None and hybrid_splits is None and cpu_inv is None:
        return _check(
            "correctness.shadow.descriptor_coherence",
            "ShadowArena descriptor and copy-source coherence",
            Verdict.UNKNOWN.value,
            "shadow copy coherence fields missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta" if baseline is not None else "absolute",
            evidence_sources=["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )

    if baseline is not None and (base_ms is not None or base_own is not None):
        base_obs = {
            "diag_shadow_copy_src_guest_fallbacks": _get_int(base_ms, "diag_shadow_copy_src_guest_fallbacks"),
            "diag_shadow_copy_hybrid_splits": _get_int(base_ms, "diag_shadow_copy_hybrid_splits"),
            "shadow_ownership.cpu_invalidations": _get_int(base_own, "cpu_invalidations"),
        }
        regressions = {
            k: {"candidate": observed[k], "baseline": base_obs[k]}
            for k in observed
            if observed[k] is not None and base_obs[k] is not None and observed[k] > base_obs[k]
        }
        if regressions:
            verdict = Verdict.WARN.value if _cfg_bool(cfg, "shadow_fallback_warn_only") else Verdict.FAIL.value
            return _check(
                "correctness.shadow.descriptor_coherence",
                "ShadowArena descriptor and copy-source coherence",
                verdict,
                f"shadow coherence regression vs baseline: {', '.join(sorted(regressions))}",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=["summary.json"],
                details={"observed": observed, "baseline": base_obs, "regressions": regressions},
            )
        if guest_fb is None or hybrid_splits is None:
            return _check(
                "correctness.shadow.descriptor_coherence",
                "ShadowArena descriptor and copy-source coherence",
                Verdict.UNKNOWN.value,
                "partial shadow copy coherence fields missing from summary.json",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=["summary.json"],
                details={"observed": observed, "baseline": base_obs, "missing_fields": missing},
            )
        return _check(
            "correctness.shadow.descriptor_coherence",
            "ShadowArena descriptor and copy-source coherence",
            Verdict.PASS.value,
            "shadow copy coherence counters did not regress vs baseline",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta",
            evidence_sources=["summary.json"],
            details={"observed": observed, "baseline": base_obs, "missing_fields": missing},
        )

    # Without baseline.
    fb_nonzero = (guest_fb is not None and guest_fb > 0) or (hybrid_splits is not None and hybrid_splits > 0)
    if fb_nonzero:
        verdict = Verdict.WARN.value if _cfg_bool(cfg, "shadow_fallback_warn_only") else Verdict.FAIL.value
        return _check(
            "correctness.shadow.descriptor_coherence",
            "ShadowArena descriptor and copy-source coherence",
            verdict,
            (
                f"shadow copy coherence fallbacks observed "
                f"(guest_fallbacks={guest_fb}, hybrid_splits={hybrid_splits})"
            ),
            bundle=candidate,
            evidence_sources=["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )
    if guest_fb is None or hybrid_splits is None:
        return _check(
            "correctness.shadow.descriptor_coherence",
            "ShadowArena descriptor and copy-source coherence",
            Verdict.UNKNOWN.value,
            "diag_shadow_copy_src_guest_fallbacks or diag_shadow_copy_hybrid_splits missing",
            bundle=candidate,
            evidence_sources=["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )
    if cpu_inv is not None and cpu_inv > 0:
        verdict = Verdict.FAIL.value if _cfg_bool(cfg, "strict_shadow") else Verdict.WARN.value
        return _check(
            "correctness.shadow.descriptor_coherence",
            "ShadowArena descriptor and copy-source coherence",
            verdict,
            f"shadow_ownership.cpu_invalidations={cpu_inv}",
            bundle=candidate,
            evidence_sources=["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )
    return _check(
        "correctness.shadow.descriptor_coherence",
        "ShadowArena descriptor and copy-source coherence",
        Verdict.PASS.value,
        "shadow copy fallbacks, hybrid splits, and observed CPU invalidations are zero",
        bundle=candidate,
        evidence_sources=["summary.json"],
        details={"observed": observed, "missing_fields": missing},
    )


def _check_shadow_ownership_transitions(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    cand_own = _get_dict(candidate.summary, "shadow_ownership")
    base_own = _get_dict(baseline.summary, "shadow_ownership") if baseline is not None else None
    if cand_own is None:
        return _check(
            "correctness.shadow.ownership_transitions",
            "ShadowArena ownership transitions",
            Verdict.UNKNOWN.value,
            "shadow_ownership section missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta" if baseline is not None else "absolute",
            evidence_sources=["summary.json"],
        )

    observed = {k: _get_int(cand_own, k) for k in _SHADOW_OWNERSHIP_KEYS}
    missing = [k for k, v in observed.items() if v is None]
    if missing:
        return _check(
            "correctness.shadow.ownership_transitions",
            "ShadowArena ownership transitions",
            Verdict.UNKNOWN.value,
            f"shadow_ownership missing field(s): {', '.join(missing)}",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta" if base_own is not None else "absolute",
            evidence_sources=["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )

    promotions = observed["promotions"]
    cpu_inv = observed["cpu_invalidations"]
    pre_submit_flushes = observed["pre_submit_flushes"]
    assert promotions is not None and cpu_inv is not None and pre_submit_flushes is not None

    if promotions > 0 and pre_submit_flushes == 0:
        return _check(
            "correctness.shadow.ownership_transitions",
            "ShadowArena ownership transitions",
            Verdict.FAIL.value,
            f"promotions={promotions} with pre_submit_flushes=0",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"observed": observed},
        )

    if base_own is not None:
        base_obs = {k: _get_int(base_own, k) for k in _SHADOW_OWNERSHIP_KEYS}
        base_prom = base_obs["promotions"]
        base_cpu_inv = base_obs["cpu_invalidations"]
        warn_ratio = _cfg_float(cfg, "ownership_warn_ratio", DEFAULT_OWNERSHIP_WARN_RATIO)

        if base_prom is not None and base_prom > 0 and promotions == 0:
            return _check(
                "correctness.shadow.ownership_transitions",
                "ShadowArena ownership transitions",
                Verdict.FAIL.value,
                f"shadow_ownership.promotions collapsed from {base_prom} to 0",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=["summary.json"],
                details={"observed": observed, "baseline": base_obs},
            )
        if base_cpu_inv is not None and cpu_inv > base_cpu_inv:
            return _check(
                "correctness.shadow.ownership_transitions",
                "ShadowArena ownership transitions",
                Verdict.FAIL.value,
                f"shadow_ownership.cpu_invalidations regressed ({base_cpu_inv} -> {cpu_inv})",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=["summary.json"],
                metric=MetricDelta(
                    value=cpu_inv,
                    baseline=base_cpu_inv,
                    delta=cpu_inv - base_cpu_inv,
                    unit="invalidations",
                ),
                details={"observed": observed, "baseline": base_obs},
            )
        drifts: dict[str, dict[str, int]] = {}
        for k in ("gap_copies", "coherent_page_invalidations"):
            cv = observed[k]
            bv = base_obs[k]
            if cv is not None and bv is not None and bv > 0 and cv > bv * (1.0 + warn_ratio):
                drifts[k] = {"candidate": cv, "baseline": bv}
        if drifts:
            return _check(
                "correctness.shadow.ownership_transitions",
                "ShadowArena ownership transitions",
                Verdict.WARN.value,
                f"shadow_ownership counter drift above threshold: {', '.join(sorted(drifts))}",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=["summary.json"],
                details={"observed": observed, "baseline": base_obs, "drifts": drifts},
            )
        return _check(
            "correctness.shadow.ownership_transitions",
            "ShadowArena ownership transitions",
            Verdict.PASS.value,
            "shadow_ownership telemetry present with no regressions vs baseline",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta",
            evidence_sources=["summary.json"],
            details={"observed": observed, "baseline": base_obs},
        )

    if cpu_inv > 0:
        verdict = Verdict.FAIL.value if _cfg_bool(cfg, "strict_shadow") else Verdict.WARN.value
        return _check(
            "correctness.shadow.ownership_transitions",
            "ShadowArena ownership transitions",
            verdict,
            f"shadow_ownership.cpu_invalidations={cpu_inv} without baseline",
            bundle=candidate,
            evidence_sources=["summary.json"],
            details={"observed": observed},
        )
    return _check(
        "correctness.shadow.ownership_transitions",
        "ShadowArena ownership transitions",
        Verdict.PASS.value,
        "shadow_ownership telemetry present and cpu_invalidations=0",
        bundle=candidate,
        evidence_sources=["summary.json"],
        details={"observed": observed},
    )


def _check_va_translation_misses(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    bvh = _get_dict(candidate.summary, "bvh_telemetry")
    if bvh is None:
        return _check(
            "correctness.va.translation_misses",
            "Virtual-address translation misses",
            Verdict.UNKNOWN.value,
            "bvh_telemetry missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
        )

    keys = (
        "fva_all_read_misses",
        "fva_read_misses_non_bvh",
        "fva_wp_dropped_writes",
        "fva_write_misses_unmapped",
    )
    observed = {k: _get_int(bvh, k) for k in keys}
    missing = [k for k, v in observed.items() if v is None]
    present = {k: v for k, v in observed.items() if v is not None}
    if not present:
        return _check(
            "correctness.va.translation_misses",
            "Virtual-address translation misses",
            Verdict.UNKNOWN.value,
            "FVA translation counters missing from bvh_telemetry",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"observed": observed, "missing_fields": missing},
        )

    allow_wp_drop = _cfg_bool(cfg, "allow_wp_dropped_writes", False)
    hard_nonzero = {
        k: v
        for k, v in present.items()
        if v > 0 and not (allow_wp_drop and k == "fva_wp_dropped_writes")
    }
    total = sum(present.values())
    metric = MetricDelta(value=total, baseline=0, delta=total, unit="misses", threshold_fail=1)
    if hard_nonzero:
        detail_str = ", ".join(f"{k}={v}" for k, v in sorted(hard_nonzero.items()))
        return _check(
            "correctness.va.translation_misses",
            "Virtual-address translation misses",
            Verdict.FAIL.value,
            f"non-zero VA translation miss counter(s): {detail_str}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
            details={"observed": observed, "nonzero": hard_nonzero, "missing_fields": missing},
        )

    # Check internal consistency: fva_read_misses_non_bvh == max(0, fva_all_read_misses - translate_invalid_nodes).
    all_rm = observed["fva_all_read_misses"]
    non_bvh_rm = observed["fva_read_misses_non_bvh"]
    trans_inv = _get_int(bvh, "translate_invalid_nodes")
    if all_rm is not None and non_bvh_rm is not None and trans_inv is not None:
        expected_non_bvh = max(0, all_rm - trans_inv)
        if non_bvh_rm != expected_non_bvh:
            return _check(
                "correctness.va.translation_misses",
                "Virtual-address translation misses",
                Verdict.WARN.value,
                (
                    f"fva_read_misses_non_bvh ({non_bvh_rm}) != "
                    f"max(0, fva_all_read_misses - translate_invalid_nodes) ({expected_non_bvh})"
                ),
                bundle=candidate,
                baseline=baseline,
                evidence_sources=["summary.json"],
                metric=metric,
                details={"observed": observed, "translate_invalid_nodes": trans_inv},
            )

    if allow_wp_drop and (observed["fva_wp_dropped_writes"] or 0) > 0:
        return _check(
            "correctness.va.translation_misses",
            "Virtual-address translation misses",
            Verdict.WARN.value,
            f"fva_wp_dropped_writes={observed['fva_wp_dropped_writes']} (explicitly allowed as warning)",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
            details={"observed": observed, "missing_fields": missing},
        )

    if missing:
        return _check(
            "correctness.va.translation_misses",
            "Virtual-address translation misses",
            Verdict.UNKNOWN.value,
            f"partial VA translation counter(s) missing: {', '.join(missing)}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=metric,
            details={"observed": observed, "missing_fields": missing},
        )

    return _check(
        "correctness.va.translation_misses",
        "Virtual-address translation misses",
        Verdict.PASS.value,
        "all FVA read/write miss counters are zero",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=metric,
        details={"observed": observed},
    )


def _get_bvh_telemetry_with_fallback(bundle: CaptureBundle) -> tuple[dict[str, Any] | None, str | None]:
    bvh = _get_dict(bundle.summary, "bvh_telemetry")
    if bvh is not None:
        return bvh, "summary.json"
    fi_bvh = _get_dict(bundle.frame_inspect, "bvh_telemetry")
    if fi_bvh is not None:
        return fi_bvh, "frame_inspect.json"
    return None, None


def _check_rt_tlas_roots(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    tv = _get_dict(candidate.summary, "bvh_traversal_validate")
    base_tv = _get_dict(baseline.summary, "bvh_traversal_validate") if baseline is not None else None
    if tv is None:
        return _check(
            "correctness.rt.bvh.tlas_roots",
            "RT BVH TLAS root validity",
            Verdict.UNKNOWN.value,
            "bvh_traversal_validate missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
        )

    inspected = _get_int(tv, "tlas_roots_inspected")
    defect_keys = ("tlas_root_unmapped", "tlas_root_zeroed", "tlas_root_inverted_aabb")
    defects = {k: _get_int(tv, k) for k in defect_keys}
    missing = (["tlas_roots_inspected"] if inspected is None else []) + [
        k for k, v in defects.items() if v is None
    ]
    nonzero = {k: v for k, v in defects.items() if v is not None and v > 0}
    if nonzero:
        detail_str = ", ".join(f"{k}={v}" for k, v in sorted(nonzero.items()))
        return _check(
            "correctness.rt.bvh.tlas_roots",
            "RT BVH TLAS root validity",
            Verdict.FAIL.value,
            f"invalid TLAS root counter(s): {detail_str}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"tlas_roots_inspected": inspected, "defects": defects, "missing_fields": missing},
        )
    if missing:
        return _check(
            "correctness.rt.bvh.tlas_roots",
            "RT BVH TLAS root validity",
            Verdict.UNKNOWN.value,
            f"TLAS root field(s) missing: {', '.join(missing)}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"tlas_roots_inspected": inspected, "defects": defects, "missing_fields": missing},
        )
    if base_tv is not None:
        regressions = {
            k: {"candidate": defects[k], "baseline": _get_int(base_tv, k)}
            for k in defect_keys
            if (_get_int(base_tv, k) is not None and defects[k] > _get_int(base_tv, k))
        }
        if regressions:
            return _check(
                "correctness.rt.bvh.tlas_roots",
                "RT BVH TLAS root validity",
                Verdict.FAIL.value,
                f"TLAS root defects regressed vs baseline: {', '.join(sorted(regressions))}",
                bundle=candidate,
                baseline=baseline,
                mode="baseline_delta",
                evidence_sources=["summary.json"],
                details={"tlas_roots_inspected": inspected, "defects": defects, "regressions": regressions},
            )
    if inspected == 0:
        verdict = Verdict.FAIL.value if _cfg_bool(cfg, "require_rt") else Verdict.UNKNOWN.value
        return _check(
            "correctness.rt.bvh.tlas_roots",
            "RT BVH TLAS root validity",
            verdict,
            "tlas_roots_inspected=0",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"tlas_roots_inspected": 0, "defects": defects},
        )
    return _check(
        "correctness.rt.bvh.tlas_roots",
        "RT BVH TLAS root validity",
        Verdict.PASS.value,
        f"all {inspected} inspected TLAS root(s) valid",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=MetricDelta(value=inspected, baseline=_get_int(base_tv, "tlas_roots_inspected"), unit="roots"),
        details={"tlas_roots_inspected": inspected, "defects": defects},
    )


def _check_rt_instance_validity(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    tv = _get_dict(candidate.summary, "bvh_traversal_validate")
    base_tv = _get_dict(baseline.summary, "bvh_traversal_validate") if baseline is not None else None
    if tv is None:
        return _check(
            "correctness.rt.bvh.instance_validity",
            "RT BVH InstanceNode validity",
            Verdict.UNKNOWN.value,
            "bvh_traversal_validate missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
        )

    inspected = _get_int(tv, "instance_nodes_inspected")
    required_defect_keys = (
        "instance_xform_invalid",
        "instance_mask_zero",
        "instance_blas_unmapped",
    )
    optional_defect_keys = (
        "instance_node_unmapped",
        "instance_node_zeroed",
        "instance_blas_zeroed",
    )
    defects = {k: _get_int(tv, k) for k in required_defect_keys + optional_defect_keys}
    missing = (["instance_nodes_inspected"] if inspected is None else []) + [
        k for k in required_defect_keys if defects[k] is None
    ]
    nonzero = {k: v for k, v in defects.items() if v is not None and v > 0}
    if nonzero:
        detail_str = ", ".join(f"{k}={v}" for k, v in sorted(nonzero.items()))
        return _check(
            "correctness.rt.bvh.instance_validity",
            "RT BVH InstanceNode validity",
            Verdict.FAIL.value,
            f"invalid InstanceNode counter(s): {detail_str}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"instance_nodes_inspected": inspected, "defects": defects, "missing_fields": missing},
        )
    if missing:
        return _check(
            "correctness.rt.bvh.instance_validity",
            "RT BVH InstanceNode validity",
            Verdict.UNKNOWN.value,
            f"InstanceNode field(s) missing: {', '.join(missing)}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"instance_nodes_inspected": inspected, "defects": defects, "missing_fields": missing},
        )
    if inspected == 0:
        verdict = Verdict.FAIL.value if _cfg_bool(cfg, "require_rt") else Verdict.UNKNOWN.value
        return _check(
            "correctness.rt.bvh.instance_validity",
            "RT BVH InstanceNode validity",
            verdict,
            "instance_nodes_inspected=0",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"instance_nodes_inspected": 0, "defects": defects},
        )
    return _check(
        "correctness.rt.bvh.instance_validity",
        "RT BVH InstanceNode validity",
        Verdict.PASS.value,
        f"all {inspected} inspected InstanceNode(s) valid",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=MetricDelta(
            value=inspected,
            baseline=_get_int(base_tv, "instance_nodes_inspected"),
            unit="instances",
        ),
        details={"instance_nodes_inspected": inspected, "defects": defects},
    )


def _check_rt_blas_reachability(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    tv = _get_dict(candidate.summary, "bvh_traversal_validate")
    base_tv = _get_dict(baseline.summary, "bvh_traversal_validate") if baseline is not None else None
    if tv is None:
        return _check(
            "correctness.rt.bvh.blas_reachability",
            "RT BVH BLAS reachability",
            Verdict.UNKNOWN.value,
            "bvh_traversal_validate missing from summary.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
        )

    unique_blas = _get_int(tv, "unique_blas_reached")
    tri_nodes = _get_int(tv, "blas_reachable_tri_nodes")
    tlas_inspected = _get_int(tv, "tlas_roots_inspected")
    inst_inspected = _get_int(tv, "instance_nodes_inspected")

    defect_keys = (
        "blas_root_inverted_aabb",
        "blas_box_inverted_aabb",
        "blas_child_unmapped",
        "blas_child_zeroed",
        "blas_tri_zeroed",
        "blas_tri_degenerate",
    )
    defects = {k: _get_int(tv, k) for k in defect_keys}
    nonzero = {k: v for k, v in defects.items() if v is not None and v > 0}
    if nonzero:
        detail_str = ", ".join(f"{k}={v}" for k, v in sorted(nonzero.items()))
        return _check(
            "correctness.rt.bvh.blas_reachability",
            "RT BVH BLAS reachability",
            Verdict.FAIL.value,
            f"BLAS structural defect(s): {detail_str}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"unique_blas_reached": unique_blas, "blas_reachable_tri_nodes": tri_nodes, "defects": defects},
        )
    if unique_blas is None or tri_nodes is None:
        return _check(
            "correctness.rt.bvh.blas_reachability",
            "RT BVH BLAS reachability",
            Verdict.UNKNOWN.value,
            "unique_blas_reached or blas_reachable_tri_nodes missing from bvh_traversal_validate",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            details={"unique_blas_reached": unique_blas, "blas_reachable_tri_nodes": tri_nodes},
        )
    if unique_blas == 0 or tri_nodes == 0:
        expected_rt = _cfg_bool(cfg, "require_rt") or (tlas_inspected or 0) > 0 or (inst_inspected or 0) > 0
        verdict = Verdict.FAIL.value if expected_rt else Verdict.UNKNOWN.value
        return _check(
            "correctness.rt.bvh.blas_reachability",
            "RT BVH BLAS reachability",
            verdict,
            f"unreachable BLAS/triangles (unique_blas_reached={unique_blas}, blas_reachable_tri_nodes={tri_nodes})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
            metric=MetricDelta(
                value=unique_blas,
                baseline=_get_int(base_tv, "unique_blas_reached"),
                unit="blas",
            ),
            details={"unique_blas_reached": unique_blas, "blas_reachable_tri_nodes": tri_nodes, "defects": defects},
        )
    return _check(
        "correctness.rt.bvh.blas_reachability",
        "RT BVH BLAS reachability",
        Verdict.PASS.value,
        f"reached {unique_blas} unique BLAS and {tri_nodes} triangle node(s)",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=["summary.json"],
        metric=MetricDelta(
            value=unique_blas,
            baseline=_get_int(base_tv, "unique_blas_reached"),
            unit="blas",
        ),
        details={"unique_blas_reached": unique_blas, "blas_reachable_tri_nodes": tri_nodes, "defects": defects},
    )


def _check_rt_box_hits_guard(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    bvh, src = _get_bvh_telemetry_with_fallback(candidate)
    if bvh is None or src is None:
        return _check(
            "correctness.rt.bvh.box_hits_not_sufficient_guard",
            "RT BVH box-hits-not-sufficient guard",
            Verdict.UNKNOWN.value,
            "bvh_telemetry missing from summary.json and frame_inspect.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json", "frame_inspect.json"],
        )

    box_hits = _get_int(bvh, "box_hits")
    box_hit_child_tri = _get_int(bvh, "box_hit_child_tri")
    tri_tests = _get_int(bvh, "tri_tests")
    tri_hits = _get_int(bvh, "tri_hits")
    details: dict[str, Any] = {
        "box_hits": box_hits,
        "box_hit_child_tri": box_hit_child_tri,
        "tri_tests": tri_tests,
        "tri_hits": tri_hits,
    }

    has_box_activity = (box_hits or 0) > 0 or (box_hit_child_tri or 0) > 0
    if has_box_activity:
        if tri_tests is None or tri_hits is None:
            return _check(
                "correctness.rt.bvh.box_hits_not_sufficient_guard",
                "RT BVH box-hits-not-sufficient guard",
                Verdict.UNKNOWN.value,
                "box hits observed but tri_tests/tri_hits missing; cannot verify RT correctness",
                bundle=candidate,
                baseline=baseline,
                evidence_sources=[src],
                details=details,
            )
        if tri_tests == 0 or tri_hits == 0:
            details["reason"] = "box_hits_without_triangle_hits"
            return _check(
                "correctness.rt.bvh.box_hits_not_sufficient_guard",
                "RT BVH box-hits-not-sufficient guard",
                Verdict.FAIL.value,
                (
                    f"box_hits={box_hits} box_hit_child_tri={box_hit_child_tri} "
                    f"with tri_tests={tri_tests} tri_hits={tri_hits} (box hits do not prove RT correctness)"
                ),
                bundle=candidate,
                baseline=baseline,
                evidence_sources=[src],
                metric=MetricDelta(value=tri_hits, baseline=None, unit="tri_hits"),
                details=details,
            )
        return _check(
            "correctness.rt.bvh.box_hits_not_sufficient_guard",
            "RT BVH box-hits-not-sufficient guard",
            Verdict.PASS.value,
            f"box hits backed by real triangle traversal (tri_tests={tri_tests}, tri_hits={tri_hits})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=[src],
            metric=MetricDelta(value=tri_hits, baseline=None, unit="tri_hits"),
            details=details,
        )

    if tri_hits is not None and tri_hits > 0:
        return _check(
            "correctness.rt.bvh.box_hits_not_sufficient_guard",
            "RT BVH box-hits-not-sufficient guard",
            Verdict.PASS.value,
            f"triangle intersections confirmed (tri_hits={tri_hits})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=[src],
            metric=MetricDelta(value=tri_hits, baseline=None, unit="tri_hits"),
            details=details,
        )

    verdict = Verdict.FAIL.value if _cfg_bool(cfg, "require_rt") else Verdict.UNKNOWN.value
    return _check(
        "correctness.rt.bvh.box_hits_not_sufficient_guard",
        "RT BVH box-hits-not-sufficient guard",
        verdict,
        "no BVH box or triangle traversal hits recorded",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=[src],
        details=details,
    )


def _check_rt_triangle_intersections(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
    cfg: dict[str, Any],
) -> CheckResult:
    bvh, src = _get_bvh_telemetry_with_fallback(candidate)
    if bvh is None or src is None:
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            Verdict.UNKNOWN.value,
            "bvh_telemetry missing from summary.json and frame_inspect.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json", "frame_inspect.json"],
        )

    base_bvh, _ = _get_bvh_telemetry_with_fallback(baseline) if baseline is not None else (None, None)
    tri_tests = _get_int(bvh, "tri_tests")
    tri_hits = _get_int(bvh, "tri_hits")
    tri_bad = _get_int(bvh, "tri_bad_or_degenerate")
    box_hits = _get_int(bvh, "box_hits")
    box_hit_child_tri = _get_int(bvh, "box_hit_child_tri")
    base_tri_hits = _get_int(base_bvh, "tri_hits")
    base_tri_bad = _get_int(base_bvh, "tri_bad_or_degenerate")

    if tri_tests is None or tri_hits is None:
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            Verdict.UNKNOWN.value,
            "tri_tests or tri_hits missing from bvh_telemetry",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=[src],
            details={"tri_tests": tri_tests, "tri_hits": tri_hits, "tri_bad_or_degenerate": tri_bad},
        )

    wrap_risk = any(
        v is not None and v >= _U32_WRAP_WARN_THRESHOLD
        for v in (tri_tests, tri_hits, tri_bad)
    )
    sources = [src]
    details: dict[str, Any] = {
        "tri_tests": tri_tests,
        "tri_hits": tri_hits,
        "tri_bad_or_degenerate": tri_bad,
        "u32_wraparound_risk": wrap_risk,
    }
    metric = MetricDelta(
        value=tri_hits,
        baseline=base_tri_hits,
        delta=(tri_hits - base_tri_hits) if base_tri_hits is not None else None,
        unit="tri_hits",
    )

    if tri_hits > tri_tests:
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            Verdict.FAIL.value,
            f"invalid counters: tri_hits ({tri_hits}) > tri_tests ({tri_tests})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=sources,
            metric=metric,
            details=details,
        )

    if tri_tests == 0 or tri_hits == 0:
        active = _cfg_bool(cfg, "require_rt") or (box_hits or 0) > 0 or (box_hit_child_tri or 0) > 0
        if base_tri_hits is not None and base_tri_hits > 0:
            active = True
        verdict = Verdict.FAIL.value if active else Verdict.UNKNOWN.value
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            verdict,
            f"insufficient triangle intersections (tri_tests={tri_tests}, tri_hits={tri_hits})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=sources,
            metric=metric,
            details=details,
        )

    # Baseline drop check.
    min_ratio = _cfg_float(cfg, "min_tri_hit_ratio", DEFAULT_MIN_TRI_HIT_RATIO)
    if base_tri_hits is not None and base_tri_hits > 0 and tri_hits < base_tri_hits * min_ratio:
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            Verdict.FAIL.value,
            f"tri_hits regressed vs baseline ({base_tri_hits} -> {tri_hits}, ratio={tri_hits / base_tri_hits:.2f})",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta",
            evidence_sources=sources,
            metric=metric,
            details=details,
        )

    # Bad/degenerate triangle check.
    if tri_bad is not None and tri_bad > 0:
        fail_pct = _cfg_float(cfg, "tri_bad_fail_pct", DEFAULT_TRI_BAD_FAIL_PCT)
        ratio = tri_bad / tri_tests
        details["tri_bad_ratio"] = ratio
        regressed_bad = base_tri_bad is not None and tri_bad > base_tri_bad
        verdict = Verdict.FAIL.value if (ratio >= fail_pct or regressed_bad) else Verdict.WARN.value
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            verdict,
            f"tri_bad_or_degenerate={tri_bad} ({ratio:.1%} of tri_tests)",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta" if base_tri_bad is not None else "absolute",
            evidence_sources=sources,
            metric=metric,
            details=details,
        )

    # Cross-check monotonic device-scope counter if present in both summary and frame_inspect.
    sum_bvh = _get_dict(candidate.summary, "bvh_telemetry")
    fi_bvh = _get_dict(candidate.frame_inspect, "bvh_telemetry")
    sum_hits = _get_int(sum_bvh, "tri_hits")
    fi_hits = _get_int(fi_bvh, "tri_hits")
    if sum_hits is not None and fi_hits is not None and sum_hits < fi_hits:
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            Verdict.WARN.value,
            f"monotonicity warning: summary tri_hits ({sum_hits}) < frame_inspect tri_hits ({fi_hits})",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json", "frame_inspect.json"],
            metric=metric,
            details=details,
        )

    if wrap_risk:
        return _check(
            "correctness.rt.bvh.triangle_intersections",
            "RT BVH triangle intersections",
            Verdict.WARN.value,
            "triangle intersection counters approaching u32 wraparound limit",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=sources,
            metric=metric,
            details=details,
        )

    return _check(
        "correctness.rt.bvh.triangle_intersections",
        "RT BVH triangle intersections",
        Verdict.PASS.value,
        f"tri_tests={tri_tests}, tri_hits={tri_hits}, tri_bad_or_degenerate={tri_bad}",
        bundle=candidate,
        baseline=baseline,
        mode="baseline_delta" if base_tri_hits is not None else "absolute",
        evidence_sources=sources,
        metric=metric,
        details=details,
    )


def _check_rt_inverted_aabb_guard(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
) -> CheckResult:
    bvh, bvh_src = _get_bvh_telemetry_with_fallback(candidate)
    tv = _get_dict(candidate.summary, "bvh_traversal_validate")
    if bvh is None and tv is None:
        return _check(
            "correctness.rt.bvh.inverted_aabb_guard",
            "RT BVH inverted-AABB and invalid-node guard",
            Verdict.UNKNOWN.value,
            "both bvh_telemetry and bvh_traversal_validate missing",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json"],
        )

    sources: list[str] = []
    if bvh_src is not None:
        sources.append(bvh_src)
    if tv is not None and "summary.json" not in sources:
        sources.append("summary.json")

    box_hits = _get_int(bvh, "box_hits")
    tri_tests = _get_int(bvh, "tri_tests")
    inv_rejected = _get_int(bvh, "box_inverted_bounds_rejected")
    invalid_nodes = _get_int(bvh, "invalid_nodes")
    translate_invalid = _get_int(bvh, "translate_invalid_nodes")
    nan_rejected = _get_int(bvh, "box_nan_bounds_rejected")
    ray_bad = _get_int(bvh, "box_ray_bad_rejected")

    tlas_root_inv = _get_int(tv, "tlas_root_inverted_aabb")
    tlas_box_inv = _get_int(tv, "tlas_box_inverted_aabb")
    blas_root_inv = _get_int(tv, "blas_root_inverted_aabb")
    blas_box_inv = _get_int(tv, "blas_box_inverted_aabb")

    defect_observed = {
        "invalid_nodes": invalid_nodes,
        "translate_invalid_nodes": translate_invalid,
        "box_nan_bounds_rejected": nan_rejected,
        "box_ray_bad_rejected": ray_bad,
        "tlas_root_inverted_aabb": tlas_root_inv,
        "tlas_box_inverted_aabb": tlas_box_inv,
        "blas_root_inverted_aabb": blas_root_inv,
        "blas_box_inverted_aabb": blas_box_inv,
    }
    observed = {
        "box_inverted_bounds_rejected": inv_rejected,
        **defect_observed,
    }
    defect_nonzero = {k: v for k, v in defect_observed.items() if v is not None and v > 0}
    defect_total = sum(defect_nonzero.values())
    missing = [k for k, v in observed.items() if v is None]
    has_inv_fp_risk = (
        (box_hits or 0) > 0
        and (
            ((inv_rejected or 0) > 0 and (tri_tests or 0) == 0)
            or (
                (inv_rejected is None or inv_rejected == 0)
                and (
                    (invalid_nodes or 0) > 0
                    or (tlas_root_inv or 0) > 0
                    or (tlas_box_inv or 0) > 0
                )
            )
        )
    )
    details: dict[str, Any] = {
        "observed": observed,
        "defects": defect_observed,
        "defect_total": defect_total,
        "box_inverted_bounds_rejected": inv_rejected,
        "missing_fields": missing,
        "box_hits": box_hits,
        "tri_tests": tri_tests,
        "inverted_aabb_false_positive_risk": has_inv_fp_risk,
    }

    if defect_nonzero or has_inv_fp_risk:
        detail_str = ", ".join(f"{k}={v}" for k, v in sorted(defect_nonzero.items()))
        if detail_str:
            msg = f"inverted-AABB / invalid-node defect(s): {detail_str}"
        else:
            msg = "inverted-AABB false-positive risk detected"
        if has_inv_fp_risk:
            msg += " [inverted_aabb_false_positive_risk]"
        if inv_rejected is not None and inv_rejected > 0:
            msg += f" (box_inverted_bounds_rejected={inv_rejected} tracked separately)"
        return _check(
            "correctness.rt.bvh.inverted_aabb_guard",
            "RT BVH inverted-AABB and invalid-node guard",
            Verdict.FAIL.value,
            msg,
            bundle=candidate,
            baseline=baseline,
            evidence_sources=sources,
            metric=MetricDelta(
                value=defect_total,
                baseline=0,
                delta=defect_total,
                unit="events",
                threshold_fail=1,
            ),
            details=details,
        )

    if missing:
        return _check(
            "correctness.rt.bvh.inverted_aabb_guard",
            "RT BVH inverted-AABB and invalid-node guard",
            Verdict.UNKNOWN.value,
            f"inverted-AABB / invalid-node counter(s) missing or invalid: {', '.join(missing)}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=sources,
            details=details,
        )

    if inv_rejected is not None and inv_rejected > 0:
        pass_msg = (
            f"zero inverted-AABB / invalid-node defects "
            f"(box_inverted_bounds_rejected={inv_rejected} defensive rejection(s) tracked separately)"
        )
    else:
        pass_msg = "zero inverted-AABB rejections and invalid BVH nodes"
    return _check(
        "correctness.rt.bvh.inverted_aabb_guard",
        "RT BVH inverted-AABB and invalid-node guard",
        Verdict.PASS.value,
        pass_msg,
        bundle=candidate,
        baseline=baseline,
        evidence_sources=sources,
        metric=MetricDelta(value=0, baseline=0, delta=0, unit="events", threshold_fail=1),
        details=details,
    )


def _check_rt_child_ptr_validation(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None,
) -> CheckResult:
    bv = _get_dict(candidate.summary, "bvh_validation")
    src = "summary.json"
    if bv is None:
        bv = _get_dict(candidate.frame_inspect, "bvh_validation")
        src = "frame_inspect.json"
    if bv is None:
        return _check(
            "correctness.rt.bvh.child_ptr_validation",
            "RT BVH child pointer validation",
            Verdict.UNKNOWN.value,
            "bvh_validation missing from summary.json and frame_inspect.json",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["summary.json", "frame_inspect.json"],
        )

    checked = _get_int(bv, "subranges_checked")
    unchecked = _get_int(bv, "subranges_unchecked")
    invalid = _get_int(bv, "invalid_child_ptrs")
    buckets = {k: _get_int(bv, k) for k in _INVALID_CHILD_PTR_BUCKETS}

    details: dict[str, Any] = {
        "subranges_checked": checked,
        "subranges_unchecked": unchecked,
        "invalid_child_ptrs": invalid,
        "buckets": buckets,
    }

    if invalid is not None and all(v is not None for v in buckets.values()):
        bucket_sum = sum(v for v in buckets.values() if v is not None)
        if bucket_sum != invalid:
            details["bucket_sum"] = bucket_sum
            return _check(
                "correctness.rt.bvh.child_ptr_validation",
                "RT BVH child pointer validation",
                Verdict.FAIL.value,
                f"invalid_child_ptrs ({invalid}) != sum of sub-buckets ({bucket_sum})",
                bundle=candidate,
                baseline=baseline,
                evidence_sources=[src],
                details=details,
            )

    if invalid is not None and invalid > 0:
        return _check(
            "correctness.rt.bvh.child_ptr_validation",
            "RT BVH child pointer validation",
            Verdict.FAIL.value,
            f"invalid_child_ptrs={invalid}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=[src],
            metric=MetricDelta(value=invalid, baseline=0, delta=invalid, unit="ptrs", threshold_fail=1),
            details=details,
        )
    if unchecked is not None and unchecked > 0:
        return _check(
            "correctness.rt.bvh.child_ptr_validation",
            "RT BVH child pointer validation",
            Verdict.WARN.value,
            f"subranges_unchecked={unchecked}",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=[src],
            details=details,
        )
    if checked is None or invalid is None or checked == 0:
        return _check(
            "correctness.rt.bvh.child_ptr_validation",
            "RT BVH child pointer validation",
            Verdict.UNKNOWN.value,
            "subranges_checked is zero or missing",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=[src],
            details=details,
        )
    return _check(
        "correctness.rt.bvh.child_ptr_validation",
        "RT BVH child pointer validation",
        Verdict.PASS.value,
        f"validated {checked} subrange(s) with zero invalid child pointers",
        bundle=candidate,
        baseline=baseline,
        evidence_sources=[src],
        metric=MetricDelta(value=0, baseline=0, delta=0, unit="ptrs", threshold_fail=1),
        details=details,
    )


def _check_tlas_builder_overlap(
    candidate: CaptureBundle,
    parsed_log: dict[str, Any],
    baseline: CaptureBundle | None,
    base_parsed_log: dict[str, Any] | None,
) -> CheckResult:
    snapshots: list[dict[str, Any]] = list(parsed_log.get("tlas_builder_overlap") or [])
    if not snapshots:
        return _check(
            "correctness.rt.bvh.tlas_builder_overlap",
            "RT BVH TLAS builder overlap",
            Verdict.UNKNOWN.value,
            "no tlas_builder_overlap snapshot present in stderr.log",
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["stderr.log"],
        )

    last = snapshots[-1]
    total_overlap = sum(s["overlap"] for s in snapshots)
    max_overlap = max(s["overlap"] for s in snapshots)
    overlap_snapshots = sum(1 for s in snapshots if s["overlap"] > 0)
    total_outside = sum(s["outside"] for s in snapshots)
    max_outside = max(s["outside"] for s in snapshots)

    base_snaps = list((base_parsed_log or {}).get("tlas_builder_overlap") or [])
    base_total_outside = sum(s["outside"] for s in base_snaps) if base_snaps else None
    details = {
        "last_snapshot": last,
        "snapshot_count": len(snapshots),
        "total_overlap": total_overlap,
        "max_overlap": max_overlap,
        "overlap_snapshot_count": overlap_snapshots,
        "total_outside": total_outside,
        "max_outside": max_outside,
        "baseline_outside": base_total_outside,
        "baseline_snapshot_count": len(base_snaps),
    }

    if total_overlap > 0:
        return _check(
            "correctness.rt.bvh.tlas_builder_overlap",
            "RT BVH TLAS builder overlap",
            Verdict.FAIL.value,
            (
                f"tlas_builder_overlap reported total_overlap={total_overlap} "
                f"(max={max_overlap} across {overlap_snapshots}/{len(snapshots)} snapshot(s), "
                f"total_outside={total_outside})"
            ),
            bundle=candidate,
            baseline=baseline,
            evidence_sources=["stderr.log"],
            details=details,
        )
    if base_total_outside is not None and total_outside > base_total_outside:
        return _check(
            "correctness.rt.bvh.tlas_builder_overlap",
            "RT BVH TLAS builder overlap",
            Verdict.FAIL.value,
            f"tlas_builder_overlap total outside regressed ({base_total_outside} -> {total_outside})",
            bundle=candidate,
            baseline=baseline,
            mode="baseline_delta",
            evidence_sources=["stderr.log"],
            details=details,
        )
    if total_outside > 0 and base_total_outside is None:
        return _check(
            "correctness.rt.bvh.tlas_builder_overlap",
            "RT BVH TLAS builder overlap",
            Verdict.WARN.value,
            (
                f"tlas_builder_overlap total_overlap=0 total_outside={total_outside} "
                f"across {len(snapshots)} snapshot(s) without baseline"
            ),
            bundle=candidate,
            evidence_sources=["stderr.log"],
            details=details,
        )
    return _check(
        "correctness.rt.bvh.tlas_builder_overlap",
        "RT BVH TLAS builder overlap",
        Verdict.PASS.value,
        f"tlas_builder_overlap total_overlap=0 total_outside={total_outside} across {len(snapshots)} snapshot(s)",
        bundle=candidate,
        baseline=baseline,
        mode="baseline_delta" if base_total_outside is not None else "absolute",
        evidence_sources=["stderr.log"],
        details=details,
    )


def _check_log_integrity(
    candidate: CaptureBundle,
    parsed_log: dict[str, Any],
) -> CheckResult:
    if not parsed_log.get("present"):
        return _check(
            "correctness.log.integrity",
            "Stderr log integrity",
            Verdict.UNKNOWN.value,
            "stderr.log missing; cannot verify log completeness",
            bundle=candidate,
            evidence_sources=["stderr.log"],
        )

    issues: list[str] = []
    if parsed_log.get("empty"):
        issues.append("stderr.log is empty")
    if candidate.artifacts.get("stderr_truncated") or parsed_log.get("truncated_marker"):
        issues.append("stderr.log truncated by loader size cap")
    if parsed_log.get("truncated_tail"):
        issues.append("stderr.log appears truncated mid-line")
    suppressed = parsed_log.get("suppressed_notices") or []
    if suppressed:
        issues.append(f"queue failure suppression notice present ({len(suppressed)}x)")

    details = {
        "line_count": parsed_log.get("line_count", 0),
        "empty": bool(parsed_log.get("empty")),
        "stderr_truncated": bool(
            candidate.artifacts.get("stderr_truncated") or parsed_log.get("truncated_marker")
        ),
        "truncated_tail": bool(parsed_log.get("truncated_tail")),
        "suppressed_notice_count": len(suppressed),
        "issues": issues,
    }
    if issues:
        return _check(
            "correctness.log.integrity",
            "Stderr log integrity",
            Verdict.WARN.value,
            "; ".join(issues),
            bundle=candidate,
            evidence_sources=["stderr.log"],
            details=details,
        )
    return _check(
        "correctness.log.integrity",
        "Stderr log integrity",
        Verdict.PASS.value,
        f"stderr.log complete ({details['line_count']} line(s), no suppression or truncation)",
        bundle=candidate,
        evidence_sources=["stderr.log"],
        details=details,
    )


# ---------------------------------------------------------------------------
# Uniform checker entry point


def evaluate(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None = None,
    config: dict[str, Any] | None = None,
) -> list[CheckResult]:
    """Evaluate all GPU, RT BVH, ShadowArena, VA, and log-integrity checks."""
    cfg = _cfg(config)
    parsed_log = parse_stderr_log(candidate.stderr_text)
    base_parsed_log = (
        parse_stderr_log(baseline.stderr_text)
        if baseline is not None and baseline.stderr_text is not None
        else None
    )

    return [
        classify_gpu_faults(candidate, parsed_log, cfg),
        _check_submissions_completed(candidate, baseline, cfg),
        _check_pair_zero(
            "correctness.gpu.cmdlist_errors",
            "Command list close/reset errors",
            ("cmdlist_close_errors", "cmdlist_reset_errors"),
            candidate,
            baseline,
        ),
        _check_pair_zero(
            "correctness.gpu.rejected_ops",
            "Rejected draw and dispatch calls",
            ("draw_calls_rejected", "compute_dispatches_rejected"),
            candidate,
            baseline,
        ),
        _check_skipped_ops(candidate, baseline, cfg),
        _check_shadow_overshoot(candidate, baseline),
        _check_shadow_descriptor_coherence(candidate, baseline, cfg),
        _check_va_translation_misses(candidate, baseline, cfg),
        _check_shadow_ownership_transitions(candidate, baseline, cfg),
        _check_rt_tlas_roots(candidate, baseline, cfg),
        _check_rt_instance_validity(candidate, baseline, cfg),
        _check_rt_blas_reachability(candidate, baseline, cfg),
        _check_rt_box_hits_guard(candidate, baseline, cfg),
        _check_rt_triangle_intersections(candidate, baseline, cfg),
        _check_rt_inverted_aabb_guard(candidate, baseline),
        _check_rt_child_ptr_validation(candidate, baseline),
        _check_tlas_builder_overlap(candidate, parsed_log, baseline, base_parsed_log),
        _check_log_integrity(candidate, parsed_log),
    ]
