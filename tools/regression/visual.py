"""Visual regression analyzer with semantic target matching and D1-D11 detectors.

Works with Python 3 standard library only (using ``visual_check.decode_rgba_png``).
When ``numpy`` and/or ``Pillow`` are importable locally, vectorized fast paths
accelerate large capture analysis while preserving identical semantics.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any

from .contracts import CaptureBundle, CheckResult, MetricDelta, Verdict

_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from visual_check import PngError, decode_rgba_png  # noqa: E402

try:
    import numpy as _np  # type: ignore[import-not-found]

    _HAS_NUMPY = True
except Exception:
    _np = None
    _HAS_NUMPY = False

try:
    from PIL import Image as _PIL_IMAGE  # type: ignore[import-not-found]

    _HAS_PIL = True
except Exception:
    _PIL_IMAGE = None
    _HAS_PIL = False

_DEPTH_HIGH_FORMATS = frozenset({"D32Float", "D32FloatS8Uint", "D24UnormS8Uint"})
_DEPTH_LOW_FORMATS = frozenset({"D16Unorm"})
_HDR_RGB_FORMATS = frozenset(
    {
        "R11G11B10Float",
        "R16G16B16A16Float",
        "R32G32B32A32Float",
        "R9G9B9E5Ufloat",
        "R32G32B32Float",
    }
)
_LDR_COLOR_PREFIXES = ("R8G8B8A8Unorm", "B8G8R8A8Unorm", "R10G10B10A2Unorm")
_PERIODS = (8, 16, 32, 64, 128)
_LAG_OFFSETS = (1, 2, 4, 8, 9, 16, 32, 64, 128)
_GRAPHICS_PASS_KINDS = frozenset({"graphics_pass", "graphics", "draw"})
_PERIODICITY_CROP_MAX = 256
_EPS = 1e-6

PROFILE_THRESHOLDS: dict[str, dict[str, float | None]] = {
    "deterministic": {
        "ssim_coarse_warn": 0.99,
        "ssim_coarse_fail": 0.95,
        "hist_l1_warn": 0.05,
        "hist_l1_fail": 0.15,
        "mean_lum_delta_warn": 0.02,
    },
    "checkpoint_same_cam": {
        "ssim_coarse_warn": 0.85,
        "ssim_coarse_fail": 0.65,
        "hist_l1_warn": 0.25,
        "hist_l1_fail": 0.50,
        "mean_lum_delta_warn": 0.10,
    },
    "live_dynamic": {
        "ssim_coarse_warn": 0.50,
        "ssim_coarse_fail": None,
        "hist_l1_warn": 0.60,
        "hist_l1_fail": 1.00,
        "mean_lum_delta_warn": 0.20,
    },
}


# ---------------------------------------------------------------------------
# Safe Coercion / Format / Geometry Helpers


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _is_valid_id(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _is_ldr_format(fmt: str) -> bool:
    return any(fmt.startswith(prefix) for prefix in _LDR_COLOR_PREFIXES)


def _is_screen_aspect(width: int, height: int) -> bool:
    if width <= 0 or height <= 0:
        return False
    aspect = width / max(height, 1)
    return 1.2 <= aspect <= 2.5


def _is_pow2_square(width: int, height: int) -> bool:
    return width > 0 and width == height and (width & (width - 1)) == 0


def _depth_summary_values(target: dict[str, Any]) -> dict[str, float | int] | None:
    ds = target.get("depth_summary")
    if not isinstance(ds, dict):
        return None
    min_d = ds.get("min_depth")
    max_d = ds.get("max_depth")
    if min_d is None or max_d is None or isinstance(min_d, bool) or isinstance(max_d, bool):
        return None
    try:
        min_f = float(min_d)
        max_f = float(max_d)
    except (TypeError, ValueError):
        return None
    center_d = ds.get("center_depth")
    nc0 = ds.get("non_clear_vs_0_pct", 0.0)
    nc1 = ds.get("non_clear_vs_1_pct", 0.0)
    nan_c = _safe_int(ds.get("nan_count", 0))
    inf_c = _safe_int(ds.get("inf_count", 0))
    finite_span = (
        abs(max_f - min_f) if (math.isfinite(min_f) and math.isfinite(max_f)) else 0.0
    )
    return {
        "min_depth": min_f,
        "max_depth": max_f,
        "span": finite_span,
        "center_depth": _safe_float(center_d, min_f) if center_d is not None else min_f,
        "non_clear_vs_0_pct": _safe_float(nc0, 0.0),
        "non_clear_vs_1_pct": _safe_float(nc1, 0.0),
        "nan_count": nan_c,
        "inf_count": inf_c,
        "pixel_count": _safe_int(ds.get("pixel_count", 0)),
    }


def _color_patch_summary(target: dict[str, Any]) -> dict[str, Any] | None:
    patches = target.get("patches")
    if not isinstance(patches, list) or not patches:
        return None
    max_rgb = 0.0
    mean_rgb_max_patch = 0.0
    nan_count = 0
    inf_count = 0
    pixel_count = 0
    nonzero_pct_max = 0.0
    valid_patches = 0
    for patch in patches:
        if not isinstance(patch, dict):
            continue
        stats = patch.get("stats")
        if not isinstance(stats, dict) or stats.get("kind") != "color":
            continue
        valid_patches += 1
        pixel_count += _safe_int(stats.get("pixel_count", 0))
        nan_count += _safe_int(stats.get("nan_count", 0))
        inf_count += _safe_int(stats.get("inf_count", 0))
        nonzero_pct_max = max(nonzero_pct_max, _safe_float(stats.get("nonzero_pct", 0.0)))
        mx = stats.get("max")
        if isinstance(mx, list) and len(mx) >= 3:
            rgb_vals = [
                float(v)
                for v in mx[:3]
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if rgb_vals:
                max_rgb = max(max_rgb, max(rgb_vals))
        mn = stats.get("mean")
        if isinstance(mn, list) and len(mn) >= 3:
            rgb_vals = [
                float(v)
                for v in mn[:3]
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if rgb_vals:
                mean_rgb_max_patch = max(mean_rgb_max_patch, max(rgb_vals))
    if valid_patches == 0:
        return None
    return {
        "valid_patches": valid_patches,
        "pixel_count": pixel_count,
        "max_rgb": max_rgb,
        "mean_rgb_max_patch": mean_rgb_max_patch,
        "nonzero_pct_max": nonzero_pct_max,
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def _target_nan_inf(target: dict[str, Any]) -> tuple[int, int]:
    nan_c = 0
    inf_c = 0
    ds = target.get("depth_summary")
    if isinstance(ds, dict):
        nan_c += _safe_int(ds.get("nan_count", 0))
        inf_c += _safe_int(ds.get("inf_count", 0))
    patches = target.get("patches")
    if isinstance(patches, list):
        for patch in patches:
            if not isinstance(patch, dict):
                continue
            stats = patch.get("stats")
            if isinstance(stats, dict):
                nan_c += _safe_int(stats.get("nan_count", 0))
                inf_c += _safe_int(stats.get("inf_count", 0))
    return nan_c, inf_c


def _public_target_summary(
    target: dict[str, Any],
    *,
    confidence: str = "high",
    source: str = "semantic",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "matched": True,
        "confidence": confidence,
        "source": source,
        "width": _safe_int(target.get("width", 0)),
        "height": _safe_int(target.get("height", 0)),
        "format": str(target.get("format", "unknown")),
        "role": str(target.get("role", "unknown")),
        "has_png": bool(target.get("png_file")),
        "png_file": target.get("png_file"),
    }
    if extra:
        out.update(extra)
    return out


def _unmatched_summary(confidence: str = "none", reason: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"matched": False, "confidence": confidence}
    if reason:
        out["reason"] = reason
    return out


# ---------------------------------------------------------------------------
# Semantic Resource Matching (no hardcoded tex_id or pso_ordinal)


def _resolve_targets(
    frame_inspect: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Classify frame targets semantically and return ``(public_summary, internal_refs)``."""
    truncated = bool(frame_inspect.get("truncated", False))
    raw_targets = _safe_list(frame_inspect.get("targets"))
    raw_passes = _safe_list(frame_inspect.get("passes"))
    raw_graph = _safe_list(frame_inspect.get("graph"))

    targets_by_id: dict[Any, dict[str, Any]] = {}
    targets_list: list[dict[str, Any]] = []
    for t in raw_targets:
        if not isinstance(t, dict):
            continue
        tid = t.get("tex_id")
        if _is_valid_id(tid):
            targets_by_id[tid] = t
        targets_list.append(t)

    producers: dict[Any, set[int]] = {}
    consumers: dict[Any, set[int]] = {}
    for entry in raw_graph:
        if not isinstance(entry, dict):
            continue
        tid = entry.get("tex_id")
        if not _is_valid_id(tid):
            continue
        for p_ord in _safe_list(entry.get("producers")):
            if not isinstance(p_ord, bool):
                try:
                    producers.setdefault(tid, set()).add(int(p_ord))
                except (TypeError, ValueError):
                    continue
        for c_ord in _safe_list(entry.get("consumers")):
            if not isinstance(c_ord, bool):
                try:
                    consumers.setdefault(tid, set()).add(int(c_ord))
                except (TypeError, ValueError):
                    continue

    dsv_draws: dict[Any, int] = {}
    dsv_passes: dict[Any, int] = {}
    rtv_draws: dict[Any, int] = {}
    rtv_passes: dict[Any, int] = {}
    cs_writes: dict[Any, int] = {}
    present_read_ids: set[Any] = set()
    passes_by_ord: dict[int, dict[str, Any]] = {}

    for p in raw_passes:
        if not isinstance(p, dict):
            continue
        raw_pord = p.get("pass_ordinal")
        pord = raw_pord if (isinstance(raw_pord, int) and not isinstance(raw_pord, bool)) else None
        if pord is not None:
            passes_by_ord[pord] = p
        kind = str(p.get("kind", ""))
        draws = _safe_int(p.get("draw_count", 0)) + _safe_int(p.get("indirect_count", 0))
        writes = _safe_list(p.get("writes"))
        reads = _safe_list(p.get("reads"))
        for wid in writes:
            if pord is not None and _is_valid_id(wid):
                producers.setdefault(wid, set()).add(pord)
        for rid in reads:
            if pord is not None and _is_valid_id(rid):
                consumers.setdefault(rid, set()).add(pord)
        if kind == "present":
            for rid in reads:
                if _is_valid_id(rid):
                    present_read_ids.add(rid)
        if kind == "compute":
            for wid in writes:
                if _is_valid_id(wid):
                    cs_writes[wid] = cs_writes.get(wid, 0) + 1
        if kind in _GRAPHICS_PASS_KINDS:
            dsv = p.get("dsv")
            if isinstance(dsv, dict) and _is_valid_id(dsv.get("tex_id")):
                dtid = dsv["tex_id"]
                dsv_draws[dtid] = dsv_draws.get(dtid, 0) + draws
                dsv_passes[dtid] = dsv_passes.get(dtid, 0) + 1
            for rtv in _safe_list(p.get("rtvs")):
                if isinstance(rtv, dict) and _is_valid_id(rtv.get("tex_id")):
                    rtid = rtv["tex_id"]
                    rtv_draws[rtid] = rtv_draws.get(rtid, 0) + draws
                    rtv_passes[rtid] = rtv_passes.get(rtid, 0) + 1

    # 1. presented (singleton)
    presented_t: dict[str, Any] | None = None
    presented_source = "none"
    pres_candidates = [
        t
        for t in targets_list
        if t.get("role") == "presented"
        or (_is_valid_id(t.get("tex_id")) and t.get("tex_id") in present_read_ids)
    ]
    if pres_candidates:
        pres_candidates.sort(
            key=lambda t: (
                t.get("role") == "presented",
                _is_valid_id(t.get("tex_id")) and t.get("tex_id") in present_read_ids,
                bool(t.get("png_file")),
                _safe_int(t.get("width", 0)) * _safe_int(t.get("height", 0)),
            ),
            reverse=True,
        )
        presented_t = pres_candidates[0]
        in_role = presented_t.get("role") == "presented"
        in_pass = (
            _is_valid_id(presented_t.get("tex_id"))
            and presented_t.get("tex_id") in present_read_ids
        )
        presented_source = (
            "role+present_pass" if (in_role and in_pass) else ("role" if in_role else "present_pass")
        )
    pres_res = (
        (_safe_int(presented_t.get("width", 0)), _safe_int(presented_t.get("height", 0)))
        if presented_t is not None
        else None
    )

    # 2. main_depth (singleton) — avoids unused full-res swapchain depth
    main_depth_t: dict[str, Any] | None = None
    main_depth_conf = "high"
    depth_candidates = [t for t in targets_list if t.get("role") == "depth"]
    if depth_candidates:
        any_dsv_draws = any(
            dsv_draws.get(t.get("tex_id"), 0) > 0
            for t in depth_candidates
            if _is_valid_id(t.get("tex_id"))
        )

        def _depth_rank(t: dict[str, Any]) -> tuple[Any, ...]:
            tid = t.get("tex_id") if _is_valid_id(t.get("tex_id")) else None
            w = _safe_int(t.get("width", 0))
            h = _safe_int(t.get("height", 0))
            fmt = str(t.get("format", ""))
            dsum = _depth_summary_values(t)
            span = float(dsum["span"]) if dsum is not None else 0.0
            dd = dsv_draws.get(tid, 0) if tid is not None else 0
            cons = len(consumers.get(tid, ())) if tid is not None else 0
            dp = dsv_passes.get(tid, 0) if tid is not None else 0
            if truncated and not any_dsv_draws:
                return (
                    fmt in _DEPTH_HIGH_FORMATS,
                    _is_screen_aspect(w, h),
                    span > 1e-4,
                    span,
                    cons,
                    dp,
                    w * h,
                )
            return (
                fmt in _DEPTH_HIGH_FORMATS,
                _is_screen_aspect(w, h),
                dd > 0,
                dd,
                cons,
                dp,
                w * h,
            )

        depth_candidates.sort(key=_depth_rank, reverse=True)
        main_depth_t = depth_candidates[0]
        md_tid = main_depth_t.get("tex_id") if _is_valid_id(main_depth_t.get("tex_id")) else None
        if truncated and not any_dsv_draws:
            main_depth_conf = "degraded_truncated"
        elif (
            md_tid is None
            or (dsv_draws.get(md_tid, 0) == 0 and len(consumers.get(md_tid, ())) == 0)
        ):
            main_depth_conf = "low_no_activity"

    main_depth_id = (
        main_depth_t.get("tex_id")
        if main_depth_t is not None and _is_valid_id(main_depth_t.get("tex_id"))
        else None
    )
    render_res = (
        (_safe_int(main_depth_t.get("width", 0)), _safe_int(main_depth_t.get("height", 0)))
        if main_depth_t is not None
        else pres_res
    )

    # 3. gbuffer_mrt (multi-RTV group, preferring >= 3 RTVs written alongside main_depth)
    mrt_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for p in raw_passes:
        if not isinstance(p, dict) or str(p.get("kind", "")) not in _GRAPHICS_PASS_KINDS:
            continue
        rtvs = [
            r
            for r in _safe_list(p.get("rtvs"))
            if isinstance(r, dict) and _is_valid_id(r.get("tex_id"))
        ]
        if len(rtvs) < 2:
            continue
        try:
            key = tuple(sorted(r["tex_id"] for r in rtvs))
        except TypeError:
            key = tuple(sorted((str(type(r["tex_id"]).__name__), str(r["tex_id"])) for r in rtvs))
        weight = max(_safe_int(p.get("draw_count", 0)) + _safe_int(p.get("indirect_count", 0)), 1)
        dsv = p.get("dsv")
        uses_main_depth = (
            isinstance(dsv, dict) and _is_valid_id(dsv.get("tex_id")) and dsv.get("tex_id") == main_depth_id
        )
        entry = mrt_groups.get(key)
        if entry is None:
            dims = {(_safe_int(r.get("width", 0)), _safe_int(r.get("height", 0))) for r in rtvs}
            mrt_groups[key] = {
                "ids": tuple(r["tex_id"] for r in rtvs),
                "unique_ids": {r["tex_id"] for r in rtvs},
                "rtvs": rtvs,
                "weight": weight,
                "uniform_dims": len(dims) == 1,
                "all_render_res": render_res is not None and dims == {render_res},
                "uses_main_depth": uses_main_depth,
            }
        else:
            entry["weight"] += weight
            entry["uses_main_depth"] = entry["uses_main_depth"] or uses_main_depth

    gbuffer_targets: list[dict[str, Any]] = []
    gbuffer_ids: set[Any] = set()
    if mrt_groups:
        ranked_groups = sorted(
            mrt_groups.values(),
            key=lambda g: (
                g["all_render_res"],
                g["uses_main_depth"],
                len(g["unique_ids"]) >= 3,
                g["uniform_dims"],
                len(g["unique_ids"]),
                g["weight"],
            ),
            reverse=True,
        )
        best_group = ranked_groups[0]
        gbuffer_ids = set(best_group["unique_ids"])
        for tid in best_group["unique_ids"]:
            tgt = targets_by_id.get(tid)
            if tgt is not None:
                gbuffer_targets.append(tgt)
        gbuffer_targets.sort(
            key=lambda t: (
                str(t.get("format", "")),
                _safe_int(t.get("width", 0)),
                _safe_int(t.get("height", 0)),
            )
        )

    # 4. hdr_scene (singleton pre-tonemap HDR color buffer)
    def _feeds_ldr(tid: Any) -> bool:
        if not _is_valid_id(tid):
            return False
        for pord in consumers.get(tid, ()):
            p = passes_by_ord.get(pord)
            if not isinstance(p, dict):
                continue
            for wid in _safe_list(p.get("writes")):
                if not _is_valid_id(wid):
                    continue
                wt = targets_by_id.get(wid)
                if not isinstance(wt, dict):
                    continue
                wdims = (_safe_int(wt.get("width", 0)), _safe_int(wt.get("height", 0)))
                if (
                    wt.get("role") in ("color", "presented")
                    or _is_ldr_format(str(wt.get("format", "")))
                ) and wdims in {render_res, pres_res}:
                    return True
        return False

    hdr_candidates = [
        t
        for t in targets_list
        if (t.get("role") == "hdr_color" or str(t.get("format", "")) in _HDR_RGB_FORMATS)
        and not (_is_valid_id(t.get("tex_id")) and t.get("tex_id") in gbuffer_ids)
    ]
    hdr_scene_t: dict[str, Any] | None = None
    hdr_scene_conf = "high"
    fallback_hdr_targets: list[dict[str, Any]] = []
    if hdr_candidates:
        def _hdr_rank(t: dict[str, Any]) -> tuple[Any, ...]:
            tid = t.get("tex_id") if _is_valid_id(t.get("tex_id")) else None
            w = _safe_int(t.get("width", 0))
            h = _safe_int(t.get("height", 0))
            fmt = str(t.get("format", ""))
            activity = (rtv_draws.get(tid, 0) + cs_writes.get(tid, 0)) if tid is not None else 0
            return (
                fmt in _HDR_RGB_FORMATS,
                (w, h) in {render_res, pres_res},
                _is_screen_aspect(w, h),
                activity > 0,
                _feeds_ldr(tid),
                activity,
                len(consumers.get(tid, ())) if tid is not None else 0,
                w * h,
            )

        hdr_candidates.sort(key=_hdr_rank, reverse=True)
        top_hdr = hdr_candidates[0]
        top_tid = top_hdr.get("tex_id") if _is_valid_id(top_hdr.get("tex_id")) else None
        top_activity = (
            (rtv_draws.get(top_tid, 0) + cs_writes.get(top_tid, 0)) if top_tid is not None else 0
        )
        if truncated and top_activity == 0:
            hdr_scene_conf = "degraded_truncated"
            fallback_hdr_targets = [
                t
                for t in hdr_candidates
                if str(t.get("format", "")) in _HDR_RGB_FORMATS
                and (_safe_int(t.get("width", 0)), _safe_int(t.get("height", 0)))
                in {render_res, pres_res}
            ]
            # Leave hdr_scene unmatched when truncated with no active producer evidence.
            hdr_scene_t = None
        else:
            hdr_scene_t = top_hdr
            if truncated and not _feeds_ldr(top_tid):
                hdr_scene_conf = "degraded_truncated"
    elif truncated:
        hdr_scene_conf = "degraded_truncated"

    # Secondary render-res HDR RGB targets (for NaN/Inf scanning)
    matched_hdr_id = (
        hdr_scene_t.get("tex_id")
        if hdr_scene_t is not None and _is_valid_id(hdr_scene_t.get("tex_id"))
        else None
    )
    secondary_hdr_targets = [
        t
        for t in hdr_candidates
        if (t.get("tex_id") if _is_valid_id(t.get("tex_id")) else None) != matched_hdr_id
        and str(t.get("format", "")) in _HDR_RGB_FORMATS
        and (_safe_int(t.get("width", 0)), _safe_int(t.get("height", 0))) in {render_res, pres_res}
    ]

    # 5. tonemapped_ldr / compositor_ldr
    hdr_consumer_passes = consumers.get(matched_hdr_id, set()) if matched_hdr_id is not None else set()
    pres_tid = (
        presented_t.get("tex_id")
        if presented_t is not None and _is_valid_id(presented_t.get("tex_id"))
        else None
    )
    ldr_candidates = [
        t
        for t in targets_list
        if t.get("role") == "color"
        and (t.get("tex_id") if _is_valid_id(t.get("tex_id")) else None) != pres_tid
        and not (_is_valid_id(t.get("tex_id")) and t.get("tex_id") in gbuffer_ids)
        and (_safe_int(t.get("width", 0)), _safe_int(t.get("height", 0))) in {render_res, pres_res}
    ]
    ldr_candidates.sort(
        key=lambda t: (
            _is_ldr_format(str(t.get("format", ""))),
            (
                rtv_passes.get(t.get("tex_id"), 0) + cs_writes.get(t.get("tex_id"), 0)
                if _is_valid_id(t.get("tex_id"))
                else 0
            ),
            rtv_draws.get(t.get("tex_id"), 0) if _is_valid_id(t.get("tex_id")) else 0,
            len(consumers.get(t.get("tex_id"), ())) if _is_valid_id(t.get("tex_id")) else 0,
        ),
        reverse=True,
    )
    compositor_ldr_targets = ldr_candidates[:3]
    tonemapped_ldr_targets = [
        t
        for t in ldr_candidates
        if _is_valid_id(t.get("tex_id"))
        and (producers.get(t.get("tex_id"), set()) & hdr_consumer_passes)
    ]

    # 6. shadow_maps
    shadow_candidates: list[dict[str, Any]] = []
    shadow_active: list[dict[str, Any]] = []
    shadow_buckets: dict[str, int] = {}
    for t in targets_list:
        tid = t.get("tex_id") if _is_valid_id(t.get("tex_id")) else None
        if t.get("role") != "depth" or (tid is not None and tid == main_depth_id):
            continue
        w = _safe_int(t.get("width", 0))
        h = _safe_int(t.get("height", 0))
        fmt = str(t.get("format", ""))
        if min(w, h) < 256:
            continue
        is_shadow_shape = (
            fmt in _DEPTH_LOW_FORMATS
            or not _is_screen_aspect(w, h)
            or h >= 2 * w
            or w >= 2 * h
        )
        if not is_shadow_shape:
            continue
        shadow_candidates.append(t)
        dsum = _depth_summary_values(t)
        span = float(dsum["span"]) if dsum is not None else 0.0
        if (tid is not None and dsv_draws.get(tid, 0) > 0) or span > 1e-5:
            shadow_active.append(t)
            bkey = f"{min(w, h)}x{max(w, h)}"
            shadow_buckets[bkey] = shadow_buckets.get(bkey, 0) + 1

    # 7. gi_probe_atlases
    gi_probes: list[dict[str, Any]] = []
    gi_active = 0
    gi_nan_total = 0
    for t in targets_list:
        if t.get("role") not in ("hdr_color", "integer"):
            continue
        w = _safe_int(t.get("width", 0))
        h = _safe_int(t.get("height", 0))
        if _is_pow2_square(w, h) and 64 <= w <= 2048:
            gi_probes.append(t)
            nan_c, _ = _target_nan_inf(t)
            gi_nan_total += nan_c
            ps = _color_patch_summary(t)
            isum = t.get("integer_summary")
            if (ps is not None and ps["max_rgb"] > 1e-4) or (
                isinstance(isum, dict) and _safe_int(isum.get("nonzero_count", 0)) > 0
            ):
                gi_active += 1

    # Unmatched / other targets (e.g. sentinel-NaN scratch buffers)
    primary_ids: set[Any] = set(gbuffer_ids)
    for t in (presented_t, main_depth_t, hdr_scene_t):
        if t is not None and _is_valid_id(t.get("tex_id")):
            primary_ids.add(t.get("tex_id"))
    for grp in (secondary_hdr_targets, shadow_candidates, gi_probes, compositor_ldr_targets):
        for t in grp:
            if _is_valid_id(t.get("tex_id")):
                primary_ids.add(t.get("tex_id"))
    other_targets = [
        t for t in targets_list if not (_is_valid_id(t.get("tex_id")) and t.get("tex_id") in primary_ids)
    ]
    other_nan_total = 0
    other_inf_total = 0
    for t in other_targets:
        nc, ic = _target_nan_inf(t)
        other_nan_total += nc
        other_inf_total += ic

    public: dict[str, Any] = {
        "truncated": truncated,
        "presented": (
            _public_target_summary(presented_t, confidence="high", source=presented_source)
            if presented_t is not None
            else _unmatched_summary()
        ),
        "main_depth": (
            _public_target_summary(
                main_depth_t,
                confidence=main_depth_conf,
                source="role+depth_rank",
                extra={
                    "dsv_draws": dsv_draws.get(main_depth_id, 0) if main_depth_id is not None else 0,
                    "consumers": len(consumers.get(main_depth_id, ())) if main_depth_id is not None else 0,
                },
            )
            if main_depth_t is not None
            else _unmatched_summary("degraded_truncated" if truncated else "none")
        ),
        "gbuffer_mrt": (
            {
                "matched": True,
                "confidence": "high",
                "count": len(gbuffer_targets),
                "width": _safe_int(gbuffer_targets[0].get("width", 0)),
                "height": _safe_int(gbuffer_targets[0].get("height", 0)),
                "formats": [str(t.get("format", "")) for t in gbuffer_targets],
            }
            if gbuffer_targets
            else _unmatched_summary()
        ),
        "hdr_scene": (
            _public_target_summary(
                hdr_scene_t,
                confidence=hdr_scene_conf,
                source="role+pass_graph",
                extra={
                    "rtv_draws": rtv_draws.get(matched_hdr_id, 0) if matched_hdr_id is not None else 0,
                    "cs_writes": cs_writes.get(matched_hdr_id, 0) if matched_hdr_id is not None else 0,
                    "consumers": len(consumers.get(matched_hdr_id, ())) if matched_hdr_id is not None else 0,
                    "feeds_ldr": _feeds_ldr(matched_hdr_id),
                },
            )
            if hdr_scene_t is not None
            else _unmatched_summary(
                hdr_scene_conf,
                "pass graph truncated" if truncated else "no matching HDR scene target",
            )
        ),
        "tonemapped_ldr": [
            _public_target_summary(
                t,
                extra={
                    "rtv_passes": rtv_passes.get(t.get("tex_id"), 0) if _is_valid_id(t.get("tex_id")) else 0,
                    "cs_writes": cs_writes.get(t.get("tex_id"), 0) if _is_valid_id(t.get("tex_id")) else 0,
                },
            )
            for t in tonemapped_ldr_targets
        ],
        "compositor_ldr": [
            _public_target_summary(
                t,
                extra={
                    "rtv_passes": rtv_passes.get(t.get("tex_id"), 0) if _is_valid_id(t.get("tex_id")) else 0,
                    "cs_writes": cs_writes.get(t.get("tex_id"), 0) if _is_valid_id(t.get("tex_id")) else 0,
                },
            )
            for t in compositor_ldr_targets
        ],
        "shadow_maps": {
            "count": len(shadow_candidates),
            "active_count": len(shadow_active),
            "buckets": dict(sorted(shadow_buckets.items())),
        },
        "gi_probes": {
            "count": len(gi_probes),
            "active_count": gi_active,
            "nan_total": gi_nan_total,
        },
        "other_targets": {
            "count": len(other_targets),
            "nan_total": other_nan_total,
            "inf_total": other_inf_total,
        },
    }

    internal: dict[str, Any] = {
        "truncated": truncated,
        "presented": presented_t,
        "main_depth": main_depth_t,
        "main_depth_dsv_draws": dsv_draws.get(main_depth_id, 0) if main_depth_id is not None else 0,
        "gbuffer_mrt": gbuffer_targets,
        "hdr_scene": hdr_scene_t,
        "hdr_scene_conf": hdr_scene_conf,
        "fallback_hdr_targets": fallback_hdr_targets,
        "secondary_hdr_targets": secondary_hdr_targets,
        "shadow_candidates": shadow_candidates,
        "shadow_active": shadow_active,
        "gi_probes": gi_probes,
        "gi_active": gi_active,
        "gi_nan_total": gi_nan_total,
        "other_nan_total": other_nan_total,
        "other_inf_total": other_inf_total,
    }
    return public, internal


def match_semantic_targets(frame_inspect: dict[str, Any]) -> dict[str, Any]:
    """Match frame inspection targets into semantic roles without hardcoded IDs."""
    public, _ = _resolve_targets(frame_inspect)
    return public


# ---------------------------------------------------------------------------
# Image Loading (optional Pillow fast path, pure-stdlib PNG fallback)


def load_rgba_image(path: Path | str) -> tuple[int, int, bytes]:
    """Load an image file as 8-bit RGBA bytes ``(width, height, rgba)``."""
    target = Path(path)
    if _HAS_PIL and _PIL_IMAGE is not None:
        with _PIL_IMAGE.open(target) as img:
            rgba_img = img.convert("RGBA")
            w, h = rgba_img.size
            return int(w), int(h), rgba_img.tobytes()
    data = target.read_bytes()
    return decode_rgba_png(data)


def _find_target_png_path(bundle: CaptureBundle, target: dict[str, Any] | None) -> Path | None:
    if not isinstance(target, dict):
        return None
    png_name = target.get("png_file")
    if not isinstance(png_name, str) or not png_name:
        return None
    # Match exact key, frame_inspect/<name>, or basename match.
    for key in (png_name, f"frame_inspect/{png_name}"):
        p = bundle.png_paths.get(key)
        if p is not None and p.is_file():
            return p
    base_name = Path(png_name).name
    for key, p in sorted(bundle.png_paths.items()):
        if Path(key).name == base_name and p.is_file():
            return p
    return None


def _try_load_bundle_target_rgba(
    bundle: CaptureBundle, target: dict[str, Any] | None
) -> tuple[int, int, bytes] | None:
    path = _find_target_png_path(bundle, target)
    if path is None:
        return None
    try:
        return load_rgba_image(path)
    except (OSError, PngError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Pure-Stdlib Helpers for Image Analysis


def _quantile_sorted(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def _downsample_grid_stdlib(
    grid: list[float], src_w: int, src_h: int, dst_w: int, dst_h: int
) -> list[float]:
    if src_w == dst_w and src_h == dst_h:
        return list(grid)
    out = [0.0] * (dst_w * dst_h)
    scale_x = src_w / dst_w
    scale_y = src_h / dst_h
    for dy in range(dst_h):
        sy = min(src_h - 1, int((dy + 0.5) * scale_y))
        src_row = sy * src_w
        dst_row = dy * dst_w
        for dx in range(dst_w):
            sx = min(src_w - 1, int((dx + 0.5) * scale_x))
            out[dst_row + dx] = grid[src_row + sx]
    return out


def _autocorr_1d_x_stdlib(plane: list[float], w: int, h: int, k: int) -> float | None:
    if k <= 0 or w <= k + 1:
        return None
    mean_v = sum(plane) / (w * h)
    var_sum = 0.0
    cov_sum = 0.0
    for y in range(h):
        row = y * w
        for x in range(w - k):
            a = plane[row + x] - mean_v
            b = plane[row + x + k] - mean_v
            cov_sum += a * b
            var_sum += a * a
    if var_sum <= 1e-12:
        return 0.0
    # Normalize by exact slice variance using full plane energy per pair count.
    full_var = sum((v - mean_v) * (v - mean_v) for v in plane) / (w * h)
    if full_var <= 1e-12:
        return 0.0
    return (cov_sum / ((w - k) * h)) / full_var


def _autocorr_1d_y_stdlib(plane: list[float], w: int, h: int, k: int) -> float | None:
    if k <= 0 or h <= k + 1:
        return None
    mean_v = sum(plane) / (w * h)
    full_var = sum((v - mean_v) * (v - mean_v) for v in plane) / (w * h)
    if full_var <= 1e-12:
        return 0.0
    cov_sum = 0.0
    for y in range(h - k):
        r0 = y * w
        r1 = (y + k) * w
        for x in range(w):
            cov_sum += (plane[r0 + x] - mean_v) * (plane[r1 + x] - mean_v)
    return (cov_sum / (w * (h - k))) / full_var


def _shift_abs_diff_x_stdlib(plane: list[float], w: int, h: int, k: int) -> float | None:
    if k <= 0 or w <= k:
        return None
    total = 0.0
    for y in range(h):
        row = y * w
        for x in range(w - k):
            total += abs(plane[row + x + k] - plane[row + x])
    return total / ((w - k) * h)


def _shift_abs_diff_y_stdlib(plane: list[float], w: int, h: int, k: int) -> float | None:
    if k <= 0 or h <= k:
        return None
    total = 0.0
    for y in range(h - k):
        r0 = y * w
        r1 = (y + k) * w
        for x in range(w):
            total += abs(plane[r1 + x] - plane[r0 + x])
    return total / (w * (h - k))


def _analyze_rgba_numpy(width: int, height: int, rgba: bytes) -> dict[str, Any]:
    np = _np
    arr = np.frombuffer(rgba, dtype=np.uint8).reshape((height, width, 4))
    rgb_u8 = arr[:, :, :3]
    alpha_u8 = arr[:, :, 3]
    inv255 = np.float32(1.0 / 255.0)
    rgb = rgb_u8.astype(np.float32) * inv255
    alpha = alpha_u8.astype(np.float32) * inv255

    # Alpha info (info-only — never masks or weights RGB!)
    a_hf_grad = 0.0
    if width > 1 and height > 1:
        a_hf_grad = float(
            0.5
            * (
                np.mean(np.abs(alpha[:, 1:] - alpha[:, :-1]))
                + np.mean(np.abs(alpha[1:, :] - alpha[:-1, :]))
            )
        )
    alpha_info = {
        "min": float(alpha.min()),
        "mean": float(alpha.mean()),
        "std": float(alpha.std()),
        "zero_pct": float(np.mean(alpha_u8 == 0) * 100.0),
        "full_pct": float(np.mean(alpha_u8 == 255) * 100.0),
        "hf_grad": a_hf_grad,
    }

    # Full luminance for letterbox trimming
    lum_full = rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722
    row_max = lum_full.max(axis=1)
    active_rows = np.nonzero(row_max > 0.01)[0]
    if active_rows.size > 0:
        ay0 = int(active_rows[0])
        ay1 = int(active_rows[-1]) + 1
        top_bar_frac = ay0 / height
        bot_bar_frac = (height - ay1) / height
    else:
        ay0, ay1 = 0, height
        top_bar_frac = 0.0
        bot_bar_frac = 0.0

    act_rgb = rgb[ay0:ay1, :, :]
    act_rgb_u8 = rgb_u8[ay0:ay1, :, :]
    act_lum = lum_full[ay0:ay1, :]
    ah, aw = act_lum.shape

    # Stats on active RGB
    ch_min = [float(act_rgb[:, :, c].min()) for c in range(3)]
    ch_max = [float(act_rgb[:, :, c].max()) for c in range(3)]
    ch_mean = [float(act_rgb[:, :, c].mean()) for c in range(3)]
    ch_std = [float(act_rgb[:, :, c].std()) for c in range(3)]

    lum_flat = act_lum.ravel()
    lum_mean = float(lum_flat.mean())
    lum_std = float(lum_flat.std())
    pct_vals = np.percentile(lum_flat, [5, 25, 50, 90, 95, 99])
    lum_percentiles = {
        "p05": float(pct_vals[0]),
        "p25": float(pct_vals[1]),
        "p50": float(pct_vals[2]),
        "p90": float(pct_vals[3]),
        "p95": float(pct_vals[4]),
        "p99": float(pct_vals[5]),
    }
    hist_counts, _ = np.histogram(lum_flat, bins=64, range=(0.0, 1.0))
    hist_sum = float(hist_counts.sum())
    lum_hist = (hist_counts / hist_sum).tolist() if hist_sum > 0 else [0.0] * 64

    max_ch_img = act_rgb.max(axis=2)
    nonblack_pct_rgb = float(np.mean(act_lum > 0.005) * 100.0)
    nonblack_maxch_pct = float(np.mean(max_ch_img > 0.005) * 100.0)

    # Center 128x128 RGB-only unique colors
    cw128 = min(aw, 128)
    ch128 = min(ah, 128)
    cy0 = (ah - ch128) // 2
    cx0 = (aw - cw128) // 2
    c128 = act_rgb_u8[cy0 : cy0 + ch128, cx0 : cx0 + cw128, :].reshape((-1, 3))
    packed = (
        (c128[:, 0].astype(np.uint32) << 16)
        | (c128[:, 1].astype(np.uint32) << 8)
        | c128[:, 2].astype(np.uint32)
    )
    uniq128_rgb = int(np.unique(packed).size)

    # Full-res center crop (<= _PERIODICITY_CROP_MAX) for periodicity/dither/1px-checkerboard
    # Matches the stdlib path so numpy and stdlib emit identical D1/D4 verdicts.
    crop_h = min(ah, _PERIODICITY_CROP_MAX)
    crop_w = min(aw, _PERIODICITY_CROP_MAX)
    rcy = (ah - crop_h) // 2
    rcx = (aw - crop_w) // 2
    crop_rgb = act_rgb[rcy : rcy + crop_h, rcx : rcx + crop_w, :]
    crop_vars = [float(np.var(crop_rgb[:, :, c])) for c in range(3)]
    dom_ch = int(np.argmax(crop_vars))
    dom_var = crop_vars[dom_ch]
    plane = crop_rgb[:, :, dom_ch]
    plane_z = plane - float(plane.mean())

    lag_x: dict[int, float] = {}
    lag_y: dict[int, float] = {}
    offsets = set(_LAG_OFFSETS)

    def _ac_x(arr2: Any, k: int) -> float | None:
        if k <= 0 or arr2.shape[1] <= k + 1:
            return None
        v = float(np.mean(arr2 * arr2))
        if v <= 1e-12:
            return 0.0
        return float(np.mean(arr2[:, :-k] * arr2[:, k:]) / v)

    def _ac_y(arr2: Any, k: int) -> float | None:
        if k <= 0 or arr2.shape[0] <= k + 1:
            return None
        v = float(np.mean(arr2 * arr2))
        if v <= 1e-12:
            return 0.0
        return float(np.mean(arr2[:-k, :] * arr2[k:, :]) / v)

    for k in sorted(offsets):
        lx = _ac_x(plane_z, k)
        ly = _ac_y(plane_z, k)
        if lx is not None:
            lag_x[k] = lx
        if ly is not None:
            lag_y[k] = ly

    shift1_x = float(np.mean(np.abs(plane[:, 1:] - plane[:, :-1]))) if crop_w > 1 else 0.0
    shift1_y = float(np.mean(np.abs(plane[1:, :] - plane[:-1, :]))) if crop_h > 1 else 0.0
    shift1_min = max(min(shift1_x, shift1_y), _EPS)

    period_stats: dict[str, dict[str, float]] = {}
    for p in _PERIODS:
        if p in lag_x and p in lag_y and (p // 2) in lag_x and (p // 2) in lag_y:
            lag_p = min(lag_x[p], lag_y[p])
            half_p = max(lag_x[p // 2], lag_y[p // 2])
            tdx = float(np.mean(np.abs(plane[:, p:] - plane[:, :-p])))
            tdy = float(np.mean(np.abs(plane[p:, :] - plane[:-p, :])))
            period_stats[str(p)] = {
                "lag_p": lag_p,
                "half_p": half_p,
                "spike_p": lag_p - half_p,
                "tile_ratio": max(tdx, tdy) / shift1_min,
            }

    # 2D FFT peak-to-median power ratio (info metric)
    fft_peak_ratio: float | None = None
    if crop_w >= 16 and crop_h >= 16 and dom_var > 1e-10:
        f2 = np.abs(np.fft.fftshift(np.fft.fft2(plane_z))) ** 2
        cy, cx = crop_h // 2, crop_w // 2
        f2[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3] = 0.0
        med = float(np.median(f2))
        if med > 0.0:
            fft_peak_ratio = float(f2.max() / med)

    # 1-2px alternating checkerboard metric
    alt_frac_x = 0.0
    alt_frac_y = 0.0
    if crop_w >= 4:
        dx = plane[:, 1:] - plane[:, :-1]
        alt_frac_x = float(
            np.mean((np.abs(dx[:, :-1]) > 0.15) & (np.abs(dx[:, 1:]) > 0.15) & (dx[:, :-1] * dx[:, 1:] < 0.0))
        )
    if crop_h >= 4:
        dy = plane[1:, :] - plane[:-1, :]
        alt_frac_y = float(
            np.mean((np.abs(dy[:-1, :]) > 0.15) & (np.abs(dy[1:, :]) > 0.15) & (dy[:-1, :] * dy[1:, :] < 0.0))
        )

    # Macro 16x9 grid boundary gradients on active luminance
    gx_ratio = 1.0
    gy_ratio = 1.0
    if aw >= 32:
        gx = np.mean(np.abs(act_lum[:, 1:] - act_lum[:, :-1]), axis=0)
        b_idx = [max(0, min(gx.size - 1, round(i * aw / 16) - 1)) for i in range(1, 16)]
        if aw % 16 == 0:
            b_vals = [float(gx[idx]) for idx in b_idx]
        else:
            b_vals = [float(gx[max(0, idx - 1) : min(gx.size, idx + 2)].max()) for idx in b_idx]
        gx_ratio = float(np.mean(b_vals) / max(float(np.median(gx)), _EPS))
    if ah >= 18:
        gy = np.mean(np.abs(act_lum[1:, :] - act_lum[:-1, :]), axis=1)
        b_idx_y = [max(0, min(gy.size - 1, round(j * ah / 9) - 1)) for j in range(1, 9)]
        if ah % 9 == 0:
            by_vals = [float(gy[idx]) for idx in b_idx_y]
        else:
            by_vals = [float(gy[max(0, idx - 1) : min(gy.size, idx + 2)].max()) for idx in b_idx_y]
        gy_ratio = float(np.mean(by_vals) / max(float(np.median(gy)), _EPS))

    # Full active-lum autocorrelation at 16x9 tile lag for parity check
    act_lum_z = act_lum - lum_mean
    tx = max(1, round(aw / 16))
    ty = max(1, round(ah / 9))
    tlx = _ac_x(act_lum_z, tx)
    hlx = _ac_x(act_lum_z, max(1, round(aw / 32)))
    dtx = _ac_x(act_lum_z, 2 * tx)
    tly = _ac_y(act_lum_z, ty)
    hly = _ac_y(act_lum_z, max(1, round(ah / 18)))
    dty = _ac_y(act_lum_z, 2 * ty)
    parity_score = 0.0
    alt_parity_score = 0.0
    if tlx is not None and hlx is not None and tly is not None and hly is not None:
        parity_score = 0.5 * ((tlx - hlx) + (tly - hly))
    if tlx is not None and dtx is not None and tly is not None and dty is not None:
        alt_parity_score = 0.5 * ((dtx - tlx) + (dty - tly))

    # Region luminance (top 35% sky, mid 35-55%, bottom 45% fg)
    sky_end = max(1, int(round(ah * 0.35)))
    mid_end = max(sky_end + 1, int(round(ah * 0.55)))
    fg_start = min(ah - 1, int(round(ah * 0.55)))
    sky_lum = float(act_lum[:sky_end, :].mean())
    mid_lum = float(act_lum[sky_end:min(ah, mid_end), :].mean())
    fg_lum = float(act_lum[fg_start:, :].mean())
    sky_fg_ratio = sky_lum / max(fg_lum, 1e-5)

    p64 = period_stats.get("64", {})
    green_ratio = ch_mean[1] / max(ch_mean[0] + ch_mean[2], 1e-4)

    return {
        "width": width,
        "height": height,
        "letterbox_bars": {
            "top": top_bar_frac,
            "bottom": bot_bar_frac,
            "active_y0": ay0,
            "active_y1": ay1,
        },
        "rgb_min": ch_min,
        "rgb_max": ch_max,
        "rgb_mean": ch_mean,
        "rgb_std": ch_std,
        "green_ratio": green_ratio,
        "lum_mean": lum_mean,
        "lum_std": lum_std,
        "lum_percentiles": lum_percentiles,
        "lum_hist": lum_hist,
        "nonblack_pct_rgb": nonblack_pct_rgb,
        "nonblack_maxch_pct": nonblack_maxch_pct,
        "uniq128_rgb": uniq128_rgb,
        "periodicity": {
            "dom_ch": dom_ch,
            "dom_var": dom_var,
            "lag1_x": lag_x.get(1, 0.0),
            "lag1_y": lag_y.get(1, 0.0),
            "lag2_x": lag_x.get(2, 0.0),
            "lag2_y": lag_y.get(2, 0.0),
            "lag32_max": max(lag_x.get(32, 0.0), lag_y.get(32, 0.0)),
            "lag64_min": p64.get("lag_p"),
            "spike_64": p64.get("spike_p"),
            "tile64_ratio": p64.get("tile_ratio"),
            "periods": period_stats,
            "fft_peak_ratio": fft_peak_ratio,
        },
        "grid_16x9": {
            "gx_ratio": gx_ratio,
            "gy_ratio": gy_ratio,
            "parity_score": parity_score,
            "alt_parity_score": alt_parity_score,
            "alt_frac_x": alt_frac_x,
            "alt_frac_y": alt_frac_y,
            "alt_frac": max(alt_frac_x, alt_frac_y),
        },
        "region_lum": {
            "sky": sky_lum,
            "mid": mid_lum,
            "fg": fg_lum,
            "sky_fg_ratio": sky_fg_ratio,
        },
        "alpha_info": alpha_info,
    }


def _analyze_rgba_stdlib(width: int, height: int, rgba: bytes) -> dict[str, Any]:
    # Alpha info (info-only) and per-row max luminance for letterbox trimming.
    mv = memoryview(rgba)
    row_max = [0.0] * height
    a_min = 255
    a_sum = 0
    a_sq = 0
    a_zero = 0
    a_full = 0
    a_grad_sum = 0
    a_grad_cnt = 0

    step_y = 1 if height <= 512 else max(1, height // 256)
    step_x = 1 if width <= 512 else max(1, width // 256)

    for y in range(height):
        row_off = y * width * 4
        rm = 0.0
        for x in range(0, width, step_x):
            off = row_off + x * 4
            r = mv[off]
            g = mv[off + 1]
            b = mv[off + 2]
            lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            if lum > rm:
                rm = lum
        row_max[y] = rm

    for y in range(0, height, step_y):
        row_off = y * width * 4
        prev_a: int | None = None
        for x in range(0, width, step_x):
            a = mv[row_off + x * 4 + 3]
            if a < a_min:
                a_min = a
            a_sum += a
            a_sq += a * a
            if a == 0:
                a_zero += 1
            elif a == 255:
                a_full += 1
            if prev_a is not None:
                a_grad_sum += abs(a - prev_a)
                a_grad_cnt += 1
            prev_a = a

    a_cnt = max(1, ((height + step_y - 1) // step_y) * ((width + step_x - 1) // step_x))
    a_mean = (a_sum / a_cnt) / 255.0
    a_var = max(0.0, (a_sq / a_cnt) / (255.0 * 255.0) - a_mean * a_mean)
    alpha_info = {
        "min": a_min / 255.0,
        "mean": a_mean,
        "std": math.sqrt(a_var),
        "zero_pct": (a_zero / a_cnt) * 100.0,
        "full_pct": (a_full / a_cnt) * 100.0,
        "hf_grad": (a_grad_sum / max(a_grad_cnt, 1)) / 255.0,
    }

    active_ys = [y for y, m in enumerate(row_max) if m > 0.01]
    if active_ys:
        ay0 = active_ys[0]
        ay1 = active_ys[-1] + 1
        top_bar_frac = ay0 / height
        bot_bar_frac = (height - ay1) / height
    else:
        ay0, ay1 = 0, height
        top_bar_frac = 0.0
        bot_bar_frac = 0.0

    ah = ay1 - ay0
    aw = width

    # Active RGB statistics (strided only on huge images)
    stat_sy = 1 if ah <= 360 else max(1, ah // 240)
    stat_sx = 1 if aw <= 480 else max(1, aw // 320)
    inv255 = 1.0 / 255.0
    ch_min = [1.0, 1.0, 1.0]
    ch_max = [0.0, 0.0, 0.0]
    ch_sum = [0.0, 0.0, 0.0]
    ch_sq = [0.0, 0.0, 0.0]
    lum_samples: list[float] = []
    hist_counts = [0] * 64
    nonblack_cnt = 0
    nonblack_maxch_cnt = 0
    lum_sum = 0.0
    lum_sq = 0.0

    act_lum_rows: list[list[float]] = []
    grid_y_indices = range(ay0, ay1, stat_sy)
    grid_x_indices = range(0, aw, stat_sx)
    for y in grid_y_indices:
        row_off = y * width * 4
        lum_row: list[float] = []
        for x in grid_x_indices:
            off = row_off + x * 4
            r = mv[off] * inv255
            g = mv[off + 1] * inv255
            b = mv[off + 2] * inv255
            if r < ch_min[0]:
                ch_min[0] = r
            if g < ch_min[1]:
                ch_min[1] = g
            if b < ch_min[2]:
                ch_min[2] = b
            if r > ch_max[0]:
                ch_max[0] = r
            if g > ch_max[1]:
                ch_max[1] = g
            if b > ch_max[2]:
                ch_max[2] = b
            ch_sum[0] += r
            ch_sum[1] += g
            ch_sum[2] += b
            ch_sq[0] += r * r
            ch_sq[1] += g * g
            ch_sq[2] += b * b
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            lum_row.append(lum)
            lum_samples.append(lum)
            lum_sum += lum
            lum_sq += lum * lum
            bidx = min(63, max(0, int(lum * 64.0)))
            hist_counts[bidx] += 1
            if lum > 0.005:
                nonblack_cnt += 1
            if max(r, g, b) > 0.005:
                nonblack_maxch_cnt += 1
        act_lum_rows.append(lum_row)

    n_px = max(1, len(lum_samples))
    ch_mean = [s / n_px for s in ch_sum]
    ch_std = [math.sqrt(max(0.0, ch_sq[c] / n_px - ch_mean[c] * ch_mean[c])) for c in range(3)]
    lum_mean = lum_sum / n_px
    lum_std = math.sqrt(max(0.0, lum_sq / n_px - lum_mean * lum_mean))
    lum_sorted = sorted(lum_samples)
    lum_percentiles = {
        "p05": _quantile_sorted(lum_sorted, 0.05),
        "p25": _quantile_sorted(lum_sorted, 0.25),
        "p50": _quantile_sorted(lum_sorted, 0.50),
        "p90": _quantile_sorted(lum_sorted, 0.90),
        "p95": _quantile_sorted(lum_sorted, 0.95),
        "p99": _quantile_sorted(lum_sorted, 0.99),
    }
    lum_hist = [c / n_px for c in hist_counts]

    # Center 128x128 RGB-only unique colors
    cw128 = min(aw, 128)
    ch128 = min(ah, 128)
    cy0 = ay0 + (ah - ch128) // 2
    cx0 = (aw - cw128) // 2
    uniq_colors: set[int] = set()
    for y in range(cy0, cy0 + ch128):
        row_off = y * width * 4
        for x in range(cx0, cx0 + cw128):
            off = row_off + x * 4
            uniq_colors.add((mv[off] << 16) | (mv[off + 1] << 8) | mv[off + 2])
    uniq128_rgb = len(uniq_colors)

    # Full-res center crop (<= _PERIODICITY_CROP_MAX) for periodicity & 1-2px checkerboard
    crop_h = min(ah, _PERIODICITY_CROP_MAX)
    crop_w = min(aw, _PERIODICITY_CROP_MAX)
    rcy = ay0 + (ah - crop_h) // 2
    rcx = (aw - crop_w) // 2
    crop_ch: list[list[float]] = [[], [], []]
    for y in range(rcy, rcy + crop_h):
        row_off = y * width * 4
        for x in range(rcx, rcx + crop_w):
            off = row_off + x * 4
            crop_ch[0].append(mv[off] * inv255)
            crop_ch[1].append(mv[off + 1] * inv255)
            crop_ch[2].append(mv[off + 2] * inv255)

    crop_vars: list[float] = []
    cn = max(1, crop_w * crop_h)
    for c in range(3):
        vals = crop_ch[c]
        m = sum(vals) / cn
        crop_vars.append(sum((v - m) * (v - m) for v in vals) / cn)
    dom_ch = max(range(3), key=lambda c: crop_vars[c])
    dom_var = crop_vars[dom_ch]
    plane = crop_ch[dom_ch]

    lag_x: dict[int, float] = {}
    lag_y: dict[int, float] = {}
    for k in _LAG_OFFSETS:
        lx = _autocorr_1d_x_stdlib(plane, crop_w, crop_h, k)
        ly = _autocorr_1d_y_stdlib(plane, crop_w, crop_h, k)
        if lx is not None:
            lag_x[k] = lx
        if ly is not None:
            lag_y[k] = ly

    s1x = _shift_abs_diff_x_stdlib(plane, crop_w, crop_h, 1) or 0.0
    s1y = _shift_abs_diff_y_stdlib(plane, crop_w, crop_h, 1) or 0.0
    shift1_min = max(min(s1x, s1y), _EPS)

    period_stats: dict[str, dict[str, float]] = {}
    for p in _PERIODS:
        if p in lag_x and p in lag_y and (p // 2) in lag_x and (p // 2) in lag_y:
            lag_p = min(lag_x[p], lag_y[p])
            half_p = max(lag_x[p // 2], lag_y[p // 2])
            tdx = _shift_abs_diff_x_stdlib(plane, crop_w, crop_h, p) or 0.0
            tdy = _shift_abs_diff_y_stdlib(plane, crop_w, crop_h, p) or 0.0
            period_stats[str(p)] = {
                "lag_p": lag_p,
                "half_p": half_p,
                "spike_p": lag_p - half_p,
                "tile_ratio": max(tdx, tdy) / shift1_min,
            }

    # 1-2px alternating checkerboard metric
    alt_x_hits = 0
    alt_x_tot = 0
    if crop_w >= 4:
        for y in range(crop_h):
            row = y * crop_w
            for x in range(crop_w - 2):
                d0 = plane[row + x + 1] - plane[row + x]
                d1 = plane[row + x + 2] - plane[row + x + 1]
                alt_x_tot += 1
                if abs(d0) > 0.15 and abs(d1) > 0.15 and d0 * d1 < 0.0:
                    alt_x_hits += 1
    alt_y_hits = 0
    alt_y_tot = 0
    if crop_h >= 4:
        for y in range(crop_h - 2):
            r0 = y * crop_w
            r1 = (y + 1) * crop_w
            r2 = (y + 2) * crop_w
            for x in range(crop_w):
                d0 = plane[r1 + x] - plane[r0 + x]
                d1 = plane[r2 + x] - plane[r1 + x]
                alt_y_tot += 1
                if abs(d0) > 0.15 and abs(d1) > 0.15 and d0 * d1 < 0.0:
                    alt_y_hits += 1
    alt_frac_x = alt_x_hits / max(alt_x_tot, 1)
    alt_frac_y = alt_y_hits / max(alt_y_tot, 1)

    # Macro 16x9 grid boundary gradients on active luminance grid
    gh = len(act_lum_rows)
    gw = len(act_lum_rows[0]) if gh > 0 else 0
    gx_ratio = 1.0
    gy_ratio = 1.0
    if gw >= 32 and gh >= 1:
        gx = [
            sum(abs(act_lum_rows[y][x + 1] - act_lum_rows[y][x]) for y in range(gh)) / gh
            for x in range(gw - 1)
        ]
        b_idx = [max(0, min(len(gx) - 1, round(i * gw / 16) - 1)) for i in range(1, 16)]
        if gw % 16 == 0:
            b_vals = [gx[idx] for idx in b_idx]
        else:
            b_vals = [max(gx[max(0, idx - 1) : min(len(gx), idx + 2)]) for idx in b_idx]
        gx_ratio = (sum(b_vals) / len(b_vals)) / max(statistics.median(gx), _EPS)
    if gh >= 18 and gw >= 1:
        gy = [
            sum(abs(act_lum_rows[y + 1][x] - act_lum_rows[y][x]) for x in range(gw)) / gw
            for y in range(gh - 1)
        ]
        b_idx_y = [max(0, min(len(gy) - 1, round(j * gh / 9) - 1)) for j in range(1, 9)]
        if gh % 9 == 0:
            by_vals = [gy[idx] for idx in b_idx_y]
        else:
            by_vals = [max(gy[max(0, idx - 1) : min(len(gy), idx + 2)]) for idx in b_idx_y]
        gy_ratio = (sum(by_vals) / len(by_vals)) / max(statistics.median(gy), _EPS)

    flat_lum = [v for row in act_lum_rows for v in row]
    tx = max(1, round(gw / 16))
    ty = max(1, round(gh / 9))
    tlx = _autocorr_1d_x_stdlib(flat_lum, gw, gh, tx)
    hlx = _autocorr_1d_x_stdlib(flat_lum, gw, gh, max(1, round(gw / 32)))
    dtx = _autocorr_1d_x_stdlib(flat_lum, gw, gh, 2 * tx)
    tly = _autocorr_1d_y_stdlib(flat_lum, gw, gh, ty)
    hly = _autocorr_1d_y_stdlib(flat_lum, gw, gh, max(1, round(gh / 18)))
    dty = _autocorr_1d_y_stdlib(flat_lum, gw, gh, 2 * ty)
    parity_score = 0.0
    alt_parity_score = 0.0
    if tlx is not None and hlx is not None and tly is not None and hly is not None:
        parity_score = 0.5 * ((tlx - hlx) + (tly - hly))
    if tlx is not None and dtx is not None and tly is not None and dty is not None:
        alt_parity_score = 0.5 * ((dtx - tlx) + (dty - tly))

    # Region luminance
    sky_end = max(1, int(round(gh * 0.35)))
    mid_end = max(sky_end + 1, int(round(gh * 0.55)))
    fg_start = min(gh - 1, int(round(gh * 0.55)))
    sky_vals = [v for row in act_lum_rows[:sky_end] for v in row]
    mid_vals = [v for row in act_lum_rows[sky_end : min(gh, mid_end)] for v in row]
    fg_vals = [v for row in act_lum_rows[fg_start:] for v in row]
    sky_lum = sum(sky_vals) / max(1, len(sky_vals))
    mid_lum = sum(mid_vals) / max(1, len(mid_vals))
    fg_lum = sum(fg_vals) / max(1, len(fg_vals))
    sky_fg_ratio = sky_lum / max(fg_lum, 1e-5)

    p64 = period_stats.get("64", {})
    green_ratio = ch_mean[1] / max(ch_mean[0] + ch_mean[2], 1e-4)

    return {
        "width": width,
        "height": height,
        "letterbox_bars": {
            "top": top_bar_frac,
            "bottom": bot_bar_frac,
            "active_y0": ay0,
            "active_y1": ay1,
        },
        "rgb_min": ch_min,
        "rgb_max": ch_max,
        "rgb_mean": ch_mean,
        "rgb_std": ch_std,
        "green_ratio": green_ratio,
        "lum_mean": lum_mean,
        "lum_std": lum_std,
        "lum_percentiles": lum_percentiles,
        "lum_hist": lum_hist,
        "nonblack_pct_rgb": (nonblack_cnt / n_px) * 100.0,
        "nonblack_maxch_pct": (nonblack_maxch_cnt / n_px) * 100.0,
        "uniq128_rgb": uniq128_rgb,
        "periodicity": {
            "dom_ch": dom_ch,
            "dom_var": dom_var,
            "lag1_x": lag_x.get(1, 0.0),
            "lag1_y": lag_y.get(1, 0.0),
            "lag2_x": lag_x.get(2, 0.0),
            "lag2_y": lag_y.get(2, 0.0),
            "lag32_max": max(lag_x.get(32, 0.0), lag_y.get(32, 0.0)),
            "lag64_min": p64.get("lag_p"),
            "spike_64": p64.get("spike_p"),
            "tile64_ratio": p64.get("tile_ratio"),
            "periods": period_stats,
            "fft_peak_ratio": None,
        },
        "grid_16x9": {
            "gx_ratio": gx_ratio,
            "gy_ratio": gy_ratio,
            "parity_score": parity_score,
            "alt_parity_score": alt_parity_score,
            "alt_frac_x": alt_frac_x,
            "alt_frac_y": alt_frac_y,
            "alt_frac": max(alt_frac_x, alt_frac_y),
        },
        "region_lum": {
            "sky": sky_lum,
            "mid": mid_lum,
            "fg": fg_lum,
            "sky_fg_ratio": sky_fg_ratio,
        },
        "alpha_info": alpha_info,
    }


def analyze_rgba_image(width: int, height: int, rgba: bytes) -> dict[str, Any]:
    """Compute calibrated RGB-only visual diagnostics and info-only alpha stats."""
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    if len(rgba) != width * height * 4:
        raise ValueError(
            f"RGBA buffer length mismatch: got {len(rgba)}, expected {width * height * 4}"
        )
    if _HAS_NUMPY and _np is not None:
        return _analyze_rgba_numpy(width, height, rgba)
    return _analyze_rgba_stdlib(width, height, rgba)


# ---------------------------------------------------------------------------
# Depth, Cutout, and Perceptual Diff Helpers


def _extract_depth_plane_stats(width: int, height: int, rgba: bytes) -> dict[str, float]:
    n = width * height
    if n <= 0:
        return {"min": 0.0, "max": 0.0, "span": 0.0, "std": 0.0, "nc0_pct": 0.0, "nc1_pct": 0.0}
    if _HAS_NUMPY and _np is not None:
        arr = _np.frombuffer(rgba, dtype=_np.uint8).reshape((height, width, 4))
        d = arr[:, :, 0].astype(_np.float32) * _np.float32(1.0 / 255.0)
        dmin = float(d.min())
        dmax = float(d.max())
        return {
            "min": dmin,
            "max": dmax,
            "span": dmax - dmin,
            "std": float(d.std()),
            "nc0_pct": float(_np.mean(d > 1e-4) * 100.0),
            "nc1_pct": float(_np.mean(d < 1.0 - 1e-4) * 100.0),
        }
    # Exact full-scan histogram over 8-bit red channel (matches numpy path exactly).
    raw = rgba if isinstance(rgba, bytes) else bytes(rgba)
    hist = Counter(raw[0::4])
    inv255 = 1.0 / 255.0
    dmin = min(hist) * inv255
    dmax = max(hist) * inv255
    dsum = 0.0
    dsq = 0.0
    nc0 = 0
    nc1 = 0
    for byte_val, cnt in hist.items():
        v = byte_val * inv255
        dsum += v * cnt
        dsq += v * v * cnt
        if v > 1e-4:
            nc0 += cnt
        if v < 1.0 - 1e-4:
            nc1 += cnt
    mean = dsum / n
    return {
        "min": dmin,
        "max": dmax,
        "span": dmax - dmin,
        "std": math.sqrt(max(0.0, dsq / n - mean * mean)),
        "nc0_pct": (nc0 / n) * 100.0,
        "nc1_pct": (nc1 / n) * 100.0,
    }


def _extract_rgb_max_from_png(width: int, height: int, rgba: bytes) -> float:
    n = width * height
    if n <= 0:
        return 0.0
    if _HAS_NUMPY and _np is not None:
        arr = _np.frombuffer(rgba, dtype=_np.uint8).reshape((height, width, 4))[:, :, :3]
        return float(arr.max()) / 255.0
    # Exact full-scan RGB max via C-accelerated byte slicing (matches numpy path exactly).
    raw = rgba if isinstance(rgba, bytes) else bytes(rgba)
    return max(max(raw[0::4]), max(raw[1::4]), max(raw[2::4])) / 255.0


def _rgba_to_lum_grid(
    width: int, height: int, rgba: bytes, max_w: int, max_h: int
) -> tuple[int, int, list[float]]:
    scale = min(1.0, max_w / max(1, width), max_h / max(1, height))
    dw = max(1, int(round(width * scale)))
    dh = max(1, int(round(height * scale)))
    if _HAS_NUMPY and _np is not None:
        arr = _np.frombuffer(rgba, dtype=_np.uint8).reshape((height, width, 4))
        ys = _np.minimum(height - 1, ((_np.arange(dh) + 0.5) * height / dh).astype(_np.int32))
        xs = _np.minimum(width - 1, ((_np.arange(dw) + 0.5) * width / dw).astype(_np.int32))
        sub = arr[ys[:, None], xs[None, :], :3].astype(_np.float32) * _np.float32(1.0 / 255.0)
        lum = sub[:, :, 0] * 0.2126 + sub[:, :, 1] * 0.7152 + sub[:, :, 2] * 0.0722
        return dw, dh, lum.ravel().tolist()
    mv = memoryview(rgba)
    inv255 = 1.0 / 255.0
    out = [0.0] * (dw * dh)
    for dy in range(dh):
        sy = min(height - 1, int((dy + 0.5) * height / dh))
        row_off = sy * width * 4
        dst_row = dy * dw
        for dx in range(dw):
            sx = min(width - 1, int((dx + 0.5) * width / dw))
            off = row_off + sx * 4
            out[dst_row + dx] = (0.2126 * mv[off] + 0.7152 * mv[off + 1] + 0.0722 * mv[off + 2]) * inv255
    return dw, dh, out


def _rgba_to_channel0_grid(
    width: int, height: int, rgba: bytes, dst_w: int, dst_h: int
) -> list[float]:
    mv = memoryview(rgba)
    inv255 = 1.0 / 255.0
    out = [0.0] * (dst_w * dst_h)
    for dy in range(dst_h):
        sy = min(height - 1, int((dy + 0.5) * height / dst_h))
        row_off = sy * width * 4
        dst_row = dy * dst_w
        for dx in range(dst_w):
            sx = min(width - 1, int((dx + 0.5) * width / dst_w))
            out[dst_row + dx] = mv[row_off + sx * 4] * inv255
    return out


def _detect_reverse_z(depth_grid: list[float], w: int, h: int) -> bool:
    """Infer reverse-Z (sky near 0, foreground near 1) vs standard-Z from vertical distribution."""
    top_h = max(1, h // 4)
    bot_y = max(0, h - max(1, h // 3))
    top_mean = sum(depth_grid[: top_h * w]) / max(1, top_h * w)
    bot_mean = sum(depth_grid[bot_y * w :]) / max(1, (h - bot_y) * w)
    return bot_mean >= top_mean


def _compute_depth_segmented_lighting(
    pres_rgba: tuple[int, int, bytes],
    depth_rgba: tuple[int, int, bytes],
) -> dict[str, float] | None:
    pw, ph, pbytes = pres_rgba
    dw, dh, dbytes = depth_rgba
    w, h, lum = _rgba_to_lum_grid(pw, ph, pbytes, min(pw, 320), min(ph, 180))
    depth = _rgba_to_channel0_grid(dw, dh, dbytes, w, h)
    dmin = min(depth)
    dmax = max(depth)
    if dmax - dmin < 1e-4:
        return None
    rev_z = _detect_reverse_z(depth, w, h)
    fg_vals: list[float] = []
    bg_vals: list[float] = []
    fg_thresh = dmin + 0.5 * (dmax - dmin)
    bg_lo = dmin + 0.05 * (dmax - dmin)
    bg_hi = dmax - 0.05 * (dmax - dmin)
    for y_val, d_val in zip(lum, depth):
        if rev_z:
            if d_val > fg_thresh:
                fg_vals.append(y_val)
            elif d_val <= bg_lo:
                bg_vals.append(y_val)
        else:
            if d_val < fg_thresh:
                fg_vals.append(y_val)
            elif d_val >= bg_hi:
                bg_vals.append(y_val)
    if not fg_vals or not bg_vals:
        return None
    fg_sorted = sorted(fg_vals)
    depth_fg_lum = sum(fg_vals) / len(fg_vals)
    depth_bg_lum = sum(bg_vals) / len(bg_vals)
    return {
        "depth_fg_lum": depth_fg_lum,
        "depth_fg_p95": _quantile_sorted(fg_sorted, 0.95),
        "depth_bg_lum": depth_bg_lum,
        "bg_fg_ratio": depth_bg_lum / max(depth_fg_lum, 1e-5),
        "reverse_z": 1.0 if rev_z else 0.0,
    }


def _erode_mask(mask: list[bool], w: int, h: int, radius: int) -> list[bool]:
    cur = list(mask)
    for _ in range(radius):
        nxt = [False] * (w * h)
        for y in range(1, h - 1):
            row = y * w
            for x in range(1, w - 1):
                i = row + x
                if cur[i] and cur[i - 1] and cur[i + 1] and cur[i - w] and cur[i + w]:
                    nxt[i] = True
        cur = nxt
    return cur


def _detect_spatial_cutout(
    pres_rgba: tuple[int, int, bytes],
    depth_rgba: tuple[int, int, bytes],
) -> dict[str, Any] | None:
    """Detect straight sharp edges, L-corners, and rectangular holes inside foreground depth."""
    pw, ph, pbytes = pres_rgba
    dw, dh, dbytes = depth_rgba
    w, h, lum = _rgba_to_lum_grid(pw, ph, pbytes, min(pw, 320), min(ph, 180))
    depth = _rgba_to_channel0_grid(dw, dh, dbytes, w, h)
    if w < 16 or h < 16:
        return None
    dmin = min(depth)
    dmax = max(depth)
    if dmax - dmin < 1e-4:
        return None

    rev_z = _detect_reverse_z(depth, w, h)
    thresh = dmin + 0.5 * (dmax - dmin)
    fg_mask = [d > thresh if rev_z else d < thresh for d in depth]
    bg_vals = [
        lum[i]
        for i, d in enumerate(depth)
        if (d <= dmin + 0.05 * (dmax - dmin) if rev_z else d >= dmax - 0.05 * (dmax - dmin))
    ]
    fg_count = sum(1 for v in fg_mask if v)
    if fg_count < 64:
        return None

    fg_lums = sorted(lum[i] for i, v in enumerate(fg_mask) if v)
    median_fg_lum = _quantile_sorted(fg_lums, 0.5)
    bg_lum = (sum(bg_vals) / len(bg_vals)) if bg_vals else 0.0

    erode_r = 2 if min(w, h) >= 64 else 1
    eroded = _erode_mask(fg_mask, w, h, erode_r)

    # Collect horizontal runs of large |dY/dy| and vertical runs of large |dY/dx|
    edge_thresh = 0.06
    h_segs: list[tuple[int, int, int]] = []  # (y, x0, x1)
    v_segs: list[tuple[int, int, int]] = []  # (x, y0, y1)
    max_h_run = 0
    max_v_run = 0

    for y in range(1, h - 1):
        row = y * w
        run_start = -1
        for x in range(1, w - 1):
            i = row + x
            is_edge = eroded[i] and eroded[i + w] and abs(lum[i + w] - lum[i]) > edge_thresh
            if is_edge:
                if run_start < 0:
                    run_start = x
            else:
                if run_start >= 0:
                    rlen = x - run_start
                    if rlen > max_h_run:
                        max_h_run = rlen
                    if rlen >= 24:
                        h_segs.append((y, run_start, x - 1))
                    run_start = -1
        if run_start >= 0:
            rlen = (w - 1) - run_start
            if rlen > max_h_run:
                max_h_run = rlen
            if rlen >= 24:
                h_segs.append((y, run_start, w - 2))

    for x in range(1, w - 1):
        run_start = -1
        for y in range(1, h - 1):
            i = y * w + x
            is_edge = eroded[i] and eroded[i + 1] and abs(lum[i + 1] - lum[i]) > edge_thresh
            if is_edge:
                if run_start < 0:
                    run_start = y
            else:
                if run_start >= 0:
                    rlen = y - run_start
                    if rlen > max_v_run:
                        max_v_run = rlen
                    if rlen >= 24:
                        v_segs.append((x, run_start, y - 1))
                    run_start = -1
        if run_start >= 0:
            rlen = (h - 1) - run_start
            if rlen > max_v_run:
                max_v_run = rlen
            if rlen >= 24:
                v_segs.append((x, run_start, h - 2))

    # Detect L-corners (endpoints within 4 px)
    l_corners = 0
    seen_corners: set[tuple[int, int]] = set()
    for hy, hx0, hx1 in h_segs:
        for vx, vy0, vy1 in v_segs:
            for hx in (hx0, hx1):
                for vy in (vy0, vy1):
                    if abs(hx - vx) <= 4 and abs(hy - vy) <= 4:
                        ck = (hx // 6, hy // 6)
                        if ck not in seen_corners:
                            seen_corners.add(ck)
                            l_corners += 1

    # Rectangular holes inside eroded foreground (dark or matching contrasting sky)
    bg_contrasts = bool(bg_vals) and abs(bg_lum - median_fg_lum) > 0.12
    hole_cand = [False] * (w * h)
    for i in range(w * h):
        if not eroded[i]:
            continue
        lv = lum[i]
        is_dark_hole = lv < 0.015 and median_fg_lum > 0.10
        is_sky_hole = bg_contrasts and abs(lv - bg_lum) <= 0.05
        if is_dark_hole or is_sky_hole:
            hole_cand[i] = True

    visited = [False] * (w * h)
    rect_holes = 0
    for y in range(h):
        for x in range(w):
            idx = y * w + x
            if not hole_cand[idx] or visited[idx]:
                continue
            q = deque([(x, y)])
            visited[idx] = True
            area = 0
            min_x = max_x = x
            min_y = max_y = y
            while q:
                cx, cy = q.popleft()
                area += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h:
                        ni = ny * w + nx
                        if hole_cand[ni] and not visited[ni]:
                            visited[ni] = True
                            q.append((nx, ny))
            bw = max_x - min_x + 1
            bh = max_y - min_y + 1
            if bw >= 20 and bh >= 20 and area >= 400 and (area / (bw * bh)) >= 0.85:
                rect_holes += 1

    return {
        "max_h_run": max_h_run,
        "max_v_run": max_v_run,
        "l_corners": l_corners,
        "rect_holes": rect_holes,
        "analysis_dims": [w, h],
    }


def _gaussian_1d_kernel(size: int, sigma: float) -> list[float]:
    half = size // 2
    vals = [math.exp(-(x * x) / (2.0 * sigma * sigma)) for x in range(-half, half + 1)]
    s = sum(vals)
    return [v / s for v in vals]


def _ssim_2d(
    img_a: list[float], img_b: list[float], w: int, h: int
) -> float:
    """Compute separable Gaussian-windowed luminance SSIM in ``[-1, 1]``."""
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    if w < 11 or h < 11:
        n = max(1, w * h)
        ma = sum(img_a) / n
        mb = sum(img_b) / n
        va = sum((x - ma) * (x - ma) for x in img_a) / n
        vb = sum((x - mb) * (x - mb) for x in img_b) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(img_a, img_b)) / n
        return ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / (
            (ma * ma + mb * mb + c1) * (va + vb + c2)
        )

    if _HAS_NUMPY and _np is not None:
        np = _np
        a = np.asarray(img_a, dtype=np.float32).reshape((h, w))
        b = np.asarray(img_b, dtype=np.float32).reshape((h, w))
        # Separable 7-tap Gaussian window (sigma=1.2), matching the pure-stdlib path.
        k = np.asarray(_gaussian_1d_kernel(7, 1.2), dtype=np.float32)

        def _blur(arr: Any) -> Any:
            pad_h = np.pad(arr, ((0, 0), (3, 3)), mode="edge")
            tmp = np.zeros_like(arr)
            for i in range(7):
                tmp += k[i] * pad_h[:, i : i + w]
            pad_v = np.pad(tmp, ((3, 3), (0, 0)), mode="edge")
            out = np.zeros_like(arr)
            for i in range(7):
                out += k[i] * pad_v[i : i + h, :]
            return out

        mu1 = _blur(a)
        mu2 = _blur(b)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu12 = mu1 * mu2
        s1_sq = np.maximum(0.0, _blur(a * a) - mu1_sq)
        s2_sq = np.maximum(0.0, _blur(b * b) - mu2_sq)
        s12 = _blur(a * b) - mu12
        ssim_map = ((2.0 * mu12 + c1) * (2.0 * s12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
        )
        return float(np.mean(ssim_map))

    # Pure-stdlib separable 7-tap Gaussian window
    k = _gaussian_1d_kernel(7, 1.2)
    half = 3

    def _blur_stdlib(arr: list[float]) -> list[float]:
        tmp = [0.0] * (w * h)
        for y in range(h):
            row = y * w
            for x in range(w):
                acc = 0.0
                for ki, kv in enumerate(k):
                    sx = x + ki - half
                    if sx < 0:
                        sx = 0
                    elif sx >= w:
                        sx = w - 1
                    acc += kv * arr[row + sx]
                tmp[row + x] = acc
        out = [0.0] * (w * h)
        for y in range(h):
            row = y * w
            for x in range(w):
                acc = 0.0
                for ki, kv in enumerate(k):
                    sy = y + ki - half
                    if sy < 0:
                        sy = 0
                    elif sy >= h:
                        sy = h - 1
                    acc += kv * tmp[sy * w + x]
                out[row + x] = acc
        return out

    mu1 = _blur_stdlib(img_a)
    mu2 = _blur_stdlib(img_b)
    mu1_sq = [m * m for m in mu1]
    mu2_sq = [m * m for m in mu2]
    mu12 = [a * b for a, b in zip(mu1, mu2)]
    aa = _blur_stdlib([x * x for x in img_a])
    bb = _blur_stdlib([x * x for x in img_b])
    ab = _blur_stdlib([x * y for x, y in zip(img_a, img_b)])
    total = 0.0
    n = w * h
    for i in range(n):
        s1_sq = max(0.0, aa[i] - mu1_sq[i])
        s2_sq = max(0.0, bb[i] - mu2_sq[i])
        s12 = ab[i] - mu12[i]
        total += ((2.0 * mu12[i] + c1) * (2.0 * s12 + c2)) / (
            (mu1_sq[i] + mu2_sq[i] + c1) * (s1_sq + s2_sq + c2)
        )
    return total / max(1, n)


def _compute_perceptual_diff(
    cand_rgba: tuple[int, int, bytes],
    base_rgba: tuple[int, int, bytes],
    cand_stats: dict[str, Any],
    base_stats: dict[str, Any],
) -> dict[str, float]:
    cw, ch, cbytes = cand_rgba
    bw, bh, bbytes = base_rgba
    fine_max_w = 960 if (_HAS_NUMPY and _np is not None) else 240
    fine_max_h = 540 if (_HAS_NUMPY and _np is not None) else 135

    fw, fh, c_fine = _rgba_to_lum_grid(cw, ch, cbytes, min(cw, fine_max_w), min(ch, fine_max_h))
    bfw, bfh, b_fine = _rgba_to_lum_grid(bw, bh, bbytes, fw, fh)
    if bfw != fw or bfh != fh:
        b_fine = _downsample_grid_stdlib(b_fine, bfw, bfh, fw, fh)
    ssim_fine = _ssim_2d(c_fine, b_fine, fw, fh)

    kw, kh, c_coarse = _rgba_to_lum_grid(cw, ch, cbytes, min(cw, 240), min(ch, 135))
    bkw, bkh, b_coarse = _rgba_to_lum_grid(bw, bh, bbytes, kw, kh)
    if bkw != kw or bkh != kh:
        b_coarse = _downsample_grid_stdlib(b_coarse, bkw, bkh, kw, kh)
    ssim_coarse = _ssim_2d(c_coarse, b_coarse, kw, kh)

    c_hist = cand_stats["lum_hist"]
    b_hist = base_stats["lum_hist"]
    hist_l1 = sum(abs(a - b) for a, b in zip(c_hist, b_hist))
    mean_lum_delta = abs(cand_stats["lum_mean"] - base_stats["lum_mean"])
    rgb_mean_delta = max(
        abs(cand_stats["rgb_mean"][c] - base_stats["rgb_mean"][c]) for c in range(3)
    )
    delta_nonblack_pct = cand_stats["nonblack_pct_rgb"] - base_stats["nonblack_pct_rgb"]
    return {
        "ssim_fine": ssim_fine,
        "ssim_coarse": ssim_coarse,
        "hist_l1": hist_l1,
        "mean_lum_delta": mean_lum_delta,
        "rgb_mean_delta": rgb_mean_delta,
        "delta_nonblack_pct": delta_nonblack_pct,
    }


# ---------------------------------------------------------------------------
# D1-D11 Evaluation


_NON_PRESENTED_TOKENS = ("_depth", "depth.", "gbuffer", "shadow", "_hdr", "hdr_scene")


def _fallback_presented_rgba(bundle: CaptureBundle) -> tuple[int, int, bytes] | None:
    """When frame_inspect is absent, look for an obvious presented PNG in the bundle."""
    # Match basename only so directory prefixes like "frame_inspect/" never pick depth/scratch PNGs.
    candidates: list[tuple[int, str, Path]] = []
    for key, path in sorted(bundle.png_paths.items()):
        name = Path(key).name.lower()
        if any(tok in name for tok in _NON_PRESENTED_TOKENS):
            continue
        if "presented" in name:
            candidates.append((0, key, path))
        elif "last_frame" in name:
            candidates.append((1, key, path))
        elif "first_nonblack_frame" in name:
            candidates.append((2, key, path))
    candidates.sort(key=lambda item: (item[0], item[1]))
    for _, _, path in candidates:
        try:
            return load_rgba_image(path)
        except (OSError, PngError, ValueError):
            continue
    return None


def _eval_d1_periodic_dither(
    stats: dict[str, Any] | None, target_label: str
) -> CheckResult:
    if stats is None:
        return CheckResult(
            id="visual.periodic_dither_64x64",
            domain="visual",
            name="Periodic dither corruption check",
            verdict=Verdict.UNKNOWN.value,
            message="missing presented PNG; cannot evaluate periodic dither",
            evidence={"target": target_label},
        )
    per = stats["periodicity"]
    dom_var = float(per["dom_var"])
    lag1_x = float(per["lag1_x"])
    lag1_y = float(per["lag1_y"])
    r_m, g_m, b_m = stats["rgb_mean"]

    triggered: list[tuple[int, dict[str, float]]] = []
    for p_str, pvals in sorted(per["periods"].items(), key=lambda kv: int(kv[0])):
        p_int = int(p_str)
        if (
            dom_var > 1e-7
            and pvals["lag_p"] >= 0.55
            and pvals["spike_p"] >= 0.35
            and max(lag1_x, lag1_y) <= 0.25
            and pvals["tile_ratio"] <= 0.35
        ):
            triggered.append((p_int, pvals))

    p64 = per["periods"].get("64")
    metric_val = p64["spike_p"] if p64 else 0.0
    if triggered:
        # Prefer 64 if present, else first triggered period.
        p_sel, pvals = next(((p, v) for p, v in triggered if p == 64), triggered[0])
        if r_m > 0.20 and b_m > 0.20 and g_m < 0.05:
            flavor = f"magenta_{p_sel}x{p_sel}_dither"
        elif b_m > 0.20 and r_m < 0.05 and g_m < 0.05:
            flavor = f"blue_{p_sel}x{p_sel}_dither"
        elif max(r_m, g_m, b_m) < 0.05:
            flavor = f"low_amp_{p_sel}x{p_sel}_dither"
        else:
            flavor = f"generic_{p_sel}x{p_sel}_dither"
        return CheckResult(
            id="visual.periodic_dither_64x64",
            domain="visual",
            name="Periodic dither corruption check",
            verdict=Verdict.FAIL.value,
            message=f"detected {flavor} (lag={pvals['lag_p']:.3f}, spike={pvals['spike_p']:.3f}, tile_ratio={pvals['tile_ratio']:.3f})",
            metric=MetricDelta(
                value=round(pvals["spike_p"], 4),
                unit="autocorr_spike",
                threshold_fail=0.35,
            ),
            evidence={"target": target_label, "role": "presented"},
            details={
                "flavor": flavor,
                "period": p_sel,
                "lag_p": round(pvals["lag_p"], 4),
                "spike_p": round(pvals["spike_p"], 4),
                "lag1_x": round(lag1_x, 4),
                "lag1_y": round(lag1_y, 4),
                "tile_ratio": round(pvals["tile_ratio"], 4),
                "dom_var": dom_var,
                "fft_peak_ratio": per["fft_peak_ratio"],
                "alpha_info": stats["alpha_info"],
            },
        )
    return CheckResult(
        id="visual.periodic_dither_64x64",
        domain="visual",
        name="Periodic dither corruption check",
        verdict=Verdict.PASS.value,
        message="no periodic dither corruption detected",
        metric=MetricDelta(
            value=round(metric_val, 4),
            unit="autocorr_spike",
            threshold_fail=0.35,
        ),
        evidence={"target": target_label, "role": "presented"},
        details={
            "lag1_x": round(lag1_x, 4),
            "lag1_y": round(lag1_y, 4),
            "lag64_min": round(p64["lag_p"], 4) if p64 else None,
            "tile64_ratio": round(p64["tile_ratio"], 4) if p64 else None,
            "fft_peak_ratio": per["fft_peak_ratio"],
            "alpha_info": stats["alpha_info"],
        },
    )


def _eval_d2_uniform_collapse(
    stats: dict[str, Any] | None, target_label: str
) -> CheckResult:
    if stats is None:
        return CheckResult(
            id="visual.uniform_or_channel_collapse",
            domain="visual",
            name="Uniform fill or channel collapse check",
            verdict=Verdict.UNKNOWN.value,
            message="missing presented PNG; cannot evaluate uniformity",
            evidence={"target": target_label},
        )
    rgb_mean = stats["rgb_mean"]
    rgb_std = stats["rgb_std"]
    uniq128 = int(stats["uniq128_rgb"])
    lum_p99 = float(stats["lum_percentiles"]["p99"])
    nb = float(stats["nonblack_pct_rgb"])
    max_mean = max(rgb_mean)
    max_std = max(rgb_std)
    sum_mean = sum(rgb_mean)
    green_ratio = float(stats["green_ratio"])

    # Near-black empty frames are owned by D3 so D2 does not misclassify them.
    if nb < 2.0 and lum_p99 < 0.02 and max_mean < 0.005:
        return CheckResult(
            id="visual.uniform_or_channel_collapse",
            domain="visual",
            name="Uniform fill or channel collapse check",
            verdict=Verdict.PASS.value,
            message="frame is near-black (evaluated by visual.empty_or_near_black_present)",
            evidence={"target": target_label, "role": "presented"},
            details={"uniq128_rgb": uniq128, "deferred_to": "visual.empty_or_near_black_present"},
        )

    is_uniform = uniq128 <= 2 or max_std <= 0.005
    sorted_stds = sorted(rgb_std, reverse=True)
    dom_ratio = (max_mean / sum_mean) if sum_mean > 1e-6 else 0.0
    is_single_ch_wipe = max_mean >= 0.08 and dom_ratio >= 0.85 and sorted_stds[1] <= 0.01

    if is_uniform or is_single_ch_wipe:
        reason = "uniform solid fill" if is_uniform else "single-channel collapse"
        return CheckResult(
            id="visual.uniform_or_channel_collapse",
            domain="visual",
            name="Uniform fill or channel collapse check",
            verdict=Verdict.FAIL.value,
            message=(
                f"detected {reason} (uniq128_rgb={uniq128}, max_std={max_std:.5f}, "
                f"dom_ratio={dom_ratio:.3f})"
            ),
            metric=MetricDelta(value=uniq128, unit="uniq_rgb"),
            evidence={"target": target_label, "role": "presented"},
            details={
                "reason": reason,
                "uniq128_rgb": uniq128,
                "rgb_mean": [round(v, 5) for v in rgb_mean],
                "rgb_std": [round(v, 5) for v in rgb_std],
                "dom_ratio": round(dom_ratio, 4),
                "green_ratio": round(green_ratio, 4),
            },
        )

    if green_ratio >= 1.15 and rgb_mean[1] >= 0.10:
        return CheckResult(
            id="visual.uniform_or_channel_collapse",
            domain="visual",
            name="Uniform fill or channel collapse check",
            verdict=Verdict.WARN.value,
            message=f"strong green-tint bloom detected (G/(R+B)={green_ratio:.3f})",
            metric=MetricDelta(value=round(green_ratio, 4), unit="ratio", threshold_warn=1.15),
            evidence={"target": target_label, "role": "presented"},
            details={
                "uniq128_rgb": uniq128,
                "rgb_mean": [round(v, 5) for v in rgb_mean],
                "green_ratio": round(green_ratio, 4),
            },
        )

    return CheckResult(
        id="visual.uniform_or_channel_collapse",
        domain="visual",
        name="Uniform fill or channel collapse check",
        verdict=Verdict.PASS.value,
        message="color distribution healthy",
        metric=MetricDelta(value=uniq128, unit="uniq_rgb"),
        evidence={"target": target_label, "role": "presented"},
        details={
            "uniq128_rgb": uniq128,
            "max_std": round(max_std, 5),
            "green_ratio": round(green_ratio, 4),
        },
    )


def _eval_d3_near_black(stats: dict[str, Any] | None, target_label: str) -> CheckResult:
    if stats is None:
        return CheckResult(
            id="visual.empty_or_near_black_present",
            domain="visual",
            name="Empty or near-black present check",
            verdict=Verdict.UNKNOWN.value,
            message="missing presented PNG; cannot evaluate active RGB coverage",
            evidence={"target": target_label},
        )
    nb = float(stats["nonblack_pct_rgb"])
    lum_p99 = float(stats["lum_percentiles"]["p99"])
    max_mean = max(stats["rgb_mean"])
    if nb < 2.0 and lum_p99 < 0.02 and max_mean < 0.005:
        return CheckResult(
            id="visual.empty_or_near_black_present",
            domain="visual",
            name="Empty or near-black present check",
            verdict=Verdict.FAIL.value,
            message=f"presented frame is empty/near-black (nonblack={nb:.2f}%, p99_lum={lum_p99:.4f})",
            metric=MetricDelta(value=round(nb, 3), unit="pct", threshold_warn=10.0, threshold_fail=2.0),
            evidence={"target": target_label, "role": "presented"},
            details={
                "nonblack_pct_rgb": round(nb, 3),
                "lum_p99": round(lum_p99, 5),
                "max_rgb_mean": round(max_mean, 5),
                "letterbox_bars": stats["letterbox_bars"],
            },
        )
    if 2.0 <= nb < 10.0 and lum_p99 < 0.08:
        return CheckResult(
            id="visual.empty_or_near_black_present",
            domain="visual",
            name="Empty or near-black present check",
            verdict=Verdict.WARN.value,
            message=f"presented frame is very dark (nonblack={nb:.2f}%, p99_lum={lum_p99:.4f})",
            metric=MetricDelta(value=round(nb, 3), unit="pct", threshold_warn=10.0, threshold_fail=2.0),
            evidence={"target": target_label, "role": "presented"},
            details={
                "nonblack_pct_rgb": round(nb, 3),
                "lum_p99": round(lum_p99, 5),
                "letterbox_bars": stats["letterbox_bars"],
            },
        )
    return CheckResult(
        id="visual.empty_or_near_black_present",
        domain="visual",
        name="Empty or near-black present check",
        verdict=Verdict.PASS.value,
        message="presented frame has healthy non-black RGB coverage",
        metric=MetricDelta(value=round(nb, 3), unit="pct", threshold_warn=10.0, threshold_fail=2.0),
        evidence={"target": target_label, "role": "presented"},
        details={"lum_p99": round(lum_p99, 5), "letterbox_bars": stats["letterbox_bars"]},
    )


def _eval_d4_checkerboard(stats: dict[str, Any] | None, target_label: str) -> CheckResult:
    if stats is None:
        return CheckResult(
            id="visual.checkerboard_16x9",
            domain="visual",
            name="16x9 grid and checkerboard check",
            verdict=Verdict.UNKNOWN.value,
            message="missing presented PNG; cannot evaluate checkerboard patterns",
            evidence={"target": target_label},
        )
    grid = stats["grid_16x9"]
    per = stats["periodicity"]
    gx_r = float(grid["gx_ratio"])
    gy_r = float(grid["gy_ratio"])
    parity = max(float(grid["parity_score"]), float(grid["alt_parity_score"]))
    alt_frac = float(grid["alt_frac"])
    dom_var = float(per["dom_var"])
    lag1_x = float(per["lag1_x"])
    lag2_x = float(per["lag2_x"])
    lag1_y = float(per["lag1_y"])
    lag2_y = float(per["lag2_y"])

    macro_hit = (gx_r >= 2.5 and gy_r >= 2.5) or (gx_r >= 1.8 and gy_r >= 1.8 and parity >= 0.40)
    hf_hit = (
        alt_frac >= 0.25
        or (lag1_x < -0.35 and lag2_x > 0.40 and dom_var > 1e-4)
        or (lag1_y < -0.35 and lag2_y > 0.40 and dom_var > 1e-4)
    )
    if macro_hit or hf_hit:
        kind = "checkerboard_16x9" if macro_hit else "hf_checker_1px"
        return CheckResult(
            id="visual.checkerboard_16x9",
            domain="visual",
            name="16x9 grid and checkerboard check",
            verdict=Verdict.FAIL.value,
            message=(
                f"detected {kind} (gx_ratio={gx_r:.2f}, gy_ratio={gy_r:.2f}, "
                f"parity={parity:.2f}, alt_frac={alt_frac:.3f})"
            ),
            metric=MetricDelta(value=round(max(gx_r, gy_r), 3), unit="grad_ratio", threshold_fail=2.5),
            evidence={"target": target_label, "role": "presented"},
            details={
                "kind": kind,
                "gx_ratio": round(gx_r, 3),
                "gy_ratio": round(gy_r, 3),
                "parity_score": round(float(grid["parity_score"]), 3),
                "alt_parity_score": round(float(grid["alt_parity_score"]), 3),
                "alt_frac": round(alt_frac, 4),
            },
        )
    return CheckResult(
        id="visual.checkerboard_16x9",
        domain="visual",
        name="16x9 grid and checkerboard check",
        verdict=Verdict.PASS.value,
        message="no 16x9 macro grid or high-frequency checkerboard detected",
        metric=MetricDelta(value=round(max(gx_r, gy_r), 3), unit="grad_ratio", threshold_fail=2.5),
        evidence={"target": target_label, "role": "presented"},
        details={"gx_ratio": round(gx_r, 3), "gy_ratio": round(gy_r, 3), "alt_frac": round(alt_frac, 4)},
    )


def _eval_d5_main_depth(
    bundle: CaptureBundle,
    internal: dict[str, Any] | None,
    depth_rgba: tuple[int, int, bytes] | None,
) -> CheckResult:
    if internal is None:
        return CheckResult(
            id="visual.collapsed_main_depth",
            domain="visual",
            name="Main depth buffer health",
            verdict=Verdict.UNKNOWN.value,
            message="missing frame_inspect.json; cannot locate main depth target",
            evidence={"target": bundle.bundle_id},
        )
    main_depth = internal["main_depth"]
    truncated = bool(internal["truncated"])
    if main_depth is None:
        verdict = Verdict.INCONCLUSIVE.value if truncated else Verdict.UNKNOWN.value
        return CheckResult(
            id="visual.collapsed_main_depth",
            domain="visual",
            name="Main depth buffer health",
            verdict=verdict,
            message="no semantic main_depth target matched",
            evidence={"target": bundle.bundle_id, "role": "main_depth"},
            details={"truncated": truncated},
        )

    dsum = _depth_summary_values(main_depth)
    png_stats = (
        _extract_depth_plane_stats(depth_rgba[0], depth_rgba[1], depth_rgba[2])
        if depth_rgba is not None
        else None
    )

    if dsum is None and png_stats is None:
        return CheckResult(
            id="visual.collapsed_main_depth",
            domain="visual",
            name="Main depth buffer health",
            verdict=Verdict.UNKNOWN.value,
            message="main_depth has neither depth_summary nor readable PNG",
            evidence={"target": bundle.bundle_id, "role": "main_depth"},
        )

    # Check warm-up skip heuristic only when there are truly no draws and no variance evidence.
    fi = bundle.frame_inspect or {}
    skip_deltas = fi.get("skip_counter_deltas")
    unavail_draws = _safe_int(skip_deltas.get("unavailable_pso_draws", 0)) if isinstance(skip_deltas, dict) else 0
    total_draws = _safe_int(internal["main_depth_dsv_draws"])
    if unavail_draws > 0 and total_draws > 0 and unavail_draws > total_draws:
        return CheckResult(
            id="visual.collapsed_main_depth",
            domain="visual",
            name="Main depth buffer health",
            verdict=Verdict.INCONCLUSIVE.value,
            message="skipped depth gate due to >50% unavailable PSO draws",
            evidence={"target": bundle.bundle_id, "role": "main_depth"},
            details={"reason": "no_3d_scene", "unavailable_pso_draws": unavail_draws},
        )

    nan_count = int(dsum["nan_count"]) if dsum is not None else 0
    inf_count = int(dsum["inf_count"]) if dsum is not None else 0
    span_json = float(dsum["span"]) if dsum is not None else None
    span_png = float(png_stats["span"]) if png_stats is not None else None
    non_finite_minmax = dsum is not None and (
        not math.isfinite(float(dsum["min_depth"])) or not math.isfinite(float(dsum["max_depth"]))
    )

    reasons: list[str] = []
    if nan_count > 0 or inf_count > 0 or non_finite_minmax:
        reasons.append(f"non-finite depth (nan={nan_count}, inf={inf_count})")
    if span_json is not None and span_json < 1e-4:
        reasons.append(
            f"collapsed depth_summary span={span_json:.7f} "
            f"[{dsum['min_depth']:.7f}, {dsum['max_depth']:.7f}]"
        )
    if png_stats is not None:
        active_cov = min(png_stats["nc0_pct"], png_stats["nc1_pct"])
        if png_stats["span"] < 1e-4:
            reasons.append(f"flat depth PNG span={png_stats['span']:.6f}")
        elif active_cov < 1.0 and png_stats["std"] < 1e-3:
            reasons.append(
                f"low depth PNG coverage={active_cov:.2f}% std={png_stats['std']:.6f}"
            )

    metric_span = span_json if span_json is not None else (span_png or 0.0)
    details: dict[str, Any] = {
        "width": _safe_int(main_depth.get("width", 0)),
        "height": _safe_int(main_depth.get("height", 0)),
        "format": str(main_depth.get("format", "")),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }
    if dsum is not None:
        details["depth_summary"] = dsum
    if png_stats is not None:
        details["depth_png"] = png_stats

    if reasons:
        return CheckResult(
            id="visual.collapsed_main_depth",
            domain="visual",
            name="Main depth buffer health",
            verdict=Verdict.FAIL.value,
            message="; ".join(reasons),
            metric=MetricDelta(value=round(metric_span, 7), unit="depth_span", threshold_fail=1e-4),
            evidence={"target": bundle.bundle_id, "role": "main_depth"},
            details=details,
        )
    return CheckResult(
        id="visual.collapsed_main_depth",
        domain="visual",
        name="Main depth buffer health",
        verdict=Verdict.PASS.value,
        message=f"main depth healthy (span={metric_span:.5f})",
        metric=MetricDelta(value=round(metric_span, 7), unit="depth_span", threshold_fail=1e-4),
        evidence={"target": bundle.bundle_id, "role": "main_depth"},
        details=details,
    )


def _eval_d6_hdr_scene(
    bundle: CaptureBundle,
    internal: dict[str, Any] | None,
    base_internal: dict[str, Any] | None,
    hdr_rgba: tuple[int, int, bytes] | None,
) -> CheckResult:
    if internal is None:
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.UNKNOWN.value,
            message="missing frame_inspect.json; cannot locate HDR scene target",
            evidence={"target": bundle.bundle_id},
        )
    other_nan = int(internal["other_nan_total"])
    base_other_nan = int(base_internal["other_nan_total"]) if base_internal is not None else other_nan
    other_nan_delta = other_nan - base_other_nan

    hdr_t = internal["hdr_scene"]
    conf = str(internal["hdr_scene_conf"])
    sec_targets = internal["secondary_hdr_targets"]

    # Always check active render-res HDR RGB secondary targets for NaN/Inf.
    sec_nan = 0
    sec_inf = 0
    for st in sec_targets:
        nc, ic = _target_nan_inf(st)
        sec_nan += nc
        sec_inf += ic

    if hdr_t is None:
        if sec_nan > 0 or sec_inf > 0:
            return CheckResult(
                id="visual.empty_or_nan_hdr_scene",
                domain="visual",
                name="HDR scene energy and NaN/Inf check",
                verdict=Verdict.FAIL.value,
                message=f"non-finite values in render-res HDR targets (nan={sec_nan}, inf={sec_inf})",
                evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
                details={
                    "confidence": conf,
                    "secondary_nan": sec_nan,
                    "secondary_inf": sec_inf,
                    "other_targets_nan_delta": other_nan_delta,
                },
            )
        if conf == "degraded_truncated":
            return CheckResult(
                id="visual.empty_or_nan_hdr_scene",
                domain="visual",
                name="HDR scene energy and NaN/Inf check",
                verdict=Verdict.INCONCLUSIVE.value,
                message="frame_inspect truncated before HDR scene pass; skipping empty-HDR gate",
                evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
                details={
                    "confidence": "degraded_truncated",
                    "other_targets_nan_total": other_nan,
                    "other_targets_nan_delta": other_nan_delta,
                },
            )
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.UNKNOWN.value,
            message="no semantic hdr_scene target matched",
            evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
            details={"other_targets_nan_delta": other_nan_delta},
        )

    ps = _color_patch_summary(hdr_t)
    png_max_rgb = (
        _extract_rgb_max_from_png(hdr_rgba[0], hdr_rgba[1], hdr_rgba[2])
        if hdr_rgba is not None
        else None
    )
    if ps is None and png_max_rgb is None:
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.INCONCLUSIVE.value if conf == "degraded_truncated" else Verdict.UNKNOWN.value,
            message="hdr_scene has neither color patch stats nor readable PNG",
            evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
            details={"confidence": conf},
        )

    nan_count = (int(ps["nan_count"]) if ps is not None else 0) + sec_nan
    inf_count = (int(ps["inf_count"]) if ps is not None else 0) + sec_inf
    # Use patch max_rgb as authoritative HDR range (ignores denormal nonzero_pct=100%).
    max_rgb = float(ps["max_rgb"]) if ps is not None else float(png_max_rgb or 0.0)
    details: dict[str, Any] = {
        "confidence": conf,
        "format": str(hdr_t.get("format", "")),
        "width": _safe_int(hdr_t.get("width", 0)),
        "height": _safe_int(hdr_t.get("height", 0)),
        "max_rgb": max_rgb,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "source": "patches" if ps is not None else "png",
        "other_targets_nan_total": other_nan,
        "other_targets_nan_delta": other_nan_delta,
    }
    if ps is not None:
        details["nonzero_pct_max"] = ps["nonzero_pct_max"]
    if png_max_rgb is not None:
        details["png_max_rgb"] = png_max_rgb

    if nan_count > 0 or inf_count > 0:
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.FAIL.value,
            message=f"hdr_scene contains non-finite values (nan={nan_count}, inf={inf_count})",
            metric=MetricDelta(value=nan_count + inf_count, unit="nonfinite_texels", threshold_fail=1),
            evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
            details=details,
        )

    if max_rgb <= 1e-4:
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.FAIL.value,
            message=f"hdr_scene is effectively empty (max_rgb={max_rgb:.3e} <= 1e-4)",
            metric=MetricDelta(value=max_rgb, unit="linear_rgb", threshold_warn=0.005, threshold_fail=1e-4),
            evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
            details=details,
        )

    if max_rgb < 0.005:
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.WARN.value,
            message=f"hdr_scene has low dynamic range (max_rgb={max_rgb:.5f})",
            metric=MetricDelta(value=round(max_rgb, 6), unit="linear_rgb", threshold_warn=0.005, threshold_fail=1e-4),
            evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
            details=details,
        )

    if other_nan_delta > 0:
        return CheckResult(
            id="visual.empty_or_nan_hdr_scene",
            domain="visual",
            name="HDR scene energy and NaN/Inf check",
            verdict=Verdict.WARN.value,
            message=(
                f"hdr_scene healthy, but unmatched targets gained +{other_nan_delta} NaN texel(s) vs baseline"
            ),
            metric=MetricDelta(value=round(max_rgb, 5), unit="linear_rgb"),
            evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
            details=details,
        )

    return CheckResult(
        id="visual.empty_or_nan_hdr_scene",
        domain="visual",
        name="HDR scene energy and NaN/Inf check",
        verdict=Verdict.PASS.value,
        message=f"hdr_scene healthy (max_rgb={max_rgb:.4f}, nan=0, inf=0)",
        metric=MetricDelta(value=round(max_rgb, 5), unit="linear_rgb", threshold_warn=0.005, threshold_fail=1e-4),
        evidence={"target": bundle.bundle_id, "role": "hdr_scene"},
        details=details,
    )


def _eval_d7_broken_present(
    d1: CheckResult,
    d2: CheckResult,
    d3: CheckResult,
    d4: CheckResult,
    d5: CheckResult,
    d6: CheckResult,
    target_label: str,
) -> CheckResult:
    present_checks = (d1, d2, d3, d4)
    present_failed = [c.id for c in present_checks if c.verdict == Verdict.FAIL.value]
    present_unknown = all(c.verdict in (Verdict.UNKNOWN.value, Verdict.INCONCLUSIVE.value) for c in present_checks)
    d5_failed = d5.verdict == Verdict.FAIL.value
    d6_failed = d6.verdict == Verdict.FAIL.value
    d5_ok = d5.verdict in (Verdict.PASS.value, Verdict.WARN.value)
    d6_ok = d6.verdict in (Verdict.PASS.value, Verdict.WARN.value)

    if d5_failed:
        fault_stage = "upstream_geometry_or_depth"
        return CheckResult(
            id="visual.broken_final_presentation",
            domain="visual",
            name="Final presentation fault-stage synthesis",
            verdict=Verdict.FAIL.value,
            message=f"upstream depth failure detected (fault_stage={fault_stage})",
            evidence={"target": target_label},
            details={"fault_stage": fault_stage, "present_failures": present_failed},
        )
    if d6_failed:
        fault_stage = "upstream_lighting_or_hdr"
        return CheckResult(
            id="visual.broken_final_presentation",
            domain="visual",
            name="Final presentation fault-stage synthesis",
            verdict=Verdict.FAIL.value,
            message=f"upstream HDR lighting failure detected (fault_stage={fault_stage})",
            evidence={"target": target_label},
            details={"fault_stage": fault_stage, "present_failures": present_failed},
        )
    if present_failed and d5_ok and d6_ok:
        fault_stage = "downstream_compositor_or_present"
        return CheckResult(
            id="visual.broken_final_presentation",
            domain="visual",
            name="Final presentation fault-stage synthesis",
            verdict=Verdict.FAIL.value,
            message=(
                f"upstream depth & HDR healthy but presented frame failed {present_failed} "
                f"(fault_stage={fault_stage})"
            ),
            evidence={"target": target_label},
            details={"fault_stage": fault_stage, "present_failures": present_failed},
        )
    if present_failed:
        fault_stage = "unknown"
        return CheckResult(
            id="visual.broken_final_presentation",
            domain="visual",
            name="Final presentation fault-stage synthesis",
            verdict=Verdict.FAIL.value,
            message=f"presented frame failed {present_failed} with incomplete upstream evidence",
            evidence={"target": target_label},
            details={"fault_stage": fault_stage, "present_failures": present_failed},
        )
    if present_unknown:
        return CheckResult(
            id="visual.broken_final_presentation",
            domain="visual",
            name="Final presentation fault-stage synthesis",
            verdict=Verdict.UNKNOWN.value,
            message="insufficient visual evidence to classify final presentation stage",
            evidence={"target": target_label},
            details={"fault_stage": "unknown"},
        )
    return CheckResult(
        id="visual.broken_final_presentation",
        domain="visual",
        name="Final presentation fault-stage synthesis",
        verdict=Verdict.PASS.value,
        message="final presentation and upstream stage health consistent",
        evidence={"target": target_label},
        details={"fault_stage": "none", "present_failures": []},
    )


def _eval_d8_lighting_cutoff(
    cand_stats: dict[str, Any] | None,
    base_stats: dict[str, Any] | None,
    depth_seg: dict[str, float] | None,
    base_depth_seg: dict[str, float] | None,
    target_label: str,
) -> CheckResult:
    if cand_stats is None:
        return CheckResult(
            id="visual.lighting_cutoff_fg_vs_sky",
            domain="visual",
            name="Foreground vs sky lighting cutoff check",
            verdict=Verdict.UNKNOWN.value,
            message="missing presented PNG; cannot evaluate sky/foreground luminance ratio",
            evidence={"target": target_label},
        )
    reg = cand_stats["region_lum"]
    sky = float(reg["sky"])
    fg = float(reg["fg"])
    ratio = float(reg["sky_fg_ratio"])
    details: dict[str, Any] = {
        "sky_lum": round(sky, 5),
        "fg_lum": round(fg, 5),
        "sky_fg_ratio": round(ratio, 3),
    }
    if depth_seg is not None:
        details["depth_segmented"] = {k: round(v, 5) for k, v in depth_seg.items()}

    # Baseline-relative regression: fg drops >60% while sky/bg holds within +-30%
    if depth_seg is not None and base_depth_seg is not None:
        b_dfg = float(base_depth_seg["depth_fg_lum"])
        b_dbg = float(base_depth_seg["depth_bg_lum"])
        c_dfg = float(depth_seg["depth_fg_lum"])
        c_dbg = float(depth_seg["depth_bg_lum"])
        if b_dfg >= 0.02 and b_dbg >= 0.05:
            bg_rel = abs(c_dbg - b_dbg) / b_dbg
            dfg_drop = (b_dfg - c_dfg) / b_dfg
            details["baseline_depth_fg_drop_frac"] = round(dfg_drop, 4)
            details["baseline_depth_bg_rel_delta"] = round(bg_rel, 4)
            if dfg_drop > 0.60 and bg_rel <= 0.30:
                return CheckResult(
                    id="visual.lighting_cutoff_fg_vs_sky",
                    domain="visual",
                    name="Foreground vs sky lighting cutoff check",
                    verdict=Verdict.FAIL.value,
                    message=(
                        f"depth-segmented foreground luminance dropped {dfg_drop * 100:.1f}% "
                        f"vs baseline while background stayed stable "
                        f"(bg_fg_ratio={depth_seg['bg_fg_ratio']:.1f})"
                    ),
                    metric=MetricDelta(
                        value=round(c_dfg, 5),
                        baseline=round(b_dfg, 5),
                        delta=round(c_dfg - b_dfg, 5),
                        unit="luminance",
                    ),
                    evidence={"target": target_label, "role": "presented"},
                    details=details,
                )

    if base_stats is not None:
        b_reg = base_stats["region_lum"]
        b_sky = float(b_reg["sky"])
        b_fg = float(b_reg["fg"])
        if b_fg >= 0.02 and b_sky >= 0.05:
            sky_rel = abs(sky - b_sky) / b_sky
            fg_drop = (b_fg - fg) / b_fg
            details["baseline_fg_drop_frac"] = round(fg_drop, 4)
            details["baseline_sky_rel_delta"] = round(sky_rel, 4)
            if fg_drop > 0.60 and sky_rel <= 0.30:
                return CheckResult(
                    id="visual.lighting_cutoff_fg_vs_sky",
                    domain="visual",
                    name="Foreground vs sky lighting cutoff check",
                    verdict=Verdict.FAIL.value,
                    message=(
                        f"foreground luminance dropped {fg_drop * 100:.1f}% vs baseline "
                        f"while sky stayed stable (ratio={ratio:.1f})"
                    ),
                    metric=MetricDelta(
                        value=round(fg, 5),
                        baseline=round(b_fg, 5),
                        delta=round(fg - b_fg, 5),
                        unit="luminance",
                    ),
                    evidence={"target": target_label, "role": "presented"},
                    details=details,
                )

    coarse_warn = sky >= 0.12 and fg <= 0.005 and ratio >= 25.0
    depth_warn = (
        depth_seg is not None
        and depth_seg["depth_bg_lum"] >= 0.08
        and depth_seg["depth_fg_lum"] <= 0.012
        and depth_seg["bg_fg_ratio"] >= 8.0
    )
    if coarse_warn or depth_warn:
        return CheckResult(
            id="visual.lighting_cutoff_fg_vs_sky",
            domain="visual",
            name="Foreground vs sky lighting cutoff check",
            verdict=Verdict.WARN.value,
            message=f"dark foreground relative to bright sky (sky={sky:.3f}, fg={fg:.4f}, ratio={ratio:.1f})",
            metric=MetricDelta(value=round(ratio, 2), unit="ratio", threshold_warn=25.0),
            evidence={"target": target_label, "role": "presented"},
            details=details,
        )
    return CheckResult(
        id="visual.lighting_cutoff_fg_vs_sky",
        domain="visual",
        name="Foreground vs sky lighting cutoff check",
        verdict=Verdict.PASS.value,
        message=f"sky/foreground luminance ratio healthy ({ratio:.2f})",
        metric=MetricDelta(value=round(ratio, 2), unit="ratio", threshold_warn=25.0),
        evidence={"target": target_label, "role": "presented"},
        details=details,
    )


def _eval_d9_spatial_cutout(
    cand_pres: tuple[int, int, bytes] | None,
    cand_depth: tuple[int, int, bytes] | None,
    base_pres: tuple[int, int, bytes] | None,
    base_depth: tuple[int, int, bytes] | None,
    target_label: str,
) -> CheckResult:
    if cand_pres is None or cand_depth is None:
        return CheckResult(
            id="visual.spatial_cutout_or_missing_region",
            domain="visual",
            name="Spatial cutout and missing-region check",
            verdict=Verdict.UNKNOWN.value,
            message="requires both presented PNG and main_depth PNG",
            evidence={"target": target_label},
        )
    cut = _detect_spatial_cutout(cand_pres, cand_depth)
    if cut is None:
        return CheckResult(
            id="visual.spatial_cutout_or_missing_region",
            domain="visual",
            name="Spatial cutout and missing-region check",
            verdict=Verdict.INCONCLUSIVE.value,
            message="main_depth PNG lacks usable foreground segmentation for cutout check",
            evidence={"target": target_label},
        )

    base_cut: dict[str, Any] | None = None
    if base_pres is not None and base_depth is not None:
        base_cut = _detect_spatial_cutout(base_pres, base_depth)

    details: dict[str, Any] = dict(cut)
    if base_cut is not None:
        details["baseline"] = base_cut
        new_l = cut["l_corners"] > base_cut["l_corners"]
        new_h = cut["rect_holes"] > base_cut["rect_holes"]
        if new_l or new_h:
            return CheckResult(
                id="visual.spatial_cutout_or_missing_region",
                domain="visual",
                name="Spatial cutout and missing-region check",
                verdict=Verdict.FAIL.value,
                message=(
                    f"new spatial cutout detected vs baseline "
                    f"(l_corners={cut['l_corners']}, rect_holes={cut['rect_holes']})"
                ),
                metric=MetricDelta(
                    value=cut["l_corners"] + cut["rect_holes"],
                    baseline=base_cut["l_corners"] + base_cut["rect_holes"],
                    unit="cutouts",
                ),
                evidence={"target": target_label, "role": "presented"},
                details=details,
            )

    if (
        (cut["max_h_run"] >= 40 and cut["max_v_run"] >= 40)
        or cut["l_corners"] >= 1
        or cut["rect_holes"] >= 1
    ):
        return CheckResult(
            id="visual.spatial_cutout_or_missing_region",
            domain="visual",
            name="Spatial cutout and missing-region check",
            verdict=Verdict.WARN.value,
            message=(
                f"sharp axis-aligned cutout signature inside foreground "
                f"(max_run=({cut['max_h_run']},{cut['max_v_run']}), "
                f"l_corners={cut['l_corners']}, rect_holes={cut['rect_holes']})"
            ),
            metric=MetricDelta(value=cut["l_corners"] + cut["rect_holes"], unit="cutouts"),
            evidence={"target": target_label, "role": "presented"},
            details=details,
        )

    return CheckResult(
        id="visual.spatial_cutout_or_missing_region",
        domain="visual",
        name="Spatial cutout and missing-region check",
        verdict=Verdict.PASS.value,
        message="no sharp foreground cutout or rectangular hole detected",
        metric=MetricDelta(value=0, unit="cutouts"),
        evidence={"target": target_label, "role": "presented"},
        details=details,
    )


def _eval_d10_shadow_gbuffer_health(
    bundle: CaptureBundle,
    internal: dict[str, Any] | None,
    base_internal: dict[str, Any] | None,
) -> CheckResult:
    if internal is None:
        return CheckResult(
            id="visual.shadow_and_gbuffer_health",
            domain="visual",
            name="Shadow map, G-buffer MRT, and GI probe health",
            verdict=Verdict.UNKNOWN.value,
            message="missing frame_inspect.json; cannot check MRT/shadow/GI health",
            evidence={"target": bundle.bundle_id},
        )
    warnings: list[str] = []
    gb = internal["gbuffer_mrt"]
    for idx, t in enumerate(gb):
        ps = _color_patch_summary(t)
        nc, ic = _target_nan_inf(t)
        if nc > 0 or ic > 0:
            warnings.append(f"gbuffer[{idx}] has non-finite values (nan={nc}, inf={ic})")
        elif ps is not None and ps["max_rgb"] <= 1e-4:
            warnings.append(f"gbuffer[{idx}] appears empty (max_rgb={ps['max_rgb']:.2e})")

    if base_internal is not None:
        base_gb_len = len(base_internal["gbuffer_mrt"])
        if base_gb_len > 0 and len(gb) < base_gb_len:
            warnings.append(f"gbuffer MRT count dropped from {base_gb_len} to {len(gb)}")

    shadow_cands = internal["shadow_candidates"]
    shadow_active = internal["shadow_active"]
    for st in shadow_cands:
        w = _safe_int(st.get("width", 0))
        h = _safe_int(st.get("height", 0))
        if max(w, h) >= 1024:
            dsum = _depth_summary_values(st)
            if dsum is not None and dsum["span"] < 1e-4:
                warnings.append(f"high-res shadow map {w}x{h} collapsed (span={dsum['span']:.2e})")

    if base_internal is not None:
        base_sh = len(base_internal["shadow_active"])
        if base_sh > 0 and len(shadow_active) < base_sh * 0.5:
            warnings.append(f"active shadow maps dropped from {base_sh} to {len(shadow_active)}")

    gi_active = int(internal["gi_active"])
    gi_nan = int(internal["gi_nan_total"])
    if base_internal is not None:
        base_gi_active = int(base_internal["gi_active"])
        base_gi_nan = int(base_internal["gi_nan_total"])
        if base_gi_active >= 1 and gi_active == 0:
            warnings.append(f"active GI probe atlases dropped from {base_gi_active} to 0")
        if gi_nan > base_gi_nan:
            warnings.append(f"GI probe NaN count increased by +{gi_nan - base_gi_nan}")

    details = {
        "gbuffer_mrt_count": len(gb),
        "shadow_active_count": len(shadow_active),
        "shadow_candidate_count": len(shadow_cands),
        "gi_active_count": gi_active,
        "gi_nan_total": gi_nan,
        "warnings": warnings,
    }
    if warnings:
        return CheckResult(
            id="visual.shadow_and_gbuffer_health",
            domain="visual",
            name="Shadow map, G-buffer MRT, and GI probe health",
            verdict=Verdict.WARN.value,
            message="; ".join(warnings),
            metric=MetricDelta(value=len(warnings), unit="warnings"),
            evidence={"target": bundle.bundle_id},
            details=details,
        )
    return CheckResult(
        id="visual.shadow_and_gbuffer_health",
        domain="visual",
        name="Shadow map, G-buffer MRT, and GI probe health",
        verdict=Verdict.PASS.value,
        message=(
            f"MRT={len(gb)}, active_shadows={len(shadow_active)}, active_gi_probes={gi_active}"
        ),
        metric=MetricDelta(value=0, unit="warnings"),
        evidence={"target": bundle.bundle_id},
        details=details,
    )


def _eval_d11_perceptual_diff(
    cand_pres: tuple[int, int, bytes] | None,
    base_pres: tuple[int, int, bytes] | None,
    cand_stats: dict[str, Any] | None,
    base_stats: dict[str, Any] | None,
    profile: str,
    target_label: str,
) -> CheckResult:
    if profile not in PROFILE_THRESHOLDS:
        raise ValueError(
            f"unknown visual regression profile {profile!r}; expected one of {sorted(PROFILE_THRESHOLDS)}"
        )
    if cand_pres is None or base_pres is None or cand_stats is None or base_stats is None:
        return CheckResult(
            id="visual.baseline_perceptual_diff",
            domain="visual",
            name="Baseline perceptual SSIM and histogram diff",
            verdict=Verdict.UNKNOWN.value,
            message="missing candidate or baseline presented PNG for perceptual comparison",
            evidence={"target": target_label},
            details={"profile": profile},
        )
    diff = _compute_perceptual_diff(cand_pres, base_pres, cand_stats, base_stats)
    th = PROFILE_THRESHOLDS[profile]
    ssim_c = diff["ssim_coarse"]
    hist_l1 = diff["hist_l1"]
    lum_d = diff["mean_lum_delta"]

    fail_reasons: list[str] = []
    warn_reasons: list[str] = []

    ssim_fail = th["ssim_coarse_fail"]
    ssim_warn = th["ssim_coarse_warn"]
    hist_fail = th["hist_l1_fail"]
    hist_warn = th["hist_l1_warn"]
    lum_warn = th["mean_lum_delta_warn"]

    if ssim_fail is not None and ssim_c < ssim_fail:
        fail_reasons.append(f"ssim_coarse={ssim_c:.3f} < {ssim_fail}")
    elif ssim_warn is not None and ssim_c < ssim_warn:
        warn_reasons.append(f"ssim_coarse={ssim_c:.3f} < {ssim_warn}")

    if hist_fail is not None and hist_l1 > hist_fail:
        fail_reasons.append(f"hist_l1={hist_l1:.3f} > {hist_fail}")
    elif hist_warn is not None and hist_l1 > hist_warn:
        warn_reasons.append(f"hist_l1={hist_l1:.3f} > {hist_warn}")

    if lum_warn is not None and lum_d > lum_warn:
        warn_reasons.append(f"mean_lum_delta={lum_d:.3f} > {lum_warn}")

    details = {
        "profile": profile,
        "ssim_fine": round(diff["ssim_fine"], 4),
        "ssim_coarse": round(diff["ssim_coarse"], 4),
        "hist_l1": round(diff["hist_l1"], 4),
        "mean_lum_delta": round(diff["mean_lum_delta"], 4),
        "rgb_mean_delta": round(diff["rgb_mean_delta"], 4),
        "delta_nonblack_pct": round(diff["delta_nonblack_pct"], 3),
        "thresholds": dict(th),
    }

    if fail_reasons:
        return CheckResult(
            id="visual.baseline_perceptual_diff",
            domain="visual",
            name="Baseline perceptual SSIM and histogram diff",
            verdict=Verdict.FAIL.value,
            message=f"[{profile}] perceptual regression: {', '.join(fail_reasons)}",
            metric=MetricDelta(
                value=round(ssim_c, 4),
                baseline=1.0,
                delta=round(ssim_c - 1.0, 4),
                unit="ssim_coarse",
                threshold_warn=ssim_warn,
                threshold_fail=ssim_fail,
            ),
            evidence={"target": target_label, "role": "presented"},
            details=details,
        )
    if warn_reasons:
        return CheckResult(
            id="visual.baseline_perceptual_diff",
            domain="visual",
            name="Baseline perceptual SSIM and histogram diff",
            verdict=Verdict.WARN.value,
            message=f"[{profile}] perceptual drift: {', '.join(warn_reasons)}",
            metric=MetricDelta(
                value=round(ssim_c, 4),
                baseline=1.0,
                delta=round(ssim_c - 1.0, 4),
                unit="ssim_coarse",
                threshold_warn=ssim_warn,
                threshold_fail=ssim_fail,
            ),
            evidence={"target": target_label, "role": "presented"},
            details=details,
        )
    return CheckResult(
        id="visual.baseline_perceptual_diff",
        domain="visual",
        name="Baseline perceptual SSIM and histogram diff",
        verdict=Verdict.PASS.value,
        message=f"[{profile}] perceptual match (ssim_coarse={ssim_c:.3f}, hist_l1={hist_l1:.3f})",
        metric=MetricDelta(
            value=round(ssim_c, 4),
            baseline=1.0,
            delta=round(ssim_c - 1.0, 4),
            unit="ssim_coarse",
            threshold_warn=ssim_warn,
            threshold_fail=ssim_fail,
        ),
        evidence={"target": target_label, "role": "presented"},
        details=details,
    )


def evaluate(
    candidate: CaptureBundle,
    baseline: CaptureBundle | None = None,
    config: dict[str, Any] | None = None,
) -> list[CheckResult]:
    """Run semantic target matching and calibrated visual detectors (D1-D11)."""
    cfg = dict(config or {})
    profile = str(cfg.get("profile", "checkpoint_same_cam"))
    target_label = candidate.bundle_id

    cand_internal: dict[str, Any] | None = None
    if isinstance(candidate.frame_inspect, dict) and candidate.frame_inspect:
        _, cand_internal = _resolve_targets(candidate.frame_inspect)

    base_internal: dict[str, Any] | None = None
    if baseline is not None and isinstance(baseline.frame_inspect, dict) and baseline.frame_inspect:
        _, base_internal = _resolve_targets(baseline.frame_inspect)

    cand_pres_rgba = (
        _try_load_bundle_target_rgba(candidate, cand_internal["presented"])
        if cand_internal is not None
        else _fallback_presented_rgba(candidate)
    )
    cand_depth_rgba = (
        _try_load_bundle_target_rgba(candidate, cand_internal["main_depth"])
        if cand_internal is not None
        else None
    )
    cand_hdr_rgba = (
        _try_load_bundle_target_rgba(candidate, cand_internal["hdr_scene"])
        if cand_internal is not None
        else None
    )

    base_pres_rgba: tuple[int, int, bytes] | None = None
    base_depth_rgba: tuple[int, int, bytes] | None = None
    if baseline is not None:
        base_pres_rgba = (
            _try_load_bundle_target_rgba(baseline, base_internal["presented"])
            if base_internal is not None
            else _fallback_presented_rgba(baseline)
        )
        base_depth_rgba = (
            _try_load_bundle_target_rgba(baseline, base_internal["main_depth"])
            if base_internal is not None
            else None
        )

    cand_stats = (
        analyze_rgba_image(cand_pres_rgba[0], cand_pres_rgba[1], cand_pres_rgba[2])
        if cand_pres_rgba is not None
        else None
    )
    base_stats = (
        analyze_rgba_image(base_pres_rgba[0], base_pres_rgba[1], base_pres_rgba[2])
        if base_pres_rgba is not None
        else None
    )
    depth_seg = (
        _compute_depth_segmented_lighting(cand_pres_rgba, cand_depth_rgba)
        if cand_pres_rgba is not None and cand_depth_rgba is not None
        else None
    )
    base_depth_seg = (
        _compute_depth_segmented_lighting(base_pres_rgba, base_depth_rgba)
        if base_pres_rgba is not None and base_depth_rgba is not None
        else None
    )

    d1 = _eval_d1_periodic_dither(cand_stats, target_label)
    d2 = _eval_d2_uniform_collapse(cand_stats, target_label)
    d3 = _eval_d3_near_black(cand_stats, target_label)
    d4 = _eval_d4_checkerboard(cand_stats, target_label)
    d5 = _eval_d5_main_depth(candidate, cand_internal, cand_depth_rgba)
    d6 = _eval_d6_hdr_scene(candidate, cand_internal, base_internal, cand_hdr_rgba)
    d7 = _eval_d7_broken_present(d1, d2, d3, d4, d5, d6, target_label)
    d8 = _eval_d8_lighting_cutoff(cand_stats, base_stats, depth_seg, base_depth_seg, target_label)
    d9 = _eval_d9_spatial_cutout(
        cand_pres_rgba, cand_depth_rgba, base_pres_rgba, base_depth_rgba, target_label
    )
    d10 = _eval_d10_shadow_gbuffer_health(candidate, cand_internal, base_internal)

    results = [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10]
    if baseline is not None:
        results.append(
            _eval_d11_perceptual_diff(
                cand_pres_rgba, base_pres_rgba, cand_stats, base_stats, profile, target_label
            )
        )
    return results
