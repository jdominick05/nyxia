"""Clean-room procedural synthetic fixtures for regression self-tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Callable

from .contracts import SCHEMA_VERSION, write_json_atomic

_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from visual_check import encode_rgba_png  # noqa: E402

_UNSET: Any = object()


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def make_rgba_png(
    path: Path | str,
    width: int,
    height: int,
    pixel_fn: Callable[[int, int], tuple[int, int, int, int]],
    *,
    level: int = 1,
) -> Path:
    """Generate a procedural 8-bit RGBA PNG using ``visual_check.encode_rgba_png``."""
    if width <= 0 or height <= 0:
        raise ValueError("PNG width and height must be positive")
    buf = bytearray(width * height * 4)
    offset = 0
    for y in range(height):
        for x in range(width):
            r, g, b, a = pixel_fn(x, y)
            buf[offset] = r & 0xFF
            buf[offset + 1] = g & 0xFF
            buf[offset + 2] = b & 0xFF
            buf[offset + 3] = a & 0xFF
            offset += 4
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_rgba_png(width, height, bytes(buf), level=level))
    return out


def make_synthetic_rgba_bytes(
    width: int,
    height: int,
    pixel_fn: Callable[[int, int], tuple[int, int, int, int]],
    *,
    level: int = 1,
) -> bytes:
    """Return encoded RGBA PNG bytes from a procedural pixel callback."""
    buf = bytearray(width * height * 4)
    offset = 0
    for y in range(height):
        for x in range(width):
            r, g, b, a = pixel_fn(x, y)
            buf[offset] = r & 0xFF
            buf[offset + 1] = g & 0xFF
            buf[offset + 2] = b & 0xFF
            buf[offset + 3] = a & 0xFF
            offset += 4
    return encode_rgba_png(width, height, bytes(buf), level=level)


def make_synthetic_summary(**overrides: Any) -> dict[str, Any]:
    """Return a clean-room synthetic ``BootProbeSummary`` v1 dictionary."""
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "entry",
        "status": "EXITED",
        "exit_code": 0,
        "timeout_ms": 10000,
        "elapsed_ms": 420,
        "entry": "app/synthetic.exe",
        "gpu_runtime": "vulkan_1_3",
        "faults": {
            "host_fault_logs": 0,
            "guest_faults": 0,
            "guest_breakpoints": 0,
        },
        "hle": {
            "trace_requested": False,
            "recent_calls_retained": 0,
        },
        "d3d12": {
            "trace_enabled": False,
        },
        "frames_presented": 120,
        "first_frame_dumped": False,
        "first_frame_dimensions": None,
        "first_nonblack_frame_dumped": False,
        "first_nonblack_frame_dimensions": None,
        "first_nonblack_frame_index": None,
        "last_frame_dumped": True,
        "last_frame_dimensions": [1280, 720],
        "last_frame_index": 119,
        "frame_at_dumps": [],
        "gpu_milestones": {
            "successful_compute_psos": 12,
            "successful_graphics_psos": 24,
            "successful_mesh_psos": 0,
            "compute_dispatches": 300,
            "draw_calls": 1800,
            "command_list_submissions": 240,
            "completed_gpu_submissions": 240,
            "presented_frames": 120,
            "draw_calls_attempted": 1800,
            "draw_calls_rejected": 0,
            "compute_dispatches_attempted": 300,
            "compute_dispatches_rejected": 0,
            "execute_indirect_calls": 40,
            "render_target_clears": 240,
            "cmdlist_close_errors": 0,
            "cmdlist_reset_errors": 0,
            "unavailable_psos_created": 0,
            "unavailable_pso_draws_skipped": 0,
            "unavailable_pso_dispatches_skipped": 0,
            "inline_va_dispatches_skipped": 0,
            "inline_va_draws_skipped": 0,
            "unbounded_psb_bitcast_dispatches_skipped": 0,
            "unbounded_psb_bitcast_draws_skipped": 0,
            "diag_psb_uma_admitted": 0,
            "diag_psb_uma_rejected_unknown": 0,
            "diag_psb_uma_gpu_faults": 0,
            "diag_shadow_admitted": 0,
            "diag_shadow_slabs_created": 0,
            "diag_shadow_bytes_allocated": 0,
            "diag_shadow_refreshes": 0,
        },
        "host_resources": {
            "live_buffers": 32,
            "live_textures": 16,
            "live_pipelines": 36,
        },
        "fssm_shader_compilation": {},
        "upload_flush": {},
        "resource_memory_profile": {},
        "execute_indirect": {},
        "xbox_cmdlist_ext_slots": [],
        "dstorage": {},
    }
    return _deep_merge(base, overrides)


def _color_patch(name: str, w: int, h: int, rgb_max: float) -> dict[str, Any]:
    return {
        "name": name,
        "offset": [0, 0],
        "extent": [w, h],
        "stats": {
            "kind": "color",
            "pixel_count": w * h,
            "min": [0.02, 0.03, 0.04, 1.0],
            "max": [rgb_max, rgb_max * 0.9, rgb_max * 0.8, 1.0],
            "mean": [rgb_max * 0.35, rgb_max * 0.3, rgb_max * 0.25, 1.0],
            "center_px": [rgb_max * 0.4, rgb_max * 0.35, rgb_max * 0.3, 1.0],
            "nonzero_pct": 100.0,
            "nan_count": 0,
            "inf_count": 0,
        },
        "skip_reason": None,
    }


def make_synthetic_frame_inspect(**overrides: Any) -> dict[str, Any]:
    """Return a clean-room synthetic ``frame_inspect.json`` v1 dictionary."""
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "sample_timing": "end_of_frame",
        "start_frame": 100,
        "end_frame": 100,
        "truncated": False,
        "bytes_used": 4096,
        "max_bytes": 67108864,
        "png_targets_limit": 8,
        "png_exports_written": 5,
        "skip_counter_deltas": {
            "unavailable_pso_draws": 0,
            "unavailable_pso_dispatches": 0,
            "inline_va_draws": 0,
            "inline_va_dispatches": 0,
            "unbounded_psb_bitcast_draws": 0,
            "unbounded_psb_bitcast_dispatches": 0,
            "rt_stage_gated_dispatches": 0,
        },
        "skip_events": [],
        "passes": [
            {
                "pass_ordinal": 0,
                "kind": "draw",
                "submission_index": 0,
                "rtvs": [
                    {
                        "tex_id": 30,
                        "width": 1280,
                        "height": 720,
                        "format": "R8G8B8A8Unorm",
                        "state": "render_target",
                        "mip_level": 0,
                        "array_layer": 0,
                    }
                ],
                "dsv": {
                    "tex_id": 20,
                    "width": 1280,
                    "height": 720,
                    "format": "D32Float",
                    "state": "depth_write",
                    "mip_level": 0,
                    "array_layer": 0,
                },
                "writes": [20, 30],
                "reads": [],
                "viewport": {
                    "x": 0.0,
                    "y": 0.0,
                    "width": 1280.0,
                    "height": 720.0,
                    "min_depth": 0.0,
                    "max_depth": 1.0,
                },
                "scissor": {"x": 0, "y": 0, "width": 1280, "height": 720},
                "depth_test": True,
                "depth_write": True,
                "blend0_enabled": False,
                "write_mask0": 15,
                "pso_ordinal": 1,
                "pso_stage": "graphics",
                "draw_count": 42,
                "indirect_count": 0,
                "dispatch_count": 0,
                "pso_draws": [],
                "pso_draws_truncated": False,
                "indirect_args": [],
            },
            {
                "pass_ordinal": 1,
                "kind": "draw",
                "submission_index": 0,
                "rtvs": [
                    {
                        "tex_id": 40,
                        "width": 1280,
                        "height": 720,
                        "format": "R16G16B16A16Float",
                        "state": "render_target",
                        "mip_level": 0,
                        "array_layer": 0,
                    }
                ],
                "dsv": None,
                "writes": [40],
                "reads": [20, 30],
                "viewport": {
                    "x": 0.0,
                    "y": 0.0,
                    "width": 1280.0,
                    "height": 720.0,
                    "min_depth": 0.0,
                    "max_depth": 1.0,
                },
                "scissor": {"x": 0, "y": 0, "width": 1280, "height": 720},
                "depth_test": False,
                "depth_write": False,
                "blend0_enabled": False,
                "write_mask0": 15,
                "pso_ordinal": 2,
                "pso_stage": "graphics",
                "draw_count": 1,
                "indirect_count": 0,
                "dispatch_count": 0,
                "pso_draws": [],
                "pso_draws_truncated": False,
                "indirect_args": [],
            },
            {
                "pass_ordinal": 2,
                "kind": "draw",
                "submission_index": 0,
                "rtvs": [
                    {
                        "tex_id": 50,
                        "width": 1280,
                        "height": 720,
                        "format": "R8G8B8A8Unorm",
                        "state": "render_target",
                        "mip_level": 0,
                        "array_layer": 0,
                    }
                ],
                "dsv": None,
                "writes": [50],
                "reads": [40],
                "viewport": {
                    "x": 0.0,
                    "y": 0.0,
                    "width": 1280.0,
                    "height": 720.0,
                    "min_depth": 0.0,
                    "max_depth": 1.0,
                },
                "scissor": {"x": 0, "y": 0, "width": 1280, "height": 720},
                "depth_test": False,
                "depth_write": False,
                "blend0_enabled": False,
                "write_mask0": 15,
                "pso_ordinal": 3,
                "pso_stage": "graphics",
                "draw_count": 1,
                "indirect_count": 0,
                "dispatch_count": 0,
                "pso_draws": [],
                "pso_draws_truncated": False,
                "indirect_args": [],
            },
            {
                "pass_ordinal": 3,
                "kind": "present",
                "submission_index": 0,
                "rtvs": [],
                "dsv": None,
                "writes": [10],
                "reads": [50],
                "viewport": None,
                "scissor": None,
                "depth_test": None,
                "depth_write": None,
                "blend0_enabled": None,
                "write_mask0": None,
                "pso_ordinal": None,
                "pso_stage": None,
                "draw_count": 0,
                "indirect_count": 0,
                "dispatch_count": 0,
                "pso_draws": [],
                "pso_draws_truncated": False,
                "indirect_args": [],
            },
        ],
        "graph": [
            {"tex_id": 10, "producers": [3], "consumers": []},
            {"tex_id": 20, "producers": [0], "consumers": [1]},
            {"tex_id": 30, "producers": [0], "consumers": [1]},
            {"tex_id": 40, "producers": [1], "consumers": [2]},
            {"tex_id": 50, "producers": [2], "consumers": [3]},
        ],
        "targets": [
            {
                "tex_id": 10,
                "role": "presented",
                "width": 1280,
                "height": 720,
                "sample_count": 1,
                "format": "B8G8R8A8Unorm",
                "tracked_state": "present",
                "skip_reason": None,
                "patches": [_color_patch("full", 16, 16, 0.92)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": "tex10_presented.png",
                "png_skip_reason": None,
            },
            {
                "tex_id": 20,
                "role": "depth",
                "width": 1280,
                "height": 720,
                "sample_count": 1,
                "format": "D32Float",
                "tracked_state": "depth_write",
                "skip_reason": None,
                "patches": [],
                "depth_summary": {
                    "kind": "depth",
                    "pixel_count": 256,
                    "min_depth": 0.05,
                    "max_depth": 0.98,
                    "center_depth": 0.45,
                    "non_clear_vs_0_pct": 88.0,
                    "non_clear_vs_1_pct": 92.0,
                    "nan_count": 0,
                    "inf_count": 0,
                },
                "integer_summary": None,
                "png_file": "tex20_depth.png",
                "png_skip_reason": None,
            },
            {
                "tex_id": 30,
                "role": "color",
                "width": 1280,
                "height": 720,
                "sample_count": 1,
                "format": "R8G8B8A8Unorm",
                "tracked_state": "render_target",
                "skip_reason": None,
                "patches": [_color_patch("full", 16, 16, 0.85)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": "tex30_gbuffer.png",
                "png_skip_reason": None,
            },
            {
                "tex_id": 40,
                "role": "hdr_color",
                "width": 1280,
                "height": 720,
                "sample_count": 1,
                "format": "R16G16B16A16Float",
                "tracked_state": "render_target",
                "skip_reason": None,
                "patches": [_color_patch("full", 16, 16, 1.75)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": "tex40_hdr_scene.png",
                "png_skip_reason": None,
            },
            {
                "tex_id": 50,
                "role": "color",
                "width": 1280,
                "height": 720,
                "sample_count": 1,
                "format": "R8G8B8A8Unorm",
                "tracked_state": "render_target",
                "skip_reason": None,
                "patches": [_color_patch("full", 16, 16, 0.90)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": "tex50_compositor.png",
                "png_skip_reason": None,
            },
        ],
        "pass_boundary_samples": [],
    }
    return _deep_merge(base, overrides)


def _default_synthetic_pngs() -> dict[str, bytes]:
    return {
        "frame_inspect/tex10_presented.png": make_synthetic_rgba_bytes(
            16, 16, lambda x, y: (32 + x * 12, 48 + y * 10, 96 + ((x + y) * 4), 255)
        ),
        "frame_inspect/tex20_depth.png": make_synthetic_rgba_bytes(
            16, 16, lambda x, y: (v := 20 + y * 14, v, v, 255)
        ),
        "frame_inspect/tex30_gbuffer.png": make_synthetic_rgba_bytes(
            16, 16, lambda x, y: (x * 16, y * 16, 128, 255)
        ),
        "frame_inspect/tex40_hdr_scene.png": make_synthetic_rgba_bytes(
            16, 16, lambda x, y: (64 + x * 10, 80 + y * 9, 100 + x * 5, 255)
        ),
        "frame_inspect/tex50_compositor.png": make_synthetic_rgba_bytes(
            16, 16, lambda x, y: (40 + x * 11, 52 + y * 10, 92 + ((x + y) * 4), 255)
        ),
    }


def make_synthetic_bundle(
    root_dir: Path | str,
    *,
    summary: dict[str, Any] | None = _UNSET,
    frame_inspect: dict[str, Any] | None = _UNSET,
    stderr_text: str | None = _UNSET,
    stdout_text: str | None = None,
    pngs: dict[str, bytes] | None = _UNSET,
    run_meta: dict[str, Any] | None = _UNSET,
    bench_report: dict[str, Any] | None = None,
) -> Path:
    """Create a synthetic capture bundle directory for offline testing.

    Pass ``None`` explicitly for any artifact to omit it from disk.
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    summary_val = make_synthetic_summary() if summary is _UNSET else summary
    if summary_val is not None:
        write_json_atomic(root / "summary.json", summary_val)

    fi_val = make_synthetic_frame_inspect() if frame_inspect is _UNSET else frame_inspect
    if fi_val is not None:
        fi_dir = root / "frame_inspect"
        fi_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(fi_dir / "frame_inspect.json", fi_val)

    if bench_report is not None:
        write_json_atomic(root / "bench_report.json", bench_report)

    meta_val = (
        {
            "source_kind": "synthetic",
            "git_rev": "0000000",
            "build_profile": "release",
            "platform": {"os": "unknown", "arch": "x86_64", "gpu_runtime": "vulkan_1_3"},
        }
        if run_meta is _UNSET
        else run_meta
    )
    if meta_val is not None:
        write_json_atomic(root / "run_meta.json", meta_val)

    stderr_val = (
        "[nyxia-boot] status=EXITED frames=120\n"
        "[frame_inspect] action=done frame=100\n"
        if stderr_text is _UNSET
        else stderr_text
    )
    if stderr_val is not None:
        (root / "stderr.log").write_text(stderr_val, encoding="utf-8", newline="\n")

    if stdout_text is not None:
        (root / "stdout.log").write_text(stdout_text, encoding="utf-8", newline="\n")

    png_map = _default_synthetic_pngs() if pngs is _UNSET else (pngs or {})
    for rel_path, content in png_map.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    return root
