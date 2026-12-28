"""Clean-room procedural tests for semantic target matching and D1-D11 visual detectors."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from regression import CaptureBundle, Verdict, load_bundle
from regression import visual as reg_visual
from regression.fixtures import (
    make_synthetic_bundle,
    make_synthetic_frame_inspect,
    make_synthetic_rgba_bytes,
)

# Dimensions divisible by 16 and 9, and > 128 on both axes for lag-64 dither checks.
_W = 160
_H = 144


def _clamp_u8(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 1.0:
        return 255
    return int(round(val * 255.0))


def _make_good_scene_bytes(
    *,
    width: int = _W,
    height: int = _H,
    shift_x: int = 0,
    grain: float = 0.0,
    brightness: float = 1.0,
    radial_alpha: bool = True,
    letterbox_rows: int = 0,
    dark_fg: bool = False,
    rect_cutout: bool = False,
    seed: int = 7,
) -> tuple[bytes, bytes]:
    """Build synthetic (presented_rgba_png, depth_rgba_png) with organic 3D-like gradients."""
    rng = random.Random(seed)
    cx = width * 0.5 + shift_x
    cy = height * 0.62
    rx = width * 0.34
    ry = height * 0.38

    pres_buf = bytearray(width * height * 4)
    depth_buf = bytearray(width * height * 4)

    for y in range(height):
        in_bar = y < letterbox_rows or y >= (height - letterbox_rows)
        ty = y / max(1, height - 1)
        for x in range(width):
            tx = x / max(1, width - 1)
            off = (y * width + x) * 4

            # Smooth reverse-Z depth: sky=0.0, foreground ellipse ramp 0.58..0.92.
            dx = (x - cx) / rx
            dy = (y - cy) / ry
            d2 = dx * dx + dy * dy
            if d2 <= 1.0:
                dp = 0.58 + 0.34 * (1.0 - d2)
            elif ty > 0.58:
                dp = 0.08 + 0.14 * ((ty - 0.58) / 0.42)
            else:
                dp = 0.0

            dv = _clamp_u8(dp)
            depth_buf[off] = dv
            depth_buf[off + 1] = dv
            depth_buf[off + 2] = dv
            depth_buf[off + 3] = 255

            if in_bar:
                r = g = b = 0.0
            elif d2 <= 1.0:
                if rect_cutout and (60 <= x < 100) and (52 <= y < 92):
                    r = g = b = 0.0
                elif dark_fg:
                    r = 0.002
                    g = 0.002
                    b = 0.003
                else:
                    # Smooth sunlit foreground shading (no sharp internal axis-aligned edges)
                    shade = 0.28 + 0.38 * (1.0 - 0.65 * d2) + 0.12 * (1.0 - tx)
                    r = shade * 0.92
                    g = shade * 0.78
                    b = shade * 0.64
            elif ty > 0.58:
                if dark_fg:
                    r = 0.002
                    g = 0.002
                    b = 0.003
                else:
                    gt = (ty - 0.58) / 0.42
                    r = 0.18 + 0.10 * gt + 0.04 * tx
                    g = 0.20 + 0.08 * gt
                    b = 0.16 + 0.06 * (1.0 - gt)
            else:
                st = ty / 0.58
                r = 0.22 + 0.34 * st + 0.04 * tx
                g = 0.32 + 0.30 * st
                b = 0.56 + 0.20 * (1.0 - st)

            if not in_bar:
                r *= brightness
                g *= brightness
                b *= brightness
                if grain > 0.0:
                    noise = rng.uniform(-grain, grain)
                    r += noise
                    g += noise
                    b += noise

            if radial_alpha:
                # High-frequency radial mask in alpha (must NOT affect RGB checks!)
                adx = (x - width * 0.5) / (width * 0.5)
                ady = (y - height * 0.5) / (height * 0.5)
                ar = min(1.0, (adx * adx + ady * ady) ** 0.5)
                alpha_f = 0.22 + 0.78 * ar
                if (x ^ y) & 1:
                    alpha_f = max(0.0, alpha_f - 0.08)
                a = _clamp_u8(alpha_f)
            else:
                a = 255

            pres_buf[off] = _clamp_u8(r)
            pres_buf[off + 1] = _clamp_u8(g)
            pres_buf[off + 2] = _clamp_u8(b)
            pres_buf[off + 3] = a

    from visual_check import encode_rgba_png

    return (
        encode_rgba_png(width, height, bytes(pres_buf), level=1),
        encode_rgba_png(width, height, bytes(depth_buf), level=1),
    )


def _make_dither_64_tile_bytes(
    *,
    width: int = _W,
    height: int = _H,
    color: tuple[int, int, int, int] = (255, 0, 255, 0),
    seed: int = 42,
) -> bytes:
    rng = random.Random(seed)
    tile = [[rng.randint(0, 1) for _ in range(64)] for _ in range(64)]
    r_hi, g_hi, b_hi, a_val = color
    return make_synthetic_rgba_bytes(
        width,
        height,
        lambda x, y: (r_hi, g_hi, b_hi, a_val) if tile[y & 63][x & 63] else (0, 0, 0, a_val),
    )


def _make_rich_frame_inspect(
    *,
    id_offset: int = 0,
    truncated: bool = False,
    omit_hdr_when_truncated: bool = False,
    depth_min: float = 0.0,
    depth_max: float = 0.92,
    depth_nan: int = 0,
    hdr_max_rgb: float = 1.45,
    hdr_nonzero_pct: float = 100.0,
    hdr_nan: int = 0,
    include_sentinel_scratch: bool = True,
    include_unused_swap_depth: bool = True,
    graphics_kind: str = "graphics",
    present_reads_presented: bool = False,
    include_shadow_and_gi: bool = False,
    gi_nan: int = 0,
    shadow_active: bool = True,
    include_r8_mask_color: bool = False,
) -> dict[str, Any]:
    """Build a realistic multi-pass frame_inspect dict with configurable ID shifts."""
    o = id_offset
    t_pres = 4 + o
    t_swap_depth = 9 + o
    t_main_depth = 21 + o
    t_gb0 = 31 + o
    t_gb1 = 32 + o
    t_gb2 = 33 + o
    t_hdr = 41 + o
    t_comp = 51 + o
    t_r8_mask = 55 + o
    t_shadow_sq = 61 + o
    t_shadow_rect = 62 + o
    t_gi_hdr = 71 + o
    t_gi_int = 72 + o
    t_scratch = 90 + o

    def _patch(max_v: float, *, nan_c: int = 0, nz: float = 100.0) -> dict[str, Any]:
        return {
            "name": "center",
            "offset": [0, 0],
            "extent": [16, 16],
            "stats": {
                "kind": "color",
                "pixel_count": 256,
                "min": [0.0, 0.0, 0.0, 1.0],
                "max": [max_v, max_v, max_v, 1.0],
                "mean": [max_v * 0.4, max_v * 0.4, max_v * 0.4, 1.0],
                "center_px": [max_v * 0.5, max_v * 0.5, max_v * 0.5, 1.0],
                "nonzero_pct": nz,
                "nan_count": nan_c,
                "inf_count": 0,
            },
            "skip_reason": None,
        }

    targets: list[dict[str, Any]] = [
        {
            "tex_id": t_pres,
            "role": "presented",
            "width": _W,
            "height": _H,
            "sample_count": 1,
            "format": "R8G8B8A8Unorm",
            "tracked_state": "present",
            "skip_reason": None,
            "patches": [_patch(0.9)],
            "depth_summary": None,
            "integer_summary": None,
            "png_file": f"tex{t_pres}_presented.png",
            "png_skip_reason": None,
        },
        {
            "tex_id": t_main_depth,
            "role": "depth",
            "width": _W,
            "height": _H,
            "sample_count": 1,
            "format": "D32FloatS8Uint",
            "tracked_state": "depth_write",
            "skip_reason": None,
            "patches": [],
            "depth_summary": {
                "kind": "depth",
                "pixel_count": 256,
                "min_depth": depth_min,
                "max_depth": depth_max,
                "center_depth": 0.5 * (depth_min + depth_max),
                "non_clear_vs_0_pct": 65.0 if (depth_max - depth_min) > 1e-4 else 0.0,
                "non_clear_vs_1_pct": 95.0 if (depth_max - depth_min) > 1e-4 else 0.0,
                "nan_count": depth_nan,
                "inf_count": 0,
            },
            "integer_summary": None,
            "png_file": f"tex{t_main_depth}_depth.png",
            "png_skip_reason": None,
        },
        {
            "tex_id": t_gb0,
            "role": "color",
            "width": _W,
            "height": _H,
            "sample_count": 1,
            "format": "R8G8B8A8Unorm",
            "tracked_state": "render_target",
            "skip_reason": None,
            "patches": [_patch(0.8)],
            "depth_summary": None,
            "integer_summary": None,
            "png_file": None,
            "png_skip_reason": "budget",
        },
        {
            "tex_id": t_gb1,
            "role": "color",
            "width": _W,
            "height": _H,
            "sample_count": 1,
            "format": "R8G8B8A8Unorm",
            "tracked_state": "render_target",
            "skip_reason": None,
            "patches": [_patch(0.7)],
            "depth_summary": None,
            "integer_summary": None,
            "png_file": None,
            "png_skip_reason": "budget",
        },
        {
            "tex_id": t_gb2,
            "role": "hdr_color",
            "width": _W,
            "height": _H,
            "sample_count": 1,
            "format": "R16G16Float",
            "tracked_state": "render_target",
            "skip_reason": None,
            "patches": [_patch(0.5)],
            "depth_summary": None,
            "integer_summary": None,
            "png_file": None,
            "png_skip_reason": "budget",
        },
        {
            "tex_id": t_comp,
            "role": "color",
            "width": _W,
            "height": _H,
            "sample_count": 1,
            "format": "R8G8B8A8Unorm",
            "tracked_state": "render_target",
            "skip_reason": None,
            "patches": [_patch(0.88)],
            "depth_summary": None,
            "integer_summary": None,
            "png_file": None,
            "png_skip_reason": "budget",
        },
    ]

    if include_unused_swap_depth:
        targets.append(
            {
                "tex_id": t_swap_depth,
                "role": "depth",
                "width": _W * 2,
                "height": _H * 2,
                "sample_count": 1,
                "format": "D32FloatS8Uint",
                "tracked_state": "depth_write",
                "skip_reason": None,
                "patches": [],
                "depth_summary": {
                    "kind": "depth",
                    "pixel_count": 256,
                    "min_depth": 0.0,
                    "max_depth": 0.0,
                    "center_depth": 0.0,
                    "non_clear_vs_0_pct": 0.0,
                    "non_clear_vs_1_pct": 100.0,
                    "nan_count": 0,
                    "inf_count": 0,
                },
                "integer_summary": None,
                "png_file": None,
                "png_skip_reason": None,
            }
        )

    if not omit_hdr_when_truncated:
        targets.append(
            {
                "tex_id": t_hdr,
                "role": "hdr_color",
                "width": _W,
                "height": _H,
                "sample_count": 1,
                "format": "R16G16B16A16Float",
                "tracked_state": "render_target",
                "skip_reason": None,
                "patches": [_patch(hdr_max_rgb, nan_c=hdr_nan, nz=hdr_nonzero_pct)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": None,
                "png_skip_reason": "priority",
            }
        )

    if include_sentinel_scratch:
        targets.append(
            {
                "tex_id": t_scratch,
                "role": "hdr_color",
                "width": 64,
                "height": 32,
                "sample_count": 1,
                "format": "R32Float",
                "tracked_state": "uav",
                "skip_reason": None,
                "patches": [_patch(0.0, nan_c=1024, nz=0.0)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": None,
                "png_skip_reason": None,
            }
        )

    if include_r8_mask_color:
        targets.append(
            {
                "tex_id": t_r8_mask,
                "role": "color",
                "width": _W,
                "height": _H,
                "sample_count": 1,
                "format": "R8Unorm",
                "tracked_state": "uav",
                "skip_reason": None,
                "patches": [_patch(0.5)],
                "depth_summary": None,
                "integer_summary": None,
                "png_file": None,
                "png_skip_reason": None,
            }
        )

    if include_shadow_and_gi:
        sh_max = 0.85 if shadow_active else 0.0
        targets.extend(
            [
                {
                    "tex_id": t_shadow_sq,
                    "role": "depth",
                    "width": 512,
                    "height": 512,
                    "sample_count": 1,
                    "format": "D16Unorm",
                    "tracked_state": "depth_write",
                    "skip_reason": None,
                    "patches": [],
                    "depth_summary": {
                        "kind": "depth",
                        "pixel_count": 256,
                        "min_depth": 0.0,
                        "max_depth": sh_max,
                        "center_depth": 0.5 * sh_max,
                        "non_clear_vs_0_pct": 50.0 if shadow_active else 0.0,
                        "non_clear_vs_1_pct": 100.0,
                        "nan_count": 0,
                        "inf_count": 0,
                    },
                    "integer_summary": None,
                    "png_file": None,
                    "png_skip_reason": None,
                },
                {
                    "tex_id": t_shadow_rect,
                    "role": "depth",
                    "width": 512,
                    "height": 1024,
                    "sample_count": 1,
                    "format": "D16Unorm",
                    "tracked_state": "depth_write",
                    "skip_reason": None,
                    "patches": [],
                    "depth_summary": {
                        "kind": "depth",
                        "pixel_count": 256,
                        "min_depth": 0.0,
                        "max_depth": sh_max,
                        "center_depth": 0.5 * sh_max,
                        "non_clear_vs_0_pct": 50.0 if shadow_active else 0.0,
                        "non_clear_vs_1_pct": 100.0,
                        "nan_count": 0,
                        "inf_count": 0,
                    },
                    "integer_summary": None,
                    "png_file": None,
                    "png_skip_reason": None,
                },
                {
                    "tex_id": t_gi_hdr,
                    "role": "hdr_color",
                    "width": 256,
                    "height": 256,
                    "sample_count": 1,
                    "format": "R16G16B16A16Float",
                    "tracked_state": "uav",
                    "skip_reason": None,
                    "patches": [_patch(0.6 if shadow_active else 0.0, nan_c=gi_nan)],
                    "depth_summary": None,
                    "integer_summary": None,
                    "png_file": None,
                    "png_skip_reason": None,
                },
                {
                    "tex_id": t_gi_int,
                    "role": "integer",
                    "width": 128,
                    "height": 128,
                    "sample_count": 1,
                    "format": "R32Uint",
                    "tracked_state": "uav",
                    "skip_reason": None,
                    "patches": [],
                    "depth_summary": None,
                    "integer_summary": {"nonzero_count": 42 if shadow_active else 0},
                    "png_file": None,
                    "png_skip_reason": None,
                },
            ]
        )

    passes: list[dict[str, Any]] = [
        {
            "pass_ordinal": 0,
            "kind": graphics_kind,
            "submission_index": 0,
            "rtvs": [
                {"tex_id": t_gb0, "width": _W, "height": _H, "format": "R8G8B8A8Unorm"},
                {"tex_id": t_gb1, "width": _W, "height": _H, "format": "R8G8B8A8Unorm"},
                {"tex_id": t_gb2, "width": _W, "height": _H, "format": "R16G16Float"},
            ],
            "dsv": {"tex_id": t_main_depth, "width": _W, "height": _H, "format": "D32FloatS8Uint"},
            "writes": [t_main_depth, t_gb0, t_gb1, t_gb2],
            "reads": [],
            "draw_count": 32,
            "indirect_count": 16,
            "dispatch_count": 0,
        }
    ]
    graph: list[dict[str, Any]] = [
        {"tex_id": t_main_depth, "producers": [0], "consumers": []},
        {"tex_id": t_gb0, "producers": [0], "consumers": []},
        {"tex_id": t_gb1, "producers": [0], "consumers": []},
        {"tex_id": t_gb2, "producers": [0], "consumers": []},
    ]

    if not truncated:
        pres_writes = [] if present_reads_presented else [t_pres]
        pres_reads = [t_pres] if present_reads_presented else [t_comp]
        passes.extend(
            [
                {
                    "pass_ordinal": 1,
                    "kind": graphics_kind,
                    "submission_index": 0,
                    "rtvs": [
                        {"tex_id": t_hdr, "width": _W, "height": _H, "format": "R16G16B16A16Float"}
                    ],
                    "dsv": None,
                    "writes": [t_hdr],
                    "reads": [t_main_depth, t_gb0, t_gb1, t_gb2],
                    "draw_count": 12,
                    "indirect_count": 0,
                    "dispatch_count": 0,
                },
                {
                    "pass_ordinal": 2,
                    "kind": graphics_kind,
                    "submission_index": 0,
                    "rtvs": [{"tex_id": t_comp, "width": _W, "height": _H, "format": "R8G8B8A8Unorm"}],
                    "dsv": None,
                    "writes": [t_comp],
                    "reads": [t_hdr],
                    "draw_count": 1,
                    "indirect_count": 0,
                    "dispatch_count": 0,
                },
                {
                    "pass_ordinal": 3,
                    "kind": "present",
                    "submission_index": 0,
                    "rtvs": [],
                    "dsv": None,
                    "writes": pres_writes,
                    "reads": pres_reads,
                    "draw_count": 0,
                    "indirect_count": 0,
                    "dispatch_count": 0,
                },
            ]
        )
        if include_r8_mask_color:
            passes.append(
                {
                    "pass_ordinal": 4,
                    "kind": "compute",
                    "submission_index": 0,
                    "rtvs": [],
                    "dsv": None,
                    "writes": [t_r8_mask],
                    "reads": [t_hdr],
                    "draw_count": 0,
                    "indirect_count": 0,
                    "dispatch_count": 1,
                }
            )
            passes.append(
                {
                    "pass_ordinal": 5,
                    "kind": "clear",
                    "submission_index": 0,
                    "rtvs": [],
                    "dsv": None,
                    "writes": [t_r8_mask],
                    "reads": [],
                    "draw_count": 0,
                    "indirect_count": 0,
                    "dispatch_count": 0,
                }
            )
            passes.append(
                {
                    "pass_ordinal": 6,
                    "kind": "copy",
                    "submission_index": 0,
                    "rtvs": [],
                    "dsv": None,
                    "writes": [t_r8_mask],
                    "reads": [t_comp],
                    "draw_count": 0,
                    "indirect_count": 0,
                    "dispatch_count": 0,
                }
            )
        graph[0]["consumers"] = [1]
        graph[1]["consumers"] = [1]
        graph[2]["consumers"] = [1]
        graph[3]["consumers"] = [1]
        graph.extend(
            [
                {"tex_id": t_hdr, "producers": [1], "consumers": [2]},
                {"tex_id": t_comp, "producers": [2], "consumers": [3]},
                {"tex_id": t_pres, "producers": [3], "consumers": []},
            ]
        )

    return make_synthetic_frame_inspect(
        truncated=truncated,
        passes=passes,
        graph=graph,
        targets=targets,
        png_exports_written=2,
    )


def _by_id(results: list[Any]) -> dict[str, Any]:
    return {r.id: r for r in results}


def _load_temp_bundle(
    tmp: Path,
    name: str,
    *,
    fi: dict[str, Any] | None,
    pres_png: bytes | None,
    depth_png: bytes | None,
    id_offset: int = 0,
) -> CaptureBundle:
    t_pres = 4 + id_offset
    t_depth = 21 + id_offset
    pngs: dict[str, bytes] = {}
    if pres_png is not None:
        pngs[f"frame_inspect/tex{t_pres}_presented.png"] = pres_png
    if depth_png is not None:
        pngs[f"frame_inspect/tex{t_depth}_depth.png"] = depth_png
    d = make_synthetic_bundle(tmp / name, frame_inspect=fi, pngs=pngs)
    return load_bundle(d)


class TestVisualRegressionAnalyzer(unittest.TestCase):
    def test_semantic_matching_ignores_tex_id_shifts_and_unused_swap_depth(self) -> None:
        fi_a = _make_rich_frame_inspect(id_offset=0)
        fi_b = _make_rich_frame_inspect(id_offset=500)
        ma = reg_visual.match_semantic_targets(fi_a)
        mb = reg_visual.match_semantic_targets(fi_b)

        for slot in ("presented", "main_depth", "hdr_scene"):
            self.assertTrue(ma[slot]["matched"])
            self.assertTrue(mb[slot]["matched"])
            self.assertEqual(ma[slot]["width"], mb[slot]["width"])
            self.assertEqual(ma[slot]["height"], mb[slot]["height"])
            self.assertEqual(ma[slot]["format"], mb[slot]["format"])
            # Privacy check: no raw tex_id / pso_ordinal in public match dicts.
            self.assertNotIn("tex_id", ma[slot])
            self.assertNotIn("pso_ordinal", ma[slot])

        # Unused 2x swapchain depth must NOT win over active render-res main_depth.
        self.assertEqual(ma["main_depth"]["width"], _W)
        self.assertEqual(ma["main_depth"]["height"], _H)
        self.assertEqual(ma["gbuffer_mrt"]["count"], 3)
        self.assertTrue(ma["hdr_scene"]["feeds_ldr"])

    def test_good_3d_scene_passes_d1_to_d11_with_radial_alpha_and_stdlib_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-good-") as tmp:
            root = Path(tmp)
            pres_a, depth_a = _make_good_scene_bytes(radial_alpha=True, letterbox_rows=8)
            pres_b, depth_b = _make_good_scene_bytes(
                radial_alpha=True, letterbox_rows=8, shift_x=2, grain=0.015, seed=99
            )
            base = _load_temp_bundle(
                root, "base", fi=_make_rich_frame_inspect(id_offset=0), pres_png=pres_a, depth_png=depth_a
            )
            cand = _load_temp_bundle(
                root,
                "cand",
                fi=_make_rich_frame_inspect(id_offset=200),
                pres_png=pres_b,
                depth_png=depth_b,
                id_offset=200,
            )

            # Force pure-stdlib code path explicitly.
            with mock.patch.object(reg_visual, "_HAS_NUMPY", False), mock.patch.object(
                reg_visual, "_HAS_PIL", False
            ):
                results = reg_visual.evaluate(
                    cand, base, config={"profile": "checkpoint_same_cam"}
                )

            by_id = _by_id(results)
            self.assertEqual(len(by_id), 11)
            for cid, res in by_id.items():
                self.assertEqual(res.verdict, Verdict.PASS.value, f"{cid}: {res.message}")
            self.assertEqual(by_id["visual.broken_final_presentation"].details["fault_stage"], "none")
            # Alpha diagnostics reported as info only.
            alpha_info = by_id["visual.periodic_dither_64x64"].details["alpha_info"]
            self.assertGreater(alpha_info["hf_grad"], 0.05)

    def test_magenta_64x64_dither_fails_d1_and_d7_downstream(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-mag-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            dither_png = _make_dither_64_tile_bytes(color=(255, 0, 255, 0))
            bundle = _load_temp_bundle(
                root, "mag", fi=_make_rich_frame_inspect(), pres_png=dither_png, depth_png=depth_png
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.periodic_dither_64x64"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.periodic_dither_64x64"].details["flavor"], "magenta_64x64_dither"
            )
            self.assertEqual(by_id["visual.broken_final_presentation"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.broken_final_presentation"].details["fault_stage"],
                "downstream_compositor_or_present",
            )

    def test_blue_64x64_dither_fails_d1_and_d7_even_with_zero_alpha(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-blue-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            dither_png = _make_dither_64_tile_bytes(color=(0, 0, 255, 0))
            bundle = _load_temp_bundle(
                root, "blue", fi=_make_rich_frame_inspect(), pres_png=dither_png, depth_png=depth_png
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.periodic_dither_64x64"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.periodic_dither_64x64"].details["flavor"], "blue_64x64_dither"
            )
            self.assertEqual(by_id["visual.broken_final_presentation"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.broken_final_presentation"].details["fault_stage"],
                "downstream_compositor_or_present",
            )

    def test_low_amp_1lsb_64x64_dither_fails_d1_and_d3(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-lowd-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            dither_png = _make_dither_64_tile_bytes(color=(1, 1, 1, 255))
            bundle = _load_temp_bundle(
                root, "lowd", fi=_make_rich_frame_inspect(), pres_png=dither_png, depth_png=depth_png
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.periodic_dither_64x64"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.periodic_dither_64x64"].details["flavor"], "low_amp_64x64_dither"
            )
            self.assertEqual(by_id["visual.empty_or_near_black_present"].verdict, Verdict.FAIL.value)

    def test_opaque_green_overlay_fails_d2_and_d7(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-green-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            green_png = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (0, 135, 0, 255))
            bundle = _load_temp_bundle(
                root, "green", fi=_make_rich_frame_inspect(), pres_png=green_png, depth_png=depth_png
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.uniform_or_channel_collapse"].verdict, Verdict.FAIL.value)
            self.assertEqual(by_id["visual.broken_final_presentation"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.broken_final_presentation"].details["fault_stage"],
                "downstream_compositor_or_present",
            )

    def test_pure_black_present_fails_d3(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-blk-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            black_png = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (0, 0, 0, 255))
            bundle = _load_temp_bundle(
                root, "blk", fi=_make_rich_frame_inspect(), pres_png=black_png, depth_png=depth_png
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.empty_or_near_black_present"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.broken_final_presentation"].details["fault_stage"],
                "downstream_compositor_or_present",
            )

    def test_checkerboard_16x9_and_1px_fail_d4(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-chk-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            cw = _W // 16
            ch = _H // 9
            chk_16x9 = make_synthetic_rgba_bytes(
                _W,
                _H,
                lambda x, y: (210, 210, 210, 255) if ((x // cw) + (y // ch)) & 1 else (40, 40, 40, 255),
            )
            b1 = _load_temp_bundle(
                root, "chk16x9", fi=_make_rich_frame_inspect(), pres_png=chk_16x9, depth_png=depth_png
            )
            by1 = _by_id(reg_visual.evaluate(b1))
            self.assertEqual(by1["visual.checkerboard_16x9"].verdict, Verdict.FAIL.value)
            self.assertEqual(by1["visual.checkerboard_16x9"].details["kind"], "checkerboard_16x9")

            chk_1px = make_synthetic_rgba_bytes(
                _W,
                _H,
                lambda x, y: (220, 220, 220, 255) if (x + y) & 1 else (20, 20, 20, 255),
            )
            b2 = _load_temp_bundle(
                root, "chk1px", fi=_make_rich_frame_inspect(), pres_png=chk_1px, depth_png=depth_png
            )
            by2 = _by_id(reg_visual.evaluate(b2))
            self.assertEqual(by2["visual.checkerboard_16x9"].verdict, Verdict.FAIL.value)
            self.assertEqual(by2["visual.checkerboard_16x9"].details["kind"], "hf_checker_1px")

    def test_collapsed_main_depth_json_and_flat_png_fail_d5(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-dep-") as tmp:
            root = Path(tmp)
            pres_png, _ = _make_good_scene_bytes()
            flat_depth = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (254, 254, 254, 255))
            fi = _make_rich_frame_inspect(depth_min=0.9994319, depth_max=0.9994321)
            bundle = _load_temp_bundle(
                root, "dep", fi=fi, pres_png=pres_png, depth_png=flat_depth
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.collapsed_main_depth"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.broken_final_presentation"].details["fault_stage"],
                "upstream_geometry_or_depth",
            )

    def test_empty_hdr_with_denormal_nonzero_100pct_fails_d6(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-hdre-") as tmp:
            root = Path(tmp)
            pres_png, depth_png = _make_good_scene_bytes()
            fi = _make_rich_frame_inspect(hdr_max_rgb=2e-5, hdr_nonzero_pct=100.0)
            bundle = _load_temp_bundle(root, "hdre", fi=fi, pres_png=pres_png, depth_png=depth_png)
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(by_id["visual.empty_or_nan_hdr_scene"].verdict, Verdict.FAIL.value)
            self.assertEqual(
                by_id["visual.broken_final_presentation"].details["fault_stage"],
                "upstream_lighting_or_hdr",
            )

    def test_nan_hdr_fails_d6_while_sentinel_scratch_does_not(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-nan-") as tmp:
            root = Path(tmp)
            pres_png, depth_png = _make_good_scene_bytes()
            # Healthy HDR + sentinel-NaN scratch buffer -> must PASS D6.
            ok_fi = _make_rich_frame_inspect(hdr_nan=0, include_sentinel_scratch=True)
            ok_bundle = _load_temp_bundle(
                root, "nan_ok", fi=ok_fi, pres_png=pres_png, depth_png=depth_png
            )
            ok_by = _by_id(reg_visual.evaluate(ok_bundle))
            self.assertEqual(ok_by["visual.empty_or_nan_hdr_scene"].verdict, Verdict.PASS.value)
            self.assertEqual(
                ok_by["visual.empty_or_nan_hdr_scene"].details["other_targets_nan_total"], 1024
            )

            # NaN in actual hdr_scene -> must FAIL D6.
            bad_fi = _make_rich_frame_inspect(hdr_nan=768, include_sentinel_scratch=True)
            bad_bundle = _load_temp_bundle(
                root, "nan_bad", fi=bad_fi, pres_png=pres_png, depth_png=depth_png
            )
            bad_by = _by_id(reg_visual.evaluate(bad_bundle))
            self.assertEqual(bad_by["visual.empty_or_nan_hdr_scene"].verdict, Verdict.FAIL.value)

    def test_truncated_frame_inspect_missing_hdr_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-trunc-") as tmp:
            root = Path(tmp)
            pres_png, depth_png = _make_good_scene_bytes()
            fi = _make_rich_frame_inspect(truncated=True, omit_hdr_when_truncated=True)
            bundle = _load_temp_bundle(
                root, "trunc", fi=fi, pres_png=pres_png, depth_png=depth_png
            )
            by_id = _by_id(reg_visual.evaluate(bundle))
            self.assertEqual(
                by_id["visual.empty_or_nan_hdr_scene"].verdict, Verdict.INCONCLUSIVE.value
            )
            self.assertEqual(
                by_id["visual.empty_or_nan_hdr_scene"].details["confidence"], "degraded_truncated"
            )

    def test_dark_foreground_lighting_cutoff_triggers_d8(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-d8-") as tmp:
            root = Path(tmp)
            lit_pres, depth_png = _make_good_scene_bytes(dark_fg=False)
            dark_pres, _ = _make_good_scene_bytes(dark_fg=True)
            fi = _make_rich_frame_inspect()
            base = _load_temp_bundle(root, "lit", fi=fi, pres_png=lit_pres, depth_png=depth_png)
            cand = _load_temp_bundle(root, "dark", fi=fi, pres_png=dark_pres, depth_png=depth_png)

            standalone = _by_id(reg_visual.evaluate(cand))
            self.assertEqual(standalone["visual.lighting_cutoff_fg_vs_sky"].verdict, Verdict.WARN.value)

            compared = _by_id(reg_visual.evaluate(cand, base))
            self.assertEqual(compared["visual.lighting_cutoff_fg_vs_sky"].verdict, Verdict.FAIL.value)

    def test_rectangular_cutout_triggers_d9(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-d9-") as tmp:
            root = Path(tmp)
            good_pres, depth_png = _make_good_scene_bytes(rect_cutout=False)
            cut_pres, _ = _make_good_scene_bytes(rect_cutout=True)
            fi = _make_rich_frame_inspect()
            base = _load_temp_bundle(root, "good", fi=fi, pres_png=good_pres, depth_png=depth_png)
            cand = _load_temp_bundle(root, "cut", fi=fi, pres_png=cut_pres, depth_png=depth_png)

            standalone = _by_id(reg_visual.evaluate(cand))
            self.assertEqual(
                standalone["visual.spatial_cutout_or_missing_region"].verdict, Verdict.WARN.value
            )
            self.assertGreaterEqual(
                standalone["visual.spatial_cutout_or_missing_region"].details["rect_holes"], 1
            )

            compared = _by_id(reg_visual.evaluate(cand, base))
            self.assertEqual(
                compared["visual.spatial_cutout_or_missing_region"].verdict, Verdict.FAIL.value
            )

    def test_perceptual_diff_profiles_live_dynamic_vs_deterministic(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-d11-") as tmp:
            root = Path(tmp)
            pres_a, depth_a = _make_good_scene_bytes(brightness=1.0, grain=0.0)
            pres_b, depth_b = _make_good_scene_bytes(
                brightness=1.05, shift_x=3, grain=0.02, seed=123
            )
            fi = _make_rich_frame_inspect()
            base = _load_temp_bundle(root, "base", fi=fi, pres_png=pres_a, depth_png=depth_a)
            cand = _load_temp_bundle(root, "cand", fi=fi, pres_png=pres_b, depth_png=depth_b)

            dyn = _by_id(reg_visual.evaluate(cand, base, config={"profile": "live_dynamic"}))
            self.assertEqual(dyn["visual.baseline_perceptual_diff"].verdict, Verdict.PASS.value)

            det = _by_id(reg_visual.evaluate(cand, base, config={"profile": "deterministic"}))
            self.assertIn(
                det["visual.baseline_perceptual_diff"].verdict,
                (Verdict.WARN.value, Verdict.FAIL.value),
            )

            # Severe corruption still fails structural D1-D4/D7 even under live_dynamic.
            bad_png = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (0, 140, 0, 255))
            bad = _load_temp_bundle(root, "bad", fi=fi, pres_png=bad_png, depth_png=depth_b)
            bad_dyn = _by_id(reg_visual.evaluate(bad, base, config={"profile": "live_dynamic"}))
            self.assertEqual(bad_dyn["visual.uniform_or_channel_collapse"].verdict, Verdict.FAIL.value)
            self.assertEqual(bad_dyn["visual.broken_final_presentation"].verdict, Verdict.FAIL.value)

    def test_missing_evidence_emits_unknown_never_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-miss-") as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            bundle = load_bundle(empty_dir)
            results = reg_visual.evaluate(bundle)
            self.assertTrue(results)
            for res in results:
                self.assertNotEqual(
                    res.verdict,
                    Verdict.PASS.value,
                    f"{res.id} unexpectedly passed with no evidence",
                )
                self.assertEqual(res.verdict, Verdict.UNKNOWN.value, f"{res.id}: {res.verdict}")

    def test_semantic_matching_real_producer_and_fixture_vocabularies(self) -> None:
        # Real frame_inspect producer vocabulary: graphics_pass, compute, clear, copy, present.
        fi_real = _make_rich_frame_inspect(
            graphics_kind="graphics_pass",
            present_reads_presented=True,
            include_shadow_and_gi=True,
            include_r8_mask_color=True,
        )
        m_real = reg_visual.match_semantic_targets(fi_real)
        self.assertTrue(m_real["presented"]["matched"])
        self.assertEqual(m_real["presented"]["source"], "role+present_pass")
        self.assertTrue(m_real["main_depth"]["matched"])
        self.assertEqual(m_real["main_depth"]["dsv_draws"], 48)
        self.assertTrue(m_real["gbuffer_mrt"]["matched"])
        self.assertEqual(m_real["gbuffer_mrt"]["count"], 3)
        self.assertTrue(m_real["hdr_scene"]["matched"])
        self.assertEqual(m_real["hdr_scene"]["rtv_draws"], 12)
        self.assertTrue(m_real["hdr_scene"]["feeds_ldr"])
        # RGB LDR format must outrank single-channel R8Unorm mask in compositor_ldr.
        self.assertEqual(m_real["compositor_ldr"][0]["format"], "R8G8B8A8Unorm")
        self.assertTrue(m_real["tonemapped_ldr"])
        self.assertEqual(m_real["tonemapped_ldr"][0]["format"], "R8G8B8A8Unorm")
        # Includes inactive non-screen-aspect unused swap depth (320x288, span=0) + 2 active shadows.
        self.assertEqual(m_real["shadow_maps"]["count"], 3)
        self.assertEqual(m_real["shadow_maps"]["active_count"], 2)
        self.assertEqual(m_real["shadow_maps"]["buckets"], {"512x1024": 1, "512x512": 1})
        self.assertEqual(m_real["gi_probes"]["count"], 2)
        self.assertEqual(m_real["gi_probes"]["active_count"], 2)
        self.assertEqual(m_real["gi_probes"]["nan_total"], 0)

        # Synthetic fixtures.py vocabulary: draw, present.
        fi_syn = make_synthetic_frame_inspect()
        m_syn = reg_visual.match_semantic_targets(fi_syn)
        self.assertTrue(m_syn["main_depth"]["matched"])
        self.assertEqual(m_syn["main_depth"]["dsv_draws"], 42)
        self.assertTrue(m_syn["hdr_scene"]["matched"])
        self.assertEqual(m_syn["hdr_scene"]["rtv_draws"], 1)

    def test_d10_warns_on_shadow_gi_and_mrt_regressions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-d10-") as tmp:
            root = Path(tmp)
            pres_png, depth_png = _make_good_scene_bytes()
            base_fi = _make_rich_frame_inspect(
                graphics_kind="graphics_pass",
                present_reads_presented=True,
                include_shadow_and_gi=True,
                shadow_active=True,
                gi_nan=0,
            )
            cand_fi = _make_rich_frame_inspect(
                graphics_kind="graphics_pass",
                present_reads_presented=True,
                include_shadow_and_gi=True,
                shadow_active=False,
                gi_nan=64,
            )
            base = _load_temp_bundle(root, "base", fi=base_fi, pres_png=pres_png, depth_png=depth_png)
            cand = _load_temp_bundle(root, "cand", fi=cand_fi, pres_png=pres_png, depth_png=depth_png)
            d10 = _by_id(reg_visual.evaluate(cand, base))["visual.shadow_and_gbuffer_health"]
            self.assertEqual(d10.verdict, Verdict.WARN.value)
            joined = " ".join(d10.details["warnings"])
            self.assertIn("active shadow maps dropped", joined)
            self.assertIn("active GI probe atlases dropped", joined)
            self.assertIn("GI probe NaN count increased", joined)

    def test_d5_and_d6_png_only_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-pngonly-") as tmp:
            root = Path(tmp)
            pres_png, good_depth_png = _make_good_scene_bytes()
            flat_depth_png = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (200, 200, 200, 255))
            black_hdr_png = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (0, 0, 0, 255))

            def _strip_stats(fi: dict[str, Any], hdr_png_name: str) -> dict[str, Any]:
                for t in fi["targets"]:
                    if t.get("role") == "depth":
                        t["depth_summary"] = None
                    elif t.get("role") == "hdr_color" and t.get("format") == "R16G16B16A16Float":
                        t["patches"] = []
                        t["png_file"] = hdr_png_name
                return fi

            ok_fi = _strip_stats(_make_rich_frame_inspect(graphics_kind="graphics_pass"), "tex41_hdr.png")
            ok_dir = make_synthetic_bundle(
                root / "ok",
                frame_inspect=ok_fi,
                pngs={
                    "frame_inspect/tex4_presented.png": pres_png,
                    "frame_inspect/tex21_depth.png": good_depth_png,
                    "frame_inspect/tex41_hdr.png": pres_png,
                },
            )
            ok_by = _by_id(reg_visual.evaluate(load_bundle(ok_dir)))
            self.assertEqual(ok_by["visual.collapsed_main_depth"].verdict, Verdict.PASS.value)
            self.assertEqual(ok_by["visual.empty_or_nan_hdr_scene"].verdict, Verdict.PASS.value)
            self.assertEqual(ok_by["visual.empty_or_nan_hdr_scene"].details["source"], "png")

            bad_fi = _strip_stats(_make_rich_frame_inspect(graphics_kind="graphics_pass"), "tex41_hdr.png")
            bad_dir = make_synthetic_bundle(
                root / "bad",
                frame_inspect=bad_fi,
                pngs={
                    "frame_inspect/tex4_presented.png": pres_png,
                    "frame_inspect/tex21_depth.png": flat_depth_png,
                    "frame_inspect/tex41_hdr.png": black_hdr_png,
                },
            )
            bad_by = _by_id(reg_visual.evaluate(load_bundle(bad_dir)))
            self.assertEqual(bad_by["visual.collapsed_main_depth"].verdict, Verdict.FAIL.value)
            self.assertEqual(bad_by["visual.empty_or_nan_hdr_scene"].verdict, Verdict.FAIL.value)

    def test_d11_differing_resolution_and_aspect_ratio_does_not_crash(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-aspect-") as tmp:
            root = Path(tmp)
            cand_pres, cand_depth = _make_good_scene_bytes(width=320, height=180)
            base_pres, base_depth = _make_good_scene_bytes(width=320, height=256)
            fi_c = _make_rich_frame_inspect(graphics_kind="graphics_pass")
            fi_b = _make_rich_frame_inspect(graphics_kind="graphics_pass")
            for t in fi_c["targets"]:
                if t["role"] in ("presented", "depth", "color", "hdr_color") and t["width"] == _W:
                    t["width"], t["height"] = 320, 180
            for t in fi_b["targets"]:
                if t["role"] in ("presented", "depth", "color", "hdr_color") and t["width"] == _W:
                    t["width"], t["height"] = 320, 256
            cand = _load_temp_bundle(root, "cand", fi=fi_c, pres_png=cand_pres, depth_png=cand_depth)
            base = _load_temp_bundle(root, "base", fi=fi_b, pres_png=base_pres, depth_png=base_depth)
            results = reg_visual.evaluate(cand, base, config={"profile": "live_dynamic"})
            by_id = _by_id(results)
            self.assertEqual(len(by_id), 11)
            self.assertIn(
                by_id["visual.baseline_perceptual_diff"].verdict,
                (Verdict.PASS.value, Verdict.WARN.value, Verdict.FAIL.value),
            )

    def test_numpy_and_stdlib_parity_for_spikes_and_periodicity(self) -> None:
        # Build a >65536-pixel buffer with a single bright/depth spike pixel.
        w, h = 320, 256  # 81920 pixels > 65536 old stdlib stride threshold
        buf = bytearray(w * h * 4)
        spike_idx = (137 * w + 211) * 4
        buf[spike_idx] = 127
        buf[spike_idx + 1] = 0
        buf[spike_idx + 2] = 0
        buf[spike_idx + 3] = 255
        raw = bytes(buf)

        with mock.patch.object(reg_visual, "_HAS_NUMPY", False), mock.patch.object(
            reg_visual, "_HAS_PIL", False
        ):
            d_std = reg_visual._extract_depth_plane_stats(w, h, raw)
            mx_std = reg_visual._extract_rgb_max_from_png(w, h, raw)
        self.assertAlmostEqual(d_std["span"], 127 / 255.0, places=5)
        self.assertAlmostEqual(mx_std, 127 / 255.0, places=5)

        if reg_visual._HAS_NUMPY and reg_visual._np is not None:
            d_np = reg_visual._extract_depth_plane_stats(w, h, raw)
            mx_np = reg_visual._extract_rgb_max_from_png(w, h, raw)
            self.assertAlmostEqual(d_np["span"], d_std["span"], places=5)
            self.assertAlmostEqual(mx_np, mx_std, places=5)

            # Verify SSIM and periodicity crop match between numpy and stdlib on 512x512 scene.
            pres_a, _ = _make_good_scene_bytes(width=512, height=512, shift_x=0)
            pres_b, _ = _make_good_scene_bytes(width=512, height=512, shift_x=4)
            from visual_check import decode_rgba_png as _dec

            wa, ha, rgba_a = _dec(pres_a)
            wb, hb, rgba_b = _dec(pres_b)
            stats_np = reg_visual.analyze_rgba_image(wa, ha, rgba_a)
            kw, kh, lum_a_np = reg_visual._rgba_to_lum_grid(wa, ha, rgba_a, 160, 160)
            _, _, lum_b_np = reg_visual._rgba_to_lum_grid(wb, hb, rgba_b, 160, 160)
            ssim_np = reg_visual._ssim_2d(lum_a_np, lum_b_np, kw, kh)
            with mock.patch.object(reg_visual, "_HAS_NUMPY", False), mock.patch.object(
                reg_visual, "_HAS_PIL", False
            ):
                stats_std = reg_visual.analyze_rgba_image(wa, ha, rgba_a)
                kw_s, kh_s, lum_a_std = reg_visual._rgba_to_lum_grid(wa, ha, rgba_a, 160, 160)
                _, _, lum_b_std = reg_visual._rgba_to_lum_grid(wb, hb, rgba_b, 160, 160)
                ssim_std = reg_visual._ssim_2d(lum_a_std, lum_b_std, kw_s, kh_s)
            self.assertAlmostEqual(
                stats_np["periodicity"]["spike_64"],
                stats_std["periodicity"]["spike_64"],
                places=4,
            )
            self.assertAlmostEqual(ssim_np, ssim_std, places=4)

    def test_malformed_frame_inspect_degrades_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-badfi-") as tmp:
            root = Path(tmp)
            bad_fi: dict[str, Any] = {
                "truncated": False,
                "skip_counter_deltas": {"unavailable_pso_draws": "not-an-int"},
                "graph": [
                    {"tex_id": 21, "producers": ["oops", True, 0], "consumers": ["bad"]},
                    {"tex_id": {"unhashable": 1}, "producers": [0], "consumers": []},
                    "not-a-dict",
                ],
                "passes": [
                    {
                        "pass_ordinal": True,
                        "kind": "graphics_pass",
                        "draw_count": "many",
                        "indirect_count": {},
                        "rtvs": "bad",
                        "dsv": {"tex_id": 21},
                        "writes": [21, {"bad": 1}],
                        "reads": "bad",
                    }
                ],
                "targets": [
                    {
                        "tex_id": 21,
                        "role": "depth",
                        "width": "wide",
                        "height": 144,
                        "format": "D32Float",
                        "depth_summary": {
                            "min_depth": 0.1,
                            "max_depth": 0.9,
                            "nan_count": "bad",
                            "inf_count": None,
                            "pixel_count": "lots",
                        },
                        "patches": "bad",
                    },
                    {
                        "tex_id": {"unhashable": 2},
                        "role": "hdr_color",
                        "width": 160,
                        "height": 144,
                        "format": "R16G16B16A16Float",
                    },
                ],
            }
            bundle = load_bundle(make_synthetic_bundle(root / "bad", frame_inspect=bad_fi, pngs={}))
            results = reg_visual.evaluate(bundle)
            self.assertEqual(len(results), 10)
            by_id = _by_id(results)
            self.assertEqual(by_id["visual.periodic_dither_64x64"].verdict, Verdict.UNKNOWN.value)

    def test_no_frame_inspect_fallback_ignores_depth_png(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nyxia-reg-vis-fallback-") as tmp:
            root = Path(tmp)
            _, depth_png = _make_good_scene_bytes()
            green_png = make_synthetic_rgba_bytes(_W, _H, lambda x, y: (0, 140, 0, 255))

            # Only a depth PNG inside frame_inspect/: must NOT be treated as presented.
            only_depth_dir = make_synthetic_bundle(
                root / "only_depth",
                frame_inspect=None,
                pngs={"frame_inspect/tex21_depth.png": depth_png},
            )
            only_depth_by = _by_id(reg_visual.evaluate(load_bundle(only_depth_dir)))
            for cid in (
                "visual.periodic_dither_64x64",
                "visual.uniform_or_channel_collapse",
                "visual.empty_or_near_black_present",
                "visual.checkerboard_16x9",
            ):
                self.assertEqual(only_depth_by[cid].verdict, Verdict.UNKNOWN.value, cid)

            # Both depth and presented PNG present: must pick presented (fails D2 on solid green).
            both_dir = make_synthetic_bundle(
                root / "both",
                frame_inspect=None,
                pngs={
                    "frame_inspect/tex21_depth.png": depth_png,
                    "frame_inspect/tex4_presented.png": green_png,
                },
            )
            both_by = _by_id(reg_visual.evaluate(load_bundle(both_dir)))
            self.assertEqual(
                both_by["visual.uniform_or_channel_collapse"].verdict, Verdict.FAIL.value
            )

            # last_frame.png fallback works when no tex*_presented.png is present.
            last_dir = make_synthetic_bundle(
                root / "last",
                frame_inspect=None,
                pngs={
                    "frame_inspect/tex21_depth.png": depth_png,
                    "last_frame.png": green_png,
                },
            )
            last_by = _by_id(reg_visual.evaluate(load_bundle(last_dir)))
            self.assertEqual(
                last_by["visual.uniform_or_channel_collapse"].verdict, Verdict.FAIL.value
            )


if __name__ == "__main__":
    unittest.main()
