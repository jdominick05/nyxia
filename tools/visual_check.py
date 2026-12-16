#!/usr/bin/env python3
"""Headless RGBA PNG comparison, compression, and diff-artifact tool for Nyxia.

Uses only the Python 3 standard library (zlib, struct, argparse, pathlib).

Usage:
    python3 -I tools/visual_check.py --self-test
    python3 -I tools/visual_check.py --compress in.png out.png
    python3 -I tools/visual_check.py --golden-dir tests/golden --actual-dir target/visual-actual --diff-dir target/visual-diffs
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"


class PngError(ValueError):
    """Raised when a PNG stream is malformed or unsupported."""


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_rgba_png(data: bytes) -> tuple[int, int, bytes]:
    """Decode an 8-bit RGBA (color type 6, non-interlaced) PNG into raw RGBA bytes."""
    if not data.startswith(PNG_SIG):
        raise PngError("invalid PNG signature")

    pos = len(PNG_SIG)
    width = 0
    height = 0
    ihdr_seen = False
    iend_seen = False
    idat_parts: list[bytes] = []

    while pos < len(data):
        if pos + 8 > len(data):
            raise PngError("truncated PNG chunk header")
        length, tag = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise PngError(f"truncated PNG chunk {tag!r}")
        payload = data[pos : pos + length]
        (expected_crc,) = struct.unpack(">I", data[pos + length : pos + length + 4])
        pos += length + 4

        actual_crc = zlib.crc32(tag + payload) & 0xFFFF_FFFF
        if actual_crc != expected_crc:
            raise PngError(f"CRC mismatch in chunk {tag!r}")

        if tag == b"IHDR":
            if ihdr_seen or length != 13:
                raise PngError("invalid IHDR chunk")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if width == 0 or height == 0:
                raise PngError("zero-dimension PNG")
            if bit_depth != 8 or color_type != 6:
                raise PngError(
                    f"expected 8-bit RGBA PNG (depth=8, type=6), got depth={bit_depth}, type={color_type}"
                )
            if comp != 0 or filt != 0 or interlace != 0:
                raise PngError("unsupported PNG compression/filter/interlace mode")
            ihdr_seen = True
        elif tag == b"IDAT":
            if not ihdr_seen or iend_seen:
                raise PngError("IDAT out of order")
            idat_parts.append(payload)
        elif tag == b"IEND":
            if not ihdr_seen:
                raise PngError("IEND before IHDR")
            iend_seen = True
            break

    if not ihdr_seen or not iend_seen or not idat_parts:
        raise PngError("missing required IHDR/IDAT/IEND chunks")

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 4
    expected_raw_len = (stride + 1) * height
    if len(raw) != expected_raw_len:
        raise PngError(
            f"unexpected decompressed scanline length: got {len(raw)}, expected {expected_raw_len}"
        )

    out = bytearray(stride * height)
    prev_row = bytes(stride)
    bpp = 4

    for y in range(height):
        row_start = y * (stride + 1)
        filt = raw[row_start]
        src = raw[row_start + 1 : row_start + 1 + stride]
        dst = bytearray(stride)

        if filt == 0:
            dst[:] = src
        elif filt == 1:
            for i in range(stride):
                left = dst[i - bpp] if i >= bpp else 0
                dst[i] = (src[i] + left) & 0xFF
        elif filt == 2:
            for i in range(stride):
                dst[i] = (src[i] + prev_row[i]) & 0xFF
        elif filt == 3:
            for i in range(stride):
                left = dst[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                dst[i] = (src[i] + ((left + up) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                left = dst[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                dst[i] = (src[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise PngError(f"unsupported PNG scanline filter {filt}")

        out[y * stride : (y + 1) * stride] = dst
        prev_row = bytes(dst)

    return width, height, bytes(out)


def _filter_scanlines(width: int, height: int, rgba: bytes, filt: int) -> bytes:
    stride = width * 4
    bpp = 4
    raw = bytearray((stride + 1) * height)
    prev_row = bytes(stride)

    for y in range(height):
        row = rgba[y * stride : (y + 1) * stride]
        out_off = y * (stride + 1)
        raw[out_off] = filt
        if filt == 0:
            raw[out_off + 1 : out_off + 1 + stride] = row
        elif filt == 1:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                raw[out_off + 1 + i] = (row[i] - left) & 0xFF
        elif filt == 2:
            for i in range(stride):
                raw[out_off + 1 + i] = (row[i] - prev_row[i]) & 0xFF
        elif filt == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                raw[out_off + 1 + i] = (row[i] - _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"unsupported encode filter {filt}")
        prev_row = row

    return bytes(raw)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFF_FFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_rgba_png(width: int, height: int, rgba: bytes, *, level: int = 9) -> bytes:
    """Encode raw RGBA bytes as a compact zlib-compressed PNG."""
    if len(rgba) != width * height * 4:
        raise ValueError(
            f"RGBA buffer length mismatch: got {len(rgba)}, expected {width * height * 4}"
        )

    best_zlib: bytes | None = None
    for filt in (0, 1, 2, 4):
        filtered = _filter_scanlines(width, height, rgba, filt)
        compressed = zlib.compress(filtered, level)
        if best_zlib is None or len(compressed) < len(best_zlib):
            best_zlib = compressed
    assert best_zlib is not None

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", best_zlib) + _png_chunk(b"IEND", b"")


def encode_stored_png_for_test(width: int, height: int, rgba: bytes) -> bytes:
    """Encode an uncompressed stored-deflate PNG (used by --self-test)."""
    stride = width * 4
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1)] = 0
        raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgba[y * stride : (y + 1) * stride]

    z = bytearray(b"\x78\x01")
    off = 0
    while off < len(raw):
        chunk = raw[off : off + 65535]
        off += len(chunk)
        bfinal = 1 if off == len(raw) else 0
        n = len(chunk)
        z.append(bfinal)
        z.extend(struct.pack("<HH", n, (~n) & 0xFFFF))
        z.extend(chunk)
    z.extend(struct.pack(">I", zlib.adler32(raw) & 0xFFFF_FFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", bytes(z)) + _png_chunk(b"IEND", b"")


def compare_rgba(golden: bytes, actual: bytes) -> tuple[int, float, int]:
    """Return (max_channel_delta, mean_abs_delta, differing_pixels)."""
    max_delta = 0
    sum_abs = 0
    diff_pixels = 0
    for i in range(0, len(golden), 4):
        dr = abs(actual[i] - golden[i])
        dg = abs(actual[i + 1] - golden[i + 1])
        db = abs(actual[i + 2] - golden[i + 2])
        da = abs(actual[i + 3] - golden[i + 3])
        px_max = max(dr, dg, db, da)
        if px_max > 0:
            diff_pixels += 1
            if px_max > max_delta:
                max_delta = px_max
            sum_abs += dr + dg + db + da
    mean_abs = sum_abs / len(golden)
    return max_delta, mean_abs, diff_pixels


def build_amplified_diff_rgba(golden: bytes, actual: bytes, gain: int = 16) -> bytes:
    """Build an opaque RGBA diff visualization amplifying channel deltas."""
    out = bytearray(len(golden))
    for i in range(0, len(golden), 4):
        dr = abs(actual[i] - golden[i])
        dg = abs(actual[i + 1] - golden[i + 1])
        db = abs(actual[i + 2] - golden[i + 2])
        da = abs(actual[i + 3] - golden[i + 3])
        r = min(255, dr * gain)
        g = min(255, dg * gain)
        b = min(255, db * gain)
        if da > 0 and r == 0 and g == 0 and b == 0:
            a_boost = min(255, da * gain)
            r = a_boost
            b = a_boost
        out[i] = r
        out[i + 1] = g
        out[i + 2] = b
        out[i + 3] = 255
    return bytes(out)


def cmd_compress(in_path: Path, out_path: Path) -> int:
    src_bytes = in_path.read_bytes()
    w, h, rgba = decode_rgba_png(src_bytes)
    compressed = encode_rgba_png(w, h, rgba, level=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(compressed)
    print(
        f"compressed {in_path} -> {out_path} ({w}x{h}, {len(src_bytes)} -> {len(compressed)} bytes)"
    )
    return 0


def cmd_compare(
    golden_dir: Path,
    actual_dir: Path,
    diff_dir: Path,
    max_delta_limit: int,
    max_mean_limit: float,
) -> int:
    if not golden_dir.is_dir():
        print(f"error: golden directory not found: {golden_dir}", file=sys.stderr)
        return 2

    golden_files = sorted(golden_dir.glob("*.png"))
    if not golden_files:
        print(f"error: no golden PNGs found in {golden_dir}", file=sys.stderr)
        return 2

    failures = 0
    for golden_path in golden_files:
        scene = golden_path.stem
        actual_path = actual_dir / golden_path.name
        if not actual_path.is_file():
            print(f"FAIL {scene}: missing actual PNG at {actual_path}", file=sys.stderr)
            failures += 1
            continue

        try:
            gw, gh, golden_rgba = decode_rgba_png(golden_path.read_bytes())
        except PngError as exc:
            print(f"FAIL {scene}: invalid golden PNG {golden_path}: {exc}", file=sys.stderr)
            failures += 1
            continue

        actual_bytes = actual_path.read_bytes()
        try:
            aw, ah, actual_rgba = decode_rgba_png(actual_bytes)
        except PngError as exc:
            diff_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(actual_path, diff_dir / f"{scene}-actual.png")
            print(f"FAIL {scene}: invalid actual PNG {actual_path}: {exc}", file=sys.stderr)
            failures += 1
            continue

        if (gw, gh) != (aw, ah):
            diff_dir.mkdir(parents=True, exist_ok=True)
            (diff_dir / f"{scene}-actual.png").write_bytes(actual_bytes)
            print(
                f"FAIL {scene}: dimension mismatch golden={gw}x{gh} actual={aw}x{ah}",
                file=sys.stderr,
            )
            failures += 1
            continue

        max_delta, mean_abs, diff_pixels = compare_rgba(golden_rgba, actual_rgba)
        if max_delta > max_delta_limit or mean_abs > max_mean_limit:
            diff_dir.mkdir(parents=True, exist_ok=True)
            (diff_dir / f"{scene}-actual.png").write_bytes(actual_bytes)
            diff_rgba = build_amplified_diff_rgba(golden_rgba, actual_rgba)
            (diff_dir / f"{scene}-diff.png").write_bytes(encode_rgba_png(gw, gh, diff_rgba))
            print(
                f"FAIL {scene}: {gw}x{gh} max_channel_delta={max_delta} (limit {max_delta_limit}) "
                f"mean_abs_delta={mean_abs:.4f} (limit {max_mean_limit:.4f}) "
                f"diff_pixels={diff_pixels}; wrote diff to {diff_dir}",
                file=sys.stderr,
            )
            failures += 1
        else:
            print(
                f"PASS {scene}: {gw}x{gh} max_channel_delta={max_delta} "
                f"mean_abs_delta={mean_abs:.4f} diff_pixels={diff_pixels}"
            )

    return 1 if failures > 0 else 0


def cmd_self_test() -> int:
    w, h = 16, 16
    rgba = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            off = (y * w + x) * 4
            rgba[off] = (x * 17) & 0xFF
            rgba[off + 1] = (y * 17) & 0xFF
            rgba[off + 2] = ((x ^ y) * 16) & 0xFF
            rgba[off + 3] = 255
    base = bytes(rgba)

    with tempfile.TemporaryDirectory(prefix="nyxia-visual-selftest-") as tmp:
        root = Path(tmp)
        golden_dir = root / "golden"
        actual_dir = root / "actual"
        diff_dir = root / "diff"
        golden_dir.mkdir()
        actual_dir.mkdir()

        stored_path = root / "stored.png"
        stored_bytes = encode_stored_png_for_test(w, h, base)
        stored_path.write_bytes(stored_bytes)

        golden_png = golden_dir / "demo.png"
        assert cmd_compress(stored_path, golden_png) == 0
        assert golden_png.stat().st_size < len(stored_bytes)

        # 1. Exact pass + 1-LSB within tolerance pass
        near = bytearray(base)
        near[0] = (near[0] + 1) & 0xFF
        (actual_dir / "demo.png").write_bytes(encode_rgba_png(w, h, bytes(near)))
        rc = cmd_compare(golden_dir, actual_dir, diff_dir, max_delta_limit=4, max_mean_limit=0.5)
        assert rc == 0, "expected near-exact image to pass"
        assert not (diff_dir / "demo-diff.png").exists()

        # 2. Synthetic pixel diff catch + diff PNG output
        mutated = bytearray(base)
        mutated[4 * (5 * w + 7)] = (mutated[4 * (5 * w + 7)] + 80) & 0xFF
        (actual_dir / "demo.png").write_bytes(encode_rgba_png(w, h, bytes(mutated)))
        rc = cmd_compare(golden_dir, actual_dir, diff_dir, max_delta_limit=4, max_mean_limit=0.5)
        assert rc == 1, "expected synthetic diff to fail"
        diff_png = diff_dir / "demo-diff.png"
        actual_copy = diff_dir / "demo-actual.png"
        assert diff_png.is_file() and actual_copy.is_file()
        dw, dh, drgba = decode_rgba_png(diff_png.read_bytes())
        assert (dw, dh) == (w, h)
        off = 4 * (5 * w + 7)
        assert drgba[off] == 255 and drgba[off + 3] == 255
        assert drgba[0] == 0 and drgba[3] == 255

        # 3. Dimension mismatch catch
        bad_dims = bytes(w * 2 * h * 4)
        (actual_dir / "demo.png").write_bytes(encode_rgba_png(w * 2, h, bad_dims))
        rc = cmd_compare(golden_dir, actual_dir, diff_dir, max_delta_limit=4, max_mean_limit=0.5)
        assert rc == 1, "expected dimension mismatch to fail"

    print("visual_check.py self-test: PASS (exact/tolerance, synthetic diff, diff PNG, dim mismatch)")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nyxia visual PNG regression gate")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test")
    parser.add_argument(
        "--compress",
        nargs=2,
        metavar=("IN_PNG", "OUT_PNG"),
        help="Re-encode an RGBA PNG with zlib compression",
    )
    parser.add_argument("--golden-dir", type=Path, help="Directory of golden <scene>.png files")
    parser.add_argument("--actual-dir", type=Path, help="Directory of actual <scene>.png files")
    parser.add_argument(
        "--diff-dir",
        type=Path,
        default=Path("target/visual-diffs"),
        help="Output directory for mismatch actual/diff PNGs",
    )
    parser.add_argument(
        "--max-delta",
        type=int,
        default=4,
        help="Maximum allowed per-channel LSB difference (default: 4)",
    )
    parser.add_argument(
        "--max-mean-delta",
        type=float,
        default=0.5,
        help="Maximum allowed mean absolute per-channel difference (default: 0.5)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return cmd_self_test()
    if args.compress:
        return cmd_compress(Path(args.compress[0]), Path(args.compress[1]))
    if args.golden_dir is not None and args.actual_dir is not None:
        return cmd_compare(
            args.golden_dir,
            args.actual_dir,
            args.diff_dir,
            args.max_delta,
            args.max_mean_delta,
        )
    print(
        "error: specify --self-test, --compress <in> <out>, or --golden-dir + --actual-dir",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
