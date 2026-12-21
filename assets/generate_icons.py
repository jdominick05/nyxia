#!/usr/bin/env python3
"""Generate Nyxia's multi-resolution NX brand icons (assets/nyxia.ico and assets/nyxia.png).

Uses only the Python standard library so icon regeneration is reproducible with
zero external dependencies.

Geometry and palette mirror `artwork::build_nx_window_icon` with
`ThemeId::EmeraldDark` colors:
  - fill (bg_card):        #0d1412  (13, 20, 18)
  - border (accent):       #10b981  (16, 185, 129)
  - "N" (text_primary):    #f1f5f9  (241, 245, 249)
  - "X" (accent_bright):   #34d399  (52, 211, 153)

Frames written to `assets/nyxia.ico`:
  - 16x16, 32x32, 48x48: 32-bit BGRA BMP (DIB + 1-bpp AND mask) for maximum
    compatibility with Win32 shell/resource tools.
  - 64x64, 128x128, 256x256: PNG-compressed RGBA frames (Windows Vista+ ICO).

Also writes `assets/nyxia.png` (256x256 RGBA PNG) for Linux release archives.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import zlib

# ThemeId::EmeraldDark tokens from crates/nyxia-app/src/theme.rs
FILL_RGB = (13, 20, 18)          # bg_card
BORDER_RGB = (16, 185, 129)      # accent
N_RGB = (241, 245, 249)          # text_primary
X_RGB = (52, 211, 153)           # accent_bright

COS30 = 0.866_025_403_784_438_6
ICO_SIZES = (16, 32, 48, 64, 128, 256)
BMP_ICO_SIZES = {16, 32, 48}


def _segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx = bx - ax
    aby = by - ay
    ab_len2 = abx * abx + aby * aby
    if ab_len2 > 0.0:
        t = ((px - ax) * abx + (py - ay) * aby) / ab_len2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    else:
        t = 0.0
    cx = ax + abx * t
    cy = ay + aby * t
    return math.hypot(px - cx, py - cy)


def _sample_icon_rgba(px: float, py: float, size: int) -> tuple[float, float, float, float]:
    """Evaluate premultiplied RGBA sample at pixel coordinate (px, py) in [0, size]."""
    scale = size / 64.0
    c = 32.0 * scale
    r = 28.0 * scale

    dx = abs(px - c)
    dy = abs(py - c)
    # True pointy-top regular hexagon SDF (exact Euclidean distance to edges):
    # top/bottom vertices at y = c +/- r, side edges at x = c +/- r * cos(30°).
    inradius = r * COS30
    hex_dist = max(dx * 0.5 + dy * COS30, dx) - inradius
    if hex_dist > 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    # Slightly reinforce border/stroke weight at small icon sizes so 16x16 and
    # 32x32 stay razor-sharp in Explorer and the taskbar.
    if size <= 16:
        border_w = 1.05
        n_rad = 0.58
        x_rad = 0.62
        s_factor = 0.56
    elif size <= 32:
        border_w = 1.65
        n_rad = 1.18
        x_rad = 1.22
        s_factor = 0.52
    elif size <= 48:
        border_w = 2.15
        n_rad = 1.62
        x_rad = 1.68
        s_factor = 0.52
    else:
        border_w = 2.6 * scale
        n_rad = 1.95 * scale
        x_rad = 2.0 * scale
        s_factor = 0.52

    color = BORDER_RGB if hex_dist >= -border_w else FILL_RGB

    # Clean, balanced "N" (left) and "X" (right) proportions with an explicit
    # gap between the two glyphs so they stay distinct down to 16x16.
    s = r * s_factor
    n_left = c - s * 0.96
    n_right = c - s * 0.25
    top = c - s * 0.58
    bot = c + s * 0.58

    if (
        _segment_dist(px, py, n_left, bot, n_left, top) <= n_rad
        or _segment_dist(px, py, n_left, top, n_right, bot) <= n_rad
        or _segment_dist(px, py, n_right, bot, n_right, top) <= n_rad
    ):
        color = N_RGB

    x_left = c + s * 0.22
    x_right = c + s * 0.98
    if (
        _segment_dist(px, py, x_left, top, x_right, bot) <= x_rad
        or _segment_dist(px, py, x_right, top, x_left, bot) <= x_rad
    ):
        color = X_RGB

    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0, 1.0)


def render_rgba(size: int) -> bytes:
    """Render straight RGBA8 pixels using supersampled anti-aliasing."""
    samples = 8 if size <= 64 else 4
    inv_samples = 1.0 / samples
    inv_total = 1.0 / (samples * samples)
    out = bytearray(size * size * 4)

    for y in range(size):
        row_off = y * size * 4
        for x in range(size):
            r_sum = 0.0
            g_sum = 0.0
            b_sum = 0.0
            a_sum = 0.0
            for sy in range(samples):
                py = y + (sy + 0.5) * inv_samples
                for sx in range(samples):
                    px = x + (sx + 0.5) * inv_samples
                    sr, sg, sb, sa = _sample_icon_rgba(px, py, size)
                    r_sum += sr
                    g_sum += sg
                    b_sum += sb
                    a_sum += sa

            alpha = a_sum * inv_total
            off = row_off + x * 4
            if alpha <= 0.0:
                continue
            # Un-premultiply so stored RGBA pixels use standard straight alpha.
            inv_a = 1.0 / a_sum
            r = max(0, min(255, round(r_sum * inv_a * 255.0)))
            g = max(0, min(255, round(g_sum * inv_a * 255.0)))
            b = max(0, min(255, round(b_sum * inv_a * 255.0)))
            a = max(0, min(255, round(alpha * 255.0)))
            out[off] = r
            out[off + 1] = g
            out[off + 2] = b
            out[off + 3] = a

    return bytes(out)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFF_FFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png(size: int, rgba: bytes) -> bytes:
    """Encode straight RGBA8 pixels as a deterministic PNG (no timestamps)."""
    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)  # Filter type 0 (None)
        raw.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def encode_bmp_ico_frame(size: int, rgba: bytes) -> bytes:
    """Encode a 32-bit BGRA bottom-up DIB + 1-bpp AND mask for an ICO entry."""
    and_stride = ((size + 31) // 32) * 4
    xor_size = size * size * 4
    and_size = and_stride * size
    header = struct.pack(
        "<IiiHHIIiiII",
        40,              # biSize
        size,            # biWidth
        size * 2,        # biHeight (XOR + AND)
        1,               # biPlanes
        32,              # biBitCount
        0,               # biCompression (BI_RGB)
        xor_size + and_size,
        0,               # biXPelsPerMeter
        0,               # biYPelsPerMeter
        0,               # biClrUsed
        0,               # biClrImportant
    )

    xor_rows = bytearray(xor_size)
    and_rows = bytearray(and_size)
    for y in range(size):
        src_y = size - 1 - y
        for x in range(size):
            src_off = (src_y * size + x) * 4
            r, g, b, a = rgba[src_off : src_off + 4]
            dst_off = (y * size + x) * 4
            xor_rows[dst_off] = b
            xor_rows[dst_off + 1] = g
            xor_rows[dst_off + 2] = r
            xor_rows[dst_off + 3] = a
            if a == 0:
                byte_idx = y * and_stride + (x >> 3)
                and_rows[byte_idx] |= 0x80 >> (x & 7)

    return header + bytes(xor_rows) + bytes(and_rows)


def encode_ico(frames: list[tuple[int, bytes]]) -> bytes:
    """Assemble a standard Windows ICO container from `(size, frame_bytes)` pairs."""
    header = struct.pack("<HHH", 0, 1, len(frames))
    dir_entries = bytearray()
    payload = bytearray()
    offset = 6 + 16 * len(frames)

    for size, data in frames:
        dim = 0 if size >= 256 else size
        dir_entries.extend(
            struct.pack(
                "<BBBBHHII",
                dim,         # bWidth
                dim,         # bHeight
                0,           # bColorCount
                0,           # bReserved
                1,           # wPlanes
                32,          # wBitCount
                len(data),   # dwBytesInRes
                offset,      # dwImageOffset
            )
        )
        payload.extend(data)
        offset += len(data)

    return header + bytes(dir_entries) + bytes(payload)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    ico_frames: list[tuple[int, bytes]] = []
    png_256 = b""

    for size in ICO_SIZES:
        rgba = render_rgba(size)
        if size in BMP_ICO_SIZES:
            frame = encode_bmp_ico_frame(size, rgba)
        else:
            frame = encode_png(size, rgba)
        ico_frames.append((size, frame))
        if size == 256:
            png_256 = frame

    ico_bytes = encode_ico(ico_frames)
    ico_path = out_dir / "nyxia.ico"
    png_path = out_dir / "nyxia.png"
    ico_path.write_bytes(ico_bytes)
    png_path.write_bytes(png_256)
    print(f"wrote {ico_path.name} ({len(ico_bytes)} bytes, {len(ico_frames)} frames)")
    print(f"wrote {png_path.name} ({len(png_256)} bytes, 256x256)")


if __name__ == "__main__":
    main()
