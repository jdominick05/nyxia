//! Zero-dependency 8-bit RGBA PNG encoder using stored DEFLATE blocks.
//!
//! Adapted from `nyxia-app`'s `headless_png.rs` so `nyxia-d3d12` can export
//! diagnostic frame-inspector images without adding external crate dependencies.

/// Maximum byte length allowed for raw IDAT scanline payload allocation checks.
const MAX_STORED_DEFLATE_BLOCK: usize = 65_535;

/// Estimate the exact encoded PNG byte size for an `8`-bit RGBA image of `width x height`.
///
/// Matches the stored-DEFLATE encoding produced by [`encode_rgba_png`], letting
/// callers enforce hard memory ceilings before allocating or encoding.
#[must_use]
pub(crate) fn estimate_rgba_png_bytes(width: usize, height: usize) -> Option<u64> {
    let stride = (width as u64).checked_mul(4)?;
    let scanline = stride.checked_add(1)?;
    let raw_len = scanline.checked_mul(height as u64)?;
    let blocks = if raw_len == 0 {
        1u64
    } else {
        raw_len.div_ceil(MAX_STORED_DEFLATE_BLOCK as u64)
    };
    // Zlib header (2) + per-block header (5) + raw + Adler-32 (4).
    let zlib_len = 2u64
        .checked_add(blocks.checked_mul(5)?)?
        .checked_add(raw_len)?
        .checked_add(4)?;
    // PNG signature (8) + IHDR chunk (25) + IDAT framing (12) + zlib + IEND chunk (12).
    8u64.checked_add(25)?
        .checked_add(12)?
        .checked_add(zlib_len)?
        .checked_add(12)
}

/// Encode tightly-packed `width * height * 4` RGBA8 bytes into a valid PNG byte vector.
///
/// Uses stored (uncompressed) DEFLATE blocks inside a standard zlib stream so output is
/// deterministic across platforms with zero external dependencies.
pub(crate) fn encode_rgba_png(
    width: usize,
    height: usize,
    rgba: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if width == 0 || height == 0 {
        return Err("png_zero_dimensions");
    }
    let width_u32 = u32::try_from(width).map_err(|_| "png_dimension_overflow")?;
    let height_u32 = u32::try_from(height).map_err(|_| "png_dimension_overflow")?;
    let stride = width.checked_mul(4).ok_or("png_size_overflow")?;
    let expected = stride.checked_mul(height).ok_or("png_size_overflow")?;
    if rgba.len() != expected {
        return Err("png_rgba_len_mismatch");
    }
    let raw_cap = stride
        .checked_add(1)
        .and_then(|s| s.checked_mul(height))
        .ok_or("png_size_overflow")?;

    let mut raw = Vec::with_capacity(raw_cap);
    for y in 0..height {
        raw.push(0); // Filter type 0 (None).
        let row_start = y * stride;
        raw.extend_from_slice(&rgba[row_start..row_start + stride]);
    }

    let blocks = raw.len().div_ceil(MAX_STORED_DEFLATE_BLOCK).max(1);
    let zlib_cap = 2usize
        .saturating_add(blocks.saturating_mul(5))
        .saturating_add(raw.len())
        .saturating_add(4);
    let mut zlib = Vec::with_capacity(zlib_cap);
    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (FCHECK valid, no dict, fastest).
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let end = offset
            .saturating_add(MAX_STORED_DEFLATE_BLOCK)
            .min(raw.len());
        let chunk = &raw[offset..end];
        offset = end;
        let bfinal = u8::from(offset == raw.len());
        let len = chunk.len() as u16;
        zlib.push(bfinal);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let out_cap = zlib.len().saturating_add(8 + 25 + 12 + 12);
    let mut out = Vec::with_capacity(out_cap);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width_u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height_u32.to_be_bytes());
    ihdr[8..13].copy_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, non-interlaced.
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib);
    push_png_chunk(&mut out, b"IEND", b"");
    Ok(out)
}

fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(tag, payload);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(tag: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(payload.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}
