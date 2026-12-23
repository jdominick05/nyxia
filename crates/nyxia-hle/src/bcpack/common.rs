//! Shared reference-resolution, bit-interleaving, and validation helpers for BCPack block
//! reconstruction across `BC3`, `BC4`, `BC5`, `BC6H`, and `BC7`.

use super::BcPackError;
use super::bc1::zigzag_decode;
use super::lanes::DecodedLanes;

/// Number of pre-chunk dictionary/history entries shared by all documented BCPack modes.
pub const DICTIONARY_LEN: usize = 255;

/// Resolved target of a block back-reference distance `r` (`0..=255`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefSource {
    /// Distance `0`: mode-defined neutral zero state.
    Zero,
    /// Distance `1..=block_idx`: previously reconstructed block `block_idx - r` in this chunk.
    Block(usize),
    /// Distance `> block_idx`: pre-chunk dictionary slot `r - block_idx - 1` (`0..255`).
    Dictionary(usize),
}

/// Interleaves two 4-bit symbols into one byte (`even` on bits `0, 2, 4, 6`; `odd` on bits
/// `1, 3, 5, 7`).
#[inline]
pub(crate) const fn interleave_nibbles(even: u8, odd: u8) -> u8 {
    let mut out = 0u8;
    let mut k = 0;
    while k < 4 {
        out |= ((even >> k) & 1) << (2 * k);
        out |= ((odd >> k) & 1) << (2 * k + 1);
        k += 1;
    }
    out
}

/// Splits one byte back into `(even, odd)` 4-bit nibbles (inverse of [`interleave_nibbles`]).
#[inline]
pub(crate) const fn deinterleave_nibbles(byte: u8) -> (u8, u8) {
    let mut even = 0u8;
    let mut odd = 0u8;
    let mut k = 0;
    while k < 4 {
        even |= ((byte >> (2 * k)) & 1) << k;
        odd |= ((byte >> (2 * k + 1)) & 1) << k;
        k += 1;
    }
    (even, odd)
}

/// Interleaves two 8-bit symbols into a 16-bit unsigned integer (`even` on even bits, `odd` on
/// odd bits).
#[inline]
pub(crate) const fn interleave_bytes(even: u8, odd: u8) -> u16 {
    let mut out = 0u16;
    let mut k = 0;
    while k < 8 {
        out |= (((even >> k) & 1) as u16) << (2 * k);
        out |= (((odd >> k) & 1) as u16) << (2 * k + 1);
        k += 1;
    }
    out
}

/// Decodes a zigzag-encoded unsigned 16-bit delta (`0, -1, +1, -2, +2, ...`).
#[inline]
pub(crate) const fn zigzag_decode_u16(v: u16) -> i32 {
    let half = (v >> 1) as i32;
    if (v & 1) == 0 { half } else { -half - 1 }
}

/// Decodes a zigzag symbol `sym` as an unsigned residual modulo `2^bits` (`1 <= bits <= 8`).
#[inline]
pub(crate) const fn residual_mod_pow2(sym: u8, bits: u32) -> u8 {
    let mask = (1i32 << bits) - 1;
    (zigzag_decode(sym) & mask) as u8
}

/// Resolves `(endpoint_distance, index_distance)` from lane-0 byte `d` and lane-1 byte `x`.
#[inline]
pub(crate) const fn resolve_references(d: u8, x: u8) -> (usize, usize) {
    let delta = zigzag_decode(d);
    let ep = ((x as i32).wrapping_add(delta) & 0xFF) as usize;
    (ep, x as usize)
}

/// Resolves a reference distance `r` (`0..=255`) for block `block_idx` into [`RefSource`].
///
/// Returns `None` only if `r - block_idx - 1 >= DICTIONARY_LEN` (unreachable for `r <= 255`).
#[inline]
pub(crate) const fn resolve_source(block_idx: usize, r: usize) -> Option<RefSource> {
    if r == 0 {
        Some(RefSource::Zero)
    } else if r <= block_idx {
        Some(RefSource::Block(block_idx - r))
    } else {
        let slot = r - block_idx - 1;
        if slot < DICTIONARY_LEN {
            Some(RefSource::Dictionary(slot))
        } else {
            None
        }
    }
}

/// Validates exact destination buffer length, returning `OutputTooSmall` when undersized and
/// `OutputSizeMismatch` when oversized.
#[inline]
pub(crate) fn validate_dst_len(expected: usize, actual: usize) -> Result<(), BcPackError> {
    if actual < expected {
        return Err(BcPackError::OutputTooSmall { expected, actual });
    }
    if actual != expected {
        return Err(BcPackError::OutputSizeMismatch { expected, actual });
    }
    Ok(())
}

/// Validates lane count and returns the block count for a 16-byte-block mode (2 coding units per
/// block, non-zero even unit count).
pub(crate) fn validate_paired_lanes(
    lanes: &DecodedLanes,
    expected_lanes: usize,
) -> Result<usize, BcPackError> {
    if lanes.lane_count() != expected_lanes {
        return Err(BcPackError::InvalidHeader);
    }
    let units = lanes.unit_count();
    if units == 0 || !units.is_multiple_of(2) {
        return Err(BcPackError::InvalidHeader);
    }
    Ok(units / 2)
}

/// Checks that every symbol in `lane` fits strictly below `1 << width`.
pub(crate) fn validate_lane_width(lane: &[u8], width: u8) -> Result<(), BcPackError> {
    let limit = 1u16 << width;
    if lane.iter().any(|&sym| u16::from(sym) >= limit) {
        return Err(BcPackError::CorruptStream);
    }
    Ok(())
}
