//! Clean-room `BC1` block reconstruction from decoded 12-lane BCPack symbols.
//!
//! Reconstruction follows section 6 of the public MIT `Tim0219800/bcpack-decoder` specification
//! (`docs/SPEC.md` @ `d2cb8f345f628b6dd28f9af31cd9070f80f178b3`):
//! - Lane `0` (8 bits): folded back-reference distance (`0` = zero predictor; even `v` ->
//!   `D = v / 2` in `1..=127`; odd `v` -> `D = 255 - (v >> 1)` in `128..=255`).
//! - Lane `1` (8 bits): must be `0` for every block (non-zero values are rejected as corrupt).
//! - Lanes `2..=4` (`5, 6, 5` bits): zigzag modular deltas for `c0 = (R0, G0, B0)`.
//! - Lanes `5..=7` (`5, 6, 5` bits): zigzag modular deltas for `c1 = (R1, G1, B1)`.
//! - Lanes `8..=11` (`8, 8, 8, 8` bits): selector quadrant symbols (`TL, TR, BL, BR`) mapped
//!   through a runtime-supplied 256-entry permutation into 2x2 pixel selector quadrants.
//!
//! No learned or proprietary constant tables are shipped in this repository; callers supply
//! [`Bc1Tables`] at runtime.

use super::BcPackError;
use super::lanes::DecodedLanes;

/// Number of virtual pre-chunk endpoint history entries (`-1 .. -255`).
pub const BC1_HISTORY_LEN: usize = 255;

/// Number of selector quadrant permutation entries (`0..=255`).
pub const BC1_QUADRANT_TABLE_LEN: usize = 256;

/// Number of decoded entropy lanes required for `BC1` reconstruction.
pub const BC1_LANE_COUNT: usize = 12;

/// Output size in bytes of one reconstructed `BC1` block.
pub const BC1_BLOCK_BYTES: usize = 8;

/// Channel moduli `(R0, G0, B0, R1, G1, B1)` for RGB565 endpoints.
const CHANNEL_MODULI: [u8; 6] = [32, 64, 32, 32, 64, 32];

/// Caller-supplied runtime tables required to reconstruct `BC1` blocks from decoded lanes.
///
/// - `history`: 255 optional RGB565 endpoint tuples `[r0, g0, b0, r1, g1, b1]` corresponding to
///   virtual pre-chunk blocks `-1 .. -255` (`history[k]` is virtual block `-(k + 1)`). Unknown
///   (`None`) entries are permitted and only cause [`BcPackError::MissingTables`] if a decoded
///   block actually references that slot.
/// - `quadrant_codes`: a 256-entry permutation mapping each 8-bit index-lane symbol to four
///   packed 2-bit pixel selectors for a 2x2 quadrant in `(0,0), (0,1), (1,0), (1,1)` order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bc1Tables {
    history: [Option<[u8; 6]>; BC1_HISTORY_LEN],
    quadrant_codes: [u8; BC1_QUADRANT_TABLE_LEN],
}

impl Bc1Tables {
    /// Validates and constructs runtime [`Bc1Tables`].
    ///
    /// Rejects any present history entry whose channels exceed RGB565 bounds (`R, B < 32`,
    /// `G < 64`) and rejects any `quadrant_codes` array that is not a bijection on `0..=255`.
    pub fn new(
        history: [Option<[u8; 6]>; BC1_HISTORY_LEN],
        quadrant_codes: [u8; BC1_QUADRANT_TABLE_LEN],
    ) -> Result<Self, BcPackError> {
        for entry in history.iter().flatten() {
            for (ch, &val) in entry.iter().enumerate() {
                if val >= CHANNEL_MODULI[ch] {
                    return Err(BcPackError::CorruptStream);
                }
            }
        }

        let mut seen = [false; BC1_QUADRANT_TABLE_LEN];
        for &code in &quadrant_codes {
            let slot = usize::from(code);
            if seen[slot] {
                return Err(BcPackError::CorruptStream);
            }
            seen[slot] = true;
        }

        Ok(Self {
            history,
            quadrant_codes,
        })
    }

    /// Convenience constructor when all 255 pre-chunk history entries are populated.
    pub fn from_complete(
        history: [[u8; 6]; BC1_HISTORY_LEN],
        quadrant_codes: [u8; BC1_QUADRANT_TABLE_LEN],
    ) -> Result<Self, BcPackError> {
        Self::new(history.map(Some), quadrant_codes)
    }

    /// Returns the 255-entry virtual pre-chunk endpoint history slice.
    pub fn history(&self) -> &[Option<[u8; 6]>; BC1_HISTORY_LEN] {
        &self.history
    }

    /// Returns the 256-entry selector quadrant permutation table.
    pub fn quadrant_codes(&self) -> &[u8; BC1_QUADRANT_TABLE_LEN] {
        &self.quadrant_codes
    }
}

/// Decodes a folded back-reference symbol `v` from lane `0` into `None` (no reference) or
/// `Some(distance)` in `1..=255`.
#[inline]
pub const fn unfold_distance(v: u8) -> Option<usize> {
    if v == 0 {
        None
    } else if (v & 1) == 0 {
        Some((v / 2) as usize)
    } else {
        Some((255 - (v >> 1)) as usize)
    }
}

/// Decodes a zigzag-encoded unsigned delta into a signed integer (`0, -1, 1, -2, 2, ...`).
#[inline]
pub const fn zigzag_decode(v: u8) -> i32 {
    let half = (v >> 1) as i32;
    if (v & 1) == 0 { half } else { -half - 1 }
}

/// Reconstructs `BC1` blocks from decoded 12-lane symbols and runtime [`Bc1Tables`] into `dst`.
///
/// Validates all lane counts, symbol ranges, `lane[1] == 0`, referenced history slots, and exact
/// `dst.len() == lanes.unit_count() * 8` before writing to `dst` so failures leave `dst` intact.
pub fn reconstruct_bc1(
    lanes: &DecodedLanes,
    tables: &Bc1Tables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    if lanes.lane_count() != BC1_LANE_COUNT {
        return Err(BcPackError::InvalidHeader);
    }

    let num_blocks = lanes.unit_count();
    let expected_bytes = num_blocks
        .checked_mul(BC1_BLOCK_BYTES)
        .ok_or(BcPackError::CorruptStream)?;
    if dst.len() < expected_bytes {
        return Err(BcPackError::OutputTooSmall {
            expected: expected_bytes,
            actual: dst.len(),
        });
    }
    if dst.len() != expected_bytes {
        return Err(BcPackError::OutputSizeMismatch {
            expected: expected_bytes,
            actual: dst.len(),
        });
    }

    let all = lanes.lanes();

    // Validation pass before touching `dst` so error returns never partially overwrite output.
    for i in 0..num_blocks {
        if all[1][i] != 0 {
            return Err(BcPackError::CorruptStream);
        }
        if let Some(dist) = unfold_distance(all[0][i])
            && dist > i
        {
            let hist_idx = dist - i - 1;
            if tables.history[hist_idx].is_none() {
                return Err(BcPackError::MissingTables);
            }
        }
        for (ch, &modulus) in CHANNEL_MODULI.iter().enumerate() {
            if all[2 + ch][i] >= modulus {
                return Err(BcPackError::CorruptStream);
            }
        }
    }

    let mut window = [[0u8; 6]; BC1_HISTORY_LEN];

    for i in 0..num_blocks {
        let pred = match unfold_distance(all[0][i]) {
            None => [0u8; 6],
            Some(dist) if dist <= i => window[(i - dist) % BC1_HISTORY_LEN],
            Some(dist) => {
                let hist_idx = dist - i - 1;
                tables.history[hist_idx].ok_or(BcPackError::MissingTables)?
            }
        };

        let mut ep = [0u8; 6];
        for (ch, &modulus) in CHANNEL_MODULI.iter().enumerate() {
            let delta = zigzag_decode(all[2 + ch][i]);
            ep[ch] = (i32::from(pred[ch]) + delta).rem_euclid(i32::from(modulus)) as u8;
        }
        window[i % BC1_HISTORY_LEN] = ep;

        let c0: u16 = (u16::from(ep[0]) << 11) | (u16::from(ep[1]) << 5) | u16::from(ep[2]);
        let c1: u16 = (u16::from(ep[3]) << 11) | (u16::from(ep[4]) << 5) | u16::from(ep[5]);

        let tl = tables.quadrant_codes[usize::from(all[8][i])];
        let tr = tables.quadrant_codes[usize::from(all[9][i])];
        let bl = tables.quadrant_codes[usize::from(all[10][i])];
        let br = tables.quadrant_codes[usize::from(all[11][i])];

        let out = &mut dst[i * BC1_BLOCK_BYTES..(i + 1) * BC1_BLOCK_BYTES];
        out[0..2].copy_from_slice(&c0.to_le_bytes());
        out[2..4].copy_from_slice(&c1.to_le_bytes());
        out[4] = (tl & 0x0F) | ((tr & 0x0F) << 4);
        out[5] = (tl >> 4) | ((tr >> 4) << 4);
        out[6] = (bl & 0x0F) | ((br & 0x0F) << 4);
        out[7] = (bl >> 4) | ((br >> 4) << 4);
    }

    Ok(())
}
