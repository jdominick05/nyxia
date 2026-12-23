//! Clean-room `BC6H` block reconstruction from decoded 16-lane BCPack symbols.
//!
//! Covers all 14 documented `BC6H` modes (`0..=13`) and all 32 two-region partitions (`0..=31`).
//! Block field layouts, mode prefixes, and partition anchor tables follow Microsoft's public
//! Direct3D 11 `BC6H` format specification; BCPack lane ownership, emitted-field-domain
//! prediction, and signed 4-bit-aligned index histories follow section 9 of the public
//! MIT/Apache-2.0 `Ahmet-Dedeler/bcpack-rs` specification (`docs/BCPACK_SPEC.md` and
//! `docs/findings/bc6h.md` @ `95da8ca0e27cba836b1d87df919f654d7476692a`).
//!
//! No learned or proprietary constant tables are shipped in this repository; callers supply
//! [`Bc6hTables`] at runtime.

use super::common::{
    DICTIONARY_LEN, RefSource, deinterleave_nibbles, interleave_bytes, interleave_nibbles,
    resolve_references, resolve_source, validate_dst_len, validate_lane_width,
    validate_paired_lanes, zigzag_decode_u16,
};
use super::lanes::DecodedLanes;
use super::{BC6H_LANE_WIDTHS, BcPackError};

/// Number of decoded entropy lanes for `BC6H`.
pub const BC6H_LANE_COUNT: usize = 16;

/// Output size in bytes of one reconstructed `BC6H` block.
pub const BC6H_BLOCK_BYTES: usize = 16;

/// Number of valid `BC6H` block modes (`0..=13`).
pub const BC6H_MODE_COUNT: usize = 14;

/// Number of two-region `BC6H` partitions (`0..=31`).
pub const BC6H_PARTITION_COUNT: usize = 32;

/// Size in bytes of the working ring buffer of prior reconstructed states.
const HISTORY_RING_LEN: usize = 256;

/// Endpoint precision in bits per mode for `(base_e0, delta_r, delta_g, delta_b)` (Microsoft D3D11
/// `BC6H` format specification).
pub(crate) const BC6H_BITS: [[u8; BC6H_MODE_COUNT]; 4] = [
    [10, 7, 11, 11, 11, 9, 8, 8, 8, 6, 10, 11, 12, 16],
    [5, 6, 5, 4, 4, 5, 6, 5, 5, 6, 10, 9, 8, 4],
    [5, 6, 4, 5, 4, 5, 5, 6, 5, 6, 10, 9, 8, 4],
    [5, 6, 4, 4, 5, 5, 5, 5, 6, 6, 10, 9, 8, 4],
];

/// Two-region partition subset assignments; bit 7 (`0x80`) marks each subset's anchor pixel.
pub(crate) const BC6H_PARTITIONS: [[u8; 16]; BC6H_PARTITION_COUNT] = [
    [128, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 129],
    [128, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 129],
    [128, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 129],
    [128, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 129],
    [128, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 129],
    [128, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 129],
    [128, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 129],
    [128, 1, 129, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [128, 0, 0, 0, 0, 0, 0, 0, 129, 0, 0, 0, 1, 1, 1, 0],
    [128, 1, 129, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [128, 0, 129, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [128, 0, 0, 0, 1, 0, 0, 0, 129, 1, 0, 0, 1, 1, 1, 0],
    [128, 0, 0, 0, 0, 0, 0, 0, 129, 0, 0, 0, 1, 1, 0, 0],
    [128, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 129],
    [128, 0, 129, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [128, 0, 0, 0, 1, 0, 0, 0, 129, 0, 0, 0, 1, 1, 0, 0],
    [128, 1, 129, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
    [128, 0, 129, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
    [128, 0, 0, 1, 0, 1, 1, 1, 129, 1, 1, 0, 1, 0, 0, 0],
    [128, 0, 0, 0, 1, 1, 1, 1, 129, 1, 1, 1, 0, 0, 0, 0],
    [128, 1, 129, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
    [128, 0, 129, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
];

/// Mode header prefix bits (2 bits for modes `0..=1`, 5 bits for modes `2..=13`).
const BC6H_PREFIX: [u8; BC6H_MODE_COUNT] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15];

/// Field packing operations per mode: `(channel_or_3_for_partition, endpoint, bit_width, shift)`.
///
/// BCPack retains emitted-field order (no bit-reversal step is performed during packing).
const BC6H_FIELD_OPS: [&[[u8; 4]]; BC6H_MODE_COUNT] = [
    // Mode 0
    &[
        [1, 2, 1, 4],
        [2, 2, 1, 4],
        [2, 3, 1, 4],
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 5, 0],
        [1, 3, 1, 4],
        [1, 2, 4, 0],
        [1, 1, 5, 0],
        [2, 3, 1, 0],
        [1, 3, 4, 0],
        [2, 1, 5, 0],
        [2, 3, 1, 1],
        [2, 2, 4, 0],
        [0, 2, 5, 0],
        [2, 3, 1, 2],
        [0, 3, 5, 0],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 1
    &[
        [1, 2, 1, 5],
        [1, 3, 1, 4],
        [1, 3, 1, 5],
        [0, 0, 7, 0],
        [2, 3, 1, 0],
        [2, 3, 1, 1],
        [2, 2, 1, 4],
        [1, 0, 7, 0],
        [2, 2, 1, 5],
        [2, 3, 1, 2],
        [1, 2, 1, 4],
        [2, 0, 7, 0],
        [2, 3, 1, 3],
        [2, 3, 1, 5],
        [2, 3, 1, 4],
        [0, 1, 6, 0],
        [1, 2, 4, 0],
        [1, 1, 6, 0],
        [1, 3, 4, 0],
        [2, 1, 6, 0],
        [2, 2, 4, 0],
        [0, 2, 6, 0],
        [0, 3, 6, 0],
        [3, 0, 5, 0],
    ],
    // Mode 2
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 5, 0],
        [0, 0, 1, 10],
        [1, 2, 4, 0],
        [1, 1, 4, 0],
        [1, 0, 1, 10],
        [2, 3, 1, 0],
        [1, 3, 4, 0],
        [2, 1, 4, 0],
        [2, 0, 1, 10],
        [2, 3, 1, 1],
        [2, 2, 4, 0],
        [0, 2, 5, 0],
        [2, 3, 1, 2],
        [0, 3, 5, 0],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 3
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 4, 0],
        [0, 0, 1, 10],
        [1, 3, 1, 4],
        [1, 2, 4, 0],
        [1, 1, 5, 0],
        [1, 0, 1, 10],
        [1, 3, 4, 0],
        [2, 1, 4, 0],
        [2, 0, 1, 10],
        [2, 3, 1, 1],
        [2, 2, 4, 0],
        [0, 2, 4, 0],
        [2, 3, 1, 0],
        [2, 3, 1, 2],
        [0, 3, 4, 0],
        [1, 2, 1, 4],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 4
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 4, 0],
        [0, 0, 1, 10],
        [2, 2, 1, 4],
        [1, 2, 4, 0],
        [1, 1, 4, 0],
        [1, 0, 1, 10],
        [2, 3, 1, 0],
        [1, 3, 4, 0],
        [2, 1, 5, 0],
        [2, 0, 1, 10],
        [2, 2, 4, 0],
        [0, 2, 4, 0],
        [2, 3, 1, 1],
        [2, 3, 1, 2],
        [0, 3, 4, 0],
        [2, 3, 1, 4],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 5
    &[
        [0, 0, 9, 0],
        [2, 2, 1, 4],
        [1, 0, 9, 0],
        [1, 2, 1, 4],
        [2, 0, 9, 0],
        [2, 3, 1, 4],
        [0, 1, 5, 0],
        [1, 3, 1, 4],
        [1, 2, 4, 0],
        [1, 1, 5, 0],
        [2, 3, 1, 0],
        [1, 3, 4, 0],
        [2, 1, 5, 0],
        [2, 3, 1, 1],
        [2, 2, 4, 0],
        [0, 2, 5, 0],
        [2, 3, 1, 2],
        [0, 3, 5, 0],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 6
    &[
        [0, 0, 8, 0],
        [1, 3, 1, 4],
        [2, 2, 1, 4],
        [1, 0, 8, 0],
        [2, 3, 1, 2],
        [1, 2, 1, 4],
        [2, 0, 8, 0],
        [2, 3, 1, 3],
        [2, 3, 1, 4],
        [0, 1, 6, 0],
        [1, 2, 4, 0],
        [1, 1, 5, 0],
        [2, 3, 1, 0],
        [1, 3, 4, 0],
        [2, 1, 5, 0],
        [2, 3, 1, 1],
        [2, 2, 4, 0],
        [0, 2, 6, 0],
        [0, 3, 6, 0],
        [3, 0, 5, 0],
    ],
    // Mode 7
    &[
        [0, 0, 8, 0],
        [2, 3, 1, 0],
        [2, 2, 1, 4],
        [1, 0, 8, 0],
        [1, 2, 1, 5],
        [1, 2, 1, 4],
        [2, 0, 8, 0],
        [1, 3, 1, 5],
        [2, 3, 1, 4],
        [0, 1, 5, 0],
        [1, 3, 1, 4],
        [1, 2, 4, 0],
        [1, 1, 6, 0],
        [1, 3, 4, 0],
        [2, 1, 5, 0],
        [2, 3, 1, 1],
        [2, 2, 4, 0],
        [0, 2, 5, 0],
        [2, 3, 1, 2],
        [0, 3, 5, 0],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 8
    &[
        [0, 0, 8, 0],
        [2, 3, 1, 1],
        [2, 2, 1, 4],
        [1, 0, 8, 0],
        [2, 2, 1, 5],
        [1, 2, 1, 4],
        [2, 0, 8, 0],
        [2, 3, 1, 5],
        [2, 3, 1, 4],
        [0, 1, 5, 0],
        [1, 3, 1, 4],
        [1, 2, 4, 0],
        [1, 1, 5, 0],
        [2, 3, 1, 0],
        [1, 3, 4, 0],
        [2, 1, 6, 0],
        [2, 2, 4, 0],
        [0, 2, 5, 0],
        [2, 3, 1, 2],
        [0, 3, 5, 0],
        [2, 3, 1, 3],
        [3, 0, 5, 0],
    ],
    // Mode 9
    &[
        [0, 0, 6, 0],
        [1, 3, 1, 4],
        [2, 3, 1, 0],
        [2, 3, 1, 1],
        [2, 2, 1, 4],
        [1, 0, 6, 0],
        [1, 2, 1, 5],
        [2, 2, 1, 5],
        [2, 3, 1, 2],
        [1, 2, 1, 4],
        [2, 0, 6, 0],
        [1, 3, 1, 5],
        [2, 3, 1, 3],
        [2, 3, 1, 5],
        [2, 3, 1, 4],
        [0, 1, 6, 0],
        [1, 2, 4, 0],
        [1, 1, 6, 0],
        [1, 3, 4, 0],
        [2, 1, 6, 0],
        [2, 2, 4, 0],
        [0, 2, 6, 0],
        [0, 3, 6, 0],
        [3, 0, 5, 0],
    ],
    // Mode 10 (1-region)
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 10, 0],
        [1, 1, 10, 0],
        [2, 1, 10, 0],
    ],
    // Mode 11 (1-region)
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 9, 0],
        [0, 0, 1, 10],
        [1, 1, 9, 0],
        [1, 0, 1, 10],
        [2, 1, 9, 0],
        [2, 0, 1, 10],
    ],
    // Mode 12 (1-region)
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 8, 0],
        [0, 0, 2, 10],
        [1, 1, 8, 0],
        [1, 0, 2, 10],
        [2, 1, 8, 0],
        [2, 0, 2, 10],
    ],
    // Mode 13 (1-region)
    &[
        [0, 0, 10, 0],
        [1, 0, 10, 0],
        [2, 0, 10, 0],
        [0, 1, 4, 0],
        [0, 0, 6, 10],
        [1, 1, 4, 0],
        [1, 0, 6, 10],
        [2, 1, 4, 0],
        [2, 0, 6, 10],
    ],
];

/// Prediction-domain state for one `BC6H` block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bc6hState {
    /// RGB channels, four left-aligned 16-bit emitted-field-domain predictor values each.
    pub endpoints: [[u16; 4]; 3],
    /// Signed 4-bit-aligned index-position predictors in `-8..=7`, including anchor pixels.
    pub indices: [i16; 16],
}

/// Caller-supplied runtime pre-chunk histories for `BC6H` reconstruction.
///
/// Index `0` represents virtual block `-1`, and index `254` represents virtual block `-255`.
/// Distance `0` always selects the neutral all-zero [`Bc6hState`] directly and does not read
/// these arrays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bc6hTables {
    endpoints: Box<[Option<[[u16; 4]; 3]>; DICTIONARY_LEN]>,
    indices: Box<[Option<[i16; 16]>; DICTIONARY_LEN]>,
}

impl Bc6hTables {
    /// Validates and constructs runtime [`Bc6hTables`].
    ///
    /// Rejects any present index preset containing values outside `-8..=7`.
    pub fn new(
        endpoints: [Option<[[u16; 4]; 3]>; DICTIONARY_LEN],
        indices: [Option<[i16; 16]>; DICTIONARY_LEN],
    ) -> Result<Self, BcPackError> {
        for entry in indices.iter().flatten() {
            if entry.iter().any(|&v| !(-8..=7).contains(&v)) {
                return Err(BcPackError::CorruptStream);
            }
        }
        Ok(Self {
            endpoints: Box::new(endpoints),
            indices: Box::new(indices),
        })
    }

    /// Returns an empty table set (only neutral distance-`0` prediction is available; any
    /// pre-chunk history reference fails with [`BcPackError::MissingTables`]).
    pub fn empty() -> Self {
        Self {
            endpoints: Box::new([None; DICTIONARY_LEN]),
            indices: Box::new([None; DICTIONARY_LEN]),
        }
    }

    /// Returns the 255-entry pre-chunk endpoint preset slice.
    pub fn endpoints(&self) -> &[Option<[[u16; 4]; 3]>; DICTIONARY_LEN] {
        &self.endpoints
    }

    /// Returns the 255-entry pre-chunk index preset slice.
    pub fn indices(&self) -> &[Option<[i16; 16]>; DICTIONARY_LEN] {
        &self.indices
    }
}

/// Validates a `(mode, partition)` control pair (`mode < 14`, `partition < 32`, and
/// `partition == 0` for one-region modes `10..=13`).
#[inline]
pub const fn validate_control(mode: u8, partition: u8) -> Result<(), BcPackError> {
    if (mode as usize) >= BC6H_MODE_COUNT
        || (partition as usize) >= BC6H_PARTITION_COUNT
        || (mode >= 10 && partition != 0)
    {
        return Err(BcPackError::CorruptStream);
    }
    Ok(())
}

/// Packs a prediction-domain [`Bc6hState`] into its standard 16-byte `BC6H` block representation.
pub fn pack_bc6h(mode: u8, partition: u8, state: &Bc6hState) -> Result<[u8; 16], BcPackError> {
    validate_control(mode, partition)?;
    let mode_idx = usize::from(mode);

    let mut fields = [[0u16; 4]; 3];
    for (c, row) in fields.iter_mut().enumerate() {
        for (e, val) in row.iter_mut().enumerate() {
            let bits = BC6H_BITS[if e == 0 { 0 } else { c + 1 }][mode_idx];
            *val = (state.endpoints[c][e] ^ 0x8000) >> (16 - bits);
        }
    }

    let mut word = u128::from(BC6H_PREFIX[mode_idx]);
    let mut at = if mode_idx < 2 { 2usize } else { 5usize };
    for &[ch, e, bits, shift] in BC6H_FIELD_OPS[mode_idx] {
        let value = if ch == 3 {
            u16::from(partition)
        } else {
            fields[usize::from(ch)][usize::from(e)] >> shift
        };
        let mask = (1u128 << bits) - 1;
        word |= (u128::from(value) & mask) << at;
        at += usize::from(bits);
    }

    let idx_width = if mode_idx >= 10 { 4usize } else { 3usize };
    for (p, &val) in state.indices.iter().enumerate() {
        if !(-8..=7).contains(&val) {
            return Err(BcPackError::CorruptStream);
        }
        let is_anchor = if mode_idx >= 10 {
            p == 0
        } else {
            (BC6H_PARTITIONS[usize::from(partition)][p] & 0x80) != 0
        };
        let bits = idx_width - usize::from(is_anchor);
        let code = ((val >> (4 - idx_width)) + (1 << (idx_width - 1))) as u16;
        let mask = (1u128 << bits) - 1;
        word |= (u128::from(code) & mask) << at;
        at += bits;
    }

    debug_assert_eq!(at, 128);
    Ok(word.to_le_bytes())
}

#[inline]
fn predictor_add(prior: u16, delta: i32, shift: u8) -> u16 {
    let shifted = (delta.wrapping_shl(u32::from(shift))) as u16;
    prior.wrapping_add(shifted) & (u16::MAX << shift)
}

/// Reconstructs `BC6H` blocks from decoded 16-lane symbols and runtime [`Bc6hTables`] into `dst`.
///
/// Validates lane counts, symbol widths, control codes, referenced history slots, and exact
/// `dst.len()` before mutating `dst`, so error returns leave `dst` untouched.
pub fn reconstruct_bc6h(
    lanes: &DecodedLanes,
    tables: &Bc6hTables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    let num_blocks = validate_paired_lanes(lanes, BC6H_LANE_COUNT)?;
    let expected_bytes = num_blocks
        .checked_mul(BC6H_BLOCK_BYTES)
        .ok_or(BcPackError::CorruptStream)?;
    validate_dst_len(expected_bytes, dst.len())?;

    let all = lanes.lanes();
    for (idx, &width) in BC6H_LANE_WIDTHS.iter().enumerate() {
        validate_lane_width(&all[idx], width)?;
    }

    // Pre-validation pass before touching `dst`.
    let mut controls_and_refs = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        let at = 2 * i;
        let code = u16::from(all[15][at]) | (u16::from(all[15][at + 1]) << 5);
        let mode = (code & 31) as u8;
        let part = (code >> 5) as u8;
        validate_control(mode, part)?;

        let d = interleave_nibbles(all[0][at], all[0][at + 1]);
        let x = interleave_nibbles(all[1][at], all[1][at + 1]);
        let (ep_ref, ix_ref) = resolve_references(d, x);
        let es = resolve_source(i, ep_ref).ok_or(BcPackError::CorruptStream)?;
        let xs = resolve_source(i, ix_ref).ok_or(BcPackError::CorruptStream)?;
        if let RefSource::Dictionary(slot) = es
            && tables.endpoints[slot].is_none()
        {
            return Err(BcPackError::MissingTables);
        }
        if let RefSource::Dictionary(slot) = xs
            && tables.indices[slot].is_none()
        {
            return Err(BcPackError::MissingTables);
        }
        controls_and_refs.push((mode, part, es, xs));
    }

    let zero_ep = [[0u16; 4]; 3];
    let zero_ix = [0i16; 16];
    let mut ring = [Bc6hState::default(); HISTORY_RING_LEN];

    for (i, (mode, part, es, xs)) in controls_and_refs.into_iter().enumerate() {
        let at = 2 * i;
        let mode_idx = usize::from(mode);
        let ep_pred = match es {
            RefSource::Zero => &zero_ep,
            RefSource::Block(j) => &ring[j & 0xFF].endpoints,
            RefSource::Dictionary(slot) => tables.endpoints[slot]
                .as_ref()
                .ok_or(BcPackError::MissingTables)?,
        };
        let ix_pred = match xs {
            RefSource::Zero => &zero_ix,
            RefSource::Block(j) => &ring[j & 0xFF].indices,
            RefSource::Dictionary(slot) => tables.indices[slot]
                .as_ref()
                .ok_or(BcPackError::MissingTables)?,
        };

        let mut state = Bc6hState::default();
        let sh0 = 16 - BC6H_BITS[0][mode_idx];
        for (c, row) in state.endpoints.iter_mut().enumerate() {
            let sh1 = 16 - BC6H_BITS[c + 1][mode_idx];
            let deltas = [
                zigzag_decode_u16(interleave_bytes(all[2 + c][at], all[2 + c][at + 1])),
                zigzag_decode_u16(interleave_bytes(all[5 + c][at], all[5 + c][at + 1])),
                zigzag_decode_u16(u16::from(all[8 + c][at])),
                zigzag_decode_u16(u16::from(all[8 + c][at + 1])),
            ];
            for (e, val) in row.iter_mut().enumerate() {
                let sh = if e == 0 { sh0 } else { sh1 };
                *val = predictor_add(ep_pred[c][e], deltas[e], sh);
            }
            if mode >= 10 {
                row[2] = (((row[0] as i16 as i32) >> sh0) << sh1) as u16;
                row[3] = row[1];
            }
        }

        let idx_width = if mode >= 10 { 4u32 } else { 3u32 };
        let half_range = 1i32 << (idx_width - 1);
        let modulus_mask = (1i32 << idx_width) - 1;
        let idx_shift = 4 - idx_width;
        for y in 0..4usize {
            for half in 0..2usize {
                let (even, odd) = deinterleave_nibbles(all[11 + y][at + half]);
                let pair = if y < 3 { [odd, even] } else { [even, odd] };
                for (k, part_delta) in pair.into_iter().enumerate() {
                    let p = 4 * y + 2 * half + k;
                    let val = i32::from(ix_pred[p] >> idx_shift)
                        + zigzag_decode_u16(u16::from(part_delta));
                    let wrapped = ((val + half_range) & modulus_mask) - half_range;
                    state.indices[p] = (wrapped << idx_shift) as i16;
                }
            }
        }

        let block = pack_bc6h(mode, part, &state)?;
        let start = i * BC6H_BLOCK_BYTES;
        dst[start..start + BC6H_BLOCK_BYTES].copy_from_slice(&block);
        ring[i & 0xFF] = state;
    }

    Ok(())
}
