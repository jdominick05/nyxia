//! Clean-room `BC3`, `BC4`, and `BC5` block reconstruction from decoded 12-lane BCPack symbols.
//!
//! Derived from section 8 of the public MIT/Apache-2.0 `Ahmet-Dedeler/bcpack-rs` specification
//! (`docs/BCPACK_SPEC.md` and `docs/findings/bc345-bc7.md` @
//! `95da8ca0e27cba836b1d87df919f654d7476692a`).
//!
//! No learned or proprietary constant tables are shipped in this repository; callers supply
//! [`BcnTables`] at runtime. Referenced missing rank entries or dictionary slots fail closed
//! with [`BcPackError::MissingTables`] without modifying `dst`.
//!
//! # Prediction Domain
//!
//! - Alpha/scalar endpoints are stored biased by `0x80` (`stored = state ^ 0x80`), so the
//!   neutral zero prediction state corresponds to stored byte `128`.
//! - 3-bit alpha/scalar index positions map along the endpoint line as
//!   `[0, 2, 3, 4, 5, 6, 7, 1]`.
//! - 2-bit colour index positions (`BC3`) map along the endpoint line as `[0, 2, 3, 1]`.
//! - `BC4` uses one coding unit per 8-byte block; `BC3` and `BC5` use two coding units (`E`, `O`)
//!   per 16-byte block with bit-interleaved reference nibbles on lanes `0` and `1`.

use super::common::{
    DICTIONARY_LEN, RefSource, interleave_nibbles, residual_mod_pow2, resolve_references,
    resolve_source, validate_dst_len, validate_lane_width, validate_paired_lanes,
};
use super::lanes::DecodedLanes;
use super::{BcPackError, BcPackMode};

/// Number of decoded entropy lanes for `BC3`, `BC4`, and `BC5`.
pub const BCN_LANE_COUNT: usize = 12;

/// Number of 3-bit pixel-pair rank entries (`0..=63`).
pub const BCN_PAIR_TABLE_LEN: usize = 64;

/// Number of 2-bit colour quadrant rank entries (`0..=255`, used by `BC3`).
pub const BCN_QUAD_TABLE_LEN: usize = 256;

/// Size in bytes of the working ring buffer of prior reconstructed states.
const HISTORY_RING_LEN: usize = 256;

/// Endpoint-line position (`0..8`) to `BC4`/`BC5`/`BC3`-alpha 3-bit code.
pub const ALPHA_CODE: [u8; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

/// `BC4`/`BC5`/`BC3`-alpha 3-bit code to endpoint-line position (`0..8`).
pub const ALPHA_POSITION: [u8; 8] = [0, 7, 1, 2, 3, 4, 5, 6];

/// Endpoint-line position (`0..4`) to `BC1`/`BC3`-colour 2-bit code.
pub const COLOUR_CODE: [u8; 4] = [0, 2, 3, 1];

/// `BC1`/`BC3`-colour 2-bit code to endpoint-line position (`0..4`).
pub const COLOUR_POSITION: [u8; 4] = [0, 3, 1, 2];

/// Endpoint bit widths for `BC3`, `BC4`, and `BC5` (`0` = unused).
const BC3_EP_BITS: [u8; 8] = [8, 8, 5, 6, 5, 5, 6, 5];
const BC4_EP_BITS: [u8; 8] = [8, 8, 0, 0, 0, 0, 0, 0];
const BC5_EP_BITS: [u8; 8] = [8, 8, 8, 8, 0, 0, 0, 0];

/// Per-block prediction state (or pre-chunk dictionary entry) for `BC3`, `BC4`, and `BC5`.
///
/// - `BC4`: `ep[0..2]` = `(e0, e1)`, `ix[0..16]` = 3-bit positions in raster order.
/// - `BC5`: `ep[0..4]` = `(r0, r1, g0, g1)`, `ix[0..16]` = red, `ix[16..32]` = green positions.
/// - `BC3`: `ep[0..8]` = `(a0, a1, r0, g0, b0, r1, g1, b1)`, `ix[0..16]` = alpha 3-bit positions,
///   `ix[16..32]` = colour 2-bit positions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BcnState {
    /// Prediction-domain endpoint fields (alpha endpoints biased by `0x80`).
    pub ep: [u8; 8],
    /// Endpoint-line index positions (`0..8` for alpha/scalar, `0..4` for `BC3` colour).
    pub ix: [u8; 32],
}

/// Caller-supplied runtime tables for `BC3`, `BC4`, or `BC5` block reconstruction.
///
/// Optional (`None`) entries are permitted for partial tables and only fail with
/// [`BcPackError::MissingTables`] when a decoded block actually references them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BcnTables {
    mode: BcPackMode,
    pairs: [Option<[u8; 2]>; BCN_PAIR_TABLE_LEN],
    quads: [Option<[u8; 4]>; BCN_QUAD_TABLE_LEN],
    dictionary: Box<[Option<BcnState>; DICTIONARY_LEN]>,
}

struct ModeLayout {
    ep_bits: [u8; 8],
    ep_count: usize,
    alpha_ix: usize,
    colour_ix: usize,
    block_bytes: usize,
    lane_widths: [u8; BCN_LANE_COUNT],
}

fn layout_for(mode: BcPackMode) -> Result<ModeLayout, BcPackError> {
    match mode {
        BcPackMode::Bc3 => Ok(ModeLayout {
            ep_bits: BC3_EP_BITS,
            ep_count: 8,
            alpha_ix: 16,
            colour_ix: 16,
            block_bytes: 16,
            lane_widths: [4, 4, 8, 6, 6, 6, 6, 5, 6, 5, 8, 8],
        }),
        BcPackMode::Bc4 => Ok(ModeLayout {
            ep_bits: BC4_EP_BITS,
            ep_count: 2,
            alpha_ix: 16,
            colour_ix: 0,
            block_bytes: 8,
            lane_widths: [8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6],
        }),
        BcPackMode::Bc5 => Ok(ModeLayout {
            ep_bits: BC5_EP_BITS,
            ep_count: 4,
            alpha_ix: 32,
            colour_ix: 0,
            block_bytes: 16,
            lane_widths: [4, 4, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6],
        }),
        other => Err(BcPackError::UnsupportedMode(other.as_raw())),
    }
}

impl BcnTables {
    /// Validates and constructs runtime [`BcnTables`] for `Bc3`, `Bc4`, or `Bc5`.
    ///
    /// Rejects non-`BC3`/`BC4`/`BC5` modes, pair residuals `>= 8`, colour quadrant residuals `>= 4`,
    /// and dictionary fields exceeding the mode's bit widths.
    pub fn new(
        mode: BcPackMode,
        pairs: [Option<[u8; 2]>; BCN_PAIR_TABLE_LEN],
        quads: [Option<[u8; 4]>; BCN_QUAD_TABLE_LEN],
        dictionary: [Option<BcnState>; DICTIONARY_LEN],
    ) -> Result<Self, BcPackError> {
        let layout = layout_for(mode)?;

        for entry in pairs.iter().flatten() {
            if entry[0] >= 8 || entry[1] >= 8 {
                return Err(BcPackError::CorruptStream);
            }
        }
        if layout.colour_ix != 0 {
            for entry in quads.iter().flatten() {
                if entry.iter().any(|&v| v >= 4) {
                    return Err(BcPackError::CorruptStream);
                }
            }
        }
        for state in dictionary.iter().flatten() {
            for (k, &val) in state.ep.iter().enumerate() {
                let bits = layout.ep_bits[k];
                if bits == 0 {
                    if val != 0 {
                        return Err(BcPackError::CorruptStream);
                    }
                } else if u16::from(val) >= (1u16 << bits) {
                    return Err(BcPackError::CorruptStream);
                }
            }
            let total_ix = layout.alpha_ix + layout.colour_ix;
            for (p, &val) in state.ix.iter().enumerate() {
                let limit = if p < layout.alpha_ix {
                    8
                } else if p < total_ix {
                    4
                } else {
                    if val != 0 {
                        return Err(BcPackError::CorruptStream);
                    }
                    continue;
                };
                if val >= limit {
                    return Err(BcPackError::CorruptStream);
                }
            }
        }

        Ok(Self {
            mode,
            pairs,
            quads,
            dictionary: Box::new(dictionary),
        })
    }

    /// Returns the mode these tables target (`Bc3`, `Bc4`, or `Bc5`).
    pub const fn mode(&self) -> BcPackMode {
        self.mode
    }

    /// Returns the 64-entry 3-bit pixel-pair rank table.
    pub fn pairs(&self) -> &[Option<[u8; 2]>; BCN_PAIR_TABLE_LEN] {
        &self.pairs
    }

    /// Returns the 256-entry 2-bit colour quadrant rank table (`BC3`).
    pub fn quads(&self) -> &[Option<[u8; 4]>; BCN_QUAD_TABLE_LEN] {
        &self.quads
    }

    /// Returns the 255-entry pre-chunk dictionary.
    pub fn dictionary(&self) -> &[Option<BcnState>; DICTIONARY_LEN] {
        &self.dictionary
    }
}

/// Packs one alpha/scalar half-block (two biased endpoints and 16 3-bit positions) into 8 bytes.
#[inline]
pub fn pack_alpha(e0: u8, e1: u8, ix: &[u8; 16], out: &mut [u8; 8]) {
    let mut word = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8);
    for (p, &pos) in ix.iter().enumerate() {
        word |= u64::from(ALPHA_CODE[usize::from(pos & 7)]) << (16 + 3 * p);
    }
    *out = word.to_le_bytes();
}

/// Packs one RGB565 colour half-block (`[r0, g0, b0, r1, g1, b1]` and 16 2-bit positions) into
/// 8 bytes.
#[inline]
pub fn pack_colour(ep: &[u8; 6], ix: &[u8; 16], out: &mut [u8; 8]) {
    let c0 = (u16::from(ep[0]) << 11) | (u16::from(ep[1]) << 5) | u16::from(ep[2]);
    let c1 = (u16::from(ep[3]) << 11) | (u16::from(ep[4]) << 5) | u16::from(ep[5]);
    let mut selectors = 0u32;
    for (p, &pos) in ix.iter().enumerate() {
        selectors |= u32::from(COLOUR_CODE[usize::from(pos & 3)]) << (2 * p);
    }
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&selectors.to_le_bytes());
}

/// Packs a [`BcnState`] into its native 8-byte (`BC4`) or 16-byte (`BC3`, `BC5`) block encoding.
pub fn pack_bcn(mode: BcPackMode, state: &BcnState, out: &mut [u8]) -> Result<(), BcPackError> {
    let layout = layout_for(mode)?;
    validate_dst_len(layout.block_bytes, out.len())?;

    let alpha0: [u8; 16] = state.ix[0..16]
        .try_into()
        .map_err(|_| BcPackError::CorruptStream)?;
    let first: &mut [u8; 8] = (&mut out[0..8])
        .try_into()
        .map_err(|_| BcPackError::CorruptStream)?;
    pack_alpha(state.ep[0], state.ep[1], &alpha0, first);

    match mode {
        BcPackMode::Bc4 => Ok(()),
        BcPackMode::Bc5 => {
            let alpha1: [u8; 16] = state.ix[16..32]
                .try_into()
                .map_err(|_| BcPackError::CorruptStream)?;
            let second: &mut [u8; 8] = (&mut out[8..16])
                .try_into()
                .map_err(|_| BcPackError::CorruptStream)?;
            pack_alpha(state.ep[2], state.ep[3], &alpha1, second);
            Ok(())
        }
        BcPackMode::Bc3 => {
            let ep_col: [u8; 6] = state.ep[2..8]
                .try_into()
                .map_err(|_| BcPackError::CorruptStream)?;
            let col_ix: [u8; 16] = state.ix[16..32]
                .try_into()
                .map_err(|_| BcPackError::CorruptStream)?;
            let second: &mut [u8; 8] = (&mut out[8..16])
                .try_into()
                .map_err(|_| BcPackError::CorruptStream)?;
            pack_colour(&ep_col, &col_ix, second);
            Ok(())
        }
        other => Err(BcPackError::UnsupportedMode(other.as_raw())),
    }
}

/// Unpacks a native `BC3`, `BC4`, or `BC5` block back into its prediction-domain [`BcnState`].
pub fn unpack_bcn(mode: BcPackMode, block: &[u8]) -> Result<BcnState, BcPackError> {
    let layout = layout_for(mode)?;
    if block.len() != layout.block_bytes {
        return Err(BcPackError::OutputSizeMismatch {
            expected: layout.block_bytes,
            actual: block.len(),
        });
    }

    let mut state = BcnState::default();
    let unpack_alpha = |bytes: &[u8], ep: &mut [u8], ix: &mut [u8]| -> Result<(), BcPackError> {
        let arr: [u8; 8] = bytes[0..8]
            .try_into()
            .map_err(|_| BcPackError::CorruptStream)?;
        let word = u64::from_le_bytes(arr);
        ep[0] = bytes[0] ^ 0x80;
        ep[1] = bytes[1] ^ 0x80;
        for (p, dst) in ix.iter_mut().take(16).enumerate() {
            *dst = ALPHA_POSITION[((word >> (16 + 3 * p)) & 7) as usize];
        }
        Ok(())
    };

    unpack_alpha(&block[0..8], &mut state.ep[0..2], &mut state.ix[0..16])?;
    match mode {
        BcPackMode::Bc4 => {}
        BcPackMode::Bc5 => {
            unpack_alpha(&block[8..16], &mut state.ep[2..4], &mut state.ix[16..32])?;
        }
        BcPackMode::Bc3 => {
            let c0 = u16::from_le_bytes([block[8], block[9]]);
            let c1 = u16::from_le_bytes([block[10], block[11]]);
            let sel = u32::from_le_bytes([block[12], block[13], block[14], block[15]]);
            state.ep[2] = (c0 >> 11) as u8;
            state.ep[3] = ((c0 >> 5) & 0x3F) as u8;
            state.ep[4] = (c0 & 0x1F) as u8;
            state.ep[5] = (c1 >> 11) as u8;
            state.ep[6] = ((c1 >> 5) & 0x3F) as u8;
            state.ep[7] = (c1 & 0x1F) as u8;
            for p in 0..16 {
                state.ix[16 + p] = COLOUR_POSITION[((sel >> (2 * p)) & 3) as usize];
            }
        }
        other => return Err(BcPackError::UnsupportedMode(other.as_raw())),
    }
    Ok(state)
}

fn decode_record(
    mode: BcPackMode,
    layout: &ModeLayout,
    all: &[Vec<u8>],
    block_idx: usize,
    tables: &BcnTables,
) -> Result<(usize, usize, BcnState), BcPackError> {
    let mut st = BcnState::default();
    let mut lookup_pair = |base: usize, pair_idx: usize, sym: u8| -> Result<(), BcPackError> {
        let pair = tables.pairs[usize::from(sym) & 63].ok_or(BcPackError::MissingTables)?;
        st.ix[base + 2 * pair_idx] = pair[0];
        st.ix[base + 2 * pair_idx + 1] = pair[1];
        Ok(())
    };

    match mode {
        BcPackMode::Bc4 => {
            let (ep_ref, ix_ref) = resolve_references(all[0][block_idx], all[1][block_idx]);
            st.ep[0] = residual_mod_pow2(all[2][block_idx], 8);
            st.ep[1] = residual_mod_pow2(all[3][block_idx], 8);
            for k in 0..8 {
                lookup_pair(0, k, all[4 + k][block_idx])?;
            }
            Ok((ep_ref, ix_ref, st))
        }
        BcPackMode::Bc5 => {
            let at = 2 * block_idx;
            let d = interleave_nibbles(all[0][at], all[0][at + 1]);
            let x = interleave_nibbles(all[1][at], all[1][at + 1]);
            let (ep_ref, ix_ref) = resolve_references(d, x);
            for c in 0..2 {
                st.ep[2 * c] = residual_mod_pow2(all[2 + c][at], 8);
                st.ep[2 * c + 1] = residual_mod_pow2(all[2 + c][at + 1], 8);
                for l in 0..4 {
                    let lane = &all[4 + 4 * c + l];
                    lookup_pair(16 * c, 2 * l, lane[at])?;
                    lookup_pair(16 * c, 2 * l + 1, lane[at + 1])?;
                }
            }
            Ok((ep_ref, ix_ref, st))
        }
        BcPackMode::Bc3 => {
            let at = 2 * block_idx;
            let d = interleave_nibbles(all[0][at], all[0][at + 1]);
            let x = interleave_nibbles(all[1][at], all[1][at + 1]);
            let (ep_ref, ix_ref) = resolve_references(d, x);
            st.ep[0] = residual_mod_pow2(all[2][at], 8);
            st.ep[1] = residual_mod_pow2(all[2][at + 1], 8);
            for l in 0..4 {
                let lane = &all[3 + l];
                lookup_pair(0, 2 * l, lane[at])?;
                lookup_pair(0, 2 * l + 1, lane[at + 1])?;
            }
            for c in 0..3 {
                let lane = &all[7 + c];
                st.ep[2 + c] = residual_mod_pow2(lane[at], u32::from(layout.ep_bits[2 + c]));
                st.ep[5 + c] = residual_mod_pow2(lane[at + 1], u32::from(layout.ep_bits[5 + c]));
            }
            let syms = [all[10][at], all[10][at + 1], all[11][at], all[11][at + 1]];
            const QUAD_OFFSETS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
            for (q, sym) in syms.into_iter().enumerate() {
                let quad = tables.quads[usize::from(sym)].ok_or(BcPackError::MissingTables)?;
                let ox = (q & 1) * 2;
                let oy = (q >> 1) * 2;
                for (k, (dx, dy)) in QUAD_OFFSETS.into_iter().enumerate() {
                    let p = 16 + 4 * (oy + dy) + ox + dx;
                    st.ix[p] = quad[k];
                }
            }
            Ok((ep_ref, ix_ref, st))
        }
        other => Err(BcPackError::UnsupportedMode(other.as_raw())),
    }
}

/// Reconstructs `BC3`, `BC4`, or `BC5` blocks from decoded 12-lane symbols and runtime [`BcnTables`]
/// into `dst`.
///
/// Validates lane counts, symbol widths, referenced rank/dictionary entries, and exact `dst.len()`
/// before mutating `dst`, so error returns leave `dst` untouched.
pub fn reconstruct_bcn(
    mode: BcPackMode,
    lanes: &DecodedLanes,
    tables: &BcnTables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    if tables.mode != mode {
        return Err(BcPackError::MissingTables);
    }
    let layout = layout_for(mode)?;
    let num_blocks = match mode {
        BcPackMode::Bc4 => {
            if lanes.lane_count() != BCN_LANE_COUNT {
                return Err(BcPackError::InvalidHeader);
            }
            let units = lanes.unit_count();
            if units == 0 {
                return Err(BcPackError::InvalidHeader);
            }
            units
        }
        BcPackMode::Bc3 | BcPackMode::Bc5 => validate_paired_lanes(lanes, BCN_LANE_COUNT)?,
        other => return Err(BcPackError::UnsupportedMode(other.as_raw())),
    };

    let expected_bytes = num_blocks
        .checked_mul(layout.block_bytes)
        .ok_or(BcPackError::CorruptStream)?;
    validate_dst_len(expected_bytes, dst.len())?;

    let all = lanes.lanes();
    for (idx, &width) in layout.lane_widths.iter().enumerate() {
        validate_lane_width(&all[idx], width)?;
    }

    // Pre-validation pass: ensure every referenced pair, quadrant, and dictionary slot is present
    // before writing a single byte to `dst`.
    let mut records = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        let (ep_ref, ix_ref, st) = decode_record(mode, &layout, all, i, tables)?;
        let es = resolve_source(i, ep_ref).ok_or(BcPackError::CorruptStream)?;
        let xs = resolve_source(i, ix_ref).ok_or(BcPackError::CorruptStream)?;
        if let RefSource::Dictionary(slot) = es
            && tables.dictionary[slot].is_none()
        {
            return Err(BcPackError::MissingTables);
        }
        if let RefSource::Dictionary(slot) = xs
            && tables.dictionary[slot].is_none()
        {
            return Err(BcPackError::MissingTables);
        }
        records.push((es, xs, st));
    }

    let zero = BcnState::default();
    let mut ring = [BcnState::default(); HISTORY_RING_LEN];
    let mut ep_masks = [0u8; 8];
    for (k, mask) in ep_masks.iter_mut().take(layout.ep_count).enumerate() {
        *mask = ((1u16 << layout.ep_bits[k]) - 1) as u8;
    }
    let total_ix = layout.alpha_ix + layout.colour_ix;

    for (i, (es, xs, mut st)) in records.into_iter().enumerate() {
        let ep_pred = match es {
            RefSource::Zero => &zero,
            RefSource::Block(j) => &ring[j & 0xFF],
            RefSource::Dictionary(slot) => tables.dictionary[slot]
                .as_ref()
                .ok_or(BcPackError::MissingTables)?,
        };
        let ix_pred = match xs {
            RefSource::Zero => &zero,
            RefSource::Block(j) => &ring[j & 0xFF],
            RefSource::Dictionary(slot) => tables.dictionary[slot]
                .as_ref()
                .ok_or(BcPackError::MissingTables)?,
        };

        for (k, &mask) in ep_masks.iter().take(layout.ep_count).enumerate() {
            st.ep[k] = st.ep[k].wrapping_add(ep_pred.ep[k]) & mask;
        }
        for p in 0..total_ix {
            let mask = if p < layout.alpha_ix { 7 } else { 3 };
            st.ix[p] = st.ix[p].wrapping_add(ix_pred.ix[p]) & mask;
        }

        let start = i * layout.block_bytes;
        pack_bcn(mode, &st, &mut dst[start..start + layout.block_bytes])?;
        ring[i & 0xFF] = st;
    }

    Ok(())
}

/// Reconstructs `BC3` blocks from decoded 12-lane symbols and runtime [`BcnTables`] into `dst`.
pub fn reconstruct_bc3(
    lanes: &DecodedLanes,
    tables: &BcnTables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    reconstruct_bcn(BcPackMode::Bc3, lanes, tables, dst)
}

/// Reconstructs `BC4` blocks from decoded 12-lane symbols and runtime [`BcnTables`] into `dst`.
pub fn reconstruct_bc4(
    lanes: &DecodedLanes,
    tables: &BcnTables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    reconstruct_bcn(BcPackMode::Bc4, lanes, tables, dst)
}

/// Reconstructs `BC5` blocks from decoded 12-lane symbols and runtime [`BcnTables`] into `dst`.
pub fn reconstruct_bc5(
    lanes: &DecodedLanes,
    tables: &BcnTables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    reconstruct_bcn(BcPackMode::Bc5, lanes, tables, dst)
}
