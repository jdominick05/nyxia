//! Clean-room `BC7` block reconstruction from decoded 16-lane BCPack symbols.
//!
//! Covers all 8 documented `BC7` modes (`0..=7`), partitions, channel rotations, `index_selection`,
//! shared/per-endpoint p-bits, and anchor-bit omission. Block layouts and anchor tables follow
//! Microsoft's public Direct3D 11 `BC7` format specification; BCPack lane ownership and top-aligned
//! endpoint/index prediction states follow section 8 of the public MIT/Apache-2.0
//! `Ahmet-Dedeler/bcpack-rs` specification (`docs/BCPACK_SPEC.md` and `docs/findings/bc345-bc7.md`
//! @ `95da8ca0e27cba836b1d87df919f654d7476692a`).
//!
//! No learned or proprietary constant tables are shipped in this repository; callers supply
//! [`Bc7Tables`] at runtime.

use super::common::{
    DICTIONARY_LEN, RefSource, deinterleave_nibbles, interleave_nibbles, residual_mod_pow2,
    resolve_references, resolve_source, validate_dst_len, validate_lane_width,
    validate_paired_lanes,
};
use super::lanes::DecodedLanes;
use super::{BC7_LANE_WIDTHS, BcPackError};

/// Number of decoded entropy lanes for `BC7`.
pub const BC7_LANE_COUNT: usize = 16;

/// Output size in bytes of one reconstructed `BC7` block.
pub const BC7_BLOCK_BYTES: usize = 16;

/// Number of possible 9-bit lane-15 control code slots (`0..=511`).
pub const BC7_CONTROL_TABLE_LEN: usize = 512;

/// Number of subsets per `BC7` mode (`0..=7`).
pub const BC7_SUBSETS: [u8; 8] = [3, 2, 3, 2, 1, 1, 1, 2];

/// Endpoint channel bit widths `(R, G, B, A)` per `BC7` mode, excluding p-bits.
pub const BC7_CHANNEL_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];

/// Index bit widths `(set0, set1)` per `BC7` mode.
pub const BC7_INDEX_BITS: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

/// Partition bit count per `BC7` mode.
pub const BC7_PARTITION_BITS: [u8; 8] = [4, 6, 6, 6, 0, 0, 0, 6];

/// Second-subset anchor pixel for two-subset `BC7` partitions (`0..64`).
pub const BC7_ANCHOR_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

/// Second-subset anchor pixel for three-subset `BC7` partitions (`0..64`).
pub const BC7_ANCHOR_3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];

/// Third-subset anchor pixel for three-subset `BC7` partitions (`0..64`).
pub const BC7_ANCHOR_3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Lane assignments for the four rows of each `BC7` index set.
const INDEX_LANES: [[usize; 4]; 2] = [[11, 12, 13, 14], [6, 7, 8, 10]];

/// Decoded `BC7` block header parameters selected by a lane-15 control code.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Bc7Control {
    /// `BC7` block mode (`0..=7`).
    pub mode: u8,
    /// Partition index within the mode's partition bit width.
    pub partition: u8,
    /// Channel rotation (`0..=3` for modes `4`/`5`, `0` otherwise).
    pub rotation: u8,
    /// Index-set selection bit (`0..=1` for mode `4`, `0` otherwise).
    pub index_selection: u8,
}

impl Bc7Control {
    /// Validates that all header fields satisfy the `BC7` specification for `self.mode`.
    pub const fn validate(self) -> Result<(), BcPackError> {
        if self.mode > 7 {
            return Err(BcPackError::CorruptStream);
        }
        let part_bits = BC7_PARTITION_BITS[self.mode as usize];
        if (self.partition >> part_bits) != 0 {
            return Err(BcPackError::CorruptStream);
        }
        let max_rot = if self.mode == 4 || self.mode == 5 {
            3
        } else {
            0
        };
        if self.rotation > max_rot {
            return Err(BcPackError::CorruptStream);
        }
        let max_sel = if self.mode == 4 { 1 } else { 0 };
        if self.index_selection > max_sel {
            return Err(BcPackError::CorruptStream);
        }
        Ok(())
    }

    /// Returns the number of subsets for this mode (`1`, `2`, or `3`), or `0` if `mode > 7`.
    #[inline]
    pub const fn subsets(self) -> usize {
        if self.mode > 7 {
            return 0;
        }
        BC7_SUBSETS[self.mode as usize] as usize
    }

    /// Returns `true` if this mode encodes p-bits (`0`, `1`, `3`, `6`, `7`).
    #[inline]
    pub const fn has_pbits(self) -> bool {
        matches!(self.mode, 0 | 1 | 3 | 6 | 7)
    }

    /// Prediction-domain bit widths `(R, G, B, A)`: p-bits widen red by 1 bit, and rotation swaps
    /// alpha with the rotated channel.
    ///
    /// Returns `[0; 4]` if `mode > 7` or `rotation > 3`.
    #[inline]
    pub fn precision(self) -> [u8; 4] {
        if self.mode > 7 || self.rotation > 3 {
            return [0; 4];
        }
        let mut prec = BC7_CHANNEL_BITS[usize::from(self.mode)];
        if self.rotation != 0 {
            prec.swap(3, usize::from(self.rotation - 1));
        } else if self.has_pbits() {
            prec[0] += 1;
        }
        prec
    }

    /// Returns the index bit widths `(set0, set1)` for this mode, or `[0; 2]` if `mode > 7`.
    #[inline]
    pub const fn index_bits(self) -> [u8; 2] {
        if self.mode > 7 {
            return [0; 2];
        }
        BC7_INDEX_BITS[self.mode as usize]
    }

    /// Returns a 16-bit mask of anchor pixel indices for this mode and partition, or `0` if
    /// `mode > 7`.
    #[inline]
    pub const fn anchors(self) -> u16 {
        if self.mode > 7 {
            return 0;
        }
        let part = (self.partition & 63) as usize;
        match self.subsets() {
            2 => 1 | (1 << BC7_ANCHOR_2[part]),
            3 => 1 | (1 << BC7_ANCHOR_3A[part]) | (1 << BC7_ANCHOR_3B[part]),
            _ => 1,
        }
    }
}

/// Prediction-domain state for one `BC7` block (or pre-chunk dictionary entry).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bc7State {
    /// Number of active subsets (`1..=3`).
    pub subsets: u8,
    /// Per subset: `[R0, R1, G0, G1, B0, B1, A0, A1]` as 8-bit values aligned to the top bit.
    pub ep: [[u8; 8]; 3],
    /// Two 16-pixel index sets as 4-bit values aligned to the top bit.
    pub ix: [[u8; 16]; 2],
}

/// Caller-supplied runtime tables for `BC7` block reconstruction.
///
/// Contains a 512-entry lane-15 control-code lookup table and a 255-entry pre-chunk dictionary.
/// `None` entries are allowed and only fail with [`BcPackError::MissingTables`] if referenced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bc7Tables {
    controls: Box<[Option<Bc7Control>; BC7_CONTROL_TABLE_LEN]>,
    dictionary: Box<[Option<Bc7State>; DICTIONARY_LEN]>,
}

impl Bc7Tables {
    /// Validates and constructs runtime [`Bc7Tables`].
    ///
    /// Rejects invalid [`Bc7Control`] headers and dictionary entries with `subsets` outside
    /// `1..=3` or index values `>= 16`.
    pub fn new(
        controls: [Option<Bc7Control>; BC7_CONTROL_TABLE_LEN],
        dictionary: [Option<Bc7State>; DICTIONARY_LEN],
    ) -> Result<Self, BcPackError> {
        for ctrl in controls.iter().flatten() {
            ctrl.validate()?;
        }
        for state in dictionary.iter().flatten() {
            if !(1..=3).contains(&state.subsets) {
                return Err(BcPackError::CorruptStream);
            }
            if state.ix.iter().flatten().any(|&v| v >= 16) {
                return Err(BcPackError::CorruptStream);
            }
        }
        Ok(Self {
            controls: Box::new(controls),
            dictionary: Box::new(dictionary),
        })
    }

    /// Returns the 512-entry lane-15 control-code lookup slice.
    pub fn controls(&self) -> &[Option<Bc7Control>; BC7_CONTROL_TABLE_LEN] {
        &self.controls
    }

    /// Returns the 255-entry pre-chunk dictionary slice.
    pub fn dictionary(&self) -> &[Option<Bc7State>; DICTIONARY_LEN] {
        &self.dictionary
    }
}

/// Combines lane-15 symbols `(e, o)` into a 9-bit `BC7` control-code table index.
#[inline]
pub const fn control_code(e: u8, o: u8) -> usize {
    (((o & 0x0F) as usize) << 5) | ((e & 0x1F) as usize)
}

#[inline]
const fn endpoint_lane(subsets: usize, row: usize, ch: usize) -> Option<usize> {
    match (row, ch) {
        (0, 3) | (1, 3) if subsets == 3 => None,
        (0, c) => Some(2 + c),
        (1, c) => Some(6 + c),
        (2, 0) => Some(10),
        (2, 1) if subsets == 3 => Some(5),
        (2, 2) if subsets == 3 => Some(9),
        _ => None,
    }
}

#[inline]
fn channel_order(rotation: u8) -> [usize; 4] {
    let mut order = [0, 1, 2, 3];
    if rotation != 0 {
        order.swap(3, usize::from(rotation - 1));
    }
    order
}

struct BitWriter {
    value: u128,
    pos: u32,
}

impl BitWriter {
    fn put(&mut self, bits: u32, count: u32) {
        if count > 0 && self.pos < 128 {
            let mask = if count == 32 {
                u32::MAX as u128
            } else {
                (1u128 << count) - 1
            };
            self.value |= (u128::from(bits) & mask) << self.pos;
        }
        self.pos += count;
    }
}

/// Packs a [`Bc7State`] into its standard 16-byte `BC7` block encoding.
pub fn pack_bc7(ctrl: Bc7Control, state: &Bc7State, out: &mut [u8; 16]) -> Result<(), BcPackError> {
    ctrl.validate()?;
    let mode = u32::from(ctrl.mode);
    let subsets = ctrl.subsets();
    let prec = ctrl.precision();

    let mut writer = BitWriter { value: 0, pos: 0 };
    writer.put(1u32 << mode, mode + 1);
    writer.put(
        u32::from(ctrl.partition),
        u32::from(BC7_PARTITION_BITS[usize::from(ctrl.mode)]),
    );
    if mode == 4 || mode == 5 {
        writer.put(u32::from(ctrl.rotation), 2);
    }
    if mode == 4 {
        writer.put(u32::from(ctrl.index_selection), 1);
    }

    let field = |row: usize, col: usize, p: u8| -> u32 { u32::from(state.ep[row][col] >> (8 - p)) };
    for ch in channel_order(ctrl.rotation) {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop_pbit = u32::from(ch == 0 && ctrl.has_pbits());
        for e in 0..(2 * subsets) {
            writer.put(
                field(e / 2, 2 * ch + (e % 2), p) >> drop_pbit,
                u32::from(p) - drop_pbit,
            );
        }
    }

    if mode == 1 {
        for row in 0..subsets {
            writer.put(field(row, 0, prec[0]) & 1, 1);
        }
    } else if ctrl.has_pbits() {
        for e in 0..(2 * subsets) {
            writer.put(field(e / 2, e % 2, prec[0]) & 1, 1);
        }
    }

    let anchors = ctrl.anchors();
    let idx_bits = ctrl.index_bits();
    let mut write_set = |set_idx: usize| {
        let b = u32::from(idx_bits[set_idx]);
        for (p, &ix) in state.ix[set_idx].iter().enumerate() {
            let count = b - u32::from((anchors >> p) & 1);
            writer.put(u32::from(ix >> (4 - b)), count);
        }
    };

    match mode {
        4 => {
            write_set(1);
            write_set(0);
        }
        5 => {
            write_set(0);
            write_set(1);
        }
        _ => write_set(0),
    }

    debug_assert_eq!(writer.pos, 128);
    *out = writer.value.to_le_bytes();
    Ok(())
}

/// Unpacks a standard 16-byte `BC7` block into `(Bc7Control, Bc7State)`.
///
/// Returns `None` for the reserved mode byte `0x00`. Anchor indices come back with their top bit
/// cleared, and mode 1 mirrors each subset's shared p-bit into both endpoints.
pub fn unpack_bc7(block: &[u8; 16]) -> Option<(Bc7Control, Bc7State)> {
    let raw_word = u128::from_le_bytes(*block);
    let mode = (raw_word as u8).trailing_zeros();
    if mode > 7 {
        return None;
    }

    let mut pos = mode + 1;
    let mut take = |count: u32| -> u32 {
        let value = if count == 0 {
            0
        } else {
            ((raw_word >> pos) & ((1u128 << count) - 1)) as u32
        };
        pos += count;
        value
    };

    let mut ctrl = Bc7Control {
        mode: mode as u8,
        ..Bc7Control::default()
    };
    ctrl.partition = take(u32::from(BC7_PARTITION_BITS[mode as usize])) as u8;
    if mode == 4 || mode == 5 {
        ctrl.rotation = take(2) as u8;
    }
    if mode == 4 {
        ctrl.index_selection = take(1) as u8;
    }

    let subsets = ctrl.subsets();
    let prec = ctrl.precision();
    let mut state = Bc7State {
        subsets: subsets as u8,
        ..Bc7State::default()
    };
    let mut raw = [[0u32; 8]; 3];

    for ch in channel_order(ctrl.rotation) {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop_pbit = u32::from(ch == 0 && ctrl.has_pbits());
        for e in 0..(2 * subsets) {
            raw[e / 2][2 * ch + (e % 2)] = take(u32::from(p) - drop_pbit) << drop_pbit;
        }
    }

    if mode == 1 {
        for row in raw.iter_mut().take(subsets) {
            let pbit = take(1);
            row[0] |= pbit;
            row[1] |= pbit;
        }
    } else if ctrl.has_pbits() {
        for e in 0..(2 * subsets) {
            raw[e / 2][e % 2] |= take(1);
        }
    }

    for (ep_row, raw_row) in state.ep.iter_mut().zip(raw).take(subsets) {
        for col in 0..8 {
            let p = prec[col / 2];
            if p != 0 {
                ep_row[col] = (raw_row[col] << (8 - p)) as u8;
            }
        }
    }

    let anchors = ctrl.anchors();
    let idx_bits = ctrl.index_bits();
    let mut read_set = |st: &mut Bc7State, set_idx: usize| {
        let b = u32::from(idx_bits[set_idx]);
        for (p, ix) in st.ix[set_idx].iter_mut().enumerate() {
            let count = b - u32::from((anchors >> p) & 1);
            *ix = (take(count) << (4 - b)) as u8;
        }
    };

    match mode {
        4 => {
            read_set(&mut state, 1);
            read_set(&mut state, 0);
        }
        5 => {
            read_set(&mut state, 0);
            read_set(&mut state, 1);
        }
        _ => read_set(&mut state, 0),
    }

    debug_assert_eq!(pos, 128);
    Some((ctrl, state))
}

/// Reconstructs `BC7` blocks from decoded 16-lane symbols and runtime [`Bc7Tables`] into `dst`.
///
/// Validates lane counts, symbol widths, lane-15 reserved bit `4`, control-code availability,
/// referenced dictionary slots, and exact `dst.len()` before mutating `dst`, so error returns
/// leave `dst` untouched.
pub fn reconstruct_bc7(
    lanes: &DecodedLanes,
    tables: &Bc7Tables,
    dst: &mut [u8],
) -> Result<(), BcPackError> {
    let num_blocks = validate_paired_lanes(lanes, BC7_LANE_COUNT)?;
    let expected_bytes = num_blocks
        .checked_mul(BC7_BLOCK_BYTES)
        .ok_or(BcPackError::CorruptStream)?;
    validate_dst_len(expected_bytes, dst.len())?;

    let all = lanes.lanes();
    for (idx, &width) in BC7_LANE_WIDTHS.iter().enumerate() {
        validate_lane_width(&all[idx], width)?;
    }

    // Pre-validation pass before touching `dst`.
    let mut records = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        let at = 2 * i;
        let ctl_e = all[15][at];
        let ctl_o = all[15][at + 1];
        if (ctl_o & 0x10) != 0 {
            return Err(BcPackError::CorruptStream);
        }
        let code = control_code(ctl_e, ctl_o);
        let ctrl = tables.controls[code].ok_or(BcPackError::MissingTables)?;

        let d = interleave_nibbles(all[0][at], all[0][at + 1]);
        let x = interleave_nibbles(all[1][at], all[1][at + 1]);
        let (ep_ref, ix_ref) = resolve_references(d, x);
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
        records.push((ctrl, es, xs));
    }

    let zero = Bc7State::default();
    let mut ring = [Bc7State::default(); 256];

    for (i, (ctrl, es, xs)) in records.into_iter().enumerate() {
        let at = 2 * i;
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

        let subsets = ctrl.subsets();
        let prec = ctrl.precision();
        let common = subsets.min(usize::from(ep_pred.subsets));
        let mut state = Bc7State {
            subsets: subsets as u8,
            ..Bc7State::default()
        };

        for (ch, &p) in prec.iter().enumerate() {
            if p == 0 {
                continue;
            }
            let shift = 8 - p;
            let mask = (0xFFu16 >> shift) as u8;
            for (row, ep_row) in state.ep.iter_mut().enumerate().take(subsets) {
                let from_row = if row < common { row } else { 0 };
                let lane = endpoint_lane(subsets, row, ch);
                for e in 0..2 {
                    let col = 2 * ch + e;
                    let res = match lane {
                        Some(l) => residual_mod_pow2(all[l][at + e], u32::from(p)),
                        None => 0,
                    };
                    let base = ep_pred.ep[from_row][col] >> shift;
                    ep_row[col] = (base.wrapping_add(res) & mask) << shift;
                }
            }
        }

        let idx_bits = ctrl.index_bits();
        for (set_idx, &b) in idx_bits.iter().enumerate() {
            if b == 0 {
                continue;
            }
            let shift = 4 - b;
            let mask = 0x0Fu8 >> shift;
            for (row, &lane) in INDEX_LANES[set_idx].iter().enumerate() {
                for half in 0..2 {
                    let (even, odd) = deinterleave_nibbles(all[lane][at + half]);
                    let pair = if row < 3 { [odd, even] } else { [even, odd] };
                    for (h, sym) in pair.into_iter().enumerate() {
                        let p = 4 * row + 2 * half + h;
                        let res = residual_mod_pow2(sym, u32::from(b));
                        let base = ix_pred.ix[set_idx][p] >> shift;
                        state.ix[set_idx][p] = (base.wrapping_add(res) & mask) << shift;
                    }
                }
            }
        }

        let mut block = [0u8; 16];
        pack_bc7(ctrl, &state, &mut block)?;
        let start = i * BC7_BLOCK_BYTES;
        dst[start..start + BC7_BLOCK_BYTES].copy_from_slice(&block);
        ring[i & 0xFF] = state;
    }

    Ok(())
}
