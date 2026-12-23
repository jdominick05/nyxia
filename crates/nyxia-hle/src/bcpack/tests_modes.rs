//! Known-answer, round-trip, validation, and malformed-input tests for `BC3`, `BC4`, `BC5`,
//! `BC6H`, and `BC7` block reconstruction in `nyxia_hle::bcpack`.

use super::bc1::Bc1Tables;
use super::bc6h::{
    BC6H_MODE_COUNT, BC6H_PARTITION_COUNT, Bc6hState, Bc6hTables, pack_bc6h, reconstruct_bc6h,
    validate_control,
};
use super::bc7::{
    BC7_CONTROL_TABLE_LEN, BC7_PARTITION_BITS, Bc7Control, Bc7State, Bc7Tables, control_code,
    pack_bc7, reconstruct_bc7, unpack_bc7,
};
use super::bcn::{
    ALPHA_CODE, BCN_PAIR_TABLE_LEN, BCN_QUAD_TABLE_LEN, BcnState, BcnTables, COLOUR_CODE,
    pack_alpha, pack_bcn, pack_colour, reconstruct_bc3, reconstruct_bc4, reconstruct_bc5,
    unpack_bcn,
};
use super::common::{DICTIONARY_LEN, deinterleave_nibbles, interleave_bytes, interleave_nibbles};
use super::lanes::DecodedLanes;
use super::tests::{SyntheticFragment, encode_lane_fragments, interleave_lanes};
use super::{
    BcPackError, BcPackMode, BcPackTables, decompress_bc3, decompress_bc4, decompress_bc5,
    decompress_bc6h, decompress_bc7, decompress_with_tables,
};

pub(crate) fn zig_u8(delta: i32, bits: u32) -> u8 {
    let modulus = 1i32 << bits;
    let mut d = delta.rem_euclid(modulus);
    if d >= modulus / 2 {
        d -= modulus;
    }
    if d < 0 {
        (-2 * d - 1) as u8
    } else {
        (2 * d) as u8
    }
}

fn zig_i32(delta: i32) -> u16 {
    if delta < 0 {
        (-2 * delta - 1) as u16
    } else {
        (2 * delta) as u16
    }
}

fn deinterleave_u16_bits(v: u16) -> (u8, u8) {
    let mut even = 0u8;
    let mut odd = 0u8;
    for k in 0..8 {
        even |= (((v >> (2 * k)) & 1) as u8) << k;
        odd |= (((v >> (2 * k + 1)) & 1) as u8) << k;
    }
    (even, odd)
}

fn ref_codes(ep_dist: usize, ix_dist: usize) -> (u8, u8) {
    (zig_u8(ep_dist as i32 - ix_dist as i32, 8), ix_dist as u8)
}

pub(crate) fn encode_chunk_from_lanes(mode: BcPackMode, lane_data: &[Vec<u8>]) -> Vec<u8> {
    let params = mode.codec_params().expect("valid mode params");
    let units = lane_data[0].len();
    let lane_streams: Vec<Vec<u8>> = lane_data
        .iter()
        .zip(params.widths().iter())
        .map(|(syms, &w)| {
            encode_lane_fragments(w, &[SyntheticFragment::flushed(1, 0, syms.clone())])
        })
        .collect();
    interleave_lanes(&params, &lane_streams, units)
}

pub(crate) fn synthetic_pair_table() -> [Option<[u8; 2]>; BCN_PAIR_TABLE_LEN] {
    std::array::from_fn(|s| Some([(s & 7) as u8, ((s >> 3) & 7) as u8]))
}

pub(crate) fn synthetic_quad_table() -> [Option<[u8; 4]>; BCN_QUAD_TABLE_LEN] {
    std::array::from_fn(|s| {
        Some([
            (s & 3) as u8,
            ((s >> 2) & 3) as u8,
            ((s >> 4) & 3) as u8,
            ((s >> 6) & 3) as u8,
        ])
    })
}

pub(crate) fn synthetic_bc4_dict() -> [Option<BcnState>; DICTIONARY_LEN] {
    let mut dict = [None; DICTIONARY_LEN];
    let mut s0 = BcnState::default();
    s0.ep[0] = 200; // stored = 200 ^ 0x80 = 72
    s0.ep[1] = 10; // stored = 10 ^ 0x80 = 138
    for (p, slot) in s0.ix.iter_mut().enumerate().take(16) {
        *slot = (p % 8) as u8;
    }
    dict[0] = Some(s0);

    let mut s254 = BcnState::default();
    s254.ep[0] = 0x12;
    s254.ep[1] = 0xFE;
    s254.ix[0..16].fill(7);
    dict[254] = Some(s254);
    dict
}

pub(crate) fn synthetic_bc5_dict() -> [Option<BcnState>; DICTIONARY_LEN] {
    let mut dict = [None; DICTIONARY_LEN];
    let mut s0 = BcnState::default();
    s0.ep[0..4].copy_from_slice(&[12, 34, 56, 78]);
    for (p, slot) in s0.ix.iter_mut().enumerate() {
        *slot = ((p * 3 + 1) % 8) as u8;
    }
    dict[0] = Some(s0);
    dict
}

pub(crate) fn synthetic_bc3_dict() -> [Option<BcnState>; DICTIONARY_LEN] {
    let mut dict = [None; DICTIONARY_LEN];
    let mut s0 = BcnState {
        ep: [100, 150, 5, 20, 10, 25, 40, 30],
        ..BcnState::default()
    };
    for p in 0..16 {
        s0.ix[p] = (p % 8) as u8;
        s0.ix[16 + p] = (p % 4) as u8;
    }
    dict[0] = Some(s0);
    dict
}

pub(crate) fn synthetic_bc7_controls() -> [Option<Bc7Control>; BC7_CONTROL_TABLE_LEN] {
    let mut table = [None; BC7_CONTROL_TABLE_LEN];
    let mut slot = 0usize;
    for mode in 0..8u8 {
        let parts = 1u8 << BC7_PARTITION_BITS[usize::from(mode)];
        let rots = if mode == 4 || mode == 5 { 4 } else { 1 };
        let sels = if mode == 4 { 2 } else { 1 };
        for partition in 0..parts {
            for rotation in 0..rots {
                for index_selection in 0..sels {
                    table[slot] = Some(Bc7Control {
                        mode,
                        partition,
                        rotation,
                        index_selection,
                    });
                    slot += 1;
                }
            }
        }
    }
    assert_eq!(slot, 285);
    table
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// ---------------------------------------------------------------------------
// Independent known-answer vectors for BC4, BC5, and BC3
// ---------------------------------------------------------------------------

#[test]
fn bc4_known_answer_bias_dictionary_and_ring_wrap() {
    let tables = BcnTables::new(
        BcPackMode::Bc4,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        synthetic_bc4_dict(),
    )
    .unwrap();

    // Block 0: neutral prediction (dist = 0, 0).
    //   e0 delta = +1 -> state 1 -> stored 1 ^ 0x80 = 0x81
    //   e1 delta = -1 -> state 255 -> stored 255 ^ 0x80 = 0x7F
    //   pair k has positions [k, (7-k)] -> codes [ALPHA_CODE[k], ALPHA_CODE[7-k]]
    let mut expected0 = [0u8; 8];
    let mut expected0_ix = [0u8; 16];
    for k in 0..8 {
        expected0_ix[2 * k] = k as u8;
        expected0_ix[2 * k + 1] = (7 - k) as u8;
    }
    pack_alpha(1, 255, &expected0_ix, &mut expected0);
    assert_eq!(expected0[0], 0x81);
    assert_eq!(expected0[1], 0x7F);
    // Spot-check first two 3-bit codes directly from ALPHA_CODE = [0,2,3,4,5,6,7,1].
    let word0 = u64::from_le_bytes(expected0);
    assert_eq!((word0 >> 16) & 7, u64::from(ALPHA_CODE[0]));
    assert_eq!((word0 >> 19) & 7, u64::from(ALPHA_CODE[7]));

    // Block 1: ep_ref = 2 -> dict[2 - 1 - 1 = 0], ix_ref = 1 -> block 0.
    //   e0 = (200 + 2) & 255 = 202 (stored 0x4A)
    //   e1 = (10 - 3) & 255 = 7 (stored 0x87)
    //   all index residuals = 0 -> exact copy of block 0's positions!
    let mut expected1 = [0u8; 8];
    pack_alpha(202, 7, &expected0_ix, &mut expected1);
    assert_eq!(expected1[0], 202 ^ 0x80);
    assert_eq!(expected1[1], 7 ^ 0x80);

    // Block 2..256: zero deltas copying block 0 via dist = i (or dist = 255 for wrap at 257).
    let num_blocks = 258usize;
    let mut lanes = vec![vec![0u8; num_blocks]; 12];
    // Block 0:
    lanes[2][0] = zig_u8(1, 8);
    lanes[3][0] = zig_u8(-1, 8);
    for k in 0..8 {
        lanes[4 + k][0] = (k | ((7 - k) << 3)) as u8;
    }
    // Block 1:
    let (d1, x1) = ref_codes(2, 1);
    lanes[0][1] = d1;
    lanes[1][1] = x1;
    lanes[2][1] = zig_u8(2, 8);
    lanes[3][1] = zig_u8(-3, 8);
    // Block 257: dist = 255 -> block 2 (Wait: 257 - 255 = 2, let's make block 2 distinct and verify!)
    lanes[2][2] = zig_u8(0x55, 8);
    lanes[3][2] = zig_u8(0x33, 8);
    for k in 0..8 {
        lanes[4 + k][2] = (3 | (4 << 3)) as u8;
    }
    let (d257, x257) = ref_codes(255, 255);
    lanes[0][257] = d257;
    lanes[1][257] = x257;

    let mut expected2 = [0u8; 8];
    pack_alpha(
        0x55,
        0x33,
        &[3, 4].repeat(8).try_into().unwrap(),
        &mut expected2,
    );

    let chunk = encode_chunk_from_lanes(BcPackMode::Bc4, &lanes);
    let mut out = vec![0u8; num_blocks * 8];
    let written = decompress_bc4(&chunk, &mut out, &tables).unwrap();
    assert_eq!(written, num_blocks * 8);
    assert_eq!(&out[0..8], &expected0);
    assert_eq!(&out[8..16], &expected1);
    assert_eq!(&out[16..24], &expected2);
    assert_eq!(&out[257 * 8..258 * 8], &expected2);

    // Unpack/pack invertibility check.
    let st = unpack_bcn(BcPackMode::Bc4, &expected0).unwrap();
    let mut repacked = [0u8; 8];
    pack_bcn(BcPackMode::Bc4, &st, &mut repacked).unwrap();
    assert_eq!(repacked, expected0);
}

#[test]
fn bc5_known_answer_interleaved_refs_and_dual_channels() {
    let tables = BcnTables::new(
        BcPackMode::Bc5,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        synthetic_bc5_dict(),
    )
    .unwrap();

    let mut lanes = vec![vec![0u8; 4]; 12]; // 2 blocks (2 coding units/block)
    // Block 0: ep_ref = 1 (dict[0]), ix_ref = 0 (neutral zero)
    let (d0, x0) = ref_codes(1, 0);
    let (d0e, d0o) = deinterleave_nibbles(d0);
    let (x0e, x0o) = deinterleave_nibbles(x0);
    lanes[0][0] = d0e;
    lanes[0][1] = d0o;
    lanes[1][0] = x0e;
    lanes[1][1] = x0o;
    // Red endpoints: dict[0] has [12, 34]; apply deltas (+10, -4) -> [22, 30]
    lanes[2][0] = zig_u8(10, 8);
    lanes[2][1] = zig_u8(-4, 8);
    // Green endpoints: dict[0] has [56, 78]; apply deltas (-6, +2) -> [50, 80]
    lanes[3][0] = zig_u8(-6, 8);
    lanes[3][1] = zig_u8(2, 8);
    // Red pairs: all pixels = 2; Green pairs: all pixels = 5
    for l in 0..4 {
        lanes[4 + l][0] = 2 | (2 << 3);
        lanes[4 + l][1] = 2 | (2 << 3);
        lanes[8 + l][0] = 5 | (5 << 3);
        lanes[8 + l][1] = 5 | (5 << 3);
    }

    // Block 1: copy both endpoints and indices from block 0 (ep_ref = 1, ix_ref = 1)
    let (d1, x1) = ref_codes(1, 1);
    let (d1e, d1o) = deinterleave_nibbles(d1);
    let (x1e, x1o) = deinterleave_nibbles(x1);
    lanes[0][2] = d1e;
    lanes[0][3] = d1o;
    lanes[1][2] = x1e;
    lanes[1][3] = x1o;
    // Plus red e0 delta +1 -> 23; green pixel 0 delta +1 -> 6
    lanes[2][2] = zig_u8(1, 8);
    lanes[8][2] = 1; // pair [1, 0]

    let mut expected0 = [0u8; 16];
    let mut expected1 = [0u8; 16];
    let r_ix = [2u8; 16];
    let mut g_ix = [5u8; 16];
    pack_alpha(22, 30, &r_ix, (&mut expected0[0..8]).try_into().unwrap());
    pack_alpha(50, 80, &g_ix, (&mut expected0[8..16]).try_into().unwrap());
    g_ix[0] = 6;
    pack_alpha(23, 30, &r_ix, (&mut expected1[0..8]).try_into().unwrap());
    pack_alpha(50, 80, &g_ix, (&mut expected1[8..16]).try_into().unwrap());

    let chunk = encode_chunk_from_lanes(BcPackMode::Bc5, &lanes);
    let mut out = [0u8; 32];
    let written = decompress_with_tables(
        BcPackMode::Bc5,
        &chunk,
        &mut out,
        &BcPackTables::Bc5(&tables),
    )
    .unwrap();
    assert_eq!(written, 32);
    assert_eq!(&out[0..16], &expected0);
    assert_eq!(&out[16..32], &expected1);
    assert_eq!(
        unpack_bcn(BcPackMode::Bc5, &expected1).unwrap().ep[0..4],
        [23, 30, 50, 80]
    );
}

#[test]
fn bc3_known_answer_alpha_colour_and_quadrant_placement() {
    let tables = BcnTables::new(
        BcPackMode::Bc3,
        synthetic_pair_table(),
        synthetic_quad_table(),
        synthetic_bc3_dict(),
    )
    .unwrap();

    // Single block referencing dict[0] for endpoints and neutral zero for indices.
    let mut lanes = vec![vec![0u8; 2]; 12];
    let (d0, x0) = ref_codes(1, 0);
    let (d0e, d0o) = deinterleave_nibbles(d0);
    let (x0e, x0o) = deinterleave_nibbles(x0);
    lanes[0][0] = d0e;
    lanes[0][1] = d0o;
    lanes[1][0] = x0e;
    lanes[1][1] = x0o;
    // Alpha deltas (+5, -2) from dict[0] [100, 150] -> [105, 148]
    lanes[2][0] = zig_u8(5, 8);
    lanes[2][1] = zig_u8(-2, 8);
    // Alpha pairs: lane 3..7 -> pixels 0..16 get position (p % 8)
    for l in 0..4 {
        let p0 = 4 * l;
        lanes[3 + l][0] = ((p0 % 8) | (((p0 + 1) % 8) << 3)) as u8;
        lanes[3 + l][1] = (((p0 + 2) % 8) | (((p0 + 3) % 8) << 3)) as u8;
    }
    // Colour deltas from dict[0] RGB565 ([5, 20, 10], [25, 40, 30]):
    // R: (+1, -1) -> [6, 24]; G: (-2, +3) -> [18, 43]; B: (+0, +2 -> wrap 0) -> [10, 0]
    lanes[7][0] = zig_u8(1, 5);
    lanes[7][1] = zig_u8(-1, 5);
    lanes[8][0] = zig_u8(-2, 6);
    lanes[8][1] = zig_u8(3, 6);
    lanes[9][0] = zig_u8(0, 5);
    lanes[9][1] = zig_u8(2, 5);
    // Distinct 2x2 quadrants: TL=[0,1,2,3], TR=[1,2,3,0], BL=[2,3,0,1], BR=[3,0,1,2]
    let pack_q = |q: [u8; 4]| q[0] | (q[1] << 2) | (q[2] << 4) | (q[3] << 6);
    lanes[10][0] = pack_q([0, 1, 2, 3]);
    lanes[10][1] = pack_q([1, 2, 3, 0]);
    lanes[11][0] = pack_q([2, 3, 0, 1]);
    lanes[11][1] = pack_q([3, 0, 1, 2]);

    let expected_alpha_ix: [u8; 16] = std::array::from_fn(|p| (p % 8) as u8);
    // Expected row-major 4x4 colour positions from those 4 quadrants:
    let expected_col_ix: [u8; 16] = [
        0, 1, 1, 2, // row 0: TL(0,1) TR(1,2)
        2, 3, 3, 0, // row 1: TL(2,3) TR(3,0)
        2, 3, 3, 0, // row 2: BL(2,3) BR(3,0)
        0, 1, 1, 2, // row 3: BL(0,1) BR(1,2)
    ];
    let mut expected = [0u8; 16];
    pack_alpha(
        105,
        148,
        &expected_alpha_ix,
        (&mut expected[0..8]).try_into().unwrap(),
    );
    pack_colour(
        &[6, 18, 10, 24, 43, 0],
        &expected_col_ix,
        (&mut expected[8..16]).try_into().unwrap(),
    );
    // Verify raw 2-bit selector for pixel (0,0) = 0 -> COLOUR_CODE[0]=0, pixel (1,0) = 1 -> COLOUR_CODE[1]=2.
    let sel = u32::from_le_bytes(expected[12..16].try_into().unwrap());
    assert_eq!(sel & 3, u32::from(COLOUR_CODE[0]));
    assert_eq!((sel >> 2) & 3, u32::from(COLOUR_CODE[1]));

    let chunk = encode_chunk_from_lanes(BcPackMode::Bc3, &lanes);
    let mut out = [0u8; 16];
    let written = decompress_bc3(&chunk, &mut out, &tables).unwrap();
    assert_eq!(written, 16);
    assert_eq!(out, expected);
    assert_eq!(
        unpack_bcn(BcPackMode::Bc3, &out).unwrap().ep,
        [105, 148, 6, 18, 10, 24, 43, 0]
    );
}

// ---------------------------------------------------------------------------
// BC6H known-answer vectors, all 14 modes, and synthetic rANS round-trip
// ---------------------------------------------------------------------------

#[test]
fn bc6h_all_14_modes_pack_and_control_validation() {
    let state = Bc6hState {
        endpoints: [
            [0x8000, 0x4000, 0xC000, 0x2000],
            [0x0000, 0xFFFF, 0x5555, 0xAAAA],
            [0x1234, 0x5678, 0x9ABC, 0xDEF0],
        ],
        indices: [-8, -6, -4, -2, 0, 2, 4, 6, -8, -6, -4, -2, 0, 2, 4, 6],
    };

    const EXPECTED_PREFIX: [u8; BC6H_MODE_COUNT] =
        [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15];
    for mode in 0..BC6H_MODE_COUNT as u8 {
        let parts = if mode < 10 {
            BC6H_PARTITION_COUNT as u8
        } else {
            1
        };
        for part in 0..parts {
            let block = pack_bc6h(mode, part, &state).unwrap();
            let prefix_mask = if mode < 2 { 0x03 } else { 0x1F };
            assert_eq!(block[0] & prefix_mask, EXPECTED_PREFIX[usize::from(mode)]);
        }
    }

    assert_eq!(validate_control(14, 0), Err(BcPackError::CorruptStream));
    assert_eq!(validate_control(0, 32), Err(BcPackError::CorruptStream));
    assert_eq!(validate_control(10, 1), Err(BcPackError::CorruptStream));
    assert_eq!(validate_control(13, 5), Err(BcPackError::CorruptStream));
}

#[test]
fn bc6h_known_answer_emitted_domain_presets_and_row_swap() {
    let mut ep_presets = [None; DICTIONARY_LEN];
    let mut ix_presets = [None; DICTIONARY_LEN];
    // Preset 0 (virtual block -1)
    ep_presets[0] = Some([
        [0x8000, 0x4000, 0x0000, 0x0000],
        [0x8000, 0x8000, 0x0000, 0x0000],
        [0x8000, 0xC000, 0x0000, 0x0000],
    ]);
    let mut preset_ix = [0i16; 16];
    preset_ix[0] = -4;
    preset_ix[12] = 3; // row 3 (no swap!)
    ix_presets[0] = Some(preset_ix);
    let tables = Bc6hTables::new(ep_presets, ix_presets).unwrap();

    // Block 0: mode 10 (1-region, 10-bit endpoints, 4-bit indices), neutral refs (0, 0).
    //   delta e0 = (+1, -1, +2) -> shifted by 6: [0x0040, 0xFFC0, 0x0080]
    //   delta e1 = (+3, 0, -2)  -> shifted by 6: [0x00C0, 0x0000, 0xFF80]
    //   row[2] = row[0], row[3] = row[1] for mode >= 10.
    //   Verify row 0 (y < 3, swapped: odd=left, even=right) vs row 3 (y == 3, even=left, odd=right).
    let mut lanes = vec![vec![0u8; 4]; 16]; // 2 blocks
    // Block 0 control: mode 10, part 0
    lanes[15][0] = 10;
    lanes[15][1] = 0;

    let set_ep0 = |lanes: &mut [Vec<u8>], at: usize, c: usize, delta: i32| {
        let (e, o) = deinterleave_u16_bits(zig_i32(delta));
        lanes[2 + c][at] = e;
        lanes[2 + c][at + 1] = o;
    };
    let set_ep1 = |lanes: &mut [Vec<u8>], at: usize, c: usize, delta: i32| {
        let (e, o) = deinterleave_u16_bits(zig_i32(delta));
        lanes[5 + c][at] = e;
        lanes[5 + c][at + 1] = o;
    };
    set_ep0(&mut lanes, 0, 0, 1);
    set_ep0(&mut lanes, 0, 1, -1);
    set_ep0(&mut lanes, 0, 2, 2);
    set_ep1(&mut lanes, 0, 0, 3);
    set_ep1(&mut lanes, 0, 1, 0);
    set_ep1(&mut lanes, 0, 2, -2);

    // Row 0, half 0 (pixels 0, 1): swapped -> left=odd, right=even.
    //   pixel 0 delta = +1 (code 2), pixel 1 delta = -2 (code 3)
    lanes[11][0] = interleave_nibbles(zig_u8(-2, 4), zig_u8(1, 4));
    // Row 3, half 0 (pixels 12, 13): NOT swapped -> left=even, right=odd.
    //   pixel 12 delta = +1 (code 2), pixel 13 delta = -2 (code 3)
    lanes[14][0] = interleave_nibbles(zig_u8(1, 4), zig_u8(-2, 4));

    let expected0_state = Bc6hState {
        endpoints: [
            [0x0040, 0x00C0, 0x0040, 0x00C0],
            [0xFFC0, 0x0000, 0xFFC0, 0x0000],
            [0x0080, 0xFF80, 0x0080, 0xFF80],
        ],
        indices: [1, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -2, 0, 0],
    };
    // Independent byte-level known-answer vectors derived directly from Microsoft's public
    // D3D11 BC6H bit layout specification (mode 10: 5-bit prefix 0b00011 + 6x10-bit endpoints +
    // 1x3-bit anchor + 15x4-bit indices; mode 0: 2-bit prefix 0b00 + split high bits + endpoints +
    // 5-bit partition + 2x2-bit anchors + 14x3-bit indices).
    const EXPECTED0_D3D11: [u8; 16] = [
        0x23, 0xC0, 0xFF, 0x04, 0x1C, 0x10, 0x40, 0xFF, 0x62, 0x88, 0x88, 0x88, 0x88, 0x88, 0x69,
        0x88,
    ];
    let expected0 = pack_bc6h(10, 0, &expected0_state).unwrap();
    assert_eq!(expected0, EXPECTED0_D3D11);

    // Block 1: mode 0 (2-region, part 5), ep_ref = 2 -> ep_presets[0], ix_ref = 2 -> ix_presets[0].
    let (d1, x1) = ref_codes(2, 2);
    let (d1e, d1o) = deinterleave_nibbles(d1);
    let (x1e, x1o) = deinterleave_nibbles(x1);
    lanes[0][2] = d1e;
    lanes[0][3] = d1o;
    lanes[1][2] = x1e;
    lanes[1][3] = x1o;
    // control = 0 | (5 << 5) = 160 -> E=0, O=5
    lanes[15][2] = 0;
    lanes[15][3] = 5;
    // No deltas: mode 0 shifts (sh0 = 6, sh1 = 11); 3-bit indices truncate preset_ix >> 1!
    let expected1_state = Bc6hState {
        endpoints: [
            [0x8000, 0x4000, 0x0000, 0x0000],
            [0x8000, 0x8000, 0x0000, 0x0000],
            [0x8000, 0xC000, 0x0000, 0x0000],
        ],
        // -4 >> 1 = -2 -> << 1 = -4; 3 >> 1 = 1 -> << 1 = 2.
        indices: [-4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0],
    };
    const EXPECTED1_D3D11: [u8; 16] = [
        0x1C, 0x00, 0x00, 0x00, 0xC0, 0x01, 0x00, 0x04, 0x20, 0xA8, 0x48, 0x92, 0x24, 0x49, 0xB2,
        0x24,
    ];
    let expected1 = pack_bc6h(0, 5, &expected1_state).unwrap();
    assert_eq!(expected1, EXPECTED1_D3D11);

    let chunk = encode_chunk_from_lanes(BcPackMode::Bc6h, &lanes);
    let mut out = [0u8; 32];
    let written = decompress_bc6h(&chunk, &mut out, &tables).unwrap();
    assert_eq!(written, 32);
    assert_eq!(&out[0..16], &EXPECTED0_D3D11);
    assert_eq!(&out[16..32], &EXPECTED1_D3D11);

    // Confirm interleave_bytes helper bit placement.
    assert_eq!(interleave_bytes(0xFF, 0x00), 0x5555);
    assert_eq!(interleave_bytes(0x00, 0xFF), 0xAAAA);
    assert_eq!(interleave_bytes(0x55, 0xAA), 0x9999);
}

// ---------------------------------------------------------------------------
// BC7 pack/unpack across all 8 modes, known-answer vectors, and rANS round-trip
// ---------------------------------------------------------------------------

#[test]
fn bc7_all_8_modes_pack_unpack_roundtrip() {
    for mode in 0..8u8 {
        let parts = if mode == 0 {
            [0u8, 7, 15]
        } else if matches!(mode, 1 | 2 | 3 | 7) {
            [0, 17, 63]
        } else {
            [0, 0, 0]
        };
        let rots: &[u8] = if mode == 4 || mode == 5 {
            &[0, 1, 2, 3]
        } else {
            &[0]
        };
        let sels: &[u8] = if mode == 4 { &[0, 1] } else { &[0] };

        for part in parts {
            for &rot in rots {
                for &sel in sels {
                    let ctrl = Bc7Control {
                        mode,
                        partition: part,
                        rotation: rot,
                        index_selection: sel,
                    };
                    let prec = ctrl.precision();
                    let subsets = ctrl.subsets();
                    let mut st = Bc7State {
                        subsets: subsets as u8,
                        ..Bc7State::default()
                    };
                    for (row, ep_row) in st.ep.iter_mut().enumerate().take(subsets) {
                        for ch in 0..4 {
                            let p = prec[ch];
                            if p == 0 {
                                continue;
                            }
                            let mask = (0xFFu16 >> (8 - p)) as u8;
                            ep_row[2 * ch] = (((row * 17 + ch * 11 + 5) as u8) & mask) << (8 - p);
                            ep_row[2 * ch + 1] =
                                (((row * 23 + ch * 7 + 13) as u8) & mask) << (8 - p);
                        }
                        if mode == 1 {
                            // Mode 1 shares one p-bit per subset.
                            let shared = ep_row[0] & (1 << (8 - prec[0]));
                            ep_row[1] = (ep_row[1] & !(1 << (8 - prec[0]))) | shared;
                        }
                    }
                    let anchors = ctrl.anchors();
                    let idx_bits = ctrl.index_bits();
                    for s in 0..2 {
                        let b = idx_bits[s];
                        if b == 0 {
                            continue;
                        }
                        for (p, ix_slot) in st.ix[s].iter_mut().enumerate() {
                            let eff_b = if ((anchors >> p) & 1) != 0 { b - 1 } else { b };
                            let mask = (1u8 << eff_b) - 1;
                            *ix_slot = (((p * 3 + s * 5 + 1) as u8) & mask) << (4 - b);
                        }
                    }

                    let mut block = [0u8; 16];
                    pack_bc7(ctrl, &st, &mut block).unwrap();
                    let (u_ctrl, u_st) = unpack_bc7(&block).unwrap();
                    assert_eq!(u_ctrl, ctrl);
                    assert_eq!(u_st, st);
                }
            }
        }
    }

    assert!(unpack_bc7(&[0u8; 16]).is_none());
}

#[test]
fn bc7_known_answer_subset_fallback_and_mode4_rotation() {
    let controls = synthetic_bc7_controls();
    let mode0_code = controls
        .iter()
        .position(|c| {
            *c == Some(Bc7Control {
                mode: 0,
                partition: 3,
                rotation: 0,
                index_selection: 0,
            })
        })
        .unwrap();
    let mode4_code = controls
        .iter()
        .position(|c| {
            *c == Some(Bc7Control {
                mode: 4,
                partition: 0,
                rotation: 1,
                index_selection: 1,
            })
        })
        .unwrap();

    // Dictionary slot 0: single-subset state (tests fallback of rows 1 & 2 to row 0!).
    let mut dict = [None; DICTIONARY_LEN];
    let mut d0 = Bc7State {
        subsets: 1,
        ..Bc7State::default()
    };
    d0.ep[0] = [0x80, 0x40, 0x20, 0x60, 0xA0, 0xC0, 0xE0, 0x10];
    d0.ix[0].fill(0x8); // top bit = 1
    dict[0] = Some(d0);
    let tables = Bc7Tables::new(controls, dict).unwrap();

    let mut lanes = vec![vec![0u8; 4]; 16]; // 2 blocks
    // Block 0: mode 0 (3 subsets, p = [5, 4, 4, 0]), ep_ref = 1 -> dict[0], ix_ref = 0.
    lanes[15][0] = (mode0_code & 0x1F) as u8;
    lanes[15][1] = ((mode0_code >> 5) & 0x0F) as u8;
    let (d0r, x0r) = ref_codes(1, 0);
    lanes[0][0] = deinterleave_nibbles(d0r).0;
    lanes[0][1] = deinterleave_nibbles(d0r).1;
    lanes[1][0] = deinterleave_nibbles(x0r).0;
    lanes[1][1] = deinterleave_nibbles(x0r).1;
    // Apply +1 delta on subset 2 G (lane 5) and B (lane 9) endpoints!
    lanes[5][0] = zig_u8(1, 4);
    lanes[9][0] = zig_u8(1, 4);
    // Row 0, pixel 0 (left=odd) delta +1; row 3, pixel 12 (left=even) delta +2
    lanes[11][0] = interleave_nibbles(0, zig_u8(1, 3));
    lanes[14][0] = interleave_nibbles(zig_u8(2, 3), 0);

    // Every subset falls back to dict[0].ep[0], masked to mode 0 precision [5,4,4,0].
    let mut expected0_state = Bc7State {
        subsets: 3,
        ep: [[0x80, 0x40, 0x20, 0x60, 0xA0, 0xC0, 0x00, 0x00]; 3],
        ..Bc7State::default()
    };
    expected0_state.ep[2][2] = 0x30; // G0 + 1 step at 4-bit precision (step = 0x10)
    expected0_state.ep[2][4] = 0xB0; // B0 + 1 step at 4-bit precision (step = 0x10)
    expected0_state.ix[0][0] = 0x2; // 1 << (4 - 3)
    expected0_state.ix[0][12] = 0x4; // 2 << (4 - 3)
    let mut expected0 = [0u8; 16];
    pack_bc7(
        Bc7Control {
            mode: 0,
            partition: 3,
            rotation: 0,
            index_selection: 0,
        },
        &expected0_state,
        &mut expected0,
    )
    .unwrap();

    // Block 1: mode 4 (rotation = 1 -> prec [6,5,5,5], index_selection = 1), neutral refs.
    lanes[15][2] = (mode4_code & 0x1F) as u8;
    lanes[15][3] = ((mode4_code >> 5) & 0x0F) as u8;
    lanes[2][2] = zig_u8(3, 6); // R0 = 3 << 2 = 12
    lanes[5][2] = zig_u8(2, 5); // A0 = 2 << 3 = 16
    // Second index set row 0 is lane 6!
    lanes[6][2] = interleave_nibbles(0, zig_u8(3, 2)); // pixel 0 of set 1 = 3 << 2 = 12

    let mut expected1_state = Bc7State {
        subsets: 1,
        ..Bc7State::default()
    };
    expected1_state.ep[0][0] = 12;
    expected1_state.ep[0][6] = 16;
    expected1_state.ix[1][0] = 12;
    let mut expected1 = [0u8; 16];
    pack_bc7(
        Bc7Control {
            mode: 4,
            partition: 0,
            rotation: 1,
            index_selection: 1,
        },
        &expected1_state,
        &mut expected1,
    )
    .unwrap();

    let chunk = encode_chunk_from_lanes(BcPackMode::Bc7, &lanes);
    let mut out = [0u8; 32];
    let written = decompress_bc7(&chunk, &mut out, &tables).unwrap();
    assert_eq!(written, 32);
    assert_eq!(&out[0..16], &expected0);
    assert_eq!(&out[16..32], &expected1);
}

// ---------------------------------------------------------------------------
// Output-size validation, fail-closed tables, invalid controls & fuzzing
// ---------------------------------------------------------------------------

#[test]
fn all_modes_validate_exact_dst_size_and_leave_dst_intact_on_error() {
    let bc3_tables = BcnTables::new(
        BcPackMode::Bc3,
        synthetic_pair_table(),
        synthetic_quad_table(),
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc4_tables = BcnTables::new(
        BcPackMode::Bc4,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc5_tables = BcnTables::new(
        BcPackMode::Bc5,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc6h_tables = Bc6hTables::empty();
    let bc7_tables = Bc7Tables::new(synthetic_bc7_controls(), [None; DICTIONARY_LEN]).unwrap();

    let modes = [
        (BcPackMode::Bc3, BcPackTables::Bc3(&bc3_tables), 12usize),
        (BcPackMode::Bc4, BcPackTables::Bc4(&bc4_tables), 12usize),
        (BcPackMode::Bc5, BcPackTables::Bc5(&bc5_tables), 12usize),
        (BcPackMode::Bc6h, BcPackTables::Bc6h(&bc6h_tables), 16usize),
        (BcPackMode::Bc7, BcPackTables::Bc7(&bc7_tables), 16usize),
    ];

    for (mode, tbls, lane_count) in modes {
        let bb = mode.block_bytes();
        let units = (2 * bb) / 8; // 2 valid blocks
        let lanes = vec![vec![0u8; units]; lane_count];
        let chunk = encode_chunk_from_lanes(mode, &lanes);

        // Empty src -> TruncatedInput
        let mut exact = vec![0xA5u8; 2 * bb];
        assert_eq!(
            decompress_with_tables(mode, &[], &mut exact, &tbls),
            Err(BcPackError::TruncatedInput)
        );
        assert!(exact.iter().all(|&b| b == 0xA5));

        // Zero dst -> OutputTooSmall
        assert_eq!(
            decompress_with_tables(mode, &chunk, &mut [], &tbls),
            Err(BcPackError::OutputTooSmall {
                expected: bb,
                actual: 0,
            })
        );

        // Unaligned dst -> OutputSizeMismatch
        let mut unaligned = vec![0xA5u8; bb + 3];
        assert_eq!(
            decompress_with_tables(mode, &chunk, &mut unaligned, &tbls),
            Err(BcPackError::OutputSizeMismatch {
                expected: bb,
                actual: bb + 3,
            })
        );
        assert!(unaligned.iter().all(|&b| b == 0xA5));

        // Undersized block-multiple dst (1 block for a 2-block chunk) -> OutputTooSmall
        let mut small = vec![0xA5u8; bb];
        assert!(matches!(
            decompress_with_tables(mode, &chunk, &mut small, &tbls),
            Err(BcPackError::OutputTooSmall { .. })
        ));
        assert!(small.iter().all(|&b| b == 0xA5));

        // Oversized block-multiple dst (3 blocks for a 2-block chunk) -> OutputSizeMismatch
        let mut large = vec![0xA5u8; 3 * bb];
        assert_eq!(
            decompress_with_tables(mode, &chunk, &mut large, &tbls),
            Err(BcPackError::OutputSizeMismatch {
                expected: 2 * bb,
                actual: 3 * bb,
            })
        );
        assert!(large.iter().all(|&b| b == 0xA5));

        // Exact dst -> Ok
        assert_eq!(
            decompress_with_tables(mode, &chunk, &mut exact, &tbls),
            Ok(2 * bb)
        );
    }

    // Mode/table mismatch -> MissingTables; Bc2 -> UnsupportedMode(2)
    let bc1_tables = Bc1Tables::new([None; 255], std::array::from_fn(|i| i as u8)).unwrap();
    let mut dst = [0u8; 16];
    assert_eq!(
        decompress_with_tables(
            BcPackMode::Bc2,
            &[0x10, 0x00, 0x01],
            &mut dst,
            &BcPackTables::Bc7(&bc7_tables),
        ),
        Err(BcPackError::UnsupportedMode(2))
    );
    assert_eq!(
        decompress_with_tables(
            BcPackMode::Bc7,
            &[0x10, 0x00, 0x01],
            &mut dst,
            &BcPackTables::Bc1(&bc1_tables),
        ),
        Err(BcPackError::MissingTables)
    );
}

#[test]
fn missing_tables_and_invalid_controls_fail_atomically() {
    // BC3/BC4/BC5: missing pair/quad/dict entry leaves `dst` untouched.
    let empty_bc4 = BcnTables::new(
        BcPackMode::Bc4,
        [None; BCN_PAIR_TABLE_LEN],
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc4_lanes = DecodedLanes::new(vec![vec![0u8]; 12]).unwrap();
    let mut dst8 = [0xA5u8; 8];
    assert_eq!(
        reconstruct_bc4(&bc4_lanes, &empty_bc4, &mut dst8),
        Err(BcPackError::MissingTables)
    );
    assert_eq!(dst8, [0xA5u8; 8]);

    let empty_bc3 = BcnTables::new(
        BcPackMode::Bc3,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc3_lanes = DecodedLanes::new(vec![vec![0u8; 2]; 12]).unwrap();
    let mut dst16 = [0xA5u8; 16];
    assert_eq!(
        reconstruct_bc3(&bc3_lanes, &empty_bc3, &mut dst16),
        Err(BcPackError::MissingTables)
    );
    assert_eq!(dst16, [0xA5u8; 16]);

    // BC5 missing dict slot on block 1 (after valid block 0) must still leave `dst` untouched.
    let bc5_no_dict = BcnTables::new(
        BcPackMode::Bc5,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let mut bc5_data = vec![vec![0u8; 4]; 12];
    let (d, x) = ref_codes(2, 0); // slot 0 at block 1
    bc5_data[0][2] = deinterleave_nibbles(d).0;
    bc5_data[0][3] = deinterleave_nibbles(d).1;
    bc5_data[1][2] = deinterleave_nibbles(x).0;
    bc5_data[1][3] = deinterleave_nibbles(x).1;
    let bc5_lanes = DecodedLanes::new(bc5_data).unwrap();
    let mut dst32 = [0xA5u8; 32];
    assert_eq!(
        reconstruct_bc5(&bc5_lanes, &bc5_no_dict, &mut dst32),
        Err(BcPackError::MissingTables)
    );
    assert!(dst32.iter().all(|&b| b == 0xA5));

    // BC6H invalid mode/partition and missing preset leave `dst` untouched.
    let mut bc6h_bad_ctl = vec![vec![0u8; 2]; 16];
    bc6h_bad_ctl[15][0] = 14; // invalid mode 14
    assert_eq!(
        reconstruct_bc6h(
            &DecodedLanes::new(bc6h_bad_ctl).unwrap(),
            &Bc6hTables::empty(),
            &mut dst16,
        ),
        Err(BcPackError::CorruptStream)
    );
    assert_eq!(dst16, [0xA5u8; 16]);

    let mut bc6h_miss = vec![vec![0u8; 2]; 16];
    let (d, x) = ref_codes(1, 0);
    bc6h_miss[0][0] = deinterleave_nibbles(d).0;
    bc6h_miss[0][1] = deinterleave_nibbles(d).1;
    bc6h_miss[1][0] = deinterleave_nibbles(x).0;
    bc6h_miss[1][1] = deinterleave_nibbles(x).1;
    assert_eq!(
        reconstruct_bc6h(
            &DecodedLanes::new(bc6h_miss).unwrap(),
            &Bc6hTables::empty(),
            &mut dst16,
        ),
        Err(BcPackError::MissingTables)
    );
    assert_eq!(dst16, [0xA5u8; 16]);

    // BC7 reserved lane-15 bit 4 and missing control code.
    let bc7_empty = Bc7Tables::new([None; BC7_CONTROL_TABLE_LEN], [None; DICTIONARY_LEN]).unwrap();
    let mut bc7_reserved = vec![vec![0u8; 2]; 16];
    bc7_reserved[15][1] = 0x10;
    assert_eq!(
        reconstruct_bc7(
            &DecodedLanes::new(bc7_reserved).unwrap(),
            &bc7_empty,
            &mut dst16,
        ),
        Err(BcPackError::CorruptStream)
    );
    assert_eq!(dst16, [0xA5u8; 16]);

    let bc7_zero = vec![vec![0u8; 2]; 16];
    assert_eq!(
        reconstruct_bc7(
            &DecodedLanes::new(bc7_zero).unwrap(),
            &bc7_empty,
            &mut dst16,
        ),
        Err(BcPackError::MissingTables)
    );
    assert_eq!(dst16, [0xA5u8; 16]);

    // Table constructor validation.
    let mut bad_pairs = synthetic_pair_table();
    bad_pairs[0] = Some([8, 0]);
    assert_eq!(
        BcnTables::new(
            BcPackMode::Bc4,
            bad_pairs,
            [None; BCN_QUAD_TABLE_LEN],
            [None; DICTIONARY_LEN],
        ),
        Err(BcPackError::CorruptStream)
    );
    assert_eq!(
        BcnTables::new(
            BcPackMode::Bc7,
            synthetic_pair_table(),
            [None; BCN_QUAD_TABLE_LEN],
            [None; DICTIONARY_LEN],
        ),
        Err(BcPackError::UnsupportedMode(7))
    );
    let mut bad_bc6h_ix = [None; DICTIONARY_LEN];
    bad_bc6h_ix[0] = Some([8; 16]);
    assert_eq!(
        Bc6hTables::new([None; DICTIONARY_LEN], bad_bc6h_ix),
        Err(BcPackError::CorruptStream)
    );
    let mut bad_bc7_ctl = [None; BC7_CONTROL_TABLE_LEN];
    bad_bc7_ctl[0] = Some(Bc7Control {
        mode: 0,
        partition: 16, // mode 0 only has 4-bit partition
        rotation: 0,
        index_selection: 0,
    });
    assert_eq!(
        Bc7Tables::new(bad_bc7_ctl, [None; DICTIONARY_LEN]),
        Err(BcPackError::CorruptStream)
    );
    let mut bad_bc7_dict = [None; DICTIONARY_LEN];
    bad_bc7_dict[0] = Some(Bc7State {
        subsets: 0,
        ..Bc7State::default()
    });
    assert_eq!(
        Bc7Tables::new([None; BC7_CONTROL_TABLE_LEN], bad_bc7_dict),
        Err(BcPackError::CorruptStream)
    );

    // Invalid control_code masks cleanly to 9 bits.
    assert_eq!(control_code(0xFF, 0xFF), 511);

    // Unvalidated Bc7Control accessors fail closed without panicking.
    let bad_ctrl = Bc7Control {
        mode: 9,
        partition: 99,
        rotation: 9,
        index_selection: 9,
    };
    assert_eq!(bad_ctrl.validate(), Err(BcPackError::CorruptStream));
    assert_eq!(bad_ctrl.subsets(), 0);
    assert_eq!(bad_ctrl.precision(), [0; 4]);
    assert_eq!(bad_ctrl.index_bits(), [0; 2]);
    assert_eq!(bad_ctrl.anchors(), 0);
    let bad_rot = Bc7Control {
        mode: 4,
        partition: 0,
        rotation: 5,
        index_selection: 0,
    };
    assert_eq!(bad_rot.precision(), [0; 4]);
}

#[test]
fn all_new_modes_survive_randomized_malformed_inputs_without_panic() {
    let bc3_tables = BcnTables::new(
        BcPackMode::Bc3,
        synthetic_pair_table(),
        synthetic_quad_table(),
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc4_tables = BcnTables::new(
        BcPackMode::Bc4,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc5_tables = BcnTables::new(
        BcPackMode::Bc5,
        synthetic_pair_table(),
        [None; BCN_QUAD_TABLE_LEN],
        [None; DICTIONARY_LEN],
    )
    .unwrap();
    let bc6h_tables = Bc6hTables::empty();
    let bc7_tables = Bc7Tables::new(synthetic_bc7_controls(), [None; DICTIONARY_LEN]).unwrap();

    let mut rng = 0x5EED_6630_1234_5678u64;
    let mut dst8 = [0u8; 32];
    let mut dst16 = [0u8; 64];

    for _ in 0..150 {
        let len = (xorshift64(&mut rng) % 128) as usize;
        let data: Vec<u8> = (0..len)
            .map(|_| (xorshift64(&mut rng) & 0xFF) as u8)
            .collect();
        let _ = decompress_bc3(&data, &mut dst16, &bc3_tables);
        let _ = decompress_bc4(&data, &mut dst8, &bc4_tables);
        let _ = decompress_bc5(&data, &mut dst16, &bc5_tables);
        let _ = decompress_bc6h(&data, &mut dst16, &bc6h_tables);
        let _ = decompress_bc7(&data, &mut dst16, &bc7_tables);
    }
}
