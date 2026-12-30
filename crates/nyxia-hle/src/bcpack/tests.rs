//! Unit tests and independent known-answer verification for `nyxia_hle::bcpack`.

use super::bc1::{
    BC1_HISTORY_LEN, BC1_QUADRANT_TABLE_LEN, Bc1Tables, reconstruct_bc1, unfold_distance,
    zigzag_decode,
};
use super::lanes::{
    DecodedLanes, EXTENDED_RECORD_BASE_LEN, FragmentHeader, MAX_INITIAL_STATE_BYTES,
    MAX_READS_PER_ROUND, SHORT_RECORD_BASE_LEN, decode_lanes, decode_lanes_with_params,
};
use super::model::{self, MAX_WIDTH, MIN_WIDTH, NUM_MODELS, PROB_SCALE, RANS_LOWER_BOUND};
use super::{BcPackError, BcPackMode, CODING_UNIT_BYTES, CodecParams, decompress, decompress_bc1};

// ---------------------------------------------------------------------------
// Test-only clean-room synthetic rANS & multi-lane scheduler encoder
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(super) struct SyntheticFragment {
    q: u8,
    width_reduction: u8,
    flush: bool,
    trim_trailing_zeros: bool,
    symbols: Vec<u8>,
}

impl SyntheticFragment {
    pub(super) fn flushed(q: u8, width_reduction: u8, symbols: Vec<u8>) -> Self {
        Self {
            q,
            width_reduction,
            flush: true,
            trim_trailing_zeros: true,
            symbols,
        }
    }
}

fn encode_flushed_record_body(
    base_width: u8,
    q: u8,
    width_reduction: u8,
    symbols: &[u8],
    trim_trailing_zeros: bool,
) -> Vec<u8> {
    let eff_width = base_width - width_reduction;
    let tbl = model::table(eff_width, q).expect("valid test model");
    let mut x = RANS_LOWER_BOUND;
    let mut emitted = Vec::new();

    for &sym in symbols.iter().rev() {
        let (cum, freq) = tbl
            .symbol_range(sym)
            .expect("symbol within effective width");
        let max_x = PROB_SCALE * freq;
        while x >= max_x {
            emitted.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = (x / freq) * PROB_SCALE + (x % freq) + cum;
    }

    let mut body = Vec::with_capacity(4 + emitted.len());
    body.extend_from_slice(&x.to_be_bytes());
    body.extend(emitted.into_iter().rev());

    if trim_trailing_zeros {
        while body.len() > 1 && *body.last().unwrap() == 0 {
            body.pop();
        }
    }
    body
}

fn prepend_header(
    q: u8,
    flush: bool,
    width_reduction: u8,
    body: &[u8],
    force_extended: bool,
) -> Vec<u8> {
    let total = body.len();
    assert!((1..=65792).contains(&total));
    let extended = force_extended || total >= EXTENDED_RECORD_BASE_LEN;
    let mut mode = (q & 0x0F) | ((width_reduction & 0x03) << 6);
    if flush {
        mode |= 0x10;
    }
    if extended {
        mode |= 0x20;
    }
    let mut out = Vec::with_capacity(3 + total);
    out.push(mode);
    if extended {
        let enc = total - EXTENDED_RECORD_BASE_LEN;
        out.push((enc & 0xFF) as u8);
        out.push(((enc >> 8) & 0xFF) as u8);
    } else {
        out.push((total - SHORT_RECORD_BASE_LEN) as u8);
    }
    out.extend_from_slice(body);
    out
}

pub(super) fn encode_lane_fragments(base_width: u8, frags: &[SyntheticFragment]) -> Vec<u8> {
    let mut out = Vec::new();
    for frag in frags {
        assert!(
            frag.flush,
            "use encode_non_flushed_pair for flush=false tests"
        );
        let body = encode_flushed_record_body(
            base_width,
            frag.q,
            frag.width_reduction,
            &frag.symbols,
            frag.trim_trailing_zeros,
        );
        out.extend_from_slice(&prepend_header(
            frag.q,
            true,
            frag.width_reduction,
            &body,
            false,
        ));
    }
    out
}

/// Encodes a two-fragment lane where fragment 1 has `flush = false` (carrying state into
/// fragment 2, which has no initial state bytes and `flush = true`).
fn encode_non_flushed_pair(
    base_width: u8,
    frag1: (u8, u8, &[u8]),
    frag2: (u8, u8, &[u8]),
) -> Vec<u8> {
    let (q1, r1, syms1) = frag1;
    let (q2, r2, syms2) = frag2;
    let tbl1 = model::table(base_width - r1, q1).unwrap();
    let tbl2 = model::table(base_width - r2, q2).unwrap();

    // Encode fragment 2 backwards from L -> produces state `x2 >= L` and `emitted2`.
    let mut x = RANS_LOWER_BOUND;
    let mut emitted2 = Vec::new();
    for &sym in syms2.iter().rev() {
        let (cum, freq) = tbl2.symbol_range(sym).unwrap();
        let max_x = PROB_SCALE * freq;
        while x >= max_x {
            emitted2.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = (x / freq) * PROB_SCALE + (x % freq) + cum;
    }

    // Push 1 low byte of `x` onto fragment 2's payload so fragment 1 terminates with `x < L`.
    emitted2.push((x & 0xFF) as u8);
    x >>= 8;
    assert!(x < RANS_LOWER_BOUND);

    // Encode fragment 1 backwards starting from that carried state `x`.
    let mut emitted1 = Vec::new();
    for &sym in syms1.iter().rev() {
        let (cum, freq) = tbl1.symbol_range(sym).unwrap();
        let max_x = PROB_SCALE * freq;
        while x >= max_x {
            emitted1.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = (x / freq) * PROB_SCALE + (x % freq) + cum;
    }
    assert!(
        x >= RANS_LOWER_BOUND,
        "carried state too small for frag1 last symbol frequency"
    );

    let mut body1 = Vec::with_capacity(4 + emitted1.len());
    body1.extend_from_slice(&x.to_be_bytes());
    body1.extend(emitted1.into_iter().rev());

    let body2: Vec<u8> = emitted2.into_iter().rev().collect();

    let mut out = prepend_header(q1, false, r1, &body1, false);
    out.extend_from_slice(&prepend_header(q2, true, r2, &body2, false));
    out
}

/// Interleaves per-lane pre-encoded byte streams into one chunk byte stream using the
/// deterministic scheduler's exact read order.
pub(super) fn interleave_lanes(
    params: &CodecParams,
    lane_streams: &[Vec<u8>],
    target_units: usize,
) -> Vec<u8> {
    assert_eq!(params.lane_count(), lane_streams.len());

    #[derive(Clone, Copy)]
    enum Stage {
        Mode,
        LenLo {
            q: u8,
            flush: bool,
            ext: bool,
            w: u8,
        },
        LenHi {
            q: u8,
            flush: bool,
            w: u8,
            lo: u8,
        },
        InitState {
            q: u8,
            flush: bool,
            w: u8,
            total: usize,
            rem: usize,
            acc: u32,
        },
    }

    #[derive(Clone, Copy)]
    enum Phase {
        Header {
            stage: Stage,
            fresh_state: bool,
        },
        Run {
            tbl: &'static model::ProbabilityTable,
            flush: bool,
        },
        Done,
    }

    struct SimLane {
        base_w: u8,
        phase: Phase,
        buf: Option<u8>,
        budget: usize,
        x: u32,
        pending: bool,
        fresh: bool,
        emitted: usize,
        pos: usize,
    }

    let mut sim: Vec<SimLane> = params
        .widths()
        .iter()
        .map(|&w| SimLane {
            base_w: w,
            phase: Phase::Header {
                stage: Stage::Mode,
                fresh_state: true,
            },
            buf: None,
            budget: 0,
            x: 0,
            pending: false,
            fresh: false,
            emitted: 0,
            pos: 0,
        })
        .collect();

    let mut out = Vec::new();
    let mut completed = 0usize;
    let mut served = vec![false; sim.len()];
    let mut stalled = vec![false; sim.len()];

    loop {
        if sim.iter().all(|l| matches!(l.phase, Phase::Done)) {
            break;
        }
        served.fill(false);
        stalled.fill(false);
        let mut granted = 0usize;

        for (i, l) in sim.iter().enumerate() {
            let wants = match l.phase {
                Phase::Header { .. } => true,
                Phase::Run { .. } => {
                    l.buf.is_none() && l.budget > 0 && (l.x < RANS_LOWER_BOUND || !l.pending)
                }
                Phase::Done => false,
            };
            if wants {
                if granted < MAX_READS_PER_ROUND {
                    served[i] = true;
                    granted += 1;
                } else if matches!(l.phase, Phase::Run { .. }) {
                    stalled[i] = true;
                }
            }
        }

        for (i, l) in sim.iter_mut().enumerate() {
            if !served[i] {
                continue;
            }
            let b = lane_streams[i][l.pos];
            l.pos += 1;
            out.push(b);

            match l.phase {
                Phase::Header { stage, fresh_state } => match stage {
                    Stage::Mode => {
                        let q = b & 0x0F;
                        let flush = (b & 0x10) != 0;
                        let ext = (b & 0x20) != 0;
                        let w = l.base_w - ((b >> 6) & 0x03);
                        l.phase = Phase::Header {
                            stage: Stage::LenLo { q, flush, ext, w },
                            fresh_state,
                        };
                    }
                    Stage::LenLo { q, flush, ext, w } => {
                        if ext {
                            l.phase = Phase::Header {
                                stage: Stage::LenHi { q, flush, w, lo: b },
                                fresh_state,
                            };
                        } else {
                            let total = usize::from(b) + SHORT_RECORD_BASE_LEN;
                            if fresh_state {
                                l.phase = Phase::Header {
                                    stage: Stage::InitState {
                                        q,
                                        flush,
                                        w,
                                        total,
                                        rem: total.min(MAX_INITIAL_STATE_BYTES),
                                        acc: 0,
                                    },
                                    fresh_state: true,
                                };
                            } else {
                                l.budget = total;
                                l.phase = Phase::Run {
                                    tbl: model::table(w, q).unwrap(),
                                    flush,
                                };
                                l.fresh = true;
                            }
                        }
                    }
                    Stage::LenHi { q, flush, w, lo } => {
                        let total =
                            (usize::from(lo) | (usize::from(b) << 8)) + EXTENDED_RECORD_BASE_LEN;
                        if fresh_state {
                            l.phase = Phase::Header {
                                stage: Stage::InitState {
                                    q,
                                    flush,
                                    w,
                                    total,
                                    rem: total.min(MAX_INITIAL_STATE_BYTES),
                                    acc: 0,
                                },
                                fresh_state: true,
                            };
                        } else {
                            l.budget = total;
                            l.phase = Phase::Run {
                                tbl: model::table(w, q).unwrap(),
                                flush,
                            };
                            l.fresh = true;
                        }
                    }
                    Stage::InitState {
                        q,
                        flush,
                        w,
                        total,
                        rem,
                        acc,
                    } => {
                        let acc = (acc << 8) | u32::from(b);
                        if rem == 1 {
                            l.x = acc;
                            l.budget = total - total.min(MAX_INITIAL_STATE_BYTES);
                            l.phase = Phase::Run {
                                tbl: model::table(w, q).unwrap(),
                                flush,
                            };
                            l.fresh = true;
                        } else {
                            l.phase = Phase::Header {
                                stage: Stage::InitState {
                                    q,
                                    flush,
                                    w,
                                    total,
                                    rem: rem - 1,
                                    acc,
                                },
                                fresh_state: true,
                            };
                        }
                    }
                },
                Phase::Run { .. } => {
                    l.buf = Some(b);
                    l.budget -= 1;
                }
                Phase::Done => unreachable!(),
            }
        }

        for (i, l) in sim.iter_mut().enumerate() {
            let Phase::Run { tbl, flush } = l.phase else {
                continue;
            };
            if l.fresh {
                l.fresh = false;
                continue;
            }
            if l.x < RANS_LOWER_BOUND {
                if let Some(b) = l.buf.take() {
                    l.x = (l.x << 8) | u32::from(b);
                    continue;
                } else if l.budget == 0 {
                    if flush {
                        while l.x < RANS_LOWER_BOUND {
                            l.x <<= 8;
                        }
                    } else {
                        l.phase = if l.emitted == target_units {
                            Phase::Done
                        } else {
                            Phase::Header {
                                stage: Stage::Mode,
                                fresh_state: false,
                            }
                        };
                        continue;
                    }
                } else {
                    continue;
                }
            }

            let finish = |l: &mut SimLane| -> bool {
                if l.budget != 0 || l.buf.is_some() {
                    return false;
                }
                if flush {
                    if l.x == RANS_LOWER_BOUND {
                        l.phase = if l.emitted == target_units {
                            Phase::Done
                        } else {
                            Phase::Header {
                                stage: Stage::Mode,
                                fresh_state: true,
                            }
                        };
                        return true;
                    }
                } else if l.x <= RANS_LOWER_BOUND {
                    l.phase = if l.emitted == target_units {
                        Phase::Done
                    } else {
                        Phase::Header {
                            stage: Stage::Mode,
                            fresh_state: false,
                        }
                    };
                    return true;
                }
                false
            };

            if finish(l) {
                continue;
            }
            if l.pending || stalled[i] {
                continue;
            }

            let (_, next_x) = tbl.step_decode(l.x).unwrap();
            l.x = next_x;
            l.emitted += 1;
            l.pending = true;

            if l.x < RANS_LOWER_BOUND
                && let Some(b) = l.buf.take()
            {
                l.x = (l.x << 8) | u32::from(b);
            }
            if flush && l.budget == 0 && l.buf.is_none() && l.x < RANS_LOWER_BOUND {
                while l.x < RANS_LOWER_BOUND {
                    l.x <<= 8;
                }
            }
            let _ = finish(l);
        }

        if sim
            .iter()
            .all(|l| l.pending || (matches!(l.phase, Phase::Done) && l.emitted > completed))
        {
            for l in &mut sim {
                l.pending = false;
            }
            completed += 1;
        }
    }

    for (i, l) in sim.iter().enumerate() {
        assert_eq!(l.pos, lane_streams[i].len(), "lane {i} unconsumed bytes");
    }
    out
}

fn synthetic_bc1_tables(partial_missing: Option<usize>) -> Bc1Tables {
    let mut history = [None; BC1_HISTORY_LEN];
    for (k, slot) in history.iter_mut().enumerate() {
        if partial_missing == Some(k) {
            continue;
        }
        let r0 = ((k * 3 + 1) % 32) as u8;
        let g0 = ((k * 5 + 7) % 64) as u8;
        let b0 = ((k * 7 + 11) % 32) as u8;
        let r1 = ((k * 11 + 2) % 32) as u8;
        let g1 = ((k * 13 + 3) % 64) as u8;
        let b1 = ((k * 17 + 5) % 32) as u8;
        *slot = Some([r0, g0, b0, r1, g1, b1]);
    }
    // Simple deterministic bijection (XOR 0x5A) — zero proprietary constants.
    let mut quadrant_codes = [0u8; BC1_QUADRANT_TABLE_LEN];
    for (s, dst) in quadrant_codes.iter_mut().enumerate() {
        *dst = (s as u8) ^ 0x5A;
    }
    Bc1Tables::new(history, quadrant_codes).expect("valid synthetic BC1 tables")
}

// ---------------------------------------------------------------------------
// 1. Independent known-answer verification against silicon-rans & SPEC.md
// ---------------------------------------------------------------------------

#[test]
fn all_128_parametric_tables_sum_to_65536_and_match_silicon_rans_checksum() {
    // Independent 64-bit FNV-1a checksum computed directly from Microsoft's MIT
    // `microsoft/silicon-rans` (`mdu_minirans.v` @ `2f6827d8a4e6a78029c372f20d8b61f7cd408fc5`)
    // `base_table` and `freq_table` across all 128 tables (`width = 1..=8`, `q = 0..=15`).
    const EXPECTED_SILICON_RANS_FNV1A: u64 = 0x33ad_f31f_9a69_df68;

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix_u32 = |v: u32| {
        for b in v.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };

    for width in MIN_WIDTH..=MAX_WIDTH {
        let alphabet = 1usize << width;
        for q in 0..(NUM_MODELS as u8) {
            let tbl = model::table(width, q).expect("table exists");
            let cum = tbl.cumulative_frequencies();
            assert_eq!(cum.len(), alphabet + 1);
            assert_eq!(cum[0], 1, "FIN slot 0 reserved for (w={width}, q={q})");
            assert_eq!(
                cum[alphabet], PROB_SCALE,
                "CDF must total 65536 for (w={width}, q={q})"
            );
            for s in 0..alphabet {
                assert!(
                    cum[s + 1] > cum[s],
                    "every symbol must have freq >= 1 at (w={width}, q={q}, s={s})"
                );
                let (c0, f0) = tbl.symbol_range(s as u8).unwrap();
                assert_eq!(c0, cum[s]);
                assert_eq!(f0, cum[s + 1] - cum[s]);
            }

            // Verify bucket starts and frequencies sum cleanly and feed FNV-1a.
            mix_u32(u32::from(width));
            mix_u32(u32::from(q));
            let starts = tbl.bucket_starts();
            let freqs = tbl.bucket_freqs();
            assert_eq!(starts.len(), usize::from(width) + 2);
            assert_eq!(freqs.len(), usize::from(width) + 1);
            assert_eq!(starts[0], 1);
            assert_eq!(starts[usize::from(width) + 1], PROB_SCALE);

            for k in 0..=usize::from(width) {
                mix_u32(starts[k]);
                mix_u32(freqs[k]);
            }
        }
    }

    assert_eq!(
        hash, EXPECTED_SILICON_RANS_FNV1A,
        "generated 128 tables diverged from microsoft/silicon-rans reference"
    );
}

#[test]
fn independent_known_answer_table_spot_checks() {
    // Explicit bucket starts and per-symbol frequencies from `mdu_minirans.v` and `SPEC.md` §4.
    let cases: &[(u8, u8, &[u32], &[u32])] = &[
        (1, 1, &[1, 38761, 65536], &[38760, 26775]),
        (2, 5, &[1, 43800, 58720, 65536], &[43799, 14920, 3408]),
        (
            3,
            9,
            &[1, 54201, 63576, 65476, 65536],
            &[54200, 9375, 950, 15],
        ),
        (
            4,
            11,
            &[1, 56354, 64250, 65512, 65528, 65536],
            &[56353, 7896, 631, 4, 1],
        ),
        // SPEC.md §4 worked example: (q=12, w'=5) -> freqs 53290, 9957, 1104, 14, 1, 1.
        (
            5,
            12,
            &[1, 53291, 63248, 65456, 65512, 65520, 65536],
            &[53290, 9957, 1104, 14, 1, 1],
        ),
        (
            6,
            14,
            &[1, 65147, 65474, 65476, 65480, 65488, 65504, 65536],
            &[65146, 327, 1, 1, 1, 1, 1],
        ),
        (
            7,
            13,
            &[1, 37625, 53648, 63380, 65416, 65424, 65440, 65472, 65536],
            &[37624, 16023, 4866, 509, 1, 1, 1, 1],
        ),
        (
            8,
            12,
            &[
                1, 12397, 22448, 37208, 53288, 63248, 65312, 65344, 65408, 65536,
            ],
            &[12396, 10051, 7380, 4020, 1245, 129, 1, 1, 1],
        ),
        (
            8,
            0,
            &[1, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
            &[255, 256, 256, 256, 256, 256, 256, 256, 256],
        ),
        (
            8,
            15,
            &[
                1, 65281, 65282, 65284, 65288, 65296, 65312, 65344, 65408, 65536,
            ],
            &[65280, 1, 1, 1, 1, 1, 1, 1, 1],
        ),
    ];

    for &(w, q, exp_starts, exp_freqs) in cases {
        let tbl = model::table(w, q).unwrap();
        assert_eq!(tbl.bucket_starts(), exp_starts, "starts for (w={w}, q={q})");
        assert_eq!(tbl.bucket_freqs(), exp_freqs, "freqs for (w={w}, q={q})");
    }
}

#[test]
fn q0_fin_rule_hand_computed_known_answer_vector() {
    // Hand-computed directly from the rANS formula (NOT via the test encoder!):
    // For w' = 4, q = 0:
    //   slot 0 = FIN (freq 1)
    //   symbol 0 = [1, 4096), freq = 4095
    //   symbol v (1..15) = [v * 4096, (v + 1) * 4096), freq = 4096
    // Starting from encoder initial state L = 16_777_216 (0x0100_0000):
    //   Encode symbol 0:
    //     L / 4095 = 4097 (0x1001), L % 4095 = 1
    //     x1 = 4097 * 65536 + 1 + 1 = 0x1001_0002
    // Verify decoding [0x10, 0x01, 0x00, 0x02] returns symbol 0 and exact FIN state L!
    // (A buggy pure-uniform decoder using freq = 4096, cum[0] = 0 would produce 0x0100_1002 != L.)
    let hand_stream = [
        0x10u8, // mode: q=0, flush=1, extended=0, r=0
        0x03,   // len_lo=3 => total=4 bytes (state only, 0 payload)
        0x10, 0x01, 0x00, 0x02, // big-endian initial state 0x1001_0002
    ];
    let params = CodecParams::with_widths(&[4]).unwrap();
    let decoded = decode_lanes_with_params(&hand_stream, &params, CODING_UNIT_BYTES).unwrap();
    assert_eq!(decoded.lane_count(), 1);
    assert_eq!(decoded.unit_count(), 1);
    assert_eq!(decoded.lane(0).unwrap(), &[0]);

    // Also verify a hand-computed `(q = 12, w' = 5)` single-symbol vector for symbol 1:
    //   SPEC.md §4: symbol 1 has cum = 53291, freq = 9957.
    //   L / 9957 = 1684 (0x0694), L % 9957 = 9628
    //   x1 = 1684 * 65536 + 9628 + 53291 = 0x0694_F5C7
    //   Check: 9957 * 0x0694 + (0xF5C7 - 53291) = 9957 * 1684 + 9628 = 16_777_216 = L.
    let hand_q12 = [
        0x1Cu8, // mode: q=12, flush=1, extended=0, r=0
        0x03,   // total=4
        0x06, 0x94, 0xF5, 0xC7,
    ];
    let params5 = CodecParams::with_widths(&[5]).unwrap();
    let decoded5 = decode_lanes_with_params(&hand_q12, &params5, CODING_UNIT_BYTES).unwrap();
    assert_eq!(decoded5.lane(0).unwrap(), &[1]);
}

#[test]
fn hand_computed_trimmed_trailing_zero_state_vector() {
    // Hand-computed vector where the initial 4-byte state ends in 0x00 and is trimmed to 3 bytes!
    // For w' = 8, q = 0: symbol 1 has cum = 256 (0x0100), freq = 256.
    // Encode symbol 1 from L = 0x0100_0000:
    //   L / 256 = 65536 >= 65536 => emit low byte 0x00, x = 0x0001_0000 (65536).
    //   65536 / 256 = 256 (0x0100), 65536 % 256 = 0
    //   x1 = 256 * 65536 + 0 + 256 = 0x0100_0100.
    // Full untrimmed record body = [0x01, 0x00, 0x01, 0x00, 0x00] (4-byte state + 1 emitted 0x00).
    // Trimming both trailing zero bytes leaves 3 bytes: [0x01, 0x00, 0x01], total = 3 (`len_lo = 2`).
    let hand_trimmed = [
        0x10u8, // mode: q=0, flush=1, extended=0, r=0
        0x02,   // len_lo=2 => total=3 bytes (3 state bytes, 0 payload)
        0x01, 0x00, 0x01,
    ];
    let params8 = CodecParams::with_widths(&[8]).unwrap();
    let decoded = decode_lanes_with_params(&hand_trimmed, &params8, CODING_UNIT_BYTES).unwrap();
    assert_eq!(decoded.lane(0).unwrap(), &[1]);
}

#[test]
fn hand_computed_10_lane_scheduler_round_ordering_vector() {
    // Independently verifies the 8-reads-per-round scheduler priority (lanes 0..7 read their
    // 6-byte single-symbol records across rounds 0..5 before lanes 8..9 start reading in round 6).
    // Every lane uses w' = 4, q = 0, symbol 0 -> 6-byte record `[0x10, 0x03, 0x10, 0x01, 0x00, 0x02]`.
    // Rounds 0..5: lanes 0..7 each read byte `r` of their record (8 bytes/round = 48 bytes).
    // Round 6: lanes 0..7 enter Run with fresh=true, budget=0 (do not want bytes), so lanes 8..9
    //   read byte 0 of their records (2 bytes).
    // Rounds 7..11: lanes 8..9 read bytes 1..5 (2 bytes/round = 10 bytes).
    let rec = [0x10u8, 0x03, 0x10, 0x01, 0x00, 0x02];
    let mut hand_stream = Vec::with_capacity(60);
    for &b in &rec {
        for _lane in 0..8 {
            hand_stream.push(b);
        }
    }
    for &b in &rec {
        for _lane in 8..10 {
            hand_stream.push(b);
        }
    }
    let params = CodecParams::with_widths(&[4; 10]).unwrap();
    let decoded = decode_lanes_with_params(&hand_stream, &params, CODING_UNIT_BYTES).unwrap();
    assert_eq!(decoded.lane_count(), 10);
    assert_eq!(decoded.unit_count(), 1);
    for l in 0..10 {
        assert_eq!(decoded.lane(l).unwrap(), &[0]);
    }
}

#[test]
fn hand_computed_9_lane_prefetch_and_immediate_merge_vector() {
    // Hand-computed 9-lane untrimmed 1-symbol records with `budget = 1`:
    // For w' = 8, q = 0, symbol 1: state = 0x0100_0100, payload = [0x00] (total = 5).
    // Rounds 0..5: lanes 0..7 read `[0x10, 0x04, 0x01, 0x00, 0x01, 0x00]` (6 * 8 = 48 bytes).
    // Round 6: lanes 0..7 prefetch payload `0x00` (8 bytes), decode symbol 1, merge `0x00`
    //   immediately to reach exact `L = 0x0100_0000`, and become Done (lane 8 still not served).
    // Rounds 7..13: lane 8 reads its 7 bytes one per round (7 bytes), decodes symbol 1, Done.
    let rec = [0x10u8, 0x04, 0x01, 0x00, 0x01, 0x00, 0x00];
    let mut hand_stream = Vec::with_capacity(63);
    for &b in &rec {
        for _lane in 0..8 {
            hand_stream.push(b);
        }
    }
    hand_stream.extend_from_slice(&rec);

    let params = CodecParams::with_widths(&[8; 9]).unwrap();
    let decoded = decode_lanes_with_params(&hand_stream, &params, CODING_UNIT_BYTES).unwrap();
    assert_eq!(decoded.lane_count(), 9);
    assert_eq!(decoded.unit_count(), 1);
    for l in 0..9 {
        assert_eq!(decoded.lane(l).unwrap(), &[1]);
    }
}

#[test]
fn bc1_ring_buffer_wraparound_at_distance_255() {
    let tables = synthetic_bc1_tables(None);
    let num_blocks = 260usize;
    let mut lane_data = vec![vec![0u8; num_blocks]; 12];

    // Blocks 0..=254: no reference (lane0 = 0), unique RGB565 endpoints per block.
    for i in 0..255 {
        let r0 = (i % 32) as u8;
        let g0 = (i % 64) as u8;
        let b0 = ((i * 3) % 32) as u8;
        let r1 = ((i * 5) % 32) as u8;
        let g1 = ((i * 7) % 64) as u8;
        let b1 = ((i * 11) % 32) as u8;
        // Positive delta `v` encodes via zigzag as `2 * v` when `v < modulus / 2`, or modular wrap.
        let zig = |target: u8, modulus: u8| -> u8 {
            if target <= (modulus - 1) / 2 {
                target * 2
            } else {
                let neg = modulus - target;
                neg * 2 - 1
            }
        };
        lane_data[2][i] = zig(r0, 32);
        lane_data[3][i] = zig(g0, 64);
        lane_data[4][i] = zig(b0, 32);
        lane_data[5][i] = zig(r1, 32);
        lane_data[6][i] = zig(g1, 64);
        lane_data[7][i] = zig(b1, 32);
    }

    // Blocks 255..=259: lane0 = 1 (odd => D = 255) with zero deltas -> exact copy of blocks 0..=4!
    lane_data[0][255..num_blocks].fill(1);

    let lanes = DecodedLanes::new(lane_data).unwrap();
    let mut dst = vec![0u8; num_blocks * 8];
    reconstruct_bc1(&lanes, &tables, &mut dst).unwrap();

    for offset in 0..5 {
        let src_block = &dst[offset * 8..offset * 8 + 4];
        let copy_block = &dst[(255 + offset) * 8..(255 + offset) * 8 + 4];
        assert_eq!(
            copy_block,
            src_block,
            "ring-buffer back-reference D=255 mismatch at block {}",
            255 + offset
        );
    }
}

#[test]
fn fragment_header_parsing_all_bitfields() {
    // Short header: q=13, flush=1, extended=0, r=2 => mode = 13 | 0x10 | (2 << 6) = 0x9D.
    let (hdr, len) = FragmentHeader::parse(&[0x9D, 0x00], 6).unwrap();
    assert_eq!(len, 2);
    assert_eq!(hdr.q, 13);
    assert!(hdr.flush);
    assert!(!hdr.extended);
    assert_eq!(hdr.width_reduction, 2);
    assert_eq!(hdr.effective_width, 4);
    assert_eq!(hdr.total_bytes, 1);

    // Short header max length: len_lo = 0xFF => total = 256.
    let (hdr, len) = FragmentHeader::parse(&[0x10, 0xFF], 8).unwrap();
    assert_eq!(len, 2);
    assert_eq!(hdr.total_bytes, 256);

    // Extended header: q=3, flush=0, extended=1, r=3 => mode = 3 | 0x20 | (3 << 6) = 0xE3.
    // len_lo = 0x34, len_hi = 0x12 => total = 0x1234 + 257 = 4917.
    let (hdr, len) = FragmentHeader::parse(&[0xE3, 0x34, 0x12], 8).unwrap();
    assert_eq!(len, 3);
    assert_eq!(hdr.q, 3);
    assert!(!hdr.flush);
    assert!(hdr.extended);
    assert_eq!(hdr.width_reduction, 3);
    assert_eq!(hdr.effective_width, 5);
    assert_eq!(hdr.total_bytes, 0x1234 + 257);

    // Extended max: 0xFFFF + 257 = 65792.
    let (hdr, _) = FragmentHeader::parse(&[0x30, 0xFF, 0xFF], 8).unwrap();
    assert_eq!(hdr.total_bytes, 65792);

    // Invalid width reduction (r >= base_width) rejected cleanly.
    assert_eq!(
        FragmentHeader::parse(&[0xD0, 0x00], 3), // r = 3, base_width = 3 => eff = 0
        Err(BcPackError::InvalidHeader)
    );
    assert_eq!(
        FragmentHeader::parse(&[0x10], 8),
        Err(BcPackError::TruncatedInput)
    );
    assert_eq!(
        FragmentHeader::parse(&[0x30, 0x00], 8),
        Err(BcPackError::TruncatedInput)
    );
}

#[test]
fn mode_enum_and_documented_lane_layouts() {
    assert_eq!(BcPackMode::try_from(1), Ok(BcPackMode::Bc1));
    assert_eq!(BcPackMode::try_from(2), Ok(BcPackMode::Bc2));
    assert_eq!(BcPackMode::try_from(3), Ok(BcPackMode::Bc3));
    assert_eq!(BcPackMode::try_from(4), Ok(BcPackMode::Bc4));
    assert_eq!(BcPackMode::try_from(5), Ok(BcPackMode::Bc5));
    assert_eq!(BcPackMode::try_from(6), Ok(BcPackMode::Bc6h));
    assert_eq!(BcPackMode::try_from(7), Ok(BcPackMode::Bc7));
    assert_eq!(
        BcPackMode::from_raw(0),
        Err(BcPackError::UnsupportedMode(0))
    );
    assert_eq!(
        BcPackMode::from_raw(8),
        Err(BcPackError::UnsupportedMode(8))
    );
    assert_eq!(
        BcPackMode::from_raw(255),
        Err(BcPackError::UnsupportedMode(255))
    );

    assert_eq!(BcPackMode::Bc1.block_bytes(), 8);
    assert_eq!(BcPackMode::Bc4.block_bytes(), 8);
    assert_eq!(BcPackMode::Bc2.block_bytes(), 16);
    assert_eq!(BcPackMode::Bc3.block_bytes(), 16);
    assert_eq!(BcPackMode::Bc5.block_bytes(), 16);
    assert_eq!(BcPackMode::Bc6h.block_bytes(), 16);
    assert_eq!(BcPackMode::Bc7.block_bytes(), 16);

    assert_eq!(
        BcPackMode::Bc1.lane_widths(),
        Ok(&[8, 8, 5, 6, 5, 5, 6, 5, 8, 8, 8, 8][..])
    );
    assert_eq!(
        BcPackMode::Bc2.lane_widths(),
        Err(BcPackError::UnsupportedMode(2))
    );
    assert_eq!(
        BcPackMode::Bc3.lane_widths(),
        Ok(&[4, 4, 8, 6, 6, 6, 6, 5, 6, 5, 8, 8][..])
    );
    assert_eq!(
        BcPackMode::Bc4.lane_widths(),
        Ok(&[8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6][..])
    );
    assert_eq!(
        BcPackMode::Bc5.lane_widths(),
        Ok(&[4, 4, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6][..])
    );
    assert_eq!(
        BcPackMode::Bc6h.lane_widths(),
        Ok(&[4, 4, 8, 8, 8, 5, 5, 5, 6, 6, 6, 8, 8, 8, 8, 5][..])
    );
    assert_eq!(
        BcPackMode::Bc7.lane_widths(),
        Ok(&[4, 4, 8, 8, 8, 8, 8, 7, 7, 5, 6, 8, 8, 8, 8, 5][..])
    );
}

// ---------------------------------------------------------------------------
// 2. Synthetic rANS & multi-lane scheduler round-trips across all 6 BCn modes
// ---------------------------------------------------------------------------

#[test]
fn round_trip_all_16_models_and_widths_1_to_8() {
    for width in MIN_WIDTH..=MAX_WIDTH {
        let mask = ((1u16 << width) - 1) as u8;
        let params = CodecParams::with_widths(&[width]).unwrap();
        for q in 0..(NUM_MODELS as u8) {
            let symbols: Vec<u8> = (0u8..32)
                .map(|i| i.wrapping_mul(37).wrapping_add(q) & mask)
                .collect();
            let lane_bytes =
                encode_lane_fragments(width, &[SyntheticFragment::flushed(q, 0, symbols.clone())]);
            let chunk = interleave_lanes(&params, &[lane_bytes], symbols.len());
            let decoded =
                decode_lanes_with_params(&chunk, &params, symbols.len() * CODING_UNIT_BYTES)
                    .unwrap_or_else(|e| panic!("failed for w={width} q={q}: {e:?}"));
            assert_eq!(decoded.lane(0).unwrap(), symbols.as_slice());
        }
    }
}

#[test]
fn round_trip_all_six_documented_bcn_modes_multi_fragment() {
    let modes = [
        BcPackMode::Bc1,
        BcPackMode::Bc3,
        BcPackMode::Bc4,
        BcPackMode::Bc5,
        BcPackMode::Bc6h,
        BcPackMode::Bc7,
    ];

    for mode in modes {
        let params = mode.codec_params().unwrap();
        let blocks = 16usize;
        let decoded_bytes = blocks * mode.block_bytes();
        let units = decoded_bytes / CODING_UNIT_BYTES;

        let mut expected_lanes = Vec::with_capacity(params.lane_count());
        let mut lane_streams = Vec::with_capacity(params.lane_count());

        for (lane_idx, &base_w) in params.widths().iter().enumerate() {
            // Split each lane across two fragments with differing `q` and width reductions `r`.
            let split = units / 2;
            let r1 = (lane_idx as u8) % 3;
            let r2 = ((lane_idx + 1) as u8) % 4;
            let mask1 = ((1u16 << (base_w - r1)) - 1) as u8;
            let mask2 = ((1u16 << (base_w - r2)) - 1) as u8;

            let s1: Vec<u8> = (0..split)
                .map(|u| ((u * 13 + lane_idx * 7) as u8) & mask1)
                .collect();
            let s2: Vec<u8> = (split..units)
                .map(|u| ((u * 29 + lane_idx * 11) as u8) & mask2)
                .collect();

            let q1 = ((lane_idx + usize::from(mode.as_raw())) % NUM_MODELS) as u8;
            let q2 = ((lane_idx * 3 + 5) % NUM_MODELS) as u8;

            let stream = encode_lane_fragments(
                base_w,
                &[
                    SyntheticFragment::flushed(q1, r1, s1.clone()),
                    SyntheticFragment::flushed(q2, r2, s2.clone()),
                ],
            );
            let mut full = s1;
            full.extend_from_slice(&s2);
            expected_lanes.push(full);
            lane_streams.push(stream);
        }

        let chunk = interleave_lanes(&params, &lane_streams, units);
        let decoded = decode_lanes(mode, &chunk, decoded_bytes)
            .unwrap_or_else(|e| panic!("mode {mode:?} failed: {e:?}"));
        assert_eq!(decoded.lane_count(), params.lane_count());
        assert_eq!(decoded.unit_count(), units);
        for (l, expected) in expected_lanes.iter().enumerate() {
            assert_eq!(
                decoded.lane(l).unwrap(),
                expected.as_slice(),
                "lane {l} mismatch in mode {mode:?}"
            );
        }
    }
}

#[test]
fn round_trip_extended_length_3_byte_fragment_records() {
    // Generate enough uniform symbols on an 8-bit lane that the encoded record body exceeds
    // 256 bytes, exercising 3-byte extended headers (`total >= 257`) across 16 lanes (BC7).
    let params = CodecParams::bc7();
    let units = 320usize; // 160 BC7 blocks = 2560 bytes
    let decoded_bytes = units * CODING_UNIT_BYTES;

    let mut expected_lanes = Vec::with_capacity(16);
    let mut lane_streams = Vec::with_capacity(16);
    let mut saw_extended = false;

    for (lane_idx, &w) in params.widths().iter().enumerate() {
        let mask = ((1u16 << w) - 1) as u8;
        let syms: Vec<u8> = (0..units)
            .map(|i| (((i * 73 + lane_idx * 41 + 19) & 0xFF) as u8) & mask)
            .collect();
        let body = encode_flushed_record_body(w, 0, 0, &syms, true);
        if body.len() >= EXTENDED_RECORD_BASE_LEN {
            saw_extended = true;
        }
        let stream = prepend_header(0, true, 0, &body, false);
        expected_lanes.push(syms);
        lane_streams.push(stream);
    }

    assert!(saw_extended, "expected at least one >256-byte record");
    let chunk = interleave_lanes(&params, &lane_streams, units);
    let decoded = decode_lanes(BcPackMode::Bc7, &chunk, decoded_bytes).unwrap();
    for (l, expected) in expected_lanes.iter().enumerate() {
        assert_eq!(decoded.lane(l).unwrap(), expected.as_slice());
    }
}

#[test]
fn round_trip_non_flushed_fragment_carry_over() {
    // Tests `flush = 0` (`flush_per_frag` clear) carrying state seamlessly across two fragments
    // with differing `(q, width_reduction)` and zero state bytes in the continuation fragment.
    let params = CodecParams::with_widths(&[8, 8]).unwrap();
    let units = 24usize;
    let decoded_bytes = units * CODING_UNIT_BYTES;

    // Lane 0: non-flushed fragment 1 (q=0, r=0, 12 syms) -> flushed fragment 2 (q=3, r=1, 12 syms).
    let l0_a: Vec<u8> = (0..12).map(|i| (i * 19 + 3) as u8).collect();
    let l0_b: Vec<u8> = (0..12).map(|i| ((i * 7 + 1) & 0x7F) as u8).collect();
    let l0_stream = encode_non_flushed_pair(8, (0, 0, &l0_a), (3, 1, &l0_b));

    // Lane 1: normal flushed single fragment.
    let l1_all: Vec<u8> = (0..24).map(|i| (i * 11 + 5) as u8).collect();
    let l1_stream = encode_lane_fragments(8, &[SyntheticFragment::flushed(2, 0, l1_all.clone())]);

    let chunk = interleave_lanes(&params, &[l0_stream, l1_stream], units);
    let decoded = decode_lanes_with_params(&chunk, &params, decoded_bytes).unwrap();

    let mut l0_expected = l0_a;
    l0_expected.extend_from_slice(&l0_b);
    assert_eq!(decoded.lane(0).unwrap(), l0_expected.as_slice());
    assert_eq!(decoded.lane(1).unwrap(), l1_all.as_slice());
}

// ---------------------------------------------------------------------------
// 3. BC1 block reconstruction (hand-computed & end-to-end decompress_bc1)
// ---------------------------------------------------------------------------

#[test]
fn bc1_helpers_distance_unfold_and_zigzag() {
    assert_eq!(unfold_distance(0), None);
    assert_eq!(unfold_distance(2), Some(1));
    assert_eq!(unfold_distance(4), Some(2));
    assert_eq!(unfold_distance(254), Some(127));
    assert_eq!(unfold_distance(255), Some(128));
    assert_eq!(unfold_distance(3), Some(254));
    assert_eq!(unfold_distance(1), Some(255));

    assert_eq!(zigzag_decode(0), 0);
    assert_eq!(zigzag_decode(1), -1);
    assert_eq!(zigzag_decode(2), 1);
    assert_eq!(zigzag_decode(3), -2);
    assert_eq!(zigzag_decode(4), 2);
    assert_eq!(zigzag_decode(31), -16);
    assert_eq!(zigzag_decode(63), -32);
}

#[test]
fn bc1_block_reconstruction_hand_computed_and_end_to_end() {
    let tables = synthetic_bc1_tables(None);

    // Construct 4 synthetic BC1 blocks exercising:
    // - Block 0: lane0 = 2 (D=1 > i=0 -> history[-1] = history[0] = [1, 7, 11, 2, 3, 5])
    //   deltas: zigzag(2)=+1, zigzag(1)=-1, zigzag(0)=0, zigzag(3)=-2, zigzag(4)=+2, zigzag(11)=-6
    //   expected ep0:
    //     R0=(1+1)%32=2, G0=(7-1)%64=6, B0=(11+0)%32=11
    //     R1=(2-2)%32=0, G1=(3+2)%64=5, B1=(5-6) mod 32 = 31 (wrap-around!)
    // - Block 1: lane0 = 1 (odd -> D=255 > i=1 -> history[-(255-1)] = history[-254] = history[253])
    //   deltas: all 0 -> exact copy of history[253]
    // - Block 2: lane0 = 4 (even -> D=2 <= i=2 -> intra-chunk reference to Block 0!)
    //   deltas: zigzag(2)=+1 on every channel -> ep0 + 1 mod m_c
    // - Block 3: lane0 = 0 (no reference -> predictor = [0; 6])
    //   deltas: zigzag(20)=+10, zigzag(40)=+20, zigzag(10)=+5, zigzag(1)=-1(->31), zigzag(3)=-2(->62), zigzag(5)=-3(->29)
    let h253 = tables.history()[253].unwrap();

    // Quadrant lane symbols (transformed via `sym ^ 0x5A` in synthetic tables):
    // Block 0: TL=0x12, TR=0x34, BL=0x56, BR=0x78
    //   row0 = (0x2) | (0x4 << 4) = 0x42
    //   row1 = (0x1) | (0x3 << 4) = 0x31
    //   row2 = (0x6) | (0x8 << 4) = 0x86
    //   row3 = (0x5) | (0x7 << 4) = 0x75
    let qsym = |quad: u8| quad ^ 0x5A;

    let lane_data: [Vec<u8>; 12] = [
        vec![2, 1, 4, 0],                                     // lane 0: folded distance
        vec![0, 0, 0, 0],                                     // lane 1: must be 0
        vec![2, 0, 2, 20],                                    // lane 2: dR0
        vec![1, 0, 2, 40],                                    // lane 3: dG0
        vec![0, 0, 2, 10],                                    // lane 4: dB0
        vec![3, 0, 2, 1],                                     // lane 5: dR1
        vec![4, 0, 2, 3],                                     // lane 6: dG1
        vec![11, 0, 2, 5],                                    // lane 7: dB1
        vec![qsym(0x12), qsym(0x00), qsym(0xFF), qsym(0xA5)], // lane 8: TL
        vec![qsym(0x34), qsym(0x11), qsym(0xAA), qsym(0x5A)], // lane 9: TR
        vec![qsym(0x56), qsym(0x22), qsym(0x55), qsym(0x0F)], // lane 10: BL
        vec![qsym(0x78), qsym(0x33), qsym(0x00), qsym(0xF0)], // lane 11: BR
    ];

    let pack565 = |r: u8, g: u8, b: u8| -> [u8; 2] {
        let word = (u16::from(r) << 11) | (u16::from(g) << 5) | u16::from(b);
        word.to_le_bytes()
    };

    let mut expected_blocks = Vec::with_capacity(32);
    // Block 0
    expected_blocks.extend_from_slice(&pack565(2, 6, 11));
    expected_blocks.extend_from_slice(&pack565(0, 5, 31));
    expected_blocks.extend_from_slice(&[0x42, 0x31, 0x86, 0x75]);
    // Block 1
    expected_blocks.extend_from_slice(&pack565(h253[0], h253[1], h253[2]));
    expected_blocks.extend_from_slice(&pack565(h253[3], h253[4], h253[5]));
    expected_blocks.extend_from_slice(&[0x10, 0x10, 0x32, 0x32]);
    // Block 2 (Block 0 + 1 mod m_c: [3, 7, 12, 1, 6, 0])
    expected_blocks.extend_from_slice(&pack565(3, 7, 12));
    expected_blocks.extend_from_slice(&pack565(1, 6, 0));
    expected_blocks.extend_from_slice(&[0xAF, 0xAF, 0x05, 0x05]);
    // Block 3
    expected_blocks.extend_from_slice(&pack565(10, 20, 5));
    expected_blocks.extend_from_slice(&pack565(31, 62, 29));
    expected_blocks.extend_from_slice(&[0xA5, 0x5A, 0x0F, 0xF0]);

    // 1. Direct reconstruction from `DecodedLanes`:
    let decoded_lanes = DecodedLanes::new(lane_data.to_vec()).unwrap();
    let mut direct_out = vec![0u8; 32];
    reconstruct_bc1(&decoded_lanes, &tables, &mut direct_out).unwrap();
    assert_eq!(direct_out, expected_blocks);

    // 2. Full end-to-end BCPack encode -> `decompress_bc1` & `decompress`:
    let params = CodecParams::bc1();
    let lane_streams: Vec<Vec<u8>> = params
        .widths()
        .iter()
        .enumerate()
        .map(|(l, &w)| {
            let q = ((l * 5) % NUM_MODELS) as u8;
            encode_lane_fragments(w, &[SyntheticFragment::flushed(q, 0, lane_data[l].clone())])
        })
        .collect();
    let chunk = interleave_lanes(&params, &lane_streams, 4);

    let mut out = vec![0u8; 32];
    let written = decompress_bc1(&chunk, &mut out, &tables).unwrap();
    assert_eq!(written, 32);
    assert_eq!(out, expected_blocks);

    let mut out2 = vec![0u8; 32];
    let written2 = decompress(BcPackMode::Bc1, &chunk, &mut out2, Some(&tables)).unwrap();
    assert_eq!(written2, 32);
    assert_eq!(out2, expected_blocks);

    // `decompress` without tables returns `MissingTables` cleanly.
    assert_eq!(
        decompress(BcPackMode::Bc1, &chunk, &mut out2, None),
        Err(BcPackError::MissingTables)
    );

    // `decompress` for non-BC1 modes returns `UnsupportedMode` cleanly (block reconstruction is Slice 2).
    for mode in [
        BcPackMode::Bc2,
        BcPackMode::Bc3,
        BcPackMode::Bc4,
        BcPackMode::Bc5,
        BcPackMode::Bc6h,
        BcPackMode::Bc7,
    ] {
        let mut buf = vec![0u8; mode.block_bytes()];
        assert_eq!(
            decompress(mode, &chunk, &mut buf, Some(&tables)),
            Err(BcPackError::UnsupportedMode(mode.as_raw()))
        );
    }
}

#[test]
fn bc1_missing_referenced_history_entry_and_nonzero_lane1_rejected_atomically() {
    // Missing history slot 0 (virtual block -1) when block 0 references D=1 -> MissingTables.
    let partial = synthetic_bc1_tables(Some(0));
    let mut lane_data = vec![vec![0u8]; 12];
    lane_data[0][0] = 2; // D = 1 -> virtual block -1 (index 0)
    let lanes = DecodedLanes::new(lane_data).unwrap();
    let mut dst = [0xAAu8; 8];
    assert_eq!(
        reconstruct_bc1(&lanes, &partial, &mut dst),
        Err(BcPackError::MissingTables)
    );
    assert_eq!(dst, [0xAAu8; 8], "dst must remain untouched on error");

    // An index reference before the chunk needs a table the caller has not given.
    let full = synthetic_bc1_tables(None);
    let mut unknown_index = vec![vec![0u8]; 12];
    unknown_index[1][0] = 1;
    let lanes_unknown = DecodedLanes::new(unknown_index).unwrap();
    assert_eq!(
        reconstruct_bc1(&lanes_unknown, &full, &mut dst),
        Err(BcPackError::MissingTables)
    );
    assert_eq!(dst, [0xAAu8; 8]);

    // Invalid Bc1Tables rejected at construction time (out-of-range channel or duplicate quadrant).
    let mut bad_hist = [None; BC1_HISTORY_LEN];
    bad_hist[0] = Some([32, 0, 0, 0, 0, 0]); // R0 >= 32
    let identity: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| i as u8);
    assert_eq!(
        Bc1Tables::new(bad_hist, identity),
        Err(BcPackError::CorruptStream)
    );

    let mut dup_quads = identity;
    dup_quads[1] = 0; // duplicate 0, missing 1
    assert_eq!(
        Bc1Tables::new([None; BC1_HISTORY_LEN], dup_quads),
        Err(BcPackError::CorruptStream)
    );
}

/// The selector of pixel `p` in an output block.
fn selector_of(block: &[u8], p: usize) -> u8 {
    (block[4 + p / 4] >> (2 * (p % 4))) & 3
}

#[test]
fn bc1_index_reference_adds_positions_to_an_earlier_block() {
    // With the XOR 0x5A quadrant table, symbol `s` stands for the selectors `s ^ 0x5A`.
    let history = [None; BC1_HISTORY_LEN];
    let quads: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| (i as u8) ^ 0x5A);
    let tables = Bc1Tables::new(history, quads).unwrap();
    // Block 0: all selector 2 (position 1). Block 1: all selector 1 (position 3), one block back.
    let mut lanes = vec![vec![0u8; 2]; 12];
    lanes[1][1] = 1;
    // D = (1 + unzigzag(1)) mod 256 = 0, so the endpoints of block 1 predict zero.
    lanes[0][1] = 1;
    for lane in &mut lanes[8..12] {
        lane[0] = 0b1010_1010 ^ 0x5A;
        lane[1] = 0b0101_0101 ^ 0x5A;
    }
    let mut dst = [0u8; 16];
    reconstruct_bc1(&DecodedLanes::new(lanes).unwrap(), &tables, &mut dst).unwrap();
    // Position 3 + 1 wraps to position 0, which is selector 0.
    assert!((0..16).all(|p| selector_of(&dst[..8], p) == 2));
    assert!((0..16).all(|p| selector_of(&dst[8..], p) == 0));
}

#[test]
fn bc1_index_reference_before_the_chunk_reads_the_index_history() {
    let history = [None; BC1_HISTORY_LEN];
    let quads: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| (i as u8) ^ 0x5A);
    let mut index_history = [None; BC1_HISTORY_LEN];
    // Virtual block -3: pixel `p` sits at position `p % 4`.
    index_history[2] = Some((0..16).fold(0u32, |word, p| word | (p % 4) << (2 * p)));
    let tables = Bc1Tables::new(history, quads)
        .unwrap()
        .with_index_history(index_history);
    let mut lanes = vec![vec![0u8]; 12];
    lanes[1][0] = 3;
    // unzigzag(5) = -3, so D = 0.
    lanes[0][0] = 5;
    for lane in &mut lanes[8..12] {
        lane[0] = 0x5A;
    }
    let mut dst = [0u8; 8];
    reconstruct_bc1(&DecodedLanes::new(lanes).unwrap(), &tables, &mut dst).unwrap();
    assert!((0..16).all(|p| selector_of(&dst, p) == [0, 2, 3, 1][p % 4]));

    let blob = crate::bcpack::loader::encode_bc1_tables(&tables);
    assert_eq!(crate::bcpack::loader::parse_bc1_tables(&blob), Ok(tables));
}

#[test]
fn bc1_index_reference_to_a_block_that_used_one_itself() {
    let quads: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| (i as u8) ^ 0x5A);
    let tables = Bc1Tables::new([None; BC1_HISTORY_LEN], quads).unwrap();
    // Every block adds position 1 (selector 2); blocks 1 and 2 to the block before them.
    let mut lanes = vec![vec![0u8; 3]; 12];
    for block in 1..3 {
        lanes[1][block] = 1;
        lanes[0][block] = 1;
    }
    for lane in &mut lanes[8..12] {
        lane.fill(0b1010_1010 ^ 0x5A);
    }
    let mut dst = [0u8; 24];
    reconstruct_bc1(&DecodedLanes::new(lanes).unwrap(), &tables, &mut dst).unwrap();
    // Positions 1, 2 and 3: the third block reads what the second became, not its residual.
    for (block, selector) in [2, 3, 1].into_iter().enumerate() {
        assert!(
            (0..16).all(|p| selector_of(&dst[block * 8..], p) == selector),
            "block {block}"
        );
    }
}

#[test]
fn bc1_endpoint_and_index_references_may_name_different_blocks() {
    let quads: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| (i as u8) ^ 0x5A);
    let tables = Bc1Tables::new([None; BC1_HISTORY_LEN], quads).unwrap();
    let mut lanes = vec![vec![0u8; 3]; 12];
    // Red of the first endpoint: 3 in block 0, 5 in block 1.
    lanes[2][0] = 6;
    lanes[2][1] = 10;
    for lane in &mut lanes[8..12] {
        lane[0] = 0b1010_1010 ^ 0x5A;
        lane[1] = 0b1111_1111 ^ 0x5A;
        lane[2] = 0x5A;
    }
    // Block 2: indices from one block back, endpoints from two (1 + unzigzag(2)).
    lanes[1][2] = 1;
    lanes[0][2] = 2;
    let mut dst = [0u8; 24];
    reconstruct_bc1(&DecodedLanes::new(lanes).unwrap(), &tables, &mut dst).unwrap();
    assert_eq!(u16::from_le_bytes([dst[16], dst[17]]), 3 << 11);
    assert!((0..16).all(|p| selector_of(&dst[16..], p) == 3));
}

// ---------------------------------------------------------------------------
// 4. Strict error handling, bounds checks, and malformed-input fuzzing
// ---------------------------------------------------------------------------

#[test]
fn strict_robustness_truncation_trailing_garbage_and_size_validation() {
    let tables = synthetic_bc1_tables(None);
    let params = CodecParams::bc1();
    let units = 6usize;
    let decoded_bytes = units * CODING_UNIT_BYTES;

    let lane_streams: Vec<Vec<u8>> = params
        .widths()
        .iter()
        .enumerate()
        .map(|(l, &w)| {
            let syms: Vec<u8> = if l == 1 {
                vec![0; units]
            } else {
                let mask = ((1u16 << w) - 1) as u8;
                (0..units)
                    .map(|u| ((u * 17 + l * 3) as u8) & mask)
                    .collect()
            };
            encode_lane_fragments(w, &[SyntheticFragment::flushed((l as u8) % 16, 0, syms)])
        })
        .collect();
    let chunk = interleave_lanes(&params, &lane_streams, units);

    // Empty input rejected.
    let mut dst = vec![0u8; decoded_bytes];
    assert_eq!(
        decompress_bc1(&[], &mut dst, &tables),
        Err(BcPackError::TruncatedInput)
    );
    assert_eq!(
        decode_lanes(BcPackMode::Bc1, &[], decoded_bytes),
        Err(BcPackError::TruncatedInput)
    );

    // Every strict prefix `0..chunk.len()` rejected without panic.
    for prefix_len in 0..chunk.len() {
        let res = decompress_bc1(&chunk[..prefix_len], &mut dst, &tables);
        assert!(
            res.is_err(),
            "truncated prefix {prefix_len}/{} unexpectedly succeeded",
            chunk.len()
        );
    }

    // Extra trailing garbage byte rejected as `CorruptStream`.
    let mut with_garbage = chunk.clone();
    with_garbage.push(0x42);
    assert_eq!(
        decompress_bc1(&with_garbage, &mut dst, &tables),
        Err(BcPackError::CorruptStream)
    );

    // Non-multiple `decoded_bytes` and zero-length `dst` rejected.
    assert_eq!(
        decompress_bc1(&chunk, &mut [], &tables),
        Err(BcPackError::OutputTooSmall {
            expected: 8,
            actual: 0
        })
    );
    let mut too_short = vec![0u8; 7];
    assert_eq!(
        decompress_bc1(&chunk, &mut too_short, &tables),
        Err(BcPackError::OutputTooSmall {
            expected: 8,
            actual: 7
        })
    );
    let mut unaligned = vec![0u8; 12];
    assert_eq!(
        decompress_bc1(&chunk, &mut unaligned, &tables),
        Err(BcPackError::OutputSizeMismatch {
            expected: 8,
            actual: 12
        })
    );

    // Undersized whole-block destination (`5` blocks for a `6`-block stream) rejected.
    let mut undersized = vec![0u8; (units - 1) * CODING_UNIT_BYTES];
    assert_eq!(
        decompress_bc1(&chunk, &mut undersized, &tables),
        Err(BcPackError::OutputTooSmall {
            expected: decoded_bytes,
            actual: (units - 1) * CODING_UNIT_BYTES,
        })
    );

    // Oversized whole-block destination (`7` blocks for a `6`-block multi-lane stream) rejected
    // without touching `dst`.
    let mut oversized = vec![0xCCu8; (units + 1) * CODING_UNIT_BYTES];
    assert!(
        decompress_bc1(&chunk, &mut oversized, &tables).is_err(),
        "oversized destination must be rejected"
    );
    assert!(
        oversized.iter().all(|&b| b == 0xCC),
        "oversized destination must remain untouched on error"
    );

    // Oversized destination on a synchronized single-lane chunk yields exact `OutputSizeMismatch`.
    let single_params = CodecParams::with_widths(&[4]).unwrap();
    let single_chunk = [0x10u8, 0x03, 0x10, 0x01, 0x00, 0x02];
    assert_eq!(
        decode_lanes_with_params(&single_chunk, &single_params, 16),
        Err(BcPackError::OutputSizeMismatch {
            expected: 8,
            actual: 16,
        })
    );

    // Non-multiple of 16 bytes rejected for 16-byte block modes (e.g., BC7).
    assert_eq!(
        decode_lanes(BcPackMode::Bc7, &chunk, 24),
        Err(BcPackError::OutputSizeMismatch {
            expected: 16,
            actual: 24
        })
    );
}

#[test]
fn bad_fin_state_and_oversized_fragment_header_rejected() {
    let params = CodecParams::with_widths(&[4]).unwrap();

    // State `0x1001_0000` has slot == 0 (FIN) while state != L (and budget == 0) -> InvalidFinState.
    let bad_fin_no_bytes = [0x10u8, 0x03, 0x10, 0x01, 0x00, 0x00];
    assert_eq!(
        decode_lanes_with_params(&bad_fin_no_bytes, &params, CODING_UNIT_BYTES),
        Err(BcPackError::InvalidFinState)
    );

    // State `0x0100_0000` (L) while budget == 1 (bytes still remain!) -> InvalidFinState.
    let premature_fin = [0x10u8, 0x04, 0x01, 0x00, 0x00, 0x00, 0x55];
    assert_eq!(
        decode_lanes_with_params(&premature_fin, &params, CODING_UNIT_BYTES),
        Err(BcPackError::InvalidFinState)
    );

    // All-zero state bytes (`0x00, 0x00, 0x00`) -> CorruptStream (never infinite loops!).
    let zero_state = [0x10u8, 0x02, 0x00, 0x00, 0x00];
    assert_eq!(
        decode_lanes_with_params(&zero_state, &params, CODING_UNIT_BYTES),
        Err(BcPackError::CorruptStream)
    );

    // Extended header claiming 65792 bytes on a 10-byte input:
    // - with 1-unit output (8 B), the valid state decodes symbol 1 and hits Step 3.5 -> OutputTooSmall;
    // - with 8-unit output (64 B), it exhausts the 10-byte slice mid-record -> TruncatedInput (no OOM/panic).
    let huge_frag = [0x30u8, 0xFF, 0xFF, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07];
    assert_eq!(
        decode_lanes_with_params(&huge_frag, &params, CODING_UNIT_BYTES),
        Err(BcPackError::OutputTooSmall {
            expected: 16,
            actual: 8,
        })
    );
    assert_eq!(
        decode_lanes_with_params(&huge_frag, &params, 64),
        Err(BcPackError::TruncatedInput)
    );

    // Adversarial huge `decoded_bytes` on a tiny input must fail fast without OOM.
    assert_eq!(
        decode_lanes(BcPackMode::Bc1, &huge_frag, 1 << 30),
        Err(BcPackError::TruncatedInput)
    );
}

#[test]
fn deterministic_malformed_fuzzing_never_panics() {
    // Simple deterministic xorshift64* PRNG — 600 malformed byte slices across BC1 and BC7.
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };

    let tables = synthetic_bc1_tables(None);
    let mut buf = Vec::new();
    let mut dst_bc1 = vec![0u8; 32];

    for case in 0..600usize {
        let len = (next_u64() as usize) % 256;
        buf.clear();
        buf.resize_with(len, || (next_u64() & 0xFF) as u8);

        // Random bytes satisfy exact rANS FIN across 12 or 16 lanes with probability ~2^-384.
        let bc1_res = decompress_bc1(&buf, &mut dst_bc1, &tables);
        assert!(
            bc1_res.is_err(),
            "random BC1 fuzz case {case} (len={len}) unexpectedly decoded"
        );

        let bc7_res = decode_lanes(BcPackMode::Bc7, &buf, 32);
        assert!(
            bc7_res.is_err(),
            "random BC7 fuzz case {case} (len={len}) unexpectedly decoded"
        );
    }
}
