//! BCPack fragment header parser and deterministic multi-lane rANS read scheduler.
//!
//! Every BCPack chunk interleaves `K` symbol lanes (12 for `BC1`/`BC3`/`BC4`/`BC5`, 16 for
//! `BC6H`/`BC7`) into a single shared byte stream with no chunk-level directory or checksum.
//! Bytes are dispatched to lanes in deterministic rounds:
//! - Up to [`MAX_READS_PER_ROUND`] (`8`) lanes that want a byte are served per round in
//!   ascending lane order.
//! - Each lane runs a byte-wise rANS state machine (`L = 2^24`, `M = 2^16`) over a chain of
//!   records with 2-byte short (`1..=256`) or 3-byte extended (`257..=65792`) lengths.
//! - Merging a prefetched byte into `x < L` costs a round; restoring encoder-trimmed trailing
//!   zero bytes when a flushed record's budget is exhausted costs zero rounds.
//! - A `Run` lane that requested a byte and was not served in that round is stalled and does
//!   not decode during that round (the non-served-lane rule).
//! - Unit synchronization advances once every lane has produced a symbol for the current unit
//!   (or finished all required units), bounding any lane to at most one symbol ahead.

use super::model::{self, MAX_WIDTH, MIN_WIDTH, ProbabilityTable, RANS_LOWER_BOUND};
use super::{BcPackError, BcPackMode, CodecParams};

/// Maximum number of lanes served one byte each per scheduler round.
pub const MAX_READS_PER_ROUND: usize = 8;

/// Minimum record body length (`total`) for a 2-byte short header (`len_lo + 1`).
pub const SHORT_RECORD_BASE_LEN: usize = 1;

/// Minimum record body length (`total`) for a 3-byte extended header (`(len_lo | len_hi << 8) + 257`).
pub const EXTENDED_RECORD_BASE_LEN: usize = 257;

/// Maximum number of big-endian initial rANS state bytes at the start of a fresh record.
pub const MAX_INITIAL_STATE_BYTES: usize = 4;

/// Decoded 2-byte or 3-byte BCPack fragment record header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentHeader {
    /// Static probability model index `q` (`0..=15`, bits `0..=3` of `mode`).
    pub q: u8,
    /// Flush flag (`flush_per_frag`, bit `4` of `mode`).
    ///
    /// When set, the record terminates at exact state `L` and the following record in the lane
    /// begins with a fresh big-endian initial state. When clear, the record ends once its bytes
    /// are exhausted while `x < L` and the following record continues the carried state with no
    /// initial state bytes.
    pub flush: bool,
    /// Extended length flag (bit `5` of `mode`): `true` selects the 3-byte header (`len_lo`, `len_hi`).
    pub extended: bool,
    /// Width reduction `r` (`0..=3`, bits `6..=7` of `mode`).
    pub width_reduction: u8,
    /// Effective symbol width `w' = base_width - width_reduction` (`1..=8`).
    pub effective_width: u8,
    /// Total record body bytes following the header (including initial state bytes if fresh).
    pub total_bytes: usize,
}

impl FragmentHeader {
    /// Parses a 2-byte or 3-byte fragment header from the front of `bytes` for a lane with
    /// `base_width` (`1..=8`), returning `(header, header_byte_len)`.
    pub fn parse(bytes: &[u8], base_width: u8) -> Result<(Self, usize), BcPackError> {
        if !(MIN_WIDTH..=MAX_WIDTH).contains(&base_width) {
            return Err(BcPackError::InvalidHeader);
        }
        if bytes.len() < 2 {
            return Err(BcPackError::TruncatedInput);
        }
        let mode = bytes[0];
        let q = mode & 0x0F;
        let flush = (mode & 0x10) != 0;
        let extended = (mode & 0x20) != 0;
        let width_reduction = (mode >> 6) & 0x03;
        let effective_width = base_width
            .checked_sub(width_reduction)
            .filter(|&w| w >= MIN_WIDTH)
            .ok_or(BcPackError::InvalidHeader)?;

        let (total_bytes, header_len) = if extended {
            if bytes.len() < 3 {
                return Err(BcPackError::TruncatedInput);
            }
            let raw = usize::from(bytes[1]) | (usize::from(bytes[2]) << 8);
            (raw + EXTENDED_RECORD_BASE_LEN, 3)
        } else {
            (usize::from(bytes[1]) + SHORT_RECORD_BASE_LEN, 2)
        };

        Ok((
            Self {
                q,
                flush,
                extended,
                width_reduction,
                effective_width,
                total_bytes,
            },
            header_len,
        ))
    }
}

/// Decoded symbol lanes produced by [`decode_lanes`] or [`decode_lanes_with_params`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedLanes {
    lanes: Vec<Vec<u8>>,
    units: usize,
}

impl DecodedLanes {
    /// Constructs a [`DecodedLanes`] container after validating uniform lane lengths.
    pub fn new(lanes: Vec<Vec<u8>>) -> Result<Self, BcPackError> {
        let Some(first) = lanes.first() else {
            return Err(BcPackError::InvalidHeader);
        };
        let units = first.len();
        if lanes.iter().any(|lane| lane.len() != units) {
            return Err(BcPackError::CorruptStream);
        }
        Ok(Self { lanes, units })
    }

    /// Number of decoded lanes (`12` for `BC1`/`BC3`/`BC4`/`BC5`, `16` for `BC6H`/`BC7`).
    pub fn lane_count(&self) -> usize {
        self.lanes.len()
    }

    /// Number of decoded coding units (symbols per lane, equal to `decoded_bytes / 8`).
    pub fn unit_count(&self) -> usize {
        self.units
    }

    /// Returns the decoded symbol slice for lane `index`.
    pub fn lane(&self, index: usize) -> Option<&[u8]> {
        self.lanes.get(index).map(Vec::as_slice)
    }

    /// Returns all lanes in lane order.
    pub fn lanes(&self) -> &[Vec<u8>] {
        &self.lanes
    }

    /// Consumes the container and returns the underlying per-lane symbol vectors.
    pub fn into_lanes(self) -> Vec<Vec<u8>> {
        self.lanes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderStage {
    Mode,
    LenLo {
        q: u8,
        flush: bool,
        extended: bool,
        effective_width: u8,
    },
    LenHi {
        q: u8,
        flush: bool,
        effective_width: u8,
        len_lo: u8,
    },
    InitialState {
        q: u8,
        flush: bool,
        effective_width: u8,
        total_bytes: usize,
        state_bytes_remaining: usize,
        state_accum: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LanePhase {
    Header {
        stage: HeaderStage,
        need_fresh_state: bool,
    },
    Run {
        table: &'static ProbabilityTable,
        flush: bool,
    },
    Done,
}

struct LaneState {
    base_width: u8,
    phase: LanePhase,
    buf: Option<u8>,
    budget: usize,
    x: u32,
    pending: bool,
    fresh: bool,
    symbols: Vec<u8>,
}

impl LaneState {
    fn new(base_width: u8, initial_capacity: usize) -> Self {
        Self {
            base_width,
            phase: LanePhase::Header {
                stage: HeaderStage::Mode,
                need_fresh_state: true,
            },
            buf: None,
            budget: 0,
            x: 0,
            pending: false,
            fresh: false,
            symbols: Vec::with_capacity(initial_capacity),
        }
    }

    fn wants_byte(&self) -> bool {
        match self.phase {
            LanePhase::Header { .. } => true,
            LanePhase::Run { .. } => {
                self.buf.is_none()
                    && self.budget > 0
                    && (self.x < RANS_LOWER_BOUND || !self.pending)
            }
            LanePhase::Done => false,
        }
    }

    fn feed_byte(&mut self, byte: u8) -> Result<(), BcPackError> {
        match self.phase {
            LanePhase::Header {
                stage,
                need_fresh_state,
            } => match stage {
                HeaderStage::Mode => {
                    let q = byte & 0x0F;
                    let flush = (byte & 0x10) != 0;
                    let extended = (byte & 0x20) != 0;
                    let reduction = (byte >> 6) & 0x03;
                    let effective_width = self
                        .base_width
                        .checked_sub(reduction)
                        .filter(|&w| w >= MIN_WIDTH)
                        .ok_or(BcPackError::InvalidHeader)?;
                    self.phase = LanePhase::Header {
                        stage: HeaderStage::LenLo {
                            q,
                            flush,
                            extended,
                            effective_width,
                        },
                        need_fresh_state,
                    };
                    Ok(())
                }
                HeaderStage::LenLo {
                    q,
                    flush,
                    extended,
                    effective_width,
                } => {
                    if extended {
                        self.phase = LanePhase::Header {
                            stage: HeaderStage::LenHi {
                                q,
                                flush,
                                effective_width,
                                len_lo: byte,
                            },
                            need_fresh_state,
                        };
                        Ok(())
                    } else {
                        let total_bytes = usize::from(byte) + SHORT_RECORD_BASE_LEN;
                        self.enter_after_length(
                            q,
                            flush,
                            effective_width,
                            total_bytes,
                            need_fresh_state,
                        )
                    }
                }
                HeaderStage::LenHi {
                    q,
                    flush,
                    effective_width,
                    len_lo,
                } => {
                    let raw = usize::from(len_lo) | (usize::from(byte) << 8);
                    let total_bytes = raw + EXTENDED_RECORD_BASE_LEN;
                    self.enter_after_length(
                        q,
                        flush,
                        effective_width,
                        total_bytes,
                        need_fresh_state,
                    )
                }
                HeaderStage::InitialState {
                    q,
                    flush,
                    effective_width,
                    total_bytes,
                    state_bytes_remaining,
                    state_accum,
                } => {
                    let next_accum = (state_accum << 8) | u32::from(byte);
                    let remaining = state_bytes_remaining - 1;
                    if remaining == 0 {
                        let nst = total_bytes.min(MAX_INITIAL_STATE_BYTES);
                        let tbl = model::table(effective_width, q)?;
                        self.x = next_accum;
                        self.budget = total_bytes - nst;
                        self.phase = LanePhase::Run { table: tbl, flush };
                        self.fresh = true;
                    } else {
                        self.phase = LanePhase::Header {
                            stage: HeaderStage::InitialState {
                                q,
                                flush,
                                effective_width,
                                total_bytes,
                                state_bytes_remaining: remaining,
                                state_accum: next_accum,
                            },
                            need_fresh_state,
                        };
                    }
                    Ok(())
                }
            },
            LanePhase::Run { .. } => {
                debug_assert!(self.buf.is_none() && self.budget > 0);
                self.buf = Some(byte);
                self.budget -= 1;
                Ok(())
            }
            LanePhase::Done => Err(BcPackError::CorruptStream),
        }
    }

    fn enter_after_length(
        &mut self,
        q: u8,
        flush: bool,
        effective_width: u8,
        total_bytes: usize,
        need_fresh_state: bool,
    ) -> Result<(), BcPackError> {
        if need_fresh_state {
            let nst = total_bytes.min(MAX_INITIAL_STATE_BYTES);
            self.phase = LanePhase::Header {
                stage: HeaderStage::InitialState {
                    q,
                    flush,
                    effective_width,
                    total_bytes,
                    state_bytes_remaining: nst,
                    state_accum: 0,
                },
                need_fresh_state: true,
            };
        } else {
            let tbl = model::table(effective_width, q)?;
            self.budget = total_bytes;
            self.phase = LanePhase::Run { table: tbl, flush };
            self.fresh = true;
        }
        Ok(())
    }

    /// Checks whether the current `Run` record has reached a valid end-of-record boundary.
    ///
    /// Returns `Ok(true)` if the record ended (updating `self.phase` to `Done` or the next
    /// `Header`), `Ok(false)` if the record is still active, or `Err(InvalidFinState)` if the
    /// boundary state is invalid.
    fn try_finish_record(&mut self, flush: bool, target_units: usize) -> Result<bool, BcPackError> {
        if self.budget != 0 || self.buf.is_some() {
            return Ok(false);
        }

        if flush {
            if self.x >= RANS_LOWER_BOUND && (self.x == RANS_LOWER_BOUND || (self.x & 0xFFFF) == 0)
            {
                if self.x != RANS_LOWER_BOUND {
                    return Err(BcPackError::InvalidFinState);
                }
                if self.symbols.len() == target_units {
                    self.phase = LanePhase::Done;
                } else {
                    self.phase = LanePhase::Header {
                        stage: HeaderStage::Mode,
                        need_fresh_state: true,
                    };
                }
                return Ok(true);
            }
            return Ok(false);
        }

        // Non-flushed record (`flush == false`): ends when bytes are exhausted while `x < L`
        // (carrying state to the next record), or at exact `x == L`.
        if self.x < RANS_LOWER_BOUND {
            if self.symbols.len() == target_units {
                if self.x == 0 {
                    return Err(BcPackError::InvalidFinState);
                }
                while self.x < RANS_LOWER_BOUND {
                    self.x <<= 8;
                }
                if self.x != RANS_LOWER_BOUND {
                    return Err(BcPackError::InvalidFinState);
                }
                self.phase = LanePhase::Done;
            } else {
                self.phase = LanePhase::Header {
                    stage: HeaderStage::Mode,
                    need_fresh_state: false,
                };
            }
            return Ok(true);
        }

        if self.x == RANS_LOWER_BOUND || (self.x & 0xFFFF) == 0 {
            if self.x != RANS_LOWER_BOUND {
                return Err(BcPackError::InvalidFinState);
            }
            if self.symbols.len() == target_units {
                self.phase = LanePhase::Done;
            } else {
                self.phase = LanePhase::Header {
                    stage: HeaderStage::Mode,
                    need_fresh_state: false,
                };
            }
            return Ok(true);
        }

        Ok(false)
    }

    fn is_at_clean_chunk_boundary(&self) -> bool {
        matches!(
            self.phase,
            LanePhase::Header {
                stage: HeaderStage::Mode,
                need_fresh_state: true,
            }
        ) && self.buf.is_none()
            && self.budget == 0
            && !self.pending
    }
}

/// Decodes all entropy lanes of a BCPack chunk for a documented [`BcPackMode`].
///
/// `decoded_bytes` is the exact uncompressed chunk size in bytes (a positive multiple of
/// `mode.block_bytes()`). Every lane produces `decoded_bytes / 8` symbols, every record is
/// verified to terminate at exact rANS `FIN` state `L`, and all input bytes must be consumed.
pub fn decode_lanes(
    mode: BcPackMode,
    src: &[u8],
    decoded_bytes: usize,
) -> Result<DecodedLanes, BcPackError> {
    let params = mode.codec_params()?;
    decode_lanes_with_params(src, &params, decoded_bytes)
}

/// Decodes all entropy lanes of a BCPack chunk using explicit [`CodecParams`].
///
/// Validates `decoded_bytes` against `params.block_bytes()`, enforces exact `FIN` termination on
/// every record, and rejects truncated streams, trailing garbage bytes, undersized output sizes,
/// and oversized output sizes.
pub fn decode_lanes_with_params(
    src: &[u8],
    params: &CodecParams,
    decoded_bytes: usize,
) -> Result<DecodedLanes, BcPackError> {
    if src.is_empty() {
        return Err(BcPackError::TruncatedInput);
    }

    let block_bytes = params.block_bytes();
    let unit_bytes = params.unit_bytes();
    if decoded_bytes < block_bytes {
        return Err(BcPackError::OutputTooSmall {
            expected: block_bytes,
            actual: decoded_bytes,
        });
    }
    if !decoded_bytes.is_multiple_of(block_bytes) {
        return Err(BcPackError::OutputSizeMismatch {
            expected: (decoded_bytes / block_bytes) * block_bytes,
            actual: decoded_bytes,
        });
    }

    let target_units = decoded_bytes / unit_bytes;
    let initial_cap = target_units.min(src.len().saturating_mul(64).max(64));
    let mut lanes: Vec<LaneState> = params
        .widths()
        .iter()
        .map(|&w| LaneState::new(w, initial_cap))
        .collect();

    let lane_count = lanes.len();
    let mut served = vec![false; lane_count];
    let mut stalled = vec![false; lane_count];
    let mut cursor = 0usize;
    let mut completed_units = 0usize;

    let max_rounds = target_units
        .saturating_mul(64)
        .saturating_add(src.len().saturating_mul(2))
        .saturating_add(1024);

    for _ in 0..max_rounds {
        if lanes
            .iter()
            .all(|lane| matches!(lane.phase, LanePhase::Done))
        {
            break;
        }

        let mut progress = false;

        // Step 1: Requests — grant up to 8 lanes in ascending lane order.
        served.fill(false);
        stalled.fill(false);
        let mut granted = 0usize;
        for (idx, lane) in lanes.iter().enumerate() {
            if lane.wants_byte() {
                if granted < MAX_READS_PER_ROUND {
                    served[idx] = true;
                    granted += 1;
                } else if matches!(lane.phase, LanePhase::Run { .. }) {
                    stalled[idx] = true;
                }
            }
        }

        // Distinguish an oversized `decoded_bytes` (all lanes finished cleanly at `k < target_units`
        // with zero bytes remaining) from mid-record/mid-header truncation.
        if granted > 0 && cursor == src.len() {
            let actual_units = lanes[0].symbols.len();
            let clean_eof = actual_units > 0
                && actual_units < target_units
                && lanes
                    .iter()
                    .all(|l| l.is_at_clean_chunk_boundary() && l.symbols.len() == actual_units);
            if clean_eof {
                return Err(BcPackError::OutputSizeMismatch {
                    expected: actual_units.saturating_mul(unit_bytes),
                    actual: decoded_bytes,
                });
            }
            return Err(BcPackError::TruncatedInput);
        }

        // Step 2: Reads — dispatch one byte to each served lane in ascending lane order.
        for (idx, lane) in lanes.iter_mut().enumerate() {
            if !served[idx] {
                continue;
            }
            if cursor >= src.len() {
                return Err(BcPackError::TruncatedInput);
            }
            let byte = src[cursor];
            cursor += 1;
            lane.feed_byte(byte)?;
            progress = true;
        }

        // Step 3: Decoding — advance each lane in `Run` phase in ascending lane order.
        for (idx, lane) in lanes.iter_mut().enumerate() {
            let LanePhase::Run { table, flush } = lane.phase else {
                continue;
            };

            // 3.1: Freshly completed header rests for the remainder of its completion round.
            if lane.fresh {
                lane.fresh = false;
                progress = true;
                continue;
            }

            // 3.2: Renormalization when `x < L`.
            if lane.x < RANS_LOWER_BOUND {
                if let Some(byte) = lane.buf.take() {
                    // Merging a fetched byte costs this round.
                    lane.x = (lane.x << 8) | u32::from(byte);
                    progress = true;
                    continue;
                } else if lane.budget == 0 {
                    if flush {
                        // Restoring encoder-trimmed trailing zero bytes is free (same round).
                        if lane.x == 0 {
                            return Err(BcPackError::CorruptStream);
                        }
                        while lane.x < RANS_LOWER_BOUND {
                            lane.x <<= 8;
                        }
                        progress = true;
                    } else {
                        // Non-flushed record ends when bytes run out while `x < L`.
                        let finished = lane.try_finish_record(false, target_units)?;
                        debug_assert!(finished);
                        progress = true;
                        continue;
                    }
                } else {
                    // Waiting for next payload byte.
                    continue;
                }
            }

            // 3.3: Check end of record before attempting to decode another symbol.
            if lane.try_finish_record(flush, target_units)? {
                progress = true;
                continue;
            }

            // 3.4: Bounded one symbol ahead of slowest lane.
            if lane.pending {
                continue;
            }

            // 3.5: Reject records containing more symbols than `decoded_bytes` accommodates.
            if lane.symbols.len() >= target_units {
                return Err(BcPackError::OutputTooSmall {
                    expected: decoded_bytes.saturating_add(unit_bytes),
                    actual: decoded_bytes,
                });
            }

            // 3.6: Non-served-lane stall rule.
            if stalled[idx] {
                continue;
            }

            // 3.7: Decode one symbol, merge immediately if `buf` is ready, restore zeros if
            // flushed & exhausted, and check end of record.
            let (sym, next_x) = table.step_decode(lane.x)?;
            lane.x = next_x;
            lane.symbols.push(sym);
            lane.pending = true;
            progress = true;

            if lane.x < RANS_LOWER_BOUND
                && let Some(byte) = lane.buf.take()
            {
                lane.x = (lane.x << 8) | u32::from(byte);
            }

            if flush && lane.budget == 0 && lane.buf.is_none() && lane.x < RANS_LOWER_BOUND {
                if lane.x == 0 {
                    return Err(BcPackError::CorruptStream);
                }
                while lane.x < RANS_LOWER_BOUND {
                    lane.x <<= 8;
                }
            }

            let _ = lane.try_finish_record(flush, target_units)?;
        }

        // Step 4: Unit synchronization.
        let unit_complete = lanes.iter().all(|lane| {
            lane.pending
                || (matches!(lane.phase, LanePhase::Done) && lane.symbols.len() > completed_units)
        });
        if unit_complete {
            for lane in &mut lanes {
                lane.pending = false;
            }
            completed_units += 1;
            progress = true;
        }

        if !progress {
            return Err(BcPackError::CorruptStream);
        }
    }

    // Post-loop strict invariants: all lanes `Done`, exact symbol count, no leftover budget/buf,
    // and every input byte consumed.
    if !lanes.iter().all(|lane| {
        matches!(lane.phase, LanePhase::Done)
            && lane.symbols.len() == target_units
            && lane.budget == 0
            && lane.buf.is_none()
    }) {
        return Err(BcPackError::CorruptStream);
    }

    if cursor != src.len() {
        return Err(BcPackError::CorruptStream);
    }

    Ok(DecodedLanes {
        lanes: lanes.into_iter().map(|lane| lane.symbols).collect(),
        units: target_units,
    })
}
