//! Clean-room Xbox Series DirectStorage BCPack (MDU rANS) texture decompressor.
//!
//! # Scope
//!
//! This module implements:
//! - The complete static parametric byte-wise rANS probability model (16 models `q = 0..=15`
//!   across symbol widths `1..=8`, 128 tables each summing to `65536` with slot `0` reserved
//!   as the `FIN` sentinel).
//! - The fragment header parser (short 2-byte and extended 3-byte lengths, `q`, flush flag,
//!   and width reduction `r`) and deterministic multi-lane read scheduler (up to 8 reads per
//!   round with lane-number priority, merge-round timing, zero-byte restoration, and
//!   non-served-lane stall semantics) covering all six documented BCn entropy layouts:
//!   `BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, and `BC7`.
//! - Runtime-table-backed `BC1` block reconstruction ([`Bc1Tables`], [`decompress_bc1`]).
//!
//! DirectStorage (`dstorage.rs`) request wiring, runtime table loading, and block-reconstruction
//! passes for `BC3`, `BC4`, `BC5`, `BC6H`, and `BC7` are tracked as a follow-up slice. Callers
//! needing entropy lane symbols for those modes today can call [`decode_lanes`]; [`decompress`]
//! returns [`BcPackError::UnsupportedMode`] for modes whose block reconstruction is not yet
//! implemented and [`BcPackError::MissingTables`] when `BC1` reconstruction is invoked without
//! runtime [`Bc1Tables`].
//!
//! # Clean-Room Provenance & Legal Notice
//!
//! No proprietary code, binary disassembly, game data, or extracted constant tables are included
//! in this repository. This clean-room Rust implementation derives solely from public
//! mathematical specifications and permissive public reference material:
//! - US Patent `US11234023B2` (*"Features of range asymmetric number system encoding and
//!   decoding"*) — fragment-switched static rANS entropy coding with width reduction and
//!   selective state flushing.
//! - Microsoft's MIT-licensed `microsoft/silicon-rans` reference decoder (`mdu_minirans.v`,
//!   revision `2f6827d8a4e6a78029c372f20d8b61f7cd408fc5`) — `base_table`/`freq_table` probability
//!   distributions, header bit fields, and `flush_per_frag` state machine semantics.
//! - Public MIT-licensed `Tim0219800/bcpack-decoder` bitstream specification (`docs/SPEC.md`,
//!   revision `d2cb8f345f628b6dd28f9af31cd9070f80f178b3`) — parametric probability law,
//!   deterministic multi-lane read scheduler, BCn lane widths, and BC1 delta/quadrant
//!   reconstruction formulas.
//!
//! `BC1` block reconstruction consumes caller-supplied runtime [`Bc1Tables`] (255 pre-chunk
//! virtual endpoint pairs and a 256-entry quadrant permutation); no learned constant tables are
//! embedded here.

#![forbid(unsafe_code)]

pub mod bc1;
pub mod lanes;
pub mod model;

#[cfg(test)]
mod tests;

pub use bc1::{BC1_HISTORY_LEN, BC1_QUADRANT_TABLE_LEN, Bc1Tables};
pub use lanes::{DecodedLanes, FragmentHeader, decode_lanes, decode_lanes_with_params};
pub use model::{NUM_MODELS, PROB_SCALE, ProbabilityTable, RANS_LOWER_BOUND, table};

/// Number of output bytes represented by one BCPack coding unit (one symbol per lane).
///
/// Formats with 8-byte blocks (`BC1`, `BC4`) use one coding unit per block; formats with
/// 16-byte blocks (`BC3`, `BC5`, `BC6H`, `BC7`) use two coding units per block.
pub const CODING_UNIT_BYTES: usize = 8;

/// Documented lane base widths for `BC1` (12 lanes, 1 coding unit per 8-byte block).
const BC1_LANE_WIDTHS: &[u8] = &[8, 8, 5, 6, 5, 5, 6, 5, 8, 8, 8, 8];

/// Documented lane base widths for `BC3` (12 lanes, 2 coding units per 16-byte block).
const BC3_LANE_WIDTHS: &[u8] = &[4, 4, 8, 6, 6, 6, 6, 5, 6, 5, 8, 8];

/// Documented lane base widths for `BC4` (12 lanes, 1 coding unit per 8-byte block).
const BC4_LANE_WIDTHS: &[u8] = &[8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6];

/// Documented lane base widths for `BC5` (12 lanes, 2 coding units per 16-byte block).
const BC5_LANE_WIDTHS: &[u8] = &[4, 4, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6];

/// Documented lane base widths for `BC6H` (16 lanes, 2 coding units per 16-byte block).
const BC6H_LANE_WIDTHS: &[u8] = &[4, 4, 8, 8, 8, 5, 5, 5, 6, 6, 6, 8, 8, 8, 8, 5];

/// Documented lane base widths for `BC7` (16 lanes, 2 coding units per 16-byte block).
const BC7_LANE_WIDTHS: &[u8] = &[4, 4, 8, 8, 8, 8, 8, 7, 7, 5, 6, 8, 8, 8, 8, 5];

/// DirectStorage BCPack hardware texture compression mode identifier.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BcPackMode {
    /// Mode `1`: BC1 (8 bytes/block, 12 lanes).
    Bc1 = 1,
    /// Mode `2`: BC2 (16 bytes/block; lane layout unspecified in public documentation).
    Bc2 = 2,
    /// Mode `3`: BC3 (16 bytes/block, 12 lanes, 2 coding units/block).
    Bc3 = 3,
    /// Mode `4`: BC4 (8 bytes/block, 12 lanes, 1 coding unit/block).
    Bc4 = 4,
    /// Mode `5`: BC5 (16 bytes/block, 12 lanes, 2 coding units/block).
    Bc5 = 5,
    /// Mode `6`: BC6H (16 bytes/block, 16 lanes, 2 coding units/block).
    Bc6h = 6,
    /// Mode `7`: BC7 (16 bytes/block, 16 lanes, 2 coding units/block).
    Bc7 = 7,
}

impl BcPackMode {
    /// Converts a raw DirectStorage `bcpack_mode` byte into a [`BcPackMode`].
    pub const fn from_raw(raw: u8) -> Result<Self, BcPackError> {
        match raw {
            1 => Ok(Self::Bc1),
            2 => Ok(Self::Bc2),
            3 => Ok(Self::Bc3),
            4 => Ok(Self::Bc4),
            5 => Ok(Self::Bc5),
            6 => Ok(Self::Bc6h),
            7 => Ok(Self::Bc7),
            other => Err(BcPackError::UnsupportedMode(other)),
        }
    }

    /// Returns the raw numeric mode code (`1..=7`).
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns the uncompressed BCn block size in bytes (`8` for BC1/BC4, `16` for BC2/BC3/BC5/BC6H/BC7).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc4 => 8,
            Self::Bc2 | Self::Bc3 | Self::Bc5 | Self::Bc6h | Self::Bc7 => 16,
        }
    }

    /// Returns the documented lane base widths for this mode, or [`BcPackError::UnsupportedMode`]
    /// if the mode's lane layout is unspecified (`Bc2`).
    pub const fn lane_widths(self) -> Result<&'static [u8], BcPackError> {
        match self {
            Self::Bc1 => Ok(BC1_LANE_WIDTHS),
            Self::Bc2 => Err(BcPackError::UnsupportedMode(Self::Bc2 as u8)),
            Self::Bc3 => Ok(BC3_LANE_WIDTHS),
            Self::Bc4 => Ok(BC4_LANE_WIDTHS),
            Self::Bc5 => Ok(BC5_LANE_WIDTHS),
            Self::Bc6h => Ok(BC6H_LANE_WIDTHS),
            Self::Bc7 => Ok(BC7_LANE_WIDTHS),
        }
    }

    /// Returns the [`CodecParams`] describing lane widths and block granularity for this mode.
    pub fn codec_params(self) -> Result<CodecParams, BcPackError> {
        CodecParams::for_mode(self)
    }
}

impl TryFrom<u8> for BcPackMode {
    type Error = BcPackError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_raw(value)
    }
}

/// Lane width layout and block-size parameters for [`decode_lanes_with_params`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecParams {
    widths: Vec<u8>,
    block_bytes: usize,
}

impl CodecParams {
    /// Returns the documented [`CodecParams`] for a [`BcPackMode`], or
    /// [`BcPackError::UnsupportedMode`] when the lane layout is unspecified (`Bc2`).
    pub fn for_mode(mode: BcPackMode) -> Result<Self, BcPackError> {
        let widths = mode.lane_widths()?;
        Ok(Self {
            widths: widths.to_vec(),
            block_bytes: mode.block_bytes(),
        })
    }

    /// Documented 12-lane parameters for `BC1`.
    pub fn bc1() -> Self {
        Self {
            widths: BC1_LANE_WIDTHS.to_vec(),
            block_bytes: BcPackMode::Bc1.block_bytes(),
        }
    }

    /// Documented 12-lane parameters for `BC3`.
    pub fn bc3() -> Self {
        Self {
            widths: BC3_LANE_WIDTHS.to_vec(),
            block_bytes: BcPackMode::Bc3.block_bytes(),
        }
    }

    /// Documented 12-lane parameters for `BC4`.
    pub fn bc4() -> Self {
        Self {
            widths: BC4_LANE_WIDTHS.to_vec(),
            block_bytes: BcPackMode::Bc4.block_bytes(),
        }
    }

    /// Documented 12-lane parameters for `BC5`.
    pub fn bc5() -> Self {
        Self {
            widths: BC5_LANE_WIDTHS.to_vec(),
            block_bytes: BcPackMode::Bc5.block_bytes(),
        }
    }

    /// Documented 16-lane parameters for `BC6H`.
    pub fn bc6h() -> Self {
        Self {
            widths: BC6H_LANE_WIDTHS.to_vec(),
            block_bytes: BcPackMode::Bc6h.block_bytes(),
        }
    }

    /// Documented 16-lane parameters for `BC7`.
    pub fn bc7() -> Self {
        Self {
            widths: BC7_LANE_WIDTHS.to_vec(),
            block_bytes: BcPackMode::Bc7.block_bytes(),
        }
    }

    /// Builds custom [`CodecParams`] with `CODING_UNIT_BYTES` (`8`) block granularity.
    ///
    /// Rejects an empty lane list or any width outside `1..=8`.
    pub fn with_widths(widths: &[u8]) -> Result<Self, BcPackError> {
        Self::with_widths_and_block_bytes(widths, CODING_UNIT_BYTES)
    }

    /// Builds custom [`CodecParams`] with explicit block granularity (a non-zero multiple of
    /// [`CODING_UNIT_BYTES`]).
    pub fn with_widths_and_block_bytes(
        widths: &[u8],
        block_bytes: usize,
    ) -> Result<Self, BcPackError> {
        if widths.is_empty()
            || widths
                .iter()
                .any(|&w| !(model::MIN_WIDTH..=model::MAX_WIDTH).contains(&w))
            || block_bytes == 0
            || !block_bytes.is_multiple_of(CODING_UNIT_BYTES)
        {
            return Err(BcPackError::InvalidHeader);
        }
        Ok(Self {
            widths: widths.to_vec(),
            block_bytes,
        })
    }

    /// Base symbol widths (`1..=8` bits) for each lane in lane order.
    pub fn widths(&self) -> &[u8] {
        &self.widths
    }

    /// Number of interleaved lanes.
    pub fn lane_count(&self) -> usize {
        self.widths.len()
    }

    /// Required block granularity in output bytes (`8` or `16` for standard BCn formats).
    pub const fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Output bytes covered by one coding unit (one symbol per lane, always `8`).
    pub const fn unit_bytes(&self) -> usize {
        CODING_UNIT_BYTES
    }
}

/// Errors returned by BCPack entropy decoding and block reconstruction.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BcPackError {
    /// Mode code is unknown or its block reconstruction / lane layout is not implemented.
    #[error("unsupported BCPack mode: {0}")]
    UnsupportedMode(u8),
    /// Input stream ended before all lanes completed their records.
    #[error("truncated BCPack input stream")]
    TruncatedInput,
    /// Record header or codec parameter configuration is invalid.
    #[error("invalid BCPack record header")]
    InvalidHeader,
    /// Destination buffer is smaller than required by the stream or block size.
    #[error("BCPack output buffer too small: expected at least {expected} bytes, got {actual}")]
    OutputTooSmall {
        /// Minimum expected output buffer size in bytes.
        expected: usize,
        /// Actual output buffer size supplied by the caller.
        actual: usize,
    },
    /// Destination buffer length does not match the decoded chunk size or block granularity.
    #[error("BCPack output size mismatch: expected {expected} bytes, got {actual}")]
    OutputSizeMismatch {
        /// Expected output size in bytes.
        expected: usize,
        /// Actual output size supplied by the caller.
        actual: usize,
    },
    /// Record hit `FIN` slot `0` prematurely or terminated with a state other than `L = 2^24`.
    #[error("invalid BCPack rANS FIN state at record boundary")]
    InvalidFinState,
    /// Stream violates structural invariants (unconsumed trailing bytes, zero state, invalid lane symbol, or deadlock).
    #[error("corrupt BCPack stream")]
    CorruptStream,
    /// Runtime `BC1` reconstruction tables (or a referenced history entry) were not supplied.
    #[error("missing runtime BC1 reconstruction tables")]
    MissingTables,
}

/// Decodes a `BC1` BCPack chunk from `src` and reconstructs exact `BC1` blocks into `dst`.
///
/// `dst.len()` MUST equal the exact uncompressed chunk byte size (a positive multiple of 8).
/// Both undersized and oversized destination buffers are rejected. On error, `dst` is not
/// modified.
pub fn decompress_bc1(
    src: &[u8],
    dst: &mut [u8],
    tables: &Bc1Tables,
) -> Result<usize, BcPackError> {
    let lanes = decode_lanes(BcPackMode::Bc1, src, dst.len())?;
    bc1::reconstruct_bc1(&lanes, tables, dst)?;
    Ok(dst.len())
}

/// Top-level BCPack decompression entry point for DirectStorage integration.
///
/// Validates `mode`, `src`, and exact `dst.len()`. For [`BcPackMode::Bc1`], requires runtime
/// `tables` and writes the exact reconstructed `BC1` blocks into `dst`, returning `Ok(dst.len())`.
///
/// For `BC3`, `BC4`, `BC5`, `BC6H`, and `BC7`, block reconstruction is tracked as a follow-up
/// slice so this function fails closed with [`BcPackError::UnsupportedMode`]; use
/// [`decode_lanes`] to decode their entropy lanes directly.
pub fn decompress(
    mode: BcPackMode,
    src: &[u8],
    dst: &mut [u8],
    tables: Option<&Bc1Tables>,
) -> Result<usize, BcPackError> {
    match mode {
        BcPackMode::Bc1 => {
            if src.is_empty() {
                return Err(BcPackError::TruncatedInput);
            }
            let block_bytes = mode.block_bytes();
            if dst.len() < block_bytes {
                return Err(BcPackError::OutputTooSmall {
                    expected: block_bytes,
                    actual: dst.len(),
                });
            }
            if !dst.len().is_multiple_of(block_bytes) {
                return Err(BcPackError::OutputSizeMismatch {
                    expected: (dst.len() / block_bytes) * block_bytes,
                    actual: dst.len(),
                });
            }
            let Some(tables) = tables else {
                return Err(BcPackError::MissingTables);
            };
            decompress_bc1(src, dst, tables)
        }
        BcPackMode::Bc2
        | BcPackMode::Bc3
        | BcPackMode::Bc4
        | BcPackMode::Bc5
        | BcPackMode::Bc6h
        | BcPackMode::Bc7 => Err(BcPackError::UnsupportedMode(mode.as_raw())),
    }
}
