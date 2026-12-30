//! Clean-room runtime binary loader for BCPack reconstruction tables.
//!
//! No learned or proprietary tables are embedded in this repository. Callers supply per-mode
//! versioned binary files (`bc1.bin`, `bc3.bin`, `bc4.bin`, `bc5.bin`, `bc6h.bin`, `bc7.bin`)
//! in a directory via [`load_dir`], or parse individual blobs with [`parse_bc1_tables`],
//! [`parse_bcn_tables`], [`parse_bc6h_tables`], and [`parse_bc7_tables`].
//!
//! # Versioned Binary Format (Version `1`)
//!
//! All multi-byte integers are encoded in little-endian byte order. Trailing bytes, truncated
//! payloads, non-zero reserved/padding bits, and invalid table entries are strictly rejected.
//! Tables are always constructed through the validating [`Bc1Tables::new`], [`BcnTables::new`],
//! [`Bc6hTables::new`], and [`Bc7Tables::new`] constructors.
//!
//! ## Common 16-Byte Header
//!
//! | Offset | Size | Field | Value |
//! |--------|------|-------|-------|
//! | `0` | `8` | `magic` | `b"NYXBCPT\0"` |
//! | `8` | `4` | `version` | `1u32` (LE) |
//! | `12` | `1` | `mode` | Raw [`BcPackMode`] (`1`, `3`, `4`, `5`, `6`, or `7`) |
//! | `13` | `3` | `reserved` | `[0, 0, 0]` (must be zero) |
//!
//! ## Optional Sub-Table Section Encoding
//!
//! Each optional table array of length `N` is stored as:
//! 1. Presence bitmap of `ceil(N / 8)` bytes, LSB-first (bit `i % 8` of byte `i / 8` is `1` iff
//!    entry `i` is `Some`). Unused high bits in the final bitmap byte (`i >= N`) MUST be `0`.
//! 2. `payload_len: u32` (LE) — exact byte count of the serialized present entries, which MUST
//!    equal `present_count * ENTRY_BYTES`.
//! 3. Serialized payloads for every present entry in ascending index order.
//!
//! ## Per-Mode Bodies (Immediately Following the 16-Byte Header)
//!
//! - **`bc1.bin` (`mode = 1`)**:
//!   - `history`: optional section of `255` entries, `6` bytes each (`[r0, g0, b0, r1, g1, b1]`).
//!   - `quadrant_codes`: fixed `256` bytes (bijection on `0..=255`).
//!   - Optionally the tag `b"IXH1"` and `index_history`: optional section of `255` entries,
//!     `4` bytes each (two bits of endpoint-line position per pixel, pixel `0` lowest, LE).
//! - **`bc3.bin` (`mode = 3`), `bc4.bin` (`mode = 4`), `bc5.bin` (`mode = 5`)**:
//!   - `pairs`: optional section of `64` entries, `2` bytes each.
//!   - `quads`: optional section of `256` entries, `4` bytes each.
//!   - `dictionary`: optional section of `255` entries, `40` bytes each (`ep: [u8; 8]`,
//!     `ix: [u8; 32]`).
//! - **`bc6h.bin` (`mode = 6`)**:
//!   - `endpoints`: optional section of `255` entries, `24` bytes each (`[[u16; 4]; 3]` LE,
//!     channel-major).
//!   - `indices`: optional section of `255` entries, `32` bytes each (`[i16; 16]` LE).
//! - **`bc7.bin` (`mode = 7`)**:
//!   - `controls`: optional section of `512` entries, `4` bytes each
//!     (`[mode, partition, rotation, index_selection]`).
//!   - `dictionary`: optional section of `255` entries, `57` bytes each (`subsets: u8`,
//!     `ep: [[u8; 8]; 3]`, `ix: [[u8; 16]; 2]`).

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::Path;

use super::bc1::{BC1_HISTORY_LEN, BC1_QUADRANT_TABLE_LEN, Bc1Tables};
use super::bc6h::Bc6hTables;
use super::bc7::{BC7_CONTROL_TABLE_LEN, Bc7Control, Bc7State, Bc7Tables};
use super::bcn::{BCN_PAIR_TABLE_LEN, BCN_QUAD_TABLE_LEN, BcnState, BcnTables};
use super::common::DICTIONARY_LEN;
use super::{BcPackError, BcPackMode, BcPackTables};

/// 8-byte file magic identifying versioned Nyxia BCPack table blobs.
pub const BCPACK_TABLE_MAGIC: [u8; 8] = *b"NYXBCPT\0";

/// Supported binary format version for BCPack table blobs.
pub const BCPACK_TABLE_FORMAT_VERSION: u32 = 1;

/// Fixed byte size of the common blob header.
pub const BCPACK_TABLE_HEADER_LEN: usize = 16;

const BC1_HISTORY_ENTRY_BYTES: usize = 6;
const BC1_INDEX_ENTRY_BYTES: usize = 4;
/// Starts the part of `bc1.bin` that files written before it lack.
const BC1_INDEX_TAG: &[u8; 4] = b"IXH1";
const BCN_PAIR_ENTRY_BYTES: usize = 2;
const BCN_QUAD_ENTRY_BYTES: usize = 4;
const BCN_DICT_ENTRY_BYTES: usize = 8 + 32;
const BC6H_ENDPOINT_ENTRY_BYTES: usize = 3 * 4 * 2;
const BC6H_INDEX_ENTRY_BYTES: usize = 16 * 2;
const BC7_CONTROL_ENTRY_BYTES: usize = 4;
const BC7_DICT_ENTRY_BYTES: usize = 1 + 3 * 8 + 2 * 16;

const FILE_BC1: &str = "bc1.bin";
const FILE_BC3: &str = "bc3.bin";
const FILE_BC4: &str = "bc4.bin";
const FILE_BC5: &str = "bc5.bin";
const FILE_BC6H: &str = "bc6h.bin";
const FILE_BC7: &str = "bc7.bin";
const FILE_DIR: &str = "<dir>";

/// Owned bundle of optional validated runtime reconstruction tables for all six documented
/// BCPack modes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BcPackTableSet {
    /// Runtime tables for `BC1` (`bc1.bin`).
    pub bc1: Option<Bc1Tables>,
    /// Runtime tables for `BC3` (`bc3.bin`).
    pub bc3: Option<BcnTables>,
    /// Runtime tables for `BC4` (`bc4.bin`).
    pub bc4: Option<BcnTables>,
    /// Runtime tables for `BC5` (`bc5.bin`).
    pub bc5: Option<BcnTables>,
    /// Runtime tables for `BC6H` (`bc6h.bin`).
    pub bc6h: Option<Bc6hTables>,
    /// Runtime tables for `BC7` (`bc7.bin`).
    pub bc7: Option<Bc7Tables>,
}

impl BcPackTableSet {
    /// Returns a borrowed [`BcPackTables`] handle for `mode`, or `None` if that mode has no
    /// loaded table (or is [`BcPackMode::Bc2`]).
    #[must_use]
    pub fn as_tables(&self, mode: BcPackMode) -> Option<BcPackTables<'_>> {
        match mode {
            BcPackMode::Bc1 => self.bc1.as_ref().map(BcPackTables::Bc1),
            BcPackMode::Bc2 => None,
            BcPackMode::Bc3 => self.bc3.as_ref().map(BcPackTables::Bc3),
            BcPackMode::Bc4 => self.bc4.as_ref().map(BcPackTables::Bc4),
            BcPackMode::Bc5 => self.bc5.as_ref().map(BcPackTables::Bc5),
            BcPackMode::Bc6h => self.bc6h.as_ref().map(BcPackTables::Bc6h),
            BcPackMode::Bc7 => self.bc7.as_ref().map(BcPackTables::Bc7),
        }
    }

    /// Returns the number of modes (`0..=6`) currently populated in this set.
    #[must_use]
    pub fn loaded_count(&self) -> usize {
        usize::from(self.bc1.is_some())
            + usize::from(self.bc3.is_some())
            + usize::from(self.bc4.is_some())
            + usize::from(self.bc5.is_some())
            + usize::from(self.bc6h.is_some())
            + usize::from(self.bc7.is_some())
    }
}

/// Privacy-safe errors returned when loading or parsing runtime BCPack table files.
///
/// No host paths or raw table payloads are embedded in error messages.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BcPackTableLoadError {
    /// Failed to access or read the directory or a per-mode table file.
    #[error("failed to read BCPack table entry '{file}': {kind:?}")]
    Io {
        /// Static filename tag (`"bc1.bin"`, ..., or `"<dir>"`).
        file: &'static str,
        /// Underlying OS I/O error kind.
        kind: std::io::ErrorKind,
    },
    /// File header magic did not match [`BCPACK_TABLE_MAGIC`].
    #[error("BCPack table file '{file}' has invalid magic")]
    BadMagic {
        /// Static filename tag.
        file: &'static str,
    },
    /// File header format version is unsupported.
    #[error("BCPack table file '{file}' has unsupported version {version}")]
    UnsupportedVersion {
        /// Static filename tag.
        file: &'static str,
        /// Version value found in the header.
        version: u32,
    },
    /// File header mode byte did not match the expected mode for that file/parser.
    #[error("BCPack table file '{file}' mode mismatch: expected {expected}, got {actual}")]
    ModeMismatch {
        /// Static filename tag.
        file: &'static str,
        /// Expected raw [`BcPackMode`] code.
        expected: u8,
        /// Actual mode code found in the header.
        actual: u8,
    },
    /// One or more reserved header bytes were non-zero.
    #[error("BCPack table file '{file}' has non-zero reserved header bytes")]
    InvalidReserved {
        /// Static filename tag.
        file: &'static str,
    },
    /// Input ended before the expected header or section payload completed.
    #[error("BCPack table file '{file}' is truncated")]
    Truncated {
        /// Static filename tag.
        file: &'static str,
    },
    /// Input contained unexpected bytes after the end of the final section (or exceeded the
    /// maximum valid encoded size for its mode).
    #[error("BCPack table file '{file}' has unexpected trailing bytes ({count})")]
    TrailingBytes {
        /// Static filename tag.
        file: &'static str,
        /// Number of extra bytes beyond the expected end of the blob.
        count: usize,
    },
    /// Presence bitmap had non-zero padding bits beyond entry count `N`.
    #[error("BCPack table file '{file}' has non-zero presence bitmap padding bits")]
    InvalidBitmap {
        /// Static filename tag.
        file: &'static str,
    },
    /// Section payload byte count did not match `present_count * entry_size`.
    #[error(
        "BCPack table file '{file}' has invalid section byte count: expected {expected}, got {actual}"
    )]
    InvalidLength {
        /// Static filename tag.
        file: &'static str,
        /// Expected byte count derived from the presence bitmap.
        expected: u32,
        /// Recorded `payload_len` field value.
        actual: u32,
    },
    /// Parsed table values failed structural validation in the corresponding `::new` constructor.
    #[error("BCPack table file '{file}' failed validation: {source}")]
    Validation {
        /// Static filename tag.
        file: &'static str,
        /// Underlying [`BcPackError`] from the validating constructor.
        #[source]
        source: BcPackError,
    },
}

const fn bitmap_len(count: usize) -> usize {
    count.div_ceil(8)
}

const fn max_section_bytes(count: usize, entry_bytes: usize) -> usize {
    bitmap_len(count) + 4 + count * entry_bytes
}

/// Returns the maximum valid encoded blob byte size for a supported [`BcPackMode`].
#[must_use]
pub const fn max_encoded_bytes(mode: BcPackMode) -> Option<usize> {
    match mode {
        BcPackMode::Bc1 => Some(
            BCPACK_TABLE_HEADER_LEN
                + max_section_bytes(BC1_HISTORY_LEN, BC1_HISTORY_ENTRY_BYTES)
                + BC1_QUADRANT_TABLE_LEN
                + BC1_INDEX_TAG.len()
                + max_section_bytes(BC1_HISTORY_LEN, BC1_INDEX_ENTRY_BYTES),
        ),
        BcPackMode::Bc2 => None,
        BcPackMode::Bc3 | BcPackMode::Bc4 | BcPackMode::Bc5 => Some(
            BCPACK_TABLE_HEADER_LEN
                + max_section_bytes(BCN_PAIR_TABLE_LEN, BCN_PAIR_ENTRY_BYTES)
                + max_section_bytes(BCN_QUAD_TABLE_LEN, BCN_QUAD_ENTRY_BYTES)
                + max_section_bytes(DICTIONARY_LEN, BCN_DICT_ENTRY_BYTES),
        ),
        BcPackMode::Bc6h => Some(
            BCPACK_TABLE_HEADER_LEN
                + max_section_bytes(DICTIONARY_LEN, BC6H_ENDPOINT_ENTRY_BYTES)
                + max_section_bytes(DICTIONARY_LEN, BC6H_INDEX_ENTRY_BYTES),
        ),
        BcPackMode::Bc7 => Some(
            BCPACK_TABLE_HEADER_LEN
                + max_section_bytes(BC7_CONTROL_TABLE_LEN, BC7_CONTROL_ENTRY_BYTES)
                + max_section_bytes(DICTIONARY_LEN, BC7_DICT_ENTRY_BYTES),
        ),
    }
}

const fn file_name_for_mode(mode: BcPackMode) -> &'static str {
    match mode {
        BcPackMode::Bc1 => FILE_BC1,
        BcPackMode::Bc2 => "bc2.bin",
        BcPackMode::Bc3 => FILE_BC3,
        BcPackMode::Bc4 => FILE_BC4,
        BcPackMode::Bc5 => FILE_BC5,
        BcPackMode::Bc6h => FILE_BC6H,
        BcPackMode::Bc7 => FILE_BC7,
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    file: &'static str,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], file: &'static str) -> Self {
        Self { data, pos: 0, file }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], BcPackTableLoadError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(BcPackTableLoadError::Truncated { file: self.file })?;
        if end > self.data.len() {
            return Err(BcPackTableLoadError::Truncated { file: self.file });
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], BcPackTableLoadError> {
        let slice = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn take_u32_le(&mut self) -> Result<u32, BcPackTableLoadError> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }

    fn read_header(&mut self, expected_mode: BcPackMode) -> Result<(), BcPackTableLoadError> {
        let magic = self.take_array::<8>()?;
        if magic != BCPACK_TABLE_MAGIC {
            return Err(BcPackTableLoadError::BadMagic { file: self.file });
        }
        let version = self.take_u32_le()?;
        if version != BCPACK_TABLE_FORMAT_VERSION {
            return Err(BcPackTableLoadError::UnsupportedVersion {
                file: self.file,
                version,
            });
        }
        let mode_byte = self.take_array::<1>()?[0];
        if mode_byte != expected_mode.as_raw() {
            return Err(BcPackTableLoadError::ModeMismatch {
                file: self.file,
                expected: expected_mode.as_raw(),
                actual: mode_byte,
            });
        }
        let reserved = self.take_array::<3>()?;
        if reserved != [0, 0, 0] {
            return Err(BcPackTableLoadError::InvalidReserved { file: self.file });
        }
        Ok(())
    }

    fn read_optional_section<T: Copy, const N: usize>(
        &mut self,
        entry_bytes: usize,
        mut decode_entry: impl FnMut(&[u8]) -> T,
    ) -> Result<[Option<T>; N], BcPackTableLoadError> {
        let bm_len = bitmap_len(N);
        let bitmap = self.take(bm_len)?;
        let rem = N % 8;
        if rem != 0 {
            let mask = !((1u8 << rem) - 1);
            if let Some(&last) = bitmap.last()
                && (last & mask) != 0
            {
                return Err(BcPackTableLoadError::InvalidBitmap { file: self.file });
            }
        }

        let present_count = (0..N)
            .filter(|&i| (bitmap[i / 8] >> (i % 8)) & 1 != 0)
            .count();
        let expected_len = present_count
            .checked_mul(entry_bytes)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(BcPackTableLoadError::InvalidLength {
                file: self.file,
                expected: u32::MAX,
                actual: 0,
            })?;
        let recorded_len = self.take_u32_le()?;
        if recorded_len != expected_len {
            return Err(BcPackTableLoadError::InvalidLength {
                file: self.file,
                expected: expected_len,
                actual: recorded_len,
            });
        }

        let mut out = [None; N];
        for (i, slot) in out.iter_mut().enumerate() {
            if (bitmap[i / 8] >> (i % 8)) & 1 != 0 {
                let raw = self.take(entry_bytes)?;
                *slot = Some(decode_entry(raw));
            }
        }
        Ok(out)
    }

    fn finish(self) -> Result<(), BcPackTableLoadError> {
        if self.pos != self.data.len() {
            return Err(BcPackTableLoadError::TrailingBytes {
                file: self.file,
                count: self.data.len() - self.pos,
            });
        }
        Ok(())
    }
}

fn write_header(out: &mut Vec<u8>, mode: BcPackMode) {
    out.extend_from_slice(&BCPACK_TABLE_MAGIC);
    out.extend_from_slice(&BCPACK_TABLE_FORMAT_VERSION.to_le_bytes());
    out.push(mode.as_raw());
    out.extend_from_slice(&[0, 0, 0]);
}

fn write_optional_section<T, const N: usize>(
    out: &mut Vec<u8>,
    entries: &[Option<T>; N],
    entry_bytes: usize,
    mut encode_entry: impl FnMut(&mut Vec<u8>, &T),
) {
    let bm_len = bitmap_len(N);
    let mut bitmap = vec![0u8; bm_len];
    let mut present_count = 0usize;
    for (i, entry) in entries.iter().enumerate() {
        if entry.is_some() {
            bitmap[i / 8] |= 1u8 << (i % 8);
            present_count += 1;
        }
    }
    out.extend_from_slice(&bitmap);
    let payload_len = (present_count * entry_bytes) as u32;
    out.extend_from_slice(&payload_len.to_le_bytes());
    for entry in entries.iter().flatten() {
        encode_entry(out, entry);
    }
}

/// Parses and validates a versioned `bc1.bin` blob into [`Bc1Tables`].
pub fn parse_bc1_tables(bytes: &[u8]) -> Result<Bc1Tables, BcPackTableLoadError> {
    let mut cur = Cursor::new(bytes, FILE_BC1);
    cur.read_header(BcPackMode::Bc1)?;
    let history: [Option<[u8; 6]>; BC1_HISTORY_LEN] = cur
        .read_optional_section(BC1_HISTORY_ENTRY_BYTES, |raw| {
            [raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]]
        })?;
    let quadrant_codes = cur.take_array::<BC1_QUADRANT_TABLE_LEN>()?;
    let mut index_history = [None; BC1_HISTORY_LEN];
    if cur.data[cur.pos..].starts_with(BC1_INDEX_TAG) {
        cur.take(BC1_INDEX_TAG.len())?;
        index_history = cur.read_optional_section(BC1_INDEX_ENTRY_BYTES, |raw| {
            u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
        })?;
    }
    cur.finish()?;
    let tables = Bc1Tables::new(history, quadrant_codes).map_err(|source| {
        BcPackTableLoadError::Validation {
            file: FILE_BC1,
            source,
        }
    })?;
    Ok(tables.with_index_history(index_history))
}

/// Parses and validates a versioned `bc3.bin`, `bc4.bin`, or `bc5.bin` blob into [`BcnTables`].
pub fn parse_bcn_tables(
    expected_mode: BcPackMode,
    bytes: &[u8],
) -> Result<BcnTables, BcPackTableLoadError> {
    let file = file_name_for_mode(expected_mode);
    if !matches!(
        expected_mode,
        BcPackMode::Bc3 | BcPackMode::Bc4 | BcPackMode::Bc5
    ) {
        return Err(BcPackTableLoadError::Validation {
            file,
            source: BcPackError::UnsupportedMode(expected_mode.as_raw()),
        });
    }
    let mut cur = Cursor::new(bytes, file);
    cur.read_header(expected_mode)?;
    let pairs: [Option<[u8; 2]>; BCN_PAIR_TABLE_LEN] =
        cur.read_optional_section(BCN_PAIR_ENTRY_BYTES, |raw| [raw[0], raw[1]])?;
    let quads: [Option<[u8; 4]>; BCN_QUAD_TABLE_LEN] =
        cur.read_optional_section(BCN_QUAD_ENTRY_BYTES, |raw| [raw[0], raw[1], raw[2], raw[3]])?;
    let dictionary: [Option<BcnState>; DICTIONARY_LEN] =
        cur.read_optional_section(BCN_DICT_ENTRY_BYTES, |raw| {
            let mut state = BcnState::default();
            state.ep.copy_from_slice(&raw[0..8]);
            state.ix.copy_from_slice(&raw[8..40]);
            state
        })?;
    cur.finish()?;
    BcnTables::new(expected_mode, pairs, quads, dictionary)
        .map_err(|source| BcPackTableLoadError::Validation { file, source })
}

/// Parses and validates a versioned `bc6h.bin` blob into [`Bc6hTables`].
pub fn parse_bc6h_tables(bytes: &[u8]) -> Result<Bc6hTables, BcPackTableLoadError> {
    let mut cur = Cursor::new(bytes, FILE_BC6H);
    cur.read_header(BcPackMode::Bc6h)?;
    let endpoints: [Option<[[u16; 4]; 3]>; DICTIONARY_LEN] =
        cur.read_optional_section(BC6H_ENDPOINT_ENTRY_BYTES, |raw| {
            let mut ep = [[0u16; 4]; 3];
            for (c, row) in ep.iter_mut().enumerate() {
                for (e, slot) in row.iter_mut().enumerate() {
                    let off = (c * 4 + e) * 2;
                    *slot = u16::from_le_bytes([raw[off], raw[off + 1]]);
                }
            }
            ep
        })?;
    let indices: [Option<[i16; 16]>; DICTIONARY_LEN] =
        cur.read_optional_section(BC6H_INDEX_ENTRY_BYTES, |raw| {
            let mut ix = [0i16; 16];
            for (p, slot) in ix.iter_mut().enumerate() {
                let off = p * 2;
                *slot = i16::from_le_bytes([raw[off], raw[off + 1]]);
            }
            ix
        })?;
    cur.finish()?;
    Bc6hTables::new(endpoints, indices).map_err(|source| BcPackTableLoadError::Validation {
        file: FILE_BC6H,
        source,
    })
}

/// Parses and validates a versioned `bc7.bin` blob into [`Bc7Tables`].
pub fn parse_bc7_tables(bytes: &[u8]) -> Result<Bc7Tables, BcPackTableLoadError> {
    let mut cur = Cursor::new(bytes, FILE_BC7);
    cur.read_header(BcPackMode::Bc7)?;
    let controls: [Option<Bc7Control>; BC7_CONTROL_TABLE_LEN] =
        cur.read_optional_section(BC7_CONTROL_ENTRY_BYTES, |raw| Bc7Control {
            mode: raw[0],
            partition: raw[1],
            rotation: raw[2],
            index_selection: raw[3],
        })?;
    let dictionary: [Option<Bc7State>; DICTIONARY_LEN] =
        cur.read_optional_section(BC7_DICT_ENTRY_BYTES, |raw| {
            let mut state = Bc7State {
                subsets: raw[0],
                ..Bc7State::default()
            };
            for (s, row) in state.ep.iter_mut().enumerate() {
                let off = 1 + s * 8;
                row.copy_from_slice(&raw[off..off + 8]);
            }
            for (set, row) in state.ix.iter_mut().enumerate() {
                let off = 1 + 24 + set * 16;
                row.copy_from_slice(&raw[off..off + 16]);
            }
            state
        })?;
    cur.finish()?;
    Bc7Tables::new(controls, dictionary).map_err(|source| BcPackTableLoadError::Validation {
        file: FILE_BC7,
        source,
    })
}

/// Serializes validated [`Bc1Tables`] into a versioned `bc1.bin` blob.
#[must_use]
pub fn encode_bc1_tables(tables: &Bc1Tables) -> Vec<u8> {
    let mut out = Vec::new();
    write_header(&mut out, BcPackMode::Bc1);
    write_optional_section(
        &mut out,
        tables.history(),
        BC1_HISTORY_ENTRY_BYTES,
        |buf, entry| buf.extend_from_slice(entry),
    );
    out.extend_from_slice(tables.quadrant_codes());
    if tables.index_history().iter().any(Option::is_some) {
        out.extend_from_slice(BC1_INDEX_TAG);
        write_optional_section(
            &mut out,
            tables.index_history(),
            BC1_INDEX_ENTRY_BYTES,
            |buf, entry| buf.extend_from_slice(&entry.to_le_bytes()),
        );
    }
    out
}

/// Serializes validated [`BcnTables`] into a versioned `bc3.bin`, `bc4.bin`, or `bc5.bin` blob.
#[must_use]
pub fn encode_bcn_tables(tables: &BcnTables) -> Vec<u8> {
    let mut out = Vec::new();
    write_header(&mut out, tables.mode());
    write_optional_section(
        &mut out,
        tables.pairs(),
        BCN_PAIR_ENTRY_BYTES,
        |buf, entry| buf.extend_from_slice(entry),
    );
    write_optional_section(
        &mut out,
        tables.quads(),
        BCN_QUAD_ENTRY_BYTES,
        |buf, entry| buf.extend_from_slice(entry),
    );
    write_optional_section(
        &mut out,
        tables.dictionary(),
        BCN_DICT_ENTRY_BYTES,
        |buf, state| {
            buf.extend_from_slice(&state.ep);
            buf.extend_from_slice(&state.ix);
        },
    );
    out
}

/// Serializes validated [`Bc6hTables`] into a versioned `bc6h.bin` blob.
#[must_use]
pub fn encode_bc6h_tables(tables: &Bc6hTables) -> Vec<u8> {
    let mut out = Vec::new();
    write_header(&mut out, BcPackMode::Bc6h);
    write_optional_section(
        &mut out,
        tables.endpoints(),
        BC6H_ENDPOINT_ENTRY_BYTES,
        |buf, ep| {
            for row in ep {
                for &val in row {
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
        },
    );
    write_optional_section(
        &mut out,
        tables.indices(),
        BC6H_INDEX_ENTRY_BYTES,
        |buf, ix| {
            for &val in ix {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        },
    );
    out
}

/// Serializes validated [`Bc7Tables`] into a versioned `bc7.bin` blob.
#[must_use]
pub fn encode_bc7_tables(tables: &Bc7Tables) -> Vec<u8> {
    let mut out = Vec::new();
    write_header(&mut out, BcPackMode::Bc7);
    write_optional_section(
        &mut out,
        tables.controls(),
        BC7_CONTROL_ENTRY_BYTES,
        |buf, ctrl| {
            buf.push(ctrl.mode);
            buf.push(ctrl.partition);
            buf.push(ctrl.rotation);
            buf.push(ctrl.index_selection);
        },
    );
    write_optional_section(
        &mut out,
        tables.dictionary(),
        BC7_DICT_ENTRY_BYTES,
        |buf, state| {
            buf.push(state.subsets);
            for row in &state.ep {
                buf.extend_from_slice(row);
            }
            for row in &state.ix {
                buf.extend_from_slice(row);
            }
        },
    );
    out
}

fn read_optional_file(
    dir: &Path,
    mode: BcPackMode,
) -> Result<Option<Vec<u8>>, BcPackTableLoadError> {
    let file = file_name_for_mode(mode);
    let max_bytes = max_encoded_bytes(mode).unwrap_or(0);
    let path = dir.join(file);
    let mut handle = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(BcPackTableLoadError::Io {
                file,
                kind: err.kind(),
            });
        }
    };
    let mut buf = Vec::new();
    // Read at most `max_bytes + 1` bytes so oversized files fail closed without unbounded allocation.
    let limit = (max_bytes as u64).saturating_add(1);
    handle
        .by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|err| BcPackTableLoadError::Io {
            file,
            kind: err.kind(),
        })?;
    if buf.len() > max_bytes {
        return Err(BcPackTableLoadError::TrailingBytes {
            file,
            count: buf.len() - max_bytes,
        });
    }
    Ok(Some(buf))
}

/// Loads all present per-mode versioned table files (`bc1.bin`, `bc3.bin`, `bc4.bin`, `bc5.bin`,
/// `bc6h.bin`, `bc7.bin`) from `dir`.
///
/// Missing individual mode files leave that mode `None`. A missing/inaccessible `dir` or any
/// malformed present file returns an error without embedding host paths or table contents.
pub fn load_dir(dir: &Path) -> Result<BcPackTableSet, BcPackTableLoadError> {
    let meta = std::fs::metadata(dir).map_err(|err| BcPackTableLoadError::Io {
        file: FILE_DIR,
        kind: err.kind(),
    })?;
    if !meta.is_dir() {
        return Err(BcPackTableLoadError::Io {
            file: FILE_DIR,
            kind: std::io::ErrorKind::NotADirectory,
        });
    }

    let bc1 = read_optional_file(dir, BcPackMode::Bc1)?
        .map(|b| parse_bc1_tables(&b))
        .transpose()?;
    let bc3 = read_optional_file(dir, BcPackMode::Bc3)?
        .map(|b| parse_bcn_tables(BcPackMode::Bc3, &b))
        .transpose()?;
    let bc4 = read_optional_file(dir, BcPackMode::Bc4)?
        .map(|b| parse_bcn_tables(BcPackMode::Bc4, &b))
        .transpose()?;
    let bc5 = read_optional_file(dir, BcPackMode::Bc5)?
        .map(|b| parse_bcn_tables(BcPackMode::Bc5, &b))
        .transpose()?;
    let bc6h = read_optional_file(dir, BcPackMode::Bc6h)?
        .map(|b| parse_bc6h_tables(&b))
        .transpose()?;
    let bc7 = read_optional_file(dir, BcPackMode::Bc7)?
        .map(|b| parse_bc7_tables(&b))
        .transpose()?;

    Ok(BcPackTableSet {
        bc1,
        bc3,
        bc4,
        bc5,
        bc6h,
        bc7,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "nyxia_bcpack_loader_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn identity_bc1_quads() -> [u8; BC1_QUADRANT_TABLE_LEN] {
        std::array::from_fn(|i| i as u8)
    }

    fn sample_bc1(partial: bool) -> Bc1Tables {
        let mut history = [None; BC1_HISTORY_LEN];
        history[0] = Some([1, 2, 3, 4, 5, 6]);
        history[254] = Some([31, 63, 31, 0, 0, 0]);
        if !partial {
            for (i, slot) in history.iter_mut().enumerate() {
                *slot = Some([
                    (i % 32) as u8,
                    (i % 64) as u8,
                    ((i * 3) % 32) as u8,
                    ((i + 5) % 32) as u8,
                    ((i * 2) % 64) as u8,
                    ((i + 11) % 32) as u8,
                ]);
            }
        }
        Bc1Tables::new(history, identity_bc1_quads()).expect("valid bc1 tables")
    }

    fn sample_bcn(mode: BcPackMode, partial: bool) -> BcnTables {
        let mut pairs = [None; BCN_PAIR_TABLE_LEN];
        pairs[0] = Some([1, 2]);
        pairs[63] = Some([7, 0]);
        let mut quads = [None; BCN_QUAD_TABLE_LEN];
        if mode == BcPackMode::Bc3 {
            quads[0] = Some([0, 1, 2, 3]);
            quads[255] = Some([3, 2, 1, 0]);
        }
        let mut dict = [None; DICTIONARY_LEN];
        let mut state = BcnState::default();
        state.ep[0] = 0x81;
        state.ep[1] = 0x7F;
        if mode == BcPackMode::Bc5 {
            state.ep[2] = 0x10;
            state.ep[3] = 0x20;
        } else if mode == BcPackMode::Bc3 {
            state.ep[2..8].copy_from_slice(&[5, 10, 15, 20, 25, 30]);
        }
        for (p, slot) in state.ix.iter_mut().enumerate().take(16) {
            *slot = (p % 8) as u8;
        }
        if mode == BcPackMode::Bc5 {
            for (p, slot) in state.ix.iter_mut().enumerate().skip(16) {
                *slot = (p % 8) as u8;
            }
        } else if mode == BcPackMode::Bc3 {
            for (p, slot) in state.ix.iter_mut().enumerate().skip(16) {
                *slot = (p % 4) as u8;
            }
        }
        dict[0] = Some(state);
        if !partial {
            dict[254] = Some(state);
        }
        BcnTables::new(mode, pairs, quads, dict).expect("valid bcn tables")
    }

    fn sample_bc6h(partial: bool) -> Bc6hTables {
        let mut ep = [None; DICTIONARY_LEN];
        let mut ix = [None; DICTIONARY_LEN];
        ep[0] = Some([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]);
        ix[254] = Some([-8, -7, -1, 0, 1, 2, 3, 4, 5, 6, 7, 0, -4, 3, -2, 1]);
        if !partial {
            ep[100] = Some([[0xFFFF, 0, 0x8000, 1]; 3]);
            ix[100] = Some([0; 16]);
        }
        Bc6hTables::new(ep, ix).expect("valid bc6h tables")
    }

    fn sample_bc7(partial: bool) -> Bc7Tables {
        let mut controls = [None; BC7_CONTROL_TABLE_LEN];
        controls[0] = Some(Bc7Control {
            mode: 4,
            partition: 0,
            rotation: 2,
            index_selection: 1,
        });
        controls[511] = Some(Bc7Control {
            mode: 7,
            partition: 63,
            rotation: 0,
            index_selection: 0,
        });
        let mut dict = [None; DICTIONARY_LEN];
        let mut st = Bc7State {
            subsets: 2,
            ep: [[0x11; 8], [0x22; 8], [0; 8]],
            ix: [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; 2],
        };
        dict[0] = Some(st);
        if !partial {
            st.subsets = 3;
            dict[254] = Some(st);
        }
        Bc7Tables::new(controls, dict).expect("valid bc7 tables")
    }

    #[test]
    fn round_trip_all_six_modes_full_and_partial() {
        for partial in [false, true] {
            let bc1 = sample_bc1(partial);
            let bc1_blob = encode_bc1_tables(&bc1);
            assert_eq!(parse_bc1_tables(&bc1_blob).unwrap(), bc1);

            for mode in [BcPackMode::Bc3, BcPackMode::Bc4, BcPackMode::Bc5] {
                let bcn = sample_bcn(mode, partial);
                let blob = encode_bcn_tables(&bcn);
                assert_eq!(parse_bcn_tables(mode, &blob).unwrap(), bcn);
            }

            let bc6h = sample_bc6h(partial);
            let bc6h_blob = encode_bc6h_tables(&bc6h);
            assert_eq!(parse_bc6h_tables(&bc6h_blob).unwrap(), bc6h);

            let bc7 = sample_bc7(partial);
            let bc7_blob = encode_bc7_tables(&bc7);
            assert_eq!(parse_bc7_tables(&bc7_blob).unwrap(), bc7);
        }
    }

    #[test]
    fn rejects_trailing_bytes_truncation_bad_header_and_invalid_bitmap() {
        let bc1 = sample_bc1(true);
        let blob = encode_bc1_tables(&bc1);

        // Trailing bytes rejected.
        let mut trailing = blob.clone();
        trailing.push(0xAA);
        assert_eq!(
            parse_bc1_tables(&trailing),
            Err(BcPackTableLoadError::TrailingBytes {
                file: FILE_BC1,
                count: 1
            })
        );

        // Truncated header and payload rejected.
        assert_eq!(
            parse_bc1_tables(&blob[..8]),
            Err(BcPackTableLoadError::Truncated { file: FILE_BC1 })
        );
        assert_eq!(
            parse_bc1_tables(&blob[..blob.len() - 1]),
            Err(BcPackTableLoadError::Truncated { file: FILE_BC1 })
        );

        // Bad magic rejected.
        let mut bad_magic = blob.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            parse_bc1_tables(&bad_magic),
            Err(BcPackTableLoadError::BadMagic { file: FILE_BC1 })
        );

        // Unsupported version rejected.
        let mut bad_ver = blob.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            parse_bc1_tables(&bad_ver),
            Err(BcPackTableLoadError::UnsupportedVersion {
                file: FILE_BC1,
                version: 2
            })
        );

        // Mode mismatch rejected.
        let mut bad_mode = blob.clone();
        bad_mode[12] = BcPackMode::Bc3.as_raw();
        assert_eq!(
            parse_bc1_tables(&bad_mode),
            Err(BcPackTableLoadError::ModeMismatch {
                file: FILE_BC1,
                expected: 1,
                actual: 3
            })
        );

        // Non-zero reserved byte rejected.
        let mut bad_reserved = blob.clone();
        bad_reserved[15] = 1;
        assert_eq!(
            parse_bc1_tables(&bad_reserved),
            Err(BcPackTableLoadError::InvalidReserved { file: FILE_BC1 })
        );

        // Unused high bit in 255-entry bitmap (byte index 31, bit 7) rejected.
        let mut bad_bm = blob.clone();
        bad_bm[BCPACK_TABLE_HEADER_LEN + 31] |= 0x80;
        assert_eq!(
            parse_bc1_tables(&bad_bm),
            Err(BcPackTableLoadError::InvalidBitmap { file: FILE_BC1 })
        );

        // Wrong recorded section byte count rejected.
        let mut bad_len = blob.clone();
        let len_off = BCPACK_TABLE_HEADER_LEN + 32;
        let orig = u32::from_le_bytes(bad_len[len_off..len_off + 4].try_into().unwrap());
        bad_len[len_off..len_off + 4].copy_from_slice(&(orig + 6).to_le_bytes());
        assert_eq!(
            parse_bc1_tables(&bad_len),
            Err(BcPackTableLoadError::InvalidLength {
                file: FILE_BC1,
                expected: orig,
                actual: orig + 6
            })
        );

        // Validation failure (duplicate quadrant entry) propagates from Bc1Tables::new.
        let mut bad_quad = blob;
        let last = bad_quad.len() - 1;
        bad_quad[last] = bad_quad[last - 1];
        assert!(matches!(
            parse_bc1_tables(&bad_quad),
            Err(BcPackTableLoadError::Validation {
                file: FILE_BC1,
                source: BcPackError::CorruptStream
            })
        ));
    }

    #[test]
    fn load_dir_handles_missing_modes_full_dir_and_malformed_file() {
        let dir = unique_temp_dir("partial");
        // Empty dir leaves all modes None.
        let empty = load_dir(&dir).expect("empty dir loads");
        assert_eq!(empty.loaded_count(), 0);
        assert!(empty.as_tables(BcPackMode::Bc1).is_none());

        // Populate BC1 and BC6H only.
        let bc1 = sample_bc1(true);
        let bc6h = sample_bc6h(true);
        std::fs::write(dir.join(FILE_BC1), encode_bc1_tables(&bc1)).unwrap();
        std::fs::write(dir.join(FILE_BC6H), encode_bc6h_tables(&bc6h)).unwrap();
        let set = load_dir(&dir).expect("partial dir loads");
        assert_eq!(set.loaded_count(), 2);
        assert_eq!(set.bc1.as_ref(), Some(&bc1));
        assert!(set.bc3.is_none());
        assert!(set.bc4.is_none());
        assert!(set.bc5.is_none());
        assert_eq!(set.bc6h.as_ref(), Some(&bc6h));
        assert!(set.bc7.is_none());
        assert!(matches!(
            set.as_tables(BcPackMode::Bc1),
            Some(BcPackTables::Bc1(_))
        ));
        assert!(matches!(
            set.as_tables(BcPackMode::Bc6h),
            Some(BcPackTables::Bc6h(_))
        ));
        assert!(set.as_tables(BcPackMode::Bc2).is_none());
        assert!(set.as_tables(BcPackMode::Bc7).is_none());

        // Present malformed file returns Err.
        std::fs::write(dir.join(FILE_BC4), b"bad").unwrap();
        assert_eq!(
            load_dir(&dir),
            Err(BcPackTableLoadError::Truncated { file: FILE_BC4 })
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_dir_rejects_oversized_file_and_missing_dir() {
        let missing = unique_temp_dir("missing_parent");
        let _ = std::fs::remove_dir_all(&missing);
        assert!(matches!(
            load_dir(&missing),
            Err(BcPackTableLoadError::Io {
                file: FILE_DIR,
                kind: std::io::ErrorKind::NotFound
            })
        ));

        let dir = unique_temp_dir("oversized");
        let max_bc1 = max_encoded_bytes(BcPackMode::Bc1).unwrap();
        std::fs::write(dir.join(FILE_BC1), vec![0u8; max_bc1 + 5]).unwrap();
        assert_eq!(
            load_dir(&dir),
            Err(BcPackTableLoadError::TrailingBytes {
                file: FILE_BC1,
                count: 1
            })
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
