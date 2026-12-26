//! Versioned, chunked zstd-compressed, checksummed, atomic disk persistence and append-only WAL
//! checkpoints for [`ShaderCache`].
//!
//! Binary format v5 (little-endian):
//! - Header (204 bytes):
//!   - `magic: [u8; 8]` = `b"NYXSPVC\0"`
//!   - `format_version: u32` = `5`
//!   - `bucket_fingerprints: [[u8; 32]; 5]` (per-bucket fingerprints:
//!     `[raw, nyxs, dxbc, dxil, nobc_fssm]`)
//!   - `base_generation: u64` (unique non-zero id linking the base file to its `.wal` sibling)
//!   - `entry_count: u32`
//!   - `chunk_count: u32`
//!   - `compressed_len: u64` (sum of all chunks' `compressed_len`)
//!   - `uncompressed_len: u64` (sum of all chunks' `uncompressed_len`)
//! - Chunk directory (`chunk_count` records, 52 bytes each):
//!   - `compressed_len: u64`
//!   - `uncompressed_len: u64`
//!   - `entry_count: u32`
//!   - `chunk_blake3: [u8; 32]` (BLAKE3 over the chunk's compressed frame bytes)
//! - Chunk payloads (`compressed_len` bytes total):
//!   Sequence of `chunk_count` independent zstd level-1 compressed frames (~3 MiB uncompressed
//!   target each), decompressed and parsed in parallel across `std::thread::scope` workers.
//!   Entries are ordered by priority tier (Tier 0: `ExceededBudget` and `Failed`, Tier 1:
//!   `Compiled`; deterministic key order within each tier) across chunk boundaries.
//! - Entry layout inside each v5/WAL chunk:
//!   - `digest: [u8; 32]`
//!   - `stage: u8`
//!   - `bucket: u8` (`0 = Raw`, `1 = Nyxs`, `2 = Dxbc`, `3 = Dxil`, `4 = NobcFssm`)
//!   - `tag: u8`:
//!     - `0` (`Compiled`): `has_subgroup: u8`, `subgroup_size: u32`, `inline_sampler_count: u32`,
//!       `inline_samplers: [([u32; 4], u8); inline_sampler_count]`, `has_param_widths: u8`
//!       (`0` = `None`, `1` = `Some(spec)` followed by `present_mask: u32` + `rows: [u8; 32]`),
//!       `word_count: u32`, `words: [u32; word_count]`
//!     - `1` (`ExceededBudget`): `word_count: u64`
//!     - `2` (`Failed`): `error_kind: u8`, `message_len: u32`, `message: [u8; message_len]`
//!
//! Format v5 is a clean migration: earlier formats (v1..=v4) carry no per-bucket fingerprint
//! table or per-entry bucket tag and are discarded cleanly as `VersionMismatch`.
//!
//! Incremental WAL format (`<path>.wal`):
//! Sequence of self-contained checksummed chunks, each with a 232-byte header:
//! - `magic: [u8; 8]` = `b"NYXSPVW\0"`
//! - `format_version: u32` = `5`
//! - `bucket_fingerprints: [[u8; 32]; 5]`
//! - `base_generation: u64`
//! - `entry_count: u32`
//! - `compressed_len: u64`
//! - `uncompressed_len: u64`
//! - `chunk_blake3: [u8; 32]`
//! followed by a single zstd level-1 frame of v5-encoded entries.

#[cfg(doc)]
use crate::shader::ShaderCache;

include!(concat!(env!("OUT_DIR"), "/shader_cache_fingerprint.rs"));

mod format;
mod load;
mod save;
#[cfg(test)]
mod tests;

pub use format::{
    MAX_SHADER_CACHE_BYTES, MAX_SHADER_CACHE_UNCOMPRESSED_BYTES, SHADER_CACHE_FORMAT_VERSION,
    SHADER_CACHE_HEADER_LEN, SHADER_CACHE_MAGIC, SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES,
    SHADER_CACHE_WAL_MAGIC, ShaderCacheHeaderInfo, ShaderDiskCacheLoadOutcome,
    ShaderDiskCacheLoadStatus, ShaderDiskCacheSaveOutcome, inspect_shader_cache_header,
    sibling_shader_cache_path, sibling_shader_cache_wal_path,
};
pub use load::load_shader_cache_from_path;
pub use save::{checkpoint_shader_cache_to_path, save_shader_cache_to_path};

#[allow(unused_imports)]
pub(crate) use load::load_shader_cache_from_path_with_caps_and_fps;
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use load::{
    decode_shader_cache_bytes, decode_shader_cache_bytes_with_caps,
    load_shader_cache_from_path_with_cap_and_fps,
};
#[allow(unused_imports)]
pub(crate) use save::{
    checkpoint_shader_cache_to_path_with_threshold, save_shader_cache_to_path_with_caps_and_fps,
};
#[cfg(test)]
pub(crate) use save::{
    encode_shader_cache_entries, encode_shader_cache_entries_with_chunk_target,
    save_shader_cache_to_path_with_cap_and_fps,
};
