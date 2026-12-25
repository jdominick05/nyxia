# `.szvd` v1 Binary Format Specification

**Status:** Stable v1  
**Endianness:** All multi-byte integers are **little-endian**.

`.szvd` (Seekable Zstd Virtual Disk) is a random-access, content-addressed, integrity-verified container format for title filesystems. Each file is split into fixed-size logical chunks compressed as independent Zstd frames so arbitrary offsets can be read concurrently without decompressing preceding data.

---

## 1. File Layout Overview

```text
+------------------------------------------------------------------+ 0x00
| Fixed Header (64 bytes)                                          |
+------------------------------------------------------------------+ 0x40 (or 0x1000 if ALIGN_4K)
| Physical Chunk Data Region                                       |
|   - Independent Zstd frames (ChunkKind::Zstd)                    |
|   - Uncompressed blocks when compressed >= 98% (ChunkKind::Raw)  |
|   - Zero payload bytes for ChunkKind::Zero and ParentRef         |
+------------------------------------------------------------------+ chunk_table_offset
| Chunk Table (Zstd-compressed)                                    |
+------------------------------------------------------------------+ manifest_offset
| File & Directory Manifest (Zstd-compressed)                      |
+------------------------------------------------------------------+ merkle_offset (optional)
| BLAKE3 Merkle Internal Nodes (present if HAS_MERKLE flag set)    |
+------------------------------------------------------------------+ EOF - 96
| Fixed Footer (96 bytes)                                          |
+------------------------------------------------------------------+ EOF
```

---

## 2. Fixed Header (64 bytes, offset `0x00`)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0x00` | 8 | `[u8; 8]` | `magic` | `b"SZVD\x00\x01\x00\x00"` (`53 5A 56 44 00 01 00 00`) |
| `0x08` | 2 | `u16` | `version` | Must be `1` |
| `0x0A` | 2 | `u16` | `flags` | Bitmask: `0x0001 = HAS_MERKLE`, `0x0002 = ALIGN_4K`, `0x0004 = DELTA_LAYER` |
| `0x0C` | 1 | `u8` | `chunk_shift` | Power-of-two chunk size shift: `16` (64 KiB), `17` (128 KiB), `18` (256 KiB) |
| `0x0D` | 3 | `[u8; 3]` | `reserved` | Must be `[0, 0, 0]` |
| `0x10` | 32 | `[u8; 32]` | `parent_root_hash` | All zeros for base containers; parent `.szvd` `root_hash` when `DELTA_LAYER` is set |
| `0x30` | 4 | `u32` | `header_crc32c` | Castagnoli CRC-32C (`0x82F63B78`) over header bytes `0x00..0x30` (bytes `0..48`) |
| `0x34` | 12 | `[u8; 12]` | `pad` | Zero padding to 64 bytes |

Unknown bits in `flags` (bits `3..15`) must be `0` in v1.

---

## 3. Physical Chunk Data Region

The chunk data region starts at offset `64` (or `4096` when `ALIGN_4K` is set). Each unique non-zero, non-parent-referenced chunk is stored once in content-addressed order by its 32-byte BLAKE3 digest.

When `ALIGN_4K` is set, every stored chunk's `phys_offset` is aligned up to a `4096`-byte boundary.

### Chunk Kinds

| Value | Name | On-Disk Payload | Semantics |
|---:|---|---|---|
| `0` | `Zero` | 0 bytes (`phys_offset = 0`, `phys_len = 0`) | Represents `raw_len` zero bytes |
| `1` | `Raw` | `raw_len` raw bytes (`phys_len == raw_len`) | Used when Zstd output >= 98% of `raw_len` |
| `2` | `Zstd` | `phys_len` bytes | Single independent Zstd frame decoding to `raw_len` bytes |
| `3` | `ParentRef` | 0 bytes (`phys_offset = 0`, `phys_len = 0`) | Valid only with `DELTA_LAYER`; resolved from parent layer by `blake3` |

Every chunk read computes the BLAKE3 hash of the uncompressed `raw_len` bytes and rejects any mismatch with `IntegrityMismatch`.

---

## 4. Chunk Table (Zstd-compressed)

Decompresses to:

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0x00` | 8 | `u64` | `chunk_count` | Number of `ChunkEntry` records |
| `0x08` | `49 * N` | `[ChunkEntry; N]` | `entries` | Packed sequence of 49-byte `ChunkEntry` records |

Each `ChunkEntry` is **49 bytes**:

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0x00` | 8 | `u64` | `phys_offset` | Absolute file offset of chunk payload (`0` for `Zero`/`ParentRef`) |
| `0x08` | 4 | `u32` | `phys_len` | Byte length of on-disk payload (`0` for `Zero`/`ParentRef`) |
| `0x0C` | 4 | `u32` | `raw_len` | Uncompressed chunk length (`1..=chunk_size`) |
| `0x10` | 1 | `u8` | `kind` | `ChunkKind` (`0..=3`) |
| `0x11` | 32 | `[u8; 32]` | `blake3` | BLAKE3 digest of the `raw_len` uncompressed bytes |

---

## 5. File & Directory Manifest (Zstd-compressed)

Decompresses to:

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0x00` | 8 | `u64` | `entry_count` | Number of manifest entries |
| `0x08` | var | `[ManifestEntry; N]` | `entries` | Packed entries in normalized path order |

Each `ManifestEntry`:

| Field | Size | Type | Description |
|---|---:|---|---|
| `entry_kind` | 1 | `u8` | `0 = File`, `1 = Directory`, `2 = Whiteout` |
| `attributes` | 4 | `u32` | Platform-neutral attribute bits |
| `file_size` | 8 | `u64` | Uncompressed size in bytes (`0` for `Directory` / `Whiteout`) |
| `path_len` | 4 | `u32` | UTF-8 byte length of `path` |
| `path` | `path_len` | `[u8]` | Normalized forward-slash UTF-8 relative path (no leading `/`, no `..`) |
| `chunk_ref_count` | 4 | `u32` | Number of chunk references (`0` for `Directory` / `Whiteout` / empty file) |
| `chunk_indices` | `4 * chunk_ref_count` | `[u32]` | Ordered indices into the Chunk Table |

---

## 6. Optional BLAKE3 Merkle Internal Nodes (`HAS_MERKLE`)

When `flags & 0x0001 != 0`, a binary BLAKE3 Merkle tree is constructed over all `chunk_count` entries in the Chunk Table:

- Leaf `i` = `BLAKE3(0x00 || chunk_table[i].blake3)` (if `chunk_count == 0`, one empty leaf `BLAKE3(0x00)`).
- Internal node = `BLAKE3(0x01 || left || right)`. If a level has an odd number of nodes, the trailing node is promoted directly to the next level.

Section layout (uncompressed):

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0x00` | 8 | `u64` | `leaf_count` | Equal to `chunk_count` |
| `0x08` | 8 | `u64` | `node_count` | Number of stored 32-byte internal nodes |
| `0x10` | `32 * node_count` | `[[u8; 32]]` | `nodes` | Internal levels stored bottom-up, ending with the Merkle root node |

When `HAS_MERKLE` is clear, `merkle_offset = 0` and `merkle_len = 0`.

---

## 7. Fixed Footer (96 bytes, offset `EOF - 96`)

All `u64` fields are naturally 8-byte aligned.

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0x00` | 8 | `u64` | `manifest_offset` | File offset of Zstd-compressed Manifest |
| `0x08` | 8 | `u64` | `manifest_len` | Byte length of compressed Manifest |
| `0x10` | 8 | `u64` | `chunk_table_offset` | File offset of Zstd-compressed Chunk Table |
| `0x18` | 8 | `u64` | `chunk_table_len` | Byte length of compressed Chunk Table |
| `0x20` | 8 | `u64` | `merkle_offset` | File offset of Merkle section (`0` if `!HAS_MERKLE`) |
| `0x28` | 8 | `u64` | `merkle_len` | Byte length of Merkle section (`0` if `!HAS_MERKLE`) |
| `0x30` | 32 | `[u8; 32]` | `root_hash` | `BLAKE3(chunk_table_bytes \|\| manifest_bytes \|\| merkle_bytes)` |
| `0x50` | 4 | `u32` | `footer_crc32c` | Castagnoli CRC-32C (`0x82F63B78`) over footer bytes `0x00..0x50` (bytes `0..80`) |
| `0x54` | 4 | `u32` | `reserved` | Must be `0` |
| `0x58` | 8 | `[u8; 8]` | `footer_magic` | `b"DVZS\x00\x01\x00\x00"` (`44 56 5A 53 00 01 00 00`) |

---

## 8. Runtime Chunk Cache (`nyxia-vfs`)

`SzvdReader` maintains a bounded, thread-safe, **single-flight** in-memory cache of decompressed chunks (`crates/nyxia-vfs/src/chunk_cache.rs`) so concurrent readers coalesce misses on the same chunk instead of decompressing it multiple times:

- **Default budget:** **`384 MiB`** per `SzvdReader` (`DEFAULT_CHUNK_CACHE_BYTES`).
- **Environment override:** Set **`NYXIA_VFS_CHUNK_CACHE_MB`** to an integer value in MiB (`0` disables caching; values above `4096` are clamped to `4096 MiB`). Unset, empty, or malformed values fall back to the `384 MiB` default.
- **Statistics:** `ChunkCacheStats` exposes `hits`, `misses`, `coalesced`, `loads`, `decompressions`, `evictions`, `bytes_used`, `max_bytes`, and `cached_chunks`.

---

## 9. `nyxia-pack` CLI Summary

All subcommands support `-q` / `--quiet` to suppress live progress output on `stderr`:

| Subcommand | Options | Description |
|---|---|---|
| `pack <input_dir> -o <output>` | `--chunk-kib <64\|128\|256>` (default `128`), `--level <1..=19>` (default `3`), `--align-4k`, `--threads <N>` | Pack a directory tree into a base `.szvd` v1 container. |
| `delta --base <base> <updated_dir> -o <output>` | `--level <1..=19>` (default `3`), `--threads <N>` | Create a delta overlay `.szvd` against an existing base container. |
| `verify <file>` | `--base <base>`, `--threads <N>` | Verify header/footer CRC-32C, BLAKE3 Merkle tree, and chunk payloads. |
| `info <file>` | — | Print container header, chunk statistics, and root digest. |
| `extract <file> -o <output>` | `--overlay <delta>` *(repeatable)* | Extract a base container with optional stacked delta overlays. |

### Worked Examples

```bash
# Compress a game folder into a single seekable .szvd archive
cargo run --release -p nyxia-pack -- pack ./my_dumped_folder -o game.szvd --chunk-kib 128 --level 6

# Check compression ratio, deduplication savings, and root digest
cargo run --release -p nyxia-pack -- info game.szvd

# Verify the archive against corruption or bit-rot (CRC-32C + BLAKE3 Merkle tree)
cargo run --release -p nyxia-pack -- verify game.szvd

# Create a small delta overlay from an updated folder without copying unchanged data
cargo run --release -p nyxia-pack -- delta --base game.szvd ./updated_folder -o update.szvd
cargo run --release -p nyxia-pack -- verify update.szvd --base game.szvd

# Extract a base archive with one or more stacked delta overlays
cargo run --release -p nyxia-pack -- extract game.szvd --overlay update.szvd -o ./restored_folder
```
