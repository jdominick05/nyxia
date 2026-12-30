//! Read-only shader container chunk inspector (names and sizes only; no translation).
//!
//! Format sources in the workspace:
//! - DirectX Container (`DXBC`): `crates/nyxia-d3d12/src/dxbc/container.rs:190-260`,
//!   `crates/nyxia-d3d12/src/dxbc/consts.rs:2`,
//!   `crates/nyxia-d3d12/src/root_sig_container.rs:41-61`
//! - Clean-room `NYXS` shader package: `crates/nyxia-d3d12/src/shader.rs:115-119,281-315`
//! - `XBCH` v3 envelope and `FSSM` v0x101 image:
//!   `crates/nyxia-d3d12/src/nobc_fssm/mod.rs:134-156`,
//!   `crates/nyxia-d3d12/src/nobc_fssm/unpack.rs:219-350`
//! - `NYXCAP` shader capture segment: `crates/nyxia-d3d12/src/shader_capture/record.rs:28-43`

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Serialize;

/// Maximum shader container size read for inspection (64 MiB).
const MAX_SHADER_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum chunks listed in one response.
const MAX_CHUNKS: usize = 1024;

const DXBC_MAGIC: [u8; 4] = *b"DXBC";
const NYXS_MAGIC: [u8; 4] = *b"NYXS";
const XBCH_MAGIC: [u8; 4] = *b"XBCH";
const FSSM_MAGIC: [u8; 4] = *b"FSSM";
const NYXCAP_MAGIC: [u8; 8] = *b"NYXCAP\0\0";
const NREC_MAGIC: [u8; 4] = *b"NREC";

/// One chunk reported from a shader container file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ShaderChunk {
    /// FourCC or record chunk name (printable ASCII or `0xXXXXXXXX`).
    pub name: String,
    /// Declared payload size in bytes.
    pub size: u64,
    /// Byte offset of the chunk header inside the file.
    pub offset: u64,
    /// True if the file ended before the declared payload completed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
}

/// Result of inspecting a shader container file.
#[derive(Debug, Clone, Serialize)]
pub struct ShaderContainerReport {
    /// Container format identifier (`"DXBC"`, `"NYXS"`, `"XBCH"`, `"FSSM"`, or `"NYXCAP"`).
    pub format: &'static str,
    /// Total file size on disk in bytes.
    pub file_bytes: u64,
    /// Chunks found in the container (names and sizes only).
    pub chunks: Vec<ShaderChunk>,
    /// Total chunks declared in the container before any truncation limit.
    pub total_chunks: usize,
    /// True if the chunk list was capped or the file ended prematurely.
    pub truncated: bool,
    /// Optional human-readable note on truncation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Read a shader container file from disk and report its chunks (names and sizes).
pub fn inspect_shader_file(path: &Path) -> Result<ShaderContainerReport, String> {
    let file = File::open(path).map_err(|_| "failed to open shader file".to_owned())?;
    let mut bytes = Vec::new();
    file.take(MAX_SHADER_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|_| "failed to read shader file".to_owned())?;
    if bytes.is_empty() {
        return Err("shader file is empty".to_owned());
    }
    if (bytes.len() as u64) > MAX_SHADER_FILE_BYTES {
        return Err("shader file exceeds 64 MiB safety limit".to_owned());
    }
    inspect_shader_bytes(&bytes)
}

/// Inspect raw shader container bytes and return chunk names and sizes only.
pub fn inspect_shader_bytes(bytes: &[u8]) -> Result<ShaderContainerReport, String> {
    if bytes.len() >= 8 && bytes[..8] == NYXCAP_MAGIC {
        return parse_nyxcap_chunks(bytes);
    }
    if bytes.len() >= 4 {
        let head = &bytes[..4];
        if head == DXBC_MAGIC {
            return parse_dxbc_chunks(bytes);
        }
        if head == NYXS_MAGIC {
            return parse_nyxs_chunks(bytes);
        }
        if head == XBCH_MAGIC {
            return parse_xbch_chunks(bytes);
        }
        if head == FSSM_MAGIC {
            return parse_fssm_chunks(bytes);
        }
    }
    Err(
        "unrecognized shader container (expected DXBC, NYXS, XBCH, FSSM, or NYXCAP header)"
            .to_owned(),
    )
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn format_fourcc(fourcc: [u8; 4]) -> String {
    if fourcc.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        String::from_utf8_lossy(&fourcc).into_owned()
    } else {
        format!(
            "0x{:02X}{:02X}{:02X}{:02X}",
            fourcc[0], fourcc[1], fourcc[2], fourcc[3]
        )
    }
}

/// Parse DirectX Container (`DXBC`) chunk directory.
/// Source: `crates/nyxia-d3d12/src/dxbc/container.rs:190-260`.
fn parse_dxbc_chunks(bytes: &[u8]) -> Result<ShaderContainerReport, String> {
    if bytes.len() < 32 {
        return Err("truncated DXBC header (need at least 32 bytes)".to_owned());
    }
    let declared_total = read_u32_le(bytes, 24).unwrap_or(0) as usize;
    let chunk_count = read_u32_le(bytes, 28).unwrap_or(0) as usize;
    let mut notes = Vec::new();
    let mut truncated = false;

    if declared_total > bytes.len() {
        truncated = true;
        notes.push(format!(
            "DXBC container declares {declared_total} bytes but file has {}",
            bytes.len()
        ));
    }

    let capped_count = chunk_count.min(MAX_CHUNKS);
    if chunk_count > MAX_CHUNKS {
        truncated = true;
        notes.push(format!(
            "chunk list capped at {MAX_CHUNKS} of {chunk_count} declared chunks"
        ));
    }

    let mut chunks = Vec::with_capacity(capped_count);
    for i in 0..capped_count {
        let off_pos = 32usize.saturating_add(i.saturating_mul(4));
        let Some(chunk_off_u32) = read_u32_le(bytes, off_pos) else {
            truncated = true;
            notes.push("DXBC chunk offset table is truncated".to_owned());
            break;
        };
        let chunk_off = chunk_off_u32 as usize;
        let Some(hdr_end) = chunk_off.checked_add(8) else {
            truncated = true;
            break;
        };
        if hdr_end > bytes.len() {
            truncated = true;
            notes.push(format!(
                "chunk {i} header at offset {chunk_off} extends past EOF"
            ));
            break;
        }
        let fourcc = [
            bytes[chunk_off],
            bytes[chunk_off + 1],
            bytes[chunk_off + 2],
            bytes[chunk_off + 3],
        ];
        let size = read_u32_le(bytes, chunk_off + 4).unwrap_or(0) as u64;
        let payload_truncated = (hdr_end as u64)
            .checked_add(size)
            .is_none_or(|end| end > bytes.len() as u64);
        if payload_truncated {
            truncated = true;
        }
        chunks.push(ShaderChunk {
            name: format_fourcc(fourcc),
            size,
            offset: chunk_off as u64,
            truncated: payload_truncated,
        });
    }

    Ok(ShaderContainerReport {
        format: "DXBC",
        file_bytes: bytes.len() as u64,
        chunks,
        total_chunks: chunk_count,
        truncated,
        note: (!notes.is_empty()).then(|| notes.join("; ")),
    })
}

/// Inspect `NYXS` container header and payload size without decoding ISA.
/// Source: `crates/nyxia-d3d12/src/shader.rs:281-315,450-470`.
fn parse_nyxs_chunks(bytes: &[u8]) -> Result<ShaderContainerReport, String> {
    if bytes.len() < 8 {
        return Err("truncated NYXS header".to_owned());
    }
    let body_size = bytes.len().saturating_sub(8) as u64;
    let chunks = vec![
        ShaderChunk {
            name: "NYXS_HDR".to_owned(),
            size: 8,
            offset: 0,
            truncated: false,
        },
        ShaderChunk {
            name: "NYXS_BODY".to_owned(),
            size: body_size,
            offset: 8,
            truncated: false,
        },
    ];
    Ok(ShaderContainerReport {
        format: "NYXS",
        file_bytes: bytes.len() as u64,
        total_chunks: chunks.len(),
        chunks,
        truncated: false,
        note: None,
    })
}

/// Inspect standalone `XBCH` v3 envelope (header + compressed payload size).
/// Source: `crates/nyxia-d3d12/src/nobc_fssm/mod.rs:137-144`, `unpack.rs:226-260`.
fn parse_xbch_chunks(bytes: &[u8]) -> Result<ShaderContainerReport, String> {
    if bytes.len() < 0x18 {
        return Err("truncated XBCH header (need at least 24 bytes)".to_owned());
    }
    let compressed_size = u64::from(read_u32_le(bytes, 0x08).unwrap_or(0));
    let payload_truncated = 0x18u64
        .checked_add(compressed_size)
        .is_none_or(|end| end > bytes.len() as u64);
    let chunks = vec![
        ShaderChunk {
            name: "XBCH_HDR".to_owned(),
            size: 0x18,
            offset: 0,
            truncated: false,
        },
        ShaderChunk {
            name: "XBCH_ZLIB".to_owned(),
            size: compressed_size,
            offset: 0x18,
            truncated: payload_truncated,
        },
    ];
    Ok(ShaderContainerReport {
        format: "XBCH",
        file_bytes: bytes.len() as u64,
        total_chunks: chunks.len(),
        chunks,
        truncated: payload_truncated,
        note: payload_truncated.then(|| "XBCH compressed payload is truncated".to_owned()),
    })
}

/// Inspect standalone `FSSM` image (header + ISA code section size).
/// Source: `crates/nyxia-d3d12/src/nobc_fssm/mod.rs:146-156`, `unpack.rs:290-330`.
fn parse_fssm_chunks(bytes: &[u8]) -> Result<ShaderContainerReport, String> {
    if bytes.len() < 0xF0 {
        return Err("truncated FSSM header (need at least 240 bytes)".to_owned());
    }
    let code_off = u64::from(read_u32_le(bytes, 0xC0).unwrap_or(0));
    let code_size = u64::from(read_u32_le(bytes, 0xC8).unwrap_or(0));
    let code_truncated = code_off
        .checked_add(code_size)
        .is_none_or(|end| end > bytes.len() as u64);
    let chunks = vec![
        ShaderChunk {
            name: "FSSM_HDR".to_owned(),
            size: code_off.min(bytes.len() as u64),
            offset: 0,
            truncated: false,
        },
        ShaderChunk {
            name: "FSSM_CODE".to_owned(),
            size: code_size,
            offset: code_off,
            truncated: code_truncated,
        },
    ];
    Ok(ShaderContainerReport {
        format: "FSSM",
        file_bytes: bytes.len() as u64,
        total_chunks: chunks.len(),
        chunks,
        truncated: code_truncated,
        note: code_truncated.then(|| "FSSM code section extends past EOF".to_owned()),
    })
}

/// Inspect `NYXCAP` shader capture segment records (names and sizes only).
/// Source: `crates/nyxia-d3d12/src/shader_capture/record.rs:28-43`.
fn parse_nyxcap_chunks(bytes: &[u8]) -> Result<ShaderContainerReport, String> {
    const FILE_HEADER_LEN: usize = 52;
    const RECORD_HEADER_LEN: usize = 41;
    if bytes.len() < FILE_HEADER_LEN {
        return Err("truncated NYXCAP header (need at least 52 bytes)".to_owned());
    }
    let mut pos = FILE_HEADER_LEN;
    let mut chunks = Vec::new();
    let mut total_chunks = 0usize;
    let mut truncated = false;
    let mut notes = Vec::new();

    while pos < bytes.len() {
        let Some(hdr_end) = pos.checked_add(RECORD_HEADER_LEN) else {
            truncated = true;
            break;
        };
        if hdr_end > bytes.len() {
            truncated = true;
            notes.push("trailing incomplete NREC record header".to_owned());
            break;
        }
        if bytes[pos..pos + 4] != NREC_MAGIC {
            truncated = true;
            notes.push(format!("invalid NREC magic at offset {pos}"));
            break;
        }
        let kind = bytes[pos + 4];
        let payload_len = read_u32_le(bytes, pos + 5).unwrap_or(0) as usize;
        let name = match kind {
            1 => "BLOB".to_owned(),
            2 => "INPUT".to_owned(),
            3 => "PIPELINE".to_owned(),
            4 => "STATS".to_owned(),
            5 => "REFUSAL".to_owned(),
            other => format!("KIND_{other}"),
        };
        let payload_end = hdr_end.checked_add(payload_len);
        let rec_truncated = payload_end.is_none_or(|end| end > bytes.len());
        total_chunks = total_chunks.saturating_add(1);
        if chunks.len() < MAX_CHUNKS {
            chunks.push(ShaderChunk {
                name,
                size: payload_len as u64,
                offset: pos as u64,
                truncated: rec_truncated,
            });
        }
        if rec_truncated {
            truncated = true;
            notes.push("trailing truncated NREC record payload".to_owned());
            break;
        }
        pos = payload_end.expect("checked not None");
    }

    if total_chunks > MAX_CHUNKS {
        truncated = true;
        notes.push(format!(
            "record list capped at {MAX_CHUNKS} of {total_chunks} records"
        ));
    }

    Ok(ShaderContainerReport {
        format: "NYXCAP",
        file_bytes: bytes.len() as u64,
        chunks,
        total_chunks,
        truncated,
        note: (!notes.is_empty()).then(|| notes.join("; ")),
    })
}
