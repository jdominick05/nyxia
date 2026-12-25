use std::collections::BTreeMap;
use std::ffi::{CString, c_void};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::super::common::{
    E_FAIL, E_GS_BLOB_NOT_FOUND, E_GS_INVALID_CONTAINER_NAME, E_GS_PROVIDED_BUFFER_TOO_SMALL,
    E_GS_QUOTA_EXCEEDED, E_GS_UPDATE_TOO_BIG, E_HANDLE, E_INVALIDARG, S_OK, XUserHandle,
};
use super::super::user::lookup_user_xuid;
use super::state::{
    ContainerEntry, GAMESAVE, PartitionKey, PendingBlobOp, ProviderState, SaveKey, StorePartition,
};
use super::types::{
    MAX_BLOB_NAME_LEN, MAX_DISPLAY_NAME_LEN, MAX_READ_BLOBS_PER_CALL, MAX_SCID_LEN,
    XGAMESAVE_DEFAULT_QUOTA_BYTES, XGAMESAVE_MAX_CONTAINER_NAME_LEN,
    XGAMESAVE_MAX_UPDATE_SIZE_BYTES, XGameSaveBlob, XGameSaveBlobInfo, XGameSaveBlobInfoCallback,
    XGameSaveContainerHandle, XGameSaveContainerInfo, XGameSaveContainerInfoCallback,
    XGameSaveProviderHandle, XGameSaveUpdateHandle,
};

// -----------------------------------------------------------------------------
// On-disk persistence (pure `std`, stable SHA-256 keys, atomic container files)
// -----------------------------------------------------------------------------

const GAMESAVE_FILE_MAGIC: [u8; 8] = *b"NXGSAVE1";
const GAMESAVE_FILE_VERSION: u32 = 1;
const GAMESAVE_HEADER_LEN: usize = 24;
const GAMESAVE_BODY_FIXED_LEN: usize = 32; // scid_len(4)+xuid(8)+cname_len(4)+dname_len(4)+mtime(8)+blob_count(4)
pub(super) const GAMESAVE_MAX_CONTAINER_BLOBS: usize = 65_536;
pub(super) const GAMESAVE_KEY_HEX_BYTES: usize = 16; // 32 lowercase ASCII hex chars (128-bit)
const GAMESAVE_MAX_TEMP_ATTEMPTS: usize = 64;
const GAMESAVE_MAX_BODY_LEN: u64 = (GAMESAVE_BODY_FIXED_LEN as u64)
    + (MAX_SCID_LEN as u64)
    + (XGAMESAVE_MAX_CONTAINER_NAME_LEN as u64)
    + (MAX_DISPLAY_NAME_LEN as u64)
    + (GAMESAVE_MAX_CONTAINER_BLOBS as u64) * (8 + MAX_BLOB_NAME_LEN as u64)
    + XGAMESAVE_DEFAULT_QUOTA_BYTES;
const GAMESAVE_MAX_FILE_LEN: u64 = (GAMESAVE_HEADER_LEN as u64) + GAMESAVE_MAX_BODY_LEN;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
pub(super) static FAIL_NEXT_PERSIST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(super) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 9 + 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w[..16].iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub(super) fn hex_prefix_lower(bytes: &[u8], count: usize) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let n = count.min(bytes.len());
    let mut out = String::with_capacity(n * 2);
    for &b in &bytes[..n] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

const fn build_crc32_ieee_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut crc = i;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i as usize] = crc;
        i += 1;
    }
    table
}

const CRC32_IEEE_TABLE: [u32; 256] = build_crc32_ieee_table();

fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    crc
}

pub(super) fn crc32_ieee(data: &[u8]) -> u32 {
    !crc32_ieee_update(!0u32, data)
}

pub(super) fn partition_key_hex(key: &SaveKey) -> String {
    let mut input = Vec::with_capacity(32 + key.scid.len() + 16);
    input.extend_from_slice(b"nyxia-xgamesave-partition-v1\0");
    input.extend_from_slice(&(key.scid.len() as u64).to_le_bytes());
    input.extend_from_slice(key.scid.as_bytes());
    input.extend_from_slice(&key.xuid.to_le_bytes());
    hex_prefix_lower(&sha256(&input), GAMESAVE_KEY_HEX_BYTES)
}

pub(super) fn container_key_hex(key: &SaveKey, container_name: &str) -> String {
    let mut input = Vec::with_capacity(48 + key.scid.len() + container_name.len());
    input.extend_from_slice(b"nyxia-xgamesave-container-v1\0");
    input.extend_from_slice(&(key.scid.len() as u64).to_le_bytes());
    input.extend_from_slice(key.scid.as_bytes());
    input.extend_from_slice(&key.xuid.to_le_bytes());
    input.extend_from_slice(&(container_name.len() as u64).to_le_bytes());
    input.extend_from_slice(container_name.as_bytes());
    hex_prefix_lower(&sha256(&input), GAMESAVE_KEY_HEX_BYTES)
}

pub(super) fn partition_dir_path(root: &Path, key: &SaveKey) -> PathBuf {
    root.join(format!("p_{}", partition_key_hex(key)))
}

pub(super) fn container_file_path(root: &Path, key: &SaveKey, container_name: &str) -> PathBuf {
    partition_dir_path(root, key).join(format!("c_{}.gs", container_key_hex(key, container_name)))
}

pub(super) fn trace_gamesave_persist_diag(op: &str, reason: &str) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XGameSave persistence {op} (reason={reason})"));
    }
}

pub(super) fn serialize_container_file(
    key: &SaveKey,
    container_name: &str,
    entry: &ContainerEntry,
) -> Result<Vec<u8>, &'static str> {
    if key.scid.is_empty()
        || key.scid.len() > MAX_SCID_LEN
        || !is_valid_container_name(container_name)
        || entry.display_name.len() > MAX_DISPLAY_NAME_LEN
        || entry.blobs.len() > GAMESAVE_MAX_CONTAINER_BLOBS
    {
        return Err("invalid_metadata");
    }
    let mut total_blob_bytes = 0u64;
    for (blob_name, blob_data) in &entry.blobs {
        if blob_name.is_empty() || blob_name.len() > MAX_BLOB_NAME_LEN {
            return Err("invalid_blob_name");
        }
        if blob_data.len() > u32::MAX as usize {
            return Err("blob_too_large");
        }
        total_blob_bytes = total_blob_bytes.saturating_add(blob_data.len() as u64);
        if total_blob_bytes > XGAMESAVE_DEFAULT_QUOTA_BYTES {
            return Err("quota_exceeded");
        }
    }

    let mut body = Vec::with_capacity(
        GAMESAVE_BODY_FIXED_LEN
            + key.scid.len()
            + container_name.len()
            + entry.display_name.len()
            + entry
                .blobs
                .iter()
                .map(|(n, d)| 8 + n.len() + d.len())
                .sum::<usize>(),
    );
    body.extend_from_slice(&(key.scid.len() as u32).to_le_bytes());
    body.extend_from_slice(&key.xuid.to_le_bytes());
    body.extend_from_slice(&(container_name.len() as u32).to_le_bytes());
    body.extend_from_slice(&(entry.display_name.len() as u32).to_le_bytes());
    body.extend_from_slice(&entry.last_modified_time.to_le_bytes());
    body.extend_from_slice(&(entry.blobs.len() as u32).to_le_bytes());
    body.extend_from_slice(key.scid.as_bytes());
    body.extend_from_slice(container_name.as_bytes());
    body.extend_from_slice(entry.display_name.as_bytes());
    for (blob_name, blob_data) in &entry.blobs {
        body.extend_from_slice(&(blob_name.len() as u32).to_le_bytes());
        body.extend_from_slice(&(blob_data.len() as u32).to_le_bytes());
        body.extend_from_slice(blob_name.as_bytes());
        body.extend_from_slice(blob_data);
    }

    let crc = crc32_ieee(&body);
    let mut out = Vec::with_capacity(GAMESAVE_HEADER_LEN + body.len());
    out.extend_from_slice(&GAMESAVE_FILE_MAGIC);
    out.extend_from_slice(&GAMESAVE_FILE_VERSION.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    let end = pos.checked_add(4).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    Ok(u32::from_le_bytes(
        slice.try_into().map_err(|_| "malformed_payload")?,
    ))
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let end = pos.checked_add(8).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    Ok(u64::from_le_bytes(
        slice.try_into().map_err(|_| "malformed_payload")?,
    ))
}

fn read_i64_le(buf: &[u8], pos: &mut usize) -> Result<i64, &'static str> {
    let end = pos.checked_add(8).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    Ok(i64::from_le_bytes(
        slice.try_into().map_err(|_| "malformed_payload")?,
    ))
}

fn read_utf8_field(buf: &[u8], pos: &mut usize, len: usize) -> Result<String, &'static str> {
    let end = pos.checked_add(len).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    let s = std::str::from_utf8(slice).map_err(|_| "invalid_utf8")?;
    Ok(s.to_owned())
}

fn parse_container_file_inner(
    path: &Path,
    expected_key: Option<&SaveKey>,
) -> Result<(SaveKey, String, ContainerEntry), &'static str> {
    let mut file = fs::File::open(path).map_err(|_| "io_error")?;
    let file_len = file.metadata().map_err(|_| "io_error")?.len();
    if file_len < GAMESAVE_HEADER_LEN as u64 {
        return Err("truncated_header");
    }
    if file_len > GAMESAVE_MAX_FILE_LEN {
        return Err("file_too_large");
    }

    let mut header = [0u8; GAMESAVE_HEADER_LEN];
    file.read_exact(&mut header)
        .map_err(|_| "truncated_header")?;
    if header[0..8] != GAMESAVE_FILE_MAGIC {
        return Err("invalid_magic");
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap_or([0; 4]));
    if version != GAMESAVE_FILE_VERSION {
        return Err("unsupported_version");
    }
    let expected_crc = u32::from_le_bytes(header[12..16].try_into().unwrap_or([0; 4]));
    let body_len = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if body_len > GAMESAVE_MAX_BODY_LEN || body_len < GAMESAVE_BODY_FIXED_LEN as u64 {
        return Err("invalid_body_length");
    }
    if (GAMESAVE_HEADER_LEN as u64).checked_add(body_len) != Some(file_len) {
        return Err("length_mismatch");
    }

    let body_len_usize = usize::try_from(body_len).map_err(|_| "file_too_large")?;
    let mut body = vec![0u8; body_len_usize];
    file.read_exact(&mut body).map_err(|_| "truncated_body")?;
    if crc32_ieee(&body) != expected_crc {
        return Err("checksum_mismatch");
    }

    let mut pos = 0usize;
    let scid_len = read_u32_le(&body, &mut pos)? as usize;
    let xuid = read_u64_le(&body, &mut pos)?;
    let container_name_len = read_u32_le(&body, &mut pos)? as usize;
    let display_name_len = read_u32_le(&body, &mut pos)? as usize;
    let last_modified_time = read_i64_le(&body, &mut pos)?;
    let blob_count = read_u32_le(&body, &mut pos)? as usize;

    if scid_len == 0
        || scid_len > MAX_SCID_LEN
        || container_name_len == 0
        || container_name_len > XGAMESAVE_MAX_CONTAINER_NAME_LEN
        || display_name_len > MAX_DISPLAY_NAME_LEN
        || blob_count > GAMESAVE_MAX_CONTAINER_BLOBS
    {
        return Err("field_bounds_exceeded");
    }

    let scid = read_utf8_field(&body, &mut pos, scid_len)?;
    let container_name = read_utf8_field(&body, &mut pos, container_name_len)?;
    let display_name = read_utf8_field(&body, &mut pos, display_name_len)?;

    if let Some(expected) = expected_key
        && (scid != expected.scid || xuid != expected.xuid)
    {
        return Err("identity_mismatch");
    }
    if !is_valid_container_name(&container_name) {
        return Err("invalid_container_name");
    }

    let mut blobs = BTreeMap::new();
    let mut total_blob_bytes = 0u64;
    for _ in 0..blob_count {
        let name_len = read_u32_le(&body, &mut pos)? as usize;
        let data_len = read_u32_le(&body, &mut pos)? as usize;
        if name_len == 0 || name_len > MAX_BLOB_NAME_LEN {
            return Err("invalid_blob_name");
        }
        total_blob_bytes = total_blob_bytes
            .checked_add(data_len as u64)
            .ok_or("quota_exceeded")?;
        if total_blob_bytes > XGAMESAVE_DEFAULT_QUOTA_BYTES {
            return Err("quota_exceeded");
        }
        let blob_name = read_utf8_field(&body, &mut pos, name_len)?;
        let data_end = pos.checked_add(data_len).ok_or("malformed_payload")?;
        let data_slice = body.get(pos..data_end).ok_or("malformed_payload")?;
        pos = data_end;
        if blobs.contains_key(&blob_name) {
            return Err("duplicate_blob_name");
        }
        blobs.insert(blob_name, data_slice.to_vec());
    }
    if pos != body.len() {
        return Err("trailing_bytes");
    }

    Ok((
        SaveKey { scid, xuid },
        container_name,
        ContainerEntry {
            display_name,
            blobs,
            last_modified_time,
        },
    ))
}

pub(super) fn parse_container_file(
    path: &Path,
    expected_key: &SaveKey,
) -> Result<(String, ContainerEntry), &'static str> {
    let (_key, container_name, entry) = parse_container_file_inner(path, Some(expected_key))?;
    Ok((container_name, entry))
}

pub(super) fn parse_any_container_file(
    path: &Path,
) -> Result<(SaveKey, String, ContainerEntry), &'static str> {
    parse_container_file_inner(path, None)
}

/// Stream-verify a container file's magic, version, length, CRC-32, and identity
/// header without allocating or cloning blob payloads.
pub(super) fn parse_container_header_identity(
    path: &Path,
    expected_key: &SaveKey,
) -> Result<String, &'static str> {
    let mut file = fs::File::open(path).map_err(|_| "io_error")?;
    let file_len = file.metadata().map_err(|_| "io_error")?.len();
    if file_len < GAMESAVE_HEADER_LEN as u64 {
        return Err("truncated_header");
    }
    if file_len > GAMESAVE_MAX_FILE_LEN {
        return Err("file_too_large");
    }

    let mut header = [0u8; GAMESAVE_HEADER_LEN];
    file.read_exact(&mut header)
        .map_err(|_| "truncated_header")?;
    if header[0..8] != GAMESAVE_FILE_MAGIC {
        return Err("invalid_magic");
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap_or([0; 4]));
    if version != GAMESAVE_FILE_VERSION {
        return Err("unsupported_version");
    }
    let expected_crc = u32::from_le_bytes(header[12..16].try_into().unwrap_or([0; 4]));
    let body_len = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if body_len > GAMESAVE_MAX_BODY_LEN || body_len < GAMESAVE_BODY_FIXED_LEN as u64 {
        return Err("invalid_body_length");
    }
    if (GAMESAVE_HEADER_LEN as u64).checked_add(body_len) != Some(file_len) {
        return Err("length_mismatch");
    }

    const MAX_IDENTITY_PREFIX: usize =
        GAMESAVE_BODY_FIXED_LEN + MAX_SCID_LEN + XGAMESAVE_MAX_CONTAINER_NAME_LEN;
    let mut prefix = Vec::with_capacity((body_len as usize).min(MAX_IDENTITY_PREFIX));
    let mut buf = [0u8; 64 * 1024];
    let mut crc = !0u32;
    let mut remaining = body_len;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = file.read(&mut buf[..to_read]).map_err(|_| "io_error")?;
        if n == 0 {
            return Err("truncated_body");
        }
        crc = crc32_ieee_update(crc, &buf[..n]);
        if prefix.len() < MAX_IDENTITY_PREFIX {
            let take = n.min(MAX_IDENTITY_PREFIX - prefix.len());
            prefix.extend_from_slice(&buf[..take]);
        }
        remaining -= n as u64;
    }
    if (!crc) != expected_crc {
        return Err("checksum_mismatch");
    }

    let mut pos = 0usize;
    let scid_len = read_u32_le(&prefix, &mut pos)? as usize;
    let xuid = read_u64_le(&prefix, &mut pos)?;
    let container_name_len = read_u32_le(&prefix, &mut pos)? as usize;
    let display_name_len = read_u32_le(&prefix, &mut pos)? as usize;
    let _last_modified_time = read_i64_le(&prefix, &mut pos)?;
    let blob_count = read_u32_le(&prefix, &mut pos)? as usize;

    if scid_len == 0
        || scid_len > MAX_SCID_LEN
        || container_name_len == 0
        || container_name_len > XGAMESAVE_MAX_CONTAINER_NAME_LEN
        || display_name_len > MAX_DISPLAY_NAME_LEN
        || blob_count > GAMESAVE_MAX_CONTAINER_BLOBS
    {
        return Err("field_bounds_exceeded");
    }

    let scid = read_utf8_field(&prefix, &mut pos, scid_len)?;
    let container_name = read_utf8_field(&prefix, &mut pos, container_name_len)?;
    if scid != expected_key.scid || xuid != expected_key.xuid {
        return Err("identity_mismatch");
    }
    if !is_valid_container_name(&container_name) {
        return Err("invalid_container_name");
    }
    Ok(container_name)
}

fn verify_existing_container_identity(
    path: &Path,
    expected_key: &SaveKey,
    expected_container_name: &str,
) -> Result<(), &'static str> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err("io_error"),
    };
    if !meta.is_file() {
        // Let atomic rename fail cleanly (exercising temp cleanup) for non-file destinations.
        return Ok(());
    }
    match parse_container_header_identity(path, expected_key) {
        Ok(existing_name) => {
            if existing_name != expected_container_name {
                return Err("identity_mismatch");
            }
            Ok(())
        }
        Err("identity_mismatch") => Err("identity_mismatch"),
        Err("io_error") => Err("io_error"),
        Err(corrupt_reason) => {
            // Unparseable/corrupt files carry no provable foreign identity; allow atomic
            // replacement so a damaged file cannot permanently block commits.
            trace_gamesave_persist_diag("replace_corrupt", corrupt_reason);
            Ok(())
        }
    }
}

pub(super) fn load_partition_from_disk(root: &Path, key: &SaveKey) -> StorePartition {
    let mut partition = StorePartition::default();
    let dir = partition_dir_path(root, key);
    let entries = match fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == ErrorKind::NotFound => return partition,
        Err(_) => {
            trace_gamesave_persist_diag("load_dir", "io_error");
            return partition;
        }
    };
    let mut used_bytes = 0u64;
    for item in entries {
        let Ok(entry) = item else {
            trace_gamesave_persist_diag("load_entry", "io_error");
            continue;
        };
        let path = entry.path();
        let is_gs = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext == "gs");
        if !is_gs {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            trace_gamesave_persist_diag("load_entry", "io_error");
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        match parse_container_file(&path, key) {
            Ok((container_name, container_entry)) => {
                let expected_path = container_file_path(root, key, &container_name);
                if path.file_name() != expected_path.file_name() {
                    trace_gamesave_persist_diag("skip", "filename_identity_mismatch");
                    continue;
                }
                let entry_size = container_entry.total_size();
                if used_bytes.saturating_add(entry_size) > XGAMESAVE_DEFAULT_QUOTA_BYTES {
                    trace_gamesave_persist_diag("skip", "quota_exceeded");
                    continue;
                }
                used_bytes = used_bytes.saturating_add(entry_size);
                partition.containers.insert(container_name, container_entry);
            }
            Err(reason) => {
                trace_gamesave_persist_diag("skip", reason);
            }
        }
    }
    partition
}

pub(super) fn write_container_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), &'static str> {
    #[cfg(test)]
    if FAIL_NEXT_PERSIST.swap(false, Ordering::SeqCst) {
        return Err("injected_write_failure");
    }
    let Some(parent) = path.parent() else {
        return Err("invalid_path");
    };
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return Err("invalid_path");
    };
    fs::create_dir_all(parent).map_err(|_| "create_dir_failed")?;

    let pid = std::process::id();
    let mut created = None;
    for _ in 0..GAMESAVE_MAX_TEMP_ATTEMPTS {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                created = Some((f, tmp_path));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => return Err("temp_create_failed"),
        }
    }
    let Some((mut tmp_file, tmp_path)) = created else {
        return Err("temp_create_exhausted");
    };

    if tmp_file.write_all(bytes).is_err() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err("temp_write_failed");
    }
    if tmp_file.sync_all().is_err() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err("temp_sync_failed");
    }
    let expected_len = bytes.len() as u64;
    let actual_len = match tmp_file.metadata() {
        Ok(m) => m.len(),
        Err(_) => {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err("temp_stat_failed");
        }
    };
    if actual_len != expected_len {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err("temp_size_mismatch");
    }
    drop(tmp_file);
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err("rename_failed");
    }
    Ok(())
}

fn persist_container_to_disk(
    root: &Path,
    key: &SaveKey,
    container_name: &str,
    entry: &ContainerEntry,
) -> Result<(), &'static str> {
    let dest = container_file_path(root, key, container_name);
    verify_existing_container_identity(&dest, key, container_name)?;
    let bytes = serialize_container_file(key, container_name, entry)?;
    write_container_file_atomic(&dest, &bytes)
}

pub(super) fn delete_container_from_disk(
    root: &Path,
    key: &SaveKey,
    container_name: &str,
) -> Result<(), &'static str> {
    let dest = container_file_path(root, key, container_name);
    match fs::remove_file(&dest) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(_) => Err("remove_failed"),
    }
}

pub(super) struct ContainerSnapshot {
    name: CString,
    display_name: CString,
    blob_count: u32,
    total_size: u64,
    last_modified_time: i64,
}

pub(super) struct BlobSnapshot {
    name: CString,
    size: u32,
}

pub(super) fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs().min(i64::MAX as u64) as i64)
}

/// Validate a container name according to public Microsoft GDK rules (`XGameSave.h`):
/// - Non-empty and at most 256 bytes.
/// - Optional path portion up to the final `/`: only `A-Z`, `a-z`, `0-9`, `_`, `/`.
/// - Final file name portion: non-empty, only `A-Z`, `a-z`, `0-9`, `_`, `.`, `-`,
///   must not end with `.`, and must not contain `..`.
pub(super) fn is_valid_container_name(name: &str) -> bool {
    if name.is_empty() || name.len() > XGAMESAVE_MAX_CONTAINER_NAME_LEN {
        return false;
    }
    let (path, file) = match name.rfind('/') {
        Some(idx) => (&name[..idx], &name[idx + 1..]),
        None => ("", name),
    };
    if file.is_empty() || file.ends_with('.') || file.contains("..") {
        return false;
    }
    if !path
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
    {
        return false;
    }
    file.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub(super) unsafe fn read_cstr_bounded(ptr: *const u8, max_len: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..=max_len {
        // SAFETY: caller guarantees `ptr` points to a readable NUL-terminated string.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            return String::from_utf8(bytes).ok();
        }
        bytes.push(b);
    }
    None
}

pub(super) unsafe fn read_container_name(ptr: *const u8) -> Result<String, i32> {
    if ptr.is_null() {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    }
    // SAFETY: scan at most `XGAMESAVE_MAX_CONTAINER_NAME_LEN` bytes plus NUL.
    let Some(name) = (unsafe { read_cstr_bounded(ptr, XGAMESAVE_MAX_CONTAINER_NAME_LEN) }) else {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    };
    if !is_valid_container_name(&name) {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    }
    Ok(name)
}

pub(super) fn packed_blobs_size(blobs: &[(String, Vec<u8>)]) -> usize {
    let mut total = blobs.len().saturating_mul(size_of::<XGameSaveBlob>());
    for (name, data) in blobs {
        total = total.saturating_add(name.len().saturating_add(1));
        total = total.saturating_add(data.len());
    }
    total
}

pub(super) unsafe fn pack_blobs_into_buffer(
    blobs: &[(String, Vec<u8>)],
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
    count_of_blobs: *mut u32,
) -> i32 {
    if blobs.is_empty() {
        if !count_of_blobs.is_null() {
            // SAFETY: caller validated `count_of_blobs`.
            unsafe {
                std::ptr::write_unaligned(count_of_blobs, 0);
            }
        }
        return S_OK;
    }
    let required = packed_blobs_size(blobs);
    if blob_data.is_null() || blobs_size < required {
        if !count_of_blobs.is_null() {
            // SAFETY: caller validated `count_of_blobs`.
            unsafe {
                std::ptr::write_unaligned(count_of_blobs, 0);
            }
        }
        return E_GS_PROVIDED_BUFFER_TOO_SMALL;
    }

    let base = blob_data as *mut u8;
    let mut cursor = blobs.len() * size_of::<XGameSaveBlob>();
    for (i, (name, data)) in blobs.iter().enumerate() {
        // SAFETY: `blobs_size >= required` guarantees every slice fits within `blob_data`.
        unsafe {
            let name_ptr = base.add(cursor);
            std::ptr::copy_nonoverlapping(name.as_ptr(), name_ptr, name.len());
            *name_ptr.add(name.len()) = 0;
            cursor += name.len() + 1;

            let data_ptr = base.add(cursor);
            if !data.is_empty() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), data_ptr, data.len());
                cursor += data.len();
            }

            let entry = XGameSaveBlob {
                info: XGameSaveBlobInfo {
                    name: name_ptr,
                    size: data.len() as u32,
                },
                data: data_ptr,
            };
            std::ptr::write_unaligned(blob_data.add(i), entry);
        }
    }

    if !count_of_blobs.is_null() {
        // SAFETY: caller validated `count_of_blobs`.
        unsafe {
            std::ptr::write_unaligned(count_of_blobs, blobs.len() as u32);
        }
    }
    S_OK
}

pub(super) fn serialize_blobs(blobs: &[(String, Vec<u8>)]) -> Vec<u8> {
    if blobs.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for (name, data) in blobs {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
    }
    out
}

pub(super) fn deserialize_blobs(payload: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    if payload.is_empty() {
        return Some(Vec::new());
    }
    if payload.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes(payload[0..4].try_into().ok()?) as usize;
    let mut pos = 4usize;
    let mut blobs = Vec::with_capacity(count);
    for _ in 0..count {
        if pos.checked_add(8)? > payload.len() {
            return None;
        }
        let name_len = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
        let data_len = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        let name_end = pos.checked_add(name_len)?;
        if name_end > payload.len() {
            return None;
        }
        let name = String::from_utf8(payload[pos..name_end].to_vec()).ok()?;
        pos = name_end;
        let data_end = pos.checked_add(data_len)?;
        if data_end > payload.len() {
            return None;
        }
        let data = payload[pos..data_end].to_vec();
        pos = data_end;
        blobs.push((name, data));
    }
    if pos != payload.len() {
        return None;
    }
    Some(blobs)
}

pub(super) fn invoke_container_callbacks(
    snapshots: Vec<ContainerSnapshot>,
    context: *mut c_void,
    callback: XGameSaveContainerInfoCallback,
) {
    if !crate::error::may_invoke_guest_callback(callback as usize) {
        return;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    for snap in &snapshots {
        let info = XGameSaveContainerInfo {
            name: snap.name.as_ptr() as *const u8,
            display_name: snap.display_name.as_ptr() as *const u8,
            blob_count: snap.blob_count,
            total_size: snap.total_size,
            last_modified_time: snap.last_modified_time,
            needs_sync: false,
        };
        // SAFETY: `callback` is validated as invocable and `snap`'s `CString`s outlive the call.
        let keep_going = unsafe { callback(&info, context) };
        if !keep_going {
            break;
        }
    }
}

pub(super) fn invoke_blob_callbacks(
    snapshots: Vec<BlobSnapshot>,
    context: *mut c_void,
    callback: XGameSaveBlobInfoCallback,
) {
    if !crate::error::may_invoke_guest_callback(callback as usize) {
        return;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    for snap in &snapshots {
        let info = XGameSaveBlobInfo {
            name: snap.name.as_ptr() as *const u8,
            size: snap.size,
        };
        // SAFETY: `callback` is validated as invocable and `snap`'s `CString`s outlive the call.
        let keep_going = unsafe { callback(&info, context) };
        if !keep_going {
            break;
        }
    }
}

pub(super) fn snapshot_containers(
    provider: XGameSaveProviderHandle,
    filter: Option<&str>,
    exact: bool,
) -> Result<Vec<ContainerSnapshot>, i32> {
    if provider.is_null() {
        return Err(E_HANDLE);
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pk) = guard
        .providers
        .get(&(provider as usize))
        .map(|p| PartitionKey {
            root: p.root.clone(),
            key: p.key.clone(),
        })
    else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let Some(partition) = guard.partitions.get(&pk) else {
        return Ok(Vec::new());
    };
    let mut snapshots = Vec::new();
    for (name, entry) in &partition.containers {
        if let Some(f) = filter {
            let matched = if exact {
                name == f
            } else {
                name.starts_with(f)
            };
            if !matched {
                continue;
            }
        }
        let Ok(name_c) = CString::new(name.as_str()) else {
            continue;
        };
        let display_c = CString::new(entry.display_name.as_str())
            .unwrap_or_else(|_| CString::new(name.as_str()).unwrap_or_default());
        snapshots.push(ContainerSnapshot {
            name: name_c,
            display_name: display_c,
            blob_count: entry.blobs.len() as u32,
            total_size: entry.total_size(),
            last_modified_time: entry.last_modified_time,
        });
    }
    Ok(snapshots)
}

pub(super) fn snapshot_blobs(
    container: XGameSaveContainerHandle,
    prefix: Option<&str>,
) -> Result<Vec<BlobSnapshot>, i32> {
    if container.is_null() {
        return Err(E_HANDLE);
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((pk, container_name)) = guard.containers.get(&(container as usize)).map(|s| {
        (
            PartitionKey {
                root: s.root.clone(),
                key: s.key.clone(),
            },
            s.name.clone(),
        )
    }) else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let Some(entry) = guard
        .partitions
        .get(&pk)
        .and_then(|p| p.containers.get(&container_name))
    else {
        return Ok(Vec::new());
    };
    let mut snapshots = Vec::new();
    for (name, data) in &entry.blobs {
        if let Some(p) = prefix
            && !name.starts_with(p)
        {
            continue;
        }
        let Ok(name_c) = CString::new(name.as_str()) else {
            continue;
        };
        snapshots.push(BlobSnapshot {
            name: name_c,
            size: data.len() as u32,
        });
    }
    Ok(snapshots)
}

pub(super) unsafe fn resolve_requested_blobs(
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count: usize,
    sync_buf: Option<(usize, bool)>,
) -> Result<Vec<(String, Vec<u8>)>, i32> {
    if container.is_null() {
        return Err(E_HANDLE);
    }
    if count > MAX_READ_BLOBS_PER_CALL {
        return Err(E_INVALIDARG);
    }
    {
        let guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.containers.contains_key(&(container as usize)) {
            return Err(E_HANDLE);
        }
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if blob_names.is_null() {
        return Err(E_INVALIDARG);
    }
    let mut names = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: caller guarantees `blob_names` has at least `count` entries.
        let name_ptr = unsafe { *blob_names.add(i) };
        // SAFETY: scan up to `MAX_BLOB_NAME_LEN` bytes plus NUL.
        let Some(name) = (unsafe { read_cstr_bounded(name_ptr, MAX_BLOB_NAME_LEN) }) else {
            return Err(E_INVALIDARG);
        };
        if name.is_empty() {
            return Err(E_INVALIDARG);
        }
        names.push(name);
    }

    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((pk, container_name)) = guard.containers.get(&(container as usize)).map(|s| {
        (
            PartitionKey {
                root: s.root.clone(),
                key: s.key.clone(),
            },
            s.name.clone(),
        )
    }) else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let Some(entry) = guard
        .partitions
        .get(&pk)
        .and_then(|p| p.containers.get(&container_name))
    else {
        return Err(E_GS_BLOB_NOT_FOUND);
    };
    let mut required = names.len().saturating_mul(size_of::<XGameSaveBlob>());
    for name in &names {
        let Some(data) = entry.blobs.get(name) else {
            return Err(E_GS_BLOB_NOT_FOUND);
        };
        required = required
            .saturating_add(name.len().saturating_add(1))
            .saturating_add(data.len());
    }
    if let Some((buf_size, non_null)) = sync_buf
        && (!non_null || buf_size < required)
    {
        return Err(E_GS_PROVIDED_BUFFER_TOO_SMALL);
    }
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let Some(data) = entry.blobs.get(&name) else {
            return Err(E_GS_BLOB_NOT_FOUND);
        };
        out.push((name, data.clone()));
    }
    Ok(out)
}

pub(super) fn alloc_provider_for_user(
    requesting_user: XUserHandle,
    configuration_id: *const u8,
) -> Result<XGameSaveProviderHandle, i32> {
    let Some(xuid) = lookup_user_xuid(requesting_user) else {
        return Err(E_HANDLE);
    };
    if configuration_id.is_null() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: scan bounded SCID string.
    let Some(scid) = (unsafe { read_cstr_bounded(configuration_id, MAX_SCID_LEN) }) else {
        return Err(E_INVALIDARG);
    };
    if scid.is_empty() {
        return Err(E_INVALIDARG);
    }
    let key = SaveKey { scid, xuid };
    let session_root = crate::kernel::KernelContext::current()
        .map(|ctx| ctx.gamesave_root().map(Path::to_path_buf));
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let root = match session_root {
        Some(scoped) => scoped,
        None => guard.active_fallback_root(),
    };
    let pk = PartitionKey {
        root: root.clone(),
        key: key.clone(),
    };
    guard.ensure_partition_loaded(&pk);
    let id = guard.alloc_id();
    guard.partitions.entry(pk).or_default();
    guard.providers.insert(id, ProviderState { root, key });
    Ok(id as XGameSaveProviderHandle)
}

pub(super) fn query_remaining_quota(provider: XGameSaveProviderHandle) -> Result<i64, i32> {
    if provider.is_null() {
        return Err(E_HANDLE);
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pk) = guard
        .providers
        .get(&(provider as usize))
        .map(|p| PartitionKey {
            root: p.root.clone(),
            key: p.key.clone(),
        })
    else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let remaining = guard
        .partitions
        .get(&pk)
        .map_or(XGAMESAVE_DEFAULT_QUOTA_BYTES as i64, |p| {
            p.remaining_quota()
        });
    Ok(remaining)
}

pub(super) fn commit_update(update_context: XGameSaveUpdateHandle) -> i32 {
    if update_context.is_null() {
        return E_HANDLE;
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let (pk, container_name) = {
        let Some(update) = guard.updates.get(&(update_context as usize)) else {
            return E_HANDLE;
        };
        if update.submitted {
            return E_INVALIDARG;
        }
        if update.staged_write_bytes() > XGAMESAVE_MAX_UPDATE_SIZE_BYTES {
            return E_GS_UPDATE_TOO_BIG;
        }
        (
            PartitionKey {
                root: update.root.clone(),
                key: update.key.clone(),
            },
            update.container_name.clone(),
        )
    };

    guard.ensure_partition_loaded(&pk);

    let proposed = {
        let Some(update) = guard.updates.get(&(update_context as usize)) else {
            return E_HANDLE;
        };
        let partition = guard.partitions.get(&pk);
        let used = partition.map_or(0u64, StorePartition::used_bytes);
        let existing_container = partition.and_then(|p| p.containers.get(&container_name));
        let mut delta = 0i128;
        for (blob_name, op) in &update.ops {
            let old_len = existing_container
                .and_then(|c| c.blobs.get(blob_name))
                .map_or(0u64, |b| b.len() as u64);
            let new_len = match op {
                PendingBlobOp::Write(data) => data.len() as u64,
                PendingBlobOp::Delete => 0u64,
            };
            delta += (new_len as i128) - (old_len as i128);
        }
        if (used as i128) + delta > (XGAMESAVE_DEFAULT_QUOTA_BYTES as i128) {
            return E_GS_QUOTA_EXCEEDED;
        }

        // Build proposed container state on a clone so disk write failures never
        // diverge in-memory state or consume the caller's pending update.
        let mut entry = existing_container
            .cloned()
            .unwrap_or_else(|| ContainerEntry {
                display_name: container_name.clone(),
                blobs: BTreeMap::new(),
                last_modified_time: unix_timestamp_secs(),
            });
        if let Some(dn) = &update.display_name {
            entry.display_name = dn.clone();
        }
        for (blob_name, op) in &update.ops {
            match op {
                PendingBlobOp::Write(data) => {
                    entry.blobs.insert(blob_name.clone(), data.clone());
                }
                PendingBlobOp::Delete => {
                    entry.blobs.remove(blob_name);
                }
            }
        }
        entry.last_modified_time = unix_timestamp_secs();
        entry
    };

    if let Some(root) = pk.root.as_deref()
        && let Err(reason) = persist_container_to_disk(root, &pk.key, &container_name, &proposed)
    {
        trace_gamesave_persist_diag("write", reason);
        return E_FAIL;
    }

    let Some(update_mut) = guard.updates.get_mut(&(update_context as usize)) else {
        return E_HANDLE;
    };
    update_mut.submitted = true;
    update_mut.display_name = None;
    update_mut.ops.clear();

    guard
        .partitions
        .entry(pk)
        .or_default()
        .containers
        .insert(container_name, proposed);
    S_OK
}
