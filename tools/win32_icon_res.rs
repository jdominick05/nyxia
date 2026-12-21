//! Deterministic, zero-dependency Win32 `.res` icon resource builder.
//!
//! Shared between `crates/nyxia-app/build.rs`, `crates/nyxia-pack/build.rs`,
//! and unit/integration tests via `#[path = "../../tools/win32_icon_res.rs"]`.
//!
//! Encodes `RT_ICON` (type 3, IDs `1..=N`) and `RT_GROUP_ICON` (type 14, ID `1`)
//! records directly from a standard Windows `.ico` container with zero
//! timestamps and 4-byte DWORD alignment so release builds stay reproducible
//! without requiring `rc.exe` on `PATH`.

use std::env;
use std::fs;
use std::path::PathBuf;

/// Win32 resource type identifier for individual icon images (`RT_ICON`).
pub const RT_ICON: u16 = 3;

/// Win32 resource type identifier for icon directory groups (`RT_GROUP_ICON`).
pub const RT_GROUP_ICON: u16 = 14;

/// Ordinal resource ID assigned to the primary application icon group.
pub const GROUP_ICON_ID: u16 = 1;

/// Win32 memory flags matching standard icon resources (`MOVEABLE | PURE | DISCARDABLE`).
const MEMORY_FLAGS_ICON: u16 = 0x1030;

/// Neutral language ID (`LANG_NEUTRAL | SUBLANG_NEUTRAL`).
const LANGUAGE_ID_NEUTRAL: u16 = 0x0000;

/// Parsed entry from an `.ico` `ICONDIR` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IconEntry<'a> {
    width: u8,
    height: u8,
    color_count: u8,
    reserved: u8,
    planes: u16,
    bit_count: u16,
    data: &'a [u8],
}

/// Convert a Windows `.ico` byte slice into a deterministic Win32 binary `.res` file.
pub fn build_icon_res(ico: &[u8]) -> Result<Vec<u8>, String> {
    let entries = parse_ico(ico)?;

    // Start with the mandatory 32-byte null resource header.
    let mut out = Vec::with_capacity(32 + ico.len() + entries.len() * 64 + 64);
    write_res_header(&mut out, 0, 0, 0, 0, 0);

    // Emit each icon frame as `RT_ICON` with 1-based ordinal IDs.
    let mut group_payload = Vec::with_capacity(6 + entries.len() * 14);
    group_payload.extend_from_slice(&0u16.to_le_bytes()); // idReserved
    group_payload.extend_from_slice(&1u16.to_le_bytes()); // idType (1 = icon)
    group_payload.extend_from_slice(&(entries.len() as u16).to_le_bytes()); // idCount

    for (idx, entry) in entries.iter().enumerate() {
        let icon_id = (idx + 1) as u16;
        let data_len = u32::try_from(entry.data.len())
            .map_err(|_| format!("icon frame {icon_id} exceeds u32 length"))?;
        write_res_header(
            &mut out,
            data_len,
            RT_ICON,
            icon_id,
            MEMORY_FLAGS_ICON,
            LANGUAGE_ID_NEUTRAL,
        );
        out.extend_from_slice(entry.data);
        pad_to_dword(&mut out);

        // Append matching GRPICONDIRENTRY (14 bytes).
        group_payload.push(entry.width);
        group_payload.push(entry.height);
        group_payload.push(entry.color_count);
        group_payload.push(entry.reserved);
        group_payload.extend_from_slice(&entry.planes.to_le_bytes());
        group_payload.extend_from_slice(&entry.bit_count.to_le_bytes());
        group_payload.extend_from_slice(&data_len.to_le_bytes());
        group_payload.extend_from_slice(&icon_id.to_le_bytes());
    }

    let group_len = u32::try_from(group_payload.len())
        .map_err(|_| "RT_GROUP_ICON payload exceeds u32 length".to_string())?;
    write_res_header(
        &mut out,
        group_len,
        RT_GROUP_ICON,
        GROUP_ICON_ID,
        MEMORY_FLAGS_ICON,
        LANGUAGE_ID_NEUTRAL,
    );
    out.extend_from_slice(&group_payload);
    pad_to_dword(&mut out);

    Ok(out)
}

fn parse_ico(ico: &[u8]) -> Result<Vec<IconEntry<'_>>, String> {
    if ico.len() < 6 {
        return Err(format!(
            "ICO truncated: expected at least 6 bytes, got {}",
            ico.len()
        ));
    }
    let reserved = u16::from_le_bytes([ico[0], ico[1]]);
    let ico_type = u16::from_le_bytes([ico[2], ico[3]]);
    let count = u16::from_le_bytes([ico[4], ico[5]]);

    if reserved != 0 {
        return Err(format!(
            "ICO invalid reserved field: {reserved} (expected 0)"
        ));
    }
    if ico_type != 1 {
        return Err(format!("ICO invalid type field: {ico_type} (expected 1)"));
    }
    if count == 0 {
        return Err("ICO contains zero icon frames".to_string());
    }

    let dir_end = 6usize
        .checked_add(
            usize::from(count)
                .checked_mul(16)
                .ok_or("ICO directory overflow")?,
        )
        .ok_or("ICO directory size overflow")?;
    if ico.len() < dir_end {
        return Err(format!(
            "ICO truncated directory: need {dir_end} bytes, got {}",
            ico.len()
        ));
    }

    let mut entries = Vec::with_capacity(usize::from(count));
    for i in 0..usize::from(count) {
        let off = 6 + i * 16;
        let width = ico[off];
        let height = ico[off + 1];
        let color_count = ico[off + 2];
        let entry_reserved = ico[off + 3];
        let planes = u16::from_le_bytes([ico[off + 4], ico[off + 5]]);
        let bit_count = u16::from_le_bytes([ico[off + 6], ico[off + 7]]);
        let bytes_in_res =
            u32::from_le_bytes([ico[off + 8], ico[off + 9], ico[off + 10], ico[off + 11]]);
        let image_offset =
            u32::from_le_bytes([ico[off + 12], ico[off + 13], ico[off + 14], ico[off + 15]]);

        if bytes_in_res == 0 {
            return Err(format!("ICO frame {} has zero length", i + 1));
        }
        let start = usize::try_from(image_offset).map_err(|_| "ICO offset exceeds usize")?;
        let len = usize::try_from(bytes_in_res).map_err(|_| "ICO frame length exceeds usize")?;
        if start < dir_end {
            return Err(format!(
                "ICO frame {} overlaps directory header (offset {start} < {dir_end})",
                i + 1
            ));
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| format!("ICO frame {} offset/length overflow", i + 1))?;
        let data = ico
            .get(start..end)
            .ok_or_else(|| format!("ICO frame {} extends past end of file", i + 1))?;

        entries.push(IconEntry {
            width,
            height,
            color_count,
            reserved: entry_reserved,
            planes,
            bit_count,
            data,
        });
    }

    Ok(entries)
}

fn write_res_header(
    out: &mut Vec<u8>,
    data_size: u32,
    type_id: u16,
    name_id: u16,
    memory_flags: u16,
    language_id: u16,
) {
    out.extend_from_slice(&data_size.to_le_bytes()); // DataSize
    out.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize
    out.extend_from_slice(&0xFFFFu16.to_le_bytes()); // TYPE ordinal marker
    out.extend_from_slice(&type_id.to_le_bytes()); // TYPE ordinal ID
    out.extend_from_slice(&0xFFFFu16.to_le_bytes()); // NAME ordinal marker
    out.extend_from_slice(&name_id.to_le_bytes()); // NAME ordinal ID
    out.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    out.extend_from_slice(&memory_flags.to_le_bytes()); // MemoryFlags
    out.extend_from_slice(&language_id.to_le_bytes()); // LanguageId
    out.extend_from_slice(&0u32.to_le_bytes()); // Version
    out.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
}

fn pad_to_dword(out: &mut Vec<u8>) {
    let rem = out.len() & 3;
    if rem != 0 {
        out.resize(out.len() + (4 - rem), 0);
    }
}

/// Embed `assets/nyxia.ico` into `bin_name` when targeting Windows.
///
/// No-op on non-Windows targets so Linux/macOS builds emit zero linker flags.
#[allow(dead_code)]
pub fn embed_windows_icon(bin_name: &str) {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .expect("CARGO_MANIFEST_DIR must be set");
    let ico_path = manifest_dir.join("../../assets/nyxia.ico");
    let helper_path = manifest_dir.join("../../tools/win32_icon_res.rs");
    println!("cargo:rerun-if-changed={}", ico_path.display());
    println!("cargo:rerun-if-changed={}", helper_path.display());

    let ico_bytes = fs::read(&ico_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", ico_path.display()));
    let res_bytes = build_icon_res(&ico_bytes)
        .unwrap_or_else(|err| panic!("failed to encode Win32 .res from nyxia.ico: {err}"));

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let res_path = out_dir.join(format!("{bin_name}_icon.res"));
    let needs_write = fs::read(&res_path).ok().as_deref() != Some(res_bytes.as_slice());
    if needs_write {
        fs::write(&res_path, &res_bytes)
            .unwrap_or_else(|err| panic!("failed to write {}: {err}", res_path.display()));
    }

    println!("cargo:rustc-link-arg-bin={bin_name}={}", res_path.display());
}
