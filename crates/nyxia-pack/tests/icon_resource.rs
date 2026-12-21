//! Verification tests for Nyxia brand icon assets, Win32 `.res` encoding,
//! and embedded Windows PE `.rsrc` icon resources.

use std::fs;
use std::path::PathBuf;

#[path = "../../../tools/win32_icon_res.rs"]
mod win32_icon_res;

const EXPECTED_SIZES: [u16; 6] = [16, 32, 48, 64, 128, 256];
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];

fn assets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedResRecord<'a> {
    type_id: u16,
    name_id: u16,
    language_id: u16,
    data: &'a [u8],
}

fn parse_ico_frames(ico: &[u8]) -> Vec<(u16, u16, &[u8])> {
    assert!(ico.len() >= 6, "ICO too short");
    assert_eq!(u16::from_le_bytes([ico[0], ico[1]]), 0, "idReserved");
    assert_eq!(u16::from_le_bytes([ico[2], ico[3]]), 1, "idType");
    let count = usize::from(u16::from_le_bytes([ico[4], ico[5]]));
    let mut frames = Vec::with_capacity(count);
    for i in 0..count {
        let off = 6 + i * 16;
        let w = if ico[off] == 0 {
            256
        } else {
            u16::from(ico[off])
        };
        let h = if ico[off + 1] == 0 {
            256
        } else {
            u16::from(ico[off + 1])
        };
        let len =
            u32::from_le_bytes([ico[off + 8], ico[off + 9], ico[off + 10], ico[off + 11]]) as usize;
        let start = u32::from_le_bytes([ico[off + 12], ico[off + 13], ico[off + 14], ico[off + 15]])
            as usize;
        frames.push((w, h, &ico[start..start + len]));
    }
    frames
}

fn parse_res_records(res: &[u8]) -> Vec<ParsedResRecord<'_>> {
    assert!(res.len() >= 32, ".res shorter than null header");
    // Verify mandatory 32-byte null header.
    assert_eq!(u32::from_le_bytes(res[0..4].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(res[4..8].try_into().unwrap()), 32);
    assert_eq!(u16::from_le_bytes(res[8..10].try_into().unwrap()), 0xFFFF);
    assert_eq!(u16::from_le_bytes(res[10..12].try_into().unwrap()), 0);
    assert_eq!(
        u16::from_le_bytes(res[12..16][0..2].try_into().unwrap()),
        0xFFFF
    );
    assert_eq!(u16::from_le_bytes(res[14..16].try_into().unwrap()), 0);

    let mut pos = 32usize;
    let mut records = Vec::new();
    while pos < res.len() {
        assert_eq!(pos & 3, 0, "record header must be DWORD-aligned");
        let data_size = u32::from_le_bytes(res[pos..pos + 4].try_into().unwrap()) as usize;
        let hdr_size = u32::from_le_bytes(res[pos + 4..pos + 8].try_into().unwrap()) as usize;
        assert_eq!(hdr_size, 32, "expected ordinal 32-byte resource header");
        assert_eq!(
            u16::from_le_bytes(res[pos + 8..pos + 10].try_into().unwrap()),
            0xFFFF
        );
        let type_id = u16::from_le_bytes(res[pos + 10..pos + 12].try_into().unwrap());
        assert_eq!(
            u16::from_le_bytes(res[pos + 12..pos + 14].try_into().unwrap()),
            0xFFFF
        );
        let name_id = u16::from_le_bytes(res[pos + 14..pos + 16].try_into().unwrap());
        let language_id = u16::from_le_bytes(res[pos + 22..pos + 24].try_into().unwrap());
        let data_start = pos + hdr_size;
        let data_end = data_start + data_size;
        assert!(data_end <= res.len(), "resource payload extends past EOF");
        records.push(ParsedResRecord {
            type_id,
            name_id,
            language_id,
            data: &res[data_start..data_end],
        });
        pos = (data_end + 3) & !3;
    }
    records
}

#[test]
fn brand_ico_and_png_assets_are_valid() {
    let dir = assets_dir();
    let ico = fs::read(dir.join("nyxia.ico")).expect("read assets/nyxia.ico");
    let png = fs::read(dir.join("nyxia.png")).expect("read assets/nyxia.png");

    let frames = parse_ico_frames(&ico);
    let sizes: Vec<u16> = frames
        .iter()
        .map(|(w, h, _)| {
            assert_eq!(w, h, "icon frame must be square");
            *w
        })
        .collect();
    assert_eq!(sizes, EXPECTED_SIZES);

    for (size, _, data) in &frames {
        if *size <= 48 {
            // 32-bit BGRA BMP DIB header with doubled height (XOR + AND mask).
            assert!(data.len() >= 40, "DIB header truncated");
            assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), 40);
            assert_eq!(
                i32::from_le_bytes(data[4..8].try_into().unwrap()),
                i32::from(*size)
            );
            assert_eq!(
                i32::from_le_bytes(data[8..12].try_into().unwrap()),
                i32::from(*size) * 2
            );
            assert_eq!(u16::from_le_bytes(data[12..14].try_into().unwrap()), 1);
            assert_eq!(u16::from_le_bytes(data[14..16].try_into().unwrap()), 32);
        } else {
            // PNG-compressed frame with matching IHDR dimensions.
            assert!(
                data.starts_with(&PNG_SIGNATURE),
                "expected PNG header for {size}x{size}"
            );
            assert_eq!(&data[12..16], b"IHDR");
            assert_eq!(
                u32::from_be_bytes(data[16..20].try_into().unwrap()),
                u32::from(*size)
            );
            assert_eq!(
                u32::from_be_bytes(data[20..24].try_into().unwrap()),
                u32::from(*size)
            );
            if *size == 256 {
                assert_eq!(
                    *data,
                    png.as_slice(),
                    "assets/nyxia.png must match 256x256 ICO frame"
                );
            }
        }
    }
}

#[test]
fn win32_res_encoding_is_deterministic_and_complete() {
    let ico = fs::read(assets_dir().join("nyxia.ico")).expect("read assets/nyxia.ico");
    let res_a = win32_icon_res::build_icon_res(&ico).expect("build .res (1)");
    let res_b = win32_icon_res::build_icon_res(&ico).expect("build .res (2)");
    assert_eq!(
        res_a, res_b,
        ".res output must be byte-for-byte deterministic"
    );
    assert_eq!(
        res_a.len() & 3,
        0,
        ".res total length must be DWORD-aligned"
    );

    let frames = parse_ico_frames(&ico);
    let records = parse_res_records(&res_a);
    assert_eq!(records.len(), frames.len() + 1);

    for (idx, (_, _, frame_data)) in frames.iter().enumerate() {
        let rec = &records[idx];
        assert_eq!(rec.type_id, win32_icon_res::RT_ICON);
        assert_eq!(rec.name_id, (idx + 1) as u16);
        assert_eq!(rec.language_id, 0);
        assert_eq!(rec.data, *frame_data);
    }

    let group = records.last().expect("group icon record");
    assert_eq!(group.type_id, win32_icon_res::RT_GROUP_ICON);
    assert_eq!(group.name_id, win32_icon_res::GROUP_ICON_ID);
    assert_eq!(group.language_id, 0);
    assert_eq!(group.data.len(), 6 + frames.len() * 14);
    assert_eq!(u16::from_le_bytes(group.data[0..2].try_into().unwrap()), 0);
    assert_eq!(u16::from_le_bytes(group.data[2..4].try_into().unwrap()), 1);
    assert_eq!(
        u16::from_le_bytes(group.data[4..6].try_into().unwrap()),
        frames.len() as u16
    );
    for (idx, (_, _, frame_data)) in frames.iter().enumerate() {
        let off = 6 + idx * 14;
        let bytes_in_res =
            u32::from_le_bytes(group.data[off + 8..off + 12].try_into().unwrap()) as usize;
        let icon_id = u16::from_le_bytes(group.data[off + 12..off + 14].try_into().unwrap());
        assert_eq!(bytes_in_res, frame_data.len());
        assert_eq!(icon_id, (idx + 1) as u16);
    }
}

#[test]
fn win32_res_rejects_malformed_ico_inputs() {
    assert!(win32_icon_res::build_icon_res(&[]).is_err());
    assert!(win32_icon_res::build_icon_res(&[0, 0, 2, 0, 1, 0]).is_err()); // cursor, not icon
    assert!(win32_icon_res::build_icon_res(&[0, 0, 1, 0, 0, 0]).is_err()); // zero frames
    let mut bad_offset = vec![0u8; 6 + 16];
    bad_offset[2] = 1; // type = icon
    bad_offset[4] = 1; // count = 1
    bad_offset[6 + 8] = 4; // bytes_in_res = 4
    bad_offset[6 + 12] = 6; // overlaps directory header
    assert!(win32_icon_res::build_icon_res(&bad_offset).is_err());
}

#[cfg(windows)]
#[test]
fn windows_pe_contains_embedded_icon_resources() {
    let exe = fs::read(env!("CARGO_BIN_EXE_nyxia-pack")).expect("read nyxia-pack.exe");
    let ico = fs::read(assets_dir().join("nyxia.ico")).expect("read assets/nyxia.ico");
    let frames = parse_ico_frames(&ico);

    let (rsrc, rsrc_va) = find_pe_rsrc_section(&exe).expect("PE must contain .rsrc section");
    let group = find_rsrc_leaf(rsrc, rsrc_va, win32_icon_res::RT_GROUP_ICON, 1)
        .expect("PE .rsrc must contain RT_GROUP_ICON ID 1");
    assert_eq!(group.len(), 6 + frames.len() * 14);
    assert_eq!(
        u16::from_le_bytes(group[4..6].try_into().unwrap()),
        frames.len() as u16
    );

    for (idx, (_, _, frame_data)) in frames.iter().enumerate() {
        let icon_id = (idx + 1) as u16;
        let leaf = find_rsrc_leaf(rsrc, rsrc_va, win32_icon_res::RT_ICON, icon_id)
            .unwrap_or_else(|| panic!("PE .rsrc missing RT_ICON ID {icon_id}"));
        assert_eq!(
            leaf, *frame_data,
            "embedded RT_ICON ID {icon_id} must match assets/nyxia.ico frame"
        );
    }
}

#[cfg(windows)]
fn find_pe_rsrc_section(pe: &[u8]) -> Option<(&[u8], u32)> {
    if pe.len() < 0x40 || &pe[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().ok()?) as usize;
    if pe.get(pe_off..pe_off + 4)? != b"PE\0\0" {
        return None;
    }
    let num_sections = u16::from_le_bytes(pe[pe_off + 6..pe_off + 8].try_into().ok()?) as usize;
    let opt_hdr_size = u16::from_le_bytes(pe[pe_off + 20..pe_off + 22].try_into().ok()?) as usize;
    let opt_off = pe_off + 24;
    let magic = u16::from_le_bytes(pe[opt_off..opt_off + 2].try_into().ok()?);
    let dd_off = match magic {
        0x10B => opt_off + 96,  // PE32
        0x20B => opt_off + 112, // PE32+
        _ => return None,
    };
    // Data directory entry #2 is IMAGE_DIRECTORY_ENTRY_RESOURCE.
    let rsrc_rva = u32::from_le_bytes(pe[dd_off + 16..dd_off + 20].try_into().ok()?);
    let rsrc_size = u32::from_le_bytes(pe[dd_off + 20..dd_off + 24].try_into().ok()?);
    if rsrc_rva == 0 || rsrc_size == 0 {
        return None;
    }
    let sec_off = opt_off + opt_hdr_size;
    for i in 0..num_sections {
        let s = sec_off + i * 40;
        let va = u32::from_le_bytes(pe[s + 12..s + 16].try_into().ok()?);
        let raw_size = u32::from_le_bytes(pe[s + 16..s + 20].try_into().ok()?) as usize;
        let raw_ptr = u32::from_le_bytes(pe[s + 20..s + 24].try_into().ok()?) as usize;
        let vsize = u32::from_le_bytes(pe[s + 8..s + 12].try_into().ok()?);
        let span = vsize.max(raw_size as u32);
        if rsrc_rva >= va && rsrc_rva < va + span {
            let delta = (rsrc_rva - va) as usize;
            let start = raw_ptr + delta;
            let end = start + (rsrc_size as usize).min(raw_size - delta);
            return Some((pe.get(start..end)?, rsrc_rva));
        }
    }
    None
}

#[cfg(windows)]
fn find_rsrc_leaf<'a>(
    rsrc: &'a [u8],
    rsrc_va: u32,
    type_id: u16,
    name_id: u16,
) -> Option<&'a [u8]> {
    let type_dir = lookup_id_dir(rsrc, 0, type_id)?;
    let name_dir = lookup_id_dir(rsrc, type_dir, name_id)?;
    // Accept the first language entry (we emit LANG_NEUTRAL = 0).
    let entry = first_lang_leaf(rsrc, name_dir)?;
    let data_rva = u32::from_le_bytes(rsrc[entry..entry + 4].try_into().ok()?);
    let data_size = u32::from_le_bytes(rsrc[entry + 4..entry + 8].try_into().ok()?) as usize;
    let off = data_rva.checked_sub(rsrc_va)? as usize;
    rsrc.get(off..off + data_size)
}

#[cfg(windows)]
fn lookup_id_dir(rsrc: &[u8], dir_off: usize, target_id: u16) -> Option<usize> {
    let named = u16::from_le_bytes(rsrc[dir_off + 12..dir_off + 14].try_into().ok()?) as usize;
    let id_count = u16::from_le_bytes(rsrc[dir_off + 14..dir_off + 16].try_into().ok()?) as usize;
    let base = dir_off + 16 + named * 8;
    for i in 0..id_count {
        let e = base + i * 8;
        let id = u32::from_le_bytes(rsrc[e..e + 4].try_into().ok()?);
        let target = u32::from_le_bytes(rsrc[e + 4..e + 8].try_into().ok()?);
        if id == u32::from(target_id) && (target & 0x8000_0000) != 0 {
            return Some((target & 0x7FFF_FFFF) as usize);
        }
    }
    None
}

#[cfg(windows)]
fn first_lang_leaf(rsrc: &[u8], dir_off: usize) -> Option<usize> {
    let named = u16::from_le_bytes(rsrc[dir_off + 12..dir_off + 14].try_into().ok()?) as usize;
    let id_count = u16::from_le_bytes(rsrc[dir_off + 14..dir_off + 16].try_into().ok()?) as usize;
    if id_count == 0 {
        return None;
    }
    let e = dir_off + 16 + named * 8;
    let target = u32::from_le_bytes(rsrc[e + 4..e + 8].try_into().ok()?);
    if (target & 0x8000_0000) != 0 {
        return None;
    }
    Some(target as usize)
}
