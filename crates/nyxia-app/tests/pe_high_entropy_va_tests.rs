//! Verify `nyxia-app.exe` PE32+ `DllCharacteristics` disables `HIGHENTROPYVA` on Windows MSVC.
//!
//! Disabling `/HIGHENTROPYVA` keeps driver-placed ReBAR `vkMapMemory` mappings below the 40-bit
//! guest VA ceiling (`GUEST_VA_LIMIT_40BIT`) while preserving `/DYNAMICBASE` and `/NXCOMPAT`.

const DOS_MAGIC: [u8; 2] = *b"MZ";
const PE_SIGNATURE: [u8; 4] = *b"PE\0\0";
const PE32_PLUS_MAGIC: u16 = 0x020b;

const E_LFANEW_OFFSET: usize = 0x3c;
const COFF_HEADER_LEN: usize = 20;
const SIZE_OF_OPTIONAL_HEADER_OFFSET: usize = 16;
const DLL_CHARACTERISTICS_OFFSET: usize = 70;
const MIN_OPTIONAL_HEADER_LEN: usize = DLL_CHARACTERISTICS_OFFSET + 2;

const IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA: u16 = 0x0020;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset.checked_add(2).ok_or("offset overflow")?)
        .ok_or_else(|| format!("truncated u16 at offset 0x{offset:x}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset.checked_add(4).ok_or("offset overflow")?)
        .ok_or_else(|| format!("truncated u32 at offset 0x{offset:x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_pe32_plus_dll_characteristics(bytes: &[u8]) -> Result<u16, String> {
    if bytes.get(0..2) != Some(&DOS_MAGIC) {
        return Err("missing DOS MZ magic".to_string());
    }
    let pe_off = usize::try_from(read_u32_le(bytes, E_LFANEW_OFFSET)?)
        .map_err(|_| "e_lfanew overflows usize".to_string())?;
    let sig_end = pe_off
        .checked_add(PE_SIGNATURE.len())
        .ok_or("PE header offset overflow")?;
    if bytes.get(pe_off..sig_end) != Some(&PE_SIGNATURE) {
        return Err(format!("missing PE signature at offset 0x{pe_off:x}"));
    }

    let size_of_opt_off = sig_end
        .checked_add(SIZE_OF_OPTIONAL_HEADER_OFFSET)
        .ok_or("COFF header offset overflow")?;
    let size_of_optional_header = usize::from(read_u16_le(bytes, size_of_opt_off)?);
    if size_of_optional_header < MIN_OPTIONAL_HEADER_LEN {
        return Err(format!(
            "optional header too small: {size_of_optional_header} < {MIN_OPTIONAL_HEADER_LEN}"
        ));
    }

    let opt_off = sig_end
        .checked_add(COFF_HEADER_LEN)
        .ok_or("optional header offset overflow")?;
    let magic = read_u16_le(bytes, opt_off)?;
    if magic != PE32_PLUS_MAGIC {
        return Err(format!(
            "expected PE32+ magic 0x{PE32_PLUS_MAGIC:04x}, got 0x{magic:04x}"
        ));
    }

    let dll_chars_off = opt_off
        .checked_add(DLL_CHARACTERISTICS_OFFSET)
        .ok_or("DllCharacteristics offset overflow")?;
    read_u16_le(bytes, dll_chars_off)
}

fn synthetic_pe32_plus(dll_characteristics: u16) -> Vec<u8> {
    let pe_off = 0x80usize;
    let opt_off = pe_off + 24;
    let mut bytes = vec![0u8; opt_off + 112];
    bytes[0..2].copy_from_slice(&DOS_MAGIC);
    bytes[E_LFANEW_OFFSET..E_LFANEW_OFFSET + 4].copy_from_slice(&(pe_off as u32).to_le_bytes());
    bytes[pe_off..pe_off + 4].copy_from_slice(&PE_SIGNATURE);
    bytes[pe_off + 4 + SIZE_OF_OPTIONAL_HEADER_OFFSET
        ..pe_off + 4 + SIZE_OF_OPTIONAL_HEADER_OFFSET + 2]
        .copy_from_slice(&112u16.to_le_bytes());
    bytes[opt_off..opt_off + 2].copy_from_slice(&PE32_PLUS_MAGIC.to_le_bytes());
    bytes[opt_off + DLL_CHARACTERISTICS_OFFSET..opt_off + DLL_CHARACTERISTICS_OFFSET + 2]
        .copy_from_slice(&dll_characteristics.to_le_bytes());
    bytes
}

#[test]
fn parses_synthetic_pe32_plus_dll_characteristics() {
    let with_high_entropy = IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA
        | IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE
        | IMAGE_DLLCHARACTERISTICS_NX_COMPAT;
    assert_eq!(
        parse_pe32_plus_dll_characteristics(&synthetic_pe32_plus(with_high_entropy)).unwrap(),
        with_high_entropy
    );

    let without_high_entropy =
        IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE | IMAGE_DLLCHARACTERISTICS_NX_COMPAT;
    let parsed =
        parse_pe32_plus_dll_characteristics(&synthetic_pe32_plus(without_high_entropy)).unwrap();
    assert_eq!(parsed & IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA, 0);
    assert_ne!(parsed & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE, 0);
    assert_ne!(parsed & IMAGE_DLLCHARACTERISTICS_NX_COMPAT, 0);
}

#[test]
fn rejects_invalid_or_truncated_pe_headers() {
    let mut bad_mz = synthetic_pe32_plus(0);
    bad_mz[0] = b'X';
    assert!(parse_pe32_plus_dll_characteristics(&bad_mz).is_err());

    let mut bad_pe = synthetic_pe32_plus(0);
    bad_pe[0x80] = b'X';
    assert!(parse_pe32_plus_dll_characteristics(&bad_pe).is_err());

    let mut bad_magic = synthetic_pe32_plus(0);
    let opt_off = 0x80 + 24;
    bad_magic[opt_off..opt_off + 2].copy_from_slice(&0x010bu16.to_le_bytes());
    assert!(parse_pe32_plus_dll_characteristics(&bad_magic).is_err());

    let mut tiny_opt = synthetic_pe32_plus(0);
    tiny_opt
        [0x80 + 4 + SIZE_OF_OPTIONAL_HEADER_OFFSET..0x80 + 4 + SIZE_OF_OPTIONAL_HEADER_OFFSET + 2]
        .copy_from_slice(&64u16.to_le_bytes());
    assert!(parse_pe32_plus_dll_characteristics(&tiny_opt).is_err());

    let truncated = synthetic_pe32_plus(0)[..0x80 + 24 + DLL_CHARACTERISTICS_OFFSET + 1].to_vec();
    assert!(parse_pe32_plus_dll_characteristics(&truncated).is_err());
}

#[cfg(all(target_os = "windows", target_env = "msvc"))]
#[test]
fn nyxia_app_disables_high_entropy_va_and_keeps_aslr_dep() {
    let exe_path = env!("CARGO_BIN_EXE_nyxia-app");
    let bytes =
        std::fs::read(exe_path).unwrap_or_else(|e| panic!("failed to read {exe_path}: {e}"));
    let dll_chars = parse_pe32_plus_dll_characteristics(&bytes)
        .unwrap_or_else(|e| panic!("failed to parse PE header of {exe_path}: {e}"));

    assert_eq!(
        dll_chars & IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA,
        0,
        "IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA (0x0020) must be cleared; DllCharacteristics=0x{dll_chars:04x}"
    );
    assert_ne!(
        dll_chars & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE,
        0,
        "IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE (0x0040) must remain set; DllCharacteristics=0x{dll_chars:04x}"
    );
    assert_ne!(
        dll_chars & IMAGE_DLLCHARACTERISTICS_NX_COMPAT,
        0,
        "IMAGE_DLLCHARACTERISTICS_NX_COMPAT (0x0100) must remain set; DllCharacteristics=0x{dll_chars:04x}"
    );
}
