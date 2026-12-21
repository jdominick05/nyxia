//! Unit tests for `boot_cli`.

mod frame_dump_tests;
mod probe_tests;
mod summary_and_dirty_tests;
mod veh_tests;
mod vfs_and_cli_tests;

use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_FILE_DLL, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
};

#[cfg(target_arch = "x86_64")]
static TRACE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Build a clean-room synthetic PE32+ image with optional exports, eager imports,
/// delay-load imports, and `.pdata` `RUNTIME_FUNCTION` entries.
fn build_synthetic_pe(
    is_dll: bool,
    exports: &[&str],
    eager_imports: &[(&str, &[&str])],
    delay_imports: &[(&str, &[&str])],
    pdata_count: usize,
) -> Vec<u8> {
    // Layout:
    // 0x0000..0x0200: DOS + NT headers + 2 section headers (.text @ RVA 0x1000, .rdata @ RVA 0x2000)
    // 0x0200..0x0400: .text (file 0x200, RVA 0x1000)
    // 0x0400..0x1400: .rdata (file 0x400, RVA 0x2000)
    let mut pe = vec![0u8; 0x1400];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");

    let coff = 0x84;
    pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    pe[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    let chars = if is_dll {
        0x0022u16 | IMAGE_FILE_DLL
    } else {
        0x0022u16
    };
    pe[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

    let opt = 0x98;
    pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes()); // ImageBase
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    let sec0 = opt + 240;
    pe[sec0..sec0 + 5].copy_from_slice(b".text");
    pe[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec0 + 36..sec0 + 40].copy_from_slice(
        &(0x0000_0020u32 | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ).to_le_bytes(),
    );

    let sec1 = sec0 + 40;
    pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
    pe[sec1 + 8..sec1 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    pe[sec1 + 16..sec1 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[sec1 + 20..sec1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
    pe[sec1 + 36..sec1 + 40]
        .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

    // Helper to map RVA in .rdata (0x2000..0x3000) -> file offset (0x400..0x1400)
    let mut cursor = 0x400usize;
    let alloc = |cursor: &mut usize, size: usize| -> (usize, u32) {
        let align = (*cursor + 7) & !7;
        let file_off = align;
        let rva = 0x2000u32 + (file_off - 0x400) as u32;
        *cursor = file_off + size;
        (file_off, rva)
    };
    let dd_base = opt + 112;
    let set_dd = |pe: &mut [u8], idx: usize, rva: u32, size: u32| {
        let off = dd_base + idx * 8;
        pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
    };

    // 1. Exports
    if !exports.is_empty() {
        let (dir_off, dir_rva) = alloc(&mut cursor, 40);
        let (eat_off, eat_rva) = alloc(&mut cursor, exports.len() * 4);
        let (npt_off, npt_rva) = alloc(&mut cursor, exports.len() * 4);
        let (ord_off, ord_rva) = alloc(&mut cursor, exports.len() * 2);
        let dll_name = b"sib.dll\0";
        let (name_off, name_rva) = alloc(&mut cursor, dll_name.len());
        pe[name_off..name_off + dll_name.len()].copy_from_slice(dll_name);

        pe[dir_off + 12..dir_off + 16].copy_from_slice(&name_rva.to_le_bytes());
        pe[dir_off + 16..dir_off + 20].copy_from_slice(&1u32.to_le_bytes()); // Base = 1
        pe[dir_off + 20..dir_off + 24].copy_from_slice(&(exports.len() as u32).to_le_bytes());
        pe[dir_off + 24..dir_off + 28].copy_from_slice(&(exports.len() as u32).to_le_bytes());
        pe[dir_off + 28..dir_off + 32].copy_from_slice(&eat_rva.to_le_bytes());
        pe[dir_off + 32..dir_off + 36].copy_from_slice(&npt_rva.to_le_bytes());
        pe[dir_off + 36..dir_off + 40].copy_from_slice(&ord_rva.to_le_bytes());

        for (i, sym) in exports.iter().enumerate() {
            let func_rva = 0x1000u32 + (i as u32) * 16;
            pe[eat_off + i * 4..eat_off + i * 4 + 4].copy_from_slice(&func_rva.to_le_bytes());
            let (s_off, s_rva) = alloc(&mut cursor, sym.len() + 1);
            pe[s_off..s_off + sym.len()].copy_from_slice(sym.as_bytes());
            pe[npt_off + i * 4..npt_off + i * 4 + 4].copy_from_slice(&s_rva.to_le_bytes());
            pe[ord_off + i * 2..ord_off + i * 2 + 2].copy_from_slice(&(i as u16).to_le_bytes());
        }
        set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_EXPORT, dir_rva, 40);
    }

    // 2. Eager imports
    if !eager_imports.is_empty() {
        let desc_bytes = (eager_imports.len() + 1) * 20;
        let (desc_off, desc_rva) = alloc(&mut cursor, desc_bytes);
        for (i, (dll, syms)) in eager_imports.iter().enumerate() {
            let (d_off, d_rva) = alloc(&mut cursor, dll.len() + 1);
            pe[d_off..d_off + dll.len()].copy_from_slice(dll.as_bytes());

            let (ilt_off, ilt_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
            let (iat_off, iat_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
            for (j, sym) in syms.iter().enumerate() {
                let (hn_off, hn_rva) = alloc(&mut cursor, 2 + sym.len() + 1);
                pe[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                let entry = u64::from(hn_rva);
                pe[ilt_off + j * 8..ilt_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                pe[iat_off + j * 8..iat_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
            }

            let ent = desc_off + i * 20;
            pe[ent..ent + 4].copy_from_slice(&ilt_rva.to_le_bytes());
            pe[ent + 12..ent + 16].copy_from_slice(&d_rva.to_le_bytes());
            pe[ent + 16..ent + 20].copy_from_slice(&iat_rva.to_le_bytes());
        }
        set_dd(
            &mut pe,
            IMAGE_DIRECTORY_ENTRY_IMPORT,
            desc_rva,
            desc_bytes as u32,
        );
    }

    // 3. Delay-load imports (IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT = 13, 32-byte descriptors)
    if !delay_imports.is_empty() {
        let desc_bytes = (delay_imports.len() + 1) * 32;
        let (desc_off, desc_rva) = alloc(&mut cursor, desc_bytes);
        for (i, (dll, syms)) in delay_imports.iter().enumerate() {
            let (d_off, d_rva) = alloc(&mut cursor, dll.len() + 1);
            pe[d_off..d_off + dll.len()].copy_from_slice(dll.as_bytes());

            let (int_off, int_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
            let (_iat_off, iat_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
            for (j, sym) in syms.iter().enumerate() {
                let (hn_off, hn_rva) = alloc(&mut cursor, 2 + sym.len() + 1);
                pe[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                let entry = u64::from(hn_rva);
                pe[int_off + j * 8..int_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
            }

            let ent = desc_off + i * 32;
            pe[ent..ent + 4].copy_from_slice(&1u32.to_le_bytes()); // grAttrs = 1 (RVA-based)
            pe[ent + 4..ent + 8].copy_from_slice(&d_rva.to_le_bytes());
            pe[ent + 12..ent + 16].copy_from_slice(&iat_rva.to_le_bytes());
            pe[ent + 16..ent + 20].copy_from_slice(&int_rva.to_le_bytes());
        }
        set_dd(
            &mut pe,
            IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
            desc_rva,
            desc_bytes as u32,
        );
    }

    // 4. .pdata RUNTIME_FUNCTION entries (12 bytes each: BeginAddress, EndAddress, UnwindInfo)
    if pdata_count > 0 {
        let pdata_bytes = pdata_count * 12;
        let (p_off, p_rva) = alloc(&mut cursor, pdata_bytes);
        for i in 0..pdata_count {
            let off = p_off + i * 12;
            let begin = 0x1000u32 + (i as u32) * 16;
            let end = begin + 12;
            pe[off..off + 4].copy_from_slice(&begin.to_le_bytes());
            pe[off + 4..off + 8].copy_from_slice(&end.to_le_bytes());
            pe[off + 8..off + 12].copy_from_slice(&0x2000u32.to_le_bytes());
        }
        set_dd(
            &mut pe,
            IMAGE_DIRECTORY_ENTRY_EXCEPTION,
            p_rva,
            pdata_bytes as u32,
        );
    }

    // 5. Minimal .reloc block (0 entries) so PeLoader allows relocation away from ImageBase.
    let (reloc_off, reloc_rva) = alloc(&mut cursor, 8);
    pe[reloc_off..reloc_off + 4].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[reloc_off + 4..reloc_off + 8].copy_from_slice(&8u32.to_le_bytes());
    set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_BASERELOC, reloc_rva, 8);

    pe
}
