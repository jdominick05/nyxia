//! Clean-room tests for Milestone 6G:
//! - PE32+ delay-load import directory parsing (`DataDirectory[13]`, RVA + legacy VA + malformed)
//! - PE32+ `.pdata` exception table parsing (`DataDirectory[3]`)
//! - Recursive `.exe -> sibling.dll -> HLE + delay-load` VFS/SZVD auditing
//! - Cycle-safe topological `DllMain` initialization order
//! - `dry_run_load_plan_from_vfs` and `.pdata` module metadata registration

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_FILE_DLL, IMAGE_FILE_MACHINE_AMD64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
    ImportSymbol, PeImage, RuntimeFunction,
};
use nyxia_hle::{
    ExportRegistry, KernelContext, LoadOptions, audit_pe_imports_with_registry, audit_vfs_imports,
    compute_dll_main_init_order, dry_run_load_plan_from_vfs, register_kernel_exports,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-m6g-{prefix}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy)]
enum TestSym<'a> {
    Name(&'a str),
    Ordinal(u16),
}

struct PeSpec<'a> {
    is_dll: bool,
    image_base: u64,
    imports: &'a [(&'a str, &'a [TestSym<'a>])],
    delay_imports: &'a [(&'a str, &'a [TestSym<'a>])],
    delay_va_based: bool,
    exports: &'a [&'a str],
    pdata: &'a [RuntimeFunction],
    tls_callback_rvas: &'a [u32],
    reloc_rvas: &'a [u32],
}

impl<'a> Default for PeSpec<'a> {
    fn default() -> Self {
        Self {
            is_dll: false,
            image_base: 0x1_4000_0000,
            imports: &[],
            delay_imports: &[],
            delay_va_based: false,
            exports: &[],
            pdata: &[],
            tls_callback_rvas: &[],
            reloc_rvas: &[],
        }
    }
}

fn build_synthetic_pe(spec: &PeSpec<'_>) -> Vec<u8> {
    // Layout:
    // - Headers: 0x000..0x200
    // - .text/.rdata/.data combined at RVA 0x1000..0x3000 (file 0x200..0x2200)
    // - .reloc at RVA 0x3000..0x4000 (file 0x2200..0x3200)
    let size_of_image = 0x4000u32;
    let total_file_size = 0x3200usize;
    let mut img = vec![0u8; total_file_size];

    // DOS header
    img[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
    img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

    // PE signature + COFF header at 0x80
    img[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes());
    let coff = 0x84;
    img[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    img[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    img[coff + 16..coff + 18].copy_from_slice(&0x00F0u16.to_le_bytes());
    let chars: u16 = if spec.is_dll {
        0x0022 | IMAGE_FILE_DLL
    } else {
        0x0022
    };
    img[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

    // Optional header at 0x98
    let opt = 0x98;
    img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    img[opt + 16..opt + 20].copy_from_slice(&0u32.to_le_bytes()); // EntryPoint = 0
    img[opt + 24..opt + 32].copy_from_slice(&spec.image_base.to_le_bytes());
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    img[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
    img[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    // Section 0: .rdata (RVA 0x1000, size 0x2000, file 0x200)
    let sec0 = opt + 0xF0;
    img[sec0..sec0 + 6].copy_from_slice(b".rdata");
    img[sec0 + 8..sec0 + 12].copy_from_slice(&0x2000u32.to_le_bytes());
    img[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    img[sec0 + 16..sec0 + 20].copy_from_slice(&0x2000u32.to_le_bytes());
    img[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
    img[sec0 + 36..sec0 + 40].copy_from_slice(
        &(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE).to_le_bytes(),
    );

    // Section 1: .reloc (RVA 0x3000, size 0x1000, file 0x2200)
    let sec1 = sec0 + 40;
    img[sec1..sec1 + 6].copy_from_slice(b".reloc");
    img[sec1 + 8..sec1 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
    img[sec1 + 12..sec1 + 16].copy_from_slice(&0x3000u32.to_le_bytes());
    img[sec1 + 16..sec1 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
    img[sec1 + 20..sec1 + 24].copy_from_slice(&0x2200u32.to_le_bytes());
    img[sec1 + 36..sec1 + 40].copy_from_slice(&IMAGE_SCN_MEM_READ.to_le_bytes());

    let mut cursor = 0x200usize;
    let to_rva = |file_off: usize| -> u32 { (file_off - 0x200 + 0x1000) as u32 };
    let align8 = |v: usize| -> usize { (v + 7) & !7 };

    // 1. Eager imports
    if !spec.imports.is_empty() {
        let dir_file = cursor;
        let desc_bytes = (spec.imports.len() + 1) * 20;
        cursor = align8(cursor + desc_bytes);

        for (idx, &(dll_name, syms)) in spec.imports.iter().enumerate() {
            let desc = dir_file + idx * 20;
            let name_off = cursor;
            img[name_off..name_off + dll_name.len()].copy_from_slice(dll_name.as_bytes());
            cursor = align8(cursor + dll_name.len() + 1);

            let int_off = cursor;
            cursor += (syms.len() + 1) * 8;
            let iat_off = cursor;
            cursor += (syms.len() + 1) * 8;

            img[desc..desc + 4].copy_from_slice(&to_rva(int_off).to_le_bytes());
            img[desc + 12..desc + 16].copy_from_slice(&to_rva(name_off).to_le_bytes());
            img[desc + 16..desc + 20].copy_from_slice(&to_rva(iat_off).to_le_bytes());

            for (s_idx, &sym) in syms.iter().enumerate() {
                let val: u64 = match sym {
                    TestSym::Ordinal(ord) => (1u64 << 63) | u64::from(ord),
                    TestSym::Name(s) => {
                        let hn_off = cursor;
                        cursor = align8(cursor + 2 + s.len() + 1);
                        img[hn_off + 2..hn_off + 2 + s.len()].copy_from_slice(s.as_bytes());
                        u64::from(to_rva(hn_off))
                    }
                };
                img[int_off + s_idx * 8..int_off + (s_idx + 1) * 8]
                    .copy_from_slice(&val.to_le_bytes());
                img[iat_off + s_idx * 8..iat_off + (s_idx + 1) * 8]
                    .copy_from_slice(&val.to_le_bytes());
            }
        }

        let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        img[dd..dd + 4].copy_from_slice(&to_rva(dir_file).to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&(desc_bytes as u32).to_le_bytes());
    }

    // 2. Delay-load imports (DataDirectory[13])
    if !spec.delay_imports.is_empty() {
        cursor = align8(cursor);
        let dir_file = cursor;
        let desc_bytes = (spec.delay_imports.len() + 1) * 32;
        cursor = align8(cursor + desc_bytes);

        let encode_ptr = |rva: u32| -> u32 {
            if spec.delay_va_based {
                (spec.image_base as u32).wrapping_add(rva)
            } else {
                rva
            }
        };

        for (idx, &(dll_name, syms)) in spec.delay_imports.iter().enumerate() {
            let desc = dir_file + idx * 32;
            let name_off = cursor;
            img[name_off..name_off + dll_name.len()].copy_from_slice(dll_name.as_bytes());
            cursor = align8(cursor + dll_name.len() + 1);

            let int_off = cursor;
            cursor += (syms.len() + 1) * 8;
            let iat_off = cursor;
            cursor += (syms.len() + 1) * 8;

            let gr_attrs: u32 = if spec.delay_va_based { 0 } else { 1 };
            img[desc..desc + 4].copy_from_slice(&gr_attrs.to_le_bytes());
            img[desc + 4..desc + 8].copy_from_slice(&encode_ptr(to_rva(name_off)).to_le_bytes());
            img[desc + 12..desc + 16].copy_from_slice(&encode_ptr(to_rva(iat_off)).to_le_bytes());
            img[desc + 16..desc + 20].copy_from_slice(&encode_ptr(to_rva(int_off)).to_le_bytes());

            for (s_idx, &sym) in syms.iter().enumerate() {
                let val: u64 = match sym {
                    TestSym::Ordinal(ord) => (1u64 << 63) | u64::from(ord),
                    TestSym::Name(s) => {
                        let hn_off = cursor;
                        cursor = align8(cursor + 2 + s.len() + 1);
                        img[hn_off + 2..hn_off + 2 + s.len()].copy_from_slice(s.as_bytes());
                        u64::from(to_rva(hn_off))
                    }
                };
                img[int_off + s_idx * 8..int_off + (s_idx + 1) * 8]
                    .copy_from_slice(&val.to_le_bytes());
            }
        }

        let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
        img[dd..dd + 4].copy_from_slice(&to_rva(dir_file).to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&(desc_bytes as u32).to_le_bytes());
    }

    // 3. Exports
    if !spec.exports.is_empty() {
        cursor = align8(cursor);
        let dir_file = cursor;
        cursor += 40;
        let funcs_off = cursor;
        cursor += spec.exports.len() * 4;
        let names_off = cursor;
        cursor += spec.exports.len() * 4;
        let ords_off = cursor;
        cursor += spec.exports.len() * 2;
        cursor = align8(cursor);

        let dll_name_off = cursor;
        let dll_name = b"mod.dll\0";
        img[dll_name_off..dll_name_off + dll_name.len()].copy_from_slice(dll_name);
        cursor = align8(cursor + dll_name.len());

        img[dir_file + 12..dir_file + 16].copy_from_slice(&to_rva(dll_name_off).to_le_bytes());
        img[dir_file + 16..dir_file + 20].copy_from_slice(&1u32.to_le_bytes());
        img[dir_file + 20..dir_file + 24]
            .copy_from_slice(&(spec.exports.len() as u32).to_le_bytes());
        img[dir_file + 24..dir_file + 28]
            .copy_from_slice(&(spec.exports.len() as u32).to_le_bytes());
        img[dir_file + 28..dir_file + 32].copy_from_slice(&to_rva(funcs_off).to_le_bytes());
        img[dir_file + 32..dir_file + 36].copy_from_slice(&to_rva(names_off).to_le_bytes());
        img[dir_file + 36..dir_file + 40].copy_from_slice(&to_rva(ords_off).to_le_bytes());

        for (i, &name) in spec.exports.iter().enumerate() {
            let s_off = cursor;
            img[s_off..s_off + name.len()].copy_from_slice(name.as_bytes());
            cursor = align8(cursor + name.len() + 1);
            img[funcs_off + i * 4..funcs_off + (i + 1) * 4]
                .copy_from_slice(&0x1010u32.to_le_bytes());
            img[names_off + i * 4..names_off + (i + 1) * 4]
                .copy_from_slice(&to_rva(s_off).to_le_bytes());
            img[ords_off + i * 2..ords_off + (i + 1) * 2]
                .copy_from_slice(&(i as u16).to_le_bytes());
        }

        let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_EXPORT * 8;
        img[dd..dd + 4].copy_from_slice(&to_rva(dir_file).to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&(cursor - dir_file).to_le_bytes()[..4]);
    }

    // 4. .pdata (DataDirectory[3])
    if !spec.pdata.is_empty() {
        cursor = align8(cursor);
        let pdata_off = cursor;
        for (i, rf) in spec.pdata.iter().enumerate() {
            let off = pdata_off + i * 12;
            img[off..off + 4].copy_from_slice(&rf.begin_address.to_le_bytes());
            img[off + 4..off + 8].copy_from_slice(&rf.end_address.to_le_bytes());
            img[off + 8..off + 12].copy_from_slice(&rf.unwind_info_address.to_le_bytes());
        }
        let pdata_bytes = spec.pdata.len() * 12;
        cursor = align8(cursor + pdata_bytes);

        let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8;
        img[dd..dd + 4].copy_from_slice(&to_rva(pdata_off).to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&(pdata_bytes as u32).to_le_bytes());
    }

    // 5. Static TLS directory + callback array (DataDirectory[9])
    if !spec.tls_callback_rvas.is_empty() {
        cursor = align8(cursor);
        let cb_arr_off = cursor;
        for (i, &cb_rva) in spec.tls_callback_rvas.iter().enumerate() {
            let va = spec.image_base + u64::from(cb_rva);
            img[cb_arr_off + i * 8..cb_arr_off + (i + 1) * 8].copy_from_slice(&va.to_le_bytes());
        }
        cursor += (spec.tls_callback_rvas.len() + 1) * 8;

        let tls_off = cursor;
        let cb_arr_va = spec.image_base + u64::from(to_rva(cb_arr_off));
        img[tls_off + 24..tls_off + 32].copy_from_slice(&cb_arr_va.to_le_bytes());

        let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_TLS * 8;
        img[dd..dd + 4].copy_from_slice(&to_rva(tls_off).to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&40u32.to_le_bytes());
    }

    // 6. Base relocations (.reloc at RVA 0x3000, file 0x2200)
    if !spec.reloc_rvas.is_empty() {
        let reloc_off = 0x2200usize;
        let block_size = 8 + spec.reloc_rvas.len() * 2;
        img[reloc_off..reloc_off + 4].copy_from_slice(&0x1000u32.to_le_bytes());
        img[reloc_off + 4..reloc_off + 8].copy_from_slice(&(block_size as u32).to_le_bytes());
        for (i, &rva) in spec.reloc_rvas.iter().enumerate() {
            let entry: u16 = (10u16 << 12) | ((rva - 0x1000) as u16 & 0x0FFF);
            img[reloc_off + 8 + i * 2..reloc_off + 10 + i * 2]
                .copy_from_slice(&entry.to_le_bytes());
        }
        let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;
        img[dd..dd + 4].copy_from_slice(&0x3000u32.to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&(block_size as u32).to_le_bytes());
    }

    img
}

#[test]
fn delay_load_rva_va_and_malformed_parsing() {
    // 1. Modern RVA-based delay-load imports (named + ordinal)
    let rva_pe_bytes = build_synthetic_pe(&PeSpec {
        delay_imports: &[
            (
                "user32.dll",
                &[TestSym::Name("MessageBoxW"), TestSym::Ordinal(7)],
            ),
            ("winhttp.dll", &[TestSym::Name("WinHttpOpen")]),
        ],
        ..Default::default()
    });
    let rva_pe = PeImage::parse(&rva_pe_bytes).unwrap();
    assert!(rva_pe.has_delay_imports());
    assert_eq!(rva_pe.delay_imports.len(), 2);
    assert_eq!(rva_pe.delay_imports[0].name, "user32.dll");
    assert_eq!(rva_pe.delay_imports[0].entries.len(), 2);
    assert!(matches!(
        &rva_pe.delay_imports[0].entries[0].symbol,
        ImportSymbol::Name { name, .. } if name == "MessageBoxW"
    ));
    assert_eq!(
        rva_pe.delay_imports[0].entries[1].symbol,
        ImportSymbol::Ordinal(7)
    );
    assert_eq!(rva_pe.delay_imports[1].name, "winhttp.dll");

    // 2. Legacy VA-based delay-load imports (grAttrs & 1 == 0)
    let va_pe_bytes = build_synthetic_pe(&PeSpec {
        image_base: 0x1000_0000,
        delay_imports: &[("advapi32.dll", &[TestSym::Name("RegOpenKeyExW")])],
        delay_va_based: true,
        ..Default::default()
    });
    let va_pe = PeImage::parse(&va_pe_bytes).unwrap();
    assert_eq!(va_pe.delay_imports.len(), 1);
    assert_eq!(va_pe.delay_imports[0].name, "advapi32.dll");
    assert!(matches!(
        &va_pe.delay_imports[0].entries[0].symbol,
        ImportSymbol::Name { name, .. } if name == "RegOpenKeyExW"
    ));

    // 3. Malformed VA-based delay-load (VA < ImageBase) is rejected cleanly
    let mut bad_va = va_pe_bytes;
    let opt = 0x98;
    let dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
    let dir_rva = u32::from_le_bytes(bad_va[dd..dd + 4].try_into().unwrap());
    let dir_file = (dir_rva - 0x1000 + 0x200) as usize;
    // Overwrite rvaDLLName with a value below ImageBase (0x1000_0000)
    bad_va[dir_file + 4..dir_file + 8].copy_from_slice(&0x0000_1234u32.to_le_bytes());
    assert!(PeImage::parse(&bad_va).is_err());

    // 4. Truncated delay-load directory (< 32 bytes) is rejected cleanly
    let mut bad_size = rva_pe_bytes;
    bad_size[dd + 4..dd + 8].copy_from_slice(&16u32.to_le_bytes());
    assert!(PeImage::parse(&bad_size).is_err());
}

#[test]
fn pdata_exception_directory_parsing_and_validation() {
    let pe_bytes = build_synthetic_pe(&PeSpec {
        pdata: &[
            RuntimeFunction {
                begin_address: 0x1000,
                end_address: 0x1080,
                unwind_info_address: 0x2000,
            },
            RuntimeFunction {
                begin_address: 0x1100,
                end_address: 0x1240,
                unwind_info_address: 0x2040,
            },
        ],
        ..Default::default()
    });
    let pe = PeImage::parse(&pe_bytes).unwrap();
    assert_eq!(pe.runtime_functions().len(), 2);
    assert_eq!(pe.runtime_functions[0].begin_address, 0x1000);
    assert_eq!(pe.runtime_functions[1].end_address, 0x1240);

    // Non-12-byte-aligned .pdata size must error cleanly
    let mut bad_stride = pe_bytes.clone();
    let dd = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8;
    bad_stride[dd + 4..dd + 8].copy_from_slice(&10u32.to_le_bytes());
    assert!(PeImage::parse(&bad_stride).is_err());

    // begin_address >= end_address must error cleanly
    let bad_span_bytes = build_synthetic_pe(&PeSpec {
        pdata: &[RuntimeFunction {
            begin_address: 0x1200,
            end_address: 0x1100,
            unwind_info_address: 0x2000,
        }],
        ..Default::default()
    });
    assert!(PeImage::parse(&bad_span_bytes).is_err());
}

#[test]
fn recursive_vfs_audit_covers_sibling_dlls_and_delay_load_closures() {
    let tmp = TempDir::new("recursive-audit");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();

    // sibling_b.dll: exports `HelperB`, imports HLE `GetCurrentProcessId`
    let sibling_b = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("kernel32.dll", &[TestSym::Name("GetCurrentProcessId")])],
        exports: &["HelperB"],
        ..Default::default()
    });

    // sibling_a.dll: exports `HelperA`, eagerly imports `sibling_b!HelperB`,
    // and delay-loads HLE `GetTickCount64` + missing `MissingDelayFn`.
    let sibling_a = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("sibling_b.dll", &[TestSym::Name("HelperB")])],
        delay_imports: &[(
            "kernel32.dll",
            &[
                TestSym::Name("GetTickCount64"),
                TestSym::Name("MissingDelayFn"),
            ],
        )],
        exports: &["HelperA"],
        ..Default::default()
    });

    // game.exe: eagerly imports `sibling_a!HelperA` and delay-loads `sibling_b!HelperB`.
    let game_exe = build_synthetic_pe(&PeSpec {
        is_dll: false,
        imports: &[("sibling_a.dll", &[TestSym::Name("HelperA")])],
        delay_imports: &[("sibling_b.dll", &[TestSym::Name("HelperB")])],
        ..Default::default()
    });

    fs::write(src_dir.join("sibling_b.dll"), &sibling_b).unwrap();
    fs::write(src_dir.join("sibling_a.dll"), &sibling_a).unwrap();
    fs::write(src_dir.join("game.exe"), &game_exe).unwrap();

    let szvd_path = tmp.path().join("bundle.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();
    let reader = SzvdReader::open(&szvd_path).unwrap();

    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);

    // Direct PE audit surfaces delay-load imports clearly
    let sib_a_audit =
        audit_pe_imports_with_registry(&sibling_a, &registry, Some("sibling_a.dll")).unwrap();
    assert_eq!(sib_a_audit.delay_dll_count(), 1);
    assert!(sib_a_audit.format_report().contains("[delay-load]"));
    assert!(
        sib_a_audit
            .format_report()
            .contains("[MISSING] MissingDelayFn (delay-load)")
    );

    // Recursive VFS audit includes both game.exe AND both sibling DLLs
    let vfs_audit = audit_vfs_imports(&reader, &registry).unwrap();
    assert_eq!(vfs_audit.executables.len(), 1);
    assert_eq!(vfs_audit.sibling_dll_audits.len(), 2);

    let exe = &vfs_audit.executables[0];
    assert_eq!(exe.resolved_count, 2); // sibling_a!HelperA (eager) + sibling_b!HelperB (delay-load)
    assert_eq!(exe.missing_count, 0);

    let sib_a_vfs = vfs_audit
        .sibling_dll_audits
        .iter()
        .find(|a| a.image_path.as_deref() == Some("sibling_a.dll"))
        .unwrap();
    assert_eq!(sib_a_vfs.resolved_count, 2); // HelperB + GetTickCount64
    assert_eq!(sib_a_vfs.missing_count, 1); // MissingDelayFn
    assert_eq!(vfs_audit.total_missing(), 1);
}

#[test]
fn topological_dll_main_order_handles_diamonds_and_cycles_deterministically() {
    // Diamond: exe -> [a, b], a -> [c], b -> [c]
    let mut diamond = HashMap::new();
    diamond.insert("exe".into(), vec!["a".into(), "b".into()]);
    diamond.insert("a".into(), vec!["c".into()]);
    diamond.insert("b".into(), vec!["c".into()]);
    diamond.insert("c".into(), vec![]);

    let res = compute_dll_main_init_order(&["exe".into()], &diamond);
    assert!(res.broken_cycles.is_empty());
    assert_eq!(res.order, vec!["c", "a", "b", "exe"]);

    // Cycle: exe -> a -> b -> a
    let mut cyclic = HashMap::new();
    cyclic.insert("exe".into(), vec!["a".into()]);
    cyclic.insert("a".into(), vec!["b".into()]);
    cyclic.insert("b".into(), vec!["a".into()]);

    let cyc_res = compute_dll_main_init_order(&["exe".into()], &cyclic);
    assert_eq!(cyc_res.order, vec!["b", "a", "exe"]);
    assert_eq!(cyc_res.broken_cycles, vec![("b".into(), "a".into())]);
}

#[test]
fn dry_run_launch_plan_and_module_metadata_pdata_wiring() {
    let tmp = TempDir::new("launch-plan");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();

    let dep_b = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("kernel32.dll", &[TestSym::Name("GetCurrentThreadId")])],
        exports: &["DepBFn"],
        pdata: &[RuntimeFunction {
            begin_address: 0x1000,
            end_address: 0x1040,
            unwind_info_address: 0x1800,
        }],
        reloc_rvas: &[0x1008],
        ..Default::default()
    });

    let dep_a = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("dep_b.dll", &[TestSym::Name("DepBFn")])],
        exports: &["DepAFn"],
        pdata: &[
            RuntimeFunction {
                begin_address: 0x1000,
                end_address: 0x1040,
                unwind_info_address: 0x1800,
            },
            RuntimeFunction {
                begin_address: 0x1050,
                end_address: 0x1090,
                unwind_info_address: 0x1820,
            },
        ],
        tls_callback_rvas: &[],
        reloc_rvas: &[0x1008],
        ..Default::default()
    });

    let game_exe = build_synthetic_pe(&PeSpec {
        is_dll: false,
        imports: &[("dep_a.dll", &[TestSym::Name("DepAFn")])],
        delay_imports: &[("kernel32.dll", &[TestSym::Name("GetTickCount64")])],
        pdata: &[RuntimeFunction {
            begin_address: 0x1000,
            end_address: 0x1060,
            unwind_info_address: 0x1800,
        }],
        tls_callback_rvas: &[0x1010],
        ..Default::default()
    });

    fs::write(src_dir.join("dep_b.dll"), &dep_b).unwrap();
    fs::write(src_dir.join("dep_a.dll"), &dep_a).unwrap();
    fs::write(src_dir.join("game.exe"), &game_exe).unwrap();

    let szvd_path = tmp.path().join("plan.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path).unwrap());

    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);

    let plan = dry_run_load_plan_from_vfs(&*vfs, "game.exe", &registry, &[]).unwrap();
    assert!(plan.is_ready());
    assert!(plan.is_fully_resolved());
    assert_eq!(plan.entry_executable, "game.exe");
    assert_eq!(plan.dll_main_init_order, vec!["dep_b", "dep_a"]);
    assert_eq!(plan.module_load_order, vec!["dep_b", "dep_a", "game.exe"]);
    assert_eq!(plan.total_image_footprint, 3 * 0x4000);
    assert_eq!(plan.total_relocation_count, 2);
    assert_eq!(plan.total_tls_callback_count, 1);
    assert_eq!(plan.total_runtime_function_count, 4);
    assert_eq!(plan.eager_resolved_count, 3);
    assert_eq!(plan.eager_missing_count, 0);
    assert_eq!(plan.delay_resolved_count, 1);
    assert_eq!(plan.delay_missing_count, 0);

    // Also verify ModuleManager wires .pdata runtime_function_count into module metadata on live load
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);
    let _loaded = unsafe { ctx.load_module("dep_a.dll", Some(LoadOptions::default())) }.unwrap();
    assert_eq!(
        ctx.modules()
            .module_metadata("dep_a.dll")
            .unwrap()
            .runtime_function_count,
        2
    );
    assert_eq!(
        ctx.modules()
            .module_metadata("dep_b.dll")
            .unwrap()
            .runtime_function_count,
        1
    );
    assert_eq!(ctx.modules().total_runtime_functions(), 3);
}

#[test]
fn dry_run_launch_plan_audits_transitive_delay_loaded_siblings() {
    let tmp = TempDir::new("delay-closure");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();

    // delay_b.dll: exports DelayBFn, imports missing HLE symbol MissingTransitiveFn
    let delay_b = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("kernel32.dll", &[TestSym::Name("MissingTransitiveFn")])],
        exports: &["DelayBFn"],
        ..Default::default()
    });

    // delay_a.dll: exports DelayAFn, delay-loads delay_b!DelayBFn
    let delay_a = build_synthetic_pe(&PeSpec {
        is_dll: true,
        delay_imports: &[("delay_b.dll", &[TestSym::Name("DelayBFn")])],
        exports: &["DelayAFn"],
        ..Default::default()
    });

    // game.exe: delay-loads delay_a!DelayAFn
    let game_exe = build_synthetic_pe(&PeSpec {
        is_dll: false,
        delay_imports: &[("delay_a.dll", &[TestSym::Name("DelayAFn")])],
        ..Default::default()
    });

    fs::write(src_dir.join("delay_b.dll"), &delay_b).unwrap();
    fs::write(src_dir.join("delay_a.dll"), &delay_a).unwrap();
    fs::write(src_dir.join("game.exe"), &game_exe).unwrap();

    let szvd_path = tmp.path().join("delay_closure.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path).unwrap());

    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);

    let plan = dry_run_load_plan_from_vfs(&*vfs, "game.exe", &registry, &[]).unwrap();
    // Delay-loaded siblings stay out of DllMain process-attach init order
    assert!(plan.dll_main_init_order.is_empty());
    // Both delay_a -> delay_b delay edges resolved, and delay_b's missing eager import is surfaced
    assert_eq!(plan.delay_resolved_count, 2);
    assert_eq!(plan.delay_missing_count, 0);
    assert_eq!(plan.eager_missing_count, 1);
    assert!(!plan.is_ready());
    assert!(!plan.is_fully_resolved());
    assert_eq!(
        plan.missing_eager_imports,
        vec![(
            "delay_b".to_string(),
            "kernel32.dll".to_string(),
            "MissingTransitiveFn".to_string()
        )]
    );
}

#[test]
fn dry_run_launch_plan_promotes_delay_first_module_and_its_eager_closure() {
    let tmp = TempDir::new("delay-promote");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();

    // Diamond: game.exe delay->a, game.exe eager->b->a->c
    let mod_c = build_synthetic_pe(&PeSpec {
        is_dll: true,
        exports: &["CFn"],
        ..Default::default()
    });
    let mod_a = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("mod_c.dll", &[TestSym::Name("CFn")])],
        exports: &["AFn"],
        ..Default::default()
    });
    let mod_b = build_synthetic_pe(&PeSpec {
        is_dll: true,
        imports: &[("mod_a.dll", &[TestSym::Name("AFn")])],
        exports: &["BFn"],
        ..Default::default()
    });
    let game_exe = build_synthetic_pe(&PeSpec {
        is_dll: false,
        imports: &[("mod_b.dll", &[TestSym::Name("BFn")])],
        delay_imports: &[("mod_a.dll", &[TestSym::Name("AFn")])],
        ..Default::default()
    });

    fs::write(src_dir.join("mod_c.dll"), &mod_c).unwrap();
    fs::write(src_dir.join("mod_a.dll"), &mod_a).unwrap();
    fs::write(src_dir.join("mod_b.dll"), &mod_b).unwrap();
    fs::write(src_dir.join("game.exe"), &game_exe).unwrap();

    let szvd_path = tmp.path().join("delay_promote.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path).unwrap());

    let registry = ExportRegistry::new();
    let plan = dry_run_load_plan_from_vfs(&*vfs, "game.exe", &registry, &[]).unwrap();
    assert!(plan.is_fully_resolved());
    assert_eq!(plan.dll_main_init_order, vec!["mod_c", "mod_a", "mod_b"]);
    assert_eq!(plan.total_image_footprint, 4 * 0x4000);
}
