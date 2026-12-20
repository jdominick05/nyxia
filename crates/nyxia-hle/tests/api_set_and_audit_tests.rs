use nyxia_hle::nyxia_guest_fn;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_EXPORT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_FILE_DLL,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_WRITE, ImportSymbol,
};
use nyxia_hle::{
    ExportRegistry, LoadOptions, PeLoader, SymbolAuditStatus, audit_pe_imports,
    audit_pe_imports_with_registry, audit_vfs_imports, register_kernel_exports,
};
use nyxia_os::default_memory;
use nyxia_vfs::{SzvdOptions, SzvdReader, SzvdWriter};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-audit-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
enum TestImport<'a> {
    Name(&'a str),
    Ordinal(u16),
}

/// Build a synthetic PE32+ image with arbitrary import descriptors (names and/or ordinals)
/// and optional export names (for sibling DLL testing).
fn build_pe32_plus_with_imports_and_exports(
    is_dll: bool,
    imports: &[(&str, &[TestImport<'_>])],
    exports: &[&str],
) -> Vec<u8> {
    let sec_rva: u32 = 0x1000;
    let sec_file_off: usize = 0x200;

    let mut sec = Vec::<u8>::new();
    let write_u16 = |buf: &mut Vec<u8>, off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let write_u32 = |buf: &mut Vec<u8>, off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let write_u64 = |buf: &mut Vec<u8>, off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    // Import Directory
    let mut import_dir_rva = 0u32;
    let mut import_dir_size = 0u32;
    if !imports.is_empty() {
        import_dir_rva = sec_rva;
        let desc_count = imports.len() + 1;
        let desc_bytes = desc_count * 20;
        sec.resize(desc_bytes, 0);
        import_dir_size = desc_bytes as u32;

        for (idx, (dll_name, syms)) in imports.iter().enumerate() {
            let dll_name_rva = sec_rva + sec.len() as u32;
            sec.extend_from_slice(dll_name.as_bytes());
            sec.push(0);
            while !sec.len().is_multiple_of(8) {
                sec.push(0);
            }

            let int_off = sec.len();
            let int_rva = sec_rva + int_off as u32;
            sec.resize(int_off + (syms.len() + 1) * 8, 0);

            let iat_off = sec.len();
            let iat_rva = sec_rva + iat_off as u32;
            sec.resize(iat_off + (syms.len() + 1) * 8, 0);

            for (s_idx, sym) in syms.iter().enumerate() {
                let thunk_val: u64 = match sym {
                    TestImport::Ordinal(ord) => (1u64 << 63) | u64::from(*ord),
                    TestImport::Name(name) => {
                        let hn_rva = sec_rva + sec.len() as u32;
                        sec.extend_from_slice(&0u16.to_le_bytes());
                        sec.extend_from_slice(name.as_bytes());
                        sec.push(0);
                        while !sec.len().is_multiple_of(2) {
                            sec.push(0);
                        }
                        u64::from(hn_rva)
                    }
                };
                write_u64(&mut sec, int_off + s_idx * 8, thunk_val);
                write_u64(&mut sec, iat_off + s_idx * 8, thunk_val);
            }

            let desc_off = idx * 20;
            write_u32(&mut sec, desc_off, int_rva);
            write_u32(&mut sec, desc_off + 12, dll_name_rva);
            write_u32(&mut sec, desc_off + 16, iat_rva);
        }
    }

    // Export Directory (if any)
    let mut export_dir_rva = 0u32;
    let mut export_dir_size = 0u32;
    if !exports.is_empty() {
        while !sec.len().is_multiple_of(4) {
            sec.push(0);
        }
        let exp_off = sec.len();
        export_dir_rva = sec_rva + exp_off as u32;
        sec.resize(exp_off + 40, 0);

        let dll_name_rva = sec_rva + sec.len() as u32;
        sec.extend_from_slice(b"sibling_mod.dll\0");
        while !sec.len().is_multiple_of(4) {
            sec.push(0);
        }

        let n = exports.len();
        let funcs_off = sec.len();
        let funcs_rva = sec_rva + funcs_off as u32;
        sec.resize(funcs_off + n * 4, 0);

        let names_off = sec.len();
        let names_rva = sec_rva + names_off as u32;
        sec.resize(names_off + n * 4, 0);

        let ords_off = sec.len();
        let ords_rva = sec_rva + ords_off as u32;
        sec.resize(ords_off + n * 2, 0);

        for (i, name) in exports.iter().enumerate() {
            let name_rva = sec_rva + sec.len() as u32;
            sec.extend_from_slice(name.as_bytes());
            sec.push(0);
            write_u32(&mut sec, funcs_off + i * 4, sec_rva + 0x10);
            write_u32(&mut sec, names_off + i * 4, name_rva);
            write_u16(&mut sec, ords_off + i * 2, i as u16);
        }

        write_u32(&mut sec, exp_off + 12, dll_name_rva);
        write_u32(&mut sec, exp_off + 16, 1); // OrdinalBase
        write_u32(&mut sec, exp_off + 20, n as u32); // NumberOfFunctions
        write_u32(&mut sec, exp_off + 24, n as u32); // NumberOfNames
        write_u32(&mut sec, exp_off + 28, funcs_rva);
        write_u32(&mut sec, exp_off + 32, names_rva);
        write_u32(&mut sec, exp_off + 36, ords_rva);

        export_dir_size = (sec.len() - exp_off) as u32;
    }

    let raw_size = sec.len().max(0x200).next_multiple_of(0x200);
    sec.resize(raw_size, 0);
    let size_of_image = sec_rva + (raw_size as u32).next_multiple_of(0x1000);

    let mut img = vec![0u8; sec_file_off + raw_size];
    img[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
    img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    img[0x80..0x84].copy_from_slice(b"PE\0\0");

    let coff = 0x84;
    img[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    img[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
    img[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    let chars: u16 = if is_dll {
        0x0022 | IMAGE_FILE_DLL
    } else {
        0x0022
    };
    img[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

    let opt = 0x98;
    img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    img[opt + 16..opt + 20].copy_from_slice(&sec_rva.to_le_bytes());
    img[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    img[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
    img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
    img[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    let dd_base = opt + 112;
    if export_dir_rva != 0 {
        let dd = dd_base + IMAGE_DIRECTORY_ENTRY_EXPORT * 8;
        img[dd..dd + 4].copy_from_slice(&export_dir_rva.to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&export_dir_size.to_le_bytes());
    }
    if import_dir_rva != 0 {
        let dd = dd_base + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        img[dd..dd + 4].copy_from_slice(&import_dir_rva.to_le_bytes());
        img[dd + 4..dd + 8].copy_from_slice(&import_dir_size.to_le_bytes());
    }

    let sh = opt + 240;
    img[sh..sh + 6].copy_from_slice(b".rdata");
    img[sh + 8..sh + 12].copy_from_slice(&(raw_size as u32).to_le_bytes());
    img[sh + 12..sh + 16].copy_from_slice(&sec_rva.to_le_bytes());
    img[sh + 16..sh + 20].copy_from_slice(&(raw_size as u32).to_le_bytes());
    img[sh + 20..sh + 24].copy_from_slice(&(sec_file_off as u32).to_le_bytes());
    img[sh + 36..sh + 40]
        .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

    img[sec_file_off..sec_file_off + raw_size].copy_from_slice(&sec);
    img
}

nyxia_guest_fn! {
extern "win64" fn dummy_d3d12_create_device() -> i32 {
    0
}
}

#[test]
fn api_set_crt_d3d12_and_xgameruntime_imports_load_and_resolve_cleanly() {
    let pe_bytes = build_pe32_plus_with_imports_and_exports(
        false,
        &[
            (
                "API-MS-WIN-CORE-HEAP-L1-1-0.DLL",
                &[
                    TestImport::Name("GetProcessHeap"),
                    TestImport::Name("HeapAlloc"),
                    TestImport::Name("HeapReAlloc"),
                    TestImport::Name("HeapFree"),
                    TestImport::Name("HeapSize"),
                ],
            ),
            (
                "api-ms-win-core-synch-l1-2-0.dll",
                &[
                    TestImport::Name("InitializeCriticalSectionEx"),
                    TestImport::Name("InitializeCriticalSectionAndSpinCount"),
                    TestImport::Name("EnterCriticalSection"),
                    TestImport::Name("LeaveCriticalSection"),
                    TestImport::Name("DeleteCriticalSection"),
                ],
            ),
            (
                "api-ms-win-core-processthreads-l1-1-0.dll",
                &[
                    TestImport::Name("GetCurrentProcess"),
                    TestImport::Name("GetCurrentProcessId"),
                    TestImport::Name("GetCurrentThreadId"),
                    TestImport::Name("TerminateProcess"),
                    TestImport::Name("ExitProcess"),
                ],
            ),
            (
                "api-ms-win-core-rtlsupport-l1-1-0.dll",
                &[
                    TestImport::Name("RtlCaptureContext"),
                    TestImport::Name("RtlLookupFunctionEntry"),
                    TestImport::Name("RtlVirtualUnwind"),
                    TestImport::Name("RtlAddFunctionTable"),
                    TestImport::Name("RtlDeleteFunctionTable"),
                ],
            ),
            (
                "api-ms-win-core-libraryloader-l1-2-0.dll",
                &[TestImport::Name("GetModuleHandleExW")],
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                &[
                    TestImport::Name("_initterm"),
                    TestImport::Name("_initterm_e"),
                    TestImport::Name("_crt_atexit"),
                    TestImport::Name("_configure_narrow_argv"),
                    TestImport::Name("_configure_wide_argv"),
                    TestImport::Name("_initialize_narrow_environment"),
                    TestImport::Name("_initialize_wide_environment"),
                    TestImport::Name("__p___argc"),
                    TestImport::Name("__p___argv"),
                    TestImport::Name("__p___wargv"),
                    TestImport::Name("_set_app_type"),
                    TestImport::Name("_set_fmode"),
                ],
            ),
            (
                "api-ms-win-crt-heap-l1-1-0.dll",
                &[
                    TestImport::Name("malloc"),
                    TestImport::Name("calloc"),
                    TestImport::Name("realloc"),
                    TestImport::Name("free"),
                ],
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                &[
                    TestImport::Name("memcpy"),
                    TestImport::Name("memmove"),
                    TestImport::Name("memset"),
                    TestImport::Name("memcmp"),
                    TestImport::Name("strlen"),
                ],
            ),
            (
                "VCRUNTIME140.dll",
                &[TestImport::Name("__C_specific_handler")],
            ),
            ("d3d12.dll", &[TestImport::Name("D3D12CreateDevice")]),
            (
                "xgameruntime.dll",
                &[TestImport::Name("XGameRuntimeInitialize")],
            ),
        ],
        &[],
    );

    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);
    registry.register_fn(
        "d3d12",
        "D3D12CreateDevice",
        dummy_d3d12_create_device as *const () as usize,
    );

    let audit = audit_pe_imports_with_registry(&pe_bytes, &registry, Some("test.exe")).unwrap();
    assert_eq!(audit.missing_count, 0, "{}", audit.format_report());
    assert_eq!(audit.resolved_count, audit.total_imports);

    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let loaded = PeLoader::load_bytes(&pe_bytes, mem, &registry, LoadOptions::default()).unwrap();
    assert_eq!(loaded.resolved_imports(), audit.total_imports);
    assert_eq!(loaded.stubbed_imports(), 0);
}

#[test]
fn ordinal_imports_resolve_or_surface_cleanly_as_ordinal_hash_n() {
    let pe_bytes = build_pe32_plus_with_imports_and_exports(
        false,
        &[(
            "custom_ord.dll",
            &[TestImport::Ordinal(42), TestImport::Ordinal(99)],
        )],
        &[],
    );

    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);
    registry.register_ordinal("custom_ord", 42, 0x1234_5678);

    assert!(
        registry
            .resolve("custom_ord.dll", &ImportSymbol::Ordinal(42))
            .is_some()
    );
    assert!(
        registry
            .resolve("custom_ord.dll", &ImportSymbol::Ordinal(99))
            .is_none()
    );

    let audit = audit_pe_imports_with_registry(&pe_bytes, &registry, None).unwrap();
    assert_eq!(audit.resolved_count, 1);
    assert_eq!(audit.missing_count, 1);
    assert_eq!(audit.dlls[0].symbols[0].symbol, "Ordinal(#42)");
    assert_eq!(audit.dlls[0].symbols[1].symbol, "Ordinal(#99)");
    assert!(audit.format_report().contains("[MISSING] Ordinal(#99)"));

    // Default audit_pe_imports also works without panicking.
    let basic = audit_pe_imports(&pe_bytes).unwrap();
    assert_eq!(basic.missing_count, 2);
}

#[test]
fn audit_vfs_imports_recognizes_bundled_sibling_dll_exports_in_szvd() {
    let tmp = TempDir::new("szvd-audit");
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();

    let sibling_dll = build_pe32_plus_with_imports_and_exports(true, &[], &["SiblingInit"]);
    let game_exe = build_pe32_plus_with_imports_and_exports(
        false,
        &[
            (
                "api-ms-win-core-heap-l1-1-0.dll",
                &[TestImport::Name("GetProcessHeap")],
            ),
            (
                "sibling_mod.dll",
                &[
                    TestImport::Name("SiblingInit"),
                    TestImport::Name("SiblingMissing"),
                ],
            ),
        ],
        &[],
    );

    fs::write(src_dir.join("sibling_mod.dll"), sibling_dll).unwrap();
    fs::write(src_dir.join("game.exe"), game_exe).unwrap();

    let szvd_path = tmp.path().join("test_bundle.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let reader = SzvdReader::open(&szvd_path).unwrap();
    let mut registry = ExportRegistry::new();
    register_kernel_exports(&mut registry);

    let vfs_audit = audit_vfs_imports(&reader, &registry).unwrap();
    assert_eq!(vfs_audit.sibling_dlls.len(), 1);
    assert_eq!(vfs_audit.executables.len(), 1);
    let exe_audit = &vfs_audit.executables[0];
    assert_eq!(exe_audit.resolved_count, 2); // GetProcessHeap + SiblingInit
    assert_eq!(exe_audit.missing_count, 1); // SiblingMissing

    let sibling_group = &exe_audit.dlls[1];
    assert!(sibling_group.bundled_sibling);
    assert_eq!(
        sibling_group.symbols[0].status,
        SymbolAuditStatus::ResolvedSiblingDll {
            target_module: "sibling_mod".to_string()
        }
    );
    assert_eq!(sibling_group.symbols[1].status, SymbolAuditStatus::Missing);
}
