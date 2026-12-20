use nyxia_hle::nyxia_guest_fn;
#[cfg(target_arch = "x86_64")]
use nyxia_hle::nyxia_guest_fn_ptr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nyxia_hle::kernel::{
    ERROR_ALREADY_EXISTS, ERROR_INVALID_ADDRESS, ERROR_SUCCESS, FILE_BEGIN, FILE_CURRENT, FILE_END,
    GENERIC_READ, GENERIC_WRITE, MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_DECOMMIT,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE, OPEN_ALWAYS, OPEN_EXISTING,
    PAGE_EXECUTE_READ, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, TRUNCATE_EXISTING,
    WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT, get_last_error,
};
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_SECURITY, IMAGE_DIRECTORY_ENTRY_TLS,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR32_MAGIC, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, ImportSymbol,
};
use nyxia_hle::{
    ExportRegistry, HleError, INVALID_HANDLE_VALUE, KernelContext, LoadOptions, PeImage, PeLoader,
    translate_guest_path,
};
use nyxia_os::{ThreadConfig, default_clock, default_memory, default_thread};
use nyxia_vfs::LooseDirVfs;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-test-{prefix}-{}-{id}",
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

/// Build a minimal valid PE32+ image header buffer (0x400 bytes) with 1 `.data` section at RVA 0x1000.
fn build_minimal_pe32_plus() -> Vec<u8> {
    let mut img = vec![0u8; 0x400];
    // DOS header
    img[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
    img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    // PE signature
    img[0x80..0x84].copy_from_slice(b"PE\0\0");
    // COFF header (0x84..0x98)
    let coff = 0x84;
    img[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    img[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
    img[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
    img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // Characteristics
    // Optional header PE32+ (0x98..0x188)
    let opt = 0x98;
    img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    img[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    img[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes()); // ImageBase
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    img[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    img[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    img[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem = CONSOLE
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // Section header 0 at 0x188
    let sec = opt + 240;
    img[sec..sec + 5].copy_from_slice(b".data");
    img[sec + 8..sec + 12].copy_from_slice(&0x200u32.to_le_bytes()); // VirtualSize
    img[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    img[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfRawData
    img[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
    img[sec + 36..sec + 40]
        .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());
    img
}

#[test]
fn pe_parser_rejects_adversarial_inputs_without_panicking() {
    // 1. Truncated below DOS header
    assert!(matches!(PeImage::parse(&[]), Err(HleError::InvalidPe(_))));
    assert!(matches!(
        PeImage::parse(&[0u8; 63]),
        Err(HleError::InvalidPe(_))
    ));

    // 2. Bad DOS signature
    let mut bad_dos = build_minimal_pe32_plus();
    bad_dos[0] = 0;
    assert!(matches!(
        PeImage::parse(&bad_dos),
        Err(HleError::InvalidPe(_))
    ));

    // 3. e_lfanew overlapping DOS header
    let mut bad_lfanew = build_minimal_pe32_plus();
    bad_lfanew[0x3C..0x40].copy_from_slice(&16u32.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&bad_lfanew),
        Err(HleError::BoundsViolation(_))
    ));

    // 4. e_lfanew past EOF
    let mut oob_lfanew = build_minimal_pe32_plus();
    oob_lfanew[0x3C..0x40].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&oob_lfanew),
        Err(HleError::BoundsViolation(_))
    ));

    // 5. Bad PE signature
    let mut bad_pe_sig = build_minimal_pe32_plus();
    bad_pe_sig[0x80..0x84].copy_from_slice(b"NOPE");
    assert!(matches!(
        PeImage::parse(&bad_pe_sig),
        Err(HleError::InvalidPe(_))
    ));

    // 6. Non-AMD64 machine (x86 0x014C)
    let mut bad_mach = build_minimal_pe32_plus();
    bad_mach[0x84..0x86].copy_from_slice(&0x014Cu16.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&bad_mach),
        Err(HleError::UnsupportedMachine(0x014C))
    ));

    // 7. 32-bit PE32 optional magic (0x010B)
    let mut pe32 = build_minimal_pe32_plus();
    pe32[0x98..0x9A].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR32_MAGIC.to_le_bytes());
    assert!(matches!(PeImage::parse(&pe32), Err(HleError::InvalidPe(_))));

    // 8. Integer overflow in NumberOfRvaAndSizes
    let mut dir_overflow = build_minimal_pe32_plus();
    dir_overflow[0x98 + 108..0x98 + 112].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&dir_overflow),
        Err(HleError::BoundsViolation(_))
    ));

    // 9. OOB section VirtualAddress + VirtualSize > SizeOfImage
    let mut sec_oob = build_minimal_pe32_plus();
    let sec = 0x98 + 240;
    sec_oob[sec + 8..sec + 12].copy_from_slice(&0x5000u32.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&sec_oob),
        Err(HleError::BoundsViolation(_))
    ));

    // 10. OOB section raw file offset
    let mut raw_oob = build_minimal_pe32_plus();
    raw_oob[sec + 20..sec + 24].copy_from_slice(&0x9000u32.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&raw_oob),
        Err(HleError::BoundsViolation(_))
    ));

    // 11. Truncated relocation directory block
    let mut bad_reloc = build_minimal_pe32_plus();
    let reloc_dir = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;
    bad_reloc[reloc_dir..reloc_dir + 4].copy_from_slice(&0x1000u32.to_le_bytes());
    bad_reloc[reloc_dir + 4..reloc_dir + 8].copy_from_slice(&4u32.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&bad_reloc),
        Err(HleError::RelocationOutOfBounds(_))
    ));
}

#[test]
fn pe_parser_reads_exports_tls_and_exception_directories() {
    let mut img = build_minimal_pe32_plus();
    // Place Export dir at 0x1000 (file 0x200), TLS dir at 0x10A0 (file 0x2A0), PDATA at 0x10D0 (file 0x2D0).
    let opt = 0x98;
    let exp_dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_EXPORT * 8;
    img[exp_dd..exp_dd + 4].copy_from_slice(&0x1000u32.to_le_bytes());
    img[exp_dd + 4..exp_dd + 8].copy_from_slice(&0x90u32.to_le_bytes());

    let pdata_dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8;
    img[pdata_dd..pdata_dd + 4].copy_from_slice(&0x10D0u32.to_le_bytes());
    img[pdata_dd + 4..pdata_dd + 8].copy_from_slice(&12u32.to_le_bytes());

    let tls_dd = opt + 112 + IMAGE_DIRECTORY_ENTRY_TLS * 8;
    img[tls_dd..tls_dd + 4].copy_from_slice(&0x10A0u32.to_le_bytes());
    img[tls_dd + 4..tls_dd + 8].copy_from_slice(&40u32.to_le_bytes());

    // Populate IMAGE_EXPORT_DIRECTORY at file 0x200 (RVA 0x1000):
    // Name @ RVA 0x1070, Base=1, NumFuncs=1, NumNames=1, Funcs @ 0x1028, Names @ 0x102C, Ords @ 0x1030
    let f = 0x200;
    img[f + 12..f + 16].copy_from_slice(&0x1070u32.to_le_bytes());
    img[f + 16..f + 20].copy_from_slice(&1u32.to_le_bytes());
    img[f + 20..f + 24].copy_from_slice(&1u32.to_le_bytes());
    img[f + 24..f + 28].copy_from_slice(&1u32.to_le_bytes());
    img[f + 28..f + 32].copy_from_slice(&0x1028u32.to_le_bytes());
    img[f + 32..f + 36].copy_from_slice(&0x102Cu32.to_le_bytes());
    img[f + 36..f + 40].copy_from_slice(&0x1030u32.to_le_bytes());

    img[f + 0x28..f + 0x2C].copy_from_slice(&0x1100u32.to_le_bytes()); // func RVA
    img[f + 0x2C..f + 0x30].copy_from_slice(&0x107Cu32.to_le_bytes()); // sym name RVA
    img[f + 0x30..f + 0x32].copy_from_slice(&0u16.to_le_bytes()); // ord index 0
    img[f + 0x70..f + 0x7A].copy_from_slice(b"test.dll\0\0");
    img[f + 0x7C..f + 0x85].copy_from_slice(b"EntryFn\0\0");

    // Populate IMAGE_TLS_DIRECTORY64 at file 0x2A0 (RVA 0x10A0)
    let tls_off = 0x2A0;
    img[tls_off..tls_off + 8].copy_from_slice(&0x1_4000_2000u64.to_le_bytes());
    img[tls_off + 32..tls_off + 36].copy_from_slice(&64u32.to_le_bytes());

    let parsed = PeImage::parse(&img).unwrap();
    let exp = parsed.exports.unwrap();
    assert_eq!(exp.dll_name, "test.dll");
    assert_eq!(exp.symbols.len(), 1);
    assert_eq!(exp.symbols[0].name.as_deref(), Some("EntryFn"));
    assert_eq!(exp.symbols[0].ordinal, 1);
    assert_eq!(exp.symbols[0].rva, 0x1100);
    assert_eq!(parsed.exception_directory.unwrap().virtual_address, 0x10D0);
    assert_eq!(parsed.tls.unwrap().size_of_zero_fill, 64);

    // Certificate Table (index 4) is a file offset (can exceed SizeOfImage when in overlay).
    let mut signed = build_minimal_pe32_plus();
    signed.resize(0x2800, 0xCC);
    let sec_dd = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_SECURITY * 8;
    signed[sec_dd..sec_dd + 4].copy_from_slice(&0x2400u32.to_le_bytes());
    signed[sec_dd + 4..sec_dd + 8].copy_from_slice(&0x0400u32.to_le_bytes());
    let signed_pe = PeImage::parse(&signed).unwrap();
    assert_eq!(
        signed_pe
            .data_directory(IMAGE_DIRECTORY_ENTRY_SECURITY)
            .unwrap()
            .virtual_address,
        0x2400
    );

    // Out-of-file Certificate Table still fails cleanly with BoundsViolation.
    signed[sec_dd + 4..sec_dd + 8].copy_from_slice(&0x0500u32.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&signed),
        Err(HleError::BoundsViolation(_))
    ));
}

#[test]
fn export_registry_normalizes_and_aliases_modules_and_loader_refuses_missing() {
    let mut reg = ExportRegistry::new();
    reg.register_fn("KERNELBASE.DLL", "CreateFileA", 0xDEAD_BEEF);
    reg.register_ordinal("user32.dll", 7, 0xCAFE_BABE);

    let sym = ImportSymbol::Name {
        hint: 0,
        name: "CreateFileA".into(),
    };
    assert_eq!(reg.resolve("kernelbase", &sym), Some(0xDEAD_BEEF));
    assert_eq!(reg.resolve("KERNEL32.DLL", &sym), Some(0xDEAD_BEEF));
    assert_eq!(
        reg.resolve("api-ms-win-core-file-l1-2-0.dll", &sym),
        Some(0xDEAD_BEEF)
    );
    assert_eq!(
        reg.resolve("USER32", &ImportSymbol::Ordinal(7)),
        Some(0xCAFE_BABE)
    );

    // Build an image with an unresolved import and verify loader refuses unless allow_stub_missing.
    let mut img = build_minimal_pe32_plus();
    let imp_dd = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    img[imp_dd..imp_dd + 4].copy_from_slice(&0x1000u32.to_le_bytes());
    img[imp_dd + 4..imp_dd + 8].copy_from_slice(&40u32.to_le_bytes());

    let f = 0x200;
    // Descriptor: OFT=0x1028, Name=0x1050, FirstThunk=0x1038
    img[f..f + 4].copy_from_slice(&0x1028u32.to_le_bytes());
    img[f + 12..f + 16].copy_from_slice(&0x1050u32.to_le_bytes());
    img[f + 16..f + 20].copy_from_slice(&0x1038u32.to_le_bytes());
    // INT[0] -> 0x1060
    img[f + 0x28..f + 0x30].copy_from_slice(&0x1060u64.to_le_bytes());
    img[f + 0x50..f + 0x5D].copy_from_slice(b"unknown.dll\0\0");
    // Hint(0) + "MissingApi\0"
    img[f + 0x62..f + 0x6D].copy_from_slice(b"MissingApi\0");

    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let err =
        PeLoader::load_bytes(&img, Arc::clone(&mem), &reg, LoadOptions::default()).unwrap_err();
    assert!(matches!(
        err,
        HleError::UnresolvedImport { ref module, ref symbol }
            if module == "unknown.dll" && symbol == "MissingApi"
    ));

    // With `allow_stub_missing: true`, loader succeeds only if reloc isn't needed or present:
    // here image gets rebased without `.reloc`, so verify RelocationOutOfBounds triggers!
    let reloc_err = PeLoader::load_bytes(
        &img,
        Arc::clone(&mem),
        &reg,
        LoadOptions {
            force_rebase: true,
            allow_stub_missing: true,
            ..LoadOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(reloc_err, HleError::RelocationOutOfBounds(_)));
}

#[test]
fn guest_path_translation_and_kernel_vfs_memory_sync_hle() {
    assert_eq!(
        translate_guest_path(r"D:\data\hello.bin").unwrap(),
        "data/hello.bin"
    );
    assert_eq!(
        translate_guest_path("G:/data/hello.bin").unwrap(),
        "data/hello.bin"
    );
    assert_eq!(
        translate_guest_path(r"\\?\D:\Assets\shader.spv").unwrap(),
        "Assets/shader.spv"
    );
    assert_eq!(
        translate_guest_path(r"data\hello.bin").unwrap(),
        "data/hello.bin"
    );
    assert!(translate_guest_path(r"D:\..\secret.bin").is_err());
    assert!(translate_guest_path(r"\\server\share\file.bin").is_err());
    assert!(translate_guest_path("").is_err());

    let tmp = TempDir::new("kernel");
    fs::create_dir_all(tmp.path().join("data")).unwrap();
    fs::write(tmp.path().join("data/hello.bin"), b"0123456789ABCDEF").unwrap();

    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);

    // Reject write-mode CreateFile
    assert_eq!(
        ctx.create_file(r"D:\data\hello.bin", GENERIC_WRITE, TRUNCATE_EXISTING),
        INVALID_HANDLE_VALUE
    );

    // Open read-only, query size, read, seek, and close
    let h = ctx.create_file(r"D:\data\hello.bin", GENERIC_READ, OPEN_EXISTING);
    assert_ne!(h, INVALID_HANDLE_VALUE);
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    assert_eq!(ctx.get_file_size_ex(h).unwrap(), 16);

    // OPEN_ALWAYS on an existing VFS file succeeds with ERROR_ALREADY_EXISTS.
    let h_always = ctx.create_file(r"D:\data\hello.bin", GENERIC_READ, OPEN_ALWAYS);
    assert_ne!(h_always, INVALID_HANDLE_VALUE);
    assert_eq!(get_last_error(), ERROR_ALREADY_EXISTS);
    ctx.close_handle(h_always).unwrap();

    let mut buf = [0u8; 6];
    assert_eq!(ctx.read_file(h, &mut buf).unwrap(), 6);
    assert_eq!(&buf, b"012345");

    assert_eq!(ctx.set_file_pointer_ex(h, 4, FILE_CURRENT).unwrap(), 10);
    assert_eq!(ctx.read_file(h, &mut buf).unwrap(), 6);
    assert_eq!(&buf, b"ABCDEF");

    assert_eq!(ctx.set_file_pointer_ex(h, -4, FILE_END).unwrap(), 12);
    assert_eq!(ctx.set_file_pointer_ex(h, 0, FILE_BEGIN).unwrap(), 0);
    assert!(ctx.set_file_pointer_ex(h, -1, FILE_BEGIN).is_err());

    ctx.close_handle(h).unwrap();
    assert!(matches!(
        ctx.close_handle(h),
        Err(HleError::InvalidHandle(_))
    ));
    assert!(matches!(
        ctx.read_file(h, &mut buf),
        Err(HleError::InvalidHandle(_))
    ));

    // VirtualAlloc / VirtualProtect / VirtualFree
    let addr = ctx.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(addr, 0);
    assert_eq!(ctx.allocation_count(), 1);
    // SAFETY: `addr` was allocated as 8192 bytes of PAGE_READWRITE memory.
    unsafe {
        std::ptr::write_bytes(addr as *mut u8, 0x5A, 4096);
        assert_eq!(*(addr as *const u8), 0x5A);
    }
    let old = ctx.virtual_protect(addr, 4096, PAGE_READONLY).unwrap();
    assert_eq!(old, PAGE_READWRITE);
    let old2 = ctx.virtual_protect(addr, 4096, PAGE_EXECUTE_READ).unwrap();
    assert_eq!(old2, PAGE_READONLY);
    assert!(ctx.virtual_free(addr, 4096, MEM_DECOMMIT));
    assert!(ctx.virtual_free(addr, 0, MEM_RELEASE));
    assert_eq!(ctx.allocation_count(), 0);

    // CreateEvent / SetEvent / WaitForSingleObject across threads
    let ev = ctx.create_event(false, false);
    assert_eq!(ctx.wait_for_single_object(ev, 5), WAIT_TIMEOUT);
    assert_eq!(
        ctx.wait_for_single_object(INVALID_HANDLE_VALUE, 0),
        WAIT_FAILED
    );

    let ctx_worker = Arc::clone(&ctx);
    let threads = default_thread();
    let t = threads
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                std::thread::sleep(std::time::Duration::from_millis(15));
                ctx_worker.set_event(ev).unwrap();
            }),
        )
        .unwrap();
    assert_eq!(ctx.wait_for_single_object(ev, 2000), WAIT_OBJECT_0);
    t.join().unwrap();
    assert_eq!(ctx.wait_for_single_object(ev, 0), WAIT_TIMEOUT);
    ctx.close_handle(ev).unwrap();
}

#[test]
fn virtual_allocation_query_reports_full_geometry() {
    let tmp = TempDir::new("alloc-query");
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);

    let addr = ctx.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(addr, 0);

    let info = ctx
        .query_virtual_allocation(addr)
        .expect("committed allocation base must be tracked");
    assert_eq!(info.allocation_base, addr);
    assert_eq!(info.allocation_size, 64 * 1024);
    assert_eq!(info.region_base, addr);
    assert_eq!(info.region_size, 8192);
    assert!(info.committed);
    assert_eq!(info.protection, PAGE_READWRITE);

    let interior = ctx
        .query_virtual_allocation(addr + 4096)
        .expect("interior page belongs to the same allocation");
    assert_eq!(interior.allocation_base, addr);
    assert_eq!(interior.allocation_size, 64 * 1024);
    assert_eq!(interior.region_base, addr);
    assert_eq!(interior.region_size, 8192);
    assert!(interior.committed);
    assert_eq!(interior.protection, PAGE_READWRITE);

    let reserved_tail = ctx
        .query_virtual_allocation(addr + 8192)
        .expect("reserved tail page is tracked");
    assert_eq!(reserved_tail.allocation_base, addr);
    assert_eq!(reserved_tail.allocation_size, 64 * 1024);
    assert_eq!(reserved_tail.region_base, addr + 8192);
    assert_eq!(reserved_tail.region_size, 64 * 1024 - 8192);
    assert!(!reserved_tail.committed);
    assert_eq!(reserved_tail.protection, PAGE_NOACCESS);

    assert!(ctx.query_virtual_allocation(0).is_none());
    assert!(ctx.query_virtual_allocation(usize::MAX).is_none());

    // `query_virtual_region` still reports only the contiguous committed run.
    assert_eq!(
        ctx.query_virtual_region(addr),
        Some((addr, addr, 8192, true, PAGE_READWRITE))
    );

    assert!(ctx.virtual_free(addr, 0, MEM_RELEASE));
    assert!(ctx.query_virtual_allocation(addr).is_none());
    assert!(ctx.query_virtual_region(addr).is_none());

    // A fully committed 64 KiB allocation reports its whole region as one run.
    let full = ctx.virtual_alloc(0, 64 * 1024, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(full, 0);
    let full_info = ctx
        .query_virtual_allocation(full)
        .expect("full allocation must be tracked");
    assert_eq!(full_info.allocation_base, full);
    assert_eq!(full_info.allocation_size, 64 * 1024);
    assert_eq!(full_info.region_base, full);
    assert_eq!(full_info.region_size, 64 * 1024);
    assert!(full_info.committed);
    assert_eq!(full_info.protection, PAGE_READWRITE);
    assert!(ctx.virtual_free(full, 0, MEM_RELEASE));
}

#[test]
fn win64_abi_thunks_cover_utf16_files_memory_clock_and_events() {
    use nyxia_hle::kernel::abi;

    let tmp = TempDir::new("abi");
    fs::create_dir_all(tmp.path().join("sub")).unwrap();
    fs::write(tmp.path().join("sub/data.bin"), b"HELLO_WORLD!").unwrap();

    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);

    let utf16_path: Vec<u16> = "G:\\sub\\data.bin\0".encode_utf16().collect();
    // SAFETY: `utf16_path` is NUL-terminated UTF-16.
    let fh = unsafe {
        abi::win64_create_file_w(utf16_path.as_ptr(), GENERIC_READ, 1, 0, OPEN_EXISTING, 0, 0)
    };
    assert_ne!(fh, INVALID_HANDLE_VALUE);

    let mut fsize = 0i64;
    // SAFETY: `fsize` is valid writable `i64`.
    assert_eq!(unsafe { abi::win64_get_file_size_ex(fh, &mut fsize) }, 1);
    assert_eq!(fsize, 12);

    let mut new_pos = 0i64;
    // SAFETY: `new_pos` is valid writable `i64`.
    assert_eq!(
        unsafe { abi::win64_set_file_pointer_ex(fh, 6, &mut new_pos, FILE_BEGIN) },
        1
    );
    assert_eq!(new_pos, 6);

    let mut buf = [0u8; 6];
    let mut read_n = 0u32;
    // SAFETY: `buf` and `read_n` are valid writable buffers.
    assert_eq!(
        unsafe { abi::win64_read_file(fh, buf.as_mut_ptr(), 6, &mut read_n, 0) },
        1
    );
    assert_eq!(read_n, 6);
    assert_eq!(&buf, b"WORLD!");
    assert_eq!(abi::win64_close_handle(fh), 1);

    let va = abi::win64_virtual_alloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(va, 0);
    let mut old = 0u32;
    // SAFETY: `old` is valid writable `u32`.
    assert_eq!(
        unsafe { abi::win64_virtual_protect(va, 4096, PAGE_READONLY, &mut old) },
        1
    );
    assert_eq!(old, PAGE_READWRITE);
    assert_eq!(abi::win64_virtual_free(va, 0, MEM_RELEASE), 1);

    let mut freq = 0i64;
    let mut cnt = 0i64;
    // SAFETY: `freq` and `cnt` are valid writable `i64`.
    assert_eq!(
        unsafe { abi::win64_query_performance_frequency(&mut freq) },
        1
    );
    assert!(freq > 0);
    assert_eq!(unsafe { abi::win64_query_performance_counter(&mut cnt) }, 1);
    abi::win64_sleep(1);

    let ev = abi::win64_create_event_a(0, 1, 0, std::ptr::null());
    assert_ne!(ev, 0);
    assert_eq!(abi::win64_set_event(ev), 1);
    assert_eq!(abi::win64_wait_for_single_object(ev, 0), WAIT_OBJECT_0);
    assert_eq!(abi::win64_reset_event(ev), 1);
    assert_eq!(abi::win64_wait_for_single_object(ev, 0), WAIT_TIMEOUT);
    assert_eq!(abi::win64_close_handle(ev), 1);

    abi::win64_set_last_error(42);
    assert_eq!(abi::win64_get_last_error(), 42);
}

#[test]
fn heap_hle_alloc_zero_realloc_free_and_safety_guards() {
    use nyxia_hle::HEAP_ZERO_MEMORY;
    use nyxia_hle::kernel::abi;

    let tmp = TempDir::new("heap");
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);

    let proc_heap = abi::win64_get_process_heap();
    assert_ne!(proc_heap, 0);
    // Cannot destroy process heap.
    assert_eq!(abi::win64_heap_destroy(proc_heap), 0);

    let p = abi::win64_heap_alloc(proc_heap, HEAP_ZERO_MEMORY, 64);
    assert_ne!(p, 0);
    assert_eq!(p % 16, 0);
    assert_eq!(abi::win64_heap_size(proc_heap, 0, p), 64);
    // SAFETY: `p` is a valid 64-byte zeroed allocation.
    unsafe {
        let slice = std::slice::from_raw_parts_mut(p as *mut u8, 64);
        assert!(slice.iter().all(|&b| b == 0));
        slice[0] = 0xAA;
        slice[63] = 0xBB;
    }

    let p2 = abi::win64_heap_realloc(proc_heap, HEAP_ZERO_MEMORY, p, 128);
    assert_ne!(p2, 0);
    assert_eq!(p2 % 16, 0);
    assert_eq!(abi::win64_heap_size(proc_heap, 0, p2), 128);
    // SAFETY: `p2` is a valid 128-byte allocation preserving first 64 bytes and zeroing tail.
    unsafe {
        let slice = std::slice::from_raw_parts(p2 as *const u8, 128);
        assert_eq!(slice[0], 0xAA);
        assert_eq!(slice[63], 0xBB);
        assert!(slice[64..128].iter().all(|&b| b == 0));
    }

    assert_eq!(abi::win64_heap_free(proc_heap, 0, p2), 1);
    // Double free refused.
    assert_eq!(abi::win64_heap_free(proc_heap, 0, p2), 0);
    // NULL free is a no-op returning 1.
    assert_eq!(abi::win64_heap_free(proc_heap, 0, 0), 1);

    let priv_heap = abi::win64_heap_create(0, 0, 0);
    assert_ne!(priv_heap, 0);
    let p3 = abi::win64_heap_alloc(priv_heap, 0, 32);
    assert_ne!(p3, 0);
    assert_eq!(abi::win64_heap_destroy(priv_heap), 1);
    assert_eq!(ctx.heap().total_allocations(), 0);
}

#[test]
fn tls_manager_alloc_exhaustion_per_thread_isolation_and_generation_reuse() {
    use nyxia_hle::{TLS_OUT_OF_INDEXES, TlsManager};

    let mgr = Arc::new(TlsManager::new(2));
    let s0 = mgr.alloc();
    let s1 = mgr.alloc();
    assert_eq!(s0, 0);
    assert_eq!(s1, 1);
    assert_eq!(mgr.alloc(), TLS_OUT_OF_INDEXES);

    assert!(mgr.set_value(s0, 0x1234_5678));
    assert_eq!(mgr.get_value(s0), Ok(0x1234_5678));

    let mgr_w = Arc::clone(&mgr);
    let th = default_thread()
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                // Separate thread starts with 0.
                assert_eq!(mgr_w.get_value(s0), Ok(0));
                assert!(mgr_w.set_value(s0, 0xCAFE_BABE));
                assert_eq!(mgr_w.get_value(s0), Ok(0xCAFE_BABE));
            }),
        )
        .unwrap();
    th.join().unwrap();
    // Main thread unaffected.
    assert_eq!(mgr.get_value(s0), Ok(0x1234_5678));

    // Free and re-allocating resets value to 0 via generation bump.
    assert!(mgr.free(s0));
    assert!(!mgr.free(s0));
    let s0_reused = mgr.alloc();
    assert_eq!(s0_reused, 0);
    assert_eq!(mgr.get_value(s0_reused), Ok(0));
}

#[test]
fn sync_hle_cs_srw_condvar_semaphore_mutex_and_wait_on_address() {
    use nyxia_hle::kernel::abi;

    let tmp = TempDir::new("sync");
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);

    // CriticalSection + ConditionVariableCS
    let cs_storage = Box::into_raw(Box::new([0u64; 5])) as usize;
    let cv_storage = Box::into_raw(Box::new(0u64)) as usize;
    abi::win64_initialize_critical_section(cs_storage);
    abi::win64_initialize_condition_variable(cv_storage);

    abi::win64_enter_critical_section(cs_storage);
    assert_eq!(abi::win64_try_enter_critical_section(cs_storage), 1);
    abi::win64_leave_critical_section(cs_storage);

    let ctx_w = Arc::clone(&ctx);
    let t = default_thread()
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                let _g = KernelContext::enter(&ctx_w);
                std::thread::sleep(std::time::Duration::from_millis(15));
                abi::win64_enter_critical_section(cs_storage);
                abi::win64_wake_condition_variable(cv_storage);
                abi::win64_leave_critical_section(cs_storage);
            }),
        )
        .unwrap();
    assert_eq!(
        abi::win64_sleep_condition_variable_cs(cv_storage, cs_storage, 2000),
        1
    );
    abi::win64_leave_critical_section(cs_storage);
    t.join().unwrap();
    abi::win64_delete_critical_section(cs_storage);
    // SAFETY: reclaimed once worker exited.
    unsafe {
        drop(Box::from_raw(cs_storage as *mut [u64; 5]));
        drop(Box::from_raw(cv_storage as *mut u64));
    }

    // SRWLock shared/exclusive
    let srw_storage = 0xDEAD_0001usize;
    abi::win64_initialize_srw_lock(srw_storage);
    assert_eq!(abi::win64_try_acquire_srw_lock_shared(srw_storage), 1);
    assert_eq!(abi::win64_try_acquire_srw_lock_shared(srw_storage), 1);
    assert_eq!(abi::win64_try_acquire_srw_lock_exclusive(srw_storage), 0);
    abi::win64_release_srw_lock_shared(srw_storage);
    abi::win64_release_srw_lock_shared(srw_storage);
    assert_eq!(abi::win64_try_acquire_srw_lock_exclusive(srw_storage), 1);
    abi::win64_release_srw_lock_exclusive(srw_storage);

    // Semaphore & Mutex handles
    let sem = abi::win64_create_semaphore_a(0, 1, 2, std::ptr::null());
    assert_ne!(sem, 0);
    assert_eq!(abi::win64_wait_for_single_object(sem, 0), WAIT_OBJECT_0);
    assert_eq!(abi::win64_wait_for_single_object(sem, 0), WAIT_TIMEOUT);
    let mut prev = -1i32;
    assert_eq!(
        unsafe { abi::win64_release_semaphore(sem, 1, &mut prev) },
        1
    );
    assert_eq!(prev, 0);
    assert_eq!(abi::win64_close_handle(sem), 1);

    let mtx = abi::win64_create_mutex_a(0, 1, std::ptr::null());
    assert_ne!(mtx, 0);
    assert_eq!(abi::win64_release_mutex(mtx), 1);
    assert_eq!(abi::win64_close_handle(mtx), 1);

    // WaitOnAddress / WakeByAddressSingle
    let target = Arc::new(std::sync::atomic::AtomicU32::new(10));
    let target_w = Arc::clone(&target);
    let ctx_w2 = Arc::clone(&ctx);
    let t2 = default_thread()
        .spawn(
            ThreadConfig::default(),
            Box::new(move || {
                let _g = KernelContext::enter(&ctx_w2);
                std::thread::sleep(std::time::Duration::from_millis(15));
                target_w.store(20, std::sync::atomic::Ordering::SeqCst);
                abi::win64_wake_by_address_single(Arc::as_ptr(&target_w) as usize);
            }),
        )
        .unwrap();
    let cmp = 10u32;
    let woken = unsafe {
        abi::win64_wait_on_address(
            Arc::as_ptr(&target).cast::<u8>(),
            (&raw const cmp).cast::<u8>(),
            4,
            2000,
        )
    };
    assert_eq!(woken, 1);
    t2.join().unwrap();
}

#[cfg(target_arch = "x86_64")]
#[test]
fn threading_hle_create_suspended_resume_exit_code_and_wait_multiple() {
    use nyxia_hle::kernel::{CREATE_SUSPENDED, STILL_ACTIVE, abi};

    nyxia_guest_fn! {
    extern "win64" fn worker_entry(param: usize) -> u32 {
            // Verify KernelContext was propagated automatically into this thread!
            assert!(KernelContext::current().is_some());
            assert_ne!(abi::win64_get_current_thread_id(), 0);
            assert_eq!(abi::win64_get_current_process_id(), std::process::id());
            let ev = param as u64;
            assert_eq!(abi::win64_set_event(ev), 1);
            0x1337
        }
    }

    let tmp = TempDir::new("threads");
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);

    let ev = abi::win64_create_event_a(0, 1, 0, std::ptr::null());
    let mut tid = 0u32;
    let th = unsafe {
        abi::win64_create_thread(
            0,
            0,
            worker_entry as *const () as usize,
            ev as usize,
            CREATE_SUSPENDED,
            &mut tid,
        )
    };
    assert_ne!(th, 0);
    assert_ne!(tid, 0);

    let mut code = 0u32;
    assert_eq!(unsafe { abi::win64_get_exit_code_thread(th, &mut code) }, 1);
    assert_eq!(code, STILL_ACTIVE);
    assert_eq!(abi::win64_wait_for_single_object(ev, 5), WAIT_TIMEOUT);

    // Resume and wait for BOTH event and thread via WaitForMultipleObjects.
    assert_eq!(abi::win64_resume_thread(th), 1);
    let handles = [ev, th];
    assert_eq!(
        unsafe { abi::win64_wait_for_multiple_objects(2, handles.as_ptr(), 1, 2000) },
        WAIT_OBJECT_0
    );
    assert_eq!(unsafe { abi::win64_get_exit_code_thread(th, &mut code) }, 1);
    assert_eq!(code, 0x1337);

    assert_eq!(abi::win64_close_handle(th), 1);
    assert_eq!(abi::win64_close_handle(ev), 1);
}

#[test]
fn xinput_hle_get_state_and_capabilities() {
    use nyxia_hle::kernel::{ERROR_DEVICE_NOT_CONNECTED, abi};
    use nyxia_hle::{XInputCapabilities, XInputState};
    use nyxia_os::GamepadState;

    let tmp = TempDir::new("xinput");
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);
    let _guard = KernelContext::enter(&ctx);

    let mut state = XInputState::default();
    assert_eq!(
        unsafe { abi::win64_xinput_get_state(0, &mut state) },
        ERROR_DEVICE_NOT_CONNECTED
    );

    ctx.input()
        .set_gamepad_state(
            0,
            GamepadState {
                connected: true,
                packet_number: 0,
                buttons: 0x4000,
                left_trigger: 77,
                right_trigger: 200,
                thumb_lx: -5000,
                thumb_ly: 12000,
                thumb_rx: 300,
                thumb_ry: -400,
            },
        )
        .unwrap();

    assert_eq!(
        unsafe { abi::win64_xinput_get_state(0, &mut state) },
        ERROR_SUCCESS
    );
    assert_eq!(state.dw_packet_number, 1);
    assert_eq!(state.gamepad.w_buttons, 0x4000);
    assert_eq!(state.gamepad.b_left_trigger, 77);
    assert_eq!(state.gamepad.b_right_trigger, 200);
    assert_eq!(state.gamepad.s_thumb_lx, -5000);
    assert_eq!(state.gamepad.s_thumb_ly, 12000);

    let mut caps = XInputCapabilities::default();
    assert_eq!(
        unsafe { abi::win64_xinput_get_capabilities(0, 0, &mut caps) },
        ERROR_SUCCESS
    );
    assert_eq!(caps.dev_type, 0x01);
    assert_eq!(caps.sub_type, 0x01);
}

#[test]
fn crt_kernel32_and_virtual_user32_hle_work_end_to_end() {
    use nyxia_hle::kernel::{abi, register_kernel_exports};
    use nyxia_hle::user32::{
        MSG, PM_REMOVE, RECT, WM_QUIT, WNDCLASSEXW, WS_OVERLAPPEDWINDOW, win64_adjust_window_rect,
        win64_create_window_ex_w, win64_def_window_proc_w, win64_destroy_window,
        win64_dispatch_message_w, win64_get_client_rect, win64_get_message_w, win64_peek_message_w,
        win64_post_quit_message, win64_register_class_ex_w, win64_show_window,
        win64_translate_message, win64_update_window,
    };

    // Verify all new kernel32 + user32 exports are registered
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    for sym in [
        "GetCommandLineA",
        "GetCommandLineW",
        "GetEnvironmentStringsW",
        "FreeEnvironmentStringsW",
        "GetStdHandle",
        "GetFileType",
        "WriteFile",
        "WriteConsoleA",
        "WriteConsoleW",
        "ExitProcess",
        "GetModuleFileNameA",
        "GetModuleFileNameW",
        "GetStartupInfoW",
        "GetSystemTimeAsFileTime",
        "IsProcessorFeaturePresent",
        "IsDebuggerPresent",
        "SetUnhandledExceptionFilter",
        "UnhandledExceptionFilter",
        "EncodePointer",
        "DecodePointer",
        "FlsAlloc",
        "FlsFree",
        "FlsGetValue",
        "FlsSetValue",
        "InitializeSListHead",
        "GetACP",
        "GetCPInfo",
        "MultiByteToWideChar",
        "WideCharToMultiByte",
        "OutputDebugStringA",
        "OutputDebugStringW",
    ] {
        assert!(
            reg.resolve(
                "kernel32.dll",
                &ImportSymbol::Name {
                    hint: 0,
                    name: sym.to_string()
                }
            )
            .is_some(),
            "missing kernel32 export {sym}"
        );
    }
    for sym in [
        "RegisterClassExW",
        "CreateWindowExW",
        "DestroyWindow",
        "ShowWindow",
        "UpdateWindow",
        "PeekMessageW",
        "GetMessageW",
        "TranslateMessage",
        "DispatchMessageW",
        "DefWindowProcW",
        "GetClientRect",
        "AdjustWindowRect",
        "PostQuitMessage",
    ] {
        assert!(
            reg.resolve(
                "user32.dll",
                &ImportSymbol::Name {
                    hint: 0,
                    name: sym.to_string()
                }
            )
            .is_some(),
            "missing user32 export {sym}"
        );
    }

    let tmp = TempDir::new("crt-user32");
    let vfs = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    // Command line, env, module filename, startup info, filetime, pointer encoding
    assert!(!abi::win64_get_command_line_a().is_null());
    assert!(!abi::win64_get_command_line_w().is_null());
    let env_w = abi::win64_get_environment_strings_w();
    assert!(!env_w.is_null());
    assert_eq!(abi::win64_free_environment_strings_w(env_w), 1);

    let mut mod_a = [0u8; 64];
    let len_a = unsafe { abi::win64_get_module_file_name_a(0, mod_a.as_mut_ptr(), 64) };
    assert!(len_a > 0);
    let mut mod_w = [0u16; 64];
    let len_w = unsafe { abi::win64_get_module_file_name_w(0, mod_w.as_mut_ptr(), 64) };
    assert!(len_w > 0);

    let mut si = [0xAAu8; 104];
    unsafe { abi::win64_get_startup_info_w(si.as_mut_ptr()) };
    assert_eq!(u32::from_le_bytes([si[0], si[1], si[2], si[3]]), 104);

    let mut ft = abi::FILETIME::default();
    unsafe { abi::win64_get_system_time_as_file_time(&mut ft) };
    assert!(ft.dw_high_date_time > 0);

    assert_eq!(abi::win64_is_processor_feature_present(10), 1); // SSE2
    assert_eq!(abi::win64_is_debugger_present(), 0);
    assert_eq!(
        nyxia_hle::active_unhandled_exception_filter_state(),
        Some(nyxia_hle::UnhandledExceptionFilterState {
            filter: 0,
            configured: false,
        })
    );
    let prev = abi::win64_set_unhandled_exception_filter(0x1234_5678);
    assert_eq!(prev, 0);
    assert_eq!(
        nyxia_hle::active_unhandled_exception_filter_state(),
        Some(nyxia_hle::UnhandledExceptionFilterState {
            filter: 0x1234_5678,
            configured: true,
        })
    );
    assert_eq!(abi::win64_set_unhandled_exception_filter(0), 0x1234_5678);
    assert_eq!(
        nyxia_hle::active_unhandled_exception_filter_state(),
        Some(nyxia_hle::UnhandledExceptionFilterState {
            filter: 0,
            configured: true,
        })
    );
    assert_eq!(abi::win64_unhandled_exception_filter(std::ptr::null()), 1);

    let encoded = abi::win64_encode_pointer(0xDEAD_BEEF);
    assert_ne!(encoded, 0xDEAD_BEEF);
    assert_eq!(abi::win64_decode_pointer(encoded), 0xDEAD_BEEF);

    // FLS & SList
    let fls_idx = abi::win64_fls_alloc(0);
    assert_ne!(fls_idx, u32::MAX);
    assert_eq!(abi::win64_fls_set_value(fls_idx, 0xCAFE_BABE), 1);
    assert_eq!(abi::win64_fls_get_value(fls_idx), 0xCAFE_BABE);
    assert_eq!(abi::win64_fls_free(fls_idx), 1);
    let mut slist = [u64::MAX; 2];
    unsafe { abi::win64_initialize_slist_head(&mut slist) };
    assert_eq!(slist, [0, 0]);

    // Codepage & UTF-8 <-> UTF-16
    assert_eq!(abi::win64_get_acp(), 65001);
    let mut cp = abi::CPINFO::default();
    assert_eq!(unsafe { abi::win64_get_cp_info(65001, &mut cp) }, 1);
    assert_eq!(cp.max_char_size, 4);

    let src_utf8 = b"Hello\0";
    let mut wbuf = [0u16; 16];
    let wlen = unsafe {
        abi::win64_multi_byte_to_wide_char(65001, 0, src_utf8.as_ptr(), -1, wbuf.as_mut_ptr(), 16)
    };
    assert_eq!(wlen, 6);
    let mut mbuf = [0u8; 16];
    let mlen = unsafe {
        abi::win64_wide_char_to_multi_byte(
            65001,
            0,
            wbuf.as_ptr(),
            -1,
            mbuf.as_mut_ptr(),
            16,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(mlen, 6);
    assert_eq!(&mbuf[..6], b"Hello\0");

    // Stdout/stderr & OutputDebugString & ExitProcess
    let stdout_h = abi::win64_get_std_handle((-11i32) as u32);
    let stderr_h = abi::win64_get_std_handle((-12i32) as u32);
    assert_eq!(abi::win64_get_file_type(stdout_h), 2);
    let mut written = 0u32;
    assert_eq!(
        unsafe {
            abi::win64_write_file(
                stdout_h,
                b"out1".as_ptr(),
                4,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(written, 4);
    assert_eq!(
        unsafe {
            abi::win64_write_console_a(
                stderr_h,
                b"err1".as_ptr(),
                4,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        1
    );
    let wmsg: Vec<u16> = "out2".encode_utf16().collect();
    assert_eq!(
        unsafe {
            abi::win64_write_console_w(
                stdout_h,
                wmsg.as_ptr(),
                wmsg.len() as u32,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(ctx.stdout_bytes(), b"out1out2");
    assert_eq!(ctx.stderr_bytes(), b"err1");

    unsafe { abi::win64_output_debug_string_a(b"dbgA\0".as_ptr()) };
    let dbg_w: Vec<u16> = "dbgW\0".encode_utf16().collect();
    unsafe { abi::win64_output_debug_string_w(dbg_w.as_ptr()) };
    assert_eq!(
        ctx.debug_strings(),
        vec!["dbgA".to_string(), "dbgW".to_string()]
    );

    abi::win64_exit_process(42);
    assert_eq!(ctx.exit_code(), Some(42));

    // ExitProcess from real mapped guest machine code (no .pdata/DWARF) transfers control
    // cleanly via non-unwinding landing pad without reaching trailing `ud2` sentinel.
    #[cfg(target_arch = "x86_64")]
    {
        use nyxia_os::{MemoryProtection, default_memory as os_default_memory};
        let mem = os_default_memory();
        let region = mem.reserve(65536, 65536).expect("reserve RX page");
        mem.commit(&region, 0, 4096, MemoryProtection::ReadWrite)
            .expect("commit RW");
        let exit_fn = abi::win64_exit_process as *const () as u64;
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
        code.extend_from_slice(&[0x0F, 0x57, 0xF6]); // xorps xmm6, xmm6 (dirty Win64 nonvolatile xmm6)
        code.extend_from_slice(&[0xB9]); // mov ecx, 77
        code.extend_from_slice(&77u32.to_le_bytes());
        code.extend_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        code.extend_from_slice(&exit_fn.to_le_bytes());
        code.extend_from_slice(&[0xFF, 0xD0]); // call rax
        code.extend_from_slice(&[0x0F, 0x0B]); // ud2 (must never execute!)
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), region.base() as *mut u8, code.len());
        }
        mem.protect(&region, 0, 4096, MemoryProtection::ExecuteRead)
            .expect("protect RX");
        let guest_entry: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> u64) =
            unsafe { std::mem::transmute(region.base()) };
        let exit_rc = nyxia_hle::kernel::run_guest_entry(|| unsafe { guest_entry() });
        assert_eq!(exit_rc, 77);
        assert_eq!(ctx.exit_code(), Some(77));
        mem.free(region).expect("free RX page");
    }

    // Virtual headless user32.dll window & message loop with counting WNDPROC
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    static WM_CREATE_COUNT: AtomicUsize = AtomicUsize::new(0);
    static WM_DESTROY_COUNT: AtomicUsize = AtomicUsize::new(0);
    nyxia_guest_fn! {
    unsafe extern "win64" fn test_wnd_proc(
            hwnd: isize,
            msg: u32,
            wparam: usize,
            lparam: isize,
        ) -> isize {
            match msg {
                nyxia_hle::user32::WM_CREATE => {
                    WM_CREATE_COUNT.fetch_add(1, AtomicOrdering::Relaxed);
                    0
                }
                nyxia_hle::user32::WM_DESTROY => {
                    WM_DESTROY_COUNT.fetch_add(1, AtomicOrdering::Relaxed);
                    win64_post_quit_message(99);
                    0
                }
                _ => win64_def_window_proc_w(hwnd, msg, wparam, lparam),
            }
        }
    }

    let cls_name: Vec<u16> = "NyxiaTestWnd\0".encode_utf16().collect();
    let wcx = WNDCLASSEXW {
        cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: 0,
        lpfn_wnd_proc: test_wnd_proc as *const () as usize,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: std::ptr::null(),
        lpsz_class_name: cls_name.as_ptr(),
        h_icon_sm: 0,
    };
    let atom = unsafe { win64_register_class_ex_w(&wcx) };
    assert_ne!(atom, 0);

    let mut rect = RECT {
        left: 0,
        top: 0,
        right: 800,
        bottom: 600,
    };
    assert_eq!(
        unsafe { win64_adjust_window_rect(&mut rect, WS_OVERLAPPEDWINDOW, 0) },
        1
    );
    assert!(rect.right - rect.left > 800);

    let hwnd = unsafe {
        win64_create_window_ex_w(
            0,
            cls_name.as_ptr(),
            cls_name.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            800,
            600,
            0,
            0,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(hwnd, 0);
    assert_eq!(WM_CREATE_COUNT.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(win64_show_window(hwnd, 1), 0);
    assert_eq!(win64_update_window(hwnd), 1);

    let mut client_rect = RECT::default();
    assert_eq!(unsafe { win64_get_client_rect(hwnd, &mut client_rect) }, 1);
    assert_eq!(client_rect.right, 800);
    assert_eq!(client_rect.bottom, 600);

    assert_eq!(win64_destroy_window(hwnd), 1);
    assert_eq!(WM_DESTROY_COUNT.load(AtomicOrdering::Relaxed), 1);
    let mut msg = MSG::default();
    assert_eq!(
        unsafe { win64_peek_message_w(&mut msg, 0, 0, 0, PM_REMOVE) },
        1
    );
    assert_eq!(msg.message, WM_QUIT);
    assert_eq!(msg.wparam, 99);
    assert_eq!(win64_translate_message(&msg), 1);
    unsafe { win64_dispatch_message_w(&msg) };
    assert_eq!(unsafe { win64_get_message_w(&mut msg, 0, 0, 0) }, 0); // WM_QUIT
}

#[test]
fn virtual_allocation_btree_lookup_boundaries_split_and_coalesce() {
    let tmp = TempDir::new("alloc-btree");
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
    let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(vfs, mem, clock);

    const ALLOC_COUNT: usize = 128;
    const ALLOC_SIZE: usize = 64 * 1024;
    const PAGE_SIZE: usize = 4 * 1024;

    let mut bases = Vec::with_capacity(ALLOC_COUNT);
    for _ in 0..ALLOC_COUNT {
        let base = ctx.virtual_alloc(0, ALLOC_SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(base, 0);
        bases.push(base);
    }
    bases.sort_unstable();

    // Below lowest base returns None.
    assert!(ctx.query_virtual_allocation(0).is_none());
    assert!(ctx.query_virtual_allocation(bases[0] - 1).is_none());
    assert!(ctx.query_virtual_region(bases[0] - 1).is_none());
    assert!(
        ctx.pin_virtual_range(bases[0] - PAGE_SIZE, PAGE_SIZE)
            .is_none()
    );

    // Verify exact base, interior page, last byte, and cross-boundary size rejections.
    for &base in &bases {
        let end = base + ALLOC_SIZE;

        for probe in [base, base + PAGE_SIZE * 5, end - 1] {
            let info = ctx
                .query_virtual_allocation(probe)
                .expect("probe inside allocation must succeed");
            assert_eq!(info.allocation_base, base);
            assert_eq!(info.allocation_size, ALLOC_SIZE);
            assert_eq!(info.region_base, base);
            assert_eq!(info.region_size, ALLOC_SIZE);
            assert!(info.committed);
            assert_eq!(info.protection, PAGE_READWRITE);
        }

        // Cross-boundary operations extending past `end` must fail closed.
        assert!(ctx.virtual_protect(end - 1, 2, PAGE_READONLY).is_err());
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(!ctx.virtual_free(end - PAGE_SIZE, PAGE_SIZE * 2, MEM_DECOMMIT));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert_eq!(
            ctx.virtual_alloc(end - PAGE_SIZE, PAGE_SIZE * 2, MEM_COMMIT, PAGE_READWRITE),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    }

    // Overflowing `addr + size` returns error / false / None.
    let highest = *bases.last().unwrap();
    let highest_end = highest + ALLOC_SIZE;
    assert!(ctx.query_virtual_allocation(highest_end).is_none());
    assert!(ctx.query_virtual_allocation(usize::MAX).is_none());
    assert!(
        ctx.virtual_protect(highest, usize::MAX, PAGE_READONLY)
            .is_err()
    );
    assert!(ctx.pin_virtual_range(highest, usize::MAX).is_none());
    assert!(!ctx.virtual_free(highest, usize::MAX, MEM_DECOMMIT));

    // Exercise pin, protect, and decommit on interior allocations.
    let sample = bases[ALLOC_COUNT / 2];
    let pin = ctx
        .pin_virtual_range(sample + PAGE_SIZE, PAGE_SIZE * 2)
        .expect("committed readable interior range must pin");
    assert!(
        ctx.virtual_protect(sample + PAGE_SIZE, PAGE_SIZE, PAGE_NOACCESS)
            .is_err()
    );
    assert!(!ctx.virtual_free(sample + PAGE_SIZE, PAGE_SIZE, MEM_DECOMMIT));
    drop(pin);

    let old_prot = ctx
        .virtual_protect(sample + PAGE_SIZE, PAGE_SIZE, PAGE_READONLY)
        .expect("unpinned protect should succeed");
    assert_eq!(old_prot, PAGE_READWRITE);
    assert!(ctx.virtual_free(sample + PAGE_SIZE, PAGE_SIZE, MEM_DECOMMIT));
    let decommitted = ctx
        .query_virtual_allocation(sample + PAGE_SIZE)
        .expect("decommitted page remains in allocation");
    assert!(!decommitted.committed);
    assert_eq!(decommitted.protection, PAGE_NOACCESS);
    assert_eq!(decommitted.allocation_base, sample);

    // Release an interior allocation to guarantee a gap between live neighbors.
    let gap_idx = ALLOC_COUNT / 3;
    let gap_base = bases.remove(gap_idx);
    let gap_end = gap_base + ALLOC_SIZE;
    assert!(ctx.virtual_free(gap_base, 0, MEM_RELEASE));
    for probe in [gap_base, gap_base + PAGE_SIZE, gap_end - 1] {
        assert!(ctx.query_virtual_allocation(probe).is_none());
        assert!(ctx.query_virtual_region(probe).is_none());
        assert!(ctx.pin_virtual_range(probe, 1).is_none());
        assert!(ctx.virtual_protect(probe, 1, PAGE_READONLY).is_err());
        assert!(!ctx.virtual_free(probe, 1, MEM_DECOMMIT));
    }
    // Neighbors around the gap remain intact.
    assert_eq!(
        ctx.query_virtual_allocation(bases[gap_idx - 1])
            .unwrap()
            .allocation_base,
        bases[gap_idx - 1]
    );
    assert_eq!(
        ctx.query_virtual_allocation(bases[gap_idx])
            .unwrap()
            .allocation_base,
        bases[gap_idx]
    );
    // Cross-boundary range starting at previous neighbor extending into the gap fails.
    let prev_end = bases[gap_idx - 1] + ALLOC_SIZE;
    if prev_end == gap_base {
        assert!(ctx.query_virtual_allocation(prev_end).is_none());
        assert!(
            ctx.pin_virtual_range(prev_end - PAGE_SIZE, PAGE_SIZE * 2)
                .is_none()
        );
    }

    // Verify placeholder split, replace, boundary rejection, revert, and coalesce.
    let ph_size = ALLOC_SIZE * 4;
    let ph_base = ctx.virtual_alloc_placeholder(0, ph_size, 0);
    assert_ne!(ph_base, 0);

    // Split [0..4] -> [0..1] + [1..4]
    assert!(ctx.virtual_free(ph_base, ALLOC_SIZE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    // Split [1..4] -> [1..2] + [2..4]
    let mid_base = ph_base + ALLOC_SIZE;
    let tail_base = ph_base + ALLOC_SIZE * 2;
    assert!(ctx.virtual_free(mid_base, ALLOC_SIZE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));

    for (expected_base, expected_size) in [
        (ph_base, ALLOC_SIZE),
        (mid_base, ALLOC_SIZE),
        (tail_base, ALLOC_SIZE * 2),
    ] {
        let end = expected_base + expected_size;
        for probe in [expected_base, end - 1] {
            let info = ctx
                .query_virtual_allocation(probe)
                .expect("split placeholder piece must be found");
            assert_eq!(info.allocation_base, expected_base);
            assert_eq!(info.allocation_size, expected_size);
            assert!(!info.committed);
            assert_eq!(info.protection, PAGE_NOACCESS);
        }
    }

    // Replace the middle piece and confirm cross-boundary queries/ops reject crossing pieces.
    assert_eq!(
        ctx.virtual_replace_placeholder(mid_base, ALLOC_SIZE, MEM_COMMIT, PAGE_READWRITE, 0),
        mid_base
    );
    assert!(ctx.pin_virtual_range(mid_base, ALLOC_SIZE).is_some());
    assert!(
        ctx.pin_virtual_range(mid_base, ALLOC_SIZE + PAGE_SIZE)
            .is_none()
    );
    assert!(
        ctx.virtual_protect(mid_base, ALLOC_SIZE + PAGE_SIZE, PAGE_READONLY)
            .is_err()
    );
    assert!(!ctx.virtual_free(mid_base, ALLOC_SIZE + PAGE_SIZE, MEM_DECOMMIT));

    // Revert replaced piece back to placeholder, then coalesce all 3 pieces back into one.
    assert!(ctx.virtual_free(mid_base, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
    assert!(ctx.virtual_free(ph_base, ph_size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));

    for probe in [ph_base, mid_base, tail_base, ph_base + ph_size - 1] {
        let info = ctx
            .query_virtual_allocation(probe)
            .expect("coalesced placeholder must be found");
        assert_eq!(info.allocation_base, ph_base);
        assert_eq!(info.allocation_size, ph_size);
        assert!(!info.committed);
    }
    assert!(ctx.query_virtual_allocation(ph_base + ph_size).is_none());
    assert!(ctx.virtual_free(ph_base, 0, MEM_RELEASE));
    assert!(ctx.query_virtual_allocation(ph_base).is_none());

    for base in bases {
        assert!(ctx.virtual_free(base, 0, MEM_RELEASE));
    }
}
