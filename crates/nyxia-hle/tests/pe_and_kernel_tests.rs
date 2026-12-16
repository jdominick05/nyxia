use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nyxia_hle::kernel::{
    ERROR_ALREADY_EXISTS, ERROR_SUCCESS, FILE_BEGIN, FILE_CURRENT, FILE_END, GENERIC_READ,
    GENERIC_WRITE, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, OPEN_ALWAYS, OPEN_EXISTING,
    PAGE_EXECUTE_READ, PAGE_READONLY, PAGE_READWRITE, TRUNCATE_EXISTING, WAIT_FAILED,
    WAIT_OBJECT_0, WAIT_TIMEOUT, get_last_error,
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
