use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use nyxia_hle::gamecore::{
    GameInputGamepadState, XGPackedMipInfo, XGResourceDesc, XGResourceLayout, XGSubresourceTiling,
    XGTileShape, XMemWorkingSetStatistics,
};
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, ImportSymbol,
};
use nyxia_hle::ucrt::stdio::CrtStat64;
use nyxia_hle::ucrt::time::CrtTm;
use nyxia_hle::win32_extra::GUID;
use nyxia_hle::{
    ExportRegistry, KernelContext, SymbolAuditStatus, audit_pe_imports, register_kernel_exports,
};
use nyxia_os::{GamepadState, default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-ucrt-gc-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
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

fn build_pe32_plus_with_imports(imports: &[(&str, &[TestImport<'_>])]) -> Vec<u8> {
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
                        let hint_rva = sec_rva + sec.len() as u32;
                        sec.extend_from_slice(&0u16.to_le_bytes());
                        sec.extend_from_slice(name.as_bytes());
                        sec.push(0);
                        if !sec.len().is_multiple_of(2) {
                            sec.push(0);
                        }
                        u64::from(hint_rva)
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

    let sec_file_size = sec.len().max(0x200).next_multiple_of(0x200);
    sec.resize(sec_file_size, 0);

    let total_size = sec_file_off + sec_file_size;
    let mut pe = vec![0u8; total_size];
    pe[0..2].copy_from_slice(b"MZ");
    let pe_off: usize = 0x80;
    write_u32(&mut pe, 0x3C, pe_off as u32);
    pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");

    let coff = pe_off + 4;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 1);
    write_u16(&mut pe, coff + 16, 0xF0);
    write_u16(&mut pe, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u64(&mut pe, opt + 24, 0x0001_4000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(
        &mut pe,
        opt + 56,
        sec_rva + sec_file_size.next_multiple_of(0x1000) as u32,
    );
    write_u32(&mut pe, opt + 60, sec_file_off as u32);
    write_u32(&mut pe, opt + 108, 16);

    let dd = opt + 112;
    if import_dir_rva != 0 {
        write_u32(
            &mut pe,
            dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
            import_dir_rva,
        );
        write_u32(
            &mut pe,
            dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4,
            import_dir_size,
        );
    }

    let sec_hdr = opt + 0xF0;
    pe[sec_hdr..sec_hdr + 8].copy_from_slice(b".rdata\0\0");
    write_u32(&mut pe, sec_hdr + 8, sec_file_size as u32);
    write_u32(&mut pe, sec_hdr + 12, sec_rva);
    write_u32(&mut pe, sec_hdr + 16, sec_file_size as u32);
    write_u32(&mut pe, sec_hdr + 20, sec_file_off as u32);
    write_u32(
        &mut pe,
        sec_hdr + 36,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );

    pe[sec_file_off..sec_file_off + sec_file_size].copy_from_slice(&sec);
    pe
}

fn make_registry() -> ExportRegistry {
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    reg
}

static XMEM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn test_ctx(dir: &TempDir) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()))
}

#[test]
fn pe32_plus_audit_resolves_all_ucrt_win32_and_gamecore_exports() {
    let crt_math = [
        "sin",
        "sinf",
        "cos",
        "cosf",
        "tan",
        "tanf",
        "asin",
        "asinf",
        "acos",
        "acosf",
        "atan",
        "atanf",
        "atan2",
        "atan2f",
        "exp",
        "expf",
        "exp2",
        "exp2f",
        "log",
        "logf",
        "log2",
        "log2f",
        "log10f",
        "pow",
        "powf",
        "fmod",
        "fmodf",
        "ceilf",
        "cbrtf",
        "erff",
        "sinhf",
        "lroundf",
        "modf",
        "modff",
        "nextafterf",
        "nexttowardf",
        "remainderf",
        "_dtest",
        "_fdtest",
        "_fdsign",
        "__setusermatherr",
    ]
    .map(TestImport::Name);

    let crt_string = [
        "strcmp",
        "strcpy",
        "strcpy_s",
        "strcat",
        "strcat_s",
        "strncpy",
        "strncpy_s",
        "strncmp",
        "strncat",
        "_stricmp",
        "_strnicmp",
        "strcspn",
        "strpbrk",
        "strtok",
        "strtok_s",
        "wcslen",
        "wcscmp",
        "wcscoll",
        "_wcsicoll",
        "_wcsnicmp",
        "wcscat_s",
        "wcsncpy",
        "isalnum",
        "isalpha",
        "isdigit",
        "islower",
        "isspace",
        "isxdigit",
        "tolower",
        "toupper",
    ]
    .map(TestImport::Name);

    let crt_convert = [
        "atoi",
        "atof",
        "atoll",
        "_itoa",
        "strtol",
        "strtoll",
        "strtoul",
        "strtoull",
        "_strtoi64",
        "_strtoui64",
        "strtod",
        "strtof",
    ]
    .map(TestImport::Name);

    let crt_utility = ["qsort", "bsearch", "rand", "srand"].map(TestImport::Name);
    let crt_time = [
        "_time64",
        "_ftime64",
        "_gmtime64",
        "_gmtime64_s",
        "_localtime64_s",
        "_mktime64",
        "_mkgmtime64",
        "_difftime64",
        "strftime",
    ]
    .map(TestImport::Name);
    let crt_locale = ["_configthreadlocale", "localeconv"].map(TestImport::Name);
    let crt_heap = ["_set_new_mode"].map(TestImport::Name);
    let crt_runtime = [
        "_errno",
        "_get_errno",
        "_set_errno",
        "_c_exit",
        "_get_narrow_winmain_command_line",
        "_invalid_parameter_noinfo",
        "_invalid_parameter_noinfo_noreturn",
        "_register_thread_local_exe_atexit_callback",
        "_set_invalid_parameter_handler",
    ]
    .map(TestImport::Name);
    let crt_fs = ["_wstat64", "remove", "_lock_file", "_unlock_file"].map(TestImport::Name);
    let crt_stdio = [
        "fopen",
        "_wfopen",
        "fclose",
        "fread",
        "fwrite",
        "fseek",
        "_fseeki64",
        "ftell",
        "fgetpos",
        "fsetpos",
        "fflush",
        "fgetc",
        "fputc",
        "ungetc",
        "rewind",
        "setvbuf",
        "__acrt_iob_func",
        "__p__commode",
        "_get_stream_buffer_pointers",
        "__stdio_common_vfprintf",
        "__stdio_common_vfwprintf",
        "__stdio_common_vsprintf",
        "__stdio_common_vsprintf_s",
        "__stdio_common_vsnwprintf_s",
        "__stdio_common_vswprintf",
        "__stdio_common_vswprintf_s",
        "__stdio_common_vsscanf",
        "__stdio_common_vswscanf",
    ]
    .map(TestImport::Name);

    let ntuser = [
        "CreateWindowExA",
        "DefWindowProcA",
        "RegisterClassExA",
        "ShowWindow",
        "DispatchMessageA",
        "PeekMessageA",
        "TranslateMessage",
    ]
    .map(TestImport::Name);

    let kernel_extra = [
        "SetProcessPriorityBoost",
        "GetProcessId",
        "GetThreadPriority",
        "OpenThread",
        "SetThreadPriority",
        "SuspendThread",
        "LoadLibraryExA",
        "LoadLibraryExW",
        "CreateDirectoryW",
        "DeleteFileW",
        "FileTimeToLocalFileTime",
        "FindClose",
        "FindFirstFileW",
        "FindNextFileW",
        "FlushFileBuffers",
        "GetDiskFreeSpaceExW",
        "GetFileAttributesA",
        "GetFileAttributesExW",
        "GetFileAttributesW",
        "GetFileTime",
        "LocalFileTimeToFileTime",
        "RemoveDirectoryW",
        "SetEndOfFile",
        "SetFileAttributesW",
        "SetFileTime",
        "MoveFileExW",
        "GetUserDefaultGeoName",
        "VirtualQueryEx",
        "FormatMessageA",
        "GetUserDefaultLocaleName",
        "LocaleNameToLCID",
        "CreateEventW",
        "CreateSemaphoreExW",
        "WaitForSingleObjectEx",
        "RegisterAppStateChangeNotification",
        "UnregisterAppStateChangeNotification",
        "RegisterAppConstrainedChangeNotification",
        "UnregisterAppConstrainedChangeNotification",
        "GetCurrentThreadStackLimits",
        "GetThreadGroupAffinity",
        "SetThreadGroupAffinity",
        "GetLocalTime",
        "GetLogicalProcessorInformation",
        "GetSystemTime",
        "GlobalMemoryStatusEx",
        "WerRegisterFile",
        "FileTimeToSystemTime",
        "SystemTimeToFileTime",
        "GetSystemTimePreciseAsFileTime",
        "CoCreateGuid",
        "CoCreateInstance",
        "CoInitializeEx",
        "CoTaskMemFree",
        "CoUninitialize",
        "PropVariantClear",
        "StringFromGUID2",
        "lstrcmpW",
        "SetNamedPipeHandleState",
        "WaitNamedPipeW",
        "GetDateFormatEx",
        "GetTimeFormatEx",
    ]
    .map(TestImport::Name);

    let advapi = ["RegOpenKeyW", "RegQueryValueExW", "RegCloseKey"].map(TestImport::Name);
    let bcrypt = [
        "BCryptOpenAlgorithmProvider",
        "BCryptGenRandom",
        "BCryptCloseAlgorithmProvider",
    ]
    .map(TestImport::Name);
    let xcrdapi = [TestImport::Name("DStorageGetFactory")];
    let gameinput = [TestImport::Ordinal(1), TestImport::Name("GameInputCreate")];
    let xmem = [
        "XMemAlloc",
        "XMemAllocDefault",
        "XMemFree",
        "XMemFreeDefault",
        "XMemAllocatePhysicalPages",
        "XMemFreePhysicalPages",
        "XMemMapPhysicalPages",
        "XMemMapPhysicalPagesScatter",
        "XMemVirtualAlloc",
        "XMemTransferMemory",
        "XMemGetWorkingSetStatistics",
        "XMemIsToolsMemAvailable",
    ]
    .map(TestImport::Name);
    let d3d12_xs = [
        "D3D12XboxCreateDevice",
        "D3D12ConfigureVirtualMemoryX",
        "D3D12SerializeVersionedRootSignature",
    ]
    .map(TestImport::Name);
    let xg_xs = ["XGCreateTextureComputer", "XGSuggestSwizzleMode"].map(TestImport::Name);

    let pe_bytes = build_pe32_plus_with_imports(&[
        ("api-ms-win-crt-math-l1-1-0.dll", &crt_math),
        ("api-ms-win-crt-string-l1-1-0.dll", &crt_string),
        ("api-ms-win-crt-convert-l1-1-0.dll", &crt_convert),
        ("api-ms-win-crt-utility-l1-1-0.dll", &crt_utility),
        ("api-ms-win-crt-time-l1-1-0.dll", &crt_time),
        ("api-ms-win-crt-locale-l1-1-0.dll", &crt_locale),
        ("api-ms-win-crt-heap-l1-1-0.dll", &crt_heap),
        ("api-ms-win-crt-runtime-l1-1-0.dll", &crt_runtime),
        ("api-ms-win-crt-filesystem-l1-1-0.dll", &crt_fs),
        ("api-ms-win-crt-stdio-l1-1-0.dll", &crt_stdio),
        ("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", &ntuser),
        ("KERNEL32.dll", &kernel_extra),
        ("ADVAPI32.dll", &advapi),
        ("bcrypt.dll", &bcrypt),
        ("xcrdapi.dll", &xcrdapi),
        ("gameinput.dll", &gameinput),
        ("xmem.dll", &xmem),
        ("d3d12_xs.dll", &d3d12_xs),
        ("xg_xs.dll", &xg_xs),
    ]);

    let audit = audit_pe_imports(&pe_bytes).unwrap();
    assert_eq!(
        audit.missing_count,
        0,
        "unexpected missing imports:\n{}",
        audit.format_report()
    );
    assert_eq!(audit.resolved_count, audit.total_imports);

    let ntuser_audit = audit
        .dlls
        .iter()
        .find(|d| d.dll_name.starts_with("ext-ms-win-rtcore-ntuser-"))
        .unwrap();
    assert_eq!(ntuser_audit.redirected_to.as_deref(), Some("user32"));
    assert!(matches!(
        ntuser_audit.symbols[0].status,
        SymbolAuditStatus::ResolvedHle { ref target_module } if target_module == "user32"
    ));

    let gi_audit = audit
        .dlls
        .iter()
        .find(|d| d.normalized_name == "gameinput")
        .unwrap();
    assert!(gi_audit.symbols[0].is_ordinal);
    assert_eq!(gi_audit.symbols[0].symbol, "Ordinal(#1)");
    assert!(gi_audit.symbols[0].is_resolved());
}

#[test]
fn ucrt_math_string_convert_qsort_and_time_thunks_execute_cleanly() {
    let reg = make_registry();
    let resolve = |module: &str, name: &str| -> usize {
        reg.resolve(
            module,
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing {module}!{name}"))
    };

    // Math
    let erff_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f32) -> f32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "erff")) };
    let lroundf_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f32) -> i32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "lroundf")) };
    let modff_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f32, *mut f32) -> f32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "modff")) };
    let fdtest_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const f32) -> i16) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "_fdtest")) };
    unsafe {
        assert!((erff_fn(1.0) - 0.842_700_8).abs() < 1e-5);
        assert_eq!(lroundf_fn(2.5), 3);
        let mut int_part = 0.0_f32;
        let frac = modff_fn(3.25, &mut int_part);
        assert_eq!(int_part, 3.0);
        assert!((frac - 0.25).abs() < 1e-6);
        let z = 0.0_f32;
        assert_eq!(fdtest_fn(&z), 0);
    }

    // String & convert
    let strcpy_s_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u8, usize, *const u8) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "strcpy_s")) };
    let strtok_s_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u8, *const u8, *mut *mut u8) -> *mut u8
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "strtok_s")) };
    let strtoll_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u8, *mut *mut u8, i32) -> i64
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "strtoll")) };
    unsafe {
        let mut buf = [0u8; 32];
        assert_eq!(
            strcpy_s_fn(buf.as_mut_ptr(), buf.len(), b"a,b,c\0".as_ptr()),
            0
        );
        let mut ctx = std::ptr::null_mut();
        let t1 = strtok_s_fn(buf.as_mut_ptr(), b",\0".as_ptr(), &mut ctx);
        let t2 = strtok_s_fn(std::ptr::null_mut(), b",\0".as_ptr(), &mut ctx);
        assert_eq!(*t1, b'a');
        assert_eq!(*t2, b'b');

        let mut end = std::ptr::null_mut();
        assert_eq!(strtoll_fn(b"  -0x2A!\0".as_ptr(), &mut end, 0), -42);
        assert_eq!(*end, b'!');
    }

    // qsort & bsearch
    nyxia_guest_fn! {
    unsafe extern "win64" fn cmp_i32(a: *const u8, b: *const u8) -> i32 {
            let va = unsafe { *(a as *const i32) };
            let vb = unsafe { *(b as *const i32) };
            va.cmp(&vb) as i32
        }
    }
    let qsort_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut u8,
            usize,
            usize,
            nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *const u8) -> i32),
        )
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "qsort")) };
    let bsearch_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *const u8,
            *const u8,
            usize,
            usize,
            nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *const u8) -> i32),
        ) -> *const u8
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "bsearch")) };
    let mut nums = [42i32, -5, 17, 0, 99, 3];
    unsafe {
        qsort_fn(
            nums.as_mut_ptr().cast(),
            nums.len(),
            std::mem::size_of::<i32>(),
            cmp_i32,
        );
        assert_eq!(nums, [-5, 0, 3, 17, 42, 99]);
        let key = 17i32;
        let found = bsearch_fn(
            (&raw const key).cast(),
            nums.as_ptr().cast(),
            nums.len(),
            std::mem::size_of::<i32>(),
            cmp_i32,
        );
        assert!(!found.is_null());
        assert_eq!(*(found as *const i32), 17);
    }

    // Time
    let gmtime_s: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut CrtTm, *const i64) -> i32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "_gmtime64_s")) };
    let strftime_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u8, usize, *const u8, *const CrtTm) -> usize
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "strftime")) };
    unsafe {
        let ts = 1_700_000_000i64; // 2023-11-14 22:13:20 UTC
        let mut tm = CrtTm::default();
        assert_eq!(gmtime_s(&mut tm, &ts), 0);
        assert_eq!(tm.tm_year + 1900, 2023);
        assert_eq!(tm.tm_mon + 1, 11);
        assert_eq!(tm.tm_mday, 14);
        let mut out = [0u8; 32];
        let len = strftime_fn(
            out.as_mut_ptr(),
            out.len(),
            b"%Y-%m-%d %H:%M:%S\0".as_ptr(),
            &tm,
        );
        assert_eq!(&out[..len], b"2023-11-14 22:13:20");
    }
}

#[test]
fn ucrt_stdio_vfs_and_gamecore_xmem_gameinput_xcrdapi_d3d12_xg_work_end_to_end() {
    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("e2e");
    fs::write(dir.0.join("hello.txt"), b"NyxiaVfsData").unwrap();
    let ctx = test_ctx(&dir);
    ctx.input()
        .set_gamepad_state(
            0,
            GamepadState {
                connected: true,
                packet_number: 1,
                buttons: 0x1000, // A
                left_trigger: 255,
                right_trigger: 0,
                thumb_lx: 16383,
                thumb_ly: -16383,
                thumb_rx: 0,
                thumb_ry: 0,
            },
        )
        .unwrap();
    let _guard = KernelContext::enter(&ctx);

    let reg = make_registry();
    let resolve = |module: &str, name: &str| -> usize {
        reg.resolve(
            module,
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing {module}!{name}"))
    };

    // stdio fopen / fread / fseek / ftell / fclose + _wstat64 + vsprintf
    let fopen_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u8, *const u8) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "fopen")) };
    let fread_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u8, usize, usize, *mut c_void) -> usize
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "fread")) };
    let fseek_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, i32, i32) -> i32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "fseek")) };
    let ftell_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "ftell")) };
    let fclose_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "fclose")) };
    let wstat64_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, *mut CrtStat64) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "_wstat64")) };
    let vsprintf_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *mut u8, usize, *const u8, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vsprintf")) };

    unsafe {
        let f = fopen_fn(b"hello.txt\0".as_ptr(), b"rb\0".as_ptr());
        assert!(!f.is_null());
        assert_eq!(fseek_fn(f, 5, 0), 0);
        assert_eq!(ftell_fn(f), 5);
        let mut rbuf = [0u8; 7];
        assert_eq!(fread_fn(rbuf.as_mut_ptr(), 1, 7, f), 7);
        assert_eq!(&rbuf, b"VfsData");
        assert_eq!(fclose_fn(f), 0);

        let wpath: Vec<u16> = "hello.txt\0".encode_utf16().collect();
        let mut st = CrtStat64::default();
        assert_eq!(wstat64_fn(wpath.as_ptr(), &mut st), 0);
        assert_eq!(st.st_size, 12);

        let mut pbuf = [0u8; 64];
        let label = b"Nyxia\0";
        let args = [label.as_ptr() as usize, 57usize];
        let n = vsprintf_fn(
            0,
            pbuf.as_mut_ptr(),
            pbuf.len(),
            b"%s #%d\0".as_ptr(),
            0,
            args.as_ptr(),
        );
        assert_eq!(n, 9);
        assert_eq!(&pbuf[..9], b"Nyxia #57");

        // Verify %e, %g, %05d negative, %#x, and multibyte %.1s without panic
        let utf8_mb = "éabc\0".as_ptr() as usize;
        let f_args = [
            1234.5_f64.to_bits() as usize,
            0.005_f64.to_bits() as usize,
            (-42i32) as usize,
            0xABusize,
            utf8_mb,
        ];
        let mut fbuf = [0u8; 128];
        let fn_len = vsprintf_fn(
            0,
            fbuf.as_mut_ptr(),
            fbuf.len(),
            b"%.2e %g %05d %#x %.1s\0".as_ptr(),
            0,
            f_args.as_ptr(),
        );
        let rendered = std::str::from_utf8(&fbuf[..fn_len as usize]).unwrap();
        assert_eq!(rendered, "1.23e+03 0.005 -0042 0xab ");

        // Verify %i base detection in vsscanf
        let vsscanf_fn: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(u64, *const u8, usize, *const u8, usize, *const usize) -> i32
        ) = std::mem::transmute(resolve("ucrtbase", "__stdio_common_vsscanf"));
        let mut out_hex = 0i32;
        let mut out_oct = 0i32;
        let scan_args = [(&raw mut out_hex) as usize, (&raw mut out_oct) as usize];
        let scanned = vsscanf_fn(
            0,
            b"0x2A 012\0".as_ptr(),
            usize::MAX,
            b"%i %i\0".as_ptr(),
            0,
            scan_args.as_ptr(),
        );
        assert_eq!(scanned, 2);
        assert_eq!(out_hex, 42);
        assert_eq!(out_oct, 10);
    }

    // VirtualQueryEx & GetLogicalProcessorInformation
    let vqe_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, usize, *mut usize, usize) -> usize
    ) = unsafe { std::mem::transmute(resolve("kernelbase", "VirtualQueryEx")) };
    let glpi_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut u8, *mut u32) -> i32) =
        unsafe { std::mem::transmute(resolve("kernelbase", "GetLogicalProcessorInformation")) };
    unsafe {
        let mut mbi = [0usize; 6];
        assert_eq!(vqe_fn(usize::MAX, 0x1234, mbi.as_mut_ptr(), 48), 48);
        assert_eq!(mbi[4], 0x1000 | (0x04 << 32));

        let mut req_len = 0u32;
        assert_eq!(glpi_fn(std::ptr::null_mut(), &mut req_len), 0);
        assert!(req_len >= 32);
        let mut lpi_buf = vec![0u8; req_len as usize];
        assert_eq!(glpi_fn(lpi_buf.as_mut_ptr(), &mut req_len), 1);
    }

    // gameinput.dll Ordinal(#1) -> IGameInput -> GetCurrentReading -> GetGamepadState
    let gi_create_addr = reg.resolve("gameinput", &ImportSymbol::Ordinal(1)).unwrap();
    let gi_create: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut *mut c_void) -> i32) =
        unsafe { std::mem::transmute(gi_create_addr) };
    unsafe {
        let mut gi_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(gi_create(&mut gi_ptr), 0);
        assert!(!gi_ptr.is_null());
        let vtbl = *(gi_ptr as *const *const usize);
        let get_reading: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> i32
        ) = std::mem::transmute(*vtbl.add(4));
        let release_gi: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*vtbl.add(2));

        let unregister_cb: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, u64, u64) -> bool
        ) = std::mem::transmute(*vtbl.add(13));
        let create_disp: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32
        ) = std::mem::transmute(*vtbl.add(14));
        let set_focus: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)) =
            std::mem::transmute(*vtbl.add(21));
        assert!(!unregister_cb(gi_ptr, 999, 0));
        let mut disp_ptr: *mut c_void = std::ptr::null_mut();
        assert_ne!(create_disp(gi_ptr, &mut disp_ptr), 0);
        set_focus(gi_ptr, 1);

        let mut reading_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            get_reading(gi_ptr, 0x0004_0000, std::ptr::null_mut(), &mut reading_ptr),
            0
        );
        assert!(!reading_ptr.is_null());
        let r_vtbl = *(reading_ptr as *const *const usize);
        let get_kind: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*r_vtbl.add(3));
        let get_seq: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> u64) =
            std::mem::transmute(*r_vtbl.add(4));
        let get_dev: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void)) =
            std::mem::transmute(*r_vtbl.add(6));
        assert_eq!(get_kind(reading_ptr), 0x0004_0000);
        assert!(get_seq(reading_ptr, 0x0004_0000) >= 1);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        get_dev(reading_ptr, &mut dev_ptr);
        assert!(!dev_ptr.is_null());
        let d_vtbl = *(dev_ptr as *const *const usize);
        let dev_release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*d_vtbl.add(2));
        let dev_status: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*d_vtbl.add(4));
        assert_eq!(dev_status(dev_ptr), 0x3);
        assert!(dev_release(dev_ptr) >= 1);
        let get_gp: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> bool
        ) = std::mem::transmute(*r_vtbl.add(22));
        let get_wheel: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool) =
            std::mem::transmute(*r_vtbl.add(23));
        let get_ui: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u8) -> bool) =
            std::mem::transmute(*r_vtbl.add(24));
        let release_r: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*r_vtbl.add(2));
        let mut gp = GameInputGamepadState::default();
        assert!(get_gp(reading_ptr, &mut gp));
        assert!(!get_wheel(reading_ptr, std::ptr::null_mut()));
        assert!(!get_ui(reading_ptr, std::ptr::null_mut()));
        assert_eq!(gp.buttons, 0x0000_0004); // GameInputGamepadA
        assert!((gp.left_trigger - 1.0).abs() < 1e-3);
        assert_eq!(release_r(reading_ptr), 0);
        assert_eq!(release_gi(gi_ptr), 0);
    }

    // xcrdapi!DStorageGetFactory
    let ds_factory_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u8, *mut *mut c_void) -> i32
    ) = unsafe { std::mem::transmute(resolve("xcrdapi", "DStorageGetFactory")) };
    unsafe {
        let mut factory: *mut c_void = std::ptr::null_mut();
        assert_eq!(ds_factory_fn(std::ptr::null(), &mut factory), 0);
        assert!(!factory.is_null());
        let vtbl = *(factory as *const *const usize);
        let release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*vtbl.add(2));
        assert_eq!(release(factory), 0);
    }

    // xmem
    let xmem_alloc: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, u64) -> *mut c_void) =
        unsafe { std::mem::transmute(resolve("xmem", "XMemAlloc")) };
    let xmem_free: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64)) =
        unsafe { std::mem::transmute(resolve("xmem", "XMemFree")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("xmem", "XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("xmem", "XMemFreePhysicalPages")) };
    let xmem_stats: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut XMemWorkingSetStatistics) -> i32
    ) = unsafe { std::mem::transmute(resolve("xmem", "XMemGetWorkingSetStatistics")) };
    let xmem_tools: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> i32) =
        unsafe { std::mem::transmute(resolve("xmem", "XMemIsToolsMemAvailable")) };
    unsafe {
        let p = xmem_alloc(1024, 0);
        assert!(!p.is_null());
        let mut count = 2u64;
        let mut pages = [0u64; 2];
        assert_eq!(xmem_alloc_phys(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(count, 2);
        assert!(pages[0] != 0 && pages[1] != 0 && pages[0] != pages[1]);
        let mut stats = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats), 1);
        assert!(stats.allocated_virtual_bytes >= 1024);
        assert!(stats.allocated_physical_bytes >= 2 * 65_536);
        assert_eq!(xmem_free_phys(2, pages.as_ptr()), 1);
        xmem_free(p, 0);
        assert_eq!(xmem_tools(), 1);
    }

    // d3d12_xs & xg_xs
    let ser_rs: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const c_void, *mut *mut c_void, *mut *mut c_void) -> i32
    ) = unsafe { std::mem::transmute(resolve("d3d12_xs", "D3D12SerializeVersionedRootSignature")) };
    let xg_create: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const XGResourceDesc, *mut *mut c_void) -> i32
    ) = unsafe { std::mem::transmute(resolve("xg_xs", "XGCreateTextureComputer")) };
    let xg_swizzle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const XGResourceDesc, u32, *mut u32) -> i32
    ) = unsafe { std::mem::transmute(resolve("xg_xs", "XGSuggestSwizzleMode")) };
    unsafe {
        let dummy_desc = 1usize;
        let mut blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ser_rs(
                (&raw const dummy_desc).cast(),
                &mut blob,
                std::ptr::null_mut()
            ),
            0
        );
        assert!(!blob.is_null());
        let b_vtbl = *(blob as *const *const usize);
        let get_size: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> usize) =
            std::mem::transmute(*b_vtbl.add(4));
        let release_b: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*b_vtbl.add(2));
        assert_eq!(get_size(blob), 32);
        assert_eq!(release_b(blob), 0);

        let desc = XGResourceDesc {
            dimension: 3, // Texture2D
            _pad0: 0,
            alignment: 65_536,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            tile_mode: 0x102,
            misc_flags: 0,
        };
        let mut comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&desc, &mut comp), 0);
        let c_vtbl = *(comp as *const *const usize);
        let add_ref_c: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*c_vtbl.add(0));
        let release_c: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32) =
            std::mem::transmute(*c_vtbl.add(1));
        let get_layout: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, *mut XGResourceLayout) -> i32
        ) = std::mem::transmute(*c_vtbl.add(2));
        let get_res_size: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64) =
            std::mem::transmute(*c_vtbl.add(3));
        let mut layout = XGResourceLayout::default();
        assert_eq!(get_layout(comp, &mut layout), 0);
        assert_eq!(layout.mip_levels, 1);
        assert_eq!(layout.planes, 1);
        assert_eq!(layout.dimension, 3);
        assert_eq!(layout.plane[0].usage, 1);
        assert_eq!(layout.plane[0].bytes_per_element, 4);
        assert_eq!(layout.plane[0].num_standard_mips, 1);
        assert_eq!(layout.plane[0].num_packed_mips, 0);
        assert_eq!(layout.plane[0].mip_layout[0].pitch_bytes, 256 * 4);
        assert_eq!(layout.size_bytes, 256 * 256 * 4);
        assert_eq!(get_res_size(comp), 256 * 256 * 4);
        assert_eq!(add_ref_c(comp), 2);
        assert_eq!(release_c(comp), 1);
        assert_eq!(release_c(comp), 0);

        let mut suggested = 0u32;
        assert_eq!(xg_swizzle(&desc, 0, &mut suggested), 0);
        assert_eq!(suggested, 0x102);

        // Verify 16-bpp (DXGI_FORMAT_R32G32B32A32_FLOAT = 2) scales size accordingly
        let desc16 = XGResourceDesc { format: 2, ..desc };
        let mut comp16: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&desc16, &mut comp16), 0);
        assert_eq!(get_res_size(comp16), 256 * 256 * 16);
        assert_eq!(release_c(comp16), 0);

        // Verify BC1 (DXGI_FORMAT_BC1_UNORM = 71) 256x256 linear uses 4x4 block addressing (32 KiB -> 64 KiB aligned)
        let desc_bc1 = XGResourceDesc {
            format: 71,
            tile_mode: 0x100,
            ..desc
        };
        let mut comp_bc1: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&desc_bc1, &mut comp_bc1), 0);
        assert_eq!(get_res_size(comp_bc1), 65_536);
        assert_eq!(release_c(comp_bc1), 0);

        // Verify BC1 non-linear texel offset addressing matches tightly packed layout
        let desc_bc1_tiled = XGResourceDesc {
            format: 71,
            tile_mode: 0x102,
            ..desc
        };
        let mut comp_bc1_t: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&desc_bc1_tiled, &mut comp_bc1_t), 0);
        let ct_vtbl = *(comp_bc1_t as *const *const usize);
        let get_texel_off: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, u32, u32, u64, u32, u32, u32, *mut u32) -> u64
        ) = std::mem::transmute(*ct_vtbl.add(6));
        let mut bit_pos = 9u32;
        assert_eq!(
            get_texel_off(comp_bc1_t, 0, 0, 8, 0, 0, 0, &mut bit_pos),
            16
        );
        assert_eq!(bit_pos, 0);
        assert_eq!(
            get_texel_off(comp_bc1_t, 0, 0, 32, 0, 0, 0, std::ptr::null_mut()),
            64
        );
        assert_eq!(release_c(comp_bc1_t), 0);
    }

    // bcrypt & ole32
    let bc_open: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut isize, *const u16, *const u16, u32) -> i32
    ) = unsafe { std::mem::transmute(resolve("bcrypt", "BCryptOpenAlgorithmProvider")) };
    let bc_rand: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, *mut u8, u32, u32) -> i32) =
        unsafe { std::mem::transmute(resolve("bcrypt", "BCryptGenRandom")) };
    let bc_close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, u32) -> i32) =
        unsafe { std::mem::transmute(resolve("bcrypt", "BCryptCloseAlgorithmProvider")) };
    let co_guid: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut GUID) -> i32) =
        unsafe { std::mem::transmute(resolve("ole32", "CoCreateGuid")) };
    let str_guid: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const GUID, *mut u16, i32) -> i32) =
        unsafe { std::mem::transmute(resolve("ole32", "StringFromGUID2")) };
    unsafe {
        let mut alg = 0isize;
        assert_eq!(bc_open(&mut alg, std::ptr::null(), std::ptr::null(), 0), 0);
        let mut rnd = [0u8; 16];
        assert_eq!(bc_rand(alg, rnd.as_mut_ptr(), 16, 0), 0);
        assert_ne!(rnd, [0u8; 16]);
        assert_eq!(bc_close(alg, 0), 0);

        let mut g = GUID::default();
        assert_eq!(co_guid(&mut g), 0);
        let mut gbuf = [0u16; 40];
        assert_eq!(str_guid(&g, gbuf.as_mut_ptr(), 40), 39);
    }
}

#[test]
fn xmem_virtual_alloc_reserve_commit_subrange_and_map_physical_pages() {
    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    #[repr(C)]
    #[derive(Default)]
    struct TestMemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        memory_type: u32,
    }

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const RESERVE_SIZE: usize = 256 * 1024 * 1024;
    const SUBRANGE_SIZE: usize = 65_536;

    let dir = TempDir::new("xmem-vm");
    let ctx = test_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);
    let reg = make_registry();
    let resolve = |name: &str| -> usize {
        reg.resolve(
            "xmem",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };

    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_vquery: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const c_void, *mut TestMemoryBasicInformation, usize) -> usize
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualQuery")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };

    unsafe {
        let base = xmem_valloc(
            std::ptr::null_mut(),
            RESERVE_SIZE,
            MEM_RESERVE,
            0,
            PAGE_READWRITE,
        );
        assert!(!base.is_null(), "256 MiB MEM_RESERVE must succeed");

        let mut mbi = TestMemoryBasicInformation::default();
        let queried = xmem_vquery(
            base.cast_const(),
            &mut mbi,
            std::mem::size_of::<TestMemoryBasicInformation>(),
        );
        assert_eq!(queried, std::mem::size_of::<TestMemoryBasicInformation>());
        assert_eq!(mbi.base_address, base as usize);
        assert_eq!(mbi.allocation_base, base as usize);
        assert_eq!(mbi.state, MEM_RESERVE);
        assert!(mbi.region_size >= RESERVE_SIZE);

        let sub_commit = base.cast::<u8>().add(SUBRANGE_SIZE);
        let committed = xmem_valloc(
            sub_commit.cast(),
            SUBRANGE_SIZE,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
        );
        assert_eq!(committed, sub_commit.cast());

        let mut commit_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                sub_commit.cast_const().cast(),
                &mut commit_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(commit_mbi.state, MEM_COMMIT);
        assert_eq!(commit_mbi.allocation_base, base as usize);
        assert_eq!(commit_mbi.region_size, SUBRANGE_SIZE);

        // Interior address inside the committed run must report the run's full base and size.
        let mut interior_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                sub_commit.add(4096).cast_const().cast(),
                &mut interior_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(interior_mbi.base_address, sub_commit as usize);
        assert_eq!(interior_mbi.allocation_base, base as usize);
        assert_eq!(interior_mbi.state, MEM_COMMIT);
        assert_eq!(interior_mbi.region_size, SUBRANGE_SIZE);

        // Interior address inside the reserved tail must report the tail run start and full size.
        let mut tail_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                base.cast::<u8>()
                    .add(2 * SUBRANGE_SIZE + 4096)
                    .cast_const()
                    .cast(),
                &mut tail_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(
            tail_mbi.base_address,
            base.cast::<u8>().add(2 * SUBRANGE_SIZE) as usize
        );
        assert_eq!(tail_mbi.allocation_base, base as usize);
        assert_eq!(tail_mbi.state, MEM_RESERVE);
        assert!(tail_mbi.region_size >= RESERVE_SIZE - 2 * SUBRANGE_SIZE);

        sub_commit.write_volatile(0x5A);
        sub_commit.add(SUBRANGE_SIZE - 1).write_volatile(0xA5);
        assert_eq!(sub_commit.read_volatile(), 0x5A);
        assert_eq!(sub_commit.add(SUBRANGE_SIZE - 1).read_volatile(), 0xA5);

        let mut page_count = 1u64;
        let mut page_id = 0u64;
        assert_eq!(xmem_alloc_phys(0, &mut page_count, &mut page_id), 1);
        assert_eq!(page_count, 1);
        let phys_target = base.cast::<u8>().add(2 * SUBRANGE_SIZE);
        let mapped = xmem_map_phys(phys_target.cast(), 1, &page_id);
        assert_eq!(mapped, phys_target.cast());

        phys_target.write_volatile(0x3C);
        phys_target.add(SUBRANGE_SIZE - 1).write_volatile(0xC3);
        assert_eq!(phys_target.read_volatile(), 0x3C);
        assert_eq!(phys_target.add(SUBRANGE_SIZE - 1).read_volatile(), 0xC3);

        assert_eq!(xmem_free_phys(1, &page_id), 1);
        assert!(ctx.virtual_free(base as usize, 0, MEM_RELEASE));
    }
}

#[test]
fn xmem_virtual_alloc_normalizes_xbox_protection_flags_and_decommits_bitset() {
    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    #[repr(C)]
    #[derive(Default)]
    struct TestMemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        memory_type: u32,
    }

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_DECOMMIT: u32 = 0x4000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_NOCACHE: u32 = 0x200;
    const PAGE_WRITECOMBINE: u32 = 0x400;
    const RESERVE_SIZE: usize = 256 * 1024 * 1024;
    const SUBRANGE_SIZE: usize = 65_536;

    let dir = TempDir::new("xmem-prot");
    let ctx = test_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);
    let reg = make_registry();
    let resolve = |name: &str| -> usize {
        reg.resolve(
            "xmem",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };

    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_vquery: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const c_void, *mut TestMemoryBasicInformation, usize) -> usize
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualQuery")) };

    unsafe {
        let base = xmem_valloc(
            std::ptr::null_mut(),
            RESERVE_SIZE,
            0x2040_2000,
            0x21,
            PAGE_NOACCESS,
        );
        assert!(
            !base.is_null(),
            "256 MiB XMemVirtualAlloc reserve with Xbox flags 0x2040_2000 / 0x21 must succeed"
        );

        let mut mbi = TestMemoryBasicInformation::default();
        let queried = xmem_vquery(
            base.cast_const(),
            &mut mbi,
            std::mem::size_of::<TestMemoryBasicInformation>(),
        );
        assert_eq!(queried, std::mem::size_of::<TestMemoryBasicInformation>());
        assert_eq!(mbi.base_address, base as usize);
        assert_eq!(mbi.allocation_base, base as usize);
        assert_eq!(mbi.state, MEM_RESERVE);
        assert!(mbi.region_size >= RESERVE_SIZE);

        let sub_commit = base.cast::<u8>().add(SUBRANGE_SIZE);
        let committed = xmem_valloc(
            sub_commit.cast(),
            SUBRANGE_SIZE,
            MEM_COMMIT,
            0,
            PAGE_READWRITE | PAGE_WRITECOMBINE,
        );
        assert_eq!(committed, sub_commit.cast());

        let mut commit_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                sub_commit.cast_const().cast(),
                &mut commit_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(commit_mbi.state, MEM_COMMIT);
        assert_eq!(commit_mbi.allocation_base, base as usize);
        assert_eq!(commit_mbi.region_size, SUBRANGE_SIZE);

        sub_commit.write_volatile(0x42);
        sub_commit.add(SUBRANGE_SIZE - 1).write_volatile(0x24);
        assert_eq!(sub_commit.read_volatile(), 0x42);
        assert_eq!(sub_commit.add(SUBRANGE_SIZE - 1).read_volatile(), 0x24);

        assert!(ctx.virtual_free(sub_commit as usize, SUBRANGE_SIZE, MEM_DECOMMIT));
        let mut decommit_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                sub_commit.cast_const().cast(),
                &mut decommit_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(decommit_mbi.state, MEM_RESERVE);
        assert_eq!(decommit_mbi.base_address, base as usize);
        assert!(decommit_mbi.region_size >= RESERVE_SIZE);

        // Verify PAGE_NOACCESS with Win32 modifiers / Xbox upper bits stays PAGE_NOACCESS on commit.
        let noaccess_page = base.cast::<u8>().add(30 * 4096);
        let noaccess_ptr = xmem_valloc(
            noaccess_page.cast(),
            4096,
            MEM_COMMIT,
            0,
            PAGE_NOACCESS | PAGE_GUARD,
        );
        assert_eq!(noaccess_ptr, noaccess_page.cast());
        let mut noaccess_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                noaccess_page.cast_const().cast(),
                &mut noaccess_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(noaccess_mbi.state, MEM_COMMIT);
        assert_eq!(noaccess_mbi.protect, PAGE_NOACCESS);

        let noaccess_xbox_page = base.cast::<u8>().add(32 * 4096);
        let noaccess_xbox_ptr = xmem_valloc(
            noaccess_xbox_page.cast(),
            4096,
            MEM_COMMIT,
            0x21,
            0x2040_0001,
        );
        assert_eq!(noaccess_xbox_ptr, noaccess_xbox_page.cast());
        let mut noaccess_xbox_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                noaccess_xbox_page.cast_const().cast(),
                &mut noaccess_xbox_mbi,
                std::mem::size_of::<TestMemoryBasicInformation>(),
            ),
            std::mem::size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(noaccess_xbox_mbi.state, MEM_COMMIT);
        assert_eq!(noaccess_xbox_mbi.protect, PAGE_NOACCESS);

        // Commit and decommit a range crossing a 64-page bitset word boundary (pages 60..130).
        const PAGE_SIZE: usize = 4096;
        let span_base = base.cast::<u8>().add(60 * PAGE_SIZE);
        let span_size = 70 * PAGE_SIZE;
        let span_committed =
            xmem_valloc(span_base.cast(), span_size, MEM_COMMIT, 0, PAGE_READWRITE);
        assert_eq!(span_committed, span_base.cast());

        for (page, expected_state, expected_base, expected_size) in [
            (
                59,
                MEM_RESERVE,
                base as usize + 33 * PAGE_SIZE,
                27 * PAGE_SIZE,
            ),
            (60, MEM_COMMIT, span_base as usize, span_size),
            (64, MEM_COMMIT, span_base as usize, span_size),
            (127, MEM_COMMIT, span_base as usize, span_size),
            (129, MEM_COMMIT, span_base as usize, span_size),
            (
                130,
                MEM_RESERVE,
                base.cast::<u8>().add(130 * PAGE_SIZE) as usize,
                RESERVE_SIZE - 130 * PAGE_SIZE,
            ),
        ] {
            let mut q = TestMemoryBasicInformation::default();
            assert_eq!(
                xmem_vquery(
                    base.cast::<u8>().add(page * PAGE_SIZE).cast_const().cast(),
                    &mut q,
                    std::mem::size_of::<TestMemoryBasicInformation>(),
                ),
                std::mem::size_of::<TestMemoryBasicInformation>()
            );
            assert_eq!(q.state, expected_state, "page {page} state after commit");
            assert_eq!(
                q.base_address, expected_base,
                "page {page} base after commit"
            );
            assert!(
                q.region_size >= expected_size,
                "page {page} region_size {} < {expected_size}",
                q.region_size
            );
        }

        assert!(ctx.virtual_free(span_base as usize, span_size, MEM_DECOMMIT));
        for page in [59, 60, 64, 127, 129, 130] {
            let mut q = TestMemoryBasicInformation::default();
            assert_eq!(
                xmem_vquery(
                    base.cast::<u8>().add(page * PAGE_SIZE).cast_const().cast(),
                    &mut q,
                    std::mem::size_of::<TestMemoryBasicInformation>(),
                ),
                std::mem::size_of::<TestMemoryBasicInformation>()
            );
            assert_eq!(q.state, MEM_RESERVE, "page {page} state after decommit");
            assert_eq!(
                q.base_address,
                base as usize + 33 * PAGE_SIZE,
                "page {page} base after decommit"
            );
        }

        assert!(ctx.virtual_free(base as usize, 0, MEM_RELEASE));
    }

    // Verify Win32 modifier masking & copy-on-write mappings in KernelContext.
    let mod_base = ctx.virtual_alloc(
        0,
        SUBRANGE_SIZE,
        MEM_RESERVE | MEM_COMMIT,
        PAGE_READWRITE | PAGE_NOCACHE | PAGE_WRITECOMBINE,
    );
    assert_ne!(mod_base, 0);
    assert!(
        ctx.virtual_protect(mod_base, SUBRANGE_SIZE, PAGE_WRITECOPY | PAGE_GUARD)
            .is_ok()
    );
    assert!(
        ctx.virtual_protect(mod_base, SUBRANGE_SIZE, PAGE_EXECUTE_WRITECOPY)
            .is_ok()
    );
    assert!(ctx.virtual_free(mod_base, 0, MEM_RELEASE));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn xmem_working_set_statistics_layout_and_abi_refusals() {
    use std::mem::{offset_of, size_of};

    #[repr(C)]
    #[derive(Default)]
    struct TestMemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        memory_type: u32,
    }

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const RESERVE_SIZE: usize = 256 * 1024 * 1024;
    const PAGE_SIZE: usize = 65_536;
    const MAX_PAGES_PER_CALL: usize = 262_144;
    const SENTINEL: u64 = 0xDEAD_BEEF_DEAD_BEEF;

    assert_eq!(size_of::<XMemWorkingSetStatistics>(), 0x78);
    assert_eq!(
        offset_of!(XMemWorkingSetStatistics, total_physical_bytes),
        0x00
    );
    assert_eq!(
        offset_of!(XMemWorkingSetStatistics, allocated_physical_bytes),
        0x08
    );
    assert_eq!(
        offset_of!(XMemWorkingSetStatistics, allocated_virtual_bytes),
        0x10
    );
    assert_eq!(
        offset_of!(XMemWorkingSetStatistics, peak_allocated_bytes),
        0x18
    );
    assert_eq!(
        offset_of!(XMemWorkingSetStatistics, active_physical_pages),
        0x20
    );
    assert_eq!(offset_of!(XMemWorkingSetStatistics, active_mappings), 0x28);
    assert_eq!(offset_of!(XMemWorkingSetStatistics, reserved_30), 0x30);
    assert_eq!(offset_of!(XMemWorkingSetStatistics, reserved_48), 0x48);
    assert_eq!(offset_of!(XMemWorkingSetStatistics, reserved_4c), 0x4C);
    assert_eq!(offset_of!(XMemWorkingSetStatistics, reserved_50), 0x50);

    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("xmem-abi");
    let ctx = test_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);
    let reg = make_registry();
    let resolve = |name: &str| -> usize {
        reg.resolve(
            "xmem",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };

    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_vquery: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const c_void, *mut TestMemoryBasicInformation, usize) -> usize
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualQuery")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };
    let xmem_map_scatter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const *mut c_void, usize, *const u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPagesScatter")) };
    let xmem_transfer: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, usize) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemTransferMemory")) };
    let xmem_stats: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut XMemWorkingSetStatistics) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemGetWorkingSetStatistics")) };
    let xmem_tools: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> i32) =
        unsafe { std::mem::transmute(resolve("XMemIsToolsMemAvailable")) };

    unsafe {
        // Stats layout / full overwrite / accepted flags.
        let mut stats = XMemWorkingSetStatistics {
            total_physical_bytes: u64::MAX,
            allocated_physical_bytes: u64::MAX,
            allocated_virtual_bytes: u64::MAX,
            peak_allocated_bytes: u64::MAX,
            active_physical_pages: u64::MAX,
            active_mappings: u64::MAX,
            reserved_30: [u64::MAX; 3],
            reserved_48: u32::MAX,
            reserved_4c: u32::MAX,
            reserved_50: [u64::MAX; 5],
        };
        assert_eq!(xmem_stats(0x2000_000A, &mut stats), 1);
        assert_eq!(stats.total_physical_bytes, 16 * 1024 * 1024 * 1024);
        assert_eq!(stats.reserved_30, [0u64; 3]);
        assert_eq!(stats.reserved_48, 0);
        assert_eq!(stats.reserved_4c, 0);
        assert_eq!(stats.reserved_50, [0u64; 5]);
        assert_eq!(xmem_stats(0x2000_0001, &mut stats), 1);
        assert_eq!(stats.reserved_30, [0u64; 3]);
        assert_eq!(stats.reserved_48, 0);
        assert_eq!(stats.reserved_4c, 0);
        assert_eq!(stats.reserved_50, [0u64; 5]);
        assert_eq!(xmem_stats(0x2000_000A, std::ptr::null_mut()), 0);

        let base_phys = stats.allocated_physical_bytes;
        let base_pages = stats.active_physical_pages;

        // Allocate refusals leave count and output buffer untouched.
        assert_eq!(
            xmem_alloc_phys(0x180, std::ptr::null_mut(), std::ptr::null_mut()),
            0
        );
        let mut count = 1u64;
        let mut pages = [SENTINEL; 2];
        assert_eq!(xmem_alloc_phys(0x280, &mut count, std::ptr::null_mut()), 0);
        assert_eq!(count, 1);
        count = 0;
        assert_eq!(xmem_alloc_phys(0x180, &mut count, pages.as_mut_ptr()), 0);
        assert_eq!(count, 0);
        assert_eq!(pages, [SENTINEL; 2]);
        count = u64::MAX;
        assert_eq!(xmem_alloc_phys(0x180, &mut count, pages.as_mut_ptr()), 0);
        assert_eq!(count, u64::MAX);
        assert_eq!(pages, [SENTINEL; 2]);
        count = u64::MAX / 8;
        assert_eq!(xmem_alloc_phys(0x380, &mut count, pages.as_mut_ptr()), 0);
        assert_eq!(count, u64::MAX / 8);
        assert_eq!(pages, [SENTINEL; 2]);
        count = MAX_PAGES_PER_CALL as u64 + 1;
        assert_eq!(xmem_alloc_phys(0, &mut count, pages.as_mut_ptr()), 0);
        assert_eq!(count, MAX_PAGES_PER_CALL as u64 + 1);
        assert_eq!(pages, [SENTINEL; 2]);

        // Valid flags accepted with distinct nonzero u64 IDs and exact state tracking.
        let mut count = 3u64;
        let mut ids = [0u64; 3];
        assert_eq!(xmem_alloc_phys(0x180, &mut count, ids.as_mut_ptr()), 1);
        assert_eq!(count, 3);
        assert!(ids.iter().all(|&id| id != 0));
        assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);
        let mut after_alloc = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut after_alloc), 1);
        assert_eq!(
            after_alloc.allocated_physical_bytes,
            base_phys + 3 * PAGE_SIZE as u64
        );
        assert_eq!(after_alloc.active_physical_pages, base_pages + 3);
        assert_eq!(xmem_free_phys(3, ids.as_ptr()), 1);
        let mut after_free = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut after_free), 1);
        assert_eq!(after_free.allocated_physical_bytes, base_phys);
        assert_eq!(after_free.active_physical_pages, base_pages);

        for flags in [0x180u32, 0x280, 0x380] {
            let mut small_count = 2u64;
            let mut small_ids = [0u64; 2];
            assert_eq!(
                xmem_alloc_phys(flags, &mut small_count, small_ids.as_mut_ptr()),
                1
            );
            assert_eq!(small_count, 2);
            assert!(small_ids[0] != 0 && small_ids[1] != 0 && small_ids[0] != small_ids[1]);
            assert_eq!(xmem_free_phys(2, small_ids.as_ptr()), 1);
        }

        // Free refusals, unknown-ID tolerance/false return, and partial-free state consistency.
        assert_eq!(xmem_free_phys(2, std::ptr::null()), 0);
        assert_eq!(xmem_free_phys(0, std::ptr::null()), 1);
        let unknown = [u64::MAX, 0u64];
        assert_eq!(xmem_free_phys(2, unknown.as_ptr()), 0);
        let dummy = [0u64];
        assert_eq!(xmem_free_phys(MAX_PAGES_PER_CALL + 1, dummy.as_ptr()), 0);
        assert_eq!(xmem_free_phys(MAX_PAGES_PER_CALL + 1, std::ptr::null()), 0);

        let mut partial_count = 3u64;
        let mut partial_ids = [0u64; 3];
        assert_eq!(
            xmem_alloc_phys(0, &mut partial_count, partial_ids.as_mut_ptr()),
            1
        );
        let mut before_partial = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut before_partial), 1);
        let mixed = [partial_ids[0], u64::MAX, 0u64];
        assert_eq!(xmem_free_phys(3, mixed.as_ptr()), 0);
        let mut after_partial = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut after_partial), 1);
        assert_eq!(
            after_partial.allocated_physical_bytes,
            before_partial.allocated_physical_bytes - PAGE_SIZE as u64
        );
        assert_eq!(
            after_partial.active_physical_pages,
            before_partial.active_physical_pages - 1
        );
        assert_eq!(xmem_free_phys(2, partial_ids[1..].as_ptr()), 1);
        let mut after_partial_rest = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut after_partial_rest), 1);
        assert_eq!(
            after_partial_rest.allocated_physical_bytes,
            before_partial.allocated_physical_bytes - 3 * PAGE_SIZE as u64
        );
        assert_eq!(
            after_partial_rest.active_physical_pages,
            before_partial.active_physical_pages - 3
        );

        // Map refusals outside any tracked reservation must not echo the input VA.
        let mut scratch = [0u8; 64];
        let scratch_ptr = scratch.as_mut_ptr().cast::<c_void>();
        assert!(xmem_map_phys(std::ptr::null_mut(), 1, std::ptr::null()).is_null());
        assert!(xmem_map_phys(scratch_ptr, 0, std::ptr::null()).is_null());
        assert!(xmem_map_phys(scratch_ptr, MAX_PAGES_PER_CALL + 1, std::ptr::null()).is_null());
        assert!(xmem_map_phys(scratch_ptr, usize::MAX, std::ptr::null()).is_null());
        assert!(xmem_map_phys(scratch_ptr, 1, std::ptr::null()).is_null());

        // Tracked reservation for map/scatter commit, decommit, and PFN-zero unmap tests.
        let base = xmem_valloc(
            std::ptr::null_mut(),
            RESERVE_SIZE,
            MEM_RESERVE,
            0,
            PAGE_READWRITE,
        );
        assert!(!base.is_null(), "reservation must succeed");

        // Clear any stale tracked mapping entries overlapping this freshly reserved VA
        // range (XMEM_STATE is process-global across the tests in this binary).
        let reserve_pages = RESERVE_SIZE / PAGE_SIZE;
        assert_eq!(xmem_map_phys(base, reserve_pages, std::ptr::null()), base);
        let mut stats_before_maps = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_before_maps), 1);
        let base_mappings = stats_before_maps.active_mappings;

        let mut one_count = 1u64;
        let mut one_id = 0u64;
        assert_eq!(xmem_alloc_phys(0, &mut one_count, &mut one_id), 1);

        // Map with a non-NULL PageArray commits the range and tracks one mapping.
        let target = base.cast::<u8>().add(2 * PAGE_SIZE);
        let mapped = xmem_map_phys(target.cast(), 1, &one_id);
        assert_eq!(mapped, target.cast());
        target.write_volatile(0x5A);
        assert_eq!(target.read_volatile(), 0x5A);
        let mut mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                target.cast_const().cast(),
                &mut mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(mbi.state, MEM_COMMIT);
        assert_eq!(mbi.base_address, target as usize);
        let mut stats_mapped = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_mapped), 1);
        assert_eq!(stats_mapped.active_mappings, base_mappings + 1);
        assert!(xmem_map_phys(std::ptr::null_mut(), 1, &one_id).is_null());
        assert!(xmem_map_phys(scratch_ptr, 1, &one_id).is_null());

        // Map with a NULL PageArray decommits/unmaps the range while keeping the reservation.
        assert_eq!(
            xmem_map_phys(target.cast(), 1, std::ptr::null()),
            target.cast()
        );
        let mut unmap_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                target.cast_const().cast(),
                &mut unmap_mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(unmap_mbi.state, MEM_RESERVE);
        assert_eq!(unmap_mbi.allocation_base, base as usize);
        let mut stats_unmapped = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_unmapped), 1);
        assert_eq!(stats_unmapped.active_mappings, base_mappings);
        // Unmapping an already decommitted range is idempotent and succeeds.
        assert_eq!(
            xmem_map_phys(target.cast(), 1, std::ptr::null()),
            target.cast()
        );

        // Remapping with a non-NULL PageArray commits again and restores tracking.
        assert_eq!(xmem_map_phys(target.cast(), 1, &one_id), target.cast());
        target.write_volatile(0x5B);
        assert_eq!(target.read_volatile(), 0x5B);
        let mut remap_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                target.cast_const().cast(),
                &mut remap_mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(remap_mbi.state, MEM_COMMIT);
        let mut stats_remapped = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_remapped), 1);
        assert_eq!(stats_remapped.active_mappings, base_mappings + 1);
        assert_eq!(
            xmem_map_phys(target.cast(), 1, std::ptr::null()),
            target.cast()
        );

        // Multi-page map, partial unmap tracking split, then full unmap.
        let mut two_count = 2u64;
        let mut two_ids = [0u64; 2];
        assert_eq!(xmem_alloc_phys(0, &mut two_count, two_ids.as_mut_ptr()), 1);
        let partial = base.cast::<u8>().add(8 * PAGE_SIZE);
        assert_eq!(
            xmem_map_phys(partial.cast(), 2, two_ids.as_ptr()),
            partial.cast()
        );
        let mut stats_two = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_two), 1);
        assert_eq!(stats_two.active_mappings, base_mappings + 1);
        assert_eq!(
            xmem_map_phys(partial.cast(), 1, std::ptr::null()),
            partial.cast()
        );
        let mut lowered_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                partial.cast_const().cast(),
                &mut lowered_mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(lowered_mbi.state, MEM_RESERVE);
        let second_page = partial.add(PAGE_SIZE);
        let mut kept_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                second_page.cast_const().cast(),
                &mut kept_mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(kept_mbi.state, MEM_COMMIT);
        assert_eq!(kept_mbi.base_address, second_page as usize);
        assert_eq!(
            xmem_map_phys(second_page.cast(), 1, std::ptr::null()),
            second_page.cast()
        );
        let mut stats_after_partial = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_after_partial), 1);
        assert_eq!(stats_after_partial.active_mappings, base_mappings);

        // Scatter refusals.
        assert_eq!(xmem_map_scatter(std::ptr::null(), 1, std::ptr::null()), 0);
        let null_entry = [std::ptr::null_mut::<c_void>()];
        assert_eq!(
            xmem_map_scatter(null_entry.as_ptr(), 0, std::ptr::null()),
            0
        );
        assert_eq!(
            xmem_map_scatter(
                null_entry.as_ptr(),
                MAX_PAGES_PER_CALL + 1,
                std::ptr::null()
            ),
            0
        );
        assert_eq!(
            xmem_map_scatter(null_entry.as_ptr(), 1, std::ptr::null()),
            0
        );
        let outside_arr = [scratch_ptr];
        assert_eq!(
            xmem_map_scatter(outside_arr.as_ptr(), 1, std::ptr::null()),
            0
        );
        assert_eq!(xmem_map_scatter(outside_arr.as_ptr(), 1, &one_id), 0);

        // Scatter with non-NULL PageArray: nonzero PFNs commit, zero PFN unmaps.
        let s1 = base.cast::<u8>().add(4 * PAGE_SIZE);
        let s2 = base.cast::<u8>().add(5 * PAGE_SIZE);
        let s3 = base.cast::<u8>().add(6 * PAGE_SIZE);
        assert_eq!(xmem_map_phys(s2.cast(), 1, &one_id), s2.cast());
        let mut stats_before_scatter = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_before_scatter), 1);
        assert_eq!(stats_before_scatter.active_mappings, base_mappings + 1);
        let scatter_arr = [
            s1.cast::<c_void>(),
            s2.cast::<c_void>(),
            s3.cast::<c_void>(),
        ];
        let scatter_ids = [one_id, 0u64, one_id];
        assert_eq!(
            xmem_map_scatter(scatter_arr.as_ptr(), 3, scatter_ids.as_ptr()),
            1
        );
        for target in [s1, s3] {
            target.write_volatile(0x6B);
            assert_eq!(target.read_volatile(), 0x6B);
            let mut q = TestMemoryBasicInformation::default();
            assert_eq!(
                xmem_vquery(
                    target.cast_const().cast(),
                    &mut q,
                    size_of::<TestMemoryBasicInformation>(),
                ),
                size_of::<TestMemoryBasicInformation>()
            );
            assert_eq!(q.state, MEM_COMMIT);
            let target_addr = target as usize;
            assert!(
                target_addr >= q.base_address
                    && target_addr + PAGE_SIZE <= q.base_address + q.region_size,
                "scatter target {target_addr:#x} must be inside queried committed run [{:#x}, {:#x})",
                q.base_address,
                q.base_address + q.region_size
            );
        }
        let mut s2_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                s2.cast_const().cast(),
                &mut s2_mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(s2_mbi.state, MEM_RESERVE);
        let mut stats_after_scatter = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_after_scatter), 1);
        assert_eq!(stats_after_scatter.active_mappings, base_mappings + 2);

        // Scatter with NULL PageArray unmaps every listed VA (idempotent on reserved pages).
        let unmap_arr = [s1.cast::<c_void>(), s3.cast::<c_void>()];
        assert_eq!(xmem_map_scatter(unmap_arr.as_ptr(), 2, std::ptr::null()), 1);
        for target in [s1, s3] {
            let mut q = TestMemoryBasicInformation::default();
            assert_eq!(
                xmem_vquery(
                    target.cast_const().cast(),
                    &mut q,
                    size_of::<TestMemoryBasicInformation>(),
                ),
                size_of::<TestMemoryBasicInformation>()
            );
            assert_eq!(q.state, MEM_RESERVE);
        }
        assert_eq!(xmem_map_scatter(unmap_arr.as_ptr(), 2, std::ptr::null()), 1);
        let mut stats_after_scatter_unmap = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_after_scatter_unmap), 1);
        assert_eq!(stats_after_scatter_unmap.active_mappings, base_mappings);

        // Scatter with all nonzero PFNs remaps, then NULL PageArray unmaps again.
        let remap_ids = [one_id, one_id];
        assert_eq!(
            xmem_map_scatter(unmap_arr.as_ptr(), 2, remap_ids.as_ptr()),
            1
        );
        for target in [s1, s3] {
            let mut q = TestMemoryBasicInformation::default();
            assert_eq!(
                xmem_vquery(
                    target.cast_const().cast(),
                    &mut q,
                    size_of::<TestMemoryBasicInformation>(),
                ),
                size_of::<TestMemoryBasicInformation>()
            );
            assert_eq!(q.state, MEM_COMMIT);
        }
        assert_eq!(xmem_map_scatter(unmap_arr.as_ptr(), 2, std::ptr::null()), 1);

        // Partial scatter failure: earlier successful commit stays tracked/consistent.
        let pf_va = base.cast::<u8>().add(20 * PAGE_SIZE);
        let partial_commit_arr = [pf_va.cast::<c_void>(), scratch_ptr];
        let partial_commit_ids = [one_id, one_id];
        assert_eq!(
            xmem_map_scatter(partial_commit_arr.as_ptr(), 2, partial_commit_ids.as_ptr()),
            0
        );
        let mut pf_mbi = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                pf_va.cast_const().cast(),
                &mut pf_mbi,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(pf_mbi.state, MEM_COMMIT);
        let mut stats_partial_commit = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_partial_commit), 1);
        assert_eq!(stats_partial_commit.active_mappings, base_mappings + 1);

        // Partial scatter unmap failure: earlier successful unmap removes its tracked mapping.
        let pf_va2 = base.cast::<u8>().add(21 * PAGE_SIZE);
        assert_eq!(xmem_map_phys(pf_va2.cast(), 1, &one_id), pf_va2.cast());
        let partial_unmap_arr = [pf_va.cast::<c_void>(), scratch_ptr];
        assert_eq!(
            xmem_map_scatter(partial_unmap_arr.as_ptr(), 2, std::ptr::null()),
            0
        );
        let mut pf_mbi2 = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                pf_va.cast_const().cast(),
                &mut pf_mbi2,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(pf_mbi2.state, MEM_RESERVE);
        let mut pf_mbi3 = TestMemoryBasicInformation::default();
        assert_eq!(
            xmem_vquery(
                pf_va2.cast_const().cast(),
                &mut pf_mbi3,
                size_of::<TestMemoryBasicInformation>(),
            ),
            size_of::<TestMemoryBasicInformation>()
        );
        assert_eq!(pf_mbi3.state, MEM_COMMIT);
        let mut stats_partial_unmap = XMemWorkingSetStatistics::default();
        assert_eq!(xmem_stats(0x2000_000A, &mut stats_partial_unmap), 1);
        assert_eq!(stats_partial_unmap.active_mappings, base_mappings + 1);

        // Cleanup: unmap remaining tracked mapping and release the reservation.
        assert_eq!(
            xmem_map_phys(pf_va2.cast(), 1, std::ptr::null()),
            pf_va2.cast()
        );
        assert_eq!(xmem_free_phys(2, two_ids.as_ptr()), 1);
        assert_eq!(xmem_free_phys(1, &one_id), 1);
        assert!(ctx.virtual_free(base as usize, 0, MEM_RELEASE));

        // Transfer/Tools: flags=1 must not be dereferenced as a pointer; always 1.
        assert_eq!(xmem_transfer(1, 4096), 1);
        assert_eq!(xmem_transfer(0, 0), 1);
        assert_eq!(xmem_tools(), 1);
    }
}

#[test]
fn xmem_virtual_alloc_five_arg_abi_and_placeholder_lifecycle() {
    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
    const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const GRANULARITY: usize = 65_536;

    let dir = TempDir::new("xmem-placeholder");
    let ctx = test_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);
    let reg = make_registry();
    let resolve = |name: &str| -> usize {
        reg.resolve(
            "xmem",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };

    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };

    unsafe {
        // 1. Public 5-arg ABI: XMemFlags must not be interpreted as protection.
        let abi_flags = 0x21u64; // would normalize to PAGE_EXECUTE_READ if treated as protect
        let abi_buf = xmem_valloc(
            std::ptr::null_mut(),
            4 * GRANULARITY,
            MEM_RESERVE | MEM_COMMIT,
            abi_flags,
            PAGE_READONLY,
        );
        assert!(!abi_buf.is_null(), "5-arg reserve+commit must succeed");
        let abi_info = ctx
            .query_virtual_allocation(abi_buf as usize)
            .expect("5-arg allocation must be tracked");
        assert!(abi_info.committed);
        assert_eq!(
            abi_info.protection, PAGE_READONLY,
            "protection must come from the fifth argument, not XMemFlags"
        );
        assert_eq!(abi_info.allocation_size, 4 * GRANULARITY);
        assert!(ctx.virtual_free(abi_buf as usize, 0, MEM_RELEASE));
        assert_eq!(ctx.allocation_count(), 0);

        let abi_flags2 = 0x40u64; // would normalize differently if used as protect
        let abi_buf2 = xmem_valloc(
            std::ptr::null_mut(),
            GRANULARITY,
            MEM_RESERVE | MEM_COMMIT,
            abi_flags2,
            PAGE_READWRITE,
        );
        assert!(!abi_buf2.is_null());
        assert_eq!(
            ctx.query_virtual_allocation(abi_buf2 as usize)
                .expect("second 5-arg allocation must be tracked")
                .protection,
            PAGE_READWRITE
        );
        assert!(ctx.virtual_free(abi_buf2 as usize, 0, MEM_RELEASE));
        assert_eq!(ctx.allocation_count(), 0);

        // 2. Placeholder reserve and rejected placeholder combinations.
        let total = 4 * GRANULARITY;
        let base = xmem_valloc(
            std::ptr::null_mut(),
            total,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0x7,
            PAGE_NOACCESS,
        );
        assert!(!base.is_null(), "placeholder reserve must succeed");
        assert_eq!((base as usize) % GRANULARITY, 0);
        assert_eq!(ctx.allocation_count(), 1);
        let info = ctx
            .query_virtual_allocation(base as usize)
            .expect("placeholder must be tracked");
        assert_eq!(info.allocation_base, base as usize);
        assert_eq!(info.allocation_size, total);
        assert_eq!(info.region_size, total);
        assert!(!info.committed);
        assert_eq!(info.protection, PAGE_NOACCESS);

        assert!(
            xmem_valloc(
                std::ptr::null_mut(),
                total,
                MEM_RESERVE_PLACEHOLDER,
                0x7,
                PAGE_NOACCESS,
            )
            .is_null()
        );
        assert!(
            xmem_valloc(
                std::ptr::null_mut(),
                total,
                MEM_RESERVE | MEM_COMMIT | MEM_RESERVE_PLACEHOLDER,
                0x7,
                PAGE_NOACCESS,
            )
            .is_null()
        );
        assert!(
            xmem_valloc(
                std::ptr::null_mut(),
                0,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                0x7,
                PAGE_NOACCESS,
            )
            .is_null()
        );
        assert_eq!(ctx.allocation_count(), 1);

        // 3. Placeholder cannot be committed/mapped before replacement.
        let mut count = 1u64;
        let mut page_id = 0u64;
        assert_eq!(xmem_alloc_phys(0, &mut count, &mut page_id), 1);
        assert!(xmem_map_phys(base, 1, &page_id).is_null());
        let after_reject = ctx
            .query_virtual_allocation(base as usize)
            .expect("placeholder must remain tracked after rejected map");
        assert!(!after_reject.committed);
        assert_eq!(after_reject.protection, PAGE_NOACCESS);

        // 4. Split placeholder into 64 KiB + 192 KiB; reject invalid splits unchanged.
        assert!(ctx.virtual_free(
            base as usize,
            GRANULARITY,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        ));
        assert_eq!(ctx.allocation_count(), 2);
        let lower = ctx
            .query_virtual_allocation(base as usize)
            .expect("lower placeholder piece");
        assert_eq!(lower.allocation_base, base as usize);
        assert_eq!(lower.region_size, GRANULARITY);
        assert!(!lower.committed);
        assert_eq!(lower.protection, PAGE_NOACCESS);
        let upper_addr = base as usize + GRANULARITY;
        let upper = ctx
            .query_virtual_allocation(upper_addr)
            .expect("upper placeholder piece");
        assert_eq!(upper.allocation_base, upper_addr);
        assert_eq!(upper.region_size, 3 * GRANULARITY);

        assert!(!ctx.virtual_free(base as usize, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,));
        assert!(!ctx.virtual_free(
            base as usize,
            GRANULARITY + 1,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        ));
        assert!(!ctx.virtual_free(
            base as usize,
            4 * GRANULARITY,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        ));
        assert_eq!(ctx.allocation_count(), 2);
        assert_eq!(
            ctx.query_virtual_allocation(upper_addr)
                .expect("upper piece unchanged")
                .region_size,
            3 * GRANULARITY
        );

        // Split the upper 192 KiB piece into 64 KiB + 128 KiB.
        assert!(ctx.virtual_free(
            upper_addr,
            GRANULARITY,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        ));
        assert_eq!(ctx.allocation_count(), 3);
        let tail_addr = base as usize + 2 * GRANULARITY;
        assert_eq!(
            ctx.query_virtual_allocation(tail_addr)
                .expect("tail placeholder piece")
                .region_size,
            2 * GRANULARITY
        );

        // 5. Coalesce the first two 64 KiB pieces into one 128 KiB placeholder.
        assert!(ctx.virtual_free(
            base as usize,
            2 * GRANULARITY,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        ));
        assert_eq!(ctx.allocation_count(), 2);
        let merged = ctx
            .query_virtual_allocation(base as usize)
            .expect("coalesced placeholder piece");
        assert_eq!(merged.allocation_base, base as usize);
        assert_eq!(merged.region_size, 2 * GRANULARITY);
        assert!(!merged.committed);
        assert_eq!(
            ctx.query_virtual_allocation(tail_addr)
                .expect("tail piece unchanged after coalesce")
                .region_size,
            2 * GRANULARITY
        );
        assert!(!ctx.virtual_free(
            base as usize,
            GRANULARITY,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        ));
        assert!(!ctx.virtual_free(
            base as usize,
            3 * GRANULARITY,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        ));
        assert_eq!(ctx.allocation_count(), 2);

        // 6. Replace the tail placeholder piece with a normal reservation.
        let tail_ptr = tail_addr as *mut c_void;
        assert!(
            xmem_valloc(
                tail_ptr,
                GRANULARITY,
                MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_64K_PAGES,
                0x27,
                PAGE_NOACCESS,
            )
            .is_null(),
            "placeholder replacement must require exact size"
        );
        let replaced = xmem_valloc(
            tail_ptr,
            2 * GRANULARITY,
            MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_64K_PAGES,
            0x27,
            PAGE_NOACCESS,
        );
        assert_eq!(replaced, tail_ptr);
        let replaced_info = ctx
            .query_virtual_allocation(tail_addr)
            .expect("replaced piece must remain tracked");
        assert!(!replaced_info.committed);
        assert_eq!(replaced_info.protection, PAGE_NOACCESS);

        // 7. Map a physical page into the replaced piece and write/read it.
        assert_eq!(xmem_map_phys(tail_ptr, 1, &page_id), tail_ptr);
        let mapped_ptr = tail_ptr.cast::<u8>();
        mapped_ptr.write_volatile(0x5A);
        mapped_ptr.add(GRANULARITY - 1).write_volatile(0xA5);
        assert_eq!(mapped_ptr.read_volatile(), 0x5A);
        assert_eq!(mapped_ptr.add(GRANULARITY - 1).read_volatile(), 0xA5);
        let mapped_info = ctx
            .query_virtual_allocation(tail_addr)
            .expect("mapped piece must be tracked");
        assert!(mapped_info.committed);
        assert_eq!(mapped_info.protection, PAGE_READWRITE);

        // 8. Free the replaced allocation back to a placeholder.
        assert!(ctx.virtual_free(tail_addr, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,));
        assert_eq!(ctx.allocation_count(), 2);
        let back_to_placeholder = ctx
            .query_virtual_allocation(tail_addr)
            .expect("free-back placeholder piece");
        assert!(!back_to_placeholder.committed);
        assert_eq!(back_to_placeholder.protection, PAGE_NOACCESS);

        // 9. Release pieces one at a time; only the last release frees the host reservation.
        assert!(ctx.virtual_free(base as usize, 0, MEM_RELEASE));
        assert_eq!(ctx.allocation_count(), 1);
        assert!(ctx.query_virtual_allocation(tail_addr).is_some());
        assert!(ctx.virtual_free(tail_addr, 0, MEM_RELEASE));
        assert_eq!(ctx.allocation_count(), 0);
        assert!(ctx.query_virtual_allocation(tail_addr).is_none());
        assert_eq!(xmem_free_phys(1, &page_id), 1);

        // 10. Host memory remains usable after the last piece releases its reservation.
        let fresh = xmem_valloc(
            std::ptr::null_mut(),
            GRANULARITY,
            MEM_RESERVE | MEM_COMMIT,
            0x3,
            PAGE_READWRITE,
        );
        assert!(!fresh.is_null());
        fresh.cast::<u8>().write_volatile(0x77);
        assert_eq!(fresh.cast::<u8>().read_volatile(), 0x77);
        assert!(ctx.virtual_free(fresh as usize, 0, MEM_RELEASE));
        assert_eq!(ctx.allocation_count(), 0);
    }
}

#[test]
fn ucrt_vsscanf_and_vswscanf_pointer_width_and_length_modifiers() {
    let reg = make_registry();
    let resolve = |dll: &str, name: &str| {
        reg.resolve(
            dll,
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing {dll}!{name}"))
    };

    let vsnprintf_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *mut u8, usize, usize, *const u8, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vsnprintf_s")) };
    let vsprintf: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *mut u8, usize, *const u8, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vsprintf")) };
    let vsscanf: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *const u8, usize, *const u8, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vsscanf")) };
    let vswscanf: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *const u16, usize, *const u16, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vswscanf")) };

    unsafe {
        // 1. %p round-trip via __stdio_common_vsnprintf_s and __stdio_common_vsprintf.
        let original_ptr: usize = 0x0000_007F_CAFE_BABE;
        let fmt_args = [original_ptr];
        let mut pbuf = [0u8; 64];
        let n_sn = vsnprintf_s(
            0,
            pbuf.as_mut_ptr(),
            pbuf.len(),
            usize::MAX,
            b"%p\0".as_ptr(),
            0,
            fmt_args.as_ptr(),
        );
        assert_eq!(n_sn, 16);
        assert_eq!(&pbuf[..16], b"0000007FCAFEBABE");
        let mut scanned_ptr: usize = 0;
        let out = [(&raw mut scanned_ptr) as usize];
        assert_eq!(
            vsscanf(
                0,
                pbuf.as_ptr(),
                pbuf.len(),
                b"%p\0".as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, original_ptr);

        let mut pbuf2 = [0u8; 64];
        let n_sp = vsprintf(
            0,
            pbuf2.as_mut_ptr(),
            pbuf2.len(),
            b"%p\0".as_ptr(),
            0,
            fmt_args.as_ptr(),
        );
        assert_eq!(n_sp, 16);
        scanned_ptr = 0;
        assert_eq!(
            vsscanf(
                0,
                pbuf2.as_ptr(),
                usize::MAX,
                b"%p\0".as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, original_ptr);

        // 2. %p with trailing delimiter (both standalone and multi-field).
        let delimited = b"0000007FCAFEBABE,14532,0:tag\0";
        scanned_ptr = 0;
        assert_eq!(
            vsscanf(
                0,
                delimited.as_ptr(),
                usize::MAX,
                b"%p\0".as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, original_ptr);

        scanned_ptr = 0;
        let mut f1 = -1i32;
        let mut f2 = -1i32;
        let mut tag = [0xAAu8; 16];
        let multi_args = [
            (&raw mut scanned_ptr) as usize,
            (&raw mut f1) as usize,
            (&raw mut f2) as usize,
            tag.as_mut_ptr() as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                delimited.as_ptr(),
                usize::MAX,
                b"%p,%d,%d:%s\0".as_ptr(),
                0,
                multi_args.as_ptr()
            ),
            4
        );
        assert_eq!(scanned_ptr, original_ptr);
        assert_eq!(f1, 14532);
        assert_eq!(f2, 0);
        assert_eq!(&tag[..4], b"tag\0");

        // 3. Prefixes (0x/0X), mixed hex case, leading whitespace, "0", and "0x" edge cases.
        for (input, expected) in [
            (&b"   0x1234abCD\0"[..], 0x1234_ABCDusize),
            (&b"\t0XdeadBEEF\0"[..], 0xDEAD_BEEFusize),
            (&b"0\0"[..], 0usize),
        ] {
            scanned_ptr = 0x5555;
            assert_eq!(
                vsscanf(
                    0,
                    input.as_ptr(),
                    usize::MAX,
                    b"%p\0".as_ptr(),
                    0,
                    out.as_ptr()
                ),
                1
            );
            assert_eq!(scanned_ptr, expected);
        }

        // "0x" / "0xG" / "0X" without following hex digit must match 0 and leave 'x'/'X' unconsumed.
        for (input, expected_ch) in [
            (&b"0x\0"[..], b'x'),
            (&b"0xG\0"[..], b'x'),
            (&b"0X\0"[..], b'X'),
        ] {
            scanned_ptr = 0x9999;
            let mut ch = 0u8;
            let pair = [(&raw mut scanned_ptr) as usize, (&raw mut ch) as usize];
            assert_eq!(
                vsscanf(
                    0,
                    input.as_ptr(),
                    usize::MAX,
                    b"%p%c\0".as_ptr(),
                    0,
                    pair.as_ptr()
                ),
                2
            );
            assert_eq!(scanned_ptr, 0);
            assert_eq!(ch, expected_ch);
        }

        // 4. >16 hex digits must not silently become 0; leading zeros still parse accurately.
        scanned_ptr = 0;
        assert_eq!(
            vsscanf(
                0,
                b"10000000000000000\0".as_ptr(),
                usize::MAX,
                b"%p\0".as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, usize::MAX);

        scanned_ptr = 0;
        assert_eq!(
            vsscanf(
                0,
                b"0000000000000000ABCD\0".as_ptr(),
                usize::MAX,
                b"%p\0".as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, 0xABCD);

        // 5. Assignment suppression (%*p).
        scanned_ptr = 0;
        assert_eq!(
            vsscanf(
                0,
                b"0xDEAD 0xBEEF\0".as_ptr(),
                usize::MAX,
                b"%*p %p\0".as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, 0xBEEF);

        // 6. Malformed non-hex / signed pointer input returns 0; empty input returns EOF (-1), without clobbering.
        let sentinel: usize = 0x1122_3344_5566_7788;
        for (bad, expected_ret) in [
            (&b"not_a_ptr\0"[..], 0),
            (&b"\0"[..], -1),
            (&b"-1\0"[..], 0),
        ] {
            scanned_ptr = sentinel;
            assert_eq!(
                vsscanf(
                    0,
                    bad.as_ptr(),
                    usize::MAX,
                    b"%p\0".as_ptr(),
                    0,
                    out.as_ptr()
                ),
                expected_ret
            );
            assert_eq!(scanned_ptr, sentinel);
        }

        // 7. Wide __stdio_common_vswscanf with L"%p".
        let w_input: Vec<u16> = "0000007FCAFEBABE,77\0".encode_utf16().collect();
        let w_fmt: Vec<u16> = "%p,%d\0".encode_utf16().collect();
        scanned_ptr = 0;
        let mut w_num = 0i32;
        let w_args = [(&raw mut scanned_ptr) as usize, (&raw mut w_num) as usize];
        assert_eq!(
            vswscanf(
                0,
                w_input.as_ptr(),
                usize::MAX,
                w_fmt.as_ptr(),
                0,
                w_args.as_ptr()
            ),
            2
        );
        assert_eq!(scanned_ptr, original_ptr);
        assert_eq!(w_num, 77);

        let w_prefixed: Vec<u16> = "  0X1234abcd\0".encode_utf16().collect();
        let w_fmt_p: Vec<u16> = "%p\0".encode_utf16().collect();
        scanned_ptr = 0;
        assert_eq!(
            vswscanf(
                0,
                w_prefixed.as_ptr(),
                usize::MAX,
                w_fmt_p.as_ptr(),
                0,
                out.as_ptr()
            ),
            1
        );
        assert_eq!(scanned_ptr, 0x1234_ABCD);

        // 8. Field widths (%4x, %2x, %2p, %3s, %8p, %4d).
        let mut hx1 = 0u32;
        let mut hx2 = 0u32;
        let hx_args = [(&raw mut hx1) as usize, (&raw mut hx2) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"0x123456\0".as_ptr(),
                usize::MAX,
                b"%4x%x\0".as_ptr(),
                0,
                hx_args.as_ptr()
            ),
            2
        );
        assert_eq!(hx1, 0x12);
        assert_eq!(hx2, 0x3456);

        let mut hx0 = 99u32;
        let mut leftover = 0u8;
        let hx2_args = [(&raw mut hx0) as usize, (&raw mut leftover) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"0x1234\0".as_ptr(),
                usize::MAX,
                b"%2x%c\0".as_ptr(),
                0,
                hx2_args.as_ptr()
            ),
            2
        );
        assert_eq!(hx0, 0);
        assert_eq!(leftover, b'x');

        scanned_ptr = 99;
        leftover = 0;
        let p2_args = [
            (&raw mut scanned_ptr) as usize,
            (&raw mut leftover) as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                b"0x1234\0".as_ptr(),
                usize::MAX,
                b"%2p%c\0".as_ptr(),
                0,
                p2_args.as_ptr()
            ),
            2
        );
        assert_eq!(scanned_ptr, 0);
        assert_eq!(leftover, b'x');

        let mut s1 = [0xAAu8; 8];
        let mut s2 = [0xAAu8; 8];
        let s_args = [s1.as_mut_ptr() as usize, s2.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"abcdef\0".as_ptr(),
                usize::MAX,
                b"%3s%s\0".as_ptr(),
                0,
                s_args.as_ptr()
            ),
            2
        );
        assert_eq!(&s1[..4], b"abc\0");
        assert_eq!(&s2[..4], b"def\0");

        let mut p_hi: usize = 0;
        let mut p_lo: usize = 0;
        let wp_args = [(&raw mut p_hi) as usize, (&raw mut p_lo) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"0011223344556677\0".as_ptr(),
                usize::MAX,
                b"%8p%8p\0".as_ptr(),
                0,
                wp_args.as_ptr()
            ),
            2
        );
        assert_eq!(p_hi, 0x0011_2233);
        assert_eq!(p_lo, 0x4455_6677);

        let mut d1 = 0i32;
        let mut d2 = 0i32;
        let d_args = [(&raw mut d1) as usize, (&raw mut d2) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"-12345\0".as_ptr(),
                usize::MAX,
                b"%4d%d\0".as_ptr(),
                0,
                d_args.as_ptr()
            ),
            2
        );
        assert_eq!(d1, -123);
        assert_eq!(d2, 45);

        // 9. Length modifiers: I64, I32, I, ll, l, h, hh, z, t, j.
        let mut v_i64 = 0i64;
        let mut v_u64 = 0u64;
        let mut v_x64 = 0u64;
        let mut v_i32_slot = 0xDEAD_BEEF_0000_0000u64;
        let mut v_l_slot = 0xCAFE_BABE_0000_0000u64;
        let mut v_ip = 0u64;
        let mut v_z = 0u64;
        let mut v_t = 0i64;
        let mut v_j = 0u64;
        let mut v_h_slot = 0xAABB_0000u32;
        let mut v_hh_slot = 0xCCDD_EE00u32;
        let lm_args = [
            (&raw mut v_i64) as usize,
            (&raw mut v_u64) as usize,
            (&raw mut v_x64) as usize,
            (&raw mut v_i32_slot) as usize,
            (&raw mut v_l_slot) as usize,
            (&raw mut v_ip) as usize,
            (&raw mut v_z) as usize,
            (&raw mut v_t) as usize,
            (&raw mut v_j) as usize,
            (&raw mut v_h_slot) as usize,
            (&raw mut v_hh_slot) as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                b"-9223372036854775808 18446744073709551615 0x123456789ABCDEF0 42 77 123456789012 9876543210 -5555555555 0xFEDCBA9876543210 513 255\0".as_ptr(),
                usize::MAX,
                b"%I64d %llu %I64x %I32u %lu %Iu %zu %td %jx %hu %hhu\0".as_ptr(),
                0,
                lm_args.as_ptr()
            ),
            11
        );
        assert_eq!(v_i64, i64::MIN);
        assert_eq!(v_u64, u64::MAX);
        assert_eq!(v_x64, 0x1234_5678_9ABC_DEF0);
        // Verify 32-bit, 16-bit, and 8-bit writes do not overwrite upper sentinel bytes.
        assert_eq!(v_i32_slot, 0xDEAD_BEEF_0000_002A);
        assert_eq!(v_l_slot, 0xCAFE_BABE_0000_004D);
        assert_eq!(v_ip, 123_456_789_012);
        assert_eq!(v_z, 9_876_543_210);
        assert_eq!(v_t, -5_555_555_555);
        assert_eq!(v_j, 0xFEDC_BA98_7654_3210);
        assert_eq!(v_h_slot, 0xAABB_0201);
        assert_eq!(v_hh_slot, 0xCCDD_EEFF);

        // 10. %o (octal) and %c (preserves leading whitespace, no NUL terminator, exact count).
        let mut oct1 = 0u32;
        let mut oct2 = 0u16;
        let mut oct3 = 0u32;
        let oct_args = [
            (&raw mut oct1) as usize,
            (&raw mut oct2) as usize,
            (&raw mut oct3) as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                b"0755 10 -1\0".as_ptr(),
                usize::MAX,
                b"%o %ho %o\0".as_ptr(),
                0,
                oct_args.as_ptr()
            ),
            3
        );
        assert_eq!(oct1, 0o755);
        assert_eq!(oct2, 0o10);
        assert_eq!(oct3, u32::MAX);

        let mut c0 = 0u8;
        let mut c4 = [0x5Au8; 5];
        let c_args = [(&raw mut c0) as usize, c4.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b" abcd\0".as_ptr(),
                usize::MAX,
                b"%c%4c\0".as_ptr(),
                0,
                c_args.as_ptr()
            ),
            2
        );
        assert_eq!(c0, b' ');
        assert_eq!(&c4, b"abcdZ");

        let mut c3 = [0x77u8; 3];
        let c3_args = [c3.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"ab\0".as_ptr(),
                usize::MAX,
                b"%3c\0".as_ptr(),
                0,
                c3_args.as_ptr()
            ),
            0
        );
        assert_eq!(c3, [0x77u8; 3]);

        // 11. %i, %x, %X "0x" prefix without digits and integer overflow clamping.
        for (input, fmt, expected_ch) in [
            (&b"0x\0"[..], &b"%i%c\0"[..], b'x'),
            (&b"0xG\0"[..], &b"%x%c\0"[..], b'x'),
            (&b"0X\0"[..], &b"%X%c\0"[..], b'X'),
        ] {
            let mut val = 99u32;
            let mut ch = 0u8;
            let pair = [(&raw mut val) as usize, (&raw mut ch) as usize];
            assert_eq!(
                vsscanf(
                    0,
                    input.as_ptr(),
                    usize::MAX,
                    fmt.as_ptr(),
                    0,
                    pair.as_ptr()
                ),
                2
            );
            assert_eq!(val, 0);
            assert_eq!(ch, expected_ch);
        }

        let mut ov_u = 0u64;
        let mut ov_neg = 0i64;
        let mut ov_pos = 0i64;
        let ov_args = [
            (&raw mut ov_u) as usize,
            (&raw mut ov_neg) as usize,
            (&raw mut ov_pos) as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                b"0x10000000000000000 -99999999999999999999 99999999999999999999\0".as_ptr(),
                usize::MAX,
                b"%llx %lld %lld\0".as_ptr(),
                0,
                ov_args.as_ptr()
            ),
            3
        );
        assert_eq!(ov_u, u64::MAX);
        assert_eq!(ov_neg, i64::MIN);
        assert_eq!(ov_pos, i64::MAX);

        // 12. Wide/narrow %c/%s/%C/%S destination semantics per UCRT rules.
        // vswscanf default: %c and %s write UTF-16 (`u16`) with wide NUL only for %s.
        let w_cs_in: Vec<u16> = "ab wide\0".encode_utf16().collect();
        let w_cs_fmt: Vec<u16> = "%2c %s\0".encode_utf16().collect();
        let mut wc2 = [0xBEEFu16; 3];
        let mut ws = [0xDEADu16; 8];
        let wcs_args = [wc2.as_mut_ptr() as usize, ws.as_mut_ptr() as usize];
        assert_eq!(
            vswscanf(
                0,
                w_cs_in.as_ptr(),
                usize::MAX,
                w_cs_fmt.as_ptr(),
                0,
                wcs_args.as_ptr()
            ),
            2
        );
        assert_eq!(wc2, [b'a' as u16, b'b' as u16, 0xBEEF]);
        assert_eq!(
            &ws[..5],
            &[b'w' as u16, b'i' as u16, b'd' as u16, b'e' as u16, 0]
        );
        assert_eq!(ws[5], 0xDEAD);

        // vsscanf with %lc and %ls writes UTF-16 (`u16`).
        let mut n_wc = [0xBEEFu16; 2];
        let mut n_ws = [0xDEADu16; 8];
        let n_lcs_args = [n_wc.as_mut_ptr() as usize, n_ws.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"X hi\0".as_ptr(),
                usize::MAX,
                b"%lc %ls\0".as_ptr(),
                0,
                n_lcs_args.as_ptr()
            ),
            2
        );
        assert_eq!(n_wc, [b'X' as u16, 0xBEEF]);
        assert_eq!(&n_ws[..3], &[b'h' as u16, b'i' as u16, 0]);
        assert_eq!(n_ws[3], 0xDEAD);

        // vswscanf with %hc and %hs writes narrow bytes (`u8`).
        let w_hcs_in: Vec<u16> = "Z ok\0".encode_utf16().collect();
        let w_hcs_fmt: Vec<u16> = "%hc %hs\0".encode_utf16().collect();
        let mut w_nc = [0xAAu8; 2];
        let mut w_ns = [0xBBu8; 8];
        let w_hcs_args = [w_nc.as_mut_ptr() as usize, w_ns.as_mut_ptr() as usize];
        assert_eq!(
            vswscanf(
                0,
                w_hcs_in.as_ptr(),
                usize::MAX,
                w_hcs_fmt.as_ptr(),
                0,
                w_hcs_args.as_ptr()
            ),
            2
        );
        assert_eq!(w_nc, [b'Z', 0xAA]);
        assert_eq!(&w_ns[..3], b"ok\0");
        assert_eq!(w_ns[3], 0xBB);

        // %C / %S invert default width.
        let mut inv_wc = [0xBEEFu16; 2];
        let mut inv_ws = [0xDEADu16; 4];
        let inv_n_args = [inv_wc.as_mut_ptr() as usize, inv_ws.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"Q ok\0".as_ptr(),
                usize::MAX,
                b"%C %S\0".as_ptr(),
                0,
                inv_n_args.as_ptr()
            ),
            2
        );
        assert_eq!(inv_wc, [b'Q' as u16, 0xBEEF]);
        assert_eq!(&inv_ws[..3], &[b'o' as u16, b'k' as u16, 0]);

        let w_inv_in: Vec<u16> = "R no\0".encode_utf16().collect();
        let w_inv_fmt: Vec<u16> = "%C %S\0".encode_utf16().collect();
        let mut inv_nc = [0xCCu8; 2];
        let mut inv_ns = [0xDDu8; 4];
        let inv_w_args = [inv_nc.as_mut_ptr() as usize, inv_ns.as_mut_ptr() as usize];
        assert_eq!(
            vswscanf(
                0,
                w_inv_in.as_ptr(),
                usize::MAX,
                w_inv_fmt.as_ptr(),
                0,
                inv_w_args.as_ptr()
            ),
            2
        );
        assert_eq!(inv_nc, [b'R', 0xCC]);
        assert_eq!(&inv_ns[..3], b"no\0");

        // Non-ASCII UTF-8 / UTF-16 boundary safety with field widths.
        let mut utf8_trunc = [0xEEu8; 8];
        let utf8_args = [utf8_trunc.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                "caf\u{00E9}\0".as_ptr(),
                usize::MAX,
                b"%4s\0".as_ptr(),
                0,
                utf8_args.as_ptr()
            ),
            1
        );
        assert_eq!(&utf8_trunc[..4], b"caf\0");

        let w_utf16_in: Vec<u16> = "caf\u{00E9}\0".encode_utf16().collect();
        let w_utf16_fmt: Vec<u16> = "%4s\0".encode_utf16().collect();
        let mut utf16_out = [0x9999u16; 8];
        let utf16_args = [utf16_out.as_mut_ptr() as usize];
        assert_eq!(
            vswscanf(
                0,
                w_utf16_in.as_ptr(),
                usize::MAX,
                w_utf16_fmt.as_ptr(),
                0,
                utf16_args.as_ptr()
            ),
            1
        );
        assert_eq!(
            &utf16_out[..5],
            &[b'c' as u16, b'a' as u16, b'f' as u16, 0x00E9, 0]
        );
    }
}

#[test]
fn ucrt_vsscanf_float_scanset_percent_n_eof_and_strtod() {
    let reg = make_registry();
    let resolve = |dll: &str, name: &str| {
        reg.resolve(
            dll,
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing {dll}!{name}"))
    };

    let vsscanf: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *const u8, usize, *const u8, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vsscanf")) };
    let vswscanf: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *const u16, usize, *const u16, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve("ucrtbase", "__stdio_common_vswscanf")) };
    let strtod: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *mut *mut u8) -> f64) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "strtod")) };
    let strtof: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *mut *mut u8) -> f32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "strtof")) };
    let errno_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> *mut i32) =
        unsafe { std::mem::transmute(resolve("ucrtbase", "_errno")) };

    unsafe {
        // 1. Tab-separated %f\t%f including negatives, scientific notation, zero, leading whitespace.
        for (input, exp_a, exp_b) in [
            (&b"1.5\t-2.25\0"[..], 1.5f32, -2.25f32),
            (&b"  \x0b0.0\t+3.5e2\0"[..], 0.0f32, 350.0f32),
            (&b"-0.0\t1.25E-2\0"[..], -0.0f32, 0.0125f32),
            (&b".5\t2.\0"[..], 0.5f32, 2.0f32),
        ] {
            let mut a = f32::NAN;
            let mut b = f32::NAN;
            let args = [(&raw mut a) as usize, (&raw mut b) as usize];
            assert_eq!(
                vsscanf(
                    0,
                    input.as_ptr(),
                    usize::MAX,
                    b"%f\t%f\0".as_ptr(),
                    0,
                    args.as_ptr()
                ),
                2
            );
            assert_eq!(a.to_bits(), exp_a.to_bits());
            assert_eq!(b.to_bits(), exp_b.to_bits());
        }

        // 2. %lf, %Lf, %F, %e, %E, %g, %G, %a, %A (decimal, hex floats, inf, -infinity, nan, nan(123)).
        let mut d_lf = 0.0f64;
        let mut d_big_l = 0.0f64;
        let mut f_e = 0.0f32;
        let mut f_g = 0.0f32;
        let mut d_a = 0.0f64;
        let mut f_inf = 0.0f32;
        let mut d_neginf = 0.0f64;
        let mut f_nan = 0.0f32;
        let mut d_nan_payload = 0.0f64;
        let mut d_neg_nan = 0.0f64;
        let f_args = [
            (&raw mut d_lf) as usize,
            (&raw mut d_big_l) as usize,
            (&raw mut f_e) as usize,
            (&raw mut f_g) as usize,
            (&raw mut d_a) as usize,
            (&raw mut f_inf) as usize,
            (&raw mut d_neginf) as usize,
            (&raw mut f_nan) as usize,
            (&raw mut d_nan_payload) as usize,
            (&raw mut d_neg_nan) as usize,
        ];
        let input = b"3.141592653589793 2.718281828459045 1.5e-3 4.25E+1 0x1.fp+3 INF -infinity NaN nan(abc_123) -nan(1)\0";
        assert_eq!(
            vsscanf(
                0,
                input.as_ptr(),
                usize::MAX,
                b"%lf %Lf %e %G %la %F %lE %g %lA %lg\0".as_ptr(),
                0,
                f_args.as_ptr()
            ),
            10
        );
        assert_eq!(d_lf, std::f64::consts::PI);
        assert_eq!(d_big_l, std::f64::consts::E);
        assert_eq!(f_e, 1.5e-3f32);
        assert_eq!(f_g, 42.5f32);
        assert_eq!(d_a, 15.5f64);
        assert!(f_inf.is_infinite() && f_inf.is_sign_positive());
        assert!(d_neginf.is_infinite() && d_neginf.is_sign_negative());
        assert!(f_nan.is_nan() && !f_nan.is_sign_negative());
        assert!(d_nan_payload.is_nan() && !d_nan_payload.is_sign_negative());
        assert!(d_neg_nan.is_nan() && d_neg_nan.is_sign_negative());

        // 3. Width limits (%4f), leading whitespace before width, suppression (%*f %f),
        //    trailing non-numeric text, and invalid exponent/hex backtracking.
        let mut w1 = 0.0f32;
        let mut w2 = 0.0f32;
        let w_args = [(&raw mut w1) as usize, (&raw mut w2) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"   12.34\0".as_ptr(),
                usize::MAX,
                b"%4f%f\0".as_ptr(),
                0,
                w_args.as_ptr()
            ),
            2
        );
        assert_eq!(w1, 12.3f32);
        assert_eq!(w2, 4.0f32);

        let mut sup_out = 0.0f32;
        let sup_args = [(&raw mut sup_out) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"9.99 4.5\0".as_ptr(),
                usize::MAX,
                b"%*f %f\0".as_ptr(),
                0,
                sup_args.as_ptr()
            ),
            1
        );
        assert_eq!(sup_out, 4.5f32);

        let mut trail_f = 0.0f32;
        let mut trail_s = [0u8; 16];
        let trail_args = [(&raw mut trail_f) as usize, trail_s.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"1.5abc\0".as_ptr(),
                usize::MAX,
                b"%f%s\0".as_ptr(),
                0,
                trail_args.as_ptr()
            ),
            2
        );
        assert_eq!(trail_f, 1.5f32);
        assert_eq!(&trail_s[..4], b"abc\0");

        for (in_s, exp_f, exp_tail) in [
            (&b"1.5e+xyz\0"[..], 1.5f32, &b"e+xyz\0"[..]),
            (&b"1.5E\0"[..], 1.5f32, &b"E\0"[..]),
            (&b"0x1.5p-\0"[..], 1.3125f32, &b"p-\0"[..]),
            (&b"0xG\0"[..], 0.0f32, &b"xG\0"[..]),
            (&b"nan(bad!\0"[..], f32::NAN, &b"(bad!\0"[..]),
        ] {
            let mut f = -1.0f32;
            let mut tail = [0u8; 16];
            let bt_args = [(&raw mut f) as usize, tail.as_mut_ptr() as usize];
            assert_eq!(
                vsscanf(
                    0,
                    in_s.as_ptr(),
                    usize::MAX,
                    b"%f%s\0".as_ptr(),
                    0,
                    bt_args.as_ptr()
                ),
                2
            );
            if exp_f.is_nan() {
                assert!(f.is_nan());
            } else {
                assert_eq!(f, exp_f);
            }
            assert_eq!(&tail[..exp_tail.len()], exp_tail);
        }

        // 4. %n (narrow bytes, length modifiers, suppressed, does not increment assigned or fail on EOF).
        let mut n_d = 0i32;
        let mut n_pos_i32 = -1i32;
        let mut n_pos_i16 = -1i16;
        let mut n_pos_i8 = -1i8;
        let mut n_pos_i64 = -1i64;
        let mut n_s = [0u8; 16];
        let n_args = [
            (&raw mut n_d) as usize,
            (&raw mut n_pos_i32) as usize,
            (&raw mut n_pos_i16) as usize,
            n_s.as_mut_ptr() as usize,
            (&raw mut n_pos_i8) as usize,
            (&raw mut n_pos_i64) as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                b"42  hi\0".as_ptr(),
                usize::MAX,
                b"%d%n%hn %*n%s%hhn%lln\0".as_ptr(),
                0,
                n_args.as_ptr()
            ),
            2
        );
        assert_eq!(n_d, 42);
        assert_eq!(n_pos_i32, 2);
        assert_eq!(n_pos_i16, 2);
        assert_eq!(&n_s[..3], b"hi\0");
        assert_eq!(n_pos_i8, 6);
        assert_eq!(n_pos_i64, 6);

        let mut eof_n = -1i32;
        let eof_n_args = [(&raw mut eof_n) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"\0".as_ptr(),
                usize::MAX,
                b"%n\0".as_ptr(),
                0,
                eof_n_args.as_ptr()
            ),
            0
        );
        assert_eq!(eof_n, 0);

        // 5. %[...] and %[^...] scansets (leading ], ranges, width, suppression, whitespace preserved).
        let mut sc_lead = [0xAAu8; 16];
        let mut sc_inv = [0xAAu8; 16];
        let mut sc_w = [0xAAu8; 16];
        let mut sc_after = [0xAAu8; 16];
        let sc_args = [
            sc_lead.as_mut_ptr() as usize,
            sc_inv.as_mut_ptr() as usize,
            sc_w.as_mut_ptr() as usize,
            sc_after.as_mut_ptr() as usize,
        ];
        assert_eq!(
            vsscanf(
                0,
                b"  ]a]b,xyz1234end\0".as_ptr(),
                usize::MAX,
                b"%[] a-b]%*[,]%[^0-9]%2[0-9]%*[0-9]%[a-z]\0".as_ptr(),
                0,
                sc_args.as_ptr()
            ),
            4
        );
        assert_eq!(&sc_lead[..7], b"  ]a]b\0");
        assert_eq!(&sc_inv[..4], b"xyz\0");
        assert_eq!(&sc_w[..3], b"12\0");
        assert_eq!(&sc_after[..4], b"end\0");

        let mut sc_inv_bracket = [0xAAu8; 16];
        let sc_ib_args = [sc_inv_bracket.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"hello]world\0".as_ptr(),
                usize::MAX,
                b"%[^]]\0".as_ptr(),
                0,
                sc_ib_args.as_ptr()
            ),
            1
        );
        assert_eq!(&sc_inv_bracket[..6], b"hello\0");

        // Unclosed scanset stops cleanly without assigning.
        let mut sc_unclosed = [0xAAu8; 8];
        let sc_u_args = [sc_unclosed.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"abc\0".as_ptr(),
                usize::MAX,
                b"%[a-z\0".as_ptr(),
                0,
                sc_u_args.as_ptr()
            ),
            0
        );
        assert_eq!(sc_unclosed[0], 0xAA);

        // Literal '-' at start/end of scanset.
        let mut sc_dash = [0xAAu8; 16];
        let sc_d_args = [sc_dash.as_mut_ptr() as usize];
        assert_eq!(
            vsscanf(
                0,
                b"-a-b1\0".as_ptr(),
                usize::MAX,
                b"%[-ab]\0".as_ptr(),
                0,
                sc_d_args.as_ptr()
            ),
            1
        );
        assert_eq!(&sc_dash[..5], b"-a-b\0");

        // 6. Wide __stdio_common_vswscanf with %f, %lf, %n (UTF-16 code units incl. surrogate pair), %[a-z].
        let w_in: Vec<u16> = "\u{1F600} 1.25\t0x1.8p+2 abc123\0".encode_utf16().collect();
        let w_fmt: Vec<u16> = "%*s %f\t%la %n%[a-z]\0".encode_utf16().collect();
        let mut wf = 0.0f32;
        let mut wd = 0.0f64;
        let mut wn = -1i32;
        let mut ws = [0xBEEFu16; 8];
        let w_args = [
            (&raw mut wf) as usize,
            (&raw mut wd) as usize,
            (&raw mut wn) as usize,
            ws.as_mut_ptr() as usize,
        ];
        assert_eq!(
            vswscanf(
                0,
                w_in.as_ptr(),
                usize::MAX,
                w_fmt.as_ptr(),
                0,
                w_args.as_ptr()
            ),
            3
        );
        assert_eq!(wf, 1.25f32);
        assert_eq!(wd, 6.0f64);
        // "\u{1F600}" (2 UTF-16 units) + " 1.25\t0x1.8p+2 " (15 UTF-16 units) = 17.
        assert_eq!(wn, 17);
        assert_eq!(&ws[..4], &[b'a' as u16, b'b' as u16, b'c' as u16, 0]);
        assert_eq!(ws[4], 0xBEEF);

        // 7. EOF (-1) vs matching failure (0) across all specifiers.
        for (input, fmt, expected) in [
            (&b"\0"[..], &b"%d\0"[..], -1),
            (&b"   \t\r\n\x0b\0"[..], &b"%d\0"[..], -1),
            (&b"abc\0"[..], &b"%d\0"[..], 0),
            (&b"\0"[..], &b"%f\0"[..], -1),
            (&b"   \0"[..], &b"%f\0"[..], -1),
            (&b"abc\0"[..], &b"%f\0"[..], 0),
            (&b"\0"[..], &b"%s\0"[..], -1),
            (&b"  \0"[..], &b"%s\0"[..], -1),
            (&b"\0"[..], &b"%c\0"[..], -1),
            (&b"\0"[..], &b"%[a-z]\0"[..], -1),
            (&b"123\0"[..], &b"%[a-z]\0"[..], 0),
            (&b"123\0"[..], &b"%*d %d\0"[..], -1),
        ] {
            let mut dummy = [0u64; 8];
            let d_args = [dummy.as_mut_ptr() as usize, dummy.as_mut_ptr() as usize];
            assert_eq!(
                vsscanf(
                    0,
                    input.as_ptr(),
                    usize::MAX,
                    fmt.as_ptr(),
                    0,
                    d_args.as_ptr()
                ),
                expected,
                "input={:?} fmt={:?}",
                std::str::from_utf8(input),
                std::str::from_utf8(fmt)
            );
        }

        // EOF after first assignment returns count (1), not -1.
        let mut first_f = 0.0f32;
        let mut second_f = 99.0f32;
        let eof_after_args = [(&raw mut first_f) as usize, (&raw mut second_f) as usize];
        assert_eq!(
            vsscanf(
                0,
                b"2.5   \0".as_ptr(),
                usize::MAX,
                b"%f %f\0".as_ptr(),
                0,
                eof_after_args.as_ptr()
            ),
            1
        );
        assert_eq!(first_f, 2.5f32);
        assert_eq!(second_f, 99.0f32);

        // 8. strtod / strtof hex floats, nan(...), overflow/underflow ERANGE, and endptr.
        let errno_p = errno_fn();
        let mut end: *mut u8 = std::ptr::null_mut();

        *errno_p = 0;
        let hx = b"  0x1.8p+3z\0";
        assert_eq!(strtod(hx.as_ptr(), &mut end), 12.0);
        assert_eq!(end.offset_from(hx.as_ptr()), 10);
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let hx_sub = b"0x1p-1074\0";
        assert_eq!(strtod(hx_sub.as_ptr(), &mut end).to_bits(), 1u64);
        assert_eq!(end.offset_from(hx_sub.as_ptr()), 9);
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let hx_half_even = b"0x1p-1075\0";
        assert_eq!(strtod(hx_half_even.as_ptr(), &mut end).to_bits(), 0u64);
        assert_eq!(*errno_p, 34); // ERANGE

        // Strictly above halfway between 0 and smallest subnormal rounds up to smallest subnormal.
        *errno_p = 0;
        let hx_above_half = b"0x1.1p-1075\0";
        assert_eq!(strtod(hx_above_half.as_ptr(), &mut end).to_bits(), 1u64);
        assert_eq!(*errno_p, 0);

        // Largest normal and tie-to-even / sticky rounding.
        *errno_p = 0;
        let hx_max = b"0x1.fffffffffffffp1023\0";
        assert_eq!(strtod(hx_max.as_ptr(), &mut end), f64::MAX);
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let hx_tie_even = b"0x1.00000000000008p0\0";
        assert_eq!(
            strtod(hx_tie_even.as_ptr(), &mut end).to_bits(),
            1.0f64.to_bits()
        );
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let hx_tie_sticky = b"0x1.0000000000000800001p0\0";
        assert_eq!(
            strtod(hx_tie_sticky.as_ptr(), &mut end).to_bits(),
            1.0f64.to_bits() + 1
        );
        assert_eq!(*errno_p, 0);

        // Subnormal rounding up into smallest normal.
        *errno_p = 0;
        let hx_sub_to_norm = b"0x1.fffffffffffffp-1023\0";
        assert_eq!(strtod(hx_sub_to_norm.as_ptr(), &mut end), f64::MIN_POSITIVE);
        assert_eq!(*errno_p, 0);

        // Leading-dot hex float.
        *errno_p = 0;
        let hx_dot = b"0x.8p1\0";
        assert_eq!(strtod(hx_dot.as_ptr(), &mut end), 1.0);
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let hx_ov = b"-0x1p1024\0";
        assert_eq!(strtod(hx_ov.as_ptr(), &mut end), f64::NEG_INFINITY);
        assert_eq!(*errno_p, 34); // ERANGE

        *errno_p = 0;
        let hx_zero_exp = b"-0x0p99999\0";
        let zv = strtod(hx_zero_exp.as_ptr(), &mut end);
        assert_eq!(zv.to_bits(), (-0.0f64).to_bits());
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let nan_s = b"-nan(tag_1)x\0";
        let nv = strtod(nan_s.as_ptr(), &mut end);
        assert!(nv.is_nan() && nv.is_sign_negative());
        assert_eq!(end.offset_from(nan_s.as_ptr()), 11);
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let f_inf_s = b"inf\0";
        assert_eq!(strtof(f_inf_s.as_ptr(), &mut end), f32::INFINITY);
        assert_eq!(*errno_p, 0);

        *errno_p = 0;
        let f_ov_s = b"0x1p200\0";
        assert_eq!(strtof(f_ov_s.as_ptr(), &mut end), f32::INFINITY);
        assert_eq!(*errno_p, 34); // ERANGE

        *errno_p = 0;
        let f_uf_s = b"0x1p-200\0";
        assert_eq!(strtof(f_uf_s.as_ptr(), &mut end).to_bits(), 0u32);
        assert_eq!(*errno_p, 34); // ERANGE

        *errno_p = 0;
        let dec_uf_s = b"-1e-400\0";
        assert_eq!(
            strtod(dec_uf_s.as_ptr(), &mut end).to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(*errno_p, 34); // ERANGE
    }
}

#[test]
fn xg_xs_abi_layouts_vtable_slots_copy_tiling_and_swizzle() {
    use nyxia_hle::gamecore::{XGMipLevelLayout, XGPlaneLayout};

    const S_OK: i32 = 0;
    const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
    const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;

    // Public struct size & offset checks.
    assert_eq!(std::mem::size_of::<XGResourceDesc>(), 0x38);
    assert_eq!(std::mem::size_of::<XGMipLevelLayout>(), 0x70);
    assert_eq!(std::mem::size_of::<XGPlaneLayout>(), 0x6C8);
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, usage), 0x00);
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, size_bytes), 0x08);
    assert_eq!(
        std::mem::offset_of!(XGPlaneLayout, array_slice_stride_bytes),
        0x10
    );
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, base_offset_bytes), 0x18);
    assert_eq!(
        std::mem::offset_of!(XGPlaneLayout, base_alignment_bytes),
        0x20
    );
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, bytes_per_element), 0x28);
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, num_standard_mips), 0x2C);
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, num_packed_mips), 0x30);
    assert_eq!(std::mem::offset_of!(XGPlaneLayout, mip_layout), 0x38);
    assert_eq!(std::mem::size_of::<XGResourceLayout>(), 0x1B40);
    assert_eq!(std::mem::offset_of!(XGResourceLayout, size_bytes), 0x00);
    assert_eq!(
        std::mem::offset_of!(XGResourceLayout, base_alignment_bytes),
        0x08
    );
    assert_eq!(std::mem::offset_of!(XGResourceLayout, mip_levels), 0x10);
    assert_eq!(std::mem::offset_of!(XGResourceLayout, planes), 0x14);
    assert_eq!(std::mem::offset_of!(XGResourceLayout, plane), 0x18);
    assert_eq!(std::mem::offset_of!(XGResourceLayout, dimension), 0x1B38);
    assert_eq!(std::mem::size_of::<XGPackedMipInfo>(), 12);
    assert_eq!(std::mem::size_of::<XGTileShape>(), 12);
    assert_eq!(std::mem::size_of::<XGSubresourceTiling>(), 12);

    let reg = make_registry();
    let resolve = |module: &str, name: &str| -> usize {
        reg.resolve(
            module,
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing {module}!{name}"))
    };

    type CreateFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const XGResourceDesc, *mut *mut c_void) -> i32
    );
    type SuggestFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const XGResourceDesc, u32, *mut u32) -> i32);
    type AddRefFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    type GetLayoutFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut XGResourceLayout) -> i32);
    type GetSizeFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);
    type GetAlignFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64);
    type GetMipOffFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> u64);
    type GetTexelOffFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, u64, u32, u32, u32, *mut u32) -> u64
    );
    type GetTexelCoordFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u64,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
            *mut u32,
            *mut u32,
        ) -> i32
    );
    type CopyIntoFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    );
    type CopyFromFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    );
    type GetTilingFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut u32,
            *mut XGPackedMipInfo,
            *mut XGTileShape,
            *mut u32,
            u32,
            *mut XGSubresourceTiling,
        ) -> i32
    );
    type GetViewDescFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32);
    type IsTiledFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32);
    type GetSwizzleInfoFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32);

    let xg_create: CreateFn =
        unsafe { std::mem::transmute(resolve("xg_xs", "XGCreateTextureComputer")) };
    let xg_suggest: SuggestFn =
        unsafe { std::mem::transmute(resolve("xg_xs", "XGSuggestSwizzleMode")) };

    struct Vtbl {
        add_ref: AddRefFn,
        release: ReleaseFn,
        get_layout: GetLayoutFn,
        get_size: GetSizeFn,
        get_align: GetAlignFn,
        get_mip_off: GetMipOffFn,
        get_texel_off: GetTexelOffFn,
        get_texel_coord: GetTexelCoordFn,
        copy_into: CopyIntoFn,
        copy_from: CopyFromFn,
        get_tiling: GetTilingFn,
        get_view_desc: GetViewDescFn,
        is_tiled: IsTiledFn,
        get_swizzle_info: GetSwizzleInfoFn,
    }

    unsafe fn load_vtbl(comp: *mut c_void) -> Vtbl {
        let vt = unsafe { *(comp as *const *const usize) };
        unsafe {
            Vtbl {
                add_ref: std::mem::transmute::<usize, AddRefFn>(*vt.add(0)),
                release: std::mem::transmute::<usize, ReleaseFn>(*vt.add(1)),
                get_layout: std::mem::transmute::<usize, GetLayoutFn>(*vt.add(2)),
                get_size: std::mem::transmute::<usize, GetSizeFn>(*vt.add(3)),
                get_align: std::mem::transmute::<usize, GetAlignFn>(*vt.add(4)),
                get_mip_off: std::mem::transmute::<usize, GetMipOffFn>(*vt.add(5)),
                get_texel_off: std::mem::transmute::<usize, GetTexelOffFn>(*vt.add(6)),
                get_texel_coord: std::mem::transmute::<usize, GetTexelCoordFn>(*vt.add(7)),
                copy_into: std::mem::transmute::<usize, CopyIntoFn>(*vt.add(8)),
                copy_from: std::mem::transmute::<usize, CopyFromFn>(*vt.add(9)),
                get_tiling: std::mem::transmute::<usize, GetTilingFn>(*vt.add(10)),
                get_view_desc: std::mem::transmute::<usize, GetViewDescFn>(*vt.add(11)),
                is_tiled: std::mem::transmute::<usize, IsTiledFn>(*vt.add(12)),
                get_swizzle_info: std::mem::transmute::<usize, GetSwizzleInfoFn>(*vt.add(13)),
            }
        }
    }

    unsafe {
        // Null checks on creation and suggest.
        let mut comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(std::ptr::null(), &mut comp), E_INVALIDARG);
        let dummy = XGResourceDesc::default();
        assert_eq!(xg_create(&dummy, std::ptr::null_mut()), E_INVALIDARG);
        let mut suggested = 0u32;
        assert_eq!(
            xg_suggest(std::ptr::null(), 0, &mut suggested),
            E_INVALIDARG
        );
        assert_eq!(xg_suggest(&dummy, 0, std::ptr::null_mut()), E_INVALIDARG);

        // XGSuggestSwizzleMode rules.
        let buf_desc = XGResourceDesc {
            dimension: 1,
            width: 1024,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            ..XGResourceDesc::default()
        };
        assert_eq!(xg_suggest(&buf_desc, 0, &mut suggested), S_OK);
        assert_eq!(suggested, 0x100);

        let tex1d_desc = XGResourceDesc {
            dimension: 2,
            width: 256,
            height: 99, // ignored for 1D
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            ..XGResourceDesc::default()
        };
        assert_eq!(xg_suggest(&tex1d_desc, 0, &mut suggested), S_OK);
        assert_eq!(suggested, 0x100);

        let tex2d_desc = XGResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 0, // full mip chain -> 9 mips
            format: 28,    // R8G8B8A8_UNORM
            sample_count: 1,
            tile_mode: 0x102,
            ..XGResourceDesc::default()
        };
        assert_eq!(xg_suggest(&tex2d_desc, 0, &mut suggested), S_OK);
        assert_eq!(suggested, 0x102);
        assert_eq!(xg_suggest(&tex2d_desc, 1, &mut suggested), S_OK);
        assert_eq!(suggested, 0x100);
        let row_major_desc = XGResourceDesc {
            tile_mode: 1,
            ..tex2d_desc
        };
        assert_eq!(xg_suggest(&row_major_desc, 0, &mut suggested), S_OK);
        assert_eq!(suggested, 0x100);

        // Slot 0 = AddRef, slot 1 = Release, slot 2 = GetResourceLayout (no UAF!).
        assert_eq!(xg_create(&tex2d_desc, &mut comp), S_OK);
        let vt = load_vtbl(comp);
        assert_eq!((vt.add_ref)(comp), 2);
        let mut layout = XGResourceLayout::default();
        assert_eq!((vt.get_layout)(comp, &mut layout), S_OK);
        assert_eq!((vt.get_layout)(comp, std::ptr::null_mut()), E_INVALIDARG);
        assert_eq!(
            (vt.get_layout)(std::ptr::null_mut(), &mut layout),
            E_INVALIDARG
        );
        assert_eq!(layout.dimension, 3);
        assert_eq!(layout.mip_levels, 9);
        assert_eq!(layout.planes, 1);
        assert_eq!(layout.plane[0].usage, 1);
        assert_eq!(layout.plane[0].bytes_per_element, 4);
        assert_eq!(layout.plane[0].num_standard_mips, 2);
        assert_eq!(layout.plane[0].num_packed_mips, 7);
        assert_eq!(layout.base_alignment_bytes, 65_536);
        assert_eq!((vt.get_align)(comp), 65_536);
        // Full 256x256 RGBA8 mip chain = 349_524 bytes -> 393_216 (6 * 64 KiB) aligned.
        assert_eq!(layout.plane[0].size_bytes, 349_524);
        assert_eq!(layout.size_bytes, 393_216);
        assert_eq!((vt.get_size)(comp), 393_216);
        assert_eq!((vt.get_mip_off)(comp, 0, 0), 0);
        assert_eq!((vt.get_mip_off)(comp, 0, 1), 256 * 256 * 4);
        assert_eq!(layout.plane[0].mip_layout[8].size_bytes, 4);
        // Trailing slots 11..=13 safe defaults.
        assert_eq!((vt.get_view_desc)(comp, 0, std::ptr::null_mut()), E_NOTIMPL);
        assert_eq!((vt.is_tiled)(comp), 0);
        assert_eq!(
            (vt.get_swizzle_info)(comp, 0, std::ptr::null_mut()),
            E_NOTIMPL
        );
        // Null-this safety across slots.
        assert_eq!((vt.add_ref)(std::ptr::null_mut()), 0);
        assert_eq!((vt.release)(std::ptr::null_mut()), 0);
        assert_eq!((vt.get_size)(std::ptr::null_mut()), 0);
        assert_eq!((vt.get_align)(std::ptr::null_mut()), 0);
        assert_eq!((vt.get_mip_off)(std::ptr::null_mut(), 0, 0), 0);
        let mut null_bit_pos = 7u32;
        assert_eq!(
            (vt.get_texel_off)(std::ptr::null_mut(), 0, 0, 0, 0, 0, 0, &mut null_bit_pos,),
            0
        );
        assert_eq!(null_bit_pos, 0);
        assert_eq!(
            (vt.get_texel_coord)(
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vt.copy_into)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                0,
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vt.copy_from)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0,
                0,
                std::ptr::null(),
                0,
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vt.get_tiling)(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vt.get_view_desc)(std::ptr::null_mut(), 0, std::ptr::null_mut()),
            E_NOTIMPL
        );
        assert_eq!((vt.is_tiled)(std::ptr::null_mut()), 0);
        assert_eq!(
            (vt.get_swizzle_info)(std::ptr::null_mut(), 0, std::ptr::null_mut()),
            E_NOTIMPL
        );

        // GetResourceTiling for 256x256 RGBA8 (9 mips, tile shape 128x128x1).
        let mut num_tiles = 0u32;
        let mut packed = XGPackedMipInfo::default();
        let mut shape = XGTileShape::default();
        let mut count = 0u32;
        assert_eq!(
            (vt.get_tiling)(
                comp,
                &mut num_tiles,
                &mut packed,
                &mut shape,
                &mut count,
                0,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(
            shape,
            XGTileShape {
                width_in_texels: 128,
                height_in_texels: 128,
                depth_in_texels: 1
            }
        );
        assert_eq!(packed.num_standard_mips, 2); // 256x256 (2x2=4 tiles) and 128x128 (1x1=1 tile)
        assert_eq!(packed.num_packed_mips, 7);
        assert_eq!(packed.start_tile_index_in_overall_resource, 0);
        assert_eq!(packed.num_tiles_for_packed_mips, 1);
        assert_eq!(num_tiles, 6);
        assert_eq!(count, 9);

        let mut sr_tilings = [XGSubresourceTiling::default(); 3];
        let mut cap = 3u32;
        assert_eq!(
            (vt.get_tiling)(
                comp,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut cap,
                1,
                sr_tilings.as_mut_ptr(),
            ),
            S_OK
        );
        assert_eq!(cap, 3);
        // Subresource 1 = mip 1 (128x128): 1x1x1 tile at offset 1 (after 1 packed tail tile).
        assert_eq!(
            sr_tilings[0],
            XGSubresourceTiling {
                width_in_tiles: 1,
                height_in_tiles: 1,
                depth_in_tiles: 1,
                start_tile_index_in_overall_resource: 1,
            }
        );
        // Subresource 2 = mip 2 (64x64): packed.
        assert_eq!(sr_tilings[1].start_tile_index_in_overall_resource, u32::MAX);
        // Release twice -> freed cleanly.
        assert_eq!((vt.release)(comp), 1);
        assert_eq!((vt.release)(comp), 0);

        // Buffer (dimension == 1) layout + CopyInto/CopyFrom round-trip.
        let mut bcomp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&buf_desc, &mut bcomp), S_OK);
        let bvt = load_vtbl(bcomp);
        let mut blayout = XGResourceLayout::default();
        assert_eq!((bvt.get_layout)(bcomp, &mut blayout), S_OK);
        assert_eq!(blayout.dimension, 1);
        assert_eq!(blayout.mip_levels, 1);
        assert_eq!(blayout.planes, 1);
        assert_eq!(blayout.plane[0].usage, 1);
        assert_eq!(blayout.plane[0].bytes_per_element, 1);
        assert_eq!(blayout.plane[0].num_standard_mips, 1);
        assert_eq!(blayout.plane[0].num_packed_mips, 0);
        assert_eq!(blayout.size_bytes, 65_536);
        let mut b_backing = vec![0u8; blayout.size_bytes as usize];
        let b_src: Vec<u8> = (0..1024).map(|i| (i * 7) as u8).collect();
        let mut b_dst = vec![0u8; 1024];
        assert_eq!(
            (bvt.copy_into)(
                bcomp,
                b_backing.as_mut_ptr().cast(),
                0,
                0,
                b_src.as_ptr().cast(),
                0,
                0
            ),
            S_OK
        );
        assert_eq!(
            (bvt.copy_from)(
                bcomp,
                b_dst.as_mut_ptr().cast(),
                0,
                0,
                0,
                b_backing.as_ptr().cast(),
                0,
                0
            ),
            S_OK
        );
        assert_eq!(b_src, b_dst);
        assert_eq!(
            (bvt.copy_from)(
                bcomp,
                b_dst.as_mut_ptr().cast(),
                0,
                0,
                1,
                b_backing.as_ptr().cast(),
                0,
                0
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (bvt.copy_into)(
                bcomp,
                b_backing.as_mut_ptr().cast(),
                1,
                0,
                b_src.as_ptr().cast(),
                0,
                0
            ),
            E_INVALIDARG
        );
        assert_eq!((bvt.release)(bcomp), 0);

        // Texture1D (dimension == 2) forces height = 1 and accepts cpu_row_pitch == 0.
        let mut t1comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&tex1d_desc, &mut t1comp), S_OK);
        let t1vt = load_vtbl(t1comp);
        let mut t1layout = XGResourceLayout::default();
        assert_eq!((t1vt.get_layout)(t1comp, &mut t1layout), S_OK);
        assert_eq!(t1layout.plane[0].mip_layout[0].padded_height_elements, 1);
        let mut t1_backing = vec![0u8; t1layout.size_bytes as usize];
        let t1_src: Vec<u8> = (0..(256 * 4)).map(|i| (i % 251) as u8).collect();
        let mut t1_dst = vec![0u8; t1_src.len()];
        assert_eq!(
            (t1vt.copy_into)(
                t1comp,
                t1_backing.as_mut_ptr().cast(),
                0,
                0,
                t1_src.as_ptr().cast(),
                0,
                0,
            ),
            S_OK
        );
        assert_eq!(
            (t1vt.copy_from)(
                t1comp,
                t1_dst.as_mut_ptr().cast(),
                0,
                0,
                0,
                t1_backing.as_ptr().cast(),
                0,
                0,
            ),
            S_OK
        );
        assert_eq!(t1_src, t1_dst);
        assert_eq!((t1vt.release)(t1comp), 0);

        // Texture2D array (linear layout = 0x100 -> 256-byte pitch alignment) + Copy round-trip.
        let arr_desc = XGResourceDesc {
            dimension: 3,
            alignment: 65_536,
            width: 30,
            height: 12,
            depth_or_array_size: 3,
            mip_levels: 2,
            format: 28, // 4 B/px -> mip0 row=120 -> pitch=256; mip1 15x6 row=60 -> pitch=256
            sample_count: 1,
            tile_mode: 0x100,
            ..XGResourceDesc::default()
        };
        let mut acomp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&arr_desc, &mut acomp), S_OK);
        let avt = load_vtbl(acomp);
        let mut alayout = XGResourceLayout::default();
        assert_eq!((avt.get_layout)(acomp, &mut alayout), S_OK);
        assert_eq!(alayout.plane[0].mip_layout[0].pitch_bytes, 256);
        assert_eq!(alayout.plane[0].mip_layout[1].pitch_bytes, 256);
        assert_eq!(alayout.plane[0].mip_layout[0].offset_bytes, 0);
        assert_eq!(alayout.plane[0].mip_layout[1].offset_bytes, 256 * 12);
        assert_eq!(
            alayout.plane[0].array_slice_stride_bytes,
            256 * 12 + 256 * 6
        );
        assert_eq!(
            alayout.plane[0].size_bytes,
            alayout.plane[0].array_slice_stride_bytes * 3
        );
        let mut a_backing = vec![0xCCu8; alayout.size_bytes as usize];
        // Test slice 2, mip 1 -> subresource = 1 + 2 * 2 = 5.
        let row_bytes = 15 * 4;
        let src_row_pitch = 80u32;
        let mut a_src = vec![0u8; src_row_pitch as usize * 6];
        for y in 0..6 {
            for b in 0..row_bytes {
                a_src[y * src_row_pitch as usize + b] = ((y * 37 + b * 3) & 0xFF) as u8;
            }
        }
        assert_eq!(
            (avt.copy_into)(
                acomp,
                a_backing.as_mut_ptr().cast(),
                0,
                5,
                a_src.as_ptr().cast(),
                src_row_pitch,
                0,
            ),
            S_OK
        );
        // Reject too-small row pitch and out-of-range subresource.
        assert_eq!(
            (avt.copy_into)(
                acomp,
                a_backing.as_mut_ptr().cast(),
                0,
                5,
                a_src.as_ptr().cast(),
                (row_bytes - 1) as u32,
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (avt.copy_into)(
                acomp,
                a_backing.as_mut_ptr().cast(),
                0,
                6,
                a_src.as_ptr().cast(),
                src_row_pitch,
                0,
            ),
            E_INVALIDARG
        );
        let mut a_dst = vec![0u8; row_bytes * 6];
        assert_eq!(
            (avt.copy_from)(
                acomp,
                a_dst.as_mut_ptr().cast(),
                0,
                5,
                0,
                a_backing.as_ptr().cast(),
                row_bytes as u32,
                0,
            ),
            S_OK
        );
        for y in 0..6 {
            assert_eq!(
                &a_dst[y * row_bytes..(y + 1) * row_bytes],
                &a_src[y * src_row_pitch as usize..y * src_row_pitch as usize + row_bytes]
            );
        }
        // Texel offset <-> coordinate round-trip on slice 2, mip 1, (x=7, y=4).
        let mut bit_pos = 7u32;
        let off = (avt.get_texel_off)(acomp, 0, 1, 7, 4, 2, 0, &mut bit_pos);
        assert_eq!(bit_pos, 0);
        let (mut op, mut om, mut ox, mut oy, mut oz, mut os) = (0u32, 0u32, 0u64, 0u64, 0u32, 0u32);
        assert_eq!(
            (avt.get_texel_coord)(
                acomp, off, &mut op, &mut om, &mut ox, &mut oy, &mut oz, &mut os
            ),
            S_OK
        );
        assert_eq!((op, om, ox, oy, oz, os), (0, 1, 7, 4, 2, 0));
        assert_eq!((avt.release)(acomp), 0);

        // Texture3D (dimension == 4) depth decays per mip + Copy round-trip.
        let t3_desc = XGResourceDesc {
            dimension: 4,
            alignment: 65_536,
            width: 8,
            height: 6,
            depth_or_array_size: 4,
            mip_levels: 2,
            format: 28,
            sample_count: 1,
            tile_mode: 0x102, // tightly packed
            ..XGResourceDesc::default()
        };
        let mut t3comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&t3_desc, &mut t3comp), S_OK);
        let t3vt = load_vtbl(t3comp);
        let mut t3layout = XGResourceLayout::default();
        assert_eq!((t3vt.get_layout)(t3comp, &mut t3layout), S_OK);
        assert_eq!(
            t3layout.plane[0].mip_layout[0].slice_2d_size_bytes,
            8 * 4 * 6
        );
        assert_eq!(t3layout.plane[0].mip_layout[0].size_bytes, 8 * 4 * 6 * 4);
        assert_eq!(
            t3layout.plane[0].mip_layout[1].slice_2d_size_bytes,
            4 * 4 * 3
        );
        assert_eq!(t3layout.plane[0].mip_layout[1].size_bytes, 4 * 4 * 3 * 2);
        let mut t3_backing = vec![0u8; t3layout.size_bytes as usize];
        let t3_src: Vec<u8> = (0..(4 * 4 * 3 * 2)).map(|i| (i * 11) as u8).collect();
        let mut t3_dst = vec![0u8; t3_src.len()];
        // Reject too-small slice pitch for 3D mip with depth > 1.
        assert_eq!(
            (t3vt.copy_into)(
                t3comp,
                t3_backing.as_mut_ptr().cast(),
                0,
                1,
                t3_src.as_ptr().cast(),
                16,
                16,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (t3vt.copy_into)(
                t3comp,
                t3_backing.as_mut_ptr().cast(),
                0,
                1,
                t3_src.as_ptr().cast(),
                16,
                48,
            ),
            S_OK
        );
        assert_eq!(
            (t3vt.copy_from)(
                t3comp,
                t3_dst.as_mut_ptr().cast(),
                0,
                1,
                0,
                t3_backing.as_ptr().cast(),
                16,
                48,
            ),
            S_OK
        );
        assert_eq!(t3_src, t3_dst);
        let mut bit_pos3 = 7u32;
        let off3 = (t3vt.get_texel_off)(t3comp, 0, 1, 2, 1, 1, 0, &mut bit_pos3);
        assert_eq!(bit_pos3, 0);
        assert_eq!(
            (t3vt.get_texel_coord)(
                t3comp, off3, &mut op, &mut om, &mut ox, &mut oy, &mut oz, &mut os
            ),
            S_OK
        );
        assert_eq!((op, om, ox, oy, oz, os), (0, 1, 2, 1, 1, 0));
        assert_eq!((t3vt.release)(t3comp), 0);

        // Dual-plane depth-stencil formats (20=D32S8, 45=D24S8, 118=D16S8) + plane 0/1 round-trip.
        for (fmt, depth_bpe) in [(20u32, 4u32), (45, 4), (118, 2)] {
            let ds_desc = XGResourceDesc {
                dimension: 3,
                alignment: 65_536,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: fmt,
                sample_count: 1,
                tile_mode: 0x102,
                ..XGResourceDesc::default()
            };
            let mut dscomp: *mut c_void = std::ptr::null_mut();
            assert_eq!(xg_create(&ds_desc, &mut dscomp), S_OK);
            let dsvt = load_vtbl(dscomp);
            let mut dslayout = XGResourceLayout::default();
            assert_eq!((dsvt.get_layout)(dscomp, &mut dslayout), S_OK);
            assert_eq!(dslayout.mip_levels, 1);
            assert_eq!(dslayout.planes, 2, "format {fmt} should expose 2 planes");
            assert_eq!(dslayout.plane[0].usage, 7);
            assert_eq!(dslayout.plane[1].usage, 8);
            assert_eq!(dslayout.plane[0].bytes_per_element, depth_bpe);
            assert_eq!(dslayout.plane[1].bytes_per_element, 1);
            assert_eq!(dslayout.plane[0].num_standard_mips, 1);
            assert_eq!(dslayout.plane[0].num_packed_mips, 0);
            assert_eq!(dslayout.plane[1].num_standard_mips, 1);
            assert_eq!(dslayout.plane[1].num_packed_mips, 0);
            assert!(
                dslayout.plane[1].base_offset_bytes >= dslayout.plane[0].size_bytes,
                "format {fmt} planes must not overlap"
            );
            assert_eq!(
                dslayout.plane[1].base_offset_bytes % dslayout.plane[1].base_alignment_bytes,
                0
            );
            let mut ds_backing = vec![0u8; dslayout.size_bytes as usize];
            let p0_src: Vec<u8> = (0..(16 * 16 * depth_bpe as usize))
                .map(|i| (i ^ 0x5A) as u8)
                .collect();
            let p1_src: Vec<u8> = (0..(16 * 16)).map(|i| (i ^ 0xA5) as u8).collect();
            let mut p0_dst = vec![0u8; p0_src.len()];
            let mut p1_dst = vec![0u8; p1_src.len()];
            assert_eq!(
                (dsvt.copy_into)(
                    dscomp,
                    ds_backing.as_mut_ptr().cast(),
                    0,
                    0,
                    p0_src.as_ptr().cast(),
                    16 * depth_bpe,
                    0
                ),
                S_OK
            );
            assert_eq!(
                (dsvt.copy_into)(
                    dscomp,
                    ds_backing.as_mut_ptr().cast(),
                    1,
                    0,
                    p1_src.as_ptr().cast(),
                    16,
                    0
                ),
                S_OK
            );
            assert_eq!(
                (dsvt.copy_from)(
                    dscomp,
                    p0_dst.as_mut_ptr().cast(),
                    0,
                    0,
                    0,
                    ds_backing.as_ptr().cast(),
                    16 * depth_bpe,
                    0
                ),
                S_OK
            );
            assert_eq!(
                (dsvt.copy_from)(
                    dscomp,
                    p1_dst.as_mut_ptr().cast(),
                    1,
                    0,
                    0,
                    ds_backing.as_ptr().cast(),
                    16,
                    0
                ),
                S_OK
            );
            assert_eq!(p0_src, p0_dst);
            assert_eq!(p1_src, p1_dst);
            assert_eq!((dsvt.release)(dscomp), 0);
        }

        // Format element sizes spot check (16B, 12B, 8B, 4B, 2B incl. 115, 1B, BC1, BC7).
        for (fmt, expected_bpe, expect_bc_tiling) in [
            (2u32, 16u32, false),
            (6, 12, false),
            (10, 8, false),
            (28, 4, false),
            (87, 4, false),
            (49, 2, false),
            (115, 2, false),
            (61, 1, false),
            (71, 8, true),
            (98, 16, true),
        ] {
            let fdesc = XGResourceDesc {
                dimension: 3,
                alignment: 65_536,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: fmt,
                sample_count: 1,
                tile_mode: 0x102,
                ..XGResourceDesc::default()
            };
            let mut fcomp: *mut c_void = std::ptr::null_mut();
            assert_eq!(xg_create(&fdesc, &mut fcomp), S_OK);
            let fvt = load_vtbl(fcomp);
            let mut flayout = XGResourceLayout::default();
            assert_eq!((fvt.get_layout)(fcomp, &mut flayout), S_OK);
            assert_eq!(
                flayout.plane[0].bytes_per_element, expected_bpe,
                "fmt={fmt}"
            );
            if expect_bc_tiling {
                let mut fshape = XGTileShape::default();
                assert_eq!(
                    (fvt.get_tiling)(
                        fcomp,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        &mut fshape,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );
                let expected_w = if expected_bpe == 8 { 512 } else { 256 };
                assert_eq!(fshape.width_in_texels, expected_w);
                assert_eq!(fshape.height_in_texels, 256);
            }
            assert_eq!((fvt.release)(fcomp), 0);
        }

        // Unaligned XGResourceDesc read test.
        let mut raw = vec![0u8; std::mem::size_of::<XGResourceDesc>() + 3];
        let unaligned_ptr = raw.as_mut_ptr().add(3) as *mut XGResourceDesc;
        std::ptr::write_unaligned(unaligned_ptr, tex2d_desc);
        let mut ucomp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(unaligned_ptr, &mut ucomp), S_OK);
        let uvt = load_vtbl(ucomp);
        assert_eq!((uvt.get_size)(ucomp), 393_216);
        assert_eq!((uvt.release)(ucomp), 0);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn call_win64_8_raw(fn_addr: usize, args: &[u64; 8]) -> u64 {
    let ret: u64;
    // SAFETY: Invokes a Win64 ABI function pointer with 8 raw 64-bit slots (4 register args
    // in rcx/rdx/r8/r9 and 4 stack args at [rsp+0x20..0x38] above the 32-byte shadow space).
    // Subtracting 0x40 preserves 16-byte stack alignment prior to `call`.
    unsafe {
        core::arch::asm!(
            "sub rsp, 0x40",
            "mov rax, [rsi + 0x20]",
            "mov [rsp + 0x20], rax",
            "mov rax, [rsi + 0x28]",
            "mov [rsp + 0x28], rax",
            "mov rax, [rsi + 0x30]",
            "mov [rsp + 0x30], rax",
            "mov rax, [rsi + 0x38]",
            "mov [rsp + 0x38], rax",
            "mov rcx, [rsi + 0x00]",
            "mov rdx, [rsi + 0x08]",
            "mov r8,  [rsi + 0x10]",
            "mov r9,  [rsi + 0x18]",
            "call rdi",
            "add rsp, 0x40",
            in("rdi") fn_addr,
            in("rsi") args.as_ptr(),
            lateout("rax") ret,
            clobber_abi("win64"),
        );
    }
    ret
}

#[test]
fn xg_xs_copy_from_sample_abi_bit_position_stale_upper_bits_and_trailing_slots() {
    const S_OK: i32 = 0;
    const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
    const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;

    let reg = make_registry();
    let xg_create: XgCreateComputerFn = unsafe {
        std::mem::transmute(
            reg.resolve(
                "xg_xs",
                &ImportSymbol::Name {
                    hint: 0,
                    name: "XGCreateTextureComputer".to_string(),
                },
            )
            .expect("missing xg_xs!XGCreateTextureComputer"),
        )
    };

    type GetLayoutFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut XGResourceLayout) -> i32);
    type GetTexelOffFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, u64, u32, u32, u32, *mut u32) -> u64
    );
    type CopyIntoFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    );
    type CopyFromFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    );
    type GetViewDescFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32);
    type IsTiledFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32);
    type GetSwizzleInfoFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32);

    // 1. Distinct 7-arg CopyIntoSubresource (slot 8) vs 8-arg CopyFromSubresource (slot 9)
    //    on a 4x MSAA 2D linear texture, including sample > 0 readback and OOB sample rejection.
    let msaa_desc = XGResourceDesc {
        dimension: 3,
        alignment: 65_536,
        width: 8,
        height: 6,
        depth_or_array_size: 2,
        mip_levels: 1,
        format: 28, // RGBA8 (4 B/px), row=32 -> pitch=256
        sample_count: 4,
        tile_mode: 0x100, // linear
        ..XGResourceDesc::default()
    };

    unsafe {
        let mut comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&msaa_desc, &mut comp), S_OK);
        let vt = *(comp as *const *const usize);
        let release: XgReleaseFn = std::mem::transmute(*vt.add(1));
        let get_layout: GetLayoutFn = std::mem::transmute(*vt.add(2));
        let get_texel_off: GetTexelOffFn = std::mem::transmute(*vt.add(6));
        let copy_into: CopyIntoFn = std::mem::transmute(*vt.add(8));
        let copy_from: CopyFromFn = std::mem::transmute(*vt.add(9));

        let mut layout = XGResourceLayout::default();
        assert_eq!(get_layout(comp, &mut layout), S_OK);
        assert_eq!(layout.mip_levels, 1);
        assert_eq!(layout.planes, 1);
        assert_eq!(layout.dimension, 3);
        assert_eq!(layout.plane[0].usage, 1);
        assert_eq!(layout.plane[0].bytes_per_element, 4);

        let ml = layout.plane[0].mip_layout[0];
        let pitch = ml.pitch_bytes as usize;
        let sample_stride = ml.slice_2d_size_bytes as usize;
        assert_eq!(pitch, 256);
        assert_eq!(sample_stride, 256 * 6);

        let row_bytes = 8 * 4;
        let mut backing = vec![0xEEu8; layout.size_bytes as usize];

        // Seed all 4 samples on array slice 1 (subresource = 1) with distinct per-sample patterns.
        let slice_base = layout.plane[0].array_slice_stride_bytes as usize;
        let expected_samples: Vec<Vec<u8>> = (0..4usize)
            .map(|sample| {
                let mut buf = vec![0u8; row_bytes * 6];
                for y in 0..6usize {
                    for x in 0..8usize {
                        let px = [
                            ((sample as u8) << 4) | (y as u8),
                            (x as u8).wrapping_mul(17).wrapping_add(sample as u8),
                            0xA0u8.wrapping_add((sample * 13 + y) as u8),
                            0xFFu8.wrapping_sub((x + sample * 7) as u8),
                        ];
                        let dst_idx = y * row_bytes + x * 4;
                        buf[dst_idx..dst_idx + 4].copy_from_slice(&px);
                        let off = get_texel_off(
                            comp,
                            0,
                            0,
                            x as u64,
                            y as u32,
                            1,
                            sample as u32,
                            std::ptr::null_mut(),
                        ) as usize;
                        assert_eq!(off, slice_base + sample * sample_stride + y * pitch + x * 4);
                        backing[off..off + 4].copy_from_slice(&px);
                    }
                }
                buf
            })
            .collect();

        // Overwrite sample 0 via 7-arg CopyIntoSubresource and verify samples 1..=3 stay intact.
        let sample0_override: Vec<u8> = (0..(row_bytes * 6))
            .map(|i| ((i * 5 + 3) & 0xFF) as u8)
            .collect();
        assert_eq!(
            copy_into(
                comp,
                backing.as_mut_ptr().cast(),
                0,
                1,
                sample0_override.as_ptr().cast(),
                row_bytes as u32,
                0,
            ),
            S_OK
        );

        let mut dst = vec![0u8; row_bytes * 6];
        assert_eq!(
            copy_from(
                comp,
                dst.as_mut_ptr().cast(),
                0,
                1,
                0,
                backing.as_ptr().cast(),
                row_bytes as u32,
                0,
            ),
            S_OK
        );
        assert_eq!(dst, sample0_override);

        for (sample, expected) in expected_samples.iter().enumerate().skip(1) {
            dst.fill(0);
            assert_eq!(
                copy_from(
                    comp,
                    dst.as_mut_ptr().cast(),
                    0,
                    1,
                    sample as u32,
                    backing.as_ptr().cast(),
                    row_bytes as u32,
                    0,
                ),
                S_OK
            );
            assert_eq!(
                &dst, expected,
                "MSAA sample {sample} readback mismatch via slot 9"
            );
        }

        // Out-of-bounds sample returns E_INVALIDARG.
        assert_eq!(
            copy_from(
                comp,
                dst.as_mut_ptr().cast(),
                0,
                1,
                4,
                backing.as_ptr().cast(),
                row_bytes as u32,
                0,
            ),
            E_INVALIDARG
        );

        // 2. GetTexelElementOffsetBytes (slot 6): sentinel bit_position zeroing on valid,
        //    null bit_position, and OOB plane/mip early-return paths.
        let mut bit_pos = 7u32;
        let valid_off = get_texel_off(comp, 0, 0, 5, 4, 1, 2, &mut bit_pos);
        assert_eq!(bit_pos, 0);
        assert_eq!(
            valid_off,
            (slice_base + 2 * sample_stride + 4 * pitch + 5 * 4) as u64
        );
        assert_eq!(
            get_texel_off(comp, 0, 0, 5, 4, 1, 2, std::ptr::null_mut()),
            valid_off
        );

        bit_pos = 7;
        assert_eq!(get_texel_off(comp, 3, 0, 0, 0, 0, 0, &mut bit_pos), 0);
        assert_eq!(bit_pos, 0, "OOB plane must still zero bit_position");

        bit_pos = 7;
        assert_eq!(get_texel_off(comp, 0, 5, 0, 0, 0, 0, &mut bit_pos), 0);
        assert_eq!(bit_pos, 0, "OOB mip must still zero bit_position");

        bit_pos = 7;
        assert_eq!(
            get_texel_off(std::ptr::null_mut(), 0, 0, 0, 0, 0, 0, &mut bit_pos),
            0
        );
        assert_eq!(bit_pos, 0, "null this must still zero bit_position");

        // 3. Raw Win64 ABI test with simulated stale non-zero upper 32 bits in u32 slots
        //    for both slot 9 (CopyFromSubresource) and slot 6 (GetTexelElementOffsetBytes).
        #[cfg(target_arch = "x86_64")]
        {
            dst.fill(0);
            let copy_from_addr = *vt.add(9);
            let raw_hr = call_win64_8_raw(
                copy_from_addr,
                &[
                    comp as u64,
                    dst.as_mut_ptr() as u64,
                    0xBAD1_0000_0000_0000u64, // plane = 0 + stale upper bits
                    0xBAD2_0000_0000_0001u64, // subresource = 1 + stale upper bits
                    0xDEAD_BEEF_0000_0002u64, // sample = 2 + stale upper bits
                    backing.as_ptr() as u64,
                    0xCAFE_0000_0000_0000u64 | (row_bytes as u64), // dst_row_pitch + stale upper bits
                    0xBABE_0000_0000_0000u64, // dst_slice_pitch = 0 + stale upper bits
                ],
            ) as i32;
            assert_eq!(raw_hr, S_OK);
            assert_eq!(dst, expected_samples[2]);

            let texel_off_addr = *vt.add(6);
            let mut raw_bit_pos = 7u32;
            let raw_off = call_win64_8_raw(
                texel_off_addr,
                &[
                    comp as u64,
                    0xBAD0_0000_0000_0000u64, // plane = 0 + stale upper bits
                    0xBAD1_0000_0000_0000u64, // mip = 0 + stale upper bits
                    5u64,                     // x = 5 (full u64)
                    0xDEAD_BEEF_0000_0004u64, // y = 4 + stale upper bits (would overflow if read as u64!)
                    0xCAFE_0000_0000_0001u64, // z = 1 + stale upper bits
                    0xBABE_0000_0000_0002u64, // sample = 2 + stale upper bits
                    (&raw mut raw_bit_pos) as u64,
                ],
            );
            assert_eq!(raw_off, valid_off);
            assert_eq!(raw_bit_pos, 0);
        }

        assert_eq!(release(comp), 0);

        // 4. Trailing slots 11..=13 across tile modes (including D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE = 2).
        for (tile_mode, expected_tiled) in [(0u32, 0i32), (1, 0), (2, 1), (0x100, 0), (0x102, 0)] {
            let desc = XGResourceDesc {
                dimension: 3,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                tile_mode,
                ..XGResourceDesc::default()
            };
            let mut tcomp: *mut c_void = std::ptr::null_mut();
            assert_eq!(xg_create(&desc, &mut tcomp), S_OK);
            let tvt = *(tcomp as *const *const usize);
            let trel: XgReleaseFn = std::mem::transmute(*tvt.add(1));
            let get_view_desc: GetViewDescFn = std::mem::transmute(*tvt.add(11));
            let is_tiled: IsTiledFn = std::mem::transmute(*tvt.add(12));
            let get_swizzle_info: GetSwizzleInfoFn = std::mem::transmute(*tvt.add(13));

            let mut dummy_out = [0u8; 64];
            assert_eq!(
                get_view_desc(tcomp, 0, dummy_out.as_mut_ptr().cast()),
                E_NOTIMPL
            );
            assert_eq!(
                is_tiled(tcomp),
                expected_tiled,
                "tile_mode={tile_mode:#x} is_tiled mismatch"
            );
            assert_eq!(
                get_swizzle_info(tcomp, 0, dummy_out.as_mut_ptr().cast()),
                E_NOTIMPL
            );
            assert_eq!(trel(tcomp), 0);
        }

        // 5. GetResourceLayout plane standard/packed mip split matches GetResourceTiling across
        //    multi-mip 2D, 2D BC7 array, 3D, and dual-plane depth-stencil.
        for desc in [
            XGResourceDesc {
                dimension: 3,
                width: 256,
                height: 256,
                depth_or_array_size: 1,
                mip_levels: 0,
                format: 28,
                sample_count: 1,
                tile_mode: 0x102,
                ..XGResourceDesc::default()
            },
            XGResourceDesc {
                dimension: 3,
                width: 512,
                height: 512,
                depth_or_array_size: 4,
                mip_levels: 10,
                format: 98,
                sample_count: 1,
                tile_mode: 0x102,
                ..XGResourceDesc::default()
            },
            XGResourceDesc {
                dimension: 4,
                width: 64,
                height: 64,
                depth_or_array_size: 32,
                mip_levels: 6,
                format: 28,
                sample_count: 1,
                tile_mode: 0x102,
                ..XGResourceDesc::default()
            },
            XGResourceDesc {
                dimension: 3,
                width: 256,
                height: 256,
                depth_or_array_size: 1,
                mip_levels: 9,
                format: 20, // D32_FLOAT_S8X24_UINT (depth 4B/px + stencil 1B/px)
                sample_count: 1,
                tile_mode: 0x102,
                ..XGResourceDesc::default()
            },
        ] {
            let (_total, packed, _shape, _tilings) = query_xg_tiling_all(xg_create, &desc);
            let mut lcomp: *mut c_void = std::ptr::null_mut();
            assert_eq!(xg_create(&desc, &mut lcomp), S_OK);
            let lvt = *(lcomp as *const *const usize);
            let lrel: XgReleaseFn = std::mem::transmute(*lvt.add(1));
            let lget_layout: GetLayoutFn = std::mem::transmute(*lvt.add(2));
            let mut lout = XGResourceLayout::default();
            assert_eq!(lget_layout(lcomp, &mut lout), S_OK);
            assert_eq!(
                lout.plane[0].num_standard_mips,
                u32::from(packed.num_standard_mips)
            );
            assert_eq!(
                lout.plane[0].num_packed_mips,
                u32::from(packed.num_packed_mips)
            );
            assert_eq!(
                lout.plane[0].num_standard_mips + lout.plane[0].num_packed_mips,
                lout.mip_levels
            );
            if desc.format == 20 {
                assert_eq!(lout.planes, 2);
                assert_eq!(lout.plane[0].usage, 7);
                assert_eq!(lout.plane[1].usage, 8);
                // 256x256 R8 stencil plane: tile 256x256 -> tail_max=(128,256) -> mip 0 standard, 8 packed.
                assert_eq!(lout.plane[1].num_standard_mips, 1);
                assert_eq!(lout.plane[1].num_packed_mips, 8);
            }
            assert_eq!(lrel(lcomp), 0);
        }
    }
}

type XgCreateComputerFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const XGResourceDesc, *mut *mut c_void) -> i32);
type XgReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
type XgGetTilingFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *mut u32,
        *mut XGPackedMipInfo,
        *mut XGTileShape,
        *mut u32,
        u32,
        *mut XGSubresourceTiling,
    ) -> i32
);

unsafe fn query_xg_tiling_all(
    xg_create: XgCreateComputerFn,
    desc: &XGResourceDesc,
) -> (u32, XGPackedMipInfo, XGTileShape, Vec<XGSubresourceTiling>) {
    const S_OK: i32 = 0;
    let mut comp: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { xg_create(desc, &mut comp) }, S_OK);
    let vt = unsafe { *(comp as *const *const usize) };
    let release: XgReleaseFn = unsafe { std::mem::transmute(*vt.add(1)) };
    let get_tiling: XgGetTilingFn = unsafe { std::mem::transmute(*vt.add(10)) };

    let mut total_tiles = 0u32;
    let mut packed = XGPackedMipInfo::default();
    let mut shape = XGTileShape::default();
    let mut count = 0u32;
    assert_eq!(
        unsafe {
            get_tiling(
                comp,
                &mut total_tiles,
                &mut packed,
                &mut shape,
                &mut count,
                0,
                std::ptr::null_mut(),
            )
        },
        S_OK
    );

    let mut tilings = vec![XGSubresourceTiling::default(); count as usize];
    let mut cap = count;
    assert_eq!(
        unsafe {
            get_tiling(
                comp,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut cap,
                0,
                tilings.as_mut_ptr(),
            )
        },
        S_OK
    );
    assert_eq!(cap, count);
    assert_eq!(unsafe { release(comp) }, 0);
    (total_tiles, packed, shape, tilings)
}

fn assert_xg_slice_partition_invariant(
    total_tiles: u32,
    packed: &XGPackedMipInfo,
    array_size: usize,
    mips: usize,
    tilings: &[XGSubresourceTiling],
) {
    assert_eq!(tilings.len(), array_size * mips);
    assert_eq!(total_tiles as usize % array_size, 0);
    let tiles_per_slice = total_tiles / array_size as u32;
    assert_eq!(tiles_per_slice * array_size as u32, total_tiles);
    let packed_per_slice = if packed.num_packed_mips > 0 {
        assert_eq!(packed.num_tiles_for_packed_mips as usize % array_size, 0);
        packed.num_tiles_for_packed_mips / array_size as u32
    } else {
        assert_eq!(packed.num_tiles_for_packed_mips, 0);
        0
    };
    assert_eq!(packed.start_tile_index_in_overall_resource, 0);

    let num_std = packed.num_standard_mips as usize;
    assert_eq!(num_std + packed.num_packed_mips as usize, mips);

    for s in 0..array_size {
        let slice_base = s as u32 * tiles_per_slice;
        let slice_end = slice_base + tiles_per_slice;
        let mut ranges = Vec::new();
        if packed_per_slice > 0 {
            ranges.push((slice_base, slice_base + packed_per_slice));
        }
        let mut prev_start = None;
        for mip in (0..num_std).rev() {
            let t = tilings[s * mips + mip];
            assert_ne!(t.start_tile_index_in_overall_resource, u32::MAX);
            let mip_tiles =
                t.width_in_tiles * u32::from(t.height_in_tiles) * u32::from(t.depth_in_tiles);
            assert!(mip_tiles > 0);
            if let Some(prev) = prev_start {
                assert!(
                    t.start_tile_index_in_overall_resource > prev,
                    "slice {s} mip {mip} must start after coarser mip"
                );
            } else {
                assert!(t.start_tile_index_in_overall_resource >= slice_base + packed_per_slice);
            }
            prev_start = Some(t.start_tile_index_in_overall_resource);
            ranges.push((
                t.start_tile_index_in_overall_resource,
                t.start_tile_index_in_overall_resource + mip_tiles,
            ));
        }
        for mip in num_std..mips {
            assert_eq!(
                tilings[s * mips + mip],
                XGSubresourceTiling {
                    width_in_tiles: 0,
                    height_in_tiles: 0,
                    depth_in_tiles: 0,
                    start_tile_index_in_overall_resource: u32::MAX,
                }
            );
        }
        ranges.sort_by_key(|r| r.0);
        let mut expected = slice_base;
        for (start, end) in ranges {
            assert_eq!(start, expected, "gap or overlap in slice {s}");
            expected = end;
        }
        assert_eq!(expected, slice_end, "slice {s} does not cover full range");
    }
}

#[test]
fn xg_get_resource_tiling_packed_tail_first_reverse_mip_order() {
    const S_OK: i32 = 0;

    let reg = make_registry();
    let resolve = |module: &str, name: &str| -> usize {
        reg.resolve(
            module,
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing {module}!{name}"))
    };

    let xg_create: XgCreateComputerFn =
        unsafe { std::mem::transmute(resolve("xg_xs", "XGCreateTextureComputer")) };

    // 1. Single-slice multi-mip 2D (256x256x1, mips=9, RGBA8).
    let tex2d_single = XGResourceDesc {
        dimension: 3,
        width: 256,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: 9,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, shape, tilings) = unsafe { query_xg_tiling_all(xg_create, &tex2d_single) };
    assert_eq!(
        shape,
        XGTileShape {
            width_in_texels: 128,
            height_in_texels: 128,
            depth_in_texels: 1,
        }
    );
    assert_eq!(total, 6);
    assert_eq!(
        packed,
        XGPackedMipInfo {
            num_standard_mips: 2,
            num_packed_mips: 7,
            _pad: [0; 2],
            num_tiles_for_packed_mips: 1,
            start_tile_index_in_overall_resource: 0,
        }
    );
    assert_eq!(tilings[1].start_tile_index_in_overall_resource, 1);
    assert_eq!(tilings[0].start_tile_index_in_overall_resource, 2);
    assert_eq!(tilings[0].width_in_tiles, 2);
    assert_eq!(tilings[0].height_in_tiles, 2);
    assert_xg_slice_partition_invariant(total, &packed, 1, 9, &tilings);

    // 2. Multi-slice 2D array (512x512x32, mips=10, BC7_UNORM=98).
    let bc7_array = XGResourceDesc {
        dimension: 3,
        width: 512,
        height: 512,
        depth_or_array_size: 32,
        mip_levels: 10,
        format: 98,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, shape, tilings) = unsafe { query_xg_tiling_all(xg_create, &bc7_array) };
    assert_eq!(
        shape,
        XGTileShape {
            width_in_texels: 256,
            height_in_texels: 256,
            depth_in_texels: 1,
        }
    );
    assert_eq!(total, 192);
    assert_eq!(
        packed,
        XGPackedMipInfo {
            num_standard_mips: 2,
            num_packed_mips: 8,
            _pad: [0; 2],
            num_tiles_for_packed_mips: 32,
            start_tile_index_in_overall_resource: 0,
        }
    );
    // Slice 0: mip 1 at 1, mip 0 at 2.
    assert_eq!(tilings[1].start_tile_index_in_overall_resource, 1);
    assert_eq!(tilings[0].start_tile_index_in_overall_resource, 2);
    // Slice 1: mip 1 at 7, mip 0 at 8.
    assert_eq!(tilings[11].start_tile_index_in_overall_resource, 7);
    assert_eq!(tilings[10].start_tile_index_in_overall_resource, 8);
    // Slice 31: mip 1 at 187, mip 0 at 188.
    assert_eq!(tilings[311].start_tile_index_in_overall_resource, 187);
    assert_eq!(tilings[310].start_tile_index_in_overall_resource, 188);
    assert_xg_slice_partition_invariant(total, &packed, 32, 10, &tilings);

    // 3. No-packed-mips multi-mip 2D (1024x1024x1, mips=3, RGBA8).
    let no_packed = XGResourceDesc {
        dimension: 3,
        width: 1024,
        height: 1024,
        depth_or_array_size: 1,
        mip_levels: 3,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &no_packed) };
    assert_eq!(total, 84);
    assert_eq!(packed.num_standard_mips, 3);
    assert_eq!(packed.num_packed_mips, 0);
    assert_eq!(packed.num_tiles_for_packed_mips, 0);
    assert_eq!(packed.start_tile_index_in_overall_resource, 0);
    assert_eq!(tilings[2].start_tile_index_in_overall_resource, 0);
    assert_eq!(tilings[1].start_tile_index_in_overall_resource, 4);
    assert_eq!(tilings[0].start_tile_index_in_overall_resource, 20);
    assert_xg_slice_partition_invariant(total, &packed, 1, 3, &tilings);

    // 4. All-packed multi-mip (64x64x1 mips=7 RGBA8) and single-mip non-square
    // (1024x128x1 mips=1 BC7, which has no mip tail on GFX10 64 KiB macro-tiled).
    let all_packed_sq = XGResourceDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 7,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &all_packed_sq) };
    assert_eq!(packed.num_standard_mips, 0);
    assert_eq!(packed.num_packed_mips, 7);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(packed.start_tile_index_in_overall_resource, 0);
    assert_eq!(total, 1);
    assert_xg_slice_partition_invariant(total, &packed, 1, 7, &tilings);

    let single_mip_nonsq = XGResourceDesc {
        dimension: 3,
        width: 1024,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 98,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &single_mip_nonsq) };
    assert_eq!(packed.num_standard_mips, 1);
    assert_eq!(packed.num_packed_mips, 0);
    assert_eq!(packed.num_tiles_for_packed_mips, 0);
    assert_eq!(packed.start_tile_index_in_overall_resource, 0);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 4,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 0,
        }
    );
    assert_eq!(total, 4);
    assert_xg_slice_partition_invariant(total, &packed, 1, 1, &tilings);

    // 5. 3D multi-mip texture (64x64x32, mips=6, RGBA8, tile shape 32x32x16).
    let tex3d = XGResourceDesc {
        dimension: 4,
        width: 64,
        height: 64,
        depth_or_array_size: 32,
        mip_levels: 6,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, shape, tilings) = unsafe { query_xg_tiling_all(xg_create, &tex3d) };
    assert_eq!(
        shape,
        XGTileShape {
            width_in_texels: 32,
            height_in_texels: 32,
            depth_in_texels: 16,
        }
    );
    assert_eq!(total, 10);
    assert_eq!(packed.num_standard_mips, 2);
    assert_eq!(packed.num_packed_mips, 4);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(packed.start_tile_index_in_overall_resource, 0);
    assert_eq!(
        tilings[1],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 2,
            height_in_tiles: 2,
            depth_in_tiles: 2,
            start_tile_index_in_overall_resource: 2,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 6, &tilings);

    // 6. Partial query across slice boundaries + null-buffer count query.
    unsafe {
        let mut comp: *mut c_void = std::ptr::null_mut();
        assert_eq!(xg_create(&bc7_array, &mut comp), S_OK);
        let vt = *(comp as *const *const usize);
        let release: XgReleaseFn = std::mem::transmute(*vt.add(1));
        let get_tiling: XgGetTilingFn = std::mem::transmute(*vt.add(10));

        // Null-buffer query from subresource 9 (slice 0 mip 9) -> 320 - 9 = 311 remaining.
        let mut remaining = 0u32;
        assert_eq!(
            get_tiling(
                comp,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut remaining,
                9,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(remaining, 311);

        // Read 3 entries crossing slice 0 -> slice 1 boundary (sr 9, sr 10, sr 11).
        let mut partial = [XGSubresourceTiling::default(); 3];
        let mut cap = 3u32;
        assert_eq!(
            get_tiling(
                comp,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut cap,
                9,
                partial.as_mut_ptr(),
            ),
            S_OK
        );
        assert_eq!(cap, 3);
        assert_eq!(partial[0].start_tile_index_in_overall_resource, u32::MAX);
        assert_eq!(partial[1].start_tile_index_in_overall_resource, 8);
        assert_eq!(partial[2].start_tile_index_in_overall_resource, 7);

        // Out-of-range start returns 0.
        let mut oob = 5u32;
        assert_eq!(
            get_tiling(
                comp,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut oob,
                320,
                partial.as_mut_ptr(),
            ),
            S_OK
        );
        assert_eq!(oob, 0);
        assert_eq!(release(comp), 0);
    }

    // 7. Buffer resource (dimension == 1) unchanged.
    let buf_desc = XGResourceDesc {
        dimension: 1,
        width: 131_072 + 1024, // 3 tiles of 64 KiB
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &buf_desc) };
    assert_eq!(total, 3);
    assert_eq!(
        packed,
        XGPackedMipInfo {
            num_standard_mips: 1,
            num_packed_mips: 0,
            _pad: [0; 2],
            num_tiles_for_packed_mips: 0,
            start_tile_index_in_overall_resource: 3,
        }
    );
    assert_eq!(
        tilings,
        vec![XGSubresourceTiling {
            width_in_tiles: 3,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 0,
        }]
    );
}

#[test]
fn xg_get_resource_tiling_gfx10_64kb_mip_tail_rules() {
    let reg = make_registry();
    let xg_create: XgCreateComputerFn = unsafe {
        std::mem::transmute(
            reg.resolve(
                "xg_xs",
                &ImportSymbol::Name {
                    hint: 0,
                    name: "XGCreateTextureComputer".to_string(),
                },
            )
            .expect("missing xg_xs!XGCreateTextureComputer"),
        )
    };

    // Expected `num_standard_mips` and `total_tiles` below match `nyxia-d3d12`'s
    // `compute_gfx10_surface_layout(Sw64KBS, ...)` (`first_mip_in_tail` and
    // `total_size / 65536` for 2D/array/all-packed-3D, and per-mip 64 KiB block
    // count for multi-mip 3D).

    // 1. Non-square wide BC7 (2048x1024, mips=9, format=98, tile=64x64 blocks, tail=(32,64)):
    //    mip 3 is 256x128 px (64x32 blocks): elem_w=64 > tail_max_w=32 -> standard 1x1 tile;
    //    mips 4..8 pack into 1 tile.
    let wide_bc7 = XGResourceDesc {
        dimension: 3,
        width: 2048,
        height: 1024,
        depth_or_array_size: 1,
        mip_levels: 9,
        format: 98,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, shape, tilings) = unsafe { query_xg_tiling_all(xg_create, &wide_bc7) };
    assert_eq!(
        shape,
        XGTileShape {
            width_in_texels: 256,
            height_in_texels: 256,
            depth_in_texels: 1,
        }
    );
    assert_eq!(
        packed,
        XGPackedMipInfo {
            num_standard_mips: 4,
            num_packed_mips: 5,
            _pad: [0; 2],
            num_tiles_for_packed_mips: 1,
            start_tile_index_in_overall_resource: 0,
        }
    );
    assert_eq!(total, 44);
    assert_eq!(
        tilings[3],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_eq!(
        tilings[2],
        XGSubresourceTiling {
            width_in_tiles: 2,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 2,
        }
    );
    assert_eq!(
        tilings[1],
        XGSubresourceTiling {
            width_in_tiles: 4,
            height_in_tiles: 2,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 4,
        }
    );
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 8,
            height_in_tiles: 4,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 12,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 9, &tilings);

    // 2. Non-square tall BC1 (2048x4096, mips=10, format=71, tile=128x64 blocks, tail=(64,64)):
    //    mip 3 is 256x512 px (64x128 blocks): elem_h=128 > tail_max_h=64 -> standard 1x2 tiles;
    //    mips 4..9 pack into 1 tile.
    let tall_bc1 = XGResourceDesc {
        dimension: 3,
        width: 2048,
        height: 4096,
        depth_or_array_size: 1,
        mip_levels: 10,
        format: 71,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, shape, tilings) = unsafe { query_xg_tiling_all(xg_create, &tall_bc1) };
    assert_eq!(
        shape,
        XGTileShape {
            width_in_texels: 512,
            height_in_texels: 256,
            depth_in_texels: 1,
        }
    );
    assert_eq!(
        packed,
        XGPackedMipInfo {
            num_standard_mips: 4,
            num_packed_mips: 6,
            _pad: [0; 2],
            num_tiles_for_packed_mips: 1,
            start_tile_index_in_overall_resource: 0,
        }
    );
    assert_eq!(total, 87);
    assert_eq!(
        tilings[3],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 2,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_eq!(
        tilings[2],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 4,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 3,
        }
    );
    assert_eq!(
        tilings[1],
        XGSubresourceTiling {
            width_in_tiles: 2,
            height_in_tiles: 8,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 7,
        }
    );
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 4,
            height_in_tiles: 16,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 23,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 10, &tilings);

    // 3. Asymmetric orientation parity (256x128 vs 128x256 RGBA8, mips=9, tile=128x128, tail=(64,128)):
    //    X-halving makes mip 1 of 256x128 (128x64) standard, while mip 1 of 128x256 (64x128) is packed.
    let wide_rgba8 = XGResourceDesc {
        dimension: 3,
        width: 256,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 9,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &wide_rgba8) };
    assert_eq!(packed.num_standard_mips, 2);
    assert_eq!(packed.num_packed_mips, 7);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 4);
    assert_eq!(
        tilings[1],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 2,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 2,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 9, &tilings);

    let tall_rgba8 = XGResourceDesc {
        dimension: 3,
        width: 128,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: 9,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &tall_rgba8) };
    assert_eq!(packed.num_standard_mips, 1);
    assert_eq!(packed.num_packed_mips, 8);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 3);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 2,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 9, &tilings);

    // 4. Single-mip tiny 2D (64x64 RGBA8 mips=1) and single-mip 3D (16x16x64 RGBA8 mips=1):
    //    single-mip surfaces have no mip tail.
    let tiny_2d_single = XGResourceDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &tiny_2d_single) };
    assert_eq!(packed.num_standard_mips, 1);
    assert_eq!(packed.num_packed_mips, 0);
    assert_eq!(packed.num_tiles_for_packed_mips, 0);
    assert_eq!(total, 1);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 0,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 1, &tilings);

    let thin_3d_single = XGResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 64,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &thin_3d_single) };
    assert_eq!(packed.num_standard_mips, 1);
    assert_eq!(packed.num_packed_mips, 0);
    assert_eq!(packed.num_tiles_for_packed_mips, 0);
    assert_eq!(total, 4);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 4,
            start_tile_index_in_overall_resource: 0,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 1, &tilings);

    // 5. `max_mips_in_tail` cap enforcement: 12 for 2D/1D thin, 10 for 3D thick.
    let cap_2d = XGResourceDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 13,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &cap_2d) };
    assert_eq!(packed.num_standard_mips, 1); // mip 0 has mips_to_end=13 > 12 -> standard
    assert_eq!(packed.num_packed_mips, 12); // mips 1..12 enter tail
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 2);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 13, &tilings);

    let cap_3d = XGResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 16,
        mip_levels: 11,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &cap_3d) };
    assert_eq!(packed.num_standard_mips, 1); // mip 0 has mips_to_end=11 > 10 -> standard
    assert_eq!(packed.num_packed_mips, 10); // mips 1..10 enter tail
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 2);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 11, &tilings);

    // Valid deep 3D mip chain (16x16x1024 RGBA8, mips=11): mip 0 stays standard (64 tiles) due to
    // max_mips_in_tail=10; mip 1 starts the tail with depth=512 -> 512/16 = 32 packed tiles.
    let cap_deep_3d = XGResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 1024,
        mip_levels: 11,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &cap_deep_3d) };
    assert_eq!(packed.num_standard_mips, 1);
    assert_eq!(packed.num_packed_mips, 10);
    assert_eq!(packed.num_tiles_for_packed_mips, 32);
    assert_eq!(total, 96);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 64,
            start_tile_index_in_overall_resource: 32,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 11, &tilings);

    // 6. Deep thin 3D mip tails (16x16x64 mips=7 and non-multiple 16x16x20 mips=5, RGBA8):
    //    mip 0 fits tail (16 <= 16 && 16 <= 32), occupying ceil(tail_depth / 16) blocks.
    let deep_3d_exact = XGResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 64,
        mip_levels: 7,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &deep_3d_exact) };
    assert_eq!(packed.num_standard_mips, 0);
    assert_eq!(packed.num_packed_mips, 7);
    assert_eq!(packed.num_tiles_for_packed_mips, 4);
    assert_eq!(total, 4);
    assert_xg_slice_partition_invariant(total, &packed, 1, 7, &tilings);

    let deep_3d_round_up = XGResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 20,
        mip_levels: 5,
        format: 28,
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &deep_3d_round_up) };
    assert_eq!(packed.num_standard_mips, 0);
    assert_eq!(packed.num_packed_mips, 5);
    assert_eq!(packed.num_tiles_for_packed_mips, 2);
    assert_eq!(total, 2);
    assert_xg_slice_partition_invariant(total, &packed, 1, 5, &tilings);

    // 7. 1D multi-mip textures (dimension=2): threshold and 12-mip thin tail cap.
    let tex1d_wide = XGResourceDesc {
        dimension: 2,
        width: 16_384,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 5,
        format: 28, // RGBA8: tw=16384, tail_max_w=8192
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &tex1d_wide) };
    assert_eq!(packed.num_standard_mips, 1);
    assert_eq!(packed.num_packed_mips, 4);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 2);
    assert_eq!(
        tilings[0],
        XGSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 1,
        }
    );
    assert_xg_slice_partition_invariant(total, &packed, 1, 5, &tilings);

    let tex1d_cap = XGResourceDesc {
        dimension: 2,
        width: 8192,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 14,
        format: 61, // R8_UNORM: tw=65536, tail_max_w=32768; mips 0..1 blocked by max_mips_in_tail=12
        sample_count: 1,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &tex1d_cap) };
    assert_eq!(packed.num_standard_mips, 2);
    assert_eq!(packed.num_packed_mips, 12);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 3);
    assert_eq!(tilings[1].start_tile_index_in_overall_resource, 1);
    assert_eq!(tilings[0].start_tile_index_in_overall_resource, 2);
    assert_xg_slice_partition_invariant(total, &packed, 1, 14, &tilings);

    // 8. Multi-sample count does not inflate packed tile count (matches standard-mip math).
    let msaa_packed = XGResourceDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 7,
        format: 28,
        sample_count: 4,
        tile_mode: 0x102,
        ..XGResourceDesc::default()
    };
    let (total, packed, _, tilings) = unsafe { query_xg_tiling_all(xg_create, &msaa_packed) };
    assert_eq!(packed.num_standard_mips, 0);
    assert_eq!(packed.num_packed_mips, 7);
    assert_eq!(packed.num_tiles_for_packed_mips, 1);
    assert_eq!(total, 1);
    assert_xg_slice_partition_invariant(total, &packed, 1, 7, &tilings);
}

#[test]
fn xmem_physical_pages_aliasing_scatter_and_query() {
    use nyxia_hle::kernel::{
        MEM_DECOMMIT, MEM_PHYSICAL, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
    };

    const PHYS_PAGE: usize = 65_536;
    const CHUNK_CROSS_PAGES: usize = 1030;

    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("xmem-phys-alias");
    let ctx = test_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);

    let registry = make_registry();
    let resolve = |name: &str| {
        registry
            .resolve(
                "xmem.dll",
                &ImportSymbol::Name {
                    name: name.to_string(),
                    hint: 0,
                },
            )
            .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };
    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };
    let xmem_map_scatter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const *mut c_void, usize, *const u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPagesScatter")) };

    unsafe {
        let va1 = xmem_valloc(
            std::ptr::null_mut(),
            4 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        );
        let va2 = xmem_valloc(
            std::ptr::null_mut(),
            4 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        );
        let va3 = xmem_valloc(
            std::ptr::null_mut(),
            2 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        );
        assert!(!va1.is_null() && !va2.is_null() && !va3.is_null());

        let info_unmapped = ctx.query_virtual_allocation(va1 as usize).unwrap();
        assert!(!info_unmapped.committed);
        assert_eq!(info_unmapped.protection, PAGE_NOACCESS);

        let mut count = 4u64;
        let mut pfns = [0u64; 4];
        assert_eq!(xmem_alloc_phys(0, &mut count, pfns.as_mut_ptr()), 1);
        assert_eq!(count, 4);
        for (i, &pfn) in pfns.iter().enumerate() {
            assert_ne!(pfn, 0);
            assert_eq!(
                pfn & 0xF,
                0,
                "64 KiB XMem PFN must be 16-aligned (4 KiB frames)"
            );
            assert_eq!(pfn, pfns[0] + (i as u64) * 16);
        }
        assert_eq!(pfns[0] & !0xF, pfns[0]);
        assert_eq!((pfns[1] << 12) - (pfns[0] << 12), PHYS_PAGE as u64);

        // Misaligned PFNs inside a live chunk must fail closed in map, scatter, and free.
        for bad_offset in [1u64, 8u64] {
            let bad_pfn = pfns[0] + bad_offset;
            assert!(
                xmem_map_phys(va1, 1, &bad_pfn).is_null(),
                "misaligned PFN +{bad_offset} must fail XMemMapPhysicalPages"
            );
            let bad_vas = [va1];
            let bad_pfns = [bad_pfn];
            assert_eq!(
                xmem_map_scatter(bad_vas.as_ptr(), 1, bad_pfns.as_ptr()),
                0,
                "misaligned PFN +{bad_offset} must fail XMemMapPhysicalPagesScatter"
            );
            assert_eq!(
                xmem_free_phys(1, &bad_pfn),
                0,
                "misaligned PFN +{bad_offset} must fail XMemFreePhysicalPages"
            );
        }

        // Coalesced 4-page map into VA1, alias page 0 into VA2.
        assert_eq!(xmem_map_phys(va1, 4, pfns.as_ptr()), va1);
        assert_eq!(xmem_map_phys(va2, 1, pfns.as_ptr()), va2);

        let info_mapped = ctx.query_virtual_allocation(va1 as usize).unwrap();
        assert!(info_mapped.committed);
        assert_eq!(info_mapped.protection, PAGE_READWRITE);

        // Write through VA1, read immediately through VA2.
        let pat = [0x41u8, 0x42, 0x43, 0x44, 0xAA, 0xBB, 0xCC, 0xDD];
        std::ptr::copy_nonoverlapping(pat.as_ptr(), va1.cast::<u8>(), pat.len());
        let mut seen = [0u8; 8];
        std::ptr::copy_nonoverlapping(va2.cast::<u8>(), seen.as_mut_ptr(), seen.len());
        assert_eq!(seen, pat);

        // Mark outer pages 0 and 3, then unmap middle pages 1..3.
        *va1.cast::<u8>().add(3 * PHYS_PAGE) = 0x33;
        let mid = va1.cast::<u8>().add(PHYS_PAGE);
        assert_eq!(xmem_map_phys(mid.cast(), 2, std::ptr::null()), mid.cast());
        assert!(
            !ctx.query_virtual_allocation(mid as usize)
                .unwrap()
                .committed
        );
        assert!(
            ctx.query_virtual_allocation(va1 as usize)
                .unwrap()
                .committed
        );
        assert!(
            ctx.query_virtual_allocation(va1 as usize + 3 * PHYS_PAGE)
                .unwrap()
                .committed
        );
        assert_eq!(*va1.cast::<u8>().add(3 * PHYS_PAGE), 0x33);

        // Direct VirtualFree(MEM_DECOMMIT) on a mapped physical page unmaps it.
        assert!(ctx.virtual_free(va1 as usize + 3 * PHYS_PAGE, PHYS_PAGE, MEM_DECOMMIT));
        assert!(
            !ctx.query_virtual_allocation(va1 as usize + 3 * PHYS_PAGE)
                .unwrap()
                .committed
        );

        // Unmap VA1 page 0; VA2 still sees the bytes. Unmap VA2, remap into VA3, verify persistence.
        assert_eq!(xmem_map_phys(va1, 1, std::ptr::null()), va1);
        std::ptr::copy_nonoverlapping(va2.cast::<u8>(), seen.as_mut_ptr(), seen.len());
        assert_eq!(seen, pat);
        assert_eq!(xmem_map_phys(va2, 1, std::ptr::null()), va2);
        assert_eq!(xmem_map_phys(va3, 1, pfns.as_ptr()), va3);
        std::ptr::copy_nonoverlapping(va3.cast::<u8>(), seen.as_mut_ptr(), seen.len());
        assert_eq!(seen, pat);

        // Scatter with mixed PFNs (contiguous + out-of-order) and zero unmap entry.
        let s_vas = [
            va2.cast::<u8>().add(0 * PHYS_PAGE).cast::<c_void>(),
            va2.cast::<u8>().add(1 * PHYS_PAGE).cast::<c_void>(),
            va2.cast::<u8>().add(2 * PHYS_PAGE).cast::<c_void>(),
            va3.cast::<u8>().cast::<c_void>(),
        ];
        let s_pfns = [pfns[2], pfns[3], pfns[0], 0];
        assert_eq!(xmem_map_scatter(s_vas.as_ptr(), 4, s_pfns.as_ptr()), 1);
        assert!(
            !ctx.query_virtual_allocation(va3 as usize)
                .unwrap()
                .committed
        );
        assert_eq!(*va2.cast::<u8>().add(PHYS_PAGE), 0x33);
        let mut s_seen = [0u8; 8];
        std::ptr::copy_nonoverlapping(
            va2.cast::<u8>().add(2 * PHYS_PAGE),
            s_seen.as_mut_ptr(),
            s_seen.len(),
        );
        assert_eq!(s_seen, pat);

        // Free-while-mapped: freeing a mapped PFN succeeds, existing VA remains safe,
        // and subsequent map of the freed PFN fails closed.
        assert_eq!(xmem_free_phys(4, pfns.as_ptr()), 1);
        assert_eq!(*va2.cast::<u8>().add(PHYS_PAGE), 0x33);
        assert!(xmem_map_phys(va3, 1, pfns.as_ptr()).is_null());

        // Cross-chunk (>1024 pages = >64 MiB) lazy allocation & contiguous mapping across boundary.
        let mut big_count = CHUNK_CROSS_PAGES as u64;
        let mut big_pfns = vec![0u64; CHUNK_CROSS_PAGES];
        assert_eq!(xmem_alloc_phys(0, &mut big_count, big_pfns.as_mut_ptr()), 1);
        assert_eq!(big_pfns[0] & 0xF, 0);
        assert!(
            big_pfns[0] >= pfns[3] + 16,
            "consecutive allocations must advance PFN by at least stride 16"
        );
        for (i, &pfn) in big_pfns.iter().enumerate() {
            assert_eq!(pfn, big_pfns[0] + (i as u64) * 16);
            assert_eq!(pfn & !0xF, pfn);
        }
        assert_eq!(big_pfns[1024] - big_pfns[1023], 16);
        let misaligned_boundary = big_pfns[1023] + 1;
        assert!(xmem_map_phys(va3, 1, &misaligned_boundary).is_null());
        assert_eq!(xmem_free_phys(1, &misaligned_boundary), 0);
        let boundary_va1 = xmem_valloc(
            std::ptr::null_mut(),
            4 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        );
        let boundary_va2 = xmem_valloc(
            std::ptr::null_mut(),
            4 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        );
        assert!(!boundary_va1.is_null() && !boundary_va2.is_null());
        let cross_slice = &big_pfns[1022..1026];
        assert_eq!(
            xmem_map_phys(boundary_va1, 4, cross_slice.as_ptr()),
            boundary_va1
        );
        assert_eq!(
            xmem_map_phys(boundary_va2, 4, cross_slice.as_ptr()),
            boundary_va2
        );
        let cross_off = 2 * PHYS_PAGE - 64;
        let cross_pat = [0x99u8; 128];
        std::ptr::copy_nonoverlapping(
            cross_pat.as_ptr(),
            boundary_va1.cast::<u8>().add(cross_off),
            cross_pat.len(),
        );
        let mut cross_seen = [0u8; 128];
        std::ptr::copy_nonoverlapping(
            boundary_va2.cast::<u8>().add(cross_off),
            cross_seen.as_mut_ptr(),
            cross_seen.len(),
        );
        assert_eq!(cross_seen, cross_pat);

        assert_eq!(xmem_free_phys(CHUNK_CROSS_PAGES, big_pfns.as_ptr()), 1);
        assert!(ctx.virtual_free(boundary_va2 as usize, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(boundary_va1 as usize, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(va3 as usize, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(va2 as usize, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(va1 as usize, 0, MEM_RELEASE));
    }
}

#[test]
fn xmem_placeholder_replace_physical_aliasing_and_split_release() {
    use nyxia_hle::kernel::{
        MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_PHYSICAL, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
        PAGE_READWRITE,
    };

    const PHYS_PAGE: usize = 65_536;

    let _xmem_lock = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("xmem-ph-phys-alias");
    let ctx = test_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);

    let registry = make_registry();
    let resolve = |name: &str| {
        registry
            .resolve(
                "xmem.dll",
                &ImportSymbol::Name {
                    name: name.to_string(),
                    hint: 0,
                },
            )
            .unwrap_or_else(|| panic!("missing xmem!{name}"))
    };
    let xmem_valloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemVirtualAlloc")) };
    let xmem_alloc_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, *mut u64, *mut u64) -> i32
    ) = unsafe { std::mem::transmute(resolve("XMemAllocatePhysicalPages")) };
    let xmem_free_phys: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const u64) -> i32) =
        unsafe { std::mem::transmute(resolve("XMemFreePhysicalPages")) };
    let xmem_map_phys: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, usize, *const u64) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve("XMemMapPhysicalPages")) };

    unsafe {
        let mut count = 2u64;
        let mut pfns = [0u64; 2];
        assert_eq!(xmem_alloc_phys(0, &mut count, pfns.as_mut_ptr()), 1);
        assert_eq!(pfns[0] & 0xF, 0);
        assert_eq!(pfns[1], pfns[0] + 16);

        // Standalone MEM_PHYSICAL reservation to verify shared backing aliasing.
        let standalone = xmem_valloc(
            std::ptr::null_mut(),
            2 * PHYS_PAGE,
            MEM_RESERVE | MEM_PHYSICAL,
            0,
            PAGE_NOACCESS,
        );
        assert!(!standalone.is_null());
        assert_eq!(xmem_map_phys(standalone, 2, pfns.as_ptr()), standalone);

        // Placeholder reservation -> split into [0..1], [1..2], [2..4].
        let total = 4 * PHYS_PAGE;
        let ph_base = xmem_valloc(
            std::ptr::null_mut(),
            total,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0,
            PAGE_NOACCESS,
        );
        assert!(!ph_base.is_null());
        let p0 = ph_base as usize;
        let p1 = p0 + PHYS_PAGE;
        let p2 = p0 + 2 * PHYS_PAGE;
        assert!(ctx.virtual_free(p0, PHYS_PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert!(ctx.virtual_free(p1, PHYS_PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));

        // Commit sibling piece 0 as private memory and verify it survives piece 1 operations.
        assert_eq!(
            xmem_valloc(
                p0 as *mut c_void,
                PHYS_PAGE,
                MEM_REPLACE_PLACEHOLDER | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            ) as usize,
            p0
        );
        (p0 as *mut u8).write_volatile(0xC3);

        // Replace split piece 1 with MEM_PHYSICAL | MEM_RESERVE (uncommitted until mapped).
        assert_eq!(
            xmem_valloc(
                p1 as *mut c_void,
                PHYS_PAGE,
                MEM_REPLACE_PLACEHOLDER | MEM_PHYSICAL | MEM_RESERVE,
                0,
                PAGE_NOACCESS,
            ) as usize,
            p1
        );
        let p1_info = ctx.query_virtual_allocation(p1).unwrap();
        assert!(!p1_info.committed);
        assert_eq!(p1_info.protection, PAGE_NOACCESS);

        // Map PFN 0 into piece 1 and confirm bi-directional aliasing with standalone VA.
        assert_eq!(
            xmem_map_phys(p1 as *mut c_void, 1, &pfns[0]),
            p1 as *mut c_void
        );
        let pat = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        std::ptr::copy_nonoverlapping(pat.as_ptr(), p1 as *mut u8, pat.len());
        let mut seen = [0u8; 8];
        std::ptr::copy_nonoverlapping(standalone.cast::<u8>(), seen.as_mut_ptr(), seen.len());
        assert_eq!(seen, pat);

        *(standalone.cast::<u8>().add(PHYS_PAGE - 1)) = 0xE7;
        assert_eq!((p1 as *const u8).add(PHYS_PAGE - 1).read_volatile(), 0xE7);

        // Revert piece 1 back to placeholder; sibling piece 0 and standalone bytes stay intact.
        assert!(ctx.virtual_free(p1, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        let reverted = ctx.query_virtual_allocation(p1).unwrap();
        assert!(!reverted.committed);
        assert_eq!(reverted.protection, PAGE_NOACCESS);
        assert!(xmem_map_phys(p1 as *mut c_void, 1, &pfns[0]).is_null());
        assert_eq!((p0 as *const u8).read_volatile(), 0xC3);
        assert_eq!(
            standalone.cast::<u8>().add(PHYS_PAGE - 1).read_volatile(),
            0xE7
        );

        // Re-replace piece 1 with MEM_PHYSICAL, remap PFN 0, and verify persistence.
        assert_eq!(
            xmem_valloc(
                p1 as *mut c_void,
                PHYS_PAGE,
                MEM_REPLACE_PLACEHOLDER | MEM_PHYSICAL | MEM_RESERVE,
                0,
                PAGE_NOACCESS,
            ) as usize,
            p1
        );
        assert_eq!(
            xmem_map_phys(p1 as *mut c_void, 1, &pfns[0]),
            p1 as *mut c_void
        );
        std::ptr::copy_nonoverlapping(p1 as *const u8, seen.as_mut_ptr(), seen.len());
        assert_eq!(seen, pat);

        // Release mapped piece 1 directly while siblings piece 0 and piece 2 remain live.
        assert!(ctx.virtual_free(p1, 0, MEM_RELEASE));
        assert!(ctx.query_virtual_allocation(p1).is_none());
        assert_eq!((p0 as *const u8).read_volatile(), 0xC3);
        assert!(ctx.query_virtual_allocation(p2).is_some());
        std::ptr::copy_nonoverlapping(standalone.cast::<u8>(), seen.as_mut_ptr(), seen.len());
        assert_eq!(seen, pat);

        // Release committed piece 0 while piece 2 stays live, then release piece 2.
        assert!(ctx.virtual_free(p0, 0, MEM_RELEASE));
        assert!(ctx.query_virtual_allocation(p0).is_none());
        assert!(ctx.query_virtual_allocation(p2).is_some());
        assert!(ctx.virtual_free(p2, 0, MEM_RELEASE));
        assert!(ctx.query_virtual_allocation(p2).is_none());

        // Second lifecycle: reserve -> split -> replace MEM_PHYSICAL -> map -> revert -> coalesce -> release.
        let ph2 = xmem_valloc(
            std::ptr::null_mut(),
            2 * PHYS_PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0,
            PAGE_NOACCESS,
        ) as usize;
        assert_ne!(ph2, 0);
        let ph2_hi = ph2 + PHYS_PAGE;
        assert!(ctx.virtual_free(ph2, PHYS_PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert_eq!(
            xmem_valloc(
                ph2_hi as *mut c_void,
                PHYS_PAGE,
                MEM_REPLACE_PLACEHOLDER | MEM_PHYSICAL | MEM_RESERVE,
                0,
                PAGE_NOACCESS,
            ) as usize,
            ph2_hi
        );
        assert_eq!(
            xmem_map_phys(ph2_hi as *mut c_void, 1, &pfns[1]),
            ph2_hi as *mut c_void
        );
        (ph2_hi as *mut u8).write_volatile(0x9D);
        assert_eq!(standalone.cast::<u8>().add(PHYS_PAGE).read_volatile(), 0x9D);
        assert!(ctx.virtual_free(ph2_hi, 0, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert!(ctx.virtual_free(ph2, 2 * PHYS_PAGE, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));
        let coalesced = ctx.query_virtual_allocation(ph2_hi).unwrap();
        assert_eq!(coalesced.allocation_base, ph2);
        assert_eq!(coalesced.allocation_size, 2 * PHYS_PAGE);
        assert!(!coalesced.committed);
        assert!(ctx.virtual_free(ph2, 0, MEM_RELEASE));

        assert_eq!(xmem_free_phys(2, pfns.as_ptr()), 1);
        assert!(ctx.virtual_free(standalone as usize, 0, MEM_RELEASE));
    }
}
