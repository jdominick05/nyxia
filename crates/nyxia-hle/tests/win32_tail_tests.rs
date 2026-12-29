use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use nyxia_hle::kernel::abi;
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::win32_extra::{
    BY_HANDLE_FILE_INFORMATION, CONSOLE_SCREEN_BUFFER_INFO, SListEntry, SListHeader, SYSTEM_INFO,
};
use nyxia_hle::winrt::HstringHeader;
use nyxia_hle::{ExportRegistry, KernelContext, register_kernel_exports};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-tail-{prefix}-{}-{id}",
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

fn make_registry() -> ExportRegistry {
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    reg
}

fn resolve_fn(reg: &ExportRegistry, module: &str, name: &str) -> usize {
    reg.resolve(
        module,
        &ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        },
    )
    .unwrap_or_else(|| panic!("missing export {module}!{name}"))
}

fn resolve_ord(reg: &ExportRegistry, module: &str, ord: u16) -> usize {
    reg.resolve(module, &ImportSymbol::Ordinal(ord))
        .unwrap_or_else(|| panic!("missing export {module}!Ordinal(#{ord})"))
}

fn utf16_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[test]
fn all_m6j_exports_resolve_via_dll_and_apiset() {
    let reg = make_registry();

    let kernel_exports = [
        // Console / Debug / Exceptions (11)
        "GetConsoleScreenBufferInfo",
        "GetConsoleWindow",
        "DebugBreak",
        "RaiseException",
        "AddVectoredExceptionHandler",
        "RemoveVectoredExceptionHandler",
        "RaiseFailFastException",
        "RtlCaptureStackBackTrace",
        "RtlPcToFileHeader",
        "RtlUnwind",
        "RtlUnwindEx",
        // Files / Handles / Heap (11)
        "FindFirstFileExW",
        "GetFileInformationByHandle",
        "CreateFile2",
        "GetTempPathW",
        "CopyFile2",
        "CreateHardLinkW",
        "CreateSymbolicLinkW",
        "SetFilePointer",
        "DuplicateHandle",
        "LocalAlloc",
        "GlobalFree",
        // Interlocked SList (4)
        "InterlockedPushEntrySList",
        "InterlockedPopEntrySList",
        "InterlockedFlushSList",
        "QueryDepthSList",
        // Loader / Resources / Locale / Strings (12)
        "DisableThreadLibraryCalls",
        "FindResourceExW",
        "LoadResource",
        "FormatMessageW",
        "GetLocaleInfoEx",
        "LCMapStringEx",
        "GetUserDefaultUILanguage",
        "CompareStringEx",
        "GetStringTypeW",
        "GetStringTypeExW",
        "lstrcmpiW",
        "lstrlenW",
        // Process / Env / Sync / SysInfo (29)
        "GetEnvironmentVariableA",
        "GetEnvironmentVariableW",
        "SetEnvironmentVariableA",
        "CreateRemoteThreadEx",
        "InitializeProcThreadAttributeList",
        "UpdateProcThreadAttribute",
        "DeleteProcThreadAttributeList",
        "FlushProcessWriteBuffers",
        "GetCurrentThread",
        "SetThreadIdealProcessorEx",
        "SetThreadAffinityMask",
        "CreateEventExW",
        "WaitForMultipleObjectsEx",
        "InitOnceExecuteOnce",
        "GetLogicalProcessorInformationEx",
        "GetSystemTimeAdjustment",
        "GetTickCount",
        "GetNativeSystemInfo",
        "GetSystemInfo",
        "GetActiveProcessorCount",
        "GetMaximumProcessorCount",
        "GetActiveProcessorGroupCount",
        "GetMaximumProcessorGroupCount",
        "GetCurrentProcessorNumber",
        "GetCurrentProcessorNumberEx",
        "GetProcessAffinityMask",
        "SetProcessAffinityMask",
        "SetThreadIdealProcessor",
        "GetThreadIdealProcessorEx",
        // Threadpool (16)
        "CreateThreadpoolWork",
        "SubmitThreadpoolWork",
        "WaitForThreadpoolWorkCallbacks",
        "CloseThreadpoolWork",
        "CreateThreadpoolTimer",
        "SetThreadpoolTimer",
        "WaitForThreadpoolTimerCallbacks",
        "CloseThreadpoolTimer",
        "CreateThreadpoolWait",
        "SetThreadpoolWait",
        "WaitForThreadpoolWaitCallbacks",
        "CloseThreadpoolWait",
        "CallbackMayRunLong",
        "DisassociateCurrentThreadFromCallback",
        "FreeLibraryWhenCallbackReturns",
        "QueueUserWorkItem",
    ];
    for name in kernel_exports {
        resolve_fn(&reg, "kernel32.dll", name);
        resolve_fn(&reg, "kernelbase.dll", name);
    }

    // Registry (9)
    for name in [
        "RegOpenKeyW",
        "RegOpenKeyA",
        "RegOpenKeyExW",
        "RegOpenKeyExA",
        "RegQueryValueExW",
        "RegQueryValueExA",
        "RegGetValueW",
        "RegGetValueA",
        "RegCloseKey",
    ] {
        resolve_fn(&reg, "advapi32.dll", name);
        resolve_fn(&reg, "kernelbase.dll", name);
        resolve_fn(&reg, "api-ms-win-core-registry-l1-1-0.dll", name);
    }

    // WinRT & COM (30)
    let winrt_only = [
        "WindowsCreateString",
        "WindowsCreateStringReference",
        "WindowsDeleteString",
        "WindowsDuplicateString",
        "WindowsGetStringLen",
        "WindowsGetStringRawBuffer",
        "WindowsIsStringEmpty",
        "WindowsStringHasEmbeddedNull",
        "WindowsCompareStringOrdinal",
        "RoInitialize",
        "RoUninitialize",
        "RoGetApartmentIdentifier",
        "RoGetActivationFactory",
        "RoRegisterActivationFactories",
        "RoRevokeActivationFactories",
        "RoRegisterForApartmentShutdown",
        "RoUnregisterForApartmentShutdown",
        "RoOriginateError",
        "RoTransformError",
        "GetRestrictedErrorInfo",
        "SetRestrictedErrorInfo",
    ];
    for name in winrt_only {
        resolve_fn(&reg, "combase.dll", name);
        resolve_fn(&reg, "api-ms-win-core-winrt-l1-1-0.dll", name);
        resolve_fn(&reg, "api-ms-win-core-winrt-string-l1-1-0.dll", name);
        resolve_fn(&reg, "api-ms-win-core-winrt-error-l1-1-0.dll", name);
    }

    let com_fns = [
        "CoAddRefServerProcess",
        "CoReleaseServerProcess",
        "CoCreateFreeThreadedMarshaler",
        "CoGetApartmentType",
        "CoGetContextToken",
        "CoGetObjectContext",
        "CoMarshalInterThreadInterfaceInStream",
        "CoGetInterfaceAndReleaseStream",
        "CoTaskMemAlloc",
    ];
    for name in com_fns {
        resolve_fn(&reg, "ole32.dll", name);
        resolve_fn(&reg, "combase.dll", name);
        resolve_fn(&reg, "api-ms-win-core-com-l1-1-0.dll", name);
    }

    // oleaut32 named + ordinals
    resolve_fn(&reg, "oleaut32.dll", "SysAllocStringLen");
    resolve_fn(&reg, "oleaut32.dll", "SysFreeString");
    assert_eq!(
        resolve_ord(&reg, "oleaut32.dll", 4),
        resolve_fn(&reg, "oleaut32.dll", "SysAllocStringLen")
    );
    assert_eq!(
        resolve_ord(&reg, "oleaut32.dll", 6),
        resolve_fn(&reg, "oleaut32.dll", "SysFreeString")
    );

    // ETW (10)
    for name in [
        "EventRegister",
        "EventSetInformation",
        "EventUnregister",
        "EventWriteTransfer",
        "RegisterTraceGuidsW",
        "UnregisterTraceGuids",
        "GetTraceLoggerHandle",
        "GetTraceEnableLevel",
        "GetTraceEnableFlags",
        "TraceMessage",
    ] {
        resolve_fn(&reg, "advapi32.dll", name);
        resolve_fn(&reg, "api-ms-win-eventing-provider-l1-1-0.dll", name);
    }

    // Crypt32 (8)
    for name in [
        "CertOpenStore",
        "CertOpenSystemStoreW",
        "CertCloseStore",
        "CertFindCertificateInStore",
        "CertFindChainInStore",
        "CertFreeCertificateContext",
        "CertFreeCertificateChain",
        "CryptStringToBinaryW",
    ] {
        resolve_fn(&reg, "crypt32.dll", name);
    }

    // GameCore / WinHTTP / XAudio2 tail
    resolve_fn(&reg, "xmem.dll", "XMemVirtualQuery");
    resolve_fn(&reg, "winhttp.dll", "WinHttpQueryOption");
    assert_eq!(
        resolve_ord(&reg, "xaudio2_9.dll", 1),
        resolve_fn(&reg, "xaudio2_9.dll", "XAudio2Create")
    );
}

#[test]
fn slist_push_pop_flush_depth() {
    let reg = make_registry();
    let push: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut SListHeader, *mut SListEntry) -> *mut SListEntry
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "InterlockedPushEntrySList")) };
    let pop: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut SListHeader) -> *mut SListEntry) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "InterlockedPopEntrySList")) };
    let flush: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut SListHeader) -> *mut SListEntry) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "InterlockedFlushSList")) };
    let depth: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const SListHeader) -> u16) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "QueryDepthSList")) };

    let mut head = SListHeader {
        head: std::ptr::null_mut(),
        depth: 0,
        sequence: 0,
        reserved: 0,
    };
    let mut e1 = SListEntry {
        next: std::ptr::null_mut(),
    };
    let mut e2 = SListEntry {
        next: std::ptr::null_mut(),
    };

    unsafe {
        assert_eq!(depth(&head), 0);
        assert!(push(&mut head, &mut e1).is_null());
        assert_eq!(push(&mut head, &mut e2), &mut e1 as *mut SListEntry);
        assert_eq!(depth(&head), 2);
        assert_eq!(pop(&mut head), &mut e2 as *mut SListEntry);
        assert_eq!(depth(&head), 1);
        assert_eq!(flush(&mut head), &mut e1 as *mut SListEntry);
        assert_eq!(depth(&head), 0);
        assert!(pop(&mut head).is_null());
    }
}

static INIT_ONCE_CALLS: AtomicU32 = AtomicU32::new(0);

nyxia_guest_fn! {
unsafe extern "win64" fn sample_init_once(
    _init_once: *mut usize,
    param: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    INIT_ONCE_CALLS.fetch_add(1, Ordering::SeqCst);
    if !context.is_null() {
        unsafe { *context = param };
    }
    1
}
}

#[test]
fn init_once_executes_exactly_once() {
    let reg = make_registry();
    let init_once_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut usize, usize, *mut c_void, *mut *mut c_void) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "InitOnceExecuteOnce")) };

    INIT_ONCE_CALLS.store(0, Ordering::SeqCst);
    let mut once: usize = 0;
    let mut ctx1: *mut c_void = std::ptr::null_mut();
    let mut ctx2: *mut c_void = std::ptr::null_mut();
    let sentinel = 0x1234_5670usize as *mut c_void;

    unsafe {
        assert_eq!(
            init_once_fn(
                &mut once,
                sample_init_once as *const () as usize,
                sentinel,
                &mut ctx1
            ),
            1
        );
        assert_eq!(
            init_once_fn(
                &mut once,
                sample_init_once as *const () as usize,
                sentinel,
                &mut ctx2
            ),
            1
        );
    }
    assert_eq!(INIT_ONCE_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(ctx1, sentinel);
    assert_eq!(ctx2, sentinel);
}

static TP_WORK_COUNT: AtomicU32 = AtomicU32::new(0);

nyxia_guest_fn! {
unsafe extern "win64" fn sample_tp_work(_instance: usize, context: usize, _work: usize) {
    TP_WORK_COUNT.fetch_add(context as u32, Ordering::SeqCst);
}
}

#[test]
fn threadpool_work_submit_wait_close() {
    let reg = make_registry();
    let create_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, *const c_void) -> usize) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateThreadpoolWork")) };
    let submit_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SubmitThreadpoolWork")) };
    let wait_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize, i32)) = unsafe {
        std::mem::transmute(resolve_fn(
            &reg,
            "kernel32",
            "WaitForThreadpoolWorkCallbacks",
        ))
    };
    let close_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CloseThreadpoolWork")) };

    TP_WORK_COUNT.store(0, Ordering::SeqCst);
    let wk = create_work(sample_tp_work as *const () as usize, 7, std::ptr::null());
    assert_ne!(wk, 0);
    submit_work(wk);
    submit_work(wk);
    wait_work(wk, 0);
    assert_eq!(TP_WORK_COUNT.load(Ordering::SeqCst), 14);
    close_work(wk);
}

#[test]
fn winrt_hstring_and_oleaut32_bstr_round_trip() {
    let reg = make_registry();
    let create_str: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, u32, *mut usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsCreateString")) };
    let create_ref: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, u32, *mut HstringHeader, *mut usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsCreateStringReference")) };
    let dup_str: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *mut usize) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsDuplicateString")) };
    let del_str: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsDeleteString")) };
    let get_len: nyxia_guest_fn_ptr!(extern "win64" fn(usize) -> u32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsGetStringLen")) };
    let get_buf: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *mut u32) -> *const u16) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsGetStringRawBuffer")) };
    let cmp_ord: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, usize, *mut i32) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "combase", "WindowsCompareStringOrdinal")) };

    let hello = utf16_nul("Nyxia");
    let mut h1: usize = 0;
    let mut h2: usize = 0;
    let mut href: usize = 0;
    let mut hdr = HstringHeader {
        flags: 0,
        length: 0,
        reserved: 0,
        ptr: std::ptr::null(),
    };

    unsafe {
        assert_eq!(create_str(hello.as_ptr(), 5, &mut h1), 0);
        assert_eq!(get_len(h1), 5);
        assert_eq!(create_ref(hello.as_ptr(), 5, &mut hdr, &mut href), 0);
        assert_eq!(dup_str(h1, &mut h2), 0);
        let mut ord = -99;
        assert_eq!(cmp_ord(h1, href, &mut ord), 0);
        assert_eq!(ord, 0);
        let mut raw_len = 0u32;
        let ptr = get_buf(h2, &mut raw_len);
        assert_eq!(raw_len, 5);
        assert_eq!(*ptr, b'N' as u16);
        assert_eq!(del_str(h1), 0);
        assert_eq!(del_str(h2), 0);
        assert_eq!(del_str(href), 0);
    }

    // oleaut32 BSTR via Ordinal(#4) and Ordinal(#6)
    let sys_alloc: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16, u32) -> *mut u16) =
        unsafe { std::mem::transmute(resolve_ord(&reg, "oleaut32", 4)) };
    let sys_free: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut u16)) =
        unsafe { std::mem::transmute(resolve_ord(&reg, "oleaut32", 6)) };
    unsafe {
        let bstr = sys_alloc(hello.as_ptr(), 5);
        assert!(!bstr.is_null());
        let byte_len = *(bstr.cast::<u8>().sub(4).cast::<u32>());
        assert_eq!(byte_len, 10);
        assert_eq!(*bstr.add(5), 0);
        sys_free(bstr);
        sys_free(std::ptr::null_mut());
    }
}

#[test]
fn crypt_string_to_binary_and_etw_and_tail_apis() {
    let reg = make_registry();
    let crypt_str_to_bin: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *const u16,
            u32,
            u32,
            *mut u8,
            *mut u32,
            *mut u32,
            *mut u32,
        ) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "crypt32", "CryptStringToBinaryW")) };

    // Base64 "SGVsbG8=" -> b"Hello"
    let b64 = utf16_nul("SGVsbG8=");
    let mut len = 0u32;
    unsafe {
        assert_eq!(
            crypt_str_to_bin(
                b64.as_ptr(),
                0,
                1,
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            1
        );
        assert_eq!(len, 5);
        let mut buf = [0u8; 8];
        assert_eq!(
            crypt_str_to_bin(
                b64.as_ptr(),
                0,
                1,
                buf.as_mut_ptr(),
                &mut len,
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            1
        );
        assert_eq!(&buf[..5], b"Hello");
    }

    // Hex "4e 79 78" -> b"Nyx"
    let hex = utf16_nul("4e 79 78");
    let mut hlen = 4u32;
    let mut hbuf = [0u8; 4];
    unsafe {
        assert_eq!(
            crypt_str_to_bin(
                hex.as_ptr(),
                0,
                4,
                hbuf.as_mut_ptr(),
                &mut hlen,
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            1
        );
        assert_eq!(hlen, 3);
        assert_eq!(&hbuf[..3], b"Nyx");
    }

    // ETW register / write / unregister
    let etw_reg: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const c_void, usize, *mut c_void, *mut u64) -> u32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "advapi32", "EventRegister")) };
    let etw_unreg: nyxia_guest_fn_ptr!(extern "win64" fn(u64) -> u32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "advapi32", "EventUnregister")) };
    let mut handle = 0u64;
    unsafe {
        assert_eq!(
            etw_reg(std::ptr::null(), 0, std::ptr::null_mut(), &mut handle),
            0
        );
    }
    assert_ne!(handle, 0);
    assert_eq!(etw_unreg(handle), 0);

    // WinHTTP WinHttpQueryOption
    let winhttp_open: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, u32, *const u16, *const u16, u32) -> usize
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "winhttp", "WinHttpOpen")) };
    let winhttp_query_opt: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, u32, *mut c_void, *mut u32) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "winhttp", "WinHttpQueryOption")) };
    let winhttp_close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "winhttp", "WinHttpCloseHandle")) };
    unsafe {
        let sess = winhttp_open(std::ptr::null(), 0, std::ptr::null(), std::ptr::null(), 0);
        assert_ne!(sess, 0);
        let mut htype = 0u32;
        let mut blen = 4u32;
        assert_eq!(
            winhttp_query_opt(
                sess,
                9, // WINHTTP_OPTION_HANDLE_TYPE
                (&mut htype as *mut u32).cast(),
                &mut blen
            ),
            1
        );
        assert_eq!(htype, 1);
        assert_eq!(winhttp_close(sess), 1);
    }
}

#[test]
fn vfs_files_env_console_veh_and_locale_semantics() {
    let dir = TempDir::new("vfs");
    fs::write(dir.0.join("sample.txt"), b"0123456789").unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let reg = make_registry();

    // Console + VEH + DebugBreak (must not crash)
    let get_csbi: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, *mut CONSOLE_SCREEN_BUFFER_INFO) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "GetConsoleScreenBufferInfo")) };
    let debug_break: nyxia_guest_fn_ptr!(extern "win64" fn()) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "DebugBreak")) };
    let sys_info_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut SYSTEM_INFO)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "GetNativeSystemInfo")) };
    unsafe {
        let mut csbi = CONSOLE_SCREEN_BUFFER_INFO::default();
        assert_eq!(get_csbi(0, &mut csbi), 1);
        assert_eq!(csbi.dw_size.x, 80);
        debug_break();
        let mut si = SYSTEM_INFO::default();
        sys_info_fn(&mut si);
        assert_eq!(si.w_processor_architecture, 9);
    }

    // CreateFile2 + SetFilePointer + GetFileInformationByHandle + DuplicateHandle
    let create_file2: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, u32, u32, u32, *const c_void) -> u64
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateFile2")) };
    let set_fp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64, i32, *mut i32, u32) -> u32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SetFilePointer")) };
    let get_finfo: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *mut BY_HANDLE_FILE_INFORMATION) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "GetFileInformationByHandle")) };
    let dup_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, u64, u64, *mut u64, u32, i32, u32) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "DuplicateHandle")) };

    let path = utf16_nul("sample.txt");
    unsafe {
        let fh = create_file2(path.as_ptr(), 0x8000_0000, 1, 3, std::ptr::null());
        assert_ne!(fh, u64::MAX);
        assert_eq!(set_fp(fh, 4, std::ptr::null_mut(), 0), 4);
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        assert_eq!(get_finfo(fh, &mut info), 1);
        assert_eq!(info.n_file_size_low, 10);
        let mut fh2 = 0u64;
        assert_eq!(dup_handle(u64::MAX, fh, u64::MAX, &mut fh2, 0, 0, 0), 1);
        assert_ne!(fh2, 0);
        assert_ne!(fh2, fh);
    }

    // Virtual Env (must not mutate host env)
    let set_env_a: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *const u8) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SetEnvironmentVariableA")) };
    let get_env_a: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *mut u8, u32) -> u32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "GetEnvironmentVariableA")) };
    unsafe {
        assert_eq!(
            set_env_a(b"NYXIA_TEST_VAR\0".as_ptr(), b"hello\0".as_ptr()),
            1
        );
        let mut buf = [0u8; 16];
        let n = get_env_a(b"nyxia_test_var\0".as_ptr(), buf.as_mut_ptr(), 16);
        assert_eq!(n, 5);
        assert_eq!(&buf[..5], b"hello");
    }
    assert!(std::env::var_os("NYXIA_TEST_VAR").is_none());

    // CompareStringEx
    let cmp_str_ex: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *const u16,
            u32,
            *const u16,
            i32,
            *const u16,
            i32,
            *mut c_void,
            *mut c_void,
            usize,
        ) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CompareStringEx")) };
    let a = utf16_nul("Alpha");
    let b = utf16_nul("alpha");
    unsafe {
        assert_eq!(
            cmp_str_ex(
                std::ptr::null(),
                1, // NORM_IGNORECASE
                a.as_ptr(),
                -1,
                b.as_ptr(),
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0
            ),
            2 // CSTR_EQUAL
        );
    }
}

static TP_TIMER_COUNT: AtomicU32 = AtomicU32::new(0);
static TP_WAIT_RESULT: AtomicU32 = AtomicU32::new(u32::MAX);

nyxia_guest_fn! {
unsafe extern "win64" fn sample_tp_timer(_instance: usize, _context: usize, _timer: usize) {
    TP_TIMER_COUNT.fetch_add(1, Ordering::SeqCst);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sample_tp_wait(
    _instance: usize,
    _context: usize,
    _wait: usize,
    wait_result: u32,
) {
    TP_WAIT_RESULT.store(wait_result, Ordering::SeqCst);
}
}

#[test]
fn threadpool_periodic_timer_absolute_due_time_and_null_timeout_wait() {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    let reg = make_registry();
    let create_timer: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, *const c_void) -> usize) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateThreadpoolTimer")) };
    let set_timer: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, *const i64, u32, u32)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SetThreadpoolTimer")) };
    let wait_timer: nyxia_guest_fn_ptr!(extern "win64" fn(usize, i32)) = unsafe {
        std::mem::transmute(resolve_fn(
            &reg,
            "kernel32",
            "WaitForThreadpoolTimerCallbacks",
        ))
    };
    let close_timer: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CloseThreadpoolTimer")) };

    // 1. Periodic timer fires multiple times, and WaitForThreadpoolTimerCallbacks(FALSE)
    // returns between firings without cancelling the armed timer.
    TP_TIMER_COUNT.store(0, Ordering::SeqCst);
    let tm = create_timer(sample_tp_timer as *const () as usize, 0, std::ptr::null());
    assert_ne!(tm, 0);
    let due_rel: i64 = -300_000; // -30 ms relative
    unsafe { set_timer(tm, &due_rel, 40, 0) };
    std::thread::sleep(Duration::from_millis(5));
    wait_timer(tm, 0); // Must return immediately while timer is still armed!
    let count_before = TP_TIMER_COUNT.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(120));
    unsafe { set_timer(tm, std::ptr::null(), 0, 0) };
    wait_timer(tm, 1);
    assert!(
        TP_TIMER_COUNT.load(Ordering::SeqCst) >= count_before + 2,
        "expected periodic timer to keep firing after WaitForThreadpoolTimerCallbacks(FALSE)"
    );

    // 2. Absolute FILETIME due time (~80ms in the future) does not fire immediately.
    TP_TIMER_COUNT.store(0, Ordering::SeqCst);
    let now_unix_100ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        / 100;
    let abs_filetime = (now_unix_100ns + 116_444_736_000_000_000 + 800_000) as i64; // +80ms
    unsafe { set_timer(tm, &abs_filetime, 0, 0) };
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(
        TP_TIMER_COUNT.load(Ordering::SeqCst),
        0,
        "absolute due time should not fire immediately"
    );
    std::thread::sleep(Duration::from_millis(95));
    wait_timer(tm, 0);
    assert_eq!(TP_TIMER_COUNT.load(Ordering::SeqCst), 1);
    close_timer(tm);

    // 3. SetThreadpoolWait with null timeout waits until event is signaled.
    let dir = TempDir::new("tp-wait");
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let ev = ctx.create_event(true, false);
    let create_wait: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, *const c_void) -> usize) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateThreadpoolWait")) };
    let set_wait: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, u64, *const i64)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SetThreadpoolWait")) };
    let wait_wait: nyxia_guest_fn_ptr!(extern "win64" fn(usize, i32)) = unsafe {
        std::mem::transmute(resolve_fn(
            &reg,
            "kernel32",
            "WaitForThreadpoolWaitCallbacks",
        ))
    };
    let close_wait: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CloseThreadpoolWait")) };

    TP_WAIT_RESULT.store(u32::MAX, Ordering::SeqCst);
    let pw = create_wait(sample_tp_wait as *const () as usize, 0, std::ptr::null());
    assert_ne!(pw, 0);
    unsafe { set_wait(pw, ev, std::ptr::null()) };
    std::thread::sleep(Duration::from_millis(25));
    assert_eq!(TP_WAIT_RESULT.load(Ordering::SeqCst), u32::MAX);
    ctx.set_event(ev).unwrap();
    wait_wait(pw, 0);
    assert_eq!(TP_WAIT_RESULT.load(Ordering::SeqCst), 0); // WAIT_OBJECT_0
    close_wait(pw);
}

#[test]
fn duplicate_handle_shares_file_cursor() {
    let dir = TempDir::new("dup-cursor");
    fs::write(dir.0.join("data.bin"), b"ABCDEFGHIJ").unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let reg = make_registry();
    let create_file2: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, u32, u32, u32, *const c_void) -> u64
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateFile2")) };
    let set_fp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64, i32, *mut i32, u32) -> u32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SetFilePointer")) };
    let dup_handle: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, u64, u64, *mut u64, u32, i32, u32) -> i32
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "DuplicateHandle")) };

    let path = utf16_nul("data.bin");
    unsafe {
        let h1 = create_file2(path.as_ptr(), 0x8000_0000, 1, 3, std::ptr::null());
        assert_ne!(h1, u64::MAX);
        let mut h2 = 0u64;
        assert_eq!(dup_handle(u64::MAX, h1, u64::MAX, &mut h2, 0, 0, 0), 1);

        // Seek on h1 -> read from h2 sees the shared offset.
        assert_eq!(set_fp(h1, 3, std::ptr::null_mut(), 0), 3);
        let mut buf = [0u8; 3];
        let mut read = 0u32;
        assert_eq!(
            abi::win64_read_file(h2, buf.as_mut_ptr(), 3, &mut read, 0),
            1
        );
        assert_eq!(read, 3);
        assert_eq!(&buf, b"DEF");

        // Reading on h2 also advanced h1's cursor (now at 6 -> "GHI").
        let mut buf2 = [0u8; 3];
        assert_eq!(
            abi::win64_read_file(h1, buf2.as_mut_ptr(), 3, &mut read, 0),
            1
        );
        assert_eq!(read, 3);
        assert_eq!(&buf2, b"GHI");
    }
}

static VEH_SEEN_ARG0: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[repr(C)]
struct TestExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: usize,
    exception_address: usize,
    number_parameters: u32,
    _pad: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct TestExceptionPointers {
    exception_record: *const TestExceptionRecord,
    context_record: *mut c_void,
}

nyxia_guest_fn! {
unsafe extern "win64" fn sample_veh_handler(ptrs: *mut TestExceptionPointers) -> i32 {
    unsafe {
        let rec = &*(*ptrs).exception_record;
        if rec.number_parameters > 0 {
            VEH_SEEN_ARG0.store(rec.exception_information[0], Ordering::SeqCst);
        }
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION
}
}

#[test]
fn raise_exception_passes_arguments_to_veh() {
    let reg = make_registry();
    let add_veh: nyxia_guest_fn_ptr!(extern "win64" fn(u32, usize) -> usize) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "AddVectoredExceptionHandler")) };
    let rem_veh: nyxia_guest_fn_ptr!(extern "win64" fn(usize) -> u32) = unsafe {
        std::mem::transmute(resolve_fn(
            &reg,
            "kernel32",
            "RemoveVectoredExceptionHandler",
        ))
    };
    let raise_exc: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, u32, u32, *const usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "RaiseException")) };

    VEH_SEEN_ARG0.store(0, Ordering::SeqCst);
    let handler_addr = sample_veh_handler as *const () as usize;
    let _handler_span = nyxia_hle::seh::register_module_span(handler_addr, 0x100);
    let h = add_veh(1, handler_addr);
    assert_ne!(h, 0);
    let args = [0xDEAD_BEEF_CAFE_BABEusize, 42];
    unsafe { raise_exc(0xE000_0001, 0, 2, args.as_ptr()) };
    assert_eq!(
        VEH_SEEN_ARG0.load(Ordering::SeqCst),
        0xDEAD_BEEF_CAFE_BABEusize
    );
    assert_eq!(rem_veh(h), 1);
}

nyxia_guest_fn! {
unsafe extern "win64" fn remote_thread_entry(param: usize) -> u32 {
    let flag = unsafe { &*(param as *const AtomicU32) };
    flag.store(0xCAFE_1234, Ordering::SeqCst);
    99
}
}

#[cfg(target_arch = "x86_64")]
#[test]
fn create_remote_thread_ex_passes_start_address_and_parameter() {
    let dir = TempDir::new("remote-thread");
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let reg = make_registry();
    let create_remote: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            u64,
            *mut c_void,
            usize,
            usize,
            usize,
            u32,
            *mut c_void,
            *mut u32,
        ) -> u64
    ) = unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateRemoteThreadEx")) };
    let wait_single: nyxia_guest_fn_ptr!(extern "win64" fn(u64, u32) -> u32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "WaitForSingleObject")) };
    let get_exit_code: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64, *mut u32) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "GetExitCodeThread")) };
    let close_handle: nyxia_guest_fn_ptr!(extern "win64" fn(u64) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CloseHandle")) };

    let flag = AtomicU32::new(0);
    let mut tid = 0u32;
    let handle = unsafe {
        create_remote(
            u64::MAX,
            std::ptr::null_mut(),
            0,
            remote_thread_entry as *const () as usize,
            (&raw const flag) as usize,
            0,
            std::ptr::null_mut(),
            &raw mut tid,
        )
    };
    assert_ne!(handle, 0);
    assert_ne!(tid, 0);
    assert_eq!(wait_single(handle, 5_000), 0);

    let mut exit_code = 0u32;
    assert_ne!(unsafe { get_exit_code(handle, &raw mut exit_code) }, 0);
    assert_eq!(exit_code, 99);
    assert_eq!(flag.load(Ordering::SeqCst), 0xCAFE_1234);
    assert_ne!(close_handle(handle), 0);
}

nyxia_guest_fn! {
unsafe extern "win64" fn tp_work_check_ctx(_instance: usize, context: usize, _work: usize) {
    let seen = unsafe { &*(context as *const AtomicU32) };
    if KernelContext::current().is_some() {
        seen.store(1, Ordering::SeqCst);
    }
}
}

struct QuwiCheckState {
    seen: AtomicU32,
    done_event: u64,
}

nyxia_guest_fn! {
unsafe extern "win64" fn quwi_check_ctx(context: usize) -> u32 {
    let state = unsafe { &*(context as *const QuwiCheckState) };
    if let Some(ctx) = KernelContext::current() {
        state.seen.store(1, Ordering::SeqCst);
        let _ = ctx.set_event(state.done_event);
    }
    0
}
}

#[test]
fn threadpool_work_and_queue_user_work_item_propagate_kernel_context() {
    let dir = TempDir::new("tp-ctx");
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let reg = make_registry();
    let create_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, *const c_void) -> usize) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateThreadpoolWork")) };
    let submit_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SubmitThreadpoolWork")) };
    let wait_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize, i32)) = unsafe {
        std::mem::transmute(resolve_fn(
            &reg,
            "kernel32",
            "WaitForThreadpoolWorkCallbacks",
        ))
    };
    let close_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CloseThreadpoolWork")) };
    let queue_user_work_item: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, u32) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "QueueUserWorkItem")) };

    let tp_seen = AtomicU32::new(0);
    let wk = create_work(
        nyxia_hle::tls_bridge::wrap_host_thunk(tp_work_check_ctx as *const () as usize),
        (&raw const tp_seen) as usize,
        std::ptr::null(),
    );
    assert_ne!(wk, 0);
    submit_work(wk);
    wait_work(wk, 0);
    close_work(wk);
    assert_eq!(tp_seen.load(Ordering::SeqCst), 1);

    let done_event = ctx.create_event(true, false);
    let quwi_state = QuwiCheckState {
        seen: AtomicU32::new(0),
        done_event,
    };
    assert_ne!(
        queue_user_work_item(
            nyxia_hle::tls_bridge::wrap_host_thunk(quwi_check_ctx as *const () as usize),
            (&raw const quwi_state) as usize,
            0,
        ),
        0
    );
    assert_eq!(ctx.wait_for_single_object(done_event, 5_000), 0);
    assert_eq!(quwi_state.seen.load(Ordering::SeqCst), 1);
    let _ = ctx.close_handle(done_event);
}

#[cfg(target_arch = "x86_64")]
fn build_tls_callback_pe64() -> Vec<u8> {
    use nyxia_hle::pe::{
        IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS,
        IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE,
        IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
    };

    const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
    const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;

    const IMAGE_BASE: u64 = 0x1_C000_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x2000;
    const RELOC_RVA: u32 = 0x3000;
    const FILE_SIZE: usize = 0xA00; // headers 0x200, .text 0x200..0x400, .rdata 0x400..0x800, .reloc 0x800..0xA00

    let mut img = vec![0u8; FILE_SIZE];
    // DOS header
    img[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
    img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    // PE signature + COFF header
    img[0x80..0x84].copy_from_slice(b"PE\0\0");
    let coff = 0x84;
    img[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    img[coff + 2..coff + 4].copy_from_slice(&3u16.to_le_bytes()); // 3 sections
    img[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());

    // Optional header PE32+
    let opt = 0x98;
    img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    img[opt + 16..opt + 20].copy_from_slice(&(TEXT_RVA + 0x20).to_le_bytes()); // AddressOfEntryPoint (`ret`)
    img[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    img[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    img[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
    img[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    // Data directories: IMPORT (1), BASERELOC (5), TLS (9)
    let dd = opt + 112;
    let import_desc_rva = RDATA_RVA + 0x40;
    img[dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8..dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4]
        .copy_from_slice(&import_desc_rva.to_le_bytes());
    img[dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 4..dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8 + 8]
        .copy_from_slice(&40u32.to_le_bytes());

    img[dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8..dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4]
        .copy_from_slice(&RELOC_RVA.to_le_bytes());
    img[dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4..dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 8]
        .copy_from_slice(&16u32.to_le_bytes());

    img[dd + IMAGE_DIRECTORY_ENTRY_TLS * 8..dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4]
        .copy_from_slice(&RDATA_RVA.to_le_bytes());
    img[dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 4..dd + IMAGE_DIRECTORY_ENTRY_TLS * 8 + 8]
        .copy_from_slice(&40u32.to_le_bytes());

    // Section headers
    let write_sec = |buf: &mut [u8], idx: usize, name: &[u8; 8], va: u32, raw: u32, chars: u32| {
        let off = opt + 240 + idx * 40;
        buf[off..off + 8].copy_from_slice(name);
        buf[off + 8..off + 12].copy_from_slice(&0x200u32.to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&va.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&0x200u32.to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&raw.to_le_bytes());
        buf[off + 36..off + 40].copy_from_slice(&chars.to_le_bytes());
    };
    write_sec(
        &mut img,
        0,
        b".text\0\0\0",
        TEXT_RVA,
        0x200,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    write_sec(
        &mut img,
        1,
        b".rdata\0\0",
        RDATA_RVA,
        0x400,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );
    write_sec(
        &mut img,
        2,
        b".reloc\0\0",
        RELOC_RVA,
        0x800,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
    );

    // .rdata layout (file offset 0x400, RVA 0x2000):
    // 0x00..0x28: IMAGE_TLS_DIRECTORY64
    //   +16: AddressOfIndex (RVA 0x2028)
    //   +24: AddressOfCallBacks (RVA 0x2030)
    // 0x28..0x30: AddressOfIndex u32 + pad
    // 0x30..0x40: Callback array [VA(TEXT_RVA), 0]
    // 0x40..0x68: IMAGE_IMPORT_DESCRIPTOR (20 bytes + 20 bytes null)
    // 0x70..0x80: INT [RVA 0x2090, 0]
    // 0x80..0x90: IAT [RVA 0x2090, 0]
    // 0x90..0xB0: Hint/Name "tp_tls_cb\0"
    // 0xB0..0xC0: DLL Name "tp_tls_host.dll\0"
    let rdata = 0x400;
    let addr_of_index_va = IMAGE_BASE + u64::from(RDATA_RVA + 0x28);
    let addr_of_cbs_va = IMAGE_BASE + u64::from(RDATA_RVA + 0x30);
    let tls_cb_va = IMAGE_BASE + u64::from(TEXT_RVA);
    img[rdata + 16..rdata + 24].copy_from_slice(&addr_of_index_va.to_le_bytes());
    img[rdata + 24..rdata + 32].copy_from_slice(&addr_of_cbs_va.to_le_bytes());
    img[rdata + 0x30..rdata + 0x38].copy_from_slice(&tls_cb_va.to_le_bytes());

    let int_rva = RDATA_RVA + 0x70;
    let iat_rva = RDATA_RVA + 0x80;
    let hint_rva = RDATA_RVA + 0x90;
    let dll_rva = RDATA_RVA + 0xB0;
    img[rdata + 0x40..rdata + 0x44].copy_from_slice(&int_rva.to_le_bytes());
    img[rdata + 0x4C..rdata + 0x50].copy_from_slice(&dll_rva.to_le_bytes());
    img[rdata + 0x50..rdata + 0x54].copy_from_slice(&iat_rva.to_le_bytes());
    img[rdata + 0x70..rdata + 0x78].copy_from_slice(&u64::from(hint_rva).to_le_bytes());
    img[rdata + 0x80..rdata + 0x88].copy_from_slice(&u64::from(hint_rva).to_le_bytes());
    img[rdata + 0x92..rdata + 0x9C].copy_from_slice(b"tp_tls_cb\0");
    img[rdata + 0xB0..rdata + 0xC0].copy_from_slice(b"tp_tls_host.dll\0");

    // .text (file 0x200, RVA 0x1000):
    // 0x00: sub rsp, 0x28; call [rip + disp32 -> IAT]; add rsp, 0x28; ret
    // 0x20: ret (entry point)
    let text = 0x200;
    let call_next_rip = TEXT_RVA + 4 + 6;
    let disp = (iat_rva as i32) - (call_next_rip as i32);
    img[text..text + 4].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    img[text + 4..text + 6].copy_from_slice(&[0xFF, 0x15]);
    img[text + 6..text + 10].copy_from_slice(&disp.to_le_bytes());
    img[text + 10..text + 15].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    img[text + 0x20] = 0xC3;

    // .reloc (file 0x800, RVA 0x3000): single block for page RDATA_RVA (0x2000)
    // Entries: 0x2010 (AddressOfIndex), 0x2018 (AddressOfCallBacks), 0x2030 (callback VA), 0x0000 (pad)
    let reloc = 0x800;
    img[reloc..reloc + 4].copy_from_slice(&RDATA_RVA.to_le_bytes());
    img[reloc + 4..reloc + 8].copy_from_slice(&16u32.to_le_bytes());
    img[reloc + 8..reloc + 10].copy_from_slice(&(0xA000u16 | 0x0010).to_le_bytes());
    img[reloc + 10..reloc + 12].copy_from_slice(&(0xA000u16 | 0x0018).to_le_bytes());
    img[reloc + 12..reloc + 14].copy_from_slice(&(0xA000u16 | 0x0030).to_le_bytes());
    img[reloc + 14..reloc + 16].copy_from_slice(&0u16.to_le_bytes());

    img
}

#[cfg(target_arch = "x86_64")]
#[test]
fn threadpool_work_and_queue_user_work_item_dispatch_static_tls_callbacks() {
    use std::sync::Mutex;

    static TLS_EVENTS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    nyxia_guest_fn! {
    unsafe extern "win64" fn tp_tls_cb(_hinst: usize, reason: u32, _reserved: usize) {
            TLS_EVENTS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(reason);
        }
    }

    TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner()).clear();

    let dir = TempDir::new("tp-tls");
    let pe_bytes = build_tls_callback_pe64();
    fs::write(dir.0.join("tp_tls.exe"), &pe_bytes).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    ctx.modules().register_export(
        "tp_tls_host.dll",
        "tp_tls_cb",
        tp_tls_cb as *const () as usize,
    );
    let _guard = KernelContext::enter(&ctx);
    unsafe { ctx.load_module("tp_tls.exe", None).unwrap() };

    // Clear DLL_PROCESS_ATTACH (1).
    {
        let mut events = TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(*events, vec![1]);
        events.clear();
    }

    let reg = make_registry();
    let create_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, *const c_void) -> usize) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateThreadpoolWork")) };
    let submit_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "SubmitThreadpoolWork")) };
    let wait_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize, i32)) = unsafe {
        std::mem::transmute(resolve_fn(
            &reg,
            "kernel32",
            "WaitForThreadpoolWorkCallbacks",
        ))
    };
    let close_work: nyxia_guest_fn_ptr!(extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "CloseThreadpoolWork")) };
    let queue_user_work_item: nyxia_guest_fn_ptr!(extern "win64" fn(usize, usize, u32) -> i32) =
        unsafe { std::mem::transmute(resolve_fn(&reg, "kernel32", "QueueUserWorkItem")) };

    // 1. SubmitThreadpoolWork must trigger DLL_THREAD_ATTACH (2) and DLL_THREAD_DETACH (3).
    let tp_seen = AtomicU32::new(0);
    let wk = create_work(
        nyxia_hle::tls_bridge::wrap_host_thunk(tp_work_check_ctx as *const () as usize),
        (&raw const tp_seen) as usize,
        std::ptr::null(),
    );
    assert_ne!(wk, 0);
    submit_work(wk);
    wait_work(wk, 0);
    close_work(wk);
    assert_eq!(tp_seen.load(Ordering::SeqCst), 1);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let len = TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner()).len();
        if len >= 2 || std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::yield_now();
    }
    {
        let mut events = TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            *events,
            vec![2, 3],
            "SubmitThreadpoolWork must dispatch DLL_THREAD_ATTACH (2) and DLL_THREAD_DETACH (3)"
        );
        events.clear();
    }

    // 2. QueueUserWorkItem must also trigger DLL_THREAD_ATTACH (2) and DLL_THREAD_DETACH (3).
    let done_event = ctx.create_event(true, false);
    let quwi_state = QuwiCheckState {
        seen: AtomicU32::new(0),
        done_event,
    };
    assert_ne!(
        queue_user_work_item(
            nyxia_hle::tls_bridge::wrap_host_thunk(quwi_check_ctx as *const () as usize),
            (&raw const quwi_state) as usize,
            0,
        ),
        0
    );
    assert_eq!(ctx.wait_for_single_object(done_event, 5_000), 0);
    assert_eq!(quwi_state.seen.load(Ordering::SeqCst), 1);
    let _ = ctx.close_handle(done_event);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let len = TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner()).len();
        if len >= 2 || std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::yield_now();
    }
    {
        let events = TLS_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            *events,
            vec![2, 3],
            "QueueUserWorkItem must dispatch DLL_THREAD_ATTACH (2) and DLL_THREAD_DETACH (3)"
        );
    }

    unsafe { ctx.unload_modules() };
}
