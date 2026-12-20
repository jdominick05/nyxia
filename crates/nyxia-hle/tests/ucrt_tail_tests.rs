use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::ucrt::runtime::CrtOnexitTable;
use nyxia_hle::ucrt::stdio::CrtFile;
use nyxia_hle::ucrt::time::CrtTm;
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
            "nyxia-hle-ucrt-tail-{prefix}-{}-{id}",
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

fn resolve_sym(reg: &ExportRegistry, module: &str, name: &str) -> usize {
    reg.resolve(
        module,
        &ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        },
    )
    .unwrap_or_else(|| panic!("missing export {module}!{name}"))
}

fn make_ctx(dir: &TempDir) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(&dir.0).unwrap());
    KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()))
}

unsafe fn read_cstr(ptr: *const u8) -> String {
    let mut bytes = Vec::new();
    let mut i = 0usize;
    loop {
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            break;
        }
        bytes.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

unsafe fn read_wstr(ptr: *const u16) -> String {
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        let u = unsafe { *ptr.add(i) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    String::from_utf16_lossy(&units)
}

fn to_wstr(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[test]
fn all_87_tail_exports_resolve_on_ucrtbase_and_api_sets() {
    let reg = make_registry();
    let exports: &[(&str, &str)] = &[
        // Convert (8)
        ("api-ms-win-crt-convert-l1-1-0.dll", "_itow_s"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "_wtoi"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "atol"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "btowc"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "wcstombs"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "wcstombs_s"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "wcstoul"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "wcstoull"),
        // Filesystem & Environment (6)
        ("api-ms-win-crt-environment-l1-1-0.dll", "_putenv_s"),
        ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wgetcwd"),
        ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wchdir"),
        ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wremove"),
        ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wrename"),
        ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wrmdir"),
        // Heap (6)
        ("api-ms-win-crt-heap-l1-1-0.dll", "_aligned_malloc"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "_aligned_offset_malloc"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "_aligned_free"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "_callnewh"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "_calloc_base"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "_free_base"),
        // Locale (8)
        ("api-ms-win-crt-locale-l1-1-0.dll", "setlocale"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "___lc_codepage_func"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "___lc_collate_cp_func"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "___lc_locale_name_func"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "___mb_cur_max_func"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "__pctype_func"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "_lock_locales"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "_unlock_locales"),
        // Math (13)
        ("api-ms-win-crt-math-l1-1-0.dll", "_dsign"),
        ("api-ms-win-crt-math-l1-1-0.dll", "_ldsign"),
        ("api-ms-win-crt-math-l1-1-0.dll", "_isnan"),
        ("api-ms-win-crt-math-l1-1-0.dll", "ceil"),
        ("api-ms-win-crt-math-l1-1-0.dll", "floor"),
        ("api-ms-win-crt-math-l1-1-0.dll", "sqrt"),
        ("api-ms-win-crt-math-l1-1-0.dll", "sqrtf"),
        ("api-ms-win-crt-math-l1-1-0.dll", "sinh"),
        ("api-ms-win-crt-math-l1-1-0.dll", "cosh"),
        ("api-ms-win-crt-math-l1-1-0.dll", "expm1"),
        ("api-ms-win-crt-math-l1-1-0.dll", "log1p"),
        ("api-ms-win-crt-math-l1-1-0.dll", "frexp"),
        ("api-ms-win-crt-math-l1-1-0.dll", "ldexp"),
        // Runtime (9)
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_beginthreadex"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_endthreadex"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_crt_at_quick_exit"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_execute_onexit_table"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_invoke_watson"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_set_new_handler"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_wassert"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "strerror"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "rand_s"),
        // Stdio & Low-level FD I/O (15)
        (
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnprintf_s",
        ),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_open"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_wopen"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_close"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_read"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_write"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_lseeki64"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_ftelli64"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_fsopen"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "_wfsopen"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "ferror"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "fputs"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "fgetwc"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "fputwc"),
        ("api-ms-win-crt-stdio-l1-1-0.dll", "ungetwc"),
        // String (14)
        ("api-ms-win-crt-string-l1-1-0.dll", "__strncnt"),
        ("api-ms-win-crt-string-l1-1-0.dll", "_wcsdup"),
        ("api-ms-win-crt-string-l1-1-0.dll", "isupper"),
        ("api-ms-win-crt-string-l1-1-0.dll", "iswalnum"),
        ("api-ms-win-crt-string-l1-1-0.dll", "iswdigit"),
        ("api-ms-win-crt-string-l1-1-0.dll", "iswspace"),
        ("api-ms-win-crt-string-l1-1-0.dll", "iswxdigit"),
        ("api-ms-win-crt-string-l1-1-0.dll", "strspn"),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcscpy_s"),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcsncat_s"),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcsncmp"),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcsncpy_s"),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcsnlen"),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcstok_s"),
        // Time (8)
        ("api-ms-win-crt-time-l1-1-0.dll", "_Getdays"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_Getmonths"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_Gettnames"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_Strftime"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_W_Getdays"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_W_Getmonths"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_W_Gettnames"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_Wcsftime"),
    ];

    assert_eq!(exports.len(), 87);
    for &(api_set, name) in exports {
        let sym = ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        };
        let addr_ucrt = reg.resolve("ucrtbase", &sym);
        let addr_api = reg.resolve(api_set, &sym);
        assert!(addr_ucrt.is_some(), "missing ucrtbase export for {name}");
        assert_eq!(
            addr_ucrt, addr_api,
            "api-set {api_set}!{name} did not route to ucrtbase"
        );
    }
}

#[test]
fn aligned_and_base_heap_behavior() {
    let reg = make_registry();
    let dir = TempDir::new("heap");
    let ctx = make_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);

    let aligned_malloc: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, usize) -> *mut c_void) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_aligned_malloc")) };
    let aligned_offset_malloc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(usize, usize, usize) -> *mut c_void
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_aligned_offset_malloc")) };
    let aligned_free: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_aligned_free")) };
    let calloc_base: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, usize) -> usize) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_calloc_base")) };
    let free_base: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_free_base")) };
    let set_new_handler: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> usize) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_set_new_handler")) };
    let callnewh: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_callnewh")) };
    let errno_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> *mut i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_errno")) };

    unsafe {
        // Invalid size == 0 and non-power-of-two alignment
        assert!(aligned_malloc(0, 16).is_null());
        assert_eq!(*errno_fn(), 22); // EINVAL

        assert!(aligned_malloc(64, 12).is_null());
        assert_eq!(*errno_fn(), 22);

        // Valid 64-byte aligned allocation
        let p = aligned_malloc(128, 64);
        assert!(!p.is_null());
        assert_eq!((p as usize) % 64, 0);
        std::ptr::write_bytes(p as *mut u8, 0xAB, 128);
        aligned_free(p);
        aligned_free(std::ptr::null_mut());

        // Offset-aligned allocation: (ptr + 12) % 32 == 0
        let po = aligned_offset_malloc(100, 32, 12);
        assert!(!po.is_null());
        assert_eq!((po as usize + 12) % 32, 0);
        std::ptr::write_bytes(po as *mut u8, 0xCD, 100);
        aligned_free(po);

        // _calloc_base & _free_base
        let cb = calloc_base(4, 16);
        assert_ne!(cb, 0);
        let slice = std::slice::from_raw_parts(cb as *const u8, 64);
        assert!(slice.iter().all(|&b| b == 0));
        free_base(cb);

        // _set_new_handler + _callnewh
        static HANDLER_CALLED: AtomicUsize = AtomicUsize::new(0);
        nyxia_guest_fn! {
        unsafe extern "win64" fn my_handler(sz: usize) -> i32 {
                    HANDLER_CALLED.store(sz, Ordering::SeqCst);
                    1
                }
        }
        let prev = set_new_handler(my_handler as *const () as usize);
        assert_eq!(prev, 0);
        assert_eq!(callnewh(4096), 1);
        assert_eq!(HANDLER_CALLED.load(Ordering::SeqCst), 4096);
        assert_eq!(set_new_handler(0), my_handler as *const () as usize);
        assert_eq!(callnewh(128), 0);
    }
}

#[test]
fn convert_and_wide_safe_strings() {
    let reg = make_registry();
    let dir = TempDir::new("str");
    let ctx = make_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);

    let itow_s: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32, *mut u16, usize, i32) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_itow_s")) };
    let wtoi: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_wtoi")) };
    let atol: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "atol")) };
    let btowc: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32) -> u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "btowc")) };
    let wcstombs_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut usize, *mut u8, usize, *const u16, usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "wcstombs_s")) };
    let wcstoul: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, *mut *mut u16, i32) -> u32
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "wcstoul")) };
    let wcscpy_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u16, usize, *const u16) -> i32
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "wcscpy_s")) };
    let wcsncpy_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u16, usize, *const u16, usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "wcsncpy_s")) };
    let wcsncat_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u16, usize, *const u16, usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "wcsncat_s")) };
    let wcstok_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u16, *const u16, *mut *mut u16) -> *mut u16
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "wcstok_s")) };
    let wcsdup: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> *mut u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_wcsdup")) };
    let free_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "free")) };

    unsafe {
        let mut wbuf = [0u16; 16];
        assert_eq!(itow_s(-42, wbuf.as_mut_ptr(), wbuf.len(), 10), 0);
        assert_eq!(read_wstr(wbuf.as_ptr()), "-42");
        assert_eq!(wtoi(wbuf.as_ptr()), -42);
        assert_eq!(itow_s(255, wbuf.as_mut_ptr(), 2, 16), 34); // ERANGE
        assert_eq!(wbuf[0], 0);

        assert_eq!(atol(b"  -12345abc\0".as_ptr()), -12345);
        assert_eq!(btowc(b'A' as i32), b'A' as u16);
        assert_eq!(btowc(-1), 0xFFFF);

        let hex_w = to_wstr("0x1a2b!");
        let mut endp: *mut u16 = std::ptr::null_mut();
        assert_eq!(wcstoul(hex_w.as_ptr(), &mut endp, 0), 0x1a2b);
        assert_eq!(*endp, b'!' as u16);

        let src_w = to_wstr("HelloWorld");
        let mut mb = [0u8; 6];
        let mut ret_len = 0usize;
        assert_eq!(
            wcstombs_s(
                &mut ret_len,
                mb.as_mut_ptr(),
                mb.len(),
                src_w.as_ptr(),
                usize::MAX
            ),
            80 // STRUNCATE
        );
        assert_eq!(ret_len, 6);
        assert_eq!(read_cstr(mb.as_ptr()), "Hello");

        // _TRUNCATE when string fits in destination (must not panic)
        let fit_w = to_wstr("Hi");
        let mut fit_mb = [0u8; 64];
        let mut fit_ret = 0usize;
        assert_eq!(
            wcstombs_s(
                &mut fit_ret,
                fit_mb.as_mut_ptr(),
                fit_mb.len(),
                fit_w.as_ptr(),
                usize::MAX
            ),
            0
        );
        assert_eq!(fit_ret, 3);
        assert_eq!(read_cstr(fit_mb.as_ptr()), "Hi");

        let mut dst = [0u16; 8];
        assert_eq!(
            wcscpy_s(dst.as_mut_ptr(), dst.len(), to_wstr("Hi").as_ptr()),
            0
        );
        assert_eq!(
            wcsncat_s(dst.as_mut_ptr(), dst.len(), to_wstr("There!").as_ptr(), 3),
            0
        );
        assert_eq!(read_wstr(dst.as_ptr()), "HiThe");

        let mut trunc_dst = [0u16; 4];
        assert_eq!(
            wcsncpy_s(
                trunc_dst.as_mut_ptr(),
                trunc_dst.len(),
                src_w.as_ptr(),
                usize::MAX
            ),
            80 // STRUNCATE
        );
        assert_eq!(read_wstr(trunc_dst.as_ptr()), "Hel");

        // wcstok_s
        let mut tok_buf = to_wstr("alpha,beta;gamma");
        let delim = to_wstr(",;");
        let mut ctx_ptr: *mut u16 = std::ptr::null_mut();
        let t1 = wcstok_s(tok_buf.as_mut_ptr(), delim.as_ptr(), &mut ctx_ptr);
        let t2 = wcstok_s(std::ptr::null_mut(), delim.as_ptr(), &mut ctx_ptr);
        let t3 = wcstok_s(std::ptr::null_mut(), delim.as_ptr(), &mut ctx_ptr);
        let t4 = wcstok_s(std::ptr::null_mut(), delim.as_ptr(), &mut ctx_ptr);
        assert_eq!(read_wstr(t1), "alpha");
        assert_eq!(read_wstr(t2), "beta");
        assert_eq!(read_wstr(t3), "gamma");
        assert!(t4.is_null());

        // _wcsdup + free
        let dup = wcsdup(src_w.as_ptr());
        assert!(!dup.is_null());
        assert_eq!(read_wstr(dup), "HelloWorld");
        free_fn(dup as usize);
    }
}

#[test]
fn locale_math_runtime_and_time_behavior() {
    let reg = make_registry();
    let dir = TempDir::new("misc");
    let ctx = make_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);

    let setlocale: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32, *const u8) -> *mut u8) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "setlocale")) };
    let pctype_func: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> *const u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "__pctype_func")) };
    let lock_locales: nyxia_guest_fn_ptr!(unsafe extern "win64" fn()) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_lock_locales")) };
    let unlock_locales: nyxia_guest_fn_ptr!(unsafe extern "win64" fn()) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_unlock_locales")) };

    let frexp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f64, *mut i32) -> f64) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "frexp")) };
    let ldexp: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f64, i32) -> f64) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "ldexp")) };
    let dsign: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f64) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_dsign")) };
    let isnan: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(f64) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_isnan")) };

    let exec_onexit: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut CrtOnexitTable) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_execute_onexit_table")) };
    let rand_s: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut u32) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "rand_s")) };

    let getdays: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> *mut u8) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_Getdays")) };
    let w_getmonths: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> *mut u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_W_Getmonths")) };
    let c_strftime: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u8, usize, *const u8, *const CrtTm, *mut c_void) -> usize
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_Strftime")) };
    let c_wcsftime: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut u16, usize, *const u16, *const CrtTm, *mut c_void) -> usize
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_Wcsftime")) };
    let free_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize)) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "free")) };

    unsafe {
        // Locale
        let lc = setlocale(0, b"C\0".as_ptr());
        assert!(!lc.is_null());
        assert_eq!(read_cstr(lc), "C");
        assert!(setlocale(0, b"en_US.UTF-8\0".as_ptr()).is_null());

        let pct = pctype_func();
        assert_eq!(*pct.offset(-1), 0); // EOF
        assert_eq!(*pct.add(b'A' as usize) & 0x81, 0x81); // _UPPER | _HEX
        assert_eq!(*pct.add(b'5' as usize) & 0x84, 0x84); // _DIGIT | _HEX
        assert_eq!(*pct.add(b' ' as usize) & 0x48, 0x48); // _SPACE | _BLANK

        // Reentrant locale lock
        lock_locales();
        lock_locales();
        unlock_locales();
        unlock_locales();

        // Math
        let mut exp = 0i32;
        let mant = frexp(12.0, &mut exp);
        assert!((mant - 0.75).abs() < 1e-12);
        assert_eq!(exp, 4);
        assert!((ldexp(mant, exp) - 12.0).abs() < 1e-12);
        assert_ne!(dsign(-0.0), 0);
        assert_eq!(dsign(1.0), 0);
        assert_eq!(isnan(f64::NAN), 1);
        assert_eq!(isnan(1.0), 0);

        // _execute_onexit_table LIFO
        static ORDER: AtomicUsize = AtomicUsize::new(0);
        nyxia_guest_fn! {
        unsafe extern "win64" fn fn_a() -> i32 {
                    ORDER.store(ORDER.load(Ordering::SeqCst) * 10 + 1, Ordering::SeqCst);
                    0
                }
        }
        nyxia_guest_fn! {
        unsafe extern "win64" fn fn_b() -> i32 {
                    ORDER.store(ORDER.load(Ordering::SeqCst) * 10 + 2, Ordering::SeqCst);
                    0
                }
        }
        let mut entries = [fn_a as *const () as usize, fn_b as *const () as usize];
        let mut table = CrtOnexitTable {
            first: entries.as_mut_ptr(),
            last: entries.as_mut_ptr().add(2),
            end: entries.as_mut_ptr().add(2),
        };
        assert_eq!(exec_onexit(&mut table), 0);
        assert_eq!(ORDER.load(Ordering::SeqCst), 21); // LIFO: B then A
        assert!(table.first.is_null());

        // rand_s
        let mut r = 0u32;
        assert_eq!(rand_s(std::ptr::null_mut()), 22);
        assert_eq!(rand_s(&mut r), 0);

        // Time formatting
        let days = getdays();
        assert!(read_cstr(days).starts_with(":Sun:Sunday:Mon:Monday:"));
        free_fn(days as usize);

        let months = w_getmonths();
        assert!(read_wstr(months).starts_with(":Jan:January:Feb:February:"));
        free_fn(months as usize);

        let tm = CrtTm {
            tm_sec: 5,
            tm_min: 30,
            tm_hour: 14,
            tm_mday: 9,
            tm_mon: 3,
            tm_year: 126, // 2026
            tm_wday: 4,
            tm_yday: 98,
            tm_isdst: 0,
        };
        let mut out_a = [0u8; 32];
        let n_a = c_strftime(
            out_a.as_mut_ptr(),
            out_a.len(),
            b"%Y-%m-%d %H:%M:%S\0".as_ptr(),
            &tm,
            std::ptr::null_mut(),
        );
        assert_eq!(n_a, 19);
        assert_eq!(read_cstr(out_a.as_ptr()), "2026-04-09 14:30:05");

        let mut out_w = [0u16; 32];
        let fmt_w = to_wstr("%Y-%m-%d");
        let n_w = c_wcsftime(
            out_w.as_mut_ptr(),
            out_w.len(),
            fmt_w.as_ptr(),
            &tm,
            std::ptr::null_mut(),
        );
        assert_eq!(n_w, 10);
        assert_eq!(read_wstr(out_w.as_ptr()), "2026-04-09");
    }
}

#[test]
fn stdio_vsnprintf_s_fd_io_and_sandbox_fs() {
    let reg = make_registry();
    let dir = TempDir::new("vfs");
    fs::create_dir_all(dir.0.join("sub")).unwrap();
    fs::write(dir.0.join("hello.txt"), b"HelloVFS!").unwrap();
    fs::write(dir.0.join("sub").join("rel.txt"), b"SubRel").unwrap();
    let ctx = make_ctx(&dir);
    let _guard = KernelContext::enter(&ctx);

    let vsnprintf_s: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u64, *mut u8, usize, usize, *const u8, usize, *const usize) -> i32
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "__stdio_common_vsnprintf_s")) };
    let open_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, i32, i32) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_open")) };
    let read_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32, *mut u8, u32) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_read")) };
    let write_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32, *const u8, u32) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_write")) };
    let lseeki64_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32, i64, i32) -> i64) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_lseeki64")) };
    let close_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(i32) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_close")) };

    let wchdir: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_wchdir")) };
    let wgetcwd: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut u16, i32) -> *mut u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_wgetcwd")) };
    let wremove: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_wremove")) };
    let putenv_s: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8, *const u8) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_putenv_s")) };
    let fsopen_fn: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u8, *const u8, i32) -> *mut CrtFile
    ) = unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_fsopen")) };
    let fclose_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut CrtFile) -> i32) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "fclose")) };
    let ftelli64_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut CrtFile) -> i64) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "_ftelli64")) };
    let fgetwc_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut CrtFile) -> u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "fgetwc")) };
    let ungetwc_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u16, *mut CrtFile) -> u16) =
        unsafe { std::mem::transmute(resolve_sym(&reg, "ucrtbase", "ungetwc")) };

    unsafe {
        // __stdio_common_vsnprintf_s with _TRUNCATE
        let mut sbuf = [0u8; 6];
        let args = [12345usize];
        let r = vsnprintf_s(
            0,
            sbuf.as_mut_ptr(),
            sbuf.len(),
            usize::MAX,
            b"v=%d\0".as_ptr(),
            0,
            args.as_ptr(),
        );
        assert_eq!(r, -1);
        assert_eq!(read_cstr(sbuf.as_ptr()), "v=123");

        // Low-level _open / _lseeki64 / _read / _close
        let fd = open_fn(b"C:\\hello.txt\0".as_ptr(), 0, 0);
        assert!(fd >= 3);
        assert_eq!(lseeki64_fn(fd, 5, 0), 5); // SEEK_SET
        let mut rbuf = [0u8; 8];
        assert_eq!(read_fn(fd, rbuf.as_mut_ptr(), 8), 4);
        assert_eq!(&rbuf[..4], b"VFS!");
        assert_eq!(close_fn(fd), 0);
        assert_eq!(write_fn(1, b"ok".as_ptr(), 2), 2);

        // _fsopen + _ftelli64 + fgetwc + ungetwc (C locale single-byte)
        let f = fsopen_fn(b"C:\\hello.txt\0".as_ptr(), b"rb\0".as_ptr(), 0);
        assert!(!f.is_null());
        assert_eq!(ftelli64_fn(f), 0);
        assert_eq!(fgetwc_fn(f), b'H' as u16);
        assert_eq!(ungetwc_fn(b'X' as u16, f), b'X' as u16);
        assert_eq!(ftelli64_fn(f), 0);
        assert_eq!(fgetwc_fn(f), b'X' as u16);
        assert_eq!(fgetwc_fn(f), b'e' as u16);
        assert_eq!(fclose_fn(f), 0);

        // Sandboxed _wchdir / _wgetcwd + relative _open / _wremove / _putenv_s
        assert_eq!(wchdir(to_wstr("C:\\sub").as_ptr()), 0);
        let mut cwd_buf = [0u16; 64];
        assert!(!wgetcwd(cwd_buf.as_mut_ptr(), 64).is_null());
        assert_eq!(read_wstr(cwd_buf.as_ptr()), "C:\\sub");
        let rel_fd = open_fn(b"rel.txt\0".as_ptr(), 0, 0);
        assert!(rel_fd >= 3);
        let mut rel_buf = [0u8; 8];
        assert_eq!(read_fn(rel_fd, rel_buf.as_mut_ptr(), 8), 6);
        assert_eq!(&rel_buf[..6], b"SubRel");
        assert_eq!(close_fn(rel_fd), 0);

        // `..` relative path from `C:\sub` resolves to `C:\hello.txt`
        let up_fd = open_fn(b"..\\hello.txt\0".as_ptr(), 0, 0);
        assert!(up_fd >= 3);
        assert_eq!(close_fn(up_fd), 0);

        assert_eq!(wchdir(to_wstr("C:\\").as_ptr()), 0);
        assert_eq!(wremove(to_wstr("C:\\hello.txt").as_ptr()), -1);
        assert!(dir.0.join("hello.txt").exists()); // host file untouched
        assert_eq!(putenv_s(b"NYXIA_TEST\0".as_ptr(), b"1\0".as_ptr()), 0);
    }
}
