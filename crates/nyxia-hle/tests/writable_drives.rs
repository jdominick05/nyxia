use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_hle::kernel::abi::{
    win64_close_handle, win64_create_event_a, win64_create_file_a, win64_create_file_w,
    win64_get_file_size_ex, win64_get_file_type, win64_get_last_error, win64_get_overlapped_result,
    win64_read_file, win64_set_file_pointer_ex, win64_wait_for_single_object, win64_write_file,
};
use nyxia_hle::kernel::{
    CREATE_ALWAYS, CREATE_NEW, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_DIR_NOT_EMPTY,
    ERROR_DIRECTORY, ERROR_FILE_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_HANDLE_EOF,
    ERROR_INVALID_PARAMETER, ERROR_NEGATIVE_SEEK, ERROR_NOT_SAME_DEVICE, ERROR_PATH_NOT_FOUND,
    ERROR_SUCCESS, FILE_BEGIN, FILE_CURRENT, FILE_END, GENERIC_READ, GENERIC_WRITE, OPEN_ALWAYS,
    OPEN_EXISTING, Overlapped, TRUNCATE_EXISTING, WAIT_OBJECT_0, register_kernel_exports,
};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::win32_extra::{
    BY_HANDLE_FILE_INFORMATION, WIN32_FILE_ATTRIBUTE_DATA, WIN32_FIND_DATAW,
};
use nyxia_hle::{
    ExportRegistry, INVALID_HANDLE_VALUE, KernelContext, clear_hle_trace, hle_trace_stderr_enabled,
    nyxia_guest_fn_ptr, recent_hle_calls, set_hle_trace_stderr,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;
const ERROR_NO_MORE_FILES: u32 = 18;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;

static TRACE_LOCK: Mutex<()> = Mutex::new(());

struct TraceGuard {
    prev: bool,
}

impl TraceGuard {
    fn new(enabled: bool) -> Self {
        let prev = hle_trace_stderr_enabled();
        clear_hle_trace();
        set_hle_trace_stderr(enabled);
        Self { prev }
    }
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        clear_hle_trace();
        set_hle_trace_stderr(self.prev);
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-wdrive-test-{prefix}-{}-{id}",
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

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn c(s: &str) -> Vec<u8> {
    let mut v = s.as_bytes().to_vec();
    v.push(0);
    v
}

fn decode_w_array(units: &[u16]) -> String {
    let len = units.iter().position(|&u| u == 0).unwrap_or(units.len());
    String::from_utf16_lossy(&units[..len])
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

struct FsApi {
    create_file2: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, u32, u32, u32, *const c_void) -> u64
    ),
    create_dir_w: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16, *const c_void) -> i32),
    delete_file_w: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> i32),
    remove_dir_w: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> i32),
    move_file_ex_w:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16, *const u16, u32) -> i32),
    set_end_of_file: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> i32),
    flush_file_buffers: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> i32),
    get_attr_a: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u8) -> u32),
    get_attr_w: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16) -> u32),
    get_attr_ex_w: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u16, i32, *mut WIN32_FILE_ATTRIBUTE_DATA) -> i32
    ),
    get_info:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64, *mut BY_HANDLE_FILE_INFORMATION) -> i32),
    find_first_w:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*const u16, *mut WIN32_FIND_DATAW) -> isize),
    find_first_ex_w: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *const u16,
            u32,
            *mut WIN32_FIND_DATAW,
            u32,
            *mut c_void,
            u32,
        ) -> isize
    ),
    find_next_w: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize, *mut WIN32_FIND_DATAW) -> i32),
    find_close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(isize) -> i32),
    get_temp_path_w: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u32, *mut u16) -> u32),
}

impl FsApi {
    fn new() -> Self {
        let reg = make_registry();
        unsafe {
            Self {
                create_file2: std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateFile2")),
                create_dir_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "CreateDirectoryW")),
                delete_file_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "DeleteFileW")),
                remove_dir_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "RemoveDirectoryW")),
                move_file_ex_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "MoveFileExW")),
                set_end_of_file: std::mem::transmute(resolve_fn(&reg, "kernel32", "SetEndOfFile")),
                flush_file_buffers: std::mem::transmute(resolve_fn(
                    &reg,
                    "kernel32",
                    "FlushFileBuffers",
                )),
                get_attr_a: std::mem::transmute(resolve_fn(&reg, "kernel32", "GetFileAttributesA")),
                get_attr_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "GetFileAttributesW")),
                get_attr_ex_w: std::mem::transmute(resolve_fn(
                    &reg,
                    "kernel32",
                    "GetFileAttributesExW",
                )),
                get_info: std::mem::transmute(resolve_fn(
                    &reg,
                    "kernel32",
                    "GetFileInformationByHandle",
                )),
                find_first_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "FindFirstFileW")),
                find_first_ex_w: std::mem::transmute(resolve_fn(
                    &reg,
                    "kernel32",
                    "FindFirstFileExW",
                )),
                find_next_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "FindNextFileW")),
                find_close: std::mem::transmute(resolve_fn(&reg, "kernel32", "FindClose")),
                get_temp_path_w: std::mem::transmute(resolve_fn(&reg, "kernel32", "GetTempPathW")),
            }
        }
    }
}

fn make_ctx(vfs_dir: &Path) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(vfs_dir).unwrap());
    KernelContext::new(vfs, default_memory().into(), default_clock().into())
}

fn make_ctx_with_storage(vfs_dir: &Path, storage_dir: &Path) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(vfs_dir).unwrap());
    KernelContext::with_storage_root(
        vfs,
        default_memory().into(),
        default_clock().into(),
        storage_dir.to_path_buf(),
    )
}

#[test]
fn bare_drive_roots_return_directory_attribute_and_temp_path_exists() {
    let vfs = TempDir::new("bare-vfs");
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    for root in [
        "settings:",
        "settings:\\",
        "SETTINGS:/",
        r"\\?\settings:\",
        r"\\.\settings:/",
        "t:",
        "t:\\",
        r"\\?\t:\",
        "p:",
        "p:\\",
        "pls:",
        "PLS:\\",
        r"\\.\pls:/",
    ] {
        let wp = w(root);
        let cp = c(root);
        unsafe {
            assert_eq!(
                (api.get_attr_w)(wp.as_ptr()),
                FILE_ATTRIBUTE_DIRECTORY,
                "GetFileAttributesW({root})"
            );
            assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
            assert_eq!(
                (api.get_attr_a)(cp.as_ptr()),
                FILE_ATTRIBUTE_DIRECTORY,
                "GetFileAttributesA({root})"
            );
            let mut data = WIN32_FILE_ATTRIBUTE_DATA::default();
            assert_eq!((api.get_attr_ex_w)(wp.as_ptr(), 0, &mut data), 1);
            assert_eq!(data.dw_file_attributes, FILE_ATTRIBUTE_DIRECTORY);
            assert_eq!(data.n_file_size_low, 0);
        }
    }

    // GetTempPathW returns T:\Temp\ which must exist on demand as a directory.
    let mut temp_buf = [0u16; 64];
    let len = unsafe { (api.get_temp_path_w)(temp_buf.len() as u32, temp_buf.as_mut_ptr()) };
    assert!(len > 0);
    let temp_str = decode_w_array(&temp_buf[..len as usize]);
    assert_eq!(temp_str, "T:\\Temp\\");
    let temp_w = w(&temp_str);
    assert_eq!(
        unsafe { (api.get_attr_w)(temp_w.as_ptr()) },
        FILE_ATTRIBUTE_DIRECTORY
    );
}

#[test]
fn ephemeral_storage_is_isolated_and_cleaned_up_while_persistent_survives_drop() {
    let vfs = TempDir::new("iso-vfs");
    let ephemeral_dir: PathBuf;
    {
        let ctx1 = make_ctx(vfs.path());
        let ctx2 = make_ctx(vfs.path());
        ephemeral_dir = ctx1.storage_root().expect("ephemeral root").to_path_buf();
        assert_ne!(ctx1.storage_root(), ctx2.storage_root());
        assert!(ephemeral_dir.exists());

        let _g1 = KernelContext::enter(&ctx1);
        let h = ctx1.create_file(
            r"settings:\secret.cfg",
            GENERIC_READ | GENERIC_WRITE,
            CREATE_ALWAYS,
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(ctx1.write_file(h, b"ctx1").unwrap(), 4);
        ctx1.close_handle(h).unwrap();
        drop(_g1);

        let _g2 = KernelContext::enter(&ctx2);
        assert_eq!(
            ctx2.create_file(r"settings:\secret.cfg", GENERIC_READ, OPEN_EXISTING),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(win64_get_last_error(), ERROR_FILE_NOT_FOUND);
    }
    assert!(
        !ephemeral_dir.exists(),
        "ephemeral storage dir should be removed on KernelContext drop"
    );

    // Persistent storage root survives context drop.
    let persist = TempDir::new("persist");
    {
        let ctx1 = make_ctx_with_storage(vfs.path(), persist.path());
        let h = ctx1.create_file(r"p:\save.bin", GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(ctx1.write_file(h, b"persistent!").unwrap(), 11);
        ctx1.close_handle(h).unwrap();
    }
    assert!(persist.path().exists());
    {
        let ctx2 = make_ctx_with_storage(vfs.path(), persist.path());
        // p: and pls: share <storage_root>/pls/
        let h = ctx2.create_file(r"pls:\save.bin", GENERIC_READ, OPEN_EXISTING);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        let mut buf = [0u8; 16];
        let n = ctx2.read_file(h, &mut buf).unwrap();
        assert_eq!(&buf[..n as usize], b"persistent!");
        ctx2.close_handle(h).unwrap();
    }
}

#[test]
fn creation_dispositions_and_exact_win32_error_codes() {
    let vfs = TempDir::new("disp-vfs");
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    // Missing file in existing drive root -> ERROR_FILE_NOT_FOUND.
    assert_eq!(
        ctx.create_file(r"settings:\missing.bin", GENERIC_READ, OPEN_EXISTING),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_FILE_NOT_FOUND);

    // Missing parent directory -> ERROR_PATH_NOT_FOUND.
    assert_eq!(
        ctx.create_file(
            r"settings:\no_such_dir\file.bin",
            GENERIC_READ | GENERIC_WRITE,
            CREATE_ALWAYS
        ),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_PATH_NOT_FOUND);

    // Invalid creation disposition -> ERROR_INVALID_PARAMETER.
    assert_eq!(
        ctx.create_file(r"settings:\bad.bin", GENERIC_WRITE, 0),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_INVALID_PARAMETER);
    assert_eq!(
        ctx.create_file(r"settings:\bad.bin", GENERIC_WRITE, 99),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_INVALID_PARAMETER);

    // CREATE_NEW on new file succeeds with ERROR_SUCCESS.
    let h = ctx.create_file(
        r"settings:\item.bin",
        GENERIC_READ | GENERIC_WRITE,
        CREATE_NEW,
    );
    assert_ne!(h, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(ctx.write_file(h, b"ABCDEF").unwrap(), 6);
    ctx.close_handle(h).unwrap();

    // CREATE_NEW on existing file fails with ERROR_FILE_EXISTS.
    assert_eq!(
        ctx.create_file(
            r"settings:\item.bin",
            GENERIC_READ | GENERIC_WRITE,
            CREATE_NEW
        ),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_FILE_EXISTS);

    // OPEN_ALWAYS on existing file succeeds with ERROR_ALREADY_EXISTS and preserves data.
    let h_open_ex = ctx.create_file(
        r"settings:\item.bin",
        GENERIC_READ | GENERIC_WRITE,
        OPEN_ALWAYS,
    );
    assert_ne!(h_open_ex, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(ctx.get_file_size_ex(h_open_ex).unwrap(), 6);
    ctx.close_handle(h_open_ex).unwrap();

    // OPEN_ALWAYS on new file succeeds with ERROR_SUCCESS.
    let h_open_new = ctx.create_file(
        r"settings:\item2.bin",
        GENERIC_READ | GENERIC_WRITE,
        OPEN_ALWAYS,
    );
    assert_ne!(h_open_new, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    ctx.close_handle(h_open_new).unwrap();

    // TRUNCATE_EXISTING without write access fails with ERROR_ACCESS_DENIED.
    assert_eq!(
        ctx.create_file(r"settings:\item.bin", GENERIC_READ, TRUNCATE_EXISTING),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

    // TRUNCATE_EXISTING on missing file fails with ERROR_FILE_NOT_FOUND.
    assert_eq!(
        ctx.create_file(r"settings:\absent.bin", GENERIC_WRITE, TRUNCATE_EXISTING),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_FILE_NOT_FOUND);

    // TRUNCATE_EXISTING with write access succeeds and truncates to 0.
    let h_trunc = ctx.create_file(
        r"settings:\item.bin",
        GENERIC_READ | GENERIC_WRITE,
        TRUNCATE_EXISTING,
    );
    assert_ne!(h_trunc, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(ctx.get_file_size_ex(h_trunc).unwrap(), 0);
    assert_eq!(ctx.write_file(h_trunc, b"XYZ").unwrap(), 3);
    ctx.close_handle(h_trunc).unwrap();

    // CREATE_ALWAYS on existing file succeeds with ERROR_ALREADY_EXISTS and truncates.
    let h_ca = ctx.create_file(
        r"settings:\item.bin",
        GENERIC_READ | GENERIC_WRITE,
        CREATE_ALWAYS,
    );
    assert_ne!(h_ca, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(ctx.get_file_size_ex(h_ca).unwrap(), 0);
    ctx.close_handle(h_ca).unwrap();

    // CreateFileA and CreateFile2 work end-to-end.
    let ca_path = c(r"t:\via_a.dat");
    let ha = unsafe {
        win64_create_file_a(
            ca_path.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            0,
            CREATE_ALWAYS,
            0,
            0,
        )
    };
    assert_ne!(ha, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(win64_close_handle(ha), 1);

    let c2_path = w(r"t:\via_2.dat");
    let h2 = unsafe {
        (api.create_file2)(
            c2_path.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            CREATE_ALWAYS,
            std::ptr::null(),
        )
    };
    assert_ne!(h2, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(win64_close_handle(h2), 1);

    // Opening a directory with CreateFileW fails with ERROR_ACCESS_DENIED.
    let dir_w = w(r"settings:\");
    assert_eq!(
        unsafe { win64_create_file_w(dir_w.as_ptr(), GENERIC_READ, 0, 0, OPEN_EXISTING, 0, 0) },
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
}

#[test]
fn sequential_and_overlapped_io_seek_truncate_flush_and_handle_info() {
    let vfs = TempDir::new("io-vfs");
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    let path_w = w(r"settings:\config.xml");
    let h = unsafe {
        win64_create_file_w(
            path_w.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            0,
            CREATE_ALWAYS,
            0,
            0,
        )
    };
    assert_ne!(h, INVALID_HANDLE_VALUE);
    assert_eq!(win64_get_file_type(h as isize), 1); // FILE_TYPE_DISK

    // Sequential write.
    let payload = b"0123456789ABCDEF";
    let mut written = 0u32;
    assert_eq!(
        unsafe {
            win64_write_file(
                h as isize,
                payload.as_ptr(),
                payload.len() as u32,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(written, 16);

    // Dynamic size & handle info without FILE_ATTRIBUTE_READONLY.
    let mut sz = 0i64;
    assert_eq!(unsafe { win64_get_file_size_ex(h, &mut sz) }, 1);
    assert_eq!(sz, 16);
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    assert_eq!(unsafe { (api.get_info)(h, &mut info) }, 1);
    assert_eq!(info.n_file_size_low, 16);
    assert_eq!(info.dw_file_attributes & FILE_ATTRIBUTE_READONLY, 0);
    assert_eq!(info.dw_file_attributes, FILE_ATTRIBUTE_NORMAL);

    // Seek back to start and test FILE_CURRENT / FILE_END / negative seek.
    let mut pos = 0i64;
    assert_eq!(
        unsafe { win64_set_file_pointer_ex(h, 0, &mut pos, FILE_BEGIN) },
        1
    );
    assert_eq!(pos, 0);
    assert_eq!(
        unsafe { win64_set_file_pointer_ex(h, 4, &mut pos, FILE_CURRENT) },
        1
    );
    assert_eq!(pos, 4);
    assert_eq!(
        unsafe { win64_set_file_pointer_ex(h, -1, &mut pos, FILE_BEGIN) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_NEGATIVE_SEEK);

    // OVERLAPPED write extending past EOF with event low-bit flag set.
    let h_ev = win64_create_event_a(0, 1, 0, std::ptr::null());
    let mut ov_w = Overlapped {
        offset: 20,
        h_event: h_ev | 1,
        ..Default::default()
    };
    let mut ov_written = 0u32;
    assert_eq!(
        unsafe {
            win64_write_file(
                h as isize,
                b"HELLO".as_ptr(),
                5,
                &mut ov_written,
                (&raw mut ov_w).cast(),
            )
        },
        1
    );
    assert_eq!(ov_written, 5);
    assert_eq!(ov_w.internal, 0);
    assert_eq!(ov_w.internal_high, 5);
    assert_eq!(win64_wait_for_single_object(h_ev, 0), WAIT_OBJECT_0);

    let mut transferred = 0u32;
    assert_eq!(
        unsafe { win64_get_overlapped_result(h, &ov_w, &mut transferred, 1) },
        1
    );
    assert_eq!(transferred, 5);
    assert_eq!(ctx.get_file_size_ex(h).unwrap(), 25);

    // Sequential cursor remained at 4.
    let mut seq = [0u8; 4];
    let mut read = 0u32;
    assert_eq!(
        unsafe { win64_read_file(h, seq.as_mut_ptr(), 4, &mut read, 0) },
        1
    );
    assert_eq!(&seq, b"4567");

    // OVERLAPPED read at offset 20.
    let mut ov_r = Overlapped {
        offset: 20,
        ..Default::default()
    };
    let mut rbuf = [0u8; 5];
    assert_eq!(
        unsafe { win64_read_file(h, rbuf.as_mut_ptr(), 5, &mut read, (&raw mut ov_r) as usize) },
        1
    );
    assert_eq!(read, 5);
    assert_eq!(&rbuf, b"HELLO");

    // OVERLAPPED read past EOF returns 0 with ERROR_HANDLE_EOF.
    let mut ov_eof = Overlapped {
        offset: 25,
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            win64_read_file(
                h,
                rbuf.as_mut_ptr(),
                5,
                &mut read,
                (&raw mut ov_eof) as usize,
            )
        },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_HANDLE_EOF);

    // Flush and truncate via SetEndOfFile at offset 10.
    assert_eq!(unsafe { (api.flush_file_buffers)(h as usize) }, 1);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(
        unsafe { win64_set_file_pointer_ex(h, 10, &mut pos, FILE_BEGIN) },
        1
    );
    assert_eq!(unsafe { (api.set_end_of_file)(h as usize) }, 1);
    assert_eq!(ctx.get_file_size_ex(h).unwrap(), 10);
    assert_eq!(
        unsafe { win64_set_file_pointer_ex(h, 0, &mut pos, FILE_END) },
        1
    );
    assert_eq!(pos, 10);
    assert_eq!(win64_close_handle(h_ev), 1);
    assert_eq!(win64_close_handle(h), 1);

    // Read-only handle rejects writes, SetEndOfFile, and FlushFileBuffers.
    let h_ro = ctx.create_file(r"settings:\config.xml", GENERIC_READ, OPEN_EXISTING);
    assert_ne!(h_ro, INVALID_HANDLE_VALUE);
    assert_eq!(
        unsafe {
            win64_write_file(
                h_ro as isize,
                b"x".as_ptr(),
                1,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    let mut ov_ro = Overlapped::default();
    assert_eq!(
        unsafe {
            win64_write_file(
                h_ro as isize,
                b"x".as_ptr(),
                1,
                &mut written,
                (&raw mut ov_ro).cast(),
            )
        },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { (api.set_end_of_file)(h_ro as usize) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { (api.flush_file_buffers)(h_ro as usize) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(win64_close_handle(h_ro), 1);

    // Write-only handle rejects sequential and OVERLAPPED reads.
    let h_wo = ctx.create_file(r"settings:\config.xml", GENERIC_WRITE, OPEN_EXISTING);
    assert_ne!(h_wo, INVALID_HANDLE_VALUE);
    assert_eq!(
        unsafe { win64_read_file(h_wo, rbuf.as_mut_ptr(), 4, &mut read, 0) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    let mut ov_wo = Overlapped::default();
    assert_eq!(
        unsafe {
            win64_read_file(
                h_wo,
                rbuf.as_mut_ptr(),
                4,
                &mut read,
                (&raw mut ov_wo) as usize,
            )
        },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(win64_close_handle(h_wo), 1);
}

#[test]
fn directories_enumeration_move_and_delete() {
    let vfs = TempDir::new("dir-vfs");
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    // Missing parent directory -> ERROR_PATH_NOT_FOUND.
    let deep = w(r"t:\parent\child");
    assert_eq!(
        unsafe { (api.create_dir_w)(deep.as_ptr(), std::ptr::null()) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_PATH_NOT_FOUND);

    // CreateDirectoryW succeeds, duplicate returns ERROR_ALREADY_EXISTS.
    let sub = w(r"t:\sub");
    assert_eq!(
        unsafe { (api.create_dir_w)(sub.as_ptr(), std::ptr::null()) },
        1
    );
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(
        unsafe { (api.create_dir_w)(sub.as_ptr(), std::ptr::null()) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(
        unsafe { (api.get_attr_w)(sub.as_ptr()) },
        FILE_ATTRIBUTE_DIRECTORY
    );

    // Populate two files in t:\sub\.
    for (name, data) in [
        (r"t:\sub\a.dat", b"aaa".as_slice()),
        (r"t:\sub\b.txt", b"bbbbb".as_slice()),
    ] {
        let h = ctx.create_file(name, GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(ctx.write_file(h, data).unwrap(), data.len() as u32);
        ctx.close_handle(h).unwrap();
    }

    // FindFirstFileW / FindNextFileW / FindClose enumerate with writable attributes.
    let pat = w(r"t:\sub\*");
    let mut fdata = WIN32_FIND_DATAW::default();
    let hf = unsafe { (api.find_first_w)(pat.as_ptr(), &mut fdata) };
    assert_ne!(hf, -1);
    let mut found = vec![(
        decode_w_array(&fdata.c_file_name),
        fdata.dw_file_attributes,
        fdata.n_file_size_low,
    )];
    while unsafe { (api.find_next_w)(hf, &mut fdata) } != 0 {
        found.push((
            decode_w_array(&fdata.c_file_name),
            fdata.dw_file_attributes,
            fdata.n_file_size_low,
        ));
    }
    assert_eq!(win64_get_last_error(), ERROR_NO_MORE_FILES);
    assert_eq!(unsafe { (api.find_close)(hf) }, 1);
    assert_eq!(
        found,
        vec![
            ("a.dat".to_string(), FILE_ATTRIBUTE_NORMAL, 3),
            ("b.txt".to_string(), FILE_ATTRIBUTE_NORMAL, 5),
        ]
    );

    // FindFirstFileExW wildcard filter.
    let pat_dat = w(r"t:\sub\*.dat");
    let hf2 = unsafe {
        (api.find_first_ex_w)(pat_dat.as_ptr(), 0, &mut fdata, 0, std::ptr::null_mut(), 0)
    };
    assert_ne!(hf2, -1);
    assert_eq!(decode_w_array(&fdata.c_file_name), "a.dat");
    assert_eq!(unsafe { (api.find_next_w)(hf2, &mut fdata) }, 0);
    assert_eq!(unsafe { (api.find_close)(hf2) }, 1);

    // RemoveDirectoryW fails on non-empty dir and on regular file.
    assert_eq!(unsafe { (api.remove_dir_w)(sub.as_ptr()) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_DIR_NOT_EMPTY);
    let a_dat = w(r"t:\sub\a.dat");
    assert_eq!(unsafe { (api.remove_dir_w)(a_dat.as_ptr()) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_DIRECTORY);

    // DeleteFileW fails on directory.
    assert_eq!(unsafe { (api.delete_file_w)(sub.as_ptr()) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

    // MoveFileExW rejects overwrite without flag, succeeds with MOVEFILE_REPLACE_EXISTING.
    let b_txt = w(r"t:\sub\b.txt");
    assert_eq!(
        unsafe { (api.move_file_ex_w)(a_dat.as_ptr(), b_txt.as_ptr(), 0) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ALREADY_EXISTS);
    assert_eq!(
        unsafe { (api.move_file_ex_w)(a_dat.as_ptr(), b_txt.as_ptr(), MOVEFILE_REPLACE_EXISTING) },
        1
    );
    assert_eq!(
        unsafe { (api.get_attr_w)(a_dat.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );

    // Cross-drive move between t: and settings: fails with ERROR_NOT_SAME_DEVICE.
    let dst_settings = w(r"settings:\moved.txt");
    assert_eq!(
        unsafe { (api.move_file_ex_w)(b_txt.as_ptr(), dst_settings.as_ptr(), 0) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_NOT_SAME_DEVICE);

    // p: <-> pls: share the same drive root, so MoveFileExW succeeds.
    let hp = ctx.create_file(
        r"p:\shared.bin",
        GENERIC_READ | GENERIC_WRITE,
        CREATE_ALWAYS,
    );
    assert_ne!(hp, INVALID_HANDLE_VALUE);
    ctx.close_handle(hp).unwrap();
    let p_src = w(r"p:\shared.bin");
    let pls_dst = w(r"pls:\renamed.bin");
    assert_eq!(
        unsafe { (api.move_file_ex_w)(p_src.as_ptr(), pls_dst.as_ptr(), 0) },
        1
    );
    assert_eq!(
        unsafe { (api.get_attr_w)(pls_dst.as_ptr()) },
        FILE_ATTRIBUTE_NORMAL
    );

    // Delete file and remove now-empty directory.
    assert_eq!(unsafe { (api.delete_file_w)(b_txt.as_ptr()) }, 1);
    assert_eq!(unsafe { (api.delete_file_w)(b_txt.as_ptr()) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_FILE_NOT_FOUND);
    assert_eq!(unsafe { (api.remove_dir_w)(sub.as_ptr()) }, 1);
    assert_eq!(
        unsafe { (api.get_attr_w)(sub.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );
}

#[test]
fn title_vfs_remains_strictly_read_only_and_isolated_from_writable_drives() {
    let vfs = TempDir::new("ro-vfs");
    fs::write(vfs.path().join("title.bin"), b"TITLE").unwrap();
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    // TitleVfs file is NOT visible under writable drives.
    assert_eq!(
        ctx.create_file(r"t:\title.bin", GENERIC_READ, OPEN_EXISTING),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_FILE_NOT_FOUND);

    // Read-only attributes still include FILE_ATTRIBUTE_READONLY.
    let gv = w(r"G:\title.bin");
    assert_eq!(
        unsafe { (api.get_attr_w)(gv.as_ptr()) },
        FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY
    );

    // Writes/creates/deletes/mkdirs/moves on G:, D:, and unqualified paths fail ERROR_ACCESS_DENIED.
    for path in [r"G:\title.bin", r"D:\title.bin", "title.bin"] {
        assert_eq!(
            ctx.create_file(path, GENERIC_WRITE, OPEN_EXISTING),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
        assert_eq!(
            ctx.create_file(path, GENERIC_READ, CREATE_ALWAYS),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
        let wp = w(path);
        assert_eq!(
            unsafe { (api.create_dir_w)(wp.as_ptr(), std::ptr::null()) },
            0
        );
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
        assert_eq!(unsafe { (api.delete_file_w)(wp.as_ptr()) }, 0);
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
        assert_eq!(unsafe { (api.remove_dir_w)(wp.as_ptr()) }, 0);
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    }

    // Cross-boundary move between TitleVfs and writable drive fails ERROR_ACCESS_DENIED.
    let settings_dst = w(r"settings:\stolen.bin");
    assert_eq!(
        unsafe { (api.move_file_ex_w)(gv.as_ptr(), settings_dst.as_ptr(), 0) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(
        unsafe { (api.move_file_ex_w)(settings_dst.as_ptr(), gv.as_ptr(), 0) },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

    // Existing open VFS handle rejects WriteFile, SetEndOfFile, and FlushFileBuffers.
    let hv = ctx.create_file(r"G:\title.bin", GENERIC_READ, OPEN_EXISTING);
    assert_ne!(hv, INVALID_HANDLE_VALUE);
    let mut written = 0u32;
    assert_eq!(
        unsafe {
            win64_write_file(
                hv as isize,
                b"NOPE".as_ptr(),
                4,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        0
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { (api.set_end_of_file)(hv as usize) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(unsafe { (api.flush_file_buffers)(hv as usize) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(win64_close_handle(hv), 1);
}

#[test]
fn sandboxing_rejects_traversal_nul_unc_embedded_colons_and_symlinks() {
    let vfs = TempDir::new("sb-vfs");
    let storage = TempDir::new("sb-storage");
    let outside = TempDir::new("sb-outside");
    let outside_secret = outside.path().join("secret.txt");
    fs::write(&outside_secret, b"OUTSIDE").unwrap();

    let ctx = make_ctx_with_storage(vfs.path(), storage.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    for bad in [
        r"settings:\..\escape.txt",
        r"t:\sub\..\..\escape.txt",
        r"p:\..\escape.txt",
        r"pls:\..\escape.txt",
        "settings:\\foo\0bar",
        r"\\server\share\file.txt",
        "//server/share/file.txt",
        r"\\?\UNC\server\share\file.txt",
        r"settings:\\server\share\file.txt",
        r"settings:\C:\Windows\win.ini",
        r"t:\file.txt:stream",
    ] {
        assert_eq!(
            ctx.create_file(bad, GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS),
            INVALID_HANDLE_VALUE,
            "create_file should reject {bad:?}"
        );
        assert_eq!(win64_get_last_error(), ERROR_INVALID_PARAMETER);
        // Also verify via wide thunk when there are no embedded NULs.
        if !bad.contains('\0') {
            let wp = w(bad);
            assert_eq!(
                unsafe { (api.get_attr_w)(wp.as_ptr()) },
                INVALID_FILE_ATTRIBUTES,
                "GetFileAttributesW should reject {bad:?}"
            );
            assert_eq!(
                unsafe { (api.create_dir_w)(wp.as_ptr(), std::ptr::null()) },
                0,
                "CreateDirectoryW should reject {bad:?}"
            );
            assert_eq!(
                unsafe { (api.delete_file_w)(wp.as_ptr()) },
                0,
                "DeleteFileW should reject {bad:?}"
            );
        }
    }

    // Attempt symlink escape test if the platform allows unprivileged symlink creation.
    let settings_root = storage.path().join("settings");
    fs::create_dir_all(&settings_root).unwrap();
    let link_path = settings_root.join("escape_link.txt");
    let link_created = {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside_secret, &link_path).is_ok()
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(&outside_secret, &link_path).is_ok()
        }
    };
    if link_created {
        let lp = w(r"settings:\escape_link.txt");
        assert_eq!(
            ctx.create_file(r"settings:\escape_link.txt", GENERIC_READ, OPEN_EXISTING),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
        assert_eq!(
            unsafe { (api.get_attr_w)(lp.as_ptr()) },
            INVALID_FILE_ATTRIBUTES
        );
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
        assert_eq!(unsafe { (api.delete_file_w)(lp.as_ptr()) }, 0);
        assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

        // FindFirstFileW skips symlinks completely.
        let pat = w(r"settings:\*");
        let mut fdata = WIN32_FIND_DATAW::default();
        assert_eq!(unsafe { (api.find_first_w)(pat.as_ptr(), &mut fdata) }, -1);
    }
}

#[test]
fn writable_drive_traces_are_gated_by_hle_trace_stderr_enabled() {
    let _lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let vfs = TempDir::new("trace-vfs");
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    let h = ctx.create_file(r"t:\trace.dat", GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS);
    assert_ne!(h, INVALID_HANDLE_VALUE);

    {
        let _trace = TraceGuard::new(false);
        let mut written = 0u32;
        assert_eq!(
            unsafe {
                win64_write_file(
                    h as isize,
                    b"abc".as_ptr(),
                    3,
                    &mut written,
                    std::ptr::null_mut(),
                )
            },
            1
        );
        assert_eq!(unsafe { (api.flush_file_buffers)(h as usize) }, 1);
        assert_eq!(unsafe { (api.set_end_of_file)(h as usize) }, 1);
        let calls = recent_hle_calls(64);
        assert!(
            !calls.iter().any(|c| c.contains("WriteFile")
                || c.contains("FlushFileBuffers")
                || c.contains("SetEndOfFile")),
            "unexpected trace entries while disabled: {calls:?}"
        );
    }

    {
        let _trace = TraceGuard::new(true);
        let mut written = 0u32;
        assert_eq!(
            unsafe {
                win64_write_file(
                    h as isize,
                    b"xyz".as_ptr(),
                    3,
                    &mut written,
                    std::ptr::null_mut(),
                )
            },
            1
        );
        assert_eq!(unsafe { (api.flush_file_buffers)(h as usize) }, 1);
        assert_eq!(unsafe { (api.set_end_of_file)(h as usize) }, 1);
        let calls = recent_hle_calls(32);
        assert!(calls.iter().any(|c| c.contains("WriteFile")));
        assert!(calls.iter().any(|c| c.contains("FlushFileBuffers")));
        assert!(calls.iter().any(|c| c.contains("SetEndOfFile")));
    }

    assert_eq!(win64_close_handle(h), 1);
}

#[test]
fn non_ascii_device_prefix_create_always_readonly_and_file_append_data() {
    const FILE_APPEND_DATA: u32 = 0x0000_0004;

    let vfs = TempDir::new("edge-vfs");
    let ctx = make_ctx(vfs.path());
    let _guard = KernelContext::enter(&ctx);
    let api = FsApi::new();

    // 1. Non-ASCII char right after \\?\ or \\.\ must not panic on UTF-8 slicing.
    for path in ["\\\\?\\é\\file.bin", "\\\\.\\日本語\\a.txt", "\\\\?\\ué\\x"] {
        assert_eq!(
            ctx.create_file(path, GENERIC_READ, OPEN_EXISTING),
            INVALID_HANDLE_VALUE
        );
        let wp = w(path);
        assert_eq!(
            unsafe { (api.get_attr_w)(wp.as_ptr()) },
            INVALID_FILE_ATTRIBUTES
        );
    }

    // 2. CREATE_ALWAYS without write access on an existing file must fail closed
    //    with ERROR_ACCESS_DENIED without truncating its contents.
    let h_seed = ctx.create_file(
        r"settings:\keep.bin",
        GENERIC_READ | GENERIC_WRITE,
        CREATE_ALWAYS,
    );
    assert_ne!(h_seed, INVALID_HANDLE_VALUE);
    assert_eq!(ctx.write_file(h_seed, b"KEEPME123").unwrap(), 9);
    ctx.close_handle(h_seed).unwrap();

    assert_eq!(
        ctx.create_file(r"settings:\keep.bin", GENERIC_READ, CREATE_ALWAYS),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

    let h_check = ctx.create_file(r"settings:\keep.bin", GENERIC_READ, OPEN_EXISTING);
    assert_ne!(h_check, INVALID_HANDLE_VALUE);
    assert_eq!(ctx.get_file_size_ex(h_check).unwrap(), 9);
    ctx.close_handle(h_check).unwrap();

    // 3. FILE_APPEND_DATA without general write access appends at EOF (both sequential
    //    and OVERLAPPED), allows FlushFileBuffers, and rejects SetEndOfFile / CREATE_ALWAYS
    //    truncation / TRUNCATE_EXISTING with ERROR_ACCESS_DENIED.
    assert_eq!(
        ctx.create_file(r"settings:\keep.bin", FILE_APPEND_DATA, CREATE_ALWAYS),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(
        ctx.create_file(r"settings:\keep.bin", FILE_APPEND_DATA, TRUNCATE_EXISTING),
        INVALID_HANDLE_VALUE
    );
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

    let h_app = ctx.create_file(
        r"settings:\keep.bin",
        GENERIC_READ | FILE_APPEND_DATA,
        OPEN_EXISTING,
    );
    assert_ne!(h_app, INVALID_HANDLE_VALUE);
    // Even if cursor is at 0, sequential write appends to EOF.
    let mut written = 0u32;
    assert_eq!(
        unsafe {
            win64_write_file(
                h_app as isize,
                b"_SEQ".as_ptr(),
                4,
                &mut written,
                std::ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(written, 4);
    // Even with OVERLAPPED offset 0, append-only write appends to EOF.
    let mut ov = Overlapped {
        offset: 0,
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            win64_write_file(
                h_app as isize,
                b"_OV".as_ptr(),
                3,
                &mut written,
                (&raw mut ov).cast(),
            )
        },
        1
    );
    assert_eq!(written, 3);
    assert_eq!(unsafe { (api.flush_file_buffers)(h_app as usize) }, 1);
    assert_eq!(unsafe { (api.set_end_of_file)(h_app as usize) }, 0);
    assert_eq!(win64_get_last_error(), ERROR_ACCESS_DENIED);

    // Verify combined file contents.
    let mut pos = 0i64;
    assert_eq!(
        unsafe { win64_set_file_pointer_ex(h_app, 0, &mut pos, FILE_BEGIN) },
        1
    );
    let mut buf = [0u8; 32];
    let n = ctx.read_file(h_app, &mut buf).unwrap() as usize;
    assert_eq!(&buf[..n], b"KEEPME123_SEQ_OV");
    ctx.close_handle(h_app).unwrap();
}
