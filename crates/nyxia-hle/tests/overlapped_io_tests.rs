use nyxia_hle::nyxia_guest_fn_ptr;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nyxia_hle::kernel::abi::{
    win64_close_handle, win64_create_event_a, win64_get_file_size_ex, win64_get_last_error,
    win64_get_overlapped_result, win64_get_overlapped_result_ex, win64_read_file,
    win64_wait_for_single_object,
};
use nyxia_hle::kernel::{
    ERROR_HANDLE_EOF, ERROR_SUCCESS, GENERIC_READ, OPEN_EXISTING, Overlapped, STATUS_END_OF_FILE,
    WAIT_OBJECT_0, WAIT_TIMEOUT, register_kernel_exports,
};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::{
    ExportRegistry, KernelContext, clear_hle_trace, hle_trace_stderr_enabled, recent_hle_calls,
    set_hle_trace_stderr,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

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
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-ov-test-{prefix}-{}-{id}",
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

fn make_ctx(dir: &Path) -> Arc<KernelContext> {
    let vfs = Arc::new(LooseDirVfs::open(dir).unwrap());
    KernelContext::new(vfs, default_memory().into(), default_clock().into())
}

#[test]
fn overlapped_struct_layout_matches_win64() {
    assert_eq!(size_of::<Overlapped>(), 32);
    assert_eq!(offset_of!(Overlapped, internal), 0);
    assert_eq!(offset_of!(Overlapped, internal_high), 8);
    assert_eq!(offset_of!(Overlapped, offset), 16);
    assert_eq!(offset_of!(Overlapped, offset_high), 20);
    assert_eq!(offset_of!(Overlapped, h_event), 24);
}

#[test]
fn overlapped_exports_are_registered() {
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    for module in [
        "kernel32.dll",
        "kernelbase.dll",
        "api-ms-win-core-io-l1-1-0.dll",
        "api-ms-win-core-io-l1-1-1.dll",
    ] {
        for sym in ["GetOverlappedResult", "GetOverlappedResultEx"] {
            let resolved = reg.resolve(
                module,
                &ImportSymbol::Name {
                    hint: 0,
                    name: sym.to_string(),
                },
            );
            assert!(resolved.is_some(), "missing {sym} on {module}");
        }
    }
}

#[test]
fn overlapped_read_at_offset_preserves_cursor_and_signals_event() {
    let tmp = TempDir::new("read-offset");
    let data = b"0123456789ABCDEFHelloOverlapped!";
    fs::write(tmp.path().join("sample.bin"), data).unwrap();

    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);

    let h_file = ctx.create_file("G:\\sample.bin", GENERIC_READ, OPEN_EXISTING);

    // Advance sequential cursor by 4 bytes.
    let mut seq_buf = [0u8; 4];
    let mut seq_read = 0u32;
    let ok = unsafe {
        win64_read_file(
            h_file,
            seq_buf.as_mut_ptr(),
            seq_buf.len() as u32,
            &mut seq_read,
            0,
        )
    };
    assert_eq!(ok, 1);
    assert_eq!(seq_read, 4);
    assert_eq!(&seq_buf, b"0123");

    // Manual-reset unsignaled event, with low-bit flag (h_event | 1).
    let h_event = win64_create_event_a(0, 1, 0, std::ptr::null());
    assert_ne!(h_event, 0);
    assert_eq!(win64_wait_for_single_object(h_event, 0), WAIT_TIMEOUT);

    let mut ov = Overlapped {
        offset: 16,
        offset_high: 0,
        h_event: h_event | 1,
        ..Default::default()
    };
    let mut ov_buf = [0u8; 15];
    let mut ov_read = 0u32;
    let ov_ok = unsafe {
        win64_read_file(
            h_file,
            ov_buf.as_mut_ptr(),
            ov_buf.len() as u32,
            &mut ov_read,
            (&raw mut ov) as usize,
        )
    };
    assert_eq!(ov_ok, 1);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(ov_read, 15);
    assert_eq!(&ov_buf, b"HelloOverlapped");
    assert_eq!(ov.internal, 0);
    assert_eq!(ov.internal_high, 15);
    assert_eq!(win64_wait_for_single_object(h_event, 0), WAIT_OBJECT_0);

    // GetOverlappedResult & GetOverlappedResultEx should both succeed with 15 bytes.
    let mut transferred = 0u32;
    let gor = unsafe { win64_get_overlapped_result(h_file, &ov, &mut transferred, 1) };
    assert_eq!(gor, 1);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(transferred, 15);

    let mut transferred_ex = 0u32;
    let gor_ex = unsafe { win64_get_overlapped_result_ex(h_file, &ov, &mut transferred_ex, 10, 0) };
    assert_eq!(gor_ex, 1);
    assert_eq!(win64_get_last_error(), ERROR_SUCCESS);
    assert_eq!(transferred_ex, 15);

    // Sequential cursor must still be at 4.
    let mut seq_buf2 = [0u8; 4];
    let mut seq_read2 = 0u32;
    let ok2 = unsafe {
        win64_read_file(
            h_file,
            seq_buf2.as_mut_ptr(),
            seq_buf2.len() as u32,
            &mut seq_read2,
            0,
        )
    };
    assert_eq!(ok2, 1);
    assert_eq!(seq_read2, 4);
    assert_eq!(&seq_buf2, b"4567");

    assert_eq!(win64_close_handle(h_event), 1);
    assert_eq!(win64_close_handle(h_file), 1);
}

#[test]
fn overlapped_read_at_eof_sets_error_handle_eof_and_signals_event() {
    let tmp = TempDir::new("read-eof");
    fs::write(tmp.path().join("short.bin"), b"ABCD").unwrap();

    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);

    let h_file = ctx.create_file("G:\\short.bin", GENERIC_READ, OPEN_EXISTING);
    let h_event = win64_create_event_a(0, 1, 0, std::ptr::null());
    assert_ne!(h_event, 0);

    let mut ov = Overlapped {
        offset: 4,
        offset_high: 0,
        h_event,
        ..Default::default()
    };
    let mut buf = [0u8; 16];
    let mut bytes_read = 99u32;
    let ok = unsafe {
        win64_read_file(
            h_file,
            buf.as_mut_ptr(),
            buf.len() as u32,
            &mut bytes_read,
            (&raw mut ov) as usize,
        )
    };
    assert_eq!(ok, 0);
    assert_eq!(win64_get_last_error(), ERROR_HANDLE_EOF);
    assert_eq!(bytes_read, 0);
    assert_eq!(ov.internal, STATUS_END_OF_FILE);
    assert_eq!(ov.internal_high, 0);
    assert_eq!(win64_wait_for_single_object(h_event, 0), WAIT_OBJECT_0);

    let mut transferred = 77u32;
    let gor = unsafe { win64_get_overlapped_result(h_file, &ov, &mut transferred, 0) };
    assert_eq!(gor, 0);
    assert_eq!(win64_get_last_error(), ERROR_HANDLE_EOF);
    assert_eq!(transferred, 0);

    assert_eq!(win64_close_handle(h_event), 1);
    assert_eq!(win64_close_handle(h_file), 1);
}

#[test]
fn file_io_trace_is_zero_overhead_when_disabled_and_records_when_enabled() {
    let _lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("trace-gating");
    fs::write(tmp.path().join("trace.bin"), b"HelloTrace!").unwrap();

    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);
    let h_file = ctx.create_file("G:\\trace.bin", GENERIC_READ, OPEN_EXISTING);

    let get_info_addr = {
        let mut reg = ExportRegistry::new();
        nyxia_hle::register_win32_extra_exports(&mut reg);
        reg.resolve(
            "kernel32.dll",
            &ImportSymbol::Name {
                hint: 0,
                name: "GetFileInformationByHandle".to_string(),
            },
        )
        .unwrap()
    };
    let get_info: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(u64, *mut [u8; 52]) -> i32) =
        unsafe { std::mem::transmute(get_info_addr) };

    // Disabled: no trace entries recorded.
    {
        let _trace = TraceGuard::new(false);
        let mut sz = 0i64;
        assert_eq!(unsafe { win64_get_file_size_ex(h_file, &mut sz) }, 1);
        let mut info = [0u8; 52];
        assert_eq!(unsafe { get_info(h_file, &mut info) }, 1);
        let mut buf = [0u8; 5];
        let mut read = 0u32;
        assert_eq!(
            unsafe { win64_read_file(h_file, buf.as_mut_ptr(), 5, &mut read, 0) },
            1
        );
        assert!(recent_hle_calls(16).is_empty());
    }

    // Enabled: entries recorded for GetFileSizeEx, GetFileInformationByHandle, ReadFile.
    {
        let _trace = TraceGuard::new(true);
        let mut sz = 0i64;
        assert_eq!(unsafe { win64_get_file_size_ex(h_file, &mut sz) }, 1);
        let mut info = [0u8; 52];
        assert_eq!(unsafe { get_info(h_file, &mut info) }, 1);
        let mut ov = Overlapped {
            offset: 5,
            ..Default::default()
        };
        let mut buf = [0u8; 6];
        let mut read = 0u32;
        assert_eq!(
            unsafe {
                win64_read_file(
                    h_file,
                    buf.as_mut_ptr(),
                    6,
                    &mut read,
                    (&raw mut ov) as usize,
                )
            },
            1
        );
        let calls = recent_hle_calls(16);
        assert!(calls.iter().any(|c| c.contains("GetFileSizeEx")));
        assert!(
            calls
                .iter()
                .any(|c| c.contains("GetFileInformationByHandle"))
        );
        assert!(calls.iter().any(|c| c.contains("ReadFile")));
    }

    assert_eq!(win64_close_handle(h_file), 1);
}
