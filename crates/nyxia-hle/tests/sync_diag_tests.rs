use nyxia_hle::nyxia_guest_fn;
#[cfg(target_arch = "x86_64")]
use nyxia_hle::nyxia_guest_fn_ptr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use nyxia_hle::kernel::{KernelContext, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
use nyxia_hle::trace::{
    HLE_EXCEPTION_TRACE_LIMIT, HLE_PROCESS_EXIT_TRACE_LIMIT, HLE_SLOW_WAIT_TRACE_LIMIT,
    HLE_XMEM_TRACE_LIMIT,
};
use nyxia_hle::{
    clear_hle_trace, hle_trace_stderr_enabled, recent_hle_calls, record_hle_call,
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
            "nyxia-hle-sync-{prefix}-{}-{id}",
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

fn parse_waited_us(line: &str) -> u128 {
    let marker = "waited_us=";
    let start = line
        .find(marker)
        .unwrap_or_else(|| panic!("missing waited_us in {line}"))
        + marker.len();
    let rest = &line[start..];
    let end = rest.find(')').unwrap_or(rest.len());
    rest[..end]
        .parse::<u128>()
        .unwrap_or_else(|e| panic!("bad waited_us in {line}: {e}"))
}

#[test]
fn wait_diagnostics_gate_threshold_format_and_cap() {
    use std::sync::atomic::AtomicU32;

    use nyxia_hle::kernel::MAXIMUM_WAIT_OBJECTS;

    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("wait-diag");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);

    let unsignaled = ctx.create_event(false, false);
    let signaled = ctx.create_event(false, true);
    let cv_box = Box::new([0u64; 8]);
    let cs_box = Box::new([0u64; 8]);
    let srw_box = Box::new([0u64; 8]);
    let cv_addr = cv_box.as_ptr() as usize;
    let cs_addr = cs_box.as_ptr() as usize;
    let srw_addr = srw_box.as_ptr() as usize;
    ctx.initialize_condition_variable(cv_addr);
    ctx.initialize_critical_section(cs_addr);
    ctx.initialize_srw_lock(srw_addr);

    // Disabled tracing: slow/timeout/failed waits add nothing to the ring.
    {
        let _trace = TraceGuard::new(false);
        let value = AtomicU32::new(7u32);
        let compare = 7u32;
        assert_eq!(ctx.wait_for_single_object(unsignaled, 1), WAIT_TIMEOUT);
        assert_eq!(ctx.wait_for_single_object(0xDEAD_BEEF, 0), WAIT_FAILED);
        assert!(!unsafe {
            ctx.wait_on_address(
                (&value as *const AtomicU32).cast::<u8>(),
                (&compare as *const u32).cast::<u8>(),
                4,
                1,
            )
        });
        assert!(!ctx.sleep_condition_variable_cs(0, 0, 1));
        assert!(!ctx.sleep_condition_variable_srw(0, 0, 1, 0));
        ctx.enter_critical_section(cs_addr);
        assert!(!ctx.sleep_condition_variable_cs(cv_addr, cs_addr, 1));
        ctx.leave_critical_section(cs_addr);
        assert!(recent_hle_calls(32).is_empty());
    }

    {
        let _trace = TraceGuard::new(true);

        // Fast signaled wait produces no line.
        clear_hle_trace();
        assert_eq!(ctx.wait_for_single_object(signaled, 0), WAIT_OBJECT_0);
        let calls = recent_hle_calls(32);
        assert!(
            calls
                .iter()
                .all(|line| !line.contains("WaitForSingleObject")),
            "{calls:?}"
        );

        // Immediate zero-timeout polls that do not block produce no line.
        clear_hle_trace();
        assert_eq!(ctx.wait_for_single_object(unsignaled, 0), WAIT_TIMEOUT);
        let two_poll = [unsignaled, unsignaled];
        assert_eq!(
            ctx.wait_for_multiple_objects(&two_poll, false, 0),
            WAIT_TIMEOUT
        );
        ctx.enter_critical_section(cs_addr);
        assert!(!ctx.sleep_condition_variable_cs(cv_addr, cs_addr, 0));
        ctx.leave_critical_section(cs_addr);
        ctx.acquire_srw_exclusive(srw_addr);
        assert!(!ctx.sleep_condition_variable_srw(cv_addr, srw_addr, 0, 0));
        ctx.release_srw_exclusive(srw_addr);
        let value = AtomicU32::new(7u32);
        let compare = 7u32;
        assert!(!unsafe {
            ctx.wait_on_address(
                (&value as *const AtomicU32).cast::<u8>(),
                (&compare as *const u32).cast::<u8>(),
                4,
                0,
            )
        });
        let calls = recent_hle_calls(32);
        assert!(
            calls.is_empty(),
            "immediate zero-timeout polls must not emit slow-wait trace lines: {calls:?}"
        );

        // Slow timed-out wait logs waited_us >= 100ms.
        clear_hle_trace();
        assert_eq!(ctx.wait_for_single_object(unsignaled, 120), WAIT_TIMEOUT);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        let line = &calls[0];
        assert!(line.contains("WaitForSingleObject(h="), "{line}");
        assert!(line.contains("timeout_ms=120"), "{line}");
        assert!(line.contains("result=0x102"), "{line}");
        assert!(parse_waited_us(line) >= 100_000, "{line}");

        // Invalid-handle failure logs immediately with waited_us=0.
        clear_hle_trace();
        assert_eq!(ctx.wait_for_single_object(0xDEAD_BEEF, 0), WAIT_FAILED);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(
                "WaitForSingleObject(h=0xdeadbeef, timeout_ms=0) -> result=0xffffffff (waited_us=0)"
            ),
            "{:?}",
            calls[0]
        );

        // WaitForMultipleObjects slow timeout includes h0.
        clear_hle_trace();
        let two = [unsignaled, unsignaled];
        assert_eq!(
            ctx.wait_for_multiple_objects(&two, false, 110),
            WAIT_TIMEOUT
        );
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        let line = &calls[0];
        assert!(
            line.contains("WaitForMultipleObjects(count=2, wait_all=false, h0="),
            "{line}"
        );
        assert!(line.contains(&format!("h0={unsignaled:#x}")), "{line}");
        assert!(line.contains("timeout_ms=110"), "{line}");
        assert!(line.contains("result=0x102"), "{line}");
        assert!(parse_waited_us(line) >= 100_000, "{line}");

        // Immediate invalid args / invalid handle failures log waited_us=0.
        clear_hle_trace();
        assert_eq!(ctx.wait_for_multiple_objects(&[], false, 0), WAIT_FAILED);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(
                "WaitForMultipleObjects(count=0, wait_all=false, timeout_ms=0) -> result=0xffffffff (waited_us=0)"
            ),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let bad = [0xDEAD_BEEFu64];
        assert_eq!(ctx.wait_for_multiple_objects(&bad, true, 0), WAIT_FAILED);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(
                "WaitForMultipleObjects(count=1, wait_all=true, h0=0xdeadbeef, timeout_ms=0) -> result=0xffffffff (waited_us=0)"
            ),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let many = [signaled; MAXIMUM_WAIT_OBJECTS + 1];
        assert_eq!(ctx.wait_for_multiple_objects(&many, false, 0), WAIT_FAILED);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "WaitForMultipleObjects(count={}, wait_all=false, h0={signaled:#x}, timeout_ms=0) -> result=0xffffffff (waited_us=0)",
                MAXIMUM_WAIT_OBJECTS + 1
            )),
            "{:?}",
            calls[0]
        );

        // Condition variable waits.
        clear_hle_trace();
        ctx.enter_critical_section(cs_addr);
        assert!(!ctx.sleep_condition_variable_cs(cv_addr, cs_addr, 110));
        ctx.leave_critical_section(cs_addr);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        let line = &calls[0];
        assert!(
            line.contains(&format!(
                "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms=110) -> result=0"
            )),
            "{line}"
        );
        assert!(parse_waited_us(line) >= 100_000, "{line}");

        clear_hle_trace();
        ctx.acquire_srw_exclusive(srw_addr);
        assert!(!ctx.sleep_condition_variable_srw(cv_addr, srw_addr, 110, 0));
        ctx.release_srw_exclusive(srw_addr);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        let line = &calls[0];
        assert!(
            line.contains(&format!(
                "SleepConditionVariableSRW(cv={cv_addr:#x}, srw={srw_addr:#x}, timeout_ms=110, flags=0x0) -> result=0"
            )),
            "{line}"
        );
        assert!(parse_waited_us(line) >= 100_000, "{line}");

        // WaitOnAddress timeout logs; immediate mismatch does not.
        let value = AtomicU32::new(7u32);
        let compare = 7u32;
        clear_hle_trace();
        assert!(!unsafe {
            ctx.wait_on_address(
                (&value as *const AtomicU32).cast::<u8>(),
                (&compare as *const u32).cast::<u8>(),
                4,
                110,
            )
        });
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        let line = &calls[0];
        let addr = (&value as *const AtomicU32) as usize;
        assert!(
            line.contains(&format!(
                "WaitOnAddress(addr={addr:#x}, size=4, timeout_ms=110) -> result=0"
            )),
            "{line}"
        );
        assert!(parse_waited_us(line) >= 100_000, "{line}");

        let value2 = AtomicU32::new(8u32);
        let compare2 = 7u32;
        clear_hle_trace();
        assert!(unsafe {
            ctx.wait_on_address(
                (&value2 as *const AtomicU32).cast::<u8>(),
                (&compare2 as *const u32).cast::<u8>(),
                4,
                0,
            )
        });
        assert!(recent_hle_calls(32).is_empty());

        // Category cap: exactly HLE_SLOW_WAIT_TRACE_LIMIT lines.
        clear_hle_trace();
        for _ in 0..(HLE_SLOW_WAIT_TRACE_LIMIT + 8) {
            assert_eq!(ctx.wait_for_single_object(0xDEAD_BEEF, 0), WAIT_FAILED);
        }
        let calls = recent_hle_calls(256);
        assert_eq!(
            calls
                .iter()
                .filter(|line| line.contains("WaitForSingleObject("))
                .count(),
            HLE_SLOW_WAIT_TRACE_LIMIT
        );
    }
}

#[test]
fn trace_ring_lock_not_held_across_blocking_wait() {
    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("ring-lock");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);
    let unsignaled = ctx.create_event(false, false);
    let _trace = TraceGuard::new(true);

    let waiter_ctx = Arc::clone(&ctx);
    let waiter = thread::spawn(move || {
        let _g = KernelContext::enter(&waiter_ctx);
        waiter_ctx.wait_for_single_object(unsignaled, 400)
    });
    thread::sleep(Duration::from_millis(20));
    let started = Instant::now();
    record_hle_call("probe-entry");
    let recent = recent_hle_calls(1);
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(250),
        "trace ring mutex was contended across a blocking wait: {elapsed:?}"
    );
    assert!(
        recent.len() == 1 && recent[0].contains("probe-entry"),
        "{recent:?}"
    );
    assert_eq!(waiter.join().unwrap(), WAIT_TIMEOUT);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn resume_thread_trace_reports_previous_suspend_count_and_is_gated() {
    use nyxia_hle::kernel::CREATE_SUSPENDED;
    use nyxia_hle::kernel::abi::{win64_create_thread, win64_resume_thread};

    nyxia_guest_fn! {
    extern "win64" fn worker(_param: usize) -> u32 {
            0
        }
    }

    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("resume-trace");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);

    {
        let _trace = TraceGuard::new(true);
        let mut tid = 0u32;
        let th = unsafe {
            win64_create_thread(
                0,
                0,
                worker as *const () as usize,
                0,
                CREATE_SUSPENDED,
                &mut tid,
            )
        };
        assert_ne!(th, 0);
        clear_hle_trace();

        assert_eq!(win64_resume_thread(th), 1);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!("ResumeThread(h={th:#x}) -> prev_suspend=1")),
            "{:?}",
            calls[0]
        );

        assert_eq!(win64_resume_thread(th), 0);
        let calls = recent_hle_calls(32);
        assert!(
            calls
                .iter()
                .any(|line| line.contains(&format!("ResumeThread(h={th:#x}) -> prev_suspend=0"))),
            "{calls:?}"
        );

        clear_hle_trace();
        assert_eq!(win64_resume_thread(0xDEAD_BEEF), u32::MAX);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("ResumeThread(h=0xdeadbeef) -> FAILED (prev_suspend=0xffffffff)"),
            "{:?}",
            calls[0]
        );

        assert_eq!(ctx.wait_for_single_object(th, 2000), WAIT_OBJECT_0);
        assert!(ctx.close_handle(th).is_ok());
    }

    {
        let _trace = TraceGuard::new(false);
        let mut tid = 0u32;
        let th = unsafe {
            win64_create_thread(
                0,
                0,
                worker as *const () as usize,
                0,
                CREATE_SUSPENDED,
                &mut tid,
            )
        };
        assert_ne!(th, 0);
        clear_hle_trace();
        assert_eq!(win64_resume_thread(th), 1);
        assert!(recent_hle_calls(32).is_empty());
        assert_eq!(win64_resume_thread(th), 0);
        assert!(recent_hle_calls(32).is_empty());
        assert_eq!(ctx.wait_for_single_object(th, 2000), WAIT_OBJECT_0);
        assert!(ctx.close_handle(th).is_ok());
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn exit_terminate_raise_trace_gated_and_capped() {
    use nyxia_hle::ExportRegistry;
    use nyxia_hle::kernel::abi::{win64_exit_process, win64_terminate_process};
    use nyxia_hle::kernel::register_kernel_exports;
    use nyxia_hle::pe::ImportSymbol;

    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("exit-trace");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    let resolve_kernel = |name: &str| -> usize {
        reg.resolve(
            "kernelbase",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing kernelbase!{name}"))
    };
    let raise_exception: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, u32, u32, *const usize)
    ) = unsafe { std::mem::transmute(resolve_kernel("RaiseException")) };
    let raise_fail_fast: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const std::ffi::c_void, *const std::ffi::c_void, u32)
    ) = unsafe { std::mem::transmute(resolve_kernel("RaiseFailFastException")) };

    {
        let _trace = TraceGuard::new(false);
        clear_hle_trace();
        win64_exit_process(7);
        assert_eq!(win64_terminate_process(0, 8), 1);
        unsafe { raise_exception(0xE000_0001, 0, 0, std::ptr::null()) };
        unsafe { raise_fail_fast(std::ptr::null(), std::ptr::null(), 0) };
        let calls = recent_hle_calls(32);
        assert!(calls.is_empty(), "{calls:?}");
    }

    {
        let _trace = TraceGuard::new(true);

        clear_hle_trace();
        win64_exit_process(7);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(calls[0].contains("ExitProcess(code=7)"), "{:?}", calls[0]);

        clear_hle_trace();
        assert_eq!(win64_terminate_process(0, 8), 1);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("TerminateProcess(code=8)"),
            "{:?}",
            calls[0]
        );
        assert!(!calls[0].contains("ExitProcess("), "{:?}", calls[0]);

        clear_hle_trace();
        unsafe { raise_exception(0xE000_0001, 0, 0, std::ptr::null()) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("RaiseException(code=0xe0000001, flags=0x0, argc=0)"),
            "{:?}",
            calls[0]
        );

        // Exception category cap across RaiseException calls.
        clear_hle_trace();
        for _ in 0..(HLE_EXCEPTION_TRACE_LIMIT + 5) {
            unsafe { raise_exception(0xE000_0001, 0, 0, std::ptr::null()) };
        }
        let calls = recent_hle_calls(256);
        assert_eq!(
            calls
                .iter()
                .filter(|line| line.contains("RaiseException("))
                .count(),
            HLE_EXCEPTION_TRACE_LIMIT
        );
        // Budget is exhausted, so RaiseFailFastException shares the cap and emits nothing.
        unsafe { raise_fail_fast(std::ptr::null(), std::ptr::null(), 3) };
        let calls = recent_hle_calls(256);
        assert_eq!(
            calls
                .iter()
                .filter(|line| line.contains("RaiseFailFastException("))
                .count(),
            0
        );

        // clear_hle_trace resets the Exception budget for RaiseFailFastException.
        clear_hle_trace();
        unsafe { raise_fail_fast(std::ptr::null(), std::ptr::null(), 3) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("RaiseFailFastException(flags=0x3)"),
            "{:?}",
            calls[0]
        );

        // ProcessExit category cap shared by ExitProcess and TerminateProcess.
        clear_hle_trace();
        for i in 0..(HLE_PROCESS_EXIT_TRACE_LIMIT + 4) {
            if i % 2 == 0 {
                win64_exit_process(i as u32);
            } else {
                assert_eq!(win64_terminate_process(0, i as u32), 1);
            }
        }
        let calls = recent_hle_calls(256);
        let exit_lines = calls
            .iter()
            .filter(|line| line.contains("ExitProcess("))
            .count();
        let terminate_lines = calls
            .iter()
            .filter(|line| line.contains("TerminateProcess("))
            .count();
        assert_eq!(exit_lines + terminate_lines, HLE_PROCESS_EXIT_TRACE_LIMIT);
        assert_eq!(exit_lines, HLE_PROCESS_EXIT_TRACE_LIMIT / 2);
        assert_eq!(terminate_lines, HLE_PROCESS_EXIT_TRACE_LIMIT / 2);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn exception_registration_and_filter_trace_gated_shared_capped_and_reset() {
    use nyxia_hle::ExportRegistry;
    use nyxia_hle::kernel::register_kernel_exports;
    use nyxia_hle::pe::ImportSymbol;

    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("exception-registration-trace");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
    let resolve_kernel = |name: &str| -> usize {
        reg.resolve(
            "kernelbase",
            &ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            },
        )
        .unwrap_or_else(|| panic!("missing kernelbase!{name}"))
    };
    let add_veh: nyxia_guest_fn_ptr!(extern "win64" fn(u32, usize) -> usize) =
        unsafe { std::mem::transmute(resolve_kernel("AddVectoredExceptionHandler")) };
    let remove_veh: nyxia_guest_fn_ptr!(extern "win64" fn(usize) -> u32) =
        unsafe { std::mem::transmute(resolve_kernel("RemoveVectoredExceptionHandler")) };
    let set_uef: nyxia_guest_fn_ptr!(extern "win64" fn(usize) -> usize) =
        unsafe { std::mem::transmute(resolve_kernel("SetUnhandledExceptionFilter")) };
    let raise_exception: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(u32, u32, u32, *const usize)
    ) = unsafe { std::mem::transmute(resolve_kernel("RaiseException")) };

    {
        let _trace = TraceGuard::new(false);
        let handle = add_veh(1, 0x1000);
        assert_ne!(handle, 0);
        assert_eq!(remove_veh(handle), 1);
        let _ = set_uef(0x1234);
        let _ = set_uef(0);
        unsafe { raise_exception(0xE000_0165, 0, 0, std::ptr::null()) };
        let calls = recent_hle_calls(32);
        assert!(calls.is_empty(), "{calls:?}");
    }

    {
        let _trace = TraceGuard::new(true);

        clear_hle_trace();
        let handle = add_veh(1, 0x1000);
        assert_ne!(handle, 0);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("AddVectoredExceptionHandler(first=1, handler=0x1000) -> 0x"),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        assert_eq!(remove_veh(handle), 1);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("RemoveVectoredExceptionHandler(handle=0x"),
            "{:?}",
            calls[0]
        );
        assert!(calls[0].contains(") -> 1"), "{:?}", calls[0]);

        clear_hle_trace();
        assert_eq!(set_uef(0x1234), 0);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("SetUnhandledExceptionFilter(filter=0x1234) -> 0x0"),
            "{:?}",
            calls[0]
        );

        // Disabled trace emits nothing and consumes no Exception budget.
        clear_hle_trace();
        set_hle_trace_stderr(false);
        for _ in 0..10 {
            let handle = add_veh(1, 0x1000);
            assert_ne!(handle, 0);
            assert_eq!(remove_veh(handle), 1);
        }
        assert!(recent_hle_calls(32).is_empty());
        set_hle_trace_stderr(true);
        let handle = add_veh(1, 0x1000);
        assert_ne!(handle, 0);
        let calls = recent_hle_calls(32);
        assert_eq!(
            calls.len(),
            1,
            "disabled calls must not consume exception trace budget: {calls:?}"
        );
        assert_eq!(remove_veh(handle), 1);

        // All exception-family traces share the capped Exception budget.
        clear_hle_trace();
        for i in 0..(HLE_EXCEPTION_TRACE_LIMIT + 6) {
            match i % 3 {
                0 => {
                    let handle = add_veh(1, 0x1000 + i);
                    assert_ne!(handle, 0);
                    assert_eq!(remove_veh(handle), 1);
                }
                1 => {
                    let _ = set_uef(0x2000 + i);
                }
                _ => {
                    let handle = add_veh(0, 0x3000 + i);
                    assert_ne!(handle, 0);
                    assert_eq!(remove_veh(handle), 1);
                }
            }
        }
        let calls = recent_hle_calls(256);
        assert_eq!(calls.len(), HLE_EXCEPTION_TRACE_LIMIT, "{calls:?}");
        assert!(
            calls.iter().all(|line| {
                line.contains("AddVectoredExceptionHandler(")
                    || line.contains("RemoveVectoredExceptionHandler(")
                    || line.contains("SetUnhandledExceptionFilter(")
            }),
            "{calls:?}"
        );
        unsafe { raise_exception(0xE000_0165, 0, 0, std::ptr::null()) };
        let calls = recent_hle_calls(256);
        assert_eq!(
            calls
                .iter()
                .filter(|line| line.contains("RaiseException("))
                .count(),
            0,
            "exception budget must be exhausted across the shared category"
        );

        // clear_hle_trace resets the shared budget.
        clear_hle_trace();
        unsafe { raise_exception(0xE000_0165, 0, 0, std::ptr::null()) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("RaiseException(code=0xe0000165, flags=0x0, argc=0)"),
            "{:?}",
            calls[0]
        );
        let _ = set_uef(0);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn xmem_traces_are_gated_single_line_and_capped() {
    use std::ffi::c_void;

    use nyxia_hle::ExportRegistry;
    use nyxia_hle::gamecore::XMemWorkingSetStatistics;
    use nyxia_hle::kernel::abi::win64_virtual_free;
    use nyxia_hle::kernel::{
        MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE_READWRITE,
        register_kernel_exports,
    };
    use nyxia_hle::pe::ImportSymbol;

    const RESERVE_SIZE: usize = 4 * 1024 * 1024;
    const PAGE_SIZE: usize = 65_536;

    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("xmem-trace");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);
    let mut reg = ExportRegistry::new();
    register_kernel_exports(&mut reg);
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

    {
        let _trace = TraceGuard::new(false);
        let base = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                RESERVE_SIZE,
                MEM_RESERVE,
                0,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let mut count = 4u64;
        let mut pages = [0u64; 4];
        unsafe {
            assert_eq!(xmem_alloc_phys(0x180, &mut count, pages.as_mut_ptr()), 1);
            let mut stats = XMemWorkingSetStatistics::default();
            assert_eq!(xmem_stats(0x2000_000A, &mut stats), 1);
            assert_eq!(xmem_tools(), 1);
            assert_eq!(xmem_transfer(1, 4096), 1);
            let target = base.cast::<u8>().add(2 * PAGE_SIZE);
            assert_eq!(xmem_map_phys(target.cast(), 1, &pages[0]), target.cast());
            assert_eq!(
                xmem_map_phys(target.cast(), 1, std::ptr::null()),
                target.cast()
            );
            let targets = [
                base.cast::<u8>().add(3 * PAGE_SIZE).cast::<c_void>(),
                base.cast::<u8>().add(4 * PAGE_SIZE).cast::<c_void>(),
            ];
            let ids = [pages[1], 0u64];
            assert_eq!(xmem_map_scatter(targets.as_ptr(), 2, ids.as_ptr()), 1);
            assert_eq!(xmem_map_scatter(targets.as_ptr(), 2, std::ptr::null()), 1);
            assert_eq!(xmem_free_phys(4, pages.as_ptr()), 1);
        }
        assert!(ctx.virtual_free(base as usize, 0, MEM_RELEASE));
        let calls = recent_hle_calls(256);
        assert!(
            calls.is_empty(),
            "disabled xmem trace must stay empty: {calls:?}"
        );
    }

    {
        let _trace = TraceGuard::new(true);
        let base = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                RESERVE_SIZE,
                MEM_RESERVE,
                0,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let base_addr = base as usize;

        clear_hle_trace();
        let mut count = 4u64;
        let mut pages = [0u64; 4];
        unsafe { assert_eq!(xmem_alloc_phys(0x180, &mut count, pages.as_mut_ptr()), 1) };
        let calls = recent_hle_calls(32);
        assert_eq!(
            calls.len(),
            1,
            "allocate must emit exactly one line regardless of count: {calls:?}"
        );
        assert!(
            calls[0].contains(&format!(
                "XMemAllocatePhysicalPages(flags=0x180, num_pages_ptr={:#x}, page_numbers={:#x}, count=4) -> 1",
                &mut count as *mut u64 as usize,
                pages.as_mut_ptr() as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let target = unsafe { base.cast::<u8>().add(2 * PAGE_SIZE) };
        let mapped = unsafe { xmem_map_phys(target.cast(), 1, pages.as_ptr()) };
        assert_eq!(mapped, target.cast());
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemMapPhysicalPages(va={:#x}, num_pages=1, page_numbers={:#x}) -> {:#x}",
                target as usize,
                pages.as_ptr() as usize,
                target as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let unmapped = unsafe { xmem_map_phys(target.cast(), 1, std::ptr::null()) };
        assert_eq!(unmapped, target.cast());
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemMapPhysicalPages(va={:#x}, num_pages=1, page_numbers=0x0) -> {:#x}",
                target as usize, target as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let scatter_targets = [
            unsafe { base.cast::<u8>().add(3 * PAGE_SIZE) }.cast::<c_void>(),
            unsafe { base.cast::<u8>().add(4 * PAGE_SIZE) }.cast::<c_void>(),
        ];
        let scatter_ids = [pages[1], 0u64];
        let ok = unsafe { xmem_map_scatter(scatter_targets.as_ptr(), 2, scatter_ids.as_ptr()) };
        assert_eq!(ok, 1);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemMapPhysicalPagesScatter(vas={:#x}, num_pages=2, page_numbers={:#x}) -> 1",
                scatter_targets.as_ptr() as usize,
                scatter_ids.as_ptr() as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let scatter_unmap_targets = [
            unsafe { base.cast::<u8>().add(3 * PAGE_SIZE) }.cast::<c_void>(),
            unsafe { base.cast::<u8>().add(4 * PAGE_SIZE) }.cast::<c_void>(),
        ];
        let ok = unsafe { xmem_map_scatter(scatter_unmap_targets.as_ptr(), 2, std::ptr::null()) };
        assert_eq!(ok, 1);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemMapPhysicalPagesScatter(vas={:#x}, num_pages=2, page_numbers=0x0) -> 1",
                scatter_unmap_targets.as_ptr() as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        unsafe { assert_eq!(xmem_free_phys(4, pages.as_ptr()), 1) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemFreePhysicalPages(num_pages=4, page_numbers={:#x}) -> 1",
                pages.as_ptr() as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        let mut stats = XMemWorkingSetStatistics::default();
        unsafe { assert_eq!(xmem_stats(0x2000_000A, &mut stats), 1) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemGetWorkingSetStatistics(flags=0x2000000a, stats={:#x}) -> 1",
                &mut stats as *mut XMemWorkingSetStatistics as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        unsafe { assert_eq!(xmem_tools(), 1) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("XMemIsToolsMemAvailable() -> 1"),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        unsafe { assert_eq!(xmem_transfer(1, 4096), 1) };
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains("XMemTransferMemory(flags=0x1, size=4096) -> 1"),
            "{:?}",
            calls[0]
        );

        // Xmem category cap resets on clear_hle_trace.
        clear_hle_trace();
        for _ in 0..(HLE_XMEM_TRACE_LIMIT + 5) {
            unsafe { assert_eq!(xmem_tools(), 1) };
        }
        let calls = recent_hle_calls(256);
        assert_eq!(
            calls
                .iter()
                .filter(|line| line.contains("XMemIsToolsMemAvailable()"))
                .count(),
            HLE_XMEM_TRACE_LIMIT
        );

        // Corrected XMemVirtualAlloc trace separates opaque XMemFlags from page protection,
        // and VirtualFree placeholder splits are traced with numeric public fields only.
        clear_hle_trace();
        let placeholder = unsafe {
            xmem_valloc(
                std::ptr::null_mut(),
                2 * PAGE_SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                0x7,
                PAGE_NOACCESS,
            )
        };
        assert!(!placeholder.is_null());
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "XMemVirtualAlloc(addr=0x0, size={:#x}, type=0x42000, flags=0x7, prot=0x1) -> {:#x}",
                2 * PAGE_SIZE,
                placeholder as usize
            )),
            "{:?}",
            calls[0]
        );

        clear_hle_trace();
        assert_eq!(
            win64_virtual_free(
                placeholder as usize,
                PAGE_SIZE,
                MEM_RELEASE | nyxia_hle::kernel::MEM_PRESERVE_PLACEHOLDER,
            ),
            1
        );
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(
            calls[0].contains(&format!(
                "VirtualFree(addr={:#x}, size={PAGE_SIZE:#x}, type=0x8002) -> 1",
                placeholder as usize
            )),
            "{:?}",
            calls[0]
        );
        assert_eq!(win64_virtual_free(placeholder as usize, 0, MEM_RELEASE,), 1);
        let calls = recent_hle_calls(32);
        assert_eq!(calls.len(), 2, "{calls:?}");
        assert!(
            calls[1].contains(&format!(
                "VirtualFree(addr={:#x}, size=0x0, type=0x8000) -> 1",
                placeholder as usize
            )),
            "{:?}",
            calls[1]
        );
        assert_eq!(
            win64_virtual_free(placeholder as usize + PAGE_SIZE, 0, MEM_RELEASE,),
            1
        );
        assert_eq!(ctx.allocation_count(), 1);

        assert!(ctx.virtual_free(base_addr, 0, MEM_RELEASE));
    }
}

#[cfg(target_arch = "x86_64")]
struct ThreadTestGate {
    release: Arc<nyxia_os::test_wait::BoundedGate>,
}

nyxia_guest_fn! {
#[cfg(target_arch = "x86_64")]
extern "win64" fn thread_summary_gated_worker(param: usize) -> u32 {
    // SAFETY: the test keeps the boxed gate alive until the worker has been waited on.
    let gate = unsafe { &*(param as *const ThreadTestGate) };
    let _ = gate.release.wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
    0
}
}

#[cfg(target_arch = "x86_64")]
#[test]
fn thread_summary_counts_suspended_running_exited_and_pending_handles() {
    use nyxia_hle::kernel::CREATE_SUSPENDED;
    use nyxia_hle::kernel::abi::{win64_create_thread, win64_resume_thread};

    struct JoinWorkerGuard {
        release: Arc<nyxia_os::test_wait::BoundedGate>,
        ctx: Arc<KernelContext>,
        th: u64,
        armed: bool,
    }
    impl JoinWorkerGuard {
        fn disarm(&mut self) {
            self.armed = false;
        }
    }
    impl Drop for JoinWorkerGuard {
        fn drop(&mut self) {
            if !self.armed {
                return;
            }
            self.release.release();
            let _ = win64_resume_thread(self.th);
            let _ = self.ctx.wait_for_single_object(self.th, 5000);
        }
    }

    let _trace_lock = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("thread-summary");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);

    let release = nyxia_os::test_wait::BoundedGate::new();
    let gate = Box::new(ThreadTestGate {
        release: Arc::clone(&release),
    });
    let gate_ptr = &*gate as *const ThreadTestGate as usize;

    let mut tid = 0u32;
    let th = unsafe {
        win64_create_thread(
            0,
            0,
            thread_summary_gated_worker as *const () as usize,
            gate_ptr,
            CREATE_SUSPENDED,
            &mut tid,
        )
    };
    assert_ne!(th, 0);
    // Declared after `gate` so unwinding releases and joins the worker before `gate` drops.
    let mut worker_guard = JoinWorkerGuard {
        release: Arc::clone(&release),
        ctx: Arc::clone(&ctx),
        th,
        armed: true,
    };

    let summary = ctx.handles().try_thread_summary();
    assert_eq!(summary.created, 1);
    assert_eq!(summary.open_thread_handles, 1);
    assert_eq!(summary.suspended, 1);
    assert_eq!(summary.running, 0);
    assert_eq!(summary.exited, 0);
    assert_eq!(summary.unknown, 0);
    assert!(!summary.table_contended);
    assert_eq!(summary.pending_handles, vec![th]);

    assert_eq!(win64_resume_thread(th), 1);
    let summary = ctx.handles().try_thread_summary();
    assert_eq!(summary.running, 1);
    assert_eq!(summary.suspended, 0);
    assert_eq!(summary.exited, 0);
    assert_eq!(summary.open_thread_handles, 1);

    gate.release.release();
    assert_eq!(ctx.wait_for_single_object(th, 5000), WAIT_OBJECT_0);
    worker_guard.disarm();
    let summary = ctx.handles().try_thread_summary();
    assert_eq!(summary.exited, 1);
    assert_eq!(summary.running, 0);
    assert_eq!(summary.suspended, 0);
    assert_eq!(summary.open_thread_handles, 1);
    assert_eq!(summary.created, 1);

    assert!(ctx.close_handle(th).is_ok());
    let summary = ctx.handles().try_thread_summary();
    assert_eq!(summary.open_thread_handles, 0);
    assert_eq!(summary.exited, 0);
    assert_eq!(summary.created, 1);
    assert!(summary.pending_handles.is_empty());
}

#[test]
fn sleep_condition_variable_cs_recursive_depth_three_and_non_owner_error() {
    use nyxia_hle::kernel::{ERROR_ACCESS_DENIED, ERROR_SUCCESS, get_last_error};

    let tmp = TempDir::new("cv-cs-recursive");
    let ctx = make_ctx(tmp.path());
    let _guard = KernelContext::enter(&ctx);

    let cv_box = Box::new([0u64; 4]);
    let cs_box = Box::new([0u64; 8]);
    let cv_addr = cv_box.as_ptr() as usize;
    let cs_addr = cs_box.as_ptr() as usize;
    ctx.initialize_condition_variable(cv_addr);
    ctx.initialize_critical_section(cs_addr);

    // Non-owner must fail immediately without waiting or acquiring the CS.
    let started = Instant::now();
    assert!(!ctx.sleep_condition_variable_cs(cv_addr, cs_addr, 5_000));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "non-owner SleepConditionVariableCS must fail immediately without waiting"
    );
    assert_eq!(get_last_error(), ERROR_ACCESS_DENIED);

    // Verify non-owner did not acquire the CS.
    let ctx_probe = Arc::clone(&ctx);
    thread::spawn(move || {
        let _g = KernelContext::enter(&ctx_probe);
        assert!(ctx_probe.try_enter_critical_section(cs_addr));
        ctx_probe.leave_critical_section(cs_addr);
    })
    .join()
    .unwrap();

    // Acquire the CS recursively to depth 3 on the sleeper thread.
    ctx.enter_critical_section(cs_addr);
    ctx.enter_critical_section(cs_addr);
    ctx.enter_critical_section(cs_addr);

    // Waker must be able to enter the CS (proving all 3 recursive holds were released)
    // and wake the sleeper cleanly.
    let ctx_waker = Arc::clone(&ctx);
    let waker = thread::spawn(move || {
        let _g = KernelContext::enter(&ctx_waker);
        thread::sleep(Duration::from_millis(15));
        ctx_waker.enter_critical_section(cs_addr);
        ctx_waker.wake_condition_variable(cv_addr);
        ctx_waker.leave_critical_section(cs_addr);
    });

    assert!(ctx.sleep_condition_variable_cs(cv_addr, cs_addr, 2000));
    assert_eq!(get_last_error(), ERROR_SUCCESS);
    waker.join().unwrap();

    // Recursion depth 3 must have been restored: leaving twice still keeps CS owned.
    ctx.leave_critical_section(cs_addr);
    ctx.leave_critical_section(cs_addr);
    let ctx_check = Arc::clone(&ctx);
    thread::spawn(move || {
        let _g = KernelContext::enter(&ctx_check);
        assert!(
            !ctx_check.try_enter_critical_section(cs_addr),
            "CS must still be owned after 2 of 3 leaves"
        );
    })
    .join()
    .unwrap();

    // Leaving the 3rd time releases ownership completely.
    ctx.leave_critical_section(cs_addr);
    let ctx_free = Arc::clone(&ctx);
    thread::spawn(move || {
        let _g = KernelContext::enter(&ctx_free);
        assert!(ctx_free.try_enter_critical_section(cs_addr));
        ctx_free.leave_critical_section(cs_addr);
    })
    .join()
    .unwrap();
}
