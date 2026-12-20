//! Live Win64 `unload_without_detach` integration test.

#![cfg(all(windows, target_arch = "x86_64"))]

use nyxia_hle::nyxia_guest_fn;
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use nyxia_hle::exception_dispatch::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, ExceptionPointers, HostExceptionDispatchGuard, Win64ContextPrefix,
};
use nyxia_hle::kernel::{
    GuestFaultInfo, WAIT_OBJECT_0, abi::win64_set_unhandled_exception_filter, run_guest_entry,
};
use nyxia_hle::threadpool::{
    win64_close_threadpool_timer, win64_close_threadpool_wait, win64_close_threadpool_work,
    win64_create_threadpool_timer, win64_create_threadpool_wait, win64_create_threadpool_work,
    win64_set_threadpool_timer, win64_set_threadpool_wait, win64_submit_threadpool_work,
    win64_wait_for_threadpool_timer_callbacks, win64_wait_for_threadpool_wait_callbacks,
    win64_wait_for_threadpool_work_callbacks,
};
use nyxia_hle::{
    GuestEntryOutcome, KernelContext, LoadOptions, lookup_module_base_for_pc,
    run_guest_entry_catching_faults,
};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

/// Read the calling thread's Win64 TEB `ThreadLocalStoragePointer` (`gs:[0x58]`).
unsafe fn read_gs_tls_pointer() -> *mut *mut u8 {
    let ptr: *mut *mut u8;
    // SAFETY: `gs:[0x58]` is the documented Win64 x64 TEB `ThreadLocalStoragePointer` slot.
    unsafe {
        core::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    ptr
}

static WORKER_FAULT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn worker_fault_lock() -> MutexGuard<'static, ()> {
    WORKER_FAULT_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct UefResetGuard;

impl Drop for UefResetGuard {
    fn drop(&mut self) {
        let _ = win64_set_unhandled_exception_filter(0);
    }
}

fn build_worker_text(worker_stub: &[u8]) -> Vec<u8> {
    let mut code = vec![0u8; 0x200];
    // RVA 0x1000: minimal DllMain returning TRUE (1).
    code[0..6].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    // RVA 0x1040: worker thread entry stub.
    code[0x40..0x40 + worker_stub.len()].copy_from_slice(worker_stub);
    code
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-fault-rec-{prefix}-{}-{id}",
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

/// Build a minimal valid PE32+ image with a single `.text` section at RVA `0x1000`.
fn build_minimal_pe64(is_dll: bool, image_base: u64, code: &[u8]) -> Vec<u8> {
    assert!(code.len() <= 0x200);
    let mut pe = vec![0u8; 0x400];
    pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes()); // e_lfanew
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");

    // COFF FileHeader @ 0x84 (20 bytes)
    pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
    pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    pe[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
    let chars: u16 = if is_dll { 0x2022 } else { 0x0022 };
    pe[0x96..0x98].copy_from_slice(&chars.to_le_bytes());

    // OptionalHeader64 @ 0x98 (240 bytes)
    let opt = 0x98;
    pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
    pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes()); // BaseOfCode
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes()); // ImageBase
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem = CUI
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // SectionHeader[0] @ 0x188 (.text)
    let sec = 0x188;
    pe[sec..sec + 8].copy_from_slice(b".text\0\0\0");
    pe[sec + 8..sec + 12].copy_from_slice(&0x0200u32.to_le_bytes()); // VirtualSize
    pe[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    pe[sec + 16..sec + 20].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfRawData
    pe[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes()); // PointerToRawData
    pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CNT_CODE | MEM_EXECUTE | MEM_READ

    // Code @ file offset 0x200
    pe[0x200..0x200 + code.len()].copy_from_slice(code);
    pe
}

#[test]
fn unload_without_detach_skips_dll_main_process_detach() {
    static ATTACH_CALLED: AtomicBool = AtomicBool::new(false);
    static DETACH_CALLED: AtomicBool = AtomicBool::new(false);
    ATTACH_CALLED.store(false, Ordering::SeqCst);
    DETACH_CALLED.store(false, Ordering::SeqCst);

    let attach_addr = (&raw const ATTACH_CALLED) as u64;
    let detach_addr = (&raw const DETACH_CALLED) as u64;

    // DllMain(hinst=rcx, reason=edx, reserved=r8):
    //   85 D2                    test edx, edx
    //   74 0F                    je .detach
    //   48 B8 <attach_addr>      mov rax, attach_addr
    //   C6 00 01                 mov byte ptr [rax], 1
    //   EB 0D                    jmp .done
    // .detach:
    //   48 B8 <detach_addr>      mov rax, detach_addr
    //   C6 00 01                 mov byte ptr [rax], 1
    // .done:
    //   B8 01 00 00 00           mov eax, 1
    //   C3                       ret
    let mut code = Vec::new();
    code.extend_from_slice(&[0x85, 0xD2, 0x74, 0x0F, 0x48, 0xB8]);
    code.extend_from_slice(&attach_addr.to_le_bytes());
    code.extend_from_slice(&[0xC6, 0x00, 0x01, 0xEB, 0x0D, 0x48, 0xB8]);
    code.extend_from_slice(&detach_addr.to_le_bytes());
    code.extend_from_slice(&[0xC6, 0x00, 0x01, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

    let tmp = TempDir::new("no-detach");
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1020_0000, &code);
    fs::write(tmp.0.join("sentinel.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);

    let img = unsafe { ctx.load_module("sentinel.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    assert!(ATTACH_CALLED.load(Ordering::SeqCst));
    assert!(!DETACH_CALLED.load(Ordering::SeqCst));
    assert_eq!(ctx.modules().loaded_count(), 1);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), Some(base));

    ctx.unload_without_detach();
    assert!(!DETACH_CALLED.load(Ordering::SeqCst));
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn worker_thread_int3_recovers_signals_and_records_fault() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("worker-int3");
    // int3; mov eax, 0x99; ret
    let code = build_worker_text(&[0xCC, 0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1030_0000, &code);
    fs::write(tmp.0.join("worker_int3.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img = unsafe { ctx.load_module("worker_int3.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    let mut tid = 0u32;
    let mut wait_res = u32::MAX;
    let mut exit_code = 0u32;
    let outcome = run_guest_entry_catching_faults(|| {
        let (h_thread, thread_id) = unsafe { ctx.create_thread(0, entry_va, 0, 0) }.unwrap();
        tid = thread_id;
        wait_res = ctx.wait_for_single_object(h_thread, 5_000);
        exit_code = ctx.get_exit_code_thread(h_thread).unwrap();
        42
    });

    assert_eq!(outcome, GuestEntryOutcome::Exited(42));
    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(wait_res, WAIT_OBJECT_0);
    assert_eq!(exit_code, EXCEPTION_BREAKPOINT);
    assert_eq!(ctx.worker_fault_count(), 1);
    assert_eq!(
        ctx.first_worker_fault(),
        Some(GuestFaultInfo {
            thread_id: tid,
            exception_code: EXCEPTION_BREAKPOINT,
            rip: entry_va,
        })
    );

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn worker_thread_access_violation_recovers_signals_and_records_fault() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("worker-av");
    // xor eax, eax; mov eax, [rax]; ret
    let code = build_worker_text(&[0x31, 0xC0, 0x8B, 0x00, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1040_0000, &code);
    fs::write(tmp.0.join("worker_av.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img = unsafe { ctx.load_module("worker_av.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    let mut tid = 0u32;
    let mut wait_res = u32::MAX;
    let mut exit_code = 0u32;
    let outcome = run_guest_entry_catching_faults(|| {
        let (h_thread, thread_id) = unsafe { ctx.create_thread(0, entry_va, 0, 0) }.unwrap();
        tid = thread_id;
        wait_res = ctx.wait_for_single_object(h_thread, 5_000);
        exit_code = ctx.get_exit_code_thread(h_thread).unwrap();
        42
    });

    assert_eq!(outcome, GuestEntryOutcome::Exited(42));
    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(wait_res, WAIT_OBJECT_0);
    assert_eq!(exit_code, EXCEPTION_ACCESS_VIOLATION);
    assert_eq!(ctx.worker_fault_count(), 1);
    assert_eq!(
        ctx.first_worker_fault(),
        Some(GuestFaultInfo {
            thread_id: tid,
            exception_code: EXCEPTION_ACCESS_VIOLATION,
            rip: entry_va + 2,
        })
    );

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn worker_thread_guest_uef_continue_execution_runs_first_without_recovery() {
    static UEF_CALLS: AtomicU32 = AtomicU32::new(0);
    static UEF_SEEN_CODE: AtomicU32 = AtomicU32::new(0);
    UEF_CALLS.store(0, Ordering::SeqCst);
    UEF_SEEN_CODE.store(0, Ordering::SeqCst);

    nyxia_guest_fn! {
    extern "win64" fn continue_execution_uef(ptrs: *mut ExceptionPointers) -> i32 {
            UEF_CALLS.fetch_add(1, Ordering::SeqCst);
            if ptrs.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            // SAFETY: OS/dispatcher passes a valid `EXCEPTION_POINTERS*`.
            let (rec, ctx_ptr) = unsafe { ((*ptrs).exception_record, (*ptrs).context_record) };
            if rec.is_null() || ctx_ptr.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let code = unsafe { (*rec).exception_code };
            UEF_SEEN_CODE.store(code, Ordering::SeqCst);
            if code == EXCEPTION_BREAKPOINT {
                // Skip the 1-byte INT 3 (0xCC) instruction.
                unsafe { (*ctx_ptr.cast::<Win64ContextPrefix>()).rip += 1 };
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }

    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("worker-uef-continue");
    // int3; mov eax, 0xCAFE; ret
    let code = build_worker_text(&[0xCC, 0xB8, 0xFE, 0xCA, 0x00, 0x00, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1050_0000, &code);
    fs::write(tmp.0.join("worker_uef_cont.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();
    let _uef_guard = UefResetGuard;

    let _ = win64_set_unhandled_exception_filter(continue_execution_uef as *const () as usize);

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img =
        unsafe { ctx.load_module("worker_uef_cont.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    let mut wait_res = u32::MAX;
    let mut exit_code = 0u32;
    let outcome = run_guest_entry_catching_faults(|| {
        let (h_thread, _) = unsafe { ctx.create_thread(0, entry_va, 0, 0) }.unwrap();
        wait_res = ctx.wait_for_single_object(h_thread, 5_000);
        exit_code = ctx.get_exit_code_thread(h_thread).unwrap();
        42
    });

    assert_eq!(UEF_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(UEF_SEEN_CODE.load(Ordering::SeqCst), EXCEPTION_BREAKPOINT);
    assert_eq!(outcome, GuestEntryOutcome::Exited(42));
    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(wait_res, WAIT_OBJECT_0);
    assert_eq!(exit_code, 0xCAFE);
    assert_eq!(ctx.worker_fault_count(), 0);
    assert_eq!(ctx.first_worker_fault(), None);

    unsafe { ctx.unload_modules() };
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn worker_thread_normal_return_preserves_exit_code_with_fault_catching_active() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("worker-clean");
    // mov eax, ecx; ret
    let code = build_worker_text(&[0x89, 0xC8, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1060_0000, &code);
    fs::write(tmp.0.join("worker_clean.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img = unsafe { ctx.load_module("worker_clean.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    let mut wait_res = u32::MAX;
    let mut exit_code = 0u32;
    let outcome = run_guest_entry_catching_faults(|| {
        let (h_thread, _) = unsafe { ctx.create_thread(0, entry_va, 0x1234, 0) }.unwrap();
        wait_res = ctx.wait_for_single_object(h_thread, 5_000);
        exit_code = ctx.get_exit_code_thread(h_thread).unwrap();
        42
    });

    assert_eq!(outcome, GuestEntryOutcome::Exited(42));
    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(wait_res, WAIT_OBJECT_0);
    assert_eq!(exit_code, 0x1234);
    assert_eq!(ctx.worker_fault_count(), 0);
    assert_eq!(ctx.first_worker_fault(), None);

    unsafe { ctx.unload_modules() };
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn worker_thread_guest_uef_continue_search_falls_through_to_recovery() {
    static UEF_CALLS: AtomicU32 = AtomicU32::new(0);
    static UEF_SEEN_CODE: AtomicU32 = AtomicU32::new(0);
    UEF_CALLS.store(0, Ordering::SeqCst);
    UEF_SEEN_CODE.store(0, Ordering::SeqCst);

    nyxia_guest_fn! {
    extern "win64" fn continue_search_uef(ptrs: *mut ExceptionPointers) -> i32 {
            UEF_CALLS.fetch_add(1, Ordering::SeqCst);
            if !ptrs.is_null() {
                let rec = unsafe { (*ptrs).exception_record };
                if !rec.is_null() {
                    UEF_SEEN_CODE.store(unsafe { (*rec).exception_code }, Ordering::SeqCst);
                }
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }

    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("worker-uef-search");
    // int3; mov eax, 0x99; ret
    let code = build_worker_text(&[0xCC, 0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1070_0000, &code);
    fs::write(tmp.0.join("worker_uef_search.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();
    let _uef_guard = UefResetGuard;

    let _ = win64_set_unhandled_exception_filter(continue_search_uef as *const () as usize);

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img =
        unsafe { ctx.load_module("worker_uef_search.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    let mut tid = 0u32;
    let mut wait_res = u32::MAX;
    let mut exit_code = 0u32;
    let outcome = run_guest_entry_catching_faults(|| {
        let (h_thread, thread_id) = unsafe { ctx.create_thread(0, entry_va, 0, 0) }.unwrap();
        tid = thread_id;
        wait_res = ctx.wait_for_single_object(h_thread, 5_000);
        exit_code = ctx.get_exit_code_thread(h_thread).unwrap();
        42
    });

    assert_eq!(UEF_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(UEF_SEEN_CODE.load(Ordering::SeqCst), EXCEPTION_BREAKPOINT);
    assert_eq!(outcome, GuestEntryOutcome::Exited(42));
    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(wait_res, WAIT_OBJECT_0);
    assert_eq!(exit_code, EXCEPTION_BREAKPOINT);
    assert_eq!(ctx.worker_fault_count(), 1);
    assert_eq!(
        ctx.first_worker_fault(),
        Some(GuestFaultInfo {
            thread_id: tid,
            exception_code: EXCEPTION_BREAKPOINT,
            rip: entry_va,
        })
    );

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

fn wait_with_timeout<F: FnOnce() + Send + 'static>(timeout: Duration, wait_fn: F) -> bool {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        wait_fn();
        let _ = tx.send(());
    });
    let completed = rx.recv_timeout(timeout).is_ok();
    if completed {
        let _ = handle.join();
    }
    completed
}

#[test]
fn context_worker_fault_recovery_protects_nested_run_guest_entry_spawn() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("ctx-nested-spawn");
    // int3; mov eax, 0x77; ret
    let code = build_worker_text(&[0xCC, 0xB8, 0x77, 0x00, 0x00, 0x00, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1080_0000, &code);
    fs::write(tmp.0.join("ctx_nested_spawn.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img =
        unsafe { ctx.load_module("ctx_nested_spawn.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    assert!(!ctx.worker_fault_recovery());
    ctx.set_worker_fault_recovery(true);
    assert!(ctx.worker_fault_recovery());

    let mut tid = 0u32;
    let mut wait_res = u32::MAX;
    let mut exit_code = 0u32;
    let outcome = run_guest_entry_catching_faults(|| {
        run_guest_entry(|| {
            let (h_thread, thread_id) = unsafe { ctx.create_thread(0, entry_va, 0, 0) }.unwrap();
            tid = thread_id;
            wait_res = ctx.wait_for_single_object(h_thread, 5_000);
            exit_code = ctx.get_exit_code_thread(h_thread).unwrap();
            99
        })
    });

    assert_eq!(outcome, GuestEntryOutcome::Exited(99));
    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(wait_res, WAIT_OBJECT_0);
    assert_eq!(exit_code, EXCEPTION_BREAKPOINT);
    assert_eq!(ctx.worker_fault_count(), 1);
    assert_eq!(
        ctx.first_worker_fault(),
        Some(GuestFaultInfo {
            thread_id: tid,
            exception_code: EXCEPTION_BREAKPOINT,
            rip: entry_va,
        })
    );

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn threadpool_work_callback_int3_recovers_drains_in_flight_and_records_fault() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("tp-work-int3");
    // int3; ret
    let code = build_worker_text(&[0xCC, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_1090_0000, &code);
    fs::write(tmp.0.join("tp_work_int3.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img = unsafe { ctx.load_module("tp_work_int3.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    ctx.set_worker_fault_recovery(true);

    let mut work = 0usize;
    let outcome = run_guest_entry_catching_faults(|| {
        run_guest_entry(|| {
            work = win64_create_threadpool_work(entry_va, 0, ptr::null());
            assert_ne!(work, 0);
            win64_submit_threadpool_work(work);
            77
        })
    });
    assert_eq!(outcome, GuestEntryOutcome::Exited(77));

    assert!(
        wait_with_timeout(Duration::from_secs(5), move || {
            win64_wait_for_threadpool_work_callbacks(work, 0);
        }),
        "WaitForThreadpoolWorkCallbacks timed out; in_flight did not drain"
    );
    win64_close_threadpool_work(work);

    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(ctx.worker_fault_count(), 1);
    let fault = ctx.first_worker_fault().expect("recorded worker fault");
    assert_ne!(fault.thread_id, 0);
    assert_eq!(fault.exception_code, EXCEPTION_BREAKPOINT);
    assert_eq!(fault.rip, entry_va);

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn threadpool_timer_callback_int3_recovers_stops_periodic_timer_and_records_fault() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("tp-timer-int3");
    // int3; ret
    let code = build_worker_text(&[0xCC, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_10A0_0000, &code);
    fs::write(tmp.0.join("tp_timer_int3.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img =
        unsafe { ctx.load_module("tp_timer_int3.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    ctx.set_worker_fault_recovery(true);

    let timer = win64_create_threadpool_timer(entry_va, 0, ptr::null());
    assert_ne!(timer, 0);
    let due_relative_immediate: i64 = -10_000;
    unsafe { win64_set_threadpool_timer(timer, &due_relative_immediate, 10, 0) };

    let deadline = Instant::now() + Duration::from_secs(5);
    while ctx.worker_fault_count() == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        ctx.worker_fault_count() >= 1,
        "periodic threadpool timer callback did not fire and record fault within 5s"
    );

    // Wait several timer periods to confirm the periodic loop stopped after faulting.
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(ctx.worker_fault_count(), 1);

    assert!(
        wait_with_timeout(Duration::from_secs(5), move || {
            win64_wait_for_threadpool_timer_callbacks(timer, 1);
        }),
        "WaitForThreadpoolTimerCallbacks timed out; in_flight did not drain"
    );
    win64_close_threadpool_timer(timer);

    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(ctx.worker_fault_count(), 1);
    let fault = ctx.first_worker_fault().expect("recorded worker fault");
    assert_ne!(fault.thread_id, 0);
    assert_eq!(fault.exception_code, EXCEPTION_BREAKPOINT);
    assert_eq!(fault.rip, entry_va);

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}

#[test]
fn threadpool_wait_callback_int3_recovers_drains_in_flight_and_records_fault() {
    let _lock = worker_fault_lock();
    let _dispatch_guard = HostExceptionDispatchGuard::install();

    let tmp = TempDir::new("tp-wait-int3");
    // int3; ret
    let code = build_worker_text(&[0xCC, 0xC3]);
    let dll_pe = build_minimal_pe64(true, 0x0000_0002_10B0_0000, &code);
    fs::write(tmp.0.join("tp_wait_int3.dll"), &dll_pe).unwrap();

    let vfs = Arc::new(LooseDirVfs::open(&tmp.0).unwrap());
    let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
    let _kg = KernelContext::enter(&ctx);
    let _tls_guard = ctx.modules().enter_guest_static_tls().unwrap();

    let host_tls_before = unsafe { read_gs_tls_pointer() };

    let img = unsafe { ctx.load_module("tp_wait_int3.dll", Some(LoadOptions::default())) }.unwrap();
    let base = img.base();
    let entry_va = base + 0x1040;

    ctx.set_worker_fault_recovery(true);

    let h_event = ctx.create_event(true, true);
    let wait = win64_create_threadpool_wait(entry_va, 0, ptr::null());
    assert_ne!(wait, 0);
    unsafe { win64_set_threadpool_wait(wait, h_event, ptr::null()) };

    assert!(
        wait_with_timeout(Duration::from_secs(5), move || {
            win64_wait_for_threadpool_wait_callbacks(wait, 0);
        }),
        "WaitForThreadpoolWaitCallbacks timed out; in_flight did not drain"
    );
    win64_close_threadpool_wait(wait);
    ctx.close_handle(h_event).unwrap();

    assert_eq!(unsafe { read_gs_tls_pointer() }, host_tls_before);
    assert_eq!(ctx.worker_fault_count(), 1);
    let fault = ctx.first_worker_fault().expect("recorded worker fault");
    assert_ne!(fault.thread_id, 0);
    assert_eq!(fault.exception_code, EXCEPTION_BREAKPOINT);
    assert_eq!(fault.rip, entry_va);

    ctx.unload_without_detach();
    assert_eq!(ctx.modules().loaded_count(), 0);
    assert_eq!(lookup_module_base_for_pc(base + 0x1000), None);
}
