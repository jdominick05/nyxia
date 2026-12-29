//! Guest thread creation, lifecycle, stack sizing, and worker-thread context guards.

use crate::tls_bridge::call_guest;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use nyxia_os::{EventResetMode, HostEvent, ThreadConfig, current_thread_id};

use crate::error::{HleError, HleResult};
use crate::handles::{HleHandle, ThreadHandleState};
use crate::tls::GuestStaticTlsGuard;

use super::{
    CREATE_SUSPENDED, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_SUCCESS, GuestEntryOutcome, KernelContext, KernelGuard, STILL_ACTIVE, run_guest_entry,
    run_guest_entry_catching_faults, set_last_error,
};

/// Minimum host stack reservation enforced for guest threads spawned via `CreateThread`.
///
/// Unlike Win32/Xbox where `dwStackSize` is only an initial commit by default and OS/subsystem
/// calls switch to separate kernel stacks, Nyxia runs Rust HLE, host graphics calls, fault
/// handler stack guarantees, and zlib decompression directly on the guest thread's host stack.
/// `ThreadConfig::stack_size` caps the total host stack reservation, so honoring small guest
/// values (e.g. 64 KiB) causes immediate stack overflow inside deep HLE paths.
pub(crate) const MIN_GUEST_THREAD_STACK_BYTES: usize = 2 * 1024 * 1024;

/// Format a privacy-safe single-line stderr diagnostic when `worker_fault_recovery` catches
/// and terminates a faulting guest worker thread, including the shared monotonic `t_ms` clock.
fn format_worker_fault_recovery_line(
    t_ms: u64,
    tid: u32,
    exception_code: u32,
    rva: Option<usize>,
) -> String {
    match rva {
        Some(rva) => format!(
            "[nyxia-kernel] worker_fault_recovery t_ms={t_ms} tid={tid} code=0x{exception_code:08X} rva=0x{rva:X}"
        ),
        None => format!(
            "[nyxia-kernel] worker_fault_recovery t_ms={t_ms} tid={tid} code=0x{exception_code:08X} rva=unknown"
        ),
    }
}

/// Computes the effective host stack reservation for a guest-requested `dwStackSize`.
///
/// Clamps `0` (meaning "use default") and any smaller request up to
/// [`MIN_GUEST_THREAD_STACK_BYTES`], while preserving larger explicit requests.
#[must_use]
pub(crate) const fn effective_guest_thread_stack_size(requested: usize) -> usize {
    if requested < MIN_GUEST_THREAD_STACK_BYTES {
        MIN_GUEST_THREAD_STACK_BYTES
    } else {
        requested
    }
}

/// Guest static TLS for a long-lived host worker that calls guest code but must not keep its
/// [`KernelContext`] alive between jobs. A thread without it has no swap frame, and
/// [`crate::tls_bridge::call_guest`] then runs the guest on the host's TLS table.
///
/// The worker calls [`Self::follow`] before a job and [`Self::release`] after it. Drop
/// dispatches `DLL_THREAD_DETACH` if it is still owed and the context still exists, before the
/// static TLS goes. A context that ended while the worker was idle has already sent
/// `DLL_PROCESS_DETACH` and unmapped its images, so there is nothing left to tell, as with a
/// thread that is still running at `ExitProcess`.
pub(crate) struct DetachedWorkerTls {
    ctx: Weak<KernelContext>,
    owes_detach: bool,
    _tls_guard: GuestStaticTlsGuard,
}

impl DetachedWorkerTls {
    /// `None` if the static TLS cannot be set up. Nothing is sent then.
    fn attach(ctx: &Arc<KernelContext>) -> Option<Self> {
        let _kernel_guard = KernelContext::enter(ctx);
        let tls_guard = worker_static_tls(ctx)?;
        ctx.modules().sync_active_guest_static_tls();
        notify_worker_thread(ctx, true);
        Some(Self {
            ctx: Arc::downgrade(ctx),
            owes_detach: true,
            _tls_guard: tls_guard,
        })
    }

    /// The `Weak` pins the allocation, so no later context can have this address.
    fn is_for(&self, ctx: &Arc<KernelContext>) -> bool {
        std::ptr::eq(self.ctx.as_ptr(), Arc::as_ptr(ctx))
    }

    /// Attach the thread in `slot` to `ctx`, leaving any other context first. A failed
    /// attach leaves `slot` empty, and the next call tries again.
    pub(crate) fn follow(slot: &mut Option<Self>, ctx: &Arc<KernelContext>) {
        match slot {
            // Modules may have been loaded since.
            Some(current) if current.is_for(ctx) => ctx.modules().sync_active_guest_static_tls(),
            _ => {
                // The old static TLS goes before the new one is set up.
                *slot = None;
                *slot = Self::attach(ctx);
            }
        }
    }

    /// Give up a job's reference to its context. If it is the last one the context ends
    /// here, so the thread detaches first, and keeps its static TLS while the modules unload.
    pub(crate) fn release(slot: &mut Option<Self>, ctx: Arc<KernelContext>) {
        let ending = Arc::strong_count(&ctx) == 1
            && slot.as_ref().is_some_and(|current| current.is_for(&ctx));
        if ending && let Some(current) = slot {
            current.detach(&ctx);
        }
        drop(ctx);
        if ending {
            *slot = None;
        }
    }

    fn detach(&mut self, ctx: &Arc<KernelContext>) {
        if !std::mem::take(&mut self.owes_detach) {
            return;
        }
        let _kernel_guard = KernelContext::enter(ctx);
        ctx.modules().sync_active_guest_static_tls();
        notify_worker_thread(ctx, false);
    }
}

impl Drop for DetachedWorkerTls {
    fn drop(&mut self) {
        if let Some(ctx) = self.ctx.upgrade() {
            self.detach(&ctx);
        }
    }
}

fn worker_static_tls(ctx: &Arc<KernelContext>) -> Option<GuestStaticTlsGuard> {
    #[cfg(test)]
    if worker_tls_probe::take_failure(Arc::as_ptr(ctx)) {
        return None;
    }
    ctx.modules().enter_guest_static_tls().ok()
}

/// The caller has entered `ctx` and holds its static TLS.
fn notify_worker_thread(ctx: &Arc<KernelContext>, attach: bool) {
    #[cfg(test)]
    worker_tls_probe::record(Arc::as_ptr(ctx), attach);
    // SAFETY: the caller entered KernelContext and static TLS.
    unsafe { ctx.modules().notify_thread_tls(attach) };
}

/// What detached workers sent to which context, and set-ups that a test makes fail.
#[cfg(test)]
pub(crate) mod worker_tls_probe {
    use super::KernelContext;
    use std::sync::Mutex;

    static SENT: Mutex<Vec<(usize, bool)>> = Mutex::new(Vec::new());
    static FAILING: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    pub(super) fn record(ctx: *const KernelContext, attach: bool) {
        let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
        sent.push((ctx as usize, attach));
    }

    pub(super) fn take_failure(ctx: *const KernelContext) -> bool {
        let mut failing = FAILING.lock().unwrap_or_else(|e| e.into_inner());
        let found = failing.iter().position(|&entry| entry == ctx as usize);
        found.map(|index| failing.remove(index)).is_some()
    }

    /// Make the next static TLS set-up for `ctx` fail.
    pub(crate) fn fail_next_set_up(ctx: *const KernelContext) {
        let mut failing = FAILING.lock().unwrap_or_else(|e| e.into_inner());
        failing.push(ctx as usize);
    }

    /// Where the log ends now, for [`sent_to`].
    pub(crate) fn mark() -> usize {
        SENT.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The notifications for `ctx` since `mark`, `true` for an attach. The caller has held
    /// a `Weak` or an `Arc` since before `mark`, so that no other context has this address.
    pub(crate) fn sent_to(mark: usize, ctx: *const KernelContext) -> Vec<bool> {
        let sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
        let of_ctx = sent[mark..]
            .iter()
            .filter(|(entry, _)| *entry == ctx as usize);
        of_ctx.map(|&(_, attach)| attach).collect()
    }
}

struct TlsExitNotifier {
    ctx: Arc<KernelContext>,
    notify_detach: bool,
}

impl Drop for TlsExitNotifier {
    fn drop(&mut self) {
        if !self.notify_detach {
            return;
        }
        self.ctx.modules().sync_active_guest_static_tls();
        // SAFETY: `notify_thread_tls(false)` runs while KernelContext and static TLS are active.
        unsafe { self.ctx.modules().notify_thread_tls(false) };
    }
}

/// Scoped worker-thread guard that enters [`KernelContext`], binds guest static TLS,
/// dispatches `DLL_THREAD_ATTACH`, and dispatches `DLL_THREAD_DETACH` on drop before
/// tearing down static TLS or the kernel context.
pub(crate) struct WorkerContextGuard {
    _tls_exit: TlsExitNotifier,
    _tls_guard: Option<GuestStaticTlsGuard>,
    _kernel_guard: KernelGuard,
}

impl WorkerContextGuard {
    pub(crate) fn enter(ctx: &Arc<KernelContext>) -> Self {
        let kernel_guard = KernelContext::enter(ctx);
        let tls_guard = ctx.modules().enter_guest_static_tls().ok();
        ctx.modules().sync_active_guest_static_tls();
        // SAFETY: `notify_thread_tls(true)` runs after entering KernelContext and static TLS.
        unsafe { ctx.modules().notify_thread_tls(true) };
        Self {
            _tls_exit: TlsExitNotifier {
                ctx: Arc::clone(ctx),
                notify_detach: true,
            },
            _tls_guard: tls_guard,
            _kernel_guard: kernel_guard,
        }
    }

    /// Enter [`KernelContext`] and bind guest static TLS without invoking `DLL_THREAD_ATTACH`.
    ///
    /// Callers that run `DLL_THREAD_ATTACH` inside a fault-catching landing pad should pair
    /// this with [`Self::skip_tls_detach`] if the guest callback faults.
    pub(crate) fn enter_without_tls_notify(ctx: &Arc<KernelContext>) -> Self {
        let kernel_guard = KernelContext::enter(ctx);
        let tls_guard = ctx.modules().enter_guest_static_tls().ok();
        ctx.modules().sync_active_guest_static_tls();
        Self {
            _tls_exit: TlsExitNotifier {
                ctx: Arc::clone(ctx),
                notify_detach: true,
            },
            _tls_guard: tls_guard,
            _kernel_guard: kernel_guard,
        }
    }

    /// Suppress `DLL_THREAD_DETACH` notification when this guard drops (e.g. after a recovered fault).
    pub(crate) fn skip_tls_detach(&mut self) {
        self._tls_exit.notify_detach = false;
    }
}

impl KernelContext {
    /// Guest `CreateThread` over [`nyxia_os::HostThread`], propagating this [`KernelContext`]
    /// into the spawned guest thread automatically.
    ///
    /// Returns `(handle, thread_id)` on success.
    ///
    /// # Safety
    ///
    /// `start_address` must point to valid AMD64 machine code implementing
    /// `extern "win64" fn(usize) -> u32`.
    pub unsafe fn create_thread(
        self: &Arc<Self>,
        stack_size: usize,
        start_address: usize,
        parameter: usize,
        creation_flags: u32,
    ) -> HleResult<(u64, u32)> {
        if start_address == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "CreateThread start_address cannot be null".into(),
            ));
        }
        if let Err(err) = crate::error::require_x86_64_guest_execution() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(err);
        }

        let suspended = (creation_flags & CREATE_SUSPENDED) != 0;
        let done_event = Arc::new(HostEvent::new(EventResetMode::Manual, false));
        let start_gate = suspended.then(|| Arc::new(HostEvent::new(EventResetMode::Manual, false)));

        let state = Arc::new(ThreadHandleState {
            thread_id: AtomicU64::new(0),
            exit_code: AtomicU32::new(STILL_ACTIVE),
            finished: AtomicBool::new(false),
            done_event,
            start_gate: start_gate.clone(),
            suspend_count: Mutex::new(u32::from(suspended)),
            join_handle: Mutex::new(None),
        });

        let catch_faults = self.should_catch_worker_faults();

        let ctx_child = Arc::clone(self);
        let state_child = Arc::clone(&state);

        struct ThreadCleanup {
            ctx: Arc<KernelContext>,
            state: Arc<ThreadHandleState>,
            skip_tls_detach: bool,
        }
        impl Drop for ThreadCleanup {
            fn drop(&mut self) {
                if !self.skip_tls_detach {
                    self.ctx.modules.sync_active_guest_static_tls();
                    // SAFETY: `notify_thread_tls` runs on thread exit with active KernelContext.
                    unsafe { self.ctx.modules.notify_thread_tls(false) };
                }
                crate::guest_cpu::thread_exited(current_thread_id());
                self.state.finished.store(true, Ordering::Release);
                self.state.done_event.set();
            }
        }

        let cfg = ThreadConfig {
            stack_size: Some(effective_guest_thread_stack_size(stack_size)),
            ..Default::default()
        };

        let host_handle = self
            .threads
            .spawn(
                cfg,
                Box::new(move || {
                    let _kernel_guard = KernelContext::enter(&ctx_child);
                    // Snapshots static-TLS modules loaded at thread start; modules loaded later
                    // require a nested `enter_guest_static_tls` guard on the accessing thread.
                    let _tls_guard = ctx_child.modules.enter_guest_static_tls().ok();
                    let mut cleanup = ThreadCleanup {
                        ctx: Arc::clone(&ctx_child),
                        state: Arc::clone(&state_child),
                        skip_tls_detach: false,
                    };
                    if let Some(gate) = &start_gate {
                        let _ = gate.wait();
                    }
                    if catch_faults {
                        crate::exception_dispatch::ensure_thread_stack_guarantee();
                    }
                    ctx_child.modules.sync_active_guest_static_tls();
                    // SAFETY: caller guarantees `start_address` is valid `extern "win64" fn(usize) -> u32`.
                    let entry: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> u32)=
                        unsafe { std::mem::transmute(start_address) };
                    if catch_faults {
                        match run_guest_entry_catching_faults(|| {
                            // SAFETY: caller guarantees mapped TLS callbacks are valid Win64 code.
                            unsafe { ctx_child.modules.notify_thread_tls(true) };
                            u64::from(call_guest(|| unsafe { entry(parameter) }))
                        }) {
                            GuestEntryOutcome::Exited(code) => {
                                state_child.exit_code.store(code as u32, Ordering::Release);
                            }
                            GuestEntryOutcome::Faulted {
                                exception_code,
                                rip,
                            } => {
                                // Skip DLL_THREAD_DETACH callbacks after an unhandled fault so
                                // potentially corrupted guest TLS/lock state is never executed.
                                cleanup.skip_tls_detach = true;
                                let tid = current_thread_id() as u32;
                                ctx_child.record_worker_fault(tid, exception_code, rip);
                                state_child
                                    .exit_code
                                    .store(exception_code, Ordering::Release);
                                let t_ms = crate::trace::diag_elapsed_ms();
                                let rva = crate::seh::lookup_module_base_for_pc(rip)
                                    .map(|base| rip.saturating_sub(base));
                                let _ = writeln!(
                                    std::io::stderr().lock(),
                                    "{}",
                                    format_worker_fault_recovery_line(
                                        t_ms,
                                        tid,
                                        exception_code,
                                        rva
                                    )
                                );
                                if crate::trace::should_trace_capped(
                                    crate::trace::HleTraceCategory::Exception,
                                ) {
                                    crate::trace::record_hle_call(format!(
                                        "CreateThread worker fault recovered (tid={tid}, code={exception_code:#x}, rip={rip:#x})"
                                    ));
                                }
                            }
                        }
                    } else {
                        // SAFETY: caller guarantees mapped TLS callbacks are valid Win64 code.
                        unsafe { ctx_child.modules.notify_thread_tls(true) };
                        let code = run_guest_entry(|| u64::from(call_guest(|| unsafe { entry(parameter) })))
                            as u32;
                        state_child.exit_code.store(code, Ordering::Release);
                    }
                }),
            )
            .inspect_err(|_| set_last_error(ERROR_NOT_ENOUGH_MEMORY))?;

        crate::guest_cpu::note_thread_created();
        let tid = host_handle.id();
        state.thread_id.store(tid, Ordering::Release);
        *state.join_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(host_handle);

        let h = self.handles.insert_thread(state);
        set_last_error(ERROR_SUCCESS);
        Ok((h.raw(), tid as u32))
    }

    /// The thread id behind a guest thread handle.
    pub(crate) fn thread_id_of(&self, handle: u64) -> Option<u64> {
        let thread = self.handles.get_thread(HleHandle::from_raw(handle)).ok()?;
        Some(thread.thread_id.load(Ordering::Acquire))
    }

    /// Guest `ResumeThread`, returning previous suspend count or `u32::MAX` on invalid handle.
    pub fn resume_thread(&self, handle: u64) -> u32 {
        let Ok(th) = self.handles.get_thread(HleHandle::from_raw(handle)) else {
            set_last_error(ERROR_INVALID_HANDLE);
            if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::ThreadResume) {
                crate::trace::record_hle_call(format!(
                    "ResumeThread(h={handle:#x}) -> FAILED (prev_suspend=0xffffffff)"
                ));
            }
            return u32::MAX;
        };
        let prev = {
            let mut count = th.suspend_count.lock().unwrap_or_else(|e| e.into_inner());
            let prev = *count;
            if *count > 0 {
                *count -= 1;
                if *count == 0
                    && let Some(gate) = &th.start_gate
                {
                    gate.set();
                }
            }
            prev
        };
        set_last_error(ERROR_SUCCESS);
        if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::ThreadResume) {
            crate::trace::record_hle_call(format!(
                "ResumeThread(h={handle:#x}) -> prev_suspend={prev}"
            ));
        }
        prev
    }

    /// Guest `GetExitCodeThread`, returning `STILL_ACTIVE` while running.
    pub fn get_exit_code_thread(&self, handle: u64) -> HleResult<u32> {
        let th = self
            .handles
            .get_thread(HleHandle::from_raw(handle))
            .inspect_err(|_| {
                set_last_error(ERROR_INVALID_HANDLE);
            })?;
        let code = th.exit_code().unwrap_or(STILL_ACTIVE);
        set_last_error(ERROR_SUCCESS);
        Ok(code)
    }
}

#[cfg(test)]
mod worker_fault_recovery_diag_tests {
    use super::format_worker_fault_recovery_line;

    #[test]
    fn format_worker_fault_recovery_line_matches_privacy_safe_contract() {
        assert_eq!(
            format_worker_fault_recovery_line(4210, 1234, 0xC000_0005, Some(0x1A2B3C)),
            "[nyxia-kernel] worker_fault_recovery t_ms=4210 tid=1234 code=0xC0000005 rva=0x1A2B3C"
        );
        assert_eq!(
            format_worker_fault_recovery_line(99, 77, 0x8000_0003, None),
            "[nyxia-kernel] worker_fault_recovery t_ms=99 tid=77 code=0x80000003 rva=unknown"
        );
    }
}
