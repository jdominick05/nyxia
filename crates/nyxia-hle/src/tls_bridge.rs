//! Win64 `.seh_proc` Slot-0 static TLS trampoline bridge.
//!
//! Xbox Series X|S / Win64 primary executables compiled with Local-Exec static TLS
//! read `gs:[0x58][0]` directly (`mov rax, gs:[0x58]; mov rax, [rax]`) without
//! consulting `_tls_index`. To give the primary guest executable true slot 0 while
//! keeping host Rust `thread_local!` / `std` TLS intact on `host_tls_ptr`:
//!
//! - Host Rust code always runs with `gs:[0x58] == host_tls_ptr` (`in_guest == 0`).
//! - Calling guest code through [`call_guest`] switches `gs:[0x58]` to
//!   `guest_tls_ptr` (`in_guest == 1`), where `guest_tls_ptr[0]` is the primary
//!   executable's static TLS block and `guest_tls_ptr[1..]` are guest DLLs.
//! - Every host HLE export address (and `nyxia-hle` COM vtable slot) handed to
//!   guest code is wrapped in a 24-byte `RX` stub that tail-jumps to
//!   `nyxia_guest_to_host_bridge`, a `.seh_proc` Win64 frame that preserves the
//!   real guest return address on the stack, copies up to 12 stack arguments
//!   (supporting up to 16-argument Win64 calls with 16-byte stack alignment),
//!   switches `gs:[0x58]` to `host_tls_ptr`, calls the target, and restores
//!   `guest_tls_ptr` on return (or during SEH unwinding via
//!   `nyxia_bridge_seh_handler`).

/// Returns `true` if the Win64 Slot-0 TLS trampoline bridge is available on this
/// target and successfully reserved an inline TEB TLS slot (`slot < 64`).
#[must_use]
pub fn slot0_bridge_available() -> bool {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::slot0_bridge_available()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        false
    }
}

/// Wrap a host HLE `extern "win64"` thunk address in a cached 24-byte `RX`
/// TLS-switch trampoline on Windows x86_64 when the Slot-0 bridge is active.
///
/// Returns `real_addr` unchanged on non-Windows-x86_64 targets or if the
/// bridge is unavailable.
#[must_use]
pub fn wrap_host_thunk(real_addr: usize) -> usize {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::wrap_host_thunk(real_addr)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        real_addr
    }
}

/// Wrap a batch of host HLE thunk addresses in-place.
pub fn wrap_host_thunks<'a>(addrs: impl IntoIterator<Item = &'a mut usize>) {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::wrap_host_thunks(addrs);
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = addrs;
    }
}

/// Wrap a slice of host HLE thunk addresses in-place, packing all newly emitted
/// stubs into shared `RX` slabs before sealing W^X.
///
/// Suitable for registration with `nyxia_d3d12::set_com_vtable_slot_wrapper`.
pub fn wrap_host_thunk_slice(addrs: &mut [usize]) {
    wrap_host_thunks(addrs.iter_mut());
}

/// Wrap all non-null `usize`-sized function pointer slots in a `#[repr(C)]` COM vtable.
///
/// # Safety
///
/// `T` must be a `#[repr(C)]` struct whose fields are exclusively function pointers
/// (`usize`-sized).
pub(crate) unsafe fn wrap_vtbl_slots<T>(vtbl: &mut T) {
    debug_assert_eq!(std::mem::size_of::<T>() % std::mem::size_of::<usize>(), 0);
    let count = std::mem::size_of::<T>() / std::mem::size_of::<usize>();
    // SAFETY: Caller guarantees `T` is a `#[repr(C)]` struct of `usize`-sized fn pointers.
    let slots = unsafe { std::slice::from_raw_parts_mut((vtbl as *mut T).cast::<usize>(), count) };
    wrap_host_thunks(slots.iter_mut());
}

/// Debug builds: note the use of a host thread local, so that one reached while the guest's
/// table is installed is counted on the thread's swap frame and reported once on stderr.
/// Such a use reads and writes the title's static TLS. Does nothing in release builds and on
/// hosts without the bridge.
#[inline]
pub(crate) fn debug_check_host_tls(user: &str) {
    #[cfg(all(debug_assertions, windows, target_arch = "x86_64"))]
    win64::check_host_tls(user);
    #[cfg(not(all(debug_assertions, windows, target_arch = "x86_64")))]
    let _ = user;
}

/// Run one call into guest code with the guest's static TLS installed.
///
/// `call` holds the guest call and nothing else: whatever it runs sees the title's TLS, so a
/// thread local of ours used in it reads and writes guest memory. Everything that follows the
/// guest call belongs after this function has returned. The `Copy` bound keeps owned values,
/// whose drop would run in there too, out of the closure. A plain call on hosts without the
/// bridge.
pub fn call_guest<R>(call: impl FnOnce() -> R + Copy) -> R {
    let _scope = GuestTlsExecScope::enter();
    call()
}

/// RAII scope that activates the calling thread's guest `gs:[0x58]` table
/// (`guest_tls_ptr`) and restores the previous one on drop. Private on purpose: everything
/// that calls guest code goes through [`call_guest`], so that no scope covers host code.
pub(crate) struct GuestTlsExecScope {
    #[cfg(all(windows, target_arch = "x86_64"))]
    frame: *mut win64::ThreadTlsSwapFrame,
    #[cfg(all(windows, target_arch = "x86_64"))]
    prev_in_guest: usize,
    #[cfg(all(windows, target_arch = "x86_64"))]
    active: bool,
}

impl GuestTlsExecScope {
    /// Restore on drop what is installed now, without switching. For a landing pad that
    /// control reaches from guest code past the scopes in between, which then never drop.
    #[must_use]
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fn restore_on_drop() -> Self {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            win64::mark_guest_exec_scope()
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            Self {}
        }
    }

    /// Enter guest TLS execution mode for the current thread if a
    /// `ThreadTlsSwapFrame` with a non-null `guest_tls_ptr` is installed.
    #[must_use]
    fn enter() -> Self {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            win64::enter_guest_exec_scope()
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            Self {}
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
impl Drop for GuestTlsExecScope {
    fn drop(&mut self) {
        if self.active {
            // Guest callbacks can refresh static TLS and replace either the active table
            // buffer or the thread's swap frame; restore through the current frame.
            let current = win64::current_thread_swap_frame();
            let frame = if current.is_null() {
                self.frame
            } else {
                current
            };
            if !frame.is_null() {
                // SAFETY: `frame` is the current thread's pinned swap frame (or the frame
                // captured on entry if no current frame is installed).
                unsafe {
                    (*frame).in_guest = self.prev_in_guest;
                    let ptr = if self.prev_in_guest != 0 {
                        let guest = (*frame).guest_tls_ptr;
                        if guest.is_null() {
                            (*frame).host_tls_ptr
                        } else {
                            guest
                        }
                    } else {
                        (*frame).host_tls_ptr
                    };
                    if !ptr.is_null() {
                        crate::tls::write_gs_tls_pointer(ptr);
                    }
                }
            }
        }
    }
}

/// Decide whether host TLS can be assumed active when no swap frame exists.
///
/// The Windows x64 exception path fails closed unless the Slot-0 bridge was already
/// initialized successfully before the fault; no TLS initialization occurs on the fault path.
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) const fn no_frame_host_tls_usable(bridge_ready: bool) -> bool {
    bridge_ready
}

/// RAII guard that switches the calling thread from guest TLS back to host TLS
/// before an exception handler of ours touches Rust thread-local state, and restores
/// guest/host TLS state on drop.
///
/// The swap frame is read through the inline TEB slot (independent of `gs:[0x58]`),
/// so entry works while guest TLS is active. On drop the guard re-resolves the current
/// swap frame and its `guest_tls_ptr`/`host_tls_ptr` because guest callbacks may invoke
/// HLE `LoadLibrary`/static-TLS refresh, which replaces the active TLS table buffer
/// (possibly freeing the old one) or installs a new swap frame. On non-Windows-x86_64
/// targets this is a no-op guard reporting host TLS usable.
#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
pub struct HostTlsEntryGuard {
    #[cfg(all(windows, target_arch = "x86_64"))]
    host_tls_ptr: *mut *mut u8,
    #[cfg(all(windows, target_arch = "x86_64"))]
    prev_in_guest: usize,
    #[cfg(all(windows, target_arch = "x86_64"))]
    swapped: bool,
    #[cfg(all(windows, target_arch = "x86_64"))]
    usable: bool,
}

#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
impl HostTlsEntryGuard {
    /// Enter host TLS context for exception handling on the calling thread. Needs no swap
    /// frame, allocates nothing and takes no lock.
    #[must_use]
    pub fn enter_for_host() -> Self {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            win64::enter_host_tls_guard()
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            Self {}
        }
    }

    /// Return whether host Rust thread-local state can be safely accessed.
    ///
    /// No swap frame is normal on a host thread only when the Windows x64 Slot-0
    /// bridge is already available; without the bridge or a swap frame the guard
    /// fails closed without initializing TLS state on the exception path.
    #[must_use]
    pub fn host_tls_usable(&self) -> bool {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            self.usable
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            true
        }
    }
}

#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
impl Drop for HostTlsEntryGuard {
    fn drop(&mut self) {
        #[cfg(all(windows, target_arch = "x86_64"))]
        if self.swapped {
            // Re-resolve the current swap frame on exit: guest callbacks may have refreshed
            // static TLS in place (replacing `guest_tls_ptr` and freeing the old table) or
            // installed a new swap frame (moving the TEB slot away from the entry frame).
            let current = win64::current_thread_swap_frame();
            if !current.is_null() {
                // SAFETY: `current` is this thread's live pinned swap frame.
                unsafe {
                    (*current).in_guest = self.prev_in_guest;
                    let ptr = if self.prev_in_guest != 0 {
                        let guest = (*current).guest_tls_ptr;
                        if guest.is_null() {
                            (*current).host_tls_ptr
                        } else {
                            guest
                        }
                    } else {
                        (*current).host_tls_ptr
                    };
                    if !ptr.is_null() {
                        crate::tls::write_gs_tls_pointer(ptr);
                    }
                }
            } else if !self.host_tls_ptr.is_null() {
                // No swap frame remains (the guest TLS guard unwound during the callback):
                // restore host TLS through the captured host pointer rather than a possibly
                // freed guest table.
                // SAFETY: `host_tls_ptr` was read from the live swap frame on entry.
                unsafe {
                    crate::tls::write_gs_tls_pointer(self.host_tls_ptr);
                }
            }
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) mod win64 {
    use core::ffi::c_void;
    use std::collections::HashMap;
    #[cfg(debug_assertions)]
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock};

    use super::GuestTlsExecScope;

    const TEB_TLS_SLOTS_OFFSET: u32 = 0x1480;
    const INLINE_TEB_TLS_LIMIT: u32 = 64;
    const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;

    const PAGE_SIZE: usize = 4096;
    const STUB_SIZE: usize = 24;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    /// Byte offset in `gs:` of our inline TEB TLS slot (`0x1480 + slot * 8`), or `0` if
    /// unavailable. Read directly by `nyxia_guest_to_host_bridge` and
    /// `nyxia_host_to_guest_return`.
    #[unsafe(no_mangle)]
    pub static NYXIA_SWAP_TEB_OFFSET: AtomicU32 = AtomicU32::new(0);

    static SWAP_TLS_SLOT: OnceLock<Option<u32>> = OnceLock::new();
    static TRAMPOLINE_POOL: OnceLock<Mutex<TrampolinePool>> = OnceLock::new();

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn TlsAlloc() -> u32;
        fn TlsFree(dw_tls_index: u32) -> i32;
        fn TlsSetValue(dw_tls_index: u32, lp_tls_value: *mut c_void) -> i32;
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn FlushInstructionCache(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            dw_size: usize,
        ) -> i32;
    }

    /// Per-thread state pinned in `Box<ThreadTlsSwapFrame>` and stored in
    /// `gs:[NYXIA_SWAP_TEB_OFFSET]`.
    #[repr(C)]
    pub struct ThreadTlsSwapFrame {
        pub host_tls_ptr: *mut *mut u8,
        pub guest_tls_ptr: *mut *mut u8,
        pub in_guest: usize,
        /// Host thread locals reached while the guest table was installed.
        #[cfg(debug_assertions)]
        pub misuses: usize,
    }

    const _: () = {
        assert!(core::mem::offset_of!(ThreadTlsSwapFrame, host_tls_ptr) == 0x00);
        assert!(core::mem::offset_of!(ThreadTlsSwapFrame, guest_tls_ptr) == 0x08);
        assert!(core::mem::offset_of!(ThreadTlsSwapFrame, in_guest) == 0x10);
    };

    impl ThreadTlsSwapFrame {
        #[must_use]
        pub fn new(host_tls_ptr: *mut *mut u8, guest_tls_ptr: *mut *mut u8) -> Self {
            Self {
                host_tls_ptr,
                guest_tls_ptr,
                in_guest: 0,
                #[cfg(debug_assertions)]
                misuses: 0,
            }
        }
    }

    #[cfg(debug_assertions)]
    pub(super) fn check_host_tls(user: &str) {
        static REPORTED: AtomicBool = AtomicBool::new(false);
        let frame = current_thread_swap_frame();
        if frame.is_null() {
            return;
        }
        // SAFETY: `frame` is this thread's pinned swap frame, and `gs:[0x58]` is readable.
        unsafe {
            let host = (*frame).host_tls_ptr;
            if host.is_null() || crate::tls::read_gs_tls_pointer() == host {
                return;
            }
            (*frame).misuses += 1;
        }
        if !REPORTED.swap(true, Ordering::Relaxed) {
            // Printing uses thread locals too.
            let _host = enter_host_tls_guard();
            eprintln!(
                "[nyxia-hle] BUG: {user} ran with the guest's TLS table installed, \
                 on the title's static TLS"
            );
        }
    }

    /// SEH unwind handler for `nyxia_guest_to_host_bridge` so that when an
    /// exception unwinds past the bridge into a guest landing pad, `gs:[0x58]`
    /// is restored to `guest_tls_ptr` and `in_guest` to `1`.
    ///
    /// Only acts during the unwind phase (`EXCEPTION_UNWINDING | EXCEPTION_EXIT_UNWIND`)
    /// so that search-phase `ExceptionContinueSearch` and `ExceptionContinueExecution`
    /// dispositions preserve `host_tls_ptr` (`in_guest == 0`) for host frames.
    #[unsafe(no_mangle)]
    unsafe extern "system" fn nyxia_bridge_seh_handler(
        exception_record: *mut c_void,
        _establisher_frame: *mut c_void,
        _context_record: *mut c_void,
        _dispatcher_context: *mut c_void,
    ) -> i32 {
        const EXCEPTION_UNWINDING: u32 = 0x02;
        const EXCEPTION_EXIT_UNWIND: u32 = 0x04;
        if !exception_record.is_null() {
            // SAFETY: `EXCEPTION_RECORD.ExceptionFlags` is the `u32` at offset `0x04`.
            let flags = unsafe { *(exception_record.cast::<u8>().add(4).cast::<u32>()) };
            if (flags & (EXCEPTION_UNWINDING | EXCEPTION_EXIT_UNWIND)) != 0 {
                let frame = current_thread_swap_frame();
                if !frame.is_null() {
                    // SAFETY: `frame` is valid on the current thread and `guest_tls_ptr` is
                    // non-null while a guest TLS guard is active.
                    unsafe {
                        if !(*frame).guest_tls_ptr.is_null() {
                            (*frame).in_guest = 1;
                            crate::tls::write_gs_tls_pointer((*frame).guest_tls_ptr);
                        }
                    }
                }
            }
        }
        // ExceptionContinueSearch (1)
        1
    }

    core::arch::global_asm!(
        ".globl nyxia_guest_to_host_bridge",
        ".seh_proc nyxia_guest_to_host_bridge",
        ".seh_handler nyxia_bridge_seh_handler, @unwind",
        "nyxia_guest_to_host_bridge:",
        // Entry RSP is 8 mod 16 (caller pushed 8-byte return address).
        // Allocate 0x88 = 0x20 shadow + 12*8 stack args (args 5..=16) + 0x08 alignment pad
        // so RSP is 16-byte aligned immediately before `call r10`.
        "    sub rsp, 0x88",
        "    .seh_stackalloc 0x88",
        "    .seh_endprologue",
        "    mov eax, dword ptr [rip + NYXIA_SWAP_TEB_OFFSET]",
        "    test eax, eax",
        "    jz 2f",
        "    mov r11, qword ptr gs:[rax]",
        "    test r11, r11",
        "    jz 2f",
        "    cmp qword ptr [r11 + 0x10], 0",
        "    je 2f",
        // Caller's return address is at [rsp + 0x88], home space at [rsp + 0x90..0xB0),
        // and stack args 5..=16 at [rsp + 0xB0..0x110).
        "    mov rax, qword ptr [rsp + 0xB0]",
        "    mov qword ptr [rsp + 0x20], rax",
        "    mov rax, qword ptr [rsp + 0xB8]",
        "    mov qword ptr [rsp + 0x28], rax",
        "    mov rax, qword ptr [rsp + 0xC0]",
        "    mov qword ptr [rsp + 0x30], rax",
        "    mov rax, qword ptr [rsp + 0xC8]",
        "    mov qword ptr [rsp + 0x38], rax",
        "    mov rax, qword ptr [rsp + 0xD0]",
        "    mov qword ptr [rsp + 0x40], rax",
        "    mov rax, qword ptr [rsp + 0xD8]",
        "    mov qword ptr [rsp + 0x48], rax",
        "    mov rax, qword ptr [rsp + 0xE0]",
        "    mov qword ptr [rsp + 0x50], rax",
        "    mov rax, qword ptr [rsp + 0xE8]",
        "    mov qword ptr [rsp + 0x58], rax",
        "    mov rax, qword ptr [rsp + 0xF0]",
        "    mov qword ptr [rsp + 0x60], rax",
        "    mov rax, qword ptr [rsp + 0xF8]",
        "    mov qword ptr [rsp + 0x68], rax",
        "    mov rax, qword ptr [rsp + 0x100]",
        "    mov qword ptr [rsp + 0x70], rax",
        "    mov rax, qword ptr [rsp + 0x108]",
        "    mov qword ptr [rsp + 0x78], rax",
        "    mov qword ptr [r11 + 0x10], 0",
        "    mov rax, qword ptr [r11 + 0x00]",
        "    mov qword ptr gs:[0x58], rax",
        "    call r10",
        "    mov r10d, dword ptr [rip + NYXIA_SWAP_TEB_OFFSET]",
        "    test r10d, r10d",
        "    jz 3f",
        "    mov r11, qword ptr gs:[r10]",
        "    test r11, r11",
        "    jz 3f",
        "    mov r10, qword ptr [r11 + 0x08]",
        "    test r10, r10",
        "    jz 3f",
        "    mov qword ptr [r11 + 0x10], 1",
        "    mov qword ptr gs:[0x58], r10",
        "3:",
        "    add rsp, 0x88",
        "    ret",
        "2:",
        "    add rsp, 0x88",
        "    jmp r10",
        ".seh_endproc",
    );

    unsafe extern "C" {
        fn nyxia_guest_to_host_bridge();
    }

    pub fn slot0_bridge_available() -> bool {
        SWAP_TLS_SLOT
            .get_or_init(|| {
                // SAFETY: `TlsAlloc` is thread-safe and returns a process-wide TLS slot.
                let slot = unsafe { TlsAlloc() };
                if slot < INLINE_TEB_TLS_LIMIT {
                    let offset = TEB_TLS_SLOTS_OFFSET + slot * 8;
                    NYXIA_SWAP_TEB_OFFSET.store(offset, Ordering::Release);
                    Some(slot)
                } else {
                    if slot != TLS_OUT_OF_INDEXES {
                        // SAFETY: `slot` was just allocated by `TlsAlloc`.
                        unsafe {
                            TlsFree(slot);
                        }
                    }
                    None
                }
            })
            .is_some()
    }

    /// Install `frame_ptr` (or `null_mut()` to clear) into the calling thread's
    /// inline TEB slot.
    pub fn set_thread_swap_frame(frame_ptr: *mut ThreadTlsSwapFrame) {
        if let Some(&Some(slot)) = SWAP_TLS_SLOT.get() {
            // SAFETY: `slot` is a valid TLS index allocated by `TlsAlloc`.
            unsafe {
                TlsSetValue(slot, frame_ptr.cast::<c_void>());
            }
        }
    }

    /// Read the calling thread's `ThreadTlsSwapFrame` pointer from `gs:[NYXIA_SWAP_TEB_OFFSET]`.
    #[inline]
    pub fn current_thread_swap_frame() -> *mut ThreadTlsSwapFrame {
        let offset = NYXIA_SWAP_TEB_OFFSET.load(Ordering::Acquire);
        if offset == 0 {
            return std::ptr::null_mut();
        }
        let ptr: *mut ThreadTlsSwapFrame;
        // SAFETY: `offset` is `0x1480 + slot * 8` within the Win64 TEB `TlsSlots` array.
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[{:e}]",
                out(reg) ptr,
                in(reg) offset,
                options(nostack, readonly, preserves_flags)
            );
        }
        ptr
    }

    pub(super) fn mark_guest_exec_scope() -> GuestTlsExecScope {
        let frame = current_thread_swap_frame();
        if frame.is_null() {
            return GuestTlsExecScope {
                frame,
                prev_in_guest: 0,
                active: false,
            };
        }
        // SAFETY: `frame` is non-null and pinned in `GUARD_STACK` on the current thread.
        let prev_in_guest = unsafe { (*frame).in_guest };
        GuestTlsExecScope {
            frame,
            prev_in_guest,
            active: true,
        }
    }

    pub(super) fn enter_guest_exec_scope() -> GuestTlsExecScope {
        let frame = current_thread_swap_frame();
        if frame.is_null() {
            return GuestTlsExecScope {
                frame: std::ptr::null_mut(),
                prev_in_guest: 0,
                active: false,
            };
        }
        // SAFETY: `frame` is non-null and pinned in `GUARD_STACK` on the current thread.
        unsafe {
            if (*frame).guest_tls_ptr.is_null() {
                return GuestTlsExecScope {
                    frame: std::ptr::null_mut(),
                    prev_in_guest: 0,
                    active: false,
                };
            }
            let prev_in_guest = (*frame).in_guest;
            (*frame).in_guest = 1;
            crate::tls::write_gs_tls_pointer((*frame).guest_tls_ptr);
            GuestTlsExecScope {
                frame,
                prev_in_guest,
                active: true,
            }
        }
    }

    /// Non-initializing check for the exception path: true only if the Slot-0 bridge
    /// TLS slot was already allocated successfully. Never calls `TlsAlloc`/`get_or_init`.
    pub(crate) fn bridge_ready_for_exception_path() -> bool {
        SWAP_TLS_SLOT.get().is_some_and(|slot| slot.is_some())
    }

    pub(crate) fn enter_host_tls_guard() -> super::HostTlsEntryGuard {
        enter_host_tls_guard_with_bridge_ready(bridge_ready_for_exception_path())
    }

    pub(crate) fn enter_host_tls_guard_with_bridge_ready(
        bridge_ready: bool,
    ) -> super::HostTlsEntryGuard {
        let frame = current_thread_swap_frame();
        if !frame.is_null() {
            // SAFETY: `frame` is non-null and pinned for the lifetime of the active guard.
            let host_tls_ptr = unsafe { (*frame).host_tls_ptr };
            if !host_tls_ptr.is_null() {
                // SAFETY: Reads the documented Win64 `gs:[0x58]` TLS pointer on this thread.
                let saved_gs = unsafe { crate::tls::read_gs_tls_pointer() };
                // SAFETY: `frame` is valid on the current thread.
                let prev_in_guest = unsafe { (*frame).in_guest };
                let needs_switch = saved_gs != host_tls_ptr || prev_in_guest != 0;
                if needs_switch {
                    // SAFETY: Writes `gs:[0x58]` on the current thread and records the
                    // prior `in_guest` value for restoration on drop.
                    unsafe {
                        (*frame).in_guest = 0;
                        if saved_gs != host_tls_ptr {
                            crate::tls::write_gs_tls_pointer(host_tls_ptr);
                        }
                    }
                    return super::HostTlsEntryGuard {
                        host_tls_ptr,
                        prev_in_guest,
                        swapped: true,
                        usable: true,
                    };
                }
                return super::HostTlsEntryGuard {
                    host_tls_ptr,
                    prev_in_guest,
                    swapped: false,
                    usable: true,
                };
            }
            return super::HostTlsEntryGuard {
                host_tls_ptr: std::ptr::null_mut(),
                prev_in_guest: 0,
                swapped: false,
                usable: false,
            };
        }
        // No swap frame: host TLS is already active only when the Slot-0 bridge was
        // initialized successfully before this exception-path entry. Fail closed otherwise.
        let usable = super::no_frame_host_tls_usable(bridge_ready);
        super::HostTlsEntryGuard {
            host_tls_ptr: std::ptr::null_mut(),
            prev_in_guest: 0,
            swapped: false,
            usable,
        }
    }

    struct Slab {
        base: *mut u8,
        used: usize,
        is_rx: bool,
    }

    // SAFETY: Slabs are only accessed under `TRAMPOLINE_POOL`'s `Mutex`, and
    // emitted RX stubs are immutable once sealed.
    unsafe impl Send for Slab {}

    struct TrampolinePool {
        map: HashMap<usize, usize>,
        slabs: Vec<Slab>,
    }

    impl TrampolinePool {
        fn new() -> Self {
            Self {
                map: HashMap::new(),
                slabs: Vec::new(),
            }
        }

        fn get_or_alloc_stub(&mut self, real_addr: usize, seal_immediately: bool) -> usize {
            if real_addr == 0 {
                return 0;
            }
            if let Some(&stub) = self.map.get(&real_addr) {
                return stub;
            }

            let need_new_slab = self
                .slabs
                .last()
                .is_none_or(|s| s.is_rx || s.used + STUB_SIZE > PAGE_SIZE);
            if need_new_slab {
                if !self.seal_active_slab() {
                    return real_addr;
                }
                // SAFETY: Allocates one committed RW page for W^X trampoline emission.
                // Never downgrade an already-sealed RX slab to RW because another thread
                // may be concurrently executing a stub on that page.
                let page = unsafe {
                    VirtualAlloc(
                        std::ptr::null_mut(),
                        PAGE_SIZE,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    )
                };
                if page.is_null() {
                    return real_addr;
                }
                self.slabs.push(Slab {
                    base: page.cast::<u8>(),
                    used: 0,
                    is_rx: false,
                });
            }

            let slab = self.slabs.last_mut().unwrap();

            let stub_ptr = unsafe { slab.base.add(slab.used) };
            let bridge_addr = nyxia_guest_to_host_bridge as *const () as usize;

            let mut code = [0u8; STUB_SIZE];
            // mov r10, real_addr (49 BA <u64>)
            code[0] = 0x49;
            code[1] = 0xBA;
            code[2..10].copy_from_slice(&(real_addr as u64).to_le_bytes());
            // mov r11, bridge_addr (49 BB <u64>)
            code[10] = 0x49;
            code[11] = 0xBB;
            code[12..20].copy_from_slice(&(bridge_addr as u64).to_le_bytes());
            // jmp r11 (41 FF E3)
            code[20] = 0x41;
            code[21] = 0xFF;
            code[22] = 0xE3;
            // int3 (CC)
            code[23] = 0xCC;

            // SAFETY: `stub_ptr` has `STUB_SIZE` writable bytes inside `slab.base`.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), stub_ptr, STUB_SIZE);
            }
            slab.used += STUB_SIZE;

            let stub_addr = stub_ptr as usize;
            if seal_immediately && !self.seal_active_slab() {
                return real_addr;
            }
            self.map.insert(real_addr, stub_addr);
            stub_addr
        }

        fn seal_active_slab(&mut self) -> bool {
            let Some(slab) = self.slabs.last_mut() else {
                return true;
            };
            if slab.is_rx {
                return true;
            }
            let mut old_prot = 0u32;
            // SAFETY: `slab.base` is a 4 KiB committed page owned by `TrampolinePool`.
            let ok = unsafe {
                VirtualProtect(
                    slab.base.cast::<c_void>(),
                    PAGE_SIZE,
                    PAGE_EXECUTE_READ,
                    &mut old_prot,
                )
            };
            if ok == 0 {
                return false;
            }
            // SAFETY: Flush instruction cache for the newly written trampoline page.
            unsafe {
                FlushInstructionCache(GetCurrentProcess(), slab.base.cast::<c_void>(), slab.used);
            }
            slab.is_rx = true;
            true
        }
    }

    pub fn wrap_host_thunk(real_addr: usize) -> usize {
        if real_addr == 0 || !slot0_bridge_available() {
            return real_addr;
        }
        let pool = TRAMPOLINE_POOL.get_or_init(|| Mutex::new(TrampolinePool::new()));
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.get_or_alloc_stub(real_addr, true)
    }

    pub fn wrap_host_thunks<'a>(addrs: impl IntoIterator<Item = &'a mut usize>) {
        if !slot0_bridge_available() {
            return;
        }
        let pool = TRAMPOLINE_POOL.get_or_init(|| Mutex::new(TrampolinePool::new()));
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending: Vec<(&mut usize, usize)> = Vec::new();
        for addr in addrs {
            if *addr != 0 {
                let real = *addr;
                let stub = guard.get_or_alloc_stub(real, false);
                if stub != real {
                    *addr = stub;
                    pending.push((addr, real));
                }
            }
        }
        if !guard.seal_active_slab() {
            // Roll back map entries and caller slots for stubs on the unsealed RW slab.
            for (addr, real) in pending {
                guard.map.remove(&real);
                *addr = real;
            }
        }
    }
}

/// A swap frame for tests whose guest table is a second array of the host's own TLS blocks:
/// thread locals still work while it is installed, and [`debug_check_host_tls`] counts them.
#[cfg(all(test, windows, target_arch = "x86_64"))]
pub(crate) struct GuestFrameForTest {
    _table: Box<[*mut u8]>,
    frame: Box<win64::ThreadTlsSwapFrame>,
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
impl GuestFrameForTest {
    pub(crate) fn install() -> Self {
        // SAFETY: `gs:[0x58]` holds the host table of at least this many slots.
        let (host, table) = unsafe {
            let host = crate::tls::read_gs_tls_pointer();
            let slots = crate::tls::host_tls_slot_count().max(1);
            (host, std::slice::from_raw_parts(host, slots).to_vec())
        };
        let mut table = table.into_boxed_slice();
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(host, table.as_mut_ptr()));
        assert!(slot0_bridge_available());
        win64::set_thread_swap_frame(&mut *frame);
        Self {
            _table: table,
            frame,
        }
    }

    #[cfg(debug_assertions)]
    pub(crate) fn misuses(&self) -> usize {
        // SAFETY: the guard scopes write through the same pinned frame on this thread.
        unsafe { std::ptr::read_volatile(&raw const self.frame.misuses) }
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
impl Drop for GuestFrameForTest {
    fn drop(&mut self) {
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[cfg(debug_assertions)]
    #[test]
    fn a_host_thread_local_under_the_guest_table_is_counted() {
        let guest = GuestFrameForTest::install();
        crate::trace::record_hle_call("with the host's table");
        let _ = crate::kernel::KernelContext::current();
        assert_eq!(guest.misuses(), 0);
        {
            let _scope = GuestTlsExecScope::enter();
            crate::trace::record_hle_call("with the guest's table");
            let _ = crate::kernel::KernelContext::current();
        }
        assert_eq!(guest.misuses(), 2);
    }

    nyxia_guest_fn! {
    extern "win64" fn sample_host_fn(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
            a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6
        }
    }

    const ELEVEN_SENTINELS: [u64; 11] = [
        0x1111_1111_1111_1111,
        0x2222_2222_2222_2222,
        0x3333_3333_3333_3333,
        0x4444_4444_4444_4444,
        0x5555_5555_5555_5555,
        0x6666_6666_6666_6666,
        0x7777_7777_7777_7777,
        0x8888_8888_8888_8888,
        0x9999_9999_9999_9999,
        0xAAAA_AAAA_AAAA_AAAA,
        0xBBBB_BBBB_BBBB_BBBB,
    ];

    std::thread_local! {
        static EXPECTED_HOST_TLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    nyxia_guest_fn! {
    #[allow(clippy::too_many_arguments)]
    extern "win64" fn eleven_word_host_fn(
            a1: u64,
            a2: u64,
            a3: u64,
            a4: u64,
            a5: u64,
            a6: u64,
            a7: u64,
            a8: u64,
            a9: u64,
            a10: u64,
            a11: u64,
        ) -> u64 {
            let args = [a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11];
            let mut mismatch = 0u64;
            for (i, (arg, expected)) in args.iter().zip(ELEVEN_SENTINELS.iter()).enumerate() {
                if arg != expected {
                    mismatch |= 1u64 << i;
                }
            }
            let expected_host_tls = EXPECTED_HOST_TLS.with(std::cell::Cell::get);
            let active_tls = unsafe { crate::tls::read_gs_tls_pointer() } as usize;
            if active_tls != expected_host_tls {
                mismatch |= 1u64 << 63;
            }
            mismatch
        }
    }

    #[test]
    fn trampoline_preserves_eleven_win64_words_on_tls_swap_path() {
        assert!(slot0_bridge_available());
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        EXPECTED_HOST_TLS.with(|tls| tls.set(host_ptr as usize));
        let mut guest_slot0 = 0x1122_3344_5566_7788u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(
            host_ptr,
            guest_table.as_mut_ptr(),
        ));
        let real_addr = eleven_word_host_fn as *const () as usize;
        let stub = wrap_host_thunk(real_addr);
        assert_ne!(stub, 0);
        assert_ne!(stub, real_addr);
        let f: nyxia_guest_fn_ptr!(
            extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64
        ) = unsafe { std::mem::transmute(stub) };

        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        let fast_result = f(
            ELEVEN_SENTINELS[0],
            ELEVEN_SENTINELS[1],
            ELEVEN_SENTINELS[2],
            ELEVEN_SENTINELS[3],
            ELEVEN_SENTINELS[4],
            ELEVEN_SENTINELS[5],
            ELEVEN_SENTINELS[6],
            ELEVEN_SENTINELS[7],
            ELEVEN_SENTINELS[8],
            ELEVEN_SENTINELS[9],
            ELEVEN_SENTINELS[10],
        );
        assert_eq!(
            fast_result, 0,
            "fast path must preserve all eleven words and host TLS"
        );

        win64::set_thread_swap_frame(&mut *frame);
        let swap_result = {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);
            let result = f(
                ELEVEN_SENTINELS[0],
                ELEVEN_SENTINELS[1],
                ELEVEN_SENTINELS[2],
                ELEVEN_SENTINELS[3],
                ELEVEN_SENTINELS[4],
                ELEVEN_SENTINELS[5],
                ELEVEN_SENTINELS[6],
                ELEVEN_SENTINELS[7],
                ELEVEN_SENTINELS[8],
                ELEVEN_SENTINELS[9],
                ELEVEN_SENTINELS[10],
            );
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);
            drop(exec);
            result
        };
        assert_eq!(
            swap_result, 0,
            "TLS-swap path must preserve all eleven words and host TLS"
        );
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        assert_eq!(frame.in_guest, 0);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    #[test]
    fn trampoline_passthrough_works_when_no_frame() {
        assert!(slot0_bridge_available());
        let stub = wrap_host_thunk(sample_host_fn as *const () as usize);
        assert_ne!(stub, 0);
        assert_ne!(stub, sample_host_fn as *const () as usize);
        let f: nyxia_guest_fn_ptr!(extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64) =
            unsafe { std::mem::transmute(stub) };
        assert_eq!(f(1, 2, 3, 4, 5, 6), 1 + 4 + 9 + 16 + 25 + 36);
    }

    #[test]
    fn trampoline_swaps_gs_58_with_active_swap_frame() {
        assert!(slot0_bridge_available());
        let mut guest_slot0 = 0x1122_3344_5566_7788u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];
        let host_ptr = unsafe {
            let p: *mut *mut u8;
            core::arch::asm!("mov {}, gs:[0x58]", out(reg) p, options(nostack, readonly, preserves_flags));
            p
        };
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(
            host_ptr,
            guest_table.as_mut_ptr(),
        ));
        win64::set_thread_swap_frame(&mut *frame);
        let stub = wrap_host_thunk(sample_host_fn as *const () as usize);
        let f: nyxia_guest_fn_ptr!(extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64) =
            unsafe { std::mem::transmute(stub) };
        {
            let _exec = GuestTlsExecScope::enter();
            assert_eq!(f(1, 2, 3, 4, 5, 6), 1 + 4 + 9 + 16 + 25 + 36);
            let cur_gs = unsafe {
                let p: *mut *mut u8;
                core::arch::asm!("mov {}, gs:[0x58]", out(reg) p, options(nostack, readonly, preserves_flags));
                p
            };
            assert_eq!(cur_gs, guest_table.as_mut_ptr());
        }
        let after_gs = unsafe {
            let p: *mut *mut u8;
            core::arch::asm!("mov {}, gs:[0x58]", out(reg) p, options(nostack, readonly, preserves_flags));
            p
        };
        assert_eq!(after_gs, host_ptr);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    #[test]
    fn host_tls_entry_guard_restores_exact_gs_and_in_guest_state() {
        assert!(slot0_bridge_available());
        std::thread_local! {
            static HOST_TLS_PROBE: std::cell::Cell<u64> = const { std::cell::Cell::new(0x1640_BEEF) };
        }
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut guest_slot0 = 0x1122_3344_5566_7788u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(
            host_ptr,
            guest_table.as_mut_ptr(),
        ));
        win64::set_thread_swap_frame(&mut *frame);
        {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);
            {
                let guard = HostTlsEntryGuard::enter_for_host();
                assert!(guard.host_tls_usable());
                assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
                assert_eq!(frame.in_guest, 0);
                assert_eq!(HOST_TLS_PROBE.with(std::cell::Cell::get), 0x1640_BEEF);
                {
                    let nested = GuestTlsExecScope::enter();
                    assert_eq!(
                        unsafe { crate::tls::read_gs_tls_pointer() },
                        guest_table.as_mut_ptr()
                    );
                    assert_eq!(frame.in_guest, 1);
                    drop(nested);
                }
                assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
                assert_eq!(frame.in_guest, 0);
            }
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);
            drop(exec);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        assert_eq!(frame.in_guest, 0);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    #[test]
    fn host_tls_entry_guard_clears_and_restores_placeholder_in_guest_flag() {
        assert!(slot0_bridge_available());
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(host_ptr, host_ptr));
        frame.in_guest = 1;
        win64::set_thread_swap_frame(&mut *frame);
        {
            let guard = HostTlsEntryGuard::enter_for_host();
            assert!(guard.host_tls_usable());
            assert_eq!(frame.in_guest, 0);
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        }
        assert_eq!(frame.in_guest, 1);
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    #[test]
    fn host_tls_entry_guard_without_frame_is_noop_when_bridge_available() {
        assert!(slot0_bridge_available());
        assert!(win64::current_thread_swap_frame().is_null());
        let before = unsafe { crate::tls::read_gs_tls_pointer() };
        {
            let guard = HostTlsEntryGuard::enter_for_host();
            assert!(guard.host_tls_usable());
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before);
    }

    #[test]
    fn host_tls_entry_guard_null_host_ptr_fails_closed_without_mutation() {
        assert!(slot0_bridge_available());
        let before_gs = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut guest_slot0 = 0x1122_3344_5566_7788u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(
            std::ptr::null_mut(),
            guest_table.as_mut_ptr(),
        ));
        frame.in_guest = 1;
        win64::set_thread_swap_frame(&mut *frame);
        {
            let guard = HostTlsEntryGuard::enter_for_host();
            assert!(!guard.host_tls_usable());
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before_gs);
            assert_eq!(frame.in_guest, 1);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before_gs);
        assert_eq!(frame.in_guest, 1);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    #[test]
    fn host_tls_entry_guard_no_frame_bridge_unavailable_fails_closed() {
        assert!(slot0_bridge_available());
        assert!(win64::current_thread_swap_frame().is_null());
        assert!(!no_frame_host_tls_usable(false));
        assert!(no_frame_host_tls_usable(true));
        let before = unsafe { crate::tls::read_gs_tls_pointer() };
        {
            let guard = win64::enter_host_tls_guard_with_bridge_ready(false);
            assert!(!guard.host_tls_usable());
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before);
        {
            let guard = win64::enter_host_tls_guard_with_bridge_ready(true);
            assert!(guard.host_tls_usable());
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, before);
    }

    #[test]
    fn host_tls_entry_guard_uses_refreshed_table_pointer_on_drop() {
        assert!(slot0_bridge_available());
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut block0 = 0x1122_3344_5566_7788u64;
        let mut block1 = 0x99AA_BBCC_DDEE_FF00u64;
        let mut old_table = Box::new([(&raw mut block0).cast::<u8>()]);
        let old_table_ptr = old_table.as_mut_ptr();
        let mut new_table = Box::new([
            (&raw mut block0).cast::<u8>(),
            (&raw mut block1).cast::<u8>(),
        ]);
        let new_table_ptr = new_table.as_mut_ptr();
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(host_ptr, old_table_ptr));
        win64::set_thread_swap_frame(&mut *frame);
        {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, old_table_ptr);
            {
                let guard = HostTlsEntryGuard::enter_for_host();
                assert!(guard.host_tls_usable());
                assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
                // Simulate `GuestStaticTlsGuard::refresh_active` replacing and freeing the
                // active table buffer while the exception-dispatch guard is active.
                frame.guest_tls_ptr = new_table_ptr;
                drop(old_table);
                assert_eq!(frame.in_guest, 0);
            }
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                new_table_ptr,
                "guard drop must restore the refreshed guest TLS table"
            );
            assert_eq!(frame.in_guest, 1);
            drop(exec);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        assert_eq!(frame.in_guest, 0);
        win64::set_thread_swap_frame(std::ptr::null_mut());
        drop(new_table);
    }

    #[test]
    fn host_tls_entry_guard_restores_new_swap_frame_after_refresh() {
        assert!(slot0_bridge_available());
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut block0 = 0x1111_2222_3333_4444u64;
        let mut block1 = 0x5555_6666_7777_8888u64;
        let mut old_table = Box::new([(&raw mut block0).cast::<u8>()]);
        let old_table_ptr = old_table.as_mut_ptr();
        let mut new_table = Box::new([
            (&raw mut block0).cast::<u8>(),
            (&raw mut block1).cast::<u8>(),
        ]);
        let new_table_ptr = new_table.as_mut_ptr();
        let mut old_frame = Box::new(win64::ThreadTlsSwapFrame::new(host_ptr, old_table_ptr));
        win64::set_thread_swap_frame(&mut *old_frame);
        {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, old_table_ptr);
            {
                let guard = HostTlsEntryGuard::enter_for_host();
                assert!(guard.host_tls_usable());
                assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
                assert_eq!(old_frame.in_guest, 0);
                // Simulate refresh upgrading a placeholder guard by installing a new swap frame.
                let mut new_frame =
                    Box::new(win64::ThreadTlsSwapFrame::new(host_ptr, new_table_ptr));
                win64::set_thread_swap_frame(&mut *new_frame);
                assert_eq!(new_frame.in_guest, 0);
                drop(guard);
                assert_eq!(
                    unsafe { crate::tls::read_gs_tls_pointer() },
                    new_table_ptr,
                    "guard drop must restore through the current swap frame"
                );
                assert_eq!(new_frame.in_guest, 1);
                assert_eq!(
                    old_frame.in_guest, 0,
                    "guard drop must not write in_guest to the superseded frame"
                );
                drop(exec);
                assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
                assert_eq!(new_frame.in_guest, 0);
                win64::set_thread_swap_frame(std::ptr::null_mut());
            }
        }
        drop(new_table);
        drop(old_table);
    }

    const SIXTEEN_SENTINELS: [u64; 16] = [
        0x1111_1111_1111_1111,
        0x2222_2222_2222_2222,
        0x3333_3333_3333_3333,
        0x4444_4444_4444_4444,
        0x5555_5555_5555_5555,
        0x6666_6666_6666_6666,
        0x7777_7777_7777_7777,
        0x8888_8888_8888_8888,
        0x9999_9999_9999_9999,
        0xAAAA_AAAA_AAAA_AAAA,
        0xBBBB_BBBB_BBBB_BBBB,
        0xCCCC_CCCC_CCCC_CCCC,
        0xDDDD_DDDD_DDDD_DDDD,
        0xEEEE_EEEE_EEEE_EEEE,
        0xFFFF_0000_FFFF_0000,
        0x0123_4567_89AB_CDEF,
    ];

    nyxia_guest_fn! {
    #[allow(clippy::too_many_arguments)]
    extern "win64" fn twelve_word_host_fn(
            a1: u64,
            a2: u64,
            a3: u64,
            a4: u64,
            a5: u64,
            a6: u64,
            a7: u64,
            a8: u64,
            a9: u64,
            a10: u64,
            a11: u64,
            a12: u64,
        ) -> u64 {
            let args = [a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12];
            let mut mismatch = 0u64;
            for (i, (arg, expected)) in args.iter().zip(SIXTEEN_SENTINELS.iter()).enumerate() {
                if arg != expected {
                    mismatch |= 1u64 << i;
                }
            }
            let cur_rsp: usize;
            unsafe {
                core::arch::asm!("mov {}, rsp", out(reg) cur_rsp, options(nomem, nostack, preserves_flags));
            }
            if (cur_rsp & 0xF) != 0 {
                mismatch |= 1u64 << 62;
            }
            let expected_host_tls = EXPECTED_HOST_TLS.with(std::cell::Cell::get);
            let active_tls = unsafe { crate::tls::read_gs_tls_pointer() } as usize;
            if active_tls != expected_host_tls {
                mismatch |= 1u64 << 63;
            }
            mismatch
        }
    }

    nyxia_guest_fn! {
    #[allow(clippy::too_many_arguments)]
    extern "win64" fn sixteen_word_host_fn(
            a1: u64,
            a2: u64,
            a3: u64,
            a4: u64,
            a5: u64,
            a6: u64,
            a7: u64,
            a8: u64,
            a9: u64,
            a10: u64,
            a11: u64,
            a12: u64,
            a13: u64,
            a14: u64,
            a15: u64,
            a16: u64,
        ) -> u64 {
            let args = [
                a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16,
            ];
            let mut mismatch = 0u64;
            for (i, (arg, expected)) in args.iter().zip(SIXTEEN_SENTINELS.iter()).enumerate() {
                if arg != expected {
                    mismatch |= 1u64 << i;
                }
            }
            let cur_rsp: usize;
            unsafe {
                core::arch::asm!("mov {}, rsp", out(reg) cur_rsp, options(nomem, nostack, preserves_flags));
            }
            if (cur_rsp & 0xF) != 0 {
                mismatch |= 1u64 << 62;
            }
            let expected_host_tls = EXPECTED_HOST_TLS.with(std::cell::Cell::get);
            let active_tls = unsafe { crate::tls::read_gs_tls_pointer() } as usize;
            if active_tls != expected_host_tls {
                mismatch |= 1u64 << 63;
            }
            mismatch
        }
    }

    #[test]
    fn trampoline_preserves_twelve_and_sixteen_win64_words_on_tls_swap_path() {
        assert!(slot0_bridge_available());
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        EXPECTED_HOST_TLS.with(|tls| tls.set(host_ptr as usize));
        let mut guest_slot0 = 0x1122_3344_5566_7788u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];
        let mut frame = Box::new(win64::ThreadTlsSwapFrame::new(
            host_ptr,
            guest_table.as_mut_ptr(),
        ));

        let stub12 = wrap_host_thunk(twelve_word_host_fn as *const () as usize);
        let stub16 = wrap_host_thunk(sixteen_word_host_fn as *const () as usize);
        assert_ne!(stub12, 0);
        assert_ne!(stub16, 0);

        let f12: nyxia_guest_fn_ptr!(
            extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64
        ) = unsafe { std::mem::transmute(stub12) };
        let f16: nyxia_guest_fn_ptr!(
            extern "win64" fn(
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
                u64,
            ) -> u64
        ) = unsafe { std::mem::transmute(stub16) };

        assert_eq!(
            f12(
                SIXTEEN_SENTINELS[0],
                SIXTEEN_SENTINELS[1],
                SIXTEEN_SENTINELS[2],
                SIXTEEN_SENTINELS[3],
                SIXTEEN_SENTINELS[4],
                SIXTEEN_SENTINELS[5],
                SIXTEEN_SENTINELS[6],
                SIXTEEN_SENTINELS[7],
                SIXTEEN_SENTINELS[8],
                SIXTEEN_SENTINELS[9],
                SIXTEEN_SENTINELS[10],
                SIXTEEN_SENTINELS[11],
            ),
            0,
            "fast path must preserve 12 Win64 args, 16-byte stack alignment, and host TLS"
        );
        assert_eq!(
            f16(
                SIXTEEN_SENTINELS[0],
                SIXTEEN_SENTINELS[1],
                SIXTEEN_SENTINELS[2],
                SIXTEEN_SENTINELS[3],
                SIXTEEN_SENTINELS[4],
                SIXTEEN_SENTINELS[5],
                SIXTEEN_SENTINELS[6],
                SIXTEEN_SENTINELS[7],
                SIXTEEN_SENTINELS[8],
                SIXTEEN_SENTINELS[9],
                SIXTEEN_SENTINELS[10],
                SIXTEEN_SENTINELS[11],
                SIXTEEN_SENTINELS[12],
                SIXTEEN_SENTINELS[13],
                SIXTEEN_SENTINELS[14],
                SIXTEEN_SENTINELS[15],
            ),
            0,
            "fast path must preserve 16 Win64 args, 16-byte stack alignment, and host TLS"
        );

        win64::set_thread_swap_frame(&mut *frame);
        {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);

            let r12 = f12(
                SIXTEEN_SENTINELS[0],
                SIXTEEN_SENTINELS[1],
                SIXTEEN_SENTINELS[2],
                SIXTEEN_SENTINELS[3],
                SIXTEEN_SENTINELS[4],
                SIXTEEN_SENTINELS[5],
                SIXTEEN_SENTINELS[6],
                SIXTEEN_SENTINELS[7],
                SIXTEEN_SENTINELS[8],
                SIXTEEN_SENTINELS[9],
                SIXTEEN_SENTINELS[10],
                SIXTEEN_SENTINELS[11],
            );
            assert_eq!(
                r12, 0,
                "TLS-swap path must preserve 12 Win64 args, 16-byte alignment, and host TLS"
            );
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);

            let r16 = f16(
                SIXTEEN_SENTINELS[0],
                SIXTEEN_SENTINELS[1],
                SIXTEEN_SENTINELS[2],
                SIXTEEN_SENTINELS[3],
                SIXTEEN_SENTINELS[4],
                SIXTEEN_SENTINELS[5],
                SIXTEEN_SENTINELS[6],
                SIXTEEN_SENTINELS[7],
                SIXTEEN_SENTINELS[8],
                SIXTEEN_SENTINELS[9],
                SIXTEEN_SENTINELS[10],
                SIXTEEN_SENTINELS[11],
                SIXTEEN_SENTINELS[12],
                SIXTEEN_SENTINELS[13],
                SIXTEEN_SENTINELS[14],
                SIXTEEN_SENTINELS[15],
            );
            assert_eq!(
                r16, 0,
                "TLS-swap path must preserve 16 Win64 args, 16-byte alignment, and host TLS"
            );
            assert_eq!(
                unsafe { crate::tls::read_gs_tls_pointer() },
                guest_table.as_mut_ptr()
            );
            assert_eq!(frame.in_guest, 1);
            drop(exec);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        assert_eq!(frame.in_guest, 0);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    nyxia_guest_fn! {
    extern "win64" fn clear_swap_frame_in_callee() -> u64 {
            win64::set_thread_swap_frame(std::ptr::null_mut());
            0xCAFE_1234_5678_9ABC
        }
    }

    nyxia_guest_fn! {
    extern "win64" fn clear_guest_tls_ptr_in_callee() -> u64 {
            let frame = win64::current_thread_swap_frame();
            if !frame.is_null() {
                unsafe {
                    (*frame).guest_tls_ptr = std::ptr::null_mut();
                }
            }
            0xDEAD_BEEF_1122_3344
        }
    }

    #[test]
    fn trampoline_skips_post_call_restore_on_null_frame_or_null_guest_tls_ptr() {
        assert!(slot0_bridge_available());
        let host_ptr = unsafe { crate::tls::read_gs_tls_pointer() };
        let mut guest_slot0 = 0x1122_3344_5566_7788u64;
        let mut guest_table = [(&raw mut guest_slot0).cast::<u8>()];

        // Case 1: callee clears thread swap frame to null.
        let mut frame1 = Box::new(win64::ThreadTlsSwapFrame::new(
            host_ptr,
            guest_table.as_mut_ptr(),
        ));
        win64::set_thread_swap_frame(&mut *frame1);
        let stub1 = wrap_host_thunk(clear_swap_frame_in_callee as *const () as usize);
        let f1: nyxia_guest_fn_ptr!(extern "win64" fn() -> u64) =
            unsafe { std::mem::transmute(stub1) };
        {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(f1(), 0xCAFE_1234_5678_9ABC);
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
            assert!(win64::current_thread_swap_frame().is_null());
            assert_eq!(frame1.in_guest, 0);
            drop(exec);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);

        // Case 2: callee clears `frame.guest_tls_ptr` to null.
        let mut frame2 = Box::new(win64::ThreadTlsSwapFrame::new(
            host_ptr,
            guest_table.as_mut_ptr(),
        ));
        win64::set_thread_swap_frame(&mut *frame2);
        let stub2 = wrap_host_thunk(clear_guest_tls_ptr_in_callee as *const () as usize);
        let f2: nyxia_guest_fn_ptr!(extern "win64" fn() -> u64) =
            unsafe { std::mem::transmute(stub2) };
        {
            let exec = GuestTlsExecScope::enter();
            assert_eq!(f2(), 0xDEAD_BEEF_1122_3344);
            assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
            assert_eq!(frame2.in_guest, 0);
            drop(exec);
        }
        assert_eq!(unsafe { crate::tls::read_gs_tls_pointer() }, host_ptr);
        win64::set_thread_swap_frame(std::ptr::null_mut());
    }

    extern "win64" fn packed_slab_target<const N: u64>() -> u64 {
        N
    }

    #[test]
    fn wrap_host_thunk_slice_packs_batch_into_single_rx_slab_page() {
        assert!(slot0_bridge_available());
        let orig: [usize; 18] = [
            packed_slab_target::<1001> as *const () as usize,
            packed_slab_target::<1002> as *const () as usize,
            0,
            packed_slab_target::<1003> as *const () as usize,
            packed_slab_target::<1004> as *const () as usize,
            packed_slab_target::<1005> as *const () as usize,
            packed_slab_target::<1006> as *const () as usize,
            packed_slab_target::<1007> as *const () as usize,
            packed_slab_target::<1008> as *const () as usize,
            packed_slab_target::<1009> as *const () as usize,
            packed_slab_target::<1010> as *const () as usize,
            packed_slab_target::<1011> as *const () as usize,
            packed_slab_target::<1012> as *const () as usize,
            packed_slab_target::<1013> as *const () as usize,
            packed_slab_target::<1014> as *const () as usize,
            packed_slab_target::<1015> as *const () as usize,
            packed_slab_target::<1016> as *const () as usize,
            packed_slab_target::<1001> as *const () as usize, // duplicate of index 0
        ];
        let mut slots = orig;
        wrap_host_thunk_slice(&mut slots);

        assert_eq!(slots[2], 0, "zero slot must remain zero");
        assert_eq!(
            slots[17], slots[0],
            "duplicate target must reuse the same cached stub"
        );

        let page_base = slots[0] & !0xFFFusize;
        let expected_vals = [
            1001u64, 1002, 0, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013,
            1014, 1015, 1016, 1001,
        ];
        let mut prev_stub = 0usize;
        for (idx, (&stub, &orig_addr)) in slots.iter().zip(orig.iter()).enumerate() {
            if idx == 2 {
                continue;
            }
            assert_ne!(stub, 0);
            assert_ne!(stub, orig_addr);
            assert_eq!(
                stub & !0xFFFusize,
                page_base,
                "slot {idx} must be packed onto the same 4 KiB RX slab page"
            );
            if idx > 0 && idx != 17 {
                assert_eq!(stub - prev_stub, 24);
            }
            if idx != 17 {
                prev_stub = stub;
            }
            let f: nyxia_guest_fn_ptr!(extern "win64" fn() -> u64) =
                unsafe { std::mem::transmute(stub) };
            assert_eq!(f(), expected_vals[idx]);
        }
    }
}
