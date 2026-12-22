//! Windows vectored exception handler (VEH) crash diagnostics and sibling stack dumps.

/// Compute the relative virtual address (`rip - base`) when `rip` falls inside `[base, base + size)`.
pub(super) fn compute_host_rva(rip: usize, base: usize, size: usize) -> Option<usize> {
    if base != 0 && size != 0 && rip >= base && rip < base.saturating_add(size) {
        Some(rip - base)
    } else {
        None
    }
}

#[cfg(any(all(windows, target_arch = "x86_64"), test))]
pub(super) mod veh_sibling {
    use std::io::{Cursor, Write as _};
    use std::sync::atomic::{AtomicU32, Ordering};

    pub(in crate::boot_cli) const MAX_SIBLING_DUMPS: u32 = 4;
    pub(in crate::boot_cli) const SIBLING_STACK_SCAN_QWORDS: usize = 128;
    pub(in crate::boot_cli) const MAX_SIBLING_FRAMES: usize = 6;
    pub(in crate::boot_cli) const MAX_SIBLING_THREADS: usize = 64;
    pub(in crate::boot_cli) const SIBLING_LINE_BUF_LEN: usize = 256;
    pub(in crate::boot_cli) const STACK_SCAN_QWORDS: usize = 128;
    pub(in crate::boot_cli) const MAX_STACK_SCAN_MATCHES: usize = 24;
    pub(in crate::boot_cli) const STACK_SCAN_BUF_LEN: usize = 3072;
    pub(in crate::boot_cli) const MBI_META_BUF_LEN: usize = 512;

    static VEH_SIBLING_DUMP_COUNT: AtomicU32 = AtomicU32::new(0);

    /// Claim one bounded sibling thread dump slot for the current boot-probe session.
    pub(in crate::boot_cli) fn try_claim_dump() -> bool {
        VEH_SIBLING_DUMP_COUNT
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < MAX_SIBLING_DUMPS).then_some(count + 1)
            })
            .is_ok()
    }

    /// Reset the bounded sibling thread dump counter (called on VEH install and drop).
    pub(in crate::boot_cli) fn reset_dump_guard() {
        VEH_SIBLING_DUMP_COUNT.store(0, Ordering::Release);
    }

    /// Collect and format up to [`MAX_STACK_SCAN_MATCHES`] stack slots whose values
    /// fall inside a registered guest module span or the host executable image span,
    /// scanning at most [`STACK_SCAN_QWORDS`] qwords starting at `rsp`.
    ///
    /// Guest module matches take precedence over host image matches; passing
    /// `host_base == 0` or `host_size == 0` degrades to guest-only matching.
    /// Stops early if `read_qword` returns `None` (unreadable or overflowing address)
    /// or once [`MAX_STACK_SCAN_MATCHES`] matching entries have been written.
    pub(in crate::boot_cli) fn format_stack_scan<R, L>(
        rsp: usize,
        buf: &mut [u8],
        host_base: usize,
        host_size: usize,
        mut read_qword: R,
        mut lookup_base: L,
    ) -> usize
    where
        R: FnMut(usize) -> Option<u64>,
        L: FnMut(usize) -> Option<usize>,
    {
        let mut cursor = Cursor::new(buf);
        let mut matches = 0usize;
        for i in 0..STACK_SCAN_QWORDS {
            if matches >= MAX_STACK_SCAN_MATCHES {
                break;
            }
            let Some(off) = i.checked_mul(std::mem::size_of::<u64>()) else {
                break;
            };
            let Some(slot_addr) = rsp.checked_add(off) else {
                break;
            };
            let Some(val) = read_qword(slot_addr) else {
                break;
            };
            if let Some(mod_base) = lookup_base(val as usize) {
                let mod_rva = (val as usize).saturating_sub(mod_base);
                let _ = writeln!(
                    cursor,
                    "  stack[+0x{off:02X}]=0x{val:016X} (base=0x{mod_base:016X} rva=0x{mod_rva:X})"
                );
                matches += 1;
            } else if let Some(host_rva) =
                super::compute_host_rva(val as usize, host_base, host_size)
            {
                let _ = writeln!(
                    cursor,
                    "  stack[+0x{off:02X}]=0x{val:016X} (host_base=0x{host_base:016X} host_rva=0x{host_rva:X})"
                );
                matches += 1;
            }
        }
        cursor.position() as usize
    }

    /// Compact, platform-neutral summary of a virtual memory region for
    /// allocation-free VEH diagnostic formatting.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::boot_cli) struct MbiSummary {
        pub(in crate::boot_cli) base: usize,
        pub(in crate::boot_cli) alloc_base: usize,
        pub(in crate::boot_cli) size: usize,
        pub(in crate::boot_cli) state: u32,
        pub(in crate::boot_cli) protect: u32,
        pub(in crate::boot_cli) mem_type: u32,
    }

    /// Format a `fault_mbi` line into a caller-provided buffer without heap allocation.
    pub(in crate::boot_cli) fn format_fault_mbi(mbi: &MbiSummary, buf: &mut [u8]) -> usize {
        let mut cursor = Cursor::new(buf);
        let _ = writeln!(
            cursor,
            "  fault_mbi base=0x{:016X} alloc=0x{:016X} size=0x{:X} state=0x{:X} prot=0x{:X} type=0x{:X}",
            mbi.base, mbi.alloc_base, mbi.size, mbi.state, mbi.protect, mbi.mem_type
        );
        cursor.position() as usize
    }

    /// Format a `rip_mbi` line into a caller-provided buffer without heap allocation.
    pub(in crate::boot_cli) fn format_rip_mbi(
        rip: usize,
        mbi: &MbiSummary,
        buf: &mut [u8],
    ) -> usize {
        let mut cursor = Cursor::new(buf);
        let off = rip.saturating_sub(mbi.alloc_base);
        let _ = writeln!(
            cursor,
            "  rip_mbi alloc=0x{:016X} off=0x{:X} type=0x{:X}",
            mbi.alloc_base, off, mbi.mem_type
        );
        cursor.position() as usize
    }

    /// Format a `ret0` line into a caller-provided buffer without heap allocation.
    pub(in crate::boot_cli) fn format_ret0_mbi(
        ret0: u64,
        mbi: Option<&MbiSummary>,
        buf: &mut [u8],
    ) -> usize {
        let mut cursor = Cursor::new(buf);
        if let Some(mbi) = mbi {
            let off = (ret0 as usize).saturating_sub(mbi.alloc_base);
            let _ = writeln!(
                cursor,
                "  ret0=0x{ret0:016X} alloc=0x{:016X} off=0x{:X} type=0x{:X}",
                mbi.alloc_base, off, mbi.mem_type
            );
        } else {
            let _ = writeln!(cursor, "  ret0=0x{ret0:016X}");
        }
        cursor.position() as usize
    }

    /// Compact, allocation-free snapshot of a sibling thread that references guest code.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::boot_cli) struct SiblingThreadSnapshot {
        pub(in crate::boot_cli) tid: u32,
        pub(in crate::boot_cli) rip_host: u64,
        pub(in crate::boot_cli) rip_rva: Option<u64>,
        pub(in crate::boot_cli) frames: [u64; MAX_SIBLING_FRAMES],
        pub(in crate::boot_cli) frame_count: usize,
    }

    /// Build a [`SiblingThreadSnapshot`] from a captured RIP and scanned stack qwords.
    ///
    /// Returns `None` when neither `rip` nor any scanned stack qword (within
    /// [`SIBLING_STACK_SCAN_QWORDS`]) falls inside a registered guest module span.
    pub(in crate::boot_cli) fn build_snapshot<F>(
        tid: u32,
        rip: u64,
        stack_qwords: &[u64],
        mut lookup_base: F,
    ) -> Option<SiblingThreadSnapshot>
    where
        F: FnMut(usize) -> Option<usize>,
    {
        let rip_rva =
            lookup_base(rip as usize).map(|base| (rip as usize).saturating_sub(base) as u64);
        let mut frames = [0u64; MAX_SIBLING_FRAMES];
        let mut frame_count = 0usize;
        for &val in stack_qwords.iter().take(SIBLING_STACK_SCAN_QWORDS) {
            if frame_count == MAX_SIBLING_FRAMES {
                break;
            }
            if let Some(base) = lookup_base(val as usize) {
                frames[frame_count] = (val as usize).saturating_sub(base) as u64;
                frame_count += 1;
            }
        }
        if rip_rva.is_none() && frame_count == 0 {
            return None;
        }
        Some(SiblingThreadSnapshot {
            tid,
            rip_host: rip,
            rip_rva,
            frames,
            frame_count,
        })
    }

    /// Format a [`SiblingThreadSnapshot`] into a caller-provided buffer without heap allocation.
    pub(in crate::boot_cli) fn format_snapshot(
        snapshot: &SiblingThreadSnapshot,
        buf: &mut [u8],
    ) -> usize {
        let mut cursor = Cursor::new(buf);
        let _ = write!(cursor, "[nyxia-veh]   sibling tid={} ", snapshot.tid);
        if let Some(rva) = snapshot.rip_rva {
            let _ = write!(cursor, "rip=rva=0x{rva:08X}");
        } else {
            let _ = write!(cursor, "rip=host=0x{:X}", snapshot.rip_host);
        }
        let _ = write!(cursor, " frames=[");
        let count = snapshot.frame_count.min(MAX_SIBLING_FRAMES);
        for (i, &frame_rva) in snapshot.frames[..count].iter().enumerate() {
            if i > 0 {
                let _ = write!(cursor, ", ");
            }
            let _ = write!(cursor, "0x{frame_rva:08X}");
        }
        let _ = writeln!(cursor, "]");
        cursor.position() as usize
    }

    /// Tracks the bounded number of emitted sibling thread snapshots.
    pub(in crate::boot_cli) struct BoundedSnapshotCounter {
        count: usize,
        limit: usize,
    }

    impl BoundedSnapshotCounter {
        pub(in crate::boot_cli) const fn new(limit: usize) -> Self {
            Self { count: 0, limit }
        }

        pub(in crate::boot_cli) fn can_accept(&self) -> bool {
            self.count < self.limit
        }

        pub(in crate::boot_cli) fn record(&mut self) -> bool {
            if self.count < self.limit {
                self.count += 1;
                true
            } else {
                false
            }
        }

        #[cfg(test)]
        pub(in crate::boot_cli) fn count(&self) -> usize {
            self.count
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(super) mod veh {
    use std::ffi::c_void;
    use std::io::{Cursor, Write as _};
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    use nyxia_hle::{LoadedImage, lookup_module_base_for_pc};

    static VEH_HOST_TLS_SLOT0: AtomicUsize = AtomicUsize::new(0);
    static VEH_GUEST_TLS_BLOCK: AtomicUsize = AtomicUsize::new(0);
    static VEH_GUEST_TLS_INDEX: AtomicU32 = AtomicU32::new(0);
    static VEH_HOST_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
    static VEH_HOST_IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
    static HOST_FAULT_LOG_COUNT: AtomicU32 = AtomicU32::new(0);
    static GUEST_FAULT_COUNT: AtomicU32 = AtomicU32::new(0);
    static GUEST_BREAKPOINT_COUNT: AtomicU32 = AtomicU32::new(0);

    const MAX_HOST_FAULT_LOGS: u32 = 4;

    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4; // (DWORD)-12

    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
    const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
    const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
    const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;
    const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;

    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_GUARD: u32 = 0x100;
    const READABLE_PROTECT_MASK: u32 =
        PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;

    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    const THREAD_GET_CONTEXT: u32 = 0x0008;
    const CONTEXT_AMD64: u32 = 0x0010_0000;
    const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0000_0001;

    #[repr(C)]
    struct ExceptionRecord {
        exception_code: u32,
        exception_flags: u32,
        exception_record: *const ExceptionRecord,
        exception_address: *const c_void,
        number_parameters: u32,
        _pad: u32,
        exception_information: [usize; 15],
    }

    #[repr(C, align(16))]
    struct Win64Context {
        _pad0: [u8; 0x78],
        rax: u64,
        rcx: u64,
        rdx: u64,
        rbx: u64,
        rsp: u64,
        rbp: u64,
        rsi: u64,
        rdi: u64,
        r8: u64,
        r9: u64,
        r10: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        r14: u64,
        r15: u64,
        rip: u64,
    }

    const _: () = {
        assert!(offset_of!(Win64Context, rax) == 0x78);
        assert!(offset_of!(Win64Context, rcx) == 0x80);
        assert!(offset_of!(Win64Context, rdx) == 0x88);
        assert!(offset_of!(Win64Context, rbx) == 0x90);
        assert!(offset_of!(Win64Context, rsp) == 0x98);
        assert!(offset_of!(Win64Context, rbp) == 0xA0);
        assert!(offset_of!(Win64Context, rsi) == 0xA8);
        assert!(offset_of!(Win64Context, rdi) == 0xB0);
        assert!(offset_of!(Win64Context, r8) == 0xB8);
        assert!(offset_of!(Win64Context, r9) == 0xC0);
        assert!(offset_of!(Win64Context, r10) == 0xC8);
        assert!(offset_of!(Win64Context, r11) == 0xD0);
        assert!(offset_of!(Win64Context, r12) == 0xD8);
        assert!(offset_of!(Win64Context, r13) == 0xE0);
        assert!(offset_of!(Win64Context, r14) == 0xE8);
        assert!(offset_of!(Win64Context, r15) == 0xF0);
        assert!(offset_of!(Win64Context, rip) == 0xF8);
    };

    #[repr(C)]
    #[derive(Default)]
    struct MemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad0: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        mem_type: u32,
        _pad1: u32,
    }

    const _: () = {
        assert!(size_of::<MemoryBasicInformation>() == 48);
    };

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *mut ExceptionRecord,
        context_record: *mut Win64Context,
    }

    /// Full 16-byte-aligned Win64 `CONTEXT` storage (1232 bytes) for `GetThreadContext`.
    #[repr(C, align(16))]
    struct FullWin64Context {
        _pad0: [u8; 0x30],
        context_flags: u32,
        _pad1: [u8; 0x64],
        rsp: u64,
        _pad2: [u8; 0x58],
        rip: u64,
        _pad3: [u8; 0x3D0],
    }

    impl FullWin64Context {
        const fn zeroed() -> Self {
            Self {
                _pad0: [0; 0x30],
                context_flags: 0,
                _pad1: [0; 0x64],
                rsp: 0,
                _pad2: [0; 0x58],
                rip: 0,
                _pad3: [0; 0x3D0],
            }
        }
    }

    const _: () = {
        assert!(size_of::<FullWin64Context>() == 0x4D0);
        assert!(std::mem::align_of::<FullWin64Context>() == 16);
        assert!(offset_of!(FullWin64Context, context_flags) == 0x30);
        assert!(offset_of!(FullWin64Context, rsp) == 0x98);
        assert!(offset_of!(FullWin64Context, rip) == 0xF8);
    };

    /// Win32 `THREADENTRY32` layout for `Thread32First` / `Thread32Next`.
    #[repr(C)]
    struct ThreadEntry32 {
        dw_size: u32,
        cnt_usage: u32,
        th32_thread_id: u32,
        th32_owner_process_id: u32,
        tp_base_pri: i32,
        tp_delta_pri: i32,
        dw_flags: u32,
    }

    const _: () = {
        assert!(size_of::<ThreadEntry32>() == 28);
        assert!(offset_of!(ThreadEntry32, th32_thread_id) == 8);
        assert!(offset_of!(ThreadEntry32, th32_owner_process_id) == 12);
    };

    struct HandleGuard(*mut c_void);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: `self.0` is an owned Win32 handle.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct SuspendedThreadGuard {
        handle: *mut c_void,
    }

    impl SuspendedThreadGuard {
        unsafe fn suspend(tid: u32) -> Option<Self> {
            // SAFETY: `OpenThread` returns null on failure or an owned handle with the requested rights.
            let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, tid) };
            if handle.is_null() {
                return None;
            }
            // SAFETY: `handle` is valid and grants `THREAD_SUSPEND_RESUME`.
            let prev_count = unsafe { SuspendThread(handle) };
            if prev_count == u32::MAX {
                // SAFETY: `handle` is valid and owned by this function on failure.
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return None;
            }
            Some(Self { handle })
        }
    }

    impl Drop for SuspendedThreadGuard {
        fn drop(&mut self) {
            // SAFETY: `self.handle` is a valid suspended thread handle owned by this guard.
            unsafe {
                let _ = ResumeThread(self.handle);
                let _ = CloseHandle(self.handle);
            }
        }
    }

    type VectoredExceptionHandler =
        unsafe extern "system" fn(exception_info: *mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddVectoredExceptionHandler(
            first: u32,
            handler: VectoredExceptionHandler,
        ) -> *mut c_void;
        fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Thread32First(h_snapshot: *mut c_void, lpte: *mut ThreadEntry32) -> i32;
        fn Thread32Next(h_snapshot: *mut c_void, lpte: *mut ThreadEntry32) -> i32;
        fn OpenThread(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_thread_id: u32,
        ) -> *mut c_void;
        fn SuspendThread(h_thread: *mut c_void) -> u32;
        fn ResumeThread(h_thread: *mut c_void) -> u32;
        fn GetThreadContext(h_thread: *mut c_void, lp_context: *mut FullWin64Context) -> i32;
        fn ReadProcessMemory(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            lp_buffer: *mut c_void,
            n_size: usize,
            lp_number_of_bytes_read: *mut usize,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn VirtualQuery(
            lp_address: *const c_void,
            lp_buffer: *mut MemoryBasicInformation,
            dw_length: usize,
        ) -> usize;
        fn WriteFile(
            h_file: *mut c_void,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        pub(in crate::boot_cli) fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
    }

    pub(in crate::boot_cli) fn is_fatal_host_fault(code: u32) -> bool {
        matches!(
            code,
            EXCEPTION_ACCESS_VIOLATION
                | EXCEPTION_ILLEGAL_INSTRUCTION
                | EXCEPTION_INT_DIVIDE_BY_ZERO
                | EXCEPTION_PRIV_INSTRUCTION
                | EXCEPTION_STACK_OVERFLOW
        )
    }

    pub(in crate::boot_cli) fn reset_host_fault_log_count() {
        HOST_FAULT_LOG_COUNT.store(0, Ordering::Release);
        GUEST_FAULT_COUNT.store(0, Ordering::Release);
        GUEST_BREAKPOINT_COUNT.store(0, Ordering::Release);
        super::veh_sibling::reset_dump_guard();
    }

    pub(in crate::boot_cli) fn try_claim_host_fault_log_slot() -> bool {
        HOST_FAULT_LOG_COUNT
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < MAX_HOST_FAULT_LOGS).then_some(count + 1)
            })
            .is_ok()
    }

    pub(crate) fn snapshot_fault_counts() -> (u32, u32, u32) {
        (
            HOST_FAULT_LOG_COUNT.load(Ordering::Acquire),
            GUEST_FAULT_COUNT.load(Ordering::Acquire),
            GUEST_BREAKPOINT_COUNT.load(Ordering::Acquire),
        )
    }

    /// Lock-free saturating increment for handler-time counters (no allocation, no panics).
    fn bump_guest_counter(counter: &AtomicU32) {
        let _ = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
            Some(count.saturating_add(1))
        });
    }

    fn fault_name(code: u32) -> Option<&'static str> {
        match code {
            EXCEPTION_ACCESS_VIOLATION => Some("ACCESS_VIOLATION"),
            EXCEPTION_ILLEGAL_INSTRUCTION => Some("ILLEGAL_INSTRUCTION"),
            EXCEPTION_INT_DIVIDE_BY_ZERO => Some("INT_DIVIDE_BY_ZERO"),
            EXCEPTION_PRIV_INSTRUCTION => Some("PRIV_INSTRUCTION"),
            EXCEPTION_STACK_OVERFLOW => Some("STACK_OVERFLOW"),
            EXCEPTION_BREAKPOINT => Some("BREAKPOINT"),
            _ => None,
        }
    }

    /// Query virtual memory region metadata for `addr` via `VirtualQuery` (lock-free, no allocation).
    pub(in crate::boot_cli) fn query_mbi(addr: usize) -> Option<super::veh_sibling::MbiSummary> {
        let mut mbi = MemoryBasicInformation::default();
        // SAFETY: `mbi` is valid writable stack storage of `size_of::<MemoryBasicInformation>()` bytes.
        let queried = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                size_of::<MemoryBasicInformation>(),
            )
        };
        if queried < size_of::<MemoryBasicInformation>() {
            return None;
        }
        Some(super::veh_sibling::MbiSummary {
            base: mbi.base_address,
            alloc_base: mbi.allocation_base,
            size: mbi.region_size,
            state: mbi.state,
            protect: mbi.protect,
            mem_type: mbi.mem_type,
        })
    }

    /// Verify via `VirtualQuery` that `[addr, addr + len)` lies in committed, readable, non-guard memory.
    fn is_readable_range(addr: usize, len: usize) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        let Some(mbi) = query_mbi(addr) else {
            return false;
        };
        if mbi.state != MEM_COMMIT
            || (mbi.protect & PAGE_GUARD) != 0
            || (mbi.protect & READABLE_PROTECT_MASK) == 0
        {
            return false;
        }
        let region_end = mbi.base.saturating_add(mbi.size);
        addr >= mbi.base && end <= region_end
    }

    /// Safely read a `u64` from `addr` after verifying via `VirtualQuery` that the
    /// entire 8-byte span lies in committed, readable, non-guard memory.
    unsafe fn try_read_u64_safe(addr: usize) -> Option<u64> {
        if !is_readable_range(addr, size_of::<u64>()) {
            return None;
        }
        // SAFETY: `is_readable_range` confirmed `[addr, addr + 8)` is committed and readable.
        Some(unsafe { std::ptr::read_unaligned(addr as *const u64) })
    }

    unsafe fn write_stderr(bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // SAFETY: `GetStdHandle` and `WriteFile` write a caller-provided buffer to stderr without heap allocation.
        unsafe {
            let stderr_handle = GetStdHandle(STD_ERROR_HANDLE);
            if !stderr_handle.is_null() && stderr_handle != (-1isize as *mut c_void) {
                let mut written = 0u32;
                let _ = WriteFile(
                    stderr_handle,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                    &mut written,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    #[inline(never)]
    unsafe fn emit_stack_scan(rsp: usize) {
        let host_base = VEH_HOST_IMAGE_BASE.load(Ordering::Acquire);
        let host_size = VEH_HOST_IMAGE_SIZE.load(Ordering::Acquire);
        let mut scan_buf = [0u8; super::veh_sibling::STACK_SCAN_BUF_LEN];
        let len = super::veh_sibling::format_stack_scan(
            rsp,
            &mut scan_buf,
            host_base,
            host_size,
            // SAFETY: `try_read_u64_safe` validates each 8-byte read with `VirtualQuery`.
            |slot_addr| unsafe { try_read_u64_safe(slot_addr) },
            lookup_module_base_for_pc,
        );
        // SAFETY: `scan_buf[..len]` is valid formatted output on the stack.
        unsafe { write_stderr(&scan_buf[..len]) };
    }

    #[inline(never)]
    unsafe fn emit_sibling_thread_snapshots() {
        use super::veh_sibling::{
            BoundedSnapshotCounter, MAX_SIBLING_THREADS, SIBLING_LINE_BUF_LEN,
            SIBLING_STACK_SCAN_QWORDS, build_snapshot, format_snapshot,
        };

        // SAFETY: `GetCurrentProcess`, `GetCurrentProcessId`, and `GetCurrentThreadId` are always safe.
        let (process, current_pid, current_tid) = unsafe {
            (
                GetCurrentProcess(),
                GetCurrentProcessId(),
                GetCurrentThreadId(),
            )
        };
        // SAFETY: `TH32CS_SNAPTHREAD` uses a kernel snapshot and does not acquire the loader lock.
        let snap_handle = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap_handle.is_null() || snap_handle == INVALID_HANDLE_VALUE {
            return;
        }
        let _snap_guard = HandleGuard(snap_handle);

        let mut entry = ThreadEntry32 {
            dw_size: size_of::<ThreadEntry32>() as u32,
            cnt_usage: 0,
            th32_thread_id: 0,
            th32_owner_process_id: 0,
            tp_base_pri: 0,
            tp_delta_pri: 0,
            dw_flags: 0,
        };
        // SAFETY: `snap_handle` is valid and `entry.dw_size` is initialized to `size_of::<ThreadEntry32>()`.
        let mut has_entry = unsafe { Thread32First(snap_handle, &mut entry) } != 0;
        let mut counter = BoundedSnapshotCounter::new(MAX_SIBLING_THREADS);
        let mut raw_stack = [0u64; SIBLING_STACK_SCAN_QWORDS];
        let mut line_buf = [0u8; SIBLING_LINE_BUF_LEN];

        while has_entry && counter.can_accept() {
            let tid = if entry.dw_size >= 16 && entry.th32_owner_process_id == current_pid {
                entry.th32_thread_id
            } else {
                0
            };
            if tid != 0 && tid != current_tid {
                let mut ctx = FullWin64Context::zeroed();
                ctx.context_flags = CONTEXT_CONTROL;
                let mut bytes_read = 0usize;
                let captured = {
                    // SAFETY: `tid` is a sibling thread in the current process (`tid != current_tid`).
                    let Some(guard) = (unsafe { SuspendedThreadGuard::suspend(tid) }) else {
                        has_entry = unsafe { Thread32Next(snap_handle, &mut entry) } != 0;
                        continue;
                    };
                    // SAFETY: `guard.handle` is suspended and `ctx` is 16-byte aligned and 1232 bytes long.
                    let ok = unsafe { GetThreadContext(guard.handle, &mut ctx) } != 0;
                    if ok && ctx.rsp != 0 {
                        // SAFETY: `ReadProcessMemory` safely copies readable bytes without faulting on guard pages.
                        let _ = unsafe {
                            ReadProcessMemory(
                                process,
                                ctx.rsp as *const c_void,
                                raw_stack.as_mut_ptr().cast::<c_void>(),
                                size_of_val(&raw_stack),
                                &mut bytes_read,
                            )
                        };
                    }
                    ok.then_some((
                        ctx.rip,
                        (bytes_read.min(size_of_val(&raw_stack))) / size_of::<u64>(),
                    ))
                };
                // `SuspendedThreadGuard` is already dropped here so the sibling thread has resumed
                // before module-span resolution or stderr output.
                if let Some((rip, qwords_read)) = captured
                    && let Some(snapshot) = build_snapshot(
                        tid,
                        rip,
                        &raw_stack[..qwords_read],
                        lookup_module_base_for_pc,
                    )
                {
                    let len = format_snapshot(&snapshot, &mut line_buf);
                    // SAFETY: `line_buf[..len]` is valid formatted output on the stack.
                    unsafe { write_stderr(&line_buf[..len]) };
                    let _ = counter.record();
                }
            }
            // SAFETY: `snap_handle` is valid and `entry` was initialized for `Thread32First`.
            has_entry = unsafe { Thread32Next(snap_handle, &mut entry) } != 0;
        }
    }

    unsafe extern "system" fn diagnostic_veh_handler(
        exception_info: *mut ExceptionPointers,
    ) -> i32 {
        if exception_info.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: Windows passes a valid `EXCEPTION_POINTERS` pointer to VEH callbacks.
        let (record_ptr, ctx_ptr) = unsafe {
            (
                (*exception_info).exception_record,
                (*exception_info).context_record,
            )
        };
        if record_ptr.is_null() || ctx_ptr.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: Both pointers were verified non-null above.
        let (record, ctx) = unsafe { (&*record_ptr, &*ctx_ptr) };
        let code = record.exception_code;
        let Some(name) = fault_name(code) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let rip = ctx.rip as usize;
        let module_base = lookup_module_base_for_pc(rip);
        if module_base.is_none() && (!is_fatal_host_fault(code) || !try_claim_host_fault_log_slot())
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if module_base.is_some() {
            bump_guest_counter(&GUEST_FAULT_COUNT);
            if code == EXCEPTION_BREAKPOINT {
                bump_guest_counter(&GUEST_BREAKPOINT_COUNT);
            }
        }
        let num_params =
            (record.number_parameters as usize).min(record.exception_information.len());
        // SAFETY: `GetCurrentThreadId` is always safe and lock-free.
        let tid = unsafe { GetCurrentThreadId() };
        let (host_base, host_size) = if module_base.is_none() {
            (
                VEH_HOST_IMAGE_BASE.load(Ordering::Acquire),
                VEH_HOST_IMAGE_SIZE.load(Ordering::Acquire),
            )
        } else {
            (0, 0)
        };

        let mut header_buf = [0u8; 1024];
        let header_len = {
            let mut cursor = Cursor::new(&mut header_buf[..]);
            if let Some(base) = module_base {
                let rva = rip.saturating_sub(base);
                let _ = write!(
                    cursor,
                    "[nyxia-veh] guest fault {name} (0x{code:08X}) rip=0x{:016X} base=0x{base:016X} rva=0x{rva:X}",
                    ctx.rip
                );
            } else if let Some(host_rva) = super::compute_host_rva(rip, host_base, host_size) {
                let _ = write!(
                    cursor,
                    "[nyxia-veh] host/external fault {name} (0x{code:08X}) rip=0x{:016X} host_base=0x{host_base:016X} host_rva=0x{host_rva:X}",
                    ctx.rip
                );
            } else {
                let _ = write!(
                    cursor,
                    "[nyxia-veh] host/external fault {name} (0x{code:08X}) rip=0x{:016X}",
                    ctx.rip
                );
            }
            let _ = write!(cursor, " tid={tid}");
            if code == EXCEPTION_ACCESS_VIOLATION && num_params >= 2 {
                let op = match record.exception_information[0] {
                    0 => "read",
                    1 => "write",
                    8 => "exec",
                    _ => "unknown",
                };
                let fault_addr = record.exception_information[1];
                let _ = write!(cursor, " av={op} fault_addr=0x{fault_addr:016X}");
            } else if num_params >= 1 {
                let _ = write!(cursor, " info0=0x{:X}", record.exception_information[0]);
            }
            let _ = writeln!(cursor);
            let _ = writeln!(
                cursor,
                "  rax=0x{:016X} rbx=0x{:016X} rcx=0x{:016X} rdx=0x{:016X} rsi=0x{:016X} rdi=0x{:016X}",
                ctx.rax, ctx.rbx, ctx.rcx, ctx.rdx, ctx.rsi, ctx.rdi
            );
            let _ = writeln!(
                cursor,
                "  rbp=0x{:016X} rsp=0x{:016X} r8=0x{:016X} r9=0x{:016X} r10=0x{:016X} r11=0x{:016X}",
                ctx.rbp, ctx.rsp, ctx.r8, ctx.r9, ctx.r10, ctx.r11
            );
            let _ = writeln!(
                cursor,
                "  r12=0x{:016X} r13=0x{:016X} r14=0x{:016X} r15=0x{:016X}",
                ctx.r12, ctx.r13, ctx.r14, ctx.r15
            );
            let host_slot0 = VEH_HOST_TLS_SLOT0.load(Ordering::Acquire);
            let guest_block = VEH_GUEST_TLS_BLOCK.load(Ordering::Acquire);
            if host_slot0 != 0 || guest_block != 0 {
                let guest_idx = VEH_GUEST_TLS_INDEX.load(Ordering::Acquire);
                let _ = writeln!(
                    cursor,
                    "  tls host_slot0=0x{host_slot0:016X} guest_idx={guest_idx} guest_block=0x{guest_block:016X}"
                );
            }
            cursor.position() as usize
        };

        // Flush header + GPRs immediately before querying MBI or scanning the stack so telemetry
        // is preserved even if subsequent inspection faults.
        // SAFETY: `header_buf[..header_len]` is valid formatted output on the stack.
        unsafe { write_stderr(&header_buf[..header_len]) };

        let mut meta_buf = [0u8; super::veh_sibling::MBI_META_BUF_LEN];
        if code == EXCEPTION_ACCESS_VIOLATION
            && num_params >= 2
            && let Some(mbi) = query_mbi(record.exception_information[1])
        {
            let len = super::veh_sibling::format_fault_mbi(&mbi, &mut meta_buf);
            // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
            unsafe { write_stderr(&meta_buf[..len]) };
        }
        if module_base.is_none() {
            if let Some(mbi) = query_mbi(rip) {
                let len = super::veh_sibling::format_rip_mbi(rip, &mbi, &mut meta_buf);
                // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                unsafe { write_stderr(&meta_buf[..len]) };
            }
            if code != EXCEPTION_STACK_OVERFLOW {
                // SAFETY: `try_read_u64_safe` validates the 8-byte read with `VirtualQuery`.
                if let Some(ret0) = unsafe { try_read_u64_safe(ctx.rsp as usize) }
                    && lookup_module_base_for_pc(ret0 as usize).is_none()
                    && super::compute_host_rva(ret0 as usize, host_base, host_size).is_none()
                {
                    let ret0_mbi = query_mbi(ret0 as usize);
                    let len =
                        super::veh_sibling::format_ret0_mbi(ret0, ret0_mbi.as_ref(), &mut meta_buf);
                    // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                    unsafe { write_stderr(&meta_buf[..len]) };
                }
            }
        }

        // Skip stack scan on stack overflow to avoid a secondary guard hit.
        if code == EXCEPTION_STACK_OVERFLOW {
            return EXCEPTION_CONTINUE_SEARCH;
        }

        // SAFETY: Stack scan validates every qword address via `VirtualQuery` before reading.
        unsafe { emit_stack_scan(ctx.rsp as usize) };
        if module_base.is_some() && super::veh_sibling::try_claim_dump() {
            // SAFETY: Bounded to `MAX_SIBLING_DUMPS` dumps per session, skips the faulting thread,
            // resumes each sibling before resolving spans or writing stderr, and uses stack buffers only.
            unsafe { emit_sibling_thread_snapshots() };
        }

        EXCEPTION_CONTINUE_SEARCH
    }

    pub(in crate::boot_cli) fn snapshot_host_image_bounds() -> (usize, usize) {
        // SAFETY: `GetModuleHandleW(null)` returns the current executable's HMODULE (image base).
        let base = unsafe { GetModuleHandleW(std::ptr::null()) as usize };
        let size_of_image = (|| -> Option<usize> {
            if base == 0 || !is_readable_range(base, 0x40) {
                return None;
            }
            // SAFETY: `is_readable_range` confirmed `[base, base + 0x40)` is readable.
            let mz = unsafe { std::ptr::read_unaligned(base as *const u16) };
            if mz != 0x5A4D {
                return None;
            }
            // SAFETY: `e_lfanew` is at offset `0x3C` within the validated 0x40-byte DOS header.
            let e_lfanew =
                unsafe { std::ptr::read_unaligned((base + 0x3C) as *const u32) } as usize;
            let pe_header = base.checked_add(e_lfanew)?;
            if !is_readable_range(pe_header, 0x58) {
                return None;
            }
            // SAFETY: `is_readable_range` confirmed `[pe_header, pe_header + 0x58)` is readable.
            let pe_sig = unsafe { std::ptr::read_unaligned(pe_header as *const u32) };
            if pe_sig != 0x0000_4550 {
                return None;
            }
            // SAFETY: Optional header magic is at `pe_header + 0x18`, within the 0x58-byte range.
            let opt_magic = unsafe { std::ptr::read_unaligned((pe_header + 0x18) as *const u16) };
            if opt_magic != 0x020B {
                return None;
            }
            // SAFETY: `SizeOfImage` is at `pe_header + 0x50`, within the 0x58-byte range.
            let size =
                unsafe { std::ptr::read_unaligned((pe_header + 0x50) as *const u32) } as usize;
            (size != 0).then_some(size)
        })()
        .unwrap_or(0);

        let stored_base = if size_of_image != 0 { base } else { 0 };
        VEH_HOST_IMAGE_BASE.store(stored_base, Ordering::Release);
        VEH_HOST_IMAGE_SIZE.store(size_of_image, Ordering::Release);
        (stored_base, size_of_image)
    }

    pub(crate) struct DiagnosticVehGuard {
        handle: *mut c_void,
    }

    impl DiagnosticVehGuard {
        pub(crate) fn install() -> Self {
            reset_host_fault_log_count();
            let _ = snapshot_host_image_bounds();
            // SAFETY: `diagnostic_veh_handler` has `extern "system"` ABI and never unwinds.
            let handle = unsafe { AddVectoredExceptionHandler(1, diagnostic_veh_handler) };
            Self { handle }
        }

        /// Snapshot the active guest entry thread's host TLS slot 0 and guest static TLS block
        /// into lock-free atomics for zero-allocation VEH fault reporting.
        pub(crate) fn snapshot_thread_tls(entry_image: &LoadedImage) {
            let tls_table_raw: usize;
            // SAFETY: Reading the Win64 TEB `ThreadLocalStoragePointer` (`gs:[0x58]`) is valid on x86_64 Windows.
            unsafe {
                std::arch::asm!(
                    "mov {}, gs:[0x58]",
                    out(reg) tls_table_raw,
                    options(nostack, readonly, preserves_flags)
                );
            }
            let tls_table_ptr = tls_table_raw as *const usize;
            let host_slot0 = if !tls_table_ptr.is_null()
                && is_readable_range(tls_table_ptr as usize, size_of::<usize>())
            {
                // SAFETY: `is_readable_range` confirmed `[tls_table_ptr, tls_table_ptr + 8)` is readable.
                unsafe { std::ptr::read_unaligned(tls_table_ptr) }
            } else {
                0
            };
            VEH_HOST_TLS_SLOT0.store(host_slot0, Ordering::Release);

            if let Some(tpl) = entry_image.static_tls_template() {
                let idx_addr = entry_image.base().saturating_add(tpl.address_of_index_rva);
                if is_readable_range(idx_addr, size_of::<u32>()) {
                    // SAFETY: `is_readable_range` confirmed `[idx_addr, idx_addr + 4)` is readable.
                    let idx = unsafe { std::ptr::read_unaligned(idx_addr as *const u32) };
                    VEH_GUEST_TLS_INDEX.store(idx, Ordering::Release);
                    let guest_block = if !tls_table_ptr.is_null() {
                        (idx as usize)
                            .checked_mul(size_of::<usize>())
                            .and_then(|off| (tls_table_ptr as usize).checked_add(off))
                            .filter(|&slot_addr| is_readable_range(slot_addr, size_of::<usize>()))
                            .map_or(0, |slot_addr| {
                                // SAFETY: `is_readable_range` confirmed `[slot_addr, slot_addr + 8)` is readable.
                                unsafe { std::ptr::read_unaligned(slot_addr as *const usize) }
                            })
                    } else {
                        0
                    };
                    VEH_GUEST_TLS_BLOCK.store(guest_block, Ordering::Release);
                } else {
                    VEH_GUEST_TLS_INDEX.store(0, Ordering::Release);
                    VEH_GUEST_TLS_BLOCK.store(0, Ordering::Release);
                }
            } else {
                VEH_GUEST_TLS_INDEX.store(0, Ordering::Release);
                VEH_GUEST_TLS_BLOCK.store(0, Ordering::Release);
            }
        }
    }

    impl Drop for DiagnosticVehGuard {
        fn drop(&mut self) {
            VEH_HOST_TLS_SLOT0.store(0, Ordering::Release);
            VEH_GUEST_TLS_BLOCK.store(0, Ordering::Release);
            VEH_GUEST_TLS_INDEX.store(0, Ordering::Release);
            super::veh_sibling::reset_dump_guard();
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `AddVectoredExceptionHandler`.
                unsafe {
                    let _ = RemoveVectoredExceptionHandler(self.handle);
                }
            }
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) use veh::{DiagnosticVehGuard, snapshot_fault_counts};
