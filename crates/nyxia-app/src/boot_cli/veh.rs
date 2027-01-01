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
    pub(in crate::boot_cli) const RIP_OPCODE_MAX_BYTES: usize = 16;
    pub(in crate::boot_cli) const REG_DUMP_MAX_BYTES: usize = 64;
    pub(in crate::boot_cli) const FAULT_CONTEXT_BUF_LEN: usize = 160;
    pub(in crate::boot_cli) const MAX_VEH_ACTIVE_TIDS: usize = 16;

    /// Outcome of attempting to enter [`VehActiveTidTable`] for the current thread ID.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::boot_cli) enum VehReentrancyOutcome {
        /// First entry on this thread; holds `slot` and releases it on drop.
        Entered { slot: usize },
        /// Current thread is already inside `diagnostic_veh_handler` (recursive fault, e.g. from
        /// a concurrent unmap TOCTOU during VEH memory inspection).
        Reentrant,
        /// All [`MAX_VEH_ACTIVE_TIDS`] slots are simultaneously occupied by other faulting threads;
        /// fail closed by skipping speculative memory reads on this invocation.
        TableFull,
    }

    /// Fixed-size, lock-free active-TID table detecting per-thread reentrancy inside
    /// `diagnostic_veh_handler` with zero heap allocations and zero locks.
    pub(in crate::boot_cli) struct VehActiveTidTable {
        slots: [AtomicU32; MAX_VEH_ACTIVE_TIDS],
    }

    impl VehActiveTidTable {
        pub(in crate::boot_cli) const fn new() -> Self {
            Self {
                slots: [const { AtomicU32::new(0) }; MAX_VEH_ACTIVE_TIDS],
            }
        }

        pub(in crate::boot_cli) fn enter(&self, tid: u32) -> VehReentrancyOutcome {
            if tid == 0 {
                return VehReentrancyOutcome::TableFull;
            }
            for slot in &self.slots {
                if slot.load(Ordering::Acquire) == tid {
                    return VehReentrancyOutcome::Reentrant;
                }
            }
            for (idx, slot) in self.slots.iter().enumerate() {
                match slot.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return VehReentrancyOutcome::Entered { slot: idx },
                    Err(cur) if cur == tid => return VehReentrancyOutcome::Reentrant,
                    Err(_) => {}
                }
            }
            VehReentrancyOutcome::TableFull
        }

        pub(in crate::boot_cli) fn leave(&self, slot: usize) {
            if let Some(cell) = self.slots.get(slot) {
                cell.store(0, Ordering::Release);
            }
        }
    }

    /// Stack RAII guard paired with [`VehActiveTidTable`] so active-TID slots are always released
    /// on every return path from `diagnostic_veh_handler`.
    pub(in crate::boot_cli) struct VehReentrancyGuard<'a> {
        table: &'a VehActiveTidTable,
        outcome: VehReentrancyOutcome,
    }

    impl<'a> VehReentrancyGuard<'a> {
        pub(in crate::boot_cli) fn enter(table: &'a VehActiveTidTable, tid: u32) -> Self {
            let outcome = table.enter(tid);
            Self { table, outcome }
        }

        #[inline]
        pub(in crate::boot_cli) const fn is_reentrant(&self) -> bool {
            matches!(self.outcome, VehReentrancyOutcome::Reentrant)
        }

        #[inline]
        pub(in crate::boot_cli) const fn allows_mem_reads(&self) -> bool {
            matches!(self.outcome, VehReentrancyOutcome::Entered { .. })
        }
    }

    impl Drop for VehReentrancyGuard<'_> {
        fn drop(&mut self) {
            if let VehReentrancyOutcome::Entered { slot } = self.outcome {
                self.table.leave(slot);
            }
        }
    }

    pub(in crate::boot_cli) const MEM_COMMIT_FLAG: u32 = 0x1000;
    pub(in crate::boot_cli) const PAGE_READONLY_FLAG: u32 = 0x02;
    pub(in crate::boot_cli) const PAGE_READWRITE_FLAG: u32 = 0x04;
    pub(in crate::boot_cli) const PAGE_WRITECOPY_FLAG: u32 = 0x08;
    pub(in crate::boot_cli) const PAGE_EXECUTE_READ_FLAG: u32 = 0x20;
    pub(in crate::boot_cli) const PAGE_EXECUTE_READWRITE_FLAG: u32 = 0x40;
    pub(in crate::boot_cli) const PAGE_EXECUTE_WRITECOPY_FLAG: u32 = 0x80;
    pub(in crate::boot_cli) const PAGE_GUARD_FLAG: u32 = 0x100;
    pub(in crate::boot_cli) const READABLE_PROTECT_FLAGS: u32 = PAGE_READONLY_FLAG
        | PAGE_READWRITE_FLAG
        | PAGE_WRITECOPY_FLAG
        | PAGE_EXECUTE_READ_FLAG
        | PAGE_EXECUTE_READWRITE_FLAG
        | PAGE_EXECUTE_WRITECOPY_FLAG;

    /// Compute monotonic elapsed milliseconds from a baseline tick (`0` if unset).
    #[cfg(test)]
    #[inline]
    pub(in crate::boot_cli) const fn elapsed_ms_since(start_ms: u64, now_ms: u64) -> u64 {
        if start_ms == 0 {
            0
        } else {
            now_ms.saturating_sub(start_ms)
        }
    }

    /// Return whether `va` is a canonical x86-64 virtual address (48-bit sign-extended).
    #[inline]
    pub(in crate::boot_cli) const fn is_canonical_va(va: u64) -> bool {
        va <= 0x0000_7FFF_FFFF_FFFF || va >= 0xFFFF_8000_0000_0000
    }

    /// Return whether `va` is a canonical user-mode address above the 64 KiB null guard page.
    #[inline]
    pub(in crate::boot_cli) const fn is_canonical_user_va(va: u64) -> bool {
        va >= 0x0001_0000 && va <= 0x0000_7FFF_FFFF_FFFF
    }

    /// Return whether a [`MbiSummary`] describes committed, readable, non-guard memory.
    #[inline]
    pub(in crate::boot_cli) const fn is_mbi_readable(mbi: &MbiSummary) -> bool {
        mbi.state == MEM_COMMIT_FLAG
            && (mbi.protect & PAGE_GUARD_FLAG) == 0
            && (mbi.protect & READABLE_PROTECT_FLAGS) != 0
    }

    /// Return the number of contiguous bytes starting at `addr` (up to `max_len`) that are
    /// guaranteed readable inside the single committed, readable, non-guard `mbi` region and
    /// bounded to the current 4 KiB page so VEH reads can never cross into an unverified page.
    #[inline]
    pub(in crate::boot_cli) const fn safe_readable_len_in_page(
        addr: usize,
        max_len: usize,
        mbi: &MbiSummary,
    ) -> usize {
        if addr == 0 || max_len == 0 || !is_mbi_readable(mbi) {
            return 0;
        }
        let region_end = mbi.base.saturating_add(mbi.size);
        if addr < mbi.base || addr >= region_end {
            return 0;
        }
        let region_rem = region_end - addr;
        let page_rem = 0x1000usize - (addr & 0xFFF);
        let bound = if region_rem < page_rem {
            region_rem
        } else {
            page_rem
        };
        if bound < max_len { bound } else { max_len }
    }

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

    /// Format the guest fault context line without heap allocation. No thread name is printed
    /// because nothing gives guest threads one.
    pub(in crate::boot_cli) fn format_fault_context(
        tid: u32,
        guest_thread: u64,
        ms_since_present: Option<u64>,
        buf: &mut [u8],
    ) -> usize {
        let mut cursor = Cursor::new(buf);
        let _ = write!(
            cursor,
            "[nyxia-veh]   context tid={tid} guest_thread={guest_thread} ms_since_present="
        );
        let _ = match ms_since_present {
            Some(ms) => writeln!(cursor, "{ms}"),
            None => writeln!(cursor, "none"),
        };
        cursor.position() as usize
    }

    /// Format up to [`RIP_OPCODE_MAX_BYTES`] instruction bytes at `rip` without heap allocation.
    pub(in crate::boot_cli) fn format_rip_bytes(bytes: &[u8], buf: &mut [u8]) -> usize {
        let mut cursor = Cursor::new(buf);
        let _ = write!(cursor, "  rip_bytes=");
        if bytes.is_empty() {
            let _ = writeln!(cursor, "<unreadable>");
            return cursor.position() as usize;
        }
        for &b in bytes.iter().take(RIP_OPCODE_MAX_BYTES) {
            let _ = write!(cursor, "{b:02x}");
        }
        let _ = writeln!(cursor);
        cursor.position() as usize
    }

    /// Format a labeled register MBI line into a caller-provided stack buffer without heap allocation.
    pub(in crate::boot_cli) fn format_reg_mbi(
        label: &str,
        reg_val: u64,
        mbi: &MbiSummary,
        buf: &mut [u8],
    ) -> usize {
        let mut cursor = Cursor::new(buf);
        let _ = writeln!(
            cursor,
            "  {label}_mbi addr=0x{reg_val:016X} base=0x{:016X} alloc=0x{:016X} size=0x{:X} state=0x{:X} prot=0x{:X} type=0x{:X}",
            mbi.base, mbi.alloc_base, mbi.size, mbi.state, mbi.protect, mbi.mem_type
        );
        cursor.position() as usize
    }

    /// Format up to [`REG_DUMP_MAX_BYTES`] bytes around a register pointer (as little-endian
    /// `u64` qwords plus any trailing sub-qword hex bytes) into a caller-provided stack buffer.
    pub(in crate::boot_cli) fn format_reg_mem_dump(
        label: &str,
        base_addr: u64,
        bytes: &[u8],
        buf: &mut [u8],
    ) -> usize {
        if bytes.is_empty() {
            return 0;
        }
        let capped = &bytes[..bytes.len().min(REG_DUMP_MAX_BYTES)];
        let mut cursor = Cursor::new(buf);
        let _ = write!(
            cursor,
            "  {label}_mem[0x{base_addr:016X}..+0x{:X}] qwords=[",
            capped.len()
        );
        let full_qwords = capped.len() / 8;
        for i in 0..full_qwords {
            if i > 0 {
                let _ = write!(cursor, ", ");
            }
            let off = i * 8;
            let q = u64::from_le_bytes([
                capped[off],
                capped[off + 1],
                capped[off + 2],
                capped[off + 3],
                capped[off + 4],
                capped[off + 5],
                capped[off + 6],
                capped[off + 7],
            ]);
            let _ = write!(cursor, "0x{q:016X}");
        }
        let _ = write!(cursor, "]");
        let tail = &capped[full_qwords * 8..];
        if !tail.is_empty() {
            let _ = write!(cursor, " tail=");
            for &b in tail {
                let _ = write!(cursor, "{b:02x}");
            }
        }
        let _ = writeln!(cursor);
        cursor.position() as usize
    }

    /// Format shadow-arena VA membership (`shadow_va=yes|no|contended`) into a caller-provided
    /// stack cursor with zero heap allocations.
    pub(in crate::boot_cli) fn write_shadow_va_status<W: std::io::Write>(
        cursor: &mut W,
        label: &str,
        va: u64,
        probe: impl Fn(u64) -> Option<bool>,
    ) {
        let status = match probe(va) {
            Some(true) => "yes",
            Some(false) => "no",
            None => "contended",
        };
        let _ = writeln!(
            cursor,
            "  {label}_shadow_va addr=0x{va:016X} shadow_va={status}"
        );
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

    use nyxia_hle::seh::lookup_module_base_for_pc_for_exception;
    use nyxia_hle::{LoadedImage, diag_elapsed_ms, init_diag_clock, lookup_module_base_for_pc};

    static VEH_ACTIVE_TIDS: super::veh_sibling::VehActiveTidTable =
        super::veh_sibling::VehActiveTidTable::new();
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

    /// Best-effort read of up to `out.len()` bytes starting at `addr`, checking every touched
    /// 4 KiB page via `VirtualQuery` (`MEM_COMMIT`, readable protection, non-guard) before copying.
    ///
    /// Residual TOCTOU note: because guest threads are not suspended during `VirtualQuery` +
    /// `copy_nonoverlapping`, a concurrent thread could unmap or decommit a page in between and
    /// fault the read; `VEH_ACTIVE_TIDS` detects per-thread reentrancy immediately and suppresses
    /// memory inspection so a concurrent unmap can never cascade recursively.
    unsafe fn try_read_bytes_safe(addr: usize, out: &mut [u8]) -> usize {
        let mut copied = 0usize;
        while copied < out.len() {
            let Some(cur) = addr.checked_add(copied) else {
                break;
            };
            let Some(mbi) = query_mbi(cur) else {
                break;
            };
            let take = super::veh_sibling::safe_readable_len_in_page(cur, out.len() - copied, &mbi);
            if take == 0 {
                break;
            }
            // SAFETY: `safe_readable_len_in_page` confirmed `[cur, cur + take)` lies inside a
            // single committed, readable, non-guard page of `mbi`.
            unsafe {
                std::ptr::copy_nonoverlapping(cur as *const u8, out.as_mut_ptr().add(copied), take);
            }
            copied += take;
        }
        copied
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
    unsafe fn emit_stack_scan(rsp: usize, module_at: fn(usize) -> Option<usize>) {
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
            module_at,
        );
        // SAFETY: `scan_buf[..len]` is valid formatted output on the stack.
        unsafe { write_stderr(&scan_buf[..len]) };
    }

    #[inline(never)]
    unsafe fn emit_sibling_thread_snapshots(module_at: fn(usize) -> Option<usize>) {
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
                    && let Some(snapshot) =
                        build_snapshot(tid, rip, &raw_stack[..qwords_read], module_at)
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
        // SAFETY: `record_ptr` was verified non-null above.
        if fault_name(unsafe { (*record_ptr).exception_code }).is_none() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // A write to a page protected to learn of writes is no fault of anyone's: the handler
        // of `nyxia_os::write_track` lets it through.
        // SAFETY: as above.
        let record = unsafe { &*record_ptr };
        if record.number_parameters >= 2
            && record.exception_information[0] == 1
            && nyxia_os::write_track::tracked_until(record.exception_information[1]).is_some()
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // Windows may call this with the guest's TLS table installed, where a thread local of
        // ours would read and write the title's. The guard installs the host's until the
        // handler returns. It takes no lock and allocates nothing. On a thread without a swap
        // frame it can switch nothing and only says whether the host's table can be taken to be
        // installed, which it can once the slot 0 bridge is up.
        let host_tls = nyxia_hle::tls_bridge::HostTlsEntryGuard::enter_for_host();
        // SAFETY: the same pointers that Windows passed to this handler.
        unsafe { report_fault(exception_info, host_tls.host_tls_usable()) }
    }

    /// The report of [`diagnostic_veh_handler`]. With `host_tls_usable` false the guest's TLS
    /// table may still be installed, and nothing that needs a thread local is done.
    ///
    /// # Safety
    ///
    /// `exception_info` points to the `EXCEPTION_POINTERS` of a fault, with both members set.
    unsafe fn report_fault(exception_info: *mut ExceptionPointers, host_tls_usable: bool) -> i32 {
        // SAFETY: the caller passes valid pointers.
        let (record, ctx) = unsafe {
            (
                &*(*exception_info).exception_record,
                &*(*exception_info).context_record,
            )
        };
        let code = record.exception_code;
        let Some(name) = fault_name(code) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        // The full lookup falls back to a lock, and std locks use a thread local.
        let module_at: fn(usize) -> Option<usize> = if host_tls_usable {
            lookup_module_base_for_pc
        } else {
            lookup_module_base_for_pc_for_exception
        };
        let rip = ctx.rip as usize;
        let module_base = module_at(rip);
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
        // SAFETY: `GetCurrentThreadId` is always safe and lock-free; `diag_elapsed_ms` uses
        // lock-free `GetTickCount64` + `AtomicU64` shared with XMem and `worker_fault_recovery`.
        let tid = unsafe { GetCurrentThreadId() };
        let t_ms = diag_elapsed_ms();
        let reentrancy = super::veh_sibling::VehReentrancyGuard::enter(&VEH_ACTIVE_TIDS, tid);
        if reentrancy.is_reentrant() {
            let mut re_buf = [0u8; 160];
            let len = {
                let mut cursor = Cursor::new(&mut re_buf[..]);
                let _ = writeln!(
                    cursor,
                    "[nyxia-veh] reentrant fault (0x{code:08X}) tid={tid} t_ms={t_ms} rip=0x{:016X} - skipping memory inspection",
                    ctx.rip
                );
                cursor.position() as usize
            };
            // SAFETY: `re_buf[..len]` is valid formatted output on the stack.
            unsafe { write_stderr(&re_buf[..len]) };
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let allow_mem_reads = reentrancy.allows_mem_reads();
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
            let _ = write!(cursor, " tid={tid} t_ms={t_ms}");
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

        if module_base.is_some() {
            // Both reads are lock-free and allocation-free. `guest_thread` is the id that
            // `worker_fault_recovery` prints.
            let mut context_buf = [0u8; super::veh_sibling::FAULT_CONTEXT_BUF_LEN];
            let len = super::veh_sibling::format_fault_context(
                tid,
                // A thread local.
                if host_tls_usable {
                    nyxia_os::current_thread_id()
                } else {
                    0
                },
                nyxia_d3d12::trace::ms_since_last_present(),
                &mut context_buf,
            );
            // SAFETY: `context_buf[..len]` is valid formatted output on the stack.
            unsafe { write_stderr(&context_buf[..len]) };
        }

        let mut meta_buf = [0u8; super::veh_sibling::MBI_META_BUF_LEN];
        if code == EXCEPTION_ACCESS_VIOLATION
            && num_params >= 2
            && let Some(mbi) = query_mbi(record.exception_information[1])
        {
            let len = super::veh_sibling::format_fault_mbi(&mbi, &mut meta_buf);
            // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
            unsafe { write_stderr(&meta_buf[..len]) };
        }
        if module_base.is_some() && code == EXCEPTION_ACCESS_VIOLATION {
            if allow_mem_reads {
                let mut rip_bytes = [0u8; super::veh_sibling::RIP_OPCODE_MAX_BYTES];
                // SAFETY: `try_read_bytes_safe` validates each 4 KiB page via `VirtualQuery`, and
                // `VEH_ACTIVE_TIDS` guards against recursive faults on a concurrent unmap TOCTOU.
                let rip_read = unsafe { try_read_bytes_safe(rip, &mut rip_bytes) };
                let len =
                    super::veh_sibling::format_rip_bytes(&rip_bytes[..rip_read], &mut meta_buf);
                // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                unsafe { write_stderr(&meta_buf[..len]) };
            }

            if ctx.rax != 0
                && super::veh_sibling::is_canonical_va(ctx.rax)
                && let Some(mbi) = query_mbi(ctx.rax as usize)
            {
                let len = super::veh_sibling::format_reg_mbi("rax", ctx.rax, &mbi, &mut meta_buf);
                // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                unsafe { write_stderr(&meta_buf[..len]) };
            }
            if ctx.rcx != 0
                && super::veh_sibling::is_canonical_va(ctx.rcx)
                && let Some(mbi) = query_mbi(ctx.rcx as usize)
            {
                let len = super::veh_sibling::format_reg_mbi("rcx", ctx.rcx, &mbi, &mut meta_buf);
                // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                unsafe { write_stderr(&meta_buf[..len]) };
            }

            // The query takes std locks.
            let shadow_len = if !host_tls_usable {
                0
            } else {
                let mut cursor = Cursor::new(&mut meta_buf[..]);
                if num_params >= 2 {
                    super::veh_sibling::write_shadow_va_status(
                        &mut cursor,
                        "fault",
                        record.exception_information[1] as u64,
                        nyxia_d3d12::try_query_shadowed_guest_va,
                    );
                }
                if ctx.rax != 0 && super::veh_sibling::is_canonical_va(ctx.rax) {
                    super::veh_sibling::write_shadow_va_status(
                        &mut cursor,
                        "rax",
                        ctx.rax,
                        nyxia_d3d12::try_query_shadowed_guest_va,
                    );
                }
                if ctx.rcx != 0 && super::veh_sibling::is_canonical_va(ctx.rcx) {
                    super::veh_sibling::write_shadow_va_status(
                        &mut cursor,
                        "rcx",
                        ctx.rcx,
                        nyxia_d3d12::try_query_shadowed_guest_va,
                    );
                }
                cursor.position() as usize
            };
            // SAFETY: `meta_buf[..shadow_len]` is valid formatted output on the stack.
            unsafe { write_stderr(&meta_buf[..shadow_len]) };

            if allow_mem_reads {
                let mut dump_buf = [0u8; super::veh_sibling::REG_DUMP_MAX_BYTES];
                let reg_candidates = [
                    ("rax", ctx.rax, true),
                    ("rcx", ctx.rcx, ctx.rcx != ctx.rax),
                    ("rdx", ctx.rdx, ctx.rdx != ctx.rax && ctx.rdx != ctx.rcx),
                ];
                for (label, val, distinct) in reg_candidates {
                    if !distinct || !super::veh_sibling::is_canonical_user_va(val) {
                        continue;
                    }
                    // SAFETY: `try_read_bytes_safe` checks each 4 KiB page via `VirtualQuery`, and
                    // `VEH_ACTIVE_TIDS` guards against recursive faults on a concurrent unmap TOCTOU.
                    let n = unsafe { try_read_bytes_safe(val as usize, &mut dump_buf) };
                    if n > 0 {
                        let len = super::veh_sibling::format_reg_mem_dump(
                            label,
                            val,
                            &dump_buf[..n],
                            &mut meta_buf,
                        );
                        // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                        unsafe { write_stderr(&meta_buf[..len]) };
                    }
                }
            }
        }
        if module_base.is_none() {
            if let Some(mbi) = query_mbi(rip) {
                let len = super::veh_sibling::format_rip_mbi(rip, &mbi, &mut meta_buf);
                // SAFETY: `meta_buf[..len]` is valid formatted output on the stack.
                unsafe { write_stderr(&meta_buf[..len]) };
            }
            if code != EXCEPTION_STACK_OVERFLOW && allow_mem_reads {
                // SAFETY: `try_read_u64_safe` validates the 8-byte read with `VirtualQuery`.
                if let Some(ret0) = unsafe { try_read_u64_safe(ctx.rsp as usize) }
                    && module_at(ret0 as usize).is_none()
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

        if allow_mem_reads {
            // SAFETY: Stack scan validates every qword address via `VirtualQuery` before reading.
            unsafe { emit_stack_scan(ctx.rsp as usize, module_at) };
        }
        if module_base.is_some() && super::veh_sibling::try_claim_dump() {
            // SAFETY: Bounded to `MAX_SIBLING_DUMPS` dumps per session, skips the faulting thread,
            // resumes each sibling before resolving spans or writing stderr, and uses stack buffers only.
            unsafe { emit_sibling_thread_snapshots(module_at) };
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
            init_diag_clock();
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

    #[cfg(test)]
    mod host_tls_tests {
        use super::*;
        use nyxia_hle::tls_bridge::call_guest;
        use nyxia_hle::{GuestStaticTlsGuard, StaticTlsTemplate};

        /// Far more than the static TLS of this program.
        const BLOCK_BYTES: usize = 1 << 20;

        /// The block that static TLS index 0 resolves to on this thread right now.
        fn tls_block_0() -> *const u8 {
            let block: *const u8;
            // SAFETY: `gs:[0x58]` points at the thread's TLS table, which has a slot 0.
            unsafe {
                core::arch::asm!(
                    "mov {block}, gs:[0x58]",
                    "mov {block}, [{block}]",
                    block = out(reg) block,
                    options(nostack, readonly, preserves_flags),
                );
            }
            block
        }

        #[test]
        fn a_fault_under_the_guest_table_leaves_the_title_tls_alone() {
            unsafe extern "C" {
                static _tls_index: u32;
            }
            // SAFETY: written by the loader before any code of this program ran.
            assert_eq!(unsafe { _tls_index }, 0);
            // A zeroed block in slot 0 stands in for the title's: a thread local of ours
            // used while this table is installed starts itself up inside it.
            let title_tls = StaticTlsTemplate {
                raw_data: Vec::new(),
                size_of_zero_fill: BLOCK_BYTES,
                alignment: 16,
                address_of_index_rva: 0,
            };
            let _tls = GuestStaticTlsGuard::enter(&[(0, title_tls)]).unwrap();
            let image = vec![0u8; 0x1000];
            let _span = nyxia_hle::seh::register_module_span(image.as_ptr() as usize, image.len());
            // SAFETY: both are plain data, for which zero is a valid value.
            let (mut record, mut context): (ExceptionRecord, Win64Context) =
                unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
            // A stack overflow takes no snapshots of the other test threads.
            record.exception_code = EXCEPTION_STACK_OVERFLOW;
            context.rip = image.as_ptr() as u64 + 0x10;
            let mut pointers = ExceptionPointers {
                exception_record: &raw mut record,
                context_record: &raw mut context,
            };
            let pointers = &raw mut pointers;

            // SAFETY: `pointers` and what it points to outlive the call.
            let (block, verdict) =
                call_guest(|| unsafe { (tls_block_0(), diagnostic_veh_handler(pointers)) });

            assert_eq!(verdict, EXCEPTION_CONTINUE_SEARCH);
            // SAFETY: the block lives as long as `_tls`.
            let bytes = unsafe { std::slice::from_raw_parts(block, BLOCK_BYTES) };
            assert_eq!(
                bytes.iter().position(|&byte| byte != 0),
                None,
                "a thread local of ours was used on the title's static TLS"
            );
        }

        #[test]
        fn a_report_without_host_tls_takes_no_lock() {
            let held = nyxia_hle::seh::hold_module_spans_for_test();
            let (done, finished) = std::sync::mpsc::channel();
            let reporter = std::thread::spawn(move || {
                // The faulting address is in no module, where the full lookup goes on to its
                // lock. A breakpoint outside the guest ends there, without taking a slot of
                // the host fault log, which another test counts.
                let code = [0u8; 16];
                // SAFETY: both are plain data, for which zero is a valid value.
                let (mut record, mut context): (ExceptionRecord, Win64Context) =
                    unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
                record.exception_code = EXCEPTION_BREAKPOINT;
                context.rip = code.as_ptr() as u64;
                let mut pointers = ExceptionPointers {
                    exception_record: &raw mut record,
                    context_record: &raw mut context,
                };
                // SAFETY: `pointers` and what it points to outlive the call.
                let verdict = unsafe { report_fault(&raw mut pointers, false) };
                done.send(verdict).unwrap();
            });

            let verdict = finished
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("the report waited for a lock");

            assert_eq!(verdict, EXCEPTION_CONTINUE_SEARCH);
            drop(held);
            reporter.join().unwrap();
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) use veh::{DiagnosticVehGuard, snapshot_fault_counts};

#[cfg(test)]
mod unit_tests {
    use std::io::Cursor;

    use super::veh_sibling::{
        MAX_VEH_ACTIVE_TIDS, MBI_META_BUF_LEN, MEM_COMMIT_FLAG, MbiSummary, PAGE_EXECUTE_READ_FLAG,
        PAGE_GUARD_FLAG, PAGE_READWRITE_FLAG, REG_DUMP_MAX_BYTES, RIP_OPCODE_MAX_BYTES,
        VehActiveTidTable, VehReentrancyGuard, VehReentrancyOutcome, elapsed_ms_since,
        format_reg_mbi, format_reg_mem_dump, format_rip_bytes, is_canonical_user_va,
        is_canonical_va, is_mbi_readable, safe_readable_len_in_page, write_shadow_va_status,
    };

    #[test]
    fn veh_active_tid_table_detects_reentrancy_releases_on_drop_and_fails_closed_when_full() {
        let table = VehActiveTidTable::new();
        assert_eq!(table.enter(0), VehReentrancyOutcome::TableFull);

        {
            let g1 = VehReentrancyGuard::enter(&table, 100);
            assert!(!g1.is_reentrant());
            assert!(g1.allows_mem_reads());

            // Same TID re-entering must be classified as Reentrant and suppress memory reads.
            let g_re = VehReentrancyGuard::enter(&table, 100);
            assert!(g_re.is_reentrant());
            assert!(!g_re.allows_mem_reads());
            drop(g_re);

            // Different TID enters a fresh slot cleanly.
            let g2 = VehReentrancyGuard::enter(&table, 200);
            assert!(!g2.is_reentrant());
            assert!(g2.allows_mem_reads());
        }

        // After guards drop, TID 100 can enter cleanly again.
        let g_after = VehReentrancyGuard::enter(&table, 100);
        assert!(!g_after.is_reentrant());
        assert!(g_after.allows_mem_reads());
        drop(g_after);

        // Filling all MAX_VEH_ACTIVE_TIDS slots causes a new TID to fail closed (`TableFull`).
        let mut guards = Vec::new();
        for tid in 1..=(MAX_VEH_ACTIVE_TIDS as u32) {
            let g = VehReentrancyGuard::enter(&table, tid);
            assert!(g.allows_mem_reads());
            guards.push(g);
        }
        let overflow = VehReentrancyGuard::enter(&table, 999);
        assert!(!overflow.is_reentrant());
        assert!(!overflow.allows_mem_reads());
        // Already-active TID is still recognized as Reentrant even when the table is full.
        let active_re = VehReentrancyGuard::enter(&table, 1);
        assert!(active_re.is_reentrant());
        assert!(!active_re.allows_mem_reads());
        drop(guards);
    }

    #[test]
    fn veh_elapsed_ms_handles_unset_normal_and_saturating() {
        assert_eq!(elapsed_ms_since(0, 5_000), 0);
        assert_eq!(elapsed_ms_since(1_000, 1_000), 0);
        assert_eq!(elapsed_ms_since(1_000, 3_456), 2_456);
        assert_eq!(elapsed_ms_since(5_000, 4_999), 0);
    }

    #[test]
    fn veh_canonical_address_predicates_filter_null_small_and_non_canonical() {
        assert!(is_canonical_va(0));
        assert!(is_canonical_va(0x0000_7FFF_FFFF_FFFF));
        assert!(is_canonical_va(0xFFFF_8000_0000_0000));
        assert!(!is_canonical_va(0x0000_8000_0000_0000));
        assert!(!is_canonical_va(0xDEAD_BEEF_DEAD_BEEF));

        assert!(!is_canonical_user_va(0));
        assert!(!is_canonical_user_va(0x0000_FFFF));
        assert!(is_canonical_user_va(0x0001_0000));
        assert!(is_canonical_user_va(0x0000_0200_1234_5678));
        assert!(is_canonical_user_va(0x0000_7FFF_FFFF_FFFF));
        assert!(!is_canonical_user_va(0x0000_8000_0000_0000));
        assert!(!is_canonical_user_va(0xFFFF_8000_0000_0000));
    }

    #[test]
    fn veh_safe_readable_len_enforces_commit_protect_guard_and_page_boundary() {
        let rw_mbi = MbiSummary {
            base: 0x1000_0000,
            alloc_base: 0x1000_0000,
            size: 0x2000,
            state: MEM_COMMIT_FLAG,
            protect: PAGE_READWRITE_FLAG,
            mem_type: 0x2_0000,
        };
        assert!(is_mbi_readable(&rw_mbi));
        assert_eq!(safe_readable_len_in_page(0x1000_0100, 16, &rw_mbi), 16);
        // 6 bytes before the 4 KiB page boundary -> clamped to 6 bytes.
        assert_eq!(safe_readable_len_in_page(0x1000_0FFA, 16, &rw_mbi), 6);
        // 4 bytes before region end -> clamped to 4 bytes.
        assert_eq!(safe_readable_len_in_page(0x1000_1FFC, 64, &rw_mbi), 4);
        // Out of region or zero address/len -> 0.
        assert_eq!(safe_readable_len_in_page(0x1000_2000, 16, &rw_mbi), 0);
        assert_eq!(safe_readable_len_in_page(0x0FFF_FFFF, 16, &rw_mbi), 0);
        assert_eq!(safe_readable_len_in_page(0, 16, &rw_mbi), 0);
        assert_eq!(safe_readable_len_in_page(0x1000_0000, 0, &rw_mbi), 0);

        // Guard page, NOACCESS, and MEM_RESERVE all fail closed to 0.
        let guard_mbi = MbiSummary {
            protect: PAGE_READWRITE_FLAG | PAGE_GUARD_FLAG,
            ..rw_mbi
        };
        assert!(!is_mbi_readable(&guard_mbi));
        assert_eq!(safe_readable_len_in_page(0x1000_0000, 16, &guard_mbi), 0);

        let noaccess_mbi = MbiSummary {
            protect: 0x01, // PAGE_NOACCESS
            ..rw_mbi
        };
        assert!(!is_mbi_readable(&noaccess_mbi));
        assert_eq!(safe_readable_len_in_page(0x1000_0000, 16, &noaccess_mbi), 0);

        let reserve_mbi = MbiSummary {
            state: 0x2000, // MEM_RESERVE
            ..rw_mbi
        };
        assert!(!is_mbi_readable(&reserve_mbi));
        assert_eq!(safe_readable_len_in_page(0x1000_0000, 16, &reserve_mbi), 0);

        // Executable+readable code page is readable.
        let rx_mbi = MbiSummary {
            protect: PAGE_EXECUTE_READ_FLAG,
            ..rw_mbi
        };
        assert!(is_mbi_readable(&rx_mbi));
        assert_eq!(safe_readable_len_in_page(0x1000_0000, 16, &rx_mbi), 16);
    }

    #[test]
    fn veh_rip_bytes_and_reg_dump_formatters_stay_stack_bounded() {
        let mut buf = [0u8; MBI_META_BUF_LEN];

        let len = format_rip_bytes(&[], &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "  rip_bytes=<unreadable>\n"
        );

        let opcodes = [
            0x48u8, 0x8B, 0x00, 0x48, 0x89, 0x44, 0x24, 0x20, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90,
            0x90, 0x90, 0xAA,
        ];
        assert_eq!(RIP_OPCODE_MAX_BYTES, 16);
        let len = format_rip_bytes(&opcodes, &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "  rip_bytes=488b004889442420c390909090909090\n"
        );

        let mbi = MbiSummary {
            base: 0x0000_0200_1000_0000,
            alloc_base: 0x0000_0200_0000_0000,
            size: 0x10_0000,
            state: MEM_COMMIT_FLAG,
            protect: PAGE_READWRITE_FLAG,
            mem_type: 0x2_0000,
        };
        let len = format_reg_mbi("rax", 0x0000_0200_1000_0040, &mbi, &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "  rax_mbi addr=0x0000020010000040 base=0x0000020010000000 alloc=0x0000020000000000 size=0x100000 state=0x1000 prot=0x4 type=0x20000\n"
        );

        // Empty dump writes nothing.
        assert_eq!(format_reg_mem_dump("rax", 0x2000_0000, &[], &mut buf), 0);

        // Partial 19-byte dump emits 2 LE qwords + 3-byte hex tail.
        let mut partial = [0u8; 19];
        partial[0..8].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        partial[8..16].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        partial[16..19].copy_from_slice(&[0xDE, 0xAD, 0xBE]);
        let len = format_reg_mem_dump("rcx", 0x0000_0200_1000_0FE0, &partial, &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "  rcx_mem[0x0000020010000FE0..+0x13] qwords=[0x0102030405060708, 0x1122334455667788] tail=deadbe\n"
        );

        // Full 64-byte worst-case dump fits cleanly in MBI_META_BUF_LEN without truncation.
        let full = [0xFFu8; REG_DUMP_MAX_BYTES];
        let len = format_reg_mem_dump("rax", u64::MAX, &full, &mut buf);
        assert!(len < buf.len());
        let text = std::str::from_utf8(&buf[..len]).unwrap();
        assert!(text.starts_with("  rax_mem[0xFFFFFFFFFFFFFFFF..+0x40] qwords=["));
        assert!(text.ends_with("]\n"));
        assert_eq!(text.matches("0xFFFFFFFFFFFFFFFF").count(), 9);
    }

    #[test]
    fn veh_write_shadow_va_status_formats_yes_no_and_contended() {
        let mut buf = [0u8; 256];
        let len = {
            let mut cursor = Cursor::new(&mut buf[..]);
            write_shadow_va_status(&mut cursor, "fault", 0x0000_0200_1000_0000, |_| Some(true));
            write_shadow_va_status(&mut cursor, "rax", 0x0000_0200_2000_0040, |_| Some(false));
            write_shadow_va_status(&mut cursor, "rcx", 0x0000_0200_3000_0080, |_| None);
            cursor.position() as usize
        };
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            concat!(
                "  fault_shadow_va addr=0x0000020010000000 shadow_va=yes\n",
                "  rax_shadow_va addr=0x0000020020000040 shadow_va=no\n",
                "  rcx_shadow_va addr=0x0000020030000080 shadow_va=contended\n",
            )
        );
    }
}
