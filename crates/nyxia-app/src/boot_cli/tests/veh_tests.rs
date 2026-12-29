#[cfg(target_arch = "x86_64")]
use super::TRACE_TEST_LOCK;
#[cfg(all(windows, target_arch = "x86_64"))]
use crate::boot_cli::veh::{DiagnosticVehGuard, veh};
use crate::boot_cli::veh::{compute_host_rva, veh_sibling};

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn veh_is_fatal_host_fault_filters_expected_codes() {
    assert!(veh::is_fatal_host_fault(0xC000_0005)); // EXCEPTION_ACCESS_VIOLATION
    assert!(veh::is_fatal_host_fault(0xC000_001D)); // EXCEPTION_ILLEGAL_INSTRUCTION
    assert!(veh::is_fatal_host_fault(0xC000_0094)); // EXCEPTION_INT_DIVIDE_BY_ZERO
    assert!(veh::is_fatal_host_fault(0xC000_0096)); // EXCEPTION_PRIV_INSTRUCTION
    assert!(veh::is_fatal_host_fault(0xC000_00FD)); // EXCEPTION_STACK_OVERFLOW

    assert!(!veh::is_fatal_host_fault(0x8000_0003)); // EXCEPTION_BREAKPOINT
    assert!(!veh::is_fatal_host_fault(0xE06D_7363)); // MSVC C++ EH exception
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn veh_host_fault_log_slot_caps_at_four_and_resets() {
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    veh::reset_host_fault_log_count();
    for i in 0..4 {
        assert!(
            veh::try_claim_host_fault_log_slot(),
            "slot {i} should succeed"
        );
    }
    assert!(
        !veh::try_claim_host_fault_log_slot(),
        "5th slot should be rejected"
    );
    assert!(
        !veh::try_claim_host_fault_log_slot(),
        "6th slot should remain rejected"
    );

    let _veh = DiagnosticVehGuard::install();
    for i in 0..4 {
        assert!(
            veh::try_claim_host_fault_log_slot(),
            "slot {i} should succeed after DiagnosticVehGuard::install() reset"
        );
    }
    assert!(
        !veh::try_claim_host_fault_log_slot(),
        "5th slot after reset should be rejected"
    );
}

#[test]
fn compute_host_rva_checks_bounds() {
    assert_eq!(
        compute_host_rva(0x1400_0123, 0x1400_0000, 0x1_0000),
        Some(0x123)
    );
    assert_eq!(
        compute_host_rva(0x1400_0000, 0x1400_0000, 0x1_0000),
        Some(0)
    );
    assert_eq!(compute_host_rva(0x1401_0000, 0x1400_0000, 0x1_0000), None);
    assert_eq!(compute_host_rva(0x13FF_FFFF, 0x1400_0000, 0x1_0000), None);
    assert_eq!(compute_host_rva(0x1400_0100, 0, 0x1_0000), None);
    assert_eq!(compute_host_rva(0x1400_0100, 0x1400_0000, 0), None);
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn veh_snapshot_host_image_bounds_is_non_zero() {
    let (base, size) = veh::snapshot_host_image_bounds();
    assert_ne!(base, 0, "host image base must be non-zero");
    assert_ne!(size, 0, "host image size must be non-zero");
    let fn_addr = veh_snapshot_host_image_bounds_is_non_zero as *const () as usize;
    assert!(
        compute_host_rva(fn_addr, base, size).is_some(),
        "test function address 0x{fn_addr:X} should fall inside host image [0x{base:X}, 0x{:X})",
        base.saturating_add(size)
    );
}

#[test]
fn veh_sibling_build_snapshot_filters_host_only_and_caps_frames() {
    let mod_a: (usize, usize) = (0x0001_0000_0000, 0x0002_0000);
    let mod_b: (usize, usize) = (0x0002_0000_0000, 0x0001_0000);
    let lookup = |addr: usize| -> Option<usize> {
        for (base, size) in [mod_a, mod_b] {
            if addr >= base && addr < base.saturating_add(size) {
                return Some(base);
            }
        }
        None
    };

    // Host-only RIP and host-only stack must be skipped.
    let host_stack = [0x7FF8_0000_1111u64, 0x7FF8_0000_2222, 0x0];
    assert!(veh_sibling::build_snapshot(10, 0x7FF8_0000_9999, &host_stack, lookup).is_none());

    // Guest RIP with empty/host-only stack is still retained.
    let guest_only =
        veh_sibling::build_snapshot(11, (mod_a.0 + 0x1234) as u64, &host_stack, lookup)
            .expect("guest RIP must be retained");
    assert_eq!(guest_only.tid, 11);
    assert_eq!(guest_only.rip_rva, Some(0x1234));
    assert_eq!(guest_only.frame_count, 0);

    // Host RIP with > MAX_SIBLING_FRAMES guest qwords keeps the first 6 hits across modules.
    let mixed_stack = [
        0x7FF8_1000_0000u64,
        (mod_a.0 + 0x0100) as u64,
        (mod_b.0 + 0x0200) as u64,
        0xDEAD_BEEF,
        (mod_a.0 + 0x0300) as u64,
        (mod_b.0 + 0x0400) as u64,
        (mod_a.0 + 0x0500) as u64,
        (mod_b.0 + 0x0600) as u64,
        (mod_a.0 + 0x0700) as u64,
    ];
    let capped = veh_sibling::build_snapshot(12, 0x7FF8_1234_5678, &mixed_stack, lookup)
        .expect("host RIP with guest frames must be retained");
    assert_eq!(capped.rip_rva, None);
    assert_eq!(capped.rip_host, 0x7FF8_1234_5678);
    assert_eq!(capped.frame_count, veh_sibling::MAX_SIBLING_FRAMES);
    assert_eq!(
        capped.frames,
        [0x0100, 0x0200, 0x0300, 0x0400, 0x0500, 0x0600]
    );

    // Guest qwords beyond SIBLING_STACK_SCAN_QWORDS (128) must not be scanned.
    let mut long_stack = vec![0x7FF8_0000_0001u64; veh_sibling::SIBLING_STACK_SCAN_QWORDS + 4];
    long_stack[veh_sibling::SIBLING_STACK_SCAN_QWORDS] = (mod_a.0 + 0x0800) as u64;
    assert!(veh_sibling::build_snapshot(13, 0x7FF8_0000_0002, &long_stack, lookup).is_none());
}

#[test]
fn veh_sibling_format_snapshot_matches_compact_format() {
    let mut buf = [0u8; veh_sibling::SIBLING_LINE_BUF_LEN];

    let guest = veh_sibling::SiblingThreadSnapshot {
        tid: 42,
        rip_host: 0x0001_0000_1234,
        rip_rva: Some(0x1234),
        frames: [0x2000, 0x3ABC, 0, 0, 0, 0],
        frame_count: 2,
    };
    let len = veh_sibling::format_snapshot(&guest, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "[nyxia-veh]   sibling tid=42 rip=rva=0x00001234 frames=[0x00002000, 0x00003ABC]\n"
    );

    let host = veh_sibling::SiblingThreadSnapshot {
        tid: 99,
        rip_host: 0x7FF8_0011_2233,
        rip_rva: None,
        frames: [0x0400, 0, 0, 0, 0, 0],
        frame_count: 1,
    };
    let len = veh_sibling::format_snapshot(&host, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "[nyxia-veh]   sibling tid=99 rip=host=0x7FF800112233 frames=[0x00000400]\n"
    );

    let no_frames = veh_sibling::SiblingThreadSnapshot {
        tid: 7,
        rip_host: 0x0001_0000_0010,
        rip_rva: Some(0x10),
        frames: [0; veh_sibling::MAX_SIBLING_FRAMES],
        frame_count: 0,
    };
    let len = veh_sibling::format_snapshot(&no_frames, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "[nyxia-veh]   sibling tid=7 rip=rva=0x00000010 frames=[]\n"
    );

    let worst_case = veh_sibling::SiblingThreadSnapshot {
        tid: u32::MAX,
        rip_host: u64::MAX,
        rip_rva: None,
        frames: [u32::MAX as u64; veh_sibling::MAX_SIBLING_FRAMES],
        frame_count: veh_sibling::MAX_SIBLING_FRAMES,
    };
    let len = veh_sibling::format_snapshot(&worst_case, &mut buf);
    assert!(
        len < buf.len(),
        "worst-case line must fit without truncation"
    );
    assert!(
        std::str::from_utf8(&buf[..len]).unwrap().ends_with("]\n"),
        "worst-case formatted line must not truncate"
    );
}

#[test]
fn veh_sibling_bounded_snapshot_counter_caps_at_limit() {
    let mut counter = veh_sibling::BoundedSnapshotCounter::new(veh_sibling::MAX_SIBLING_THREADS);
    for i in 0..veh_sibling::MAX_SIBLING_THREADS {
        assert!(counter.can_accept(), "slot {i} should be accepted");
        assert!(counter.record(), "record {i} should succeed");
    }
    assert!(!counter.can_accept(), "65th slot must be rejected");
    assert!(!counter.record(), "65th record must fail");
    assert_eq!(counter.count(), veh_sibling::MAX_SIBLING_THREADS);
}

#[test]
fn veh_sibling_dump_bounded_guard_and_reset() {
    #[cfg(target_arch = "x86_64")]
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    veh_sibling::reset_dump_guard();
    for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
        assert!(
            veh_sibling::try_claim_dump(),
            "claim {i} within MAX_SIBLING_DUMPS must succeed"
        );
    }
    assert!(
        !veh_sibling::try_claim_dump(),
        "claim past MAX_SIBLING_DUMPS must fail"
    );
    assert!(
        !veh_sibling::try_claim_dump(),
        "subsequent claim past MAX_SIBLING_DUMPS must keep failing"
    );

    veh_sibling::reset_dump_guard();
    for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
        assert!(
            veh_sibling::try_claim_dump(),
            "claim {i} must succeed after reset"
        );
    }
    assert!(
        !veh_sibling::try_claim_dump(),
        "claim past MAX_SIBLING_DUMPS after reset must fail"
    );

    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let guard = DiagnosticVehGuard::install();
        for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
            assert!(
                veh_sibling::try_claim_dump(),
                "DiagnosticVehGuard::install() must reset sibling dump counter (claim {i})"
            );
        }
        assert!(!veh_sibling::try_claim_dump());
        drop(guard);
        for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
            assert!(
                veh_sibling::try_claim_dump(),
                "dropping DiagnosticVehGuard must reset sibling dump counter (claim {i})"
            );
        }
        assert!(!veh_sibling::try_claim_dump());
    }

    veh_sibling::reset_dump_guard();
}

#[test]
fn veh_stack_scan_depth_match_cap_and_unreadable_stop() {
    let mod_base: usize = 0x0001_0000_0000;
    let mod_size: usize = 0x0002_0000;
    let rsp: usize = 0x0000_0050_0000;
    let lookup = |addr: usize| -> Option<usize> {
        (addr >= mod_base && addr < mod_base.saturating_add(mod_size)).then_some(mod_base)
    };

    assert_eq!(veh_sibling::STACK_SCAN_QWORDS, 128);
    assert_eq!(veh_sibling::MAX_STACK_SCAN_MATCHES, 24);

    // A match at qword index 127 (offset 0x3F8) is included; index 128 (0x400) is excluded.
    let mut deep_stack = vec![0x7FF8_0000_0001u64; veh_sibling::STACK_SCAN_QWORDS + 2];
    deep_stack[127] = (mod_base + 0x1234) as u64;
    deep_stack[128] = (mod_base + 0x5678) as u64;
    let mut buf = [0u8; veh_sibling::STACK_SCAN_BUF_LEN];
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        0,
        0,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            deep_stack.get(idx).copied()
        },
        lookup,
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(
        text,
        "  stack[+0x3F8]=0x0000000100001234 (base=0x0000000100000000 rva=0x1234)\n"
    );

    // More than MAX_STACK_SCAN_MATCHES matching slots must cap output at 24 lines.
    let many_matches = vec![(mod_base + 0x0400) as u64; veh_sibling::MAX_STACK_SCAN_MATCHES + 8];
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        0,
        0,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            many_matches.get(idx).copied()
        },
        lookup,
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(text.lines().count(), veh_sibling::MAX_STACK_SCAN_MATCHES);
    assert!(text.contains("stack[+0x00]="));
    assert!(text.contains("stack[+0xB8]="));
    assert!(!text.contains("stack[+0xC0]="));

    // Worst-case 64-bit formatting for MAX_STACK_SCAN_MATCHES must fit without truncation.
    let max_base = usize::MAX - 0x100;
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        0,
        0,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            (idx < veh_sibling::MAX_STACK_SCAN_MATCHES + 2).then_some(u64::MAX)
        },
        |_| Some(max_base),
    );
    assert!(
        len < buf.len(),
        "worst-case stack scan must fit in STACK_SCAN_BUF_LEN"
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(text.lines().count(), veh_sibling::MAX_STACK_SCAN_MATCHES);
    assert!(text.ends_with(")\n"));

    // Stop early when read_qword returns None.
    let mut read_calls = 0usize;
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        0,
        0,
        |addr| {
            read_calls += 1;
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            if idx == 2 {
                None
            } else {
                Some((mod_base + 0x0100 + idx * 4) as u64)
            }
        },
        lookup,
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(read_calls, 3);
    assert_eq!(text.lines().count(), 2);
}

#[test]
fn veh_stack_scan_host_only_and_zero_host_bounds() {
    let host_base: usize = 0x0000_7FF6_1000_0000;
    let host_size: usize = 0x0004_0000;
    let rsp: usize = 0x0000_0060_0000;
    let guest_base: usize = 0x0001_0000_0000;
    let guest_size: usize = 0x0001_0000;
    let guest_lookup = |addr: usize| -> Option<usize> {
        (addr >= guest_base && addr < guest_base.saturating_add(guest_size)).then_some(guest_base)
    };

    let stack = [
        (host_base + 0x0000) as u64,    // inclusive lower bound -> host_rva=0x0
        (host_base - 1) as u64,         // just below host image -> ignored
        (host_base + 0x1234) as u64,    // in host image -> host_rva=0x1234
        (host_base + host_size) as u64, // exclusive upper bound -> ignored
        0xDEAD_BEEF,                    // unrelated -> ignored
    ];
    let mut buf = [0u8; veh_sibling::STACK_SCAN_BUF_LEN];
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        host_base,
        host_size,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            stack.get(idx).copied()
        },
        |_| None,
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(
        text,
        concat!(
            "  stack[+0x00]=0x00007FF610000000 (host_base=0x00007FF610000000 host_rva=0x0)\n",
            "  stack[+0x10]=0x00007FF610001234 (host_base=0x00007FF610000000 host_rva=0x1234)\n",
        )
    );

    // Zero host_base or zero host_size degrades cleanly to guest-only matching.
    let mixed = [
        (host_base + 0x1234) as u64,
        (guest_base + 0x0200) as u64,
        (host_base + 0x2000) as u64,
    ];
    for (base, size) in [(0usize, host_size), (host_base, 0usize), (0usize, 0usize)] {
        let len = veh_sibling::format_stack_scan(
            rsp,
            &mut buf,
            base,
            size,
            |addr| {
                let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
                mixed.get(idx).copied()
            },
            guest_lookup,
        );
        let text = std::str::from_utf8(&buf[..len]).unwrap();
        assert_eq!(
            text, "  stack[+0x08]=0x0000000100000200 (base=0x0000000100000000 rva=0x200)\n",
            "host_base=0x{base:X} host_size=0x{size:X} must degrade to guest-only"
        );
    }

    // Worst-case 64-bit host-match formatting for MAX_STACK_SCAN_MATCHES must fit without truncation.
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        1,
        usize::MAX,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            (idx < veh_sibling::STACK_SCAN_QWORDS).then_some(u64::MAX - 1)
        },
        |_| None,
    );
    assert!(
        len < buf.len(),
        "worst-case host stack scan must fit in STACK_SCAN_BUF_LEN"
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(text.lines().count(), veh_sibling::MAX_STACK_SCAN_MATCHES);
    assert!(text.ends_with(")\n"));
}

#[test]
fn veh_stack_scan_mixed_guest_host_precedence_and_shared_cap() {
    let guest_base: usize = 0x0001_0000_0000;
    let guest_size: usize = 0x0002_0000;
    let host_base: usize = 0x0000_7FF6_2000_0000;
    let host_size: usize = 0x0004_0000;
    let rsp: usize = 0x0000_0070_0000;
    let guest_lookup = |addr: usize| -> Option<usize> {
        (addr >= guest_base && addr < guest_base.saturating_add(guest_size)).then_some(guest_base)
    };

    // Build 32 alternating host and guest entries (> MAX_STACK_SCAN_MATCHES = 24).
    let mut stack = Vec::with_capacity(32);
    for i in 0..32usize {
        if i % 2 == 0 {
            stack.push((host_base + 0x100 + i * 0x10) as u64);
        } else {
            stack.push((guest_base + 0x200 + i * 0x10) as u64);
        }
    }
    let mut buf = [0u8; veh_sibling::STACK_SCAN_BUF_LEN];
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        host_base,
        host_size,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            stack.get(idx).copied()
        },
        guest_lookup,
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), veh_sibling::MAX_STACK_SCAN_MATCHES);
    assert_eq!(
        lines[0],
        "  stack[+0x00]=0x00007FF620000100 (host_base=0x00007FF620000000 host_rva=0x100)"
    );
    assert_eq!(
        lines[1],
        "  stack[+0x08]=0x0000000100000210 (base=0x0000000100000000 rva=0x210)"
    );
    // 12 host matches + 12 guest matches = shared cap of 24; slot 24 (+0xC0) is excluded.
    assert_eq!(
        lines.iter().filter(|l| l.contains("host_base=")).count(),
        12
    );
    assert_eq!(lines.iter().filter(|l| l.contains("(base=")).count(), 12);
    assert!(!text.contains("stack[+0xC0]="));

    // When an address matches both guest lookup and host span, guest format takes precedence.
    let overlap_stack = [(host_base + 0x0500) as u64];
    let len = veh_sibling::format_stack_scan(
        rsp,
        &mut buf,
        host_base,
        host_size,
        |addr| {
            let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
            overlap_stack.get(idx).copied()
        },
        |_| Some(host_base),
    );
    let text = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(
        text,
        "  stack[+0x00]=0x00007FF620000500 (base=0x00007FF620000000 rva=0x500)\n"
    );
}

#[test]
fn veh_mbi_pure_formatters_output_and_bounds() {
    let mut buf = [0u8; veh_sibling::MBI_META_BUF_LEN];

    let fault = veh_sibling::MbiSummary {
        base: 0x0000_0200_1000_0000,
        alloc_base: 0x0000_0200_0000_0000,
        size: 0x10_0000,
        state: 0x1000,     // MEM_COMMIT
        protect: 0x02,     // PAGE_READONLY
        mem_type: 0x20000, // MEM_PRIVATE
    };
    let len = veh_sibling::format_fault_mbi(&fault, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "  fault_mbi base=0x0000020010000000 alloc=0x0000020000000000 size=0x100000 state=0x1000 prot=0x2 type=0x20000\n"
    );

    let dll_mbi = veh_sibling::MbiSummary {
        base: 0x0000_7FF8_5000_1000,
        alloc_base: 0x0000_7FF8_5000_0000,
        size: 0x4_0000,
        state: 0x1000,
        protect: 0x20,
        mem_type: 0x0100_0000, // MEM_IMAGE
    };
    let len = veh_sibling::format_rip_mbi(0x0000_7FF8_5001_2345, &dll_mbi, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "  rip_mbi alloc=0x00007FF850000000 off=0x12345 type=0x1000000\n"
    );

    // Saturating subtraction when rip < alloc_base avoids underflow.
    let len = veh_sibling::format_rip_mbi(0x0000_7FF8_4FFF_FFFF, &dll_mbi, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "  rip_mbi alloc=0x00007FF850000000 off=0x0 type=0x1000000\n"
    );

    // ret0 with Some(mbi).
    let len = veh_sibling::format_ret0_mbi(0x0000_7FF8_5002_ABCD, Some(&dll_mbi), &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "  ret0=0x00007FF85002ABCD alloc=0x00007FF850000000 off=0x2ABCD type=0x1000000\n"
    );

    // ret0 with None.
    let len = veh_sibling::format_ret0_mbi(0x0000_7FF8_5002_ABCD, None, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "  ret0=0x00007FF85002ABCD\n"
    );

    // Worst-case field widths fit in MBI_META_BUF_LEN without truncation.
    let worst = veh_sibling::MbiSummary {
        base: usize::MAX,
        alloc_base: usize::MAX,
        size: usize::MAX,
        state: u32::MAX,
        protect: u32::MAX,
        mem_type: u32::MAX,
    };
    let len_fault = veh_sibling::format_fault_mbi(&worst, &mut buf);
    assert!(len_fault < buf.len());
    assert!(
        std::str::from_utf8(&buf[..len_fault])
            .unwrap()
            .ends_with('\n')
    );

    let worst_zero_alloc = veh_sibling::MbiSummary {
        alloc_base: 0,
        ..worst
    };
    let len_rip = veh_sibling::format_rip_mbi(usize::MAX, &worst_zero_alloc, &mut buf);
    assert!(len_rip < buf.len());
    assert!(
        std::str::from_utf8(&buf[..len_rip])
            .unwrap()
            .ends_with('\n')
    );

    let len_ret0 = veh_sibling::format_ret0_mbi(u64::MAX, Some(&worst_zero_alloc), &mut buf);
    assert!(len_ret0 < buf.len());
    assert!(
        std::str::from_utf8(&buf[..len_ret0])
            .unwrap()
            .ends_with('\n')
    );
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn veh_query_mbi_returns_host_image_region() {
    let (host_base, _) = veh::snapshot_host_image_bounds();
    let fn_addr = veh_query_mbi_returns_host_image_region as *const () as usize;
    let mbi = veh::query_mbi(fn_addr).expect("VirtualQuery must succeed for test function address");
    assert_eq!(mbi.alloc_base, host_base);
    assert!(mbi.size > 0);
    assert_eq!(mbi.state, 0x1000); // MEM_COMMIT
    assert_eq!(mbi.mem_type, 0x0100_0000); // MEM_IMAGE
}

#[test]
fn veh_fault_context_line_names_the_guest_thread_and_present_age() {
    let mut buf = [0u8; veh_sibling::FAULT_CONTEXT_BUF_LEN];
    let len = veh_sibling::format_fault_context(u32::MAX, u64::MAX, Some(u64::MAX), &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "[nyxia-veh]   context tid=4294967295 guest_thread=18446744073709551615 \
         ms_since_present=18446744073709551615\n"
    );
    let len = veh_sibling::format_fault_context(7, 18, None, &mut buf);
    assert_eq!(
        std::str::from_utf8(&buf[..len]).unwrap(),
        "[nyxia-veh]   context tid=7 guest_thread=18 ms_since_present=none\n"
    );
}
