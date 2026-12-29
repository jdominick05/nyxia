use super::*;
use crate::kernel::get_last_error;

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// The size protocol of both calls, then the answer: no buffer, one byte short, enough.
fn ask(call: impl Fn(*mut u8, *mut u32) -> i32) -> Vec<u8> {
    let mut needed = 0u32;
    assert_eq!(call(std::ptr::null_mut(), &mut needed), 0);
    assert_eq!(get_last_error(), ERROR_INSUFFICIENT_BUFFER);
    let mut buffer = vec![0u8; needed as usize + 8];
    let mut short = needed - 1;
    assert_eq!(call(buffer.as_mut_ptr(), &mut short), 0);
    assert_eq!(get_last_error(), ERROR_INSUFFICIENT_BUFFER);
    assert_eq!(short, needed);
    let mut length = needed + 8;
    assert_eq!(call(buffer.as_mut_ptr(), &mut length), 1);
    assert_eq!(length, needed);
    assert!(buffer[needed as usize..].iter().all(|&b| b == 0));
    buffer.truncate(needed as usize);
    buffer
}

fn plain() -> Vec<u8> {
    ask(|buffer, length| unsafe { win64_get_logical_processor_information(buffer, length) })
}

/// The records of the Ex call as (relationship, mask of its group).
fn extended(relationship: u32) -> Vec<(u32, u64)> {
    let bytes = ask(|buffer, length| unsafe {
        win64_get_logical_processor_information_ex(relationship, buffer, length)
    });
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let kind = u32_at(&bytes, at);
        let size = u32_at(&bytes, at + 4) as usize;
        let mask_at = match kind {
            guest_cpu::RELATION_CACHE => 40,
            guest_cpu::RELATION_GROUP => 72,
            _ => 32,
        };
        out.push((kind, u64_at(&bytes, at + mask_at)));
        at += size;
    }
    assert_eq!(at, bytes.len());
    out
}

fn masks(records: &[(u32, u64)], kind: u32) -> Vec<u64> {
    records
        .iter()
        .filter(|r| r.0 == kind)
        .map(|r| r.1)
        .collect()
}

#[test]
fn every_call_reports_the_same_processor() {
    let plain: Vec<(u32, u64)> = plain()
        .chunks(32)
        .map(|r| (u32_at(r, 8), u64_at(r, 0)))
        .collect();
    let all = extended(guest_cpu::RELATION_ALL);
    for kind in [
        guest_cpu::RELATION_CORE,
        guest_cpu::RELATION_CACHE,
        guest_cpu::RELATION_NUMA_NODE,
        guest_cpu::RELATION_PACKAGE,
    ] {
        assert_eq!(masks(&plain, kind), masks(&all, kind), "kind {kind}");
        assert_eq!(extended(kind), {
            all.iter()
                .copied()
                .filter(|r| r.0 == kind)
                .collect::<Vec<_>>()
        });
    }
    let cores = masks(&plain, guest_cpu::RELATION_CORE);
    assert_eq!(cores.len(), 8);
    assert!(cores.iter().all(|m| m.count_ones() == 2));
    assert_eq!(cores.iter().fold(0, |a, m| a | m), SYSTEM_MASK as u64);
    assert_eq!(masks(&all, guest_cpu::RELATION_GROUP), [SYSTEM_MASK as u64]);

    let mut info = SYSTEM_INFO::default();
    let mut native = SYSTEM_INFO::default();
    let (mut process, mut system) = (0, 0);
    unsafe {
        win64_get_system_info(&mut info);
        win64_get_native_system_info(&mut native);
        assert_eq!(
            win64_get_process_affinity_mask(0, &mut process, &mut system),
            1
        );
        assert_eq!(win64_get_active_processor_count(ALL_PROCESSOR_GROUPS), 16);
        assert_eq!(win64_get_active_processor_count(0), 16);
        assert_eq!(win64_get_active_processor_count(1), 0);
        assert_eq!(win64_get_active_processor_group_count(), 1);
    }
    for i in [info, native] {
        assert_eq!(i.dw_number_of_processors, 16);
        assert_eq!(i.dw_active_processor_mask, SYSTEM_MASK);
    }
    assert_eq!((process, system), (SYSTEM_MASK, SYSTEM_MASK));
}

#[test]
fn a_missing_length_and_an_unknown_relationship() {
    unsafe {
        assert_eq!(
            win64_get_logical_processor_information(std::ptr::null_mut(), std::ptr::null_mut()),
            0
        );
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
        let mut length = 0;
        assert_eq!(
            win64_get_logical_processor_information_ex(99, std::ptr::null_mut(), &mut length),
            1
        );
        assert_eq!(length, 0);
    }
}

#[test]
fn a_thread_gets_back_what_it_set() {
    let me = CURRENT_THREAD;
    let mut group = GROUP_AFFINITY::default();
    unsafe {
        assert_eq!(win64_get_thread_group_affinity(me, &mut group), 1);
        assert_eq!(group.mask, SYSTEM_MASK);
        let wanted = group_zero(0x3F00);
        let mut old = GROUP_AFFINITY::default();
        assert_eq!(win64_set_thread_group_affinity(me, &wanted, &mut old), 1);
        assert_eq!(old.mask, SYSTEM_MASK);
        assert_eq!(win64_get_thread_group_affinity(me, &mut group), 1);
        assert_eq!(group.mask, 0x3F00);
        assert_ne!(0x3F00 & (1 << win64_get_current_processor_number()), 0);
        assert_eq!(win64_set_thread_affinity_mask(me, 0x30), 0x3F00);
        for bad in [0, 1 << 16, usize::MAX] {
            assert_eq!(win64_set_thread_affinity_mask(me, bad), 0);
            assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
        }
        assert_eq!(
            win64_set_thread_group_affinity(me, &group_zero(0), std::ptr::null_mut()),
            0
        );

        let ideal = PROCESSOR_NUMBER {
            group: 0,
            number: 5,
            reserved: 0,
        };
        let mut was = PROCESSOR_NUMBER::default();
        assert_eq!(win64_set_thread_ideal_processor_ex(me, &ideal, &mut was), 1);
        assert_eq!(was.number, 0);
        assert_eq!(win64_get_thread_ideal_processor_ex(me, &mut was), 1);
        assert_eq!(was.number, 5);
        assert_eq!(win64_get_current_processor_number(), 5);
        assert_eq!(win64_set_thread_ideal_processor(me, MAXIMUM_PROCESSORS), 5);
        assert_eq!(win64_set_thread_ideal_processor(me, 4), 5);
        assert_eq!(win64_set_thread_ideal_processor(me, 16), u32::MAX);
    }
    guest_cpu::thread_exited(current_thread_id());
    assert_eq!(guest_cpu::thread_mask(current_thread_id()), SYSTEM_MASK);
}

#[test]
fn the_previous_answers_are_the_old_ones() {
    let plain = guest_cpu::processor_information(true);
    assert_eq!(plain.len(), 32);
    assert_eq!(
        (u64_at(&plain, 0), u32_at(&plain, 8), plain[16]),
        (0xFF, 0, 1)
    );
    let ex = guest_cpu::processor_information_ex(guest_cpu::RELATION_ALL, true);
    assert_eq!(ex.len(), 48);
    assert_eq!((ex[8], u64_at(&ex, 32)), (1, 1));
    assert!(guest_cpu::processor_information_ex(guest_cpu::RELATION_CACHE, true).is_empty());
}

fn session(name: &str) -> std::sync::Arc<KernelContext> {
    let dir = std::env::temp_dir().join(format!("nyxia-hle-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    KernelContext::new(
        vfs,
        std::sync::Arc::from(nyxia_os::default_memory()),
        std::sync::Arc::from(nyxia_os::default_clock()),
    )
}

fn masks_seen() -> (usize, usize, u32) {
    let (mut process, mut system, mut group) = (0, 0, GROUP_AFFINITY::default());
    unsafe {
        assert_eq!(
            win64_get_process_affinity_mask(0, &mut process, &mut system),
            1
        );
        assert_eq!(
            win64_get_thread_group_affinity(CURRENT_THREAD, &mut group),
            1
        );
        (process, group.mask, win64_get_current_processor_number())
    }
}

#[test]
fn the_next_session_starts_with_the_whole_processor() {
    let first = session("affinity-first");
    {
        let _guard = KernelContext::enter(&first);
        unsafe {
            assert_eq!(win64_set_process_affinity_mask(0, 0x30), 1);
            assert_eq!(win64_set_thread_affinity_mask(CURRENT_THREAD, 0x20), 0x30);
        }
        assert_eq!(masks_seen(), (0x30, 0x20, 5));
    }
    let second = session("affinity-second");
    let _guard = KernelContext::enter(&second);
    let (process, thread, _) = masks_seen();
    assert_eq!((process, thread), (SYSTEM_MASK, SYSTEM_MASK));
}
