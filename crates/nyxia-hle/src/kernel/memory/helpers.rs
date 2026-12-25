use nyxia_os::MemoryProtection;

use crate::kernel::{
    PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
    PAGE_NOACCESS, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY,
};

pub(in crate::kernel) fn is_readable_win32_protection(protect: u32) -> bool {
    let base = protect & 0xFF;
    base != 0 && base != PAGE_NOACCESS && base != PAGE_EXECUTE && (protect & PAGE_GUARD) == 0
}

pub(super) fn is_writable_win32_protection(protect: u32) -> bool {
    matches!(
        protect & 0xFF,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    ) && (protect & PAGE_GUARD) == 0
}

pub(super) fn win32_to_memory_protection(prot: u32) -> Option<MemoryProtection> {
    let base = prot & !(PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE);
    match base {
        PAGE_NOACCESS => Some(MemoryProtection::NoAccess),
        PAGE_READONLY => Some(MemoryProtection::ReadOnly),
        PAGE_READWRITE | PAGE_WRITECOPY => Some(MemoryProtection::ReadWrite),
        PAGE_EXECUTE => Some(MemoryProtection::Execute),
        PAGE_EXECUTE_READ => Some(MemoryProtection::ExecuteRead),
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => Some(MemoryProtection::ExecuteReadWrite),
        _ => None,
    }
}

pub(super) fn align_down_usize(val: usize, align: usize) -> usize {
    val & !(align - 1)
}

pub(super) fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}
