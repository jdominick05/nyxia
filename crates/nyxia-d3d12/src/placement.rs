//! Extended descriptor-heap placement backing validation and bounded Windows x64 probing.
//!
//! The observed Xbox-origin descriptor-heap extension is a 16-byte pair (`address: u64`,
//! `size: u64`) immediately following the public 16-byte [`D3D12_DESCRIPTOR_HEAP_DESC`].
//! This module validates the pair and the guest-provided CPU-writable placement range using
//! only public Win32 memory-query/copy contracts on Windows x86-64 and platform-neutral
//! stubs elsewhere. Nyxia never dereferences, writes, reinterprets, or frees placement
//! memory; the placement address is only registered and returned by value as a CPU handle.

use std::mem::{offset_of, size_of};

use crate::com::{E_INVALIDARG, HRESULT};
use crate::heap::{DESCRIPTOR_HANDLE_INCREMENT, MAX_DESCRIPTOR_HEAP_DESCRIPTORS};
use crate::types::D3D12_DESCRIPTOR_HEAP_DESC;

/// Synthetic 16-byte extended placement pair following the public heap descriptor.
///
/// The pair is an observed Xbox-origin descriptor-heap extension; only the exact
/// `{ address != 0, size == count * 32 }` shape is recognized.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DescriptorPlacementExtension {
    /// Guest-owned CPU descriptor range start address.
    pub address: u64,
    /// Guest-declared byte size; must equal `count * 32` to be an explicit placement.
    pub size: u64,
}

/// Validated guest-owned placement range registered by value in the descriptor registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlacementBacking {
    /// Non-zero 32-byte-aligned guest placement address.
    pub address: usize,
    /// Exact byte length (`count * 32`).
    pub byte_len: usize,
}

const _: () = {
    assert!(size_of::<D3D12_DESCRIPTOR_HEAP_DESC>() == 16);
    assert!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, ty) == 0);
    assert!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, num_descriptors) == 4);
    assert!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, flags) == 8);
    assert!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, node_mask) == 12);
    assert!(size_of::<DescriptorPlacementExtension>() == 16);
    assert!(offset_of!(DescriptorPlacementExtension, address) == 0);
    assert!(offset_of!(DescriptorPlacementExtension, size) == 8);
};

/// Public WinNT `MEM_COMMIT` memory state.
const MEM_COMMIT: u32 = 0x1000;
/// Public WinNT `MEM_RESERVE` memory state (tested as non-committed).
#[cfg(test)]
const MEM_RESERVE: u32 = 0x2000;
/// Public WinNT `MEM_FREE` memory state (tested as non-committed).
#[cfg(test)]
const MEM_FREE: u32 = 0x10000;

/// Public WinNT `PAGE_NOACCESS` base protection.
const PAGE_NOACCESS: u32 = 0x01;
/// Public WinNT `PAGE_READONLY` base protection.
const PAGE_READONLY: u32 = 0x02;
/// Public WinNT `PAGE_READWRITE` base protection.
const PAGE_READWRITE: u32 = 0x04;
/// Public WinNT `PAGE_WRITECOPY` base protection.
const PAGE_WRITECOPY: u32 = 0x08;
/// Public WinNT `PAGE_EXECUTE` base protection (not readable).
const PAGE_EXECUTE: u32 = 0x10;
/// Public WinNT `PAGE_EXECUTE_READ` base protection.
const PAGE_EXECUTE_READ: u32 = 0x20;
/// Public WinNT `PAGE_EXECUTE_READWRITE` base protection.
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// Public WinNT `PAGE_EXECUTE_WRITECOPY` base protection.
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
/// Public WinNT `PAGE_GUARD` modifier.
const PAGE_GUARD: u32 = 0x100;
/// Public WinNT `PAGE_NOCACHE` modifier.
const PAGE_NOCACHE: u32 = 0x200;
/// Public WinNT `PAGE_WRITECOMBINE` modifier.
const PAGE_WRITECOMBINE: u32 = 0x400;

const PAGE_PROTECTION_MASK: u32 = 0xFF;
const PAGE_ALLOWED_MODIFIERS: u32 = PAGE_NOCACHE | PAGE_WRITECOMBINE;

/// Fixed upper bound on region-walk iterations for one range probe.
///
/// The maximum supported placement range is 64 MiB (`1 << 21` slots * 32 bytes), which is
/// 16,384 4 KiB pages; 65,536 steps leaves headroom while bounding pathological queries.
const MAX_RANGE_PROBE_STEPS: usize = 1 << 16;

/// One synthetic/queried memory region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegionInfo {
    /// Region start address.
    pub base: usize,
    /// Region byte length.
    pub size: usize,
    /// WinNT memory state (`MEM_COMMIT`, `MEM_RESERVE`, `MEM_FREE`, ...).
    pub state: u32,
    /// WinNT page protection value.
    pub protect: u32,
}

/// Required access level for a range probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeAccess {
    /// Range only needs to be readable (including execute-read).
    Read,
    /// Range must be CPU-writable (and therefore readable).
    ReadWrite,
}

fn protection_allows(protect: u32, access: ProbeAccess) -> bool {
    if protect & PAGE_GUARD != 0 {
        return false;
    }
    if protect & !(PAGE_PROTECTION_MASK | PAGE_ALLOWED_MODIFIERS) != 0 {
        return false;
    }
    let base = protect & PAGE_PROTECTION_MASK;
    let readable = match base {
        PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY => true,
        PAGE_NOACCESS | PAGE_EXECUTE | _ => false,
    };
    match access {
        ProbeAccess::Read => readable,
        ProbeAccess::ReadWrite => matches!(
            base,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ),
    }
}

/// Validate every byte of `[start, start + len)` using a synthetic/OS region query.
///
/// Returns `true` only when the entire range is committed and protected for `access`
/// (with no guard pages); any overflow, empty range, null start, query failure, state or
/// protection mismatch, non-progress, or iteration-cap hit returns `false`.
pub(crate) fn range_has_access(
    start: usize,
    len: usize,
    access: ProbeAccess,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
) -> bool {
    if start == 0 || len == 0 {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let mut cursor = start;
    let mut steps = 0usize;
    while cursor < end {
        if steps >= MAX_RANGE_PROBE_STEPS {
            return false;
        }
        steps += 1;
        let Some(region) = query(cursor) else {
            return false;
        };
        if region.state != MEM_COMMIT {
            return false;
        }
        if !protection_allows(region.protect, access) {
            return false;
        }
        if region.size == 0 || region.base > cursor {
            return false;
        }
        let Some(region_end) = region.base.checked_add(region.size) else {
            return false;
        };
        if region_end <= cursor {
            return false;
        }
        cursor = region_end.min(end);
    }
    true
}

/// Checked required byte size (`count * 32`) for a validated descriptor.
pub(crate) fn required_placement_bytes(desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> Option<u64> {
    if desc.num_descriptors == 0 || desc.num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return None;
    }
    u64::from(desc.num_descriptors).checked_mul(DESCRIPTOR_HANDLE_INCREMENT as u64)
}

/// Classify an optional placement extension and validate an explicit placement range.
///
/// Zero, address-only, size-only, gap, and mismatched-size pairs are ignored (`Ok(None)`)
/// so ordinary callers stay host-owned. An explicit `{ address != 0, size == required }`
/// pair must be 32-byte aligned, convert to a non-zero `usize`, not overflow, and pass
/// `validate_range`; any failure returns `E_INVALIDARG` without invoking `validate_range`
/// for misaligned/overflowing addresses.
pub(crate) fn classify_placement_extension(
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
    ext: Option<DescriptorPlacementExtension>,
    validate_range: impl FnOnce(usize, usize) -> bool,
) -> Result<Option<PlacementBacking>, HRESULT> {
    let Some(ext) = ext else {
        return Ok(None);
    };
    let Some(required) = required_placement_bytes(desc) else {
        return Ok(None);
    };
    if ext.address == 0 || ext.size == 0 || ext.size != required {
        return Ok(None);
    }
    if ext.address % DESCRIPTOR_HANDLE_INCREMENT as u64 != 0 {
        return Err(E_INVALIDARG);
    }
    let Ok(address) = usize::try_from(ext.address) else {
        return Err(E_INVALIDARG);
    };
    let Ok(byte_len) = usize::try_from(ext.size) else {
        return Err(E_INVALIDARG);
    };
    let Ok(expected_len) = usize::try_from(required) else {
        return Err(E_INVALIDARG);
    };
    if address == 0
        || byte_len == 0
        || byte_len != expected_len
        || address % DESCRIPTOR_HANDLE_INCREMENT != 0
    {
        return Err(E_INVALIDARG);
    }
    if address.checked_add(byte_len).is_none() {
        return Err(E_INVALIDARG);
    }
    if !validate_range(address, byte_len) {
        return Err(E_INVALIDARG);
    }
    Ok(Some(PlacementBacking { address, byte_len }))
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod platform {
    use std::ffi::c_void;
    use std::mem::size_of;

    use super::*;

    /// Public x64 WinNT `MEMORY_BASIC_INFORMATION` (48 bytes).
    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: *mut c_void,
        allocation_base: *mut c_void,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        type_: u32,
    }

    const _: () = {
        assert!(size_of::<MemoryBasicInformation>() == 48);
        assert!(offset_of!(MemoryBasicInformation, base_address) == 0);
        assert!(offset_of!(MemoryBasicInformation, allocation_base) == 8);
        assert!(offset_of!(MemoryBasicInformation, allocation_protect) == 16);
        assert!(offset_of!(MemoryBasicInformation, partition_id) == 20);
        assert!(offset_of!(MemoryBasicInformation, region_size) == 24);
        assert!(offset_of!(MemoryBasicInformation, state) == 32);
        assert!(offset_of!(MemoryBasicInformation, protect) == 36);
        assert!(offset_of!(MemoryBasicInformation, type_) == 40);
    };

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualQuery(addr: *const c_void, out: *mut MemoryBasicInformation, len: usize)
        -> usize;
        fn GetCurrentProcess() -> *mut c_void;
        fn ReadProcessMemory(
            process: *mut c_void,
            base: *const c_void,
            out: *mut c_void,
            size: usize,
            read: *mut usize,
        ) -> i32;
    }

    fn query_region(addr: usize) -> Option<RegionInfo> {
        if addr == 0 {
            return None;
        }
        let mut mbi = MemoryBasicInformation {
            base_address: std::ptr::null_mut(),
            allocation_base: std::ptr::null_mut(),
            allocation_protect: 0,
            partition_id: 0,
            _pad: 0,
            region_size: 0,
            state: 0,
            protect: 0,
            type_: 0,
        };
        // SAFETY: `mbi` is valid writable stack storage of the required size; `VirtualQuery`
        // only reads the address value and writes up to the supplied struct size.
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
        Some(RegionInfo {
            base: mbi.base_address as usize,
            size: mbi.region_size,
            state: mbi.state,
            protect: mbi.protect,
        })
    }

    /// Probe `[addr, addr + N)` through `VirtualQuery` + bounded `ReadProcessMemory` and copy
    /// `N` bytes into local storage without a raw dereference; any unreadable/guard/unmapped
    /// byte or short read returns `None`.
    pub(crate) fn read_guest_bytes<const N: usize>(addr: usize) -> Option<[u8; N]> {
        if addr == 0 || N == 0 || addr.checked_add(N).is_none() {
            return None;
        }
        if !range_has_access(addr, N, ProbeAccess::Read, query_region) {
            return None;
        }
        let mut bytes = [0u8; N];
        let mut read = 0usize;
        // SAFETY: The range walk confirmed all `N` bytes are committed/readable/non-guard.
        // `ReadProcessMemory` copies into local storage and reports failure/short reads
        // instead of faulting on a concurrent unmap between query and copy.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                addr as *const c_void,
                bytes.as_mut_ptr().cast::<c_void>(),
                N,
                &mut read,
            )
        };
        if ok == 0 || read != N {
            return None;
        }
        Some(bytes)
    }

    /// Probe `desc + 16` through `VirtualQuery` + bounded `ReadProcessMemory` and decode the
    /// little-endian 16-byte placement extension; any failure returns `None`.
    pub(crate) fn read_placement_extension(
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    ) -> Option<DescriptorPlacementExtension> {
        if desc.is_null() {
            return None;
        }
        let ext_addr = (desc as usize).checked_add(size_of::<D3D12_DESCRIPTOR_HEAP_DESC>())?;
        let bytes = read_guest_bytes::<16>(ext_addr)?;
        let address = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
        let size = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        Some(DescriptorPlacementExtension { address, size })
    }

    /// Validate that the entire placement range is committed CPU-writable memory.
    pub(crate) fn validate_placement_range(address: usize, byte_len: usize) -> bool {
        address != 0
            && byte_len > 0
            && range_has_access(address, byte_len, ProbeAccess::ReadWrite, query_region)
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod platform {
    use super::*;

    /// Copy `N` bytes from `[addr, addr + N)` through a fault-safe close-on-exec kernel `pipe`
    /// (`write` + `read`) without a raw dereference; unmapped or `PROT_NONE` pages return `None`
    /// (`EFAULT`).
    ///
    /// Uses `pipe2(..., O_CLOEXEC)` on Linux and `pipe` + `fcntl(..., F_SETFD, FD_CLOEXEC)` on
    /// other Unix targets so transient probe descriptors never leak across a concurrent
    /// `fork` + `exec`. Any `pipe`/`pipe2`/`fcntl` failure intentionally fails closed (`None`)
    /// rather than falling back to an unguarded raw dereference; `read_guest_bytes` is only
    /// invoked on bounded control-plane descriptor creation (never on hot per-draw paths), and
    /// the primary Windows x86-64 target uses zero-fd `VirtualQuery` + `ReadProcessMemory`.
    #[cfg(unix)]
    pub(crate) fn read_guest_bytes<const N: usize>(addr: usize) -> Option<[u8; N]> {
        use std::ffi::{c_int, c_void};

        if addr == 0 || N == 0 || N > 512 || addr.checked_add(N).is_none() {
            return None;
        }

        unsafe extern "C" {
            #[cfg(all(
                target_os = "linux",
                any(
                    target_arch = "x86_64",
                    target_arch = "aarch64",
                    target_arch = "x86",
                    target_arch = "arm",
                    target_arch = "riscv64",
                )
            ))]
            fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
            #[cfg(not(all(
                target_os = "linux",
                any(
                    target_arch = "x86_64",
                    target_arch = "aarch64",
                    target_arch = "x86",
                    target_arch = "arm",
                    target_arch = "riscv64",
                )
            )))]
            fn pipe(fds: *mut c_int) -> c_int;
            #[cfg(not(all(
                target_os = "linux",
                any(
                    target_arch = "x86_64",
                    target_arch = "aarch64",
                    target_arch = "x86",
                    target_arch = "arm",
                    target_arch = "riscv64",
                )
            )))]
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
            fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
            fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
            fn close(fd: c_int) -> c_int;
        }

        struct PipeGuard([c_int; 2]);
        impl Drop for PipeGuard {
            fn drop(&mut self) {
                // SAFETY: Both descriptors were created by a successful `pipe`/`pipe2` call.
                unsafe {
                    let _ = close(self.0[0]);
                    let _ = close(self.0[1]);
                }
            }
        }

        let mut fds = [-1 as c_int; 2];
        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "arm",
                target_arch = "riscv64",
            )
        ))]
        let guard = {
            // Linux `asm-generic/fcntl.h`: `O_CLOEXEC == 02000000 == 0x80000`.
            const O_CLOEXEC: c_int = 0x80000;
            // SAFETY: `fds` is a valid 2-element `c_int` array.
            if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
                return None;
            }
            PipeGuard(fds)
        };
        #[cfg(not(all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "arm",
                target_arch = "riscv64",
            )
        )))]
        let guard = {
            const F_SETFD: c_int = 2;
            const FD_CLOEXEC: c_int = 1;
            // SAFETY: `fds` is a valid 2-element `c_int` array.
            if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
                return None;
            }
            let guard = PipeGuard(fds);
            // SAFETY: Both descriptors are valid open pipe ends; setting `FD_CLOEXEC`
            // prevents leaking them across a concurrent `fork` + `exec`.
            if unsafe { fcntl(guard.0[0], F_SETFD, FD_CLOEXEC) } != 0
                || unsafe { fcntl(guard.0[1], F_SETFD, FD_CLOEXEC) } != 0
            {
                return None;
            }
            guard
        };

        let mut written = 0usize;
        while written < N {
            // SAFETY: `write` copies from user address `addr + written` inside the kernel and
            // returns `-1` (`EFAULT`) instead of raising SIGSEGV on unreadable memory.
            // `N <= 512 <= POSIX PIPE_BUF`, so writing into a fresh pipe cannot block.
            let n = unsafe { write(guard.0[1], (addr + written) as *const c_void, N - written) };
            if n > 0 {
                written += n as usize;
            } else if n < 0
                && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            } else {
                return None;
            }
        }

        let mut bytes = [0u8; N];
        let mut read_total = 0usize;
        while read_total < N {
            // SAFETY: `bytes[read_total..]` is valid local storage of length `N - read_total`.
            let n = unsafe {
                read(
                    guard.0[0],
                    bytes.as_mut_ptr().add(read_total).cast::<c_void>(),
                    N - read_total,
                )
            };
            if n > 0 {
                read_total += n as usize;
            } else if n < 0
                && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            } else {
                return None;
            }
        }
        Some(bytes)
    }

    /// On non-Windows, non-Unix targets bounded guest-memory probing fails closed.
    #[cfg(not(unix))]
    pub(crate) fn read_guest_bytes<const N: usize>(_addr: usize) -> Option<[u8; N]> {
        None
    }

    /// Off Windows x86-64 the extension is never probed or read.
    pub(crate) fn read_placement_extension(
        _desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    ) -> Option<DescriptorPlacementExtension> {
        None
    }

    /// Off Windows x86-64 explicit placement ranges are never accepted by production code.
    pub(crate) fn validate_placement_range(_address: usize, _byte_len: usize) -> bool {
        false
    }
}

pub(crate) use platform::{read_guest_bytes, read_placement_extension, validate_placement_range};

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn desc(count: u32) -> D3D12_DESCRIPTOR_HEAP_DESC {
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: 0,
            num_descriptors: count,
            flags: 1,
            node_mask: 0,
        }
    }

    fn region(base: usize, size: usize, state: u32, protect: u32) -> RegionInfo {
        RegionInfo {
            base,
            size,
            state,
            protect,
        }
    }

    fn always_region(info: RegionInfo) -> impl FnMut(usize) -> Option<RegionInfo> {
        move |_| Some(info)
    }

    #[test]
    fn layout_sizes_and_offsets_match_public_x64_pods() {
        assert_eq!(size_of::<D3D12_DESCRIPTOR_HEAP_DESC>(), 16);
        assert_eq!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, ty), 0);
        assert_eq!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, num_descriptors), 4);
        assert_eq!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, flags), 8);
        assert_eq!(offset_of!(D3D12_DESCRIPTOR_HEAP_DESC, node_mask), 12);
        assert_eq!(size_of::<DescriptorPlacementExtension>(), 16);
        assert_eq!(offset_of!(DescriptorPlacementExtension, address), 0);
        assert_eq!(offset_of!(DescriptorPlacementExtension, size), 8);
    }

    #[test]
    fn required_placement_size_is_checked_arithmetic() {
        assert_eq!(required_placement_bytes(&desc(1)), Some(32));
        assert_eq!(required_placement_bytes(&desc(1_245_184)), Some(0x260_0000));
        assert_eq!(
            required_placement_bytes(&desc(MAX_DESCRIPTOR_HEAP_DESCRIPTORS)),
            Some(64 * 1024 * 1024)
        );
        assert_eq!(required_placement_bytes(&desc(0)), None);
        assert_eq!(
            required_placement_bytes(&desc(MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1)),
            None
        );
        assert_eq!(required_placement_bytes(&desc(u32::MAX)), None);
    }

    #[test]
    fn protection_matrix_matches_public_winnt_semantics() {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        let writable = [
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        for base in [
            PAGE_NOACCESS,
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
            0,
            0x03,
            0x30,
            0xFF,
        ] {
            assert_eq!(
                protection_allows(base, ProbeAccess::Read),
                readable.contains(&base),
                "Read base {base:#x}",
            );
            assert_eq!(
                protection_allows(base, ProbeAccess::ReadWrite),
                writable.contains(&base),
                "ReadWrite base {base:#x}",
            );
            for modifier in [
                PAGE_NOCACHE,
                PAGE_WRITECOMBINE,
                PAGE_NOCACHE | PAGE_WRITECOMBINE,
            ] {
                assert_eq!(
                    protection_allows(base | modifier, ProbeAccess::Read),
                    readable.contains(&base),
                );
                assert_eq!(
                    protection_allows(base | modifier, ProbeAccess::ReadWrite),
                    writable.contains(&base),
                );
            }
            assert!(!protection_allows(base | PAGE_GUARD, ProbeAccess::Read));
            assert!(!protection_allows(
                base | PAGE_GUARD,
                ProbeAccess::ReadWrite
            ));
            assert!(!protection_allows(
                base | PAGE_GUARD | PAGE_NOCACHE,
                ProbeAccess::Read
            ));
        }
        assert!(!protection_allows(0x800, ProbeAccess::Read));
        assert!(!protection_allows(
            PAGE_READWRITE | 0x8000,
            ProbeAccess::ReadWrite
        ));
    }

    #[test]
    fn region_walker_accepts_single_and_multi_region_ranges() {
        let info = region(0x1000, 0x1000, MEM_COMMIT, PAGE_READWRITE);
        assert!(range_has_access(
            0x1080,
            0x100,
            ProbeAccess::ReadWrite,
            always_region(info)
        ));
        assert!(range_has_access(
            0x1000,
            0x1000,
            ProbeAccess::Read,
            always_region(info)
        ));

        let mut visited = Vec::new();
        let ok = range_has_access(0x1F00, 0x200, ProbeAccess::ReadWrite, |cursor| {
            visited.push(cursor);
            match cursor {
                0x1F00 => Some(region(0x1000, 0x1000, MEM_COMMIT, PAGE_READWRITE)),
                0x2000 => Some(region(0x2000, 0x1000, MEM_COMMIT, PAGE_WRITECOPY)),
                _ => None,
            }
        });
        assert!(ok);
        assert_eq!(visited, vec![0x1F00, 0x2000]);

        // A region whose base precedes the cursor still covers it.
        let mut calls = 0;
        assert!(range_has_access(0x1800, 0x100, ProbeAccess::Read, |_| {
            calls += 1;
            Some(region(0x1000, 0x1000, MEM_COMMIT, PAGE_READONLY))
        }));
        assert_eq!(calls, 1);
    }

    #[test]
    fn region_walker_rejects_bad_states_protections_bounds_and_queries() {
        let base = 0x1000;
        for state in [MEM_RESERVE, MEM_FREE, 0] {
            assert!(!range_has_access(
                base,
                0x20,
                ProbeAccess::Read,
                always_region(region(base, 0x1000, state, PAGE_READWRITE))
            ));
        }
        for protect in [
            PAGE_NOACCESS,
            PAGE_EXECUTE,
            0,
            PAGE_READWRITE | PAGE_GUARD,
            PAGE_READONLY | PAGE_GUARD,
            0x800,
        ] {
            assert!(!range_has_access(
                base,
                0x20,
                ProbeAccess::Read,
                always_region(region(base, 0x1000, MEM_COMMIT, protect))
            ));
        }
        for protect in [
            PAGE_READONLY,
            PAGE_EXECUTE_READ,
            PAGE_READWRITE | PAGE_GUARD,
        ] {
            assert!(!range_has_access(
                base,
                0x20,
                ProbeAccess::ReadWrite,
                always_region(region(base, 0x1000, MEM_COMMIT, protect))
            ));
        }
        assert!(range_has_access(
            base,
            0x20,
            ProbeAccess::Read,
            always_region(region(base, 0x1000, MEM_COMMIT, PAGE_READONLY))
        ));
        for protect in [
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ] {
            assert!(range_has_access(
                base,
                0x20,
                ProbeAccess::ReadWrite,
                always_region(region(base, 0x1000, MEM_COMMIT, protect))
            ));
        }

        // Null/zero/overflowing ranges and query failures reject without invoking query.
        let calls = Cell::new(0);
        let mut query = |_| {
            calls.set(calls.get() + 1);
            Some(region(base, 0x1000, MEM_COMMIT, PAGE_READWRITE))
        };
        assert!(!range_has_access(0, 0x20, ProbeAccess::Read, &mut query));
        assert!(!range_has_access(base, 0, ProbeAccess::Read, &mut query));
        assert!(!range_has_access(
            usize::MAX,
            2,
            ProbeAccess::Read,
            &mut query
        ));
        assert!(!range_has_access(
            usize::MAX - 8,
            16,
            ProbeAccess::Read,
            &mut query
        ));
        assert_eq!(calls.get(), 0);

        // Query failure at the first or second step rejects.
        assert!(!range_has_access(base, 0x20, ProbeAccess::Read, |_| None));
        let first_step = Cell::new(true);
        assert!(!range_has_access(0x1F00, 0x200, ProbeAccess::Read, |_| {
            if first_step.replace(false) {
                Some(region(0x1000, 0x1000, MEM_COMMIT, PAGE_READWRITE))
            } else {
                None
            }
        }));

        // Zero-size, foreign, non-progress, and overflowing regions reject.
        for bad in [
            region(base, 0, MEM_COMMIT, PAGE_READWRITE),
            region(base + 0x100, 0x100, MEM_COMMIT, PAGE_READWRITE),
            region(base - 0x100, 0x100, MEM_COMMIT, PAGE_READWRITE),
            region(base, usize::MAX, MEM_COMMIT, PAGE_READWRITE),
            region(usize::MAX - 8, 16, MEM_COMMIT, PAGE_READWRITE),
        ] {
            assert!(!range_has_access(
                base,
                0x20,
                ProbeAccess::Read,
                always_region(bad)
            ));
        }
    }

    #[test]
    fn region_walker_iteration_cap_rejects_pathological_queries() {
        let mut calls = 0usize;
        let ok = range_has_access(
            0x1000,
            MAX_RANGE_PROBE_STEPS + 10,
            ProbeAccess::Read,
            |cursor| {
                calls += 1;
                Some(region(cursor, 1, MEM_COMMIT, PAGE_READWRITE))
            },
        );
        assert!(!ok);
        assert_eq!(calls, MAX_RANGE_PROBE_STEPS);
    }

    #[test]
    fn classifier_ignores_absent_zero_gap_and_mismatch_pairs_without_validation() {
        let d = desc(4);
        let required = required_placement_bytes(&d).unwrap();
        let ignored = [
            None,
            Some(DescriptorPlacementExtension {
                address: 0,
                size: 0,
            }),
            Some(DescriptorPlacementExtension {
                address: 0x2000_0000,
                size: 0,
            }),
            Some(DescriptorPlacementExtension {
                address: 0,
                size: required,
            }),
            Some(DescriptorPlacementExtension {
                address: 0x2000_0000,
                size: required - 32,
            }),
            Some(DescriptorPlacementExtension {
                address: 0x2000_0000,
                size: required + 32,
            }),
            Some(DescriptorPlacementExtension {
                address: 0x2000_0000,
                size: 1,
            }),
        ];
        for ext in ignored {
            let called = Cell::new(false);
            let result = classify_placement_extension(&d, ext, |_, _| {
                called.set(true);
                true
            });
            assert_eq!(result, Ok(None), "ext={ext:?}");
            assert!(!called.get(), "validator must not run for ext={ext:?}");
        }
    }

    #[test]
    fn classifier_validates_explicit_placement_in_order() {
        let d = desc(4);
        let required = required_placement_bytes(&d).unwrap();
        let address = 0x2000_0400u64;

        let calls = Cell::new(0);
        let seen = Cell::new((0usize, 0usize));
        let result = classify_placement_extension(
            &d,
            Some(DescriptorPlacementExtension {
                address,
                size: required,
            }),
            |addr, len| {
                calls.set(calls.get() + 1);
                seen.set((addr, len));
                true
            },
        );
        assert_eq!(
            result,
            Ok(Some(PlacementBacking {
                address: address as usize,
                byte_len: required as usize,
            }))
        );
        assert_eq!(calls.get(), 1);
        assert_eq!(seen.get(), (address as usize, required as usize));

        let calls = Cell::new(0);
        let result = classify_placement_extension(
            &d,
            Some(DescriptorPlacementExtension {
                address,
                size: required,
            }),
            |_, _| {
                calls.set(calls.get() + 1);
                false
            },
        );
        assert_eq!(result, Err(E_INVALIDARG));
        assert_eq!(calls.get(), 1);

        // Misaligned address is rejected before the range validator runs.
        let calls = Cell::new(0);
        let result = classify_placement_extension(
            &d,
            Some(DescriptorPlacementExtension {
                address: address + 16,
                size: required,
            }),
            |_, _| {
                calls.set(calls.get() + 1);
                true
            },
        );
        assert_eq!(result, Err(E_INVALIDARG));
        assert_eq!(calls.get(), 0);

        // Overflowing/out-of-range address is rejected before the validator runs.
        let calls = Cell::new(0);
        let result = classify_placement_extension(
            &d,
            Some(DescriptorPlacementExtension {
                address: u64::MAX - 31,
                size: required,
            }),
            |_, _| {
                calls.set(calls.get() + 1);
                true
            },
        );
        assert_eq!(result, Err(E_INVALIDARG));
        assert_eq!(calls.get(), 0);

        // Defensive invalid descriptor returns unplaced without validating.
        let calls = Cell::new(0);
        let result = classify_placement_extension(
            &desc(0),
            Some(DescriptorPlacementExtension { address, size: 0 }),
            |_, _| {
                calls.set(calls.get() + 1);
                true
            },
        );
        assert_eq!(result, Ok(None));
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn large_placement_geometry_matches_observed_shape() {
        let d = desc(1_245_184);
        let required = 0x260_0000u64;
        assert_eq!(required_placement_bytes(&d), Some(required));
        let address = 0x1234_0000u64;
        let result = classify_placement_extension(
            &d,
            Some(DescriptorPlacementExtension {
                address,
                size: required,
            }),
            |addr, len| addr as u64 == address && len as u64 == required,
        )
        .expect("valid geometry");
        let backing = result.expect("placed backing");
        assert_eq!(backing.address as u64, address);
        assert_eq!(backing.byte_len as u64, required);
        assert_eq!(backing.address % DESCRIPTOR_HANDLE_INCREMENT, 0);
        assert_eq!(backing.byte_len % DESCRIPTOR_HANDLE_INCREMENT, 0);
        assert_eq!(backing.byte_len / DESCRIPTOR_HANDLE_INCREMENT, 1_245_184);
        let last = backing.address + (1_245_184 - 1) * DESCRIPTOR_HANDLE_INCREMENT;
        assert_eq!(last % DESCRIPTOR_HANDLE_INCREMENT, 0);
        assert!(last < backing.address + backing.byte_len);
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    #[test]
    fn non_windows_platform_stubs_are_absent_and_false() {
        #[repr(C)]
        struct DescWithExtension {
            desc: D3D12_DESCRIPTOR_HEAP_DESC,
            address: u64,
            size: u64,
        }
        let stack = DescWithExtension {
            desc: desc(4),
            address: 0x2000_0000,
            size: 0x80,
        };
        let ptr = &stack.desc as *const D3D12_DESCRIPTOR_HEAP_DESC;
        assert_eq!(read_placement_extension(ptr), None);
        assert!(!validate_placement_range(0x1000, 32));
        assert!(!validate_placement_range(0x2000_0000, 0x80));
        assert_eq!(read_placement_extension(std::ptr::null()), None);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    mod windows_tests {
        use super::*;
        use std::ffi::c_void;

        const MEM_COMMIT_RESERVE: u32 = 0x3000;
        const MEM_RELEASE: u32 = 0x8000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(
                address: *mut c_void,
                size: usize,
                allocation_type: u32,
                protect: u32,
            ) -> *mut c_void;
            fn VirtualProtect(
                address: *mut c_void,
                size: usize,
                new_protect: u32,
                old_protect: *mut u32,
            ) -> i32;
            fn VirtualFree(address: *mut c_void, size: usize, free_type: u32) -> i32;
        }

        struct VirtualRegion {
            ptr: *mut c_void,
            size: usize,
        }

        impl VirtualRegion {
            fn new(size: usize) -> Self {
                assert_ne!(size, 0);
                // SAFETY: Public VirtualAlloc reserves and commits private RW pages.
                let ptr = unsafe {
                    VirtualAlloc(
                        std::ptr::null_mut(),
                        size,
                        MEM_COMMIT_RESERVE,
                        PAGE_READWRITE,
                    )
                };
                assert!(!ptr.is_null(), "VirtualAlloc failed");
                Self { ptr, size }
            }

            fn base(&self) -> usize {
                self.ptr as usize
            }

            fn protect(&self, protect: u32) {
                let mut old = 0u32;
                // SAFETY: `self.ptr` is a live committed allocation of `self.size` bytes.
                let ok = unsafe { VirtualProtect(self.ptr, self.size, protect, &mut old) };
                assert_ne!(ok, 0, "VirtualProtect({protect:#x}) failed");
            }
        }

        impl Drop for VirtualRegion {
            fn drop(&mut self) {
                let mut old = 0u32;
                // Restore RW before release so guard/no-access pages are never left behind.
                // SAFETY: `self.ptr` remains a valid allocation until VirtualFree below.
                unsafe {
                    VirtualProtect(self.ptr, self.size, PAGE_READWRITE, &mut old);
                    VirtualFree(self.ptr, 0, MEM_RELEASE);
                }
            }
        }

        #[repr(C)]
        struct DescWithExtension {
            desc: D3D12_DESCRIPTOR_HEAP_DESC,
            ext: DescriptorPlacementExtension,
        }

        fn synthetic_desc() -> D3D12_DESCRIPTOR_HEAP_DESC {
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: 0,
                num_descriptors: 4,
                flags: 1,
                node_mask: 0,
            }
        }

        #[test]
        fn real_probe_reads_stack_and_heap_extensions() {
            let expected = DescriptorPlacementExtension {
                address: 0x1234_5600,
                size: 0x80,
            };
            let stack = DescWithExtension {
                desc: synthetic_desc(),
                ext: expected,
            };
            assert_eq!(
                read_placement_extension(&stack.desc as *const _),
                Some(expected)
            );
            let heap = Box::new(DescWithExtension {
                desc: synthetic_desc(),
                ext: expected,
            });
            assert_eq!(
                read_placement_extension(&heap.desc as *const _),
                Some(expected)
            );
            assert_eq!(read_placement_extension(std::ptr::null()), None);
        }

        #[test]
        fn real_probe_refuses_unreadable_and_guard_extension_pages_without_faulting() {
            for protect in [PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
                let region = VirtualRegion::new(2 * 4096);
                let base = region.base();
                // Descriptor occupies the final 16 bytes of the first committed page.
                let desc_ptr = (base + 4096 - 16) as *mut D3D12_DESCRIPTOR_HEAP_DESC;
                // SAFETY: First page is RW; descriptor is written before the next page is
                // protected, and never read through a raw dereference afterwards.
                unsafe {
                    std::ptr::write(desc_ptr, synthetic_desc());
                }
                let mut old = 0u32;
                // SAFETY: Second page is part of the live allocation; protect it in place.
                let ok = unsafe {
                    VirtualProtect((base + 4096) as *mut c_void, 4096, protect, &mut old)
                };
                assert_ne!(ok, 0);
                assert_eq!(read_placement_extension(desc_ptr), None);
            }
        }

        #[test]
        fn real_probe_handles_extension_straddling_two_readable_pages() {
            let region = VirtualRegion::new(2 * 4096);
            let base = region.base();
            // Descriptor at last 24 bytes of page one, extension straddles page boundary.
            let desc_addr = base + 4096 - 24;
            let d = synthetic_desc();
            let address = 0x2222_4400u64;
            let size = 0x80u64;
            // SAFETY: Both pages are committed RW private memory; unaligned writes stay in
            // the allocation.
            unsafe {
                std::ptr::write_unaligned(desc_addr as *mut D3D12_DESCRIPTOR_HEAP_DESC, d);
                std::ptr::write_unaligned((desc_addr + 16) as *mut u64, address);
                std::ptr::write_unaligned((desc_addr + 24) as *mut u64, size);
            }
            assert_eq!(
                read_placement_extension(desc_addr as *const D3D12_DESCRIPTOR_HEAP_DESC),
                Some(DescriptorPlacementExtension { address, size })
            );
        }

        #[test]
        fn real_range_validator_rejects_non_writable_and_guard_pages() {
            let size = 0x80usize;
            let region = VirtualRegion::new(4096);
            let addr = region.base();
            assert!(validate_placement_range(addr, size));

            for protect in [
                PAGE_NOACCESS,
                PAGE_READONLY,
                PAGE_EXECUTE,
                PAGE_EXECUTE_READ,
                PAGE_READWRITE | PAGE_GUARD,
                PAGE_READONLY | PAGE_GUARD,
            ] {
                region.protect(protect);
                assert!(
                    !validate_placement_range(addr, size),
                    "protect={protect:#x} must reject"
                );
            }
            region.protect(PAGE_READWRITE);
            assert!(validate_placement_range(addr, size));

            // Zero/empty/overflow reject before querying.
            assert!(!validate_placement_range(0, size));
            assert!(!validate_placement_range(addr, 0));
            assert!(!validate_placement_range(usize::MAX, 2));

            // A range crossing into an unreadable second page rejects as a whole.
            let two_pages = VirtualRegion::new(2 * 4096);
            let base = two_pages.base();
            let mut old = 0u32;
            // SAFETY: Second page belongs to the live allocation.
            let ok = unsafe {
                VirtualProtect((base + 4096) as *mut c_void, 4096, PAGE_NOACCESS, &mut old)
            };
            assert_ne!(ok, 0);
            assert!(validate_placement_range(base, 0x80));
            assert!(!validate_placement_range(base + 4096 - 0x40, 0x80));
        }

        #[test]
        fn read_guest_bytes_reads_valid_and_rejects_guard_and_noaccess_boundaries() {
            let mut payload = [0u8; 64];
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte = (i as u8).wrapping_mul(3).wrapping_add(1);
            }
            assert_eq!(
                read_guest_bytes::<64>(payload.as_ptr() as usize),
                Some(payload)
            );
            assert_eq!(read_guest_bytes::<64>(0), None);
            assert_eq!(read_guest_bytes::<64>(usize::MAX - 16), None);

            // Straddling two committed readable pages succeeds.
            let two_pages = VirtualRegion::new(2 * 4096);
            let straddle_addr = two_pages.base() + 4096 - 56;
            // SAFETY: Both pages are committed RW; 64 bytes stay within the 2-page region.
            unsafe {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), straddle_addr as *mut u8, 64);
            }
            assert_eq!(read_guest_bytes::<64>(straddle_addr), Some(payload));

            // Making the second page PAGE_NOACCESS or PAGE_GUARD rejects without faulting.
            for protect in [PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
                let mut old = 0u32;
                // SAFETY: Second page belongs to the live allocation.
                let ok = unsafe {
                    VirtualProtect(
                        (two_pages.base() + 4096) as *mut c_void,
                        4096,
                        protect,
                        &mut old,
                    )
                };
                assert_ne!(ok, 0);
                assert_eq!(read_guest_bytes::<64>(straddle_addr), None);
                // First 56 bytes on the readable page remain readable.
                assert_eq!(
                    read_guest_bytes::<56>(straddle_addr),
                    Some(payload[..56].try_into().unwrap())
                );
            }
        }
    }

    #[cfg(unix)]
    mod unix_tests {
        use super::*;
        use std::ffi::{c_int, c_void};

        const PROT_NONE: c_int = 0;
        const PROT_READ: c_int = 1;
        const PROT_WRITE: c_int = 2;
        const MAP_PRIVATE: c_int = 0x02;
        #[cfg(target_os = "linux")]
        const MAP_ANONYMOUS: c_int = 0x20;
        #[cfg(target_os = "macos")]
        const MAP_ANONYMOUS: c_int = 0x1000;

        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: isize,
            ) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
            fn munmap(addr: *mut c_void, len: usize) -> c_int;
            fn sysconf(name: c_int) -> isize;
        }

        #[cfg(target_os = "linux")]
        const SC_PAGESIZE: c_int = 30;
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: c_int = 29;

        #[test]
        fn read_guest_bytes_reads_valid_and_rejects_prot_none_boundary() {
            let mut payload = [0u8; 64];
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte = (i as u8).wrapping_mul(5).wrapping_add(7);
            }
            assert_eq!(
                read_guest_bytes::<64>(payload.as_ptr() as usize),
                Some(payload)
            );
            assert_eq!(read_guest_bytes::<64>(0), None);
            assert_eq!(read_guest_bytes::<64>(usize::MAX - 16), None);

            // SAFETY: Standard POSIX `sysconf(_SC_PAGESIZE)` returns the system page size.
            let page_size = unsafe { sysconf(SC_PAGESIZE) } as usize;
            assert!(page_size >= 4096);
            // SAFETY: Anonymous private RW mapping of two pages.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    2 * page_size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(ptr, usize::MAX as *mut c_void);

            let base = ptr as usize;
            let straddle_addr = base + page_size - 56;
            // SAFETY: Both pages are RW; 64 bytes stay within the mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), straddle_addr as *mut u8, 64);
            }
            assert_eq!(read_guest_bytes::<64>(straddle_addr), Some(payload));

            // SAFETY: Second page belongs to the mapping; mark unreadable.
            let ok = unsafe { mprotect((base + page_size) as *mut c_void, page_size, PROT_NONE) };
            assert_eq!(ok, 0);
            assert_eq!(read_guest_bytes::<64>(straddle_addr), None);
            assert_eq!(
                read_guest_bytes::<56>(straddle_addr),
                Some(payload[..56].try_into().unwrap())
            );

            // SAFETY: Unmap the 2-page region allocated above.
            let unmapped = unsafe { munmap(ptr, 2 * page_size) };
            assert_eq!(unmapped, 0);
        }
    }
}
