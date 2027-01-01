//! Whether the host lets this process read or write a range of its own address space.

/// Lowest address that may belong to user space (above the 64 KiB null guard zone).
pub const USER_SPACE_START: usize = 0x1_0000;

/// Exclusive upper bound of user-space addresses on this system and architecture.
///
/// - Linux `x86_64`: 5-level paging (`LA57`, `1 << 56`); 4-level kernels leave addresses at or
///   above `1 << 47` unmapped, which [`range_access`] refuses.
/// - Linux `aarch64`: 52-bit `LVA`/`LPA2` (`1 << 52`); 48-bit kernels leave addresses at or
///   above `1 << 48` unmapped, which [`range_access`] refuses.
/// - Windows (`x86_64`, `aarch64`) and macOS `x86_64`: 128 TiB (`1 << 47`).
/// - macOS `aarch64` (and other 64-bit targets): 48-bit (`1 << 48`).
pub const USER_SPACE_END: u64 = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    1u64 << 56
} else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    1u64 << 52
} else if cfg!(any(
    all(
        windows,
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    all(target_os = "macos", target_arch = "x86_64"),
)) {
    1u64 << 47
} else if cfg!(target_pointer_width = "64") {
    1u64 << 48
} else {
    1u64 << 32
};

/// Whether every byte of `[addr, addr + len)` lies within `[USER_SPACE_START, USER_SPACE_END)`
/// for this system and architecture.
///
/// Returns `false` for empty (`len == 0`) or overflowing ranges.
#[must_use]
pub const fn in_user_space(addr: usize, len: usize) -> bool {
    in_user_space_within(addr, len, USER_SPACE_END)
}

/// Pure range check against an explicit exclusive upper bound `end`.
#[must_use]
const fn in_user_space_within(addr: usize, len: usize, end: u64) -> bool {
    if len == 0 || addr < USER_SPACE_START {
        return false;
    }
    let Some(range_end) = addr.checked_add(len) else {
        return false;
    };
    (range_end as u64) <= end
}

/// `Some(true)` when every byte of `[addr, addr + len)` is mapped with the access asked for and
/// `Some(false)` when it is not. An empty, null or wrapping range is never accessible. `None` on
/// a host this has no query for (neither Windows nor Linux).
///
/// The answer describes the mappings at the time of the call and pins nothing.
#[must_use]
pub fn range_access(addr: usize, len: usize, writable: bool) -> Option<bool> {
    let Some(end) = addr.checked_add(len) else {
        return Some(false);
    };
    if addr == 0 || len == 0 {
        return Some(false);
    }
    query(addr, end, writable)
}

#[cfg(windows)]
fn query(addr: usize, end: usize, writable: bool) -> Option<bool> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
        VirtualQuery,
    };

    const WRITE: u32 =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let wanted = if writable {
        WRITE
    } else {
        WRITE | PAGE_READONLY | PAGE_EXECUTE_READ
    };
    let mut cursor = addr;
    while cursor < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `VirtualQuery` takes the address as a value and writes at most `size_of` bytes
        // into `info`.
        let written = unsafe {
            VirtualQuery(
                cursor as *const _,
                &raw mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        let mut next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        // A page made read only to learn of writes to it is still writable to its owner.
        if info.Protect == PAGE_READONLY
            && let Some(end) = crate::write_track::tracked_until(cursor)
        {
            info.Protect = PAGE_READWRITE;
            next = next.min(end);
        }
        if written == 0
            || info.State != MEM_COMMIT
            || info.Protect & PAGE_GUARD != 0
            || info.Protect & wanted == 0
            || next <= cursor
        {
            return Some(false);
        }
        cursor = next;
    }
    Some(true)
}

#[cfg(target_os = "linux")]
fn query(addr: usize, end: usize, writable: bool) -> Option<bool> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    Some(maps_cover(&maps, addr, end, writable))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn query(_addr: usize, _end: usize, _writable: bool) -> Option<bool> {
    None
}

/// Whether the ascending `/proc/<pid>/maps` text covers `[addr, end)` with the access asked for.
#[cfg(any(target_os = "linux", test))]
fn maps_cover(maps: &str, addr: usize, end: usize, writable: bool) -> bool {
    let mut cursor = addr;
    for line in maps.lines() {
        let mut fields = line.split_ascii_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Some((low, high)) = range.split_once('-') else {
            continue;
        };
        let (Ok(low), Ok(high)) = (
            usize::from_str_radix(low, 16),
            usize::from_str_radix(high, 16),
        ) else {
            continue;
        };
        if high <= cursor {
            continue;
        }
        let perms = perms.as_bytes();
        if low > cursor || perms.first() != Some(&b'r') || (writable && perms.get(1) != Some(&b'w'))
        {
            return false;
        }
        cursor = high;
        if cursor >= end {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{
        USER_SPACE_END, USER_SPACE_START, in_user_space, in_user_space_within, maps_cover,
        range_access,
    };

    static READ_ONLY: [u8; 16] = [7; 16];

    #[test]
    fn user_space_bounds_use_checked_arithmetic_and_follow_target() {
        assert!(!in_user_space(0, 1));
        assert!(!in_user_space(USER_SPACE_START, 0));
        assert!(!in_user_space(USER_SPACE_START - 1, 1));
        assert!(in_user_space(USER_SPACE_START, 1));
        assert!(in_user_space_within(USER_SPACE_START, 1, 1u64 << 32));
        assert!(!in_user_space(usize::MAX, 1));
        assert!(!in_user_space(usize::MAX - 7, 16));
        assert!(!in_user_space(USER_SPACE_START, usize::MAX));

        let local = 0u64;
        let stack_addr = std::ptr::from_ref(&local) as usize;
        assert!(in_user_space(stack_addr, size_of::<u64>()));

        #[cfg(target_pointer_width = "64")]
        {
            let end = USER_SPACE_END as usize;
            assert!(in_user_space(end - 1, 1));
            assert!(!in_user_space(end - 1, 2));
            assert!(!in_user_space(end, 1));

            // 48-bit Linux ARM64 stack/heap range above 1 << 47 and LA57 56-bit range.
            let arm64_high = 0x0000_ffff_0000_1000usize;
            assert!(!in_user_space_within(arm64_high, 16, 1u64 << 47));
            assert!(in_user_space_within(arm64_high, 16, 1u64 << 48));
            assert!(in_user_space_within(arm64_high, 16, 1u64 << 52));
            assert!(!in_user_space_within(1usize << 52, 1, 1u64 << 52));

            let la57_high = 0x0080_0000_0000_1000usize;
            assert!(!in_user_space_within(la57_high, 16, 1u64 << 52));
            assert!(in_user_space_within(la57_high, 16, 1u64 << 56));
            assert!(!in_user_space_within((1usize << 56) - 8, 16, 1u64 << 56));
            assert!(in_user_space_within((1usize << 56) - 16, 16, 1u64 << 56));
        }

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert_eq!(USER_SPACE_END, 1u64 << 56);
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        assert_eq!(USER_SPACE_END, 1u64 << 52);
        #[cfg(all(windows, any(target_arch = "x86_64", target_arch = "aarch64")))]
        assert_eq!(USER_SPACE_END, 1u64 << 47);
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        assert_eq!(USER_SPACE_END, 1u64 << 47);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(USER_SPACE_END, 1u64 << 48);
    }

    #[test]
    fn maps_text_is_walked_across_adjacent_ranges() {
        let maps = "1000-2000 r--p 0 00:00 0\n2000-3000 rw-p 0 00:00 0\n4000-5000 rw-p 0 00:00 0\n";
        assert!(maps_cover(maps, 0x1ff8, 0x2008, false));
        assert!(!maps_cover(maps, 0x1ff8, 0x2008, true));
        assert!(maps_cover(maps, 0x2000, 0x3000, true));
        assert!(!maps_cover(maps, 0x2ff8, 0x3008, false), "a gap");
        assert!(!maps_cover(maps, 0x500, 0x508, false), "below the first");
    }

    #[test]
    fn null_empty_and_wrapping_ranges_are_never_accessible() {
        assert_eq!(range_access(0, 8, false), Some(false));
        assert_eq!(range_access(0x1000, 0, false), Some(false));
        assert_eq!(range_access(usize::MAX - 3, 8, false), Some(false));
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn the_answer_follows_the_page_protection() {
        let mut value = 0u64;
        let stack = std::ptr::from_mut(&mut value) as usize;
        assert_eq!(range_access(stack, 8, true), Some(true));
        let read_only = READ_ONLY.as_ptr() as usize;
        assert_eq!(range_access(read_only, 16, false), Some(true));
        assert_eq!(range_access(read_only, 16, true), Some(false));
        assert_eq!(range_access(0x10, 8, false), Some(false));
    }
}
