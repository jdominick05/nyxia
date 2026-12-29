//! Linux UAPI constants and `#[repr(C)]` structures for `userfaultfd` asynchronous
//! write-protection and `/proc/self/pagemap` `PAGEMAP_SCAN`.
//!
//! Defined locally over the existing `libc` crate because `libc` omits these newer Linux
//! 5.11–6.7 constants and ioctl payload structs. Every definition cites its upstream
//! Linux UAPI header and is checked for exact size, alignment, and field offsets at
//! compile time.

use std::mem::{align_of, offset_of, size_of};

// ---------------------------------------------------------------------------
// ioctl encoding
//
// Source:
// - `include/uapi/asm-generic/ioctl.h` (used by x86_64, aarch64, x86, arm,
//   riscv64, loongarch64, s390x)
// - `arch/{powerpc,mips,sparc}/include/uapi/asm/ioctl.h` (13-bit size, 3-bit dir)
// ---------------------------------------------------------------------------

#[cfg(not(any(
    target_arch = "powerpc",
    target_arch = "powerpc64",
    target_arch = "mips",
    target_arch = "mips64",
    target_arch = "sparc",
    target_arch = "sparc64",
)))]
mod ioctl_bits {
    pub(super) const IOC_WRITE: u32 = 1;
    pub(super) const IOC_READ: u32 = 2;
    pub(super) const IOC_NRSHIFT: u32 = 0;
    pub(super) const IOC_TYPESHIFT: u32 = 8;
    pub(super) const IOC_SIZESHIFT: u32 = 16;
    pub(super) const IOC_DIRSHIFT: u32 = 30;
    pub(super) const IOC_SIZE_LIMIT: usize = 1 << 14;
}

#[cfg(any(
    target_arch = "powerpc",
    target_arch = "powerpc64",
    target_arch = "mips",
    target_arch = "mips64",
    target_arch = "sparc",
    target_arch = "sparc64",
))]
mod ioctl_bits {
    pub(super) const IOC_READ: u32 = 2;
    pub(super) const IOC_WRITE: u32 = 4;
    pub(super) const IOC_NRSHIFT: u32 = 0;
    pub(super) const IOC_TYPESHIFT: u32 = 8;
    pub(super) const IOC_SIZESHIFT: u32 = 16;
    pub(super) const IOC_DIRSHIFT: u32 = 29;
    pub(super) const IOC_SIZE_LIMIT: usize = 1 << 13;
}

const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> libc::Ioctl {
    assert!(size < ioctl_bits::IOC_SIZE_LIMIT);
    let raw = (dir << ioctl_bits::IOC_DIRSHIFT)
        | (ty << ioctl_bits::IOC_TYPESHIFT)
        | (nr << ioctl_bits::IOC_NRSHIFT)
        | ((size as u32) << ioctl_bits::IOC_SIZESHIFT);
    // Cast directly from `u32` so glibc (`c_ulong`) zero-extends instead of sign-extending,
    // while musl/android (`c_int`) preserves the exact 32-bit ioctl bit pattern.
    raw as libc::Ioctl
}

const fn ior<T>(ty: u32, nr: u32) -> libc::Ioctl {
    ioc(ioctl_bits::IOC_READ, ty, nr, size_of::<T>())
}

const fn iowr<T>(ty: u32, nr: u32) -> libc::Ioctl {
    ioc(
        ioctl_bits::IOC_READ | ioctl_bits::IOC_WRITE,
        ty,
        nr,
        size_of::<T>(),
    )
}

// ---------------------------------------------------------------------------
// userfaultfd UAPI
//
// Source: `include/uapi/linux/userfaultfd.h` (Linux 6.7+) and
// `userfaultfd(2)` / `ioctl_userfaultfd(2)`.
// ---------------------------------------------------------------------------

/// `UFFD_API` protocol version (`include/uapi/linux/userfaultfd.h`).
pub(super) const UFFD_API: u64 = 0xAA;

/// `UFFD_USER_MODE_ONLY` syscall flag (`include/uapi/linux/userfaultfd.h`, Linux 5.11+).
///
/// Permits unprivileged `userfaultfd(2)` creation when `vm.unprivileged_userfaultfd = 0`.
pub(super) const UFFD_USER_MODE_ONLY: libc::c_int = 1;

/// `UFFD_FEATURE_WP_UNPOPULATED` (`1 << 14`, `include/uapi/linux/userfaultfd.h`, Linux 6.4+).
pub(super) const UFFD_FEATURE_WP_UNPOPULATED: u64 = 1 << 14;

/// `UFFD_FEATURE_WP_ASYNC` (`1 << 15`, `include/uapi/linux/userfaultfd.h`, Linux 6.7+).
pub(super) const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;

/// `UFFDIO` ioctl magic type (`include/uapi/linux/userfaultfd.h`).
const UFFDIO_TYPE: u32 = 0xAA;
/// `_UFFDIO_REGISTER` ioctl ordinal (`include/uapi/linux/userfaultfd.h`).
const UFFDIO_REGISTER_NR: u32 = 0x00;
/// `_UFFDIO_UNREGISTER` ioctl ordinal (`include/uapi/linux/userfaultfd.h`).
const UFFDIO_UNREGISTER_NR: u32 = 0x01;
/// `_UFFDIO_API` ioctl ordinal (`include/uapi/linux/userfaultfd.h`).
const UFFDIO_API_NR: u32 = 0x3F;

/// `UFFDIO_API` (`_IOWR(UFFDIO, _UFFDIO_API, struct uffdio_api)`).
pub(super) const UFFDIO_API: libc::Ioctl = iowr::<UffdioApi>(UFFDIO_TYPE, UFFDIO_API_NR);
/// `UFFDIO_REGISTER` (`_IOWR(UFFDIO, _UFFDIO_REGISTER, struct uffdio_register)`).
pub(super) const UFFDIO_REGISTER: libc::Ioctl =
    iowr::<UffdioRegister>(UFFDIO_TYPE, UFFDIO_REGISTER_NR);
/// `UFFDIO_UNREGISTER` (`_IOR(UFFDIO, _UFFDIO_UNREGISTER, struct uffdio_range)`).
pub(super) const UFFDIO_UNREGISTER: libc::Ioctl =
    ior::<UffdioRange>(UFFDIO_TYPE, UFFDIO_UNREGISTER_NR);

/// `UFFDIO_REGISTER_MODE_WP` (`1 << 1`, `include/uapi/linux/userfaultfd.h`).
pub(super) const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;

/// Minimum ioctl bits expected back from `UFFDIO_API` (`_UFFDIO_REGISTER` | `_UFFDIO_UNREGISTER`).
pub(super) const UFFD_API_REQUIRED_IOCTLS: u64 =
    (1u64 << UFFDIO_REGISTER_NR) | (1u64 << UFFDIO_UNREGISTER_NR);

/// `struct uffdio_api` (`include/uapi/linux/userfaultfd.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct UffdioApi {
    pub api: u64,
    pub features: u64,
    pub ioctls: u64,
}

/// `struct uffdio_range` (`include/uapi/linux/userfaultfd.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct UffdioRange {
    pub start: u64,
    pub len: u64,
}

/// `struct uffdio_register` (`include/uapi/linux/userfaultfd.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct UffdioRegister {
    pub range: UffdioRange,
    pub mode: u64,
    pub ioctls: u64,
}

// ---------------------------------------------------------------------------
// PAGEMAP_SCAN UAPI
//
// Source: `include/uapi/linux/fs.h` (Linux 6.7+) and `PAGEMAP_SCAN(2const)` /
// `Documentation/admin-guide/mm/pagemap.rst`.
// ---------------------------------------------------------------------------

/// `PAGEMAP_SCAN` (`_IOWR('f', 16, struct pm_scan_arg)`, `include/uapi/linux/fs.h`).
pub(super) const PAGEMAP_SCAN: libc::Ioctl = iowr::<PmScanArg>(b'f' as u32, 16);

/// `PM_SCAN_WP_MATCHING` (`1 << 0`, `include/uapi/linux/fs.h`): write-protect matching pages.
pub(super) const PM_SCAN_WP_MATCHING: u64 = 1 << 0;

/// `PM_SCAN_CHECK_WPASYNC` (`1 << 1`, `include/uapi/linux/fs.h`): abort scan on non-WP-async VMAs.
pub(super) const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;

/// `PAGE_IS_WRITTEN` (`1 << 1`, `include/uapi/linux/fs.h`): page written since last WP reset.
pub(super) const PAGE_IS_WRITTEN: u64 = 1 << 1;

/// `PAGE_IS_PFNZERO` (`1 << 5`, `include/uapi/linux/fs.h`): page maps the shared read-only zero PFN.
pub(super) const PAGE_IS_PFNZERO: u64 = 1 << 5;

/// `struct page_region` (`include/uapi/linux/fs.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PageRegion {
    pub start: u64,
    pub end: u64,
    pub categories: u64,
}

/// `struct pm_scan_arg` (`include/uapi/linux/fs.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PmScanArg {
    pub size: u64,
    pub flags: u64,
    pub start: u64,
    pub end: u64,
    pub walk_end: u64,
    pub vec: u64,
    pub vec_len: u64,
    pub max_pages: u64,
    pub category_inverted: u64,
    pub category_mask: u64,
    pub category_anyof_mask: u64,
    pub return_mask: u64,
}

// ---------------------------------------------------------------------------
// Compile-time ABI layout and ioctl-encoding checks
// ---------------------------------------------------------------------------

const _: () = {
    // userfaultfd(2) flag non-overlap invariant (`fs/userfaultfd.c`).
    assert!((UFFD_USER_MODE_ONLY & (libc::O_CLOEXEC | libc::O_NONBLOCK)) == 0);

    // Exact struct sizes matching the Linux UAPI headers.
    assert!(size_of::<UffdioApi>() == 24);
    assert!(size_of::<UffdioRange>() == 16);
    assert!(size_of::<UffdioRegister>() == 32);
    assert!(size_of::<PageRegion>() == 24);
    assert!(size_of::<PmScanArg>() == 96);

    // Alignment matches `__u64` on both 64-bit (x86_64, aarch64) and 32-bit Linux targets.
    assert!(align_of::<UffdioApi>() == align_of::<u64>());
    assert!(align_of::<UffdioRange>() == align_of::<u64>());
    assert!(align_of::<UffdioRegister>() == align_of::<u64>());
    assert!(align_of::<PageRegion>() == align_of::<u64>());
    assert!(align_of::<PmScanArg>() == align_of::<u64>());

    // Field offsets for `struct uffdio_api`.
    assert!(offset_of!(UffdioApi, api) == 0);
    assert!(offset_of!(UffdioApi, features) == 8);
    assert!(offset_of!(UffdioApi, ioctls) == 16);

    // Field offsets for `struct uffdio_range`.
    assert!(offset_of!(UffdioRange, start) == 0);
    assert!(offset_of!(UffdioRange, len) == 8);

    // Field offsets for `struct uffdio_register`.
    assert!(offset_of!(UffdioRegister, range) == 0);
    assert!(offset_of!(UffdioRegister, mode) == 16);
    assert!(offset_of!(UffdioRegister, ioctls) == 24);

    // Field offsets for `struct page_region`.
    assert!(offset_of!(PageRegion, start) == 0);
    assert!(offset_of!(PageRegion, end) == 8);
    assert!(offset_of!(PageRegion, categories) == 16);

    // Field offsets for `struct pm_scan_arg`.
    assert!(offset_of!(PmScanArg, size) == 0);
    assert!(offset_of!(PmScanArg, flags) == 8);
    assert!(offset_of!(PmScanArg, start) == 16);
    assert!(offset_of!(PmScanArg, end) == 24);
    assert!(offset_of!(PmScanArg, walk_end) == 32);
    assert!(offset_of!(PmScanArg, vec) == 40);
    assert!(offset_of!(PmScanArg, vec_len) == 48);
    assert!(offset_of!(PmScanArg, max_pages) == 56);
    assert!(offset_of!(PmScanArg, category_inverted) == 64);
    assert!(offset_of!(PmScanArg, category_mask) == 72);
    assert!(offset_of!(PmScanArg, category_anyof_mask) == 80);
    assert!(offset_of!(PmScanArg, return_mask) == 88);
};

#[cfg(not(any(
    target_arch = "powerpc",
    target_arch = "powerpc64",
    target_arch = "mips",
    target_arch = "mips64",
    target_arch = "sparc",
    target_arch = "sparc64",
)))]
const _: () = {
    // Verified evaluated ioctl numbers on generic Linux (x86_64, aarch64, riscv64, ...).
    assert!(UFFDIO_API == 0xC018_AA3Fu32 as libc::Ioctl);
    assert!(UFFDIO_REGISTER == 0xC020_AA00u32 as libc::Ioctl);
    assert!(UFFDIO_UNREGISTER == 0x8010_AA01u32 as libc::Ioctl);
    assert!(PAGEMAP_SCAN == 0xC060_6610u32 as libc::Ioctl);
};
