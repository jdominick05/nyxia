use super::*;
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::LooseDirVfs;

#[test]
fn pin_virtual_range_blocks_decommit_release_and_unreadable_protect_until_drop() {
    let dir = std::env::temp_dir().join(format!("nyxia-pin-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let base = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0, "commit 8 KiB");
    let pin = kernel
        .pin_virtual_range(base, 4096)
        .expect("pin first committed page");

    assert!(!kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(kernel.virtual_protect(base, 4096, PAGE_NOACCESS).is_err());
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        kernel
            .virtual_protect(base, 4096, PAGE_READWRITE | PAGE_GUARD)
            .is_err()
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    // Non-overlapping page remains mutable; dropping the pin unblocks the first page.
    assert!(
        kernel
            .virtual_protect(base + 4096, 4096, PAGE_READONLY)
            .is_ok()
    );
    assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_ok());

    drop(pin);
    assert!(kernel.virtual_protect(base, 4096, PAGE_NOACCESS).is_ok());
    assert!(kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pin_virtual_range_blocks_recommit_unreadable_protect_until_drop() {
    let dir = std::env::temp_dir().join(format!("nyxia-pin-recommit-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let base = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    assert_ne!(base, 0, "commit 8 KiB");
    let pin = kernel
        .pin_virtual_range(base, 4096)
        .expect("pin first committed page");

    // Recommit revoking readability on the pinned page must fail closed.
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_NOACCESS),
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    // Non-overlapping page remains mutable; readable recommit on pinned page succeeds.
    assert_eq!(
        kernel.virtual_alloc(base + 4096, 4096, MEM_COMMIT, PAGE_NOACCESS),
        base + 4096
    );
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READONLY),
        base
    );

    // Dropping the pin unblocks unreadable recommit.
    drop(pin);
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_NOACCESS),
        base
    );
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
        base
    );
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pin_virtual_range_writable_rejects_readonly_uncommitted_and_blocks_revoke_until_drop() {
    let dir = std::env::temp_dir().join(format!("nyxia-pin-writable-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
    let kernel = KernelContext::new(vfs, default_memory().into(), default_clock().into());

    let base = kernel.virtual_alloc(0, 12288, MEM_RESERVE, PAGE_NOACCESS);
    assert_ne!(base, 0);
    // Uncommitted pages cannot be writable-pinned.
    assert!(kernel.pin_virtual_range_writable(base, 4096).is_none());

    // Commit first page RW, second page RO, third page stays uncommitted.
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READWRITE),
        base
    );
    assert_eq!(
        kernel.virtual_alloc(base + 4096, 4096, MEM_COMMIT, PAGE_READONLY),
        base + 4096
    );
    assert!(
        kernel
            .pin_virtual_range_writable(base + 4096, 4096)
            .is_none()
    );
    assert!(kernel.pin_virtual_range_writable(base, 8192).is_none());

    let pin = kernel
        .pin_virtual_range_writable(base, 4096)
        .expect("pin committed RW page");

    // While held, decommit, release, VirtualProtect(RO), and recommit(RO) all fail closed.
    assert!(!kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(!kernel.virtual_free(base, 0, MEM_RELEASE));
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_err());
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert_eq!(
        kernel.virtual_alloc(base, 4096, MEM_COMMIT, PAGE_READONLY),
        0
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
    assert!(
        kernel
            .virtual_protect(base, 4096, PAGE_READWRITE | PAGE_GUARD)
            .is_err()
    );
    assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);

    // Another writable protection (PAGE_EXECUTE_READWRITE) remains allowed.
    assert!(
        kernel
            .virtual_protect(base, 4096, PAGE_EXECUTE_READWRITE)
            .is_ok()
    );

    // After drop, VirtualProtect(RO) and VirtualFree succeed.
    drop(pin);
    assert!(kernel.virtual_protect(base, 4096, PAGE_READONLY).is_ok());
    assert!(kernel.virtual_free(base, 4096, MEM_DECOMMIT));
    assert!(kernel.virtual_free(base, 0, MEM_RELEASE));

    let _ = std::fs::remove_dir_all(&dir);
}
