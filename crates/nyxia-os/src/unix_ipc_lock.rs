//! Advisory file lock and socket-identity guard for Linux and macOS `AF_UNIX` local IPC.
//!
//! Serializes stale-socket probe/unlink/bind and guarded socket removal across concurrent
//! threads and processes using a sibling mode-`0600`, non-symlink `<name>.lock` file in the same
//! directory as `<name>.sock`.
//!
//! - Uses `libc::flock(LOCK_EX)` (supported on Linux and macOS under Rust 1.88, without waiting
//!   for `std::fs::File::lock` from Rust 1.89). Because `flock` binds to the open file
//!   description, both separate processes and separate threads in the same process serialize on
//!   independent `open()` calls, and the kernel releases the lock automatically if the holder
//!   exits or is killed.
//! - The lock file itself is never unlinked during normal operation so concurrent openers always
//!   synchronize on the same inode; after acquiring `flock`, `acquire` re-checks that the locked
//!   descriptor still matches `lstat(lock_path)`.

use std::fs::{self, File, OpenOptions, Permissions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

use crate::error::{OsError, OsResult};

/// Maximum open-lock-verify retries if an external actor unlinks or replaces the lock file while
/// we wait for `flock`.
const MAX_LOCK_ACQUIRE_ATTEMPTS: usize = 8;

/// Filesystem identity (`st_dev`, `st_ino`) of a bound `AF_UNIX` socket directory entry.
///
/// Captured via `lstat` (`fs::symlink_metadata`) rather than `fstat` on the socket descriptor,
/// because `fstat` on a Unix socket fd reports `sockfs` on Linux and zeroes on macOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SocketIdentity {
    dev: u64,
    ino: u64,
}

impl SocketIdentity {
    #[must_use]
    pub(crate) fn from_metadata(meta: &fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
        }
    }
}

/// Exclusive advisory `flock` guard held across socket probe/unlink/bind and guarded removal.
///
/// Dropping this guard closes the underlying file descriptor, which releases the `flock` lock
/// atomically in the kernel.
pub(crate) struct SocketLockGuard {
    _file: File,
}

impl SocketLockGuard {
    /// Open `lock_path` without following symlinks, enforce owner-only `0600` permissions, and
    /// block until an exclusive `flock` is held on the live inode at `lock_path`.
    pub(crate) fn acquire(lock_path: &Path, euid: libc::uid_t) -> OsResult<Self> {
        for _ in 0..MAX_LOCK_ACQUIRE_ATTEMPTS {
            let file = open_lock_file(lock_path, euid)?;
            flock_exclusive(file.as_raw_fd())?;
            if locked_file_matches_path(&file, lock_path)? {
                return Ok(Self { _file: file });
            }
        }
        Err(OsError::Io(io::Error::other(
            "local IPC lock file was repeatedly replaced while acquiring",
        )))
    }

    /// Non-blocking attempt to acquire the advisory lock on `lock_path` (`LOCK_EX | LOCK_NB`).
    ///
    /// Returns `Ok(None)` when another open file description currently holds the lock.
    #[cfg(test)]
    pub(crate) fn try_acquire(lock_path: &Path, euid: libc::uid_t) -> OsResult<Option<Self>> {
        for _ in 0..MAX_LOCK_ACQUIRE_ATTEMPTS {
            let file = open_lock_file(lock_path, euid)?;
            if !try_flock_exclusive(file.as_raw_fd())? {
                return Ok(None);
            }
            if locked_file_matches_path(&file, lock_path)? {
                return Ok(Some(Self { _file: file }));
            }
        }
        Err(OsError::Io(io::Error::other(
            "local IPC lock file was repeatedly replaced while acquiring",
        )))
    }
}

/// Remove `sock_path` only if `lstat` still reports a non-symlink socket with `expected`
/// `(st_dev, st_ino)`. Callers must hold [`SocketLockGuard`] for the matching lock file.
pub(crate) fn remove_socket_if_matches_locked(sock_path: &Path, expected: SocketIdentity) {
    if let Ok(meta) = fs::symlink_metadata(sock_path)
        && !meta.file_type().is_symlink()
        && meta.file_type().is_socket()
        && SocketIdentity::from_metadata(&meta) == expected
    {
        let _ = fs::remove_file(sock_path);
    }
}

fn open_lock_file(lock_path: &Path, euid: libc::uid_t) -> OsResult<File> {
    // `std::fs::OpenOptions` sets `O_CLOEXEC` on Unix automatically. `O_NOFOLLOW` refuses both
    // live and dangling symlinks with `ELOOP`, and `O_NONBLOCK` prevents blocking if a FIFO was
    // placed at `lock_path`.
    let file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(lock_path)
    {
        Ok(file) => file,
        Err(err) if err.raw_os_error() == Some(libc::ELOOP) => {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "local IPC lock file must not be a symlink",
            )));
        }
        Err(err) if err.raw_os_error() == Some(libc::EISDIR) => {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "local IPC lock path is not a regular file",
            )));
        }
        Err(err) => return Err(OsError::Io(err)),
    };

    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC lock path is not a regular file",
        )));
    }
    if meta.uid() != euid {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC lock file is not owned by the current user",
        )));
    }
    if (meta.mode() & 0o777) != 0o600 {
        file.set_permissions(Permissions::from_mode(0o600))?;
        let recheck = file.metadata()?;
        if !recheck.file_type().is_file()
            || recheck.uid() != euid
            || (recheck.mode() & 0o777) != 0o600
        {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "local IPC lock file failed 0600 permission verification",
            )));
        }
    }
    Ok(file)
}

fn flock_exclusive(fd: libc::c_int) -> OsResult<()> {
    loop {
        // SAFETY: `fd` is a live file descriptor owned by `File` for the duration of this call.
        if unsafe { libc::flock(fd, libc::LOCK_EX) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(OsError::Io(err));
    }
}

#[cfg(test)]
fn try_flock_exclusive(fd: libc::c_int) -> OsResult<bool> {
    loop {
        // SAFETY: `fd` is a live file descriptor owned by `File` for the duration of this call.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        let raw = err.raw_os_error().unwrap_or(0);
        if raw == libc::EINTR {
            continue;
        }
        if raw == libc::EWOULDBLOCK || raw == libc::EAGAIN {
            return Ok(false);
        }
        return Err(OsError::Io(err));
    }
}

fn locked_file_matches_path(file: &File, lock_path: &Path) -> OsResult<bool> {
    let fd_meta = file.metadata()?;
    match fs::symlink_metadata(lock_path) {
        Ok(path_meta) => {
            if path_meta.file_type().is_symlink() {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "local IPC lock file must not be a symlink",
                )));
            }
            if !path_meta.file_type().is_file() {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "local IPC lock path is not a regular file",
                )));
            }
            Ok(path_meta.dev() == fd_meta.dev() && path_meta.ino() == fd_meta.ino())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(OsError::Io(err)),
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use std::fs::DirBuilder;
    use std::os::unix::fs::{DirBuilderExt, symlink};
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    use crate::test_wait::BoundedGate;

    use super::*;

    static NEXT_LOCK_DIR_ID: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(tag: &str) -> Self {
            let seq = NEXT_LOCK_DIR_ID.fetch_add(1, Ordering::Relaxed);
            // Keep the path short under `/tmp` so `UnixListener::bind` stays well below
            // macOS's 104-byte `sun_path` limit even when `$TMPDIR` is deep.
            let path = PathBuf::from(format!("/tmp/nxl-{}-{tag}-{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            DirBuilder::new()
                .mode(0o700)
                .create(&path)
                .expect("create mode-0700 temp test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn current_euid() -> libc::uid_t {
        // SAFETY: `geteuid` takes no arguments and cannot fail.
        unsafe { libc::geteuid() }
    }

    #[test]
    fn lock_file_enforces_0600_and_tightens_existing_permissions() {
        let dir = TempTestDir::new("perms");
        let lock_path = dir.path().join("chan.lock");
        let euid = current_euid();

        let guard = SocketLockGuard::acquire(&lock_path, euid).expect("acquire new lock");
        let meta = fs::symlink_metadata(&lock_path).expect("stat lock file");
        assert!(!meta.file_type().is_symlink());
        assert!(meta.file_type().is_file());
        assert_eq!(meta.uid(), euid);
        assert_eq!(meta.mode() & 0o777, 0o600);
        drop(guard);

        fs::set_permissions(&lock_path, Permissions::from_mode(0o644))
            .expect("widen lock permissions for regression test");
        let guard2 = SocketLockGuard::acquire(&lock_path, euid).expect("re-acquire lock");
        let tightened = fs::symlink_metadata(&lock_path).expect("re-stat lock file");
        assert_eq!(
            tightened.mode() & 0o777,
            0o600,
            "lock acquisition must tighten existing lock file back to 0600"
        );
        drop(guard2);
    }

    #[test]
    fn lock_file_refuses_symlinks_dangling_and_live_and_directories() {
        let dir = TempTestDir::new("symlink");
        let euid = current_euid();

        // 1. Symlink to an existing regular file.
        let target = dir.path().join("real.txt");
        fs::write(&target, b"keep").expect("create target file");
        let live_link = dir.path().join("live.lock");
        symlink(&target, &live_link).expect("create live symlink");
        let err = SocketLockGuard::acquire(&live_link, euid)
            .err()
            .expect("must refuse live symlink lock path");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::PermissionDenied),
            "expected PermissionDenied for live symlink, got {err:?}"
        );

        // 2. Dangling symlink (target does not exist).
        let missing_target = dir.path().join("missing.txt");
        let dangling_link = dir.path().join("dangling.lock");
        symlink(&missing_target, &dangling_link).expect("create dangling symlink");
        let err = SocketLockGuard::acquire(&dangling_link, euid)
            .err()
            .expect("must refuse dangling symlink lock path");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::PermissionDenied),
            "expected PermissionDenied for dangling symlink, got {err:?}"
        );
        assert!(
            !missing_target.exists(),
            "dangling symlink target must never be created"
        );

        // 3. Directory at lock path.
        let dir_lock = dir.path().join("dir.lock");
        fs::create_dir(&dir_lock).expect("create directory at lock path");
        let err = SocketLockGuard::acquire(&dir_lock, euid)
            .err()
            .expect("must refuse directory at lock path");
        assert!(
            matches!(err, OsError::Io(ref io_err) if io_err.kind() == io::ErrorKind::PermissionDenied),
            "expected PermissionDenied for directory lock path, got {err:?}"
        );
    }

    #[test]
    fn lock_guard_serializes_concurrent_openers_and_releases_on_drop() {
        let dir = TempTestDir::new("serial");
        let lock_path = dir.path().join("chan.lock");
        let euid = current_euid();

        let guard1 = SocketLockGuard::acquire(&lock_path, euid).expect("first acquire");
        assert!(
            SocketLockGuard::try_acquire(&lock_path, euid)
                .expect("try_acquire while held")
                .is_none(),
            "second independent opener must see the flock held"
        );

        let waiter_entered = BoundedGate::new();
        let waiter_acquired = BoundedGate::new();
        let release_waiter = BoundedGate::new();
        let _release_guard = release_waiter.release_guard();

        let bg_path = lock_path.clone();
        let bg_entered = Arc::clone(&waiter_entered);
        let bg_acquired = Arc::clone(&waiter_acquired);
        let bg_release = Arc::clone(&release_waiter);
        let handle = thread::spawn(move || {
            let _acq_guard = bg_acquired.release_guard();
            bg_entered.release();
            let guard2 = SocketLockGuard::acquire(&bg_path, euid).expect("second acquire");
            bg_acquired.release();
            bg_release.wait("hold second lock until main thread verifies");
            drop(guard2);
        });

        waiter_entered.wait("waiter thread entered");
        assert!(
            !waiter_acquired.is_released(),
            "waiter must not acquire lock while first guard is held"
        );
        drop(guard1);

        waiter_acquired.wait("waiter must acquire immediately after first guard drops");
        assert!(
            SocketLockGuard::try_acquire(&lock_path, euid)
                .expect("try_acquire while waiter holds lock")
                .is_none(),
            "waiter must now hold the exclusive flock"
        );

        release_waiter.release();
        handle.join().expect("waiter thread should join");

        assert!(
            SocketLockGuard::try_acquire(&lock_path, euid)
                .expect("try_acquire after waiter drops")
                .is_some(),
            "lock must be free once waiter drops its guard"
        );
    }

    #[test]
    fn remove_socket_if_matches_locked_only_removes_matching_identity() {
        let dir = TempTestDir::new("id");
        let sock_path = dir.path().join("chan.sock");
        let parked_path = dir.path().join("chan-old.sock");
        let lock_path = dir.path().join("chan.lock");
        let euid = current_euid();

        let _lock = SocketLockGuard::acquire(&lock_path, euid).expect("acquire lock");
        let l1 = UnixListener::bind(&sock_path).expect("bind first socket");
        let id1 = SocketIdentity::from_metadata(
            &fs::symlink_metadata(&sock_path).expect("stat first socket"),
        );

        // Move first socket aside so its inode stays allocated, then bind a second socket.
        fs::rename(&sock_path, &parked_path).expect("rename first socket aside");
        let l2 = UnixListener::bind(&sock_path).expect("bind second socket");
        let id2 = SocketIdentity::from_metadata(
            &fs::symlink_metadata(&sock_path).expect("stat second socket"),
        );
        assert_ne!(id1, id2, "replacement socket must have a distinct identity");

        // Attempting removal with the old identity must leave the new socket intact.
        remove_socket_if_matches_locked(&sock_path, id1);
        let after_mismatch = fs::symlink_metadata(&sock_path).expect("second socket must remain");
        assert_eq!(SocketIdentity::from_metadata(&after_mismatch), id2);

        // Attempting removal with the matching identity removes the socket.
        remove_socket_if_matches_locked(&sock_path, id2);
        assert!(
            !sock_path.exists(),
            "matching socket identity must be removed"
        );

        drop(l2);
        drop(l1);
    }
}
