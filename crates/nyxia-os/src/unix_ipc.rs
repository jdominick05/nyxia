//! Linux and macOS `AF_UNIX` stream socket implementation of [`LocalIpcListener`] and
//! [`LocalIpcStream`].
//!
//! Security properties:
//! - Socket lives inside a mode-`0700`, user-owned, non-symlink directory (`$XDG_RUNTIME_DIR/nyxia`
//!   on Linux, `$TMPDIR/nyxia-<euid>` on macOS, falling back to `/tmp/nyxia-<euid>` if unset or too
//!   long for `sun_path`).
//! - Socket file permissions are set to and verified as `0600`.
//! - Stale-socket probe (`ECONNREFUSED`), removal, and `bind()` are serialized by an exclusive
//!   advisory `flock` on a sibling mode-`0600`, non-symlink `<name>.lock` file in the same
//!   directory; the kernel releases that lock automatically if a holder is killed.
//! - Each bound listener records the socket entry's `(st_dev, st_ino)` and removes the path once
//!   in `close()` (and on `Drop` if not yet closed) only while `(st_dev, st_ino)` still match,
//!   under the same advisory lock.
//! - Every accepted peer is authenticated in the kernel before reading a byte (`SO_PEERCRED` on
//!   Linux, `getpeereid` on macOS); any user mismatch closes immediately without reply.
//! - Non-blocking descriptors + `poll()` over `(fd, self-pipe)` guarantee bounded timeouts and
//!   instant wakeup on `close()` from another thread.

use std::fs::{self, DirBuilder, Permissions};
use std::io;
use std::net::Shutdown;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::error::{OsError, OsResult};
use crate::ipc::{LocalIpcListener, LocalIpcStream, validate_ipc_name};
use crate::unix_ipc_lock::{SocketIdentity, SocketLockGuard, remove_socket_if_matches_locked};

/// Conservative maximum socket path length keeping headroom below macOS's 104-byte `sun_path`.
const MAX_UNIX_SOCK_PATH_BYTES: usize = 99;

/// Self-pipe wakeup primitive allowing `close(&self)` from another thread to interrupt `poll()`.
struct WakePipe {
    read_fd: OwnedFd,
    write_fd: OwnedFd,
    signaled: AtomicBool,
}

impl WakePipe {
    fn new() -> OsResult<Self> {
        let mut fds = [-1 as libc::c_int; 2];
        // SAFETY: `fds` has space for two `c_int` file descriptors.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        // SAFETY: Both descriptors were just created by `pipe` and are uniquely owned here.
        let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        // SAFETY: Same ownership guarantee for the write end.
        let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
        configure_wake_fd(read_fd.as_raw_fd())?;
        configure_wake_fd(write_fd.as_raw_fd())?;
        Ok(Self {
            read_fd,
            write_fd,
            signaled: AtomicBool::new(false),
        })
    }

    fn wake(&self) {
        if !self.signaled.swap(true, Ordering::AcqRel) {
            let byte: u8 = 1;
            // SAFETY: `write_fd` is a valid non-blocking pipe write end owned by `self`.
            let _ = unsafe {
                libc::write(
                    self.write_fd.as_raw_fd(),
                    (&byte as *const u8).cast::<libc::c_void>(),
                    1,
                )
            };
        }
    }

    fn is_woken(&self) -> bool {
        self.signaled.load(Ordering::Acquire)
    }

    fn read_raw_fd(&self) -> libc::c_int {
        self.read_fd.as_raw_fd()
    }
}

fn configure_wake_fd(fd: libc::c_int) -> OsResult<()> {
    // SAFETY: `F_GETFD` / `F_SETFD` take no pointers on a live fd owned by this process.
    let fd_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if fd_flags < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) } < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `F_GETFL` / `F_SETFL` take no pointers on a live fd owned by this process.
    let fl_flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if fl_flags < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFL, fl_flags | libc::O_NONBLOCK) } < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PollOutcome {
    Ready,
    TimedOut,
    Closed,
}

fn poll_fd_or_wake(
    fd: libc::c_int,
    events: libc::c_short,
    wake: &WakePipe,
    deadline: Option<Instant>,
) -> OsResult<PollOutcome> {
    loop {
        if wake.is_woken() {
            return Ok(PollOutcome::Closed);
        }
        let timeout_ms: libc::c_int = match deadline {
            None => -1,
            Some(limit) => {
                let remaining = limit.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Ok(PollOutcome::TimedOut);
                }
                let ms = remaining.as_millis();
                if ms == 0 {
                    1
                } else {
                    libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX)
                }
            }
        };

        let mut pfds = [
            libc::pollfd {
                fd,
                events,
                revents: 0,
            },
            libc::pollfd {
                fd: wake.read_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];

        // SAFETY: `pfds` holds two valid `pollfd` entries with live descriptors.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(OsError::Io(err));
        }
        if rc == 0 {
            return Ok(PollOutcome::TimedOut);
        }
        if wake.is_woken()
            || (pfds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
        {
            return Ok(PollOutcome::Closed);
        }
        if pfds[0].revents != 0 {
            return Ok(PollOutcome::Ready);
        }
    }
}

fn current_euid() -> libc::uid_t {
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    unsafe { libc::geteuid() }
}

fn candidate_socket_paths(name: &str) -> (PathBuf, PathBuf, PathBuf) {
    let euid = current_euid();
    let sock_name = format!("{name}.sock");
    let lock_name = format!("{name}.lock");
    let fallback_dir = PathBuf::from(format!("/tmp/nyxia-{euid}"));

    #[cfg(target_os = "linux")]
    let preferred_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("nyxia"));

    #[cfg(target_os = "macos")]
    let preferred_dir = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join(format!("nyxia-{euid}")));

    if let Some(dir) = preferred_dir {
        let sock = dir.join(&sock_name);
        if sock.as_os_str().as_bytes().len() <= MAX_UNIX_SOCK_PATH_BYTES {
            let lock = dir.join(&lock_name);
            return (dir, sock, lock);
        }
    }

    let sock = fallback_dir.join(&sock_name);
    let lock = fallback_dir.join(&lock_name);
    (fallback_dir, sock, lock)
}

fn verify_secure_dir(dir: &Path, euid: libc::uid_t) -> OsResult<()> {
    let meta = fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC socket directory must not be a symlink",
        )));
    }
    if !meta.is_dir() {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC socket directory path is not a directory",
        )));
    }
    if meta.uid() != euid {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC socket directory is not owned by the current user",
        )));
    }
    if (meta.mode() & 0o777) != 0o700 {
        fs::set_permissions(dir, Permissions::from_mode(0o700))?;
        let recheck = fs::symlink_metadata(dir)?;
        if recheck.file_type().is_symlink()
            || !recheck.is_dir()
            || recheck.uid() != euid
            || (recheck.mode() & 0o777) != 0o700
        {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "local IPC socket directory failed 0700 permission verification",
            )));
        }
    }
    Ok(())
}

fn ensure_secure_unix_dir(dir: &Path) -> OsResult<()> {
    let euid = current_euid();
    match fs::symlink_metadata(dir) {
        Ok(_) => verify_secure_dir(dir, euid),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            match DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {}
                Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(create_err) => return Err(OsError::Io(create_err)),
            }
            verify_secure_dir(dir, euid)
        }
        Err(err) => Err(OsError::Io(err)),
    }
}

#[cfg(target_os = "linux")]
fn verify_same_user_peer(stream: &UnixStream) -> OsResult<()> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: libc::uid_t::MAX,
        gid: libc::gid_t::MAX,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `stream.as_raw_fd()` is a live AF_UNIX stream socket and `cred`/`len` are valid.
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast::<libc::c_void>(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    if (len as usize) < std::mem::size_of::<libc::ucred>() {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "incomplete peer credentials",
        )));
    }
    if cred.uid != current_euid() {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC peer user mismatch",
        )));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn verify_same_user_peer(stream: &UnixStream) -> OsResult<()> {
    let mut peer_euid: libc::uid_t = libc::uid_t::MAX;
    let mut peer_egid: libc::gid_t = libc::gid_t::MAX;
    // SAFETY: `stream.as_raw_fd()` is a live AF_UNIX stream socket and output pointers are valid.
    let rc = unsafe { libc::getpeereid(stream.as_raw_fd(), &mut peer_euid, &mut peer_egid) };
    if rc != 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    if peer_euid != current_euid() {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC peer user mismatch",
        )));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn disable_sigpipe(stream: &UnixStream) -> OsResult<()> {
    let one: libc::c_int = 1;
    // SAFETY: Setting `SO_NOSIGPIPE` with a valid `c_int` value on a live socket fd.
    let rc = unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&one as *const libc::c_int).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    Ok(())
}

fn configure_bound_listener(
    listener: &UnixListener,
    sock_path: &Path,
    euid: libc::uid_t,
) -> Result<SocketIdentity, (OsError, Option<SocketIdentity>)> {
    let initial_meta = fs::symlink_metadata(sock_path).map_err(|err| (OsError::Io(err), None))?;
    if initial_meta.file_type().is_symlink()
        || !initial_meta.file_type().is_socket()
        || initial_meta.uid() != euid
    {
        return Err((
            OsError::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "local IPC socket failed ownership verification",
            )),
            None,
        ));
    }
    let socket_id = SocketIdentity::from_metadata(&initial_meta);

    if let Err(err) = fs::set_permissions(sock_path, Permissions::from_mode(0o600)) {
        return Err((OsError::Io(err), Some(socket_id)));
    }
    let meta =
        fs::symlink_metadata(sock_path).map_err(|err| (OsError::Io(err), Some(socket_id)))?;
    if meta.file_type().is_symlink()
        || !meta.file_type().is_socket()
        || meta.uid() != euid
        || (meta.mode() & 0o777) != 0o600
        || SocketIdentity::from_metadata(&meta) != socket_id
    {
        return Err((
            OsError::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "local IPC socket failed 0600 permission verification",
            )),
            Some(socket_id),
        ));
    }
    if let Err(err) = listener.set_nonblocking(true) {
        return Err((OsError::Io(err), Some(socket_id)));
    }
    Ok(socket_id)
}

/// Unix domain socket listener for Linux and macOS.
pub struct UnixLocalIpcListener {
    listener: UnixListener,
    wake: WakePipe,
    path: PathBuf,
    lock_path: PathBuf,
    socket_id: SocketIdentity,
    euid: libc::uid_t,
    unlink_once: Once,
    endpoint: String,
}

impl UnixLocalIpcListener {
    /// Bind a new `0600` Unix domain socket inside a `0700` user-owned directory.
    pub fn bind(name: &str) -> OsResult<Self> {
        Self::bind_inner(name, || {}, || {})
    }

    fn bind_inner(
        name: &str,
        before_lock: impl FnOnce(),
        after_stale_probe: impl FnOnce(),
    ) -> OsResult<Self> {
        validate_ipc_name(name)?;
        let (dir, sock_path, lock_path) = candidate_socket_paths(name);
        if sock_path.as_os_str().as_bytes().len() > MAX_UNIX_SOCK_PATH_BYTES {
            return Err(OsError::InvalidArgument(
                "resolved Unix socket path exceeds sun_path limit",
            ));
        }
        ensure_secure_unix_dir(&dir)?;
        let wake = WakePipe::new()?;

        let euid = current_euid();
        before_lock();
        let _lock = SocketLockGuard::acquire(&lock_path, euid)?;

        match fs::symlink_metadata(&sock_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink()
                    || !meta.file_type().is_socket()
                    || meta.uid() != euid
                {
                    return Err(OsError::Io(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "existing path at local IPC socket location is not a user-owned socket",
                    )));
                }
                match UnixStream::connect(&sock_path) {
                    Ok(live) => {
                        drop(live);
                        return Err(OsError::Io(io::Error::new(
                            io::ErrorKind::AddrInUse,
                            "local IPC endpoint already in use",
                        )));
                    }
                    Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                        after_stale_probe();
                        fs::remove_file(&sock_path)?;
                    }
                    Err(err) => return Err(OsError::Io(err)),
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(OsError::Io(err)),
        }

        let listener = UnixListener::bind(&sock_path)?;
        let socket_id = match configure_bound_listener(&listener, &sock_path, euid) {
            Ok(id) => id,
            Err((err, maybe_id)) => {
                drop(listener);
                if let Some(id) = maybe_id {
                    remove_socket_if_matches_locked(&sock_path, id);
                }
                return Err(err);
            }
        };
        drop(_lock);

        let endpoint = sock_path.to_string_lossy().into_owned();
        Ok(Self {
            listener,
            wake,
            path: sock_path,
            lock_path,
            socket_id,
            euid,
            unlink_once: Once::new(),
            endpoint,
        })
    }

    fn unlink_socket_if_owned(&self, after_lock: impl FnOnce()) {
        let Some(dir) = self.path.parent() else {
            return;
        };
        if verify_secure_dir(dir, self.euid).is_err() {
            return;
        }
        if let Ok(_lock) = SocketLockGuard::acquire(&self.lock_path, self.euid) {
            after_lock();
            remove_socket_if_matches_locked(&self.path, self.socket_id);
        }
    }

    fn close_inner(&self, after_lock: impl FnOnce()) {
        self.wake.wake();
        self.unlink_once.call_once_force(|_| {
            // SAFETY: `self.listener` remains open until `Drop::drop` finishes; `shutdown` on a
            // listening AF_UNIX socket stops new handshakes and drops queued backlog peers on
            // Linux (and returns harmless `ENOTCONN` on macOS). `wake.wake()` ran with `AcqRel`
            // strictly before this, so `accept()` observing `EINVAL` sees `wake.is_woken()`.
            let _ = unsafe { libc::shutdown(self.listener.as_raw_fd(), libc::SHUT_RDWR) };
            self.unlink_socket_if_owned(after_lock);
        });
    }
}

impl Drop for UnixLocalIpcListener {
    fn drop(&mut self) {
        self.close();
    }
}

impl LocalIpcListener for UnixLocalIpcListener {
    fn endpoint(&self) -> &str {
        &self.endpoint
    }

    fn accept(&self, timeout: Option<Duration>) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            if self.wake.is_woken() {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "local IPC listener closed",
                )));
            }
            match self.listener.accept() {
                Ok((stream, _addr)) => {
                    if self.wake.is_woken() {
                        let _ = stream.shutdown(Shutdown::Both);
                        drop(stream);
                        return Err(OsError::Io(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "local IPC listener closed",
                        )));
                    }
                    if verify_same_user_peer(&stream).is_err() {
                        // Drop mismatched peer silently without sending any reply.
                        let _ = stream.shutdown(Shutdown::Both);
                        drop(stream);
                        if timeout == Some(Duration::ZERO) {
                            return Ok(None);
                        }
                        continue;
                    }
                    let wrapped = UnixIpcStream::from_stream(stream)?;
                    return Ok(Some(Box::new(wrapped)));
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    if self.wake.is_woken() {
                        return Err(OsError::Io(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "local IPC listener closed",
                        )));
                    }
                    if timeout == Some(Duration::ZERO) {
                        return Ok(None);
                    }
                    match poll_fd_or_wake(
                        self.listener.as_raw_fd(),
                        libc::POLLIN,
                        &self.wake,
                        deadline,
                    )? {
                        PollOutcome::Ready => continue,
                        PollOutcome::TimedOut => return Ok(None),
                        PollOutcome::Closed => {
                            return Err(OsError::Io(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "local IPC listener closed",
                            )));
                        }
                    }
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
                    ) =>
                {
                    continue;
                }
                Err(err) => {
                    if self.wake.is_woken() {
                        return Err(OsError::Io(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "local IPC listener closed",
                        )));
                    }
                    return Err(OsError::Io(err));
                }
            }
        }
    }

    fn close(&self) {
        self.close_inner(|| {});
    }
}

/// Connected non-blocking Unix domain socket stream with per-operation timeouts and instant
/// cancellation on [`LocalIpcStream::close`].
pub struct UnixIpcStream {
    stream: UnixStream,
    wake: WakePipe,
}

#[derive(Debug)]
enum NonBlockingIoStep {
    Done(OsResult<usize>),
    Retry,
    Wait,
}

impl UnixIpcStream {
    fn from_stream(stream: UnixStream) -> OsResult<Self> {
        stream.set_nonblocking(true)?;
        #[cfg(target_os = "macos")]
        disable_sigpipe(&stream)?;
        let wake = WakePipe::new()?;
        Ok(Self { stream, wake })
    }

    fn closed_err() -> OsError {
        OsError::Io(io::Error::new(
            io::ErrorKind::Interrupted,
            "local IPC stream closed",
        ))
    }

    fn recv_once(&self, buf: &mut [u8]) -> NonBlockingIoStep {
        // SAFETY: `self.stream.as_raw_fd()` is a live non-blocking socket fd and `buf` is
        // writable for `buf.len()` bytes.
        let n = unsafe {
            libc::recv(
                self.stream.as_raw_fd(),
                buf.as_mut_ptr().cast::<libc::c_void>(),
                buf.len(),
                0,
            )
        };
        if n >= 0 {
            // `close()` calls `wake.wake()` (`AcqRel`) strictly before `shutdown(Shutdown::Both)`.
            // If `close()` ran after the loop's initial `is_woken()` check and before `recv()`,
            // local `SHUT_RDWR` makes `recv()` return `0`; map that to `Interrupted` rather than
            // clean peer EOF (`Ok(0)`).
            if n == 0 && self.wake.is_woken() {
                return NonBlockingIoStep::Done(Err(Self::closed_err()));
            }
            return NonBlockingIoStep::Done(Ok(n as usize));
        }
        let err = io::Error::last_os_error();
        let raw = err.raw_os_error().unwrap_or(0);
        if raw == libc::EINTR {
            return NonBlockingIoStep::Retry;
        }
        if raw == libc::EAGAIN || raw == libc::EWOULDBLOCK {
            return NonBlockingIoStep::Wait;
        }
        if self.wake.is_woken() {
            return NonBlockingIoStep::Done(Err(Self::closed_err()));
        }
        NonBlockingIoStep::Done(Err(OsError::Io(err)))
    }

    fn send_once(&self, buf: &[u8], flags: libc::c_int) -> NonBlockingIoStep {
        // SAFETY: `self.stream.as_raw_fd()` is a live non-blocking socket fd and `buf` is
        // readable for `buf.len()` bytes.
        let n = unsafe {
            libc::send(
                self.stream.as_raw_fd(),
                buf.as_ptr().cast::<libc::c_void>(),
                buf.len(),
                flags,
            )
        };
        if n >= 0 {
            return NonBlockingIoStep::Done(Ok(n as usize));
        }
        let err = io::Error::last_os_error();
        let raw = err.raw_os_error().unwrap_or(0);
        if raw == libc::EINTR {
            return NonBlockingIoStep::Retry;
        }
        if raw == libc::EAGAIN || raw == libc::EWOULDBLOCK {
            return NonBlockingIoStep::Wait;
        }
        // `close()` calls `wake.wake()` (`AcqRel`) strictly before `shutdown(Shutdown::Both)`.
        // If `close()` ran right before `send()`, local `SHUT_RDWR` causes `EPIPE` (or `ESHUTDOWN`
        // / `ECONNRESET`); map that to `Interrupted` rather than `BrokenPipe`.
        if self.wake.is_woken() {
            return NonBlockingIoStep::Done(Err(Self::closed_err()));
        }
        if raw == libc::EPIPE || raw == libc::ECONNRESET {
            return NonBlockingIoStep::Done(Err(OsError::Io(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "local IPC peer disconnected",
            ))));
        }
        NonBlockingIoStep::Done(Err(OsError::Io(err)))
    }
}

impl Drop for UnixIpcStream {
    fn drop(&mut self) {
        self.close();
    }
}

impl LocalIpcStream for UnixIpcStream {
    fn read(&self, buf: &mut [u8], timeout: Option<Duration>) -> OsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            if self.wake.is_woken() {
                return Err(Self::closed_err());
            }
            match self.recv_once(buf) {
                NonBlockingIoStep::Done(res) => return res,
                NonBlockingIoStep::Retry => continue,
                NonBlockingIoStep::Wait => {
                    match poll_fd_or_wake(
                        self.stream.as_raw_fd(),
                        libc::POLLIN,
                        &self.wake,
                        deadline,
                    )? {
                        PollOutcome::Ready => continue,
                        PollOutcome::TimedOut => {
                            return Err(OsError::Io(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "local IPC read timed out",
                            )));
                        }
                        PollOutcome::Closed => return Err(Self::closed_err()),
                    }
                }
            }
        }
    }

    fn write(&self, buf: &[u8], timeout: Option<Duration>) -> OsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let deadline = timeout.map(|d| Instant::now() + d);
        #[cfg(target_os = "linux")]
        let flags = libc::MSG_NOSIGNAL;
        #[cfg(not(target_os = "linux"))]
        let flags = 0;

        loop {
            if self.wake.is_woken() {
                return Err(Self::closed_err());
            }
            match self.send_once(buf, flags) {
                NonBlockingIoStep::Done(res) => return res,
                NonBlockingIoStep::Retry => continue,
                NonBlockingIoStep::Wait => {
                    match poll_fd_or_wake(
                        self.stream.as_raw_fd(),
                        libc::POLLOUT,
                        &self.wake,
                        deadline,
                    )? {
                        PollOutcome::Ready => continue,
                        PollOutcome::TimedOut => {
                            return Err(OsError::Io(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "local IPC write timed out",
                            )));
                        }
                        PollOutcome::Closed => return Err(Self::closed_err()),
                    }
                }
            }
        }
    }

    fn close(&self) {
        self.wake.wake();
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

/// Connect as a local client to a Unix domain socket bound by [`UnixLocalIpcListener::bind`].
pub fn connect_unix_local_ipc(name: &str) -> OsResult<UnixIpcStream> {
    validate_ipc_name(name)?;
    let (dir, sock_path, _) = candidate_socket_paths(name);
    let euid = current_euid();
    verify_secure_dir(&dir, euid)?;
    let meta = fs::symlink_metadata(&sock_path)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_socket() || meta.uid() != euid {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "local IPC socket is not a user-owned socket",
        )));
    }
    let stream = UnixStream::connect(&sock_path)?;
    UnixIpcStream::from_stream(stream)
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use std::os::unix::fs::symlink;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::thread;

    use crate::ipc::{read_exact_timeout, write_all_timeout};
    use crate::test_wait::{BoundedGate, DEFAULT_TIMEOUT};

    use super::*;

    static NEXT_UNIX_TEST_ID: AtomicU64 = AtomicU64::new(1);

    fn unique_unix_test_name(tag: &str) -> String {
        let seq = NEXT_UNIX_TEST_ID.fetch_add(1, Ordering::Relaxed);
        format!("nxu-{}-{tag}-{seq}", std::process::id())
    }

    struct FileCleanup(PathBuf);

    impl Drop for FileCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    /// Create a real stale `0600` AF_UNIX socket file (returning `ECONNREFUSED` on `connect`)
    /// simulating a killed process whose socket file stayed on disk.
    fn create_stale_socket(name: &str) -> (PathBuf, PathBuf) {
        let (dir, sock_path, lock_path) = candidate_socket_paths(name);
        ensure_secure_unix_dir(&dir).expect("ensure secure unix dir");
        let _ = fs::remove_file(&sock_path);
        let temp_listener = UnixListener::bind(&sock_path).expect("bind stale socket");
        fs::set_permissions(&sock_path, Permissions::from_mode(0o600)).expect("chmod stale socket");
        // Dropping `std::os::unix::net::UnixListener` closes the fd without unlinking the file.
        drop(temp_listener);
        (sock_path, lock_path)
    }

    fn assert_listener_serves_client(listener: &UnixLocalIpcListener, name: &str) {
        let client = connect_unix_local_ipc(name).expect("client should connect to live listener");
        write_all_timeout(&client, b"ok", DEFAULT_TIMEOUT).expect("client write");

        // Drain any 0-byte liveness probe connections queued by rejected `bind()` calls before
        // reading the real client payload.
        let mut buf = [0u8; 2];
        for _ in 0..8 {
            let server_stream = listener
                .accept(Some(DEFAULT_TIMEOUT))
                .expect("accept on live listener")
                .expect("client connection must arrive");
            match read_exact_timeout(server_stream.as_ref(), &mut buf, DEFAULT_TIMEOUT) {
                Ok(()) => {
                    assert_eq!(&buf, b"ok");
                    write_all_timeout(server_stream.as_ref(), b"hi", DEFAULT_TIMEOUT)
                        .expect("server reply");
                    let mut reply = [0u8; 2];
                    read_exact_timeout(&client, &mut reply, DEFAULT_TIMEOUT).expect("client read");
                    assert_eq!(&reply, b"hi");
                    return;
                }
                Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::UnexpectedEof => {
                    continue;
                }
                Err(other) => panic!("unexpected server read error: {other:?}"),
            }
        }
        panic!("did not receive client payload after draining liveness probes");
    }

    fn assert_raw_listener_serves_client(listener: &UnixListener, name: &str) {
        let client = connect_unix_local_ipc(name).expect("client should connect to raw listener");
        write_all_timeout(&client, b"ok", DEFAULT_TIMEOUT).expect("client write");

        let mut buf = [0u8; 2];
        for _ in 0..8 {
            let (mut accepted, _) = listener.accept().expect("raw listener accept");
            accepted
                .set_read_timeout(Some(DEFAULT_TIMEOUT))
                .expect("set read timeout");
            accepted
                .set_write_timeout(Some(DEFAULT_TIMEOUT))
                .expect("set write timeout");
            match io::Read::read_exact(&mut accepted, &mut buf) {
                Ok(()) => {
                    assert_eq!(&buf, b"ok");
                    io::Write::write_all(&mut accepted, b"hi").expect("raw listener write");
                    let mut reply = [0u8; 2];
                    read_exact_timeout(&client, &mut reply, DEFAULT_TIMEOUT).expect("client read");
                    assert_eq!(&reply, b"hi");
                    return;
                }
                Err(ref err) if err.kind() == io::ErrorKind::UnexpectedEof => continue,
                Err(other) => panic!("unexpected raw listener read error: {other:?}"),
            }
        }
        panic!("did not receive client payload on raw listener after draining liveness probes");
    }

    #[test]
    fn local_close_race_before_recv_and_send_returns_interrupted() {
        let (a, _peer) = UnixStream::pair().expect("UnixStream::pair");
        let stream = UnixIpcStream::from_stream(a).expect("UnixIpcStream::from_stream");
        #[cfg(target_os = "linux")]
        let send_flags = libc::MSG_NOSIGNAL;
        #[cfg(not(target_os = "linux"))]
        let send_flags = 0;

        // Reproduce the race window where thread B calls `close()` (wake + SHUT_RDWR) after
        // thread A passed the loop's initial `is_woken()` check and right before `recv`/`send`.
        stream.close();

        let mut buf = [0u8; 16];
        match stream.recv_once(&mut buf) {
            NonBlockingIoStep::Done(Err(OsError::Io(err))) => {
                assert_eq!(
                    err.kind(),
                    io::ErrorKind::Interrupted,
                    "local SHUT_RDWR must map to Interrupted, not {err:?}"
                );
            }
            other => panic!("expected Interrupted on recv after local close, got {other:?}"),
        }

        match stream.send_once(b"ping", send_flags) {
            NonBlockingIoStep::Done(Err(OsError::Io(err))) => {
                assert_eq!(
                    err.kind(),
                    io::ErrorKind::Interrupted,
                    "local SHUT_RDWR send must map to Interrupted, not {err:?}"
                );
            }
            other => panic!("expected Interrupted on send after local close, got {other:?}"),
        }

        // Genuine peer close without local `close()` must still report Ok(0) / BrokenPipe.
        let (c, peer_c) = UnixStream::pair().expect("UnixStream::pair");
        let stream_c = UnixIpcStream::from_stream(c).expect("UnixIpcStream::from_stream");
        drop(peer_c);

        match stream_c.recv_once(&mut buf) {
            NonBlockingIoStep::Done(Ok(0)) => {}
            other => panic!("expected clean EOF Ok(0) after peer close, got {other:?}"),
        }
        match stream_c.send_once(b"ping", send_flags) {
            NonBlockingIoStep::Done(Err(OsError::Io(err))) => {
                assert_eq!(
                    err.kind(),
                    io::ErrorKind::BrokenPipe,
                    "peer close send must remain BrokenPipe, got {err:?}"
                );
            }
            other => panic!("expected BrokenPipe on send after peer close, got {other:?}"),
        }
    }

    #[test]
    fn stale_socket_race_first_session_holds_lock_and_second_gets_addr_in_use() {
        let name = unique_unix_test_name("stale-a");
        let (sock_path, lock_path) = create_stale_socket(&name);
        let _cleanup_lock = FileCleanup(lock_path.clone());
        let euid = current_euid();

        let a_after_probe = BoundedGate::new();
        let a_resume = BoundedGate::new();
        let _a_resume_guard = a_resume.release_guard();
        let b_before_lock = BoundedGate::new();
        let b_saw_stale = Arc::new(AtomicBool::new(false));

        let name_a = name.clone();
        let a_after_probe_bg = Arc::clone(&a_after_probe);
        let a_resume_bg = Arc::clone(&a_resume);
        let handle_a = thread::spawn(move || {
            let _probe_guard = a_after_probe_bg.release_guard();
            UnixLocalIpcListener::bind_inner(
                &name_a,
                || {},
                || {
                    a_after_probe_bg.release();
                    a_resume_bg.wait("resume session A after stale probe");
                },
            )
        });

        a_after_probe.wait("session A probed stale socket");
        assert!(
            SocketLockGuard::try_acquire(&lock_path, euid)
                .expect("try_acquire while A holds bind lock")
                .is_none(),
            "session A must hold the advisory lock across stale probe, unlink, and bind"
        );
        let lock_meta = fs::symlink_metadata(&lock_path).expect("stat lock file");
        assert!(!lock_meta.file_type().is_symlink());
        assert!(lock_meta.file_type().is_file());
        assert_eq!(lock_meta.uid(), euid);
        assert_eq!(lock_meta.mode() & 0o777, 0o600);

        let name_b = name.clone();
        let b_before_lock_bg = Arc::clone(&b_before_lock);
        let b_saw_stale_bg = Arc::clone(&b_saw_stale);
        let handle_b = thread::spawn(move || {
            let _before_guard = b_before_lock_bg.release_guard();
            UnixLocalIpcListener::bind_inner(
                &name_b,
                || b_before_lock_bg.release(),
                || b_saw_stale_bg.store(true, Ordering::Release),
            )
        });

        b_before_lock.wait("session B reached lock acquisition");
        a_resume.release();

        let listener_a = handle_a
            .join()
            .expect("join session A")
            .expect("session A must win stale socket replacement");
        let err_b = handle_b
            .join()
            .expect("join session B")
            .err()
            .expect("session B must see session A's live socket");
        assert!(
            matches!(err_b, OsError::Io(ref err) if err.kind() == io::ErrorKind::AddrInUse),
            "expected AddrInUse for losing session B, got {err_b:?}"
        );
        assert!(
            !b_saw_stale.load(Ordering::Acquire),
            "session B must not observe ECONNREFUSED after session A held the lock"
        );

        let bound_meta = fs::symlink_metadata(&sock_path).expect("session A socket must remain");
        assert_eq!(
            SocketIdentity::from_metadata(&bound_meta),
            listener_a.socket_id
        );
        assert_listener_serves_client(&listener_a, &name);

        drop(listener_a);
        assert!(
            !sock_path.exists(),
            "dropping session A must unlink its own socket"
        );
    }

    #[test]
    fn stale_socket_race_second_order_lock_holder_binds_before_waiter_probes() {
        let name = unique_unix_test_name("stale-b");
        let (sock_path, lock_path) = create_stale_socket(&name);
        let _cleanup_lock = FileCleanup(lock_path.clone());
        let _cleanup_sock = FileCleanup(sock_path.clone());
        let euid = current_euid();

        // Session B wins the advisory lock while the stale socket is still on disk.
        let lock_b = SocketLockGuard::acquire(&lock_path, euid).expect("acquire lock as session B");

        let a_before_lock = BoundedGate::new();
        let a_saw_stale = Arc::new(AtomicBool::new(false));

        let name_a = name.clone();
        let a_before_lock_bg = Arc::clone(&a_before_lock);
        let a_saw_stale_bg = Arc::clone(&a_saw_stale);
        let handle_a = thread::spawn(move || {
            let _before_guard = a_before_lock_bg.release_guard();
            UnixLocalIpcListener::bind_inner(
                &name_a,
                || a_before_lock_bg.release(),
                || a_saw_stale_bg.store(true, Ordering::Release),
            )
        });

        a_before_lock.wait("session A reached lock acquisition");

        // Still holding the lock, session B removes the stale socket and binds its live socket.
        fs::remove_file(&sock_path).expect("session B removes stale socket");
        let live_b = UnixListener::bind(&sock_path).expect("session B binds live socket");
        fs::set_permissions(&sock_path, Permissions::from_mode(0o600))
            .expect("session B sets 0600");
        let id_b = SocketIdentity::from_metadata(
            &fs::symlink_metadata(&sock_path).expect("stat session B socket"),
        );
        drop(lock_b);

        let err_a = handle_a
            .join()
            .expect("join session A")
            .err()
            .expect("session A must fail once session B bound under lock");
        assert!(
            matches!(err_a, OsError::Io(ref err) if err.kind() == io::ErrorKind::AddrInUse),
            "expected AddrInUse for losing session A, got {err_a:?}"
        );
        assert!(
            !a_saw_stale.load(Ordering::Acquire),
            "session A must not probe the stale socket before session B releases the lock"
        );

        let after_meta = fs::symlink_metadata(&sock_path).expect("session B socket must remain");
        assert_eq!(SocketIdentity::from_metadata(&after_meta), id_b);
        assert_raw_listener_serves_client(&live_b, &name);

        drop(live_b);
    }

    #[test]
    fn close_and_drop_preserve_replaced_socket_with_different_inode_under_lock() {
        let name = unique_unix_test_name("replace");
        let (_, sock_path, lock_path) = candidate_socket_paths(&name);
        let parked_path = sock_path.with_extension("parked");
        let _cleanup_lock = FileCleanup(lock_path.clone());
        let _cleanup_parked = FileCleanup(parked_path.clone());
        let euid = current_euid();

        let listener_a = UnixLocalIpcListener::bind(&name).expect("bind session A");
        let id_a = listener_a.socket_id;

        // Keep session A's inode allocated at a parked path so session B gets a distinct inode.
        fs::rename(&sock_path, &parked_path).expect("rename session A socket aside");
        let listener_b = UnixLocalIpcListener::bind(&name).expect("bind session B");
        assert_ne!(
            listener_b.socket_id, id_a,
            "session B must have a distinct socket identity"
        );

        let mut close_held_lock = false;
        listener_a.close_inner(|| {
            assert!(
                SocketLockGuard::try_acquire(&lock_path, euid)
                    .expect("try_acquire during close")
                    .is_none(),
                "close() must hold the sibling advisory lock while checking dev/ino"
            );
            close_held_lock = true;
        });
        assert!(close_held_lock, "close() must run guarded unlink once");
        drop(listener_a);

        let b_meta = fs::symlink_metadata(&sock_path).expect("session B socket must survive");
        assert_eq!(SocketIdentity::from_metadata(&b_meta), listener_b.socket_id);
        assert_listener_serves_client(&listener_b, &name);

        drop(listener_b);
        assert!(
            !sock_path.exists(),
            "dropping session B must unlink its own matching socket"
        );
    }

    #[test]
    fn close_holding_lock_serializes_concurrent_rebind() {
        let name = unique_unix_test_name("closebind");
        let (_, sock_path, lock_path) = candidate_socket_paths(&name);
        let _cleanup_lock = FileCleanup(lock_path.clone());
        let euid = current_euid();

        let listener_a = Arc::new(UnixLocalIpcListener::bind(&name).expect("bind session A"));
        let close_locked = BoundedGate::new();
        let resume_close = BoundedGate::new();
        let _resume_guard = resume_close.release_guard();
        let bind_before_lock = BoundedGate::new();

        let listener_a_bg = Arc::clone(&listener_a);
        let close_locked_bg = Arc::clone(&close_locked);
        let resume_close_bg = Arc::clone(&resume_close);
        let handle_close = thread::spawn(move || {
            let _locked_guard = close_locked_bg.release_guard();
            listener_a_bg.close_inner(|| {
                close_locked_bg.release();
                resume_close_bg.wait("resume listener A close");
            });
        });

        close_locked.wait("listener A acquired lock inside close");
        assert!(
            SocketLockGuard::try_acquire(&lock_path, euid)
                .expect("try_acquire while close holds lock")
                .is_none(),
            "close() must hold the advisory lock before unlinking"
        );

        let name_b = name.clone();
        let bind_before_lock_bg = Arc::clone(&bind_before_lock);
        let handle_bind = thread::spawn(move || {
            let _before_guard = bind_before_lock_bg.release_guard();
            UnixLocalIpcListener::bind_inner(&name_b, || bind_before_lock_bg.release(), || {})
        });

        bind_before_lock.wait("session B reached lock acquisition");
        resume_close.release();

        handle_close.join().expect("join close thread");
        let listener_b = handle_bind
            .join()
            .expect("join bind thread")
            .expect("session B must bind cleanly once session A finishes close()");

        // Dropping the last handle to session A after session B bound must leave B intact.
        drop(listener_a);
        let b_meta = fs::symlink_metadata(&sock_path).expect("session B socket must remain");
        assert_eq!(SocketIdentity::from_metadata(&b_meta), listener_b.socket_id);
        assert_listener_serves_client(&listener_b, &name);

        drop(listener_b);
        assert!(
            !sock_path.exists(),
            "dropping session B must remove its own socket"
        );
    }

    #[test]
    fn close_unlinks_once_before_drop_in_both_rebind_orders() {
        // Order 1: close while listener is still alive -> new clients refused immediately ->
        // new session binds BEFORE old listener drops -> repeated close + drop leave new session
        // intact.
        {
            let name = unique_unix_test_name("close-ord1");
            let (_, sock_path, lock_path) = candidate_socket_paths(&name);
            let _cleanup_lock = FileCleanup(lock_path);

            let listener1 = UnixLocalIpcListener::bind(&name).expect("bind listener 1");
            let unlink_runs = AtomicUsize::new(0);

            listener1.close_inner(|| {
                unlink_runs.fetch_add(1, Ordering::AcqRel);
            });
            assert_eq!(unlink_runs.load(Ordering::Acquire), 1);
            assert!(
                !sock_path.exists(),
                "close() must unlink the socket before Drop"
            );

            let client_err = connect_unix_local_ipc(&name)
                .err()
                .expect("new client must be refused immediately after close()");
            assert!(
                matches!(client_err, OsError::Io(ref e) if e.kind() == io::ErrorKind::NotFound),
                "expected NotFound after close(), got {client_err:?}"
            );
            let raw_err = UnixStream::connect(&sock_path)
                .err()
                .expect("raw UnixStream::connect must fail immediately after close()");
            assert_eq!(raw_err.kind(), io::ErrorKind::NotFound);

            let listener2 = UnixLocalIpcListener::bind(&name)
                .expect("new session must bind while closed listener 1 is still alive");

            listener1.close_inner(|| {
                unlink_runs.fetch_add(1, Ordering::AcqRel);
            });
            assert_eq!(
                unlink_runs.load(Ordering::Acquire),
                1,
                "close() must unlink strictly once"
            );
            drop(listener1);

            let l2_meta =
                fs::symlink_metadata(&sock_path).expect("listener 2 socket must survive drop 1");
            assert_eq!(SocketIdentity::from_metadata(&l2_meta), listener2.socket_id);
            assert_listener_serves_client(&listener2, &name);

            drop(listener2);
            assert!(!sock_path.exists());
        }

        // Order 2: close -> new clients refused immediately -> old listener drops FIRST ->
        // new session binds cleanly.
        {
            let name = unique_unix_test_name("close-ord2");
            let (_, sock_path, lock_path) = candidate_socket_paths(&name);
            let _cleanup_lock = FileCleanup(lock_path);

            let listener1 = UnixLocalIpcListener::bind(&name).expect("bind listener 1");
            listener1.close();
            assert!(!sock_path.exists());

            let client_err = connect_unix_local_ipc(&name)
                .err()
                .expect("new client must be refused immediately after close()");
            assert!(
                matches!(client_err, OsError::Io(ref e) if e.kind() == io::ErrorKind::NotFound),
                "expected NotFound after close(), got {client_err:?}"
            );

            drop(listener1);
            assert!(!sock_path.exists());

            let listener2 = UnixLocalIpcListener::bind(&name)
                .expect("new session must bind after old listener dropped");
            assert_listener_serves_client(&listener2, &name);

            drop(listener2);
            assert!(!sock_path.exists());
        }
    }

    #[test]
    fn bind_refuses_symlink_lock_file_without_removing_socket() {
        let name = unique_unix_test_name("sym-lock");
        let (sock_path, lock_path) = create_stale_socket(&name);
        let target = lock_path.with_extension("target");
        let _cleanup_sock = FileCleanup(sock_path.clone());
        let _cleanup_lock = FileCleanup(lock_path.clone());
        let _cleanup_target = FileCleanup(target.clone());

        let _ = fs::remove_file(&lock_path);
        symlink(&target, &lock_path).expect("create dangling symlink at lock path");

        let err = UnixLocalIpcListener::bind(&name)
            .err()
            .expect("bind must refuse symlink lock file");
        assert!(
            matches!(err, OsError::Io(ref e) if e.kind() == io::ErrorKind::PermissionDenied),
            "expected PermissionDenied for symlink lock file, got {err:?}"
        );
        assert!(
            fs::symlink_metadata(&sock_path).is_ok(),
            "stale socket must stay untouched when lock acquisition is rejected"
        );
        assert!(
            !target.exists(),
            "dangling symlink target must not be created"
        );
    }
}
