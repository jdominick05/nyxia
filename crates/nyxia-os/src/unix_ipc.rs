//! Linux and macOS `AF_UNIX` stream socket implementation of [`LocalIpcListener`] and
//! [`LocalIpcStream`].
//!
//! Security properties:
//! - Socket lives inside a mode-`0700`, user-owned, non-symlink directory (`$XDG_RUNTIME_DIR/nyxia`
//!   on Linux, `$TMPDIR/nyxia-<euid>` on macOS, falling back to `/tmp/nyxia-<euid>` if unset or too
//!   long for `sun_path`).
//! - Socket file permissions are set to and verified as `0600`.
//! - Stale socket files are unlinked only when a probe `connect` returns `ECONNREFUSED`.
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
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::error::{OsError, OsResult};
use crate::ipc::{LocalIpcListener, LocalIpcStream, validate_ipc_name};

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

fn candidate_socket_path(name: &str) -> (PathBuf, PathBuf) {
    let euid = current_euid();
    let filename = format!("{name}.sock");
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
        let sock = dir.join(&filename);
        if sock.as_os_str().as_bytes().len() <= MAX_UNIX_SOCK_PATH_BYTES {
            return (dir, sock);
        }
    }

    let sock = fallback_dir.join(&filename);
    (fallback_dir, sock)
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

/// Unix domain socket listener for Linux and macOS.
pub struct UnixLocalIpcListener {
    listener: UnixListener,
    wake: WakePipe,
    path: PathBuf,
    endpoint: String,
}

impl UnixLocalIpcListener {
    /// Bind a new `0600` Unix domain socket inside a `0700` user-owned directory.
    pub fn bind(name: &str) -> OsResult<Self> {
        validate_ipc_name(name)?;
        let (dir, sock_path) = candidate_socket_path(name);
        if sock_path.as_os_str().as_bytes().len() > MAX_UNIX_SOCK_PATH_BYTES {
            return Err(OsError::InvalidArgument(
                "resolved Unix socket path exceeds sun_path limit",
            ));
        }
        ensure_secure_unix_dir(&dir)?;

        let euid = current_euid();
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
                        fs::remove_file(&sock_path)?;
                    }
                    Err(err) => return Err(OsError::Io(err)),
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(OsError::Io(err)),
        }

        let listener = UnixListener::bind(&sock_path)?;
        if let Err(err) = (|| -> OsResult<()> {
            fs::set_permissions(&sock_path, Permissions::from_mode(0o600))?;
            let meta = fs::symlink_metadata(&sock_path)?;
            if meta.file_type().is_symlink()
                || !meta.file_type().is_socket()
                || meta.uid() != euid
                || (meta.mode() & 0o777) != 0o600
            {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "local IPC socket failed 0600 permission verification",
                )));
            }
            listener.set_nonblocking(true)?;
            Ok(())
        })() {
            drop(listener);
            let _ = fs::remove_file(&sock_path);
            return Err(err);
        }

        let wake = match WakePipe::new() {
            Ok(w) => w,
            Err(err) => {
                drop(listener);
                let _ = fs::remove_file(&sock_path);
                return Err(err);
            }
        };
        let endpoint = sock_path.to_string_lossy().into_owned();
        Ok(Self {
            listener,
            wake,
            path: sock_path,
            endpoint,
        })
    }
}

impl Drop for UnixLocalIpcListener {
    fn drop(&mut self) {
        self.wake.wake();
        let _ = fs::remove_file(&self.path);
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
                Err(err) => return Err(OsError::Io(err)),
            }
        }
    }

    fn close(&self) {
        self.wake.wake();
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
    let (dir, sock_path) = candidate_socket_path(name);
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
