//! Platform-neutral local same-user IPC abstraction.
//!
//! Public trait signatures expose **zero** Win32 or POSIX types.
//!
//! - **Windows:** Single-instance local named pipe (`\\.\pipe\<name>`) with an explicit DACL
//!   granting access solely to the current process token's user SID,
//!   `PIPE_REJECT_REMOTE_CLIENTS`, `FILE_FLAG_FIRST_PIPE_INSTANCE`, and cancellable overlapped
//!   I/O.
//! - **Linux & macOS:** `AF_UNIX` stream socket bound inside a mode-`0700` user-owned directory
//!   with mode-`0600` socket permissions, post-accept peer credential verification
//!   (`SO_PEERCRED` on Linux, `getpeereid` on macOS), and self-pipe cancellation.
//! - **Fallback:** [`UnsupportedLocalIpc`], [`UnsupportedLocalIpcListener`], and
//!   [`UnsupportedLocalIpcStream`] report [`OsError::Unsupported`].

use std::io;
use std::time::{Duration, Instant};

use crate::error::{OsError, OsResult};

/// Maximum allowed byte length of a local IPC endpoint name.
///
/// Keeps derived Unix domain socket paths safely below macOS's 104-byte `sun_path` limit even
/// under deep temporary directories.
pub const MAX_IPC_NAME_LEN: usize = 64;

/// Static error message returned when local IPC is unavailable on a platform.
pub const LOCAL_IPC_UNSUPPORTED: &str = "local IPC is not supported on this platform";

/// Validate a platform-neutral local IPC endpoint name.
///
/// Accepts `1..=MAX_IPC_NAME_LEN` ASCII bytes drawn from `[A-Za-z0-9._-]`, rejecting `.` and `..`,
/// path separators, spaces, and control characters so the name is safe for both Windows pipe names
/// and Unix socket filenames.
pub fn validate_ipc_name(name: &str) -> OsResult<()> {
    if name.is_empty() {
        return Err(OsError::InvalidArgument("local IPC name must not be empty"));
    }
    if name.len() > MAX_IPC_NAME_LEN {
        return Err(OsError::InvalidArgument(
            "local IPC name exceeds 64-byte limit",
        ));
    }
    if name == "." || name == ".." {
        return Err(OsError::InvalidArgument(
            "local IPC name must not be '.' or '..'",
        ));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(OsError::InvalidArgument(
            "local IPC name may contain only ASCII letters, digits, '.', '-', and '_'",
        ));
    }
    Ok(())
}

/// One connected byte-stream endpoint of a local same-user IPC channel.
///
/// All methods take `&self` so another thread can call [`Self::close`] while a [`Self::read`] or
/// [`Self::write`] is blocked, waking it promptly without hanging shutdown.
pub trait LocalIpcStream: Send + Sync {
    /// Read up to `buf.len()` bytes, waiting at most `timeout` (`None` waits until data, EOF, or
    /// [`Self::close`]).
    ///
    /// Returns `Ok(0)` on clean end-of-stream (or when `buf` is empty).
    /// Returns `Err(OsError::Io(err))` with [`io::ErrorKind::TimedOut`] when `timeout` elapses,
    /// or [`io::ErrorKind::Interrupted`] when closed locally.
    fn read(&self, buf: &mut [u8], timeout: Option<Duration>) -> OsResult<usize>;

    /// Write up to `buf.len()` bytes, waiting at most `timeout` (`None` waits until writable or
    /// [`Self::close`]).
    ///
    /// Returns `Err(OsError::Io(err))` with [`io::ErrorKind::TimedOut`] when `timeout` elapses,
    /// [`io::ErrorKind::Interrupted`] when closed locally, or [`io::ErrorKind::BrokenPipe`] when
    /// the peer disconnected.
    fn write(&self, buf: &[u8], timeout: Option<Duration>) -> OsResult<usize>;

    /// Close this stream and immediately wake any pending [`Self::read`] or [`Self::write`].
    ///
    /// Idempotent and safe to call concurrently from another thread.
    fn close(&self);
}

/// Listening server endpoint for a local same-user IPC channel.
///
/// All methods take `&self` so shutdown can call [`Self::close`] from another thread while
/// [`Self::accept`] is waiting.
pub trait LocalIpcListener: Send + Sync {
    /// Human-readable OS endpoint identifier (for example `\\.\pipe\<name>` on Windows or the
    /// Unix socket path on Linux/macOS).
    fn endpoint(&self) -> &str;

    /// Wait up to `timeout` (`None` waits until a client connects or [`Self::close`] is called)
    /// for a same-user local client connection.
    ///
    /// Returns `Ok(Some(stream))` when a client connects, `Ok(None)` when `timeout` elapses
    /// without a client, or `Err(OsError::Io(err))` with [`io::ErrorKind::Interrupted`] once
    /// closed.
    fn accept(&self, timeout: Option<Duration>) -> OsResult<Option<Box<dyn LocalIpcStream>>>;

    /// Non-blocking check for a waiting client connection.
    fn try_accept(&self) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
        self.accept(Some(Duration::ZERO))
    }

    /// Close the listener and immediately wake any pending [`Self::accept`].
    ///
    /// On Linux and macOS this also removes the bound socket file once (after verifying its
    /// device and inode under the sibling lock) so new clients are refused immediately and a new
    /// session can take the name even if this listener is still held by a detached thread.
    ///
    /// Idempotent and safe to call concurrently from another thread.
    fn close(&self);
}

/// Read exactly `buf.len()` bytes from `stream` within a total wall-clock `timeout`.
///
/// Returns `Err(OsError::Io(err))` with [`io::ErrorKind::UnexpectedEof`] if the peer closes
/// before filling `buf`, or [`io::ErrorKind::TimedOut`] if `timeout` elapses first.
pub fn read_exact_timeout(
    stream: &dyn LocalIpcStream,
    buf: &mut [u8],
    timeout: Duration,
) -> OsResult<()> {
    let deadline = Instant::now() + timeout;
    let mut offset = 0usize;
    while offset < buf.len() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "local IPC read timed out",
            )));
        }
        let n = stream.read(&mut buf[offset..], Some(remaining))?;
        if n == 0 {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "local IPC peer closed before completing frame",
            )));
        }
        offset += n;
    }
    Ok(())
}

/// Write all bytes in `buf` to `stream` within a total wall-clock `timeout`.
///
/// Returns `Err(OsError::Io(err))` with [`io::ErrorKind::TimedOut`] if `timeout` elapses before
/// all bytes are written, or [`io::ErrorKind::WriteZero`] if the stream accepts zero bytes.
pub fn write_all_timeout(
    stream: &dyn LocalIpcStream,
    buf: &[u8],
    timeout: Duration,
) -> OsResult<()> {
    let deadline = Instant::now() + timeout;
    let mut offset = 0usize;
    while offset < buf.len() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "local IPC write timed out",
            )));
        }
        let n = stream.write(&buf[offset..], Some(remaining))?;
        if n == 0 {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::WriteZero,
                "local IPC write returned zero bytes",
            )));
        }
        offset += n;
    }
    Ok(())
}

/// Fallback factory for platforms without local IPC support.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnsupportedLocalIpc;

impl UnsupportedLocalIpc {
    /// Validate `name` and return [`OsError::Unsupported`].
    pub fn bind(name: &str) -> OsResult<Box<dyn LocalIpcListener>> {
        validate_ipc_name(name)?;
        Err(OsError::Unsupported(LOCAL_IPC_UNSUPPORTED))
    }

    /// Validate `name` and return [`OsError::Unsupported`].
    pub fn connect(name: &str) -> OsResult<Box<dyn LocalIpcStream>> {
        validate_ipc_name(name)?;
        Err(OsError::Unsupported(LOCAL_IPC_UNSUPPORTED))
    }
}

/// Fallback [`LocalIpcListener`] returning [`OsError::Unsupported`] for every operation.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnsupportedLocalIpcListener;

impl UnsupportedLocalIpcListener {
    /// Construct a fallback unsupported listener.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl LocalIpcListener for UnsupportedLocalIpcListener {
    fn endpoint(&self) -> &str {
        ""
    }

    fn accept(&self, _timeout: Option<Duration>) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
        Err(OsError::Unsupported(LOCAL_IPC_UNSUPPORTED))
    }

    fn try_accept(&self) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
        Err(OsError::Unsupported(LOCAL_IPC_UNSUPPORTED))
    }

    fn close(&self) {}
}

/// Fallback [`LocalIpcStream`] returning [`OsError::Unsupported`] for every I/O operation.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnsupportedLocalIpcStream;

impl UnsupportedLocalIpcStream {
    /// Construct a fallback unsupported stream.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl LocalIpcStream for UnsupportedLocalIpcStream {
    fn read(&self, _buf: &mut [u8], _timeout: Option<Duration>) -> OsResult<usize> {
        Err(OsError::Unsupported(LOCAL_IPC_UNSUPPORTED))
    }

    fn write(&self, _buf: &[u8], _timeout: Option<Duration>) -> OsResult<usize> {
        Err(OsError::Unsupported(LOCAL_IPC_UNSUPPORTED))
    }

    fn close(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_ipc_name_accepts_safe_names_and_rejects_traversal() {
        assert!(validate_ipc_name("nyxia-debug-1234").is_ok());
        assert!(validate_ipc_name("channel_01.v1").is_ok());
        assert!(validate_ipc_name(&"a".repeat(MAX_IPC_NAME_LEN)).is_ok());

        for bad in [
            "",
            ".",
            "..",
            "a/b",
            r"a\b",
            "bad name",
            "bad:name",
            "bad\0name",
            &"a".repeat(MAX_IPC_NAME_LEN + 1),
        ] {
            assert!(
                matches!(validate_ipc_name(bad), Err(OsError::InvalidArgument(_))),
                "expected InvalidArgument for {bad:?}"
            );
        }
    }

    #[test]
    fn unsupported_fallback_reports_not_supported_for_every_operation() {
        assert!(matches!(
            UnsupportedLocalIpc::bind("nyxia-test"),
            Err(OsError::Unsupported(msg)) if msg.contains("not supported")
        ));
        assert!(matches!(
            UnsupportedLocalIpc::connect("nyxia-test"),
            Err(OsError::Unsupported(msg)) if msg.contains("not supported")
        ));
        assert!(matches!(
            UnsupportedLocalIpc::bind("../bad"),
            Err(OsError::InvalidArgument(_))
        ));

        let listener = UnsupportedLocalIpcListener::new();
        assert_eq!(listener.endpoint(), "");
        assert!(matches!(
            listener.accept(Some(Duration::from_millis(1))),
            Err(OsError::Unsupported(msg)) if msg.contains("not supported")
        ));
        assert!(matches!(
            listener.try_accept(),
            Err(OsError::Unsupported(msg)) if msg.contains("not supported")
        ));
        listener.close();

        let stream = UnsupportedLocalIpcStream::new();
        let mut buf = [0u8; 4];
        assert!(matches!(
            stream.read(&mut buf, Some(Duration::from_millis(1))),
            Err(OsError::Unsupported(msg)) if msg.contains("not supported")
        ));
        assert!(matches!(
            stream.write(&buf, Some(Duration::from_millis(1))),
            Err(OsError::Unsupported(msg)) if msg.contains("not supported")
        ));
        stream.close();
    }
}
