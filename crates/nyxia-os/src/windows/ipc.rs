//! Windows local same-user named pipe implementation of [`LocalIpcListener`] and
//! [`LocalIpcStream`].
//!
//! Security properties enforced in the kernel:
//! - Explicit DACL granting `GENERIC_READ | GENERIC_WRITE` solely to the current process token's
//!   user SID (no `Everyone`, `Users`, `Administrators`, or network ACEs).
//! - `PIPE_REJECT_REMOTE_CLIENTS` refuses all SMB/network clients.
//! - `FILE_FLAG_FIRST_PIPE_INSTANCE` refuses pipe squatting.
//! - `nMaxInstances = 1` enforces a single active client instance (`ERROR_PIPE_BUSY` for a second
//!   client).
//!
//! All blocking waits use `FILE_FLAG_OVERLAPPED` with manual-reset events and call
//! `CancelIoEx` + `GetOverlappedResult(..., TRUE)` before returning on timeout or cancellation so
//! stack-allocated `OVERLAPPED` and caller buffers are never touched after return.

use std::io;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_BROKEN_PIPE, ERROR_INSUFFICIENT_BUFFER, ERROR_IO_PENDING, ERROR_NO_DATA,
    ERROR_OPERATION_ABORTED, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, ERROR_PIPE_NOT_CONNECTED,
    GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
    WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::{
    ACCESS_ALLOWED_ACE, ACL, AddAccessAllowedAce, GetLengthSid, GetTokenInformation, InitializeAcl,
    InitializeSecurityDescriptor, SECURITY_ATTRIBUTES, SECURITY_DESCRIPTOR,
    SetSecurityDescriptorDacl, TOKEN_QUERY, TOKEN_USER, TokenUser,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, OPEN_EXISTING,
    PIPE_ACCESS_DUPLEX, ReadFile, WriteFile,
};
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
    PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, OpenProcessToken, ResetEvent, SetEvent, WaitForMultipleObjects,
};

use crate::error::{OsError, OsResult};
use crate::ipc::{LocalIpcListener, LocalIpcStream, validate_ipc_name};

const PIPE_BUFFER_BYTES: u32 = 64 * 1024;
const INFINITE_WAIT_MS: u32 = u32::MAX;

/// RAII wrapper for temporary Win32 handles during initialization.
struct OwnedHandle(HANDLE);

impl OwnedHandle {
    fn into_raw(self) -> HANDLE {
        let h = self.0;
        std::mem::forget(self);
        h
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` is an exclusively owned valid Win32 handle.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

fn pipe_path(name: &str) -> String {
    format!(r"\\.\pipe\{name}")
}

fn encode_wide_nul(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn create_manual_reset_event() -> OsResult<OwnedHandle> {
    // SAFETY: Creating an unnamed manual-reset initially-unsignaled event requires no pointers.
    let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
    if event.is_null() {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    Ok(OwnedHandle(event))
}

fn duration_to_wait_ms(timeout: Option<Duration>) -> u32 {
    match timeout {
        None => INFINITE_WAIT_MS,
        Some(d) if d.is_zero() => 0,
        Some(d) => {
            let ms = d.as_millis();
            if ms == 0 {
                1
            } else {
                u32::try_from(ms)
                    .unwrap_or(INFINITE_WAIT_MS - 1)
                    .min(INFINITE_WAIT_MS - 1)
            }
        }
    }
}

fn overlapped_with_event(event: HANDLE) -> OVERLAPPED {
    // SAFETY: All-zero `OVERLAPPED` is the documented Win32 initial layout.
    let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
    ov.hEvent = event;
    ov
}

/// Backing storage keeping the absolute `SECURITY_DESCRIPTOR` and its `ACL` / token SID buffer
/// alive across `CreateNamedPipeW`.
struct CurrentUserSecurityDescriptor {
    _token_buf: Vec<u64>,
    _acl_buf: Vec<u32>,
    descriptor: SECURITY_DESCRIPTOR,
}

impl CurrentUserSecurityDescriptor {
    fn build() -> OsResult<Self> {
        let mut token_raw: HANDLE = ptr::null_mut();
        // SAFETY: `GetCurrentProcess()` returns the current-process pseudo-handle and `token_raw`
        // is valid writable stack storage.
        let ok = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token_raw) };
        if ok == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        let token = OwnedHandle(token_raw);

        let mut needed: u32 = 0;
        // SAFETY: Probing required buffer size with a null output pointer and zero length.
        let probe =
            unsafe { GetTokenInformation(token.0, TokenUser, ptr::null_mut(), 0, &mut needed) };
        if probe == 0 {
            // SAFETY: Reading calling thread's last Win32 error.
            let err = unsafe { GetLastError() };
            if err != ERROR_INSUFFICIENT_BUFFER {
                return Err(OsError::Io(io::Error::from_raw_os_error(err as i32)));
            }
        }
        if (needed as usize) < size_of::<TOKEN_USER>() {
            return Err(OsError::Io(io::Error::other(
                "GetTokenInformation(TokenUser) returned an undersized buffer length",
            )));
        }

        // `Vec<u64>` guarantees 8-byte alignment for `TOKEN_USER`.
        let mut token_buf = vec![0u64; (needed as usize).div_ceil(size_of::<u64>())];
        let mut written: u32 = 0;
        // SAFETY: `token_buf` has at least `needed` writable bytes and is 8-byte aligned.
        let ok = unsafe {
            GetTokenInformation(
                token.0,
                TokenUser,
                token_buf.as_mut_ptr().cast(),
                needed,
                &mut written,
            )
        };
        if ok == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }

        // SAFETY: `token_buf` was populated with a valid `TOKEN_USER` and is 8-byte aligned.
        let user_sid = unsafe { (*(token_buf.as_ptr().cast::<TOKEN_USER>())).User.Sid };
        if user_sid.is_null() {
            return Err(OsError::Io(io::Error::other(
                "process token returned a null user SID",
            )));
        }

        // SAFETY: `user_sid` points to a valid SID inside `token_buf`.
        let sid_len = unsafe { GetLengthSid(user_sid) } as usize;
        if sid_len == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }

        let raw_acl_len = size_of::<ACL>()
            .saturating_add(size_of::<ACCESS_ALLOWED_ACE>())
            .saturating_add(sid_len)
            .saturating_sub(size_of::<u32>());
        let acl_len = (raw_acl_len + 3) & !3;
        let acl_len_u32 = u32::try_from(acl_len)
            .map_err(|_| OsError::InvalidArgument("ACL size overflows u32"))?;
        // `Vec<u32>` guarantees 4-byte alignment required by `ACL`.
        let mut acl_buf = vec![0u32; acl_len / size_of::<u32>()];
        let acl_ptr = acl_buf.as_mut_ptr().cast::<ACL>();

        // SAFETY: `acl_ptr` points to `acl_len_u32` writable 4-byte-aligned bytes; `2` is
        // `ACL_REVISION`.
        if unsafe { InitializeAcl(acl_ptr, acl_len_u32, 2) } == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }

        // SAFETY: `acl_ptr` is an initialized ACL sized for one `ACCESS_ALLOWED_ACE` with
        // `user_sid`; `2` is `ACL_REVISION`. No other ACEs are added.
        if unsafe { AddAccessAllowedAce(acl_ptr, 2, GENERIC_READ | GENERIC_WRITE, user_sid) } == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }

        // SAFETY: Zeroed buffer immediately initialized by `InitializeSecurityDescriptor`.
        let mut descriptor: SECURITY_DESCRIPTOR = unsafe { std::mem::zeroed() };
        // SAFETY: `descriptor` is writable stack storage; `1` is `SECURITY_DESCRIPTOR_REVISION`.
        if unsafe {
            InitializeSecurityDescriptor((&mut descriptor as *mut SECURITY_DESCRIPTOR).cast(), 1)
        } == 0
        {
            return Err(OsError::Io(io::Error::last_os_error()));
        }

        // SAFETY: `descriptor` is initialized and `acl_ptr` stays live inside `_acl_buf` for the
        // entire lifetime of `CurrentUserSecurityDescriptor`.
        if unsafe {
            SetSecurityDescriptorDacl(
                (&mut descriptor as *mut SECURITY_DESCRIPTOR).cast(),
                1,
                acl_ptr.cast_const(),
                0,
            )
        } == 0
        {
            return Err(OsError::Io(io::Error::last_os_error()));
        }

        Ok(Self {
            _token_buf: token_buf,
            _acl_buf: acl_buf,
            descriptor,
        })
    }

    fn security_attributes(&mut self) -> SECURITY_ATTRIBUTES {
        SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: (&mut self.descriptor as *mut SECURITY_DESCRIPTOR).cast(),
            bInheritHandle: 0,
        }
    }
}

/// Shared pipe handle lifetime state.
///
/// `pipe` and `shutdown_event` remain valid until every listener and stream referencing this inner
/// allocation has dropped, so `close()` from another thread never races `CloseHandle`.
struct WinPipeInner {
    pipe: HANDLE,
    shutdown_event: HANDLE,
    closed: AtomicBool,
    client_active: AtomicBool,
}

// SAFETY: Win32 kernel pipe and event handles are process-global, immutable after creation, closed
// only once in `WinPipeInner::drop`, and mutable flags are synchronized by atomics.
unsafe impl Send for WinPipeInner {}
// SAFETY: Same invariant as `Send`; concurrent operations synchronize on dedicated per-op mutexes
// and atomic flags.
unsafe impl Sync for WinPipeInner {}

impl Drop for WinPipeInner {
    fn drop(&mut self) {
        // SAFETY: Both handles were created exclusively for `WinPipeInner` and no other references
        // remain when `Drop` runs.
        unsafe {
            let _ = CloseHandle(self.shutdown_event);
            let _ = CloseHandle(self.pipe);
        }
    }
}

/// RAII guard releasing `client_active` if `accept()` fails or times out before returning a stream.
struct AcceptActiveGuard<'a> {
    inner: &'a WinPipeInner,
    armed: bool,
}

impl Drop for AcceptActiveGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.inner.client_active.store(false, Ordering::Release);
        }
    }
}

/// Outcome of waiting on an overlapped `ConnectNamedPipe`.
enum ConnectWait {
    Connected,
    TimedOut,
    PeerClosedBeforeAccept,
}

/// Single-instance Windows named pipe listener (`\\.\pipe\<name>`).
pub struct WindowsLocalIpcListener {
    endpoint: String,
    inner: Arc<WinPipeInner>,
    accept_event: Mutex<HANDLE>,
}

// SAFETY: `WindowsLocalIpcListener` holds `Arc<WinPipeInner>` (`Send + Sync`) and a Win32 event
// handle guarded by `Mutex` and closed only in `Drop`.
unsafe impl Send for WindowsLocalIpcListener {}
// SAFETY: Same invariant as `Send`; `accept()` serializes on `accept_event` while `close()` uses
// only lock-free `AtomicBool` + `SetEvent`.
unsafe impl Sync for WindowsLocalIpcListener {}

impl WindowsLocalIpcListener {
    /// Bind a new single-instance local-only same-user named pipe at `\\.\pipe\<name>`.
    pub fn bind(name: &str) -> OsResult<Self> {
        validate_ipc_name(name)?;
        let endpoint = pipe_path(name);
        let wide = encode_wide_nul(&endpoint);
        let mut sec = CurrentUserSecurityDescriptor::build()?;
        let sa = sec.security_attributes();

        let open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE;
        let pipe_mode =
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;

        // SAFETY: `wide` is NUL-terminated UTF-16 and `sa` points to live security descriptor and
        // ACL buffers held in `sec` for the duration of this call.
        let pipe_raw = unsafe {
            CreateNamedPipeW(
                wide.as_ptr(),
                open_mode,
                pipe_mode,
                1,
                PIPE_BUFFER_BYTES,
                PIPE_BUFFER_BYTES,
                0,
                &sa,
            )
        };
        if pipe_raw == INVALID_HANDLE_VALUE || pipe_raw.is_null() {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        let pipe = OwnedHandle(pipe_raw);
        let shutdown_event = create_manual_reset_event()?;
        let accept_event = create_manual_reset_event()?;

        let inner = Arc::new(WinPipeInner {
            pipe: pipe.into_raw(),
            shutdown_event: shutdown_event.into_raw(),
            closed: AtomicBool::new(false),
            client_active: AtomicBool::new(false),
        });
        Ok(Self {
            endpoint,
            inner,
            accept_event: Mutex::new(accept_event.into_raw()),
        })
    }

    fn wait_connect(
        &self,
        io_event: HANDLE,
        overlapped: &mut OVERLAPPED,
        timeout: Option<Duration>,
    ) -> OsResult<ConnectWait> {
        let handles = [io_event, self.inner.shutdown_event];
        let wait_ms = duration_to_wait_ms(timeout);
        // SAFETY: Both event handles remain valid for the duration of this wait.
        let wait_res = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, wait_ms) };
        let mut transferred: u32 = 0;

        if wait_res == WAIT_OBJECT_0 {
            // SAFETY: `pipe` and `overlapped` stay valid while `GetOverlappedResult` completes.
            let ok =
                unsafe { GetOverlappedResult(self.inner.pipe, overlapped, &mut transferred, 1) };
            if ok != 0 {
                return Ok(ConnectWait::Connected);
            }
            // SAFETY: Reading thread's last Win32 error.
            let err = unsafe { GetLastError() };
            if err == ERROR_NO_DATA {
                // Client connected and left before `ConnectNamedPipe` completed; reset the pipe.
                // SAFETY: `pipe` is a valid server named pipe handle.
                unsafe {
                    let _ = DisconnectNamedPipe(self.inner.pipe);
                }
                return Ok(ConnectWait::PeerClosedBeforeAccept);
            }
            if err == ERROR_OPERATION_ABORTED || self.inner.closed.load(Ordering::Acquire) {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "local IPC listener closed",
                )));
            }
            return Err(OsError::Io(io::Error::from_raw_os_error(err as i32)));
        }

        let wait_err = (wait_res != WAIT_TIMEOUT && wait_res != WAIT_OBJECT_0 + 1)
            .then(io::Error::last_os_error);

        // Timeout, shutdown, or wait failure: cancel this overlapped connect and wait for kernel
        // completion BEFORE popping stack `overlapped`.
        // SAFETY: `pipe` and `overlapped` stay valid until `GetOverlappedResult(..., 1)` returns.
        let completed = unsafe {
            let _ = CancelIoEx(self.inner.pipe, overlapped);
            GetOverlappedResult(self.inner.pipe, overlapped, &mut transferred, 1)
        };
        let cancel_err = if completed == 0 {
            // SAFETY: Reading thread's last Win32 error from `GetOverlappedResult`.
            unsafe { GetLastError() }
        } else {
            0
        };

        if wait_res == WAIT_OBJECT_0 + 1 || self.inner.closed.load(Ordering::Acquire) {
            if completed != 0 || cancel_err == ERROR_NO_DATA {
                // Client connected (and possibly disconnected) during shutdown; disconnect before
                // reporting closed.
                // SAFETY: `pipe` is a valid server named pipe handle.
                unsafe {
                    let _ = DisconnectNamedPipe(self.inner.pipe);
                }
            }
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "local IPC listener closed",
            )));
        }

        if wait_res == WAIT_TIMEOUT {
            if completed != 0 {
                // Client connected in the race window before `CancelIoEx` took effect.
                return Ok(ConnectWait::Connected);
            }
            if cancel_err == ERROR_NO_DATA {
                // Client connected and left in the race window before `CancelIoEx`; reset pipe.
                // SAFETY: `pipe` is a valid server named pipe handle.
                unsafe {
                    let _ = DisconnectNamedPipe(self.inner.pipe);
                }
                return Ok(ConnectWait::PeerClosedBeforeAccept);
            }
            return Ok(ConnectWait::TimedOut);
        }

        if completed != 0 || cancel_err == ERROR_NO_DATA {
            // SAFETY: `pipe` is a valid server named pipe handle.
            unsafe {
                let _ = DisconnectNamedPipe(self.inner.pipe);
            }
        }
        Err(OsError::Io(
            wait_err.unwrap_or_else(io::Error::last_os_error),
        ))
    }
}

impl Drop for WindowsLocalIpcListener {
    fn drop(&mut self) {
        self.close();
        let event = *self
            .accept_event
            .get_mut()
            .unwrap_or_else(|e| e.into_inner());
        if !event.is_null() {
            // SAFETY: `accept_event` is owned exclusively by `WindowsLocalIpcListener`.
            unsafe {
                let _ = CloseHandle(event);
            }
        }
    }
}

impl LocalIpcListener for WindowsLocalIpcListener {
    fn endpoint(&self) -> &str {
        &self.endpoint
    }

    fn accept(&self, timeout: Option<Duration>) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "local IPC listener closed",
            )));
        }
        if self
            .inner
            .client_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            // With `nMaxInstances = 1`, no second instance exists while a client is active.
            return if timeout == Some(Duration::ZERO) {
                Ok(None)
            } else {
                Err(OsError::Io(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "local IPC listener already has an active client",
                )))
            };
        }

        let mut active_guard = AcceptActiveGuard {
            inner: &self.inner,
            armed: true,
        };
        let event_guard = self.accept_event.lock().unwrap_or_else(|e| e.into_inner());
        let io_event = *event_guard;

        let deadline = timeout.map(|d| Instant::now() + d);

        for _ in 0..8 {
            if self.inner.closed.load(Ordering::Acquire) {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "local IPC listener closed",
                )));
            }
            let remaining = deadline.map(|limit| limit.saturating_duration_since(Instant::now()));
            // SAFETY: `io_event` is a valid manual-reset event serialized by `event_guard`.
            unsafe {
                let _ = ResetEvent(io_event);
            }
            let mut overlapped = overlapped_with_event(io_event);
            // SAFETY: `self.inner.pipe` is a valid overlapped server named pipe and `overlapped`
            // stays live until completion or `GetOverlappedResult(..., 1)` returns.
            let ok = unsafe { ConnectNamedPipe(self.inner.pipe, &mut overlapped) };
            let outcome = if ok != 0 {
                ConnectWait::Connected
            } else {
                // SAFETY: Reading calling thread's last Win32 error.
                let err = unsafe { GetLastError() };
                match err {
                    ERROR_PIPE_CONNECTED => ConnectWait::Connected,
                    ERROR_IO_PENDING => self.wait_connect(io_event, &mut overlapped, remaining)?,
                    ERROR_NO_DATA => {
                        // A client connected and disconnected before `ConnectNamedPipe`; reset and
                        // retry within the remaining deadline.
                        // SAFETY: `self.inner.pipe` is a valid server named pipe handle.
                        unsafe {
                            let _ = DisconnectNamedPipe(self.inner.pipe);
                        }
                        ConnectWait::PeerClosedBeforeAccept
                    }
                    _ => return Err(OsError::Io(io::Error::from_raw_os_error(err as i32))),
                }
            };

            match outcome {
                ConnectWait::Connected => {
                    let stream = match WindowsPipeStream::new(Arc::clone(&self.inner), true) {
                        Ok(stream) => stream,
                        Err(err) => {
                            // SAFETY: `self.inner.pipe` was just connected and must not remain
                            // attached when returning an error.
                            unsafe {
                                let _ = DisconnectNamedPipe(self.inner.pipe);
                            }
                            return Err(err);
                        }
                    };
                    active_guard.armed = false;
                    return Ok(Some(Box::new(stream)));
                }
                ConnectWait::TimedOut => return Ok(None),
                ConnectWait::PeerClosedBeforeAccept => {
                    if let Some(limit) = deadline
                        && Instant::now() >= limit
                    {
                        return Ok(None);
                    }
                    continue;
                }
            }
        }

        Ok(None)
    }

    fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
        // SAFETY: `shutdown_event` remains valid until `WinPipeInner::drop`.
        unsafe {
            let _ = SetEvent(self.inner.shutdown_event);
        }
    }
}

/// Connected Windows named-pipe stream using overlapped I/O with per-operation timeouts and
/// thread-safe cancellation.
pub struct WindowsPipeStream {
    inner: Arc<WinPipeInner>,
    stream_cancel: HANDLE,
    closed: AtomicBool,
    read_event: Mutex<HANDLE>,
    write_event: Mutex<HANDLE>,
    disconnect_on_drop: bool,
}

// SAFETY: All Win32 handles remain valid until `Drop`; concurrent `read`/`write` serialize on
// `read_event`/`write_event` while `close()` uses only lock-free `AtomicBool` + `SetEvent`.
unsafe impl Send for WindowsPipeStream {}
// SAFETY: Same invariant as `Send`.
unsafe impl Sync for WindowsPipeStream {}

impl WindowsPipeStream {
    fn new(inner: Arc<WinPipeInner>, disconnect_on_drop: bool) -> OsResult<Self> {
        let stream_cancel = create_manual_reset_event()?;
        let read_event = create_manual_reset_event()?;
        let write_event = create_manual_reset_event()?;
        Ok(Self {
            inner,
            stream_cancel: stream_cancel.into_raw(),
            closed: AtomicBool::new(false),
            read_event: Mutex::new(read_event.into_raw()),
            write_event: Mutex::new(write_event.into_raw()),
            disconnect_on_drop,
        })
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire) || self.inner.closed.load(Ordering::Acquire)
    }

    fn wait_io(
        &self,
        io_event: HANDLE,
        overlapped: &mut OVERLAPPED,
        timeout: Option<Duration>,
        is_read: bool,
    ) -> OsResult<usize> {
        let handles = [io_event, self.stream_cancel, self.inner.shutdown_event];
        let wait_ms = duration_to_wait_ms(timeout);
        // SAFETY: All three event handles remain valid for the duration of this wait.
        let wait_res = unsafe { WaitForMultipleObjects(3, handles.as_ptr(), 0, wait_ms) };
        let mut transferred: u32 = 0;

        if wait_res == WAIT_OBJECT_0 {
            // SAFETY: `pipe` and `overlapped` stay valid while `GetOverlappedResult` completes.
            let ok =
                unsafe { GetOverlappedResult(self.inner.pipe, overlapped, &mut transferred, 1) };
            if ok != 0 {
                return Ok(transferred as usize);
            }
            // SAFETY: Reading calling thread's last Win32 error.
            let err = unsafe { GetLastError() };
            return map_pipe_io_error(err, is_read, self.is_closed());
        }

        let wait_err = (wait_res != WAIT_TIMEOUT
            && wait_res != WAIT_OBJECT_0 + 1
            && wait_res != WAIT_OBJECT_0 + 2)
            .then(io::Error::last_os_error);

        // Timeout, cancellation, or wait error: cancel this overlapped request and wait for kernel
        // completion BEFORE returning so stack `overlapped` and caller's buffer stay valid.
        // SAFETY: `pipe` and `overlapped` remain live until `GetOverlappedResult(..., 1)` returns.
        let completed = unsafe {
            let _ = CancelIoEx(self.inner.pipe, overlapped);
            GetOverlappedResult(self.inner.pipe, overlapped, &mut transferred, 1)
        };
        let cancel_err = if completed == 0 {
            // SAFETY: Reading calling thread's last Win32 error from `GetOverlappedResult`.
            unsafe { GetLastError() }
        } else {
            0
        };

        if wait_res == WAIT_OBJECT_0 + 1 || wait_res == WAIT_OBJECT_0 + 2 || self.is_closed() {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "local IPC stream closed",
            )));
        }

        if wait_res == WAIT_TIMEOUT {
            if completed != 0 {
                // Operation finished just before cancellation took effect; preserve byte integrity.
                return Ok(transferred as usize);
            }
            if cancel_err != 0 && cancel_err != ERROR_OPERATION_ABORTED {
                return map_pipe_io_error(cancel_err, is_read, self.is_closed());
            }
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "local IPC operation timed out",
            )));
        }

        Err(OsError::Io(
            wait_err.unwrap_or_else(io::Error::last_os_error),
        ))
    }
}

fn map_pipe_io_error(err: u32, is_read: bool, locally_closed: bool) -> OsResult<usize> {
    if is_read && matches!(err, ERROR_BROKEN_PIPE | ERROR_PIPE_NOT_CONNECTED) {
        return Ok(0);
    }
    if !is_read
        && matches!(
            err,
            ERROR_BROKEN_PIPE | ERROR_NO_DATA | ERROR_PIPE_NOT_CONNECTED
        )
    {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "local IPC peer disconnected",
        )));
    }
    if err == ERROR_OPERATION_ABORTED || locally_closed {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::Interrupted,
            "local IPC stream closed",
        )));
    }
    Err(OsError::Io(io::Error::from_raw_os_error(err as i32)))
}

impl LocalIpcStream for WindowsPipeStream {
    fn read(&self, buf: &mut [u8], timeout: Option<Duration>) -> OsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.is_closed() {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "local IPC stream closed",
            )));
        }
        let to_read = u32::try_from(buf.len()).unwrap_or(u32::MAX);
        let event_guard = self.read_event.lock().unwrap_or_else(|e| e.into_inner());
        let io_event = *event_guard;
        // SAFETY: `io_event` is a valid manual-reset event serialized by `event_guard`.
        unsafe {
            let _ = ResetEvent(io_event);
        }
        let mut overlapped = overlapped_with_event(io_event);
        let mut read_bytes: u32 = 0;
        // SAFETY: `buf` and `overlapped` stay live until synchronous return or `wait_io` finishes
        // `GetOverlappedResult(..., 1)`.
        let ok = unsafe {
            ReadFile(
                self.inner.pipe,
                buf.as_mut_ptr().cast(),
                to_read,
                &mut read_bytes,
                &mut overlapped,
            )
        };
        if ok != 0 {
            return Ok(read_bytes as usize);
        }
        // SAFETY: Reading calling thread's last Win32 error.
        let err = unsafe { GetLastError() };
        if err == ERROR_IO_PENDING {
            self.wait_io(io_event, &mut overlapped, timeout, true)
        } else {
            map_pipe_io_error(err, true, self.is_closed())
        }
    }

    fn write(&self, buf: &[u8], timeout: Option<Duration>) -> OsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.is_closed() {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "local IPC stream closed",
            )));
        }
        let to_write = u32::try_from(buf.len()).unwrap_or(u32::MAX);
        let event_guard = self.write_event.lock().unwrap_or_else(|e| e.into_inner());
        let io_event = *event_guard;
        // SAFETY: `io_event` is a valid manual-reset event serialized by `event_guard`.
        unsafe {
            let _ = ResetEvent(io_event);
        }
        let mut overlapped = overlapped_with_event(io_event);
        let mut written_bytes: u32 = 0;
        // SAFETY: `buf` and `overlapped` stay live until synchronous return or `wait_io` finishes
        // `GetOverlappedResult(..., 1)`.
        let ok = unsafe {
            WriteFile(
                self.inner.pipe,
                buf.as_ptr().cast(),
                to_write,
                &mut written_bytes,
                &mut overlapped,
            )
        };
        if ok != 0 {
            return Ok(written_bytes as usize);
        }
        // SAFETY: Reading calling thread's last Win32 error.
        let err = unsafe { GetLastError() };
        if err == ERROR_IO_PENDING {
            self.wait_io(io_event, &mut overlapped, timeout, false)
        } else {
            map_pipe_io_error(err, false, self.is_closed())
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        // SAFETY: `stream_cancel` remains valid until `WindowsPipeStream::drop`.
        unsafe {
            let _ = SetEvent(self.stream_cancel);
        }
    }
}

impl Drop for WindowsPipeStream {
    fn drop(&mut self) {
        self.close();
        if self.disconnect_on_drop {
            // SAFETY: `self.inner.pipe` is the active server named pipe handle.
            unsafe {
                let _ = DisconnectNamedPipe(self.inner.pipe);
            }
            self.inner.client_active.store(false, Ordering::Release);
        }
        let read_event = *self.read_event.get_mut().unwrap_or_else(|e| e.into_inner());
        let write_event = *self
            .write_event
            .get_mut()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: All three events are exclusively owned by `WindowsPipeStream`.
        unsafe {
            if !read_event.is_null() {
                let _ = CloseHandle(read_event);
            }
            if !write_event.is_null() {
                let _ = CloseHandle(write_event);
            }
            if !self.stream_cancel.is_null() {
                let _ = CloseHandle(self.stream_cancel);
            }
        }
    }
}

/// Connect as a local client to a named pipe created by [`WindowsLocalIpcListener::bind`].
///
/// Maps `ERROR_PIPE_BUSY` to [`io::ErrorKind::WouldBlock`] so callers can detect a busy
/// single-instance server cleanly without inspecting Win32 error codes.
pub fn connect_windows_local_ipc(name: &str) -> OsResult<WindowsPipeStream> {
    validate_ipc_name(name)?;
    let endpoint = pipe_path(name);
    let wide = encode_wide_nul(&endpoint);
    // SAFETY: `wide` is NUL-terminated UTF-16 valid for this call.
    let pipe_raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED,
            ptr::null_mut(),
        )
    };
    if pipe_raw == INVALID_HANDLE_VALUE || pipe_raw.is_null() {
        // SAFETY: Reading calling thread's last Win32 error.
        let err = unsafe { GetLastError() };
        if err == ERROR_PIPE_BUSY {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::WouldBlock,
                "local IPC endpoint busy",
            )));
        }
        return Err(OsError::Io(io::Error::from_raw_os_error(err as i32)));
    }
    let pipe = OwnedHandle(pipe_raw);
    let shutdown_event = create_manual_reset_event()?;
    let inner = Arc::new(WinPipeInner {
        pipe: pipe.into_raw(),
        shutdown_event: shutdown_event.into_raw(),
        closed: AtomicBool::new(false),
        client_active: AtomicBool::new(false),
    });
    WindowsPipeStream::new(inner, false)
}
