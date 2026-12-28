//! Local Discord Rich Presence over IPC (`#1175`) with zero external IPC crates.
//!
//! Speaks Discord's public local RPC-over-IPC protocol (`\\?\pipe\discord-ipc-{0..9}` on Windows,
//! Unix domain sockets `discord-ipc-{0..9}` on Linux, clean no-op elsewhere) on a single dedicated
//! background thread so the UI, render, guest, and audio threads never block on IPC.
//!
//! Privacy invariants:
//! - Only the publisher-supplied `<ShellVisuals DefaultDisplayName>` from `MicrosoftGame.config`
//!   (or a clean-room built-in demo name) is ever sent; folder names, paths, profile data,
//!   hardware specs, save data, title IDs, and hashes are never transmitted.
//! - Titles are never written to stderr or log buffers.
//! - [`DiscordPresenceMode::Off`] opens zero connections; [`DiscordPresenceMode::NyxiaOnly`]
//!   never emits a game title.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::config::DiscordPresenceMode;
use crate::version;

/// Public Discord Developer Portal Application ID for Nyxia (no secret or bot token).
pub const DISCORD_APPLICATION_ID: &str = "1587196909377028138";
/// Canonical Nyxia repository URL linked from the Rich Presence card.
pub const DISCORD_REPO_URL: &str = "https://github.com/jdominick05/nyxia";
/// Community Discord invite URL from the repository's homepage field.
pub const DISCORD_INVITE_URL: &str = "https://discord.gg/UGtSyKdcSW";
/// Rich Presence image asset key uploaded in the Discord Developer Portal.
pub const DISCORD_LARGE_IMAGE_KEY: &str = "nyxia_logo";
/// Fallback title shown when `DefaultDisplayName` is absent, blank, or `ms-resource:`.
pub const FALLBACK_GAME_TITLE: &str = "Playing a game";
/// Maximum character length for `details` / `state` / `large_text` fields.
pub const MAX_ACTIVITY_TEXT_LEN: usize = 128;

/// Discord IPC frame opcodes (public Discord RPC specification).
pub const OP_HANDSHAKE: u32 = 0;
pub const OP_FRAME: u32 = 1;
pub const OP_CLOSE: u32 = 2;
pub const OP_PING: u32 = 3;
pub const OP_PONG: u32 = 4;

/// Maximum incoming IPC frame payload size accepted before rejecting as corrupt (1 MiB).
const MAX_IPC_FRAME_BYTES: usize = 1024 * 1024;
/// Maximum `SET_ACTIVITY` updates allowed within [`RATE_LIMIT_WINDOW`] (strictly under Discord's
/// 5-updates-per-20-seconds gateway cap).
const RATE_LIMIT_MAX_UPDATES: usize = 4;
/// Sliding rate-limit window duration.
const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(20);
/// Default reconnect backoff progression (`15 s -> 30 s -> 60 s`).
const DEFAULT_RECONNECT_INITIAL: Duration = Duration::from_secs(15);
const DEFAULT_RECONNECT_MAX: Duration = Duration::from_secs(60);
/// Periodic connection liveness probe cadence while idle so mid-game Discord restarts recover.
const DEFAULT_PING_INTERVAL: Duration = Duration::from_secs(15);
/// Per-operation IPC read/write timeout so a stalled Discord client can never wedge the worker.
#[cfg(any(windows, target_os = "linux"))]
const DEFAULT_IPC_IO_TIMEOUT: Duration = Duration::from_secs(3);

/// Current Unix timestamp in whole seconds (used for `timestamps.start`).
#[must_use]
pub fn current_unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Sanitize a publisher-supplied title for Discord Rich Presence.
///
/// Rejects empty/whitespace strings and unresolved `ms-resource:` references, strips all Unicode
/// control characters, collapses consecutive whitespace into single spaces, and truncates cleanly
/// on a UTF-8 character boundary to [`MAX_ACTIVITY_TEXT_LEN`] characters.
#[must_use]
pub fn sanitize_presence_title(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let trimmed_raw = raw.trim();
    if trimmed_raw.is_empty() || trimmed_raw.to_ascii_lowercase().starts_with("ms-resource:") {
        return None;
    }

    let mut collapsed = String::with_capacity(trimmed_raw.len().min(MAX_ACTIVITY_TEXT_LEN * 4));
    let mut prev_space = true;
    for ch in trimmed_raw.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else if ch.is_control() {
            continue;
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    let cleaned = collapsed.trim();
    if cleaned.is_empty() || cleaned.to_ascii_lowercase().starts_with("ms-resource:") {
        return None;
    }

    if cleaned.chars().count() <= MAX_ACTIVITY_TEXT_LEN {
        return Some(cleaned.to_string());
    }
    let mut truncated: String = cleaned
        .chars()
        .take(MAX_ACTIVITY_TEXT_LEN.saturating_sub(1))
        .collect();
    let trimmed_end = truncated.trim_end().to_string();
    truncated = trimmed_end;
    truncated.push('…');
    Some(truncated)
}

/// High-level launcher/session state published to Discord Rich Presence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PresenceState {
    /// Launcher open with no active running/loading title.
    Launcher { started_at_unix: u64 },
    /// Title is launching / loading before reaching `RuntimeState::Running`.
    Loading {
        title: Option<String>,
        started_at_unix: u64,
    },
    /// Title is actively running.
    Running {
        title: Option<String>,
        started_at_unix: u64,
    },
}

impl PresenceState {
    /// Resolve the effective state after applying the user's privacy mode (`ShowTitle`,
    /// `NyxiaOnly`, or `Off`). Returns `None` when mode is [`DiscordPresenceMode::Off`].
    #[must_use]
    pub fn apply_mode(
        &self,
        mode: DiscordPresenceMode,
        launcher_started_at_unix: u64,
    ) -> Option<Self> {
        match mode {
            DiscordPresenceMode::Off => None,
            DiscordPresenceMode::NyxiaOnly => Some(Self::Launcher {
                started_at_unix: launcher_started_at_unix,
            }),
            DiscordPresenceMode::ShowTitle => Some(match self {
                Self::Launcher { started_at_unix } => Self::Launcher {
                    started_at_unix: *started_at_unix,
                },
                Self::Loading {
                    title,
                    started_at_unix,
                } => Self::Loading {
                    title: sanitize_presence_title(title.as_deref()),
                    started_at_unix: *started_at_unix,
                },
                Self::Running {
                    title,
                    started_at_unix,
                } => Self::Running {
                    title: sanitize_presence_title(title.as_deref()),
                    started_at_unix: *started_at_unix,
                },
            }),
        }
    }
}

/// Build the `SET_ACTIVITY` JSON envelope for `state` (`None` clears the activity).
///
/// When `include_extended_fields` is `true`, includes `status_display_type` and the two profile
/// `buttons`; when `false` (automatic fallback if a Discord client rejects those IPC fields),
/// keeps `large_url` and `state_url` so the card still displays cleanly with working links.
#[must_use]
pub fn build_set_activity_payload(
    pid: u32,
    nonce: u64,
    state: Option<&PresenceState>,
    version_label: &str,
    include_extended_fields: bool,
) -> Value {
    let activity = match state {
        None => Value::Null,
        Some(active) => {
            let (details, state_text, status_display_type, started_at) = match active {
                PresenceState::Launcher { started_at_unix } => (
                    "Browsing the library".to_string(),
                    "Open-source Xbox Gen9 emulator",
                    0u8,
                    *started_at_unix,
                ),
                PresenceState::Loading {
                    title,
                    started_at_unix,
                } => (
                    sanitize_presence_title(title.as_deref())
                        .unwrap_or_else(|| FALLBACK_GAME_TITLE.to_string()),
                    "Loading",
                    2u8,
                    *started_at_unix,
                ),
                PresenceState::Running {
                    title,
                    started_at_unix,
                } => (
                    sanitize_presence_title(title.as_deref())
                        .unwrap_or_else(|| FALLBACK_GAME_TITLE.to_string()),
                    "Running on Nyxia",
                    2u8,
                    *started_at_unix,
                ),
            };

            let large_text = if version_label.trim().is_empty() {
                "Nyxia".to_string()
            } else {
                format!("Nyxia {}", version_label.trim())
            };

            let mut obj = serde_json::Map::new();
            obj.insert("type".to_string(), json!(0));
            obj.insert("details".to_string(), json!(details));
            obj.insert("state".to_string(), json!(state_text));
            obj.insert("state_url".to_string(), json!(DISCORD_REPO_URL));
            obj.insert(
                "timestamps".to_string(),
                json!({
                    "start": started_at,
                }),
            );
            obj.insert(
                "assets".to_string(),
                json!({
                    "large_image": DISCORD_LARGE_IMAGE_KEY,
                    "large_text": large_text,
                    "large_url": DISCORD_REPO_URL,
                }),
            );
            if include_extended_fields {
                obj.insert(
                    "status_display_type".to_string(),
                    json!(status_display_type),
                );
                obj.insert(
                    "buttons".to_string(),
                    json!([
                        { "label": "View on GitHub", "url": DISCORD_REPO_URL },
                        { "label": "Join the Discord", "url": DISCORD_INVITE_URL },
                    ]),
                );
            }
            obj.insert("instance".to_string(), json!(false));
            Value::Object(obj)
        }
    };

    json!({
        "cmd": "SET_ACTIVITY",
        "args": {
            "pid": pid,
            "activity": activity,
        },
        "nonce": format!("nyxia-{nonce}"),
    })
}

/// Write a single Discord IPC frame (`[op: u32 LE][len: u32 LE][utf8 json bytes]`).
pub fn write_ipc_frame<W: Write + ?Sized>(
    writer: &mut W,
    opcode: u32,
    payload: &Value,
) -> io::Result<()> {
    let body =
        serde_json::to_vec(payload).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let len = u32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "IPC payload too large"))?;
    let mut header = [0u8; 8];
    header[0..4].copy_from_slice(&opcode.to_le_bytes());
    header[4..8].copy_from_slice(&len.to_le_bytes());
    writer.write_all(&header)?;
    writer.write_all(&body)?;
    writer.flush()
}

/// Read a single Discord IPC frame, handling arbitrary split/partial `Read` chunks and enforcing
/// [`MAX_IPC_FRAME_BYTES`].
pub fn read_ipc_frame<R: Read + ?Sized>(reader: &mut R) -> io::Result<(u32, Value)> {
    let mut header = [0u8; 8];
    reader.read_exact(&mut header)?;
    let opcode = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if len > MAX_IPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "IPC frame exceeds maximum size",
        ));
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    let value: Value =
        serde_json::from_slice(&body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok((opcode, value))
}

/// Perform the Discord IPC `v: 1` handshake and wait for the `DISPATCH` / `READY` frame.
pub fn perform_handshake<T: Read + Write + ?Sized>(
    transport: &mut T,
    client_id: &str,
) -> io::Result<()> {
    let hello = json!({
        "v": 1,
        "client_id": client_id,
    });
    write_ipc_frame(transport, OP_HANDSHAKE, &hello)?;

    for _ in 0..8 {
        let (op, frame) = read_ipc_frame(transport)?;
        match op {
            OP_PING => {
                write_ipc_frame(transport, OP_PONG, &frame)?;
            }
            OP_CLOSE => {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionReset,
                    "Discord closed IPC during handshake",
                ));
            }
            OP_FRAME => {
                let cmd = frame.get("cmd").and_then(Value::as_str);
                let evt = frame.get("evt").and_then(Value::as_str);
                if cmd == Some("DISPATCH") && evt == Some("READY") {
                    return Ok(());
                }
                if evt == Some("ERROR") {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "Discord rejected IPC handshake",
                    ));
                }
            }
            _ => {}
        }
    }

    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Discord IPC did not emit READY",
    ))
}

/// Object-safe bidirectional stream abstraction so unit tests run against in-memory pipes.
pub trait IpcStream: Read + Write + Send {}
impl<T: Read + Write + Send> IpcStream for T {}

/// Factory that connects to the local Discord IPC endpoint (pipes `0..=9`).
pub type IpcConnector = Box<dyn FnMut() -> io::Result<Box<dyn IpcStream>> + Send>;

/// Cross-platform cancellation signal used to interrupt an in-flight blocking IPC read/write
/// immediately when the user switches Rich Presence `Off` or closes Nyxia while Discord is hung.
struct IpcCancelSignal {
    cancelled: AtomicBool,
    #[cfg(windows)]
    event: windows_sys::Win32::Foundation::HANDLE,
    #[cfg(target_os = "linux")]
    shutdown_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
}

// SAFETY: Win32 event handles (`SetEvent`, `ResetEvent`, `WaitForMultipleObjects`, `CloseHandle`)
// are explicitly thread-safe, and on non-Windows targets all fields are `Send + Sync`.
unsafe impl Send for IpcCancelSignal {}
unsafe impl Sync for IpcCancelSignal {}

impl IpcCancelSignal {
    fn new() -> Self {
        #[cfg(windows)]
        let event = unsafe { win_ipc::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        Self {
            cancelled: AtomicBool::new(false),
            #[cfg(windows)]
            event,
            #[cfg(target_os = "linux")]
            shutdown_hook: Mutex::new(None),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn trigger(&self) {
        self.cancelled.store(true, Ordering::Release);
        #[cfg(windows)]
        if !self.event.is_null() {
            // SAFETY: `self.event` is a valid manual-reset Win32 event owned by `self`.
            unsafe {
                win_ipc::SetEvent(self.event);
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(hook) = self
            .shutdown_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            hook();
        }
    }

    fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
        #[cfg(windows)]
        if !self.event.is_null() {
            // SAFETY: `self.event` is a valid manual-reset Win32 event owned by `self`.
            unsafe {
                win_ipc::ResetEvent(self.event);
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn set_shutdown_hook(&self, hook: Option<Box<dyn Fn() + Send>>) {
        let mut slot = self.shutdown_hook.lock().unwrap_or_else(|p| p.into_inner());
        *slot = hook;
        if self.is_cancelled()
            && let Some(h) = slot.as_ref()
        {
            h();
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn clear_hook(&self) {}

    #[cfg(target_os = "linux")]
    fn clear_hook(&self) {
        self.set_shutdown_hook(None);
    }
}

#[cfg(windows)]
impl Drop for IpcCancelSignal {
    fn drop(&mut self) {
        if !self.event.is_null() {
            // SAFETY: `self.event` was created by `CreateEventW` and is owned exclusively by `self`.
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.event);
            }
        }
    }
}

#[cfg(windows)]
mod win_ipc {
    use std::ffi::c_void;
    use std::io::{self, Read, Write};
    use std::sync::Arc;
    use std::time::Duration;

    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_BROKEN_PIPE, ERROR_IO_PENDING, ERROR_OPERATION_ABORTED,
        ERROR_PIPE_NOT_CONNECTED, GetLastError, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    };

    use super::IpcCancelSignal;

    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;

    #[repr(C)]
    pub(super) struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: HANDLE,
    }

    impl Overlapped {
        fn with_event(h_event: HANDLE) -> Self {
            Self {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event,
            }
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: HANDLE,
        ) -> HANDLE;
        pub(super) fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> HANDLE;
        pub(super) fn SetEvent(h_event: HANDLE) -> i32;
        pub(super) fn ResetEvent(h_event: HANDLE) -> i32;
        fn WaitForMultipleObjects(
            n_count: u32,
            lp_handles: *const HANDLE,
            b_wait_all: i32,
            dw_milliseconds: u32,
        ) -> u32;
        fn ReadFile(
            h_file: HANDLE,
            lp_buffer: *mut c_void,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn WriteFile(
            h_file: HANDLE,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn GetOverlappedResult(
            h_file: HANDLE,
            lp_overlapped: *const Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: i32,
        ) -> i32;
        fn CancelIoEx(h_file: HANDLE, lp_overlapped: *const Overlapped) -> i32;
    }

    /// Named-pipe client using Win32 `FILE_FLAG_OVERLAPPED` I/O with bounded per-operation
    /// timeouts and immediate cancellation via [`IpcCancelSignal`].
    pub(super) struct WindowsOverlappedPipe {
        pipe: HANDLE,
        io_event: HANDLE,
        io_timeout: Duration,
        cancel: Arc<IpcCancelSignal>,
    }

    // SAFETY: Win32 file and event handles are safe to move across threads; `WindowsOverlappedPipe`
    // is never accessed concurrently from multiple threads (`&mut self` for Read/Write).
    unsafe impl Send for WindowsOverlappedPipe {}

    impl WindowsOverlappedPipe {
        pub(super) fn connect_path(
            path: &str,
            io_timeout: Duration,
            cancel: Arc<IpcCancelSignal>,
        ) -> io::Result<Self> {
            let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: `wide` is NUL-terminated UTF-16 valid for the call.
            let pipe = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    std::ptr::null_mut(),
                )
            };
            if pipe == INVALID_HANDLE_VALUE || pipe.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: Creating an unnamed manual-reset event requires no external pointers.
            let io_event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if io_event.is_null() {
                let err = io::Error::last_os_error();
                // SAFETY: `pipe` was just opened by `CreateFileW`.
                unsafe {
                    CloseHandle(pipe);
                }
                return Err(err);
            }
            Ok(Self {
                pipe,
                io_event,
                io_timeout,
                cancel,
            })
        }

        fn wait_pending(&self, overlapped: &mut Overlapped, is_read: bool) -> io::Result<usize> {
            let timeout_ms = u32::try_from(self.io_timeout.as_millis()).unwrap_or(u32::MAX - 1);
            let mut handles = [self.io_event, std::ptr::null_mut()];
            let count = if !self.cancel.event.is_null() {
                handles[1] = self.cancel.event;
                2
            } else {
                1
            };
            // SAFETY: `handles[..count]` are valid waitable event handles alive for this call.
            let wait_res =
                unsafe { WaitForMultipleObjects(count, handles.as_ptr(), 0, timeout_ms) };
            let mut transferred: u32 = 0;
            if wait_res == WAIT_OBJECT_0 {
                // SAFETY: `self.pipe` and `overlapped` are valid; `bWait = 1` ensures completion.
                let ok = unsafe { GetOverlappedResult(self.pipe, overlapped, &mut transferred, 1) };
                if ok != 0 {
                    return Ok(transferred as usize);
                }
                let err_code = unsafe { GetLastError() };
                if is_read
                    && (err_code == ERROR_BROKEN_PIPE || err_code == ERROR_PIPE_NOT_CONNECTED)
                {
                    return Ok(0);
                }
                return Err(io::Error::from_raw_os_error(err_code as i32));
            }

            // Timeout, cancellation, or wait failure: cancel this specific overlapped request and
            // wait for kernel completion via `GetOverlappedResult(..., TRUE)` BEFORE returning so
            // the kernel never writes to stack `overlapped` or caller's buffer after return.
            // SAFETY: `self.pipe` and `overlapped` remain live until `GetOverlappedResult` returns.
            unsafe {
                let _ = CancelIoEx(self.pipe, overlapped);
                let _ = GetOverlappedResult(self.pipe, overlapped, &mut transferred, 1);
            }
            if wait_res == WAIT_OBJECT_0 + 1 || self.cancel.is_cancelled() {
                Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Discord IPC cancelled",
                ))
            } else if wait_res == WAIT_TIMEOUT {
                Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Discord IPC operation timed out",
                ))
            } else {
                Err(io::Error::last_os_error())
            }
        }
    }

    impl Read for WindowsOverlappedPipe {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            if self.cancel.is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Discord IPC cancelled",
                ));
            }
            let to_read = u32::try_from(buf.len()).unwrap_or(u32::MAX);
            // SAFETY: `self.io_event` is a valid manual-reset event owned by `self`.
            unsafe {
                ResetEvent(self.io_event);
            }
            let mut overlapped = Overlapped::with_event(self.io_event);
            let mut read_bytes: u32 = 0;
            // SAFETY: `buf` and `overlapped` remain pinned on stack until synchronous completion
            // or `wait_pending` finishes `GetOverlappedResult(..., TRUE)`.
            let ok = unsafe {
                ReadFile(
                    self.pipe,
                    buf.as_mut_ptr().cast::<c_void>(),
                    to_read,
                    &mut read_bytes,
                    &mut overlapped,
                )
            };
            if ok != 0 {
                return Ok(read_bytes as usize);
            }
            let err_code = unsafe { GetLastError() };
            match err_code {
                ERROR_IO_PENDING => self.wait_pending(&mut overlapped, true),
                ERROR_BROKEN_PIPE | ERROR_PIPE_NOT_CONNECTED => Ok(0),
                ERROR_OPERATION_ABORTED => Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Discord IPC read aborted",
                )),
                _ => Err(io::Error::from_raw_os_error(err_code as i32)),
            }
        }
    }

    impl Write for WindowsOverlappedPipe {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            if self.cancel.is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Discord IPC cancelled",
                ));
            }
            let to_write = u32::try_from(buf.len()).unwrap_or(u32::MAX);
            // SAFETY: `self.io_event` is a valid manual-reset event owned by `self`.
            unsafe {
                ResetEvent(self.io_event);
            }
            let mut overlapped = Overlapped::with_event(self.io_event);
            let mut written_bytes: u32 = 0;
            // SAFETY: `buf` and `overlapped` remain pinned on stack until synchronous completion
            // or `wait_pending` finishes `GetOverlappedResult(..., TRUE)`.
            let ok = unsafe {
                WriteFile(
                    self.pipe,
                    buf.as_ptr(),
                    to_write,
                    &mut written_bytes,
                    (&raw mut overlapped).cast::<c_void>(),
                )
            };
            if ok != 0 {
                return Ok(written_bytes as usize);
            }
            let err_code = unsafe { GetLastError() };
            match err_code {
                ERROR_IO_PENDING => self.wait_pending(&mut overlapped, false),
                ERROR_OPERATION_ABORTED => Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Discord IPC write aborted",
                )),
                _ => Err(io::Error::from_raw_os_error(err_code as i32)),
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for WindowsOverlappedPipe {
        fn drop(&mut self) {
            // SAFETY: Both handles were created by this struct and are not shared.
            unsafe {
                CloseHandle(self.io_event);
                CloseHandle(self.pipe);
            }
        }
    }
}

#[cfg(windows)]
fn default_ipc_connector(cancel: Arc<IpcCancelSignal>) -> IpcConnector {
    Box::new(move || {
        let mut last_err = io::Error::new(io::ErrorKind::NotFound, "Discord IPC pipe not found");
        for idx in 0..10u8 {
            let path = format!(r"\\?\pipe\discord-ipc-{idx}");
            match win_ipc::WindowsOverlappedPipe::connect_path(
                &path,
                DEFAULT_IPC_IO_TIMEOUT,
                Arc::clone(&cancel),
            ) {
                Ok(pipe) => return Ok(Box::new(pipe)),
                Err(err) => last_err = err,
            }
        }
        Err(last_err)
    })
}

#[cfg(target_os = "linux")]
fn default_ipc_connector(cancel: Arc<IpcCancelSignal>) -> IpcConnector {
    use std::net::Shutdown;
    Box::new(move || {
        let mut dirs: Vec<std::path::PathBuf> = Vec::new();
        for key in ["XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP"] {
            if let Some(val) = std::env::var_os(key)
                && !val.is_empty()
            {
                let base = std::path::PathBuf::from(val);
                dirs.push(base.clone());
                dirs.push(base.join("app/com.discordapp.Discord"));
                dirs.push(base.join("snap.discord"));
                dirs.push(base.join("discord-ipc"));
            }
        }
        let tmp = std::path::PathBuf::from("/tmp");
        if !dirs.contains(&tmp) {
            dirs.push(tmp);
        }

        let mut last_err = io::Error::new(io::ErrorKind::NotFound, "Discord IPC socket not found");
        for dir in dirs {
            for idx in 0..10u8 {
                let path = dir.join(format!("discord-ipc-{idx}"));
                match std::os::unix::net::UnixStream::connect(&path) {
                    Ok(stream) => {
                        let _ = stream.set_read_timeout(Some(DEFAULT_IPC_IO_TIMEOUT));
                        let _ = stream.set_write_timeout(Some(DEFAULT_IPC_IO_TIMEOUT));
                        if let Ok(cloned) = stream.try_clone() {
                            cancel.set_shutdown_hook(Some(Box::new(move || {
                                let _ = cloned.shutdown(Shutdown::Both);
                            })));
                        }
                        return Ok(Box::new(stream));
                    }
                    Err(err) => last_err = err,
                }
            }
        }
        Err(last_err)
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
fn default_ipc_connector(_cancel: Arc<IpcCancelSignal>) -> IpcConnector {
    Box::new(|| {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Discord IPC is not enabled on this platform",
        ))
    })
}

/// Tuning parameters for the background worker (injectable in unit tests for instant timing).
#[derive(Debug, Clone, Copy)]
struct WorkerTiming {
    reconnect_initial: Duration,
    reconnect_max: Duration,
    ping_interval: Duration,
    rate_limit_window: Duration,
    rate_limit_max_updates: usize,
}

impl Default for WorkerTiming {
    fn default() -> Self {
        Self {
            reconnect_initial: DEFAULT_RECONNECT_INITIAL,
            reconnect_max: DEFAULT_RECONNECT_MAX,
            ping_interval: DEFAULT_PING_INTERVAL,
            rate_limit_window: RATE_LIMIT_WINDOW,
            rate_limit_max_updates: RATE_LIMIT_MAX_UPDATES,
        }
    }
}

struct SharedState {
    mode: DiscordPresenceMode,
    desired: PresenceState,
    launcher_started_at_unix: u64,
    shutdown: bool,
    in_io: bool,
    finished: bool,
    revision: u64,
}

/// Non-blocking handle owning the background Discord Rich Presence thread.
///
/// Dropping the handle requests a best-effort activity clear and joins the worker thread.
pub struct DiscordPresenceHandle {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    cancel: Arc<IpcCancelSignal>,
    worker: Option<JoinHandle<()>>,
}

impl DiscordPresenceHandle {
    /// Start the live Discord Rich Presence background worker for the GUI launcher.
    ///
    /// When `initial_mode` is [`DiscordPresenceMode::Off`], the worker parks quietly without
    /// opening any pipe or socket until the mode is switched on.
    #[must_use]
    pub fn spawn(initial_mode: DiscordPresenceMode, launcher_started_at_unix: u64) -> Self {
        let cancel = Arc::new(IpcCancelSignal::new());
        let connector = default_ipc_connector(Arc::clone(&cancel));
        Self::spawn_with_connector_and_cancel(
            initial_mode,
            launcher_started_at_unix,
            DISCORD_APPLICATION_ID.to_string(),
            version::display_version().to_string(),
            connector,
            cancel,
            WorkerTiming::default(),
        )
    }

    #[cfg(test)]
    fn spawn_with_connector(
        initial_mode: DiscordPresenceMode,
        launcher_started_at_unix: u64,
        client_id: String,
        version_label: String,
        connector: IpcConnector,
        timing: WorkerTiming,
    ) -> Self {
        Self::spawn_with_connector_and_cancel(
            initial_mode,
            launcher_started_at_unix,
            client_id,
            version_label,
            connector,
            Arc::new(IpcCancelSignal::new()),
            timing,
        )
    }

    fn spawn_with_connector_and_cancel(
        initial_mode: DiscordPresenceMode,
        launcher_started_at_unix: u64,
        client_id: String,
        version_label: String,
        connector: IpcConnector,
        cancel: Arc<IpcCancelSignal>,
        timing: WorkerTiming,
    ) -> Self {
        let shared = Arc::new((
            Mutex::new(SharedState {
                mode: initial_mode,
                desired: PresenceState::Launcher {
                    started_at_unix: launcher_started_at_unix,
                },
                launcher_started_at_unix,
                shutdown: false,
                in_io: false,
                finished: false,
                revision: 1,
            }),
            Condvar::new(),
        ));
        let shared_bg = Arc::clone(&shared);
        let cancel_bg = Arc::clone(&cancel);
        let worker = thread::Builder::new()
            .name("nyxia-discord-rpc".to_string())
            .spawn(move || {
                run_worker_loop(
                    Arc::clone(&shared_bg),
                    cancel_bg,
                    client_id,
                    version_label,
                    connector,
                    timing,
                );
                let (lock, cvar) = &*shared_bg;
                let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
                st.in_io = false;
                st.finished = true;
                cvar.notify_all();
            })
            .ok();
        Self {
            shared,
            cancel,
            worker,
        }
    }

    /// Update the live privacy mode without restarting the application. Non-blocking.
    pub fn set_mode(&self, mode: DiscordPresenceMode) {
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.mode != mode {
            st.mode = mode;
            st.revision = st.revision.wrapping_add(1);
            // If the worker is currently blocked inside an IPC read/write against a stalled peer,
            // interrupt it immediately so switching to `Off` takes effect right away.
            if mode == DiscordPresenceMode::Off && st.in_io {
                self.cancel.trigger();
            }
            cvar.notify_all();
        }
    }

    /// Post a new desired presence state (latest-state-wins, deduplicated). Non-blocking.
    pub fn set_state(&self, state: PresenceState) {
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.desired != state {
            st.desired = state;
            st.revision = st.revision.wrapping_add(1);
            cvar.notify_one();
        }
    }
}

impl Drop for DiscordPresenceHandle {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        // Phase 1 (100 ms): let an idle/healthy worker wake up and send its best-effort
        // `activity: null` clear frame cleanly before cancelling in-flight I/O.
        let grace_deadline = Instant::now() + Duration::from_millis(100);
        let hard_deadline = grace_deadline + Duration::from_millis(300);
        let worker_finished = {
            let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
            st.shutdown = true;
            st.revision = st.revision.wrapping_add(1);
            cvar.notify_all();
            while !st.finished {
                let remaining = grace_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (guard, _) = cvar
                    .wait_timeout(st, remaining)
                    .unwrap_or_else(|p| p.into_inner());
                st = guard;
            }
            // Phase 2: worker did not finish in grace window (e.g. wedged in I/O on a hung Discord
            // peer) — trigger OS cancellation (`CancelIoEx` / `Shutdown::Both`) and wait briefly.
            if !st.finished {
                self.cancel.trigger();
                while !st.finished {
                    let remaining = hard_deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    let (guard, _) = cvar
                        .wait_timeout(st, remaining)
                        .unwrap_or_else(|p| p.into_inner());
                    st = guard;
                }
            }
            st.finished
        };
        if let Some(handle) = self.worker.take()
            && worker_finished
        {
            let _ = handle.join();
        }
    }
}

enum SendOutcome {
    Accepted,
    RejectedByDiscord,
    TransportError,
}

fn send_set_activity_and_await_reply(
    stream: &mut dyn IpcStream,
    pid: u32,
    nonce: u64,
    state: Option<&PresenceState>,
    version_label: &str,
    include_extended_fields: bool,
) -> SendOutcome {
    let payload =
        build_set_activity_payload(pid, nonce, state, version_label, include_extended_fields);
    if write_ipc_frame(stream, OP_FRAME, &payload).is_err() {
        return SendOutcome::TransportError;
    }
    let expected_nonce = format!("nyxia-{nonce}");
    let mut non_pong_frames = 0u32;
    let mut total_frames = 0u32;
    while non_pong_frames < 8 && total_frames < 1024 {
        total_frames += 1;
        let Ok((op, frame)) = read_ipc_frame(stream) else {
            return SendOutcome::TransportError;
        };
        match op {
            OP_PONG => continue,
            OP_PING => {
                non_pong_frames += 1;
                if write_ipc_frame(stream, OP_PONG, &frame).is_err() {
                    return SendOutcome::TransportError;
                }
            }
            OP_CLOSE => return SendOutcome::TransportError,
            OP_FRAME => {
                non_pong_frames += 1;
                if frame.get("nonce").and_then(Value::as_str) == Some(expected_nonce.as_str()) {
                    return if frame.get("evt").and_then(Value::as_str) == Some("ERROR") {
                        SendOutcome::RejectedByDiscord
                    } else {
                        SendOutcome::Accepted
                    };
                }
            }
            _ => {
                non_pong_frames += 1;
            }
        }
    }
    // Fail closed when the peer never acknowledged our nonce so dedupe does not suppress retries.
    SendOutcome::TransportError
}

struct RateLimiter {
    window: Duration,
    max_updates: usize,
    sent_at: VecDeque<Instant>,
}

impl RateLimiter {
    fn new(window: Duration, max_updates: usize) -> Self {
        Self {
            window,
            max_updates: max_updates.max(1),
            sent_at: VecDeque::with_capacity(max_updates.max(1)),
        }
    }

    fn prune(&mut self, now: Instant) {
        while let Some(&oldest) = self.sent_at.front() {
            if now.saturating_duration_since(oldest) >= self.window {
                self.sent_at.pop_front();
            } else {
                break;
            }
        }
    }

    fn delay_until_allowed(&mut self, now: Instant) -> Option<Duration> {
        self.prune(now);
        if self.sent_at.len() < self.max_updates {
            None
        } else {
            let oldest = *self.sent_at.front()?;
            let elapsed = now.saturating_duration_since(oldest);
            Some(
                self.window
                    .saturating_sub(elapsed)
                    .max(Duration::from_millis(1)),
            )
        }
    }

    fn record_sent(&mut self, now: Instant) {
        self.prune(now);
        self.sent_at.push_back(now);
    }
}

struct InIoGuard<'a> {
    shared: &'a (Mutex<SharedState>, Condvar),
}

impl<'a> InIoGuard<'a> {
    fn enter(shared: &'a (Mutex<SharedState>, Condvar)) -> Self {
        let mut st = shared.0.lock().unwrap_or_else(|p| p.into_inner());
        st.in_io = true;
        drop(st);
        Self { shared }
    }
}

impl Drop for InIoGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
        st.in_io = false;
    }
}

fn run_worker_loop(
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    cancel: Arc<IpcCancelSignal>,
    client_id: String,
    version_label: String,
    mut connector: IpcConnector,
    timing: WorkerTiming,
) {
    let pid = std::process::id();
    let mut conn: Option<Box<dyn IpcStream>> = None;
    let mut last_sent: Option<Option<PresenceState>> = None;
    let mut include_extended_fields = true;
    let mut nonce: u64 = 1;
    let mut backoff = timing.reconnect_initial;
    let mut next_reconnect_at: Option<Instant> = None;
    let mut last_io_at = Instant::now();
    let mut logged_unavailable = false;
    let mut rate_limiter =
        RateLimiter::new(timing.rate_limit_window, timing.rate_limit_max_updates);

    loop {
        let (mode, desired, launcher_started_at, shutdown, seen_rev) = {
            let (lock, _) = &*shared;
            let st = lock.lock().unwrap_or_else(|p| p.into_inner());
            (
                st.mode,
                st.desired.clone(),
                st.launcher_started_at_unix,
                st.shutdown,
                st.revision,
            )
        };

        if shutdown {
            if let Some(mut stream) = conn.take() {
                let clear_payload =
                    build_set_activity_payload(pid, nonce, None, &version_label, false);
                let _io = InIoGuard::enter(&shared);
                let _ = write_ipc_frame(stream.as_mut(), OP_FRAME, &clear_payload);
            }
            cancel.clear_hook();
            return;
        }

        let effective = desired.apply_mode(mode, launcher_started_at);

        // Mode == Off: clear any active activity, disconnect, and park until mode changes or exit.
        if effective.is_none() {
            if let Some(mut stream) = conn.take() {
                let clear_payload =
                    build_set_activity_payload(pid, nonce, None, &version_label, false);
                nonce = nonce.wrapping_add(1);
                let _io = InIoGuard::enter(&shared);
                let _ = write_ipc_frame(stream.as_mut(), OP_FRAME, &clear_payload);
            }
            cancel.clear_hook();
            last_sent = None;
            next_reconnect_at = None;
            backoff = timing.reconnect_initial;
            wait_for_change(&shared, seen_rev, None);
            continue;
        }

        // Connect if disconnected and backoff window allows.
        if conn.is_none() {
            let now = Instant::now();
            if let Some(when) = next_reconnect_at
                && now < when
            {
                wait_for_change(&shared, seen_rev, Some(when.saturating_duration_since(now)));
                continue;
            }
            // Reset cancellation under the state lock only when still active so a concurrent
            // `set_mode(Off)` or `Drop` can never have its cancel signal lost.
            let still_active = {
                let st = shared.0.lock().unwrap_or_else(|p| p.into_inner());
                if !st.shutdown && st.mode != DiscordPresenceMode::Off {
                    cancel.reset();
                    true
                } else {
                    false
                }
            };
            if !still_active {
                continue;
            }
            let handshake_result = {
                let _io = InIoGuard::enter(&shared);
                connector().and_then(|mut stream| {
                    perform_handshake(stream.as_mut(), &client_id)?;
                    Ok(stream)
                })
            };
            match handshake_result {
                Ok(stream) => {
                    // Recheck mode/shutdown right after handshake so toggling `Off` while
                    // handshaking never publishes a stale pre-Off activity.
                    let aborted = {
                        let st = shared.0.lock().unwrap_or_else(|p| p.into_inner());
                        st.shutdown || st.mode == DiscordPresenceMode::Off
                    };
                    if aborted {
                        drop(stream);
                        cancel.clear_hook();
                        continue;
                    }
                    conn = Some(stream);
                    last_sent = None;
                    include_extended_fields = true;
                    next_reconnect_at = None;
                    backoff = timing.reconnect_initial;
                    last_io_at = Instant::now();
                }
                Err(_) => {
                    cancel.clear_hook();
                    schedule_reconnect(
                        &mut next_reconnect_at,
                        &mut backoff,
                        timing.reconnect_max,
                        &mut logged_unavailable,
                    );
                    continue;
                }
            }
        }

        // Connected: send only when effective state changed (subject to rate limit).
        let needs_send = last_sent.as_ref() != Some(&effective);
        if needs_send {
            let now = Instant::now();
            if let Some(wait) = rate_limiter.delay_until_allowed(now) {
                wait_for_change(&shared, seen_rev, Some(wait));
                continue;
            }
            // Re-verify mode/shutdown right before writing `SET_ACTIVITY`.
            let stale_or_stopping = {
                let st = shared.0.lock().unwrap_or_else(|p| p.into_inner());
                st.shutdown || st.mode == DiscordPresenceMode::Off || st.revision != seen_rev
            };
            if stale_or_stopping {
                continue;
            }
            let Some(stream) = conn.as_mut() else {
                continue;
            };
            let cur_nonce = nonce;
            nonce = nonce.wrapping_add(1);
            let outcome = {
                let _io = InIoGuard::enter(&shared);
                send_set_activity_and_await_reply(
                    stream.as_mut(),
                    pid,
                    cur_nonce,
                    effective.as_ref(),
                    &version_label,
                    include_extended_fields,
                )
            };
            match outcome {
                SendOutcome::Accepted => {
                    rate_limiter.record_sent(Instant::now());
                    last_sent = Some(effective);
                    last_io_at = Instant::now();
                }
                SendOutcome::RejectedByDiscord if include_extended_fields => {
                    // Automatic IPC fallback if a Discord client rejects `buttons` or
                    // `status_display_type`: keep `large_url` and `state_url` and retry once.
                    rate_limiter.record_sent(Instant::now());
                    include_extended_fields = false;
                    let retry_nonce = nonce;
                    nonce = nonce.wrapping_add(1);
                    let retry_outcome = {
                        let _io = InIoGuard::enter(&shared);
                        send_set_activity_and_await_reply(
                            stream.as_mut(),
                            pid,
                            retry_nonce,
                            effective.as_ref(),
                            &version_label,
                            false,
                        )
                    };
                    match retry_outcome {
                        SendOutcome::Accepted => {
                            rate_limiter.record_sent(Instant::now());
                            last_sent = Some(effective);
                            last_io_at = Instant::now();
                        }
                        SendOutcome::RejectedByDiscord | SendOutcome::TransportError => {
                            // Do not mark rejected/unacknowledged updates as delivered; drop and
                            // reconnect on the normal backoff schedule.
                            rate_limiter.record_sent(Instant::now());
                            conn = None;
                            cancel.clear_hook();
                            last_sent = None;
                            schedule_reconnect(
                                &mut next_reconnect_at,
                                &mut backoff,
                                timing.reconnect_max,
                                &mut logged_unavailable,
                            );
                        }
                    }
                }
                SendOutcome::RejectedByDiscord | SendOutcome::TransportError => {
                    conn = None;
                    cancel.clear_hook();
                    last_sent = None;
                    schedule_reconnect(
                        &mut next_reconnect_at,
                        &mut backoff,
                        timing.reconnect_max,
                        &mut logged_unavailable,
                    );
                }
            }
            continue;
        }

        // Idle & connected: wake immediately on any state/mode/shutdown change, or probe pipe
        // liveness on `ping_interval` (draining the matching `OP_PONG`) so mid-game Discord
        // restarts reconnect cleanly and unread pongs never fill the OS pipe buffer.
        let elapsed_since_io = Instant::now().saturating_duration_since(last_io_at);
        if elapsed_since_io >= timing.ping_interval {
            let alive = {
                let _io = InIoGuard::enter(&shared);
                conn.as_mut()
                    .is_some_and(|stream| probe_connection_liveness(stream.as_mut()))
            };
            if alive {
                last_io_at = Instant::now();
            } else {
                conn = None;
                cancel.clear_hook();
                last_sent = None;
                schedule_reconnect(
                    &mut next_reconnect_at,
                    &mut backoff,
                    timing.reconnect_max,
                    &mut logged_unavailable,
                );
                continue;
            }
        }
        let wait_time = timing
            .ping_interval
            .saturating_sub(Instant::now().saturating_duration_since(last_io_at))
            .max(Duration::from_millis(10));
        wait_for_change(&shared, seen_rev, Some(wait_time));
    }
}

fn probe_connection_liveness(stream: &mut dyn IpcStream) -> bool {
    if write_ipc_frame(stream, OP_PING, &json!({})).is_err() {
        return false;
    }
    for _ in 0..8 {
        let Ok((op, frame)) = read_ipc_frame(stream) else {
            return false;
        };
        match op {
            OP_PONG => return true,
            OP_PING => {
                if write_ipc_frame(stream, OP_PONG, &frame).is_err() {
                    return false;
                }
            }
            OP_CLOSE => return false,
            _ => {}
        }
    }
    // Fail closed if the peer never echoed `OP_PONG`.
    false
}

fn schedule_reconnect(
    next_reconnect_at: &mut Option<Instant>,
    backoff: &mut Duration,
    max_backoff: Duration,
    logged_unavailable: &mut bool,
) {
    if !*logged_unavailable {
        eprintln!("[nyxia-discord] Discord IPC unavailable; will retry quietly");
        *logged_unavailable = true;
    }
    *next_reconnect_at = Some(Instant::now() + *backoff);
    *backoff = backoff.saturating_mul(2).min(max_backoff);
}

fn wait_for_change(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    seen_rev: u64,
    timeout: Option<Duration>,
) {
    let (lock, cvar) = &**shared;
    let st = lock.lock().unwrap_or_else(|p| p.into_inner());
    if st.revision != seen_rev || st.shutdown {
        return;
    }
    match timeout {
        Some(dur) => {
            drop(cvar.wait_timeout(st, dur));
        }
        None => {
            drop(cvar.wait(st));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Deterministic in-memory bidirectional byte pipe supporting arbitrary split reads.
    #[derive(Clone)]
    struct PipeHalf {
        rx: Arc<(Mutex<PipeBuf>, Condvar)>,
        tx: Arc<(Mutex<PipeBuf>, Condvar)>,
        max_read_chunk: usize,
    }

    struct PipeBuf {
        bytes: VecDeque<u8>,
        closed: bool,
    }

    fn make_pipe_pair(client_read_chunk: usize) -> (PipeHalf, PipeHalf) {
        let a_to_b = Arc::new((
            Mutex::new(PipeBuf {
                bytes: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let b_to_a = Arc::new((
            Mutex::new(PipeBuf {
                bytes: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let client = PipeHalf {
            rx: Arc::clone(&b_to_a),
            tx: Arc::clone(&a_to_b),
            max_read_chunk: client_read_chunk.max(1),
        };
        let server = PipeHalf {
            rx: a_to_b,
            tx: b_to_a,
            max_read_chunk: usize::MAX,
        };
        (client, server)
    }

    impl PipeHalf {
        fn close_both(&self) {
            for end in [&self.rx, &self.tx] {
                let (lock, cvar) = &**end;
                let mut buf = lock.lock().unwrap();
                buf.closed = true;
                cvar.notify_all();
            }
        }
    }

    impl Drop for PipeHalf {
        fn drop(&mut self) {
            let (lock, cvar) = &*self.tx;
            let mut buf = lock.lock().unwrap();
            buf.closed = true;
            cvar.notify_all();
        }
    }

    impl Read for PipeHalf {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let (lock, cvar) = &*self.rx;
            let mut buf = lock.lock().unwrap();
            while buf.bytes.is_empty() && !buf.closed {
                buf = cvar.wait(buf).unwrap();
            }
            if buf.bytes.is_empty() {
                return Ok(0);
            }
            let take = out.len().min(self.max_read_chunk).min(buf.bytes.len());
            for slot in &mut out[..take] {
                *slot = buf.bytes.pop_front().unwrap();
            }
            Ok(take)
        }
    }

    impl Write for PipeHalf {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            let (lock, cvar) = &*self.tx;
            let mut buf = lock.lock().unwrap();
            if buf.closed {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"));
            }
            buf.bytes.extend(data);
            cvar.notify_all();
            Ok(data.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn fast_timing() -> WorkerTiming {
        WorkerTiming {
            reconnect_initial: Duration::from_millis(15),
            reconnect_max: Duration::from_millis(40),
            ping_interval: Duration::from_millis(25),
            rate_limit_window: Duration::from_secs(20),
            rate_limit_max_updates: 4,
        }
    }

    fn wait_for_len<T>(vec: &Mutex<Vec<T>>, expected: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if vec.lock().unwrap().len() >= expected {
                return true;
            }
            thread::sleep(Duration::from_millis(5));
        }
        vec.lock().unwrap().len() >= expected
    }

    #[test]
    fn framing_round_trips_and_handles_one_byte_split_reads() {
        let (mut client, mut server) = make_pipe_pair(1);
        let payload = json!({"v": 1, "client_id": DISCORD_APPLICATION_ID});
        write_ipc_frame(&mut server, OP_HANDSHAKE, &payload).expect("write");
        let (op, parsed) = read_ipc_frame(&mut client).expect("split read");
        assert_eq!(op, OP_HANDSHAKE);
        assert_eq!(parsed, payload);
    }

    #[test]
    fn framing_rejects_oversized_frame_header() {
        let mut fake = io::Cursor::new([
            1u8, 0, 0, 0, // opcode = 1
            0xFF, 0xFF, 0xFF, 0x7F, // len > MAX_IPC_FRAME_BYTES
        ]);
        let err = read_ipc_frame(&mut fake).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn sanitize_presence_title_strips_controls_collapses_spaces_and_truncates_utf8() {
        assert_eq!(sanitize_presence_title(None), None);
        assert_eq!(sanitize_presence_title(Some("   \r\n\t  ")), None);
        assert_eq!(
            sanitize_presence_title(Some("ms-resource:DisplayName")),
            None
        );
        assert_eq!(
            sanitize_presence_title(Some("  MS-RESOURCE://Title/App  ")),
            None
        );
        assert_eq!(
            sanitize_presence_title(Some("Sample\x00\x07  Homebrew\n\tTitle  ")).as_deref(),
            Some("Sample Homebrew Title")
        );

        // Multibyte UTF-8 truncation must land cleanly on a char boundary <= 128 chars.
        let long_utf8 = "★".repeat(200);
        let truncated = sanitize_presence_title(Some(&long_utf8)).expect("truncated");
        assert_eq!(truncated.chars().count(), MAX_ACTIVITY_TEXT_LEN);
        assert!(truncated.ends_with('…'));
    }

    #[test]
    fn activity_payloads_match_spec_table_for_launcher_loading_running_and_fallback() {
        let launcher = build_set_activity_payload(
            4242,
            1,
            Some(&PresenceState::Launcher {
                started_at_unix: 1000,
            }),
            "v0.1.0-alpha.1",
            true,
        );
        assert_eq!(launcher["cmd"], "SET_ACTIVITY");
        assert_eq!(launcher["args"]["pid"], 4242);
        let act = &launcher["args"]["activity"];
        assert_eq!(act["type"], 0);
        assert_eq!(act["details"], "Browsing the library");
        assert_eq!(act["state"], "Open-source Xbox Gen9 emulator");
        assert_eq!(act["status_display_type"], 0);
        assert_eq!(act["timestamps"]["start"], 1000);
        assert_eq!(act["assets"]["large_image"], DISCORD_LARGE_IMAGE_KEY);
        assert_eq!(act["assets"]["large_text"], "Nyxia v0.1.0-alpha.1");
        assert_eq!(act["assets"]["large_url"], DISCORD_REPO_URL);
        assert_eq!(act["state_url"], DISCORD_REPO_URL);
        assert_eq!(act["buttons"][0]["label"], "View on GitHub");
        assert_eq!(act["buttons"][0]["url"], DISCORD_REPO_URL);
        assert_eq!(act["buttons"][1]["label"], "Join the Discord");
        assert_eq!(act["buttons"][1]["url"], DISCORD_INVITE_URL);

        let loading = build_set_activity_payload(
            4242,
            2,
            Some(&PresenceState::Loading {
                title: Some("Synthetic Homebrew".to_string()),
                started_at_unix: 2000,
            }),
            "v0.1.0-alpha.1",
            true,
        );
        assert_eq!(loading["args"]["activity"]["details"], "Synthetic Homebrew");
        assert_eq!(loading["args"]["activity"]["state"], "Loading");
        assert_eq!(loading["args"]["activity"]["status_display_type"], 2);
        assert_eq!(loading["args"]["activity"]["timestamps"]["start"], 2000);

        let running_fallback = build_set_activity_payload(
            4242,
            3,
            Some(&PresenceState::Running {
                title: Some("ms-resource:GameTitle".to_string()),
                started_at_unix: 2000,
            }),
            "v0.1.0-alpha.1",
            true,
        );
        assert_eq!(
            running_fallback["args"]["activity"]["details"],
            FALLBACK_GAME_TITLE
        );
        assert_eq!(
            running_fallback["args"]["activity"]["state"],
            "Running on Nyxia"
        );
        assert_eq!(
            running_fallback["args"]["activity"]["status_display_type"],
            2
        );

        let clear = build_set_activity_payload(4242, 4, None, "v0.1.0-alpha.1", true);
        assert!(clear["args"]["activity"].is_null());
    }

    #[test]
    fn off_mode_opens_zero_connections_and_nyxia_only_never_emits_title() {
        let connects = Arc::new(AtomicUsize::new(0));
        let connects_bg = Arc::clone(&connects);
        let handle = DiscordPresenceHandle::spawn_with_connector(
            DiscordPresenceMode::Off,
            1000,
            DISCORD_APPLICATION_ID.to_string(),
            "v0.1.0".to_string(),
            Box::new(move || {
                connects_bg.fetch_add(1, Ordering::SeqCst);
                Err(io::Error::new(io::ErrorKind::NotFound, "no pipe"))
            }),
            fast_timing(),
        );
        handle.set_state(PresenceState::Running {
            title: Some("Synthetic Title".to_string()),
            started_at_unix: 1050,
        });
        thread::sleep(Duration::from_millis(60));
        assert_eq!(
            connects.load(Ordering::SeqCst),
            0,
            "Off mode must never attempt an IPC connection"
        );
        drop(handle);

        // NyxiaOnly mode maps Running/Loading strictly to the Launcher card with launcher timestamp.
        let running = PresenceState::Running {
            title: Some("Synthetic Title".to_string()),
            started_at_unix: 9999,
        };
        assert_eq!(
            running.apply_mode(DiscordPresenceMode::NyxiaOnly, 1234),
            Some(PresenceState::Launcher {
                started_at_unix: 1234
            })
        );
    }

    #[test]
    fn worker_handles_handshake_dedupe_live_mode_switch_reconnect_and_clear_on_exit() {
        let received_activities: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let handshakes: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_handles: Arc<Mutex<Vec<PipeHalf>>> = Arc::new(Mutex::new(Vec::new()));
        let reject_first_extended = Arc::new(AtomicBool::new(true));

        let recv_bg = Arc::clone(&received_activities);
        let hs_bg = Arc::clone(&handshakes);
        let srv_bg = Arc::clone(&server_handles);
        let reject_bg = Arc::clone(&reject_first_extended);

        let handle = DiscordPresenceHandle::spawn_with_connector(
            DiscordPresenceMode::ShowTitle,
            5000,
            DISCORD_APPLICATION_ID.to_string(),
            "v0.1.0".to_string(),
            Box::new(move || {
                let (client, mut server) = make_pipe_pair(3); // split 3-byte reads
                srv_bg.lock().unwrap().push(server.clone());
                let recv = Arc::clone(&recv_bg);
                let hs = Arc::clone(&hs_bg);
                let rej = Arc::clone(&reject_bg);
                thread::spawn(move || {
                    let Ok((op, hello)) = read_ipc_frame(&mut server) else {
                        return;
                    };
                    if op != OP_HANDSHAKE {
                        return;
                    }
                    hs.lock().unwrap().push(hello);
                    // Send a PING before READY to prove handshake handles interleaved PINGs.
                    let _ = write_ipc_frame(&mut server, OP_PING, &json!({"ping": 1}));
                    if let Ok((pong_op, _)) = read_ipc_frame(&mut server)
                        && pong_op != OP_PONG
                    {
                        return;
                    }
                    let _ = write_ipc_frame(
                        &mut server,
                        OP_FRAME,
                        &json!({"cmd": "DISPATCH", "evt": "READY", "data": {}}),
                    );
                    while let Ok((op, frame)) = read_ipc_frame(&mut server) {
                        if op == OP_PING {
                            let _ = write_ipc_frame(&mut server, OP_PONG, &frame);
                            continue;
                        }
                        if op == OP_FRAME && frame["cmd"] == "SET_ACTIVITY" {
                            let nonce = frame["nonce"].clone();
                            let has_buttons = frame["args"]["activity"].get("buttons").is_some();
                            if has_buttons && rej.swap(false, Ordering::SeqCst) {
                                let _ = write_ipc_frame(
                                    &mut server,
                                    OP_FRAME,
                                    &json!({"cmd": "SET_ACTIVITY", "evt": "ERROR", "nonce": nonce}),
                                );
                                continue;
                            }
                            recv.lock().unwrap().push(frame["args"]["activity"].clone());
                            let _ = write_ipc_frame(
                                &mut server,
                                OP_FRAME,
                                &json!({"cmd": "SET_ACTIVITY", "evt": null, "nonce": nonce}),
                            );
                        }
                    }
                });
                Ok(Box::new(client))
            }),
            fast_timing(),
        );

        // 1. Initial Launcher card succeeds (after automatic fallback from rejected buttons).
        assert!(wait_for_len(
            &received_activities,
            1,
            Duration::from_secs(2)
        ));
        assert_eq!(
            handshakes.lock().unwrap()[0]["client_id"],
            DISCORD_APPLICATION_ID
        );
        assert_eq!(
            received_activities.lock().unwrap()[0]["details"],
            "Browsing the library"
        );
        assert!(
            received_activities.lock().unwrap()[0]
                .get("buttons")
                .is_none(),
            "rejected extended fields must fall back cleanly to link-only card"
        );
        assert_eq!(
            received_activities.lock().unwrap()[0]["state_url"],
            DISCORD_REPO_URL
        );

        // 2. Duplicate state emits zero extra updates.
        handle.set_state(PresenceState::Launcher {
            started_at_unix: 5000,
        });
        thread::sleep(Duration::from_millis(40));
        assert_eq!(received_activities.lock().unwrap().len(), 1);

        // 3. Running title emits game card.
        handle.set_state(PresenceState::Running {
            title: Some("Synthetic Test Quest".to_string()),
            started_at_unix: 6000,
        });
        assert!(wait_for_len(
            &received_activities,
            2,
            Duration::from_secs(2)
        ));
        assert_eq!(
            received_activities.lock().unwrap()[1]["details"],
            "Synthetic Test Quest"
        );
        assert_eq!(
            received_activities.lock().unwrap()[1]["state"],
            "Running on Nyxia"
        );

        // 4. Simulate mid-game Discord restart: close first server pipe; worker must detect
        //    disconnect, reconnect, and re-send Running with preserved `timestamps.start = 6000`.
        server_handles.lock().unwrap()[0].close_both();
        assert!(wait_for_len(
            &received_activities,
            3,
            Duration::from_secs(2)
        ));
        assert_eq!(handshakes.lock().unwrap().len(), 2);
        assert_eq!(
            received_activities.lock().unwrap()[2]["details"],
            "Synthetic Test Quest"
        );
        assert_eq!(
            received_activities.lock().unwrap()[2]["timestamps"]["start"],
            6000
        );

        // 5. Dropping handle clears activity (`activity: null`).
        drop(handle);
        assert!(wait_for_len(
            &received_activities,
            4,
            Duration::from_secs(2)
        ));
        assert!(
            received_activities
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .is_null()
        );
    }

    #[test]
    fn rate_limiter_stays_strictly_below_five_updates_per_twenty_seconds() {
        let mut limiter = RateLimiter::new(Duration::from_secs(20), RATE_LIMIT_MAX_UPDATES);
        let t0 = Instant::now();
        for i in 0..4 {
            assert!(
                limiter
                    .delay_until_allowed(t0 + Duration::from_secs(i))
                    .is_none()
            );
            limiter.record_sent(t0 + Duration::from_secs(i));
        }
        let delay = limiter
            .delay_until_allowed(t0 + Duration::from_secs(5))
            .expect("5th update within 20s must be throttled");
        assert_eq!(delay, Duration::from_secs(15));
        assert!(
            limiter
                .delay_until_allowed(t0 + Duration::from_secs(20))
                .is_none()
        );
    }

    #[test]
    fn missing_ack_and_missing_pong_fail_closed() {
        // 1. Peer sends 8 unrelated OP_FRAMEs with mismatched nonces -> TransportError (not Accepted).
        let (mut client, mut server) = make_pipe_pair(64);
        let server_thread = thread::spawn(move || {
            let _ = read_ipc_frame(&mut server);
            for i in 0..8 {
                let _ = write_ipc_frame(
                    &mut server,
                    OP_FRAME,
                    &json!({"cmd": "SET_ACTIVITY", "evt": null, "nonce": format!("other-{i}")}),
                );
            }
        });
        let outcome = send_set_activity_and_await_reply(
            &mut client,
            4242,
            99,
            Some(&PresenceState::Launcher {
                started_at_unix: 1000,
            }),
            "v0.1.0",
            true,
        );
        server_thread.join().unwrap();
        assert!(matches!(outcome, SendOutcome::TransportError));

        // 2. Peer answers OP_PING with 8 non-PONG frames -> probe_connection_liveness returns false.
        let (mut client2, mut server2) = make_pipe_pair(64);
        let server_thread2 = thread::spawn(move || {
            let _ = read_ipc_frame(&mut server2);
            for i in 0..8 {
                let _ = write_ipc_frame(
                    &mut server2,
                    OP_FRAME,
                    &json!({"cmd": "DISPATCH", "evt": "NOOP", "seq": i}),
                );
            }
        });
        assert!(!probe_connection_liveness(&mut client2));
        server_thread2.join().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn windows_overlapped_pipe_times_out_and_cancels_stalled_peer() {
        use std::ffi::c_void;
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};

        const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
        const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
        const PIPE_WAIT: u32 = 0x0000_0000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateNamedPipeW(
                lp_name: *const u16,
                dw_open_mode: u32,
                dw_pipe_mode: u32,
                n_max_instances: u32,
                n_out_buffer_size: u32,
                n_in_buffer_size: u32,
                n_default_time_out: u32,
                lp_security_attributes: *const c_void,
            ) -> HANDLE;
            fn ConnectNamedPipe(h_named_pipe: HANDLE, lp_overlapped: *mut c_void) -> i32;
        }

        let pipe_name = format!(r"\\?\pipe\nyxia-test-discord-stall-{}", std::process::id());
        let wide: Vec<u16> = pipe_name.encode_utf16().chain(std::iter::once(0)).collect();

        // Spawn a silent/stalled pipe server that pre-creates both instances before signalling
        // readiness so sequential client connects never race `CreateNamedPipeW`.
        let server_wide = wide.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        let server_thread = thread::spawn(move || {
            let mut handles = Vec::new();
            for _ in 0..2 {
                // SAFETY: `server_wide` is NUL-terminated UTF-16 valid for the call.
                let h = unsafe {
                    CreateNamedPipeW(
                        server_wide.as_ptr(),
                        PIPE_ACCESS_DUPLEX,
                        PIPE_TYPE_BYTE | PIPE_WAIT,
                        4,
                        4096,
                        4096,
                        0,
                        std::ptr::null(),
                    )
                };
                assert_ne!(h, INVALID_HANDLE_VALUE);
                handles.push(h);
            }
            let _ = ready_tx.send(());
            for &h in &handles {
                // SAFETY: `h` is a valid named pipe server handle.
                unsafe {
                    let _ = ConnectNamedPipe(h, std::ptr::null_mut());
                }
            }
            let _ = stop_rx.recv_timeout(Duration::from_secs(5));
            for h in handles {
                // SAFETY: Each handle was created by `CreateNamedPipeW` in this thread.
                unsafe {
                    CloseHandle(h);
                }
            }
        });

        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // 1. Bounded read timeout unblocks a stalled peer without hanging forever.
        let cancel1 = Arc::new(IpcCancelSignal::new());
        let mut pipe1 = win_ipc::WindowsOverlappedPipe::connect_path(
            &pipe_name,
            Duration::from_millis(120),
            cancel1,
        )
        .expect("connect to stalled named pipe");
        let start = Instant::now();
        let mut buf = [0u8; 8];
        let err = pipe1
            .read(&mut buf)
            .expect_err("stalled peer must time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "bounded timeout must return promptly"
        );
        drop(pipe1);

        // 2. Cancelling while a long overlapped read is in flight aborts immediately via CancelIoEx.
        let cancel2 = Arc::new(IpcCancelSignal::new());
        let mut pipe2 = win_ipc::WindowsOverlappedPipe::connect_path(
            &pipe_name,
            Duration::from_secs(10),
            Arc::clone(&cancel2),
        )
        .expect("connect second client to stalled named pipe");
        let cancel_trigger = Arc::clone(&cancel2);
        let killer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            cancel_trigger.trigger();
        });
        let cancel_start = Instant::now();
        let err2 = pipe2
            .read(&mut buf)
            .expect_err("cancelled overlapped read must return Interrupted");
        killer.join().unwrap();
        assert_eq!(err2.kind(), io::ErrorKind::Interrupted);
        assert!(
            cancel_start.elapsed() < Duration::from_secs(2),
            "CancelIoEx must interrupt a 10s read immediately"
        );
        drop(pipe2);

        let _ = stop_tx.send(());
        server_thread.join().unwrap();
    }

    #[test]
    fn worker_does_not_publish_pre_off_activity_if_toggled_off_during_handshake() {
        let received_activities = Arc::new(Mutex::new(Vec::<Value>::new()));
        let recv_bg = Arc::clone(&received_activities);
        let (hs_seen_tx, hs_seen_rx) = std::sync::mpsc::channel();
        let (release_ready_tx, release_ready_rx) = std::sync::mpsc::channel();
        let hs_seen_tx = Arc::new(Mutex::new(Some(hs_seen_tx)));
        let release_ready_rx = Arc::new(Mutex::new(Some(release_ready_rx)));

        let handle = DiscordPresenceHandle::spawn_with_connector(
            DiscordPresenceMode::ShowTitle,
            5000,
            DISCORD_APPLICATION_ID.to_string(),
            "v0.1.0".to_string(),
            Box::new(move || {
                let (client, mut server) = make_pipe_pair(64);
                let recv = Arc::clone(&recv_bg);
                let tx = hs_seen_tx.lock().unwrap().take();
                let rx = release_ready_rx.lock().unwrap().take();
                thread::spawn(move || {
                    if read_ipc_frame(&mut server).is_err() {
                        return;
                    }
                    if let Some(tx) = tx {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = rx {
                        let _ = rx.recv_timeout(Duration::from_secs(2));
                    }
                    let _ = write_ipc_frame(
                        &mut server,
                        OP_FRAME,
                        &json!({"cmd": "DISPATCH", "evt": "READY", "data": {}}),
                    );
                    while let Ok((op, frame)) = read_ipc_frame(&mut server) {
                        if op == OP_FRAME && frame["cmd"] == "SET_ACTIVITY" {
                            recv.lock().unwrap().push(frame["args"]["activity"].clone());
                        }
                    }
                });
                Ok(Box::new(client))
            }),
            fast_timing(),
        );

        // Wait until worker is inside `perform_handshake`, toggle Off, then let READY arrive.
        hs_seen_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        handle.set_mode(DiscordPresenceMode::Off);
        let _ = release_ready_tx.send(());
        thread::sleep(Duration::from_millis(60));
        assert!(
            received_activities.lock().unwrap().is_empty(),
            "toggling Off during handshake must not send a stale pre-Off SET_ACTIVITY"
        );
        drop(handle);
    }
}
