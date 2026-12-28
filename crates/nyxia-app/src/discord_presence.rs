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

#[cfg(windows)]
fn default_ipc_connector() -> IpcConnector {
    Box::new(|| {
        let mut last_err = io::Error::new(io::ErrorKind::NotFound, "Discord IPC pipe not found");
        for idx in 0..10u8 {
            let path = format!(r"\\?\pipe\discord-ipc-{idx}");
            match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
            {
                Ok(file) => return Ok(Box::new(file)),
                Err(err) => last_err = err,
            }
        }
        Err(last_err)
    })
}

#[cfg(target_os = "linux")]
fn default_ipc_connector() -> IpcConnector {
    Box::new(|| {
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
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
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
fn default_ipc_connector() -> IpcConnector {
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
    finished: bool,
    revision: u64,
}

/// Non-blocking handle owning the background Discord Rich Presence thread.
///
/// Dropping the handle requests a best-effort activity clear and joins the worker thread.
pub struct DiscordPresenceHandle {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl DiscordPresenceHandle {
    /// Start the live Discord Rich Presence background worker for the GUI launcher.
    ///
    /// When `initial_mode` is [`DiscordPresenceMode::Off`], the worker parks quietly without
    /// opening any pipe or socket until the mode is switched on.
    #[must_use]
    pub fn spawn(initial_mode: DiscordPresenceMode, launcher_started_at_unix: u64) -> Self {
        Self::spawn_with_connector(
            initial_mode,
            launcher_started_at_unix,
            DISCORD_APPLICATION_ID.to_string(),
            version::display_version().to_string(),
            default_ipc_connector(),
            WorkerTiming::default(),
        )
    }

    fn spawn_with_connector(
        initial_mode: DiscordPresenceMode,
        launcher_started_at_unix: u64,
        client_id: String,
        version_label: String,
        connector: IpcConnector,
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
                finished: false,
                revision: 1,
            }),
            Condvar::new(),
        ));
        let shared_bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("nyxia-discord-rpc".to_string())
            .spawn(move || {
                run_worker_loop(
                    Arc::clone(&shared_bg),
                    client_id,
                    version_label,
                    connector,
                    timing,
                );
                let (lock, cvar) = &*shared_bg;
                let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
                st.finished = true;
                cvar.notify_all();
            })
            .ok();
        Self { shared, worker }
    }

    /// Update the live privacy mode without restarting the application. Non-blocking.
    pub fn set_mode(&self, mode: DiscordPresenceMode) {
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.mode != mode {
            st.mode = mode;
            st.revision = st.revision.wrapping_add(1);
            cvar.notify_one();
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
        let deadline = Instant::now() + Duration::from_millis(300);
        let worker_finished = {
            let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
            st.shutdown = true;
            st.revision = st.revision.wrapping_add(1);
            cvar.notify_all();
            while !st.finished {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (guard, _) = cvar
                    .wait_timeout(st, remaining)
                    .unwrap_or_else(|p| p.into_inner());
                st = guard;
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
    SendOutcome::Accepted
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

fn run_worker_loop(
    shared: Arc<(Mutex<SharedState>, Condvar)>,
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
                let _ = write_ipc_frame(stream.as_mut(), OP_FRAME, &clear_payload);
            }
            return;
        }

        let effective = desired.apply_mode(mode, launcher_started_at);

        // Mode == Off: clear any active activity, disconnect, and park until mode changes or exit.
        if effective.is_none() {
            if let Some(mut stream) = conn.take() {
                let clear_payload =
                    build_set_activity_payload(pid, nonce, None, &version_label, false);
                nonce = nonce.wrapping_add(1);
                let _ = write_ipc_frame(stream.as_mut(), OP_FRAME, &clear_payload);
            }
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
            match connector() {
                Ok(mut stream) => {
                    if perform_handshake(stream.as_mut(), &client_id).is_ok() {
                        conn = Some(stream);
                        last_sent = None;
                        include_extended_fields = true;
                        next_reconnect_at = None;
                        backoff = timing.reconnect_initial;
                        last_io_at = Instant::now();
                    } else {
                        schedule_reconnect(
                            &mut next_reconnect_at,
                            &mut backoff,
                            timing.reconnect_max,
                            &mut logged_unavailable,
                        );
                        continue;
                    }
                }
                Err(_) => {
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
            let Some(stream) = conn.as_mut() else {
                continue;
            };
            let cur_nonce = nonce;
            nonce = nonce.wrapping_add(1);
            let outcome = send_set_activity_and_await_reply(
                stream.as_mut(),
                pid,
                cur_nonce,
                effective.as_ref(),
                &version_label,
                include_extended_fields,
            );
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
                    match send_set_activity_and_await_reply(
                        stream.as_mut(),
                        pid,
                        retry_nonce,
                        effective.as_ref(),
                        &version_label,
                        false,
                    ) {
                        SendOutcome::Accepted | SendOutcome::RejectedByDiscord => {
                            rate_limiter.record_sent(Instant::now());
                            last_sent = Some(effective);
                            last_io_at = Instant::now();
                        }
                        SendOutcome::TransportError => {
                            conn = None;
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
                SendOutcome::RejectedByDiscord => {
                    rate_limiter.record_sent(Instant::now());
                    last_sent = Some(effective);
                    last_io_at = Instant::now();
                }
                SendOutcome::TransportError => {
                    conn = None;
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
            let alive = conn
                .as_mut()
                .is_some_and(|stream| probe_connection_liveness(stream.as_mut()));
            if alive {
                last_io_at = Instant::now();
            } else {
                conn = None;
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
    true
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
}
