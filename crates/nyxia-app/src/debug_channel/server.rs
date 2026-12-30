//! Background framed single-client IPC server for the local debug channel.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nyxia_os::{LocalIpcListener, LocalIpcStream, OsError, OsResult};
use serde_json::Value;

use super::protocol::{
    MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, ParsedRequest, RequestParseError, ResponseEnvelope,
    parse_request_bytes, write_response_frame_with_limit,
};
use super::session::{CounterSections, DebugDataProvider};

/// Configurable timeouts and limits for [`DebugChannelServer`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DebugChannelTimings {
    /// Poll slice while waiting in `accept()` or waiting for the first byte of a client frame.
    pub(crate) idle_poll_slice: Duration,
    /// Maximum time a connected client may remain completely silent before being disconnected so
    /// the next client is never blocked indefinitely.
    pub(crate) idle_timeout: Duration,
    /// Maximum time to receive the rest of a request once its first header byte arrives.
    pub(crate) frame_read_timeout: Duration,
    /// Maximum time to write one response frame to the active client.
    pub(crate) write_timeout: Duration,
    /// Maximum time to write a `"busy"` rejection to a waiting second client on Unix sockets.
    pub(crate) busy_write_timeout: Duration,
    /// Brief bounded drain before disconnecting after a fatal protocol error so the client can
    /// read the error frame on Windows named pipes before `DisconnectNamedPipe`.
    pub(crate) error_close_linger: Duration,
    /// Brief bounded drain after sending a `"busy"` rejection.
    pub(crate) busy_close_linger: Duration,
    /// Maximum time [`DebugChannelServer::stop`] waits for the worker thread to finish an
    /// in-flight request before detaching it so shutdown can never hang indefinitely.
    pub(crate) stop_join_timeout: Duration,
    /// Maximum serialized response payload bytes before replying `response_too_large`.
    pub(crate) max_response_bytes: usize,
}

impl Default for DebugChannelTimings {
    fn default() -> Self {
        Self {
            idle_poll_slice: Duration::from_millis(50),
            idle_timeout: Duration::from_secs(5),
            frame_read_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(2),
            busy_write_timeout: Duration::from_millis(100),
            error_close_linger: Duration::from_millis(50),
            busy_close_linger: Duration::from_millis(15),
            stop_join_timeout: Duration::from_secs(2),
            max_response_bytes: MAX_RESPONSE_BYTES,
        }
    }
}

/// A channel name that this process holds, before the session that answers on it exists.
///
/// A client that connects early waits for its first answer until the server starts.
#[derive(Clone)]
pub struct ReservedDebugChannel {
    name: String,
    listener: Arc<dyn LocalIpcListener>,
}

impl ReservedDebugChannel {
    /// Takes the name, or says why it cannot be had, for example because another session has it.
    pub(crate) fn bind(name: &str) -> OsResult<Self> {
        Ok(Self {
            name: name.to_string(),
            listener: Arc::from(nyxia_os::bind_local_ipc(name)?),
        })
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

impl std::fmt::Debug for ReservedDebugChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ReservedDebugChannel")
            .field(&self.name)
            .finish()
    }
}

impl PartialEq for ReservedDebugChannel {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.listener, &other.listener)
    }
}

impl Eq for ReservedDebugChannel {}

/// Shared shutdown state ensuring `stop()` wakes both `accept()` and any active client `read()` /
/// `write()` with zero lost-wakeup race, and bounds the join wait if a provider call stalls.
struct ServerShared {
    listener: Arc<dyn LocalIpcListener>,
    stop: AtomicBool,
    active_stream: Mutex<Option<Arc<dyn LocalIpcStream>>>,
    worker_done: Mutex<bool>,
    worker_done_cv: Condvar,
}

impl ServerShared {
    fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.listener.close();
        let active = self
            .active_stream
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(stream) = active {
            stream.close();
        }
    }

    fn wait_worker_done(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut done = self.worker_done.lock().unwrap_or_else(|p| p.into_inner());
        while !*done {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next, res) = self
                .worker_done_cv
                .wait_timeout(done, remaining)
                .unwrap_or_else(|p| p.into_inner());
            done = next;
            if res.timed_out() && !*done {
                return false;
            }
        }
        true
    }
}

struct WorkerDoneGuard<'a>(&'a ServerShared);

impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        let mut done = self.0.worker_done.lock().unwrap_or_else(|p| p.into_inner());
        *done = true;
        self.0.worker_done_cv.notify_all();
    }
}

struct ActiveStreamGuard<'a> {
    shared: &'a ServerShared,
}

impl Drop for ActiveStreamGuard<'_> {
    fn drop(&mut self) {
        let prev = self
            .shared
            .active_stream
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(stream) = prev {
            stream.close();
        }
    }
}

/// Background server handling one local debug client at a time.
pub(crate) struct DebugChannelServer {
    channel_name: String,
    shared: Arc<ServerShared>,
    stop_join_timeout: Duration,
    thread: Option<JoinHandle<()>>,
}

impl DebugChannelServer {
    /// Bind the platform local IPC endpoint for `channel_name` and start the `nyxia-debug-ipc`
    /// worker thread.
    pub(crate) fn start(
        channel_name: &str,
        provider: Arc<dyn DebugDataProvider>,
    ) -> OsResult<Self> {
        Self::start_reserved(ReservedDebugChannel::bind(channel_name)?, provider)
    }

    pub(crate) fn start_reserved(
        channel: ReservedDebugChannel,
        provider: Arc<dyn DebugDataProvider>,
    ) -> OsResult<Self> {
        let server = Self::start_with_listener(
            channel.name,
            channel.listener,
            provider,
            DebugChannelTimings::default(),
        )?;
        // Print only the channel name (never a host directory path) so callers can discover the
        // default `nyxia-debug-<pid>` name without leaking user environment paths.
        eprintln!("[nyxia-debug] listening channel={}", server.channel_name);
        Ok(server)
    }

    pub(crate) fn start_with_listener(
        channel_name: String,
        listener: Arc<dyn LocalIpcListener>,
        provider: Arc<dyn DebugDataProvider>,
        timings: DebugChannelTimings,
    ) -> OsResult<Self> {
        let shared = Arc::new(ServerShared {
            listener,
            stop: AtomicBool::new(false),
            active_stream: Mutex::new(None),
            worker_done: Mutex::new(false),
            worker_done_cv: Condvar::new(),
        });
        let stop_join_timeout = timings.stop_join_timeout;
        let worker_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("nyxia-debug-ipc".to_string())
            .spawn(move || {
                let _done_guard = WorkerDoneGuard(&worker_shared);
                run_server_loop(&worker_shared, provider.as_ref(), &timings);
            })
            .map_err(OsError::Io)?;
        Ok(Self {
            channel_name,
            shared,
            stop_join_timeout,
            thread: Some(thread),
        })
    }

    /// Signal the server to stop, wake any blocked `accept`/`read`/`write`, and wait up to
    /// [`DebugChannelTimings::stop_join_timeout`] for the worker to exit.
    ///
    /// If the worker is still blocked inside a provider call when the timeout elapses, the thread
    /// is detached rather than joined so shutdown never waits forever.
    pub(crate) fn stop(&mut self) {
        self.shared.request_stop();
        let Some(handle) = self.thread.take() else {
            return;
        };
        if self.shared.wait_worker_done(self.stop_join_timeout) || handle.is_finished() {
            let _ = handle.join();
        }
    }
}

impl Drop for DebugChannelServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_server_loop(
    shared: &ServerShared,
    provider: &dyn DebugDataProvider,
    timings: &DebugChannelTimings,
) {
    while !shared.stop.load(Ordering::Acquire) {
        let accepted = match shared.listener.accept(Some(timings.idle_poll_slice)) {
            Ok(Some(stream)) => stream,
            Ok(None) => continue,
            Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::Interrupted => break,
            Err(_) => {
                if shared.stop.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
        };

        let stream: Arc<dyn LocalIpcStream> = Arc::from(accepted);
        {
            let mut slot = shared
                .active_stream
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if shared.stop.load(Ordering::Acquire) {
                stream.close();
                break;
            }
            *slot = Some(Arc::clone(&stream));
        }
        let _active_guard = ActiveStreamGuard { shared };
        handle_client(shared, stream.as_ref(), provider, timings);
    }
}

fn reject_waiting_clients_as_busy(shared: &ServerShared, timings: &DebugChannelTimings) {
    for _ in 0..8 {
        if shared.stop.load(Ordering::Acquire) {
            break;
        }
        match shared.listener.try_accept() {
            Ok(Some(extra)) => {
                let reply = ResponseEnvelope::err(
                    Value::Null,
                    "busy",
                    "another client is already connected",
                );
                if write_response_frame_with_limit(
                    extra.as_ref(),
                    &reply,
                    timings.max_response_bytes,
                    timings.busy_write_timeout,
                )
                .is_ok()
                {
                    linger_before_close(extra.as_ref(), &shared.stop, timings.busy_close_linger);
                }
                extra.close();
            }
            Ok(None) | Err(_) => break,
        }
    }
}

fn linger_before_close(stream: &dyn LocalIpcStream, stop: &AtomicBool, linger: Duration) {
    if linger.is_zero() || stop.load(Ordering::Acquire) {
        return;
    }
    let deadline = Instant::now() + linger;
    let mut drain = [0u8; 256];
    while !stop.load(Ordering::Acquire) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        match stream.read(&mut drain, Some(remaining)) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
    }
}

fn send_fatal_error(
    stream: &dyn LocalIpcStream,
    stop: &AtomicBool,
    timings: &DebugChannelTimings,
    error: &str,
    detail: &'static str,
) {
    let reply = ResponseEnvelope::err(Value::Null, error, detail);
    if write_response_frame_with_limit(
        stream,
        &reply,
        timings.max_response_bytes,
        timings.write_timeout,
    )
    .is_ok()
    {
        linger_before_close(stream, stop, timings.error_close_linger);
    }
}

fn read_exact_for_active_client(
    shared: &ServerShared,
    stream: &dyn LocalIpcStream,
    buf: &mut [u8],
    deadline: Instant,
    timings: &DebugChannelTimings,
    last_busy_sweep: &mut Instant,
) -> OsResult<()> {
    let mut offset = 0usize;
    while offset < buf.len() {
        if shared.stop.load(Ordering::Acquire) {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "debug channel server stopping",
            )));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(OsError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "debug channel frame read timed out",
            )));
        }
        let slice = timings
            .idle_poll_slice
            .max(Duration::from_millis(1))
            .min(remaining);
        match stream.read(&mut buf[offset..], Some(slice)) {
            Ok(0) => {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "debug channel peer closed mid-frame",
                )));
            }
            Ok(n) => offset += n,
            Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::TimedOut => {
                if shared.stop.load(Ordering::Acquire) || Instant::now() >= deadline {
                    return Err(OsError::Io(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "debug channel frame read timed out",
                    )));
                }
                // Peer has not closed and is still stalling mid-frame; reject waiting Unix clients
                // promptly instead of making them wait for `frame_read_timeout`.
                reject_waiting_clients_as_busy(shared, timings);
                *last_busy_sweep = Instant::now();
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn handle_client(
    shared: &ServerShared,
    stream: &dyn LocalIpcStream,
    provider: &dyn DebugDataProvider,
    timings: &DebugChannelTimings,
) {
    let mut completed_requests: u64 = 0;
    let mut last_busy_sweep = Instant::now();

    loop {
        let mut header = [0u8; 4];
        let mut have = 0usize;
        let last_activity = Instant::now();

        while have == 0 {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            let remaining_idle = timings.idle_timeout.saturating_sub(last_activity.elapsed());
            if remaining_idle.is_zero() {
                return;
            }
            let slice = timings
                .idle_poll_slice
                .max(Duration::from_millis(1))
                .min(remaining_idle);
            match stream.read(&mut header[..], Some(slice)) {
                Ok(0) => return,
                Ok(n) => have = n,
                Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::TimedOut => {
                    if shared.stop.load(Ordering::Acquire)
                        || last_activity.elapsed() >= timings.idle_timeout
                    {
                        return;
                    }
                    // The active client did not send EOF and still has idle budget left; reject
                    // any waiting Unix clients as busy without disturbing this session.
                    reject_waiting_clients_as_busy(shared, timings);
                    last_busy_sweep = Instant::now();
                }
                Err(_) => return,
            }
        }

        let frame_deadline = Instant::now() + timings.frame_read_timeout;
        if read_exact_for_active_client(
            shared,
            stream,
            &mut header[have..],
            frame_deadline,
            timings,
            &mut last_busy_sweep,
        )
        .is_err()
        {
            return;
        }
        let payload_len = u32::from_le_bytes(header) as usize;

        if payload_len == 0 {
            send_fatal_error(
                stream,
                &shared.stop,
                timings,
                "invalid_frame",
                "request frame length must be non-zero",
            );
            return;
        }
        if payload_len > MAX_REQUEST_BYTES {
            send_fatal_error(
                stream,
                &shared.stop,
                timings,
                "request_too_large",
                "request frame exceeds 65536-byte limit",
            );
            return;
        }

        if Instant::now() >= frame_deadline {
            return;
        }
        let mut payload = vec![0u8; payload_len];
        if read_exact_for_active_client(
            shared,
            stream,
            &mut payload,
            frame_deadline,
            timings,
            &mut last_busy_sweep,
        )
        .is_err()
        {
            return;
        }

        let response = match parse_request_bytes(&payload) {
            Ok(req) => {
                if completed_requests > 0 && last_busy_sweep.elapsed() >= timings.idle_poll_slice {
                    reject_waiting_clients_as_busy(shared, timings);
                    last_busy_sweep = Instant::now();
                }
                dispatch_request(req, provider)
            }
            Err(RequestParseError::InvalidJson(detail)) => {
                send_fatal_error(stream, &shared.stop, timings, "invalid_json", detail);
                return;
            }
            Err(RequestParseError::InvalidRequest { id, detail }) => {
                ResponseEnvelope::err(id, "invalid_request", detail)
            }
        };

        if shared.stop.load(Ordering::Acquire) {
            return;
        }
        if write_response_frame_with_limit(
            stream,
            &response,
            timings.max_response_bytes,
            timings.write_timeout,
        )
        .is_err()
        {
            return;
        }
        completed_requests = completed_requests.saturating_add(1);
    }
}

fn dispatch_request(req: ParsedRequest, provider: &dyn DebugDataProvider) -> ResponseEnvelope {
    match req.method.as_str() {
        "ping" => {
            if !req.params.is_null() && !req.params.is_object() {
                return ResponseEnvelope::err(
                    req.id,
                    "invalid_params",
                    "ping params must be an object or null",
                );
            }
            let result = provider.ping();
            match serde_json::to_value(result) {
                Ok(val) => ResponseEnvelope::ok(req.id, val),
                Err(_) => {
                    ResponseEnvelope::err(req.id, "internal_error", "failed to encode ping result")
                }
            }
        }
        "run_state" => {
            if !req.params.is_null() && !req.params.is_object() {
                return ResponseEnvelope::err(
                    req.id,
                    "invalid_params",
                    "run_state params must be an object or null",
                );
            }
            let result = provider.run_state();
            match serde_json::to_value(result) {
                Ok(val) => ResponseEnvelope::ok(req.id, val),
                Err(_) => ResponseEnvelope::err(
                    req.id,
                    "internal_error",
                    "failed to encode run_state result",
                ),
            }
        }
        "counters" => {
            let sections = match CounterSections::from_params(&req.params) {
                Ok(s) => s,
                Err(detail) => {
                    return ResponseEnvelope::err(req.id, "invalid_params", detail);
                }
            };
            let result = provider.counters(sections);
            match serde_json::to_value(result) {
                Ok(val) => ResponseEnvelope::ok(req.id, val),
                Err(_) => ResponseEnvelope::err(
                    req.id,
                    "internal_error",
                    "failed to encode counters result",
                ),
            }
        }
        _ => ResponseEnvelope::err(req.id, "unknown_method", "unknown request method"),
    }
}
