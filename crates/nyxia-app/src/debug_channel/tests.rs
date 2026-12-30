//! Tests for the framed local debug channel server using both deterministic fake streams and
//! real OS pipes/sockets (`nyxia_os::bind_local_ipc` / `connect_local_ipc`).

use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};
use nyxia_os::{
    LocalIpcListener, LocalIpcStream, OsError, OsResult, bind_local_ipc, connect_local_ipc,
    write_all_timeout,
};
use serde_json::{Value, json};

use crate::boot_summary::{
    BootGpuMilestonesSummary, DStorageSummary, HostResourcesSummary, MemoryLedgerSample,
};

use super::protocol::{
    MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, PROTOCOL_VERSION, ResponseEnvelope, read_framed_payload,
    write_raw_frame,
};
use super::server::{DebugChannelServer, DebugChannelTimings};
use super::session::{
    BootProbeDebugState, BootProbePhase, CounterSections, CounterValue, CountersResult,
    DebugDataProvider, DebugSessionView, FaultCountersSummary, PingResult, RunStateResult,
    ShaderCacheCounters,
};
use super::{default_channel_name, resolve_channel_name};

static NEXT_TEST_CHAN_ID: AtomicU64 = AtomicU64::new(1);

fn unique_test_channel(tag: &str) -> String {
    let seq = NEXT_TEST_CHAN_ID.fetch_add(1, Ordering::Relaxed);
    format!("nxd-{}-{tag}-{seq}", std::process::id())
}

fn fast_timings() -> DebugChannelTimings {
    DebugChannelTimings {
        idle_poll_slice: Duration::from_millis(15),
        idle_timeout: Duration::from_millis(400),
        frame_read_timeout: Duration::from_millis(200),
        write_timeout: Duration::from_millis(400),
        busy_write_timeout: Duration::from_millis(200),
        error_close_linger: Duration::from_millis(20),
        busy_close_linger: Duration::from_millis(10),
        stop_join_timeout: Duration::from_millis(250),
        max_response_bytes: MAX_RESPONSE_BYTES,
    }
}

struct HalfState {
    buf: VecDeque<u8>,
    write_closed: bool,
    read_closed: bool,
    cap: Option<usize>,
}

struct PipeHalf {
    state: Mutex<HalfState>,
    cv: Condvar,
}

impl PipeHalf {
    fn new(cap: Option<usize>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(HalfState {
                buf: VecDeque::new(),
                write_closed: false,
                read_closed: false,
                cap,
            }),
            cv: Condvar::new(),
        })
    }
}

struct FakeStream {
    rx: Arc<PipeHalf>,
    tx: Arc<PipeHalf>,
    local_closed: AtomicBool,
}

impl FakeStream {
    fn pair(server_tx_cap: Option<usize>) -> (FakeStream, FakeStream) {
        let c2s = PipeHalf::new(None);
        let s2c = PipeHalf::new(server_tx_cap);
        let client = FakeStream {
            rx: Arc::clone(&s2c),
            tx: Arc::clone(&c2s),
            local_closed: AtomicBool::new(false),
        };
        let server = FakeStream {
            rx: c2s,
            tx: s2c,
            local_closed: AtomicBool::new(false),
        };
        (client, server)
    }

    fn wait_until_rx_len(&self, min_bytes: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.rx.state.lock().unwrap_or_else(|p| p.into_inner());
        while guard.buf.len() < min_bytes && !guard.write_closed {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next, _) = self
                .rx
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|p| p.into_inner());
            guard = next;
        }
        guard.buf.len() >= min_bytes
    }
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        self.close();
    }
}

impl LocalIpcStream for FakeStream {
    fn read(&self, buf: &mut [u8], timeout: Option<Duration>) -> OsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut guard = self.rx.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if self.local_closed.load(Ordering::Acquire) {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "fake stream closed",
                )));
            }
            if !guard.buf.is_empty() {
                let mut count = 0usize;
                while count < buf.len() {
                    let Some(b) = guard.buf.pop_front() else {
                        break;
                    };
                    buf[count] = b;
                    count += 1;
                }
                self.rx.cv.notify_all();
                return Ok(count);
            }
            if guard.write_closed {
                return Ok(0);
            }
            match deadline {
                None => {
                    guard = self.rx.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                Some(limit) => {
                    let remaining = limit.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(OsError::Io(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "fake stream read timed out",
                        )));
                    }
                    let (next, _) = self
                        .rx
                        .cv
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|p| p.into_inner());
                    guard = next;
                }
            }
        }
    }

    fn write(&self, buf: &[u8], timeout: Option<Duration>) -> OsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut guard = self.tx.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if self.local_closed.load(Ordering::Acquire) {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "fake stream closed",
                )));
            }
            if guard.read_closed {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "fake peer closed",
                )));
            }
            let space = match guard.cap {
                None => buf.len(),
                Some(cap) => cap.saturating_sub(guard.buf.len()),
            };
            if space > 0 {
                let n = space.min(buf.len());
                guard.buf.extend(&buf[..n]);
                self.tx.cv.notify_all();
                return Ok(n);
            }
            match deadline {
                None => {
                    guard = self.tx.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                Some(limit) => {
                    let remaining = limit.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(OsError::Io(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "fake stream write timed out",
                        )));
                    }
                    let (next, _) = self
                        .tx
                        .cv
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|p| p.into_inner());
                    guard = next;
                }
            }
        }
    }

    fn close(&self) {
        self.local_closed.store(true, Ordering::Release);
        {
            let mut rx = self.rx.state.lock().unwrap_or_else(|p| p.into_inner());
            rx.read_closed = true;
            self.rx.cv.notify_all();
        }
        {
            let mut tx = self.tx.state.lock().unwrap_or_else(|p| p.into_inner());
            tx.write_closed = true;
            self.tx.cv.notify_all();
        }
    }
}

struct FakeListenerState {
    pending: VecDeque<Box<dyn LocalIpcStream>>,
    closed: bool,
}

struct FakeListener {
    state: Mutex<FakeListenerState>,
    cv: Condvar,
}

impl FakeListener {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FakeListenerState {
                pending: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn connect(&self) -> FakeStream {
        self.connect_with_server_tx_cap(None)
    }

    fn connect_with_server_tx_cap(&self, server_tx_cap: Option<usize>) -> FakeStream {
        let (client, server) = FakeStream::pair(server_tx_cap);
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.pending.push_back(Box::new(server));
        self.cv.notify_all();
        client
    }
}

impl LocalIpcListener for FakeListener {
    fn endpoint(&self) -> &str {
        "fake://debug"
    }

    fn accept(&self, timeout: Option<Duration>) -> OsResult<Option<Box<dyn LocalIpcStream>>> {
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if guard.closed {
                return Err(OsError::Io(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "fake listener closed",
                )));
            }
            if let Some(stream) = guard.pending.pop_front() {
                return Ok(Some(stream));
            }
            match deadline {
                None => {
                    guard = self.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                Some(limit) => {
                    let remaining = limit.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Ok(None);
                    }
                    let (next, _) = self
                        .cv
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|p| p.into_inner());
                    guard = next;
                }
            }
        }
    }

    fn close(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.closed = true;
        self.cv.notify_all();
    }
}

struct FakeProvider {
    run_state: Mutex<RunStateResult>,
}

impl FakeProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            run_state: Mutex::new(RunStateResult {
                state: "running".to_string(),
                session_mode: "launch".to_string(),
                sampled_at_ms: 1_234,
                frame_count: 42,
                ms_since_last_present: Some(18),
                device_lost: false,
                pipelines_compiling: Some(2),
                shaders_translating: Some(1),
                demand_compile_in_flight: false,
                faulted: false,
                fault_exception: None,
                fault_exception_code: None,
                exit_code: None,
                worker_fault_count: Some(0),
            }),
        })
    }
}

impl DebugDataProvider for FakeProvider {
    fn ping(&self) -> PingResult {
        PingResult {
            protocol_version: PROTOCOL_VERSION,
            pid: 4242,
            uptime_ms: 1_234,
            session_mode: "launch".to_string(),
            methods: vec![
                "ping".to_string(),
                "run_state".to_string(),
                "counters".to_string(),
            ],
        }
    }

    fn run_state(&self) -> RunStateResult {
        self.run_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn counters(&self, sections: CounterSections) -> CountersResult {
        let mut memory_values = BTreeMap::new();
        memory_values.insert("private_bytes".to_string(), 64 * 1024 * 1024);
        CountersResult {
            sampled_at_ms: 1_234,
            frame_count: 42,
            gpu: CounterValue::from_option(sections.gpu.then_some(BootGpuMilestonesSummary {
                draw_calls: 120,
                presented_frames: 42,
                ..BootGpuMilestonesSummary::default()
            })),
            shader_cache: CounterValue::from_option(sections.shader_cache.then_some(
                ShaderCacheCounters {
                    hits: 15,
                    misses: 3,
                    entries: 18,
                    in_flight_compiles: 1,
                    ..ShaderCacheCounters::default()
                },
            )),
            host_resources: CounterValue::from_option(sections.host_resources.then_some(
                HostResourcesSummary {
                    live_buffer_bytes: 4096,
                    ..HostResourcesSummary::default()
                },
            )),
            frame_cost: CounterValue::Omitted,
            dstorage: CounterValue::from_option(sections.dstorage.then_some(DStorageSummary {
                status_enqueued: 7,
                status_completed_ok: 7,
                ..DStorageSummary::default()
            })),
            faults: CounterValue::from_option(sections.faults.then_some(FaultCountersSummary {
                host_fault_logs: 0,
                guest_faults: 0,
                guest_breakpoints: 0,
                worker_fault_count: Some(0),
                device_lost: false,
            })),
            memory: CounterValue::from_option(sections.memory.then_some(MemoryLedgerSample {
                t_ms: 1_234,
                unexplained_bytes: Some(0),
                values: memory_values,
            })),
            unavailable_reasons: BTreeMap::new(),
        }
    }
}

fn send_json_and_read(stream: &dyn LocalIpcStream, body: &Value) -> ResponseEnvelope {
    let raw = serde_json::to_vec(body).expect("serialize request JSON");
    write_raw_frame(stream, &raw, DEFAULT_TIMEOUT).expect("write request frame");
    read_response(stream)
}

fn read_response(stream: &dyn LocalIpcStream) -> ResponseEnvelope {
    let raw =
        read_framed_payload(stream, MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT).expect("read response");
    serde_json::from_slice(&raw).expect("parse response envelope")
}

#[test]
fn resolve_channel_name_handles_default_explicit_and_invalid_values() {
    assert_eq!(resolve_channel_name(None).unwrap(), None);
    assert_eq!(
        resolve_channel_name(Some(None)).unwrap(),
        Some(default_channel_name())
    );
    assert_eq!(
        resolve_channel_name(Some(Some("dev-chan_1.0"))).unwrap(),
        Some("dev-chan_1.0".to_string())
    );
    assert!(resolve_channel_name(Some(Some(""))).is_err());
    assert!(resolve_channel_name(Some(Some("../escape"))).is_err());
}

#[test]
fn fake_stream_ping_run_state_and_counters_with_protocol_version() {
    let listener = FakeListener::new();
    let provider = FakeProvider::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        provider,
        fast_timings(),
    )
    .expect("start fake server");

    let client = listener.connect();

    // First answer carries protocol_version.
    let ping = send_json_and_read(&client, &json!({"id": 1, "method": "ping"}));
    assert_eq!(ping.protocol_version, PROTOCOL_VERSION);
    assert_eq!(ping.id, json!(1));
    assert!(ping.ok);
    let ping_res = ping.result.expect("ping result");
    assert_eq!(ping_res["protocol_version"], json!(PROTOCOL_VERSION));
    assert_eq!(
        ping_res["methods"],
        json!(["ping", "run_state", "counters"])
    );

    // run_state includes present lag and active compile counts, and omits any oldest-compile field.
    let rs = send_json_and_read(&client, &json!({"id": "rs", "method": "run_state"}));
    assert_eq!(rs.protocol_version, PROTOCOL_VERSION);
    assert_eq!(rs.id, json!("rs"));
    assert!(rs.ok);
    let rs_obj = rs.result.expect("run_state result");
    assert_eq!(rs_obj["state"], json!("running"));
    assert_eq!(rs_obj["frame_count"], json!(42));
    assert_eq!(rs_obj["ms_since_last_present"], json!(18));
    assert_eq!(rs_obj["pipelines_compiling"], json!(2));
    assert_eq!(rs_obj["shaders_translating"], json!(1));
    assert!(rs_obj.get("oldest_compile_ms").is_none());
    assert!(rs_obj.get("oldest_compiling_since_ms").is_none());

    // Default counters include standard sections and omit opt-in memory.
    let c_default = send_json_and_read(&client, &json!({"id": 2, "method": "counters"}));
    assert!(c_default.ok);
    let c_obj = c_default.result.expect("counters result");
    assert_eq!(c_obj["gpu"]["draw_calls"], json!(120));
    assert_eq!(c_obj["shader_cache"]["hits"], json!(15));
    assert_eq!(c_obj["host_resources"]["live_buffer_bytes"], json!(4096));
    assert_eq!(c_obj["dstorage"]["status_enqueued"], json!(7));
    assert_eq!(c_obj["faults"]["device_lost"], json!(false));
    assert!(c_obj.get("memory").is_none());

    // Opt-in memory section returns memory only when explicitly requested.
    let c_mem = send_json_and_read(
        &client,
        &json!({"id": 3, "method": "counters", "params": {"sections": ["memory"]}}),
    );
    assert!(c_mem.ok);
    let mem_obj = c_mem.result.expect("memory counters result");
    assert!(mem_obj.get("gpu").is_none());
    assert_eq!(
        mem_obj["memory"]["values"]["private_bytes"],
        json!(64 * 1024 * 1024)
    );

    // Invalid section name returns invalid_params without closing the connection.
    let bad_sec = send_json_and_read(
        &client,
        &json!({"id": 4, "method": "counters", "params": {"sections": ["nonexistent"]}}),
    );
    assert!(!bad_sec.ok);
    assert_eq!(bad_sec.protocol_version, PROTOCOL_VERSION);
    assert_eq!(bad_sec.error.as_deref(), Some("invalid_params"));

    let ping2 = send_json_and_read(&client, &json!({"id": 5, "method": "ping"}));
    assert!(ping2.ok);

    drop(client);
    server.stop();
}

#[test]
fn fake_stream_unknown_method_returns_error_and_version_on_first_answer() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    let client = listener.connect();
    let unknown = send_json_and_read(&client, &json!({"id": 99, "method": "future_command"}));
    assert!(!unknown.ok);
    assert_eq!(unknown.protocol_version, PROTOCOL_VERSION);
    assert_eq!(unknown.id, json!(99));
    assert_eq!(unknown.error.as_deref(), Some("unknown_method"));

    // Connection remains usable after unknown_method.
    let ping = send_json_and_read(&client, &json!({"id": 100, "method": "ping"}));
    assert!(ping.ok);
    assert_eq!(ping.protocol_version, PROTOCOL_VERSION);

    drop(client);
    server.stop();
}

#[test]
fn fake_stream_oversize_and_zero_length_frames_rejected_and_server_recovers() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    // Client 1 declares a payload larger than MAX_REQUEST_BYTES without sending a body.
    let client1 = listener.connect();
    let oversize_hdr = ((MAX_REQUEST_BYTES as u32) + 1).to_le_bytes();
    write_all_timeout(&client1, &oversize_hdr, DEFAULT_TIMEOUT).expect("write oversize header");
    let resp1 = read_response(&client1);
    assert!(!resp1.ok);
    assert_eq!(resp1.protocol_version, PROTOCOL_VERSION);
    assert_eq!(resp1.error.as_deref(), Some("request_too_large"));
    drop(client1);

    // Client 2 sends a zero-length frame header.
    let client2 = listener.connect();
    write_all_timeout(&client2, &0u32.to_le_bytes(), DEFAULT_TIMEOUT).expect("write zero header");
    let resp2 = read_response(&client2);
    assert!(!resp2.ok);
    assert_eq!(resp2.protocol_version, PROTOCOL_VERSION);
    assert_eq!(resp2.error.as_deref(), Some("invalid_frame"));
    drop(client2);

    // Client 3 still gets a normal answer.
    let client3 = listener.connect();
    let ping = send_json_and_read(&client3, &json!({"id": 1, "method": "ping"}));
    assert!(
        ping.ok,
        "expected ok ping after oversize/zero-length clients, got {ping:?}"
    );
    drop(client3);

    server.stop();
}

#[test]
fn fake_stream_cutoff_header_and_cutoff_body_recover_for_next_client() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    // Cut-off header (only 2 of 4 bytes) then disconnect.
    let client1 = listener.connect();
    write_all_timeout(&client1, &[0x10, 0x00], DEFAULT_TIMEOUT).expect("write partial header");
    drop(client1);

    // Cut-off body (declares 40 bytes, writes 8 bytes) then disconnect.
    let client2 = listener.connect();
    let mut partial = Vec::new();
    partial.extend_from_slice(&40u32.to_le_bytes());
    partial.extend_from_slice(b"{\"id\":1,");
    write_all_timeout(&client2, &partial, DEFAULT_TIMEOUT).expect("write partial body");
    drop(client2);

    // Next client succeeds cleanly.
    let client3 = listener.connect();
    let ping = send_json_and_read(&client3, &json!({"id": 1, "method": "ping"}));
    assert!(
        ping.ok,
        "expected ok ping after cut-off header/body clients, got {ping:?}"
    );
    drop(client3);

    server.stop();
}

#[test]
fn fake_stream_wrong_json_returns_invalid_json_and_recovers() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    // Malformed JSON syntax.
    let client1 = listener.connect();
    write_raw_frame(&client1, b"{not valid json", DEFAULT_TIMEOUT).expect("write bad json");
    let err1 = read_response(&client1);
    assert!(!err1.ok);
    assert_eq!(err1.protocol_version, PROTOCOL_VERSION);
    assert_eq!(err1.error.as_deref(), Some("invalid_json"));
    drop(client1);

    // Non-object JSON value.
    let client2 = listener.connect();
    write_raw_frame(&client2, b"[1, 2, 3]", DEFAULT_TIMEOUT).expect("write non-object json");
    let err2 = read_response(&client2);
    assert!(!err2.ok);
    assert_eq!(err2.error.as_deref(), Some("invalid_json"));
    drop(client2);

    // Next client succeeds cleanly.
    let client3 = listener.connect();
    let ping = send_json_and_read(&client3, &json!({"id": 7, "method": "ping"}));
    assert!(
        ping.ok,
        "expected ok ping after invalid JSON clients, got {ping:?}"
    );
    drop(client3);

    server.stop();
}

#[test]
fn fake_stream_second_client_gets_busy_without_disrupting_active_client() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    let client1 = listener.connect();
    let first_ping = send_json_and_read(&client1, &json!({"id": 1, "method": "ping"}));
    assert!(first_ping.ok);

    // While client 1 stays open, client 2 connects and must receive a bounded "busy" error.
    let client2 = listener.connect();
    let busy = read_response(&client2);
    assert!(!busy.ok);
    assert_eq!(busy.protocol_version, PROTOCOL_VERSION);
    assert_eq!(busy.error.as_deref(), Some("busy"));
    drop(client2);

    // Client 1 is still alive and unaffected.
    let second_ping = send_json_and_read(&client1, &json!({"id": 2, "method": "ping"}));
    assert!(second_ping.ok);
    drop(client1);

    server.stop();
}

#[test]
fn fake_stream_client_leaves_in_the_middle_and_next_client_succeeds() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    // Client 1 sends a valid request and disconnects immediately without reading the reply.
    let client1 = listener.connect();
    let req = serde_json::to_vec(&json!({"id": 1, "method": "ping"})).unwrap();
    write_raw_frame(&client1, &req, DEFAULT_TIMEOUT).expect("write ping");
    drop(client1);

    // Client 2 still succeeds cleanly.
    let client2 = listener.connect();
    let ping = send_json_and_read(&client2, &json!({"id": 2, "method": "ping"}));
    assert!(
        ping.ok,
        "expected ok ping after first client left before reading reply, got {ping:?}"
    );
    drop(client2);

    server.stop();
}

#[test]
fn fake_stream_zero_byte_sequential_fatal_error_and_mid_write_leaves_recover() {
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake-leaves".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        fast_timings(),
    )
    .expect("start fake server");

    // 1. Client connects and leaves immediately with zero bytes sent.
    let zero_byte = listener.connect();
    drop(zero_byte);
    let client1 = listener.connect();
    let ping1 = send_json_and_read(&client1, &json!({"id": 1, "method": "ping"}));
    assert!(
        ping1.ok,
        "expected ok ping after zero-byte client left, got {ping1:?}"
    );
    assert_eq!(ping1.id, json!(1));
    drop(client1);

    // 2. Back-to-back sequential clients that each read their reply and drop must not get "busy".
    for seq in 2..=11u64 {
        let client = listener.connect();
        let ping = send_json_and_read(&client, &json!({"id": seq, "method": "ping"}));
        assert!(
            ping.ok,
            "expected ok ping on sequential client {seq}, got {ping:?}"
        );
        assert_eq!(ping.id, json!(seq));
        drop(client);
    }

    // 3. Fatal-error clients that leave without reading the error reply (including unread trailing
    //    bytes after an oversize header) must not block or poison the next client.
    let bad_oversize = listener.connect();
    let mut oversize_with_garbage = Vec::from(((MAX_REQUEST_BYTES as u32) + 1).to_le_bytes());
    oversize_with_garbage.extend_from_slice(&[b'X'; 256]);
    write_all_timeout(&bad_oversize, &oversize_with_garbage, DEFAULT_TIMEOUT)
        .expect("write oversize frame with trailing bytes");
    drop(bad_oversize);

    let bad_json = listener.connect();
    write_raw_frame(&bad_json, b"{broken", DEFAULT_TIMEOUT).expect("write broken json");
    drop(bad_json);

    let after_bad = listener.connect();
    let ping_after_bad = send_json_and_read(&after_bad, &json!({"id": 20, "method": "ping"}));
    assert!(
        ping_after_bad.ok,
        "expected ok ping after unread fatal-error clients left, got {ping_after_bad:?}"
    );
    assert_eq!(ping_after_bad.id, json!(20));
    drop(after_bad);

    // 4. Client leaves while the server is blocked mid-write on a full output buffer.
    let mid_write = listener.connect_with_server_tx_cap(Some(8));
    let req = serde_json::to_vec(&json!({"id": 21, "method": "ping"})).unwrap();
    write_raw_frame(&mid_write, &req, DEFAULT_TIMEOUT).expect("write ping");
    assert!(
        mid_write.wait_until_rx_len(8, DEFAULT_TIMEOUT),
        "server should fill the 8-byte buffer and block mid-write"
    );
    drop(mid_write);

    let after_mid_write = listener.connect();
    let ping_after_write =
        send_json_and_read(&after_mid_write, &json!({"id": 22, "method": "ping"}));
    assert!(
        ping_after_write.ok,
        "expected ok ping after client left mid-write, got {ping_after_write:?}"
    );
    assert_eq!(ping_after_write.id, json!(22));
    drop(after_mid_write);

    server.stop();
}

#[test]
fn fake_stream_stalled_mid_frame_and_continuous_traffic_still_return_busy() {
    // Part A: a live client stalled mid-header still causes a concurrent second client to get
    // "busy" promptly, and once `frame_read_timeout` expires the next client succeeds.
    {
        let listener = FakeListener::new();
        let mut timings = fast_timings();
        timings.idle_poll_slice = Duration::from_millis(15);
        timings.frame_read_timeout = Duration::from_millis(250);
        let mut server = DebugChannelServer::start_with_listener(
            "fake-stalled-mid-frame".to_string(),
            Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
            FakeProvider::new(),
            timings,
        )
        .expect("start fake server");

        let stalled = listener.connect();
        write_all_timeout(&stalled, &[0x20, 0x00], DEFAULT_TIMEOUT).expect("write partial header");

        let extra = listener.connect();
        let busy = read_response(&extra);
        assert!(
            !busy.ok,
            "expected busy error while first client is stalled mid-frame, got {busy:?}"
        );
        assert_eq!(busy.protocol_version, PROTOCOL_VERSION);
        assert_eq!(busy.error.as_deref(), Some("busy"));
        drop(extra);

        let deadline = Instant::now() + DEFAULT_TIMEOUT;
        loop {
            let next = listener.connect();
            let resp = send_json_and_read(&next, &json!({"id": 2, "method": "ping"}));
            if resp.ok {
                assert_eq!(resp.id, json!(2));
                drop(next);
                break;
            }
            assert_eq!(
                resp.error.as_deref(),
                Some("busy"),
                "expected only busy while waiting for stalled client eviction, got {resp:?}"
            );
            drop(next);
            assert!(
                Instant::now() < deadline,
                "stalled mid-frame client blocked next client past frame_read_timeout"
            );
            thread::sleep(Duration::from_millis(15));
        }
        drop(stalled);

        server.stop();
    }

    // Part B: a live client sending continuous back-to-back requests still causes a concurrent
    // second client to get "busy" without disrupting the active client.
    {
        let listener = FakeListener::new();
        let mut timings = fast_timings();
        timings.idle_poll_slice = Duration::from_millis(15);
        let mut server = DebugChannelServer::start_with_listener(
            "fake-continuous-busy".to_string(),
            Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
            FakeProvider::new(),
            timings,
        )
        .expect("start fake server");

        let client1 = listener.connect();
        let first = send_json_and_read(&client1, &json!({"id": 1, "method": "ping"}));
        assert!(first.ok, "expected initial ping ok, got {first:?}");

        let stop_c1 = Arc::new(AtomicBool::new(false));
        let c1_stop = Arc::clone(&stop_c1);
        let c1_thread = thread::spawn(move || {
            let deadline = Instant::now() + DEFAULT_TIMEOUT;
            let mut seq = 2u64;
            while !c1_stop.load(Ordering::Acquire) && Instant::now() < deadline {
                let resp = send_json_and_read(&client1, &json!({"id": seq, "method": "ping"}));
                assert!(
                    resp.ok,
                    "active client ping {seq} must not be disrupted, got {resp:?}"
                );
                seq += 1;
            }
            drop(client1);
        });

        let client2 = listener.connect();
        let busy = read_response(&client2);
        stop_c1.store(true, Ordering::Release);
        drop(client2);
        c1_thread.join().expect("client 1 thread should join");

        assert!(
            !busy.ok,
            "expected busy error while first client streams requests, got {busy:?}"
        );
        assert_eq!(busy.protocol_version, PROTOCOL_VERSION);
        assert_eq!(busy.error.as_deref(), Some("busy"));

        server.stop();
    }
}

#[test]
fn fake_stream_shutdown_wakes_idle_and_write_blocked_clients_promptly() {
    // Part A: shutdown while an idle client is connected.
    {
        let listener = FakeListener::new();
        let mut timings = fast_timings();
        timings.idle_timeout = Duration::from_secs(30);
        let mut server = DebugChannelServer::start_with_listener(
            "fake-idle-stop".to_string(),
            Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
            FakeProvider::new(),
            timings,
        )
        .expect("start server");

        let client = listener.connect();
        let ping = send_json_and_read(&client, &json!({"id": 1, "method": "ping"}));
        assert!(ping.ok);

        let stopped = BoundedGate::new();
        let stop_gate = Arc::clone(&stopped);
        let stop_thread = thread::spawn(move || {
            server.stop();
            stop_gate.release();
        });
        assert!(
            stopped.wait_timeout(Duration::from_secs(2)),
            "server.stop() must not hang with an idle client connected"
        );
        stop_thread.join().expect("stop thread should join");
        drop(client);
    }

    // Part B: shutdown while the server is blocked writing a reply to a stalled reader.
    {
        let listener = FakeListener::new();
        let mut timings = fast_timings();
        timings.write_timeout = Duration::from_secs(30);
        let mut server = DebugChannelServer::start_with_listener(
            "fake-write-stop".to_string(),
            Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
            FakeProvider::new(),
            timings,
        )
        .expect("start server");

        // Cap the server->client buffer at 8 bytes so the ping response fills it and blocks mid-write.
        let client = listener.connect_with_server_tx_cap(Some(8));
        let req = serde_json::to_vec(&json!({"id": 1, "method": "ping"})).unwrap();
        write_raw_frame(&client, &req, DEFAULT_TIMEOUT).expect("write ping");
        assert!(
            client.wait_until_rx_len(8, DEFAULT_TIMEOUT),
            "server should fill the 8-byte buffer and block mid-write"
        );

        let stopped = BoundedGate::new();
        let stop_gate = Arc::clone(&stopped);
        let stop_thread = thread::spawn(move || {
            server.stop();
            stop_gate.release();
        });
        assert!(
            stopped.wait_timeout(Duration::from_secs(2)),
            "server.stop() must wake a blocked response write promptly"
        );
        stop_thread.join().expect("stop thread should join");
        drop(client);
    }
}

#[test]
fn fake_stream_response_too_large_keeps_connection_open() {
    let listener = FakeListener::new();
    let mut timings = fast_timings();
    timings.max_response_bytes = 48;
    let mut server = DebugChannelServer::start_with_listener(
        "fake-limit".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        FakeProvider::new(),
        timings,
    )
    .expect("start server");

    let client = listener.connect();
    let resp = send_json_and_read(&client, &json!({"id": 11, "method": "ping"}));
    assert!(!resp.ok);
    assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
    assert_eq!(resp.id, json!(11));
    assert_eq!(resp.error.as_deref(), Some("response_too_large"));

    // A second request on the same connection still receives a reply.
    let resp2 = send_json_and_read(&client, &json!({"id": 12, "method": "unknown"}));
    assert!(!resp2.ok);
    assert_eq!(resp2.id, json!(12));
    drop(client);

    server.stop();
}

#[test]
fn run_state_gives_clear_answers_during_start_running_fault_and_shutdown() {
    let bp = BootProbeDebugState::new(Instant::now());
    let view = DebugSessionView::from_boot_probe(Arc::clone(&bp));
    let listener = FakeListener::new();
    let mut server = DebugChannelServer::start_with_listener(
        "fake-lifecycle".to_string(),
        Arc::clone(&listener) as Arc<dyn LocalIpcListener>,
        Arc::clone(&view) as Arc<dyn DebugDataProvider>,
        fast_timings(),
    )
    .expect("start server");

    let client = listener.connect();

    // 1. During start: clear "starting" state and no placeholder fields.
    let start_resp = send_json_and_read(&client, &json!({"id": 1, "method": "run_state"}));
    assert!(start_resp.ok);
    let start_res = start_resp.result.expect("start run_state");
    assert_eq!(start_res["state"], json!("starting"));
    assert_eq!(start_res["session_mode"], json!("boot_probe"));
    assert_eq!(start_res["faulted"], json!(false));
    assert!(start_res.get("ms_since_last_present").is_none());
    assert!(start_res.get("pipelines_compiling").is_none());
    assert!(start_res.get("shaders_translating").is_none());

    // 2. While running.
    bp.set_phase(BootProbePhase::Running);
    let run_resp = send_json_and_read(&client, &json!({"id": 2, "method": "run_state"}));
    assert!(run_resp.ok);
    assert_eq!(run_resp.result.unwrap()["state"], json!("running"));

    // 3. After a guest fault.
    bp.note_fault(0xC000_0005, Some(2));
    let fault_resp = send_json_and_read(&client, &json!({"id": 3, "method": "run_state"}));
    assert!(fault_resp.ok);
    let fault_res = fault_resp.result.expect("fault run_state");
    assert_eq!(fault_res["state"], json!("faulted"));
    assert_eq!(fault_res["faulted"], json!(true));
    assert_eq!(fault_res["fault_exception_code"], json!(0xC000_0005u32));
    assert!(fault_res["fault_exception"].is_string());
    assert_eq!(fault_res["worker_fault_count"], json!(2));

    // 4. During shutdown: clear "shutting_down" while preserving fault history.
    view.mark_shutting_down();
    let stop_resp = send_json_and_read(&client, &json!({"id": 4, "method": "run_state"}));
    assert!(stop_resp.ok);
    let stop_res = stop_resp.result.expect("shutdown run_state");
    assert_eq!(stop_res["state"], json!("shutting_down"));
    assert_eq!(stop_res["faulted"], json!(true));
    assert_eq!(stop_res["fault_exception_code"], json!(0xC000_0005u32));

    drop(client);
    server.stop();
}

#[test]
fn real_os_ipc_silent_client_timeout_second_client_and_shutdown() {
    let channel = unique_test_channel("e2e");
    let listener = bind_local_ipc(&channel).expect("bind real OS local IPC listener");
    let mut timings = fast_timings();
    timings.idle_timeout = Duration::from_millis(250);
    timings.idle_poll_slice = Duration::from_millis(20);
    let mut server = DebugChannelServer::start_with_listener(
        channel.clone(),
        Arc::from(listener),
        FakeProvider::new(),
        timings,
    )
    .expect("start debug server over real OS IPC");

    // Silent client connects and says nothing.
    let silent_client = connect_local_ipc(&channel).expect("connect silent client");

    // Second client must be rejected immediately while client 1 holds the session.
    #[cfg(windows)]
    {
        let busy_err = connect_local_ipc(&channel);
        assert!(
            matches!(busy_err, Err(OsError::Io(ref e)) if e.kind() == io::ErrorKind::WouldBlock),
            "expected Windows single-instance pipe to refuse concurrent second client with WouldBlock"
        );
    }
    #[cfg(unix)]
    {
        let extra = connect_local_ipc(&channel).expect("connect second Unix client");
        let busy = read_response(extra.as_ref());
        assert!(!busy.ok);
        assert_eq!(busy.protocol_version, PROTOCOL_VERSION);
        assert_eq!(busy.error.as_deref(), Some("busy"));
        drop(extra);
    }

    // Wait for silent client's idle_timeout to expire; client 2 must succeed well within DEFAULT_TIMEOUT.
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    let client2 = loop {
        match connect_local_ipc(&channel) {
            Ok(stream) => {
                // On Unix a very early retry could still receive "busy"; check if ping succeeds.
                let req = serde_json::to_vec(&json!({"id": 1, "method": "ping"})).unwrap();
                if write_raw_frame(stream.as_ref(), &req, DEFAULT_TIMEOUT).is_ok()
                    && let Ok(raw) =
                        read_framed_payload(stream.as_ref(), MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT)
                    && let Ok(resp) = serde_json::from_slice::<ResponseEnvelope>(&raw)
                {
                    if resp.ok {
                        assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
                        break stream;
                    }
                    assert_eq!(resp.error.as_deref(), Some("busy"));
                }
            }
            Err(OsError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {}
            Err(other) => panic!(
                "unexpected connect error while waiting for silent client eviction: {other:?}"
            ),
        }
        assert!(
            Instant::now() < deadline,
            "silent client blocked the next client longer than expected"
        );
        thread::sleep(Duration::from_millis(20));
    };

    // Exercise run_state, counters, and unknown_method over the real OS pipe/socket.
    let rs = send_json_and_read(client2.as_ref(), &json!({"id": 2, "method": "run_state"}));
    assert!(rs.ok);
    assert_eq!(rs.result.unwrap()["frame_count"], json!(42));

    let counters = send_json_and_read(client2.as_ref(), &json!({"id": 3, "method": "counters"}));
    assert!(counters.ok);

    let unknown = send_json_and_read(client2.as_ref(), &json!({"id": 4, "method": "nope"}));
    assert!(!unknown.ok);
    assert_eq!(unknown.error.as_deref(), Some("unknown_method"));

    // Leave both real clients open and verify server.stop() does not hang.
    let stopped = BoundedGate::new();
    let stop_gate = Arc::clone(&stopped);
    let stop_thread = thread::spawn(move || {
        server.stop();
        stop_gate.release();
    });
    assert!(
        stopped.wait_timeout(Duration::from_secs(2)),
        "server.stop() must complete promptly while real OS clients remain connected"
    );
    stop_thread.join().expect("stop thread should join");
    drop(client2);
    drop(silent_client);
}

fn connect_real_after_peer_left(channel: &str) -> Box<dyn LocalIpcStream> {
    #[cfg(not(windows))]
    {
        connect_local_ipc(channel).expect("Unix client should connect immediately")
    }
    #[cfg(windows)]
    {
        // On Windows (`nMaxInstances = 1`), the single pipe instance can transiently report
        // `ERROR_PIPE_BUSY` (`WouldBlock`) while the server finishes `DisconnectNamedPipe` and
        // re-arms `ConnectNamedPipe` after the previous client dropped.
        let deadline = Instant::now() + DEFAULT_TIMEOUT;
        loop {
            match connect_local_ipc(channel) {
                Ok(stream) => return stream,
                Err(OsError::Io(ref err)) if err.kind() == io::ErrorKind::WouldBlock => {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for Windows pipe instance to reset after peer left"
                    );
                    thread::sleep(Duration::from_millis(5));
                }
                Err(other) => {
                    panic!("unexpected Windows connect error after previous client left: {other:?}")
                }
            }
        }
    }
}

#[test]
fn real_os_ipc_client_leaves_at_every_stage_and_next_client_succeeds() {
    let channel = unique_test_channel("leave");
    let listener = bind_local_ipc(&channel).expect("bind real OS local IPC listener");
    let mut timings = fast_timings();
    timings.idle_poll_slice = Duration::from_millis(50);
    let mut server = DebugChannelServer::start_with_listener(
        channel.clone(),
        Arc::from(listener),
        FakeProvider::new(),
        timings,
    )
    .expect("start debug server over real OS IPC");

    let assert_next_ping_ok = |id: u64, stage: &str| {
        let client = connect_real_after_peer_left(&channel);
        let ping = send_json_and_read(client.as_ref(), &json!({"id": id, "method": "ping"}));
        assert!(ping.ok, "expected ok ping after {stage}, got {ping:?}");
        assert_eq!(ping.protocol_version, PROTOCOL_VERSION);
        assert_eq!(ping.id, json!(id));
        drop(client);
    };

    // 1. Client connects and leaves immediately (0 bytes).
    let c_zero = connect_real_after_peer_left(&channel);
    drop(c_zero);
    assert_next_ping_ok(1, "zero-byte disconnect");

    // 2. Client writes cut-off 2-byte header and leaves.
    let c_hdr = connect_real_after_peer_left(&channel);
    write_all_timeout(c_hdr.as_ref(), &[0x10, 0x00], DEFAULT_TIMEOUT)
        .expect("write partial header");
    drop(c_hdr);
    assert_next_ping_ok(2, "cut-off header disconnect");

    // 3. Client writes cut-off body (declares 40 bytes, writes 8) and leaves.
    let c_body = connect_real_after_peer_left(&channel);
    let mut partial_body = Vec::new();
    partial_body.extend_from_slice(&40u32.to_le_bytes());
    partial_body.extend_from_slice(b"{\"id\":1,");
    write_all_timeout(c_body.as_ref(), &partial_body, DEFAULT_TIMEOUT).expect("write partial body");
    drop(c_body);
    assert_next_ping_ok(3, "cut-off body disconnect");

    // 4. Client writes oversize header plus unread trailing garbage and leaves without reading.
    let c_oversize = connect_real_after_peer_left(&channel);
    let mut oversize = Vec::from(((MAX_REQUEST_BYTES as u32) + 1).to_le_bytes());
    oversize.extend_from_slice(&[b'Z'; 512]);
    write_all_timeout(c_oversize.as_ref(), &oversize, DEFAULT_TIMEOUT)
        .expect("write oversize frame with trailing bytes");
    drop(c_oversize);
    assert_next_ping_ok(4, "oversize frame without reading reply");

    // 5. Client writes a complete valid request and leaves immediately without reading the reply.
    let c_noreply = connect_real_after_peer_left(&channel);
    let req = serde_json::to_vec(&json!({"id": 99, "method": "ping"})).unwrap();
    write_raw_frame(c_noreply.as_ref(), &req, DEFAULT_TIMEOUT).expect("write ping");
    drop(c_noreply);
    assert_next_ping_ok(5, "leaving before reading reply");

    // 6. Clean sequential handoff right after the previous client read its reply and dropped.
    assert_next_ping_ok(6, "clean sequential disconnect");

    server.stop();
}
