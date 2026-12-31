//! Synthetic end-to-end integration tests for `nyxia-mcp`.
//!
//! All runs, logs, summaries, CSVs, PNGs, and shader containers are constructed
//! from scratch in temporary directories.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, UNIX_EPOCH};

use image::{ImageFormat, Rgba, RgbaImage};
use nyxia_mcp::formats::{parse_nyxia_frame, parse_nyxia_frame_gpu, parse_nyxia_mem};
use nyxia_mcp::protocol::{
    ERR_INVALID_PARAMS, ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE_ERROR,
    LATEST_PROTOCOL_VERSION,
};
use nyxia_mcp::sandbox::RunsRoot;
use nyxia_mcp::server::{LifecycleState, McpServer};
use serde_json::{Value, json};

/// RAII temporary directory removed automatically on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("nyxia-mcp-it-{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn send_json(server: &mut McpServer, msg: &Value) -> Option<Value> {
    let raw = serde_json::to_vec(msg).expect("serialize request");
    server.handle_message_bytes(&raw).map(|out| {
        let line = out.to_json_line();
        assert!(!line.contains('\n'), "MCP stdio response must be one line");
        serde_json::from_str(&line).expect("valid JSON response")
    })
}

fn init_server(runs_dir: &Path) -> McpServer {
    let root = RunsRoot::open(runs_dir).expect("open runs root");
    let mut server = McpServer::new(root);
    let init = send_json(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "1.0.0" }
            }
        }),
    )
    .expect("initialize response");
    assert_eq!(init["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION);
    assert_eq!(server.state(), LifecycleState::Initialized);

    let notif = send_json(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
    );
    assert!(notif.is_none(), "notification must produce no response");
    assert_eq!(server.state(), LifecycleState::Ready);
    server
}

fn call_tool(server: &mut McpServer, id: u64, name: &str, arguments: Value) -> Value {
    let resp = send_json(
        server,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        }),
    )
    .expect("tools/call must reply");
    assert!(
        resp.get("error").is_none(),
        "unexpected protocol error for tool '{name}': {resp}"
    );
    resp["result"].clone()
}

fn make_solid_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut img = RgbaImage::new(width, height);
    for px in img.pixels_mut() {
        *px = Rgba(rgba);
    }
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .expect("encode synthetic PNG");
    out
}

fn build_synthetic_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_len = 32 + chunks.len() * 4;
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for &(fourcc, payload) in chunks {
        offsets.push((header_len + body.len()) as u32);
        body.extend_from_slice(fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let total = (header_len + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn build_synthetic_nyxcap(records: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"NYXCAP\0\0");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 32]); // fingerprint
    out.extend_from_slice(&1u32.to_le_bytes()); // compiler epoch
    out.extend_from_slice(&1u32.to_le_bytes()); // bvh epoch
    for &(kind, payload) in records {
        out.extend_from_slice(b"NREC");
        out.push(kind);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 32]); // synthetic checksum placeholder
        out.extend_from_slice(payload);
    }
    out
}

#[test]
fn protocol_lifecycle_errors_notifications_ping_and_batch() {
    let tmp = TempDir::new("proto");
    let root = RunsRoot::open(tmp.path()).unwrap();
    let mut server = McpServer::new(root);

    // 1. Ping works even before initialize (MCP 2025-11-25 Lifecycle).
    let ping_pre = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": "p0", "method": "ping" }),
    )
    .unwrap();
    assert_eq!(ping_pre["id"], "p0");
    assert_eq!(ping_pre["result"], json!({}));

    // 2. tools/list before initialize -> -32600 Invalid Request.
    let pre_list = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    )
    .unwrap();
    assert_eq!(pre_list["error"]["code"], ERR_INVALID_REQUEST);

    // 3. Batch array -> -32600 Invalid Request (batching removed in MCP 2025-06-18 / 2025-11-25).
    let batch = send_json(
        &mut server,
        &json!([
            { "jsonrpc": "2.0", "id": 10, "method": "ping" },
            { "jsonrpc": "2.0", "id": 11, "method": "ping" }
        ]),
    )
    .unwrap();
    assert_eq!(batch["id"], Value::Null);
    assert_eq!(batch["error"]["code"], ERR_INVALID_REQUEST);

    // 4. Null request id -> -32600 Invalid Request (MCP forbids null request IDs).
    let null_id = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": null, "method": "ping" }),
    )
    .unwrap();
    assert_eq!(null_id["error"]["code"], ERR_INVALID_REQUEST);

    // 5. Invalid JSON and non-UTF-8 bytes -> -32700 Parse error.
    let parse_err = server.handle_message_bytes(b"{not valid json").unwrap();
    let parse_val: Value = serde_json::from_str(&parse_err.to_json_line()).unwrap();
    assert_eq!(parse_val["error"]["code"], ERR_PARSE_ERROR);

    let utf8_err = server.handle_message_bytes(&[0xFF, 0xFE, 0x00]).unwrap();
    let utf8_val: Value = serde_json::from_str(&utf8_err.to_json_line()).unwrap();
    assert_eq!(utf8_val["error"]["code"], ERR_PARSE_ERROR);

    // 6. Invalid initialize params -> -32602.
    let bad_init = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {} }),
    )
    .unwrap();
    assert_eq!(bad_init["error"]["code"], ERR_INVALID_PARAMS);

    // 7. Version negotiation: unknown client version receives latest supported version.
    let init_negotiate = send_json(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "initialize",
            "params": {
                "protocolVersion": "2099-01-01",
                "capabilities": {},
                "clientInfo": { "name": "future-client", "version": "9.0" }
            }
        }),
    )
    .unwrap();
    assert_eq!(
        init_negotiate["result"]["protocolVersion"],
        LATEST_PROTOCOL_VERSION
    );
    assert_eq!(server.negotiated_version(), Some(LATEST_PROTOCOL_VERSION));

    // 8. Double initialize -> -32600.
    let double_init = send_json(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "initialize",
            "params": { "protocolVersion": "2025-11-25" }
        }),
    )
    .unwrap();
    assert_eq!(double_init["error"]["code"], ERR_INVALID_REQUEST);

    // 9. Notifications produce no response (initialized, cancelled, and unknown).
    assert!(
        send_json(
            &mut server,
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
        )
        .is_none()
    );
    assert!(
        send_json(
            &mut server,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": { "requestId": 99, "reason": "user cancelled" }
            })
        )
        .is_none()
    );
    assert!(
        send_json(
            &mut server,
            &json!({ "jsonrpc": "2.0", "method": "notifications/unknown_custom" })
        )
        .is_none()
    );

    // 10. Unknown method -> -32601 Method not found.
    let unknown_method = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": 6, "method": "prompts/list" }),
    )
    .unwrap();
    assert_eq!(unknown_method["error"]["code"], ERR_METHOD_NOT_FOUND);

    // 11. tools/list returns all 12 tools with schemas and read-only annotations.
    let list_resp = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": 7, "method": "tools/list" }),
    )
    .unwrap();
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 12);
    assert!(tools.iter().any(|t| t["name"] == "frame_inspect"));
    for t in tools {
        assert!(t["inputSchema"].is_object());
        assert!(t["outputSchema"].is_object());
        assert_eq!(t["annotations"]["readOnlyHint"], true);
        assert_eq!(t["annotations"]["destructiveHint"], false);
    }

    // 12. Unknown tool -> protocol error -32602 (per MCP 2025-11-25 Server Tools).
    let unknown_tool = send_json(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": { "name": "does_not_exist", "arguments": {} }
        }),
    )
    .unwrap();
    assert_eq!(unknown_tool["error"]["code"], ERR_INVALID_PARAMS);

    // 13. Non-object arguments -> protocol error -32602.
    let bad_args = send_json(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": { "name": "runs", "arguments": [1, 2, 3] }
        }),
    )
    .unwrap();
    assert_eq!(bad_args["error"]["code"], ERR_INVALID_PARAMS);

    // 14. Tool execution error -> JSON-RPC success result with isError: true.
    let missing_run = call_tool(&mut server, 10, "verdict", json!({ "run": "no_such_run" }));
    assert_eq!(missing_run["isError"], true);
    assert!(missing_run.get("structuredContent").is_none());

    // 15. Full stdio framing round-trip via serve_io (including version 2025-06-18).
    let root2 = RunsRoot::open(tmp.path()).unwrap();
    let mut server2 = McpServer::new(root2);
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
    );
    let mut out_bytes = Vec::new();
    server2
        .serve_io(Cursor::new(input), &mut out_bytes)
        .unwrap();
    let out_str = String::from_utf8(out_bytes).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 2, "notification must not emit a line");
    let r1: Value = serde_json::from_str(lines[0]).unwrap();
    let r2: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(r1["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(r2["result"], json!({}));
}

#[test]
fn all_verdicts_and_device_lost_after_guest_fault_rule() {
    let tmp = TempDir::new("verdicts");

    // 1a. graphics_fault via [vk-fault]
    let d_vk = tmp.path().join("v_graphics_vk");
    fs::create_dir_all(&d_vk).unwrap();
    fs::write(
        d_vk.join("stderr.log"),
        "[nyxia-frame] frame=10 ms=260.0 thread: guest_cpu=10.0 submit=200.0 unexplained=50.0 | other_threads: | diagnostics_ms=0.0 submits=2 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n\
         [vk-fault] site=submit res=VK_ERROR_DEVICE_LOST desc=\"GPU page fault detected\"\n\
         [vk-fault]   addr[0]: type=READ_INVALID reported=0x0000000000010000 precision=0x1000\n\
         [nyxia-frame] gpu_fault frame=11 unfinished_ms=512 all_threads: vk_submit=12.0\n",
    )
    .unwrap();

    // 1b. graphics_fault via device_lost_submissions in summary.json
    let d_dls = tmp.path().join("v_graphics_dls");
    fs::create_dir_all(&d_dls).unwrap();
    fs::write(
        d_dls.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "ERROR",
            "frames_presented": 25,
            "gpu_milestones": {
                "command_list_submissions": 100,
                "completed_gpu_submissions": 98,
                "device_lost_submissions": 2
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // 2. guest_fault_main_thread followed by DeviceLost and session_host closed:
    //    MUST NEVER be classified as graphics_fault!
    let d_main = tmp.path().join("v_guest_main");
    fs::create_dir_all(&d_main).unwrap();
    fs::write(
        d_main.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140001020 base=0x0000000140000000 rva=0x1020 tid=1001 t_ms=4200 av=read fault_addr=0x0000000000000008\n\
         \x20 rax=0x0000000000000000 rbx=0x0000000000000001 rcx=0x0000000000000008 rdx=0x0000000000000002 rsi=0x0000000000000003 rdi=0x0000000000000004\n\
         [nyxia-veh]   context tid=1001 guest_thread=1 ms_since_present=16\n\
         [nyxia-launch] Guest faulted (exception=0xC0000005 [EXCEPTION_ACCESS_VIOLATION], rva=0x1020)\n\
         [nyxia-d3d12] session_host closed: call refused call=submit refused=1 (the session was already shut down; this DeviceLost comes from the session wrapper, not from the GPU)\n\
         [nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, segments=1, error=DeviceLost (device lost)\n",
    )
    .unwrap();
    fs::write(
        d_main.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "FAULTED",
            "frames_presented": 120,
            "faults": { "guest_faults": 1, "guest_breakpoints": 0, "host_fault_logs": 0 }
        }))
        .unwrap(),
    )
    .unwrap();

    // 3. guest_fault_other_thread
    let d_other = tmp.path().join("v_guest_other");
    fs::create_dir_all(&d_other).unwrap();
    fs::write(
        d_other.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_ILLEGAL_INSTRUCTION (0xC000001D) rip=0x0000000140002200 base=0x0000000140000000 rva=0x2200 tid=2044 t_ms=5100\n\
         [nyxia-veh]   context tid=2044 guest_thread=9 ms_since_present=33\n\
         [nyxia-kernel] worker_fault_recovery t_ms=5101 tid=2044 code=0xC000001D rva=0x2200\n",
    )
    .unwrap();

    // 4. guest_watchdog (guest fault after ~30 s without present)
    let d_wd = tmp.path().join("v_watchdog");
    fs::create_dir_all(&d_wd).unwrap();
    fs::write(
        d_wd.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=34200\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=30140\n\
         [nyxia-launch] Guest faulted (exception=0x80000003 [EXCEPTION_BREAKPOINT], rva=0x9000)\n\
         [nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, segments=1, error=DeviceLost (device lost)\n",
    )
    .unwrap();

    // 5. asked_to_close
    let d_close = tmp.path().join("v_asked_close");
    fs::create_dir_all(&d_close).unwrap();
    fs::write(
        d_close.join("stderr.log"),
        "[nyxia-d3d12] first Present after exit request tid=1001 quiet=true\n\
         [nyxia-app] session stop reason=window_close elapsed_ms=12500\n",
    )
    .unwrap();
    fs::write(
        d_close.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "elapsed_ms": 12500,
            "frames_presented": 300,
            "frame_cost": { "snapshot": "final", "frames": 300, "slow_frames": 0 }
        }))
        .unwrap(),
    )
    .unwrap();

    // 6. still_running
    let d_run = tmp.path().join("v_running");
    fs::create_dir_all(&d_run).unwrap();
    fs::write(
        d_run.join("stderr.log"),
        "[nyxia-mem] t_ms=4000 commit_mb=1200 ram_mb=800 vram_mb=512\n",
    )
    .unwrap();
    fs::write(
        d_run.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "RUNNING",
            "elapsed_ms": 4000,
            "frames_presented": 90,
            "frame_cost": { "snapshot": "periodic", "frames": 90, "slow_frames": 0 }
        }))
        .unwrap(),
    )
    .unwrap();

    // 7a. unknown (empty run folder)
    let d_unk = tmp.path().join("v_unknown_empty");
    fs::create_dir_all(&d_unk).unwrap();

    // 7b. unknown (lone DeviceLost without [vk-fault], device_lost_submissions, or Guest faulted)
    let d_unk_dl = tmp.path().join("v_unknown_ambiguous_dl");
    fs::create_dir_all(&d_unk_dl).unwrap();
    fs::write(
        d_unk_dl.join("stderr.log"),
        "[nyxia-d3d12] ID3D12CommandQueue::Wait submit failed: queue={type=2, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, segments=1, error=DeviceLost (device lost)\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let cases = [
        ("v_graphics_vk", "graphics_fault"),
        ("v_graphics_dls", "graphics_fault"),
        ("v_guest_main", "guest_fault_main_thread"),
        ("v_guest_other", "guest_fault_other_thread"),
        ("v_watchdog", "guest_watchdog"),
        ("v_asked_close", "asked_to_close"),
        ("v_running", "still_running"),
        ("v_unknown_empty", "unknown"),
        ("v_unknown_ambiguous_dl", "unknown"),
    ];
    for (idx, (run, expected)) in cases.iter().enumerate() {
        let res = call_tool(
            &mut server,
            (idx + 20) as u64,
            "verdict",
            json!({ "run": run }),
        );
        assert_eq!(
            res["structuredContent"]["verdict"], *expected,
            "wrong verdict for {run}: {res}"
        );
        // Verify evidence lines are in strictly non-decreasing log order.
        let mut last_line = 0u64;
        for ev in res["structuredContent"]["evidence"].as_array().unwrap() {
            if let Some(line) = ev.get("line").and_then(Value::as_u64) {
                assert!(
                    line >= last_line,
                    "evidence out of log order for {run}: {line} < {last_line}"
                );
                last_line = line;
            }
        }
    }

    // Check `runs` tool reports running vs ended state accurately.
    let runs_res = call_tool(&mut server, 100, "runs", json!({}));
    let run_list = runs_res["structuredContent"]["runs"].as_array().unwrap();
    let running_entry = run_list.iter().find(|r| r["run"] == "v_running").unwrap();
    assert_eq!(running_entry["state"], "running");
    let closed_entry = run_list
        .iter()
        .find(|r| r["run"] == "v_asked_close")
        .unwrap();
    assert_eq!(closed_entry["state"], "ended");
    assert_eq!(closed_entry["last_frame"], 300);
}

#[test]
fn cutoff_non_utf8_and_growing_files_do_not_crash() {
    let tmp = TempDir::new("resilience");
    let run_dir = tmp.path().join("flaky_run");
    fs::create_dir_all(&run_dir).unwrap();

    // Non-UTF-8 bytes + cut-off final line (no trailing newline).
    let mut log_bytes = Vec::new();
    log_bytes.extend_from_slice(b"[nyxia-mem] t_ms=1000 commit_mb=500 ram_mb=300 vram_mb=200\n");
    log_bytes.extend_from_slice(b"[nyxia-launch] warning: bad bytes ");
    log_bytes.extend_from_slice(&[0xFF, 0xFE, 0x80]);
    log_bytes.extend_from_slice(b" recovered\n");
    log_bytes.extend_from_slice(b"[nyxia-frame] frame=7 ms=310.0 thread: guest_cpu=12.0 submit=200.0 unexplained=98.0 | other_threads: | diagnostics_ms=0.0 submits=3 lists_created=1 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0");
    fs::write(run_dir.join("stderr.log"), &log_bytes).unwrap();

    // Truncated/cut-off summary.json.
    fs::write(
        run_dir.join("summary.json"),
        "{\"schema_version\": 1, \"status\": \"RUN",
    )
    .unwrap();

    // Cut-off mem.csv with a non-UTF-8 cell and incomplete last line.
    let mut csv_bytes = Vec::new();
    csv_bytes.extend_from_slice(b"t_ms,commit_mb,ram_mb,vram_mb\n");
    csv_bytes.extend_from_slice(b"1000,500,300,200\n");
    csv_bytes.extend_from_slice(b"2000,550,320,210\n");
    csv_bytes.extend_from_slice(b"3000,\xFF,broken");
    fs::write(run_dir.join("mem.csv"), &csv_bytes).unwrap();

    let mut server = init_server(tmp.path());

    // Overview, verdict, log, frames, and memory must all succeed cleanly.
    let ov = call_tool(&mut server, 1, "overview", json!({ "run": "flaky_run" }));
    assert!(ov.get("isError").is_none());
    assert!(ov["structuredContent"]["note"].as_str().is_some());

    let log_res = call_tool(
        &mut server,
        2,
        "log",
        json!({ "run": "flaky_run", "query": "bad bytes" }),
    );
    assert_eq!(log_res["structuredContent"]["returned_matches"], 1);
    assert_eq!(log_res["structuredContent"]["non_utf8_lines"], 1);

    let mem_before = call_tool(&mut server, 3, "memory", json!({ "run": "flaky_run" }));
    assert_eq!(mem_before["structuredContent"]["raw_samples"], 2);

    // Growing file: append new lines to stderr.log and mem.csv while server stays alive.
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(run_dir.join("stderr.log"))
            .unwrap();
        writeln!(f).unwrap();
        writeln!(f, "[nyxia-app] session stop reason=timeout elapsed_ms=9000").unwrap();
    }
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(run_dir.join("mem.csv"))
            .unwrap();
        writeln!(f).unwrap();
        writeln!(f, "4000,900,500,450").unwrap();
    }

    let verdict_after = call_tool(&mut server, 4, "verdict", json!({ "run": "flaky_run" }));
    assert_eq!(
        verdict_after["structuredContent"]["verdict"],
        "asked_to_close"
    );

    let mem_after = call_tool(&mut server, 5, "memory", json!({ "run": "flaky_run" }));
    assert_eq!(mem_after["structuredContent"]["raw_samples"], 3);
    assert_eq!(mem_after["structuredContent"]["peaks"]["commit_mb"], 900.0);
}

#[test]
fn sandbox_blocks_traversal_and_escaping_symlinks() {
    let tmp = TempDir::new("sandbox");
    let runs_dir = tmp.path().join("runs");
    let run1 = runs_dir.join("run1");
    fs::create_dir_all(&run1).unwrap();
    let outside_secret = tmp.path().join("outside_secret.log");
    fs::write(&outside_secret, b"sensitive").unwrap();
    let outside_png = tmp.path().join("outside.png");
    fs::write(&outside_png, make_solid_png(8, 8, [200, 200, 200, 255])).unwrap();
    let outside_shader = tmp.path().join("outside.dxbc");
    fs::write(
        &outside_shader,
        build_synthetic_dxbc(&[(b"ISGN", &[0u8; 8])]),
    )
    .unwrap();

    let mut server = init_server(&runs_dir);

    for bad_run in ["..", "../runs", "run1/../run1", "run1\\..\\x", "run1:ads"] {
        let res = call_tool(&mut server, 1, "verdict", json!({ "run": bad_run }));
        assert_eq!(res["isError"], true, "must reject bad run '{bad_run}'");
    }

    for bad_path in [
        "../outside.dxbc",
        "run1/../../outside.dxbc",
        "run1\\..\\..\\outside.dxbc",
        "/etc/passwd",
    ] {
        let res = call_tool(&mut server, 2, "shader", json!({ "path": bad_path }));
        assert_eq!(
            res["isError"], true,
            "must reject escaping shader '{bad_path}'"
        );
    }

    let bad_pic = call_tool(
        &mut server,
        3,
        "picture",
        json!({ "run": "run1", "name": "../../outside.png" }),
    );
    assert_eq!(bad_pic["isError"], true);

    // Symlink escape test (always runs on Unix; runs on Windows when symlink privilege exists).
    let link_png = run1.join("escape.png");
    let link_shader = run1.join("escape.dxbc");
    let created_link = create_file_symlink(&outside_png, &link_png)
        && create_file_symlink(&outside_shader, &link_shader);
    if created_link {
        let pic_res = call_tool(
            &mut server,
            4,
            "picture",
            json!({ "run": "run1", "name": "escape.png" }),
        );
        assert_eq!(
            pic_res["isError"], true,
            "must block escaping picture symlink"
        );
        assert!(
            pic_res["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("escapes"),
            "escaping picture symlink must fail with EscapesRoot, not NotFound: {pic_res}"
        );

        let sh_res = call_tool(
            &mut server,
            5,
            "shader",
            json!({ "run": "run1", "path": "escape.dxbc" }),
        );
        assert_eq!(
            sh_res["isError"], true,
            "must block escaping shader symlink via run + path"
        );
        assert!(
            sh_res["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("escapes"),
            "escaping shader symlink via run + path must fail with EscapesRoot, not NotFound: {sh_res}"
        );

        let sh_root_res = call_tool(
            &mut server,
            6,
            "shader",
            json!({ "path": "run1/escape.dxbc" }),
        );
        assert_eq!(
            sh_root_res["isError"], true,
            "must block escaping shader symlink via root-relative path"
        );
        assert!(
            sh_root_res["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("escapes"),
            "escaping shader symlink via root-relative path must fail with EscapesRoot, not NotFound: {sh_root_res}"
        );

        // Escaping symlink must also not appear in `picture` listing.
        let list_res = call_tool(&mut server, 7, "picture", json!({ "run": "run1" }));
        assert_eq!(list_res["structuredContent"]["total"], 0);
    }
}

#[cfg(unix)]
fn create_file_symlink(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn create_file_symlink(target: &Path, link: &Path) -> bool {
    std::os::windows::fs::symlink_file(target, link).is_ok()
}

#[cfg(unix)]
fn create_dir_symlink(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn create_dir_symlink(target: &Path, link: &Path) -> bool {
    std::os::windows::fs::symlink_dir(target, link).is_ok()
}

fn make_header_only_corrupt_png(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&[8, 6, 0, 0, 0]);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(b"corrupt_idat_payload");
    out
}

#[test]
fn rich_tools_frames_skips_faults_memory_compare_picture_and_shader() {
    let tmp = TempDir::new("rich");
    let run_a = tmp.path().join("run_alpha");
    let run_b = tmp.path().join("run_beta");
    fs::create_dir_all(&run_a).unwrap();
    fs::create_dir_all(&run_b).unwrap();

    fs::write(
        run_a.join("stderr.log"),
        "[nyxia-app] pipeline_cache init status=accepted supplied_bytes=4096 post_init_bytes=4096 empty_baseline_bytes=52 driver_retained_data=true replaced_with_empty=false load_outcome=loaded\n\
         [nyxia-app] shader_cache load status=loaded file_bytes=8192 compiled=120 exceeded_budget=0 failed=2\n\
         [nyxia-mem] t_ms=1000 commit_mb=1000 ram_mb=600 vram_mb=400 vram_budget_mb=8000 gpu_allocated_mb=350 unexplained_mb=20\n\
         [nyxia-frame] frame=10 ms=280.0 thread: guest_cpu=25.0 submit=120.5 descriptors=84.5 unexplained=50.0 | other_threads: translate=18.0 | gpu_waits_by_caller: gpu_wait=60.0 longest_wait=55.0ms(gpu_wait,queue=direct,value=7) | diagnostics_ms=0.0 submits=8 lists_created=2 lists_rebegun=1 shadow_mb_hashed=12 desc_submissions=8 desc_slots=1024 desc_changed_blocks=4 desc_scan_ms=9.5 desc_scan_cpu_ms=9.1 desc_mirrored_slots=4 desc_cleared_slots=0 desc_left_slots=0 desc_host_writes=4 desc_lock_ms=0.5 desc_resolve_ms=1.0 desc_commit_ms=2.0 desc_host_ms=1.5 desc_heapless_submissions=0 desc_offsubmit_syncs=0 desc_offsubmit_slots=0 desc_offsubmit_ms=0.0 upload_staged_mb=4.0 upload_snapshot_mb=4.0 upload_baseline_copy_mb=0.0 upload_fresh_buffers=1 upload_spare_mb=2.0 upload_scan_ms=1.0 upload_prepare_ms=1.0 upload_stage_ms=2.0 hard_faults=2\n\
         [nyxia-frame-gpu] frame=10 submits=8 queue_ms: direct=40.0 compute=12.5 copy=3.0 other=1.0 spans=24 busy_ms=56.5 idle_ms=5.0 covered_ms=50.0\n\
         [nyxia-frame] frame=20 ms=520.0 thread: guest_cpu=15.0 pipeline_create=410.0 unexplained=95.0 | other_threads: | diagnostics_ms=0.0 submits=5 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n\
         [nyxia-skip] summary rows=1 recorded=14 unlisted=0\n\
         [nyxia-skip] row pipeline=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa stage=compute reason=\"unavailable_pso\"\n\
         [nyxia-skip]   shader compute=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb refusal=\"unsupported opcode\"\n\
         [nyxia-skip]   call: Dispatch(8, 8, 1)\n\
         [nyxia-skip]   recorded=14 direct=10 indirect=4 submitted=12 first=[frame:10 submission:1 after-passes:0 op:5] last=[frame:20 submission:2 after-passes:0 op:8]\n\
         [nyxia-xmem] warn t_ms=2050 op=XMemMapPhysicalPages reason=unknown_va_range va=0x100000 pages=4 size=0x40000\n\
         [nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=4100 t_ms=2100 av=read fault_addr=0x0000000000000010\n\
         \x20 rax=0x0000000000000010 rbx=0x0000000000000020 rcx=0x0000000000000030 rdx=0x0000000000000040 rsi=0x0000000000000050 rdi=0x0000000000000060\n\
         [nyxia-veh]   context tid=4100 guest_thread=3 ms_since_present=240\n\
         \x20 fault_mbi base=0x0000000000000000 alloc=0x0000000000000000 size=0x10000 state=0x10000 prot=0x1 type=0x0\n\
         [nyxia-mem] t_ms=2200 commit_mb=1500 ram_mb=900 vram_mb=700 vram_budget_mb=8000 gpu_allocated_mb=620 unexplained_mb=30\n\
         [nyxia-hle] dstorage failure: step=decompress format=bcpack mode=2 size=65536\n\
         [nyxia-app] session stop reason=window_close elapsed_ms=3000\n",
    )
    .unwrap();

    fs::write(
        run_a.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "elapsed_ms": 3000,
            "frames_presented": 60,
            "faults": { "guest_faults": 1, "guest_breakpoints": 0, "host_fault_logs": 0 },
            "gpu_milestones": {
                "unavailable_psos_created": 1,
                "unavailable_pso_dispatches_skipped": 14,
                "pso_demand_compile_count": 3
            },
            "shader_cache": {
                "load_outcome": "loaded",
                "loaded_compiled": 120,
                "hits": 90,
                "misses": 10
            },
            "frame_time_stats": {
                "warmup_frames": 30,
                "streaming": { "count": 30, "p50_ms": 20.0, "p95_ms": 80.0, "p99_ms": 120.0, "max_ms": 280.0 },
                "steady_state": { "count": 30, "p50_ms": 16.5, "p95_ms": 32.0, "p99_ms": 48.0, "max_ms": 520.0 }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Build a 10-point mem.csv with a sharp spike at t_ms=5000.
    let mut csv = String::from("t_ms,commit_mb,ram_mb,vram_mb,vram_budget_mb\n");
    for i in 0..10 {
        let commit = if i == 5 { 2400 } else { 1000 + i * 20 };
        let vram = if i == 5 { 1800 } else { 400 + i * 10 };
        csv.push_str(&format!(
            "{},{},{},{},8000\n",
            i * 1000,
            commit,
            600 + i * 10,
            vram
        ));
    }
    fs::write(run_a.join("mem.csv"), csv).unwrap();

    // Write a black PNG, a bright PNG, and a synthetic DXBC + NYXCAP file.
    fs::write(
        run_a.join("frame_black.png"),
        make_solid_png(64, 32, [0, 0, 0, 255]),
    )
    .unwrap();
    fs::write(
        run_a.join("frame_bright.png"),
        make_solid_png(128, 64, [200, 180, 160, 255]),
    )
    .unwrap();
    fs::write(
        run_a.join("sample.dxbc"),
        build_synthetic_dxbc(&[
            (b"ISGN", &[1u8; 24]),
            (b"OSGN", &[2u8; 16]),
            (b"DXIL", &[3u8; 128]),
            (b"PRIV", &[4u8; 40]),
        ]),
    )
    .unwrap();
    fs::write(
        run_a.join("capture.nyxcap"),
        build_synthetic_nyxcap(&[(1, &[0u8; 64]), (2, &[0u8; 32]), (5, &[0u8; 12])]),
    )
    .unwrap();

    // Run B differs clearly on verdict, frame times, and skips.
    fs::write(
        run_b.join("stderr.log"),
        "[vk-fault] site=submit res=VK_ERROR_DEVICE_LOST desc=\"GPU page fault\"\n",
    )
    .unwrap();
    fs::write(
        run_b.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "ERROR",
            "elapsed_ms": 2000,
            "frames_presented": 60,
            "gpu_milestones": {
                "unavailable_psos_created": 0,
                "unavailable_pso_dispatches_skipped": 0,
                "pso_demand_compile_count": 3
            },
            "shader_cache": {
                "load_outcome": "loaded",
                "loaded_compiled": 120,
                "hits": 90,
                "misses": 10
            },
            "frame_time_stats": {
                "warmup_frames": 30,
                "steady_state": { "count": 30, "p50_ms": 34.0, "p95_ms": 32.5, "p99_ms": 95.0, "max_ms": 110.0 }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    // `frames`
    let fr = call_tool(
        &mut server,
        1,
        "frames",
        json!({ "run": "run_alpha", "from_frame": 10, "to_frame": 25, "min_ms": 250.0, "sort": "ms_desc" }),
    );
    let fr_list = fr["structuredContent"]["frames"].as_array().unwrap();
    assert_eq!(fr_list.len(), 2);
    assert_eq!(fr_list[0]["frame"], 20);
    assert_eq!(fr_list[1]["frame"], 10);
    assert_eq!(fr_list[1]["gpu"]["direct_ms"], 40.0);

    // `skips`
    let sk = call_tool(&mut server, 2, "skips", json!({ "run": "run_alpha" }));
    assert_eq!(sk["structuredContent"]["total_rows"], 1);
    assert_eq!(sk["structuredContent"]["by_reason"][0]["recorded"], 14);
    assert_eq!(
        sk["structuredContent"]["by_shader"][0]["refusal"],
        "unsupported opcode"
    );

    // `faults`
    let fl = call_tool(&mut server, 3, "faults", json!({ "run": "run_alpha" }));
    let f0 = &fl["structuredContent"]["faults"][0];
    assert_eq!(f0["ms_since_present"], 240);
    assert_eq!(f0["registers"]["rax"], "0x0000000000000010");
    assert!(!f0["nearby_memory_notes"].as_array().unwrap().is_empty());

    // `memory` reduced to 4 points must preserve exact peak (2400 MiB).
    let mem = call_tool(
        &mut server,
        4,
        "memory",
        json!({ "run": "run_alpha", "points": 4 }),
    );
    assert_eq!(mem["structuredContent"]["downsampled"], true);
    assert_eq!(mem["structuredContent"]["returned_points"], 4);
    assert_eq!(mem["structuredContent"]["peaks"]["commit_mb"], 2400.0);
    let series = mem["structuredContent"]["series"].as_array().unwrap();
    assert!(series.iter().any(|p| p["commit_mb"] == 2400.0));

    // `log` with wildcard pattern, tag, and context lines.
    let lg = call_tool(
        &mut server,
        5,
        "log",
        json!({
            "run": "run_alpha",
            "tag": "nyxia-xmem",
            "query": "op=XMem*reason=unknown*",
            "pattern": true,
            "context": 1
        }),
    );
    let m0 = &lg["structuredContent"]["matches"][0];
    assert_eq!(m0["before"].as_array().unwrap().len(), 1);
    assert_eq!(m0["after"].as_array().unwrap().len(), 1);

    // `compare`: reports clear differences (verdict, steady_p50_ms, skips) and omits unchanged ones.
    let cmp = call_tool(
        &mut server,
        6,
        "compare",
        json!({ "run_a": "run_alpha", "run_b": "run_beta" }),
    );
    let diffs = cmp["structuredContent"]["differences"].as_array().unwrap();
    assert!(diffs.iter().any(|d| d["metric"] == "verdict"));
    assert!(diffs.iter().any(|d| d["metric"] == "steady_p50_ms"));
    assert!(!diffs.iter().any(|d| d["metric"] == "steady_p95_ms"));
    assert!(!diffs.iter().any(|d| d["metric"] == "shader_cache_hits"));

    // `picture` list mode with brightness=true flags black vs bright frames by mean brightness.
    let pic_list = call_tool(
        &mut server,
        7,
        "picture",
        json!({ "run": "run_alpha", "brightness": true }),
    );
    let pics = pic_list["structuredContent"]["pictures"]
        .as_array()
        .unwrap();
    assert_eq!(pics.len(), 2);
    let black = pics
        .iter()
        .find(|p| p["name"] == "frame_black.png")
        .unwrap();
    let bright = pics
        .iter()
        .find(|p| p["name"] == "frame_bright.png")
        .unwrap();
    assert_eq!(black["is_black"], true);
    assert_eq!(black["mean_brightness"], 0.0);
    assert_eq!(bright["is_black"], false);
    assert!(bright["mean_brightness"].as_f64().unwrap() > 170.0);

    // `picture` fetch mode returns MCP image content and scales down on request.
    let pic_img = call_tool(
        &mut server,
        8,
        "picture",
        json!({ "run": "run_alpha", "name": "frame_bright.png", "max_width": 64 }),
    );
    assert_eq!(pic_img["structuredContent"]["scaled"], true);
    assert_eq!(pic_img["structuredContent"]["width"], 64);
    assert_eq!(pic_img["structuredContent"]["height"], 32);
    let content = pic_img["content"].as_array().unwrap();
    let image_block = content.iter().find(|c| c["type"] == "image").unwrap();
    assert_eq!(image_block["mimeType"], "image/png");
    assert!(!image_block["data"].as_str().unwrap().is_empty());

    // `shader` reports DXBC and NYXCAP chunk names and sizes only.
    let sh_dxbc = call_tool(
        &mut server,
        9,
        "shader",
        json!({ "path": "run_alpha/sample.dxbc" }),
    );
    assert_eq!(sh_dxbc["structuredContent"]["format"], "DXBC");
    let chunks = sh_dxbc["structuredContent"]["chunks"].as_array().unwrap();
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0]["name"], "ISGN");
    assert_eq!(chunks[0]["size"], 24);
    assert_eq!(chunks[2]["name"], "DXIL");
    assert_eq!(chunks[2]["size"], 128);
    assert_eq!(chunks[3]["name"], "PRIV");
    assert_eq!(chunks[3]["size"], 40);

    let sh_cap = call_tool(
        &mut server,
        10,
        "shader",
        json!({ "run": "run_alpha", "path": "capture.nyxcap" }),
    );
    assert_eq!(sh_cap["structuredContent"]["format"], "NYXCAP");
    let cap_chunks = sh_cap["structuredContent"]["chunks"].as_array().unwrap();
    assert_eq!(cap_chunks.len(), 3);
    assert_eq!(cap_chunks[0]["name"], "BLOB");
    assert_eq!(cap_chunks[0]["size"], 64);
    assert_eq!(cap_chunks[2]["name"], "REFUSAL");
    assert_eq!(cap_chunks[2]["size"], 12);
}

#[test]
fn streams_200000_line_log_within_five_seconds() {
    let tmp = TempDir::new("large200k");
    let run_dir = tmp.path().join("big_run");
    fs::create_dir_all(&run_dir).unwrap();

    let log_path = run_dir.join("stderr.log");
    {
        let file = fs::File::create(&log_path).unwrap();
        let mut writer = std::io::BufWriter::with_capacity(128 * 1024, file);
        for i in 1..=200_000u64 {
            if i == 150_000 {
                writeln!(
                    writer,
                    "[nyxia-xmem] warn t_ms=99000 op=XMemMapPhysicalPages reason=unknown_va_range va=0x200000 pages=2 size=0x20000"
                )
                .unwrap();
            } else if i == 199_999 {
                writeln!(
                    writer,
                    "[nyxia-app] session stop reason=window_close elapsed_ms=120000"
                )
                .unwrap();
            } else {
                writeln!(
                    writer,
                    "[nyxia-mem] t_ms={i} commit_mb=1024 ram_mb=512 vram_mb=256"
                )
                .unwrap();
            }
        }
        writer.flush().unwrap();
    }

    let mut server = init_server(tmp.path());

    // Measure streaming search + verdict over 200,000 lines.
    // Target ceiling: <= 5 seconds (chosen generously for debug builds on shared CI runners).
    let budget = Duration::from_secs(5);
    let started = Instant::now();
    let log_res = call_tool(
        &mut server,
        1,
        "log",
        json!({
            "run": "big_run",
            "tag": "nyxia-xmem",
            "query": "unknown_va_range",
            "context": 2
        }),
    );
    let verdict_res = call_tool(&mut server, 2, "verdict", json!({ "run": "big_run" }));
    let elapsed = started.elapsed();

    assert_eq!(log_res["structuredContent"]["total_lines_scanned"], 200_000);
    assert_eq!(log_res["structuredContent"]["returned_matches"], 1);
    assert_eq!(log_res["structuredContent"]["matches"][0]["line"], 150_000);
    assert_eq!(
        verdict_res["structuredContent"]["verdict"],
        "asked_to_close"
    );
    assert!(
        elapsed <= budget,
        "200,000-line streaming log + verdict took {:?}, exceeding {:?} budget",
        elapsed,
        budget
    );
}

#[test]
fn mem_csv_compact_bytes_and_unit_suffixed_forms_and_overview_lowest_avail_ram() {
    let tmp = TempDir::new("mem_csv_forms");
    let compact_run = tmp.path().join("compact_run");
    let unit_run = tmp.path().join("unit_run");
    fs::create_dir_all(&compact_run).unwrap();
    fs::create_dir_all(&unit_run).unwrap();

    // Compact byte-unit header (`t,private,ws,avail_ram,commit_free`) with `t` in seconds
    // and sizes in bytes, plus a distinct stderr [nyxia-mem] line so fallback is caught.
    fs::write(
        compact_run.join("mem.csv"),
        "t,private,ws,avail_ram,commit_free\n\
         0.0,1073741824,536870912,8589934592,10737418240\n\
         1.5,2147483648,1073741824,2147483648,3221225472\n\
         2.4,1610612736,805306368,4294967296,6442450944\n",
    )
    .unwrap();
    fs::write(
        compact_run.join("stderr.log"),
        "[nyxia-mem] t_ms=500 commit_mb=100 ram_mb=50\n",
    )
    .unwrap();

    // Existing explicit unit-suffixed form.
    fs::write(
        unit_run.join("mem.csv"),
        "t_ms,commit_mb,ram_mb,vram_mb\n\
         1000,700,400,250\n\
         2000,900,500,300\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let mem_compact = call_tool(&mut server, 1, "memory", json!({ "run": "compact_run" }));
    let sc = &mem_compact["structuredContent"];
    assert_eq!(sc["source_used"], "mem.csv");
    assert_eq!(sc["mem_csv_format"], "compact_bytes");
    assert_eq!(sc["raw_samples"], 3);
    assert!(
        sc.get("note").is_none(),
        "compact mem.csv should not report malformed rows: {sc}"
    );
    assert_eq!(sc["peaks"]["commit_mb"], 2048.0);
    assert_eq!(sc["peaks"]["ram_mb"], 1024.0);
    assert_eq!(sc["peaks"]["min_avail_ram_mb"], 2048.0);
    assert_eq!(sc["peaks"]["min_commit_free_mb"], 3072.0);
    let series = sc["series"].as_array().unwrap();
    assert_eq!(series[0]["t_ms"], 0);
    assert_eq!(series[1]["t_ms"], 1500);
    assert_eq!(series[1]["avail_ram_mb"], 2048.0);
    assert_eq!(series[1]["commit_free_mb"], 3072.0);
    assert_eq!(series[2]["t_ms"], 2400);
    let mem_text = mem_compact["content"][0]["text"].as_str().unwrap();
    assert!(mem_text.contains("compact_bytes"));

    let ov = call_tool(&mut server, 2, "overview", json!({ "run": "compact_run" }));
    let ov_sc = &ov["structuredContent"];
    assert_eq!(ov_sc["memory_peaks"]["peak_commit_mb"], 2048.0);
    assert_eq!(ov_sc["memory_peaks"]["peak_ram_mb"], 1024.0);
    assert_eq!(ov_sc["memory_peaks"]["min_avail_ram_mb"], 2048.0);
    assert_eq!(ov_sc["memory_peaks"]["min_commit_free_mb"], 3072.0);
    assert_eq!(ov_sc["memory_peaks"]["mem_csv_format"], "compact_bytes");
    let ov_text = ov["content"][0]["text"].as_str().unwrap();
    assert!(
        ov_text
            .lines()
            .any(|line| line.starts_with("Lowest available RAM (MiB):") && line.contains("2048.0")),
        "overview must give lowest avail_ram a line of its own: {ov_text}"
    );

    let mem_unit = call_tool(&mut server, 3, "memory", json!({ "run": "unit_run" }));
    assert_eq!(mem_unit["structuredContent"]["source_used"], "mem.csv");
    assert_eq!(
        mem_unit["structuredContent"]["mem_csv_format"],
        "unit_suffixed"
    );
    assert_eq!(mem_unit["structuredContent"]["peaks"]["commit_mb"], 900.0);
    assert!(
        mem_unit["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("unit_suffixed")
    );
}

#[test]
fn skips_and_overview_report_recorded_skips_without_log_row() {
    let tmp = TempDir::new("skips_unexplained");
    let run_dir = tmp.path().join("many_skips");
    fs::create_dir_all(&run_dir).unwrap();

    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-skip] summary rows=1 recorded=200 unlisted=0\n\
         [nyxia-skip] row pipeline=1111 stage=graphics reason=\"unavailable_pso\"\n\
         [nyxia-skip]   shader pixel=2222 refusal=\"unsupported\"\n\
         [nyxia-skip]   recorded=200 direct=200 indirect=0 submitted=200 first=[frame:1 submission:1 in-pass:1 op:1] last=[frame:5 submission:5 in-pass:1 op:1]\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "gpu_milestones": {
                "unavailable_pso_draws_skipped": 12000,
                "inline_va_dispatches_skipped": 345
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let sk = call_tool(&mut server, 1, "skips", json!({ "run": "many_skips" }));
    let sk_sc = &sk["structuredContent"];
    assert_eq!(sk_sc["total_recorded"], 12345);
    assert_eq!(sk_sc["explained_in_log"], 200);
    assert_eq!(sk_sc["unexplained_in_log"], 12145);
    let sk_text = sk["content"][0]["text"].as_str().unwrap();
    assert!(sk_text.contains("without_log_row=12145"));
    assert!(sk_text.contains("12145 of 12345"));

    let ov = call_tool(&mut server, 2, "overview", json!({ "run": "many_skips" }));
    let ov_sk = &ov["structuredContent"]["skips"];
    assert_eq!(ov_sk["total_recorded"], 12345);
    assert_eq!(ov_sk["explained_in_log"], 200);
    assert_eq!(ov_sk["unexplained_in_log"], 12145);
    let ov_text = ov["content"][0]["text"].as_str().unwrap();
    assert!(ov_text.contains("without_log_row=12145"));
    assert!(ov_text.contains("12145 of 12345"));
}

#[test]
fn frames_accepts_sort_longest_alias_for_ms_desc() {
    let tmp = TempDir::new("frames_longest");
    let run_dir = tmp.path().join("sort_run");
    fs::create_dir_all(&run_dir).unwrap();
    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-frame] frame=1 ms=120.0 thread: guest_cpu=10.0 unexplained=110.0 | other_threads: | diagnostics_ms=0.0 submits=1 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n\
         [nyxia-frame] frame=2 ms=480.0 thread: guest_cpu=20.0 unexplained=460.0 | other_threads: | diagnostics_ms=0.0 submits=2 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n\
         [nyxia-frame] frame=3 ms=260.0 thread: guest_cpu=15.0 unexplained=245.0 | other_threads: | diagnostics_ms=0.0 submits=1 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let longest = call_tool(
        &mut server,
        1,
        "frames",
        json!({ "run": "sort_run", "sort": "longest" }),
    );
    assert!(longest.get("isError").is_none());
    let list = longest["structuredContent"]["frames"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    assert_eq!(list[0]["frame"], 2);
    assert_eq!(list[1]["frame"], 3);
    assert_eq!(list[2]["frame"], 1);

    let bad = call_tool(
        &mut server,
        2,
        "frames",
        json!({ "run": "sort_run", "sort": "bogus" }),
    );
    assert_eq!(bad["isError"], true);
    assert!(
        bad["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("longest")
    );
}

#[test]
fn picture_list_defaults_to_12_newest_and_header_only_without_brightness() {
    let tmp = TempDir::new("pic_fast_list");
    let run_dir = tmp.path().join("many_pics");
    fs::create_dir_all(&run_dir).unwrap();

    let valid_png = make_solid_png(16, 16, [180, 180, 180, 255]);
    let header_only_corrupt = make_header_only_corrupt_png(320, 180);
    let base_time = UNIX_EPOCH + Duration::from_secs(1_700_000_000);

    for i in 1..=15u64 {
        let name = format!("shot_{i:02}.png");
        let path = run_dir.join(&name);
        let bytes: &[u8] = if i == 2 {
            // Newest file: valid 24-byte PNG header (320x180) with corrupt IDAT body.
            &header_only_corrupt
        } else if i == 1 {
            // Oldest file: completely invalid bytes (must never be touched by default list).
            b"not a png at all"
        } else {
            &valid_png
        };
        let mut f = File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        f.flush().unwrap();
        let mtime = if i == 2 {
            base_time + Duration::from_secs(200)
        } else {
            base_time + Duration::from_secs(i * 10)
        };
        f.set_modified(mtime).unwrap();
    }

    let mut server = init_server(tmp.path());

    // Default listing: 12 newest, header-only dimensions without decoding pixels.
    let res = call_tool(&mut server, 1, "picture", json!({ "run": "many_pics" }));
    let sc = &res["structuredContent"];
    assert_eq!(sc["total"], 15);
    assert_eq!(sc["returned"], 12);
    assert_eq!(sc["truncated"], true);
    assert_eq!(sc["brightness"], false);
    let pics = sc["pictures"].as_array().unwrap();
    assert_eq!(pics.len(), 12);
    assert_eq!(pics[0]["name"], "shot_02.png");
    assert_eq!(pics[0]["width"], 320);
    assert_eq!(pics[0]["height"], 180);
    assert!(
        pics[0].get("error").is_none(),
        "header-only mode must not fail on corrupt IDAT: {}",
        pics[0]
    );
    assert!(pics[0].get("mean_brightness").is_none());
    assert!(pics[0].get("is_black").is_none());
    assert_eq!(pics[1]["name"], "shot_15.png");
    assert!(
        !pics.iter().any(|p| p["name"] == "shot_01.png"),
        "oldest picture outside the 12 newest must be omitted"
    );

    // Asking for brightness decodes only the requested limit (2 newest).
    let with_brightness = call_tool(
        &mut server,
        2,
        "picture",
        json!({ "run": "many_pics", "brightness": true, "limit": 2 }),
    );
    let b_sc = &with_brightness["structuredContent"];
    assert_eq!(b_sc["returned"], 2);
    assert_eq!(b_sc["brightness"], true);
    let b_pics = b_sc["pictures"].as_array().unwrap();
    assert_eq!(b_pics[0]["name"], "shot_02.png");
    assert!(
        b_pics[0].get("error").is_some(),
        "brightness=true must decode pixels and report corrupt IDAT"
    );
    assert_eq!(b_pics[1]["name"], "shot_15.png");
    assert_eq!(b_pics[1]["is_black"], false);
    assert!(b_pics[1]["mean_brightness"].as_f64().unwrap() > 170.0);
}

#[test]
fn interleaved_stderr_lines_preserve_veh_context_watchdog_and_fault_details() {
    let tmp = TempDir::new("interleaved_veh");
    let run_dir = tmp.path().join("veh_interleaved");
    fs::create_dir_all(&run_dir).unwrap();

    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=34200\n\
         \x20 rax=0x0000000000000001 rbx=0x0000000000000002 rcx=0x0000000000000003 rdx=0x0000000000000004 rsi=0x0000000000000005 rdi=0x0000000000000006\n\
         [nyxia-mem] t_ms=34200 commit_mb=1500 ram_mb=900 vram_mb=500\n\
         [nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x000000014000A000 base=0x0000000140000000 rva=0xA000 tid=3009 t_ms=34201\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=30140\n\
         \x20 fault_mbi base=0x0000000000000000 alloc=0x0000000000000000 size=0x10000 state=0x10000 prot=0x1 type=0x0\n\
         [nyxia-mem] t_ms=34202 commit_mb=1502 ram_mb=901 vram_mb=500\n\
         \x20 stack[+0x00]=0x0000000140009100 (base=0x0000000140000000 rva=0x9100)\n\
         [nyxia-veh]   sibling tid=3006 rip=rva=0x00001234 frames=[0x00005678]\n\
         [nyxia-veh]   context tid=3009 guest_thread=8 ms_since_present=12\n\
         [nyxia-launch] Guest faulted (exception=0x80000003 [EXCEPTION_BREAKPOINT], rva=0x9000)\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let verdict = call_tool(
        &mut server,
        1,
        "verdict",
        json!({ "run": "veh_interleaved" }),
    );
    assert_eq!(verdict["structuredContent"]["verdict"], "guest_watchdog");

    let faults = call_tool(
        &mut server,
        2,
        "faults",
        json!({ "run": "veh_interleaved" }),
    );
    let list = faults["structuredContent"]["faults"].as_array().unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(list[0]["tid"], 3005);
    assert_eq!(list[0]["guest_thread"], 4);
    assert_eq!(list[0]["ms_since_present"], 30140);
    assert!(
        !list[0]["memory_inspection"].as_array().unwrap().is_empty(),
        "fault_mbi must survive interleaved stderr lines"
    );
    assert!(
        !list[0]["stack_frames"].as_array().unwrap().is_empty(),
        "stack frames must survive interleaved stderr lines"
    );
    assert!(
        !list[0]["siblings"].as_array().unwrap().is_empty(),
        "sibling snapshot must survive interleaved stderr lines"
    );
    assert_eq!(list[1]["tid"], 3009);
    assert_eq!(list[1]["ms_since_present"], 12);
}

#[test]
fn skip_accumulator_parses_first_skip_without_bleeding_into_previous_row() {
    let tmp = TempDir::new("first_skip");
    let run_dir = tmp.path().join("skip_run");
    fs::create_dir_all(&run_dir).unwrap();

    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-skip] first submission pipeline=aaaa stage=compute reason=\"unavailable_pso\"\n\
         [nyxia-skip]   shader compute=1111 refusal=\"refusal_a\"\n\
         [nyxia-skip]   recorded=5 direct=5 indirect=0 submitted=5 first=[frame:1 submission:1 after-passes:0 op:1] last=[frame:5 submission:5 after-passes:0 op:1]\n\
         [nyxia-skip] first skip pipeline=bbbb stage=graphics reason=\"inline_va\"\n\
         [nyxia-skip]   shader vertex=2222 refusal=\"refusal_b\"\n\
         [nyxia-skip]   call: DrawInstanced(3, 1, 0, 0)\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let sk = call_tool(&mut server, 1, "skips", json!({ "run": "skip_run" }));
    let sc = &sk["structuredContent"];
    assert_eq!(sc["total_rows"], 2);
    let rows = sc["rows"].as_array().unwrap();
    let row_a = rows.iter().find(|r| r["pipeline"] == "aaaa").unwrap();
    let row_b = rows.iter().find(|r| r["pipeline"] == "bbbb").unwrap();
    assert_eq!(row_a["recorded"], 5);
    assert_eq!(row_a["shaders"].as_array().unwrap().len(), 1);
    assert_eq!(row_a["shaders"][0]["hash"], "1111");
    assert!(row_a["calls"].as_array().unwrap().is_empty());

    assert_eq!(row_b["stage"], "graphics");
    assert_eq!(row_b["reason"], "inline_va");
    assert_eq!(row_b["recorded"], 1);
    assert_eq!(row_b["shaders"].as_array().unwrap().len(), 1);
    assert_eq!(row_b["shaders"][0]["hash"], "2222");
    assert_eq!(row_b["shaders"][0]["refusal"], "refusal_b");
    assert_eq!(row_b["calls"][0], "DrawInstanced(3, 1, 0, 0)");

    let shader_b = sc["by_shader"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["shader_hash"] == "2222")
        .unwrap();
    assert_eq!(shader_b["recorded"], 1);
    assert_eq!(shader_b["submitted"], 0);

    let ov = call_tool(&mut server, 2, "overview", json!({ "run": "skip_run" }));
    assert_eq!(ov["structuredContent"]["skips"]["distinct_rows"], 2);
    assert_eq!(
        ov["structuredContent"]["skips"]["by_reason"]["inline_va"],
        1
    );
}

#[test]
fn live_running_session_with_worker_fault_recovery_stays_still_running() {
    let tmp = TempDir::new("live_worker_recovery");
    let run_dir = tmp.path().join("live_recovered");
    fs::create_dir_all(&run_dir).unwrap();

    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_ILLEGAL_INSTRUCTION (0xC000001D) rip=0x0000000140002200 base=0x0000000140000000 rva=0x2200 tid=2044 t_ms=5100\n\
         [nyxia-veh]   context tid=2044 guest_thread=9 ms_since_present=33\n\
         [nyxia-kernel] worker_fault_recovery t_ms=5101 tid=2044 code=0xC000001D rva=0x2200\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "RUNNING",
            "elapsed_ms": 9000,
            "frames_presented": 120,
            "frame_cost": { "snapshot": "periodic", "frames": 120, "slow_frames": 0 }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let verdict = call_tool(
        &mut server,
        1,
        "verdict",
        json!({ "run": "live_recovered" }),
    );
    assert_eq!(verdict["structuredContent"]["verdict"], "still_running");
    let evidence = verdict["structuredContent"]["evidence"].as_array().unwrap();
    assert!(
        evidence
            .iter()
            .any(|e| e["role"] == "worker_fault_recovery"),
        "still_running verdict should keep worker_fault_recovery in evidence: {evidence:?}"
    );

    let runs = call_tool(&mut server, 2, "runs", json!({ "state": "running" }));
    let list = runs["structuredContent"]["runs"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["run"], "live_recovered");
    assert_eq!(list[0]["state"], "running");
}

#[test]
fn overview_and_compare_tally_veh_faults_when_summary_missing_or_truncated() {
    let tmp = TempDir::new("faults_without_summary");
    let clean_dir = tmp.path().join("clean_run");
    let crashed_dir = tmp.path().join("crashed_no_summary");
    fs::create_dir_all(&clean_dir).unwrap();
    fs::create_dir_all(&crashed_dir).unwrap();

    fs::write(
        clean_dir.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "frames_presented": 60,
            "faults": { "guest_faults": 0, "guest_breakpoints": 0, "host_fault_logs": 0 }
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        crashed_dir.join("stderr.log"),
        "[nyxia-veh] guest fault ACCESS_VIOLATION (0xC0000005) rip=0x0000000140001020 base=0x0000000140000000 rva=0x1020 tid=1001 t_ms=1000\n\
         [nyxia-veh] guest fault BREAKPOINT (0x80000003) rip=0x0000000140002020 base=0x0000000140000000 rva=0x2020 tid=1002 t_ms=1100\n\
         [nyxia-veh] host/external fault ACCESS_VIOLATION (0xC0000005) rip=0x00007FF700001000 tid=1003 t_ms=1200\n\
         [nyxia-launch] Guest faulted (exception=0xC0000005 [EXCEPTION_ACCESS_VIOLATION], rva=0x1020)\n",
    )
    .unwrap();
    // Truncated summary.json so summary load fails.
    fs::write(crashed_dir.join("summary.json"), "{\"schema_version\": 1").unwrap();

    let mut server = init_server(tmp.path());

    let ov = call_tool(
        &mut server,
        1,
        "overview",
        json!({ "run": "crashed_no_summary" }),
    );
    let faults = &ov["structuredContent"]["faults"];
    assert_eq!(faults["guest_faults"], 2);
    assert_eq!(faults["guest_breakpoints"], 1);
    assert_eq!(faults["host_fault_logs"], 1);

    let cmp = call_tool(
        &mut server,
        2,
        "compare",
        json!({ "run_a": "clean_run", "run_b": "crashed_no_summary" }),
    );
    let diffs = cmp["structuredContent"]["differences"].as_array().unwrap();
    assert!(diffs.iter().any(|d| d["metric"] == "guest_faults"));
    assert!(diffs.iter().any(|d| d["metric"] == "guest_breakpoints"));
    assert!(diffs.iter().any(|d| d["metric"] == "host_fault_logs"));
}

#[test]
fn picture_discovery_deduplicates_in_run_symlinks_and_dir_cycles() {
    let tmp = TempDir::new("pic_dedup");
    let run_dir = tmp.path().join("symlink_run");
    let sub_dir = run_dir.join("sub");
    fs::create_dir_all(&sub_dir).unwrap();

    let png = make_solid_png(16, 16, [120, 120, 120, 255]);
    let f1 = run_dir.join("frame_001.png");
    let f2 = sub_dir.join("frame_002.png");
    fs::write(&f1, &png).unwrap();
    fs::write(&f2, &png).unwrap();

    let file_link_ok = create_file_symlink(&f1, &run_dir.join("latest.png"));
    let dir_link_ok = create_dir_symlink(&run_dir, &sub_dir.join("up"));

    let mut server = init_server(tmp.path());
    if file_link_ok || dir_link_ok {
        let pic = call_tool(&mut server, 1, "picture", json!({ "run": "symlink_run" }));
        assert_eq!(pic["structuredContent"]["total"], 2);
        assert_eq!(pic["structuredContent"]["returned"], 2);

        let ov = call_tool(&mut server, 2, "overview", json!({ "run": "symlink_run" }));
        assert_eq!(ov["structuredContent"]["picture_count"], 2);

        let runs = call_tool(&mut server, 3, "runs", json!({}));
        let entry = runs["structuredContent"]["runs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["run"] == "symlink_run")
            .unwrap();
        assert_eq!(entry["picture_count"], 2);
    }
}

#[test]
fn serve_io_emits_invalid_request_for_oversize_message_at_eof_without_newline() {
    let tmp = TempDir::new("oversize_eof");
    let root = RunsRoot::open(tmp.path()).unwrap();
    let mut server = McpServer::new(root);

    let oversize_len = (16 * 1024 * 1024 + 1) as u64;
    let reader = BufReader::new(std::io::repeat(b'a').take(oversize_len));
    let mut out_bytes = Vec::new();
    server.serve_io(reader, &mut out_bytes).unwrap();

    let out_str = String::from_utf8(out_bytes).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(
        lines.len(),
        1,
        "oversize message ending at EOF must emit a single -32600 error frame"
    );
    let resp: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(resp["error"]["code"], ERR_INVALID_REQUEST);
}

#[test]
fn parse_nyxia_frame_handles_va_table_build_counts_and_old_summary_defaults() {
    let without = parse_nyxia_frame(
        1,
        "[nyxia-frame] frame=5 ms=260.0 thread: guest_cpu=10.0 unexplained=250.0 | other_threads: | diagnostics_ms=0.0 submits=2 lists_created=1 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0",
    )
    .expect("frame without va table counts");
    assert_eq!(without.va_table_builds, 0);
    assert_eq!(without.va_table_repeat_gen_builds, 0);

    let with_counts = parse_nyxia_frame(
        2,
        "[nyxia-frame] frame=6 ms=290.0 thread: guest_cpu=10.0 unexplained=280.0 | other_threads: | diagnostics_ms=0.0 submits=4 lists_created=2 lists_rebegun=1 shadow_mb_hashed=0 va_table_builds=7 va_table_repeat_gen_builds=5 hard_faults=0",
    )
    .expect("frame with va table counts");
    assert_eq!(with_counts.va_table_builds, 7);
    assert_eq!(with_counts.va_table_repeat_gen_builds, 5);

    let old_summary: nyxia_mcp::summary::RunSummary = serde_json::from_value(json!({
        "frame_cost": {
            "snapshot": "final",
            "limit_ms": 250,
            "frames": 10,
            "slow_frames": 1,
            "worst": [{
                "frame": 5,
                "ms": 260.0
            }]
        }
    }))
    .expect("old summary parses");
    let fc = old_summary.frame_cost.expect("frame_cost");
    assert_eq!(fc.va_table_builds, 0);
    assert_eq!(fc.va_table_repeat_gen_builds, 0);
    assert_eq!(fc.worst[0].va_table_builds, 0);
    assert_eq!(fc.worst[0].va_table_repeat_gen_builds, 0);
}

#[test]
fn log_parsers_reject_non_finite_floats() {
    assert!(
        parse_nyxia_frame(
            1,
            "[nyxia-frame] frame=1 ms=NaN thread: guest_cpu=10.0 | other_threads: | submits=1"
        )
        .is_none()
    );
    assert!(
        parse_nyxia_frame(
            2,
            "[nyxia-frame] frame=2 ms=inf thread: guest_cpu=10.0 | other_threads: | submits=1"
        )
        .is_none()
    );

    let sf = parse_nyxia_frame(
        3,
        "[nyxia-frame] frame=3 ms=200.0 thread: guest_cpu=NaN submit=inf unexplained=10.0 | other_threads: bg=NaN | gpu_waits_by_caller: wait=inf | diagnostics_ms=NaN shadow_mb_hashed=inf desc_scan_ms=NaN upload_staged_mb=inf submits=1",
    )
    .expect("finite ms frame parses with non-finite subfields ignored");
    assert_eq!(sf.ms, 200.0);
    assert_eq!(sf.guest_cpu_ms, 0.0);
    assert_eq!(sf.unexplained_ms, 10.0);
    assert!(sf.thread_ms.is_empty());
    assert!(sf.other_threads_ms.is_empty());
    assert!(sf.gpu_waits_ms.is_empty());
    assert_eq!(sf.diagnostics_ms, 0.0);
    assert_eq!(sf.shadow_mb_hashed, 0.0);
    assert!(sf.desc_scan_ms.is_none());
    assert!(sf.upload_staged_mb.is_none());

    let gpu = parse_nyxia_frame_gpu(
        "[nyxia-frame-gpu] frame=3 submits=2 direct=NaN compute=inf copy=-inf other=1.5 busy_ms=NaN idle_ms=inf covered_ms=2.0",
    )
    .expect("frame-gpu parses with non-finite fields ignored");
    assert_eq!(gpu.direct_ms, 0.0);
    assert_eq!(gpu.compute_ms, 0.0);
    assert_eq!(gpu.copy_ms, 0.0);
    assert_eq!(gpu.other_ms, 1.5);
    assert_eq!(gpu.busy_ms, 0.0);
    assert_eq!(gpu.idle_ms, 0.0);
    assert_eq!(gpu.covered_ms, 2.0);

    let mp = parse_nyxia_mem(
        "[nyxia-mem] t_ms=1000 commit_mb=NaN ram_mb=inf sys_available_mb=NaN commit_available_mb=inf vram_mb=-inf vram_budget_mb=NaN gpu_allocated_mb=inf unexplained_mb=NaN",
    )
    .expect("mem line keeps t_ms while dropping non-finite metrics");
    assert_eq!(mp.t_ms, 1000);
    assert!(mp.commit_mb.is_none());
    assert!(mp.ram_mb.is_none());
    assert!(mp.avail_ram_mb.is_none());
    assert!(mp.commit_free_mb.is_none());
    assert!(mp.vram_mb.is_none());
    assert!(mp.vram_budget_mb.is_none());
    assert!(mp.gpu_allocated_mb.is_none());
    assert!(mp.unexplained_mb.is_none());

    // End-to-end `frames` with ms_desc must not let a NaN frame sort ahead of real frames.
    let tmp = TempDir::new("non_finite_frames");
    let run_dir = tmp.path().join("nan_run");
    fs::create_dir_all(&run_dir).unwrap();
    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-frame] frame=1 ms=NaN thread: guest_cpu=1.0 | other_threads: | submits=1\n\
         [nyxia-frame] frame=2 ms=300.0 thread: guest_cpu=20.0 | other_threads: | submits=2\n",
    )
    .unwrap();
    let mut server = init_server(tmp.path());
    let fr = call_tool(
        &mut server,
        1,
        "frames",
        json!({ "run": "nan_run", "sort": "ms_desc" }),
    );
    let list = fr["structuredContent"]["frames"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["frame"], 2);
    assert_eq!(list[0]["ms"], 300.0);
}

#[test]
fn mesh_draw_skips_are_not_double_or_triple_counted() {
    let tmp = TempDir::new("mesh_skip_dedup");
    let mesh_run = tmp.path().join("mesh_skips");
    let non_mesh_run = tmp.path().join("vertex_skips");
    let mixed_run = tmp.path().join("mixed_skips");
    fs::create_dir_all(&mesh_run).unwrap();
    fs::create_dir_all(&non_mesh_run).unwrap();
    fs::create_dir_all(&mixed_run).unwrap();

    let skip_log = "[nyxia-skip] summary rows=1 recorded=1000 unlisted=0\n\
         [nyxia-skip] row pipeline=aaaa stage=graphics reason=\"unavailable_pso\"\n\
         [nyxia-skip]   shader mesh=bbbb refusal=\"unsupported\"\n\
         [nyxia-skip]   recorded=1000 direct=1000 indirect=0 submitted=1000 first=[frame:1 submission:1 in-pass:1 op:1] last=[frame:20 submission:20 in-pass:1 op:1]\n";
    fs::write(mesh_run.join("stderr.log"), skip_log).unwrap();
    fs::write(
        mesh_run.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "gpu_milestones": {
                "unavailable_pso_draws_skipped": 1000,
                "mesh_draws_skipped": 1000
            },
            "direct_mesh_dispatch": {
                "recorded": 25,
                "zero_groups": 0,
                "skipped": 1000,
                "refused": 0
            }
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(non_mesh_run.join("stderr.log"), skip_log).unwrap();
    fs::write(
        non_mesh_run.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "gpu_milestones": {
                "unavailable_pso_draws_skipped": 1000
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Mesh skips exceeding per-reason draw skips alongside disjoint compute dispatch skips.
    fs::write(
        mixed_run.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "gpu_milestones": {
                "unavailable_pso_draws_skipped": 100,
                "mesh_draws_skipped": 150,
                "unavailable_pso_dispatches_skipped": 40
            },
            "direct_mesh_dispatch": {
                "recorded": 0,
                "zero_groups": 0,
                "skipped": 150,
                "refused": 0
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let sk = call_tool(&mut server, 1, "skips", json!({ "run": "mesh_skips" }));
    let sk_sc = &sk["structuredContent"];
    assert_eq!(sk_sc["total_recorded"], 1000);
    assert_eq!(sk_sc["explained_in_log"], 1000);
    assert_eq!(sk_sc["unexplained_in_log"], 0);
    assert_eq!(sk_sc["summary_counters"]["summary_milestone_skips"], 1000);

    let ov = call_tool(&mut server, 2, "overview", json!({ "run": "mesh_skips" }));
    let ov_sk = &ov["structuredContent"]["skips"];
    assert_eq!(ov_sk["total_recorded"], 1000);
    assert_eq!(ov_sk["explained_in_log"], 1000);
    assert_eq!(ov_sk["unexplained_in_log"], 0);
    assert_eq!(ov_sk["summary_milestone_skips"], 1000);

    // Comparing 1000 mesh skips against 1000 non-mesh skips must not fabricate a diff.
    let cmp = call_tool(
        &mut server,
        3,
        "compare",
        json!({ "run_a": "mesh_skips", "run_b": "vertex_skips" }),
    );
    let diffs = cmp["structuredContent"]["differences"].as_array().unwrap();
    assert!(
        !diffs.iter().any(|d| d["metric"] == "total_recorded"),
        "equivalent skip totals must not differ in compare: {diffs:?}"
    );

    let mixed_sk = call_tool(&mut server, 4, "skips", json!({ "run": "mixed_skips" }));
    assert_eq!(mixed_sk["structuredContent"]["total_recorded"], 190);
    assert_eq!(
        mixed_sk["structuredContent"]["summary_counters"]["summary_milestone_skips"],
        190
    );
}

#[test]
fn recovered_hang_watchdog_does_not_override_verdict_and_is_listed_as_remark() {
    let tmp = TempDir::new("recovered_watchdog");

    // 1. Still running after recovering from a worker-thread hang watchdog.
    let d_running = tmp.path().join("wd_running");
    fs::create_dir_all(&d_running).unwrap();
    fs::write(
        d_running.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=32000\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=26500\n\
         [nyxia-kernel] worker_fault_recovery t_ms=32001 tid=4 code=0x80000003 rva=0x9000\n",
    )
    .unwrap();
    fs::write(
        d_running.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "RUNNING",
            "elapsed_ms": 60000,
            "frames_presented": 150,
            "frame_cost": { "snapshot": "periodic", "frames": 150, "slow_frames": 0 }
        }))
        .unwrap(),
    )
    .unwrap();

    // 2. Closed by the user after recovering from a worker-thread hang watchdog.
    let d_user = tmp.path().join("wd_user_close");
    fs::create_dir_all(&d_user).unwrap();
    fs::write(
        d_user.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=34000\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=28000\n\
         [nyxia-kernel] worker_fault_recovery t_ms=34001 tid=4 code=0x80000003 rva=0x9000\n\
         [nyxia-app] session stop reason=window_close elapsed_ms=95000\n",
    )
    .unwrap();
    fs::write(
        d_user.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "elapsed_ms": 95000,
            "frames_presented": 400
        }))
        .unwrap(),
    )
    .unwrap();

    // 3. Stopped by the launcher's time limit after recovering from a guest-SEH-handled watchdog.
    let d_timeout = tmp.path().join("wd_timeout");
    fs::create_dir_all(&d_timeout).unwrap();
    fs::write(
        d_timeout.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=31000\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=26000\n\
         [nyxia-app] session stop reason=timeout elapsed_ms=120000\n",
    )
    .unwrap();
    fs::write(
        d_timeout.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "TIMEOUT",
            "elapsed_ms": 120000,
            "frames_presented": 300
        }))
        .unwrap(),
    )
    .unwrap();

    // 4. Later ended by a different fatal main-thread guest fault after recovering from a watchdog.
    let d_fault = tmp.path().join("wd_then_guest_fault");
    fs::create_dir_all(&d_fault).unwrap();
    fs::write(
        d_fault.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=35000\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=30100\n\
         [nyxia-kernel] worker_fault_recovery t_ms=35001 tid=4 code=0x80000003 rva=0x9000\n\
         [nyxia-frame] frame=80 ms=31000.0 thread: guest_cpu=50.0 unexplained=30950.0 | other_threads: | diagnostics_ms=0.0 submits=2 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n\
         [nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=1001 t_ms=88000 av=read fault_addr=0x0000000000000008\n\
         [nyxia-veh]   context tid=1001 guest_thread=1 ms_since_present=16\n\
         [nyxia-launch] Guest faulted (exception=0xC0000005 [EXCEPTION_ACCESS_VIOLATION], rva=0x4400)\n",
    )
    .unwrap();
    fs::write(
        d_fault.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "FAULTED",
            "elapsed_ms": 88000,
            "frames_presented": 220
        }))
        .unwrap(),
    )
    .unwrap();

    // 5. Later ended by a graphics fault after recovering from a watchdog.
    let d_gpu = tmp.path().join("wd_then_graphics_fault");
    fs::create_dir_all(&d_gpu).unwrap();
    fs::write(
        d_gpu.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=33000\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=27000\n\
         [nyxia-kernel] worker_fault_recovery t_ms=33001 tid=4 code=0x80000003 rva=0x9000\n\
         [vk-fault] site=submit res=VK_ERROR_DEVICE_LOST desc=\"GPU page fault detected\"\n",
    )
    .unwrap();

    // 6. Fatal watchdog that actually ended the run must remain guest_watchdog with no recovered remark.
    let d_fatal_wd = tmp.path().join("wd_fatal");
    fs::create_dir_all(&d_fatal_wd).unwrap();
    fs::write(
        d_fatal_wd.join("stderr.log"),
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=34200\n\
         [nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=30140\n\
         [nyxia-launch] Guest faulted (exception=0x80000003 [EXCEPTION_BREAKPOINT], rva=0x9000)\n",
    )
    .unwrap();
    fs::write(
        d_fatal_wd.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "FAULTED",
            "elapsed_ms": 34200
        }))
        .unwrap(),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    // 1. Still running + recovered watchdog remark + runs state == "running".
    let v_run = call_tool(&mut server, 1, "verdict", json!({ "run": "wd_running" }));
    assert_eq!(v_run["structuredContent"]["verdict"], "still_running");
    let run_remarks = v_run["structuredContent"]["remarks"].as_array().unwrap();
    assert_eq!(run_remarks.len(), 1);
    assert_eq!(run_remarks[0]["t_ms"], 32000);
    assert_eq!(run_remarks[0]["ms_since_present"], 26500);
    assert_eq!(run_remarks[0]["recovered_by_worker_fault_recovery"], true);
    let v_run_text = v_run["content"][0]["text"].as_str().unwrap();
    assert!(v_run_text.contains("Remarks:") && v_run_text.contains("t_ms=32000"));

    let runs = call_tool(&mut server, 2, "runs", json!({ "state": "running" }));
    let running_list = runs["structuredContent"]["runs"].as_array().unwrap();
    assert_eq!(running_list.len(), 1);
    assert_eq!(running_list[0]["run"], "wd_running");
    assert_eq!(running_list[0]["state"], "running");

    let ov_run = call_tool(&mut server, 3, "overview", json!({ "run": "wd_running" }));
    assert_eq!(ov_run["structuredContent"]["verdict"], "still_running");
    assert_eq!(
        ov_run["structuredContent"]["verdict_remarks"][0]["t_ms"],
        32000
    );
    assert!(
        ov_run["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Remark:")
    );

    // 2. Closed by the user.
    let v_user = call_tool(&mut server, 4, "verdict", json!({ "run": "wd_user_close" }));
    assert_eq!(v_user["structuredContent"]["verdict"], "asked_to_close");
    assert_eq!(v_user["structuredContent"]["detail"], "window_close");
    assert!(
        v_user["structuredContent"]["reason"]
            .as_str()
            .unwrap()
            .contains("closed by the user")
    );
    assert_eq!(v_user["structuredContent"]["remarks"][0]["t_ms"], 34000);
    assert_eq!(
        v_user["structuredContent"]["remarks"][0]["ms_since_present"],
        28000
    );

    // 3. Stopped by the launcher's time limit.
    let v_to = call_tool(&mut server, 5, "verdict", json!({ "run": "wd_timeout" }));
    assert_eq!(v_to["structuredContent"]["verdict"], "asked_to_close");
    assert_eq!(v_to["structuredContent"]["detail"], "timeout");
    assert!(
        v_to["structuredContent"]["reason"]
            .as_str()
            .unwrap()
            .contains("time limit")
    );
    assert_eq!(v_to["structuredContent"]["remarks"][0]["t_ms"], 31000);
    assert_eq!(
        v_to["structuredContent"]["remarks"][0]["recovered_by_worker_fault_recovery"],
        false
    );

    // 4. Later ended by a separate main-thread guest fault.
    let v_gf = call_tool(
        &mut server,
        6,
        "verdict",
        json!({ "run": "wd_then_guest_fault" }),
    );
    assert_eq!(
        v_gf["structuredContent"]["verdict"],
        "guest_fault_main_thread"
    );
    assert_eq!(v_gf["structuredContent"]["remarks"][0]["t_ms"], 35000);
    assert_eq!(
        v_gf["structuredContent"]["remarks"][0]["ms_since_present"],
        30100
    );

    // 5. Later ended by a graphics fault.
    let v_gpu = call_tool(
        &mut server,
        7,
        "verdict",
        json!({ "run": "wd_then_graphics_fault" }),
    );
    assert_eq!(v_gpu["structuredContent"]["verdict"], "graphics_fault");
    assert_eq!(v_gpu["structuredContent"]["remarks"][0]["t_ms"], 33000);
    assert_eq!(
        v_gpu["structuredContent"]["remarks"][0]["ms_since_present"],
        27000
    );

    // 6. Fatal watchdog stays guest_watchdog with no recovered remark.
    let v_fatal = call_tool(&mut server, 8, "verdict", json!({ "run": "wd_fatal" }));
    assert_eq!(v_fatal["structuredContent"]["verdict"], "guest_watchdog");
    assert!(v_fatal["structuredContent"].get("remarks").is_none());
}

#[test]
fn mem_csv_drops_cutoff_numeric_trailing_line() {
    let tmp = TempDir::new("mem_csv_cutoff_numeric");
    let run_dir = tmp.path().join("cutoff_num");
    fs::create_dir_all(&run_dir).unwrap();

    // Final line is cut off mid-number without a trailing `\n` (`214` bytes would falsely look like 0.0 MiB).
    fs::write(
        run_dir.join("mem.csv"),
        "t,private,ws,avail_ram,commit_free\n\
         0.0,1073741824,536870912,8589934592,10737418240\n\
         1.5,2147483648,1073741824,214",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let mem = call_tool(&mut server, 1, "memory", json!({ "run": "cutoff_num" }));
    let sc = &mem["structuredContent"];
    assert_eq!(sc["raw_samples"], 1);
    assert_eq!(sc["peaks"]["commit_mb"], 1024.0);
    assert_eq!(sc["peaks"]["min_avail_ram_mb"], 8192.0);
    assert_eq!(sc["peaks"]["min_commit_free_mb"], 10240.0);
    let mem_note = sc["note"].as_str().unwrap();
    assert!(
        mem_note.contains("skipped 1") && mem_note.contains("incomplete line"),
        "memory note must report dropped cut-off trailing row: {mem_note}"
    );

    let ov = call_tool(&mut server, 2, "overview", json!({ "run": "cutoff_num" }));
    let ov_sc = &ov["structuredContent"];
    assert_eq!(ov_sc["memory_peaks"]["min_avail_ram_mb"], 8192.0);
    assert_eq!(ov_sc["memory_peaks"]["min_commit_free_mb"], 10240.0);
    let ov_note = ov_sc["note"].as_str().unwrap();
    assert!(
        ov_note.contains("skipped 1") && ov_note.contains("incomplete line"),
        "overview note must report dropped cut-off trailing row: {ov_note}"
    );
}

#[test]
fn nyxia_mem_and_summary_ledger_populate_available_ram_and_commit_free() {
    let tmp = TempDir::new("mem_ledger_avail");
    let stderr_run = tmp.path().join("ledger_stderr");
    let summary_run = tmp.path().join("ledger_summary");
    fs::create_dir_all(&stderr_run).unwrap();
    fs::create_dir_all(&summary_run).unwrap();

    fs::write(
        stderr_run.join("stderr.log"),
        "[nyxia-mem] t_ms=1000 commit_mb=1200 ram_mb=800 sys_available_mb=6144 commit_available_mb=8192 vram_mb=500\n\
         [nyxia-mem] t_ms=2000 commit_mb=1800 ram_mb=1100 sys_available_mb=2048 commit_available_mb=3072 vram_mb=700\n",
    )
    .unwrap();

    fs::write(
        summary_run.join("summary.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "status": "EXITED",
            "memory_ledger": {
                "samples": 10,
                "peak_private": {
                    "t_ms": 5000,
                    "values": {
                        "private_bytes": 2147483648u64,
                        "ws_bytes": 1073741824u64,
                        "sys_available_bytes": 3221225472u64,
                        "commit_available_bytes": 4294967296u64
                    }
                },
                "final_sample": {
                    "t_ms": 9000,
                    "values": {
                        "private_bytes": 1610612736u64,
                        "ws_bytes": 805306368u64,
                        "sys_available_bytes": 5368709120u64,
                        "commit_available_bytes": 6442450944u64
                    }
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    // [nyxia-mem] stderr path (no mem.csv).
    let mem_log = call_tool(&mut server, 1, "memory", json!({ "run": "ledger_stderr" }));
    assert_eq!(mem_log["structuredContent"]["source_used"], "stderr.log");
    assert_eq!(
        mem_log["structuredContent"]["peaks"]["min_avail_ram_mb"],
        2048.0
    );
    assert_eq!(
        mem_log["structuredContent"]["peaks"]["min_commit_free_mb"],
        3072.0
    );
    assert_eq!(
        mem_log["structuredContent"]["series"][1]["avail_ram_mb"],
        2048.0
    );
    assert_eq!(
        mem_log["structuredContent"]["series"][1]["commit_free_mb"],
        3072.0
    );

    let ov_log = call_tool(
        &mut server,
        2,
        "overview",
        json!({ "run": "ledger_stderr" }),
    );
    assert_eq!(
        ov_log["structuredContent"]["memory_peaks"]["min_avail_ram_mb"],
        2048.0
    );
    assert_eq!(
        ov_log["structuredContent"]["memory_peaks"]["min_commit_free_mb"],
        3072.0
    );
    assert!(
        ov_log["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Lowest available RAM (MiB):")
    );

    // summary.json memory_ledger path (no mem.csv, no stderr.log).
    let mem_sum = call_tool(&mut server, 3, "memory", json!({ "run": "ledger_summary" }));
    assert_eq!(mem_sum["structuredContent"]["source_used"], "summary.json");
    assert_eq!(
        mem_sum["structuredContent"]["peaks"]["min_avail_ram_mb"],
        3072.0
    );
    assert_eq!(
        mem_sum["structuredContent"]["peaks"]["min_commit_free_mb"],
        4096.0
    );
    assert_eq!(
        mem_sum["structuredContent"]["series"][0]["avail_ram_mb"],
        3072.0
    );
    assert_eq!(
        mem_sum["structuredContent"]["series"][0]["commit_free_mb"],
        4096.0
    );

    let ov_sum = call_tool(
        &mut server,
        4,
        "overview",
        json!({ "run": "ledger_summary" }),
    );
    assert_eq!(
        ov_sum["structuredContent"]["memory_peaks"]["min_avail_ram_mb"],
        3072.0
    );
    assert_eq!(
        ov_sum["structuredContent"]["memory_peaks"]["min_commit_free_mb"],
        4096.0
    );
}

#[test]
fn skip_counts_replace_not_submitted_yet_when_later_submitted() {
    let tmp = TempDir::new("skip_not_submitted");
    let run_dir = tmp.path().join("skip_submit");
    fs::create_dir_all(&run_dir).unwrap();

    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-skip] summary rows=1 recorded=1 unlisted=0\n\
         [nyxia-skip] row pipeline=cccc stage=compute reason=\"unavailable_pso\"\n\
         [nyxia-skip]   shader compute=dddd refusal=\"unsupported\"\n\
         [nyxia-skip]   recorded=1 direct=1 indirect=0 submitted=0 first=[not submitted yet] last=[not submitted yet]\n\
         [nyxia-skip] summary rows=1 recorded=3 unlisted=0\n\
         [nyxia-skip] row pipeline=cccc stage=compute reason=\"unavailable_pso\"\n\
         [nyxia-skip]   shader compute=dddd refusal=\"unsupported\"\n\
         [nyxia-skip]   recorded=3 direct=3 indirect=0 submitted=2 first=[frame:10 submission:2 after-passes:0 op:3] last=[frame:12 submission:4 after-passes:0 op:7]\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let sk = call_tool(&mut server, 1, "skips", json!({ "run": "skip_submit" }));
    let row = &sk["structuredContent"]["rows"][0];
    assert_eq!(row["recorded"], 3);
    assert_eq!(row["submitted"], 2);
    assert_eq!(row["first"], "frame:10 submission:2 after-passes:0 op:3");
    assert_eq!(row["last"], "frame:12 submission:4 after-passes:0 op:7");
}

#[test]
fn tools_reject_unknown_arguments_matching_additional_properties_false() {
    let tmp = TempDir::new("unknown_args");
    let run_dir = tmp.path().join("r1");
    fs::create_dir_all(&run_dir).unwrap();
    fs::write(
        run_dir.join("stderr.log"),
        "[nyxia-frame] frame=15 ms=250.0 thread: guest_cpu=10.0 unexplained=240.0 | other_threads: | diagnostics_ms=0.0 submits=1 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n",
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let typo_frames = call_tool(
        &mut server,
        1,
        "frames",
        json!({ "run": "r1", "from": 10, "to": 20 }),
    );
    assert_eq!(typo_frames["isError"], true);
    let err_text = typo_frames["content"][0]["text"].as_str().unwrap();
    assert!(
        err_text.contains("from") && err_text.contains("to"),
        "error message must name unknown keys: {err_text}"
    );

    let bad_runs = call_tool(&mut server, 2, "runs", json!({ "bogus_key": true }));
    assert_eq!(bad_runs["isError"], true);
    assert!(
        bad_runs["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("bogus_key")
    );

    let null_extra = call_tool(
        &mut server,
        3,
        "verdict",
        json!({ "run": "r1", "extra": null }),
    );
    assert_eq!(null_extra["isError"], true);
    assert!(
        null_extra["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("extra")
    );

    let valid_frames = call_tool(
        &mut server,
        4,
        "frames",
        json!({ "run": "r1", "from_frame": 10, "to_frame": 20 }),
    );
    assert!(valid_frames.get("isError").is_none());
    assert_eq!(valid_frames["structuredContent"]["returned"], 1);
}

#[test]
fn verdict_decision_table_covers_all_rows_with_and_without_summary() {
    enum SummarySpec {
        None,
        Truncated,
        Json(Value),
    }

    struct VerdictCase {
        name: &'static str,
        stderr: String,
        summary: SummarySpec,
        want_verdict: &'static str,
        want_remark_t_ms: &'static [u64],
    }

    const MEM_LINE: &str = "[nyxia-mem] t_ms=4000 commit_mb=1200 ram_mb=800 vram_mb=512\n";
    const FRAME_LINE: &str = "[nyxia-frame] frame=40 ms=280.0 thread: guest_cpu=20.0 unexplained=260.0 | other_threads: | diagnostics_ms=0.0 submits=2 lists_created=0 lists_rebegun=0 shadow_mb_hashed=0 hard_faults=0\n";
    const VK_FAULT: &str =
        "[vk-fault] site=submit res=VK_ERROR_DEVICE_LOST desc=\"GPU page fault\"\n";
    const VK_FAULT_INFO: &str = "[vk-fault] site=submit: VK_EXT_device_fault not enabled\n";
    const QUEUE_DL: &str = "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=0, priority=0, flags=0x0, node_mask=0x1}, command_lists=1, segments=1, error=DeviceLost (device lost)\n";
    const SESSION_CLOSED: &str = "[nyxia-d3d12] session_host closed: call refused call=submit refused=1 (the session was already shut down; this DeviceLost comes from the session wrapper, not from the GPU)\n";
    const STOP_CLOSE: &str = "[nyxia-app] session stop reason=window_close elapsed_ms=95000\n";
    const CLEAN_EXIT: &str = "Guest returned exit code 0\n";

    const WD1: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3005 t_ms=32000\n",
        "[nyxia-veh]   context tid=3005 guest_thread=4 ms_since_present=26500\n",
    );
    const WORKER_AT_ONCE: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=3007 t_ms=32005 av=read fault_addr=0x0000000000000008\n",
        "[nyxia-veh]   context tid=3007 guest_thread=6 ms_since_present=100\n",
    );
    const WD_AT_ONCE: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=3008 t_ms=32005 av=read fault_addr=0x0000000000000008\n",
        "[nyxia-veh]   context tid=3008 guest_thread=7 ms_since_present=26505\n",
    );
    const WD_AT_ONCE_REC: &str =
        "[nyxia-kernel] worker_fault_recovery t_ms=32006 tid=7 code=0xC0000005 rva=0x4400\n";
    fn stack_dump() -> String {
        (0..30u32)
            .map(|i| format!("  stack[+0x{:x}] 0x0000000000000000\n", i * 8))
            .collect()
    }
    const WD1_REC: &str =
        "[nyxia-kernel] worker_fault_recovery t_ms=32001 tid=4 code=0x80000003 rva=0x9000\n";
    const WD2: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=3006 t_ms=70000\n",
        "[nyxia-veh]   context tid=3006 guest_thread=5 ms_since_present=30100\n",
    );
    const WD2_REC: &str =
        "[nyxia-kernel] worker_fault_recovery t_ms=70001 tid=5 code=0x80000003 rva=0x9000\n";

    const AV_MAIN: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=1001 t_ms=50000 av=read fault_addr=0x0000000000000008\n",
        "[nyxia-veh]   context tid=1001 guest_thread=1 ms_since_present=16\n",
    );
    const GUEST_FAULT_AV: &str = "[nyxia-launch] Guest faulted (exception=0xC0000005 [EXCEPTION_ACCESS_VIOLATION], rva=0x4400)\n";
    const GUEST_FAULT_BP: &str =
        "[nyxia-launch] Guest faulted (exception=0x80000003 [EXCEPTION_BREAKPOINT], rva=0x9000)\n";
    const PROBE_FAULT_BP: &str =
        "Error: guest faulted during boot-probe entry (exception=0x80000003)\n";

    const BP_LATER_DIFF_RVA: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140001234 base=0x0000000140000000 rva=0x1234 tid=1001 t_ms=62000\n",
        "[nyxia-veh]   context tid=1001 guest_thread=1 ms_since_present=16\n",
    );
    const BP_LATER_SAME_RVA: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_BREAKPOINT (0x80000003) rip=0x0000000140009000 base=0x0000000140000000 rva=0x9000 tid=1001 t_ms=62000\n",
        "[nyxia-veh]   context tid=1001 guest_thread=1 ms_since_present=16\n",
    );

    const WORKER_VEH: &str = concat!(
        "[nyxia-veh] guest fault EXCEPTION_ILLEGAL_INSTRUCTION (0xC000001D) rip=0x0000000140002200 base=0x0000000140000000 rva=0x2200 tid=2044 t_ms=45000\n",
        "[nyxia-veh]   context tid=2044 guest_thread=9 ms_since_present=33\n",
    );
    const WORKER_REC: &str =
        "[nyxia-kernel] worker_fault_recovery t_ms=45001 tid=2044 code=0xC000001D rva=0x2200\n";
    const WORKER_SUMMARY_1: &str = "Worker Faults Recovered: count=1 first_tid=4 exception=0x80000003 [EXCEPTION_BREAKPOINT] rva=0x9000\n";
    const WORKER_SUMMARY_2: &str = "Worker Faults Recovered: count=2 first_tid=4 exception=0x80000003 [EXCEPTION_BREAKPOINT] rva=0x9000\n";

    let sum_running = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "RUNNING",
            "elapsed_ms": 60000,
            "frames_presented": 120,
            "frame_cost": { "snapshot": "periodic", "frames": 120, "slow_frames": 0 }
        }))
    };
    let sum_periodic_no_status = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "elapsed_ms": 60000,
            "frames_presented": 120,
            "frame_cost": { "snapshot": "periodic", "frames": 120, "slow_frames": 0 }
        }))
    };
    let sum_exited = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "EXITED",
            "elapsed_ms": 95000,
            "frames_presented": 300
        }))
    };
    let sum_timeout = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "TIMEOUT",
            "elapsed_ms": 120000,
            "frames_presented": 250
        }))
    };
    let sum_faulted = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "FAULTED",
            "elapsed_ms": 70000,
            "frames_presented": 150
        }))
    };
    let sum_error = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "ERROR",
            "elapsed_ms": 70000
        }))
    };
    let sum_gpu_dl = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "ERROR",
            "gpu_milestones": { "device_lost_submissions": 2 }
        }))
    };
    let sum_faulted_with_gpu_dl = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "FAULTED",
            "gpu_milestones": { "device_lost_submissions": 2 }
        }))
    };
    let sum_exited_with_psb_fault = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "EXITED",
            "elapsed_ms": 95000,
            "frames_presented": 300,
            "gpu_milestones": { "diag_psb_uma_gpu_faults": 1 }
        }))
    };
    let sum_faulted_with_psb_fault = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "FAULTED",
            "elapsed_ms": 70000,
            "frames_presented": 150,
            "gpu_milestones": { "diag_psb_uma_gpu_faults": 1 }
        }))
    };
    let sum_gpu_fault_snapshot_with_psb_fault = || {
        SummarySpec::Json(json!({
            "schema_version": 1,
            "status": "EXITED",
            "elapsed_ms": 95000,
            "frames_presented": 100,
            "gpu_milestones": { "diag_psb_uma_gpu_faults": 1 },
            "frame_cost": { "snapshot": "gpu_fault", "frames": 100, "slow_frames": 0 }
        }))
    };

    let cases = vec![
        // --- Row 1: Graphics fault ---
        VerdictCase {
            name: "r1_vk_fault_no_summary",
            stderr: VK_FAULT.to_owned(),
            summary: SummarySpec::None,
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r1_vk_fault_with_summary_and_wd_before_and_after",
            stderr: format!("{WD1}{VK_FAULT}{WD2}"),
            summary: sum_exited(),
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r1_info_vk_dl_after_worker_veh_no_summary",
            stderr: format!("{WORKER_VEH}{WORKER_REC}{VK_FAULT_INFO}{QUEUE_DL}"),
            summary: SummarySpec::None,
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r1_info_vk_dl_after_wd_veh_with_summary",
            stderr: format!("{WD1}{WD1_REC}{VK_FAULT_INFO}{QUEUE_DL}"),
            summary: sum_exited(),
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r1_info_vk_dl_after_seh_veh_no_summary",
            stderr: format!("{AV_MAIN}{VK_FAULT_INFO}{QUEUE_DL}"),
            summary: SummarySpec::None,
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r1_summary_gpu_fault_with_wd",
            stderr: WD1.to_owned(),
            summary: sum_gpu_dl(),
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r1_summary_gpu_fault_snapshot_survives_closed_session",
            stderr: format!("{STOP_CLOSE}{SESSION_CLOSED}{QUEUE_DL}"),
            summary: sum_gpu_fault_snapshot_with_psb_fault(),
            want_verdict: "graphics_fault",
            want_remark_t_ms: &[],
        },
        // --- Row 2: Still running ---
        VerdictCase {
            name: "r2_running_clean",
            stderr: MEM_LINE.to_owned(),
            summary: sum_running(),
            want_verdict: "still_running",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r2_running_periodic_no_status_with_unrecovered_wd",
            stderr: WD1.to_owned(),
            summary: sum_periodic_no_status(),
            want_verdict: "still_running",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r2_running_with_worker_and_recovered_wd",
            stderr: format!("{WD1}{WD1_REC}{WORKER_VEH}{WORKER_REC}"),
            summary: sum_running(),
            want_verdict: "still_running",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r2_running_with_recovered_wd_and_worker_summary_count_1",
            stderr: format!("{WD1}{WD1_REC}{WORKER_SUMMARY_1}"),
            summary: sum_running(),
            want_verdict: "still_running",
            want_remark_t_ms: &[32_000],
        },
        // --- Row 3: Asked to close (stop line) ---
        VerdictCase {
            name: "r3_stop_line_no_summary",
            stderr: STOP_CLOSE.to_owned(),
            summary: SummarySpec::None,
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r3_stop_line_with_unrecovered_wd_beats_stale_running",
            stderr: format!("{WD1}{STOP_CLOSE}"),
            summary: sum_running(),
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r3_stop_line_before_post_stop_info_vk_dl_no_summary",
            stderr: format!("{STOP_CLOSE}{VK_FAULT_INFO}{QUEUE_DL}"),
            summary: SummarySpec::None,
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r3_stop_line_closed_session_blocks_summary_psb_gpu_fault",
            stderr: format!("{STOP_CLOSE}{SESSION_CLOSED}{QUEUE_DL}"),
            summary: sum_exited_with_psb_fault(),
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r3_stop_line_with_recovered_wd_and_worker_summary_count_1",
            stderr: format!("{WD1}{WD1_REC}{WORKER_SUMMARY_1}{STOP_CLOSE}"),
            summary: sum_exited(),
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r3_clean_exit_line_with_worker_and_exited_summary",
            stderr: format!("{WORKER_VEH}{WORKER_REC}{CLEAN_EXIT}"),
            summary: sum_exited(),
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[],
        },
        // --- Row 4: Asked to close (clean summary, no stop line) ---
        VerdictCase {
            name: "r4_clean_summary_timeout_no_stop_line",
            stderr: MEM_LINE.to_owned(),
            summary: sum_timeout(),
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r4_clean_summary_exited_with_unrecovered_wd_no_frames",
            stderr: WD1.to_owned(),
            summary: sum_exited(),
            want_verdict: "asked_to_close",
            want_remark_t_ms: &[32_000],
        },
        // --- Row 5: Unrecovered guest watchdog (single unified rule) ---
        VerdictCase {
            name: "r5_main_fault_matching_wd_no_summary",
            stderr: format!("{WD1}{GUEST_FAULT_BP}{QUEUE_DL}"),
            summary: SummarySpec::None,
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r5_main_fault_matching_wd_with_earlier_wd_and_faulted_summary",
            stderr: format!("{WD1}{WD1_REC}{WD2}{GUEST_FAULT_BP}{STOP_CLOSE}"),
            summary: sum_faulted(),
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r5_main_fault_matching_wd_beats_stale_running",
            stderr: format!("{WD1}{GUEST_FAULT_BP}"),
            summary: sum_running(),
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r5_main_fault_matching_wd_not_superseded_by_post_gf_fault",
            stderr: format!("{WD1}{GUEST_FAULT_BP}{BP_LATER_DIFF_RVA}"),
            summary: SummarySpec::None,
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        // Another thread faults five milliseconds later, below the long dump of the first.
        VerdictCase {
            name: "r5_worker_fault_right_after_wd_below_its_dump",
            stderr: format!("{WD1}{}{WORKER_AT_ONCE}{GUEST_FAULT_BP}", stack_dump()),
            summary: SummarySpec::None,
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r5_recovered_wd_right_after_wd_below_its_dump",
            stderr: format!(
                "{WD1}{}{WD_AT_ONCE}{WD_AT_ONCE_REC}{GUEST_FAULT_BP}",
                stack_dump()
            ),
            summary: SummarySpec::None,
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r5_summary_faulted_unrecovered_wd_no_frames",
            stderr: WD1.to_owned(),
            summary: sum_faulted(),
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r5_no_summary_unrecovered_wd_no_frames",
            stderr: WD1.to_owned(),
            summary: SummarySpec::None,
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r5_error_summary_unrecovered_wd_no_frames",
            stderr: WD1.to_owned(),
            summary: sum_error(),
            want_verdict: "guest_watchdog",
            want_remark_t_ms: &[],
        },
        // --- Row 6: Main-thread guest fault (`Guest faulted` line) ---
        VerdictCase {
            name: "r6_main_fault_no_wd_no_summary",
            stderr: format!("{AV_MAIN}{GUEST_FAULT_AV}{SESSION_CLOSED}{QUEUE_DL}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r6_main_fault_blocks_summary_gpu_dl",
            stderr: format!("{AV_MAIN}{GUEST_FAULT_AV}"),
            summary: sum_faulted_with_gpu_dl(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r6_main_fault_after_recovered_wd_no_summary",
            stderr: format!("{WD1}{WD1_REC}{GUEST_FAULT_BP}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r6_main_fault_after_unrecovered_wd_with_frames_and_summary",
            stderr: format!("{WD1}{FRAME_LINE}{GUEST_FAULT_BP}"),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r6_main_fault_mismatched_wd_no_summary",
            stderr: format!("{WD1}{AV_MAIN}{GUEST_FAULT_AV}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r6_main_fault_with_wd_logged_after_guest_fault",
            stderr: format!("{AV_MAIN}{GUEST_FAULT_AV}{WD2}"),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r6_main_fault_probe_no_rva_after_superseded_seh_wd",
            stderr: format!("{WD1}{BP_LATER_DIFF_RVA}{PROBE_FAULT_BP}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r6_main_fault_same_rva_after_superseded_seh_wd",
            stderr: format!("{WD1}{BP_LATER_SAME_RVA}{GUEST_FAULT_BP}"),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r6_main_fault_after_wd_superseded_by_later_recovered_wd",
            stderr: format!("{WD1}{WD2}{WD2_REC}{GUEST_FAULT_BP}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000, 70_000],
        },
        // --- Row 7: Main-thread guest fault (`summary.json` `FAULTED`, no `Guest faulted`) ---
        VerdictCase {
            name: "r7_summary_faulted_no_wd",
            stderr: AV_MAIN.to_owned(),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r7_summary_faulted_closed_session_blocks_summary_psb_gpu_fault",
            stderr: format!("{SESSION_CLOSED}{QUEUE_DL}"),
            summary: sum_faulted_with_psb_fault(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r7_summary_faulted_closed_session_blocks_summary_gpu_dl",
            stderr: format!("{SESSION_CLOSED}{QUEUE_DL}"),
            summary: sum_faulted_with_gpu_dl(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r7_summary_faulted_recovered_wd_no_frames",
            stderr: format!("{WD1}{WD1_REC}"),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r7_summary_faulted_unrecovered_wd_with_frames",
            stderr: format!("{WD1}{FRAME_LINE}"),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r7_summary_faulted_wd_superseded_by_later_fault",
            stderr: format!("{WD1}{AV_MAIN}"),
            summary: sum_faulted(),
            want_verdict: "guest_fault_main_thread",
            want_remark_t_ms: &[32_000],
        },
        // --- Row 8: Guest fault on another (worker) thread ---
        VerdictCase {
            name: "r8_worker_fault_no_summary",
            stderr: format!("{WORKER_VEH}{WORKER_REC}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r8_worker_fault_with_error_summary",
            stderr: format!("{WORKER_VEH}{WORKER_REC}"),
            summary: sum_error(),
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r8_recovered_wd_then_worker_fault_no_summary",
            stderr: format!("{WD1}{WD1_REC}{WORKER_VEH}{WORKER_REC}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r8_recovered_wd_then_worker_fault_truncated_summary",
            stderr: format!("{WD1}{WD1_REC}{WORKER_VEH}{WORKER_REC}"),
            summary: SummarySpec::Truncated,
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r8_unrecovered_wd_with_frames_then_worker_fault_no_summary",
            stderr: format!("{WD1}{FRAME_LINE}{WORKER_VEH}{WORKER_REC}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r8_worker_summary_only_count_1_no_summary",
            stderr: WORKER_SUMMARY_1.to_owned(),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r8_recovered_wd_and_worker_summary_count_2_no_summary",
            stderr: format!("{WD1}{WD1_REC}{WORKER_SUMMARY_2}"),
            summary: SummarySpec::None,
            want_verdict: "guest_fault_other_thread",
            want_remark_t_ms: &[32_000],
        },
        // --- Row 9: Unknown ---
        VerdictCase {
            name: "r9_empty_no_summary",
            stderr: String::new(),
            summary: SummarySpec::None,
            want_verdict: "unknown",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r9_error_summary_only",
            stderr: String::new(),
            summary: sum_error(),
            want_verdict: "unknown",
            want_remark_t_ms: &[],
        },
        VerdictCase {
            name: "r9_recovered_wd_only_no_summary",
            stderr: format!("{WD1}{WD1_REC}"),
            summary: SummarySpec::None,
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r9_recovered_wd_and_worker_summary_count_1_no_summary",
            stderr: format!("{WD1}{WD1_REC}{WORKER_SUMMARY_1}"),
            summary: SummarySpec::None,
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r9_recovered_wd_only_truncated_summary",
            stderr: format!("{WD1}{WD1_REC}"),
            summary: SummarySpec::Truncated,
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r9_unrecovered_wd_with_frames_no_summary",
            stderr: format!("{WD1}{FRAME_LINE}"),
            summary: SummarySpec::None,
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r9_unrecovered_wd_with_frames_error_summary",
            stderr: format!("{WD1}{FRAME_LINE}"),
            summary: sum_error(),
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r9_unrecovered_wd_superseded_by_later_fault_no_summary",
            stderr: format!("{WD1}{AV_MAIN}"),
            summary: SummarySpec::None,
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000],
        },
        VerdictCase {
            name: "r9_unrecovered_wd_superseded_by_later_recovered_wd_no_summary",
            stderr: format!("{WD1}{WD2}{WD2_REC}"),
            summary: SummarySpec::None,
            want_verdict: "unknown",
            want_remark_t_ms: &[32_000, 70_000],
        },
    ];

    let tmp = TempDir::new("verdict_table");
    for case in &cases {
        let dir = tmp.path().join(case.name);
        fs::create_dir_all(&dir).unwrap();
        if !case.stderr.is_empty() {
            fs::write(dir.join("stderr.log"), &case.stderr).unwrap();
        }
        match &case.summary {
            SummarySpec::None => {}
            SummarySpec::Truncated => {
                fs::write(
                    dir.join("summary.json"),
                    "{\"schema_version\": 1, \"status\":",
                )
                .unwrap();
            }
            SummarySpec::Json(val) => {
                fs::write(
                    dir.join("summary.json"),
                    serde_json::to_string(val).unwrap(),
                )
                .unwrap();
            }
        }
    }

    let mut server = init_server(tmp.path());
    for (idx, case) in cases.iter().enumerate() {
        let res = call_tool(
            &mut server,
            (idx + 1) as u64,
            "verdict",
            json!({ "run": case.name }),
        );
        assert_eq!(
            res["structuredContent"]["verdict"], case.want_verdict,
            "case '{}' wrong verdict: {res}",
            case.name
        );
        let got_remark_t_ms: Vec<u64> = res["structuredContent"]
            .get("remarks")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|item| item["t_ms"].as_u64().expect("remark t_ms"))
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(
            got_remark_t_ms, case.want_remark_t_ms,
            "case '{}' wrong remarks: {res}",
            case.name
        );
        if case.want_remark_t_ms.is_empty() {
            assert!(
                res["structuredContent"].get("remarks").is_none(),
                "case '{}' should omit empty remarks: {res}",
                case.name
            );
        }
        match case.name {
            "r1_summary_gpu_fault_snapshot_survives_closed_session" => {
                assert_eq!(res["structuredContent"]["detail"], "gpu_fault");
            }
            "r2_running_with_recovered_wd_and_worker_summary_count_1" => {
                assert_eq!(res["structuredContent"]["detail"], "periodic_summary");
                assert!(
                    !res["structuredContent"]["reason"]
                        .as_str()
                        .unwrap()
                        .contains("worker-thread fault"),
                    "matched watchdog summary must not append worker-recovery note: {res}"
                );
            }
            "r3_stop_line_with_recovered_wd_and_worker_summary_count_1" => {
                assert!(
                    !res["structuredContent"]["reason"]
                        .as_str()
                        .unwrap()
                        .contains("worker-thread fault"),
                    "matched watchdog summary must not append worker-recovery note: {res}"
                );
            }
            "r8_worker_summary_only_count_1_no_summary"
            | "r8_recovered_wd_and_worker_summary_count_2_no_summary" => {
                let evidence = res["structuredContent"]["evidence"].as_array().unwrap();
                assert!(
                    evidence
                        .iter()
                        .any(|ev| ev["role"] == "worker_fault_recovery"),
                    "case '{}' must include Worker Faults Recovered line in evidence: {res}",
                    case.name
                );
            }
            "r9_recovered_wd_and_worker_summary_count_1_no_summary" => {
                assert!(
                    res["structuredContent"]["evidence"]
                        .as_array()
                        .unwrap()
                        .is_empty(),
                    "matched watchdog summary must not remain as ambiguous evidence: {res}"
                );
            }
            _ => {}
        }
    }
}

#[test]
fn faults_nearby_memory_notes_keeps_closest_and_honors_zero_window() {
    let tmp = TempDir::new("faults_mem_window");
    let burst_dir = tmp.path().join("burst_run");
    let fallback_dir = tmp.path().join("fallback_run");
    fs::create_dir_all(&burst_dir).unwrap();
    fs::create_dir_all(&fallback_dir).unwrap();

    // Lines 1..=10: 10 distant [nyxia-xmem] warnings 4.8 s before the fault (inside ±5 s).
    // Lines 11..=110: filler lines so the burst sits outside the 50-line window.
    // Lines 111..=112 and 115..=116: [nyxia-mem] samples right next to the fault at L113.
    let mut log = String::new();
    for i in 1..=10u64 {
        log.push_str(&format!(
            "[nyxia-xmem] warn t_ms=5200 op=XMemMapPhysicalPages reason=burst_{i} va=0x100000 pages=1 size=0x10000\n"
        ));
    }
    for i in 1..=100u64 {
        log.push_str(&format!("[nyxia-app] heartbeat step={i}\n"));
    }
    log.push_str("[nyxia-mem] t_ms=9900 commit_mb=1200 ram_mb=700 vram_mb=400\n");
    log.push_str("[nyxia-mem] t_ms=9950 commit_mb=1250 ram_mb=720 vram_mb=410\n");
    log.push_str("[nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=4100 t_ms=10000 av=read fault_addr=0x0000000000000010\n");
    log.push_str("[nyxia-veh]   context tid=4100 guest_thread=3 ms_since_present=16\n");
    log.push_str("[nyxia-mem] t_ms=10050 commit_mb=1300 ram_mb=740 vram_mb=420\n");
    log.push_str("[nyxia-mem] t_ms=10100 commit_mb=1350 ram_mb=760 vram_mb=430\n");
    fs::write(burst_dir.join("stderr.log"), &log).unwrap();

    // Separate run where the only memory sample is far earlier (both > 50 lines and > 5 s away),
    // exercising the preceding-sample fallback vs `memory_window_lines: 0`.
    let mut fallback_log =
        String::from("[nyxia-mem] t_ms=1000 commit_mb=900 ram_mb=500 vram_mb=300\n");
    for i in 1..=80u64 {
        fallback_log.push_str(&format!("[nyxia-app] heartbeat step={i}\n"));
    }
    fallback_log.push_str("[nyxia-veh] guest fault EXCEPTION_ACCESS_VIOLATION (0xC0000005) rip=0x0000000140004400 base=0x0000000140000000 rva=0x4400 tid=4100 t_ms=60000 av=read fault_addr=0x0000000000000010\n");
    fs::write(fallback_dir.join("stderr.log"), &fallback_log).unwrap();

    let mut server = init_server(tmp.path());

    // Default window must keep the 8 closest notes in ascending log order, preserving all four
    // adjacent [nyxia-mem] lines instead of stopping at the first 8 distant warnings (L1..=L8).
    let burst_res = call_tool(&mut server, 1, "faults", json!({ "run": "burst_run" }));
    let burst_notes = burst_res["structuredContent"]["faults"][0]["nearby_memory_notes"]
        .as_array()
        .unwrap();
    let note_lines: Vec<u64> = burst_notes
        .iter()
        .map(|n| n["line"].as_u64().unwrap())
        .collect();
    assert_eq!(note_lines, vec![7, 8, 9, 10, 111, 112, 115, 116]);

    // `memory_window_lines: 0` disables nearby memory notes even when events fall within ±5 s.
    let zero_burst = call_tool(
        &mut server,
        2,
        "faults",
        json!({ "run": "burst_run", "memory_window_lines": 0 }),
    );
    assert!(
        zero_burst["structuredContent"]["faults"][0]["nearby_memory_notes"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // Default window falls back to the closest preceding sample when nothing is inside the window,
    // while `memory_window_lines: 0` skips the fallback too.
    let fallback_default = call_tool(&mut server, 3, "faults", json!({ "run": "fallback_run" }));
    let fallback_notes = fallback_default["structuredContent"]["faults"][0]["nearby_memory_notes"]
        .as_array()
        .unwrap();
    assert_eq!(fallback_notes.len(), 1);
    assert_eq!(fallback_notes[0]["line"], 1);

    let fallback_zero = call_tool(
        &mut server,
        4,
        "faults",
        json!({ "run": "fallback_run", "memory_window_lines": 0 }),
    );
    assert!(
        fallback_zero["structuredContent"]["faults"][0]["nearby_memory_notes"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn compare_reports_one_sided_low_avail_ram_and_commit_free_below_min_abs() {
    struct CompareMemCase {
        name: &'static str,
        run_a: &'static str,
        run_b: &'static str,
        want_avail: Option<(Value, Value)>,
        want_commit_free: Option<(Value, Value)>,
    }

    let tmp = TempDir::new("compare_low_avail");
    let low_dir = tmp.path().join("near_oom");
    let zero_dir = tmp.path().join("zero_free");
    let near_dir = tmp.path().join("near_oom_close");
    let missing_dir = tmp.path().join("no_avail_data");
    for d in [&low_dir, &zero_dir, &near_dir, &missing_dir] {
        fs::create_dir_all(d).unwrap();
    }

    fs::write(
        low_dir.join("stderr.log"),
        "[nyxia-mem] t_ms=2000 commit_mb=1800 ram_mb=1100 sys_available_mb=8.0 commit_available_mb=4.0 vram_mb=700\n",
    )
    .unwrap();
    fs::write(
        zero_dir.join("stderr.log"),
        "[nyxia-mem] t_ms=2000 commit_mb=1800 ram_mb=1100 sys_available_mb=0.0 commit_available_mb=0.0 vram_mb=700\n",
    )
    .unwrap();
    fs::write(
        near_dir.join("stderr.log"),
        "[nyxia-mem] t_ms=2000 commit_mb=1800 ram_mb=1100 sys_available_mb=12.0 commit_available_mb=10.0 vram_mb=700\n",
    )
    .unwrap();
    fs::write(
        missing_dir.join("stderr.log"),
        "[nyxia-mem] t_ms=2000 commit_mb=1800 ram_mb=1100 vram_mb=700\n",
    )
    .unwrap();

    let cases = [
        CompareMemCase {
            name: "some_low_vs_none",
            run_a: "near_oom",
            run_b: "no_avail_data",
            want_avail: Some((json!(8.0), Value::Null)),
            want_commit_free: Some((json!(4.0), Value::Null)),
        },
        CompareMemCase {
            name: "none_vs_some_low",
            run_a: "no_avail_data",
            run_b: "near_oom",
            want_avail: Some((Value::Null, json!(8.0))),
            want_commit_free: Some((Value::Null, json!(4.0))),
        },
        CompareMemCase {
            name: "some_zero_vs_none",
            run_a: "zero_free",
            run_b: "no_avail_data",
            want_avail: Some((json!(0.0), Value::Null)),
            want_commit_free: Some((json!(0.0), Value::Null)),
        },
        CompareMemCase {
            name: "both_some_within_min_abs_stay_omitted",
            run_a: "near_oom",
            run_b: "near_oom_close",
            want_avail: None,
            want_commit_free: None,
        },
    ];

    let mut server = init_server(tmp.path());
    for (idx, case) in cases.iter().enumerate() {
        let cmp = call_tool(
            &mut server,
            (idx + 1) as u64,
            "compare",
            json!({ "run_a": case.run_a, "run_b": case.run_b }),
        );
        let diffs = cmp["structuredContent"]["differences"].as_array().unwrap();
        for (metric, expected) in [
            ("min_avail_ram_mb", &case.want_avail),
            ("min_commit_free_mb", &case.want_commit_free),
        ] {
            let entry = diffs.iter().find(|d| d["metric"] == metric);
            match expected {
                Some((want_a, want_b)) => {
                    let entry = entry.unwrap_or_else(|| {
                        panic!("case '{}' missing diff for {metric}: {diffs:?}", case.name)
                    });
                    assert_eq!(&entry["value_a"], want_a, "case '{}' {metric}", case.name);
                    assert_eq!(&entry["value_b"], want_b, "case '{}' {metric}", case.name);
                }
                None => {
                    assert!(
                        entry.is_none(),
                        "case '{}' should omit {metric} within min_abs: {diffs:?}",
                        case.name
                    );
                }
            }
        }
    }
}

#[test]
fn runs_filters_non_run_dirs_and_reports_has_frame_inspect() {
    let tmp = TempDir::new("runs_filter");

    let run_fi = tmp.path().join("run_with_fi");
    fs::create_dir_all(run_fi.join("frame_inspect")).unwrap();
    fs::write(
        run_fi.join("frame_inspect/frame_inspect.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "start_frame": 42,
            "end_frame": 42
        }))
        .unwrap(),
    )
    .unwrap();

    let run_log = tmp.path().join("run_with_log");
    fs::create_dir_all(&run_log).unwrap();
    fs::write(
        run_log.join("stderr.log"),
        "[nyxia-mem] t_ms=1000 commit_mb=100 ram_mb=80 vram_mb=40\n",
    )
    .unwrap();

    let run_mem = tmp.path().join("run_with_mem");
    fs::create_dir_all(&run_mem).unwrap();
    fs::write(
        run_mem.join("mem.csv"),
        "t_ms,commit_mb,ram_mb,vram_mb\n1000,100,80,40\n",
    )
    .unwrap();

    let run_png = tmp.path().join("run_with_png");
    fs::create_dir_all(&run_png).unwrap();
    fs::write(
        run_png.join("shot.png"),
        make_solid_png(4, 4, [1, 2, 3, 255]),
    )
    .unwrap();

    // Non-run directories: empty folder and cache/helper directories.
    let empty_dir = tmp.path().join("empty_notes");
    let vk_cache = tmp.path().join("vk_pipeline_cache.deadbeef.bin.binaries");
    let spv_cache = tmp.path().join("spvcache.12345");
    let tools_dir = tmp.path().join("tools");
    for d in [&empty_dir, &vk_cache, &spv_cache, &tools_dir] {
        fs::create_dir_all(d).unwrap();
    }
    fs::write(vk_cache.join("entry.bin"), b"cache").unwrap();
    fs::write(spv_cache.join("mod.spv"), b"spv").unwrap();
    fs::write(
        tools_dir.join("helper.png"),
        make_solid_png(2, 2, [9, 9, 9, 255]),
    )
    .unwrap();

    let mut server = init_server(tmp.path());

    let default_res = call_tool(&mut server, 1, "runs", json!({}));
    let default_list = default_res["structuredContent"]["runs"].as_array().unwrap();
    let default_names: Vec<&str> = default_list
        .iter()
        .map(|r| r["run"].as_str().unwrap())
        .collect();
    assert_eq!(
        default_list.len(),
        4,
        "expected only real runs: {default_names:?}"
    );
    for expected in [
        "run_with_fi",
        "run_with_log",
        "run_with_mem",
        "run_with_png",
    ] {
        assert!(
            default_names.contains(&expected),
            "missing real run '{expected}' in {default_names:?}"
        );
    }
    let fi_entry = default_list
        .iter()
        .find(|r| r["run"] == "run_with_fi")
        .unwrap();
    assert_eq!(fi_entry["has_frame_inspect"], true);
    let log_entry = default_list
        .iter()
        .find(|r| r["run"] == "run_with_log")
        .unwrap();
    assert_eq!(log_entry["has_frame_inspect"], false);
    assert!(
        default_res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("frame_inspect=yes")
    );

    let all_res = call_tool(&mut server, 2, "runs", json!({ "include_non_runs": true }));
    let all_list = all_res["structuredContent"]["runs"].as_array().unwrap();
    let all_names: Vec<&str> = all_list
        .iter()
        .map(|r| r["run"].as_str().unwrap())
        .collect();
    assert_eq!(
        all_list.len(),
        8,
        "expected all dirs with include_non_runs: {all_names:?}"
    );
    for expected in [
        "empty_notes",
        "vk_pipeline_cache.deadbeef.bin.binaries",
        "spvcache.12345",
        "tools",
    ] {
        assert!(
            all_names.contains(&expected),
            "missing non-run dir '{expected}' when include_non_runs=true"
        );
    }
}

#[test]
fn frame_inspect_views_filters_pagination_errors_and_sandbox() {
    let tmp = TempDir::new("frame_inspect");
    let runs_dir = tmp.path().join("runs");
    let run_dir = runs_dir.join("fi_run");
    let fi_dir = run_dir.join("frame_inspect");
    let no_fi_dir = runs_dir.join("no_fi_run");
    let bad_fi_dir = runs_dir.join("bad_fi_run");
    let empty_fi_dir = runs_dir.join("empty_fi_run");
    fs::create_dir_all(&fi_dir).unwrap();
    fs::create_dir_all(&no_fi_dir).unwrap();
    fs::create_dir_all(bad_fi_dir.join("frame_inspect")).unwrap();
    fs::create_dir_all(empty_fi_dir.join("frame_inspect")).unwrap();

    fs::write(
        fi_dir.join("target_00_rtv_tex10_R8G8B8A8Unorm.png"),
        make_solid_png(4, 4, [200, 100, 50, 255]),
    )
    .unwrap();
    fs::write(
        fi_dir.join("target_02_integer_tex30_R32Uint.png"),
        make_solid_png(4, 4, [10, 20, 30, 255]),
    )
    .unwrap();

    let skip_events = json!([
        {
            "class": "dispatch",
            "pso_ordinal": 77,
            "reason": "unbounded_psb_bitcast",
            "enclosing_pass_ordinal": 1,
            "submission_index": 0,
            "preceding_pass_ordinal": 0,
            "bound_uavs": [30],
            "unclamped_root_params": [{ "param_index": 2, "kind": "cbv", "bound_size_bytes": 256 }],
            "bound_root_buffers": [{
                "param_index": 2,
                "kind": "cbv",
                "opaque_buffer_id": 9001,
                "span": 256,
                "clamped": false,
                "guest_extent_source": "placed",
                "guest_extent_remaining_bytes": 512
            }],
            "bound_table_buffers": [],
            "mutating_root_params": [2],
            "mutating_unknown_root": false,
            "dispatch_grid": [8, 8, 1]
        },
        {
            "class": "draw",
            "pso_ordinal": 88,
            "reason": "unavailable_pso",
            "enclosing_pass_ordinal": 0,
            "submission_index": 0,
            "preceding_pass_ordinal": null,
            "bound_uavs": [],
            "unclamped_root_params": [],
            "bound_root_buffers": [],
            "bound_table_buffers": [],
            "mutating_root_params": [],
            "mutating_unknown_root": false,
            "dispatch_grid": null
        }
    ]);
    let passes = json!([
        {
            "pass_ordinal": 0,
            "kind": "graphics",
            "submission_index": 0,
            "rtvs": [{
                "tex_id": 10, "width": 64, "height": 64,
                "format": "R8G8B8A8Unorm", "state": "RenderTarget",
                "mip_level": 0, "array_layer": 0
            }],
            "dsv": {
                "tex_id": 20, "width": 64, "height": 64,
                "format": "D32Float", "state": "DepthWrite",
                "mip_level": 0, "array_layer": 0
            },
            "writes": [10, 20],
            "reads": [],
            "viewport": { "x": 0.0, "y": 0.0, "width": 64.0, "height": 64.0, "min_depth": 0.0, "max_depth": 1.0 },
            "scissor": { "x": 0, "y": 0, "width": 64, "height": 64 },
            "depth_test": true,
            "depth_write": true,
            "blend0_enabled": false,
            "write_mask0": 15,
            "pso_ordinal": 11,
            "pso_stage": "graphics",
            "draw_count": 5,
            "indirect_count": 1,
            "dispatch_count": 0,
            "pso_draws": [
                { "pso_ordinal": 11, "pso_stage": "graphics", "draw_count": 3, "indirect_count": 0, "depth_test": true, "depth_write": true, "blend0_enabled": false, "write_mask0": 15 },
                { "pso_ordinal": 55, "pso_stage": "graphics", "draw_count": 2, "indirect_count": 1, "depth_test": true, "depth_write": false, "blend0_enabled": true, "write_mask0": 15 }
            ],
            "pso_draws_truncated": false,
            "indirect_args": [{ "kind": "draw_indexed" }]
        },
        {
            "pass_ordinal": 1,
            "kind": "compute",
            "submission_index": 0,
            "rtvs": [],
            "dsv": null,
            "writes": [30],
            "reads": [10],
            "viewport": null,
            "scissor": null,
            "depth_test": null,
            "depth_write": null,
            "blend0_enabled": null,
            "write_mask0": null,
            "pso_ordinal": 77,
            "pso_hash": "0123456789abcdef",
            "pso_stage": "compute",
            "draw_count": 0,
            "indirect_count": 0,
            "dispatch_count": 4,
            "pso_draws": [],
            "pso_draws_truncated": false,
            "indirect_args": []
        },
        {
            "pass_ordinal": 2,
            "kind": "copy",
            "submission_index": 1,
            "rtvs": [],
            "dsv": null,
            "writes": [40],
            "reads": [30],
            "viewport": null,
            "scissor": null,
            "depth_test": null,
            "depth_write": null,
            "blend0_enabled": null,
            "write_mask0": null,
            "pso_ordinal": null,
            "pso_stage": null,
            "draw_count": 0,
            "indirect_count": 0,
            "dispatch_count": 0,
            "pso_draws": [],
            "pso_draws_truncated": false,
            "indirect_args": []
        }
    ]);
    let targets = json!([
        {
            "tex_id": 10,
            "role": "rtv",
            "width": 64,
            "height": 64,
            "sample_count": 1,
            "format": "R8G8B8A8Unorm",
            "tracked_state": "RenderTarget",
            "skip_reason": null,
            "patches": [{
                "name": "center",
                "offset": [24, 24],
                "extent": [16, 16],
                "stats": {
                    "kind": "color",
                    "pixel_count": 256,
                    "min": [0.0, 0.0, 0.0, 1.0],
                    "max": [1.0, 0.5, 0.25, 1.0],
                    "mean": [0.5, 0.25, 0.1, 1.0],
                    "center_px": [0.75, 0.3, 0.15, 1.0],
                    "nonzero_pct": 92.5,
                    "nan_count": 2,
                    "inf_count": 1
                },
                "skip_reason": null
            }],
            "depth_summary": null,
            "integer_summary": null,
            "png_file": "target_00_rtv_tex10_R8G8B8A8Unorm.png",
            "png_skip_reason": null
        },
        {
            "tex_id": 20,
            "role": "dsv",
            "width": 64,
            "height": 64,
            "sample_count": 1,
            "format": "D32Float",
            "tracked_state": "DepthWrite",
            "skip_reason": null,
            "patches": [],
            "depth_summary": {
                "kind": "depth",
                "pixel_count": 4096,
                "min_depth": null,
                "max_depth": 1.0,
                "center_depth": 0.5,
                "non_clear_vs_0_pct": 80.0,
                "non_clear_vs_1_pct": 20.0,
                "nan_count": 0,
                "inf_count": 3
            },
            "integer_summary": null,
            "png_file": "missing_on_disk.png",
            "png_skip_reason": null
        },
        {
            "tex_id": 30,
            "role": "integer",
            "width": 64,
            "height": 64,
            "sample_count": 1,
            "format": "R32Uint",
            "tracked_state": "UnorderedAccess",
            "skip_reason": null,
            "patches": [],
            "depth_summary": null,
            "integer_summary": {
                "kind": "integer",
                "pixel_count": 4096,
                "min": [0, 0, 0, 0],
                "max": [42, 0, 0, 0],
                "mean": [12.5, 0.0, 0.0, 0.0],
                "center_px": [7, 0, 0, 0],
                "nonzero_count": 100,
                "nonzero_pct": 2.44
            },
            "png_file": null,
            "png_skip_reason": null
        }
    ]);
    let sample_json = json!({
        "schema_version": 1,
        "sample_timing": "end_of_frame",
        "start_frame": 15,
        "end_frame": 15,
        "truncated": false,
        "bytes_used": 4096,
        "max_bytes": 1048576,
        "png_targets_limit": 4,
        "png_exports_written": 2,
        "skip_counter_deltas": {
            "unavailable_pso_draws": 2,
            "unavailable_pso_dispatches": 1,
            "inline_va_draws": 0,
            "inline_va_dispatches": 0,
            "unbounded_psb_bitcast_draws": 0,
            "unbounded_psb_bitcast_dispatches": 3,
            "rt_stage_gated_dispatches": 1
        },
        "skip_events": skip_events,
        "passes": passes,
        "graph": [
            { "tex_id": 10, "producers": [0], "consumers": [1] },
            { "tex_id": 30, "producers": [1], "consumers": [2] }
        ],
        "targets": targets,
        "pass_boundary_samples": [{ "tex_id": 10 }],
        "descriptor_slot_samples": [{ "param": 0, "slot": 1, "kind": "buffer" }],
        "buffer_samples": [{ "address": "0x1000", "offset": 0, "byte_len": 16 }],
        "rt_timestamps": { "builder_dispatches": 1 }
    });
    fs::write(
        fi_dir.join("frame_inspect.json"),
        serde_json::to_string_pretty(&sample_json).unwrap(),
    )
    .unwrap();
    fs::write(
        bad_fi_dir.join("frame_inspect/frame_inspect.json"),
        "{bad json",
    )
    .unwrap();
    fs::write(empty_fi_dir.join("frame_inspect/frame_inspect.json"), "").unwrap();

    let mut server = init_server(&runs_dir);

    // 1. Summary view (default).
    let summary = call_tool(&mut server, 1, "frame_inspect", json!({ "run": "fi_run" }));
    let sc = &summary["structuredContent"];
    assert_eq!(sc["view"], "summary");
    assert_eq!(sc["start_frame"], 15);
    assert_eq!(sc["end_frame"], 15);
    assert_eq!(sc["pass_count"], 3);
    assert_eq!(sc["passes_by_kind"]["graphics"], 1);
    assert_eq!(sc["passes_by_kind"]["compute"], 1);
    assert_eq!(sc["passes_by_kind"]["copy"], 1);
    assert_eq!(sc["target_count"], 3);
    assert_eq!(sc["targets_with_png_on_disk"], 2);
    assert_eq!(sc["png_files_on_disk"], 2);
    assert_eq!(sc["targets_with_nan"], 1);
    assert_eq!(sc["targets_with_inf"], 2);
    assert_eq!(sc["graph_node_count"], 2);
    assert_eq!(sc["skip_event_count"], 2);
    assert_eq!(sc["pass_boundary_sample_count"], 1);
    assert_eq!(sc["descriptor_slot_sample_count"], 1);
    assert_eq!(sc["buffer_sample_count"], 1);
    assert_eq!(sc["has_rt_timestamps"], true);

    // 2. Targets view: format, tex_id, only_with_png, pagination.
    let fmt_targets = call_tool(
        &mut server,
        2,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "targets", "format": "r8g8" }),
    );
    let ft = fmt_targets["structuredContent"]["targets"]
        .as_array()
        .unwrap();
    assert_eq!(ft.len(), 1);
    assert_eq!(ft[0]["tex_id"], 10);
    assert_eq!(ft[0]["nan_count"], 2);
    assert_eq!(ft[0]["inf_count"], 1);
    assert_eq!(ft[0]["png_exists"], true);
    assert_eq!(
        ft[0]["png_path"],
        "frame_inspect/target_00_rtv_tex10_R8G8B8A8Unorm.png"
    );

    let tid_targets = call_tool(
        &mut server,
        3,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "targets", "tex_id": 20 }),
    );
    let tt = tid_targets["structuredContent"]["targets"]
        .as_array()
        .unwrap();
    assert_eq!(tt.len(), 1);
    assert_eq!(tt[0]["inf_count"], 3);
    assert_eq!(tt[0]["png_exists"], false);

    let png_targets = call_tool(
        &mut server,
        4,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "targets", "only_with_png": true }),
    );
    let pt = png_targets["structuredContent"]["targets"]
        .as_array()
        .unwrap();
    assert_eq!(pt.len(), 2);
    assert_eq!(pt[0]["tex_id"], 10);
    assert_eq!(pt[1]["tex_id"], 30);
    assert_eq!(
        pt[1]["png_path"],
        "frame_inspect/target_02_integer_tex30_R32Uint.png"
    );

    // 3. Passes view: kind, tex_id, pso (including pso_draws), offset/limit truncation.
    let compute_passes = call_tool(
        &mut server,
        5,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "passes", "kind": "COMP" }),
    );
    let cp = compute_passes["structuredContent"]["passes"]
        .as_array()
        .unwrap();
    assert_eq!(cp.len(), 1);
    assert_eq!(cp[0]["pass_ordinal"], 1);

    let tex10_passes = call_tool(
        &mut server,
        6,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "passes", "tex_id": 10 }),
    );
    assert_eq!(tex10_passes["structuredContent"]["total"], 2);

    let pso55_passes = call_tool(
        &mut server,
        7,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "passes", "pso": 55 }),
    );
    let pp = pso55_passes["structuredContent"]["passes"]
        .as_array()
        .unwrap();
    assert_eq!(pp.len(), 1);
    assert_eq!(pp[0]["pass_ordinal"], 0);
    assert_eq!(pp[0]["indirect_args_count"], 1);

    let paged_passes = call_tool(
        &mut server,
        8,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "passes", "offset": 1, "limit": 1 }),
    );
    assert_eq!(paged_passes["structuredContent"]["total"], 3);
    assert_eq!(paged_passes["structuredContent"]["returned"], 1);
    assert_eq!(paged_passes["structuredContent"]["truncated"], true);
    assert_eq!(
        paged_passes["structuredContent"]["passes"][0]["pass_ordinal"],
        1
    );
    assert!(
        paged_passes["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("list truncated")
    );

    // 4. Skips view: unfiltered (verifying bound_root_buffers.span) and pso filter.
    let skips_all = call_tool(
        &mut server,
        9,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "skips" }),
    );
    assert_eq!(skips_all["structuredContent"]["total"], 2);
    assert_eq!(
        skips_all["structuredContent"]["skip_counter_deltas"]["rt_stage_gated_dispatches"],
        1
    );
    assert_eq!(
        skips_all["structuredContent"]["skips"][0]["bound_root_buffers"][0]["span"],
        256
    );

    let skips_pso = call_tool(
        &mut server,
        10,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "skips", "pso": 88 }),
    );
    let sp = skips_pso["structuredContent"]["skips"].as_array().unwrap();
    assert_eq!(sp.len(), 1);
    assert_eq!(sp[0]["reason"], "unavailable_pso");

    // 5. Error cases: missing capture, invalid JSON, empty JSON, invalid view, unknown arg.
    let missing = call_tool(
        &mut server,
        11,
        "frame_inspect",
        json!({ "run": "no_fi_run" }),
    );
    assert_eq!(missing["isError"], true);
    let corrupt = call_tool(
        &mut server,
        12,
        "frame_inspect",
        json!({ "run": "bad_fi_run" }),
    );
    assert_eq!(corrupt["isError"], true);
    let empty = call_tool(
        &mut server,
        13,
        "frame_inspect",
        json!({ "run": "empty_fi_run" }),
    );
    assert_eq!(empty["isError"], true);
    let bad_view = call_tool(
        &mut server,
        14,
        "frame_inspect",
        json!({ "run": "fi_run", "view": "bogus" }),
    );
    assert_eq!(bad_view["isError"], true);
    let unknown_arg = call_tool(
        &mut server,
        15,
        "frame_inspect",
        json!({ "run": "fi_run", "extra": 1 }),
    );
    assert_eq!(unknown_arg["isError"], true);

    // 6. Sandbox traversal rejection and escaping symlink check.
    for bad_run in [
        "..",
        "../runs",
        "fi_run/../fi_run",
        "fi_run\\..\\x",
        "fi_run:ads",
    ] {
        let res = call_tool(&mut server, 16, "frame_inspect", json!({ "run": bad_run }));
        assert_eq!(res["isError"], true, "must reject traversal '{bad_run}'");
    }

    let outside_json = tmp.path().join("outside_fi.json");
    fs::write(&outside_json, "{}").unwrap();
    let esc_run = runs_dir.join("esc_fi_run");
    fs::create_dir_all(esc_run.join("frame_inspect")).unwrap();
    if create_file_symlink(
        &outside_json,
        &esc_run.join("frame_inspect/frame_inspect.json"),
    ) {
        let res = call_tool(
            &mut server,
            17,
            "frame_inspect",
            json!({ "run": "esc_fi_run" }),
        );
        assert_eq!(res["isError"], true);
        assert!(
            res["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("escapes")
        );
    }
}

#[test]
fn frame_inspect_sanitizes_unsafe_png_file_names() {
    let tmp = TempDir::new("frame_inspect_sanitize_png");
    let runs_dir = tmp.path().join("runs");
    let fi_dir = runs_dir.join("fi_unsafe").join("frame_inspect");
    fs::create_dir_all(&fi_dir).unwrap();

    let unsafe_names = [
        "../escape.png",
        "/abs/path.png",
        "C:\\escape.png",
        "bad\nname.png",
        "bad\0name.png",
        "..",
        ".",
    ];
    let mut targets = Vec::new();
    for (idx, bad) in unsafe_names.iter().enumerate() {
        targets.push(json!({
            "tex_id": (idx + 1) as u64,
            "role": "rtv",
            "width": 16,
            "height": 16,
            "sample_count": 1,
            "format": "R8G8B8A8Unorm",
            "tracked_state": "RenderTarget",
            "png_file": bad
        }));
    }
    targets.push(json!({
        "tex_id": 99,
        "role": "rtv",
        "width": 16,
        "height": 16,
        "sample_count": 1,
        "format": "R8G8B8A8Unorm",
        "tracked_state": "RenderTarget",
        "png_file": "target_99_missing.png"
    }));
    let report = json!({
        "schema_version": 1,
        "start_frame": 1,
        "end_frame": 1,
        "targets": targets
    });
    fs::write(
        fi_dir.join("frame_inspect.json"),
        serde_json::to_string(&report).unwrap(),
    )
    .unwrap();

    let mut server = init_server(&runs_dir);
    let res = call_tool(
        &mut server,
        1,
        "frame_inspect",
        json!({ "run": "fi_unsafe", "view": "targets" }),
    );
    let items = res["structuredContent"]["targets"].as_array().unwrap();
    assert_eq!(items.len(), unsafe_names.len() + 1);
    let text = res["content"][0]["text"].as_str().unwrap();

    for (idx, bad) in unsafe_names.iter().enumerate() {
        let item = &items[idx];
        assert!(
            item.get("png_file").is_none(),
            "unsafe png_file '{bad}' must be omitted: {item}"
        );
        assert_eq!(item["png_exists"], false);
        assert!(item.get("png_path").is_none());
        if bad.len() > 2 {
            assert!(
                !text.contains(bad),
                "unsafe png_file '{bad}' must not appear in text output: {text}"
            );
        }
    }

    let safe_missing = items.last().unwrap();
    assert_eq!(safe_missing["tex_id"], 99);
    assert_eq!(safe_missing["png_file"], "target_99_missing.png");
    assert_eq!(safe_missing["png_exists"], false);
    assert!(safe_missing.get("png_path").is_none());
    assert!(text.contains("png_missing=target_99_missing.png"));
}
