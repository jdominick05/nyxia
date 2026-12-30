//! Synthetic end-to-end integration tests for `nyxia-mcp`.
//!
//! All runs, logs, summaries, CSVs, PNGs, and shader containers are constructed
//! from scratch in temporary directories.

use std::fs::{self, OpenOptions};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use image::{ImageFormat, Rgba, RgbaImage};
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

    // 11. tools/list returns all 11 tools with schemas and read-only annotations.
    let list_resp = send_json(
        &mut server,
        &json!({ "jsonrpc": "2.0", "id": 7, "method": "tools/list" }),
    )
    .unwrap();
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 11);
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

        let sh_res = call_tool(
            &mut server,
            5,
            "shader",
            json!({ "run": "run1", "path": "escape.dxbc" }),
        );
        assert_eq!(
            sh_res["isError"], true,
            "must block escaping shader symlink"
        );

        // Escaping symlink must also not appear in `picture` listing.
        let list_res = call_tool(&mut server, 6, "picture", json!({ "run": "run1" }));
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

    // `picture` list mode flags black vs bright frames by mean brightness.
    let pic_list = call_tool(&mut server, 7, "picture", json!({ "run": "run_alpha" }));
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
