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
        "[nyxia-mem] t_ms=1000 commit_mb=NaN ram_mb=inf vram_mb=-inf vram_budget_mb=NaN gpu_allocated_mb=inf unexplained_mb=NaN",
    )
    .expect("mem line keeps t_ms while dropping non-finite metrics");
    assert_eq!(mp.t_ms, 1000);
    assert!(mp.commit_mb.is_none());
    assert!(mp.ram_mb.is_none());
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
