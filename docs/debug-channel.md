# Local Debug Channel

Nyxia includes an opt-in, local-only, same-user IPC debug channel so a development client can inspect a running `nyxia-app` session (`--launch` or `--boot-probe`) without restarting the emulator or opening a network port.

The channel is **off by default**. When `--debug-channel` is omitted, no IPC endpoint, background thread, or runtime hook is created, and there is zero runtime cost.

---

## What Exists Today

1. **Cross-platform local IPC (`crates/nyxia-os/src/ipc.rs`):**
   - Neutral `LocalIpcListener` and `LocalIpcStream` traits exposing zero OS types in public signatures, paired with `bind_local_ipc`, `connect_local_ipc`, `validate_ipc_name`, and an `UnsupportedLocalIpc` fallback that reports `"local IPC is not supported on this platform"`.
   - **Windows:** Single-instance local named pipe (`\\.\pipe\<name>`) created with `PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE`, `PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS`, `nMaxInstances = 1`, and an explicit DACL granting `GENERIC_READ | GENERIC_WRITE` solely to the current process token's user SID. Blocking waits use overlapped I/O with a shutdown/cancellation event and `CancelIoEx` + `GetOverlappedResult(..., TRUE)` before returning.
   - **Linux and macOS:** Non-blocking `AF_UNIX` stream socket with mode `0600` inside a user-owned, non-symlink mode-`0700` directory (`$XDG_RUNTIME_DIR/nyxia` on Linux, `$TMPDIR/nyxia-<euid>` on macOS, falling back to `/tmp/nyxia-<euid>` when unset or too long for `sun_path`). Stale-socket probing (`ECONNREFUSED`), unlinking, and binding are serialized by an exclusive advisory `flock` on a sibling mode-`0600`, non-symlink `<name>.lock` file in the same directory (the kernel releases the lock automatically if a holder is killed, and the lock file itself stays in place so concurrent openers synchronize on the same inode). Each bound listener records its socket entry's `(dev, ino)` and removes the socket file once in `close()` (and on `Drop` if not yet closed) only while `(dev, ino)` still match, under the same lock. Every accepted connection is authenticated in the kernel before reading a byte (`SO_PEERCRED` on Linux, `getpeereid` on macOS). Pending `accept`, `read`, and `write` calls poll `(fd, wake_pipe)` so timeouts and `close()` from another thread always wake promptly.
2. **Framed single-client server (`crates/nyxia-app/src/debug_channel/`):**
   - Runs on one background thread (`nyxia-debug-ipc`) holding weak/`Arc` session handles. Guest threads, command submission, and presentation never perform IPC I/O or JSON formatting.
   - Serves one client at a time with bounded idle, read, and write timeouts so a silent or stalled client never blocks the next client longer than the timeout and shutdown never hangs.
3. **Three read-only requests (protocol version 1):**
   - `ping`: protocol version, process ID, session uptime, session mode, and supported methods.
   - `run_state`: lifecycle state (`starting`, `running`, `shutting_down`, `faulted`, `exited`, `diagnostics`, `failed`, `timeout`, `error`, or `stopped`), frame count, elapsed milliseconds since the last `Present`/`PresentX` (`ms_since_last_present`), `device_lost`, active pipeline/shader compile counts (`pipelines_compiling`, `shaders_translating`, `demand_compile_in_flight`), and guest fault/exit status.
   - `counters`: GPU execution and PSO lifecycle milestones, shader cache counters, host resource counters, optional `frame_cost` summary (when enabled), DirectStorage counters, fault counters, and an opt-in `memory` ledger sample (`walk_heaps = false`, works without `NYXIA_MEM_LEDGER=1`).

No file-exporting request exists yet, so `--debug-export-dir` is not parsed or exposed in this step.

---

## How to Use It

Pass `--debug-channel` (for the default per-process name `nyxia-debug-<pid>`) or `--debug-channel=<NAME>` alongside `--launch` or `--boot-probe`:

```text
nyxia-app --launch path/to/title.szvd --debug-channel
nyxia-app --boot-probe path/to/title.szvd --stage entry --debug-channel=dev-session-1
```

Rules for `<NAME>`:
- `1..=64` ASCII bytes from `[A-Za-z0-9._-]`.
- Must not be `.` or `..`, and must not contain path separators or whitespace.
- Rejected without `--launch` or `--boot-probe`.
- The program stops with an error before it starts a title when another session holds the name.

When the listener binds, `nyxia-app` writes one discovery line to `stderr` containing only the channel name (never a host directory path):

```text
[nyxia-debug] listening channel=nyxia-debug-4242
```

Platform endpoint locations:
- **Windows:** `\\.\pipe\<name>`
- **Linux:** `$XDG_RUNTIME_DIR/nyxia/<name>.sock` with sibling advisory lock file `<name>.lock` (or `/tmp/nyxia-<euid>/<name>.sock` if `XDG_RUNTIME_DIR` is unset or produces a path longer than 99 bytes)
- **macOS:** `$TMPDIR/nyxia-<euid>/<name>.sock` with sibling advisory lock file `<name>.lock` (or `/tmp/nyxia-<euid>/<name>.sock` if `TMPDIR` is unset or produces a path longer than 99 bytes)

---

## What It Never Does

- **Never modifies guest state:** no endpoints write guest memory, change registers, or alter runtime behavior.
- **Never executes code:** no calling guest code, loading libraries, spawning shells or subprocesses, or evaluating scripts.
- **Never opens a network port:** no TCP or UDP listeners (including loopback `127.0.0.1`) and no HTTP or WebSocket servers.
- **Never sends data away:** no outbound sockets or uploads, and no local host paths, title names, or raw guest instruction addresses in protocol replies.
- **Never blocks hot paths, submits, prints, or walks OS heaps:** live queries never submit to any GPU queue, never harvest GPU timestamps, never print diagnostics, never mutate runtime state, and never wait on command-recording, submission, presentation, or guest virtual-memory locks. Sections whose state lives behind a mutable lock use `try_lock`/`try_read` and answer `null` with a reason when busy; `frame_cost` reads cached totals and the background hard-fault sampler's cached count; and on-demand `memory` snapshots always run with `walk_heaps = false`.

---

## Protocol (Version 1)

### Framing, Limits, and Timeouts

Each message in either direction is length-prefixed UTF-8 JSON:

```text
[length: u32 little-endian][UTF-8 JSON payload of `length` bytes]
```

- **Maximum request payload:** `65,536` bytes (64 KiB), validated from the 4-byte length header before allocating a buffer. Zero-length frames return `invalid_frame`; larger frames return `request_too_large`; both close the connection.
- **Maximum response payload:** `4,194,304` bytes (4 MiB). If a serialized reply exceeds the limit, the server sends a compact `response_too_large` error envelope and keeps the connection open.
- **Single-client enforcement:**
  - On Windows (`nMaxInstances = 1`), a concurrent second client receives `ERROR_PIPE_BUSY` (`WouldBlock`) from the OS immediately.
  - On Linux and macOS, the server checks for waiting connections during active sessions, sends `{"protocol_version":1,"id":null,"ok":false,"error":"busy",...}`, and closes the second socket without disturbing the active client.
- **Timeouts and shutdown:**
  - **Idle timeout (5 s):** a client that connects and sends nothing is disconnected after 5 seconds so it cannot block the next client.
  - **Frame read timeout (5 s):** once the first byte of a 4-byte header arrives, the rest of the frame must arrive within 5 seconds or the connection is dropped.
  - **Write timeout (2 s):** a stalled client that stops reading is disconnected after 2 seconds.
  - **Shutdown:** stopping the server closes both the listener and any active stream immediately, waking pending `accept`, `read`, or `write` operations so the worker thread joins promptly. If an in-flight request is still running (for example inside an OS or driver query), `stop()` waits up to 2 seconds and then detaches the worker so shutdown never hangs indefinitely. On Linux and macOS, closing the listener unlinks the socket file once (verifying its device and inode under the sibling advisory lock), so new clients are refused immediately and a new session can take the name right away even while a detached worker is still running; when the detached worker eventually drops the old listener, it leaves any newer session's socket untouched.

### Envelopes and Versioning

Request object:

```json
{"id": 1, "method": "ping", "params": {}}
```

- `id` is optional (`null`, number, or string) and echoed verbatim in the response.
- `method` is a required non-empty string.
- `params` is optional (defaults to `null`).

Every response envelope (success or error, starting with the very first answer) includes `"protocol_version": 1`:

```json
{"protocol_version": 1, "id": 1, "ok": true, "result": {}}
```

```json
{"protocol_version": 1, "id": 1, "ok": false, "error": "unknown_method", "detail": "unknown request method"}
```

### Error Codes

| `error` | Closes connection? | Meaning |
|---|---|---|
| `busy` | Yes (second client) | Another client is already connected. |
| `invalid_frame` | Yes | Frame length was `0`. |
| `request_too_large` | Yes | Frame length exceeded `65,536` bytes. |
| `invalid_json` | Yes | Payload was not valid UTF-8 JSON or not a JSON object. |
| `invalid_request` | No | JSON object had an invalid `id` or missing/non-string `method`. |
| `unknown_method` | No | Unrecognized `method` name; allows older/newer clients to probe features. |
| `invalid_params` | No | Request `params` had an invalid type or unknown counter section name. |
| `response_too_large` | No | Serialized response exceeded `4,194,304` bytes. |
| `internal_error` | No | Unexpected serialization failure. |

---

### Requests and Examples

All examples below use synthetic, made-up values.

#### `ping`

Request:
```json
{"id": 1, "method": "ping"}
```

Response:
```json
{
  "protocol_version": 1,
  "id": 1,
  "ok": true,
  "result": {
    "protocol_version": 1,
    "pid": 4242,
    "uptime_ms": 3150,
    "session_mode": "launch",
    "methods": ["ping", "run_state", "counters"]
  }
}
```

#### `run_state`

Reports lifecycle state, frame progress, elapsed time since the last present, GPU fault flag, and active compile counts.

Notes on omitted fields (no placeholder values are emitted):
- `ms_since_last_present` reports elapsed milliseconds since the last `Present` / `PresentX` call (lock-free) and is omitted before frame 0. There is no separate lock-free target frame deadline across swapchain and pacer modes, so `ms_since_last_present` is reported directly.
- `pipelines_compiling` and `shaders_translating` are omitted when no `SessionHostGpu` or `ShaderCache` is attached yet (for example during early startup or CPU-only mode).
- The start time / age of the oldest compiling pipeline is **omitted**: existing in-flight compile counters are pure atomic counts without per-compile timestamps, so that value is not known today without adding a new lock on a hot path.

Request:
```json
{"id": 2, "method": "run_state"}
```

Example during startup:
```json
{
  "protocol_version": 1,
  "id": 2,
  "ok": true,
  "result": {
    "state": "starting",
    "session_mode": "launch",
    "sampled_at_ms": 180,
    "frame_count": 0,
    "device_lost": false,
    "demand_compile_in_flight": false,
    "faulted": false
  }
}
```

Example while running:
```json
{
  "protocol_version": 1,
  "id": 3,
  "ok": true,
  "result": {
    "state": "running",
    "session_mode": "launch",
    "sampled_at_ms": 12450,
    "frame_count": 310,
    "ms_since_last_present": 42,
    "device_lost": false,
    "pipelines_compiling": 2,
    "shaders_translating": 1,
    "demand_compile_in_flight": false,
    "faulted": false,
    "worker_fault_count": 0
  }
}
```

Example after an unhandled guest fault:
```json
{
  "protocol_version": 1,
  "id": 4,
  "ok": true,
  "result": {
    "state": "faulted",
    "session_mode": "boot_probe",
    "sampled_at_ms": 640,
    "frame_count": 0,
    "device_lost": false,
    "demand_compile_in_flight": false,
    "faulted": true,
    "fault_exception": "EXCEPTION_ACCESS_VIOLATION",
    "fault_exception_code": 3221225477,
    "worker_fault_count": 1
  }
}
```

Example during shutdown:
```json
{
  "protocol_version": 1,
  "id": 5,
  "ok": true,
  "result": {
    "state": "shutting_down",
    "session_mode": "launch",
    "sampled_at_ms": 18900,
    "frame_count": 480,
    "ms_since_last_present": 210,
    "device_lost": false,
    "demand_compile_in_flight": false,
    "faulted": false,
    "worker_fault_count": 0
  }
}
```

#### `counters`

Returns session-scoped counter sections. By default (when `params` or `params.sections` is omitted), returns `gpu`, `shader_cache` (when attached), `host_resources` (when attached), `frame_cost` (when enabled), `dstorage`, and `faults`.

The `memory` section is opt-in via `params.sections` and runs one non-blocking on-demand memory ledger snapshot with `walk_heaps = false` (works even when `NYXIA_MEM_LEDGER=1` is not set).

`frame_cost` always reads cached session totals and the background fault sampler's cached hard-fault count without harvesting GPU timestamps, submitting to the GPU queue, printing, or calling OS fault queries.

Valid section names: `"gpu"`, `"shader_cache"`, `"host_resources"`, `"frame_cost"`, `"dstorage"`, `"faults"`, `"memory"`.

**Omitted vs. `null` sections:**
- Sections that are **not requested**, **disabled** (`frame_cost` when `NYXIA_SLOW_FRAME_MS=0`), or **not yet attached** (`shader_cache` / `host_resources` during early startup or CPU-only mode) are **omitted** from `result`.
- Requested live sections that read behind a mutable lock use non-blocking `try_lock`/`try_read` instead of waiting. Any of the following sections can therefore be returned as JSON **`null`** when its lock is busy:
  - `shader_cache` (`ShaderCache::modules` write lock held)
  - `host_resources` (`SessionHostGpu::resources` lock held)
  - `frame_cost` (`frame_cost::session` lock held, e.g. by presentation closing a frame)
  - `dstorage` (DirectStorage telemetry `TELEMETRY_BCPACK_DISTINCT_DST` or failure-counts lock held)
  - `memory` (any D3D12 memory-ledger walk lock — device registry, shader cache, blob ledger, resource textures, descriptor heaps/slots/tokens, inline texture cache, deferred buffer/texture/view/staging reapers, shadow arenas — or `SessionHostGpu::resources`, or `KernelContext::virtual_memory` write lock held)
- Whenever one or more sections are answered as `null`, `result` also includes `"unavailable_reasons": { "<section>": "busy: <lock description>" }` explaining why each `null` section was skipped. When no section is `null`, `unavailable_reasons` is omitted.
- `gpu` and `faults` (except short session-lifecycle metadata copies) read lock-free atomics and are never `null` when requested.

Example when a lock is busy:
```json
{
  "protocol_version": 1,
  "id": 9,
  "ok": true,
  "result": {
    "sampled_at_ms": 12600,
    "frame_count": 312,
    "frame_cost": null,
    "unavailable_reasons": {
      "frame_cost": "busy: frame_cost session lock held"
    }
  }
}
```

Request (default sections):
```json
{"id": 6, "method": "counters"}
```

Response (abbreviated synthetic example):
```json
{
  "protocol_version": 1,
  "id": 6,
  "ok": true,
  "result": {
    "sampled_at_ms": 12500,
    "frame_count": 310,
    "gpu": {
      "successful_compute_psos": 14,
      "successful_graphics_psos": 28,
      "draw_calls": 4200,
      "compute_dispatches": 950,
      "presented_frames": 310
    },
    "shader_cache": {
      "loaded_compiled": 40,
      "loaded_exceeded_budget": 0,
      "loaded_failed": 0,
      "hits": 38,
      "misses": 4,
      "negative_hits": 0,
      "budget_hits": 0,
      "entries": 44,
      "dirty": true,
      "in_memory_compressed_bytes": 131072,
      "in_memory_uncompressed_bytes": 0,
      "in_flight_compiles": 0
    },
    "host_resources": {
      "live_buffer_bytes": 16777216,
      "peak_buffer_bytes": 20971520,
      "live_texture_estimated_bytes": 33554432,
      "peak_texture_estimated_bytes": 33554432,
      "live_heap_bytes": 0,
      "peak_heap_bytes": 0
    },
    "dstorage": {
      "status_enqueued": 12,
      "status_completed_ok": 12,
      "status_completed_err": 0,
      "event_enqueued": 0,
      "event_signaled": 0,
      "event_failed": 0,
      "signal_enqueued": 0,
      "signal_signaled": 0,
      "signal_failed": 0,
      "bcpack_distinct_destinations": 0,
      "bcpack_distinct_destinations_saturated": false,
      "bcpack_modes": []
    },
    "faults": {
      "host_fault_logs": 0,
      "guest_faults": 0,
      "guest_breakpoints": 0,
      "worker_fault_count": 0,
      "device_lost": false
    }
  }
}
```

Request (opt-in memory section only):
```json
{"id": 7, "method": "counters", "params": {"sections": ["memory"]}}
```

Response (abbreviated synthetic example):
```json
{
  "protocol_version": 1,
  "id": 7,
  "ok": true,
  "result": {
    "sampled_at_ms": 12540,
    "frame_count": 310,
    "memory": {
      "t_ms": 12540,
      "unexplained_bytes": 1048576,
      "values": {
        "private_bytes": 134217728,
        "ws_bytes": 100663296,
        "host_buffer_bytes": 16777216
      }
    }
  }
}
```

#### Unknown Method

Request:
```json
{"id": 8, "method": "unknown_future_request"}
```

Response (connection stays open):
```json
{
  "protocol_version": 1,
  "id": 8,
  "ok": false,
  "error": "unknown_method",
  "detail": "unknown request method"
}
```

---

## Planned

Future steps on top of this channel:
- `--debug-export-dir` for opt-in artifact writes restricted to a validated non-repository folder.
- Per-thread wait reporting and oldest active pipeline compile age in `run_state`, plus an active compiling-pipelines request.
- One-shot `last_picture` frame capture.
- Shader metadata lookup and export (`shader_info`, `shader_save`).
- Programmatic frame capture and next-frame draw listing (`frame_capture`, `next_frame_draws`).
- Bounded frame-end pause and single-frame step (`pause_frame`, `continue_frame`).
- On-demand texture readback (`texture_image`).
- Emulator-observed guest page map and write history (`page_history`).
