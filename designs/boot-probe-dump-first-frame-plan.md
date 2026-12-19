# Plan: Headless `--boot-probe --dump-first-frame` PNG Capture

- Issue: #201 (`feat(app): add --dump-first-frame PNG capture to headless --boot-probe`)
- Branch: `feat/201-boot-probe-dump-first-frame`
- Base: `main` at `1a9993e`
- Scope: `crates/nyxia-app` only (`src/main.rs`, `src/boot_cli.rs`, `src/boot_summary.rs`, `tests/boot_probe_cli.rs`) plus this plan.
- Clean-room & privacy: all planned tests use synthetic RGBA8 buffers and synthetic clean-room `.szvd` archives only. Zero title names, raw logs, addresses/RVAs, module names, machine paths, session IDs, or pinned live test counts appear in this plan, code, tests, or summary JSON.

---

## 1. Read-Only Audit Findings

### 1.1 `FrameSink` / `PresentedFrame` contract (`crates/nyxia-d3d12/src/dxgi.rs`, read-only)

- `PresentedFrame` exposes `width: u32`, `height: u32`, `rgba8: Vec<u8>`, `frame_index: u64`, `elapsed_ms: f64`.
- `FrameSink` is thread-safe (`Mutex<FrameSinkInner>` + `Condvar` + `AtomicBool`) with no Vulkan or D3D12 locks inside it:
  - `publish(&self, frame)` sets `guard.latest = Some(frame)`, saturating-increments `guard.count`, and calls `cv.notify_all()`.
  - `latest_frame(&self) -> Option<PresentedFrame>` returns a non-blocking clone of the latest frame.
  - `frame_count(&self) -> u64` returns total published frames.
  - `wait_for_frame(&self, min_frame_count: u64, timeout: Duration) -> Option<PresentedFrame>` waits on `cv` until `guard.count >= min_frame_count`, `stop_requested` is set, or `timeout` expires. When `guard.count >= min_frame_count`, it returns `guard.latest.clone()` even if `stop_requested` is already `true`.
  - `request_stop(&self)` sets `stop_requested = true` **and** causes `IDXGISwapChain3::Present` to return `DXGI_ERROR_DEVICE_REMOVED`.
- `D3D12RuntimeContext` (`crates/nyxia-d3d12/src/exports.rs`) exposes `pub frame_sink: Arc<FrameSink>`.
- **Design implication:** The capture watcher must use its **own** `Arc<AtomicBool>` stop flag paired with short `wait_for_frame(1, Duration::from_millis(25))` slices rather than calling `frame_sink.request_stop()`. That gives instant wake on frame publish (via `cv.notify_all()`), `<= 25 ms` clean shutdown on exit/timeout/error, and zero interference with swapchain `Present` (especially on the `Timeout` path where a detached guest worker may still be running). *(Post-review update: see §9 for the coordinator-approved addition of opt-in immutable `first_frame` retention on `FrameSink` in `crates/nyxia-d3d12/src/dxgi.rs`.)*

### 1.2 Existing PNG encoder and decoder in `nyxia-app`

- `crates/nyxia-app/src/headless_png.rs` already exports `pub fn encode_rgba_png(width: usize, height: usize, rgba: &[u8]) -> Result<Vec<u8>>`:
  - Pure-Rust 8-bit RGBA PNG encoder using stored DEFLATE blocks, IEEE CRC-32, and Adler-32.
  - Zero external encoder dependencies and fast, predictable encoding latency — ideal for persisting frame #0 immediately before a guest fault can terminate the process.
  - Note: `encode_rgba_png` computes `width * height * 4` unchecked internally, so the dumper must validate `width > 0 && height > 0` and checked byte-length equality before calling it.
- `crates/nyxia-app/Cargo.toml` already includes `image.workspace = true` with `features = ["png", "jpeg", "webp"]` in the root `Cargo.toml`. Tests can decode the written PNG with `image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)` and compare `.to_rgba8()` pixel-for-pixel against the source buffer without adding any dependency.

### 1.3 Existing atomic write helper (`crates/nyxia-app/src/boot_summary.rs`)

- `write_summary_json` already implements:
  - File-name validation (`--probe-summary-json path must name a file`).
  - Creating missing non-empty parent directories via `fs::create_dir_all`.
  - Exclusive same-directory temp sibling creation (`OpenOptions::new().write(true).create_new(true)`) with bounded collision retries (`MAX_SUMMARY_TEMP_ATTEMPTS = 32`) so existing files/symlinks are never followed or overwritten.
  - Temp file removal on write or rename failure.
- Factoring a small `pub(crate) fn write_bytes_atomic(path: &Path, bytes: &[u8], flag_name: &str, sync_before_rename: bool) -> Result<()>` lets PNG capture reuse this exact battle-tested atomic writer with `sync_before_rename = true` (`tmp_file.sync_all()` before `drop` + `fs::rename`), while keeping `write_summary_json`'s exact error messages unchanged.

### 1.4 Existing CLI, validation, and timeout teardown (`main.rs` & `boot_cli.rs`)

- `main.rs::validate_cli` checks `--probe-summary-json` requires `--boot-probe` and checks `path.file_name().is_none_or(|n| n.is_empty())`.
  - **Edge case caught:** On both Windows and Unix, Rust's `Path::file_name()` strips trailing separators (for example, `Path::new("out/dir/").file_name()` returns `Some("dir")`). Validation for `--dump-first-frame` must also inspect trailing path separators (`b'/'` or `b'\\'` via `as_os_str().as_encoded_bytes()`) and `path.is_dir()` to reliably reject directory paths.
- `boot_cli.rs::run_boot_probe_with_facts` creates `d3d_ctx: Option<Arc<D3D12RuntimeContext>>` for `BootStage::Init | BootStage::Entry` (skipped for `BootStage::Map`, `None` on CPU-only HLE fallback).
  - Cloning `let frame_sink = d3d_ctx.as_ref().map(|c| Arc::clone(&c.frame_sink));` **before** `match stage` ensures post-timeout cleanup and `frame_count()` inspection never touch the forgotten `_d3d_guard` or `ctx` on the `BootStage::Entry` timeout path.
- `boot_cli.rs::BootProbeCliOptions` is constructed in `main.rs` and in existing unit tests in `boot_cli.rs` (`map_probe_cli_options` plus 4 inline literals).
- `boot_cli.rs::run_boot_probe_cli` currently constructs `BootProbeSummary::error(...)` on `Err`, discarding anything computed inside `run_boot_probe_with_facts`. Passing an optional outcome slot (or returning/populating `FirstFrameDumpOutcome` on a caller-owned variable) guarantees that if a guest presents frame #0 and then hits a guest entry error or worker disconnect, the summary JSON still accurately reports `frames_presented`, `first_frame_dumped`, and `first_frame_dimensions`.
- Existing test assertions affected by summary schema / verbose footer changes:
  - `boot_summary::tests::summary_json_schema_statuses_and_key_order` (checks exact sorted key list and declaration-order positions).
  - `boot_summary::tests::rendering_normal_quiet_verbose_and_error` (checks exact `verbose_diagnostic_line` string).
  - `boot_cli::tests::boot_probe_cli_map_summary_and_verbosity` (checks exact `normal_text == legacy`, exact `quiet` prefix, and exact `diagnostic_line` substring).
  - `boot_cli::tests::boot_probe_summary_status_mapping_renders_all_terminal_states` (checks exact `BootVerbosity::Verbose` output).
  - `boot_cli::tests::boot_probe_cli_entry_exited_summary_json` and `boot_probe_entry_timeout_reports_bounded_status_thread_summary_and_recent_calls` (update `BootProbeCliOptions` literal with `dump_first_frame: None`).
  - `tests/boot_probe_cli.rs` (checks individual JSON fields and exact `quiet` prefix).

---

## 2. CLI Flag & Validation (`crates/nyxia-app/src/main.rs`)

### 2.1 New `Cli` field

```rust
/// Save the first presented RGBA8 frame from --boot-probe as a PNG (persisted immediately on present).
#[arg(long = "dump-first-frame", value_name = "PATH")]
dump_first_frame: Option<PathBuf>,
```

- Accepted with `--boot-probe` across all stages (`map`, `init`, `entry`) for consistency with `--trace-d3d12` and `--trace-hle`. On `--stage map` or `cpu_only_hle` fallback, no frame sink exists, no watcher thread is spawned, no file is created, and the summary reports `frames_presented: 0`, `first_frame_dumped: false`, `first_frame_dimensions: null`.
- Passed through `BootProbeCliOptions.dump_first_frame: Option<&'a Path>`.

### 2.2 `validate_cli` rules (added after `--probe-summary-json` checks)

1. Mode requirement (checked first, matching `--probe-summary-json`):
   ```rust
   if cli.dump_first_frame.is_some() && cli.boot_probe.is_none() {
       bail!("--dump-first-frame requires --boot-probe");
   }
   ```
2. Path shape & directory rejection via a small helper `validate_output_file_path(path: &Path, flag: &str) -> Result<()>` (or dedicated check for `--dump-first-frame`):
   - Empty path (`path.as_os_str().is_empty()`) -> `bail!("{flag} path must name a file")`
   - Ends with directory separator (`ends_with_path_separator(path)` checking last byte is `b'/'` or `b'\\'`) -> `bail!("{flag} path must name a file")`
   - No file name (`path.file_name().is_none_or(|n| n.is_empty())`) -> `bail!("{flag} path must name a file")`
   - Existing directory (`path.is_dir()`) -> `bail!("{flag} path must name a file, not a directory")`
- Note: Keep `--probe-summary-json`'s existing validation message (`"--probe-summary-json path must name a file"`) unchanged so existing tests pass verbatim.

---

## 3. Crash-Resilient Immediate PNG Capture (`crates/nyxia-app/src/boot_cli.rs`)

### 3.1 Outcome & state types

```rust
/// Result of optional `--dump-first-frame` capture for a boot probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FirstFrameDumpOutcome {
    pub(crate) frames_presented: u64,
    pub(crate) first_frame_dumped: bool,
    pub(crate) first_frame_dimensions: Option<[u32; 2]>,
    /// Human-readable non-fatal dump I/O error (never serialized into privacy-safe JSON).
    pub(crate) error: Option<String>,
}
```

### 3.2 Pure validation + encode + atomic PNG write helper

```rust
pub(crate) fn write_frame_png_atomic(path: &Path, frame: &PresentedFrame) -> Result<[u32; 2]>
```

1. Validate dimensions and buffer length with checked arithmetic:
   - `anyhow::ensure!(frame.width > 0 && frame.height > 0, "presented frame has zero dimension ({}x{})", frame.width, frame.height);`
   - `let expected = (frame.width as usize).checked_mul(frame.height as usize).and_then(|px| px.checked_mul(4)).ok_or_else(|| anyhow::anyhow!("presented frame dimensions overflow ({}x{})", frame.width, frame.height))?;`
   - `anyhow::ensure!(frame.rgba8.len() == expected, "presented frame RGBA8 length mismatch: got {}, expected {expected}", frame.rgba8.len());`
2. Encode using `crate::headless_png::encode_rgba_png(frame.width as usize, frame.height as usize, &frame.rgba8)?`.
3. Persist atomically using `crate::boot_summary::write_bytes_atomic(path, &png, "--dump-first-frame", true)?`:
   - Rejects paths without a file name or trailing separators.
   - Rejects existing directories cleanly (rename failure cleans up temp sibling).
   - Creates missing non-empty parent directories **only here**, never when 0 frames were presented.
   - Creates a unique same-directory temp sibling with `create_new(true)` and bounded retry.
   - Calls `write_all` + `sync_all`, drops the file handle, then `fs::rename(&tmp_path, path)`.
   - Removes temp sibling best-effort on any failure (write, sync, or rename).
4. Return `Ok([frame.width, frame.height])`.

### 3.3 RAII `FirstFrameDumper`

```rust
const FIRST_FRAME_POLL_SLICE: Duration = Duration::from_millis(25);

pub(crate) struct FirstFrameDumper {
    frame_sink: Arc<FrameSink>,
    output_path: PathBuf,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<FirstFrameDumpOutcome>>,
    worker: Option<std::thread::JoinHandle<()>>,
}
```

Lifecycle and concurrency design:

- **`FirstFrameDumper::spawn(frame_sink: Arc<FrameSink>, output_path: PathBuf) -> Result<Self>`**:
  - Creates `stop = Arc::new(AtomicBool::new(false))` and `state = Arc::new(Mutex::new(FirstFrameDumpOutcome::default()))`.
  - Spawns a named background thread (`"nyxia-first-frame-dump"`):
    ```rust
    loop {
        if let Some(frame) = sink.wait_for_frame(1, FIRST_FRAME_POLL_SLICE) {
            record_first_frame_attempt(&path, &sink, &frame, &state);
            return; // At most one dump attempt (first frame only).
        }
        if stop.load(Ordering::Acquire) {
            return;
        }
    }
    ```
  - Because `wait_for_frame` blocks on `FrameSink`'s `Condvar`, the thread wakes **immediately** (microseconds) when the guest calls `Present` for frame #0, encodes it, calls `sync_all`, and renames it into place **before** the guest can hit a fatal exception milliseconds later.
  - Because the watcher exits right after attempting frame #0 (or within `<= 25 ms` after `stop` is set), CPU overhead while waiting is negligible and shutdown latency is bounded to `<= 25 ms` (well inside the existing `2000 ms` `LAST_TIMEOUT_PHASE_MS` test budget).
  - If `std::thread::Builder::spawn` fails (unlikely OS resource failure), record the error non-fatally in `FirstFrameDumpOutcome` or return `Err` cleanly; preferring returning `Err` from `spawn` only if requested fails fast without leaking, or falling back to a post-run synchronous snapshot. Since the plan favors simplicity and no silent loss, return `Result<Self>` from `spawn` and surface the error non-fatally via `outcome.error` inside `boot_cli` if spawning fails.
- **`record_first_frame_attempt(path, sink, frame, state)`**:
  - Runs outside the `state` mutex during PNG encode and disk I/O so readers never block on I/O.
  - Calls `write_frame_png_atomic(path, frame)`.
  - Locks `state` (poison-safe `.unwrap_or_else(|p| p.into_inner())`):
    - Updates `frames_presented = sink.frame_count()`.
    - On `Ok(dims)`: sets `first_frame_dumped = true`, `first_frame_dimensions = Some(dims)`, `error = None`.
    - On `Err(err)`: sets `first_frame_dumped = false`, `first_frame_dimensions = None`, `error = Some(format!("{err:#}"))`.
- **`finish(&mut self) -> FirstFrameDumpOutcome`** (idempotent):
  1. Sets `self.stop.store(true, Ordering::Release)`.
  2. If `let Some(handle) = self.worker.take()`, joins it cleanly (`let _ = handle.join()`).
  3. Checks current `outcome`: if `!outcome.first_frame_dumped && outcome.error.is_none()`, performs **one final synchronous check** `if let Some(frame) = self.frame_sink.first_frame()` and calls `record_first_frame_attempt(...)`. This eliminates the race where frame #0 was published in the window between the watcher's last timeout return and `stop.store(true)` (and still retains frame #0 even when frame #1 arrives back-to-back; see §9).
  4. Refreshes `outcome.frames_presented = self.frame_sink.frame_count()` so it reflects all frames presented up to probe finish/timeout.
  5. Returns a cloned `FirstFrameDumpOutcome`.
- **`impl Drop for FirstFrameDumper`**:
  - Sets `self.stop.store(true, Ordering::Release)` and joins `self.worker.take()` if not already joined.
  - Guarantees zero leaked watcher threads on early `?` returns or panics.
  - **Note on timeout path:** On `BootStage::Entry` timeout, `finish()` is called explicitly using the cloned `Arc<FrameSink>` (never touching forgotten `ctx` or `_d3d_guard`), so any frame presented right up to the timeout deadline is still flushed and joined before returning `TIMEOUT`.
- **Single-attempt invariant:** If writing frame #0 fails (e.g., unwritable directory or disk full), `outcome.error` is set to `Some(...)`, so `finish()` does **not** retry the failing write a second time.
- **Zero-frame invariant:** When `frame_sink.frame_count() == 0`, neither `record_first_frame_attempt` nor `fs::create_dir_all` is ever called; `<PATH>` is not created and any non-existent parent directory is not created.

### 3.4 Wiring into `run_boot_probe_with_facts` & `run_boot_probe_cli`

- Keep existing `run_boot_probe(...)` (7 args) and `run_boot_probe_with_facts(...)` (7 args) signatures unchanged as thin wrappers passing `dump_first_frame = None` and a local dummy outcome slot.
- Add internal `run_boot_probe_with_facts_and_dump(..., dump_first_frame: Option<&Path>, dump_outcome: &mut FirstFrameDumpOutcome) -> Result<(String, BootProbeFacts)>`:
  - After `d3d_ctx` initialization and cloning `frame_sink`:
    ```rust
    let mut first_frame_dumper = match (frame_sink.as_ref(), dump_first_frame) {
        (Some(sink), Some(out_path)) => {
            match FirstFrameDumper::spawn(Arc::clone(sink), out_path.to_path_buf()) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    dump_outcome.error = Some(format!("spawn first-frame dumper: {err}"));
                    None
                }
            }
        }
        _ => None,
    };
    ```
  - Note: Also ensure a `Drop` guard or explicit `finalize_dump` updates `*dump_outcome` on **every** exit path (including `Err` from `load_module`, missing entry point, `call_entry_u64`, or worker disconnect). Putting a tiny `finalize` call right before returning `Ok` AND inside an early-return helper (or storing `Arc<Mutex<FirstFrameDumpOutcome>>` directly in `run_boot_probe_cli`'s slot via a scope guard) guarantees even `?` early returns populate `*dump_outcome` accurately after joining the watcher!
  - On `Ok`:
    - If `let Some(mut dumper) = first_frame_dumper.take()`, `*dump_outcome = dumper.finish()`.
    - Else if `let Some(sink) = frame_sink.as_ref()`, `dump_outcome.frames_presented = sink.frame_count()`.
    - **Note for `BootStage::Init` / `Entry`:** When `dump_first_frame.is_some()`, append one concise privacy-safe line to the human-readable report (Normal/Verbose):
      - If `first_frame_dumped`: `First Frame Dump: SAVED ({w}x{h}, frames_presented={n})\n`
      - Else if `let Some(err) = &dump_outcome.error`: `First Frame Dump: ERROR ({err})\n`
      - Else: `First Frame Dump: NONE (0 frames presented)\n`
    - When `dump_first_frame.is_none()`, append **nothing** to the report so default `--boot-probe` output remains 100% byte-for-byte identical.
  - On `Err` in `run_boot_probe_cli`:
    - Build `BootProbeSummary::error(...)`, then copy `frames_presented`, `first_frame_dumped`, and `first_frame_dimensions` from `dump_outcome` (never `error` text or host paths).
    - If `let Some(dump_err) = &dump_outcome.error`, attach non-fatal context (`err = err.context(format!("non-fatal --dump-first-frame error: {dump_err}"))`) so the original probe error remains the primary cause.
  - On `Ok` in `run_boot_probe_cli` with `BootVerbosity::Quiet` and a non-fatal `dump_outcome.error`:
    - Do not alter the single-line `[nyxia-boot]` stdout line; write a single warning line to stderr (`eprintln!("[nyxia-boot] warning: --dump-first-frame failed: {dump_err}")`) so automation parsing stdout still gets exactly one machine-readable line and humans/logs still see the I/O error.

---

## 4. Summary & Report Integration (`crates/nyxia-app/src/boot_summary.rs`)

### 4.1 Additive, backward-compatible `BootProbeSummary` fields (schema v1)

Keep `BOOT_SUMMARY_SCHEMA_VERSION = 1` and append three privacy-safe additive fields at the **end** of `BootProbeSummary` (after `d3d12`), each annotated with `#[serde(default)]` so older v1 JSON files continue to deserialize cleanly:

```rust
    /// Total frames presented to the DXGI frame sink during the probe.
    #[serde(default)]
    pub(crate) frames_presented: u64,
    /// Whether `--dump-first-frame` successfully persisted frame #0 as a valid PNG.
    #[serde(default)]
    pub(crate) first_frame_dumped: bool,
    /// Pixel dimensions `[width, height]` of the dumped first frame, or `null` if none was dumped.
    #[serde(default)]
    pub(crate) first_frame_dimensions: Option<[u32; 2]>,
```

- **Privacy invariant:** Never serialize host filesystem paths (`--dump-first-frame` path, temp sibling path) or dump error strings into `BootProbeSummary` JSON or `[nyxia-boot]` stdout lines.
- `BootProbeSummary::error(...)` initializes `frames_presented: 0`, `first_frame_dumped: false`, `first_frame_dimensions: None`; `run_boot_probe_cli` overlays the actual `FirstFrameDumpOutcome` counters if a frame was captured before the error.

### 4.2 Stdout rendering

- **`BootVerbosity::Normal`:** Unchanged byte-for-byte when `--dump-first-frame` is omitted. When `--dump-first-frame` is supplied, the report includes the single `First Frame Dump: ...` line described in §3.4.
- **`BootVerbosity::Quiet`:** `quiet_summary_line` stays **byte-for-byte unchanged** (`[nyxia-boot] stage=... status=...[ exit_code=...] timeout_ms=... elapsed_ms=...\n`).
- **`BootVerbosity::Verbose`:** Append ` frames_presented=<u64> first_frame_dumped=<bool>` (and ` first_frame_dims=<w>x<h>` when `first_frame_dimensions` is `Some([w, h])`) after `hle_recent_calls_retained=<usize>`. All existing fields remain in exact original order.

### 4.3 Shared atomic byte writer (`boot_summary.rs`)

- Rename/generalize `summary_temp_sibling_path` / `open_unique_summary_temp` into `temp_sibling_path` / `open_unique_temp(path, file_name, flag_name)`.
- Add:
  ```rust
  pub(crate) fn write_bytes_atomic(
      path: &Path,
      bytes: &[u8],
      flag_name: &str,
      sync_before_rename: bool,
  ) -> Result<()>
  ```
  - Checks `path.file_name()` non-empty and no trailing path separator -> `bail!("{flag_name} path must name a file")`.
  - Creates missing non-empty parent dirs via `fs::create_dir_all`.
  - Creates unique temp sibling with `create_new(true)` (bounded 32 attempts).
  - Writes all bytes; if `sync_before_rename`, calls `tmp_file.sync_all()`.
  - Drops `tmp_file`, then calls `fs::rename(&tmp_path, path)`.
  - On any error in write, sync, or rename, removes `tmp_path` best-effort and returns error with `{flag_name}` context.
- `write_summary_json` delegates to `write_bytes_atomic(path, json.as_bytes(), "--probe-summary-json", false)` (preserving exact existing error strings).
- `write_frame_png_atomic` delegates to `write_bytes_atomic(path, &png, "--dump-first-frame", true)`.

---

## 5. File-Touch Matrix

| Path | Status | Planned changes |
|---|---|---|
| `designs/boot-probe-dump-first-frame-plan.md` | Created | This plan. |
| `crates/nyxia-app/src/main.rs` | Modified | Add `--dump-first-frame <PATH>` to `Cli`, validation in `validate_cli` (requires `--boot-probe`, rejects empty/trailing-sep/existing-dir paths), forward to `BootProbeCliOptions`, unit tests & `--help` assertion. |
| `crates/nyxia-app/src/boot_summary.rs` | Modified | Extract `write_bytes_atomic` (with optional `sync_all` + trailing-separator check), add 3 additive `#[serde(default)]` fields to `BootProbeSummary`, update `verbose_diagnostic_line`, update schema/footer tests, add `write_bytes_atomic` sync/error tests. |
| `crates/nyxia-app/src/boot_cli.rs` | Modified | Add `FirstFrameDumpOutcome`, `write_frame_png_atomic`, RAII `FirstFrameDumper` (25 ms `wait_for_frame`, private stop flag, `finish()` final snapshot check, idempotent `Drop`), `run_boot_probe_with_facts_and_dump`, report/summary/stderr error integration, update `BootProbeCliOptions` test sites & verbose assertions, add unit tests. |
| `crates/nyxia-app/tests/boot_probe_cli.rs` | Modified | Add child-process tests for `--dump-first-frame` validation rejections and `--stage map --dump-first-frame <PATH>` (no file created, JSON fields `0`/`false`/`null`). |
| `crates/nyxia-d3d12/src/dxgi.rs` | Modified (post-review) | Opt-in immutable `first_frame` retention (`enable_first_frame_capture`, `first_frame`) on `FrameSink` plus unit test; see §9. (Rest of `crates/nyxia-d3d12/**` untouched.) |
| `crates/nyxia-app/src/headless_png.rs` | **Untouched** | Reuses existing `encode_rgba_png` as-is. |
| `crates/nyxia-hle/**` | **Untouched** | No changes required. |
| `Cargo.toml`, `Cargo.lock`, `crates/nyxia-app/Cargo.toml`, `THIRD_PARTY.md` | **Untouched** | Zero new dependencies (`image` PNG decode + `headless_png::encode_rgba_png` already present). |
| `AGENTS.md`, `README.md`, `tools/privacy_scan.py` | **Untouched** | Out of scope. |

---

## 6. Invariants & Failure/Refusal Matrix

| Condition / Failure Mode | Expected Behavior |
|---|---|
| `--dump-first-frame` without `--boot-probe` | `validate_cli` returns `"--dump-first-frame requires --boot-probe"`; nonzero exit; no file created. |
| `--dump-first-frame ""` or root `/` or trailing `/` or `\` | `validate_cli` returns `"--dump-first-frame path must name a file"`; nonzero exit; no file created. |
| `--dump-first-frame <existing-dir>` | `validate_cli` returns `"--dump-first-frame path must name a file, not a directory"`; nonzero exit. |
| `--boot-probe --dump-first-frame` omitted | Byte-for-byte identical Normal stdout report; summary JSON includes `frames_presented`, `first_frame_dumped: false`, `first_frame_dimensions: null`. |
| `--stage map` or `cpu_only_hle` fallback with `--dump-first-frame <PATH>` | No watcher spawned; no parent dir or file created; `frames_presented: 0`, `first_frame_dumped: false`, `first_frame_dimensions: null`. |
| Guest presents frame #0 and then faults/aborts milliseconds later | Watcher wakes immediately via `FrameSink`'s `Condvar`, encodes RGBA8 PNG, writes temp sibling, calls `sync_all`, and renames atomically into `<PATH>` while the guest is still running. |
| Guest presents frame #0 right before exit/timeout/error | `FirstFrameDumper::finish()` joins the watcher and runs one final synchronous `frame_sink.latest_frame()` check; PNG is persisted and summary JSON accurately records `frames_presented`, `first_frame_dumped: true`, `first_frame_dimensions: [w, h]`. |
| Guest presents multiple frames (#0, #1, #2, ...) | Watcher exits after persisting the first frame it observes; `frames_presented` reflects the total `frame_sink.frame_count()` at probe completion. |
| 0 frames presented (`EXITED`, `TIMEOUT`, or `ERROR`) | `<PATH>` is not created; missing parent dirs are not created; watcher exits within `<= 25 ms` and joins cleanly with zero thread leak. |
| Malformed `PresentedFrame` (0 width/height, overflow, wrong `rgba8.len()`) | Rejected before encoding with descriptive non-fatal error in `outcome.error`; no panic, no file created. |
| Dump I/O error (parent is a regular file, destination becomes a dir, unwritable dir) | Non-fatal: probe still completes; temp sibling cleaned up best-effort; `first_frame_dumped: false`; error surfaced in Normal/Verbose report line (or stderr warning in Quiet / context on probe `Err`); never leaks into privacy-safe JSON or `[nyxia-boot]` stdout. |
| Entry `TIMEOUT` with active watcher | `frame_sink.request_stop()` is **never** called (detached guest worker unaffected); watcher stops via private `AtomicBool` within `<= 25 ms` and joins without touching forgotten `ctx` or `_d3d_guard`. |
| Older v1 summary JSON deserialized | `#[serde(default)]` populates `frames_presented: 0`, `first_frame_dumped: false`, `first_frame_dimensions: None`. |

---

## 7. Synthetic Test Matrix

### 7.1 `crates/nyxia-app/src/main.rs`

- `cli_validates_dump_first_frame_flag`:
  - Rejected without `--boot-probe` (bare, `--dry-run-boot`, `--bench`) with exact message `"--dump-first-frame requires --boot-probe"`.
  - Rejected for empty path, root path, trailing `/` (and trailing `\` on Windows / cross-platform byte check), and an existing temp directory.
  - Accepted with `--boot-probe title.szvd --dump-first-frame frame0.png` (and `--stage map|init|entry`).
- `cli_help_documents_new_flags`: extend assertion to check `text.contains("--dump-first-frame")`.

### 7.2 `crates/nyxia-app/src/boot_summary.rs`

- Update `summary_json_schema_statuses_and_key_order` to assert the 3 new additive keys (`first_frame_dimensions`, `first_frame_dumped`, `frames_presented`) appended in exact order after `d3d12`, plus `#[serde(default)]` backward-compatibility deserialization of a legacy v1 JSON object lacking those 3 keys.
- Update `rendering_normal_quiet_verbose_and_error` to assert the unchanged `quiet_summary_line` and updated `verbose_diagnostic_line` (both with `first_frame_dimensions: None` and `Some([64, 32])`).
- Verify `write_bytes_atomic` rejects trailing separators, syncs/renames cleanly when `sync_before_rename = true`, and leaves no leftover temp sibling on failure.

### 7.3 `crates/nyxia-app/src/boot_cli.rs`

- `first_frame_dumper_captures_exact_rgba_png_even_if_guest_fails_after_present`:
  - Create a synthetic `FrameSink` and `FirstFrameDumper::spawn(Arc::clone(&sink), out_path)`.
  - Publish a synthetic `4x3` (or `8x4`) `PresentedFrame` with distinct known RGBA8 pixels (including non-255 alpha values to confirm no premultiplication/channel swap).
  - Wait until the PNG appears on disk **before** calling `finish()` (proving immediate crash-resilient capture while the simulated guest is still running or sleeping before a fault!).
  - Publish a second frame with different pixels, then call `dumper.finish()`.
  - Assert `outcome.first_frame_dumped == true`, `outcome.first_frame_dimensions == Some([w, h])`, `outcome.frames_presented == 2`, `outcome.error.is_none()`.
  - Decode `out_path` via `image::load_from_memory_with_format(..., ImageFormat::Png)` -> `.to_rgba8()` and assert exact pixel-for-pixel equality with **frame #0** (not frame #1).
  - Assert no `.tmp-` sibling files remain.
- `first_frame_dumper_zero_frames_creates_no_file_and_joins_cleanly`:
  - Spawn `FirstFrameDumper` targeting a non-existent nested path `tmp/nested/frame0.png`.
  - Do not publish any frame; call `dumper.finish()` and measure elapsed time (well under 1 s).
  - Assert `outcome.frames_presented == 0`, `outcome.first_frame_dumped == false`, `outcome.first_frame_dimensions.is_none()`, `outcome.error.is_none()`.
  - Assert neither `out_path` nor `tmp/nested` was created.
- `first_frame_dumper_rejects_malformed_frame_and_handles_atomic_write_error`:
  - Malformed frame (`width == 0` or mismatched `rgba8.len()`) -> `outcome.first_frame_dumped == false`, `outcome.error.is_some()`, target absent.
  - Parent path is a regular file -> `outcome.first_frame_dumped == false`, `outcome.error.is_some()`, target absent, no partial temp file.
  - Target path is an existing directory -> `outcome.first_frame_dumped == false`, `outcome.error.is_some()`, directory intact, no leftover `.tmp-` sibling.
- `first_frame_dumper_drop_stops_and_joins_without_finish`:
  - Spawn dumper, publish nothing, drop it immediately; verify prompt return and no file created.
- Update existing `boot_probe_cli_map_summary_and_verbosity` and `boot_probe_summary_status_mapping_renders_all_terminal_states` assertions for the 3 new JSON fields and updated verbose footer.

### 7.4 `crates/nyxia-app/tests/boot_probe_cli.rs`

- Child-process test with synthetic archive exported via `--export-bench`:
  - `--boot-probe <archive> --stage map --dump-first-frame <tmp/absent/frame0.png> --probe-summary-json <summary.json>`: exits 0, PNG path does not exist (and `tmp/absent` was not created), JSON has `frames_presented == 0`, `first_frame_dumped == false`, `first_frame_dimensions.is_null()`, raw JSON excludes host temp path.
  - `--dump-first-frame frame0.png` without `--boot-probe`: exits nonzero with `--dump-first-frame requires --boot-probe` on stderr.
  - `--boot-probe <archive> --dump-first-frame <existing_dir>`: exits nonzero cleanly without panicking.

---

## 8. Formal-Soundness & Verification Checklist

- [ ] Zero edits outside `crates/nyxia-app/{src/main.rs,src/boot_cli.rs,src/boot_summary.rs,tests/boot_probe_cli.rs}` and `designs/boot-probe-dump-first-frame-plan.md`.
- [ ] Zero changes to `crates/nyxia-d3d12/**`, `Cargo.toml`, `Cargo.lock`, or `THIRD_PARTY.md`.
- [ ] Zero calls to `frame_sink.request_stop()` from `FirstFrameDumper`.
- [ ] Zero panics on malformed frame dimensions or invalid/unwritable filesystem paths.
- [ ] Zero leaked threads on normal exit, timeout, early `?` error, or drop.
- [ ] Zero host paths or dump error strings in `BootProbeSummary` JSON or `[nyxia-boot]` stdout lines.
- [ ] Verification gate (run by Author under local `cpu-heavy.lock`):
  - `cargo fmt --all -- --check`
  - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
  - `cargo check --workspace --all-targets`
  - `cargo test --workspace`
  - `python3 -I tools/privacy_scan.py --self-test`
  - `python3 -I tools/privacy_scan.py .`

---

## 9. Post-Review Addendum (Pullfrog P1/P2 Fixes)

The original plan avoided modifying `crates/nyxia-d3d12/**` and used `frame_sink.latest_frame()` as the fallback snapshot. During PR review, three refinements were applied with explicit coordinator approval:

1. **Opt-in immutable frame #0 retention (`crates/nyxia-d3d12/src/dxgi.rs` + `crates/nyxia-app/src/boot_cli.rs`):** Added `FrameSink::enable_first_frame_capture(&self)` and `FrameSink::first_frame(&self) -> Option<Arc<PresentedFrame>>`, capturing frame #0 immutably on the `0 -> 1` publish transition only when opted in (default disabled keeps GUI memory footprint unchanged). `FirstFrameDumper` enables capture before guest execution and reads `first_frame()` in both the watcher and `finish()`, guaranteeing frame #0 is persisted even if frame #1 is published back-to-back.
2. **Sanitized dump error strings (`crates/nyxia-app/src/boot_cli.rs`):** `sanitize_dump_error` maps dump failures to allowlisted privacy-safe categories (`--dump-first-frame I/O error (<ErrorKind>)` or fixed validation/collision strings) so raw host file and temp sibling paths never appear in `First Frame Dump: ERROR (...)` stdout lines, Quiet stderr warnings, or error context.
3. **Accurate `NONE` counter (`crates/nyxia-app/src/boot_cli.rs`):** Extracted `format_first_frame_dump_line` so the `NONE` fallback prints the actual `frames_presented` count instead of a hardcoded `0`.
