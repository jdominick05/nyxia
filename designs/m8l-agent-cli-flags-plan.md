# M8L Plan: Agent-friendly boot-probe CLI flags (verbosity, `--trace-d3d12`, structured summary JSON)

- Issue: #138
- Branch: `feat/138-m8l-agent-cli-flags`
- Base: `main` at `27ec613`
- Scope: `crates/nyxia-app` only (`src/main.rs`, `src/boot_cli.rs`, new `src/boot_summary.rs`, new `tests/boot_probe_cli.rs`) plus this plan.
- Clean-room: all tests and fixtures are synthetic clean-room PE32+ images or the repo's existing bundled clean-room bench archive; no third-party emulator/runtime content, title names, archive names, machine paths, session IDs, raw live logs, or raw live addresses appear in this plan, code, tests, or JSON output.

---

## 1. Read-only findings at base `27ec613`

### 1.1 Existing CLI and boot-probe flow

- `crates/nyxia-app/src/main.rs` defines `struct Cli` with clap derive and `validate_cli(&Cli) -> Result<()>`. Existing mode mutual exclusion counts `--smoke`, `--homebrew-demo`, `--homebrew-3d-demo`, `--bench`, `--export-bench`, `--dump-ui-png`, `--audit-imports`, `--dry-run-boot`, `--boot-probe`. `--trace-hle` already requires `--boot-probe`; `--stage`/`--timeout-ms` require `--boot-probe`; `--json-report` requires `--bench`.
- `main()` calls `attach_parent_console_if_cli()`, parses `Cli`, runs `validate_cli(&cli)?`, then dispatches modes. The `--boot-probe` branch computes `stage` (default map), `timeout_ms` (default 5000), calls `boot_cli::run_boot_probe(...)`, then writes the returned report to locked stdout via `write_report_and_flush`.
- `crates/nyxia-app/src/boot_cli.rs` `run_boot_probe` has hooks for state already available in scope:
  - `BootStage::{Map, Init, Entry}`, `timeout_ms`, `entry_path` (resolved normalized VFS-internal path, never the host archive path), `gpu_note` (Vulkan adapter or CPU-only fallback), and stage terminal arms:
    - Map: no `Status:` line today; succeeds after `session.shutdown()`.
    - Init: writes `Status: INIT_OK (clean detach)`.
    - Entry: `Ok(Ok(res))` writes `Entry Exit Code: {res.exit_code}` and `Status: EXITED`; timeout arm writes `Status: TIMEOUT after {timeout_ms} ms`, appends thread summary and recent HLE calls, then intentionally forgets `_d3d_guard`/`ctx` and drops `_kernel_guard`.
  - `HleTraceStderrGuard` toggles `nyxia_hle::set_hle_trace_stderr`; `clear_hle_trace` is called only when `trace_hle` is true; recent-call append uses `nyxia_hle::recent_hle_calls(32)`.
  - `DiagnosticVehGuard` (`veh` module, `cfg(all(windows, target_arch = "x86_64"))`) resets `HOST_FAULT_LOG_COUNT`, installs a vectored exception handler, and logs `[nyxia-veh] guest fault ...` or `[nyxia-veh] host/external fault ...` to stderr. `HOST_FAULT_LOG_COUNT` counts host/external fatal faults for which a log slot was claimed, capped at 4. Guest-module faults (`lookup_module_base_for_pc(rip).is_some()`) are logged regardless of fatal/non-fatal code and do not consume the host slot. `EXCEPTION_BREAKPOINT` is a recognized fault name and is logged as a guest fault when inside a guest module, then handler returns `EXCEPTION_CONTINUE_SEARCH`.
- `crates/nyxia-app/src/bench.rs` `--json-report` pattern: `serde::{Serialize, Deserialize}` structs, `serde_json::to_string_pretty`, create parent directory if non-empty, `fs::write`, print summary lines to stdout. `serde` and `serde_json` are already workspace dependencies of `nyxia-app` (`crates/nyxia-app/Cargo.toml`), so no dependency edits are needed.
- `crates/nyxia-app/src/config.rs` is portable GUI config; no shared logger exists. Log output in boot probe comes from: report string on stdout, `eprintln!` in `nyxia-hle` (`[nyxia-hle]`) and `nyxia-d3d12` (`[nyxia-d3d12]`), and VEH direct `WriteFile` to stderr (`[nyxia-veh]`).

### 1.2 Trace enablement and init order

- `crates/nyxia-d3d12/src/trace.rs` `d3d12_trace_enabled()` caches once per process in `static ENABLED: OnceLock<bool>` and returns `std::env::var_os("NYXIA_TRACE_D3D12").is_some()`. The value is not interpreted (presence-only; even `NYXIA_TRACE_D3D12=0` enables). Every trace helper starts with `if !d3d12_trace_enabled() { return; }`; emitted lines are bounded per-process caps (64/128 or per-slot bitmasks) and go directly to stderr via `eprintln!`.
- `crates/nyxia-d3d12/src/exports.rs` `D3D12RuntimeContext::new` / `with_virtual_allocation_query` / `enter` only construct/register context; they do not read the trace env. Trace emitters run from D3D12 COM thunks/export functions when guest code calls them, both on the main probe thread (`stage init`) and on the `nyxia-guest-entry` worker thread (`stage entry`).
- Therefore setting `NYXIA_TRACE_D3D12=1` in `main` immediately after parsing/validation, before dispatch and before any `init_d3d12_runtime` or worker thread spawn, is inherited and visible to every later trace call: env is process-global, the `OnceLock` is first initialized lazily on a trace helper call, and all runtime/worker initialization happens later. `stage map` never constructs `D3D12RuntimeContext` or calls trace helpers, so no D3D12 lines are produced there regardless of env/flag.
- `crates/nyxia-hle/src/trace.rs` exposes `recent_hle_calls(limit)` (ring capacity 256, returns up to `limit`; `recent_hle_calls(usize::MAX).len()` returns retained ring length), `clear_hle_trace`, `set_hle_trace_stderr`, `hle_trace_stderr_enabled`. There is no separate total-call counter and `nyxia-d3d12` exposes no trace-line counter; see §5.4 for the fields this slice therefore omits.

### 1.3 Edition / env safety

- Workspace edition is 2024, MSRV 1.88 (`Cargo.toml`). In Rust 2024 `std::env::set_var` is unsafe because mutating process env concurrently with other threads is unsound. `main` is single-threaded at the chosen point: `attach_parent_console_if_cli` only calls Win32 handle/console queries, `Cli::parse`/`validate_cli` spawn no threads, and no runtime or worker thread exists yet. The only new `unsafe` block will be `set_var` inside a safe wrapper with a `// SAFETY:` comment documenting this precondition.

---

## 2. CLI flag table and validation

### 2.1 New flags (exact names, types, semantics)

| Flag | Clap field / type | Requires | Conflicts | Default | Semantics |
|---|---|---|---|---|---|
| `--trace-d3d12` | `trace_d3d12: bool` (`#[arg(long = "trace-d3d12")]`) | `--boot-probe` (any stage) | none | `false` | Equivalent to setting `NYXIA_TRACE_D3D12=1` before runtime/thread initialization. In `main`, after `validate_cli`, `apply_d3d12_trace_env` sets `NYXIA_TRACE_D3D12=1` when flag is true and the var is absent, then reports effective presence (`var_os("NYXIA_TRACE_D3D12").is_some()`). Value-less flag; `--trace-d3d12=1` is a clap error. Map stage is accepted for consistency with `--trace-hle` and env equivalence, but emits no D3D12 trace lines because no D3D12 runtime is created; summary still reports `d3d12.trace_enabled`. Rejected for all non-boot-probe modes (`--smoke`, demos, `--bench`, `--export-bench`, `--dump-ui-png`, `--audit-imports`, `--dry-run-boot`, bare GUI). |
| `--verbose` / `-v` | `verbose: bool` (`#[arg(short = 'v', long = "verbose")]`) | `--boot-probe` | `--quiet` | `false` | Renders existing full report verbatim plus one appended `[nyxia-boot] diagnostic ...` footer line (§4.2). Does **not** implicitly enable `--trace-hle` or `--trace-d3d12`. |
| `--quiet` / `-q` | `quiet: bool` (`#[arg(short = 'q', long = "quiet")]`) | `--boot-probe` | `--verbose` | `false` | Renders only one `[nyxia-boot] stage=... status=... [exit_code=...] timeout_ms=... elapsed_ms=...` stdout line (§4.2). On probe `Err`, prints the `[nyxia-boot] ... status=ERROR ...` line, then returns the original error. Suppresses report body on stdout only; explicit trace flags still emit their stderr lines. |
| `--probe-summary-json <PATH>` | `probe_summary_json: Option<PathBuf>` (`#[arg(long = "probe-summary-json", value_name = "PATH")]`) | `--boot-probe` | none | `None` | Writes deterministic privacy-safe summary JSON (§5) atomically to `PATH`, creating non-empty parent dirs. Does not alter stdout content. Written on completed runs and on probe `Err` (`status: "ERROR"`). On Ok path, JSON write happens before stdout; write failure returns error and suppresses stdout. On Err path, write failure returns the probe error with added context. |

Explicitly **not added**: `--log-file` (decision and rationale in §4.3). `--help` docs come from the `///` doc comments on each `Cli` field; no README/AGENTS edits.

### 2.2 `validate_cli` rules (added after existing checks, exact messages)

1. `if cli.verbose && cli.quiet { bail!("--verbose and --quiet are mutually exclusive"); }`
2. `if (cli.verbose || cli.quiet) && cli.boot_probe.is_none() { bail!("--verbose and --quiet require --boot-probe"); }`
3. `if cli.trace_d3d12 && cli.boot_probe.is_none() { bail!("--trace-d3d12 requires --boot-probe"); }`
4. `if cli.probe_summary_json.is_some() && cli.boot_probe.is_none() { bail!("--probe-summary-json requires --boot-probe"); }`

All existing validation (mode mutual exclusion, `--device`/`--validation` requirement, `--dump-png`, `--dump-dir`/`--json-report`, `--entry`, `--stage`, `--timeout-ms` positive/require, `--trace-hle` require) stays byte-for-byte in behavior and order. `--probe-summary-json` with `--bench` is rejected by rule 4 (bench continues to use `--json-report`). New clap fields default `false`/`None`, so invocations without new flags parse and validate identically.

`main` flow additions:
- `mod boot_summary;`
- After `validate_cli(&cli)?`: `let d3d12_trace_enabled = boot_summary::apply_d3d12_trace_env(cli.trace_d3d12);` (called once on main thread before any dispatch/runtime/worker spawn).
- Boot-probe branch builds `BootVerbosity` (`Quiet` if `cli.quiet`, else `Verbose` if `cli.verbose`, else `Normal`), builds `boot_cli::BootProbeCliOptions` including `d3d12_trace_enabled`, locks stdout, and returns `boot_cli::run_boot_probe_cli(&opts, &mut lock)`.

---

## 3. Precedence, env, and state behavior

### 3.1 Verbosity / trace precedence

- Verbosity is a three-value presentation setting: `Normal` (default), `Quiet`, `Verbose`; `Quiet` and `Verbose` are mutually exclusive via `validate_cli`, so there is no precedence ambiguity.
- Verbosity changes only stdout rendering for `--boot-probe`; it never changes probe inputs, trace flags, stderr output, or JSON content (except that JSON is the same schema in all verbosity modes).
- `--trace-hle` semantics are unchanged from today: clear ring at probe start, `HleTraceStderrGuard` echoes `[nyxia-hle]` to stderr, and recent calls (up to 32) are appended to the report on Init/Entry (timeout already appends once and must not duplicate). Quiet hides the appended report body from stdout but stderr echo and JSON `hle.recent_calls_retained`/`trace_requested` still reflect it. Verbose prints the full report, including the recent-calls section when `--trace-hle` is set.
- `--trace-d3d12` is independent of verbosity and of `--trace-hle`; it only affects process env (and therefore `[nyxia-d3d12]` stderr lines from D3D12 helpers) and the `d3d12.trace_enabled` JSON field. Explicit env `NYXIA_TRACE_D3D12` present without the flag keeps existing behavior and makes `d3d12.trace_enabled` true. Presence-only env semantics are unchanged (the CLI sets `"1"`; the value is not interpreted).

### 3.2 Summary JSON write ordering

1. Record `started = Instant::now()`.
2. Run probe internals (`run_boot_probe_with_facts`).
3. Compute `elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)`.
4. On Ok: build `BootProbeSummary`, then if `summary_json` is `Some`, call `write_summary_json` (create parents, pretty JSON + trailing newline, temp sibling, rename). Only after successful JSON write, render stdout for verbosity and write+flush via existing `write_report_and_flush`.
5. On Err: build `BootProbeSummary::error(...)`; if `summary_json` is `Some`, attempt `write_summary_json` (if that also fails, return `err.context(...)` so probe failure is not masked); if `Quiet`, write the ERROR line to stdout and flush; return `err`. Normal/Verbose write nothing to stdout on Err (matches existing default behavior).

---

## 4. Output contract

### 4.1 Default (backward compatibility)

- No new flags, traces, or JSON: stdout is the exact existing `report` string from `run_boot_probe` (byte-identical, including map report, init status line, entry exit code/status line, timeout status/thread summary/recent-calls section and their order/trailing newlines). Existing `Status:` strings and all existing report lines are unchanged. Default `--probe-summary-json` (if supplied) adds only the file side effect; stdout remains the exact report.
- Existing stderr behavior is unchanged: `[nyxia-veh]` VEH lines, `[nyxia-hle]` trace echo only with `--trace-hle`, `[nyxia-d3d12]` lines only when D3D12 tracing is enabled (flag or env), clap errors on invalid flags, and `Error: ...` from `main` on returned errors.

### 4.2 Quiet and verbose exact formats

All new status/summary lines use the stable prefix `[nyxia-boot]`. Field order is fixed. `stage` is `map|init|entry`; `status` is `MAP_OK|INIT_OK|EXITED|TIMEOUT|ERROR`; `gpu_runtime` is `vulkan_1_3|cpu_only_hle|skipped_map_stage|unknown`; booleans render `true|false`; `exit_code=<i32>` appears only when `exit_code` is `Some` (only completed `EXITED` runs).

- **Quiet stdout** (one line, no report body):
  `[nyxia-boot] stage=<stage> status=<status>[ exit_code=<code>] timeout_ms=<u64> elapsed_ms=<u64>\n`
- **Verbose stdout**: existing report verbatim, then if the report is non-empty and does not end with `\n`, one `\n` separator, then exactly one diagnostic line:
  `[nyxia-boot] diagnostic stage=<stage> status=<status>[ exit_code=<code>] timeout_ms=<u64> elapsed_ms=<u64> gpu_runtime=<kind> host_fault_logs=<u32> guest_faults=<u32> guest_breakpoints=<u32> d3d12_trace_enabled=<bool> hle_trace_requested=<bool> hle_recent_calls_retained=<usize>\n`
- **Error path**: `BootProbeSummary::error(stage, timeout_ms, elapsed_ms, trace_hle_requested, d3d12_trace_enabled)` sets `status=ERROR`, `exit_code=None`, `entry=None`, `gpu_runtime=unknown`, `faults=all 0`, `hle.trace_requested` as passed, `hle.recent_calls_retained=0`, `d3d12.trace_enabled` as passed, `schema_version=1`, `stage` requested. Quiet renders the same quiet line (without `exit_code`). Normal/Verbose print nothing to stdout on Err.
- Map/Init status values are new stable summary/quiet identifiers (`MAP_OK`, `INIT_OK`); the existing default report text for Map/Init is not changed (Map keeps its existing lines with no `Status:` line; Init keeps `Status: INIT_OK (clean detach)`).

### 4.3 `--log-file` feasibility decision: omitted

`--log-file <PATH>` is deliberately **not** implemented and is not a clap flag. Rationale: the probe's output spans (a) the returned report written to stdout, (b) `[nyxia-hle]`/`[nyxia-d3d12]` lines emitted with `eprintln!` inside `nyxia-hle`/`nyxia-d3d12`, and (c) `[nyxia-veh]` lines written with Win32 `WriteFile` directly to the stderr handle. Capturing (b) and (c) into an app-owned file without rewriting every emitter in `nyxia-hle`/`nyxia-d3d12` (out of scope and colliding with #135) would require process-global stderr handle/fd redirection with tee semantics across threads/VEH callbacks, which is invasive and fragile on Windows GUI-subsystem builds. A report-only `--log-file` would duplicate stdout and still miss the trace output, i.e., a half-implemented flag. Agents already have `--probe-summary-json <PATH>` for structured outcome/counts and can capture stderr traces via normal shell redirection (`2>`) outside git/scratch. Document this in the PR body; no stub flag.

---

## 5. Structured summary JSON (`--probe-summary-json <PATH>`)

### 5.1 Schema (schema_version 1) and example

Field declaration order in `BootProbeSummary` is the serialization order; `serde_json::to_string_pretty` + trailing `\n`. Example (exited run):

```json
{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 42,
  "timeout_ms": 5000,
  "elapsed_ms": 17,
  "entry": "app.exe",
  "gpu_runtime": "cpu_only_hle",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  }
}
```

Field table:

| Field | JSON type | Source / meaning |
|---|---|---|
| `schema_version` | integer `1` | Constant `BOOT_SUMMARY_SCHEMA_VERSION: u32 = 1`. |
| `stage` | `"map" \| "init" \| "entry"` | Requested `BootStage` (serde snake_case on `BootStage`); default map. |
| `status` | `"MAP_OK" \| "INIT_OK" \| "EXITED" \| "TIMEOUT" \| "ERROR"` | Completed stage result; `ERROR` only on the CLI error path (§3.2). `MAP_OK` is the successful map terminal state (new stable id; existing map report has no status line). |
| `exit_code` | integer or `null` | `Some(res.exit_code)` only for completed `EXITED` entry; `null` for map/init/timeout/error. |
| `timeout_ms` | integer (u64) | Requested timeout value passed to probe (default 5000; validated > 0 by CLI). |
| `elapsed_ms` | integer (u64) | Saturating `durations_ms` from immediately before probe execution through report/facts assembly (before JSON write/render); only nondeterministic numeric field. |
| `entry` | string or `null` | Resolved normalized VFS-internal entry path (`entry_path` from `resolve_entry_executable`, e.g. `bin/app.exe`), same value as report `Entry Executable:`; `null` on `ERROR` (and never the host `.szvd` path). |
| `gpu_runtime` | `"vulkan_1_3" \| "cpu_only_hle" \| "skipped_map_stage" \| "unknown"` | Derived in `boot_cli` from GPU init outcome: `Ok((_ctx, _adapter))` → `vulkan_1_3`; `Err` with `explicit_gpu == false` fallback → `cpu_only_hle`; map stage → `skipped_map_stage`; `ERROR`/unreached → `unknown`. Adapter/driver/error strings are deliberately excluded. |
| `faults.host_fault_logs` | integer (u32) | `HOST_FAULT_LOG_COUNT` snapshot: host/external fatal guest-context faults for which VEH claimed/logged a line, capped at 4; 0 for map/non-Windows/non-x86_64/ERROR. |
| `faults.guest_faults` | integer (u32) | Count of recognized VEH faults at guest module addresses (`lookup_module_base_for_pc(rip).is_some()`) logged by the diagnostic VEH; 0 for map/non-Windows/non-x86_64/ERROR. |
| `faults.guest_breakpoints` | integer (u32) | Subset of `guest_faults` with exception code `EXCEPTION_BREAKPOINT` (`0x8000_0003`); 0 for map/non-Windows/non-x86_64/ERROR. |
| `hle.trace_requested` | boolean | Whether `--trace-hle` was set. |
| `hle.recent_calls_retained` | integer (usize, 0..=256) | `nyxia_hle::recent_hle_calls(usize::MAX).len()` at probe completion (ring buffer capacity 256); 0 on `ERROR`. Ring is process-global; with `--trace-hle` it is cleared at probe start (existing behavior), without it the count still reflects any calls recorded by unconditional recorders in this process. |
| `d3d12.trace_enabled` | boolean | Effective result of `apply_d3d12_trace_env`: true if `--trace-d3d12` was set (after main sets `NYXIA_TRACE_D3D12=1`) or `NYXIA_TRACE_D3D12` was already present in env; false otherwise. Compatibility alias: value equals actual `d3d12_trace_enabled()` presence check given main ordering. |

### 5.2 Status mapping table

| Probe outcome in `boot_cli` | `status` | `exit_code` | `entry` | `gpu_runtime` | `faults` | JSON written |
|---|---|---|---|---|---|---|
| Map succeeds (`session.shutdown()` completes) | `MAP_OK` | `null` | resolved VFS path | `skipped_map_stage` | zeros | yes (if requested) |
| Init succeeds (`Status: INIT_OK (clean detach)`) | `INIT_OK` | `null` | resolved VFS path | `vulkan_1_3` or `cpu_only_hle` | VEH snapshot | yes |
| Entry worker returns exit code | `EXITED` | `Some(code)` | resolved VFS path | `vulkan_1_3` or `cpu_only_hle` | VEH snapshot | yes |
| Entry `recv_timeout` timeout | `TIMEOUT` | `null` | resolved VFS path | `vulkan_1_3` or `cpu_only_hle` | VEH snapshot | yes |
| Any `Err` returned to CLI (open/entry/load/invoke/worker-disconnect/explicit-GPU failure/timeout_ms==0 direct call) | `ERROR` | `null` | `null` | `unknown` | zeros | yes (best effort) |

Note: guest breakpoints/faults are diagnostic events counted in `faults`, not terminal statuses; the existing VEH handler continues searching after logging them, so status remains whatever the probe reaches. A process-terminating native fault that never returns to `main` cannot write JSON; in that case the file is absent and stderr contains the `[nyxia-veh]` lines (documented limitation).

### 5.3 Deterministic atomic write and escaping

- `write_summary_json(path, summary) -> anyhow::Result<()>` in `boot_summary.rs`:
  1. Serialize with `serde_json::to_string_pretty(summary)?`; append `\n`. serde_json guarantees valid JSON escaping for arbitrary `entry` strings (quotes, backslashes, control characters).
  2. If `path.file_name()` is `None` (empty path or root/directory-like trailing component with no name), bail with clear error `--probe-summary-json path must name a file` (path display only in error text/stderr, never inside JSON).
  3. Determine parent (`path.parent()`); if non-empty and does not exist, `fs::create_dir_all(parent)` with context error.
  4. Temp sibling path in same parent directory: `.<file_name>.tmp-<pid>` (same filesystem so rename is atomic; single CLI write per process). `fs::write(&tmp, bytes)` with context error; on write failure remove temp best-effort and return error.
  5. `fs::rename(&tmp, path)`; on failure remove temp best-effort and return error. On success target is either old complete file or new complete file, never partial. Existing destination file is replaced atomically by rename semantics on Windows/Linux.
- Errors bubble to CLI as nonzero exit and stderr message; on Ok path JSON failure prevents stdout write; on Err path probe error returned with write-failure context. No panic for unwritable path, no leftover temp on failure (best effort), and no JSON output when `--probe-summary-json` is absent.

### 5.4 Fields deliberately omitted (not obtainable within scope)

- **D3D12 trace line count**: `crates/nyxia-d3d12/src/trace.rs` exposes only `d3d12_trace_enabled()` and per-function private `static EMITTED` caps; it exposes no aggregate counter, and editing `nyxia-d3d12`/`trace.rs` is forbidden by lane non-overlap (#135 is active there). Capturing process stderr from inside the app would require global handle redirection (same issue as `--log-file`, §4.3). Summary therefore reports only effective `d3d12.trace_enabled: bool`; agents that need line counts can count `[nyxia-d3d12]` lines on captured stderr.
- **Total HLE call count / recent call text**: `nyxia-hle` exposes only the capped 256-entry ring and `recent_hle_calls`; JSON reports retained count and `trace_requested`; raw call strings stay in the existing report/stderr paths, not JSON, keeping JSON privacy-safe and small.
- **Fault kind enum, HRESULT, raw error message, adapter name, thread summary/handle values**: not present as structured return values on the success path, or intentionally excluded for privacy/simplicity; fault counts plus status/stage/exit_code cover machine-readable outcome without raw host paths/addresses/handles. `thread_summary` remains in the existing Report on timeout (unchanged).

### 5.5 Privacy invariants for JSON and new stdout lines

- `entry` is only the resolved VFS-internal path (never the host archive path argument, temp directory, or cwd).
- No error strings from `anyhow`, no Vulkan driver/adapter strings, no Windows error text, no host paths, no raw addresses (`rip`/`base`/handles), no title names, no session IDs, no raw logs appear in JSON.
- Enums are fixed ASCII snake/upper-snake strings; counts are plain integers; `schema_version` constant.
- New `[nyxia-boot]` stdout lines contain only stage/status/exit_code/timeout/elapsed/gpu enum/fault counts/booleans/retained count and fixed tag, so redirected stdout is privacy-safe.
- Tests assert raw JSON excludes the synthetic temp archive directory string and `.szvd` archive path component, and exercise escaping via a unit-constructed summary with quotes/backslashes in `entry` (no machine-path literals in committed test source; temp dirs are built at runtime via `std::env::temp_dir()`).

---

## 6. Implementation layout and file-touch matrix

### 6.1 Module responsibilities

- **New `crates/nyxia-app/src/boot_summary.rs`** (cohesive helper module, no bulk in `main.rs`):
  - Constants `D3D12_TRACE_ENV = "NYXIA_TRACE_D3D12"`, `BOOT_SUMMARY_SCHEMA_VERSION = 1`, `[nyxia-boot]` tag.
  - `BootVerbosity { Normal, Quiet, Verbose }`.
  - `BootProbeStatus { MapOk, InitOk, Exited, Timeout, Error }`, `GpuRuntimeKind { Vulkan13, CpuOnlyHle, SkippedMapStage, Unknown }` with serde attributes and `as_str()` helpers matching the exact JSON/quiet strings.
  - `BootProbeSummary`, `BootFaultSummary`, `BootHleSummary`, `BootD3d12Summary` with `serde::{Serialize, Deserialize}` (derive Deserialize only if needed for tests; Serialize is required; deriving both is harmless). `BootProbeSummary::error(...)` constructor.
  - `d3d12_trace_env_assignment(trace_d3d12: bool) -> Option<(&'static str, &'static str)>` pure (`Some(("NYXIA_TRACE_D3D12", "1"))` when true, `None` when false).
  - `apply_d3d12_trace_env(trace_d3d12: bool) -> bool`: if true and `var_os(D3D12_TRACE_ENV).is_none()`, `unsafe { std::env::set_var(D3D12_TRACE_ENV, "1") }` with `// SAFETY:` comment stating this is called once from `main` before any runtime init or thread spawn; finally returns `std::env::var_os(D3D12_TRACE_ENV).is_some()`. Docs warn to call only from main before threads/runtime.
  - `quiet_summary_line`, `verbose_diagnostic_line`, `render_boot_probe_stdout(report, summary, verbosity) -> String`.
  - `write_summary_json(path, summary) -> Result<()>` atomic writer.
  - Unit tests in module.
- **Modified `crates/nyxia-app/src/main.rs`** (thin):
  - Add `mod boot_summary;`.
  - Add new `Cli` fields with doc comments (`trace_d3d12`, `verbose`, `quiet`, `probe_summary_json`).
  - Add four `validate_cli` checks (§2.2); keep existing logic untouched.
  - In `main`: apply env after validation, build options/verbosity in boot-probe branch, call `boot_cli::run_boot_probe_cli(&opts, &mut lock)`. Other branches unchanged.
  - Keep `write_report_and_flush` as the shared write+flush helper (used by `boot_cli::run_boot_probe_cli` via `crate::write_report_and_flush`; child modules may call ancestor private/crate helper — mark `pub(crate)` for clarity) so existing test `write_report_and_flush_writes_then_flushes` stays valid.
  - Add clap/validation/help unit tests (§8) to `#[cfg(test)] mod tests`.
- **Modified `crates/nyxia-app/src/boot_cli.rs`**:
  - Derive `serde::Serialize, serde::Deserialize` + `#[serde(rename_all = "snake_case")]` on `BootStage` (existing derives preserved) and add `BootStage::as_str()` if needed for rendering; no change to variant names/clap ValueEnum values.
  - `veh` module: add `static GUEST_FAULT_COUNT: AtomicU32`, `static GUEST_BREAKPOINT_COUNT: AtomicU32`; update `reset_host_fault_log_count()` (called by `DiagnosticVehGuard::install()`) to also zero both new counters; add `pub(super) fn snapshot_fault_counts() -> (u32, u32, u32)` returning `(HOST_FAULT_LOG_COUNT, GUEST_FAULT_COUNT, GUEST_BREAKPOINT_COUNT)`; in `diagnostic_veh_handler`, after the existing module-base/slot check succeeds, if `module_base.is_some()` bump `GUEST_FAULT_COUNT` (saturating) and, when `code == EXCEPTION_BREAKPOINT`, bump `GUEST_BREAKPOINT_COUNT` (saturating); only atomics, no allocation/locks added in handler. Keep existing `reset_host_fault_log_count` / `try_claim_host_fault_log_slot` names/signatures for existing tests.
  - Add `pub(crate) struct BootProbeFacts { status: BootProbeStatus, exit_code: Option<i32>, entry: String, gpu_runtime: GpuRuntimeKind, faults: BootFaultSummary, hle_recent_calls_retained: usize }` and `pub(crate) struct BootProbeCliOptions<'a> { path, entry, stage, timeout_ms, device, validation, trace_hle, verbosity, summary_json, d3d12_trace_enabled }`.
  - Refactor `run_boot_probe` body into `pub(crate) fn run_boot_probe_with_facts(...) -> Result<(String, BootProbeFacts)>` preserving the exact same 7 parameters/body/formatting/teardown; `pub(crate) fn run_boot_probe(...) -> Result<String>` becomes a one-line wrapper returning `.map(|(report, _facts)| report)` so all existing callers/tests keep identical signatures and output.
    - Inside inner: initialize `let mut status = BootProbeStatus::Error; let mut exit_code = None; let mut gpu_runtime = if matches!(stage, BootStage::Map) { GpuRuntimeKind::SkippedMapStage } else { GpuRuntimeKind::Unknown };`; set `gpu_runtime = Vulkan13` in `Ok((runtime_ctx, adapter_name))` arm, `CpuOnlyHle` in CPU fallback arm; set status at each terminal: Map `MapOk`, Init `InitOk`, Entry `Ok(Ok(res))` `Exited` + `exit_code = Some(res.exit_code)`, Entry Timeout `Timeout`. Keep all existing `bail!`/`?` error paths unchanged (facts dropped, CLI builds ERROR summary). Do not change timeout leak/forget/drop order; after the timeout arm's forget, only read owned strings/atomics/ring mutex — never touch `ctx` or D3D12 runtime locks.
    - After existing `if trace_hle && !recent_calls_appended ...` append block, compute facts: `entry: entry_path`, `faults`: `BootFaultSummary::default()` if `matches!(stage, BootStage::Map)` or non-`cfg(all(windows, target_arch = "x86_64"))` or (if stage Init/Entry) `veh::snapshot_fault_counts()` mapped; `hle_recent_calls_retained: nyxia_hle::recent_hle_calls(usize::MAX).len()`. Return `Ok((out, facts))`.
  - Add `pub(crate) fn run_boot_probe_cli<W: std::io::Write>(opts: &BootProbeCliOptions<'_>, out: &mut W) -> Result<()>` implementing §3.2: timing, call `run_boot_probe_with_facts`, build summary, atomic JSON write (if requested), render stdout and call `crate::write_report_and_flush(&mut *out, &rendered)`, handle Err/ERROR path as specified. It must not mutate process env (env is set once in `main`); it receives `d3d12_trace_enabled` as a bool for summary.
  - Tests: update existing timeout test minimally (replace direct `run_boot_probe` call with `run_boot_probe_cli` using Normal verbosity + temp summary path + `Vec<u8>` writer; keep every existing report assertion; add JSON assertions); add new boot_cli tests (§8). Note existing test `LAST_TIMEOUT_PHASE_MS` measurement remains inside inner timeout arm, unaffected by JSON write after inner returns.
- **New `crates/nyxia-app/tests/boot_probe_cli.rs`**: child-process integration test using `env!("CARGO_BIN_EXE_nyxia-app")` (§8).

### 6.2 File-touch matrix

| Path | Status | Purpose |
|---|---|---|
| `designs/m8l-agent-cli-flags-plan.md` | Created | This plan. |
| `crates/nyxia-app/src/boot_summary.rs` | Created | Summary schema/JSON atomic writer, verbosity rendering, env helper, unit tests. |
| `crates/nyxia-app/tests/boot_probe_cli.rs` | Created | Cross-platform child-process CLI tests (flags/summary/env isolation). |
| `crates/nyxia-app/src/main.rs` | Modified | New Cli fields, validation, env apply, boot-probe dispatch to `run_boot_probe_cli`, tests. |
| `crates/nyxia-app/src/boot_cli.rs` | Modified | Facts/status plumbing, VEH fault counters in existing `veh` module, `run_boot_probe_cli`, JSON summary tests, minimal timeout test update. |
| `crates/nyxia-d3d12/src/trace.rs`, `device.rs`, `device_stubs.rs`, `types.rs`, `resource.rs` (#135); `cmdlist.rs` (#136); `queue.rs` (#137); any other `crates/nyxia-d3d12/**` | **Untouched** | Read-only inspection only; parallel lanes. |
| `crates/nyxia-hle/**` | **Untouched** | Uses existing public `recent_hle_calls`/trace APIs only. |
| `Cargo.toml`, `Cargo.lock`, `crates/nyxia-app/Cargo.toml` | **Untouched** | `serde`/`serde_json` already present; no new deps. |
| `README.md`, `AGENTS.md`, `tools/privacy_scan.py`, existing `designs/*`, other `crates/nyxia-app/src/*` (`runtime.rs`, `bench.rs`, `config.rs`, `demo3d.rs`, etc.) | **Untouched** | Out of scope / other lanes. |

---

## 7. Invariants, state transitions, and failure/refusal table

### 7.1 Invariants

1. **Backward compatibility**: flags absent → clap defaults (`false`/`None`) → identical validation/dispatch; default `--boot-probe` stdout is byte-identical to existing `run_boot_probe` return; existing report lines and stderr formatting untouched; `run_boot_probe` wrapper preserves its exact signature/result for existing tests and callers.
2. **Env timing/safety**: `apply_d3d12_trace_env` is called exactly once from `main` after parse/validate and before any runtime init or worker spawn; if `--trace-d3d12` is false it performs no `set_var` (only reads `var_os`); if true and env absent it performs one `unsafe set_var("NYXIA_TRACE_D3D12","1")` with safety comment. No unit test calls `set_var`; child processes isolate env. `stage map` behavior with flag is accepted and deterministic (no D3D12 runtime created, no lines).
3. **Rendering purity**: `render_boot_probe_stdout` is a pure function of `(report, summary, verbosity)`; Normal returns report verbatim; Quiet returns exactly one line; Verbose returns report + separator if needed + one diagnostic line. `elapsed_ms` is the only varying field and is rendered as decimal u64.
4. **JSON determinism/atomicity**: fixed field order/types; parent dirs created; serialization via serde_json; trailing newline; temp sibling + rename; failed write leaves old destination intact/absent and cleans temp best-effort; write failure fails the command with clear non-panicking error. JSON is written on both Ok (all completed statuses) and Err (ERROR) whenever requested and process returns to CLI; quiet ERROR line is emitted only after JSON attempt succeeds/fails as specified.
5. **Privacy**: JSON/new stdout lines contain no host archive path, temp path, error message, adapter/driver string, raw address/handle, title name, or live log text; entry is VFS-internal only.
6. **Timeout teardown unchanged**: existing `mem::forget(_d3d_guard)`, `drop(_kernel_guard)`, `mem::forget(ctx)`, detached worker semantics, and no-blocking teardown preserved; facts snapshot after timeout touches only owned `entry_path`, atomics, and HLE ring mutex; no access to forgotten ctx/d3d guard. Existing `LAST_TIMEOUT_PHASE_MS` accounting and prompt-return test remain valid.
7. **Trace semantics preserved**: `--trace-hle` mutual behavior (clear/guard/echo/appended recent calls/dedup on timeout) unchanged; `--verbose` does not auto-enable traces; `--quiet` does not suppress explicit stderr traces; `NYXIA_TRACE_D3D12` presence-only semantics unchanged; summary `d3d12.trace_enabled` truthfully equals effective env presence after main setup.
8. **VEH handler safety**: added counters are lock-free atomics; no allocation, no unwind, no handler control-flow change; existing host slot cap/logging behavior unchanged; reset on guard install keeps existing tests stable; Map/non-Windows/non-x86_64 avoid reading stale global counters by returning zeros.
9. **No new dependencies/Cargo edits**; edition 2024/MSRV 1.88 compile clean under fmt/doc `-D warnings`/check all-targets locked/test workspace locked/build nyxia-app locked.

### 7.2 Failure / refusal table

| Input / condition | Behavior |
|---|---|
| `--trace-d3d12` without `--boot-probe` (bare, `--smoke`, demos, `--bench`, `--export-bench`, `--dump-ui-png`, `--audit-imports`, `--dry-run-boot`) | `validate_cli` error `--trace-d3d12 requires --boot-probe`; nonzero exit; no env mutation (validation precedes apply; apply is after validation), no runtime started. |
| `--trace-d3d12 --boot-probe <path>` (default stage map) | Accepted; env set; probe runs map stage; no D3D12 trace lines (no D3D12 runtime); JSON `d3d12.trace_enabled=true`. |
| `--trace-d3d12` with `--boot-probe --stage init|entry` | Accepted; env set before init/worker; D3D12 trace helpers see enabled once on first call and emit bounded `[nyxia-d3d12]` stderr lines when guest calls D3D12 exports. |
| `NYXIA_TRACE_D3D12` present in env, no CLI flag | Existing behavior; no `set_var`; JSON `d3d12.trace_enabled=true`; value ignored (presence-only, even empty/`0`). |
| `--probe-summary-json` without `--boot-probe` (including `--bench`) | `validate_cli` error `--probe-summary-json requires --boot-probe`; no file written. |
| `--verbose --quiet` | `validate_cli` error `--verbose and --quiet are mutually exclusive`; nonzero; no probe. |
| `--verbose` or `--quiet` without `--boot-probe` | `validate_cli` error `--verbose and --quiet require --boot-probe`. |
| Existing invalid combos (`--trace-hle` non-probe, `--timeout-ms 0`, mode conflicts, etc.) | Unchanged errors/behavior. |
| `--probe-summary-json ""` / path with no file name / directory/root | Writer returns clear error `--probe-summary-json path must name a file` (or create parent/write/rename error); nonzero exit; no panic; stdout suppressed on Ok path. |
| Parent is an existing file or unwritable directory; rename fails | JSON writer returns closed error with path context on stderr; old target untouched; temp cleaned best-effort; nonzero exit; no panic. |
| Probe returns Err (archive open fail, missing/invalid entry, load fail, guest invoke error, worker disconnected, explicit GPU failure) | JSON (if requested) gets `status="ERROR"`, nulls/zeros described in §5.2; quiet stdout prints ERROR line; normal/verbose stdout empty; original error goes to stderr; exit nonzero. If JSON write also fails, returned error carries both probe cause and write context. |
| Entry timeout | Existing report unchanged (`Status: TIMEOUT after N ms`, thread summary, recent calls once, forgotten runtime/worker semantics); JSON `status="TIMEOUT"`, `exit_code=null`, `elapsed_ms`; quiet line; verbose footer; parent process continues/returns Ok as before. |
| Guest breakpoint or logged fault in surviving run | VEH stderr `[nyxia-veh]` lines unchanged; counters incremented (guest fault/breakpoint; host fatal slots capped at 4); terminal status unchanged unless probe returns Err. Process-terminating fatal fault that skips CLI teardown cannot write summary JSON; file absent, stderr diagnostics remain. |
| JSON escaping (quotes/backslashes/control chars in VFS entry path) | serde_json produces valid escaped JSON; parsing round-trips exact entry string. |
| Tests run in parallel | No in-process env mutation; child integration test removes/sets `NYXIA_TRACE_D3D12` on its own `Command`; HLE trace assertions requiring cleared ring hold existing `TRACE_TEST_LOCK` and assert lower bounds (>= 1) rather than exact global ring length where unlocked tests could add entries; summary unit tests use fixed values without touching globals. |

---

## 8. Synthetic test plan (clean-room, no live fixtures)

### 8.1 `crates/nyxia-app/src/main.rs` tests

- `cli_validates_trace_d3d12_flag`: `--trace-d3d12` alone Err; `--dry-run-boot title.szvd --trace-d3d12` Err; `--smoke --trace-d3d12` Err; `--bench --trace-d3d12` Err; `--boot-probe title.szvd --trace-d3d12` Ok with `trace_d3d12 == true`; `--boot-probe title.szvd --stage map --trace-d3d12` Ok.
- `cli_validates_verbosity_and_summary_flags`: `--boot-probe title.szvd --verbose --quiet` Err; `--verbose` alone Err; `--quiet` alone Err; `-v` parses `verbose == true` + boot-probe Ok; `-q` parses `quiet == true` + boot-probe Ok; `--boot-probe title.szvd --probe-summary-json out.json` Ok and PathBuf matches; `--dry-run-boot title.szvd --probe-summary-json out.json` Err; `--bench --probe-summary-json out.json` Err; combined `--boot-probe title.szvd --quiet --trace-d3d12 --probe-summary-json out.json --trace-hle` Ok; existing tests untouched and passing.
- `cli_help_documents_new_flags`: parse `["nyxia-app", "--help"]` via `Cli::try_parse_from`, expect `ErrorKind::DisplayHelp`, assert output contains `--trace-d3d12`, `--verbose`, `--quiet`, `--probe-summary-json`.

### 8.2 `crates/nyxia-app/src/boot_summary.rs` unit tests

- Schema/serialization exact key set and values for each status (`MAP_OK`, `INIT_OK`, `EXITED`, `TIMEOUT`, `ERROR`): deserialize pretty JSON to `serde_json::Value`, assert present keys/strings/types, `exit_code` null unless exited, nested `faults`/`hle`/`d3d12` fields exact; serialized output ends with `\n`; deterministic field order for fixed summary.
- Escaping/privacy: construct summary with `entry = "dir/weird\"name\\sub\nfile.exe"` (unit-constructed, no filesystem invalid-name issue) and round-trip parse verifies exact string; assert JSON string does not contain a temp-dir path or `.szvd` token added only in a host-side test variable, and contains only VFS entry.
- Rendering: Normal returns report byte-identical (including report without trailing newline); Quiet exact line for Exited (`exit_code=` present) and Timeout/Map (`exit_code` omitted); Verbose exact report+footer for report with and without trailing newline (single separator newline), footer contains all keys in fixed order; ERROR quiet line via `BootProbeSummary::error`.
- `write_summary_json`: nested parent dirs created; target parses as JSON and ends newline; second write replaces existing file atomically (old content gone); unwritable case (parent component is a regular file) returns Err and does not panic; no leftover `.tmp-` sibling on failure (best effort directory read).
- `d3d12_trace_env_assignment`: false → `None`; true → `Some(("NYXIA_TRACE_D3D12", "1"))`; test never mutates process env.

### 8.3 `crates/nyxia-app/src/boot_cli.rs` tests

Reuse existing synthetic PE helpers (`build_synthetic_pe`, existing Entry/GetModuleHandleW/TLS/blocking guest builders) and unique temp directories per test (test name + pid), cleaning up at end.

- `boot_probe_cli_map_summary_and_verbosity`: synthetic map `.szvd` (same fixture style as existing map test), cross-platform, no GPU:
  - Normal + summary path: captured `Vec<u8>` equals `run_boot_probe(...)` report byte-for-byte; JSON parses with `schema_version == 1`, `stage == "map"`, `status == "MAP_OK"`, `exit_code == null`, `timeout_ms` matches arg, `entry` matches synthetic exe VFS path, `gpu_runtime == "skipped_map_stage"`, faults all 0, `hle.trace_requested == false`, `d3d12.trace_enabled == false`; raw JSON string does not contain temp dir path or archive filename.
  - Quiet: output exactly one line `[nyxia-boot] stage=map status=MAP_OK timeout_ms=... elapsed_ms=...` (prefix/fields asserted, elapsed numeric), no `"Boot Probe"` text.
  - Verbose: output starts with normal report and ends with `[nyxia-boot] diagnostic stage=map status=MAP_OK ... gpu_runtime=skipped_map_stage ...` line; no `--trace-hle` appended section.
  - Options with `d3d12_trace_enabled: true` produces JSON `d3d12.trace_enabled == true` (no env mutation; pure bool passed); `trace_hle: true` summary `hle.trace_requested == true` (do not assert exact global ring length; assert numeric 0..=256).
  - Bad summary path (parent is regular file): returns Err, captured stdout empty (write happens before stdout), target not created.
- `boot_probe_cli_entry_exited_summary_json` (`#[cfg(target_arch = "x86_64")]`, hold `TRACE_TEST_LOCK` if `trace_hle: true`): synthetic app.exe returning exit code 42 (pattern from existing Entry test); call `run_boot_probe_cli` with `BootStage::Entry`, timeout 5000, `trace_hle: true`, Quiet, summary path. Assert quiet stdout one line with `stage=entry status=EXITED exit_code=42`; JSON `status == "EXITED"`, `exit_code == 42`, `entry == "app.exe"`, `gpu_runtime` is `"vulkan_1_3"` or `"cpu_only_hle"`, `hle.trace_requested == true`, `hle.recent_calls_retained >= 1` (only lower bound for parallel-test safety), faults numeric with clean guest `guest_faults == 0`/`guest_breakpoints == 0` (host logs 0 under lock for clean run).
- Existing timeout test `boot_probe_entry_timeout_reports_bounded_status_thread_summary_and_recent_calls`: minimal harness update — build `BootProbeCliOptions` with `BootStage::Entry`, `timeout_ms: 300`, `trace_hle: true`, Normal verbosity, temp summary path, capture `Vec<u8>` writer; replace the single `run_boot_probe(...)` call with `run_boot_probe_cli(&opts, &mut out)` and convert captured output to `report` string so all existing report assertions remain identical; add JSON assertions `schema_version == 1`, `stage == "entry"`, `status == "TIMEOUT"`, `exit_code == null`, `timeout_ms == 300`, `entry == "block_app.exe"`, `hle.trace_requested == true`, `hle.recent_calls_retained >= 1`, `gpu_runtime` is `"vulkan_1_3"` or `"cpu_only_hle"`. No additional GPU/Vulkan init run is added; `LAST_TIMEOUT_PHASE_MS` and 20 s outer bound assertions unchanged.
- Pure summary/status mapping tests (no GPU): construct `BootProbeSummary` for InitOk/Exited/Timeout/Error and verify exact status strings/exit_code/null behavior and rendering, covering cross-platform statuses even where native entry is x86-64 only.
- Existing tests all remain (map/init/entry synthetic, trace-hle, TLS, audit/dry-run, VEH slot cap/reset, `write_report_and_flush`) and must pass unchanged except the minimal timeout harness call described above.

### 8.4 `crates/nyxia-app/tests/boot_probe_cli.rs` child-process tests (cross-platform, isolated env)

- Single integration test function (or a couple sequentially sharing one exported archive via a helper) using `env!("CARGO_BIN_EXE_nyxia-app")`:
  1. Create unique temp dir under `std::env::temp_dir()` (best-effort cleanup via a small drop guard). Run child `nyxia-app --export-bench <tmp>/bench.szvd` (pure CPU, existing clean-room bundled archive) and assert success; this gives a valid archive for `--boot-probe --stage map` without duplicating a large PE builder in the integration file. (If author prefers, a tiny synthetic clean-room PE `.szvd` built with already-available `nyxia_vfs` is equally acceptable; keep fixtures hand-built clean-room.)
  2. Baseline no flag, env removed: `--boot-probe <archive> --stage map --probe-summary-json <out0.json>` with `.env_remove("NYXIA_TRACE_D3D12")`; assert exit success, parse JSON `d3d12.trace_enabled == false`, `status == "MAP_OK"`, `stage == "map"`, `entry == "nyxia-bench.exe"` (or synthetic fixture entry), raw JSON does not contain temp dir path string or `.szvd`.
  3. `--trace-d3d12` propagation: same map probe with `--trace-d3d12 --quiet` and env removed; assert success, stdout exactly one `[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms=<digits>` line, JSON `d3d12.trace_enabled == true` (proves `apply_d3d12_trace_env` set env and `var_os` observed it in a fresh child without env races).
  4. Env equivalence: same map probe with `.env("NYXIA_TRACE_D3D12", "1")` and no CLI flag; JSON `d3d12.trace_enabled == true`.
  5. `--verbose`: run map probe with `--verbose --probe-summary-json ...`; assert stdout starts with `Boot Probe (Stage: map):`, contains `Entry Executable:`, and ends with `[nyxia-boot] diagnostic stage=map status=MAP_OK ... gpu_runtime=skipped_map_stage ...`; JSON valid.
  6. Invalid combos via real binary: `--boot-probe <archive> --verbose --quiet` exits nonzero, stderr mentions `mutually exclusive`, stdout empty, no panic text; `--dry-run-boot <archive> --trace-d3d12` exits nonzero with requires error; `--boot-probe <archive> --probe-summary-json` (missing value) clap nonzero. (Clap/validation details also covered in unit tests.)
- Child tests never mutate parent process env; each `Command` sets/removes `NYXIA_TRACE_D3D12` explicitly so developer environment cannot affect results. No GPU/Vulkan is initialized because all child probes use `--stage map` (and `--export-bench` is CPU-only).

### 8.5 Test oracle summary

- Clap/validation oracle: explicit `validate_cli(&cli)` Ok/Err assertions and `--help` text assertions.
- Output oracle: exact string equality for Quiet/Verbose/Normal pure rendering; captured writer equality for Normal report; report content assertions from existing tests retained.
- JSON oracle: `serde_json::from_str::<serde_json::Value>` schema/value assertions, raw-string privacy/escaping assertions, file replacement/failure assertions.
- Env oracle: pure assignment helper + fresh child-process summary flag under env-removed/env-present conditions; no in-process env mutation.
- State oracle: existing synthetic map/init/entry/timeout behavior unchanged; timeout latency/phase bounds intact.

---

## 9. Formal-soundness checklist

- [ ] **CLI predicate soundness**: For every new flag, prove acceptance ⇔ required mode present, and conflict rejection for `(verbose, quiet)`. Check combinations: bare GUI, `--smoke`, demos, `--bench`, `--export-bench`, `--dump-ui-png`, `--audit-imports`, `--dry-run-boot`, `--boot-probe` with/without `--stage`, with/without `--entry`/`--timeout-ms`/`--device`/`--validation`/`--trace-hle`. Existing predicate order/messages unchanged; new checks placed after existing so old error behavior for old invalid inputs is preserved.
- [ ] **Backward-compat oracle**: Default fields false/None; `main` boot-probe branch Normal path writes `report` verbatim; `run_boot_probe` wrapper returns identical `String`; existing tests updated only at the timeout harness call (same fixture/report assertions) and all other existing tests untouched.
- [ ] **Env timing proof**: `main` calls apply after validate and before dispatch/any `init_d3d12_runtime`/`nyxia-guest-entry` spawn; `D3D12RuntimeContext::new` does not read env; `d3d12_trace_enabled()` initializes its `OnceLock` lazily on first trace helper and checks `var_os("NYXIA_TRACE_D3D12").is_some()`; process env is shared with worker threads; no other `set_var` in repo; `set_var` is `unsafe` in edition 2024 and wrapped with safety comment + single-threaded precondition; flag false never calls unsafe `set_var`.
- [ ] **Precedence proof**: Quiet/Verbose mutually exclusive; rendering is total pure function over three variants; trace flags independent of verbosity; JSON independent side effect same schema across verbosity; write-JSON-before-stdout ordering on Ok; probe error precedence on Err (write failure context doesn't discard original error).
- [ ] **Atomic write soundness**: Parent creation; temp same-directory uniqueness (pid suffix, single CLI writer); write then rename; cleanup on failure; replacement semantics; error paths for empty/no-file-name/unwritable/rename; trailing newline; JSON serialization cannot embed host path because summary fields are restricted.
- [ ] **Privacy proof**: Enumerate every summary field source (constant/enum/requested number/VFS-internal entry/count/elapsed) and every quiet/verbose token; no source is a host path, raw error, adapter/driver string, address/handle, title name, or log line. Tests scan raw JSON string for temp path/archive filename and verify escaping. Plan and tests contain no literal machine paths/session IDs/title names.
- [ ] **Fault counter soundness**: Added atomics reset on `DiagnosticVehGuard::install`; host count capped at 4; guest counts increment only when `module_base.is_some()` after name filter; breakpoint subset uses `EXCEPTION_BREAKPOINT`; handler adds no locks/allocation/control-flow changes; Map/non-Windows/non-x86_64 return zeros (no stale static reads); error path documented zeros; clean synthetic assertions avoid cross-test race via lock where trace_hle, and nonzero counter behavior proven by inspection + existing host-slot test.
- [ ] **HLE ring count semantics**: `recent_hle_calls(usize::MAX).len()` counts retained entries ≤ 256, not total calls; with `--trace-hle` ring cleared at start; global-ring lower-bound assertions in parallel tests (>=1), no exact-count assertion without exclusivity; timeout report appends recent calls exactly once still.
- [ ] **Timeout safety**: No new code touches forgotten `ctx`/D3D12 guards after timeout forget; facts snapshot uses owned `entry_path`, atomics, ring mutex; existing phase measurement and leak semantics unchanged; JSON write after inner returns does not block on leaked runtime locks.
- [ ] **Edge cases**: `--timeout-ms 0` direct call/validation; missing exe; empty/invalid `--entry`; stage map with `--device`/`--validation` (report says skipped; summary `skipped_map_stage`); CPU-only Vulkan fallback vs explicit GPU failure (ERROR); non-x86_64 Entry bail; Unicode/quote/backslash VFS entry path serialization; existing summary file replacement; parent-is-file; quiet error line; verbose report without trailing newline; `--help` text; duplicate/unknown flags handled by clap without panic.
- [ ] **Rust/doc lint soundness**: No unused functions/imports (`write_report_and_flush` used by production + test); doc comments on new items don't create broken intra-doc links; serde derives compile without new dependencies; fmt stable; edition 2024 unsafe block properly scoped/commented.

---

## 10. Verification gates (author; under atomic `cpu-heavy.lock`)

Acquire `cpu-heavy.lock` atomically (`mkdir`/exclusive creation) before any local cargo command and release in a `finally` block. Because a shared target dir can hide stale artifacts, refresh source mtimes or clean affected `nyxia-app` package artifacts as needed before gating. No GPU probe is required for this slice (all new tests use synthetic map and existing x86-64 synthetic entry/timeout paths; no visual/rendering code changed). Commands:

```text
cargo fmt --all -- --check
set RUSTDOCFLAGS=-D warnings && cargo doc --workspace --no-deps
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build -p nyxia-app --locked
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

`privacy_scan.py .` must report `0 hit(s)` (including this plan and all new tests/source). Optional live probe is not required; if the author runs one to sanity-check output, acquire `heavy.lock` atomically, write any scratch logs outside git, and include only a privacy-safe summary in the PR (never raw live logs, paths, addresses, title/archive names, or session IDs). PR body: `Closes #138`, `Demo:` / `Reuses:` / `Removes:` evidence lines, live test counts only in PR body (never in `AGENTS.md`/`README.md`/plan). Note `--log-file` omission rationale and D3D12 line-count omission rationale in the PR description.
