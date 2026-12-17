# M8L Plan: bounded command-queue submit diagnostics (issue #137)

- Issue: #137
- Branch: `feat/137-m8l-queue-submit-diag` (base `main` at `27ec613`)
- Scope: `crates/nyxia-d3d12/src/queue.rs`, new `crates/nyxia-d3d12/tests/queue_submit_diag_tests.rs`, and this plan
- Planner role: 0-CPU, read-only. This plan file is the only artifact written by planning; no other file was modified, staged, or committed, and no build/test/GPU/live-probe/heavy command was run.
- Clean-room provenance: repository code, the public MIT `gantry-host-api` crate surface (`HostGpu`, `GpuError`, `SubmitDesc`, `MockHost`, and public forwarding-host test patterns), and public Microsoft Learn documentation for `ID3D12CommandQueue::ExecuteCommandLists` (void return), `Signal`, and `Wait` (HRESULT semantics). No third-party emulator/runtime, private runtime, commercial title/archive name, machine path, session ID, live log, live address, or NDA material is used or reproduced. All paths below are repository-relative.

---

## 1. Current state and target contract

### 1.1 Current behavior at base `27ec613`

`crates/nyxia-d3d12/src/queue.rs` already has the canonical 19-slot public `ID3D12CommandQueueVtbl` plus the nyxia-owned 32-slot discovery tail. This slice does not change that layout, any public signature, or any COM lifecycle behavior.

Current submit paths:

- `queue_execute_command_lists` (public slot 10, `void`):
  - returns immediately for null `this`, `num_command_lists == 0`, null `command_lists`, a failed `upload_tracker.flush_all_mapped()`, a null command-list entry, or a list whose `collect_closed_segments()` returns `None`;
  - concatenates closed segment ids and, when non-empty, executes `let _ = obj.state.host.submit(&SubmitDesc::new(&ids));` — all `HostGpu::submit` errors are silently discarded.
- `queue_signal` (public slot 14, returns `HRESULT`):
  - returns `E_INVALIDARG` for null `this` or null/invalid fence;
  - creates a `Copy` command list; if creation fails, returns `E_FAIL` **without** touching `fence.state.cpu_value`;
  - otherwise begins, ends, and submits `&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value)`, always destroys `cmd`, returns `S_OK` on success, and on any begin/end/submit failure performs `fence.state.cpu_value.fetch_max(value, AcqRel)` then returns `E_FAIL`.
- `queue_wait` (public slot 15, returns `HRESULT`):
  - returns `E_INVALIDARG` for null `this` or null/invalid fence;
  - creates a `Copy` command list; creation failure returns `E_FAIL` without fence mutation;
  - begins, ends, and submits `&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value)`, always destroys `cmd`, and returns `S_OK` on success or `E_FAIL` otherwise.

### 1.2 Target contract

1. Every `HostGpu::submit` `Err` in all three queue operations is observed and produces a bounded, actionable stderr diagnostic. Errors are visible even when `NYXIA_TRACE_D3D12` is unset.
2. Host-operation failures that stop a queue operation before `submit` are also diagnosed: upload-tracker flush failure in `ExecuteCommandLists`, and command-list create/begin/end failures in `Signal`/`Wait`. Guest argument-validation failures (null `this`, null fence, null/zero command-list arguments, null list entry, unclosed list) remain silent and behavior-preserving.
3. Diagnostics are process-wide rate-limited: at most 8 failure warning lines plus one suppression notice per process. Optional successful-submit tracing is `NYXIA_TRACE_D3D12`-gated and separately capped at 64 lines per process.
4. Diagnostics contain only safe numeric/static context: queue descriptor (`type`, `priority`, `flags`, `node_mask`), command-list count, submitted-segment count, fence value where applicable, operation/stage, and sanitized `GpuError` debug/display text. No guest pointer value, guest memory content, machine path, or unbounded error text is formatted or emitted.
5. Guest-visible behavior is unchanged: `ExecuteCommandLists` stays `void`; `Signal`/`Wait` preserve their exact HRESULT and fence-fallback semantics, including the existing distinction that `Signal` creation failure returns `E_FAIL` without the CPU fallback bump. No queue/fence state is added or mutated for diagnostics. No panic or unwind crosses any `extern "win64"` boundary.
6. All formatter, rate-limit, aggregation, and diagnostic helpers remain private to `queue.rs`; `trace.rs` exports are reused read-only (`d3d12_trace_enabled` only), and no public API or vtable layout changes.

---

## 2. Diagnostic policy, formatter, and emission

### 2.1 One pure formatter

Add these private items in `crates/nyxia-d3d12/src/queue.rs` (names may be adjusted locally, but the decisions below are fixed):

- `const QUEUE_SUBMIT_WARN_CAP: u32 = 8;`
- `const QUEUE_SUBMIT_TRACE_CAP: u32 = 64;`
- `const QUEUE_DIAG_ERROR_TEXT_MAX_CHARS: usize = 120;`
- `enum QueueDiagOperation { ExecuteCommandLists, Signal, Wait }` with method labels `"ExecuteCommandLists"`, `"Signal"`, `"Wait"`.
- `enum QueueDiagStage { FlushUploads, CreateCommandList, BeginCommandList, EndCommandList, Submit }` with stage labels `"flush_uploads"`, `"create_command_list"`, `"begin_command_list"`, `"end_command_list"`, `"submit"`.
- `enum QueueDiagOutcome<'a> { Ok, Failed(&'a GpuError) }`.

Pure formatter:

```rust
fn format_queue_submit_diag(
    operation: QueueDiagOperation,
    stage: QueueDiagStage,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
    outcome: QueueDiagOutcome<'_>,
) -> String
```

Exact emitted shape (single line, stderr):

- Failure:
  `[nyxia-d3d12] ID3D12CommandQueue::<Operation> <stage> failed: queue={type=<ty>, priority=<priority>, flags=<flags:#x>, node_mask=<node_mask:#x>}[, fence_value=<value>], command_lists=<n>, segments=<m>, error=<Debug> (<sanitized Display>)`
- Successful trace:
  `[nyxia-d3d12] ID3D12CommandQueue::<Operation> submit ok: queue={type=<ty>, priority=<priority>, flags=<flags:#x>, node_mask=<node_mask:#x>}[, fence_value=<value>], command_lists=<n>, segments=<m>`

Examples with synthetic descriptor `{ty: 2, priority: 7, flags: 0x40, node_mask: 0x5}`:

- Execute submit failure:
  `[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=1, segments=1, error=InvalidArgument("duplicate command list in submission") (invalid argument: duplicate command list in submission)`
- Signal submit failure:
  `[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=1, segments=1, error=OutOfMemory (out of memory)`
- Wait create-list failure:
  `[nyxia-d3d12] ID3D12CommandQueue::Wait create_command_list failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=9, command_lists=0, segments=0, error=Unsupported("synthetic create list") (unsupported: synthetic create list)`
- Trace-enabled execute success:
  `[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=1, segments=1`

Context rules:

| Operation/stage | `command_lists` | `segments` | `fence_value` |
|---|---:|---:|---|
| Execute `flush_uploads` failure | guest `num_command_lists` | `0` | none |
| Execute `submit` failure/success trace | guest `num_command_lists` | `ids.len()` | none |
| Signal/Wait `create_command_list` failure | `0` | `0` | requested `value` |
| Signal/Wait `begin_command_list`/`end_command_list`/`submit` failure or submit success trace | `1` | `1` | requested `value` |

The formatter takes no pointers or guest memory and performs no environment read, atomic access, stderr write, or global-state mutation.

### 2.2 Safe GpuError rendering

`GpuError` is a public `#[non_exhaustive]` enum with `Debug` and `Display`; do not write an exhaustive match over it. Format it via a private helper `format_gpu_error(&GpuError) -> String` that includes both debug and display forms, e.g. `OutOfMemory (out of memory)` and `Unsupported("...") (unsupported: ...)`. This automatically covers current and future Gantry variants.

Pass both debug and display text through a private `sanitize_diag_text(&str, max_chars)` helper:

- iterate by `char` (never slice by byte index) so multi-byte UTF-8 cannot split;
- replace control characters (notably `\n`, `\r`, `\t`, and other Unicode controls) with printable escapes so one error cannot inject multiple log lines;
- stop after `QUEUE_DIAG_ERROR_TEXT_MAX_CHARS` characters and append `...` when truncated;
- bound both the debug and display portions (120 chars each), keeping the emitted line deterministic and bounded.

### 2.3 Emission helper

Use one private stderr writer for the new diagnostics:

```rust
fn emit_queue_diag_line(line: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}
```

`writeln!` returns a `Result`; intentionally ignore it so a closed or failing stderr cannot panic or alter queue behavior. Do not call `unwrap`, `expect`, or a panicking macro from any new `extern "win64"` handler path. Existing discovery-trace code in `queue.rs` is unchanged.

### 2.4 Always-on failure path and gated verbose trace

- **Failure path (all operations/stages):** `report_queue_diag_failure(...)` runs independently of `NYXIA_TRACE_D3D12`. It first claims a slot from the process-wide warning gate. Only for `Emit` does it call `format_queue_submit_diag(..., QueueDiagOutcome::Failed(error))` and `emit_queue_diag_line`; for `SuppressedNotice` it emits the fixed suppression notice; for `Drop` it returns before formatting or writing.
- **Success path:** after `HostGpu::submit` returns `Ok(())`, call `trace_queue_submit_ok(...)`. Its first operation is `if !crate::trace::d3d12_trace_enabled() { return; }`. When disabled, no formatter call, no queue-owned atomic RMW, no allocation, and no output occur (only the existing cached trace-enable check). When enabled, claim a separate trace slot and, if under `QUEUE_SUBMIT_TRACE_CAP`, format with the same pure formatter using `QueueDiagOutcome::Ok` and emit it.
- When `NYXIA_TRACE_D3D12` is enabled, an error is still emitted only once, through the always-on failure warning; do not emit a duplicate trace line for the same error. `NYXIA_TRACE_D3D12` adds bounded verbose successful-submit lines using the shared formatter.
- Errors from `GpuError` are host-supplied static strings or fixed messages, not guest addresses. The diagnostic path never accepts a pointer argument.

---

## 3. Rate limiting and trace gating invariants

### 3.1 One-time warning capacity and suppression notice

Use one private process-global counter:

```rust
static QUEUE_SUBMIT_WARN_STATE: AtomicU32 = AtomicU32::new(0);
```

(Use the existing `std::sync::atomic::{AtomicU32, ...}` import set; adding `AtomicU32` is local to `queue.rs`.)

Pure gate helper for testability:

```rust
enum QueueDiagDecision { Emit, SuppressedNotice, Drop }

fn claim_queue_diag_slot(counter: &AtomicU32, cap: u32) -> QueueDiagDecision
```

Implementation invariant:

- increment with a saturating compare/exchange or `fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)))`, never a wrapping `fetch_add`;
- let `prev` be the old value returned for this claim;
- `prev < cap` -> `Emit`;
- `prev == cap` -> `SuppressedNotice` (the first claim beyond the cap);
- `prev > cap` -> `Drop`;
- the value saturates at `u32::MAX`, so overflow can never wrap back into the logging range.

Consequences:

- first 8 failures (across Execute/Signal/Wait/stages, whichever occur first) each emit one warning line;
- failure 9 claims the single `SuppressedNotice` line;
- failures 10+ return `Drop` before formatting or emitting;
- the emitted suppression notice is one fixed line containing no dynamic count, for example:
  `[nyxia-d3d12] ID3D12CommandQueue diagnostics: further submit failure warnings suppressed (cap=8 per process)`
- total always-on failure output is at most 9 lines per process, regardless of a failing guest frame loop or concurrent threads;
- the counter is touched only on failure paths; it is never touched by successful submits.

### 3.2 Separate bounded trace state

Use a separate counter:

```rust
static QUEUE_SUBMIT_TRACE_STATE: AtomicU32 = AtomicU32::new(0);
```

Pure/trace helper shape:

```rust
fn claim_queue_trace_slot(counter: &AtomicU32, enabled: bool, cap: u32) -> bool
```

Invariant:

- if `enabled` is false, return `false` **before** any atomic read/modify/write;
- otherwise saturating-increment the same way and return `old < cap`;
- production passes `crate::trace::d3d12_trace_enabled()` after checking it in `trace_queue_submit_ok`;
- at most 64 `submit ok` trace lines per process; no suppression notice is required for optional success trace;
- trace state is independent of the 8-line failure warning gate, so a flood of successful submits cannot suppress later GPU-error warnings, and an early run of errors cannot suppress later verbose traces.

### 3.3 No cross-test global reset or env races

The production counters are deliberately process-global and have no public reset hook. Do not add test-only public mutators or `#[cfg(test)]` reset APIs that change production behavior. Test the gate arithmetic with **local** `AtomicU32` values in inline unit tests, and verify actual process-wide stderr output/caps in isolated child processes (section 7), matching the existing child-process pattern in `queue_vtable_tests.rs`. Parent tests never mutate process environment variables; only `Command::env`/`env_remove` on a spawned child is used.

---

## 4. Handler changes and behavior preservation

### 4.1 `queue_execute_command_lists` (slot 10, void)

Preserve every existing early return and signature:

- null `this` -> return;
- `num_command_lists == 0` or null `command_lists` -> return silently;
- change the flush check from `if ...is_err() { return; }` to capture the `GpuError`, report `ExecuteCommandLists` / `FlushUploads` with `desc`, guest count, `segments = 0`, no fence value, then return; no submit;
- preserve slice construction, null list-entry early return, `collect_closed_segments()` `None` early return, and behavior when `ids.is_empty()` (no submit, no diagnostic);
- change `let _ = host.submit(...)` to `match host.submit(&SubmitDesc::new(&ids))`:
  - `Ok(())` -> call `trace_queue_submit_ok` with `command_lists = num_command_lists`, `segments = ids.len()`, no fence value;
  - `Err(error)` -> call `report_queue_diag_failure` with `ExecuteCommandLists` / `Submit`, same context, `Some(&error)`; return void as before.

No retry is added, no submission is attempted when `ids` is empty, and no queue/fence/upload-tracker state changes on submit failure.

### 4.2 `queue_signal` (slot 14, HRESULT)

Preserve null `this` / null fence `E_INVALIDARG` returns with no diagnostic, host call, or state mutation.

Then:

1. `create_command_list(CommandListKind::Copy)`:
   - on `Err(error)`: report `Signal` / `CreateCommandList` with `desc`, `command_lists = 0`, `segments = 0`, `fence_value = Some(value)`, then return `E_FAIL` **without** `fetch_max` (existing behavior);
2. on success, run the same three host calls in order, tagging the failure stage without changing call order:
   - `begin_command_list(cmd)` -> `BeginCommandList`;
   - `end_command_list(cmd)` -> `EndCommandList`;
   - `submit(&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value))` -> `Submit`;
3. always call `destroy_command_list(cmd)` exactly once after those calls (success or error);
4. on `Ok(())`: call `trace_queue_submit_ok` with `Signal`, `Submit`, `command_lists = 1`, `segments = 1`, `fence_value = Some(value)` and return `S_OK`;
5. on `Err((stage, error))`: report `Signal` / `stage` with the same context and `Some(&error)`, perform the existing `fence.state.cpu_value.fetch_max(value, Ordering::AcqRel)` fallback, and return `E_FAIL`.

No double submit, no extra fence write on success, and no missing destroy on failure.

### 4.3 `queue_wait` (slot 15, HRESULT)

Preserve null `this` / null fence `E_INVALIDARG` returns with no diagnostic.

Then mirror `queue_signal` without any fence mutation:

1. `create_command_list(CommandListKind::Copy)` `Err(error)` -> report `Wait` / `CreateCommandList` (`command_lists = 0`, `segments = 0`, `fence_value = Some(value)`), return `E_FAIL`;
2. begin/end/submit in order with stage tagging; `submit` uses `&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value)`;
3. always destroy `cmd` exactly once after creation succeeds;
4. `Ok(())` -> trace `Wait` / `Submit` success (`command_lists = 1`, `segments = 1`, `fence_value = Some(value)`), return `S_OK`;
5. any stage error -> report `Wait` / stage context, return `E_FAIL`, and make no `cpu_value`/fence change.

### 4.4 State/return decision (explicit)

- `ExecuteCommandLists` remains `void`; diagnostics are stderr-side observations only. No return value, error code, retry, queue state, fence state, or host fence state change is added.
- `Signal` and `Wait` return values and fallback semantics remain exactly as documented above; diagnostics do not alter control flow.
- The process-global warning and trace counters are the only added diagnostic state. They are private, bounded, and independent of any `ID3D12CommandQueue` instance, refcount, vtable, descriptor, or upload state.
- No public status API, `#[doc(hidden)]` hook, or `CommandQueueState` field is added.

---

## 5. Invariants and failure/refusal modes

### 5.1 Invariants

1. **Behavioral preservation:** all existing early returns, flush ordering, segment collection, destroy-always-after-create, `S_OK`/`E_FAIL`/`E_INVALIDARG` returns, and the `Signal` CPU fallback condition remain unchanged. `ExecuteCommandLists` is still a `void` `extern "win64"` slot handler.
2. **Observability:** every `HostGpu::submit` `Err` in `queue_execute_command_lists`, `queue_signal`, and `queue_wait` reaches the always-on failure report independent of `NYXIA_TRACE_D3D12`; every diagnosed pre-submit host failure also reaches it.
3. **Bounded output:** at most `QUEUE_SUBMIT_WARN_CAP` (8) failure warning lines plus one suppression notice per process; at most `QUEUE_SUBMIT_TRACE_CAP` (64) successful-submit trace lines per process. Formatter error text is sanitized to one bounded line.
4. **Zero success-path cost when trace disabled:** on `Ok(())` when trace is disabled, no queue diagnostic atomic RMW, formatter, allocation, or stderr write occurs; only the existing cached `d3d12_trace_enabled()` check runs.
5. **No duplicate errors:** a failed submit produces one always-on warning when under cap, never an additional verbose trace line even when tracing is enabled.
6. **ABI/no-unwind safety:** no new public items, vtable fields, handler signatures, locks, `unwrap`/`expect`, unchecked indexing, or arithmetic overflow are introduced; new stderr writes ignore I/O errors; no panic/unwind crosses `extern "win64"`.
7. **Privacy/clean-room:** diagnostics never take or print guest pointers, guest memory, title data, or machine state; only numeric queue/fence/count fields and sanitized public `GpuError` text; tests use synthetic names/values only.

### 5.2 Failure/refusal table

| Condition / edge case | Resulting behavior / diagnostic |
|---|---|
| Execute null `this`, 0 lists, null list array, null list entry, unclosed list, or empty segment set | Existing silent early return; no submit, no warning, no state change |
| Execute upload flush returns `Err(e)` | `ExecuteCommandLists flush_uploads failed` warning with queue desc, guest list count, `segments=0`, error; early return; no submit; rate-limited |
| Execute submit returns `Err(e)` (e.g. duplicate list, unsupported, OOM, device lost) | `ExecuteCommandLists submit failed` warning with queue desc, `command_lists`, `segments=ids.len()`, error; handler returns void; no retry; no state change; rate-limited |
| Execute submit returns `Ok(())` | Existing behavior unchanged; no warning; `submit ok` trace only when `NYXIA_TRACE_D3D12` is enabled and trace cap has room; zero formatting/own-atomic/output when disabled |
| Signal/Wait null `this` or null/invalid fence | Existing `E_INVALIDARG`; no diagnostic, host call, or fence mutation |
| Signal/Wait `create_command_list` returns `Err(e)` | `<Op> create_command_list failed` warning with queue desc, `fence_value=Some(value)`, `command_lists=0`, `segments=0`, error; returns `E_FAIL`; no destroy (nothing created); no fence fallback/mutation |
| Signal/Wait `begin_command_list` or `end_command_list` returns `Err(e)` | `<Op> <stage> failed` warning with queue desc, `fence_value=Some(value)`, `command_lists=1`, `segments=1`, error; destroys created list exactly once; returns `E_FAIL`; Signal applies existing `cpu_value.fetch_max(value)`, Wait makes no fence change |
| Signal/Wait `submit` returns `Err(e)` | `<Op> submit failed` warning with queue desc, `fence_value=Some(value)`, `command_lists=1`, `segments=1`, error; destroys created list exactly once; returns `E_FAIL`; Signal applies existing `cpu_value.fetch_max(value)`, Wait makes no fence change |
| Signal/Wait all calls succeed | Existing `S_OK`; Signal does not bump `cpu_value`; optional `submit ok` trace only when trace enabled; Wait does not mutate fence |
| Failure 1..=8 in process | Each emits one always-on warning line (with error text) and advances the bounded counter |
| Failure 9 in process | Emits one fixed suppression notice; no formatter call with that failure's error |
| Failure 10+ in process | `Drop` before formatting/stderr; counter saturates, never wraps back into emission |
| Very long/control-character `GpuError` reason | Sanitized to printable single-line text, truncated at 120 chars per debug/display portion with `...`; line remains one line |
| Trace enabled, success under cap | One `submit ok` line using shared formatter; warning gate unaffected |
| Trace enabled, success at/after trace cap | No output; trace counter saturates; no warning emitted |
| Stderr write fails or is closed | Error ignored by `emit_queue_diag_line`; queue operation returns normally, no panic |
| Concurrent failure/success calls | Atomic claims are linearizable: at most 8 warning emits, exactly one suppression notice, at most 64 trace emits; no data races |
| Upload-tracker mutex poisoned | Existing poison-tolerant recovery in `UploadTracker` remains untouched; no new locks introduced |

---

## 6. Formal-soundness checklist

- [ ] `queue.rs` changes are limited to private diagnostic helpers, inline `#[cfg(test)]` additions, module doc wording, and the submit/error paths of `queue_execute_command_lists`, `queue_signal`, and `queue_wait`; `ID3D12CommandQueueVtbl`, constants, discovery stubs, QI/refcount/lifecycle, and all public signatures are untouched.
- [ ] No `let _ = host.submit(...)` remains in `queue_execute_command_lists`; every `HostGpu::submit` result in all three handlers is matched and routed to trace success or bounded failure reporting.
- [ ] `ExecuteCommandLists` still returns `()` on every path, never panics, never retries, and still skips submit for empty `ids`.
- [ ] `Signal` create-list failure returns `E_FAIL` with no `cpu_value` bump, while begin/end/submit failures still destroy the list once, call `fetch_max(value, AcqRel)`, and return `E_FAIL`; success returns `S_OK` without bump.
- [ ] `Wait` create/begin/end/submit failures destroy the list when created, make no fence change, and return `E_FAIL`; success returns `S_OK`.
- [ ] Exactly the planned context fields appear in diagnostics, with no pointers/guest memory/machine paths; `GpuError` debug and sanitized display are both present and bounded to one line.
- [ ] Warning gate emits at most 8 warnings, one suppression notice on overflow, then drops; saturating counter test covers `u32::MAX` and concurrent claim semantics (unique old values); no wrap-induced re-enabling.
- [ ] Trace gate checks `d3d12_trace_enabled()` before formatter/atomic/output so the disabled success path has zero queue diagnostic formatting, atomic RMW, allocation, and stderr output; enabled trace has its own 64-line cap.
- [ ] Failure warnings are independent of `NYXIA_TRACE_D3D12` and are not duplicated as trace lines when tracing is enabled.
- [ ] `emit_queue_diag_line` ignores stderr I/O errors; no new `unwrap`, `expect`, panicking lock, unchecked indexing, byte slicing, or overflowing arithmetic exists on any handler path.
- [ ] Pure formatter/gate tests use local `AtomicU32` values only and never mutate process environment or global diagnostic state; actual cap/stderr/trace-gating assertions use isolated child processes with no parent env mutation.
- [ ] Integration `SubmitDiagHost` forwards every required `HostGpu` method to an inner `MockHost`, injects only queued synthetic public `GpuError` variants on the selected host call, and records submit/create/begin/end/destroy attempts plus `SubmitDesc` wait/signal shape.
- [ ] Integration tests assert non-panicking behavior, unchanged returns/fallback, no retry, destroy-once, success path unchanged, and release ICF-safe behavior without function-pointer-identity assertions.
- [ ] All existing `nyxia-d3d12` tests (`queue_vtable_tests`, `mock_bridge_tests`, `vk_bridge_e2e`, others) and workspace tests remain unchanged and pass.
- [ ] Diff touches exactly the two authored files plus this committed plan; all #135/#136 files and existing tests are untouched.
- [ ] Fresh final-head gates pass under the workstation lock, and `python tools/privacy_scan.py .` reports `0 hit(s)` with self-test passing.

---

## 7. Synthetic test plan

### 7.1 Inline pure unit tests in `crates/nyxia-d3d12/src/queue.rs`

Extend the existing private `#[cfg(test)] mod tests` (do not remove or modify its existing discovery tests) with deterministic, GPU-free, env-free tests:

1. **Formatter exactness and context coverage**
   - `format_queue_submit_diag` for Execute submit failure with synthetic desc `{ty: 2, priority: 7, flags: 0x40, node_mask: 0x5}`, `command_lists=2`, `segments=3`, `GpuError::Unsupported("synthetic submit")`: assert the exact single-line string includes `[nyxia-d3d12]`, `ID3D12CommandQueue::ExecuteCommandLists submit failed:`, all four queue fields, `command_lists=2, segments=3`, and `error=Unsupported("synthetic submit") (unsupported: synthetic submit)`; assert no `fence_value` appears for Execute.
   - Signal submit failure with `GpuError::OutOfMemory` and `fence_value=Some(7)`: assert exact string includes `ID3D12CommandQueue::Signal submit failed:`, queue fields, `fence_value=7`, `command_lists=1, segments=1`, `error=OutOfMemory (out of memory)`.
   - Wait create-list failure with `GpuError::DeviceLost`, `fence_value=Some(9)`, `0/0`: assert exact string includes `ID3D12CommandQueue::Wait create_command_list failed:`, `fence_value=9`, `command_lists=0, segments=0`, `error=DeviceLost (device lost)`.
   - Success formatter with `QueueDiagOutcome::Ok` (Execute and Signal) asserts `submit ok` and no `error=` segment.
2. **Sanitization/bounded text**
   - Pass a synthetic error reason containing newline/control characters and a long multi-byte-character synthetic string; assert output contains no raw newline/carriage return, remains one line, ends with `...` when truncated, and never panics at a character boundary.
3. **Warning rate gate with local counter**
   - `let counter = AtomicU32::new(0);` with cap 8: claims 1..=8 return `Emit`; claim 9 returns `SuppressedNotice`; claims 10+ return `Drop`; counter remains bounded. Initialize another local counter to `u32::MAX` and assert `Drop` and unchanged `u32::MAX` (no wrap). Optionally verify a `cap=0` local case yields `SuppressedNotice` then `Drop` without panic.
4. **Trace gate with local counter**
   - `claim_queue_trace_slot(&counter, false, 64)` returns false and leaves counter unchanged (proves disabled path atomic-free).
   - Enabled local counter with cap 4 returns true four times, false thereafter without wrap; check saturation at `u32::MAX`.

No inline test touches static `QUEUE_SUBMIT_WARN_STATE`/`QUEUE_SUBMIT_TRACE_STATE`, env vars, or stderr.

### 7.2 New integration test file `crates/nyxia-d3d12/tests/queue_submit_diag_tests.rs`

Clean-room, deterministic, no GPU/network/external files, cross-platform; reuse existing patterns from `queue_vtable_tests.rs`/`mock_bridge_tests.rs` without editing them.

#### Test-only `SubmitDiagHost` wrapper

Define a local `struct SubmitDiagHost` holding:

- `inner: MockHost`;
- `faults: Mutex<FaultQueues>` where `FaultQueues` holds `VecDeque<GpuError>` for `create_command_list`, `begin_command_list`, `end_command_list`, and `submit`;
- atomic counters: `submit_attempts`, `create_list_attempts`, `begin_attempts`, `end_attempts`, `destroy_attempts`;
- `last_submit: Mutex<Option<SubmitShape>>`, where `SubmitShape` records `command_lists: Vec<CommandListId>` (or count plus descriptors) and `wait`/`signal` option `(FenceId, u64)` values from `SubmitDesc`.

Implement `HostGpu for SubmitDiagHost`:

- forward every required `HostGpu` method verbatim to `self.inner` (so `Arc<SubmitDiagHost>` coerces to `Arc<dyn HostGpu>` and the existing `MockHost` validates real handle/list/fence behavior); inherit default growth methods as `MockHost` does;
- intercept only the five methods above:
  - increment the corresponding attempt counter;
  - for `submit`, always record `SubmitShape`; if a queued submit fault exists, pop it and return `Err` **without** forwarding to `inner` (so `inner.submissions()` and underlying fence value remain unchanged); otherwise forward to `inner.submit(desc)`;
  - for `create_command_list`, pop a queued fault and return `Err` without forwarding; otherwise forward;
  - for `begin_command_list`/`end_command_list`, pop a queued fault and return `Err` without forwarding; otherwise forward;
  - `destroy_command_list` increments counter and forwards to `inner`.
- Tests construct one wrapper per scenario with queued faults, keep an `Arc` clone for observations, and pass `Arc::clone` coerced to `Arc<dyn HostGpu>` into `new_command_queue`/`create_device`/`new_fence`. Use only public constructible `GpuError` variants such as `Unsupported("synthetic ...")`, `InvalidArgument("synthetic ...")`, `OutOfMemory`, and `DeviceLost`.

#### Behavior tests (no parent stderr assertions)

1. **Execute submit error is observed, void, and not retried**
   - Build wrapper with one `Unsupported("synthetic execute submit")` submit fault; create a closed command list via `create_device` + allocator/list; queue via `new_command_queue` (or device) with wrapper host; call raw/field `execute_command_lists` with one list.
   - Assert call returns normally (void/no panic), `submit_attempts == 1`, `inner.submissions() == 0`, recorded shape has one list and no wait/signal, queue header/refcount unchanged. Call again with another queued fault if desired and assert no retry/double submit per call.
2. **Natural MockHost submit rejection remains safe**
   - With plain `MockHost`, create one closed list and call `execute_command_lists` with `[cl_ptr, cl_ptr]` (duplicate command list). Assert no panic, `MockHost::submissions() == 0`, and behavior stays void; this exercises a real Gantry `GpuError::InvalidArgument` without wrapper injection.
3. **Signal submit error preserves `E_FAIL` and CPU fallback**
   - Wrapper with submit fault `OutOfMemory`; direct `new_command_queue` + `new_fence`/host `create_fence` initial value (e.g. 0); call `signal(queue, fence, 7)`.
   - Assert `E_FAIL`, `submit_attempts == 1`, recorded `signal` is `Some((fence_id, 7))` and no wait, `destroy_attempts == 1`, `inner.submissions() == 0`, and fence completed value is `7` through the existing CPU fallback.
4. **Wait submit error returns `E_FAIL` without fence mutation**
   - Wrapper with submit fault `DeviceLost`; fence initial value 3; call `wait(queue, fence, 9)`.
   - Assert `E_FAIL`, `submit_attempts == 1`, recorded `wait` is `Some((fence_id, 9))`, `destroy_attempts == 1`, `inner.submissions() == 0`, and fence completed value remains `3` (no fallback).
5. **Signal/Wait pre-submit failures preserve semantics and destroy ownership**
   - Signal create-list fault: assert `E_FAIL`, `create_list_attempts == 1`, `submit_attempts == 0`, `destroy_attempts == 0`, fence value/CPU value unchanged (explicitly proves no fallback on create failure).
   - Signal begin-list and end-list faults (separate scenarios): assert `E_FAIL`, `submit_attempts == 0`, `destroy_attempts == 1`, CPU fallback makes completed value reach requested value.
   - Wait create/begin/end faults: assert `E_FAIL`, destroyed exactly once only when created, submit count 0 for pre-submit stages, no fence mutation.
6. **Success path submits/returns unchanged**
   - Wrapper with no faults; execute one closed list -> `inner.submissions() == 1`, recorded shape one list/no wait/signal; signal value 2 -> `S_OK`, recordings signal `(id,2)`, inner submissions 2, completed value 2; wait value 2 -> `S_OK`, recording wait `(id,2)`, inner submissions 3. No behavior change.

#### Child-process stderr/cap/trace-gating tests

Follow the isolated child-mode pattern from `queue_vtable_tests.rs`: a child test returns immediately unless an env marker is present; parent tests spawn `std::env::current_exe()` with `--exact <child_test> --nocapture --test-threads=1`, setting/removing env vars only in the child `Command`. Capture combined stdout+stderr, require child `status.success()`, require a synthetic stdout marker, and never assert parent-process stderr or mutate parent env.

Child scenario `execute_cap_disabled_trace` (env removes `NYXIA_TRACE_D3D12`):

- create wrapper with at least 10 queued submit faults `Unsupported("synthetic submit")`; create closed list; call ExecuteCommandLists 10 times.
- assert child-side `submit_attempts == 10` and prints marker.
- Parent asserts: exactly 8 occurrences of `ID3D12CommandQueue::ExecuteCommandLists submit failed:`; each line contains the synthetic queue descriptor fields, `command_lists=1, segments=1`, and `error=Unsupported("synthetic submit") (unsupported: synthetic submit)`; exactly 1 occurrence of the suppression notice (`further submit failure warnings suppressed` / `cap=8`); total `[nyxia-d3d12]` diagnostic lines are exactly 9; zero occurrences of `submit ok` or `ext_slot[`; no raw pointer labels such as `this=`.

Child scenario `signal_wait_failure_context` (env removes `NYXIA_TRACE_D3D12`):

- fresh process. Queue wrapper faults: first `create_command_list` failure `Unsupported("synthetic create list")`, then a Signal submit failure `OutOfMemory`, then a Wait submit failure `DeviceLost`; use fence values 7 and 9.
- child asserts the exact HRESULT/fallback semantics (create failure no fallback; signal submit fallback reaches 7; wait failure leaves value unchanged) and prints marker.
- parent asserts one line each for `Signal create_command_list failed`, `Signal submit failed`, `Wait submit failed`; each has queue desc; signal lines contain `fence_value=7`; wait line contains `fence_value=9`; `Signal` submit has `command_lists=1, segments=1` and `error=OutOfMemory (out of memory)`; create line has `command_lists=0, segments=0`; Wait line has `error=DeviceLost (device lost)`; total `[nyxia-d3d12]` lines are 3; zero `submit ok`.

Child scenarios `success_disabled_trace` and `success_enabled_trace`:

- wrapper with no faults; perform successful execute (one closed list), signal value 1, wait value 1; child asserts `S_OK`/success and prints marker.
- disabled child (`env_remove("NYXIA_TRACE_D3D12")`): parent asserts zero occurrences of `[nyxia-d3d12]`, `submit ok`, or `submit failed`.
- enabled child (`env("NYXIA_TRACE_D3D12", "1")`): parent asserts exactly 3 `submit ok` lines with the three operation names and expected queue/count/fence context, zero `submit failed`, and total `[nyxia-d3d12]` lines are 3.

No child test asserts or prints machine paths, raw live addresses, session IDs, or archive/title data. All queue/list/fence values and errors are synthetic.

---

## 8. Exact file-touch matrix

### Created

| File | Contents |
|---|---|
| `designs/m8l-queue-submit-diag-plan.md` | This plan; created by planner, author leaves unchanged |
| `crates/nyxia-d3d12/tests/queue_submit_diag_tests.rs` | New clean-room synthetic behavior/child-process tests and local `SubmitDiagHost` wrapper per section 7 |

### Modified

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/queue.rs` | Add private diagnostic constants/enums/formatter/sanitization/emission/rate-limit helpers and private inline unit tests; route Execute flush/submit results and Signal/Wait create/begin/end/submit errors and success traces through them; preserve all handler signatures, vtables, state, and returns. No `pub` additions. |

### Explicitly untouched

| Path(s) | Why untouched |
|---|---|
| `crates/nyxia-d3d12/src/device.rs`, `device_stubs.rs`, `types.rs`, `trace.rs`, `resource.rs` | Owned by parallel slice #135; `trace.rs` already exports `d3d12_trace_enabled`, and queue types/error text are reused read-only |
| `crates/nyxia-d3d12/src/cmdlist.rs` and new command-list tests/designs | Owned by parallel slice #136; `collect_closed_segments` and `ID3D12GraphicsCommandList` are consumed read-only |
| `crates/nyxia-d3d12/src/lib.rs`, `com.rs`, `fence.rs`, `xbox_device.rs`, `exports.rs`, `heap.rs`, `device_registry.rs`, `allocator.rs`, `blob.rs`, `dxgi.rs`, `pipeline.rs`, `root_sig.rs`, `shader.rs`, `dxbc.rs`, `dxil.rs` | No public API, COM/vtable, fence, device, or unrelated diagnostics changes |
| `crates/nyxia-d3d12/tests/queue_vtable_tests.rs`, `mock_bridge_tests.rs`, `vk_bridge_e2e.rs`, `xbox_device_tests.rs`, all other tests and `tests/fixtures/**` | Existing regression coverage must pass unchanged; new tests live only in the new test file |
| `crates/nyxia-d3d12/Cargo.toml`, workspace `Cargo.toml`, `Cargo.lock`, `THIRD_PARTY.md` | No dependencies/features/workspace changes |
| `crates/nyxia-app/**`, `crates/nyxia-hle/**`, other workspace crates | No app/HLE edits; queue public signatures unchanged |
| `AGENTS.md`, `README.md`, `tools/**`, `.github/**`, `docs/**`, `designs/**` other than this plan (including `m8k-queue-vtable-plan.md` and parallel #135/#136 plans) | No policy/CI/tool/doc/prior-plan edits |
| Base repository (`main`) and other worktrees | Read-only; planner performed no edit/stage/commit or GitHub operation |

---

## 9. Verification gates and hygiene on final head

The author runs these on the final head in the slice worktree, after refreshing affected artifacts and with the shared CPU build lock `cpu-heavy.lock` acquired atomically before any cargo command and released in a `finally` block (never build while a GPU/runtime probe is active):

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo test --release -p nyxia-d3d12 --test queue_submit_diag_tests --locked
cargo build -p nyxia-app --locked
python tools/privacy_scan.py .
python -I tools/privacy_scan.py --self-test
```

- Stale shared-target hygiene: ensure the two touched Rust files have current mtimes; if a shared `CARGO_TARGET_DIR` could hide prior artifacts, clean only affected package/test targets under the lock or otherwise force a fresh rebuild of the package, without cleaning unrelated lanes. Never let formatting rewrite untouched workspace files: if `cargo fmt --all -- --check` fails in the new code, format only the two touched Rust files and re-run the check.
- Expected results: formatting clean; rustdoc exits 0 with `-D warnings`; check/test/build exit 0; existing `queue_vtable_tests`, `mock_bridge_tests`, `vk_bridge_e2e` (non-ignored default behavior), and new inline/integration tests pass; release scoped test passes with ICF-safe assertions; privacy scan reports `0 hit(s)` and self-test succeeds. Record actual counts only in the PR body, never in docs.
- No live GPU probe is required for this diagnostic-only slice. If the author optionally runs a privacy-safe scratch smoke/probe, it must use `heavy.lock` (released in `finally`), keep any scratch artifacts/logs outside git scratch space, never commit or quote raw logs/paths/addresses/session IDs, and report only a privacy-safe summary (zero host/guest faults). Do not expand scope into device/cmdlist files.

### Privacy-safe PR expectations

- PR references `Closes #137`, branch `feat/137-m8l-queue-submit-diag`, and records live local gate results/counts only in the PR body.
- Evidence lines:
  - `Demo: cargo test --workspace --locked` (new inline queue diagnostics tests + `queue_submit_diag_tests` + existing regressions pass; counts only in PR body)
  - `Visual: not applicable — no rendering or GUI code changed`
  - `Reuses: gantry_host_api::{HostGpu, GpuError, SubmitDesc, mock::MockHost}, crate::trace::d3d12_trace_enabled, existing queue vtables/handlers`
  - `Removes: silent discard of HostGpu::submit errors in queue_execute_command_lists and silent submit/pre-submit failures in queue_signal/queue_wait`
- No machine paths, worktree paths, session IDs, raw live logs/addresses, title/archive names, or third-party emulator/runtime content in code, tests, plan, or PR.
