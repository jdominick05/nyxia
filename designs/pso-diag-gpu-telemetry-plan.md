# Design Plan: Opt-in PSO Failure Diagnostics and GPU Execution Milestone Telemetry

Issue: `#212` (`feat(d3d12,app): opt-in PSO failure diagnostics and GPU execution milestone telemetry`)

## Scope and Exclusive File Ownership

Allowed implementation files (strictly bounded):

1. `crates/nyxia-d3d12/src/shader.rs`
2. `crates/nyxia-d3d12/src/trace.rs`
3. `crates/nyxia-d3d12/src/device.rs`
4. `crates/nyxia-d3d12/src/cmdlist.rs`
5. `crates/nyxia-d3d12/src/queue.rs`
6. `crates/nyxia-app/src/boot_summary.rs`
7. `crates/nyxia-app/src/boot_cli.rs`

Files explicitly **not** modified by this slice:

- `crates/nyxia-d3d12/src/dxil.rs` (owned by parallel track)
- `crates/nyxia-d3d12/src/dxil_scan.rs` (owned by parallel track)
- `crates/nyxia-d3d12/src/lib.rs` (owned by parallel track; `pub mod trace;` is already exported, so `nyxia-app` imports directly from `nyxia_d3d12::trace`)
- `crates/nyxia-app/src/main.rs` (owned by parallel track)
- `crates/nyxia-hle/*` (owned by parallel track)

### Out-of-List File Flag: `crates/nyxia-d3d12/src/dxgi.rs` (Recommended 1-Line Follow-Up / Ownership Confirmation)

Inspection of `crates/nyxia-d3d12/src/dxgi.rs` confirmed two facts:

1. **Swapchain presents bypass `queue.rs`:** `swap_chain_present` (line 1432, also invoked by `swap_chain_present1` at line 1489) calls `sc.state.frame_sink.publish(...)` directly at line 1476 without going through `CommandQueueState::present_resource`.
2. **Synchronous readback completion lives in `dxgi.rs`:** `StagingReadback::readback_texture_rgba8` (line 1068, shared by both `swap_chain_present` and `CommandQueueState::present_resource`) is the only place in `nyxia-d3d12` outside `fence.rs` that pairs `host.submit(...)` (line 1126) directly with `host.wait_fence(..., None)?` (line 1127).

**Recommendation for `presented_frames`:**

- **Preferred (requires owner approval to add `dxgi.rs` to this slice):** add a single call `crate::trace::record_presented_frame();` in `swap_chain_present` immediately after `sc.state.frame_sink.publish(...)` (line 1476). Combined with `queue.rs` `CommandQueueState::present_resource` (both headless and published branches), every present is counted exactly once across both library tests and CLI probes.
- **Fallback (if `dxgi.rs` stays untouched):** in `boot_cli.rs`, populate `gpu_milestones.presented_frames` with `milestones.presented_frames.max(dump_outcome.frames_presented)` (where `dump_outcome.frames_presented` comes from `FrameSink::frame_count()`). This covers swapchain-only and direct-only runs accurately, though a run mixing both swapchain presents and *headless* direct presents (with no `FrameSink`) would undercount, and direct unit tests calling `IDXGISwapChain3::Present` without `FrameSink` inspection would not observe the global counter increment.

Note on `fence.rs` (not in scope): `fence_set_event_on_completion` calls `host.wait_fence(...)` (blocking or spawned thread) and `fence_get_completed_value` queries `host.fence_value(...)`. See the `completed_gpu_submissions` semantics section below for how `queue.rs` reports host-accepted submissions honestly without touching `fence.rs`.

---

## 1. Shader Cache Hit/Miss Reporting (`crates/nyxia-d3d12/src/shader.rs`)

Add a small result struct and an info-returning variant of `get_or_compile_with_root` while keeping `get_or_compile_with_root` and `get_or_compile` 100% backward-compatible.

```rust
/// Result of resolving a shader blob through [`ShaderCache`].
pub struct ShaderCompileResult {
    /// Compiled or cached SPIR-V words.
    pub words: Arc<Vec<u32>>,
    /// `true` if returned from the in-memory BLAKE3 cache; `false` if freshly compiled.
    pub cache_hit: bool,
}

impl ShaderCache {
    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, reporting whether the result was a cache hit.
    pub fn get_or_compile_with_root_info(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        // Same validation, BLAKE3 key calculation, and read-lock lookup as today.
        // On cache hit:
        //   self.hits.fetch_add(1, Ordering::Relaxed);
        //   return Ok(ShaderCompileResult { words: Arc::clone(cached), cache_hit: true });
        // On cache miss:
        //   let words = compile_shader_blob_with_root(bytes, expected_stage, root_sig)?;
        //   ... insert under write lock ...
        //   self.misses.fetch_add(1, Ordering::Relaxed);
        //   Ok(ShaderCompileResult { words: Arc::clone(entry), cache_hit: false })
    }

    pub fn get_or_compile_with_root(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    ) -> Result<Arc<Vec<u32>>, ShaderBridgeError> {
        self.get_or_compile_with_root_info(bytes, expected_stage, root_sig)
            .map(|res| res.words)
    }
}
```

Existing hit/miss atomic semantics on `ShaderCache` are preserved verbatim: failed compilations return `Err` before insertion and do not increment `hits` or `misses`.

---

## 2. Trace Helper & Milestone Counters (`crates/nyxia-d3d12/src/trace.rs`)

### 2.1 PSO Diagnostic Types, Ordinal, and Formatter

Every emitted PSO diagnostic line (gated behind `d3d12_trace_enabled()`, zero formatting/atomic/stderr overhead when disabled) must contain all seven fields:

1. `ordinal`: monotonic atomic pipeline creation ordinal (`u64`, 1-based via `fetch_add(1, Ordering::Relaxed) + 1`, touched **only** when `d3d12_trace_enabled()` is `true`)
2. `stage`: fixed static label (`compute`, `vertex`, `pixel`)
3. `duration_us`: compilation duration in microseconds (`u64`, saturating conversion from `Duration::as_micros()`)
4. `cache`: `hit` or `miss`
5. `error`: privacy-safe static error string (`none` on success; static variant/message only on failure, never guest memory, paths, raw sizes, or addresses)
6. `category`: fixed snake_case token (`ok`, `malformed_shader`, `unsupported_shader`, `unsupported_dxil`, `gfx10_spv_error`, `host_pipeline_error`)
7. `ok_count`: cumulative successful pipeline count (`successful_compute_psos + successful_graphics_psos`)

Proposed signatures:

```rust
/// Shader stage token for opt-in PSO diagnostic lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoTraceStage {
    Compute,
    Vertex,
    Pixel,
}

impl PsoTraceStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Vertex => "vertex",
            Self::Pixel => "pixel",
        }
    }
}

/// Failure category token for opt-in PSO diagnostic lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoFailureCategory {
    Ok,
    MalformedShader,
    UnsupportedShader,
    UnsupportedDxil,
    Gfx10SpvError,
    HostPipelineError,
}

impl PsoFailureCategory {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::MalformedShader => "malformed_shader",
            Self::UnsupportedShader => "unsupported_shader",
            Self::UnsupportedDxil => "unsupported_dxil",
            Self::Gfx10SpvError => "gfx10_spv_error",
            Self::HostPipelineError => "host_pipeline_error",
        }
    }
}

/// Value-type payload for formatting one PSO diagnostic line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PsoDiagEvent {
    pub ordinal: u64,
    pub stage: PsoTraceStage,
    pub duration_us: u64,
    pub cache_hit: bool,
    pub category: PsoFailureCategory,
    pub error: &'static str,
    pub ok_count: u64,
}

/// Allocate the next monotonic PSO creation ordinal.
/// Callers must guard this behind [`d3d12_trace_enabled`] to keep the disabled path zero-cost.
#[must_use]
pub fn next_pso_ordinal() -> u64 {
    static NEXT_ORDINAL: AtomicU64 = AtomicU64::new(1);
    NEXT_ORDINAL.fetch_add(1, Ordering::Relaxed)
}

/// Pure single-line formatter for opt-in PSO diagnostics.
#[must_use]
pub fn format_pso_diag_trace(event: PsoDiagEvent) -> String {
    let cache = if event.cache_hit { "hit" } else { "miss" };
    format!(
        "[nyxia-d3d12] pso ordinal={} stage={} duration_us={} cache={} category={} error={} ok_count={}",
        event.ordinal,
        event.stage.as_str(),
        event.duration_us,
        cache,
        event.category.as_str(),
        event.error,
        event.ok_count,
    )
}

/// Emit one PSO diagnostic line when `NYXIA_TRACE_D3D12` is enabled.
///
/// No cap is applied beyond env gating because PSO creation is low-frequency relative to
/// per-draw calls and callers need full visibility into first and subsequent pipeline failures.
/// Disabled path returns immediately before formatting, touching atomics, or writing stderr.
pub fn trace_pso_diag(event: PsoDiagEvent) {
    if !d3d12_trace_enabled() {
        return;
    }
    eprintln!("{}", format_pso_diag_trace(event));
}
```

### 2.2 Error Classification Helpers (Privacy-Safe Static Strings Only)

Place pure static classifiers in `trace.rs` (or `device.rs` referencing `PsoFailureCategory`; keeping `classify_shader_bridge_error` in `trace.rs` keeps both unit tests and callers centralized):

```rust
#[must_use]
pub fn classify_shader_bridge_error(
    err: &crate::shader::ShaderBridgeError,
) -> (PsoFailureCategory, &'static str) {
    match err {
        crate::shader::ShaderBridgeError::Malformed(msg) => {
            (PsoFailureCategory::MalformedShader, *msg)
        }
        crate::shader::ShaderBridgeError::Unsupported(msg) => {
            (PsoFailureCategory::UnsupportedShader, *msg)
        }
        crate::shader::ShaderBridgeError::UnsupportedDxil(msg) => {
            (PsoFailureCategory::UnsupportedDxil, *msg)
        }
        crate::shader::ShaderBridgeError::Gfx10Spv(_) => {
            // Static string only: avoids leaking dynamic internal IR/register/offset text.
            (PsoFailureCategory::Gfx10SpvError, "gfx10_spv_error")
        }
    }
}

#[must_use]
pub fn classify_host_pipeline_error(err: &gantry_host_api::GpuError) -> &'static str {
    match err {
        gantry_host_api::GpuError::Unsupported(msg) => *msg,
        gantry_host_api::GpuError::InvalidArgument(msg) => *msg,
        gantry_host_api::GpuError::OutOfMemory => "out_of_memory",
        gantry_host_api::GpuError::DeviceLost => "device_lost",
        _ => "host_pipeline_error",
    }
}
```

### 2.3 Thread-Safe Atomic `GpuExecutionMilestones` Counters & Snapshot

Always active (independent of `NYXIA_TRACE_D3D12`) so `--probe-summary-json` reports accurate counts without requiring trace stderr output. Each increment is a single relaxed atomic `fetch_add(1, Ordering::Relaxed)`.

```rust
/// Thread-safe atomic counters for the 7 GPU execution milestones.
#[derive(Debug, Default)]
pub struct GpuExecutionMilestones {
    pub successful_compute_psos: AtomicU64,
    pub successful_graphics_psos: AtomicU64,
    pub compute_dispatches: AtomicU64,
    pub draw_calls: AtomicU64,
    pub command_list_submissions: AtomicU64,
    pub completed_gpu_submissions: AtomicU64,
    pub presented_frames: AtomicU64,
}

/// Plain-data snapshot of [`GpuExecutionMilestones`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuExecutionMilestonesSnapshot {
    pub successful_compute_psos: u64,
    pub successful_graphics_psos: u64,
    pub compute_dispatches: u64,
    pub draw_calls: u64,
    pub command_list_submissions: u64,
    pub completed_gpu_submissions: u64,
    pub presented_frames: u64,
}

impl GpuExecutionMilestonesSnapshot {
    /// Total successful PSOs across compute and graphics stages.
    #[must_use]
    pub const fn total_successful_psos(self) -> u64 {
        self.successful_compute_psos
            .saturating_add(self.successful_graphics_psos)
    }

    /// Component-wise saturating difference (`self - baseline`).
    /// Enables concurrent tests/probes to measure deltas without mutating global state.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            successful_compute_psos: self
                .successful_compute_psos
                .saturating_sub(baseline.successful_compute_psos),
            successful_graphics_psos: self
                .successful_graphics_psos
                .saturating_sub(baseline.successful_graphics_psos),
            compute_dispatches: self
                .compute_dispatches
                .saturating_sub(baseline.compute_dispatches),
            draw_calls: self.draw_calls.saturating_sub(baseline.draw_calls),
            command_list_submissions: self
                .command_list_submissions
                .saturating_sub(baseline.command_list_submissions),
            completed_gpu_submissions: self
                .completed_gpu_submissions
                .saturating_sub(baseline.completed_gpu_submissions),
            presented_frames: self
                .presented_frames
                .saturating_sub(baseline.presented_frames),
        }
    }
}

impl GpuExecutionMilestones {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            successful_compute_psos: AtomicU64::new(0),
            successful_graphics_psos: AtomicU64::new(0),
            compute_dispatches: AtomicU64::new(0),
            draw_calls: AtomicU64::new(0),
            command_list_submissions: AtomicU64::new(0),
            completed_gpu_submissions: AtomicU64::new(0),
            presented_frames: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> GpuExecutionMilestonesSnapshot {
        GpuExecutionMilestonesSnapshot {
            successful_compute_psos: self.successful_compute_psos.load(Ordering::Acquire),
            successful_graphics_psos: self.successful_graphics_psos.load(Ordering::Acquire),
            compute_dispatches: self.compute_dispatches.load(Ordering::Acquire),
            draw_calls: self.draw_calls.load(Ordering::Acquire),
            command_list_submissions: self.command_list_submissions.load(Ordering::Acquire),
            completed_gpu_submissions: self.completed_gpu_submissions.load(Ordering::Acquire),
            presented_frames: self.presented_frames.load(Ordering::Acquire),
        }
    }

    pub fn reset(&self) {
        self.successful_compute_psos.store(0, Ordering::Release);
        self.successful_graphics_psos.store(0, Ordering::Release);
        self.compute_dispatches.store(0, Ordering::Release);
        self.draw_calls.store(0, Ordering::Release);
        self.command_list_submissions.store(0, Ordering::Release);
        self.completed_gpu_submissions.store(0, Ordering::Release);
        self.presented_frames.store(0, Ordering::Release);
    }
}

static GPU_MILESTONES: GpuExecutionMilestones = GpuExecutionMilestones::new();

#[must_use]
pub fn gpu_execution_milestones() -> &'static GpuExecutionMilestones {
    &GPU_MILESTONES
}

#[must_use]
pub fn snapshot_gpu_execution_milestones() -> GpuExecutionMilestonesSnapshot {
    GPU_MILESTONES.snapshot()
}

pub fn reset_gpu_execution_milestones() {
    GPU_MILESTONES.reset();
}

pub fn record_successful_compute_pso() -> u64 {
    let prev = GPU_MILESTONES
        .successful_compute_psos
        .fetch_add(1, Ordering::AcqRel);
    let gfx = GPU_MILESTONES
        .successful_graphics_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(gfx)
}

pub fn record_successful_graphics_pso() -> u64 {
    let prev = GPU_MILESTONES
        .successful_graphics_psos
        .fetch_add(1, Ordering::AcqRel);
    let comp = GPU_MILESTONES
        .successful_compute_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(comp)
}

pub fn record_compute_dispatch() {
    GPU_MILESTONES
        .compute_dispatches
        .fetch_add(1, Ordering::Relaxed);
}

pub fn record_draw_call() {
    GPU_MILESTONES.draw_calls.fetch_add(1, Ordering::Relaxed);
}

pub fn record_command_list_submission() {
    GPU_MILESTONES
        .command_list_submissions
        .fetch_add(1, Ordering::Relaxed);
}

pub fn record_completed_gpu_submission() {
    GPU_MILESTONES
        .completed_gpu_submissions
        .fetch_add(1, Ordering::Relaxed);
}

pub fn record_presented_frame() {
    GPU_MILESTONES
        .presented_frames
        .fetch_add(1, Ordering::Relaxed);
}
```

Note on `record_successful_compute_pso` / `record_successful_graphics_pso`: returning the combined cumulative `ok_count` lets `device.rs` avoid an extra load when emitting `trace_pso_diag`.

Note on disabled-trace overhead: when `NYXIA_TRACE_D3D12` is unset, `trace_pso_diag` returns on the first line after checking `OnceLock<bool>`, and `device.rs` skips `Instant::now()` and `next_pso_ordinal()` completely.

---

## 3. Exact Call Sites

### 3.1 `crates/nyxia-d3d12/src/device.rs`

1. **`create_compute_pipeline_state_object` (line 1735)** — shared by both public `dev_create_compute_pipeline_state` (slot 11) and Xbox `dev_xbox_create_compute_pipeline_state_x` (slot 62):
   - Capture `let trace_on = d3d12_trace_enabled();`
   - Capture `let ordinal = trace_on.then(next_pso_ordinal);`
   - Capture `let started = trace_on.then(std::time::Instant::now);`
   - Call `dev.state.shader_cache.get_or_compile_with_root_info(cs_bytes, ShaderStage::Compute, Some(rs_meta))`.
   - On `Err(err)`:
     - If `trace_on`: compute `duration_us`, classify with `classify_shader_bridge_error(&err)`, read `ok_count = snapshot_gpu_execution_milestones().total_successful_psos()`, emit `trace_pso_diag(PsoDiagEvent { ordinal, stage: Compute, duration_us, cache_hit: false, category, error, ok_count })`.
     - Return `Err(E_FAIL)` (unchanged).
   - On `Ok(compiled)`:
     - Call `dev.state.host.create_compute_pipeline(&pipe_desc)`.
     - On `Err(err)`:
       - If `trace_on`: compute `duration_us`, classify with `classify_host_pipeline_error(&err)`, read `ok_count = snapshot_gpu_execution_milestones().total_successful_psos()`, emit `trace_pso_diag(PsoDiagEvent { ordinal, stage: Compute, duration_us, cache_hit: compiled.cache_hit, category: HostPipelineError, error, ok_count })`.
       - Return `Err(E_FAIL)` (unchanged).
     - On `Ok(id)`:
       - **Always** call `let ok_count = record_successful_compute_pso();`
       - If `trace_on`: compute `duration_us`, emit `trace_pso_diag(PsoDiagEvent { ordinal, stage: Compute, duration_us, cache_hit: compiled.cache_hit, category: Ok, error: "none", ok_count })`.
       - Return `Ok(new_compute_pipeline(...))`.

2. **`dev_create_graphics_pipeline_state` (line 1794)**:
   - After input validation succeeds (`vs`/`ps` bytecode slices and `rs` resolved), capture `trace_on`, single shared `ordinal = trace_on.then(next_pso_ordinal)`.
   - Vertex shader stage:
     - Capture `vs_started = trace_on.then(std::time::Instant::now);`
     - Call `get_or_compile_with_root_info(vs_bytes, ShaderStage::Vertex, Some(&rs_meta))`.
     - On `Err(err)`: if `trace_on`, emit `stage: Vertex`, `cache_hit: false`, classified `(category, error)`, current `ok_count`. Return `E_FAIL`.
     - On `Ok(vs_compiled)`: save `vs_duration_us` (if `trace_on`) and `vs_cache_hit = vs_compiled.cache_hit`.
   - Pixel shader stage:
     - Capture `ps_started = trace_on.then(std::time::Instant::now);`
     - Call `get_or_compile_with_root_info(ps_bytes, ShaderStage::Fragment, Some(&rs_meta))`.
     - On `Err(err)`: if `trace_on`, emit `stage: Vertex` (`category: Ok`, `error: "none"`, `vs_duration_us`, `vs_cache_hit`, current `ok_count`) and `stage: Pixel` (classified `(category, error)`, `cache_hit: false`, `ps_duration_us`, current `ok_count`). Return `E_FAIL`.
     - On `Ok(ps_compiled)`: save `ps_duration_us` (if `trace_on`) and `ps_cache_hit = ps_compiled.cache_hit`.
   - Input layout / RTV / DSV validation keeps its existing `E_INVALIDARG` returns unchanged.
   - Host creation `dev.state.host.create_graphics_pipeline(&pipe_desc)`:
     - On `Err(err)`: if `trace_on`, emit `stage: Vertex` (`category: Ok`, `error: "none"`, current `ok_count`) and `stage: Pixel` (`category: HostPipelineError`, `error: classify_host_pipeline_error(&err)`, `cache_hit: ps_cache_hit`, `ps_duration_us`, current `ok_count`). Return `E_FAIL`.
     - On `Ok(id)`:
       - **Always** call `let ok_count = record_successful_graphics_pso();`
       - If `trace_on`, emit `stage: Vertex` (`category: Ok`, `error: "none"`, `vs_duration_us`, `vs_cache_hit`, `ok_count`) and `stage: Pixel` (`category: Ok`, `error: "none"`, `ps_duration_us`, `ps_cache_hit`, `ok_count`).

### 3.2 `crates/nyxia-d3d12/src/cmdlist.rs`

1. `cmd_draw_instanced` (line 1035): call `crate::trace::record_draw_call();` only when `obj.state.host.draw(cmd, args)` returns `Ok(())`.
2. `cmd_draw_indexed_instanced` (line 1064): call `crate::trace::record_draw_call();` only when `obj.state.host.draw_indexed(cmd, args)` returns `Ok(())`.
3. `cmd_dispatch` (line 1095): call `crate::trace::record_compute_dispatch();` only when `obj.state.host.dispatch(cmd, DispatchArgs::new(x, y, z))` returns `Ok(())`.

Failed calls and calls on closed/invalid lists do not increment the milestone counters. `Recording` layout is untouched.

### 3.3 `crates/nyxia-d3d12/src/queue.rs`

1. `queue_execute_command_lists` (line 472, inside `if !ids.is_empty()` at line 516):
   - Call `crate::trace::record_command_list_submission();` immediately before `obj.state.host.submit(&SubmitDesc::new(&ids))`.
   - Inside the `Ok(())` arm (line 518), call `crate::trace::record_completed_gpu_submission();`.
   - **Important semantic note:** `queue_signal` and `queue_wait` submit empty copy command lists strictly for timeline fence operations and are **not** counted in `command_list_submissions`. In addition, `HostGpu::submit` is asynchronous: returning `Ok(())` means the submission was *accepted by the host queue*, not yet confirmed retired on the GPU via a timeline fence wait (`wait_fence` lives in `fence.rs` and `dxgi.rs`). This keeps the invariant `completed_gpu_submissions <= command_list_submissions` exact and documents the distinction honestly.
2. `CommandQueueState::present_resource` (line 185):
   - In the headless branch (`let Some(sink) = self.resolve_frame_sink() else`, line 193): call `crate::trace::record_presented_frame();` alongside `self.presented_frames.fetch_add(1, Ordering::AcqRel);`.
   - In the published branch (line 228): call `crate::trace::record_presented_frame();` alongside `self.presented_frames.fetch_add(1, Ordering::AcqRel);` right before `sink.publish(...)`.
   - Validation failures and `sink.is_stop_requested()` do not increment the counter.

(And see the `dxgi.rs` flag above for `IDXGISwapChain3::Present` / `Present1`.)

---

## 4. Schema Decision & `nyxia-app` Wiring

### 4.1 Schema Version Decision: Additive `gpu_milestones` Under Schema v1

Keep `BOOT_SUMMARY_SCHEMA_VERSION = 1` and add `gpu_milestones` with `#[serde(default)]`, following the exact existing precedent in `crates/nyxia-app/src/boot_summary.rs` (lines 149-156) where `frames_presented`, `first_frame_dumped`, and `first_frame_dimensions` were added to schema v1 without bumping `schema_version`:

```rust
/// GPU execution milestone counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootGpuMilestonesSummary {
    pub(crate) successful_compute_psos: u64,
    pub(crate) successful_graphics_psos: u64,
    pub(crate) compute_dispatches: u64,
    pub(crate) draw_calls: u64,
    pub(crate) command_list_submissions: u64,
    pub(crate) completed_gpu_submissions: u64,
    pub(crate) presented_frames: u64,
}
```

Add to `BootProbeSummary` (after `first_frame_dimensions`, preserving deterministic declaration/serialization order):

```rust
    /// GPU execution milestone counters observed during the probe.
    #[serde(default)]
    pub(crate) gpu_milestones: BootGpuMilestonesSummary,
```

Rationale:
- Legacy v1 JSON lacking `gpu_milestones` still deserializes cleanly to all zeros.
- Existing `schema_version == 1` assertions in `boot_summary.rs` and `boot_cli.rs` remain valid and backward-compatible with external consumers of `--probe-summary-json`.
- `BootProbeSummary::error(...)` initializes `gpu_milestones: BootGpuMilestonesSummary::default()`, which `boot_cli.rs` populates with any milestones recorded prior to failure.
- Leave `verbose_diagnostic_line` unchanged to avoid breaking existing exact-line assertions in `boot_cli.rs` and `boot_summary.rs`.

### 4.2 `crates/nyxia-app/src/boot_cli.rs`

Use **delta snapshotting** instead of global `reset()` so concurrent unit tests inside `cargo test` never clobber one another:

- In `BootProbeFacts`, add:
  ```rust
  gpu_milestones: BootGpuMilestonesSummary,
  ```
- In `run_boot_probe_with_facts_and_dump_inner`:
  - For `BootStage::Map`: GPU runtime is skipped, so `gpu_milestones` is `BootGpuMilestonesSummary::default()` (all zeros).
  - For `BootStage::Init | BootStage::Entry`:
    - Capture `let milestones_before = nyxia_d3d12::trace::snapshot_gpu_execution_milestones();` before entering guest code (right after `d3d_ctx` setup).
    - Compute `let delta = nyxia_d3d12::trace::snapshot_gpu_execution_milestones().saturating_sub(milestones_before);` when building `BootProbeFacts` (and on early error return via `dump_outcome` or a tiny `milestones_out` out-parameter alongside `dump_outcome` so the `Err` summary also carries observed milestones).
    - Convert `delta` into `BootGpuMilestonesSummary`.
    - If `dxgi.rs` is not added to this slice, set `presented_frames: delta.presented_frames.max(dump_outcome.frames_presented)`; if `dxgi.rs` **is** included, use `delta.presented_frames` directly.
- Populate `gpu_milestones: facts.gpu_milestones` in `run_boot_probe_cli_inner` (line 1181) and update `summary.gpu_milestones` on the `Err` path (line 1220).

### 4.3 Existing Tests to Update

- `crates/nyxia-app/src/boot_summary.rs`:
  - `sample_summary`: add `gpu_milestones: BootGpuMilestonesSummary::default()`.
  - `summary_json_schema_statuses_and_key_order`:
    - Add `"gpu_milestones"` to `sorted_object_keys(&value)` and to the top-level field-order array.
    - Assert `sorted_object_keys(&value["gpu_milestones"])` equals all 7 counter names sorted alphabetically.
    - Assert all 7 fields equal their expected values in both the normal case and `BootProbeSummary::error(...)`.
    - Assert `legacy_json` lacking `gpu_milestones` deserializes with all 7 counters equal to `0`.
- `crates/nyxia-app/src/boot_cli.rs`:
  - `boot_probe_cli_map_summary_and_verbosity`: assert `value["gpu_milestones"]` has all 7 counters equal to `0`.
  - `boot_probe_cli_entry_exited_summary_json`: assert `value["gpu_milestones"]` has all 7 counters present as `u64` (and `0` for synthetic no-GPU entry).
  - `boot_probe_summary_status_mapping_renders_all_terminal_states`: add `gpu_milestones: BootGpuMilestonesSummary::default()` to the `build` closure literal.
  - `boot_probe_cli_entry_timeout_*`: assert `summary["gpu_milestones"]` has all 7 counters present as `0`.
  - `boot_probe_cli_entry_faulted_*`: assert `summary["gpu_milestones"]` has all 7 counters present; if `dxgi.rs` is wired (or fallback `max`), assert `presented_frames >= 1`.

---

## 5. Privacy and Clean-Room Audit

| Check | Guarantee |
|---|---|
| No guest memory dereference for tracing | Trace helpers receive only `PsoDiagEvent` scalar/static values (`u64`, `bool`, enum, `&'static str`). |
| No host filesystem paths | Neither PSO trace lines nor `gpu_milestones` JSON contain paths. |
| No raw bytecode sizes or contents | PSO trace lines omit byte lengths, shader digests, and bytecode slices. |
| No raw addresses or handles | PSO trace lines omit `this`, `root_signature`, `desc`, and bytecode pointers. |
| No dynamic internal error strings from `gfx10-spv` | `ShaderBridgeError::Gfx10Spv(_)` maps to the static token `"gfx10_spv_error"`. |
| No title-specific names or external references | Only generic stage names, fixed category tokens, and numeric counters are emitted. |
| Disabled trace overhead | When `NYXIA_TRACE_D3D12` is unset, `device.rs` skips `Instant::now()`, `next_pso_ordinal()`, formatting, and stderr writes. |

---

## 6. Synthetic Test Plan

All unit tests use strictly synthetic in-memory payloads and mock/headless `HostGpu` implementations (no external assets, no title data).

1. **`crates/nyxia-d3d12/src/shader.rs`:**
   - `get_or_compile_with_root_info` returns `cache_hit == false` on first valid synthetic SPIR-V compile and `cache_hit == true` on second identical compile.
   - Cache failure returns `Err` without incrementing `hits` or `misses`.
   - Backward-compatible `get_or_compile_with_root` returns identical SPIR-V words.
2. **`crates/nyxia-d3d12/src/trace.rs`:**
   - `format_pso_diag_trace` verifies exact output format and presence of all 7 fields (`ordinal`, `stage`, `duration_us`, `cache`, `category`, `error`, `ok_count`) across `compute`/`vertex`/`pixel`, `hit`/`miss`, and all 6 `PsoFailureCategory` variants.
   - `classify_shader_bridge_error` maps `Malformed`, `Unsupported`, `UnsupportedDxil`, and `Gfx10Spv` to the exact expected categories and static strings (confirming `Gfx10Spv` emits static `"gfx10_spv_error"`).
   - `GpuExecutionMilestones` instance test (avoids cross-test interference on global atomics): increment each of the 7 counters, verify `snapshot()`, verify `saturating_sub(baseline)`, verify `total_successful_psos()`, and verify `reset()` zeroes all 7.
   - `trace_pso_diag` is a safe no-op when `NYXIA_TRACE_D3D12` is unset.
   - Privacy test: assert formatted PSO line contains no path separators, no `0x` hex addresses, and no byte-length fields.
3. **`crates/nyxia-d3d12/src/device.rs`, `cmdlist.rs`, `queue.rs`:**
   - Use delta snapshots (`let before = snapshot_gpu_execution_milestones(); ... let delta = snapshot_gpu_execution_milestones().saturating_sub(before);`) or serialized test guard where global counters are observed so parallel tests remain deterministic.
   - Compute PSO success increments `successful_compute_psos` by 1; malformed compute shader leaves counter unchanged.
   - Graphics PSO success increments `successful_graphics_psos` by 1; malformed VS or PS leaves counter unchanged.
   - `DrawInstanced` and `DrawIndexedInstanced` each increment `draw_calls` when mock host returns `Ok(())`; `Dispatch` increments `compute_dispatches`.
   - `ExecuteCommandLists` with non-empty closed segments increments `command_list_submissions` and, on `Ok(())`, increments `completed_gpu_submissions`. Failed `submit` increments `command_list_submissions` only.
   - `CommandQueueState::present_resource` increments `presented_frames` on both headless and published `Ok` paths (and not on invalid resource).
   - If `dxgi.rs` is approved: `IDXGISwapChain3::Present` increments `presented_frames` by 1.
4. **`crates/nyxia-app/src/boot_summary.rs` & `boot_cli.rs`:**
   - Schema v1 serialization, deterministic key order, all 7 `gpu_milestones` keys, error constructor, and legacy v1 JSON deserialization defaulting `gpu_milestones` to zeros.
   - CLI `map`, `entry` (`EXITED`, `TIMEOUT`, `FAULTED`) tests verifying `gpu_milestones` is present and valid in `--probe-summary-json`.
