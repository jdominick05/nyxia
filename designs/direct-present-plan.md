# Direct-Resource `FrameSink` Presentation Path on `ID3D12CommandQueue`

> Issue: `#193` (`feat(d3d12): add direct-resource FrameSink presentation path on ID3D12CommandQueue`)
> Branch: `feat/193-direct-present-framesink`
> Status: Design Plan (0-CPU Planner, read-only audit complete)

---

## 1. Objective & Scope

Add a reusable, clean-room direct-resource presentation path on `ID3D12CommandQueue` backed by one shared `HostGpu` texture-readback helper in `dxgi.rs`, so both `IDXGISwapChain3::Present` and direct queue presentation share the exact same staging-buffer lifecycle, row-pitch unpadding, pixel format conversion, and leak-free cleanup logic.

### Non-Goals & Deferred Work
- **No speculative Xbox queue vtable slot binding.** `ID3D12CommandQueueVtbl` stays untouched (`PUBLIC_QUEUE_SLOT_COUNT == 19`, `XBOX_QUEUE_EXT_SLOT_COUNT == 32`, total size 408 bytes). Wiring a guest-callable presentation slot into the vtable remains strictly demand-driven until observed live.
- **No `device.rs`, `exports.rs`, `cmdlist.rs`, `dxil.rs`, `device_stubs.rs`, `types.rs`, or `nyxia-app` edits.** Active runtime `FrameSink` fallback reuses the existing `D3D12RuntimeContext::current()` contract without altering device creation or runtime startup.
- **No `lib.rs` edits.** `crates/nyxia-d3d12/src/lib.rs` already exposes `pub mod dxgi;`, `pub mod queue;`, and re-exports `FrameSink`, `PresentedFrame`, `IDXGIFactory4`, and `IDXGISwapChain3`.

---

## 2. Verified Codebase Facts (Read-Only Audit)

| Area | Finding |
|---|---|
| `FrameSink` API (`crates/nyxia-d3d12/src/dxgi.rs`) | Concrete thread-safe struct (not a trait). Delivers frames via `FrameSink::publish(&self, frame: PresentedFrame)` (there is no `on_frame` method). Also provides `request_stop()`, `is_stop_requested()`, `latest_frame()`, `frame_count()`, and `wait_for_frame(min_frame_count, timeout)`. |
| `PresentedFrame` (`crates/nyxia-d3d12/src/dxgi.rs`) | Fields: `width: u32`, `height: u32`, `rgba8: Vec<u8>`, `frame_index: u64`, `elapsed_ms: f64`. |
| Active global/thread `FrameSink` (`crates/nyxia-d3d12/src/exports.rs`) | `D3D12RuntimeContext` stores `pub frame_sink: Arc<FrameSink>`. `D3D12RuntimeContext::current()` checks the thread-local stack `THREAD_CONTEXTS` first, then falls back to the most recently entered entry in process-wide `PROCESS_CONTEXTS`. |
| Live viewport wiring (`crates/nyxia-app/src/runtime.rs`) | `run_session_inner` builds `D3D12RuntimeContext` with `Arc::clone(frame_sink)` (the viewport's sink) and holds `d3d_ctx.enter()` for the session lifetime. Fallback to `D3D12RuntimeContext::current()` therefore delivers direct-presented frames directly to the live viewport with zero runtime changes. |
| `new_command_queue` callers | `device.rs`, `tests/queue_submit_diag_tests.rs`, and `tests/queue_vtable_tests.rs` all call `new_command_queue(host, upload_tracker, desc)`. Preserving this exact signature avoids touching any caller. |
| `ComObject::from_raw` (`crates/nyxia-d3d12/src/com.rs`) | Only checks `this.is_null()`. It does **not** validate arbitrary dangling/forged pointers. Additionally, `ComVtableSlotWrapper` replaces `obj.vtbl` with a cached wrapped pointer, so comparing `vtbl == &RESOURCE_VTBL` would falsely reject wrapped valid COM objects. |
| `ResourceInner` (`crates/nyxia-d3d12/src/resource.rs`) | Exposes `pub handle: ResourceHandle` (`Buffer(BufferId)` or `Texture { id: TextureId, format: Format }`) and `pub desc: D3D12_RESOURCE_DESC` (`dimension`, `width: u64`, `height: u32`, `sample_desc`, `flags`, `format`). |
| Existing leak / truncation issues in `dxgi.rs` | (1) `new_swap_chain` leaks `readback_cmd` if `host.create_fence(0)` fails. (2) `slice_pitch as u32` truncates silently without checking overflow. (3) `align_up_u32` performs unchecked addition and hard-codes `256` instead of reusing `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`. (4) `swap_chain_present` holds `sc.state.inner` mutex while calling `frame_sink.publish(...)`. |

---

## 3. Shared Readback Helper Design (`crates/nyxia-d3d12/src/dxgi.rs`)

Extract the readback resource lifecycle and texture-to-RGBA8 conversion from `swap_chain_present` into a cohesive `pub(crate)` component in `dxgi.rs`.

### 3.1 `pub(crate) struct StagingReadback`

Owns the reusable staging buffer, copy command list, and fence for a single readback stream, guaranteeing exact-once teardown via `Drop` (including partial-initialization failures).

```rust
pub(crate) struct StagingReadback {
    host: Arc<dyn HostGpu>,
    staging_buffer: Option<(BufferId, u64)>,
    cmd: CommandListId,
    fence: FenceId,
    fence_value: u64,
}

impl StagingReadback {
    /// Allocate a copy command list and timeline fence for texture readback.
    /// Cleans up `cmd` before returning `Err` if `create_fence` fails.
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> GpuResult<Self>;

    /// Copy a 2D color texture into a reusable readback staging buffer, wait on the
    /// readback fence, unpad rows, convert supported formats into tightly-packed RGBA8,
    /// and return `width * height * 4` bytes.
    pub(crate) fn readback_texture_rgba8(
        &mut self,
        tex_id: TextureId,
        width: u32,
        height: u32,
        format: Format,
    ) -> GpuResult<Vec<u8>>;
}

impl Drop for StagingReadback {
    fn drop(&mut self) {
        if let Some((buf_id, _)) = self.staging_buffer.take() {
            self.host.destroy_buffer(buf_id);
        }
        self.host.destroy_command_list(self.cmd);
        self.host.destroy_fence(self.fence);
    }
}
```

### 3.2 Pure Pixel Conversion & Layout Helpers

Keep math and pixel unpacking pure and independently testable:

```rust
/// Checked alignment helper reusing `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` (`256`).
#[inline]
const fn align_up_u32_checked(val: u32, align: u32) -> Option<u32>;

/// Bytes per texel used by the shared readback helper.
/// Preserves existing swapchain support (4 for 32bpp, 8 for RGBA16, 16 for RGBA32F).
const fn readback_bytes_per_pixel(format: Format) -> u32;

/// Compute `(unaligned_row_bytes, aligned_row_pitch, slice_pitch_u64)` with overflow checks.
/// Also verifies `slice_pitch_u64 <= u32::MAX` for `BufferTextureCopy::slice_pitch`.
fn compute_readback_layout(
    width: u32,
    height: u32,
    bpp: u32,
) -> GpuResult<(usize, u32, u64)>;

/// Unpad `row_pitch`-aligned rows from `raw` and convert pixels to tightly-packed RGBA8.
/// - `Format::R8G8B8A8Unorm | Format::R8G8B8A8UnormSrgb`: byte-exact copy.
/// - `Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb`: swap B and R (`[px[2], px[1], px[0], px[3]]`).
/// - `Format::R10G10B10A2Unorm`: unpack LE `u32` channels to 8-bit UNORM using exact integer math:
///   - `r8 = ((r10 * 255 + 511) / 1023) as u8`
///   - `g8 = ((g10 * 255 + 511) / 1023) as u8`
///   - `b8 = ((b10 * 255 + 511) / 1023) as u8`
///   - `a8 = (a2 * 85) as u8`
/// - Greater-than-32bpp swapchain formats (`bpp > 4`): preserves existing leading-4-bytes fallback
///   for `IDXGISwapChain3::Present` compatibility (direct queue presentation rejects these before readback).
fn unpack_rows_to_rgba8(
    raw: &[u8],
    width: u32,
    height: u32,
    format: Format,
    bpp: u32,
    row_bytes: usize,
    row_pitch: usize,
) -> Vec<u8>;
```

### 3.3 `readback_texture_rgba8` Execution & Error Invariants

1. Validate `width >= 1`, `height >= 1`, and compute `(row_bytes, row_pitch, slice_pitch)` via `compute_readback_layout`; return `Err(GpuError::InvalidArgument(...))` on zero dimension or arithmetic/`u32` overflow.
2. Check `self.staging_buffer`: if absent or `cached_size < slice_pitch`:
   - Take and destroy any old buffer **first** (`self.staging_buffer = None`), ensuring a failed `create_buffer` never leaves a stale/destroyed `BufferId` behind.
   - Create a new `MemoryClass::Readback` buffer with `BufferUsage { copy_dest: true, ..Default::default() }`.
   - Store `Some((new_buf_id, slice_pitch))`.
3. Increment `self.fence_value` with `checked_add` / `wrapping_add` (using `saturating_add(1)`? — wait: never stall at `u64::MAX`; `self.fence_value = self.fence_value.wrapping_add(1)` with `0` skipped is unreachable in practice; simple `self.fence_value += 1` matches `SwapChainState` behavior, or `checked_add(1).ok_or(...)` cleanly rejects theoretical overflow).
4. Record and submit on `self.cmd`:
   - `begin_command_list(self.cmd)?`
   - `barriers(self.cmd, &[Barrier::texture(tex_id, range, ResourceState::Common, ResourceState::CopySource)])?`
   - `copy_texture_to_buffer(self.cmd, &copy)?`
   - `barriers(self.cmd, &[Barrier::texture(tex_id, range, ResourceState::CopySource, ResourceState::Common)])?`
   - `end_command_list(self.cmd)?`
   - `submit(&SubmitDesc::new(&[self.cmd]).signalling(self.fence, next_val))?`
   - `wait_fence(self.fence, next_val, None)?`
5. Map staging buffer, copy into `raw: Vec<u8>`, **unconditionally** call `self.host.unmap_buffer(mapped)` before propagating any `read` error.
6. Return `Ok(unpack_rows_to_rgba8(&raw, width, height, format, bpp, row_bytes, row_pitch as usize))`.

### 3.4 Refactored `SwapChainState` & `swap_chain_present`

- Replace `staging_buffer`, `readback_cmd`, `readback_fence`, `fence_value` fields with `readback: StagingReadback` inside `SwapChainBuffers`.
- Declare `buffers: Vec<BackBuffer>` before `readback: StagingReadback` in `SwapChainBuffers` so default field drop order destroys back buffers before readback resources, eliminating the manual `Drop for SwapChainState`.
- In `new_swap_chain`, construct `StagingReadback::new(Arc::clone(&host)).map_err(|_| ())?`. If `create_fence` fails, `cmd` is cleaned up immediately.
- In `swap_chain_present`:
  1. Check `frame_sink.is_stop_requested()` -> `DXGI_ERROR_DEVICE_REMOVED`.
  2. Lock `sc.state.inner`, validate non-empty `buffers`, read `(tex_id, width, height, format)`, call `guard.readback.readback_texture_rgba8(tex_id, width, height, format)`.
  3. **Drop `guard` before** incrementing `frame_counter`, computing `elapsed_ms`, calling `sc.state.frame_sink.publish(...)`, and updating `current_index`.
  4. On `Err(_)`, return `E_FAIL`.

---

## 4. Direct-Resource Presentation on `ID3D12CommandQueue` (`crates/nyxia-d3d12/src/queue.rs`)

### 4.1 `CommandQueueState` Extensions (Signature-Compatible)

Add four private fields to `CommandQueueState` while leaving `new_command_queue(host, upload_tracker, desc)` unchanged:

```rust
pub struct CommandQueueState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Upload tracker for flushing persistently-mapped buffers before submit.
    pub upload_tracker: Arc<UploadTracker>,
    /// Queue description.
    pub desc: D3D12_COMMAND_QUEUE_DESC,
    /// Optional per-queue frame sink overriding `D3D12RuntimeContext::current()`.
    frame_sink: Mutex<Option<Arc<FrameSink>>>,
    /// Lazily initialized texture readback context (never allocated in headless mode).
    readback: Mutex<Option<StagingReadback>>,
    /// Count of validated direct-present calls (both published and headless).
    presented_frames: AtomicU64,
    /// Creation timestamp used for `PresentedFrame::elapsed_ms`.
    created_at: Instant,
}
```

### 4.2 Public Helper API on `CommandQueueState` and `ID3D12CommandQueue`

Provide ergonomic methods on `CommandQueueState` (mirroring `dxgi.rs` and `resource.rs` conventions), plus the requested `ID3D12CommandQueue` helpers (`ComObject<ID3D12CommandQueueVtbl, CommandQueueState>` allows inherent methods directly on `ID3D12CommandQueue` via `impl ID3D12CommandQueue` — verify in implementation; note that `ComObject` is defined in `crate::com`, so Rust orphan rules prevent inherent `impl` on a foreign-crate generic type alias unless defined as `pub fn` helpers or on `CommandQueueState`!):

> **Rust coherence note:** Because `ID3D12CommandQueue` is a type alias for `crate::com::ComObject<ID3D12CommandQueueVtbl, CommandQueueState>`, `ComObject` IS in the same crate (`nyxia-d3d12`), so `impl ID3D12CommandQueue` **is** legal in `queue.rs` (just note that specialized inherent impls on `ComObject<ID3D12CommandQueueVtbl, CommandQueueState>` are fine in Rust). Placing the core methods on `CommandQueueState` and thin delegating helpers on `ID3D12CommandQueue` gives callers clean access whether they hold `&CommandQueueState` or `&ID3D12CommandQueue`.

Exact method shapes:

```rust
impl CommandQueueState {
    /// Attach or clear a per-queue [`FrameSink`].
    /// When `None`, direct presentation falls back to `D3D12RuntimeContext::current()`.
    pub fn set_frame_sink(&self, sink: Option<Arc<FrameSink>>);

    /// Return the currently attached per-queue [`FrameSink`], if any.
    #[must_use]
    pub fn frame_sink(&self) -> Option<Arc<FrameSink>>;

    /// Total number of direct-resource presentations that passed validation
    /// (headless or published).
    #[must_use]
    pub fn presented_frame_count(&self) -> u64;

    /// Validate and present a live [`ID3D12Resource`] directly to the effective [`FrameSink`].
    pub fn present_resource(&self, resource: &ID3D12Resource) -> HRESULT;

    /// Raw-pointer wrapper around [`Self::present_resource`].
    ///
    /// Rejects null or misaligned pointers with `E_INVALIDARG`.
    ///
    /// # Safety
    /// Any non-null, properly aligned `resource` pointer must refer to a live
    /// `ID3D12Resource` COM object for the duration of this call.
    pub unsafe fn present_resource_ptr(&self, resource: *mut c_void) -> HRESULT;
}

impl ID3D12CommandQueue {
    /// Delegate to [`CommandQueueState::set_frame_sink`].
    pub fn set_frame_sink(&self, sink: Option<Arc<FrameSink>>);

    /// Delegate to [`CommandQueueState::presented_frame_count`].
    #[must_use]
    pub fn presented_frame_count(&self) -> u64;

    /// Delegate to [`CommandQueueState::present_resource`].
    pub fn present_resource(&self, resource: &ID3D12Resource) -> HRESULT;

    /// Delegate to [`CommandQueueState::present_resource_ptr`].
    ///
    /// # Safety
    /// Same safety contract as [`CommandQueueState::present_resource_ptr`].
    pub unsafe fn present_resource_ptr(&self, resource: *mut c_void) -> HRESULT;
}
```

### 4.3 Sink Resolution Precedence

```rust
fn resolve_frame_sink(&self) -> Option<Arc<FrameSink>> {
    let per_queue = self
        .frame_sink
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    if per_queue.is_some() {
        return per_queue;
    }
    D3D12RuntimeContext::current().map(|ctx| Arc::clone(&ctx.frame_sink))
}
```

- Per-queue sink overrides the runtime context sink when set (essential for unit tests and multi-viewport routing).
- When per-queue sink is `None`, falls back to `D3D12RuntimeContext::current()`.
- When both are `None`, runs in headless mode.

### 4.4 Resource Validation (`validate_presentable_resource`)

Check every condition before resolving readback resources or allocating anything on `HostGpu`:

| Check | Result on Failure |
|---|---|
| `resource.is_null()` or `(resource as usize) % align_of::<ID3D12Resource>() != 0` | `E_INVALIDARG` |
| `resource.state.inner.desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D` | `E_INVALIDARG` |
| `resource.state.inner.handle` is not `ResourceHandle::Texture { id, format }` | `E_INVALIDARG` |
| `desc.width == 0 \|\| desc.height == 0 \|\| desc.width > u64::from(u32::MAX)` | `E_INVALIDARG` |
| `desc.sample_desc.count > 1` (MSAA requires resolve first) | `E_INVALIDARG` |
| `desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0` | `E_INVALIDARG` |
| `!is_direct_present_format_supported(format)` | `E_INVALIDARG` |
| `compute_readback_layout(width, height, 4)` overflows | `E_INVALIDARG` |

**Supported direct-present formats** (`is_direct_present_format_supported`):
- `Format::R8G8B8A8Unorm` (pass-through)
- `Format::R8G8B8A8UnormSrgb` (pass-through)
- `Format::B8G8R8A8Unorm` (BGRA -> RGBA swizzle)
- `Format::B8G8R8A8UnormSrgb` (BGRA -> RGBA swizzle)
- `Format::R10G10B10A2Unorm` (10:10:10:2 packed LE `u32` -> RGBA8)

All other formats (depth/stencil, BCn compressed, float, integer, sub-32bpp, 64bpp/128bpp, unknown/typeless) return `E_INVALIDARG`.

### 4.5 Execution Flow (`present_resource`)

1. Call `validate_presentable_resource(resource)` -> `(tex_id, width, height, format)`. Return `E_INVALIDARG` on failure without touching `presented_frames`, `readback`, or any `FrameSink`.
2. Resolve effective sink via `resolve_frame_sink()`.
3. **Headless branch (`None`):** Increment `self.presented_frames.fetch_add(1, Ordering::AcqRel)` and return `S_OK`. Zero readback command lists, fences, or staging buffers allocated.
4. **Stop-requested branch (`Some(sink)` with `sink.is_stop_requested()`):** Return `DXGI_ERROR_DEVICE_REMOVED` immediately without allocating readback resources or publishing a frame.
5. **Readback branch (`Some(sink)`):**
   - Lock `self.readback`.
   - If `None`, lazily initialize via `StagingReadback::new(Arc::clone(&self.host))`. On `Err`, leave `None` and return `E_FAIL`.
   - Call `readback.readback_texture_rgba8(tex_id, width, height, format)`.
   - On `Err`: release lock and return `E_FAIL` without incrementing `presented_frames` or calling `sink.publish`.
   - **Drop `self.readback` mutex guard immediately.**
   - Note on poisoned GPU command list: `wait_fence` is called with `None` timeout (infinite wait), so failure indicates device loss or invalid handle rather than timeout. If desired, dropping `readback` via `guard.take()` on `Err` ensures no stale/poisoned command list is reused while `StagingReadback::drop` cleans up `staging_buffer`, `cmd`, and `fence` exactly once; document clearly that in-flight safety holds because `wait_fence` returned `Err` (or `submit` never succeeded).
6. Increment `frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel)` and compute `elapsed_ms = self.created_at.elapsed().as_secs_f64() * 1000.0`.
7. Call `sink.publish(PresentedFrame { width, height, rgba8, frame_index, elapsed_ms })` outside **all** queue locks.
8. Return `S_OK`.

> **State & usage invariant (for Vulkan/`VkHost` callers):** Presentable textures are transitioned `ResourceState::Common -> CopySource -> Common` during readback and must be created with `TextureUsage::copy_source = true` on backends that enforce usage flags (`VkHost`). `MockHost` accepts any texture ID regardless of usage flags.

---

## 5. Thread Safety, Locking & Lifetime Checklist

- **Zero nested locks (deadlock-free by construction):**
  - `CommandQueueState::frame_sink` lock is acquired and released in `resolve_frame_sink()` before touching `D3D12RuntimeContext::current()` (`PROCESS_CONTEXTS` lock), `CommandQueueState::readback` lock, or `FrameSink::inner` lock.
  - `CommandQueueState::readback` lock is released before calling `FrameSink::publish(...)`.
  - `SwapChainBuffers` lock is released before calling `FrameSink::publish(...)`.
- **Zero host resource leaks:**
  - `StagingReadback::new` destroys `cmd` if `create_fence` fails.
  - `StagingReadback::readback_texture_rgba8` destroys any superseded staging buffer and clears `self.staging_buffer` before allocating a replacement; `host.unmap_buffer(mapped)` always runs before returning any read error.
  - `StagingReadback::drop` destroys `staging_buffer` (if `Some`), `cmd`, and `fence` exactly once on drop (normal teardown or error path).
  - Headless and stop-requested calls never allocate `StagingReadback`.
- **ABI / COM safety:**
  - `ID3D12CommandQueueVtbl` is completely unchanged (408 bytes, 19 public + 32 discovery tail slots).
  - `present_resource_ptr` checks null and alignment before calling `ID3D12Resource::from_raw`, never checks raw `vtbl` pointer equality (which breaks under `ComVtableSlotWrapper`), and documents the exact live-pointer `# Safety` contract.

---

## 6. File-Touch Matrix

| File | Change |
|---|---|
| `crates/nyxia-d3d12/src/dxgi.rs` | Add `pub(crate) struct StagingReadback`, checked layout math (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`), `unpack_rows_to_rgba8` (RGBA8, BGRA8, R10G10B10A2, plus existing swapchain >32bpp fallback). Refactor `SwapChainBuffers` / `swap_chain_present` to use `StagingReadback` and release lock before `frame_sink.publish`. |
| `crates/nyxia-d3d12/src/queue.rs` | Add `frame_sink`, `readback`, `presented_frames`, `created_at` fields to `CommandQueueState` (signature of `new_command_queue` unchanged). Add `set_frame_sink`, `frame_sink`, `presented_frame_count`, `present_resource`, `present_resource_ptr` on `CommandQueueState` and delegating methods on `ID3D12CommandQueue`, plus `validate_presentable_resource`, `is_direct_present_format_supported`, and `resolve_frame_sink`. |
| `crates/nyxia-d3d12/tests/direct_present_tests.rs` | **New file.** Synthetic CPU-only unit/integration tests covering the full matrix in Section 7. |

### Explicitly Untouched (Parallel Work Isolation)
- `crates/nyxia-d3d12/src/dxil.rs`
- `crates/nyxia-d3d12/src/device.rs`
- `crates/nyxia-d3d12/src/device_stubs.rs`
- `crates/nyxia-d3d12/src/cmdlist.rs`
- `crates/nyxia-d3d12/src/types.rs`
- `crates/nyxia-d3d12/src/lib.rs`
- `crates/nyxia-d3d12/src/exports.rs`
- `crates/nyxia-d3d12/src/resource.rs`
- `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`
- `crates/nyxia-d3d12/tests/dxil_*`
- `crates/nyxia-d3d12/tests/dxgi_tests.rs`
- `crates/nyxia-d3d12/tests/queue_vtable_tests.rs`
- `crates/nyxia-d3d12/tests/queue_submit_diag_tests.rs`
- `crates/nyxia-app/src/runtime.rs`

---

## 7. Test Matrix (`crates/nyxia-d3d12/tests/direct_present_tests.rs`)

Use a local test-only `RecordingReadbackHost` forwarding wrapper around `gantry_host_api::mock::MockHost` (same pattern as `tests/queue_submit_diag_tests.rs`) that:
- Tracks exact live/created/destroyed counts for buffers, command lists, and fences (and unmap balance).
- Populates the destination staging buffer on `copy_texture_to_buffer` according to `copy.row_pitch` with synthetic pixel rows plus `0xDE` sentinel bytes in the alignment padding tail.
- Supports injecting `GpuError` on `create_command_list`, `create_fence`, `create_buffer`, `begin_command_list`, `copy_texture_to_buffer`, `submit`, and `wait_fence`.

Because `D3D12RuntimeContext::enter()` pushes into process-wide `PROCESS_CONTEXTS`, serialize tests that observe global context absence/presence with a test-local `static CONTEXT_TEST_LOCK: Mutex<()>` so parallel test threads inside `direct_present_tests.rs` never race.

| Test Case | Assertions |
|---|---|
| `direct_present_rgba8_unaligned_width_unpads_rows` | 5x3 `R8G8B8A8Unorm` (and `R8G8B8A8UnormSrgb`), `row_pitch == 256` with `0xDE` padding tail -> `S_OK`, `PresentedFrame` is exact `5 * 3 * 4` bytes matching source pixels with zero padding bleed, `frame_index == 0`, `presented_frame_count() == 1`. |
| `direct_present_bgra8_swizzles_and_unpads` | 3x4 `B8G8R8A8Unorm` and `B8G8R8A8UnormSrgb`, `row_pitch == 256` with `0xDE` padding tail -> `S_OK`, B and R swapped accurately, G and A unchanged, exact dimensions and packed length. |
| `direct_present_r10g10b10a2_unpacks_to_rgba8` | Non-aligned `R10G10B10A2Unorm` boundary values (`0`, `512`, `1023` for RGB; `0`, `1`, `2`, `3` for A) -> `S_OK`, exact expected 8-bit UNORM values. |
| `direct_present_falls_back_to_runtime_context_sink` | Under `CONTEXT_TEST_LOCK`: per-queue sink unset, `D3D12RuntimeContext` entered with a `FrameSink` -> `present_resource` delivers exact pixels to the runtime context's sink; attaching a per-queue sink overrides it without affecting the context sink. |
| `direct_present_headless_validates_and_skips_allocations` | Under `CONTEXT_TEST_LOCK`: per-queue sink unset, no `D3D12RuntimeContext` -> `S_OK`, `presented_frame_count()` increments, **zero** `create_buffer` / `create_command_list` / `create_fence` calls on host. |
| `direct_present_stop_requested_returns_device_removed` | Attached sink with `request_stop()` called -> `DXGI_ERROR_DEVICE_REMOVED`, no frame published, counter unchanged, zero readback allocations. |
| `direct_present_rejects_invalid_resources` | `present_resource_ptr(null)` -> `E_INVALIDARG`; misaligned non-null ptr -> `E_INVALIDARG`; buffer resource -> `E_INVALIDARG`; `TEXTURE1D` / `TEXTURE3D` -> `E_INVALIDARG`; zero width or zero height -> `E_INVALIDARG`; MSAA (`sample_desc.count = 4`) -> `E_INVALIDARG`; `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL` -> `E_INVALIDARG`; unsupported formats (`BC1`, `D32Float`, `R32Float`, `R16G16B16A16Float`) -> `E_INVALIDARG`. All leave `sink.frame_count() == 0` and `presented_frame_count() == 0`. |
| `direct_present_staging_growth_and_zero_leaks` | Present 5x3 texture then 128x16 texture (triggers staging buffer grow) then drop queue -> `created == destroyed` for buffers, command lists, and fences; `mapped == unmapped`. |
| `direct_present_error_paths_return_efail_and_do_not_leak` | Inject faults on `create_fence` (must destroy `cmd`), `create_buffer` (must not leave stale buffer), `copy_texture_to_buffer`, `submit`, and `wait_fence` -> returns `E_FAIL`, never publishes frame, never increments `presented_frame_count()`, and after queue drop `created == destroyed` for all host handles. |
| Existing regression suites | `dxgi_tests`, `queue_vtable_tests`, and `queue_submit_diag_tests` pass unmodified. |

---

## 8. Formal-Soundness & Verification Gate Checklist

Before opening a PR, the Author runs (under the workspace machine locks):
- `cargo fmt --all -- --check`
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
- `cargo check --workspace --all-targets`
- `cargo test --workspace`
- `cargo run --release -p nyxia-app -- --smoke --device 0 --validation`
- `python3 -I tools/privacy_scan.py --self-test`
- `python3 -I tools/privacy_scan.py .` (`0 hit(s)`)
