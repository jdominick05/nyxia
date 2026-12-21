//! Clean-room Win64 DXGI COM objects (`IDXGIFactory4`, `IDXGIAdapter1`, `IDXGISwapChain3`)
//! and cross-platform [`FrameSink`] / [`PresentedFrame`] presentation bridge.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage,
};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, TextureId};

use crate::com::{
    ComImpl, ComObject, ComPtr, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, E_NOTIMPL,
    E_POINTER, GUID, HRESULT, IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1, IID_IDXGI_DEVICE_SUB_OBJECT,
    IID_IDXGI_FACTORY, IID_IDXGI_FACTORY1, IID_IDXGI_FACTORY2, IID_IDXGI_FACTORY3,
    IID_IDXGI_FACTORY4, IID_IDXGI_OBJECT, IID_IDXGI_SWAP_CHAIN, IID_IDXGI_SWAP_CHAIN1,
    IID_IDXGI_SWAP_CHAIN2, IID_IDXGI_SWAP_CHAIN3, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::native_present::NativeSwapchainPresenter;
use crate::resource::{ResourceHandle, UploadTracker, new_resource};
use crate::types::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, DXGI_FORMAT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC, dxgi_to_format,
};

/// `DXGI_ERROR_NOT_FOUND` (`0x887A0002`).
pub const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;

/// `DXGI_USAGE_RENDER_TARGET_OUTPUT`.
pub const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 1 << 5;

/// `DXGI_SWAP_EFFECT_FLIP_DISCARD`.
pub const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;

/// `DXGI_SCALING_STRETCH`.
pub const DXGI_SCALING_STRETCH: u32 = 0;

/// `DXGI_ALPHA_MODE_UNSPECIFIED`.
pub const DXGI_ALPHA_MODE_UNSPECIFIED: u32 = 0;

/// Win32 `LUID` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LUID {
    /// Low 32 bits.
    pub low_part: u32,
    /// High 32 bits.
    pub high_part: i32,
}

/// `DXGI_RATIONAL` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DXGI_RATIONAL {
    /// Numerator.
    pub numerator: u32,
    /// Denominator.
    pub denominator: u32,
}

/// `DXGI_MODE_DESC` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DXGI_MODE_DESC {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Refresh rate.
    pub refresh_rate: DXGI_RATIONAL,
    /// Pixel format.
    pub format: DXGI_FORMAT,
    /// Scanline ordering.
    pub scanline_ordering: u32,
    /// Scaling mode.
    pub scaling: u32,
}

/// `DXGI_SWAP_CHAIN_DESC` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DXGI_SWAP_CHAIN_DESC {
    /// Buffer display mode.
    pub buffer_desc: DXGI_MODE_DESC,
    /// Multisample parameters.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Buffer usage flags.
    pub buffer_usage: u32,
    /// Number of back buffers.
    pub buffer_count: u32,
    /// Output window handle (ignored in headless/cross-platform sink).
    pub output_window: *mut c_void,
    /// Windowed flag (`1` for windowed).
    pub windowed: i32,
    /// Swap effect.
    pub swap_effect: u32,
    /// Swapchain flags.
    pub flags: u32,
}

/// `DXGI_SWAP_CHAIN_DESC1` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DXGI_SWAP_CHAIN_DESC1 {
    /// Back buffer width in pixels.
    pub width: u32,
    /// Back buffer height in pixels.
    pub height: u32,
    /// Back buffer DXGI format.
    pub format: DXGI_FORMAT,
    /// Stereo flag (`0` for mono).
    pub stereo: i32,
    /// Multisample parameters.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Buffer usage flags.
    pub buffer_usage: u32,
    /// Number of back buffers.
    pub buffer_count: u32,
    /// Scaling mode.
    pub scaling: u32,
    /// Swap effect.
    pub swap_effect: u32,
    /// Alpha mode.
    pub alpha_mode: u32,
    /// Swapchain flags.
    pub flags: u32,
}

impl Default for DXGI_SWAP_CHAIN_DESC1 {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC::default(),
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        }
    }
}

/// `DXGI_ADAPTER_DESC1` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DXGI_ADAPTER_DESC1 {
    /// UTF-16 adapter description string.
    pub description: [u16; 128],
    /// PCI vendor ID.
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Subsystem ID.
    pub sub_sys_id: u32,
    /// Revision.
    pub revision: u32,
    /// Dedicated video memory in bytes.
    pub dedicated_video_memory: usize,
    /// Dedicated system memory in bytes.
    pub dedicated_system_memory: usize,
    /// Shared system memory in bytes.
    pub shared_system_memory: usize,
    /// Locally unique identifier.
    pub adapter_luid: LUID,
    /// Adapter flags.
    pub flags: u32,
}

/// A single RGBA8 frame published by [`IDXGISwapChain3`] `Present`.
#[derive(Clone, Debug, PartialEq)]
pub struct PresentedFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Tightly-packed `RGBA8` pixel data (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
    /// Zero-based presented frame index.
    pub frame_index: u64,
    /// Elapsed milliseconds since swapchain creation.
    pub elapsed_ms: f64,
}

/// Returns `true` if any 4-byte RGBA pixel in `rgba` has a non-zero RGB channel (`r`, `g`, or `b`).
///
/// Alpha is ignored, so both `[0, 0, 0, 0]` and `[0, 0, 0, 255]` count as black. Trailing bytes
/// that do not form a complete 4-byte pixel are ignored.
#[must_use]
pub fn frame_has_nonblack_rgb(rgba: &[u8]) -> bool {
    const RGB_PAIR_MASK: u64 = 0x00FF_FFFF_00FF_FFFF;
    let mut chunks = rgba.chunks_exact(8);
    if chunks.any(|chunk| {
        let pair = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        (pair & RGB_PAIR_MASK) != 0
    }) {
        return true;
    }
    chunks
        .remainder()
        .chunks_exact(4)
        .any(|px| (px[0] | px[1] | px[2]) != 0)
}

/// Readback demand bit: capture the very first presented frame synchronously.
const READBACK_DEMAND_FIRST_FRAME: u8 = 1 << 0;
/// Readback demand bit: capture frames via async 2-slot ring until a non-black RGB frame latches.
const READBACK_DEMAND_FIRST_NONBLACK: u8 = 1 << 1;
/// Readback demand bit: continuous async ring-buffered readback while a consumer holds a guard.
const READBACK_DEMAND_CONTINUOUS: u8 = 1 << 2;
/// One-shot demand mask requiring synchronous frame-0 capture.
const READBACK_DEMAND_SYNC_MASK: u8 = READBACK_DEMAND_FIRST_FRAME;

/// RAII guard keeping continuous readback enabled on a [`FrameSink`] while alive.
///
/// Multiple guards may be held concurrently; continuous readback remains active until the
/// last guard drops.
pub struct FrameSinkReadbackGuard {
    sink: Arc<FrameSink>,
}

impl Drop for FrameSinkReadbackGuard {
    fn drop(&mut self) {
        self.sink.release_continuous_readback();
    }
}

struct FrameSinkInner {
    latest: Option<PresentedFrame>,
    count: u64,
    retain_first_frame: bool,
    first_frame: Option<Arc<PresentedFrame>>,
    retain_first_nonblack_frame: bool,
    first_nonblack_frame: Option<(u64, Arc<PresentedFrame>)>,
    continuous_readers: usize,
    readback_flushers: Vec<Weak<dyn Fn() + Send + Sync>>,
}

/// Thread-safe cross-platform frame sink receiving presented swapchain frames.
pub struct FrameSink {
    inner: Mutex<FrameSinkInner>,
    native_presenter: Mutex<Option<Arc<NativeSwapchainPresenter>>>,
    has_native_presenter: AtomicBool,
    cv: Condvar,
    stop_requested: AtomicBool,
    readback_demand: AtomicU8,
}

impl Default for FrameSink {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameSink {
    /// Create an empty [`FrameSink`] with readback disabled (`demand == 0`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(FrameSinkInner {
                latest: None,
                count: 0,
                retain_first_frame: false,
                first_frame: None,
                retain_first_nonblack_frame: false,
                first_nonblack_frame: None,
                continuous_readers: 0,
                readback_flushers: Vec::new(),
            }),
            native_presenter: Mutex::new(None),
            has_native_presenter: AtomicBool::new(false),
            cv: Condvar::new(),
            stop_requested: AtomicBool::new(false),
            readback_demand: AtomicU8::new(0),
        }
    }

    /// Attach or detach a GPU-resident [`NativeSwapchainPresenter`] for zero-readback presentation.
    pub fn set_native_presenter(&self, presenter: Option<Arc<NativeSwapchainPresenter>>) {
        let mut guard = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        self.has_native_presenter
            .store(presenter.is_some(), Ordering::Release);
        *guard = presenter;
    }

    /// Return the currently attached [`NativeSwapchainPresenter`], if any.
    #[must_use]
    pub fn native_presenter(&self) -> Option<Arc<NativeSwapchainPresenter>> {
        if !self.has_native_presenter.load(Ordering::Acquire) {
            return None;
        }
        self.native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns `true` when any readback consumer (one-shot dump or continuous guard) is active.
    #[must_use]
    #[inline]
    pub fn needs_readback(&self) -> bool {
        self.readback_demand.load(Ordering::Acquire) != 0
    }

    /// Returns `true` when a one-shot synchronous capture (`FIRST_FRAME`) is still pending and
    /// requires immediate frame-0 harvest.
    #[must_use]
    #[inline]
    pub fn needs_sync_readback(&self) -> bool {
        (self.readback_demand.load(Ordering::Acquire) & READBACK_DEMAND_SYNC_MASK) != 0
    }

    /// Returns `true` while at least one [`FrameSinkReadbackGuard`] keeps continuous readback active.
    #[must_use]
    #[inline]
    pub fn is_continuous_readback(&self) -> bool {
        (self.readback_demand.load(Ordering::Acquire) & READBACK_DEMAND_CONTINUOUS) != 0
    }

    /// Raw readback demand bitmask snapshot (useful for diagnostics and tests).
    #[must_use]
    #[inline]
    pub fn readback_demand_bits(&self) -> u8 {
        self.readback_demand.load(Ordering::Acquire)
    }

    /// Acquire a refcounted RAII guard enabling continuous readback on this sink.
    ///
    /// While one or more guards are alive, presentation uses async ring-buffered readback
    /// (unless a one-shot synchronous capture is also pending). Dropping the final guard clears
    /// the continuous demand bit so subsequent presents return to the zero-readback fast path.
    #[must_use]
    pub fn acquire_continuous_readback(self: &Arc<Self>) -> FrameSinkReadbackGuard {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let prev = guard.continuous_readers;
        guard.continuous_readers = prev.saturating_add(1);
        if prev == 0 {
            self.readback_demand
                .fetch_or(READBACK_DEMAND_CONTINUOUS, Ordering::Release);
        }
        drop(guard);
        FrameSinkReadbackGuard {
            sink: Arc::clone(self),
        }
    }

    fn release_continuous_readback(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        debug_assert!(guard.continuous_readers > 0, "continuous_readers underflow");
        guard.continuous_readers = guard.continuous_readers.saturating_sub(1);
        if guard.continuous_readers == 0 {
            self.readback_demand
                .fetch_and(!READBACK_DEMAND_CONTINUOUS, Ordering::Release);
        }
    }

    /// Advance the presented frame count and wake waiting consumers without GPU readback.
    ///
    /// Used on the zero-readback fast path when [`Self::needs_readback`] is `false`.
    pub fn advance_without_readback(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.count = guard.count.saturating_add(1);
        // If first-frame capture raced after frame 0 started bypassing readback, avoid leaving
        // the one-shot demand bit permanently set.
        if guard.count > 0 || guard.first_frame.is_some() {
            self.readback_demand
                .fetch_and(!READBACK_DEMAND_FIRST_FRAME, Ordering::Release);
        }
        self.cv.notify_all();
    }

    /// Opt in to retaining the very first published frame immutably on the `0 -> 1` publish
    /// transition. Disabled by default so GUI runs incur zero extra frame retention memory.
    pub fn enable_first_frame_capture(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain_first_frame = true;
        if guard.count == 0 && guard.first_frame.is_none() {
            self.readback_demand
                .fetch_or(READBACK_DEMAND_FIRST_FRAME, Ordering::Release);
        }
    }

    /// Return the immutably retained first published frame, if capture was enabled before frame #0
    /// was published and at least one frame has been received.
    #[must_use]
    pub fn first_frame(&self) -> Option<Arc<PresentedFrame>> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .first_frame
            .clone()
    }

    /// Opt in to retaining the first published frame with any non-black RGB pixel (`r | g | b != 0`),
    /// along with its 0-based presented frame index. Disabled by default for zero overhead.
    pub fn enable_first_nonblack_frame_capture(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain_first_nonblack_frame = true;
        if guard.first_nonblack_frame.is_none() {
            self.readback_demand
                .fetch_or(READBACK_DEMAND_FIRST_NONBLACK, Ordering::Release);
        }
    }

    /// Return the immutably retained first non-black published frame and its 0-based presented
    /// frame index, if capture was enabled before it was published and one has been received.
    #[must_use]
    pub fn first_nonblack_frame(&self) -> Option<(u64, Arc<PresentedFrame>)> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .first_nonblack_frame
            .clone()
    }

    /// Block until a non-black frame has been latched (with
    /// [`Self::enable_first_nonblack_frame_capture`] enabled), `request_stop` is called, or
    /// `timeout` expires.
    #[must_use]
    pub fn wait_for_first_nonblack_frame(
        &self,
        timeout: Duration,
    ) -> Option<(u64, Arc<PresentedFrame>)> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        while guard.first_nonblack_frame.is_none() && !self.stop_requested.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next_guard, res) = self
                .cv
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
            if res.timed_out() && guard.first_nonblack_frame.is_none() {
                return None;
            }
        }
        guard.first_nonblack_frame.clone()
    }

    /// Register a non-owning readback-flusher callback invoked by
    /// [`Self::flush_pending_readbacks`].
    ///
    /// Dead weak entries from dropped queues or swapchains are pruned on registration and flush.
    pub fn register_readback_flusher(&self, flusher: Weak<dyn Fn() + Send + Sync>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.readback_flushers.retain(|w| w.strong_count() > 0);
        if flusher.strong_count() > 0 && !guard.readback_flushers.iter().any(|w| w.ptr_eq(&flusher))
        {
            guard.readback_flushers.push(flusher);
        }
    }

    /// Drain all registered live async readback rings and publish harvested frames.
    ///
    /// Snapshots live flushers under the sink lock and releases it before invoking callbacks so
    /// each flusher can publish harvested frames without deadlocking. Dead weak entries are pruned
    /// automatically.
    pub fn flush_pending_readbacks(&self) {
        let flushers: Vec<Arc<dyn Fn() + Send + Sync>> = {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let mut live = Vec::with_capacity(guard.readback_flushers.len());
            guard.readback_flushers.retain(|w| match w.upgrade() {
                Some(f) => {
                    live.push(f);
                    true
                }
                None => false,
            });
            live
        };
        for flusher in flushers {
            flusher();
        }
    }

    /// Signal the swapchain to stop presenting (`Present` returns `DXGI_ERROR_DEVICE_REMOVED`).
    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    /// Returns `true` if [`FrameSink::request_stop`] has been called.
    #[must_use]
    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// Publish a newly presented frame and wake any waiting consumers.
    pub fn publish(&self, frame: PresentedFrame) {
        self.publish_with_meta(frame, None, None);
    }

    /// Publish a newly presented frame with optional opaque host texture ID and tracked state
    /// metadata used only for bounded `present_readback` trace lines.
    pub(crate) fn publish_with_meta(
        &self,
        frame: PresentedFrame,
        tex_id: Option<TextureId>,
        tex_state: Option<ResourceState>,
    ) {
        crate::trace::trace_present_readback_sample_with_meta(
            frame.frame_index,
            frame.width,
            frame.height,
            &frame.rgba8,
            tex_id.map(crate::trace::opaque_texture_id),
            tex_state.map(crate::trace::resource_state_name),
        );
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let prev_count = guard.count;
        let mut captured: Option<Arc<PresentedFrame>> = None;
        if guard.retain_first_frame && prev_count == 0 && guard.first_frame.is_none() {
            let arc = Arc::new(frame.clone());
            guard.first_frame = Some(Arc::clone(&arc));
            captured = Some(arc);
        }
        if guard.retain_first_nonblack_frame
            && guard.first_nonblack_frame.is_none()
            && frame_has_nonblack_rgb(&frame.rgba8)
        {
            let arc = captured.unwrap_or_else(|| Arc::new(frame.clone()));
            guard.first_nonblack_frame = Some((prev_count, arc));
        }
        let mut clear_mask = 0u8;
        if guard.first_frame.is_some() || prev_count > 0 || !guard.retain_first_frame {
            clear_mask |= READBACK_DEMAND_FIRST_FRAME;
        }
        if guard.first_nonblack_frame.is_some() || !guard.retain_first_nonblack_frame {
            clear_mask |= READBACK_DEMAND_FIRST_NONBLACK;
        }
        if clear_mask != 0 {
            self.readback_demand
                .fetch_and(!clear_mask, Ordering::Release);
        }
        guard.latest = Some(frame);
        guard.count = prev_count.saturating_add(1);
        self.cv.notify_all();
    }

    /// Non-blocking snapshot of the latest presented frame, if any.
    #[must_use]
    pub fn latest_frame(&self) -> Option<PresentedFrame> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest
            .clone()
    }

    /// Total number of frames published to this sink.
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).count
    }

    /// Block until at least `min_frame_count` frames have been published, `request_stop` is
    /// called, or `timeout` expires.
    #[must_use]
    pub fn wait_for_frame(
        &self,
        min_frame_count: u64,
        timeout: Duration,
    ) -> Option<PresentedFrame> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        while guard.count < min_frame_count && !self.stop_requested.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next_guard, res) = self
                .cv
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
            if res.timed_out() && guard.count < min_frame_count {
                return None;
            }
        }
        if guard.count < min_frame_count {
            None
        } else {
            guard.latest.clone()
        }
    }
}

// ============================================================================
// IDXGIAdapter1
// ============================================================================

/// `IDXGIAdapter1` Win64 COM vtable.
#[repr(C)]
pub struct IDXGIAdapter1Vtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `IDXGIObject::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetParent`.
    pub get_parent: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIAdapter::EnumOutputs`.
    pub enum_outputs: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIAdapter::GetDesc`.
    pub get_desc:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGIAdapter::CheckInterfaceSupport`.
    pub check_interface_support: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut i64) -> HRESULT
    ),
    /// `IDXGIAdapter1::GetDesc1`.
    pub get_desc1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut DXGI_ADAPTER_DESC1) -> HRESULT
    ),
}

/// Inner state of `IDXGIAdapter1`.
pub struct AdapterState {
    /// Adapter description populated from `HostGpu::adapter_info()`.
    pub desc: DXGI_ADAPTER_DESC1,
}

impl ComImpl for AdapterState {
    const IIDS: &'static [GUID] = &[IID_IDXGI_OBJECT, IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1];
}

/// `IDXGIAdapter1` COM object type.
pub type IDXGIAdapter1 = ComObject<IDXGIAdapter1Vtbl, AdapterState>;

static ADAPTER_VTBL: IDXGIAdapter1Vtbl = IDXGIAdapter1Vtbl {
    unknown: unknown_vtbl::<IDXGIAdapter1Vtbl, AdapterState>(),
    set_private_data: dxgi_stub_set_private_data,
    set_private_data_interface: dxgi_stub_set_private_data_interface,
    get_private_data: dxgi_stub_get_private_data,
    get_parent: dxgi_stub_get_parent,
    enum_outputs: adapter_enum_outputs,
    get_desc: adapter_get_desc,
    check_interface_support: adapter_check_interface_support,
    get_desc1: adapter_get_desc1,
};

fn new_adapter(host: &dyn HostGpu) -> ComPtr<IDXGIAdapter1> {
    let info = host.adapter_info();
    let mut description = [0u16; 128];
    for (dst, code_unit) in description
        .iter_mut()
        .zip(info.name.encode_utf16().take(127))
    {
        *dst = code_unit;
    }
    let desc = DXGI_ADAPTER_DESC1 {
        description,
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 8 * 1024 * 1024 * 1024,
        dedicated_system_memory: 0,
        shared_system_memory: 0,
        adapter_luid: LUID {
            low_part: 1,
            high_part: 0,
        },
        flags: 0,
    };
    ComObject::new(&ADAPTER_VTBL, AdapterState { desc })
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_enum_outputs(
    _this: *mut c_void,
    _output: u32,
    pp_output: *mut *mut c_void,
) -> HRESULT {
    if !pp_output.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_output = std::ptr::null_mut() };
    }
    DXGI_ERROR_NOT_FOUND
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_get_desc(this: *mut c_void, p_desc: *mut c_void) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGIAdapter1`.
    let Some(obj) = (unsafe { IDXGIAdapter1::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // `DXGI_ADAPTER_DESC` is identical to `DXGI_ADAPTER_DESC1` without the trailing `flags: u32`.
    let bytes_to_copy = size_of::<DXGI_ADAPTER_DESC1>() - size_of::<u32>();
    // SAFETY: Caller guarantees `p_desc` points to a valid `DXGI_ADAPTER_DESC`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&obj.state.desc as *const DXGI_ADAPTER_DESC1).cast::<u8>(),
            p_desc.cast::<u8>(),
            bytes_to_copy,
        );
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_check_interface_support(
    _this: *mut c_void,
    _interface_name: *const GUID,
    p_umd_version: *mut i64,
) -> HRESULT {
    if !p_umd_version.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_umd_version = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn adapter_get_desc1(
    this: *mut c_void,
    p_desc: *mut DXGI_ADAPTER_DESC1,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGIAdapter1`.
    let Some(obj) = (unsafe { IDXGIAdapter1::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Checked non-null.
    unsafe { *p_desc = obj.state.desc };
    S_OK
}
}

// ============================================================================
// IDXGIFactory4
// ============================================================================

/// `IDXGIFactory4` Win64 COM vtable.
#[repr(C)]
pub struct IDXGIFactory4Vtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `IDXGIObject::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetParent`.
    pub get_parent: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory::EnumAdapters`.
    pub enum_adapters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory::MakeWindowAssociation`.
    pub make_window_association:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> HRESULT),
    /// `IDXGIFactory::GetWindowAssociation`.
    pub get_window_association:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGIFactory::CreateSwapChain`.
    pub create_swap_chain: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory::CreateSoftwareAdapter`.
    pub create_software_adapter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory1::EnumAdapters1`.
    pub enum_adapters1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory1::IsCurrent`.
    pub is_current: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// `IDXGIFactory2::IsWindowedStereoEnabled`.
    pub is_windowed_stereo_enabled:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// `IDXGIFactory2::CreateSwapChainForHwnd`.
    pub create_swap_chain_for_hwnd: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC1,
            *const c_void,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory2::CreateSwapChainForCoreWindow`.
    pub create_swap_chain_for_core_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC1,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory2::GetSharedResourceAdapterLuid`.
    pub get_shared_resource_adapter_luid: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut LUID) -> HRESULT
    ),
    /// `IDXGIFactory2::RegisterStereoStatusWindow`.
    pub register_stereo_status_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::RegisterStereoStatusEvent`.
    pub register_stereo_status_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::UnregisterStereoStatus`.
    pub unregister_stereo_status: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `IDXGIFactory2::RegisterOcclusionStatusWindow`.
    pub register_occlusion_status_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::RegisterOcclusionStatusEvent`.
    pub register_occlusion_status_event: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut u32) -> HRESULT
    ),
    /// `IDXGIFactory2::UnregisterOcclusionStatus`.
    pub unregister_occlusion_status:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32)),
    /// `IDXGIFactory2::CreateSwapChainForComposition`.
    pub create_swap_chain_for_composition: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const DXGI_SWAP_CHAIN_DESC1,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `IDXGIFactory3::GetCreationFlags`.
    pub get_creation_flags: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// `IDXGIFactory4::EnumAdapterByLuid`.
    pub enum_adapter_by_luid: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, LUID, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIFactory4::EnumWarpAdapter`.
    pub enum_warp_adapter: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
}

/// Inner state of `IDXGIFactory4`.
pub struct FactoryState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Shared cross-platform frame sink.
    pub frame_sink: Arc<FrameSink>,
    /// Creation flags passed to `CreateDXGIFactory2`.
    pub creation_flags: u32,
}

impl ComImpl for FactoryState {
    const IIDS: &'static [GUID] = &[
        IID_IDXGI_OBJECT,
        IID_IDXGI_FACTORY,
        IID_IDXGI_FACTORY1,
        IID_IDXGI_FACTORY2,
        IID_IDXGI_FACTORY3,
        IID_IDXGI_FACTORY4,
    ];
}

/// `IDXGIFactory4` COM object type.
pub type IDXGIFactory4 = ComObject<IDXGIFactory4Vtbl, FactoryState>;

static FACTORY_VTBL: IDXGIFactory4Vtbl = IDXGIFactory4Vtbl {
    unknown: unknown_vtbl::<IDXGIFactory4Vtbl, FactoryState>(),
    set_private_data: dxgi_stub_set_private_data,
    set_private_data_interface: dxgi_stub_set_private_data_interface,
    get_private_data: dxgi_stub_get_private_data,
    get_parent: dxgi_stub_get_parent,
    enum_adapters: factory_enum_adapters1,
    make_window_association: factory_make_window_association,
    get_window_association: factory_get_window_association,
    create_swap_chain: factory_create_swap_chain,
    create_software_adapter: factory_create_software_adapter,
    enum_adapters1: factory_enum_adapters1,
    is_current: factory_is_current,
    is_windowed_stereo_enabled: factory_is_windowed_stereo_enabled,
    create_swap_chain_for_hwnd: factory_create_swap_chain_for_hwnd,
    create_swap_chain_for_core_window: factory_create_swap_chain_for_core_window,
    get_shared_resource_adapter_luid: factory_get_shared_resource_adapter_luid,
    register_stereo_status_window: factory_register_stub,
    register_stereo_status_event: factory_register_event_stub,
    unregister_stereo_status: factory_unregister_stub,
    register_occlusion_status_window: factory_register_stub,
    register_occlusion_status_event: factory_register_event_stub,
    unregister_occlusion_status: factory_unregister_stub,
    create_swap_chain_for_composition: factory_create_swap_chain_for_composition,
    get_creation_flags: factory_get_creation_flags,
    enum_adapter_by_luid: factory_enum_adapter_by_luid,
    enum_warp_adapter: factory_enum_warp_adapter,
};

/// Create a clean-room `IDXGIFactory4` COM object backed by `host` and `frame_sink`.
#[must_use]
pub fn create_dxgi_factory4(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    creation_flags: u32,
) -> ComPtr<IDXGIFactory4> {
    ComObject::new(
        &FACTORY_VTBL,
        FactoryState {
            host,
            frame_sink,
            creation_flags,
        },
    )
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_enum_adapters1(
    this: *mut c_void,
    adapter_idx: u32,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    if pp_adapter.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGIFactory4`.
    let Some(obj) = (unsafe { IDXGIFactory4::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if adapter_idx != 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    let adapter = new_adapter(&*obj.state.host);
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = adapter.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_make_window_association(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _flags: u32,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_window_association(
    _this: *mut c_void,
    p_hwnd: *mut *mut c_void,
) -> HRESULT {
    if !p_hwnd.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_hwnd = std::ptr::null_mut() };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain(
    this: *mut c_void,
    p_device: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { &*p_desc };
    let desc1 = DXGI_SWAP_CHAIN_DESC1 {
        width: d.buffer_desc.width,
        height: d.buffer_desc.height,
        format: d.buffer_desc.format,
        stereo: 0,
        sample_desc: d.sample_desc,
        buffer_usage: d.buffer_usage,
        buffer_count: d.buffer_count,
        scaling: DXGI_SCALING_STRETCH,
        swap_effect: d.swap_effect,
        alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
        flags: d.flags,
    };
    unsafe {
        factory_create_swap_chain_for_hwnd(
            this,
            p_device,
            d.output_window,
            &desc1,
            std::ptr::null(),
            std::ptr::null_mut(),
            pp_swap_chain,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_software_adapter(
    _this: *mut c_void,
    _module: *mut c_void,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    if !pp_adapter.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_adapter = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_is_current(_this: *mut c_void) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_is_windowed_stereo_enabled(_this: *mut c_void) -> i32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain_for_hwnd(
    this: *mut c_void,
    p_device: *mut c_void,
    _hwnd: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    _p_fullscreen_desc: *const c_void,
    _p_restrict_to_output: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    if pp_swap_chain.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_swap_chain = std::ptr::null_mut() };
    if p_device.is_null() || p_desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `IDXGIFactory4`.
    let Some(factory) = (unsafe { IDXGIFactory4::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Checked non-null.
    let mut desc = unsafe { *p_desc };
    if desc.width == 0 {
        desc.width = 256;
    }
    if desc.height == 0 {
        desc.height = 256;
    }
    if desc.format == DXGI_FORMAT_UNKNOWN {
        desc.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    }
    if desc.buffer_count == 0 {
        desc.buffer_count = 2;
    }

    let Ok(sc) = new_swap_chain(
        Arc::clone(&factory.state.host),
        Arc::clone(&factory.state.frame_sink),
        desc,
    ) else {
        return E_FAIL;
    };
    // SAFETY: Checked non-null.
    unsafe { *pp_swap_chain = sc.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain_for_core_window(
    this: *mut c_void,
    p_device: *mut c_void,
    p_window: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    p_restrict_to_output: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    unsafe {
        factory_create_swap_chain_for_hwnd(
            this,
            p_device,
            p_window,
            p_desc,
            std::ptr::null(),
            p_restrict_to_output,
            pp_swap_chain,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_swap_chain_for_composition(
    this: *mut c_void,
    p_device: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    p_restrict_to_output: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    unsafe {
        factory_create_swap_chain_for_hwnd(
            this,
            p_device,
            std::ptr::null_mut(),
            p_desc,
            std::ptr::null(),
            p_restrict_to_output,
            pp_swap_chain,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_shared_resource_adapter_luid(
    _this: *mut c_void,
    _h_resource: *mut c_void,
    p_luid: *mut LUID,
) -> HRESULT {
    if p_luid.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe {
        *p_luid = LUID {
            low_part: 1,
            high_part: 0,
        };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_register_stub(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _msg: u32,
    p_cookie: *mut u32,
) -> HRESULT {
    if !p_cookie.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_cookie = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_register_event_stub(
    _this: *mut c_void,
    _event: *mut c_void,
    p_cookie: *mut u32,
) -> HRESULT {
    if !p_cookie.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_cookie = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_unregister_stub(_this: *mut c_void, _cookie: u32) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_creation_flags(this: *mut c_void) -> u32 {
    // SAFETY: Valid `IDXGIFactory4`.
    unsafe { IDXGIFactory4::from_raw(this) }
        .map(|f| f.state.creation_flags)
        .unwrap_or(0)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_enum_adapter_by_luid(
    this: *mut c_void,
    _luid: LUID,
    riid: *const GUID,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    if pp_adapter.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGIFactory4`.
    let Some(obj) = (unsafe { IDXGIFactory4::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let adapter = new_adapter(&*obj.state.host);
    if !riid.is_null() {
        // SAFETY: Valid `IDXGIAdapter1` COM pointer.
        let hr = unsafe {
            ((*adapter.vtbl).unknown.query_interface)(adapter.as_void_ptr(), riid, pp_adapter)
        };
        drop(adapter);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_adapter = adapter.into_raw() as *mut c_void };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_enum_warp_adapter(
    this: *mut c_void,
    riid: *const GUID,
    pp_adapter: *mut *mut c_void,
) -> HRESULT {
    unsafe { factory_enum_adapter_by_luid(this, LUID::default(), riid, pp_adapter) }
}
}

// ============================================================================
// IDXGISwapChain3
// ============================================================================

/// `IDXGISwapChain3` Win64 COM vtable.
#[repr(C)]
pub struct IDXGISwapChain3Vtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `IDXGIObject::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `IDXGIObject::GetParent`.
    pub get_parent: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGIDeviceSubObject::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain::Present`.
    pub present: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> HRESULT),
    /// `IDXGISwapChain::GetBuffer`.
    pub get_buffer: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain::SetFullscreenState`.
    pub set_fullscreen_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, i32, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain::GetFullscreenState`.
    pub get_fullscreen_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut i32, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain::GetDesc`.
    pub get_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut DXGI_SWAP_CHAIN_DESC) -> HRESULT
    ),
    /// `IDXGISwapChain::ResizeBuffers`.
    pub resize_buffers: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, u32, DXGI_FORMAT, u32) -> HRESULT
    ),
    /// `IDXGISwapChain::ResizeTarget`.
    pub resize_target:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void) -> HRESULT),
    /// `IDXGISwapChain::GetContainingOutput`.
    pub get_containing_output:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGISwapChain::GetFrameStatistics`.
    pub get_frame_statistics:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain::GetLastPresentCount`.
    pub get_last_present_count:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT),
    /// `IDXGISwapChain1::GetDesc1`.
    pub get_desc1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *mut DXGI_SWAP_CHAIN_DESC1) -> HRESULT
    ),
    /// `IDXGISwapChain1::GetFullscreenDesc`.
    pub get_fullscreen_desc:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain1::GetHwnd`.
    pub get_hwnd:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGISwapChain1::GetCoreWindow`.
    pub get_core_window: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `IDXGISwapChain1::Present1`.
    pub present1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const c_void) -> HRESULT
    ),
    /// `IDXGISwapChain1::IsTemporaryMonoSupported`.
    pub is_temporary_mono_supported:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// `IDXGISwapChain1::GetRestrictToOutput`.
    pub get_restrict_to_output:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
    /// `IDXGISwapChain1::SetBackgroundColor`.
    pub set_background_color:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const f32) -> HRESULT),
    /// `IDXGISwapChain1::GetBackgroundColor`.
    pub get_background_color:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut f32) -> HRESULT),
    /// `IDXGISwapChain1::SetRotation`.
    pub set_rotation: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> HRESULT),
    /// `IDXGISwapChain1::GetRotation`.
    pub get_rotation:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT),
    /// `IDXGISwapChain2::SetSourceSize`.
    pub set_source_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> HRESULT),
    /// `IDXGISwapChain2::GetSourceSize`.
    pub get_source_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> HRESULT),
    /// `IDXGISwapChain2::SetMaximumFrameLatency`.
    pub set_maximum_frame_latency:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> HRESULT),
    /// `IDXGISwapChain2::GetMaximumFrameLatency`.
    pub get_maximum_frame_latency:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT),
    /// `IDXGISwapChain2::GetFrameLatencyWaitableObject`.
    pub get_frame_latency_waitable_object:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> *mut c_void),
    /// `IDXGISwapChain2::SetMatrixTransform`.
    pub set_matrix_transform:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void) -> HRESULT),
    /// `IDXGISwapChain2::GetMatrixTransform`.
    pub get_matrix_transform:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT),
    /// `IDXGISwapChain3::GetCurrentBackBufferIndex`.
    pub get_current_back_buffer_index:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// `IDXGISwapChain3::CheckColorSpaceSupport`.
    pub check_color_space_support:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut u32) -> HRESULT),
    /// `IDXGISwapChain3::SetColorSpace1`.
    pub set_color_space1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> HRESULT),
    /// `IDXGISwapChain3::ResizeBuffers1`.
    pub resize_buffers1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            DXGI_FORMAT,
            u32,
            *const u32,
            *const *mut c_void,
        ) -> HRESULT
    ),
}

/// Number of staging slots in [`AsyncReadbackRing`].
pub(crate) const READBACK_RING_SLOTS: usize = 2;

/// Precomputed layout parameters for a 2D texture readback copy.
struct ReadbackLayout {
    width: u32,
    height: u32,
    format: Format,
    bpp: u32,
    row_bytes: usize,
    row_pitch: u32,
    slice_pitch: u64,
    slice_pitch_u32: u32,
    raw_len: usize,
}

impl ReadbackLayout {
    fn compute(width: u32, height: u32, format: Format) -> GpuResult<Self> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidArgument(
                "readback texture dimensions must be non-zero",
            ));
        }
        let bpp = readback_bytes_per_pixel(format);
        let (row_bytes, row_pitch, slice_pitch) = compute_readback_layout(width, height, bpp)?;
        let slice_pitch_u32 = u32::try_from(slice_pitch)
            .map_err(|_| GpuError::InvalidArgument("readback slice pitch exceeds u32::MAX"))?;
        let raw_len = usize::try_from(slice_pitch)
            .map_err(|_| GpuError::InvalidArgument("readback slice pitch exceeds usize::MAX"))?;
        Ok(Self {
            width,
            height,
            format,
            bpp,
            row_bytes,
            row_pitch,
            slice_pitch,
            slice_pitch_u32,
            raw_len,
        })
    }
}

struct PendingReadback {
    fence_value: u64,
    layout: ReadbackLayout,
    frame_index: u64,
    elapsed_ms: f64,
    tex_id: TextureId,
    tex_state: ResourceState,
}

/// Completed async readback frame paired with the opaque host texture ID and tracked state
/// observed when the readback copy was submitted.
pub(crate) struct HarvestedReadbackFrame {
    pub(crate) frame: PresentedFrame,
    pub(crate) tex_id: TextureId,
    pub(crate) tex_state: ResourceState,
}

struct ReadbackSlot {
    staging_buffer: Option<(BufferId, u64)>,
    cmd: CommandListId,
    fence: FenceId,
    fence_value: u64,
    pending: Option<PendingReadback>,
}

impl ReadbackSlot {
    fn new(host: &Arc<dyn HostGpu>) -> GpuResult<Self> {
        let cmd = host.create_command_list(CommandListKind::Copy)?;
        let fence = match host.create_fence(0) {
            Ok(fence) => fence,
            Err(err) => {
                host.destroy_command_list(cmd);
                return Err(err);
            }
        };
        Ok(Self {
            staging_buffer: None,
            cmd,
            fence,
            fence_value: 0,
            pending: None,
        })
    }

    fn destroy(&mut self, host: &Arc<dyn HostGpu>) {
        if let Some(pending) = self.pending.take() {
            // Wait for any in-flight GPU copy before freeing the destination buffer/cmdlist.
            let _ = host.wait_fence(self.fence, pending.fence_value, None);
        }
        if let Some((buf_id, _)) = self.staging_buffer.take() {
            host.destroy_buffer(buf_id);
        }
        host.destroy_command_list(self.cmd);
        host.destroy_fence(self.fence);
    }

    fn ensure_staging(&mut self, host: &Arc<dyn HostGpu>, slice_pitch: u64) -> GpuResult<BufferId> {
        let recreate_staging = match self.staging_buffer {
            Some((_, cached_size)) => cached_size < slice_pitch,
            None => true,
        };
        if recreate_staging {
            if let Some((old_id, _)) = self.staging_buffer.take() {
                host.destroy_buffer(old_id);
            }
            let buf_desc = BufferDesc::new(
                slice_pitch,
                BufferUsage {
                    copy_dest: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Readback);
            let buf_id = host.create_buffer(&buf_desc)?;
            self.staging_buffer = Some((buf_id, slice_pitch));
        }
        self.staging_buffer
            .map(|(id, _)| id)
            .ok_or(GpuError::InvalidArgument("staging buffer unavailable"))
    }

    fn submit_copy(
        &mut self,
        host: &Arc<dyn HostGpu>,
        tex_id: TextureId,
        layout: &ReadbackLayout,
        current_state: ResourceState,
    ) -> GpuResult<u64> {
        let staging_buf_id = self.ensure_staging(host, layout.slice_pitch)?;
        let next_val = self
            .fence_value
            .checked_add(1)
            .ok_or(GpuError::InvalidArgument("readback fence value overflow"))?;
        self.fence_value = next_val;

        let copy = BufferTextureCopy {
            buffer: staging_buf_id,
            buffer_offset: 0,
            row_pitch: layout.row_pitch,
            slice_pitch: layout.slice_pitch_u32,
            texture: TextureSubresource::whole(tex_id, TextureAspect::Color),
            extent: Extent3::new(layout.width, layout.height, 1),
        };
        let range = SubresourceRange::whole(TextureAspect::Color, 1, 1);

        host.begin_command_list(self.cmd)?;
        if current_state != ResourceState::CopySource {
            host.barriers(
                self.cmd,
                &[Barrier::texture(
                    tex_id,
                    range,
                    current_state,
                    ResourceState::CopySource,
                )],
            )?;
        }
        host.copy_texture_to_buffer(self.cmd, &copy)?;
        if current_state != ResourceState::CopySource {
            // Never transition back to Undefined (illegal in Vulkan); promote to Common instead.
            let restore_state = if current_state == ResourceState::Undefined {
                ResourceState::Common
            } else {
                current_state
            };
            host.barriers(
                self.cmd,
                &[Barrier::texture(
                    tex_id,
                    range,
                    ResourceState::CopySource,
                    restore_state,
                )],
            )?;
        }
        host.end_command_list(self.cmd)?;
        host.submit(&SubmitDesc::new(&[self.cmd]).signalling(self.fence, next_val))?;
        Ok(next_val)
    }

    fn harvest_rgba8(
        &mut self,
        host: &Arc<dyn HostGpu>,
        layout: &ReadbackLayout,
    ) -> GpuResult<Vec<u8>> {
        let Some((staging_buf_id, _)) = self.staging_buffer else {
            return Err(GpuError::InvalidArgument("staging buffer unavailable"));
        };
        let mut mapped = host.map_buffer(staging_buf_id, 0, layout.slice_pitch)?;
        let mut raw = vec![0u8; layout.raw_len];
        let read_res = mapped.read(0, &mut raw);
        host.unmap_buffer(mapped);
        read_res?;

        Ok(unpack_rows_to_rgba8(
            &raw,
            layout.width,
            layout.height,
            layout.format,
            layout.bpp,
            layout.row_bytes,
            layout.row_pitch as usize,
        ))
    }

    fn finish_pending(
        &mut self,
        host: &Arc<dyn HostGpu>,
        wait: bool,
    ) -> GpuResult<Option<HarvestedReadbackFrame>> {
        let Some(pending_ref) = self.pending.as_ref() else {
            return Ok(None);
        };
        let target_val = pending_ref.fence_value;
        if wait {
            host.wait_fence(self.fence, target_val, None)?;
        } else if host.fence_value(self.fence)? < target_val {
            return Ok(None);
        }
        let Some(pending) = self.pending.take() else {
            return Ok(None);
        };
        let rgba8 = self.harvest_rgba8(host, &pending.layout)?;
        Ok(Some(HarvestedReadbackFrame {
            frame: PresentedFrame {
                width: pending.layout.width,
                height: pending.layout.height,
                rgba8,
                frame_index: pending.frame_index,
                elapsed_ms: pending.elapsed_ms,
            },
            tex_id: pending.tex_id,
            tex_state: pending.tex_state,
        }))
    }
}

/// Reusable staging buffer, command list, and timeline fence for synchronous 2D texture readback.
///
/// Used by one-shot `FIRST_FRAME` capture where exact frame-0 harvest is required immediately on
/// `Present` / `PresentX`.
pub(crate) struct StagingReadback {
    host: Arc<dyn HostGpu>,
    slot: ReadbackSlot,
}

impl StagingReadback {
    /// Allocate a copy command list and timeline fence for texture readback.
    ///
    /// Destroys the command list before returning `Err` if `create_fence` fails.
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> GpuResult<Self> {
        let slot = ReadbackSlot::new(&host)?;
        Ok(Self { host, slot })
    }

    /// Copy a 2D color texture into a reusable readback staging buffer, wait on the
    /// readback fence, unpad rows, convert supported formats into tightly-packed RGBA8,
    /// and return `width * height * 4` bytes.
    pub(crate) fn readback_texture_rgba8(
        &mut self,
        tex_id: TextureId,
        width: u32,
        height: u32,
        format: Format,
        current_state: ResourceState,
    ) -> GpuResult<Vec<u8>> {
        let layout = ReadbackLayout::compute(width, height, format)?;
        let next_val = self
            .slot
            .submit_copy(&self.host, tex_id, &layout, current_state)?;
        self.host.wait_fence(self.slot.fence, next_val, None)?;
        self.slot.harvest_rgba8(&self.host, &layout)
    }
}

impl Drop for StagingReadback {
    fn drop(&mut self) {
        self.slot.destroy(&self.host);
    }
}

/// Two-slot ring-buffered asynchronous texture readback for continuous presentation consumers.
///
/// Submits copies into slot `N % 2` without blocking on `wait_fence`, harvests previously
/// completed slots via non-blocking fence polling in strict FIFO order, and only waits on the
/// oldest slot when both slots are in flight or when explicitly drained on resize/shutdown.
pub(crate) struct AsyncReadbackRing {
    host: Arc<dyn HostGpu>,
    slots: [ReadbackSlot; READBACK_RING_SLOTS],
    next_slot: usize,
}

impl AsyncReadbackRing {
    /// Allocate a 2-slot async readback ring, cleaning up slot 0 if slot 1 allocation fails.
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> GpuResult<Self> {
        let slot0 = ReadbackSlot::new(&host)?;
        let slot1 = match ReadbackSlot::new(&host) {
            Ok(s) => s,
            Err(err) => {
                let mut s0 = slot0;
                s0.destroy(&host);
                return Err(err);
            }
        };
        Ok(Self {
            host,
            slots: [slot0, slot1],
            next_slot: 0,
        })
    }

    /// Harvest completed prior frames (FIFO order) and submit `tex_id` into slot `N % 2`
    /// without waiting on the newly submitted fence.
    ///
    /// Returns up to two harvested frames in monotonic `frame_index` order so callers can
    /// publish them after releasing internal locks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_and_harvest(
        &mut self,
        tex_id: TextureId,
        width: u32,
        height: u32,
        format: Format,
        current_state: ResourceState,
        frame_index: u64,
        elapsed_ms: f64,
    ) -> GpuResult<[Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS]> {
        let layout = ReadbackLayout::compute(width, height, format)?;
        let target_idx = self.next_slot;
        let other_idx = target_idx ^ 1;
        let mut harvested: [Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS] = [None, None];
        let mut out_len = 0usize;

        if self.slots[target_idx].pending.is_some() {
            // Reusing the oldest slot after two in-flight frames requires waiting on that slot.
            if let Some(frame) = self.slots[target_idx].finish_pending(&self.host, true)? {
                harvested[out_len] = Some(frame);
                out_len += 1;
            }
        }
        // Poll the newer slot non-blocking only when no older pending frame remains, preserving
        // strict FIFO frame ordering.
        if self.slots[target_idx].pending.is_none()
            && self.slots[other_idx].pending.is_some()
            && let Some(frame) = self.slots[other_idx].finish_pending(&self.host, false)?
        {
            harvested[out_len] = Some(frame);
        }

        let fence_value =
            self.slots[target_idx].submit_copy(&self.host, tex_id, &layout, current_state)?;
        self.slots[target_idx].pending = Some(PendingReadback {
            fence_value,
            layout,
            frame_index,
            elapsed_ms,
            tex_id,
            tex_state: current_state,
        });
        self.next_slot = other_idx;
        Ok(harvested)
    }

    /// Wait for and harvest all pending ring slots in strict FIFO `frame_index` order.
    pub(crate) fn drain(
        &mut self,
    ) -> GpuResult<[Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS]> {
        let first_idx = self.next_slot;
        let second_idx = first_idx ^ 1;
        let mut harvested: [Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS] = [None, None];
        let mut out_len = 0usize;
        for idx in [first_idx, second_idx] {
            if let Some(frame) = self.slots[idx].finish_pending(&self.host, true)? {
                harvested[out_len] = Some(frame);
                out_len += 1;
            }
        }
        Ok(harvested)
    }
}

impl Drop for AsyncReadbackRing {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            slot.destroy(&self.host);
        }
    }
}

/// Checked alignment helper reusing [`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`] (`256`).
#[inline]
const fn align_up_u32_checked(val: u32, align: u32) -> Option<u32> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Bytes per texel used by the shared readback helper.
///
/// Preserves existing swapchain support (4 for 32bpp, 8 for RGBA16, 16 for RGBA32F).
const fn readback_bytes_per_pixel(format: Format) -> u32 {
    match format {
        Format::B5G6R5Unorm | Format::B5G5R5A1Unorm => 2,
        Format::R16G16B16A16Float | Format::R16G16B16A16Unorm => 8,
        Format::R32G32B32A32Float => 16,
        _ => 4,
    }
}

/// Compute `(unaligned_row_bytes, aligned_row_pitch, slice_pitch_u64)` with overflow checks.
///
/// Also verifies `slice_pitch_u64 <= u32::MAX` for [`BufferTextureCopy::slice_pitch`] and
/// fit in `usize` for CPU staging allocation.
pub(crate) fn compute_readback_layout(
    width: u32,
    height: u32,
    bpp: u32,
) -> GpuResult<(usize, u32, u64)> {
    if width == 0 || height == 0 || bpp == 0 {
        return Err(GpuError::InvalidArgument(
            "readback texture dimensions and bpp must be non-zero",
        ));
    }
    let unaligned_row_bytes = width
        .checked_mul(bpp)
        .ok_or(GpuError::InvalidArgument("readback row byte size overflow"))?;
    let row_pitch = align_up_u32_checked(unaligned_row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
        .ok_or(GpuError::InvalidArgument("readback row pitch overflow"))?;
    let slice_pitch = u64::from(row_pitch)
        .checked_mul(u64::from(height))
        .ok_or(GpuError::InvalidArgument("readback slice pitch overflow"))?;
    if slice_pitch > u64::from(u32::MAX) {
        return Err(GpuError::InvalidArgument(
            "readback slice pitch exceeds u32::MAX",
        ));
    }
    if usize::try_from(slice_pitch).is_err() {
        return Err(GpuError::InvalidArgument(
            "readback slice pitch exceeds usize::MAX",
        ));
    }
    let row_bytes = usize::try_from(unaligned_row_bytes)
        .map_err(|_| GpuError::InvalidArgument("readback row byte size exceeds usize::MAX"))?;
    Ok((row_bytes, row_pitch, slice_pitch))
}

/// Unpad `row_pitch`-aligned rows from `raw` and convert pixels to tightly-packed RGBA8.
fn unpack_rows_to_rgba8(
    raw: &[u8],
    width: u32,
    height: u32,
    format: Format,
    bpp: u32,
    row_bytes: usize,
    row_pitch: usize,
) -> Vec<u8> {
    let mut rgba8 = Vec::with_capacity(
        (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4),
    );
    for y in 0..(height as usize) {
        let start = y * row_pitch;
        let row = &raw[start..start + row_bytes];
        match format {
            Format::B5G6R5Unorm => {
                for px in row.chunks_exact(2) {
                    let word = u16::from_le_bytes([px[0], px[1]]);
                    let r5 = u32::from((word >> 11) & 0x1F);
                    let g6 = u32::from((word >> 5) & 0x3F);
                    let b5 = u32::from(word & 0x1F);
                    let r8 = ((r5 * 255 + 15) / 31) as u8;
                    let g8 = ((g6 * 255 + 31) / 63) as u8;
                    let b8 = ((b5 * 255 + 15) / 31) as u8;
                    rgba8.extend_from_slice(&[r8, g8, b8, 255]);
                }
            }
            Format::B5G5R5A1Unorm => {
                for px in row.chunks_exact(2) {
                    let word = u16::from_le_bytes([px[0], px[1]]);
                    let r5 = u32::from((word >> 10) & 0x1F);
                    let g5 = u32::from((word >> 5) & 0x1F);
                    let b5 = u32::from(word & 0x1F);
                    let a8 = if (word & 0x8000) != 0 { 255 } else { 0 };
                    let r8 = ((r5 * 255 + 15) / 31) as u8;
                    let g8 = ((g5 * 255 + 15) / 31) as u8;
                    let b8 = ((b5 * 255 + 15) / 31) as u8;
                    rgba8.extend_from_slice(&[r8, g8, b8, a8]);
                }
            }
            Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => {
                for px in row.chunks_exact(4) {
                    rgba8.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
            Format::R10G10B10A2Unorm => {
                for px in row.chunks_exact(4) {
                    let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    let r10 = word & 0x3FF;
                    let g10 = (word >> 10) & 0x3FF;
                    let b10 = (word >> 20) & 0x3FF;
                    let a2 = (word >> 30) & 0x3;
                    let r8 = ((r10 * 255 + 511) / 1023) as u8;
                    let g8 = ((g10 * 255 + 511) / 1023) as u8;
                    let b8 = ((b10 * 255 + 511) / 1023) as u8;
                    let a8 = (a2 * 85) as u8;
                    rgba8.extend_from_slice(&[r8, g8, b8, a8]);
                }
            }
            _ if bpp == 4 => {
                rgba8.extend_from_slice(row);
            }
            _ => {
                // Fallback for >32bpp swapchain formats: copy leading 4 bytes per pixel.
                for px in row.chunks_exact(bpp as usize) {
                    rgba8.extend_from_slice(&px[..4]);
                }
            }
        }
    }
    rgba8
}

struct BackBuffer {
    resource: ComPtr<crate::resource::ID3D12Resource>,
    texture_id: TextureId,
}

/// Build a non-owning flusher callback that drains `ring` with `try_lock()` and publishes any
/// harvested frames into `sink`.
///
/// Using `try_lock()` ensures timeout teardown cannot hang if a runaway worker thread is stuck
/// inside `Present` while holding the ring lock, and errors (such as `DeviceLost` after host
/// shutdown) are ignored cleanly.
pub(crate) fn make_ring_flusher(
    ring: &Arc<Mutex<Option<AsyncReadbackRing>>>,
    sink: &Arc<FrameSink>,
) -> Arc<dyn Fn() + Send + Sync> {
    let weak_ring = Arc::downgrade(ring);
    let weak_sink = Arc::downgrade(sink);
    Arc::new(move || {
        let (Some(ring_arc), Some(target_sink)) = (weak_ring.upgrade(), weak_sink.upgrade()) else {
            return;
        };
        let Ok(mut guard) = ring_arc.try_lock() else {
            return;
        };
        let Some(ring) = guard.as_mut() else {
            return;
        };
        let drained = ring.drain().ok();
        drop(guard);
        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                target_sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
            }
        }
    })
}

struct SwapChainBuffers {
    desc: DXGI_SWAP_CHAIN_DESC1,
    buffers: Vec<BackBuffer>,
    readback: Option<StagingReadback>,
}

/// Inner state of `IDXGISwapChain3`.
pub struct SwapChainState {
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    upload_tracker: Arc<UploadTracker>,
    inner: Mutex<SwapChainBuffers>,
    readback_ring: Arc<Mutex<Option<AsyncReadbackRing>>>,
    readback_flusher: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    has_async_readback: AtomicBool,
    current_index: AtomicU32,
    frame_counter: AtomicU64,
    created_at: Instant,
}

impl SwapChainState {
    fn ensure_readback_flusher(&self) {
        let flusher = {
            let mut guard = self
                .readback_flusher
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if guard.is_some() {
                return;
            }
            let flusher = make_ring_flusher(&self.readback_ring, &self.frame_sink);
            *guard = Some(Arc::clone(&flusher));
            flusher
        };
        self.frame_sink
            .register_readback_flusher(Arc::downgrade(&flusher));
    }

    fn clear_readback_flusher(&self) {
        *self
            .readback_flusher
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Wait for and publish any in-flight async ring-buffered readback frames in FIFO order.
    pub fn flush_readback(&self) -> GpuResult<()> {
        if !self.has_async_readback.load(Ordering::Acquire) {
            return Ok(());
        }
        let res = {
            let mut guard = self.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            let Some(ring) = guard.as_mut() else {
                self.has_async_readback.store(false, Ordering::Release);
                drop(guard);
                self.clear_readback_flusher();
                return Ok(());
            };
            ring.drain()
        };
        match res {
            Ok(frames) => {
                for h in frames.into_iter().flatten() {
                    self.frame_sink
                        .publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
                }
                Ok(())
            }
            Err(err) => {
                let mut guard = self.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
                let _ = guard.take();
                self.has_async_readback.store(false, Ordering::Release);
                drop(guard);
                self.clear_readback_flusher();
                Err(err)
            }
        }
    }
}

impl Drop for SwapChainState {
    fn drop(&mut self) {
        self.clear_readback_flusher();
        let drained = {
            let mut guard = self.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            let ring = guard.take();
            self.has_async_readback.store(false, Ordering::Release);
            if !self.frame_sink.is_stop_requested() {
                ring.and_then(|mut r| r.drain().ok())
            } else {
                drop(ring);
                None
            }
        };
        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                self.frame_sink
                    .publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
            }
        }
    }
}

impl ComImpl for SwapChainState {
    const IIDS: &'static [GUID] = &[
        IID_IDXGI_OBJECT,
        IID_IDXGI_DEVICE_SUB_OBJECT,
        IID_IDXGI_SWAP_CHAIN,
        IID_IDXGI_SWAP_CHAIN1,
        IID_IDXGI_SWAP_CHAIN2,
        IID_IDXGI_SWAP_CHAIN3,
    ];
}

/// `IDXGISwapChain3` COM object type.
pub type IDXGISwapChain3 = ComObject<IDXGISwapChain3Vtbl, SwapChainState>;

static SWAP_CHAIN_VTBL: IDXGISwapChain3Vtbl = IDXGISwapChain3Vtbl {
    unknown: unknown_vtbl::<IDXGISwapChain3Vtbl, SwapChainState>(),
    set_private_data: dxgi_stub_set_private_data,
    set_private_data_interface: dxgi_stub_set_private_data_interface,
    get_private_data: dxgi_stub_get_private_data,
    get_parent: dxgi_stub_get_parent,
    get_device: swap_chain_get_device,
    present: swap_chain_present,
    get_buffer: swap_chain_get_buffer,
    set_fullscreen_state: swap_chain_set_fullscreen_state,
    get_fullscreen_state: swap_chain_get_fullscreen_state,
    get_desc: swap_chain_get_desc,
    resize_buffers: swap_chain_resize_buffers,
    resize_target: swap_chain_ok_ptr_stub,
    get_containing_output: swap_chain_notimpl_out,
    get_frame_statistics: swap_chain_notimpl_ptr,
    get_last_present_count: swap_chain_get_last_present_count,
    get_desc1: swap_chain_get_desc1,
    get_fullscreen_desc: swap_chain_notimpl_ptr,
    get_hwnd: swap_chain_notimpl_out,
    get_core_window: swap_chain_get_core_window,
    present1: swap_chain_present1,
    is_temporary_mono_supported: swap_chain_false_stub,
    get_restrict_to_output: swap_chain_notimpl_out,
    set_background_color: swap_chain_ok_ptr_stub_f32,
    get_background_color: swap_chain_notimpl_f32,
    set_rotation: swap_chain_ok_u32_stub,
    get_rotation: swap_chain_get_rotation,
    set_source_size: swap_chain_ok_u32_u32_stub,
    get_source_size: swap_chain_get_source_size,
    set_maximum_frame_latency: swap_chain_ok_u32_stub,
    get_maximum_frame_latency: swap_chain_get_maximum_frame_latency,
    get_frame_latency_waitable_object: swap_chain_null_stub,
    set_matrix_transform: swap_chain_ok_ptr_stub,
    get_matrix_transform: swap_chain_notimpl_ptr,
    get_current_back_buffer_index: swap_chain_get_current_back_buffer_index,
    check_color_space_support: swap_chain_check_color_space_support,
    set_color_space1: swap_chain_ok_u32_stub,
    resize_buffers1: swap_chain_resize_buffers1,
};

fn format_from_dxgi(dxgi: DXGI_FORMAT) -> Format {
    dxgi_to_format(dxgi).unwrap_or(Format::R8G8B8A8Unorm)
}

fn allocate_back_buffers(
    host: &Arc<dyn HostGpu>,
    upload_tracker: &Arc<UploadTracker>,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Result<Vec<BackBuffer>, ()> {
    let format = format_from_dxgi(desc.format);
    let count = desc.buffer_count.max(1);
    let mut buffers = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let tex_desc = TextureDesc::texture_2d(
            desc.width,
            desc.height,
            format,
            TextureUsage {
                sampled: false,
                unordered_access: false,
                render_target: true,
                depth_stencil: false,
                copy_source: true,
                copy_dest: true,
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(ResourceState::Common);
        let tex_id = host.create_texture(&tex_desc).map_err(|_| ())?;
        let d3d_desc = D3D12_RESOURCE_DESC::texture_2d(
            desc.format,
            u64::from(desc.width),
            desc.height,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let resource = new_resource(
            Arc::clone(host),
            ResourceHandle::Texture { id: tex_id, format },
            d3d_desc,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            upload_tracker,
        );
        buffers.push(BackBuffer {
            resource,
            texture_id: tex_id,
        });
    }
    Ok(buffers)
}

fn new_swap_chain(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    desc: DXGI_SWAP_CHAIN_DESC1,
) -> Result<ComPtr<IDXGISwapChain3>, ()> {
    let upload_tracker = Arc::new(UploadTracker::default());
    let buffers = allocate_back_buffers(&host, &upload_tracker, &desc)?;

    Ok(ComObject::new(
        &SWAP_CHAIN_VTBL,
        SwapChainState {
            host,
            frame_sink,
            upload_tracker,
            inner: Mutex::new(SwapChainBuffers {
                desc,
                buffers,
                readback: None,
            }),
            readback_ring: Arc::new(Mutex::new(None)),
            readback_flusher: Mutex::new(None),
            has_async_readback: AtomicBool::new(false),
            current_index: AtomicU32::new(0),
            frame_counter: AtomicU64::new(0),
            created_at: Instant::now(),
        },
    ))
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_present(
    this: *mut c_void,
    _sync_interval: u32,
    _flags: u32,
) -> HRESULT {
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let sink = &sc.state.frame_sink;
    if sink.is_stop_requested() {
        return DXGI_ERROR_DEVICE_REMOVED;
    }

    // Zero-readback fast path (with optional native GPU-resident swapchain present).
    if !sink.needs_readback() {
        let (tex_id, tex_state, bb_resource, width, height, format, idx, count) = {
            let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
            let count = guard.buffers.len() as u32;
            if count == 0 {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            let idx = sc.state.current_index.load(Ordering::Acquire) % count;
            let tex_id = guard.buffers[idx as usize].texture_id;
            let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
            let tex_state = bb_resource.current_texture_state();
            let width = guard.desc.width.max(1);
            let height = guard.desc.height.max(1);
            let format = format_from_dxgi(guard.desc.format);
            (
                tex_id,
                tex_state,
                bb_resource,
                width,
                height,
                format,
                idx,
                count,
            )
        };
        if let Some(presenter) = sink.native_presenter() {
            match presenter.present_texture_with_barrier_flag(
                tex_id, width, height, format, tex_state,
            ) {
                Ok((_, transitioned)) => {
                    if transitioned && tex_state == ResourceState::Undefined {
                        bb_resource.set_tracked_texture_state(ResourceState::Common);
                    }
                }
                Err(GpuError::DeviceLost) => return DXGI_ERROR_DEVICE_REMOVED,
                Err(_) => return E_FAIL,
            }
        }
        let drained = if sc.state.has_async_readback.load(Ordering::Acquire) {
            sc.state.clear_readback_flusher();
            let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            sc.state.has_async_readback.store(false, Ordering::Release);
            ring_guard.take().and_then(|mut r| r.drain().ok())
        } else {
            None
        };
        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
            }
        }
        let frame_index = sc.state.frame_counter.fetch_add(1, Ordering::AcqRel);
        crate::trace::record_presented_frame();
        sink.advance_without_readback();
        sc.state
            .current_index
            .store((idx + 1) % count, Ordering::Release);
        crate::renderdoc::notify_frame_presented(sc.state.host.as_ref(), frame_index, Some(sink));
        return S_OK;
    }

    // Present natively FIRST when a readback demand (screenshot / dump) is active alongside a
    // GPU-resident swapchain presenter, keeping the readback path synchronized with the post-present
    // layout.
    if let Some(presenter) = sink.native_presenter() {
        let (tex_id, tex_state, bb_resource, width, height, format) = {
            let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
            let count = guard.buffers.len() as u32;
            if count == 0 {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            let idx = sc.state.current_index.load(Ordering::Acquire) % count;
            let tex_id = guard.buffers[idx as usize].texture_id;
            let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
            let tex_state = bb_resource.current_texture_state();
            let width = guard.desc.width.max(1);
            let height = guard.desc.height.max(1);
            let format = format_from_dxgi(guard.desc.format);
            (tex_id, tex_state, bb_resource, width, height, format)
        };
        match presenter.present_texture_with_barrier_flag(tex_id, width, height, format, tex_state)
        {
            Ok((_, transitioned)) => {
                if transitioned && tex_state == ResourceState::Undefined {
                    bb_resource.set_tracked_texture_state(ResourceState::Common);
                }
            }
            Err(GpuError::DeviceLost) => return DXGI_ERROR_DEVICE_REMOVED,
            Err(_) => return E_FAIL,
        }
    }

    if sink.needs_sync_readback() {
        let drained = if sc.state.has_async_readback.load(Ordering::Acquire) {
            sc.state.clear_readback_flusher();
            let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            sc.state.has_async_readback.store(false, Ordering::Release);
            ring_guard.take().and_then(|mut r| r.drain().ok())
        } else {
            None
        };
        let (rgba8, tex_id, tex_state, width, height, idx, count) = {
            let mut guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
            let count = guard.buffers.len() as u32;
            if count == 0 {
                return DXGI_ERROR_DEVICE_REMOVED;
            }
            let idx = sc.state.current_index.load(Ordering::Acquire) % count;
            let tex_id = guard.buffers[idx as usize].texture_id;
            let tex_state = guard.buffers[idx as usize]
                .resource
                .state
                .inner
                .current_texture_state();
            let width = guard.desc.width.max(1);
            let height = guard.desc.height.max(1);
            let format = format_from_dxgi(guard.desc.format);
            if guard.readback.is_none() {
                let readback = match StagingReadback::new(Arc::clone(&sc.state.host)) {
                    Ok(rb) => rb,
                    Err(_) => return E_FAIL,
                };
                guard.readback = Some(readback);
            }
            let Some(readback) = guard.readback.as_mut() else {
                return E_FAIL;
            };
            let rgba8 = match readback.readback_texture_rgba8(
                tex_id,
                width,
                height,
                format,
                tex_state,
            ) {
                Ok(pixels) => pixels,
                Err(_) => {
                    // `wait_fence` uses an infinite timeout, so an error indicates device loss,
                    // an invalid handle, or a mid-record failure. Drop the context so subsequent
                    // `Present` calls reinitialize cleanly and all host handles clean up once.
                    let _ = guard.readback.take();
                    return E_FAIL;
                }
            };
            if tex_state == ResourceState::Undefined {
                guard.buffers[idx as usize]
                    .resource
                    .state
                    .inner
                    .set_tracked_texture_state(ResourceState::Common);
            }
            (rgba8, tex_id, tex_state, width, height, idx, count)
        };

        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
            }
        }
        let frame_index = sc.state.frame_counter.fetch_add(1, Ordering::AcqRel);
        let elapsed_ms = sc.state.created_at.elapsed().as_secs_f64() * 1000.0;
        sink.publish_with_meta(
            PresentedFrame {
                width,
                height,
                rgba8,
                frame_index,
                elapsed_ms,
            },
            Some(tex_id),
            Some(tex_state),
        );
        crate::trace::record_presented_frame();
        sc.state
            .current_index
            .store((idx + 1) % count, Ordering::Release);
        crate::renderdoc::notify_frame_presented(sc.state.host.as_ref(), frame_index, Some(sink));
        return S_OK;
    }

    // Async mode (FIRST_NONBLACK / continuous): non-blocking 2-slot ring-buffered readback.
    let (tex_id, tex_state, bb_resource, width, height, format, idx, count) = {
        let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
        let count = guard.buffers.len() as u32;
        if count == 0 {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        let idx = sc.state.current_index.load(Ordering::Acquire) % count;
        let tex_id = guard.buffers[idx as usize].texture_id;
        let bb_resource = Arc::clone(&guard.buffers[idx as usize].resource.state.inner);
        let tex_state = bb_resource.current_texture_state();
        let width = guard.desc.width.max(1);
        let height = guard.desc.height.max(1);
        let format = format_from_dxgi(guard.desc.format);
        (
            tex_id,
            tex_state,
            bb_resource,
            width,
            height,
            format,
            idx,
            count,
        )
    };

    // Ensure the ring and its non-owning sink flusher are registered before submitting work so
    // `FrameSink::flush_pending_readbacks` can never miss even the very first async frame.
    let needs_ring = {
        let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
        if ring_guard.is_none() {
            let ring = match AsyncReadbackRing::new(Arc::clone(&sc.state.host)) {
                Ok(r) => r,
                Err(_) => return E_FAIL,
            };
            *ring_guard = Some(ring);
            sc.state.has_async_readback.store(true, Ordering::Release);
            true
        } else {
            false
        }
    };
    if needs_ring {
        sc.state.ensure_readback_flusher();
    }

    let harvested = {
        let frame_index = sc.state.frame_counter.load(Ordering::Acquire);
        let elapsed_ms = sc.state.created_at.elapsed().as_secs_f64() * 1000.0;
        let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
        if ring_guard.is_none() {
            let ring = match AsyncReadbackRing::new(Arc::clone(&sc.state.host)) {
                Ok(r) => r,
                Err(_) => return E_FAIL,
            };
            *ring_guard = Some(ring);
            sc.state.has_async_readback.store(true, Ordering::Release);
        }
        let Some(ring) = ring_guard.as_mut() else {
            return E_FAIL;
        };
        match ring.submit_and_harvest(
            tex_id,
            width,
            height,
            format,
            tex_state,
            frame_index,
            elapsed_ms,
        ) {
            Ok(frames) => frames,
            Err(_) => {
                let _ = ring_guard.take();
                sc.state.has_async_readback.store(false, Ordering::Release);
                drop(ring_guard);
                sc.state.clear_readback_flusher();
                return E_FAIL;
            }
        }
    };
    if tex_state == ResourceState::Undefined {
        bb_resource.set_tracked_texture_state(ResourceState::Common);
    }
    sc.state.ensure_readback_flusher();

    let frame_index = sc.state.frame_counter.fetch_add(1, Ordering::AcqRel);
    crate::trace::record_presented_frame();
    for h in harvested.into_iter().flatten() {
        sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
    }
    sc.state
        .current_index
        .store((idx + 1) % count, Ordering::Release);
    crate::renderdoc::notify_frame_presented(sc.state.host.as_ref(), frame_index, Some(sink));
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_present1(
    this: *mut c_void,
    sync_interval: u32,
    present_flags: u32,
    _present_params: *const c_void,
) -> HRESULT {
    unsafe { swap_chain_present(this, sync_interval, present_flags) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_buffer(
    this: *mut c_void,
    buffer: u32,
    riid: *const GUID,
    pp_surface: *mut *mut c_void,
) -> HRESULT {
    if pp_surface.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_surface = std::ptr::null_mut() };
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    let Some(bb) = guard.buffers.get(buffer as usize) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        // SAFETY: Valid `ID3D12Resource` COM pointer.
        return unsafe {
            ((*bb.resource.vtbl).unknown.query_interface)(
                bb.resource.as_void_ptr(),
                riid,
                pp_surface,
            )
        };
    }
    // SAFETY: Valid `ID3D12Resource` COM pointer.
    unsafe {
        ((*bb.resource.vtbl).unknown.add_ref)(bb.resource.as_void_ptr());
        *pp_surface = bb.resource.as_void_ptr();
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_current_back_buffer_index(this: *mut c_void) -> u32 {
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return 0;
    };
    let count = sc
        .state
        .inner
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .buffers
        .len()
        .max(1) as u32;
    sc.state.current_index.load(Ordering::Acquire) % count
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_resize_buffers(
    this: *mut c_void,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: DXGI_FORMAT,
    swap_chain_flags: u32,
) -> HRESULT {
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // Drain pending async readback copies before destroying old back-buffer textures.
    let drained = {
        let drained = {
            let mut ring_guard = sc.state.readback_ring.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ring) = ring_guard.as_mut() {
                ring.drain().ok()
            } else {
                None
            }
        };
        let mut guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut next_desc = guard.desc;
        if buffer_count != 0 {
            next_desc.buffer_count = buffer_count;
        }
        if width != 0 {
            next_desc.width = width;
        }
        if height != 0 {
            next_desc.height = height;
        }
        if new_format != DXGI_FORMAT_UNKNOWN {
            next_desc.format = new_format;
        }
        next_desc.flags = swap_chain_flags;

        guard.buffers.clear();
        let Ok(new_bufs) = allocate_back_buffers(&sc.state.host, &sc.state.upload_tracker, &next_desc)
        else {
            return E_FAIL;
        };
        guard.desc = next_desc;
        guard.buffers = new_bufs;
        sc.state.current_index.store(0, Ordering::Release);
        drained
    };
    if let Some(frames) = drained {
        for h in frames.into_iter().flatten() {
            sc.state
                .frame_sink
                .publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_resize_buffers1(
    this: *mut c_void,
    buffer_count: u32,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    swap_chain_flags: u32,
    _creation_node_mask: *const u32,
    _present_queue: *const *mut c_void,
) -> HRESULT {
    unsafe {
        swap_chain_resize_buffers(this, buffer_count, width, height, format, swap_chain_flags)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_desc1(
    this: *mut c_void,
    p_desc: *mut DXGI_SWAP_CHAIN_DESC1,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    // SAFETY: Checked non-null.
    unsafe { *p_desc = guard.desc };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_desc(
    this: *mut c_void,
    p_desc: *mut DXGI_SWAP_CHAIN_DESC,
) -> HRESULT {
    if p_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    let d1 = guard.desc;
    // SAFETY: Checked non-null.
    unsafe {
        *p_desc = DXGI_SWAP_CHAIN_DESC {
            buffer_desc: DXGI_MODE_DESC {
                width: d1.width,
                height: d1.height,
                refresh_rate: DXGI_RATIONAL {
                    numerator: 60,
                    denominator: 1,
                },
                format: d1.format,
                scanline_ordering: 0,
                scaling: d1.scaling,
            },
            sample_desc: d1.sample_desc,
            buffer_usage: d1.buffer_usage,
            buffer_count: d1.buffer_count,
            output_window: std::ptr::null_mut(),
            windowed: 1,
            swap_effect: d1.swap_effect,
            flags: d1.flags,
        };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if !pp_device.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_device = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_set_fullscreen_state(
    _this: *mut c_void,
    _fullscreen: i32,
    _target: *mut c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_fullscreen_state(
    _this: *mut c_void,
    p_fullscreen: *mut i32,
    pp_target: *mut *mut c_void,
) -> HRESULT {
    if !p_fullscreen.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_fullscreen = 0 };
    }
    if !pp_target.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_target = std::ptr::null_mut() };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_last_present_count(
    this: *mut c_void,
    p_count: *mut u32,
) -> HRESULT {
    if p_count.is_null() {
        return E_POINTER;
    }
    // SAFETY: Valid `IDXGISwapChain3`.
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let count = sc.state.frame_counter.load(Ordering::Acquire) as u32;
    // SAFETY: Checked non-null.
    unsafe { *p_count = count };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_core_window(
    _this: *mut c_void,
    _riid: *const GUID,
    pp_unk: *mut *mut c_void,
) -> HRESULT {
    if !pp_unk.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_unk = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_rotation(
    _this: *mut c_void,
    p_rotation: *mut u32,
) -> HRESULT {
    if !p_rotation.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_rotation = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_source_size(
    this: *mut c_void,
    p_width: *mut u32,
    p_height: *mut u32,
) -> HRESULT {
    let Some(sc) = (unsafe { IDXGISwapChain3::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let guard = sc.state.inner.lock().unwrap_or_else(|p| p.into_inner());
    if !p_width.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_width = guard.desc.width };
    }
    if !p_height.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_height = guard.desc.height };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_get_maximum_frame_latency(
    _this: *mut c_void,
    p_max: *mut u32,
) -> HRESULT {
    if !p_max.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_max = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_check_color_space_support(
    _this: *mut c_void,
    _color_space: u32,
    p_support: *mut u32,
) -> HRESULT {
    if !p_support.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *p_support = 1 };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dxgi_stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dxgi_stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dxgi_stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dxgi_stub_get_parent(
    _this: *mut c_void,
    _riid: *const GUID,
    pp_parent: *mut *mut c_void,
) -> HRESULT {
    if !pp_parent.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_parent = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_ptr_stub(
    _this: *mut c_void,
    _ptr: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_ptr_stub_f32(
    _this: *mut c_void,
    _ptr: *const f32,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_u32_stub(_this: *mut c_void, _val: u32) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_ok_u32_u32_stub(
    _this: *mut c_void,
    _a: u32,
    _b: u32,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_notimpl_ptr(_this: *mut c_void, _ptr: *mut c_void) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_notimpl_f32(_this: *mut c_void, _ptr: *mut f32) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_notimpl_out(
    _this: *mut c_void,
    pp: *mut *mut c_void,
) -> HRESULT {
    if !pp.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_false_stub(_this: *mut c_void) -> i32 {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn swap_chain_null_stub(_this: *mut c_void) -> *mut c_void {
    std::ptr::null_mut()
}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frame(frame_index: u64, pixel: [u8; 4]) -> PresentedFrame {
        PresentedFrame {
            width: 2,
            height: 1,
            rgba8: [pixel, pixel].concat(),
            frame_index,
            elapsed_ms: frame_index as f64,
        }
    }

    #[test]
    fn frame_sink_first_frame_capture_is_opt_in_and_immutable() {
        // Default disabled: zero extra frame retention.
        let disabled = FrameSink::new();
        disabled.publish(sample_frame(0, [1, 2, 3, 255]));
        assert!(disabled.first_frame().is_none());
        assert_eq!(disabled.frame_count(), 1);

        // Opt-in enabled: retains frame #0 immutably across back-to-back publishes.
        let enabled = FrameSink::new();
        enabled.enable_first_frame_capture();
        let frame0 = sample_frame(0, [10, 20, 30, 128]);
        let frame1 = sample_frame(1, [40, 50, 60, 255]);
        let frame2 = sample_frame(2, [70, 80, 90, 200]);
        enabled.publish(frame0.clone());
        enabled.publish(frame1);
        enabled.publish(frame2.clone());

        assert_eq!(enabled.frame_count(), 3);
        let captured = enabled.first_frame().expect("frame #0 retained");
        assert_eq!(*captured, frame0);
        assert_eq!(enabled.latest_frame().unwrap(), frame2);
    }

    #[test]
    fn frame_has_nonblack_rgb_ignores_alpha_and_handles_odd_pixel_counts() {
        assert!(!frame_has_nonblack_rgb(&[]));
        assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 0]));
        assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 255]));
        assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 0, 0, 0, 0, 255]));
        assert!(!frame_has_nonblack_rgb(&[
            0, 0, 0, 128, 0, 0, 0, 255, 0, 0, 0, 64
        ]));
        // Trailing incomplete bytes are ignored.
        assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 255, 1, 2, 3]));
        // Any non-zero RGB channel in even or odd pixel positions triggers true.
        assert!(frame_has_nonblack_rgb(&[1, 0, 0, 0]));
        assert!(frame_has_nonblack_rgb(&[0, 1, 0, 0]));
        assert!(frame_has_nonblack_rgb(&[0, 0, 1, 0]));
        assert!(frame_has_nonblack_rgb(&[0, 0, 0, 255, 0, 0, 1, 0]));
        assert!(frame_has_nonblack_rgb(&[
            0, 0, 0, 0, 0, 0, 0, 255, 0, 2, 0, 0
        ]));
    }

    #[test]
    fn frame_sink_first_nonblack_frame_capture_skips_black_and_latches_index() {
        // Disabled by default: never retains non-black frames.
        let disabled = FrameSink::new();
        disabled.publish(sample_frame(0, [10, 20, 30, 255]));
        assert!(disabled.first_nonblack_frame().is_none());

        // Enabled: skips transparent black (0) and opaque black (1), latches frame 2.
        let enabled = FrameSink::new();
        enabled.enable_first_frame_capture();
        enabled.enable_first_nonblack_frame_capture();
        let f0 = sample_frame(0, [0, 0, 0, 0]);
        let f1 = sample_frame(1, [0, 0, 0, 255]);
        let f2 = sample_frame(2, [0, 1, 0, 255]);
        let f3 = sample_frame(3, [200, 100, 50, 255]);
        enabled.publish(f0.clone());
        assert!(enabled.first_nonblack_frame().is_none());
        assert_eq!(*enabled.first_frame().unwrap(), f0);

        enabled.publish(f1);
        assert!(enabled.first_nonblack_frame().is_none());

        enabled.publish(f2.clone());
        enabled.publish(f3.clone());
        let (idx, nb) = enabled
            .first_nonblack_frame()
            .expect("frame #2 latched as first non-black");
        assert_eq!(idx, 2);
        assert_eq!(*nb, f2);
        assert_eq!(*enabled.first_frame().unwrap(), f0);
        assert_eq!(enabled.latest_frame().unwrap(), f3);
        assert_eq!(enabled.frame_count(), 4);

        // When frame 0 is already non-black, both latches point to frame 0 with index 0.
        let both_zero = FrameSink::new();
        both_zero.enable_first_frame_capture();
        both_zero.enable_first_nonblack_frame_capture();
        let z0 = sample_frame(0, [5, 0, 0, 0]);
        both_zero.publish(z0.clone());
        let (z_idx, z_nb) = both_zero.first_nonblack_frame().unwrap();
        assert_eq!(z_idx, 0);
        assert_eq!(*z_nb, z0);
        assert_eq!(*both_zero.first_frame().unwrap(), z0);

        // wait_for_first_nonblack_frame returns immediately when already latched and times out when absent.
        let (w_idx, w_nb) = both_zero
            .wait_for_first_nonblack_frame(Duration::from_millis(50))
            .unwrap();
        assert_eq!(w_idx, 0);
        assert_eq!(*w_nb, z0);
        assert!(
            disabled
                .wait_for_first_nonblack_frame(Duration::from_millis(10))
                .is_none()
        );
    }

    #[test]
    fn frame_sink_readback_demand_sync_mask_covers_first_frame_only() {
        let sink = FrameSink::new();
        assert!(!sink.needs_readback());
        assert!(!sink.needs_sync_readback());

        // FIRST_NONBLACK alone uses the async ring (needs_readback == true, needs_sync_readback == false).
        sink.enable_first_nonblack_frame_capture();
        assert!(sink.needs_readback());
        assert!(!sink.needs_sync_readback());

        // Adding FIRST_FRAME forces synchronous frame-0 capture.
        sink.enable_first_frame_capture();
        assert!(sink.needs_readback());
        assert!(sink.needs_sync_readback());

        // Black frame 0 latches first_frame and clears FIRST_FRAME, transitioning to async ring.
        sink.publish(sample_frame(0, [0, 0, 0, 255]));
        assert!(sink.first_frame().is_some());
        assert!(sink.first_nonblack_frame().is_none());
        assert!(sink.needs_readback());
        assert!(!sink.needs_sync_readback());

        // Non-black frame 1 latches first_nonblack_frame and clears remaining demand.
        sink.publish(sample_frame(1, [4, 0, 0, 255]));
        assert_eq!(sink.first_nonblack_frame().expect("non-black latched").0, 1);
        assert!(!sink.needs_readback());
        assert!(!sink.needs_sync_readback());
        assert_eq!(sink.readback_demand_bits(), 0);
    }

    #[test]
    fn frame_sink_flush_pending_readbacks_invokes_live_and_prunes_dead_flushers() {
        let sink = Arc::new(FrameSink::new());
        let called = Arc::new(AtomicU32::new(0));
        let called_live = Arc::clone(&called);
        let sink_live = Arc::clone(&sink);
        let live: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            called_live.fetch_add(1, Ordering::SeqCst);
            // Re-acquiring FrameSink inside the flusher (publish) must never deadlock.
            sink_live.publish(sample_frame(0, [3, 4, 5, 255]));
        });
        let dead: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});

        sink.register_readback_flusher(Arc::downgrade(&live));
        sink.register_readback_flusher(Arc::downgrade(&dead));
        // Duplicate registration is ignored.
        sink.register_readback_flusher(Arc::downgrade(&live));
        assert_eq!(sink.inner.lock().unwrap().readback_flushers.len(), 2);

        drop(dead);
        sink.flush_pending_readbacks();
        assert_eq!(called.load(Ordering::SeqCst), 1);
        assert_eq!(sink.frame_count(), 1);
        // Dead weak entry was pruned during flush.
        assert_eq!(sink.inner.lock().unwrap().readback_flushers.len(), 1);

        drop(live);
        sink.flush_pending_readbacks();
        assert_eq!(called.load(Ordering::SeqCst), 1);
        assert_eq!(sink.inner.lock().unwrap().readback_flushers.len(), 0);
    }

    #[test]
    fn readback_unpack_packed16_formats() {
        assert_eq!(readback_bytes_per_pixel(Format::B5G6R5Unorm), 2);
        assert_eq!(readback_bytes_per_pixel(Format::B5G5R5A1Unorm), 2);

        // B5G6R5: pixel 0 = max R (0xF800), pixel 1 = max G (0x07E0), pixel 2 = max B (0x001F).
        let b5g6r5_raw: [u8; 6] = [0x00, 0xF8, 0xE0, 0x07, 0x1F, 0x00];
        let b5g6r5_rgba = unpack_rows_to_rgba8(&b5g6r5_raw, 3, 1, Format::B5G6R5Unorm, 2, 6, 6);
        assert_eq!(
            b5g6r5_rgba,
            vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]
        );

        // B5G5R5A1: pixel 0 = R=31,A=1 (0xFC00), pixel 1 = G=31,A=0 (0x03E0), pixel 2 = B=31,A=1 (0x801F).
        let b5g5r5a1_raw: [u8; 6] = [0x00, 0xFC, 0xE0, 0x03, 0x1F, 0x80];
        let b5g5r5a1_rgba =
            unpack_rows_to_rgba8(&b5g5r5a1_raw, 3, 1, Format::B5G5R5A1Unorm, 2, 6, 6);
        assert_eq!(
            b5g5r5a1_rgba,
            vec![255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 255]
        );
    }

    #[test]
    fn readback_slot_transitions_match_tracked_texture_state() {
        struct RecordingBarrierHost {
            inner: gantry_host_api::mock::MockHost,
            barriers: Mutex<Vec<(ResourceState, ResourceState)>>,
        }
        impl HostGpu for RecordingBarrierHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &gantry_host_api::device::Features {
                self.inner.features()
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: BufferId) {
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: BufferId,
            ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> GpuResult<gantry_host_api::TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: gantry_host_api::DescriptorHeapId,
                first: u32,
                descriptors: &[gantry_host_api::descriptor::Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> GpuResult<gantry_host_api::ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, id: CommandListId) {
                self.inner.destroy_command_list(id);
            }
            fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(id)
            }
            fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(id)
            }
            fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(id)
            }
            fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                let mut log = self.barriers.lock().unwrap();
                for b in barriers {
                    if matches!(
                        b.target,
                        gantry_host_api::command::BarrierTarget::Texture { .. }
                    ) {
                        log.push((b.before, b.after));
                    }
                }
                self.inner.barriers(id, barriers)
            }
            fn copy_buffer(
                &self,
                id: CommandListId,
                copy: &gantry_host_api::command::BufferCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer(id, copy)
            }
            fn copy_texture(
                &self,
                id: CommandListId,
                copy: &gantry_host_api::command::TextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture(id, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(id, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                id: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(id, copy)
            }
            fn clear_render_target(
                &self,
                id: CommandListId,
                view: gantry_host_api::TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(id, view, color)
            }
            fn clear_depth_stencil(
                &self,
                id: CommandListId,
                view: gantry_host_api::TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(id, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                id: CommandListId,
                desc: &gantry_host_api::command::RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(id, desc)
            }
            fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(id)
            }
            fn set_viewports(
                &self,
                id: CommandListId,
                vps: &[gantry_host_api::command::Viewport],
            ) -> GpuResult<()> {
                self.inner.set_viewports(id, vps)
            }
            fn set_scissors(
                &self,
                id: CommandListId,
                scs: &[gantry_host_api::command::ScissorRect],
            ) -> GpuResult<()> {
                self.inner.set_scissors(id, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                id: CommandListId,
                pipe: gantry_host_api::GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(id, pipe)
            }
            fn bind_compute_pipeline(
                &self,
                id: CommandListId,
                pipe: gantry_host_api::ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(id, pipe)
            }
            fn set_root_constants(
                &self,
                id: CommandListId,
                constants: gantry_host_api::command::RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(id, constants)
            }
            fn set_root_descriptor(
                &self,
                id: CommandListId,
                descriptor: gantry_host_api::command::RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(id, descriptor)
            }
            fn set_descriptor_table(
                &self,
                id: CommandListId,
                table: gantry_host_api::command::DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(id, table)
            }
            fn set_vertex_buffers(
                &self,
                id: CommandListId,
                slot: u32,
                views: &[gantry_host_api::command::VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(id, slot, views)
            }
            fn set_index_buffer(
                &self,
                id: CommandListId,
                view: gantry_host_api::command::IndexBufferView,
            ) -> GpuResult<()> {
                self.inner.set_index_buffer(id, view)
            }
            fn draw(
                &self,
                id: CommandListId,
                args: gantry_host_api::command::DrawArgs,
            ) -> GpuResult<()> {
                self.inner.draw(id, args)
            }
            fn draw_indexed(
                &self,
                id: CommandListId,
                args: gantry_host_api::command::DrawIndexedArgs,
            ) -> GpuResult<()> {
                self.inner.draw_indexed(id, args)
            }
            fn dispatch(
                &self,
                id: CommandListId,
                args: gantry_host_api::command::DispatchArgs,
            ) -> GpuResult<()> {
                self.inner.dispatch(id, args)
            }
            fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(value)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(
                &self,
                swapchain: gantry_host_api::SwapchainId,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        let host = Arc::new(RecordingBarrierHost {
            inner: gantry_host_api::mock::MockHost::new(),
            barriers: Mutex::new(Vec::new()),
        });
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let make_tex = |initial_state: ResourceState| {
            host_dyn
                .create_texture(
                    &TextureDesc::texture_2d(
                        4,
                        4,
                        Format::R8G8B8A8Unorm,
                        TextureUsage {
                            render_target: true,
                            copy_source: true,
                            ..Default::default()
                        },
                    )
                    .starting_in(initial_state),
                )
                .expect("texture")
        };

        let rt_tex = make_tex(ResourceState::RenderTarget);
        let cs_tex = make_tex(ResourceState::CopySource);
        let undef_tex = make_tex(ResourceState::Undefined);

        let mut rb = StagingReadback::new(Arc::clone(&host_dyn)).expect("readback");

        // 1. RenderTarget -> CopySource -> RenderTarget.
        let _ = rb
            .readback_texture_rgba8(
                rt_tex,
                4,
                4,
                Format::R8G8B8A8Unorm,
                ResourceState::RenderTarget,
            )
            .expect("rt readback");
        assert_eq!(
            std::mem::take(&mut *host.barriers.lock().unwrap()),
            vec![
                (ResourceState::RenderTarget, ResourceState::CopySource),
                (ResourceState::CopySource, ResourceState::RenderTarget),
            ]
        );

        // 2. CopySource omits redundant barriers.
        let _ = rb
            .readback_texture_rgba8(
                cs_tex,
                4,
                4,
                Format::R8G8B8A8Unorm,
                ResourceState::CopySource,
            )
            .expect("cs readback");
        assert!(host.barriers.lock().unwrap().is_empty());

        // 3. Undefined transitions Undefined -> CopySource -> Common (never back to Undefined).
        let _ = rb
            .readback_texture_rgba8(
                undef_tex,
                4,
                4,
                Format::R8G8B8A8Unorm,
                ResourceState::Undefined,
            )
            .expect("undef readback");
        assert_eq!(
            std::mem::take(&mut *host.barriers.lock().unwrap()),
            vec![
                (ResourceState::Undefined, ResourceState::CopySource),
                (ResourceState::CopySource, ResourceState::Common),
            ]
        );

        // 4. AsyncReadbackRing also threads RenderTarget state and preserves metadata.
        let mut ring = AsyncReadbackRing::new(Arc::clone(&host_dyn)).expect("ring");
        let _ = ring
            .submit_and_harvest(
                rt_tex,
                4,
                4,
                Format::R8G8B8A8Unorm,
                ResourceState::RenderTarget,
                100,
                1.0,
            )
            .expect("ring submit");
        assert_eq!(
            std::mem::take(&mut *host.barriers.lock().unwrap()),
            vec![
                (ResourceState::RenderTarget, ResourceState::CopySource),
                (ResourceState::CopySource, ResourceState::RenderTarget),
            ]
        );
        let drained = ring.drain().expect("drain");
        let h = drained.into_iter().flatten().next().expect("frame");
        assert_eq!(h.tex_id, rt_tex);
        assert_eq!(h.tex_state, ResourceState::RenderTarget);
    }
}
