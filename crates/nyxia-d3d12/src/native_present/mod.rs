//! Native GPU-resident Vulkan swapchain presentation over `Arc<dyn HostGpu>`.
//!
//! [`NativeSwapchainPresenter`] consumes Gantry's platform-neutral swapchain surface
//! ([`SurfaceTarget`], [`SwapchainDesc`], [`PresentMode`], [`SwapchainId`]) with zero OS/Win32
//! types in `nyxia-d3d12`.
//!
//! Presentation paths:
//! 1. **1:1 direct copy fast path**: when the source texture matches the swapchain's extent and
//!    format and both support copy usages (`copy_source` / `copy_dest`), copies directly on the
//!    GPU with zero shader overhead.
//! 2. **Fullscreen textured blit path**: draws a vertex-buffer-free fullscreen triangle sampling
//!    the guest texture with bilinear filtering into an aspect-ratio-preserving letterboxed
//!    viewport over a pure-black cleared swapchain image. When the guest texture lacks
//!    `TextureUsage::sampled` (e.g. RT-only backbuffer) but supports `copy_source`, copies it
//!    GPU-to-GPU into a single reusable sampled staging texture first.
//!
//! Neither path performs any GPU-to-CPU readback or synchronous per-frame fence wait.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gantry_host_api::command::{ScissorRect, Viewport};
use gantry_host_api::resource::{Format, ResourceState};
use gantry_host_api::swapchain::SwapchainInfo;
#[cfg(doc)]
use gantry_host_api::swapchain::{PresentMode, SurfaceTarget, SwapchainDesc};
use gantry_host_api::{HostGpu, SwapchainId, TextureId, TextureViewId};

mod mesh_overlay;
mod overlay;
mod present;
mod shaders;
mod swapchain;
#[cfg(test)]
mod tests;

use mesh_overlay::OverlayMeshCompositorState;
pub use mesh_overlay::{
    MAX_OVERLAY_MESH_DRAWS, OverlayAtlasUpdate, OverlayMeshDraw, OverlayMeshFrame,
    OverlayTextureId, OverlayVertex,
};
use overlay::OverlayCompositorState;
use shaders::BlitPipelineState;
pub(crate) use shaders::{
    blit_fragment_spirv, blit_vertex_spirv, overlay_mesh_fragment_spirv, overlay_mesh_vertex_spirv,
};
#[allow(unused_imports)]
pub(crate) use swapchain::timestamp_delta_to_ms;
use swapchain::{NO_GPU_FRAME_MS_BITS, PresenterCmdRing, TimestampQueryRing};

/// Preferred swapchain image count (falls back to 2 if the surface caps `max_image_count` at 2).
pub(super) const PREFERRED_IMAGE_COUNT: u32 = 3;

/// Preferred swapchain format matching the public `VkHost` single-plane swapchain default.
pub(super) const PREFERRED_FORMAT: Format = Format::B8G8R8A8Unorm;

/// Bounded SRV descriptor heap / source-view cache capacity.
///
/// Rotating guest double-/triple-buffered backbuffers each keep their own heap slot so
/// steady-state frames perform zero view churn, zero descriptor overwrites of in-flight slots,
/// and zero `wait_idle()` calls.
pub(super) const MAX_CACHED_SRC_VIEWS: usize = 8;

/// Clear color for swapchain render passes (pure opaque black for letterbox bars).
pub(super) const BLACK_CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Maximum number of simultaneous GPU-composited overlay layers (e.g. F3 HUD + compilation pill).
pub const MAX_NATIVE_OVERLAY_LAYERS: usize = 2;

/// Number of SRV descriptor slots reserved for grow-only overlay textures so texture growth can
/// retire previous textures/views/slots asynchronously without calling `wait_idle()`.
pub(super) const OVERLAY_SRV_HEAP_SLOTS: u32 = 16;

/// Byte alignment between packed overlay layers inside a shared upload staging buffer.
pub(super) const OVERLAY_UPLOAD_ALIGN: u64 = 256;

/// Minimum allocation size for a per-ring-slot overlay upload staging buffer (256 KiB).
pub(super) const OVERLAY_UPLOAD_MIN_BYTES: u64 = 256 * 1024;

/// Maximum overlay texture / viewport coordinate magnitude accepted before clamping/skipping.
pub(super) const MAX_OVERLAY_DIM: u32 = 16_384;

/// Minimum interval between presenter-side retained-frame refreshes while overlay layers are
/// staged so normal gameplay with active overlays pays at most one GPU-to-GPU copy every 250 ms.
pub(super) const RETAINED_FRAME_REFRESH_INTERVAL: Duration = Duration::from_millis(250);

/// CPU-rasterized straight-alpha RGBA8 overlay subrect composited directly onto the native Vulkan
/// swapchain by [`NativeSwapchainPresenter`].
#[derive(Clone, Debug)]
pub struct NativeOverlayLayer {
    /// Horizontal offset in swapchain physical pixels (left edge).
    pub x: i32,
    /// Vertical offset in swapchain physical pixels (top edge).
    pub y: i32,
    /// Active pixel width of `rgba8`.
    pub width: u32,
    /// Active pixel height of `rgba8`.
    pub height: u32,
    /// Tightly packed straight-alpha RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba8: Arc<[u8]>,
    /// Monotonic content generation; GPU upload is skipped whenever unchanged for a slot.
    pub generation: u64,
}

/// Map an sRGB colour format to its same-channel-order linear UNORM counterpart so raw encoded
/// bytes are copied/sampled without hardware sRGB-to-linear decode when presenting into a
/// non-sRGB swapchain surface.
#[inline]
pub(super) const fn linear_partner_format(fmt: Format) -> Format {
    match fmt {
        Format::R8G8B8A8UnormSrgb => Format::R8G8B8A8Unorm,
        Format::B8G8R8A8UnormSrgb => Format::B8G8R8A8Unorm,
        other => other,
    }
}

/// Choose the byte-preserving view/staging format for `src_fmt` when rendering into `dst_fmt`.
#[inline]
pub(super) const fn blit_sample_format(src_fmt: Format, dst_fmt: Format) -> Format {
    if !dst_fmt.is_srgb() {
        linear_partner_format(src_fmt)
    } else {
        src_fmt
    }
}

/// Compute an aspect-ratio-preserving letterbox/pillarbox [`Viewport`] fitting
/// `(src_w, src_h)` inside `(dst_w, dst_h)` without distortion or overflow.
///
/// Returns `None` if any dimension is `0`.
#[must_use]
pub fn compute_letterbox_viewport(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Option<Viewport> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let lhs = u128::from(src_w) * u128::from(dst_h);
    let rhs = u128::from(dst_w) * u128::from(src_h);
    let (vp_w, vp_h) = if lhs == rhs {
        (f64::from(dst_w), f64::from(dst_h))
    } else if lhs > rhs {
        // Source is wider than destination -> letterbox (black bars top & bottom).
        let h = (f64::from(dst_w) * f64::from(src_h)) / f64::from(src_w);
        (f64::from(dst_w), h.clamp(1.0, f64::from(dst_h)))
    } else {
        // Source is taller than destination -> pillarbox (black bars left & right).
        let w = (f64::from(dst_h) * f64::from(src_w)) / f64::from(src_h);
        (w.clamp(1.0, f64::from(dst_w)), f64::from(dst_h))
    };
    let x = ((f64::from(dst_w) - vp_w) * 0.5).max(0.0);
    let y = ((f64::from(dst_h) - vp_h) * 0.5).max(0.0);
    Some(Viewport {
        x: x as f32,
        y: y as f32,
        width: vp_w as f32,
        height: vp_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    })
}

/// Convert a letterbox [`Viewport`] into an integer [`ScissorRect`] clamped inside `(dst_w, dst_h)`.
pub(super) fn scissor_for_viewport(vp: Viewport, dst_w: u32, dst_h: u32) -> ScissorRect {
    if dst_w == 0 || dst_h == 0 {
        return ScissorRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
    }
    let x = (vp.x.floor().max(0.0) as u32).min(dst_w.saturating_sub(1));
    let y = (vp.y.floor().max(0.0) as u32).min(dst_h.saturating_sub(1));
    let max_w = dst_w.saturating_sub(x).max(1);
    let max_h = dst_h.saturating_sub(y).max(1);
    let width = (vp.width.ceil().max(1.0) as u32).clamp(1, max_w);
    let height = (vp.height.ceil().max(1.0) as u32).clamp(1, max_h);
    ScissorRect {
        x: x as i32,
        y: y as i32,
        width,
        height,
    }
}

/// Presenter-owned GPU copy of the most recently presented guest frame (captured prior to
/// overlay draws) so [`NativeSwapchainPresenter::represent_last_frame`] can repaint updated
/// overlay layers during guest `Present` stalls without touching guest-owned textures.
pub(super) struct RetainedFrame {
    pub(super) texture: TextureId,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: Format,
    pub(super) state: ResourceState,
    pub(super) valid: bool,
}

struct PresenterInner {
    swapchain: SwapchainId,
    info: SwapchainInfo,
    last_nonzero_extent: (u32, u32),
    cmd_ring: PresenterCmdRing,
    timestamps: Option<TimestampQueryRing>,
    swapchain_views: Vec<(TextureId, TextureViewId)>,
    blit: Option<BlitPipelineState>,
    overlay: Option<OverlayCompositorState>,
    mesh_overlay: Option<OverlayMeshCompositorState>,
    retained_frame: Option<RetainedFrame>,
    last_retained_refresh: Option<Instant>,
    needs_resize: bool,
}

/// GPU-resident single-plane Vulkan swapchain presenter over `Arc<dyn HostGpu>`.
///
/// Created once per presentation window and attached to [`crate::dxgi::FrameSink`] (or directly
/// to a [`crate::queue::CommandQueueState`]). Presents guest textures directly on the GPU with
/// zero CPU readback and zero synchronous per-frame fence waits.
pub struct NativeSwapchainPresenter {
    host: Arc<dyn HostGpu>,
    inner: Mutex<PresenterInner>,
    overlay_staging: Mutex<Vec<NativeOverlayLayer>>,
    overlay_compositor_ready: AtomicBool,
    overlay_mesh_staging: Mutex<Option<OverlayMeshFrame>>,
    overlay_atlas_queue: Mutex<Vec<OverlayAtlasUpdate>>,
    overlay_mesh_compositor_ready: AtomicBool,
    resize_pending: AtomicBool,
    pending_extent: AtomicU64,
    last_gpu_frame_ms_bits: AtomicU32,
}

impl NativeSwapchainPresenter {
    /// Return `true` when the GPU overlay compositor pipeline is initialized and ready to blend
    /// non-interactive overlay layers directly onto presented swapchain frames.
    ///
    /// Lock-free and non-blocking; clears automatically to `false` on any overlay pipeline or
    /// upload error so the UI gate falls back cleanly to egui readback.
    #[must_use]
    pub fn overlay_compositor_ready(&self) -> bool {
        self.overlay_compositor_ready.load(Ordering::Acquire)
    }

    /// Return the latest asynchronously measured GPU presentation pass duration in milliseconds,
    /// or `None` when GPU timestamps are unsupported or no submitted slot has retired yet.
    ///
    /// Note: this measures the presenter's GPU copy/blit pass only, not guest work submitted on
    /// other queues. Lock-free and non-blocking.
    #[must_use]
    pub fn last_gpu_frame_ms(&self) -> Option<f32> {
        let bits = self.last_gpu_frame_ms_bits.load(Ordering::Acquire);
        if bits == NO_GPU_FRAME_MS_BITS {
            return None;
        }
        let ms = f32::from_bits(bits);
        (ms.is_finite() && ms >= 0.0).then_some(ms)
    }
}

impl Drop for NativeSwapchainPresenter {
    fn drop(&mut self) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let _ = self.host.wait_idle();
        self.clear_retained_frame(&mut inner);
        self.clear_swapchain_views(&mut inner);
        if let Some(overlay) = inner.overlay.take() {
            overlay.destroy(&self.host);
        }
        if let Some(mesh_overlay) = inner.mesh_overlay.take() {
            mesh_overlay.destroy(&self.host);
        }
        if let Some(blit) = inner.blit.take() {
            blit.destroy(&self.host);
        }
        if let Some(ts) = inner.timestamps.take() {
            ts.destroy(&self.host);
        }
        inner.cmd_ring.destroy_all(&self.host);
        self.host.destroy_swapchain(inner.swapchain);
    }
}
