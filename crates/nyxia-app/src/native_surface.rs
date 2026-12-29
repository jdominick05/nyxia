//! Windows child presentation surface (`HWND`) for GPU-resident Vulkan swapchain
//! presentation, plus platform-independent readback-gating and extent-sync helpers.
//!
//! `eframe` owns the OpenGL/wgpu context of its secondary pop-out game viewport, so attaching
//! a second Vulkan swapchain directly onto `eframe`'s own `HWND` is invalid. On Windows,
//! [`NativePresentationSurface`] creates a lightweight child `HWND` on the UI thread with zero
//! GL/D3D context and transparent hit-testing (`WM_NCHITTEST -> HTTRANSPARENT`), keeping all
//! keyboard, mouse, focus, and hotkey input flowing directly to the `eframe` viewport.
//!
//! On non-Windows platforms (where Gantry's `SurfaceTarget` has no window backend),
//! [`NativePresentationSurface`] is a zero-cost stub that always returns `None` from creation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use gantry_host_api::swapchain::{PresentMode, SurfaceTarget};

use crate::upscale::FrameCapMode;

/// Platform-neutral, `Send + Sync` bundle of raw handles passed from the UI thread to the
/// session runtime thread so `gantry_host::context::Context::new` can enable WSI extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeWindowTarget {
    /// Raw Win32 `HWND` encoded as `usize`.
    pub hwnd: usize,
    /// Raw Win32 `HINSTANCE` encoded as `usize`.
    pub hinstance: usize,
    /// Initial swapchain width in physical pixels (always `>= 1`).
    pub initial_width: u32,
    /// Initial swapchain height in physical pixels (always `>= 1`).
    pub initial_height: u32,
}

impl NativeWindowTarget {
    /// Construct a Gantry neutral [`SurfaceTarget`] referencing this window.
    #[must_use]
    pub const fn to_surface_target(self) -> SurfaceTarget {
        SurfaceTarget::win32(self.hwnd, self.hinstance)
    }

    /// Convert to Gantry's platform-specific `WindowTarget` on Windows.
    #[cfg(windows)]
    #[must_use]
    pub fn to_gantry_window_target(self) -> gantry_host::context::WindowTarget {
        gantry_host::context::WindowTarget {
            hwnd: self.hwnd as windows_sys::Win32::Foundation::HWND,
            hinstance: self.hinstance as windows_sys::Win32::Foundation::HINSTANCE,
        }
    }
}

/// Live presentation path / fallback status surfaced in the `F3` Developer HUD and Display page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NativePresentStatus {
    /// Native Vulkan swapchain is visible and presenting with zero per-frame CPU readback.
    Active,
    /// Native Vulkan swapchain is visible and presenting with zero per-frame CPU readback while
    /// compositing overlays (`F3` HUD, compilation pill, corner toasts, and/or `Shift+Tab`) on the
    /// GPU.
    ActiveGpuOverlay,
    /// Session was created without a native window target (Linux/macOS, 3D/bench demo, or surface error).
    #[default]
    FallbackNoWindowTarget,
    /// User disabled native Vulkan presentation in Display settings.
    FallbackDisabledByConfig,
    /// Host GPU reported `single_plane_swapchain == false` or returned `Unsupported`.
    FallbackUnsupported,
    /// Surface or swapchain creation failed; session fell back cleanly to readback.
    FallbackCreateFailed,
    /// Presenter is visible but its GPU compositor is off: the `F3` HUD, compilation pill and
    /// toasts are left out rather than read back.
    OverlaysUnavailable,
    /// The `Shift+Tab` menu is open without a GPU compositor: the presenter is hidden and the menu
    /// is drawn by the window, without the game picture.
    MenuWithoutGameFrame,
    /// Presenter is attached, waiting for the first non-black guest frame.
    ReadbackStartup,
    /// Presenter is attached, displaying the zero-readback startup pipeline-preparation screen.
    NativeStartup,
    /// Presenter is attached and visible; continuous readback temporarily armed for `F12` capture.
    ReadbackScreenshot,
    /// Presenter is attached, hidden while a CPU upscaler mode is active.
    ReadbackUpscaler,
    /// Presenter is attached, hidden because runtime is stopped, failed, or showing diagnostics.
    ReadbackRuntimeState,
}

impl NativePresentStatus {
    /// Concise human-readable badge string for the `F3` Developer HUD and Display settings.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Active => "Native Vulkan (zero readback)",
            Self::ActiveGpuOverlay => "Native Vulkan (GPU overlay)",
            Self::FallbackNoWindowTarget => "Readback (no native surface)",
            Self::FallbackDisabledByConfig => "Readback (disabled in settings)",
            Self::FallbackUnsupported => "Readback (swapchain unsupported)",
            Self::FallbackCreateFailed => "Readback (surface init failed)",
            Self::OverlaysUnavailable => "Native Vulkan (overlays unavailable)",
            Self::MenuWithoutGameFrame => "Native Vulkan (menu without game picture)",
            Self::ReadbackStartup => "Readback (preparing pipelines)",
            Self::NativeStartup => "Native Vulkan (preparing pipelines)",
            Self::ReadbackScreenshot => "Native + one-shot readback (F12)",
            Self::ReadbackUpscaler => "Readback (software upscaler)",
            Self::ReadbackRuntimeState => "Readback (session inactive)",
        }
    }

    /// Return `true` when frames are currently being presented natively with zero CPU readback.
    #[must_use]
    pub const fn is_native_active(self) -> bool {
        matches!(
            self,
            Self::Active | Self::ActiveGpuOverlay | Self::OverlaysUnavailable
        )
    }

    /// Short name of why frames are read back, for the slow-frame report.
    #[must_use]
    pub const fn readback_reason(self) -> &'static str {
        match self {
            Self::FallbackNoWindowTarget => "no_native_surface",
            Self::FallbackDisabledByConfig => "native_present_disabled",
            Self::FallbackUnsupported => "swapchain_unsupported",
            Self::FallbackCreateFailed => "surface_init_failed",
            Self::ReadbackStartup => "first_nonblack_capture",
            Self::ReadbackScreenshot => "screenshot",
            Self::ReadbackUpscaler => "cpu_upscaler",
            Self::ReadbackRuntimeState => "session_inactive",
            Self::Active
            | Self::ActiveGpuOverlay
            | Self::OverlaysUnavailable
            | Self::MenuWithoutGameFrame
            | Self::NativeStartup => "window",
        }
    }
}

/// Inputs governing whether the native child `HWND` is visible and whether continuous
/// `FrameSink` readback demand must be held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadbackGateInputs {
    pub has_native_presenter: bool,
    /// `true` when the window owns a native presentation surface (`HWND`) awaiting or hosting a
    /// Vulkan swapchain.
    pub has_native_surface: bool,
    pub native_enabled_in_config: bool,
    pub capture_first_nonblack: bool,
    pub first_nonblack_seen: bool,
    pub frames_presented: u64,
    pub startup_compiling_pipelines: bool,
    /// `true` while the guest runtime is still in `RuntimeState::Starting`, before the native
    /// presenter has finished initializing or reported a fallback.
    pub runtime_is_starting: bool,
    pub runtime_is_running_or_starting: bool,
    pub overlay_open: bool,
    pub perf_hud_visible: bool,
    pub toast_active: bool,
    /// `true` only while the live in-game compilation pill is visible (never during the
    /// startup barrier screen, which keeps its own zero-readback `NativeStartup` status).
    pub compilation_indicator_active: bool,
    /// `true` once the native presenter's GPU overlay compositor pipeline succeeded and can
    /// alpha-blend all overlays (`F3` HUD, compilation pill, toasts, and `Shift+Tab`) directly on
    /// the GPU.
    pub native_overlay_compositor_ready: bool,
    pub screenshot_pending: bool,
    pub session_uses_cpu_upscaler: bool,
    pub fallback_reason: Option<NativePresentStatus>,
}

/// Resulting visibility, readback-guard retention, and status for one viewport frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePresentDecision {
    pub show_native_surface: bool,
    pub hold_readback_guard: bool,
    pub status: NativePresentStatus,
}

/// Pure decision function controlling native-surface visibility and zero-readback gating.
#[must_use]
pub const fn evaluate_native_present_gate(inputs: &ReadbackGateInputs) -> NativePresentDecision {
    if !inputs.has_native_presenter {
        if inputs.runtime_is_starting
            && inputs.runtime_is_running_or_starting
            && inputs.has_native_surface
            && inputs.fallback_reason.is_none()
        {
            if !inputs.native_enabled_in_config {
                return NativePresentDecision {
                    show_native_surface: false,
                    hold_readback_guard: true,
                    status: NativePresentStatus::FallbackDisabledByConfig,
                };
            }
            if inputs.capture_first_nonblack && !inputs.first_nonblack_seen {
                return NativePresentDecision {
                    show_native_surface: false,
                    hold_readback_guard: true,
                    status: NativePresentStatus::ReadbackStartup,
                };
            }
            if inputs.session_uses_cpu_upscaler {
                return NativePresentDecision {
                    show_native_surface: false,
                    hold_readback_guard: true,
                    status: NativePresentStatus::ReadbackUpscaler,
                };
            }
            // A screenshot needs a frame read back, whoever presents later.
            if inputs.screenshot_pending {
                return NativePresentDecision {
                    show_native_surface: false,
                    hold_readback_guard: true,
                    status: NativePresentStatus::ReadbackScreenshot,
                };
            }
            return NativePresentDecision {
                show_native_surface: false,
                hold_readback_guard: false,
                status: NativePresentStatus::NativeStartup,
            };
        }
        let status = match inputs.fallback_reason {
            Some(reason) => reason,
            None => NativePresentStatus::FallbackNoWindowTarget,
        };
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: true,
            status,
        };
    }
    if !inputs.native_enabled_in_config {
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: true,
            status: NativePresentStatus::FallbackDisabledByConfig,
        };
    }
    if !inputs.runtime_is_running_or_starting {
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: true,
            status: NativePresentStatus::ReadbackRuntimeState,
        };
    }
    if inputs.capture_first_nonblack && !inputs.first_nonblack_seen {
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: true,
            status: NativePresentStatus::ReadbackStartup,
        };
    }
    if inputs.session_uses_cpu_upscaler {
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: true,
            status: NativePresentStatus::ReadbackUpscaler,
        };
    }
    // No overlay is worth a full-frame copy per frame. Without the compositor the menu is drawn
    // by the window over its own backdrop; only a pending screenshot reads back.
    if inputs.overlay_open && !inputs.native_overlay_compositor_ready {
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: inputs.screenshot_pending,
            status: if inputs.screenshot_pending {
                NativePresentStatus::ReadbackScreenshot
            } else {
                NativePresentStatus::MenuWithoutGameFrame
            },
        };
    }
    if inputs.screenshot_pending {
        return NativePresentDecision {
            show_native_surface: true,
            hold_readback_guard: true,
            status: NativePresentStatus::ReadbackScreenshot,
        };
    }
    if !inputs.capture_first_nonblack
        && (inputs.frames_presented == 0 || inputs.startup_compiling_pipelines)
    {
        return NativePresentDecision {
            show_native_surface: false,
            hold_readback_guard: false,
            status: NativePresentStatus::NativeStartup,
        };
    }
    if inputs.overlay_open
        || inputs.perf_hud_visible
        || inputs.toast_active
        || inputs.compilation_indicator_active
    {
        return NativePresentDecision {
            show_native_surface: true,
            hold_readback_guard: false,
            status: if inputs.native_overlay_compositor_ready {
                NativePresentStatus::ActiveGpuOverlay
            } else {
                NativePresentStatus::OverlaysUnavailable
            },
        };
    }
    NativePresentDecision {
        show_native_surface: true,
        hold_readback_guard: false,
        status: NativePresentStatus::Active,
    }
}

/// Pending one-shot `F12` screenshot captured via temporary `FrameSink` readback demand.
#[derive(Clone, Copy, Debug)]
pub struct PendingScreenshot {
    pub baseline_frame_index: Option<u64>,
    pub started_at: Instant,
}

impl PendingScreenshot {
    /// Maximum time to wait for a freshly published frame before timing out cleanly.
    pub const TIMEOUT: Duration = Duration::from_secs(2);

    /// Return `true` when `latest_index` represents a newly captured frame distinct from the
    /// stale frame (if any) present when `F12` was pressed.
    #[must_use]
    pub fn is_ready(&self, latest_index: Option<u64>) -> bool {
        matches!(latest_index, Some(idx) if Some(idx) != self.baseline_frame_index)
    }

    /// Return `true` if the one-shot capture wait exceeded [`Self::TIMEOUT`].
    #[must_use]
    pub fn is_timed_out(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.started_at) >= Self::TIMEOUT
    }
}

/// Result of computing how to synchronize the child `HWND` and swapchain extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceSyncPlan {
    pub resize_extent: (u32, u32),
    pub should_resize_presenter: bool,
    pub should_move_window: bool,
    pub show_window: bool,
    pub should_update_visibility: bool,
}

/// Compute synchronized Win32 child geometry, visibility, and presenter resize intent.
///
/// Zero width or height represents a minimized window: the child `HWND` is hidden and the
/// presenter receives `request_resize(0, 0)` once until restored to a non-zero size.
#[must_use]
pub fn compute_surface_sync_plan(
    client_w: u32,
    client_h: u32,
    want_visible: bool,
    last_extent: Option<(u32, u32)>,
    last_visible: Option<bool>,
) -> SurfaceSyncPlan {
    if client_w == 0 || client_h == 0 {
        let extent_changed = last_extent != Some((0, 0));
        return SurfaceSyncPlan {
            resize_extent: (0, 0),
            should_resize_presenter: extent_changed,
            should_move_window: false,
            show_window: false,
            should_update_visibility: last_visible != Some(false),
        };
    }
    let extent = (client_w, client_h);
    let extent_changed = last_extent != Some(extent);
    SurfaceSyncPlan {
        resize_extent: extent,
        should_resize_presenter: extent_changed,
        should_move_window: extent_changed,
        show_window: want_visible,
        should_update_visibility: last_visible != Some(want_visible),
    }
}

/// Ordered candidate [`PresentMode`] list for constructing a native swapchain matching
/// `frame_cap`.
///
/// `PresentMode::Fifo` is always last (or sole) because Vulkan guarantees every surface
/// supports FIFO.
#[must_use]
pub fn present_mode_candidates_for_cap(frame_cap: FrameCapMode) -> &'static [PresentMode] {
    match frame_cap {
        FrameCapMode::Uncapped => &[
            PresentMode::Mailbox,
            PresentMode::Immediate,
            PresentMode::Fifo,
        ],
        FrameCapMode::Fps60 | FrameCapMode::Fps120 => &[PresentMode::Fifo],
    }
}

/// Short label for a Gantry [`PresentMode`] used in runtime diagnostics.
#[must_use]
pub const fn present_mode_label(mode: PresentMode) -> &'static str {
    match mode {
        PresentMode::Fifo => "Fifo",
        PresentMode::Immediate => "Immediate",
        PresentMode::Mailbox => "Mailbox",
    }
}

/// Deferred UI-thread destruction entry ensuring `DestroyWindow` runs ONLY on the UI thread
/// and ONLY after the teardown has released `NativeSwapchainPresenter` and `VkHost`. The runtime
/// thread has exited by then, except when the process is ending, where it is not joined.
pub struct PendingSurfaceDestroy {
    surface: Option<NativePresentationSurface>,
    teardown_done: Arc<AtomicBool>,
}

impl PendingSurfaceDestroy {
    /// Wrap a hidden `surface` awaiting `teardown_done` before destruction on the UI thread.
    #[must_use]
    pub fn new(surface: NativePresentationSurface, teardown_done: Arc<AtomicBool>) -> Self {
        Self {
            surface: Some(surface),
            teardown_done,
        }
    }

    /// Destroy the surface if the runtime thread has finished. Returns `true` when retired.
    pub fn poll_destroy(&mut self) -> bool {
        if self.teardown_done.load(Ordering::Acquire) {
            self.surface.take();
            true
        } else {
            false
        }
    }

    /// Briefly wait for teardown completion during process exit, then destroy on the UI thread.
    pub fn wait_and_destroy(mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while !self.teardown_done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        if !self.teardown_done.load(Ordering::Acquire) {
            eprintln!(
                "[nyxia-app] teardown: not finished after {} ms, destroying the window anyway",
                timeout.as_millis()
            );
        }
        self.surface.take();
    }
}

// ----------------------------------------------------------------------------
// Windows implementation
// ----------------------------------------------------------------------------

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::sync::Once;

    use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;

    use super::{NativeWindowTarget, SurfaceSyncPlan};

    const WS_CHILD: u32 = 0x4000_0000;
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
    const WS_CLIPCHILDREN: u32 = 0x0200_0000;
    const WS_EX_NOPARENTNOTIFY: u32 = 0x0000_0004;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
    const GWL_STYLE: i32 = -16;
    const SW_HIDE: i32 = 0;
    const SW_SHOWNA: i32 = 8;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const SWP_FRAMECHANGED: u32 = 0x0020;
    const WM_PAINT: u32 = 0x000F;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_NCHITTEST: u32 = 0x0084;
    const HTTRANSPARENT: LRESULT = -1;

    type WndProc = Option<unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT>;

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: HINSTANCE,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: *mut c_void,
        f_erase: i32,
        rc_paint: RECT,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(wc: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            hwnd_parent: HWND,
            h_menu: *mut c_void,
            h_instance: HINSTANCE,
            lp_param: *mut c_void,
        ) -> HWND;
        fn DestroyWindow(hwnd: HWND) -> i32;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn BeginPaint(hwnd: HWND, lp_paint: *mut PaintStruct) -> *mut c_void;
        fn EndPaint(hwnd: HWND, lp_paint: *const PaintStruct) -> i32;
        fn SetParent(hwnd_child: HWND, hwnd_new_parent: HWND) -> HWND;
        fn GetWindowLongW(hwnd: HWND, n_index: i32) -> i32;
        fn SetWindowLongW(hwnd: HWND, n_index: i32, dw_new_long: i32) -> i32;
        fn SetWindowPos(
            hwnd: HWND,
            hwnd_insert_after: HWND,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: u32,
        ) -> i32;
        fn ShowWindow(hwnd: HWND, n_cmd_show: i32) -> i32;
        fn GetClientRect(hwnd: HWND, lp_rect: *mut RECT) -> i32;
        fn IsWindow(hwnd: HWND) -> i32;
        fn IsWindowVisible(hwnd: HWND) -> i32;
        fn IsIconic(hwnd: HWND) -> i32;
        fn EnumWindows(
            lp_enum_func: unsafe extern "system" fn(HWND, LPARAM) -> i32,
            l_param: LPARAM,
        ) -> i32;
        fn GetWindowThreadProcessId(hwnd: HWND, lpdw_process_id: *mut u32) -> u32;
        fn GetWindowTextW(hwnd: HWND, lp_string: *mut u16, n_max_count: i32) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcessId() -> u32;
    }

    const CLASS_NAME: &[u16] = &[
        b'N' as u16,
        b'y' as u16,
        b'x' as u16,
        b'i' as u16,
        b'a' as u16,
        b'N' as u16,
        b'a' as u16,
        b't' as u16,
        b'i' as u16,
        b'v' as u16,
        b'e' as u16,
        b'P' as u16,
        b'r' as u16,
        b'e' as u16,
        b's' as u16,
        b'e' as u16,
        b'n' as u16,
        b't' as u16,
        b'S' as u16,
        b'u' as u16,
        b'r' as u16,
        b'f' as u16,
        b'a' as u16,
        b'c' as u16,
        b'e' as u16,
        0,
    ];

    unsafe extern "system" fn surface_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            // Pass all hit-testing / mouse clicks directly through to the parent eframe viewport.
            WM_NCHITTEST => HTTRANSPARENT,
            // Suppress GDI background erase flashes behind the Vulkan swapchain.
            WM_ERASEBKGND => 1,
            WM_PAINT => {
                let mut ps = PaintStruct {
                    hdc: std::ptr::null_mut(),
                    f_erase: 0,
                    rc_paint: RECT {
                        left: 0,
                        top: 0,
                        right: 0,
                        bottom: 0,
                    },
                    f_restore: 0,
                    f_inc_update: 0,
                    rgb_reserved: [0u8; 32],
                };
                // SAFETY: `hwnd` is a valid window owned by this thread and `ps` is initialized.
                unsafe {
                    let _ = BeginPaint(hwnd, &mut ps);
                    let _ = EndPaint(hwnd, &ps);
                }
                0
            }
            // SAFETY: Standard fallback for all unhandled window messages.
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    fn ensure_class_registered(hinstance: HINSTANCE) {
        static REGISTER_ONCE: Once = Once::new();
        REGISTER_ONCE.call_once(|| {
            let wc = WndClassExW {
                cb_size: std::mem::size_of::<WndClassExW>() as u32,
                style: 0,
                lpfn_wnd_proc: Some(surface_wnd_proc),
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinstance,
                h_icon: std::ptr::null_mut(),
                h_cursor: std::ptr::null_mut(),
                hbr_background: std::ptr::null_mut(),
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: CLASS_NAME.as_ptr(),
                h_icon_sm: std::ptr::null_mut(),
            };
            // SAFETY: `wc.cb_size` matches `WNDCLASSEXW` and `CLASS_NAME` is static NUL-terminated UTF-16.
            unsafe {
                let _ = RegisterClassExW(&wc);
            }
        });
    }

    struct EnumSearchState<'a> {
        pid: u32,
        self_hwnd: HWND,
        claimed_parents: &'a [usize],
        target_title: &'a [u16],
        found_visible: HWND,
        found_any: HWND,
    }

    unsafe extern "system" fn enum_find_viewport(hwnd: HWND, lparam: LPARAM) -> i32 {
        // SAFETY: `lparam` points to the live `EnumSearchState` stack local during `EnumWindows`.
        let st = unsafe { &mut *(lparam as *mut EnumSearchState<'_>) };
        if hwnd == st.self_hwnd || st.claimed_parents.contains(&(hwnd as usize)) {
            return 1;
        }
        let mut pid = 0u32;
        // SAFETY: `hwnd` is supplied by `EnumWindows` and `pid` is a valid stack out-param.
        unsafe {
            let _ = GetWindowThreadProcessId(hwnd, &mut pid);
        }
        if pid != st.pid {
            return 1;
        }
        let mut buf = [0u16; 512];
        // SAFETY: `buf` is a valid writable UTF-16 slice.
        let len = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
        if len <= 0 {
            return 1;
        }
        let slice = &buf[..len as usize];
        if slice == st.target_title {
            // SAFETY: `hwnd` is valid during enumeration.
            let visible = unsafe { IsWindowVisible(hwnd) } != 0;
            if visible {
                st.found_visible = hwnd;
                return 0;
            }
            if st.found_any.is_null() {
                st.found_any = hwnd;
            }
        }
        1
    }

    /// Lightweight Win32 child `HWND` hosting a Vulkan swapchain over an `eframe` viewport.
    ///
    /// Must be created and destroyed on the main UI thread.
    pub struct NativePresentationSurface {
        hwnd: HWND,
        hinstance: HINSTANCE,
        parent_hwnd: HWND,
        initial_width: u32,
        initial_height: u32,
    }

    impl NativePresentationSurface {
        /// Create a hidden Win32 presentation `HWND` on the calling UI thread.
        #[must_use]
        pub fn create(initial_width: u32, initial_height: u32) -> Option<Self> {
            // SAFETY: Passing NULL returns the module handle of the running executable.
            let hinstance = unsafe { GetModuleHandleW(std::ptr::null()) };
            if hinstance.is_null() {
                return None;
            }
            ensure_class_registered(hinstance);
            let w = initial_width.clamp(1, 16_384) as i32;
            let h = initial_height.clamp(1, 16_384) as i32;
            let window_name = [0u16];
            // Create hidden as WS_POPUP first so Gantry can construct VkSurfaceKHR before the
            // eframe secondary viewport HWND exists; `attach_to_viewport_by_title` reparents it.
            // SAFETY: Class is registered above, strings are NUL-terminated UTF-16.
            let hwnd = unsafe {
                CreateWindowExW(
                    WS_EX_NOACTIVATE | WS_EX_NOPARENTNOTIFY,
                    CLASS_NAME.as_ptr(),
                    window_name.as_ptr(),
                    WS_POPUP | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
                    0,
                    0,
                    w,
                    h,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    hinstance,
                    std::ptr::null_mut(),
                )
            };
            if hwnd.is_null() {
                return None;
            }
            Some(Self {
                hwnd,
                hinstance,
                parent_hwnd: std::ptr::null_mut(),
                initial_width: initial_width.max(1),
                initial_height: initial_height.max(1),
            })
        }

        /// Raw `Send + Sync` handle bundle passed into `LaunchSession`.
        #[must_use]
        pub fn target(&self) -> NativeWindowTarget {
            NativeWindowTarget {
                hwnd: self.hwnd as usize,
                hinstance: self.hinstance as usize,
                initial_width: self.initial_width,
                initial_height: self.initial_height,
            }
        }

        /// Return `true` if the parent `eframe` viewport `HWND` is currently attached and alive.
        #[must_use]
        pub fn is_parent_attached(&self) -> bool {
            // SAFETY: `IsWindow` safely accepts any handle value.
            !self.parent_hwnd.is_null() && unsafe { IsWindow(self.parent_hwnd) != 0 }
        }

        /// Return the attached parent `eframe` viewport `HWND`, if any.
        #[must_use]
        pub fn parent_hwnd(&self) -> Option<usize> {
            self.is_parent_attached()
                .then_some(self.parent_hwnd as usize)
        }

        /// Locate this process's `eframe` game viewport matching `title` (skipping any
        /// `claimed_parents` already bound to other sessions) and reparent into it.
        pub fn attach_to_viewport_by_title(
            &mut self,
            title: &str,
            claimed_parents: &[usize],
        ) -> bool {
            if self.is_parent_attached() {
                return true;
            }
            let target_utf16: Vec<u16> = title.encode_utf16().collect();
            if target_utf16.is_empty() || target_utf16.len() >= 512 {
                return false;
            }
            // SAFETY: `GetCurrentProcessId` has no preconditions.
            let pid = unsafe { GetCurrentProcessId() };
            let mut st = EnumSearchState {
                pid,
                self_hwnd: self.hwnd,
                claimed_parents,
                target_title: &target_utf16,
                found_visible: std::ptr::null_mut(),
                found_any: std::ptr::null_mut(),
            };
            // SAFETY: `st` lives on the stack for the entire synchronous `EnumWindows` call.
            unsafe {
                let _ = EnumWindows(
                    enum_find_viewport,
                    (&mut st as *mut EnumSearchState<'_>) as LPARAM,
                );
            }
            let parent = if !st.found_visible.is_null() {
                st.found_visible
            } else {
                st.found_any
            };
            if parent.is_null() {
                return false;
            }
            // SAFETY: Both `self.hwnd` and `parent` belong to this process and UI thread.
            unsafe {
                let parent_style = GetWindowLongW(parent, GWL_STYLE);
                let _ = SetWindowLongW(parent, GWL_STYLE, parent_style | (WS_CLIPCHILDREN as i32));
                let child_style = (WS_CHILD | WS_CLIPSIBLINGS | WS_CLIPCHILDREN) as i32;
                let _ = SetWindowLongW(self.hwnd, GWL_STYLE, child_style);
                let _ = SetParent(self.hwnd, parent);
            }
            self.parent_hwnd = parent;
            let (w, h) = self.parent_client_size();
            let cw = w.max(1) as i32;
            let ch = h.max(1) as i32;
            // SAFETY: `self.hwnd` is now a valid child of `parent` on this UI thread.
            unsafe {
                let _ = SetWindowPos(
                    self.hwnd,
                    std::ptr::null_mut(),
                    0,
                    0,
                    cw,
                    ch,
                    SWP_NOACTIVATE | SWP_FRAMECHANGED,
                );
            }
            true
        }

        /// Query the parent viewport's client area in physical pixels (`(0, 0)` if minimized).
        #[must_use]
        pub fn parent_client_size(&self) -> (u32, u32) {
            if !self.is_parent_attached() {
                return (0, 0);
            }
            // SAFETY: `self.parent_hwnd` was just validated by `IsWindow`.
            if unsafe { IsIconic(self.parent_hwnd) } != 0 {
                return (0, 0);
            }
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            // SAFETY: `rect` is a valid stack out-param.
            if unsafe { GetClientRect(self.parent_hwnd, &mut rect) } == 0 {
                return (0, 0);
            }
            let w = rect.right.saturating_sub(rect.left).max(0) as u32;
            let h = rect.bottom.saturating_sub(rect.top).max(0) as u32;
            (w, h)
        }

        /// Apply synchronized geometry and visibility from [`super::compute_surface_sync_plan`].
        pub fn apply_sync(&self, plan: SurfaceSyncPlan) {
            if !self.is_parent_attached() {
                return;
            }
            if plan.should_move_window && plan.resize_extent.0 > 0 && plan.resize_extent.1 > 0 {
                // SAFETY: `self.hwnd` is a valid child window owned by this UI thread.
                unsafe {
                    let _ = SetWindowPos(
                        self.hwnd,
                        std::ptr::null_mut(),
                        0,
                        0,
                        plan.resize_extent.0 as i32,
                        plan.resize_extent.1 as i32,
                        SWP_NOACTIVATE,
                    );
                }
            }
            if plan.should_update_visibility {
                // SAFETY: `SW_SHOWNA` displays without stealing focus from eframe.
                unsafe {
                    let _ = ShowWindow(
                        self.hwnd,
                        if plan.show_window { SW_SHOWNA } else { SW_HIDE },
                    );
                }
            }
        }

        /// Hide and decouple the surface from its parent `eframe` viewport (`SetParent(hwnd, NULL)`
        /// + restore `WS_POPUP`) while keeping the exact same `HWND` identity alive so `eframe`
        /// closing its viewport cannot auto-destroy the `HWND` before `VkSurfaceKHR` teardown.
        pub fn detach_to_hidden_popup(&mut self) {
            if self.hwnd.is_null() {
                return;
            }
            // SAFETY: Both `self.hwnd` and `self.parent_hwnd` belong to this creating UI thread.
            unsafe {
                if IsWindow(self.hwnd) != 0 {
                    let _ = ShowWindow(self.hwnd, SW_HIDE);
                    if !self.parent_hwnd.is_null() {
                        let _ = SetParent(self.hwnd, std::ptr::null_mut());
                        let popup_style = (WS_POPUP | WS_CLIPSIBLINGS | WS_CLIPCHILDREN) as i32;
                        let _ = SetWindowLongW(self.hwnd, GWL_STYLE, popup_style);
                        let _ = SetWindowPos(
                            self.hwnd,
                            std::ptr::null_mut(),
                            0,
                            0,
                            0,
                            0,
                            SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_FRAMECHANGED,
                        );
                    }
                }
            }
            self.parent_hwnd = std::ptr::null_mut();
        }
    }

    impl Drop for NativePresentationSurface {
        fn drop(&mut self) {
            if !self.hwnd.is_null() {
                // SAFETY: `DestroyWindow` runs on the creating UI thread after the runtime thread
                // has exited and destroyed `NativeSwapchainPresenter` / `VkHost`; guard with
                // `IsWindow` as defense in depth against any external destruction.
                unsafe {
                    if IsWindow(self.hwnd) != 0 {
                        let _ = DestroyWindow(self.hwnd);
                    }
                }
                self.hwnd = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{NativeWindowTarget, SurfaceSyncPlan};

    /// Zero-cost non-Windows stub (Gantry's `SurfaceTarget` has no Linux/X11/Wayland backend).
    pub struct NativePresentationSurface;

    impl NativePresentationSurface {
        /// Always returns `None` on non-Windows platforms.
        #[must_use]
        pub fn create(_initial_width: u32, _initial_height: u32) -> Option<Self> {
            None
        }

        #[must_use]
        pub fn target(&self) -> NativeWindowTarget {
            NativeWindowTarget {
                hwnd: 0,
                hinstance: 0,
                initial_width: 1,
                initial_height: 1,
            }
        }

        #[must_use]
        pub fn is_parent_attached(&self) -> bool {
            false
        }

        #[must_use]
        pub fn parent_hwnd(&self) -> Option<usize> {
            None
        }

        pub fn attach_to_viewport_by_title(
            &mut self,
            _title: &str,
            _claimed_parents: &[usize],
        ) -> bool {
            false
        }

        #[must_use]
        pub fn parent_client_size(&self) -> (u32, u32) {
            (0, 0)
        }

        pub fn apply_sync(&self, _plan: SurfaceSyncPlan) {}

        pub fn detach_to_hidden_popup(&mut self) {}
    }
}

pub use imp::NativePresentationSurface;

#[cfg(test)]
mod tests {
    use super::*;

    fn active_inputs() -> ReadbackGateInputs {
        ReadbackGateInputs {
            has_native_presenter: true,
            has_native_surface: true,
            native_enabled_in_config: true,
            capture_first_nonblack: false,
            first_nonblack_seen: true,
            frames_presented: 2,
            startup_compiling_pipelines: false,
            runtime_is_starting: false,
            runtime_is_running_or_starting: true,
            overlay_open: false,
            perf_hud_visible: false,
            toast_active: false,
            compilation_indicator_active: false,
            native_overlay_compositor_ready: false,
            screenshot_pending: false,
            session_uses_cpu_upscaler: false,
            fallback_reason: None,
        }
    }

    #[test]
    fn gate_drops_readback_only_in_clean_native_gameplay() {
        let d = evaluate_native_present_gate(&active_inputs());
        assert!(d.show_native_surface);
        assert!(!d.hold_readback_guard);
        assert_eq!(d.status, NativePresentStatus::Active);
        assert!(d.status.is_native_active());
    }

    #[test]
    fn gate_reads_back_for_startup_capture_upscaler_and_screenshot() {
        let cases = [
            (
                ReadbackGateInputs {
                    capture_first_nonblack: true,
                    first_nonblack_seen: false,
                    ..active_inputs()
                },
                false,
                true,
                NativePresentStatus::ReadbackStartup,
            ),
            (
                ReadbackGateInputs {
                    session_uses_cpu_upscaler: true,
                    ..active_inputs()
                },
                false,
                true,
                NativePresentStatus::ReadbackUpscaler,
            ),
            (
                ReadbackGateInputs {
                    runtime_is_running_or_starting: false,
                    ..active_inputs()
                },
                false,
                true,
                NativePresentStatus::ReadbackRuntimeState,
            ),
            // F12 screenshot keeps the native surface visible while temporarily arming readback.
            (
                ReadbackGateInputs {
                    screenshot_pending: true,
                    ..active_inputs()
                },
                true,
                true,
                NativePresentStatus::ReadbackScreenshot,
            ),
        ];

        for (inp, expect_show, expect_guard, expect_status) in cases {
            let d = evaluate_native_present_gate(&inp);
            assert_eq!(d.show_native_surface, expect_show, "{inp:?}");
            assert_eq!(d.hold_readback_guard, expect_guard, "{inp:?}");
            assert_eq!(d.status, expect_status, "{inp:?}");
            assert!(!d.status.is_native_active());
        }
    }

    #[test]
    fn gate_shows_native_immediately_when_first_nonblack_capture_disabled() {
        let d = evaluate_native_present_gate(&ReadbackGateInputs {
            capture_first_nonblack: false,
            first_nonblack_seen: false,
            frames_presented: 2,
            startup_compiling_pipelines: false,
            ..active_inputs()
        });
        assert!(d.show_native_surface);
        assert!(!d.hold_readback_guard);
        assert_eq!(d.status, NativePresentStatus::Active);
        assert!(d.status.is_native_active());
    }

    #[test]
    fn gate_uses_zero_readback_native_startup_until_frames_and_psos_settle() {
        assert_eq!(
            NativePresentStatus::NativeStartup.label(),
            "Native Vulkan (preparing pipelines)"
        );

        // Frame 0 with capture off -> NativeStartup, zero readback guard.
        let frame0 = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 0,
            startup_compiling_pipelines: false,
            first_nonblack_seen: false,
            ..active_inputs()
        });
        assert!(!frame0.show_native_surface);
        assert!(!frame0.hold_readback_guard);
        assert_eq!(frame0.status, NativePresentStatus::NativeStartup);
        assert!(!frame0.status.is_native_active());

        // Frame 1 while compiling pipelines -> stays NativeStartup with zero readback guard.
        let frame1_compiling = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 1,
            startup_compiling_pipelines: true,
            first_nonblack_seen: false,
            ..active_inputs()
        });
        assert!(!frame1_compiling.show_native_surface);
        assert!(!frame1_compiling.hold_readback_guard);
        assert_eq!(frame1_compiling.status, NativePresentStatus::NativeStartup);

        // Frame 1 after compilation settles -> flips directly to Active.
        let frame1_settled = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 1,
            startup_compiling_pipelines: false,
            first_nonblack_seen: false,
            ..active_inputs()
        });
        assert!(frame1_settled.show_native_surface);
        assert!(!frame1_settled.hold_readback_guard);
        assert_eq!(frame1_settled.status, NativePresentStatus::Active);

        // Frame >= 2 while startup compilation is still advancing stays NativeStartup with
        // zero readback (no blank black native surface).
        let frame2_compiling = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 2,
            startup_compiling_pipelines: true,
            first_nonblack_seen: false,
            ..active_inputs()
        });
        assert!(!frame2_compiling.show_native_surface);
        assert!(!frame2_compiling.hold_readback_guard);
        assert_eq!(frame2_compiling.status, NativePresentStatus::NativeStartup);

        // Frame >= 2 once compilation settles flips to Active.
        let frame2_settled = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 2,
            startup_compiling_pipelines: false,
            first_nonblack_seen: false,
            ..active_inputs()
        });
        assert!(frame2_settled.show_native_surface);
        assert!(!frame2_settled.hold_readback_guard);
        assert_eq!(frame2_settled.status, NativePresentStatus::Active);

        // Opening the menu during startup still hides the surface, without a frame copy.
        let overlay = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 0,
            overlay_open: true,
            ..active_inputs()
        });
        assert!(!overlay.show_native_surface);
        assert!(!overlay.hold_readback_guard);
        assert_eq!(overlay.status, NativePresentStatus::MenuWithoutGameFrame);

        let hud = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 0,
            perf_hud_visible: true,
            ..active_inputs()
        });
        assert!(!hud.show_native_surface);
        assert!(!hud.hold_readback_guard);
        assert_eq!(hud.status, NativePresentStatus::NativeStartup);

        // Capture enabled keeps ReadbackStartup with readback guard held until non-black latched.
        let capture = evaluate_native_present_gate(&ReadbackGateInputs {
            capture_first_nonblack: true,
            first_nonblack_seen: false,
            frames_presented: 0,
            startup_compiling_pipelines: true,
            ..active_inputs()
        });
        assert!(!capture.show_native_surface);
        assert!(capture.hold_readback_guard);
        assert_eq!(capture.status, NativePresentStatus::ReadbackStartup);
    }

    #[test]
    fn gate_never_reads_back_for_the_compilation_pill() {
        for frames in [2_u64, 50] {
            let visible = evaluate_native_present_gate(&ReadbackGateInputs {
                frames_presented: frames,
                compilation_indicator_active: true,
                ..active_inputs()
            });
            assert!(visible.show_native_surface);
            assert!(!visible.hold_readback_guard);
            assert_eq!(visible.status, NativePresentStatus::OverlaysUnavailable);
            assert!(visible.status.is_native_active());

            let hidden = evaluate_native_present_gate(&ReadbackGateInputs {
                frames_presented: frames,
                compilation_indicator_active: false,
                ..active_inputs()
            });
            assert!(hidden.show_native_surface);
            assert!(!hidden.hold_readback_guard);
            assert_eq!(hidden.status, NativePresentStatus::Active);
        }

        // Startup barrier keeps zero-readback NativeStartup even if a pill flag leaks through.
        for frames in [0_u64, 1, 2] {
            let startup = evaluate_native_present_gate(&ReadbackGateInputs {
                frames_presented: frames,
                startup_compiling_pipelines: true,
                compilation_indicator_active: true,
                ..active_inputs()
            });
            assert!(!startup.hold_readback_guard);
            assert_eq!(startup.status, NativePresentStatus::NativeStartup);
        }
    }

    #[test]
    fn gate_reports_fallback_reasons_when_presenter_absent_or_disabled() {
        let unsupported = evaluate_native_present_gate(&ReadbackGateInputs {
            has_native_presenter: false,
            fallback_reason: Some(NativePresentStatus::FallbackUnsupported),
            ..active_inputs()
        });
        assert!(!unsupported.show_native_surface);
        assert!(unsupported.hold_readback_guard);
        assert_eq!(unsupported.status, NativePresentStatus::FallbackUnsupported);

        let no_target = evaluate_native_present_gate(&ReadbackGateInputs {
            has_native_presenter: false,
            fallback_reason: None,
            ..active_inputs()
        });
        assert_eq!(
            no_target.status,
            NativePresentStatus::FallbackNoWindowTarget
        );

        let disabled = evaluate_native_present_gate(&ReadbackGateInputs {
            native_enabled_in_config: false,
            ..active_inputs()
        });
        assert!(!disabled.show_native_surface);
        assert!(disabled.hold_readback_guard);
        assert_eq!(
            disabled.status,
            NativePresentStatus::FallbackDisabledByConfig
        );
    }

    #[test]
    fn extent_sync_plan_handles_resize_steady_state_and_minimized() {
        // Initial attach with non-zero extent.
        let p0 = compute_surface_sync_plan(1280, 720, true, None, None);
        assert_eq!(p0.resize_extent, (1280, 720));
        assert!(p0.should_resize_presenter);
        assert!(p0.should_move_window);
        assert!(p0.show_window);
        assert!(p0.should_update_visibility);

        // Steady-state frame: no redundant resize/move/ShowWindow.
        let p1 = compute_surface_sync_plan(1280, 720, true, Some((1280, 720)), Some(true));
        assert!(!p1.should_resize_presenter);
        assert!(!p1.should_move_window);
        assert!(!p1.should_update_visibility);

        // Fullscreen resize to native 4K.
        let p2 = compute_surface_sync_plan(3840, 2160, true, Some((1280, 720)), Some(true));
        assert_eq!(p2.resize_extent, (3840, 2160));
        assert!(p2.should_resize_presenter);
        assert!(p2.should_move_window);
        assert!(!p2.should_update_visibility);

        // Minimized (0x0): hides window and sends single (0, 0) resize.
        let p3 = compute_surface_sync_plan(0, 0, true, Some((3840, 2160)), Some(true));
        assert_eq!(p3.resize_extent, (0, 0));
        assert!(p3.should_resize_presenter);
        assert!(!p3.should_move_window);
        assert!(!p3.show_window);
        assert!(p3.should_update_visibility);

        // Staying minimized sends no duplicate resize.
        let p4 = compute_surface_sync_plan(0, 0, true, Some((0, 0)), Some(false));
        assert!(!p4.should_resize_presenter);
        assert!(!p4.should_update_visibility);
    }

    #[test]
    fn present_mode_candidates_always_end_with_fifo() {
        assert_eq!(
            present_mode_candidates_for_cap(FrameCapMode::Fps60),
            &[PresentMode::Fifo]
        );
        assert_eq!(
            present_mode_candidates_for_cap(FrameCapMode::Fps120),
            &[PresentMode::Fifo]
        );
        assert_eq!(
            present_mode_candidates_for_cap(FrameCapMode::Uncapped),
            &[
                PresentMode::Mailbox,
                PresentMode::Immediate,
                PresentMode::Fifo,
            ]
        );
    }

    #[test]
    fn pending_screenshot_detects_new_frame_and_timeout() {
        let start = Instant::now();
        let pending = PendingScreenshot {
            baseline_frame_index: Some(4),
            started_at: start,
        };
        assert!(!pending.is_ready(None));
        assert!(!pending.is_ready(Some(4)));
        assert!(pending.is_ready(Some(5)));
        assert!(!pending.is_timed_out(start + Duration::from_millis(1999)));
        assert!(pending.is_timed_out(start + PendingScreenshot::TIMEOUT));
    }

    #[test]
    fn native_window_target_encodes_surface_target() {
        let t = NativeWindowTarget {
            hwnd: 0x1234,
            hinstance: 0x5678,
            initial_width: 1280,
            initial_height: 720,
        };
        assert_eq!(t.to_surface_target(), SurfaceTarget::win32(0x1234, 0x5678));
    }

    #[test]
    fn pending_surface_destroy_waits_for_teardown_done() {
        let done = Arc::new(AtomicBool::new(false));
        // On Windows we don't allocate a real HWND here — test the state machine via None.
        let mut entry = PendingSurfaceDestroy {
            surface: None,
            teardown_done: Arc::clone(&done),
        };
        assert!(!entry.poll_destroy());
        done.store(true, Ordering::Release);
        assert!(entry.poll_destroy());
    }

    #[test]
    fn gate_uses_zero_readback_active_gpu_overlay_for_all_overlays_when_ready() {
        assert_eq!(
            NativePresentStatus::ActiveGpuOverlay.label(),
            "Native Vulkan (GPU overlay)"
        );
        assert!(NativePresentStatus::ActiveGpuOverlay.is_native_active());

        // Shift+Tab, F3 HUD, corner toasts, and compilation pill (individually or combined)
        // all stay on zero-readback native present when the unified GPU compositor is ready.
        for (overlay_open, perf_hud_visible, toast_active, compilation_indicator_active) in [
            (true, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
            (false, false, false, true),
            (true, true, true, true),
        ] {
            let d = evaluate_native_present_gate(&ReadbackGateInputs {
                overlay_open,
                perf_hud_visible,
                toast_active,
                compilation_indicator_active,
                native_overlay_compositor_ready: true,
                ..active_inputs()
            });
            assert!(d.show_native_surface);
            assert!(!d.hold_readback_guard);
            assert_eq!(d.status, NativePresentStatus::ActiveGpuOverlay);
            assert!(d.status.is_native_active());
        }

        // No overlay active -> plain Active even when overlay compositor is ready.
        let clean = evaluate_native_present_gate(&ReadbackGateInputs {
            native_overlay_compositor_ready: true,
            ..active_inputs()
        });
        assert!(clean.show_native_surface);
        assert!(!clean.hold_readback_guard);
        assert_eq!(clean.status, NativePresentStatus::Active);

        // Precedence: screenshot_pending, CPU upscaler, and startup checks stay above the GPU
        // overlay bypass.
        let screenshot = evaluate_native_present_gate(&ReadbackGateInputs {
            screenshot_pending: true,
            overlay_open: true,
            perf_hud_visible: true,
            toast_active: true,
            compilation_indicator_active: true,
            native_overlay_compositor_ready: true,
            ..active_inputs()
        });
        assert!(screenshot.show_native_surface);
        assert!(screenshot.hold_readback_guard);
        assert_eq!(screenshot.status, NativePresentStatus::ReadbackScreenshot);

        let upscaler = evaluate_native_present_gate(&ReadbackGateInputs {
            session_uses_cpu_upscaler: true,
            overlay_open: true,
            perf_hud_visible: true,
            native_overlay_compositor_ready: true,
            ..active_inputs()
        });
        assert!(!upscaler.show_native_surface);
        assert!(upscaler.hold_readback_guard);
        assert_eq!(upscaler.status, NativePresentStatus::ReadbackUpscaler);

        let startup = evaluate_native_present_gate(&ReadbackGateInputs {
            frames_presented: 0,
            startup_compiling_pipelines: true,
            overlay_open: true,
            perf_hud_visible: true,
            toast_active: true,
            compilation_indicator_active: true,
            native_overlay_compositor_ready: true,
            ..active_inputs()
        });
        assert!(!startup.show_native_surface);
        assert!(!startup.hold_readback_guard);
        assert_eq!(startup.status, NativePresentStatus::NativeStartup);

        // Without the compositor the HUD, toast and pill are left out: the game stays native
        // and nothing is read back.
        for (perf_hud_visible, toast_active, compilation_indicator_active) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, true, true),
        ] {
            let d = evaluate_native_present_gate(&ReadbackGateInputs {
                perf_hud_visible,
                toast_active,
                compilation_indicator_active,
                native_overlay_compositor_ready: false,
                ..active_inputs()
            });
            assert!(d.show_native_surface);
            assert!(!d.hold_readback_guard);
            assert_eq!(d.status, NativePresentStatus::OverlaysUnavailable);
        }

        // The menu takes input, so it has to be visible: the window draws it instead.
        let menu = evaluate_native_present_gate(&ReadbackGateInputs {
            overlay_open: true,
            perf_hud_visible: true,
            native_overlay_compositor_ready: false,
            ..active_inputs()
        });
        assert!(!menu.show_native_surface);
        assert!(!menu.hold_readback_guard);
        assert_eq!(menu.status, NativePresentStatus::MenuWithoutGameFrame);

        // F12 still reads back with the menu open and no compositor.
        let menu_screenshot = evaluate_native_present_gate(&ReadbackGateInputs {
            overlay_open: true,
            screenshot_pending: true,
            native_overlay_compositor_ready: false,
            ..active_inputs()
        });
        assert!(!menu_screenshot.show_native_surface);
        assert!(menu_screenshot.hold_readback_guard);
        assert_eq!(
            menu_screenshot.status,
            NativePresentStatus::ReadbackScreenshot
        );
    }

    #[test]
    fn gate_does_not_hold_readback_guard_while_starting_with_native_surface_and_no_fallback() {
        let starting = ReadbackGateInputs {
            has_native_presenter: false,
            has_native_surface: true,
            runtime_is_starting: true,
            runtime_is_running_or_starting: true,
            frames_presented: 0,
            first_nonblack_seen: false,
            fallback_reason: None,
            ..active_inputs()
        };
        let d = evaluate_native_present_gate(&starting);
        assert!(!d.show_native_surface);
        assert!(!d.hold_readback_guard);
        assert_eq!(d.status, NativePresentStatus::NativeStartup);

        // A screenshot asked for while starting arms readback, or it would only time out.
        let screenshot = evaluate_native_present_gate(&ReadbackGateInputs {
            screenshot_pending: true,
            ..starting
        });
        assert!(!screenshot.show_native_surface);
        assert!(screenshot.hold_readback_guard);
        assert_eq!(screenshot.status, NativePresentStatus::ReadbackScreenshot);

        // Once a fallback reason is recorded during startup, arm readback immediately.
        let failed = evaluate_native_present_gate(&ReadbackGateInputs {
            fallback_reason: Some(NativePresentStatus::FallbackCreateFailed),
            ..starting
        });
        assert!(!failed.show_native_surface);
        assert!(failed.hold_readback_guard);
        assert_eq!(failed.status, NativePresentStatus::FallbackCreateFailed);

        // Without a native surface, readback is still held during startup.
        let no_surface = evaluate_native_present_gate(&ReadbackGateInputs {
            has_native_surface: false,
            ..starting
        });
        assert!(!no_surface.show_native_surface);
        assert!(no_surface.hold_readback_guard);
        assert_eq!(
            no_surface.status,
            NativePresentStatus::FallbackNoWindowTarget
        );

        // Config opt-out, first-nonblack capture, and CPU upscaler still arm readback.
        let disabled = evaluate_native_present_gate(&ReadbackGateInputs {
            native_enabled_in_config: false,
            ..starting
        });
        assert!(!disabled.show_native_surface);
        assert!(disabled.hold_readback_guard);
        assert_eq!(
            disabled.status,
            NativePresentStatus::FallbackDisabledByConfig
        );

        let capture = evaluate_native_present_gate(&ReadbackGateInputs {
            capture_first_nonblack: true,
            ..starting
        });
        assert!(!capture.show_native_surface);
        assert!(capture.hold_readback_guard);
        assert_eq!(capture.status, NativePresentStatus::ReadbackStartup);

        let upscaler = evaluate_native_present_gate(&ReadbackGateInputs {
            session_uses_cpu_upscaler: true,
            ..starting
        });
        assert!(!upscaler.show_native_surface);
        assert!(upscaler.hold_readback_guard);
        assert_eq!(upscaler.status, NativePresentStatus::ReadbackUpscaler);

        // Once no longer starting, a still-absent presenter falls back to readback.
        let running_without_presenter = evaluate_native_present_gate(&ReadbackGateInputs {
            runtime_is_starting: false,
            ..starting
        });
        assert!(!running_without_presenter.show_native_surface);
        assert!(running_without_presenter.hold_readback_guard);
        assert_eq!(
            running_without_presenter.status,
            NativePresentStatus::FallbackNoWindowTarget
        );
    }
}
