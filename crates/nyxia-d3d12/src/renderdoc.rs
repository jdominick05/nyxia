//! Opt-in RenderDoc in-application API (`RENDERDOC_API_1_1_2`) frame-capture hook.
//!
//! Headless `--boot-probe` sessions present through an offscreen [`FrameSink`] without a
//! `VkSwapchainKHR` / `vkQueuePresentKHR` boundary, so RenderDoc cannot automatically detect
//! frame boundaries. In `--launch` mode both the `eframe`/OpenGL UI context and the Gantry
//! Vulkan context coexist in one process, so the host app registers the active `(VkInstance, HWND)`
//! pair via [`register_renderdoc_vulkan_target`]. When enabled via environment variables and
//! injected with `renderdoc.dll`, this hook derives `RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE`
//! (`*((void **)inst)`), calls `SetActiveWindow(device, hwnd)` when both pointers are non-null,
//! and brackets a single complete frame between present boundaries (both
//! `CommandQueueState::present_resource` and DXGI `swap_chain_present`, with `Present1`
//! delegating to `Present`): it drains prior GPU work and calls
//! `StartFrameCapture(device, hwnd)` at the end of present `n - 1`, then drains the captured
//! frame and calls `EndFrameCapture(device, hwnd)` at the end of present `n` with the identical
//! latched target pair (falling back to `(NULL, NULL)` when unregistered).
//!
//! Notes:
//! - This module adds zero crate dependencies and never calls `LoadLibrary`: on Windows it
//!   probes only an already-injected `renderdoc.dll` via `GetModuleHandleA` + `GetProcAddress`,
//!   so it stays fail-closed/inert unless RenderDoc is injected or preloaded (for example via
//!   `renderdoccmd capture`).
//! - `NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE=<path>` enables deterministic on-demand single-frame
//!   capture via a sentinel file polled only while `Idle` and only when configured (standalone or
//!   alongside frame/draw thresholds).
//! - `NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE` calls [`FrameSink::request_exit`] (stop presenting,
//!   and a `--launch` window closes and exits), which is a no-op on the no-sink branch of
//!   `CommandQueueState::present_resource`.
//! - Completion logs emit at most the sanitized capture file basename (`file=<basename>`),
//!   never a full host directory path or sentinel file path.
//! - On non-Windows targets, or when no trigger env var is set, this hook is a zero-cost
//!   no-op.

use std::ffi::{c_char, c_int, c_void};
use std::io::Write as _;
use std::mem::size_of;
use std::sync::{Mutex, OnceLock};

use gantry_host_api::HostGpu;

use crate::dxgi::FrameSink;

/// RenderDoc API version identifier `eRENDERDOC_API_Version_1_1_2`.
pub(crate) const RENDERDOC_API_VERSION_1_1_2: c_int = 10102;

/// Number of function-pointer slots in `RENDERDOC_API_1_1_2`.
const RENDERDOC_API_1_1_2_SLOT_COUNT: usize = 23;

/// Upper bound on buffer allocation for `GetCapture` path retrieval.
const MAX_CAPTURE_PATH_BYTES: usize = 4096;

/// Exact C ABI layout of `RENDERDOC_API_1_1_2` from `renderdoc_app.h` (23 function pointers).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RenderDocApi112 {
    /// Slot 0: `GetAPIVersion(int *major, int *minor, int *patch)`.
    pub get_api_version: Option<unsafe extern "C" fn(*mut c_int, *mut c_int, *mut c_int)>,
    /// Slot 1: `SetCaptureOptionU32(RENDERDOC_CaptureOption opt, uint32_t val)`.
    pub set_capture_option_u32: Option<unsafe extern "C" fn(u32, u32) -> c_int>,
    /// Slot 2: `SetCaptureOptionF32(RENDERDOC_CaptureOption opt, float val)`.
    pub set_capture_option_f32: Option<unsafe extern "C" fn(u32, f32) -> c_int>,
    /// Slot 3: `GetCaptureOptionU32(RENDERDOC_CaptureOption opt)`.
    pub get_capture_option_u32: Option<unsafe extern "C" fn(u32) -> u32>,
    /// Slot 4: `GetCaptureOptionF32(RENDERDOC_CaptureOption opt)`.
    pub get_capture_option_f32: Option<unsafe extern "C" fn(u32) -> f32>,
    /// Slot 5: `SetFocusToggleKeys(RENDERDOC_InputButton *keys, int num)`.
    pub set_focus_toggle_keys: Option<unsafe extern "C" fn(*mut c_int, c_int)>,
    /// Slot 6: `SetCaptureKeys(RENDERDOC_InputButton *keys, int num)`.
    pub set_capture_keys: Option<unsafe extern "C" fn(*mut c_int, c_int)>,
    /// Slot 7: `GetOverlayBits()`.
    pub get_overlay_bits: Option<unsafe extern "C" fn() -> u32>,
    /// Slot 8: `MaskOverlayBits(uint32_t And, uint32_t Or)`.
    pub mask_overlay_bits: Option<unsafe extern "C" fn(u32, u32)>,
    /// Slot 9: `RemoveHooks()`.
    pub remove_hooks: Option<unsafe extern "C" fn()>,
    /// Slot 10: `UnloadCrashHandler()`.
    pub unload_crash_handler: Option<unsafe extern "C" fn()>,
    /// Slot 11: `SetCaptureFilePathTemplate(const char *pathtemplate)`.
    pub set_capture_file_path_template: Option<unsafe extern "C" fn(*const c_char)>,
    /// Slot 12: `GetCaptureFilePathTemplate()`.
    pub get_capture_file_path_template: Option<unsafe extern "C" fn() -> *const c_char>,
    /// Slot 13: `GetNumCaptures()`.
    pub get_num_captures: Option<unsafe extern "C" fn() -> u32>,
    /// Slot 14: `GetCapture(uint32_t idx, char *filename, uint32_t *pathlength, uint64_t *timestamp)`.
    pub get_capture: Option<unsafe extern "C" fn(u32, *mut c_char, *mut u32, *mut u64) -> u32>,
    /// Slot 15: `TriggerCapture()`.
    pub trigger_capture: Option<unsafe extern "C" fn()>,
    /// Slot 16: `IsTargetControlConnected()`.
    pub is_target_control_connected: Option<unsafe extern "C" fn() -> u32>,
    /// Slot 17: `LaunchReplayUI(uint32_t connectTargetControl, const char *cmdline)`.
    pub launch_replay_ui: Option<unsafe extern "C" fn(u32, *const c_char) -> u32>,
    /// Slot 18: `SetActiveWindow(RENDERDOC_DevicePointer device, RENDERDOC_WindowHandle wndHandle)`.
    pub set_active_window: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    /// Slot 19: `StartFrameCapture(RENDERDOC_DevicePointer device, RENDERDOC_WindowHandle wndHandle)`.
    pub start_frame_capture: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    /// Slot 20: `IsFrameCapturing()`.
    pub is_frame_capturing: Option<unsafe extern "C" fn() -> u32>,
    /// Slot 21: `EndFrameCapture(RENDERDOC_DevicePointer device, RENDERDOC_WindowHandle wndHandle)`.
    pub end_frame_capture: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32>,
    /// Slot 22: `TriggerMultiFrameCapture(uint32_t numFrames)`.
    pub trigger_multi_frame_capture: Option<unsafe extern "C" fn(u32)>,
}

const _: () = {
    assert!(size_of::<RenderDocApi112>() == RENDERDOC_API_1_1_2_SLOT_COUNT * size_of::<usize>());
};

/// Parsed environment configuration controlling opt-in RenderDoc frame capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RenderDocCaptureConfig {
    /// Whether numeric frame/draw thresholds (`AFTER_DRAWS` or `CAPTURE_FRAME`) are configured.
    pub(crate) has_threshold_trigger: bool,
    /// Minimum cumulative accepted draw count required before arming capture.
    pub(crate) min_total_draws: u64,
    /// Minimum presented frame index required before arming capture.
    pub(crate) min_frame_index: u64,
    /// Minimum accepted draws observed in the preceding frame before arming capture.
    pub(crate) min_frame_draws: u64,
    /// Optional sentinel file path polled while `Idle` to trigger a single-frame capture.
    pub(crate) trigger_file: Option<String>,
    /// Optional capture file path template forwarded to `SetCaptureFilePathTemplate`.
    pub(crate) capture_path_template: Option<String>,
    /// Whether to call [`FrameSink::request_exit`] after a successful capture ends.
    pub(crate) exit_after_capture: bool,
}

/// Parse RenderDoc capture configuration from an environment lookup closure.
///
/// Returns `None` unless at least one of `NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS`,
/// `NYXIA_RENDERDOC_CAPTURE_FRAME`, or `NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE` is configured.
pub(crate) fn parse_capture_config(
    get_env: impl Fn(&str) -> Option<String>,
) -> Option<RenderDocCaptureConfig> {
    let after_draws =
        get_env("NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS").and_then(|v| v.trim().parse::<u64>().ok());
    let after_frame =
        get_env("NYXIA_RENDERDOC_CAPTURE_FRAME").and_then(|v| v.trim().parse::<u64>().ok());
    let trigger_file = get_env("NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && !v.contains('\0'));

    let has_threshold_trigger = after_draws.is_some() || after_frame.is_some();
    if !has_threshold_trigger && trigger_file.is_none() {
        return None;
    }

    let min_frame_draws = get_env("NYXIA_RENDERDOC_CAPTURE_MIN_FRAME_DRAWS")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let capture_path_template = get_env("NYXIA_RENDERDOC_CAPTURE_PATH")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && !v.contains('\0'));
    let exit_after_capture = get_env("NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE").is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    });

    Some(RenderDocCaptureConfig {
        has_threshold_trigger,
        min_total_draws: after_draws.unwrap_or(0),
        min_frame_index: after_frame.unwrap_or(0),
        min_frame_draws,
        trigger_file,
        capture_path_template,
        exit_after_capture,
    })
}

/// Raw `(RENDERDOC_DevicePointer, RENDERDOC_WindowHandle)` pair stored without raw pointers so
/// [`CaptureStateMachine`] remains `Send + Sync`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CaptureTarget {
    device: usize,
    hwnd: usize,
}

impl CaptureTarget {
    #[cfg(test)]
    const NULL: Self = Self { device: 0, hwnd: 0 };

    fn from_ptrs(device: *mut c_void, hwnd: *mut c_void) -> Self {
        Self {
            device: device as usize,
            hwnd: hwnd as usize,
        }
    }

    fn into_ptrs(self) -> (*mut c_void, *mut c_void) {
        (self.device as *mut c_void, self.hwnd as *mut c_void)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RegisteredVulkanTarget {
    generation: u64,
    raw_vk_instance: u64,
    native_window_handle: usize,
}

static VULKAN_TARGET: Mutex<RegisteredVulkanTarget> = Mutex::new(RegisteredVulkanTarget {
    generation: 0,
    raw_vk_instance: 0,
    native_window_handle: 0,
});
static CAPTURE_OP_LOCK: Mutex<()> = Mutex::new(());

/// Derive RenderDoc's `RENDERDOC_DevicePointer` from a raw `VkInstance` handle.
///
/// Implements `RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE(inst)` (`*((void **)inst)`),
/// returning `std::ptr::null_mut()` when `raw_vk_instance == 0` or cannot represent a host pointer.
///
/// # Safety
/// When non-zero, `raw_vk_instance` must be a valid live `VkInstance` handle pointing to a
/// readable Vulkan dispatch-table pointer.
pub(crate) unsafe fn device_pointer_from_vk_instance(raw_vk_instance: u64) -> *mut c_void {
    if raw_vk_instance == 0 {
        return std::ptr::null_mut();
    }
    let Ok(addr) = usize::try_from(raw_vk_instance) else {
        return std::ptr::null_mut();
    };
    let ptr = addr as *const *mut c_void;
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees non-zero `raw_vk_instance` points to a valid dispatch table slot.
    unsafe { std::ptr::read_unaligned(ptr) }
}

#[inline]
fn window_pointer_from_handle(native_window_handle: usize) -> *mut c_void {
    if native_window_handle == 0 {
        std::ptr::null_mut()
    } else {
        native_window_handle as *mut c_void
    }
}

/// Invoke `SetActiveWindow(device, hwnd)` strictly when both pointers are non-null.
fn maybe_set_active_window(
    device: *mut c_void,
    hwnd: *mut c_void,
    set_active_window: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
) -> bool {
    if device.is_null() || hwnd.is_null() {
        return false;
    }
    let Some(func) = set_active_window else {
        return false;
    };
    // SAFETY: Both `device` and `hwnd` are non-null and belong to the registered active target.
    unsafe { func(device, hwnd) };
    true
}

fn current_capture_target() -> CaptureTarget {
    let slot = VULKAN_TARGET.lock().unwrap_or_else(|p| p.into_inner());
    // SAFETY: Registered non-zero `raw_vk_instance` is cleared under `CAPTURE_OP_LOCK` before
    // `VkHost` drops, so while `CAPTURE_OP_LOCK` is held here the `VkInstance` remains live.
    let device = unsafe { device_pointer_from_vk_instance(slot.raw_vk_instance) };
    let hwnd = window_pointer_from_handle(slot.native_window_handle);
    CaptureTarget::from_ptrs(device, hwnd)
}

/// RAII guard that clears the registered RenderDoc Vulkan target on drop unless superseded by a
/// newer registration.
///
/// Must be dropped strictly before the associated `VkHost` / `VkInstance` is destroyed.
pub struct RenderDocVulkanTargetGuard {
    generation: u64,
    active: bool,
}

impl RenderDocVulkanTargetGuard {
    /// Clear the registered target immediately if this guard still owns the active registration.
    pub fn clear_now(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let _op_guard = CAPTURE_OP_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut slot = VULKAN_TARGET.lock().unwrap_or_else(|p| p.into_inner());
        if slot.generation == self.generation {
            slot.raw_vk_instance = 0;
            slot.native_window_handle = 0;
        }
    }
}

impl Drop for RenderDocVulkanTargetGuard {
    fn drop(&mut self) {
        self.clear_now();
    }
}

/// Register the active Gantry `VkInstance` handle and optional native window handle (`HWND`) for
/// RenderDoc frame targeting.
///
/// When a RenderDoc trigger env var is configured and `renderdoc.dll` is attached, and both the
/// derived device pointer and window handle are non-null, calls `SetActiveWindow(device, hwnd)`.
///
/// Returns a [`RenderDocVulkanTargetGuard`] that must be dropped before `VkHost` drops.
pub fn register_renderdoc_vulkan_target(
    raw_vk_instance: u64,
    native_window_handle: usize,
) -> RenderDocVulkanTargetGuard {
    let (generation, device, hwnd) = {
        let mut slot = VULKAN_TARGET.lock().unwrap_or_else(|p| p.into_inner());
        let next_gen = slot.generation.wrapping_add(1).max(1);
        slot.generation = next_gen;
        slot.raw_vk_instance = raw_vk_instance;
        slot.native_window_handle = native_window_handle;
        // SAFETY: Caller supplies a live `VkInstance` handle for the duration of the guard.
        let device = unsafe { device_pointer_from_vk_instance(raw_vk_instance) };
        let hwnd = window_pointer_from_handle(native_window_handle);
        (next_gen, device, hwnd)
    };

    if !device.is_null()
        && !hwnd.is_null()
        && let Some(config) = capture_config()
        && let Some(api) = renderdoc_api(config)
    {
        let _ = maybe_set_active_window(device, hwnd, api.set_active_window);
    }

    RenderDocVulkanTargetGuard {
        generation,
        active: true,
    }
}

/// Unconditionally clear the currently registered RenderDoc Vulkan target.
///
/// Synchronizes with in-flight `StartFrameCapture` / `EndFrameCapture` calls via the capture
/// operation lock so callers can safely destroy `VkHost` after this returns.
pub fn clear_renderdoc_vulkan_target() {
    let _op_guard = CAPTURE_OP_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut slot = VULKAN_TARGET.lock().unwrap_or_else(|p| p.into_inner());
    slot.raw_vk_instance = 0;
    slot.native_window_handle = 0;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapturePhase {
    Idle,
    Capturing {
        start_frame: u64,
        start_draws: u64,
        target: CaptureTarget,
    },
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureAction {
    None,
    Start {
        frame_index: u64,
        total_draws: u64,
        prev_frame_draws: u64,
        target: CaptureTarget,
    },
    End {
        frame_index: u64,
        start_frame: u64,
        draws_in_frame: u64,
        target: CaptureTarget,
    },
}

/// Pure single-frame capture state machine (`Idle -> Capturing -> Done`).
#[derive(Clone, Copy, Debug)]
struct CaptureStateMachine {
    phase: CapturePhase,
    last_total_draws: Option<u64>,
}

impl CaptureStateMachine {
    const fn new() -> Self {
        Self {
            phase: CapturePhase::Idle,
            last_total_draws: None,
        }
    }

    fn step(
        &mut self,
        frame_index: u64,
        total_draws: u64,
        config: &RenderDocCaptureConfig,
        target: CaptureTarget,
        poll_trigger_file: impl FnOnce() -> bool,
    ) -> CaptureAction {
        let prev_total = self.last_total_draws;
        let frame_draws = prev_total.map_or(0, |prev| total_draws.saturating_sub(prev));
        self.last_total_draws = Some(total_draws);

        match self.phase {
            CapturePhase::Idle => {
                // When gating on per-frame draws, require at least one prior observation so
                // attaching mid-run with accumulated draws cannot cause a first-call spike.
                let frame_draws_ok = config.min_frame_draws == 0
                    || (prev_total.is_some() && frame_draws >= config.min_frame_draws);
                let threshold_ready = config.has_threshold_trigger
                    && frame_index >= config.min_frame_index
                    && total_draws >= config.min_total_draws
                    && frame_draws_ok;
                // Only touch the filesystem when configured, in Idle, and not already armed.
                let sentinel_ready =
                    !threshold_ready && config.trigger_file.is_some() && poll_trigger_file();
                if threshold_ready || sentinel_ready {
                    self.phase = CapturePhase::Capturing {
                        start_frame: frame_index.saturating_add(1),
                        start_draws: total_draws,
                        target,
                    };
                    CaptureAction::Start {
                        frame_index,
                        total_draws,
                        prev_frame_draws: frame_draws,
                        target,
                    }
                } else {
                    CaptureAction::None
                }
            }
            CapturePhase::Capturing {
                start_frame,
                start_draws,
                target: latched_target,
            } => {
                self.phase = CapturePhase::Done;
                CaptureAction::End {
                    frame_index,
                    start_frame,
                    draws_in_frame: total_draws.saturating_sub(start_draws),
                    target: latched_target,
                }
            }
            CapturePhase::Done => CaptureAction::None,
        }
    }
}

fn consume_trigger_file(path: &str) -> bool {
    let p = std::path::Path::new(path);
    if !p.exists() {
        return false;
    }
    let _ = std::fs::remove_file(p);
    true
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct EndCaptureResult {
    ok: bool,
    num_captures: u32,
    path: Option<String>,
}

fn sanitize_capture_filename(raw: &str) -> String {
    let basename = raw
        .trim()
        .rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or("");
    let sanitized: String = basename
        .chars()
        .map(|c| {
            if c.is_control() || c.is_whitespace() {
                '_'
            } else {
                c
            }
        })
        .collect();
    if sanitized.is_empty() {
        "<empty>".to_string()
    } else {
        sanitized
    }
}

fn emit_renderdoc_line(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

#[allow(clippy::too_many_arguments)]
fn drive_frame_present(
    state: &Mutex<CaptureStateMachine>,
    op_lock: &Mutex<()>,
    config: &RenderDocCaptureConfig,
    frame_index: u64,
    total_draws: u64,
    target: CaptureTarget,
    poll_trigger_file: impl FnOnce() -> bool,
    wait_idle: impl FnOnce(),
    start_capture: impl FnOnce(CaptureTarget),
    end_capture: impl FnOnce(CaptureTarget) -> EndCaptureResult,
    request_exit: impl FnOnce(),
    emit: impl FnOnce(String),
) {
    // Serialize state transitions together with Start/End FFI calls so concurrent presents
    // cannot observe `End` acquiring the lock ahead of `Start`.
    let op_guard = op_lock.lock().unwrap_or_else(|p| p.into_inner());
    let action = {
        let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
        guard.step(frame_index, total_draws, config, target, poll_trigger_file)
    };
    match action {
        CaptureAction::None => {}
        CaptureAction::Start {
            frame_index,
            total_draws,
            prev_frame_draws,
            target,
        } => {
            wait_idle();
            start_capture(target);
            drop(op_guard);
            emit(format!(
                "[nyxia-d3d12] renderdoc_capture action=start frame_index={frame_index} total_draws={total_draws} prev_frame_draws={prev_frame_draws} targeted={} has_hwnd={}",
                target.device != 0,
                target.hwnd != 0,
            ));
        }
        CaptureAction::End {
            frame_index,
            start_frame,
            draws_in_frame,
            target,
        } => {
            wait_idle();
            let result = end_capture(target);
            drop(op_guard);
            let file_display = result.path.as_deref().unwrap_or("<none>");
            emit(format!(
                "[nyxia-d3d12] renderdoc_capture action=end ok={} start_frame={start_frame} frame_index={frame_index} draws_in_frame={draws_in_frame} num_captures={} file={file_display}",
                result.ok, result.num_captures
            ));
            if result.ok && config.exit_after_capture {
                request_exit();
            }
        }
    }
}

fn capture_config() -> Option<&'static RenderDocCaptureConfig> {
    static CONFIG: OnceLock<Option<RenderDocCaptureConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| parse_capture_config(|key| std::env::var(key).ok()))
        .as_ref()
}

#[inline]
pub(crate) fn is_capture_configured() -> bool {
    capture_config().is_some()
}

#[cfg(windows)]
fn load_injected_renderdoc_api(config: &RenderDocCaptureConfig) -> Option<RenderDocApi112> {
    use std::ffi::CString;
    use std::mem::align_of;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleA(lp_module_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    type RenderDocGetApiFn = unsafe extern "C" fn(c_int, *mut *mut c_void) -> c_int;

    // Never call `LoadLibrary`: attach only if RenderDoc has already injected `renderdoc.dll`.
    // SAFETY: `c"renderdoc.dll"` is a static NUL-terminated ASCII string.
    let module = unsafe { GetModuleHandleA(c"renderdoc.dll".as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: `module` is a live module handle returned by `GetModuleHandleA`, and
    // `c"RENDERDOC_GetAPI"` is a static NUL-terminated ASCII export name.
    let proc = unsafe { GetProcAddress(module, c"RENDERDOC_GetAPI".as_ptr()) };
    if proc.is_null() {
        return None;
    }
    // SAFETY: `RENDERDOC_GetAPI` has the canonical C signature defined in `renderdoc_app.h`.
    let get_api: RenderDocGetApiFn = unsafe { std::mem::transmute(proc) };
    let mut api_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `api_ptr` is a valid aligned out-pointer for `RENDERDOC_GetAPI`.
    let status = unsafe { get_api(RENDERDOC_API_VERSION_1_1_2, &mut api_ptr) };
    if status != 1 || api_ptr.is_null() || (api_ptr as usize) % align_of::<RenderDocApi112>() != 0 {
        return None;
    }
    // SAFETY: `RENDERDOC_GetAPI(10102, ...)` succeeded and returned an aligned pointer to a
    // static immutable `RENDERDOC_API_1_1_2` table matching `RenderDocApi112`.
    let api = unsafe { std::ptr::read(api_ptr.cast::<RenderDocApi112>()) };

    if let Some(unload_crash_handler) = api.unload_crash_handler {
        // SAFETY: `unload_crash_handler` takes no arguments and is safe to call before guest code.
        unsafe { unload_crash_handler() };
    }
    if let (Some(template), Some(set_template)) = (
        config.capture_path_template.as_deref(),
        api.set_capture_file_path_template,
    ) && let Ok(c_template) = CString::new(template)
    {
        // SAFETY: `c_template` is a valid NUL-terminated C string for the duration of the call.
        unsafe { set_template(c_template.as_ptr()) };
    }
    Some(api)
}

#[cfg(not(windows))]
fn load_injected_renderdoc_api(_config: &RenderDocCaptureConfig) -> Option<RenderDocApi112> {
    None
}

fn renderdoc_api(config: &RenderDocCaptureConfig) -> Option<RenderDocApi112> {
    static API: OnceLock<Option<RenderDocApi112>> = OnceLock::new();
    *API.get_or_init(|| {
        let api = load_injected_renderdoc_api(config);
        emit_renderdoc_line(&format!(
            "[nyxia-d3d12] renderdoc_capture action=init attached={} min_frame={} min_draws={} min_frame_draws={} trigger_file={}",
            api.is_some(),
            config.min_frame_index,
            config.min_total_draws,
            config.min_frame_draws,
            config.trigger_file.is_some(),
        ));
        api
    })
}

fn query_latest_capture_path(api: &RenderDocApi112, num_captures: u32) -> Option<String> {
    if num_captures == 0 {
        return None;
    }
    let get_capture = api.get_capture?;
    let idx = num_captures - 1;
    let mut path_len: u32 = 0;
    // SAFETY: Two-step `GetCapture` length query with NULL filename buffer and valid `path_len`.
    let ok = unsafe {
        get_capture(
            idx,
            std::ptr::null_mut(),
            &mut path_len,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 || path_len == 0 || (path_len as usize) > MAX_CAPTURE_PATH_BYTES {
        return None;
    }
    let mut buf = vec![0u8; path_len as usize];
    let mut written_len = path_len;
    // SAFETY: `buf` is allocated with exactly the `path_len` bytes reported by step 1.
    let ok = unsafe {
        get_capture(
            idx,
            buf.as_mut_ptr().cast::<c_char>(),
            &mut written_len,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    if let Some(last) = buf.last_mut() {
        *last = 0;
    }
    let end = buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(buf.len())
        .min((written_len as usize).min(buf.len()));
    let text = String::from_utf8_lossy(&buf[..end]);
    Some(sanitize_capture_filename(&text))
}

/// Initialize the opt-in RenderDoc in-application capture hook.
///
/// Call this before launching guest code (and before `eframe`/OpenGL init in GUI/`--launch` mode)
/// so RenderDoc's crash handler is unloaded early if `renderdoc.dll` was injected into the
/// process. When no trigger env var (`NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS`,
/// `NYXIA_RENDERDOC_CAPTURE_FRAME`, or `NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE`) is set, this
/// returns immediately without probing Win32 or logging.
pub fn init_renderdoc_capture_hook() {
    let Some(config) = capture_config() else {
        return;
    };
    let _ = renderdoc_api(config);
}

/// Shared present-boundary hook invoked from both `CommandQueueState::present_resource` and
/// DXGI `swap_chain_present` (`Present1` delegates to `Present`).
///
/// Immediately returns without reading GPU milestone counters when neither trigger env var is
/// configured.
#[inline]
pub(crate) fn notify_frame_presented(
    host: &dyn HostGpu,
    frame_index: u64,
    sink: Option<&FrameSink>,
) {
    if is_capture_configured() {
        on_frame_presented(
            host,
            frame_index,
            crate::trace::snapshot_gpu_execution_milestones().draw_calls,
            sink,
        );
    }
}

/// Advance the single-frame RenderDoc capture state machine on frame presentation.
pub(crate) fn on_frame_presented(
    host: &dyn HostGpu,
    frame_index: u64,
    total_draws: u64,
    sink: Option<&FrameSink>,
) {
    let Some(config) = capture_config() else {
        return;
    };
    let Some(api) = renderdoc_api(config) else {
        return;
    };
    static STATE: Mutex<CaptureStateMachine> = Mutex::new(CaptureStateMachine::new());

    drive_frame_present(
        &STATE,
        &CAPTURE_OP_LOCK,
        config,
        frame_index,
        total_draws,
        current_capture_target(),
        || {
            config
                .trigger_file
                .as_deref()
                .is_some_and(consume_trigger_file)
        },
        || {
            let _ = host.wait_idle();
        },
        |target| {
            if let Some(start) = api.start_frame_capture {
                let (device, hwnd) = target.into_ptrs();
                // SAFETY: `device` is either `NULL` (wildcard fallback when unregistered) or
                // derived via `RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE` from the registered live
                // `VkInstance`; `hwnd` is either `NULL` or the associated native child `HWND`.
                unsafe { start(device, hwnd) };
            }
        },
        |target| {
            let (device, hwnd) = target.into_ptrs();
            let ok = api.end_frame_capture.is_some_and(|end| {
                // SAFETY: Matches the exact latched `(device, hwnd)` pair passed to
                // `start_frame_capture`.
                unsafe { end(device, hwnd) != 0 }
            });
            let num_captures = api.get_num_captures.map_or(0, |get_num| {
                // SAFETY: `get_num_captures` takes no arguments.
                unsafe { get_num() }
            });
            let path = if ok {
                query_latest_capture_path(&api, num_captures)
            } else {
                None
            };
            EndCaptureResult {
                ok,
                num_captures,
                path,
            }
        },
        || {
            if let Some(s) = sink {
                s.request_exit();
            }
        },
        |line| emit_renderdoc_line(&line),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    fn env_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&'a str, &'a str> = pairs.iter().copied().collect();
        move |key| map.get(key).map(|v| (*v).to_string())
    }

    #[test]
    fn renderdoc_api_112_struct_size_matches_header() {
        assert_eq!(size_of::<RenderDocApi112>(), 23 * size_of::<usize>());
        assert_eq!(RENDERDOC_API_VERSION_1_1_2, 10102);
    }

    #[test]
    fn parse_capture_config_requires_trigger_and_parses_options() {
        assert_eq!(parse_capture_config(env_from(&[])), None);
        assert_eq!(
            parse_capture_config(env_from(&[
                ("NYXIA_RENDERDOC_CAPTURE_MIN_FRAME_DRAWS", "10"),
                ("NYXIA_RENDERDOC_CAPTURE_PATH", "synthetic/frame"),
                ("NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE", "1"),
            ])),
            None
        );
        assert_eq!(
            parse_capture_config(env_from(&[
                ("NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS", "not-a-number"),
                ("NYXIA_RENDERDOC_CAPTURE_FRAME", ""),
                ("NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE", "   "),
            ])),
            None
        );
        assert_eq!(
            parse_capture_config(env_from(&[(
                "NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE",
                "bad\0trigger"
            )])),
            None
        );

        let by_draws = parse_capture_config(env_from(&[
            ("NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS", " 120 "),
            ("NYXIA_RENDERDOC_CAPTURE_MIN_FRAME_DRAWS", "5"),
            ("NYXIA_RENDERDOC_CAPTURE_PATH", "  synthetic/out_cap  "),
            ("NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE", "TrUe"),
        ]))
        .expect("draws trigger should enable config");
        assert_eq!(
            by_draws,
            RenderDocCaptureConfig {
                has_threshold_trigger: true,
                min_total_draws: 120,
                min_frame_index: 0,
                min_frame_draws: 5,
                trigger_file: None,
                capture_path_template: Some("synthetic/out_cap".to_string()),
                exit_after_capture: true,
            }
        );

        let by_frame = parse_capture_config(env_from(&[
            ("NYXIA_RENDERDOC_CAPTURE_FRAME", "4"),
            ("NYXIA_RENDERDOC_CAPTURE_PATH", "bad\0path"),
            ("NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE", "0"),
        ]))
        .expect("frame trigger should enable config");
        assert_eq!(
            by_frame,
            RenderDocCaptureConfig {
                has_threshold_trigger: true,
                min_total_draws: 0,
                min_frame_index: 4,
                min_frame_draws: 0,
                trigger_file: None,
                capture_path_template: None,
                exit_after_capture: false,
            }
        );

        let blank_path = parse_capture_config(env_from(&[
            ("NYXIA_RENDERDOC_CAPTURE_FRAME", "1"),
            ("NYXIA_RENDERDOC_CAPTURE_PATH", "   "),
            ("NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE", "1"),
        ]))
        .expect("frame trigger with blank path should enable config");
        assert_eq!(blank_path.capture_path_template, None);
        assert!(blank_path.exit_after_capture);

        let by_sentinel_only = parse_capture_config(env_from(&[
            (
                "NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE",
                "  synthetic/cap.trigger  ",
            ),
            ("NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE", "1"),
        ]))
        .expect("sentinel trigger alone should enable config");
        assert_eq!(
            by_sentinel_only,
            RenderDocCaptureConfig {
                has_threshold_trigger: false,
                min_total_draws: 0,
                min_frame_index: 0,
                min_frame_draws: 0,
                trigger_file: Some("synthetic/cap.trigger".to_string()),
                capture_path_template: None,
                exit_after_capture: true,
            }
        );

        let combined = parse_capture_config(env_from(&[
            ("NYXIA_RENDERDOC_CAPTURE_FRAME", "12"),
            (
                "NYXIA_RENDERDOC_CAPTURE_TRIGGER_FILE",
                "synthetic/now.trigger",
            ),
        ]))
        .expect("combined threshold + sentinel should enable config");
        assert!(combined.has_threshold_trigger);
        assert_eq!(combined.min_frame_index, 12);
        assert_eq!(
            combined.trigger_file.as_deref(),
            Some("synthetic/now.trigger")
        );
    }

    #[test]
    fn device_pointer_from_vk_instance_reads_dispatch_table_and_handles_null() {
        // Null handle returns NULL.
        assert!(unsafe { device_pointer_from_vk_instance(0) }.is_null());

        // Non-null fake VkInstance pointing to a NULL dispatch slot returns NULL.
        let null_slot: *mut c_void = std::ptr::null_mut();
        let fake_null_inst = (&null_slot as *const *mut c_void) as u64;
        assert!(unsafe { device_pointer_from_vk_instance(fake_null_inst) }.is_null());

        // Non-null fake VkInstance pointing to a synthetic dispatch table pointer returns that pointer.
        let mut fake_table = 0x1234_5678usize;
        let expected_dispatch = (&mut fake_table as *mut usize).cast::<c_void>();
        let instance_storage: [*mut c_void; 1] = [expected_dispatch];
        let fake_inst = instance_storage.as_ptr() as u64;
        assert_eq!(
            unsafe { device_pointer_from_vk_instance(fake_inst) },
            expected_dispatch
        );
    }

    #[test]
    fn set_active_window_requires_both_device_and_hwnd_non_null() {
        static CALLS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        unsafe extern "C" fn record_active_window(device: *mut c_void, hwnd: *mut c_void) {
            CALLS
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((device as usize, hwnd as usize));
        }

        CALLS.lock().unwrap_or_else(|p| p.into_inner()).clear();
        let dev = 0x1111usize as *mut c_void;
        let hwnd = 0x2222usize as *mut c_void;

        assert!(!maybe_set_active_window(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            Some(record_active_window),
        ));
        assert!(!maybe_set_active_window(
            dev,
            std::ptr::null_mut(),
            Some(record_active_window),
        ));
        assert!(!maybe_set_active_window(
            std::ptr::null_mut(),
            hwnd,
            Some(record_active_window),
        ));
        assert!(!maybe_set_active_window(dev, hwnd, None));
        assert!(CALLS.lock().unwrap_or_else(|p| p.into_inner()).is_empty());

        assert!(maybe_set_active_window(
            dev,
            hwnd,
            Some(record_active_window),
        ));
        assert_eq!(
            *CALLS.lock().unwrap_or_else(|p| p.into_inner()),
            vec![(0x1111, 0x2222)]
        );
    }

    #[test]
    fn vulkan_target_registry_falls_back_to_null_and_guard_respects_generation() {
        static TEST_LOCK: Mutex<()> = Mutex::new(());
        let _serial = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());

        clear_renderdoc_vulkan_target();
        assert_eq!(current_capture_target(), CaptureTarget::NULL);

        let mut dispatch_a = 0xAAusize;
        let ptr_a = (&mut dispatch_a as *mut usize).cast::<c_void>();
        let inst_a_storage: [*mut c_void; 1] = [ptr_a];
        let mut guard_a = register_renderdoc_vulkan_target(inst_a_storage.as_ptr() as u64, 0x1001);
        assert_eq!(
            current_capture_target(),
            CaptureTarget::from_ptrs(ptr_a, 0x1001 as *mut c_void)
        );

        // Superseding registration must NOT be cleared when the stale guard drops.
        let mut dispatch_b = 0xBBusize;
        let ptr_b = (&mut dispatch_b as *mut usize).cast::<c_void>();
        let inst_b_storage: [*mut c_void; 1] = [ptr_b];
        let guard_b = register_renderdoc_vulkan_target(inst_b_storage.as_ptr() as u64, 0);
        guard_a.clear_now();
        drop(guard_a);
        assert_eq!(
            current_capture_target(),
            CaptureTarget::from_ptrs(ptr_b, std::ptr::null_mut())
        );

        // Dropping the active guard clears back to (NULL, NULL).
        drop(guard_b);
        assert_eq!(current_capture_target(), CaptureTarget::NULL);
    }

    #[test]
    fn capture_state_machine_gates_on_draws_frame_and_min_frame_draws() {
        let config = RenderDocCaptureConfig {
            has_threshold_trigger: true,
            min_total_draws: 50,
            min_frame_index: 2,
            min_frame_draws: 10,
            trigger_file: None,
            capture_path_template: None,
            exit_after_capture: false,
        };
        let target = CaptureTarget {
            device: 0xDEAD,
            hwnd: 0xBEEF,
        };
        let mut sm = CaptureStateMachine::new();
        let mut poll_count = 0usize;

        // First observation at frame 2 with already-high cumulative draws must NOT arm
        // when `min_frame_draws > 0` (no preceding frame delta yet).
        assert_eq!(
            sm.step(2, 60, &config, target, || {
                poll_count += 1;
                true
            }),
            CaptureAction::None
        );
        // Delta = 9 < 10.
        assert_eq!(
            sm.step(3, 69, &config, target, || {
                poll_count += 1;
                true
            }),
            CaptureAction::None
        );
        // Delta = 10 >= 10, total = 79 >= 50, frame = 4 >= 2 -> Start with target!
        assert_eq!(
            sm.step(4, 79, &config, target, || {
                poll_count += 1;
                true
            }),
            CaptureAction::Start {
                frame_index: 4,
                total_draws: 79,
                prev_frame_draws: 10,
                target,
            }
        );
        // Next presented frame ends with the LATCHED target even if caller passes (NULL, NULL).
        assert_eq!(
            sm.step(5, 93, &config, CaptureTarget::NULL, || {
                poll_count += 1;
                true
            }),
            CaptureAction::End {
                frame_index: 5,
                start_frame: 5,
                draws_in_frame: 14,
                target,
            }
        );
        // Subsequent frames stay Done.
        assert_eq!(
            sm.step(6, 120, &config, CaptureTarget::NULL, || {
                poll_count += 1;
                true
            }),
            CaptureAction::None
        );
        assert_eq!(poll_count, 0, "trigger_file=None must perform zero polling");

        // Zero-threshold config starts immediately on frame 0 and handles counter drops safely.
        let immediate = RenderDocCaptureConfig {
            has_threshold_trigger: true,
            min_total_draws: 0,
            min_frame_index: 0,
            min_frame_draws: 0,
            trigger_file: None,
            capture_path_template: None,
            exit_after_capture: false,
        };
        let mut sm2 = CaptureStateMachine::new();
        assert_eq!(
            sm2.step(0, 5, &immediate, CaptureTarget::NULL, || false),
            CaptureAction::Start {
                frame_index: 0,
                total_draws: 5,
                prev_frame_draws: 0,
                target: CaptureTarget::NULL,
            }
        );
        assert_eq!(
            sm2.step(1, 3, &immediate, target, || false),
            CaptureAction::End {
                frame_index: 1,
                start_frame: 1,
                draws_in_frame: 0,
                target: CaptureTarget::NULL,
            }
        );
        assert_eq!(
            sm2.step(2, 99, &immediate, target, || false),
            CaptureAction::None
        );
    }

    #[test]
    fn sentinel_trigger_file_polls_only_while_idle_and_supports_standalone_and_combined() {
        // Standalone sentinel trigger must wait for the file predicate even with zero thresholds.
        let standalone = RenderDocCaptureConfig {
            has_threshold_trigger: false,
            min_total_draws: 0,
            min_frame_index: 0,
            min_frame_draws: 0,
            trigger_file: Some("synthetic/capture.trigger".to_string()),
            capture_path_template: None,
            exit_after_capture: true,
        };
        let target = CaptureTarget {
            device: 0xABCD,
            hwnd: 0x1234,
        };
        let mut sm = CaptureStateMachine::new();
        let mut polls = 0usize;

        assert_eq!(
            sm.step(0, 0, &standalone, target, || {
                polls += 1;
                false
            }),
            CaptureAction::None
        );
        assert_eq!(
            sm.step(1, 15, &standalone, target, || {
                polls += 1;
                false
            }),
            CaptureAction::None
        );
        assert_eq!(polls, 2);

        // Predicate fires -> Start latches target.
        assert_eq!(
            sm.step(2, 30, &standalone, target, || {
                polls += 1;
                true
            }),
            CaptureAction::Start {
                frame_index: 2,
                total_draws: 30,
                prev_frame_draws: 15,
                target,
            }
        );
        assert_eq!(polls, 3);

        // While Capturing and Done, predicate must NOT be polled.
        assert_eq!(
            sm.step(3, 45, &standalone, CaptureTarget::NULL, || {
                polls += 1;
                true
            }),
            CaptureAction::End {
                frame_index: 3,
                start_frame: 3,
                draws_in_frame: 15,
                target,
            }
        );
        assert_eq!(
            sm.step(4, 60, &standalone, CaptureTarget::NULL, || {
                polls += 1;
                true
            }),
            CaptureAction::None
        );
        assert_eq!(polls, 3);

        // Combined config: sentinel fires ahead of frame threshold, and threshold fires without
        // needing sentinel polling once met.
        let combined = RenderDocCaptureConfig {
            has_threshold_trigger: true,
            min_total_draws: 0,
            min_frame_index: 10,
            min_frame_draws: 0,
            trigger_file: Some("synthetic/capture.trigger".to_string()),
            capture_path_template: None,
            exit_after_capture: false,
        };
        let mut sm_combined = CaptureStateMachine::new();
        let mut combined_polls = 0usize;
        assert_eq!(
            sm_combined.step(2, 10, &combined, target, || {
                combined_polls += 1;
                true
            }),
            CaptureAction::Start {
                frame_index: 2,
                total_draws: 10,
                prev_frame_draws: 0,
                target,
            }
        );
        assert_eq!(combined_polls, 1);

        let mut sm_threshold_first = CaptureStateMachine::new();
        let mut threshold_polls = 0usize;
        assert_eq!(
            sm_threshold_first.step(10, 5, &combined, target, || {
                threshold_polls += 1;
                false
            }),
            CaptureAction::Start {
                frame_index: 10,
                total_draws: 5,
                prev_frame_draws: 0,
                target,
            }
        );
        assert_eq!(threshold_polls, 0);

        // Verify production sentinel helper removes the file once triggered.
        let sentinel_path = std::env::temp_dir().join(format!(
            "nyxia-rdoc-sentinel-{}-{}.trigger",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let path_str = sentinel_path.to_str().expect("temp path must be UTF-8");
        let _ = std::fs::remove_file(&sentinel_path);
        assert!(!consume_trigger_file(path_str));
        std::fs::write(&sentinel_path, b"1").expect("write synthetic sentinel");
        assert!(consume_trigger_file(path_str));
        assert!(!sentinel_path.exists());
        assert!(!consume_trigger_file(path_str));
    }

    #[test]
    fn capture_driver_waits_idle_around_start_and_end_latches_target_and_stops_sink() {
        let config = RenderDocCaptureConfig {
            has_threshold_trigger: true,
            min_total_draws: 10,
            min_frame_index: 1,
            min_frame_draws: 0,
            trigger_file: None,
            capture_path_template: None,
            exit_after_capture: true,
        };
        let state = Mutex::new(CaptureStateMachine::new());
        let op_lock = Mutex::new(());
        let events: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let seen_targets: Rc<RefCell<Vec<CaptureTarget>>> = Rc::new(RefCell::new(Vec::new()));
        let logs: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let active_target = CaptureTarget {
            device: 0x1010,
            hwnd: 0x2020,
        };

        let run_step = |frame_index: u64, total_draws: u64, target: CaptureTarget, end_ok: bool| {
            let e1 = Rc::clone(&events);
            let e2 = Rc::clone(&events);
            let e3 = Rc::clone(&events);
            let e4 = Rc::clone(&events);
            let t1 = Rc::clone(&seen_targets);
            let t2 = Rc::clone(&seen_targets);
            let l = Rc::clone(&logs);
            drive_frame_present(
                &state,
                &op_lock,
                &config,
                frame_index,
                total_draws,
                target,
                || false,
                || e1.borrow_mut().push("wait_idle".to_string()),
                |tgt| {
                    e2.borrow_mut().push("start".to_string());
                    t1.borrow_mut().push(tgt);
                },
                |tgt| {
                    e3.borrow_mut().push("end".to_string());
                    t2.borrow_mut().push(tgt);
                    EndCaptureResult {
                        ok: end_ok,
                        num_captures: u32::from(end_ok),
                        path: end_ok.then(|| sanitize_capture_filename("synthetic/cap 0\n.rdc")),
                    }
                },
                || e4.borrow_mut().push("stop".to_string()),
                |line| l.borrow_mut().push(line),
            );
        };

        // Frame 0 below thresholds: no callbacks invoked.
        run_step(0, 5, active_target, true);
        assert!(events.borrow().is_empty());

        // Frame 1 triggers Start: wait_idle strictly precedes start.
        run_step(1, 10, active_target, true);
        assert_eq!(*events.borrow(), vec!["wait_idle", "start"]);

        // Frame 2 triggers End with target cleared mid-frame to NULL: End MUST still receive
        // the latched `active_target` passed to Start.
        run_step(2, 22, CaptureTarget::NULL, true);
        assert_eq!(
            *events.borrow(),
            vec!["wait_idle", "start", "wait_idle", "end", "stop"]
        );
        assert_eq!(*seen_targets.borrow(), vec![active_target, active_target]);

        // Frame 3 is Done: no further callbacks.
        run_step(3, 40, CaptureTarget::NULL, true);
        assert_eq!(events.borrow().len(), 5);

        let log_lines = logs.borrow();
        assert_eq!(log_lines.len(), 2);
        assert!(log_lines[0].contains("action=start"));
        assert!(log_lines[0].contains("frame_index=1"));
        assert!(log_lines[0].contains("total_draws=10"));
        assert!(log_lines[0].contains("targeted=true"));
        assert!(log_lines[0].contains("has_hwnd=true"));
        assert!(log_lines[1].contains("action=end ok=true"));
        assert!(log_lines[1].contains("start_frame=2"));
        assert!(log_lines[1].contains("frame_index=2"));
        assert!(log_lines[1].contains("draws_in_frame=12"));
        assert!(log_lines[1].contains("num_captures=1"));
        assert!(log_lines[1].contains("file=cap_0_.rdc"));
        assert!(!log_lines[1].contains("synthetic/"));

        // Failed EndFrameCapture must NOT request sink stop even when exit_after_capture is true.
        let fail_state = Mutex::new(CaptureStateMachine::new());
        let fail_events: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let fail_config = RenderDocCaptureConfig {
            has_threshold_trigger: true,
            min_total_draws: 0,
            min_frame_index: 0,
            min_frame_draws: 0,
            trigger_file: None,
            capture_path_template: None,
            exit_after_capture: true,
        };
        for frame in 0..2 {
            let e1 = Rc::clone(&fail_events);
            let e2 = Rc::clone(&fail_events);
            let e3 = Rc::clone(&fail_events);
            let e4 = Rc::clone(&fail_events);
            drive_frame_present(
                &fail_state,
                &op_lock,
                &fail_config,
                frame,
                frame * 3,
                CaptureTarget::NULL,
                || false,
                || e1.borrow_mut().push("wait_idle".to_string()),
                |_| e2.borrow_mut().push("start".to_string()),
                |_| {
                    e3.borrow_mut().push("end".to_string());
                    EndCaptureResult {
                        ok: false,
                        num_captures: 0,
                        path: None,
                    }
                },
                || e4.borrow_mut().push("stop".to_string()),
                |_| {},
            );
        }
        assert_eq!(
            *fail_events.borrow(),
            vec!["wait_idle", "start", "wait_idle", "end"]
        );

        // Sentinel-triggered capture must also honor `exit_after_capture`.
        let sentinel_state = Mutex::new(CaptureStateMachine::new());
        let sentinel_events: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let sentinel_config = RenderDocCaptureConfig {
            has_threshold_trigger: false,
            min_total_draws: 0,
            min_frame_index: 0,
            min_frame_draws: 0,
            trigger_file: Some("synthetic/cap.trigger".to_string()),
            capture_path_template: None,
            exit_after_capture: true,
        };
        for (frame, triggered) in [(0, false), (1, true), (2, false)] {
            let e1 = Rc::clone(&sentinel_events);
            let e2 = Rc::clone(&sentinel_events);
            let e3 = Rc::clone(&sentinel_events);
            let e4 = Rc::clone(&sentinel_events);
            drive_frame_present(
                &sentinel_state,
                &op_lock,
                &sentinel_config,
                frame,
                frame * 5,
                active_target,
                || triggered,
                || e1.borrow_mut().push("wait_idle".to_string()),
                |_| e2.borrow_mut().push("start".to_string()),
                |_| {
                    e3.borrow_mut().push("end".to_string());
                    EndCaptureResult {
                        ok: true,
                        num_captures: 1,
                        path: None,
                    }
                },
                || e4.borrow_mut().push("stop".to_string()),
                |_| {},
            );
        }
        assert_eq!(
            *sentinel_events.borrow(),
            vec!["wait_idle", "start", "wait_idle", "end", "stop"]
        );
    }

    #[test]
    fn sanitize_capture_filename_strips_directories_and_sanitizes_controls() {
        assert_eq!(
            sanitize_capture_filename("synthetic/dir/a b\tc\nd\r.rdc"),
            "a_b_c_d_.rdc"
        );
        assert_eq!(
            sanitize_capture_filename(r"synthetic\nested\frame 1.rdc"),
            "frame_1.rdc"
        );
        assert_eq!(sanitize_capture_filename("synthetic/trailing/"), "trailing");
        assert_eq!(sanitize_capture_filename(""), "<empty>");
        assert_eq!(sanitize_capture_filename("   \t\n  "), "<empty>");
        assert_eq!(sanitize_capture_filename("/"), "<empty>");
    }
}
