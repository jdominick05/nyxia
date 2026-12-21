//! Opt-in RenderDoc in-application API (`RENDERDOC_API_1_1_2`) frame-capture hook.
//!
//! Headless `--boot-probe` sessions present through an offscreen [`FrameSink`] without a
//! `VkSwapchainKHR` / `vkQueuePresentKHR` boundary, so RenderDoc cannot automatically detect
//! frame boundaries. When enabled via environment variables and injected with `renderdoc.dll`,
//! this hook brackets a single complete frame between present boundaries (both
//! `CommandQueueState::present_resource` and DXGI `swap_chain_present`, with `Present1`
//! delegating to `Present`): it drains prior GPU work and calls
//! `StartFrameCapture(NULL, NULL)` at the end of present `n - 1`, then drains the captured
//! frame and calls `EndFrameCapture(NULL, NULL)` at the end of present `n`.
//!
//! Notes:
//! - This module adds zero crate dependencies and never calls `LoadLibrary`: on Windows it
//!   probes only an already-injected `renderdoc.dll` via `GetModuleHandleA` + `GetProcAddress`,
//!   so it stays fail-closed/inert unless RenderDoc is injected or preloaded (for example via
//!   `renderdoccmd capture`).
//! - `NYXIA_RENDERDOC_EXIT_AFTER_CAPTURE` calls [`FrameSink::request_stop`], which is a no-op
//!   on the no-sink branch of `CommandQueueState::present_resource`.
//! - Completion logs emit at most the sanitized capture file basename (`file=<basename>`),
//!   never a full host directory path.
//! - On non-Windows targets, or when neither trigger env var is set, this hook is a zero-cost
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
    /// Minimum cumulative accepted draw count required before arming capture.
    pub(crate) min_total_draws: u64,
    /// Minimum presented frame index required before arming capture.
    pub(crate) min_frame_index: u64,
    /// Minimum accepted draws observed in the preceding frame before arming capture.
    pub(crate) min_frame_draws: u64,
    /// Optional capture file path template forwarded to `SetCaptureFilePathTemplate`.
    pub(crate) capture_path_template: Option<String>,
    /// Whether to request [`FrameSink::request_stop`] after a successful capture ends.
    pub(crate) exit_after_capture: bool,
}

/// Parse RenderDoc capture configuration from an environment lookup closure.
///
/// Returns `None` unless at least one of `NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS` or
/// `NYXIA_RENDERDOC_CAPTURE_FRAME` parses as a valid `u64`.
pub(crate) fn parse_capture_config(
    get_env: impl Fn(&str) -> Option<String>,
) -> Option<RenderDocCaptureConfig> {
    let after_draws =
        get_env("NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS").and_then(|v| v.trim().parse::<u64>().ok());
    let after_frame =
        get_env("NYXIA_RENDERDOC_CAPTURE_FRAME").and_then(|v| v.trim().parse::<u64>().ok());

    if after_draws.is_none() && after_frame.is_none() {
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
        min_total_draws: after_draws.unwrap_or(0),
        min_frame_index: after_frame.unwrap_or(0),
        min_frame_draws,
        capture_path_template,
        exit_after_capture,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapturePhase {
    Idle,
    Capturing { start_frame: u64, start_draws: u64 },
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureAction {
    None,
    Start {
        frame_index: u64,
        total_draws: u64,
        prev_frame_draws: u64,
    },
    End {
        frame_index: u64,
        start_frame: u64,
        draws_in_frame: u64,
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
                if frame_index >= config.min_frame_index
                    && total_draws >= config.min_total_draws
                    && frame_draws_ok
                {
                    self.phase = CapturePhase::Capturing {
                        start_frame: frame_index.saturating_add(1),
                        start_draws: total_draws,
                    };
                    CaptureAction::Start {
                        frame_index,
                        total_draws,
                        prev_frame_draws: frame_draws,
                    }
                } else {
                    CaptureAction::None
                }
            }
            CapturePhase::Capturing {
                start_frame,
                start_draws,
            } => {
                self.phase = CapturePhase::Done;
                CaptureAction::End {
                    frame_index,
                    start_frame,
                    draws_in_frame: total_draws.saturating_sub(start_draws),
                }
            }
            CapturePhase::Done => CaptureAction::None,
        }
    }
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
    wait_idle: impl FnOnce(),
    start_capture: impl FnOnce(),
    end_capture: impl FnOnce() -> EndCaptureResult,
    request_stop: impl FnOnce(),
    emit: impl FnOnce(String),
) {
    let action = {
        let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
        guard.step(frame_index, total_draws, config)
    };
    match action {
        CaptureAction::None => {}
        CaptureAction::Start {
            frame_index,
            total_draws,
            prev_frame_draws,
        } => {
            // Serialize Start vs End without holding `state` across host waits or FFI calls.
            let _op = op_lock.lock().unwrap_or_else(|p| p.into_inner());
            wait_idle();
            start_capture();
            drop(_op);
            emit(format!(
                "[nyxia-d3d12] renderdoc_capture action=start frame_index={frame_index} total_draws={total_draws} prev_frame_draws={prev_frame_draws}"
            ));
        }
        CaptureAction::End {
            frame_index,
            start_frame,
            draws_in_frame,
        } => {
            let _op = op_lock.lock().unwrap_or_else(|p| p.into_inner());
            wait_idle();
            let result = end_capture();
            drop(_op);
            let file_display = result.path.as_deref().unwrap_or("<none>");
            emit(format!(
                "[nyxia-d3d12] renderdoc_capture action=end ok={} start_frame={start_frame} frame_index={frame_index} draws_in_frame={draws_in_frame} num_captures={} file={file_display}",
                result.ok, result.num_captures
            ));
            if result.ok && config.exit_after_capture {
                request_stop();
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
            "[nyxia-d3d12] renderdoc_capture action=init attached={} min_frame={} min_draws={} min_frame_draws={}",
            api.is_some(),
            config.min_frame_index,
            config.min_total_draws,
            config.min_frame_draws,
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
/// Call this before launching guest code so RenderDoc's crash handler is unloaded early if
/// `renderdoc.dll` was injected into the process. When neither
/// `NYXIA_RENDERDOC_CAPTURE_AFTER_DRAWS` nor `NYXIA_RENDERDOC_CAPTURE_FRAME` is set, this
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
    static OP_LOCK: Mutex<()> = Mutex::new(());

    drive_frame_present(
        &STATE,
        &OP_LOCK,
        config,
        frame_index,
        total_draws,
        || {
            let _ = host.wait_idle();
        },
        || {
            if let Some(start) = api.start_frame_capture {
                // SAFETY: Passing `(NULL, NULL)` captures the active device/window context per
                // the `RENDERDOC_API_1_1_2` contract.
                unsafe { start(std::ptr::null_mut(), std::ptr::null_mut()) };
            }
        },
        || {
            let ok = api.end_frame_capture.is_some_and(|end| {
                // SAFETY: Matches the preceding `start_frame_capture(NULL, NULL)`.
                unsafe { end(std::ptr::null_mut(), std::ptr::null_mut()) != 0 }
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
                s.request_stop();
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
            ])),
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
                min_total_draws: 120,
                min_frame_index: 0,
                min_frame_draws: 5,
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
                min_total_draws: 0,
                min_frame_index: 4,
                min_frame_draws: 0,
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
    }

    #[test]
    fn capture_state_machine_gates_on_draws_frame_and_min_frame_draws() {
        let config = RenderDocCaptureConfig {
            min_total_draws: 50,
            min_frame_index: 2,
            min_frame_draws: 10,
            capture_path_template: None,
            exit_after_capture: false,
        };
        let mut sm = CaptureStateMachine::new();

        // First observation at frame 2 with already-high cumulative draws must NOT arm
        // when `min_frame_draws > 0` (no preceding frame delta yet).
        assert_eq!(sm.step(2, 60, &config), CaptureAction::None);
        // Delta = 9 < 10.
        assert_eq!(sm.step(3, 69, &config), CaptureAction::None);
        // Delta = 10 >= 10, total = 79 >= 50, frame = 4 >= 2 -> Start!
        assert_eq!(
            sm.step(4, 79, &config),
            CaptureAction::Start {
                frame_index: 4,
                total_draws: 79,
                prev_frame_draws: 10,
            }
        );
        // Next presented frame ends the capture with exact draws in frame 5.
        assert_eq!(
            sm.step(5, 93, &config),
            CaptureAction::End {
                frame_index: 5,
                start_frame: 5,
                draws_in_frame: 14,
            }
        );
        // Subsequent frames stay Done.
        assert_eq!(sm.step(6, 120, &config), CaptureAction::None);

        // Zero-threshold config starts immediately on frame 0 and handles counter drops safely.
        let immediate = RenderDocCaptureConfig {
            min_total_draws: 0,
            min_frame_index: 0,
            min_frame_draws: 0,
            capture_path_template: None,
            exit_after_capture: false,
        };
        let mut sm2 = CaptureStateMachine::new();
        assert_eq!(
            sm2.step(0, 5, &immediate),
            CaptureAction::Start {
                frame_index: 0,
                total_draws: 5,
                prev_frame_draws: 0,
            }
        );
        assert_eq!(
            sm2.step(1, 3, &immediate),
            CaptureAction::End {
                frame_index: 1,
                start_frame: 1,
                draws_in_frame: 0,
            }
        );
        assert_eq!(sm2.step(2, 99, &immediate), CaptureAction::None);
    }

    #[test]
    fn capture_driver_waits_idle_around_start_and_end_and_stops_sink_when_requested() {
        let config = RenderDocCaptureConfig {
            min_total_draws: 10,
            min_frame_index: 1,
            min_frame_draws: 0,
            capture_path_template: None,
            exit_after_capture: true,
        };
        let state = Mutex::new(CaptureStateMachine::new());
        let op_lock = Mutex::new(());
        let events: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let logs: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));

        let run_step = |frame_index: u64, total_draws: u64, end_ok: bool| {
            let e1 = Rc::clone(&events);
            let e2 = Rc::clone(&events);
            let e3 = Rc::clone(&events);
            let e4 = Rc::clone(&events);
            let l = Rc::clone(&logs);
            drive_frame_present(
                &state,
                &op_lock,
                &config,
                frame_index,
                total_draws,
                || e1.borrow_mut().push("wait_idle".to_string()),
                || e2.borrow_mut().push("start".to_string()),
                || {
                    e3.borrow_mut().push("end".to_string());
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
        run_step(0, 5, true);
        assert!(events.borrow().is_empty());

        // Frame 1 triggers Start: wait_idle strictly precedes start.
        run_step(1, 10, true);
        assert_eq!(*events.borrow(), vec!["wait_idle", "start"]);

        // Frame 2 triggers End: wait_idle strictly precedes end, then stop because ok && exit_after_capture.
        run_step(2, 22, true);
        assert_eq!(
            *events.borrow(),
            vec!["wait_idle", "start", "wait_idle", "end", "stop"]
        );

        // Frame 3 is Done: no further callbacks.
        run_step(3, 40, true);
        assert_eq!(events.borrow().len(), 5);

        let log_lines = logs.borrow();
        assert_eq!(log_lines.len(), 2);
        assert!(log_lines[0].contains("action=start"));
        assert!(log_lines[0].contains("frame_index=1"));
        assert!(log_lines[0].contains("total_draws=10"));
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
            min_total_draws: 0,
            min_frame_index: 0,
            min_frame_draws: 0,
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
                || e1.borrow_mut().push("wait_idle".to_string()),
                || e2.borrow_mut().push("start".to_string()),
                || {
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
