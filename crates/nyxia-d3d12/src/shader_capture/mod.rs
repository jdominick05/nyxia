//! Opt-in capture of shader translation inputs, and the offline rebuild of the shader cache
//! from them.
//!
//! `NYXIA_SHADER_CAPTURE_DIR` names a private directory. When it is set, every request that
//! reaches [`ShaderCache`](crate::shader::ShaderCache) — translated or served from the cache —
//! is stored once, with everything that enters its cache key. Inputs without a usable
//! translation keep the reason, and every guest pipeline keeps its shaders.
//!
//! Captured inputs are title data: the directory is refused inside a git working tree, and
//! nothing but counts and digests is ever printed.
//!
//! This module is deliberately outside `TRANSLATOR_FILES` in `build.rs`.

mod launch;
mod pipeline_replay;
mod rebuild;
mod record;
#[cfg(test)]
mod tests;
mod writer;

use std::path::Path;
use std::sync::{Arc, OnceLock};

pub use pipeline_replay::{
    PipelineRefusedPair, PipelineReplayDevice, PipelineReplayOptions, PipelineReplayReport,
    PipelineRequest,
};
pub use rebuild::{
    RebuildCacheWritten, RebuildCaptureInfo, RebuildEntry, RebuildError, RebuildGate,
    RebuildLaunchKeys, RebuildOptions, RebuildReport, RebuildStatus, RebuildVariants,
    SpirvValidator, UNTRANSLATED_VA, leaves_guest_address, rebuild_shader_cache,
};
pub use record::SHADER_CAPTURE_FORMAT_VERSION;
pub(crate) use record::{CapturePipelineKind, pipeline_record_id};
pub(crate) use writer::Refusal;
pub use writer::{
    SHADER_CAPTURE_MAX_DISK_BYTES, ShaderCapture, ShaderCaptureError, ShaderCaptureLimits,
    ShaderCaptureSummary,
};

/// `gfx10-spv` compiler epoch of this build.
pub const COMPILER_EPOCH: u32 = gfx10_spv::SPIRV_COMPILER_EPOCH;
/// `gfx10-spv` BVH epoch of this build.
pub const BVH_EPOCH: u32 = gfx10_spv::SPIRV_BVH_EPOCH;

/// Environment variable naming the private capture directory. Unset or empty turns capture off.
pub const SHADER_CAPTURE_DIR_ENV: &str = "NYXIA_SHADER_CAPTURE_DIR";

static PROCESS_CAPTURE: OnceLock<Option<Arc<ShaderCapture>>> = OnceLock::new();

/// The capture named by [`SHADER_CAPTURE_DIR_ENV`], opened on first use.
pub(crate) fn process_shader_capture() -> Option<Arc<ShaderCapture>> {
    PROCESS_CAPTURE
        .get_or_init(|| {
            let dir = std::env::var_os(SHADER_CAPTURE_DIR_ENV).filter(|d| !d.is_empty())?;
            match ShaderCapture::open(Path::new(&dir), ShaderCaptureLimits::default()) {
                Ok(capture) => {
                    eprintln!("[nyxia-shader-capture] capture enabled");
                    Some(capture)
                }
                Err(err) => {
                    eprintln!("[nyxia-shader-capture] capture disabled: {err}");
                    None
                }
            }
        })
        .clone()
}

/// The last line of a capture: whether it is complete, then the counts.
fn final_line(summary: &ShaderCaptureSummary) -> String {
    let verdict = if summary.flush_timed_out {
        "complete=no (gave up waiting for the writer; what is still queued is lost on exit)"
    } else if summary.complete() {
        "complete=yes"
    } else {
        "complete=no"
    };
    format!("[nyxia-shader-capture] final {verdict} {summary}")
}

/// Flush the process capture, if one was opened, and print its final counts.
pub fn report_process_shader_capture() {
    if let Some(Some(capture)) = PROCESS_CAPTURE.get() {
        eprintln!("{}", final_line(&capture.flush()));
    }
}
