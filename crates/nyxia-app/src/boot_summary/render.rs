use anyhow::Result;

use super::core::{BootVerbosity, D3D12_TRACE_ENV};
use super::probe::BootProbeSummary;

/// Stable stdout tag for quiet and verbose boot-probe summary lines.
const BOOT_SUMMARY_TAG: &str = "[nyxia-boot]";

/// Compute the environment assignment needed for `--trace-d3d12` without touching the process env.
pub(crate) fn d3d12_trace_env_assignment(
    trace_d3d12: bool,
) -> Option<(&'static str, &'static str)> {
    trace_d3d12.then_some((D3D12_TRACE_ENV, "1"))
}

/// Apply `--trace-d3d12` to the process environment and return effective trace presence.
///
/// Must be called once from `main` after CLI validation and before any runtime initialization or
/// worker thread spawn. When `trace_d3d12` is true and `NYXIA_TRACE_D3D12` is absent, sets the
/// variable to `"1"`. Returns whether `NYXIA_TRACE_D3D12` is present afterward (presence-only,
/// matching `nyxia-d3d12` semantics).
pub(crate) fn apply_d3d12_trace_env(trace_d3d12: bool) -> bool {
    if let Some((key, value)) = d3d12_trace_env_assignment(trace_d3d12)
        && std::env::var_os(key).is_none()
    {
        // SAFETY: This function is called exactly once from `main` immediately after CLI
        // validation and before any runtime initialization or worker thread spawn, so the
        // process is single-threaded here and no concurrent env access exists.
        unsafe { std::env::set_var(key, value) };
    }
    std::env::var_os(D3D12_TRACE_ENV).is_some()
}

fn exit_code_suffix(summary: &BootProbeSummary) -> String {
    match summary.exit_code {
        Some(code) => format!(" exit_code={code}"),
        None => String::new(),
    }
}

/// Render the one-line quiet stdout summary.
pub(crate) fn quiet_summary_line(summary: &BootProbeSummary) -> String {
    format!(
        "{BOOT_SUMMARY_TAG} stage={} status={}{} timeout_ms={} elapsed_ms={}\n",
        summary.stage.as_str(),
        summary.status.as_str(),
        exit_code_suffix(summary),
        summary.timeout_ms,
        summary.elapsed_ms
    )
}

/// Render the verbose diagnostic footer line.
pub(crate) fn verbose_diagnostic_line(summary: &BootProbeSummary) -> String {
    let dims_suffix = match summary.first_frame_dimensions {
        Some([w, h]) => format!(" first_frame_dims={w}x{h}"),
        None => String::new(),
    };
    let nonblack_suffix = if summary.first_nonblack_frame_dumped {
        let mut s = " first_nonblack_frame_dumped=true".to_string();
        if let Some([w, h]) = summary.first_nonblack_frame_dimensions {
            s.push_str(&format!(" first_nonblack_frame_dims={w}x{h}"));
        }
        if let Some(idx) = summary.first_nonblack_frame_index {
            s.push_str(&format!(" first_nonblack_frame_index={idx}"));
        }
        s
    } else {
        String::new()
    };
    let last_suffix = if summary.last_frame_dumped {
        let mut s = " last_frame_dumped=true".to_string();
        if let Some([w, h]) = summary.last_frame_dimensions {
            s.push_str(&format!(" last_frame_dims={w}x{h}"));
        }
        if let Some(idx) = summary.last_frame_index {
            s.push_str(&format!(" last_frame_index={idx}"));
        }
        s
    } else {
        String::new()
    };
    let frame_at_suffix = if !summary.frame_at_dumps.is_empty() {
        let dumped = summary.frame_at_dumps.iter().filter(|e| e.dumped).count();
        format!(" frame_at_dumped={dumped}/{}", summary.frame_at_dumps.len())
    } else {
        String::new()
    };
    format!(
        "{BOOT_SUMMARY_TAG} diagnostic stage={} status={}{} timeout_ms={} elapsed_ms={} gpu_runtime={} host_fault_logs={} guest_faults={} guest_breakpoints={} d3d12_trace_enabled={} hle_trace_requested={} hle_recent_calls_retained={} frames_presented={} first_frame_dumped={}{dims_suffix}{nonblack_suffix}{last_suffix}{frame_at_suffix}\n",
        summary.stage.as_str(),
        summary.status.as_str(),
        exit_code_suffix(summary),
        summary.timeout_ms,
        summary.elapsed_ms,
        summary.gpu_runtime.as_str(),
        summary.faults.host_fault_logs,
        summary.faults.guest_faults,
        summary.faults.guest_breakpoints,
        summary.d3d12.trace_enabled,
        summary.hle.trace_requested,
        summary.hle.recent_calls_retained,
        summary.frames_presented,
        summary.first_frame_dumped
    )
}

/// Render `--boot-probe` stdout according to the selected verbosity.
pub(crate) fn render_boot_probe_stdout(
    report: &str,
    summary: &BootProbeSummary,
    verbosity: BootVerbosity,
) -> String {
    match verbosity {
        BootVerbosity::Normal => report.to_string(),
        BootVerbosity::Quiet => quiet_summary_line(summary),
        BootVerbosity::Verbose => {
            let mut out = String::with_capacity(report.len() + 256);
            out.push_str(report);
            if !report.is_empty() && !report.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&verbose_diagnostic_line(summary));
            out
        }
    }
}

pub(super) fn render_boot_summary_json(summary: &BootProbeSummary) -> Result<String> {
    let mut json = serde_json::to_string_pretty(summary)?;
    json.push('\n');
    Ok(json)
}
