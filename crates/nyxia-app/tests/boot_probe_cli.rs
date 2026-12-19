//! Cross-platform child-process tests for agent-friendly boot-probe CLI flags and summary JSON.
//!
//! Each child process sets or removes `NYXIA_TRACE_D3D12` explicitly so the parent test process
//! never mutates its own environment. All fixtures are synthetic clean-room archives; probes use
//! `--stage map` so no GPU/Vulkan runtime is initialized.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-cli-it-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn app_command() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nyxia-app"));
    cmd.env_remove("NYXIA_TRACE_D3D12");
    cmd
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn stdout_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn parse_summary_json(path: &Path) -> (String, serde_json::Value) {
    let raw = fs::read_to_string(path).unwrap();
    assert!(
        raw.ends_with('\n'),
        "summary JSON must end with newline: {raw}"
    );
    let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
    (raw, value)
}

fn assert_quiet_line_suffix(line: &str, prefix: &str) {
    let rest = line
        .strip_prefix(prefix)
        .unwrap_or_else(|| panic!("unexpected quiet line: {line}"));
    assert!(
        rest.parse::<u64>().is_ok(),
        "elapsed_ms not numeric: {line}"
    );
}

#[test]
fn child_process_boot_probe_cli_flags_verbosity_env_and_summary_json() {
    let tmp = TempDir::new("flags");
    let archive = tmp.path().join("bench.szvd");
    let tmp_display = tmp.path().to_string_lossy().into_owned();

    // 1. Build a valid synthetic clean-room archive via the CPU-only --export-bench path.
    let export = app_command()
        .arg("--export-bench")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(
        export.status.success(),
        "export-bench failed: {}",
        stderr_text(&export)
    );
    assert!(archive.is_file());

    // 2. Baseline map probe with env removed: JSON reports trace disabled.
    let out0 = tmp.path().join("summary0.json");
    let baseline = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .args(["--stage", "map", "--probe-summary-json"])
        .arg(&out0)
        .output()
        .unwrap();
    assert!(
        baseline.status.success(),
        "baseline probe failed: {}",
        stderr_text(&baseline)
    );
    assert!(stdout_text(&baseline).contains("Boot Probe (Stage: map):"));
    let (raw0, value0) = parse_summary_json(&out0);
    assert_eq!(value0["schema_version"], 1);
    assert_eq!(value0["stage"], "map");
    assert_eq!(value0["status"], "MAP_OK");
    assert!(value0["exit_code"].is_null());
    assert_eq!(value0["timeout_ms"], 5000);
    assert_eq!(value0["entry"], "nyxia-bench.exe");
    assert_eq!(value0["gpu_runtime"], "skipped_map_stage");
    assert_eq!(value0["faults"]["host_fault_logs"], 0);
    assert_eq!(value0["faults"]["guest_faults"], 0);
    assert_eq!(value0["faults"]["guest_breakpoints"], 0);
    assert_eq!(value0["hle"]["trace_requested"], false);
    assert_eq!(value0["d3d12"]["trace_enabled"], false);
    assert_eq!(value0["frames_presented"], 0);
    assert_eq!(value0["first_frame_dumped"], false);
    assert!(value0["first_frame_dimensions"].is_null());
    assert_eq!(value0["first_nonblack_frame_dumped"], false);
    assert!(value0["first_nonblack_frame_dimensions"].is_null());
    assert!(value0["first_nonblack_frame_index"].is_null());
    for key in [
        "successful_compute_psos",
        "successful_graphics_psos",
        "compute_dispatches",
        "draw_calls",
        "command_list_submissions",
        "completed_gpu_submissions",
        "presented_frames",
        "draw_calls_attempted",
        "draw_calls_rejected",
        "compute_dispatches_attempted",
        "compute_dispatches_rejected",
        "execute_indirect_calls",
        "render_target_clears",
        "cmdlist_close_errors",
        "cmdlist_reset_errors",
    ] {
        assert_eq!(value0["gpu_milestones"][key], 0, "unexpected {key}");
    }
    assert!(!raw0.contains(&tmp_display));
    assert!(!raw0.contains(".szvd"));
    assert!(!raw0.contains("bench.szvd"));

    // 3. --trace-d3d12 propagates to process env in a fresh child and enables the summary flag.
    let out1 = tmp.path().join("summary1.json");
    let traced = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .args([
            "--stage",
            "map",
            "--trace-d3d12",
            "--quiet",
            "--probe-summary-json",
        ])
        .arg(&out1)
        .output()
        .unwrap();
    assert!(
        traced.status.success(),
        "trace-d3d12 probe failed: {}",
        stderr_text(&traced)
    );
    let traced_stdout = stdout_text(&traced);
    assert!(traced_stdout.ends_with('\n'), "{traced_stdout}");
    assert_eq!(traced_stdout.lines().count(), 1, "{traced_stdout}");
    let traced_line = traced_stdout.trim_end_matches('\n');
    assert!(
        traced_line.starts_with("[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms="),
        "{traced_line}"
    );
    assert_quiet_line_suffix(
        traced_line,
        "[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms=",
    );
    assert!(!traced_stdout.contains("Boot Probe"), "{traced_stdout}");
    assert!(!traced_stdout.contains(&tmp_display));
    assert!(!traced_stdout.contains(".szvd"));
    let (_, value1) = parse_summary_json(&out1);
    assert_eq!(value1["schema_version"], 1);
    assert_eq!(value1["stage"], "map");
    assert_eq!(value1["status"], "MAP_OK");
    assert_eq!(value1["d3d12"]["trace_enabled"], true);

    // 4. Existing NYXIA_TRACE_D3D12 env presence is equivalent to the CLI flag.
    let out2 = tmp.path().join("summary2.json");
    let env_traced = app_command()
        .env("NYXIA_TRACE_D3D12", "1")
        .arg("--boot-probe")
        .arg(&archive)
        .args(["--stage", "map", "--probe-summary-json"])
        .arg(&out2)
        .output()
        .unwrap();
    assert!(
        env_traced.status.success(),
        "env trace probe failed: {}",
        stderr_text(&env_traced)
    );
    let (_, value2) = parse_summary_json(&out2);
    assert_eq!(value2["d3d12"]["trace_enabled"], true);
    assert_eq!(value2["status"], "MAP_OK");

    // 5. --verbose keeps the existing report and appends one diagnostic footer line.
    let out3 = tmp.path().join("summary3.json");
    let verbose = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .args(["--stage", "map", "--verbose", "--probe-summary-json"])
        .arg(&out3)
        .output()
        .unwrap();
    assert!(
        verbose.status.success(),
        "verbose probe failed: {}",
        stderr_text(&verbose)
    );
    let verbose_stdout = stdout_text(&verbose);
    assert!(
        verbose_stdout.starts_with("Boot Probe (Stage: map):"),
        "{verbose_stdout}"
    );
    assert!(
        verbose_stdout.contains("Entry Executable:"),
        "{verbose_stdout}"
    );
    assert!(verbose_stdout.ends_with('\n'), "{verbose_stdout}");
    let last_line = verbose_stdout.lines().last().unwrap();
    assert!(
        last_line.starts_with("[nyxia-boot] diagnostic stage=map status=MAP_OK "),
        "{last_line}"
    );
    assert!(
        last_line.contains("gpu_runtime=skipped_map_stage"),
        "{last_line}"
    );
    assert!(
        last_line.contains("d3d12_trace_enabled=false hle_trace_requested=false"),
        "{last_line}"
    );
    assert_eq!(verbose_stdout.matches("[nyxia-boot] diagnostic").count(), 1);
    let (_, value3) = parse_summary_json(&out3);
    assert_eq!(value3["schema_version"], 1);
    assert_eq!(value3["stage"], "map");
    assert_eq!(value3["status"], "MAP_OK");
    assert_eq!(value3["d3d12"]["trace_enabled"], false);

    // 6. Real-binary validation/parsing rejections exit nonzero without panics.
    let conflict = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .args(["--verbose", "--quiet"])
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    assert!(stdout_text(&conflict).is_empty());
    let conflict_stderr = stderr_text(&conflict);
    assert!(
        conflict_stderr.contains("mutually exclusive"),
        "{conflict_stderr}"
    );
    assert!(!conflict_stderr.contains("panicked"), "{conflict_stderr}");

    let bad_flag = app_command()
        .arg("--dry-run-boot")
        .arg(&archive)
        .arg("--trace-d3d12")
        .output()
        .unwrap();
    assert!(!bad_flag.status.success());
    assert!(stdout_text(&bad_flag).is_empty());
    let bad_flag_stderr = stderr_text(&bad_flag);
    assert!(
        bad_flag_stderr.contains("--trace-d3d12 requires --boot-probe"),
        "{bad_flag_stderr}"
    );
    assert!(!bad_flag_stderr.contains("panicked"), "{bad_flag_stderr}");

    let missing_value = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .arg("--probe-summary-json")
        .output()
        .unwrap();
    assert!(!missing_value.status.success());
    assert!(stdout_text(&missing_value).is_empty());
    assert!(!stderr_text(&missing_value).is_empty());

    // 7. Probe Err path: quiet ERROR line plus ERROR summary JSON with null entry and zeros.
    let missing_archive = tmp.path().join("missing.szvd");
    let out_err = tmp.path().join("summary_error.json");
    let err_run = app_command()
        .arg("--boot-probe")
        .arg(&missing_archive)
        .args(["--quiet", "--probe-summary-json"])
        .arg(&out_err)
        .output()
        .unwrap();
    assert!(!err_run.status.success());
    let err_stdout = stdout_text(&err_run);
    assert!(err_stdout.ends_with('\n'), "{err_stdout}");
    assert_eq!(err_stdout.lines().count(), 1, "{err_stdout}");
    let err_line = err_stdout.trim_end_matches('\n');
    assert!(
        err_line.starts_with("[nyxia-boot] stage=map status=ERROR timeout_ms=5000 elapsed_ms="),
        "{err_line}"
    );
    assert_quiet_line_suffix(
        err_line,
        "[nyxia-boot] stage=map status=ERROR timeout_ms=5000 elapsed_ms=",
    );
    assert!(!err_stdout.contains(&tmp_display));
    assert!(!err_stdout.contains(".szvd"));
    let err_stderr = stderr_text(&err_run);
    assert!(err_stderr.contains("open .szvd"), "{err_stderr}");
    assert!(!err_stderr.contains("panicked"), "{err_stderr}");
    let (raw_err, value_err) = parse_summary_json(&out_err);
    assert_eq!(value_err["schema_version"], 1);
    assert_eq!(value_err["stage"], "map");
    assert_eq!(value_err["status"], "ERROR");
    assert!(value_err["exit_code"].is_null());
    assert!(value_err["entry"].is_null());
    assert_eq!(value_err["timeout_ms"], 5000);
    assert_eq!(value_err["gpu_runtime"], "unknown");
    assert_eq!(value_err["faults"]["host_fault_logs"], 0);
    assert_eq!(value_err["faults"]["guest_faults"], 0);
    assert_eq!(value_err["faults"]["guest_breakpoints"], 0);
    assert_eq!(value_err["hle"]["trace_requested"], false);
    assert_eq!(value_err["hle"]["recent_calls_retained"], 0);
    assert_eq!(value_err["d3d12"]["trace_enabled"], false);
    assert!(!raw_err.contains(&tmp_display));
    assert!(!raw_err.contains(".szvd"));
    assert!(!raw_err.contains("missing.szvd"));

    // Default (Normal) Err path writes nothing to stdout.
    let normal_err = app_command()
        .arg("--boot-probe")
        .arg(&missing_archive)
        .output()
        .unwrap();
    assert!(!normal_err.status.success());
    assert!(stdout_text(&normal_err).is_empty());
}

#[test]
fn child_process_dump_first_frame_validation_and_map_stage() {
    let tmp = TempDir::new("dump-first-frame");
    let archive = tmp.path().join("bench.szvd");
    let tmp_display = tmp.path().to_string_lossy().into_owned();

    let export = app_command()
        .arg("--export-bench")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(
        export.status.success(),
        "export-bench failed: {}",
        stderr_text(&export)
    );

    // 1. --dump-first-frame without --boot-probe exits nonzero with the exact error.
    let no_probe = app_command()
        .args(["--dump-first-frame", "frame0.png"])
        .output()
        .unwrap();
    assert!(!no_probe.status.success());
    assert!(stdout_text(&no_probe).is_empty());
    let no_probe_stderr = stderr_text(&no_probe);
    assert!(
        no_probe_stderr.contains("--dump-first-frame requires --boot-probe"),
        "{no_probe_stderr}"
    );
    assert!(!no_probe_stderr.contains("panicked"), "{no_probe_stderr}");

    // 2. --dump-first-frame pointing at an existing directory exits nonzero without panicking.
    let existing_dir = tmp.path().join("existing_dir");
    fs::create_dir_all(&existing_dir).unwrap();
    let dir_err = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .arg("--dump-first-frame")
        .arg(&existing_dir)
        .output()
        .unwrap();
    assert!(!dir_err.status.success());
    assert!(stdout_text(&dir_err).is_empty());
    let dir_err_stderr = stderr_text(&dir_err);
    assert!(
        dir_err_stderr.contains("--dump-first-frame path must name a file, not a directory"),
        "{dir_err_stderr}"
    );
    assert!(!dir_err_stderr.contains("panicked"), "{dir_err_stderr}");

    // 3. --stage map --dump-first-frame creates no directory or file and records 0/false/null.
    let absent_dir = tmp.path().join("absent");
    let frame_path = absent_dir.join("frame0.png");
    let summary_path = tmp.path().join("map_dump_summary.json");
    let map_run = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .args(["--stage", "map", "--dump-first-frame"])
        .arg(&frame_path)
        .arg("--probe-summary-json")
        .arg(&summary_path)
        .output()
        .unwrap();
    assert!(
        map_run.status.success(),
        "map probe with --dump-first-frame failed: {}",
        stderr_text(&map_run)
    );
    assert!(!frame_path.exists());
    assert!(!absent_dir.exists());
    let (raw, value) = parse_summary_json(&summary_path);
    assert_eq!(value["status"], "MAP_OK");
    assert_eq!(value["frames_presented"], 0);
    assert_eq!(value["first_frame_dumped"], false);
    assert!(value["first_frame_dimensions"].is_null());
    assert_eq!(value["first_nonblack_frame_dumped"], false);
    assert!(value["first_nonblack_frame_dimensions"].is_null());
    assert!(value["first_nonblack_frame_index"].is_null());
    assert!(!raw.contains(&tmp_display));
    assert!(!raw.contains("frame0.png"));
}

#[test]
fn child_process_dump_first_nonblack_frame_validation_and_map_stage() {
    let tmp = TempDir::new("dump-first-nonblack-frame");
    let archive = tmp.path().join("bench.szvd");
    let tmp_display = tmp.path().to_string_lossy().into_owned();

    let export = app_command()
        .arg("--export-bench")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(
        export.status.success(),
        "export-bench failed: {}",
        stderr_text(&export)
    );

    // 1. --dump-first-nonblack-frame without --boot-probe exits nonzero with exact error.
    let no_probe = app_command()
        .args(["--dump-first-nonblack-frame", "nonblack.png"])
        .output()
        .unwrap();
    assert!(!no_probe.status.success());
    assert!(stdout_text(&no_probe).is_empty());
    let no_probe_stderr = stderr_text(&no_probe);
    assert!(
        no_probe_stderr.contains("--dump-first-nonblack-frame requires --boot-probe"),
        "{no_probe_stderr}"
    );
    assert!(!no_probe_stderr.contains("panicked"), "{no_probe_stderr}");

    // 2. --dump-first-nonblack-frame without a path argument exits nonzero cleanly.
    let missing_arg = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .arg("--dump-first-nonblack-frame")
        .output()
        .unwrap();
    assert!(!missing_arg.status.success());
    assert!(stdout_text(&missing_arg).is_empty());
    let missing_arg_stderr = stderr_text(&missing_arg);
    assert!(
        missing_arg_stderr.contains("--dump-first-nonblack-frame"),
        "{missing_arg_stderr}"
    );
    assert!(
        !missing_arg_stderr.contains("panicked"),
        "{missing_arg_stderr}"
    );

    // 3. --dump-first-nonblack-frame pointing at an existing directory exits nonzero without panicking.
    let existing_dir = tmp.path().join("existing_dir");
    fs::create_dir_all(&existing_dir).unwrap();
    let dir_err = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .arg("--dump-first-nonblack-frame")
        .arg(&existing_dir)
        .output()
        .unwrap();
    assert!(!dir_err.status.success());
    assert!(stdout_text(&dir_err).is_empty());
    let dir_err_stderr = stderr_text(&dir_err);
    assert!(
        dir_err_stderr
            .contains("--dump-first-nonblack-frame path must name a file, not a directory"),
        "{dir_err_stderr}"
    );
    assert!(!dir_err_stderr.contains("panicked"), "{dir_err_stderr}");

    // 4. --stage map with both flags creates no dir/files and records false/null for both.
    let absent_dir = tmp.path().join("absent");
    let frame0_path = absent_dir.join("frame0.png");
    let nonblack_path = absent_dir.join("nonblack.png");
    let summary_path = tmp.path().join("map_both_summary.json");
    let map_run = app_command()
        .arg("--boot-probe")
        .arg(&archive)
        .args(["--stage", "map", "--dump-first-frame"])
        .arg(&frame0_path)
        .arg("--dump-first-nonblack-frame")
        .arg(&nonblack_path)
        .arg("--probe-summary-json")
        .arg(&summary_path)
        .output()
        .unwrap();
    assert!(
        map_run.status.success(),
        "map probe with both dump flags failed: {}",
        stderr_text(&map_run)
    );
    assert!(!frame0_path.exists());
    assert!(!nonblack_path.exists());
    assert!(!absent_dir.exists());
    let (raw, value) = parse_summary_json(&summary_path);
    assert_eq!(value["status"], "MAP_OK");
    assert_eq!(value["frames_presented"], 0);
    assert_eq!(value["first_frame_dumped"], false);
    assert!(value["first_frame_dimensions"].is_null());
    assert_eq!(value["first_nonblack_frame_dumped"], false);
    assert!(value["first_nonblack_frame_dimensions"].is_null());
    assert!(value["first_nonblack_frame_index"].is_null());
    assert!(!raw.contains(&tmp_display));
    assert!(!raw.contains("frame0.png"));
    assert!(!raw.contains("nonblack.png"));
}
