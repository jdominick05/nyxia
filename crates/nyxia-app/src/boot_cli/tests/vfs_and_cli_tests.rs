use super::TRACE_TEST_LOCK;
use super::build_synthetic_pe;
use crate::boot_cli::vfs::{
    MAX_CONFIG_BYTES, parse_microsoft_game_config_executable, read_vfs_text,
};
use crate::boot_cli::*;
use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootFaultSummary, BootGpuMilestonesSummary,
    BootHleSummary, BootProbeStatus, BootProbeSummary, BootVerbosity, FssmShaderCompilationSummary,
    GpuRuntimeKind, UploadFlushSummary, render_boot_probe_stdout,
};
use nyxia_hle::pe::IMAGE_DIRECTORY_ENTRY_IMPORT;
use nyxia_vfs::{SzvdOptions, SzvdWriter};
use std::path::Path;

#[test]
fn parse_microsoft_game_config_handles_quotes_and_case() {
    let xml_double = r#"<Game><ExecutableList><Executable Name="bin\GameMain.exe" TargetDeviceFamily="Xbox"/></ExecutableList></Game>"#;
    assert_eq!(
        parse_microsoft_game_config_executable(xml_double).as_deref(),
        Some(r"bin\GameMain.exe")
    );

    let xml_single = r#"<Game><executable id='main' name='sub/app.exe' /></Game>"#;
    assert_eq!(
        parse_microsoft_game_config_executable(xml_single).as_deref(),
        Some("sub/app.exe")
    );
}

#[test]
fn audit_and_dry_run_boot_cover_siblings_delay_pdata_and_blocked_vs_ready() {
    let tmp = std::env::temp_dir().join(format!("nyxia-boot-cli-test-{}", std::process::id()));
    let src_dir = tmp.join("src");
    let bin_dir = src_dir.join("bin");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&bin_dir).unwrap();

    // Sibling DLL: exports SibInit, imports kernel32!GetCurrentThreadId (resolved) + missing!SibMissing
    let sib_dll = build_synthetic_pe(
        true,
        &["SibInit"],
        &[
            ("kernel32.dll", &["GetCurrentThreadId"]),
            ("missing_dep.dll", &["SibMissing"]),
        ],
        &[],
        1,
    );
    std::fs::write(bin_dir.join("sib.dll"), &sib_dll).unwrap();

    // Ready EXE (no missing eager imports): imports sib!SibInit + kernel32!ExitProcess, delay-loads d3d12!D3D12CreateDevice, 2 .pdata entries
    let ready_exe = build_synthetic_pe(
        false,
        &[],
        &[
            ("sib.dll", &["SibInit"]),
            ("kernel32.dll", &["ExitProcess"]),
        ],
        &[("d3d12.dll", &["D3D12CreateDevice"])],
        2,
    );
    std::fs::write(bin_dir.join("ready.exe"), &ready_exe).unwrap();

    // Blocked EXE: imports kernel32!MissingKernelSym
    let blocked_exe = build_synthetic_pe(
        false,
        &[],
        &[("kernel32.dll", &["MissingKernelSym"])],
        &[],
        1,
    );
    std::fs::write(bin_dir.join("blocked.exe"), &blocked_exe).unwrap();

    // MicrosoftGame.config pointing to bin\ready.exe
    std::fs::write(
        src_dir.join("MicrosoftGame.config"),
        r#"<?xml version="1.0" encoding="utf-8"?><Game><ExecutableList><Executable Name="bin\ready.exe"/></ExecutableList></Game>"#,
    )
    .unwrap();

    let szvd_path = tmp.join("title.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    // 1. Audit report includes executables, sibling DLLs, delay-load, and deduplicated missing symbols.
    let audit_report = run_audit_imports(&szvd_path).unwrap();
    assert!(audit_report.contains("SZVD Import Audit:"));
    assert!(audit_report.contains("2 executable(s), 1 bundled sibling DLL(s)"));
    assert!(audit_report.contains("bin/sib.dll"));
    assert!(audit_report.contains("[delay-load]"));
    assert!(audit_report.contains("Deduplicated Missing Symbols:"));
    assert!(audit_report.contains("missing_dep!SibMissing (x1)"));
    assert!(audit_report.contains("kernel32!MissingKernelSym (x1)"));

    // 2. Dry-run boot auto-detects bin/ready.exe via MicrosoftGame.config, but sib.dll has missing eager import -> BLOCKED.
    let plan_auto = run_dry_run_boot(&szvd_path, None).unwrap();
    assert!(plan_auto.contains("Entry Executable: bin/ready.exe (ready.exe)"));
    assert!(plan_auto.contains("DllMain Init Order: sib"));
    assert!(plan_auto.contains("pdata=2"));
    assert!(plan_auto.contains("BLOCKED (1 missing eager import(s))"));
    assert!(plan_auto.contains("delay-load: fully resolved"));

    // 3. Dry-run boot with --entry override to a standalone ready executable.
    let ready_only_dir = tmp.join("ready_only");
    std::fs::create_dir_all(&ready_only_dir).unwrap();
    let sib_clean = build_synthetic_pe(
        true,
        &["SibInit"],
        &[("kernel32.dll", &["GetCurrentThreadId"])],
        &[],
        1,
    );
    std::fs::write(ready_only_dir.join("sib.dll"), &sib_clean).unwrap();
    std::fs::write(ready_only_dir.join("app.exe"), &ready_exe).unwrap();
    std::fs::write(ready_only_dir.join("other.exe"), &blocked_exe).unwrap();
    let ready_szvd = tmp.join("ready.szvd");
    SzvdWriter::pack_dir(&ready_only_dir, &ready_szvd, SzvdOptions::default()).unwrap();

    let plan_override = run_dry_run_boot(&ready_szvd, Some("app.exe")).unwrap();
    assert!(plan_override.contains("Entry Executable: app.exe (app.exe)"));
    assert!(plan_override.contains("Status: READY (all eager imports resolved)"));
    assert!(plan_override.contains("DllMain Init Order: sib"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn pr73_fixes_cap_config_skip_comments_try_all_exes_and_scope_search_dirs() {
    let tmp = std::env::temp_dir().join(format!("nyxia-pr73-fix-test-{}", std::process::id()));
    let src_dir = tmp.join("src");
    let bin_dir = src_dir.join("bin");
    let nested_dir = src_dir.join("nested").join("shadow");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&bin_dir).unwrap();
    std::fs::create_dir_all(&nested_dir).unwrap();

    let exe_bytes = build_synthetic_pe(false, &[], &[], &[], 1);
    std::fs::write(bin_dir.join("second.exe"), &exe_bytes).unwrap();
    std::fs::write(src_dir.join("root_app.exe"), &exe_bytes).unwrap();

    // 1. XML comments are skipped and missing first <Executable> falls back to second <Executable>.
    let config_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Game>
  <!-- <Executable Name="bin\commented_out.exe"/> -->
  <ExecutableList>
<Executable Name="bin\missing_first.exe"/>
<Executable Name="bin\second.exe"/>
  </ExecutableList>
</Game>"#;
    std::fs::write(src_dir.join("MicrosoftGame.config"), config_xml).unwrap();

    let szvd_path = tmp.join("pr73.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();
    let vfs = SzvdReader::open(&szvd_path).unwrap();
    let all_files = collect_vfs_files_sorted(&vfs).unwrap();
    let resolved = resolve_entry_executable(&vfs, &all_files, None).unwrap();
    assert_eq!(resolved, "bin/second.exe");

    // 2. collect_search_dirs only includes entry_dir (empty for root, "bin" for bin/second.exe).
    assert!(collect_search_dirs("root_app.exe").is_empty());
    assert_eq!(
        collect_search_dirs("bin/second.exe"),
        vec!["bin".to_string()]
    );

    // 3. Oversized MicrosoftGame.config (> 512 KiB) is rejected cleanly without OOM.
    let big_dir = tmp.join("big");
    std::fs::create_dir_all(&big_dir).unwrap();
    std::fs::write(
        big_dir.join("MicrosoftGame.config"),
        vec![b' '; MAX_CONFIG_BYTES + 1],
    )
    .unwrap();
    std::fs::write(big_dir.join("fallback.exe"), &exe_bytes).unwrap();
    let big_szvd = tmp.join("big.szvd");
    SzvdWriter::pack_dir(&big_dir, &big_szvd, SzvdOptions::default()).unwrap();
    let big_vfs = SzvdReader::open(&big_szvd).unwrap();
    assert!(read_vfs_text(&big_vfs, "MicrosoftGame.config").is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

fn map_probe_cli_options<'a>(
    archive: &'a Path,
    verbosity: BootVerbosity,
    trace_hle: bool,
    summary_json: Option<&'a Path>,
    d3d12_trace_enabled: bool,
) -> BootProbeCliOptions<'a> {
    BootProbeCliOptions {
        path: archive,
        entry: None,
        stage: BootStage::Map,
        timeout_ms: 5000,
        device: None,
        validation: false,
        trace_hle,
        verbosity,
        summary_json,
        d3d12_trace_enabled,
        dump_first_frame: None,
        dump_first_nonblack_frame: None,
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: None,
        shader_cache: None,
        save_dir: None,
        debug_channel: None,
    }
}

#[test]
fn boot_probe_cli_map_summary_and_verbosity() {
    // One of the probes here traces HLE calls, which empties the process's ring of them.
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-cli-map-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    let mut pe = build_synthetic_pe(false, &[], &[], &[], 2);
    // Use a unique 64 KiB-aligned high ImageBase so concurrent synthetic-entry tests
    // mapping images at the default 0x0000_0001_4000_0000 base cannot force relocation and
    // make the two map reports differ only in mapped base addresses.
    pe[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0003_0000_0000u64.to_le_bytes());
    std::fs::write(src_dir.join("app.exe"), &pe).unwrap();
    let szvd_path = tmp.join("map_cli.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    // 1. Normal + summary path: stdout equals the legacy run_boot_probe report byte-for-byte.
    let normal_json_path = tmp.join("out").join("normal.json");
    let normal_opts = map_probe_cli_options(
        &szvd_path,
        BootVerbosity::Normal,
        false,
        Some(&normal_json_path),
        false,
    );
    let mut normal_out = Vec::<u8>::new();
    run_boot_probe_cli(&normal_opts, &mut normal_out).unwrap();
    let normal_text = String::from_utf8(normal_out).unwrap();
    let legacy =
        run_boot_probe(&szvd_path, None, BootStage::Map, 5000, None, false, false).unwrap();
    assert_eq!(normal_text, legacy);
    assert!(normal_text.contains("Boot Probe (Stage: map):"));

    let raw_json = std::fs::read_to_string(&normal_json_path).unwrap();
    assert!(raw_json.ends_with('\n'));
    let value: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["stage"], "map");
    assert_eq!(value["status"], "MAP_OK");
    assert!(value["exit_code"].is_null());
    assert_eq!(value["timeout_ms"], 5000);
    assert!(value["elapsed_ms"].is_u64());
    assert_eq!(value["entry"], "app.exe");
    assert_eq!(value["gpu_runtime"], "skipped_map_stage");
    assert_eq!(value["faults"]["host_fault_logs"], 0);
    assert_eq!(value["faults"]["guest_faults"], 0);
    assert_eq!(value["faults"]["guest_breakpoints"], 0);
    assert_eq!(value["hle"]["trace_requested"], false);
    assert!(value["hle"]["recent_calls_retained"].is_u64());
    assert!(value["hle"]["recent_calls_retained"].as_u64().unwrap() <= 256);
    assert_eq!(value["d3d12"]["trace_enabled"], false);
    assert_eq!(value["frames_presented"], 0);
    assert_eq!(value["first_frame_dumped"], false);
    assert!(value["first_frame_dimensions"].is_null());
    assert_eq!(value["gpu_milestones"]["successful_compute_psos"], 0);
    assert_eq!(value["gpu_milestones"]["successful_graphics_psos"], 0);
    assert_eq!(value["gpu_milestones"]["compute_dispatches"], 0);
    assert_eq!(value["gpu_milestones"]["draw_calls"], 0);
    assert_eq!(value["gpu_milestones"]["command_list_submissions"], 0);
    assert_eq!(value["gpu_milestones"]["completed_gpu_submissions"], 0);
    assert_eq!(value["gpu_milestones"]["presented_frames"], 0);
    assert_eq!(value["gpu_milestones"]["draw_calls_attempted"], 0);
    assert_eq!(value["gpu_milestones"]["draw_calls_rejected"], 0);
    assert_eq!(value["gpu_milestones"]["compute_dispatches_attempted"], 0);
    assert_eq!(value["gpu_milestones"]["compute_dispatches_rejected"], 0);
    assert_eq!(value["gpu_milestones"]["execute_indirect_calls"], 0);
    assert_eq!(value["gpu_milestones"]["render_target_clears"], 0);
    assert_eq!(value["gpu_milestones"]["cmdlist_close_errors"], 0);
    assert_eq!(value["gpu_milestones"]["cmdlist_reset_errors"], 0);
    let tmp_str = tmp.to_string_lossy();
    assert!(!raw_json.contains(tmp_str.as_ref()));
    assert!(!raw_json.contains("map_cli.szvd"));
    assert!(!raw_json.contains(".szvd"));

    // 2. Quiet: exactly one [nyxia-boot] line with no report body.
    let quiet_opts = map_probe_cli_options(&szvd_path, BootVerbosity::Quiet, false, None, false);
    let mut quiet_out = Vec::<u8>::new();
    run_boot_probe_cli(&quiet_opts, &mut quiet_out).unwrap();
    let quiet_text = String::from_utf8(quiet_out).unwrap();
    let quiet_prefix = "[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms=";
    assert!(quiet_text.starts_with(quiet_prefix), "{quiet_text}");
    assert!(quiet_text.ends_with('\n'), "{quiet_text}");
    assert_eq!(quiet_text.lines().count(), 1);
    assert!(!quiet_text.contains("Boot Probe"), "{quiet_text}");
    let elapsed_token = quiet_text
        .trim_end_matches('\n')
        .rsplit(' ')
        .next()
        .unwrap();
    let elapsed_value = elapsed_token.strip_prefix("elapsed_ms=").unwrap();
    assert!(elapsed_value.parse::<u64>().is_ok(), "{quiet_text}");

    // 3. Verbose: full report verbatim plus one appended diagnostic footer line.
    let verbose_opts =
        map_probe_cli_options(&szvd_path, BootVerbosity::Verbose, false, None, false);
    let mut verbose_out = Vec::<u8>::new();
    run_boot_probe_cli(&verbose_opts, &mut verbose_out).unwrap();
    let verbose_text = String::from_utf8(verbose_out).unwrap();
    assert!(verbose_text.starts_with(&legacy), "{verbose_text}");
    assert!(verbose_text.ends_with('\n'), "{verbose_text}");
    assert_eq!(verbose_text.matches("[nyxia-boot] diagnostic").count(), 1);
    let diagnostic_line = verbose_text.lines().last().unwrap();
    assert!(
        diagnostic_line.starts_with(
            "[nyxia-boot] diagnostic stage=map status=MAP_OK timeout_ms=5000 elapsed_ms="
        ),
        "{diagnostic_line}"
    );
    assert!(
        diagnostic_line.contains(
            "gpu_runtime=skipped_map_stage host_fault_logs=0 guest_faults=0 guest_breakpoints=0 d3d12_trace_enabled=false hle_trace_requested=false hle_recent_calls_retained="
        ),
        "{diagnostic_line}"
    );
    assert!(
        diagnostic_line.contains("frames_presented=0 first_frame_dumped=false"),
        "{diagnostic_line}"
    );
    assert!(
        !verbose_text.contains("Recent HLE Calls:"),
        "{verbose_text}"
    );

    // 4. Pure bools flow into JSON without mutating process env.
    let flags_json_path = tmp.join("flags.json");
    let flags_opts = map_probe_cli_options(
        &szvd_path,
        BootVerbosity::Normal,
        true,
        Some(&flags_json_path),
        true,
    );
    let mut flags_out = Vec::<u8>::new();
    run_boot_probe_cli(&flags_opts, &mut flags_out).unwrap();
    let flags_raw = std::fs::read_to_string(&flags_json_path).unwrap();
    let flags_value: serde_json::Value = serde_json::from_str(&flags_raw).unwrap();
    assert_eq!(flags_value["d3d12"]["trace_enabled"], true);
    assert_eq!(flags_value["hle"]["trace_requested"], true);
    let retained = flags_value["hle"]["recent_calls_retained"]
        .as_u64()
        .unwrap();
    assert!(retained <= 256, "retained out of range: {retained}");

    // 5. Bad summary path (parent is a regular file): error, no stdout, no target file.
    let blocker = tmp.join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    let bad_summary_path = blocker.join("out.json");
    let bad_opts = map_probe_cli_options(
        &szvd_path,
        BootVerbosity::Normal,
        false,
        Some(&bad_summary_path),
        false,
    );
    let mut bad_out = Vec::<u8>::new();
    let err = run_boot_probe_cli(&bad_opts, &mut bad_out).unwrap_err();
    assert!(bad_out.is_empty());
    assert!(!bad_summary_path.exists());
    assert!(!err.to_string().is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn boot_probe_cli_error_path_quiet_emits_line_even_when_json_write_fails() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-cli-error-json-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let missing_archive = tmp.join("missing.szvd");
    let blocker = tmp.join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    let bad_json_path = blocker.join("summary.json");
    let opts = BootProbeCliOptions {
        path: &missing_archive,
        entry: None,
        stage: BootStage::Map,
        timeout_ms: 5000,
        device: None,
        validation: false,
        trace_hle: false,
        verbosity: BootVerbosity::Quiet,
        summary_json: Some(&bad_json_path),
        d3d12_trace_enabled: false,
        dump_first_frame: None,
        dump_first_nonblack_frame: None,
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: None,
        shader_cache: None,
        save_dir: None,
        debug_channel: None,
    };
    let mut out = Vec::<u8>::new();
    let err = run_boot_probe_cli(&opts, &mut out).unwrap_err();
    let stdout = String::from_utf8(out).unwrap();
    assert!(
        stdout.starts_with("[nyxia-boot] stage=map status=ERROR timeout_ms=5000 elapsed_ms="),
        "{stdout}"
    );
    assert!(stdout.ends_with('\n'), "{stdout}");
    assert_eq!(stdout.lines().count(), 1, "{stdout}");
    let elapsed = stdout
        .trim_end_matches('\n')
        .rsplit(' ')
        .next()
        .unwrap()
        .strip_prefix("elapsed_ms=")
        .unwrap();
    assert!(elapsed.parse::<u64>().is_ok(), "{stdout}");
    assert!(!bad_json_path.exists());
    let debug = format!("{err:?}");
    assert!(debug.contains("open .szvd"), "probe cause lost: {debug}");
    assert!(
        debug.contains("also failed to write --probe-summary-json"),
        "json write failure context missing: {debug}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn boot_probe_cli_error_path_preserves_probe_cause_when_quiet_stdout_write_fails() {
    struct FailingWriter;
    impl std::io::Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("simulated stdout write failure"))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-cli-error-stdout-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let missing_archive = tmp.join("missing.szvd");
    let opts = BootProbeCliOptions {
        path: &missing_archive,
        entry: None,
        stage: BootStage::Map,
        timeout_ms: 5000,
        device: None,
        validation: false,
        trace_hle: false,
        verbosity: BootVerbosity::Quiet,
        summary_json: None,
        d3d12_trace_enabled: false,
        dump_first_frame: None,
        dump_first_nonblack_frame: None,
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: None,
        shader_cache: None,
        save_dir: None,
        debug_channel: None,
    };
    let mut writer = FailingWriter;
    let err = run_boot_probe_cli(&opts, &mut writer).unwrap_err();
    let debug = format!("{err:?}");
    assert!(debug.contains("open .szvd"), "probe cause lost: {debug}");
    assert!(
        debug.contains("quiet --boot-probe summary line"),
        "stdout write failure context missing: {debug}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn boot_probe_cli_entry_exited_summary_json() {
    let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-probe-cli-entry-test-{}",
        std::process::id()
    ));
    let src_dir = tmp.join("src");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&src_dir).unwrap();

    // Synthetic app.exe imports kernel32!GetModuleHandleW, calls it, then returns exit code 42.
    // Entry at RVA 0x1000 (file 0x200):
    //   48 83 EC 28        sub rsp, 0x28
    //   31 C9              xor ecx, ecx
    //   FF 15 <disp32>     call qword ptr [rip + disp32] ; GetModuleHandleW(NULL)
    //   48 83 C4 28        add rsp, 0x28
    //   B8 2A 00 00 00     mov eax, 42
    //   C3                 ret
    let mut exe = build_synthetic_pe(
        false,
        &[],
        &[("KERNEL32.dll", &["GetModuleHandleW"])],
        &[],
        1,
    );
    let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
    let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
    let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());
    let disp32 = (iat_rva as i32) - 0x100C;
    exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
    exe[0x208..0x20C].copy_from_slice(&disp32.to_le_bytes());
    exe[0x20C..0x215].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xB8, 0x2A, 0x00, 0x00, 0x00]);
    exe[0x215] = 0xC3;

    std::fs::write(src_dir.join("app.exe"), &exe).unwrap();
    let szvd_path = tmp.join("entry_cli.szvd");
    SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

    let summary_path = tmp.join("entry_summary.json");
    let opts = BootProbeCliOptions {
        path: &szvd_path,
        entry: None,
        stage: BootStage::Entry,
        timeout_ms: 5000,
        device: None,
        validation: false,
        trace_hle: true,
        verbosity: BootVerbosity::Quiet,
        summary_json: Some(&summary_path),
        d3d12_trace_enabled: false,
        dump_first_frame: None,
        dump_first_nonblack_frame: None,
        dump_last_frame: None,
        dump_frame_at: &[],
        pipeline_cache: None,
        shader_cache: None,
        save_dir: None,
        debug_channel: None,
    };
    let mut out = Vec::<u8>::new();
    run_boot_probe_cli(&opts, &mut out).unwrap();
    let quiet_text = String::from_utf8(out).unwrap();
    assert!(
        quiet_text.starts_with(
            "[nyxia-boot] stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms="
        ),
        "{quiet_text}"
    );
    assert!(quiet_text.ends_with('\n'), "{quiet_text}");
    assert_eq!(quiet_text.lines().count(), 1);
    let elapsed_token = quiet_text
        .trim_end_matches('\n')
        .rsplit(' ')
        .next()
        .unwrap();
    assert!(
        elapsed_token
            .strip_prefix("elapsed_ms=")
            .unwrap()
            .parse::<u64>()
            .is_ok(),
        "{quiet_text}"
    );

    let raw_json = std::fs::read_to_string(&summary_path).unwrap();
    assert!(raw_json.ends_with('\n'));
    let value: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["stage"], "entry");
    assert_eq!(value["status"], "EXITED");
    assert_eq!(value["exit_code"], 42);
    assert_eq!(value["timeout_ms"], 5000);
    assert_eq!(value["entry"], "app.exe");
    let gpu = value["gpu_runtime"].as_str().unwrap();
    assert!(gpu == "vulkan_1_3" || gpu == "cpu_only_hle", "{gpu}");
    assert_eq!(value["hle"]["trace_requested"], true);
    assert!(value["hle"]["recent_calls_retained"].as_u64().unwrap() >= 1);
    assert_eq!(value["faults"]["host_fault_logs"], 0);
    assert_eq!(value["faults"]["guest_faults"], 0);
    assert_eq!(value["faults"]["guest_breakpoints"], 0);
    assert_eq!(value["d3d12"]["trace_enabled"], false);
    assert_eq!(value["frames_presented"], 0);
    assert_eq!(value["first_frame_dumped"], false);
    assert!(value["first_frame_dimensions"].is_null());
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
        assert!(value["gpu_milestones"][key].is_u64(), "missing {key}");
    }
    for key in [
        "submit_flush_us",
        "unmap_flush_us",
        "worst_flush_us",
        "worst_flush_bytes",
        "worst_flush_buffers",
        "worst_single_buffer_bytes",
    ] {
        assert!(
            value["upload_flush"][key].is_u64(),
            "missing upload_flush.{key}"
        );
    }
    assert_eq!(
        value["upload_flush"]["latency_buckets"]
            .as_array()
            .expect("upload_flush.latency_buckets array")
            .len(),
        6
    );
    assert!(value["resource_memory_profile"]["buffers_created"].is_u64());
    for kind in [
        "draw",
        "draw_indexed",
        "dispatch",
        "dispatch_mesh",
        "dispatch_rays",
        "xbox_ext",
        "unknown",
    ] {
        assert!(
            value["execute_indirect"][kind]["recorded"].is_u64(),
            "missing execute_indirect.{kind}.recorded"
        );
        assert!(
            value["execute_indirect"][kind]["rejected"].is_u64(),
            "missing execute_indirect.{kind}.rejected"
        );
    }
    assert!(value["xbox_cmdlist_ext_slots"].is_array());
    assert!(value["dstorage"]["status_enqueued"].is_u64());
    assert!(value["dstorage"]["bcpack_modes"].is_array());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn boot_probe_summary_status_mapping_renders_all_terminal_states() {
    // Cross-platform status/stage/serde checks (no GPU).
    for (stage, stage_str) in [
        (BootStage::Map, "map"),
        (BootStage::Init, "init"),
        (BootStage::Entry, "entry"),
    ] {
        assert_eq!(stage.as_str(), stage_str);
        assert_eq!(serde_json::to_value(stage).unwrap(), stage_str);
    }

    let build = |stage, status, exit_code, gpu_runtime| BootProbeSummary {
        schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
        stage,
        status,
        exit_code,
        timeout_ms: 5000,
        elapsed_ms: 17,
        entry: Some("app.exe".to_string()),
        gpu_runtime,
        faults: BootFaultSummary::default(),
        hle: BootHleSummary {
            trace_requested: false,
            recent_calls_retained: 0,
        },
        d3d12: BootD3d12Summary {
            trace_enabled: false,
        },
        frames_presented: 0,
        first_frame_dumped: false,
        first_frame_dimensions: None,
        first_nonblack_frame_dumped: false,
        first_nonblack_frame_dimensions: None,
        first_nonblack_frame_index: None,
        last_frame_dumped: false,
        last_frame_dimensions: None,
        last_frame_index: None,
        frame_at_dumps: Vec::new(),
        gpu_milestones: BootGpuMilestonesSummary::default(),
        host_resources: None,
        fssm_shader_compilation: FssmShaderCompilationSummary::default(),
        upload_flush: UploadFlushSummary::default(),
        resource_memory_profile: crate::boot_summary::ResourceMemoryProfileSummary::default(),
        execute_indirect: crate::boot_summary::ExecuteIndirectSummary::default(),
        xbox_cmdlist_ext_slots: Vec::new(),
        dstorage: crate::boot_summary::DStorageSummary::default(),
        pipeline_cache: None,
        shader_cache: None,
        vk_pipeline_feedback: None,
        time_to_first_3d: None,
        phase_timers: None,
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_validation: None,
        bvh_traversal_validate: None,
        frame_time_stats: None,
        rebar_allocator: None,
        rebar_d3d12: None,
        shadow_slabs_by_origin: None,
        vram_residency: None,
        shadow_ownership: None,
        same_root_signature_sets: None,
        direct_mesh_dispatch: None,
        guest_cpu: None,
        console_model: None,
        pso_lead_time: None,
        memory_ledger: None,
        frame_cost: None,
    };

    let init = build(
        BootStage::Init,
        BootProbeStatus::InitOk,
        None,
        GpuRuntimeKind::Vulkan13,
    );
    assert_eq!(
        render_boot_probe_stdout("report", &init, BootVerbosity::Quiet),
        "[nyxia-boot] stage=init status=INIT_OK timeout_ms=5000 elapsed_ms=17\n"
    );
    assert_eq!(serde_json::to_value(&init).unwrap()["status"], "INIT_OK");

    let exited = build(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(7),
        GpuRuntimeKind::CpuOnlyHle,
    );
    assert_eq!(
        render_boot_probe_stdout("report", &exited, BootVerbosity::Quiet),
        "[nyxia-boot] stage=entry status=EXITED exit_code=7 timeout_ms=5000 elapsed_ms=17\n"
    );
    let exited_json = serde_json::to_value(&exited).unwrap();
    assert_eq!(exited_json["status"], "EXITED");
    assert_eq!(exited_json["exit_code"], 7);

    let timeout = build(
        BootStage::Entry,
        BootProbeStatus::Timeout,
        None,
        GpuRuntimeKind::CpuOnlyHle,
    );
    assert!(serde_json::to_value(&timeout).unwrap()["exit_code"].is_null());
    assert_eq!(
        render_boot_probe_stdout("report", &timeout, BootVerbosity::Verbose),
        "report\n[nyxia-boot] diagnostic stage=entry status=TIMEOUT timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=0 guest_faults=0 guest_breakpoints=0 d3d12_trace_enabled=false hle_trace_requested=false hle_recent_calls_retained=0 frames_presented=0 first_frame_dumped=false\n"
    );

    let error = BootProbeSummary::error(BootStage::Entry, 5000, 17, false, true);
    let error_json = serde_json::to_value(&error).unwrap();
    assert_eq!(error_json["status"], "ERROR");
    assert_eq!(error_json["gpu_runtime"], "unknown");
    assert!(error_json["exit_code"].is_null());
    assert!(error_json["entry"].is_null());
    assert_eq!(error_json["d3d12"]["trace_enabled"], true);
    assert_eq!(
        render_boot_probe_stdout("report", &error, BootVerbosity::Quiet),
        "[nyxia-boot] stage=entry status=ERROR timeout_ms=5000 elapsed_ms=17\n"
    );
}
