use super::*;
use std::path::Path;

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxil::compile_dxil_to_spirv;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::ShaderCache;
use nyxia_vfs::{SzvdReader, TitleVfs};

#[test]
fn all_ten_bench_shaders_compile_to_spirv_cleanly() {
    let cache = ShaderCache::new();
    let nyxs_shaders = [
        ("compute", build_bench_compute_nyxs()),
        ("raster3d", build_bench_raster3d_nyxs()),
        ("textures", build_bench_textures_nyxs()),
        ("temporal", build_bench_temporal_nyxs()),
        ("io", build_bench_io_nyxs()),
        ("bvh-rt", build_bench_bvh_rt_nyxs()),
        ("fsr4-fg", build_bench_fsr4_fg_nyxs()),
        ("xbox-gdk", build_bench_xbox_gdk_nyxs()),
    ];
    for (name, bytes) in nyxs_shaders {
        let spirv = cache
            .get_or_compile(&bytes, ShaderStage::Compute)
            .unwrap_or_else(|e| panic!("bench shader '{name}' failed gfx10-spv: {e}"));
        assert!(
            spirv.len() > 16,
            "bench shader '{name}' produced unexpectedly tiny SPIR-V"
        );
    }

    let dxil_bytes = build_bench_dxil_sm6();
    let nyrs_root_sig = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let dxil_spirv = compile_dxil_to_spirv(&dxil_bytes, ShaderStage::Compute, Some(&nyrs_root_sig))
        .expect("bench DXIL SM 6.0 shader compiles cleanly to SPIR-V 1.6");
    assert!(dxil_spirv.len() > 16);

    let sm66_bytes = build_bench_dxil_sm66();
    let sm66_rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::ResourceHeap,
        ],
        static_samplers: Vec::new(),
    };
    let sm66_spirv = compile_dxil_to_spirv(&sm66_bytes, ShaderStage::Compute, Some(&sm66_rs))
        .expect("bench DXIL SM 6.6 bindless shader compiles cleanly to SPIR-V 1.6");
    assert!(sm66_spirv.len() > 16);
}

#[test]
fn checked_in_nyxia_bench_szvd_opens_and_verifies_cleanly() {
    let repo_szvd = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("titles")
        .join(BENCH_SZVD_FILENAME);
    assert!(
        repo_szvd.is_file(),
        "missing checked-in {}",
        repo_szvd.display()
    );
    let reader = SzvdReader::open(&repo_szvd).expect("open checked-in nyxia-bench.szvd");
    reader
        .verify()
        .expect("verify BLAKE3 Merkle tree of checked-in nyxia-bench.szvd");
    assert!(reader.stat("MicrosoftGame.config").is_ok());
    assert!(reader.stat("assets/cover.png").is_ok());
    assert!(reader.stat("assets/gdk_stream.bin").is_ok());
    assert!(reader.stat("nyxia-bench.exe").is_ok());
    for page in BenchPage::ALL {
        assert!(
            reader.stat(page.nyxs_path()).is_ok(),
            "missing shader {} in nyxia-bench.szvd",
            page.nyxs_path()
        );
    }
}

#[test]
fn bench_report_json_and_markdown_are_privacy_safe() {
    let report = BenchSuiteReport {
        schema_version: 1,
        nyxia_version: "v0.1.0-alpha.1 (abc1234)".to_string(),
        os: "windows".to_string(),
        arch: "x86_64".to_string(),
        adapter_name: "AMD Radeon RX 7900 XTX".to_string(),
        vendor_id: 0x1002,
        device_id: 0x744C,
        api_version: "1.3".to_string(),
        driver_version: "24.1".to_string(),
        validation_requested: true,
        validation_active: true,
        features: BenchFeaturesReport {
            timeline_fences: true,
            dynamic_rendering: true,
            descriptor_buffers: true,
            mesh_shaders: false,
            placed_resources: true,
            fsr4_tier: "INT8 Compute".to_string(),
        },
        pages: vec![BenchPageReport {
            page: "bvh-rt".to_string(),
            status: "PASS".to_string(),
            render_size: [256, 256],
            display_size: [256, 256],
            frames: 1,
            warmup_frames: 0,
            median_frame_ms: 0.42,
            p95_frame_ms: 0.42,
            avg_frame_ms: 0.42,
            uncapped_fps: 2380.9,
            validation_errors: 0,
            readback_blake3: "0123456789abcdef0123456789abcdef".to_string(),
            png_filename: Some("bench_bvh_rt.png".to_string()),
        }],
    };
    let json = serde_json::to_string_pretty(&report).unwrap();
    let md = report.to_markdown();
    for text in [&json, &md] {
        assert!(!text.contains(":\\"));
        assert!(!text.contains(concat!("/", "Users", "/")));
        assert!(!text.contains(concat!("/", "home", "/")));
    }
    assert!(md.contains("v0.1.0-alpha.1 (abc1234)"));
    assert!(md.contains("AMD Radeon RX 7900 XTX"));
    assert!(md.contains("- **Validation:** `active (0 error(s))`"));
    assert!(md.contains("1-frame run is a functional/determinism smoke check"));
    assert!(
        md.contains(
            "| `bvh-rt` | PASS | 256x256 | 1 | 0.42 | 0.42 | 2380.9 | 0 | `0123456789ab` |"
        )
    );

    // When validation was requested but the layer isn't installed, report N/A instead of 0.
    let mut inactive = report.clone();
    inactive.validation_active = false;
    let inactive_md = inactive.to_markdown();
    assert!(
        inactive_md
            .contains("- **Validation:** `inactive (VK_LAYER_KHRONOS_validation not installed)`")
    );
    assert!(inactive_md.contains(
        "| `bvh-rt` | PASS | 256x256 | 1 | 0.42 | 0.42 | 2380.9 | N/A | `0123456789ab` |"
    ));

    // When validation was disabled, report disabled and N/A.
    let mut disabled = report;
    disabled.validation_requested = false;
    disabled.validation_active = false;
    let disabled_md = disabled.to_markdown();
    assert!(disabled_md.contains("- **Validation:** `disabled`"));
    assert!(disabled_md.contains("| N/A |"));
}

#[test]
fn frame_timing_stats_median_and_p95_ignore_outliers() {
    let mut samples = vec![0.50; 94];
    samples.extend([1.20, 1.40, 1.60, 1.80, 2.00, 25.0]);
    let (median, p95, avg, fps) = compute_frame_timing_stats(&samples);
    assert!((median - 0.50).abs() < 1e-6);
    assert!((p95 - 1.20).abs() < 1e-6);
    assert!(avg > median);
    assert!((fps - 2000.0).abs() < 1e-3);

    let (m_even, p95_even, _, _) = compute_frame_timing_stats(&[1.0, 3.0, 2.0, 4.0]);
    assert!((m_even - 2.5).abs() < 1e-6);
    assert!((p95_even - 4.0).abs() < 1e-6);
}

#[test]
fn stick_y_axis_maps_up_to_negative_screen_space_and_zero_is_positive() {
    assert!(normalize_stick_y(16384) < 0.0);
    assert!((normalize_stick_y(16384) + 0.5).abs() < 1e-6);
    assert!(normalize_stick_y(-32768) > 0.0);
    assert!((normalize_stick_y(-32768) - 1.0).abs() < 1e-6);
    assert_eq!(normalize_stick_y(0).to_bits(), 0.0f32.to_bits());
}
