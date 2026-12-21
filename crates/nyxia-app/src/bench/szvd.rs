use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as AnyhowContext, Result};
use nyxia_vfs::{SzvdOptions, SzvdWriter};

use crate::runtime::build_homebrew_guest_pe;

use super::bvh::build_bench_bvh_rt_nyxs;
use super::dxil::build_bench_dxil_sm6;
use super::extra_pages::{
    build_bench_cover_png, build_bench_dxil_sm66, build_bench_fsr4_fg_nyxs,
    build_bench_xbox_gdk_nyxs, build_gdk_stream_payload,
};
use super::pages::{
    build_bench_compute_nyxs, build_bench_io_nyxs, build_bench_raster3d_nyxs,
    build_bench_temporal_nyxs, build_bench_textures_nyxs,
};
use super::types::{BENCH_DISPLAY_TITLE, BENCH_IDENTITY_NAME, BENCH_SZVD_FILENAME, BenchPage};

/// Build the clean-room 10-page `nyxia-bench.szvd` archive at `dest_szvd`.
pub fn build_bench_szvd(dest_szvd: &Path) -> Result<()> {
    if let Some(parent) = dest_szvd.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir for {}", dest_szvd.display()))?;
    }
    let stage = std::env::temp_dir().join(format!(
        "nyxia-bench-stage-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(stage.join("assets"))?;
    fs::create_dir_all(stage.join("shaders"))?;

    let config_xml = format!(
        concat!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n",
            "<Game configVersion=\"1\">\n",
            "  <Identity Name=\"{id}\" Publisher=\"CN=Nyxia\" Version=\"0.1.0.0\"/>\n",
            "  <ExecutableList>\n",
            "    <Executable Name=\"nyxia-bench.exe\" TargetDeviceFamily=\"XboxScarlett\"/>\n",
            "  </ExecutableList>\n",
            "  <ShellVisuals DefaultDisplayName=\"{title}\" Square150x150Logo=\"assets\\cover.png\" Square44x44Logo=\"assets\\cover.png\"/>\n",
            "</Game>\n",
        ),
        id = BENCH_IDENTITY_NAME,
        title = BENCH_DISPLAY_TITLE,
    );
    fs::write(stage.join("MicrosoftGame.config"), config_xml)?;
    fs::write(
        stage.join("assets").join("cover.png"),
        build_bench_cover_png(),
    )?;
    fs::write(
        stage.join("assets").join("gdk_stream.bin"),
        build_gdk_stream_payload(),
    )?;
    fs::write(stage.join("nyxia-bench.exe"), build_homebrew_guest_pe())?;

    fs::write(
        stage.join(BenchPage::Compute.nyxs_path()),
        build_bench_compute_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::Raster3d.nyxs_path()),
        build_bench_raster3d_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::Textures.nyxs_path()),
        build_bench_textures_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::Temporal.nyxs_path()),
        build_bench_temporal_nyxs(),
    )?;
    fs::write(stage.join(BenchPage::Io.nyxs_path()), build_bench_io_nyxs())?;
    fs::write(
        stage.join(BenchPage::BvhRt.nyxs_path()),
        build_bench_bvh_rt_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::DxilSm6.nyxs_path()),
        build_bench_dxil_sm6(),
    )?;
    fs::write(
        stage.join(BenchPage::Fsr4Fg.nyxs_path()),
        build_bench_fsr4_fg_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::XboxGdk.nyxs_path()),
        build_bench_xbox_gdk_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::DxilSm66.nyxs_path()),
        build_bench_dxil_sm66(),
    )?;

    let res = SzvdWriter::pack_dir(&stage, dest_szvd, SzvdOptions::default());
    let _ = fs::remove_dir_all(&stage);
    res?;
    Ok(())
}

/// Locate an existing `titles/nyxia-bench.szvd` (beside the executable or in the
/// working directory) or auto-generate it cleanly into `<exe_dir>/titles/nyxia-bench.szvd`.
pub fn resolve_or_materialize_bench_szvd() -> Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let exe_candidate = dir.join("titles").join(BENCH_SZVD_FILENAME);
        if exe_candidate.is_file() {
            return Ok(exe_candidate);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cwd_candidate = cwd.join("titles").join(BENCH_SZVD_FILENAME);
        if cwd_candidate.is_file() {
            return Ok(cwd_candidate);
        }
    }

    let dest = if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dir.join("titles").join(BENCH_SZVD_FILENAME)
    } else {
        PathBuf::from("titles").join(BENCH_SZVD_FILENAME)
    };
    build_bench_szvd(&dest)?;
    Ok(dest)
}

/// Return `true` if a library `.szvd` path corresponds to `nyxia-bench.szvd`.
#[must_use]
pub fn is_bench_szvd_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(BENCH_SZVD_FILENAME))
}
