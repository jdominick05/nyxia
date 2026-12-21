//! Bundled 10-page clean-room `nyxia-bench.szvd` capability bench, headless
//! CLI runner, and privacy-safe hardware compatibility report generator.

mod bvh;
mod diagnostics;
mod dxil;
mod extra_pages;
mod gfx10;
mod pages;
mod runner;
mod session;
mod suite;
mod szvd;
mod types;

#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use bvh::build_bench_bvh_rt_nyxs;
#[allow(unused_imports)]
pub use dxil::build_bench_dxil_sm6;
#[allow(unused_imports)]
pub use extra_pages::{
    build_bench_cover_png, build_bench_dxil_sm66, build_bench_fsr4_fg_nyxs,
    build_bench_xbox_gdk_nyxs, build_gdk_stream_payload,
};
#[allow(unused_imports)]
pub use pages::{
    build_bench_compute_nyxs, build_bench_io_nyxs, build_bench_raster3d_nyxs,
    build_bench_temporal_nyxs, build_bench_textures_nyxs,
};
pub use session::run_bench_session_thread;
pub use suite::{run_bench_cli, run_bench_suite};
pub use szvd::{build_bench_szvd, is_bench_szvd_path, resolve_or_materialize_bench_szvd};
#[allow(unused_imports)]
pub use types::{
    BENCH_DISPLAY_TITLE, BENCH_HEIGHT, BENCH_IDENTITY_NAME, BENCH_SZVD_FILENAME, BENCH_WIDTH,
    BenchFeaturesReport, BenchPage, BenchPageReport, BenchSessionSettings, BenchSuiteReport,
};

#[cfg(test)]
use diagnostics::{compute_frame_timing_stats, normalize_stick_y};
