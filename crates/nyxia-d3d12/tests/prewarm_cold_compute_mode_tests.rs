use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;
use nyxia_d3d12::device::create_device;
use nyxia_d3d12::trace::snapshot_gpu_execution_milestones;

#[test]
fn cold_compute_mode_gauge_tracks_device_setters_and_survives_saturating_sub() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);

    // Default AUTO when `NYXIA_PREWARM_COLD_COMPUTE` is unset.
    if std::env::var_os("NYXIA_PREWARM_COLD_COMPUTE").is_none() {
        assert_eq!(
            snapshot_gpu_execution_milestones()
                .pso
                .prewarm_cold_compute_mode,
            0
        );
    }

    dev.state.set_prewarm_cold_compute(false);
    let off = snapshot_gpu_execution_milestones().pso;
    assert_eq!(off.prewarm_cold_compute_mode, 1);
    assert_eq!(off.saturating_sub(off).prewarm_cold_compute_mode, 1);

    dev.state.set_prewarm_cold_compute(true);
    let on = snapshot_gpu_execution_milestones().pso;
    assert_eq!(on.prewarm_cold_compute_mode, 2);
    // Gauge keeps `self` rather than subtracting baseline.
    assert_eq!(on.saturating_sub(off).prewarm_cold_compute_mode, 2);
    assert_eq!(on.saturating_sub(on).prewarm_cold_compute_mode, 2);
}
