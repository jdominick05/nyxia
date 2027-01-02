//! Clean-room guest PE32+ runtime launcher, retail import diagnostics,
//! and built-in D3D12 + GFX10.3 homebrew demo.

mod cache;
mod context;
mod homebrew;
mod launch;
mod rebar;
mod session;

#[cfg(test)]
mod shadow_reconcile_bench;
#[cfg(test)]
pub(crate) mod tests;

#[allow(unused_imports)]
pub use homebrew::{DEMO_HEIGHT, DEMO_WIDTH, build_homebrew_compute_nyxs, build_homebrew_guest_pe};
#[allow(unused_imports)]
pub use launch::{LaunchSession, PeImportDiagnostics, RuntimeState};
pub use session::run_homebrew_demo_cli;

#[allow(unused_imports)]
pub(crate) use cache::CacheSaverSlots;
#[allow(unused_imports)]
pub(crate) use context::{
    DStorageWriteNotifierGuard, OsDirtyPageTracker, build_d3d12_runtime_context,
    install_dstorage_write_notifier, install_rebar_context_wiring, kernel_allocation_origin_query,
    kernel_guest_memory_pinner, kernel_guest_resource_allocator, kernel_virtual_allocation_query,
};
pub(crate) use launch::LaunchSessionTelemetry;
#[allow(unused_imports)]
pub(crate) use rebar::{
    DEFAULT_REBAR_BUDGET_MB, DEFAULT_REBAR_MIN_BYTES, DEFAULT_REBAR_MIN_HEADROOM_BYTES,
    DeferredRetirementHook, REBAR_ALLOC_ENV, REBAR_BUDGET_MB_ENV, REBAR_MIN_BYTES_ENV,
    REBAR_MODE_ENV, RebarAllocatorStatsSnapshot, RebarConfig, RebarGpuHeapAllocator, RebarSlabInfo,
    RebarSlabTable, maybe_install_rebar_allocator,
};
pub(crate) use session::extract_raw_vk_instance;

#[cfg(test)]
use cache::SessionHostShutdownGuard;
#[cfg(test)]
use context::{TempDir, TrackedPresenterHost, try_create_native_presenter};
#[cfg(test)]
use homebrew::build_homebrew_szvd;
#[cfg(test)]
use launch::frame_cap_to_u8;
#[cfg(test)]
use session::{
    ensure_guest_stack_guarantee, inspect_unresolved_imports, resolve_guest_executable,
    run_session_with_host,
};
