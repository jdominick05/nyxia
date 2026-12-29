//! Clean-room Win64 DXGI COM objects (`IDXGIFactory4`, `IDXGIAdapter1`, `IDXGISwapChain3`)
//! and cross-platform [`FrameSink`] / [`PresentedFrame`] presentation bridge.

mod adapter;
mod factory;
mod frame_sink;
mod present_ring;
mod readback;
mod stubs;
mod swapchain;
mod swapchain_vtable;
mod types;

#[cfg(test)]
mod tests;

pub use adapter::{AdapterState, IDXGIAdapter1, IDXGIAdapter1Vtbl};
pub use factory::{FactoryState, IDXGIFactory4, IDXGIFactory4Vtbl, create_dxgi_factory4};
pub(crate) use frame_sink::QUIET_PRESENT_PACE;
pub use frame_sink::{
    FrameSink, FrameSinkMilestone, FrameSinkReadbackGuard, PresentedFrame, frame_has_nonblack_rgb,
};
pub use present_ring::{
    PRESENT_INTERVAL_RING_CAPACITY, PresentIntervalCursor, PresentIntervalDrain,
    PresentIntervalRing,
};
#[allow(unused_imports)]
pub(crate) use readback::{
    AsyncReadbackRing, HarvestedReadbackFrame, READBACK_RING_SLOTS, StagingReadback,
    compute_readback_layout, make_ring_flusher,
};
pub use swapchain::{IDXGISwapChain3, SwapChainState};
pub use swapchain_vtable::IDXGISwapChain3Vtbl;
pub use types::{
    DXGI_ADAPTER_DESC1, DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_ERROR_NOT_FOUND, DXGI_MODE_DESC,
    DXGI_RATIONAL, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, LUID,
};
