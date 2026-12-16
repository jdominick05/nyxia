//! Clean-room Win64 COM & D3D12-family bridge backed by public MIT Gantry (`HostGpu` + `gfx10-spv`).
//!
//! This crate provides:
//! - [`com`]: `#[repr(C)]` `extern "win64"` COM vtable ABI (`GUID`, `HRESULT`, `ComObject`, `ComPtr`).
//! - [`shader`]: Raw SPIR-V and clean-room `NYXS` GFX10.3 shader package compilation via `gfx10-spv` with BLAKE3 caching.
//! - [`types`]: Clean-room D3D12 POD structs, enums, and `gantry-host-api` conversions.
//! - [`device`], [`resource`], [`heap`], [`root_sig`], [`pipeline`], [`cmdlist`], [`queue`], [`fence`], [`allocator`]:
//!   Core D3D12 object model over `Arc<dyn gantry_host_api::HostGpu>`.

#![allow(non_camel_case_types)]

pub mod allocator;
pub mod cmdlist;
pub mod com;
pub mod device;
pub mod fence;
pub mod heap;
pub mod pipeline;
pub mod queue;
pub mod resource;
pub mod root_sig;
pub mod shader;
pub mod types;

pub use device::{
    ID3D12Device, create_device, create_device_with_event_signaler, d3d12_create_device,
};
pub use shader::{
    NYXS_MAGIC, NYXS_VERSION, NyxsExport, NyxsExportTarget, NyxsInput, NyxsInputKind,
    NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage, SPIRV_MAGIC, ShaderBridgeError, ShaderCache,
};
