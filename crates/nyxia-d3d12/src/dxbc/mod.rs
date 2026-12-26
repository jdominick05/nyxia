//! Clean-room DXBC (`b"DXBC"`) container parser and pure-Rust SM4/SM5 → SPIR-V 1.6 translator.

mod compile;
mod consts;
mod container;
mod decode;
mod emit;
mod spv_builder;
#[cfg(test)]
mod tests;

pub(crate) use compile::{classify_dxbc_bucket, dxbc_compute_may_use_bvh, infer_dxbc_param_widths};
pub use compile::{
    compile_dxbc_to_spirv, compile_dxbc_to_spirv_with_root, compile_dxbc_to_spirv_with_root_meta,
    compile_dxbc_to_spirv_with_root_options_meta,
};
#[cfg(test)]
pub(crate) use compile::{
    dxbc_bvh_scan_calls, infer_param_widths_calls, reset_dxbc_bvh_scan_calls,
    reset_infer_param_widths_calls,
};
pub use consts::DXBC_MAGIC;
pub use container::{
    DxbcContainer, DxbcPsvMeshInfo, DxbcSignatureElement, parse_dxbc_container,
    parse_dxbc_psv0_mesh_info,
};
pub(crate) use spv_builder::SpvBuilder;
