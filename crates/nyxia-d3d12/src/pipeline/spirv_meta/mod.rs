//! SPIR-V metadata scanning for workgroup size and BDA/PSB provenance guard flags.

mod bounds_guard;
mod entry;
mod fssm_va_rewrite;
mod mesh_va_rewrite;
mod parse;
mod provenance;
mod psb_analysis;
mod ray_recorder;
mod va_table_guard;

#[cfg(test)]
mod tests;

pub use entry::{
    ComputeSpirvMeta, GraphicsSpirvMeta, parse_compute_spirv_meta,
    parse_compute_spirv_meta_with_roots, parse_spirv_unbounded_psb_bitcast,
    parse_spirv_unrooted_bda,
};
pub(crate) use entry::{parse_graphics_spirv_meta_with_roots, sanitize_workgroup_size};
pub(crate) use fssm_va_rewrite::rewrite_fssm_compute_va_table_tagged;
pub use fssm_va_rewrite::{
    FssmVaRewriteOutcome, FssmVaRewriteStats, MAX_FSSM_VA_HELPER_WORDS,
    rewrite_fssm_compute_va_table, rewrite_fssm_compute_va_table_with_telemetry,
};
pub use mesh_va_rewrite::{
    MeshVaTableMeta, augment_fragment_va_table_push_block, parse_mesh_spirv_va_meta,
    rewrite_fssm_mesh_va_table,
};
#[allow(unused_imports)]
pub(super) use provenance::{AddrOrigin, ClauseSet, ParamClause};
#[allow(unused_imports)]
pub(super) use psb_analysis::SpirvPsbFlags;
