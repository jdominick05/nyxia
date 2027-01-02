//! `ID3D12PipelineState` COM object for Compute and Graphics PSOs (with per-topology variants).

mod rc_va_scan;
mod spirv_meta;
mod state;
mod template;

#[cfg(test)]
pub(crate) mod tests;

pub use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
pub(crate) use rc_va_scan::{
    IndirectVaRootDesc, RootConstShiftedVa, RootConstVaPair, scan_mutating_va_sources,
};
#[cfg(test)]
use spirv_meta::{AddrOrigin, ClauseSet, ParamClause, SpirvPsbFlags};
pub use spirv_meta::{
    ComputeSpirvMeta, FssmVaRewriteOutcome, FssmVaRewriteStats, GraphicsSpirvMeta,
    MAX_FSSM_VA_HELPER_WORDS, MeshVaTableMeta, augment_fragment_va_table_push_block,
    parse_compute_spirv_meta, parse_compute_spirv_meta_with_roots, parse_mesh_spirv_va_meta,
    parse_spirv_unbounded_psb_bitcast, parse_spirv_unrooted_bda, rewrite_fssm_compute_va_table,
    rewrite_fssm_compute_va_table_with_telemetry, rewrite_fssm_mesh_va_table,
};
pub(crate) use spirv_meta::{
    parse_graphics_spirv_meta_with_roots, parse_spirv_uses_directly_indexed_heap,
    sanitize_workgroup_size,
};
#[allow(unused_imports)]
pub(crate) use state::new_compute_pipeline_with_owner;
pub use state::{
    ID3D12PipelineState, PipelineState, new_compute_pipeline, new_compute_pipeline_with_meta,
    new_compute_pipeline_with_reaper, new_compute_pipeline_with_root_params,
    new_compute_pipeline_with_root_params_and_meta, new_graphics_pipeline,
    new_graphics_pipeline_with_root_params, new_mesh_pipeline_with_root_params,
    new_unavailable_pipeline,
};
pub(crate) use state::{
    new_compute_pipeline_with_shared_template, new_graphics_pipeline_with_shared_template,
    new_mesh_pipeline_with_shared_template,
};
#[allow(unused_imports)]
pub(crate) use template::{CreatedGraphicsPipeline, create_host_graphics_pipeline};
pub(crate) use template::{
    GraphicsPipelineState, MaterializeKind, create_host_mesh_pipeline_timed,
    note_fresh_deferred_failure,
};
pub use template::{
    GraphicsPipelineTemplate, GraphicsVariantCache, ID3D12PipelineStateVtbl, PipelineKind,
    UnavailablePsoInfo,
};
