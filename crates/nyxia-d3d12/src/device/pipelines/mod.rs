//! Root signatures, compute/graphics PSOs, pipeline-state streams, and SPIR-V word-budget helpers.

mod compute;
mod config;
mod graphics;
mod root_signature;
mod stream;
mod target_blend;

#[cfg(test)]
mod tests;

pub use config::{DEFAULT_MAX_HOST_SPIRV_WORDS, max_host_spirv_words, parse_max_host_spirv_words};
#[allow(unused_imports)]
pub use config::{parse_eager_pipelines, parse_eager_translation};

pub(crate) use config::exceeds_host_spirv_word_budget;
pub(crate) use graphics::{
    peek_paired_ps_param_widths, sanitize_d3d12_depth_state, synthesize_empty_fragment_spirv,
};
pub(crate) use stream::dev_create_pipeline_state;

#[allow(unused_imports)]
pub(super) use compute::create_compute_pipeline_state_object_with_budget;
pub(super) use compute::{
    create_compute_pipeline_state_object, dev_create_compute_pipeline_state,
    validate_compute_pipeline_state,
};
pub(super) use config::{eager_pipelines_from_env, eager_translation_from_env};
pub(super) use graphics::dev_create_graphics_pipeline_state;
#[allow(unused_imports)]
pub(super) use graphics::{
    BuiltInputLayout, InputLayoutElem, MAX_INPUT_SEMANTIC_NAME_LEN, build_vertex_input_layout,
    collect_vs_input_semantics, create_graphics_pipeline_state_object_with_budget,
    graphics_pso_validation_failure_events, read_input_semantic_name, resolve_vertex_input_layout,
};
pub(super) use root_signature::dev_create_root_signature;
#[cfg(test)]
pub(super) use root_signature::get_or_create_augmented_root_signature;
pub(super) use stream::{CreatePipelineStateTrace, create_pipeline_state_inner};
#[allow(unused_imports)]
pub(super) use stream::{ParsedPipelineStateStream, STREAM_ALIGN, parse_pipeline_state_stream};
