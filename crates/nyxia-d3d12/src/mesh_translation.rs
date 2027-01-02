//! Shared mesh-PSO translation sequence (paired pixel-shader parameter widths, mesh and pixel
//! SPIR-V translation with word-budget checks, sampler-table / parameter-width pixel retry,
//! empty-fragment synthesis, render-target output adaptation, combined inline-sampler
//! root-signature augmentation and the SPIR-V guard-flag scan).
//!
//! The sequence runs from exactly two call sites, both through
//! [`MeshPipelineTemplate::resolve`](crate::mesh_compute_templates::MeshPipelineTemplate):
//!
//! * eagerly inside `CreatePipelineState` (Windows-origin devices, or the
//!   `NYXIA_EAGER_TRANSLATION=1` / `NYXIA_EAGER_PIPELINES=1` diagnostic overrides), and
//! * lazily inside the template's single-flight leader on the first demand bind or background
//!   prewarm job of an Xbox-origin device (deferred translation, #783 Option A).
//!
//! It mirrors [`crate::compute_translation`]: everything the sequence needs from the device is
//! captured in a [`MeshMaterializerContext`] (cheap `Arc` clones), because the guest descriptor
//! and its bytecode cannot be borrowed past `CreatePipelineState` and prewarm targets carry only
//! the template. It lives in its own module (not `shader.rs`) so the persistent `.spvcache`
//! translator fingerprint is untouched.

use std::sync::Arc;
use std::time::Instant;

use gantry_host_api::pipeline::{RenderTargetState, ShaderStage};
use gantry_host_api::{GpuError, GpuResult, RootSignatureId};

use crate::bytecode_intern::SharedBytecode;
pub(crate) use crate::compute_translation::ComputeMaterializerContext as MeshMaterializerContext;
use crate::compute_translation::{
    COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR, get_or_create_augmented_root_signature_in,
    get_or_create_augmented_root_signature_with_force_in,
};
use crate::device::{
    exceeds_host_spirv_word_budget, peek_paired_ps_param_widths, synthesize_empty_fragment_spirv,
};
use crate::host_handle::OwnedRootSignature;
use crate::mem_ledger::PendingBlobCharge;
use crate::pipeline::{
    FssmVaRewriteOutcome, GraphicsSpirvMeta, MeshVaTableMeta, augment_fragment_va_table_push_block,
    parse_graphics_spirv_meta_with_roots, parse_mesh_spirv_va_meta,
    parse_spirv_uses_directly_indexed_heap, rewrite_fssm_mesh_va_table,
};
use crate::root_sig::NyrsRootSignature;
use crate::root_sig_host::{STAGE_ROOT_OVERLAP_REFUSAL_ERROR, prepare_root_sig_for_stage};
use crate::shader::{ParamWidthsSpec, ShaderCompileOptions};
use crate::spirv_module::SpirvModule;
use crate::trace::{
    PsoDiagEvent, PsoFailureCategory, PsoPhaseTimer, PsoStageKind, PsoTraceStage,
    classify_host_pipeline_error, classify_shader_bridge_error, d3d12_trace_enabled,
    snapshot_gpu_execution_milestones, trace_pso_diag, trace_pso_spirv_budget_exceeded,
};

/// Everything required to translate a mesh shader (and its optional paired pixel shader) after
/// `CreatePipelineState` returned.
pub(crate) struct PendingMeshTranslation {
    /// Owned copy of the guest mesh-shader bytecode (the guest slice cannot outlive `Create*`).
    pub(crate) ms_bytes: SharedBytecode,
    /// Owned copy of the guest pixel-shader bytecode; `None` for depth-only mesh pipelines whose
    /// fragment stage is synthesized.
    pub(crate) ps_bytes: Option<SharedBytecode>,
    /// Base (pre-augmentation) root-signature layout the shaders are translated against.
    pub(crate) rs_meta: NyrsRootSignature,
    /// Validated render-target states, needed to adapt fragment outputs after translation.
    pub(crate) render_targets: Vec<RenderTargetState>,
    /// Captured device context.
    pub(crate) ctx: MeshMaterializerContext,
    /// Memory ledger count of the retained bytecode.
    pub(crate) mem_charge: PendingBlobCharge,
}

/// Translation output: the effective host root signature, compiled words, subgroup sizes and
/// SPIR-V-derived guard flags a mesh template needs to create (and later bind) its host
/// pipeline.
pub struct ResolvedMesh {
    /// Effective (post-augmentation) host root signature.
    pub root_signature: RootSignatureId,
    /// Owner of the effective root signature (augmented, or the base owner), kept alive until the
    /// host pipeline created from it is gone.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
    /// Compiled mesh shader SPIR-V words, released once the host pipeline exists.
    pub(crate) ms_words: SpirvModule,
    /// Compiled (render-target adapted, or synthesized) fragment shader SPIR-V words, likewise.
    pub(crate) ps_words: SpirvModule,
    /// Required subgroup size for the mesh stage, if any.
    pub ms_subgroup_size: Option<u32>,
    /// Required subgroup size for the fragment stage, if any.
    pub ps_subgroup_size: Option<u32>,
    /// BDA/PSB guard flags over both stages; `None` only for templates wrapping caller-supplied
    /// words or pre-created host pipelines, whose COM object scans them instead.
    pub meta: Option<GraphicsSpirvMeta>,
    /// Whether any stage of this mesh pipeline may read a `ResourceHeap`/`SamplerHeap`
    /// push-constant member. `None` only for born-resolved templates.
    pub uses_directly_indexed_heap: Option<bool>,
    /// Verified `#934`/`#935` VA-table rewrite metadata for the mesh stage; `None` only for
    /// templates wrapping caller-supplied words or pre-created host pipelines.
    pub va_table_meta: Option<MeshVaTableMeta>,
    /// `true` when the mesh translation was served from the shader cache.
    pub ms_cache_hit: bool,
    /// `true` when the pixel translation was served from the shader cache (`false` when absent).
    pub ps_cache_hit: bool,
    /// Wall time of the mesh-shader translation (only measured while tracing is on).
    pub ms_duration_us: Option<u64>,
    /// Wall time of the pixel-shader translation (only measured while tracing is on).
    pub ps_duration_us: Option<u64>,
    /// Wall-clock microseconds spent translating this mesh pipeline (0 for born-resolved templates).
    pub translate_us: u64,
}

fn elapsed_us(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn emit_diag(
    ordinal: Option<u64>,
    started: Option<Instant>,
    stage: PsoTraceStage,
    cache_hit: bool,
    category: PsoFailureCategory,
    error: &'static str,
) {
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage,
            duration_us: elapsed_us(t0),
            cache_hit,
            category,
            error,
            ok_count: snapshot_gpu_execution_milestones().total_successful_psos(),
        });
    }
}

/// Run the budget check of one compiled stage, emitting the budget trace and failure diag.
fn check_budget(
    compiled: &crate::shader::ShaderCompileResult,
    max_spirv_words: usize,
    ordinal: Option<u64>,
    started: Option<Instant>,
    stage: PsoTraceStage,
) -> GpuResult<()> {
    let exceeded = compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(compiled.words.len(), max_spirv_words)
            .then_some(compiled.words.len())
    });
    let Some(word_count) = exceeded else {
        return Ok(());
    };
    if let (Some(ord), Some(_)) = (ordinal, started) {
        trace_pso_spirv_budget_exceeded(ord, stage, word_count, max_spirv_words);
    }
    emit_diag(
        ordinal,
        started,
        stage,
        compiled.cache_hit,
        PsoFailureCategory::UnsupportedShader,
        COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
    );
    Err(GpuError::Unsupported(COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR))
}

/// Translate `pending`'s mesh (and paired pixel) shader and resolve its effective root signature
/// and SPIR-V metadata.
///
/// Failure mapping (so the template's single-flight map can apply its deterministic/transient
/// split):
///
/// * shader bridge errors (translation or parameter-width inference) ->
///   `InvalidArgument(<static token>)` (deterministic, latched),
/// * SPIR-V word budget exceeded on either stage -> `Unsupported("compiled_spirv_exceeds_budget")`
///   (deterministic, latched),
/// * augmented root-signature host errors -> the host error unchanged (`OutOfMemory` and other
///   transient errors stay retryable).
///
/// The `shader_translate_us_mesh` timer covers the translate + budget phase, so the cost shows
/// up in the PSO lifecycle telemetry wherever the leader runs.
#[allow(clippy::too_many_lines)]
pub(crate) fn translate_mesh(
    pending: &PendingMeshTranslation,
    base_root_signature: RootSignatureId,
    base_owner: Option<&Arc<OwnedRootSignature>>,
    max_spirv_words: usize,
    ordinal: Option<u64>,
) -> GpuResult<ResolvedMesh> {
    let ctx = &pending.ctx;
    let rs_meta = &pending.rs_meta;
    let ms_bytes: &[u8] = &pending.ms_bytes;
    let ps_bytes: Option<&[u8]> = pending.ps_bytes.as_deref();
    let trace_on = d3d12_trace_enabled();
    let translate_timer = PsoPhaseTimer::translate(PsoStageKind::Mesh);
    let f32_denorm_mode = crate::nobc_fssm::resolve_f32_denorm_mode(
        crate::nobc_fssm::fssm_f32_denorm_mode_override(),
        ctx.host.features().shader_denorm_flush_to_zero_float32,
    );
    let visibilities = base_owner.and_then(|owner| owner.visibilities());
    let ps_rs_meta = match ps_bytes {
        Some(bytes) => {
            match prepare_root_sig_for_stage(bytes, ShaderStage::Fragment, rs_meta, visibilities) {
                Ok(rs) => Some(rs),
                Err(_) => {
                    emit_diag(
                        ordinal,
                        trace_on.then(Instant::now),
                        PsoTraceStage::Pixel,
                        false,
                        PsoFailureCategory::UnsupportedShader,
                        STAGE_ROOT_OVERLAP_REFUSAL_ERROR,
                    );
                    return Err(GpuError::InvalidArgument(STAGE_ROOT_OVERLAP_REFUSAL_ERROR));
                }
            }
        }
        None => None,
    };
    let ms_rs_meta =
        match prepare_root_sig_for_stage(ms_bytes, ShaderStage::Mesh, rs_meta, visibilities) {
            Ok(rs) => rs,
            Err(_) => {
                emit_diag(
                    ordinal,
                    trace_on.then(Instant::now),
                    PsoTraceStage::Mesh,
                    false,
                    PsoFailureCategory::UnsupportedShader,
                    STAGE_ROOT_OVERLAP_REFUSAL_ERROR,
                );
                return Err(GpuError::InvalidArgument(STAGE_ROOT_OVERLAP_REFUSAL_ERROR));
            }
        };

    let mut ps_compiled = None;
    let mut ps_duration_us = None;
    let mut ps_cache_hit = false;
    let mut ps_initial_pw = None;
    if let (Some(ps_bytes), Some(ps_rs)) = (ps_bytes, ps_rs_meta.as_deref()) {
        ps_initial_pw = peek_paired_ps_param_widths(
            &ctx.shader_cache,
            ms_bytes,
            ShaderStage::Mesh,
            ps_bytes,
            ps_rs,
            f32_denorm_mode,
        );
        let ps_initial_opts = ShaderCompileOptions {
            param_widths: ps_initial_pw,
            f32_denorm_mode,
            ..ShaderCompileOptions::default()
        };
        let ps_started = trace_on.then(Instant::now);
        let compiled = match ctx
            .shader_cache
            .get_or_compile_with_root_options_and_budget(
                ps_bytes,
                ShaderStage::Fragment,
                Some(ps_rs),
                ps_initial_opts,
                max_spirv_words,
            ) {
            Ok(res) => res,
            Err(err) => {
                let (category, error) = classify_shader_bridge_error(&err);
                emit_diag(
                    ordinal,
                    ps_started,
                    PsoTraceStage::Pixel,
                    false,
                    category,
                    error,
                );
                return Err(GpuError::InvalidArgument(error));
            }
        };
        ps_duration_us = ps_started.map(elapsed_us);
        ps_cache_hit = compiled.cache_hit;
        check_budget(
            &compiled,
            max_spirv_words,
            ordinal,
            ps_started,
            PsoTraceStage::Pixel,
        )?;
        ps_compiled = Some(compiled);
    }

    let ps_has_table = !rs_meta.static_samplers.is_empty()
        || ps_compiled
            .as_ref()
            .is_some_and(|c| !c.inline_static_samplers.is_empty());
    let ps_inline_count = ps_compiled
        .as_ref()
        .map_or(0, |c| c.inline_static_samplers.len());
    let inline_sampler_base_offset = u32::try_from(
        rs_meta
            .static_samplers
            .len()
            .saturating_add(ps_inline_count),
    )
    .ok();
    let ps_pw = match ps_compiled.as_ref() {
        Some(ps_c) => match ps_c.param_widths {
            Some(pw) => pw,
            None => match ps_bytes {
                Some(ps_b) => {
                    match crate::dxbc::infer_dxbc_param_widths(ps_b, ShaderStage::Fragment) {
                        Ok(pw) => {
                            ps_c.memoize_param_widths(pw);
                            pw
                        }
                        Err(err) => {
                            let (_, error) = classify_shader_bridge_error(&err);
                            return Err(GpuError::InvalidArgument(error));
                        }
                    }
                }
                None => ParamWidthsSpec::default(),
            },
        },
        None => ParamWidthsSpec::default(),
    };
    let ps_for_ms_pw = ps_bytes.is_some().then_some(ps_pw);

    let ms_started = trace_on.then(Instant::now);
    let ms_opts = ShaderCompileOptions {
        force_sampler_table: ps_has_table,
        inline_sampler_base_offset,
        param_widths: ps_for_ms_pw,
        f32_denorm_mode,
        ..ShaderCompileOptions::default()
    };
    let ms_compiled = match ctx
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            ms_bytes,
            ShaderStage::Mesh,
            Some(ms_rs_meta.as_ref()),
            ms_opts,
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            let (category, error) = classify_shader_bridge_error(&err);
            if let (Some(ord), Some(ps_us)) = (ordinal, ps_duration_us) {
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: ps_cache_hit,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count: snapshot_gpu_execution_milestones().total_successful_psos(),
                });
            }
            emit_diag(
                ordinal,
                ms_started,
                PsoTraceStage::Mesh,
                false,
                category,
                error,
            );
            return Err(GpuError::InvalidArgument(error));
        }
    };
    let ms_duration_us = ms_started.map(elapsed_us);
    let ms_cache_hit = ms_compiled.cache_hit;
    check_budget(
        &ms_compiled,
        max_spirv_words,
        ordinal,
        ms_started,
        PsoTraceStage::Mesh,
    )?;

    let ms_effective_pw = match ms_compiled.param_widths {
        Some(pw) => pw,
        None => match crate::dxbc::infer_dxbc_param_widths(ms_bytes, ShaderStage::Mesh) {
            Ok(ms_own) => {
                let effective = ps_for_ms_pw.map_or(ms_own, |paired| paired.merge(ms_own));
                ms_compiled.memoize_param_widths(effective);
                effective
            }
            Err(err) => {
                let (_, error) = classify_shader_bridge_error(&err);
                return Err(GpuError::InvalidArgument(error));
            }
        },
    };
    let retry_force_sampler = !ps_has_table && !ms_compiled.inline_static_samplers.is_empty();
    let retry_param_widths = if ps_bytes.is_some() && ms_effective_pw.has_half() {
        let merged_pw = ps_pw.merge(ms_effective_pw);
        match (
            ps_pw.to_gfx10_param_widths(),
            merged_pw.to_gfx10_param_widths(),
        ) {
            (Ok(a), Ok(b)) if a != b => Some(merged_pw),
            (Err(_), _) | (_, Err(_)) => Some(merged_pw),
            _ => None,
        }
    } else {
        None
    };

    if let (Some(ps_bytes), Some(ps_rs)) = (ps_bytes, ps_rs_meta.as_deref())
        && (retry_force_sampler || retry_param_widths.is_some())
    {
        let ps_retry_started = trace_on.then(Instant::now);
        let ps_retry_opts = ShaderCompileOptions {
            force_sampler_table: ps_has_table || retry_force_sampler,
            inline_sampler_base_offset: None,
            param_widths: retry_param_widths.or(ps_initial_pw),
            f32_denorm_mode,
            ..ShaderCompileOptions::default()
        };
        let compiled = match ctx
            .shader_cache
            .get_or_compile_with_root_options_and_budget(
                ps_bytes,
                ShaderStage::Fragment,
                Some(ps_rs),
                ps_retry_opts,
                max_spirv_words,
            ) {
            Ok(res) => res,
            Err(err) => {
                let (_, error) = classify_shader_bridge_error(&err);
                return Err(GpuError::InvalidArgument(error));
            }
        };
        ps_duration_us = ps_retry_started.map(elapsed_us);
        ps_cache_hit = compiled.cache_hit;
        if compiled.exceeded_budget_words.is_some()
            || exceeds_host_spirv_word_budget(compiled.words.len(), max_spirv_words)
        {
            return Err(GpuError::Unsupported(COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR));
        }
        ps_compiled = Some(compiled);
    }

    let mut combined_inline_samplers = Vec::with_capacity(
        ps_compiled
            .as_ref()
            .map_or(0, |c| c.inline_static_samplers.len())
            + ms_compiled.inline_static_samplers.len(),
    );
    if let Some(ps_c) = &ps_compiled {
        combined_inline_samplers.extend_from_slice(&ps_c.inline_static_samplers);
    }
    combined_inline_samplers.extend_from_slice(&ms_compiled.inline_static_samplers);
    let effective_has_sampler_table =
        !rs_meta.static_samplers.is_empty() || !combined_inline_samplers.is_empty();

    let ms_subgroup_size = ms_compiled.required_subgroup_size;
    // Each stage's cached module, to recognize after the rewrites below whether it survived.
    let ms_cached = ms_compiled
        .store
        .map(|store| (Arc::clone(&ms_compiled.words), store));
    let ps_cached = ps_compiled
        .as_ref()
        .and_then(|c| c.store.clone().map(|store| (Arc::clone(&c.words), store)));
    let ms_words = ms_compiled.words;
    let ps_absent = ps_bytes.is_none();
    let (ps_subgroup_size, ps_words) = match ps_compiled {
        Some(ps_c) => (ps_c.required_subgroup_size, ps_c.words),
        None => (
            None,
            Arc::new(synthesize_empty_fragment_spirv(
                rs_meta,
                effective_has_sampler_table,
            )),
        ),
    };
    let translate_us = translate_timer.elapsed_us();
    translate_timer.stop();

    let (mut effective_root_signature, mut augmented_root_signature) =
        match get_or_create_augmented_root_signature_in(
            &ctx.host,
            &ctx.reaper,
            &ctx.inline_sampler_root_sigs,
            base_root_signature,
            rs_meta,
            base_owner.and_then(|owner| owner.visibilities()),
            &combined_inline_samplers,
        ) {
            Ok(resolved) => resolved,
            Err(err) => {
                emit_diag(
                    ordinal,
                    ms_started,
                    PsoTraceStage::Mesh,
                    ms_cache_hit,
                    PsoFailureCategory::HostPipelineError,
                    classify_host_pipeline_error(&err),
                );
                return Err(err);
            }
        };

    let ps_words = if ps_absent {
        ps_words
    } else {
        match crate::spirv_rt_adapt::adapt_fragment_outputs_for_render_targets(
            &ps_words,
            &pending.render_targets,
        ) {
            std::borrow::Cow::Borrowed(_) => ps_words,
            std::borrow::Cow::Owned(adapted) => Arc::new(adapted),
        }
    };

    let (mut ms_words, mut ps_words) =
        match crate::spirv_mesh_compact::compact_mesh_fragment_interface(
            &ms_words, &ps_words, ps_absent,
        ) {
            (std::borrow::Cow::Borrowed(_), std::borrow::Cow::Borrowed(_)) => (ms_words, ps_words),
            (ms_out, ps_out) => (
                match ms_out {
                    std::borrow::Cow::Borrowed(_) => ms_words,
                    std::borrow::Cow::Owned(compacted) => Arc::new(compacted),
                },
                match ps_out {
                    std::borrow::Cow::Borrowed(_) => ps_words,
                    std::borrow::Cow::Owned(compacted) => Arc::new(compacted),
                },
            ),
        };

    let mut va_table_meta = MeshVaTableMeta::default();
    if let FssmVaRewriteOutcome::Rewritten { words, .. } =
        rewrite_fssm_mesh_va_table(&ms_words, &rs_meta.parameters)
        && !exceeds_host_spirv_word_budget(words.len(), max_spirv_words)
    {
        let rewritten_va_meta = parse_mesh_spirv_va_meta(&words, &rs_meta.parameters);
        if rewritten_va_meta.uses_va_translated_bda
            && rewritten_va_meta.va_table_root_param.is_some()
            && let Some(ps_aug_words) =
                augment_fragment_va_table_push_block(&ps_words, &rs_meta.parameters)
            && !exceeds_host_spirv_word_budget(ps_aug_words.len(), max_spirv_words)
        {
            let (va_rs_meta, _va_param) = rs_meta.with_appended_va_table_param();
            let (va_root_sig, va_augmented_rs) =
                match get_or_create_augmented_root_signature_with_force_in(
                    &ctx.host,
                    &ctx.reaper,
                    &ctx.inline_sampler_root_sigs,
                    base_root_signature,
                    &va_rs_meta,
                    base_owner.and_then(|owner| owner.visibilities()),
                    &combined_inline_samplers,
                    true,
                ) {
                    Ok(resolved) => resolved,
                    Err(err) => {
                        emit_diag(
                            ordinal,
                            ms_started,
                            PsoTraceStage::Mesh,
                            ms_cache_hit,
                            PsoFailureCategory::HostPipelineError,
                            classify_host_pipeline_error(&err),
                        );
                        return Err(err);
                    }
                };
            effective_root_signature = va_root_sig;
            augmented_root_signature = va_augmented_rs;
            ms_words = Arc::new(words);
            ps_words = Arc::new(ps_aug_words);
            va_table_meta = rewritten_va_meta;
        }
    }

    let meta =
        parse_graphics_spirv_meta_with_roots(&[&ms_words, &ps_words], Some(&rs_meta.parameters));
    let uses_directly_indexed_heap =
        parse_spirv_uses_directly_indexed_heap(&[&ms_words, &ps_words], Some(&rs_meta.parameters));
    Ok(ResolvedMesh {
        root_signature: effective_root_signature,
        owned_root_signature: augmented_root_signature.or_else(|| base_owner.cloned()),
        ms_words: SpirvModule::from_stage(&pending.mem_charge, ms_words, ms_cached),
        ps_words: SpirvModule::from_stage(&pending.mem_charge, ps_words, ps_cached),
        ms_subgroup_size,
        ps_subgroup_size,
        meta: Some(meta),
        uses_directly_indexed_heap: Some(uses_directly_indexed_heap),
        va_table_meta: Some(va_table_meta),
        ms_cache_hit,
        ps_cache_hit,
        ms_duration_us,
        ps_duration_us,
        translate_us,
    })
}
