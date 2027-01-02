//! Shared compute-PSO translation sequence (SPIR-V translation, word-budget check, inline-sampler
//! root-signature augmentation and SPIR-V metadata scan).
//!
//! The sequence runs from exactly two call sites, both through
//! [`ComputePipelineTemplate::resolve`](crate::mesh_compute_templates::ComputePipelineTemplate):
//!
//! * eagerly inside `CreateComputePipelineState` (Windows-origin devices, or the
//!   `NYXIA_EAGER_TRANSLATION=1` / `NYXIA_EAGER_PIPELINES=1` diagnostic overrides), and
//! * lazily inside the template's single-flight leader on the first demand bind or background
//!   prewarm job of an Xbox-origin device (deferred translation, #783 Option A).
//!
//! Everything the sequence needs from the device is captured in a [`ComputeMaterializerContext`]
//! (cheap `Arc` clones), because the guest descriptor and its bytecode cannot be borrowed past
//! `CreateComputePipelineState` and prewarm targets carry only the template.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gantry_host_api::pipeline::ShaderStage;
use gantry_host_api::{GpuError, GpuResult, HostGpu, RootSignatureId};

use crate::bytecode_intern::SharedBytecode;
use crate::host_handle::{DeferredHostHandleReaper, OwnedRootSignature};
use crate::mem_ledger::PendingBlobCharge;
use crate::pipeline::{
    ComputeSpirvMeta, parse_compute_spirv_meta_with_roots, parse_spirv_uses_directly_indexed_heap,
};
use crate::pipeline_usage::root_signature_content_digest_with_visibilities;
use crate::root_sig::NyrsRootSignature;
use crate::root_sig_host::{
    RootSignatureVisibilities, STAGE_ROOT_OVERLAP_REFUSAL_ERROR,
    create_augmented_on_host_with_visibilities, has_stage_disjoint_duplicate,
    prepare_root_sig_for_stage,
};
use crate::shader::{InlineStaticSampler, ShaderCache, ShaderCompileOptions};
use crate::spirv_module::SpirvModule;
use crate::trace::{
    PsoDiagEvent, PsoFailureCategory, PsoPhaseTimer, PsoStageKind, PsoTraceStage,
    classify_host_pipeline_error, classify_shader_bridge_error, d3d12_trace_enabled,
    snapshot_gpu_execution_milestones, trace_pso_diag, trace_pso_slow_compile,
    trace_pso_spirv_budget_exceeded,
};

/// Static failure token for a translated module that exceeds the host SPIR-V word budget.
pub(crate) const COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR: &str = "compiled_spirv_exceeds_budget";

/// BLAKE3 digest of raw guest shader bytecode, before any translation.
///
/// This is the leading component `ShaderCache` keys on: for non-DXBC blobs (raw SPIR-V) it **is**
/// the cache digest, while DXBC blobs additionally mix root-signature and option bytes into the
/// same hasher. Pipeline canonical keys and persistent usage digests combine it with the base
/// root signature instead, so a PSO's shader is identifiable without translating it first (#783).
/// It lives here rather than in `shader.rs` because `shader.rs` is part of the translator
/// fingerprint that keys the persistent `.spvcache`.
#[must_use]
pub(crate) fn raw_bytecode_digest(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

/// Device-owned cache of augmented root signatures keyed by `(base layout encoding, normalized
/// visibilities when stage-disjoint duplicates exist, inline samplers)`.
pub(crate) type InlineSamplerRootSigCache = Mutex<
    HashMap<
        (
            Vec<u8>,
            Option<RootSignatureVisibilities>,
            Vec<InlineStaticSampler>,
        ),
        Arc<OwnedRootSignature>,
    >,
>;

/// Resolve the base `RootSignatureId` or a cached augmented [`OwnedRootSignature`] when a compiled
/// shader carries inline constant `SQ_IMG_SAMP` descriptors (or requires an appended private
/// `#934` VA-table root parameter).
pub(crate) fn get_or_create_augmented_root_signature_in(
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
    cache: &InlineSamplerRootSigCache,
    base_id: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
    inline_samplers: &[InlineStaticSampler],
) -> GpuResult<(RootSignatureId, Option<Arc<OwnedRootSignature>>)> {
    get_or_create_augmented_root_signature_with_force_in(
        host,
        reaper,
        cache,
        base_id,
        rs_meta,
        visibilities,
        inline_samplers,
        false,
    )
}

/// Same as [`get_or_create_augmented_root_signature_in`], with `force_augment = true` when
/// `rs_meta` has already been augmented (e.g. with the appended `#934` VA-table root parameter)
/// and therefore differs from `base_id` even when `inline_samplers` is empty.
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_or_create_augmented_root_signature_with_force_in(
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<DeferredHostHandleReaper>,
    cache: &InlineSamplerRootSigCache,
    base_id: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
    inline_samplers: &[InlineStaticSampler],
    force_augment: bool,
) -> GpuResult<(RootSignatureId, Option<Arc<OwnedRootSignature>>)> {
    if inline_samplers.is_empty() && !force_augment {
        return Ok((base_id, None));
    }
    let cache_vis = visibilities
        .filter(|_| has_stage_disjoint_duplicate(rs_meta, visibilities))
        .map(|vis| vis.normalized_for(rs_meta.parameters.len(), rs_meta.static_samplers.len()));
    let key = (rs_meta.encode(), cache_vis, inline_samplers.to_vec());
    let mut cache = cache.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(owned) = cache.get(&key) {
        return Ok((owned.id(), Some(Arc::clone(owned))));
    }
    let id = create_augmented_on_host_with_visibilities(
        rs_meta,
        visibilities,
        host.as_ref(),
        inline_samplers,
    )?;
    let content_digest = root_signature_content_digest_with_visibilities(
        rs_meta,
        &key.0,
        inline_samplers,
        visibilities,
    );
    let mut owned = OwnedRootSignature::new(Arc::clone(host), id, Arc::clone(reaper))
        .with_content_digest(content_digest);
    if let Some(vis) = visibilities.filter(|v| v.has_stage_restriction()) {
        owned = owned.with_visibilities(vis.clone());
    }
    let owned = Arc::new(owned);
    cache.insert(key, Arc::clone(&owned));
    Ok((id, Some(owned)))
}

/// Device-scoped handles a pending compute template needs to translate and materialize itself
/// without the creating device or the guest descriptor.
#[derive(Clone)]
pub(crate) struct ComputeMaterializerContext {
    /// Shared BLAKE3-keyed shader translation cache.
    pub(crate) shader_cache: Arc<ShaderCache>,
    /// Host used to create augmented root signatures.
    pub(crate) host: Arc<dyn HostGpu>,
    /// Reaper owning retirement of augmented root signatures.
    pub(crate) reaper: Arc<DeferredHostHandleReaper>,
    /// Device-wide inline-sampler root-signature cache.
    pub(crate) inline_sampler_root_sigs: Arc<InlineSamplerRootSigCache>,
}

/// Everything required to translate a compute shader after `CreateComputePipelineState` returned.
pub(crate) struct PendingComputeTranslation {
    /// Owned copy of the guest bytecode (the guest slice cannot outlive `Create*`).
    pub(crate) raw_bytecode: SharedBytecode,
    /// Base (pre-augmentation) root-signature layout the shader is translated against.
    pub(crate) rs_meta: NyrsRootSignature,
    /// Captured device context.
    pub(crate) ctx: ComputeMaterializerContext,
    /// Memory ledger count of the retained bytecode.
    pub(crate) mem_charge: PendingBlobCharge,
}

/// Translation output: the effective host root signature, compiled words and SPIR-V-derived
/// metadata a compute template needs to create (and later bind) its host pipeline.
pub struct ResolvedCompute {
    /// Effective (post-augmentation) host root signature.
    pub root_signature: RootSignatureId,
    /// Owner of the effective root signature (augmented, or the base owner), kept alive until the
    /// host pipeline created from it is gone.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
    /// Compiled compute shader SPIR-V words, released once the host pipeline exists.
    pub(crate) cs_words: SpirvModule,
    /// Required subgroup size for the compute stage, if any.
    pub cs_subgroup_size: Option<u32>,
    /// SPIR-V-derived workgroup size and BDA/PSB guard flags; `None` only for templates wrapping
    /// pre-created host pipelines, whose COM object carries the metadata instead.
    pub meta: Option<ComputeSpirvMeta>,
    /// Whether this compute stage may read a `ResourceHeap`/`SamplerHeap` push-constant member.
    /// `None` only for born-resolved templates wrapping pre-created host pipelines.
    pub uses_directly_indexed_heap: Option<bool>,
    /// SPIR-V-proven root-constant `(param, dword)` pairs whose assembled 64-bit guest VA reaches a
    /// mutating `F_va(..., is_write != false)` call (`#1058`). `None` only for synthetic templates
    /// that did not run `translate_compute`.
    pub(crate) mutating_root_const_va_pairs: Option<Arc<[crate::pipeline::RootConstVaPair]>>,
    /// SPIR-V-proven single-dword shifted 40-bit root-constant VAs (`va >> shift_bits`) reaching a
    /// mutating `F_va(..., is_write != false)` call (`#1135`). `None` only for synthetic templates
    /// that did not run `translate_compute`.
    pub(crate) mutating_root_const_shifted_vas: Option<Arc<[crate::pipeline::RootConstShiftedVa]>>,
    /// SPIR-V-proven root-descriptor structured task buffers whose 64-bit guest VA fields reach a
    /// mutating `F_va(..., is_write != false)` call (`#1060`); `None` only for synthetic templates
    /// that did not run `translate_compute`.
    pub(crate) mutating_indirect_va_descs: Option<Arc<[crate::pipeline::IndirectVaRootDesc]>>,
    /// `true` when the translation was served from the shader cache.
    pub cache_hit: bool,
    /// Wall-clock microseconds spent translating this compute shader (0 for born-resolved templates).
    pub translate_us: u64,
}

fn emit_diag(
    ordinal: Option<u64>,
    started: Option<Instant>,
    cache_hit: bool,
    category: PsoFailureCategory,
    error: &'static str,
) {
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
        let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Compute,
            duration_us,
            cache_hit,
            category,
            error,
            ok_count,
        });
    }
}

/// Translate `pending`'s compute shader and resolve its effective root signature and metadata.
///
/// Failure mapping (so the template's single-flight map can apply its deterministic/transient
/// split):
///
/// * shader bridge errors -> `InvalidArgument(<static token>)` (deterministic, latched),
/// * SPIR-V word budget exceeded -> `Unsupported("compiled_spirv_exceeds_budget")`
///   (deterministic, latched),
/// * augmented root-signature host errors -> the host error unchanged (`OutOfMemory` and other
///   transient errors stay retryable).
///
/// The `shader_translate_us_compute` timer covers the translate + budget phase, so the cost shows
/// up in the PSO lifecycle telemetry wherever the leader runs.
pub(crate) fn translate_compute(
    pending: &PendingComputeTranslation,
    base_root_signature: RootSignatureId,
    base_owner: Option<&Arc<OwnedRootSignature>>,
    max_spirv_words: usize,
    ordinal: Option<u64>,
) -> GpuResult<ResolvedCompute> {
    let ctx = &pending.ctx;
    let started = d3d12_trace_enabled().then(Instant::now);
    let translate_timer = PsoPhaseTimer::translate(PsoStageKind::Compute);
    let bvh_float_mode = crate::nobc_fssm::resolve_bvh_float_mode(
        crate::nobc_fssm::fssm_bvh_float_mode_requested(),
        ctx.host
            .features()
            .shader_signed_zero_inf_nan_preserve_float32,
    );
    let f32_denorm_mode = crate::nobc_fssm::resolve_f32_denorm_mode(
        crate::nobc_fssm::fssm_f32_denorm_mode_override(),
        ctx.host.features().shader_denorm_flush_to_zero_float32,
    );
    let compile_options = ShaderCompileOptions {
        force_bvh_stub: crate::nobc_fssm::fssm_force_bvh_stub_enabled(),
        bvh_float_mode,
        bvh_telemetry: crate::nobc_fssm::fssm_bvh_telemetry_enabled(),
        f32_denorm_mode,
        ..ShaderCompileOptions::default()
    };
    let visibilities = base_owner.and_then(|owner| owner.visibilities());
    let cs_rs_meta = match prepare_root_sig_for_stage(
        &pending.raw_bytecode,
        ShaderStage::Compute,
        &pending.rs_meta,
        visibilities,
    ) {
        Ok(rs) => rs,
        Err(_) => {
            emit_diag(
                ordinal,
                started,
                false,
                PsoFailureCategory::UnsupportedShader,
                STAGE_ROOT_OVERLAP_REFUSAL_ERROR,
            );
            return Err(GpuError::InvalidArgument(STAGE_ROOT_OVERLAP_REFUSAL_ERROR));
        }
    };
    let compiled = match ctx
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            &pending.raw_bytecode,
            ShaderStage::Compute,
            Some(cs_rs_meta.as_ref()),
            compile_options,
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            let (category, error) = classify_shader_bridge_error(&err);
            emit_diag(ordinal, started, false, category, error);
            return Err(GpuError::InvalidArgument(error));
        }
    };
    let exceeded_words = compiled.exceeded_budget_words.or_else(|| {
        crate::device::exceeds_host_spirv_word_budget(compiled.words.len(), max_spirv_words)
            .then_some(compiled.words.len())
    });
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        trace_pso_slow_compile(
            ord,
            PsoTraceStage::Compute,
            compile_us,
            exceeded_words.unwrap_or(compiled.words.len()),
            compiled.required_subgroup_size,
            compiled.cache_hit,
        );
    }
    if let Some(word_count) = exceeded_words {
        if let Some(ord) = ordinal {
            trace_pso_spirv_budget_exceeded(
                ord,
                PsoTraceStage::Compute,
                word_count,
                max_spirv_words,
            );
        }
        emit_diag(
            ordinal,
            started,
            compiled.cache_hit,
            PsoFailureCategory::UnsupportedShader,
            COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
        );
        return Err(GpuError::Unsupported(COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR));
    }
    let translate_us = translate_timer.elapsed_us();
    translate_timer.stop();
    let meta =
        parse_compute_spirv_meta_with_roots(&compiled.words, Some(&pending.rs_meta.parameters));
    let uses_directly_indexed_heap = parse_spirv_uses_directly_indexed_heap(
        &[&compiled.words],
        Some(&pending.rs_meta.parameters),
    );
    let scanned = meta.mutating_va_translated.then(|| {
        crate::pipeline::scan_mutating_va_sources(&compiled.words, &pending.rs_meta.parameters)
    });
    let (mutating_root_const_va_pairs, mutating_root_const_shifted_vas, mutating_indirect_va_descs) =
        match scanned {
            Some(s) => (
                Arc::<[crate::pipeline::RootConstVaPair]>::from(s.root_const_va_pairs),
                Arc::<[crate::pipeline::RootConstShiftedVa]>::from(s.root_const_shifted_vas),
                Arc::<[crate::pipeline::IndirectVaRootDesc]>::from(s.indirect_va_descs),
            ),
            None => (Arc::from([]), Arc::from([]), Arc::from([])),
        };
    if crate::rt_control::rt_diag_validate_env_enabled()
        && (meta.mutating_va_translated || meta.uses_bvh_software_traversal)
    {
        let digest =
            crate::rt_control::format_pso_hash_prefix(raw_bytecode_digest(&pending.raw_bytecode));
        eprintln!(
            "[rt-pso-map] digest={digest} words={} bvh_sw={} mut_va={} rc_pairs={} rc_shifted={} indirect_descs={} telem_param={:?}",
            compiled.words.len(),
            meta.uses_bvh_software_traversal,
            meta.mutating_va_translated,
            mutating_root_const_va_pairs.len(),
            mutating_root_const_shifted_vas.len(),
            mutating_indirect_va_descs.len(),
            meta.bvh_telemetry_root_param,
        );
    }
    let (va_rs_meta, force_augment) =
        if meta.uses_va_translated_bda || meta.bvh_telemetry_root_param.is_some() {
            let mut aug = pending.rs_meta.clone();
            if meta.uses_va_translated_bda {
                let (with_va, _va_param) = aug.with_appended_va_table_param();
                aug = with_va;
            }
            if meta.bvh_telemetry_root_param.is_some() {
                let (with_telem, _telem_param) = aug.with_appended_bvh_telemetry_param();
                aug = with_telem;
            }
            (Some(aug), true)
        } else {
            (None, false)
        };
    let effective_rs_meta = va_rs_meta.as_ref().unwrap_or(&pending.rs_meta);
    let (effective_root_signature, augmented_rs) =
        match get_or_create_augmented_root_signature_with_force_in(
            &ctx.host,
            &ctx.reaper,
            &ctx.inline_sampler_root_sigs,
            base_root_signature,
            effective_rs_meta,
            base_owner.and_then(|owner| owner.visibilities()),
            &compiled.inline_static_samplers,
            force_augment,
        ) {
            Ok(resolved) => resolved,
            Err(err) => {
                emit_diag(
                    ordinal,
                    started,
                    compiled.cache_hit,
                    PsoFailureCategory::HostPipelineError,
                    classify_host_pipeline_error(&err),
                );
                return Err(err);
            }
        };
    let owned_root_signature = augmented_rs.or_else(|| base_owner.cloned());
    Ok(ResolvedCompute {
        root_signature: effective_root_signature,
        owned_root_signature,
        cs_words: SpirvModule::translated(
            &pending.mem_charge,
            Arc::clone(&compiled.words),
            compiled.store,
        ),
        cs_subgroup_size: compiled.required_subgroup_size,
        meta: Some(meta),
        uses_directly_indexed_heap: Some(uses_directly_indexed_heap),
        mutating_root_const_va_pairs: Some(mutating_root_const_va_pairs),
        mutating_root_const_shifted_vas: Some(mutating_root_const_shifted_vas),
        mutating_indirect_va_descs: Some(mutating_indirect_va_descs),
        cache_hit: compiled.cache_hit,
        translate_us,
    })
}
