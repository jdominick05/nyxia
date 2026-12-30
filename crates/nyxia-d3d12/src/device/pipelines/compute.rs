//! Compute pipeline-state validation and creation (`CreateComputePipelineState`).

use crate::bytecode_intern::SharedBytecode;
use crate::com::{ComPtr, E_INVALIDARG, E_POINTER, GUID, HRESULT};
use crate::compute_translation::{
    ComputeMaterializerContext, PendingComputeTranslation, raw_bytecode_digest,
};
use crate::device::return_device_child;
use crate::mem_ledger::{BlobLedger, PendingBlobCharge};
use crate::mesh_compute_templates::ComputePsoCanonicalKey;
use crate::pipeline::{
    ComputePipelineTemplate, ID3D12PipelineState, MaterializeKind,
    new_compute_pipeline_with_shared_template,
};
use crate::root_sig::{ID3D12RootSignature, NyrsRootSignature};
use crate::shader_capture::CapturePipelineKind;
use crate::skip_ledger::PipelineIdentity;
use crate::trace::{
    GuestPsoCreateTimer, PsoDiagEvent, PsoFailureCategory, PsoStageKind, PsoTraceStage,
    classify_host_pipeline_error, d3d12_trace_enabled, next_pso_ordinal, record_pso_create_call,
    record_pso_created, record_pso_unique_canonical, record_successful_compute_pso,
    snapshot_gpu_execution_milestones, trace_device_slot, trace_pso_diag,
};
use crate::types::D3D12_COMPUTE_PIPELINE_STATE_DESC;
use gantry_host_api::RootSignatureId;
use gantry_host_api::pipeline::ShaderStage;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::super::ID3D12Device;
use super::config::max_host_spirv_words;
use super::root_signature::{lookup_root_signature_owner, xbox_unavailable_or_fail};

/// Validate the shared compute-PSO descriptor fields for slots 11 and Xbox slot 62.
///
/// Checks the compute shader bytecode pointer/length and resolves the live root signature
/// COM object, returning its host handle and copied root-signature metadata. No host calls
/// or shader compilation happen here.
pub(in crate::device) unsafe fn validate_compute_pipeline_state(
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
) -> Result<(RootSignatureId, NyrsRootSignature), HRESULT> {
    if desc.cs.shader_bytecode.is_null() || desc.cs.byte_length == 0 {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(desc.root_signature) }) else {
        return Err(E_INVALIDARG);
    };
    let root_sig: RootSignatureId = rs.state.id;
    let rs_meta = NyrsRootSignature {
        parameters: rs.state.parameters.clone(),
        static_samplers: rs.state.static_samplers.clone(),
    };
    Ok((root_sig, rs_meta))
}

/// Compile and create the shared compute pipeline object for slots 11 and Xbox slot 62.
///
/// Compiles the compute shader through the device shader cache with root metadata and creates
/// the Gantry compute pipeline, mapping every compile or host error to `E_FAIL`.
pub(in crate::device) unsafe fn create_compute_pipeline_state_object(
    dev: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    root_signature: RootSignatureId,
    rs_meta: &NyrsRootSignature,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe {
        create_compute_pipeline_state_object_with_budget(
            dev,
            desc,
            root_signature,
            rs_meta,
            max_host_spirv_words(),
        )
    }
}

pub(in crate::device) unsafe fn create_compute_pipeline_state_object_with_budget(
    dev: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    root_signature: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    let _guest_pso_timer = GuestPsoCreateTimer::new(PsoStageKind::Compute);
    // SAFETY: Caller validated non-null shader bytecode pointer and non-zero length.
    let cs_bytes = unsafe {
        std::slice::from_raw_parts(desc.cs.shader_bytecode as *const u8, desc.cs.byte_length)
    };
    let trace_on = d3d12_trace_enabled();
    let ordinal = (trace_on || crate::frame_inspect::is_enabled()).then(next_pso_ordinal);
    let started = trace_on.then(std::time::Instant::now);

    // Identity is pre-translation (#783 Option A): the template is keyed by the raw guest
    // bytecode digest and the base root signature, so a canonical hit never translates again and
    // never copies the bytecode: the key is hashed from the borrowed guest slice and looked up
    // first. Only a miss retains an owned copy (the guest slice cannot outlive this call).
    // Translation itself runs through `ComputePipelineTemplate::resolve`: below for
    // Windows-origin devices and the eager override, otherwise at first bind or in a prewarm job.
    let cs_raw_digest = raw_bytecode_digest(cs_bytes);
    let key = ComputePsoCanonicalKey::new(root_signature, cs_raw_digest, max_spirv_words);
    let identity = PipelineIdentity::new(
        CapturePipelineKind::Compute,
        rs_meta,
        &[(ShaderStage::Compute, cs_raw_digest)],
    );
    // Canonical dedup: identical raw compute PSOs over the same base root signature share one
    // template (and its host pipeline). The registry lock covers only the map operation, never
    // a translation or a host pipeline create.
    let (template, is_new_canonical) = match dev.state.compute_pso_registry.get(&key) {
        Some(existing) => (existing, false),
        None => {
            dev.state.shader_cache.record_pipeline(
                CapturePipelineKind::Compute,
                rs_meta,
                &[(ShaderStage::Compute, cs_bytes)],
            );
            let pending = PendingComputeTranslation {
                mem_charge: PendingBlobCharge::new(
                    BlobLedger::process(),
                    (cs_raw_digest, cs_bytes.len()),
                    None,
                ),
                raw_bytecode: SharedBytecode::intern(cs_raw_digest, cs_bytes),
                rs_meta: rs_meta.clone(),
                ctx: ComputeMaterializerContext {
                    shader_cache: Arc::clone(&dev.state.shader_cache),
                    host: Arc::clone(&dev.state.host),
                    reaper: Arc::clone(&dev.state.deferred_host_handle_reaper),
                    inline_sampler_root_sigs: Arc::clone(&dev.state.inline_sampler_root_sigs),
                },
            };
            let candidate = ComputePipelineTemplate::new_pending(
                root_signature,
                lookup_root_signature_owner(dev, root_signature),
                pending,
                cs_raw_digest,
                max_spirv_words,
                ordinal,
            );
            // A racing create may still win the intern; `intern` re-checks under its lock.
            candidate.intern_with_telemetry(
                &dev.state.compute_pso_registry,
                dev.state.usage_journal(),
                Some(&dev.state.lead_time),
                Some(&dev.state.heavy_gate),
            )
        }
    };

    // Windows-origin devices (and `NYXIA_EAGER_TRANSLATION=1` / `NYXIA_EAGER_PIPELINES=1`)
    // translate inside `CreateComputePipelineState`, so malformed or over-budget shaders keep
    // failing at create. `NYXIA_EAGER_PIPELINES=1` additionally creates the host pipeline here
    // and reports create-time host failures (including the Xbox unavailable fallback).
    // Otherwise the host pipeline stays deferred until first bind/dispatch or a prewarm job.
    let eager_pipelines = dev.state.eager_pipelines.load(Ordering::Relaxed);
    if !dev.state.defers_translation() {
        let outcome = if eager_pipelines {
            template
                .materialize_owned(
                    &dev.state.host,
                    &dev.state.deferred_host_handle_reaper,
                    MaterializeKind::Eager,
                )
                .map(|_| ())
        } else {
            template.resolve(MaterializeKind::Eager).map(|_| ())
        };
        if let Err(err) = outcome {
            let err_name = classify_host_pipeline_error(&err);
            // Translation, budget and root-signature failures were already traced by the
            // translation leader; a host pipeline failure after a successful translation is
            // reported here.
            if let (Some(ord), Some(t0), Some(resolved)) = (ordinal, started, template.resolved()) {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Compute,
                    duration_us,
                    cache_hit: resolved.cache_hit,
                    category: PsoFailureCategory::HostPipelineError,
                    error: err_name,
                    ok_count,
                });
            }
            return xbox_unavailable_or_fail(dev, PsoTraceStage::Compute, ordinal, err_name)
                .inspect(|pso| pso.state.set_identity(identity));
        }
    }

    // Count a new canonical template only once creation succeeded: a failed eager translation or
    // host create returned above and must not inflate `unique_canonical`.
    if is_new_canonical {
        record_pso_unique_canonical(PsoStageKind::Compute);
        // Persistent-usage prewarm: enqueue only what a previous session actually bound. A
        // deferred template is translated and materialized by the prewarm worker, off the guest
        // thread and ahead of its first bind.
        crate::pipeline_usage::prewarm_compute_from_journal(
            &dev.state.prewarm,
            &template,
            eager_pipelines,
        );
        // Cold-compute prewarm (`NYXIA_PREWARM_COLD_COMPUTE`, tri-state):
        // - `1|true|yes|on`: always enqueue unseen canonical compute templates at `RANK_BACKGROUND`.
        // - `0|false|no|off`: never enqueue unseen canonical compute templates.
        // - unset/auto: enqueue at `RANK_BACKGROUND` only when the usage journal is absent or has
        //   zero loaded entries (evaluated here because the usage journal attaches after device
        //   creation). Warm sessions (`loaded_entries() > 0`) stay strictly usage-ranked.
        let journal_loaded_entries = dev
            .state
            .usage_journal()
            .map_or(0, |journal| journal.loaded_entries());
        let cold_mode = dev.state.prewarm_cold_compute.load(Ordering::Relaxed);
        if !eager_pipelines
            && crate::pipeline_prewarm::should_prewarm_cold_compute(
                cold_mode,
                journal_loaded_entries,
            )
            && template
                .usage_tracker()
                .is_none_or(|t| !t.has_known_variants())
        {
            dev.state.prewarm.enqueue(
                crate::pipeline_prewarm::RANK_BACKGROUND,
                crate::pipeline_prewarm::PrewarmTarget::Compute(Arc::clone(&template)),
            );
        }
    }
    // `successful_compute_psos` counts successful guest creates; it implies neither that the
    // shader was translated nor that the host pipeline exists yet (see `pso_materialized_compute`).
    let ok_count = record_successful_compute_pso();
    record_pso_created(PsoStageKind::Compute);
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Compute,
            duration_us,
            cache_hit: template.resolved().is_some_and(|r| r.cache_hit),
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
    }
    // SPIR-V-derived metadata is known here only when translation already ran; a deferred PSO
    // resolves it inside its single-flight leader and `PipelineState::compute_meta` reads it back
    // from the template at bind, never from these placeholder defaults.
    let compute_meta = template.resolved_meta().unwrap_or_default();
    let pso = new_compute_pipeline_with_shared_template(
        Arc::clone(&dev.state.host),
        template,
        rs_meta.parameters.clone(),
        compute_meta,
    );
    pso.state.set_identity(identity);
    Ok(pso)
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_compute_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(11, "CreateComputePipelineState", this);
    record_pso_create_call(11);
    if pp_pipeline_state.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { &*desc };
    let (root_sig, rs_meta) = match unsafe { validate_compute_pipeline_state(d) } {
        Ok(validated) => validated,
        Err(hr) => return hr,
    };
    let pso = match unsafe { create_compute_pipeline_state_object(dev, d, root_sig, &rs_meta) } {
        Ok(pso) => pso,
        Err(hr) => return hr,
    };
    return_device_child(this, pso, riid, pp_pipeline_state)
}
}
