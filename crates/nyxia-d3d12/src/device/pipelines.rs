//! Root signatures, compute/graphics PSOs, pipeline-state streams, and SPIR-V word-budget helpers.

use crate::com::{ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT};
use crate::pipeline::{
    GraphicsPipelineTemplate, ID3D12PipelineState, OwnedAugmentedRootSignature,
    create_host_graphics_pipeline, new_compute_pipeline, new_graphics_pipeline,
};
use crate::root_sig::{ID3D12RootSignature, NyrsRootSignature, new_root_signature};
use crate::shader::{InlineStaticSampler, ShaderCompileOptions};
use crate::trace::{
    PsoDiagEvent, PsoFailureCategory, PsoHostErrDetail, PsoStreamRejectDetail, PsoTraceStage,
    classify_host_pipeline_error, classify_shader_bridge_error, d3d12_trace_enabled,
    next_pso_ordinal, record_successful_compute_pso, record_successful_graphics_pso,
    snapshot_gpu_execution_milestones, trace_create_pipeline_state,
    trace_create_root_signature_failure, trace_device_slot, trace_pso_diag,
    trace_pso_host_err_detail, trace_pso_slow_compile, trace_pso_spirv_budget_exceeded,
    trace_pso_stream_reject,
};
use crate::types::{
    D3D12_APPEND_ALIGNED_ELEMENT, D3D12_BLEND_DESC, D3D12_CACHED_PIPELINE_STATE,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCIL_DESC1,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
    D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD, D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE,
    D3D12_RASTERIZER_DESC, D3D12_RT_FORMAT_ARRAY, D3D12_SHADER_BYTECODE, DXGI_FORMAT,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC, d3d12_depth_to_gantry, d3d12_raster_to_gantry,
    d3d12_rt_blend_to_gantry, d3d12_topology_type_to_gantry, dxgi_to_format, dxgi_to_vertex_format,
    vertex_format_byte_size,
};
use gantry_host_api::RootSignatureId;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, RenderTargetState, ShaderCode,
    ShaderDesc, ShaderStage, VertexElement,
};
use gantry_host_api::resource::Format;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::{Arc, Mutex, OnceLock};

use super::descriptors::format_name;
use super::{DeviceOrigin, ID3D12Device, is_active_device, return_com_interface};

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_root_signature(
    this: *mut c_void,
    _node_mask: u32,
    blob_with_root_signature: *const c_void,
    blob_length_in_bytes: usize,
    riid: *const GUID,
    pp_root_signature: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(16, "CreateRootSignature", this);
    if pp_root_signature.is_null() {
        trace_create_root_signature_failure("arg", E_POINTER, "null_pp_root_signature", None);
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_create_root_signature_failure("arg", E_INVALIDARG, "invalid_device", None);
        return E_INVALIDARG;
    };
    if blob_with_root_signature.is_null() || blob_length_in_bytes == 0 {
        trace_create_root_signature_failure("arg", E_INVALIDARG, "null_or_empty_blob", None);
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes valid blob pointer of `blob_length_in_bytes`.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob_with_root_signature as *const u8, blob_length_in_bytes)
    };
    let Some(nyrs) = NyrsRootSignature::decode(bytes) else {
        trace_create_root_signature_failure("decode", E_INVALIDARG, "nyrs_decode_failed", None);
        return E_INVALIDARG;
    };
    let id = match nyrs.create_on_host(&*dev.state.host) {
        Ok(id) => id,
        Err(err) => {
            if d3d12_trace_enabled() {
                trace_create_root_signature_failure("host", E_FAIL, &err.to_string(), Some(&nyrs));
            }
            return E_FAIL;
        }
    };
    let rs_for_trace = d3d12_trace_enabled().then(|| nyrs.clone());
    let rs = new_root_signature(
        Arc::clone(&dev.state.host),
        id,
        nyrs.parameters,
        nyrs.static_samplers,
    );
    let hr = return_com_interface(rs, riid, pp_root_signature);
    if hr < 0 {
        trace_create_root_signature_failure(
            "com",
            hr,
            "return_com_interface_failed",
            rs_for_trace.as_ref(),
        );
    }
    hr
}
}

/// Validate the shared compute-PSO descriptor fields for slots 11 and Xbox slot 62.
///
/// Checks the compute shader bytecode pointer/length and resolves the live root signature
/// COM object, returning its host handle and copied root-signature metadata. No host calls
/// or shader compilation happen here.
pub(super) unsafe fn validate_compute_pipeline_state(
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

/// Default maximum SPIR-V module size (in 32-bit words, i.e. 4 MiB) accepted for host pipeline
/// creation before failing closed with `E_FAIL`.
pub const DEFAULT_MAX_HOST_SPIRV_WORDS: usize = 1_000_000;

const COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR: &str = "compiled_spirv_exceeds_budget";

/// Parse the optional `NYXIA_MAX_SPIRV_WORDS` setting.
///
/// Whitespace is trimmed before parsing as `usize`. A value of `0` disables the budget (unlimited);
/// `None` or any parse error falls back to [`DEFAULT_MAX_HOST_SPIRV_WORDS`].
#[must_use]
pub fn parse_max_host_spirv_words(raw: Option<&str>) -> usize {
    let Some(text) = raw else {
        return DEFAULT_MAX_HOST_SPIRV_WORDS;
    };
    text.trim()
        .parse::<usize>()
        .unwrap_or(DEFAULT_MAX_HOST_SPIRV_WORDS)
}

/// Cached process-wide host SPIR-V word-count budget read from `NYXIA_MAX_SPIRV_WORDS`.
#[must_use]
pub fn max_host_spirv_words() -> usize {
    static MAX_WORDS: OnceLock<usize> = OnceLock::new();
    *MAX_WORDS.get_or_init(|| {
        let raw = std::env::var("NYXIA_MAX_SPIRV_WORDS").ok();
        parse_max_host_spirv_words(raw.as_deref())
    })
}

/// Returns `true` when `limit` is non-zero and `word_len` exceeds `limit`.
#[inline]
#[must_use]
pub(crate) const fn exceeds_host_spirv_word_budget(word_len: usize, limit: usize) -> bool {
    limit > 0 && word_len > limit
}

/// Compile and create the shared compute pipeline object for slots 11 and Xbox slot 62.
///
/// Compiles the compute shader through the device shader cache with root metadata and creates
/// the Gantry compute pipeline, mapping every compile or host error to `E_FAIL`.
pub(super) unsafe fn create_compute_pipeline_state_object(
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

/// Resolve the base `RootSignatureId` or a device-cached augmented
/// [`OwnedAugmentedRootSignature`] when a compiled shader carries inline
/// constant `SQ_IMG_SAMP` descriptors.
pub(super) fn get_or_create_augmented_root_signature(
    dev: &ID3D12Device,
    base_id: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    inline_samplers: &[InlineStaticSampler],
) -> gantry_host_api::GpuResult<(RootSignatureId, Option<Arc<OwnedAugmentedRootSignature>>)> {
    if inline_samplers.is_empty() {
        return Ok((base_id, None));
    }
    let key = (rs_meta.encode(), inline_samplers.to_vec());
    let mut cache = dev
        .state
        .inline_sampler_root_sigs
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(owned) = cache.get(&key) {
        return Ok((owned.id(), Some(Arc::clone(owned))));
    }
    let id = rs_meta.create_augmented_on_host(dev.state.host.as_ref(), inline_samplers)?;
    let owned = Arc::new(OwnedAugmentedRootSignature::new(
        Arc::clone(&dev.state.host),
        id,
    ));
    cache.insert(key, Arc::clone(&owned));
    Ok((id, Some(owned)))
}

pub(super) unsafe fn create_compute_pipeline_state_object_with_budget(
    dev: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    root_signature: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    // SAFETY: Caller validated non-null shader bytecode pointer and non-zero length.
    let cs_bytes = unsafe {
        std::slice::from_raw_parts(desc.cs.shader_bytecode as *const u8, desc.cs.byte_length)
    };
    let trace_on = d3d12_trace_enabled();
    let ordinal = trace_on.then(next_pso_ordinal);
    let started = trace_on.then(std::time::Instant::now);
    let compiled = match dev
        .state
        .shader_cache
        .get_or_compile_with_root_info_and_budget(
            cs_bytes,
            ShaderStage::Compute,
            Some(rs_meta),
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, started) {
                let (category, error) = classify_shader_bridge_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Compute,
                    duration_us,
                    cache_hit: false,
                    category,
                    error,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let exceeded_words = compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(compiled.words.len(), max_spirv_words)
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
        if let (Some(ord), Some(t0)) = (ordinal, started) {
            let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
            let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
            trace_pso_spirv_budget_exceeded(
                ord,
                PsoTraceStage::Compute,
                word_count,
                max_spirv_words,
            );
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Compute,
                duration_us,
                cache_hit: compiled.cache_hit,
                category: PsoFailureCategory::UnsupportedShader,
                error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                ok_count,
            });
        }
        return Err(E_FAIL);
    }
    let (effective_root_signature, _augmented_rs) = match get_or_create_augmented_root_signature(
        dev,
        root_signature,
        &rs_meta,
        &compiled.inline_static_samplers,
    ) {
        Ok(id) => id,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, started) {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Compute,
                    duration_us,
                    cache_hit: compiled.cache_hit,
                    category: PsoFailureCategory::HostPipelineError,
                    error: classify_host_pipeline_error(&err),
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let mut pipe_desc = ComputePipelineDesc::new(
        effective_root_signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&compiled.words),
            "main",
        ),
    );
    if let Some(size) = compiled.required_subgroup_size {
        pipe_desc = pipe_desc.with_subgroup_size(size);
    }
    let id = match dev.state.host.create_compute_pipeline(&pipe_desc) {
        Ok(id) => id,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, started) {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Compute,
                    duration_us,
                    cache_hit: compiled.cache_hit,
                    category: PsoFailureCategory::HostPipelineError,
                    error: classify_host_pipeline_error(&err),
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let ok_count = record_successful_compute_pso();
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Compute,
            duration_us,
            cache_hit: compiled.cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
    }
    Ok(new_compute_pipeline(Arc::clone(&dev.state.host), id))
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_compute_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(11, "CreateComputePipelineState", this);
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
    return_com_interface(pso, riid, pp_pipeline_state)
}
}

/// Build the paired Vertex/Pixel diagnostic events emitted when graphics PSO descriptor
/// validation rejects a pipeline after both shaders have already compiled.
pub(super) fn graphics_pso_validation_failure_events(
    ordinal: u64,
    vs_duration_us: u64,
    vs_cache_hit: bool,
    ps_duration_us: u64,
    ps_cache_hit: bool,
    error: &'static str,
    ok_count: u64,
) -> [PsoDiagEvent; 2] {
    [
        PsoDiagEvent {
            ordinal,
            stage: PsoTraceStage::Vertex,
            duration_us: vs_duration_us,
            cache_hit: vs_cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        },
        PsoDiagEvent {
            ordinal,
            stage: PsoTraceStage::Pixel,
            duration_us: ps_duration_us,
            cache_hit: ps_cache_hit,
            category: PsoFailureCategory::InvalidDescriptor,
            error,
            ok_count,
        },
    ]
}

fn trace_graphics_pso_validation_failure(
    ordinal: Option<u64>,
    vs_duration_us: Option<u64>,
    vs_cache_hit: bool,
    ps_duration_us: Option<u64>,
    ps_cache_hit: bool,
    error: &'static str,
) {
    if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us) {
        let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
        for event in graphics_pso_validation_failure_events(
            ord,
            vs_us,
            vs_cache_hit,
            ps_us,
            ps_cache_hit,
            error,
            ok_count,
        ) {
            trace_pso_diag(event);
        }
    }
}

/// Normalize a translated D3D12 [`DepthState`] against the pipeline's depth attachment format.
///
/// Per D3D12 pipeline semantics:
/// - With no depth/stencil attachment (`None` / `DXGI_FORMAT_UNKNOWN`), depth testing, depth
///   writes, and stencil testing are all inactive.
/// - With a depth-only attachment (`!format.has_stencil()`), stencil testing is inactive.
/// - With a combined depth/stencil attachment (`format.has_stencil()`), the state is preserved.
pub(crate) fn sanitize_d3d12_depth_state(
    mut depth: DepthState,
    depth_format: Option<Format>,
) -> DepthState {
    match depth_format {
        None => {
            depth.test = false;
            depth.write = false;
            depth.stencil = None;
        }
        Some(fmt) if !fmt.has_stencil() => {
            depth.stencil = None;
        }
        Some(_) => {}
    }
    depth
}

pub(super) const MAX_INPUT_SEMANTIC_NAME_LEN: usize = 256;

#[derive(Clone, Copy)]
pub(super) struct InputLayoutElem {
    pub(super) semantic_index: u32,
    pub(super) format: DXGI_FORMAT,
    pub(super) input_slot: u32,
    pub(super) aligned_byte_offset: u32,
    pub(super) input_slot_class: u32,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct BuiltInputLayout {
    pub(super) vertices: Vec<VertexElement>,
    pub(super) per_instance_slots: Vec<u32>,
}

fn is_vertex_system_semantic(name: &str) -> bool {
    name.eq_ignore_ascii_case("SV_VertexID")
        || name.eq_ignore_ascii_case("SV_InstanceID")
        || name.eq_ignore_ascii_case("SV_PrimitiveID")
}

/// Extract non-system-value vertex shader inputs (`(semantic_name, semantic_index, register)`)
/// from a DXBC `ISGN`/`ISG1` signature chunk.
///
/// Mirrors `dxil/emit/setup.rs` and `nobc_fssm/stage_io.rs`, returning an empty list for non-DXBC
/// bytecode (such as raw SPIR-V) or shaders with only system-value inputs.
pub(super) fn collect_vs_input_semantics(vs_bytes: &[u8]) -> Vec<(String, u32, u32)> {
    let Ok(container) = crate::dxbc::parse_dxbc_container(vs_bytes) else {
        return Vec::new();
    };
    container
        .inputs
        .into_iter()
        .filter(|el| el.system_value_type == 0 && !is_vertex_system_semantic(&el.semantic_name))
        .map(|el| (el.semantic_name, el.semantic_index, el.register))
        .collect()
}

/// Read a bounded NUL-terminated UTF-8 semantic name from a `D3D12_INPUT_ELEMENT_DESC`.
///
/// # Safety
/// When non-null, `ptr` must be valid for reads up to the terminating NUL byte or
/// `MAX_INPUT_SEMANTIC_NAME_LEN + 1` bytes, whichever comes first.
pub(super) unsafe fn read_input_semantic_name(ptr: *const u8) -> Result<String, &'static str> {
    if ptr.is_null() {
        return Err("invalid_input_semantic");
    }
    let mut bytes = Vec::new();
    for i in 0..=MAX_INPUT_SEMANTIC_NAME_LEN {
        // SAFETY: Caller guarantees `ptr` is readable through the NUL terminator or bound.
        let b = unsafe { ptr.add(i).read() };
        if b == 0 {
            return std::str::from_utf8(&bytes)
                .map(str::to_owned)
                .map_err(|_| "invalid_input_semantic");
        }
        if i == MAX_INPUT_SEMANTIC_NAME_LEN {
            return Err("invalid_input_semantic");
        }
        bytes.push(b);
    }
    Err("invalid_input_semantic")
}

pub(super) fn build_vertex_input_layout(
    elems: &[InputLayoutElem],
    vs_inputs: &[(String, u32, u32)],
    mut read_semantic: impl FnMut(usize) -> Result<String, &'static str>,
) -> Result<BuiltInputLayout, &'static str> {
    let vs_input_map: Option<HashMap<(String, u32), u32>> = if vs_inputs.is_empty() {
        None
    } else {
        let mut map = HashMap::with_capacity(vs_inputs.len());
        for (name, sem_idx, reg) in vs_inputs {
            map.entry((name.to_ascii_uppercase(), *sem_idx))
                .or_insert(*reg);
        }
        Some(map)
    };

    let mut vertices = Vec::with_capacity(elems.len());
    let mut per_instance_slots = Vec::new();
    let mut slot_offsets: HashMap<u32, u32> = HashMap::new();
    let mut used_locations: HashSet<u32> = HashSet::new();

    for (idx, elem) in elems.iter().enumerate() {
        let vfmt = dxgi_to_vertex_format(elem.format).ok_or("unsupported_vertex_format")?;
        let offset = if elem.aligned_byte_offset == D3D12_APPEND_ALIGNED_ELEMENT {
            *slot_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        let next_offset = offset
            .checked_add(vertex_format_byte_size(vfmt))
            .ok_or("invalid_vertex_offset")?;
        slot_offsets.insert(elem.input_slot, next_offset);
        if elem.input_slot_class == 1 && !per_instance_slots.contains(&elem.input_slot) {
            per_instance_slots.push(elem.input_slot);
        }

        if let Some(map) = &vs_input_map {
            let sem_name = read_semantic(idx)?;
            let key = (sem_name.to_ascii_uppercase(), elem.semantic_index);
            if let Some(&location) = map.get(&key) {
                if !used_locations.insert(location) {
                    return Err("duplicate_vertex_location");
                }
                vertices.push(VertexElement::new(location, elem.input_slot, offset, vfmt));
            }
        } else {
            vertices.push(VertexElement::new(
                idx as u32,
                elem.input_slot,
                offset,
                vfmt,
            ));
        }
    }

    if let Some(map) = &vs_input_map {
        if map.values().any(|reg| !used_locations.contains(reg)) {
            return Err("missing_vertex_input");
        }
    }

    Ok(BuiltInputLayout {
        vertices,
        per_instance_slots,
    })
}

/// Resolve `D3D12_INPUT_ELEMENT_DESC` entries against the vertex shader's `ISGN`/`ISG1`
/// signature registers, falling back to positional indices when no non-SV signature inputs exist.
///
/// # Safety
/// Each non-null `semantic_name` in `elems` must point to a readable NUL-terminated string
/// (bounded by `MAX_INPUT_SEMANTIC_NAME_LEN`).
pub(super) unsafe fn resolve_vertex_input_layout(
    elems: &[D3D12_INPUT_ELEMENT_DESC],
    vs_bytes: &[u8],
) -> Result<BuiltInputLayout, &'static str> {
    let vs_inputs = collect_vs_input_semantics(vs_bytes);
    let parsed: Vec<InputLayoutElem> = elems
        .iter()
        .map(|elem| InputLayoutElem {
            semantic_index: elem.semantic_index,
            format: elem.format,
            input_slot: elem.input_slot,
            aligned_byte_offset: elem.aligned_byte_offset,
            input_slot_class: elem.input_slot_class,
        })
        .collect();
    build_vertex_input_layout(&parsed, &vs_inputs, |idx| {
        // SAFETY: Caller guarantees valid readable semantic strings when non-null.
        unsafe { read_input_semantic_name(elems[idx].semantic_name) }
    })
}

/// Compile and create the shared graphics pipeline object for slots 10 and 47.
///
/// Preserves exact error ordering and paired Vertex/Pixel `NYXIA_TRACE_D3D12` PSO diagnostics.
unsafe fn create_graphics_pipeline_state_object(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe { create_graphics_pipeline_state_object_with_budget(dev, d, max_host_spirv_words()) }
}

pub(super) unsafe fn create_graphics_pipeline_state_object_with_budget(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe { create_graphics_pipeline_state_object_with_budget_slot(dev, d, max_spirv_words, 10) }
}

unsafe fn create_graphics_pipeline_state_object_with_budget_slot(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    max_spirv_words: usize,
    slot: u32,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    if d.vs.shader_bytecode.is_null() || d.vs.byte_length == 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_vs",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    if d.ps.shader_bytecode.is_null() || d.ps.byte_length == 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_ps",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(d.root_signature) }) else {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "invalid_desc",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    };
    // SAFETY: Caller passes valid VS bytecode slice.
    let vs_bytes =
        unsafe { std::slice::from_raw_parts(d.vs.shader_bytecode as *const u8, d.vs.byte_length) };
    // SAFETY: Caller passes valid PS bytecode slice.
    let ps_bytes =
        unsafe { std::slice::from_raw_parts(d.ps.shader_bytecode as *const u8, d.ps.byte_length) };
    let rs_meta = NyrsRootSignature {
        parameters: rs.state.parameters.clone(),
        static_samplers: rs.state.static_samplers.clone(),
    };
    let trace_on = d3d12_trace_enabled();
    let ordinal = trace_on.then(next_pso_ordinal);
    // Compile PS first so VS receives exact `force_sampler_table` and a
    // non-overlapping `inline_sampler_base_offset`; if PS had no sampler table
    // and VS discovers inline samplers, recompile PS with `force_sampler_table = true`
    // so both stages emit strictly identical push-constant blocks.
    let ps_started = trace_on.then(std::time::Instant::now);
    let mut ps_compiled = match dev
        .state
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            ps_bytes,
            ShaderStage::Fragment,
            Some(&rs_meta),
            ShaderCompileOptions::default(),
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, ps_started) {
                let (category, error) = classify_shader_bridge_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let ps_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: false,
                    category,
                    error,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let mut ps_duration_us =
        ps_started.map(|t0| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
    let mut ps_cache_hit = ps_compiled.cache_hit;
    let ps_exceeded = ps_compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(ps_compiled.words.len(), max_spirv_words)
            .then_some(ps_compiled.words.len())
    });
    if let Some(word_count) = ps_exceeded {
        if let (Some(ord), Some(ps_us)) = (ordinal, ps_duration_us) {
            let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
            trace_pso_spirv_budget_exceeded(ord, PsoTraceStage::Pixel, word_count, max_spirv_words);
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Pixel,
                duration_us: ps_us,
                cache_hit: ps_cache_hit,
                category: PsoFailureCategory::UnsupportedShader,
                error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                ok_count,
            });
        }
        return Err(E_FAIL);
    }

    let ps_has_table =
        !rs_meta.static_samplers.is_empty() || !ps_compiled.inline_static_samplers.is_empty();
    let Some(vs_base_offset) = rs_meta
        .static_samplers
        .len()
        .checked_add(ps_compiled.inline_static_samplers.len())
        .and_then(|n| u32::try_from(n).ok())
    else {
        return Err(E_FAIL);
    };
    let vs_opts = ShaderCompileOptions {
        force_sampler_table: ps_has_table,
        inline_sampler_base_offset: Some(vs_base_offset),
    };
    let vs_started = trace_on.then(std::time::Instant::now);
    let vs_compiled = match dev
        .state
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            vs_bytes,
            ShaderStage::Vertex,
            Some(&rs_meta),
            vs_opts,
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            if let (Some(ord), Some(ps_us), Some(t0)) = (ordinal, ps_duration_us, vs_started) {
                let (category, error) = classify_shader_bridge_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let vs_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: ps_cache_hit,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Vertex,
                    duration_us: vs_us,
                    cache_hit: false,
                    category,
                    error,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let vs_duration_us =
        vs_started.map(|t0| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
    let vs_cache_hit = vs_compiled.cache_hit;
    let vs_exceeded = vs_compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(vs_compiled.words.len(), max_spirv_words)
            .then_some(vs_compiled.words.len())
    });
    if let Some(word_count) = vs_exceeded {
        if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us) {
            let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
            trace_pso_spirv_budget_exceeded(
                ord,
                PsoTraceStage::Vertex,
                word_count,
                max_spirv_words,
            );
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Pixel,
                duration_us: ps_us,
                cache_hit: ps_cache_hit,
                category: PsoFailureCategory::Ok,
                error: "none",
                ok_count,
            });
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Vertex,
                duration_us: vs_us,
                cache_hit: vs_cache_hit,
                category: PsoFailureCategory::UnsupportedShader,
                error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                ok_count,
            });
        }
        return Err(E_FAIL);
    }

    if !ps_has_table && !vs_compiled.inline_static_samplers.is_empty() {
        let ps_retry_started = trace_on.then(std::time::Instant::now);
        let ps_retry_opts = ShaderCompileOptions {
            force_sampler_table: true,
            inline_sampler_base_offset: None,
        };
        ps_compiled = match dev
            .state
            .shader_cache
            .get_or_compile_with_root_options_and_budget(
                ps_bytes,
                ShaderStage::Fragment,
                Some(&rs_meta),
                ps_retry_opts,
                max_spirv_words,
            ) {
            Ok(res) => res,
            Err(err) => {
                if let (Some(ord), Some(vs_us), Some(t0)) =
                    (ordinal, vs_duration_us, ps_retry_started)
                {
                    let (category, error) = classify_shader_bridge_error(&err);
                    let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                    let ps_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Vertex,
                        duration_us: vs_us,
                        cache_hit: vs_cache_hit,
                        category: PsoFailureCategory::Ok,
                        error: "none",
                        ok_count,
                    });
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Pixel,
                        duration_us: ps_us,
                        cache_hit: false,
                        category,
                        error,
                        ok_count,
                    });
                }
                return Err(E_FAIL);
            }
        };
        ps_duration_us =
            ps_retry_started.map(|t0| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
        ps_cache_hit = ps_compiled.cache_hit;
        let ps_retry_exceeded = ps_compiled.exceeded_budget_words.or_else(|| {
            exceeds_host_spirv_word_budget(ps_compiled.words.len(), max_spirv_words)
                .then_some(ps_compiled.words.len())
        });
        if let Some(word_count) = ps_retry_exceeded {
            if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us)
            {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                trace_pso_spirv_budget_exceeded(
                    ord,
                    PsoTraceStage::Pixel,
                    word_count,
                    max_spirv_words,
                );
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Vertex,
                    duration_us: vs_us,
                    cache_hit: vs_cache_hit,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: ps_cache_hit,
                    category: PsoFailureCategory::UnsupportedShader,
                    error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    }

    let mut combined_inline_samplers = Vec::with_capacity(
        ps_compiled.inline_static_samplers.len() + vs_compiled.inline_static_samplers.len(),
    );
    combined_inline_samplers.extend_from_slice(&ps_compiled.inline_static_samplers);
    combined_inline_samplers.extend_from_slice(&vs_compiled.inline_static_samplers);

    let vs_subgroup_size = vs_compiled.required_subgroup_size;
    let ps_subgroup_size = ps_compiled.required_subgroup_size;
    let vs_words = vs_compiled.words;
    let ps_words = ps_compiled.words;

    let (vertices, per_instance_slots) =
        if d.input_layout.num_elements > 0 && !d.input_layout.input_element_descs.is_null() {
            // SAFETY: Caller passes `num_elements` valid `D3D12_INPUT_ELEMENT_DESC` structs.
            let elems = unsafe {
                std::slice::from_raw_parts(
                    d.input_layout.input_element_descs,
                    d.input_layout.num_elements as usize,
                )
            };
            match unsafe { resolve_vertex_input_layout(elems, vs_bytes) } {
                Ok(built) => (built.vertices, built.per_instance_slots),
                Err(reason) => {
                    trace_graphics_pso_validation_failure(
                        ordinal,
                        vs_duration_us,
                        vs_cache_hit,
                        ps_duration_us,
                        ps_cache_hit,
                        reason,
                    );
                    return Err(E_INVALIDARG);
                }
            }
        } else {
            (Vec::new(), Vec::new())
        };

    let rt_count = (d.num_render_targets as usize).min(8);
    let mut render_targets = Vec::with_capacity(rt_count);
    for i in 0..rt_count {
        let Some(fmt) = dxgi_to_format(d.rtv_formats[i]) else {
            trace_graphics_pso_validation_failure(
                ordinal,
                vs_duration_us,
                vs_cache_hit,
                ps_duration_us,
                ps_cache_hit,
                "unsupported_rtv_format",
            );
            return Err(E_INVALIDARG);
        };
        let blend_idx = if d.blend_state.independent_blend_enable != 0 {
            i
        } else {
            0
        };
        let (blend, write_mask) = d3d12_rt_blend_to_gantry(&d.blend_state.render_target[blend_idx]);
        render_targets.push(
            RenderTargetState::new(fmt)
                .with_blend(blend)
                .with_write_mask(write_mask),
        );
    }

    let depth_format = if d.dsv_format == DXGI_FORMAT_UNKNOWN {
        None
    } else {
        match dxgi_to_format(d.dsv_format) {
            Some(f) => Some(f),
            None => {
                trace_graphics_pso_validation_failure(
                    ordinal,
                    vs_duration_us,
                    vs_cache_hit,
                    ps_duration_us,
                    ps_cache_hit,
                    "unsupported_dsv_format",
                );
                return Err(E_INVALIDARG);
            }
        }
    };

    let base_topology = d3d12_topology_type_to_gantry(d.primitive_topology_type);
    let depth =
        sanitize_d3d12_depth_state(d3d12_depth_to_gantry(&d.depth_stencil_state), depth_format);
    let raster = d3d12_raster_to_gantry(&d.rasterizer_state);
    let sample_count = d.sample_desc.count.max(1);

    let (effective_root_signature, augmented_root_signature) =
        match get_or_create_augmented_root_signature(
            dev,
            rs.state.id,
            &rs_meta,
            &combined_inline_samplers,
        ) {
            Ok(id) => id,
            Err(err) => {
                if let (Some(ord), Some(vs_us), Some(ps_us)) =
                    (ordinal, vs_duration_us, ps_duration_us)
                {
                    let err_name = classify_host_pipeline_error(&err);
                    let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Vertex,
                        duration_us: vs_us,
                        cache_hit: vs_cache_hit,
                        category: PsoFailureCategory::Ok,
                        error: "none",
                        ok_count,
                    });
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Pixel,
                        duration_us: ps_us,
                        cache_hit: ps_cache_hit,
                        category: PsoFailureCategory::HostPipelineError,
                        error: err_name,
                        ok_count,
                    });
                }
                return Err(E_FAIL);
            }
        };

    let pipe_desc = GraphicsPipelineDesc {
        root_signature: effective_root_signature,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&ps_words), "main"),
        vertices: &vertices,
        topology: base_topology,
        render_targets: &render_targets,
        depth_format,
        depth,
        raster,
        sample_count,
    };

    let id = match create_host_graphics_pipeline(
        dev.state.host.as_ref(),
        &pipe_desc,
        vs_subgroup_size,
        ps_subgroup_size,
    ) {
        Ok(id) => id,
        Err(err) => {
            if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us)
            {
                let err_name = classify_host_pipeline_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let mut rt_fmt_names = [""; 8];
                let rt_len = render_targets.len().min(rt_fmt_names.len());
                for (dst, rt) in rt_fmt_names[..rt_len]
                    .iter_mut()
                    .zip(&render_targets[..rt_len])
                {
                    *dst = format_name(rt.format);
                }
                trace_pso_host_err_detail(&PsoHostErrDetail {
                    ordinal: ord,
                    vs_sg: vs_subgroup_size,
                    ps_sg: ps_subgroup_size,
                    rt_formats: &rt_fmt_names[..rt_len],
                    dsv_format: depth_format.map(format_name),
                    err: err_name,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Vertex,
                    duration_us: vs_us,
                    cache_hit: vs_cache_hit,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: ps_cache_hit,
                    category: PsoFailureCategory::HostPipelineError,
                    error: err_name,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let ok_count = record_successful_graphics_pso();
    if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us) {
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Vertex,
            duration_us: vs_us,
            cache_hit: vs_cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Pixel,
            duration_us: ps_us,
            cache_hit: ps_cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
    }
    let mut variants = HashMap::new();
    variants.insert(base_topology, id);
    let template = GraphicsPipelineTemplate {
        root_signature: effective_root_signature,
        augmented_root_signature,
        vs_words,
        ps_words,
        vertices,
        per_instance_slots,
        render_targets,
        depth_format,
        depth,
        raster,
        sample_count,
        base_topology,
        vertex_subgroup_size: vs_subgroup_size,
        fragment_subgroup_size: ps_subgroup_size,
        variants: Mutex::new(variants),
    };
    Ok(new_graphics_pipeline(Arc::clone(&dev.state.host), template))
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_graphics_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(10, "CreateGraphicsPipelineState", this);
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
    let pso = match unsafe { create_graphics_pipeline_state_object(dev, d) } {
        Ok(pso) => pso,
        Err(hr) => return hr,
    };
    return_com_interface(pso, riid, pp_pipeline_state)
}
}

pub(super) const STREAM_ALIGN: usize = align_of::<*mut c_void>();

#[inline]
fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    Some(value.checked_add(mask)? & !mask)
}

/// Win64 `(payload_align, payload_size)` for a valid `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE`.
///
/// Returns `None` for reserved (`23`) or out-of-range (`>= 30`) discriminants.
const fn pipeline_stream_subobject_layout(
    subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
) -> Option<(usize, usize)> {
    Some(match subobject_type {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => (8, 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE => (8, 16),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT => (8, 32),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => (4, 328),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => (4, 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1 => (4, 44),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => (4, 52),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => (4, 36),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => (4, 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => (4, 56),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING => (8, 24),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2 => (4, 60),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2 => (4, 40),
        _ => return None,
    })
}

#[derive(Default)]
pub(super) struct CreatePipelineStateTrace {
    pub(super) stream_present: bool,
    pub(super) kind: &'static str,
    pub(super) subobject_count: u32,
    pub(super) subobject_mask: u32,
    pub(super) riid: Option<GUID>,
    pub(super) reject_reason: Option<&'static str>,
    pub(super) reject_subobj: Option<u32>,
    pub(super) ds1_bounds: bool,
    pub(super) ib_cut: u32,
    pub(super) rts_count: u32,
    pub(super) rejected_topo: Option<u32>,
}

impl CreatePipelineStateTrace {
    pub(super) fn note_first_unsupported(&mut self, reason: &'static str, subobj: u32) {
        if self.reject_reason.is_none() {
            self.reject_reason = Some(reason);
            self.reject_subobj = Some(subobj);
        }
    }

    pub(super) fn set_reject(&mut self, reason: &'static str, subobj: Option<u32>) {
        self.reject_reason = Some(reason);
        self.reject_subobj = subobj;
    }

    pub(super) fn emit_reject(&self, slot: u32, reason: &'static str, hr: HRESULT) {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason,
            subobject_type: self.reject_subobj,
            mask: self.subobject_mask,
            ds1_bounds: self.ds1_bounds,
            ib_cut: self.ib_cut,
            rts_count: self.rts_count,
            rejected_topo: self.rejected_topo,
            hr,
        });
    }
}

pub(super) struct ParsedPipelineStateStream {
    seen_mask: u32,
    effective_shader_mask: u32,
    pub(super) saw_unsupported: bool,
    root_signature: Option<*mut c_void>,
    vs: Option<D3D12_SHADER_BYTECODE>,
    ps: Option<D3D12_SHADER_BYTECODE>,
    cs: Option<D3D12_SHADER_BYTECODE>,
    blend: Option<D3D12_BLEND_DESC>,
    sample_mask: Option<u32>,
    rasterizer: Option<D3D12_RASTERIZER_DESC>,
    depth_stencil: Option<D3D12_DEPTH_STENCIL_DESC>,
    input_layout: Option<D3D12_INPUT_LAYOUT_DESC>,
    pub(super) primitive_topology: Option<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    rt_formats: D3D12_RT_FORMAT_ARRAY,
    dsv_format: Option<DXGI_FORMAT>,
    sample_desc: Option<DXGI_SAMPLE_DESC>,
    node_mask: Option<u32>,
    flags: Option<u32>,
}

/// Parse and validate a `D3D12_PIPELINE_STATE_STREAM_DESC` buffer sequentially using unaligned
/// reads only, never constructing a `&[u8]` slice spanning unparsed bytes.
pub(super) unsafe fn parse_pipeline_state_stream(
    base: *const u8,
    size_in_bytes: usize,
    origin: DeviceOrigin,
    trace: &mut CreatePipelineStateTrace,
) -> Result<ParsedPipelineStateStream, HRESULT> {
    const DS_FAMILY_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2);
    const RS_FAMILY_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2);

    let mut out = ParsedPipelineStateStream {
        seen_mask: 0,
        effective_shader_mask: 0,
        saw_unsupported: false,
        root_signature: None,
        vs: None,
        ps: None,
        cs: None,
        blend: None,
        sample_mask: None,
        rasterizer: None,
        depth_stencil: None,
        input_layout: None,
        primitive_topology: None,
        rt_formats: D3D12_RT_FORMAT_ARRAY::default(),
        dsv_format: None,
        sample_desc: None,
        node_mask: None,
        flags: None,
    };

    let mut cursor = 0usize;
    while cursor < size_in_bytes {
        if size_in_bytes - cursor < 4 {
            trace.set_reject("invalid_desc", None);
            return Err(E_INVALIDARG);
        }
        // SAFETY: `cursor + 4 <= size_in_bytes` within the validated stream buffer.
        let subobject_type = unsafe { std::ptr::read_unaligned(base.add(cursor).cast::<u32>()) };
        if subobject_type == 23 || subobject_type >= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID {
            trace.set_reject("unknown_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        let bit = 1u32 << subobject_type;
        if out.seen_mask & bit != 0 {
            trace.set_reject("duplicate_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        let next_mask = out.seen_mask | bit;
        if (next_mask & DS_FAMILY_MASK).count_ones() > 1
            || (next_mask & RS_FAMILY_MASK).count_ones() > 1
        {
            trace.set_reject("duplicate_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        out.seen_mask = next_mask;
        trace.subobject_mask = next_mask;
        trace.subobject_count += 1;

        let Some((payload_align, payload_size)) = pipeline_stream_subobject_layout(subobject_type)
        else {
            trace.set_reject("unknown_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        let Some(payload_off) = checked_align_up(cursor + 4, payload_align) else {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        let Some(payload_end) = payload_off.checked_add(payload_size) else {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        if payload_end > size_in_bytes {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        }

        // SAFETY: Every read below is bounded by `payload_off + size_of::<T>() <= payload_end <= size_in_bytes`
        // and uses `ptr::read_unaligned`.
        unsafe {
            let ptr = base.add(payload_off);
            match subobject_type {
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => {
                    out.root_signature = Some(std::ptr::read_unaligned(ptr.cast::<*mut c_void>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS => {
                    out.vs = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_SHADER_BYTECODE>(),
                    ));
                    out.effective_shader_mask |= bit;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS => {
                    out.ps = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_SHADER_BYTECODE>(),
                    ));
                    out.effective_shader_mask |= bit;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS => {
                    out.cs = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_SHADER_BYTECODE>(),
                    ));
                    out.effective_shader_mask |= bit;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => {
                    out.blend = Some(std::ptr::read_unaligned(ptr.cast::<D3D12_BLEND_DESC>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK => {
                    out.sample_mask = Some(std::ptr::read_unaligned(ptr.cast::<u32>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => {
                    out.rasterizer = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_RASTERIZER_DESC>(),
                    ));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => {
                    out.depth_stencil = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_DEPTH_STENCIL_DESC>(),
                    ));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => {
                    let il = std::ptr::read_unaligned(ptr.cast::<D3D12_INPUT_LAYOUT_DESC>());
                    if il.num_elements > 0 && il.input_element_descs.is_null() {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    out.input_layout = Some(il);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE => {
                    match std::ptr::read_unaligned(ptr.cast::<u32>()) {
                        0 => {}
                        val @ (1 | 2) => {
                            trace.ib_cut = val;
                            trace
                                .note_first_unsupported("unsupported_ib_strip_cut", subobject_type);
                            out.saw_unsupported = true;
                        }
                        _ => {
                            trace.set_reject("invalid_desc", Some(subobject_type));
                            return Err(E_INVALIDARG);
                        }
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY => {
                    let topo = std::ptr::read_unaligned(ptr.cast::<u32>());
                    match topo {
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE => {
                            out.primitive_topology = Some(topo);
                        }
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD
                            if origin == DeviceOrigin::Xbox =>
                        {
                            out.primitive_topology = Some(topo);
                        }
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH => {
                            if trace.reject_reason.is_none() {
                                trace.rejected_topo = Some(topo);
                            }
                            trace.note_first_unsupported(
                                "unsupported_patch_topology",
                                subobject_type,
                            );
                            out.saw_unsupported = true;
                        }
                        _ => {
                            trace.rejected_topo = Some(topo);
                            trace.set_reject("invalid_desc", Some(subobject_type));
                            return Err(E_INVALIDARG);
                        }
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => {
                    let rt = std::ptr::read_unaligned(ptr.cast::<D3D12_RT_FORMAT_ARRAY>());
                    trace.rts_count = rt.num_render_targets;
                    if rt.num_render_targets > 8 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    out.rt_formats = rt;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => {
                    out.dsv_format = Some(std::ptr::read_unaligned(ptr.cast::<DXGI_FORMAT>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => {
                    let sd = std::ptr::read_unaligned(ptr.cast::<DXGI_SAMPLE_DESC>());
                    if sd.count == 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    out.sample_desc = Some(sd);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK => {
                    out.node_mask = Some(std::ptr::read_unaligned(ptr.cast::<u32>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO => {
                    let cached =
                        std::ptr::read_unaligned(ptr.cast::<D3D12_CACHED_PIPELINE_STATE>());
                    if cached.p_cached_blob.is_null() && cached.cached_blob_size_in_bytes != 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => {
                    out.flags = Some(std::ptr::read_unaligned(ptr.cast::<u32>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => {
                    let ds1 = std::ptr::read_unaligned(ptr.cast::<D3D12_DEPTH_STENCIL_DESC1>());
                    if ds1.depth_bounds_test_enable != 0 {
                        trace.ds1_bounds = true;
                        trace.note_first_unsupported("unsupported_depth_bounds", subobject_type);
                        out.saw_unsupported = true;
                    } else {
                        out.depth_stencil = Some(ds1.prefix());
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => {
                    let bc = std::ptr::read_unaligned(ptr.cast::<D3D12_SHADER_BYTECODE>());
                    if bc.shader_bytecode.is_null() && bc.byte_length != 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    if bc.byte_length != 0 {
                        out.effective_shader_mask |= bit;
                        trace.note_first_unsupported("unsupported_shader_stage", subobject_type);
                        out.saw_unsupported = true;
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE => {
                    trace.note_first_unsupported("unsupported_subobject", subobject_type);
                    out.saw_unsupported = true;
                }
                _ => {
                    trace.set_reject("unknown_subobject", Some(subobject_type));
                    return Err(E_INVALIDARG);
                }
            }
        }

        let Some(next_cursor) = checked_align_up(payload_end, STREAM_ALIGN) else {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        if next_cursor > size_in_bytes && payload_end < size_in_bytes {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        cursor = next_cursor;
    }

    Ok(out)
}

pub(super) unsafe fn create_pipeline_state_inner(
    this: *mut c_void,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
    trace: &mut CreatePipelineStateTrace,
    slot: u32,
) -> HRESULT {
    const GFX_SHADER_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS);
    const GFX_ONLY_STATE_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2);

    trace_device_slot(slot, "CreatePipelineState", this);
    if pp_pipeline_state.is_null() {
        trace.emit_reject(slot, "invalid_desc", E_POINTER);
        return E_POINTER;
    }
    if !(pp_pipeline_state as usize).is_multiple_of(STREAM_ALIGN) {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Non-null, aligned out pointer; zeroed before any other validation.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
    if !is_active_device(this) {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    };
    if desc.is_null() {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Non-null descriptor pointer; copied with an unaligned read.
    let stream_desc = unsafe { std::ptr::read_unaligned(desc) };
    if stream_desc.size_in_bytes == 0 || stream_desc.p_pipeline_state_subobject_stream.is_null() {
        trace.emit_reject(slot, "empty_stream", E_INVALIDARG);
        return E_INVALIDARG;
    }
    trace.stream_present = true;
    if stream_desc.size_in_bytes > isize::MAX as usize {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    let base = stream_desc.p_pipeline_state_subobject_stream as *const u8;
    if !(base as usize).is_multiple_of(STREAM_ALIGN) {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    if (base as usize)
        .checked_add(stream_desc.size_in_bytes)
        .is_none()
    {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }

    let parsed = match unsafe {
        parse_pipeline_state_stream(
            base,
            stream_desc.size_in_bytes,
            dev.state.device_origin,
            trace,
        )
    } {
        Ok(parsed) => parsed,
        Err(hr) => {
            trace.emit_reject(slot, trace.reject_reason.unwrap_or("invalid_desc"), hr);
            return hr;
        }
    };

    let has_cs = parsed.seen_mask & (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS) != 0;
    let has_gfx_shader = parsed.effective_shader_mask & GFX_SHADER_MASK != 0;
    let has_gfx_only_state = parsed.seen_mask & GFX_ONLY_STATE_MASK != 0;

    if has_cs && (has_gfx_shader || has_gfx_only_state) {
        trace.kind = "mixed";
        trace.emit_reject(slot, "mixed_cs_gfx", E_INVALIDARG);
        return E_INVALIDARG;
    }
    if parsed.saw_unsupported {
        trace.kind = "unsupported";
        trace.emit_reject(
            slot,
            trace.reject_reason.unwrap_or("unsupported_subobject"),
            E_NOTIMPL,
        );
        return E_NOTIMPL;
    }

    let pso = if has_cs {
        trace.kind = "compute";
        let Some(cs) = parsed.cs else {
            trace.emit_reject(slot, "missing_cs", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: parsed.root_signature.unwrap_or(std::ptr::null_mut()),
            cs,
            node_mask: parsed.node_mask.unwrap_or(0),
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: parsed.flags.unwrap_or(0),
        };
        let (root_sig, rs_meta) = match unsafe { validate_compute_pipeline_state(&cs_desc) } {
            Ok(validated) => validated,
            Err(hr) => {
                let reason = if cs_desc.cs.shader_bytecode.is_null() || cs_desc.cs.byte_length == 0
                {
                    "missing_cs"
                } else {
                    "invalid_desc"
                };
                trace.emit_reject(slot, reason, hr);
                return hr;
            }
        };
        match unsafe { create_compute_pipeline_state_object(dev, &cs_desc, root_sig, &rs_meta) } {
            Ok(pso) => pso,
            Err(hr) => return hr,
        }
    } else if parsed.vs.is_some() || parsed.ps.is_some() {
        trace.kind = "graphics";
        let Some(vs) = parsed.vs else {
            trace.emit_reject(slot, "missing_vs", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let Some(ps) = parsed.ps else {
            trace.emit_reject(slot, "missing_ps", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: parsed.root_signature.unwrap_or(std::ptr::null_mut()),
            vs,
            ps,
            blend_state: parsed.blend.unwrap_or_default(),
            sample_mask: parsed.sample_mask.unwrap_or(u32::MAX),
            rasterizer_state: parsed.rasterizer.unwrap_or_default(),
            depth_stencil_state: parsed.depth_stencil.unwrap_or_default(),
            input_layout: parsed.input_layout.unwrap_or_default(),
            primitive_topology_type: parsed
                .primitive_topology
                .unwrap_or(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
            num_render_targets: parsed.rt_formats.num_render_targets,
            rtv_formats: parsed.rt_formats.rt_formats,
            dsv_format: parsed.dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN),
            sample_desc: parsed.sample_desc.unwrap_or_default(),
            node_mask: parsed.node_mask.unwrap_or(0),
            flags: parsed.flags.unwrap_or(0),
        };
        match unsafe {
            create_graphics_pipeline_state_object_with_budget_slot(
                dev,
                &gfx_desc,
                max_host_spirv_words(),
                slot,
            )
        } {
            Ok(pso) => pso,
            Err(hr) => return hr,
        }
    } else {
        trace.kind = "none";
        let reason = if trace.subobject_count == 0 {
            "empty_stream"
        } else {
            "invalid_desc"
        };
        trace.emit_reject(slot, reason, E_INVALIDARG);
        return E_INVALIDARG;
    };

    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null; unaligned read allowed.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(pso, riid_ptr, pp_pipeline_state)
}

nyxia_guest_fn! {
/// `ID3D12Device2::CreatePipelineState` (slot 47).
pub(crate) unsafe extern "win64" fn dev_create_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    let mut trace = CreatePipelineStateTrace {
        kind: "none",
        ..Default::default()
    };
    let hr =
        unsafe { create_pipeline_state_inner(this, desc, riid, pp_pipeline_state, &mut trace, 47) };
    trace_create_pipeline_state(
        this,
        trace.stream_present,
        trace.kind,
        trace.subobject_count,
        trace.subobject_mask,
        trace.riid.as_ref(),
        !pp_pipeline_state.is_null(),
        hr,
    );
    hr
}
}
