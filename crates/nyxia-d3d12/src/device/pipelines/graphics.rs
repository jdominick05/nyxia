//! Graphics and mesh pipeline-state validation, input-layout resolution, and creation.

use crate::bytecode_intern::SharedBytecode;
use crate::com::{ComPtr, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT};
use crate::compute_translation::raw_bytecode_digest;
use crate::device::return_device_child;
use crate::graphics_pso_registry::GraphicsPsoCanonicalKey;
use crate::graphics_translation::{GraphicsMaterializerContext, PendingGraphicsTranslation};
use crate::mem_ledger::{BlobLedger, PendingBlobCharge};
use crate::mesh_compute_templates::{MeshPipelineState, MeshPsoCanonicalKey};
use crate::mesh_translation::{MeshMaterializerContext, PendingMeshTranslation};
use crate::pipeline::{
    GraphicsPipelineState, GraphicsPipelineTemplate, ID3D12PipelineState, MaterializeKind,
    MeshPipelineTemplate, new_graphics_pipeline_with_shared_template,
    new_mesh_pipeline_with_shared_template,
};
use crate::root_sig::{ID3D12RootSignature, NyrsRootSignature, RootParamMeta};
use crate::shader::{ParamWidthsSpec, ShaderCompileOptions};
use crate::shader_capture::CapturePipelineKind;
use crate::skip_ledger::PipelineIdentity;
use crate::trace::{
    GuestPsoCreateTimer, PsoDiagEvent, PsoFailureCategory, PsoHostErrDetail, PsoStageKind,
    PsoStreamRejectDetail, PsoTraceStage, classify_host_pipeline_error, d3d12_trace_enabled,
    next_pso_ordinal, record_pso_create_call, record_pso_created, record_pso_unique_canonical,
    record_successful_graphics_pso, record_successful_mesh_pso, snapshot_gpu_execution_milestones,
    trace_device_slot, trace_pso_diag, trace_pso_host_err_detail, trace_pso_stream_reject,
};
use crate::types::{
    D3D12_APPEND_ALIGNED_ELEMENT, D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_ELEMENT_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, D3D12_RASTERIZER_DESC,
    D3D12_RT_FORMAT_ARRAY, D3D12_SHADER_BYTECODE, DXGI_FORMAT, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC, d3d12_depth_to_gantry, d3d12_raster_to_gantry, d3d12_topology_type_to_gantry,
    dxgi_to_format, dxgi_to_vertex_format, vertex_format_byte_size,
};
use gantry_host_api::pipeline::{DepthState, RenderTargetState, ShaderStage, VertexElement};
use gantry_host_api::resource::Format;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::super::ID3D12Device;
use super::super::descriptors::format_name;
use super::config::max_host_spirv_words;
use super::root_signature::{lookup_root_signature_owner, xbox_unavailable_or_fail};
use super::target_blend::target_blend;

/// Build the paired Vertex/Pixel diagnostic events emitted when graphics PSO descriptor
/// validation rejects a pipeline after both shaders have already compiled.
pub(in crate::device) fn graphics_pso_validation_failure_events(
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
    if let (Some(ord), Some(vs_us)) = (ordinal, vs_duration_us) {
        let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
        if let Some(ps_us) = ps_duration_us {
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
        } else {
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Vertex,
                duration_us: vs_us,
                cache_hit: vs_cache_hit,
                category: PsoFailureCategory::InvalidDescriptor,
                error,
                ok_count,
            });
        }
    }
}

/// Returns `true` when `dsv_format` is non-`UNKNOWN` and maps to a valid Gantry depth format.
pub(super) fn is_valid_depth_dsv_format(dsv_format: DXGI_FORMAT) -> bool {
    dsv_format != DXGI_FORMAT_UNKNOWN && dxgi_to_format(dsv_format).is_some_and(Format::is_depth)
}

/// Synthesize a minimal valid Vulkan SPIR-V 1.3 fragment shader module with zero outputs
/// (`OpExecutionMode OriginUpperLeft`) and a `PushConstant` block matching `rs_meta` (plus the
/// optional sampler-table `uvec2`) for depth-only graphics pipelines with an absent/empty PS.
pub(crate) fn synthesize_empty_fragment_spirv(
    rs_meta: &NyrsRootSignature,
    has_sampler_table: bool,
) -> Vec<u32> {
    #[derive(Clone, Copy)]
    enum PushMember {
        U32,
        UVec2,
        UVec4,
    }

    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_VERSION_1_3: u32 = 0x0001_0300;
    const CAP_SHADER: u32 = 1;
    const ADDR_LOGICAL: u32 = 0;
    const MEM_GLSL450: u32 = 1;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    const DECOR_BLOCK: u32 = 2;
    const DECOR_OFFSET: u32 = 35;
    const STORAGE_PUSH_CONSTANT: u32 = 9;

    const fn op(opcode: u32, word_count: u32) -> u32 {
        (word_count << 16) | opcode
    }

    let align_up = |v: u32, a: u32| -> u32 { v.div_ceil(a) * a };
    let mut members: Vec<(u32, PushMember)> = Vec::new();
    let mut at: u32 = 0;
    for param in &rs_meta.parameters {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                for i in 0..*dword_count {
                    members.push((4 * (at + i), PushMember::U32));
                }
                at += *dword_count;
            }
            RootParamMeta::Cbv { .. }
            | RootParamMeta::Srv { .. }
            | RootParamMeta::Uav { .. }
            | RootParamMeta::ResourceHeap
            | RootParamMeta::SamplerHeap => {
                at = align_up(at, 4);
                members.push((4 * at, PushMember::UVec4));
                at += 4;
            }
            RootParamMeta::Table { ranges, .. } => {
                if !ranges.is_empty() {
                    at = align_up(at, 2);
                    members.push((4 * at, PushMember::UVec2));
                    at += 2;
                }
            }
        }
    }
    if has_sampler_table {
        at = align_up(at, 2);
        members.push((4 * at, PushMember::UVec2));
    }
    if members.is_empty() {
        members.push((0, PushMember::U32));
    }

    let needs_uvec2 = members.iter().any(|(_, m)| matches!(m, PushMember::UVec2));
    let needs_uvec4 = members.iter().any(|(_, m)| matches!(m, PushMember::UVec4));

    let mut next_id = 1u32;
    let alloc = |counter: &mut u32| {
        let id = *counter;
        *counter += 1;
        id
    };
    let void_id = alloc(&mut next_id);
    let fn_void_id = alloc(&mut next_id);
    let u32_id = alloc(&mut next_id);
    let uvec2_id = needs_uvec2.then(|| alloc(&mut next_id));
    let uvec4_id = needs_uvec4.then(|| alloc(&mut next_id));
    let pc_struct_id = alloc(&mut next_id);
    let pc_ptr_id = alloc(&mut next_id);
    let pc_var_id = alloc(&mut next_id);
    let main_id = alloc(&mut next_id);
    let entry_id = alloc(&mut next_id);

    let mut words = Vec::with_capacity(64 + members.len() * 6);
    // Header.
    words.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, next_id, 0]);
    // OpCapability Shader.
    words.extend_from_slice(&[op(17, 2), CAP_SHADER]);
    // OpMemoryModel Logical GLSL450.
    words.extend_from_slice(&[op(14, 3), ADDR_LOGICAL, MEM_GLSL450]);
    // OpEntryPoint Fragment %main "main".
    words.extend_from_slice(&[
        op(15, 5),
        EXEC_MODEL_FRAGMENT,
        main_id,
        u32::from_le_bytes(*b"main"),
        0,
    ]);
    // OpExecutionMode %main OriginUpperLeft.
    words.extend_from_slice(&[op(16, 3), main_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    // Annotations.
    words.extend_from_slice(&[op(71, 3), pc_struct_id, DECOR_BLOCK]);
    for (idx, &(byte_off, _)) in members.iter().enumerate() {
        words.extend_from_slice(&[op(72, 5), pc_struct_id, idx as u32, DECOR_OFFSET, byte_off]);
    }
    // Types and global PushConstant variable.
    words.extend_from_slice(&[op(19, 2), void_id]);
    words.extend_from_slice(&[op(33, 3), fn_void_id, void_id]);
    words.extend_from_slice(&[op(21, 4), u32_id, 32, 0]);
    if let Some(id) = uvec2_id {
        words.extend_from_slice(&[op(23, 4), id, u32_id, 2]);
    }
    if let Some(id) = uvec4_id {
        words.extend_from_slice(&[op(23, 4), id, u32_id, 4]);
    }
    words.push(op(30, (2 + members.len()) as u32));
    words.push(pc_struct_id);
    for &(_, member) in &members {
        let ty_id = match member {
            PushMember::U32 => u32_id,
            PushMember::UVec2 => uvec2_id.unwrap(),
            PushMember::UVec4 => uvec4_id.unwrap(),
        };
        words.push(ty_id);
    }
    words.extend_from_slice(&[op(32, 4), pc_ptr_id, STORAGE_PUSH_CONSTANT, pc_struct_id]);
    words.extend_from_slice(&[op(59, 4), pc_ptr_id, pc_var_id, STORAGE_PUSH_CONSTANT]);
    // Entry point body: void main() {}
    words.extend_from_slice(&[op(54, 5), void_id, main_id, 0, fn_void_id]);
    words.extend_from_slice(&[op(248, 2), entry_id]);
    words.push(op(253, 1));
    words.push(op(56, 1));
    words
}

/// Normalize a translated D3D12 [`DepthState`] against the pipeline's depth attachment format.
///
/// Per D3D12 pipeline semantics:
/// - With no depth/stencil attachment (`None` / `DXGI_FORMAT_UNKNOWN`), depth testing, depth
///   writes, depth-bounds testing, and stencil testing are all inactive.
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
            depth.depth_bounds_test = false;
        }
        Some(fmt) if !fmt.has_stencil() => {
            depth.stencil = None;
        }
        Some(_) => {}
    }
    depth
}

pub(in crate::device) const MAX_INPUT_SEMANTIC_NAME_LEN: usize = 256;

#[derive(Clone, Copy)]
pub(in crate::device) struct InputLayoutElem {
    pub(in crate::device) semantic_index: u32,
    pub(in crate::device) format: DXGI_FORMAT,
    pub(in crate::device) input_slot: u32,
    pub(in crate::device) aligned_byte_offset: u32,
    pub(in crate::device) input_slot_class: u32,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(in crate::device) struct BuiltInputLayout {
    pub(in crate::device) vertices: Vec<VertexElement>,
    pub(in crate::device) per_instance_slots: Vec<u32>,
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
pub(in crate::device) fn collect_vs_input_semantics(vs_bytes: &[u8]) -> Vec<(String, u32, u32)> {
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
pub(in crate::device) unsafe fn read_input_semantic_name(
    ptr: *const u8,
) -> Result<String, &'static str> {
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

pub(in crate::device) fn build_vertex_input_layout(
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
pub(in crate::device) unsafe fn resolve_vertex_input_layout(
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

/// Why a description asks for something that is not supported, as the reason, the stream
/// subobject type of the field and the result. A pipeline without it would draw something else,
/// so it is refused. A stream that asks for any of these is refused while it is parsed.
fn unsupported_graphics_state(
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> Option<(&'static str, Option<u32>, HRESULT)> {
    for (stage, subobject_type) in [
        (&d.ds, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS),
        (&d.hs, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS),
        (&d.gs, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS),
    ] {
        if stage.byte_length != 0 {
            if stage.shader_bytecode.is_null() {
                return Some(("invalid_desc", Some(subobject_type), E_INVALIDARG));
            }
            return Some(("unsupported_shader_stage", Some(subobject_type), E_NOTIMPL));
        }
    }
    // A rasterized stream other than 0, or none, changes what is drawn also without entries.
    let so = &d.stream_output;
    if so.num_entries != 0 || so.num_strides != 0 || so.rasterized_stream != 0 {
        return Some((
            "unsupported_stream_output",
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT),
            E_NOTIMPL,
        ));
    }
    let subobject_type = Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE);
    match d.ib_strip_cut_value {
        0 => None,
        // Cutting strips needs primitive restart, which the host does not offer.
        1 | 2 => Some(("unsupported_ib_strip_cut", subobject_type, E_NOTIMPL)),
        _ => Some(("invalid_desc", subobject_type, E_INVALIDARG)),
    }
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

pub(in crate::device) unsafe fn create_graphics_pipeline_state_object_with_budget(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe {
        create_graphics_pipeline_state_object_with_budget_slot(dev, d, max_spirv_words, 10, false)
    }
}

pub(super) unsafe fn create_graphics_pipeline_state_object_with_budget_slot(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    max_spirv_words: usize,
    slot: u32,
    depth_bounds_test: bool,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    let _guest_pso_timer = GuestPsoCreateTimer::new(PsoStageKind::Graphics);
    if d.vs.shader_bytecode.is_null() || d.vs.byte_length == 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_vs",
            subobject_type: None,
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    if let Some((reason, subobject_type, hr)) = unsupported_graphics_state(d) {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason,
            subobject_type,
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: d.ib_strip_cut_value,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr,
        });
        return Err(hr);
    }
    if d.ps.shader_bytecode.is_null() && d.ps.byte_length != 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "invalid_desc",
            subobject_type: None,
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    let ps_absent = d.ps.shader_bytecode.is_null() || d.ps.byte_length == 0;
    if ps_absent && (!is_valid_depth_dsv_format(d.dsv_format) || d.num_render_targets > 0) {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_ps",
            subobject_type: None,
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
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
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    };
    // SAFETY: Caller passes valid VS bytecode slice.
    let vs_bytes =
        unsafe { std::slice::from_raw_parts(d.vs.shader_bytecode as *const u8, d.vs.byte_length) };
    // SAFETY: When `!ps_absent`, caller passes valid non-empty PS bytecode slice.
    let ps_bytes = (!ps_absent).then(|| unsafe {
        std::slice::from_raw_parts(d.ps.shader_bytecode as *const u8, d.ps.byte_length)
    });
    let trace_on = d3d12_trace_enabled();
    let ordinal = (trace_on || crate::frame_inspect::is_enabled()).then(next_pso_ordinal);
    let started = trace_on.then(std::time::Instant::now);
    let elapsed_us =
        |t0: std::time::Instant| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    // Every non-shader descriptor field is validated eagerly on every origin (#783): unsupported
    // input layouts, render-target formats or depth formats keep returning `E_INVALIDARG` at
    // create, before any translation could be deferred.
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
                        started.map(elapsed_us),
                        false,
                        None,
                        false,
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
                started.map(elapsed_us),
                false,
                None,
                false,
                "unsupported_rtv_format",
            );
            return Err(E_INVALIDARG);
        };
        let blend_idx = if d.blend_state.independent_blend_enable != 0 {
            i
        } else {
            0
        };
        let (blend, write_mask) = target_blend(&d.blend_state.render_target[blend_idx], fmt);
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
                    started.map(elapsed_us),
                    false,
                    None,
                    false,
                    "unsupported_dsv_format",
                );
                return Err(E_INVALIDARG);
            }
        }
    };

    let base_topology = d3d12_topology_type_to_gantry(d.primitive_topology_type);
    let depth = sanitize_d3d12_depth_state(
        d3d12_depth_to_gantry(&d.depth_stencil_state).with_depth_bounds_test(depth_bounds_test),
        depth_format,
    );
    let raster = d3d12_raster_to_gantry(&d.rasterizer_state);
    let sample_count = d.sample_desc.count.max(1);

    // Identity is pre-translation (#783 Option A): the template is keyed by the raw guest
    // bytecode digests, the base root signature, the vertex layout and the fixed-function state,
    // so a canonical hit never translates again and never copies the bytecode: the digests are
    // hashed from the borrowed guest slices and looked up first. Only a miss retains owned
    // copies (the guest slices cannot outlive this call). Translation itself runs through
    // `GraphicsPipelineTemplate::resolve`: below for Windows-origin devices and the eager
    // overrides, otherwise at first bind or in a prewarm job.
    let vs_digest = raw_bytecode_digest(vs_bytes);
    let ps_digest = ps_bytes.map(raw_bytecode_digest);
    let identity = {
        let rs_meta = NyrsRootSignature {
            parameters: rs.state.parameters.clone(),
            static_samplers: rs.state.static_samplers.clone(),
        };
        let mut stages = vec![(ShaderStage::Vertex, vs_digest)];
        stages.extend(ps_digest.map(|digest| (ShaderStage::Fragment, digest)));
        PipelineIdentity::new(CapturePipelineKind::Graphics, &rs_meta, &stages)
    };
    let key = GraphicsPsoCanonicalKey::new(
        rs.state.id,
        vs_digest,
        ps_digest,
        vertices.clone(),
        per_instance_slots.clone(),
        render_targets.clone(),
        depth_format,
        depth,
        raster,
        sample_count,
        base_topology,
        max_spirv_words,
    );
    // Canonical dedup: identical raw graphics PSOs over the same base root signature share one
    // template (and its host pipelines). The registry lock covers only the map operation, never
    // a translation or a host pipeline create.
    let (template, is_new_canonical) = match dev.state.graphics_pso_registry.get(&key) {
        Some(existing) => (existing, false),
        None => {
            let (blend0_enabled, write_mask0) = render_targets.first().map_or((None, None), |rt| {
                (Some(rt.blend.enabled), Some(rt.write_mask.bits()))
            });
            // Frame-inspector registration is deferred to host materialization (when a handle
            // exists).
            let inspect_meta = crate::frame_inspect::PsoInspectMeta {
                ordinal,
                stage: "graphics",
                depth_test: Some(depth.test),
                depth_write: Some(depth.write),
                blend0_enabled,
                write_mask0,
            };
            let rs_meta = NyrsRootSignature {
                parameters: rs.state.parameters.clone(),
                static_samplers: rs.state.static_samplers.clone(),
            };
            let stages = [
                (ShaderStage::Vertex, vs_bytes),
                (ShaderStage::Fragment, ps_bytes.unwrap_or_default()),
            ];
            dev.state.shader_cache.record_pipeline(
                CapturePipelineKind::Graphics,
                &rs_meta,
                &stages[..1 + usize::from(ps_bytes.is_some())],
            );
            let pending = PendingGraphicsTranslation {
                mem_charge: PendingBlobCharge::new(
                    BlobLedger::process(),
                    (vs_digest, vs_bytes.len()),
                    ps_digest.zip(ps_bytes.map(<[u8]>::len)),
                ),
                vs_bytes: SharedBytecode::intern(vs_digest, vs_bytes),
                ps_bytes: ps_digest
                    .zip(ps_bytes)
                    .map(|(digest, bytes)| SharedBytecode::intern(digest, bytes)),
                rs_meta,
                render_targets: render_targets.clone(),
                ctx: GraphicsMaterializerContext {
                    shader_cache: Arc::clone(&dev.state.shader_cache),
                    host: Arc::clone(&dev.state.host),
                    reaper: Arc::clone(&dev.state.deferred_host_handle_reaper),
                    inline_sampler_root_sigs: Arc::clone(&dev.state.inline_sampler_root_sigs),
                },
            };
            let candidate = GraphicsPipelineTemplate::new_pending(
                rs.state.id,
                lookup_root_signature_owner(dev, rs.state.id),
                pending,
                vs_digest,
                ps_digest,
                GraphicsPipelineState {
                    vertices,
                    per_instance_slots,
                    render_targets,
                    depth_format,
                    depth,
                    raster,
                    sample_count,
                    base_topology,
                },
                max_spirv_words,
                ordinal,
                inspect_meta,
            );
            // A racing create may still win the intern; `intern_with_usage` re-checks under its
            // lock.
            dev.state.graphics_pso_registry.intern_with_telemetry(
                candidate,
                dev.state.usage_journal(),
                Some(&dev.state.lead_time),
                Some(&dev.state.heavy_gate),
            )
        }
    };

    // Windows-origin devices (and `NYXIA_EAGER_TRANSLATION=1` / `NYXIA_EAGER_PIPELINES=1`)
    // translate inside `Create*PipelineState`, so malformed or over-budget shaders keep failing
    // at create. `NYXIA_EAGER_PIPELINES=1` additionally creates the host pipeline for the base
    // topology here and reports create-time host failures (including the Xbox unavailable
    // fallback). Otherwise translation and host pipeline creation stay deferred until first
    // bind/draw or a prewarm job.
    let eager_pipelines = dev.state.eager_pipelines.load(Ordering::Relaxed);
    if !dev.state.defers_translation() {
        let outcome = if eager_pipelines {
            template
                .materialize_owned(
                    &dev.state.host,
                    &dev.state.deferred_host_handle_reaper,
                    base_topology,
                    MaterializeKind::Eager,
                )
                .map(|_| ())
        } else {
            template.resolve(MaterializeKind::Eager).map(|_| ())
        };
        if let Err(err) = outcome {
            let err_name = classify_host_pipeline_error(&err);
            let fail_stage = template.failed_stage().unwrap_or(PsoTraceStage::Pixel);
            // Translation, budget and root-signature failures were already traced by the
            // translation leader; a host pipeline failure after a successful translation is
            // reported here.
            if let (Some(ord), Some(resolved)) = (ordinal, template.resolved()) {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let mut rt_fmt_names = [""; 8];
                let rt_len = template.render_targets.len().min(rt_fmt_names.len());
                for (dst, rt) in rt_fmt_names[..rt_len]
                    .iter_mut()
                    .zip(&template.render_targets[..rt_len])
                {
                    *dst = format_name(rt.format);
                }
                trace_pso_host_err_detail(&PsoHostErrDetail {
                    ordinal: ord,
                    vs_sg: resolved.vs_subgroup_size,
                    ps_sg: resolved.ps_subgroup_size,
                    rt_formats: &rt_fmt_names[..rt_len],
                    dsv_format: template.depth_format.map(format_name),
                    err: err_name,
                });
                if let Some(vs_us) = resolved.vs_duration_us {
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Vertex,
                        duration_us: vs_us,
                        cache_hit: resolved.vs_cache_hit,
                        category: PsoFailureCategory::Ok,
                        error: "none",
                        ok_count,
                    });
                }
                if let Some(ps_us) = resolved.ps_duration_us {
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Pixel,
                        duration_us: ps_us,
                        cache_hit: resolved.ps_cache_hit,
                        category: PsoFailureCategory::HostPipelineError,
                        error: err_name,
                        ok_count,
                    });
                }
            }
            return xbox_unavailable_or_fail(dev, fail_stage, ordinal, err_name)
                .inspect(|pso| pso.state.set_identity(identity));
        }
    }

    // Count a new canonical template only once creation succeeded: a failed eager translation or
    // host create returned above and must not inflate `unique_canonical`.
    if is_new_canonical {
        record_pso_unique_canonical(PsoStageKind::Graphics);
        // Persistent-usage prewarm: enqueue only the topology variants a previous session bound.
        // A deferred template is translated and materialized by the prewarm worker, off the
        // guest thread and ahead of its first bind.
        crate::pipeline_usage::prewarm_graphics_from_journal(
            &dev.state.prewarm,
            &template,
            eager_pipelines,
        );
    }

    // `successful_graphics_psos` counts successful guest `Create*PipelineState` calls; it implies
    // neither that the shaders were translated nor that the host pipeline exists yet (see
    // `pso_materialized_graphics`).
    let ok_count = record_successful_graphics_pso();
    record_pso_created(PsoStageKind::Graphics);
    if let (Some(ord), Some(resolved)) = (ordinal, template.resolved()) {
        if let Some(vs_us) = resolved.vs_duration_us {
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Vertex,
                duration_us: vs_us,
                cache_hit: resolved.vs_cache_hit,
                category: PsoFailureCategory::Ok,
                error: "none",
                ok_count,
            });
        }
        if let Some(ps_us) = resolved.ps_duration_us {
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Pixel,
                duration_us: ps_us,
                cache_hit: resolved.ps_cache_hit,
                category: PsoFailureCategory::Ok,
                error: "none",
                ok_count,
            });
        }
    }
    // SPIR-V-derived guard flags are known here only when translation already ran; a deferred
    // PSO resolves them inside its single-flight leader and `SetPipelineState` reads them back
    // from the template at bind, never from the constructor's placeholder defaults.
    let pso = new_graphics_pipeline_with_shared_template(
        Arc::clone(&dev.state.host),
        template,
        rs.state.parameters.clone(),
    );
    pso.state.set_identity(identity);
    Ok(pso)
}

/// On a cold paired graphics/mesh PSO, peek the producer stage's parameter
/// widths first; only if it contains 16-bit parameters, peek PS widths and
/// return the merged spec when it differs from PS standalone widths.
///
/// Returns `None` on warm PS cache hits (avoiding unnecessary decodes) and on
/// any peek error (falling through to the existing compile order so the
/// subsequent full compile surfaces the exact same fail-closed error and
/// category).
pub(crate) fn peek_paired_ps_param_widths(
    cache: &crate::shader::ShaderCache,
    producer_bytes: &[u8],
    producer_stage: ShaderStage,
    ps_bytes: &[u8],
    rs_meta: &NyrsRootSignature,
    f32_denorm_mode: gfx10_spv::spirv::F32DenormMode,
) -> Option<ParamWidthsSpec> {
    if cache.contains_entry(
        ps_bytes,
        ShaderStage::Fragment,
        Some(rs_meta),
        ShaderCompileOptions {
            f32_denorm_mode,
            ..ShaderCompileOptions::default()
        },
    ) {
        return None;
    }
    let prod_pw = crate::dxbc::infer_dxbc_param_widths(producer_bytes, producer_stage).ok()?;
    if !prod_pw.has_half() {
        return None;
    }
    let ps_pw = crate::dxbc::infer_dxbc_param_widths(ps_bytes, ShaderStage::Fragment).ok()?;
    let merged_pw = ps_pw.merge(prod_pw);
    match (
        ps_pw.to_gfx10_param_widths(),
        merged_pw.to_gfx10_param_widths(),
    ) {
        (Ok(a), Ok(b)) if a != b => Some(merged_pw),
        _ => None,
    }
}

/// Create an MS-only mesh pipeline COM object (`MS` + optional `PS`),
/// supporting depth-only mesh pipelines (empty synthesized fragment SPIR-V)
/// and `DEPTH_STENCIL1` depth-bounds state.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn create_mesh_pipeline_state_object_with_budget_slot(
    dev: &ID3D12Device,
    root_signature_ptr: *mut c_void,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    blend_state: &D3D12_BLEND_DESC,
    rasterizer_state: &D3D12_RASTERIZER_DESC,
    depth_stencil_state: &D3D12_DEPTH_STENCIL_DESC,
    rt_formats: &D3D12_RT_FORMAT_ARRAY,
    dsv_format_raw: DXGI_FORMAT,
    sample_desc: &DXGI_SAMPLE_DESC,
    max_spirv_words: usize,
    slot: u32,
    depth_bounds_test: bool,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    let _guest_pso_timer = GuestPsoCreateTimer::new(PsoStageKind::Mesh);
    if ms.shader_bytecode.is_null() || ms.byte_length == 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_ms",
            subobject_type: Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS),
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: rt_formats.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    if ps.shader_bytecode.is_null() && ps.byte_length != 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "invalid_desc",
            subobject_type: Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS),
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: rt_formats.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    let ps_absent = ps.shader_bytecode.is_null() || ps.byte_length == 0;
    if ps_absent
        && (!is_valid_depth_dsv_format(dsv_format_raw) || rt_formats.num_render_targets > 0)
    {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_ps",
            subobject_type: None,
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: rt_formats.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(root_signature_ptr) }) else {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "invalid_desc",
            subobject_type: None,
            mask: 0,
            ds1_bounds: depth_bounds_test,
            ib_cut: 0,
            rts_count: rt_formats.num_render_targets,
            rejected_topo: None,
            dxil_kind: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    };
    // SAFETY: Caller passes valid MS bytecode slice.
    let ms_bytes =
        unsafe { std::slice::from_raw_parts(ms.shader_bytecode as *const u8, ms.byte_length) };
    // SAFETY: When `!ps_absent`, caller passes valid non-empty PS bytecode slice.
    let ps_bytes = (!ps_absent).then(|| unsafe {
        std::slice::from_raw_parts(ps.shader_bytecode as *const u8, ps.byte_length)
    });
    let trace_on = d3d12_trace_enabled();
    let ordinal = (trace_on || crate::frame_inspect::is_enabled()).then(next_pso_ordinal);
    let started = trace_on.then(std::time::Instant::now);
    let elapsed_us =
        |t0: std::time::Instant| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);

    // Every non-shader descriptor field is validated eagerly on every origin (#783): unsupported
    // render-target or depth formats keep returning `E_INVALIDARG` at create, before any
    // translation could be deferred.
    let rt_count = (rt_formats.num_render_targets as usize).min(8);
    let mut render_targets = Vec::with_capacity(rt_count);
    for (i, &rt_fmt) in rt_formats.rt_formats.iter().enumerate().take(rt_count) {
        let Some(fmt) = dxgi_to_format(rt_fmt) else {
            trace_graphics_pso_validation_failure(
                ordinal,
                started.map(elapsed_us),
                false,
                None,
                false,
                "unsupported_rtv_format",
            );
            return Err(E_INVALIDARG);
        };
        let blend_idx = if blend_state.independent_blend_enable != 0 {
            i
        } else {
            0
        };
        let (blend, write_mask) = target_blend(&blend_state.render_target[blend_idx], fmt);
        render_targets.push(
            RenderTargetState::new(fmt)
                .with_blend(blend)
                .with_write_mask(write_mask),
        );
    }

    let depth_format = if dsv_format_raw == DXGI_FORMAT_UNKNOWN {
        None
    } else {
        match dxgi_to_format(dsv_format_raw) {
            Some(f) => Some(f),
            None => {
                trace_graphics_pso_validation_failure(
                    ordinal,
                    started.map(elapsed_us),
                    false,
                    None,
                    false,
                    "unsupported_dsv_format",
                );
                return Err(E_INVALIDARG);
            }
        }
    };

    let depth = sanitize_d3d12_depth_state(
        d3d12_depth_to_gantry(depth_stencil_state).with_depth_bounds_test(depth_bounds_test),
        depth_format,
    );
    let raster = d3d12_raster_to_gantry(rasterizer_state);
    let sample_count = sample_desc.count.max(1);

    // Identity is pre-translation (#783 Option A): the template is keyed by the raw guest
    // bytecode digests, the base root signature and the fixed-function state, so a canonical hit
    // never translates again and never copies the bytecode: the digests are hashed from the
    // borrowed guest slices and looked up first. Only a miss retains owned copies (the guest
    // slices cannot outlive this call). Translation itself runs through
    // `MeshPipelineTemplate::resolve`: below for Windows-origin devices and the eager overrides,
    // otherwise at first bind or in a prewarm job.
    let ms_digest = raw_bytecode_digest(ms_bytes);
    let ps_digest = ps_bytes.map(raw_bytecode_digest);
    let identity = {
        let rs_meta = NyrsRootSignature {
            parameters: rs.state.parameters.clone(),
            static_samplers: rs.state.static_samplers.clone(),
        };
        let mut stages = vec![(ShaderStage::Mesh, ms_digest)];
        stages.extend(ps_digest.map(|digest| (ShaderStage::Fragment, digest)));
        PipelineIdentity::new(CapturePipelineKind::Mesh, &rs_meta, &stages)
    };
    let key = MeshPsoCanonicalKey::new(
        rs.state.id,
        ms_digest,
        ps_digest,
        render_targets.clone(),
        depth_format,
        depth,
        raster,
        sample_count,
        max_spirv_words,
    );
    // Canonical dedup: identical raw mesh PSOs over the same base root signature share one
    // template (and its host pipeline). The registry lock covers only the map operation, never a
    // translation or a host pipeline create.
    let (template, is_new_canonical) = match dev.state.mesh_pso_registry.get(&key) {
        Some(existing) => (existing, false),
        None => {
            let (blend0_enabled, write_mask0) = render_targets.first().map_or((None, None), |rt| {
                (Some(rt.blend.enabled), Some(rt.write_mask.bits()))
            });
            // Frame-inspector registration is deferred to host materialization (when a handle
            // exists).
            let inspect_meta = crate::frame_inspect::PsoInspectMeta {
                ordinal,
                stage: "mesh",
                depth_test: Some(depth.test),
                depth_write: Some(depth.write),
                blend0_enabled,
                write_mask0,
            };
            let rs_meta = NyrsRootSignature {
                parameters: rs.state.parameters.clone(),
                static_samplers: rs.state.static_samplers.clone(),
            };
            let stages = [
                (ShaderStage::Mesh, ms_bytes),
                (ShaderStage::Fragment, ps_bytes.unwrap_or_default()),
            ];
            dev.state.shader_cache.record_pipeline(
                CapturePipelineKind::Mesh,
                &rs_meta,
                &stages[..1 + usize::from(ps_bytes.is_some())],
            );
            let pending = PendingMeshTranslation {
                mem_charge: PendingBlobCharge::new(
                    BlobLedger::process(),
                    (ms_digest, ms_bytes.len()),
                    ps_digest.zip(ps_bytes.map(<[u8]>::len)),
                ),
                ms_bytes: SharedBytecode::intern(ms_digest, ms_bytes),
                ps_bytes: ps_digest
                    .zip(ps_bytes)
                    .map(|(digest, bytes)| SharedBytecode::intern(digest, bytes)),
                rs_meta,
                render_targets: render_targets.clone(),
                ctx: MeshMaterializerContext {
                    shader_cache: Arc::clone(&dev.state.shader_cache),
                    host: Arc::clone(&dev.state.host),
                    reaper: Arc::clone(&dev.state.deferred_host_handle_reaper),
                    inline_sampler_root_sigs: Arc::clone(&dev.state.inline_sampler_root_sigs),
                },
            };
            let candidate = MeshPipelineTemplate::new_pending(
                rs.state.id,
                lookup_root_signature_owner(dev, rs.state.id),
                pending,
                ms_digest,
                ps_digest,
                MeshPipelineState {
                    render_targets,
                    depth_format,
                    depth,
                    raster,
                    sample_count,
                },
                max_spirv_words,
                ordinal,
                Some(inspect_meta),
            );
            // A racing create may still win the intern; `intern` re-checks under its lock.
            candidate.intern_with_telemetry(
                &dev.state.mesh_pso_registry,
                dev.state.usage_journal(),
                Some(&dev.state.lead_time),
                Some(&dev.state.heavy_gate),
            )
        }
    };

    // Windows-origin devices (and `NYXIA_EAGER_TRANSLATION=1` / `NYXIA_EAGER_PIPELINES=1`)
    // translate inside `CreatePipelineState`, so malformed or over-budget shaders keep failing at
    // create. `NYXIA_EAGER_PIPELINES=1` additionally creates the host pipeline here and reports
    // create-time host failures (including the Xbox unavailable fallback). Otherwise the host
    // pipeline stays deferred until first bind/draw or a prewarm job.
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
            if let (Some(ord), Some(resolved)) = (ordinal, template.resolved()) {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let mut rt_fmt_names = [""; 8];
                let rt_len = template.render_targets.len().min(rt_fmt_names.len());
                for (dst, rt) in rt_fmt_names[..rt_len]
                    .iter_mut()
                    .zip(&template.render_targets[..rt_len])
                {
                    *dst = format_name(rt.format);
                }
                trace_pso_host_err_detail(&PsoHostErrDetail {
                    ordinal: ord,
                    vs_sg: resolved.ms_subgroup_size,
                    ps_sg: resolved.ps_subgroup_size,
                    rt_formats: &rt_fmt_names[..rt_len],
                    dsv_format: template.depth_format.map(format_name),
                    err: err_name,
                });
                if let Some(ms_us) = resolved.ms_duration_us {
                    trace_pso_diag(PsoDiagEvent {
                        ordinal: ord,
                        stage: PsoTraceStage::Mesh,
                        duration_us: ms_us,
                        cache_hit: resolved.ms_cache_hit,
                        category: PsoFailureCategory::HostPipelineError,
                        error: err_name,
                        ok_count,
                    });
                }
            }
            return xbox_unavailable_or_fail(dev, PsoTraceStage::Mesh, ordinal, err_name)
                .inspect(|pso| pso.state.set_identity(identity));
        }
    }

    // Count a new canonical template only once creation succeeded: a failed eager translation or
    // host create returned above and must not inflate `unique_canonical`.
    if is_new_canonical {
        record_pso_unique_canonical(PsoStageKind::Mesh);
        // Persistent-usage prewarm: enqueue only what a previous session actually bound. A
        // deferred template is translated and materialized by the prewarm worker, off the guest
        // thread and ahead of its first bind.
        crate::pipeline_usage::prewarm_mesh_from_journal(
            &dev.state.prewarm,
            &template,
            eager_pipelines,
        );
    }
    // `successful_mesh_psos` counts successful guest creates; it implies neither that the
    // shaders were translated nor that the host pipeline exists yet (see
    // `pso_materialized_mesh`).
    let ok_count = record_successful_mesh_pso();
    record_pso_created(PsoStageKind::Mesh);
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let resolved = template.resolved();
        let ms_us = resolved
            .as_ref()
            .and_then(|r| r.ms_duration_us)
            .unwrap_or_else(|| elapsed_us(t0));
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Mesh,
            duration_us: ms_us,
            cache_hit: resolved.as_ref().is_some_and(|r| r.ms_cache_hit),
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
        if let Some(r) = resolved.as_ref()
            && let Some(ps_us) = r.ps_duration_us
        {
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Pixel,
                duration_us: ps_us,
                cache_hit: r.ps_cache_hit,
                category: PsoFailureCategory::Ok,
                error: "none",
                ok_count,
            });
        }
    }
    // Opt-in A/B experiment (`NYXIA_PREWARM_MESH=1`): compile each newly created canonical mesh
    // pipeline in the background at the lowest priority. Demand binds still coalesce with it.
    if !eager_pipelines && is_new_canonical && dev.state.prewarm_mesh.load(Ordering::Relaxed) {
        dev.state.prewarm.enqueue(
            crate::pipeline_prewarm::RANK_BACKGROUND,
            crate::pipeline_prewarm::PrewarmTarget::Mesh(Arc::clone(&template)),
        );
    }
    // SPIR-V-derived guard flags are known here only when translation already ran; a deferred
    // PSO resolves them inside its single-flight leader and `SetPipelineState` reads them back
    // from the template at bind, never from the constructor's placeholder defaults.
    let pso = new_mesh_pipeline_with_shared_template(
        Arc::clone(&dev.state.host),
        template,
        rs.state.parameters.clone(),
    );
    pso.state.set_identity(identity);
    Ok(pso)
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_graphics_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(10, "CreateGraphicsPipelineState", this);
    record_pso_create_call(10);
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
    return_device_child(this, pso, riid, pp_pipeline_state)
}
}
