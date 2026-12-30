//! Pipeline-state stream parsing and `CreatePipelineState` dispatch.

use crate::com::{E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT};
use crate::device::return_device_child;
use crate::root_sig::is_live_root_signature;
use crate::trace::{
    PsoStreamRejectDetail, record_mesh_as_hash, record_mesh_ms_hash, record_pso_create_call,
    trace_create_pipeline_state, trace_device_slot, trace_pso_stream_reject,
};
use crate::types::{
    D3D12_BLEND_DESC, D3D12_CACHED_PIPELINE_STATE, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCIL_DESC1, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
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
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use gantry_host_api::pipeline::ShaderStage;
use std::ffi::c_void;
use std::mem::align_of;

use super::super::{DeviceOrigin, ID3D12Device, is_active_device};
use super::compute::{create_compute_pipeline_state_object, validate_compute_pipeline_state};
use super::config::max_host_spirv_words;
use super::graphics::{
    create_graphics_pipeline_state_object_with_budget_slot,
    create_mesh_pipeline_state_object_with_budget_slot, is_valid_depth_dsv_format,
};

pub(in crate::device) const STREAM_ALIGN: usize = align_of::<*mut c_void>();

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
pub(in crate::device) struct CreatePipelineStateTrace {
    pub(in crate::device) stream_present: bool,
    pub(in crate::device) kind: &'static str,
    pub(in crate::device) subobject_count: u32,
    pub(in crate::device) subobject_mask: u32,
    pub(in crate::device) riid: Option<GUID>,
    pub(in crate::device) reject_reason: Option<&'static str>,
    pub(in crate::device) reject_subobj: Option<u32>,
    pub(in crate::device) ds1_bounds: bool,
    pub(in crate::device) ib_cut: u32,
    pub(in crate::device) rts_count: u32,
    pub(in crate::device) rejected_topo: Option<u32>,
    pub(in crate::device) dxil_kind: Option<u16>,
}

impl CreatePipelineStateTrace {
    pub(in crate::device) fn note_first_unsupported(&mut self, reason: &'static str, subobj: u32) {
        if self.reject_reason.is_none() {
            self.reject_reason = Some(reason);
            self.reject_subobj = Some(subobj);
        }
    }

    pub(in crate::device) fn set_reject(&mut self, reason: &'static str, subobj: Option<u32>) {
        self.reject_reason = Some(reason);
        self.reject_subobj = subobj;
    }

    pub(in crate::device) fn emit_reject(&self, slot: u32, reason: &'static str, hr: HRESULT) {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason,
            subobject_type: self.reject_subobj,
            mask: self.subobject_mask,
            ds1_bounds: self.ds1_bounds,
            ib_cut: self.ib_cut,
            rts_count: self.rts_count,
            rejected_topo: self.rejected_topo,
            dxil_kind: self.dxil_kind,
            hr,
        });
    }
}

pub(in crate::device) struct ParsedPipelineStateStream {
    seen_mask: u32,
    effective_shader_mask: u32,
    pub(in crate::device) saw_as: bool,
    pub(in crate::device) saw_unsupported: bool,
    root_signature: Option<*mut c_void>,
    vs: Option<D3D12_SHADER_BYTECODE>,
    ps: Option<D3D12_SHADER_BYTECODE>,
    cs: Option<D3D12_SHADER_BYTECODE>,
    as_shader: Option<D3D12_SHADER_BYTECODE>,
    ms: Option<D3D12_SHADER_BYTECODE>,
    blend: Option<D3D12_BLEND_DESC>,
    sample_mask: Option<u32>,
    rasterizer: Option<D3D12_RASTERIZER_DESC>,
    depth_stencil: Option<D3D12_DEPTH_STENCIL_DESC>,
    pub(in crate::device) depth_bounds_test: bool,
    input_layout: Option<D3D12_INPUT_LAYOUT_DESC>,
    pub(in crate::device) primitive_topology: Option<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    rt_formats: D3D12_RT_FORMAT_ARRAY,
    dsv_format: Option<DXGI_FORMAT>,
    sample_desc: Option<DXGI_SAMPLE_DESC>,
    node_mask: Option<u32>,
    flags: Option<u32>,
}

/// Parse and validate a `D3D12_PIPELINE_STATE_STREAM_DESC` buffer sequentially using unaligned
/// reads only, never constructing a `&[u8]` slice spanning unparsed bytes.
pub(in crate::device) unsafe fn parse_pipeline_state_stream(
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
        saw_as: false,
        saw_unsupported: false,
        root_signature: None,
        vs: None,
        ps: None,
        cs: None,
        as_shader: None,
        ms: None,
        blend: None,
        sample_mask: None,
        rasterizer: None,
        depth_stencil: None,
        depth_bounds_test: false,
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
                    out.depth_stencil = Some(ds1.prefix());
                    if ds1.depth_bounds_test_enable != 0 {
                        trace.ds1_bounds = true;
                        out.depth_bounds_test = true;
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS => {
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
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS => {
                    let bc = std::ptr::read_unaligned(ptr.cast::<D3D12_SHADER_BYTECODE>());
                    if bc.shader_bytecode.is_null() && bc.byte_length != 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    if bc.byte_length != 0 {
                        out.effective_shader_mask |= bit;
                        out.as_shader = Some(bc);
                        out.saw_as = true;
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => {
                    let bc = std::ptr::read_unaligned(ptr.cast::<D3D12_SHADER_BYTECODE>());
                    if bc.shader_bytecode.is_null() && bc.byte_length != 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    if bc.byte_length != 0 {
                        out.effective_shader_mask |= bit;
                        out.ms = Some(bc);
                    }
                }
                // An empty description switches the feature off, which is what the SDK's
                // default stream holds.
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT => {
                    // `D3D12_STREAM_OUTPUT_DESC`: `NumEntries` at 8, `NumStrides` at 24,
                    // `RasterizedStream` at 28. A stream other than 0, or none, changes what
                    // is rasterized also without any entry.
                    let entries = std::ptr::read_unaligned(ptr.add(8).cast::<u32>());
                    let strides = std::ptr::read_unaligned(ptr.add(24).cast::<u32>());
                    let rasterized = std::ptr::read_unaligned(ptr.add(28).cast::<u32>());
                    if entries != 0 || strides != 0 || rasterized != 0 {
                        trace.note_first_unsupported("unsupported_subobject", subobject_type);
                        out.saw_unsupported = true;
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING => {
                    // `D3D12_VIEW_INSTANCING_DESC`: `ViewInstanceCount` at 0, `Flags` at 16.
                    let views = std::ptr::read_unaligned(ptr.cast::<u32>());
                    let flags = std::ptr::read_unaligned(ptr.add(16).cast::<u32>());
                    if views != 0 || flags != 0 {
                        trace.note_first_unsupported("unsupported_subobject", subobject_type);
                        out.saw_unsupported = true;
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2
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

pub(in crate::device) unsafe fn create_pipeline_state_inner(
    this: *mut c_void,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
    trace: &mut CreatePipelineStateTrace,
    slot: u32,
) -> HRESULT {
    record_pso_create_call(slot);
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
    const MAX_MESH_HASH_BYTECODE_BYTES: usize = 64 * 1024 * 1024;
    let has_live_root_sig = parsed
        .root_signature
        .is_some_and(|rs_ptr| is_live_root_signature(rs_ptr));

    let mut ms = parsed.ms;
    let mut as_shader = if parsed.saw_as {
        parsed.as_shader
    } else {
        None
    };
    let mut rejected_as_dxil_kind: Option<u16> = None;

    // On Xbox, subobject 24 can carry a DXIL/NOBC Mesh shader (kind 13) instead of an
    // Amplification/Task shader (kind 14). Only inspect bytecode when a live root signature is
    // present, no non-AS unsupported subobject was seen, and subobject 25 (MS) is absent.
    if dev.state.device_origin == DeviceOrigin::Xbox
        && let Some(bc24) = as_shader
        && ms.is_none()
        && !parsed.saw_unsupported
        && has_live_root_sig
        && !bc24.shader_bytecode.is_null()
        && bc24.byte_length != 0
        && bc24.byte_length <= MAX_MESH_HASH_BYTECODE_BYTES
    {
        // SAFETY: Live root signature is present and bytecode slice is non-null and bounded.
        let bytes = unsafe {
            std::slice::from_raw_parts(bc24.shader_bytecode as *const u8, bc24.byte_length)
        };
        if let Ok(container) = crate::dxbc::parse_dxbc_container(bytes)
            && let Some(dxil_bytes) = container.dxil_bytes
            && let Ok((raw_hdr, _)) = crate::dxil::parse_dxil_program_header_raw(dxil_bytes)
        {
            if raw_hdr.stage == Some(ShaderStage::Mesh) {
                ms = Some(bc24);
                as_shader = None;
            } else {
                rejected_as_dxil_kind = Some(raw_hdr.kind);
            }
        }
    }

    // Single hoisted live-root-sig-guarded hash recording site for AS/MS payloads.
    if has_live_root_sig {
        if let Some(as_bc) = as_shader
            && !as_bc.shader_bytecode.is_null()
            && as_bc.byte_length != 0
            && as_bc.byte_length <= MAX_MESH_HASH_BYTECODE_BYTES
        {
            // SAFETY: Live root signature is present and AS bytecode slice is non-null and bounded.
            let bytes = unsafe {
                std::slice::from_raw_parts(as_bc.shader_bytecode as *const u8, as_bc.byte_length)
            };
            record_mesh_as_hash(bytes);
        }
        if let Some(ms_bc) = ms
            && !ms_bc.shader_bytecode.is_null()
            && ms_bc.byte_length != 0
            && ms_bc.byte_length <= MAX_MESH_HASH_BYTECODE_BYTES
        {
            // SAFETY: Live root signature is present and MS bytecode slice is non-null and bounded.
            let bytes = unsafe {
                std::slice::from_raw_parts(ms_bc.shader_bytecode as *const u8, ms_bc.byte_length)
            };
            record_mesh_ms_hash(bytes);
        }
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
    if as_shader.is_some() {
        trace.kind = "unsupported";
        trace.set_reject(
            "unsupported_amp_shader",
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS),
        );
        trace.dxil_kind = rejected_as_dxil_kind;
        trace.emit_reject(slot, "unsupported_amp_shader", E_NOTIMPL);
        return E_NOTIMPL;
    }
    if ms.is_some() && parsed.vs.is_some_and(|b| b.byte_length != 0) {
        trace.kind = "mixed";
        trace.emit_reject(slot, "mixed_vs_ms", E_INVALIDARG);
        return E_INVALIDARG;
    }
    if parsed.depth_bounds_test {
        let has_valid_depth =
            is_valid_depth_dsv_format(parsed.dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN));
        if !dev.state.host.features().depth_bounds || !has_valid_depth {
            trace.kind = "unsupported";
            trace.set_reject(
                "unsupported_depth_bounds",
                Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1),
            );
            trace.emit_reject(slot, "unsupported_depth_bounds", E_NOTIMPL);
            return E_NOTIMPL;
        }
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
    } else if let Some(ms) = ms {
        trace.kind = "mesh";
        if !dev.state.host.features().mesh_shaders {
            trace.kind = "unsupported";
            trace.set_reject(
                "unsupported_mesh_shaders",
                Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS),
            );
            trace.emit_reject(slot, "unsupported_mesh_shaders", E_NOTIMPL);
            return E_NOTIMPL;
        }
        let ps = match parsed.ps {
            Some(ps) => {
                if ps.shader_bytecode.is_null() && ps.byte_length != 0 {
                    trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
                    return E_INVALIDARG;
                }
                ps
            }
            None => D3D12_SHADER_BYTECODE {
                shader_bytecode: std::ptr::null(),
                byte_length: 0,
            },
        };
        let ps_absent = ps.shader_bytecode.is_null() || ps.byte_length == 0;
        let has_valid_depth =
            is_valid_depth_dsv_format(parsed.dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN));
        if ps_absent && (!has_valid_depth || parsed.rt_formats.num_render_targets > 0) {
            trace.emit_reject(slot, "missing_ps", E_INVALIDARG);
            return E_INVALIDARG;
        }
        let blend = parsed.blend.unwrap_or_default();
        let rasterizer = parsed.rasterizer.unwrap_or_default();
        let depth_stencil = parsed.depth_stencil.unwrap_or_default();
        let sample_desc = parsed.sample_desc.unwrap_or_default();
        match unsafe {
            create_mesh_pipeline_state_object_with_budget_slot(
                dev,
                parsed.root_signature.unwrap_or(std::ptr::null_mut()),
                ms,
                ps,
                &blend,
                &rasterizer,
                &depth_stencil,
                &parsed.rt_formats,
                parsed.dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN),
                &sample_desc,
                max_host_spirv_words(),
                slot,
                parsed.depth_bounds_test,
            )
        } {
            Ok(pso) => pso,
            Err(hr) => return hr,
        }
    } else if parsed.vs.is_some() || parsed.ps.is_some() {
        trace.kind = "graphics";
        let Some(vs) = parsed.vs else {
            trace.emit_reject(slot, "missing_vs", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let ps = match parsed.ps {
            Some(ps) => {
                if ps.shader_bytecode.is_null() && ps.byte_length != 0 {
                    trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
                    return E_INVALIDARG;
                }
                ps
            }
            None => D3D12_SHADER_BYTECODE {
                shader_bytecode: std::ptr::null(),
                byte_length: 0,
            },
        };
        let ps_absent = ps.shader_bytecode.is_null() || ps.byte_length == 0;
        let has_valid_depth =
            is_valid_depth_dsv_format(parsed.dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN));
        if ps_absent && (!has_valid_depth || parsed.rt_formats.num_render_targets > 0) {
            trace.emit_reject(slot, "missing_ps", E_INVALIDARG);
            return E_INVALIDARG;
        }
        let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            ds: Default::default(),
            hs: Default::default(),
            gs: Default::default(),
            stream_output: Default::default(),
            ib_strip_cut_value: 0,
            cached_pso: Default::default(),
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
                parsed.depth_bounds_test,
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
    return_device_child(this, pso, riid_ptr, pp_pipeline_state)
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
