//! Pipeline state, root-signature failure, and shader/host error classification traces.

use std::collections::HashSet;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use gantry_host_api::descriptor::DescriptorKind;

use crate::com::{E_INVALIDARG, GUID, HRESULT};
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::root_sig_container::{RefusalRootSigVersion, RootSignatureRefusalInfo, SanitizedFourCc};

use super::{
    d3d12_trace_enabled, format_hr, format_iid, take_saturating_trace_budget, take_trace_budget,
    try_insert_dedup_key,
};

static CREATE_PIPELINE_STATE_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);

/// Format one `CreatePipelineState` trace line for the given device vtable slot (`47` or `86`).
///
/// Only opaque `this`, presence booleans, pipeline kind token, subobject count/bitmask, `riid`,
/// and `HRESULT` are formatted; stream buffer pointers, bytecode pointers/lengths, cached PSO
/// pointers/sizes, and host filesystem paths are never read or printed.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn format_create_pipeline_state_slot_trace(
    slot: u32,
    this: *mut c_void,
    stream_present: bool,
    kind: &'static str,
    subobject_count: u32,
    subobject_mask: u32,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] CreatePipelineState(slot={slot}, this={this:p}, stream={}, kind={kind}, subobjects={subobject_count}, mask={subobject_mask:#x}, riid={}, ppPipelineState={}) -> hr={}",
        if stream_present { "present" } else { "null" },
        format_iid(riid),
        if pp_pipeline_state_present {
            "present"
        } else {
            "null"
        },
        format_hr(hr)
    )
}

/// Emit one `CreatePipelineState` trace line for the given device vtable slot (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
#[allow(clippy::too_many_arguments)]
pub fn trace_create_pipeline_state_slot(
    slot: u32,
    this: *mut c_void,
    stream_present: bool,
    kind: &'static str,
    subobject_count: u32,
    subobject_mask: u32,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_trace_budget(&CREATE_PIPELINE_STATE_TRACE_COUNT, 64) {
        return;
    }
    eprintln!(
        "{}",
        format_create_pipeline_state_slot_trace(
            slot,
            this,
            stream_present,
            kind,
            subobject_count,
            subobject_mask,
            riid,
            pp_pipeline_state_present,
            hr
        )
    );
}

/// Format one `ID3D12Device2::CreatePipelineState` (slot 47) trace line.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn format_create_pipeline_state_trace(
    this: *mut c_void,
    stream_present: bool,
    kind: &'static str,
    subobject_count: u32,
    subobject_mask: u32,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) -> String {
    format_create_pipeline_state_slot_trace(
        47,
        this,
        stream_present,
        kind,
        subobject_count,
        subobject_mask,
        riid,
        pp_pipeline_state_present,
        hr,
    )
}

/// Emit one `ID3D12Device2::CreatePipelineState` (slot 47) trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
#[allow(clippy::too_many_arguments)]
pub fn trace_create_pipeline_state(
    this: *mut c_void,
    stream_present: bool,
    kind: &'static str,
    subobject_count: u32,
    subobject_mask: u32,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) {
    trace_create_pipeline_state_slot(
        47,
        this,
        stream_present,
        kind,
        subobject_count,
        subobject_mask,
        riid,
        pp_pipeline_state_present,
        hr,
    );
}

/// Shader stage token for opt-in PSO diagnostic lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PsoTraceStage {
    Compute,
    Vertex,
    Pixel,
    Mesh,
}

impl PsoTraceStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Vertex => "vertex",
            Self::Pixel => "pixel",
            Self::Mesh => "mesh",
        }
    }
}

/// Failure category token for opt-in PSO diagnostic lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoFailureCategory {
    Ok,
    MalformedShader,
    UnsupportedShader,
    UnsupportedDxil,
    Gfx10SpvError,
    InvalidDescriptor,
    HostPipelineError,
}

impl PsoFailureCategory {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::MalformedShader => "malformed_shader",
            Self::UnsupportedShader => "unsupported_shader",
            Self::UnsupportedDxil => "unsupported_dxil",
            Self::Gfx10SpvError => "gfx10_spv_error",
            Self::InvalidDescriptor => "invalid_descriptor",
            Self::HostPipelineError => "host_pipeline_error",
        }
    }
}

/// Value-type payload for formatting one opt-in PSO diagnostic line.
///
/// Contains only scalar counters, enum tokens, and static error strings — never guest memory,
/// host paths, raw addresses, or shader bytecode lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PsoDiagEvent {
    pub ordinal: u64,
    pub stage: PsoTraceStage,
    pub duration_us: u64,
    pub cache_hit: bool,
    pub category: PsoFailureCategory,
    pub error: &'static str,
    pub ok_count: u64,
}

/// Allocate the next monotonic 1-based PSO creation ordinal.
///
/// Callers must guard this behind [`d3d12_trace_enabled`] to keep the disabled path zero-cost.
#[must_use]
pub fn next_pso_ordinal() -> u64 {
    static NEXT_ORDINAL: AtomicU64 = AtomicU64::new(1);
    NEXT_ORDINAL.fetch_add(1, Ordering::Relaxed)
}

/// Pure single-line formatter for opt-in PSO diagnostics.
///
/// Emits zero host paths, zero raw addresses, zero dynamic shader bytecode lengths, and only
/// static error strings. Note that `error=` is emitted verbatim and may contain spaces (and
/// punctuation such as `/` in `"SM4/5"` or static words like `"bytes"` in `"shader blob shorter
/// than 4 bytes"`); parsers should extract the value between ` error=` and ` ok_count=`.
#[must_use]
pub fn format_pso_diag_trace(event: PsoDiagEvent) -> String {
    let cache = if event.cache_hit { "hit" } else { "miss" };
    format!(
        "[nyxia-d3d12] pso ordinal={} stage={} duration_us={} cache={} category={} error={} ok_count={}",
        event.ordinal,
        event.stage.as_str(),
        event.duration_us,
        cache,
        event.category.as_str(),
        event.error,
        event.ok_count,
    )
}

/// Emit one PSO diagnostic line when `NYXIA_TRACE_D3D12` is enabled.
///
/// No cap is applied beyond env gating because PSO creation is low-frequency relative to
/// per-draw calls and callers need full visibility into first and subsequent pipeline failures.
/// The disabled path returns immediately before formatting, touching atomics, or writing stderr.
pub fn trace_pso_diag(event: PsoDiagEvent) {
    if !d3d12_trace_enabled() {
        return;
    }
    eprintln!("{}", format_pso_diag_trace(event));
}

/// Compile-duration threshold (microseconds) for emitting `pso_slow_compile`.
pub const PSO_SLOW_COMPILE_THRESHOLD_US: u64 = 500_000;

/// SPIR-V word-count threshold for emitting `pso_slow_compile`.
pub const PSO_SLOW_COMPILE_THRESHOLD_WORDS: usize = 65_536;

/// Pure single-line formatter for pre-host slow or large PSO compilation diagnostics.
///
/// Contains only scalar counters, stage label, cache flag, and optional subgroup size
/// (`none` or integer); zero host paths, raw pointers, or ISA dwords.
#[must_use]
pub fn format_pso_slow_compile_trace(
    ordinal: u64,
    stage: PsoTraceStage,
    compile_us: u64,
    spirv_words: usize,
    subgroup: Option<u32>,
    cache_hit: bool,
) -> String {
    let subgroup_desc = match subgroup {
        Some(size) => size.to_string(),
        None => "none".to_string(),
    };
    format!(
        "[nyxia-d3d12] pso_slow_compile ordinal={ordinal} stage={} compile_us={compile_us} spirv_words={spirv_words} subgroup={subgroup_desc} cache_hit={cache_hit}",
        stage.as_str(),
    )
}

/// Emit one pre-host `pso_slow_compile` line when `NYXIA_TRACE_D3D12` is enabled
/// and either the compile duration or SPIR-V word count meets its threshold.
pub fn trace_pso_slow_compile(
    ordinal: u64,
    stage: PsoTraceStage,
    compile_us: u64,
    spirv_words: usize,
    subgroup: Option<u32>,
    cache_hit: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if compile_us < PSO_SLOW_COMPILE_THRESHOLD_US && spirv_words < PSO_SLOW_COMPILE_THRESHOLD_WORDS
    {
        return;
    }
    eprintln!(
        "{}",
        format_pso_slow_compile_trace(ordinal, stage, compile_us, spirv_words, subgroup, cache_hit)
    );
}

/// Process-wide cap for `pso_spirv_budget_exceeded` trace lines.
pub const PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP: u32 = 64;

/// Pure single-line formatter for host SPIR-V word-budget rejection diagnostics.
///
/// Contains only scalar counters and stage label; zero host paths, raw pointers, or ISA dwords.
#[must_use]
pub fn format_pso_spirv_budget_exceeded_trace(
    ordinal: u64,
    stage: PsoTraceStage,
    words: usize,
    limit: usize,
) -> String {
    format!(
        "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal={ordinal} stage={} words={words} limit={limit}",
        stage.as_str(),
    )
}

/// Emit one rate-limited `pso_spirv_budget_exceeded` line when `NYXIA_TRACE_D3D12` is enabled.
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_pso_spirv_budget_exceeded(
    ordinal: u64,
    stage: PsoTraceStage,
    words: usize,
    limit: usize,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_pso_spirv_budget_exceeded_trace(ordinal, stage, words, limit)
    );
}

/// Process-wide cap for `create_root_signature_error` trace lines (separate from `trace_device_slot`).
pub const CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP: u32 = 64;

/// Process-wide cap for always-on `create_root_signature_error` decode-refusal lines.
pub const ROOT_SIGNATURE_DECODE_REFUSAL_CAP: u32 = 8;

/// Maximum sanitized byte length emitted for `create_root_signature_error` detail text.
pub(super) const MAX_ROOT_SIG_ERROR_DETAIL_LEN: usize = 160;

/// Maximum number of parameter tags emitted in `create_root_signature_error` `layout=[...]`.
const MAX_ROOT_SIG_LAYOUT_TAGS: usize = 16;

/// Maximum number of range entries emitted per descriptor table tag in `layout=[...]`.
const MAX_ROOT_SIG_TABLE_RANGE_TAGS: usize = 8;

/// Sanitize diagnostic error detail to bounded ASCII printable text with no newlines.
pub(super) fn sanitize_root_sig_error_detail(detail: &str) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in detail.chars() {
        if out.len() >= MAX_ROOT_SIG_ERROR_DETAIL_LEN {
            break;
        }
        if ch.is_ascii_graphic() {
            if pending_space && !out.is_empty() {
                if out.len() + 1 >= MAX_ROOT_SIG_ERROR_DETAIL_LEN {
                    break;
                }
                out.push(' ');
            }
            pending_space = false;
            out.push(ch);
        } else {
            pending_space = true;
        }
    }
    if out.is_empty() {
        "none".to_string()
    } else {
        out
    }
}

/// Pure single-line formatter for `ID3D12Device::CreateRootSignature` (slot 16) failures.
///
/// Contains only failure stage, formatted `HRESULT`, bounded ASCII printable error detail, and
/// when decoded a compact pointer-free root-signature layout summary. Zero raw pointers,
/// addresses, or guest strings are emitted.
#[must_use]
pub fn format_create_root_signature_failure(
    stage: &str,
    hr: HRESULT,
    detail: &str,
    nyrs: Option<&NyrsRootSignature>,
) -> String {
    let sanitized_detail = sanitize_root_sig_error_detail(detail);
    let mut out = format!(
        "[nyxia-d3d12] create_root_signature_error stage={stage} hr={} err={sanitized_detail}",
        format_hr(hr),
    );
    let Some(rs) = nyrs else {
        return out;
    };
    let mut const_dwords: u64 = 0;
    let mut root_descs: usize = 0;
    let mut tables: usize = 0;
    let mut ranges: usize = 0;
    let mut heaps: usize = 0;
    for param in &rs.parameters {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                const_dwords = const_dwords.saturating_add(u64::from(*dword_count));
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                root_descs += 1;
            }
            RootParamMeta::Table {
                ranges: tbl_ranges, ..
            } => {
                tables += 1;
                ranges = ranges.saturating_add(tbl_ranges.len());
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {
                heaps += 1;
            }
        }
    }
    let _ = write!(
        &mut out,
        " params={} const_dwords={const_dwords} root_descs={root_descs} tables={tables} ranges={ranges} heaps={heaps} static_samplers={} layout=[",
        rs.parameters.len(),
        rs.static_samplers.len(),
    );
    for (idx, param) in rs
        .parameters
        .iter()
        .take(MAX_ROOT_SIG_LAYOUT_TAGS)
        .enumerate()
    {
        if idx > 0 {
            out.push(',');
        }
        match param {
            RootParamMeta::Constants {
                shader_register,
                register_space,
                dword_count,
            } => {
                let _ = write!(
                    &mut out,
                    "const(b{shader_register},s{register_space},{dword_count})"
                );
            }
            RootParamMeta::Cbv {
                shader_register,
                register_space,
            } => {
                let _ = write!(&mut out, "cbv(b{shader_register},s{register_space})");
            }
            RootParamMeta::Srv {
                shader_register,
                register_space,
            } => {
                let _ = write!(&mut out, "srv(t{shader_register},s{register_space})");
            }
            RootParamMeta::Uav {
                shader_register,
                register_space,
            } => {
                let _ = write!(&mut out, "uav(u{shader_register},s{register_space})");
            }
            RootParamMeta::Table {
                shader_register,
                register_space,
                ranges: tbl_ranges,
            } => {
                let _ = write!(&mut out, "tbl(r{shader_register},s{register_space},[");
                for (ri, range) in tbl_ranges
                    .iter()
                    .take(MAX_ROOT_SIG_TABLE_RANGE_TAGS)
                    .enumerate()
                {
                    if ri > 0 {
                        out.push(',');
                    }
                    let kind = match range.kind {
                        DescriptorKind::ConstantBufferView => "cbv",
                        DescriptorKind::ShaderResourceView => "srv",
                        DescriptorKind::UnorderedAccessView => "uav",
                        DescriptorKind::Sampler => "smp",
                        _ => "other",
                    };
                    let _ = write!(&mut out, "{kind}:{}", range.count);
                }
                if tbl_ranges.len() > MAX_ROOT_SIG_TABLE_RANGE_TAGS {
                    let _ = write!(
                        &mut out,
                        ",+{}",
                        tbl_ranges.len() - MAX_ROOT_SIG_TABLE_RANGE_TAGS
                    );
                }
                out.push_str("])");
            }
            RootParamMeta::ResourceHeap => out.push_str("res_heap"),
            RootParamMeta::SamplerHeap => out.push_str("smp_heap"),
        }
    }
    if rs.parameters.len() > MAX_ROOT_SIG_LAYOUT_TAGS {
        let _ = write!(
            &mut out,
            ",+{}",
            rs.parameters.len() - MAX_ROOT_SIG_LAYOUT_TAGS
        );
    }
    out.push(']');
    out
}

/// Emit one rate-limited `create_root_signature_error` line when `NYXIA_TRACE_D3D12` is enabled.
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_create_root_signature_failure(
    stage: &str,
    hr: HRESULT,
    detail: &str,
    nyrs: Option<&NyrsRootSignature>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_create_root_signature_failure(stage, hr, detail, nyrs)
    );
}

/// Pure single-line formatter for a refused root-signature blob at `CreateRootSignature`.
///
/// Emits only blob length, the first four bytes if all four are printable ASCII (otherwise
/// `"binary"`), sanitized DXBC container part names, the parsed root-signature version, and a
/// static reason token. Contains no addresses, digests, or raw payload content.
#[must_use]
pub fn format_root_signature_decode_refusal(info: &RootSignatureRefusalInfo) -> String {
    let mut out = format!(
        "[nyxia-d3d12] create_root_signature_error stage=decode hr={} len={} ",
        format_hr(E_INVALIDARG),
        info.byte_len,
    );
    match info.head_ascii {
        Some(head) => {
            if let Ok(s) = std::str::from_utf8(&head) {
                let _ = write!(&mut out, "head=\"{s}\"");
            } else {
                out.push_str("head=binary");
            }
        }
        None => out.push_str("head=binary"),
    }
    out.push_str(" parts=[");
    for (idx, part) in info.part_names.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match part {
            SanitizedFourCc::Ascii(fourcc) => {
                if let Ok(s) = std::str::from_utf8(fourcc) {
                    out.push_str(s);
                } else {
                    out.push_str("binary");
                }
            }
            SanitizedFourCc::Binary => out.push_str("binary"),
        }
    }
    if info.omitted_parts > 0 {
        if !info.part_names.is_empty() {
            out.push(',');
        }
        let _ = write!(&mut out, "+{}", info.omitted_parts);
    }
    out.push_str("] version=");
    match info.version {
        RefusalRootSigVersion::None => out.push_str("none"),
        RefusalRootSigVersion::Nyrs(v) => {
            let _ = write!(&mut out, "nyrs({v})");
        }
        RefusalRootSigVersion::Rts0(1) => out.push_str("1.0"),
        RefusalRootSigVersion::Rts0(2) => out.push_str("1.1"),
        RefusalRootSigVersion::Rts0(3) => out.push_str("1.2"),
        RefusalRootSigVersion::Rts0(v) => {
            let _ = write!(&mut out, "unknown({v})");
        }
    }
    let _ = write!(&mut out, " reason={}", info.reason);
    out
}

pub(crate) fn emit_root_signature_decode_refusal_with(
    budget: &AtomicU32,
    cap: u32,
    info: &RootSignatureRefusalInfo,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_root_signature_decode_refusal(info));
    true
}

/// Emit one always-on `create_root_signature_error` decode-refusal line to stderr, capped at
/// [`ROOT_SIGNATURE_DECODE_REFUSAL_CAP`] (8) per process even when `NYXIA_TRACE_D3D12` is unset.
pub fn trace_root_signature_decode_refusal(info: &RootSignatureRefusalInfo) {
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_root_signature_decode_refusal_with(
        &EMITTED,
        ROOT_SIGNATURE_DECODE_REFUSAL_CAP,
        info,
        |line| eprintln!("{line}"),
    );
}

/// Classify a [`crate::shader::ShaderBridgeError`] into a privacy-safe category and static label.
#[must_use]
pub fn classify_shader_bridge_error(
    err: &crate::shader::ShaderBridgeError,
) -> (PsoFailureCategory, &'static str) {
    match err {
        crate::shader::ShaderBridgeError::Malformed(msg) => {
            (PsoFailureCategory::MalformedShader, *msg)
        }
        crate::shader::ShaderBridgeError::Unsupported(msg) => {
            (PsoFailureCategory::UnsupportedShader, *msg)
        }
        crate::shader::ShaderBridgeError::UnsupportedDxil(msg) => {
            (PsoFailureCategory::UnsupportedDxil, *msg)
        }
        crate::shader::ShaderBridgeError::Gfx10Spv(inner) => (
            PsoFailureCategory::Gfx10SpvError,
            gfx10_shader_error_label(inner),
        ),
    }
}

/// Static, privacy-safe label for a `gfx10-spv` translator error.
///
/// Returns only the upstream `&'static str` sentence (never the byte offset or any dynamic
/// text), so the result is safe for trace lines and `frame_inspect.json`.
#[must_use]
pub(crate) fn gfx10_shader_error_label(err: &gfx10_spv::ShaderError) -> &'static str {
    match err {
        gfx10_spv::ShaderError::NotDxbc => "not a DXBC container",
        gfx10_spv::ShaderError::Malformed(msg) => msg,
        gfx10_spv::ShaderError::Isa { reason, .. } => reason,
        gfx10_spv::ShaderError::Unsupported { what, .. } => what,
    }
}

/// Classify a [`gantry_host_api::GpuError`] from pipeline creation or command-list recording into
/// a privacy-safe static label.
#[must_use]
pub fn classify_host_pipeline_error(err: &gantry_host_api::GpuError) -> &'static str {
    match err {
        gantry_host_api::GpuError::Unsupported(msg) => msg,
        gantry_host_api::GpuError::InvalidArgument(msg) => msg,
        gantry_host_api::GpuError::OutOfMemory => "out_of_memory",
        gantry_host_api::GpuError::DeviceLost => "device_lost",
        gantry_host_api::GpuError::OutOfRange => "out_of_range",
        gantry_host_api::GpuError::InvalidHandle => "invalid_handle",
        gantry_host_api::GpuError::Timeout => "timeout",
        gantry_host_api::GpuError::SurfaceLost => "surface_lost",
        gantry_host_api::GpuError::OutOfDate => "out_of_date",
        _ => "host_pipeline_error",
    }
}

/// Process-wide cap on unique `pso_host_err_detail` signatures.
pub(crate) const MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS: usize = 64;

/// Process-wide cap on unique `pso_stream_reject` signatures.
pub(crate) const MAX_PSO_STREAM_REJECT_TRACE_SIGS: usize = 64;

/// Privacy-safe scalar detail payload for a failed `create_host_graphics_pipeline` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PsoHostErrDetail<'a> {
    pub(crate) ordinal: u64,
    pub(crate) vs_sg: Option<u32>,
    pub(crate) ps_sg: Option<u32>,
    pub(crate) rt_formats: &'a [&'static str],
    pub(crate) dsv_format: Option<&'static str>,
    pub(crate) err: &'static str,
}

/// Pure formatter for a privacy-safe `pso_host_err_detail` trace line.
#[must_use]
pub(crate) fn format_pso_host_err_detail_trace(detail: &PsoHostErrDetail<'_>) -> String {
    let mut out = format!(
        "[nyxia-d3d12] pso_host_err_detail ordinal={} vs_sg=",
        detail.ordinal
    );
    match detail.vs_sg {
        Some(n) => {
            let _ = write!(&mut out, "{n}");
        }
        None => out.push_str("none"),
    }
    out.push_str(" ps_sg=");
    match detail.ps_sg {
        Some(n) => {
            let _ = write!(&mut out, "{n}");
        }
        None => out.push_str("none"),
    }
    let _ = write!(&mut out, " rts={}:[", detail.rt_formats.len());
    for (idx, fmt) in detail.rt_formats.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(fmt);
    }
    let _ = write!(
        &mut out,
        "] dsv={} err={}",
        detail.dsv_format.unwrap_or("none"),
        detail.err
    );
    out
}

/// Dedup key for `pso_host_err_detail` covering `(err, vs_sg, ps_sg, rts_summary, dsv)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PsoHostErrDetailKey {
    err: &'static str,
    vs_sg: Option<u32>,
    ps_sg: Option<u32>,
    rt_count: u8,
    rt_formats: [&'static str; 8],
    dsv_format: Option<&'static str>,
}

impl PsoHostErrDetailKey {
    fn from_detail(detail: &PsoHostErrDetail<'_>) -> Self {
        let mut rt_formats = [""; 8];
        let rt_len = detail.rt_formats.len().min(8);
        rt_formats[..rt_len].copy_from_slice(&detail.rt_formats[..rt_len]);
        Self {
            err: detail.err,
            vs_sg: detail.vs_sg,
            ps_sg: detail.ps_sg,
            rt_count: detail.rt_formats.len().min(u8::MAX as usize) as u8,
            rt_formats,
            dsv_format: detail.dsv_format,
        }
    }
}

pub(super) fn emit_pso_host_err_detail_with(
    seen: &Mutex<HashSet<PsoHostErrDetailKey>>,
    detail: &PsoHostErrDetail<'_>,
    emit: impl FnOnce(String),
) {
    let key = PsoHostErrDetailKey::from_detail(detail);
    let mut guard = seen.lock().unwrap_or_else(|p| p.into_inner());
    if !try_insert_dedup_key(&mut guard, key, MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS) {
        return;
    }
    drop(guard);
    emit(format_pso_host_err_detail_trace(detail));
}

/// Emit one `pso_host_err_detail` trace line, deduplicated up to 64 unique signatures.
///
/// The disabled path returns before formatting, touching locks, or allocating.
pub(crate) fn trace_pso_host_err_detail(detail: &PsoHostErrDetail<'_>) {
    if !d3d12_trace_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<PsoHostErrDetailKey>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    emit_pso_host_err_detail_with(seen, detail, |l| eprintln!("{l}"));
}

/// Process-wide cap on unique `pso_deferred_create_error` signatures.
pub(crate) const MAX_PSO_DEFERRED_CREATE_ERR_TRACE_SIGS: usize = 64;

/// Pure formatter for a privacy-safe `pso_deferred_create_error` trace line.
///
/// Carries only the stage token and the classified reason string (no ordinal, handle or address).
#[must_use]
pub(crate) fn format_pso_deferred_create_error_trace(
    stage: PsoTraceStage,
    reason: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] pso_deferred_create_error stage={} reason={reason}",
        stage.as_str()
    )
}

pub(super) fn emit_pso_deferred_create_error_with(
    seen: &Mutex<HashSet<(PsoTraceStage, &'static str)>>,
    stage: PsoTraceStage,
    reason: &'static str,
    emit: impl FnOnce(String),
) {
    let mut guard = seen.lock().unwrap_or_else(|p| p.into_inner());
    if !try_insert_dedup_key(
        &mut guard,
        (stage, reason),
        MAX_PSO_DEFERRED_CREATE_ERR_TRACE_SIGS,
    ) {
        return;
    }
    drop(guard);
    emit(format_pso_deferred_create_error_trace(stage, reason));
}

/// Emit one `pso_deferred_create_error` trace line for a **fresh** deferred host materialization
/// failure (demand or prewarm), deduplicated up to 64 unique `(stage, reason)` signatures.
///
/// Latched re-binds of an already-failed pipeline never reach this emitter. The disabled path
/// returns before formatting, touching locks, or allocating.
pub(crate) fn trace_pso_deferred_create_error(
    stage: PsoTraceStage,
    err: &gantry_host_api::GpuError,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<(PsoTraceStage, &'static str)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    emit_pso_deferred_create_error_with(seen, stage, classify_host_pipeline_error(err), |l| {
        eprintln!("{l}");
    });
}

/// Privacy-safe scalar detail payload for a rejected PSO creation or stream parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PsoStreamRejectDetail {
    pub(crate) slot: u32,
    pub(crate) reason: &'static str,
    pub(crate) subobject_type: Option<u32>,
    pub(crate) mask: u32,
    pub(crate) ds1_bounds: bool,
    pub(crate) ib_cut: u32,
    pub(crate) rts_count: u32,
    pub(crate) rejected_topo: Option<u32>,
    pub(crate) dxil_kind: Option<u16>,
    pub(crate) hr: HRESULT,
}

/// Dedup key for `pso_stream_reject` covering `(reason, subobject_type, mask, rejected_topo, hr)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PsoStreamRejectKey {
    reason: &'static str,
    subobject_type: Option<u32>,
    mask: u32,
    rejected_topo: Option<u32>,
    hr: HRESULT,
}

impl PsoStreamRejectKey {
    const fn from_detail(detail: &PsoStreamRejectDetail) -> Self {
        Self {
            reason: detail.reason,
            subobject_type: detail.subobject_type,
            mask: detail.mask,
            rejected_topo: detail.rejected_topo,
            hr: detail.hr,
        }
    }
}

/// Pure formatter for a privacy-safe `pso_stream_reject` trace line.
#[must_use]
pub(crate) fn format_pso_stream_reject_trace(detail: &PsoStreamRejectDetail) -> String {
    let mut out = format!(
        "[nyxia-d3d12] pso_stream_reject slot={} reason={} subobj=",
        detail.slot, detail.reason
    );
    match detail.subobject_type {
        Some(ty) => {
            let _ = write!(&mut out, "{ty}");
        }
        None => out.push_str("none"),
    }
    let _ = write!(
        &mut out,
        " mask={:#x} ds1_bounds={} ib_cut={} rts={} hr={}",
        detail.mask,
        detail.ds1_bounds,
        detail.ib_cut,
        detail.rts_count,
        format_hr(detail.hr)
    );
    if let Some(topo) = detail.rejected_topo {
        let _ = write!(&mut out, " topo={topo}");
    }
    if let Some(dxil_kind) = detail.dxil_kind {
        let _ = write!(&mut out, " dxil_kind={dxil_kind}");
    }
    out
}

pub(super) fn emit_pso_stream_reject_with(
    seen: &Mutex<HashSet<PsoStreamRejectKey>>,
    detail: &PsoStreamRejectDetail,
    emit: impl FnOnce(String),
) {
    let key = PsoStreamRejectKey::from_detail(detail);
    let mut guard = seen.lock().unwrap_or_else(|p| p.into_inner());
    if !try_insert_dedup_key(&mut guard, key, MAX_PSO_STREAM_REJECT_TRACE_SIGS) {
        return;
    }
    drop(guard);
    emit(format_pso_stream_reject_trace(detail));
}

/// Record always-on stream rejection counters and emit one `pso_stream_reject` trace line,
/// deduplicated up to 64 unique signatures.
///
/// Always increments the milestone counters before checking `NYXIA_TRACE_D3D12`; when tracing is
/// disabled, returns immediately afterward without formatting, touching locks, or allocating.
pub(crate) fn trace_pso_stream_reject(detail: &PsoStreamRejectDetail) {
    super::record_pso_stream_reject(detail.reason, detail.subobject_type);
    if !d3d12_trace_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<PsoStreamRejectKey>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    emit_pso_stream_reject_with(seen, detail, |l| eprintln!("{l}"));
}

/// Process-wide cap for `pso_vertex_subgroup_fallback` trace lines.
pub const PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP: u32 = 16;

static VERTEX_SUBGROUP_FALLBACK_COUNT: AtomicU64 = AtomicU64::new(0);

/// Increment the process-wide counter for graphics PSOs that fell back from an
/// unsupported explicit vertex subgroup size to host default width, returning
/// the new cumulative count.
pub fn record_vertex_subgroup_fallback() -> u64 {
    VERTEX_SUBGROUP_FALLBACK_COUNT
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1)
}

/// Return the cumulative number of graphics PSOs that fell back from an
/// unsupported explicit vertex subgroup size to host default width.
#[must_use]
pub fn vertex_subgroup_fallback_count() -> u64 {
    VERTEX_SUBGROUP_FALLBACK_COUNT.load(Ordering::Relaxed)
}

/// Pure single-line, address-free formatter for a vertex subgroup-size fallback event.
#[must_use]
pub fn format_pso_vertex_subgroup_fallback_trace(
    requested_vs_sg: u32,
    ps_sg: Option<u32>,
    count: u64,
) -> String {
    match ps_sg {
        Some(ps) => format!(
            "[nyxia-d3d12] pso_vertex_subgroup_fallback requested_vs_sg={requested_vs_sg} ps_sg={ps} count={count}"
        ),
        None => format!(
            "[nyxia-d3d12] pso_vertex_subgroup_fallback requested_vs_sg={requested_vs_sg} ps_sg=none count={count}"
        ),
    }
}

pub(crate) fn emit_pso_vertex_subgroup_fallback_with(
    budget: &AtomicU32,
    cap: u32,
    requested_vs_sg: u32,
    ps_sg: Option<u32>,
    count: u64,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_pso_vertex_subgroup_fallback_trace(
        requested_vs_sg,
        ps_sg,
        count,
    ));
    true
}

/// Emit one capped, address-free `pso_vertex_subgroup_fallback` trace line when
/// `NYXIA_TRACE_D3D12` is enabled (first [`PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP`]
/// occurrences per process).
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_pso_vertex_subgroup_fallback(requested_vs_sg: u32, ps_sg: Option<u32>, count: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_pso_vertex_subgroup_fallback_with(
        &EMITTED,
        PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP,
        requested_vs_sg,
        ps_sg,
        count,
        |line| eprintln!("{line}"),
    );
}

/// Process-wide cap for `unavailable_pso_skipped` trace lines.
pub const UNAVAILABLE_PSO_SKIPPED_TRACE_CAP: u32 = 32;

/// Pure single-line, address-free formatter for a skipped draw/dispatch under an
/// Xbox-origin `PipelineKind::Unavailable` PSO.
#[must_use]
pub fn format_unavailable_pso_skipped_trace(
    op: &'static str,
    ordinal: Option<u64>,
    stage: PsoTraceStage,
    reason: &'static str,
) -> String {
    match ordinal {
        Some(ord) => format!(
            "[nyxia-d3d12] unavailable_pso_skipped op={op} ordinal={ord} stage={} reason={reason}",
            stage.as_str(),
        ),
        None => format!(
            "[nyxia-d3d12] unavailable_pso_skipped op={op} ordinal=none stage={} reason={reason}",
            stage.as_str(),
        ),
    }
}

pub(crate) fn emit_unavailable_pso_skipped_with(
    budget: &AtomicU32,
    cap: u32,
    op: &'static str,
    ordinal: Option<u64>,
    stage: PsoTraceStage,
    reason: &'static str,
    emit: impl FnOnce(String),
) -> bool {
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_unavailable_pso_skipped_trace(
        op, ordinal, stage, reason,
    ));
    true
}

/// Emit one capped, address-free `unavailable_pso_skipped` trace line when
/// `NYXIA_TRACE_D3D12` is enabled (first [`UNAVAILABLE_PSO_SKIPPED_TRACE_CAP`]
/// occurrences per process).
///
/// The disabled path returns immediately before formatting, touching atomics, or allocating.
pub fn trace_unavailable_pso_skipped(
    op: &'static str,
    ordinal: Option<u64>,
    stage: PsoTraceStage,
    reason: &'static str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_unavailable_pso_skipped_with(
        &EMITTED,
        UNAVAILABLE_PSO_SKIPPED_TRACE_CAP,
        op,
        ordinal,
        stage,
        reason,
        |line| eprintln!("{line}"),
    );
}
