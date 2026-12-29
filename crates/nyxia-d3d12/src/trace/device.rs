//! Device, heap, command-object, resource-creation, and view trace helpers.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::com::{E_NOTIMPL, GUID, HRESULT, IID_IUNKNOWN, S_OK};
use crate::exports::GuestVirtualAllocation;
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_DESC, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_QUERY_HEAP_DESC, D3D12_RESOURCE_DESC, D3D12_SAMPLER_DESC_X,
    D3D12_SAMPLER_DESC2, D3D12_SHADER_CACHE_SESSION_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
};

use super::{
    PUBLIC_DEVICE_SLOT_COUNT, d3d12_trace_enabled, format_guid, format_hr, format_iid,
    format_iid_bytes, guid_from_bytes, guid_to_bytes, take_trace_budget,
};

/// Emit one `D3D12XboxCreateDevice` trace line (capped at 64 per process).
///
/// `adapter` and `params` are formatted as opaque pointers and never dereferenced.
/// `riid_bytes` is the already-copied 16-byte guest IID, or `None` for a null `riid`.
pub fn trace_xbox_create_device(
    adapter: *mut c_void,
    params: *const c_void,
    riid_bytes: Option<[u8; 16]>,
    ppv_device: *mut *mut c_void,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    let (riid_desc, bytes_desc) = match riid_bytes {
        Some(bytes) => {
            let iid = guid_from_bytes(bytes);
            (
                format_iid(Some(&iid)),
                format!(" bytes={}", format_iid_bytes(Some(bytes))),
            )
        }
        None => ("null".to_string(), String::new()),
    };
    eprintln!(
        "[nyxia-d3d12] D3D12XboxCreateDevice(adapter={adapter:p}, params={params:p}, riid={riid_desc}{bytes_desc}, ppv_device={ppv_device:p}) -> hr={}",
        format_hr(hr)
    );
}

/// Format one `OpenExistingHeapFromAddress` trace line.
///
/// `this` and `pAddress` are formatted as opaque pointers and never dereferenced.
#[must_use]
pub fn format_open_existing_heap_trace(
    this: *mut c_void,
    p_address: *const c_void,
    riid: Option<GUID>,
    allocation: Option<GuestVirtualAllocation>,
    desc: Option<D3D12_HEAP_DESC>,
    hr: HRESULT,
) -> String {
    let riid_desc = match riid {
        Some(guid) => format!(
            "riid={} bytes={}",
            format_iid(Some(&guid)),
            format_iid_bytes(Some(guid_to_bytes(&guid)))
        ),
        None => "riid=null".to_string(),
    };
    let allocation_desc = match allocation {
        Some(a) => format!(
            "allocationBase={:#x}, allocationSize={:#x}, regionBase={:#x}, regionSize={:#x}, committed={}",
            a.allocation_base, a.allocation_size, a.region_base, a.region_size, a.committed
        ),
        None => "allocation=none".to_string(),
    };
    let heap_desc = match desc {
        Some(d) => format!(
            "heap={{size={:#x}, align={:#x}, type={}, cpuPage={}, pool={}, flags={:#x}}}",
            d.size_in_bytes,
            d.alignment,
            d.properties.ty,
            d.properties.cpu_page_property,
            d.properties.memory_pool_preference,
            d.flags
        ),
        None => "heap=none".to_string(),
    };
    format!(
        "[nyxia-d3d12] OpenExistingHeapFromAddress(this={this:p}, pAddress={p_address:p}, {riid_desc}, {allocation_desc}, {heap_desc}) -> hr={}",
        format_hr(hr)
    )
}

/// Format one `CreateShaderCacheSession` trace line.
///
/// `this` is formatted as an opaque pointer and never dereferenced; `desc` and `riid` are
/// already-copied values.
#[must_use]
pub fn format_create_shader_cache_session_trace(
    this: *mut c_void,
    desc: Option<D3D12_SHADER_CACHE_SESSION_DESC>,
    riid: Option<GUID>,
    hr: HRESULT,
) -> String {
    let desc_desc = match desc {
        Some(d) => format!(
            "desc={{identifier={}, mode={}, flags={:#x}, maxMemoryBytes={:#x}, maxEntries={:#x}, maxValueFileSize={:#x}, version={:#x}}}",
            format_guid(&d.identifier),
            d.mode,
            d.flags,
            d.maximum_in_memory_cache_size_bytes,
            d.maximum_in_memory_cache_entries,
            d.maximum_value_file_size_bytes,
            d.version
        ),
        None => "desc=none".to_string(),
    };
    let riid_desc = match riid {
        Some(guid) => format!(
            "riid={} bytes={}",
            format_iid(Some(&guid)),
            format_iid_bytes(Some(guid_to_bytes(&guid)))
        ),
        None => "riid=null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateShaderCacheSession(this={this:p}, {desc_desc}, {riid_desc}) -> hr={}",
        format_hr(hr)
    )
}

/// Emit one `CreateShaderCacheSession` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_create_shader_cache_session(
    this: *mut c_void,
    desc: Option<D3D12_SHADER_CACHE_SESSION_DESC>,
    riid: Option<GUID>,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_create_shader_cache_session_trace(this, desc, riid, hr)
    );
}

/// Format one `CreateQueryHeap` (slot 39) trace line.
#[must_use]
pub fn format_create_query_heap_trace(
    this: *mut c_void,
    desc: Option<D3D12_QUERY_HEAP_DESC>,
    riid: Option<GUID>,
    hr: HRESULT,
) -> String {
    let desc_desc = match desc {
        Some(d) => format!(
            "desc={{type={}, count={}, nodeMask={:#x}}}",
            d.ty, d.count, d.node_mask
        ),
        None => "desc=none".to_string(),
    };
    let riid_desc = match riid {
        Some(guid) => format!("riid={}", format_iid(Some(&guid))),
        None => "riid=null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateQueryHeap(slot=39, this={this:p}, {desc_desc}, {riid_desc}) -> hr={}",
        format_hr(hr)
    )
}

/// Emit one `CreateQueryHeap` (slot 39) trace line (capped at 64 per process).
pub fn trace_create_query_heap(
    this: *mut c_void,
    desc: Option<D3D12_QUERY_HEAP_DESC>,
    riid: Option<GUID>,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!("{}", format_create_query_heap_trace(this, desc, riid, hr));
}

/// Maximum number of indirect argument type discriminants captured in a
/// `CreateCommandSignature` trace line.
pub const MAX_TRACE_COMMAND_SIGNATURE_ARG_TYPES: usize = 4;

/// Bounded, address-free diagnostic summary for `CreateCommandSignature` (slot 41).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommandSignatureTraceInfo {
    /// Copied `D3D12_COMMAND_SIGNATURE_DESC::byte_stride`.
    pub byte_stride: u32,
    /// Copied `D3D12_COMMAND_SIGNATURE_DESC::num_argument_descs`.
    pub num_args: u32,
    /// Copied `D3D12_COMMAND_SIGNATURE_DESC::node_mask`.
    pub node_mask: u32,
    /// Number of valid entries stored in `arg_types` (`0..=4`).
    pub arg_type_count: u8,
    /// Up to the first 4 raw `D3D12_INDIRECT_ARGUMENT_TYPE` discriminants.
    pub arg_types: [u32; MAX_TRACE_COMMAND_SIGNATURE_ARG_TYPES],
}

impl CommandSignatureTraceInfo {
    /// Build a header-only summary from a copied descriptor without reading `p_argument_descs`.
    #[must_use]
    pub const fn from_desc_header(desc: &D3D12_COMMAND_SIGNATURE_DESC) -> Self {
        Self {
            byte_stride: desc.byte_stride,
            num_args: desc.num_argument_descs,
            node_mask: desc.node_mask,
            arg_type_count: 0,
            arg_types: [0; MAX_TRACE_COMMAND_SIGNATURE_ARG_TYPES],
        }
    }

    /// Return the captured raw argument type discriminants as a bounded slice.
    #[must_use]
    pub fn arg_types_slice(&self) -> &[u32] {
        let count = (self.arg_type_count as usize).min(MAX_TRACE_COMMAND_SIGNATURE_ARG_TYPES);
        &self.arg_types[..count]
    }
}

/// Format one `CreateCommandSignature` (slot 41) trace line.
#[must_use]
pub fn format_create_command_signature_trace(
    this: *mut c_void,
    info: Option<CommandSignatureTraceInfo>,
    root_sig_present: bool,
    riid: Option<GUID>,
    reason: &'static str,
    hr: HRESULT,
) -> String {
    let desc_desc = match info {
        Some(d) => {
            let mut arg_types = String::new();
            for (idx, ty) in d.arg_types_slice().iter().enumerate() {
                if idx > 0 {
                    arg_types.push(',');
                }
                let _ = write!(&mut arg_types, "{ty:#x}");
            }
            format!(
                "desc={{byteStride={}, numArgs={}, nodeMask={:#x}, argTypes=[{arg_types}]}}",
                d.byte_stride, d.num_args, d.node_mask
            )
        }
        None => "desc=none".to_string(),
    };
    let riid_desc = match riid {
        Some(guid) => format!("riid={}", format_iid(Some(&guid))),
        None => "riid=null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateCommandSignature(slot=41, this={this:p}, {desc_desc}, rootSig={}, {riid_desc}, reason={reason}) -> hr={}",
        if root_sig_present { "present" } else { "null" },
        format_hr(hr)
    )
}

/// Emit one `CreateCommandSignature` (slot 41) trace line (capped at 64 per process).
pub fn trace_create_command_signature(
    this: *mut c_void,
    info: Option<CommandSignatureTraceInfo>,
    root_sig_present: bool,
    riid: Option<GUID>,
    reason: &'static str,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_create_command_signature_trace(this, info, root_sig_present, riid, reason, hr)
    );
}

/// Format one Xbox-origin `CreateCommandListX` trace line.
///
/// `this` is an opaque pointer; `list_type` is the first `D3D12_COMMAND_LIST_TYPE` word parsed
/// from the observed console descriptor, and `riid` is the already-copied interface IID.
#[must_use]
pub fn format_xbox_create_command_list_trace(
    this: *mut c_void,
    list_type: Option<D3D12_COMMAND_LIST_TYPE>,
    riid: Option<GUID>,
    hr: HRESULT,
) -> String {
    let type_desc = match list_type {
        Some(ty) => format!("type={ty}"),
        None => "type=none".to_string(),
    };
    let riid_desc = match riid {
        Some(guid) => format!(
            "riid={} bytes={}",
            format_iid(Some(&guid)),
            format_iid_bytes(Some(guid_to_bytes(&guid)))
        ),
        None => "riid=null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateCommandListX(this={this:p}, {type_desc}, {riid_desc}) -> hr={}",
        format_hr(hr)
    )
}

/// Emit one Xbox-origin `CreateCommandListX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_create_command_list(
    this: *mut c_void,
    list_type: Option<D3D12_COMMAND_LIST_TYPE>,
    riid: Option<GUID>,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_command_list_trace(this, list_type, riid, hr)
    );
}

/// Emit one `OpenExistingHeapFromAddress` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_open_existing_heap_from_address(
    this: *mut c_void,
    p_address: *const c_void,
    riid: Option<GUID>,
    allocation: Option<GuestVirtualAllocation>,
    desc: Option<D3D12_HEAP_DESC>,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_open_existing_heap_trace(this, p_address, riid, allocation, desc, hr)
    );
}

/// Format one Xbox-origin slot-48 `CreateCommandQueueX` trace line.
///
/// `this` is an opaque pointer; `desc` is the parsed public command-queue descriptor.
#[must_use]
pub fn format_xbox_create_command_queue_trace(
    this: *mut c_void,
    desc: Option<D3D12_COMMAND_QUEUE_DESC>,
    riid: Option<GUID>,
    hr: HRESULT,
) -> String {
    let desc_desc = match desc {
        Some(d) => format!(
            "desc={{type={}, priority={}, flags={:#x}, node_mask={:#x}}}",
            d.ty, d.priority, d.flags, d.node_mask
        ),
        None => "desc=none".to_string(),
    };
    let riid_desc = match riid {
        Some(guid) => format!(
            "riid={} bytes={}",
            format_iid(Some(&guid)),
            format_iid_bytes(Some(guid_to_bytes(&guid)))
        ),
        None => "riid=null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateCommandQueueX(this={this:p}, {desc_desc}, {riid_desc}) -> hr={}",
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-48 `CreateCommandQueueX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_create_command_queue(
    this: *mut c_void,
    desc: Option<D3D12_COMMAND_QUEUE_DESC>,
    riid: Option<GUID>,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_command_queue_trace(this, desc, riid, hr)
    );
}

/// Format one `CreateReservedResource2` (slot 78) trace line.
///
/// `this` is opaque; `desc`, `riid`, and the presence flags are copied scalar values.
#[must_use]
pub fn format_create_reserved_resource2_trace(
    this: *mut c_void,
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
    hr: HRESULT,
) -> String {
    let desc_desc = match desc {
        Some(d) => format!(
            "desc={{dimension={}, width={}, height={}, depthOrArraySize={}, mipLevels={}, format={}, layout={}, flags={:#x}}}",
            d.dimension,
            d.width,
            d.height,
            d.depth_or_array_size,
            d.mip_levels,
            d.format,
            d.layout,
            d.flags
        ),
        None => "desc=none".to_string(),
    };
    let riid_desc = match riid {
        Some(guid) => format!(
            "riid={} bytes={}",
            format_iid(Some(&guid)),
            format_iid_bytes(Some(guid_to_bytes(&guid)))
        ),
        None => "riid=null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateReservedResource2(this={this:p}, {desc_desc}, layout={layout}, clear={}, protected={}, castableFormats={num_castable_formats}, {riid_desc}, probe={capability_probe}, backing={backing}) -> hr={}",
        if clear_present { "present" } else { "null" },
        if protected_present { "present" } else { "null" },
        format_hr(hr)
    )
}

/// Emit one `CreateReservedResource2` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_create_reserved_resource2(
    this: *mut c_void,
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_create_reserved_resource2_trace(
            this,
            desc,
            layout,
            clear_present,
            protected_present,
            num_castable_formats,
            riid,
            capability_probe,
            backing,
            hr
        )
    );
}

/// Format one `CreateSampler2` (slot 79) trace line.
///
/// `desc` is the copied `D3D12_SAMPLER_DESC2` value (floats rendered as bit patterns for
/// deterministic output); `dest` is the raw destination CPU handle value.
#[must_use]
pub fn format_create_sampler2_trace(
    this: *mut c_void,
    desc: Option<D3D12_SAMPLER_DESC2>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &'static str,
) -> String {
    let desc_desc = match desc {
        Some(d) => {
            let bits = d.border_color.bit_patterns();
            format!(
                "desc={{filter={:#x}, u={}, v={}, w={}, biasBits={:#x}, maxAniso={}, compare={}, borderBits=[{:#x},{:#x},{:#x},{:#x}], minLodBits={:#x}, maxLodBits={:#x}, flags={:#x}}}",
                d.filter,
                d.address_u,
                d.address_v,
                d.address_w,
                d.mip_lod_bias.to_bits(),
                d.max_anisotropy,
                d.comparison_func,
                bits[0],
                bits[1],
                bits[2],
                bits[3],
                d.min_lod.to_bits(),
                d.max_lod.to_bits(),
                d.flags
            )
        }
        None => "desc=none".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateSampler2(this={this:p}, {desc_desc}, dest={:#x}, status={status})",
        dest.ptr
    )
}

/// Emit one `CreateSampler2` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_create_sampler2(
    this: *mut c_void,
    desc: Option<D3D12_SAMPLER_DESC2>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &'static str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!("{}", format_create_sampler2_trace(this, desc, dest, status));
}

/// Format one Xbox-origin slot-78 `SetFrameIntervalX` trace line.
///
/// The observed console call shape is `(pOutput, PeriodMicroseconds, MaxFrameLatency, Flags)`;
/// `output_present` records whether the opaque output pointer is non-null.
#[must_use]
pub fn format_xbox_set_frame_interval_x_trace(
    this: *mut c_void,
    output_present: bool,
    period_us: u32,
    max_frame_latency: u32,
    flags: u32,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] SetFrameIntervalX(this={this:p}, output={}, periodUs={period_us}, maxFrameLatency={max_frame_latency}, flags={flags:#x}) -> hr={}",
        if output_present { "present" } else { "null" },
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-78 `SetFrameIntervalX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_set_frame_interval_x(
    this: *mut c_void,
    output_present: bool,
    period_us: u32,
    max_frame_latency: u32,
    flags: u32,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_set_frame_interval_x_trace(
            this,
            output_present,
            period_us,
            max_frame_latency,
            flags,
            hr
        )
    );
}

/// Format one Xbox-origin slot-79 `ScheduleFrameEventX` trace line.
///
/// The observed console call shape is `(Event, DelayMicroseconds, hEvent, Flags)`;
/// `handle_present` records whether the opaque event handle pointer is non-null.
#[must_use]
pub fn format_xbox_schedule_frame_event_x_trace(
    this: *mut c_void,
    event: u32,
    delay_us: u32,
    handle_present: bool,
    flags: u32,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] ScheduleFrameEventX(this={this:p}, event={event}, delayUs={delay_us}, handle={}, flags={flags:#x}) -> hr={}",
        if handle_present { "present" } else { "null" },
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-79 `ScheduleFrameEventX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_schedule_frame_event_x(
    this: *mut c_void,
    event: u32,
    delay_us: u32,
    handle_present: bool,
    flags: u32,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_schedule_frame_event_x_trace(this, event, delay_us, handle_present, flags, hr)
    );
}

/// Format one Xbox-origin slot-74 virtual memory mapping trace line.
#[must_use]
pub fn format_xbox_map_virtual_memory_x_trace(
    this: *mut c_void,
    va: u64,
    num_pages: u32,
    byte_len: u64,
    out_va: u64,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] MapVirtualMemoryX(slot=74, this={this:p}, va={va:#x}, numPages={num_pages}, bytes={byte_len}, out={out_va:#x}) -> hr={}",
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-74 virtual memory mapping trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_map_virtual_memory_x(
    this: *mut c_void,
    va: u64,
    num_pages: u32,
    byte_len: u64,
    out_va: u64,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_map_virtual_memory_x_trace(this, va, num_pages, byte_len, out_va, hr)
    );
}

/// Format one Xbox-origin slot-61 `CreateSamplerX` trace line.
#[must_use]
pub fn format_xbox_create_sampler_x_trace(
    this: *mut c_void,
    desc: Option<&D3D12_SAMPLER_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
    hr: HRESULT,
) -> String {
    match desc {
        Some(d) => format!(
            "[nyxia-d3d12] CreateSamplerX(slot=61, this={this:p}, dest={:#x}, filter=({},{},{}), reduction={}, addr=({},{},{}), aniso={}, status={status}) -> hr={}",
            dest.ptr,
            d.min_filter,
            d.mag_filter,
            d.mip_filter,
            d.reduction,
            d.address_u,
            d.address_v,
            d.address_w,
            d.max_anisotropy,
            format_hr(hr)
        ),
        None => format!(
            "[nyxia-d3d12] CreateSamplerX(slot=61, this={this:p}, dest={:#x}, desc=none, status={status}) -> hr={}",
            dest.ptr,
            format_hr(hr)
        ),
    }
}

/// Emit one Xbox-origin slot-61 `CreateSamplerX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_create_sampler_x(
    this: *mut c_void,
    desc: Option<&D3D12_SAMPLER_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_sampler_x_trace(this, desc, dest, status, hr)
    );
}

/// Optional inline UMA texture metadata attached to a `CreateShaderResourceViewX` trace line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XboxCreateSrvXInlineMeta {
    /// Whether the texture was synthesized or resolved from the inline cache by slot 70.
    pub inline: bool,
    /// Raw `D3D12_TEXTURE_LAYOUT` value from `p_resource_desc`.
    pub layout: u32,
    /// Guest bytes uploaded during this SRV creation call (`0` when skipped or cached clean).
    pub uploaded: u64,
}

/// Format one `CreateShaderResourceView` (slot 18) raytracing acceleration structure
/// (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`, dim=11) trace line.
#[must_use]
pub fn format_create_rtas_srv_trace(
    this: *mut c_void,
    resource_present: bool,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    location: u64,
    status: &str,
) -> String {
    format!(
        "[nyxia-d3d12] CreateShaderResourceView(slot=18, this={this:p}, resource={}, dim=11, dest={:#x}, location={location:#x}, status={status})",
        if resource_present { "present" } else { "null" },
        dest.ptr,
    )
}

/// Emit one `CreateShaderResourceView` (slot 18) dim=11 trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_create_rtas_srv(
    this: *mut c_void,
    resource_present: bool,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    location: u64,
    status: &str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_create_rtas_srv_trace(this, resource_present, dest, location, status)
    );
}

/// Format one Xbox-origin slot-70 `CreateShaderResourceViewX` trace line with optional inline
/// texture upload metadata.
#[must_use]
pub fn format_xbox_create_shader_resource_view_x_trace_with_meta(
    this: *mut c_void,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
    hr: HRESULT,
    meta: Option<XboxCreateSrvXInlineMeta>,
) -> String {
    match (desc, meta) {
        (Some(d), Some(m)) => format!(
            "[nyxia-d3d12] CreateShaderResourceViewX(slot=70, this={this:p}, dest={:#x}, format={}, dim={}, first={}, count={}, stride={}, flags={:#x}, va={:#x}, inline={}, layout={}, uploaded={}, status={status}) -> hr={}",
            dest.ptr,
            d.format,
            d.view_dimension,
            d.first_element_or_mip,
            d.num_elements_or_mips,
            d.structure_byte_stride,
            d.flags,
            d.gpu_virtual_address,
            m.inline,
            m.layout,
            m.uploaded,
            format_hr(hr)
        ),
        (Some(d), None) => format!(
            "[nyxia-d3d12] CreateShaderResourceViewX(slot=70, this={this:p}, dest={:#x}, format={}, dim={}, first={}, count={}, stride={}, flags={:#x}, va={:#x}, status={status}) -> hr={}",
            dest.ptr,
            d.format,
            d.view_dimension,
            d.first_element_or_mip,
            d.num_elements_or_mips,
            d.structure_byte_stride,
            d.flags,
            d.gpu_virtual_address,
            format_hr(hr)
        ),
        (None, _) => format!(
            "[nyxia-d3d12] CreateShaderResourceViewX(slot=70, this={this:p}, dest={:#x}, desc=none, status={status}) -> hr={}",
            dest.ptr,
            format_hr(hr)
        ),
    }
}

/// Format one Xbox-origin slot-70 `CreateShaderResourceViewX` trace line.
#[must_use]
pub fn format_xbox_create_shader_resource_view_x_trace(
    this: *mut c_void,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
    hr: HRESULT,
) -> String {
    format_xbox_create_shader_resource_view_x_trace_with_meta(this, desc, dest, status, hr, None)
}

/// Emit one Xbox-origin slot-70 `CreateShaderResourceViewX` trace line (capped at 64 per process)
/// with optional inline texture upload metadata.
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_create_shader_resource_view_x_with_meta(
    this: *mut c_void,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
    hr: HRESULT,
    meta: Option<XboxCreateSrvXInlineMeta>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_shader_resource_view_x_trace_with_meta(
            this, desc, dest, status, hr, meta
        )
    );
}

/// Emit one Xbox-origin slot-70 `CreateShaderResourceViewX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_create_shader_resource_view_x(
    this: *mut c_void,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
    hr: HRESULT,
) {
    trace_xbox_create_shader_resource_view_x_with_meta(this, desc, dest, status, hr, None);
}

/// Format one Xbox-origin slot-71 `CreateUnorderedAccessViewX` trace line.
#[must_use]
pub fn format_xbox_create_unordered_access_view_x_trace(
    this: *mut c_void,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
) -> String {
    match desc {
        Some(d) => format!(
            "[nyxia-d3d12] CreateUnorderedAccessViewX(slot=71, this={this:p}, dest={:#x}, format={}, dim={}, first={}, count={}, stride={}, flags={:#x}, va={:#x}, counterVa={:#x}, status={status})",
            dest.ptr,
            d.format,
            d.view_dimension,
            d.first_element_or_mip,
            d.num_elements_or_plane,
            d.structure_byte_stride,
            d.flags,
            d.gpu_virtual_address,
            d.counter_gpu_virtual_address
        ),
        None => format!(
            "[nyxia-d3d12] CreateUnorderedAccessViewX(slot=71, this={this:p}, dest={:#x}, desc=none, status={status})",
            dest.ptr
        ),
    }
}

/// Emit one Xbox-origin slot-71 `CreateUnorderedAccessViewX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_create_unordered_access_view_x(
    this: *mut c_void,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC_X>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    status: &str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_unordered_access_view_x_trace(this, desc, dest, status)
    );
}

/// Emit one `QueryInterface` trace line (capped at 128 per process).
///
/// Successful `IID_IUnknown` queries are skipped to reduce noise.
pub fn trace_query_interface(this: *mut c_void, iid: &GUID, hr: HRESULT) {
    if !d3d12_trace_enabled() {
        return;
    }
    if hr == S_OK && *iid == IID_IUNKNOWN {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 128 {
        return;
    }
    let bytes = guid_to_bytes(iid);
    eprintln!(
        "[nyxia-d3d12] QueryInterface(this={this:p}, riid={} bytes={}) -> hr={}",
        format_iid(Some(iid)),
        format_iid_bytes(Some(bytes)),
        format_hr(hr)
    );
}

/// Emit the first-hit trace line for a public device vtable slot (`0..=79`).
///
/// Each public slot is logged at most once per process via a two-word atomic bitmask.
/// Out-of-range slots are ignored without shifting.
pub fn trace_device_slot(slot: u32, method: &'static str, this: *mut c_void) {
    if !d3d12_trace_enabled() {
        return;
    }
    if slot >= PUBLIC_DEVICE_SLOT_COUNT {
        return;
    }
    static HIT_MASK: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let word = (slot / u64::BITS) as usize;
    let bit = 1u64 << (slot % u64::BITS);
    if HIT_MASK[word].fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    eprintln!("[nyxia-d3d12] ID3D12Device.slot[{slot}] {method}(this={this:p})");
}

/// Emit one line for each descriptor an allocation query answers (slots 25 and 108), with the
/// size and alignment it got (capped at 512 per process).
pub fn trace_allocation_info_desc(
    slot: u32,
    index: usize,
    count: usize,
    desc: &D3D12_RESOURCE_DESC,
    answer: Option<(u64, u64)>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 512 {
        return;
    }
    eprintln!(
        "{}",
        format_allocation_info_desc_trace(slot, index, count, desc, answer)
    );
}

/// Format one descriptor line of an allocation query.
#[must_use]
pub fn format_allocation_info_desc_trace(
    slot: u32,
    index: usize,
    count: usize,
    desc: &D3D12_RESOURCE_DESC,
    answer: Option<(u64, u64)>,
) -> String {
    let answer = match answer {
        Some((size, alignment)) => format!("size={size:#x}, align={alignment:#x}"),
        None => "refused".to_owned(),
    };
    format!(
        "[nyxia-d3d12] AllocationInfo(slot={slot}, desc {}/{count}: dim={} width={} height={} depthOrArray={} mips={} format={} samples={} layout={} flags={:#x} align={:#x}) -> {answer}",
        index + 1,
        desc.dimension,
        desc.width,
        desc.height,
        desc.depth_or_array_size,
        desc.mip_levels,
        desc.format,
        desc.sample_desc.count,
        desc.layout,
        desc.flags,
        desc.alignment,
    )
}

/// Emit one Xbox-origin slot-108 `GetResourceAllocationInfo1` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_get_resource_allocation_info1(
    this: *mut c_void,
    num_resource_descs: u32,
    total_size: u64,
    alignment: u64,
    info1_present: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_get_resource_allocation_info1_trace(
            this,
            num_resource_descs,
            total_size,
            alignment,
            info1_present,
        )
    );
}

/// Format one Xbox-origin slot-108 `GetResourceAllocationInfo1` trace line.
#[must_use]
pub fn format_xbox_get_resource_allocation_info1_trace(
    this: *mut c_void,
    num_resource_descs: u32,
    total_size: u64,
    alignment: u64,
    info1_present: bool,
) -> String {
    format!(
        "[nyxia-d3d12] GetResourceAllocationInfo1(slot=108, this={this:p}, count={num_resource_descs}, info1={}) -> size={total_size:#x}, align={alignment:#x}",
        if info1_present { "present" } else { "null" }
    )
}

/// Format one Xbox-origin slot-133 `CreatePlacedResourceX` trace line.
#[must_use]
pub fn format_xbox_create_placed_resource_x_trace(
    this: *mut c_void,
    resource_location: u64,
    desc: Option<D3D12_RESOURCE_DESC>,
    initial_state: u32,
    clear_present: bool,
    riid: Option<&GUID>,
    capability_probe: bool,
    backing: &'static str,
    hr: HRESULT,
) -> String {
    let desc_text = match desc {
        Some(rd) => format!(
            "dim={} width={} height={} depthOrArray={} mips={} format={} layout={} flags={:#x} align={:#x}",
            rd.dimension,
            rd.width,
            rd.height,
            rd.depth_or_array_size,
            rd.mip_levels,
            rd.format,
            rd.layout,
            rd.flags,
            rd.alignment
        ),
        None => "null".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreatePlacedResourceX(slot=133, this={this:p}, va={resource_location:#x}, desc={desc_text}, state={initial_state:#x}, clear={}, riid={}, probe={capability_probe}, backing={backing}) -> hr={}",
        if clear_present { "present" } else { "null" },
        format_iid(riid),
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-133 `CreatePlacedResourceX` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
#[allow(clippy::too_many_arguments)]
pub fn trace_xbox_create_placed_resource_x(
    this: *mut c_void,
    resource_location: u64,
    desc: Option<D3D12_RESOURCE_DESC>,
    initial_state: u32,
    clear_present: bool,
    riid: Option<&GUID>,
    capability_probe: bool,
    backing: &'static str,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_placed_resource_x_trace(
            this,
            resource_location,
            desc,
            initial_state,
            clear_present,
            riid,
            capability_probe,
            backing,
            hr
        )
    );
}

/// Format one Xbox-origin slot-127 `CreateCommittedResource3` trace line.
///
/// `this` is opaque; `heap_properties`, `desc`, and `riid` are already-copied public scalar
/// snapshots (the `D3D12_RESOURCE_DESC1` tail is never included) and no guest pointer is
/// dereferenced by the formatter.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn format_xbox_create_committed_resource3_trace(
    this: *mut c_void,
    heap_properties: Option<D3D12_HEAP_PROPERTIES>,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<&GUID>,
    capability_probe: bool,
    backing: &'static str,
    hr: HRESULT,
) -> String {
    let heap_text = match heap_properties {
        Some(hp) => format!(
            "{{type={}, cpuPage={}, pool={}, creationMask={:#x}, visibleMask={:#x}}}",
            hp.ty,
            hp.cpu_page_property,
            hp.memory_pool_preference,
            hp.creation_node_mask,
            hp.visible_node_mask
        ),
        None => "none".to_string(),
    };
    let desc_text = match desc {
        Some(rd) => format!(
            "{{dim={}, width={}, height={}, depthOrArray={}, mips={}, format={}, layout={}, flags={:#x}, align={:#x}}}",
            rd.dimension,
            rd.width,
            rd.height,
            rd.depth_or_array_size,
            rd.mip_levels,
            rd.format,
            rd.layout,
            rd.flags,
            rd.alignment
        ),
        None => "none".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateCommittedResource3(slot=127, this={this:p}, heap={heap_text}, heapFlags={heap_flags:#x}, desc={desc_text}, layout={layout}, clear={}, protected={}, castableFormats={num_castable_formats}, riid={}, probe={capability_probe}, backing={backing}) -> hr={}",
        if clear_present { "present" } else { "null" },
        if protected_present { "present" } else { "null" },
        format_iid(riid),
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-127 `CreateCommittedResource3` trace line (capped at 64 per
/// process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
#[allow(clippy::too_many_arguments)]
pub fn trace_xbox_create_committed_resource3(
    this: *mut c_void,
    heap_properties: Option<D3D12_HEAP_PROPERTIES>,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<&GUID>,
    capability_probe: bool,
    backing: &'static str,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_committed_resource3_trace(
            this,
            heap_properties,
            heap_flags,
            desc,
            layout,
            clear_present,
            protected_present,
            num_castable_formats,
            riid,
            capability_probe,
            backing,
            hr
        )
    );
}

/// Format one Xbox-origin slot-62 `CreateComputePipelineStateX` trace line.
///
/// `this` is opaque; `desc` and `riid` are already-copied public scalar snapshots. Only neutral
/// presence booleans and scalar fields are formatted: shader bytecode bytes, cached PSO bytes,
/// extension memory, and descriptor pointer addresses are never read or printed.
#[must_use]
pub fn format_xbox_create_compute_pipeline_state_x_trace(
    this: *mut c_void,
    extension_count: u32,
    extensions_present: bool,
    desc: Option<D3D12_COMPUTE_PIPELINE_STATE_DESC>,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) -> String {
    let desc_text = match desc {
        Some(d) => format!(
            "{{rootSig={}, csBytes={}, nodeMask={:#x}, cachedPso={}, flags={:#x}}}",
            if d.root_signature.is_null() {
                "null"
            } else {
                "present"
            },
            d.cs.byte_length,
            d.node_mask,
            if d.cached_pso.is_null() {
                "null"
            } else {
                "present"
            },
            d.flags
        ),
        None => "none".to_string(),
    };
    format!(
        "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this={this:p}, extensions={{count={extension_count}, ptr={}}}, desc={desc_text}, riid={}, ppPipelineState={}) -> hr={}",
        if extensions_present {
            "present"
        } else {
            "null"
        },
        format_iid(riid),
        if pp_pipeline_state_present {
            "present"
        } else {
            "null"
        },
        format_hr(hr)
    )
}

/// Emit one Xbox-origin slot-62 `CreateComputePipelineStateX` trace line (capped at 64 per
/// process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
#[allow(clippy::too_many_arguments)]
pub fn trace_xbox_create_compute_pipeline_state_x(
    this: *mut c_void,
    extension_count: u32,
    extensions_present: bool,
    desc: Option<D3D12_COMPUTE_PIPELINE_STATE_DESC>,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_create_compute_pipeline_state_x_trace(
            this,
            extension_count,
            extensions_present,
            desc,
            riid,
            pp_pipeline_state_present,
            hr
        )
    );
}

/// Emit the first-hit trace line for a nyxia-owned discovery slot (`80..=143`).
///
/// Each discovery slot is logged at most once per process; the bitmask has exactly one bit per
/// slot so at most 64 lines can ever be emitted. Out-of-range indices are ignored before shifting.
pub fn trace_xbox_ext_slot(slot: u32, this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) {
    if !d3d12_trace_enabled() {
        return;
    }
    const BASE: u32 = crate::xbox_device::XBOX_DEVICE_EXT_BASE_SLOT;
    const COUNT: u32 = crate::xbox_device::XBOX_DEVICE_EXT_SLOT_COUNT as u32;
    let Some(index) = slot.checked_sub(BASE) else {
        return;
    };
    if index >= COUNT || index >= u64::BITS {
        return;
    }
    static HIT_MASK: AtomicU64 = AtomicU64::new(0);
    let bit = 1u64 << index;
    if HIT_MASK.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12DeviceX.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        format_hr(E_NOTIMPL)
    );
}

/// Format a descriptor heap description summary for bounded trace lines.
fn format_descriptor_heap_desc(desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>) -> String {
    match desc {
        Some(d) => format!(
            "{{type={}, count={}, flags={:#x}, nodeMask={:#x}}}",
            d.ty, d.num_descriptors, d.flags, d.node_mask
        ),
        None => "none".to_string(),
    }
}

/// Format one `CreateDescriptorHeap` trace line.
///
/// `desc`, `riid`, and `pp_heap_null` are already-copied public argument summaries; no guest
/// pointer is dereferenced by the formatter.
#[must_use]
pub fn format_create_descriptor_heap_trace(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    pp_heap_null: bool,
    riid: Option<GUID>,
    backing: &'static str,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] CreateDescriptorHeap(this={this:p}, desc={}, ppHeap={}, riid={}, backing={backing}) -> hr={}",
        format_descriptor_heap_desc(desc),
        if pp_heap_null { "null" } else { "present" },
        format_iid(riid.as_ref()),
        format_hr(hr)
    )
}

/// Emit one `CreateDescriptorHeap` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_create_descriptor_heap(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    pp_heap_null: bool,
    riid: Option<GUID>,
    backing: &'static str,
    hr: HRESULT,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_trace_budget(&CREATE_DESCRIPTOR_HEAP_TRACE_COUNT, 64) {
        return;
    }
    eprintln!(
        "{}",
        format_create_descriptor_heap_trace(this, desc, pp_heap_null, riid, backing, hr)
    );
}

static CREATE_DESCRIPTOR_HEAP_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
static HEAP_GET_DESC_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
static HEAP_GET_CPU_HANDLE_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);
static HEAP_GET_GPU_HANDLE_TRACE_COUNT: AtomicU32 = AtomicU32::new(0);

/// Format one `ID3D12DescriptorHeap::GetDesc` trace line.
#[must_use]
pub fn format_heap_get_desc_trace(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetDesc(this={this:p}, desc={})",
        format_descriptor_heap_desc(desc)
    )
}

/// Emit one `ID3D12DescriptorHeap::GetDesc` trace line (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_heap_get_desc(this: *mut c_void, desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_trace_budget(&HEAP_GET_DESC_TRACE_COUNT, 64) {
        return;
    }
    eprintln!("{}", format_heap_get_desc_trace(this, desc));
}

/// Format one `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` trace line.
#[must_use]
pub fn format_heap_get_cpu_handle_trace(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> String {
    let handle_text = if handle.ptr == 0 {
        "null".to_string()
    } else {
        format!("{:#x}", handle.ptr)
    };
    format!(
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetCPUDescriptorHandleForHeapStart(this={this:p}, desc={}, handle={handle_text})",
        format_descriptor_heap_desc(desc)
    )
}

/// Emit one `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` trace line
/// (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_heap_get_cpu_handle(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_trace_budget(&HEAP_GET_CPU_HANDLE_TRACE_COUNT, 64) {
        return;
    }
    eprintln!("{}", format_heap_get_cpu_handle_trace(this, desc, handle));
}

/// Format one `ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart` trace line.
#[must_use]
pub fn format_heap_get_gpu_handle_trace(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    handle: D3D12_GPU_DESCRIPTOR_HANDLE,
) -> String {
    let handle_text = if handle.ptr == 0 {
        "null".to_string()
    } else {
        format!("{:#x}", handle.ptr)
    };
    format!(
        "[nyxia-d3d12] ID3D12DescriptorHeap.GetGPUDescriptorHandleForHeapStart(this={this:p}, desc={}, gpuHandle={handle_text})",
        format_descriptor_heap_desc(desc)
    )
}

/// Emit one `ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart` trace line
/// (capped at 64 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_heap_get_gpu_handle(
    this: *mut c_void,
    desc: Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    handle: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_trace_budget(&HEAP_GET_GPU_HANDLE_TRACE_COUNT, 64) {
        return;
    }
    eprintln!("{}", format_heap_get_gpu_handle_trace(this, desc, handle));
}
