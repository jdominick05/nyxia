//! Zero-overhead-when-disabled `NYXIA_TRACE_D3D12` diagnostics and pure ABI formatters.
//!
//! Every trace helper checks [`d3d12_trace_enabled`] before formatting, touching atomics, or
//! writing a line, so the disabled path does nothing. Emitted lines are prefixed
//! `[nyxia-d3d12]` on stderr and contain only pointers, GUIDs, HRESULTs, and slot indices;
//! guest memory is never read through opaque arguments.

use std::collections::HashSet;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::com::{
    DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY,
    E_POINTER, GUID, HRESULT, IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST, IID_ID3D12COMMAND_ALLOCATOR,
    IID_ID3D12COMMAND_LIST, IID_ID3D12COMMAND_QUEUE, IID_ID3D12COMMAND_SIGNATURE,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE, IID_ID3D12DEVICE_CHILD, IID_ID3D12DEVICE1,
    IID_ID3D12DEVICE2, IID_ID3D12DEVICE3, IID_ID3D12DEVICE4, IID_ID3D12DEVICE5, IID_ID3D12DEVICE6,
    IID_ID3D12DEVICE7, IID_ID3D12DEVICE8, IID_ID3D12DEVICE9, IID_ID3D12DEVICE10,
    IID_ID3D12DEVICE11, IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12HEAP,
    IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12PIPELINE_STATE, IID_ID3D12QUERY_HEAP,
    IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, IID_ID3D12SHADER_CACHE_SESSION, IID_ID3DBLOB,
    IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1, IID_IDXGI_DEVICE_SUB_OBJECT, IID_IDXGI_FACTORY,
    IID_IDXGI_FACTORY1, IID_IDXGI_FACTORY2, IID_IDXGI_FACTORY3, IID_IDXGI_FACTORY4,
    IID_IDXGI_OBJECT, IID_IDXGI_SWAP_CHAIN, IID_IDXGI_SWAP_CHAIN1, IID_IDXGI_SWAP_CHAIN2,
    IID_IDXGI_SWAP_CHAIN3, IID_IUNKNOWN, S_FALSE, S_OK,
};
use gantry_host_api::GpuError;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::resource::{MemoryClass, ResourceState};

use crate::dxgi::DXGI_ERROR_NOT_FOUND;
use crate::exports::GuestVirtualAllocation;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_DESC, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_QUERY_HEAP_DESC,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_SAMPLER_DESC_X, D3D12_SAMPLER_DESC2, D3D12_SHADER_CACHE_SESSION_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT,
    DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS,
    DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_X16_TYPELESS_G8_UINT,
};

/// Number of public `ID3D12Device11` vtable slots (0..=79).
const PUBLIC_DEVICE_SLOT_COUNT: u32 = 80;

/// Returns `true` when `NYXIA_TRACE_D3D12` is present in the environment.
///
/// The check is cached once per process; the variable's value is not interpreted.
#[must_use]
pub fn d3d12_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("NYXIA_TRACE_D3D12").is_some())
}

/// Decode 16 little-endian GUID bytes into a [`GUID`].
#[must_use]
pub fn guid_from_bytes(bytes: [u8; 16]) -> GUID {
    GUID::new(
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u16::from_le_bytes([bytes[4], bytes[5]]),
        u16::from_le_bytes([bytes[6], bytes[7]]),
        [
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ],
    )
}

/// Encode a [`GUID`] into its 16 little-endian bytes.
#[must_use]
pub fn guid_to_bytes(guid: &GUID) -> [u8; 16] {
    let d1 = guid.data1.to_le_bytes();
    let d2 = guid.data2.to_le_bytes();
    let d3 = guid.data3.to_le_bytes();
    [
        d1[0],
        d1[1],
        d1[2],
        d1[3],
        d2[0],
        d2[1],
        d3[0],
        d3[1],
        guid.data4[0],
        guid.data4[1],
        guid.data4[2],
        guid.data4[3],
        guid.data4[4],
        guid.data4[5],
        guid.data4[6],
        guid.data4[7],
    ]
}

/// Format a [`GUID`] as lowercase canonical `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
#[must_use]
pub fn format_guid(guid: &GUID) -> String {
    let d = guid.data4;
    format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        guid.data1, guid.data2, guid.data3, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
    )
}

/// Return the known public COM interface name for `iid`, if recognized.
#[must_use]
pub fn iid_name(iid: &GUID) -> Option<&'static str> {
    let name = match *iid {
        IID_IUNKNOWN => "IUnknown",
        IID_ID3D12OBJECT => "ID3D12Object",
        IID_ID3D12DEVICE_CHILD => "ID3D12DeviceChild",
        IID_ID3D12PAGEABLE => "ID3D12Pageable",
        IID_ID3D12DEVICE => "ID3D12Device",
        IID_ID3D12DEVICE1 => "ID3D12Device1",
        IID_ID3D12DEVICE2 => "ID3D12Device2",
        IID_ID3D12DEVICE3 => "ID3D12Device3",
        IID_ID3D12DEVICE4 => "ID3D12Device4",
        IID_ID3D12DEVICE5 => "ID3D12Device5",
        IID_ID3D12DEVICE6 => "ID3D12Device6",
        IID_ID3D12DEVICE7 => "ID3D12Device7",
        IID_ID3D12DEVICE8 => "ID3D12Device8",
        IID_ID3D12DEVICE9 => "ID3D12Device9",
        IID_ID3D12DEVICE10 => "ID3D12Device10",
        IID_ID3D12DEVICE11 => "ID3D12Device11",
        IID_ID3D12RESOURCE => "ID3D12Resource",
        IID_ID3D12DESCRIPTOR_HEAP => "ID3D12DescriptorHeap",
        IID_ID3D12COMMAND_ALLOCATOR => "ID3D12CommandAllocator",
        IID_ID3D12COMMAND_LIST => "ID3D12CommandList",
        IID_ID3D12GRAPHICS_COMMAND_LIST => "ID3D12GraphicsCommandList",
        IID_ID3D12COMMAND_QUEUE => "ID3D12CommandQueue",
        IID_ID3D12COMMAND_SIGNATURE => "ID3D12CommandSignature",
        IID_ID3D12FENCE => "ID3D12Fence",
        IID_ID3D12ROOT_SIGNATURE => "ID3D12RootSignature",
        IID_ID3D12PIPELINE_STATE => "ID3D12PipelineState",
        IID_ID3D12HEAP => "ID3D12Heap",
        IID_ID3D12QUERY_HEAP => "ID3D12QueryHeap",
        IID_ID3D12SHADER_CACHE_SESSION => "ID3D12ShaderCacheSession",
        IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST => "ID3D12GraphicsCommandListX",
        IID_ID3DBLOB => "ID3DBlob",
        IID_IDXGI_OBJECT => "IDXGIObject",
        IID_IDXGI_DEVICE_SUB_OBJECT => "IDXGIDeviceSubObject",
        IID_IDXGI_ADAPTER => "IDXGIAdapter",
        IID_IDXGI_ADAPTER1 => "IDXGIAdapter1",
        IID_IDXGI_FACTORY => "IDXGIFactory",
        IID_IDXGI_FACTORY1 => "IDXGIFactory1",
        IID_IDXGI_FACTORY2 => "IDXGIFactory2",
        IID_IDXGI_FACTORY3 => "IDXGIFactory3",
        IID_IDXGI_FACTORY4 => "IDXGIFactory4",
        IID_IDXGI_SWAP_CHAIN => "IDXGISwapChain",
        IID_IDXGI_SWAP_CHAIN1 => "IDXGISwapChain1",
        IID_IDXGI_SWAP_CHAIN2 => "IDXGISwapChain2",
        IID_IDXGI_SWAP_CHAIN3 => "IDXGISwapChain3",
        _ => return None,
    };
    Some(name)
}

/// Format an optional IID as `null`, `<Name> {<uuid>}`, or `unknown {<uuid>}`.
#[must_use]
pub fn format_iid(iid: Option<&GUID>) -> String {
    match iid {
        None => "null".to_string(),
        Some(guid) => match iid_name(guid) {
            Some(name) => format!("{name} {{{}}}", format_guid(guid)),
            None => format!("unknown {{{}}}", format_guid(guid)),
        },
    }
}

/// Format raw little-endian IID bytes as 32 lowercase hex characters, or `null`.
#[must_use]
pub fn format_iid_bytes(bytes: Option<[u8; 16]>) -> String {
    let Some(bytes) = bytes else {
        return "null".to_string();
    };
    let mut out = String::with_capacity(32);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Format an `HRESULT` as `0x<8 lowercase hex> (<NAME>)` when known, else `0x<8 hex>`.
#[must_use]
pub fn format_hr(hr: HRESULT) -> String {
    let name = match hr {
        S_OK => "S_OK",
        S_FALSE => "S_FALSE",
        E_NOTIMPL => "E_NOTIMPL",
        E_NOINTERFACE => "E_NOINTERFACE",
        E_POINTER => "E_POINTER",
        E_FAIL => "E_FAIL",
        E_INVALIDARG => "E_INVALIDARG",
        E_OUTOFMEMORY => "E_OUTOFMEMORY",
        DXGI_ERROR_DEVICE_REMOVED => "DXGI_ERROR_DEVICE_REMOVED",
        DXGI_ERROR_NOT_FOUND => "DXGI_ERROR_NOT_FOUND",
        _ => return format!("0x{:08x}", hr as u32),
    };
    format!("0x{:08x} ({name})", hr as u32)
}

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

/// Return whether a trace-family budget slot is still available.
///
/// This helper performs only an atomic increment/compare; callers invoke it only after the
/// tracing-enabled check.
#[inline]
fn take_trace_budget(counter: &AtomicU32, limit: u32) -> bool {
    counter.fetch_add(1, Ordering::Relaxed) < limit
}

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

/// Shader stage token for opt-in PSO diagnostic lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoTraceStage {
    Compute,
    Vertex,
    Pixel,
}

impl PsoTraceStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Vertex => "vertex",
            Self::Pixel => "pixel",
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

/// Maximum sanitized byte length emitted for `create_root_signature_error` detail text.
const MAX_ROOT_SIG_ERROR_DETAIL_LEN: usize = 160;

/// Maximum number of parameter tags emitted in `create_root_signature_error` `layout=[...]`.
const MAX_ROOT_SIG_LAYOUT_TAGS: usize = 16;

/// Maximum number of range entries emitted per descriptor table tag in `layout=[...]`.
const MAX_ROOT_SIG_TABLE_RANGE_TAGS: usize = 8;

/// Sanitize diagnostic error detail to bounded ASCII printable text with no newlines.
fn sanitize_root_sig_error_detail(detail: &str) -> String {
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

/// Process-wide cap for `create_resource_error` trace lines (separate from success trace caps).
pub const CREATE_RESOURCE_ERROR_TRACE_CAP: u32 = 256;

/// Initial resource state or enhanced-barrier layout recorded for a failed resource creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceInitialSpecDiag {
    /// Legacy `D3D12_RESOURCE_STATES` bitfield.
    State(u32),
    /// Enhanced-barrier `D3D12_BARRIER_LAYOUT` discriminant.
    Layout(u32),
}

/// Pointer- and address-free heap context recorded for a failed resource creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceHeapDiag {
    /// Committed-resource heap properties and flags.
    Committed {
        /// Copied `D3D12_HEAP_PROPERTIES`.
        props: D3D12_HEAP_PROPERTIES,
        /// Caller-supplied `D3D12_HEAP_FLAGS`.
        flags: D3D12_HEAP_FLAGS,
    },
    /// Placed-resource backing heap scalar metadata (no heap pointer or virtual address).
    Placed {
        /// Heap's `D3D12_HEAP_TYPE`.
        heap_type: D3D12_HEAP_TYPE,
        /// Heap's `D3D12_HEAP_FLAGS`.
        heap_flags: D3D12_HEAP_FLAGS,
        /// Heap's total byte size.
        heap_size: u64,
        /// Caller-supplied byte offset within the heap.
        heap_offset: u64,
        /// Classified gantry memory class for the heap.
        memory_class: MemoryClass,
    },
    /// Console-origin `CreatePlacedResourceX` placement metadata (raw address never recorded).
    XboxPlacedX {
        /// Effective gantry memory class at the point of failure.
        memory_class: MemoryClass,
        /// Whether the caller passed a non-zero `ResourceLocation`.
        location_present: bool,
    },
}

/// Structured, pointer- and address-free failure context for D3D12 resource-creation calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateResourceFailureDiag {
    /// Static COM method name (e.g. `CreateCommittedResource3`).
    pub method: &'static str,
    /// Vtable slot index of `method`.
    pub slot: u32,
    /// Static failure reason label describing the exact failing branch.
    pub stage: &'static str,
    /// Returned failing `HRESULT` (`< 0`).
    pub hr: HRESULT,
    /// Copied resource descriptor prefix, when read before failing.
    pub desc: Option<D3D12_RESOURCE_DESC>,
    /// Legacy initial resource state or enhanced-barrier initial layout, when known.
    pub initial: Option<ResourceInitialSpecDiag>,
    /// Whether `pOptimizedClearValue` was non-null.
    pub clear_present: bool,
    /// Whether `pProtectedSession` was non-null.
    pub protected_present: bool,
    /// Caller-supplied `NumCastableFormats` count.
    pub castable_formats: u32,
    /// Pointer-free heap context, when available.
    pub heap: Option<ResourceHeapDiag>,
    /// Computed footprint or host memory requirement size in bytes, when available.
    pub footprint_bytes: Option<u64>,
    /// Host memory requirement alignment in bytes, when available.
    pub alloc_align: Option<u64>,
    /// Effective gantry memory class, when classified.
    pub memory_class: Option<MemoryClass>,
    /// Underlying gantry host error, when a host call failed.
    pub host_error: Option<GpuError>,
}

impl CreateResourceFailureDiag {
    /// Build a minimal failure diagnostic record with all optional fields unset.
    #[must_use]
    pub const fn new(method: &'static str, slot: u32, stage: &'static str, hr: HRESULT) -> Self {
        Self {
            method,
            slot,
            stage,
            hr,
            desc: None,
            initial: None,
            clear_present: false,
            protected_present: false,
            castable_formats: 0,
            heap: None,
            footprint_bytes: None,
            alloc_align: None,
            memory_class: None,
            host_error: None,
        }
    }
}

const fn memory_class_label(class: MemoryClass) -> &'static str {
    match class {
        MemoryClass::Device => "Device",
        MemoryClass::Upload => "Upload",
        MemoryClass::Readback => "Readback",
    }
}

fn format_gpu_error_summary(err: GpuError) -> String {
    match err {
        GpuError::OutOfMemory => "OutOfMemory".to_string(),
        GpuError::DeviceLost => "DeviceLost".to_string(),
        GpuError::InvalidHandle => "InvalidHandle".to_string(),
        GpuError::OutOfRange => "OutOfRange".to_string(),
        GpuError::Timeout => "Timeout".to_string(),
        GpuError::SurfaceLost => "SurfaceLost".to_string(),
        GpuError::OutOfDate => "OutOfDate".to_string(),
        GpuError::InvalidArgument(msg) => {
            let clean = sanitize_root_sig_error_detail(msg).replace('"', "'");
            format!("InvalidArgument(\"{clean}\")")
        }
        GpuError::Unsupported(msg) => {
            let clean = sanitize_root_sig_error_detail(msg).replace('"', "'");
            format!("Unsupported(\"{clean}\")")
        }
        other => {
            let clean = sanitize_root_sig_error_detail(other.message()).replace('"', "'");
            format!("Other(\"{clean}\")")
        }
    }
}

/// Pure single-line formatter for failed D3D12 resource-creation diagnostics.
///
/// Emits only method name, slot, static stage label, formatted `HRESULT`, scalar descriptor /
/// heap / allocation metadata, and sanitized `GpuError` variant + static message. Never emits
/// raw pointers, guest addresses, or `this` values.
#[must_use]
pub fn format_create_resource_failure(diag: &CreateResourceFailureDiag) -> String {
    let mut out = format!(
        "[nyxia-d3d12] create_resource_error method={} slot={} stage={} hr={}",
        diag.method,
        diag.slot,
        diag.stage,
        format_hr(diag.hr),
    );
    if let Some(rd) = diag.desc {
        let _ = write!(
            &mut out,
            " desc={{dim={}, width={}, height={}, depthOrArray={}, mips={}, format={}, sampleCount={}, sampleQuality={}, layout={}, flags={:#x}, align={:#x}}}",
            rd.dimension,
            rd.width,
            rd.height,
            rd.depth_or_array_size,
            rd.mip_levels,
            rd.format,
            rd.sample_desc.count,
            rd.sample_desc.quality,
            rd.layout,
            rd.flags,
            rd.alignment,
        );
    }
    match diag.initial {
        Some(ResourceInitialSpecDiag::State(state)) => {
            let _ = write!(&mut out, " initialState={state:#x}");
        }
        Some(ResourceInitialSpecDiag::Layout(layout)) => {
            let _ = write!(&mut out, " initialLayout={layout}");
        }
        None => {}
    }
    let _ = write!(
        &mut out,
        " clear={} protected={} castableFormats={}",
        if diag.clear_present {
            "present"
        } else {
            "null"
        },
        if diag.protected_present {
            "present"
        } else {
            "null"
        },
        diag.castable_formats,
    );
    match diag.heap {
        Some(ResourceHeapDiag::Committed { props, flags }) => {
            let _ = write!(
                &mut out,
                " heap={{type={}, cpuPage={}, pool={}, creationMask={:#x}, visibleMask={:#x}, heapFlags={flags:#x}}}",
                props.ty,
                props.cpu_page_property,
                props.memory_pool_preference,
                props.creation_node_mask,
                props.visible_node_mask,
            );
        }
        Some(ResourceHeapDiag::Placed {
            heap_type,
            heap_flags,
            heap_size,
            heap_offset,
            memory_class,
        }) => {
            let _ = write!(
                &mut out,
                " heap={{heapType={heap_type}, heapFlags={heap_flags:#x}, heapSize={heap_size:#x}, heapOffset={heap_offset:#x}, memoryClass={}}}",
                memory_class_label(memory_class),
            );
        }
        Some(ResourceHeapDiag::XboxPlacedX {
            memory_class,
            location_present,
        }) => {
            let _ = write!(
                &mut out,
                " heap={{memoryClass={}, locationPresent={location_present}}}",
                memory_class_label(memory_class),
            );
        }
        None => {}
    }
    if let Some(footprint) = diag.footprint_bytes {
        let _ = write!(&mut out, " footprintBytes={footprint}");
    }
    if let Some(align) = diag.alloc_align {
        let _ = write!(&mut out, " allocAlign={align}");
    }
    if let Some(class) = diag.memory_class {
        let _ = write!(&mut out, " memoryClass={}", memory_class_label(class));
    }
    if let Some(err) = diag.host_error {
        let _ = write!(&mut out, " hostError={}", format_gpu_error_summary(err));
    }
    out
}

#[cfg(test)]
thread_local! {
    static CAPTURED_CREATE_RESOURCE_FAILURES: std::cell::RefCell<Option<Vec<CreateResourceFailureDiag>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_captured_create_resource_failures<R>(
    f: impl FnOnce() -> R,
) -> (R, Vec<CreateResourceFailureDiag>) {
    let prev = CAPTURED_CREATE_RESOURCE_FAILURES.with(|slot| slot.borrow_mut().replace(Vec::new()));
    let result = f();
    let captured = CAPTURED_CREATE_RESOURCE_FAILURES.with(|slot| {
        let mut guard = slot.borrow_mut();
        let out = guard.take().unwrap_or_default();
        *guard = prev;
        out
    });
    (result, captured)
}

/// Emit one rate-limited `create_resource_error` line when `NYXIA_TRACE_D3D12` is enabled
/// and `diag.hr < 0`.
///
/// Uses a dedicated saturating budget ([`CREATE_RESOURCE_ERROR_TRACE_CAP`]) independent of
/// all 64-call success-path trace caps. When disabled or `hr >= 0`, returns immediately with
/// zero allocations and zero atomic writes.
pub fn trace_create_resource_failure(diag: &CreateResourceFailureDiag) {
    #[cfg(test)]
    if diag.hr < 0 {
        CAPTURED_CREATE_RESOURCE_FAILURES.with(|slot| {
            if let Some(buf) = slot.borrow_mut().as_mut() {
                buf.push(*diag);
            }
        });
    }
    if !d3d12_trace_enabled() || diag.hr >= 0 {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, CREATE_RESOURCE_ERROR_TRACE_CAP) {
        return;
    }
    eprintln!("{}", format_create_resource_failure(diag));
}

/// Process-wide cap for successful (`status == "ok"`) `depth_uav_view` trace lines (independent of
/// 64-call caps and [`DEPTH_UAV_VIEW_ERROR_TRACE_CAP`]).
pub const DEPTH_UAV_VIEW_TRACE_CAP: u32 = 256;

/// Process-wide cap for failed (`status != "ok"`) `depth_uav_view` trace lines (independent of
/// [`DEPTH_UAV_VIEW_TRACE_CAP`] so early `ok` SRVs cannot silence later view failures).
pub const DEPTH_UAV_VIEW_ERROR_TRACE_CAP: u32 = 256;

/// Process-wide cap for `depth_uav_sync` trace lines (independent of 64-call caps).
pub const DEPTH_UAV_SYNC_TRACE_CAP: u32 = 256;

/// Returns `true` when `fmt` is a typeless-depth or depth-stencil `DXGI_FORMAT`.
#[must_use]
pub const fn is_typeless_or_depth_dxgi_format(fmt: DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        DXGI_FORMAT_R16_TYPELESS
            | DXGI_FORMAT_R32_TYPELESS
            | DXGI_FORMAT_R24G8_TYPELESS
            | DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_D16_UNORM
            | DXGI_FORMAT_D16_UNORM_S8_UINT
            | DXGI_FORMAT_D24_UNORM_S8_UINT
            | DXGI_FORMAT_D32_FLOAT
            | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_R16_UNORM_X8_TYPELESS
            | DXGI_FORMAT_X16_TYPELESS_G8_UINT
    )
}

/// Returns `true` when a texture resource should emit `depth_uav_view` diagnostics on view
/// creation (typeless/depth format or `ALLOW_DEPTH_STENCIL`).
#[must_use]
pub const fn is_depth_or_typeless_texture(res_dxgi_fmt: DXGI_FORMAT, res_flags: u32) -> bool {
    is_typeless_or_depth_dxgi_format(res_dxgi_fmt)
        || (res_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
}

/// Returns `true` when a resource should emit `depth_uav_sync` diagnostics on barrier, clear, or
/// copy operations (`ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`, or typeless/depth format with
/// `ALLOW_UNORDERED_ACCESS`).
#[must_use]
pub const fn is_depth_uav_sync_target(res_dxgi_fmt: DXGI_FORMAT, res_flags: u32) -> bool {
    let allow_ds = (res_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
    let allow_uav = (res_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
    allow_uav && (allow_ds || is_typeless_or_depth_dxgi_format(res_dxgi_fmt))
}

/// Return a static privacy-safe name for a Gantry [`ResourceState`].
#[must_use]
pub const fn resource_state_name(state: ResourceState) -> &'static str {
    match state {
        ResourceState::Undefined => "Undefined",
        ResourceState::Common => "Common",
        ResourceState::RenderTarget => "RenderTarget",
        ResourceState::DepthStencilRead => "DepthStencilRead",
        ResourceState::DepthStencilWrite => "DepthStencilWrite",
        ResourceState::ShaderResource => "ShaderResource",
        ResourceState::UnorderedAccess => "UnorderedAccess",
        ResourceState::CopySource => "CopySource",
        ResourceState::CopyDest => "CopyDest",
        ResourceState::VertexBuffer => "VertexBuffer",
        ResourceState::IndexBuffer => "IndexBuffer",
        ResourceState::IndirectArgument => "IndirectArgument",
        ResourceState::Present => "Present",
        _ => "Other",
    }
}

/// Classify the transition direction of a depth+UAV barrier for diagnostics.
#[must_use]
pub const fn classify_depth_uav_sync_dir(
    before: ResourceState,
    after: ResourceState,
) -> &'static str {
    let before_depth = matches!(
        before,
        ResourceState::DepthStencilWrite | ResourceState::DepthStencilRead
    );
    let after_depth = matches!(
        after,
        ResourceState::DepthStencilWrite | ResourceState::DepthStencilRead
    );
    if before_depth && matches!(after, ResourceState::UnorderedAccess) {
        "depth_to_uav"
    } else if matches!(before, ResourceState::UnorderedAccess) && after_depth {
        "uav_to_depth"
    } else if before_depth && matches!(after, ResourceState::ShaderResource) {
        "depth_to_srv"
    } else if matches!(before, ResourceState::ShaderResource) && after_depth {
        "srv_to_depth"
    } else if matches!(before, ResourceState::UnorderedAccess)
        && matches!(after, ResourceState::ShaderResource)
    {
        "uav_to_srv"
    } else if matches!(before, ResourceState::ShaderResource)
        && matches!(after, ResourceState::UnorderedAccess)
    {
        "srv_to_uav"
    } else if matches!(before, ResourceState::UnorderedAccess)
        && matches!(after, ResourceState::UnorderedAccess)
    {
        "uav_barrier"
    } else if before_depth && after_depth {
        "depth_to_depth"
    } else if matches!(after, ResourceState::CopyDest) {
        "to_copy_dst"
    } else if matches!(after, ResourceState::CopySource) {
        "to_copy_src"
    } else if matches!(before, ResourceState::CopyDest) {
        "from_copy_dst"
    } else if matches!(before, ResourceState::CopySource) {
        "from_copy_src"
    } else {
        "other"
    }
}

/// Structured, pointer- and address-free diagnostic record for texture view creation on
/// typeless/depth-capable resources (slots 18, 19, 21, 70, 71).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthUavViewDiag {
    /// Vtable slot index (18, 19, 21, 70, or 71).
    pub slot: u32,
    /// Static COM method name.
    pub method: &'static str,
    /// Backing resource `DXGI_FORMAT`.
    pub res_dxgi_fmt: DXGI_FORMAT,
    /// Backing resource `D3D12_RESOURCE_FLAGS`.
    pub res_flags: u32,
    /// Backing resource width in texels.
    pub res_width: u64,
    /// Backing resource height in texels.
    pub res_height: u32,
    /// Backing resource depth (3D) or array layer count (1D/2D).
    pub res_depth_or_array: u16,
    /// Backing resource mip level count.
    pub res_mips: u16,
    /// Requested view dimension discriminant.
    pub view_dim: u32,
    /// Requested view `DXGI_FORMAT` (`0` for `UNKNOWN` or null descriptor).
    pub view_dxgi_fmt: DXGI_FORMAT,
    /// Resolved Gantry format name (e.g. `"D16Unorm"`, `"R16Unorm"`, or `"none"`).
    pub resolved_fmt: &'static str,
    /// Base mip level of the view.
    pub base_mip: u32,
    /// Mip level count of the view.
    pub mip_count: u32,
    /// Base array layer of the view.
    pub base_layer: u32,
    /// Array layer count of the view.
    pub layer_count: u32,
    /// Static status token (`"ok"` or exact failure reason).
    pub status: &'static str,
    /// Optional dual depth+UAV backing tag (`"depth"` or `"storage"`).
    pub backing: Option<&'static str>,
}

/// Pure single-line, pointer-free formatter for `depth_uav_view` diagnostics.
///
/// Formats all numeric fields in decimal so emitted lines never contain `0x` prefixes, raw
/// pointers, guest virtual addresses, or descriptor handles.
#[must_use]
pub fn format_depth_uav_view(diag: &DepthUavViewDiag) -> String {
    let mut out = format!(
        "[nyxia-d3d12] depth_uav_view slot={} method={} res_dxgi_fmt={} res_flags={} res_dims={}x{}x{} mips={} view_dim={} view_dxgi_fmt={} resolved_fmt={} base_mip={} mip_count={} base_layer={} layer_count={} status={}",
        diag.slot,
        diag.method,
        diag.res_dxgi_fmt,
        diag.res_flags,
        diag.res_width,
        diag.res_height,
        diag.res_depth_or_array,
        diag.res_mips,
        diag.view_dim,
        diag.view_dxgi_fmt,
        diag.resolved_fmt,
        diag.base_mip,
        diag.mip_count,
        diag.base_layer,
        diag.layer_count,
        diag.status,
    );
    if let Some(backing) = diag.backing {
        let _ = write!(&mut out, " backing={backing}");
    }
    out
}

#[cfg(test)]
thread_local! {
    static CAPTURED_DEPTH_UAV_VIEWS: std::cell::RefCell<Option<Vec<DepthUavViewDiag>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_captured_depth_uav_views<R>(
    f: impl FnOnce() -> R,
) -> (R, Vec<DepthUavViewDiag>) {
    let prev = CAPTURED_DEPTH_UAV_VIEWS.with(|slot| slot.borrow_mut().replace(Vec::new()));
    let result = f();
    let captured = CAPTURED_DEPTH_UAV_VIEWS.with(|slot| {
        let mut guard = slot.borrow_mut();
        let out = guard.take().unwrap_or_default();
        *guard = prev;
        out
    });
    (result, captured)
}

/// Returns `true` when `state` is a depth/stencil resource state.
#[must_use]
pub const fn is_depth_resource_state(state: ResourceState) -> bool {
    matches!(
        state,
        ResourceState::DepthStencilRead | ResourceState::DepthStencilWrite
    )
}

/// Returns `true` when a `ResourceBarrier` transition should emit `depth_uav_sync` diagnostics:
/// either a depth+UAV resource (any transition) or a depth/typeless/`ALLOW_DEPTH_STENCIL` resource
/// transitioning into or out of a depth/stencil state.
#[must_use]
pub const fn should_trace_depth_uav_transition(
    res_dxgi_fmt: DXGI_FORMAT,
    res_flags: u32,
    before: ResourceState,
    after: ResourceState,
) -> bool {
    is_depth_uav_sync_target(res_dxgi_fmt, res_flags)
        || (is_depth_or_typeless_texture(res_dxgi_fmt, res_flags)
            && (is_depth_resource_state(before) || is_depth_resource_state(after)))
}

/// Pure budget gate keeping `status == "ok"` and failed (`status != "ok"`) `depth_uav_view` lines
/// on independent saturating 256-entry caps.
fn take_depth_uav_view_budget(
    status: &str,
    ok_counter: &AtomicU32,
    err_counter: &AtomicU32,
) -> bool {
    if status == "ok" {
        take_saturating_trace_budget(ok_counter, DEPTH_UAV_VIEW_TRACE_CAP)
    } else {
        take_saturating_trace_budget(err_counter, DEPTH_UAV_VIEW_ERROR_TRACE_CAP)
    }
}

/// Emit one bounded, pointer-free `depth_uav_view` trace line when `NYXIA_TRACE_D3D12` is set.
///
/// Uses independent saturating budgets for `status == "ok"` ([`DEPTH_UAV_VIEW_TRACE_CAP`]) and
/// failures ([`DEPTH_UAV_VIEW_ERROR_TRACE_CAP`]) so early successful views cannot silence later
/// failures. When disabled, returns immediately with zero allocations and zero atomic writes.
pub fn trace_depth_uav_view(diag: &DepthUavViewDiag) {
    #[cfg(test)]
    CAPTURED_DEPTH_UAV_VIEWS.with(|slot| {
        if let Some(buf) = slot.borrow_mut().as_mut() {
            buf.push(*diag);
        }
    });
    if !d3d12_trace_enabled() {
        return;
    }
    static OK_EMITTED: AtomicU32 = AtomicU32::new(0);
    static ERR_EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_depth_uav_view_budget(diag.status, &OK_EMITTED, &ERR_EMITTED) {
        return;
    }
    eprintln!("{}", format_depth_uav_view(diag));
}

/// Structured, pointer- and address-free diagnostic record for barriers, clears, and copies
/// targeting depth+UAV resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthUavSyncDiag {
    /// Static operation name.
    pub op: &'static str,
    /// Target resource `DXGI_FORMAT`.
    pub res_dxgi_fmt: DXGI_FORMAT,
    /// Target resource `D3D12_RESOURCE_FLAGS`.
    pub res_flags: u32,
    /// Target subresource index (`u32::MAX` formats as `all`).
    pub subresource: u32,
    /// Static state label before the operation.
    pub before: &'static str,
    /// Static state label after the operation.
    pub after: &'static str,
    /// Raw D3D12 state/flags bitfield before the operation (decimal, no `0x`).
    pub before_raw: u32,
    /// Raw D3D12 state bitfield after the operation (decimal, no `0x`).
    pub after_raw: u32,
    /// Static transition/sync direction token.
    pub sync_dir: &'static str,
}

/// Pure single-line, pointer-free formatter for `depth_uav_sync` diagnostics.
///
/// Formats all numeric fields in decimal so emitted lines never contain `0x` prefixes, raw
/// pointers, guest virtual addresses, or descriptor handles.
#[must_use]
pub fn format_depth_uav_sync_op(diag: &DepthUavSyncDiag) -> String {
    let mut out = format!(
        "[nyxia-d3d12] depth_uav_sync op={} res_dxgi_fmt={} res_flags={}",
        diag.op, diag.res_dxgi_fmt, diag.res_flags
    );
    if diag.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
        out.push_str(" subresource=all");
    } else {
        let _ = write!(&mut out, " subresource={}", diag.subresource);
    }
    let _ = write!(
        &mut out,
        " before={} after={} before_raw={} after_raw={} sync_dir={}",
        diag.before, diag.after, diag.before_raw, diag.after_raw, diag.sync_dir
    );
    out
}

#[cfg(test)]
thread_local! {
    static CAPTURED_DEPTH_UAV_SYNC_OPS: std::cell::RefCell<Option<Vec<DepthUavSyncDiag>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_captured_depth_uav_sync_ops<R>(
    f: impl FnOnce() -> R,
) -> (R, Vec<DepthUavSyncDiag>) {
    let prev = CAPTURED_DEPTH_UAV_SYNC_OPS.with(|slot| slot.borrow_mut().replace(Vec::new()));
    let result = f();
    let captured = CAPTURED_DEPTH_UAV_SYNC_OPS.with(|slot| {
        let mut guard = slot.borrow_mut();
        let out = guard.take().unwrap_or_default();
        *guard = prev;
        out
    });
    (result, captured)
}

/// Emit one bounded, pointer-free `depth_uav_sync` trace line when `NYXIA_TRACE_D3D12` is set.
///
/// Uses [`DEPTH_UAV_SYNC_TRACE_CAP`] independently of all existing 64-call caps. When disabled,
/// returns immediately with zero allocations and zero atomic writes.
pub fn trace_depth_uav_sync_op(diag: &DepthUavSyncDiag) {
    #[cfg(test)]
    CAPTURED_DEPTH_UAV_SYNC_OPS.with(|slot| {
        if let Some(buf) = slot.borrow_mut().as_mut() {
            buf.push(*diag);
        }
    });
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, DEPTH_UAV_SYNC_TRACE_CAP) {
        return;
    }
    eprintln!("{}", format_depth_uav_sync_op(diag));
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
        crate::shader::ShaderBridgeError::Gfx10Spv(_) => {
            // Static string only: avoids leaking dynamic internal IR/register/offset text.
            (PsoFailureCategory::Gfx10SpvError, "gfx10_spv_error")
        }
    }
}

/// Classify a [`gantry_host_api::GpuError`] from pipeline creation into a privacy-safe static label.
#[must_use]
pub fn classify_host_pipeline_error(err: &gantry_host_api::GpuError) -> &'static str {
    match err {
        gantry_host_api::GpuError::Unsupported(msg) => *msg,
        gantry_host_api::GpuError::InvalidArgument(msg) => *msg,
        gantry_host_api::GpuError::OutOfMemory => "out_of_memory",
        gantry_host_api::GpuError::DeviceLost => "device_lost",
        gantry_host_api::GpuError::OutOfRange => "out_of_range",
        _ => "host_pipeline_error",
    }
}

/// Thread-safe atomic counters for the 15 GPU execution milestones.
///
/// Always active (independent of `NYXIA_TRACE_D3D12`) so `--probe-summary-json` reports accurate
/// counts without requiring trace stderr output.
#[derive(Debug, Default)]
pub struct GpuExecutionMilestones {
    pub successful_compute_psos: AtomicU64,
    pub successful_graphics_psos: AtomicU64,
    pub compute_dispatches: AtomicU64,
    pub draw_calls: AtomicU64,
    pub command_list_submissions: AtomicU64,
    /// Host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returning `Ok(())`).
    ///
    /// Note: `HostGpu::submit` is asynchronous, so this counts submissions accepted by the host
    /// queue rather than fence-retired GPU executions (`wait_fence` lives in `fence.rs` and
    /// `dxgi.rs` `StagingReadback`). Fence signal/wait submits and staging-readback submits are
    /// deliberately excluded so `completed_gpu_submissions <= command_list_submissions` holds.
    pub completed_gpu_submissions: AtomicU64,
    pub presented_frames: AtomicU64,
    pub draw_calls_attempted: AtomicU64,
    pub draw_calls_rejected: AtomicU64,
    pub compute_dispatches_attempted: AtomicU64,
    pub compute_dispatches_rejected: AtomicU64,
    pub execute_indirect_calls: AtomicU64,
    pub render_target_clears: AtomicU64,
    pub cmdlist_close_errors: AtomicU64,
    pub cmdlist_reset_errors: AtomicU64,
}

/// Plain-data snapshot of [`GpuExecutionMilestones`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuExecutionMilestonesSnapshot {
    pub successful_compute_psos: u64,
    pub successful_graphics_psos: u64,
    pub compute_dispatches: u64,
    pub draw_calls: u64,
    pub command_list_submissions: u64,
    /// Host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returned `Ok(())`),
    /// not fence-retired GPU executions; excludes fence signal/wait and staging-readback submits
    /// so `completed_gpu_submissions <= command_list_submissions` holds.
    pub completed_gpu_submissions: u64,
    pub presented_frames: u64,
    pub draw_calls_attempted: u64,
    pub draw_calls_rejected: u64,
    pub compute_dispatches_attempted: u64,
    pub compute_dispatches_rejected: u64,
    pub execute_indirect_calls: u64,
    pub render_target_clears: u64,
    pub cmdlist_close_errors: u64,
    pub cmdlist_reset_errors: u64,
}

impl GpuExecutionMilestonesSnapshot {
    /// Total successful PSOs across compute and graphics stages.
    #[must_use]
    pub const fn total_successful_psos(self) -> u64 {
        self.successful_compute_psos
            .saturating_add(self.successful_graphics_psos)
    }

    /// Component-wise saturating difference (`self - baseline`).
    ///
    /// Enables concurrent tests and probes to measure deltas without mutating global state.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            successful_compute_psos: self
                .successful_compute_psos
                .saturating_sub(baseline.successful_compute_psos),
            successful_graphics_psos: self
                .successful_graphics_psos
                .saturating_sub(baseline.successful_graphics_psos),
            compute_dispatches: self
                .compute_dispatches
                .saturating_sub(baseline.compute_dispatches),
            draw_calls: self.draw_calls.saturating_sub(baseline.draw_calls),
            command_list_submissions: self
                .command_list_submissions
                .saturating_sub(baseline.command_list_submissions),
            completed_gpu_submissions: self
                .completed_gpu_submissions
                .saturating_sub(baseline.completed_gpu_submissions),
            presented_frames: self
                .presented_frames
                .saturating_sub(baseline.presented_frames),
            draw_calls_attempted: self
                .draw_calls_attempted
                .saturating_sub(baseline.draw_calls_attempted),
            draw_calls_rejected: self
                .draw_calls_rejected
                .saturating_sub(baseline.draw_calls_rejected),
            compute_dispatches_attempted: self
                .compute_dispatches_attempted
                .saturating_sub(baseline.compute_dispatches_attempted),
            compute_dispatches_rejected: self
                .compute_dispatches_rejected
                .saturating_sub(baseline.compute_dispatches_rejected),
            execute_indirect_calls: self
                .execute_indirect_calls
                .saturating_sub(baseline.execute_indirect_calls),
            render_target_clears: self
                .render_target_clears
                .saturating_sub(baseline.render_target_clears),
            cmdlist_close_errors: self
                .cmdlist_close_errors
                .saturating_sub(baseline.cmdlist_close_errors),
            cmdlist_reset_errors: self
                .cmdlist_reset_errors
                .saturating_sub(baseline.cmdlist_reset_errors),
        }
    }
}

impl GpuExecutionMilestones {
    /// Construct a zero-initialized milestone counter set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            successful_compute_psos: AtomicU64::new(0),
            successful_graphics_psos: AtomicU64::new(0),
            compute_dispatches: AtomicU64::new(0),
            draw_calls: AtomicU64::new(0),
            command_list_submissions: AtomicU64::new(0),
            completed_gpu_submissions: AtomicU64::new(0),
            presented_frames: AtomicU64::new(0),
            draw_calls_attempted: AtomicU64::new(0),
            draw_calls_rejected: AtomicU64::new(0),
            compute_dispatches_attempted: AtomicU64::new(0),
            compute_dispatches_rejected: AtomicU64::new(0),
            execute_indirect_calls: AtomicU64::new(0),
            render_target_clears: AtomicU64::new(0),
            cmdlist_close_errors: AtomicU64::new(0),
            cmdlist_reset_errors: AtomicU64::new(0),
        }
    }

    /// Capture a plain-data snapshot of all 15 counters.
    #[must_use]
    pub fn snapshot(&self) -> GpuExecutionMilestonesSnapshot {
        GpuExecutionMilestonesSnapshot {
            successful_compute_psos: self.successful_compute_psos.load(Ordering::Acquire),
            successful_graphics_psos: self.successful_graphics_psos.load(Ordering::Acquire),
            compute_dispatches: self.compute_dispatches.load(Ordering::Acquire),
            draw_calls: self.draw_calls.load(Ordering::Acquire),
            command_list_submissions: self.command_list_submissions.load(Ordering::Acquire),
            completed_gpu_submissions: self.completed_gpu_submissions.load(Ordering::Acquire),
            presented_frames: self.presented_frames.load(Ordering::Acquire),
            draw_calls_attempted: self.draw_calls_attempted.load(Ordering::Acquire),
            draw_calls_rejected: self.draw_calls_rejected.load(Ordering::Acquire),
            compute_dispatches_attempted: self.compute_dispatches_attempted.load(Ordering::Acquire),
            compute_dispatches_rejected: self.compute_dispatches_rejected.load(Ordering::Acquire),
            execute_indirect_calls: self.execute_indirect_calls.load(Ordering::Acquire),
            render_target_clears: self.render_target_clears.load(Ordering::Acquire),
            cmdlist_close_errors: self.cmdlist_close_errors.load(Ordering::Acquire),
            cmdlist_reset_errors: self.cmdlist_reset_errors.load(Ordering::Acquire),
        }
    }

    /// Reset all 15 counters to zero.
    pub fn reset(&self) {
        self.successful_compute_psos.store(0, Ordering::Release);
        self.successful_graphics_psos.store(0, Ordering::Release);
        self.compute_dispatches.store(0, Ordering::Release);
        self.draw_calls.store(0, Ordering::Release);
        self.command_list_submissions.store(0, Ordering::Release);
        self.completed_gpu_submissions.store(0, Ordering::Release);
        self.presented_frames.store(0, Ordering::Release);
        self.draw_calls_attempted.store(0, Ordering::Release);
        self.draw_calls_rejected.store(0, Ordering::Release);
        self.compute_dispatches_attempted
            .store(0, Ordering::Release);
        self.compute_dispatches_rejected.store(0, Ordering::Release);
        self.execute_indirect_calls.store(0, Ordering::Release);
        self.render_target_clears.store(0, Ordering::Release);
        self.cmdlist_close_errors.store(0, Ordering::Release);
        self.cmdlist_reset_errors.store(0, Ordering::Release);
    }
}

static GPU_MILESTONES: GpuExecutionMilestones = GpuExecutionMilestones::new();

/// Access the process-global [`GpuExecutionMilestones`] counters.
#[must_use]
pub fn gpu_execution_milestones() -> &'static GpuExecutionMilestones {
    &GPU_MILESTONES
}

/// Snapshot the process-global [`GpuExecutionMilestones`] counters.
#[must_use]
pub fn snapshot_gpu_execution_milestones() -> GpuExecutionMilestonesSnapshot {
    GPU_MILESTONES.snapshot()
}

/// Reset the process-global [`GpuExecutionMilestones`] counters to zero.
pub fn reset_gpu_execution_milestones() {
    GPU_MILESTONES.reset();
}

/// Increment `successful_compute_psos` and return the combined cumulative successful PSO count.
pub fn record_successful_compute_pso() -> u64 {
    let prev = GPU_MILESTONES
        .successful_compute_psos
        .fetch_add(1, Ordering::AcqRel);
    let gfx = GPU_MILESTONES
        .successful_graphics_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(gfx)
}

/// Increment `successful_graphics_psos` and return the combined cumulative successful PSO count.
pub fn record_successful_graphics_pso() -> u64 {
    let prev = GPU_MILESTONES
        .successful_graphics_psos
        .fetch_add(1, Ordering::AcqRel);
    let comp = GPU_MILESTONES
        .successful_compute_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(comp)
}

/// Increment `compute_dispatches`.
pub fn record_compute_dispatch() {
    GPU_MILESTONES
        .compute_dispatches
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches` and return the 1-based ordinal for this accepted dispatch.
pub(crate) fn record_compute_dispatch_with_ordinal() -> u64 {
    GPU_MILESTONES
        .compute_dispatches
        .fetch_add(1, Ordering::Relaxed)
        + 1
}

/// Increment `draw_calls`.
pub fn record_draw_call() {
    GPU_MILESTONES.draw_calls.fetch_add(1, Ordering::Relaxed);
}

/// Increment `draw_calls` and return the 1-based ordinal for this accepted draw.
pub(crate) fn record_draw_call_with_ordinal() -> u64 {
    GPU_MILESTONES.draw_calls.fetch_add(1, Ordering::Relaxed) + 1
}

/// Increment `command_list_submissions`.
pub fn record_command_list_submission() {
    GPU_MILESTONES
        .command_list_submissions
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `completed_gpu_submissions`.
///
/// Tracks host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returning `Ok(())`),
/// not fence-retired GPU executions. Fence signal/wait submits and staging-readback submits are
/// deliberately excluded so `completed_gpu_submissions <= command_list_submissions` holds.
pub fn record_completed_gpu_submission() {
    GPU_MILESTONES
        .completed_gpu_submissions
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `presented_frames`.
pub fn record_presented_frame() {
    GPU_MILESTONES
        .presented_frames
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `draw_calls_attempted`.
pub fn record_draw_call_attempted() {
    GPU_MILESTONES
        .draw_calls_attempted
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `draw_calls_rejected`.
pub fn record_draw_call_rejected() {
    GPU_MILESTONES
        .draw_calls_rejected
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches_attempted`.
pub fn record_compute_dispatch_attempted() {
    GPU_MILESTONES
        .compute_dispatches_attempted
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches_rejected`.
pub fn record_compute_dispatch_rejected() {
    GPU_MILESTONES
        .compute_dispatches_rejected
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `execute_indirect_calls`.
pub fn record_execute_indirect_call() {
    GPU_MILESTONES
        .execute_indirect_calls
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `render_target_clears`.
pub fn record_render_target_clear() {
    GPU_MILESTONES
        .render_target_clears
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `cmdlist_close_errors`.
pub fn record_cmdlist_close_error() {
    GPU_MILESTONES
        .cmdlist_close_errors
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `cmdlist_reset_errors`.
pub fn record_cmdlist_reset_error() {
    GPU_MILESTONES
        .cmdlist_reset_errors
        .fetch_add(1, Ordering::Relaxed);
}

/// Process-global always-on relaxed-atomic telemetry for mapped `Upload` buffer flushes.
#[derive(Debug, Default)]
pub struct UploadFlushStats {
    /// Total upload flush calls (`submit_flush_calls + unmap_flush_calls`).
    pub upload_flush_calls: AtomicU64,
    /// Upload flush batch calls triggered by `ExecuteCommandLists`.
    pub submit_flush_calls: AtomicU64,
    /// Upload flush calls triggered by `ID3D12Resource::Unmap`.
    pub unmap_flush_calls: AtomicU64,
    /// Total individual buffer host writes performed.
    pub upload_flush_buffers: AtomicU64,
    /// Total bytes written to host upload buffers (`shadow_bytes + guest_va_sync_bytes`).
    pub upload_flush_bytes: AtomicU64,
    /// Bytes flushed from shadow-buffered `Upload` resources.
    pub shadow_bytes: AtomicU64,
    /// Bytes flushed from `GuestVaSync` UMA upload resources.
    pub guest_va_sync_bytes: AtomicU64,
    /// Cumulative wall microseconds spent flushing upload buffers.
    pub upload_flush_us: AtomicU64,
    /// Peak bytes flushed in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_bytes: AtomicU64,
    /// Peak buffers flushed in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_buffers: AtomicU64,
    /// Peak wall microseconds spent flushing in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_us: AtomicU64,
    /// Upload buffers skipped because zero dirty bytes were pending.
    pub upload_flush_skipped_clean: AtomicU64,
}

/// Plain-data snapshot of [`UploadFlushStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadFlushSnapshot {
    pub upload_flush_calls: u64,
    pub submit_flush_calls: u64,
    pub unmap_flush_calls: u64,
    pub upload_flush_buffers: u64,
    pub upload_flush_bytes: u64,
    pub shadow_bytes: u64,
    pub guest_va_sync_bytes: u64,
    pub upload_flush_us: u64,
    pub max_submission_flush_bytes: u64,
    pub max_submission_flush_buffers: u64,
    pub max_submission_flush_us: u64,
    pub upload_flush_skipped_clean: u64,
}

impl UploadFlushSnapshot {
    /// Component-wise delta against `baseline`.
    ///
    /// Cumulative counters use saturating subtraction. Peak (`max_submission_*`) fields report
    /// the observed peak when it strictly exceeded `baseline`, or `0` otherwise.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            upload_flush_calls: self
                .upload_flush_calls
                .saturating_sub(baseline.upload_flush_calls),
            submit_flush_calls: self
                .submit_flush_calls
                .saturating_sub(baseline.submit_flush_calls),
            unmap_flush_calls: self
                .unmap_flush_calls
                .saturating_sub(baseline.unmap_flush_calls),
            upload_flush_buffers: self
                .upload_flush_buffers
                .saturating_sub(baseline.upload_flush_buffers),
            upload_flush_bytes: self
                .upload_flush_bytes
                .saturating_sub(baseline.upload_flush_bytes),
            shadow_bytes: self.shadow_bytes.saturating_sub(baseline.shadow_bytes),
            guest_va_sync_bytes: self
                .guest_va_sync_bytes
                .saturating_sub(baseline.guest_va_sync_bytes),
            upload_flush_us: self
                .upload_flush_us
                .saturating_sub(baseline.upload_flush_us),
            max_submission_flush_bytes: if self.max_submission_flush_bytes
                > baseline.max_submission_flush_bytes
            {
                self.max_submission_flush_bytes
            } else {
                0
            },
            max_submission_flush_buffers: if self.max_submission_flush_buffers
                > baseline.max_submission_flush_buffers
            {
                self.max_submission_flush_buffers
            } else {
                0
            },
            max_submission_flush_us: if self.max_submission_flush_us
                > baseline.max_submission_flush_us
            {
                self.max_submission_flush_us
            } else {
                0
            },
            upload_flush_skipped_clean: self
                .upload_flush_skipped_clean
                .saturating_sub(baseline.upload_flush_skipped_clean),
        }
    }
}

impl UploadFlushStats {
    /// Construct a zero-initialized upload flush counter set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            upload_flush_calls: AtomicU64::new(0),
            submit_flush_calls: AtomicU64::new(0),
            unmap_flush_calls: AtomicU64::new(0),
            upload_flush_buffers: AtomicU64::new(0),
            upload_flush_bytes: AtomicU64::new(0),
            shadow_bytes: AtomicU64::new(0),
            guest_va_sync_bytes: AtomicU64::new(0),
            upload_flush_us: AtomicU64::new(0),
            max_submission_flush_bytes: AtomicU64::new(0),
            max_submission_flush_buffers: AtomicU64::new(0),
            max_submission_flush_us: AtomicU64::new(0),
            upload_flush_skipped_clean: AtomicU64::new(0),
        }
    }

    /// Capture a plain-data snapshot of all upload flush counters.
    #[must_use]
    pub fn snapshot(&self) -> UploadFlushSnapshot {
        UploadFlushSnapshot {
            upload_flush_calls: self.upload_flush_calls.load(Ordering::Relaxed),
            submit_flush_calls: self.submit_flush_calls.load(Ordering::Relaxed),
            unmap_flush_calls: self.unmap_flush_calls.load(Ordering::Relaxed),
            upload_flush_buffers: self.upload_flush_buffers.load(Ordering::Relaxed),
            upload_flush_bytes: self.upload_flush_bytes.load(Ordering::Relaxed),
            shadow_bytes: self.shadow_bytes.load(Ordering::Relaxed),
            guest_va_sync_bytes: self.guest_va_sync_bytes.load(Ordering::Relaxed),
            upload_flush_us: self.upload_flush_us.load(Ordering::Relaxed),
            max_submission_flush_bytes: self.max_submission_flush_bytes.load(Ordering::Relaxed),
            max_submission_flush_buffers: self.max_submission_flush_buffers.load(Ordering::Relaxed),
            max_submission_flush_us: self.max_submission_flush_us.load(Ordering::Relaxed),
            upload_flush_skipped_clean: self.upload_flush_skipped_clean.load(Ordering::Relaxed),
        }
    }

    /// Reset all upload flush counters to zero.
    pub fn reset(&self) {
        self.upload_flush_calls.store(0, Ordering::Relaxed);
        self.submit_flush_calls.store(0, Ordering::Relaxed);
        self.unmap_flush_calls.store(0, Ordering::Relaxed);
        self.upload_flush_buffers.store(0, Ordering::Relaxed);
        self.upload_flush_bytes.store(0, Ordering::Relaxed);
        self.shadow_bytes.store(0, Ordering::Relaxed);
        self.guest_va_sync_bytes.store(0, Ordering::Relaxed);
        self.upload_flush_us.store(0, Ordering::Relaxed);
        self.max_submission_flush_bytes.store(0, Ordering::Relaxed);
        self.max_submission_flush_buffers
            .store(0, Ordering::Relaxed);
        self.max_submission_flush_us.store(0, Ordering::Relaxed);
        self.upload_flush_skipped_clean.store(0, Ordering::Relaxed);
    }

    /// Record one `ExecuteCommandLists` upload flush batch.
    pub fn record_submit_batch(
        &self,
        buffers: u64,
        shadow_bytes: u64,
        guest_va_sync_bytes: u64,
        elapsed_us: u64,
        skipped_clean: u64,
    ) {
        let total_bytes = shadow_bytes.saturating_add(guest_va_sync_bytes);
        self.upload_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.submit_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.upload_flush_buffers
            .fetch_add(buffers, Ordering::Relaxed);
        self.upload_flush_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        self.shadow_bytes.fetch_add(shadow_bytes, Ordering::Relaxed);
        self.guest_va_sync_bytes
            .fetch_add(guest_va_sync_bytes, Ordering::Relaxed);
        self.upload_flush_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.max_submission_flush_bytes
            .fetch_max(total_bytes, Ordering::Relaxed);
        self.max_submission_flush_buffers
            .fetch_max(buffers, Ordering::Relaxed);
        self.max_submission_flush_us
            .fetch_max(elapsed_us, Ordering::Relaxed);
        if skipped_clean > 0 {
            self.upload_flush_skipped_clean
                .fetch_add(skipped_clean, Ordering::Relaxed);
        }
    }

    /// Record one `ID3D12Resource::Unmap` upload flush operation.
    pub fn record_unmap_flush(
        &self,
        buffers: u64,
        shadow_bytes: u64,
        guest_va_sync_bytes: u64,
        elapsed_us: u64,
        skipped_clean: u64,
    ) {
        let total_bytes = shadow_bytes.saturating_add(guest_va_sync_bytes);
        self.upload_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.unmap_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.upload_flush_buffers
            .fetch_add(buffers, Ordering::Relaxed);
        self.upload_flush_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        self.shadow_bytes.fetch_add(shadow_bytes, Ordering::Relaxed);
        self.guest_va_sync_bytes
            .fetch_add(guest_va_sync_bytes, Ordering::Relaxed);
        self.upload_flush_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
        if skipped_clean > 0 {
            self.upload_flush_skipped_clean
                .fetch_add(skipped_clean, Ordering::Relaxed);
        }
    }
}

static UPLOAD_FLUSH_STATS: UploadFlushStats = UploadFlushStats::new();

/// Access the process-global [`UploadFlushStats`] counters.
#[must_use]
pub fn upload_flush_stats() -> &'static UploadFlushStats {
    &UPLOAD_FLUSH_STATS
}

/// Snapshot the process-global [`UploadFlushStats`] counters.
#[must_use]
pub fn snapshot_upload_flush_stats() -> UploadFlushSnapshot {
    UPLOAD_FLUSH_STATS.snapshot()
}

/// Reset the process-global [`UploadFlushStats`] counters to zero.
pub fn reset_upload_flush_stats() {
    UPLOAD_FLUSH_STATS.reset();
}

/// Format a pointer-free, privacy-safe upload flush diagnostic line.
#[must_use]
pub fn format_upload_flush_trace(
    kind: &str,
    buffers: u64,
    bytes: u64,
    shadow_bytes: u64,
    guest_va_sync_bytes: u64,
    skipped_clean: u64,
    elapsed_us: u64,
) -> String {
    format!(
        "[nyxia-d3d12] upload_flush(kind={kind}, buffers={buffers}, bytes={bytes}, shadow_bytes={shadow_bytes}, guest_va_sync_bytes={guest_va_sync_bytes}, skipped_clean={skipped_clean}, us={elapsed_us})"
    )
}

/// Emit one capped, pointer-free upload flush diagnostic line when `NYXIA_TRACE_D3D12` is set.
pub fn trace_upload_flush(
    kind: &str,
    buffers: u64,
    bytes: u64,
    shadow_bytes: u64,
    guest_va_sync_bytes: u64,
    skipped_clean: u64,
    elapsed_us: u64,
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
        format_upload_flush_trace(
            kind,
            buffers,
            bytes,
            shadow_bytes,
            guest_va_sync_bytes,
            skipped_clean,
            elapsed_us,
        )
    );
}

/// Per-category cap for command-list diagnostic trace lines.
const CMDLIST_TRACE_CAP: u32 = 16;

/// Pure formatter for a rejected draw call trace line.
#[must_use]
pub fn format_cmdlist_draw_rejected_trace(kind: &'static str, reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_draw_rejected kind={kind} reason={reason}")
}

/// Emit one rejected draw call trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_draw_rejected(kind: &'static str, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!("{}", format_cmdlist_draw_rejected_trace(kind, reason));
}

/// Pure formatter for a rejected compute dispatch trace line.
#[must_use]
pub fn format_cmdlist_dispatch_rejected_trace(reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_dispatch_rejected reason={reason}")
}

/// Emit one rejected compute dispatch trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_dispatch_rejected(reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!("{}", format_cmdlist_dispatch_rejected_trace(reason));
}

/// Pure formatter for an `ExecuteIndirect` call trace line.
#[must_use]
pub fn format_cmdlist_execute_indirect_trace(
    max_command_count: u32,
    has_count_buffer: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_execute_indirect max_command_count={max_command_count} has_count_buffer={has_count_buffer}"
    )
}

/// Emit one `ExecuteIndirect` call trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_execute_indirect(max_command_count: u32, has_count_buffer: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_execute_indirect_trace(max_command_count, has_count_buffer)
    );
}

/// Pure formatter for a command-list lifecycle (`Close`/`Reset`) error trace line.
#[must_use]
pub fn format_cmdlist_lifecycle_error_trace(op: &'static str, reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_lifecycle_error op={op} reason={reason}")
}

/// Emit one command-list lifecycle error trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_lifecycle_error(op: &'static str, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= CMDLIST_TRACE_CAP {
        return;
    }
    eprintln!("{}", format_cmdlist_lifecycle_error_trace(op, reason));
}

/// Pure formatter for a render-target lifecycle event trace line.
#[must_use]
pub fn format_cmdlist_rt_event_trace(
    op: &'static str,
    count: u32,
    has_dsv: bool,
    rtv0_tex: Option<gantry_host_api::TextureId>,
) -> String {
    match rtv0_tex {
        Some(id) => format!(
            "[nyxia-d3d12] cmdlist_rt_event op={op} count={count} has_dsv={has_dsv} rtv0_tex={}",
            opaque_texture_id(id)
        ),
        None => format!(
            "[nyxia-d3d12] cmdlist_rt_event op={op} count={count} has_dsv={has_dsv} rtv0_tex=none"
        ),
    }
}

/// Steady-state sample windows for `cmdlist_rt_event` and `cmdlist_clear_rt_color`.
const CMDLIST_RT_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 508), (2000, 2008)];

/// Inclusive end of the final steady-state window in [`CMDLIST_RT_SAMPLE_WINDOWS`].
const CMDLIST_RT_MAX_SAMPLE_ORDINAL: u64 = 2008;

/// Steady-state sample windows for `cmdlist_draw`.
pub(crate) const CMDLIST_DRAW_DIAG_SAMPLE_WINDOWS: &[(u64, u64)] =
    &[(1000, 1016), (5000, 5016), (15000, 15016)];

/// Total `cmdlist_draw` budget across the initial window (64) and steady-state windows (3 * 17).
const MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES: u32 = MAX_CMDLIST_DRAW_DIAG_LINES as u32 + 17 * 3;

/// Process-wide cap on accepted compute dispatch diagnostic trace lines in the initial window.
pub(crate) const MAX_CMDLIST_DISPATCH_DIAG_LINES: usize = 16;

/// Steady-state sample windows for `cmdlist_dispatch`.
pub(crate) const CMDLIST_DISPATCH_DIAG_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 508), (1500, 1508)];

/// Total `cmdlist_dispatch` budget across the initial window (16) and steady-state windows (2 * 9).
const MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES: u32 = MAX_CMDLIST_DISPATCH_DIAG_LINES as u32 + 9 * 2;

/// Process-wide cap on `uma_overlap_fallback` trace lines.
pub(crate) const MAX_UMA_OVERLAP_FALLBACK_TRACE_LINES: u32 = 32;

/// Returns `true` when `ordinal` falls in `[0, initial_cap)` or any inclusive `(start, end)`
/// steady-state sample window.
#[must_use]
pub const fn should_trace_sampled_ordinal(
    ordinal: u64,
    initial_cap: u64,
    windows: &[(u64, u64)],
) -> bool {
    if ordinal < initial_cap {
        return true;
    }
    let mut i = 0;
    while i < windows.len() {
        let (start, end) = windows[i];
        if ordinal >= start && ordinal <= end {
            return true;
        }
        i += 1;
    }
    false
}

/// Claim a monotonically increasing call ordinal up to `max_ordinal` and return whether it falls
/// in `[0, initial_cap)` or any inclusive window in `windows`.
///
/// Stops modifying `counter` once `max_ordinal` is exceeded so steady-state calls perform only a
/// single relaxed load with zero contention or wraparound.
fn take_sampled_trace_ordinal(
    counter: &AtomicU64,
    initial_cap: u64,
    windows: &[(u64, u64)],
    max_ordinal: u64,
) -> bool {
    let mut current = counter.load(Ordering::Relaxed);
    let ordinal = loop {
        if current > max_ordinal {
            return false;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(prev) => break prev,
            Err(actual) => current = actual,
        }
    };
    should_trace_sampled_ordinal(ordinal, initial_cap, windows)
}

/// Emit one render-target lifecycle event trace line for the initial window (`0..16`) and bounded
/// steady-state sample windows (`500..=508`, `2000..=2008`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_rt_event(
    op: &'static str,
    count: u32,
    has_dsv: bool,
    rtv0_tex: Option<gantry_host_api::TextureId>,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    if !take_sampled_trace_ordinal(
        &ORDINAL,
        u64::from(CMDLIST_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS,
        CMDLIST_RT_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_rt_event_trace(op, count, has_dsv, rtv0_tex)
    );
}

/// Initial window cap for sampled `cmdlist_copy` and `cmdlist_barrier_tex` traces.
const CMDLIST_COPY_BARRIER_TRACE_CAP: u64 = 16;

/// Steady-state sample windows for `cmdlist_copy` and `cmdlist_barrier_tex`.
const CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 508)];

/// Inclusive end of [`CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS`].
const CMDLIST_COPY_BARRIER_MAX_SAMPLE_ORDINAL: u64 = 508;

/// Process-wide cap on `cmdlist_set_pso_null` trace lines.
pub(crate) const MAX_CMDLIST_SET_PSO_NULL_TRACE_LINES: u32 = 16;

/// Process-wide cap on unique `pso_host_err_detail` signatures.
pub(crate) const MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS: usize = 64;

/// Process-wide cap on unique `pso_stream_reject` signatures.
pub(crate) const MAX_PSO_STREAM_REJECT_TRACE_SIGS: usize = 64;

/// Process-wide cap on per-stub command-list trace lines (`ExecuteBundle`, `SetPredication`).
pub(crate) const MAX_CMDLIST_STUB_TRACE_LINES: u32 = 8;

/// Insert `key` into `seen` if below `cap` and not already present.
fn try_insert_dedup_key<K: Eq + Hash>(seen: &mut HashSet<K>, key: K, cap: usize) -> bool {
    if seen.len() >= cap || seen.contains(&key) {
        return false;
    }
    seen.insert(key)
}

/// Pure formatter for a privacy-safe `cmdlist_copy` trace line.
#[must_use]
pub(crate) fn format_cmdlist_copy_trace(
    op: &'static str,
    kind: &'static str,
    src_id: u64,
    dst_id: u64,
    width: u64,
    height: u32,
    depth: u32,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_copy op={op} kind={kind} src_id={src_id} dst_id={dst_id} dims={width}x{height}x{depth}"
    )
}

fn emit_cmdlist_copy_trace_with(
    ordinal: &AtomicU64,
    op: &'static str,
    kind: &'static str,
    src_id: u64,
    dst_id: u64,
    width: u64,
    height: u32,
    depth: u32,
    emit: impl FnOnce(String),
) {
    if !take_sampled_trace_ordinal(
        ordinal,
        CMDLIST_COPY_BARRIER_TRACE_CAP,
        CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS,
        CMDLIST_COPY_BARRIER_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    emit(format_cmdlist_copy_trace(
        op, kind, src_id, dst_id, width, height, depth,
    ));
}

/// Emit one sampled `cmdlist_copy` trace line for `0..16` and `500..=508`.
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_copy(
    op: &'static str,
    kind: &'static str,
    src_id: u64,
    dst_id: u64,
    width: u64,
    height: u32,
    depth: u32,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    emit_cmdlist_copy_trace_with(
        &ORDINAL,
        op,
        kind,
        src_id,
        dst_id,
        width,
        height,
        depth,
        |l| {
            eprintln!("{l}");
        },
    );
}

/// Pure formatter for a privacy-safe `cmdlist_set_pso_null` trace line.
#[must_use]
pub(crate) fn format_cmdlist_set_pso_null_trace(is_null: bool) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_set_pso_null reason={}",
        if is_null { "null" } else { "non_live" }
    )
}

fn emit_cmdlist_set_pso_null_with(counter: &AtomicU32, is_null: bool, emit: impl FnOnce(String)) {
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_SET_PSO_NULL_TRACE_LINES) {
        return;
    }
    emit(format_cmdlist_set_pso_null_trace(is_null));
}

/// Emit one `cmdlist_set_pso_null` trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_set_pso_null(is_null: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_set_pso_null_with(&EMITTED, is_null, |l| eprintln!("{l}"));
}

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

fn emit_pso_host_err_detail_with(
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
    out
}

fn emit_pso_stream_reject_with(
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

/// Emit one `pso_stream_reject` trace line, deduplicated up to 64 unique signatures.
///
/// The disabled path returns before formatting, touching locks, or allocating.
pub(crate) fn trace_pso_stream_reject(detail: &PsoStreamRejectDetail) {
    if !d3d12_trace_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<PsoStreamRejectKey>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    emit_pso_stream_reject_with(seen, detail, |l| eprintln!("{l}"));
}

/// Pure formatter for a privacy-safe `cmdlist_stub` trace line.
#[must_use]
pub(crate) fn format_cmdlist_stub_trace(op: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_stub op={op}")
}

fn emit_cmdlist_stub_with(counter: &AtomicU32, op: &'static str, emit: impl FnOnce(String)) {
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_STUB_TRACE_LINES) {
        return;
    }
    emit(format_cmdlist_stub_trace(op));
}

/// Emit one `cmdlist_stub` trace line for `ExecuteBundle` (capped at 8 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_stub_execute_bundle() {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_stub_with(&EMITTED, "ExecuteBundle", |l| eprintln!("{l}"));
}

/// Emit one `cmdlist_stub` trace line for `SetPredication` (capped at 8 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_stub_set_predication() {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_stub_with(&EMITTED, "SetPredication", |l| eprintln!("{l}"));
}

/// Pure formatter for a privacy-safe one-shot `diag_rtv_readback` trace line.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn format_diag_rtv_readback_trace(
    frame: u64,
    tex_id: gantry_host_api::TextureId,
    width: u32,
    height: u32,
    format: gantry_host_api::resource::Format,
    state: ResourceState,
    max_rgb: u8,
    max_alpha: u8,
    nonzero_px: u64,
) -> String {
    format!(
        "[nyxia-d3d12] diag_rtv_readback frame={frame} tex_id={} dims={width}x{height} fmt={format:?} state={} max_rgb={max_rgb} max_alpha={max_alpha} nonzero_px={nonzero_px}",
        opaque_texture_id(tex_id),
        resource_state_name(state)
    )
}

/// Pure formatter for a privacy-safe `cmdlist_barrier_tex` trace line.
#[must_use]
pub(crate) fn format_cmdlist_barrier_tex_trace(
    op: &'static str,
    tex_id: gantry_host_api::TextureId,
    before: ResourceState,
    after: ResourceState,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_barrier_tex op={op} tex_id={} before={} after={}",
        opaque_texture_id(tex_id),
        resource_state_name(before),
        resource_state_name(after)
    )
}

fn emit_cmdlist_barrier_tex_with(
    ordinal: &AtomicU64,
    op: &'static str,
    tex_id: gantry_host_api::TextureId,
    before: ResourceState,
    after: ResourceState,
    emit: impl FnOnce(String),
) {
    if !take_sampled_trace_ordinal(
        ordinal,
        CMDLIST_COPY_BARRIER_TRACE_CAP,
        CMDLIST_COPY_BARRIER_SAMPLE_WINDOWS,
        CMDLIST_COPY_BARRIER_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    emit(format_cmdlist_barrier_tex_trace(op, tex_id, before, after));
}

/// Emit one sampled `cmdlist_barrier_tex` trace line for `0..16` and `500..=508`.
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_barrier_tex(
    op: &'static str,
    tex_id: gantry_host_api::TextureId,
    before: ResourceState,
    after: ResourceState,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    emit_cmdlist_barrier_tex_with(&ORDINAL, op, tex_id, before, after, |l| eprintln!("{l}"));
}

/// Process-wide cap on RTV/DSV view-creation trace lines.
const RTV_DSV_CREATE_TRACE_CAP: u32 = 32;

/// Per-operation cap on `cmdlist_rt_rejected` trace lines.
const CMDLIST_RT_REJECTED_PER_OP_CAP: u32 = 16;

/// Process-wide total cap on `cmdlist_rt_rejected` trace lines across all operations.
const CMDLIST_RT_REJECTED_TOTAL_CAP: u32 = 48;

/// Process-wide cap on `queue_cmdlist_skipped` trace lines.
const QUEUE_CMDLIST_SKIPPED_TRACE_CAP: u32 = 16;

/// Per-operation cap on `cmdlist_bind` trace lines.
const CMDLIST_BIND_TRACE_PER_OP_CAP: u32 = 16;

/// Process-wide total cap on `cmdlist_bind` trace lines across all binding ops.
const CMDLIST_BIND_TRACE_TOTAL_CAP: u32 = 64;

/// Process-wide total cap on `cmdlist_root_flush_err` trace lines.
const CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP: u32 = 16;

/// Process-wide total cap on `cmdlist_clear_rt_color` trace lines.
const CMDLIST_CLEAR_RT_COLOR_TRACE_CAP: u32 = 8;

static CMDLIST_BIND_TOTAL_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Saturating bounded trace-budget claim.
///
/// Stops modifying `counter` once `limit` is reached so it can never wrap.
pub(crate) fn take_saturating_trace_budget(counter: &AtomicU32, limit: u32) -> bool {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        if current >= limit {
            return false;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
}

/// Pure per-op and total budget gate for `cmdlist_rt_rejected` traces.
fn take_cmdlist_rt_rejected_budget(op_counter: &AtomicU32, total_counter: &AtomicU32) -> bool {
    if !take_saturating_trace_budget(op_counter, CMDLIST_RT_REJECTED_PER_OP_CAP) {
        return false;
    }
    take_saturating_trace_budget(total_counter, CMDLIST_RT_REJECTED_TOTAL_CAP)
}

/// Pure formatter for an RTV/DSV view-creation trace line.
///
/// Accepts only static token strings and scalar integers; never formats pointers or paths.
#[must_use]
pub fn format_rtv_dsv_create_trace(
    kind: &'static str,
    status: &'static str,
    tex_fmt: &'static str,
    view_fmt: &'static str,
    dim: u32,
    mip_slice: u32,
) -> String {
    format!(
        "[nyxia-d3d12] create_view kind={kind} status={status} tex_fmt={tex_fmt} view_fmt={view_fmt} dim={dim} mip={mip_slice}"
    )
}

/// Emit one RTV/DSV view-creation trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_rtv_dsv_create(
    kind: &'static str,
    status: &'static str,
    tex_fmt: &'static str,
    view_fmt: &'static str,
    dim: u32,
    mip_slice: u32,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, RTV_DSV_CREATE_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_rtv_dsv_create_trace(kind, status, tex_fmt, view_fmt, dim, mip_slice)
    );
}

/// Pure formatter for a rejected render-target bind/clear trace line.
///
/// Accepts only static token strings and scalar values; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_rt_rejected_trace(
    op: &'static str,
    reason: &'static str,
    count: u32,
    single_range: bool,
    has_dsv_ptr: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_rt_rejected op={op} reason={reason} count={count} single_range={single_range} has_dsv_ptr={has_dsv_ptr}"
    )
}

/// Emit one rejected render-target bind/clear trace line (capped at 16 per op / 48 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_rt_rejected(
    op: &'static str,
    reason: &'static str,
    count: u32,
    single_range: bool,
    has_dsv_ptr: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static OM_EMITTED: AtomicU32 = AtomicU32::new(0);
    static CLEAR_RTV_EMITTED: AtomicU32 = AtomicU32::new(0);
    static CLEAR_DSV_EMITTED: AtomicU32 = AtomicU32::new(0);
    static OTHER_EMITTED: AtomicU32 = AtomicU32::new(0);
    static TOTAL_EMITTED: AtomicU32 = AtomicU32::new(0);
    let op_counter = match op {
        "OMSetRenderTargets" => &OM_EMITTED,
        "ClearRenderTargetView" => &CLEAR_RTV_EMITTED,
        "ClearDepthStencilView" => &CLEAR_DSV_EMITTED,
        _ => &OTHER_EMITTED,
    };
    if !take_cmdlist_rt_rejected_budget(op_counter, &TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_rt_rejected_trace(op, reason, count, single_range, has_dsv_ptr)
    );
}

/// Pure formatter for a skipped command-list submission trace line.
///
/// Accepts only a static reason string and scalar counts; never formats pointers or paths.
#[must_use]
pub fn format_queue_cmdlist_skipped_trace(reason: &'static str, index: u32, count: u32) -> String {
    format!("[nyxia-d3d12] queue_cmdlist_skipped reason={reason} index={index} count={count}")
}

/// Emit one skipped command-list submission trace line (capped at 16 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_queue_cmdlist_skipped(reason: &'static str, index: u32, count: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, QUEUE_CMDLIST_SKIPPED_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_queue_cmdlist_skipped_trace(reason, index, count)
    );
}

/// Pure formatter for a deferred root-flush error trace line.
///
/// Accepts only static phase/op/reason tokens and a scalar parameter index; never formats
/// pointers, guest addresses, or paths.
#[must_use]
pub fn format_cmdlist_root_flush_err_trace(
    phase: &'static str,
    op: &'static str,
    param: u32,
    reason: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_root_flush_err phase={phase} op={op} param={param} reason={reason}"
    )
}

/// Emit one deferred root-flush error trace line (capped at 16 total per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_root_flush_err(
    phase: &'static str,
    op: &'static str,
    param: u32,
    reason: &'static str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_root_flush_err_trace(phase, op, param, reason)
    );
}

/// Pure formatter for a `ClearRenderTargetView` non-zero channel summary trace line.
///
/// Emits only booleans; never formats raw float payloads, pointers, or paths.
#[must_use]
pub fn format_cmdlist_clear_rt_color_trace(rgb_nonzero: bool, alpha_nonzero: bool) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_clear_rt_color rgb_nonzero={rgb_nonzero} alpha_nonzero={alpha_nonzero}"
    )
}

/// Emit one `ClearRenderTargetView` non-zero channel summary trace line for the initial window
/// (`0..8`) and bounded steady-state sample windows (`500..=508`, `2000..=2008`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_clear_rt_color(rgb_nonzero: bool, alpha_nonzero: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static ORDINAL: AtomicU64 = AtomicU64::new(0);
    if !take_sampled_trace_ordinal(
        &ORDINAL,
        u64::from(CMDLIST_CLEAR_RT_COLOR_TRACE_CAP),
        CMDLIST_RT_SAMPLE_WINDOWS,
        CMDLIST_RT_MAX_SAMPLE_ORDINAL,
    ) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_clear_rt_color_trace(rgb_nonzero, alpha_nonzero)
    );
}

/// Returns `true` when `frame_index` is one of the bounded `present_readback` sample frames.
#[must_use]
pub const fn should_trace_present_readback_frame(frame_index: u64) -> bool {
    matches!(frame_index, 0 | 100 | 500 | 1000 | 2000)
}

/// Compute `(max_rgb, max_alpha)` across all complete 4-byte RGBA8 pixels in `rgba8`.
///
/// Trailing incomplete bytes are ignored; exits early once both maxima reach `255`.
#[must_use]
pub fn rgba8_max_channels(rgba8: &[u8]) -> (u8, u8) {
    let mut max_rgb = 0u8;
    let mut max_alpha = 0u8;
    for px in rgba8.chunks_exact(4) {
        let rgb = px[0].max(px[1]).max(px[2]);
        if rgb > max_rgb {
            max_rgb = rgb;
        }
        if px[3] > max_alpha {
            max_alpha = px[3];
        }
        if max_rgb == u8::MAX && max_alpha == u8::MAX {
            break;
        }
    }
    (max_rgb, max_alpha)
}

/// Pack an opaque host [`gantry_host_api::BufferId`] into a privacy-safe `u64` token.
///
/// Combines the generational counter (high 32 bits) and slot index (low 32 bits). Never encodes
/// a guest pointer or virtual address.
#[must_use]
#[inline]
pub(crate) const fn opaque_buffer_id(id: gantry_host_api::BufferId) -> u64 {
    ((id.generation() as u64) << 32) | (id.index() as u64)
}

/// Pack an opaque host [`gantry_host_api::TextureId`] into a privacy-safe `u64` token.
///
/// Combines the generational counter (high 32 bits) and slot index (low 32 bits). Never encodes
/// a guest pointer or virtual address.
#[must_use]
#[inline]
pub(crate) const fn opaque_texture_id(id: gantry_host_api::TextureId) -> u64 {
    ((id.generation() as u64) << 32) | (id.index() as u64)
}

/// Pure formatter for a bounded `present_readback` channel-maxima diagnostic trace line.
#[must_use]
pub fn format_present_readback_sample_trace(
    frame_index: u64,
    width: u32,
    height: u32,
    max_rgb: u8,
    max_alpha: u8,
) -> String {
    format_present_readback_sample_trace_with_meta(
        frame_index,
        width,
        height,
        max_rgb,
        max_alpha,
        None,
        None,
    )
}

/// Pure formatter for a bounded `present_readback` trace line with optional opaque host
/// texture ID and tracked layout/state token.
#[must_use]
pub(crate) fn format_present_readback_sample_trace_with_meta(
    frame_index: u64,
    width: u32,
    height: u32,
    max_rgb: u8,
    max_alpha: u8,
    tex_id: Option<u64>,
    tex_state: Option<&'static str>,
) -> String {
    let mut line = format!(
        "[nyxia-d3d12] present_readback frame={frame_index} dims={width}x{height} max_rgb={max_rgb} max_alpha={max_alpha}"
    );
    if let Some(id) = tex_id {
        let _ = write!(&mut line, " tex_id={id}");
    }
    if let Some(state) = tex_state {
        let _ = write!(&mut line, " state={state}");
    }
    line
}

/// Emit one `present_readback` sample trace line on frames `0`, `100`, `500`, `1000`, and `2000`
/// when `NYXIA_TRACE_D3D12` is active.
///
/// Returns immediately without scanning `rgba8` when tracing is disabled or on non-sampled frames.
pub fn trace_present_readback_sample(frame_index: u64, width: u32, height: u32, rgba8: &[u8]) {
    trace_present_readback_sample_with_meta(frame_index, width, height, rgba8, None, None);
}

/// Emit one `present_readback` sample trace line with optional opaque host texture ID and tracked
/// resource state token on sampled frames when `NYXIA_TRACE_D3D12` is active.
///
/// Returns immediately without scanning `rgba8` or allocating when tracing is disabled or on
/// non-sampled frames.
pub(crate) fn trace_present_readback_sample_with_meta(
    frame_index: u64,
    width: u32,
    height: u32,
    rgba8: &[u8],
    tex_id: Option<u64>,
    tex_state: Option<&'static str>,
) {
    if !d3d12_trace_enabled() || !should_trace_present_readback_frame(frame_index) {
        return;
    }
    let (max_rgb, max_alpha) = rgba8_max_channels(rgba8);
    eprintln!(
        "{}",
        format_present_readback_sample_trace_with_meta(
            frame_index,
            width,
            height,
            max_rgb,
            max_alpha,
            tex_id,
            tex_state,
        )
    );
}

/// Cap on `va_translate_miss` diagnostic lines emitted per process.
const VA_TRANSLATE_MISS_TRACE_CAP: u32 = 32;
/// Shared process-wide emission counter for `va_translate_miss` lines (with or without span).
static VA_TRANSLATE_MISS_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Pure formatter for a guest-VA-to-host-BDA translation miss trace line.
///
/// Emits only static operation and reason tokens; never formats raw addresses, pointers, or paths.
#[must_use]
pub fn format_va_translate_miss_trace(op: &'static str, reason: &'static str) -> String {
    format!("[nyxia-d3d12] va_translate_miss op={op} reason={reason}")
}

/// Pure formatter for a guest-VA-to-host-BDA translation miss trace line with scalar byte span.
///
/// Emits only static operation/reason tokens and scalar byte length; never formats raw addresses,
/// pointers, or paths.
#[must_use]
pub(crate) fn format_va_translate_miss_trace_with_span(
    op: &'static str,
    reason: &'static str,
    span: u64,
) -> String {
    format!("[nyxia-d3d12] va_translate_miss op={op} reason={reason} span={span}")
}

/// Emit one guest-VA-to-host-BDA translation miss trace line (capped at 32 total per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_va_translate_miss(op: &'static str, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(&VA_TRANSLATE_MISS_EMITTED, VA_TRANSLATE_MISS_TRACE_CAP) {
        return;
    }
    eprintln!("{}", format_va_translate_miss_trace(op, reason));
}

/// Emit one guest-VA-to-host-BDA translation miss trace line with scalar byte `span`
/// (sharing the 32-line process-wide cap with [`trace_va_translate_miss`]).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_va_translate_miss_with_span(op: &'static str, reason: &'static str, span: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    if !take_saturating_trace_budget(&VA_TRANSLATE_MISS_EMITTED, VA_TRANSLATE_MISS_TRACE_CAP) {
        return;
    }
    eprintln!(
        "{}",
        format_va_translate_miss_trace_with_span(op, reason, span)
    );
}

/// Process-wide cap on accepted draw diagnostic trace lines (`cmdlist_draw`).
pub(crate) const MAX_CMDLIST_DRAW_DIAG_LINES: usize = 64;

/// Bounded, address-free diagnostic snapshot for an accepted graphics draw call.
///
/// Holds only static tokens, booleans, scalar counts, a 32-bit VB slot bitmask, and optional
/// RTV0 dimensions; never stores guest pointers, raw buffer addresses, or host paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrawDiagInfo {
    /// Draw call kind (`"instanced"` or `"indexed"`).
    pub(crate) kind: &'static str,
    /// 1-based accepted draw ordinal from `GPU_MILESTONES.draw_calls`.
    pub(crate) ordinal: u64,
    /// `vertex_count_per_instance` or `index_count_per_instance`.
    pub(crate) count: u32,
    /// Instance count passed to the draw call.
    pub(crate) instance_count: u32,
    /// `start_vertex_location` or `start_index_location`.
    pub(crate) first: u32,
    /// `0` for instanced draws, `base_vertex_location` for indexed draws.
    pub(crate) base_vertex: i32,
    /// Whether a graphics pipeline state object is bound.
    pub(crate) has_pipeline: bool,
    /// Whether a graphics root signature is bound.
    pub(crate) has_root_sig: bool,
    /// Number of currently bound render target views.
    pub(crate) rtv_count: u8,
    /// Whether a depth-stencil view is currently bound.
    pub(crate) has_dsv: bool,
    /// Bitmask of currently bound vertex buffer slots (bits `0..=31`).
    pub(crate) vb_slot_mask: u32,
    /// Whether an index buffer is currently bound.
    pub(crate) has_ib: bool,
    /// Number of currently bound viewports.
    pub(crate) viewport_count: u8,
    /// Number of currently bound scissor rects.
    pub(crate) scissor_count: u8,
    /// Number of populated graphics root constant parameters.
    pub(crate) root_constants_count: u8,
    /// Number of populated graphics root descriptor parameters.
    pub(crate) root_descriptors_count: u8,
    /// Number of populated graphics root descriptor table parameters.
    pub(crate) root_tables_count: u8,
    /// Dimensions `(width, height)` in texels of RTV slot 0, if bound.
    pub(crate) first_rtv_dims: Option<(u32, u32)>,
    /// Rasterizer face cull mode token (`"none"`, `"front"`, or `"back"`).
    pub(crate) cull: &'static str,
    /// Whether the bound PSO uses counter-clockwise front-face winding.
    pub(crate) front_ccw: bool,
    /// Whether the bound PSO enables depth testing.
    pub(crate) depth_test: bool,
    /// Whether the bound PSO enables stencil testing.
    pub(crate) stencil_test: bool,
    /// Dynamic stencil reference value (defaults to `0` when unset).
    pub(crate) stencil_ref: u32,
    /// Whether render target 0 enables blending on the bound PSO.
    pub(crate) blend0: bool,
    /// Render target 0 color write mask bitmask (4-bit RGBA mask).
    pub(crate) wmask0: u8,
    /// Whether any vertex input element in the bound PSO uses an integer (`Uint*`/`Sint*`) format.
    pub(crate) int_vfmt: bool,
    /// Raw guest `D3D_PRIMITIVE_TOPOLOGY` value last set via `IASetPrimitiveTopology`.
    pub(crate) raw_topo: u32,
    /// First bound viewport `(x, y, width, height)`, if any.
    pub(crate) vp0: Option<(i32, i32, u32, u32)>,
    /// First bound scissor rect `(x, y, width, height)`, if any.
    pub(crate) sc0: Option<(i32, i32, u32, u32)>,
    /// Opaque host texture ID of RTV slot 0 (packed generation/index), if bound.
    pub(crate) rtv0_tex_id: Option<u64>,
}

/// Pure formatter for an accepted draw-call diagnostic trace line.
///
/// Emits only static tokens, booleans, scalar counts, bitmasks, viewport/scissor dimensions, and
/// opaque host IDs; never formats guest pointers, buffer addresses, or host paths.
#[must_use]
pub(crate) fn format_cmdlist_draw_diag(info: &DrawDiagInfo) -> String {
    let mut line = format!(
        "[nyxia-d3d12] cmdlist_draw ordinal={} kind={} count={} instances={} first={} base_vertex={} pso={} root_sig={} rtvs={} dsv={} vbs=0x{:x} ib={} vp={} sc={} roots={{const={},desc={},tbl={}}} cull={} front_ccw={} depth_test={} stencil_test={} stencil_ref={} blend0={} wmask0=0x{:x} int_vfmt={} raw_topo={}",
        info.ordinal,
        info.kind,
        info.count,
        info.instance_count,
        info.first,
        info.base_vertex,
        info.has_pipeline,
        info.has_root_sig,
        info.rtv_count,
        info.has_dsv,
        info.vb_slot_mask,
        info.has_ib,
        info.viewport_count,
        info.scissor_count,
        info.root_constants_count,
        info.root_descriptors_count,
        info.root_tables_count,
        info.cull,
        info.front_ccw,
        info.depth_test,
        info.stencil_test,
        info.stencil_ref,
        info.blend0,
        info.wmask0,
        info.int_vfmt,
        info.raw_topo,
    );
    if let Some((w, h)) = info.first_rtv_dims {
        let _ = write!(&mut line, " rtv0={w}x{h}");
    }
    if let Some((x, y, w, h)) = info.vp0 {
        let _ = write!(&mut line, " vp0={x},{y},{w}x{h}");
    }
    if let Some((x, y, w, h)) = info.sc0 {
        let _ = write!(&mut line, " sc0={x},{y},{w}x{h}");
    }
    if let Some(tex_id) = info.rtv0_tex_id {
        let _ = write!(&mut line, " rtv0_tex={tex_id}");
    }
    line
}

fn emit_cmdlist_draw_diag_with(
    counter: &AtomicU32,
    info: &DrawDiagInfo,
    emit: impl FnOnce(String),
) {
    if !should_trace_sampled_ordinal(
        info.ordinal,
        (MAX_CMDLIST_DRAW_DIAG_LINES + 1) as u64,
        CMDLIST_DRAW_DIAG_SAMPLE_WINDOWS,
    ) {
        return;
    }
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES) {
        return;
    }
    emit(format_cmdlist_draw_diag(info));
}

/// Emit one accepted draw-call diagnostic trace line for the initial window (`ordinal <= 64`)
/// and bounded steady-state sample windows (`1000..=1016`, `5000..=5016`, `15000..=15016`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_draw_diag(info: &DrawDiagInfo) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_draw_diag_with(&EMITTED, info, |line| eprintln!("{line}"));
}

/// Process-wide cap on console topology fallback diagnostic trace lines.
pub(crate) const MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES: u32 = 32;

/// Pure formatter for a privacy-safe `cmdlist_topo_fallback` trace line.
#[must_use]
pub(crate) fn format_cmdlist_topo_fallback_trace(topo: u32, reason: &'static str) -> String {
    format!("[nyxia-d3d12] cmdlist_topo_fallback topo={topo} reason={reason}")
}

fn emit_cmdlist_topo_fallback_with(
    counter: &AtomicU32,
    topo: u32,
    reason: &'static str,
    emit: impl FnOnce(String),
) {
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES) {
        return;
    }
    emit(format_cmdlist_topo_fallback_trace(topo, reason));
}

/// Emit one bounded `cmdlist_topo_fallback` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_topo_fallback(topo: u32, reason: &'static str) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_topo_fallback_with(&EMITTED, topo, reason, |line| eprintln!("{line}"));
}

/// Process-wide cap on Xbox UMA texture dirty-flush trace lines.
pub(crate) const MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES: u32 = 32;

/// Pure formatter for a privacy-safe `xbox_uma_tex_flush` trace line.
#[must_use]
pub(crate) fn format_xbox_uma_tex_flush_trace(
    tex_id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    bytes: u64,
    inline: bool,
) -> String {
    format!(
        "[nyxia-d3d12] xbox_uma_tex_flush tex_id={tex_id} dims={width}x{height} fmt={dxgi_format} bytes={bytes} inline={inline}"
    )
}

fn emit_xbox_uma_tex_flush_with(
    counter: &AtomicU32,
    tex_id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    bytes: u64,
    inline: bool,
    emit: impl FnOnce(String),
) {
    if !take_saturating_trace_budget(counter, MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES) {
        return;
    }
    emit(format_xbox_uma_tex_flush_trace(
        tex_id,
        width,
        height,
        dxgi_format,
        bytes,
        inline,
    ));
}

/// Emit one bounded `xbox_uma_tex_flush` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_xbox_uma_tex_flush(
    tex_id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    bytes: u64,
    inline: bool,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_xbox_uma_tex_flush_with(
        &EMITTED,
        tex_id,
        width,
        height,
        dxgi_format,
        bytes,
        inline,
        |line| eprintln!("{line}"),
    );
}

/// Bounded, address-free diagnostic snapshot for an accepted compute dispatch.
///
/// Holds only scalar dispatch counts, booleans, and root parameter counts; never stores guest
/// pointers, raw buffer addresses, or host paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DispatchDiagInfo {
    /// 1-based accepted dispatch ordinal from `GPU_MILESTONES.compute_dispatches`.
    pub(crate) ordinal: u64,
    /// Thread-group count X.
    pub(crate) x: u32,
    /// Thread-group count Y.
    pub(crate) y: u32,
    /// Thread-group count Z.
    pub(crate) z: u32,
    /// Whether a compute pipeline state object is bound.
    pub(crate) has_pipeline: bool,
    /// Whether a compute root signature is bound.
    pub(crate) has_root_sig: bool,
    /// Number of populated compute root constant parameters.
    pub(crate) root_constants_count: u8,
    /// Number of populated compute root descriptor parameters.
    pub(crate) root_descriptors_count: u8,
    /// Number of populated compute root descriptor table parameters.
    pub(crate) root_tables_count: u8,
}

/// Pure formatter for an accepted compute dispatch diagnostic trace line.
#[must_use]
pub(crate) fn format_cmdlist_dispatch_diag(info: &DispatchDiagInfo) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_dispatch ordinal={} x={} y={} z={} pso={} root_sig={} roots={{const={},desc={},tbl={}}}",
        info.ordinal,
        info.x,
        info.y,
        info.z,
        info.has_pipeline,
        info.has_root_sig,
        info.root_constants_count,
        info.root_descriptors_count,
        info.root_tables_count,
    )
}

fn emit_cmdlist_dispatch_diag_with(
    counter: &AtomicU32,
    info: &DispatchDiagInfo,
    emit: impl FnOnce(String),
) {
    if !should_trace_sampled_ordinal(
        info.ordinal,
        (MAX_CMDLIST_DISPATCH_DIAG_LINES + 1) as u64,
        CMDLIST_DISPATCH_DIAG_SAMPLE_WINDOWS,
    ) {
        return;
    }
    if !take_saturating_trace_budget(counter, MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES) {
        return;
    }
    emit(format_cmdlist_dispatch_diag(info));
}

/// Emit one accepted compute dispatch diagnostic trace line for the initial window
/// (`ordinal <= 16`) and bounded steady-state sample windows (`500..=508`, `1500..=1508`).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_cmdlist_dispatch_diag(info: &DispatchDiagInfo) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    emit_cmdlist_dispatch_diag_with(&EMITTED, info, |line| eprintln!("{line}"));
}

/// Pure formatter for a privacy-safe `uma_overlap_fallback` trace line.
#[must_use]
pub(crate) fn format_uma_overlap_fallback_trace(span: u64) -> String {
    format!("[nyxia-d3d12] uma_overlap_fallback span={span}")
}

/// Emit one privacy-safe `uma_overlap_fallback` trace line (capped at 32 per process).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub(crate) fn trace_uma_overlap_fallback(span: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_saturating_trace_budget(&EMITTED, MAX_UMA_OVERLAP_FALLBACK_TRACE_LINES) {
        return;
    }
    eprintln!("{}", format_uma_overlap_fallback_trace(span));
}

/// Pure per-op and total budget gate for `cmdlist_bind` traces.
fn take_cmdlist_bind_budget(op_counter: &AtomicU32, total_counter: &AtomicU32) -> bool {
    if !take_saturating_trace_budget(op_counter, CMDLIST_BIND_TRACE_PER_OP_CAP) {
        return false;
    }
    take_saturating_trace_budget(total_counter, CMDLIST_BIND_TRACE_TOTAL_CAP)
}

/// Pure formatter for a `SetDescriptorHeaps` binding trace line.
///
/// Accepts only scalar counts; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_set_descriptor_heaps_trace(count: u32, resolved: u32) -> String {
    format!("[nyxia-d3d12] cmdlist_bind op=SetDescriptorHeaps count={count} resolved={resolved}")
}

/// Emit one `SetDescriptorHeaps` binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_set_descriptor_heaps(count: u32, resolved: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_cmdlist_bind_budget(&EMITTED, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_set_descriptor_heaps_trace(count, resolved)
    );
}

/// Pure formatter for a `SetGraphicsRootSignature` / `SetComputeRootSignature` trace line.
///
/// Accepts only a static op token and scalar parameter count; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_set_root_signature_trace(op: &'static str, param_count: u32) -> String {
    format!("[nyxia-d3d12] cmdlist_bind op={op} param_count={param_count}")
}

/// Emit one root-signature binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_set_root_signature(op: &'static str, param_count: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static GFX_EMITTED: AtomicU32 = AtomicU32::new(0);
    static CS_EMITTED: AtomicU32 = AtomicU32::new(0);
    static OTHER_EMITTED: AtomicU32 = AtomicU32::new(0);
    let op_counter = match op {
        "SetGraphicsRootSignature" => &GFX_EMITTED,
        "SetComputeRootSignature" => &CS_EMITTED,
        _ => &OTHER_EMITTED,
    };
    if !take_cmdlist_bind_budget(op_counter, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_set_root_signature_trace(op, param_count)
    );
}

/// Pure formatter for an `IASetVertexBuffers` binding trace line.
///
/// Accepts only scalar counts; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_ia_set_vertex_buffers_trace(
    start_slot: u32,
    num_views: u32,
    resolved: u32,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_bind op=IASetVertexBuffers start_slot={start_slot} num_views={num_views} resolved={resolved}"
    )
}

/// Emit one `IASetVertexBuffers` binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_ia_set_vertex_buffers(start_slot: u32, num_views: u32, resolved: u32) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_cmdlist_bind_budget(&EMITTED, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_ia_set_vertex_buffers_trace(start_slot, num_views, resolved)
    );
}

/// Pure formatter for an `IASetIndexBuffer` binding trace line.
///
/// Accepts only booleans and a DXGI format scalar; never formats pointers or paths.
#[must_use]
pub fn format_cmdlist_ia_set_index_buffer_trace(
    present: bool,
    format: u32,
    resolved: bool,
) -> String {
    format!(
        "[nyxia-d3d12] cmdlist_bind op=IASetIndexBuffer present={present} format={format} resolved={resolved}"
    )
}

/// Emit one `IASetIndexBuffer` binding trace line (capped at 16 per op / 64 total).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_cmdlist_ia_set_index_buffer(present: bool, format: u32, resolved: bool) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if !take_cmdlist_bind_budget(&EMITTED, &CMDLIST_BIND_TOTAL_EMITTED) {
        return;
    }
    eprintln!(
        "{}",
        format_cmdlist_ia_set_index_buffer_trace(present, format, resolved)
    );
}

/// Format one Xbox `CopyDescriptors*` shader-visible source diagnostic line.
#[must_use]
pub fn format_xbox_copy_desc_sv_trace(count: u64) -> String {
    format!("[nyxia-d3d12] xbox_copy_desc_sv count={count}")
}

/// Emit one bounded Xbox `CopyDescriptors*` shader-visible source trace line (capped at 32).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_copy_desc_sv(count: u64) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 32 {
        return;
    }
    eprintln!("{}", format_xbox_copy_desc_sv_trace(count));
}

/// Format one Xbox raw-copied descriptor mirror diagnostic line.
#[must_use]
pub fn format_xbox_desc_mirror_trace(
    heap_id: u32,
    kind: &'static str,
    mirrored: u64,
    cleared: u64,
    source: &'static str,
) -> String {
    format!(
        "[nyxia-d3d12] xbox_desc_mirror heap_id={heap_id} kind={kind} mirrored={mirrored} cleared={cleared} source={source}"
    )
}

/// Emit one bounded Xbox raw-copied descriptor mirror trace line (capped at 32).
///
/// The disabled path returns before formatting, touching atomics, or allocating.
pub fn trace_xbox_desc_mirror(
    heap_id: u32,
    kind: &'static str,
    mirrored: u64,
    cleared: u64,
    source: &'static str,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 32 {
        return;
    }
    eprintln!(
        "{}",
        format_xbox_desc_mirror_trace(heap_id, kind, mirrored, cleared, source)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatters_cover_known_and_unknown_values() {
        assert_eq!(
            format_iid(Some(&IID_ID3D12DEVICE11)),
            "ID3D12Device11 {5405c344-d457-444e-b4dd-2366e45aee39}"
        );
        assert_eq!(format_iid(None), "null");
        assert_eq!(format_iid_bytes(None), "null");
        assert_eq!(
            format_iid_bytes(Some(guid_to_bytes(&IID_ID3D12DEVICE11))),
            "44c3055457d44e44b4dd2366e45aee39"
        );
        let bogus = GUID::new(
            0x0123_4567,
            0x89ab,
            0xcdef,
            [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
        );
        assert_eq!(format_guid(&bogus), "01234567-89ab-cdef-0123-456789abcdef");
        assert_eq!(
            format_iid(Some(&bogus)),
            "unknown {01234567-89ab-cdef-0123-456789abcdef}"
        );
        assert_eq!(iid_name(&bogus), None);

        let bytes = [
            0x44u8, 0xc3, 0x05, 0x54, 0x57, 0xd4, 0x4e, 0x44, 0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a,
            0xee, 0x39,
        ];
        assert_eq!(guid_from_bytes(bytes), IID_ID3D12DEVICE11);
        assert_eq!(guid_to_bytes(&guid_from_bytes(bytes)), bytes);
    }

    #[test]
    fn format_hr_names_known_codes() {
        assert_eq!(format_hr(S_OK), "0x00000000 (S_OK)");
        assert_eq!(format_hr(S_FALSE), "0x00000001 (S_FALSE)");
        assert_eq!(format_hr(E_NOINTERFACE), "0x80004002 (E_NOINTERFACE)");
        assert_eq!(format_hr(E_NOTIMPL), "0x80004001 (E_NOTIMPL)");
        assert_eq!(format_hr(E_INVALIDARG), "0x80070057 (E_INVALIDARG)");
        assert_eq!(format_hr(E_POINTER), "0x80004003 (E_POINTER)");
        assert_eq!(format_hr(E_FAIL), "0x80004005 (E_FAIL)");
        assert_eq!(format_hr(E_OUTOFMEMORY), "0x8007000e (E_OUTOFMEMORY)");
        assert_eq!(format_hr(0x8000_4004_u32 as i32), "0x80004004");
    }

    #[test]
    fn open_existing_heap_trace_formats_geometry_desc_and_missing_paths() {
        use crate::types::{
            D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
            D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
        };

        let this = 0x1000usize as *mut c_void;
        let p_address = 0x2000_0000usize as *const c_void;
        let allocation = GuestVirtualAllocation {
            allocation_base: 0x2000_0000,
            allocation_size: 0x1_0000,
            region_base: 0x2000_0000,
            region_size: 0x2000,
            committed: true,
            protection: 0x04,
        };
        let desc = D3D12_HEAP_DESC {
            size_in_bytes: 0x1_0000,
            properties: D3D12_HEAP_PROPERTIES {
                ty: D3D12_HEAP_TYPE_CUSTOM,
                cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                memory_pool_preference: D3D12_MEMORY_POOL_L0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            },
            alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
            flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
        };

        let line = format_open_existing_heap_trace(
            this,
            p_address,
            Some(IID_ID3D12HEAP),
            Some(allocation),
            Some(desc),
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] OpenExistingHeapFromAddress(this=0x1000, pAddress=0x20000000, riid=ID3D12Heap {6b3b2502-6e51-45b3-90ee-9884265e8df3} bytes=02253b6b516eb34590ee9884265e8df3, allocationBase=0x20000000, allocationSize=0x10000, regionBase=0x20000000, regionSize=0x2000, committed=true, heap={size=0x10000, align=0x10000, type=4, cpuPage=3, pool=1, flags=0x21}) -> hr=0x00000000 (S_OK)"
        );

        let none_line = format_open_existing_heap_trace(
            std::ptr::null_mut(),
            std::ptr::null(),
            None,
            None,
            None,
            E_INVALIDARG,
        );
        assert_eq!(
            none_line,
            "[nyxia-d3d12] OpenExistingHeapFromAddress(this=0x0, pAddress=0x0, riid=null, allocation=none, heap=none) -> hr=0x80070057 (E_INVALIDARG)"
        );
    }

    #[test]
    fn xbox_create_command_queue_trace_formats_parsed_desc_and_missing_paths() {
        use crate::types::D3D12_COMMAND_QUEUE_DESC;

        let this = 0x1000usize as *mut c_void;
        let desc = D3D12_COMMAND_QUEUE_DESC {
            ty: 3,
            priority: 7,
            flags: 0x1,
            node_mask: 0x5,
        };
        let line = format_xbox_create_command_queue_trace(
            this,
            Some(desc),
            Some(IID_ID3D12COMMAND_QUEUE),
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateCommandQueueX(this=0x1000, desc={type=3, priority=7, flags=0x1, node_mask=0x5}, riid=ID3D12CommandQueue {0ec870a6-5d7e-4c22-8cfc-5baae07616ed} bytes=a670c80e7e5d224c8cfc5baae07616ed) -> hr=0x00000000 (S_OK)"
        );

        let none_line =
            format_xbox_create_command_queue_trace(std::ptr::null_mut(), None, None, E_INVALIDARG);
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateCommandQueueX(this=0x0, desc=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
        );
    }

    #[test]
    fn create_shader_cache_session_trace_formats_desc_riid_and_missing_paths() {
        use crate::types::{
            D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED, D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR,
            D3D12_SHADER_CACHE_MODE_MEMORY, D3D12_SHADER_CACHE_SESSION_DESC,
        };

        let this = 0x1000usize as *mut c_void;
        let desc = D3D12_SHADER_CACHE_SESSION_DESC {
            identifier: GUID::new(
                0x0123_4567,
                0x89ab,
                0xcdef,
                [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
            ),
            mode: D3D12_SHADER_CACHE_MODE_MEMORY,
            flags: D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED
                | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR,
            maximum_in_memory_cache_size_bytes: 0x10000,
            maximum_in_memory_cache_entries: 0x80,
            maximum_value_file_size_bytes: 0x100000,
            version: 0x2,
        };
        let line = format_create_shader_cache_session_trace(
            this,
            Some(desc),
            Some(IID_ID3D12SHADER_CACHE_SESSION),
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateShaderCacheSession(this=0x1000, desc={identifier=01234567-89ab-cdef-0123-456789abcdef, mode=0, flags=0x3, maxMemoryBytes=0x10000, maxEntries=0x80, maxValueFileSize=0x100000, version=0x2}, riid=ID3D12ShaderCacheSession {28e2495d-0f64-4ae4-a6ec-129255dc49a8} bytes=5d49e228640fe44aa6ec129255dc49a8) -> hr=0x00000000 (S_OK)"
        );

        let none_line = format_create_shader_cache_session_trace(
            std::ptr::null_mut(),
            None,
            None,
            E_INVALIDARG,
        );
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateShaderCacheSession(this=0x0, desc=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
        );
        assert_eq!(
            iid_name(&IID_ID3D12SHADER_CACHE_SESSION),
            Some("ID3D12ShaderCacheSession")
        );
    }

    #[test]
    fn xbox_create_command_list_trace_formats_type_riid_and_missing_paths() {
        let this = 0x2000usize as *mut c_void;
        let line = format_xbox_create_command_list_trace(
            this,
            Some(2),
            Some(IID_ID3D12GRAPHICS_COMMAND_LIST),
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateCommandListX(this=0x2000, type=2, riid=ID3D12GraphicsCommandList {5b160d0f-ac1b-4185-8ba8-b3ae42a5a455} bytes=0f0d165b1bac85418ba8b3ae42a5a455) -> hr=0x00000000 (S_OK)"
        );
        let none_line =
            format_xbox_create_command_list_trace(std::ptr::null_mut(), None, None, E_INVALIDARG);
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateCommandListX(this=0x0, type=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)"
        );
        assert_eq!(
            iid_name(&IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST),
            Some("ID3D12GraphicsCommandListX")
        );
    }

    #[test]
    fn iid_names_cover_device_family() {
        let cases = [
            (IID_IUNKNOWN, "IUnknown"),
            (IID_ID3D12OBJECT, "ID3D12Object"),
            (IID_ID3D12DEVICE, "ID3D12Device"),
            (IID_ID3D12DEVICE1, "ID3D12Device1"),
            (IID_ID3D12DEVICE2, "ID3D12Device2"),
            (IID_ID3D12DEVICE3, "ID3D12Device3"),
            (IID_ID3D12DEVICE4, "ID3D12Device4"),
            (IID_ID3D12DEVICE5, "ID3D12Device5"),
            (IID_ID3D12DEVICE6, "ID3D12Device6"),
            (IID_ID3D12DEVICE7, "ID3D12Device7"),
            (IID_ID3D12DEVICE8, "ID3D12Device8"),
            (IID_ID3D12DEVICE9, "ID3D12Device9"),
            (IID_ID3D12DEVICE10, "ID3D12Device10"),
            (IID_ID3D12DEVICE11, "ID3D12Device11"),
        ];
        for (iid, name) in cases {
            assert_eq!(iid_name(&iid), Some(name));
        }
    }

    #[test]
    fn create_reserved_resource2_trace_formats_all_field_categories() {
        use crate::types::{
            D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        let this = 0x1000usize as *mut c_void;
        let desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 256,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let line = format_create_reserved_resource2_trace(
            this,
            Some(desc),
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            true,
            false,
            0,
            Some(IID_ID3D12RESOURCE),
            false,
            "sparse",
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateReservedResource2(this=0x1000, desc={dimension=3, width=256, height=128, depthOrArraySize=1, mipLevels=1, format=28, layout=2, flags=0x1}, layout=2, clear=present, protected=null, castableFormats=0, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad} bytes=be4264692ea75940bc795b5c98040fad, probe=false, backing=sparse) -> hr=0x00000000 (S_OK)"
        );

        let none_line = format_create_reserved_resource2_trace(
            std::ptr::null_mut(),
            None,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            false,
            true,
            3,
            None,
            true,
            "none",
            E_NOTIMPL,
        );
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateReservedResource2(this=0x0, desc=none, layout=4294967295, clear=null, protected=present, castableFormats=3, riid=null, probe=true, backing=none) -> hr=0x80004001 (E_NOTIMPL)"
        );

        let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
        let unknown_line = format_create_reserved_resource2_trace(
            this,
            None,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            false,
            false,
            0,
            Some(bogus),
            false,
            "dense-fallback",
            E_INVALIDARG,
        );
        assert_eq!(
            unknown_line,
            "[nyxia-d3d12] CreateReservedResource2(this=0x1000, desc=none, layout=4294967295, clear=null, protected=null, castableFormats=0, riid=unknown {01234567-89ab-cdef-0102-030405060708} bytes=67452301ab89efcd0102030405060708, probe=false, backing=dense-fallback) -> hr=0x80070057 (E_INVALIDARG)"
        );

        for (backing, hr, hr_text) in [
            ("sparse", E_OUTOFMEMORY, "0x8007000e (E_OUTOFMEMORY)"),
            ("none", E_NOINTERFACE, "0x80004002 (E_NOINTERFACE)"),
            ("dense-fallback", E_FAIL, "0x80004005 (E_FAIL)"),
        ] {
            let line = format_create_reserved_resource2_trace(
                this,
                None,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                false,
                false,
                0,
                None,
                false,
                backing,
                hr,
            );
            assert!(line.contains(&format!("backing={backing})")));
            assert!(line.ends_with(&format!("-> hr={hr_text}")));
        }
    }

    #[test]
    fn create_sampler2_trace_formats_all_statuses_and_missing_desc() {
        use crate::types::{
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_SAMPLER_BORDER_COLOR, D3D12_SAMPLER_DESC2,
        };

        let this = 0x1000usize as *mut c_void;
        let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1_0000_0020 };
        let desc = D3D12_SAMPLER_DESC2 {
            border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats([0.0, 0.0, 0.0, 0.0]),
            ..D3D12_SAMPLER_DESC2::default()
        };
        let line = format_create_sampler2_trace(this, Some(desc), dest, "written");
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateSampler2(this=0x1000, desc={filter=0x15, u=1, v=1, w=1, biasBits=0x0, maxAniso=1, compare=8, borderBits=[0x0,0x0,0x0,0x0], minLodBits=0x0, maxLodBits=0x7f7fffff, flags=0x0}, dest=0x100000020, status=written)"
        );

        let none_line =
            format_create_sampler2_trace(std::ptr::null_mut(), None, dest, "skipped-null-desc");
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateSampler2(this=0x0, desc=none, dest=0x100000020, status=skipped-null-desc)"
        );

        for status in [
            "written",
            "skipped-invalid-device",
            "skipped-invalid-handle",
            "skipped-null-desc",
            "skipped-unsupported-desc",
            "skipped-unsupported-feature",
            "skipped-invalid",
            "skipped-unsupported",
            "skipped-out-of-range",
            "skipped-host-error",
        ] {
            let line = format_create_sampler2_trace(this, None, dest, status);
            assert!(line.ends_with(&format!("status={status})")));
        }
    }

    #[test]
    fn xbox_frame_pacing_trace_formats_synthetic_values() {
        let this = 0x1000usize as *mut c_void;
        assert_eq!(
            format_xbox_set_frame_interval_x_trace(this, false, 16667, 2, 0, S_OK),
            "[nyxia-d3d12] SetFrameIntervalX(this=0x1000, output=null, periodUs=16667, maxFrameLatency=2, flags=0x0) -> hr=0x00000000 (S_OK)"
        );
        assert_eq!(
            format_xbox_set_frame_interval_x_trace(
                std::ptr::null_mut(),
                true,
                0,
                0,
                1,
                E_INVALIDARG
            ),
            "[nyxia-d3d12] SetFrameIntervalX(this=0x0, output=present, periodUs=0, maxFrameLatency=0, flags=0x1) -> hr=0x80070057 (E_INVALIDARG)"
        );
        assert_eq!(
            format_xbox_schedule_frame_event_x_trace(this, 0, 0, false, 0, S_OK),
            "[nyxia-d3d12] ScheduleFrameEventX(this=0x1000, event=0, delayUs=0, handle=null, flags=0x0) -> hr=0x00000000 (S_OK)"
        );
        assert_eq!(
            format_xbox_schedule_frame_event_x_trace(
                std::ptr::null_mut(),
                2,
                5,
                true,
                3,
                E_NOTIMPL
            ),
            "[nyxia-d3d12] ScheduleFrameEventX(this=0x0, event=2, delayUs=5, handle=present, flags=0x3) -> hr=0x80004001 (E_NOTIMPL)"
        );

        assert_eq!(
            format_xbox_create_placed_resource_x_trace(
                this,
                0x1_0000,
                Some(D3D12_RESOURCE_DESC::buffer(256, 0)),
                0,
                false,
                Some(&IID_ID3D12RESOURCE),
                false,
                "buffer",
                S_OK
            ),
            "[nyxia-d3d12] CreatePlacedResourceX(slot=133, this=0x1000, va=0x10000, desc=dim=1 width=256 height=1 depthOrArray=1 mips=1 format=0 layout=1 flags=0x0 align=0x0, state=0x0, clear=null, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}, probe=false, backing=buffer) -> hr=0x00000000 (S_OK)"
        );
        assert_eq!(
            format_xbox_create_placed_resource_x_trace(
                std::ptr::null_mut(),
                0x2_0000,
                None,
                0xFFFF_FFFF,
                true,
                None,
                true,
                "none",
                S_FALSE
            ),
            "[nyxia-d3d12] CreatePlacedResourceX(slot=133, this=0x0, va=0x20000, desc=null, state=0xffffffff, clear=present, riid=null, probe=true, backing=none) -> hr=0x00000001 (S_FALSE)"
        );

        // Disabled (or capped) trace entry points must be safe no-ops with synthetic values.
        trace_create_reserved_resource2(
            this,
            None,
            crate::types::D3D12_BARRIER_LAYOUT_UNDEFINED,
            false,
            false,
            0,
            None,
            false,
            "none",
            S_OK,
        );
        trace_create_sampler2(
            this,
            None,
            crate::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 },
            "skipped-invalid-device",
        );
        trace_xbox_set_frame_interval_x(this, false, 16667, 2, 0, S_OK);
        trace_xbox_schedule_frame_event_x(this, 0, 0, false, 0, S_OK);
        trace_xbox_create_placed_resource_x(
            this,
            0x1_0000,
            Some(D3D12_RESOURCE_DESC::buffer(256, 0)),
            0,
            false,
            Some(&IID_ID3D12RESOURCE),
            false,
            "buffer",
            S_OK,
        );
    }

    #[test]
    fn descriptor_heap_trace_formatters_are_deterministic() {
        use crate::types::{
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        };

        let this = 0x1000usize as *mut c_void;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: 1,
            node_mask: 1,
        };
        let line = format_create_descriptor_heap_trace(
            this,
            Some(desc),
            false,
            Some(IID_ID3D12DESCRIPTOR_HEAP),
            "host-cbv-srv-uav",
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateDescriptorHeap(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, ppHeap=present, riid=ID3D12DescriptorHeap {8efb471d-616c-4f49-90f7-127bb763fa51}, backing=host-cbv-srv-uav) -> hr=0x00000000 (S_OK)"
        );
        for label in ["placed-cbv-srv-uav", "placed-sampler", "placed-cpu-only"] {
            let placed = format_create_descriptor_heap_trace(
                this,
                Some(desc),
                false,
                Some(IID_ID3D12DESCRIPTOR_HEAP),
                label,
                S_OK,
            );
            assert_eq!(
                placed,
                format!(
                    "[nyxia-d3d12] CreateDescriptorHeap(this=0x1000, desc={{type=0, count=4, flags=0x1, nodeMask=0x1}}, ppHeap=present, riid=ID3D12DescriptorHeap {{8efb471d-616c-4f49-90f7-127bb763fa51}}, backing={label}) -> hr=0x00000000 (S_OK)"
                )
            );
        }

        let probe = format_create_descriptor_heap_trace(
            std::ptr::null_mut(),
            None,
            true,
            None,
            "none",
            S_FALSE,
        );
        assert_eq!(
            probe,
            "[nyxia-d3d12] CreateDescriptorHeap(this=0x0, desc=none, ppHeap=null, riid=null, backing=none) -> hr=0x00000001 (S_FALSE)"
        );

        let invalid = format_create_descriptor_heap_trace(
            this,
            Some(D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 0,
                flags: 0,
                node_mask: 0,
            }),
            false,
            None,
            "none",
            E_INVALIDARG,
        );
        assert_eq!(
            invalid,
            "[nyxia-d3d12] CreateDescriptorHeap(this=0x1000, desc={type=2, count=0, flags=0x0, nodeMask=0x0}, ppHeap=present, riid=null, backing=none) -> hr=0x80070057 (E_INVALIDARG)"
        );

        assert_eq!(
            format_heap_get_desc_trace(this, Some(desc)),
            "[nyxia-d3d12] ID3D12DescriptorHeap.GetDesc(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1})"
        );
        assert_eq!(
            format_heap_get_desc_trace(std::ptr::null_mut(), None),
            "[nyxia-d3d12] ID3D12DescriptorHeap.GetDesc(this=0x0, desc=none)"
        );
        assert_eq!(
            format_heap_get_cpu_handle_trace(
                this,
                Some(desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0000 }
            ),
            "[nyxia-d3d12] ID3D12DescriptorHeap.GetCPUDescriptorHandleForHeapStart(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, handle=0x10000000)"
        );
        assert_eq!(
            format_heap_get_cpu_handle_trace(
                this,
                Some(desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }
            ),
            "[nyxia-d3d12] ID3D12DescriptorHeap.GetCPUDescriptorHandleForHeapStart(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, handle=null)"
        );
        assert_eq!(
            format_heap_get_gpu_handle_trace(
                this,
                Some(desc),
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: 0x0000_0001_0000_0020
                }
            ),
            "[nyxia-d3d12] ID3D12DescriptorHeap.GetGPUDescriptorHandleForHeapStart(this=0x1000, desc={type=0, count=4, flags=0x1, nodeMask=0x1}, gpuHandle=0x100000020)"
        );
        assert_eq!(
            format_heap_get_gpu_handle_trace(
                std::ptr::null_mut(),
                None,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }
            ),
            "[nyxia-d3d12] ID3D12DescriptorHeap.GetGPUDescriptorHandleForHeapStart(this=0x0, desc=none, gpuHandle=null)"
        );
    }

    #[test]
    fn descriptor_heap_trace_emitters_gate_and_cap() {
        let counter = AtomicU32::new(0);
        assert!(take_trace_budget(&counter, 2));
        assert!(take_trace_budget(&counter, 2));
        assert!(!take_trace_budget(&counter, 2));
        assert!(!take_trace_budget(&counter, 2));

        // Disabled (default test environment) emitters must be safe no-ops with synthetic values.
        let this = 0x1000usize as *mut c_void;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: 0,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        };
        trace_create_descriptor_heap(this, Some(desc), true, None, "none", S_FALSE);
        trace_heap_get_desc(this, Some(desc));
        trace_heap_get_cpu_handle(
            this,
            Some(desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000 },
        );
        trace_heap_get_gpu_handle(this, Some(desc), D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 });
    }

    #[test]
    fn xbox_create_committed_resource3_trace_formats_public_fields() {
        use crate::types::{
            D3D12_BARRIER_LAYOUT_COMMON, D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            D3D12_HEAP_FLAGS_REFUSED_MASK, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        let this = 0x1000usize as *mut c_void;
        let heap = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1920,
            1080,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        assert_eq!(desc.dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D);
        assert_eq!(desc.layout, D3D12_TEXTURE_LAYOUT_UNKNOWN);
        let line = format_xbox_create_committed_resource3_trace(
            this,
            Some(heap),
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            Some(desc),
            D3D12_BARRIER_LAYOUT_COMMON,
            false,
            false,
            0,
            Some(&IID_ID3D12RESOURCE),
            false,
            "texture",
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x1000, heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}, heapFlags=0x8, desc={dim=3, width=1920, height=1080, depthOrArray=1, mips=1, format=28, layout=0, flags=0x1, align=0x0}, layout=0, clear=null, protected=null, castableFormats=0, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}, probe=false, backing=texture) -> hr=0x00000000 (S_OK)"
        );

        let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
        let none_line = format_xbox_create_committed_resource3_trace(
            std::ptr::null_mut(),
            None,
            D3D12_HEAP_FLAGS_REFUSED_MASK,
            None,
            0xffff_ffff,
            true,
            true,
            3,
            Some(&bogus),
            true,
            "none",
            E_NOTIMPL,
        );
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x0, heap=none, heapFlags=0x2f21, desc=none, layout=4294967295, clear=present, protected=present, castableFormats=3, riid=unknown {01234567-89ab-cdef-0102-030405060708}, probe=true, backing=none) -> hr=0x80004001 (E_NOTIMPL)"
        );

        // Emitter is a safe no-op while tracing is disabled (and bounded when enabled).
        trace_xbox_create_committed_resource3(
            this,
            Some(heap),
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            Some(desc),
            D3D12_BARRIER_LAYOUT_COMMON,
            false,
            false,
            0,
            None,
            true,
            "none",
            S_FALSE,
        );
    }

    #[test]
    fn xbox_create_compute_pipeline_state_x_trace_formats_synthetic_fields() {
        use crate::types::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};

        let this = 0x1000usize as *mut c_void;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: 0x1111_2222_3333_4444usize as *mut c_void,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: 0x5555_6666_7777_8888usize as *const c_void,
                byte_length: 128,
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let line = format_xbox_create_compute_pipeline_state_x_trace(
            this,
            0,
            false,
            Some(desc),
            Some(&IID_ID3D12PIPELINE_STATE),
            true,
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=0, ptr=null}, desc={rootSig=present, csBytes=128, nodeMask=0x0, cachedPso=null, flags=0x0}, riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}, ppPipelineState=present) -> hr=0x00000000 (S_OK)"
        );
        // Synthetic descriptor pointer values and bytecode are never printed.
        assert!(!line.contains("1111"));
        assert!(!line.contains("5555"));
        assert!(!line.contains("root_signature"));

        let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
        let present_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: std::ptr::null_mut(),
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: std::ptr::null(),
                byte_length: 7,
            },
            node_mask: 3,
            cached_pso: 0x9999_aaaa_bbbb_ccccusize as *const c_void,
            cached_pso_size: 4096,
            flags: 0x5,
        };
        let present_line = format_xbox_create_compute_pipeline_state_x_trace(
            std::ptr::null_mut(),
            2,
            true,
            Some(present_desc),
            Some(&bogus),
            false,
            E_NOTIMPL,
        );
        assert_eq!(
            present_line,
            "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x0, extensions={count=2, ptr=present}, desc={rootSig=null, csBytes=7, nodeMask=0x3, cachedPso=present, flags=0x5}, riid=unknown {01234567-89ab-cdef-0102-030405060708}, ppPipelineState=null) -> hr=0x80004001 (E_NOTIMPL)"
        );
        assert!(!present_line.contains("9999"));

        let none_line = format_xbox_create_compute_pipeline_state_x_trace(
            this,
            u32::MAX,
            false,
            None,
            None,
            false,
            E_POINTER,
        );
        assert_eq!(
            none_line,
            "[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=4294967295, ptr=null}, desc=none, riid=null, ppPipelineState=null) -> hr=0x80004003 (E_POINTER)"
        );

        for (hr, hr_text) in [
            (E_INVALIDARG, "0x80070057 (E_INVALIDARG)"),
            (E_FAIL, "0x80004005 (E_FAIL)"),
            (E_NOINTERFACE, "0x80004002 (E_NOINTERFACE)"),
            (S_FALSE, "0x00000001 (S_FALSE)"),
        ] {
            let line = format_xbox_create_compute_pipeline_state_x_trace(
                this,
                0,
                false,
                Some(desc),
                Some(&IID_ID3D12OBJECT),
                true,
                hr,
            );
            assert!(line.ends_with(&format!("-> hr={hr_text}")));
            assert!(line.contains("riid=ID3D12Object {"));
        }

        // Emitter is a safe no-op while tracing is disabled (and bounded when enabled).
        trace_xbox_create_compute_pipeline_state_x(
            this,
            0,
            false,
            Some(desc),
            Some(&IID_ID3D12PIPELINE_STATE),
            true,
            S_FALSE,
        );
    }

    #[test]
    fn pso_diag_trace_formats_all_fields_and_enforces_privacy() {
        let stages = [
            (PsoTraceStage::Compute, "compute"),
            (PsoTraceStage::Vertex, "vertex"),
            (PsoTraceStage::Pixel, "pixel"),
        ];
        let categories = [
            (PsoFailureCategory::Ok, "ok", "none"),
            (
                PsoFailureCategory::MalformedShader,
                "malformed_shader",
                "malformed_blob",
            ),
            (
                PsoFailureCategory::UnsupportedShader,
                "unsupported_shader",
                "unsupported_stage",
            ),
            (
                PsoFailureCategory::UnsupportedDxil,
                "unsupported_dxil",
                "dxil_unsupported",
            ),
            (
                PsoFailureCategory::Gfx10SpvError,
                "gfx10_spv_error",
                "gfx10_spv_error",
            ),
            (
                PsoFailureCategory::InvalidDescriptor,
                "invalid_descriptor",
                "unsupported_rtv_format",
            ),
            (
                PsoFailureCategory::HostPipelineError,
                "host_pipeline_error",
                "device_lost",
            ),
        ];

        for (stage, stage_str) in stages {
            for (cache_hit, cache_str) in [(false, "miss"), (true, "hit")] {
                for (category, cat_str, error_str) in categories {
                    let event = PsoDiagEvent {
                        ordinal: 7,
                        stage,
                        duration_us: 123,
                        cache_hit,
                        category,
                        error: error_str,
                        ok_count: 4,
                    };
                    let line = format_pso_diag_trace(event);
                    assert_eq!(
                        line,
                        format!(
                            "[nyxia-d3d12] pso ordinal=7 stage={stage_str} duration_us=123 cache={cache_str} category={cat_str} error={error_str} ok_count=4"
                        )
                    );
                    assert!(!line.contains('/'));
                    assert!(!line.contains('\\'));
                    assert!(!line.contains("0x"));
                    assert!(!line.contains("bytes"));
                    assert!(!line.contains("byte_length"));
                }
            }
        }

        // Disabled env path is a safe no-op.
        trace_pso_diag(PsoDiagEvent {
            ordinal: 1,
            stage: PsoTraceStage::Compute,
            duration_us: 0,
            cache_hit: false,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count: 1,
        });
    }

    #[test]
    fn pso_diag_trace_privacy_covers_real_shader_bridge_errors() {
        use crate::shader::{ShaderBridgeError, compile_shader_blob};
        use gantry_host_api::pipeline::ShaderStage;

        // Exercise real errors produced by the shader bridge (including sentences with spaces,
        // punctuation, `/`, and the static word "bytes") rather than only synthetic snake_case.
        let mut sentinel_len_blob = vec![0xDEu8; 137];
        sentinel_len_blob[..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut dxbc_sm6_sentinel = vec![0u8; 32];
        dxbc_sm6_sentinel[..4].copy_from_slice(b"DXBC");
        let real_errors: Vec<ShaderBridgeError> = vec![
            compile_shader_blob(&[0x01, 0x02], ShaderStage::Compute)
                .expect_err("short blob triggers real Malformed error"),
            compile_shader_blob(&sentinel_len_blob, ShaderStage::Compute)
                .expect_err("unknown magic triggers real Unsupported error"),
            compile_shader_blob(&dxbc_sm6_sentinel, ShaderStage::Compute)
                .expect_err("short DXBC triggers real Malformed error"),
            ShaderBridgeError::Malformed("invalid SM4/5 token stream"),
            ShaderBridgeError::Unsupported(
                "unrecognized shader blob (expected SPIR-V magic, NYXS container, or DXBC container)",
            ),
            ShaderBridgeError::UnsupportedDxil("unsupported 64-bit integer literal"),
            ShaderBridgeError::Gfx10Spv(
                gfx10_spv::ir::build(&[0xFF, 0xFF, 0xFF], false, 0)
                    .expect_err("truncated code triggers real gfx10-spv error"),
            ),
        ];

        let host_temp = std::env::temp_dir().to_string_lossy().into_owned();
        for err in &real_errors {
            let (category, error_msg) = classify_shader_bridge_error(err);
            let line = format_pso_diag_trace(PsoDiagEvent {
                ordinal: 9,
                stage: PsoTraceStage::Compute,
                duration_us: 42,
                cache_hit: false,
                category,
                error: error_msg,
                ok_count: 3,
            });

            // Delimiter contract: `error=` (even when containing spaces) ends at ` ok_count=`.
            assert!(line.starts_with("[nyxia-d3d12] pso "), "line={line}");
            assert!(!line.contains('\n') && !line.contains('\r'), "line={line}");
            assert!(line.ends_with(" ok_count=3"), "line={line}");
            let (_, after_err) = line
                .split_once(" error=")
                .expect("missing error= field delimiter");
            let extracted_error = after_err
                .strip_suffix(" ok_count=3")
                .expect("error= must be terminated by ok_count=");
            assert_eq!(extracted_error, error_msg);

            // Privacy invariants across real error sentences: no host paths, no hex addresses,
            // and no dynamic byte-length leaks (the 137-byte sentinel length must never appear).
            assert!(!line.contains(&host_temp), "host temp leaked: {line}");
            assert!(!line.contains(":\\"), "windows drive path leaked: {line}");
            assert!(!line.contains(":/"), "drive path leaked: {line}");
            assert!(!line.contains("\\\\"), "UNC/escaped path leaked: {line}");
            for prefix in ["home", "Users", "tmp"] {
                let segment = format!("/{prefix}/");
                assert!(!line.contains(&segment), "path prefix leaked: {line}");
            }
            assert!(!line.contains("0x"), "hex address leaked: {line}");
            assert!(!line.contains("137"), "dynamic blob length leaked: {line}");
            assert!(
                !line.contains("byte_length"),
                "byte_length token leaked: {line}"
            );
        }
    }

    #[test]
    fn classify_shader_and_host_errors_emit_static_tokens() {
        use crate::shader::ShaderBridgeError;
        use gantry_host_api::GpuError;

        assert_eq!(
            classify_shader_bridge_error(&ShaderBridgeError::Malformed("bad_header")),
            (PsoFailureCategory::MalformedShader, "bad_header")
        );
        assert_eq!(
            classify_shader_bridge_error(&ShaderBridgeError::Unsupported("bad_stage")),
            (PsoFailureCategory::UnsupportedShader, "bad_stage")
        );
        assert_eq!(
            classify_shader_bridge_error(&ShaderBridgeError::UnsupportedDxil("dxil_sm6")),
            (PsoFailureCategory::UnsupportedDxil, "dxil_sm6")
        );

        let spv_err = gfx10_spv::ir::build(&[0xFF, 0xFF, 0xFF], false, 0)
            .expect_err("truncated code triggers gfx10-spv error");
        let (cat, token) = classify_shader_bridge_error(&ShaderBridgeError::Gfx10Spv(spv_err));
        assert_eq!(cat, PsoFailureCategory::Gfx10SpvError);
        assert_eq!(token, "gfx10_spv_error");

        assert_eq!(
            classify_host_pipeline_error(&GpuError::Unsupported("no_tess")),
            "no_tess"
        );
        assert_eq!(
            classify_host_pipeline_error(&GpuError::InvalidArgument("bad_layout")),
            "bad_layout"
        );
        assert_eq!(
            classify_host_pipeline_error(&GpuError::OutOfMemory),
            "out_of_memory"
        );
        assert_eq!(
            classify_host_pipeline_error(&GpuError::DeviceLost),
            "device_lost"
        );
        assert_eq!(
            classify_host_pipeline_error(&GpuError::OutOfRange),
            "out_of_range"
        );
    }

    #[test]
    fn gpu_execution_milestones_snapshot_delta_and_reset() {
        let m = GpuExecutionMilestones::new();
        assert_eq!(m.snapshot(), GpuExecutionMilestonesSnapshot::default());

        m.successful_compute_psos.fetch_add(1, Ordering::Relaxed);
        m.successful_graphics_psos.fetch_add(2, Ordering::Relaxed);
        m.compute_dispatches.fetch_add(3, Ordering::Relaxed);
        m.draw_calls.fetch_add(4, Ordering::Relaxed);
        m.command_list_submissions.fetch_add(5, Ordering::Relaxed);
        m.completed_gpu_submissions.fetch_add(6, Ordering::Relaxed);
        m.presented_frames.fetch_add(7, Ordering::Relaxed);
        m.draw_calls_attempted.fetch_add(8, Ordering::Relaxed);
        m.draw_calls_rejected.fetch_add(9, Ordering::Relaxed);
        m.compute_dispatches_attempted
            .fetch_add(10, Ordering::Relaxed);
        m.compute_dispatches_rejected
            .fetch_add(11, Ordering::Relaxed);
        m.execute_indirect_calls.fetch_add(12, Ordering::Relaxed);
        m.render_target_clears.fetch_add(13, Ordering::Relaxed);
        m.cmdlist_close_errors.fetch_add(14, Ordering::Relaxed);
        m.cmdlist_reset_errors.fetch_add(15, Ordering::Relaxed);

        let base = m.snapshot();
        assert_eq!(base.total_successful_psos(), 3);
        assert_eq!(base.successful_compute_psos, 1);
        assert_eq!(base.successful_graphics_psos, 2);
        assert_eq!(base.compute_dispatches, 3);
        assert_eq!(base.draw_calls, 4);
        assert_eq!(base.command_list_submissions, 5);
        assert_eq!(base.completed_gpu_submissions, 6);
        assert_eq!(base.presented_frames, 7);
        assert_eq!(base.draw_calls_attempted, 8);
        assert_eq!(base.draw_calls_rejected, 9);
        assert_eq!(base.compute_dispatches_attempted, 10);
        assert_eq!(base.compute_dispatches_rejected, 11);
        assert_eq!(base.execute_indirect_calls, 12);
        assert_eq!(base.render_target_clears, 13);
        assert_eq!(base.cmdlist_close_errors, 14);
        assert_eq!(base.cmdlist_reset_errors, 15);

        m.successful_compute_psos.fetch_add(10, Ordering::Relaxed);
        m.successful_graphics_psos.fetch_add(20, Ordering::Relaxed);
        m.compute_dispatches.fetch_add(30, Ordering::Relaxed);
        m.draw_calls.fetch_add(40, Ordering::Relaxed);
        m.command_list_submissions.fetch_add(50, Ordering::Relaxed);
        m.completed_gpu_submissions.fetch_add(60, Ordering::Relaxed);
        m.presented_frames.fetch_add(70, Ordering::Relaxed);
        m.draw_calls_attempted.fetch_add(80, Ordering::Relaxed);
        m.draw_calls_rejected.fetch_add(90, Ordering::Relaxed);
        m.compute_dispatches_attempted
            .fetch_add(100, Ordering::Relaxed);
        m.compute_dispatches_rejected
            .fetch_add(110, Ordering::Relaxed);
        m.execute_indirect_calls.fetch_add(120, Ordering::Relaxed);
        m.render_target_clears.fetch_add(130, Ordering::Relaxed);
        m.cmdlist_close_errors.fetch_add(140, Ordering::Relaxed);
        m.cmdlist_reset_errors.fetch_add(150, Ordering::Relaxed);

        let delta = m.snapshot().saturating_sub(base);
        assert_eq!(
            delta,
            GpuExecutionMilestonesSnapshot {
                successful_compute_psos: 10,
                successful_graphics_psos: 20,
                compute_dispatches: 30,
                draw_calls: 40,
                command_list_submissions: 50,
                completed_gpu_submissions: 60,
                presented_frames: 70,
                draw_calls_attempted: 80,
                draw_calls_rejected: 90,
                compute_dispatches_attempted: 100,
                compute_dispatches_rejected: 110,
                execute_indirect_calls: 120,
                render_target_clears: 130,
                cmdlist_close_errors: 140,
                cmdlist_reset_errors: 150,
            }
        );
        assert_eq!(delta.total_successful_psos(), 30);

        // Saturating underflow yields zeros.
        assert_eq!(
            base.saturating_sub(m.snapshot()),
            GpuExecutionMilestonesSnapshot::default()
        );

        m.reset();
        assert_eq!(m.snapshot(), GpuExecutionMilestonesSnapshot::default());
    }

    #[test]
    fn upload_flush_stats_accumulate_peak_delta_and_format() {
        let stats = UploadFlushStats::new();
        assert_eq!(stats.snapshot(), UploadFlushSnapshot::default());

        stats.record_submit_batch(2, 4096, 1024, 15, 1);
        stats.record_submit_batch(1, 0, 8192, 9, 3);
        stats.record_unmap_flush(1, 256, 0, 4, 2);

        let snap = stats.snapshot();
        assert_eq!(snap.upload_flush_calls, 3);
        assert_eq!(snap.submit_flush_calls, 2);
        assert_eq!(snap.unmap_flush_calls, 1);
        assert_eq!(snap.upload_flush_buffers, 4);
        assert_eq!(snap.upload_flush_bytes, 13568);
        assert_eq!(snap.shadow_bytes, 4352);
        assert_eq!(snap.guest_va_sync_bytes, 9216);
        assert_eq!(snap.upload_flush_us, 28);
        assert_eq!(snap.max_submission_flush_bytes, 8192);
        assert_eq!(snap.max_submission_flush_buffers, 2);
        assert_eq!(snap.max_submission_flush_us, 15);
        assert_eq!(snap.upload_flush_skipped_clean, 6);

        let base = UploadFlushSnapshot {
            upload_flush_calls: 1,
            submit_flush_calls: 1,
            unmap_flush_calls: 0,
            upload_flush_buffers: 2,
            upload_flush_bytes: 5120,
            shadow_bytes: 4096,
            guest_va_sync_bytes: 1024,
            upload_flush_us: 15,
            max_submission_flush_bytes: 5120,
            max_submission_flush_buffers: 2,
            max_submission_flush_us: 15,
            upload_flush_skipped_clean: 1,
        };
        let delta = snap.saturating_sub(base);
        assert_eq!(delta.upload_flush_calls, 2);
        assert_eq!(delta.submit_flush_calls, 1);
        assert_eq!(delta.unmap_flush_calls, 1);
        assert_eq!(delta.upload_flush_buffers, 2);
        assert_eq!(delta.upload_flush_bytes, 8448);
        assert_eq!(delta.shadow_bytes, 256);
        assert_eq!(delta.guest_va_sync_bytes, 8192);
        assert_eq!(delta.upload_flush_us, 13);
        assert_eq!(delta.max_submission_flush_bytes, 8192);
        assert_eq!(delta.max_submission_flush_buffers, 0);
        assert_eq!(delta.max_submission_flush_us, 0);
        assert_eq!(delta.upload_flush_skipped_clean, 5);

        let line = format_upload_flush_trace("submit", 2, 8192, 4096, 4096, 1, 7);
        assert_eq!(
            line,
            "[nyxia-d3d12] upload_flush(kind=submit, buffers=2, bytes=8192, shadow_bytes=4096, guest_va_sync_bytes=4096, skipped_clean=1, us=7)"
        );
        assert!(!line.contains("0x"));

        stats.reset();
        assert_eq!(stats.snapshot(), UploadFlushSnapshot::default());
    }

    #[test]
    fn cmdlist_telemetry_trace_formatters_and_disabled_emitters() {
        let draw_line = format_cmdlist_draw_rejected_trace("DrawInstanced", "closed");
        assert_eq!(
            draw_line,
            "[nyxia-d3d12] cmdlist_draw_rejected kind=DrawInstanced reason=closed"
        );
        assert_eq!(
            format_cmdlist_draw_rejected_trace("DrawIndexedInstanced", "null_this"),
            "[nyxia-d3d12] cmdlist_draw_rejected kind=DrawIndexedInstanced reason=null_this"
        );
        assert_eq!(
            format_cmdlist_dispatch_rejected_trace("ensure_segment_failed"),
            "[nyxia-d3d12] cmdlist_dispatch_rejected reason=ensure_segment_failed"
        );
        assert_eq!(
            format_cmdlist_execute_indirect_trace(4, true),
            "[nyxia-d3d12] cmdlist_execute_indirect max_command_count=4 has_count_buffer=true"
        );
        assert_eq!(
            format_cmdlist_lifecycle_error_trace("Close", "already_closed"),
            "[nyxia-d3d12] cmdlist_lifecycle_error op=Close reason=already_closed"
        );
        assert_eq!(
            format_cmdlist_lifecycle_error_trace("Reset", "begin_failed"),
            "[nyxia-d3d12] cmdlist_lifecycle_error op=Reset reason=begin_failed"
        );
        let tex_id = gantry_host_api::TextureId::new(7, 2);
        assert_eq!(
            format_cmdlist_rt_event_trace("OMSetRenderTargets", 2, true, Some(tex_id)),
            format!(
                "[nyxia-d3d12] cmdlist_rt_event op=OMSetRenderTargets count=2 has_dsv=true rtv0_tex={}",
                opaque_texture_id(tex_id)
            )
        );
        assert_eq!(
            format_cmdlist_rt_event_trace("ClearRenderTargetView", 1, false, None),
            "[nyxia-d3d12] cmdlist_rt_event op=ClearRenderTargetView count=1 has_dsv=false rtv0_tex=none"
        );

        for line in [
            draw_line,
            format_cmdlist_dispatch_rejected_trace("closed"),
            format_cmdlist_execute_indirect_trace(1, false),
            format_cmdlist_lifecycle_error_trace("Close", "null_this"),
            format_cmdlist_rt_event_trace("ClearRenderTargetView", 1, false, None),
        ] {
            assert!(!line.contains("0x"), "unexpected address token: {line}");
            assert!(!line.contains('\\'), "unexpected path separator: {line}");
            assert!(!line.contains('/'), "unexpected path separator: {line}");
        }

        // Emitters are safe no-ops when tracing is disabled.
        trace_cmdlist_draw_rejected("DrawInstanced", "closed");
        trace_cmdlist_dispatch_rejected("closed");
        trace_cmdlist_execute_indirect(2, true);
        trace_cmdlist_lifecycle_error("Close", "already_closed");
        trace_cmdlist_rt_event("OMSetRenderTargets", 1, false, Some(tex_id));
    }

    #[test]
    fn create_pipeline_state_trace_formats_and_enforces_privacy() {
        let this = 0x2000usize as *mut c_void;
        let line = format_create_pipeline_state_trace(
            this,
            true,
            "compute",
            2,
            0x41,
            Some(&IID_ID3D12PIPELINE_STATE),
            true,
            S_OK,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] CreatePipelineState(slot=47, this=0x2000, stream=present, kind=compute, subobjects=2, mask=0x41, riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}, ppPipelineState=present) -> hr=0x00000000 (S_OK)"
        );
        assert!(!line.contains("bytes="));
        assert!(!line.contains("cachedPso="));
        assert!(!line.contains('\\'));
        assert!(!line.contains('/'));

        let null_line = format_create_pipeline_state_trace(
            std::ptr::null_mut(),
            false,
            "none",
            0,
            0,
            None,
            false,
            E_POINTER,
        );
        assert_eq!(
            null_line,
            "[nyxia-d3d12] CreatePipelineState(slot=47, this=0x0, stream=null, kind=none, subobjects=0, mask=0x0, riid=null, ppPipelineState=null) -> hr=0x80004003 (E_POINTER)"
        );

        // Emitter is a safe no-op while tracing is disabled.
        trace_create_pipeline_state(
            this,
            true,
            "graphics",
            4,
            0x8007,
            Some(&IID_ID3D12PIPELINE_STATE),
            true,
            S_OK,
        );
    }

    #[test]
    fn rt_bind_diag_trace_formatters_caps_and_privacy() {
        let rtv_line =
            format_rtv_dsv_create_trace("RTV", "ok", "R8G8B8A8Unorm", "R8G8B8A8UnormSrgb", 4, 0);
        assert_eq!(
            rtv_line,
            "[nyxia-d3d12] create_view kind=RTV status=ok tex_fmt=R8G8B8A8Unorm view_fmt=R8G8B8A8UnormSrgb dim=4 mip=0"
        );
        let dsv_line = format_rtv_dsv_create_trace("DSV", "bad_dest", "D32Float", "none", 0, 0);
        assert_eq!(
            dsv_line,
            "[nyxia-d3d12] create_view kind=DSV status=bad_dest tex_fmt=D32Float view_fmt=none dim=0 mip=0"
        );

        let rej_line = format_cmdlist_rt_rejected_trace(
            "OMSetRenderTargets",
            "rtv_zero_handle",
            2,
            true,
            false,
        );
        assert_eq!(
            rej_line,
            "[nyxia-d3d12] cmdlist_rt_rejected op=OMSetRenderTargets reason=rtv_zero_handle count=2 single_range=true has_dsv_ptr=false"
        );
        let clr_line =
            format_cmdlist_rt_rejected_trace("ClearDepthStencilView", "slot_empty", 1, false, true);
        assert_eq!(
            clr_line,
            "[nyxia-d3d12] cmdlist_rt_rejected op=ClearDepthStencilView reason=slot_empty count=1 single_range=false has_dsv_ptr=true"
        );

        let skip_line = format_queue_cmdlist_skipped_trace("not_closed", 1, 3);
        assert_eq!(
            skip_line,
            "[nyxia-d3d12] queue_cmdlist_skipped reason=not_closed index=1 count=3"
        );

        for line in [rtv_line, dsv_line, rej_line, clr_line, skip_line] {
            assert!(!line.contains("0x"), "unexpected address token: {line}");
            assert!(!line.contains('\\'), "unexpected path separator: {line}");
            assert!(!line.contains('/'), "unexpected path separator: {line}");
        }

        // Verify per-process saturating cap helper.
        let single_cap = AtomicU32::new(0);
        for _ in 0..RTV_DSV_CREATE_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &single_cap,
                RTV_DSV_CREATE_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &single_cap,
            RTV_DSV_CREATE_TRACE_CAP
        ));
        assert_eq!(single_cap.load(Ordering::Relaxed), RTV_DSV_CREATE_TRACE_CAP);

        let saturated = AtomicU32::new(u32::MAX);
        assert!(!take_saturating_trace_budget(
            &saturated,
            QUEUE_CMDLIST_SKIPPED_TRACE_CAP
        ));
        assert_eq!(saturated.load(Ordering::Relaxed), u32::MAX);

        // Verify per-op cap (16) and total cap (48) without burning total on rejected op calls.
        let op_a = AtomicU32::new(0);
        let op_b = AtomicU32::new(0);
        let op_c = AtomicU32::new(0);
        let op_d = AtomicU32::new(0);
        let total = AtomicU32::new(0);
        for _ in 0..CMDLIST_RT_REJECTED_PER_OP_CAP {
            assert!(take_cmdlist_rt_rejected_budget(&op_a, &total));
        }
        // Extra calls to op_a must not consume total budget.
        assert!(!take_cmdlist_rt_rejected_budget(&op_a, &total));
        assert!(!take_cmdlist_rt_rejected_budget(&op_a, &total));
        assert_eq!(
            total.load(Ordering::Relaxed),
            CMDLIST_RT_REJECTED_PER_OP_CAP
        );

        for _ in 0..CMDLIST_RT_REJECTED_PER_OP_CAP {
            assert!(take_cmdlist_rt_rejected_budget(&op_b, &total));
        }
        for _ in 0..CMDLIST_RT_REJECTED_PER_OP_CAP {
            assert!(take_cmdlist_rt_rejected_budget(&op_c, &total));
        }
        assert_eq!(total.load(Ordering::Relaxed), CMDLIST_RT_REJECTED_TOTAL_CAP);
        // Fourth op is blocked by the 48 total cap.
        assert!(!take_cmdlist_rt_rejected_budget(&op_d, &total));
        assert_eq!(total.load(Ordering::Relaxed), CMDLIST_RT_REJECTED_TOTAL_CAP);

        // Disabled emitters must be safe zero-work no-ops.
        trace_rtv_dsv_create("RTV", "null_dev", "none", "none", 0, 0);
        trace_cmdlist_rt_rejected("OMSetRenderTargets", "null_this", 0, false, false);
        trace_queue_cmdlist_skipped("null_or_invalid_cmdlist", 0, 1);
    }

    #[test]
    fn cmdlist_bind_trace_formatters_caps_and_privacy() {
        let heaps_line = format_cmdlist_set_descriptor_heaps_trace(2, 2);
        assert_eq!(
            heaps_line,
            "[nyxia-d3d12] cmdlist_bind op=SetDescriptorHeaps count=2 resolved=2"
        );
        let rs_gfx = format_cmdlist_set_root_signature_trace("SetGraphicsRootSignature", 6);
        assert_eq!(
            rs_gfx,
            "[nyxia-d3d12] cmdlist_bind op=SetGraphicsRootSignature param_count=6"
        );
        let rs_cs = format_cmdlist_set_root_signature_trace("SetComputeRootSignature", 3);
        assert_eq!(
            rs_cs,
            "[nyxia-d3d12] cmdlist_bind op=SetComputeRootSignature param_count=3"
        );
        let vb_line = format_cmdlist_ia_set_vertex_buffers_trace(1, 2, 1);
        assert_eq!(
            vb_line,
            "[nyxia-d3d12] cmdlist_bind op=IASetVertexBuffers start_slot=1 num_views=2 resolved=1"
        );
        let ib_present = format_cmdlist_ia_set_index_buffer_trace(true, 42, true);
        assert_eq!(
            ib_present,
            "[nyxia-d3d12] cmdlist_bind op=IASetIndexBuffer present=true format=42 resolved=true"
        );
        let ib_null = format_cmdlist_ia_set_index_buffer_trace(false, 0, false);
        assert_eq!(
            ib_null,
            "[nyxia-d3d12] cmdlist_bind op=IASetIndexBuffer present=false format=0 resolved=false"
        );

        for line in [heaps_line, rs_gfx, rs_cs, vb_line, ib_present, ib_null] {
            assert!(!line.contains("0x"), "unexpected address token: {line}");
            assert!(!line.contains('\\'), "unexpected path separator: {line}");
            assert!(!line.contains('/'), "unexpected path separator: {line}");
        }

        let op_counters: [AtomicU32; 5] = [
            AtomicU32::new(0),
            AtomicU32::new(0),
            AtomicU32::new(0),
            AtomicU32::new(0),
            AtomicU32::new(0),
        ];
        let total = AtomicU32::new(0);
        for counter in &op_counters[..4] {
            for _ in 0..CMDLIST_BIND_TRACE_PER_OP_CAP {
                assert!(take_cmdlist_bind_budget(counter, &total));
            }
            assert!(!take_cmdlist_bind_budget(counter, &total));
        }
        assert_eq!(total.load(Ordering::Relaxed), CMDLIST_BIND_TRACE_TOTAL_CAP);
        assert!(!take_cmdlist_bind_budget(&op_counters[4], &total));
        assert_eq!(total.load(Ordering::Relaxed), CMDLIST_BIND_TRACE_TOTAL_CAP);

        // Disabled emitters must be safe zero-work no-ops.
        trace_cmdlist_set_descriptor_heaps(1, 1);
        trace_cmdlist_set_root_signature("SetGraphicsRootSignature", 4);
        trace_cmdlist_set_root_signature("SetComputeRootSignature", 2);
        trace_cmdlist_ia_set_vertex_buffers(0, 1, 1);
        trace_cmdlist_ia_set_index_buffer(true, 57, true);
    }

    #[test]
    fn cmdlist_root_flush_err_and_clear_rt_color_trace_formatters_and_caps() {
        let flush_gfx = format_cmdlist_root_flush_err_trace(
            "graphics",
            "table",
            2,
            "root parameter kind mismatch",
        );
        assert_eq!(
            flush_gfx,
            "[nyxia-d3d12] cmdlist_root_flush_err phase=graphics op=table param=2 reason=root parameter kind mismatch"
        );
        let flush_cs =
            format_cmdlist_root_flush_err_trace("compute", "constants", 0, "device_lost");
        assert_eq!(
            flush_cs,
            "[nyxia-d3d12] cmdlist_root_flush_err phase=compute op=constants param=0 reason=device_lost"
        );
        let clear_col = format_cmdlist_clear_rt_color_trace(true, false);
        assert_eq!(
            clear_col,
            "[nyxia-d3d12] cmdlist_clear_rt_color rgb_nonzero=true alpha_nonzero=false"
        );

        for line in [flush_gfx, flush_cs, clear_col] {
            assert!(!line.contains("0x"), "unexpected address token: {line}");
            assert!(!line.contains('\\'), "unexpected path separator: {line}");
            assert!(!line.contains('/'), "unexpected path separator: {line}");
        }

        let flush_cap = AtomicU32::new(0);
        for _ in 0..CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &flush_cap,
                CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &flush_cap,
            CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP
        ));
        assert_eq!(
            flush_cap.load(Ordering::Relaxed),
            CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP
        );

        let clear_cap = AtomicU32::new(0);
        for _ in 0..CMDLIST_CLEAR_RT_COLOR_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &clear_cap,
                CMDLIST_CLEAR_RT_COLOR_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &clear_cap,
            CMDLIST_CLEAR_RT_COLOR_TRACE_CAP
        ));
        assert_eq!(
            clear_cap.load(Ordering::Relaxed),
            CMDLIST_CLEAR_RT_COLOR_TRACE_CAP
        );

        // Disabled emitters must be safe zero-work no-ops.
        trace_cmdlist_root_flush_err("graphics", "descriptor", 1, "bad_layout");
        trace_cmdlist_clear_rt_color(false, true);
    }

    #[test]
    fn va_translate_miss_trace_formatter_and_cap() {
        let line = format_va_translate_miss_trace("CreateConstantBufferView", "unmapped_va");
        assert_eq!(
            line,
            "[nyxia-d3d12] va_translate_miss op=CreateConstantBufferView reason=unmapped_va"
        );
        let with_span =
            format_va_translate_miss_trace_with_span("IASetVertexBuffers", "import_overlap", 4096);
        assert_eq!(
            with_span,
            "[nyxia-d3d12] va_translate_miss op=IASetVertexBuffers reason=import_overlap span=4096"
        );
        for reason in [
            "zero_va",
            "no_query",
            "unmapped_va",
            "uncommitted",
            "unreadable",
            "no_pinner",
            "no_import_align",
            "unaligned",
            "pin_failed",
            "import_failed",
            "import_overlap",
            "import_unsupported",
        ] {
            let formatted = format_va_translate_miss_trace("CreateConstantBufferView", reason);
            assert!(
                formatted.ends_with(&format!("reason={reason}")),
                "unexpected miss trace line: {formatted}"
            );
            assert!(
                !formatted.contains("0x"),
                "unexpected address token: {formatted}"
            );
            assert!(
                !formatted.contains('\\'),
                "unexpected path separator: {formatted}"
            );
            assert!(
                !formatted.contains('/'),
                "unexpected path separator: {formatted}"
            );
        }

        let cap = AtomicU32::new(0);
        for _ in 0..VA_TRANSLATE_MISS_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &cap,
                VA_TRANSLATE_MISS_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &cap,
            VA_TRANSLATE_MISS_TRACE_CAP
        ));
        assert_eq!(cap.load(Ordering::Relaxed), VA_TRANSLATE_MISS_TRACE_CAP);

        // Disabled emitters must be safe zero-work no-ops.
        trace_va_translate_miss("SetRootDescriptor", "zero_va");
        trace_va_translate_miss_with_span("IASetVertexBuffers", "zero_va", 64);
    }

    #[test]
    fn cmdlist_draw_diag_formatter_cap_and_privacy() {
        let instanced = DrawDiagInfo {
            kind: "instanced",
            ordinal: 1,
            count: 3,
            instance_count: 1,
            first: 0,
            base_vertex: 0,
            has_pipeline: true,
            has_root_sig: true,
            rtv_count: 1,
            has_dsv: false,
            vb_slot_mask: 0x0,
            has_ib: false,
            viewport_count: 1,
            scissor_count: 1,
            root_constants_count: 1,
            root_descriptors_count: 2,
            root_tables_count: 3,
            first_rtv_dims: Some((1920, 1080)),
            cull: "back",
            front_ccw: true,
            depth_test: true,
            stencil_test: true,
            stencil_ref: 7,
            blend0: true,
            wmask0: 0x7,
            int_vfmt: true,
            raw_topo: 4,
            vp0: Some((10, 20, 1920, 1080)),
            sc0: Some((0, 0, 1920, 1080)),
            rtv0_tex_id: Some(42),
        };
        let inst_line = format_cmdlist_draw_diag(&instanced);
        assert_eq!(
            inst_line,
            "[nyxia-d3d12] cmdlist_draw ordinal=1 kind=instanced count=3 instances=1 first=0 base_vertex=0 pso=true root_sig=true rtvs=1 dsv=false vbs=0x0 ib=false vp=1 sc=1 roots={const=1,desc=2,tbl=3} cull=back front_ccw=true depth_test=true stencil_test=true stencil_ref=7 blend0=true wmask0=0x7 int_vfmt=true raw_topo=4 rtv0=1920x1080 vp0=10,20,1920x1080 sc0=0,0,1920x1080 rtv0_tex=42"
        );

        let indexed = DrawDiagInfo {
            kind: "indexed",
            ordinal: 42,
            count: 36,
            instance_count: 4,
            first: 12,
            base_vertex: -5,
            has_pipeline: false,
            has_root_sig: false,
            rtv_count: 0,
            has_dsv: true,
            vb_slot_mask: 0x5,
            has_ib: true,
            viewport_count: 0,
            scissor_count: 2,
            root_constants_count: 0,
            root_descriptors_count: 0,
            root_tables_count: 0,
            first_rtv_dims: None,
            cull: "none",
            front_ccw: false,
            depth_test: false,
            stencil_test: false,
            stencil_ref: 0,
            blend0: false,
            wmask0: 0x0,
            int_vfmt: false,
            raw_topo: 17,
            vp0: None,
            sc0: None,
            rtv0_tex_id: None,
        };
        let idx_line = format_cmdlist_draw_diag(&indexed);
        assert_eq!(
            idx_line,
            "[nyxia-d3d12] cmdlist_draw ordinal=42 kind=indexed count=36 instances=4 first=12 base_vertex=-5 pso=false root_sig=false rtvs=0 dsv=true vbs=0x5 ib=true vp=0 sc=2 roots={const=0,desc=0,tbl=0} cull=none front_ccw=false depth_test=false stencil_test=false stencil_ref=0 blend0=false wmask0=0x0 int_vfmt=false raw_topo=17"
        );

        for line in [&inst_line, &idx_line] {
            assert!(!line.contains('\\'), "unexpected path separator: {line}");
            assert!(!line.contains('/'), "unexpected path separator: {line}");
            assert!(
                line.split_whitespace().all(|tok| {
                    tok.starts_with("vbs=0x")
                        || tok.starts_with("wmask0=0x")
                        || !tok.starts_with("0x")
                }),
                "only bitmasks may use hex prefix: {line}"
            );
            assert!(
                line.split_whitespace()
                    .filter(|tok| tok.contains("=0x"))
                    .all(|tok| tok.starts_with("vbs=0x") || tok.starts_with("wmask0=0x")),
                "only vbs/wmask0 bitmasks may use =0x prefix: {line}"
            );
        }

        // Verify emitter stops emitting after MAX_CMDLIST_DRAW_DIAG_LINES (64) in initial window.
        let counter = AtomicU32::new(0);
        let mut emitted = Vec::new();
        for i in 0..(MAX_CMDLIST_DRAW_DIAG_LINES + 16) {
            let mut info = instanced;
            info.ordinal = (i + 1) as u64;
            emit_cmdlist_draw_diag_with(&counter, &info, |line| emitted.push(line));
        }
        assert_eq!(emitted.len(), MAX_CMDLIST_DRAW_DIAG_LINES);
        assert_eq!(
            counter.load(Ordering::Relaxed),
            MAX_CMDLIST_DRAW_DIAG_LINES as u32
        );
        assert!(emitted[0].contains("ordinal=1 "));
        assert!(emitted[MAX_CMDLIST_DRAW_DIAG_LINES - 1].contains("ordinal=64 "));

        // Verify steady-state sample windows (1000..=1016, 5000..=5016, 15000..=15016) emit while
        // all surrounding ordinals are skipped.
        let steady_counter = AtomicU32::new(0);
        let mut steady_emitted = Vec::new();
        for ordinal in [
            0u64, 1, 64, 65, 999, 1000, 1008, 1016, 1017, 4999, 5000, 5016, 5017, 14999, 15000,
            15016, 15017, 50000,
        ] {
            let mut info = instanced;
            info.ordinal = ordinal;
            emit_cmdlist_draw_diag_with(&steady_counter, &info, |line| steady_emitted.push(line));
        }
        let got_ordinals: Vec<u64> = steady_emitted
            .iter()
            .map(|line| {
                line.split_whitespace()
                    .find_map(|tok| tok.strip_prefix("ordinal="))
                    .expect("ordinal token")
                    .parse::<u64>()
                    .expect("ordinal u64")
            })
            .collect();
        assert_eq!(
            got_ordinals,
            vec![0, 1, 64, 1000, 1008, 1016, 5000, 5016, 15000, 15016]
        );

        // Full sweep across all windows matches exact total budget (64 + 3 * 17 = 115).
        let full_counter = AtomicU32::new(0);
        let mut full_count = 0usize;
        for ordinal in 1u64..=16_000 {
            let mut info = instanced;
            info.ordinal = ordinal;
            emit_cmdlist_draw_diag_with(&full_counter, &info, |_| full_count += 1);
        }
        assert_eq!(full_count, MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES as usize);
        assert_eq!(
            full_counter.load(Ordering::Relaxed),
            MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES
        );

        // Disabled emitter must be a safe zero-work no-op.
        trace_cmdlist_draw_diag(&indexed);

        // cmdlist_topo_fallback: format + cap 32.
        let topo_counter = AtomicU32::new(0);
        let mut topo_emitted = Vec::new();
        for _ in 0..(MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES + 5) {
            emit_cmdlist_topo_fallback_with(&topo_counter, 17, "no_readable_vb", |l| {
                topo_emitted.push(l);
            });
        }
        assert_eq!(
            topo_emitted.len(),
            MAX_CMDLIST_TOPO_FALLBACK_TRACE_LINES as usize
        );
        assert_eq!(
            topo_emitted[0],
            "[nyxia-d3d12] cmdlist_topo_fallback topo=17 reason=no_readable_vb"
        );
        trace_cmdlist_topo_fallback(17, "no_readable_vb");

        // xbox_uma_tex_flush: format + cap 32.
        let uma_counter = AtomicU32::new(0);
        let mut uma_emitted = Vec::new();
        for _ in 0..(MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES + 5) {
            emit_xbox_uma_tex_flush_with(&uma_counter, 99, 64, 32, 28, 8192, true, |l| {
                uma_emitted.push(l);
            });
        }
        assert_eq!(
            uma_emitted.len(),
            MAX_XBOX_UMA_TEX_FLUSH_TRACE_LINES as usize
        );
        assert_eq!(
            uma_emitted[0],
            "[nyxia-d3d12] xbox_uma_tex_flush tex_id=99 dims=64x32 fmt=28 bytes=8192 inline=true"
        );
        trace_xbox_uma_tex_flush(99, 64, 32, 28, 8192, true);
    }

    #[test]
    fn cmdlist_dispatch_diag_and_uma_overlap_fallback_trace() {
        let info = DispatchDiagInfo {
            ordinal: 1,
            x: 8,
            y: 4,
            z: 2,
            has_pipeline: true,
            has_root_sig: true,
            root_constants_count: 1,
            root_descriptors_count: 2,
            root_tables_count: 3,
        };
        let line = format_cmdlist_dispatch_diag(&info);
        assert_eq!(
            line,
            "[nyxia-d3d12] cmdlist_dispatch ordinal=1 x=8 y=4 z=2 pso=true root_sig=true roots={const=1,desc=2,tbl=3}"
        );
        assert!(!line.contains('\\') && !line.contains('/'));
        assert!(!line.contains("0x"));

        // Verify exact window predicate: 1..=16, 500..=508, 1500..=1508.
        let counter = AtomicU32::new(0);
        let mut emitted = Vec::new();
        for ordinal in [
            1u64, 16, 17, 499, 500, 504, 508, 509, 1499, 1500, 1508, 1509, 2000,
        ] {
            let mut d = info;
            d.ordinal = ordinal;
            emit_cmdlist_dispatch_diag_with(&counter, &d, |l| emitted.push(l));
        }
        let got: Vec<u64> = emitted
            .iter()
            .map(|l| {
                l.split_whitespace()
                    .find_map(|tok| tok.strip_prefix("ordinal="))
                    .expect("ordinal token")
                    .parse::<u64>()
                    .expect("ordinal u64")
            })
            .collect();
        assert_eq!(got, vec![1, 16, 500, 504, 508, 1500, 1508]);

        // Full sweep across all windows matches exact total budget (16 + 2 * 9 = 34).
        let full_counter = AtomicU32::new(0);
        let mut full_count = 0usize;
        for ordinal in 1u64..=2000 {
            let mut d = info;
            d.ordinal = ordinal;
            emit_cmdlist_dispatch_diag_with(&full_counter, &d, |_| full_count += 1);
        }
        assert_eq!(full_count, MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES as usize);
        assert_eq!(
            full_counter.load(Ordering::Relaxed),
            MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES
        );

        let fb_line = format_uma_overlap_fallback_trace(1_179_648);
        assert_eq!(fb_line, "[nyxia-d3d12] uma_overlap_fallback span=1179648");
        assert!(!fb_line.contains('\\') && !fb_line.contains('/') && !fb_line.contains("0x"));

        // Disabled emitters must be safe zero-work no-ops.
        trace_cmdlist_dispatch_diag(&info);
        trace_uma_overlap_fallback(4096);
    }

    #[test]
    fn sampled_ordinal_and_present_readback_trace_helpers() {
        // clear_rt_color: 0..8, 500..=508, 2000..=2008.
        let clear_ord = AtomicU64::new(0);
        let mut clear_hits = Vec::new();
        for i in 0..=2020u64 {
            if take_sampled_trace_ordinal(
                &clear_ord,
                u64::from(CMDLIST_CLEAR_RT_COLOR_TRACE_CAP),
                CMDLIST_RT_SAMPLE_WINDOWS,
                CMDLIST_RT_MAX_SAMPLE_ORDINAL,
            ) {
                clear_hits.push(i);
            }
        }
        let mut expected_clear: Vec<u64> = (0..8).collect();
        expected_clear.extend(500..=508);
        expected_clear.extend(2000..=2008);
        assert_eq!(clear_hits, expected_clear);
        assert_eq!(
            clear_ord.load(Ordering::Relaxed),
            CMDLIST_RT_MAX_SAMPLE_ORDINAL + 1
        );

        // rt_event: 0..16, 500..=508, 2000..=2008.
        assert!(should_trace_sampled_ordinal(
            15,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(!should_trace_sampled_ordinal(
            16,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(should_trace_sampled_ordinal(
            500,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(should_trace_sampled_ordinal(
            508,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(!should_trace_sampled_ordinal(
            509,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(should_trace_sampled_ordinal(
            2000,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(should_trace_sampled_ordinal(
            2008,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));
        assert!(!should_trace_sampled_ordinal(
            2009,
            u64::from(CMDLIST_TRACE_CAP),
            CMDLIST_RT_SAMPLE_WINDOWS
        ));

        // present_readback sample frames, channel maxima, and privacy format.
        for frame in [0u64, 100, 500, 1000, 2000] {
            assert!(should_trace_present_readback_frame(frame));
        }
        for frame in [1u64, 99, 101, 499, 501, 999, 1001, 1999, 2001] {
            assert!(!should_trace_present_readback_frame(frame));
        }
        assert_eq!(rgba8_max_channels(&[]), (0, 0));
        assert_eq!(
            rgba8_max_channels(&[10, 20, 30, 40, 200, 5, 1, 128]),
            (200, 128)
        );
        assert_eq!(rgba8_max_channels(&[0, 0, 0, 255, 255, 254, 253]), (0, 255));
        assert_eq!(
            rgba8_max_channels(&[255, 0, 0, 255, 1, 2, 3, 4]),
            (255, 255)
        );

        let sample_line = format_present_readback_sample_trace(500, 1920, 1080, 12, 255);
        assert_eq!(
            sample_line,
            "[nyxia-d3d12] present_readback frame=500 dims=1920x1080 max_rgb=12 max_alpha=255"
        );
        let meta_line = format_present_readback_sample_trace_with_meta(
            100,
            1280,
            720,
            240,
            255,
            Some(9),
            Some("RenderTarget"),
        );
        assert_eq!(
            meta_line,
            "[nyxia-d3d12] present_readback frame=100 dims=1280x720 max_rgb=240 max_alpha=255 tex_id=9 state=RenderTarget"
        );
        for line in [&sample_line, &meta_line] {
            assert!(
                line.split_whitespace()
                    .all(|tok| !tok.starts_with("0x") && !tok.contains("=0x")),
                "unexpected address token: {line}"
            );
            assert!(!line.contains('\\'));
            assert!(!line.contains('/'));
        }
        assert_eq!(
            opaque_texture_id(gantry_host_api::TextureId::new(7, 2)),
            (2u64 << 32) | 7u64
        );

        // Disabled emitters must be safe zero-work no-ops.
        trace_present_readback_sample(0, 1, 1, &[255, 128, 64, 255]);
        trace_present_readback_sample_with_meta(
            0,
            1,
            1,
            &[255, 128, 64, 255],
            Some(9),
            Some("RenderTarget"),
        );
    }

    #[test]
    fn format_pso_slow_compile_trace_formats_subgroup_and_counters_without_leaks() {
        let with_subgroup = format_pso_slow_compile_trace(
            7,
            PsoTraceStage::Compute,
            750_000,
            12_345,
            Some(64),
            false,
        );
        assert_eq!(
            with_subgroup,
            "[nyxia-d3d12] pso_slow_compile ordinal=7 stage=compute compile_us=750000 spirv_words=12345 subgroup=64 cache_hit=false"
        );
        assert!(!with_subgroup.contains('\n') && !with_subgroup.contains('\r'));
        assert!(!with_subgroup.contains("0x"));

        let without_subgroup =
            format_pso_slow_compile_trace(8, PsoTraceStage::Compute, 120, 70_000, None, true);
        assert_eq!(
            without_subgroup,
            "[nyxia-d3d12] pso_slow_compile ordinal=8 stage=compute compile_us=120 spirv_words=70000 subgroup=none cache_hit=true"
        );
        assert_eq!(PSO_SLOW_COMPILE_THRESHOLD_US, 500_000);
        assert_eq!(PSO_SLOW_COMPILE_THRESHOLD_WORDS, 65_536);

        // Disabled emitter must be a safe zero-work no-op.
        trace_pso_slow_compile(1, PsoTraceStage::Compute, 999_999, 99_999, Some(64), false);
    }

    #[test]
    fn format_pso_spirv_budget_exceeded_trace_and_cap() {
        let compute = format_pso_spirv_budget_exceeded_trace(
            12,
            PsoTraceStage::Compute,
            1_000_005,
            1_000_000,
        );
        assert_eq!(
            compute,
            "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal=12 stage=compute words=1000005 limit=1000000"
        );
        let vertex = format_pso_spirv_budget_exceeded_trace(13, PsoTraceStage::Vertex, 9, 8);
        assert_eq!(
            vertex,
            "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal=13 stage=vertex words=9 limit=8"
        );
        let pixel = format_pso_spirv_budget_exceeded_trace(14, PsoTraceStage::Pixel, 10, 8);
        assert_eq!(
            pixel,
            "[nyxia-d3d12] pso_spirv_budget_exceeded ordinal=14 stage=pixel words=10 limit=8"
        );
        for line in [&compute, &vertex, &pixel] {
            assert!(!line.contains('\n') && !line.contains('\r'));
            assert!(!line.contains("0x"));
        }

        let cap = AtomicU32::new(0);
        for _ in 0..PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &cap,
                PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &cap,
            PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP
        ));
        assert_eq!(
            cap.load(Ordering::Relaxed),
            PSO_SPIRV_BUDGET_EXCEEDED_TRACE_CAP
        );

        // Disabled emitter must be a safe zero-work no-op.
        trace_pso_spirv_budget_exceeded(1, PsoTraceStage::Compute, 999, 100);
    }

    #[test]
    fn format_create_root_signature_failure_formats_sanitized_summary_and_truncates() {
        use gantry_host_api::descriptor::SamplerDesc;
        use gantry_host_api::pipeline::{StaticSampler, TableRange};

        // Without decoded root signature: detail is sanitized to bounded ASCII printable.
        let decode_line = format_create_root_signature_failure(
            "decode",
            E_INVALIDARG,
            "  bad\nline\r\twith\u{2026}non_ascii  ",
            None,
        );
        assert_eq!(
            decode_line,
            "[nyxia-d3d12] create_root_signature_error stage=decode hr=0x80070057 (E_INVALIDARG) err=bad line with non_ascii"
        );
        assert!(!decode_line.contains('\n') && !decode_line.contains('\r'));
        assert!(decode_line.is_ascii());

        // Overlong detail is bounded.
        let huge = "x".repeat(MAX_ROOT_SIG_ERROR_DETAIL_LEN + 50);
        let bounded = format_create_root_signature_failure("arg", E_INVALIDARG, &huge, None);
        let err_part = bounded.split(" err=").nth(1).expect("err token present");
        assert_eq!(err_part.len(), MAX_ROOT_SIG_ERROR_DETAIL_LEN);

        // Empty/whitespace detail collapses to "none".
        let empty = format_create_root_signature_failure("arg", E_INVALIDARG, " \n\t ", None);
        assert!(empty.ends_with(" err=none"), "unexpected line: {empty}");

        // With decoded root signature covering all parameter kinds and truncation (> 16 params).
        let mut params = vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 1,
            },
            RootParamMeta::Uav {
                shader_register: 2,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ConstantBufferView, 2),
                    TableRange::new(DescriptorKind::ShaderResourceView, 4),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                    TableRange::new(DescriptorKind::Sampler, 3),
                ],
            },
            RootParamMeta::ResourceHeap,
            RootParamMeta::SamplerHeap,
        ];
        // Add 11 more params so total is 18 (16 shown + ",+2").
        for i in 0..11u32 {
            params.push(RootParamMeta::Srv {
                shader_register: 10 + i,
                register_space: 0,
            });
        }
        let nyrs = NyrsRootSignature {
            parameters: params,
            static_samplers: vec![StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            }],
        };
        let host_line = format_create_root_signature_failure(
            "host",
            E_FAIL,
            "overlapping root parameter",
            Some(&nyrs),
        );
        assert!(
            host_line.starts_with(
                "[nyxia-d3d12] create_root_signature_error stage=host hr=0x80004005 (E_FAIL) err=overlapping root parameter params=18 const_dwords=4 root_descs=14 tables=1 ranges=4 heaps=2 static_samplers=1 layout=[const(b0,s0,4),cbv(b1,s0),srv(t0,s1),uav(u2,s0),tbl(r0,s0,[cbv:2,srv:4,uav:1,smp:3]),res_heap,smp_heap,"
            ),
            "unexpected host line: {host_line}"
        );
        assert!(
            host_line.ends_with(",+2]"),
            "unexpected truncation: {host_line}"
        );
        assert!(!host_line.contains('\n') && !host_line.contains('\r'));
        assert!(host_line.is_ascii());
        // Only the formatted HRESULT should carry a hex prefix (zero raw pointers).
        assert_eq!(
            host_line.matches("0x").count(),
            1,
            "unexpected hex token: {host_line}"
        );

        // Table range truncation (> 8 ranges).
        let many_ranges: Vec<TableRange> = (0..10u32)
            .map(|_| TableRange::new(DescriptorKind::ShaderResourceView, 1))
            .collect();
        let table_nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Table {
                shader_register: 3,
                register_space: 2,
                ranges: many_ranges,
            }],
            static_samplers: Vec::new(),
        };
        let table_line =
            format_create_root_signature_failure("com", E_FAIL, "com_err", Some(&table_nyrs));
        assert!(
            table_line.ends_with(
                "layout=[tbl(r3,s2,[srv:1,srv:1,srv:1,srv:1,srv:1,srv:1,srv:1,srv:1,+2])]"
            ),
            "unexpected table truncation: {table_line}"
        );

        let cap = AtomicU32::new(0);
        for _ in 0..CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &cap,
                CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &cap,
            CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP
        ));
        assert_eq!(
            cap.load(Ordering::Relaxed),
            CREATE_ROOT_SIGNATURE_ERROR_TRACE_CAP
        );

        // Disabled emitter must be a safe zero-work no-op.
        trace_create_root_signature_failure("host", E_FAIL, "ignored", Some(&nyrs));
    }

    #[test]
    fn format_create_resource_failure_covers_all_fields_and_omits_raw_addresses() {
        use gantry_host_api::GpuError;
        use gantry_host_api::resource::MemoryClass;

        let rd = D3D12_RESOURCE_DESC {
            dimension: 3,
            alignment: 0x10000,
            width: 512,
            height: 256,
            depth_or_array_size: 4,
            mip_levels: 3,
            format: 28,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 4,
                quality: 2,
            },
            layout: 0,
            flags: 0x5,
        };
        let hp = D3D12_HEAP_PROPERTIES {
            ty: 1,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };

        let committed_diag = CreateResourceFailureDiag {
            method: "CreateCommittedResource3",
            slot: 76,
            stage: "host_create_texture_failed",
            hr: E_OUTOFMEMORY,
            desc: Some(rd),
            initial: Some(ResourceInitialSpecDiag::Layout(3)),
            clear_present: true,
            protected_present: false,
            castable_formats: 2,
            heap: Some(ResourceHeapDiag::Committed {
                props: hp,
                flags: 0x40,
            }),
            footprint_bytes: Some(1_048_576),
            alloc_align: Some(65_536),
            memory_class: Some(MemoryClass::Device),
            host_error: Some(GpuError::InvalidArgument("bad \"extent\"\nnext")),
        };
        let committed_line = format_create_resource_failure(&committed_diag);
        assert_eq!(
            committed_line,
            "[nyxia-d3d12] create_resource_error method=CreateCommittedResource3 slot=76 stage=host_create_texture_failed hr=0x8007000e (E_OUTOFMEMORY) desc={dim=3, width=512, height=256, depthOrArray=4, mips=3, format=28, sampleCount=4, sampleQuality=2, layout=0, flags=0x5, align=0x10000} initialLayout=3 clear=present protected=null castableFormats=2 heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1, heapFlags=0x40} footprintBytes=1048576 allocAlign=65536 memoryClass=Device hostError=InvalidArgument(\"bad 'extent' next\")"
        );

        let placed_diag = CreateResourceFailureDiag {
            method: "CreatePlacedResource2",
            slot: 77,
            stage: "heap_offset_invalid",
            hr: E_INVALIDARG,
            desc: Some(rd),
            initial: Some(ResourceInitialSpecDiag::State(0x8)),
            clear_present: false,
            protected_present: false,
            castable_formats: 0,
            heap: Some(ResourceHeapDiag::Placed {
                heap_type: 1,
                heap_flags: 0x40,
                heap_size: 0x20_0000,
                heap_offset: 0x1_0000,
                memory_class: MemoryClass::Device,
            }),
            footprint_bytes: Some(0x10_0000),
            alloc_align: Some(0x1_0000),
            memory_class: Some(MemoryClass::Device),
            host_error: Some(GpuError::Unsupported("placed aliasing")),
        };
        let placed_line = format_create_resource_failure(&placed_diag);
        assert!(placed_line.contains("initialState=0x8"), "{placed_line}");
        assert!(
            placed_line.contains(
                "heap={heapType=1, heapFlags=0x40, heapSize=0x200000, heapOffset=0x10000, memoryClass=Device}"
            ),
            "{placed_line}"
        );
        assert!(
            placed_line.contains("hostError=Unsupported(\"placed aliasing\")"),
            "{placed_line}"
        );

        let xbox_diag = CreateResourceFailureDiag {
            method: "XboxCreatePlacedResourceX",
            slot: 133,
            stage: "host_map_failed",
            hr: E_FAIL,
            desc: Some(rd),
            initial: Some(ResourceInitialSpecDiag::Layout(0)),
            clear_present: false,
            protected_present: false,
            castable_formats: 0,
            heap: Some(ResourceHeapDiag::XboxPlacedX {
                memory_class: MemoryClass::Upload,
                location_present: true,
            }),
            footprint_bytes: None,
            alloc_align: None,
            memory_class: Some(MemoryClass::Upload),
            host_error: Some(GpuError::DeviceLost),
        };
        let xbox_line = format_create_resource_failure(&xbox_diag);
        assert!(
            xbox_line.contains("heap={memoryClass=Upload, locationPresent=true}"),
            "{xbox_line}"
        );
        assert!(xbox_line.contains("hostError=DeviceLost"), "{xbox_line}");
        assert!(!xbox_line.contains("this="), "{xbox_line}");
        assert!(!xbox_line.contains("location=0x"), "{xbox_line}");

        // Verify all fixed GpuError variants format cleanly.
        assert_eq!(
            format_gpu_error_summary(GpuError::OutOfMemory),
            "OutOfMemory"
        );
        assert_eq!(
            format_gpu_error_summary(GpuError::InvalidHandle),
            "InvalidHandle"
        );
        assert_eq!(format_gpu_error_summary(GpuError::OutOfRange), "OutOfRange");
        assert_eq!(format_gpu_error_summary(GpuError::Timeout), "Timeout");
        assert_eq!(
            format_gpu_error_summary(GpuError::SurfaceLost),
            "SurfaceLost"
        );
        assert_eq!(format_gpu_error_summary(GpuError::OutOfDate), "OutOfDate");
    }

    #[test]
    fn create_resource_error_trace_budget_and_disabled_noop() {
        assert_eq!(CREATE_RESOURCE_ERROR_TRACE_CAP, 256);
        let cap = AtomicU32::new(0);
        for _ in 0..CREATE_RESOURCE_ERROR_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &cap,
                CREATE_RESOURCE_ERROR_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &cap,
            CREATE_RESOURCE_ERROR_TRACE_CAP
        ));
        assert_eq!(cap.load(Ordering::Relaxed), CREATE_RESOURCE_ERROR_TRACE_CAP);

        let success = CreateResourceFailureDiag::new("CreateCommittedResource", 27, "ok", S_OK);
        let probe = CreateResourceFailureDiag::new("CreateReservedResource2", 78, "probe", S_FALSE);
        let failure =
            CreateResourceFailureDiag::new("CreateReservedResource", 30, "stub_notimpl", E_NOTIMPL);
        let (_, captured) = with_captured_create_resource_failures(|| {
            trace_create_resource_failure(&success);
            trace_create_resource_failure(&probe);
            trace_create_resource_failure(&failure);
        });
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].stage, "stub_notimpl");
        assert_eq!(captured[0].slot, 30);
    }

    #[test]
    fn depth_uav_view_formatter_privacy_and_fields() {
        let diag = DepthUavViewDiag {
            slot: 18,
            method: "CreateShaderResourceView",
            res_dxgi_fmt: DXGI_FORMAT_R16_TYPELESS,
            res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            res_width: 1280,
            res_height: 720,
            res_depth_or_array: 1,
            res_mips: 4,
            view_dim: 4,
            view_dxgi_fmt: 56, // R16_UNORM
            resolved_fmt: "R16Unorm",
            base_mip: 1,
            mip_count: 3,
            base_layer: 0,
            layer_count: 1,
            status: "ok",
            backing: None,
        };
        let line = format_depth_uav_view(&diag);
        assert_eq!(
            line,
            "[nyxia-d3d12] depth_uav_view slot=18 method=CreateShaderResourceView res_dxgi_fmt=53 res_flags=6 res_dims=1280x720x1 mips=4 view_dim=4 view_dxgi_fmt=56 resolved_fmt=R16Unorm base_mip=1 mip_count=3 base_layer=0 layer_count=1 status=ok"
        );
        // Check no hex address prefix (`0x` not preceded by a dimension digit like `1280x720`).
        let has_hex_prefix = line
            .match_indices("0x")
            .any(|(i, _)| i == 0 || !line.as_bytes()[i - 1].is_ascii_digit());
        assert!(!has_hex_prefix, "{line}");
        assert!(!line.contains("this="), "{line}");
        assert!(!line.contains("dest="), "{line}");
        assert!(!line.contains("va="), "{line}");
        assert!(!line.contains("counterVa="), "{line}");
    }

    #[test]
    fn depth_uav_sync_formatter_privacy_and_fields() {
        let transition = DepthUavSyncDiag {
            op: "ResourceBarrierTransition",
            res_dxgi_fmt: DXGI_FORMAT_R32_TYPELESS,
            res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            before: resource_state_name(ResourceState::DepthStencilWrite),
            after: resource_state_name(ResourceState::UnorderedAccess),
            before_raw: 0x10,
            after_raw: 0x8,
            sync_dir: classify_depth_uav_sync_dir(
                ResourceState::DepthStencilWrite,
                ResourceState::UnorderedAccess,
            ),
        };
        let t_line = format_depth_uav_sync_op(&transition);
        assert_eq!(
            t_line,
            "[nyxia-d3d12] depth_uav_sync op=ResourceBarrierTransition res_dxgi_fmt=39 res_flags=6 subresource=all before=DepthStencilWrite after=UnorderedAccess before_raw=16 after_raw=8 sync_dir=depth_to_uav"
        );
        assert!(!t_line.contains("0x"), "{t_line}");
        assert!(!t_line.contains("this="), "{t_line}");

        let clear = DepthUavSyncDiag {
            op: "ClearDepthStencilView",
            res_dxgi_fmt: DXGI_FORMAT_R16_TYPELESS,
            res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            subresource: 2,
            before: "DepthStencilWrite",
            after: "DepthStencilWrite",
            before_raw: 1,
            after_raw: 0,
            sync_dir: "clear_dsv",
        };
        let c_line = format_depth_uav_sync_op(&clear);
        assert!(c_line.contains("subresource=2"), "{c_line}");
        assert!(c_line.contains("sync_dir=clear_dsv"), "{c_line}");
        assert!(!c_line.contains("0x"), "{c_line}");
    }

    #[test]
    fn depth_uav_predicates_and_sync_dir() {
        assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_R16_TYPELESS));
        assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_R32_TYPELESS));
        assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_R24G8_TYPELESS));
        assert!(is_typeless_or_depth_dxgi_format(
            DXGI_FORMAT_R32G8X24_TYPELESS
        ));
        assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_D16_UNORM));
        assert!(is_typeless_or_depth_dxgi_format(
            DXGI_FORMAT_D24_UNORM_S8_UINT
        ));
        assert!(is_typeless_or_depth_dxgi_format(DXGI_FORMAT_D32_FLOAT));
        assert!(is_typeless_or_depth_dxgi_format(
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        ));
        assert!(is_typeless_or_depth_dxgi_format(
            DXGI_FORMAT_D16_UNORM_S8_UINT
        ));
        assert!(is_typeless_or_depth_dxgi_format(
            DXGI_FORMAT_R16_UNORM_X8_TYPELESS
        ));
        assert!(is_typeless_or_depth_dxgi_format(
            DXGI_FORMAT_X16_TYPELESS_G8_UINT
        ));
        assert!(!is_typeless_or_depth_dxgi_format(28)); // R8G8B8A8_UNORM

        assert!(is_depth_or_typeless_texture(DXGI_FORMAT_R16_TYPELESS, 0));
        assert!(is_depth_or_typeless_texture(
            28,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        ));
        assert!(!is_depth_or_typeless_texture(
            28,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        ));

        assert!(is_depth_uav_sync_target(
            DXGI_FORMAT_R16_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        ));
        assert!(is_depth_uav_sync_target(
            28,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        ));
        assert!(!is_depth_uav_sync_target(
            DXGI_FORMAT_R16_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        ));
        assert!(!is_depth_uav_sync_target(
            28,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        ));

        // Pure-depth resources emit for depth-state transitions; UAV-only color resources do not.
        assert!(should_trace_depth_uav_transition(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ResourceState::DepthStencilWrite,
            ResourceState::ShaderResource
        ));
        assert!(should_trace_depth_uav_transition(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ResourceState::Common,
            ResourceState::DepthStencilWrite
        ));
        assert!(!should_trace_depth_uav_transition(
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ResourceState::Common,
            ResourceState::ShaderResource
        ));
        assert!(!should_trace_depth_uav_transition(
            28,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ResourceState::UnorderedAccess,
            ResourceState::ShaderResource
        ));

        assert_eq!(
            classify_depth_uav_sync_dir(
                ResourceState::UnorderedAccess,
                ResourceState::DepthStencilRead
            ),
            "uav_to_depth"
        );
        assert_eq!(
            classify_depth_uav_sync_dir(
                ResourceState::DepthStencilWrite,
                ResourceState::ShaderResource
            ),
            "depth_to_srv"
        );
        assert_eq!(
            classify_depth_uav_sync_dir(
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess
            ),
            "uav_barrier"
        );
    }

    #[test]
    fn depth_uav_trace_caps_independent_and_disabled_noop() {
        assert_eq!(DEPTH_UAV_VIEW_TRACE_CAP, 256);
        assert_eq!(DEPTH_UAV_VIEW_ERROR_TRACE_CAP, 256);
        assert_eq!(DEPTH_UAV_SYNC_TRACE_CAP, 256);

        let view_ok_cap = AtomicU32::new(0);
        let view_err_cap = AtomicU32::new(0);
        let sync_cap = AtomicU32::new(0);
        let other_cap = AtomicU32::new(0);

        for _ in 0..64 {
            assert!(take_saturating_trace_budget(&other_cap, 64));
        }
        assert!(!take_saturating_trace_budget(&other_cap, 64));

        // Exhausting the 256-entry ok budget must not silence failed view diagnostics.
        for _ in 0..DEPTH_UAV_VIEW_TRACE_CAP {
            assert!(take_depth_uav_view_budget(
                "ok",
                &view_ok_cap,
                &view_err_cap
            ));
        }
        assert!(!take_depth_uav_view_budget(
            "ok",
            &view_ok_cap,
            &view_err_cap
        ));
        assert_eq!(
            view_ok_cap.load(Ordering::Relaxed),
            DEPTH_UAV_VIEW_TRACE_CAP
        );
        for _ in 0..DEPTH_UAV_VIEW_ERROR_TRACE_CAP {
            assert!(take_depth_uav_view_budget(
                "unsupported_format",
                &view_ok_cap,
                &view_err_cap
            ));
        }
        assert!(!take_depth_uav_view_budget(
            "host_view_failed",
            &view_ok_cap,
            &view_err_cap
        ));
        assert_eq!(
            view_err_cap.load(Ordering::Relaxed),
            DEPTH_UAV_VIEW_ERROR_TRACE_CAP
        );

        for _ in 0..DEPTH_UAV_SYNC_TRACE_CAP {
            assert!(take_saturating_trace_budget(
                &sync_cap,
                DEPTH_UAV_SYNC_TRACE_CAP
            ));
        }
        assert!(!take_saturating_trace_budget(
            &sync_cap,
            DEPTH_UAV_SYNC_TRACE_CAP
        ));
        assert_eq!(sync_cap.load(Ordering::Relaxed), DEPTH_UAV_SYNC_TRACE_CAP);

        let sample_view = DepthUavViewDiag {
            slot: 21,
            method: "CreateDepthStencilView",
            res_dxgi_fmt: DXGI_FORMAT_R32_TYPELESS,
            res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            res_width: 64,
            res_height: 64,
            res_depth_or_array: 1,
            res_mips: 1,
            view_dim: 3,
            view_dxgi_fmt: DXGI_FORMAT_D32_FLOAT,
            resolved_fmt: "D32Float",
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            status: "ok",
            backing: None,
        };
        let sample_sync = DepthUavSyncDiag {
            op: "ResourceBarrierUav",
            res_dxgi_fmt: DXGI_FORMAT_R32_TYPELESS,
            res_flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            before: "UnorderedAccess",
            after: "UnorderedAccess",
            before_raw: 0,
            after_raw: 0,
            sync_dir: "uav_barrier",
        };
        // Smoke-check emitter calls succeed cleanly in default (disabled) test env.
        trace_depth_uav_view(&sample_view);
        trace_depth_uav_sync_op(&sample_sync);
    }

    #[test]
    fn srv_x_inline_meta_and_frame_graph_traces_format_and_cap() {
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: 28,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_mips: 2,
            structure_byte_stride: 0,
            flags: 0,
            gpu_virtual_address: 0x3000_0000,
            ..Default::default()
        };
        let meta = XboxCreateSrvXInlineMeta {
            inline: true,
            layout: 1,
            uploaded: 512,
        };
        let with_meta = format_xbox_create_shader_resource_view_x_trace_with_meta(
            std::ptr::null_mut(),
            Some(&srv_desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
            "written",
            S_OK,
            Some(meta),
        );
        assert!(with_meta.contains("inline=true"));
        assert!(with_meta.contains("layout=1"));
        assert!(with_meta.contains("uploaded=512"));
        assert!(with_meta.contains("status=written"));

        let without_meta = format_xbox_create_shader_resource_view_x_trace(
            std::ptr::null_mut(),
            Some(&srv_desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
            "written",
            S_OK,
        );
        assert!(!without_meta.contains("inline="));
        let none_desc = format_xbox_create_shader_resource_view_x_trace_with_meta(
            std::ptr::null_mut(),
            None,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
            "skipped-null-desc",
            S_OK,
            Some(meta),
        );
        assert!(none_desc.contains("desc=none"));

        // cmdlist_copy: format + sampled windows 0..16 and 500..=508 (25 total).
        let copy_line =
            format_cmdlist_copy_trace("CopyTextureRegion", "buf_to_tex", 11, 22, 64, 32, 1);
        assert_eq!(
            copy_line,
            "[nyxia-d3d12] cmdlist_copy op=CopyTextureRegion kind=buf_to_tex src_id=11 dst_id=22 dims=64x32x1"
        );
        let copy_ordinal = AtomicU64::new(0);
        let mut copy_emitted = 0usize;
        for _ in 0..600 {
            emit_cmdlist_copy_trace_with(
                &copy_ordinal,
                "CopyResource",
                "tex_to_tex",
                1,
                2,
                8,
                8,
                1,
                |_| copy_emitted += 1,
            );
        }
        assert_eq!(copy_emitted, 16 + 9);

        // cmdlist_set_pso_null: format + cap 16.
        let pso_null = format_cmdlist_set_pso_null_trace(true);
        let pso_non_live = format_cmdlist_set_pso_null_trace(false);
        assert_eq!(pso_null, "[nyxia-d3d12] cmdlist_set_pso_null reason=null");
        assert_eq!(
            pso_non_live,
            "[nyxia-d3d12] cmdlist_set_pso_null reason=non_live"
        );
        let pso_null_counter = AtomicU32::new(0);
        let mut pso_null_emitted = 0usize;
        for _ in 0..32 {
            emit_cmdlist_set_pso_null_with(&pso_null_counter, true, |_| pso_null_emitted += 1);
        }
        assert_eq!(
            pso_null_emitted,
            MAX_CMDLIST_SET_PSO_NULL_TRACE_LINES as usize
        );

        // pso_host_err_detail: format + cap 32.
        let detail = PsoHostErrDetail {
            ordinal: 7,
            vs_sg: Some(32),
            ps_sg: None,
            rt_formats: &["R8G8B8A8Unorm", "R16G16B16A16Float"],
            dsv_format: Some("D32Float"),
            err: "unsupported",
        };
        let detail_line = format_pso_host_err_detail_trace(&detail);
        assert_eq!(
            detail_line,
            "[nyxia-d3d12] pso_host_err_detail ordinal=7 vs_sg=32 ps_sg=none rts=2:[R8G8B8A8Unorm,R16G16B16A16Float] dsv=D32Float err=unsupported"
        );
        let empty_detail = format_pso_host_err_detail_trace(&PsoHostErrDetail {
            ordinal: 8,
            vs_sg: None,
            ps_sg: Some(64),
            rt_formats: &[],
            dsv_format: None,
            err: "invalid_argument",
        });
        assert_eq!(
            empty_detail,
            "[nyxia-d3d12] pso_host_err_detail ordinal=8 vs_sg=none ps_sg=64 rts=0:[] dsv=none err=invalid_argument"
        );
        let detail_seen = Mutex::new(HashSet::new());
        let mut detail_emitted = 0usize;
        // Repeated identical signatures emit only once and never starve distinct ones.
        for _ in 0..48 {
            emit_pso_host_err_detail_with(&detail_seen, &detail, |_| detail_emitted += 1);
        }
        assert_eq!(detail_emitted, 1);
        emit_pso_host_err_detail_with(
            &detail_seen,
            &PsoHostErrDetail {
                ordinal: 8,
                vs_sg: None,
                ps_sg: Some(64),
                rt_formats: &[],
                dsv_format: None,
                err: "invalid_argument",
            },
            |_| detail_emitted += 1,
        );
        assert_eq!(detail_emitted, 2);
        // Distinct signatures cap at MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS (64).
        let cap_seen = Mutex::new(HashSet::new());
        let mut cap_emitted = 0usize;
        for sg in 0..(MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS as u32 + 16) {
            let d = PsoHostErrDetail {
                ordinal: u64::from(sg),
                vs_sg: Some(sg),
                ps_sg: None,
                rt_formats: &["R8G8B8A8Unorm"],
                dsv_format: None,
                err: "unsupported",
            };
            emit_pso_host_err_detail_with(&cap_seen, &d, |_| cap_emitted += 1);
        }
        assert_eq!(cap_emitted, MAX_PSO_HOST_ERR_DETAIL_TRACE_SIGS);

        // pso_stream_reject: format + dedup by (reason, subobject_type, mask, hr) + cap 64.
        let r_bounds = PsoStreamRejectDetail {
            slot: 86,
            reason: "unsupported_depth_bounds",
            subobject_type: Some(20),
            mask: 0x100001,
            ds1_bounds: true,
            ib_cut: 0,
            rts_count: 1,
            rejected_topo: None,
            hr: E_NOTIMPL,
        };
        let r_bounds_line = format_pso_stream_reject_trace(&r_bounds);
        assert_eq!(
            r_bounds_line,
            "[nyxia-d3d12] pso_stream_reject slot=86 reason=unsupported_depth_bounds subobj=20 mask=0x100001 ds1_bounds=true ib_cut=0 rts=1 hr=0x80004001 (E_NOTIMPL)"
        );
        let r_ib = PsoStreamRejectDetail {
            slot: 47,
            reason: "unsupported_ib_strip_cut",
            subobject_type: Some(9),
            mask: 0x201,
            ds1_bounds: false,
            ib_cut: 2,
            rts_count: 2,
            rejected_topo: None,
            hr: E_NOTIMPL,
        };
        let r_ib_line = format_pso_stream_reject_trace(&r_ib);
        assert_eq!(
            r_ib_line,
            "[nyxia-d3d12] pso_stream_reject slot=47 reason=unsupported_ib_strip_cut subobj=9 mask=0x201 ds1_bounds=false ib_cut=2 rts=2 hr=0x80004001 (E_NOTIMPL)"
        );
        let r_unk = PsoStreamRejectDetail {
            slot: 86,
            reason: "unknown_subobject",
            subobject_type: Some(23),
            mask: 0x1,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: 0,
            rejected_topo: None,
            hr: E_INVALIDARG,
        };
        let r_unk_line = format_pso_stream_reject_trace(&r_unk);
        assert_eq!(
            r_unk_line,
            "[nyxia-d3d12] pso_stream_reject slot=86 reason=unknown_subobject subobj=23 mask=0x1 ds1_bounds=false ib_cut=0 rts=0 hr=0x80070057 (E_INVALIDARG)"
        );
        let r_missing_ps = PsoStreamRejectDetail {
            slot: 10,
            reason: "missing_ps",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: 1,
            rejected_topo: None,
            hr: E_INVALIDARG,
        };
        let r_missing_ps_line = format_pso_stream_reject_trace(&r_missing_ps);
        assert_eq!(
            r_missing_ps_line,
            "[nyxia-d3d12] pso_stream_reject slot=10 reason=missing_ps subobj=none mask=0x0 ds1_bounds=false ib_cut=0 rts=1 hr=0x80070057 (E_INVALIDARG)"
        );
        let r_topo_19 = PsoStreamRejectDetail {
            slot: 47,
            reason: "invalid_desc",
            subobject_type: Some(14),
            mask: 0x4000,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: 0,
            rejected_topo: Some(19),
            hr: E_INVALIDARG,
        };
        assert_eq!(
            format_pso_stream_reject_trace(&r_topo_19),
            "[nyxia-d3d12] pso_stream_reject slot=47 reason=invalid_desc subobj=14 mask=0x4000 ds1_bounds=false ib_cut=0 rts=0 hr=0x80070057 (E_INVALIDARG) topo=19"
        );
        let r_topo_32 = PsoStreamRejectDetail {
            rejected_topo: Some(32),
            ..r_topo_19
        };
        let reject_seen = Mutex::new(HashSet::new());
        let mut reject_emitted = 0usize;
        for _ in 0..10 {
            emit_pso_stream_reject_with(&reject_seen, &r_bounds, |_| reject_emitted += 1);
        }
        assert_eq!(reject_emitted, 1);
        for d in [&r_ib, &r_unk, &r_missing_ps, &r_topo_19, &r_topo_32] {
            emit_pso_stream_reject_with(&reject_seen, d, |_| reject_emitted += 1);
        }
        assert_eq!(reject_emitted, 6);
        let reject_cap_seen = Mutex::new(HashSet::new());
        let mut reject_cap_emitted = 0usize;
        for mask in 0..(MAX_PSO_STREAM_REJECT_TRACE_SIGS as u32 + 16) {
            let d = PsoStreamRejectDetail {
                slot: 47,
                reason: "unsupported_subobject",
                subobject_type: Some(15),
                mask,
                ds1_bounds: false,
                ib_cut: 0,
                rts_count: 0,
                rejected_topo: None,
                hr: E_NOTIMPL,
            };
            emit_pso_stream_reject_with(&reject_cap_seen, &d, |_| reject_cap_emitted += 1);
        }
        assert_eq!(reject_cap_emitted, MAX_PSO_STREAM_REJECT_TRACE_SIGS);

        // cmdlist_stub: format + cap 8.
        assert_eq!(
            format_cmdlist_stub_trace("ExecuteBundle"),
            "[nyxia-d3d12] cmdlist_stub op=ExecuteBundle"
        );
        assert_eq!(
            format_cmdlist_stub_trace("SetPredication"),
            "[nyxia-d3d12] cmdlist_stub op=SetPredication"
        );
        let stub_counter = AtomicU32::new(0);
        let mut stub_emitted = 0usize;
        for _ in 0..20 {
            emit_cmdlist_stub_with(&stub_counter, "ExecuteBundle", |_| stub_emitted += 1);
        }
        assert_eq!(stub_emitted, MAX_CMDLIST_STUB_TRACE_LINES as usize);

        // diag_rtv_readback: format check.
        let diag_line = format_diag_rtv_readback_trace(
            500,
            gantry_host_api::TextureId::new(42, 0),
            1280,
            720,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            ResourceState::ShaderResource,
            255,
            128,
            42,
        );
        assert_eq!(
            diag_line,
            "[nyxia-d3d12] diag_rtv_readback frame=500 tex_id=42 dims=1280x720 fmt=R8G8B8A8Unorm state=ShaderResource max_rgb=255 max_alpha=128 nonzero_px=42"
        );
        assert!(
            diag_line
                .split_whitespace()
                .all(|tok| !tok.contains("=0x") && !tok.starts_with("0x"))
        );
        assert!(!r_missing_ps_line.contains('\\'));
        assert!(!r_bounds_line.contains('/'));

        // cmdlist_barrier_tex: format + sampled windows 0..16 and 500..=508 (25 total).
        let tex_id = gantry_host_api::TextureId::new(9, 3);
        let barrier_line = format_cmdlist_barrier_tex_trace(
            "EnhancedBarrier",
            tex_id,
            ResourceState::Common,
            ResourceState::ShaderResource,
        );
        assert_eq!(
            barrier_line,
            format!(
                "[nyxia-d3d12] cmdlist_barrier_tex op=EnhancedBarrier tex_id={} before=Common after=ShaderResource",
                opaque_texture_id(tex_id)
            )
        );
        let barrier_ordinal = AtomicU64::new(0);
        let mut barrier_emitted = 0usize;
        for _ in 0..600 {
            emit_cmdlist_barrier_tex_with(
                &barrier_ordinal,
                "ResourceBarrier",
                tex_id,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
                |_| barrier_emitted += 1,
            );
        }
        assert_eq!(barrier_emitted, 16 + 9);

        // Privacy checks: no addresses or host path separators in new lines.
        for line in [
            copy_line,
            pso_null,
            pso_non_live,
            detail_line,
            empty_detail,
            barrier_line,
        ] {
            assert!(!line.contains("0x"), "unexpected address token: {line}");
            assert!(!line.contains('\\'), "unexpected path separator: {line}");
            assert!(!line.contains('/'), "unexpected path separator: {line}");
        }

        // Disabled-path smoke calls are safe no-ops.
        trace_xbox_create_shader_resource_view_x_with_meta(
            std::ptr::null_mut(),
            Some(&srv_desc),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x4000 },
            "written",
            S_OK,
            Some(meta),
        );
        trace_cmdlist_copy("CopyResource", "buf_to_buf", 1, 2, 16, 1, 1);
        trace_cmdlist_set_pso_null(true);
        trace_pso_host_err_detail(&detail);
        trace_pso_stream_reject(&r_bounds);
        trace_cmdlist_stub_execute_bundle();
        trace_cmdlist_stub_set_predication();
        trace_cmdlist_barrier_tex(
            "ResourceBarrier",
            tex_id,
            ResourceState::Common,
            ResourceState::CopyDest,
        );
    }

    #[test]
    fn xbox_desc_mirror_trace_formatters_match_contract() {
        assert_eq!(
            format_xbox_copy_desc_sv_trace(4),
            "[nyxia-d3d12] xbox_copy_desc_sv count=4"
        );
        assert_eq!(
            format_xbox_desc_mirror_trace(7, "cbv_srv_uav", 2, 1, "table"),
            "[nyxia-d3d12] xbox_desc_mirror heap_id=7 kind=cbv_srv_uav mirrored=2 cleared=1 source=table"
        );
        assert_eq!(
            format_xbox_desc_mirror_trace(3, "sampler", 1, 0, "heap_scan"),
            "[nyxia-d3d12] xbox_desc_mirror heap_id=3 kind=sampler mirrored=1 cleared=0 source=heap_scan"
        );
    }
}
