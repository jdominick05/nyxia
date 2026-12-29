//! Zero-overhead-when-disabled `NYXIA_TRACE_D3D12` diagnostics and pure ABI formatters.
//!
//! Every trace helper checks [`d3d12_trace_enabled`] before formatting, touching atomics, or
//! writing a line, so the disabled path does nothing. Emitted lines are prefixed
//! `[nyxia-d3d12]` on stderr and contain only pointers, GUIDs, HRESULTs, and slot indices;
//! guest memory is never read through opaque arguments.

mod cmdlist;
mod copy_paths;
mod depth_uav;
mod device;
mod milestones;
mod phase_timers;
mod pso;
mod pso_lifecycle;
mod queue;
mod rebar;
mod resource;

#[cfg(test)]
mod tests;

pub use cmdlist::*;
pub(crate) use copy_paths::*;
pub use depth_uav::*;
pub use device::*;
pub use milestones::*;
pub use phase_timers::*;
pub use pso::*;
pub use pso_lifecycle::*;
pub use queue::*;
pub use rebar::*;
pub use resource::*;

#[cfg(test)]
use cmdlist::{
    CMDLIST_BIND_TRACE_PER_OP_CAP, CMDLIST_BIND_TRACE_TOTAL_CAP, CMDLIST_CLEAR_RT_COLOR_TRACE_CAP,
    CMDLIST_ROOT_FLUSH_ERR_TRACE_CAP, CMDLIST_RT_MAX_SAMPLE_ORDINAL,
    CMDLIST_RT_REJECTED_PER_OP_CAP, CMDLIST_RT_REJECTED_TOTAL_CAP, CMDLIST_RT_SAMPLE_WINDOWS,
    CMDLIST_TRACE_CAP, MAX_CMDLIST_DISPATCH_DIAG_TOTAL_LINES, MAX_CMDLIST_DRAW_DIAG_TOTAL_LINES,
    RTV_DSV_CREATE_TRACE_CAP, VA_TRANSLATE_MISS_TRACE_CAP, emit_cmdlist_barrier_tex_with,
    emit_cmdlist_copy_trace_with, emit_cmdlist_dispatch_diag_with, emit_cmdlist_draw_diag_with,
    emit_cmdlist_set_pso_null_with, emit_cmdlist_stub_with, emit_cmdlist_topo_fallback_with,
    emit_xbox_uma_tex_flush_with, take_cmdlist_bind_budget, take_cmdlist_rt_rejected_budget,
};
#[cfg(test)]
use depth_uav::take_depth_uav_view_budget;
#[cfg(test)]
use milestones::emit_slow_upload_flush_with;
#[cfg(test)]
use pso::{
    MAX_ROOT_SIG_ERROR_DETAIL_LEN, emit_pso_deferred_create_error_with,
    emit_pso_host_err_detail_with, emit_pso_stream_reject_with,
};
#[cfg(test)]
use queue::QUEUE_CMDLIST_SKIPPED_TRACE_CAP;
#[cfg(test)]
use resource::format_gpu_error_summary;

use std::collections::HashSet;
use std::fmt::Write as _;
use std::hash::Hash;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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
use crate::dxgi::DXGI_ERROR_NOT_FOUND;

/// Number of public `ID3D12Device11` vtable slots (0..=79).
pub(super) const PUBLIC_DEVICE_SLOT_COUNT: u32 = 80;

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

/// Return whether a trace-family budget slot is still available.
///
/// This helper performs only an atomic increment/compare; callers invoke it only after the
/// tracing-enabled check.
#[inline]
pub(super) fn take_trace_budget(counter: &AtomicU32, limit: u32) -> bool {
    counter.fetch_add(1, Ordering::Relaxed) < limit
}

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
pub(super) fn take_sampled_trace_ordinal(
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

/// Insert `key` into `seen` if below `cap` and not already present.
pub(super) fn try_insert_dedup_key<K: Eq + Hash>(
    seen: &mut HashSet<K>,
    key: K,
    cap: usize,
) -> bool {
    if seen.len() >= cap || seen.contains(&key) {
        return false;
    }
    seen.insert(key)
}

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
