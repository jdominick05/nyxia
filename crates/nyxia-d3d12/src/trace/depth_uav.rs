//! Depth/typeless UAV view and dual-depth sync diagnostic traces.

use std::fmt::Write as _;
use std::sync::atomic::AtomicU32;

use gantry_host_api::resource::ResourceState;

use crate::types::{
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, DXGI_FORMAT, DXGI_FORMAT_D16_UNORM,
    DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
    DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
    DXGI_FORMAT_X16_TYPELESS_G8_UINT,
};

use super::{d3d12_trace_enabled, take_saturating_trace_budget};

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
pub(super) fn take_depth_uav_view_budget(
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
