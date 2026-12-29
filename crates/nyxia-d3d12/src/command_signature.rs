//! `ID3D12CommandSignature` COM object (clean-room Win64 ABI).
//!
//! Public `um/d3d12.h` (Windows SDK 10.0.26100.0) defines
//! `ID3D12CommandSignature : public ID3D12Pageable` with no additional methods beyond
//! `ID3D12DeviceChild::GetDevice` (8 vtable slots, 64 bytes, align 8).
//!
//! Parsed indirect-argument descriptors, byte stride, node mask, and the optional owning root
//! signature reference are stored on [`CommandSignatureState`] for future `ExecuteIndirect`
//! consumption. All vtable handlers validate `this` against a pointer-value-only live registry
//! before dereferencing.

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_SIGNATURE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK,
};
use crate::device::{DeviceOrigin, ID3D12Device};
use crate::root_sig::{ID3D12RootSignature, RootParamMeta, is_live_root_signature};
use crate::trace::{CommandSignatureTraceInfo, MAX_TRACE_COMMAND_SIGNATURE_ARG_TYPES};
use crate::types::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
};

/// Nyxia-local defensive bound on indirect argument descriptors accepted in one command signature
/// (not a Windows SDK limit).
pub const MAX_COMMAND_SIGNATURE_ARGS: u32 = 64;

/// Byte size of `D3D12_DRAW_ARGUMENTS` (`4 * u32`).
pub const DRAW_ARGS_BYTES: u32 = 16;
/// Byte size of `D3D12_DRAW_INDEXED_ARGUMENTS` (`5 * u32`).
pub const DRAW_INDEXED_ARGS_BYTES: u32 = 20;
/// Byte size of `D3D12_DISPATCH_ARGUMENTS` (`3 * u32`).
pub const DISPATCH_ARGS_BYTES: u32 = 12;
/// Byte size of `D3D12_VERTEX_BUFFER_VIEW` (`u64 + u32 + u32`).
pub const VERTEX_BUFFER_VIEW_ARGS_BYTES: u32 = 16;
/// Byte size of `D3D12_INDEX_BUFFER_VIEW` (`u64 + u32 + u32`).
pub const INDEX_BUFFER_VIEW_ARGS_BYTES: u32 = 16;
/// Byte size of a root descriptor GPU virtual address (`u64`).
pub const ROOT_DESCRIPTOR_ARGS_BYTES: u32 = 8;
/// Byte size of `D3D12_DISPATCH_RAYS_DESC` (Win64 ABI, aligned to 8).
pub const DISPATCH_RAYS_ARGS_BYTES: u32 = 104;
/// Byte size of `D3D12_DISPATCH_MESH_ARGUMENTS` (`3 * u32`).
pub const DISPATCH_MESH_ARGS_BYTES: u32 = 12;
/// Byte size of the Xbox-origin extended indirect action (`0x69` / `105`).
pub const XBOX_EXT_105_ARGS_BYTES: u32 = 12;

/// Parsed, owned representation of one [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndirectArgumentDesc {
    /// `DrawInstanced` arguments.
    Draw,
    /// `DrawIndexedInstanced` arguments.
    DrawIndexed,
    /// `Dispatch` arguments.
    Dispatch,
    /// `IASetVertexBuffers` view binding.
    VertexBufferView {
        /// Input assembler slot index.
        slot: u32,
    },
    /// `IASetIndexBuffer` view binding.
    IndexBufferView,
    /// Root 32-bit constants.
    Constant {
        /// Root parameter index.
        root_parameter_index: u32,
        /// Destination offset in 32-bit values.
        dest_offset_in_32bit_values: u32,
        /// Number of 32-bit values to set.
        num_32bit_values_to_set: u32,
    },
    /// Root CBV GPU virtual address.
    ConstantBufferView {
        /// Root parameter index.
        root_parameter_index: u32,
    },
    /// Root SRV GPU virtual address.
    ShaderResourceView {
        /// Root parameter index.
        root_parameter_index: u32,
    },
    /// Root UAV GPU virtual address.
    UnorderedAccessView {
        /// Root parameter index.
        root_parameter_index: u32,
    },
    /// `DispatchRays` arguments.
    DispatchRays,
    /// `DispatchMesh` arguments.
    DispatchMesh,
    /// Incrementing root constant (no indirect buffer payload).
    IncrementingConstant {
        /// Root parameter index.
        root_parameter_index: u32,
        /// Destination offset in 32-bit values.
        dest_offset_in_32bit_values: u32,
    },
    /// Xbox-origin extended indirect action discriminant (no official enum name claimed).
    XboxExtAction {
        /// Raw indirect argument type discriminant.
        ty: u32,
        /// Byte size consumed by this action inside the indirect argument buffer.
        byte_size: u32,
    },
}

impl IndirectArgumentDesc {
    /// Returns `true` when this argument is a terminal draw/dispatch action.
    #[must_use]
    pub const fn is_action(&self) -> bool {
        matches!(
            self,
            Self::Draw
                | Self::DrawIndexed
                | Self::Dispatch
                | Self::DispatchRays
                | Self::DispatchMesh
                | Self::XboxExtAction { .. }
        )
    }

    /// Returns `true` when this argument modifies a root signature binding.
    #[must_use]
    pub const fn modifies_root_argument(&self) -> bool {
        matches!(
            self,
            Self::Constant { .. }
                | Self::ConstantBufferView { .. }
                | Self::ShaderResourceView { .. }
                | Self::UnorderedAccessView { .. }
                | Self::IncrementingConstant { .. }
        )
    }

    /// Byte size consumed by this argument inside the indirect argument buffer.
    #[must_use]
    pub const fn byte_size(&self) -> Option<u32> {
        match *self {
            Self::Draw => Some(DRAW_ARGS_BYTES),
            Self::DrawIndexed => Some(DRAW_INDEXED_ARGS_BYTES),
            Self::Dispatch => Some(DISPATCH_ARGS_BYTES),
            Self::VertexBufferView { .. } => Some(VERTEX_BUFFER_VIEW_ARGS_BYTES),
            Self::IndexBufferView => Some(INDEX_BUFFER_VIEW_ARGS_BYTES),
            Self::Constant {
                num_32bit_values_to_set,
                ..
            } => num_32bit_values_to_set.checked_mul(4),
            Self::ConstantBufferView { .. }
            | Self::ShaderResourceView { .. }
            | Self::UnorderedAccessView { .. } => Some(ROOT_DESCRIPTOR_ARGS_BYTES),
            Self::DispatchRays => Some(DISPATCH_RAYS_ARGS_BYTES),
            Self::DispatchMesh => Some(DISPATCH_MESH_ARGS_BYTES),
            Self::IncrementingConstant { .. } => Some(0),
            Self::XboxExtAction { byte_size, .. } => Some(byte_size),
        }
    }
}

/// Failure details returned from [`parse_and_validate_desc`], preserving trace metadata.
#[derive(Debug)]
pub(crate) struct CommandSignatureParseError {
    pub hr: HRESULT,
    pub trace_info: Option<CommandSignatureTraceInfo>,
    pub reason: &'static str,
}

impl CommandSignatureParseError {
    const fn new(
        hr: HRESULT,
        trace_info: Option<CommandSignatureTraceInfo>,
        reason: &'static str,
    ) -> Self {
        Self {
            hr,
            trace_info,
            reason,
        }
    }
}

/// Copy header fields and up to the first 4 raw argument discriminants for trace diagnostics.
///
/// Only dereferences `desc.p_argument_descs` when non-null and `desc.num_argument_descs` is within
/// `1..=MAX_COMMAND_SIGNATURE_ARGS`.
///
/// # Safety
/// If `desc.p_argument_descs` is non-null and `desc.num_argument_descs` is within
/// `1..=MAX_COMMAND_SIGNATURE_ARGS`, it must point to at least `min(num_argument_descs, 4)`
/// readable `D3D12_INDIRECT_ARGUMENT_DESC` entries.
pub(crate) unsafe fn sample_trace_info(
    desc: &D3D12_COMMAND_SIGNATURE_DESC,
) -> CommandSignatureTraceInfo {
    let mut info = CommandSignatureTraceInfo::from_desc_header(desc);
    if desc.p_argument_descs.is_null()
        || desc.num_argument_descs == 0
        || desc.num_argument_descs > MAX_COMMAND_SIGNATURE_ARGS
    {
        return info;
    }
    let count = desc.num_argument_descs as usize;
    let Some(total_bytes) = count.checked_mul(size_of::<D3D12_INDIRECT_ARGUMENT_DESC>()) else {
        return info;
    };
    if total_bytes > isize::MAX as usize {
        return info;
    }
    let sample_count = count.min(MAX_TRACE_COMMAND_SIGNATURE_ARG_TYPES);
    for (i, slot) in info.arg_types.iter_mut().enumerate().take(sample_count) {
        // SAFETY: `p_argument_descs` is non-null and `count * size_of::<...>()` fits in `isize`.
        let raw = unsafe { desc.p_argument_descs.add(i).read_unaligned() };
        *slot = raw.ty;
    }
    info.arg_type_count = sample_count as u8;
    info
}

/// Validated command signature description ready to construct [`ID3D12CommandSignature`].
pub(crate) struct ValidatedCommandSignature {
    pub byte_stride: u32,
    pub node_mask: u32,
    pub arguments: Vec<IndirectArgumentDesc>,
    pub root_signature: Option<ComPtr<ID3D12RootSignature>>,
}

/// Parse and validate a Win64 `CreateCommandSignature` descriptor and optional root signature.
///
/// # Safety
/// If `p_desc` is non-null it must point to a readable `D3D12_COMMAND_SIGNATURE_DESC`; if
/// `p_desc.p_argument_descs` is non-null and `num_argument_descs` is within
/// `1..=MAX_COMMAND_SIGNATURE_ARGS`, it must point to `num_argument_descs` readable entries.
/// If `p_root_signature` is non-null it must be either null or a valid live `ID3D12RootSignature`.
pub(crate) unsafe fn parse_and_validate_desc(
    p_desc: *const D3D12_COMMAND_SIGNATURE_DESC,
    p_root_signature: *mut c_void,
    device_origin: DeviceOrigin,
) -> Result<(CommandSignatureTraceInfo, ValidatedCommandSignature), CommandSignatureParseError> {
    if p_desc.is_null() {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            None,
            "null_desc",
        ));
    }
    // SAFETY: `p_desc` was checked non-null; `read_unaligned` handles arbitrary guest alignment.
    let desc = unsafe { p_desc.read_unaligned() };
    let header_info = CommandSignatureTraceInfo::from_desc_header(&desc);
    if desc.num_argument_descs == 0 || desc.num_argument_descs > MAX_COMMAND_SIGNATURE_ARGS {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            Some(header_info),
            "bad_arg_count",
        ));
    }
    if desc.p_argument_descs.is_null() {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            Some(header_info),
            "null_args",
        ));
    }
    let count = desc.num_argument_descs as usize;
    let Some(total_bytes) = count.checked_mul(size_of::<D3D12_INDIRECT_ARGUMENT_DESC>()) else {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            Some(header_info),
            "args_size_overflow",
        ));
    };
    if total_bytes > isize::MAX as usize {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            Some(header_info),
            "args_size_overflow",
        ));
    }
    // SAFETY: `p_argument_descs` is non-null and `count * size_of::<...>()` fits in `isize::MAX`.
    let info = unsafe { sample_trace_info(&desc) };
    if desc.byte_stride == 0 {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            Some(info),
            "zero_stride",
        ));
    }

    let mut arguments = Vec::with_capacity(count);
    let mut min_stride = 0u32;
    let mut needs_root_sig = false;

    for i in 0..count {
        // SAFETY: `p_argument_descs` is non-null and `count * size_of::<...>()` fits in `isize::MAX`.
        let raw = unsafe { desc.p_argument_descs.add(i).read_unaligned() };
        let parsed = match raw.ty {
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW => IndirectArgumentDesc::Draw,
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED => IndirectArgumentDesc::DrawIndexed,
            D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH => IndirectArgumentDesc::Dispatch,
            D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW => {
                // SAFETY: Discriminant is `VERTEX_BUFFER_VIEW`.
                let vb = unsafe { raw.data.vertex_buffer };
                IndirectArgumentDesc::VertexBufferView { slot: vb.slot }
            }
            D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW => IndirectArgumentDesc::IndexBufferView,
            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT => {
                // SAFETY: Discriminant is `CONSTANT`.
                let c = unsafe { raw.data.constant };
                if c.num_32bit_values_to_set == 0 {
                    return Err(CommandSignatureParseError::new(
                        E_INVALIDARG,
                        Some(info),
                        "zero_constant_count",
                    ));
                }
                IndirectArgumentDesc::Constant {
                    root_parameter_index: c.root_parameter_index,
                    dest_offset_in_32bit_values: c.dest_offset_in_32bit_values,
                    num_32bit_values_to_set: c.num_32bit_values_to_set,
                }
            }
            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW => {
                // SAFETY: Discriminant is `CONSTANT_BUFFER_VIEW`.
                let rd = unsafe { raw.data.constant_buffer_view };
                IndirectArgumentDesc::ConstantBufferView {
                    root_parameter_index: rd.root_parameter_index,
                }
            }
            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW => {
                // SAFETY: Discriminant is `SHADER_RESOURCE_VIEW`.
                let rd = unsafe { raw.data.shader_resource_view };
                IndirectArgumentDesc::ShaderResourceView {
                    root_parameter_index: rd.root_parameter_index,
                }
            }
            D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW => {
                // SAFETY: Discriminant is `UNORDERED_ACCESS_VIEW`.
                let rd = unsafe { raw.data.unordered_access_view };
                IndirectArgumentDesc::UnorderedAccessView {
                    root_parameter_index: rd.root_parameter_index,
                }
            }
            D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS => IndirectArgumentDesc::DispatchRays,
            D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH => IndirectArgumentDesc::DispatchMesh,
            D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT => {
                // SAFETY: Discriminant is `INCREMENTING_CONSTANT`.
                let ic = unsafe { raw.data.incrementing_constant };
                IndirectArgumentDesc::IncrementingConstant {
                    root_parameter_index: ic.root_parameter_index,
                    dest_offset_in_32bit_values: ic.dest_offset_in_32bit_values,
                }
            }
            D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105 if device_origin == DeviceOrigin::Xbox => {
                IndirectArgumentDesc::XboxExtAction {
                    ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                    byte_size: XBOX_EXT_105_ARGS_BYTES,
                }
            }
            _ => {
                return Err(CommandSignatureParseError::new(
                    E_INVALIDARG,
                    Some(info),
                    "unsupported_arg_type",
                ));
            }
        };

        let is_last = i + 1 == count;
        if is_last {
            if !parsed.is_action() {
                return Err(CommandSignatureParseError::new(
                    E_INVALIDARG,
                    Some(info),
                    "missing_terminal_action",
                ));
            }
        } else if parsed.is_action() {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "non_terminal_action",
            ));
        }

        if parsed.modifies_root_argument() {
            needs_root_sig = true;
        }
        let Some(arg_bytes) = parsed.byte_size() else {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "stride_overflow",
            ));
        };
        let Some(next_stride) = min_stride.checked_add(arg_bytes) else {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "stride_overflow",
            ));
        };
        min_stride = next_stride;
        arguments.push(parsed);
    }

    if desc.byte_stride < min_stride {
        return Err(CommandSignatureParseError::new(
            E_INVALIDARG,
            Some(info),
            "stride_too_small",
        ));
    }

    let root_signature = if needs_root_sig {
        if p_root_signature.is_null() {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "missing_root_sig",
            ));
        }
        if !is_live_root_signature(p_root_signature) {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "invalid_root_sig",
            ));
        }
        // SAFETY: `is_live_root_signature` confirmed `p_root_signature` is a live
        // `ID3D12RootSignature`.
        let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(p_root_signature) }) else {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "invalid_root_sig",
            ));
        };
        for arg in &arguments {
            match *arg {
                IndirectArgumentDesc::Constant {
                    root_parameter_index,
                    dest_offset_in_32bit_values,
                    num_32bit_values_to_set,
                } => {
                    let Some(RootParamMeta::Constants { dword_count, .. }) =
                        rs.state.parameters.get(root_parameter_index as usize)
                    else {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    };
                    let Some(end) =
                        dest_offset_in_32bit_values.checked_add(num_32bit_values_to_set)
                    else {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    };
                    // A console device takes a signature that names more words than the
                    // parameter holds, and the setter writes those that fit. A PC device
                    // rejects it, as the PC runtime does.
                    let too_long = match device_origin {
                        DeviceOrigin::Xbox => dest_offset_in_32bit_values >= *dword_count,
                        DeviceOrigin::Windows => end > *dword_count,
                    };
                    if too_long {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    }
                }
                IndirectArgumentDesc::IncrementingConstant {
                    root_parameter_index,
                    dest_offset_in_32bit_values,
                } => {
                    let Some(RootParamMeta::Constants { dword_count, .. }) =
                        rs.state.parameters.get(root_parameter_index as usize)
                    else {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    };
                    if dest_offset_in_32bit_values >= *dword_count {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    }
                }
                IndirectArgumentDesc::ConstantBufferView {
                    root_parameter_index,
                } => {
                    if !matches!(
                        rs.state.parameters.get(root_parameter_index as usize),
                        Some(RootParamMeta::Cbv { .. })
                    ) {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    }
                }
                IndirectArgumentDesc::ShaderResourceView {
                    root_parameter_index,
                } => {
                    if !matches!(
                        rs.state.parameters.get(root_parameter_index as usize),
                        Some(RootParamMeta::Srv { .. })
                    ) {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    }
                }
                IndirectArgumentDesc::UnorderedAccessView {
                    root_parameter_index,
                } => {
                    if !matches!(
                        rs.state.parameters.get(root_parameter_index as usize),
                        Some(RootParamMeta::Uav { .. })
                    ) {
                        return Err(CommandSignatureParseError::new(
                            E_INVALIDARG,
                            Some(info),
                            "root_param_mismatch",
                        ));
                    }
                }
                _ => {}
            }
        }
        // SAFETY: `is_live_root_signature` confirmed `p_root_signature` is a live
        // `ID3D12RootSignature`.
        unsafe { ComPtr::from_raw_addref(p_root_signature as *mut ID3D12RootSignature) }
    } else if !p_root_signature.is_null() {
        if !is_live_root_signature(p_root_signature) {
            return Err(CommandSignatureParseError::new(
                E_INVALIDARG,
                Some(info),
                "invalid_root_sig",
            ));
        }
        // SAFETY: `is_live_root_signature` confirmed `p_root_signature` is a live
        // `ID3D12RootSignature`.
        unsafe { ComPtr::from_raw_addref(p_root_signature as *mut ID3D12RootSignature) }
    } else {
        None
    };

    Ok((
        info,
        ValidatedCommandSignature {
            byte_stride: desc.byte_stride,
            node_mask: desc.node_mask,
            arguments,
            root_signature,
        },
    ))
}

/// `ID3D12CommandSignature` Win64 COM vtable (8 slots, 64 bytes, align 8).
#[repr(C)]
pub struct ID3D12CommandSignatureVtbl {
    /// `IUnknown` base (slots 0..=2).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
}

/// Inner state of `ID3D12CommandSignature`.
pub struct CommandSignatureState {
    /// Owning `ID3D12Device` (kept alive for `GetDevice`).
    pub device: ComPtr<ID3D12Device>,
    /// Stride in bytes between consecutive commands in the indirect argument buffer.
    pub byte_stride: u32,
    /// Node mask supplied at creation time.
    pub node_mask: u32,
    /// Parsed indirect argument descriptors in execution order.
    pub arguments: Vec<IndirectArgumentDesc>,
    /// Optional root signature bound to root-modifying arguments.
    pub root_signature: Option<ComPtr<ID3D12RootSignature>>,
    com_this: AtomicUsize,
}

impl Drop for CommandSignatureState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_live_command_signature(this);
        }
    }
}

impl ComImpl for CommandSignatureState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_SIGNATURE,
    ];
}

/// `ID3D12CommandSignature` COM object type.
pub type ID3D12CommandSignature = ComObject<ID3D12CommandSignatureVtbl, CommandSignatureState>;

static ACTIVE_COMMAND_SIGNATURES: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_command_signatures() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_COMMAND_SIGNATURES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_live_command_signature(this: usize) {
    if this == 0 {
        return;
    }
    active_command_signatures()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(this);
}

fn unregister_live_command_signature(this: usize) {
    if this == 0 {
        return;
    }
    active_command_signatures()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&this);
}

/// Return `true` when `this` matches a live registered `ID3D12CommandSignature`.
#[must_use]
pub fn is_live_command_signature(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_command_signatures()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key)
}

static COMMAND_SIGNATURE_VTBL: ID3D12CommandSignatureVtbl = ID3D12CommandSignatureVtbl {
    unknown: IUnknownVtbl {
        query_interface: cmdsig_query_interface,
        add_ref: cmdsig_add_ref,
        release: cmdsig_release,
    },
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: cmdsig_get_device,
};

/// Construct a new live `ID3D12CommandSignature` COM object.
pub(crate) fn new_command_signature(
    device: ComPtr<ID3D12Device>,
    validated: ValidatedCommandSignature,
) -> ComPtr<ID3D12CommandSignature> {
    let obj = ComObject::new(
        &COMMAND_SIGNATURE_VTBL,
        CommandSignatureState {
            device,
            byte_stride: validated.byte_stride,
            node_mask: validated.node_mask,
            arguments: validated.arguments,
            root_signature: validated.root_signature,
            com_this: AtomicUsize::new(0),
        },
    );
    let this = obj.as_void_ptr() as usize;
    obj.state.com_this.store(this, Ordering::Release);
    register_live_command_signature(this);
    obj
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmdsig_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` was checked non-null.
    unsafe { *ppv = std::ptr::null_mut() };
    if !is_live_command_signature(this) || riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` was confirmed live in the command-signature registry and `riid` is non-null.
    unsafe { ID3D12CommandSignature::query_interface(this, riid, ppv) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmdsig_add_ref(this: *mut c_void) -> u32 {
    if !is_live_command_signature(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the command-signature registry.
    unsafe { ID3D12CommandSignature::add_ref(this) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmdsig_release(this: *mut c_void) -> u32 {
    if !is_live_command_signature(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the command-signature registry.
    unsafe { ID3D12CommandSignature::release(this) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn cmdsig_get_device(
    this: *mut c_void,
    riid: *const GUID,
    ppv_device: *mut *mut c_void,
) -> HRESULT {
    if ppv_device.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv_device` was checked non-null.
    unsafe { *ppv_device = std::ptr::null_mut() };
    if !is_live_command_signature(this) || riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` was confirmed live in the command-signature registry.
    let Some(obj) = (unsafe { ID3D12CommandSignature::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let dev = obj.state.device.as_ptr();
    // SAFETY: `obj.state.device` owns a live `ID3D12Device` reference; `riid` and `ppv_device` are
    // checked non-null.
    unsafe {
        let vtbl = *(dev as *const *const IUnknownVtbl);
        ((*vtbl).query_interface)(dev as *mut c_void, riid, ppv_device)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_UNION,
        D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER,
    };

    fn make_arg(ty: u32) -> D3D12_INDIRECT_ARGUMENT_DESC {
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        }
    }

    #[test]
    fn xbox_ext_105_properties_and_origin_gating() {
        let ext = IndirectArgumentDesc::XboxExtAction {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
            byte_size: XBOX_EXT_105_ARGS_BYTES,
        };
        assert!(ext.is_action());
        assert!(!ext.modifies_root_argument());
        assert_eq!(ext.byte_size(), Some(12));

        let args = [make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)];
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 12,
            num_argument_descs: 1,
            p_argument_descs: args.as_ptr(),
            node_mask: 1,
        };

        // Accepted on Xbox origin.
        let (info, validated) =
            unsafe { parse_and_validate_desc(&desc, std::ptr::null_mut(), DeviceOrigin::Xbox) }
                .expect("Xbox accepts 0x69");
        assert_eq!(info.byte_stride, 12);
        assert_eq!(info.num_args, 1);
        assert_eq!(info.node_mask, 1);
        assert_eq!(info.arg_types_slice(), &[0x69]);
        assert_eq!(validated.arguments, vec![ext]);
        assert!(validated.root_signature.is_none());

        // Rejected on Windows origin while preserving trace info and reason.
        let err = match unsafe {
            parse_and_validate_desc(&desc, std::ptr::null_mut(), DeviceOrigin::Windows)
        } {
            Ok(_) => panic!("Windows must reject 0x69"),
            Err(err) => err,
        };
        assert_eq!(err.hr, E_INVALIDARG);
        assert_eq!(err.reason, "unsupported_arg_type");
        let trace = err.trace_info.expect("trace info preserved");
        assert_eq!(trace.byte_stride, 12);
        assert_eq!(trace.num_args, 1);
        assert_eq!(trace.node_mask, 1);
        assert_eq!(trace.arg_types_slice(), &[0x69]);
    }

    #[test]
    fn parse_errors_preserve_trace_info_and_bound_arg_types() {
        // Null desc.
        let err = match unsafe {
            parse_and_validate_desc(std::ptr::null(), std::ptr::null_mut(), DeviceOrigin::Xbox)
        } {
            Ok(_) => panic!("null desc must fail"),
            Err(err) => err,
        };
        assert_eq!(err.hr, E_INVALIDARG);
        assert_eq!(err.reason, "null_desc");
        assert!(err.trace_info.is_none());

        // Bad arg count must not dereference dangling p_argument_descs.
        let dangling = 0xDEADusize as *const D3D12_INDIRECT_ARGUMENT_DESC;
        for bad_count in [0, MAX_COMMAND_SIGNATURE_ARGS + 1] {
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                byte_stride: 16,
                num_argument_descs: bad_count,
                p_argument_descs: dangling,
                node_mask: 3,
            };
            let err = match unsafe {
                parse_and_validate_desc(&desc, std::ptr::null_mut(), DeviceOrigin::Xbox)
            } {
                Ok(_) => panic!("bad arg count must fail"),
                Err(err) => err,
            };
            assert_eq!(err.reason, "bad_arg_count");
            let info = err.trace_info.expect("header trace info");
            assert_eq!(info.byte_stride, 16);
            assert_eq!(info.num_args, bad_count);
            assert_eq!(info.node_mask, 3);
            assert!(info.arg_types_slice().is_empty());
        }

        // Null args pointer.
        let null_args = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 16,
            num_argument_descs: 2,
            p_argument_descs: std::ptr::null(),
            node_mask: 1,
        };
        let err = match unsafe {
            parse_and_validate_desc(&null_args, std::ptr::null_mut(), DeviceOrigin::Xbox)
        } {
            Ok(_) => panic!("null args must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "null_args");
        assert_eq!(
            err.trace_info.expect("trace").arg_types_slice(),
            &[] as &[u32]
        );

        // Zero stride still captures argTypes.
        let ext_arg = [make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)];
        let zero_stride = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 0,
            num_argument_descs: 1,
            p_argument_descs: ext_arg.as_ptr(),
            node_mask: 1,
        };
        let err = match unsafe {
            parse_and_validate_desc(&zero_stride, std::ptr::null_mut(), DeviceOrigin::Xbox)
        } {
            Ok(_) => panic!("zero stride must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "zero_stride");
        assert_eq!(err.trace_info.expect("trace").arg_types_slice(), &[0x69]);

        // Stride too small on Xbox 0x69.
        let small_stride = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 11,
            num_argument_descs: 1,
            p_argument_descs: ext_arg.as_ptr(),
            node_mask: 1,
        };
        let err = match unsafe {
            parse_and_validate_desc(&small_stride, std::ptr::null_mut(), DeviceOrigin::Xbox)
        } {
            Ok(_) => panic!("small stride must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "stride_too_small");
        assert_eq!(err.trace_info.expect("trace").arg_types_slice(), &[0x69]);

        // More than 4 args are bounded to first 4 discriminants in trace info.
        let five_args = [
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
                data: D3D12_INDIRECT_ARGUMENT_UNION {
                    vertex_buffer: D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER { slot: 0 },
                },
            },
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW),
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW),
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105),
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
        ];
        let non_terminal = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 128,
            num_argument_descs: five_args.len() as u32,
            p_argument_descs: five_args.as_ptr(),
            node_mask: 1,
        };
        let err = match unsafe {
            parse_and_validate_desc(&non_terminal, std::ptr::null_mut(), DeviceOrigin::Xbox)
        } {
            Ok(_) => panic!("non-terminal 0x69 must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "non_terminal_action");
        let info = err.trace_info.expect("trace");
        assert_eq!(info.num_args, 5);
        assert_eq!(info.arg_types_slice(), &[3, 4, 3, 0x69]);

        // Missing terminal action.
        let vb_only = [make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW)];
        let err = match unsafe {
            parse_and_validate_desc(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    byte_stride: 16,
                    num_argument_descs: 1,
                    p_argument_descs: vb_only.as_ptr(),
                    node_mask: 1,
                },
                std::ptr::null_mut(),
                DeviceOrigin::Xbox,
            )
        } {
            Ok(_) => panic!("missing action must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "missing_terminal_action");

        // Zero constant count.
        let zero_const = [
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT),
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
        ];
        let err = match unsafe {
            parse_and_validate_desc(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    byte_stride: 32,
                    num_argument_descs: 2,
                    p_argument_descs: zero_const.as_ptr(),
                    node_mask: 1,
                },
                std::ptr::null_mut(),
                DeviceOrigin::Windows,
            )
        } {
            Ok(_) => panic!("zero constant count must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "zero_constant_count");
        assert_eq!(err.trace_info.expect("trace").arg_types_slice(), &[5, 0]);

        // Missing root signature for root-modifying arg.
        let non_zero_const = [
            D3D12_INDIRECT_ARGUMENT_DESC {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                data: D3D12_INDIRECT_ARGUMENT_UNION {
                    constant: crate::types::D3D12_INDIRECT_ARGUMENT_CONSTANT {
                        root_parameter_index: 0,
                        dest_offset_in_32bit_values: 0,
                        num_32bit_values_to_set: 1,
                    },
                },
            },
            make_arg(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
        ];
        let err = match unsafe {
            parse_and_validate_desc(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    byte_stride: 32,
                    num_argument_descs: 2,
                    p_argument_descs: non_zero_const.as_ptr(),
                    node_mask: 1,
                },
                std::ptr::null_mut(),
                DeviceOrigin::Xbox,
            )
        } {
            Ok(_) => panic!("missing root sig must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "missing_root_sig");

        // Bogus non-null root signature when no root-modifying arg is present.
        let err = match unsafe {
            parse_and_validate_desc(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    byte_stride: 12,
                    num_argument_descs: 1,
                    p_argument_descs: ext_arg.as_ptr(),
                    node_mask: 1,
                },
                0x1000_0000usize as *mut c_void,
                DeviceOrigin::Xbox,
            )
        } {
            Ok(_) => panic!("bogus root sig must fail"),
            Err(err) => err,
        };
        assert_eq!(err.reason, "invalid_root_sig");
        assert_eq!(err.trace_info.expect("trace").arg_types_slice(), &[0x69]);
    }
}
