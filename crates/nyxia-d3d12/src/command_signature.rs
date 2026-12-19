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
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12COMMAND_SIGNATURE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK,
};
use crate::device::ID3D12Device;
use crate::root_sig::{ID3D12RootSignature, RootParamMeta};
use crate::types::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
};

/// Maximum number of indirect argument descriptors accepted in one command signature.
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

/// Parsed, owned representation of one [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        }
    }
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
) -> Result<(D3D12_COMMAND_SIGNATURE_DESC, ValidatedCommandSignature), HRESULT> {
    if p_desc.is_null() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: `p_desc` was checked non-null; `read_unaligned` handles arbitrary guest alignment.
    let desc = unsafe { p_desc.read_unaligned() };
    if desc.num_argument_descs == 0 || desc.num_argument_descs > MAX_COMMAND_SIGNATURE_ARGS {
        return Err(E_INVALIDARG);
    }
    if desc.p_argument_descs.is_null() || desc.byte_stride == 0 {
        return Err(E_INVALIDARG);
    }
    let count = desc.num_argument_descs as usize;
    let Some(total_bytes) = count.checked_mul(size_of::<D3D12_INDIRECT_ARGUMENT_DESC>()) else {
        return Err(E_INVALIDARG);
    };
    if total_bytes > isize::MAX as usize {
        return Err(E_INVALIDARG);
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
                    return Err(E_INVALIDARG);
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
            _ => return Err(E_INVALIDARG),
        };

        let is_last = i + 1 == count;
        if is_last {
            if !parsed.is_action() {
                return Err(E_INVALIDARG);
            }
        } else if parsed.is_action() {
            return Err(E_INVALIDARG);
        }

        if parsed.modifies_root_argument() {
            needs_root_sig = true;
        }
        let arg_bytes = parsed.byte_size().ok_or(E_INVALIDARG)?;
        min_stride = min_stride.checked_add(arg_bytes).ok_or(E_INVALIDARG)?;
        arguments.push(parsed);
    }

    if desc.byte_stride < min_stride {
        return Err(E_INVALIDARG);
    }

    let root_signature = if needs_root_sig {
        if p_root_signature.is_null() {
            return Err(E_INVALIDARG);
        }
        if !(p_root_signature as usize).is_multiple_of(align_of::<ID3D12RootSignature>()) {
            return Err(E_INVALIDARG);
        }
        // SAFETY: Caller guarantees non-null `p_root_signature` is a live `ID3D12RootSignature`.
        let rs = unsafe { ID3D12RootSignature::from_raw(p_root_signature) }.ok_or(E_INVALIDARG)?;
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
                        return Err(E_INVALIDARG);
                    };
                    let end = dest_offset_in_32bit_values
                        .checked_add(num_32bit_values_to_set)
                        .ok_or(E_INVALIDARG)?;
                    if end > *dword_count {
                        return Err(E_INVALIDARG);
                    }
                }
                IndirectArgumentDesc::IncrementingConstant {
                    root_parameter_index,
                    dest_offset_in_32bit_values,
                } => {
                    let Some(RootParamMeta::Constants { dword_count, .. }) =
                        rs.state.parameters.get(root_parameter_index as usize)
                    else {
                        return Err(E_INVALIDARG);
                    };
                    if dest_offset_in_32bit_values >= *dword_count {
                        return Err(E_INVALIDARG);
                    }
                }
                IndirectArgumentDesc::ConstantBufferView {
                    root_parameter_index,
                } => {
                    if !matches!(
                        rs.state.parameters.get(root_parameter_index as usize),
                        Some(RootParamMeta::Cbv { .. })
                    ) {
                        return Err(E_INVALIDARG);
                    }
                }
                IndirectArgumentDesc::ShaderResourceView {
                    root_parameter_index,
                } => {
                    if !matches!(
                        rs.state.parameters.get(root_parameter_index as usize),
                        Some(RootParamMeta::Srv { .. })
                    ) {
                        return Err(E_INVALIDARG);
                    }
                }
                IndirectArgumentDesc::UnorderedAccessView {
                    root_parameter_index,
                } => {
                    if !matches!(
                        rs.state.parameters.get(root_parameter_index as usize),
                        Some(RootParamMeta::Uav { .. })
                    ) {
                        return Err(E_INVALIDARG);
                    }
                }
                _ => {}
            }
        }
        // SAFETY: `p_root_signature` was just validated as a live `ID3D12RootSignature`.
        unsafe { ComPtr::from_raw_addref(p_root_signature as *mut ID3D12RootSignature) }
    } else if !p_root_signature.is_null() {
        if !(p_root_signature as usize).is_multiple_of(align_of::<ID3D12RootSignature>()) {
            return Err(E_INVALIDARG);
        }
        // SAFETY: Caller guarantees non-null `p_root_signature` is a live `ID3D12RootSignature`.
        unsafe { ComPtr::from_raw_addref(p_root_signature as *mut ID3D12RootSignature) }
    } else {
        None
    };

    Ok((
        desc,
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
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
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

unsafe extern "win64" fn cmdsig_add_ref(this: *mut c_void) -> u32 {
    if !is_live_command_signature(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the command-signature registry.
    unsafe { ID3D12CommandSignature::add_ref(this) }
}

unsafe extern "win64" fn cmdsig_release(this: *mut c_void) -> u32 {
    if !is_live_command_signature(this) {
        return 0;
    }
    // SAFETY: `this` was confirmed live in the command-signature registry.
    unsafe { ID3D12CommandSignature::release(this) }
}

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

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
