//! `ID3D12RootSignature` COM object and clean-room `NYRS` root signature serialization.

use std::ffi::c_void;
use std::sync::Arc;

use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, DescriptorKind, Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc, StaticSampler, TableRange};
use gantry_host_api::{HostGpu, RootSignatureId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE_CHILD,
    IID_ID3D12OBJECT, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK, unknown_vtbl,
};

/// Magic bytes for clean-room serialized root signature blobs (`"NYRS"`).
pub const NYRS_MAGIC: [u8; 4] = *b"NYRS";
/// Current `NYRS` format version.
pub const NYRS_VERSION: u32 = 1;

/// Owned root parameter metadata kept on [`RootSignatureState`] for command-list validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootParamMeta {
    /// Inline 32-bit constants.
    Constants {
        /// Shader register (`b#`).
        shader_register: u32,
        /// Register space.
        register_space: u32,
        /// Number of 32-bit dwords.
        dword_count: u32,
    },
    /// Root CBV.
    Cbv {
        /// Shader register (`b#`).
        shader_register: u32,
        /// Register space.
        register_space: u32,
    },
    /// Root SRV.
    Srv {
        /// Shader register (`t#`).
        shader_register: u32,
        /// Register space.
        register_space: u32,
    },
    /// Root UAV.
    Uav {
        /// Shader register (`u#`).
        shader_register: u32,
        /// Register space.
        register_space: u32,
    },
    /// Descriptor table.
    Table {
        /// Shader register.
        shader_register: u32,
        /// Register space.
        register_space: u32,
        /// Ranges in register order.
        ranges: Vec<TableRange>,
    },
}

/// Clean-room root signature builder / serializer (`NYRS`).
#[derive(Clone, Debug, Default)]
pub struct NyrsRootSignature {
    /// Root parameters in parameter-index order.
    pub parameters: Vec<RootParamMeta>,
    /// Static samplers.
    pub static_samplers: Vec<StaticSampler>,
}

impl NyrsRootSignature {
    /// Encode this root signature into a `NYRS` byte blob suitable for
    /// `ID3D12Device::CreateRootSignature`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&NYRS_MAGIC);
        out.extend_from_slice(&NYRS_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.parameters.len() as u32).to_le_bytes());
        for p in &self.parameters {
            match p {
                RootParamMeta::Constants {
                    shader_register,
                    register_space,
                    dword_count,
                } => {
                    out.push(0);
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                    out.extend_from_slice(&dword_count.to_le_bytes());
                }
                RootParamMeta::Cbv {
                    shader_register,
                    register_space,
                } => {
                    out.push(1);
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                }
                RootParamMeta::Srv {
                    shader_register,
                    register_space,
                } => {
                    out.push(2);
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                }
                RootParamMeta::Uav {
                    shader_register,
                    register_space,
                } => {
                    out.push(3);
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                }
                RootParamMeta::Table {
                    shader_register,
                    register_space,
                    ranges,
                } => {
                    out.push(4);
                    out.extend_from_slice(&shader_register.to_le_bytes());
                    out.extend_from_slice(&register_space.to_le_bytes());
                    out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
                    for r in ranges {
                        let kind_byte: u8 = match r.kind {
                            DescriptorKind::ConstantBufferView => 0,
                            DescriptorKind::ShaderResourceView => 1,
                            DescriptorKind::UnorderedAccessView => 2,
                            DescriptorKind::Sampler => 3,
                            _ => 1,
                        };
                        out.push(kind_byte);
                        out.extend_from_slice(&r.count.to_le_bytes());
                    }
                }
            }
        }
        out.extend_from_slice(&(self.static_samplers.len() as u32).to_le_bytes());
        for s in &self.static_samplers {
            out.extend_from_slice(&s.shader_register.to_le_bytes());
            out.extend_from_slice(&s.register_space.to_le_bytes());
            out.push(u8::from(matches!(s.desc.filter, Filter::Linear)));
            out.push(u8::from(matches!(s.desc.mip_filter, Filter::Linear)));
            let enc_addr = |a: AddressMode| match a {
                AddressMode::Wrap => 0u8,
                AddressMode::Mirror => 1,
                AddressMode::Clamp => 2,
                AddressMode::Border => 3,
                AddressMode::MirrorOnce => 4,
            };
            out.push(enc_addr(s.desc.address_u));
            out.push(enc_addr(s.desc.address_v));
            out.push(enc_addr(s.desc.address_w));
            out.extend_from_slice(&s.desc.mip_lod_bias.to_le_bytes());
            out.extend_from_slice(&s.desc.max_anisotropy.to_le_bytes());
            let cmp = match s.desc.compare {
                None => 0u8,
                Some(CompareOp::Never) => 1,
                Some(CompareOp::Less) => 2,
                Some(CompareOp::Equal) => 3,
                Some(CompareOp::LessEqual) => 4,
                Some(CompareOp::Greater) => 5,
                Some(CompareOp::NotEqual) => 6,
                Some(CompareOp::GreaterEqual) => 7,
                Some(CompareOp::Always) => 8,
            };
            out.push(cmp);
            out.extend_from_slice(&s.desc.min_lod.to_le_bytes());
            out.extend_from_slice(&s.desc.max_lod.to_le_bytes());
            let bc = match s.desc.border_color {
                BorderColor::TransparentBlack => 0u8,
                BorderColor::OpaqueBlack => 1,
                BorderColor::OpaqueWhite => 2,
            };
            out.push(bc);
        }
        out
    }

    /// Decode a `NYRS` byte blob.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut pos = 0usize;
        let read_bytes = |pos: &mut usize, n: usize| -> Option<&[u8]> {
            let end = pos.checked_add(n)?;
            let slice = bytes.get(*pos..end)?;
            *pos = end;
            Some(slice)
        };
        let read_u8 = |pos: &mut usize| -> Option<u8> { Some(read_bytes(pos, 1)?[0]) };
        let read_u32 = |pos: &mut usize| -> Option<u32> {
            let b = read_bytes(pos, 4)?;
            Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };

        if read_bytes(&mut pos, 4)? != NYRS_MAGIC {
            return None;
        }
        if read_u32(&mut pos)? != NYRS_VERSION {
            return None;
        }
        let param_count = read_u32(&mut pos)? as usize;
        let mut parameters = Vec::with_capacity(param_count.min(64));
        for _ in 0..param_count {
            let tag = read_u8(&mut pos)?;
            let shader_register = read_u32(&mut pos)?;
            let register_space = read_u32(&mut pos)?;
            let meta = match tag {
                0 => RootParamMeta::Constants {
                    shader_register,
                    register_space,
                    dword_count: read_u32(&mut pos)?,
                },
                1 => RootParamMeta::Cbv {
                    shader_register,
                    register_space,
                },
                2 => RootParamMeta::Srv {
                    shader_register,
                    register_space,
                },
                3 => RootParamMeta::Uav {
                    shader_register,
                    register_space,
                },
                4 => {
                    let range_count = read_u32(&mut pos)? as usize;
                    let mut ranges = Vec::with_capacity(range_count.min(64));
                    for _ in 0..range_count {
                        let kind = match read_u8(&mut pos)? {
                            0 => DescriptorKind::ConstantBufferView,
                            1 => DescriptorKind::ShaderResourceView,
                            2 => DescriptorKind::UnorderedAccessView,
                            3 => DescriptorKind::Sampler,
                            _ => return None,
                        };
                        let count = read_u32(&mut pos)?;
                        ranges.push(TableRange::new(kind, count));
                    }
                    RootParamMeta::Table {
                        shader_register,
                        register_space,
                        ranges,
                    }
                }
                _ => return None,
            };
            parameters.push(meta);
        }
        let read_f32 = |pos: &mut usize| -> Option<f32> {
            let b = read_bytes(pos, 4)?;
            Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let sampler_count = read_u32(&mut pos)? as usize;
        let mut static_samplers = Vec::with_capacity(sampler_count.min(64));
        for _ in 0..sampler_count {
            let shader_register = read_u32(&mut pos)?;
            let register_space = read_u32(&mut pos)?;
            let filter = if read_u8(&mut pos)? != 0 {
                Filter::Linear
            } else {
                Filter::Nearest
            };
            let mip_filter = if read_u8(&mut pos)? != 0 {
                Filter::Linear
            } else {
                Filter::Nearest
            };
            let dec_addr = |b: u8| match b {
                1 => AddressMode::Mirror,
                2 => AddressMode::Clamp,
                3 => AddressMode::Border,
                4 => AddressMode::MirrorOnce,
                _ => AddressMode::Wrap,
            };
            let address_u = dec_addr(read_u8(&mut pos)?);
            let address_v = dec_addr(read_u8(&mut pos)?);
            let address_w = dec_addr(read_u8(&mut pos)?);
            let mip_lod_bias = read_f32(&mut pos)?;
            let max_anisotropy = read_u32(&mut pos)?;
            let compare = match read_u8(&mut pos)? {
                0 => None,
                1 => Some(CompareOp::Never),
                2 => Some(CompareOp::Less),
                3 => Some(CompareOp::Equal),
                4 => Some(CompareOp::LessEqual),
                5 => Some(CompareOp::Greater),
                6 => Some(CompareOp::NotEqual),
                7 => Some(CompareOp::GreaterEqual),
                _ => Some(CompareOp::Always),
            };
            let min_lod = read_f32(&mut pos)?;
            let max_lod = read_f32(&mut pos)?;
            let border_color = match read_u8(&mut pos)? {
                1 => BorderColor::OpaqueBlack,
                2 => BorderColor::OpaqueWhite,
                _ => BorderColor::TransparentBlack,
            };
            static_samplers.push(StaticSampler {
                shader_register,
                register_space,
                desc: SamplerDesc {
                    filter,
                    mip_filter,
                    address_u,
                    address_v,
                    address_w,
                    mip_lod_bias,
                    max_anisotropy,
                    compare,
                    min_lod,
                    max_lod,
                    border_color,
                },
            });
        }
        Some(Self {
            parameters,
            static_samplers,
        })
    }

    /// Create a Gantry [`RootSignatureId`] from this description.
    pub fn create_on_host(
        &self,
        host: &dyn HostGpu,
    ) -> gantry_host_api::GpuResult<RootSignatureId> {
        let params: Vec<RootParameter<'_>> = self
            .parameters
            .iter()
            .map(|p| match p {
                RootParamMeta::Constants {
                    shader_register,
                    register_space,
                    dword_count,
                } => RootParameter::Constants {
                    shader_register: *shader_register,
                    register_space: *register_space,
                    dword_count: *dword_count,
                },
                RootParamMeta::Cbv {
                    shader_register,
                    register_space,
                } => RootParameter::Cbv {
                    shader_register: *shader_register,
                    register_space: *register_space,
                },
                RootParamMeta::Srv {
                    shader_register,
                    register_space,
                } => RootParameter::Srv {
                    shader_register: *shader_register,
                    register_space: *register_space,
                },
                RootParamMeta::Uav {
                    shader_register,
                    register_space,
                } => RootParameter::Uav {
                    shader_register: *shader_register,
                    register_space: *register_space,
                },
                RootParamMeta::Table {
                    shader_register,
                    register_space,
                    ranges,
                } => RootParameter::Table {
                    shader_register: *shader_register,
                    register_space: *register_space,
                    ranges: ranges.as_slice(),
                },
            })
            .collect();
        let desc = RootSignatureDesc::new(&params).with_static_samplers(&self.static_samplers);
        host.create_root_signature(&desc)
    }
}

/// `ID3D12RootSignature` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12RootSignatureVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
}

/// Inner state of `ID3D12RootSignature`.
pub struct RootSignatureState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Gantry root signature ID.
    pub id: RootSignatureId,
    /// Parameter metadata.
    pub parameters: Vec<RootParamMeta>,
}

impl Drop for RootSignatureState {
    fn drop(&mut self) {
        self.host.destroy_root_signature(self.id);
    }
}

impl ComImpl for RootSignatureState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12ROOT_SIGNATURE,
    ];
}

/// `ID3D12RootSignature` COM object type.
pub type ID3D12RootSignature = ComObject<ID3D12RootSignatureVtbl, RootSignatureState>;

static ROOT_SIG_VTBL: ID3D12RootSignatureVtbl = ID3D12RootSignatureVtbl {
    unknown: unknown_vtbl::<ID3D12RootSignatureVtbl, RootSignatureState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
};

/// Wrap an already-created [`RootSignatureId`] in an `ID3D12RootSignature` COM object.
pub fn new_root_signature(
    host: Arc<dyn HostGpu>,
    id: RootSignatureId,
    parameters: Vec<RootParamMeta>,
) -> ComPtr<ID3D12RootSignature> {
    ComObject::new(
        &ROOT_SIG_VTBL,
        RootSignatureState {
            host,
            id,
            parameters,
        },
    )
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

unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_INVALIDARG
}
