//! `ID3D12RootSignature` COM object and clean-room `NYRS` root signature serialization.

use std::collections::HashSet;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};

use rustc_hash::{FxHashMap, FxHasher};

use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, DescriptorKind, Filter, SamplerDesc, SamplerDescEx,
};
use gantry_host_api::pipeline::{
    RootParameter, RootSignatureDesc, RootSignatureDescEx, StaticSampler, StaticSamplerEx,
    TableRange,
};
use gantry_host_api::{HostGpu, RootSignatureId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
    unknown_vtbl,
};
use crate::types::{
    D3D_ROOT_SIGNATURE_VERSION, D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
    D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, D3D12_DESCRIPTOR_RANGE1,
    D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE,
    D3D12_ROOT_DESCRIPTOR_TABLE1, D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_CBV,
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_UNION, D3D12_ROOT_PARAMETER1,
    D3D12_ROOT_PARAMETER1_UNION, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_DESC1,
    D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, D3D12_ROOT_SIGNATURE_FLAG_NONE,
    D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED, D3D12_SAMPLER_DESC,
    D3D12_SHADER_VISIBILITY_ALL, D3D12_STATIC_SAMPLER_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION, d3d12_sampler_to_gantry,
};

/// Magic bytes for clean-room serialized root signature blobs (`"NYRS"`).
pub const NYRS_MAGIC: [u8; 4] = *b"NYRS";
/// Current `NYRS` format version.
pub const NYRS_VERSION: u32 = 1;

#[derive(Clone, Debug)]
struct NyrsDeserMeta {
    origin_version: D3D_ROOT_SIGNATURE_VERSION,
    flags: u32,
    param_visibilities: Vec<u32>,
    param_descriptor_flags: Vec<u32>,
    table_range_flags: Vec<Vec<u32>>,
    sampler_visibilities: Vec<u32>,
}

/// Owned root parameter metadata kept on [`RootSignatureState`] for command-list validation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
    /// SM 6.6 `ResourceDescriptorHeap[]` root.
    ResourceHeap,
    /// SM 6.6 `SamplerDescriptorHeap[]` root.
    SamplerHeap,
}

/// Clean-room root signature builder / serializer (`NYRS`).
#[derive(Clone, Debug, Default)]
pub struct NyrsRootSignature {
    /// Root parameters in parameter-index order.
    pub parameters: Vec<RootParamMeta>,
    /// Static samplers.
    pub static_samplers: Vec<StaticSampler>,
}

/// Coalesce a D3D12 descriptor table's ranges into a single host [`TableRange`] when valid.
///
/// In D3D12 a descriptor table root parameter is a single contiguous GPU heap base pointer
/// (1 D3D12 root dword, 1 `uvec2` = 2 host push-constant dwords) regardless of how many
/// `D3D12_DESCRIPTOR_RANGE` entries it contains. Invalid tables (empty, zero-count,
/// mixed sampler/view kinds, or `u32` total-count overflow) are returned mapped but
/// uncoalesced so the host rejects them with its exact error.
pub(crate) fn coalesce_host_table_ranges(ranges: &[TableRange]) -> Vec<TableRange> {
    let mapped: Vec<TableRange> = ranges
        .iter()
        .map(|r| match r.kind {
            DescriptorKind::Sampler => TableRange::new(DescriptorKind::Sampler, r.count),
            // D3D12 unifies CBV/SRV/UAV into a single heap type (`ShaderResourceView` in Gantry).
            _ => TableRange::new(DescriptorKind::ShaderResourceView, r.count),
        })
        .collect();
    if mapped.is_empty() || mapped.iter().any(|r| r.count == 0) {
        return mapped;
    }
    let host_kind = mapped[0].kind;
    if mapped.iter().any(|r| r.kind != host_kind) {
        return mapped;
    }
    let Some(total) = mapped
        .iter()
        .try_fold(0u32, |acc, r| acc.checked_add(r.count))
    else {
        return mapped;
    };
    vec![TableRange::new(host_kind, total)]
}

impl NyrsRootSignature {
    /// Stream the exact `NYRS` wire encoding of this root signature into `emit`
    /// without heap allocation.
    fn write_encoded(&self, mut emit: impl FnMut(&[u8])) {
        emit(&NYRS_MAGIC);
        emit(&NYRS_VERSION.to_le_bytes());
        emit(&(self.parameters.len() as u32).to_le_bytes());
        for p in &self.parameters {
            match p {
                RootParamMeta::Constants {
                    shader_register,
                    register_space,
                    dword_count,
                } => {
                    emit(&[0]);
                    emit(&shader_register.to_le_bytes());
                    emit(&register_space.to_le_bytes());
                    emit(&dword_count.to_le_bytes());
                }
                RootParamMeta::Cbv {
                    shader_register,
                    register_space,
                } => {
                    emit(&[1]);
                    emit(&shader_register.to_le_bytes());
                    emit(&register_space.to_le_bytes());
                }
                RootParamMeta::Srv {
                    shader_register,
                    register_space,
                } => {
                    emit(&[2]);
                    emit(&shader_register.to_le_bytes());
                    emit(&register_space.to_le_bytes());
                }
                RootParamMeta::Uav {
                    shader_register,
                    register_space,
                } => {
                    emit(&[3]);
                    emit(&shader_register.to_le_bytes());
                    emit(&register_space.to_le_bytes());
                }
                RootParamMeta::Table {
                    shader_register,
                    register_space,
                    ranges,
                } => {
                    emit(&[4]);
                    emit(&shader_register.to_le_bytes());
                    emit(&register_space.to_le_bytes());
                    emit(&(ranges.len() as u32).to_le_bytes());
                    for r in ranges {
                        let kind_byte: u8 = match r.kind {
                            DescriptorKind::ConstantBufferView => 0,
                            DescriptorKind::ShaderResourceView => 1,
                            DescriptorKind::UnorderedAccessView => 2,
                            DescriptorKind::Sampler => 3,
                            _ => 1,
                        };
                        emit(&[kind_byte]);
                        emit(&r.count.to_le_bytes());
                    }
                }
                RootParamMeta::ResourceHeap => {
                    emit(&[5]);
                    emit(&0u32.to_le_bytes());
                    emit(&0u32.to_le_bytes());
                }
                RootParamMeta::SamplerHeap => {
                    emit(&[6]);
                    emit(&0u32.to_le_bytes());
                    emit(&0u32.to_le_bytes());
                }
            }
        }
        emit(&(self.static_samplers.len() as u32).to_le_bytes());
        for s in &self.static_samplers {
            emit(&s.shader_register.to_le_bytes());
            emit(&s.register_space.to_le_bytes());
            emit(&[u8::from(matches!(s.desc.filter, Filter::Linear))]);
            emit(&[u8::from(matches!(s.desc.mip_filter, Filter::Linear))]);
            let enc_addr = |a: AddressMode| match a {
                AddressMode::Wrap => 0u8,
                AddressMode::Mirror => 1,
                AddressMode::Clamp => 2,
                AddressMode::Border => 3,
                AddressMode::MirrorOnce => 4,
            };
            emit(&[
                enc_addr(s.desc.address_u),
                enc_addr(s.desc.address_v),
                enc_addr(s.desc.address_w),
            ]);
            emit(&s.desc.mip_lod_bias.to_le_bytes());
            emit(&s.desc.max_anisotropy.to_le_bytes());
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
            emit(&[cmp]);
            emit(&s.desc.min_lod.to_le_bytes());
            emit(&s.desc.max_lod.to_le_bytes());
            let bc = match s.desc.border_color {
                BorderColor::TransparentBlack => 0u8,
                BorderColor::OpaqueBlack => 1,
                BorderColor::OpaqueWhite => 2,
            };
            emit(&[bc]);
        }
    }

    /// Encode this root signature into a `NYRS` byte blob suitable for
    /// `ID3D12Device::CreateRootSignature`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_encoded(|bytes| out.extend_from_slice(bytes));
        out
    }

    /// Stream the exact `NYRS` wire encoding of this root signature directly into
    /// a BLAKE3 hasher without heap allocation.
    pub fn hash_into(&self, hasher: &mut blake3::Hasher) {
        self.write_encoded(|bytes| {
            hasher.update(bytes);
        });
    }

    fn encode_with_meta(&self, meta: &NyrsDeserMeta) -> Vec<u8> {
        let mut out = self.encode();
        out.extend_from_slice(b"NYRM");
        out.extend_from_slice(&meta.origin_version.to_le_bytes());
        out.extend_from_slice(&meta.flags.to_le_bytes());
        out.extend_from_slice(&(meta.param_visibilities.len() as u32).to_le_bytes());
        for &v in &meta.param_visibilities {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(meta.param_descriptor_flags.len() as u32).to_le_bytes());
        for &f in &meta.param_descriptor_flags {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&(meta.table_range_flags.len() as u32).to_le_bytes());
        for rf in &meta.table_range_flags {
            out.extend_from_slice(&(rf.len() as u32).to_le_bytes());
            for &f in rf {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out.extend_from_slice(&(meta.sampler_visibilities.len() as u32).to_le_bytes());
        for &v in &meta.sampler_visibilities {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Decode a `NYRS` byte blob.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        Self::decode_with_meta(bytes).map(|(nyrs, _)| nyrs)
    }

    fn decode_with_meta(bytes: &[u8]) -> Option<(Self, NyrsDeserMeta)> {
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
                5 => RootParamMeta::ResourceHeap,
                6 => RootParamMeta::SamplerHeap,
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
        let mut meta = NyrsDeserMeta {
            origin_version: D3D_ROOT_SIGNATURE_VERSION_1_0,
            flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            param_visibilities: Vec::new(),
            param_descriptor_flags: Vec::new(),
            table_range_flags: Vec::new(),
            sampler_visibilities: Vec::new(),
        };
        if bytes.get(pos..pos + 4) == Some(b"NYRM") {
            pos += 4;
            meta.origin_version = read_u32(&mut pos)?;
            if meta.origin_version != D3D_ROOT_SIGNATURE_VERSION_1_0
                && meta.origin_version != D3D_ROOT_SIGNATURE_VERSION_1_1
            {
                return None;
            }
            meta.flags = read_u32(&mut pos)?;
            let pv_len = read_u32(&mut pos)? as usize;
            meta.param_visibilities.reserve(pv_len.min(64));
            for _ in 0..pv_len {
                meta.param_visibilities.push(read_u32(&mut pos)?);
            }
            let pdf_len = read_u32(&mut pos)? as usize;
            meta.param_descriptor_flags.reserve(pdf_len.min(64));
            for _ in 0..pdf_len {
                meta.param_descriptor_flags.push(read_u32(&mut pos)?);
            }
            let trf_len = read_u32(&mut pos)? as usize;
            meta.table_range_flags.reserve(trf_len.min(64));
            for _ in 0..trf_len {
                let inner_len = read_u32(&mut pos)? as usize;
                let mut inner = Vec::with_capacity(inner_len.min(256));
                for _ in 0..inner_len {
                    inner.push(read_u32(&mut pos)?);
                }
                meta.table_range_flags.push(inner);
            }
            let sv_len = read_u32(&mut pos)? as usize;
            meta.sampler_visibilities.reserve(sv_len.min(64));
            for _ in 0..sv_len {
                meta.sampler_visibilities.push(read_u32(&mut pos)?);
            }
        }
        Some((
            Self {
                parameters,
                static_samplers,
            },
            meta,
        ))
    }

    /// Create a Gantry [`RootSignatureId`] from this description.
    fn build_host_params<'a>(
        &'a self,
        mapped_tables: &'a [Vec<TableRange>],
    ) -> Vec<RootParameter<'a>> {
        let mut table_idx = 0usize;
        self.parameters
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
                    ..
                } => {
                    let ranges = mapped_tables[table_idx].as_slice();
                    table_idx += 1;
                    RootParameter::Table {
                        shader_register: *shader_register,
                        register_space: *register_space,
                        ranges,
                    }
                }
                RootParamMeta::ResourceHeap => RootParameter::ResourceHeap,
                RootParamMeta::SamplerHeap => RootParameter::SamplerHeap,
            })
            .collect()
    }

    fn map_host_tables(&self) -> Vec<Vec<TableRange>> {
        self.parameters
            .iter()
            .filter_map(|p| match p {
                RootParamMeta::Table { ranges, .. } => Some(coalesce_host_table_ranges(ranges)),
                _ => None,
            })
            .collect()
    }

    /// Pick a `register_space` unused by any existing CBV/Constants root parameter or CBV
    /// descriptor table.
    pub(crate) fn pick_synthetic_va_table_cbv_space(&self) -> u32 {
        let mut used_spaces = HashSet::new();
        for p in &self.parameters {
            match p {
                RootParamMeta::Constants { register_space, .. }
                | RootParamMeta::Cbv { register_space, .. } => {
                    used_spaces.insert(*register_space);
                }
                RootParamMeta::Table {
                    register_space,
                    ranges,
                    ..
                } if ranges
                    .iter()
                    .any(|r| r.kind == DescriptorKind::ConstantBufferView) =>
                {
                    used_spaces.insert(*register_space);
                }
                _ => {}
            }
        }
        let mut space = u32::MAX;
        while used_spaces.contains(&space) {
            space = space.wrapping_sub(1);
        }
        space
    }

    /// Return a copy of this root signature with the private 8-dword `#934` VA-table header
    /// `Constants` root parameter appended strictly after every guest parameter (zero collision
    /// with guest register spaces), together with the appended parameter index.
    #[must_use]
    pub(crate) fn with_appended_va_table_param(&self) -> (Self, u32) {
        let mut augmented = self.clone();
        let param_idx = augmented.parameters.len() as u32;
        let space = self.pick_synthetic_va_table_cbv_space();
        augmented.parameters.push(RootParamMeta::Constants {
            shader_register: 0,
            register_space: space,
            dword_count: crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS,
        });
        (augmented, param_idx)
    }

    /// Return a copy of this root signature with the private 2-dword `#1019` software BVH
    /// telemetry counter BDA `Constants` root parameter appended strictly after all preceding
    /// parameters (guest params and optional `#934`/`#935` VA-table param), together with the
    /// appended parameter index.
    #[must_use]
    pub(crate) fn with_appended_bvh_telemetry_param(&self) -> (Self, u32) {
        let mut augmented = self.clone();
        let param_idx = augmented.parameters.len() as u32;
        let space = self.pick_synthetic_va_table_cbv_space();
        augmented.parameters.push(RootParamMeta::Constants {
            shader_register: 0,
            register_space: space,
            dword_count: crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS,
        });
        (augmented, param_idx)
    }

    /// Pick a `register_space` unused by any existing static sampler or sampler table.
    fn pick_synthetic_sampler_space(&self) -> u32 {
        let mut used_spaces = HashSet::new();
        for s in &self.static_samplers {
            used_spaces.insert(s.register_space);
        }
        for p in &self.parameters {
            if let RootParamMeta::Table {
                register_space,
                ranges,
                ..
            } = p
                && ranges.iter().any(|r| r.kind == DescriptorKind::Sampler)
            {
                used_spaces.insert(*register_space);
            }
        }
        let mut space = u32::MAX;
        while used_spaces.contains(&space) {
            space = space.wrapping_sub(1);
        }
        space
    }

    pub fn create_on_host(
        &self,
        host: &dyn HostGpu,
    ) -> gantry_host_api::GpuResult<RootSignatureId> {
        let mapped_tables = self.map_host_tables();
        let params = self.build_host_params(&mapped_tables);
        let desc = RootSignatureDesc::new(&params).with_static_samplers(&self.static_samplers);
        host.create_root_signature(&desc)
    }

    /// Create an augmented host [`RootSignatureId`] appending decoded inline
    /// static samplers in a guaranteed non-colliding synthetic register space.
    ///
    /// Uses `create_root_signature_ex` when `host.features().extended_samplers`
    /// is enabled, otherwise falls back losslessly to `create_root_signature`
    /// when every inline sampler maps identically via [`SamplerDescEx::to_legacy`].
    pub(crate) fn create_augmented_on_host(
        &self,
        host: &dyn HostGpu,
        inline_samplers: &[crate::shader::InlineStaticSampler],
    ) -> gantry_host_api::GpuResult<RootSignatureId> {
        if inline_samplers.is_empty() {
            return self.create_on_host(host);
        }
        let mapped_tables = self.map_host_tables();
        let params = self.build_host_params(&mapped_tables);
        let synth_space = self.pick_synthetic_sampler_space();
        let decoded: Vec<SamplerDescEx> = inline_samplers
            .iter()
            .map(crate::shader::InlineStaticSampler::decode_sampler_desc_ex)
            .collect();

        if !host.features().extended_samplers {
            let mut legacy_samplers =
                Vec::with_capacity(self.static_samplers.len() + decoded.len());
            legacy_samplers.extend_from_slice(&self.static_samplers);
            let mut all_legacy = true;
            for (i, desc) in decoded.iter().enumerate() {
                let Some(legacy) = desc.to_legacy() else {
                    all_legacy = false;
                    break;
                };
                let reg = u32::try_from(i).map_err(|_| {
                    gantry_host_api::GpuError::Unsupported("inline sampler register overflow")
                })?;
                legacy_samplers.push(StaticSampler {
                    shader_register: reg,
                    register_space: synth_space,
                    desc: legacy,
                });
            }
            if all_legacy {
                let desc = RootSignatureDesc::new(&params).with_static_samplers(&legacy_samplers);
                return host.create_root_signature(&desc);
            }
        }

        let mut samplers_ex = Vec::with_capacity(self.static_samplers.len() + decoded.len());
        for s in &self.static_samplers {
            samplers_ex.push(StaticSamplerEx {
                shader_register: s.shader_register,
                register_space: s.register_space,
                desc: SamplerDescEx::from_legacy(&s.desc),
            });
        }
        for (i, desc) in decoded.into_iter().enumerate() {
            let reg = u32::try_from(i).map_err(|_| {
                gantry_host_api::GpuError::Unsupported("inline sampler register overflow")
            })?;
            samplers_ex.push(StaticSamplerEx {
                shader_register: reg,
                register_space: synth_space,
                desc,
            });
        }
        let desc = RootSignatureDescEx::new(&params).with_static_samplers(&samplers_ex);
        host.create_root_signature_ex(&desc)
    }
}

/// `ID3D12RootSignature` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12RootSignatureVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName`.
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
}

/// Inner state of `ID3D12RootSignature`.
pub struct RootSignatureState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Gantry root signature ID.
    pub id: RootSignatureId,
    /// Parameter metadata.
    pub parameters: Vec<RootParamMeta>,
    /// Canonically interned `parameters` for O(1) `Arc::ptr_eq` comparisons.
    pub(crate) interned_parameters: Arc<Vec<RootParamMeta>>,
    /// Static sampler metadata.
    pub static_samplers: Vec<StaticSampler>,
    com_this: AtomicUsize,
}

const ROOT_PARAM_META_PRUNE_THRESHOLD: usize = 64;

#[derive(Default)]
struct RootParamMetaInternerInner {
    buckets: FxHashMap<u64, Vec<Weak<Vec<RootParamMeta>>>>,
    inserts_since_prune: usize,
}

impl RootParamMetaInternerInner {
    fn prune_dead(&mut self) {
        self.buckets.retain(|_, entries| {
            entries.retain(|weak| weak.strong_count() > 0);
            !entries.is_empty()
        });
        self.inserts_since_prune = 0;
    }
}

#[derive(Default)]
struct RootParamMetaInterner {
    inner: RwLock<RootParamMetaInternerInner>,
}

fn hash_root_param_meta(params: &[RootParamMeta]) -> u64 {
    let mut hasher = FxHasher::default();
    params.hash(&mut hasher);
    hasher.finish()
}

impl RootParamMetaInterner {
    fn intern_with_hash(&self, hash: u64, params: Vec<RootParamMeta>) -> Arc<Vec<RootParamMeta>> {
        {
            let guard = self.inner.read().unwrap_or_else(|p| p.into_inner());
            if let Some(entries) = guard.buckets.get(&hash) {
                for weak in entries {
                    if let Some(existing) = weak.upgrade()
                        && existing.as_slice() == params.as_slice()
                    {
                        return existing;
                    }
                }
            }
        }
        let mut guard = self.inner.write().unwrap_or_else(|p| p.into_inner());
        let entries = guard.buckets.entry(hash).or_default();
        let mut found = None;
        entries.retain(|weak| match weak.upgrade() {
            Some(existing) => {
                if found.is_none() && existing.as_slice() == params.as_slice() {
                    found = Some(existing);
                }
                true
            }
            None => false,
        });
        if let Some(existing) = found {
            return existing;
        }
        let arc = Arc::new(params);
        entries.push(Arc::downgrade(&arc));
        guard.inserts_since_prune += 1;
        if guard.inserts_since_prune >= ROOT_PARAM_META_PRUNE_THRESHOLD {
            guard.prune_dead();
        }
        arc
    }

    fn intern(&self, params: Vec<RootParamMeta>) -> Arc<Vec<RootParamMeta>> {
        let hash = hash_root_param_meta(&params);
        self.intern_with_hash(hash, params)
    }
}

static ROOT_PARAM_META_INTERNER: OnceLock<RootParamMetaInterner> = OnceLock::new();

/// Intern a `Vec<RootParamMeta>` into a canonical shared [`Arc`] so structurally identical root
/// layouts share a single pointer for O(1) `Arc::ptr_eq` comparisons.
///
/// Entries are held weakly and pruned opportunistically on collisions and periodically across the
/// table so dropped layouts never leak memory.
pub(crate) fn intern_root_param_meta(params: Vec<RootParamMeta>) -> Arc<Vec<RootParamMeta>> {
    ROOT_PARAM_META_INTERNER
        .get_or_init(RootParamMetaInterner::default)
        .intern(params)
}

impl Drop for RootSignatureState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_live_root_signature(this);
        }
        self.host.destroy_root_signature(self.id);
    }
}

static ACTIVE_ROOT_SIGNATURES: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_root_signatures() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_ROOT_SIGNATURES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_live_root_signature(this: usize) {
    if this == 0 {
        return;
    }
    active_root_signatures()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .insert(this);
}

fn unregister_live_root_signature(this: usize) {
    if this == 0 {
        return;
    }
    active_root_signatures()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&this);
}

/// Return `true` when `this` matches a live registered `ID3D12RootSignature`.
#[must_use]
pub fn is_live_root_signature(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_root_signatures()
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&key)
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
    static_samplers: Vec<StaticSampler>,
) -> ComPtr<ID3D12RootSignature> {
    let interned_parameters = intern_root_param_meta(parameters.clone());
    let rs = ComObject::new(
        &ROOT_SIG_VTBL,
        RootSignatureState {
            host,
            id,
            parameters,
            interned_parameters,
            static_samplers,
            com_this: AtomicUsize::new(0),
        },
    );
    let this = rs.as_void_ptr() as usize;
    rs.state.com_this.store(this, Ordering::Release);
    register_live_root_signature(this);
    rs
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

nyxia_guest_fn! {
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
}

// ============================================================================
// ID3D12RootSignatureDeserializer
// ============================================================================

/// IID for `ID3D12RootSignatureDeserializer` (`{34AB647B-3CC8-46AC-841B-C0965645C046}`).
pub const IID_ID3D12ROOT_SIGNATURE_DESERIALIZER: GUID = GUID {
    data1: 0x34AB_647B,
    data2: 0x3CC8,
    data3: 0x46AC,
    data4: [0x84, 0x1B, 0xC0, 0x96, 0x56, 0x45, 0xC0, 0x46],
};

/// `ID3D12RootSignatureDeserializer` vtable.
#[repr(C)]
pub struct ID3D12RootSignatureDeserializerVtbl {
    /// `IUnknown` base methods.
    pub unknown: IUnknownVtbl,
    /// `GetRootSignatureDesc`.
    pub get_root_signature_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void) -> *const D3D12_ROOT_SIGNATURE_DESC
    ),
}

/// Owned state for `ID3D12RootSignatureDeserializer`.
pub struct RootSignatureDeserializerState {
    desc: D3D12_ROOT_SIGNATURE_DESC,
    _params: Box<[D3D12_ROOT_PARAMETER]>,
    _ranges: Box<[Box<[D3D12_DESCRIPTOR_RANGE]>]>,
    _samplers: Box<[D3D12_STATIC_SAMPLER_DESC]>,
}

// SAFETY: All pointers inside `desc` and `_params` point exclusively to heap-pinned
// boxed slices owned by this struct for its entire lifetime.
unsafe impl Send for RootSignatureDeserializerState {}
// SAFETY: Same as `Send`; all owned slices are immutable after construction.
unsafe impl Sync for RootSignatureDeserializerState {}

impl ComImpl for RootSignatureDeserializerState {
    const IIDS: &'static [GUID] = &[IID_ID3D12ROOT_SIGNATURE_DESERIALIZER];
}

/// `ID3D12RootSignatureDeserializer` COM object type.
pub type ID3D12RootSignatureDeserializer =
    ComObject<ID3D12RootSignatureDeserializerVtbl, RootSignatureDeserializerState>;

static ROOT_SIG_DESER_VTBL: ID3D12RootSignatureDeserializerVtbl =
    ID3D12RootSignatureDeserializerVtbl {
        unknown: unknown_vtbl::<ID3D12RootSignatureDeserializerVtbl, RootSignatureDeserializerState>(
        ),
        get_root_signature_desc: root_sig_deser_get_desc,
    };

nyxia_guest_fn! {
unsafe extern "win64" fn root_sig_deser_get_desc(
    this: *mut c_void,
) -> *const D3D12_ROOT_SIGNATURE_DESC {
    if this.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `this` is a valid `ID3D12RootSignatureDeserializer` COM object.
    let obj = unsafe { &*(this as *const ID3D12RootSignatureDeserializer) };
    &raw const obj.state.desc
}
}

fn descriptor_kind_to_d3d12(kind: DescriptorKind) -> u32 {
    match kind {
        DescriptorKind::ShaderResourceView => D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        DescriptorKind::UnorderedAccessView => D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        DescriptorKind::ConstantBufferView => D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        DescriptorKind::Sampler => D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
        _ => D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
    }
}

fn filter_to_d3d12(filter: Filter, mip_filter: Filter) -> u32 {
    let min_mag = matches!(filter, Filter::Linear);
    let mip = matches!(mip_filter, Filter::Linear);
    match (min_mag, mip) {
        (false, false) => 0x00,
        (false, true) => 0x01,
        (true, false) => 0x14,
        (true, true) => 0x15,
    }
}

fn address_mode_to_d3d12(mode: AddressMode) -> u32 {
    match mode {
        AddressMode::Wrap => 1,
        AddressMode::Mirror => 2,
        AddressMode::Clamp => 3,
        AddressMode::Border => 4,
        AddressMode::MirrorOnce => 5,
    }
}

fn compare_op_to_d3d12(op: CompareOp) -> u32 {
    match op {
        CompareOp::Never => 1,
        CompareOp::Less => 2,
        CompareOp::Equal => 3,
        CompareOp::LessEqual => 4,
        CompareOp::Greater => 5,
        CompareOp::NotEqual => 6,
        CompareOp::GreaterEqual => 7,
        CompareOp::Always => 8,
    }
}

fn border_color_to_d3d12(color: BorderColor) -> u32 {
    match color {
        BorderColor::TransparentBlack => 0,
        BorderColor::OpaqueBlack => 1,
        BorderColor::OpaqueWhite => 2,
    }
}

/// Deserialize a `NYRS` root signature byte blob into an `ID3D12RootSignatureDeserializer` COM object.
#[must_use]
pub fn create_root_signature_deserializer(
    bytes: &[u8],
) -> Option<ComPtr<ID3D12RootSignatureDeserializer>> {
    let (nyrs, meta) = NyrsRootSignature::decode_with_meta(bytes)?;
    let mut flags = meta.flags;
    let mut ranges_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE]>> = Vec::new();
    let mut params: Vec<D3D12_ROOT_PARAMETER> = Vec::new();

    for (p_idx, p) in nyrs.parameters.iter().enumerate() {
        let vis = meta
            .param_visibilities
            .get(p_idx)
            .copied()
            .unwrap_or(D3D12_SHADER_VISIBILITY_ALL);
        match p {
            RootParamMeta::Constants {
                shader_register,
                register_space,
                dword_count,
            } => {
                params.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        constants: D3D12_ROOT_CONSTANTS {
                            shader_register: *shader_register,
                            register_space: *register_space,
                            num_32bit_values: *dword_count,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::Cbv {
                shader_register,
                register_space,
            } => {
                params.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        descriptor: D3D12_ROOT_DESCRIPTOR {
                            shader_register: *shader_register,
                            register_space: *register_space,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::Srv {
                shader_register,
                register_space,
            } => {
                params.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        descriptor: D3D12_ROOT_DESCRIPTOR {
                            shader_register: *shader_register,
                            register_space: *register_space,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::Uav {
                shader_register,
                register_space,
            } => {
                params.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        descriptor: D3D12_ROOT_DESCRIPTOR {
                            shader_register: *shader_register,
                            register_space: *register_space,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::Table {
                shader_register,
                register_space,
                ranges,
            } => {
                let mut next_reg = *shader_register;
                let mut offset = 0u32;
                let d3d_ranges: Box<[D3D12_DESCRIPTOR_RANGE]> = ranges
                    .iter()
                    .map(|r| {
                        let range = D3D12_DESCRIPTOR_RANGE {
                            range_type: descriptor_kind_to_d3d12(r.kind),
                            num_descriptors: r.count,
                            base_shader_register: next_reg,
                            register_space: *register_space,
                            offset_in_descriptors_from_table_start: offset,
                        };
                        next_reg = next_reg.saturating_add(r.count);
                        offset = offset.saturating_add(r.count);
                        range
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                let ptr = if d3d_ranges.is_empty() {
                    std::ptr::null()
                } else {
                    d3d_ranges.as_ptr()
                };
                let count = d3d_ranges.len() as u32;
                ranges_storage.push(d3d_ranges);
                params.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                            num_descriptor_ranges: count,
                            p_descriptor_ranges: ptr,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::ResourceHeap => {
                flags |= D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
            }
            RootParamMeta::SamplerHeap => {
                flags |= D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
            }
        }
    }

    let samplers: Box<[D3D12_STATIC_SAMPLER_DESC]> = nyrs
        .static_samplers
        .iter()
        .enumerate()
        .map(|(s_idx, s)| D3D12_STATIC_SAMPLER_DESC {
            filter: filter_to_d3d12(s.desc.filter, s.desc.mip_filter)
                | if s.desc.compare.is_some() { 0x80 } else { 0 },
            address_u: address_mode_to_d3d12(s.desc.address_u),
            address_v: address_mode_to_d3d12(s.desc.address_v),
            address_w: address_mode_to_d3d12(s.desc.address_w),
            mip_lod_bias: s.desc.mip_lod_bias,
            max_anisotropy: s.desc.max_anisotropy,
            comparison_func: s.desc.compare.map_or(1, compare_op_to_d3d12),
            border_color: border_color_to_d3d12(s.desc.border_color),
            min_lod: s.desc.min_lod,
            max_lod: s.desc.max_lod,
            shader_register: s.shader_register,
            register_space: s.register_space,
            shader_visibility: meta
                .sampler_visibilities
                .get(s_idx)
                .copied()
                .unwrap_or(D3D12_SHADER_VISIBILITY_ALL),
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let params_box = params.into_boxed_slice();
    let ranges_box = ranges_storage.into_boxed_slice();

    let desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params_box.len() as u32,
        p_parameters: if params_box.is_empty() {
            std::ptr::null()
        } else {
            params_box.as_ptr()
        },
        num_static_samplers: samplers.len() as u32,
        p_static_samplers: if samplers.is_empty() {
            std::ptr::null()
        } else {
            samplers.as_ptr()
        },
        flags,
    };

    Some(ComObject::new(
        &ROOT_SIG_DESER_VTBL,
        RootSignatureDeserializerState {
            desc,
            _params: params_box,
            _ranges: ranges_box,
            _samplers: samplers,
        },
    ))
}

// ============================================================================
// ID3D12VersionedRootSignatureDeserializer
// ============================================================================

/// IID for `ID3D12VersionedRootSignatureDeserializer`
/// (`{7F91CE67-090C-4BB7-B78E-ED8FF2E31DA0}`).
pub const IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER: GUID = GUID {
    data1: 0x7F91_CE67,
    data2: 0x090C,
    data3: 0x4BB7,
    data4: [0xB7, 0x8E, 0xED, 0x8F, 0xF2, 0xE3, 0x1D, 0xA0],
};

/// `ID3D12VersionedRootSignatureDeserializer` vtable.
#[repr(C)]
pub struct ID3D12VersionedRootSignatureDeserializerVtbl {
    /// `IUnknown` base methods.
    pub unknown: IUnknownVtbl,
    /// `GetRootSignatureDescAtVersion`.
    pub get_root_signature_desc_at_version: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D_ROOT_SIGNATURE_VERSION,
            *mut *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
        ) -> HRESULT
    ),
    /// `GetUnconvertedRootSignatureDesc`.
    pub get_unconverted_root_signature_desc: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void) -> *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC
    ),
}

/// Owned state for `ID3D12VersionedRootSignatureDeserializer`.
pub struct VersionedRootSignatureDeserializerState {
    origin_version: D3D_ROOT_SIGNATURE_VERSION,
    desc_1_0: D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    desc_1_1: D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    _params_1_0: Box<[D3D12_ROOT_PARAMETER]>,
    _ranges_1_0: Box<[Box<[D3D12_DESCRIPTOR_RANGE]>]>,
    _params_1_1: Box<[D3D12_ROOT_PARAMETER1]>,
    _ranges_1_1: Box<[Box<[D3D12_DESCRIPTOR_RANGE1]>]>,
    _samplers: Box<[D3D12_STATIC_SAMPLER_DESC]>,
}

// SAFETY: All pointers inside `desc_1_0`, `desc_1_1`, and parameter tables point
// exclusively to heap-pinned boxed slices owned by this struct for its entire lifetime.
unsafe impl Send for VersionedRootSignatureDeserializerState {}
// SAFETY: Same as `Send`; all owned slices are immutable after construction.
unsafe impl Sync for VersionedRootSignatureDeserializerState {}

impl ComImpl for VersionedRootSignatureDeserializerState {
    const IIDS: &'static [GUID] = &[IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER];
}

/// `ID3D12VersionedRootSignatureDeserializer` COM object type.
pub type ID3D12VersionedRootSignatureDeserializer = ComObject<
    ID3D12VersionedRootSignatureDeserializerVtbl,
    VersionedRootSignatureDeserializerState,
>;

static VERSIONED_ROOT_SIG_DESER_VTBL: ID3D12VersionedRootSignatureDeserializerVtbl =
    ID3D12VersionedRootSignatureDeserializerVtbl {
        unknown: unknown_vtbl::<
            ID3D12VersionedRootSignatureDeserializerVtbl,
            VersionedRootSignatureDeserializerState,
        >(),
        get_root_signature_desc_at_version: versioned_root_sig_deser_get_desc_at_version,
        get_unconverted_root_signature_desc: versioned_root_sig_deser_get_unconverted_desc,
    };

nyxia_guest_fn! {
unsafe extern "win64" fn versioned_root_sig_deser_get_desc_at_version(
    this: *mut c_void,
    convert_to_version: D3D_ROOT_SIGNATURE_VERSION,
    pp_desc: *mut *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> HRESULT {
    if pp_desc.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_desc = std::ptr::null() };
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `ID3D12VersionedRootSignatureDeserializer` COM object.
    let obj = unsafe { &*(this as *const ID3D12VersionedRootSignatureDeserializer) };
    match convert_to_version {
        D3D_ROOT_SIGNATURE_VERSION_1_0 => {
            // SAFETY: Checked non-null.
            unsafe { *pp_desc = &raw const obj.state.desc_1_0 };
            S_OK
        }
        D3D_ROOT_SIGNATURE_VERSION_1_1 => {
            // SAFETY: Checked non-null.
            unsafe { *pp_desc = &raw const obj.state.desc_1_1 };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn versioned_root_sig_deser_get_unconverted_desc(
    this: *mut c_void,
) -> *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
    if this.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `this` is a valid `ID3D12VersionedRootSignatureDeserializer` COM object.
    let obj = unsafe { &*(this as *const ID3D12VersionedRootSignatureDeserializer) };
    if obj.state.origin_version == D3D_ROOT_SIGNATURE_VERSION_1_0 {
        &raw const obj.state.desc_1_0
    } else {
        &raw const obj.state.desc_1_1
    }
}
}

/// Deserialize a `NYRS` root signature byte blob into an
/// `ID3D12VersionedRootSignatureDeserializer` COM object.
#[must_use]
pub fn create_versioned_root_signature_deserializer(
    bytes: &[u8],
) -> Option<ComPtr<ID3D12VersionedRootSignatureDeserializer>> {
    let (nyrs, meta) = NyrsRootSignature::decode_with_meta(bytes)?;
    let mut flags = meta.flags;
    let mut ranges_1_0_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE]>> = Vec::new();
    let mut params_1_0: Vec<D3D12_ROOT_PARAMETER> = Vec::new();
    let mut ranges_1_1_storage: Vec<Box<[D3D12_DESCRIPTOR_RANGE1]>> = Vec::new();
    let mut params_1_1: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut table_idx = 0usize;

    for (p_idx, p) in nyrs.parameters.iter().enumerate() {
        let vis = meta
            .param_visibilities
            .get(p_idx)
            .copied()
            .unwrap_or(D3D12_SHADER_VISIBILITY_ALL);
        let desc_flags = meta.param_descriptor_flags.get(p_idx).copied().unwrap_or(0);
        match p {
            RootParamMeta::Constants {
                shader_register,
                register_space,
                dword_count,
            } => {
                let constants = D3D12_ROOT_CONSTANTS {
                    shader_register: *shader_register,
                    register_space: *register_space,
                    num_32bit_values: *dword_count,
                };
                params_1_0.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    u: D3D12_ROOT_PARAMETER_UNION { constants },
                    shader_visibility: vis,
                });
                params_1_1.push(D3D12_ROOT_PARAMETER1 {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    u: D3D12_ROOT_PARAMETER1_UNION { constants },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::Cbv {
                shader_register,
                register_space,
            }
            | RootParamMeta::Srv {
                shader_register,
                register_space,
            }
            | RootParamMeta::Uav {
                shader_register,
                register_space,
            } => {
                let param_type = match p {
                    RootParamMeta::Cbv { .. } => D3D12_ROOT_PARAMETER_TYPE_CBV,
                    RootParamMeta::Srv { .. } => D3D12_ROOT_PARAMETER_TYPE_SRV,
                    _ => D3D12_ROOT_PARAMETER_TYPE_UAV,
                };
                params_1_0.push(D3D12_ROOT_PARAMETER {
                    parameter_type: param_type,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        descriptor: D3D12_ROOT_DESCRIPTOR {
                            shader_register: *shader_register,
                            register_space: *register_space,
                        },
                    },
                    shader_visibility: vis,
                });
                params_1_1.push(D3D12_ROOT_PARAMETER1 {
                    parameter_type: param_type,
                    u: D3D12_ROOT_PARAMETER1_UNION {
                        descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            shader_register: *shader_register,
                            register_space: *register_space,
                            flags: desc_flags,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::Table {
                shader_register,
                register_space,
                ranges,
            } => {
                let r_flags = meta.table_range_flags.get(table_idx);
                table_idx += 1;
                let mut next_reg = *shader_register;
                let mut offset = 0u32;
                let mut r_1_0 = Vec::with_capacity(ranges.len());
                let mut r_1_1 = Vec::with_capacity(ranges.len());
                for (r_idx, r) in ranges.iter().enumerate() {
                    let range_type = descriptor_kind_to_d3d12(r.kind);
                    let rf = r_flags.and_then(|v| v.get(r_idx).copied()).unwrap_or(0);
                    r_1_0.push(D3D12_DESCRIPTOR_RANGE {
                        range_type,
                        num_descriptors: r.count,
                        base_shader_register: next_reg,
                        register_space: *register_space,
                        offset_in_descriptors_from_table_start: offset,
                    });
                    r_1_1.push(D3D12_DESCRIPTOR_RANGE1 {
                        range_type,
                        num_descriptors: r.count,
                        base_shader_register: next_reg,
                        register_space: *register_space,
                        flags: rf,
                        offset_in_descriptors_from_table_start: offset,
                    });
                    next_reg = next_reg.saturating_add(r.count);
                    offset = offset.saturating_add(r.count);
                }
                let box_1_0 = r_1_0.into_boxed_slice();
                let box_1_1 = r_1_1.into_boxed_slice();
                let ptr_1_0 = if box_1_0.is_empty() {
                    std::ptr::null()
                } else {
                    box_1_0.as_ptr()
                };
                let ptr_1_1 = if box_1_1.is_empty() {
                    std::ptr::null()
                } else {
                    box_1_1.as_ptr()
                };
                let count = box_1_0.len() as u32;
                ranges_1_0_storage.push(box_1_0);
                ranges_1_1_storage.push(box_1_1);
                params_1_0.push(D3D12_ROOT_PARAMETER {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    u: D3D12_ROOT_PARAMETER_UNION {
                        descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                            num_descriptor_ranges: count,
                            p_descriptor_ranges: ptr_1_0,
                        },
                    },
                    shader_visibility: vis,
                });
                params_1_1.push(D3D12_ROOT_PARAMETER1 {
                    parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    u: D3D12_ROOT_PARAMETER1_UNION {
                        descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            num_descriptor_ranges: count,
                            p_descriptor_ranges: ptr_1_1,
                        },
                    },
                    shader_visibility: vis,
                });
            }
            RootParamMeta::ResourceHeap => {
                flags |= D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
            }
            RootParamMeta::SamplerHeap => {
                flags |= D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
            }
        }
    }

    let samplers: Box<[D3D12_STATIC_SAMPLER_DESC]> = nyrs
        .static_samplers
        .iter()
        .enumerate()
        .map(|(s_idx, s)| D3D12_STATIC_SAMPLER_DESC {
            filter: filter_to_d3d12(s.desc.filter, s.desc.mip_filter)
                | if s.desc.compare.is_some() { 0x80 } else { 0 },
            address_u: address_mode_to_d3d12(s.desc.address_u),
            address_v: address_mode_to_d3d12(s.desc.address_v),
            address_w: address_mode_to_d3d12(s.desc.address_w),
            mip_lod_bias: s.desc.mip_lod_bias,
            max_anisotropy: s.desc.max_anisotropy,
            comparison_func: s.desc.compare.map_or(1, compare_op_to_d3d12),
            border_color: border_color_to_d3d12(s.desc.border_color),
            min_lod: s.desc.min_lod,
            max_lod: s.desc.max_lod,
            shader_register: s.shader_register,
            register_space: s.register_space,
            shader_visibility: meta
                .sampler_visibilities
                .get(s_idx)
                .copied()
                .unwrap_or(D3D12_SHADER_VISIBILITY_ALL),
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let params_1_0_box = params_1_0.into_boxed_slice();
    let ranges_1_0_box = ranges_1_0_storage.into_boxed_slice();
    let params_1_1_box = params_1_1.into_boxed_slice();
    let ranges_1_1_box = ranges_1_1_storage.into_boxed_slice();
    let samplers_ptr = if samplers.is_empty() {
        std::ptr::null()
    } else {
        samplers.as_ptr()
    };

    let d1_0 = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params_1_0_box.len() as u32,
        p_parameters: if params_1_0_box.is_empty() {
            std::ptr::null()
        } else {
            params_1_0_box.as_ptr()
        },
        num_static_samplers: samplers.len() as u32,
        p_static_samplers: samplers_ptr,
        flags,
    };
    let d1_1 = D3D12_ROOT_SIGNATURE_DESC1 {
        num_parameters: params_1_1_box.len() as u32,
        p_parameters: if params_1_1_box.is_empty() {
            std::ptr::null()
        } else {
            params_1_1_box.as_ptr()
        },
        num_static_samplers: samplers.len() as u32,
        p_static_samplers: samplers_ptr,
        flags,
    };

    Some(ComObject::new(
        &VERSIONED_ROOT_SIG_DESER_VTBL,
        VersionedRootSignatureDeserializerState {
            origin_version: meta.origin_version,
            desc_1_0: D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                version: D3D_ROOT_SIGNATURE_VERSION_1_0,
                u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION { desc_1_0: d1_0 },
            },
            desc_1_1: D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION { desc_1_1: d1_1 },
            },
            _params_1_0: params_1_0_box,
            _ranges_1_0: ranges_1_0_box,
            _params_1_1: params_1_1_box,
            _ranges_1_1: ranges_1_1_box,
            _samplers: samplers,
        },
    ))
}

fn range_type_to_kind(range_type: u32) -> Result<DescriptorKind, (HRESULT, String)> {
    match range_type {
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV => Ok(DescriptorKind::ShaderResourceView),
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV => Ok(DescriptorKind::UnorderedAccessView),
        D3D12_DESCRIPTOR_RANGE_TYPE_CBV => Ok(DescriptorKind::ConstantBufferView),
        D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER => Ok(DescriptorKind::Sampler),
        other => Err((
            E_INVALIDARG,
            format!("unsupported descriptor range type: {other}"),
        )),
    }
}

fn convert_static_samplers(
    num: u32,
    ptr: *const D3D12_STATIC_SAMPLER_DESC,
) -> Result<Vec<StaticSampler>, (HRESULT, String)> {
    if num == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err((
            E_INVALIDARG,
            "num_static_samplers > 0 with null p_static_samplers".to_owned(),
        ));
    }
    // SAFETY: Caller guarantees `num` valid `D3D12_STATIC_SAMPLER_DESC` elements at `ptr`.
    let slice = unsafe { std::slice::from_raw_parts(ptr, num as usize) };
    let mut out = Vec::with_capacity(slice.len());
    for s in slice {
        let border_color = match s.border_color {
            1 => [0.0, 0.0, 0.0, 1.0],
            2 => [1.0, 1.0, 1.0, 1.0],
            _ => [0.0, 0.0, 0.0, 0.0],
        };
        let sampler_desc = D3D12_SAMPLER_DESC {
            filter: s.filter,
            address_u: s.address_u,
            address_v: s.address_v,
            address_w: s.address_w,
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison_func,
            border_color,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
        };
        out.push(StaticSampler {
            shader_register: s.shader_register,
            register_space: s.register_space,
            desc: d3d12_sampler_to_gantry(&sampler_desc),
        });
    }
    Ok(out)
}

/// Serialize a [`D3D12_ROOT_SIGNATURE_DESC`] into Nyxia's `NYRS` binary format.
///
/// # Safety
/// Pointer fields in `desc` (`p_parameters`, `p_static_samplers`, and nested
/// `p_descriptor_ranges`) must be valid for their declared counts when non-zero.
pub unsafe fn serialize_root_signature_desc(
    desc: &D3D12_ROOT_SIGNATURE_DESC,
) -> Result<Vec<u8>, (HRESULT, String)> {
    let mut parameters = Vec::with_capacity(desc.num_parameters as usize);
    let mut param_visibilities = Vec::with_capacity(desc.num_parameters as usize);
    let mut table_range_flags = Vec::new();
    if desc.num_parameters > 0 {
        if desc.p_parameters.is_null() {
            return Err((
                E_INVALIDARG,
                "num_parameters > 0 with null p_parameters".to_owned(),
            ));
        }
        // SAFETY: Checked non-null; caller guarantees `num_parameters` elements.
        let params =
            unsafe { std::slice::from_raw_parts(desc.p_parameters, desc.num_parameters as usize) };
        for p in params {
            param_visibilities.push(p.shader_visibility);
            let meta = match p.parameter_type {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    // SAFETY: `parameter_type == DESCRIPTOR_TABLE` selects `u.descriptor_table`.
                    let tbl = unsafe { p.u.descriptor_table };
                    let mut ranges = Vec::with_capacity(tbl.num_descriptor_ranges as usize);
                    let mut base_reg = 0u32;
                    let mut reg_space = 0u32;
                    if tbl.num_descriptor_ranges > 0 {
                        if tbl.p_descriptor_ranges.is_null() {
                            return Err((
                                E_INVALIDARG,
                                "num_descriptor_ranges > 0 with null p_descriptor_ranges"
                                    .to_owned(),
                            ));
                        }
                        // SAFETY: Checked non-null; caller guarantees `num_descriptor_ranges` elements.
                        let raw_ranges = unsafe {
                            std::slice::from_raw_parts(
                                tbl.p_descriptor_ranges,
                                tbl.num_descriptor_ranges as usize,
                            )
                        };
                        if let Some(first) = raw_ranges.first() {
                            base_reg = first.base_shader_register;
                            reg_space = first.register_space;
                        }
                        for r in raw_ranges {
                            ranges.push(TableRange {
                                kind: range_type_to_kind(r.range_type)?,
                                count: r.num_descriptors,
                            });
                        }
                    }
                    table_range_flags.push(vec![0u32; ranges.len()]);
                    RootParamMeta::Table {
                        shader_register: base_reg,
                        register_space: reg_space,
                        ranges,
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    // SAFETY: `parameter_type == 32BIT_CONSTANTS` selects `u.constants`.
                    let c = unsafe { p.u.constants };
                    RootParamMeta::Constants {
                        shader_register: c.shader_register,
                        register_space: c.register_space,
                        dword_count: c.num_32bit_values,
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_CBV => {
                    // SAFETY: `parameter_type == CBV` selects `u.descriptor`.
                    let d = unsafe { p.u.descriptor };
                    RootParamMeta::Cbv {
                        shader_register: d.shader_register,
                        register_space: d.register_space,
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_SRV => {
                    // SAFETY: `parameter_type == SRV` selects `u.descriptor`.
                    let d = unsafe { p.u.descriptor };
                    RootParamMeta::Srv {
                        shader_register: d.shader_register,
                        register_space: d.register_space,
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_UAV => {
                    // SAFETY: `parameter_type == UAV` selects `u.descriptor`.
                    let d = unsafe { p.u.descriptor };
                    RootParamMeta::Uav {
                        shader_register: d.shader_register,
                        register_space: d.register_space,
                    }
                }
                other => {
                    return Err((
                        E_INVALIDARG,
                        format!("unsupported root parameter type: {other}"),
                    ));
                }
            };
            parameters.push(meta);
        }
    }
    if (desc.flags & D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED) != 0 {
        parameters.push(RootParamMeta::ResourceHeap);
    }
    if (desc.flags & D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED) != 0 {
        parameters.push(RootParamMeta::SamplerHeap);
    }

    let static_samplers =
        convert_static_samplers(desc.num_static_samplers, desc.p_static_samplers)?;
    let sampler_visibilities = if desc.num_static_samplers > 0 && !desc.p_static_samplers.is_null()
    {
        // SAFETY: Validated inside `convert_static_samplers`.
        unsafe {
            std::slice::from_raw_parts(desc.p_static_samplers, desc.num_static_samplers as usize)
        }
        .iter()
        .map(|s| s.shader_visibility)
        .collect()
    } else {
        Vec::new()
    };
    let nyrs = NyrsRootSignature {
        parameters,
        static_samplers,
    };
    let deser_meta = NyrsDeserMeta {
        origin_version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        flags: desc.flags,
        param_visibilities,
        param_descriptor_flags: Vec::new(),
        table_range_flags,
        sampler_visibilities,
    };
    Ok(nyrs.encode_with_meta(&deser_meta))
}

/// Serialize a [`D3D12_VERSIONED_ROOT_SIGNATURE_DESC`] into Nyxia's `NYRS` binary format.
///
/// # Safety
/// Pointer fields in `desc` must be valid for their declared counts when non-zero.
pub unsafe fn serialize_versioned_root_signature_desc(
    desc: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> Result<Vec<u8>, (HRESULT, String)> {
    match desc.version {
        D3D_ROOT_SIGNATURE_VERSION_1_0 => {
            // SAFETY: `version == 1.0` selects `u.desc_1_0`.
            let d = unsafe { &desc.u.desc_1_0 };
            unsafe { serialize_root_signature_desc(d) }
        }
        D3D_ROOT_SIGNATURE_VERSION_1_1 => {
            // SAFETY: `version == 1.1` selects `u.desc_1_1`.
            let d = unsafe { &desc.u.desc_1_1 };
            let mut parameters = Vec::with_capacity(d.num_parameters as usize);
            let mut param_visibilities = Vec::with_capacity(d.num_parameters as usize);
            let mut param_descriptor_flags = Vec::with_capacity(d.num_parameters as usize);
            let mut table_range_flags = Vec::new();
            if d.num_parameters > 0 {
                if d.p_parameters.is_null() {
                    return Err((
                        E_INVALIDARG,
                        "num_parameters > 0 with null p_parameters".to_owned(),
                    ));
                }
                // SAFETY: Checked non-null; caller guarantees `num_parameters` elements.
                let params = unsafe {
                    std::slice::from_raw_parts(d.p_parameters, d.num_parameters as usize)
                };
                for p in params {
                    param_visibilities.push(p.shader_visibility);
                    let mut desc_flags = 0u32;
                    let meta = match p.parameter_type {
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                            // SAFETY: `parameter_type == DESCRIPTOR_TABLE` selects `u.descriptor_table`.
                            let tbl = unsafe { p.u.descriptor_table };
                            let mut ranges = Vec::with_capacity(tbl.num_descriptor_ranges as usize);
                            let mut r_flags =
                                Vec::with_capacity(tbl.num_descriptor_ranges as usize);
                            let mut base_reg = 0u32;
                            let mut reg_space = 0u32;
                            if tbl.num_descriptor_ranges > 0 {
                                if tbl.p_descriptor_ranges.is_null() {
                                    return Err((
                                        E_INVALIDARG,
                                        "num_descriptor_ranges > 0 with null p_descriptor_ranges"
                                            .to_owned(),
                                    ));
                                }
                                // SAFETY: Checked non-null.
                                let raw_ranges = unsafe {
                                    std::slice::from_raw_parts(
                                        tbl.p_descriptor_ranges,
                                        tbl.num_descriptor_ranges as usize,
                                    )
                                };
                                if let Some(first) = raw_ranges.first() {
                                    base_reg = first.base_shader_register;
                                    reg_space = first.register_space;
                                }
                                for r in raw_ranges {
                                    r_flags.push(r.flags);
                                    ranges.push(TableRange {
                                        kind: range_type_to_kind(r.range_type)?,
                                        count: r.num_descriptors,
                                    });
                                }
                            }
                            table_range_flags.push(r_flags);
                            RootParamMeta::Table {
                                shader_register: base_reg,
                                register_space: reg_space,
                                ranges,
                            }
                        }
                        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                            // SAFETY: `parameter_type == 32BIT_CONSTANTS` selects `u.constants`.
                            let c = unsafe { p.u.constants };
                            RootParamMeta::Constants {
                                shader_register: c.shader_register,
                                register_space: c.register_space,
                                dword_count: c.num_32bit_values,
                            }
                        }
                        D3D12_ROOT_PARAMETER_TYPE_CBV => {
                            // SAFETY: `parameter_type == CBV` selects `u.descriptor`.
                            let rd = unsafe { p.u.descriptor };
                            desc_flags = rd.flags;
                            RootParamMeta::Cbv {
                                shader_register: rd.shader_register,
                                register_space: rd.register_space,
                            }
                        }
                        D3D12_ROOT_PARAMETER_TYPE_SRV => {
                            // SAFETY: `parameter_type == SRV` selects `u.descriptor`.
                            let rd = unsafe { p.u.descriptor };
                            desc_flags = rd.flags;
                            RootParamMeta::Srv {
                                shader_register: rd.shader_register,
                                register_space: rd.register_space,
                            }
                        }
                        D3D12_ROOT_PARAMETER_TYPE_UAV => {
                            // SAFETY: `parameter_type == UAV` selects `u.descriptor`.
                            let rd = unsafe { p.u.descriptor };
                            desc_flags = rd.flags;
                            RootParamMeta::Uav {
                                shader_register: rd.shader_register,
                                register_space: rd.register_space,
                            }
                        }
                        other => {
                            return Err((
                                E_INVALIDARG,
                                format!("unsupported root parameter type: {other}"),
                            ));
                        }
                    };
                    param_descriptor_flags.push(desc_flags);
                    parameters.push(meta);
                }
            }
            if (d.flags & D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED) != 0 {
                parameters.push(RootParamMeta::ResourceHeap);
            }
            if (d.flags & D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED) != 0 {
                parameters.push(RootParamMeta::SamplerHeap);
            }
            let static_samplers =
                convert_static_samplers(d.num_static_samplers, d.p_static_samplers)?;
            let sampler_visibilities = if d.num_static_samplers > 0
                && !d.p_static_samplers.is_null()
            {
                // SAFETY: Validated inside `convert_static_samplers`.
                unsafe {
                    std::slice::from_raw_parts(d.p_static_samplers, d.num_static_samplers as usize)
                }
                .iter()
                .map(|s| s.shader_visibility)
                .collect()
            } else {
                Vec::new()
            };
            let deser_meta = NyrsDeserMeta {
                origin_version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                flags: d.flags,
                param_visibilities,
                param_descriptor_flags,
                table_range_flags,
                sampler_visibilities,
            };
            Ok(NyrsRootSignature {
                parameters,
                static_samplers,
            }
            .encode_with_meta(&deser_meta))
        }
        other => Err((
            E_INVALIDARG,
            format!("unsupported root signature version: {other}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
    };
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, SwapchainId, TextureId, TextureViewId,
    };
    use std::sync::Mutex;

    /// Minimal wrapper around `MockHost` enforcing Gantry's `vkhost/roots.rs` rules
    /// and capturing the coalesced `RootParameter::Table` ranges sent to the host.
    struct ValidatingRootHost {
        inner: MockHost,
        captured_tables: Mutex<Vec<(u32, u32, Vec<TableRange>)>>,
        last_push_dwords: Mutex<u64>,
    }

    impl ValidatingRootHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                captured_tables: Mutex::new(Vec::new()),
                last_push_dwords: Mutex::new(0),
            }
        }
    }

    impl HostGpu for ValidatingRootHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            let mut cost = 0u64;
            let mut at = 0u64;
            let mut tables = Vec::new();
            for p in desc.parameters {
                match *p {
                    RootParameter::Constants { dword_count, .. } => {
                        cost += u64::from(dword_count);
                        at += u64::from(dword_count);
                    }
                    RootParameter::Cbv { .. }
                    | RootParameter::Srv { .. }
                    | RootParameter::Uav { .. } => {
                        cost += 2;
                        at = at.next_multiple_of(4) + 4;
                    }
                    RootParameter::Table {
                        shader_register,
                        register_space,
                        ranges,
                    } => {
                        if ranges.is_empty() || ranges.iter().any(|r| r.count == 0) {
                            return Err(GpuError::InvalidArgument("empty descriptor table"));
                        }
                        let has_sampler = ranges
                            .iter()
                            .any(|r| matches!(r.kind, DescriptorKind::Sampler));
                        let has_view = ranges
                            .iter()
                            .any(|r| !matches!(r.kind, DescriptorKind::Sampler));
                        if has_sampler && has_view {
                            return Err(GpuError::Unsupported(
                                "descriptor table mixes samplers and views",
                            ));
                        }
                        let mut next = 0u64;
                        for r in ranges {
                            let first = u64::from(shader_register) + next;
                            let end = first + u64::from(r.count);
                            if end - 1 > u64::from(u32::MAX) {
                                return Err(GpuError::InvalidArgument("root register range"));
                            }
                            next += u64::from(r.count);
                        }
                        cost += 1;
                        at = at.next_multiple_of(2) + 2 * ranges.len() as u64;
                        tables.push((shader_register, register_space, ranges.to_vec()));
                    }
                    RootParameter::ResourceHeap | RootParameter::SamplerHeap => {
                        at = at.next_multiple_of(4) + 4;
                    }
                    _ => return Err(GpuError::Unsupported("root parameter")),
                }
            }
            if cost > 64 {
                return Err(GpuError::Unsupported("root signature exceeds 64 dwords"));
            }
            if !desc.static_samplers.is_empty() {
                at = at.next_multiple_of(2) + 2;
            }
            if at > 64 {
                return Err(GpuError::Unsupported(
                    "root signature exceeds push constants",
                ));
            }
            *self.last_push_dwords.lock().unwrap() = at;
            *self.captured_tables.lock().unwrap() = tables;
            // MockHost::new() opts out of descriptor_heap_roots; delegate with an empty
            // descriptor once all Gantry vkhost/roots.rs invariants above have passed.
            if desc
                .parameters
                .iter()
                .any(|p| matches!(p, RootParameter::ResourceHeap | RootParameter::SamplerHeap))
            {
                self.inner
                    .create_root_signature(&RootSignatureDesc::new(&[]))
            } else {
                self.inner.create_root_signature(desc)
            }
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    #[test]
    fn coalesce_host_table_ranges_handles_valid_and_preserves_invalid() {
        // Multi-range mixed non-sampler views coalesce to one SRV range.
        let views = [
            TableRange::new(DescriptorKind::ConstantBufferView, 2),
            TableRange::new(DescriptorKind::ShaderResourceView, 4),
            TableRange::new(DescriptorKind::UnorderedAccessView, 3),
        ];
        assert_eq!(
            coalesce_host_table_ranges(&views),
            vec![TableRange::new(DescriptorKind::ShaderResourceView, 9)]
        );

        // Multi-range samplers coalesce to one Sampler range.
        let samplers = [
            TableRange::new(DescriptorKind::Sampler, 2),
            TableRange::new(DescriptorKind::Sampler, 5),
        ];
        assert_eq!(
            coalesce_host_table_ranges(&samplers),
            vec![TableRange::new(DescriptorKind::Sampler, 7)]
        );

        // Empty table stays empty (host returns InvalidArgument("empty descriptor table")).
        assert!(coalesce_host_table_ranges(&[]).is_empty());

        // Zero-count range stays uncoalesced.
        let zero = [
            TableRange::new(DescriptorKind::ShaderResourceView, 2),
            TableRange::new(DescriptorKind::UnorderedAccessView, 0),
        ];
        assert_eq!(
            coalesce_host_table_ranges(&zero),
            vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 2),
                TableRange::new(DescriptorKind::ShaderResourceView, 0),
            ]
        );

        // Mixed sampler + view stays uncoalesced.
        let mixed = [
            TableRange::new(DescriptorKind::ShaderResourceView, 1),
            TableRange::new(DescriptorKind::Sampler, 1),
        ];
        assert_eq!(coalesce_host_table_ranges(&mixed), mixed.to_vec());

        // u32 total-count overflow stays uncoalesced.
        let overflow = [
            TableRange::new(DescriptorKind::ShaderResourceView, u32::MAX),
            TableRange::new(DescriptorKind::UnorderedAccessView, 2),
        ];
        assert_eq!(
            coalesce_host_table_ranges(&overflow),
            vec![
                TableRange::new(DescriptorKind::ShaderResourceView, u32::MAX),
                TableRange::new(DescriptorKind::ShaderResourceView, 2),
            ]
        );

        // Verify host rejects each invalid case with its exact error.
        let host = ValidatingRootHost::new();
        for (ranges, expected) in [
            (vec![], GpuError::InvalidArgument("empty descriptor table")),
            (
                zero.to_vec(),
                GpuError::InvalidArgument("empty descriptor table"),
            ),
            (
                mixed.to_vec(),
                GpuError::Unsupported("descriptor table mixes samplers and views"),
            ),
            (
                overflow.to_vec(),
                GpuError::InvalidArgument("root register range"),
            ),
        ] {
            let rs = NyrsRootSignature {
                parameters: vec![RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges,
                }],
                static_samplers: Vec::new(),
            };
            assert_eq!(rs.create_on_host(&host).unwrap_err(), expected);
        }
    }

    #[test]
    fn create_on_host_coalesces_268_ranges_with_heap_and_22_static_samplers() {
        let host = ValidatingRootHost::new();
        let table_a: Vec<TableRange> = (0..180u32)
            .map(|i| {
                let kind = match i % 3 {
                    0 => DescriptorKind::ConstantBufferView,
                    1 => DescriptorKind::ShaderResourceView,
                    _ => DescriptorKind::UnorderedAccessView,
                };
                TableRange::new(kind, 1)
            })
            .collect();
        let table_b: Vec<TableRange> = (0..88u32)
            .map(|_| TableRange::new(DescriptorKind::ShaderResourceView, 1))
            .collect();
        let static_samplers: Vec<StaticSampler> = (0..22u32)
            .map(|shader_register| StaticSampler {
                shader_register,
                register_space: 0,
                desc: SamplerDesc::default(),
            })
            .collect();
        let rs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: table_a,
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 1,
                    ranges: table_b,
                },
                RootParamMeta::ResourceHeap,
            ],
            static_samplers,
        };
        rs.create_on_host(&host)
            .expect("coalesced 268-range root signature should fit push constants");
        // Table A (2) + Table B (2) + ResourceHeap (4) + static samplers (2) = 10 dwords.
        assert_eq!(*host.last_push_dwords.lock().unwrap(), 10);
        assert_eq!(
            *host.captured_tables.lock().unwrap(),
            vec![
                (
                    0,
                    0,
                    vec![TableRange::new(DescriptorKind::ShaderResourceView, 180)]
                ),
                (
                    0,
                    1,
                    vec![TableRange::new(DescriptorKind::ShaderResourceView, 88)]
                ),
            ]
        );
        // Original metadata stays untouched for deserialization/diagnostics.
        let RootParamMeta::Table { ranges: orig_a, .. } = &rs.parameters[0] else {
            panic!("expected table");
        };
        assert_eq!(orig_a.len(), 180);
        let RootParamMeta::Table { ranges: orig_b, .. } = &rs.parameters[1] else {
            panic!("expected table");
        };
        assert_eq!(orig_b.len(), 88);
    }

    #[test]
    fn hash_into_matches_encode_blake3_and_distinguishes_signatures() {
        let signatures = [
            NyrsRootSignature::default(),
            NyrsRootSignature {
                parameters: vec![RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 1,
                    dword_count: 8,
                }],
                static_samplers: Vec::new(),
            },
            NyrsRootSignature {
                parameters: vec![
                    RootParamMeta::Constants {
                        shader_register: 0,
                        register_space: 0,
                        dword_count: 4,
                    },
                    RootParamMeta::Cbv {
                        shader_register: 1,
                        register_space: 2,
                    },
                    RootParamMeta::Srv {
                        shader_register: 2,
                        register_space: 3,
                    },
                    RootParamMeta::Uav {
                        shader_register: 3,
                        register_space: 4,
                    },
                    RootParamMeta::Table {
                        shader_register: 4,
                        register_space: 5,
                        ranges: vec![
                            TableRange::new(DescriptorKind::ConstantBufferView, 2),
                            TableRange::new(DescriptorKind::ShaderResourceView, 4),
                            TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                            TableRange::new(DescriptorKind::Sampler, 1),
                        ],
                    },
                    RootParamMeta::ResourceHeap,
                    RootParamMeta::SamplerHeap,
                ],
                static_samplers: vec![
                    StaticSampler {
                        shader_register: 0,
                        register_space: 0,
                        desc: SamplerDesc {
                            filter: Filter::Linear,
                            mip_filter: Filter::Nearest,
                            address_u: AddressMode::Mirror,
                            address_v: AddressMode::Clamp,
                            address_w: AddressMode::Border,
                            mip_lod_bias: -0.5,
                            max_anisotropy: 8,
                            compare: Some(CompareOp::LessEqual),
                            min_lod: 1.0,
                            max_lod: 12.0,
                            border_color: BorderColor::OpaqueWhite,
                        },
                    },
                    StaticSampler {
                        shader_register: 1,
                        register_space: 2,
                        desc: SamplerDesc {
                            filter: Filter::Nearest,
                            mip_filter: Filter::Linear,
                            address_u: AddressMode::Wrap,
                            address_v: AddressMode::MirrorOnce,
                            address_w: AddressMode::Wrap,
                            mip_lod_bias: 0.25,
                            max_anisotropy: 1,
                            compare: None,
                            min_lod: 0.0,
                            max_lod: 4.0,
                            border_color: BorderColor::OpaqueBlack,
                        },
                    },
                ],
            },
            NyrsRootSignature {
                parameters: vec![RootParamMeta::ResourceHeap],
                static_samplers: Vec::new(),
            },
            NyrsRootSignature {
                parameters: vec![RootParamMeta::SamplerHeap],
                static_samplers: Vec::new(),
            },
        ];

        let mut digests = HashSet::new();
        for rs in &signatures {
            let mut hasher_stream = blake3::Hasher::new();
            rs.hash_into(&mut hasher_stream);
            let stream_digest = *hasher_stream.finalize().as_bytes();

            let mut hasher_encode = blake3::Hasher::new();
            hasher_encode.update(&rs.encode());
            let encode_digest = *hasher_encode.finalize().as_bytes();

            assert_eq!(stream_digest, encode_digest);
            assert!(
                digests.insert(stream_digest),
                "expected distinct root signature digests"
            );
        }

        // Mutating a public field immediately updates the streamed digest (no stale cache).
        let mut mutated = signatures[2].clone();
        mutated.parameters.push(RootParamMeta::Cbv {
            shader_register: 9,
            register_space: 0,
        });
        let mut hasher_stream = blake3::Hasher::new();
        mutated.hash_into(&mut hasher_stream);
        let mut hasher_encode = blake3::Hasher::new();
        hasher_encode.update(&mutated.encode());
        assert_eq!(
            hasher_stream.finalize().as_bytes(),
            hasher_encode.finalize().as_bytes()
        );
        assert!(!digests.contains(hasher_stream.finalize().as_bytes()));
    }

    #[test]
    fn intern_root_param_meta_shares_equal_layouts_and_separates_unequal() {
        let make_layout = |reg: u32, count: u32| {
            vec![
                RootParamMeta::Constants {
                    shader_register: reg,
                    register_space: 0,
                    dword_count: 4,
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 1,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, count)],
                },
                RootParamMeta::ResourceHeap,
            ]
        };

        let a = intern_root_param_meta(make_layout(0, 8));
        let b = intern_root_param_meta(make_layout(0, 8));
        assert!(Arc::ptr_eq(&a, &b));

        let c = intern_root_param_meta(make_layout(1, 8));
        assert!(!Arc::ptr_eq(&a, &c));

        let d = intern_root_param_meta(make_layout(0, 16));
        assert!(!Arc::ptr_eq(&a, &d));

        let weak = Arc::downgrade(&a);
        drop(a);
        drop(b);
        assert!(weak.upgrade().is_none());

        // Re-interning after drop produces a live canonical entry again.
        let e = intern_root_param_meta(make_layout(0, 8));
        let f = intern_root_param_meta(make_layout(0, 8));
        assert!(Arc::ptr_eq(&e, &f));
        assert_eq!(e.as_slice(), make_layout(0, 8).as_slice());
    }

    #[test]
    fn root_param_meta_interner_handles_hash_collisions_and_prunes_dead_weaks() {
        let interner = RootParamMetaInterner::default();
        let p0 = vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }];
        let p1 = vec![RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }];

        // Force both distinct layouts into the exact same bucket.
        let a = interner.intern_with_hash(42, p0.clone());
        let b = interner.intern_with_hash(42, p1.clone());
        let a2 = interner.intern_with_hash(42, p0.clone());
        let b2 = interner.intern_with_hash(42, p1.clone());
        assert!(!Arc::ptr_eq(&a, &b));
        assert!(Arc::ptr_eq(&a, &a2));
        assert!(Arc::ptr_eq(&b, &b2));

        // Drop `a` and re-insert `p1`: dead weak for `p0` is pruned from bucket 42.
        drop(a);
        drop(a2);
        let c = interner.intern_with_hash(42, p0.clone());
        assert!(!Arc::ptr_eq(&c, &b));
        {
            let guard = interner.inner.read().unwrap();
            assert_eq!(guard.buckets.get(&42).map(Vec::len), Some(2));
        }

        // Drop everything and insert enough unique layouts to trigger periodic whole-table pruning
        // (`a`, `b`, and `c` already accounted for 3 inserts).
        drop(b);
        drop(b2);
        drop(c);
        for i in 0..(ROOT_PARAM_META_PRUNE_THRESHOLD - 3) {
            let live = interner.intern(vec![RootParamMeta::Uav {
                shader_register: 1000 + i as u32,
                register_space: 0,
            }]);
            drop(live);
        }
        {
            let guard = interner.inner.read().unwrap();
            assert!(
                !guard.buckets.contains_key(&42),
                "empty dead collision bucket must be pruned"
            );
            assert_eq!(
                guard.buckets.len(),
                1,
                "only the triggering entry may remain right after prune"
            );
        }
    }
}
