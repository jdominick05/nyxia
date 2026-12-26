//! Clean-room shader container (`NYXS`) & SPIR-V bridge with BLAKE3 caching.

use gantry_host_api::descriptor::{
    AddressMode, CompareOp, Filter, SamplerBorder, SamplerDescEx, SamplerReduction,
};
use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::Usage;
use gfx10_spv::io::{Export, Input, Io, Target};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    EmitOptions, HeapKind, ParamWidths, RootBlock, RootShape, SgprBinding, VertexOptions,
    emit_compute_root_with, emit_fragment_root_with, emit_vertex_root_with,
};
use thiserror::Error;

#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use crate::shader_mem_cache::ParamWidthsSlot;
pub(crate) use crate::shader_mem_cache::{CachedGfx10Error, CachedShaderEntry, WalFileState};
pub use crate::shader_mem_cache::{
    CachedShaderErrorKind, ShaderCache, ShaderCacheKey, ShaderCacheStats, ShaderCompileResult,
};

/// Number of effective translation-family buckets stored in persistent `.spvcache` v6 files.
pub const TRANSLATOR_BUCKET_COUNT: usize = 5;

/// Effective translation-family bucket for scoped persistent `.spvcache` invalidation.
///
/// Format v6 stores a 32-byte fingerprint per bucket in the header and a 1-byte bucket/flag
/// tag per entry (`bits 0..7` = bucket index, `bit 7` = BVH-flagged entry) so edits limited
/// to one translation family or `SPIRV_BVH_EPOCH` drop only affected entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum TranslatorBucket {
    /// Raw SPIR-V passthrough or unrecognized blobs (depends on `SharedCore` only).
    Raw = 0,
    /// Clean-room `NYXS` shader container (`NYXS_MAGIC`).
    Nyxs = 1,
    /// SM4/5 DXBC container (`SHEX`/`SHDR`), malformed DXBC, or unsupported DXBC.
    Dxbc = 2,
    /// DXIL (SM 6.x LLVM bitcode) inside a DXBC container.
    Dxil = 3,
    /// Console `NOBC`/`FSSM` GFX10.3 payload inside a DXBC `DXIL` chunk.
    NobcFssm = 4,
}

impl TranslatorBucket {
    /// All buckets in dense index order (`0..TRANSLATOR_BUCKET_COUNT`).
    pub const ALL: [Self; TRANSLATOR_BUCKET_COUNT] = [
        Self::Raw,
        Self::Nyxs,
        Self::Dxbc,
        Self::Dxil,
        Self::NobcFssm,
    ];

    /// Decode a serialized 1-byte bucket tag.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Raw),
            1 => Some(Self::Nyxs),
            2 => Some(Self::Dxbc),
            3 => Some(Self::Dxil),
            4 => Some(Self::NobcFssm),
            _ => None,
        }
    }

    /// Dense array index matching `SHADER_CACHE_BUCKET_FINGERPRINTS`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Stable lowercase bucket name for diagnostics and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Nyxs => "nyxs",
            Self::Dxbc => "dxbc",
            Self::Dxil => "dxil",
            Self::NobcFssm => "nobc_fssm",
        }
    }
}

/// Deterministically classify a shader blob into its effective [`TranslatorBucket`].
///
/// Mirrors [`compile_shader_blob_with_root_options_meta`] dispatch order and fails closed
/// on malformed containers so stale SPIR-V can never be served from disk.
#[must_use]
pub fn classify_shader_bucket(bytes: &[u8]) -> TranslatorBucket {
    if bytes.len() < 4 {
        return TranslatorBucket::Raw;
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic == SPIRV_MAGIC {
        return TranslatorBucket::Raw;
    }
    if bytes[..4] == NYXS_MAGIC {
        return TranslatorBucket::Nyxs;
    }
    if bytes[..4] == crate::dxbc::DXBC_MAGIC {
        return crate::dxbc::classify_dxbc_bucket(bytes);
    }
    TranslatorBucket::Raw
}

/// SPIR-V magic word (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Clean-room `NYXS` shader package magic bytes.
pub const NYXS_MAGIC: [u8; 4] = *b"NYXS";

/// Current `NYXS` shader package format version.
pub const NYXS_VERSION: u32 = 1;

/// Errors produced by shader decoding, `gfx10-spv` compilation, or validation.
#[derive(Debug, Error)]
pub enum ShaderBridgeError {
    /// Input blob is empty or truncated.
    #[error("malformed shader blob: {0}")]
    Malformed(&'static str),
    /// Unsupported shader stage or format version.
    #[error("unsupported shader format or stage: {0}")]
    Unsupported(&'static str),
    /// DXBC container contains DXIL (SM 6.x LLVM bitcode), which is unsupported.
    #[error("unsupported DXIL shader: {0}")]
    UnsupportedDxil(&'static str),
    /// `gfx10-spv` IR or SPIR-V emission error.
    #[error("gfx10-spv compilation failed: {0}")]
    Gfx10Spv(#[from] gfx10_spv::ShaderError),
}

/// Logical input binding for a `NYXS` shader package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NyxsInputKind {
    /// Compute thread ID within the threadgroup (`v0..v2`).
    ThreadIdInGroup(u8),
    /// Compute threadgroup ID (`s*`).
    GroupId(u8),
    /// Vertex ID (`v0`).
    VertexId,
    /// Instance ID (`v3`).
    InstanceId,
    /// Primitive ID (`v2`).
    PrimitiveId,
    /// Vertex attribute `(row, channel)`.
    Attribute {
        /// Attribute row index.
        row: u8,
        /// Attribute channel index (`0..4`).
        channel: u8,
    },
    /// Pixel position channel (`0..4`).
    Position(u8),
    /// Pixel front-face flag.
    FrontFace,
}

/// Register-to-input declaration in a `NYXS` shader package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NyxsInput {
    /// `true` for SGPR (`Reg::S`), `false` for VGPR (`Reg::V`).
    pub is_sgpr: bool,
    /// Hardware register index.
    pub reg: u8,
    /// Semantic meaning.
    pub kind: NyxsInputKind,
}

/// Export target in a `NYXS` vertex or fragment shader package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NyxsExportTarget {
    /// Render target colour output (`mrt<index>`).
    Color(u8),
    /// Vertex position output (`pos<index>`).
    Position(u8),
    /// Vertex generic parameter output (`param<row>`).
    Param(u8),
    /// Depth export (`mrtz`).
    Depth,
    /// Null export.
    Null,
}

/// Export declaration in a `NYXS` shader package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NyxsExport {
    /// Block index in `Program`.
    pub block: usize,
    /// Instruction index in `Program::blocks[block]`.
    pub inst: usize,
    /// Export target.
    pub target: NyxsExportTarget,
    /// Optional VGPR indices for the 4 exported channels (`u8::MAX` = none).
    pub vgprs: [u8; 4],
    /// Whether this is the final export (`done`).
    pub done: bool,
    /// Whether values are compressed f16 pairs.
    pub compressed: bool,
}

/// Root parameter shape in a `NYXS` shader package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NyxsRootShape {
    /// Inline 32-bit constants (`dword_count`).
    Constants(u32),
    /// Single 4-dword root descriptor (`V#`).
    Descriptor,
    /// Descriptor table with `ranges` ranges.
    Table(u32),
    /// Resource or sampler heap (`0` = Resource, `1` = Sampler).
    Heap(u8),
}

/// SGPR-to-root-field binding in a `NYXS` shader package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NyxsSgprBinding {
    /// Inline constant dword `(field, dword)`.
    Constant {
        /// Root field index.
        field: usize,
        /// Dword offset within the constant block.
        dword: u32,
    },
    /// Root descriptor dword `(field, dword)`.
    Descriptor {
        /// Root field index.
        field: usize,
        /// Dword lane (`0..4`).
        dword: u32,
    },
    /// Descriptor table range low 32 bits.
    TableLo {
        /// Root field index.
        field: usize,
        /// Range index.
        range: u32,
    },
    /// Descriptor table range high 32 bits.
    TableHi {
        /// Root field index.
        field: usize,
        /// Range index.
        range: u32,
    },
}

/// Clean-room tagged GFX10.3 shader package (`NYXS`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NyxsShaderPackage {
    /// Target shader stage (`Vertex`, `Fragment`, `Compute`).
    pub stage: ShaderStage,
    /// Compute workgroup size `[x, y, z]`.
    pub workgroup: [u32; 3],
    /// GFX10.3 machine code bytes (multiple of 4).
    pub code: Vec<u8>,
    /// Input register bindings.
    pub inputs: Vec<NyxsInput>,
    /// Export declarations (for Vertex/Fragment stages).
    pub exports: Vec<NyxsExport>,
    /// Root signature parameter shapes.
    pub root_shapes: Vec<NyxsRootShape>,
    /// User-data SGPR bindings `(sgpr_index, binding)`.
    pub sgpr_bindings: Vec<(u8, NyxsSgprBinding)>,
    /// Optional compute initialized SGPR count.
    pub initialized_sgprs: Option<u8>,
    /// Compute LDS size in dwords.
    pub lds_dwords: u32,
    /// Whether the shader executes in wave64 mode.
    pub wave64: bool,
    /// Whether the shader uses static samplers.
    pub has_static_samplers: bool,
}

impl NyxsShaderPackage {
    /// Serialize this `NYXS` package into bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&NYXS_MAGIC);
        out.extend_from_slice(&NYXS_VERSION.to_le_bytes());
        let stage_byte: u8 = match self.stage {
            ShaderStage::Vertex => 0,
            ShaderStage::Fragment => 1,
            ShaderStage::Compute => 2,
            _ => 255,
        };
        out.push(stage_byte);
        out.push(u8::from(self.wave64));
        out.push(u8::from(self.has_static_samplers));
        out.push(self.initialized_sgprs.unwrap_or(0xFF));
        for w in self.workgroup {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&self.lds_dwords.to_le_bytes());

        // Code bytes
        out.extend_from_slice(&(self.code.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.code);

        // Inputs
        out.extend_from_slice(&(self.inputs.len() as u32).to_le_bytes());
        for inp in &self.inputs {
            out.push(u8::from(inp.is_sgpr));
            out.push(inp.reg);
            match inp.kind {
                NyxsInputKind::ThreadIdInGroup(c) => {
                    out.push(0);
                    out.push(c);
                    out.push(0);
                }
                NyxsInputKind::GroupId(c) => {
                    out.push(1);
                    out.push(c);
                    out.push(0);
                }
                NyxsInputKind::VertexId => {
                    out.push(2);
                    out.push(0);
                    out.push(0);
                }
                NyxsInputKind::InstanceId => {
                    out.push(3);
                    out.push(0);
                    out.push(0);
                }
                NyxsInputKind::PrimitiveId => {
                    out.push(4);
                    out.push(0);
                    out.push(0);
                }
                NyxsInputKind::Attribute { row, channel } => {
                    out.push(5);
                    out.push(row);
                    out.push(channel);
                }
                NyxsInputKind::Position(c) => {
                    out.push(6);
                    out.push(c);
                    out.push(0);
                }
                NyxsInputKind::FrontFace => {
                    out.push(7);
                    out.push(0);
                    out.push(0);
                }
            }
        }

        // Exports
        out.extend_from_slice(&(self.exports.len() as u32).to_le_bytes());
        for exp in &self.exports {
            out.extend_from_slice(&(exp.block as u32).to_le_bytes());
            out.extend_from_slice(&(exp.inst as u32).to_le_bytes());
            match exp.target {
                NyxsExportTarget::Color(idx) => {
                    out.push(0);
                    out.push(idx);
                }
                NyxsExportTarget::Position(idx) => {
                    out.push(1);
                    out.push(idx);
                }
                NyxsExportTarget::Param(row) => {
                    out.push(2);
                    out.push(row);
                }
                NyxsExportTarget::Depth => {
                    out.push(3);
                    out.push(0);
                }
                NyxsExportTarget::Null => {
                    out.push(4);
                    out.push(0);
                }
            }
            out.extend_from_slice(&exp.vgprs);
            out.push(u8::from(exp.done));
            out.push(u8::from(exp.compressed));
        }

        // Root shapes
        out.extend_from_slice(&(self.root_shapes.len() as u32).to_le_bytes());
        for shape in &self.root_shapes {
            match *shape {
                NyxsRootShape::Constants(n) => {
                    out.push(0);
                    out.extend_from_slice(&n.to_le_bytes());
                }
                NyxsRootShape::Descriptor => {
                    out.push(1);
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
                NyxsRootShape::Table(r) => {
                    out.push(2);
                    out.extend_from_slice(&r.to_le_bytes());
                }
                NyxsRootShape::Heap(k) => {
                    out.push(3);
                    out.extend_from_slice(&u32::from(k).to_le_bytes());
                }
            }
        }

        // SGPR bindings
        out.extend_from_slice(&(self.sgpr_bindings.len() as u32).to_le_bytes());
        for &(sgpr, binding) in &self.sgpr_bindings {
            out.push(sgpr);
            match binding {
                NyxsSgprBinding::Constant { field, dword } => {
                    out.push(0);
                    out.extend_from_slice(&(field as u32).to_le_bytes());
                    out.extend_from_slice(&dword.to_le_bytes());
                }
                NyxsSgprBinding::Descriptor { field, dword } => {
                    out.push(1);
                    out.extend_from_slice(&(field as u32).to_le_bytes());
                    out.extend_from_slice(&dword.to_le_bytes());
                }
                NyxsSgprBinding::TableLo { field, range } => {
                    out.push(2);
                    out.extend_from_slice(&(field as u32).to_le_bytes());
                    out.extend_from_slice(&range.to_le_bytes());
                }
                NyxsSgprBinding::TableHi { field, range } => {
                    out.push(3);
                    out.extend_from_slice(&(field as u32).to_le_bytes());
                    out.extend_from_slice(&range.to_le_bytes());
                }
            }
        }

        out
    }

    /// Decode a `NYXS` shader package from bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, ShaderBridgeError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_bytes(4)?;
        if magic != NYXS_MAGIC {
            return Err(ShaderBridgeError::Malformed("invalid NYXS magic"));
        }
        let version = cur.read_u32()?;
        if version != NYXS_VERSION {
            return Err(ShaderBridgeError::Unsupported("unsupported NYXS version"));
        }
        let stage = match cur.read_u8()? {
            0 => ShaderStage::Vertex,
            1 => ShaderStage::Fragment,
            2 => ShaderStage::Compute,
            _ => return Err(ShaderBridgeError::Unsupported("unknown NYXS stage")),
        };
        let wave64 = cur.read_u8()? != 0;
        let has_static_samplers = cur.read_u8()? != 0;
        let init_sgpr_raw = cur.read_u8()?;
        let initialized_sgprs = if init_sgpr_raw == 0xFF {
            None
        } else {
            Some(init_sgpr_raw)
        };
        let workgroup = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let lds_dwords = cur.read_u32()?;

        let code_len = cur.read_u32()? as usize;
        if code_len == 0 || code_len % 4 != 0 {
            return Err(ShaderBridgeError::Malformed(
                "code length must be non-zero multiple of 4",
            ));
        }
        let code = cur.read_bytes(code_len)?.to_vec();

        let input_count = cur.read_u32()? as usize;
        let mut inputs = Vec::with_capacity(input_count.min(256));
        for _ in 0..input_count {
            let is_sgpr = cur.read_u8()? != 0;
            let reg = cur.read_u8()?;
            let tag = cur.read_u8()?;
            let p0 = cur.read_u8()?;
            let p1 = cur.read_u8()?;
            let kind = match tag {
                0 => NyxsInputKind::ThreadIdInGroup(p0),
                1 => NyxsInputKind::GroupId(p0),
                2 => NyxsInputKind::VertexId,
                3 => NyxsInputKind::InstanceId,
                4 => NyxsInputKind::PrimitiveId,
                5 => NyxsInputKind::Attribute {
                    row: p0,
                    channel: p1,
                },
                6 => NyxsInputKind::Position(p0),
                7 => NyxsInputKind::FrontFace,
                _ => return Err(ShaderBridgeError::Malformed("invalid NYXS input kind")),
            };
            inputs.push(NyxsInput { is_sgpr, reg, kind });
        }

        let export_count = cur.read_u32()? as usize;
        let mut exports = Vec::with_capacity(export_count.min(64));
        for _ in 0..export_count {
            let block = cur.read_u32()? as usize;
            let inst = cur.read_u32()? as usize;
            let tag = cur.read_u8()?;
            let param = cur.read_u8()?;
            let target = match tag {
                0 => NyxsExportTarget::Color(param),
                1 => NyxsExportTarget::Position(param),
                2 => NyxsExportTarget::Param(param),
                3 => NyxsExportTarget::Depth,
                4 => NyxsExportTarget::Null,
                _ => return Err(ShaderBridgeError::Malformed("invalid NYXS export target")),
            };
            let v = cur.read_bytes(4)?;
            let vgprs = [v[0], v[1], v[2], v[3]];
            let done = cur.read_u8()? != 0;
            let compressed = cur.read_u8()? != 0;
            exports.push(NyxsExport {
                block,
                inst,
                target,
                vgprs,
                done,
                compressed,
            });
        }

        let shape_count = cur.read_u32()? as usize;
        let mut root_shapes = Vec::with_capacity(shape_count.min(64));
        for _ in 0..shape_count {
            let tag = cur.read_u8()?;
            let val = cur.read_u32()?;
            let shape = match tag {
                0 => NyxsRootShape::Constants(val),
                1 => NyxsRootShape::Descriptor,
                2 => NyxsRootShape::Table(val),
                3 => NyxsRootShape::Heap(val as u8),
                _ => return Err(ShaderBridgeError::Malformed("invalid NYXS root shape")),
            };
            root_shapes.push(shape);
        }

        let binding_count = cur.read_u32()? as usize;
        let mut sgpr_bindings = Vec::with_capacity(binding_count.min(128));
        for _ in 0..binding_count {
            let sgpr = cur.read_u8()?;
            let tag = cur.read_u8()?;
            let field = cur.read_u32()? as usize;
            let arg = cur.read_u32()?;
            let binding = match tag {
                0 => NyxsSgprBinding::Constant { field, dword: arg },
                1 => NyxsSgprBinding::Descriptor { field, dword: arg },
                2 => NyxsSgprBinding::TableLo { field, range: arg },
                3 => NyxsSgprBinding::TableHi { field, range: arg },
                _ => return Err(ShaderBridgeError::Malformed("invalid NYXS SGPR binding")),
            };
            sgpr_bindings.push((sgpr, binding));
        }

        Ok(Self {
            stage,
            workgroup,
            code,
            inputs,
            exports,
            root_shapes,
            sgpr_bindings,
            initialized_sgprs,
            lds_dwords,
            wave64,
            has_static_samplers,
        })
    }

    /// Compile this `NYXS` package via `gfx10-spv` to SPIR-V 1.6 words.
    pub fn compile_to_spirv(&self) -> Result<Vec<u32>, ShaderBridgeError> {
        self.compile_to_spirv_with_meta().map(|c| c.words)
    }

    /// Compile this `NYXS` package via `gfx10-spv` to SPIR-V 1.6 words plus
    /// required subgroup size metadata.
    pub fn compile_to_spirv_with_meta(&self) -> Result<CompiledSpirv, ShaderBridgeError> {
        let user_sgprs = self
            .sgpr_bindings
            .iter()
            .map(|(sgpr, _)| sgpr.saturating_add(1))
            .max()
            .unwrap_or(0)
            .max(16);
        let program = gfx10_spv::ir::build(&self.code, self.wave64, u16::from(user_sgprs))?;

        let mut io_inputs = Vec::with_capacity(self.inputs.len());
        for inp in &self.inputs {
            let target_reg = if inp.is_sgpr {
                Reg::S(inp.reg)
            } else {
                Reg::V(inp.reg)
            };
            let val = program
                .inputs
                .iter()
                .find(|(reg, _)| *reg == target_reg)
                .map(|(_, v)| *v)
                .ok_or(ShaderBridgeError::Malformed(
                    "declared input register not read by shader",
                ))?;
            let kind = match inp.kind {
                NyxsInputKind::ThreadIdInGroup(c) => Input::ThreadIdInGroup(c),
                NyxsInputKind::GroupId(c) => Input::GroupId(c),
                NyxsInputKind::VertexId => Input::VertexId,
                NyxsInputKind::InstanceId => Input::InstanceId,
                NyxsInputKind::PrimitiveId => Input::PrimitiveId,
                NyxsInputKind::Attribute { row, channel } => Input::Attribute { row, channel },
                NyxsInputKind::Position(c) => Input::Position(c),
                NyxsInputKind::FrontFace => Input::FrontFace,
            };
            io_inputs.push((val, kind));
        }

        let mut io_exports = Vec::with_capacity(self.exports.len());
        for exp in &self.exports {
            let target = match exp.target {
                NyxsExportTarget::Color(i) => Target::Color(i),
                NyxsExportTarget::Position(i) => Target::Position(i),
                NyxsExportTarget::Param(row) => Target::Param {
                    usage: Usage::Generic,
                    row,
                },
                NyxsExportTarget::Depth => Target::Depth,
                NyxsExportTarget::Null => Target::Null,
            };
            let mut values = [None; 4];
            for (ch, &vgpr) in exp.vgprs.iter().enumerate() {
                if vgpr != u8::MAX {
                    if let Some((_, val)) =
                        program.inputs.iter().find(|(reg, _)| *reg == Reg::V(vgpr))
                    {
                        values[ch] = Some(*val);
                    }
                }
            }
            io_exports.push(Export {
                site: (exp.block, exp.inst),
                target,
                values,
                compressed: exp.compressed,
                done: exp.done,
            });
        }

        let io = Io {
            inputs: io_inputs,
            interps: Vec::new(),
            exports: io_exports,
            initialized_sgprs: self.initialized_sgprs,
        };

        let shapes: Vec<RootShape> = self
            .root_shapes
            .iter()
            .map(|s| match *s {
                NyxsRootShape::Constants(n) => RootShape::Constants(n),
                NyxsRootShape::Descriptor => RootShape::Descriptor,
                NyxsRootShape::Table(r) => RootShape::Table(r),
                NyxsRootShape::Heap(0) => RootShape::Heap(HeapKind::Resource),
                NyxsRootShape::Heap(_) => RootShape::Heap(HeapKind::Sampler),
            })
            .collect();
        let root_block = RootBlock::layout(&shapes, self.has_static_samplers)?;

        let bindings: Vec<(u8, SgprBinding)> = self
            .sgpr_bindings
            .iter()
            .map(|&(sgpr, b)| {
                let mapped = match b {
                    NyxsSgprBinding::Constant { field, dword } => {
                        SgprBinding::Constant { field, dword }
                    }
                    NyxsSgprBinding::Descriptor { field, dword } => {
                        SgprBinding::Descriptor { field, dword }
                    }
                    NyxsSgprBinding::TableLo { field, range } => {
                        SgprBinding::TableLo { field, range }
                    }
                    NyxsSgprBinding::TableHi { field, range } => {
                        SgprBinding::TableHi { field, range }
                    }
                };
                (sgpr, mapped)
            })
            .collect();

        let module = match self.stage {
            ShaderStage::Compute => emit_compute_root_with(
                &program,
                &io,
                &root_block,
                &bindings,
                self.workgroup,
                self.lds_dwords,
                EmitOptions::default(),
            )?,
            ShaderStage::Vertex => emit_vertex_root_with(
                &program,
                &io,
                &root_block,
                &bindings,
                VertexOptions::default(),
                &ParamWidths::default(),
            )?,
            ShaderStage::Fragment => emit_fragment_root_with(
                &program,
                &io,
                &root_block,
                &bindings,
                &ParamWidths::default(),
            )?,
            _ => return Err(ShaderBridgeError::Unsupported("unsupported shader stage")),
        };

        Ok(CompiledSpirv {
            words: module.words,
            required_subgroup_size: module.required_subgroup_size,
            inline_static_samplers: Vec::new(),
            param_widths: Some(ParamWidthsSpec::EMPTY),
        })
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], ShaderBridgeError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(ShaderBridgeError::Malformed("offset overflow"))?;
        if end > self.bytes.len() {
            return Err(ShaderBridgeError::Malformed("unexpected end of NYXS blob"));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ShaderBridgeError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, ShaderBridgeError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

pub(crate) fn stage_key(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Fragment => 1,
        ShaderStage::Compute => 2,
        ShaderStage::Task => 3,
        ShaderStage::Mesh => 4,
        _ => 255,
    }
}

/// Compile-time GFX10 hardware sampler descriptor (`SQ_IMG_SAMP_WORD0..3`)
/// lowered via `gfx10_spv::spirv::StaticSamplerSite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InlineStaticSampler {
    /// Raw GFX10 `SQ_IMG_SAMP_WORD0..3` descriptor words.
    pub words: [u32; 4],
    /// `true` when the sampling instruction performs a depth comparison (`_c`).
    pub is_compare: bool,
}

impl InlineStaticSampler {
    /// Decode this inline hardware sampler descriptor into a Gantry [`SamplerDescEx`].
    #[must_use]
    pub fn decode_sampler_desc_ex(&self) -> SamplerDescEx {
        decode_sq_img_samp(self.words, self.is_compare)
    }
}

/// Decode raw AMD GFX10 / RDNA2 `SQ_IMG_SAMP_WORD0..3` words into a normalized
/// Gantry [`SamplerDescEx`] satisfying `SamplerDescEx::check()`.
///
/// Only sets `compare: Some(...)` when `is_compare` is `true` (depth comparison
/// instruction with the `_c` token). When `compare` is `Some`, forces
/// `reduction` to `WeightedAverage` because D3D12/Vulkan disallow combining
/// reduction and comparison modes.
#[must_use]
pub fn decode_sq_img_samp(words: [u32; 4], is_compare: bool) -> SamplerDescEx {
    let [w0, w1, w2, w3] = words;
    let decode_clamp = |raw: u32| match raw & 0x7 {
        0 => AddressMode::Wrap,
        1 => AddressMode::Mirror,
        2 | 4 => AddressMode::Clamp,
        3 | 5 => AddressMode::MirrorOnce,
        _ => AddressMode::Border,
    };
    let address_u = decode_clamp(w0);
    let address_v = decode_clamp(w0 >> 3);
    let address_w = decode_clamp(w0 >> 6);

    let xy_mag = (w2 >> 20) & 0x3;
    let xy_min = (w2 >> 22) & 0x3;
    let mag_filter = if xy_mag & 1 != 0 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let min_filter = if xy_min & 1 != 0 {
        Filter::Linear
    } else {
        Filter::Nearest
    };

    let max_aniso_ratio = (w0 >> 9) & 0x7;
    let max_anisotropy = if (xy_mag >= 2 || xy_min >= 2) && max_aniso_ratio > 0 {
        1u32 << max_aniso_ratio.min(4)
    } else {
        1
    };

    let compare = if is_compare {
        let op = match (w0 >> 12) & 0x7 {
            0 => CompareOp::Never,
            1 => CompareOp::Less,
            2 => CompareOp::Equal,
            3 => CompareOp::LessEqual,
            4 => CompareOp::Greater,
            5 => CompareOp::NotEqual,
            6 => CompareOp::GreaterEqual,
            _ => CompareOp::Always,
        };
        Some(op)
    } else {
        None
    };

    let reduction = if compare.is_some() {
        SamplerReduction::WeightedAverage
    } else {
        match (w0 >> 29) & 0x3 {
            1 => SamplerReduction::Min,
            2 => SamplerReduction::Max,
            _ => SamplerReduction::WeightedAverage,
        }
    };

    let min_lod = (w1 & 0xFFF) as f32 / 256.0;
    let max_lod_raw = ((w1 >> 12) & 0xFFF) as f32 / 256.0;
    let mip_lod_bias = (((w2 & 0x3FFF) as i32) << 18 >> 18) as f32 / 256.0;
    let (mip_filter, max_lod) = match (w2 >> 26) & 0x3 {
        0 => (Filter::Nearest, min_lod),
        1 => (Filter::Nearest, max_lod_raw.max(min_lod)),
        _ => (Filter::Linear, max_lod_raw.max(min_lod)),
    };

    let border = match (w3 >> 30) & 0x3 {
        1 => SamplerBorder::OpaqueBlack,
        2 => SamplerBorder::OpaqueWhite,
        _ => SamplerBorder::TransparentBlack,
    };

    let mut desc = SamplerDescEx::default()
        .with_min_filter(min_filter)
        .with_mag_filter(mag_filter)
        .with_reduction(reduction)
        .with_border(border);
    desc.mip_filter = mip_filter;
    desc.address_u = address_u;
    desc.address_v = address_v;
    desc.address_w = address_w;
    desc.mip_lod_bias = mip_lod_bias;
    desc.max_anisotropy = max_anisotropy;
    desc.compare = compare;
    desc.min_lod = min_lod;
    desc.max_lod = max_lod;
    desc
}

/// Canonical per-row parameter width specification across GFX10 parameter rows `0..=31`.
///
/// Tracks which console rows are referenced (`present_mask`), which dwords are
/// referenced (`used_dwords_mask`, high nibble), and which dwords carry packed
/// 16-bit pairs (`half_mask`, low nibble). Used to pair vertex and fragment
/// `gfx10-spv` `ParamWidths` signatures while keeping all-f32 shaders on
/// `ParamWidths::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ParamWidthsSpec {
    /// Bit `r` is set when console parameter row `r` (`0..=31`) is referenced.
    pub present_mask: u32,
    /// Per-row packed nibbles: `(used_dwords_mask << 4) | half_mask`.
    pub rows: [u8; 32],
}

impl ParamWidthsSpec {
    /// Empty (all-f32) parameter width specification.
    pub const EMPTY: Self = Self {
        present_mask: 0,
        rows: [0; 32],
    };

    /// Returns `true` when no parameter rows are recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.present_mask == 0
    }

    /// Returns `true` when row `row` (`0..=31`) is present in this specification.
    #[must_use]
    pub const fn has_row(&self, row: u8) -> bool {
        row < 32 && (self.present_mask & (1u32 << row)) != 0
    }

    /// Returns the 4-bit per-dword half mask (`0..=0xF`) for `row`.
    #[must_use]
    pub const fn half_mask(&self, row: u8) -> u8 {
        if self.has_row(row) {
            self.rows[row as usize] & 0xF
        } else {
            0
        }
    }

    /// Returns the 4-bit per-dword used mask (`0..=0xF`) for `row`.
    #[must_use]
    pub const fn used_dwords_mask(&self, row: u8) -> u8 {
        if self.has_row(row) {
            (self.rows[row as usize] >> 4) & 0xF
        } else {
            0
        }
    }

    /// Returns `true` when at least one present row marks any dword as 16-bit.
    #[must_use]
    pub const fn has_half(&self) -> bool {
        let mut i = 0;
        while i < 32 {
            if (self.present_mask & (1u32 << i)) != 0 && (self.rows[i] & 0xF) != 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Return a canonical copy with unused row bytes zeroed out.
    #[must_use]
    pub const fn canonicalized(self) -> Self {
        let mut rows = [0u8; 32];
        let mut i = 0;
        while i < 32 {
            if (self.present_mask & (1u32 << i)) != 0 {
                rows[i] = self.rows[i];
            }
            i += 1;
        }
        Self {
            present_mask: self.present_mask,
            rows,
        }
    }

    /// Merge two parameter width specifications by unioning present rows,
    /// `half_mask`s, and `used_dwords_mask`s.
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        let present_mask = self.present_mask | other.present_mask;
        let mut rows = [0u8; 32];
        let mut i = 0;
        while i < 32 {
            let bit = 1u32 << i;
            let a = if (self.present_mask & bit) != 0 {
                self.rows[i]
            } else {
                0
            };
            let b = if (other.present_mask & bit) != 0 {
                other.rows[i]
            } else {
                0
            };
            rows[i] = a | b;
            i += 1;
        }
        Self { present_mask, rows }
    }

    /// Construct a canonical [`ParamWidthsSpec`] from `(row, half_mask, used_dwords_mask)` tuples.
    pub fn from_rows(
        rows: impl IntoIterator<Item = (u8, u8, u8)>,
    ) -> Result<Self, ShaderBridgeError> {
        let mut spec = Self::default();
        for (row, half_mask, used_dwords_mask) in rows {
            if row > 31 {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM parameter row index exceeds 31",
                ));
            }
            if half_mask & !0xF != 0 || used_dwords_mask & !0xF != 0 {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM parameter width mask exceeds 4 bits",
                ));
            }
            let bit = 1u32 << row;
            if (spec.present_mask & bit) != 0 {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM duplicate parameter row in ParamWidthsSpec",
                ));
            }
            spec.present_mask |= bit;
            spec.rows[usize::from(row)] = ((used_dwords_mask | half_mask) << 4) | half_mask;
        }
        Ok(spec)
    }

    /// Lower this specification to a `gfx10-spv` [`ParamWidths`] using
    /// [`ParamWidths::pack_row_masks`] when any half row is present, or
    /// [`ParamWidths::default`] for all-f32 shaders.
    pub(crate) fn to_gfx10_param_widths(&self) -> Result<ParamWidths, ShaderBridgeError> {
        if !self.has_half() {
            return Ok(ParamWidths::default());
        }
        let mut entries = Vec::with_capacity(self.present_mask.count_ones() as usize);
        for row in 0..32u8 {
            if (self.present_mask & (1u32 << row)) != 0 {
                let packed = self.rows[usize::from(row)];
                entries.push((row, packed & 0xF, (packed >> 4) & 0xF));
            }
        }
        ParamWidths::pack_row_masks(entries).map_err(ShaderBridgeError::Gfx10Spv)
    }
}

/// Optional root-layout, parameter-width, and BVH lowering knobs for shader compilation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCompileOptions {
    /// Force the push-constant `RootBlock` to include the trailing `sampler_table`
    /// `uvec2` even when this stage and `root_sig` have zero static samplers.
    pub force_sampler_table: bool,
    /// Starting static-sampler table index for any inline samplers discovered in
    /// this stage. Defaults to `root_sig.static_samplers.len()` when `None`.
    pub inline_sampler_base_offset: Option<u32>,
    /// Optional paired parameter width specification inferred from the companion
    /// graphics stage. Normalized to `None` when no row has any 16-bit dword so
    /// all-f32 cache keys remain unchanged.
    pub param_widths: Option<ParamWidthsSpec>,
    /// Explicit software BVH lowering request (`BvhMode::Software(BvhSpec::rdna2_public_spec())` +
    /// `BvhAddressMode::GuestVaHook`) for `NOBC+FSSM` compute shaders.
    ///
    /// Software BVH + `GuestVaHook` is now the default whenever `root_sig.is_some()` and neither
    /// [`Self::force_bvh_stub`] nor `NYXIA_FORCE_BVH_STUB=1` disables it; setting this field to
    /// `true` forces software BVH even if `NYXIA_FORCE_BVH_STUB=1` is set in the environment
    /// (unless [`Self::force_bvh_stub`] is also `true`).
    pub fssm_bvh_software_guest_va: bool,
    /// Explicit diagnostic override forcing `BvhMode::StubMiss` for `NOBC+FSSM` compute BVH
    /// shaders regardless of `NYXIA_FORCE_BVH_STUB`.
    pub force_bvh_stub: bool,
    /// Floating-point lowering mode for `NOBC+FSSM` software BVH (`BvhMode::Software`).
    ///
    /// Defaults to [`gfx10_spv::spirv::BvhFloatMode::CheckedPortable`]. Callers selecting
    /// [`gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve`] must gate it on
    /// `HostGpu::features().shader_signed_zero_inf_nan_preserve_float32 == true`.
    pub bvh_float_mode: gfx10_spv::spirv::BvhFloatMode,
    /// Opt-in software BVH intersection telemetry (`BvhTelemetry::CountersAt`,
    /// `NYXIA_RT_BVH_TELEMETRY=1`, `#1019`).
    ///
    /// Normalized to `false` for non-compute, unrooted, stub-forced, and non-BVH shaders so
    /// default cache keys never churn and default SPIR-V remains byte-identical.
    pub bvh_telemetry: bool,
    /// Legacy f32 denormal-flushing lowering mode for `NOBC+FSSM` shaders.
    ///
    /// Defaults to [`gfx10_spv::spirv::F32DenormMode::Software`]. Callers selecting
    /// [`gfx10_spv::spirv::F32DenormMode::HardwareFtz32`] must gate it on
    /// `HostGpu::features().shader_denorm_flush_to_zero_float32 == true`.
    pub f32_denorm_mode: gfx10_spv::spirv::F32DenormMode,
}

/// Compiled SPIR-V 1.6 words paired with optional required subgroup size,
/// inline static sampler metadata, and inferred parameter width metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSpirv {
    /// Compiled SPIR-V words.
    pub words: Vec<u32>,
    /// Optional required subgroup size emitted by `gfx10-spv` (e.g. `Some(64)` for Wave64).
    pub required_subgroup_size: Option<u32>,
    /// Deduplicated inline constant `SQ_IMG_SAMP` descriptors lowered via `StaticSamplerSite`.
    pub inline_static_samplers: Vec<InlineStaticSampler>,
    /// Effective [`ParamWidthsSpec`] used during emission, when known.
    /// `None` indicates an entry reloaded from a v3 disk cache without this metadata.
    pub param_widths: Option<ParamWidthsSpec>,
}

impl CompiledSpirv {
    /// Wrap compiled SPIR-V words with no required subgroup size or inline samplers.
    #[must_use]
    pub const fn without_subgroup_size(words: Vec<u32>) -> Self {
        Self {
            words,
            required_subgroup_size: None,
            inline_static_samplers: Vec::new(),
            param_widths: Some(ParamWidthsSpec::EMPTY),
        }
    }
}

pub fn compile_shader_blob(
    bytes: &[u8],
    expected_stage: ShaderStage,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_shader_blob_with_root(bytes, expected_stage, None)
}

/// Decode or compile `bytes` with an optional [`crate::root_sig::NyrsRootSignature`] for DXBC `RootBlock` layout.
pub fn compile_shader_blob_with_root(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&crate::root_sig::NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_shader_blob_with_root_meta(bytes, expected_stage, root_sig).map(|c| c.words)
}

/// Decode or compile `bytes` with an optional [`crate::root_sig::NyrsRootSignature`]
/// for DXBC `RootBlock` layout, preserving required subgroup size and inline sampler metadata.
pub fn compile_shader_blob_with_root_meta(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&crate::root_sig::NyrsRootSignature>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    compile_shader_blob_with_root_options_meta(
        bytes,
        expected_stage,
        root_sig,
        ShaderCompileOptions::default(),
    )
}

/// Decode or compile `bytes` with an optional [`crate::root_sig::NyrsRootSignature`]
/// and [`ShaderCompileOptions`], preserving required subgroup size and inline sampler metadata.
pub fn compile_shader_blob_with_root_options_meta(
    bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    options: ShaderCompileOptions,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    if bytes.len() < 4 {
        return Err(ShaderBridgeError::Malformed(
            "shader blob shorter than 4 bytes",
        ));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic == SPIRV_MAGIC {
        if bytes.len() % 4 != 0 {
            return Err(ShaderBridgeError::Malformed(
                "SPIR-V bytecode length is not a multiple of 4",
            ));
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        return Ok(CompiledSpirv::without_subgroup_size(words));
    }
    if bytes[..4] == NYXS_MAGIC {
        let pkg = NyxsShaderPackage::decode(bytes)?;
        if pkg.stage != expected_stage {
            return Err(ShaderBridgeError::Malformed(
                "NYXS shader stage does not match pipeline stage",
            ));
        }
        return pkg.compile_to_spirv_with_meta();
    }
    if bytes[..4] == crate::dxbc::DXBC_MAGIC {
        return crate::dxbc::compile_dxbc_to_spirv_with_root_options_meta(
            bytes,
            expected_stage,
            root_sig,
            options,
        );
    }
    Err(ShaderBridgeError::Unsupported(
        "unrecognized shader blob (expected SPIR-V magic, NYXS container, or DXBC container)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_sq_img_samp_covers_all_fields_and_check_invariants() {
        // Clamp modes 0..=7 across X/Y/Z.
        let expected = [
            AddressMode::Wrap,
            AddressMode::Mirror,
            AddressMode::Clamp,
            AddressMode::MirrorOnce,
            AddressMode::Clamp,
            AddressMode::MirrorOnce,
            AddressMode::Border,
            AddressMode::Border,
        ];
        for (raw, mode) in expected.iter().enumerate() {
            let r = raw as u32;
            let w0 = r | (r << 3) | (r << 6);
            let d = decode_sq_img_samp([w0, 0, 0, 0], false);
            assert_eq!(d.address_u, *mode);
            assert_eq!(d.address_v, *mode);
            assert_eq!(d.address_w, *mode);
            assert!(d.check().is_ok());
        }

        // Anisotropy only activates when xy_mag >= 2 || xy_min >= 2.
        let w0_aniso = 3u32 << 9; // ratio 3 -> 8x
        let non_aniso = decode_sq_img_samp([w0_aniso, 0, (1 << 20) | (1 << 22), 0], false);
        assert_eq!(non_aniso.max_anisotropy, 1);
        assert_eq!(non_aniso.mag_filter, Filter::Linear);
        assert_eq!(non_aniso.min_filter, Filter::Linear);
        let aniso = decode_sq_img_samp([w0_aniso, 0, (2 << 20) | (3 << 22), 0], false);
        assert_eq!(aniso.max_anisotropy, 8);
        assert_eq!(aniso.mag_filter, Filter::Nearest);
        assert_eq!(aniso.min_filter, Filter::Linear);
        assert!(aniso.check().is_ok());

        // Compare op only set when `is_compare == true`, and forces reduction = WeightedAverage.
        let w0_cmp_min = (3u32 << 12) | (1u32 << 29); // LessEqual + Min reduction
        let non_cmp = decode_sq_img_samp([w0_cmp_min, 0, 0, 0], false);
        assert_eq!(non_cmp.compare, None);
        assert_eq!(non_cmp.reduction, SamplerReduction::Min);
        assert!(non_cmp.check().is_ok());

        let cmp = decode_sq_img_samp([w0_cmp_min, 0, 0, 0], true);
        assert_eq!(cmp.compare, Some(CompareOp::LessEqual));
        assert_eq!(cmp.reduction, SamplerReduction::WeightedAverage);
        assert!(cmp.check().is_ok());

        // Max reduction.
        let max_red = decode_sq_img_samp([2u32 << 29, 0, 0, 0], false);
        assert_eq!(max_red.reduction, SamplerReduction::Max);
        assert!(max_red.check().is_ok());

        // LODs, mip filter NONE (max_lod = min_lod), negative/positive bias, border colors.
        let w1 = 0x200 | (0x100 << 12); // min_lod = 2.0, max_lod_raw = 1.0 (< min_lod)
        let neg_bias = ((-128i32) as u32) & 0x3FFF; // -0.5
        let w2_none = neg_bias | (0 << 26);
        let d_none = decode_sq_img_samp([0, w1, w2_none, 2u32 << 30], false);
        assert_eq!(d_none.min_lod, 2.0);
        assert_eq!(d_none.max_lod, 2.0);
        assert_eq!(d_none.mip_filter, Filter::Nearest);
        assert_eq!(d_none.mip_lod_bias, -0.5);
        assert_eq!(d_none.border, SamplerBorder::OpaqueWhite);

        let w1_ok = 0x100 | (0x400 << 12); // min=1.0, max=4.0
        let w2_lin = 0x080 | (2 << 26); // bias=+0.5, mip=Linear
        let d_lin = decode_sq_img_samp([0, w1_ok, w2_lin, 1u32 << 30], false);
        assert_eq!(d_lin.min_lod, 1.0);
        assert_eq!(d_lin.max_lod, 4.0);
        assert_eq!(d_lin.mip_filter, Filter::Linear);
        assert_eq!(d_lin.mip_lod_bias, 0.5);
        assert_eq!(d_lin.border, SamplerBorder::OpaqueBlack);
        assert_eq!(
            decode_sq_img_samp([0, 0, 0, 3u32 << 30], false).border,
            SamplerBorder::TransparentBlack
        );
    }
}
