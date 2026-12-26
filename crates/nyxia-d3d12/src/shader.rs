//! Clean-room shader container (`NYXS`) & SPIR-V bridge with BLAKE3 caching.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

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

use crate::shader_word_store::SpirvWordStore;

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

fn stage_key(stage: ShaderStage) -> u8 {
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

/// Cache key `(blake3_digest, stage_tag)` used by [`ShaderCache`] and disk persistence.
pub type ShaderCacheKey = ([u8; 32], u8);

/// Discriminant for deterministic compilation failures stored in [`ShaderCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CachedShaderErrorKind {
    /// Input blob or container was malformed.
    Malformed = 0,
    /// Shader stage, format, or feature is unsupported.
    Unsupported = 1,
    /// DXIL (SM 6.x) shader feature is unsupported.
    UnsupportedDxil = 2,
    /// `gfx10-spv` IR or SPIR-V emission failed deterministically.
    Gfx10Spv = 3,
}

impl CachedShaderErrorKind {
    /// Decode a serialized discriminant byte.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Malformed),
            1 => Some(Self::Unsupported),
            2 => Some(Self::UnsupportedDxil),
            3 => Some(Self::Gfx10Spv),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CachedGfx10Error {
    NotDxbc,
    Malformed(&'static str),
    Isa { offset: usize, reason: &'static str },
    Unsupported { offset: usize, what: &'static str },
}

impl CachedGfx10Error {
    fn from_shader_error(err: &gfx10_spv::ShaderError) -> Self {
        match err {
            gfx10_spv::ShaderError::NotDxbc => Self::NotDxbc,
            gfx10_spv::ShaderError::Malformed(msg) => Self::Malformed(msg),
            gfx10_spv::ShaderError::Isa { offset, reason } => Self::Isa {
                offset: *offset,
                reason,
            },
            gfx10_spv::ShaderError::Unsupported { offset, what } => Self::Unsupported {
                offset: *offset,
                what,
            },
        }
    }

    fn to_shader_error(&self) -> gfx10_spv::ShaderError {
        match self {
            Self::NotDxbc => gfx10_spv::ShaderError::NotDxbc,
            Self::Malformed(msg) => gfx10_spv::ShaderError::Malformed(msg),
            Self::Isa { offset, reason } => gfx10_spv::ShaderError::Isa {
                offset: *offset,
                reason,
            },
            Self::Unsupported { offset, what } => gfx10_spv::ShaderError::Unsupported {
                offset: *offset,
                what,
            },
        }
    }
}

/// Shared lazy slot holding a compiled entry's effective [`ParamWidthsSpec`].
pub(crate) type ParamWidthsSlot = Arc<OnceLock<ParamWidthsSpec>>;

/// Entry stored inside [`ShaderCache`] (positive compiled module or deterministic rejection).
#[derive(Clone)]
pub(crate) enum CachedShaderEntry {
    Compiled {
        words: SpirvWordStore,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths: ParamWidthsSlot,
    },
    ExceededBudget {
        word_count: usize,
    },
    Failed {
        kind: CachedShaderErrorKind,
        message: String,
        static_label: Option<&'static str>,
        gfx10_error: Option<CachedGfx10Error>,
    },
}

impl CachedShaderEntry {
    pub(crate) fn new_param_widths_slot(initial: Option<ParamWidthsSpec>) -> ParamWidthsSlot {
        let slot = OnceLock::new();
        if let Some(pw) = initial {
            let _ = slot.set(pw);
        }
        Arc::new(slot)
    }

    pub(crate) fn from_disk_failure(kind: CachedShaderErrorKind, message: String) -> Self {
        Self::Failed {
            kind,
            message,
            static_label: None,
            gfx10_error: None,
        }
    }

    fn from_bridge_error(err: &ShaderBridgeError) -> Self {
        match err {
            ShaderBridgeError::Malformed(msg) => Self::Failed {
                kind: CachedShaderErrorKind::Malformed,
                message: (*msg).to_owned(),
                static_label: Some(msg),
                gfx10_error: None,
            },
            ShaderBridgeError::Unsupported(msg) => Self::Failed {
                kind: CachedShaderErrorKind::Unsupported,
                message: (*msg).to_owned(),
                static_label: Some(msg),
                gfx10_error: None,
            },
            ShaderBridgeError::UnsupportedDxil(msg) => Self::Failed {
                kind: CachedShaderErrorKind::UnsupportedDxil,
                message: (*msg).to_owned(),
                static_label: Some(msg),
                gfx10_error: None,
            },
            ShaderBridgeError::Gfx10Spv(inner) => Self::Failed {
                kind: CachedShaderErrorKind::Gfx10Spv,
                message: inner.to_string(),
                static_label: None,
                gfx10_error: Some(CachedGfx10Error::from_shader_error(inner)),
            },
        }
    }

    fn reconstruct_error(
        kind: CachedShaderErrorKind,
        static_label: Option<&'static str>,
        gfx10_error: Option<&CachedGfx10Error>,
    ) -> ShaderBridgeError {
        match kind {
            CachedShaderErrorKind::Malformed => ShaderBridgeError::Malformed(
                static_label.unwrap_or("cached malformed shader error"),
            ),
            CachedShaderErrorKind::Unsupported => ShaderBridgeError::Unsupported(
                static_label.unwrap_or("cached unsupported shader error"),
            ),
            CachedShaderErrorKind::UnsupportedDxil => ShaderBridgeError::UnsupportedDxil(
                static_label.unwrap_or("cached unsupported DXIL shader error"),
            ),
            CachedShaderErrorKind::Gfx10Spv => {
                let inner = gfx10_error.as_ref().map_or(
                    gfx10_spv::ShaderError::Unsupported {
                        offset: 0,
                        what: "cached gfx10-spv error",
                    },
                    |err| err.to_shader_error(),
                );
                ShaderBridgeError::Gfx10Spv(inner)
            }
        }
    }
}

/// Snapshot of runtime statistics for [`ShaderCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCacheStats {
    /// Compiled SPIR-V entries loaded from disk.
    pub loaded_compiled: u64,
    /// Budget-exceeded negative entries loaded from disk.
    pub loaded_exceeded_budget: u64,
    /// Failed-compilation negative entries loaded from disk.
    pub loaded_failed: u64,
    /// Total cache hits (compiled + budget-exceeded + failed).
    pub hits: u64,
    /// Total cache misses (fresh compilations attempted).
    pub misses: u64,
    /// Negative cache hits on deterministic compilation failures.
    pub negative_hits: u64,
    /// Cache hits that short-circuited due to a cached budget-exceeded word count.
    pub budget_hits: u64,
    /// Total entries currently held in memory.
    pub entries: usize,
    /// Whether new entries were added since creation or last save.
    pub dirty: bool,
    /// Resident byte count of cached compiled SPIR-V payloads (compressed bytes for zstd
    /// entries, raw payload bytes for uncompressed entries).
    pub in_memory_compressed_bytes: u64,
    /// Logical uncompressed byte count of cached compiled SPIR-V payloads (`word_count * 4`).
    pub in_memory_uncompressed_bytes: u64,
}

/// Result of resolving a shader blob through [`ShaderCache`].
pub struct ShaderCompileResult {
    /// Compiled or cached SPIR-V words (empty when `exceeded_budget_words` is `Some`).
    pub words: Arc<Vec<u32>>,
    /// Optional required subgroup size emitted by `gfx10-spv` (e.g. `Some(64)` for Wave64).
    pub required_subgroup_size: Option<u32>,
    /// Deduplicated inline constant `SQ_IMG_SAMP` descriptors lowered via `StaticSamplerSite`.
    pub inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
    /// Effective [`ParamWidthsSpec`] used during emission, when known.
    /// `None` indicates an entry reloaded from a v3 disk cache without this metadata yet.
    pub param_widths: Option<ParamWidthsSpec>,
    /// Shared memoization slot backed by the cache entry's `OnceLock`.
    pub(crate) param_widths_slot: Option<ParamWidthsSlot>,
    /// `true` if returned from the in-memory BLAKE3 cache or coalesced from an in-flight leader;
    /// `false` if freshly compiled by this call.
    pub cache_hit: bool,
    /// When `Some(word_count)`, the module exceeded the requested host SPIR-V word budget
    /// (`words` is intentionally empty to avoid retaining or allocating oversized modules).
    pub exceeded_budget_words: Option<usize>,
}

impl ShaderCompileResult {
    /// Store `spec` into the backing cache entry's shared memoization slot (first writer wins).
    pub(crate) fn memoize_param_widths(&self, spec: ParamWidthsSpec) {
        if let Some(slot) = &self.param_widths_slot {
            let _ = slot.set(spec);
        }
    }
}

/// Key for single-flight coalescing. Includes `max_words` so a waiter with a larger
/// budget (or `0` = unlimited) never reuses a leader result discarded as `ExceededBudget`.
type InFlightKey = (ShaderCacheKey, usize);

enum InFlightOutcome {
    Pending,
    Compiled {
        words: Arc<Vec<u32>>,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths_slot: ParamWidthsSlot,
    },
    ExceededBudget {
        word_count: usize,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths: Option<ParamWidthsSpec>,
    },
    Failed {
        kind: CachedShaderErrorKind,
        static_label: Option<&'static str>,
        gfx10_error: Option<CachedGfx10Error>,
    },
    Panicked,
}

struct InFlightSlot {
    outcome: Mutex<InFlightOutcome>,
    ready: Condvar,
}

impl InFlightSlot {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(InFlightOutcome::Pending),
            ready: Condvar::new(),
        }
    }

    fn resolve(&self, outcome: InFlightOutcome) {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        *guard = outcome;
        drop(guard);
        self.ready.notify_all();
    }

    fn wait(&self) -> Result<ShaderCompileResult, ShaderBridgeError> {
        let mut guard = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match &*guard {
                InFlightOutcome::Pending => {
                    guard = self.ready.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                InFlightOutcome::Compiled {
                    words,
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths_slot,
                } => {
                    return Ok(ShaderCompileResult {
                        words: Arc::clone(words),
                        required_subgroup_size: *required_subgroup_size,
                        inline_static_samplers: Arc::clone(inline_static_samplers),
                        param_widths: param_widths_slot.get().copied(),
                        param_widths_slot: Some(Arc::clone(param_widths_slot)),
                        cache_hit: true,
                        exceeded_budget_words: None,
                    });
                }
                InFlightOutcome::ExceededBudget {
                    word_count,
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths,
                } => {
                    return Ok(ShaderCompileResult {
                        words: Arc::new(Vec::new()),
                        required_subgroup_size: *required_subgroup_size,
                        inline_static_samplers: Arc::clone(inline_static_samplers),
                        param_widths: *param_widths,
                        param_widths_slot: None,
                        cache_hit: true,
                        exceeded_budget_words: Some(*word_count),
                    });
                }
                InFlightOutcome::Failed {
                    kind,
                    static_label,
                    gfx10_error,
                } => {
                    return Err(CachedShaderEntry::reconstruct_error(
                        *kind,
                        *static_label,
                        gfx10_error.as_ref(),
                    ));
                }
                InFlightOutcome::Panicked => {
                    return Err(ShaderBridgeError::Malformed("shader compilation panicked"));
                }
            }
        }
    }
}

enum CachedLookupState {
    Ready(Result<ShaderCompileResult, ShaderBridgeError>),
    NeedsMaterialize {
        store: SpirvWordStore,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Arc<Vec<InlineStaticSampler>>,
        param_widths_slot: ParamWidthsSlot,
    },
}

enum CacheLookup {
    Cached(CachedLookupState),
    Wait(Arc<InFlightSlot>),
    Lead(Arc<InFlightSlot>),
}

struct LeaderGuard<'a> {
    cache: &'a ShaderCache,
    key: ShaderCacheKey,
    in_flight_key: InFlightKey,
    slot: Arc<InFlightSlot>,
    allow_overwrite_compiled: bool,
    finished: bool,
}

impl LeaderGuard<'_> {
    fn finish_compiled(mut self, compiled: CompiledSpirv) -> ShaderCompileResult {
        self.finished = true;
        let raw_words = Arc::new(compiled.words);
        // Compress outside `in_flight` and `modules` locks.
        let stored_words = SpirvWordStore::from_words(Arc::clone(&raw_words));
        let param_widths_slot = CachedShaderEntry::new_param_widths_slot(compiled.param_widths);
        let new_entry = CachedShaderEntry::Compiled {
            words: stored_words,
            required_subgroup_size: compiled.required_subgroup_size,
            inline_static_samplers: Arc::new(compiled.inline_static_samplers),
            param_widths: param_widths_slot,
        };
        let (required_subgroup_size, inline_static_samplers, slot_ref) = {
            // Lock order: `in_flight` -> `modules`. Publish into `modules` BEFORE
            // removing from `in_flight` and waking waiters.
            let mut in_flight = self
                .cache
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self
                .cache
                .modules
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if self.allow_overwrite_compiled
                || guard
                    .get(&self.key)
                    .is_none_or(|e| matches!(e, CachedShaderEntry::ExceededBudget { .. }))
            {
                let delta_entry = new_entry.clone();
                guard.insert(self.key, new_entry.clone());
                let generation = self.cache.dirty_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.cache.push_delta(generation, self.key, delta_entry);
            }
            let out = match guard.get(&self.key) {
                Some(CachedShaderEntry::Compiled {
                    required_subgroup_size,
                    inline_static_samplers,
                    param_widths,
                    ..
                }) => (
                    *required_subgroup_size,
                    Arc::clone(inline_static_samplers),
                    Arc::clone(param_widths),
                ),
                _ => match new_entry {
                    CachedShaderEntry::Compiled {
                        required_subgroup_size,
                        inline_static_samplers,
                        param_widths,
                        ..
                    } => (required_subgroup_size, inline_static_samplers, param_widths),
                    _ => unreachable!(),
                },
            };
            drop(guard);
            in_flight.remove(&self.in_flight_key);
            out
        };
        // Leader keeps its original `Arc<Vec<u32>>` for its own result and waiters.
        self.slot.resolve(InFlightOutcome::Compiled {
            words: Arc::clone(&raw_words),
            required_subgroup_size,
            inline_static_samplers: Arc::clone(&inline_static_samplers),
            param_widths_slot: Arc::clone(&slot_ref),
        });
        ShaderCompileResult {
            words: raw_words,
            required_subgroup_size,
            inline_static_samplers,
            param_widths: slot_ref.get().copied(),
            param_widths_slot: Some(slot_ref),
            cache_hit: false,
            exceeded_budget_words: None,
        }
    }

    fn finish_exceeded_budget(
        mut self,
        word_count: usize,
        required_subgroup_size: Option<u32>,
        inline_static_samplers: Vec<InlineStaticSampler>,
        param_widths: Option<ParamWidthsSpec>,
    ) -> ShaderCompileResult {
        self.finished = true;
        let inline_static_samplers = Arc::new(inline_static_samplers);
        {
            // Lock order: `in_flight` -> `modules`.
            let mut in_flight = self
                .cache
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self
                .cache
                .modules
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let should_store = match guard.get(&self.key) {
                None => true,
                Some(CachedShaderEntry::ExceededBudget { word_count: prev }) => *prev != word_count,
                Some(CachedShaderEntry::Compiled { .. } | CachedShaderEntry::Failed { .. }) => {
                    false
                }
            };
            if should_store {
                let entry = CachedShaderEntry::ExceededBudget { word_count };
                let delta_entry = entry.clone();
                guard.insert(self.key, entry);
                let generation = self.cache.dirty_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.cache.push_delta(generation, self.key, delta_entry);
            }
            drop(guard);
            in_flight.remove(&self.in_flight_key);
        }
        self.slot.resolve(InFlightOutcome::ExceededBudget {
            word_count,
            required_subgroup_size,
            inline_static_samplers: Arc::clone(&inline_static_samplers),
            param_widths,
        });
        ShaderCompileResult {
            words: Arc::new(Vec::new()),
            required_subgroup_size,
            inline_static_samplers,
            param_widths,
            param_widths_slot: None,
            cache_hit: false,
            exceeded_budget_words: Some(word_count),
        }
    }

    fn finish_err(mut self, err: ShaderBridgeError) -> ShaderBridgeError {
        self.finished = true;
        let entry = CachedShaderEntry::from_bridge_error(&err);
        let outcome = match &entry {
            CachedShaderEntry::Failed {
                kind,
                static_label,
                gfx10_error,
                ..
            } => InFlightOutcome::Failed {
                kind: *kind,
                static_label: *static_label,
                gfx10_error: gfx10_error.clone(),
            },
            _ => unreachable!(),
        };
        {
            // Lock order: `in_flight` -> `modules`.
            let mut in_flight = self
                .cache
                .in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self
                .cache
                .modules
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if guard
                .get(&self.key)
                .is_none_or(|existing| matches!(existing, CachedShaderEntry::ExceededBudget { .. }))
            {
                let delta_entry = entry.clone();
                guard.insert(self.key, entry);
                let generation = self.cache.dirty_gen.fetch_add(1, Ordering::AcqRel) + 1;
                self.cache.push_delta(generation, self.key, delta_entry);
            }
            drop(guard);
            in_flight.remove(&self.in_flight_key);
        }
        self.slot.resolve(outcome);
        err
    }
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Leader unwound with a panic: clean up in-flight slot without caching
            // anything and wake all waiting threads cleanly.
            {
                let mut in_flight = self
                    .cache
                    .in_flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                in_flight.remove(&self.in_flight_key);
            }
            self.slot.resolve(InFlightOutcome::Panicked);
        }
    }
}

/// Persistent base/WAL file linkage tracked by [`ShaderCache`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WalFileState {
    /// `base_generation` of the v4 base file on disk (`0` when no v4 base exists yet,
    /// e.g. fresh cache or loaded from a legacy v3 file pending migration).
    pub(crate) base_generation: u64,
    /// Byte length of the valid prefix of `<path>.wal` observed at load or last append.
    pub(crate) wal_valid_len: u64,
    /// `true` if `<path>.wal` has a truncated, corrupt, or stale tail past `wal_valid_len`
    /// that must be truncated before the next append.
    pub(crate) wal_needs_truncate: bool,
}

struct InFlightTranslateGuard<'a>(&'a AtomicU64);

impl<'a> InFlightTranslateGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InFlightTranslateGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// In-memory BLAKE3-keyed cache of compiled SPIR-V modules and deterministic rejections.
///
/// Lock ordering invariant: `self.in_flight` -> `self.modules` -> `self.delta_queue`.
/// Neither lock is held while running shader translation, disk I/O, or waiting on
/// `InFlightSlot::outcome`.
pub struct ShaderCache {
    modules: RwLock<HashMap<ShaderCacheKey, CachedShaderEntry>>,
    in_flight: Mutex<HashMap<InFlightKey, Arc<InFlightSlot>>>,
    delta_queue: Mutex<Vec<(u64, ShaderCacheKey, CachedShaderEntry)>>,
    wal_state: Mutex<WalFileState>,
    hits: AtomicU64,
    misses: AtomicU64,
    negative_hits: AtomicU64,
    budget_hits: AtomicU64,
    in_flight_compiles: AtomicU64,
    loaded_compiled: u64,
    loaded_exceeded_budget: u64,
    loaded_failed: u64,
    dirty_gen: AtomicU64,
    saved_gen: AtomicU64,
}

impl Default for ShaderCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderCache {
    /// Create an empty shader cache.
    pub fn new() -> Self {
        Self {
            modules: RwLock::new(HashMap::new()),
            in_flight: Mutex::new(HashMap::new()),
            delta_queue: Mutex::new(Vec::new()),
            wal_state: Mutex::new(WalFileState::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            negative_hits: AtomicU64::new(0),
            budget_hits: AtomicU64::new(0),
            in_flight_compiles: AtomicU64::new(0),
            loaded_compiled: 0,
            loaded_exceeded_budget: 0,
            loaded_failed: 0,
            dirty_gen: AtomicU64::new(0),
            saved_gen: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_loaded_entries(
        map: HashMap<ShaderCacheKey, CachedShaderEntry>,
        loaded_compiled: u64,
        loaded_exceeded_budget: u64,
        loaded_failed: u64,
    ) -> Self {
        Self::from_loaded_entries_with_wal(
            map,
            loaded_compiled,
            loaded_exceeded_budget,
            loaded_failed,
            WalFileState::default(),
        )
    }

    pub(crate) fn from_loaded_entries_with_wal(
        map: HashMap<ShaderCacheKey, CachedShaderEntry>,
        loaded_compiled: u64,
        loaded_exceeded_budget: u64,
        loaded_failed: u64,
        wal_state: WalFileState,
    ) -> Self {
        Self {
            modules: RwLock::new(map),
            in_flight: Mutex::new(HashMap::new()),
            delta_queue: Mutex::new(Vec::new()),
            wal_state: Mutex::new(wal_state),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            negative_hits: AtomicU64::new(0),
            budget_hits: AtomicU64::new(0),
            in_flight_compiles: AtomicU64::new(0),
            loaded_compiled,
            loaded_exceeded_budget,
            loaded_failed,
            dirty_gen: AtomicU64::new(0),
            saved_gen: AtomicU64::new(0),
        }
    }

    /// Load a persistent [`ShaderCache`] from `path` (plus any valid sibling `.wal`), falling
    /// back cleanly to an empty cache on missing, corrupt, version-mismatched,
    /// fingerprint-mismatched, or checksum-mismatched base files.
    #[must_use]
    pub fn load_from_path(
        path: &Path,
    ) -> (Self, crate::shader_disk_cache::ShaderDiskCacheLoadOutcome) {
        crate::shader_disk_cache::load_shader_cache_from_path(path)
    }

    /// Atomically persist this cache as a full chunked v4 base file at `path` if dirty.
    pub fn save_to_path(
        &self,
        path: &Path,
    ) -> std::io::Result<crate::shader_disk_cache::ShaderDiskCacheSaveOutcome> {
        crate::shader_disk_cache::save_shader_cache_to_path(self, path)
    }

    /// Persist pending cache deltas incrementally to `<path>.wal`, compacting into a fresh
    /// chunked v4 base file only when no matching v4 base exists or the WAL reaches the
    /// compaction threshold.
    pub fn checkpoint_to_path(
        &self,
        path: &Path,
    ) -> std::io::Result<crate::shader_disk_cache::ShaderDiskCacheSaveOutcome> {
        crate::shader_disk_cache::checkpoint_shader_cache_to_path(self, path)
    }

    /// Number of distinct entries (compiled + negative) currently cached.
    pub fn len(&self) -> usize {
        self.modules.read().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether new entries have been added since creation or the last successful save.
    pub fn is_dirty(&self) -> bool {
        self.dirty_gen.load(Ordering::Acquire) > self.saved_gen.load(Ordering::Acquire)
    }

    pub(crate) fn mark_saved(&self, generation: u64) {
        self.saved_gen.fetch_max(generation, Ordering::AcqRel);
    }

    fn push_delta(&self, generation: u64, key: ShaderCacheKey, entry: CachedShaderEntry) {
        self.delta_queue
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((generation, key, entry));
    }

    pub(crate) fn snapshot_deltas(&self) -> (u64, Vec<(ShaderCacheKey, CachedShaderEntry)>) {
        let guard = self.delta_queue.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_empty() {
            return (0, Vec::new());
        }
        let max_gen = guard.last().map_or(0, |(g, _, _)| *g);
        let items = guard.iter().map(|(_, k, e)| (*k, e.clone())).collect();
        (max_gen, items)
    }

    pub(crate) fn drain_deltas_up_to(&self, generation: u64) {
        let mut guard = self.delta_queue.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain(|(g, _, _)| *g > generation);
    }

    pub(crate) fn wal_state(&self) -> WalFileState {
        *self.wal_state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn set_wal_state(&self, state: WalFileState) {
        *self.wal_state.lock().unwrap_or_else(|p| p.into_inner()) = state;
    }

    pub(crate) fn snapshot_entries_with_gen(
        &self,
    ) -> (u64, Vec<(ShaderCacheKey, CachedShaderEntry)>) {
        let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
        let generation = self.dirty_gen.load(Ordering::Acquire);
        let entries = guard.iter().map(|(&k, v)| (k, v.clone())).collect();
        (generation, entries)
    }

    /// Total cache hits recorded (compiled + budget-exceeded + failed).
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Total cache misses recorded.
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Total negative cache hits on deterministic compilation failures.
    pub fn negative_hits(&self) -> u64 {
        self.negative_hits.load(Ordering::Relaxed)
    }

    /// Total budget-exceeded short-circuit cache hits.
    pub fn budget_hits(&self) -> u64 {
        self.budget_hits.load(Ordering::Relaxed)
    }

    /// Number of leader shader translations currently in flight in this cache.
    #[must_use]
    pub fn in_flight_compiles(&self) -> u64 {
        self.in_flight_compiles.load(Ordering::Acquire)
    }

    /// Capture a point-in-time snapshot of all cache telemetry counters.
    #[must_use]
    pub fn stats(&self) -> ShaderCacheStats {
        let (entries, in_memory_compressed_bytes, in_memory_uncompressed_bytes) = {
            let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
            let mut compressed = 0u64;
            let mut uncompressed = 0u64;
            for entry in guard.values() {
                if let CachedShaderEntry::Compiled { words, .. } = entry {
                    compressed =
                        compressed.saturating_add(words.in_memory_compressed_bytes() as u64);
                    uncompressed =
                        uncompressed.saturating_add(words.in_memory_uncompressed_bytes() as u64);
                }
            }
            (guard.len(), compressed, uncompressed)
        };
        ShaderCacheStats {
            loaded_compiled: self.loaded_compiled,
            loaded_exceeded_budget: self.loaded_exceeded_budget,
            loaded_failed: self.loaded_failed,
            hits: self.hits(),
            misses: self.misses(),
            negative_hits: self.negative_hits(),
            budget_hits: self.budget_hits(),
            entries,
            dirty: self.is_dirty(),
            in_memory_compressed_bytes,
            in_memory_uncompressed_bytes,
        }
    }

    /// Resolve a shader blob (raw SPIR-V or `NYXS` package) into SPIR-V words,
    /// caching the result by BLAKE3 digest of `bytes`.
    pub fn get_or_compile(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
    ) -> Result<Arc<Vec<u32>>, ShaderBridgeError> {
        self.get_or_compile_with_root(bytes, expected_stage, None)
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, reporting whether the result was a cache hit.
    pub fn get_or_compile_with_root_info(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        self.get_or_compile_with_root_info_and_budget(bytes, expected_stage, root_sig, 0)
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, caching compiled modules, deterministic compilation failures,
    /// and budget-exceeded word counts without retaining oversized SPIR-V payloads.
    pub fn get_or_compile_with_root_info_and_budget(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        max_words: usize,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        self.get_or_compile_with_root_options_and_budget(
            bytes,
            expected_stage,
            root_sig,
            ShaderCompileOptions::default(),
            max_words,
        )
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// and [`ShaderCompileOptions`], caching compiled modules, deterministic compilation failures,
    /// and budget-exceeded word counts without retaining oversized SPIR-V payloads.
    pub fn get_or_compile_with_root_options_and_budget(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
        max_words: usize,
    ) -> Result<ShaderCompileResult, ShaderBridgeError> {
        self.get_or_compile_with_translator(
            bytes,
            expected_stage,
            root_sig,
            options,
            max_words,
            |norm_options| {
                compile_shader_blob_with_root_options_meta(
                    bytes,
                    expected_stage,
                    root_sig,
                    norm_options,
                )
            },
        )
    }

    fn lookup_cached_entry(
        &self,
        guard: &HashMap<ShaderCacheKey, CachedShaderEntry>,
        key: &ShaderCacheKey,
        max_words: usize,
    ) -> Option<CachedLookupState> {
        let cached = guard.get(key)?;
        match cached {
            CachedShaderEntry::Compiled {
                words,
                required_subgroup_size,
                inline_static_samplers,
                param_widths,
            } => {
                let word_count = words.word_count();
                let pw_val = param_widths.get().copied();
                let pw_slot = Arc::clone(param_widths);
                if crate::device::exceeds_host_spirv_word_budget(word_count, max_words) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.budget_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(CachedLookupState::Ready(Ok(ShaderCompileResult {
                        words: Arc::new(Vec::new()),
                        required_subgroup_size: *required_subgroup_size,
                        inline_static_samplers: Arc::clone(inline_static_samplers),
                        param_widths: pw_val,
                        param_widths_slot: Some(pw_slot),
                        cache_hit: true,
                        exceeded_budget_words: Some(word_count),
                    })));
                }
                // Clone out the store so decompression happens after releasing `modules`.
                Some(CachedLookupState::NeedsMaterialize {
                    store: words.clone(),
                    required_subgroup_size: *required_subgroup_size,
                    inline_static_samplers: Arc::clone(inline_static_samplers),
                    param_widths_slot: pw_slot,
                })
            }
            CachedShaderEntry::ExceededBudget { word_count } => {
                if crate::device::exceeds_host_spirv_word_budget(*word_count, max_words) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.budget_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(CachedLookupState::Ready(Ok(ShaderCompileResult {
                        words: Arc::new(Vec::new()),
                        required_subgroup_size: None,
                        inline_static_samplers: Arc::new(Vec::new()),
                        param_widths: None,
                        param_widths_slot: None,
                        cache_hit: true,
                        exceeded_budget_words: Some(*word_count),
                    })));
                }
                // Budget was raised or disabled (`max_words == 0`); treat as miss and recompile.
                None
            }
            CachedShaderEntry::Failed {
                kind,
                static_label,
                gfx10_error,
                ..
            } => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.negative_hits.fetch_add(1, Ordering::Relaxed);
                Some(CachedLookupState::Ready(Err(
                    CachedShaderEntry::reconstruct_error(
                        *kind,
                        *static_label,
                        gfx10_error.as_ref(),
                    ),
                )))
            }
        }
    }

    fn resolve_cached_state(
        &self,
        key: &ShaderCacheKey,
        state: CachedLookupState,
    ) -> Option<Result<ShaderCompileResult, ShaderBridgeError>> {
        match state {
            CachedLookupState::Ready(result) => Some(result),
            CachedLookupState::NeedsMaterialize {
                store,
                required_subgroup_size,
                inline_static_samplers,
                param_widths_slot,
            } => match store.materialize() {
                Ok(words) => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    Some(Ok(ShaderCompileResult {
                        words,
                        required_subgroup_size,
                        inline_static_samplers,
                        param_widths: param_widths_slot.get().copied(),
                        param_widths_slot: Some(param_widths_slot),
                        cache_hit: true,
                        exceeded_budget_words: None,
                    }))
                }
                Err(_) => {
                    // Fail-closed: evict the corrupted entry if it is still the exact same buffer
                    // and let the caller treat this lookup as a cache miss/recompile.
                    if let SpirvWordStore::Zstd { compressed, .. } = &store {
                        let mut guard = self.modules.write().unwrap_or_else(|e| e.into_inner());
                        let still_same_corrupt = matches!(
                            guard.get(key),
                            Some(CachedShaderEntry::Compiled {
                                words: SpirvWordStore::Zstd { compressed: cur, .. },
                                ..
                            }) if Arc::ptr_eq(cur, compressed)
                        );
                        if still_same_corrupt {
                            guard.remove(key);
                        }
                    }
                    None
                }
            },
        }
    }

    fn make_cache_key(
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
    ) -> (ShaderCacheKey, ShaderCompileOptions) {
        let default_base = root_sig
            .and_then(|rs| u32::try_from(rs.static_samplers.len()).ok())
            .unwrap_or(0);
        let norm_force =
            options.force_sampler_table && root_sig.is_none_or(|rs| rs.static_samplers.is_empty());
        let norm_base = options
            .inline_sampler_base_offset
            .filter(|&b| b != default_base);
        let norm_param_widths = options
            .param_widths
            .map(ParamWidthsSpec::canonicalized)
            .filter(ParamWidthsSpec::has_half);
        let compute_with_rs = expected_stage == ShaderStage::Compute && root_sig.is_some();
        let effective_force_bvh_stub = compute_with_rs
            && (options.force_bvh_stub
                || (!options.fssm_bvh_software_guest_va
                    && crate::nobc_fssm::fssm_force_bvh_stub_enabled()));
        let norm_bvh_float_mode = if compute_with_rs && !effective_force_bvh_stub {
            options.bvh_float_mode
        } else {
            gfx10_spv::spirv::BvhFloatMode::CheckedPortable
        };
        let norm_bvh_telemetry =
            compute_with_rs && !effective_force_bvh_stub && options.bvh_telemetry;
        let is_dxbc = bytes[..4] == crate::dxbc::DXBC_MAGIC;
        let would_salt_bvh = is_dxbc
            && (effective_force_bvh_stub
                || norm_bvh_float_mode == gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve
                || norm_bvh_telemetry);
        let (effective_force_bvh_stub, norm_bvh_float_mode, norm_bvh_telemetry) =
            if would_salt_bvh && !crate::dxbc::dxbc_compute_may_use_bvh(bytes, expected_stage) {
                (
                    false,
                    gfx10_spv::spirv::BvhFloatMode::CheckedPortable,
                    false,
                )
            } else {
                (
                    effective_force_bvh_stub,
                    norm_bvh_float_mode,
                    norm_bvh_telemetry,
                )
            };
        let norm_options = ShaderCompileOptions {
            force_sampler_table: norm_force,
            inline_sampler_base_offset: norm_base,
            param_widths: norm_param_widths,
            fssm_bvh_software_guest_va: compute_with_rs
                && !effective_force_bvh_stub
                && options.fssm_bvh_software_guest_va,
            force_bvh_stub: effective_force_bvh_stub,
            bvh_float_mode: norm_bvh_float_mode,
            bvh_telemetry: norm_bvh_telemetry,
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytes);
        if is_dxbc {
            if let Some(rs) = root_sig {
                rs.hash_into(&mut hasher);
            }
            if norm_options.force_sampler_table || norm_options.inline_sampler_base_offset.is_some()
            {
                hasher.update(b"NYXISAMP");
                hasher.update(&[u8::from(norm_options.force_sampler_table)]);
                match norm_options.inline_sampler_base_offset {
                    Some(base) => {
                        hasher.update(&[1]);
                        hasher.update(&base.to_le_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
            }
            if let Some(pw) = norm_options.param_widths {
                hasher.update(b"NYXIPW\0\x01");
                hasher.update(&pw.present_mask.to_le_bytes());
                hasher.update(&pw.rows);
            }
            if norm_options.force_bvh_stub {
                hasher.update(b"NYXIBVH\0STUB\x01");
            } else if norm_options.bvh_float_mode
                == gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve
            {
                hasher.update(b"NYXIBVH\0NATF\x01");
            }
            if norm_options.bvh_telemetry {
                hasher.update(b"NYXIBVH\0TELEM\x01");
            }
        }
        let digest: [u8; 32] = *hasher.finalize().as_bytes();
        let key = (digest, stage_key(expected_stage));
        (key, norm_options)
    }

    pub(crate) fn contains_entry(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
    ) -> bool {
        if bytes.len() < 4 {
            return false;
        }
        let (key, _) = Self::make_cache_key(bytes, expected_stage, root_sig, options);
        let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
        guard.contains_key(&key)
    }

    pub(crate) fn get_or_compile_with_translator<F>(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
        options: ShaderCompileOptions,
        max_words: usize,
        translate: F,
    ) -> Result<ShaderCompileResult, ShaderBridgeError>
    where
        F: FnOnce(ShaderCompileOptions) -> Result<CompiledSpirv, ShaderBridgeError>,
    {
        if bytes.len() < 4 {
            return Err(ShaderBridgeError::Malformed(
                "shader blob shorter than 4 bytes",
            ));
        }
        let (key, norm_options) = Self::make_cache_key(bytes, expected_stage, root_sig, options);
        let in_flight_key = (key, max_words);

        // Fast path: cache hit without touching the in-flight mutex.
        let mut evicted_corrupt = false;
        let fast_pending = {
            let guard = self.modules.read().unwrap_or_else(|p| p.into_inner());
            self.lookup_cached_entry(&guard, &key, max_words)
        };
        if let Some(state) = fast_pending {
            if let Some(result) = self.resolve_cached_state(&key, state) {
                return result;
            }
            evicted_corrupt = true;
        }

        // Single-flight miss path. Lock order: `in_flight` -> `modules`.
        loop {
            let lookup = {
                let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                let guard = self.modules.read().unwrap_or_else(|e| e.into_inner());
                match self.lookup_cached_entry(&guard, &key, max_words) {
                    Some(state) => CacheLookup::Cached(state),
                    None => {
                        drop(guard);
                        if let Some(slot) = in_flight.get(&in_flight_key).cloned() {
                            CacheLookup::Wait(slot)
                        } else {
                            let slot = Arc::new(InFlightSlot::new());
                            in_flight.insert(in_flight_key, Arc::clone(&slot));
                            self.misses.fetch_add(1, Ordering::Relaxed);
                            CacheLookup::Lead(slot)
                        }
                    }
                }
            };

            match lookup {
                CacheLookup::Cached(state) => {
                    if let Some(result) = self.resolve_cached_state(&key, state) {
                        return result;
                    }
                    evicted_corrupt = true;
                }
                CacheLookup::Wait(slot) => return slot.wait(),
                CacheLookup::Lead(slot) => {
                    let _in_flight_guard = InFlightTranslateGuard::enter(&self.in_flight_compiles);
                    let guard = LeaderGuard {
                        cache: self,
                        key,
                        in_flight_key,
                        slot,
                        allow_overwrite_compiled: evicted_corrupt,
                        finished: false,
                    };
                    return match translate(norm_options) {
                        Ok(compiled) => {
                            let word_count = compiled.words.len();
                            if crate::device::exceeds_host_spirv_word_budget(word_count, max_words)
                            {
                                drop(compiled.words);
                                Ok(guard.finish_exceeded_budget(
                                    word_count,
                                    compiled.required_subgroup_size,
                                    compiled.inline_static_samplers,
                                    compiled.param_widths,
                                ))
                            } else {
                                Ok(guard.finish_compiled(compiled))
                            }
                        }
                        Err(err) => Err(guard.finish_err(err)),
                    };
                }
            }
        }
    }

    /// Resolve a shader blob into SPIR-V words using an optional [`crate::root_sig::NyrsRootSignature`]
    /// for DXBC `RootBlock` layout, caching by BLAKE3 digest of `(bytes, root_sig)`.
    pub fn get_or_compile_with_root(
        &self,
        bytes: &[u8],
        expected_stage: ShaderStage,
        root_sig: Option<&crate::root_sig::NyrsRootSignature>,
    ) -> Result<Arc<Vec<u32>>, ShaderBridgeError> {
        self.get_or_compile_with_root_info(bytes, expected_stage, root_sig)
            .map(|res| res.words)
    }
}

/// Decode or compile `bytes` (raw SPIR-V or `NYXS` package) without caching.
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

    fn synthetic_spirv_bytes() -> Vec<u8> {
        // Minimal valid 5-word SPIR-V header for cache unit tests (no GPU compilation).
        let words: [u32; 5] = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn shader_cache_reports_hit_and_miss_and_preserves_compat_api() {
        let cache = ShaderCache::new();
        let blob = synthetic_spirv_bytes();

        let first = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("first compile succeeds");
        assert!(!first.cache_hit);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        let second = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("second compile hits cache");
        assert!(second.cache_hit);
        assert_eq!(first.words, second.words);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);

        let compat = cache
            .get_or_compile_with_root(&blob, ShaderStage::Compute, None)
            .expect("compat call hits cache");
        assert_eq!(compat, first.words);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 2);

        // Blobs shorter than 4 bytes fail before hashing and do not affect hit/miss counters.
        let err = cache.get_or_compile_with_root_info(&[0u8; 2], ShaderStage::Compute, None);
        assert!(matches!(err, Err(ShaderBridgeError::Malformed(_))));
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 2);

        // Deterministic failure (>= 4 bytes) is negatively cached on miss, then hits without recompiling.
        let bad_blob = [0xDE, 0xAD, 0xBE, 0xEF];
        let err_bad = cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Compute, None);
        assert!(matches!(err_bad, Err(ShaderBridgeError::Unsupported(_))));
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 2);
        assert_eq!(cache.negative_hits(), 0);
        assert!(cache.is_dirty());

        let err_bad_hit =
            cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Compute, None);
        assert!(matches!(
            err_bad_hit,
            Err(ShaderBridgeError::Unsupported(
                "unrecognized shader blob (expected SPIR-V magic, NYXS container, or DXBC container)"
            ))
        ));
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 3);
        assert_eq!(cache.negative_hits(), 1);
    }

    #[test]
    fn shader_cache_caches_budget_exceeded_without_retaining_words_and_recompiles_when_raised() {
        let cache = ShaderCache::new();
        let blob = synthetic_spirv_bytes(); // 5 words

        let over = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 4)
            .expect("returns budget-exceeded outcome without retaining module");
        assert!(!over.cache_hit);
        assert!(over.words.is_empty());
        assert_eq!(over.exceeded_budget_words, Some(5));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.budget_hits(), 0);

        // Subsequent lookup within the same tight budget hits cache immediately.
        let over_hit = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 4)
            .expect("returns cached budget-exceeded outcome");
        assert!(over_hit.cache_hit);
        assert!(over_hit.words.is_empty());
        assert_eq!(over_hit.exceeded_budget_words, Some(5));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.budget_hits(), 1);

        // Raising max_words to 5 bypasses the stale budget rejection and caches the compiled module.
        let exact = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 5)
            .expect("exact limit recompiles and caches module");
        assert!(!exact.cache_hit);
        assert_eq!(exact.exceeded_budget_words, None);
        assert_eq!(exact.words.len(), 5);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 1);

        let hit = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 5)
            .expect("subsequent call hits compiled cache entry");
        assert!(hit.cache_hit);
        assert_eq!(hit.exceeded_budget_words, None);
        assert_eq!(hit.words.len(), 5);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 2);

        // Lowering max_words below the cached compiled entry still reports exceeded_budget_words.
        let lowered = cache
            .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 3)
            .expect("lowered budget short-circuits against compiled entry word count");
        assert!(lowered.cache_hit);
        assert!(lowered.words.is_empty());
        assert_eq!(lowered.exceeded_budget_words, Some(5));
        assert_eq!(cache.budget_hits(), 2);
    }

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

    #[test]
    fn single_flight_coalesces_eight_racing_threads_to_one_translation() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let translations = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let blob = synthetic_spirv_bytes();

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let t = Arc::clone(&translations);
            let b = Arc::clone(&barrier);
            let blob = blob.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    0,
                    |_| {
                        t.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(40));
                        Ok(CompiledSpirv::without_subgroup_size(vec![
                            SPIRV_MAGIC,
                            0x0001_0600,
                            0,
                            1,
                            0,
                        ]))
                    },
                )
                .expect("coalesced compile succeeds")
            }));
        }

        let mut leader_count = 0usize;
        let mut waiter_count = 0usize;
        let mut first_ptr = None;
        for h in handles {
            let res = h.join().unwrap();
            if res.cache_hit {
                waiter_count += 1;
            } else {
                leader_count += 1;
            }
            let ptr = Arc::as_ptr(&res.words);
            match first_ptr {
                None => first_ptr = Some(ptr),
                Some(p) => assert_eq!(ptr, p, "all threads must share the same Arc"),
            }
            assert_eq!(res.words.len(), 5);
            assert_eq!(res.exceeded_budget_words, None);
        }

        assert_eq!(translations.load(Ordering::SeqCst), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(leader_count, 1);
        assert_eq!(waiter_count, 7);
        assert_eq!(cache.len(), 1);

        // Follow-up call hits cache directly.
        let hit = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| unreachable!("must hit cache"),
            )
            .expect("cache hit");
        assert!(hit.cache_hit);
        assert_eq!(Arc::as_ptr(&hit.words), first_ptr.unwrap());
    }

    #[test]
    fn single_flight_fans_out_failures_and_caches_negative_entry() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let translations = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let bad_blob = vec![0xDE, 0xAD, 0xBE, 0xEF];

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let t = Arc::clone(&translations);
            let b = Arc::clone(&barrier);
            let blob = bad_blob.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Fragment,
                    None,
                    ShaderCompileOptions::default(),
                    0,
                    |_| {
                        t.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(30));
                        Err(ShaderBridgeError::Unsupported("synthetic boom"))
                    },
                )
            }));
        }

        for h in handles {
            let res = h.join().unwrap();
            assert!(matches!(
                res,
                Err(ShaderBridgeError::Unsupported("synthetic boom"))
            ));
        }

        assert_eq!(translations.load(Ordering::SeqCst), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.len(), 1);

        let neg_hit = cache.get_or_compile_with_translator(
            &bad_blob,
            ShaderStage::Fragment,
            None,
            ShaderCompileOptions::default(),
            0,
            |_| unreachable!("must hit negative cache"),
        );
        assert!(matches!(
            neg_hit,
            Err(ShaderBridgeError::Unsupported("synthetic boom"))
        ));
        assert_eq!(cache.negative_hits(), 1);
    }

    #[test]
    fn single_flight_leader_panic_unblocks_waiters_without_poisoning_cache() {
        use std::sync::mpsc;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let blob = synthetic_spirv_bytes();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (go_panic_tx, go_panic_rx) = mpsc::channel();

        let c_leader = Arc::clone(&cache);
        let b_leader = blob.clone();
        let leader = thread::spawn(move || {
            c_leader.get_or_compile_with_translator(
                &b_leader,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    entered_tx.send(()).unwrap();
                    go_panic_rx.recv().unwrap();
                    panic!("simulated translator panic");
                },
            )
        });

        entered_rx.recv().unwrap();
        let c_waiter = Arc::clone(&cache);
        let b_waiter = blob.clone();
        let waiter = thread::spawn(move || {
            c_waiter.get_or_compile_with_translator(
                &b_waiter,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| unreachable!("waiter must coalesce on leader slot"),
            )
        });

        thread::sleep(Duration::from_millis(25));
        go_panic_tx.send(()).unwrap();

        assert!(leader.join().is_err());
        let waiter_res = waiter.join().unwrap();
        assert!(matches!(
            waiter_res,
            Err(ShaderBridgeError::Malformed("shader compilation panicked"))
        ));
        assert!(cache.is_empty());

        // Subsequent call retries cleanly.
        let ok = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    Ok(CompiledSpirv::without_subgroup_size(vec![
                        SPIRV_MAGIC,
                        0x0001_0600,
                        0,
                        1,
                        0,
                    ]))
                },
            )
            .expect("retry after panic succeeds");
        assert!(!ok.cache_hit);
        assert_eq!(ok.words.len(), 5);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn single_flight_separates_different_max_words_budgets() {
        use std::sync::mpsc;
        use std::thread;

        let cache = Arc::new(ShaderCache::new());
        let blob = synthetic_spirv_bytes(); // 5 words
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        // Thread A starts with a tight budget (max_words = 4) and blocks inside translate.
        let c_small = Arc::clone(&cache);
        let b_small = blob.clone();
        let t_small = thread::spawn(move || {
            c_small
                .get_or_compile_with_translator(
                    &b_small,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    4,
                    |_| {
                        entered_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                        Ok(CompiledSpirv::without_subgroup_size(vec![
                            SPIRV_MAGIC,
                            0x0001_0600,
                            0,
                            1,
                            0,
                        ]))
                    },
                )
                .expect("small budget completes")
        });

        entered_rx.recv().unwrap();

        // Thread B has a larger budget (max_words = 5) and MUST NOT block on Thread A's
        // in-flight slot (which will discard its result as ExceededBudget).
        let large_res = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                5,
                |_| {
                    Ok(CompiledSpirv::without_subgroup_size(vec![
                        SPIRV_MAGIC,
                        0x0001_0600,
                        0,
                        1,
                        0,
                    ]))
                },
            )
            .expect("larger budget compiles independently");
        assert!(!large_res.cache_hit);
        assert_eq!(large_res.exceeded_budget_words, None);
        assert_eq!(large_res.words.len(), 5);

        // Let Thread A finish; it returns ExceededBudget to itself but MUST NOT overwrite
        // the Compiled entry stored by Thread B.
        release_tx.send(()).unwrap();
        let small_res = t_small.join().unwrap();
        assert!(!small_res.cache_hit);
        assert!(small_res.words.is_empty());
        assert_eq!(small_res.exceeded_budget_words, Some(5));

        let hit = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                5,
                |_| unreachable!("Compiled entry must not be overwritten by ExceededBudget"),
            )
            .expect("compiled entry retained");
        assert!(hit.cache_hit);
        assert_eq!(hit.words.len(), 5);
        assert_eq!(hit.exceeded_budget_words, None);
    }

    #[test]
    fn shader_cache_in_flight_compiles_returns_to_zero_on_success_error_panic_and_concurrency() {
        use std::sync::mpsc;
        use std::thread;

        let cache = Arc::new(ShaderCache::new());
        let other_cache = ShaderCache::new();
        assert_eq!(cache.in_flight_compiles(), 0);
        assert_eq!(other_cache.in_flight_compiles(), 0);

        // Two distinct shaders compiling concurrently -> in_flight_compiles() == 2,
        // isolated from `other_cache`, returning to 0 on completion.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (rel1_tx, rel1_rx) = mpsc::channel();
        let (rel2_tx, rel2_rx) = mpsc::channel();

        let blob_a = vec![0x01, 0x02, 0x03, 0x04];
        let blob_b = vec![0x05, 0x06, 0x07, 0x08];

        let c1 = Arc::clone(&cache);
        let e1 = entered_tx.clone();
        let t1 = thread::spawn(move || {
            c1.get_or_compile_with_translator(
                &blob_a,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    e1.send(()).unwrap();
                    rel1_rx.recv().unwrap();
                    Ok(CompiledSpirv::without_subgroup_size(vec![
                        SPIRV_MAGIC,
                        0x0001_0600,
                        0,
                        1,
                        0,
                    ]))
                },
            )
        });

        let c2 = Arc::clone(&cache);
        let e2 = entered_tx;
        let t2 = thread::spawn(move || {
            c2.get_or_compile_with_translator(
                &blob_b,
                ShaderStage::Fragment,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| {
                    e2.send(()).unwrap();
                    rel2_rx.recv().unwrap();
                    Err(ShaderBridgeError::Unsupported("synthetic translation fail"))
                },
            )
        });

        entered_rx.recv().unwrap();
        entered_rx.recv().unwrap();
        assert_eq!(cache.in_flight_compiles(), 2);
        assert_eq!(other_cache.in_flight_compiles(), 0);

        rel1_tx.send(()).unwrap();
        assert!(t1.join().unwrap().is_ok());
        assert_eq!(cache.in_flight_compiles(), 1);

        rel2_tx.send(()).unwrap();
        assert!(t2.join().unwrap().is_err());
        assert_eq!(cache.in_flight_compiles(), 0);

        // Panic inside leader translation also drops the RAII guard cleanly to 0.
        let c3 = Arc::clone(&cache);
        let blob_c = vec![0x09, 0x0A, 0x0B, 0x0C];
        let panic_res = thread::spawn(move || {
            let _ = c3.get_or_compile_with_translator(
                &blob_c,
                ShaderStage::Vertex,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| panic!("synthetic translate panic"),
            );
        })
        .join();
        assert!(panic_res.is_err());
        assert_eq!(cache.in_flight_compiles(), 0);
    }

    fn build_test_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header = 32 + chunks.len() * 4;
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for &(tag, data) in chunks {
            offsets.push((header + body.len()) as u32);
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let total = (header + body.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&body);
        out
    }

    fn build_test_nobc_dxbc(stage_kind: u32, isa_words: &[u32]) -> Vec<u8> {
        use std::io::Write as _;

        use flate2::Compression;
        use flate2::write::ZlibEncoder;

        let isa: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let code_off = crate::nobc_fssm::FSSM_MIN_HEADER_BYTES;
        let code_size = isa.len();
        let code_end = code_off + code_size;
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&crate::nobc_fssm::FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&crate::nobc_fssm::FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[code_off..code_end].copy_from_slice(&isa);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");

        let mut xbch = vec![0u8; crate::nobc_fssm::XBCH_HEADER_BYTES + compressed.len()];
        xbch[0x00..0x04].copy_from_slice(&crate::nobc_fssm::XBCH_MAGIC);
        xbch[0x04..0x08].copy_from_slice(&crate::nobc_fssm::XBCH_VERSION.to_le_bytes());
        xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
        xbch[crate::nobc_fssm::XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

        let program_version = (stage_kind << 16) | (6u32 << 4);
        let total_dxil_len = 24 + crate::nobc_fssm::NOBC_MAGIC.len() + xbch.len();
        let mut dxil = Vec::with_capacity(total_dxil_len);
        dxil.extend_from_slice(&program_version.to_le_bytes());
        dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&(crate::nobc_fssm::NOBC_MAGIC.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&crate::nobc_fssm::NOBC_MAGIC);
        dxil.extend_from_slice(&xbch);

        build_test_dxbc_container(&[(b"DXIL", &dxil)])
    }

    fn build_test_root_sig() -> crate::root_sig::NyrsRootSignature {
        crate::root_sig::NyrsRootSignature {
            parameters: vec![crate::root_sig::RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            }],
            static_samplers: Vec::new(),
        }
    }

    #[test]
    fn make_cache_key_scopes_bvh_salts_to_bvh_shaders_lazily_and_fails_closed() {
        use gfx10_spv::spirv::BvhFloatMode;

        const S_ENDPGM: u32 = crate::nobc_fssm::S_ENDPGM;
        const S_NOP_0: u32 = 0xBF80_0000;
        // MIMG `image_bvh_intersect_ray v[12:15], v[1:11], s[8:11] dmask:0xf unorm r128`.
        const IMAGE_BVH_W0: u32 = 0xF198_9F01;
        const IMAGE_BVH_W1: u32 = 0x0002_0C01;
        // MIMG `image_bvh64_intersect_ray` (opcode 0xE7 = 0xE6 + 1).
        const IMAGE_BVH64_W0: u32 = 0xF19C_9F01;

        let rs = build_test_root_sig();
        let non_bvh_cs = build_test_nobc_dxbc(5, &[S_NOP_0, S_ENDPGM]);
        let bvh_cs = build_test_nobc_dxbc(5, &[IMAGE_BVH_W0, IMAGE_BVH_W1, S_ENDPGM]);
        let bvh64_cs = build_test_nobc_dxbc(5, &[IMAGE_BVH64_W0, IMAGE_BVH_W1, S_ENDPGM]);
        let malformed_cs = {
            let mut bad = vec![0u8; 32];
            bad[..4].copy_from_slice(b"DXBC");
            bad
        };

        let opts_default = ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            ..ShaderCompileOptions::default()
        };
        let opts_native = ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            bvh_float_mode: BvhFloatMode::NativeFloatPreserve,
            ..ShaderCompileOptions::default()
        };
        let opts_stub = ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            force_bvh_stub: true,
            ..ShaderCompileOptions::default()
        };

        let expected_hash = |bytes: &[u8], salt: Option<&[u8]>| -> ShaderCacheKey {
            let mut h = blake3::Hasher::new();
            h.update(bytes);
            rs.hash_into(&mut h);
            if let Some(tag) = salt {
                h.update(tag);
            }
            (*h.finalize().as_bytes(), stage_key(ShaderStage::Compute))
        };

        // 1. Default CheckedPortable path is lazy: zero BVH scans (even on BVH shaders).
        crate::dxbc::reset_dxbc_bvh_scan_calls();
        let (k_bvh_def, norm_bvh_def) =
            ShaderCache::make_cache_key(&bvh_cs, ShaderStage::Compute, Some(&rs), opts_default);
        assert_eq!(crate::dxbc::dxbc_bvh_scan_calls(), 0);
        assert_eq!(k_bvh_def, expected_hash(&bvh_cs, None));
        assert_eq!(norm_bvh_def.bvh_float_mode, BvhFloatMode::CheckedPortable);
        assert!(!norm_bvh_def.force_bvh_stub);

        // 2. Non-BVH rooted compute collapses NativeFloatPreserve and stub to CheckedPortable.
        let (k_nb_def, _) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_default);
        crate::dxbc::reset_dxbc_bvh_scan_calls();
        let (k_nb_nat, norm_nb_nat) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_native);
        assert_eq!(crate::dxbc::dxbc_bvh_scan_calls(), 1);
        assert_eq!(k_nb_nat, k_nb_def);
        assert_eq!(k_nb_nat, expected_hash(&non_bvh_cs, None));
        assert_eq!(norm_nb_nat.bvh_float_mode, BvhFloatMode::CheckedPortable);
        assert!(!norm_nb_nat.force_bvh_stub);

        crate::dxbc::reset_dxbc_bvh_scan_calls();
        let (k_nb_stub, norm_nb_stub) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_stub);
        assert_eq!(crate::dxbc::dxbc_bvh_scan_calls(), 1);
        assert_eq!(k_nb_stub, k_nb_def);
        assert_eq!(norm_nb_stub.bvh_float_mode, BvhFloatMode::CheckedPortable);
        assert!(!norm_nb_stub.force_bvh_stub);

        // 3. BVH and BVH64 compute shaders keep exact tag bytes and distinct keys.
        for bvh_blob in [&bvh_cs, &bvh64_cs] {
            let (k_def, _) = ShaderCache::make_cache_key(
                bvh_blob,
                ShaderStage::Compute,
                Some(&rs),
                opts_default,
            );
            let (k_nat, norm_nat) =
                ShaderCache::make_cache_key(bvh_blob, ShaderStage::Compute, Some(&rs), opts_native);
            let (k_stub, norm_stub) =
                ShaderCache::make_cache_key(bvh_blob, ShaderStage::Compute, Some(&rs), opts_stub);
            assert_eq!(k_def, expected_hash(bvh_blob, None));
            assert_eq!(k_nat, expected_hash(bvh_blob, Some(b"NYXIBVH\0NATF\x01")));
            assert_eq!(k_stub, expected_hash(bvh_blob, Some(b"NYXIBVH\0STUB\x01")));
            assert_ne!(k_nat, k_def);
            assert_ne!(k_stub, k_def);
            assert_ne!(k_nat, k_stub);
            assert_eq!(norm_nat.bvh_float_mode, BvhFloatMode::NativeFloatPreserve);
            assert!(norm_stub.force_bvh_stub);
        }

        // 4. Malformed DXBC fails closed and retains both salts.
        let (k_bad_def, _) = ShaderCache::make_cache_key(
            &malformed_cs,
            ShaderStage::Compute,
            Some(&rs),
            opts_default,
        );
        let (k_bad_nat, norm_bad_nat) = ShaderCache::make_cache_key(
            &malformed_cs,
            ShaderStage::Compute,
            Some(&rs),
            opts_native,
        );
        let (k_bad_stub, norm_bad_stub) =
            ShaderCache::make_cache_key(&malformed_cs, ShaderStage::Compute, Some(&rs), opts_stub);
        assert_eq!(k_bad_def, expected_hash(&malformed_cs, None));
        assert_eq!(
            k_bad_nat,
            expected_hash(&malformed_cs, Some(b"NYXIBVH\0NATF\x01"))
        );
        assert_eq!(
            k_bad_stub,
            expected_hash(&malformed_cs, Some(b"NYXIBVH\0STUB\x01"))
        );
        assert_eq!(
            norm_bad_nat.bvh_float_mode,
            BvhFloatMode::NativeFloatPreserve
        );
        assert!(norm_bad_stub.force_bvh_stub);

        // 5. `bvh_telemetry` salts BVH/BVH64 compute keys distinctly while keeping non-BVH and
        //    stub-forced keys unchanged.
        let opts_telem = ShaderCompileOptions {
            bvh_telemetry: true,
            ..ShaderCompileOptions::default()
        };
        let opts_telem_stub = ShaderCompileOptions {
            bvh_telemetry: true,
            force_bvh_stub: true,
            ..ShaderCompileOptions::default()
        };
        let (k_nb_telem, norm_nb_telem) =
            ShaderCache::make_cache_key(&non_bvh_cs, ShaderStage::Compute, Some(&rs), opts_telem);
        assert_eq!(k_nb_telem, expected_hash(&non_bvh_cs, None));
        assert!(!norm_nb_telem.bvh_telemetry);
        for bvh_blob in [&bvh_cs, &bvh64_cs] {
            let (k_def, _) = ShaderCache::make_cache_key(
                bvh_blob,
                ShaderStage::Compute,
                Some(&rs),
                opts_default,
            );
            let (k_telem, norm_telem) =
                ShaderCache::make_cache_key(bvh_blob, ShaderStage::Compute, Some(&rs), opts_telem);
            let (k_telem_stub, norm_telem_stub) = ShaderCache::make_cache_key(
                bvh_blob,
                ShaderStage::Compute,
                Some(&rs),
                opts_telem_stub,
            );
            assert_eq!(
                k_telem,
                expected_hash(bvh_blob, Some(b"NYXIBVH\0TELEM\x01"))
            );
            assert_ne!(k_telem, k_def);
            assert!(norm_telem.bvh_telemetry);
            assert_eq!(
                k_telem_stub,
                expected_hash(bvh_blob, Some(b"NYXIBVH\0STUB\x01"))
            );
            assert!(!norm_telem_stub.bvh_telemetry);
        }
    }

    fn large_repetitive_spirv_words(word_count: usize, tag: u32) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, tag, 1, 0];
        let pattern = [0x0004_0015u32, 0x0001_0000, 0x0002_0020, 0x0000_0042];
        while words.len() < word_count {
            words.push(pattern[words.len() % pattern.len()]);
        }
        words
    }

    fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn budget_hit_on_compressed_entry_does_not_decompress() {
        let cache = ShaderCache::new();
        let words = large_repetitive_spirv_words(2048, 1); // 8 KiB
        let blob = words_to_le_bytes(&words);
        let (key, _) = ShaderCache::make_cache_key(
            &blob,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
        );

        // Store a corrupt Zstd payload whose word_count exceeds max_words. If lookup attempted
        // to decompress before checking the word budget, it would evict and recompile.
        {
            let mut guard = cache.modules.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(
                key,
                CachedShaderEntry::Compiled {
                    words: SpirvWordStore::Zstd {
                        compressed: Arc::from(b"corrupt-zstd-frame".as_slice()),
                        word_count: 2048,
                    },
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(None),
                },
            );
        }

        let res = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                1024,
                |_| unreachable!("budget hit must not decompress or recompile"),
            )
            .expect("budget hit succeeds without decompression");
        assert!(res.cache_hit);
        assert!(res.words.is_empty());
        assert_eq!(res.exceeded_budget_words, Some(2048));
        assert_eq!(cache.budget_hits(), 1);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn corrupt_zstd_entry_is_evicted_and_recompiled_fail_closed() {
        let cache = ShaderCache::new();
        let expected_words = large_repetitive_spirv_words(2048, 9);
        let blob = words_to_le_bytes(&expected_words);
        let (key, _) = ShaderCache::make_cache_key(
            &blob,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
        );

        {
            let mut guard = cache.modules.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(
                key,
                CachedShaderEntry::Compiled {
                    words: SpirvWordStore::Zstd {
                        compressed: Arc::from(b"corrupt-zstd-payload".as_slice()),
                        word_count: expected_words.len(),
                    },
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(None),
                },
            );
        }

        // First lookup fails decompression, evicts the corrupt entry, and recompiles cleanly.
        let healed = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("corrupt entry recompiles cleanly");
        assert!(!healed.cache_hit);
        assert_eq!(*healed.words, expected_words);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.len(), 1);

        // Subsequent lookup hits the healed compressed entry and returns bit-identical words.
        let hit = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("healed entry hits cache");
        assert!(hit.cache_hit);
        assert_eq!(*hit.words, expected_words);
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn single_flight_large_compressed_leader_and_waiters_share_original_arc() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::Duration;

        let cache = Arc::new(ShaderCache::new());
        let translations = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let expected_words = large_repetitive_spirv_words(4096, 17); // 16 KiB
        let blob = words_to_le_bytes(&expected_words);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let t = Arc::clone(&translations);
            let b = Arc::clone(&barrier);
            let blob = blob.clone();
            let words = expected_words.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    0,
                    |_| {
                        t.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(40));
                        Ok(CompiledSpirv::without_subgroup_size(words))
                    },
                )
                .expect("coalesced large compile succeeds")
            }));
        }

        let mut first_ptr = None;
        let mut leader_count = 0usize;
        let mut waiter_count = 0usize;
        for h in handles {
            let res = h.join().unwrap();
            if res.cache_hit {
                waiter_count += 1;
            } else {
                leader_count += 1;
            }
            let ptr = Arc::as_ptr(&res.words);
            match first_ptr {
                None => first_ptr = Some(ptr),
                Some(p) => assert_eq!(ptr, p, "leader and waiters must share the original Arc"),
            }
            assert_eq!(*res.words, expected_words);
        }

        assert_eq!(translations.load(Ordering::SeqCst), 1);
        assert_eq!(leader_count, 1);
        assert_eq!(waiter_count, 7);

        let stats = cache.stats();
        assert_eq!(stats.in_memory_uncompressed_bytes, (4096 * 4) as u64);
        assert!(
            stats.in_memory_compressed_bytes < stats.in_memory_uncompressed_bytes / 2,
            "expected >2x compression, got {} / {}",
            stats.in_memory_compressed_bytes,
            stats.in_memory_uncompressed_bytes
        );

        // Subsequent cache hit decompresses to bit-identical words.
        let hit = cache
            .get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                0,
                |_| unreachable!("must hit cache"),
            )
            .expect("compressed cache hit");
        assert!(hit.cache_hit);
        assert_eq!(*hit.words, expected_words);
    }

    #[test]
    fn stats_reports_compressed_ratio_on_large_repetitive_module() {
        let cache = ShaderCache::new();
        let words = large_repetitive_spirv_words(8192, 5); // 32 KiB
        let blob = words_to_le_bytes(&words);

        let compiled = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile large repetitive module");
        assert!(!compiled.cache_hit);
        assert_eq!(*compiled.words, words);

        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.in_memory_uncompressed_bytes, (8192 * 4) as u64);
        assert!(
            stats.in_memory_compressed_bytes < stats.in_memory_uncompressed_bytes / 2,
            "expected compressed ({}) < uncompressed / 2 ({})",
            stats.in_memory_compressed_bytes,
            stats.in_memory_uncompressed_bytes / 2
        );

        // Second insert of the same key (already cached) does not drift stats.
        let _ = cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("cache hit");
        let stats_after = cache.stats();
        assert_eq!(
            stats_after.in_memory_compressed_bytes,
            stats.in_memory_compressed_bytes
        );
        assert_eq!(
            stats_after.in_memory_uncompressed_bytes,
            stats.in_memory_uncompressed_bytes
        );
    }
}
