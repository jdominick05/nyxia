use std::collections::HashMap;

use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::DxilProgramHeader;
use super::consts::*;
use super::inline::f16_bits_to_f32_bits;
use super::values::SpirvScalarTy;

#[derive(Clone, Debug)]
pub(crate) enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Label,
    Opaque,
    Metadata,
    Integer(u32),
    Pointer(usize),
    Array(usize, u64),
    Vector(usize),
    Struct(Vec<usize>),
    Function {
        ret: usize,
        params: Vec<usize>,
        vararg: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LlvmConst {
    Null(usize),
    Undef(usize),
    Int(usize, i64),
    Float(u32),
    Aggregate(Vec<usize>),
    Data(Vec<u64>),
    CeGep { ptr: usize, indices: Vec<usize> },
}

#[derive(Clone, Debug)]
pub(super) enum MetadataItem {
    String(String),
    Value(usize),
    Node(Vec<Option<usize>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuditTermKind {
    IndirectBr,
    Invoke,
    Resume,
    Switch,
}

#[derive(Clone, Debug)]
pub(crate) enum LlvmInst {
    BinOp {
        res_id: usize,
        ty: usize,
        lhs: usize,
        rhs: usize,
        opcode: u64,
    },
    Cast {
        res_id: usize,
        ty: usize,
        val: usize,
        opcode: u64,
    },
    Cmp {
        res_id: usize,
        lhs: usize,
        rhs: usize,
        pred: u64,
    },
    Select {
        res_id: usize,
        ty: usize,
        cond: usize,
        t_val: usize,
        f_val: usize,
    },
    ExtractVal {
        res_id: usize,
        agg: usize,
        indices: Vec<usize>,
    },
    InsertVal {
        res_id: usize,
        agg_ty: usize,
        agg: usize,
        val: usize,
        indices: Vec<usize>,
    },
    Alloca {
        res_id: usize,
        elem_ty: usize,
    },
    Gep {
        res_id: usize,
        ptr: usize,
        indices: Vec<usize>,
    },
    Load {
        res_id: usize,
        ty: usize,
        ptr: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    AtomicRmw {
        res_id: usize,
        ty: usize,
        ptr: usize,
        val: usize,
        op_code: u64,
        volatile: bool,
        ordering: u64,
        synch_scope: u64,
    },
    Call {
        res_id: usize,
        ty: usize,
        callee: usize,
        args: Vec<usize>,
        fnty: Option<usize>,
    },
    Phi {
        res_id: usize,
        ty: usize,
        incoming: Vec<(usize, usize)>,
    },
    Br {
        dest: usize,
    },
    BrCond {
        cond: usize,
        true_bb: usize,
        false_bb: usize,
    },
    Unreachable,
    Switch {
        cond: usize,
        cond_ty: usize,
        default_bb: usize,
        cases: Vec<(u64, usize)>,
    },
    UnsupportedTerminator(AuditTermKind),
    AuditPlaceholder {
        res_id: Option<usize>,
    },
    Ret(Option<usize>),
}

#[derive(Clone, Debug)]
pub(crate) struct LlvmFunction {
    pub(super) name: Option<String>,
    pub(crate) ty_id: usize,
    pub(crate) is_proto: bool,
    pub(super) val_id: usize,
    pub(crate) blocks: Vec<Vec<LlvmInst>>,
    pub(super) cur_bb: usize,
    pub(crate) val_types: Vec<usize>,
    pub(crate) consts: HashMap<usize, LlvmConst>,
}

impl LlvmFunction {
    pub(super) fn push_inst(&mut self, inst: LlvmInst, is_terminator: bool) {
        if self.cur_bb >= self.blocks.len() {
            self.blocks.resize_with(self.cur_bb + 1, Vec::new);
        }
        self.blocks[self.cur_bb].push(inst);
        if is_terminator {
            self.cur_bb += 1;
        }
    }

    pub(crate) fn all_insts(&self) -> impl Iterator<Item = &LlvmInst> {
        self.blocks.iter().flat_map(|bb| bb.iter())
    }
}

/// Decoded DXIL resource binding from `dx.resources` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxilResourceBinding {
    /// Resource class (`0`=SRV, `1`=UAV, `2`=CBV, `3`=Sampler).
    pub class: u8,
    /// Range ID used by `dx.op.createHandle`.
    pub range_id: u32,
    /// Register space (`space0`, etc.).
    pub space: u32,
    /// Base shader register (`b#`, `t#`, `u#`, `s#`).
    pub register: u32,
    /// Binding range size.
    pub count: u32,
    /// DXIL `ResourceKind` (`2`=Texture2D, `10`=TypedBuffer, `11`=RawBuffer, `12`=StructuredBuffer, `13`=CBuffer, `14`=Sampler).
    pub kind: u32,
    /// Element/struct stride in bytes for structured buffers (0 otherwise).
    pub stride: u32,
    /// UAV declared `globallycoherent`: its writes must reach other thread groups of the dispatch.
    pub globally_coherent: bool,
    /// Optional resource name.
    pub name: String,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GlobalVarMeta {
    pub(super) ty_id: usize,
    pub(crate) addrspace: u32,
    pub(super) is_constant: bool,
}

#[derive(Clone, Debug)]
pub(super) struct PrivateGlobalInfo {
    pub(super) spv_var_id: u32,
    pub(super) ptr_priv_elem: u32,
    pub(super) backing_s: SpirvScalarTy,
    pub(super) dims: Vec<u32>,
    pub(super) is_constant: bool,
}

pub(super) fn count_llvm_array_depth(types: &[LlvmType], mut ty_id: usize) -> usize {
    let mut depth = 0usize;
    while depth < 16 {
        match types.get(ty_id) {
            Some(LlvmType::Array(inner, _)) => {
                depth += 1;
                ty_id = *inner;
            }
            _ => break,
        }
    }
    depth
}

pub(super) fn private_global_scalar_ty(types: &[LlvmType], ty_id: usize) -> Option<SpirvScalarTy> {
    match types.get(ty_id) {
        Some(LlvmType::Float | LlvmType::Half) => Some(SpirvScalarTy::F32),
        Some(LlvmType::Integer(1)) => Some(SpirvScalarTy::Bool),
        Some(LlvmType::Integer(8 | 16 | 32)) => Some(SpirvScalarTy::I32),
        Some(LlvmType::Integer(64)) => Some(SpirvScalarTy::U64),
        _ => None,
    }
}

pub(super) fn unwrap_private_global_type(
    types: &[LlvmType],
    ty_id: usize,
) -> Option<(usize, SpirvScalarTy, Vec<u32>)> {
    let mut dims = Vec::new();
    let mut cur = ty_id;
    let mut depth = 0usize;
    loop {
        if depth >= 16 {
            return None;
        }
        match types.get(cur) {
            Some(LlvmType::Array(inner, len)) => {
                if *len == 0 || *len > (u32::MAX as u64) {
                    return None;
                }
                dims.push(*len as u32);
                cur = *inner;
                depth += 1;
            }
            _ => {
                let backing = private_global_scalar_ty(types, cur)?;
                return Some((cur, backing, dims));
            }
        }
    }
}

fn is_const_zero_in(module: &DxilModule, func: &LlvmFunction, vid: usize) -> bool {
    matches!(
        func.consts
            .get(&vid)
            .or_else(|| module.global_consts.get(&vid)),
        Some(LlvmConst::Null(_)) | Some(LlvmConst::Int(_, 0))
    )
}

pub(super) fn resolve_gep_chain(
    module: &DxilModule,
    func: &LlvmFunction,
    gep_targets: &HashMap<usize, (usize, Vec<usize>)>,
    mut cur: usize,
) -> Option<(usize, Vec<usize>)> {
    let mut rev_chunks: Vec<Vec<usize>> = Vec::new();
    let mut seen = false;
    let mut terminated = false;
    for _ in 0..64 {
        if let Some((base, idxs)) = gep_targets.get(&cur) {
            rev_chunks.push(idxs.clone());
            cur = *base;
            seen = true;
            continue;
        }
        if let Some(LlvmConst::CeGep { ptr: base, indices }) = func
            .consts
            .get(&cur)
            .or_else(|| module.global_consts.get(&cur))
        {
            if indices.len() >= 2 && is_const_zero_in(module, func, indices[0]) {
                rev_chunks.push(indices[1..].to_vec());
                cur = *base;
                seen = true;
                continue;
            } else if indices.len() == 1 && is_const_zero_in(module, func, indices[0]) {
                cur = *base;
                seen = true;
                continue;
            } else {
                return None;
            }
        }
        terminated = true;
        break;
    }
    if !seen || !terminated {
        return None;
    }
    let mut flat = Vec::new();
    for chunk in rev_chunks.into_iter().rev() {
        flat.extend(chunk);
    }
    Some((cur, flat))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_private_global_init_const(
    module: &DxilModule,
    b: &mut SpvBuilder,
    ty_id: usize,
    level_spv_tys: &[u32],
    init_c: Option<&LlvmConst>,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2u32: u32,
    u32_consts: &mut HashMap<u32, u32>,
    i32_consts: &mut HashMap<i32, u32>,
    f32_consts: &mut HashMap<u32, u32>,
    u64_consts: &mut HashMap<u64, u32>,
    c_bool_true: &mut Option<u32>,
    c_bool_false: u32,
    null_consts: &mut HashMap<u32, u32>,
) -> Result<u32, ShaderBridgeError> {
    let spv_ty = level_spv_tys[0];
    let get_u32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, val: u32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
            map.insert(val, id);
            id
        }
    };
    let get_i32_c = |b: &mut SpvBuilder, map: &mut HashMap<i32, u32>, val: i32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_i32, id, val as u32]);
            map.insert(val, id);
            id
        }
    };
    let get_f32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, bits: u32| -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, id, bits]);
            map.insert(bits, id);
            id
        }
    };
    let get_u64_c = |b: &mut SpvBuilder,
                     map: &mut HashMap<u64, u32>,
                     u32_map: &mut HashMap<u32, u32>,
                     bits: u64|
     -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let lo = get_u32_c(b, u32_map, bits as u32);
            let hi = get_u32_c(b, u32_map, (bits >> 32) as u32);
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT_COMPOSITE,
                &[ty_v2u32, id, lo, hi],
            );
            map.insert(bits, id);
            id
        }
    };
    let get_bool_c = |b: &mut SpvBuilder, true_slot: &mut Option<u32>, val: bool| -> u32 {
        if val {
            if let Some(id) = *true_slot {
                id
            } else {
                let id = b.alloc();
                SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_TRUE, &[ty_bool, id]);
                *true_slot = Some(id);
                id
            }
        } else {
            c_bool_false
        }
    };
    let get_null_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, ty: u32| -> u32 {
        if let Some(&id) = map.get(&ty) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_NULL, &[ty, id]);
            map.insert(ty, id);
            id
        }
    };

    match init_c {
        None | Some(LlvmConst::Null(_)) | Some(LlvmConst::Undef(_)) => {
            return Ok(get_null_c(b, null_consts, spv_ty));
        }
        Some(_) => {}
    }
    let init_val = init_c.expect("checked above");
    match module.types.get(ty_id) {
        Some(LlvmType::Array(elem_ty, count)) => {
            if *count == 0 {
                return Err(ShaderBridgeError::Malformed("empty global array"));
            }
            let expected = *count as usize;
            let actual_len = match init_val {
                LlvmConst::Data(raw) => raw.len(),
                LlvmConst::Aggregate(elem_ids) => elem_ids.len(),
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported global array initializer",
                    ));
                }
            };
            if actual_len != expected {
                return Err(ShaderBridgeError::Malformed(
                    "global array initializer length mismatch",
                ));
            }
            let mut comp = Vec::with_capacity(actual_len + 2);
            let comp_id = b.alloc();
            comp.push(spv_ty);
            comp.push(comp_id);
            match init_val {
                LlvmConst::Data(raw) => {
                    let elem_llvm_ty = module.types.get(*elem_ty);
                    for &w in raw {
                        let cid = match elem_llvm_ty {
                            Some(LlvmType::Float) => get_f32_c(b, f32_consts, w as u32),
                            Some(LlvmType::Half) => {
                                get_f32_c(b, f32_consts, f16_bits_to_f32_bits(w as u16))
                            }
                            Some(LlvmType::Integer(1)) => get_bool_c(b, c_bool_true, (w & 1) != 0),
                            Some(LlvmType::Integer(8)) => {
                                get_i32_c(b, i32_consts, (w as u8 as i8) as i32)
                            }
                            Some(LlvmType::Integer(16)) => {
                                get_i32_c(b, i32_consts, (w as u16 as i16) as i32)
                            }
                            Some(LlvmType::Integer(32)) => get_i32_c(b, i32_consts, w as i32),
                            Some(LlvmType::Integer(64)) => get_u64_c(b, u64_consts, u32_consts, w),
                            _ => {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "unsupported global array initializer",
                                ));
                            }
                        };
                        comp.push(cid);
                    }
                }
                LlvmConst::Aggregate(elem_ids) => {
                    for &eid in elem_ids {
                        let ec = module.global_consts.get(&eid).ok_or(
                            ShaderBridgeError::UnsupportedDxil(
                                "missing global initializer constant",
                            ),
                        )?;
                        let cid = build_private_global_init_const(
                            module,
                            b,
                            *elem_ty,
                            &level_spv_tys[1..],
                            Some(ec),
                            ty_bool,
                            ty_u32,
                            ty_i32,
                            ty_f32,
                            ty_v2u32,
                            u32_consts,
                            i32_consts,
                            f32_consts,
                            u64_consts,
                            c_bool_true,
                            c_bool_false,
                            null_consts,
                        )?;
                        comp.push(cid);
                    }
                }
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported global array initializer",
                    ));
                }
            }
            SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT_COMPOSITE, &comp);
            Ok(comp_id)
        }
        Some(LlvmType::Float | LlvmType::Half) => match init_val {
            LlvmConst::Float(bits) => Ok(get_f32_c(b, f32_consts, *bits)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "non-float element in global array initializer",
            )),
        },
        Some(LlvmType::Integer(1)) => match init_val {
            LlvmConst::Int(_, v) => Ok(get_bool_c(b, c_bool_true, (*v & 1) != 0)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global array initializer",
            )),
        },
        Some(LlvmType::Integer(8 | 16 | 32)) => match init_val {
            LlvmConst::Int(_, v) => Ok(get_i32_c(b, i32_consts, *v as i32)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global array initializer",
            )),
        },
        Some(LlvmType::Integer(64)) => match init_val {
            LlvmConst::Int(_, v) => Ok(get_u64_c(b, u64_consts, u32_consts, *v as u64)),
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global array initializer",
            )),
        },
        _ => Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported global array initializer",
        )),
    }
}

/// Parsed DXIL module ready for SPIR-V emission.
#[derive(Clone, Debug)]
pub struct DxilModule {
    /// Program header.
    pub header: DxilProgramHeader,
    /// Threadgroup size `[x, y, z]` for compute shaders.
    pub thread_group: [u32; 3],
    /// Optional required wave (subgroup) size from `dx.entryPoints` (`WaveSize` metadata).
    pub wave_size: Option<u32>,
    /// Decoded resource bindings (`dx.resources`).
    pub resources: Vec<DxilResourceBinding>,
    pub(crate) types: Vec<LlvmType>,
    pub(crate) global_consts: HashMap<usize, LlvmConst>,
    pub(super) global_vars: HashMap<usize, usize>,
    pub(crate) global_var_metas: HashMap<usize, GlobalVarMeta>,
    pub(super) aliases: HashMap<usize, usize>,
    pub(super) value_names: HashMap<usize, String>,
    pub(super) global_value_count: usize,
    pub(crate) functions: Vec<LlvmFunction>,
    pub(super) function_by_val: HashMap<usize, usize>,
    pub(super) entry_val: Option<usize>,
}

impl DxilModule {
    pub(crate) fn function_index(&self, val_id: usize) -> Option<usize> {
        self.function_by_val.get(&val_id).copied()
    }

    pub(super) fn function_by_val(&self, val_id: usize) -> Option<&LlvmFunction> {
        self.function_index(val_id)
            .and_then(|idx| self.functions.get(idx))
    }

    pub(crate) fn function_name(&self, val_id: usize) -> Option<&str> {
        self.function_by_val(val_id).and_then(|f| f.name.as_deref())
    }

    pub(super) fn entry_function(&self) -> Option<&LlvmFunction> {
        self.entry_val.and_then(|v| self.function_by_val(v))
    }

    /// Return `true` when `ptr` resolves (directly or through up to 16 `Gep` / `CeGep` hops) to a
    /// `groupshared` (`addrspace == 3`) global variable.
    pub(crate) fn is_tgsm_ptr(&self, func: &LlvmFunction, mut cur: usize) -> bool {
        for _ in 0..16 {
            if self
                .global_var_metas
                .get(&cur)
                .is_some_and(|m| m.addrspace == 3)
            {
                return true;
            }
            if let Some(LlvmConst::CeGep { ptr: base, .. }) = func
                .consts
                .get(&cur)
                .or_else(|| self.global_consts.get(&cur))
            {
                cur = *base;
                continue;
            }
            if let Some(base) = func.all_insts().find_map(|i| match i {
                LlvmInst::Gep { res_id, ptr, .. } if *res_id == cur => Some(*ptr),
                _ => None,
            }) {
                cur = base;
                continue;
            }
            return false;
        }
        false
    }
}

pub(super) fn ensure_ptr_type(types: &mut Vec<LlvmType>, pointee: usize) -> usize {
    if let Some(idx) = types
        .iter()
        .position(|t| matches!(t, LlvmType::Pointer(inner) if *inner == pointee))
    {
        idx
    } else {
        let idx = types.len();
        types.push(LlvmType::Pointer(pointee));
        idx
    }
}
