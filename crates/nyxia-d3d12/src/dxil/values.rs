use std::collections::HashMap;

use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::consts::*;
use super::inline::{MAX_AGGREGATE_DEPTH, MAX_AGGREGATE_LEAVES, types_compatible};
use super::ir::*;

#[derive(Clone, Copy)]
pub(super) enum BufferSource {
    RootDescriptor { member_idx: usize },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

#[derive(Clone, Copy)]
pub(super) enum CbvSource {
    Buffer(BufferSource),
    Constants {
        base_member_idx: usize,
        dword_count: u32,
    },
}

#[derive(Clone, Copy)]
pub(super) enum SamplerSource {
    StaticSampler { member_idx: usize, byte_offset: u32 },
    TableSlot { member_idx: usize, byte_offset: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SpirvScalarTy {
    Void,
    Bool,
    I32,
    U32,
    F32,
    U64,
}

#[derive(Clone, Debug)]
pub(crate) enum DxilAggElem {
    Scalar(u32, SpirvScalarTy),
    Aggregate(Vec<DxilAggElem>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DxilPtrKind {
    Function,
    Private,
    Workgroup,
}

impl DxilPtrKind {
    pub(super) const fn storage_class(self) -> u32 {
        match self {
            Self::Function => SC_FUNCTION,
            Self::Private => SC_PRIVATE,
            Self::Workgroup => SC_WORKGROUP,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum DxilVal {
    Scalar(u32, SpirvScalarTy),
    Aggregate(Vec<DxilAggElem>),
    Ptr {
        spv_ptr_id: u32,
        backing_scalar_ty: SpirvScalarTy,
        view_scalar_ty: SpirvScalarTy,
        is_array_root: bool,
        array_len: Option<u32>,
        kind: DxilPtrKind,
        is_readonly: bool,
    },
    Handle {
        class: u8,
        register: u32,
        space: u32,
        stride: u32,
        kind: u32,
        coherent: bool,
    },
    HeapHandle {
        index_id: u32,
        is_sampler: bool,
        class: u8,
        stride: u32,
        kind: u32,
        coherent: bool,
    },
}

impl DxilVal {
    /// Memory operand for loads and stores through this handle.
    pub(crate) fn mem_access(&self) -> u32 {
        match self {
            Self::Handle { coherent: true, .. } | Self::HeapHandle { coherent: true, .. } => {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_VOLATILE
            }
            _ => MEM_ACCESS_ALIGNED,
        }
    }

    pub(crate) fn scalar_aggregate(fields: Vec<(u32, SpirvScalarTy)>) -> Self {
        Self::Aggregate(
            fields
                .into_iter()
                .map(|(id, ty)| DxilAggElem::Scalar(id, ty))
                .collect(),
        )
    }
}

pub(super) fn agg_elem_shape_compatible(existing: &DxilAggElem, incoming: &DxilAggElem) -> bool {
    match (existing, incoming) {
        (DxilAggElem::Scalar(_, a), DxilAggElem::Scalar(_, b)) => {
            a == b
                || matches!(
                    (a, b),
                    (SpirvScalarTy::I32, SpirvScalarTy::U32)
                        | (SpirvScalarTy::U32, SpirvScalarTy::I32)
                )
        }
        (DxilAggElem::Aggregate(ea), DxilAggElem::Aggregate(eb)) => {
            ea.len() == eb.len()
                && ea
                    .iter()
                    .zip(eb.iter())
                    .all(|(x, y)| agg_elem_shape_compatible(x, y))
        }
        _ => false,
    }
}

pub(crate) fn reject_u64_dxop(s: SpirvScalarTy) -> Result<(), ShaderBridgeError> {
    if s == SpirvScalarTy::U64 {
        Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported 64-bit integer dx.op operand in DXIL",
        ))
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_dxil_val(
    module: &DxilModule,
    func: &LlvmFunction,
    vid: usize,
    vals: &mut HashMap<usize, DxilVal>,
    b: &mut SpvBuilder,
    op_types: &crate::dxil_ops::DxilOpTypes,
    u32_consts: &mut HashMap<u32, u32>,
    i32_consts: &mut HashMap<i32, u32>,
    f32_consts: &mut HashMap<u32, u32>,
    u64_consts: &mut HashMap<u64, u32>,
) -> Result<DxilVal, ShaderBridgeError> {
    if let Some(v) = vals.get(&vid) {
        return Ok(v.clone());
    }
    let get_u32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, val: u32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[op_types.ty_u32, id, val],
            );
            map.insert(val, id);
            id
        }
    };
    let get_i32_c = |b: &mut SpvBuilder, map: &mut HashMap<i32, u32>, val: i32| -> u32 {
        if let Some(&id) = map.get(&val) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[op_types.ty_i32, id, val as u32],
            );
            map.insert(val, id);
            id
        }
    };
    let get_f32_c = |b: &mut SpvBuilder, map: &mut HashMap<u32, u32>, bits: u32| -> u32 {
        if let Some(&id) = map.get(&bits) {
            id
        } else {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_CONSTANT,
                &[op_types.ty_f32, id, bits],
            );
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
                &[op_types.ty_v2u32, id, lo, hi],
            );
            map.insert(bits, id);
            id
        }
    };
    if let Some(c) = func
        .consts
        .get(&vid)
        .or_else(|| module.global_consts.get(&vid))
    {
        let dv = match c {
            LlvmConst::Int(ty, v) => match module.types.get(*ty) {
                Some(LlvmType::Integer(1)) => {
                    let id = if *v != 0 {
                        let tid = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, 41, &[op_types.ty_bool, tid]);
                        tid
                    } else {
                        op_types.c_bool_false
                    };
                    DxilVal::Scalar(id, SpirvScalarTy::Bool)
                }
                Some(LlvmType::Integer(64)) => {
                    let id = get_u64_c(b, u64_consts, u32_consts, *v as u64);
                    DxilVal::Scalar(id, SpirvScalarTy::U64)
                }
                _ => {
                    let id = get_i32_c(b, i32_consts, *v as i32);
                    DxilVal::Scalar(id, SpirvScalarTy::I32)
                }
            },
            LlvmConst::Float(bits) => {
                let id = get_f32_c(b, f32_consts, *bits);
                DxilVal::Scalar(id, SpirvScalarTy::F32)
            }
            LlvmConst::Null(ty) | LlvmConst::Undef(ty) => match module.types.get(*ty) {
                Some(LlvmType::Struct(_) | LlvmType::Array(_, _)) => {
                    let mut leaves = 0usize;
                    let elem = materialize_zero_or_undef(
                        &module.types,
                        *ty,
                        0,
                        &mut leaves,
                        op_types.c_f32_0,
                        op_types.c_bool_false,
                        op_types.c_u32_0,
                        op_types.c_v2u32_0,
                    )?;
                    match elem {
                        DxilAggElem::Aggregate(elems) => DxilVal::Aggregate(elems),
                        DxilAggElem::Scalar(id, s) => DxilVal::Scalar(id, s),
                    }
                }
                Some(LlvmType::Integer(64)) => {
                    DxilVal::Scalar(op_types.c_v2u32_0, SpirvScalarTy::U64)
                }
                _ => match module.types.get(*ty) {
                    Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => {
                        DxilVal::Scalar(op_types.c_f32_0, SpirvScalarTy::F32)
                    }
                    Some(LlvmType::Integer(1)) => {
                        DxilVal::Scalar(op_types.c_bool_false, SpirvScalarTy::Bool)
                    }
                    _ => DxilVal::Scalar(get_u32_c(b, u32_consts, 0), SpirvScalarTy::U32),
                },
            },
            LlvmConst::Aggregate(_) => {
                let Some(&val_ty) = func.val_types.get(vid) else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "aggregate constant in DXIL",
                    ));
                };
                if !matches!(
                    module.types.get(val_ty),
                    Some(LlvmType::Struct(_) | LlvmType::Array(_, _))
                ) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "aggregate constant in DXIL",
                    ));
                }
                let mut leaves = 0usize;
                let elem = materialize_const_elem(
                    module,
                    func,
                    vid,
                    val_ty,
                    0,
                    &mut leaves,
                    b,
                    op_types.ty_bool,
                    op_types.ty_u32,
                    op_types.ty_i32,
                    op_types.ty_f32,
                    op_types.ty_v2u32,
                    op_types.c_f32_0,
                    op_types.c_bool_false,
                    op_types.c_u32_0,
                    op_types.c_v2u32_0,
                    u32_consts,
                    i32_consts,
                    f32_consts,
                    u64_consts,
                )?;
                match elem {
                    DxilAggElem::Aggregate(elems) => DxilVal::Aggregate(elems),
                    DxilAggElem::Scalar(id, s) => DxilVal::Scalar(id, s),
                }
            }
            LlvmConst::Data(_) | LlvmConst::CeGep { .. } => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "aggregate constant in DXIL",
                ));
            }
        };
        vals.insert(vid, dv.clone());
        return Ok(dv);
    }
    Err(ShaderBridgeError::Malformed("unresolved DXIL SSA value"))
}

#[allow(clippy::too_many_arguments)]
fn materialize_zero_or_undef(
    types: &[LlvmType],
    ty_id: usize,
    depth: usize,
    leaves: &mut usize,
    c_f32_0: u32,
    c_bool_false: u32,
    c_u32_0: u32,
    c_v2u32_0: u32,
) -> Result<DxilAggElem, ShaderBridgeError> {
    if depth > MAX_AGGREGATE_DEPTH {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate nesting depth exceeded in DXIL",
        ));
    }
    match types.get(ty_id) {
        Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_f32_0, SpirvScalarTy::F32))
        }
        Some(LlvmType::Integer(1)) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_bool_false, SpirvScalarTy::Bool))
        }
        Some(LlvmType::Integer(64)) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_v2u32_0, SpirvScalarTy::U64))
        }
        Some(LlvmType::Integer(_)) => {
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Scalar(c_u32_0, SpirvScalarTy::U32))
        }
        Some(LlvmType::Struct(fields)) => {
            let mut out = Vec::with_capacity(fields.len());
            for &ft in fields {
                out.push(materialize_zero_or_undef(
                    types,
                    ft,
                    depth + 1,
                    leaves,
                    c_f32_0,
                    c_bool_false,
                    c_u32_0,
                    c_v2u32_0,
                )?);
            }
            Ok(DxilAggElem::Aggregate(out))
        }
        Some(LlvmType::Array(elem_ty, count)) => {
            if *count > MAX_AGGREGATE_LEAVES as u64 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            if *count == 0 {
                return Ok(DxilAggElem::Aggregate(Vec::new()));
            }
            let mut elem_leaves = 0usize;
            let elem = materialize_zero_or_undef(
                types,
                *elem_ty,
                depth + 1,
                &mut elem_leaves,
                c_f32_0,
                c_bool_false,
                c_u32_0,
                c_v2u32_0,
            )?;
            let total_add = (*count as usize).checked_mul(elem_leaves).ok_or(
                ShaderBridgeError::UnsupportedDxil("unsupported aggregate constant in DXIL"),
            )?;
            *leaves = leaves
                .checked_add(total_add)
                .ok_or(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ))?;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            Ok(DxilAggElem::Aggregate(vec![elem; *count as usize]))
        }
        _ => Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported aggregate element type in DXIL",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_const_elem(
    module: &DxilModule,
    func: &LlvmFunction,
    vid: usize,
    expected_ty: usize,
    depth: usize,
    leaves: &mut usize,
    b: &mut SpvBuilder,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2u32: u32,
    c_f32_0: u32,
    c_bool_false: u32,
    c_u32_0: u32,
    c_v2u32_0: u32,
    u32_consts: &mut HashMap<u32, u32>,
    i32_consts: &mut HashMap<i32, u32>,
    f32_consts: &mut HashMap<u32, u32>,
    u64_consts: &mut HashMap<u64, u32>,
) -> Result<DxilAggElem, ShaderBridgeError> {
    if depth > MAX_AGGREGATE_DEPTH {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate nesting depth exceeded in DXIL",
        ));
    }
    let Some(c) = func
        .consts
        .get(&vid)
        .or_else(|| module.global_consts.get(&vid))
    else {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate constant in DXIL",
        ));
    };
    match c {
        LlvmConst::Null(ty) | LlvmConst::Undef(ty) => {
            if !types_compatible(module, *ty, expected_ty) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            materialize_zero_or_undef(
                &module.types,
                expected_ty,
                depth,
                leaves,
                c_f32_0,
                c_bool_false,
                c_u32_0,
                c_v2u32_0,
            )
        }
        LlvmConst::Int(ty, v) => {
            if !types_compatible(module, *ty, expected_ty) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            match module.types.get(*ty) {
                Some(LlvmType::Integer(1)) => {
                    let id = if *v != 0 {
                        let tid = b.alloc();
                        SpvBuilder::emit(&mut b.types_consts, 41, &[ty_bool, tid]);
                        tid
                    } else {
                        c_bool_false
                    };
                    Ok(DxilAggElem::Scalar(id, SpirvScalarTy::Bool))
                }
                Some(LlvmType::Integer(64)) => {
                    let bits = *v as u64;
                    let id = if let Some(&existing) = u64_consts.get(&bits) {
                        existing
                    } else {
                        let lo = *u32_consts.entry(bits as u32).or_insert_with(|| {
                            let cid = b.alloc();
                            SpvBuilder::emit(
                                &mut b.types_consts,
                                OP_CONSTANT,
                                &[ty_u32, cid, bits as u32],
                            );
                            cid
                        });
                        let hi_val = (bits >> 32) as u32;
                        let hi = *u32_consts.entry(hi_val).or_insert_with(|| {
                            let cid = b.alloc();
                            SpvBuilder::emit(
                                &mut b.types_consts,
                                OP_CONSTANT,
                                &[ty_u32, cid, hi_val],
                            );
                            cid
                        });
                        let cid = b.alloc();
                        SpvBuilder::emit(
                            &mut b.types_consts,
                            OP_CONSTANT_COMPOSITE,
                            &[ty_v2u32, cid, lo, hi],
                        );
                        u64_consts.insert(bits, cid);
                        cid
                    };
                    Ok(DxilAggElem::Scalar(id, SpirvScalarTy::U64))
                }
                Some(LlvmType::Integer(_)) => {
                    let iv = *v as i32;
                    let id = *i32_consts.entry(iv).or_insert_with(|| {
                        let cid = b.alloc();
                        SpvBuilder::emit(
                            &mut b.types_consts,
                            OP_CONSTANT,
                            &[ty_i32, cid, iv as u32],
                        );
                        cid
                    });
                    Ok(DxilAggElem::Scalar(id, SpirvScalarTy::I32))
                }
                _ => Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate element type in DXIL",
                )),
            }
        }
        LlvmConst::Float(bits) => {
            if !matches!(
                module.types.get(expected_ty),
                Some(LlvmType::Float | LlvmType::Half | LlvmType::Double)
            ) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            *leaves += 1;
            if *leaves > MAX_AGGREGATE_LEAVES {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate constant in DXIL",
                ));
            }
            let id = *f32_consts.entry(*bits).or_insert_with(|| {
                let cid = b.alloc();
                SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[ty_f32, cid, *bits]);
                cid
            });
            Ok(DxilAggElem::Scalar(id, SpirvScalarTy::F32))
        }
        LlvmConst::Aggregate(elems) => match module.types.get(expected_ty) {
            Some(LlvmType::Struct(fields)) => {
                if fields.len() != elems.len() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported aggregate constant in DXIL",
                    ));
                }
                let mut out = Vec::with_capacity(elems.len());
                for (&elem_vid, &ft) in elems.iter().zip(fields.iter()) {
                    out.push(materialize_const_elem(
                        module,
                        func,
                        elem_vid,
                        ft,
                        depth + 1,
                        leaves,
                        b,
                        ty_bool,
                        ty_u32,
                        ty_i32,
                        ty_f32,
                        ty_v2u32,
                        c_f32_0,
                        c_bool_false,
                        c_u32_0,
                        c_v2u32_0,
                        u32_consts,
                        i32_consts,
                        f32_consts,
                        u64_consts,
                    )?);
                }
                Ok(DxilAggElem::Aggregate(out))
            }
            Some(LlvmType::Array(elem_ty, count)) => {
                if *count > MAX_AGGREGATE_LEAVES as u64 || (*count as usize) != elems.len() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported aggregate constant in DXIL",
                    ));
                }
                let mut out = Vec::with_capacity(elems.len());
                for &elem_vid in elems {
                    out.push(materialize_const_elem(
                        module,
                        func,
                        elem_vid,
                        *elem_ty,
                        depth + 1,
                        leaves,
                        b,
                        ty_bool,
                        ty_u32,
                        ty_i32,
                        ty_f32,
                        ty_v2u32,
                        c_f32_0,
                        c_bool_false,
                        c_u32_0,
                        c_v2u32_0,
                        u32_consts,
                        i32_consts,
                        f32_consts,
                        u64_consts,
                    )?);
                }
                Ok(DxilAggElem::Aggregate(out))
            }
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "aggregate constant in DXIL",
            )),
        },
        LlvmConst::Data(_) | LlvmConst::CeGep { .. } => Err(ShaderBridgeError::UnsupportedDxil(
            "aggregate constant in DXIL",
        )),
    }
}
