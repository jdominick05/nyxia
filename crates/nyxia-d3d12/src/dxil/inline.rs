use std::collections::HashMap;

use crate::shader::ShaderBridgeError;

use super::ir::*;

// ---------------------------------------------------------------------------
// Clean-room DXIL internal call classification, validation, and IR inlining
// ---------------------------------------------------------------------------

/// Static expansion budget for LLVM-IR helper inlining. Bounds code growth from
/// repeated/nested call sites on untrusted modules.
pub(super) const MAX_INLINED_INSTRUCTIONS: usize = 1_000_000;
pub(super) const MAX_INLINED_BLOCKS: usize = 1_000_000;

pub(super) fn inline_budget_check(
    total_insts: usize,
    added_insts: usize,
    current_blocks: usize,
    added_blocks: usize,
) -> Result<(), ShaderBridgeError> {
    if total_insts.saturating_add(added_insts) > MAX_INLINED_INSTRUCTIONS
        || current_blocks.saturating_add(added_blocks) > MAX_INLINED_BLOCKS
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "DXIL inlining expansion limit exceeded",
        ));
    }
    Ok(())
}

pub(super) const MAX_AGGREGATE_DEPTH: usize = 64;
pub(super) const MAX_AGGREGATE_LEAVES: usize = 256;
const CONSOLE_GLOBAL_STORE_DWORD: &str = "xbox.global_store_dword_with_cache";
const CONSOLE_GLOBAL_STORE_DWORDX4: &str = "xbox.global_store_dwordx4_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORD: &str = "xbox.global_load_dword_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX2: &str = "xbox.global_load_dwordx2_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX3: &str = "xbox.global_load_dwordx3_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX4: &str = "xbox.global_load_dwordx4_with_cache";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConsoleGlobalStoreKind {
    Dword,
    DwordX4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConsoleGlobalLoadKind {
    Dword,
    DwordX2,
    DwordX3,
    DwordX4,
}

impl ConsoleGlobalLoadKind {
    pub(super) const fn dword_count(self) -> usize {
        match self {
            Self::Dword => 1,
            Self::DwordX2 => 2,
            Self::DwordX3 => 3,
            Self::DwordX4 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CalleeClass {
    Intrinsic,
    LlvmIntrinsic(crate::dxil_ops::LlvmIntrinsicKind),
    ConsoleGlobalStore(ConsoleGlobalStoreKind),
    ConsoleGlobalLoad(ConsoleGlobalLoadKind),
    ConsoleAlu(crate::dxil_console_alu::ConsoleAluKind),
    ConsoleMem(crate::dxil_console_mem::ConsoleMemIntrinsic),
    Helper(usize),
}

pub(super) fn f16_bits_to_f32_bits(h: u16) -> u32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

pub(super) fn console_global_store_kind(name: &str) -> Option<ConsoleGlobalStoreKind> {
    match name {
        CONSOLE_GLOBAL_STORE_DWORD => Some(ConsoleGlobalStoreKind::Dword),
        CONSOLE_GLOBAL_STORE_DWORDX4 => Some(ConsoleGlobalStoreKind::DwordX4),
        _ => None,
    }
}

pub(super) fn console_global_load_kind(name: &str) -> Option<ConsoleGlobalLoadKind> {
    match name {
        CONSOLE_GLOBAL_LOAD_DWORD => Some(ConsoleGlobalLoadKind::Dword),
        CONSOLE_GLOBAL_LOAD_DWORDX2 => Some(ConsoleGlobalLoadKind::DwordX2),
        CONSOLE_GLOBAL_LOAD_DWORDX3 => Some(ConsoleGlobalLoadKind::DwordX3),
        CONSOLE_GLOBAL_LOAD_DWORDX4 => Some(ConsoleGlobalLoadKind::DwordX4),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn parse_value_type_pair(
    ops: &[u64],
    slot: &mut usize,
    next_val: usize,
    val_types: &[usize],
    types: &[LlvmType],
    trunc_err: &'static str,
    bad_ty_err: &'static str,
    bad_val_err: &'static str,
) -> Result<(usize, usize), ShaderBridgeError> {
    let enc = *ops
        .get(*slot)
        .ok_or(ShaderBridgeError::Malformed(trunc_err))?;
    *slot += 1;
    let enc_u32 = u32::try_from(enc).map_err(|_| ShaderBridgeError::Malformed(bad_val_err))?;
    let next_u32 =
        u32::try_from(next_val).map_err(|_| ShaderBridgeError::Malformed(bad_val_err))?;
    if enc == 0 || enc > next_val as u64 {
        // Forward reference in LLVM 3.7 relative encoding: explicit type word follows immediately.
        let ty_raw = *ops
            .get(*slot)
            .ok_or(ShaderBridgeError::Malformed(trunc_err))?;
        *slot += 1;
        let ty = usize::try_from(ty_raw).map_err(|_| ShaderBridgeError::Malformed(bad_ty_err))?;
        if types.get(ty).is_none() {
            return Err(ShaderBridgeError::Malformed(bad_ty_err));
        }
        let val = next_u32.wrapping_sub(enc_u32) as usize;
        Ok((val, ty))
    } else {
        let val = next_val - enc as usize;
        let ty = val_types
            .get(val)
            .copied()
            .ok_or(ShaderBridgeError::Malformed(bad_val_err))?;
        if types.get(ty).is_none() {
            return Err(ShaderBridgeError::Malformed(bad_ty_err));
        }
        Ok((val, ty))
    }
}

pub(super) fn resolve_aggregate_index_path(
    types: &[LlvmType],
    root_ty: usize,
    indices: &[usize],
    is_insert: bool,
) -> Result<usize, ShaderBridgeError> {
    let bad_agg = if is_insert {
        "invalid DXIL INSERTVAL aggregate type"
    } else {
        "invalid DXIL EXTRACTVAL aggregate type"
    };
    let vec_agg = if is_insert {
        "unsupported INSERTVAL aggregate type in DXIL"
    } else {
        "unsupported EXTRACTVAL aggregate type in DXIL"
    };
    let oob = if is_insert {
        "DXIL INSERTVAL index out of range"
    } else {
        "DXIL EXTRACTVAL index out of range"
    };
    match types.get(root_ty) {
        Some(LlvmType::Struct(_) | LlvmType::Array(_, _)) => {}
        Some(LlvmType::Vector(_)) => return Err(ShaderBridgeError::UnsupportedDxil(vec_agg)),
        _ => return Err(ShaderBridgeError::Malformed(bad_agg)),
    }
    let mut cur = root_ty;
    for &idx in indices {
        match types.get(cur) {
            Some(LlvmType::Struct(fields)) => {
                cur = *fields.get(idx).ok_or(ShaderBridgeError::Malformed(oob))?;
            }
            Some(LlvmType::Array(elem_ty, count)) => {
                if (idx as u64) >= *count {
                    return Err(ShaderBridgeError::Malformed(oob));
                }
                cur = *elem_ty;
            }
            Some(LlvmType::Vector(_)) => {
                return Err(ShaderBridgeError::UnsupportedDxil(vec_agg));
            }
            _ => return Err(ShaderBridgeError::Malformed(oob)),
        }
    }
    Ok(cur)
}

pub(crate) fn llvm_function_type(
    module: &DxilModule,
    ty_id: usize,
) -> Result<(usize, Vec<usize>, bool), ShaderBridgeError> {
    match module.types.get(ty_id) {
        Some(LlvmType::Function {
            ret,
            params,
            vararg,
        }) => Ok((*ret, params.clone(), *vararg)),
        _ => Err(ShaderBridgeError::Malformed(
            "DXIL function type is invalid",
        )),
    }
}

pub(crate) fn types_compatible(module: &DxilModule, a: usize, b: usize) -> bool {
    types_compatible_in(&module.types, a, b)
}

pub(super) fn types_compatible_in(types: &[LlvmType], a: usize, b: usize) -> bool {
    let mut stack = vec![(a, b)];
    let mut visited: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    while let Some((x, y)) = stack.pop() {
        let (Some(tx), Some(ty)) = (types.get(x), types.get(y)) else {
            return false;
        };
        if x == y {
            continue;
        }
        if !visited.insert((x, y)) {
            continue;
        }
        if visited.len() > 1_000_000 {
            return false;
        }
        match (tx, ty) {
            (LlvmType::Void, LlvmType::Void)
            | (LlvmType::Half, LlvmType::Half)
            | (LlvmType::Float, LlvmType::Float)
            | (LlvmType::Double, LlvmType::Double)
            | (LlvmType::Label, LlvmType::Label)
            | (LlvmType::Opaque, LlvmType::Opaque)
            | (LlvmType::Metadata, LlvmType::Metadata) => {}
            (LlvmType::Integer(ax), LlvmType::Integer(ay)) if ax == ay => {}
            (LlvmType::Pointer(ax), LlvmType::Pointer(ay)) => stack.push((*ax, *ay)),
            (LlvmType::Array(ax, an), LlvmType::Array(ay, bn)) if an == bn => {
                stack.push((*ax, *ay));
            }
            (LlvmType::Vector(ax), LlvmType::Vector(ay)) => stack.push((*ax, *ay)),
            (LlvmType::Struct(fa), LlvmType::Struct(fb)) if fa.len() == fb.len() => {
                for (&ax, &ay) in fa.iter().zip(fb.iter()) {
                    stack.push((ax, ay));
                }
            }
            (
                LlvmType::Function {
                    ret: ra,
                    params: pa,
                    vararg: va,
                },
                LlvmType::Function {
                    ret: rb,
                    params: pb,
                    vararg: vb,
                },
            ) if va == vb && pa.len() == pb.len() => {
                stack.push((*ra, *rb));
                for (&ax, &ay) in pa.iter().zip(pb.iter()) {
                    stack.push((ax, ay));
                }
            }
            _ => return false,
        }
    }
    true
}

fn pointer_targets_function(module: &DxilModule, ty_id: usize) -> Result<bool, ShaderBridgeError> {
    let mut cur = ty_id;
    for _ in 0..64 {
        match module.types.get(cur) {
            Some(LlvmType::Function { .. }) => return Ok(true),
            Some(LlvmType::Pointer(inner)) => cur = *inner,
            Some(_) => return Ok(false),
            None => {
                return Err(ShaderBridgeError::Malformed(
                    "missing DXIL type in callable signature",
                ));
            }
        }
    }
    Ok(true)
}

fn callable_type_supported(
    module: &DxilModule,
    ty_id: usize,
    is_return: bool,
) -> Result<bool, ShaderBridgeError> {
    let mut stack = vec![(ty_id, 0u32)];
    while let Some((id, depth)) = stack.pop() {
        if depth > 64 {
            return Ok(false);
        }
        let Some(ty) = module.types.get(id) else {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        };
        match ty {
            LlvmType::Void => {
                if !is_return || id != ty_id {
                    return Ok(false);
                }
            }
            LlvmType::Float
            | LlvmType::Half
            | LlvmType::Double
            | LlvmType::Integer(_)
            | LlvmType::Opaque => {}
            LlvmType::Pointer(_) => {
                if pointer_targets_function(module, id)? {
                    return Ok(false);
                }
            }
            LlvmType::Struct(fields) => {
                for &field in fields {
                    stack.push((field, depth + 1));
                }
            }
            LlvmType::Vector(_)
            | LlvmType::Array(_, _)
            | LlvmType::Label
            | LlvmType::Metadata
            | LlvmType::Function { .. } => return Ok(false),
        }
    }
    Ok(true)
}

pub(super) fn classify_callee(
    module: &DxilModule,
    caller: &LlvmFunction,
    callee: usize,
) -> Result<CalleeClass, ShaderBridgeError> {
    if module.aliases.contains_key(&callee) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "aliased function call in DXIL",
        ));
    }
    if let Some(idx) = module.function_index(callee) {
        let f = &module.functions[idx];
        let name = f.name.as_deref().unwrap_or("");
        if name.starts_with("dx.op.") {
            if f.is_proto {
                return Ok(CalleeClass::Intrinsic);
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined dx.op intrinsic in DXIL",
            ));
        }
        if let Some(kind) = console_global_store_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleGlobalStore(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = console_global_load_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleGlobalLoad(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = crate::dxil_console_alu::console_alu_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleAlu(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = crate::dxil_console_mem::console_mem_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::ConsoleMem(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined console intrinsic in DXIL",
            ));
        }
        if let Some(kind) = crate::dxil_ops::llvm_intrinsic_kind(name) {
            if f.is_proto && f.blocks.is_empty() {
                return Ok(CalleeClass::LlvmIntrinsic(kind));
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "defined LLVM intrinsic in DXIL",
            ));
        }
        if f.is_proto || f.blocks.is_empty() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "call to function without a body in DXIL",
            ));
        }
        return Ok(CalleeClass::Helper(idx));
    }
    if callee < module.global_value_count {
        if module.global_consts.contains_key(&callee)
            || module.global_vars.contains_key(&callee)
            || module.global_var_metas.contains_key(&callee)
            || module.value_names.contains_key(&callee)
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "indirect or non-function call in DXIL",
            ));
        }
        return Err(ShaderBridgeError::Malformed("unresolved DXIL callee"));
    }
    if caller.val_types.get(callee).is_some() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "indirect or non-function call in DXIL",
        ));
    }
    Err(ShaderBridgeError::Malformed(
        "callee value is not a function",
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_console_global_store_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: ConsoleGlobalStoreKind,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (ret, params, vararg) = llvm_function_type(module, callee_fn.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, ret)
            || fparams.len() != params.len()
            || fparams
                .iter()
                .zip(params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    if !matches!(module.types.get(ret), Some(LlvmType::Void))
        || res_id != usize::MAX
        || !matches!(module.types.get(call_ty), Some(LlvmType::Void))
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    if params.len() != 5 || args.len() != 5 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    let is_i32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(32)));
    let is_i64 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(64)));
    let data_ok = match kind {
        ConsoleGlobalStoreKind::Dword => is_i32(params[2]),
        ConsoleGlobalStoreKind::DwordX4 => matches!(
            module.types.get(params[2]),
            Some(LlvmType::Struct(fields))
                if fields.len() == 4 && fields.iter().all(|&ft| is_i32(ft))
        ),
    };
    if !is_i32(params[0])
        || !is_i64(params[1])
        || !data_ok
        || !is_i32(params[3])
        || !is_i32(params[4])
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    for (&arg, &param) in args.iter().zip(params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if !types_compatible(module, arg_ty, param) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_console_global_load_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: ConsoleGlobalLoadKind,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (ret, params, vararg) = llvm_function_type(module, callee_fn.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, ret)
            || fparams.len() != params.len()
            || fparams
                .iter()
                .zip(params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    if res_id == usize::MAX {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    let is_i32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(32)));
    let is_i64 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Integer(64)));
    let ret_matches = |tid: usize| match kind {
        ConsoleGlobalLoadKind::Dword => is_i32(tid),
        ConsoleGlobalLoadKind::DwordX2
        | ConsoleGlobalLoadKind::DwordX3
        | ConsoleGlobalLoadKind::DwordX4 => matches!(
            module.types.get(tid),
            Some(LlvmType::Struct(fields))
                if fields.len() == kind.dword_count() && fields.iter().all(|&ft| is_i32(ft))
        ),
    };
    if !ret_matches(ret) || !ret_matches(call_ty) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    if params.len() != 4 || args.len() != 4 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    if !is_i32(params[0]) || !is_i64(params[1]) || !is_i32(params[2]) || !is_i32(params[3]) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    for (&arg, &param) in args.iter().zip(params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if !types_compatible(module, arg_ty, param) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_helper_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    helper_idx: usize,
) -> Result<(), ShaderBridgeError> {
    let helper = module
        .functions
        .get(helper_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (helper_ret, helper_params, helper_vararg) = llvm_function_type(module, helper.ty_id)?;
    if helper_vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, helper_ret)
            || fparams.len() != helper_params.len()
            || fparams
                .iter()
                .zip(helper_params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
    }
    if module.types.get(helper_ret).is_none() {
        return Err(ShaderBridgeError::Malformed(
            "missing DXIL type in callable signature",
        ));
    }
    if helper_params.iter().any(|&p| module.types.get(p).is_none()) {
        return Err(ShaderBridgeError::Malformed(
            "missing DXIL type in callable signature",
        ));
    }
    let helper_ret_void = matches!(module.types.get(helper_ret), Some(LlvmType::Void));
    if helper_ret_void {
        if res_id != usize::MAX || !matches!(module.types.get(call_ty), Some(LlvmType::Void)) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
    } else if res_id == usize::MAX || !types_compatible(module, call_ty, helper_ret) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "mismatched function call signature in DXIL",
        ));
    }
    if args.len() != helper_params.len() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "mismatched function call signature in DXIL",
        ));
    }
    for (&arg, &param) in args.iter().zip(helper_params.iter()) {
        let Some(&arg_ty) = caller.val_types.get(arg) else {
            return Err(ShaderBridgeError::Malformed(
                "missing call argument type in DXIL",
            ));
        };
        if module.types.get(arg_ty).is_none() {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if !types_compatible(module, arg_ty, param) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
    }
    if !callable_type_supported(module, helper_ret, true)? {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported function signature type in DXIL",
        ));
    }
    for &param in &helper_params {
        if !callable_type_supported(module, param, false)? {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported function signature type in DXIL",
            ));
        }
    }
    Ok(())
}

fn validate_function(module: &DxilModule, idx: usize) -> Result<Vec<usize>, ShaderBridgeError> {
    let f = module
        .functions
        .get(idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    let (ret_ty, params, vararg) = llvm_function_type(module, f.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function in DXIL",
        ));
    }
    if f.blocks.is_empty() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL defined function missing body block",
        ));
    }
    let param_end =
        module
            .global_value_count
            .checked_add(params.len())
            .ok_or(ShaderBridgeError::Malformed(
                "DXIL function value types missing",
            ))?;
    if f.val_types.len() < param_end {
        return Err(ShaderBridgeError::Malformed(
            "DXIL function value types missing",
        ));
    }
    if module.types.get(ret_ty).is_none() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL function type is invalid",
        ));
    }
    let is_void = matches!(module.types.get(ret_ty), Some(LlvmType::Void));
    let mut helper_targets = Vec::new();
    for block in &f.blocks {
        for inst in block {
            match inst {
                LlvmInst::Ret(opt) => {
                    if is_void {
                        if opt.is_some() {
                            return Err(ShaderBridgeError::Malformed(
                                "void DXIL function returns a value",
                            ));
                        }
                    } else {
                        let Some(v) = opt else {
                            return Err(ShaderBridgeError::Malformed(
                                "non-void DXIL function missing return value",
                            ));
                        };
                        let Some(&vty) = f.val_types.get(*v) else {
                            return Err(ShaderBridgeError::Malformed(
                                "invalid DXIL return value type",
                            ));
                        };
                        if !types_compatible(module, vty, ret_ty) {
                            return Err(ShaderBridgeError::Malformed(
                                "mismatched DXIL return value type",
                            ));
                        }
                    }
                }
                LlvmInst::Call {
                    res_id,
                    ty,
                    callee,
                    args,
                    fnty,
                } => match classify_callee(module, f, *callee)? {
                    CalleeClass::Intrinsic => {}
                    CalleeClass::LlvmIntrinsic(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        crate::dxil_ops::validate_llvm_intrinsic_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleGlobalStore(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        validate_console_global_store_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleGlobalLoad(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        validate_console_global_load_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleAlu(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        crate::dxil_console_alu::validate_console_alu_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::ConsoleMem(kind) => {
                        let cidx = module
                            .function_index(*callee)
                            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
                        crate::dxil_console_mem::validate_console_mem_call(
                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                        )?;
                    }
                    CalleeClass::Helper(hidx) => {
                        validate_helper_call(module, f, *res_id, *ty, *fnty, args, hidx)?;
                        helper_targets.push(hidx);
                    }
                },
                _ => {}
            }
        }
    }
    Ok(helper_targets)
}

pub(super) fn validate_reachable_functions(
    module: &DxilModule,
    entry_idx: usize,
) -> Result<(), ShaderBridgeError> {
    let n = module.functions.len();
    if entry_idx >= n {
        return Err(ShaderBridgeError::Malformed(
            "DXIL module missing entry function",
        ));
    }
    let mut state = vec![0u8; n];
    state[entry_idx] = 1;
    let targets = validate_function(module, entry_idx)?;
    let mut frames: Vec<(usize, Vec<usize>, usize)> = vec![(entry_idx, targets, 0)];
    while !frames.is_empty() {
        let Some(frame) = frames.last_mut() else {
            break;
        };
        let (idx, next) = if frame.2 < frame.1.len() {
            let target = frame.1[frame.2];
            frame.2 += 1;
            (frame.0, Some(target))
        } else {
            (frame.0, None)
        };
        match next {
            Some(target) => {
                if target >= n {
                    return Err(ShaderBridgeError::Malformed("DXIL unresolved callee"));
                }
                match state[target] {
                    0 => {
                        let child_targets = validate_function(module, target)?;
                        state[target] = 1;
                        frames.push((target, child_targets, 0));
                    }
                    1 => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "recursive or cyclic function call graph in DXIL",
                        ));
                    }
                    2 => {}
                    _ => {
                        return Err(ShaderBridgeError::Malformed(
                            "invalid DXIL call graph state",
                        ));
                    }
                }
            }
            None => {
                state[idx] = 2;
                frames.pop();
            }
        }
    }
    Ok(())
}

pub(super) fn remap_helper_value(
    v: usize,
    global_value_count: usize,
    value_map: &HashMap<usize, usize>,
) -> Result<usize, ShaderBridgeError> {
    if v < global_value_count {
        Ok(v)
    } else {
        value_map
            .get(&v)
            .copied()
            .ok_or(ShaderBridgeError::Malformed(
                "unresolved helper value in DXIL",
            ))
    }
}

pub(super) fn remap_helper_result(
    res_id: usize,
    value_map: &HashMap<usize, usize>,
) -> Result<usize, ShaderBridgeError> {
    value_map
        .get(&res_id)
        .copied()
        .ok_or(ShaderBridgeError::Malformed(
            "unresolved helper value in DXIL",
        ))
}

pub(super) fn remap_helper_const(
    c: &LlvmConst,
    global_value_count: usize,
    value_map: &HashMap<usize, usize>,
) -> Result<LlvmConst, ShaderBridgeError> {
    let map_val = |v: usize| -> Result<usize, ShaderBridgeError> {
        if v < global_value_count {
            Ok(v)
        } else {
            value_map
                .get(&v)
                .copied()
                .ok_or(ShaderBridgeError::Malformed(
                    "unresolved helper constant reference",
                ))
        }
    };
    Ok(match c {
        LlvmConst::Null(ty) => LlvmConst::Null(*ty),
        LlvmConst::Undef(ty) => LlvmConst::Undef(*ty),
        LlvmConst::Int(ty, v) => LlvmConst::Int(*ty, *v),
        LlvmConst::Float(bits) => LlvmConst::Float(*bits),
        LlvmConst::Data(words) => LlvmConst::Data(words.clone()),
        LlvmConst::Aggregate(elems) => {
            let mut mapped = Vec::with_capacity(elems.len());
            for &v in elems {
                mapped.push(map_val(v)?);
            }
            LlvmConst::Aggregate(mapped)
        }
        LlvmConst::CeGep { ptr, indices } => {
            let mut mapped = Vec::with_capacity(indices.len());
            for &v in indices {
                mapped.push(map_val(v)?);
            }
            LlvmConst::CeGep {
                ptr: map_val(*ptr)?,
                indices: mapped,
            }
        }
    })
}

pub(crate) fn instruction_result_id(inst: &LlvmInst) -> Option<usize> {
    match inst {
        LlvmInst::BinOp { res_id, .. }
        | LlvmInst::Cast { res_id, .. }
        | LlvmInst::Cmp { res_id, .. }
        | LlvmInst::Select { res_id, .. }
        | LlvmInst::ExtractVal { res_id, .. }
        | LlvmInst::InsertVal { res_id, .. }
        | LlvmInst::Alloca { res_id, .. }
        | LlvmInst::Gep { res_id, .. }
        | LlvmInst::Load { res_id, .. }
        | LlvmInst::AtomicRmw { res_id, .. }
        | LlvmInst::Phi { res_id, .. } => Some(*res_id),
        LlvmInst::Call { res_id, .. } if *res_id != usize::MAX => Some(*res_id),
        LlvmInst::AuditPlaceholder { res_id } => *res_id,
        _ => None,
    }
}

pub(crate) fn substitute_value_in_inst(inst: &mut LlvmInst, from: usize, to: usize) {
    let replace = |v: &mut usize| {
        if *v == from {
            *v = to;
        }
    };
    match inst {
        LlvmInst::BinOp { lhs, rhs, .. } => {
            replace(lhs);
            replace(rhs);
        }
        LlvmInst::Cast { val, .. } => replace(val),
        LlvmInst::Cmp { lhs, rhs, .. } => {
            replace(lhs);
            replace(rhs);
        }
        LlvmInst::Select {
            cond, t_val, f_val, ..
        } => {
            replace(cond);
            replace(t_val);
            replace(f_val);
        }
        LlvmInst::ExtractVal { agg, .. } => replace(agg),
        LlvmInst::InsertVal { agg, val, .. } => {
            replace(agg);
            replace(val);
        }
        LlvmInst::Gep { ptr, indices, .. } => {
            replace(ptr);
            for idx in indices {
                replace(idx);
            }
        }
        LlvmInst::Load { ptr, .. } => replace(ptr),
        LlvmInst::Store { ptr, val } | LlvmInst::AtomicRmw { ptr, val, .. } => {
            replace(ptr);
            replace(val);
        }
        LlvmInst::Call { callee, args, .. } => {
            replace(callee);
            for arg in args {
                replace(arg);
            }
        }
        LlvmInst::Phi { incoming, .. } => {
            for (v, _) in incoming {
                replace(v);
            }
        }
        LlvmInst::Alloca { .. }
        | LlvmInst::Br { .. }
        | LlvmInst::Unreachable
        | LlvmInst::UnsupportedTerminator(_)
        | LlvmInst::AuditPlaceholder { .. } => {}
        LlvmInst::BrCond { cond, .. } | LlvmInst::Switch { cond, .. } => replace(cond),
        LlvmInst::Ret(opt) => {
            if let Some(v) = opt {
                replace(v);
            }
        }
    }
}

fn substitute_value(func: &mut LlvmFunction, from: usize, to: usize) {
    for block in &mut func.blocks {
        for inst in block {
            substitute_value_in_inst(inst, from, to);
        }
    }
}

fn check_return_value_type(
    module: &DxilModule,
    func: &LlvmFunction,
    ret_val: usize,
    call_ty: usize,
) -> Result<(), ShaderBridgeError> {
    let Some(&ret_ty) = func.val_types.get(ret_val) else {
        return Err(ShaderBridgeError::Malformed(
            "unresolved helper value in DXIL",
        ));
    };
    if !types_compatible(module, ret_ty, call_ty) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "mismatched function call signature in DXIL",
        ));
    }
    Ok(())
}

pub(super) fn inline_entry_calls(module: &DxilModule) -> Result<LlvmFunction, ShaderBridgeError> {
    let entry = module.entry_function().ok_or(ShaderBridgeError::Malformed(
        "DXIL module missing entry function",
    ))?;
    if entry.is_proto || entry.blocks.is_empty() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL entry function has no body",
        ));
    }
    let (entry_ret, entry_params, entry_vararg) = llvm_function_type(module, entry.ty_id)?;
    if entry_vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function in DXIL",
        ));
    }
    if !matches!(module.types.get(entry_ret), Some(LlvmType::Void)) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "non-void entry return in DXIL",
        ));
    }
    if !entry_params.is_empty() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "entry function parameters are not supported in DXIL",
        ));
    }
    let entry_idx = module
        .function_index(entry.val_id)
        .ok_or(ShaderBridgeError::Malformed(
            "DXIL module missing entry function",
        ))?;
    validate_reachable_functions(module, entry_idx)?;

    let mut func = entry.clone();
    let global_count = module.global_value_count;
    let mut total_insts: usize = func.blocks.iter().map(Vec::len).sum();
    let mut scan_bb = 0usize;

    loop {
        let mut found: Option<(usize, usize, usize)> = None;
        'search: for b in scan_bb..func.blocks.len() {
            for (i, inst) in func.blocks[b].iter().enumerate() {
                if let LlvmInst::Call { callee, .. } = inst
                    && let CalleeClass::Helper(h) = classify_callee(module, &func, *callee)?
                {
                    found = Some((b, i, h));
                    break 'search;
                }
            }
        }
        let Some((bb, ii, helper_idx)) = found else {
            break;
        };
        scan_bb = bb;
        let (res_id, call_ty, args) = match &func.blocks[bb][ii] {
            LlvmInst::Call {
                res_id, ty, args, ..
            } => (*res_id, *ty, args.clone()),
            _ => {
                return Err(ShaderBridgeError::Malformed("DXIL inlining call missing"));
            }
        };
        let helper = &module.functions[helper_idx];
        let (helper_ret, helper_params, helper_vararg) = llvm_function_type(module, helper.ty_id)?;
        if helper_vararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if args.len() != helper_params.len() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
        if helper.blocks.is_empty() {
            return Err(ShaderBridgeError::Malformed(
                "DXIL defined function missing body block",
            ));
        }
        if helper.blocks.iter().any(|b| {
            !matches!(
                b.last(),
                Some(
                    LlvmInst::Br { .. }
                        | LlvmInst::BrCond { .. }
                        | LlvmInst::Ret(_)
                        | LlvmInst::Unreachable
                        | LlvmInst::Switch { .. }
                        | LlvmInst::UnsupportedTerminator(_)
                )
            )
        }) {
            return Err(ShaderBridgeError::Malformed(
                "DXIL helper block missing terminator",
            ));
        }
        if !types_compatible(module, call_ty, helper_ret) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "mismatched function call signature in DXIL",
            ));
        }
        let helper_insts: usize = helper.blocks.iter().map(Vec::len).sum();
        let helper_ret_blocks = helper
            .blocks
            .iter()
            .filter(|b| matches!(b.last(), Some(LlvmInst::Ret(_))))
            .count();
        let added_phi = usize::from(res_id != usize::MAX && helper_ret_blocks >= 2);
        let added_insts = helper_insts.saturating_add(added_phi);
        inline_budget_check(
            total_insts,
            added_insts,
            func.blocks.len(),
            1usize.saturating_add(helper.blocks.len()),
        )?;

        let old_block_count = func.blocks.len();
        let cont_bb = old_block_count;
        let helper_entry = old_block_count + 1;
        let suffix = func.blocks[bb].split_off(ii + 1);
        let removed = func.blocks[bb]
            .pop()
            .ok_or(ShaderBridgeError::Malformed("DXIL inlining call missing"))?;
        if !matches!(removed, LlvmInst::Call { .. }) {
            return Err(ShaderBridgeError::Malformed("DXIL inlining call missing"));
        }
        func.blocks.push(suffix);
        func.blocks[bb].push(LlvmInst::Br { dest: helper_entry });
        for block in func.blocks.iter_mut() {
            for inst in block.iter_mut() {
                if let LlvmInst::Phi { incoming, .. } = inst {
                    for (_, pred) in incoming.iter_mut() {
                        if *pred == bb {
                            *pred = cont_bb;
                        }
                    }
                }
            }
        }

        let mut value_map: HashMap<usize, usize> = HashMap::new();
        let param_end =
            global_count
                .checked_add(helper_params.len())
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL helper value types missing",
                ))?;
        if helper.val_types.len() < param_end {
            return Err(ShaderBridgeError::Malformed(
                "DXIL helper value types missing",
            ));
        }
        for (pi, &arg) in args.iter().enumerate() {
            value_map.insert(global_count + pi, arg);
        }
        let mut const_ids: Vec<usize> = helper.consts.keys().copied().collect();
        const_ids.sort_unstable();
        for &old_id in &const_ids {
            if old_id < param_end {
                return Err(ShaderBridgeError::Malformed(
                    "invalid helper constant value ID in DXIL",
                ));
            }
            let Some(&old_ty) = helper.val_types.get(old_id) else {
                return Err(ShaderBridgeError::Malformed(
                    "DXIL helper value types missing",
                ));
            };
            let new_id = func.val_types.len();
            func.val_types.push(old_ty);
            if value_map.insert(old_id, new_id).is_some() {
                return Err(ShaderBridgeError::Malformed(
                    "duplicate helper value mapping in DXIL",
                ));
            }
        }
        for old_block in &helper.blocks {
            for inst in old_block {
                let Some(old_res) = instruction_result_id(inst) else {
                    continue;
                };
                if old_res < param_end {
                    return Err(ShaderBridgeError::Malformed(
                        "invalid helper result value ID in DXIL",
                    ));
                }
                let Some(&old_ty) = helper.val_types.get(old_res) else {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL helper value types missing",
                    ));
                };
                let new_id = func.val_types.len();
                func.val_types.push(old_ty);
                if value_map.insert(old_res, new_id).is_some() {
                    return Err(ShaderBridgeError::Malformed(
                        "duplicate helper value mapping in DXIL",
                    ));
                }
            }
        }
        for &old_id in &const_ids {
            let new_id = *value_map.get(&old_id).ok_or(ShaderBridgeError::Malformed(
                "unresolved helper value in DXIL",
            ))?;
            let old_c = helper
                .consts
                .get(&old_id)
                .ok_or(ShaderBridgeError::Malformed(
                    "unresolved helper constant in DXIL",
                ))?;
            let new_c = remap_helper_const(old_c, global_count, &value_map)?;
            func.consts.insert(new_id, new_c);
        }

        let block_map: Vec<usize> = (0..helper.blocks.len()).map(|j| helper_entry + j).collect();
        func.blocks
            .resize_with(helper_entry + helper.blocks.len(), Vec::new);
        let mut return_blocks: Vec<(usize, usize)> = Vec::new();
        for (j, old_block) in helper.blocks.iter().enumerate() {
            let new_bb = helper_entry + j;
            let mut cloned = Vec::with_capacity(old_block.len());
            for (inst_idx, inst) in old_block.iter().enumerate() {
                let remap_v = |v: usize| -> Result<usize, ShaderBridgeError> {
                    remap_helper_value(v, global_count, &value_map)
                };
                let remap_b = |b: usize| -> Result<usize, ShaderBridgeError> {
                    block_map
                        .get(b)
                        .copied()
                        .ok_or(ShaderBridgeError::Malformed(
                            "invalid helper block target in DXIL",
                        ))
                };
                match inst {
                    LlvmInst::Ret(opt) => {
                        if inst_idx + 1 != old_block.len() {
                            return Err(ShaderBridgeError::Malformed(
                                "instruction after terminator in DXIL block",
                            ));
                        }
                        if let Some(v) = opt {
                            return_blocks.push((new_bb, remap_v(*v)?));
                        }
                        cloned.push(LlvmInst::Br { dest: cont_bb });
                    }
                    LlvmInst::BinOp {
                        res_id,
                        ty,
                        lhs,
                        rhs,
                        opcode,
                    } => cloned.push(LlvmInst::BinOp {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        lhs: remap_v(*lhs)?,
                        rhs: remap_v(*rhs)?,
                        opcode: *opcode,
                    }),
                    LlvmInst::Cast {
                        res_id,
                        ty,
                        val,
                        opcode,
                    } => cloned.push(LlvmInst::Cast {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        val: remap_v(*val)?,
                        opcode: *opcode,
                    }),
                    LlvmInst::Cmp {
                        res_id,
                        lhs,
                        rhs,
                        pred,
                    } => cloned.push(LlvmInst::Cmp {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        lhs: remap_v(*lhs)?,
                        rhs: remap_v(*rhs)?,
                        pred: *pred,
                    }),
                    LlvmInst::Select {
                        res_id,
                        ty,
                        cond,
                        t_val,
                        f_val,
                    } => cloned.push(LlvmInst::Select {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        cond: remap_v(*cond)?,
                        t_val: remap_v(*t_val)?,
                        f_val: remap_v(*f_val)?,
                    }),
                    LlvmInst::ExtractVal {
                        res_id,
                        agg,
                        indices,
                    } => {
                        cloned.push(LlvmInst::ExtractVal {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            agg: remap_v(*agg)?,
                            indices: indices.clone(),
                        });
                    }
                    LlvmInst::InsertVal {
                        res_id,
                        agg_ty,
                        agg,
                        val,
                        indices,
                    } => {
                        cloned.push(LlvmInst::InsertVal {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            agg_ty: *agg_ty,
                            agg: remap_v(*agg)?,
                            val: remap_v(*val)?,
                            indices: indices.clone(),
                        });
                    }
                    LlvmInst::Alloca { res_id, elem_ty } => cloned.push(LlvmInst::Alloca {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        elem_ty: *elem_ty,
                    }),
                    LlvmInst::Gep {
                        res_id,
                        ptr,
                        indices,
                    } => {
                        let mut new_indices = Vec::with_capacity(indices.len());
                        for &idx in indices {
                            new_indices.push(remap_v(idx)?);
                        }
                        cloned.push(LlvmInst::Gep {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            ptr: remap_v(*ptr)?,
                            indices: new_indices,
                        });
                    }
                    LlvmInst::Load { res_id, ty, ptr } => cloned.push(LlvmInst::Load {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        ptr: remap_v(*ptr)?,
                    }),
                    LlvmInst::Store { ptr, val } => cloned.push(LlvmInst::Store {
                        ptr: remap_v(*ptr)?,
                        val: remap_v(*val)?,
                    }),
                    LlvmInst::AtomicRmw {
                        res_id,
                        ty,
                        ptr,
                        val,
                        op_code,
                        volatile,
                        ordering,
                        synch_scope,
                    } => cloned.push(LlvmInst::AtomicRmw {
                        res_id: remap_helper_result(*res_id, &value_map)?,
                        ty: *ty,
                        ptr: remap_v(*ptr)?,
                        val: remap_v(*val)?,
                        op_code: *op_code,
                        volatile: *volatile,
                        ordering: *ordering,
                        synch_scope: *synch_scope,
                    }),
                    LlvmInst::Call {
                        res_id,
                        ty,
                        callee,
                        args,
                        fnty,
                    } => {
                        let new_res = if *res_id == usize::MAX {
                            usize::MAX
                        } else {
                            remap_helper_result(*res_id, &value_map)?
                        };
                        let mut new_args = Vec::with_capacity(args.len());
                        for &arg in args {
                            new_args.push(remap_v(arg)?);
                        }
                        cloned.push(LlvmInst::Call {
                            res_id: new_res,
                            ty: *ty,
                            callee: remap_v(*callee)?,
                            args: new_args,
                            fnty: *fnty,
                        });
                    }
                    LlvmInst::Phi {
                        res_id,
                        ty,
                        incoming,
                    } => {
                        let mut new_incoming = Vec::with_capacity(incoming.len());
                        for &(v, pred) in incoming {
                            new_incoming.push((remap_v(v)?, remap_b(pred)?));
                        }
                        cloned.push(LlvmInst::Phi {
                            res_id: remap_helper_result(*res_id, &value_map)?,
                            ty: *ty,
                            incoming: new_incoming,
                        });
                    }
                    LlvmInst::Br { dest } => {
                        cloned.push(LlvmInst::Br {
                            dest: remap_b(*dest)?,
                        });
                    }
                    LlvmInst::BrCond {
                        cond,
                        true_bb,
                        false_bb,
                    } => cloned.push(LlvmInst::BrCond {
                        cond: remap_v(*cond)?,
                        true_bb: remap_b(*true_bb)?,
                        false_bb: remap_b(*false_bb)?,
                    }),
                    LlvmInst::Unreachable => cloned.push(LlvmInst::Unreachable),
                    LlvmInst::Switch {
                        cond,
                        cond_ty,
                        default_bb,
                        cases,
                    } => {
                        let mut new_cases = Vec::with_capacity(cases.len());
                        for &(lit, bb) in cases {
                            new_cases.push((lit, remap_b(bb)?));
                        }
                        cloned.push(LlvmInst::Switch {
                            cond: remap_v(*cond)?,
                            cond_ty: *cond_ty,
                            default_bb: remap_b(*default_bb)?,
                            cases: new_cases,
                        });
                    }
                    LlvmInst::UnsupportedTerminator(k) => {
                        cloned.push(LlvmInst::UnsupportedTerminator(*k));
                    }
                    LlvmInst::AuditPlaceholder { res_id } => {
                        cloned.push(LlvmInst::AuditPlaceholder { res_id: *res_id });
                    }
                }
            }
            func.blocks[new_bb] = cloned;
        }

        if res_id != usize::MAX {
            if return_blocks.len() == 1 {
                let (_, ret_val) = return_blocks[0];
                if ret_val == res_id {
                    return Err(ShaderBridgeError::Malformed(
                        "unresolved helper value in DXIL",
                    ));
                }
                check_return_value_type(module, &func, ret_val, call_ty)?;
                substitute_value(&mut func, res_id, ret_val);
            } else if return_blocks.len() >= 2 {
                let scalar = matches!(
                    module.types.get(call_ty),
                    Some(LlvmType::Float)
                        | Some(LlvmType::Half)
                        | Some(LlvmType::Double)
                        | Some(LlvmType::Integer(_))
                );
                if !scalar {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "multi-return non-scalar helper call in DXIL",
                    ));
                }
                let mut incoming = Vec::with_capacity(return_blocks.len());
                let mut seen_blocks = std::collections::HashSet::new();
                for &(ret_bb, ret_val) in &return_blocks {
                    if !seen_blocks.insert(ret_bb) {
                        continue;
                    }
                    check_return_value_type(module, &func, ret_val, call_ty)?;
                    incoming.push((ret_val, ret_bb));
                }
                func.blocks[cont_bb].insert(
                    0,
                    LlvmInst::Phi {
                        res_id,
                        ty: call_ty,
                        incoming,
                    },
                );
            }
        }
        total_insts = total_insts.saturating_add(added_insts);
    }

    for inst in func.all_insts() {
        if let LlvmInst::Call { callee, .. } = inst
            && let CalleeClass::Helper(_) = classify_callee(module, &func, *callee)?
        {
            return Err(ShaderBridgeError::Malformed(
                "unresolved non-dx.op call after inlining",
            ));
        }
    }
    Ok(func)
}
