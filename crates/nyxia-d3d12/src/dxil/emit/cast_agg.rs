use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_cast(
        &mut self,
        res_id: usize,
        ty: usize,
        val: usize,
        opcode: u64,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty, val, opcode) = (&res_id, &ty, &val, &opcode);
        let src_llvm = self
            .func
            .val_types
            .get(*val)
            .and_then(|&t| self.module.types.get(t));
        let dst_llvm = self.module.types.get(*ty);
        let val_is_ptr = matches!(self.vals.get(val), Some(DxilVal::Ptr { .. }));
        let src_is_ptr_ty = val_is_ptr || matches!(src_llvm, Some(LlvmType::Pointer(_)));
        let dst_is_ptr_ty = matches!(dst_llvm, Some(LlvmType::Pointer(_)));
        let is_known_global_ptr = self.gep_targets.contains_key(val)
            || self.module.global_var_metas.contains_key(val)
            || self.module.global_vars.contains_key(val)
            || matches!(
                self.func
                    .consts
                    .get(val)
                    .or_else(|| self.module.global_consts.get(val)),
                Some(LlvmConst::CeGep { .. })
            );
        if *opcode == 9 && (src_is_ptr_ty || is_known_global_ptr) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported pointer cast in DXIL",
            ));
        }
        if *opcode == 10 && (src_is_ptr_ty || dst_is_ptr_ty) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported pointer cast in DXIL",
            ));
        }
        if *opcode == 11 && (val_is_ptr || src_is_ptr_ty || dst_is_ptr_ty) {
            let (Some(LlvmType::Pointer(src_inner)), Some(LlvmType::Pointer(dst_inner))) =
                (src_llvm, dst_llvm)
            else {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported pointer bitcast in DXIL",
                ));
            };
            let src_ptr = if let Some(&DxilVal::Ptr {
                spv_ptr_id,
                backing_scalar_ty,
                view_scalar_ty,
                is_array_root,
                array_len,
                kind,
                is_readonly,
            }) = self.vals.get(val)
            {
                (
                    spv_ptr_id,
                    backing_scalar_ty,
                    view_scalar_ty,
                    is_array_root,
                    array_len,
                    kind,
                    is_readonly,
                )
            } else {
                let resolved_gep =
                    resolve_gep_chain(self.module, self.func, &self.gep_targets, *val);
                let gv_id = resolved_gep
                    .as_ref()
                    .map(|(gv, _)| *gv)
                    .or_else(|| {
                        (self.module.global_var_metas.contains_key(val)
                            || self.module.global_vars.contains_key(val))
                        .then_some(*val)
                    })
                    .ok_or(ShaderBridgeError::UnsupportedDxil(
                        "unsupported pointer bitcast in DXIL",
                    ))?;
                let is_tgsm = self
                    .module
                    .global_var_metas
                    .get(&gv_id)
                    .is_some_and(|m| m.addrspace == 3);
                let is_priv = self
                    .module
                    .global_var_metas
                    .get(&gv_id)
                    .is_some_and(|m| m.addrspace == 0);
                let (spv_var, ptr_elem, backing_s, arr_len, kind, is_readonly) = if is_tgsm {
                    let (sv, pe, bs, al) = self.ensure_workgroup_var(gv_id)?;
                    (sv, pe, bs, al, DxilPtrKind::Workgroup, false)
                } else if is_priv {
                    let info = self.ensure_private_var(gv_id)?;
                    if info.dims.len() > 1 {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported pointer bitcast in DXIL",
                        ));
                    }
                    (
                        info.spv_var_id,
                        info.ptr_priv_elem,
                        info.backing_s,
                        info.dims.first().copied(),
                        DxilPtrKind::Private,
                        info.is_constant,
                    )
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported pointer bitcast in DXIL",
                    ));
                };
                if !matches!(
                    backing_s,
                    SpirvScalarTy::F32 | SpirvScalarTy::I32 | SpirvScalarTy::U32
                ) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported pointer bitcast in DXIL",
                    ));
                }
                if let Some((_, idx_vids)) = resolved_gep.as_ref()
                    && !idx_vids.is_empty()
                {
                    if idx_vids.len() != 1 || arr_len.is_none() {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported pointer bitcast in DXIL",
                        ));
                    }
                    let idx_vid = idx_vids[0];
                    if let Some(LlvmConst::Int(_, c)) = self
                        .func
                        .consts
                        .get(&idx_vid)
                        .or_else(|| self.module.global_consts.get(&idx_vid))
                    {
                        if *c < 0 || arr_len.is_some_and(|l| (*c as u64) >= u64::from(l)) {
                            return Err(ShaderBridgeError::Malformed(
                                "DXIL GEP index out of range",
                            ));
                        }
                    }
                    let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                        return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                    };
                    if !matches!(idx_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported GEP index type in DXIL",
                        ));
                    }
                    let idx_u32 = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                    let ep = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_elem, ep, spv_var, idx_u32],
                    );
                    (ep, backing_s, backing_s, false, None, kind, is_readonly)
                } else {
                    (
                        spv_var,
                        backing_s,
                        backing_s,
                        arr_len.is_some(),
                        arr_len,
                        kind,
                        is_readonly,
                    )
                }
            };
            let (spv_ptr_id, backing_scalar_ty, _old_view, src_is_arr, _src_len, kind, is_readonly) =
                src_ptr;
            let scalar_32 = |tid: usize| -> Option<SpirvScalarTy> {
                match self.module.types.get(tid) {
                    Some(LlvmType::Float) => Some(SpirvScalarTy::F32),
                    Some(LlvmType::Integer(32)) => Some(SpirvScalarTy::I32),
                    _ => None,
                }
            };
            let dst_ptr = match (
                self.module.types.get(*src_inner),
                self.module.types.get(*dst_inner),
            ) {
                (
                    Some(LlvmType::Float | LlvmType::Integer(32)),
                    Some(LlvmType::Float | LlvmType::Integer(32)),
                ) if !src_is_arr => {
                    let dst_view = scalar_32(*dst_inner).ok_or(
                        ShaderBridgeError::UnsupportedDxil("unsupported pointer bitcast in DXIL"),
                    )?;
                    DxilVal::Ptr {
                        spv_ptr_id,
                        backing_scalar_ty,
                        view_scalar_ty: dst_view,
                        is_array_root: false,
                        array_len: None,
                        kind,
                        is_readonly,
                    }
                }
                (Some(LlvmType::Array(s1, n1)), Some(LlvmType::Array(s2, n2)))
                    if src_is_arr && n1 == n2 && scalar_32(*s1).is_some() =>
                {
                    let dst_view = scalar_32(*s2).ok_or(ShaderBridgeError::UnsupportedDxil(
                        "unsupported pointer bitcast in DXIL",
                    ))?;
                    DxilVal::Ptr {
                        spv_ptr_id,
                        backing_scalar_ty,
                        view_scalar_ty: dst_view,
                        is_array_root: true,
                        array_len: Some(*n2 as u32),
                        kind,
                        is_readonly,
                    }
                }
                (Some(LlvmType::Array(s1, _)), Some(LlvmType::Float | LlvmType::Integer(32)))
                    if src_is_arr && scalar_32(*s1).is_some() =>
                {
                    let dst_view = scalar_32(*dst_inner).ok_or(
                        ShaderBridgeError::UnsupportedDxil("unsupported pointer bitcast in DXIL"),
                    )?;
                    let ptr_sc_backing =
                        self.ensure_sc_scalar_ptr(kind.storage_class(), backing_scalar_ty);
                    let ep = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_sc_backing, ep, spv_ptr_id, self.c_u32_0],
                    );
                    DxilVal::Ptr {
                        spv_ptr_id: ep,
                        backing_scalar_ty,
                        view_scalar_ty: dst_view,
                        is_array_root: false,
                        array_len: None,
                        kind,
                        is_readonly,
                    }
                }
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported pointer bitcast in DXIL",
                    ));
                }
            };
            self.vals.insert(*res_id, dst_ptr);
            return Ok(());
        }
        let sv = self.resolve_val(*val)?;
        let DxilVal::Scalar(v_id, v_ty) = sv else {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "non-scalar CAST in DXIL",
            ));
        };
        let dst_s = self.llvm_ty_to_scalar(*ty);
        if v_ty == SpirvScalarTy::U64 || dst_s == SpirvScalarTy::U64 {
            let src_llvm = self
                .func
                .val_types
                .get(*val)
                .and_then(|&t| self.module.types.get(t));
            let dst_llvm = self.module.types.get(*ty);
            let (out, out_s) = match (*opcode, src_llvm, dst_llvm) {
                (1, src, Some(LlvmType::Integer(64)))
                    if matches!(src, Some(LlvmType::Integer(1))) || v_ty == SpirvScalarTy::Bool =>
                {
                    let c1 = self.get_u64_const(1);
                    let o = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_SELECT,
                        &[self.ty_v2u32, o, v_id, c1, self.c_v2u32_0],
                    );
                    (o, SpirvScalarTy::U64)
                }
                (1, Some(LlvmType::Integer(32)), Some(LlvmType::Integer(64))) => {
                    let lo = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::U32)?;
                    (self.pack_u64(lo, self.c_u32_0), SpirvScalarTy::U64)
                }
                (2, src, Some(LlvmType::Integer(64)))
                    if matches!(src, Some(LlvmType::Integer(1))) || v_ty == SpirvScalarTy::Bool =>
                {
                    let c_all1 = self.get_u64_const(u64::MAX);
                    let o = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_SELECT,
                        &[self.ty_v2u32, o, v_id, c_all1, self.c_v2u32_0],
                    );
                    (o, SpirvScalarTy::U64)
                }
                (2, Some(LlvmType::Integer(32)), Some(LlvmType::Integer(64))) => {
                    let v_i = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::I32)?;
                    let c31 = self.get_u32_const(31);
                    let hi_i = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_SHIFT_RIGHT_ARITHMETIC,
                        &[self.ty_i32, hi_i, v_i, c31],
                    );
                    let lo = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ty_u32, lo, v_i]);
                    let hi = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ty_u32, hi, hi_i]);
                    (self.pack_u64(lo, hi), SpirvScalarTy::U64)
                }
                (0, Some(LlvmType::Integer(64)), Some(LlvmType::Integer(32))) => {
                    let lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, lo, v_id, 0],
                    );
                    let o = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ty_i32, o, lo]);
                    (o, SpirvScalarTy::I32)
                }
                (0, Some(LlvmType::Integer(64)), Some(LlvmType::Integer(1))) => {
                    let lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, lo, v_id, 0],
                    );
                    let c1 = self.get_u32_const(1);
                    let m = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_BITWISE_AND, &[self.ty_u32, m, lo, c1]);
                    let o = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_NOT_EQUAL,
                        &[self.ty_bool, o, m, self.c_u32_0],
                    );
                    (o, SpirvScalarTy::Bool)
                }
                (11, Some(LlvmType::Integer(64)), Some(LlvmType::Integer(64))) => {
                    (v_id, SpirvScalarTy::U64)
                }
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported 64-bit integer cast in DXIL",
                    ));
                }
            };
            self.vals.insert(*res_id, DxilVal::Scalar(out, out_s));
            return Ok(());
        }
        let spv_ty = self.spv_ty_for_scalar(dst_s);
        let out = match *opcode {
            3 => {
                let c = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::F32)?;
                let o = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_CONVERT_F_TO_U, &[self.ty_u32, o, c]);
                o
            }
            4 => {
                let c = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::F32)?;
                let o = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_CONVERT_F_TO_S, &[self.ty_i32, o, c]);
                o
            }
            5 => {
                let c = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::U32)?;
                let o = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_CONVERT_U_TO_F, &[self.ty_f32, o, c]);
                o
            }
            6 => {
                let c = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::I32)?;
                let o = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_CONVERT_S_TO_F, &[self.ty_f32, o, c]);
                o
            }
            11 => {
                if v_ty == dst_s {
                    v_id
                } else {
                    let o = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[spv_ty, o, v_id]);
                    o
                }
            }
            0 if dst_s == SpirvScalarTy::Bool && v_ty != SpirvScalarTy::Bool => {
                let one = self.get_i32_const(1);
                let v_i = self.coerce_scalar(v_id, v_ty, SpirvScalarTy::I32)?;
                let masked = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_BITWISE_AND,
                    &[self.ty_i32, masked, v_i, one],
                );
                let o = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_I_NOT_EQUAL,
                    &[self.ty_bool, o, masked, self.c_i32_0],
                );
                o
            }
            1 | 2 if v_ty == SpirvScalarTy::Bool && dst_s != SpirvScalarTy::Bool => {
                let true_val = if *opcode == 1 { 1 } else { -1 };
                let tv = self.get_i32_const(true_val);
                let fv = self.c_i32_0;
                let sel = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_SELECT,
                    &[self.ty_i32, sel, v_id, tv, fv],
                );
                self.coerce_scalar(sel, SpirvScalarTy::I32, dst_s)?
            }
            0 | 1 | 2 | 7 | 8 => v_id,
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported LLVM CAST opcode in DXIL",
                ));
            }
        };
        self.vals.insert(*res_id, DxilVal::Scalar(out, dst_s));
        Ok(())
    }

    pub(super) fn emit_extract_val(
        &mut self,
        res_id: usize,
        agg: usize,
        indices: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, agg) = (&res_id, &agg);
        let av = self.resolve_val(*agg)?;
        let DxilVal::Aggregate(fields) = av else {
            return Err(ShaderBridgeError::Malformed(
                "extractvalue on non-aggregate",
            ));
        };
        if indices.is_empty() {
            return Err(ShaderBridgeError::Malformed(
                "extractvalue index out of range",
            ));
        }
        let mut cur_slice: &[DxilAggElem] = &fields;
        let mut extracted: Option<DxilVal> = None;
        for (pos, &idx) in indices.iter().enumerate() {
            let elem = cur_slice.get(idx).ok_or(ShaderBridgeError::Malformed(
                "extractvalue index out of range",
            ))?;
            if pos + 1 == indices.len() {
                extracted = Some(match elem {
                    DxilAggElem::Scalar(id, s) => DxilVal::Scalar(*id, *s),
                    DxilAggElem::Aggregate(sub) => DxilVal::Aggregate(sub.clone()),
                });
            } else {
                match elem {
                    DxilAggElem::Aggregate(sub) => cur_slice = sub,
                    DxilAggElem::Scalar(_, _) => {
                        return Err(ShaderBridgeError::Malformed(
                            "extractvalue on non-aggregate",
                        ));
                    }
                }
            }
        }
        self.vals.insert(
            *res_id,
            extracted.ok_or(ShaderBridgeError::Malformed(
                "extractvalue index out of range",
            ))?,
        );
        Ok(())
    }

    pub(super) fn emit_insert_val(
        &mut self,
        res_id: usize,
        agg: usize,
        val: usize,
        indices: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, agg, val) = (&res_id, &agg, &val);
        let av = self.resolve_val(*agg)?;
        let DxilVal::Aggregate(mut updated_fields) = av else {
            return Err(ShaderBridgeError::Malformed("insertvalue on non-aggregate"));
        };
        let iv = self.resolve_val(*val)?;
        let new_elem = match iv {
            DxilVal::Scalar(id, s) => DxilAggElem::Scalar(id, s),
            DxilVal::Aggregate(elems) => DxilAggElem::Aggregate(elems),
            DxilVal::Handle { .. } | DxilVal::HeapHandle { .. } | DxilVal::Ptr { .. } => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported INSERTVAL element value in DXIL",
                ));
            }
        };
        if indices.is_empty() {
            return Err(ShaderBridgeError::Malformed(
                "insertvalue index out of range",
            ));
        }
        let mut cur_slice: &mut [DxilAggElem] = &mut updated_fields;
        for (pos, &idx) in indices.iter().enumerate() {
            let slot = cur_slice.get_mut(idx).ok_or(ShaderBridgeError::Malformed(
                "insertvalue index out of range",
            ))?;
            if pos + 1 == indices.len() {
                if !agg_elem_shape_compatible(slot, &new_elem) {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL INSERTVAL value type mismatch",
                    ));
                }
                *slot = new_elem;
                break;
            } else {
                match slot {
                    DxilAggElem::Aggregate(sub) => cur_slice = sub,
                    DxilAggElem::Scalar(_, _) => {
                        return Err(ShaderBridgeError::Malformed("insertvalue on non-aggregate"));
                    }
                }
            }
        }
        self.vals
            .insert(*res_id, DxilVal::Aggregate(updated_fields));
        Ok(())
    }
}
