use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_alloca(
        &mut self,
        res_id: usize,
        elem_ty: usize,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, elem_ty) = (&res_id, &elem_ty);
        let ptr_val = match self.module.types.get(*elem_ty) {
            Some(LlvmType::Float) => {
                let ptr_ty = self.ensure_sc_scalar_ptr(SC_FUNCTION, SpirvScalarTy::F32);
                let var_id = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.fn_allocas,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_FUNCTION],
                );
                DxilVal::Ptr {
                    spv_ptr_id: var_id,
                    backing_scalar_ty: SpirvScalarTy::F32,
                    view_scalar_ty: SpirvScalarTy::F32,
                    is_array_root: false,
                    array_len: None,
                    kind: DxilPtrKind::Function,
                    is_readonly: false,
                }
            }
            Some(LlvmType::Integer(32)) => {
                let ptr_ty = self.ensure_sc_scalar_ptr(SC_FUNCTION, SpirvScalarTy::I32);
                let var_id = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.fn_allocas,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_FUNCTION],
                );
                DxilVal::Ptr {
                    spv_ptr_id: var_id,
                    backing_scalar_ty: SpirvScalarTy::I32,
                    view_scalar_ty: SpirvScalarTy::I32,
                    is_array_root: false,
                    array_len: None,
                    kind: DxilPtrKind::Function,
                    is_readonly: false,
                }
            }
            Some(LlvmType::Integer(64)) => {
                let ptr_ty = self.ensure_sc_scalar_ptr(SC_FUNCTION, SpirvScalarTy::U64);
                let var_id = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.fn_allocas,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, SC_FUNCTION],
                );
                DxilVal::Ptr {
                    spv_ptr_id: var_id,
                    backing_scalar_ty: SpirvScalarTy::U64,
                    view_scalar_ty: SpirvScalarTy::U64,
                    is_array_root: false,
                    array_len: None,
                    kind: DxilPtrKind::Function,
                    is_readonly: false,
                }
            }
            Some(LlvmType::Array(inner_ty, count)) if 1 <= *count && *count <= MAX_ALLOCA_ELEMS => {
                let backing = match self.module.types.get(*inner_ty) {
                    Some(LlvmType::Float) => SpirvScalarTy::F32,
                    Some(LlvmType::Integer(32)) => SpirvScalarTy::I32,
                    Some(LlvmType::Integer(64)) => SpirvScalarTy::U64,
                    _ => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported ALLOCA type in DXIL",
                        ));
                    }
                };
                let arr_len = *count as u32;
                let (_arr_ty, ptr_arr_ty) = self.ensure_fn_array_ty(backing, arr_len);
                let var_id = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.fn_allocas,
                    OP_VARIABLE,
                    &[ptr_arr_ty, var_id, SC_FUNCTION],
                );
                DxilVal::Ptr {
                    spv_ptr_id: var_id,
                    backing_scalar_ty: backing,
                    view_scalar_ty: backing,
                    is_array_root: true,
                    array_len: Some(arr_len),
                    kind: DxilPtrKind::Function,
                    is_readonly: false,
                }
            }
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported ALLOCA type in DXIL",
                ));
            }
        };
        self.vals.insert(*res_id, ptr_val);
        Ok(())
    }

    pub(super) fn emit_gep(
        &mut self,
        res_id: usize,
        ptr: usize,
        indices: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ptr) = (&res_id, &ptr);
        if let Some(&DxilVal::Ptr {
            spv_ptr_id,
            backing_scalar_ty,
            view_scalar_ty,
            is_array_root,
            array_len,
            kind,
            is_readonly,
        }) = self.vals.get(ptr)
        {
            if is_array_root {
                if indices.len() != 2 {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "only 2-index GEP [0, i] into global arrays is supported in DXIL",
                    ));
                }
                if !self.is_const_zero(indices[0]) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "non-zero base GEP index is not supported in DXIL",
                    ));
                }
                if let Some(LlvmConst::Int(_, idx_c)) = self
                    .func
                    .consts
                    .get(&indices[1])
                    .or_else(|| self.module.global_consts.get(&indices[1]))
                {
                    if *idx_c < 0 || array_len.is_some_and(|l| (*idx_c as u64) >= u64::from(l)) {
                        return Err(ShaderBridgeError::Malformed("DXIL GEP index out of range"));
                    }
                }
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(indices[1])? else {
                    return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                };
                if !matches!(idx_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported GEP index type in DXIL",
                    ));
                }
                let idx_u32 = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let ptr_sc_backing =
                    self.ensure_sc_scalar_ptr(kind.storage_class(), backing_scalar_ty);
                let ep = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_sc_backing, ep, spv_ptr_id, idx_u32],
                );
                self.vals.insert(
                    *res_id,
                    DxilVal::Ptr {
                        spv_ptr_id: ep,
                        backing_scalar_ty,
                        view_scalar_ty,
                        is_array_root: false,
                        array_len: None,
                        kind,
                        is_readonly,
                    },
                );
            } else if indices.len() == 1 && self.is_const_zero(indices[0]) {
                self.vals.insert(
                    *res_id,
                    DxilVal::Ptr {
                        spv_ptr_id,
                        backing_scalar_ty,
                        view_scalar_ty,
                        is_array_root: false,
                        array_len: None,
                        kind,
                        is_readonly,
                    },
                );
            } else {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported GEP on scalar pointer in DXIL",
                ));
            }
            return Ok(());
        }
        let array_depth = self
            .func
            .val_types
            .get(*ptr)
            .and_then(|&pt| self.module.types.get(pt))
            .map_or(0, |t| match t {
                LlvmType::Pointer(inner) => count_llvm_array_depth(&self.module.types, *inner),
                _ => 0,
            });
        if array_depth == 0 {
            if indices.len() == 1 && self.is_const_zero(indices[0]) {
                self.gep_targets.insert(*res_id, (*ptr, Vec::new()));
                return Ok(());
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported GEP on scalar pointer in DXIL",
            ));
        }
        let root_for_gep = resolve_gep_chain(self.module, self.func, &self.gep_targets, *ptr)
            .map(|(r, _)| r)
            .unwrap_or(*ptr);
        let is_priv_root = self
            .module
            .global_var_metas
            .get(&root_for_gep)
            .is_some_and(|m| m.addrspace == 0);
        let max_indices = if is_priv_root { 1 + array_depth } else { 2 };
        if indices.len() < 2 || indices.len() > max_indices {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "only 2-index GEP [0, i] into global arrays is supported in DXIL",
            ));
        }
        if !self.is_const_zero(indices[0]) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "non-zero base GEP index is not supported in DXIL",
            ));
        }
        self.gep_targets
            .insert(*res_id, (*ptr, indices[1..].to_vec()));
        Ok(())
    }

    pub(super) fn emit_load(
        &mut self,
        res_id: usize,
        ty: usize,
        ptr: usize,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty, ptr) = (&res_id, &ty, &ptr);
        if let Some(&DxilVal::Ptr {
            spv_ptr_id,
            backing_scalar_ty,
            view_scalar_ty,
            is_array_root,
            ..
        }) = self.vals.get(ptr)
        {
            if is_array_root {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate load from alloca in DXIL",
                ));
            }
            if !matches!(
                self.module.types.get(*ty),
                Some(LlvmType::Float | LlvmType::Integer(32) | LlvmType::Integer(64))
            ) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported pointer load type in DXIL",
                ));
            }
            let dst_s = self.llvm_ty_to_scalar(*ty);
            if !Self::scalar_view_matches(dst_s, view_scalar_ty) {
                return Err(ShaderBridgeError::Malformed(
                    "mismatched pointer load type in DXIL",
                ));
            }
            let backing_spv_ty = self.spv_ty_for_scalar(backing_scalar_ty);
            let loaded = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.body,
                OP_LOAD,
                &[backing_spv_ty, loaded, spv_ptr_id],
            );
            let final_id = self.coerce_scalar(loaded, backing_scalar_ty, dst_s)?;
            self.vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
            return Ok(());
        }
        // Check if `ptr` targets a global variable (`addrspace(3)` TGSM or `addrspace(0)` private)
        let resolved_gep = resolve_gep_chain(self.module, self.func, &self.gep_targets, *ptr);
        let gv_id = resolved_gep
            .as_ref()
            .map(|(gv, _)| *gv)
            .or_else(|| {
                self.module
                    .global_var_metas
                    .contains_key(ptr)
                    .then_some(*ptr)
            })
            .ok_or(ShaderBridgeError::UnsupportedDxil(
                "unsupported load pointer in DXIL",
            ))?;
        let meta = self.module.global_var_metas.get(&gv_id).copied().ok_or(
            ShaderBridgeError::UnsupportedDxil("unsupported load pointer in DXIL"),
        )?;
        let idx_vids: &[usize] = resolved_gep
            .as_ref()
            .map_or(&[], |(_, idxs)| idxs.as_slice());
        if meta.addrspace == 3 {
            let (spv_var, ptr_wg_elem, elem_s, arr_len) = self.ensure_workgroup_var(gv_id)?;
            if arr_len.is_some() && idx_vids.is_empty() {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate load from TGSM array in DXIL",
                ));
            }
            if idx_vids.len() > 1 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported GEP depth for TGSM in DXIL",
                ));
            }
            let elem_spv_ty = match elem_s {
                SpirvScalarTy::F32 => self.ty_f32,
                SpirvScalarTy::I32 => self.ty_i32,
                SpirvScalarTy::U32 => self.ty_u32,
                SpirvScalarTy::Bool => self.ty_bool,
                SpirvScalarTy::Void => self.ty_u32,
                SpirvScalarTy::U64 => self.ty_v2u32,
            };
            let access_ptr = if let Some(&idx_vid) = idx_vids.first() {
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                    return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                };
                let idx_u32 = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let ep = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_elem, ep, spv_var, idx_u32],
                );
                ep
            } else {
                spv_var
            };
            let dst_s = self.llvm_ty_to_scalar(*ty);
            let loaded = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.body,
                OP_LOAD,
                &[elem_spv_ty, loaded, access_ptr],
            );
            let final_id = self.coerce_scalar(loaded, elem_s, dst_s)?;
            self.vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
            return Ok(());
        }
        if meta.addrspace != 0 {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported global address space in DXIL",
            ));
        }
        if private_global_scalar_ty(&self.module.types, *ty).is_none() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported private global load type in DXIL",
            ));
        }
        let info = self.ensure_private_var(gv_id)?;
        if idx_vids.len() < info.dims.len() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported aggregate load from global array in DXIL",
            ));
        }
        if idx_vids.len() > info.dims.len() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported GEP depth for private global in DXIL",
            ));
        }
        let access_ptr = if idx_vids.is_empty() {
            info.spv_var_id
        } else {
            let mut ac_ops = Vec::with_capacity(3 + idx_vids.len());
            let elem_ptr = self.b.alloc();
            ac_ops.push(info.ptr_priv_elem);
            ac_ops.push(elem_ptr);
            ac_ops.push(info.spv_var_id);
            for (&dim_len, &idx_vid) in info.dims.iter().zip(idx_vids.iter()) {
                if let Some(LlvmConst::Int(_, idx_c)) = self
                    .func
                    .consts
                    .get(&idx_vid)
                    .or_else(|| self.module.global_consts.get(&idx_vid))
                {
                    if *idx_c < 0 || (*idx_c as u64) >= u64::from(dim_len) {
                        return Err(ShaderBridgeError::Malformed("DXIL GEP index out of range"));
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
                ac_ops.push(idx_u32);
            }
            SpvBuilder::emit(&mut self.b.body, OP_ACCESS_CHAIN, &ac_ops);
            elem_ptr
        };
        let backing_spv_ty = self.spv_ty_for_scalar(info.backing_s);
        let loaded = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_LOAD,
            &[backing_spv_ty, loaded, access_ptr],
        );
        let dst_s = self.llvm_ty_to_scalar(*ty);
        let final_id = self.coerce_scalar(loaded, info.backing_s, dst_s)?;
        self.vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
        Ok(())
    }

    pub(super) fn emit_store(&mut self, ptr: usize, val: usize) -> Result<(), ShaderBridgeError> {
        let (ptr, val) = (&ptr, &val);
        if let Some(&DxilVal::Ptr {
            spv_ptr_id,
            backing_scalar_ty,
            view_scalar_ty,
            is_array_root,
            kind,
            is_readonly,
            ..
        }) = self.vals.get(ptr)
        {
            if is_array_root {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate store to alloca in DXIL",
                ));
            }
            if kind == DxilPtrKind::Private && is_readonly {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "store to read-only global pointer in DXIL",
                ));
            }
            let DxilVal::Scalar(v_id, v_s) = self.resolve_val(*val)? else {
                return Err(ShaderBridgeError::Malformed(
                    "non-scalar pointer store value",
                ));
            };
            if !matches!(
                v_s,
                SpirvScalarTy::F32 | SpirvScalarTy::I32 | SpirvScalarTy::U32 | SpirvScalarTy::U64
            ) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported pointer store value type in DXIL",
                ));
            }
            if let Some(vt) = self
                .func
                .val_types
                .get(*val)
                .and_then(|&t| self.module.types.get(t))
            {
                if !matches!(
                    vt,
                    LlvmType::Float | LlvmType::Integer(32) | LlvmType::Integer(64)
                ) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported pointer store value type in DXIL",
                    ));
                }
            }
            if !Self::scalar_view_matches(v_s, view_scalar_ty) {
                return Err(ShaderBridgeError::Malformed(
                    "mismatched pointer store type in DXIL",
                ));
            }
            let v_coerced = self.coerce_scalar(v_id, v_s, backing_scalar_ty)?;
            SpvBuilder::emit(&mut self.b.body, OP_STORE, &[spv_ptr_id, v_coerced]);
            return Ok(());
        }
        let resolved_gep = resolve_gep_chain(self.module, self.func, &self.gep_targets, *ptr);
        let gv_id = resolved_gep
            .as_ref()
            .map(|(gv, _)| *gv)
            .or_else(|| {
                self.module
                    .global_var_metas
                    .contains_key(ptr)
                    .then_some(*ptr)
            })
            .ok_or(ShaderBridgeError::UnsupportedDxil(
                "unsupported store pointer in DXIL",
            ))?;
        let meta = self.module.global_var_metas.get(&gv_id).copied().ok_or(
            ShaderBridgeError::UnsupportedDxil("store to non-global pointer in DXIL"),
        )?;
        let idx_vids: &[usize] = resolved_gep
            .as_ref()
            .map_or(&[], |(_, idxs)| idxs.as_slice());
        if meta.addrspace == 3 {
            let (spv_var, ptr_wg_elem, elem_s, arr_len) = self.ensure_workgroup_var(gv_id)?;
            if arr_len.is_some() && idx_vids.is_empty() {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported aggregate store to TGSM array in DXIL",
                ));
            }
            if idx_vids.len() > 1 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported GEP depth for TGSM in DXIL",
                ));
            }
            let DxilVal::Scalar(v_id, v_s) = self.resolve_val(*val)? else {
                return Err(ShaderBridgeError::Malformed("non-scalar TGSM store value"));
            };
            let v_coerced = self.coerce_scalar(v_id, v_s, elem_s)?;
            let access_ptr = if let Some(&idx_vid) = idx_vids.first() {
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                    return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                };
                let idx_u32 = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let ep = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_elem, ep, spv_var, idx_u32],
                );
                ep
            } else {
                spv_var
            };
            SpvBuilder::emit(&mut self.b.body, OP_STORE, &[access_ptr, v_coerced]);
            return Ok(());
        }
        if meta.addrspace != 0 {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "only addrspace(0) private and addrspace(3) TGSM stores are supported in DXIL",
            ));
        }
        if meta.is_constant {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "store to read-only global pointer in DXIL",
            ));
        }
        if let Some(&vt) = self.func.val_types.get(*val)
            && private_global_scalar_ty(&self.module.types, vt).is_none()
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported private global store value type in DXIL",
            ));
        }
        let info = self.ensure_private_var(gv_id)?;
        if idx_vids.len() < info.dims.len() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported aggregate store to global array in DXIL",
            ));
        }
        if idx_vids.len() > info.dims.len() {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported GEP depth for private global in DXIL",
            ));
        }
        let DxilVal::Scalar(v_id, v_s) = self.resolve_val(*val)? else {
            return Err(ShaderBridgeError::Malformed(
                "non-scalar private global store value",
            ));
        };
        let v_coerced = self.coerce_scalar(v_id, v_s, info.backing_s)?;
        let access_ptr = if idx_vids.is_empty() {
            info.spv_var_id
        } else {
            let mut ac_ops = Vec::with_capacity(3 + idx_vids.len());
            let elem_ptr = self.b.alloc();
            ac_ops.push(info.ptr_priv_elem);
            ac_ops.push(elem_ptr);
            ac_ops.push(info.spv_var_id);
            for (&dim_len, &idx_vid) in info.dims.iter().zip(idx_vids.iter()) {
                if let Some(LlvmConst::Int(_, idx_c)) = self
                    .func
                    .consts
                    .get(&idx_vid)
                    .or_else(|| self.module.global_consts.get(&idx_vid))
                {
                    if *idx_c < 0 || (*idx_c as u64) >= u64::from(dim_len) {
                        return Err(ShaderBridgeError::Malformed("DXIL GEP index out of range"));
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
                ac_ops.push(idx_u32);
            }
            SpvBuilder::emit(&mut self.b.body, OP_ACCESS_CHAIN, &ac_ops);
            elem_ptr
        };
        SpvBuilder::emit(&mut self.b.body, OP_STORE, &[access_ptr, v_coerced]);
        Ok(())
    }

    pub(super) fn emit_atomic_rmw(
        &mut self,
        res_id: usize,
        ty: usize,
        ptr: usize,
        val: usize,
        op_code: u64,
        ordering: u64,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty, ptr, val, op_code, ordering) =
            (&res_id, &ty, &ptr, &val, &op_code, &ordering);
        if !matches!(self.module.types.get(*ty), Some(LlvmType::Integer(32))) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported atomicrmw type in DXIL",
            ));
        }
        let resolved_gep = resolve_gep_chain(self.module, self.func, &self.gep_targets, *ptr);
        let tgsm_idx_vids: &[usize] = resolved_gep
            .as_ref()
            .map_or(&[], |(_, idxs)| idxs.as_slice());
        let tgsm_gv_id = resolved_gep
            .as_ref()
            .map(|(gv, _)| *gv)
            .or_else(|| {
                self.module
                    .global_var_metas
                    .contains_key(ptr)
                    .then_some(*ptr)
            })
            .filter(|gv| {
                self.module
                    .global_var_metas
                    .get(gv)
                    .is_some_and(|m| m.addrspace == 3)
            });
        let (spv_ptr, ptr_elem_scalar, is_workgroup, guard_valid) = if let Some(gv_id) = tgsm_gv_id
        {
            let (spv_var, ptr_wg_elem, elem_s, _) = self.ensure_workgroup_var(gv_id)?;
            if !matches!(elem_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported atomicrmw type in DXIL",
                ));
            }
            if tgsm_idx_vids.len() > 1 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported atomicrmw pointer in DXIL",
                ));
            }
            let access_ptr = if let Some(&idx_vid) = tgsm_idx_vids.first() {
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                    return Err(ShaderBridgeError::Malformed("non-scalar GEP index"));
                };
                let idx_u32 = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let ep = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_elem, ep, spv_var, idx_u32],
                );
                ep
            } else {
                spv_var
            };
            (access_ptr, elem_s, true, None)
        } else if self.use_psb64
            && let Some(&DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64)) = self.vals.get(ptr)
        {
            if self.va_helper.is_some() {
                let (host_bda, valid_opt) = self.translate_guest_va_for_access(addr_uvec2, 4, true);
                (host_bda, SpirvScalarTy::U32, false, valid_opt)
            } else {
                let psb_ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_BITCAST,
                    &[self.ptr_psb_u32, psb_ptr, addr_uvec2],
                );
                (psb_ptr, SpirvScalarTy::U32, false, None)
            }
        } else {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported atomicrmw pointer in DXIL",
            ));
        };
        let mut ctx = crate::dxil_console_mem::ConsoleMemCtx {
            b: &mut self.b,
            vals: &mut self.vals,
            u32_consts: &mut self.u32_consts,
            i32_consts: &mut self.i32_consts,
            f32_consts: &mut self.f32_consts,
            u64_consts: &mut self.u64_consts,
            ty_carry_struct: &self.ty_carry_struct,
            cur_block_lbl: &mut self.cur_block_lbl,
            module: self.module,
            func: self.func,
            types: self.console_mem_types,
            op_types: &self.dxil_op_types,
            handle_access: MEM_ACCESS_ALIGNED,
        };
        if let Some(valid_id) = guard_valid {
            crate::dxil_console_mem::emit_va_guarded_atomic_rmw(
                &mut ctx, *res_id, *ty, spv_ptr, valid_id, *val, *op_code, *ordering,
            )?;
        } else {
            crate::dxil_console_mem::emit_atomic_rmw(
                &mut ctx,
                *res_id,
                *ty,
                spv_ptr,
                ptr_elem_scalar,
                is_workgroup,
                *val,
                *op_code,
                *ordering,
            )?;
        }
        Ok(())
    }
}
