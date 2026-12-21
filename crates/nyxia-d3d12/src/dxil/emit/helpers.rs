use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn ensure_cap(&mut self, cap: u32) {
        if self.emitted_caps.insert(cap) {
            SpvBuilder::emit(&mut self.b.caps, OP_CAPABILITY, &[cap]);
        }
    }

    pub(super) fn get_const_u32(&self, vid: usize) -> Option<u32> {
        self.func
            .consts
            .get(&vid)
            .or_else(|| self.module.global_consts.get(&vid))
            .and_then(|c| match c {
                LlvmConst::Int(_, v) => Some(*v as u32),
                LlvmConst::Null(_) => Some(0),
                _ => None,
            })
    }

    pub(super) fn ensure_carry_struct(&mut self) -> u32 {
        if let Some(id) = self.ty_carry_struct.get() {
            return id;
        }
        let id = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.types_consts,
            OP_TYPE_STRUCT,
            &[id, self.ty_u32, self.ty_u32],
        );
        self.ty_carry_struct.set(Some(id));
        id
    }

    pub(super) fn ensure_ptr_pc_u32(&mut self) -> u32 {
        let b = &mut self.b;
        let ty_u32 = self.ty_u32;
        *self.ptr_pc_u32.get_or_insert_with(|| {
            let id = b.alloc();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[id, SC_PUSH_CONSTANT, ty_u32],
            );
            id
        })
    }

    pub(super) fn split_u64(&mut self, v2_id: u32) -> (u32, u32) {
        let lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, lo, v2_id, 0],
        );
        let hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, hi, v2_id, 1],
        );
        (lo, hi)
    }

    pub(super) fn pack_u64(&mut self, lo: u32, hi: u32) -> u32 {
        let out = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v2u32, out, lo, hi],
        );
        out
    }

    pub(super) fn add_u64_offset(&mut self, base_uvec2: u32, offset_id: u32) -> u32 {
        let carry_ty = self.ensure_carry_struct();
        let (lo, hi) = self.split_u64(base_uvec2);
        let sum = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_ADD_CARRY,
            &[carry_ty, sum, lo, offset_id],
        );
        let new_lo = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, new_lo, sum, 0],
        );
        let carry = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_COMPOSITE_EXTRACT,
            &[self.ty_u32, carry, sum, 1],
        );
        let new_hi = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.body,
            OP_I_ADD,
            &[self.ty_u32, new_hi, hi, carry],
        );
        self.pack_u64(new_lo, new_hi)
    }

    pub(super) fn get_u32_const(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            id
        } else {
            let id = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_CONSTANT,
                &[self.ty_u32, id, val],
            );
            self.u32_consts.insert(val, id);
            id
        }
    }

    pub(super) fn get_i32_const(&mut self, val: i32) -> u32 {
        if let Some(&id) = self.i32_consts.get(&val) {
            id
        } else {
            let id = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_CONSTANT,
                &[self.ty_i32, id, val as u32],
            );
            self.i32_consts.insert(val, id);
            id
        }
    }

    pub(super) fn get_u64_const(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.u64_consts.get(&bits) {
            id
        } else {
            let lo = self.get_u32_const(bits as u32);
            let hi = self.get_u32_const((bits >> 32) as u32);
            let id = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_CONSTANT_COMPOSITE,
                &[self.ty_v2u32, id, lo, hi],
            );
            self.u64_consts.insert(bits, id);
            id
        }
    }

    pub(super) fn spv_ty_for_scalar(&self, s: SpirvScalarTy) -> u32 {
        match s {
            SpirvScalarTy::Void => self.ty_void,
            SpirvScalarTy::Bool => self.ty_bool,
            SpirvScalarTy::I32 => self.ty_i32,
            SpirvScalarTy::U32 => self.ty_u32,
            SpirvScalarTy::F32 => self.ty_f32,
            SpirvScalarTy::U64 => self.ty_v2u32,
        }
    }

    pub(super) fn llvm_ty_to_scalar(&self, ty_id: usize) -> SpirvScalarTy {
        match self.module.types.get(ty_id) {
            Some(LlvmType::Float) | Some(LlvmType::Half) | Some(LlvmType::Double) => {
                SpirvScalarTy::F32
            }
            Some(LlvmType::Integer(1)) => SpirvScalarTy::Bool,
            Some(LlvmType::Integer(64)) => SpirvScalarTy::U64,
            Some(LlvmType::Integer(_)) => SpirvScalarTy::I32,
            _ => SpirvScalarTy::Void,
        }
    }

    pub(super) fn resolve_val(&mut self, vid: usize) -> Result<DxilVal, ShaderBridgeError> {
        resolve_dxil_val(
            self.module,
            self.func,
            vid,
            &mut self.vals,
            &mut self.b,
            &self.dxil_op_types,
            &mut self.u32_consts,
            &mut self.i32_consts,
            &mut self.f32_consts,
            &mut self.u64_consts,
        )
    }

    pub(super) fn coerce_scalar(
        &mut self,
        val: u32,
        from: SpirvScalarTy,
        to: SpirvScalarTy,
    ) -> Result<u32, ShaderBridgeError> {
        if from == to {
            return Ok(val);
        }
        let target_ty = self.spv_ty_for_scalar(to);
        match (from, to) {
            (SpirvScalarTy::I32, SpirvScalarTy::U32)
            | (SpirvScalarTy::U32, SpirvScalarTy::I32)
            | (SpirvScalarTy::F32, SpirvScalarTy::U32)
            | (SpirvScalarTy::F32, SpirvScalarTy::I32)
            | (SpirvScalarTy::U32, SpirvScalarTy::F32)
            | (SpirvScalarTy::I32, SpirvScalarTy::F32) => {
                let out = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[target_ty, out, val]);
                Ok(out)
            }
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported scalar bitcast in DXIL",
            )),
        }
    }

    pub(super) fn scalar_view_matches(a: SpirvScalarTy, b: SpirvScalarTy) -> bool {
        a == b
            || matches!(
                (a, b),
                (SpirvScalarTy::I32, SpirvScalarTy::U32) | (SpirvScalarTy::U32, SpirvScalarTy::I32)
            )
    }

    pub(super) fn is_const_zero(&self, vid: usize) -> bool {
        match self
            .module
            .global_consts
            .get(&vid)
            .or_else(|| self.func.consts.get(&vid))
        {
            Some(LlvmConst::Null(_)) | Some(LlvmConst::Int(_, 0)) => true,
            _ => false,
        }
    }

    pub(super) fn ensure_sc_scalar_ptr(&mut self, sc: u32, scalar_ty: SpirvScalarTy) -> u32 {
        if let Some(&id) = self.ptr_sc_scalar_tys.get(&(sc, scalar_ty)) {
            id
        } else {
            let spv_ty = self.spv_ty_for_scalar(scalar_ty);
            let id = self.b.alloc();
            SpvBuilder::emit(&mut self.b.types_consts, OP_TYPE_POINTER, &[id, sc, spv_ty]);
            self.ptr_sc_scalar_tys.insert((sc, scalar_ty), id);
            id
        }
    }

    pub(super) fn ensure_fn_array_ty(&mut self, scalar_ty: SpirvScalarTy, len: u32) -> (u32, u32) {
        if let Some(&pair) = self.fn_array_tys.get(&(scalar_ty, len)) {
            pair
        } else {
            let spv_elem_ty = self.spv_ty_for_scalar(scalar_ty);
            let len_c = self.get_u32_const(len);
            let arr_ty = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_TYPE_ARRAY,
                &[arr_ty, spv_elem_ty, len_c],
            );
            let ptr_arr_ty = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_TYPE_POINTER,
                &[ptr_arr_ty, SC_FUNCTION, arr_ty],
            );
            self.fn_array_tys
                .insert((scalar_ty, len), (arr_ty, ptr_arr_ty));
            (arr_ty, ptr_arr_ty)
        }
    }

    pub(super) fn ensure_workgroup_var(
        &mut self,
        gv_id: usize,
    ) -> Result<(u32, u32, SpirvScalarTy, Option<u32>), ShaderBridgeError> {
        if let Some(&cached) = self.workgroup_vars.get(&gv_id) {
            return Ok(cached);
        }
        let meta = self.module.global_var_metas[&gv_id];
        let (elem_ty_id, arr_len) = match self.module.types.get(meta.ty_id) {
            Some(LlvmType::Array(et, len)) => (*et, Some(*len as u32)),
            _ => (meta.ty_id, None),
        };
        let elem_s = self.llvm_ty_to_scalar(elem_ty_id);
        let spv_elem_ty = match elem_s {
            SpirvScalarTy::F32 => self.ty_f32,
            SpirvScalarTy::I32 => self.ty_i32,
            SpirvScalarTy::U32 => self.ty_u32,
            SpirvScalarTy::Bool => self.ty_bool,
            SpirvScalarTy::Void => self.ty_u32,
            SpirvScalarTy::U64 => self.ty_v2u32,
        };
        let ptr_wg_elem = if elem_s == SpirvScalarTy::Void {
            let p = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_TYPE_POINTER,
                &[p, SC_WORKGROUP, spv_elem_ty],
            );
            p
        } else {
            self.ensure_sc_scalar_ptr(SC_WORKGROUP, elem_s)
        };
        let spv_var = self.b.alloc();
        if let Some(len) = arr_len {
            let len_c = self.get_u32_const(len);
            let arr_ty = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_TYPE_ARRAY,
                &[arr_ty, spv_elem_ty, len_c],
            );
            let ptr_wg_arr = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_TYPE_POINTER,
                &[ptr_wg_arr, SC_WORKGROUP, arr_ty],
            );
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_VARIABLE,
                &[ptr_wg_arr, spv_var, SC_WORKGROUP],
            );
        } else {
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_VARIABLE,
                &[ptr_wg_elem, spv_var, SC_WORKGROUP],
            );
        }
        self.iface_vars.push(spv_var);
        let entry = (spv_var, ptr_wg_elem, elem_s, arr_len);
        self.workgroup_vars.insert(gv_id, entry);
        Ok(entry)
    }

    pub(super) fn ensure_private_var(
        &mut self,
        gv_id: usize,
    ) -> Result<PrivateGlobalInfo, ShaderBridgeError> {
        if let Some(cached) = self.global_spv_arrays.get(&gv_id) {
            return Ok(cached.clone());
        }
        let meta = self.module.global_var_metas.get(&gv_id).copied().ok_or(
            ShaderBridgeError::UnsupportedDxil("missing global variable metadata"),
        )?;
        let (_, backing_s, dims) = unwrap_private_global_type(&self.module.types, meta.ty_id)
            .ok_or(ShaderBridgeError::UnsupportedDxil(
                "unsupported private global type in DXIL",
            ))?;
        let init_c = if let Some(&init_id) = self.module.global_vars.get(&gv_id) {
            Some(self.module.global_consts.get(&init_id).ok_or(
                ShaderBridgeError::UnsupportedDxil("missing global initializer constant"),
            )?)
        } else if meta.is_constant {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "load from uninitialized global in DXIL",
            ));
        } else {
            None
        };
        let spv_elem_ty = self.spv_ty_for_scalar(backing_s);
        let mut level_spv_tys = Vec::with_capacity(dims.len() + 1);
        let mut cur_spv_ty = spv_elem_ty;
        level_spv_tys.push(cur_spv_ty);
        for &dim in dims.iter().rev() {
            if let Some(&cached) = self.priv_arr_tys.get(&(cur_spv_ty, dim)) {
                cur_spv_ty = cached;
            } else {
                let len_c = self.get_u32_const(dim);
                let arr_ty = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.types_consts,
                    OP_TYPE_ARRAY,
                    &[arr_ty, cur_spv_ty, len_c],
                );
                self.priv_arr_tys.insert((cur_spv_ty, dim), arr_ty);
                cur_spv_ty = arr_ty;
            }
            level_spv_tys.push(cur_spv_ty);
        }
        level_spv_tys.reverse();
        let init_spv_id = build_private_global_init_const(
            self.module,
            &mut self.b,
            meta.ty_id,
            &level_spv_tys,
            init_c,
            self.ty_bool,
            self.ty_u32,
            self.ty_i32,
            self.ty_f32,
            self.ty_v2u32,
            &mut self.u32_consts,
            &mut self.i32_consts,
            &mut self.f32_consts,
            &mut self.u64_consts,
            &mut self.c_bool_true,
            self.c_bool_false,
            &mut self.null_consts,
        )?;
        let ptr_priv_elem = self.ensure_sc_scalar_ptr(SC_PRIVATE, backing_s);
        let ptr_priv_var = if dims.is_empty() {
            ptr_priv_elem
        } else {
            let pv = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_TYPE_POINTER,
                &[pv, SC_PRIVATE, level_spv_tys[0]],
            );
            pv
        };
        let var_id = self.b.alloc();
        SpvBuilder::emit(
            &mut self.b.types_consts,
            OP_VARIABLE,
            &[ptr_priv_var, var_id, SC_PRIVATE, init_spv_id],
        );
        self.iface_vars.push(var_id);
        let info = PrivateGlobalInfo {
            spv_var_id: var_id,
            ptr_priv_elem,
            backing_s,
            dims,
            is_constant: meta.is_constant,
        };
        self.global_spv_arrays.insert(gv_id, info.clone());
        Ok(info)
    }
}
