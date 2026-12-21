use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_dxop_buffers_and_atomics(
        &mut self,
        dxop: u32,
        res_id: usize,
        ty: usize,
        cname: &str,
        args: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty) = (&res_id, &ty);
        match dxop {
            DXOP_RAW_BUFFER_LOAD | DXOP_BUFFER_LOAD => {
                let raw_elem = if dxop == DXOP_RAW_BUFFER_LOAD {
                    Some(
                        crate::dxil_console_mem::RawBufferElemTy::from_symbol(cname).ok_or(
                            ShaderBridgeError::UnsupportedDxil(
                                "unsupported rawBufferLoad element type in DXIL",
                            ),
                        )?,
                    )
                } else {
                    if cname.ends_with(".i64")
                        || cname.ends_with(".f64")
                        || cname.ends_with(".i16")
                        || cname.ends_with(".f16")
                    {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported bufferLoad element type in DXIL",
                        ));
                    }
                    None
                };
                let h_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("bufferLoad missing handle"))?;
                let h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("bufferLoad bad handle"))?;
                let base_va = self.load_handle_base_va(&h, false)?;
                let idx_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("bufferLoad missing index"))?;
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                    return Err(ShaderBridgeError::Malformed("bufferLoad non-scalar index"));
                };
                reject_u64_dxop(idx_s)?;
                let idx_u = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let (handle_kind, handle_stride) = match h {
                    DxilVal::Handle { kind, stride, .. }
                    | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                    _ => (0, 0),
                };
                let byte_off = if dxop == DXOP_RAW_BUFFER_LOAD
                    || handle_kind == 11
                    || handle_stride > 0
                {
                    let elem_off_vid = args.get(3).copied();
                    let elem_is_undef = elem_off_vid.is_none_or(|ev| {
                        matches!(
                            self.func
                                .consts
                                .get(&ev)
                                .or_else(|| self.module.global_consts.get(&ev)),
                            Some(LlvmConst::Undef(_))
                        )
                    });
                    let scaled = if handle_kind != 11 && handle_stride > 0 {
                        let sc = self.get_u32_const(handle_stride);
                        let o = self.b.alloc();
                        SpvBuilder::emit(&mut self.b.body, OP_I_MUL, &[self.ty_u32, o, idx_u, sc]);
                        o
                    } else {
                        idx_u
                    };
                    if elem_is_undef {
                        scaled
                    } else {
                        let DxilVal::Scalar(e_id, e_s) = self.resolve_val(elem_off_vid.unwrap())?
                        else {
                            return Err(ShaderBridgeError::Malformed(
                                "rawBufferLoad non-scalar elementOffset",
                            ));
                        };
                        reject_u64_dxop(e_s)?;
                        let e_u = self.coerce_scalar(e_id, e_s, SpirvScalarTy::U32)?;
                        let total = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_I_ADD,
                            &[self.ty_u32, total, scaled, e_u],
                        );
                        total
                    }
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "typed bufferLoad requires known element stride",
                    ));
                };
                if let Some(elem_kind) = raw_elem {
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
                    };
                    let loaded = crate::dxil_console_mem::emit_raw_buffer_load(
                        &mut ctx, elem_kind, *ty, args, base_va, byte_off,
                    )?;
                    self.vals.insert(*res_id, loaded);
                } else {
                    let is_f32 = cname.ends_with(".f32");
                    let (ptr_ty, elem_ty, scalar_ty, zero_id) = if is_f32 {
                        (
                            self.ptr_psb_f32,
                            self.ty_f32,
                            SpirvScalarTy::F32,
                            self.c_f32_0,
                        )
                    } else {
                        (
                            self.ptr_psb_u32,
                            self.ty_u32,
                            SpirvScalarTy::U32,
                            self.c_u32_0,
                        )
                    };
                    let mut fields = Vec::with_capacity(5);
                    for ch in 0..4u32 {
                        let addr = if ch == 0 {
                            self.add_u64_offset(base_va, byte_off)
                        } else {
                            let ch_off = self.get_u32_const(ch * 4);
                            let total_off = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_I_ADD,
                                &[self.ty_u32, total_off, byte_off, ch_off],
                            );
                            self.add_u64_offset(base_va, total_off)
                        };
                        let elem_ptr = self.b.alloc();
                        SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[ptr_ty, elem_ptr, addr]);
                        let loaded = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_LOAD,
                            &[elem_ty, loaded, elem_ptr, MEM_ACCESS_ALIGNED, 4],
                        );
                        fields.push((loaded, scalar_ty));
                    }
                    let _ = zero_id;
                    fields.push((self.c_i32_0, SpirvScalarTy::I32));
                    self.vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                }
            }
            DXOP_RAW_BUFFER_STORE | DXOP_BUFFER_STORE => {
                let raw_elem = if dxop == DXOP_RAW_BUFFER_STORE {
                    Some(
                        crate::dxil_console_mem::RawBufferElemTy::from_symbol(cname).ok_or(
                            ShaderBridgeError::UnsupportedDxil(
                                "unsupported rawBufferStore element type in DXIL",
                            ),
                        )?,
                    )
                } else {
                    None
                };
                let h_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("bufferStore missing handle"))?;
                let h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("bufferStore bad handle"))?;
                let base_va = self.load_handle_base_va(&h, true)?;
                let idx_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("bufferStore missing index"))?;
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                    return Err(ShaderBridgeError::Malformed("bufferStore non-scalar index"));
                };
                reject_u64_dxop(idx_s)?;
                let idx_u = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let (handle_kind, handle_stride) = match h {
                    DxilVal::Handle { kind, stride, .. }
                    | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                    _ => (0, 0),
                };
                let base_byte_off = if dxop == DXOP_RAW_BUFFER_STORE
                    || handle_kind == 11
                    || handle_stride > 0
                {
                    let elem_off_vid = args.get(3).copied();
                    let elem_is_undef = elem_off_vid.is_none_or(|ev| {
                        matches!(
                            self.func
                                .consts
                                .get(&ev)
                                .or_else(|| self.module.global_consts.get(&ev)),
                            Some(LlvmConst::Undef(_))
                        )
                    });
                    let scaled = if handle_kind != 11 && handle_stride > 0 {
                        let sc = self.get_u32_const(handle_stride);
                        let o = self.b.alloc();
                        SpvBuilder::emit(&mut self.b.body, OP_I_MUL, &[self.ty_u32, o, idx_u, sc]);
                        o
                    } else {
                        idx_u
                    };
                    if elem_is_undef {
                        scaled
                    } else {
                        let DxilVal::Scalar(e_id, e_s) = self.resolve_val(elem_off_vid.unwrap())?
                        else {
                            return Err(ShaderBridgeError::Malformed(
                                "rawBufferStore non-scalar elementOffset",
                            ));
                        };
                        reject_u64_dxop(e_s)?;
                        let e_u = self.coerce_scalar(e_id, e_s, SpirvScalarTy::U32)?;
                        let total = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_I_ADD,
                            &[self.ty_u32, total, scaled, e_u],
                        );
                        total
                    }
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "typed bufferStore requires known element stride",
                    ));
                };
                if let Some(elem_kind) = raw_elem {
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
                    };
                    crate::dxil_console_mem::emit_raw_buffer_store(
                        &mut ctx,
                        elem_kind,
                        args,
                        base_va,
                        base_byte_off,
                    )?;
                } else {
                    let mask = args
                        .get(8)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(1);
                    for ch in 0..4u32 {
                        if (mask & (1 << ch)) == 0 {
                            continue;
                        }
                        let val_vid = *args
                            .get(4 + ch as usize)
                            .ok_or(ShaderBridgeError::Malformed("bufferStore missing value"))?;
                        let DxilVal::Scalar(v_id, v_s) = self.resolve_val(val_vid)? else {
                            return Err(ShaderBridgeError::Malformed(
                                "bufferStore non-scalar value",
                            ));
                        };
                        reject_u64_dxop(v_s)?;
                        let v_u = self.coerce_scalar(v_id, v_s, SpirvScalarTy::U32)?;
                        let addr = if ch == 0 {
                            self.add_u64_offset(base_va, base_byte_off)
                        } else {
                            let ch_off = self.get_u32_const(ch * 4);
                            let total_off = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_I_ADD,
                                &[self.ty_u32, total_off, base_byte_off, ch_off],
                            );
                            self.add_u64_offset(base_va, total_off)
                        };
                        let ptr = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_BITCAST,
                            &[self.ptr_psb_u32, ptr, addr],
                        );
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_STORE,
                            &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                        );
                    }
                }
            }
            DXOP_ATOMIC_BIN_OP | DXOP_ATOMIC_COMPARE_EXCHANGE => {
                let h_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("atomicOp missing handle"))?;
                let h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("atomicOp bad handle"))?;
                let base_va = self.load_handle_base_va(&h, true)?;
                let (handle_kind, handle_stride) = match h {
                    DxilVal::Handle { kind, stride, .. }
                    | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                    _ => (0, 0),
                };
                let coord0_idx = if dxop == DXOP_ATOMIC_BIN_OP { 3 } else { 2 };
                let coord0_vid = *args
                    .get(coord0_idx)
                    .ok_or(ShaderBridgeError::Malformed("atomicOp missing coord0"))?;
                let DxilVal::Scalar(c0_id, c0_s) = self.resolve_val(coord0_vid)? else {
                    return Err(ShaderBridgeError::Malformed("atomicOp non-scalar coord0"));
                };
                reject_u64_dxop(c0_s)?;
                let c0_u = self.coerce_scalar(c0_id, c0_s, SpirvScalarTy::U32)?;
                let byte_off = if handle_kind == 11 {
                    // RawBuffer (RWByteAddressBuffer): coord0 is already byte offset
                    c0_u
                } else if handle_stride > 0 {
                    // StructuredBuffer: coord0 * stride + coord1
                    let sc = self.get_u32_const(handle_stride);
                    let scaled = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_I_MUL, &[self.ty_u32, scaled, c0_u, sc]);
                    let coord1_vid = args.get(coord0_idx + 1).copied();
                    let c1_undef = coord1_vid.is_none_or(|cv| {
                        matches!(
                            self.func
                                .consts
                                .get(&cv)
                                .or_else(|| self.module.global_consts.get(&cv)),
                            Some(LlvmConst::Undef(_))
                        )
                    });
                    if c1_undef {
                        scaled
                    } else {
                        let DxilVal::Scalar(c1_id, c1_s) = self.resolve_val(coord1_vid.unwrap())?
                        else {
                            return Err(ShaderBridgeError::Malformed("atomicOp non-scalar coord1"));
                        };
                        reject_u64_dxop(c1_s)?;
                        let c1_u = self.coerce_scalar(c1_id, c1_s, SpirvScalarTy::U32)?;
                        let total = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_I_ADD,
                            &[self.ty_u32, total, scaled, c1_u],
                        );
                        total
                    }
                } else {
                    // TypedBuffer (RWBuffer<uint>): element index * 4
                    let c4 = self.get_u32_const(4);
                    let off = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_I_MUL, &[self.ty_u32, off, c0_u, c4]);
                    off
                };
                let addr = self.add_u64_offset(base_va, byte_off);
                let ptr = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ptr_psb_u32, ptr, addr]);
                let dev_scope = self.get_u32_const(1); // Scope::Device
                let sem_none = self.get_u32_const(0); // Relaxed/None
                let res = self.b.alloc();
                if dxop == DXOP_ATOMIC_BIN_OP {
                    let bin_op = args
                        .get(2)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(0);
                    let new_vid = *args
                        .get(6)
                        .ok_or(ShaderBridgeError::Malformed("atomicBinOp missing newValue"))?;
                    let DxilVal::Scalar(nv_id, nv_s) = self.resolve_val(new_vid)? else {
                        return Err(ShaderBridgeError::Malformed(
                            "atomicBinOp non-scalar newValue",
                        ));
                    };
                    reject_u64_dxop(nv_s)?;
                    let nv_u = self.coerce_scalar(nv_id, nv_s, SpirvScalarTy::U32)?;
                    let spv_op = match bin_op {
                        0 => OP_ATOMIC_I_ADD,
                        1 => OP_ATOMIC_AND,
                        2 => OP_ATOMIC_OR,
                        3 => OP_ATOMIC_XOR,
                        4 => OP_ATOMIC_S_MIN,
                        5 => OP_ATOMIC_S_MAX,
                        6 => OP_ATOMIC_U_MIN,
                        7 => OP_ATOMIC_U_MAX,
                        8 => OP_ATOMIC_EXCHANGE,
                        _ => {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported dx.op.atomicBinOp operation",
                            ));
                        }
                    };
                    SpvBuilder::emit(
                        &mut self.b.body,
                        spv_op,
                        &[self.ty_u32, res, ptr, dev_scope, sem_none, nv_u],
                    );
                } else {
                    let cmp_vid = *args.get(5).ok_or(ShaderBridgeError::Malformed(
                        "atomicCompareExchange missing compareValue",
                    ))?;
                    let new_vid = *args.get(6).ok_or(ShaderBridgeError::Malformed(
                        "atomicCompareExchange missing newValue",
                    ))?;
                    let DxilVal::Scalar(cv_id, cv_s) = self.resolve_val(cmp_vid)? else {
                        return Err(ShaderBridgeError::Malformed(
                            "atomicCompareExchange non-scalar compareValue",
                        ));
                    };
                    let DxilVal::Scalar(nv_id, nv_s) = self.resolve_val(new_vid)? else {
                        return Err(ShaderBridgeError::Malformed(
                            "atomicCompareExchange non-scalar newValue",
                        ));
                    };
                    reject_u64_dxop(cv_s)?;
                    reject_u64_dxop(nv_s)?;
                    let cv_u = self.coerce_scalar(cv_id, cv_s, SpirvScalarTy::U32)?;
                    let nv_u = self.coerce_scalar(nv_id, nv_s, SpirvScalarTy::U32)?;
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[
                            self.ty_u32,
                            res,
                            ptr,
                            dev_scope,
                            sem_none,
                            sem_none,
                            nv_u,
                            cv_u,
                        ],
                    );
                }
                let ret_s = self.llvm_ty_to_scalar(*ty);
                reject_u64_dxop(ret_s)?;
                let final_id = self.coerce_scalar(res, SpirvScalarTy::U32, ret_s)?;
                self.vals.insert(*res_id, DxilVal::Scalar(final_id, ret_s));
            }
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported dx.op intrinsic in DXIL",
                ));
            }
        }
        Ok(())
    }
}
