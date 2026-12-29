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
                let (base_va, byte_size) = self.load_handle_base_va(&h, false)?;
                let handle_access = h.mem_access();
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
                let carry_ty = self.ensure_carry_struct();
                let (byte_off, extra_ok) =
                    if dxop == DXOP_RAW_BUFFER_LOAD || handle_kind == 11 || handle_stride > 0 {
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
                        let (scaled, mul_ok) = if handle_kind != 11 && handle_stride > 0 {
                            let sc = self.get_u32_const(handle_stride);
                            let (lo, ok) = crate::dxil_console_mem::emit_u32_mul_checked(
                                &mut self.b,
                                self.ty_bool,
                                self.ty_u32,
                                carry_ty,
                                self.c_u32_0,
                                idx_u,
                                sc,
                            );
                            (lo, Some(ok))
                        } else {
                            (idx_u, None)
                        };
                        if elem_is_undef {
                            (scaled, mul_ok)
                        } else {
                            let DxilVal::Scalar(e_id, e_s) =
                                self.resolve_val(elem_off_vid.unwrap())?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "rawBufferLoad non-scalar elementOffset",
                                ));
                            };
                            reject_u64_dxop(e_s)?;
                            let e_u = self.coerce_scalar(e_id, e_s, SpirvScalarTy::U32)?;
                            let (total, add_ok) = crate::dxil_console_mem::emit_u32_add_checked(
                                &mut self.b,
                                self.ty_bool,
                                self.ty_u32,
                                carry_ty,
                                self.c_u32_0,
                                scaled,
                                e_u,
                            );
                            let ok = match mul_ok {
                                Some(m) => {
                                    let both = self.b.alloc();
                                    SpvBuilder::emit(
                                        &mut self.b.body,
                                        OP_LOGICAL_AND,
                                        &[self.ty_bool, both, m, add_ok],
                                    );
                                    both
                                }
                                None => add_ok,
                            };
                            (total, Some(ok))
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
                        handle_access,
                    };
                    let loaded = crate::dxil_console_mem::emit_raw_buffer_load(
                        &mut ctx, elem_kind, *ty, args, base_va, byte_size, byte_off, extra_ok,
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
                    let ty_bool = self.ty_bool;
                    let ty_u32 = self.ty_u32;
                    let ty_v2u32 = self.ty_v2u32;
                    let mut fields = Vec::with_capacity(5);
                    for ch in 0..4u32 {
                        let ch_off_c = if ch == 0 {
                            0
                        } else {
                            self.get_u32_const(ch * 4)
                        };
                        let access_bytes_c = self.get_u32_const(ch * 4 + 4);
                        let cond = crate::dxil_console_mem::emit_bounds_check_cond(
                            &mut self.b,
                            ty_bool,
                            ty_u32,
                            byte_size,
                            byte_off,
                            access_bytes_c,
                            extra_ok,
                        );
                        let loaded = crate::dxil_console_mem::emit_psb_guarded_value(
                            &mut self.b,
                            &mut self.cur_block_lbl,
                            cond,
                            elem_ty,
                            zero_id,
                            |b, _| {
                                let off = if ch == 0 {
                                    byte_off
                                } else {
                                    let total_off = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_ADD,
                                        &[ty_u32, total_off, byte_off, ch_off_c],
                                    );
                                    total_off
                                };
                                let addr = crate::dxil_console_mem::add_u64_offset_raw(
                                    b, ty_u32, ty_v2u32, carry_ty, base_va, off,
                                );
                                let elem_ptr = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITCAST,
                                    &[ptr_ty, elem_ptr, addr],
                                );
                                let v = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_LOAD,
                                    &[elem_ty, v, elem_ptr, handle_access, 4],
                                );
                                v
                            },
                        );
                        fields.push((loaded, scalar_ty));
                    }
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
                let (base_va, byte_size) = self.load_handle_base_va(&h, true)?;
                let handle_access = h.mem_access();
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
                let carry_ty = self.ensure_carry_struct();
                let (base_byte_off, extra_ok) =
                    if dxop == DXOP_RAW_BUFFER_STORE || handle_kind == 11 || handle_stride > 0 {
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
                        let (scaled, mul_ok) = if handle_kind != 11 && handle_stride > 0 {
                            let sc = self.get_u32_const(handle_stride);
                            let (lo, ok) = crate::dxil_console_mem::emit_u32_mul_checked(
                                &mut self.b,
                                self.ty_bool,
                                self.ty_u32,
                                carry_ty,
                                self.c_u32_0,
                                idx_u,
                                sc,
                            );
                            (lo, Some(ok))
                        } else {
                            (idx_u, None)
                        };
                        if elem_is_undef {
                            (scaled, mul_ok)
                        } else {
                            let DxilVal::Scalar(e_id, e_s) =
                                self.resolve_val(elem_off_vid.unwrap())?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "rawBufferStore non-scalar elementOffset",
                                ));
                            };
                            reject_u64_dxop(e_s)?;
                            let e_u = self.coerce_scalar(e_id, e_s, SpirvScalarTy::U32)?;
                            let (total, add_ok) = crate::dxil_console_mem::emit_u32_add_checked(
                                &mut self.b,
                                self.ty_bool,
                                self.ty_u32,
                                carry_ty,
                                self.c_u32_0,
                                scaled,
                                e_u,
                            );
                            let ok = match mul_ok {
                                Some(m) => {
                                    let both = self.b.alloc();
                                    SpvBuilder::emit(
                                        &mut self.b.body,
                                        OP_LOGICAL_AND,
                                        &[self.ty_bool, both, m, add_ok],
                                    );
                                    both
                                }
                                None => add_ok,
                            };
                            (total, Some(ok))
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
                        handle_access,
                    };
                    crate::dxil_console_mem::emit_raw_buffer_store(
                        &mut ctx,
                        elem_kind,
                        args,
                        base_va,
                        byte_size,
                        base_byte_off,
                        extra_ok,
                    )?;
                } else {
                    let mask = args
                        .get(8)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(1);
                    let ty_bool = self.ty_bool;
                    let ty_u32 = self.ty_u32;
                    let ty_v2u32 = self.ty_v2u32;
                    let ptr_psb_u32 = self.ptr_psb_u32;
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
                        let ch_off_c = if ch == 0 {
                            0
                        } else {
                            self.get_u32_const(ch * 4)
                        };
                        let access_bytes_c = self.get_u32_const(ch * 4 + 4);
                        let cond = crate::dxil_console_mem::emit_bounds_check_cond(
                            &mut self.b,
                            ty_bool,
                            ty_u32,
                            byte_size,
                            base_byte_off,
                            access_bytes_c,
                            extra_ok,
                        );
                        crate::dxil_console_mem::emit_psb_guarded_void(
                            &mut self.b,
                            &mut self.cur_block_lbl,
                            cond,
                            |b, _| {
                                let off = if ch == 0 {
                                    base_byte_off
                                } else {
                                    let total_off = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_I_ADD,
                                        &[ty_u32, total_off, base_byte_off, ch_off_c],
                                    );
                                    total_off
                                };
                                let addr = crate::dxil_console_mem::add_u64_offset_raw(
                                    b, ty_u32, ty_v2u32, carry_ty, base_va, off,
                                );
                                let ptr = b.alloc();
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_BITCAST,
                                    &[ptr_psb_u32, ptr, addr],
                                );
                                SpvBuilder::emit(
                                    &mut b.body,
                                    OP_STORE,
                                    &[ptr, v_u, handle_access, 4],
                                );
                            },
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
                let (base_va, byte_size) = self.load_handle_base_va(&h, true)?;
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
                let carry_ty = self.ensure_carry_struct();
                let (byte_off, extra_ok) = if handle_kind == 11 {
                    // RawBuffer (RWByteAddressBuffer): coord0 is already byte offset
                    (c0_u, None)
                } else if handle_stride > 0 {
                    // StructuredBuffer: coord0 * stride + coord1
                    let sc = self.get_u32_const(handle_stride);
                    let (scaled, mul_ok) = crate::dxil_console_mem::emit_u32_mul_checked(
                        &mut self.b,
                        self.ty_bool,
                        self.ty_u32,
                        carry_ty,
                        self.c_u32_0,
                        c0_u,
                        sc,
                    );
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
                        (scaled, Some(mul_ok))
                    } else {
                        let DxilVal::Scalar(c1_id, c1_s) = self.resolve_val(coord1_vid.unwrap())?
                        else {
                            return Err(ShaderBridgeError::Malformed("atomicOp non-scalar coord1"));
                        };
                        reject_u64_dxop(c1_s)?;
                        let c1_u = self.coerce_scalar(c1_id, c1_s, SpirvScalarTy::U32)?;
                        let (total, add_ok) = crate::dxil_console_mem::emit_u32_add_checked(
                            &mut self.b,
                            self.ty_bool,
                            self.ty_u32,
                            carry_ty,
                            self.c_u32_0,
                            scaled,
                            c1_u,
                        );
                        let both = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_LOGICAL_AND,
                            &[self.ty_bool, both, mul_ok, add_ok],
                        );
                        (total, Some(both))
                    }
                } else {
                    // TypedBuffer (RWBuffer<uint>): element index * 4
                    let c4 = self.get_u32_const(4);
                    let (off, mul_ok) = crate::dxil_console_mem::emit_u32_mul_checked(
                        &mut self.b,
                        self.ty_bool,
                        self.ty_u32,
                        carry_ty,
                        self.c_u32_0,
                        c0_u,
                        c4,
                    );
                    (off, Some(mul_ok))
                };
                let dev_scope = self.get_u32_const(1); // Scope::Device
                // A shader with `globallycoherent` UAVs hands data between invocations through
                // these atomics. The machine issues memory operations in order around them; here
                // that takes acquire and release over UAV memory (buffers and images).
                let (sem, sem_unequal) = if h.mem_access() & MEM_ACCESS_VOLATILE != 0
                    || self.module.resources.iter().any(|r| r.globally_coherent)
                {
                    // AcquireRelease, and Acquire for a failed compare.
                    (0x8 | 0x40 | 0x800, 0x2 | 0x40 | 0x800)
                } else {
                    (0, 0) // Relaxed
                };
                let sem = self.get_u32_const(sem);
                let sem_unequal = self.get_u32_const(sem_unequal);
                let access_bytes_c = self.get_u32_const(4);
                let cond = crate::dxil_console_mem::emit_bounds_check_cond(
                    &mut self.b,
                    self.ty_bool,
                    self.ty_u32,
                    byte_size,
                    byte_off,
                    access_bytes_c,
                    extra_ok,
                );
                let ty_u32 = self.ty_u32;
                let ty_v2u32 = self.ty_v2u32;
                let ptr_psb_u32 = self.ptr_psb_u32;
                let res = if dxop == DXOP_ATOMIC_BIN_OP {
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
                    crate::dxil_console_mem::emit_psb_guarded_value(
                        &mut self.b,
                        &mut self.cur_block_lbl,
                        cond,
                        ty_u32,
                        self.c_u32_0,
                        |b, _| {
                            let addr = crate::dxil_console_mem::add_u64_offset_raw(
                                b, ty_u32, ty_v2u32, carry_ty, base_va, byte_off,
                            );
                            let ptr = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, ptr, addr]);
                            let out = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                spv_op,
                                &[ty_u32, out, ptr, dev_scope, sem, nv_u],
                            );
                            out
                        },
                    )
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
                    crate::dxil_console_mem::emit_psb_guarded_value(
                        &mut self.b,
                        &mut self.cur_block_lbl,
                        cond,
                        ty_u32,
                        self.c_u32_0,
                        |b, _| {
                            let addr = crate::dxil_console_mem::add_u64_offset_raw(
                                b, ty_u32, ty_v2u32, carry_ty, base_va, byte_off,
                            );
                            let ptr = b.alloc();
                            SpvBuilder::emit(&mut b.body, OP_BITCAST, &[ptr_psb_u32, ptr, addr]);
                            let out = b.alloc();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ATOMIC_COMPARE_EXCHANGE,
                                &[ty_u32, out, ptr, dev_scope, sem, sem_unequal, nv_u, cv_u],
                            );
                            out
                        },
                    )
                };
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
