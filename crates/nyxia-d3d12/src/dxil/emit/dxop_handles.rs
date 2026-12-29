use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_dxop_handles_and_io(
        &mut self,
        dxop: u32,
        res_id: usize,
        ty: usize,
        cname: &str,
        args: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty) = (&res_id, &ty);
        match dxop {
            DXOP_LOAD_INPUT => {
                let sig_id = args
                    .get(1)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let col = args
                    .get(3)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let reg = self
                    .container
                    .inputs
                    .get(sig_id as usize)
                    .map_or(sig_id, |e| e.register);
                let iv = *self
                    .input_vars
                    .get(&reg)
                    .ok_or(ShaderBridgeError::Malformed("undeclared DXIL input"))?;
                let dst_s = self.llvm_ty_to_scalar(*ty);
                reject_u64_dxop(dst_s)?;
                if self.scalar_input_regs.contains(&reg) {
                    let raw_u32 = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_u32, raw_u32, iv]);
                    let final_id = self.coerce_scalar(raw_u32, SpirvScalarTy::U32, dst_s)?;
                    self.vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                } else {
                    let vec = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_v4f32, vec, iv]);
                    let comp = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_f32, comp, vec, col],
                    );
                    let final_id = self.coerce_scalar(comp, SpirvScalarTy::F32, dst_s)?;
                    self.vals.insert(*res_id, DxilVal::Scalar(final_id, dst_s));
                }
            }
            DXOP_STORE_OUTPUT => {
                let sig_id = args
                    .get(1)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let col = args
                    .get(3)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let val_vid = *args
                    .get(4)
                    .ok_or(ShaderBridgeError::Malformed("storeOutput missing value"))?;
                let sv = self.resolve_val(val_vid)?;
                let DxilVal::Scalar(v_id, v_s) = sv else {
                    return Err(ShaderBridgeError::Malformed("storeOutput non-scalar"));
                };
                reject_u64_dxop(v_s)?;
                let f_val = self.coerce_scalar(v_id, v_s, SpirvScalarTy::F32)?;
                let reg = self
                    .container
                    .outputs
                    .get(sig_id as usize)
                    .map_or(sig_id, |e| e.register);
                let ov = *self
                    .output_vars
                    .get(&reg)
                    .ok_or(ShaderBridgeError::Malformed("undeclared DXIL output"))?;
                let col_const = self.get_u32_const(col);
                let ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_ACCESS_CHAIN,
                    &[self.ptr_out_f32, ptr, ov, col_const],
                );
                SpvBuilder::emit(&mut self.b.body, OP_STORE, &[ptr, f_val]);
            }
            DXOP_CREATE_HANDLE => {
                let class = args
                    .get(1)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0) as u8;
                let range_id = args
                    .get(2)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let (reg, space, stride, kind, coherent) = self
                    .module
                    .resources
                    .iter()
                    .find(|r| r.class == class && r.range_id == range_id)
                    .map_or((range_id, 0, 0, 0, false), |r| {
                        (r.register, r.space, r.stride, r.kind, r.globally_coherent)
                    });
                self.vals.insert(
                    *res_id,
                    DxilVal::Handle {
                        class,
                        register: reg,
                        space,
                        stride,
                        kind,
                        coherent,
                    },
                );
            }
            DXOP_CREATE_HANDLE_FROM_BINDING => {
                let bind_vid = args.get(1).copied().unwrap_or(0);
                let idx_vid = *args.get(2).ok_or(ShaderBridgeError::Malformed(
                    "createHandleFromBinding missing index",
                ))?;
                let idx = self
                    .get_const_u32(idx_vid)
                    .ok_or(ShaderBridgeError::UnsupportedDxil(
                        "dynamic index in createHandleFromBinding",
                    ))?;
                let (mut lower_bound, mut upper_bound, mut space, mut class) =
                    (0u32, u32::MAX, 0u32, 0u8);
                if let Some(LlvmConst::Aggregate(elems)) = self
                    .func
                    .consts
                    .get(&bind_vid)
                    .or_else(|| self.module.global_consts.get(&bind_vid))
                {
                    lower_bound = elems
                        .first()
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(0);
                    upper_bound = elems
                        .get(1)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(u32::MAX);
                    space = elems
                        .get(2)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(0);
                    class = elems
                        .get(3)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(0) as u8;
                }
                let register = idx;
                if register < lower_bound || (upper_bound != u32::MAX && register > upper_bound) {
                    return Err(ShaderBridgeError::Malformed(
                        "createHandleFromBinding index out of range",
                    ));
                }
                let (stride, kind, coherent) = self
                    .module
                    .resources
                    .iter()
                    .find(|r| {
                        r.class == class
                            && r.space == space
                            && register >= r.register
                            && register < r.register.saturating_add(r.count)
                    })
                    .map_or((0, 0, false), |r| (r.stride, r.kind, r.globally_coherent));
                self.vals.insert(
                    *res_id,
                    DxilVal::Handle {
                        class,
                        register,
                        space,
                        stride,
                        kind,
                        coherent,
                    },
                );
            }
            DXOP_CREATE_HANDLE_FROM_HEAP => {
                let idx_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                    "createHandleFromHeap missing index",
                ))?;
                let DxilVal::Scalar(idx_id, idx_s) = self.resolve_val(idx_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "createHandleFromHeap non-scalar index",
                    ));
                };
                reject_u64_dxop(idx_s)?;
                let index_id = self.coerce_scalar(idx_id, idx_s, SpirvScalarTy::U32)?;
                let is_sampler = args
                    .get(2)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0)
                    != 0;
                self.vals.insert(
                    *res_id,
                    DxilVal::HeapHandle {
                        index_id,
                        is_sampler,
                        class: if is_sampler { 3 } else { 0 },
                        stride: 0,
                        kind: 0,
                        coherent: false,
                    },
                );
            }
            DXOP_ANNOTATE_HANDLE => {
                let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                    "annotateHandle missing handle",
                ))?;
                let mut h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("annotateHandle bad handle"))?;
                if let Some(&props_vid) = args.get(2) {
                    if let Some(LlvmConst::Aggregate(elems)) = self
                        .func
                        .consts
                        .get(&props_vid)
                        .or_else(|| self.module.global_consts.get(&props_vid))
                    {
                        let word0 = elems
                            .first()
                            .and_then(|&a| self.get_const_u32(a))
                            .unwrap_or(0);
                        let word1 = elems
                            .get(1)
                            .and_then(|&a| self.get_const_u32(a))
                            .unwrap_or(0);
                        let res_kind = word0 & 0xFF;
                        // `IsGloballyCoherent` of the DXIL resource properties.
                        if (word0 & 0x4000) != 0
                            && let DxilVal::Handle {
                                ref mut coherent, ..
                            }
                            | DxilVal::HeapHandle {
                                ref mut coherent, ..
                            } = h
                        {
                            *coherent = true;
                        }
                        match h {
                            DxilVal::HeapHandle {
                                ref mut class,
                                ref mut stride,
                                ref mut kind,
                                ..
                            } => {
                                if (word0 & 0x1000) != 0 {
                                    *class = 1;
                                }
                                *kind = res_kind;
                                if res_kind == 12 && word1 > 0 {
                                    *stride = word1;
                                }
                            }
                            DxilVal::Handle {
                                ref mut stride,
                                ref mut kind,
                                ..
                            } => {
                                *kind = res_kind;
                                if res_kind == 12 && word1 > 0 {
                                    *stride = word1;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                self.vals.insert(*res_id, h);
            }
            DXOP_CREATE_HANDLE_FOR_LIB => {
                let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                    "createHandleForLib missing resource",
                ))?;
                if let Some(existing) = self.vals.get(&h_vid).cloned() {
                    self.vals.insert(*res_id, existing);
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "createHandleForLib requires library linking",
                    ));
                }
            }
            DXOP_CBUFFER_LOAD_LEGACY => {
                let h_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                    "cbufferLoadLegacy missing handle",
                ))?;
                let DxilVal::Handle {
                    register, space, ..
                } = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("cbufferLoadLegacy bad handle"))?
                else {
                    return Err(ShaderBridgeError::Malformed("expected handle"));
                };
                let cb_src = self.cbv_sources.get(&(register, space)).copied().ok_or(
                    ShaderBridgeError::Unsupported("CBV slot not mapped in root signature"),
                )?;
                enum CbvElemTy {
                    F32,
                    U32,
                    I64,
                }
                let elem_kind = if cname.ends_with(".f32") {
                    CbvElemTy::F32
                } else if cname.ends_with(".i32") || cname.ends_with(".u32") {
                    CbvElemTy::U32
                } else if cname.ends_with(".i64") {
                    match self.module.types.get(*ty) {
                        Some(LlvmType::Struct(fields))
                            if fields.len() == 2
                                && fields.iter().all(|&ft| {
                                    matches!(self.module.types.get(ft), Some(LlvmType::Integer(64)))
                                }) => {}
                        _ => {
                            return Err(ShaderBridgeError::Malformed(
                                "cbufferLoadLegacy.i64 result type mismatch",
                            ));
                        }
                    }
                    CbvElemTy::I64
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported cbufferLoadLegacy element type in DXIL",
                    ));
                };
                let reg_idx_vid = *args.get(2).ok_or(ShaderBridgeError::Malformed(
                    "cbufferLoadLegacy missing regIndex",
                ))?;
                match cb_src {
                    CbvSource::Buffer(buf_src) => {
                        let (cb_base, cb_byte_size) = self.load_buffer_base_va(buf_src);
                        let (ptr_ty, vec_ty, elem_ty, elem_zero) = match elem_kind {
                            CbvElemTy::F32 => {
                                (self.ptr_psb_v4f32, self.ty_v4f32, self.ty_f32, self.c_f32_0)
                            }
                            CbvElemTy::U32 | CbvElemTy::I64 => {
                                (self.ptr_psb_v4u32, self.ty_v4u32, self.ty_u32, self.c_u32_0)
                            }
                        };
                        let zero_vec = if let Some(&cached) = self.null_consts.get(&vec_ty) {
                            cached
                        } else {
                            let id = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.types_consts,
                                OP_CONSTANT_COMPOSITE,
                                &[vec_ty, id, elem_zero, elem_zero, elem_zero, elem_zero],
                            );
                            self.null_consts.insert(vec_ty, id);
                            id
                        };
                        let c_16 = self.get_u32_const(16);
                        let carry_ty = self.ensure_carry_struct();
                        let ty_bool = self.ty_bool;
                        let ty_u32 = self.ty_u32;
                        let ty_v2u32 = self.ty_v2u32;
                        let vec = if let Some(reg_idx) = self.get_const_u32(reg_idx_vid) {
                            let byte_off_u64 = u64::from(reg_idx) << 4;
                            if byte_off_u64 > u64::from(u32::MAX - 16) {
                                zero_vec
                            } else {
                                let byte_off = byte_off_u64 as u32;
                                let byte_off_c = self.get_u32_const(byte_off);
                                let cond = crate::dxil_console_mem::emit_bounds_check_cond(
                                    &mut self.b,
                                    ty_bool,
                                    ty_u32,
                                    cb_byte_size,
                                    byte_off_c,
                                    c_16,
                                    None,
                                );
                                crate::dxil_console_mem::emit_psb_guarded_value(
                                    &mut self.b,
                                    &mut self.cur_block_lbl,
                                    cond,
                                    vec_ty,
                                    zero_vec,
                                    |b, _| {
                                        let elem_addr = if byte_off == 0 {
                                            cb_base
                                        } else {
                                            crate::dxil_console_mem::add_u64_offset_raw(
                                                b, ty_u32, ty_v2u32, carry_ty, cb_base, byte_off_c,
                                            )
                                        };
                                        let elem_ptr = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_BITCAST,
                                            &[ptr_ty, elem_ptr, elem_addr],
                                        );
                                        let loaded = b.alloc();
                                        SpvBuilder::emit(
                                            &mut b.body,
                                            OP_LOAD,
                                            &[vec_ty, loaded, elem_ptr, MEM_ACCESS_ALIGNED, 16],
                                        );
                                        loaded
                                    },
                                )
                            }
                        } else {
                            let DxilVal::Scalar(reg_raw, reg_s) = self.resolve_val(reg_idx_vid)?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "cbufferLoadLegacy non-scalar regIndex",
                                ));
                            };
                            reject_u64_dxop(reg_s)?;
                            let reg_u = self.coerce_scalar(reg_raw, reg_s, SpirvScalarTy::U32)?;
                            let c_4 = self.get_u32_const(4);
                            let c_28 = self.get_u32_const(28);
                            let off_lo = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[ty_u32, off_lo, reg_u, c_4],
                            );
                            let off_hi = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[ty_u32, off_hi, reg_u, c_28],
                            );
                            let hi_is_zero = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_I_EQUAL,
                                &[ty_bool, hi_is_zero, off_hi, self.c_u32_0],
                            );
                            let cond = crate::dxil_console_mem::emit_bounds_check_cond(
                                &mut self.b,
                                ty_bool,
                                ty_u32,
                                cb_byte_size,
                                off_lo,
                                c_16,
                                Some(hi_is_zero),
                            );
                            crate::dxil_console_mem::emit_psb_guarded_value(
                                &mut self.b,
                                &mut self.cur_block_lbl,
                                cond,
                                vec_ty,
                                zero_vec,
                                |b, _| {
                                    let elem_addr = crate::dxil_console_mem::add_u64_offset_raw(
                                        b, ty_u32, ty_v2u32, carry_ty, cb_base, off_lo,
                                    );
                                    let elem_ptr = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_BITCAST,
                                        &[ptr_ty, elem_ptr, elem_addr],
                                    );
                                    let loaded = b.alloc();
                                    SpvBuilder::emit(
                                        &mut b.body,
                                        OP_LOAD,
                                        &[vec_ty, loaded, elem_ptr, MEM_ACCESS_ALIGNED, 16],
                                    );
                                    loaded
                                },
                            )
                        };
                        let mut raw = [0u32; 4];
                        for (ch, slot) in raw.iter_mut().enumerate() {
                            let c = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_COMPOSITE_EXTRACT,
                                &[elem_ty, c, vec, ch as u32],
                            );
                            *slot = c;
                        }
                        let fields = match elem_kind {
                            CbvElemTy::F32 => {
                                raw.into_iter().map(|c| (c, SpirvScalarTy::F32)).collect()
                            }
                            CbvElemTy::U32 => {
                                raw.into_iter().map(|c| (c, SpirvScalarTy::U32)).collect()
                            }
                            CbvElemTy::I64 => vec![
                                (self.pack_u64(raw[0], raw[1]), SpirvScalarTy::U64),
                                (self.pack_u64(raw[2], raw[3]), SpirvScalarTy::U64),
                            ],
                        };
                        self.vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                    }
                    CbvSource::Constants {
                        base_member_idx,
                        dword_count,
                    } => {
                        let mut dwords = [self.c_u32_0; 4];
                        if let Some(reg_idx) = self.get_const_u32(reg_idx_vid) {
                            let row_base = reg_idx.checked_mul(4);
                            for (d_off, slot) in dwords.iter_mut().enumerate() {
                                let dword_idx =
                                    row_base.and_then(|rb| rb.checked_add(d_off as u32));
                                if let Some(d) = dword_idx.filter(|&d| d < dword_count) {
                                    let p_ty = self.ensure_ptr_pc_u32();
                                    let m_c =
                                        self.get_u32_const((base_member_idx + d as usize) as u32);
                                    let ptr = self.b.alloc();
                                    SpvBuilder::emit(
                                        &mut self.b.body,
                                        OP_ACCESS_CHAIN,
                                        &[p_ty, ptr, self.var_pc, m_c],
                                    );
                                    let val = self.b.alloc();
                                    SpvBuilder::emit(
                                        &mut self.b.body,
                                        OP_LOAD,
                                        &[self.ty_u32, val, ptr],
                                    );
                                    *slot = val;
                                }
                            }
                        } else {
                            let DxilVal::Scalar(reg_raw, reg_s) = self.resolve_val(reg_idx_vid)?
                            else {
                                return Err(ShaderBridgeError::Malformed(
                                    "cbufferLoadLegacy non-scalar regIndex",
                                ));
                            };
                            reject_u64_dxop(reg_s)?;
                            let reg_u = self.coerce_scalar(reg_raw, reg_s, SpirvScalarTy::U32)?;
                            let row_count = dword_count.div_ceil(4);
                            if row_count > 0 {
                                let mut row_eq = Vec::with_capacity(row_count as usize);
                                for row in 0..row_count {
                                    let r_c = self.get_u32_const(row);
                                    let eq = self.b.alloc();
                                    SpvBuilder::emit(
                                        &mut self.b.body,
                                        OP_I_EQUAL,
                                        &[self.ty_bool, eq, reg_u, r_c],
                                    );
                                    row_eq.push(eq);
                                }
                                for (d_off, slot) in dwords.iter_mut().enumerate() {
                                    let mut acc = self.c_u32_0;
                                    for (row, &eq) in row_eq.iter().enumerate() {
                                        let d = (row as u32) * 4 + d_off as u32;
                                        if d >= dword_count {
                                            continue;
                                        }
                                        let p_ty = self.ensure_ptr_pc_u32();
                                        let m_c = self
                                            .get_u32_const((base_member_idx + d as usize) as u32);
                                        let ptr = self.b.alloc();
                                        SpvBuilder::emit(
                                            &mut self.b.body,
                                            OP_ACCESS_CHAIN,
                                            &[p_ty, ptr, self.var_pc, m_c],
                                        );
                                        let val = self.b.alloc();
                                        SpvBuilder::emit(
                                            &mut self.b.body,
                                            OP_LOAD,
                                            &[self.ty_u32, val, ptr],
                                        );
                                        let sel = self.b.alloc();
                                        SpvBuilder::emit(
                                            &mut self.b.body,
                                            OP_SELECT,
                                            &[self.ty_u32, sel, eq, val, acc],
                                        );
                                        acc = sel;
                                    }
                                    *slot = acc;
                                }
                            }
                        }
                        let fields = match elem_kind {
                            CbvElemTy::F32 => {
                                let mut f = Vec::with_capacity(4);
                                for w in dwords {
                                    if w == self.c_u32_0 {
                                        f.push((self.c_f32_0, SpirvScalarTy::F32));
                                    } else {
                                        let fv = self.b.alloc();
                                        SpvBuilder::emit(
                                            &mut self.b.body,
                                            OP_BITCAST,
                                            &[self.ty_f32, fv, w],
                                        );
                                        f.push((fv, SpirvScalarTy::F32));
                                    }
                                }
                                f
                            }
                            CbvElemTy::U32 => dwords
                                .into_iter()
                                .map(|w| (w, SpirvScalarTy::U32))
                                .collect(),
                            CbvElemTy::I64 => {
                                let mut f = Vec::with_capacity(2);
                                for lane in 0..2 {
                                    let lo = dwords[lane * 2];
                                    let hi = dwords[lane * 2 + 1];
                                    let packed = if lo == self.c_u32_0 && hi == self.c_u32_0 {
                                        self.c_v2u32_0
                                    } else {
                                        self.pack_u64(lo, hi)
                                    };
                                    f.push((packed, SpirvScalarTy::U64));
                                }
                                f
                            }
                        };
                        self.vals.insert(*res_id, DxilVal::scalar_aggregate(fields));
                    }
                }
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
