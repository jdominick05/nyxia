use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::inline::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_call(
        &mut self,
        res_id: usize,
        ty: usize,
        callee: usize,
        args: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty, callee) = (&res_id, &ty, &callee);
        let cname = self.module.function_name(*callee).unwrap_or("");
        if let Some(kind) = console_global_store_kind(cname) {
            if *res_id != usize::MAX || args.len() != 5 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL",
                ));
            }
            if !self.use_psb64 {
                return Err(ShaderBridgeError::Malformed(
                    "PSB64 not enabled for console global store",
                ));
            }
            // args[0] is the intrinsic opcode; args[3] and args[4] are cache-policy operands,
            // validated as i32 and not interpreted. They are `undef` in the builds seen, whose
            // machine code sets no cache bit on these stores, so the stores stay plain.
            let addr_val = self.resolve_val(args[1])?;
            let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global store address must be i64",
                ));
            };
            let data_val = self.resolve_val(args[2])?;
            match kind {
                ConsoleGlobalStoreKind::Dword => {
                    let DxilVal::Scalar(val_id, val_s) = data_val else {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported console intrinsic signature in DXIL",
                        ));
                    };
                    if !matches!(val_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported console intrinsic signature in DXIL",
                        ));
                    }
                    let v_u = self.coerce_scalar(val_id, val_s, SpirvScalarTy::U32)?;
                    let (host_bda, _) = self.translate_guest_va_for_access(addr_uvec2, 4, true);
                    let ptr = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_BITCAST,
                        &[self.ptr_psb_u32, ptr, host_bda],
                    );
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_STORE,
                        &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                    );
                }
                ConsoleGlobalStoreKind::DwordX4 => {
                    let DxilVal::Aggregate(fields) = data_val else {
                        return Err(ShaderBridgeError::Malformed(
                            "console global store dwordx4 requires 4-field aggregate",
                        ));
                    };
                    if fields.len() != 4 {
                        return Err(ShaderBridgeError::Malformed(
                            "console global store dwordx4 requires 4-field aggregate",
                        ));
                    }
                    for (i, field) in fields.iter().enumerate() {
                        let DxilAggElem::Scalar(c_id, c_s) = *field else {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported console intrinsic signature in DXIL",
                            ));
                        };
                        if !matches!(c_s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "unsupported console intrinsic signature in DXIL",
                            ));
                        }
                        let v_u = self.coerce_scalar(c_id, c_s, SpirvScalarTy::U32)?;
                        let elem_addr = if i == 0 {
                            addr_uvec2
                        } else {
                            let off = self.get_u32_const((i * 4) as u32);
                            self.add_u64_offset(addr_uvec2, off)
                        };
                        let (host_bda, _) = self.translate_guest_va_for_access(elem_addr, 4, true);
                        let ptr = self.b.alloc();
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_BITCAST,
                            &[self.ptr_psb_u32, ptr, host_bda],
                        );
                        SpvBuilder::emit(
                            &mut self.b.body,
                            OP_STORE,
                            &[ptr, v_u, MEM_ACCESS_ALIGNED, 4],
                        );
                    }
                }
            }
            return Ok(());
        }
        if let Some(kind) = console_global_load_kind(cname) {
            if *res_id == usize::MAX || args.len() != 4 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported console intrinsic signature in DXIL",
                ));
            }
            if !self.use_psb64 {
                return Err(ShaderBridgeError::Malformed(
                    "PSB64 not enabled for console global load",
                ));
            }
            // args[0] is the intrinsic opcode; args[2] and args[3] are cache-policy operands,
            // validated as i32 and not interpreted: `undef` in the builds seen, plain loads.
            let addr_val = self.resolve_val(args[1])?;
            let DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64) = addr_val else {
                return Err(ShaderBridgeError::Malformed(
                    "console global load address must be i64",
                ));
            };
            let count = kind.dword_count();
            let mut words = Vec::with_capacity(count);
            for k in 0..count {
                let elem_addr = if k == 0 {
                    addr_uvec2
                } else {
                    let off = self.get_u32_const((k * 4) as u32);
                    self.add_u64_offset(addr_uvec2, off)
                };
                let (host_bda, _) = self.translate_guest_va_for_access(elem_addr, 4, false);
                let ptr = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_BITCAST,
                    &[self.ptr_psb_u32, ptr, host_bda],
                );
                let w_u32 = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_LOAD,
                    &[self.ty_u32, w_u32, ptr, MEM_ACCESS_ALIGNED, 4],
                );
                let w_i32 = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ty_i32, w_i32, w_u32]);
                words.push(w_i32);
            }
            let result = if count == 1 {
                DxilVal::Scalar(words[0], SpirvScalarTy::I32)
            } else {
                DxilVal::scalar_aggregate(
                    words
                        .into_iter()
                        .map(|id| (id, SpirvScalarTy::I32))
                        .collect(),
                )
            };
            self.vals.insert(*res_id, result);
            return Ok(());
        }
        if let Some(kind) = crate::dxil_console_alu::console_alu_kind(cname) {
            let mut ctx = crate::dxil_ops::DxilOpCtx {
                b: &mut self.b,
                emitted_caps: &mut self.emitted_caps,
                vals: &mut self.vals,
                u32_consts: &mut self.u32_consts,
                i32_consts: &mut self.i32_consts,
                f32_consts: &mut self.f32_consts,
                u64_consts: &mut self.u64_consts,
                iface_vars: &mut self.iface_vars,
                local_invocation_index_var: &mut self.local_invocation_index_var,
                subgroup_lane_var: &mut self.subgroup_lane_var,
                module: self.module,
                func: self.func,
                stage: self.module.header.stage,
                types: self.dxil_op_types,
            };
            crate::dxil_console_alu::emit_console_alu(&mut ctx, kind, *res_id, *ty, args)?;
            return Ok(());
        }
        if let Some(kind) = crate::dxil_console_mem::console_mem_kind(cname) {
            if matches!(
                kind,
                crate::dxil_console_mem::ConsoleMemIntrinsic::TypedLoadI32
            ) {
                let h_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("TypedLoad.i32 missing handle"))?;
                let h = self
                    .vals
                    .get(&h_vid)
                    .cloned()
                    .ok_or(ShaderBridgeError::Malformed("TypedLoad.i32 bad handle"))?;
                let (base_va, byte_size) = self.load_handle_base_va(&h, false)?;
                let h_access = h.mem_access();
                let (handle_kind, handle_stride) = match h {
                    DxilVal::Handle { kind, stride, .. }
                    | DxilVal::HeapHandle { kind, stride, .. } => (kind, stride),
                    _ => (0, 0),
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
                    handle_access: h_access,
                };
                crate::dxil_console_mem::emit_typed_load_i32(
                    &mut ctx,
                    *res_id,
                    args,
                    base_va,
                    byte_size,
                    handle_kind,
                    handle_stride,
                )?;
            } else {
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
                crate::dxil_console_mem::emit_console_mem_intrinsic(&mut ctx, kind, *res_id, args)?;
            }
            return Ok(());
        }
        if let Some(kind) = crate::dxil_ops::llvm_intrinsic_kind(cname) {
            let mut ctx = crate::dxil_ops::DxilOpCtx {
                b: &mut self.b,
                emitted_caps: &mut self.emitted_caps,
                vals: &mut self.vals,
                u32_consts: &mut self.u32_consts,
                i32_consts: &mut self.i32_consts,
                f32_consts: &mut self.f32_consts,
                u64_consts: &mut self.u64_consts,
                iface_vars: &mut self.iface_vars,
                local_invocation_index_var: &mut self.local_invocation_index_var,
                subgroup_lane_var: &mut self.subgroup_lane_var,
                module: self.module,
                func: self.func,
                stage: self.module.header.stage,
                types: self.dxil_op_types,
            };
            crate::dxil_ops::emit_llvm_intrinsic(&mut ctx, kind, *res_id, *ty, args)?;
            return Ok(());
        }
        if !cname.starts_with("dx.op.") {
            return Err(ShaderBridgeError::Malformed(
                "unresolved non-dx.op call after inlining",
            ));
        }
        let dxop = args
            .first()
            .and_then(|&a| self.get_const_u32(a))
            .ok_or(ShaderBridgeError::Malformed("dx.op call missing opcode"))?;
        match dxop {
            DXOP_LOAD_INPUT
            | DXOP_STORE_OUTPUT
            | DXOP_CREATE_HANDLE
            | DXOP_CREATE_HANDLE_FROM_BINDING
            | DXOP_CREATE_HANDLE_FROM_HEAP
            | DXOP_ANNOTATE_HANDLE
            | DXOP_CREATE_HANDLE_FOR_LIB
            | DXOP_CBUFFER_LOAD_LEGACY => {
                self.emit_dxop_handles_and_io(dxop, *res_id, *ty, cname, args)
            }
            DXOP_SAMPLE | DXOP_SAMPLE_LEVEL | DXOP_TEXTURE_LOAD | DXOP_TEXTURE_STORE => {
                self.emit_dxop_textures(dxop, *res_id, args)
            }
            DXOP_RAW_BUFFER_LOAD
            | DXOP_BUFFER_LOAD
            | DXOP_RAW_BUFFER_STORE
            | DXOP_BUFFER_STORE
            | DXOP_ATOMIC_BIN_OP
            | DXOP_ATOMIC_COMPARE_EXCHANGE => {
                self.emit_dxop_buffers_and_atomics(dxop, *res_id, *ty, cname, args)
            }
            _ => self.emit_dxop_wave_and_math(dxop, *res_id, *ty, args),
        }
    }
}
