use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use crate::dxbc::{DxbcContainer, SpvBuilder};
use crate::dxil_cfg::NormalizedCfgMeta;
use crate::root_sig::NyrsRootSignature;
use crate::shader::ShaderBridgeError;

use super::cfg::DxilCfg;
use super::ir::{DxilModule, LlvmFunction, LlvmInst, PrivateGlobalInfo};
use super::values::{BufferSource, CbvSource, DxilVal, SamplerSource, SpirvScalarTy};

mod alu;
mod calls;
mod cast_agg;
mod cfg_emit;
mod descriptors;
mod dxop_buffers;
mod dxop_handles;
mod dxop_textures;
mod dxop_wave_math;
mod helpers;
mod memory;
mod setup;
mod va_translate;

#[cfg(test)]
pub(super) use descriptors::{
    build_root_block, build_root_block_with_va_table, populate_root_table_push_sources,
};

pub(super) struct DxilEmitter<'a, 'b> {
    pub(super) container: &'a DxbcContainer<'b>,
    pub(super) module: &'a DxilModule,
    pub(super) func: &'a LlvmFunction,
    pub(super) cfg: DxilCfg,

    pub(super) b: SpvBuilder,
    pub(super) emitted_caps: HashSet<u32>,
    pub(super) glsl_ext: u32,

    pub(super) ty_void: u32,
    pub(super) ty_bool: u32,
    pub(super) ty_u32: u32,
    pub(super) ty_i32: u32,
    pub(super) ty_f32: u32,
    pub(super) ty_v2u32: u32,
    pub(super) ty_v2i32: u32,
    pub(super) ty_v3u32: u32,
    pub(super) ty_v4u32: u32,
    pub(super) ty_v2f32: u32,
    pub(super) ty_v3f32: u32,
    pub(super) ty_v4f32: u32,

    pub(super) ptr_out_f32: u32,
    pub(super) ptr_in_f32: u32,
    pub(super) ptr_in_u32: u32,

    pub(super) c_u32_0: u32,
    pub(super) c_i32_0: u32,
    pub(super) c_f32_0: u32,
    pub(super) c_f32_1: u32,
    pub(super) c_bool_false: u32,
    pub(super) c_v2u32_0: u32,

    pub(super) iface_vars: Vec<u32>,
    pub(super) input_vars: HashMap<u32, u32>,
    pub(super) scalar_input_regs: HashSet<u32>,
    pub(super) output_vars: HashMap<u32, u32>,
    pub(super) tid_var: Option<u32>,
    pub(super) gid_var: Option<u32>,
    pub(super) gtid_var: Option<u32>,

    pub(super) use_psb64: bool,
    pub(super) ptr_psb_v4u32: u32,
    pub(super) ptr_psb_v4f32: u32,
    pub(super) ptr_psb_u32: u32,
    pub(super) ptr_psb_f32: u32,
    pub(super) ty_carry_struct: Cell<Option<u32>>,

    pub(super) ty_img2d: u32,
    pub(super) ty_sampler: u32,
    pub(super) ty_sampled_img: u32,
    pub(super) images_arr_var: Option<u32>,
    pub(super) ptr_uc_img2d: u32,
    pub(super) samplers_arr_var: Option<u32>,
    pub(super) ptr_uc_sampler: u32,
    pub(super) uav_images_arr_var: Option<u32>,
    /// `uav_images_arr_var` carries the `Coherent` decoration.
    pub(super) uav_images_coherent: bool,
    pub(super) ptr_uc_uav_img2d: u32,
    pub(super) ty_uav_img2d: u32,

    pub(super) cbv_sources: HashMap<(u32, u32), CbvSource>,
    pub(super) srv_sources: HashMap<(u32, u32), BufferSource>,
    pub(super) uav_sources: HashMap<(u32, u32), BufferSource>,
    pub(super) sampler_sources: HashMap<(u32, u32), SamplerSource>,
    pub(super) resource_heap_member: Option<usize>,
    pub(super) sampler_heap_member: Option<usize>,
    pub(super) ptr_pc_v2u32: u32,
    pub(super) ptr_pc_v4u32: u32,
    pub(super) ptr_pc_u32: Option<u32>,
    pub(super) var_pc: u32,
    pub(super) va_helper: Option<va_translate::VaTranslateHelperInfo>,
    pub(super) va_helper_words: Vec<u32>,
    pub(super) va_callsite_words: usize,
    pub(super) va_pass_started: Option<std::time::Instant>,

    pub(super) main_fn: u32,
    pub(super) exec_model: u32,
    pub(super) fn_header: Vec<u32>,
    pub(super) bb_lbls: Vec<u32>,
    pub(super) loop_hdr_body_lbl: HashMap<usize, u32>,
    pub(super) synth_lbls: Vec<u32>,
    pub(super) bb_exit_lbl: HashMap<usize, u32>,
    pub(super) cur_block_lbl: u32,

    pub(super) u32_consts: HashMap<u32, u32>,
    pub(super) i32_consts: HashMap<i32, u32>,
    pub(super) f32_consts: HashMap<u32, u32>,
    pub(super) u64_consts: HashMap<u64, u32>,
    pub(super) vals: HashMap<usize, DxilVal>,
    pub(super) dxil_op_types: crate::dxil_ops::DxilOpTypes,
    pub(super) console_mem_types: crate::dxil_console_mem::ConsoleMemTypes,

    pub(super) gep_targets: HashMap<usize, (usize, Vec<usize>)>,
    pub(super) global_spv_arrays: HashMap<usize, PrivateGlobalInfo>,
    pub(super) c_bool_true: Option<u32>,
    pub(super) null_consts: HashMap<u32, u32>,
    pub(super) priv_arr_tys: HashMap<(u32, u32), u32>,
    pub(super) workgroup_vars: HashMap<usize, (u32, u32, SpirvScalarTy, Option<u32>)>,
    pub(super) fn_allocas: Vec<u32>,
    pub(super) ptr_sc_scalar_tys: HashMap<(u32, SpirvScalarTy), u32>,
    pub(super) fn_array_tys: HashMap<(SpirvScalarTy, u32), (u32, u32)>,
    pub(super) subgroup_lane_var: Option<u32>,
    pub(super) subgroup_size_var: Option<u32>,
    pub(super) local_invocation_index_var: Option<u32>,

    pub(super) bb_phis: Vec<Vec<u32>>,
    pub(super) bb_hdr_term: Vec<Vec<u32>>,
    pub(super) bb_insts: Vec<Vec<u32>>,
    pub(super) bb_term: Vec<Vec<u32>>,
    pub(super) pending_phis: Vec<(usize, u32, SpirvScalarTy, &'a Vec<(usize, usize)>)>,
}

impl<'a, 'b> DxilEmitter<'a, 'b> {
    fn emit_blocks(&mut self) -> Result<(), ShaderBridgeError> {
        let func = self.func;
        let rpo = self.cfg.rpo.clone();
        for bb in rpo {
            self.b.body.clear();
            let initial_block_lbl = self
                .loop_hdr_body_lbl
                .get(&bb)
                .copied()
                .unwrap_or(self.bb_lbls[bb]);
            self.cur_block_lbl = initial_block_lbl;
            let mut terminated = false;
            for inst in &func.blocks[bb] {
                match inst {
                    LlvmInst::BinOp {
                        res_id,
                        ty,
                        lhs,
                        rhs,
                        opcode,
                    } => {
                        self.emit_binop(*res_id, *ty, *lhs, *rhs, *opcode)?;
                    }
                    LlvmInst::Cast {
                        res_id,
                        ty,
                        val,
                        opcode,
                    } => {
                        self.emit_cast(*res_id, *ty, *val, *opcode)?;
                    }
                    LlvmInst::Cmp {
                        res_id,
                        lhs,
                        rhs,
                        pred,
                    } => {
                        self.emit_cmp(*res_id, *lhs, *rhs, *pred)?;
                    }
                    LlvmInst::Select {
                        res_id,
                        ty,
                        cond,
                        t_val,
                        f_val,
                    } => {
                        self.emit_select(*res_id, *ty, *cond, *t_val, *f_val)?;
                    }
                    LlvmInst::ExtractVal {
                        res_id,
                        agg,
                        indices,
                    } => {
                        self.emit_extract_val(*res_id, *agg, indices)?;
                    }
                    LlvmInst::InsertVal {
                        res_id,
                        agg_ty: _,
                        agg,
                        val,
                        indices,
                    } => {
                        self.emit_insert_val(*res_id, *agg, *val, indices)?;
                    }
                    LlvmInst::Alloca { res_id, elem_ty } => {
                        self.emit_alloca(*res_id, *elem_ty)?;
                    }
                    LlvmInst::Gep {
                        res_id,
                        ptr,
                        indices,
                    } => {
                        self.emit_gep(*res_id, *ptr, indices)?;
                    }
                    LlvmInst::Load { res_id, ty, ptr } => {
                        self.emit_load(*res_id, *ty, *ptr)?;
                    }
                    LlvmInst::Store { ptr, val } => {
                        self.emit_store(*ptr, *val)?;
                    }
                    LlvmInst::AtomicRmw {
                        res_id,
                        ty,
                        ptr,
                        val,
                        op_code,
                        ordering,
                        ..
                    } => {
                        self.emit_atomic_rmw(*res_id, *ty, *ptr, *val, *op_code, *ordering)?;
                    }
                    LlvmInst::Call {
                        res_id,
                        ty,
                        callee,
                        args,
                        ..
                    } => {
                        self.emit_call(*res_id, *ty, *callee, args)?;
                    }
                    LlvmInst::Phi { .. } => {}
                    term @ (LlvmInst::Br { .. }
                    | LlvmInst::BrCond { .. }
                    | LlvmInst::Unreachable
                    | LlvmInst::Switch { .. }
                    | LlvmInst::UnsupportedTerminator(_)
                    | LlvmInst::AuditPlaceholder { .. }
                    | LlvmInst::Ret(_)) => {
                        terminated = self.emit_terminator(bb, term)?;
                    }
                }
            }
            self.finish_block(bb, initial_block_lbl, terminated);
        }
        Ok(())
    }
}

pub(super) fn emit_dxil_spirv(
    container: &DxbcContainer<'_>,
    module: &DxilModule,
    func: &LlvmFunction,
    cfg_meta: &NormalizedCfgMeta,
    root_sig: Option<&NyrsRootSignature>,
    telemetry_tag: Option<u32>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    let mut emitter =
        DxilEmitter::init(container, module, func, cfg_meta, root_sig, telemetry_tag)?;
    emitter.verify_ssa_dominance()?;
    emitter.preallocate_phis();
    emitter.emit_blocks()?;
    let synth_phis = emitter.resolve_phis()?;
    Ok(emitter.assemble_module(&synth_phis))
}
