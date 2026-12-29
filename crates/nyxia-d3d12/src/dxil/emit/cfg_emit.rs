use std::collections::HashMap;

use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::cfg::NodeId;
use super::super::consts::*;
use super::super::inline::instruction_result_id;
use super::super::ir::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn node_lbl(&self, node: NodeId) -> u32 {
        match node {
            NodeId::Real(bb) => self.bb_lbls[bb],
            NodeId::Synth(si) => self.synth_lbls[si],
        }
    }

    pub(super) fn outgoing_lbl(&self, node: NodeId) -> u32 {
        match node {
            NodeId::Real(bb) => self
                .bb_exit_lbl
                .get(&bb)
                .copied()
                .or_else(|| self.loop_hdr_body_lbl.get(&bb).copied())
                .unwrap_or(self.bb_lbls[bb]),
            NodeId::Synth(si) => self.synth_lbls[si],
        }
    }

    pub(super) fn verify_ssa_dominance(&self) -> Result<(), ShaderBridgeError> {
        {
            let mut def_loc: HashMap<usize, (usize, usize)> = HashMap::new();
            for &bb in &self.cfg.rpo {
                for (inst_idx, inst) in self.func.blocks[bb].iter().enumerate() {
                    if let Some(res_id) = instruction_result_id(inst) {
                        def_loc.insert(res_id, (bb, inst_idx));
                    }
                }
            }
            let check_use =
                |vid: usize, use_bb: usize, use_idx: usize| -> Result<(), ShaderBridgeError> {
                    if let Some(&(def_bb, def_idx)) = def_loc.get(&vid) {
                        let ok = if def_bb == use_bb {
                            def_idx < use_idx
                        } else {
                            self.cfg.dominates(def_bb, use_bb)
                        };
                        if !ok {
                            return Err(ShaderBridgeError::Malformed("unresolved DXIL SSA value"));
                        }
                    }
                    Ok(())
                };
            for &bb in &self.cfg.rpo {
                for (inst_idx, inst) in self.func.blocks[bb].iter().enumerate() {
                    match inst {
                        LlvmInst::BinOp { lhs, rhs, .. } | LlvmInst::Cmp { lhs, rhs, .. } => {
                            check_use(*lhs, bb, inst_idx)?;
                            check_use(*rhs, bb, inst_idx)?;
                        }
                        LlvmInst::Cast { val, .. } => check_use(*val, bb, inst_idx)?,
                        LlvmInst::Select {
                            cond, t_val, f_val, ..
                        } => {
                            check_use(*cond, bb, inst_idx)?;
                            check_use(*t_val, bb, inst_idx)?;
                            check_use(*f_val, bb, inst_idx)?;
                        }
                        LlvmInst::ExtractVal { agg, .. } => check_use(*agg, bb, inst_idx)?,
                        LlvmInst::InsertVal { agg, val, .. } => {
                            check_use(*agg, bb, inst_idx)?;
                            check_use(*val, bb, inst_idx)?;
                        }
                        LlvmInst::Gep { ptr, indices, .. } => {
                            check_use(*ptr, bb, inst_idx)?;
                            for &idx in indices {
                                check_use(idx, bb, inst_idx)?;
                            }
                        }
                        LlvmInst::Load { ptr, .. } => check_use(*ptr, bb, inst_idx)?,
                        LlvmInst::Store { ptr, val } | LlvmInst::AtomicRmw { ptr, val, .. } => {
                            check_use(*ptr, bb, inst_idx)?;
                            check_use(*val, bb, inst_idx)?;
                        }
                        LlvmInst::Call { args, .. } => {
                            for &arg in args {
                                check_use(arg, bb, inst_idx)?;
                            }
                        }
                        LlvmInst::BrCond { cond, .. } | LlvmInst::Switch { cond, .. } => {
                            check_use(*cond, bb, inst_idx)?;
                        }
                        LlvmInst::Ret(Some(val)) => check_use(*val, bb, inst_idx)?,
                        LlvmInst::Alloca { .. }
                        | LlvmInst::Phi { .. }
                        | LlvmInst::Br { .. }
                        | LlvmInst::Ret(None)
                        | LlvmInst::Unreachable
                        | LlvmInst::UnsupportedTerminator(_)
                        | LlvmInst::AuditPlaceholder { .. } => {}
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn preallocate_phis(&mut self) {
        for &bb in &self.cfg.rpo {
            for inst in &self.func.blocks[bb] {
                if let LlvmInst::Phi {
                    res_id,
                    ty,
                    incoming,
                } = inst
                {
                    let dst_s = self.llvm_ty_to_scalar(*ty);
                    let phi_id = self.b.alloc();
                    self.vals.insert(*res_id, DxilVal::Scalar(phi_id, dst_s));
                    self.pending_phis.push((bb, phi_id, dst_s, incoming));
                }
            }
        }
    }

    pub(super) fn emit_terminator(
        &mut self,
        bb: usize,
        inst: &LlvmInst,
    ) -> Result<bool, ShaderBridgeError> {
        let terminated;
        match inst {
            LlvmInst::Br { dest } => {
                let target_lbl = self.node_lbl(self.cfg.edge_target[&(bb, *dest)]);
                if self.cfg.loop_merge_node.contains_key(&bb)
                    && !self.cfg.loop_hdr_split.contains(&bb)
                {
                    let m_lbl = self.node_lbl(self.cfg.loop_merge_node[&bb]);
                    let c_lbl = self.node_lbl(self.cfg.loop_cont_node[&bb]);
                    SpvBuilder::emit(&mut self.bb_term[bb], OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
                }
                SpvBuilder::emit(&mut self.bb_term[bb], OP_BRANCH, &[target_lbl]);
                terminated = true;
            }
            LlvmInst::BrCond {
                cond,
                true_bb,
                false_bb,
            } => {
                let cv = self.resolve_val(*cond)?;
                let DxilVal::Scalar(c_id, c_s) = cv else {
                    return Err(ShaderBridgeError::Malformed("non-scalar branch condition"));
                };
                let cond_bool = if c_s == SpirvScalarTy::Bool {
                    c_id
                } else {
                    let c_i = self.coerce_scalar(c_id, c_s, SpirvScalarTy::I32)?;
                    let b_id = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_NOT_EQUAL,
                        &[self.ty_bool, b_id, c_i, self.c_i32_0],
                    );
                    b_id
                };
                let t_lbl = self.node_lbl(self.cfg.edge_target[&(bb, *true_bb)]);
                let f_lbl = self.node_lbl(self.cfg.edge_target[&(bb, *false_bb)]);
                if t_lbl == f_lbl {
                    SpvBuilder::emit(&mut self.bb_term[bb], OP_BRANCH, &[t_lbl]);
                } else {
                    if self.cfg.loop_merge_node.contains_key(&bb)
                        && !self.cfg.loop_hdr_split.contains(&bb)
                    {
                        let m_lbl = self.node_lbl(self.cfg.loop_merge_node[&bb]);
                        let c_lbl = self.node_lbl(self.cfg.loop_cont_node[&bb]);
                        SpvBuilder::emit(&mut self.bb_term[bb], OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
                    } else if let Some(&s_node) = self.cfg.sel_merge_node.get(&bb) {
                        let s_lbl = self.node_lbl(s_node);
                        SpvBuilder::emit(&mut self.bb_term[bb], OP_SELECTION_MERGE, &[s_lbl, 0]);
                    }
                    SpvBuilder::emit(
                        &mut self.bb_term[bb],
                        OP_BRANCH_CONDITIONAL,
                        &[cond_bool, t_lbl, f_lbl],
                    );
                }
                terminated = true;
            }
            LlvmInst::Unreachable => {
                SpvBuilder::emit(&mut self.bb_term[bb], OP_UNREACHABLE, &[]);
                terminated = true;
            }
            LlvmInst::Switch { .. } => {
                return Err(ShaderBridgeError::Malformed(
                    "unnormalized switch terminator reached SPIR-V emit",
                ));
            }
            LlvmInst::UnsupportedTerminator(_) => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported terminator in DXIL",
                ));
            }
            LlvmInst::AuditPlaceholder { .. } => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "audit placeholder encountered in strict DXIL emit",
                ));
            }
            LlvmInst::Ret(ret_val) => {
                if ret_val.is_some() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "non-void entry return in DXIL",
                    ));
                }
                SpvBuilder::emit(&mut self.bb_term[bb], OP_RETURN, &[]);
                terminated = true;
            }
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported terminator in DXIL",
                ));
            }
        }
        Ok(terminated)
    }

    pub(super) fn finish_block(&mut self, bb: usize, initial_block_lbl: u32, terminated: bool) {
        if self.cfg.loop_hdr_split.contains(&bb) {
            let m_lbl = self.node_lbl(self.cfg.loop_merge_node[&bb]);
            let c_lbl = self.node_lbl(self.cfg.loop_cont_node[&bb]);
            SpvBuilder::emit(&mut self.bb_hdr_term[bb], OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
            SpvBuilder::emit(
                &mut self.bb_hdr_term[bb],
                OP_BRANCH,
                &[self.loop_hdr_body_lbl[&bb]],
            );
        }
        if self.cur_block_lbl != initial_block_lbl {
            self.bb_exit_lbl.insert(bb, self.cur_block_lbl);
        }
        self.bb_insts[bb] = std::mem::take(&mut self.b.body);
        if !terminated {
            SpvBuilder::emit(&mut self.bb_term[bb], OP_RETURN, &[]);
        }
    }

    pub(super) fn resolve_phis(&mut self) -> Result<Vec<Vec<u32>>, ShaderBridgeError> {
        let pending_phis = std::mem::take(&mut self.pending_phis);
        let mut synth_phis: Vec<Vec<u32>> = vec![Vec::new(); self.cfg.synth_blocks.len()];
        let mut synth_by_dest: HashMap<usize, Vec<usize>> = HashMap::new();
        for (si, sb) in self.cfg.synth_blocks.iter().enumerate() {
            if sb.ultimate_dest != usize::MAX {
                synth_by_dest.entry(sb.ultimate_dest).or_default().push(si);
            }
        }
        for list in synth_by_dest.values_mut() {
            use std::cmp::Reverse;
            list.sort_by_key(|&si| {
                let sb = &self.cfg.synth_blocks[si];
                (Reverse(self.cfg.rpo_pos[sb.owner]), sb.kind as u8)
            });
            // Topological refinement in case of equal-sort edge chaining.
            let mut ordered = Vec::with_capacity(list.len());
            let mut indeg: HashMap<usize, usize> = list.iter().map(|&si| (si, 0usize)).collect();
            for &si in list.iter() {
                if let Some(NodeId::Synth(t_si)) = self.cfg.synth_blocks[si].target {
                    if let Some(d) = indeg.get_mut(&t_si) {
                        *d += 1;
                    }
                }
            }
            let mut ready: Vec<usize> =
                list.iter().copied().filter(|&si| indeg[&si] == 0).collect();
            while !ready.is_empty() {
                let cur = ready.remove(0);
                ordered.push(cur);
                if let Some(NodeId::Synth(t_si)) = self.cfg.synth_blocks[cur].target {
                    if let Some(d) = indeg.get_mut(&t_si) {
                        *d -= 1;
                        if *d == 0 {
                            ready.push(t_si);
                        }
                    }
                }
            }
            if ordered.len() == list.len() {
                *list = ordered;
            }
        }

        for (v, phi_id, dst_s, incoming) in pending_phis {
            let spv_ty = self.spv_ty_for_scalar(dst_s);
            let mut real_val: HashMap<usize, u32> = HashMap::new();
            let mut real_order: Vec<usize> = Vec::new();
            let mut val_from_node: HashMap<NodeId, u32> = HashMap::new();

            for &(val_id, pred_bb) in incoming {
                if pred_bb >= self.func.blocks.len() || !self.cfg.reachable[pred_bb] {
                    continue;
                }
                if real_val.contains_key(&pred_bb) {
                    continue;
                }
                let dv = self.resolve_val(val_id)?;
                let DxilVal::Scalar(v_id, v_s) = dv else {
                    return Err(ShaderBridgeError::UnsupportedDxil("non-scalar PHI in DXIL"));
                };
                let coerced = if v_s == dst_s {
                    v_id
                } else {
                    self.b.body = std::mem::take(&mut self.bb_insts[pred_bb]);
                    let c = self.coerce_scalar(v_id, v_s, dst_s)?;
                    self.bb_insts[pred_bb] = std::mem::take(&mut self.b.body);
                    c
                };
                real_val.insert(pred_bb, coerced);
                real_order.push(pred_bb);
                val_from_node.insert(NodeId::Real(pred_bb), coerced);
            }

            let empty_synths: Vec<usize> = Vec::new();
            let synths = synth_by_dest.get(&v).unwrap_or(&empty_synths);

            for &si in synths {
                let mut pairs: Vec<(u32, NodeId)> = Vec::new();
                let mut seen_lbls: std::collections::HashSet<u32> =
                    std::collections::HashSet::new();

                for &pred_bb in &real_order {
                    if self.cfg.edge_target.get(&(pred_bb, v)) == Some(&NodeId::Synth(si)) {
                        let lbl = self.outgoing_lbl(NodeId::Real(pred_bb));
                        if seen_lbls.insert(lbl) {
                            pairs.push((real_val[&pred_bb], NodeId::Real(pred_bb)));
                        }
                    }
                }
                for &p_si in synths {
                    if self.cfg.synth_blocks[p_si].target == Some(NodeId::Synth(si)) {
                        if let Some(&val) = val_from_node.get(&NodeId::Synth(p_si)) {
                            let lbl = self.outgoing_lbl(NodeId::Synth(p_si));
                            if seen_lbls.insert(lbl) {
                                pairs.push((val, NodeId::Synth(p_si)));
                            }
                        }
                    }
                }

                match pairs.len() {
                    0 => {}
                    1 => {
                        val_from_node.insert(NodeId::Synth(si), pairs[0].0);
                    }
                    _ => {
                        let tmp_id = self.b.alloc();
                        let mut c_ops = vec![spv_ty, tmp_id];
                        for (cid, pred_node) in pairs {
                            c_ops.push(cid);
                            c_ops.push(self.outgoing_lbl(pred_node));
                        }
                        SpvBuilder::emit(&mut synth_phis[si], OP_PHI, &c_ops);
                        val_from_node.insert(NodeId::Synth(si), tmp_id);
                    }
                }
            }

            let mut phi_ops = vec![spv_ty, phi_id];
            let mut seen_lbls: std::collections::HashSet<u32> = std::collections::HashSet::new();
            for &pred_bb in &real_order {
                if self.cfg.edge_target.get(&(pred_bb, v)) == Some(&NodeId::Real(v)) {
                    let lbl = self.outgoing_lbl(NodeId::Real(pred_bb));
                    if seen_lbls.insert(lbl) {
                        phi_ops.push(real_val[&pred_bb]);
                        phi_ops.push(lbl);
                    }
                }
            }
            for &si in synths {
                if self.cfg.synth_blocks[si].target == Some(NodeId::Real(v)) {
                    if let Some(&val) = val_from_node.get(&NodeId::Synth(si)) {
                        let lbl = self.outgoing_lbl(NodeId::Synth(si));
                        if seen_lbls.insert(lbl) {
                            phi_ops.push(val);
                            phi_ops.push(lbl);
                        }
                    }
                }
            }
            SpvBuilder::emit(&mut self.bb_phis[v], OP_PHI, &phi_ops);
        }
        Ok(synth_phis)
    }

    pub(super) fn assemble_module(mut self, synth_phis: &[Vec<u32>]) -> Vec<u32> {
        let mut combined_body = std::mem::take(&mut self.va_helper_words);
        combined_body.extend_from_slice(&self.fn_header);
        self.b.body = combined_body;
        for (pos, &bb) in self.cfg.rpo.iter().enumerate() {
            SpvBuilder::emit(&mut self.b.body, OP_LABEL, &[self.bb_lbls[bb]]);
            if pos == 0 {
                self.b.body.extend_from_slice(&self.fn_allocas);
            }
            self.b.body.extend_from_slice(&self.bb_phis[bb]);
            if self.cfg.loop_hdr_split.contains(&bb) {
                self.b.body.extend_from_slice(&self.bb_hdr_term[bb]);
                SpvBuilder::emit(&mut self.b.body, OP_LABEL, &[self.loop_hdr_body_lbl[&bb]]);
            }
            self.b.body.extend_from_slice(&self.bb_insts[bb]);
            self.b.body.extend_from_slice(&self.bb_term[bb]);
            if let Some(synth_list) = self.cfg.synth_after.get(&bb) {
                for &si in synth_list {
                    SpvBuilder::emit(&mut self.b.body, OP_LABEL, &[self.synth_lbls[si]]);
                    self.b.body.extend_from_slice(&synth_phis[si]);
                    if let Some(target) = self.cfg.synth_blocks[si].target {
                        let t_lbl = self.node_lbl(target);
                        SpvBuilder::emit(&mut self.b.body, OP_BRANCH, &[t_lbl]);
                    } else {
                        SpvBuilder::emit(&mut self.b.body, OP_UNREACHABLE, &[]);
                    }
                }
            }
        }

        SpvBuilder::emit(&mut self.b.body, OP_FUNCTION_END, &[]);
        self.number_va_sites();
        SpvBuilder::emit_str(
            &mut self.b.entry_points,
            OP_ENTRY_POINT,
            &[self.exec_model, self.main_fn],
            "main",
            &self.iface_vars,
        );

        if let (Some(helper), Some(started)) = (self.va_helper, self.va_pass_started) {
            // Count every `OpFunctionCall` targeting the VA helper across `main` (covering both
            // `DxilEmitter::translate_guest_va_for_access` and `dxil_console_mem` call sites).
            let mut va_calls = 0usize;
            let mut wi = helper.helper_words_len;
            while wi < self.b.body.len() {
                let head = self.b.body[wi];
                let wc = (head >> 16) as usize;
                let op = head & 0xFFFF;
                if wc == 0 || wi + wc > self.b.body.len() {
                    break;
                }
                if op == u32::from(OP_FUNCTION_CALL)
                    && wc >= 4
                    && self.b.body[wi + 3] == helper.fn_id
                {
                    va_calls += 1;
                }
                wi += wc;
            }
            let callsite_words = va_calls.saturating_mul(17).max(self.va_callsite_words);
            let word_delta = (helper.helper_words_len + callsite_words) as u64;
            let compile_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            crate::trace::record_dxil_va_pass_metrics(word_delta, compile_us);
        }

        let _ = (OP_F_NEGATE, self.ptr_in_f32);
        self.b.finish(self.use_psb64)
    }
}
