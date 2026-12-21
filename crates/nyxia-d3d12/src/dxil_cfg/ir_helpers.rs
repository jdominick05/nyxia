//! Shared LLVM IR building, block/phi mutation, and terminator-edge helpers.

use crate::dxil::{LlvmConst, LlvmFunction, LlvmInst, LlvmType};

pub(super) fn ensure_int_ty(types: &mut Vec<LlvmType>, width: u32) -> usize {
    if let Some(idx) = types
        .iter()
        .position(|t| matches!(t, LlvmType::Integer(w) if *w == width))
    {
        return idx;
    }
    let idx = types.len();
    types.push(LlvmType::Integer(width));
    idx
}

pub(super) fn alloc_val(func: &mut LlvmFunction, ty: usize) -> usize {
    let id = func.val_types.len();
    func.val_types.push(ty);
    id
}

pub(super) fn alloc_int_const(func: &mut LlvmFunction, ty: usize, val: u64) -> usize {
    let id = alloc_val(func, ty);
    func.consts.insert(id, LlvmConst::Int(ty, val as i64));
    id
}

pub(super) fn alloc_zero_const(types: &[LlvmType], func: &mut LlvmFunction, ty: usize) -> usize {
    let id = alloc_val(func, ty);
    let c = match types.get(ty) {
        Some(LlvmType::Integer(_)) => LlvmConst::Int(ty, 0),
        Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => LlvmConst::Float(0),
        _ => LlvmConst::Null(ty),
    };
    func.consts.insert(id, c);
    id
}

pub(super) fn alloc_block(func: &mut LlvmFunction) -> usize {
    let idx = func.blocks.len();
    func.blocks.push(Vec::new());
    idx
}

/// Replace every incoming pair `(v, old_pred)` with `(v, new_pred)` in `target_bb`'s phis.
pub(super) fn replace_phi_pred(
    blocks: &mut [Vec<LlvmInst>],
    target_bb: usize,
    old_pred: usize,
    new_pred: usize,
) {
    if old_pred == new_pred {
        return;
    }
    for inst in &mut blocks[target_bb] {
        if let LlvmInst::Phi { incoming, .. } = inst {
            for (_, pred) in incoming.iter_mut() {
                if *pred == old_pred {
                    *pred = new_pred;
                }
            }
        } else {
            break;
        }
    }
}

/// Replace every incoming pair `(v, old_pred)` with one `(v, p)` per `p` in `new_preds`.
pub(super) fn dup_phi_pred(
    blocks: &mut [Vec<LlvmInst>],
    target_bb: usize,
    old_pred: usize,
    new_preds: &[usize],
) {
    if new_preds.is_empty() {
        return;
    }
    if new_preds.len() == 1 {
        replace_phi_pred(blocks, target_bb, old_pred, new_preds[0]);
        return;
    }
    for inst in &mut blocks[target_bb] {
        if let LlvmInst::Phi { incoming, .. } = inst {
            let mut out = Vec::with_capacity(incoming.len() + new_preds.len());
            for &(v, pred) in incoming.iter() {
                if pred == old_pred {
                    for &np in new_preds {
                        out.push((v, np));
                    }
                } else {
                    out.push((v, pred));
                }
            }
            *incoming = out;
        } else {
            break;
        }
    }
}

/// Redirect terminator successor `old_target` -> `new_target` in block `u`.
pub(super) fn redirect_term_edge(block: &mut [LlvmInst], old_target: usize, new_target: usize) {
    match block.last_mut() {
        Some(LlvmInst::Br { dest }) => {
            if *dest == old_target {
                *dest = new_target;
            }
        }
        Some(LlvmInst::BrCond {
            true_bb, false_bb, ..
        }) => {
            if *true_bb == old_target {
                *true_bb = new_target;
            }
            if *false_bb == old_target {
                *false_bb = new_target;
            }
        }
        Some(LlvmInst::Switch {
            default_bb, cases, ..
        }) => {
            if *default_bb == old_target {
                *default_bb = new_target;
            }
            for (_, bb) in cases.iter_mut() {
                if *bb == old_target {
                    *bb = new_target;
                }
            }
        }
        _ => {}
    }
}

/// Replace `u`'s terminator successor on a single branch slot (`Br` or `BrCond` arm).
pub(super) fn term_targets(block: &[LlvmInst]) -> Vec<usize> {
    let mut out = Vec::new();
    match block.last() {
        Some(LlvmInst::Br { dest }) => out.push(*dest),
        Some(LlvmInst::BrCond {
            true_bb, false_bb, ..
        }) => {
            out.push(*true_bb);
            if *false_bb != *true_bb {
                out.push(*false_bb);
            }
        }
        Some(LlvmInst::Switch {
            default_bb, cases, ..
        }) => {
            out.push(*default_bb);
            for &(_, bb) in cases {
                if !out.contains(&bb) {
                    out.push(bb);
                }
            }
        }
        _ => {}
    }
    out
}

pub(super) fn ensure_fn_i32_alloca(types: &mut Vec<LlvmType>, func: &mut LlvmFunction) -> usize {
    let ty_i32 = ensure_int_ty(types, 32);
    let zero_id = alloc_int_const(func, ty_i32, 0);
    let ptr_id = alloc_val(func, ty_i32);
    let alloca_inst = LlvmInst::Alloca {
        res_id: ptr_id,
        elem_ty: ty_i32,
    };
    let store_inst = LlvmInst::Store {
        ptr: ptr_id,
        val: zero_id,
    };
    // Insert right at the start of entry block 0 (entry block has no phis).
    func.blocks[0].insert(0, store_inst);
    func.blocks[0].insert(0, alloca_inst);
    ptr_id
}

/// Whether `ty` lowers to a scalar SPIR-V type permitted in `OpPhi` by `emit_dxil_spirv`.
pub(super) fn is_liftable_scalar_ty(types: &[LlvmType], ty: usize) -> bool {
    matches!(
        types.get(ty),
        Some(LlvmType::Float | LlvmType::Half | LlvmType::Double | LlvmType::Integer(_))
    )
}
