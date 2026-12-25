use std::collections::HashMap;

use super::parse::{SpirvFunc, SpirvFuncInst};

/// Returns `true` if `func` executes any non-PSB -> `ptr PhysicalStorageBuffer` `OpBitcast`
/// that is NOT function-locally inside the true-edge selection region of an exact `#715`
/// overflow-safe V# byte-size bounds check correlated to the bitcast address.
///
/// Fails closed (returns `true`) on any malformed CFG, duplicate SSA/label definition,
/// unrecognized pointer element width, unrelated branch condition, or mismatched offset.
#[allow(clippy::too_many_arguments)]
pub(super) fn has_unguarded_psb_bitcast(
    words: &[u32],
    func: &SpirvFunc,
    int32_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    psb_ptr_vals: &std::collections::HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    va_exempt_bitcast_res_ids: &std::collections::HashSet<u32>,
) -> bool {
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_BITCAST: u32 = 124;
    const OP_I_ADD: u32 = 128;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_U_MUL_EXTENDED: u32 = 151;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_SELECT: u32 = 169;
    const OP_I_EQUAL: u32 = 170;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_BITWISE_AND: u32 = 199;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_KILL: u32 = 252;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_UNREACHABLE: u32 = 255;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const MAX_AND_NODES: usize = 64;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BoundsGuard {
        byte_size_id: u32,
        byte_off_id: u32,
        access_bytes: u32,
    }

    struct RawBlock {
        /// `(merge_lbl, cond_id, true_lbl, false_lbl)` for a valid `OpSelectionMerge`
        /// immediately followed by `OpBranchConditional`.
        selection: Option<(u32, u32, u32, u32)>,
        succ_labels: Vec<u32>,
    }

    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };

    let psb_ptr_elem_bytes = |ptr_ty: u32| -> Option<u32> {
        let &(sc, pointee) = ptr_types.get(&ptr_ty)?;
        if sc != STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
            return None;
        }
        if int32_types.contains_key(&pointee) || float32_types.contains(&pointee) {
            return Some(4);
        }
        let &(elem, count) = vec_types.get(&pointee)?;
        if (int32_types.contains_key(&elem) || float32_types.contains(&elem)) && count == 4 {
            return Some(16);
        }
        None
    };

    // Pass 1: build unique SSA definition map, basic blocks, and collect non-PSB -> PSB bitcasts.
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut dup_defs: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut blocks: Vec<RawBlock> = Vec::new();
    let mut label_to_block: HashMap<u32, usize> = HashMap::new();
    let mut bitcast_sites: Vec<(usize, u32, u32)> = Vec::new();
    let mut cur_block: Option<usize> = None;
    let mut pending_merge: Option<u32> = None;
    let mut prev_was_sel_merge = false;
    let mut merge_conflict = false;
    let mut terminated = false;

    for inst in &func.insts {
        let ops = inst.ops(words);
        match inst.opcode {
            OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_I_ADD
            | OP_I_SUB
            | OP_I_ADD_CARRY
            | OP_U_MUL_EXTENDED
            | OP_LOGICAL_AND
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_LESS_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_AND
                if ops.len() >= 2 =>
            {
                let res_id = ops[1];
                if !dup_defs.contains(&res_id) && def_inst.insert(res_id, inst).is_some() {
                    def_inst.remove(&res_id);
                    dup_defs.insert(res_id);
                }
            }
            _ => {}
        }

        if inst.opcode == OP_LABEL {
            if ops.len() != 1 {
                return true;
            }
            let lbl = ops[0];
            let idx = blocks.len();
            if label_to_block.insert(lbl, idx).is_some() {
                return true;
            }
            blocks.push(RawBlock {
                selection: None,
                succ_labels: Vec::new(),
            });
            cur_block = Some(idx);
            pending_merge = None;
            prev_was_sel_merge = false;
            merge_conflict = false;
            terminated = false;
            continue;
        }

        if inst.opcode == OP_BITCAST
            && ops.len() == 3
            && psb_ptr_types.contains(&ops[0])
            && !psb_ptr_vals.contains(&ops[2])
            && !va_exempt_bitcast_res_ids.contains(&ops[1])
        {
            let Some(b_idx) = cur_block else {
                return true;
            };
            if terminated {
                return true;
            }
            bitcast_sites.push((b_idx, ops[0], ops[2]));
        }

        let Some(b_idx) = cur_block else {
            continue;
        };
        if terminated {
            continue;
        }

        match inst.opcode {
            OP_SELECTION_MERGE => {
                if ops.len() == 2 && pending_merge.is_none() && !merge_conflict {
                    pending_merge = Some(ops[0]);
                    prev_was_sel_merge = true;
                } else {
                    pending_merge = None;
                    prev_was_sel_merge = false;
                    merge_conflict = true;
                }
            }
            OP_LOOP_MERGE => {
                pending_merge = None;
                prev_was_sel_merge = false;
                merge_conflict = true;
            }
            OP_BRANCH => {
                if ops.len() == 1 {
                    blocks[b_idx].succ_labels.push(ops[0]);
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_BRANCH_CONDITIONAL => {
                if ops.len() >= 3 {
                    let cond_id = ops[0];
                    let true_lbl = ops[1];
                    let false_lbl = ops[2];
                    blocks[b_idx].succ_labels.push(true_lbl);
                    if false_lbl != true_lbl {
                        blocks[b_idx].succ_labels.push(false_lbl);
                    }
                    if prev_was_sel_merge
                        && !merge_conflict
                        && let Some(merge_lbl) = pending_merge
                    {
                        blocks[b_idx].selection = Some((merge_lbl, cond_id, true_lbl, false_lbl));
                    }
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_SWITCH => {
                if ops.len() >= 2 {
                    let push_unique = |v: &mut Vec<u32>, lbl: u32| {
                        if !v.contains(&lbl) {
                            v.push(lbl);
                        }
                    };
                    push_unique(&mut blocks[b_idx].succ_labels, ops[1]);
                    let mut i = 2;
                    while i + 1 < ops.len() {
                        push_unique(&mut blocks[b_idx].succ_labels, ops[i + 1]);
                        i += 2;
                    }
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_KILL | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE | OP_TERMINATE_INVOCATION => {
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            _ => {
                prev_was_sel_merge = false;
            }
        }
    }

    if blocks.is_empty() || bitcast_sites.is_empty() {
        return !bitcast_sites.is_empty();
    }

    // Build successor / predecessor adjacency lists over resolved block indices.
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (b_idx, block) in blocks.iter().enumerate() {
        let mut s = Vec::with_capacity(block.succ_labels.len());
        for &lbl in &block.succ_labels {
            if let Some(&target) = label_to_block.get(&lbl)
                && !s.contains(&target)
            {
                s.push(target);
                preds[target].push(b_idx);
            }
        }
        succs.push(s);
    }

    // Entry reachability from block 0.
    let mut reachable_from_entry = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    reachable_from_entry[0] = true;
    while let Some(b) = stack.pop() {
        for &next in &succs[b] {
            if !reachable_from_entry[next] {
                reachable_from_entry[next] = true;
                stack.push(next);
            }
        }
    }

    let get_def = |id: u32, expected_op: u32| -> Option<&[u32]> {
        let inst = def_inst.get(&id)?;
        (inst.opcode == expected_op).then(|| inst.ops(words))
    };

    // Decompose `cond_id` through `OpLogicalAnd` and extract all exact `#715` bounds-check pairs:
    // `OpULessThanEqual(access_const, byte_size)` AND
    // `OpULessThanEqual(byte_off, OpISub(byte_size, access_const))`
    // with the same `byte_size` ID and the same non-zero `u32` constant `access_const`.
    let extract_bounds_guards = |root_cond: u32| -> Vec<BoundsGuard> {
        let mut visited: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut work = vec![root_cond];
        let mut conjuncts: Vec<u32> = Vec::new();
        let mut nodes = 0usize;
        while let Some(id) = work.pop() {
            if !visited.insert(id) {
                continue;
            }
            nodes += 1;
            if nodes > MAX_AND_NODES {
                return Vec::new();
            }
            if let Some(ops) = get_def(id, OP_LOGICAL_AND)
                && ops.len() == 4
            {
                work.push(ops[2]);
                work.push(ops[3]);
            } else {
                conjuncts.push(id);
            }
        }

        let mut guards: Vec<BoundsGuard> = Vec::new();
        for &c1 in &conjuncts {
            let Some(ops1) = get_def(c1, OP_U_LESS_THAN_EQUAL) else {
                continue;
            };
            if ops1.len() != 4 {
                continue;
            }
            let Some(access_bytes) = const_u32_val(ops1[2]) else {
                continue;
            };
            if access_bytes == 0 {
                continue;
            }
            let byte_size_id = ops1[3];

            for &c2 in &conjuncts {
                if c2 == c1 {
                    continue;
                }
                let Some(ops2) = get_def(c2, OP_U_LESS_THAN_EQUAL) else {
                    continue;
                };
                if ops2.len() != 4 {
                    continue;
                }
                let byte_off_id = ops2[2];
                let max_off_id = ops2[3];
                let Some(sub_ops) = get_def(max_off_id, OP_I_SUB) else {
                    continue;
                };
                if sub_ops.len() == 4
                    && sub_ops[2] == byte_size_id
                    && const_u32_val(sub_ops[3]) == Some(access_bytes)
                {
                    let g = BoundsGuard {
                        byte_size_id,
                        byte_off_id,
                        access_bytes,
                    };
                    if !guards.contains(&g) {
                        guards.push(g);
                    }
                }
            }
        }
        guards
    };

    // Match `add_u64_offset` / `add_u64_offset_raw`:
    //   lo     = OpCompositeExtract(base_va, 0)
    //   hi     = OpCompositeExtract(base_va, 1)
    //   sum    = OpIAddCarry(lo, off_id)
    //   new_lo = OpCompositeExtract(sum, 0)
    //   carry  = OpCompositeExtract(sum, 1)
    //   new_hi = OpIAdd(hi, carry)
    //   addr   = OpCompositeConstruct(v2u32, new_lo, new_hi)
    let extract_add_u64_offset = |addr_id: u32| -> Option<u32> {
        let ctor = get_def(addr_id, OP_COMPOSITE_CONSTRUCT)?;
        if ctor.len() != 4 {
            return None;
        }
        let new_lo = ctor[2];
        let new_hi = ctor[3];
        let lo_ext = get_def(new_lo, OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let sum_id = lo_ext[2];
        let hi_add = get_def(new_hi, OP_I_ADD)?;
        if hi_add.len() != 4 {
            return None;
        }
        let match_hi_pair = |hi_id: u32, carry_id: u32| -> Option<u32> {
            let carry_ext = get_def(carry_id, OP_COMPOSITE_EXTRACT)?;
            if carry_ext.len() != 4 || carry_ext[2] != sum_id || carry_ext[3] != 1 {
                return None;
            }
            let hi_ext = get_def(hi_id, OP_COMPOSITE_EXTRACT)?;
            if hi_ext.len() != 4 || hi_ext[3] != 1 {
                return None;
            }
            Some(hi_ext[2])
        };
        let base_va =
            match_hi_pair(hi_add[2], hi_add[3]).or_else(|| match_hi_pair(hi_add[3], hi_add[2]))?;
        let sum_ops = get_def(sum_id, OP_I_ADD_CARRY)?;
        if sum_ops.len() != 4 {
            return None;
        }
        let is_base_lo = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == base_va && ops[3] == 0)
        };
        if is_base_lo(sum_ops[2]) {
            Some(sum_ops[3])
        } else if is_base_lo(sum_ops[3]) {
            Some(sum_ops[2])
        } else {
            None
        }
    };

    // Match `base_va` produced by `extract_vsharp_base_and_size` (`dxil/emit/descriptors.rs`).
    let vsharp_from_base = |base_id: u32| -> Option<u32> {
        let ctor = get_def(base_id, OP_COMPOSITE_CONSTRUCT)?;
        if ctor.len() != 4 {
            return None;
        }
        let lo_ext = get_def(ctor[2], OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let vsharp = lo_ext[2];
        let hi_and = get_def(ctor[3], OP_BITWISE_AND)?;
        if hi_and.len() != 4 {
            return None;
        }
        let is_hi_raw = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == vsharp && ops[3] == 1)
        };
        let mask_ok = (is_hi_raw(hi_and[2]) && const_u32_val(hi_and[3]) == Some(0xFFFF))
            || (is_hi_raw(hi_and[3]) && const_u32_val(hi_and[2]) == Some(0xFFFF));
        mask_ok.then_some(vsharp)
    };

    // Match `byte_size` produced by `extract_vsharp_base_and_size` (both root and stride-normalized).
    let vsharp_from_byte_size = |sz_id: u32| -> Option<u32> {
        if let Some(ext) = get_def(sz_id, OP_COMPOSITE_EXTRACT)
            && ext.len() == 4
            && ext[3] == 2
        {
            return Some(ext[2]);
        }
        // Normalized path: OpSelect(stride == 0, num_records, OpSelect(mul_hi != 0, u32::MAX, mul_lo)).
        let outer = get_def(sz_id, OP_SELECT)?;
        if outer.len() != 5 {
            return None;
        }
        let is_raw = outer[2];
        let num_records_id = outer[3];
        let struct_bytes_id = outer[4];
        let nr_ext = get_def(num_records_id, OP_COMPOSITE_EXTRACT)?;
        if nr_ext.len() != 4 || nr_ext[3] != 2 {
            return None;
        }
        let vsharp = nr_ext[2];
        let eq_raw = get_def(is_raw, OP_I_EQUAL)?;
        if eq_raw.len() != 4 {
            return None;
        }
        let stride_id = if const_u32_val(eq_raw[3]) == Some(0) {
            eq_raw[2]
        } else if const_u32_val(eq_raw[2]) == Some(0) {
            eq_raw[3]
        } else {
            return None;
        };
        let stride_and = get_def(stride_id, OP_BITWISE_AND)?;
        if stride_and.len() != 4 {
            return None;
        }
        let stride_shifted_id = if const_u32_val(stride_and[3]) == Some(0x3FFF) {
            stride_and[2]
        } else if const_u32_val(stride_and[2]) == Some(0x3FFF) {
            stride_and[3]
        } else {
            return None;
        };
        let sh = get_def(stride_shifted_id, OP_SHIFT_RIGHT_LOGICAL)?;
        if sh.len() != 4 || const_u32_val(sh[3]) != Some(16) {
            return None;
        }
        let hi_raw_ext = get_def(sh[2], OP_COMPOSITE_EXTRACT)?;
        if hi_raw_ext.len() != 4 || hi_raw_ext[2] != vsharp || hi_raw_ext[3] != 1 {
            return None;
        }
        let inner = get_def(struct_bytes_id, OP_SELECT)?;
        if inner.len() != 5 || const_u32_val(inner[3]) != Some(u32::MAX) {
            return None;
        }
        let lo_ext = get_def(inner[4], OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let mul_id = lo_ext[2];
        let ne_ovf = get_def(inner[2], OP_I_NOT_EQUAL)?;
        if ne_ovf.len() != 4 {
            return None;
        }
        let hi_mul_id = if const_u32_val(ne_ovf[3]) == Some(0) {
            ne_ovf[2]
        } else if const_u32_val(ne_ovf[2]) == Some(0) {
            ne_ovf[3]
        } else {
            return None;
        };
        let hi_ext = get_def(hi_mul_id, OP_COMPOSITE_EXTRACT)?;
        if hi_ext.len() != 4 || hi_ext[2] != mul_id || hi_ext[3] != 1 {
            return None;
        }
        let mul = get_def(mul_id, OP_U_MUL_EXTENDED)?;
        if mul.len() != 4 {
            return None;
        }
        let ops_match = (mul[2] == num_records_id && mul[3] == stride_id)
            || (mul[3] == num_records_id && mul[2] == stride_id);
        ops_match.then_some(vsharp)
    };

    // Match `off_id` as `guarded_byte_off` or `guarded_byte_off + k`, returning `Some(k)`.
    let match_displaced_off = |off_id: u32, byte_off_id: u32| -> Option<u32> {
        if off_id == byte_off_id {
            return Some(0);
        }
        let add = get_def(off_id, OP_I_ADD)?;
        if add.len() != 4 {
            return None;
        }
        if add[2] == byte_off_id {
            const_u32_val(add[3])
        } else if add[3] == byte_off_id {
            const_u32_val(add[2])
        } else {
            None
        }
    };

    let addr_matches_guard = |addr_id: u32, elem_bytes: u32, g: BoundsGuard| -> bool {
        if let Some(off_id) = extract_add_u64_offset(addr_id) {
            if let Some(k) = match_displaced_off(off_id, g.byte_off_id) {
                return k
                    .checked_add(elem_bytes)
                    .is_some_and(|end| end <= g.access_bytes);
            }
            // Sub-dword aligned word offset: `word_off = (byte_off [+ k]) & !3u32`.
            if elem_bytes == 4
                && let Some(and_ops) = get_def(off_id, OP_BITWISE_AND)
                && and_ops.len() == 4
            {
                let total_off = if const_u32_val(and_ops[3]) == Some(!3u32) {
                    Some(and_ops[2])
                } else if const_u32_val(and_ops[2]) == Some(!3u32) {
                    Some(and_ops[3])
                } else {
                    None
                };
                if let Some(to) = total_off
                    && let Some(k) = match_displaced_off(to, g.byte_off_id)
                {
                    return k < g.access_bytes;
                }
            }
            return false;
        }
        // Static zero-offset `cbufferLoadLegacy` omits `add_u64_offset` and bitcasts `cb_base`
        // directly; require `byte_off == 0`, sufficient `access_bytes`, and matching V# root.
        if const_u32_val(g.byte_off_id) == Some(0)
            && elem_bytes <= g.access_bytes
            && let Some(v_base) = vsharp_from_base(addr_id)
            && vsharp_from_byte_size(g.byte_size_id) == Some(v_base)
        {
            return true;
        }
        false
    };

    struct GuardHeader {
        hdr_idx: usize,
        true_idx: usize,
        merge_idx: usize,
        guards: Vec<BoundsGuard>,
        /// Lazily computed exact set of blocks strictly guarded by edge `hdr_idx -> true_idx`.
        region_cache: Option<Vec<bool>>,
    }

    let mut guard_headers: Vec<GuardHeader> = Vec::new();
    for (h_idx, block) in blocks.iter().enumerate() {
        if !reachable_from_entry[h_idx] {
            continue;
        }
        let Some((merge_lbl, cond_id, true_lbl, false_lbl)) = block.selection else {
            continue;
        };
        if true_lbl == merge_lbl || true_lbl == false_lbl {
            continue;
        }
        let (Some(&merge_idx), Some(&true_idx)) = (
            label_to_block.get(&merge_lbl),
            label_to_block.get(&true_lbl),
        ) else {
            continue;
        };
        let guards = extract_bounds_guards(cond_id);
        if guards.is_empty() {
            continue;
        }
        guard_headers.push(GuardHeader {
            hdr_idx: h_idx,
            true_idx,
            merge_idx,
            guards,
            region_cache: None,
        });
    }

    if guard_headers.is_empty() {
        return true;
    }

    let header_guards_block = |gh: &mut GuardHeader, target_idx: usize| -> bool {
        if target_idx == gh.hdr_idx || target_idx == gh.merge_idx {
            return false;
        }
        if target_idx == gh.true_idx
            && target_idx != 0
            && preds[target_idx].len() == 1
            && preds[target_idx][0] == gh.hdr_idx
        {
            return true;
        }
        let region = gh.region_cache.get_or_insert_with(|| {
            // Blocks reachable from entry without traversing the single edge `hdr_idx -> true_idx`.
            let mut without_ht = vec![false; blocks.len()];
            let mut s = vec![0usize];
            without_ht[0] = true;
            while let Some(b) = s.pop() {
                for &next in &succs[b] {
                    if b == gh.hdr_idx && next == gh.true_idx {
                        continue;
                    }
                    if !without_ht[next] {
                        without_ht[next] = true;
                        s.push(next);
                    }
                }
            }
            // Blocks reachable from `true_idx` without entering `merge_idx`.
            let mut guarded = vec![false; blocks.len()];
            if !without_ht[gh.true_idx] && gh.true_idx != gh.hdr_idx && gh.true_idx != gh.merge_idx
            {
                let mut s = vec![gh.true_idx];
                guarded[gh.true_idx] = true;
                while let Some(b) = s.pop() {
                    for &next in &succs[b] {
                        if next == gh.merge_idx || next == gh.hdr_idx || without_ht[next] {
                            continue;
                        }
                        if !guarded[next] {
                            guarded[next] = true;
                            s.push(next);
                        }
                    }
                }
            }
            guarded
        });
        region[target_idx]
    };

    for (b_idx, ptr_ty, addr_id) in bitcast_sites {
        let Some(elem_bytes) = psb_ptr_elem_bytes(ptr_ty) else {
            return true;
        };
        let mut is_guarded = false;
        for gh in &mut guard_headers {
            if !header_guards_block(gh, b_idx) {
                continue;
            }
            if gh
                .guards
                .iter()
                .any(|&g| addr_matches_guard(addr_id, elem_bytes, g))
            {
                is_guarded = true;
                break;
            }
        }
        if !is_guarded {
            return true;
        }
    }

    false
}
