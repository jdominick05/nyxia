//! Strictly fail-closed structural verifier for the `#934` DXIL VA->BDA translation guard.
//!
//! Never matches debug names (`OpName`). Instead, proves directly from SPIR-V SSA, CFG, and
//! `PushConstant` block structure that:
//! 1. The module's `PushConstant` `RootBlock` carries 8 appended private `u32` VA-table header
//!    members strictly past every declared guest `RootParamMeta` member.
//! 2. A `DontInline` leaf helper function `F(guest_va: uvec2, access_bytes: u32, is_write: bool)
//!    -> { uvec2, bool }` reads only those 8 private push constants, performs a bounded read-only
//!    binary search over `table_bda` (never dereferencing `guest_va` directly), verifies
//!    `offset < byte_len && access_bytes <= byte_len - offset`, and returns ONLY either
//!    `host_bda_start + offset` (on hit) or a 16-byte-aligned masked offset inside
//!    `zero_sentinel_bda` / `sink_sentinel_bda` (on miss).
//! 3. Every non-rooted `PhysicalStorageBuffer` conversion in a caller function is an `OpBitcast`
//!    of `bda` extracted from a call to a verified helper `F` with:
//!    - `elem_bytes <= access_bytes` (constant `access_bytes > 0`),
//!    - `OpLoad` consumers using `is_write == false` (or inside `valid_id` selection),
//!    - `OpStore` consumers using `is_write == true` (or inside `valid_id` selection),
//!    - `OpAtomic*` consumers strictly inside the true-edge selection region of
//!      `OpSelectionMerge` + `OpBranchConditional(valid_id, ...)` where `valid_id` is extracted
//!      from the **same** call to `F`,
//!    - zero escaping / untracked consumers.

use std::collections::{HashMap, HashSet};

use super::parse::{SpirvFunc, SpirvFuncInst};
use crate::cmdlist::va_table::{VA_SENTINEL_OFFSET_MASK_16, VA_TABLE_SHADER_BINDING_DWORDS};
use crate::root_sig::RootParamMeta;

const OP_FUNCTION_CALL: u32 = 57;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_COPY_MEMORY_SIZED: u32 = 64;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_I_ADD_CARRY: u32 = 149;
const OP_I_SUB_BORROW: u32 = 150;
const OP_LOGICAL_OR: u32 = 166;
const OP_LOGICAL_AND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_LESS_THAN: u32 = 176;
const OP_U_LESS_THAN_EQUAL: u32 = 178;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_STORE: u32 = 228;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u32 = 231;
const OP_ATOMIC_I_INCREMENT: u32 = 232;
const OP_ATOMIC_I_DECREMENT: u32 = 233;
const OP_ATOMIC_I_ADD: u32 = 234;
const OP_ATOMIC_I_SUB: u32 = 235;
const OP_ATOMIC_S_MIN: u32 = 236;
const OP_ATOMIC_U_MIN: u32 = 237;
const OP_ATOMIC_S_MAX: u32 = 238;
const OP_ATOMIC_U_MAX: u32 = 239;
const OP_ATOMIC_AND: u32 = 240;
const OP_ATOMIC_OR: u32 = 241;
const OP_ATOMIC_XOR: u32 = 242;
const OP_PHI: u32 = 245;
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
const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = 318;
const OP_ATOMIC_FLAG_CLEAR: u32 = 319;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_ATOMIC_F_MIN_EXT: u32 = 5614;
const OP_ATOMIC_F_MAX_EXT: u32 = 5615;
const OP_ATOMIC_F_ADD_EXT: u32 = 6035;

const FUNC_CONTROL_DONT_INLINE: u32 = 2;
const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

/// Count the exact number of `PushConstant` `RootBlock` struct members occupied by guest
/// `root_params` (excluding any appended private VA-table constants and trailing static samplers).
pub(super) fn count_guest_root_block_members(root_params: &[RootParamMeta]) -> usize {
    let mut cursor = 0usize;
    for param in root_params {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                cursor = cursor.saturating_add(*dword_count as usize);
            }
            RootParamMeta::Cbv { .. }
            | RootParamMeta::Srv { .. }
            | RootParamMeta::Uav { .. }
            | RootParamMeta::ResourceHeap
            | RootParamMeta::SamplerHeap => {
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::Table { ranges, .. } => {
                let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                cursor = cursor.saturating_add(host_ranges.len());
            }
        }
    }
    cursor
}

/// Locate the verified private VA-table `PushConstant` member base index when `root_params` is
/// supplied and the module's `PushConstant` struct contains 8 appended `u32` members strictly past
/// every guest root parameter (followed at most by one trailing static-sampler `uvec2` member).
pub(super) fn find_va_table_pc_member_base(
    root_params: Option<&[RootParamMeta]>,
    pc_vars: &HashMap<u32, u32>,
    struct_members: &HashMap<u32, Vec<u32>>,
    int32_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
) -> Option<(u32, usize)> {
    let params = root_params?;
    let va_base = count_guest_root_block_members(params);
    let need = VA_TABLE_SHADER_BINDING_DWORDS as usize;
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_uvec2 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
    };

    let mut found: Option<(u32, usize)> = None;
    for (&pc_var, &st_ty) in pc_vars {
        let Some(members) = struct_members.get(&st_ty) else {
            continue;
        };
        let end = va_base.checked_add(need)?;
        if members.len() < end {
            continue;
        }
        if !members[va_base..end].iter().all(|&m| is_u32(m)) {
            continue;
        }
        let trailing_ok =
            members.len() == end || (members.len() == end + 1 && is_uvec2(members[end]));
        if !trailing_ok {
            continue;
        }
        if found.is_some() {
            // Ambiguous multiple PushConstant blocks -> fail closed.
            return None;
        }
        found = Some((pc_var, va_base));
    }
    found
}

fn is_atomic_op(op: u32) -> bool {
    matches!(
        op,
        OP_ATOMIC_LOAD
            | OP_ATOMIC_STORE
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
            | OP_ATOMIC_I_INCREMENT
            | OP_ATOMIC_I_DECREMENT
            | OP_ATOMIC_I_ADD
            | OP_ATOMIC_I_SUB
            | OP_ATOMIC_S_MIN
            | OP_ATOMIC_U_MIN
            | OP_ATOMIC_S_MAX
            | OP_ATOMIC_U_MAX
            | OP_ATOMIC_AND
            | OP_ATOMIC_OR
            | OP_ATOMIC_XOR
            | OP_ATOMIC_FLAG_TEST_AND_SET
            | OP_ATOMIC_FLAG_CLEAR
            | OP_ATOMIC_F_MIN_EXT
            | OP_ATOMIC_F_MAX_EXT
            | OP_ATOMIC_F_ADD_EXT
    )
}

/// Structurally verify whether `func` is a sound, read-only, `DontInline` VA->BDA binary-search
/// translation helper anchored exclusively to `pc_var` members `[va_base .. va_base + 8)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_verified_va_translate_helper(
    words: &[u32],
    func: &SpirvFunc,
    pc_var: u32,
    va_base: usize,
    bool_types: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_false_ids: &HashSet<u32>,
) -> bool {
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_uvec2 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
    };
    let is_uvec4 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 4 && is_u32(elem))
    };
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        is_u32(ty).then_some(raw)
    };

    // 1. Function control & exact signature: `DontInline` `(uvec2, u32, bool) -> { uvec2, bool }`.
    if (func.func_control & FUNC_CONTROL_DONT_INLINE) == 0 {
        return false;
    }
    if func.params.len() != 3 {
        return false;
    }
    let (p0_ty, p_guest_va) = func.params[0];
    let (p1_ty, p_access_bytes) = func.params[1];
    let (p2_ty, p_is_write) = func.params[2];
    if !is_uvec2(p0_ty) || !is_u32(p1_ty) || !bool_types.contains(&p2_ty) {
        return false;
    }
    let Some(ret_fields) = struct_members.get(&func.return_type) else {
        return false;
    };
    if ret_fields.len() != 2 || !is_uvec2(ret_fields[0]) || !bool_types.contains(&ret_fields[1]) {
        return false;
    }

    // 2. Build unique SSA def map and forbid any side-effecting op, call, or ConvertUToPtr.
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut has_loop_merge = false;
    let mut return_vals: Vec<u32> = Vec::new();
    let mut pc_ptr_member: HashMap<u32, usize> = HashMap::new();
    let mut pc_loaded_member: HashMap<u32, usize> = HashMap::new();
    let mut psb_bitcasts: Vec<(u32, u32, u32)> = Vec::new(); // (ptr_ty, res_id, src_addr)
    let mut psb_loads: HashMap<u32, u32> = HashMap::new(); // res_id -> ptr_id

    for inst in &func.insts {
        let ops = inst.ops(words);
        match inst.opcode {
            OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_FUNCTION_CALL
            | OP_CONVERT_U_TO_PTR | OP_RETURN => return false,
            op if is_atomic_op(op) => return false,
            OP_LOOP_MERGE => has_loop_merge = true,
            OP_RETURN_VALUE => {
                if ops.len() != 1 {
                    return false;
                }
                return_vals.push(ops[0]);
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                if ops.len() != 4 || ops[2] != pc_var {
                    return false;
                }
                let Some(member_idx) = const_u32_val(ops[3]).map(|m| m as usize) else {
                    return false;
                };
                if member_idx < va_base
                    || member_idx >= va_base + (VA_TABLE_SHADER_BINDING_DWORDS as usize)
                {
                    return false;
                }
                pc_ptr_member.insert(ops[1], member_idx - va_base);
            }
            OP_LOAD => {
                if ops.len() < 3 {
                    return false;
                }
                let res_ty = ops[0];
                let res_id = ops[1];
                let ptr_id = ops[2];
                if let Some(&rel_idx) = pc_ptr_member.get(&ptr_id) {
                    if !is_u32(res_ty) {
                        return false;
                    }
                    pc_loaded_member.insert(res_id, rel_idx);
                } else {
                    if !is_uvec4(res_ty) {
                        return false;
                    }
                    psb_loads.insert(res_id, ptr_id);
                }
            }
            OP_BITCAST => {
                if ops.len() != 3 {
                    return false;
                }
                if psb_ptr_types.contains(&ops[0]) {
                    let Some(&(sc, pointee)) = ptr_types.get(&ops[0]) else {
                        return false;
                    };
                    if sc != STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER || !is_uvec4(pointee) {
                        return false;
                    }
                    psb_bitcasts.push((ops[0], ops[1], ops[2]));
                }
            }
            _ => {}
        }

        // Record unique SSA definitions for structural pattern matching.
        let result_id = match inst.opcode {
            OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COPY_OBJECT
            | OP_BITCAST
            | OP_I_ADD
            | OP_I_SUB
            | OP_I_ADD_CARRY
            | OP_I_SUB_BORROW
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_LESS_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_AND
            | OP_PHI
                if ops.len() >= 2 =>
            {
                Some(ops[1])
            }
            _ => None,
        };
        if let Some(rid) = result_id
            && def_inst.insert(rid, inst).is_some()
        {
            return false;
        }
    }

    if !has_loop_merge || return_vals.is_empty() || psb_bitcasts.len() < 2 {
        return false;
    }

    // Require all 7 active VA-table header dwords (`table_lo/hi`, `entry_count`, `zero_lo/hi`,
    // `sink_lo/hi`) to be loaded from `[va_base .. va_base + 8)`.
    let mut seen_rel = [false; 8];
    for &rel in pc_loaded_member.values() {
        seen_rel[rel] = true;
    }
    if !(seen_rel[0]
        && seen_rel[1]
        && seen_rel[2]
        && seen_rel[4]
        && seen_rel[5]
        && seen_rel[6]
        && seen_rel[7])
    {
        return false;
    }

    let get_def = |id: u32, expected_op: u32| -> Option<&[u32]> {
        let inst = def_inst.get(&id)?;
        (inst.opcode == expected_op).then(|| inst.ops(words))
    };

    // Match 64-bit emulated addition: `(r_lo, r_hi) = (a_lo, a_hi) + (b_lo, b_hi)`
    // emitted via `OpIAddCarry(a_lo, b_lo)` + `OpIAdd(OpIAdd(a_hi, b_hi), carry)`
    // OR 32-bit carry form `OpIAdd(a_hi, carry)`.
    let match_add64_pair = |lo_id: u32, hi_id: u32| -> Option<((u32, u32), (u32, u32))> {
        let lo_ext = get_def(lo_id, OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let carry_struct = lo_ext[2];
        let addc = get_def(carry_struct, OP_I_ADD_CARRY)?;
        if addc.len() != 4 {
            return None;
        }
        let a_lo = addc[2];
        let b_lo = addc[3];

        let hi_add = get_def(hi_id, OP_I_ADD)?;
        if hi_add.len() != 4 {
            return None;
        }
        let is_carry = |id: u32| {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == carry_struct && ops[3] == 1)
        };
        let other_hi = if is_carry(hi_add[3]) {
            hi_add[2]
        } else if is_carry(hi_add[2]) {
            hi_add[3]
        } else {
            return None;
        };
        if let Some(hi_sum) = get_def(other_hi, OP_I_ADD)
            && hi_sum.len() == 4
        {
            Some(((a_lo, hi_sum[2]), (b_lo, hi_sum[3])))
        } else {
            // 64-bit + 32-bit carry form (`hi_add = a_hi + carry`, `b_hi = 0`).
            Some(((a_lo, other_hi), (b_lo, 0)))
        }
    };

    // Match 64-bit emulated subtraction: `(r_lo, r_hi) = (a_lo, a_hi) - (b_lo, b_hi)`.
    let match_sub64_pair = |lo_id: u32, hi_id: u32| -> Option<((u32, u32), (u32, u32))> {
        let lo_ext = get_def(lo_id, OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let borrow_struct = lo_ext[2];
        let subb = get_def(borrow_struct, OP_I_SUB_BORROW)?;
        if subb.len() != 4 {
            return None;
        }
        let hi_sub = get_def(hi_id, OP_I_SUB)?;
        if hi_sub.len() != 4 {
            return None;
        }
        let is_borrow = get_def(hi_sub[3], OP_COMPOSITE_EXTRACT)
            .is_some_and(|ops| ops.len() == 4 && ops[2] == borrow_struct && ops[3] == 1);
        if !is_borrow {
            return None;
        }
        let hi_diff = get_def(hi_sub[2], OP_I_SUB)?;
        if hi_diff.len() != 4 {
            return None;
        }
        Some(((subb[2], hi_diff[2]), (subb[3], hi_diff[3])))
    };

    let is_table_pair = |(lo, hi): (u32, u32)| -> bool {
        pc_loaded_member.get(&lo) == Some(&0) && pc_loaded_member.get(&hi) == Some(&1)
    };
    let is_guest_pair = |(lo, hi): (u32, u32)| -> bool {
        let lo_ok = get_def(lo, OP_COMPOSITE_EXTRACT)
            .is_some_and(|ops| ops.len() == 4 && ops[2] == p_guest_va && ops[3] == 0);
        let hi_ok = get_def(hi, OP_COMPOSITE_EXTRACT)
            .is_some_and(|ops| ops.len() == 4 && ops[2] == p_guest_va && ops[3] == 1);
        lo_ok && hi_ok
    };

    // 3. First verify the `entry_count`-bounded binary-search induction (`0 <= lo <= hi <=
    //    entry_count`) and collect the exact set of structurally bounded table entry indices
    //    (`mid = lo + ((hi - lo) >> 1)` and `cand_idx = lo - 1`).
    //
    //    No guest-derived value, arbitrary constant, or unverified phi may ever be used as a
    //    table index (closing `table_bda + (guest_derived << 5)` OOB reads).
    let mut verified_table_indices: HashSet<u32> = HashSet::new();
    let mut verified_lo_phis: HashSet<u32> = HashSet::new();
    let is_select_of_pair = |sel_id: u32, a: u32, b: u32| -> bool {
        get_def(sel_id, OP_SELECT).is_some_and(|ops| {
            ops.len() == 5 && ((ops[3] == a && ops[4] == b) || (ops[3] == b && ops[4] == a))
        })
    };
    let is_add_const = |id: u32, base: u32, c: u32| -> bool {
        get_def(id, OP_I_ADD).is_some_and(|ops| {
            ops.len() == 4
                && ((ops[2] == base && const_u32_val(ops[3]) == Some(c))
                    || (ops[3] == base && const_u32_val(ops[2]) == Some(c)))
        })
    };
    for cmp_inst in &func.insts {
        if cmp_inst.opcode != OP_U_LESS_THAN {
            continue;
        }
        let cmp_ops = cmp_inst.ops(words);
        if cmp_ops.len() != 4 {
            continue;
        }
        let lo_phi = cmp_ops[2];
        let hi_phi = cmp_ops[3];
        let (Some(lo_ops), Some(hi_ops)) = (get_def(lo_phi, OP_PHI), get_def(hi_phi, OP_PHI))
        else {
            continue;
        };
        if lo_ops.len() != 6 || hi_ops.len() != 6 {
            continue;
        }
        // `lo_phi` initialized from constant 0; `hi_phi` initialized from `entry_count` (member +2).
        let lo_next = if const_u32_val(lo_ops[2]) == Some(0) {
            lo_ops[4]
        } else if const_u32_val(lo_ops[4]) == Some(0) {
            lo_ops[2]
        } else {
            continue;
        };
        let hi_next = if pc_loaded_member.get(&hi_ops[2]) == Some(&2) {
            hi_ops[4]
        } else if pc_loaded_member.get(&hi_ops[4]) == Some(&2) {
            hi_ops[2]
        } else {
            continue;
        };
        // Find `mid = lo_phi + ((hi_phi - lo_phi) >> 1)` whose `lo_next`/`hi_next` update
        // `lo_phi` -> `select(_, mid + 1, lo_phi)` and `hi_phi` -> `select(_, hi_phi, mid)`.
        for mid_inst in &func.insts {
            if mid_inst.opcode != OP_I_ADD {
                continue;
            }
            let m_ops = mid_inst.ops(words);
            if m_ops.len() != 4 {
                continue;
            }
            let mid_id = m_ops[1];
            let half_id = if m_ops[2] == lo_phi {
                m_ops[3]
            } else if m_ops[3] == lo_phi {
                m_ops[2]
            } else {
                continue;
            };
            let Some(shr_ops) = get_def(half_id, OP_SHIFT_RIGHT_LOGICAL) else {
                continue;
            };
            if shr_ops.len() != 4 || const_u32_val(shr_ops[3]) != Some(1) {
                continue;
            }
            let Some(sub_ops) = get_def(shr_ops[2], OP_I_SUB) else {
                continue;
            };
            if sub_ops.len() != 4 || sub_ops[2] != hi_phi || sub_ops[3] != lo_phi {
                continue;
            }
            if !is_select_of_pair(hi_next, hi_phi, mid_id) {
                continue;
            }
            let Some(lo_sel) = get_def(lo_next, OP_SELECT) else {
                continue;
            };
            if lo_sel.len() != 5 {
                continue;
            }
            let lo_update_ok = (lo_sel[4] == lo_phi && is_add_const(lo_sel[3], mid_id, 1))
                || (lo_sel[3] == lo_phi && is_add_const(lo_sel[4], mid_id, 1));
            if !lo_update_ok {
                continue;
            }
            verified_table_indices.insert(mid_id);
            verified_lo_phis.insert(lo_phi);
        }
    }
    if verified_table_indices.is_empty() {
        return false;
    }
    // Candidate index `idx = lo_phi - 1`, valid only when `lo_phi != 0` is checked.
    let lo_nz_checked: HashSet<u32> = func
        .insts
        .iter()
        .filter_map(|inst| {
            let ops = inst.ops(words);
            if inst.opcode == OP_I_NOT_EQUAL && ops.len() == 4 {
                if verified_lo_phis.contains(&ops[2]) && const_u32_val(ops[3]) == Some(0) {
                    return Some(ops[2]);
                }
                if verified_lo_phis.contains(&ops[3]) && const_u32_val(ops[2]) == Some(0) {
                    return Some(ops[3]);
                }
            }
            None
        })
        .collect();
    for inst in &func.insts {
        if inst.opcode == OP_I_SUB {
            let ops = inst.ops(words);
            if ops.len() == 4 && lo_nz_checked.contains(&ops[2]) && const_u32_val(ops[3]) == Some(1)
            {
                verified_table_indices.insert(ops[1]);
            }
        }
    }

    // 4. Verify EVERY PSB bitcast in `func` converts a `table_bda`-derived address (`table_bda +
    //    (idx << 5, idx >> 27)` where BOTH shifts consume the exact same `entry_count`-bounded
    //    index `idx` in `verified_table_indices`, OR `table_entry_addr + 16`), never `guest_va`
    //    or any guest-derived index!
    let mut table_entry_addr_pairs: HashSet<(u32, u32)> = HashSet::new();
    let mut table_base_ptr_to_entry: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut table_plus16_ptr_to_entry: HashMap<u32, (u32, u32)> = HashMap::new();

    // First pass over bitcasts to recognize `table_bda + (idx << 5, idx >> 27)`.
    for &(_, ptr_id, addr_id) in &psb_bitcasts {
        let Some(ctor) = get_def(addr_id, OP_COMPOSITE_CONSTRUCT) else {
            return false;
        };
        if ctor.len() != 4 {
            return false;
        }
        let (a_lo, a_hi) = (ctor[2], ctor[3]);
        if let Some((lhs, rhs)) = match_add64_pair(a_lo, a_hi)
            && is_table_pair(lhs)
        {
            let shl_idx = get_def(rhs.0, OP_SHIFT_LEFT_LOGICAL)
                .filter(|ops| ops.len() == 4 && const_u32_val(ops[3]) == Some(5))
                .map(|ops| ops[2]);
            let shr_idx = get_def(rhs.1, OP_SHIFT_RIGHT_LOGICAL)
                .filter(|ops| ops.len() == 4 && const_u32_val(ops[3]) == Some(27))
                .map(|ops| ops[2]);
            if let (Some(idx_lo), Some(idx_hi)) = (shl_idx, shr_idx)
                && idx_lo == idx_hi
                && verified_table_indices.contains(&idx_lo)
            {
                table_entry_addr_pairs.insert((a_lo, a_hi));
                table_base_ptr_to_entry.insert(ptr_id, (a_lo, a_hi));
            }
        }
    }
    // Second pass: every remaining PSB bitcast MUST be `table_entry_addr + 16`.
    for &(_, ptr_id, addr_id) in &psb_bitcasts {
        if table_base_ptr_to_entry.contains_key(&ptr_id) {
            continue;
        }
        let Some(ctor) = get_def(addr_id, OP_COMPOSITE_CONSTRUCT) else {
            return false;
        };
        if ctor.len() != 4 {
            return false;
        }
        let Some((lhs, rhs)) = match_add64_pair(ctor[2], ctor[3]) else {
            return false;
        };
        let off16_ok =
            const_u32_val(rhs.0) == Some(16) && (rhs.1 == 0 || const_u32_val(rhs.1) == Some(0));
        if table_entry_addr_pairs.contains(&lhs) && off16_ok {
            table_plus16_ptr_to_entry.insert(ptr_id, lhs);
        } else {
            return false;
        }
    }
    if table_base_ptr_to_entry.is_empty() || table_plus16_ptr_to_entry.is_empty() {
        return false;
    }

    // Verify every PSB load targets one of our verified table pointers, preserving each load's
    // originating `table_entry_addr` so `vec0` (`guest_va_start`/`byte_len`) and `vec1`
    // (`host_bda_start`) are proven to belong to the exact same `VaTableEntry`.
    let mut table_vec0_loads: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut table_vec1_loads: HashMap<u32, (u32, u32)> = HashMap::new();
    for (&res_id, &ptr_id) in &psb_loads {
        if let Some(&entry_addr) = table_base_ptr_to_entry.get(&ptr_id) {
            table_vec0_loads.insert(res_id, entry_addr);
        } else if let Some(&entry_addr) = table_plus16_ptr_to_entry.get(&ptr_id) {
            table_vec1_loads.insert(res_id, entry_addr);
        } else {
            return false;
        }
    }

    // 5. Recognizers for safe return address components:
    //    (a) `sentinel_bda`: `select(p_is_write, sink, zero) + (guest_lo & mask)` where
    //        `mask <= 0xFFF0 && mask % 16 == 0`.
    let is_sentinel_pair = |lo_id: u32, hi_id: u32| -> bool {
        let Some((lhs, rhs)) = match_add64_pair(lo_id, hi_id) else {
            return false;
        };
        if rhs.1 != 0 && const_u32_val(rhs.1) != Some(0) {
            return false;
        }
        let sel_lo_ok = get_def(lhs.0, OP_SELECT).is_some_and(|ops| {
            ops.len() == 5
                && ops[2] == p_is_write
                && pc_loaded_member.get(&ops[3]) == Some(&6)
                && pc_loaded_member.get(&ops[4]) == Some(&4)
        });
        let sel_hi_ok = get_def(lhs.1, OP_SELECT).is_some_and(|ops| {
            ops.len() == 5
                && ops[2] == p_is_write
                && pc_loaded_member.get(&ops[3]) == Some(&7)
                && pc_loaded_member.get(&ops[4]) == Some(&5)
        });
        if !sel_lo_ok || !sel_hi_ok {
            return false;
        }
        // Offset must be `guest_lo & mask` with `mask <= VA_SENTINEL_OFFSET_MASK_16` and 16B aligned.
        let Some(and_ops) = get_def(rhs.0, OP_BITWISE_AND) else {
            return false;
        };
        if and_ops.len() != 4 {
            return false;
        }
        let check_mask = |m_id: u32| -> bool {
            const_u32_val(m_id)
                .is_some_and(|m| u64::from(m) <= VA_SENTINEL_OFFSET_MASK_16 && (m & 0xF) == 0)
        };
        let is_guest_lo = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == p_guest_va && ops[3] == 0)
        };
        (is_guest_lo(and_ops[2]) && check_mask(and_ops[3]))
            || (is_guest_lo(and_ops[3]) && check_mask(and_ops[2]))
    };

    let is_sentinel_uvec2 = |id: u32| -> bool {
        get_def(id, OP_COMPOSITE_CONSTRUCT)
            .is_some_and(|ops| ops.len() == 4 && is_sentinel_pair(ops[2], ops[3]))
    };

    //    (b) `is_hit` predicate: `offset < byte_len && (rem_hi != 0 || p_access_bytes <= rem_lo)`
    //        over a `table_vec0_loads` entry.
    let extract_table_vec0_lane = |id: u32, lane: u32| -> Option<u32> {
        let ops = get_def(id, OP_COMPOSITE_EXTRACT)?;
        (ops.len() == 4 && ops[3] == lane && table_vec0_loads.contains_key(&ops[2]))
            .then_some(ops[2])
    };
    let extract_table_vec1_lane = |id: u32, lane: u32| -> Option<u32> {
        let ops = get_def(id, OP_COMPOSITE_EXTRACT)?;
        (ops.len() == 4 && ops[3] == lane && table_vec1_loads.contains_key(&ops[2]))
            .then_some(ops[2])
    };

    // Returns `Some((vec0_id, off_lo, off_hi))` when `cond_id` is a valid interval+size bounds
    // check (`offset < byte_len && access_bytes <= byte_len - offset`).
    let match_is_hit = |cond_id: u32| -> Option<(u32, u32, u32)> {
        let and_ops = get_def(cond_id, OP_LOGICAL_AND)?;
        if and_ops.len() != 4 {
            return None;
        }
        let off_lt_len_id = and_ops[2];
        let fits_id = and_ops[3];

        // `off_lt_len = (off_hi < len_hi) || (off_hi == len_hi && off_lo < len_lo)`
        let or_lt = get_def(off_lt_len_id, OP_LOGICAL_OR)?;
        if or_lt.len() != 4 {
            return None;
        }
        let hi_lt = get_def(or_lt[2], OP_U_LESS_THAN)?;
        let eq_and_lo = get_def(or_lt[3], OP_LOGICAL_AND)?;
        if hi_lt.len() != 4 || eq_and_lo.len() != 4 {
            return None;
        }
        let hi_eq = get_def(eq_and_lo[2], OP_I_EQUAL)?;
        let lo_lt = get_def(eq_and_lo[3], OP_U_LESS_THAN)?;
        if hi_eq.len() != 4 || lo_lt.len() != 4 {
            return None;
        }
        let (off_lo, len_lo) = (lo_lt[2], lo_lt[3]);
        let (off_hi, len_hi) = (hi_lt[2], hi_lt[3]);
        if hi_eq[2] != off_hi || hi_eq[3] != len_hi {
            return None;
        }
        let vec0_len = extract_table_vec0_lane(len_lo, 2)?;
        if extract_table_vec0_lane(len_hi, 3) != Some(vec0_len) {
            return None;
        }
        // `offset = guest_va - entry.guest_va_start` from the SAME `vec0_len`!
        let (sub_lhs, sub_rhs) = match_sub64_pair(off_lo, off_hi)?;
        if !is_guest_pair(sub_lhs)
            || extract_table_vec0_lane(sub_rhs.0, 0) != Some(vec0_len)
            || extract_table_vec0_lane(sub_rhs.1, 1) != Some(vec0_len)
        {
            return None;
        }

        // `fits = (rem_hi != 0) || (p_access_bytes <= rem_lo)` where `rem = byte_len - offset`.
        let or_fits = get_def(fits_id, OP_LOGICAL_OR)?;
        if or_fits.len() != 4 {
            return None;
        }
        let rem_hi_nz = get_def(or_fits[2], OP_I_NOT_EQUAL)?;
        let acc_le = get_def(or_fits[3], OP_U_LESS_THAN_EQUAL)?;
        if rem_hi_nz.len() != 4 || acc_le.len() != 4 {
            return None;
        }
        if const_u32_val(rem_hi_nz[3]) != Some(0) || acc_le[2] != p_access_bytes {
            return None;
        }
        let (rem_lo, rem_hi) = (acc_le[3], rem_hi_nz[2]);
        let (rsub_lhs, rsub_rhs) = match_sub64_pair(rem_lo, rem_hi)?;
        if rsub_lhs != (len_lo, len_hi) || rsub_rhs != (off_lo, off_hi) {
            return None;
        }
        Some((vec0_len, off_lo, off_hi))
    };

    //    (c) `cand_bda = OpCompositeConstruct(OpSelect(is_hit, hit_lo, sent_lo),
    //                                         OpSelect(is_hit, hit_hi, sent_hi))`
    //        where `hit = entry.host_bda_start + offset` and `(sent_lo, sent_hi)` is sentinel!
    let is_guarded_cand_uvec2 = |id: u32| -> bool {
        let Some(ctor) = get_def(id, OP_COMPOSITE_CONSTRUCT) else {
            return false;
        };
        if ctor.len() != 4 {
            return false;
        }
        let Some(sel_lo) = get_def(ctor[2], OP_SELECT) else {
            return false;
        };
        let Some(sel_hi) = get_def(ctor[3], OP_SELECT) else {
            return false;
        };
        if sel_lo.len() != 5 || sel_hi.len() != 5 || sel_lo[2] != sel_hi[2] {
            return false;
        }
        let Some((vec0_id, off_lo, off_hi)) = match_is_hit(sel_lo[2]) else {
            return false;
        };
        if !is_sentinel_pair(sel_lo[4], sel_hi[4]) {
            return false;
        }
        let Some((hit_lhs, hit_rhs)) = match_add64_pair(sel_lo[3], sel_hi[3]) else {
            return false;
        };
        if hit_rhs != (off_lo, off_hi) {
            return false;
        }
        let Some(vec1) = extract_table_vec1_lane(hit_lhs.0, 0) else {
            return false;
        };
        extract_table_vec1_lane(hit_lhs.1, 1) == Some(vec1)
            && table_vec0_loads.get(&vec0_id) == table_vec1_loads.get(&vec1)
    };

    // 6. Verify EVERY `OpReturnValue` returns `{ safe_bda, safe_valid }` via bounded recursion
    //    over `OpPhi` nodes.
    let check_safe_bda = |root_id: u32| -> bool {
        let mut stack = vec![root_id];
        let mut visited = HashSet::new();
        let mut saw_cand = false;
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            if visited.len() > 32 {
                return false;
            }
            if is_sentinel_uvec2(id) {
                continue;
            }
            if is_guarded_cand_uvec2(id) {
                saw_cand = true;
                continue;
            }
            if let Some(phi) = get_def(id, OP_PHI)
                && phi.len() >= 4
            {
                let mut i = 2;
                while i + 1 < phi.len() {
                    stack.push(phi[i]);
                    i += 2;
                }
                continue;
            }
            return false;
        }
        saw_cand
    };

    let check_safe_valid = |root_id: u32| -> bool {
        let mut stack = vec![root_id];
        let mut visited = HashSet::new();
        let mut saw_hit = false;
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            if visited.len() > 32 {
                return false;
            }
            if const_false_ids.contains(&id) {
                continue;
            }
            if match_is_hit(id).is_some() {
                saw_hit = true;
                continue;
            }
            if let Some(phi) = get_def(id, OP_PHI)
                && phi.len() >= 4
            {
                let mut i = 2;
                while i + 1 < phi.len() {
                    stack.push(phi[i]);
                    i += 2;
                }
                continue;
            }
            return false;
        }
        saw_hit
    };

    for ret_id in return_vals {
        let Some(ctor) = get_def(ret_id, OP_COMPOSITE_CONSTRUCT) else {
            return false;
        };
        if ctor.len() != 4 || ctor[0] != func.return_type {
            return false;
        }
        if !check_safe_bda(ctor[2]) || !check_safe_valid(ctor[3]) {
            return false;
        }
    }

    true
}

/// Structurally verified VA-guarded `OpBitcast` result IDs within one caller function.
#[derive(Default)]
pub(super) struct CallerVaGuardResult {
    /// Result IDs of `OpBitcast` instructions in `func` proven safely guarded by a verified
    /// VA-table helper call (matching `access_bytes`, `is_write`, and `valid_id` selection for
    /// atomics).
    pub(super) guarded_bitcast_ids: HashSet<u32>,
}

/// Analyze one caller function `func` and return the exact set of non-PSB -> PSB `OpBitcast`
/// result IDs structurally proven safe via a verified VA-table helper in `va_helper_ids`.
///
/// Any conversion that fails ANY safety invariant (wrong `is_write` for load/store, missing
/// `valid_id` selection guard for an atomic, `elem_bytes > access_bytes`, mismatched `call_res`,
/// or escaping/untracked pointer consumer) is omitted so the caller remains strictly fail-closed.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_va_guarded_bitcasts_in_caller(
    words: &[u32],
    func: &SpirvFunc,
    va_helper_ids: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    float32_types: &HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    psb_ptr_vals: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_true_ids: &HashSet<u32>,
    const_false_ids: &HashSet<u32>,
) -> CallerVaGuardResult {
    if va_helper_ids.is_empty() {
        return CallerVaGuardResult::default();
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

    #[derive(Clone, Copy)]
    struct VaCall {
        access_bytes: u32,
        is_write: bool,
    }

    struct RawBlock {
        /// `(merge_lbl, cond_id, true_lbl, false_lbl)` for `OpSelectionMerge` + `OpBranchConditional`.
        selection: Option<(u32, u32, u32, u32)>,
        succ_labels: Vec<u32>,
    }

    let mut va_calls: HashMap<u32, VaCall> = HashMap::new();
    let mut bda_to_call: HashMap<u32, u32> = HashMap::new();
    let mut valid_to_call: HashMap<u32, u32> = HashMap::new();
    let mut blocks: Vec<RawBlock> = Vec::new();
    let mut label_to_block: HashMap<u32, usize> = HashMap::new();
    let mut candidate_bitcasts: Vec<(usize, u32, u32, u32)> = Vec::new(); // (block_idx, ptr_ty, res_id, call_id)
    let mut cur_block: Option<usize> = None;
    let mut pending_merge: Option<u32> = None;
    let mut prev_was_sel_merge = false;
    let mut merge_conflict = false;
    let mut terminated = false;

    // Pass 1: track VA helper calls, extracts, candidate bitcasts, and CFG blocks.
    for inst in &func.insts {
        let ops = inst.ops(words);
        if inst.opcode == OP_LABEL {
            if ops.len() != 1 {
                return CallerVaGuardResult::default();
            }
            let lbl = ops[0];
            let idx = blocks.len();
            if label_to_block.insert(lbl, idx).is_some() {
                return CallerVaGuardResult::default();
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

        match inst.opcode {
            OP_FUNCTION_CALL if ops.len() == 6 && va_helper_ids.contains(&ops[2]) => {
                let res_id = ops[1];
                let access_id = ops[4];
                let write_id = ops[5];
                if let Some(access_bytes) = const_u32_val(access_id)
                    && access_bytes > 0
                {
                    let is_write = if const_true_ids.contains(&write_id) {
                        Some(true)
                    } else if const_false_ids.contains(&write_id) {
                        Some(false)
                    } else {
                        None
                    };
                    if let Some(is_write) = is_write {
                        va_calls.insert(
                            res_id,
                            VaCall {
                                access_bytes,
                                is_write,
                            },
                        );
                    }
                }
            }
            OP_COMPOSITE_EXTRACT if ops.len() == 4 => {
                let call_id = ops[2];
                if va_calls.contains_key(&call_id) {
                    if ops[3] == 0 {
                        bda_to_call.insert(ops[1], call_id);
                    } else if ops[3] == 1 {
                        valid_to_call.insert(ops[1], call_id);
                    }
                }
            }
            OP_COPY_OBJECT if ops.len() == 3 => {
                if let Some(&cid) = bda_to_call.get(&ops[2]) {
                    bda_to_call.insert(ops[1], cid);
                }
                if let Some(&cid) = valid_to_call.get(&ops[2]) {
                    valid_to_call.insert(ops[1], cid);
                }
            }
            OP_BITCAST
                if ops.len() == 3
                    && psb_ptr_types.contains(&ops[0])
                    && !psb_ptr_vals.contains(&ops[2]) =>
            {
                if let (Some(b_idx), Some(&call_id)) = (cur_block, bda_to_call.get(&ops[2]))
                    && !terminated
                {
                    candidate_bitcasts.push((b_idx, ops[0], ops[1], call_id));
                }
            }
            _ => {}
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

    if candidate_bitcasts.is_empty() || blocks.is_empty() {
        return CallerVaGuardResult::default();
    }

    // Build CFG adjacency & entry reachability.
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

    // Collect `valid_id` selection headers for guarding atomic consumers.
    struct ValidGuardHeader {
        hdr_idx: usize,
        true_idx: usize,
        merge_idx: usize,
        call_id: u32,
        region_cache: Option<Vec<bool>>,
    }
    let mut valid_headers: Vec<ValidGuardHeader> = Vec::new();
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
        let Some(&call_id) = valid_to_call.get(&cond_id) else {
            continue;
        };
        let (Some(&merge_idx), Some(&true_idx)) = (
            label_to_block.get(&merge_lbl),
            label_to_block.get(&true_lbl),
        ) else {
            continue;
        };
        valid_headers.push(ValidGuardHeader {
            hdr_idx: h_idx,
            true_idx,
            merge_idx,
            call_id,
            region_cache: None,
        });
    }

    let header_guards_block = |gh: &mut ValidGuardHeader, target_idx: usize| -> bool {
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

    let is_block_valid_guarded_for_call =
        |headers: &mut [ValidGuardHeader], b_idx: usize, call_id: u32| -> bool {
            headers
                .iter_mut()
                .any(|gh| gh.call_id == call_id && header_guards_block(gh, b_idx))
        };

    // Pass 2: verify every candidate bitcast's element width and ALL uses of its resulting PSB ptr.
    // Map each instruction with its owning block index for consumer validation.
    let mut inst_blocks: Vec<Option<usize>> = Vec::with_capacity(func.insts.len());
    let mut b_cur: Option<usize> = None;
    for inst in &func.insts {
        if inst.opcode == OP_LABEL {
            b_cur = label_to_block.get(&inst.ops(words)[0]).copied();
        }
        inst_blocks.push(b_cur);
    }

    let mut guarded_bitcast_ids = HashSet::new();
    for (bc_block, ptr_ty, ptr_res_id, call_id) in candidate_bitcasts {
        let Some(call) = va_calls.get(&call_id).copied() else {
            continue;
        };
        let Some(elem_bytes) = psb_ptr_elem_bytes(ptr_ty) else {
            continue;
        };
        if elem_bytes > call.access_bytes {
            continue;
        }

        // Collect all transitive aliases of `ptr_res_id` (only `OpCopyObject` and PSB->PSB bitcast
        // preserving `elem_bytes <= call.access_bytes`).
        let mut ptr_set: HashSet<u32> = HashSet::new();
        ptr_set.insert(ptr_res_id);
        let mut alias_changed = true;
        while alias_changed {
            alias_changed = false;
            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_COPY_OBJECT if ops.len() == 3 && ptr_set.contains(&ops[2]) => {
                        alias_changed |= ptr_set.insert(ops[1]);
                    }
                    OP_BITCAST
                        if ops.len() == 3
                            && psb_ptr_types.contains(&ops[0])
                            && ptr_set.contains(&ops[2]) =>
                    {
                        if psb_ptr_elem_bytes(ops[0]).is_some_and(|eb| eb <= call.access_bytes) {
                            alias_changed |= ptr_set.insert(ops[1]);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Verify EVERY instruction referencing any ID in `ptr_set`.
        let mut all_uses_safe = true;
        let mut saw_consumer = false;
        for (inst, &b_opt) in func.insts.iter().zip(inst_blocks.iter()) {
            let ops = inst.ops(words);
            // Skip the defining bitcast / alias itself (check operands, not result ID).
            let operand_slice = match inst.opcode {
                OP_LOAD
                | OP_COPY_OBJECT
                | OP_BITCAST
                | OP_FUNCTION_CALL
                | OP_PHI
                | OP_SELECT
                | OP_COMPOSITE_CONSTRUCT
                | OP_COMPOSITE_EXTRACT
                | OP_ATOMIC_LOAD
                | OP_ATOMIC_EXCHANGE
                | OP_ATOMIC_COMPARE_EXCHANGE
                | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
                | OP_ATOMIC_I_INCREMENT
                | OP_ATOMIC_I_DECREMENT
                | OP_ATOMIC_I_ADD
                | OP_ATOMIC_I_SUB
                | OP_ATOMIC_S_MIN
                | OP_ATOMIC_U_MIN
                | OP_ATOMIC_S_MAX
                | OP_ATOMIC_U_MAX
                | OP_ATOMIC_AND
                | OP_ATOMIC_OR
                | OP_ATOMIC_XOR
                | OP_ATOMIC_FLAG_TEST_AND_SET
                | OP_ATOMIC_F_MIN_EXT
                | OP_ATOMIC_F_MAX_EXT
                | OP_ATOMIC_F_ADD_EXT
                    if ops.len() >= 2 =>
                {
                    &ops[2..]
                }
                _ => ops,
            };
            if !operand_slice.iter().any(|id| ptr_set.contains(id)) {
                continue;
            }
            let Some(use_block) = b_opt else {
                all_uses_safe = false;
                break;
            };
            match inst.opcode {
                OP_COPY_OBJECT if ops.len() == 3 && ptr_set.contains(&ops[1]) => {}
                OP_BITCAST
                    if ops.len() == 3
                        && psb_ptr_types.contains(&ops[0])
                        && ptr_set.contains(&ops[1]) => {}
                OP_LOAD if ops.len() >= 3 && ptr_set.contains(&ops[2]) => {
                    saw_consumer = true;
                    // Loads require `is_write == false` (zero sentinel on miss) OR strict
                    // `valid_id` selection guarding!
                    if psb_ptr_types.contains(&ops[0]) {
                        all_uses_safe = false;
                        break;
                    }
                    if call.is_write
                        && !is_block_valid_guarded_for_call(&mut valid_headers, use_block, call_id)
                    {
                        all_uses_safe = false;
                        break;
                    }
                }
                OP_STORE
                    if ops.len() >= 2
                        && ptr_set.contains(&ops[0])
                        && !ptr_set.contains(&ops[1]) =>
                {
                    saw_consumer = true;
                    // Stores require `is_write == true` (sink sentinel on miss) OR strict
                    // `valid_id` selection guarding!
                    if !call.is_write
                        && !is_block_valid_guarded_for_call(&mut valid_headers, use_block, call_id)
                    {
                        all_uses_safe = false;
                        break;
                    }
                }
                OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR
                    if !ops.is_empty()
                        && ptr_set.contains(&ops[0])
                        && !ops[1..].iter().any(|id| ptr_set.contains(id)) =>
                {
                    saw_consumer = true;
                    // Atomics MUST be inside the true-edge selection of the SAME call's `valid_id`!
                    if !is_block_valid_guarded_for_call(&mut valid_headers, use_block, call_id) {
                        all_uses_safe = false;
                        break;
                    }
                }
                op if is_atomic_op(op)
                    && ops.len() >= 3
                    && ptr_set.contains(&ops[2])
                    && !ops[3..].iter().any(|id| ptr_set.contains(id)) =>
                {
                    saw_consumer = true;
                    // Atomics (including OpAtomicLoad in CAS loops!) MUST be strictly inside the
                    // true-edge selection region of the SAME call's `valid_id`!
                    if !is_block_valid_guarded_for_call(&mut valid_headers, use_block, call_id) {
                        all_uses_safe = false;
                        break;
                    }
                }
                _ => {
                    all_uses_safe = false;
                    break;
                }
            }
        }

        // Also ensure a bitcast with zero consumers cannot bypass fail-closed admission if unused,
        // or if all uses are verified safe (and `bc_block` is valid).
        let _ = bc_block;
        if all_uses_safe && saw_consumer {
            guarded_bitcast_ids.insert(ptr_res_id);
        }
    }

    CallerVaGuardResult {
        guarded_bitcast_ids,
    }
}
