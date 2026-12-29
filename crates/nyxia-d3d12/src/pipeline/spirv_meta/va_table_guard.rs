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
use crate::cmdlist::va_table::{
    VA_ENTRY_FLAG_WRITE_PROTECTED, VA_SENTINEL_OFFSET_MASK_16, VA_SENTINEL_TAIL_SLACK_BYTES,
    VA_TABLE_SHADER_BINDING_DWORDS,
};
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
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_I_ADD_CARRY: u32 = 149;
const OP_I_SUB_BORROW: u32 = 150;
const OP_LOGICAL_OR: u32 = 166;
const OP_LOGICAL_AND: u32 = 167;
const OP_LOGICAL_NOT: u32 = 168;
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
        let trailing_ok = members.len() == end
            || (members.len() == end + 1 && is_uvec2(members[end]))
            || (members.len() == end + 2 && is_u32(members[end]) && is_u32(members[end + 1]))
            || (members.len() == end + 3
                && is_u32(members[end])
                && is_u32(members[end + 1])
                && is_uvec2(members[end + 2]));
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

/// Structurally verified `#1019`/`#1067`/`#1140` trailing 2-dword software BVH + `F_va` telemetry
/// `PushConstant` metadata returned by [`find_bvh_telemetry_pc_members`].
pub(super) struct VerifiedBvhTelemetryPc {
    pub(super) pc_var: u32,
    pub(super) telem_lo: usize,
    pub(super) atomic_fns: HashSet<u32>,
    pub(super) sample_fns: HashSet<u32>,
    /// Functions that directly dereference `telem_bda + {64, 68, 72, 76}` via `atomic_fns` or
    /// call `sample_fns` (`+80`, `+96..+224`).
    /// Callers MUST verify that every ID in this set is a structurally verified `F_va` helper
    /// (`is_verified_va_translate_helper`); otherwise telemetry verification fails closed.
    pub(super) fva_direct_telem_fns: HashSet<u32>,
}

/// Locate all structurally verified `DontInline` `guarded_phys_atomic_helper(u64, u32, bool) -> u32`
/// functions executing strictly one `allowed`-guarded Device(1)/Relaxed(0) `OpAtomicIAdd` on
/// `OpConvertUToPtr(addr)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_verified_telem_atomic_fns(
    words: &[u32],
    funcs: &[super::parse::SpirvFunc],
    entry_ids: &[u32],
    bool_types: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> HashSet<u32> {
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_u64 = |ty: u32| int64_types.get(&ty) == Some(&0);
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        is_u32(ty).then_some(raw)
    };
    let mut telem_atomic_fns: HashSet<u32> = HashSet::new();
    for f in funcs {
        if entry_ids.contains(&f.id)
            || (f.func_control & FUNC_CONTROL_DONT_INLINE) == 0
            || f.params.len() != 3
            || !is_u64(f.params[0].0)
            || !is_u32(f.params[1].0)
            || !bool_types.contains(&f.params[2].0)
            || !is_u32(f.return_type)
        {
            continue;
        }
        let p_addr = f.params[0].1;
        let p_val = f.params[1].1;
        let p_allowed = f.params[2].1;
        let mut saw_convert = None;
        let mut saw_atomic = false;
        let mut saw_guard = false;
        let mut clean = true;
        for inst in &f.insts {
            let ops = inst.ops(words);
            match inst.opcode {
                OP_LABEL | OP_BRANCH | OP_RETURN_VALUE | OP_PHI => {}
                OP_SELECTION_MERGE => {}
                OP_BRANCH_CONDITIONAL if ops.len() >= 3 && ops[0] == p_allowed => {
                    saw_guard = true;
                }
                OP_CONVERT_U_TO_PTR
                    if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) && ops[2] == p_addr =>
                {
                    if saw_convert.is_some() {
                        clean = false;
                        break;
                    }
                    saw_convert = Some(ops[1]);
                }
                OP_ATOMIC_I_ADD
                    if ops.len() == 6
                        && is_u32(ops[0])
                        && Some(ops[2]) == saw_convert
                        && const_u32_val(ops[3]) == Some(1)
                        && const_u32_val(ops[4]) == Some(0)
                        && ops[5] == p_val =>
                {
                    if saw_atomic || !saw_guard {
                        clean = false;
                        break;
                    }
                    saw_atomic = true;
                }
                _ => {
                    clean = false;
                    break;
                }
            }
        }
        if clean && saw_convert.is_some() && saw_atomic && saw_guard {
            telem_atomic_fns.insert(f.id);
        }
    }
    telem_atomic_fns
}

/// The operands of the next instruction, if it is an `opcode`.
fn next_ops<'w>(
    insts: &mut std::slice::Iter<'_, SpirvFuncInst>,
    words: &'w [u32],
    opcode: u32,
) -> Option<&'w [u32]> {
    let inst = insts.next()?;
    (inst.opcode == opcode).then(|| inst.ops(words))
}

/// The result id and operands of the next instruction, if it is an `opcode` of an accepted type.
fn next_value<'w>(
    insts: &mut std::slice::Iter<'_, SpirvFuncInst>,
    words: &'w [u32],
    opcode: u32,
    ty_ok: impl Fn(u32) -> bool,
) -> Option<(u32, &'w [u32])> {
    let ops = next_ops(insts, words, opcode)?;
    (ops.len() >= 2 && ty_ok(ops[0])).then(|| (ops[1], &ops[2..]))
}

/// Locate the miss-record helpers `(rec: uvec2, granule: u32, is_write: bool, miss: bool) -> u32`
/// whose body is exactly what the emitters write: behind `miss`, one `Device`-scope relaxed atomic
/// add of 1 to the read or write counter at `rec`, and one store of `granule` to the slot of the
/// read or write array that `granule & (VA_MISS_SLOTS - 1)` selects. Nothing else: no call, no
/// load, no second write. The address `rec` itself is checked at the call
/// ([`is_verified_va_translate_helper`], [`confine_va_miss_fns`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn find_verified_va_miss_fns(
    words: &[u32],
    funcs: &[SpirvFunc],
    entry_ids: &[u32],
    bool_types: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> HashSet<u32> {
    use crate::rt_control::{
        VA_MISS_READ_SLOTS_OFFSET, VA_MISS_SLOTS, VA_MISS_WRITE_COUNT_OFFSET,
        VA_MISS_WRITE_SLOTS_OFFSET,
    };
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_uvec2 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
    };
    let is_carry = |ty: u32| {
        struct_members
            .get(&ty)
            .is_some_and(|m| m.len() == 2 && m.iter().all(|&ty| is_u32(ty)))
    };
    let is_u32_ptr = |ty: u32| {
        psb_ptr_types.contains(&ty)
            && ptr_types.get(&ty).is_some_and(|&(class, pointee)| {
                class == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER && is_u32(pointee)
            })
    };
    let is_const = |id: u32, value: u32| {
        const_u32_words
            .get(&id)
            .is_some_and(|&(ty, raw)| is_u32(ty) && raw == value)
    };

    let body = |f: &SpirvFunc| -> Option<()> {
        let &[
            (rec_ty, rec),
            (granule_ty, granule),
            (write_ty, is_write),
            (miss_ty, miss),
        ] = f.params.as_slice()
        else {
            return None;
        };
        if !is_uvec2(rec_ty)
            || !is_u32(granule_ty)
            || !bool_types.contains(&write_ty)
            || !bool_types.contains(&miss_ty)
            || !is_u32(f.return_type)
        {
            return None;
        }
        let it = &mut f.insts.iter();
        next_ops(it, words, OP_LABEL)?;
        let merge = next_ops(it, words, OP_SELECTION_MERGE)?;
        let branch = next_ops(it, words, OP_BRANCH_CONDITIONAL)?;
        let count = next_ops(it, words, OP_LABEL)?;
        let done = *merge.first()?;
        if branch.len() != 3 || branch[0] != miss || branch[2] != done || count != [branch[1]] {
            return None;
        }

        let (rec_lo, a) = next_value(it, words, OP_COMPOSITE_EXTRACT, is_u32)?;
        (a == [rec, 0]).then_some(())?;
        let (rec_hi, a) = next_value(it, words, OP_COMPOSITE_EXTRACT, is_u32)?;
        (a == [rec, 1]).then_some(())?;
        // A `u32` pointer to `rec + off`, `off` a `u32`.
        let pointer = |it: &mut std::slice::Iter<'_, SpirvFuncInst>, off: u32| -> Option<u32> {
            let (sum, a) = next_value(it, words, OP_I_ADD_CARRY, is_carry)?;
            (a == [rec_lo, off]).then_some(())?;
            let (lo, a) = next_value(it, words, OP_COMPOSITE_EXTRACT, is_u32)?;
            (a == [sum, 0]).then_some(())?;
            let (carry, a) = next_value(it, words, OP_COMPOSITE_EXTRACT, is_u32)?;
            (a == [sum, 1]).then_some(())?;
            let (hi, a) = next_value(it, words, OP_I_ADD, is_u32)?;
            (a == [rec_hi, carry]).then_some(())?;
            let (address, a) = next_value(it, words, OP_COMPOSITE_CONSTRUCT, is_uvec2)?;
            (a == [lo, hi]).then_some(())?;
            let (ptr, a) = next_value(it, words, OP_BITCAST, is_u32_ptr)?;
            (a == [address]).then_some(ptr)
        };

        let (counter_off, a) = next_value(it, words, OP_SELECT, is_u32)?;
        (a.len() == 3
            && a[0] == is_write
            && is_const(a[1], VA_MISS_WRITE_COUNT_OFFSET)
            && is_const(a[2], 0))
        .then_some(())?;
        let counter = pointer(it, counter_off)?;
        let (_, a) = next_value(it, words, OP_ATOMIC_I_ADD, is_u32)?;
        // Pointer, scope `Device`, relaxed semantics, 1.
        (a.len() == 4 && a[0] == counter && is_const(a[1], 1) && is_const(a[2], 0)).then_some(())?;
        is_const(a[3], 1).then_some(())?;

        let (slot, a) = next_value(it, words, OP_BITWISE_AND, is_u32)?;
        (a.len() == 2 && a[0] == granule && is_const(a[1], VA_MISS_SLOTS - 1)).then_some(())?;
        let (slot_bytes, a) = next_value(it, words, OP_SHIFT_LEFT_LOGICAL, is_u32)?;
        (a.len() == 2 && a[0] == slot && is_const(a[1], 2)).then_some(())?;
        let (array, a) = next_value(it, words, OP_SELECT, is_u32)?;
        (a.len() == 3
            && a[0] == is_write
            && is_const(a[1], VA_MISS_WRITE_SLOTS_OFFSET)
            && is_const(a[2], VA_MISS_READ_SLOTS_OFFSET))
        .then_some(())?;
        let (slot_off, a) = next_value(it, words, OP_I_ADD, is_u32)?;
        (a == [array, slot_bytes]).then_some(())?;
        let slot_ptr = pointer(it, slot_off)?;
        // `Aligned 4`.
        (next_ops(it, words, OP_STORE)? == [slot_ptr, granule, 2, 4]).then_some(())?;
        (next_ops(it, words, OP_BRANCH)? == [done]).then_some(())?;
        (next_ops(it, words, OP_LABEL)? == [done]).then_some(())?;
        let ret = next_ops(it, words, OP_RETURN_VALUE)?;
        (ret.len() == 1 && is_const(ret[0], 0) && it.next().is_none()).then_some(())
    };

    funcs
        .iter()
        .filter(|f| {
            !entry_ids.contains(&f.id)
                && (f.func_control & FUNC_CONTROL_DONT_INLINE) != 0
                && body(f).is_some()
        })
        .map(|f| f.id)
        .collect()
}

/// The `va_miss_fns` that the verified translate `helpers` call, or `None` when any other function
/// calls one: a miss helper writes through its argument, which is only proven for those helpers.
pub(super) fn confine_va_miss_fns(
    words: &[u32],
    funcs: &[SpirvFunc],
    va_miss_fns: &HashSet<u32>,
    helpers: &HashSet<u32>,
) -> Option<HashSet<u32>> {
    let mut used = HashSet::new();
    for f in funcs {
        for inst in &f.insts {
            let ops = inst.ops(words);
            if inst.opcode == OP_FUNCTION_CALL && ops.len() >= 3 && va_miss_fns.contains(&ops[2]) {
                if !helpers.contains(&f.id) {
                    return None;
                }
                used.insert(ops[2]);
            }
        }
    }
    Some(used)
}

/// Locate all structurally verified `DontInline` bounded `F_va` miss-sample helpers
/// `(telem_bda: u64, va_lo: u32, va_hi: u32, kind_access: u32, cond: bool) -> u32`
/// (`#1140`, `#1143`).
///
/// Strictly accepts only functions whose exact 5-block structured CFG guarantees:
/// 1. All PSB accesses are dominated solely by the true edge of `cond` (`param4`).
/// 2. Sub-ring selection is `is_read = ((param3 >> 28) == 1)`.
/// 3. The ONLY atomic op is a Device(1)/Relaxed(0) `OpAtomicIAdd(..., 1)` at
///    `param0 + select(is_read, 80, 84)`.
/// 4. All `OpStore`s are dominated solely by the true edge of `slot < FVA_TELEMETRY_SUBRING_COUNT`
///    (`OpULessThan(slot, 4)`) AND write strictly `[param1, param2, param3]` to
///    `param0 + select(is_read, 96, 160) + (u64(slot) << 4) + {0, 4, 8}`, plus optionally one
///    constant (the shader tag) at `+12`, keeping reads in
///    `[96, 160)` and writes in `[160, 224)` (`<= 256`).
/// 5. Returns constant `u32(0)` with zero extra side effects or calls.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_verified_fva_miss_sample_fns(
    words: &[u32],
    funcs: &[SpirvFunc],
    entry_ids: &[u32],
    bool_types: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
) -> HashSet<u32> {
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_u64 = |ty: u32| int64_types.get(&ty) == Some(&0);
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        is_u32(ty).then_some(raw)
    };
    let const_u64_val = |id: u32| -> Option<u64> {
        let &(ty, raw) = const_u64_words.get(&id)?;
        is_u64(ty).then_some(raw)
    };
    let is_add_u64_const = |ops: &[u32], base: u32, expected: u64| -> bool {
        ops.len() == 4
            && is_u64(ops[0])
            && ((ops[2] == base && const_u64_val(ops[3]) == Some(expected))
                || (ops[3] == base && const_u64_val(ops[2]) == Some(expected)))
    };

    let mut out: HashSet<u32> = HashSet::new();
    for f in funcs {
        if entry_ids.contains(&f.id)
            || (f.func_control & FUNC_CONTROL_DONT_INLINE) == 0
            || f.params.len() != 5
            || !is_u64(f.params[0].0)
            || !is_u32(f.params[1].0)
            || !is_u32(f.params[2].0)
            || !is_u32(f.params[3].0)
            || !bool_types.contains(&f.params[4].0)
            || !is_u32(f.return_type)
        {
            continue;
        }
        let p_bda = f.params[0].1;
        let p_va_lo = f.params[1].1;
        let p_va_hi = f.params[2].1;
        let p_kind_access = f.params[3].1;
        let p_cond = f.params[4].1;

        // Partition into exact basic blocks keyed by label ID.
        let mut blocks: HashMap<u32, Vec<&SpirvFuncInst>> = HashMap::new();
        let mut entry_lbl: Option<u32> = None;
        let mut cur_lbl: Option<u32> = None;
        let mut cfg_ok = true;
        for inst in &f.insts {
            let ops = inst.ops(words);
            if inst.opcode == OP_LABEL {
                if ops.len() != 1 || blocks.contains_key(&ops[0]) {
                    cfg_ok = false;
                    break;
                }
                if entry_lbl.is_none() {
                    entry_lbl = Some(ops[0]);
                }
                blocks.insert(ops[0], Vec::new());
                cur_lbl = Some(ops[0]);
            } else if let Some(lbl) = cur_lbl {
                let Some(block_insts) = blocks.get_mut(&lbl) else {
                    cfg_ok = false;
                    break;
                };
                block_insts.push(inst);
            } else {
                cfg_ok = false;
                break;
            }
        }
        if !cfg_ok || blocks.len() != 5 {
            continue;
        }
        let Some(entry_lbl) = entry_lbl else {
            continue;
        };

        // Block 0 (%entry): `OpSelectionMerge %merge; OpBranchConditional %p_cond %do_sample %merge`.
        let Some(entry_insts) = blocks.get(&entry_lbl) else {
            continue;
        };
        if entry_insts.len() != 2
            || entry_insts[0].opcode != OP_SELECTION_MERGE
            || entry_insts[1].opcode != OP_BRANCH_CONDITIONAL
        {
            continue;
        }
        let e_merge_ops = entry_insts[0].ops(words);
        let e_br_ops = entry_insts[1].ops(words);
        if e_merge_ops.len() != 2
            || e_br_ops.len() != 3
            || e_br_ops[0] != p_cond
            || e_br_ops[2] != e_merge_ops[0]
        {
            continue;
        }
        let outer_merge = e_merge_ops[0];
        let do_lbl = e_br_ops[1];
        if do_lbl == outer_merge || do_lbl == entry_lbl || outer_merge == entry_lbl {
            continue;
        }

        // Block 1 (%do_sample): `is_read = (kind_access >> 28) == 1`, cursor atomic at
        // `select(is_read, read_cursor, write_cursor)` of one bucket of one translation path,
        // `slot < FVA_TELEMETRY_SUBRING_COUNT`, nested selection.
        let Some(do_insts) = blocks.get(&do_lbl) else {
            continue;
        };
        let mut kind_bits: Option<u32> = None;
        let mut is_read_id: Option<u32> = None;
        let mut cursor_off: Option<u32> = None;
        let mut rings: Option<crate::rt_control::FvaSampleRings> = None;
        let mut cursor_addr: Option<u32> = None;
        let mut cursor_ptr: Option<u32> = None;
        let mut slot_id: Option<u32> = None;
        let mut in_ring_id: Option<u32> = None;
        let mut inner_merge: Option<u32> = None;
        let mut write_lbl: Option<u32> = None;
        let mut do_ok = do_insts.len() == 9;
        if do_ok {
            for (idx, inst) in do_insts.iter().enumerate() {
                let ops = inst.ops(words);
                match (idx, inst.opcode) {
                    (0, OP_SHIFT_RIGHT_LOGICAL)
                        if ops.len() == 4
                            && is_u32(ops[0])
                            && ops[2] == p_kind_access
                            && const_u32_val(ops[3]) == Some(28) =>
                    {
                        kind_bits = Some(ops[1]);
                    }
                    (1, OP_I_EQUAL)
                        if ops.len() == 4
                            && bool_types.contains(&ops[0])
                            && let Some(kb) = kind_bits
                            && ((ops[2] == kb
                                && const_u32_val(ops[3])
                                    == Some(u32::from(
                                        crate::rt_control::FVA_MISS_KIND_NONZERO_READ_MISS,
                                    )))
                                || (ops[3] == kb
                                    && const_u32_val(ops[2])
                                        == Some(u32::from(
                                            crate::rt_control::FVA_MISS_KIND_NONZERO_READ_MISS,
                                        )))) =>
                    {
                        is_read_id = Some(ops[1]);
                    }
                    (2, OP_SELECT)
                        if ops.len() == 5 && is_u64(ops[0]) && Some(ops[2]) == is_read_id =>
                    {
                        let cursors = (const_u64_val(ops[3]), const_u64_val(ops[4]));
                        rings = crate::rt_control::FvaSamplePath::ALL
                            .into_iter()
                            .flat_map(|path| {
                                (0..crate::rt_control::FVA_SAMPLE_BUCKETS)
                                    .map(move |bucket| path.rings(bucket))
                            })
                            .find(|r| cursors == (Some(r.read_cursor), Some(r.write_cursor)));
                        if rings.is_none() {
                            do_ok = false;
                            break;
                        }
                        cursor_off = Some(ops[1]);
                    }
                    (3, OP_I_ADD)
                        if ops.len() == 4
                            && is_u64(ops[0])
                            && let Some(co) = cursor_off
                            && ((ops[2] == p_bda && ops[3] == co)
                                || (ops[3] == p_bda && ops[2] == co)) =>
                    {
                        cursor_addr = Some(ops[1]);
                    }
                    (4, OP_CONVERT_U_TO_PTR)
                        if ops.len() == 3
                            && psb_ptr_types.contains(&ops[0])
                            && Some(ops[2]) == cursor_addr =>
                    {
                        cursor_ptr = Some(ops[1]);
                    }
                    (5, OP_ATOMIC_I_ADD)
                        if ops.len() == 6
                            && is_u32(ops[0])
                            && Some(ops[2]) == cursor_ptr
                            && const_u32_val(ops[3]) == Some(1)
                            && const_u32_val(ops[4]) == Some(0)
                            && const_u32_val(ops[5]) == Some(1) =>
                    {
                        slot_id = Some(ops[1]);
                    }
                    (6, OP_U_LESS_THAN)
                        if ops.len() == 4
                            && bool_types.contains(&ops[0])
                            && Some(ops[2]) == slot_id
                            && const_u32_val(ops[3])
                                == Some(crate::rt_control::FVA_TELEMETRY_SUBRING_COUNT as u32) =>
                    {
                        in_ring_id = Some(ops[1]);
                    }
                    (7, OP_SELECTION_MERGE) if ops.len() == 2 => {
                        inner_merge = Some(ops[0]);
                    }
                    (8, OP_BRANCH_CONDITIONAL)
                        if ops.len() == 3
                            && Some(ops[0]) == in_ring_id
                            && Some(ops[2]) == inner_merge =>
                    {
                        write_lbl = Some(ops[1]);
                    }
                    _ => {
                        do_ok = false;
                        break;
                    }
                }
            }
        }
        let (Some(is_read_id), Some(rings), Some(slot_id), Some(inner_merge), Some(write_lbl)) =
            (is_read_id, rings, slot_id, inner_merge, write_lbl)
        else {
            continue;
        };
        if !do_ok
            || inner_merge == entry_lbl
            || inner_merge == do_lbl
            || inner_merge == outer_merge
            || write_lbl == entry_lbl
            || write_lbl == do_lbl
            || write_lbl == outer_merge
            || write_lbl == inner_merge
        {
            continue;
        }

        // Block 2 (%write_slot): strictly writes `[va_lo, va_hi, kind_access]` at
        // `p_bda + select(is_read, read_base, write_base) + (u64(slot) << 4) + {0, 4, 8}` of the
        // same path as the cursors, optionally a constant at `+12`, then branches to
        // `%inner_merge`.
        let Some(write_insts) = blocks.get(&write_lbl) else {
            continue;
        };
        let mut slot64: Option<u32> = None;
        let mut slot_off: Option<u32> = None;
        let mut ring_base: Option<u32> = None;
        let mut base_off: Option<u32> = None;
        let mut base_addr: Option<u32> = None;
        let mut field_addrs: HashMap<u32, u64> = HashMap::new();
        let mut field_ptrs: HashMap<u32, u64> = HashMap::new();
        let mut stored_fields: u8 = 0;
        let mut saw_branch = false;
        let mut write_ok = true;
        for inst in write_insts {
            if saw_branch {
                write_ok = false;
                break;
            }
            let ops = inst.ops(words);
            match inst.opcode {
                OP_U_CONVERT
                    if slot64.is_none()
                        && ops.len() == 3
                        && is_u64(ops[0])
                        && ops[2] == slot_id =>
                {
                    slot64 = Some(ops[1]);
                }
                OP_SHIFT_LEFT_LOGICAL
                    if slot_off.is_none()
                        && ops.len() == 4
                        && is_u64(ops[0])
                        && Some(ops[2]) == slot64
                        && const_u64_val(ops[3]) == Some(4) =>
                {
                    slot_off = Some(ops[1]);
                }
                OP_SELECT
                    if ring_base.is_none()
                        && slot_off.is_some()
                        && ops.len() == 5
                        && is_u64(ops[0])
                        && ops[2] == is_read_id
                        && const_u64_val(ops[3]) == Some(rings.read_base)
                        && const_u64_val(ops[4]) == Some(rings.write_base) =>
                {
                    ring_base = Some(ops[1]);
                }
                OP_I_ADD
                    if base_off.is_none()
                        && let Some(rb) = ring_base
                        && let Some(so) = slot_off =>
                {
                    if ops.len() == 4
                        && is_u64(ops[0])
                        && ((ops[2] == rb && ops[3] == so) || (ops[3] == rb && ops[2] == so))
                    {
                        base_off = Some(ops[1]);
                    } else {
                        write_ok = false;
                        break;
                    }
                }
                OP_I_ADD if base_addr.is_none() && base_off.is_some() => {
                    let off = base_off.unwrap();
                    if ops.len() == 4
                        && is_u64(ops[0])
                        && ((ops[2] == p_bda && ops[3] == off)
                            || (ops[3] == p_bda && ops[2] == off))
                    {
                        base_addr = Some(ops[1]);
                        field_addrs.insert(ops[1], 0);
                    } else {
                        write_ok = false;
                        break;
                    }
                }
                OP_I_ADD if base_addr.is_some() => {
                    let ba = base_addr.unwrap();
                    if is_add_u64_const(ops, ba, 4) {
                        field_addrs.insert(ops[1], 4);
                    } else if is_add_u64_const(ops, ba, 8) {
                        field_addrs.insert(ops[1], 8);
                    } else if is_add_u64_const(ops, ba, 12) {
                        field_addrs.insert(ops[1], 12);
                    } else {
                        write_ok = false;
                        break;
                    }
                }
                OP_CONVERT_U_TO_PTR
                    if ops.len() == 3
                        && psb_ptr_types.contains(&ops[0])
                        && let Some(&foff) = field_addrs.get(&ops[2]) =>
                {
                    field_ptrs.insert(ops[1], foff);
                }
                OP_STORE
                    if ops.len() >= 2
                        && let Some(&foff) = field_ptrs.get(&ops[0]) =>
                {
                    let (expected_val, bit) = match foff {
                        0 => (p_va_lo, 1u8),
                        4 => (p_va_hi, 2u8),
                        8 => (p_kind_access, 4u8),
                        // The shader tag: a constant in the slot's last word.
                        12 if const_u32_val(ops[1]).is_some() => (ops[1], 8u8),
                        _ => {
                            write_ok = false;
                            break;
                        }
                    };
                    if ops[1] != expected_val || (stored_fields & bit) != 0 {
                        write_ok = false;
                        break;
                    }
                    stored_fields |= bit;
                }
                OP_BRANCH if ops.len() == 1 && ops[0] == inner_merge => {
                    saw_branch = true;
                }
                _ => {
                    write_ok = false;
                    break;
                }
            }
        }
        if !write_ok || !saw_branch || stored_fields & 0b111 != 0b111 {
            continue;
        }

        // Block 3 (%inner_merge): single unconditional branch to `%outer_merge`.
        let Some(inner_insts) = blocks.get(&inner_merge) else {
            continue;
        };
        if inner_insts.len() != 1
            || inner_insts[0].opcode != OP_BRANCH
            || inner_insts[0].ops(words) != [outer_merge]
        {
            continue;
        }

        // Block 4 (%outer_merge): single `OpReturnValue(const_u32(0))`.
        let Some(merge_insts) = blocks.get(&outer_merge) else {
            continue;
        };
        if merge_insts.len() != 1 || merge_insts[0].opcode != OP_RETURN_VALUE {
            continue;
        }
        let ret_ops = merge_insts[0].ops(words);
        if ret_ops.len() != 1 || const_u32_val(ret_ops[0]) != Some(0) {
            continue;
        }

        out.insert(f.id);
    }
    out
}

/// Compute the fixpoint set of `u64` `OpSelect` result IDs in `insts` whose both arms are either
/// base offsets satisfying `is_base_off` or already in the allowed set (handles arbitrary chained
/// `OpSelect` trees such as Gantry `gantry#236`'s box-outcome / child-tag counters and `F_va`'s
/// `{64, 68, 72}` selector).
fn collect_select_telem_offsets(
    words: &[u32],
    insts: &[SpirvFuncInst],
    is_u64: impl Fn(u32) -> bool,
    is_base_off: impl Fn(u32) -> bool,
) -> HashSet<u32> {
    let mut allowed: HashSet<u32> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for inst in insts {
            let ops = inst.ops(words);
            if inst.opcode == OP_SELECT
                && ops.len() == 5
                && is_u64(ops[0])
                && (is_base_off(ops[3]) || allowed.contains(&ops[3]))
                && (is_base_off(ops[4]) || allowed.contains(&ops[4]))
            {
                changed |= allowed.insert(ops[1]);
            }
        }
    }
    allowed
}

/// The push-constant variable and first member of the two telemetry address words, which follow the
/// guest root parameters and, after the address rewrite, the VA table binding.
pub(super) fn find_bvh_telemetry_slot(
    root_params: Option<&[RootParamMeta]>,
    pc_vars: &HashMap<u32, u32>,
    struct_members: &HashMap<u32, Vec<u32>>,
    int32_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
) -> Option<(u32, usize)> {
    let params = root_params?;
    let guest_end = count_guest_root_block_members(params);
    let va_need = VA_TABLE_SHADER_BINDING_DWORDS as usize;
    let telem_need = crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS as usize;
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_uvec2 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
    };
    let mut candidate: Option<(u32, usize)> = None;
    for (&pc_var, &st_ty) in pc_vars {
        let Some(members) = struct_members.get(&st_ty) else {
            continue;
        };
        let trailing_ok = |idx: usize| -> bool {
            members.len() == idx || (members.len() == idx + 1 && is_uvec2(members[idx]))
        };
        let telem_lo = if members.len() >= guest_end + telem_need
            && members[guest_end..guest_end + telem_need]
                .iter()
                .all(|&m| is_u32(m))
            && trailing_ok(guest_end + telem_need)
        {
            guest_end
        } else if members.len() >= guest_end + va_need + telem_need
            && members[guest_end..guest_end + va_need + telem_need]
                .iter()
                .all(|&m| is_u32(m))
            && trailing_ok(guest_end + va_need + telem_need)
        {
            guest_end + va_need
        } else {
            continue;
        };
        if candidate.is_some() {
            return None;
        }
        candidate = Some((pc_var, telem_lo));
    }
    candidate
}

/// Locate AND structurally verify the dedicated trailing 2-dword `#1019`/`#1067` software BVH +
/// `F_va` telemetry counter-BDA pair `(pc_var, telem_lo_member_idx)` strictly past all guest
/// `root_params` (and past the 8-dword private VA-table header when present, before any optional
/// trailing `sampler_table` `uvec2`).
///
/// Never relies on debug names (`OpName`). Fail-closed: returns `None` unless the module contains
/// a verified `DontInline` `guarded_phys_atomic_helper(u64, u32, bool) -> u32` executing only a
/// `cond`-guarded Device-scope relaxed `OpAtomicIAdd` AND every reachable load of `(telem_lo,
/// telem_hi)` is strictly confined to building `u64(lo) | (u64(hi) << 32)` and either:
/// - passing it to a Gantry helper that uses it exclusively for `bda != 0` checks and
///   `bda + offset` (4-byte aligned `offset < GANTRY_BVH_TELEMETRY_BUFFER_BYTES`, i.e.
///   `{0..=60}` step 4, including chained `OpSelect` trees) calls into that atomic helper with
///   constant addend `1`, OR
/// - using it directly inside a candidate `F_va` helper (recorded in `fva_direct_telem_fns` and
///   independently required to pass [`is_verified_va_translate_helper`]) exclusively for
///   `bda != 0` checks and `bda + offset` (`offset` in `{64, 68, 72}` or chained `OpSelect`s
///   thereof) calls into that atomic helper with constant addend `1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_bvh_telemetry_pc_members(
    words: &[u32],
    funcs: &[SpirvFunc],
    entry_ids: &[u32],
    root_params: Option<&[RootParamMeta]>,
    pc_vars: &HashMap<u32, u32>,
    struct_members: &HashMap<u32, Vec<u32>>,
    bool_types: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    ray_recorders: &HashSet<u32>,
) -> Option<VerifiedBvhTelemetryPc> {
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_u64 = |ty: u32| int64_types.get(&ty) == Some(&0);
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        is_u32(ty).then_some(raw)
    };
    let const_u64_val = |id: u32| -> Option<u64> {
        let &(ty, raw) = const_u64_words.get(&id)?;
        is_u64(ty).then_some(raw)
    };

    // 1. Candidate structural slot strictly past guest params.
    let (pc_var, telem_lo) =
        find_bvh_telemetry_slot(root_params, pc_vars, struct_members, int32_types, vec_types)?;
    let telem_hi = telem_lo + 1;

    // 2. Locate verified `DontInline` `guarded_phys_atomic_helper(u64, u32, bool) -> u32`
    //    and optional `#1140` bounded `F_va` miss-sample helpers.
    let telem_atomic_fns = find_verified_telem_atomic_fns(
        words,
        funcs,
        entry_ids,
        bool_types,
        int32_types,
        int64_types,
        psb_ptr_types,
        const_u32_words,
    );
    if telem_atomic_fns.is_empty() {
        return None;
    }
    let telem_sample_fns = find_verified_fva_miss_sample_fns(
        words,
        funcs,
        entry_ids,
        bool_types,
        int32_types,
        int64_types,
        psb_ptr_types,
        const_u32_words,
        const_u64_words,
    );

    // 3. Verify every access to `(pc_var, telem_lo)` and `(pc_var, telem_hi)` in every function
    //    only feeds `telem_bda = u64(lo) | (u64(hi) << 32)` either passed to a Gantry helper
    //    (`{0..=60}` step 4) or used directly by a candidate `F_va` helper (`{64, 68, 72, 76}`
    //    plus verified `telem_sample_fns` at `+80`, `+96..+224`).
    let func_by_id: HashMap<u32, &SpirvFunc> = funcs.iter().map(|f| (f.id, f)).collect();
    let is_gantry_telem_off = |id: u32| -> bool {
        const_u64_val(id).is_some_and(|off| {
            off < crate::rt_control::GANTRY_BVH_TELEMETRY_BUFFER_BYTES && off.is_multiple_of(4)
        })
    };
    let is_fva_telem_off = |id: u32| -> bool {
        const_u64_val(id).is_some_and(|off| {
            matches!(
                off,
                crate::rt_control::FVA_TELEMETRY_OFFSET_ALL_READ_MISSES
                    | crate::rt_control::FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES
                    | crate::rt_control::FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED
                    | crate::rt_control::FVA_TELEMETRY_OFFSET_NULL_READ_MISSES
            )
        })
    };
    let mut saw_any_telem_access = false;
    let mut checked_helper_params: HashSet<(u32, usize)> = HashSet::new();
    let mut fva_direct_telem_fns: HashSet<u32> = HashSet::new();

    for f in funcs {
        let mut lo_ptrs: HashSet<u32> = HashSet::new();
        let mut hi_ptrs: HashSet<u32> = HashSet::new();
        let mut lo_vals: HashSet<u32> = HashSet::new();
        let mut hi_vals: HashSet<u32> = HashSet::new();
        let mut lo64_vals: HashSet<u32> = HashSet::new();
        let mut hi64_vals: HashSet<u32> = HashSet::new();
        let mut hi_shifted_vals: HashSet<u32> = HashSet::new();
        let mut bda_vals: HashSet<u32> = HashSet::new();
        let mut fva_addr_vals: HashSet<u32> = HashSet::new();
        let mut tracked: HashSet<u32> = HashSet::new();

        for inst in &f.insts {
            let ops = inst.ops(words);
            if matches!(inst.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && ops.len() >= 4
                && ops[2] == pc_var
                && let Some(m) = const_u32_val(ops[3]).map(|v| v as usize)
                && (m == telem_lo || m == telem_hi)
            {
                if ops.len() != 4 {
                    return None;
                }
                saw_any_telem_access = true;
                tracked.insert(ops[1]);
                if m == telem_lo {
                    lo_ptrs.insert(ops[1]);
                } else {
                    hi_ptrs.insert(ops[1]);
                }
            }
        }
        if tracked.is_empty() {
            continue;
        }

        let fva_allowed_offs =
            collect_select_telem_offsets(words, &f.insts, is_u64, is_fva_telem_off);
        let mut saw_fva_direct_use = false;
        let mut saw_fva_atomic_call = false;

        for inst in &f.insts {
            let ops = inst.ops(words);
            let uses_slice = match inst.opcode {
                OP_LOAD
                | OP_U_CONVERT
                | OP_SHIFT_LEFT_LOGICAL
                | OP_BITWISE_OR
                | OP_I_NOT_EQUAL
                | OP_I_ADD
                | OP_FUNCTION_CALL
                    if ops.len() >= 2 =>
                {
                    &ops[2..]
                }
                _ => ops,
            };
            if !uses_slice.iter().any(|id| tracked.contains(id)) {
                continue;
            }
            match inst.opcode {
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                    if ops.len() == 4
                        && ops[2] == pc_var
                        && (lo_ptrs.contains(&ops[1]) || hi_ptrs.contains(&ops[1])) => {}
                OP_LOAD if ops.len() == 3 && is_u32(ops[0]) => {
                    if lo_ptrs.contains(&ops[2]) {
                        lo_vals.insert(ops[1]);
                        tracked.insert(ops[1]);
                    } else if hi_ptrs.contains(&ops[2]) {
                        hi_vals.insert(ops[1]);
                        tracked.insert(ops[1]);
                    } else {
                        return None;
                    }
                }
                OP_U_CONVERT if ops.len() == 3 && is_u64(ops[0]) => {
                    if lo_vals.contains(&ops[2]) {
                        lo64_vals.insert(ops[1]);
                        tracked.insert(ops[1]);
                    } else if hi_vals.contains(&ops[2]) {
                        hi64_vals.insert(ops[1]);
                        tracked.insert(ops[1]);
                    } else {
                        return None;
                    }
                }
                OP_SHIFT_LEFT_LOGICAL
                    if ops.len() == 4
                        && is_u64(ops[0])
                        && hi64_vals.contains(&ops[2])
                        && const_u64_val(ops[3]) == Some(32) =>
                {
                    hi_shifted_vals.insert(ops[1]);
                    tracked.insert(ops[1]);
                }
                OP_BITWISE_OR
                    if ops.len() == 4
                        && is_u64(ops[0])
                        && ((lo64_vals.contains(&ops[2]) && hi_shifted_vals.contains(&ops[3]))
                            || (lo64_vals.contains(&ops[3])
                                && hi_shifted_vals.contains(&ops[2]))) =>
                {
                    bda_vals.insert(ops[1]);
                    tracked.insert(ops[1]);
                }
                OP_I_NOT_EQUAL
                    if ops.len() == 4
                        && bool_types.contains(&ops[0])
                        && ((bda_vals.contains(&ops[2]) && const_u64_val(ops[3]) == Some(0))
                            || (bda_vals.contains(&ops[3])
                                && const_u64_val(ops[2]) == Some(0))) =>
                {
                    saw_fva_direct_use = true;
                }
                OP_I_ADD
                    if ops.len() == 4
                        && is_u64(ops[0])
                        && ((bda_vals.contains(&ops[2])
                            && (is_fva_telem_off(ops[3])
                                || fva_allowed_offs.contains(&ops[3])))
                            || (bda_vals.contains(&ops[3])
                                && (is_fva_telem_off(ops[2])
                                    || fva_allowed_offs.contains(&ops[2])))) =>
                {
                    saw_fva_direct_use = true;
                    fva_addr_vals.insert(ops[1]);
                    tracked.insert(ops[1]);
                }
                OP_FUNCTION_CALL if ops.len() >= 4 => {
                    let callee_id = ops[2];
                    if telem_atomic_fns.contains(&callee_id) {
                        if ops.len() != 6
                            || !fva_addr_vals.contains(&ops[3])
                            || const_u32_val(ops[4]) != Some(1)
                            || tracked.contains(&ops[4])
                            || tracked.contains(&ops[5])
                        {
                            return None;
                        }
                        saw_fva_direct_use = true;
                        saw_fva_atomic_call = true;
                    } else if telem_sample_fns.contains(&callee_id) {
                        if ops.len() != 8
                            || !is_u32(ops[0])
                            || !bda_vals.contains(&ops[3])
                            || ops[4..8].iter().any(|id| tracked.contains(id))
                        {
                            return None;
                        }
                        saw_fva_direct_use = true;
                        saw_fva_atomic_call = true;
                    } else if ray_recorders.contains(&callee_id) {
                        // A matched recorder takes the address first and nowhere else.
                        let args = &ops[3..];
                        if !args.first().is_some_and(|id| bda_vals.contains(id))
                            || args[1..].iter().any(|id| tracked.contains(id))
                        {
                            return None;
                        }
                    } else {
                        let args = &ops[3..];
                        for (arg_idx, arg_id) in args.iter().enumerate() {
                            if !tracked.contains(arg_id) {
                                continue;
                            }
                            if !bda_vals.contains(arg_id) {
                                return None;
                            }
                            checked_helper_params.insert((callee_id, arg_idx));
                        }
                    }
                }
                _ => return None,
            }
        }
        if saw_fva_direct_use {
            if !saw_fva_atomic_call {
                return None;
            }
            fva_direct_telem_fns.insert(f.id);
        }
    }
    if !saw_any_telem_access
        || (checked_helper_params.is_empty() && fva_direct_telem_fns.is_empty())
    {
        return None;
    }

    // 4. Verify each Gantry callee receiving `telem_bda` uses that parameter strictly for `!= 0`,
    //    `param + {0..=60}` step 4 (including chained `OpSelect` offset trees), and calls to
    //    `telem_atomic_fns` with constant addend `1`.
    for (callee_id, param_idx) in checked_helper_params {
        let callee = func_by_id.get(&callee_id)?;
        let &(param_ty, param_id) = callee.params.get(param_idx)?;
        if !is_u64(param_ty) {
            return None;
        }
        let allowed_offs =
            collect_select_telem_offsets(words, &callee.insts, is_u64, is_gantry_telem_off);
        let mut addr_vals: HashSet<u32> = HashSet::new();
        let mut saw_atomic_call = false;
        for inst in &callee.insts {
            let ops = inst.ops(words);
            let uses_slice = match inst.opcode {
                OP_I_NOT_EQUAL | OP_I_ADD | OP_FUNCTION_CALL if ops.len() >= 2 => &ops[2..],
                _ => ops,
            };
            let uses_param = uses_slice.contains(&param_id);
            let uses_addr = uses_slice.iter().any(|id| addr_vals.contains(id));
            if !uses_param && !uses_addr {
                continue;
            }
            match inst.opcode {
                OP_I_NOT_EQUAL
                    if uses_param
                        && !uses_addr
                        && ops.len() == 4
                        && bool_types.contains(&ops[0])
                        && ((ops[2] == param_id && const_u64_val(ops[3]) == Some(0))
                            || (ops[3] == param_id && const_u64_val(ops[2]) == Some(0))) => {}
                OP_I_ADD
                    if uses_param
                        && !uses_addr
                        && ops.len() == 4
                        && is_u64(ops[0])
                        && ((ops[2] == param_id
                            && (is_gantry_telem_off(ops[3])
                                || allowed_offs.contains(&ops[3])))
                            || (ops[3] == param_id
                                && (is_gantry_telem_off(ops[2])
                                    || allowed_offs.contains(&ops[2])))) =>
                {
                    addr_vals.insert(ops[1]);
                }
                OP_FUNCTION_CALL
                    if uses_addr
                        && !uses_param
                        && ops.len() == 6
                        && telem_atomic_fns.contains(&ops[2])
                        && addr_vals.contains(&ops[3])
                        && const_u32_val(ops[4]) == Some(1) =>
                {
                    saw_atomic_call = true;
                }
                OP_FUNCTION_CALL
                    if uses_param
                        && !uses_addr
                        && ops.len() > 3
                        && ray_recorders.contains(&ops[2])
                        && ops[3] == param_id
                        && !ops[4..].contains(&param_id) => {}
                _ => return None,
            }
        }
        if !saw_atomic_call {
            return None;
        }
    }

    Some(VerifiedBvhTelemetryPc {
        pc_var,
        telem_lo,
        atomic_fns: telem_atomic_fns,
        sample_fns: telem_sample_fns,
        fva_direct_telem_fns,
    })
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

/// Structurally verify whether `func` is a sound, read-only (modulo optional verified `#1067`
/// `F_va` telemetry increments at `{64, 68, 72, 76}` and `#1140` bounded miss-sample helper),
/// `DontInline` VA->BDA binary-search translation helper anchored exclusively to `pc_var` members
/// `[va_base .. va_base + 8)`.
///
/// It may call one of `va_miss_fns` ([`find_verified_va_miss_fns`]) once, with the miss record at
/// `sink + VA_MISS_RECORD_OFFSET`, its own `is_write` and a condition that requires a sink.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_verified_va_translate_helper(
    words: &[u32],
    func: &SpirvFunc,
    pc_var: u32,
    va_base: usize,
    bvh_telem: Option<(usize, &HashSet<u32>, &HashSet<u32>)>,
    va_miss_fns: &HashSet<u32>,
    bool_types: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    const_false_ids: &HashSet<u32>,
) -> bool {
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_u64 = |ty: u32| int64_types.get(&ty) == Some(&0);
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
    let const_u64_val = |id: u32| -> Option<u64> {
        let &(ty, raw) = const_u64_words.get(&id)?;
        is_u64(ty).then_some(raw)
    };

    // 1. Function control & exact signature: `DontInline` `(uvec2, u32, bool) -> { uvec2, bool }`,
    //    plus a trailing `u32` call-site index only alongside verified telemetry.
    if (func.func_control & FUNC_CONTROL_DONT_INLINE) == 0 {
        return false;
    }
    let takes_site = func.params.len() == 4 && bvh_telem.is_some() && is_u32(func.params[3].0);
    if func.params.len() != 3 && !takes_site {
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

    // 2. Build unique SSA def map and forbid any side-effecting op, ConvertUToPtr, or unverified call.
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut has_loop_merge = false;
    let mut return_vals: Vec<u32> = Vec::new();
    let mut pc_ptr_member: HashMap<u32, usize> = HashMap::new();
    let mut pc_loaded_member: HashMap<u32, usize> = HashMap::new();
    let mut telem_pc_ptr: HashMap<u32, bool> = HashMap::new(); // ptr_id -> is_hi
    let mut telem_loaded_lo: HashSet<u32> = HashSet::new();
    let mut telem_loaded_hi: HashSet<u32> = HashSet::new();
    let mut telem_atomic_calls: Vec<(u32, u32)> = Vec::new(); // (addr_id, cond_id)
    let mut telem_sample_calls: Vec<(u32, u32)> = Vec::new(); // (bda_id, cond_id)
    let mut psb_bitcasts: Vec<(u32, u32, u32)> = Vec::new(); // (ptr_ty, res_id, src_addr)
    let mut psb_loads: HashMap<u32, u32> = HashMap::new(); // res_id -> ptr_id
    let mut miss_call: Option<(u32, u32, u32)> = None; // (record address, is_write, miss)

    for inst in &func.insts {
        let ops = inst.ops(words);
        match inst.opcode {
            OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_CONVERT_U_TO_PTR | OP_RETURN => {
                return false;
            }
            op if is_atomic_op(op) => return false,
            OP_FUNCTION_CALL if ops.len() == 7 && va_miss_fns.contains(&ops[2]) => {
                if !is_u32(ops[0]) || miss_call.replace((ops[3], ops[5], ops[6])).is_some() {
                    return false;
                }
            }
            OP_FUNCTION_CALL => {
                let Some((_, atomic_fns, sample_fns)) = bvh_telem else {
                    return false;
                };
                if ops.len() == 6
                    && is_u32(ops[0])
                    && atomic_fns.contains(&ops[2])
                    && const_u32_val(ops[4]) == Some(1)
                {
                    telem_atomic_calls.push((ops[3], ops[5]));
                } else if ops.len() == 8 && is_u32(ops[0]) && sample_fns.contains(&ops[2]) {
                    telem_sample_calls.push((ops[3], ops[7]));
                } else {
                    return false;
                }
            }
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
                if member_idx >= va_base
                    && member_idx < va_base + (VA_TABLE_SHADER_BINDING_DWORDS as usize)
                {
                    pc_ptr_member.insert(ops[1], member_idx - va_base);
                } else if let Some((telem_lo, _, _)) = bvh_telem
                    && (member_idx == telem_lo || member_idx == telem_lo + 1)
                {
                    telem_pc_ptr.insert(ops[1], member_idx == telem_lo + 1);
                } else {
                    return false;
                }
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
                } else if let Some(&is_hi) = telem_pc_ptr.get(&ptr_id) {
                    if !is_u32(res_ty) {
                        return false;
                    }
                    if is_hi {
                        telem_loaded_hi.insert(res_id);
                    } else {
                        telem_loaded_lo.insert(res_id);
                    }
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
            | OP_U_CONVERT
            | OP_BITCAST
            | OP_I_ADD
            | OP_I_SUB
            | OP_I_ADD_CARRY
            | OP_I_SUB_BORROW
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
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
            | OP_FUNCTION_CALL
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

    // 2b. If any verified `F_va` telemetry atomic or miss-sample calls are present, prove each
    //     call targets `telem_bda` (strictly from `(telem_lo, telem_hi)` push constants; offsets
    //     `{64, 68, 72, 76}` for atomic calls) and is guarded by `telem_bda != 0` so `bda == 0`
    //     is a strict no-op.
    if !telem_atomic_calls.is_empty() || !telem_sample_calls.is_empty() {
        let is_fva_telem_off = |id: u32| -> bool {
            const_u64_val(id).is_some_and(|off| {
                matches!(
                    off,
                    crate::rt_control::FVA_TELEMETRY_OFFSET_ALL_READ_MISSES
                        | crate::rt_control::FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES
                        | crate::rt_control::FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED
                        | crate::rt_control::FVA_TELEMETRY_OFFSET_NULL_READ_MISSES
                )
            })
        };
        let fva_allowed_offs =
            collect_select_telem_offsets(words, &func.insts, is_u64, is_fva_telem_off);
        let is_telem_bda = |id: u32| -> bool {
            let Some(or_ops) = def_inst
                .get(&id)
                .filter(|i| i.opcode == OP_BITWISE_OR)
                .map(|i| i.ops(words))
            else {
                return false;
            };
            if or_ops.len() != 4 || !is_u64(or_ops[0]) {
                return false;
            }
            let is_lo64 = |v: u32| {
                def_inst.get(&v).is_some_and(|i| {
                    let ops = i.ops(words);
                    i.opcode == OP_U_CONVERT
                        && ops.len() == 3
                        && is_u64(ops[0])
                        && telem_loaded_lo.contains(&ops[2])
                })
            };
            let is_hi64_sh = |v: u32| {
                def_inst.get(&v).is_some_and(|i| {
                    let ops = i.ops(words);
                    i.opcode == OP_SHIFT_LEFT_LOGICAL
                        && ops.len() == 4
                        && is_u64(ops[0])
                        && const_u64_val(ops[3]) == Some(32)
                        && def_inst.get(&ops[2]).is_some_and(|cv| {
                            let c_ops = cv.ops(words);
                            cv.opcode == OP_U_CONVERT
                                && c_ops.len() == 3
                                && is_u64(c_ops[0])
                                && telem_loaded_hi.contains(&c_ops[2])
                        })
                })
            };
            (is_lo64(or_ops[2]) && is_hi64_sh(or_ops[3]))
                || (is_lo64(or_ops[3]) && is_hi64_sh(or_ops[2]))
        };
        let is_bda_nz = |id: u32, bda_id: u32| -> bool {
            def_inst.get(&id).is_some_and(|i| {
                let ops = i.ops(words);
                i.opcode == OP_I_NOT_EQUAL
                    && ops.len() == 4
                    && bool_types.contains(&ops[0])
                    && ((ops[2] == bda_id && const_u64_val(ops[3]) == Some(0))
                        || (ops[3] == bda_id && const_u64_val(ops[2]) == Some(0)))
            })
        };
        for &(addr_id, cond_id) in &telem_atomic_calls {
            let Some(add_ops) = def_inst
                .get(&addr_id)
                .filter(|i| i.opcode == OP_I_ADD)
                .map(|i| i.ops(words))
            else {
                return false;
            };
            if add_ops.len() != 4 || !is_u64(add_ops[0]) {
                return false;
            }
            let bda_id = if is_telem_bda(add_ops[2])
                && (is_fva_telem_off(add_ops[3]) || fva_allowed_offs.contains(&add_ops[3]))
            {
                add_ops[2]
            } else if is_telem_bda(add_ops[3])
                && (is_fva_telem_off(add_ops[2]) || fva_allowed_offs.contains(&add_ops[2]))
            {
                add_ops[3]
            } else {
                return false;
            };
            let cond_guarded = is_bda_nz(cond_id, bda_id)
                || def_inst.get(&cond_id).is_some_and(|i| {
                    let ops = i.ops(words);
                    i.opcode == OP_LOGICAL_AND
                        && ops.len() == 4
                        && (is_bda_nz(ops[2], bda_id) || is_bda_nz(ops[3], bda_id))
                });
            if !cond_guarded {
                return false;
            }
        }
        for &(bda_id, cond_id) in &telem_sample_calls {
            if !is_telem_bda(bda_id) {
                return false;
            }
            let cond_guarded = is_bda_nz(cond_id, bda_id)
                || def_inst.get(&cond_id).is_some_and(|i| {
                    let ops = i.ops(words);
                    i.opcode == OP_LOGICAL_AND
                        && ops.len() == 4
                        && (is_bda_nz(ops[2], bda_id) || is_bda_nz(ops[3], bda_id))
                });
            if !cond_guarded {
                return false;
            }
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

    // The miss record is `VA_MISS_RECORD_OFFSET` past the sink sentinel (members +6/+7), and is
    // only written when there is a sink: `miss` is `_ && (sink_lo | sink_hi) != 0`.
    if let Some((record, is_write, miss)) = miss_call {
        let has_sink = |id: u32| {
            get_def(id, OP_I_NOT_EQUAL).is_some_and(|test| {
                test.len() == 4
                    && const_u32_val(test[3]) == Some(0)
                    && get_def(test[2], OP_BITWISE_OR).is_some_and(|or| {
                        or.len() == 4
                            && pc_loaded_member.get(&or[2]) == Some(&6)
                            && pc_loaded_member.get(&or[3]) == Some(&7)
                    })
            })
        };
        let guarded = get_def(miss, OP_LOGICAL_AND)
            .is_some_and(|and| and.len() == 4 && (has_sink(and[2]) || has_sink(and[3])));
        let extract = |id: u32, index: u32| -> Option<u32> {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .filter(|ops| ops.len() == 4 && ops[3] == index)
                .map(|ops| ops[2])
        };
        let past_sink = || -> Option<bool> {
            let pair = get_def(record, OP_COMPOSITE_CONSTRUCT)?;
            if pair.len() != 4 || !is_uvec2(pair[0]) {
                return None;
            }
            let sum = extract(pair[2], 0)?;
            let add = get_def(sum, OP_I_ADD_CARRY)?;
            let high = get_def(pair[3], OP_I_ADD)?;
            Some(
                add.len() == 4
                    && pc_loaded_member.get(&add[2]) == Some(&6)
                    && const_u32_val(add[3]) == Some(crate::rt_control::VA_MISS_RECORD_OFFSET)
                    && high.len() == 4
                    && pc_loaded_member.get(&high[2]) == Some(&7)
                    && extract(high[3], 1) == Some(sum),
            )
        };
        if is_write != p_is_write || !guarded || past_sink() != Some(true) {
            return false;
        }
    }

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

    // Returns `Some((vec0_id, vec1_flags, off_lo, off_hi))` when `cond_id` is a valid interval,
    // size bounds, AND `VA_ENTRY_FLAG_WRITE_PROTECTED` check:
    // `(offset < byte_len && access_bytes <= byte_len - offset) && !(p_is_write && is_wp)`.
    let match_is_hit = |cond_id: u32| -> Option<(u32, u32, u32, u32)> {
        let top_and = get_def(cond_id, OP_LOGICAL_AND)?;
        if top_and.len() != 4 {
            return None;
        }
        let in_bounds_id = top_and[2];
        let not_write_denied_id = top_and[3];

        let and_ops = get_def(in_bounds_id, OP_LOGICAL_AND)?;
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

        // `not_write_denied = !(p_is_write && ((flags_lo & VA_ENTRY_FLAG_WRITE_PROTECTED) != 0))`
        // where `flags_lo` is lane 2 of the SAME candidate entry's `vec1` load (`#1051`).
        let not_ops = get_def(not_write_denied_id, OP_LOGICAL_NOT)?;
        if not_ops.len() != 3 {
            return None;
        }
        let denied_ops = get_def(not_ops[2], OP_LOGICAL_AND)?;
        if denied_ops.len() != 4 {
            return None;
        }
        let is_wp_id = if denied_ops[2] == p_is_write {
            denied_ops[3]
        } else if denied_ops[3] == p_is_write {
            denied_ops[2]
        } else {
            return None;
        };
        let wp_ne = get_def(is_wp_id, OP_I_NOT_EQUAL)?;
        if wp_ne.len() != 4 {
            return None;
        }
        let wp_bits_id = if const_u32_val(wp_ne[3]) == Some(0) {
            wp_ne[2]
        } else if const_u32_val(wp_ne[2]) == Some(0) {
            wp_ne[3]
        } else {
            return None;
        };
        let wp_and = get_def(wp_bits_id, OP_BITWISE_AND)?;
        if wp_and.len() != 4 {
            return None;
        }
        let wp_mask = VA_ENTRY_FLAG_WRITE_PROTECTED as u32;
        let flags_lo_id = if const_u32_val(wp_and[3]) == Some(wp_mask) {
            wp_and[2]
        } else if const_u32_val(wp_and[2]) == Some(wp_mask) {
            wp_and[3]
        } else {
            return None;
        };
        let vec1_flags = extract_table_vec1_lane(flags_lo_id, 2)?;
        if table_vec0_loads.get(&vec0_len) != table_vec1_loads.get(&vec1_flags) {
            return None;
        }
        Some((vec0_len, vec1_flags, off_lo, off_hi))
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
        let Some((vec0_id, vec1_flags, off_lo, off_hi)) = match_is_hit(sel_lo[2]) else {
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
            && vec1 == vec1_flags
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

/// Compute the exact byte width of a `PhysicalStorageBuffer` pointee type (scalar, vector, or
/// `Offset`-decorated struct), capped at [`VA_SENTINEL_TAIL_SLACK_BYTES`] so sentinel accesses
/// can never leave the 68 KiB sentinel allocation. Returns `None` for unknown/unsized types.
pub(super) fn pointee_byte_size(
    ty: u32,
    int_types: &HashMap<u32, (u32, u32)>,
    float_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    member_offsets: &HashMap<(u32, u32), u32>,
    depth: usize,
) -> Option<u32> {
    if depth > 4 {
        return None;
    }
    if let Some(&(width, _)) = int_types.get(&ty) {
        return matches!(width, 8 | 16 | 32 | 64).then_some(width / 8);
    }
    if let Some(&width) = float_types.get(&ty) {
        return matches!(width, 16 | 32 | 64).then_some(width / 8);
    }
    if let Some(&(elem, count)) = vec_types.get(&ty) {
        if !(2..=4).contains(&count) {
            return None;
        }
        let elem_bytes = pointee_byte_size(
            elem,
            int_types,
            float_types,
            vec_types,
            struct_members,
            member_offsets,
            depth + 1,
        )?;
        let total = elem_bytes.checked_mul(count)?;
        return (u64::from(total) <= VA_SENTINEL_TAIL_SLACK_BYTES).then_some(total);
    }
    if let Some(members) = struct_members.get(&ty) {
        if members.is_empty() {
            return None;
        }
        let mut max_end = 0u32;
        for (i, &m_ty) in members.iter().enumerate() {
            let off = *member_offsets.get(&(ty, u32::try_from(i).ok()?))?;
            let m_size = pointee_byte_size(
                m_ty,
                int_types,
                float_types,
                vec_types,
                struct_members,
                member_offsets,
                depth + 1,
            )?;
            let end = off.checked_add(m_size)?;
            max_end = max_end.max(end);
        }
        return (max_end > 0 && u64::from(max_end) <= VA_SENTINEL_TAIL_SLACK_BYTES)
            .then_some(max_end);
    }
    None
}

/// Structurally verify whether `func` is a sound `DontInline` BVH VA-translation hook
/// `(guest_va: u64, byte_len: u32) -> u64` (`#935` / Gantry BV4 `BvhAddressMode::GuestVaHook`)
/// that delegates directly to a verified `va_helper_ids` helper with `is_write = false` and
/// returns `valid ? host_bda_u64 : 0u64` (never `guest_va`, never a non-zero sentinel on miss).
///
/// Never consults debug names (`OpName`).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_verified_bvh_va_hook(
    words: &[u32],
    func: &SpirvFunc,
    va_helper_ids: &HashSet<u32>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    const_false_ids: &HashSet<u32>,
) -> bool {
    if va_helper_ids.is_empty() {
        return false;
    }
    let is_u32 = |ty: u32| int32_types.get(&ty) == Some(&0);
    let is_u64 = |ty: u32| int64_types.get(&ty) == Some(&0);
    let is_uvec2 = |ty: u32| {
        vec_types
            .get(&ty)
            .is_some_and(|&(elem, count)| count == 2 && is_u32(elem))
    };
    let const_u64_val = |id: u32| -> Option<u64> {
        let &(ty, val) = const_u64_words.get(&id)?;
        is_u64(ty).then_some(val)
    };

    // 1. Exact signature: `DontInline (u64, u32) -> u64`.
    if (func.func_control & FUNC_CONTROL_DONT_INLINE) == 0 {
        return false;
    }
    if func.params.len() != 2 || !is_u64(func.return_type) {
        return false;
    }
    let (p0_ty, p_guest_va) = func.params[0];
    let (p1_ty, p_byte_len) = func.params[1];
    if !is_u64(p0_ty) || !is_u32(p1_ty) {
        return false;
    }

    // 2. Forbid all memory ops, PSB conversions, and calls to non-verified functions.
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut return_vals: Vec<u32> = Vec::new();
    let mut va_calls: Vec<(u32, u32, u32, u32)> = Vec::new(); // (res_id, arg_va, arg_len, arg_write)

    for inst in &func.insts {
        let ops = inst.ops(words);
        match inst.opcode {
            OP_LOAD | OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_CONVERT_U_TO_PTR
            | OP_RETURN => return false,
            op if is_atomic_op(op) => return false,
            OP_BITCAST => {
                if ops.len() != 3 || psb_ptr_types.contains(&ops[0]) {
                    return false;
                }
            }
            OP_FUNCTION_CALL => {
                // A telemetry helper takes its call site too, which has to be a constant.
                let site_ok = ops.len() == 6
                    || (ops.len() == 7
                        && const_u32_words
                            .get(&ops[6])
                            .is_some_and(|&(ty, _)| is_u32(ty)));
                if !site_ok || !va_helper_ids.contains(&ops[2]) {
                    return false;
                }
                va_calls.push((ops[1], ops[3], ops[4], ops[5]));
            }
            OP_RETURN_VALUE => {
                if ops.len() != 1 {
                    return false;
                }
                return_vals.push(ops[0]);
            }
            _ => {}
        }

        let result_id = match inst.opcode {
            OP_FUNCTION_CALL
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COPY_OBJECT
            | OP_U_CONVERT
            | OP_BITCAST
            | OP_SELECT
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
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

    if va_calls.is_empty() || return_vals.is_empty() {
        return false;
    }

    let get_def = |id: u32, expected_op: u32| -> Option<&[u32]> {
        let inst = def_inst.get(&id)?;
        (inst.opcode == expected_op).then(|| inst.ops(words))
    };

    // Match `u64 -> uvec2` split of `p_guest_va`.
    let is_split_guest_va = |id: u32| -> bool {
        if let Some(bc) = get_def(id, OP_BITCAST)
            && bc.len() == 3
            && is_uvec2(bc[0])
            && bc[2] == p_guest_va
        {
            return true;
        }
        let Some(ctor) = get_def(id, OP_COMPOSITE_CONSTRUCT) else {
            return false;
        };
        if ctor.len() != 4 || !is_uvec2(ctor[0]) {
            return false;
        }
        let lo_ok = get_def(ctor[2], OP_U_CONVERT)
            .is_some_and(|ops| ops.len() == 3 && is_u32(ops[0]) && ops[2] == p_guest_va);
        let hi_ok = get_def(ctor[3], OP_U_CONVERT).is_some_and(|ops| {
            ops.len() == 3
                && is_u32(ops[0])
                && get_def(ops[2], OP_SHIFT_RIGHT_LOGICAL).is_some_and(|sh| {
                    sh.len() == 4
                        && is_u64(sh[0])
                        && sh[2] == p_guest_va
                        && const_u64_val(sh[3]) == Some(32)
                })
        });
        lo_ok && hi_ok
    };

    // Collect verified `F_va` calls with `(split(p_guest_va), p_byte_len, false)`.
    let mut verified_calls: HashSet<u32> = HashSet::new();
    for &(res_id, arg_va, arg_len, arg_write) in &va_calls {
        if is_split_guest_va(arg_va)
            && arg_len == p_byte_len
            && const_false_ids.contains(&arg_write)
        {
            verified_calls.insert(res_id);
        }
    }
    if verified_calls.is_empty() {
        return false;
    }

    // Match `uvec2 -> u64` join of `bda_uvec2 = OpCompositeExtract(call_res, 0)`.
    let match_join_bda_u64 = |id: u32, call_res: u32| -> bool {
        let is_bda_uvec2 = |v: u32| {
            get_def(v, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == call_res && ops[3] == 0)
        };
        if let Some(bc) = get_def(id, OP_BITCAST)
            && bc.len() == 3
            && is_u64(bc[0])
            && is_bda_uvec2(bc[2])
        {
            return true;
        }
        let Some(or_ops) = get_def(id, OP_BITWISE_OR) else {
            return false;
        };
        if or_ops.len() != 4 || !is_u64(or_ops[0]) {
            return false;
        }
        let is_lo64 = |v: u32| {
            get_def(v, OP_U_CONVERT).is_some_and(|cv| {
                cv.len() == 3
                    && is_u64(cv[0])
                    && get_def(cv[2], OP_COMPOSITE_EXTRACT)
                        .is_some_and(|ex| ex.len() == 4 && is_bda_uvec2(ex[2]) && ex[3] == 0)
            })
        };
        let is_hi64_sh = |v: u32| {
            get_def(v, OP_SHIFT_LEFT_LOGICAL).is_some_and(|sh| {
                sh.len() == 4
                    && is_u64(sh[0])
                    && const_u64_val(sh[3]) == Some(32)
                    && get_def(sh[2], OP_U_CONVERT).is_some_and(|cv| {
                        cv.len() == 3
                            && is_u64(cv[0])
                            && get_def(cv[2], OP_COMPOSITE_EXTRACT).is_some_and(|ex| {
                                ex.len() == 4 && is_bda_uvec2(ex[2]) && ex[3] == 1
                            })
                    })
            })
        };
        (is_lo64(or_ops[2]) && is_hi64_sh(or_ops[3]))
            || (is_lo64(or_ops[3]) && is_hi64_sh(or_ops[2]))
    };

    // Every `OpReturnValue` MUST return `OpSelect %u64 %valid %bda_u64 %u64_0` from the SAME
    // verified `F_va` call.
    for ret_id in return_vals {
        let Some(sel) = get_def(ret_id, OP_SELECT) else {
            return false;
        };
        if sel.len() != 5 || !is_u64(sel[0]) || const_u64_val(sel[4]) != Some(0) {
            return false;
        }
        let Some(valid_ex) = get_def(sel[2], OP_COMPOSITE_EXTRACT) else {
            return false;
        };
        if valid_ex.len() != 4 || valid_ex[3] != 1 || !verified_calls.contains(&valid_ex[2]) {
            return false;
        }
        if !match_join_bda_u64(sel[3], valid_ex[2]) {
            return false;
        }
    }

    true
}

/// Structurally verified VA-guarded PSB conversion result IDs within one caller function.
#[derive(Default)]
pub(super) struct CallerVaGuardResult {
    /// Result IDs of `OpBitcast` instructions in `func` proven safely guarded by a verified
    /// VA-table helper call (matching `access_bytes`, `is_write`, and `valid_id` selection for
    /// atomics).
    pub(super) guarded_bitcast_ids: HashSet<u32>,
    /// Result IDs of `OpConvertUToPtr` instructions in `func` proven safely guarded by a verified
    /// BVH VA-translation hook (`translated_addr != 0`, read-only `OpLoad`, and offset+width
    /// proven `<= byte_len`).
    pub(super) guarded_convert_u_to_ptr_ids: HashSet<u32>,
}

/// Analyze one caller function `func` and return the exact sets of non-PSB -> PSB `OpBitcast`
/// and `OpConvertUToPtr` result IDs structurally proven safe via a verified VA-table helper in
/// `va_helper_ids` or a verified BVH VA-translation hook in `bvh_va_hook_ids`.
///
/// Any conversion that fails ANY safety invariant (wrong `is_write` for load/store, missing
/// `valid_id` selection guard for an atomic, `elem_bytes > access_bytes`, mismatched `call_res`,
/// missing `translated_addr != 0` guard or OOB offset in BVH helper, or escaping/untracked
/// pointer consumer) is omitted so the caller remains strictly fail-closed.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_va_guarded_bitcasts_in_caller(
    words: &[u32],
    func: &SpirvFunc,
    va_helper_ids: &HashSet<u32>,
    bvh_va_hook_ids: &HashSet<u32>,
    int_types: &HashMap<u32, (u32, u32)>,
    int32_types: &HashMap<u32, u32>,
    int64_types: &HashMap<u32, u32>,
    float_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    member_offsets: &HashMap<(u32, u32), u32>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &HashSet<u32>,
    psb_ptr_vals: &HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_u64_words: &HashMap<u32, (u32, u64)>,
    const_true_ids: &HashSet<u32>,
    const_false_ids: &HashSet<u32>,
) -> CallerVaGuardResult {
    if va_helper_ids.is_empty() && bvh_va_hook_ids.is_empty() {
        return CallerVaGuardResult::default();
    }

    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };
    let const_u64_val = |id: u32| -> Option<u64> {
        let &(ty, raw) = const_u64_words.get(&id)?;
        int64_types.get(&ty)?;
        Some(raw)
    };
    let psb_ptr_elem_bytes = |ptr_ty: u32| -> Option<u32> {
        let &(sc, pointee) = ptr_types.get(&ptr_ty)?;
        if sc != STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
            return None;
        }
        pointee_byte_size(
            pointee,
            int_types,
            float_types,
            vec_types,
            struct_members,
            member_offsets,
            0,
        )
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
    let mut bvh_calls: HashMap<u32, u32> = HashMap::new(); // translated_addr_id -> byte_len_u32_id
    let mut bvh_nz_conds: HashMap<u32, u32> = HashMap::new(); // cond_id -> translated_addr_id
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut dup_defs: HashSet<u32> = HashSet::new();
    let mut bda_to_call: HashMap<u32, u32> = HashMap::new();
    let mut valid_to_call: HashMap<u32, u32> = HashMap::new();
    let mut blocks: Vec<RawBlock> = Vec::new();
    let mut label_to_block: HashMap<u32, usize> = HashMap::new();
    let mut candidate_bitcasts: Vec<(usize, u32, u32, u32)> = Vec::new(); // (block_idx, ptr_ty, res_id, call_id)
    let mut candidate_converts: Vec<(usize, u32, u32, u32)> = Vec::new(); // (block_idx, ptr_ty, res_id, addr_id)
    let mut cur_block: Option<usize> = None;
    let mut pending_merge: Option<u32> = None;
    let mut prev_was_sel_merge = false;
    let mut merge_conflict = false;
    let mut terminated = false;

    // Pass 1: track VA helper calls, BVH hook calls, extracts, candidate conversions, and CFG blocks.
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
            OP_COPY_OBJECT | OP_U_CONVERT | OP_I_ADD | OP_SELECT | OP_I_NOT_EQUAL
            | OP_FUNCTION_CALL
                if ops.len() >= 2 =>
            {
                let rid = ops[1];
                if !dup_defs.contains(&rid) && def_inst.insert(rid, inst).is_some() {
                    def_inst.remove(&rid);
                    dup_defs.insert(rid);
                }
            }
            _ => {}
        }

        match inst.opcode {
            // Six operands, or seven with the call-site index of a sampling helper.
            OP_FUNCTION_CALL if matches!(ops.len(), 6 | 7) && va_helper_ids.contains(&ops[2]) => {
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
            OP_FUNCTION_CALL if ops.len() == 5 && bvh_va_hook_ids.contains(&ops[2]) => {
                bvh_calls.insert(ops[1], ops[4]);
            }
            OP_I_NOT_EQUAL if ops.len() == 4 => {
                if bvh_calls.contains_key(&ops[2]) && const_u64_val(ops[3]) == Some(0) {
                    bvh_nz_conds.insert(ops[1], ops[2]);
                } else if bvh_calls.contains_key(&ops[3]) && const_u64_val(ops[2]) == Some(0) {
                    bvh_nz_conds.insert(ops[1], ops[3]);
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
                if let Some(&tid) = bvh_nz_conds.get(&ops[2]) {
                    bvh_nz_conds.insert(ops[1], tid);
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
            OP_CONVERT_U_TO_PTR if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) => {
                if let Some(b_idx) = cur_block
                    && !terminated
                    && !bvh_calls.is_empty()
                {
                    candidate_converts.push((b_idx, ops[0], ops[1], ops[2]));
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

    if (candidate_bitcasts.is_empty() && candidate_converts.is_empty()) || blocks.is_empty() {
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

    // Collect reachable selection headers (`valid_id` for atomics, `bvh_nz` + general conditions
    // for BVH-hook offset-bound verification).
    struct SelGuardHeader {
        hdr_idx: usize,
        true_idx: usize,
        merge_idx: usize,
        key_id: u32,
        region_cache: Option<Vec<bool>>,
    }
    let mut valid_headers: Vec<SelGuardHeader> = Vec::new();
    let mut all_sel_headers: Vec<SelGuardHeader> = Vec::new();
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
        if let Some(&call_id) = valid_to_call.get(&cond_id) {
            valid_headers.push(SelGuardHeader {
                hdr_idx: h_idx,
                true_idx,
                merge_idx,
                key_id: call_id,
                region_cache: None,
            });
        }
        if !candidate_converts.is_empty() {
            all_sel_headers.push(SelGuardHeader {
                hdr_idx: h_idx,
                true_idx,
                merge_idx,
                key_id: cond_id,
                region_cache: None,
            });
        }
    }

    let header_guards_block = |gh: &mut SelGuardHeader, target_idx: usize| -> bool {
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
        |headers: &mut [SelGuardHeader], b_idx: usize, call_id: u32| -> bool {
            headers
                .iter_mut()
                .any(|gh| gh.key_id == call_id && header_guards_block(gh, b_idx))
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

        let _ = bc_block;
        if all_uses_safe && saw_consumer {
            guarded_bitcast_ids.insert(ptr_res_id);
        }
    }

    // Pass 3: verify BVH-hook-guarded `OpConvertUToPtr` sites (`#935`).
    let mut guarded_convert_u_to_ptr_ids = HashSet::new();
    if !candidate_converts.is_empty() && !bvh_calls.is_empty() {
        /// Maximum unsigned value representable by scalar integer type `ty` (width `1..=64`).
        fn int_type_max_u64(ty: u32, int_types: &HashMap<u32, (u32, u32)>) -> Option<u64> {
            let &(width, _signed) = int_types.get(&ty)?;
            match width {
                1..=63 => Some((1u64 << width) - 1),
                64 => Some(u64::MAX),
                _ => None,
            }
        }

        /// Width-aware unsigned interval evaluator for BVH hook `byte_len` and load offsets.
        ///
        /// Fails closed (`None`) on any wrap/truncation past the instruction's result integer
        /// bit-width (e.g. wrapping 32-bit `OpIAdd` or narrowing `OpUConvert`) so `min_byte_len`
        /// can NEVER exceed the wrapped runtime minimum.
        #[allow(clippy::too_many_arguments)]
        fn eval_u64_range(
            id: u32,
            words: &[u32],
            def_inst: &HashMap<u32, &SpirvFuncInst>,
            const_u32_words: &HashMap<u32, (u32, u32)>,
            const_u64_words: &HashMap<u32, (u32, u64)>,
            int_types: &HashMap<u32, (u32, u32)>,
            int32_types: &HashMap<u32, u32>,
            int64_types: &HashMap<u32, u32>,
            active_true_conds: &HashSet<u32>,
            depth: usize,
        ) -> Option<(u64, u64)> {
            if depth > 16 {
                return None;
            }
            if let Some(&(ty, raw)) = const_u32_words.get(&id)
                && int32_types.contains_key(&ty)
            {
                let v = u64::from(raw);
                return Some((v, v));
            }
            if let Some(&(ty, raw)) = const_u64_words.get(&id)
                && int64_types.contains_key(&ty)
            {
                return Some((raw, raw));
            }
            let inst = def_inst.get(&id)?;
            let ops = inst.ops(words);
            if ops.is_empty() {
                return None;
            }
            let res_max = int_type_max_u64(ops[0], int_types)?;
            match inst.opcode {
                OP_COPY_OBJECT | OP_U_CONVERT if ops.len() == 3 => {
                    let (lo, hi) = eval_u64_range(
                        ops[2],
                        words,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        depth + 1,
                    )?;
                    // Fail closed if a narrowing conversion can truncate/wrap above `res_max`.
                    if hi > res_max {
                        return None;
                    }
                    Some((lo, hi))
                }
                OP_SELECT if ops.len() == 5 => {
                    let (lo, hi) = if active_true_conds.contains(&ops[2]) {
                        eval_u64_range(
                            ops[3],
                            words,
                            def_inst,
                            const_u32_words,
                            const_u64_words,
                            int_types,
                            int32_types,
                            int64_types,
                            active_true_conds,
                            depth + 1,
                        )?
                    } else {
                        let (t_min, t_max) = eval_u64_range(
                            ops[3],
                            words,
                            def_inst,
                            const_u32_words,
                            const_u64_words,
                            int_types,
                            int32_types,
                            int64_types,
                            active_true_conds,
                            depth + 1,
                        )?;
                        let (f_min, f_max) = eval_u64_range(
                            ops[4],
                            words,
                            def_inst,
                            const_u32_words,
                            const_u64_words,
                            int_types,
                            int32_types,
                            int64_types,
                            active_true_conds,
                            depth + 1,
                        )?;
                        (t_min.min(f_min), t_max.max(f_max))
                    };
                    if hi > res_max {
                        return None;
                    }
                    Some((lo, hi))
                }
                OP_I_ADD if ops.len() == 4 => {
                    let (a_min, a_max) = eval_u64_range(
                        ops[2],
                        words,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        depth + 1,
                    )?;
                    let (b_min, b_max) = eval_u64_range(
                        ops[3],
                        words,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        depth + 1,
                    )?;
                    let sum_min = a_min.checked_add(b_min)?;
                    let sum_max = a_max.checked_add(b_max)?;
                    // Fail closed if the addition can wrap modulo `2^result_width`.
                    if sum_max > res_max {
                        return None;
                    }
                    Some((sum_min, sum_max))
                }
                _ => None,
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn resolve_bvh_addr_and_max_off(
            id: u32,
            words: &[u32],
            bvh_calls: &HashMap<u32, u32>,
            def_inst: &HashMap<u32, &SpirvFuncInst>,
            const_u32_words: &HashMap<u32, (u32, u32)>,
            const_u64_words: &HashMap<u32, (u32, u64)>,
            int_types: &HashMap<u32, (u32, u32)>,
            int32_types: &HashMap<u32, u32>,
            int64_types: &HashMap<u32, u32>,
            active_true_conds: &HashSet<u32>,
            depth: usize,
        ) -> Option<(u32, u64)> {
            if depth > 16 {
                return None;
            }
            if bvh_calls.contains_key(&id) {
                return Some((id, 0));
            }
            let inst = def_inst.get(&id)?;
            let ops = inst.ops(words);
            match inst.opcode {
                OP_COPY_OBJECT if ops.len() == 3 && int64_types.contains_key(&ops[0]) => {
                    resolve_bvh_addr_and_max_off(
                        ops[2],
                        words,
                        bvh_calls,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        depth + 1,
                    )
                }
                OP_I_ADD if ops.len() == 4 && int64_types.contains_key(&ops[0]) => {
                    if let Some((base, off_a)) = resolve_bvh_addr_and_max_off(
                        ops[2],
                        words,
                        bvh_calls,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        depth + 1,
                    ) && let Some((_, off_b)) = eval_u64_range(
                        ops[3],
                        words,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        0,
                    ) {
                        return Some((base, off_a.checked_add(off_b)?));
                    }
                    if let Some((base, off_b)) = resolve_bvh_addr_and_max_off(
                        ops[3],
                        words,
                        bvh_calls,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        depth + 1,
                    ) && let Some((_, off_a)) = eval_u64_range(
                        ops[2],
                        words,
                        def_inst,
                        const_u32_words,
                        const_u64_words,
                        int_types,
                        int32_types,
                        int64_types,
                        active_true_conds,
                        0,
                    ) {
                        return Some((base, off_b.checked_add(off_a)?));
                    }
                    None
                }
                _ => None,
            }
        }

        for (conv_block, ptr_ty, ptr_res_id, addr_id) in candidate_converts {
            let Some(elem_bytes) = psb_ptr_elem_bytes(ptr_ty) else {
                continue;
            };
            let mut active_true_conds: HashSet<u32> = HashSet::new();
            for gh in &mut all_sel_headers {
                if header_guards_block(gh, conv_block) {
                    active_true_conds.insert(gh.key_id);
                }
            }
            let Some((translated_addr_id, max_off)) = resolve_bvh_addr_and_max_off(
                addr_id,
                words,
                &bvh_calls,
                &def_inst,
                const_u32_words,
                const_u64_words,
                int_types,
                int32_types,
                int64_types,
                &active_true_conds,
                0,
            ) else {
                continue;
            };
            // Must be strictly inside a `translated_addr != 0u64` selection true-edge region!
            let nz_guarded = active_true_conds
                .iter()
                .any(|cond| bvh_nz_conds.get(cond) == Some(&translated_addr_id));
            if !nz_guarded {
                continue;
            }
            let Some(&byte_len_id) = bvh_calls.get(&translated_addr_id) else {
                continue;
            };
            let Some((min_byte_len, _)) = eval_u64_range(
                byte_len_id,
                words,
                &def_inst,
                const_u32_words,
                const_u64_words,
                int_types,
                int32_types,
                int64_types,
                &active_true_conds,
                0,
            ) else {
                continue;
            };
            if max_off
                .checked_add(u64::from(elem_bytes))
                .is_none_or(|end| end > min_byte_len)
            {
                continue;
            }

            // Collect transitive `OpCopyObject` aliases of `ptr_res_id`.
            let mut ptr_set: HashSet<u32> = HashSet::new();
            ptr_set.insert(ptr_res_id);
            let mut alias_changed = true;
            while alias_changed {
                alias_changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    if inst.opcode == OP_COPY_OBJECT && ops.len() == 3 && ptr_set.contains(&ops[2])
                    {
                        alias_changed |= ptr_set.insert(ops[1]);
                    }
                }
            }

            // Verify EVERY use of `ptr_set` is strictly a read-only `OpLoad` inside a
            // `translated_addr != 0u64` guarded block.
            let mut all_uses_safe = true;
            let mut saw_consumer = false;
            for (inst, &b_opt) in func.insts.iter().zip(inst_blocks.iter()) {
                let ops = inst.ops(words);
                let operand_slice = match inst.opcode {
                    OP_LOAD
                    | OP_COPY_OBJECT
                    | OP_BITCAST
                    | OP_CONVERT_U_TO_PTR
                    | OP_FUNCTION_CALL
                    | OP_PHI
                    | OP_SELECT
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_COMPOSITE_EXTRACT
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
                    OP_LOAD if ops.len() >= 3 && ptr_set.contains(&ops[2]) => {
                        if psb_ptr_types.contains(&ops[0]) {
                            all_uses_safe = false;
                            break;
                        }
                        let use_guarded = all_sel_headers.iter_mut().any(|gh| {
                            bvh_nz_conds.get(&gh.key_id) == Some(&translated_addr_id)
                                && header_guards_block(gh, use_block)
                        });
                        if !use_guarded {
                            all_uses_safe = false;
                            break;
                        }
                        saw_consumer = true;
                    }
                    _ => {
                        all_uses_safe = false;
                        break;
                    }
                }
            }

            if all_uses_safe && saw_consumer {
                guarded_convert_u_to_ptr_ids.insert(ptr_res_id);
            }
        }
    }

    CallerVaGuardResult {
        guarded_bitcast_ids,
        guarded_convert_u_to_ptr_ids,
    }
}
